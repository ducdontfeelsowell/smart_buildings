"""Recurrent PPO optimizer for variable-topology HVAC-GRACE models.

Updates `HVACGraceModel` using clipped PPO over contiguous sequence chunks
(truncated backpropagation through time) collected across one or more buildings.
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn

from proposal_model.config import PPOConfig
from proposal_model.rl.buffer import (
    MultiTopologyRolloutBuffer,
    SequenceChunk,
    move_hidden,
)

if TYPE_CHECKING:
    from proposal_model.models.hvac_grace import HVACGraceModel


class RecurrentPPOUpdater:
    """Performs recurrent PPO optimization epochs over multi-topology rollout chunks."""

    def __init__(
        self,
        model: HVACGraceModel,
        ppo_config: PPOConfig,
        device: torch.device | str = "cpu",
    ) -> None:
        self.model = model
        self.cfg = ppo_config
        self.device = torch.device(device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.cfg.learning_rate,
            eps=1e-5,
        )

    def set_learning_rate(self, lr: float) -> None:
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = float(lr)

    def update(
        self,
        buffer: MultiTopologyRolloutBuffer,
        rng: random.Random | None = None,
    ) -> dict[str, float]:
        """Run `update_epochs` of Recurrent PPO over chunks from `buffer`.

        TODO(HUMAN-REVIEW):
        Temporal training strategy (Prompt Section 5.F):
        The HVAC-GRACE paper states that PPO with lr=3e-4 is used, but does not
        specify sequence chunk length (`seq_len`), whether stored rollout hidden
        states are reused across PPO epochs (vs recomputed or warmed up with burn-in),
        how to weight variable-size building action dimensions in the PPO ratio
        (note that larger buildings sum more per-zone log-probs, which can increase
        ratio variance and KL divergence), or whether to use separate actor/critic
        learning rates.
        Current implementation uses truncated BPTT over contiguous `seq_len` chunks
        with stored chunk-entry hidden states, per-dimension normalized entropy, and
        optional KL early stopping.
        """
        self.model.train()
        chunks = buffer.build_chunks(
            seq_len=self.cfg.seq_len,
            normalize_advantages=self.cfg.normalize_advantages,
            burn_in_steps=self.cfg.burn_in_steps,
        )
        if not chunks:
            return {
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy": 0.0,
                "approx_kl": 0.0,
                "clip_fraction": 0.0,
            }

        shuffler = rng if rng is not None else random.Random()
        policy_losses: list[float] = []
        value_losses: list[float] = []
        entropies: list[float] = []
        approx_kls: list[float] = []
        clip_fracs: list[float] = []

        mb_chunks = max(1, int(self.cfg.chunks_per_minibatch))

        for _epoch in range(self.cfg.update_epochs):
            order = list(range(len(chunks)))
            shuffler.shuffle(order)

            early_stop = False
            for start in range(0, len(order), mb_chunks):
                batch_indices = order[start : start + mb_chunks]
                metrics = self._update_minibatch([chunks[i] for i in batch_indices])
                policy_losses.append(metrics["policy_loss"])
                value_losses.append(metrics["value_loss"])
                entropies.append(metrics["entropy"])
                approx_kls.append(metrics["approx_kl"])
                clip_fracs.append(metrics["clip_fraction"])

                if (
                    self.cfg.target_kl is not None
                    and metrics["approx_kl"] > self.cfg.target_kl
                ):
                    early_stop = True
                    break
            if early_stop:
                break

        return {
            "policy_loss": float(np.mean(policy_losses)) if policy_losses else 0.0,
            "value_loss": float(np.mean(value_losses)) if value_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "approx_kl": float(np.mean(approx_kls)) if approx_kls else 0.0,
            "clip_fraction": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
        }

    def _compute_chunk_ppo_terms(
        self,
        chunk: SequenceChunk,
        new_logp: torch.Tensor,
        ent: torch.Tensor,
        new_val: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float, int]:
        old_logp = torch.as_tensor(
            chunk.old_log_probs, dtype=torch.float32, device=self.device
        )
        old_val = torch.as_tensor(
            chunk.old_values, dtype=torch.float32, device=self.device
        )
        adv = torch.as_tensor(
            chunk.advantages, dtype=torch.float32, device=self.device
        )
        ret = torch.as_tensor(
            chunk.returns, dtype=torch.float32, device=self.device
        )

        raw_log_ratio = new_logp - old_logp
        norm_mode = self.cfg.log_ratio_norm
        if norm_mode == "none":
            log_ratio = raw_log_ratio.clamp(-20.0, 20.0)
        elif norm_mode in ("mean", "sqrt"):
            mask_off = self.model.model_config.mask_off_continuous_actions
            active_dims = torch.as_tensor(
                [a.active_action_dims(mask_off_continuous=mask_off) for a in chunk.actions],
                dtype=torch.float32,
                device=self.device,
            ).clamp(min=1.0)
            scale = active_dims if norm_mode == "mean" else torch.sqrt(active_dims)
            log_ratio = (raw_log_ratio / scale).clamp(-20.0, 20.0)
        else:
            raise ValueError(
                f"Unsupported log_ratio_norm={norm_mode!r}. Expected 'mean', 'sqrt', or 'none'."
            )
        ratio = torch.exp(log_ratio)

        pg_loss1 = -adv * ratio
        pg_loss2 = -adv * torch.clamp(
            ratio, 1.0 - self.cfg.clip_coef, 1.0 + self.cfg.clip_coef
        )
        pg_loss = torch.max(pg_loss1, pg_loss2).sum()

        if self.cfg.clip_vloss:
            v_loss_unclipped = (new_val - ret) ** 2
            v_clipped = old_val + torch.clamp(
                new_val - old_val, -self.cfg.clip_coef, self.cfg.clip_coef
            )
            v_loss_clipped = (v_clipped - ret) ** 2
            v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).sum()
        else:
            v_loss = 0.5 * ((new_val - ret) ** 2).sum()

        with torch.no_grad():
            kl = ((ratio - 1.0) - log_ratio).sum().item()
            clip = ((ratio - 1.0).abs() > self.cfg.clip_coef).float().sum().item()

        return pg_loss, v_loss, ent.sum(), kl, clip, len(chunk.node_features)

    def _update_minibatch(self, batch: list[SequenceChunk]) -> dict[str, float]:
        self.optimizer.zero_grad(set_to_none=True)

        total_pg_loss = torch.zeros((), device=self.device)
        total_v_loss = torch.zeros((), device=self.device)
        total_ent = torch.zeros((), device=self.device)
        total_kl = 0.0
        total_clip = 0.0
        total_steps = 0

        if self.cfg.use_disjoint_batching and len(batch) > 1:
            # Group chunks by (chunk_len, burn_in_len) so equal-length chunks run as one disjoint union graph.
            groups: dict[tuple[int, int], list[SequenceChunk]] = {}
            for chunk in batch:
                key = (len(chunk.node_features), len(chunk.burn_in_node_features))
                groups.setdefault(key, []).append(chunk)

            for (_, bi_len), grp in groups.items():
                if len(grp) == 1:
                    chunk = grp[0]
                    graphs = [
                        chunk.graph_builder.build_from_node_features(nf, device=self.device)
                        for nf in chunk.node_features
                    ]
                    burn_in_graphs = (
                        [
                            chunk.graph_builder.build_from_node_features(nf, device=self.device)
                            for nf in chunk.burn_in_node_features
                        ]
                        if chunk.burn_in_node_features
                        else None
                    )
                    actions = [a.to(self.device) for a in chunk.actions]
                    init_h = move_hidden(chunk.initial_hidden, self.device)
                    new_logp, ent, new_val = self.model.evaluate_sequence(
                        graphs=graphs,
                        actions=actions,
                        dones=chunk.dones,
                        initial_hidden=init_h,
                        topology=chunk.graph_builder.topology,
                        burn_in_graphs=burn_in_graphs,
                        burn_in_dones=chunk.burn_in_dones if burn_in_graphs else None,
                    )
                    pg, vl, es, kl, cl, n_st = self._compute_chunk_ppo_terms(
                        chunk, new_logp, ent, new_val
                    )
                    total_pg_loss = total_pg_loss + pg
                    total_v_loss = total_v_loss + vl
                    total_ent = total_ent + es
                    total_kl += kl
                    total_clip += cl
                    total_steps += n_st
                else:
                    # Convert numpy node features to device tensors once; reuse static edge_index/edge_attr!
                    chunk_nf_t = [
                        [
                            {
                                nt: torch.as_tensor(arr, dtype=torch.float32, device=self.device)
                                for nt, arr in nf.items()
                            }
                            for nf in c.node_features
                        ]
                        for c in grp
                    ]
                    chunk_bi_nf_t = (
                        [
                            [
                                {
                                    nt: torch.as_tensor(arr, dtype=torch.float32, device=self.device)
                                    for nt, arr in nf.items()
                                }
                                for nf in c.burn_in_node_features
                            ]
                            for c in grp
                        ]
                        if bi_len > 0
                        else None
                    )
                    chunk_ei = [
                        {et: ei.to(self.device) for et, ei in c.graph_builder.static_edge_index.items()}
                        for c in grp
                    ]
                    chunk_ea = [
                        {et: ea.to(self.device) for et, ea in c.graph_builder.static_edge_attr.items()}
                        for c in grp
                    ]
                    chunk_nn = [c.graph_builder.topology.num_nodes_by_type for c in grp]
                    chunk_acts = [[a.to(self.device) for a in c.actions] for c in grp]
                    chunk_dones = [c.dones for c in grp]
                    chunk_h0 = [move_hidden(c.initial_hidden, self.device) for c in grp]
                    chunk_topos = [c.graph_builder.topology for c in grp]

                    batched_lp, batched_ent, batched_val = self.model.evaluate_sequences_batched(
                        chunk_node_features=chunk_nf_t,
                        chunk_edge_indices=chunk_ei,
                        chunk_edge_attrs=chunk_ea,
                        chunk_num_nodes=chunk_nn,
                        chunk_actions=chunk_acts,
                        chunk_dones=chunk_dones,
                        chunk_initial_hiddens=chunk_h0,
                        chunk_topologies=chunk_topos,
                        chunk_burn_in_node_features=chunk_bi_nf_t,
                        chunk_burn_in_dones=[c.burn_in_dones for c in grp] if bi_len > 0 else None,
                    )
                    for b_idx, chunk in enumerate(grp):
                        pg, vl, es, kl, cl, n_st = self._compute_chunk_ppo_terms(
                            chunk, batched_lp[b_idx], batched_ent[b_idx], batched_val[b_idx]
                        )
                        total_pg_loss = total_pg_loss + pg
                        total_v_loss = total_v_loss + vl
                        total_ent = total_ent + es
                        total_kl += kl
                        total_clip += cl
                        total_steps += n_st
        else:
            for chunk in batch:
                graphs = [
                    chunk.graph_builder.build_from_node_features(nf, device=self.device)
                    for nf in chunk.node_features
                ]
                burn_in_graphs = (
                    [
                        chunk.graph_builder.build_from_node_features(nf, device=self.device)
                        for nf in chunk.burn_in_node_features
                    ]
                    if chunk.burn_in_node_features
                    else None
                )
                actions = [a.to(self.device) for a in chunk.actions]
                init_h = move_hidden(chunk.initial_hidden, self.device)

                new_logp, ent, new_val = self.model.evaluate_sequence(
                    graphs=graphs,
                    actions=actions,
                    dones=chunk.dones,
                    initial_hidden=init_h,
                    topology=chunk.graph_builder.topology,
                    burn_in_graphs=burn_in_graphs,
                    burn_in_dones=chunk.burn_in_dones if burn_in_graphs else None,
                )
                pg, vl, es, kl, cl, n_st = self._compute_chunk_ppo_terms(
                    chunk, new_logp, ent, new_val
                )
                total_pg_loss = total_pg_loss + pg
                total_v_loss = total_v_loss + vl
                total_ent = total_ent + es
                total_kl += kl
                total_clip += cl
                total_steps += n_st

        denom = float(max(total_steps, 1))
        mean_pg = total_pg_loss / denom
        mean_v = total_v_loss / denom
        mean_ent = total_ent / denom

        loss = mean_pg + self.cfg.vf_coef * mean_v - self.cfg.ent_coef * mean_ent
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
        self.optimizer.step()

        return {
            "policy_loss": float(mean_pg.detach().cpu().item()),
            "value_loss": float(mean_v.detach().cpu().item()),
            "entropy": float(mean_ent.detach().cpu().item()),
            "approx_kl": float(total_kl / denom),
            "clip_fraction": float(total_clip / denom),
        }
