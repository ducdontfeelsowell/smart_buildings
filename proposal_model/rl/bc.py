"""Optional Behavior Cloning (BC) warm-start from `PIDWaterResetPolicy` (`PID+`).

Rolls out the competition's strongest rule-based baseline (`PIDWaterResetPolicy`
in `smart_buildings/baselines/pid_plus.py`) across the training scenarios to
collect expert `(node_features, EntityActions, discounted_return)` trajectories,
then trains `HVACGraceModel` (actor heads + GraphGRU + GraphCritic) with
supervised truncated-BPTT losses before Recurrent PPO fine-tuning.

Controlled by `BCConfig` in `proposal_model/config.py` (`enable_bc_pretrain`).
"""

from __future__ import annotations

import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from proposal_model.competition.action_adapter import (
    CompetitionActionAdapter,
    EntityActions,
)
from proposal_model.config import HVACGraceConfig
from proposal_model.graph.builder import BuildingGraphBuilder

if TYPE_CHECKING:
    from proposal_model.models.hvac_grace import HVACGraceModel


@dataclass
class _BCChunk:
    """Contiguous expert trajectory slice for recurrent BC training."""

    graph_builder: BuildingGraphBuilder
    node_features: list[dict[str, np.ndarray]]
    targets: list[EntityActions]
    returns: np.ndarray  # [L]
    dones: list[bool]


def _compute_discounted_returns(
    rewards: list[float], dones: list[bool], gamma: float
) -> np.ndarray:
    T = len(rewards)
    rets = np.zeros(T, dtype=np.float32)
    running = 0.0
    for t in reversed(range(T)):
        if dones[t]:
            running = 0.0
        running = float(rewards[t]) + gamma * running
        rets[t] = running
    return rets


def _set_post_bc_log_std(model: HVACGraceModel, target_log_std: float) -> None:
    """Reset policy head exploration log_std bias/param after BC warm-start."""
    val = float(target_log_std)
    for head in (model.zone_policy_head, model.ahu_policy_head, model.hws_policy_head):
        if head.log_std_head is not None:
            with torch.no_grad():
                nn.init.constant_(head.log_std_head.bias, val)
        elif head.log_std_param is not None:
            with torch.no_grad():
                head.log_std_param.fill_(val)


def _collect_pid_plus_chunks(
    scenario_dirs: Sequence[Path],
    config: HVACGraceConfig,
    device: torch.device,
    seq_len: int,
    verbose: bool = True,
) -> tuple[list[_BCChunk], dict[str, float]]:
    """Roll out `PIDWaterResetPolicy` across scenarios and slice into BC chunks."""
    from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
    from smart_buildings.evaluate import (
        create_building_meta_data,
        load_hybrid_environment,
    )

    steps_per_scen = max(1, int(config.bc.steps_per_scenario))
    max_ep = int(config.ppo.max_episode_steps)
    gamma = float(config.ppo.gamma)
    reward_scale = float(config.ppo.reward_scale)

    all_chunks: list[_BCChunk] = []
    all_raw_rewards: list[float] = []

    for scen_dir in scenario_dirs:
        env = load_hybrid_environment(scen_dir / "config.gin")
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0

        meta = create_building_meta_data(env, scen_dir)
        spec = env.action_spec()
        builder = BuildingGraphBuilder(
            building_meta_data=meta,
            graph_config=config.graph,
            device=device,
        )
        adapter = CompetitionActionAdapter(
            building_meta_data=meta,
            action_spec=spec,
            topology=builder.topology,
            rules_config=config.rules,
        )
        expert = PIDWaterResetPolicy(meta, spec)

        obs, _ = env.reset()
        obs_arr = np.asarray(obs, dtype=np.float32)

        node_feats_list: list[dict[str, np.ndarray]] = []
        targets_list: list[EntityActions] = []
        rewards_list: list[float] = []
        dones_list: list[bool] = []
        ep_step = 0

        for _ in range(steps_per_scen):
            nf = builder.build_node_features_numpy(obs_arr)
            expert_action = expert.get_action(obs_arr)
            target_entity = adapter.disassemble(expert_action)

            next_obs, reward, terminated, truncated, _info = env.step(expert_action)
            ep_step += 1
            horizon_reached = max_ep > 0 and ep_step >= max_ep
            done = bool(terminated or truncated or horizon_reached)

            raw_r = float(reward)
            all_raw_rewards.append(raw_r)
            node_feats_list.append(nf)
            targets_list.append(target_entity)
            rewards_list.append(raw_r * reward_scale)
            dones_list.append(done)

            if done:
                obs, _ = env.reset()
                obs_arr = np.asarray(obs, dtype=np.float32)
                expert = PIDWaterResetPolicy(meta, spec)
                ep_step = 0
            else:
                obs_arr = np.asarray(next_obs, dtype=np.float32)

        returns = _compute_discounted_returns(rewards_list, dones_list, gamma=gamma)
        step = max(1, int(seq_len))
        for start in range(0, len(node_feats_list), step):
            end = min(start + step, len(node_feats_list))
            all_chunks.append(
                _BCChunk(
                    graph_builder=builder,
                    node_features=node_feats_list[start:end],
                    targets=targets_list[start:end],
                    returns=returns[start:end],
                    dones=dones_list[start:end],
                )
            )
        if verbose:
            scen_name = f"{scen_dir.parent.name}/{scen_dir.name}"
            print(
                f"  [BC collect] {scen_name}: {len(node_feats_list)} steps | "
                f"PID+ mean_r={float(np.mean(rewards_list)) / max(reward_scale, 1e-8):.4f}"
            )

    stats = {
        "bc_expert_steps": float(len(all_raw_rewards)),
        "bc_expert_mean_reward": float(np.mean(all_raw_rewards)) if all_raw_rewards else 0.0,
        "bc_num_chunks": float(len(all_chunks)),
    }
    return all_chunks, stats


def run_pid_plus_bc(
    model: HVACGraceModel,
    scenario_dirs: Sequence[Path],
    config: HVACGraceConfig,
    device: torch.device | str = "cpu",
    checkpoint_dir: Path | None = None,
    rng: random.Random | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Pre-train `model` via Behavior Cloning on `PIDWaterResetPolicy` (`PID+`)."""
    dev = torch.device(device)
    bc_cfg = config.bc
    seq_len = int(bc_cfg.seq_len if bc_cfg.seq_len is not None else config.ppo.seq_len)
    mb_chunks = max(
        1,
        int(
            bc_cfg.chunks_per_minibatch
            if bc_cfg.chunks_per_minibatch is not None
            else config.ppo.chunks_per_minibatch
        ),
    )
    shuffler = rng if rng is not None else random.Random(config.ppo.seed)

    t0 = time.time()
    if verbose:
        print(
            f"\n[BC] Collecting PID+ expert rollouts ({bc_cfg.steps_per_scenario} steps/scenario "
            f"across {len(scenario_dirs)} scenario(s))..."
        )
    chunks, collect_stats = _collect_pid_plus_chunks(
        scenario_dirs=scenario_dirs,
        config=config,
        device=dev,
        seq_len=seq_len,
        verbose=verbose,
    )
    if not chunks:
        return {"enabled": True, "epochs": 0, **collect_stats}

    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(bc_cfg.learning_rate), eps=1e-5
    )
    mask_off = bool(model.model_config.mask_off_continuous_actions)
    epoch_history: list[dict[str, float]] = []

    model.train()
    for epoch in range(1, max(1, int(bc_cfg.epochs)) + 1):
        order = list(range(len(chunks)))
        shuffler.shuffle(order)

        ep_cont: list[float] = []
        ep_disc: list[float] = []
        ep_val: list[float] = []
        ep_tot: list[float] = []

        for start in range(0, len(order), mb_chunks):
            batch = [chunks[i] for i in order[start : start + mb_chunks]]
            optimizer.zero_grad(set_to_none=True)

            total_cont = torch.zeros((), device=dev)
            total_disc = torch.zeros((), device=dev)
            total_val = torch.zeros((), device=dev)
            total_steps = 0

            for chunk in batch:
                hidden = model.init_hidden(chunk.graph_builder.topology.num_nodes_by_type, device=dev)
                for t, (nf, tgt) in enumerate(zip(chunk.node_features, chunk.targets)):
                    if t > 0 and chunk.dones[t - 1]:
                        hidden = model.init_hidden(
                            chunk.graph_builder.topology.num_nodes_by_type, device=dev
                        )
                    graph = chunk.graph_builder.build_from_node_features(nf, device=dev)
                    dist, val, hidden = model.forward_step(
                        graph=graph,
                        prev_hidden=hidden,
                        topology=chunk.graph_builder.topology,
                    )
                    out = dist.outputs

                    # Targets on device
                    t_zone_c = torch.as_tensor(tgt.zone_continuous, dtype=torch.float32, device=dev)
                    t_ahu_c = torch.as_tensor(tgt.ahu_continuous, dtype=torch.float32, device=dev)
                    t_ahu_d = torch.as_tensor(tgt.ahu_discrete, dtype=torch.float32, device=dev).reshape(-1)
                    t_hws_c = torch.as_tensor(tgt.hws_continuous, dtype=torch.float32, device=dev).reshape(1, -1)
                    t_hws_d = torch.as_tensor(tgt.hws_discrete, dtype=torch.float32, device=dev).reshape(-1)
                    t_ret = torch.tensor(float(chunk.returns[t]), dtype=torch.float32, device=dev)

                    # Continuous MSE on tanh(mu) (respecting OFF-masking on AHU/HWS)
                    cont_terms: list[torch.Tensor] = []
                    if out.zone_mu.numel() > 0:
                        cont_terms.append(F.mse_loss(torch.tanh(out.zone_mu), t_zone_c))
                    if out.ahu_mu.numel() > 0:
                        ahu_sq = (torch.tanh(out.ahu_mu) - t_ahu_c) ** 2
                        if mask_off:
                            m = t_ahu_d.unsqueeze(-1)
                            denom = (m.sum() * float(ahu_sq.shape[-1])).clamp(min=1.0)
                            cont_terms.append((ahu_sq * m).sum() / denom)
                        else:
                            cont_terms.append(ahu_sq.mean())
                    if out.hws_mu.numel() > 0:
                        hws_sq = (torch.tanh(out.hws_mu) - t_hws_c) ** 2
                        if mask_off:
                            m = t_hws_d.unsqueeze(-1)
                            denom = (m.sum() * float(hws_sq.shape[-1])).clamp(min=1.0)
                            cont_terms.append((hws_sq * m).sum() / denom)
                        else:
                            cont_terms.append(hws_sq.mean())
                    step_cont = (
                        torch.stack(cont_terms).mean()
                        if cont_terms
                        else torch.zeros((), device=dev)
                    )

                    # Discrete BCE on AHU & HWS run commands
                    disc_terms: list[torch.Tensor] = []
                    if out.ahu_discrete_logits.numel() > 0:
                        disc_terms.append(
                            F.binary_cross_entropy_with_logits(out.ahu_discrete_logits, t_ahu_d)
                        )
                    if out.hws_discrete_logits.numel() > 0:
                        disc_terms.append(
                            F.binary_cross_entropy_with_logits(out.hws_discrete_logits, t_hws_d)
                        )
                    step_disc = (
                        torch.stack(disc_terms).mean()
                        if disc_terms
                        else torch.zeros((), device=dev)
                    )

                    step_val = 0.5 * (val - t_ret) ** 2

                    total_cont = total_cont + step_cont
                    total_disc = total_disc + step_disc
                    total_val = total_val + step_val
                    total_steps += 1

            denom = float(max(total_steps, 1))
            mean_cont = total_cont / denom
            mean_disc = total_disc / denom
            mean_val = total_val / denom
            loss = (
                float(bc_cfg.continuous_loss_coef) * mean_cont
                + float(bc_cfg.discrete_loss_coef) * mean_disc
                + float(bc_cfg.value_loss_coef) * mean_val
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), float(bc_cfg.max_grad_norm))
            optimizer.step()

            ep_cont.append(float(mean_cont.detach().cpu().item()))
            ep_disc.append(float(mean_disc.detach().cpu().item()))
            ep_val.append(float(mean_val.detach().cpu().item()))
            ep_tot.append(float(loss.detach().cpu().item()))

        rec = {
            "epoch": float(epoch),
            "total_loss": float(np.mean(ep_tot)),
            "cont_mse": float(np.mean(ep_cont)),
            "disc_bce": float(np.mean(ep_disc)),
            "val_mse": float(np.mean(ep_val)),
        }
        epoch_history.append(rec)
        if verbose:
            print(
                f"  [BC Epoch {epoch:3d}/{bc_cfg.epochs}] "
                f"loss={rec['total_loss']:.4f} | cont_mse={rec['cont_mse']:.4f} "
                f"| disc_bce={rec['disc_bce']:.4f} | val_mse={rec['val_mse']:.4f}"
            )

    if bc_cfg.post_bc_log_std is not None:
        _set_post_bc_log_std(model, bc_cfg.post_bc_log_std)

    bc_ckpt_str: str | None = None
    if bc_cfg.save_bc_checkpoint and checkpoint_dir is not None:
        from proposal_model.rl.trainer import save_checkpoint

        bc_path = save_checkpoint(
            Path(checkpoint_dir) / "hvac_grace_bc.pt",
            model=model,
            config=config,
            optimizer=None,
            global_step=0,
            extra={"bc_final": epoch_history[-1], **collect_stats},
        )
        bc_ckpt_str = str(bc_path)
        if verbose:
            print(f"[BC] Saved warm-start checkpoint to {bc_path} ({time.time() - t0:.1f}s)\n")

    return {
        "enabled": True,
        "epochs": len(epoch_history),
        "elapsed_sec": time.time() - t0,
        "bc_checkpoint": bc_ckpt_str,
        **collect_stats,
        "history": epoch_history,
    }
