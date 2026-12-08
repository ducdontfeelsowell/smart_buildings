"""Sequence-preserving Recurrent Rollout Buffer supporting variable-sized building graphs.

Each `RolloutTrajectory` belongs to one building topology (and references its
static `BuildingGraphBuilder`), storing compact per-timestep node features,
actions, authoritative simulator rewards, episode boundary flags, values,
log-probabilities, and detached initial hidden states for truncated BPTT.

Multiple trajectories from DIFFERENT buildings (with different zone/AHU counts
and graph topologies) can be collected into a single `MultiTopologyRolloutBuffer`
and mixed seamlessly during Recurrent PPO updates.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from proposal_model.graph.builder import BuildingGraphBuilder
from proposal_model.models.graph_gru import HiddenStateDict
from proposal_model.rl.distributions import HybridActionSample


def detach_hidden_to_cpu(hidden: HiddenStateDict) -> HiddenStateDict:
    return {nt: h.detach().cpu().clone() for nt, h in hidden.items()}


def move_hidden(hidden: HiddenStateDict, device: torch.device | str) -> HiddenStateDict:
    return {nt: h.to(device) for nt, h in hidden.items()}


@dataclass
class SequenceChunk:
    """Contiguous temporal slice of one building's trajectory for truncated BPTT."""

    graph_builder: BuildingGraphBuilder
    node_features: list[dict[str, np.ndarray]]
    actions: list[HybridActionSample]
    dones: list[bool]
    old_log_probs: np.ndarray  # [L]
    old_values: np.ndarray  # [L]
    advantages: np.ndarray  # [L]
    returns: np.ndarray  # [L]
    initial_hidden: HiddenStateDict  # detached hidden state at burn-in/chunk start (CPU)
    burn_in_node_features: list[dict[str, np.ndarray]] = field(default_factory=list)
    burn_in_dones: list[bool] = field(default_factory=list)


@dataclass
class RolloutTrajectory:
    """Single-building rollout sequence with GAE computation and chunk slicing."""

    scenario_name: str
    graph_builder: BuildingGraphBuilder
    node_features: list[dict[str, np.ndarray]] = field(default_factory=list)
    actions: list[HybridActionSample] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    dones: list[bool] = field(default_factory=list)
    log_probs: list[float] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    # Hidden state entering timestep t (detached on CPU) so any chunk boundary t0
    # has the exact recurrent state that generated the rollout.
    pre_step_hiddens: list[HiddenStateDict] = field(default_factory=list)

    advantages: np.ndarray | None = None
    returns: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.rewards)

    def add(
        self,
        node_features: dict[str, np.ndarray],
        action: HybridActionSample,
        reward: float,
        done: bool,
        log_prob: float,
        value: float,
        pre_step_hidden: HiddenStateDict,
    ) -> None:
        self.node_features.append(node_features)
        self.actions.append(action.detach().to("cpu"))
        self.rewards.append(float(reward))
        self.dones.append(bool(done))
        self.log_probs.append(float(log_prob))
        self.values.append(float(value))
        self.pre_step_hiddens.append(detach_hidden_to_cpu(pre_step_hidden))

    def compute_gae(
        self,
        last_value: float,
        last_done: bool,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> None:
        """Compute Generalized Advantage Estimation respecting episode boundaries."""
        T = len(self.rewards)
        adv = np.zeros(T, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(T)):
            if t == T - 1:
                next_nonterminal = 0.0 if last_done else 1.0
                next_value = float(last_value)
            else:
                next_nonterminal = 0.0 if self.dones[t] else 1.0
                next_value = self.values[t + 1]
            delta = (
                self.rewards[t]
                + gamma * next_value * next_nonterminal
                - self.values[t]
            )
            last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
            adv[t] = last_gae

        values_arr = np.asarray(self.values, dtype=np.float32)
        self.advantages = adv
        self.returns = adv + values_arr

    def slice_chunks(
        self, seq_len: int, burn_in_steps: int = 0
    ) -> list[SequenceChunk]:
        """Slice trajectory into contiguous chunks of at most `seq_len` steps.

        Chunks never cross building boundaries. If `burn_in_steps > 0`, up to
        `burn_in_steps` preceding timesteps are attached to warm up the recurrent
        hidden state with `torch.no_grad()` before computing loss on the chunk.
        If an episode ended inside a burn-in or main chunk at step `t`,
        `dones[t] == True` signals `HVACGraceModel.evaluate_sequence` to zero the
        hidden state before step `t + 1`.
        """
        if self.advantages is None or self.returns is None:
            raise RuntimeError("Call compute_gae() before slicing rollout chunks.")

        T = len(self)
        if T == 0:
            return []

        logp_arr = np.asarray(self.log_probs, dtype=np.float32)
        val_arr = np.asarray(self.values, dtype=np.float32)

        chunks: list[SequenceChunk] = []
        step = max(1, int(seq_len))
        burn_in = max(0, int(burn_in_steps))
        for start in range(0, T, step):
            end = min(start + step, T)
            b_start = max(0, start - burn_in)
            chunks.append(
                SequenceChunk(
                    graph_builder=self.graph_builder,
                    node_features=self.node_features[start:end],
                    actions=self.actions[start:end],
                    dones=self.dones[start:end],
                    old_log_probs=logp_arr[start:end],
                    old_values=val_arr[start:end],
                    advantages=self.advantages[start:end],
                    returns=self.returns[start:end],
                    initial_hidden=self.pre_step_hiddens[b_start],
                    burn_in_node_features=self.node_features[b_start:start],
                    burn_in_dones=self.dones[b_start:start],
                )
            )
        return chunks


class MultiTopologyRolloutBuffer:
    """Aggregates `RolloutTrajectory` segments across one or more buildings."""

    def __init__(self) -> None:
        self.trajectories: list[RolloutTrajectory] = []

    def add_trajectory(self, traj: RolloutTrajectory) -> None:
        if len(traj) > 0:
            self.trajectories.append(traj)

    def clear(self) -> None:
        self.trajectories.clear()

    @property
    def total_steps(self) -> int:
        return sum(len(t) for t in self.trajectories)

    def build_chunks(
        self,
        seq_len: int,
        normalize_advantages: bool = True,
        burn_in_steps: int = 0,
    ) -> list[SequenceChunk]:
        """Return sequence chunks across all collected building topologies."""
        chunks: list[SequenceChunk] = []
        for traj in self.trajectories:
            chunks.extend(traj.slice_chunks(seq_len=seq_len, burn_in_steps=burn_in_steps))

        if normalize_advantages and chunks:
            all_adv = np.concatenate([c.advantages for c in chunks], axis=0)
            mean = float(np.mean(all_adv))
            std = float(np.std(all_adv))
            if std > 1e-8:
                for c in chunks:
                    c.advantages = (c.advantages - mean) / (std + 1e-8)
        return chunks
