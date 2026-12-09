"""Graph-level Critic / Value Function V_phi for PPO training.

Reads out a scalar state value estimate from the shared heterogeneous Graph RNN
hidden states using a permutation-invariant per-node-type pooling operator followed
by an MLP, guaranteeing identical parameter dimensions across buildings of any size.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
import torch.nn as nn

from proposal_model.models.encoders import make_activation
from proposal_model.models.hetero_gnn import _build_mlp


class GraphCritic(nn.Module):
    """Permutation-invariant heterogeneous graph readout critic V_phi(h^t).

    Supports two readout modes (configured via `ModelConfig.critic_mode`):
      - `"additive"` (default): applies a type-specific scalar MLP `V_nt(h_v^t)` to
        every node BEFORE reducing (`mean` per node type) and summing across types:
            V(s) = sum_{nt} mean_{v in V_nt} V_nt(h_v^t)
        Scoring each zone before averaging preserves nonlinear outlier-zone penalties
        while staying scale-invariant across buildings of different sizes.
      - `"monolithic"`: pools each node type via `pooling` ("mean", "sum", "mean_max",
        or "attention"), concatenates across node types, and passes through one MLP.
    """

    def __init__(
        self,
        node_types: Sequence[str],
        hidden_dim: int = 64,
        critic_hidden_dim: int = 64,
        critic_num_layers: int = 2,
        critic_mode: str = "additive",
        pooling: str = "mean_max",
        activation: str = "silu",
    ) -> None:
        super().__init__()
        if critic_mode not in ("additive", "monolithic"):
            raise ValueError(
                f"Unsupported critic_mode {critic_mode!r}; expected 'additive' or 'monolithic'."
            )
        if pooling not in ("mean", "sum", "mean_max", "attention"):
            raise ValueError(
                f"Unsupported critic pooling {pooling!r}; expected one of "
                "'mean', 'sum', 'mean_max', 'attention'."
            )

        self.node_types = tuple(node_types)
        self.hidden_dim = hidden_dim
        self.critic_mode = critic_mode
        self.pooling = pooling

        if critic_mode == "additive":
            self.node_value_heads = nn.ModuleDict(
                {
                    nt: _build_mlp(
                        in_dim=hidden_dim,
                        hidden_dim=critic_hidden_dim,
                        out_dim=1,
                        num_layers=max(1, critic_num_layers + 1),
                        activation=activation,
                    )
                    for nt in self.node_types
                }
            )
            for head in self.node_value_heads.values():
                nn.init.orthogonal_(head[-1].weight, gain=1.0)
                nn.init.zeros_(head[-1].bias)
            self.attn_gates = None
            self.mlp = None
        else:
            per_type_dim = 2 * hidden_dim if pooling == "mean_max" else hidden_dim
            total_in_dim = len(self.node_types) * per_type_dim

            if pooling == "attention":
                self.attn_gates = nn.ModuleDict(
                    {nt: nn.Linear(hidden_dim, 1) for nt in self.node_types}
                )
            else:
                self.attn_gates = None

            self.mlp = _build_mlp(
                in_dim=total_in_dim,
                hidden_dim=critic_hidden_dim,
                out_dim=1,
                num_layers=max(1, critic_num_layers + 1),
                activation=activation,
            )
            nn.init.orthogonal_(self.mlp[-1].weight, gain=1.0)
            nn.init.zeros_(self.mlp[-1].bias)
            self.node_value_heads = None

    def _pool_type(self, nt: str, h: torch.Tensor | None, ref_tensor: torch.Tensor) -> torch.Tensor:
        out_dim = 2 * self.hidden_dim if self.pooling == "mean_max" else self.hidden_dim
        if h is None or h.shape[0] == 0:
            return ref_tensor.new_zeros((out_dim,))

        if self.pooling == "mean":
            return h.mean(dim=0)
        if self.pooling == "sum":
            return h.sum(dim=0)
        if self.pooling == "mean_max":
            return torch.cat([h.mean(dim=0), h.max(dim=0).values], dim=-1)
        if self.pooling == "attention":
            assert self.attn_gates is not None
            scores = self.attn_gates[nt](h).squeeze(-1)
            weights = torch.softmax(scores, dim=0).unsqueeze(-1)
            return (weights * h).sum(dim=0)
        raise ValueError(f"Unsupported pooling {self.pooling!r}")

    def forward(self, hidden_dict: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Compute scalar value estimate from heterogeneous node hidden states."""
        ref_tensor = next(iter(hidden_dict.values()))

        if self.critic_mode == "additive":
            assert self.node_value_heads is not None
            total_val = ref_tensor.new_zeros(())
            for nt in self.node_types:
                h = hidden_dict.get(nt)
                if h is None or h.shape[0] == 0:
                    continue
                node_vals = self.node_value_heads[nt](h).squeeze(-1)  # [N_nt]
                total_val = total_val + node_vals.mean()
            return total_val

        assert self.mlp is not None
        pooled = [
            self._pool_type(nt, hidden_dict.get(nt), ref_tensor)
            for nt in self.node_types
        ]
        graph_emb = torch.cat(pooled, dim=-1)
        return self.mlp(graph_emb).squeeze(-1)

    def forward_batched(
        self,
        hidden_dict: Mapping[str, torch.Tensor],
        node_counts_per_graph: Sequence[Mapping[str, int]],
    ) -> torch.Tensor:
        """Compute `[B]` per-graph scalar values from a disjoint-union batch of `B` graphs.

        Mathematically equivalent to calling `forward()` on each individual graph.
        """
        B = len(node_counts_per_graph)
        ref_tensor = next(iter(hidden_dict.values()))
        if B == 0:
            return ref_tensor.new_zeros((0,))

        if self.critic_mode == "additive":
            assert self.node_value_heads is not None
            per_graph_vals = [ref_tensor.new_zeros(()) for _ in range(B)]
            for nt in self.node_types:
                h = hidden_dict.get(nt)
                if h is None or h.shape[0] == 0:
                    continue
                # One batched MLP forward pass across all B graphs for node type `nt`.
                all_node_vals = self.node_value_heads[nt](h).squeeze(-1)  # [N_total]
                offset = 0
                for b in range(B):
                    n_b = int(node_counts_per_graph[b].get(nt, 0))
                    if n_b > 0:
                        per_graph_vals[b] = per_graph_vals[b] + all_node_vals[offset : offset + n_b].mean()
                        offset += n_b
            return torch.stack(per_graph_vals, dim=0)

        # Monolithic mode: pool per-graph slices and run one batched MLP forward pass.
        assert self.mlp is not None
        offsets = {nt: 0 for nt in self.node_types}
        graph_embs: list[torch.Tensor] = []
        for b in range(B):
            pooled_b: list[torch.Tensor] = []
            for nt in self.node_types:
                n_b = int(node_counts_per_graph[b].get(nt, 0))
                h = hidden_dict.get(nt)
                if h is None or n_b == 0:
                    pooled_b.append(self._pool_type(nt, None, ref_tensor))
                else:
                    off = offsets[nt]
                    pooled_b.append(self._pool_type(nt, h[off : off + n_b], ref_tensor))
                    offsets[nt] = off + n_b
            graph_embs.append(torch.cat(pooled_b, dim=-1))
        return self.mlp(torch.stack(graph_embs, dim=0)).squeeze(-1)
