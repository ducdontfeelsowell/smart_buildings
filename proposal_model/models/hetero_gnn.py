"""Modular Heterogeneous Message-Passing GNN (HeteroGNN) in pure PyTorch.

Implements Paper Section 2.3's heterogeneous message passing:
    1. Relation-specific message computation:
       m_{u->v} = f_msg^(type(u), rel, type(v))(h_u)
    2. Destination-node aggregation:
       m_bar_v = AGG({m_{u->v} : u in N(v)})
    3. Destination-type-specific node update:
       h_v' = f_update^(type(v))(h_v, m_bar_v)

Implemented with pure PyTorch tensor indexing (`index_add_` / `scatter_reduce_`)
so no external graph library (e.g. PyG) is needed in offline Kaggle notebooks.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
import torch.nn as nn

from proposal_model.graph.schema import EdgeType
from proposal_model.models.encoders import make_activation


def _edge_key(edge_type: EdgeType) -> str:
    """Convert `(src_type, rel, dst_type)` tuple to valid `nn.ModuleDict` key."""
    return f"{edge_type[0]}__{edge_type[1]}__{edge_type[2]}"


def _build_mlp(
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    num_layers: int,
    activation: str,
) -> nn.Sequential:
    """Build a configurable-depth MLP (num_layers >= 1)."""
    n_layers = max(1, int(num_layers))
    if n_layers == 1:
        return nn.Sequential(nn.Linear(in_dim, out_dim))
    layers: list[nn.Module] = []
    cur = in_dim
    for i in range(n_layers):
        is_last = i == n_layers - 1
        nxt = out_dim if is_last else hidden_dim
        layers.append(nn.Linear(cur, nxt))
        if not is_last:
            layers.append(make_activation(activation))
        cur = nxt
    return nn.Sequential(*layers)


class HeteroMessagePassingLayer(nn.Module):
    """Single heterogeneous graph message-passing layer with pluggable AGG and MLPs."""

    def __init__(
        self,
        node_types: Sequence[str],
        edge_types: Sequence[EdgeType],
        hidden_dim: int = 64,
        msg_hidden_dim: int = 64,
        msg_num_layers: int = 2,
        update_hidden_dim: int = 64,
        update_num_layers: int = 2,
        message_mode: str = "source_only",
        aggregation: str = "mean",
        gat_heads: int = 4,
        activation: str = "silu",
        use_layer_norm: bool = True,
        use_residual: bool = True,
        edge_attr_dims: Mapping[EdgeType, int] | None = None,
    ) -> None:
        super().__init__()
        if aggregation not in ("mean", "sum", "max", "gat"):
            raise ValueError(
                f"Unsupported aggregation {aggregation!r}; "
                "expected 'mean', 'sum', 'max', or 'gat'."
            )
        if message_mode not in ("source_only", "pairwise"):
            raise ValueError(
                f"Unsupported message_mode {message_mode!r}; "
                "expected 'source_only' or 'pairwise'."
            )
        if aggregation == "gat" and hidden_dim % gat_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by gat_heads ({gat_heads})."
            )

        self.node_types = tuple(node_types)
        self.edge_types = tuple(edge_types)
        self.hidden_dim = hidden_dim
        self.message_mode = message_mode
        self.aggregation = aggregation
        self.gat_heads = int(gat_heads)
        self.head_dim = hidden_dim // self.gat_heads if aggregation == "gat" else hidden_dim
        self.use_residual = use_residual
        self.edge_attr_dims: dict[EdgeType, int] = {
            et: int(edge_attr_dims.get(et, 0)) if edge_attr_dims else 0
            for et in self.edge_types
        }

        # TODO(HUMAN-REVIEW):
        # Message passing design (Prompt Section 5.D):
        # Configurable in `ModelConfig`:
        #   - `message_mode`: "source_only" (paper f_msg(h_u)) or "pairwise" ([h_u, h_v, h_u - h_v])
        #   - `aggregation`: "mean" (default), "sum", "max", or "gat" (multi-head GATv2 attention)
        #   - `msg_num_layers`, `update_num_layers`, `msg_hidden_dim`, `update_hidden_dim`
        node_msg_mult = 3 if message_mode == "pairwise" else 1
        self.msg_fns = nn.ModuleDict(
            {
                _edge_key(et): _build_mlp(
                    in_dim=node_msg_mult * hidden_dim + self.edge_attr_dims[et],
                    hidden_dim=msg_hidden_dim,
                    out_dim=hidden_dim,
                    num_layers=msg_num_layers,
                    activation=activation,
                )
                for et in self.edge_types
            }
        )

        # GATv2-style multi-head attention parameters when aggregation == "gat":
        # e_{u->v, h} = a_h^T LeakyReLU(W_q^(dst) h_v + m_{u->v})
        if aggregation == "gat":
            self.gat_dst_proj = nn.ModuleDict(
                {nt: nn.Linear(hidden_dim, hidden_dim, bias=False) for nt in self.node_types}
            )
            self.gat_attn_vec = nn.ParameterDict(
                {
                    nt: nn.Parameter(torch.empty(self.gat_heads, self.head_dim))
                    for nt in self.node_types
                }
            )
            for param in self.gat_attn_vec.values():
                nn.init.xavier_uniform_(param)
            self.gat_leaky_relu = nn.LeakyReLU(0.2)
        else:
            self.gat_dst_proj = None
            self.gat_attn_vec = None
            self.gat_leaky_relu = None

        self.update_fns = nn.ModuleDict(
            {
                nt: _build_mlp(
                    in_dim=2 * hidden_dim,
                    hidden_dim=update_hidden_dim,
                    out_dim=hidden_dim,
                    num_layers=update_num_layers,
                    activation=activation,
                )
                for nt in self.node_types
            }
        )

        self.norms = (
            nn.ModuleDict({nt: nn.LayerNorm(hidden_dim) for nt in self.node_types})
            if use_layer_norm
            else None
        )

    def forward(
        self,
        h_dict: Mapping[str, torch.Tensor],
        edge_index_dict: Mapping[EdgeType, torch.Tensor],
        edge_attr_dict: Mapping[EdgeType, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run one round of typed message passing over the heterogeneous graph."""
        # Collect incoming messages grouped by destination node type.
        incoming_msgs: dict[str, list[torch.Tensor]] = {nt: [] for nt in h_dict}
        incoming_dsts: dict[str, list[torch.Tensor]] = {nt: [] for nt in h_dict}

        for et in self.edge_types:
            if et not in edge_index_dict:
                continue
            src_type, _, dst_type = et
            if src_type not in h_dict or dst_type not in h_dict:
                continue
            edge_index = edge_index_dict[et]
            if edge_index.numel() == 0:
                continue
            h_src = h_dict[src_type]
            h_dst = h_dict[dst_type]
            if h_src.shape[0] == 0 or h_dst.shape[0] == 0:
                continue

            src_idx = edge_index[0]
            dst_idx = edge_index[1]
            h_u = h_src[src_idx]
            if self.message_mode == "pairwise":
                h_v_edge = h_dst[dst_idx]
                msg_in = torch.cat([h_u, h_v_edge, h_u - h_v_edge], dim=-1)
            else:
                msg_in = h_u

            attr_dim = self.edge_attr_dims[et]
            if attr_dim > 0:
                if edge_attr_dict is not None and et in edge_attr_dict:
                    e_attr = edge_attr_dict[et]
                    if e_attr.shape != (src_idx.shape[0], attr_dim):
                        raise ValueError(
                            f"Edge attr shape {tuple(e_attr.shape)} for {et} does not "
                            f"match expected ({src_idx.shape[0]}, {attr_dim})."
                        )
                else:
                    e_attr = msg_in.new_zeros((src_idx.shape[0], attr_dim))
                msg_in = torch.cat([msg_in, e_attr], dim=-1)
            messages = self.msg_fns[_edge_key(et)](msg_in)
            incoming_msgs[dst_type].append(messages)
            incoming_dsts[dst_type].append(dst_idx)

        out_dict: dict[str, torch.Tensor] = {}
        for nt, h_v in h_dict.items():
            num_nodes = h_v.shape[0]
            if num_nodes == 0:
                out_dict[nt] = h_v
                continue

            if incoming_msgs[nt]:
                all_msgs = torch.cat(incoming_msgs[nt], dim=0)
                all_dsts = torch.cat(incoming_dsts[nt], dim=0)
                agg = self._aggregate(all_msgs, all_dsts, num_nodes, dst_type=nt, h_dst=h_v)
            else:
                agg = torch.zeros_like(h_v)

            updated = self.update_fns[nt](torch.cat([h_v, agg], dim=-1))
            if self.use_residual:
                updated = h_v + updated
            if self.norms is not None:
                updated = self.norms[nt](updated)
            out_dict[nt] = updated

        return out_dict

    def _aggregate(
        self,
        messages: torch.Tensor,
        dst_indices: torch.Tensor,
        num_dst_nodes: int,
        dst_type: str,
        h_dst: torch.Tensor,
    ) -> torch.Tensor:
        dim = messages.shape[-1]
        if self.aggregation == "sum":
            out = messages.new_zeros((num_dst_nodes, dim))
            out.index_add_(0, dst_indices, messages)
            return out

        if self.aggregation == "mean":
            out = messages.new_zeros((num_dst_nodes, dim))
            out.index_add_(0, dst_indices, messages)
            deg = messages.new_zeros((num_dst_nodes, 1))
            ones = messages.new_ones((dst_indices.shape[0], 1))
            deg.index_add_(0, dst_indices, ones)
            return out / deg.clamp(min=1.0)

        if self.aggregation == "max":
            out = messages.new_full((num_dst_nodes, dim), float("-inf"))
            idx_exp = dst_indices.unsqueeze(-1).expand(-1, dim)
            out.scatter_reduce_(0, idx_exp, messages, reduce="amax", include_self=True)
            # Nodes with zero incoming edges would remain -inf; replace with 0.0.
            has_edge = torch.zeros(num_dst_nodes, dtype=torch.bool, device=messages.device)
            has_edge[dst_indices] = True
            return torch.where(has_edge.unsqueeze(-1), out, torch.zeros_like(out))

        if self.aggregation == "gat":
            assert self.gat_dst_proj is not None
            assert self.gat_attn_vec is not None
            assert self.gat_leaky_relu is not None

            num_edges = messages.shape[0]
            H, d_h = self.gat_heads, self.head_dim

            # Destination query projected per head: [E, H, d_h]
            q_dst = self.gat_dst_proj[dst_type](h_dst)[dst_indices].view(num_edges, H, d_h)
            m_heads = messages.view(num_edges, H, d_h)

            # GATv2 attention logits per edge & head: [E, H]
            attn_in = self.gat_leaky_relu(q_dst + m_heads)
            logits = (attn_in * self.gat_attn_vec[dst_type].unsqueeze(0)).sum(dim=-1)

            # Numerically stable segment softmax per destination node & head
            max_per_dst = logits.new_full((num_dst_nodes, H), float("-inf"))
            idx_h = dst_indices.unsqueeze(-1).expand(-1, H)
            max_per_dst.scatter_reduce_(0, idx_h, logits, reduce="amax", include_self=True)
            exp_scores = torch.exp(logits - max_per_dst[dst_indices])

            sum_exp = exp_scores.new_zeros((num_dst_nodes, H))
            sum_exp.index_add_(0, dst_indices, exp_scores)
            alpha = exp_scores / sum_exp[dst_indices].clamp(min=1e-12)  # [E, H]

            weighted = (m_heads * alpha.unsqueeze(-1)).reshape(num_edges, dim)
            out = messages.new_zeros((num_dst_nodes, dim))
            out.index_add_(0, dst_indices, weighted)
            return out

        raise ValueError(f"Unsupported aggregation {self.aggregation!r}")


class HeteroGNN(nn.Module):
    """K-layer Heterogeneous Message-Passing GNN (Paper default: K = 2)."""

    def __init__(
        self,
        node_types: Sequence[str],
        edge_types: Sequence[EdgeType],
        hidden_dim: int = 64,
        num_layers: int = 2,
        msg_hidden_dim: int = 64,
        msg_num_layers: int = 2,
        update_hidden_dim: int = 64,
        update_num_layers: int = 2,
        message_mode: str = "source_only",
        aggregation: str = "mean",
        gat_heads: int = 4,
        activation: str = "silu",
        use_layer_norm: bool = True,
        use_residual: bool = True,
        edge_attr_dims: Mapping[EdgeType, int] | None = None,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.layers = nn.ModuleList(
            [
                HeteroMessagePassingLayer(
                    node_types=node_types,
                    edge_types=edge_types,
                    hidden_dim=hidden_dim,
                    msg_hidden_dim=msg_hidden_dim,
                    msg_num_layers=msg_num_layers,
                    update_hidden_dim=update_hidden_dim,
                    update_num_layers=update_num_layers,
                    message_mode=message_mode,
                    aggregation=aggregation,
                    gat_heads=gat_heads,
                    activation=activation,
                    use_layer_norm=use_layer_norm,
                    use_residual=use_residual,
                    edge_attr_dims=edge_attr_dims,
                )
                for _ in range(max(1, num_layers))
            ]
        )

    def forward(
        self,
        x_dict: Mapping[str, torch.Tensor],
        edge_index_dict: Mapping[EdgeType, torch.Tensor],
        edge_attr_dict: Mapping[EdgeType, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        h = dict(x_dict)
        for layer in self.layers:
            h = layer(h, edge_index_dict, edge_attr_dict)
        return h
