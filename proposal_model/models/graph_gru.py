"""Stage 2: Integrated Spatial-Temporal Processing via Graph RNN (GraphGRUCell).

Faithfully implements Equations (1)–(7) of:
    "HVAC-GRACE: Transferable Building Control via Graph Recurrent Neural Networks"

Equations:
    r_raw^t = HeteroGNN_reset(x^t, E)                          (1)
    z_raw^t = HeteroGNN_update(x^t, E)                         (2)
    n_raw^t = HeteroGNN_new(x^t, E)                            (3)

    r_v^t   = sigmoid(r_raw,v^t + W_r^(type(v)) h_v^(t-1))     (4)
    z_v^t   = sigmoid(z_raw,v^t + W_z^(type(v)) h_v^(t-1))     (5)
    h~_v^t  = tanh(n_raw,v^t + r_v^t * W_h^(type(v)) h_v^(t-1))(6)
    h_v^t   = (1 - z_v^t) * h~_v^t + z_v^t * h_v^(t-1)         (7)

Note that each GRU gate uses its OWN dedicated K-layer `HeteroGNN` and each node
type uses its own recurrent linear transforms (W_r, W_z, W_h), shared across all
nodes of that type for zero-shot transfer to arbitrary building topologies.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
import torch.nn as nn

from proposal_model.graph.schema import EdgeType
from proposal_model.models.hetero_gnn import HeteroGNN

HiddenStateDict = dict[str, torch.Tensor]


class GraphGRUCell(nn.Module):
    """Heterogeneous Graph GRU Cell implementing HVAC-GRACE Eqs. (1)-(7)."""

    def __init__(
        self,
        node_types: Sequence[str],
        edge_types: Sequence[EdgeType],
        hidden_dim: int = 64,
        num_mp_layers: int = 2,
        msg_hidden_dim: int = 64,
        msg_num_layers: int = 2,
        update_hidden_dim: int = 64,
        update_num_layers: int = 2,
        message_mode: str = "source_only",
        aggregation: str = "mean",
        gat_heads: int = 4,
        activation: str = "silu",
        use_layer_norm: bool = True,
        use_residual_mp: bool = True,
        gate_gnn_input_mode: str = "x_only",
        recurrent_mp_mode: str = "local_linear",
        update_gate_bias_init: float | None = 1.0,
        edge_attr_dims: Mapping[EdgeType, int] | None = None,
    ) -> None:
        super().__init__()
        if gate_gnn_input_mode not in ("x_only", "x_plus_h"):
            raise ValueError(
                f"Unsupported gate_gnn_input_mode {gate_gnn_input_mode!r}; "
                "expected 'x_only' or 'x_plus_h'."
            )
        if recurrent_mp_mode not in ("local_linear", "dcrnn"):
            raise ValueError(
                f"Unsupported recurrent_mp_mode {recurrent_mp_mode!r}; "
                "expected 'local_linear' or 'dcrnn'."
            )

        self.node_types = tuple(node_types)
        self.edge_types = tuple(edge_types)
        self.hidden_dim = hidden_dim
        self.gate_gnn_input_mode = gate_gnn_input_mode
        self.recurrent_mp_mode = recurrent_mp_mode
        self.update_gate_bias_init = update_gate_bias_init

        gnn_kwargs = dict(
            node_types=self.node_types,
            edge_types=self.edge_types,
            hidden_dim=hidden_dim,
            num_layers=num_mp_layers,
            msg_hidden_dim=msg_hidden_dim,
            msg_num_layers=msg_num_layers,
            update_hidden_dim=update_hidden_dim,
            update_num_layers=update_num_layers,
            message_mode=message_mode,
            aggregation=aggregation,
            gat_heads=gat_heads,
            activation=activation,
            use_layer_norm=use_layer_norm,
            use_residual=use_residual_mp,
            edge_attr_dims=edge_attr_dims,
        )

        # Three distinct HeteroGNN modules for Reset, Update, and New/Candidate gates.
        self.gnn_reset = HeteroGNN(**gnn_kwargs)
        self.gnn_update = HeteroGNN(**gnn_kwargs)
        self.gnn_new = HeteroGNN(**gnn_kwargs)

        if recurrent_mp_mode == "local_linear":
            # Exact Paper Eqs. (4)-(6): type-specific local projections W_r, W_z, W_h.
            self.W_r = nn.ModuleDict(
                {nt: nn.Linear(hidden_dim, hidden_dim) for nt in self.node_types}
            )
            self.W_z = nn.ModuleDict(
                {nt: nn.Linear(hidden_dim, hidden_dim) for nt in self.node_types}
            )
            self.W_h = nn.ModuleDict(
                {nt: nn.Linear(hidden_dim, hidden_dim) for nt in self.node_types}
            )
            if update_gate_bias_init is not None:
                for linear in self.W_z.values():
                    nn.init.constant_(linear.bias, float(update_gate_bias_init))
            self.gnn_h_reset = None
            self.gnn_h_update = None
            self.gnn_h_new = None
            self.b_z = None
        else:
            # Optional true DCRNN-style spatial message passing on h^{t-1}.
            self.W_r = None
            self.W_z = None
            self.W_h = None
            self.gnn_h_reset = HeteroGNN(**gnn_kwargs)
            self.gnn_h_update = HeteroGNN(**gnn_kwargs)
            self.gnn_h_new = HeteroGNN(**gnn_kwargs)
            init_val = float(update_gate_bias_init) if update_gate_bias_init is not None else 0.0
            self.b_z = nn.ParameterDict(
                {
                    nt: nn.Parameter(torch.full((hidden_dim,), init_val))
                    for nt in self.node_types
                }
            )

    def init_hidden(
        self,
        num_nodes: Mapping[str, int],
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> HiddenStateDict:
        """Initialize zero recurrent hidden states `{h_v^0}` for a new building/episode."""
        return {
            nt: torch.zeros((int(n), self.hidden_dim), device=device, dtype=dtype)
            for nt, n in num_nodes.items()
        }

    def forward(
        self,
        x_t: Mapping[str, torch.Tensor],
        edge_index: Mapping[EdgeType, torch.Tensor],
        prev_hidden: Mapping[str, torch.Tensor] | None = None,
        edge_attr: Mapping[EdgeType, torch.Tensor] | None = None,
    ) -> HiddenStateDict:
        """Execute one spatial-temporal Graph GRU step."""
        if prev_hidden is None:
            prev_h: dict[str, torch.Tensor] = {
                nt: torch.zeros_like(feat) for nt, feat in x_t.items()
            }
        else:
            prev_h = {}
            for nt, feat in x_t.items():
                if nt in prev_hidden:
                    if prev_hidden[nt].shape != feat.shape:
                        raise ValueError(
                            f"Hidden state shape {prev_hidden[nt].shape} for {nt!r} "
                            f"does not match input shape {feat.shape}."
                        )
                    prev_h[nt] = prev_hidden[nt]
                else:
                    prev_h[nt] = torch.zeros_like(feat)

        # Gate GNN input choice (Paper Eqs. 1-3: "x_only"; ablation: "x_plus_h").
        if self.gate_gnn_input_mode == "x_only":
            gnn_input = x_t
        else:
            gnn_input = {nt: x_t[nt] + prev_h[nt] for nt in x_t}

        # Equations (1)-(3): Spatial heterogeneous message passing per GRU gate.
        r_raw = self.gnn_reset(gnn_input, edge_index, edge_attr)
        z_raw = self.gnn_update(gnn_input, edge_index, edge_attr)
        n_raw = self.gnn_new(gnn_input, edge_index, edge_attr)

        if self.recurrent_mp_mode == "dcrnn":
            assert self.gnn_h_reset is not None
            assert self.gnn_h_update is not None
            assert self.gnn_h_new is not None
            assert self.b_z is not None
            r_rec = self.gnn_h_reset(prev_h, edge_index, edge_attr)
            z_rec = self.gnn_h_update(prev_h, edge_index, edge_attr)
            n_rec = self.gnn_h_new(prev_h, edge_index, edge_attr)
        else:
            r_rec = z_rec = n_rec = None

        # Equations (4)-(7): Type-specific GRU temporal memory update per node.
        next_hidden: HiddenStateDict = {}
        for nt in x_t:
            h_prev = prev_h[nt]
            if h_prev.shape[0] == 0:
                next_hidden[nt] = h_prev
                continue

            if self.recurrent_mp_mode == "local_linear":
                assert self.W_r is not None and self.W_z is not None and self.W_h is not None
                r_t = torch.sigmoid(r_raw[nt] + self.W_r[nt](h_prev))
                z_t = torch.sigmoid(z_raw[nt] + self.W_z[nt](h_prev))
                h_tilde = torch.tanh(n_raw[nt] + r_t * self.W_h[nt](h_prev))
            else:
                assert r_rec is not None and z_rec is not None and n_rec is not None
                assert self.b_z is not None
                r_t = torch.sigmoid(r_raw[nt] + r_rec[nt])
                z_t = torch.sigmoid(z_raw[nt] + z_rec[nt] + self.b_z[nt])
                h_tilde = torch.tanh(n_raw[nt] + r_t * n_rec[nt])

            h_t = (1.0 - z_t) * h_tilde + z_t * h_prev
            next_hidden[nt] = h_t

        return next_hidden


class StackedGraphGRU(nn.Module):
    """Optional multi-layer vertical stack of `GraphGRUCell`s (default `num_layers=1`).

    Hidden state representation stays a single `HiddenStateDict` (`dict[str, Tensor]`):
      - `num_layers == 1`: `{nt: [N_nt, D]}` (exact original shape)
      - `num_layers > 1` : `{nt: [L, N_nt, D]}` (layer-stacked tensor per node type)
    """

    def __init__(
        self,
        num_layers: int = 1,
        **cell_kwargs,
    ) -> None:
        super().__init__()
        self.num_layers = max(1, int(num_layers))
        self.cells = nn.ModuleList(
            [GraphGRUCell(**cell_kwargs) for _ in range(self.num_layers)]
        )
        self.hidden_dim = self.cells[0].hidden_dim

    # Convenience accessors to layer 0 gates for introspection / backwards compatibility.
    @property
    def gnn_reset(self) -> HeteroGNN:
        return self.cells[0].gnn_reset

    @property
    def gnn_update(self) -> HeteroGNN:
        return self.cells[0].gnn_update

    @property
    def gnn_new(self) -> HeteroGNN:
        return self.cells[0].gnn_new

    def init_hidden(
        self,
        num_nodes: Mapping[str, int],
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> HiddenStateDict:
        if self.num_layers == 1:
            return self.cells[0].init_hidden(num_nodes, device=device, dtype=dtype)
        return {
            nt: torch.zeros(
                (self.num_layers, int(n), self.hidden_dim), device=device, dtype=dtype
            )
            for nt, n in num_nodes.items()
        }

    def forward(
        self,
        x_t: Mapping[str, torch.Tensor],
        edge_index: Mapping[EdgeType, torch.Tensor],
        prev_hidden: Mapping[str, torch.Tensor] | None = None,
        edge_attr: Mapping[EdgeType, torch.Tensor] | None = None,
    ) -> tuple[HiddenStateDict, HiddenStateDict]:
        """Return `(top_layer_output, full_next_hidden)`."""
        if self.num_layers == 1:
            h_out = self.cells[0](x_t, edge_index, prev_hidden, edge_attr=edge_attr)
            return h_out, h_out

        cur_input = x_t
        layer_outputs: list[HiddenStateDict] = []
        for layer_idx, cell in enumerate(self.cells):
            if prev_hidden is None:
                prev_l = None
            else:
                prev_l = {
                    nt: prev_hidden[nt][layer_idx]
                    for nt in cur_input
                    if nt in prev_hidden
                }
            h_l = cell(cur_input, edge_index, prev_l, edge_attr=edge_attr)
            layer_outputs.append(h_l)
            cur_input = h_l

        stacked_hidden: HiddenStateDict = {
            nt: torch.stack([lo[nt] for lo in layer_outputs], dim=0)
            for nt in x_t
        }
        return layer_outputs[-1], stacked_hidden
