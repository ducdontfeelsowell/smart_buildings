"""Stage 1: Type-specific input feature encoders (InputMLP) for HVAC-GRACE.

Paper Section 2.3 (Stage 1):
    x^t = InputMLP(parsed_obs)
Each node type has its own compact MLP projecting its raw entity features into
a shared hidden dimension `hidden_dim` (paper default: 64), preserving entity
heterogeneity while sharing weights across all nodes of the same type.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn as nn


def make_activation(name: str) -> nn.Module:
    key = name.lower()
    if key == "relu":
        return nn.ReLU()
    if key == "gelu":
        return nn.GELU()
    if key == "silu":
        return nn.SiLU()
    if key == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unsupported activation: {name!r}")


class TypeSpecificInputEncoders(nn.Module):
    """Per-node-type InputMLP bank mapping variable-sized node feature dicts to `hidden_dim`."""

    def __init__(
        self,
        node_input_dims: Mapping[str, int],
        hidden_dim: int = 64,
        encoder_hidden_dim: int = 64,
        num_layers: int = 2,
        activation: str = "silu",
        use_layer_norm: bool = True,
    ) -> None:
        super().__init__()
        self.node_input_dims = dict(node_input_dims)
        self.hidden_dim = hidden_dim

        # TODO(HUMAN-REVIEW):
        # InputMLP internal architecture (Prompt Section 5.D):
        # The paper specifies type-specific InputMLPs projecting raw node observations to
        # the 64-dim latent space, but does not specify exact depth, activation, or
        # normalization. Default here is a 2-layer MLP with SiLU and optional LayerNorm.
        # Modify `encoder_num_layers`, `encoder_hidden_dim`, `activation`, or
        # `use_layer_norm` in `ModelConfig` to ablate.
        encoders: dict[str, nn.Module] = {}
        for node_type, in_dim in self.node_input_dims.items():
            layers: list[nn.Module] = []
            cur_dim = in_dim
            for layer_idx in range(max(1, num_layers)):
                is_last = layer_idx == max(1, num_layers) - 1
                out_dim = hidden_dim if is_last else encoder_hidden_dim
                layers.append(nn.Linear(cur_dim, out_dim))
                if use_layer_norm:
                    layers.append(nn.LayerNorm(out_dim))
                layers.append(make_activation(activation))
                cur_dim = out_dim
            encoders[node_type] = nn.Sequential(*layers)

        self.encoders = nn.ModuleDict(encoders)

    def forward(
        self, node_features: Mapping[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Encode each present node type into shape `[N_type, hidden_dim]`."""
        encoded: dict[str, torch.Tensor] = {}
        for node_type, feat in node_features.items():
            if node_type not in self.encoders:
                raise KeyError(
                    f"No InputMLP registered for node type {node_type!r}. "
                    f"Registered types: {list(self.encoders.keys())}"
                )
            if feat.shape[0] == 0:
                encoded[node_type] = feat.new_zeros((0, self.hidden_dim))
            else:
                encoded[node_type] = self.encoders[node_type](feat)
        return encoded
