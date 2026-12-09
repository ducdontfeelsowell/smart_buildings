"""End-to-end heterogeneous building graph builder.

Computes static building topology and caches static edge tensors ONCE during
initialization so per-step `build(obs)` executes only fast vectorized observation
indexing and tensor wrapping (crucial for 8,640-step competition episodes).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from proposal_model.competition.observation_adapter import (
    CompetitionObservationAdapter,
    ParsedObservation,
)
from proposal_model.config import GraphConfig
from proposal_model.graph.features import NodeFeatureExtractor
from proposal_model.graph.schema import (
    EdgeType,
    HeteroGraphData,
    StaticBuildingTopology,
)
from proposal_model.graph.topology import extract_static_topology


class BuildingGraphBuilder:
    """Builds `HeteroGraphData` objects from simulator observations for one building."""

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        graph_config: GraphConfig | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self.graph_config = graph_config or GraphConfig()
        self.device = torch.device(device)

        # Static preprocessing done ONCE per building (zero work repeated inside get_action).
        self.topology: StaticBuildingTopology = extract_static_topology(
            building_meta_data=building_meta_data,
            graph_config=self.graph_config,
        )
        self.obs_adapter = CompetitionObservationAdapter(
            building_meta_data=building_meta_data,
            topology=self.topology,
        )
        self.feature_extractor = NodeFeatureExtractor(
            obs_adapter=self.obs_adapter,
            topology=self.topology,
            graph_config=self.graph_config,
        )

        self._cached_edge_index: dict[EdgeType, torch.Tensor] = (
            self.topology.edge_index_tensors(device=self.device)
        )
        self._cached_edge_attr: dict[EdgeType, torch.Tensor] = (
            self.topology.edge_attr_tensors(device=self.device)
        )
        self._num_nodes: dict[str, int] = dict(self.topology.num_nodes_by_type)
        self._last_parsed_obs: ParsedObservation | None = None

    @property
    def last_parsed_obs(self) -> ParsedObservation | None:
        return self._last_parsed_obs

    @property
    def static_edge_index(self) -> dict[EdgeType, torch.Tensor]:
        return self._cached_edge_index

    @property
    def static_edge_attr(self) -> dict[EdgeType, torch.Tensor]:
        return self._cached_edge_attr

    def to(self, device: torch.device | str) -> "BuildingGraphBuilder":
        self.device = torch.device(device)
        self._cached_edge_index = self.topology.edge_index_tensors(device=self.device)
        self._cached_edge_attr = self.topology.edge_attr_tensors(device=self.device)
        return self

    def build_node_features_numpy(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Extract only per-node-type NumPy feature arrays (useful for compact replay storage)."""
        parsed = self.obs_adapter.parse(obs)
        self._last_parsed_obs = parsed
        return self.feature_extractor.extract_numpy(parsed)

    def build_from_node_features(
        self,
        node_features: dict[str, torch.Tensor | np.ndarray],
        device: torch.device | str | None = None,
    ) -> HeteroGraphData:
        """Assemble `HeteroGraphData` from pre-extracted node feature tensors/arrays."""
        target_device = torch.device(device) if device is not None else self.device
        edge_index = (
            self._cached_edge_index
            if target_device == self.device
            else self.topology.edge_index_tensors(device=target_device)
        )
        edge_attr = (
            self._cached_edge_attr
            if target_device == self.device
            else self.topology.edge_attr_tensors(device=target_device)
        )
        feat_tensors = {
            nt: (
                v.to(device=target_device, dtype=torch.float32)
                if isinstance(v, torch.Tensor)
                else torch.as_tensor(v, dtype=torch.float32, device=target_device)
            )
            for nt, v in node_features.items()
        }
        return HeteroGraphData(
            node_features=feat_tensors,
            edge_index=edge_index,
            num_nodes=dict(self._num_nodes),
            edge_attr=edge_attr,
        )

    def build(self, obs: np.ndarray) -> HeteroGraphData:
        """Transform one raw flat simulator observation into `HeteroGraphData`."""
        parsed = self.obs_adapter.parse(obs)
        self._last_parsed_obs = parsed
        node_feats = self.feature_extractor.extract_tensors(parsed, device=self.device)
        return HeteroGraphData(
            node_features=node_feats,
            edge_index=self._cached_edge_index,
            num_nodes=dict(self._num_nodes),
            edge_attr=self._cached_edge_attr,
        )
