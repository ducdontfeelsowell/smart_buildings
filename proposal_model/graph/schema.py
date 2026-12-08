"""Schema and typed data structures for heterogeneous building graphs.

Pure PyTorch / NumPy representation (no torch_geometric dependency required) so
inference runs cleanly in offline Kaggle environments with standard PyTorch.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

# Canonical node type names.
# Paper core node types (Section 2.2):
NODE_CONDITIONED_ZONE = "conditioned_zone"
NODE_UNCONDITIONED_ZONE = "unconditioned_zone"
NODE_OUTDOOR = "outdoor"
# Competition adaptation node types:
NODE_AHU = "ahu"
NODE_HWS = "hws"

PAPER_NODE_TYPES: tuple[str, ...] = (
    NODE_CONDITIONED_ZONE,
    NODE_UNCONDITIONED_ZONE,
    NODE_OUTDOOR,
)

COMPETITION_NODE_TYPES: tuple[str, ...] = (
    NODE_CONDITIONED_ZONE,
    NODE_UNCONDITIONED_ZONE,
    NODE_OUTDOOR,
    NODE_AHU,
    NODE_HWS,
)

EdgeType = tuple[str, str, str]  # (src_node_type, relation_name, dst_node_type)

# Canonical edge relation catalogue.
# Paper core relations:
EDGE_THERMAL_C_C: EdgeType = (NODE_CONDITIONED_ZONE, "thermal_adj", NODE_CONDITIONED_ZONE)
EDGE_THERMAL_C_U: EdgeType = (NODE_CONDITIONED_ZONE, "thermal_adj", NODE_UNCONDITIONED_ZONE)
EDGE_THERMAL_U_C: EdgeType = (NODE_UNCONDITIONED_ZONE, "thermal_adj", NODE_CONDITIONED_ZONE)
EDGE_THERMAL_U_U: EdgeType = (NODE_UNCONDITIONED_ZONE, "thermal_adj", NODE_UNCONDITIONED_ZONE)
EDGE_OUTDOOR_C: EdgeType = (NODE_OUTDOOR, "env_influence", NODE_CONDITIONED_ZONE)
EDGE_OUTDOOR_U: EdgeType = (NODE_OUTDOOR, "env_influence", NODE_UNCONDITIONED_ZONE)

# Competition adaptation HVAC relations:
EDGE_AHU_SERVES_ZONE: EdgeType = (NODE_AHU, "serves", NODE_CONDITIONED_ZONE)
EDGE_ZONE_SERVED_BY_AHU: EdgeType = (NODE_CONDITIONED_ZONE, "served_by", NODE_AHU)
EDGE_OUTDOOR_AHU: EdgeType = (NODE_OUTDOOR, "env_influence", NODE_AHU)
EDGE_HWS_HEATS_ZONE: EdgeType = (NODE_HWS, "heats", NODE_CONDITIONED_ZONE)
EDGE_ZONE_HEATED_BY_HWS: EdgeType = (NODE_CONDITIONED_ZONE, "heated_by", NODE_HWS)
EDGE_HWS_AHU: EdgeType = (NODE_HWS, "coupled_with", NODE_AHU)
EDGE_AHU_HWS: EdgeType = (NODE_AHU, "coupled_with", NODE_HWS)


def self_loop_edge_type(node_type: str) -> EdgeType:
    """Return canonical self-loop relation tuple for a node type."""
    return (node_type, "self_loop", node_type)


def canonical_edge_types(
    include_ahu: bool = True,
    include_hws: bool = True,
    include_unconditioned: bool = True,
    connect_outdoor_to_ahu: bool = True,
    connect_ahu_to_hws: bool = False,  # need testing, cannot confirm logically beforehand because their relationship is indirect
    include_self_loops: bool = True,
    bidirectional_ahu_zone: bool = True,
    bidirectional_hws_zone: bool = True,
) -> tuple[EdgeType, ...]:
    """Return the full deterministic schema of edge types supported by the model.

    Because the model defines one parameter-shared message function per edge type
    f_msg^(src_type, rel, dst_type), this schema is fixed across all buildings
    regardless of how many zones or AHUs a given building contains.
    """
    edge_types: list[EdgeType] = [
        EDGE_THERMAL_C_C,
        EDGE_OUTDOOR_C,
    ]
    if include_unconditioned:
        edge_types.extend([
            EDGE_THERMAL_C_U,
            EDGE_THERMAL_U_C,
            EDGE_THERMAL_U_U,
            EDGE_OUTDOOR_U,
        ])
    if include_ahu:
        edge_types.append(EDGE_AHU_SERVES_ZONE)
        if bidirectional_ahu_zone:
            edge_types.append(EDGE_ZONE_SERVED_BY_AHU)
        if connect_outdoor_to_ahu:
            edge_types.append(EDGE_OUTDOOR_AHU)
    if include_hws:
        edge_types.append(EDGE_HWS_HEATS_ZONE)
        if bidirectional_hws_zone:
            edge_types.append(EDGE_ZONE_HEATED_BY_HWS)
        if include_ahu and connect_ahu_to_hws:
            edge_types.extend([
                EDGE_HWS_AHU,
                EDGE_AHU_HWS,
            ])
    if include_self_loops:
        active_nodes = [NODE_CONDITIONED_ZONE, NODE_OUTDOOR]
        if include_unconditioned:
            active_nodes.append(NODE_UNCONDITIONED_ZONE)
        if include_ahu:
            active_nodes.append(NODE_AHU)
        if include_hws:
            active_nodes.append(NODE_HWS)
        for nt in active_nodes:
            edge_types.append(self_loop_edge_type(nt))
    return tuple(edge_types)


def expected_edge_attr_dims(
    use_weighted_thermal_edges: bool = False,
    include_shared_wall_length: bool = True,
    include_doorway_opening: bool = True,
    include_exterior_wall_length: bool = True,
    include_unconditioned: bool = False,
) -> dict[EdgeType, int]:
    """Return expected edge-attribute width per edge type for a GraphConfig."""
    if not use_weighted_thermal_edges:
        return {}
    dims: dict[EdgeType, int] = {}
    thermal_dim = int(bool(include_shared_wall_length)) + int(bool(include_doorway_opening))
    if thermal_dim > 0:
        dims[EDGE_THERMAL_C_C] = thermal_dim
        if include_unconditioned:
            dims[EDGE_THERMAL_C_U] = thermal_dim
            dims[EDGE_THERMAL_U_C] = thermal_dim
            dims[EDGE_THERMAL_U_U] = thermal_dim
    if include_exterior_wall_length:
        dims[EDGE_OUTDOOR_C] = 1
        if include_unconditioned:
            dims[EDGE_OUTDOOR_U] = 1
    return dims


@dataclass(frozen=True)
class StaticBuildingTopology:
    """Building-specific static graph topology computed ONCE during policy __init__.

    Contains entity orderings, deterministic structural attributes, and static
    typed edge index tensors so per-timestep inference performs zero geometry work.
    """

    zone_ids: tuple[str, ...]  # e.g. ("room_1", "room_2", ...)
    vav_ids: tuple[str, ...]  # e.g. ("VAV_1", "VAV_2", ...)
    ahu_ids: tuple[str, ...]  # e.g. ("ahu_1", "ahu_2", ...)
    has_hws: bool

    # Explicit metadata mapping: AHU index -> tuple of zone indices served
    ahu_to_zone_indices: dict[int, tuple[int, ...]]
    # Reverse lookup: zone index -> AHU index (or -1 if unassigned)
    zone_to_ahu_index: tuple[int, ...]

    # Deterministic geometry-derived metadata per zone (when zone_map is available)
    zone_is_perimeter: np.ndarray  # float32 shape (V,), 1.0 perimeter / 0.0 core / 0.5 unknown
    zone_relative_area: np.ndarray  # float32 shape (V,), normalized by mean room CV area
    num_floors: int

    # Typed edge index dictionary: EdgeType -> np.ndarray of shape (2, E), dtype int64
    edge_index_np: dict[EdgeType, np.ndarray]

    # Provenance & diagnostic summary (distinguishes explicit vs derived vs unresolved)
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def num_zones(self) -> int:
        return len(self.zone_ids)

    @property
    def num_ahus(self) -> int:
        return len(self.ahu_ids)

    @property
    def num_nodes_by_type(self) -> dict[str, int]:
        counts = {
            NODE_CONDITIONED_ZONE: self.num_zones,
            NODE_UNCONDITIONED_ZONE: self.num_unconditioned_zones,
            NODE_OUTDOOR: 1,
        }
        if self.num_ahus > 0:
            counts[NODE_AHU] = self.num_ahus
        if self.has_hws:
            counts[NODE_HWS] = 1
        return counts

    def edge_index_tensors(self, device: torch.device | str = "cpu") -> dict[EdgeType, torch.Tensor]:
        """Convert cached NumPy edge indices to torch.long tensors on target device."""
        return {
            et: torch.as_tensor(arr, dtype=torch.long, device=device)
            for et, arr in self.edge_index_np.items()
        }
    
    # Optional edge attributes: EdgeType -> np.ndarray of shape (E, D_e), dtype float32
    edge_attr_np: dict[EdgeType, np.ndarray] = field(default_factory=dict)

    # Optional unconditioned zones (populated when `partition_unconditioned_zones=True`
    # and a building exposes passive rooms absent from `zone_action_indices`).
    unconditioned_zone_ids: tuple[str, ...] = ()
    unconditioned_vav_ids: tuple[str, ...] = ()
    unconditioned_is_perimeter: np.ndarray = field(
        default_factory=lambda: np.zeros((0,), dtype=np.float32)
    )
    unconditioned_relative_area: np.ndarray = field(
        default_factory=lambda: np.zeros((0,), dtype=np.float32)
    )

    @property
    def num_unconditioned_zones(self) -> int:
        return len(self.unconditioned_zone_ids)

    def edge_attr_tensors(self, device: torch.device | str = "cpu") -> dict[EdgeType, torch.Tensor]:
        """Convert cached NumPy edge attributes to torch.float tensors on target device."""
        return {
            et: torch.as_tensor(arr, dtype=torch.float32, device=device)
            for et, arr in self.edge_attr_np.items()
        }


@dataclass
class HeteroGraphData:
    """Single-timestep heterogeneous graph input for HVAC-GRACE."""

    node_features: dict[str, torch.Tensor]  # node_type -> FloatTensor [N_type, F_type]
    edge_index: dict[EdgeType, torch.Tensor]  # edge_type -> LongTensor [2, E_rel]
    num_nodes: dict[str, int]  # node_type -> int
    edge_attr: dict[EdgeType, torch.Tensor] = field(default_factory=dict)

    def to(self, device: torch.device | str) -> "HeteroGraphData":
        return HeteroGraphData(
            node_features={k: v.to(device) for k, v in self.node_features.items()},
            edge_index={k: v.to(device) for k, v in self.edge_index.items()},
            num_nodes=dict(self.num_nodes),
            edge_attr={k: v.to(device) for k, v in self.edge_attr.items()},
        )
