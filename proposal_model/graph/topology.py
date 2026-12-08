"""Deterministic building topology extraction from NeurIPS 2026 competition metadata.

This module explicitly separates three provenance tiers:
1. EXPLICIT simulator metadata relationships:
   - AHU-to-zone serving assignments (`building_meta_data["ahu_zone_assignments"]`),
     with canonical `room_N <-> VAV_N` identity established by the simulator.
   - Building-wide Hot Water System (HWS) supplying all VAV reheat coils.
   - Presence of outdoor environment context.
2. DETERMINISTICALLY DERIVED relationships from `floor_plan` and `zone_map`:
   - Connected components of padded `zone_map` (using the simulator's exact
     4-connectivity labeling algorithm in `building_utils`) recover `room_1..room_V`
     1-to-1 with simulator room IDs.
   - Same-floor shared-wall / doorway adjacency between rooms (two rooms separated
     solely by 1..max_shared_wall_cvs wall pixels without crossing exterior space).
   - Exterior-wall contact (perimeter rooms bordering `exterior_space` vs interior
     core rooms).
   - Relative zone floor area (CV count divided by building mean CV count).
3. UNRESOLVED physical / modeling properties (NOT fabricated):
   - Vertical inter-floor thermal coupling across stacked floors (`num_floors > 1`
     is laid out on a single 2D grid separated by exterior space in the simulator).
   - Envelope / partition material thermal conductivities and capacitances (sampled
     per building during scenario generation, not exposed in `building_meta_data`).
   - Conditioned vs unconditioned zone distinction (every simulator room has a VAV).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import cv2
import numpy as np

from proposal_model.config import GraphConfig
from proposal_model.graph.schema import (
    EDGE_AHU_HWS,
    EDGE_AHU_SERVES_ZONE,
    EDGE_HWS_AHU,
    EDGE_HWS_HEATS_ZONE,
    EDGE_OUTDOOR_AHU,
    EDGE_OUTDOOR_C,
    EDGE_OUTDOOR_U,
    EDGE_THERMAL_C_C,
    EDGE_THERMAL_C_U,
    EDGE_THERMAL_U_C,
    EDGE_THERMAL_U_U,
    EDGE_ZONE_HEATED_BY_HWS,
    EDGE_ZONE_SERVED_BY_AHU,
    EdgeType,
    NODE_AHU,
    NODE_CONDITIONED_ZONE,
    NODE_HWS,
    NODE_OUTDOOR,
    NODE_UNCONDITIONED_ZONE,
    StaticBuildingTopology,
    self_loop_edge_type,
)

# Simulator floor_plan / zone_map file-input encoding (see smart_control/simulator/constants.py):
_INTERIOR_SPACE_VAL = 0
_WALL_VAL = 1
_EXTERIOR_SPACE_VAL = 2


def numeric_suffix(name: str) -> tuple[int, str]:
    """Deterministic natural sort key matching simulator AHU/room numbering."""
    match = re.search(r"(\d+)$", name)
    if match:
        return (int(match.group(1)), name)
    match_any = re.search(r"(\d+)", name)
    return (int(match_any.group(1)) if match_any else 0, name)


def room_to_vav_id(room_id: str) -> str:
    """Convert simulator room identifier (`room_N`) to VAV identifier (`VAV_N`)."""
    if room_id.startswith("VAV_"):
        return room_id
    return room_id.replace("room_", "VAV_", 1)


def vav_to_room_id(vav_id: str) -> str:
    """Convert simulator VAV identifier (`VAV_N`) to room identifier (`room_N`)."""
    if vav_id.startswith("room_"):
        return vav_id
    return vav_id.replace("VAV_", "room_", 1)


def _pad_exterior_frame(grid: np.ndarray) -> np.ndarray:
    """Mirror `building_utils.guarantee_air_padding_in_frame` without importing simulator internals."""
    arr = np.asarray(grid)
    if arr.ndim != 2 or 0 in arr.shape or 1 in arr.shape:
        raise ValueError(f"Expected 2D floor_plan/zone_map, got shape {arr.shape}")

    if np.any(arr[0, :] == _WALL_VAL):
        pad = np.full((1, arr.shape[1]), _EXTERIOR_SPACE_VAL, dtype=arr.dtype)
        arr = np.concatenate((pad, arr), axis=0)
    if np.any(arr[:, 0] == _WALL_VAL):
        pad = np.full((arr.shape[0], 1), _EXTERIOR_SPACE_VAL, dtype=arr.dtype)
        arr = np.concatenate((pad, arr), axis=1)
    if np.any(arr[-1, :] == _WALL_VAL):
        pad = np.full((1, arr.shape[1]), _EXTERIOR_SPACE_VAL, dtype=arr.dtype)
        arr = np.concatenate((arr, pad), axis=0)
    if np.any(arr[:, -1] == _WALL_VAL):
        pad = np.full((arr.shape[0], 1), _EXTERIOR_SPACE_VAL, dtype=arr.dtype)
        arr = np.concatenate((arr, pad), axis=1)
    return arr


def _extract_zone_geometry_from_zone_map(
    zone_map: np.ndarray,
    zone_ids: tuple[str, ...],
    max_wall_cvs: int = 2,
    floor_plan: np.ndarray | None = None,
) -> tuple[
    list[tuple[int, int]],
    set[int],
    np.ndarray,
    dict[tuple[int, int], float],
    dict[tuple[int, int], float],
    dict[int, float],
    dict[str, Any],
]:
    """Deterministically extract same-floor shared-wall adjacency and exterior contact.

    Uses the exact same 4-connected-component labeling (`cv2.connectedComponentsWithStats`)
    as `smart_control.simulator.building_utils.process_and_run_connected_components` so
    component `k` corresponds 1-to-1 with `room_k`.

    Vectorized array slicing is used so topology extraction takes only milliseconds
    even on large multi-floor grids (e.g., 858 x 342).

    Returns:
        adj_pairs: sorted list of undirected `(zone_idx_a, zone_idx_b)` pairs.
        perimeter_zone_indices: set of zone indices bordering exterior space through a wall.
        relative_areas: float32 array of shape (V,) normalized by mean room area.
        norm_shared_wall_len: dict mapping `(ia, ib)` -> normalized shared wall CV count.
        has_doorway: dict mapping `(ia, ib)` -> 1.0 if an open doorway CV connects them else 0.0.
        norm_ext_wall_len: dict mapping `zone_idx` -> normalized exposed exterior wall CV count.
        diag: diagnostic dictionary documenting extraction results.
    """
    padded = _pad_exterior_frame(zone_map)
    interior_binary = (padded == _INTERIOR_SPACE_VAL).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(interior_binary, connectivity=4)

    # Doorways are open interior cells (0) in floor_plan but closed wall cells (1) in zone_map.
    door_mask = np.zeros_like(padded, dtype=bool)
    if floor_plan is not None:
        padded_fp = _pad_exterior_frame(floor_plan)
        if padded_fp.shape == padded.shape:
            door_mask = (padded_fp == _INTERIOR_SPACE_VAL) & (padded == _WALL_VAL)

    # Label grid: positive int = room_k, 0 = wall, -1 = exterior air.
    conn = labels.astype(np.int32)
    conn[padded == _EXTERIOR_SPACE_VAL] = -1

    # Map simulator room_k -> canonical index in `zone_ids`.
    room_num_to_idx: dict[int, int] = {}
    for z_idx, z_id in enumerate(zone_ids):
        m = re.search(r"(\d+)$", z_id)
        if m:
            room_num_to_idx[int(m.group(1))] = z_idx

    num_components = int(labels.max())
    # Room CV areas from connectedComponentsWithStats (row k corresponds to label k).
    areas = np.ones(len(zone_ids), dtype=np.float32)
    matched_rooms = 0
    for comp_id in range(1, num_components + 1):
        if comp_id in room_num_to_idx:
            areas[room_num_to_idx[comp_id]] = float(stats[comp_id, cv2.CC_STAT_AREA])
            matched_rooms += 1

    mean_area = float(np.mean(areas)) if len(areas) > 0 and np.mean(areas) > 0 else 1.0
    relative_areas = (areas / mean_area).astype(np.float32)

    # NOTE (inter-floor heat sharing): The competition's 2D FDM simulator stacks
    # floors on one 2D grid separated by 10 rows of exterior space (conn == -1) and
    # has NO direct inter-floor thermal conduction, so vertical inter-floor edges are
    # intentionally skipped here. For a future 3D simulator with floor-to-floor heat
    # transfer, split `conn` along the exterior separators and match vertically
    # overlapping room labels here.
    # Vectorized propagation through wall pixels (conn == 0) up to `max_wall_cvs` steps.
    # For a wall of thickness t in [1, max_wall_cvs], two CVs separated by `step = t + 1`
    # along rows or columns belong to adjacent rooms (or room + exterior) if every
    # intervening pixel is a wall pixel (conn == 0). Never crosses exterior_space (-1).
    adj_set: set[tuple[int, int]] = set()
    perimeter_set: set[int] = set()
    shared_wall_counts: dict[tuple[int, int], int] = {}
    doorway_counts: dict[tuple[int, int], int] = {}
    ext_wall_counts: dict[int, int] = {}

    for wall_thickness in range(1, max(1, max_wall_cvs) + 1):
        step = wall_thickness + 1

        # Horizontal checks (along columns)
        if conn.shape[1] > step:
            left = conn[:, :-step]
            right = conn[:, step:]
            all_wall = np.ones_like(left, dtype=bool)
            has_door_between = np.zeros_like(left, dtype=bool)
            for k in range(1, step):
                mid = conn[:, k : conn.shape[1] - step + k]
                all_wall &= mid == 0
                has_door_between |= door_mask[:, k : conn.shape[1] - step + k]

            # Room <-> Room across horizontal wall
            rr_mask = all_wall & (left > 0) & (right > 0) & (left != right)
            if np.any(rr_mask):
                raw_pairs = np.sort(np.stack([left[rr_mask], right[rr_mask]], axis=1), axis=1)
                uniq_pairs, counts = np.unique(raw_pairs, axis=0, return_counts=True)
                for (a, b), cnt in zip(uniq_pairs, counts):
                    ia = room_num_to_idx.get(int(a))
                    ib = room_num_to_idx.get(int(b))
                    if ia is not None and ib is not None and ia != ib:
                        key = (min(ia, ib), max(ia, ib))
                        adj_set.add(key)
                        shared_wall_counts[key] = shared_wall_counts.get(key, 0) + int(cnt)

                rr_door_mask = rr_mask & has_door_between
                if np.any(rr_door_mask):
                    d_pairs = np.sort(
                        np.stack([left[rr_door_mask], right[rr_door_mask]], axis=1), axis=1
                    )
                    uniq_d, d_counts = np.unique(d_pairs, axis=0, return_counts=True)
                    for (a, b), cnt in zip(uniq_d, d_counts):
                        ia = room_num_to_idx.get(int(a))
                        ib = room_num_to_idx.get(int(b))
                        if ia is not None and ib is not None and ia != ib:
                            key = (min(ia, ib), max(ia, ib))
                            doorway_counts[key] = doorway_counts.get(key, 0) + int(cnt)

            # Room <-> Exterior across horizontal wall
            re_mask_1 = all_wall & (left > 0) & (right == -1)
            re_mask_2 = all_wall & (right > 0) & (left == -1)
            for vals in (left[re_mask_1], right[re_mask_2]):
                if vals.size > 0:
                    uniq_lbls, counts = np.unique(vals, return_counts=True)
                    for lbl, cnt in zip(uniq_lbls, counts):
                        idx = room_num_to_idx.get(int(lbl))
                        if idx is not None:
                            perimeter_set.add(idx)
                            ext_wall_counts[idx] = ext_wall_counts.get(idx, 0) + int(cnt)

        # Vertical checks (along rows)
        if conn.shape[0] > step:
            top = conn[:-step, :]
            bot = conn[step:, :]
            all_wall = np.ones_like(top, dtype=bool)
            has_door_between = np.zeros_like(top, dtype=bool)
            for k in range(1, step):
                mid = conn[k : conn.shape[0] - step + k, :]
                all_wall &= mid == 0
                has_door_between |= door_mask[k : conn.shape[0] - step + k, :]

            # Room <-> Room across vertical wall
            rr_mask = all_wall & (top > 0) & (bot > 0) & (top != bot)
            if np.any(rr_mask):
                raw_pairs = np.sort(np.stack([top[rr_mask], bot[rr_mask]], axis=1), axis=1)
                uniq_pairs, counts = np.unique(raw_pairs, axis=0, return_counts=True)
                for (a, b), cnt in zip(uniq_pairs, counts):
                    ia = room_num_to_idx.get(int(a))
                    ib = room_num_to_idx.get(int(b))
                    if ia is not None and ib is not None and ia != ib:
                        key = (min(ia, ib), max(ia, ib))
                        adj_set.add(key)
                        shared_wall_counts[key] = shared_wall_counts.get(key, 0) + int(cnt)

                rr_door_mask = rr_mask & has_door_between
                if np.any(rr_door_mask):
                    d_pairs = np.sort(
                        np.stack([top[rr_door_mask], bot[rr_door_mask]], axis=1), axis=1
                    )
                    uniq_d, d_counts = np.unique(d_pairs, axis=0, return_counts=True)
                    for (a, b), cnt in zip(uniq_d, d_counts):
                        ia = room_num_to_idx.get(int(a))
                        ib = room_num_to_idx.get(int(b))
                        if ia is not None and ib is not None and ia != ib:
                            key = (min(ia, ib), max(ia, ib))
                            doorway_counts[key] = doorway_counts.get(key, 0) + int(cnt)

            # Room <-> Exterior across vertical wall
            re_mask_1 = all_wall & (top > 0) & (bot == -1)
            re_mask_2 = all_wall & (bot > 0) & (top == -1)
            for vals in (top[re_mask_1], bot[re_mask_2]):
                if vals.size > 0:
                    uniq_lbls, counts = np.unique(vals, return_counts=True)
                    for lbl, cnt in zip(uniq_lbls, counts):
                        idx = room_num_to_idx.get(int(lbl))
                        if idx is not None:
                            perimeter_set.add(idx)
                            ext_wall_counts[idx] = ext_wall_counts.get(idx, 0) + int(cnt)

    # Scale-invariant normalization by building mean wall length so edge features
    # stay O(1) across small and large buildings.
    mean_shared_wall = (
        float(np.mean(list(shared_wall_counts.values())))
        if shared_wall_counts
        else 1.0
    )
    mean_shared_wall = max(mean_shared_wall, 1.0)
    norm_shared_wall_len = {
        k: float(v) / mean_shared_wall for k, v in shared_wall_counts.items()
    }
    has_doorway = {
        k: (1.0 if doorway_counts.get(k, 0) > 0 else 0.0) for k in adj_set
    }

    mean_ext_wall = (
        float(np.mean(list(ext_wall_counts.values())))
        if ext_wall_counts
        else 1.0
    )
    mean_ext_wall = max(mean_ext_wall, 1.0)
    norm_ext_wall_len = {
        k: float(v) / mean_ext_wall for k, v in ext_wall_counts.items()
    }

    diag = {
        "zone_map_shape": tuple(int(x) for x in zone_map.shape),
        "connected_components_found": num_components,
        "matched_zone_count": matched_rooms,
        "shared_wall_pairs": len(adj_set),
        "doorway_connected_pairs": sum(1 for v in has_doorway.values() if v > 0.0),
        "perimeter_zones": len(perimeter_set),
        "interior_core_zones": len(zone_ids) - len(perimeter_set),
    }
    return (
        sorted(adj_set),
        perimeter_set,
        relative_areas,
        norm_shared_wall_len,
        has_doorway,
        norm_ext_wall_len,
        diag,
    )


def _make_edge_array(src: list[int], dst: list[int]) -> np.ndarray:
    if not src:
        return np.zeros((2, 0), dtype=np.int64)
    return np.asarray([src, dst], dtype=np.int64)


def extract_static_topology(
    building_meta_data: Mapping[str, Any],
    graph_config: GraphConfig | None = None,
) -> StaticBuildingTopology:
    """Build the static heterogeneous graph topology from `building_meta_data`.

    Args:
        building_meta_data: Static metadata dictionary passed to policy `__init__`.
        graph_config: Graph construction options.

    Returns:
        `StaticBuildingTopology` with cached entity tables, edge indices, and provenance.
    """
    cfg = graph_config or GraphConfig()

    # 1. Establish canonical AHU and Zone entity lists from explicit metadata.
    raw_ahu_map: Mapping[str, list[str]] = building_meta_data.get(
        "ahu_zone_assignments", {}
    )
    ahu_ids_sorted = sorted(raw_ahu_map.keys(), key=numeric_suffix)

    # Collect all known zones from ahu_zone_assignments and zone_action_indices
    # so no controllable zone is ever silently dropped.
    zone_set: set[str] = set()
    for rooms in raw_ahu_map.values():
        for r in rooms:
            zone_set.add(vav_to_room_id(r))

    zone_action_indices: Mapping[str, Mapping[str, int]] = building_meta_data.get(
        "zone_action_indices", {}
    )
    for vav_id in zone_action_indices.keys():
        zone_set.add(vav_to_room_id(vav_id))

    if not zone_set:
        # Last-resort discovery from observation field names (for minimal test metadata).
        for field_name in building_meta_data.get("observation_field_names", []):
            m = re.match(r"^(VAV_\d+)_zone_air_temperature_sensor$", field_name)
            if m:
                zone_set.add(vav_to_room_id(m.group(1)))

    all_zone_ids_sorted = tuple(sorted(zone_set, key=numeric_suffix))
    ahu_ids = tuple(ahu_ids_sorted)

    # Optional zone partitioning into conditioned vs. unconditioned zones:
    # In the NeurIPS 2026 competition simulator, every room has a VAV in
    # `zone_action_indices` (0 unconditioned zones). Enabling
    # `partition_unconditioned_zones=True` (with `include_unconditioned_type=True`)
    # routes any passive room absent from `zone_action_indices` into
    # `unconditioned_zone` for future mixed-zone experiments.
    if (
        cfg.partition_unconditioned_zones
        and cfg.include_unconditioned_type
        and len(zone_action_indices) > 0
    ):
        cond_list: list[str] = []
        uncond_list: list[str] = []
        for z_id in all_zone_ids_sorted:
            if room_to_vav_id(z_id) in zone_action_indices:
                cond_list.append(z_id)
            else:
                uncond_list.append(z_id)
        zone_ids = tuple(cond_list)
        uncond_zone_ids = tuple(uncond_list)
    else:
        zone_ids = all_zone_ids_sorted
        uncond_zone_ids = ()

    vav_ids = tuple(room_to_vav_id(z) for z in zone_ids)
    uncond_vav_ids = tuple(room_to_vav_id(z) for z in uncond_zone_ids)
    all_zone_ids = zone_ids + uncond_zone_ids

    zone_id_to_idx = {z: i for i, z in enumerate(zone_ids)}
    ahu_to_zone_indices: dict[int, tuple[int, ...]] = {}
    zone_to_ahu_list = [-1] * len(zone_ids)

    for ahu_idx, ahu_id in enumerate(ahu_ids):
        served: list[int] = []
        for r in raw_ahu_map.get(ahu_id, []):
            z_id = vav_to_room_id(r)
            if z_id in zone_id_to_idx:
                z_idx = zone_id_to_idx[z_id]
                served.append(z_idx)
                zone_to_ahu_list[z_idx] = ahu_idx
        ahu_to_zone_indices[ahu_idx] = tuple(sorted(set(served)))

    num_zones = len(zone_ids)
    num_uncond = len(uncond_zone_ids)
    num_all_zones = len(all_zone_ids)
    num_ahus = len(ahu_ids)
    has_hws = bool(cfg.include_hws_node)
    num_floors = int(building_meta_data.get("num_floors", 1))

    # 2. Extract deterministic geometric relationships from `zone_map` (if available).
    zone_map = building_meta_data.get("zone_map")
    floor_plan = building_meta_data.get("floor_plan")
    spatial_grid = zone_map if zone_map is not None else floor_plan

    adj_pairs: list[tuple[int, int]] = []
    perimeter_set: set[int] = set()
    all_is_perimeter = np.full(num_all_zones, 0.5, dtype=np.float32)
    all_relative_area = np.ones(num_all_zones, dtype=np.float32)
    norm_shared_wall_len: dict[tuple[int, int], float] = {}
    has_doorway: dict[tuple[int, int], float] = {}
    norm_ext_wall_len: dict[int, float] = {}
    geometry_diag: dict[str, Any] = {"source": "unavailable"}

    if spatial_grid is not None and cfg.use_floorplan_thermal_adjacency and num_all_zones > 0:
        try:
            (
                adj_pairs,
                perimeter_set,
                all_relative_area,
                norm_shared_wall_len,
                has_doorway,
                norm_ext_wall_len,
                geometry_diag,
            ) = _extract_zone_geometry_from_zone_map(
                np.asarray(spatial_grid),
                zone_ids=all_zone_ids,
                max_wall_cvs=cfg.max_shared_wall_cvs,
                floor_plan=np.asarray(floor_plan) if floor_plan is not None else None,
            )
            geometry_diag["source"] = (
                "zone_map" if zone_map is not None else "floor_plan"
            )
            all_is_perimeter = np.array(
                [1.0 if i in perimeter_set else 0.0 for i in range(num_all_zones)],
                dtype=np.float32,
            )
        except Exception as exc:
            geometry_diag = {"source": "extraction_failed", "error": str(exc)}
    elif cfg.fallback_co_ahu_edges_if_no_floorplan and num_zones > 0:
        # Optional explicit fallback only when requested by config.
        pair_set: set[tuple[int, int]] = set()
        for served in ahu_to_zone_indices.values():
            for idx_a in range(len(served)):
                for idx_b in range(idx_a + 1, len(served)):
                    a, b = served[idx_a], served[idx_b]
                    pair_set.add((min(a, b), max(a, b)))
        adj_pairs = sorted(pair_set)
        geometry_diag = {"source": "fallback_co_ahu"}

    zone_is_perimeter = all_is_perimeter[:num_zones]
    zone_relative_area = all_relative_area[:num_zones]
    uncond_is_perimeter = all_is_perimeter[num_zones:]
    uncond_relative_area = all_relative_area[num_zones:]

    # 3. Assemble typed edge_index and optional edge_attr arrays.
    edge_index_np: dict[EdgeType, np.ndarray] = {}
    edge_attr_np: dict[EdgeType, np.ndarray] = {}

    # 3a. Bidirectional thermal adjacency between zones (C<->C, and C<->U / U<->U if partitioned).
    cc_src: list[int] = []
    cc_dst: list[int] = []
    cc_attrs: list[list[float]] = []
    cu_src: list[int] = []
    cu_dst: list[int] = []
    cu_attrs: list[list[float]] = []
    uc_src: list[int] = []
    uc_dst: list[int] = []
    uc_attrs: list[list[float]] = []
    uu_src: list[int] = []
    uu_dst: list[int] = []
    uu_attrs: list[list[float]] = []

    use_thermal_attrs = cfg.use_weighted_thermal_edges and (
        cfg.include_shared_wall_length or cfg.include_doorway_opening
    )
    thermal_attr_dim = int(cfg.include_shared_wall_length) + int(cfg.include_doorway_opening)

    def _thermal_row(pair_key: tuple[int, int]) -> list[float]:
        row: list[float] = []
        if cfg.include_shared_wall_length:
            row.append(norm_shared_wall_len.get(pair_key, 1.0))
        if cfg.include_doorway_opening:
            row.append(has_doorway.get(pair_key, 0.0))
        return row

    for a, b in adj_pairs:
        a_is_cond = a < num_zones
        b_is_cond = b < num_zones
        row_ab = _thermal_row((a, b)) if use_thermal_attrs else None

        if a_is_cond and b_is_cond:
            cc_src.extend([a, b])
            cc_dst.extend([b, a])
            if row_ab is not None:
                cc_attrs.extend([row_ab, list(row_ab)])
        elif a_is_cond and not b_is_cond:
            u_b = b - num_zones
            cu_src.append(a)
            cu_dst.append(u_b)
            uc_src.append(u_b)
            uc_dst.append(a)
            if row_ab is not None:
                cu_attrs.append(row_ab)
                uc_attrs.append(list(row_ab))
        elif not a_is_cond and b_is_cond:
            u_a = a - num_zones
            cu_src.append(b)
            cu_dst.append(u_a)
            uc_src.append(u_a)
            uc_dst.append(b)
            if row_ab is not None:
                cu_attrs.append(row_ab)
                uc_attrs.append(list(row_ab))
        else:
            u_a = a - num_zones
            u_b = b - num_zones
            uu_src.extend([u_a, u_b])
            uu_dst.extend([u_b, u_a])
            if row_ab is not None:
                uu_attrs.extend([row_ab, list(row_ab)])

    edge_index_np[EDGE_THERMAL_C_C] = _make_edge_array(cc_src, cc_dst)
    if use_thermal_attrs:
        edge_attr_np[EDGE_THERMAL_C_C] = (
            np.asarray(cc_attrs, dtype=np.float32)
            if cc_attrs
            else np.zeros((0, thermal_attr_dim), dtype=np.float32)
        )

    if cfg.include_unconditioned_type:
        edge_index_np[EDGE_THERMAL_C_U] = _make_edge_array(cu_src, cu_dst)
        edge_index_np[EDGE_THERMAL_U_C] = _make_edge_array(uc_src, uc_dst)
        edge_index_np[EDGE_THERMAL_U_U] = _make_edge_array(uu_src, uu_dst)
        if use_thermal_attrs:
            for et, rows in (
                (EDGE_THERMAL_C_U, cu_attrs),
                (EDGE_THERMAL_U_C, uc_attrs),
                (EDGE_THERMAL_U_U, uu_attrs),
            ):
                edge_attr_np[et] = (
                    np.asarray(rows, dtype=np.float32)
                    if rows
                    else np.zeros((0, thermal_attr_dim), dtype=np.float32)
                )

    # 3b. Unidirectional environmental influence: Outdoor (0) -> Conditioned (and Unconditioned) zones.
    # Paper Section 2.2: connect outdoor node to zones with exterior surfaces.
    cond_perim = sorted(i for i in perimeter_set if i < num_zones)
    if cfg.outdoor_only_perimeter_zones and len(cond_perim) > 0:
        outdoor_targets = cond_perim
    else:
        outdoor_targets = list(range(num_zones))
    edge_index_np[EDGE_OUTDOOR_C] = _make_edge_array(
        [0] * len(outdoor_targets), outdoor_targets
    )
    if cfg.use_weighted_thermal_edges and cfg.include_exterior_wall_length:
        ext_rows = [[norm_ext_wall_len.get(z_idx, 0.0)] for z_idx in outdoor_targets]
        edge_attr_np[EDGE_OUTDOOR_C] = (
            np.asarray(ext_rows, dtype=np.float32)
            if ext_rows
            else np.zeros((0, 1), dtype=np.float32)
        )

    if cfg.include_unconditioned_type:
        uncond_perim = sorted(i - num_zones for i in perimeter_set if i >= num_zones)
        if cfg.outdoor_only_perimeter_zones and len(perimeter_set) > 0:
            outdoor_u_targets = uncond_perim
        else:
            outdoor_u_targets = list(range(num_uncond))
        edge_index_np[EDGE_OUTDOOR_U] = _make_edge_array(
            [0] * len(outdoor_u_targets), outdoor_u_targets
        )
        if cfg.use_weighted_thermal_edges and cfg.include_exterior_wall_length:
            ext_u_rows = [
                [norm_ext_wall_len.get(num_zones + u_idx, 0.0)]
                for u_idx in outdoor_u_targets
            ]
            edge_attr_np[EDGE_OUTDOOR_U] = (
                np.asarray(ext_u_rows, dtype=np.float32)
                if ext_u_rows
                else np.zeros((0, 1), dtype=np.float32)
            )

    # 3c. Competition adaptation: AHU <-> Conditioned zone serving edges (explicit metadata).
    if cfg.include_ahu_nodes and num_ahus > 0:
        az_src: list[int] = []
        az_dst: list[int] = []
        for ahu_idx, served in ahu_to_zone_indices.items():
            for z_idx in served:
                az_src.append(ahu_idx)
                az_dst.append(z_idx)
        edge_index_np[EDGE_AHU_SERVES_ZONE] = _make_edge_array(az_src, az_dst)
        if cfg.bidirectional_ahu_zone_edges:
            edge_index_np[EDGE_ZONE_SERVED_BY_AHU] = _make_edge_array(az_dst, az_src)

        if cfg.connect_outdoor_to_ahu:
            edge_index_np[EDGE_OUTDOOR_AHU] = _make_edge_array(
                [0] * num_ahus, list(range(num_ahus))
            )

    # 3d. Competition adaptation: HWS <-> Conditioned zone & HWS <-> AHU edges.
    if has_hws:
        edge_index_np[EDGE_HWS_HEATS_ZONE] = _make_edge_array(
            [0] * num_zones, list(range(num_zones))
        )
        if cfg.bidirectional_hws_zone_edges:
            edge_index_np[EDGE_ZONE_HEATED_BY_HWS] = _make_edge_array(
                list(range(num_zones)), [0] * num_zones
            )
        if cfg.include_ahu_nodes and num_ahus > 0 and cfg.connect_ahu_to_hws:
            edge_index_np[EDGE_HWS_AHU] = _make_edge_array(
                [0] * num_ahus, list(range(num_ahus))
            )
            edge_index_np[EDGE_AHU_HWS] = _make_edge_array(
                list(range(num_ahus)), [0] * num_ahus
            )

    # 3e. Self-loop edges per active node type (Paper Section 2.2).
    if cfg.include_self_loops:
        edge_index_np[self_loop_edge_type(NODE_CONDITIONED_ZONE)] = _make_edge_array(
            list(range(num_zones)), list(range(num_zones))
        )
        if cfg.include_unconditioned_type:
            edge_index_np[self_loop_edge_type(NODE_UNCONDITIONED_ZONE)] = _make_edge_array(
                list(range(num_uncond)), list(range(num_uncond))
            )
        edge_index_np[self_loop_edge_type(NODE_OUTDOOR)] = _make_edge_array([0], [0])
        if cfg.include_ahu_nodes and num_ahus > 0:
            edge_index_np[self_loop_edge_type(NODE_AHU)] = _make_edge_array(
                list(range(num_ahus)), list(range(num_ahus))
            )
        if has_hws:
            edge_index_np[self_loop_edge_type(NODE_HWS)] = _make_edge_array([0], [0])

    provenance = {
        "explicit_metadata_relations": [
            "ahu_zone_assignments -> ahu<->conditioned_zone",
            "building_wide_hws -> hws<->conditioned_zone",
        ],
        "derived_geometry_relations": geometry_diag,
        "zone_partitioning": {
            "partition_unconditioned_zones": bool(cfg.partition_unconditioned_zones),
            "num_conditioned_zones": num_zones,
            "num_unconditioned_zones": num_uncond,
        },
        "equipment_edge_directionality": {
            "bidirectional_ahu_zone_edges": bool(cfg.bidirectional_ahu_zone_edges),
            "bidirectional_hws_zone_edges": bool(cfg.bidirectional_hws_zone_edges),
        },
        "weighted_thermal_edges": {
            "enabled": bool(cfg.use_weighted_thermal_edges),
            "include_shared_wall_length": bool(cfg.include_shared_wall_length),
            "include_doorway_opening": bool(cfg.include_doorway_opening),
            "include_exterior_wall_length": bool(cfg.include_exterior_wall_length),
            "active_edge_attr_shapes": {
                str(k): tuple(int(x) for x in v.shape) for k, v in edge_attr_np.items()
            },
        },
        "unresolved_physics": [
            "vertical inter-floor thermal adjacency (skipped: no inter-floor heat sharing in 2D FDM simulator)",
            "wall/envelope material thermal conductivities (not provided in building_meta_data)",
            "unconditioned zones (none in shipped competition buildings; partition switch ready for future experiments)",
        ],
    }

    return StaticBuildingTopology(
        zone_ids=zone_ids,
        vav_ids=vav_ids,
        ahu_ids=ahu_ids,
        has_hws=has_hws,
        ahu_to_zone_indices=ahu_to_zone_indices,
        zone_to_ahu_index=tuple(zone_to_ahu_list),
        zone_is_perimeter=zone_is_perimeter,
        zone_relative_area=zone_relative_area,
        num_floors=num_floors,
        edge_index_np=edge_index_np,
        edge_attr_np=edge_attr_np,
        unconditioned_zone_ids=uncond_zone_ids,
        unconditioned_vav_ids=uncond_vav_ids,
        unconditioned_is_perimeter=uncond_is_perimeter,
        unconditioned_relative_area=uncond_relative_area,
        provenance=provenance,
    )
