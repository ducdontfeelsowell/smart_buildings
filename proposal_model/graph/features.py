"""Entity-level feature construction and physical normalization for heterogeneous graphs.

Produces fixed-dimension, scale-invariant feature matrices per node type so the
same learned InputMLP weights transfer across buildings with arbitrary numbers of
zones, AHUs, floor counts, and climates.
"""

from __future__ import annotations

import numpy as np
import torch

from proposal_model.competition.observation_adapter import (
    CompetitionObservationAdapter,
    ParsedObservation,
)
from proposal_model.config import GraphConfig
from proposal_model.graph.schema import (
    NODE_AHU,
    NODE_CONDITIONED_ZONE,
    NODE_HWS,
    NODE_OUTDOOR,
    NODE_UNCONDITIONED_ZONE,
    StaticBuildingTopology,
)

# Fixed per-node-type base feature widths (independent of building size).
ZONE_BASE_DIM = 10
OUTDOOR_DIM = 12
AHU_DIM = 16
HWS_DIM = 7


def expected_node_input_dims(graph_config: GraphConfig) -> dict[str, int]:
    """Return exact feature dimension per node type for a given GraphConfig."""
    zone_dim = ZONE_BASE_DIM + (OUTDOOR_DIM if graph_config.inject_outdoor_into_zones else 0)
    dims: dict[str, int] = {
        NODE_CONDITIONED_ZONE: zone_dim,
        NODE_UNCONDITIONED_ZONE: zone_dim,
        NODE_OUTDOOR: OUTDOOR_DIM,
    }
    if graph_config.include_ahu_nodes:
        dims[NODE_AHU] = AHU_DIM
    if graph_config.include_hws_node:
        dims[NODE_HWS] = HWS_DIM
    return dims


class NodeFeatureExtractor:
    """Converts `ParsedObservation` into O(1)-scaled per-node-type PyTorch tensors."""

    def __init__(
        self,
        obs_adapter: CompetitionObservationAdapter,
        topology: StaticBuildingTopology,
        graph_config: GraphConfig | None = None,
    ) -> None:
        self.obs_adapter = obs_adapter
        self.topology = topology
        self.graph_config = graph_config or GraphConfig()

        # Precompute building-static per-AHU served-zone counts for scale-invariant normalization.
        self._ahu_zone_counts = np.array(
            [
                max(len(topology.ahu_to_zone_indices.get(i, ())), 1)
                for i in range(topology.num_ahus)
            ],
            dtype=np.float32,
        )
        self._ahu_log_zone_scale = (np.log1p(self._ahu_zone_counts) / 3.0).astype(
            np.float32
        )
        self._num_zones_safe = float(max(topology.num_zones, 1))

        # Precompute static schedule window features (normalized on zone temp scale).
        zt_mean = obs_adapter.zone_temp_mean
        zt_std = obs_adapter.zone_temp_std
        self._comfort_low_norm = float((obs_adapter.comfort_low_k - zt_mean) / zt_std)
        self._comfort_high_norm = float((obs_adapter.comfort_high_k - zt_mean) / zt_std)
        self._eco_low_norm = float((obs_adapter.eco_low_k - zt_mean) / zt_std)
        self._eco_high_norm = float((obs_adapter.eco_high_k - zt_mean) / zt_std)

    def extract_numpy(self, parsed: ParsedObservation) -> dict[str, np.ndarray]:
        """Extract scaled float32 NumPy feature arrays keyed by node type."""
        a = self.obs_adapter
        topo = self.topology

        # --- 1. Outdoor / Global environment node [1, 12] ---
        oat_norm = (parsed.outside_air_temp_kelvin - a.oat_mean) / a.oat_std
        outdoor_vec = np.array(
            [
                oat_norm,
                parsed.hod_cos,
                parsed.hod_sin,
                parsed.dow_cos,
                parsed.dow_sin,
                parsed.comfort_mode_now,
                parsed.comfort_mode_soon,
                parsed.num_occupants_norm,
                self._comfort_low_norm,
                self._comfort_high_norm,
                self._eco_low_norm,
                self._eco_high_norm,
            ],
            dtype=np.float32,
        )
        outdoor_feats = outdoor_vec.reshape(1, OUTDOOR_DIM)

        # --- 2. Conditioned Zone nodes [V, 10 (+12 if inject_outdoor_into_zones)] ---
        heat_sp_norm = (parsed.zone_heat_sp_kelvin - a.zone_temp_mean) / a.zone_temp_std
        cool_sp_norm = (parsed.zone_cool_sp_kelvin - a.zone_temp_mean) / a.zone_temp_std
        # Signed comfort band shortfalls in standardized temperature units:
        # positive heating_err means zone is colder than heating setpoint;
        # positive cooling_err means zone is warmer than cooling setpoint.
        heating_err = (parsed.zone_heat_sp_kelvin - parsed.zone_temp_kelvin) / a.zone_temp_std
        cooling_err = (parsed.zone_temp_kelvin - parsed.zone_cool_sp_kelvin) / a.zone_temp_std
        airflow_sp_scaled = parsed.zone_airflow_sp / 2.0  # nominal VAV max ~2.0 m^3/s

        zone_cols = [
            parsed.zone_temp_norm,
            heat_sp_norm,
            cool_sp_norm,
            parsed.zone_damper_norm,
            parsed.zone_reheat_norm,
            airflow_sp_scaled,
            heating_err,
            cooling_err,
            topo.zone_is_perimeter,
            topo.zone_relative_area,
        ]
        zone_feats = np.stack(zone_cols, axis=-1).astype(np.float32)

        if self.graph_config.inject_outdoor_into_zones and topo.num_zones > 0:
            broadcast_out = np.repeat(outdoor_feats, topo.num_zones, axis=0)
            zone_feats = np.concatenate([zone_feats, broadcast_out], axis=-1)

        features: dict[str, np.ndarray] = {
            NODE_CONDITIONED_ZONE: zone_feats,
            NODE_OUTDOOR: outdoor_feats,
        }

        if self.graph_config.include_unconditioned_type:
            if topo.num_unconditioned_zones == 0:
                features[NODE_UNCONDITIONED_ZONE] = np.zeros(
                    (0, zone_feats.shape[1]), dtype=np.float32
                )
            else:
                u_n = topo.num_unconditioned_zones
                # Passive rooms have no VAV actuators; populate geometry features
                # (perimeter flag, relative area) and zeros for unavailable actuator slots.
                u_cols = [
                    np.zeros(u_n, dtype=np.float32),  # temp_norm (0 if unmonitored)
                    np.zeros(u_n, dtype=np.float32),  # heat_sp_norm
                    np.zeros(u_n, dtype=np.float32),  # cool_sp_norm
                    np.zeros(u_n, dtype=np.float32),  # damper_norm
                    np.zeros(u_n, dtype=np.float32),  # reheat_norm
                    np.zeros(u_n, dtype=np.float32),  # airflow_sp
                    np.zeros(u_n, dtype=np.float32),  # heating_err
                    np.zeros(u_n, dtype=np.float32),  # cooling_err
                    topo.unconditioned_is_perimeter,
                    topo.unconditioned_relative_area,
                ]
                u_feats = np.stack(u_cols, axis=-1).astype(np.float32)
                if self.graph_config.inject_outdoor_into_zones:
                    broadcast_u = np.repeat(outdoor_feats, u_n, axis=0)
                    u_feats = np.concatenate([u_feats, broadcast_u], axis=-1)
                features[NODE_UNCONDITIONED_ZONE] = u_feats

        # --- 3. AHU nodes [K, 16] (Competition adaptation) ---
        if self.graph_config.include_ahu_nodes:
            if topo.num_ahus > 0:
                sat_s_norm = (parsed.ahu_sat_sensor - a.sat_mean) / a.sat_std
                sat_sp_norm = (parsed.ahu_sat_setpoint - a.sat_mean) / a.sat_std
                # Static pressure physical range is [0, 2000] Pa -> center at 1000 Pa
                p_s_norm = (parsed.ahu_pressure_sensor - 1000.0) / 1000.0
                p_sp_norm = (parsed.ahu_pressure_setpoint - 1000.0) / 1000.0
                # Scale airflow per served zone (each VAV max ~2 m^3/s) for topology invariance
                flow_denom = self._ahu_zone_counts * 2.0
                flow_s_norm = parsed.ahu_airflow_sensor / flow_denom
                flow_sp_norm = parsed.ahu_airflow_setpoint / flow_denom
                oa_flow_norm = parsed.ahu_oa_airflow_sensor / flow_denom
                ahu_oat_norm = (parsed.ahu_oat_sensor - a.oat_mean) / a.oat_std
                recirc_norm = (parsed.ahu_recirc_cmd - 0.5) / 0.5
                cool_req_frac = parsed.ahu_cooling_req / self._ahu_zone_counts

                ahu_cols = [
                    sat_s_norm,
                    sat_sp_norm,
                    p_s_norm,
                    p_sp_norm,
                    flow_s_norm,
                    flow_sp_norm,
                    oa_flow_norm,
                    ahu_oat_norm,
                    recirc_norm,
                    cool_req_frac,
                    parsed.ahu_run_cmd,
                    parsed.ahu_supply_fan_cmd,
                    parsed.ahu_exhaust_fan_cmd,
                    parsed.ahu_supply_fan_speed,
                    parsed.ahu_discharge_fan_speed,
                    self._ahu_log_zone_scale,
                ]
                ahu_feats = np.stack(ahu_cols, axis=-1).astype(np.float32)
            else:
                ahu_feats = np.zeros((0, AHU_DIM), dtype=np.float32)
            features[NODE_AHU] = ahu_feats

        # --- 4. Hot Water System node [1, 7] (Competition adaptation) ---
        if self.graph_config.include_hws_node:
            swt_s_norm = (parsed.hws_swt_sensor - a.swt_mean) / a.swt_std
            swt_sp_norm = (parsed.hws_swt_setpoint - a.swt_mean) / a.swt_std
            dp_s_norm = (parsed.hws_dp_sensor - a.dp_mean) / a.dp_std
            heat_req_frac = parsed.hws_heating_req / self._num_zones_safe

            hws_feats = np.array(
                [
                    [
                        swt_s_norm,
                        swt_sp_norm,
                        dp_s_norm,
                        parsed.hws_dp_setpoint_norm,
                        heat_req_frac,
                        parsed.hws_run_status_norm,
                        parsed.hws_run_cmd_norm,
                    ]
                ],
                dtype=np.float32,
            )
            features[NODE_HWS] = hws_feats

        # Defensive numerical hygiene: ensure no NaN/Inf enter the neural network.
        for nt, arr in features.items():
            features[nt] = np.clip(
                np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), -20.0, 20.0
            )
        return features

    def extract_tensors(
        self,
        parsed: ParsedObservation,
        device: torch.device | str = "cpu",
    ) -> dict[str, torch.Tensor]:
        np_feats = self.extract_numpy(parsed)
        return {
            nt: torch.as_tensor(arr, dtype=torch.float32, device=device)
            for nt, arr in np_feats.items()
        }
