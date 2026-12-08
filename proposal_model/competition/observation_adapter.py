"""Competition-specific observation adapter.

Builds fast, field-name-indexed lookup tables ONCE during policy initialization
from `building_meta_data["observation_field_names"]` and
`building_meta_data["observation_normalization_metadata"]`.

Important simulator quirk verified directly against `StandardScoreObservationNormalizer`
and live scenarios:
- The simulator only normalizes a measurement when its exact `measurement_name`
  (without the device prefix) exists in `observation_normalization_metadata`.
- Consequently, `VAV_*_zone_air_temperature_sensor`, `VAV_*_supply_air_damper_percentage_command`,
  `VAV_*_reheat_valve_percentage_command`, `hws_differential_pressure_setpoint`,
  `hws_run_status`, and `hws_supervisor_run_command` arrive ALREADY standardized,
  whereas `VAV_*_zone_air_{heating,cooling}_temperature_setpoint_sensor`, all
  `ahs_ahu_*` fields, and `hws_supply_water_temperature_{sensor,setpoint}` arrive
  in RAW physical units (Kelvin, Pascals, m^3/s, etc.).

This adapter handles that distinction deterministically using the exact
`observation_normalization_metadata` dictionary so all downstream node features
are cleanly scaled to O(1) across buildings and climates.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from proposal_model.graph.schema import StaticBuildingTopology


@dataclass(frozen=True)
class ParsedObservation:
    """Structured per-entity raw/normalized observations extracted from flat `obs`."""

    # Per-zone arrays, shape (V,)
    zone_temp_norm: np.ndarray
    zone_temp_kelvin: np.ndarray
    zone_heat_sp_kelvin: np.ndarray
    zone_cool_sp_kelvin: np.ndarray
    zone_damper_norm: np.ndarray
    zone_reheat_norm: np.ndarray
    zone_airflow_sp: np.ndarray

    # Per-AHU arrays, shape (K,)
    ahu_sat_sensor: np.ndarray
    ahu_sat_setpoint: np.ndarray
    ahu_pressure_sensor: np.ndarray
    ahu_pressure_setpoint: np.ndarray
    ahu_airflow_sensor: np.ndarray
    ahu_airflow_setpoint: np.ndarray
    ahu_oa_airflow_sensor: np.ndarray
    ahu_oat_sensor: np.ndarray
    ahu_recirc_cmd: np.ndarray
    ahu_cooling_req: np.ndarray
    ahu_run_cmd: np.ndarray
    ahu_supply_fan_cmd: np.ndarray
    ahu_exhaust_fan_cmd: np.ndarray
    ahu_supply_fan_speed: np.ndarray
    ahu_discharge_fan_speed: np.ndarray

    # Hot Water System scalars (float32)
    hws_swt_sensor: float
    hws_swt_setpoint: float
    hws_dp_sensor: float
    hws_dp_setpoint_norm: float
    hws_heating_req: float
    hws_run_status_norm: float
    hws_run_cmd_norm: float

    # Outdoor & global temporal/schedule scalars (float32)
    outside_air_temp_kelvin: float
    hod_cos: float
    hod_sin: float
    dow_cos: float
    dow_sin: float
    comfort_mode_now: float
    comfort_mode_soon: float
    num_occupants_norm: float


class CompetitionObservationAdapter:
    """Maps flat simulator observations into entity-aligned arrays using cached index tables."""

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        topology: StaticBuildingTopology,
    ) -> None:
        self.topology = topology
        self.field_names: list[str] = list(
            building_meta_data.get("observation_field_names", [])
        )
        self.expected_obs_dim = len(self.field_names)
        self._name_to_idx: dict[str, int] = {
            name: idx for idx, name in enumerate(self.field_names)
        }

        self.obs_norm_meta: Mapping[str, Mapping[str, float]] = building_meta_data.get(
            "observation_normalization_metadata", {}
        )

        # Zone temperature normalization constants (used to denormalize zone temp
        # and normalize raw Kelvin heating/cooling setpoints onto the same scale).
        zt_meta = self.obs_norm_meta.get("zone_air_temperature_sensor", {})
        self.zone_temp_mean = float(zt_meta.get("sample_mean", 295.0))
        self.zone_temp_std = max(float(zt_meta.get("sample_std", 5.0)), 1e-6)

        oat_meta = self.obs_norm_meta.get("outside_air_temperature_sensor", {})
        self.oat_mean = float(oat_meta.get("sample_mean", 295.0))
        self.oat_std = max(float(oat_meta.get("sample_std", 10.0)), 1e-6)

        sat_meta = self.obs_norm_meta.get("supply_air_temperature_sensor", {})
        self.sat_mean = float(sat_meta.get("sample_mean", 290.0))
        self.sat_std = max(float(sat_meta.get("sample_std", 5.0)), 1e-6)

        swt_meta = self.obs_norm_meta.get("supply_water_setpoint", {})
        self.swt_mean = float(swt_meta.get("sample_mean", 330.0))
        self.swt_std = max(float(swt_meta.get("sample_std", 20.0)), 1e-6)

        dp_meta = self.obs_norm_meta.get("differential_pressure_setpoint", {})
        self.dp_mean = float(dp_meta.get("sample_mean", 10.0))
        self.dp_std = max(float(dp_meta.get("sample_std", 6.0)), 1e-6)

        comfort_window = building_meta_data.get("comfort_temp_window", (294.0, 297.0))
        eco_window = building_meta_data.get("eco_temp_window", (289.0, 298.0))
        self.comfort_low_k = float(comfort_window[0])
        self.comfort_high_k = float(comfort_window[1])
        self.eco_low_k = float(eco_window[0])
        self.eco_high_k = float(eco_window[1])

        self._build_index_tables()

    def _idx_array(self, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Return (indices, valid_mask) arrays for fast vectorized lookup."""
        idxs = np.zeros(len(names), dtype=np.int64)
        mask = np.zeros(len(names), dtype=bool)
        for i, name in enumerate(names):
            idx = self._name_to_idx.get(name)
            if idx is not None:
                idxs[i] = idx
                mask[i] = True
        return idxs, mask

    def _single_idx(self, name: str) -> int | None:
        return self._name_to_idx.get(name)

    def _build_index_tables(self) -> None:
        vavs = self.topology.vav_ids
        ahus = self.topology.ahu_ids

        # Zone / VAV field index tables
        self._z_temp_idx, self._z_temp_mask = self._idx_array(
            [f"{v}_zone_air_temperature_sensor" for v in vavs]
        )
        self._z_heat_sp_idx, self._z_heat_sp_mask = self._idx_array(
            [f"{v}_zone_air_heating_temperature_setpoint_sensor" for v in vavs]
        )
        self._z_cool_sp_idx, self._z_cool_sp_mask = self._idx_array(
            [f"{v}_zone_air_cooling_temperature_setpoint_sensor" for v in vavs]
        )
        self._z_damper_idx, self._z_damper_mask = self._idx_array(
            [f"{v}_supply_air_damper_percentage_command" for v in vavs]
        )
        self._z_reheat_idx, self._z_reheat_mask = self._idx_array(
            [f"{v}_reheat_valve_percentage_command" for v in vavs]
        )
        self._z_flow_sp_idx, self._z_flow_sp_mask = self._idx_array(
            [f"{v}_supply_air_flowrate_setpoint" for v in vavs]
        )

        # Track exact normalization status of VAV fields from simulator normalizer keys
        self._z_temp_is_norm = "zone_air_temperature_sensor" in self.obs_norm_meta
        self._z_heat_sp_is_norm = (
            "zone_air_heating_temperature_setpoint_sensor" in self.obs_norm_meta
        )
        self._z_cool_sp_is_norm = (
            "zone_air_cooling_temperature_setpoint_sensor" in self.obs_norm_meta
        )
        self._z_damper_is_norm = (
            "supply_air_damper_percentage_command" in self.obs_norm_meta
        )
        self._z_reheat_is_norm = "reheat_valve_percentage_command" in self.obs_norm_meta

        # AHU field index tables
        self._a_sat_s_idx, self._a_sat_s_mask = self._idx_array(
            [f"ahs_{a}_supply_air_temperature_sensor" for a in ahus]
        )
        self._a_sat_sp_idx, self._a_sat_sp_mask = self._idx_array(
            [f"ahs_{a}_supply_air_temperature_setpoint" for a in ahus]
        )
        self._a_p_s_idx, self._a_p_s_mask = self._idx_array(
            [f"ahs_{a}_supply_air_static_pressure_sensor" for a in ahus]
        )
        self._a_p_sp_idx, self._a_p_sp_mask = self._idx_array(
            [f"ahs_{a}_supply_air_static_pressure_setpoint" for a in ahus]
        )
        self._a_flow_s_idx, self._a_flow_s_mask = self._idx_array(
            [f"ahs_{a}_supply_air_flowrate_sensor" for a in ahus]
        )
        self._a_flow_sp_idx, self._a_flow_sp_mask = self._idx_array(
            [f"ahs_{a}_supply_air_flowrate_setpoint" for a in ahus]
        )
        self._a_oa_flow_idx, self._a_oa_flow_mask = self._idx_array(
            [f"ahs_{a}_outside_air_flowrate_sensor" for a in ahus]
        )
        self._a_oat_idx, self._a_oat_mask = self._idx_array(
            [f"ahs_{a}_outside_air_temperature_sensor" for a in ahus]
        )
        self._a_recirc_idx, self._a_recirc_mask = self._idx_array(
            [f"ahs_{a}_recirculation_percentage_command" for a in ahus]
        )
        self._a_cool_req_idx, self._a_cool_req_mask = self._idx_array(
            [f"ahs_{a}_cooling_request_count" for a in ahus]
        )
        self._a_run_idx, self._a_run_mask = self._idx_array(
            [f"ahs_{a}_supervisor_run_command" for a in ahus]
        )
        self._a_sfan_idx, self._a_sfan_mask = self._idx_array(
            [f"ahs_{a}_supply_fan_run_command" for a in ahus]
        )
        self._a_efan_idx, self._a_efan_mask = self._idx_array(
            [f"ahs_{a}_exhaust_fan_run_command" for a in ahus]
        )
        self._a_sfan_spd_idx, self._a_sfan_spd_mask = self._idx_array(
            [f"ahs_{a}_supply_fan_speed_percentage_command" for a in ahus]
        )
        self._a_dfan_spd_idx, self._a_dfan_spd_mask = self._idx_array(
            [f"ahs_{a}_discharge_fan_speed_percentage_command" for a in ahus]
        )

        # HWS scalar indices
        self._hws_swt_s_idx = self._single_idx("hws_supply_water_temperature_sensor")
        self._hws_swt_sp_idx = self._single_idx("hws_supply_water_temperature_setpoint")
        self._hws_dp_s_idx = self._single_idx("hws_differential_pressure_sensor")
        self._hws_dp_sp_idx = self._single_idx("hws_differential_pressure_setpoint")
        self._hws_heat_req_idx = self._single_idx("hws_heating_request_count")
        self._hws_run_status_idx = self._single_idx("hws_run_status")
        self._hws_run_cmd_idx = self._single_idx("hws_supervisor_run_command")

        self._hws_dp_sp_is_norm = "differential_pressure_setpoint" in self.obs_norm_meta
        self._hws_run_status_is_norm = "run_status" in self.obs_norm_meta
        self._hws_run_cmd_is_norm = "supervisor_run_command" in self.obs_norm_meta

        # Outdoor / global temporal & schedule indices
        self._oat_fallback_indices = np.array(
            [
                i
                for i, name in enumerate(self.field_names)
                if "outside_air_temperature_sensor" in name
            ],
            dtype=np.int64,
        )
        self._hod_cos_idx = self._single_idx("hod_cos_000")
        self._hod_sin_idx = self._single_idx("hod_sin_000")
        self._dow_cos_idx = self._single_idx("dow_cos_000")
        self._dow_sin_idx = self._single_idx("dow_sin_000")
        self._comfort_now_idx = self._single_idx("comfort_mode_now")
        self._comfort_soon_idx = self._single_idx("comfort_mode_soon")
        self._num_occ_idx = self._single_idx("num_occupants")

    @staticmethod
    def _gather(
        obs: np.ndarray, indices: np.ndarray, mask: np.ndarray, default: float = 0.0
    ) -> np.ndarray:
        out = np.full(len(indices), default, dtype=np.float32)
        if np.any(mask):
            out[mask] = obs[indices[mask]]
        return out

    @staticmethod
    def _scalar(obs: np.ndarray, idx: int | None, default: float = 0.0) -> float:
        if idx is None or idx >= obs.shape[0]:
            return float(default)
        val = float(obs[idx])
        return val if np.isfinite(val) else float(default)

    def parse(self, obs: np.ndarray) -> ParsedObservation:
        """Parse a flat simulator observation vector into entity-aligned arrays."""
        arr = np.asarray(obs, dtype=np.float32).reshape(-1)
        if self.expected_obs_dim > 0 and arr.shape[0] != self.expected_obs_dim:
            raise ValueError(
                f"Observation length {arr.shape[0]} does not match metadata "
                f"observation_field_names length {self.expected_obs_dim}."
            )
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

        # Comfort/eco schedule flags (needed as fallback if per-zone setpoint sensor absent)
        comfort_now = self._scalar(arr, self._comfort_now_idx, 0.0)
        comfort_soon = self._scalar(arr, self._comfort_soon_idx, 0.0)
        default_low_k = self.comfort_low_k if comfort_now > 0.5 else self.eco_low_k
        default_high_k = self.comfort_high_k if comfort_now > 0.5 else self.eco_high_k

        # --- Zones ---
        raw_z_temp = self._gather(arr, self._z_temp_idx, self._z_temp_mask, 0.0)
        if self._z_temp_is_norm:
            zone_temp_norm = raw_z_temp
            zone_temp_kelvin = raw_z_temp * self.zone_temp_std + self.zone_temp_mean
        else:
            zone_temp_kelvin = raw_z_temp
            zone_temp_norm = (raw_z_temp - self.zone_temp_mean) / self.zone_temp_std

        zone_heat_sp_k = self._gather(
            arr, self._z_heat_sp_idx, self._z_heat_sp_mask, default_low_k
        )
        zone_cool_sp_k = self._gather(
            arr, self._z_cool_sp_idx, self._z_cool_sp_mask, default_high_k
        )
        if self._z_heat_sp_is_norm:
            zone_heat_sp_k = zone_heat_sp_k * self.zone_temp_std + self.zone_temp_mean
        if self._z_cool_sp_is_norm:
            zone_cool_sp_k = zone_cool_sp_k * self.zone_temp_std + self.zone_temp_mean

        zone_damper = self._gather(arr, self._z_damper_idx, self._z_damper_mask, 0.0)
        if not self._z_damper_is_norm:
            zone_damper = (zone_damper - 0.5) / 0.5

        zone_reheat = self._gather(arr, self._z_reheat_idx, self._z_reheat_mask, 0.0)
        if not self._z_reheat_is_norm:
            zone_reheat = (zone_reheat - 0.5) / 0.5

        zone_airflow_sp = self._gather(
            arr, self._z_flow_sp_idx, self._z_flow_sp_mask, 0.0
        )

        # --- AHUs ---
        ahu_sat_s = self._gather(arr, self._a_sat_s_idx, self._a_sat_s_mask, self.sat_mean)
        ahu_sat_sp = self._gather(
            arr, self._a_sat_sp_idx, self._a_sat_sp_mask, self.sat_mean
        )
        ahu_p_s = self._gather(arr, self._a_p_s_idx, self._a_p_s_mask, 0.0)
        ahu_p_sp = self._gather(arr, self._a_p_sp_idx, self._a_p_sp_mask, 0.0)
        ahu_flow_s = self._gather(arr, self._a_flow_s_idx, self._a_flow_s_mask, 0.0)
        ahu_flow_sp = self._gather(arr, self._a_flow_sp_idx, self._a_flow_sp_mask, 0.0)
        ahu_oa_flow = self._gather(arr, self._a_oa_flow_idx, self._a_oa_flow_mask, 0.0)
        ahu_oat = self._gather(arr, self._a_oat_idx, self._a_oat_mask, self.oat_mean)
        ahu_recirc = self._gather(arr, self._a_recirc_idx, self._a_recirc_mask, 0.5)
        ahu_cool_req = self._gather(arr, self._a_cool_req_idx, self._a_cool_req_mask, 0.0)
        ahu_run = self._gather(arr, self._a_run_idx, self._a_run_mask, 0.0)
        ahu_sfan = self._gather(arr, self._a_sfan_idx, self._a_sfan_mask, 0.0)
        ahu_efan = self._gather(arr, self._a_efan_idx, self._a_efan_mask, 0.0)
        ahu_sfan_spd = self._gather(
            arr, self._a_sfan_spd_idx, self._a_sfan_spd_mask, 0.0
        )
        ahu_dfan_spd = self._gather(
            arr, self._a_dfan_spd_idx, self._a_dfan_spd_mask, 0.0
        )

        # --- Hot Water System ---
        hws_swt_s = self._scalar(arr, self._hws_swt_s_idx, self.swt_mean)
        hws_swt_sp = self._scalar(arr, self._hws_swt_sp_idx, self.swt_mean)
        hws_dp_s = self._scalar(arr, self._hws_dp_s_idx, 0.0)
        hws_dp_sp = self._scalar(arr, self._hws_dp_sp_idx, 0.0)
        if not self._hws_dp_sp_is_norm:
            hws_dp_sp = (hws_dp_sp - self.dp_mean) / self.dp_std
        hws_heat_req = self._scalar(arr, self._hws_heat_req_idx, 0.0)
        hws_run_status = self._scalar(arr, self._hws_run_status_idx, 0.0)
        if not self._hws_run_status_is_norm:
            hws_run_status = (hws_run_status - 0.5) / 0.5
        hws_run_cmd = self._scalar(arr, self._hws_run_cmd_idx, 0.0)
        if not self._hws_run_cmd_is_norm:
            hws_run_cmd = (hws_run_cmd - 0.5) / 0.5

        # --- Outdoor / Global ---
        if len(self._oat_fallback_indices) > 0:
            oat_vals = arr[self._oat_fallback_indices]
            outside_air_temp_k = float(np.mean(oat_vals))
            # If the outdoor sensor happened to be normalized in a custom config,
            # detect via exact measurement name check (values around [-10, 10] vs Kelvin > 150).
            if outside_air_temp_k < 150.0:
                outside_air_temp_k = outside_air_temp_k * self.oat_std + self.oat_mean
        else:
            outside_air_temp_k = self.oat_mean

        return ParsedObservation(
            zone_temp_norm=zone_temp_norm,
            zone_temp_kelvin=zone_temp_kelvin,
            zone_heat_sp_kelvin=zone_heat_sp_k,
            zone_cool_sp_kelvin=zone_cool_sp_k,
            zone_damper_norm=zone_damper,
            zone_reheat_norm=zone_reheat,
            zone_airflow_sp=zone_airflow_sp,
            ahu_sat_sensor=ahu_sat_s,
            ahu_sat_setpoint=ahu_sat_sp,
            ahu_pressure_sensor=ahu_p_s,
            ahu_pressure_setpoint=ahu_p_sp,
            ahu_airflow_sensor=ahu_flow_s,
            ahu_airflow_setpoint=ahu_flow_sp,
            ahu_oa_airflow_sensor=ahu_oa_flow,
            ahu_oat_sensor=ahu_oat,
            ahu_recirc_cmd=ahu_recirc,
            ahu_cooling_req=ahu_cool_req,
            ahu_run_cmd=ahu_run,
            ahu_supply_fan_cmd=ahu_sfan,
            ahu_exhaust_fan_cmd=ahu_efan,
            ahu_supply_fan_speed=ahu_sfan_spd,
            ahu_discharge_fan_speed=ahu_dfan_spd,
            hws_swt_sensor=hws_swt_s,
            hws_swt_setpoint=hws_swt_sp,
            hws_dp_sensor=hws_dp_s,
            hws_dp_setpoint_norm=hws_dp_sp,
            hws_heating_req=hws_heat_req,
            hws_run_status_norm=hws_run_status,
            hws_run_cmd_norm=hws_run_cmd,
            outside_air_temp_kelvin=outside_air_temp_k,
            hod_cos=self._scalar(arr, self._hod_cos_idx, 0.0),
            hod_sin=self._scalar(arr, self._hod_sin_idx, 0.0),
            dow_cos=self._scalar(arr, self._dow_cos_idx, 0.0),
            dow_sin=self._scalar(arr, self._dow_sin_idx, 0.0),
            comfort_mode_now=comfort_now,
            comfort_mode_soon=comfort_soon,
            num_occupants_norm=self._scalar(arr, self._num_occ_idx, 0.0),
        )
