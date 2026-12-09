"""Competition-specific hybrid action adapter and spec validator.

Assembles entity-level policy outputs (per-AHU, HWS, and per-VAV/zone) into the
exact interleaved continuous and discrete vectors expected by `HybridActionEnvironment`,
using ONLY runtime `building_meta_data` index mappings:
    - `temp_indices`
    - `pressure_indices` (first K are AHU static pressure; last entry is HWS differential pressure)
    - `recirculation_indices`
    - `water_indices`
    - `zone_action_indices` (dict mapping `VAV_N` -> setpoint_name -> continuous index)

Never hardcodes building dimensions or fixed array offsets.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from proposal_model.competition.observation_adapter import ParsedObservation
from proposal_model.config import RulesConfig
from proposal_model.graph.schema import StaticBuildingTopology

DAMPER_FIELD = "supply_air_damper_percentage_command"
REHEAT_FIELD = "reheat_valve_percentage_command"


@dataclass(frozen=True)
class EntityActions:
    """Structured entity-level actions produced by HVAC-GRACE policy heads.

    All continuous values are expected in `[-1, 1]` and discrete values in `{0, 1}`.
    """

    # Paper core output: per-conditioned-zone VAV continuous actions, shape (V, 2)
    # Column 0: supply_air_damper_percentage_command
    # Column 1: reheat_valve_percentage_command
    zone_continuous: np.ndarray | torch.Tensor

    # Competition adaptation outputs:
    # AHU continuous actions, shape (K, 3): [supply_air_temp, static_pressure, recirculation]
    ahu_continuous: np.ndarray | torch.Tensor
    # AHU discrete run commands, shape (K,) in {0, 1}
    ahu_discrete: np.ndarray | torch.Tensor
    # HWS continuous actions, shape (2,): [supply_water_temp, differential_pressure]
    hws_continuous: np.ndarray | torch.Tensor
    # HWS discrete run command, shape (1,) or scalar in {0, 1}
    hws_discrete: np.ndarray | torch.Tensor


class CompetitionActionAdapter:
    """Scatters entity-level outputs into valid simulator hybrid action dicts."""

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Mapping[str, Any],
        topology: StaticBuildingTopology,
        rules_config: RulesConfig | None = None,
    ) -> None:
        self.topology = topology
        self.action_spec = action_spec
        self.rules_config = rules_config

        # Authoritative dimensions from action_spec (verified against metadata).
        self.n_continuous = int(action_spec["continuous_action"].shape[0])
        self.n_discrete = int(action_spec["discrete_action"].shape[0])

        meta_n_cont = int(building_meta_data.get("n_continuous_action", self.n_continuous))
        meta_n_disc = int(building_meta_data.get("n_discrete_action", self.n_discrete))
        if meta_n_cont != self.n_continuous or meta_n_disc != self.n_discrete:
            raise ValueError(
                f"Metadata action sizes ({meta_n_cont}, {meta_n_disc}) do not match "
                f"action_spec ({self.n_continuous}, {self.n_discrete})."
            )

        self.cont_low = self._spec_bound(action_spec["continuous_action"], "low", -1.0)
        self.cont_high = self._spec_bound(action_spec["continuous_action"], "high", 1.0)
        self.disc_low = int(self._spec_bound(action_spec["discrete_action"], "low", 0))
        self.disc_high = int(self._spec_bound(action_spec["discrete_action"], "high", 1))

        # Parse metadata index maps once at initialization.
        self.temp_indices: list[int] = [int(i) for i in building_meta_data.get("temp_indices", [])]
        raw_pressure_indices: list[int] = [
            int(i) for i in building_meta_data.get("pressure_indices", [])
        ]
        self.recirculation_indices: list[int] = [
            int(i) for i in building_meta_data.get("recirculation_indices", [])
        ]
        self.water_indices: list[int] = [int(i) for i in building_meta_data.get("water_indices", [])]
        zone_action_indices: Mapping[str, Mapping[str, int]] = building_meta_data.get(
            "zone_action_indices", {}
        )

        self.num_ahus = len(self.temp_indices)
        if topology.num_ahus > 0 and self.num_ahus != topology.num_ahus:
            raise ValueError(
                f"Topology has {topology.num_ahus} AHUs but metadata temp_indices has "
                f"{self.num_ahus} entries."
            )

        # Per `evaluate.py` and `PIDPolicy`: pressure_indices holds K AHU static pressures
        # followed by the HWS differential pressure setpoint.
        self.ahu_pressure_indices: list[int] = raw_pressure_indices[: self.num_ahus]
        self.hws_temp_idx: int | None = (
            self.water_indices[0] if len(self.water_indices) > 0 else None
        )
        self.hws_pressure_idx: int | None = (
            raw_pressure_indices[-1] if len(raw_pressure_indices) > self.num_ahus else None
        )

        # Discrete layout verified from `scenario_generator.py` & `PIDPolicy`:
        # indices 0..K-1 -> AHU_1..AHU_K run commands; index K (n_discrete - 1) -> HWS run command.
        self.ahu_discrete_indices: list[int] = list(range(min(self.num_ahus, self.n_discrete)))
        self.hws_discrete_idx: int | None = (
            self.n_discrete - 1 if self.n_discrete > self.num_ahus else None
        )

        # Precompute vectorized scatter arrays for VAV dampers and reheat valves.
        self._damper_node_idx: list[int] = []
        self._damper_act_idx: list[int] = []
        self._reheat_node_idx: list[int] = []
        self._reheat_act_idx: list[int] = []

        for z_idx, vav_id in enumerate(topology.vav_ids):
            vav_map = zone_action_indices.get(vav_id, {})
            if DAMPER_FIELD in vav_map:
                self._damper_node_idx.append(z_idx)
                self._damper_act_idx.append(int(vav_map[DAMPER_FIELD]))
            if REHEAT_FIELD in vav_map:
                self._reheat_node_idx.append(z_idx)
                self._reheat_act_idx.append(int(vav_map[REHEAT_FIELD]))

        self._damper_node_arr = np.asarray(self._damper_node_idx, dtype=np.int64)
        self._damper_act_arr = np.asarray(self._damper_act_idx, dtype=np.int64)
        self._reheat_node_arr = np.asarray(self._reheat_node_idx, dtype=np.int64)
        self._reheat_act_arr = np.asarray(self._reheat_act_idx, dtype=np.int64)

        # Verify complete coverage of all continuous and discrete action slots.
        self._verify_slot_coverage()

    @staticmethod
    def _spec_bound(spec: Any, attr: str, fallback: float) -> float:
        if hasattr(spec, attr):
            val = getattr(spec, attr)
            arr = np.asarray(val)
            return float(np.min(arr) if attr == "low" else np.max(arr))
        alt = "minimum" if attr == "low" else "maximum"
        if hasattr(spec, alt):
            val = getattr(spec, alt)
            arr = np.asarray(val)
            return float(np.min(arr) if attr == "low" else np.max(arr))
        return float(fallback)

    def _verify_slot_coverage(self) -> None:
        assigned_cont: list[int] = []
        assigned_cont.extend(self.temp_indices)
        assigned_cont.extend(self.ahu_pressure_indices)
        assigned_cont.extend(self.recirculation_indices)
        if self.hws_temp_idx is not None:
            assigned_cont.append(self.hws_temp_idx)
        if self.hws_pressure_idx is not None:
            assigned_cont.append(self.hws_pressure_idx)
        assigned_cont.extend(self._damper_act_idx)
        assigned_cont.extend(self._reheat_act_idx)

        self.unassigned_continuous_indices: tuple[int, ...] = tuple(
            sorted(set(range(self.n_continuous)) - set(assigned_cont))
        )
        if len(assigned_cont) != len(set(assigned_cont)):
            raise ValueError(
                f"Duplicate continuous action index assignments detected: {assigned_cont}"
            )

        assigned_disc: list[int] = list(self.ahu_discrete_indices)
        if self.hws_discrete_idx is not None:
            assigned_disc.append(self.hws_discrete_idx)
        self.unassigned_discrete_indices: tuple[int, ...] = tuple(
            sorted(set(range(self.n_discrete)) - set(assigned_disc))
        )

    @staticmethod
    def _to_numpy(x: np.ndarray | torch.Tensor, dtype: Any) -> np.ndarray:
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy().astype(dtype, copy=False)
        return np.asarray(x, dtype=dtype)

    def _apply_tier1_interlocks(
        self,
        zone_c: np.ndarray,
        ahu_d: np.ndarray,
        hws_d: np.ndarray,
        parsed_obs: ParsedObservation,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Apply Tier 1 physics interlocks (documented in `proposal_model/RULES.md`)."""
        assert self.rules_config is not None
        rc = self.rules_config
        zone_c = zone_c.copy()
        ahu_d = ahu_d.copy()
        hws_d = hws_d.copy()

        z_temp = parsed_obs.zone_temp_kelvin
        z_heat = parsed_obs.zone_heat_sp_kelvin
        z_cool = parsed_obs.zone_cool_sp_kelvin
        n_zones = min(zone_c.shape[0], len(z_temp), len(z_heat), len(z_cool))

        # Rule T1-1: VAV anti-fighting — close reheat valve when zone is above heating setpoint + margin.
        if rc.vav_no_reheat_when_warm and n_zones > 0 and zone_c.shape[1] >= 2:
            valid = np.isfinite(z_temp[:n_zones]) & np.isfinite(z_heat[:n_zones])
            warm_mask = valid & (z_temp[:n_zones] > (z_heat[:n_zones] + float(rc.reheat_warm_margin_k)))
            zone_c[:n_zones, 1] = np.where(warm_mask, self.cont_low, zone_c[:n_zones, 1])

        # Rule T1-2: HWS shutoff when zero VAVs call for reheat and all zones are >= heating setpoint.
        if rc.hws_off_when_no_reheat_demand and n_zones > 0 and hws_d.size > 0 and zone_c.shape[1] >= 2:
            valid = np.isfinite(z_temp[:n_zones]) & np.isfinite(z_heat[:n_zones])
            all_reheat_closed = bool(np.all(zone_c[:n_zones, 1] <= float(rc.reheat_closed_threshold)))
            all_above_heat_sp = bool(np.all(valid & (z_temp[:n_zones] >= z_heat[:n_zones])))
            if all_reheat_closed and all_above_heat_sp:
                hws_d[0] = 0

        # Rule T1-3: Eco-mode AHU idle shutoff (leaves comfort_mode_soon == 1 unmasked for pre-conditioning).
        if (
            rc.ahu_off_in_eco_when_in_band
            and parsed_obs.comfort_mode_now < 0.5
            and parsed_obs.comfort_mode_soon < 0.5
            and self.num_ahus > 0
            and n_zones > 0
        ):
            for ahu_idx in range(min(self.num_ahus, ahu_d.size)):
                served = self.topology.ahu_to_zone_indices.get(ahu_idx, ())
                if not served:
                    continue
                idx_arr = np.asarray([z for z in served if z < n_zones], dtype=np.int64)
                if idx_arr.size == 0:
                    continue
                t_s = z_temp[idx_arr]
                lo_s = z_heat[idx_arr]
                hi_s = z_cool[idx_arr]
                valid_band = (
                    np.isfinite(t_s)
                    & np.isfinite(lo_s)
                    & np.isfinite(hi_s)
                    & (hi_s > lo_s)
                )
                if bool(np.all(valid_band & (t_s >= lo_s) & (t_s <= hi_s))):
                    ahu_d[ahu_idx] = 0

        return zone_c, ahu_d, hws_d

    def assemble(
        self,
        entity_actions: EntityActions,
        parsed_obs: ParsedObservation | None = None,
    ) -> dict[str, np.ndarray]:
        """Scatter entity-level policy outputs into a validated simulator action dict."""
        zone_c = self._to_numpy(entity_actions.zone_continuous, np.float32)
        ahu_c = self._to_numpy(entity_actions.ahu_continuous, np.float32)
        ahu_d = self._to_numpy(entity_actions.ahu_discrete, np.int32).reshape(-1)
        hws_c = self._to_numpy(entity_actions.hws_continuous, np.float32).reshape(-1)
        hws_d = self._to_numpy(entity_actions.hws_discrete, np.int32).reshape(-1)

        if (
            self.rules_config is not None
            and self.rules_config.enable_tier1_interlocks
            and parsed_obs is not None
        ):
            zone_c, ahu_d, hws_d = self._apply_tier1_interlocks(
                zone_c, ahu_d, hws_d, parsed_obs
            )

        # Initialize to -1.0 (rest / minimum) rather than 0.0 (mid-range) so no actuator
        # accidentally sits half-open if an unexpected extra slot exists.
        continuous = np.full(self.n_continuous, self.cont_low, dtype=np.float32)
        discrete = np.full(self.n_discrete, self.disc_low, dtype=np.int32)

        # 1. AHU continuous & discrete slots
        if self.num_ahus > 0:
            if ahu_c.shape[0] < self.num_ahus or ahu_c.shape[1] < 3:
                raise ValueError(
                    f"Expected ahu_continuous shape ({self.num_ahus}, 3), got {ahu_c.shape}"
                )
            for i, idx in enumerate(self.temp_indices):
                continuous[idx] = ahu_c[i, 0]
            for i, idx in enumerate(self.ahu_pressure_indices):
                continuous[idx] = ahu_c[i, 1]
            for i, idx in enumerate(self.recirculation_indices):
                continuous[idx] = ahu_c[i, 2]
            for i, idx in enumerate(self.ahu_discrete_indices):
                discrete[idx] = ahu_d[i]

        # 2. HWS continuous & discrete slots
        if self.hws_temp_idx is not None:
            continuous[self.hws_temp_idx] = hws_c[0]
        if self.hws_pressure_idx is not None:
            continuous[self.hws_pressure_idx] = hws_c[1]
        if self.hws_discrete_idx is not None:
            discrete[self.hws_discrete_idx] = hws_d[0]

        # 3. Per-VAV (Conditioned Zone) continuous slots
        if len(self._damper_act_arr) > 0:
            continuous[self._damper_act_arr] = zone_c[self._damper_node_arr, 0]
        if len(self._reheat_act_arr) > 0:
            continuous[self._reheat_act_arr] = zone_c[self._reheat_node_arr, 1]

        return self.validate({"continuous_action": continuous, "discrete_action": discrete})

    def disassemble(self, env_action: Mapping[str, Any]) -> EntityActions:
        """Inverse of `assemble`: gather a flat simulator action dict into `EntityActions`.

        Used by Behavior Cloning (`proposal_model/rl/bc.py`) to convert expert
        controller outputs (e.g., `PIDWaterResetPolicy`) into entity-aligned targets.
        """
        continuous = np.asarray(env_action["continuous_action"], dtype=np.float32).reshape(-1)
        discrete = np.asarray(env_action["discrete_action"], dtype=np.int32).reshape(-1)

        V = self.topology.num_zones
        K = self.num_ahus

        zone_c = np.full((V, 2), self.cont_low, dtype=np.float32)
        if len(self._damper_act_arr) > 0:
            zone_c[self._damper_node_arr, 0] = continuous[self._damper_act_arr]
        if len(self._reheat_act_arr) > 0:
            zone_c[self._reheat_node_arr, 1] = continuous[self._reheat_act_arr]

        ahu_c = np.full((K, 3), self.cont_low, dtype=np.float32)
        for i, idx in enumerate(self.temp_indices):
            ahu_c[i, 0] = continuous[idx]
        for i, idx in enumerate(self.ahu_pressure_indices):
            ahu_c[i, 1] = continuous[idx]
        for i, idx in enumerate(self.recirculation_indices):
            ahu_c[i, 2] = continuous[idx]

        ahu_d = np.zeros((K,), dtype=np.int32)
        for i, idx in enumerate(self.ahu_discrete_indices):
            ahu_d[i] = discrete[idx]

        hws_c = np.full((2,), self.cont_low, dtype=np.float32)
        if self.hws_temp_idx is not None:
            hws_c[0] = continuous[self.hws_temp_idx]
        if self.hws_pressure_idx is not None:
            hws_c[1] = continuous[self.hws_pressure_idx]

        hws_d = np.zeros((1,), dtype=np.int32)
        if self.hws_discrete_idx is not None:
            hws_d[0] = discrete[self.hws_discrete_idx]

        return EntityActions(
            zone_continuous=zone_c,
            ahu_continuous=ahu_c,
            ahu_discrete=ahu_d,
            hws_continuous=hws_c,
            hws_discrete=hws_d,
        )

    def validate(self, action: Mapping[str, Any]) -> dict[str, np.ndarray]:
        """Validate shapes, dtypes, finiteness, and bounds against `action_spec`."""
        continuous = np.asarray(action["continuous_action"], dtype=np.float32)
        discrete = np.asarray(action["discrete_action"], dtype=np.int32)

        if continuous.shape != (self.n_continuous,):
            raise ValueError(
                f"continuous_action shape {continuous.shape} != ({self.n_continuous},)"
            )
        if discrete.shape != (self.n_discrete,):
            raise ValueError(
                f"discrete_action shape {discrete.shape} != ({self.n_discrete},)"
            )
        if not np.all(np.isfinite(continuous)):
            raise ValueError("continuous_action contains NaN or infinite values.")
        if not np.all(np.isfinite(discrete)):
            raise ValueError("discrete_action contains non-finite values.")

        # Clip defensively for floating-point edge precision (e.g. +/-1.0000001).
        continuous = np.clip(continuous, self.cont_low, self.cont_high).astype(
            np.float32, copy=False
        )
        discrete = np.clip(discrete, self.disc_low, self.disc_high).astype(
            np.int32, copy=False
        )

        if not np.all((discrete == 0) | (discrete == 1)):
            raise ValueError(f"discrete_action must be in {{0, 1}}, got {discrete}")

        return {
            "continuous_action": continuous,
            "discrete_action": discrete,
        }
