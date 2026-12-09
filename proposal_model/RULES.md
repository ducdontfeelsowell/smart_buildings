# `proposal_model` Hardcoded Rules & Physics Interlocks

Central registry of every hardcoded rule, constraint, or action override applied to `HVAC-GRACE` outputs.

- **Configuration:** `RulesConfig` in `proposal_model/config.py` (serialized inside checkpoints and `train_config.json` / `*_config.json`).
- **Execution point:** `CompetitionActionAdapter._apply_tier1_interlocks` inside `CompetitionActionAdapter.assemble(...)` (`proposal_model/competition/action_adapter.py`), invoked identically during both training rollouts (`proposal_model/rl/trainer.py`) and evaluation/inference (`proposal_model/policy.py`).
- **Checkpoint compatibility:** Rules do not alter model weights or shapes — every switch can be toggled on/off on an existing checkpoint without retraining.

---

## Active Rules (Tier 1: Zero-Downside Physics Interlocks)

Master switch: `RulesConfig.enable_tier1_interlocks = True`

| Rule ID | Name | Config Switch(es) & Defaults | Trigger Condition | Action Override | Physics Rationale |
| --- | --- | --- | --- | --- | --- |
| **T1-1** | **VAV Anti-Fighting (No Reheat When Warm)** | `vav_no_reheat_when_warm = True`<br>`reheat_warm_margin_k = 0.5` | For any conditioned zone $v$: `zone_temp_kelvin[v] > zone_heat_sp_kelvin[v] + 0.5` (finite values). | Clamp zone $v$'s `reheat_valve_percentage_command` to `-1.0` (fully closed). | Prevents simultaneous AHU cooling and VAV reheat, eliminating wasted chiller electricity, boiler natural gas, and carbon emissions with zero comfort downside. |
| **T1-2** | **HWS Shutoff With Zero Reheat Demand** | `hws_off_when_no_reheat_demand = True`<br>`reheat_closed_threshold = -0.95` | Evaluated *after* T1-1: every conditioned zone has `reheat_cmd <= -0.95` **and** `zone_temp_kelvin[v] >= zone_heat_sp_kelvin[v]`. | Force `hws_discrete = 0` (hot-water boiler/pump OFF). | Running the HWS loop when zero VAV reheat valves are drawing hot water burns pump and boiler energy for zero thermal effect. |
| **T1-3** | **Eco-Mode AHU Idle Shutoff** | `ahu_off_in_eco_when_in_band = True` | `comfort_mode_now == 0` **and** `comfort_mode_soon == 0` **and** every zone served by AHU $k$ satisfies `heat_sp <= zone_temp <= cool_sp` (valid finite band `cool_sp > heat_sp`). | Force `ahu_discrete[k] = 0` (AHU $k$ OFF). | Running an AHU always incurs at least the `200 Pa` static-pressure fan floor (`MIN_STATIC_PRESSURE_PA`), while unoccupied zones inside their eco setback band earn zero extra comfort reward. Leaving `comfort_mode_soon == 1` unmasked preserves HVAC-GRACE's learned pre-conditioning timing. |

---

## Evaluation Order Within Each Timestep
1. **T1-1** closes unnecessary VAV reheat valves first.
2. **T1-2** checks post-T1-1 reheat commands to shut off HWS whenever no zone demands heat.
3. **T1-3** shuts off idle AHUs in Eco mode (when not pre-conditioning) whose served zones are all in band.
4. Standard `CompetitionActionAdapter.validate(...)` enforces `action_spec` shapes, dtypes (`float32` / `int32`), finiteness, and `[-1, 1]` / `{0, 1}` bounds.

---

## Candidate Rules — To Be Revised (Not Yet Active)

| Rule ID | Name | Status | Proposed Trigger Condition | Proposed Action Override | Expected Effects & Trade-Offs |
| --- | --- | --- | --- | --- | --- |
| **T2-1** | **Worst-Zone Emergency Wakeup** | **To Be Revised** | During `comfort_mode_now == 1`, any zone served by AHU $k$ drifts $> 3.5\text{–}4.0\,\text{K}$ outside its `[heat_sp, cool_sp]` band. | Force `ahu_discrete[k] = 1` (and force `hws_discrete = 1` if $> 3.5\text{–}4.0\,\text{K}$ *below* `heat_sp`). | **Pros:** Prevents any single runaway zone from crossing the `5 K` threshold where comfort regret turns quadratic and unbounded (protecting 30-day episode scores on OOD/extreme climates).<br>**Trade-offs:** Not strictly zero-downside—in rare edge cases (e.g., 5 minutes before Eco mode starts or a low-occupancy room), forcing a full AHU/boiler ON can cost more energy than the brief comfort penalty. |

---

## Rules Deliberately *Not* Hardcoded (Learned by HVAC-GRACE)
- Pre-heating / pre-cooling start time during `comfort_mode_soon == 1` (depends on hidden building thermal mass inferred by `GraphGRU`).
- Supply air temperature (SAT), static pressure, supply water temperature (SWT), and differential pressure reset curves.
- Economizer / recirculation blending between outside air and return air.
- VAV damper opening modulation.
