# HVAC-GRACE Human-Review Research Decisions (`TODO(HUMAN-REVIEW)`)

This file consolidates every unresolved research, physical-modeling, or architectural decision that is **not established** by either the HVAC-GRACE paper (`proposal_model/19_HVAC_GRACE_Transferable_Bui.pdf`) or the NeurIPS 2026 Smart Buildings simulator.

Each item below corresponds to an explicit `# TODO(HUMAN-REVIEW):` annotation in the codebase, documents the current modular default used to keep the pipeline executable, and specifies exactly what needs to be decided and which module/config field to modify.

---

## A. Graph Topology Construction & Thermal Adjacency

- **Location:** `proposal_model/graph/topology.py` (`extract_static_topology`, `_extract_zone_geometry_from_zone_map`), `proposal_model/config.py` (`GraphConfig`)
- **What IS established:**
  - `building_meta_data["ahu_zone_assignments"]` explicitly defines `ahu_i -> [room_1, ...]` serving edges.
  - `building_meta_data["zone_map"]` and `floor_plan` expose the exact 2D control-volume grid used by the simulator (`0=interior`, `1=wall`, `2=exterior`). Running 4-connected components on padded `zone_map` deterministically recovers `room_1..room_V` 1-to-1 with simulator room IDs, allowing deterministic extraction of **same-floor shared interior wall adjacency** and **exterior envelope contact** (perimeter vs interior core rooms).
- **What remains UNRESOLVED:**
  1. **Edge attributes / thermal conductance weights:** `building_meta_data` does **not** expose per-building envelope/partition material properties (`exterior_cv_conductivity`, `interior_wall_cv_conductivity`, thermal mass) or doorway heat-transfer coefficients. Should `thermal_adj` edges carry geometric edge attributes (e.g., shared wall pixel count, doorway opening count from `floor_plan == 0 & zone_map == 1`)?
  2. **Multi-floor vertical adjacency (`num_floors > 1`):** Multi-floor buildings are laid out on a single 2D array separated by exterior space in the simulator, so the 2D FDM thermal solver does not model vertical floor-to-floor conduction. Confirm whether omitting inter-floor edges (current default) is desired.
  3. **Outdoor edge targets & gradient isolation:** Paper Section 2.2 connects `outdoor -> perimeter zones` unidirectionally, and Appendix B notes that unidirectional edges leave the `outdoor` node hidden state with zero policy gradients. Decide between:
     - `outdoor_only_perimeter_zones=True` vs `False` (all zones), and
     - `inject_outdoor_into_zones=False` (paper default) vs `True` (paper Section 7 future work: directly concatenating weather/time into each zone's input features).

---

## B. Conditioned vs. Unconditioned Zones

- **Location:** `proposal_model/graph/topology.py` (`extract_static_topology`), `proposal_model/graph/schema.py`
- **What IS established:**
  - In the NeurIPS 2026 competition simulator (`FloorPlanBasedHvac`), **100% of physical rooms** have an active VAV box (`VAV_1..VAV_V`) with a temperature sensor, comfort setpoints, damper, and reheat valve. There are **0 unconditioned zones** exposed by the simulator.
  - Note: Paper Appendix B hypothesizes that graph RL requires >= 50–60% conditioned zone connectivity to maintain gradient flow; 100% conditioned zones satisfies this threshold.
- **What remains UNRESOLVED:**
  - Confirm that keeping `unconditioned_zone` supported in the core model schema (for paper generality / external EnergyPlus benchmarks) while mapping all competition rooms to `conditioned_zone` (with 0 unconditioned nodes) is the desired behavior. If any future held-out scenario contains unconditioned rooms (rooms absent from `zone_action_indices`), update the zone partitioning rule in `extract_static_topology`.

---

## C. AHU and Hot-Water-System (HWS) Competition Integration

- **Location:** `proposal_model/graph/topology.py`, `proposal_model/models/policy_heads.py` (`AHUPolicyHead`, `HWSPolicyHead`), `proposal_model/models/hvac_grace.py`
- **What IS established:**
  - The paper's original architecture has 3 node types (`conditioned_zone`, `unconditioned_zone`, `outdoor`) and generates continuous Gaussian setpoints for conditioned zones only.
  - The competition requires hybrid control over `K` AHUs (`K` discrete on/off + `3K` continuous setpoints), 1 building-wide HWS (`1` discrete on/off + `2` continuous setpoints), and `V` VAVs (`2V` continuous setpoints).
- **What remains UNRESOLVED:**
  1. **Explicit equipment nodes vs. zone readout:** Current default adds `ahu` (K nodes) and `hws` (1 node) as graph node types connected bidirectionally to served/heated zones (`ahu <-> conditioned_zone`, `hws <-> conditioned_zone`, `outdoor -> ahu`, and optional `ahu <-> hws`). Decide whether to keep equipment nodes or ablate `include_ahu_nodes=False` / `include_hws_node=False` (topology-aware pooling fallback already implemented in `HVACGraceModel`).
  2. **Hybrid discrete-continuous coupling:** Currently `AHUPolicyHead` and `HWSPolicyHead` sample discrete run commands and continuous setpoints conditionally independently given `h_ahu^t` and `h_hws^t`. Decide whether to:
     - Condition continuous setpoint distributions on the sampled discrete run command (autoregressive hybrid policy), and/or
     - Mask continuous policy-gradient terms for an AHU/HWS when its discrete run command is `0` (since off equipment ignores continuous setpoints in the simulator).
  3. **Plant-level AHU <-> HWS edge (`connect_ahu_to_hws`):** Confirm whether direct plant-to-plant message passing between AHUs and HWS helps coordinate air-side saturation with hot-water temperature reset (cf. `PIDWaterResetPolicy`).

---

## D. Message Passing & Graph GRU Internal Design

- **Location:** `proposal_model/models/encoders.py`, `proposal_model/models/hetero_gnn.py`, `proposal_model/models/graph_gru.py`, `proposal_model/config.py` (`ModelConfig`)
- **What IS established:**
  - Paper Equations (1)–(7) specify three separate `HeteroGNN` modules (reset, update, new) with `K = 2` layers and `hidden_dim = 64`, relation-specific message functions `f_msg^(type(u), type(v))`, aggregation `AGG`, destination-type-specific `f_update^(type(v))`, and type-specific recurrent transforms `W_r, W_z, W_h`.
- **What remains UNRESOLVED:**
  1. **Message function `f_msg`:** Current default is a 2-layer MLP taking source state `h_u` only (matching `f_msg(h_u)` in Section 2.3). Decide whether `f_msg` should also take destination state `h_v` (e.g., `f_msg([h_u, h_v, h_u - h_v])`, physically encoding temperature/state differences) or edge attributes.
  2. **Aggregation operator `AGG`:** Current default is `"mean"` across all incoming edges (configurable: `"mean"`, `"sum"`, `"max"`). Appendix B briefly mentions attention weights; decide whether to replace uniform aggregation with per-relation GAT / multi-head attention or per-relation separate aggregation before combining.
  3. **Update function `f_update` and normalization:** Current default uses a 2-layer MLP on `[h_v, m_bar_v]` with residual connection (`use_residual_mp=True`) and `LayerNorm` (`use_layer_norm=True`). Confirm or ablate residual/LayerNorm choices.
  4. **Gate GNN input (`gate_gnn_input_mode`):** Paper Eqs. (1)–(3) pass `x^t` (`"x_only"`, current default) into `HeteroGNN_{reset,update,new}`, while `h^{t-1}` enters locally via `W^(type(v)) h_v^{t-1}`. Decide whether to test `"x_plus_h"` (or `[x^t, h^{t-1}]`) so spatial messages directly carry neighboring nodes' recurrent states.

---

## E. Critic / Value Function (`V_phi`) & Graph Readout

- **Location:** `proposal_model/models/critic.py` (`GraphCritic`), `proposal_model/models/hvac_grace.py`
- **What IS established:**
  - Algorithm 1 identifies a PPO critic `V_phi`, and Appendix A notes evaluating a graph value function alongside a flat MLP baseline, without specifying the pooling/readout architecture.
- **What remains UNRESOLVED:**
  1. **Shared vs. separate Graph RNN trunk:** Current default shares `InputMLP + GraphGRUCell` between actor and critic. Decide whether the critic should have its own separate encoder/GraphGRU trunk to prevent value-loss gradients from interfering with policy message passing.
  2. **Graph pooling operator (`critic_pooling`):** Current default is `"mean_max"` per node type (chosen because the competition's comfort penalty is unbounded and quadratic in the worst-off zone, so max-pooling complements mean-pooling). Compare against `"mean"`, `"sum"`, and `"attention"` (all implemented in `GraphCritic`), or a per-zone additive value decomposition $V(s) = \sum_v V_v(h_v^t) + V_{\text{plant}}$.

---

## F. Temporal PPO Training Strategy & Multi-Building Scaling

- **Location:** `proposal_model/rl/buffer.py`, `proposal_model/rl/ppo.py` (`RecurrentPPOUpdater`), `proposal_model/rl/trainer.py`, `proposal_model/config.py` (`PPOConfig`)
- **What IS established:**
  - Paper Section 3 reports PPO with `lr = 3e-4`, `hidden_dim = 64`, `K = 2`, and `50,000` training timesteps.
- **What remains UNRESOLVED:**
  1. **Truncated BPTT sequence length & hidden-state staleness:** Current default slices rollouts into contiguous chunks of `seq_len = 32` steps using stored rollout chunk-entry hidden states across `update_epochs = 4`. Decide whether to tune `seq_len`, add R2D2-style burn-in steps, or recompute hidden states from episode start between epochs.
  2. **Episode length during training vs. evaluation:** Full competition episodes are 30 days (`8,640` steps). Current default `max_episode_steps = 288` (1 day) for faster initial iteration, which does not span multi-day weather fronts or weekend transitions. Decide training horizon curriculum (e.g., 288 -> 2016 -> 8640 steps).
  3. **Action-dimension scaling in PPO ratio across heterogeneous buildings:** Because total joint `log_prob` sums over `3K + 2 + 2V + (K + 1)` actions, a large building (`building_train_2`: 85 zones, 209 action dims) produces larger `|new_logp - old_logp|` and KL divergence than a smaller building (`building_train_8`: 30 zones, 75 action dims). Decide whether to keep exact joint log-prob (current default, mathematically standard PPO) or investigate per-action/per-node factored PPO updates / adaptive KL scaling.
  4. **Reward normalization / return scaling:** Currently uses raw authoritative simulator rewards (`reward_scale = 1.0`, no reward shaping). Decide whether running return normalization (PopArt / VecNormalize-style value targets) should be added for critic stability across extreme cold/hot climates (e.g., Fairbanks vs. Singapore).

---

## G. Future Guidance & Physics-Prior Enhancements — To Be Revised

Additional high-leverage guidance techniques discussed for improving credit assignment, hidden-material identification, and zero-shot OOD robustness (not yet active; to be evaluated after baseline / BC+PPO benchmarks):

1. **Residual RL Over `PID+` (`a = clip(a_base + delta_RL)`) — To Be Revised**
   - **Idea:** Instead of predicting raw actuator commands from scratch, let `HVACGraceModel` output a bounded residual offset $\Delta a$ added on top of `PIDWaterResetPolicy` (`smart_buildings/baselines/pid_plus.py`).
   - **Expected benefit:** Guarantees strong baseline comfort/economizer stability on unseen extreme buildings from step 0 while allowing the Graph RNN to pre-condition, coordinate across zones, and beat PID+.
   - **Trade-off:** Ties inference to running `PIDWaterResetPolicy` alongside `HVACGraceModel` at every timestep; compare against pure BC warm-start (`BCConfig.enable_bc_pretrain=True`), which has zero inference dependency on PID+.

2. **Self-Supervised Next-Step Temperature Prediction Auxiliary Loss on `GraphGRU` — To Be Revised**
   - **Location:** `proposal_model/models/hvac_grace.py` + `proposal_model/rl/ppo.py`
   - **Idea:** Add a lightweight linear prediction head $\hat{T}_v^{t+1} = f_{\text{pred}}(h_v^t, a_t)$ trained with MSE loss (`+ aux_coef * L_temp_pred`) alongside PPO.
   - **Expected benefit:** Provides a dense, low-variance, per-zone, per-step supervised gradient directly into `GraphGRU`, accelerating identification of hidden building thermal mass (`envelope_capacity`), facade insulation (`facade_u`), and inter-zone wall coupling.

3. **Additional Physics-Derived Node Features — To Be Revised**
   - **Location:** `proposal_model/graph/features.py` (`NodeFeatureExtractor`)
   - **Proposed features:**
     - On `conditioned_zone`: temperature rate-of-change $\Delta T_v^t = T_v^t - T_v^{t-1}$ (instant thermal drift cue) and explicit signed deadband error.
     - On `ahu`: economizer thermal advantage ($T_{\text{return\_mean}} - T_{\text{outside}}$) and worst-zone signed deadband error among served zones.

4. **Already-Coded Config Ablations to Benchmark — To Be Revised**
   - **Location:** `proposal_model/config.py`
   - `ModelConfig.aggregation = "gat"` or `"max"` (prevents AHU nodes from averaging away a single outlier zone driving quadratic comfort regret).
   - `GraphConfig.inject_outdoor_into_zones = True` (gives every zone direct visibility into `comfort_mode_now`, `comfort_mode_soon`, and `outside_air_temp` without multi-hop lag or outdoor-node gradient isolation).
   - `PPOConfig.burn_in_steps = 8..16` (reduces hidden-state staleness across PPO epochs if later epochs show KL instability).

5. **Tier 2 Safety Guardrail (Worst-Zone Emergency Wakeup) — To Be Revised**
   - See `proposal_model/RULES.md` (**Rule T2-1**): forcing AHU/HWS ON if any occupied zone drifts $> 3.5\text{–}4.0\,\text{K}$ outside its deadband before crossing the `5 K` quadratic regret boundary.
