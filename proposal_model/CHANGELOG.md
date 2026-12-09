# `proposal_model` Change Log

Central record of architectural, graph-construction, and training modifications applied to `proposal_model/` over time.

---

## 2026-12-09 (Part 8) — Tuned `config.py` Defaults (GAT Aggregation & PPO Settings)

### Summary
Updated default hyperparameters in `proposal_model/config.py` for stronger multi-building learning and faster throughput:
- `ModelConfig.aggregation`: `"mean"` → `"gat"` (`gat_heads = 4`).
- `PPOConfig.clip_vloss`: `True` → `False` (removes `±0.2` value clipping bottleneck on raw simulator return magnitudes).
- `PPOConfig.max_episode_steps`: `288` → `2016` (1 full week so training covers weekday + weekend Eco/Comfort transitions while keeping `rollout_steps = 288`).
- `PPOConfig.update_epochs`: `4` → `3`, `PPOConfig.chunks_per_minibatch`: `4` → `8`, `PPOConfig.num_rollout_workers`: `2` → `4` (keeping `ent_coef = 0.01`).

---

## 2026-12-09 (Part 7) — Disjoint-Graph Minibatching & Parallel CPU Rollout Workers

### Summary
Added two mathematically equivalent training speedups (configurable in `PPOConfig`, both enabled by default):
- **Disjoint-graph minibatching (`use_disjoint_batching: bool = True`)**: merges equal-length trajectory chunks in a PPO minibatch (even across different buildings with different zone/AHU counts) into a single block-diagonal disjoint union graph per timestep so Stage 1 encoders, Stage 2 GraphGRU, Stage 3 policy heads, and `GraphCritic` run in batched tensor ops.
- **Parallel CPU rollout workers (`num_rollout_workers: int = 2`)**: persistent `multiprocessing` (`spawn`) worker pool that caches `_ScenarioRuntime` environments per worker and steps multiple scenarios concurrently across CPU cores (`<= 1` disables multiprocessing).

### New Configuration Switches (`PPOConfig` in `proposal_model/config.py`)
| Option | Default | Effect |
| --- | :---: | --- |
| `use_disjoint_batching` | `True` | Batches minibatch chunks into one disjoint union graph per timestep during PPO updates. |
| `num_rollout_workers` | `2` | Number of persistent CPU rollout worker processes (`<= 1` runs sequentially in-process). |

### Files Modified
- `proposal_model/config.py`: Added `use_disjoint_batching` and `num_rollout_workers` to `PPOConfig`.
- `proposal_model/graph/builder.py`: Exposed `static_edge_index` and `static_edge_attr` read-only properties.
- `proposal_model/models/critic.py`: Added `GraphCritic.forward_batched(...)` for exact per-graph batched critic evaluation in both `"additive"` and `"monolithic"` modes.
- `proposal_model/models/hvac_grace.py`: Added `HVACGraceModel.evaluate_sequences_batched(...)` with disjoint union edges, per-chunk `done` resets, and optional burn-in.
- `proposal_model/rl/ppo.py`: Wired disjoint-graph minibatching into `RecurrentPPOUpdater._update_minibatch`.
- `proposal_model/rl/trainer.py`: Added `_rollout_worker_loop` and `_ParallelRolloutPool` for parallel multi-scenario rollout collection with clean `finally:` shutdown.
- `proposal_model/tests/test_actions.py`: Added mathematical equivalence test verifying `evaluate_sequences_batched` matches sequential `evaluate_sequence` on `log_prob`, `value`, and all parameter gradients across mixed building topologies.

---

## 2026-12-09 (Part 8) — Optional `PID+` Behavior Cloning Warm-Start (`BCConfig`) & `--init-checkpoint`

### Summary
Added optional Behavior Cloning (BC) pre-training from the competition's strongest rule-based baseline (`PIDWaterResetPolicy` / `PID+`), controlled by `BCConfig` in `proposal_model/config.py` (`enable_bc_pretrain: bool = False` by default), plus `--init-checkpoint` support in `train.py` / `HVACGraceTrainer` and logged remaining guidance ideas in `proposal_model/TODO.md` as "To Be Revised".

### New Configuration Switches (`BCConfig` in `proposal_model/config.py`)
| Option | Default | Effect |
| --- | :---: | --- |
| `enable_bc_pretrain` | `False` | Master switch: when `True`, runs supervised BC on `PID+` rollouts before PPO starts. |
| `steps_per_scenario` | `288` | Expert `PID+` rollout steps collected per training scenario. |
| `epochs` / `learning_rate` | `10` / `1e-3` | Supervised epochs and Adam LR over recurrent `seq_len` chunks. |
| `continuous_loss_coef` / `discrete_loss_coef` / `value_loss_coef` | `1.0` / `1.0` / `0.25` | Loss weights for continuous `tanh(mu)` MSE (OFF-masked), discrete BCE, and critic discounted-return MSE. |
| `post_bc_log_std` | `-1.0` | Resets policy head exploration `log_std` bias/param after BC so early PPO updates stay smooth. |
| `save_bc_checkpoint` | `True` | Saves `<checkpoint_dir>/hvac_grace_bc.pt` (+ `_config.json` sidecar) before PPO starts. |

### Files Added / Modified
- `proposal_model/config.py`: Added `BCConfig` and attached `HVACGraceConfig.bc` (backwards-compatible with older checkpoints).
- `proposal_model/competition/action_adapter.py`: Added `CompetitionActionAdapter.disassemble(...)` (exact inverse of `assemble`) to map `PID+` outputs into `EntityActions`.
- `proposal_model/rl/bc.py`: Implemented `run_pid_plus_bc(...)` (collects `PIDWaterResetPolicy` trajectories, runs recurrent truncated-BPTT actor+critic supervised warm-start, resets `post_bc_log_std`, saves `hvac_grace_bc.pt`).
- `proposal_model/rl/trainer.py` & `proposal_model/train.py`: Added `init_checkpoint` / `--init-checkpoint` support and automatic optional BC warm-start in `HVACGraceTrainer.train()` when `config.bc.enable_bc_pretrain=True`.
- `proposal_model/TODO.md`: Added Section G documenting remaining guidance recommendations (Residual RL, next-step temp auxiliary loss, physics-derived features, config ablations, T2-1 reference) as "To Be Revised".
- `proposal_model/tests/test_actions.py`: Added unit test verifying `disassemble` round-trip and end-to-end `run_pid_plus_bc` execution & checkpoint saving.

---

## 2026-12-09 (Part 7) — Tier 1 Physics Interlocks (`RulesConfig`) & Central Rules Registry

### Summary
Added three zero-downside Tier 1 physics interlocks (T1-1 VAV anti-fighting, T1-2 HWS shutoff with zero reheat demand, T1-3 Eco-mode AHU idle shutoff respecting `comfort_mode_soon` pre-conditioning) configurable via `RulesConfig` in `proposal_model/config.py` and documented centrally in `proposal_model/RULES.md`.

### New Configuration Switches (`RulesConfig` in `proposal_model/config.py`)
| Option | Default | Effect |
| --- | :---: | --- |
| `enable_tier1_interlocks` | `True` | Master switch for all Tier 1 physics interlocks. |
| `vav_no_reheat_when_warm` / `reheat_warm_margin_k` | `True` / `0.5` | **T1-1:** Clamps VAV reheat valve to `-1.0` when `zone_temp > heat_sp + 0.5 K`. |
| `hws_off_when_no_reheat_demand` / `reheat_closed_threshold` | `True` / `-0.95` | **T1-2:** Forces `hws_discrete = 0` when all VAV reheat valves are `<= -0.95` and all zones are `>= heat_sp`. |
| `ahu_off_in_eco_when_in_band` | `True` | **T1-3:** Forces `ahu_discrete[k] = 0` when `comfort_mode_now == 0`, `comfort_mode_soon == 0`, and all served zones are inside `[heat_sp, cool_sp]`. |

### Files Added / Modified
- `proposal_model/RULES.md`: Central registry of all active hardcoded rules, trigger conditions, overrides, physics rationale, and non-hardcoded learned behaviors.
- `proposal_model/config.py`: Added `RulesConfig` and attached `HVACGraceConfig.rules` (backwards-compatible with older checkpoints).
- `proposal_model/graph/builder.py`: Cached `last_parsed_obs` inside `build()` and `build_node_features_numpy()` with zero extra parsing overhead.
- `proposal_model/competition/action_adapter.py`: Implemented `_apply_tier1_interlocks(...)` inside `CompetitionActionAdapter.assemble(..., parsed_obs=...)`.
- `proposal_model/policy.py` & `proposal_model/rl/trainer.py`: Wired `config.rules` and `last_parsed_obs` into `CompetitionActionAdapter` across inference, in-process rollouts, and multiprocessing rollout workers.
- `proposal_model/tests/test_actions.py`: Added unit tests verifying T1-1, T1-2, T1-3, pre-conditioning preservation (`comfort_mode_soon == 1`), and master toggle off.

---

## 2026-12-09 (Part 6) — Mean `log_ratio` Normalization & Optional Hidden-State Burn-In

### Summary
Updated Recurrent PPO (`config.py`, `distributions.py`, `buffer.py`, `hvac_grace.py`, `ppo.py`) to handle multi-building action-dimension scaling and optional recurrent state warmup:
- **Mean `log_ratio` normalization** (`log_ratio_norm: str = "mean"`): divides `new_logp - old_logp` by each timestep's active action dimensions so PPO clipping and KL early stopping are invariant to building size (`"sqrt"` and `"none"` also switchable).
- **Optional hidden-state burn-in** (`burn_in_steps: int = 0`): disabled by default (`0`); when `> 0`, prepends up to `burn_in_steps` preceding timesteps to each chunk and warms up `initial_hidden` under `torch.no_grad()` (respecting episode `done` resets) before computing PPO loss and BPTT gradients on the main chunk.

### New Configuration Switches (`PPOConfig` in `proposal_model/config.py`)
| Option | Default | Effect |
| --- | :---: | --- |
| `log_ratio_norm` | `"mean"` | `"mean"` = `log_ratio / active_dims`; `"sqrt"` = `log_ratio / sqrt(active_dims)`; `"none"` = raw joint sum. |
| `burn_in_steps` | `0` | Preceding timesteps warmed up under `torch.no_grad()` before each BPTT chunk (`0` = disabled). |

### Files Modified
- `proposal_model/config.py`: Added `burn_in_steps` and `log_ratio_norm` to `PPOConfig`.
- `proposal_model/rl/distributions.py`: Added `HybridActionSample.active_action_dims(mask_off_continuous=...)`.
- `proposal_model/rl/buffer.py`: Added `burn_in_node_features` / `burn_in_dones` on `SequenceChunk` and `burn_in_steps` slicing in `RolloutTrajectory.slice_chunks` and `MultiTopologyRolloutBuffer.build_chunks`.
- `proposal_model/models/hvac_grace.py`: Added optional `torch.no_grad()` burn-in unroll (with `done` resets) in `evaluate_sequence`.
- `proposal_model/rl/ppo.py`: Wired `burn_in_steps` and `log_ratio_norm` (`"mean"`, `"sqrt"`, `"none"`) into `RecurrentPPOUpdater`.
- `proposal_model/tests/test_actions.py`: Added unit test verifying `log_ratio_norm` modes and `burn_in_steps` chunking + PPO update execution.
- `proposal_model/rl/trainer.py`: Logged full `HVACGraceConfig` to stdout at training start, saved `train_config.json` and per-checkpoint `*_config.json` sidecars, and included `"config"` and `"scenarios"` in the returned summary (`train_history.json`).
- `proposal_model/README.md`: Updated training and evaluation commands to reflect `config.py`-first defaults and building holdout splits.

---

## 2026-12-09 (Part 5) — Policy Head Std Switch, OFF-Masking & Auto Eval Deterministic Mode

### Summary
Updated the policy heads, hybrid distribution, and `HVACGraceModel.act()` with:
- **State-dependent `log_std` (active default) + switch**: Added `state_dependent_std: bool = True` in `ModelConfig` so state-dependent `log_std_head(z)` is active by default while state-independent `nn.Parameter` `log_std` is cleanly switchable.
- **OFF-masking for AHU/HWS continuous actions**: Added `mask_off_continuous_actions: bool = True` in `ModelConfig`. When an AHU or HWS unit's discrete command is `0` (OFF), its continuous `log_prob` and entropy are masked to zero so meaningless OFF-state setpoints do not inject noisy gradients into PPO updates.
- **Automatic deterministic mode in test/eval mode**: Changed `HVACGraceModel.act()` default from `deterministic: bool = False` to `deterministic: bool | None = None`, which resolves to `not self.training` — automatically outputting deterministic actions in `model.eval()` mode and stochastic samples in `model.train()` mode (explicit overrides still supported, e.g., `deterministic=False` during PPO rollout collection).

### New Configuration Switches (`ModelConfig` in `proposal_model/config.py`)
| Option | Default | Effect |
| --- | :---: | --- |
| `state_dependent_std` | `True` | `True` = state-dependent linear `log_std_head(z)`; `False` = state-independent learnable `nn.Parameter` per action dim. |
| `mask_off_continuous_actions` | `True` | Masks AHU/HWS continuous `log_prob` and entropy by their discrete ON/OFF command (`0` -> zero gradient). |

### Files Modified
- `proposal_model/config.py`: Added `state_dependent_std` and `mask_off_continuous_actions` to `ModelConfig`.
- `proposal_model/models/policy_heads.py`: Added `state_dependent_std` toggle across `ConditionedZonePolicyHead`, `AHUPolicyHead`, and `HWSPolicyHead`.
- `proposal_model/rl/distributions.py`: Added row-masking support to `SquashedNormal` and OFF-masking (`log_prob` & active-dim `entropy`) to `HybridHVACDistribution`.
- `proposal_model/models/hvac_grace.py`: Wired `state_dependent_std` and `mask_off_continuous_actions`, passed `sample=action` to `dist.entropy(...)`, and switched `act()` default to `deterministic: bool | None = None` (`not self.training`).
- `proposal_model/tests/test_actions.py`: Added unit tests verifying OFF-masking exact zero gradients, `state_dependent_std` (`True`/`False`), and automatic deterministic/stochastic switching via `eval()`/`train()`.
- `proposal_model/train.py`: Changed all 15 config-backed CLI arguments to `default=None` (and added `"gat"` to `--aggregation` choices) so `config.py` is strictly the single source of truth unless a CLI flag is explicitly passed.

---

## 2026-12-09 (Part 4) — Additive Per-Node Graph Critic & Configurable Critic Depth

### Summary
Switched `GraphCritic` to default to **additive per-node value decomposition** (`critic_mode="additive"`) while keeping `"monolithic"` as a switchable option in `ModelConfig`, and added `critic_num_layers` for configurable critic MLP depth.

### New Configuration Switches (`ModelConfig` in `proposal_model/config.py`)
| Option | Default | Effect |
| --- | :---: | --- |
| `critic_mode` | `"additive"` | `"additive"` = per-node-type scalar MLP scored on every node before averaging per type and summing across types (`V = sum_nt mean_v V_nt(h_v^t)`); `"monolithic"` = pool per type via `critic_pooling`, concatenate, then global MLP. |
| `critic_num_layers` | `2` | Number of hidden layers in critic MLP(s). |

### Files Modified
- `proposal_model/config.py`: Added `critic_mode` and `critic_num_layers` to `ModelConfig`.
- `proposal_model/models/critic.py`: Implemented `"additive"` per-node value heads alongside `"monolithic"` pooling readout using `_build_mlp`.
- `proposal_model/models/hvac_grace.py`: Wired `critic_mode` and `critic_num_layers` into `GraphCritic`.
- `proposal_model/tests/test_graph_gru.py`: Added test verifying both `"additive"` and `"monolithic"` critic modes across variable building sizes with gradients.

---

## 2026-12-09 (Part 3) — Update-Gate Bias Init, DCRNN Recurrent MP & Stacked GraphGRU

### Summary
Added three Graph GRU improvements/options in `ModelConfig` (`proposal_model/config.py`) while keeping the original paper setup as default (`recurrent_mp_mode="local_linear"`, `num_gru_layers=1`):
- **Update-gate bias initialization** (`update_gate_bias_init=1.0`): initializes `W_z` bias (or `b_z` in DCRNN mode) to `+1.0` to preserve multi-hour thermal memory and stabilize truncated BPTT gradients at initialization.
- **Optional true DCRNN-style spatial message passing on `h^{t-1}`** (`recurrent_mp_mode="dcrnn"`): replaces local `W_r/W_z/W_h * h^{t-1}` with three dedicated recurrent `HeteroGNN`s (`gnn_h_reset`, `gnn_h_update`, `gnn_h_new`).
- **Optional stacked multi-layer Graph GRU** (`num_gru_layers >= 1`): wraps `GraphGRUCell`s in `StackedGraphGRU` using shape `[N_nt, D]` when `num_gru_layers == 1` and `[L, N_nt, D]` when `num_gru_layers > 1` inside the same `HiddenStateDict` interface.

### New Configuration Switches (`ModelConfig` in `proposal_model/config.py`)
| Option | Default | Effect |
| --- | :---: | --- |
| `update_gate_bias_init` | `1.0` | Constant initial bias for the GRU update gate (`W_z.bias` or `b_z`); set `None` for PyTorch default. |
| `recurrent_mp_mode` | `"local_linear"` | `"local_linear"` = exact Paper Eqs. (4)–(6) (`W h^{t-1}`); `"dcrnn"` = spatial `HeteroGNN`s on `h^{t-1}`. |
| `num_gru_layers` | `1` | Number of vertically stacked `GraphGRUCell` layers (`1` = original paper setup). |

### Files Modified
- `proposal_model/config.py`: Added `recurrent_mp_mode`, `update_gate_bias_init`, and `num_gru_layers` to `ModelConfig`.
- `proposal_model/models/graph_gru.py` & `proposal_model/models/__init__.py`: Added update-gate bias initialization, optional DCRNN recurrent `HeteroGNN`s in `GraphGRUCell`, and `StackedGraphGRU`.
- `proposal_model/models/hvac_grace.py`: Wired `StackedGraphGRU` and new `ModelConfig` options into `HVACGraceModel`.
- `proposal_model/tests/test_graph_gru.py`: Added `test_bias_init_dcrnn_and_stacked_gru_layers`.

---

## 2026-12-09 (Part 2) — GAT Aggregation, Pairwise Messages & Configurable MLP Depths

### Summary
Added three opt-in message-passing ablations in `ModelConfig` (`proposal_model/config.py`) while preserving the paper-faithful defaults (`aggregation="mean"`, `message_mode="source_only"`, 2-layer MLPs):
- **Multi-head GATv2 attention aggregation** (`aggregation="gat"`, pure PyTorch segment softmax, `gat_heads=4`).
- **Pairwise message function** (`message_mode="pairwise"`, feeding `[h_u, h_v, h_u - h_v]` into `msg_fns`).
- **Configurable message/update MLP depths** (`msg_num_layers=2`, `update_num_layers=2`), complementing existing width knobs (`hidden_dim`, `encoder_hidden_dim`, `encoder_num_layers`, `msg_hidden_dim`, `update_hidden_dim`, `critic_hidden_dim`).

### New Configuration Switches (`ModelConfig` in `proposal_model/config.py`)
| Option | Default | Effect |
| --- | :---: | --- |
| `aggregation` | `"mean"` | Now supports `"mean"`, `"sum"`, `"max"`, and `"gat"` (multi-head GATv2 attention over incoming edges). |
| `gat_heads` | `4` | Number of attention heads when `aggregation == "gat"` (must divide `hidden_dim`). |
| `message_mode` | `"source_only"` | `"source_only"` = paper $f_{\text{msg}}(h_u)$; `"pairwise"` = $f_{\text{msg}}([h_u, h_v, h_u - h_v])$. |
| `msg_num_layers` | `2` | Depth of per-relation `msg_fns` MLP (`>= 1`). |
| `update_num_layers` | `2` | Depth of per-node-type `update_fns` MLP (`>= 1`). |

### Files Modified
- `proposal_model/config.py`: Added `msg_num_layers`, `update_num_layers`, `message_mode`, `gat_heads`, and `"gat"` option in `ModelConfig`.
- `proposal_model/models/hetero_gnn.py`: Added `_build_mlp(...)`, pairwise message construction, and pure-PyTorch multi-head GATv2 segment-softmax aggregation inside `HeteroMessagePassingLayer._aggregate()`.
- `proposal_model/models/graph_gru.py` & `proposal_model/models/hvac_grace.py`: Wired the new `ModelConfig` fields into `GraphGRUCell` and `HeteroGNN`.
- `proposal_model/tests/test_graph_gru.py`: Extended aggregation tests with `"gat"` and added `test_pairwise_messages_gat_and_mlp_depths_gradients`.

---

## 2026-12-09 — Zone Partitioning & Equipment Edge Directionality Switches (Config-Only)

### Summary
- Removed the weighted-edge CLI flags from `proposal_model/train.py` so all graph topology and edge-attribute switches remain centralized in `GraphConfig` (`proposal_model/config.py`) for clean reading.
- Implemented opt-in zone partitioning (`conditioned_zone` vs. `unconditioned_zone`) for future mixed-zone experiments.
- Added bidirectional vs. unidirectional switches for `ahu ↔ zone` and `hws ↔ zone` edges (defaulting to bidirectional, faithful to the paper).
- Confirmed inter-floor heat sharing is absent in the 2D FDM simulator; skipped inter-floor edges with an inline note in `topology.py` for future 3D experiments.

### New Configuration Switches (`GraphConfig` in `proposal_model/config.py`)
| Option | Default | Effect |
| --- | :---: | --- |
| `partition_unconditioned_zones` | `False` | When `True` (with `include_unconditioned_type=True`), rooms absent from `zone_action_indices` are routed to `unconditioned_zone` nodes with `C↔U`, `U↔U`, `outdoor→U`, and `U` self-loop edges. |
| `bidirectional_ahu_zone_edges` | `True` | `True` = `ahu → zone` (`serves`) + `zone → ahu` (`served_by`); `False` = unidirectional top-down `ahu → zone` only. |
| `bidirectional_hws_zone_edges` | `True` | `True` = `hws → zone` (`heats`) + `zone → hws` (`heated_by`); `False` = unidirectional top-down `hws → zone` only. |

### Files Modified
- `proposal_model/config.py`: Added `partition_unconditioned_zones`, `bidirectional_ahu_zone_edges`, and `bidirectional_hws_zone_edges` to `GraphConfig`.
- `proposal_model/train.py`: Removed weighted-edge CLI flags so `GraphConfig` in `config.py` is the single source of truth for graph options.
- `proposal_model/graph/schema.py`: Added `bidirectional_ahu_zone` / `bidirectional_hws_zone` to `canonical_edge_types()`, `include_unconditioned` to `expected_edge_attr_dims()`, and `unconditioned_*` fields on `StaticBuildingTopology`.
- `proposal_model/graph/topology.py`: Implemented `conditioned_zone` / `unconditioned_zone` partitioning and edge routing (`C↔U`, `U↔U`, `outdoor→U`, `U` self-loop), guarded upward equipment edges by `bidirectional_*` switches, and documented inter-floor omission.
- `proposal_model/graph/features.py`: Added feature matrix construction for non-empty `unconditioned_zone` nodes.
- `proposal_model/models/hvac_grace.py`: Wired `bidirectional_*` and `include_unconditioned` flags into `canonical_edge_types()` and `expected_edge_attr_dims()`.
- `proposal_model/tests/test_graph.py`: Added `test_zone_partitioning_and_unidirectional_equipment_switches`.

---

## 2026-12-08 — Configurable Weighted / Attributed Thermal & Exterior Edges

### Summary
Added opt-in geometric edge attributes derived deterministically from `zone_map` and `floor_plan` (without fabricating hidden wall/envelope material properties), while keeping unweighted edges as the default (`use_weighted_thermal_edges=False`). Also set `include_unconditioned_type=False` by default for the NeurIPS 2026 simulator.

### Configuration Switches (`GraphConfig` in `proposal_model/config.py`)
| Option | Default | Effect |
| --- | :---: | --- |
| `use_weighted_thermal_edges` | `False` | Master switch: `False` = unweighted edges (paper baseline); `True` = attach enabled geometric attributes below to message passing. |
| `include_shared_wall_length` | `True` | On `thermal_adj`: normalized shared interior wall CV count (divided by building mean shared-wall length). |
| `include_doorway_opening` | `True` | On `thermal_adj`: binary `1.0 / 0.0` flag indicating whether an open doorway (`floor_plan == 0 & zone_map == 1`) connects the two rooms. |
| `include_exterior_wall_length` | `True` | On `env_influence`: normalized exposed exterior wall CV count per perimeter zone (divided by building mean exterior-wall length). |
| `include_unconditioned_type` | `False` | Omits unused `unconditioned_zone` parameters on the competition simulator (where 100% of rooms have VAVs); set `True` for external EnergyPlus benchmarks with passive zones. |

### Files Modified
- `proposal_model/config.py`, `proposal_model/graph/schema.py`, `proposal_model/graph/__init__.py`, `proposal_model/graph/topology.py`, `proposal_model/graph/builder.py`, `proposal_model/models/hetero_gnn.py`, `proposal_model/models/graph_gru.py`, `proposal_model/models/hvac_grace.py`, `proposal_model/tests/test_graph.py`.

---

## 2026-12-07 — Initial HVAC-GRACE Implementation for NeurIPS 2026 Smart Buildings

### Summary
Implemented the full end-to-end HVAC-GRACE Graph Recurrent Actor-Critic architecture, competition observation/action adapters, multi-building Recurrent PPO trainer, offline checkpointing, official `SimulationTracker` evaluation wrapper, and unit/simulator integration test suite under `proposal_model/`.
