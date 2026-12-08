# `proposal_model` Change Log

Central record of architectural, graph-construction, and training modifications applied to `proposal_model/` over time.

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
