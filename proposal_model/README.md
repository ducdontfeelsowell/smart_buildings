# HVAC-GRACE for the NeurIPS 2026 Smart Buildings Competition

Modular, pure-PyTorch implementation of **HVAC-GRACE: Transferable Building Control via Graph Recurrent Neural Networks** adapted for the NeurIPS 2026 Smart Buildings Competition (`HybridActionEnvironment`).

## Directory Structure

```text
proposal_model/
├── __init__.py
├── config.py                     # GraphConfig, ModelConfig, PPOConfig, HVACGraceConfig
├── policy.py                     # Official competition interface: HVACGracePolicy(meta, spec)
├── graph/
│   ├── schema.py                 # Node/edge type schema, StaticBuildingTopology, HeteroGraphData
│   ├── topology.py               # Deterministic metadata + zone_map/floor_plan topology extraction
│   ├── features.py               # Scale-invariant per-node-type feature extraction
│   └── builder.py                # BuildingGraphBuilder (static topology cached at init)
├── competition/
│   ├── observation_adapter.py    # Cached field-name index tables & simulator norm awareness
│   └── action_adapter.py         # Metadata-index action scattering & action_spec validation
├── models/
│   ├── encoders.py               # Stage 1: Type-specific InputMLPs
│   ├── hetero_gnn.py             # Modular K-layer Heterogeneous Message-Passing GNN (pure PyTorch)
│   ├── graph_gru.py              # Stage 2: HVAC-GRACE GraphGRUCell (Paper Eqs. 1-7)
│   ├── policy_heads.py           # Stage 3: Paper ConditionedZone head + Competition AHU/HWS heads
│   ├── critic.py                 # Permutation-invariant Graph Readout Critic V_phi
│   └── hvac_grace.py             # Unified HVACGraceModel Actor-Critic
├── rl/
│   ├── distributions.py          # HybridHVACDistribution (SquashedNormal + Bernoulli)
│   ├── buffer.py                 # MultiTopologyRolloutBuffer (variable building sizes)
│   ├── ppo.py                    # RecurrentPPOUpdater (truncated BPTT)
│   └── trainer.py                # Multi-building trainer + offline checkpoint save/load
├── checkpoints/                  # Saved .pt checkpoints
├── tests/
│   ├── test_graph.py
│   ├── test_graph_gru.py
│   ├── test_actions.py
│   └── test_policy_interface.py
├── train.py                      # CLI training entrypoint
├── evaluate.py                   # CLI evaluation entrypoint (uses official SimulationTracker)
├── TODO.md                       # Consolidated TODO(HUMAN-REVIEW) research decisions
└── README.md
```

## End-to-End Computational Pipeline

1. **Initialization (`__init__(building_meta_data, action_spec)`):**
   - Extracts static building topology **once** from `ahu_zone_assignments`, `zone_action_indices`, and `zone_map`/`floor_plan` (same-floor shared interior wall adjacency + exterior perimeter contact).
   - Builds vectorized observation index tables from `observation_field_names` and `observation_normalization_metadata`.
   - Builds vectorized continuous/discrete action scatter maps from `temp_indices`, `pressure_indices`, `recirculation_indices`, `water_indices`, and `zone_action_indices`.
   - Initializes zero Graph RNN hidden states `{h_v^0}` matching this building's exact node counts.
2. **Per-Timestep Inference (`get_action(obs)`):**
   - `CompetitionObservationAdapter.parse(obs)` slices flat `obs` via cached integer arrays.
   - `NodeFeatureExtractor` produces O(1)-scaled node features per node type (`conditioned_zone`, `outdoor`, `ahu`, `hws`).
   - **Stage 1 (`TypeSpecificInputEncoders`):** Encodes each node type into `hidden_dim = 64`.
   - **Stage 2 (`GraphGRUCell`):** Runs three separate `K = 2` layer `HeteroGNN`s for reset, update, and new gates and updates `{h_v^t}` via Paper Eqs. (1)–(7).
   - **Stage 3 (`PolicyHeads` + `HybridHVACDistribution`):**
     - Paper core: `ConditionedZonePolicyHead` outputs per-zone `SquashedNormal` parameters for VAV damper and reheat valve.
     - Competition adaptation: `AHUPolicyHead` and `HWSPolicyHead` output `Bernoulli` run commands and `SquashedNormal` setpoints.
   - `CompetitionActionAdapter.assemble(...)` scatters entity outputs into the exact interleaved `float32` continuous vector `[-1, 1]` and `int32` discrete vector `{0, 1}`, and validates shapes, dtypes, finiteness, and bounds against `action_spec`.

## Training

All graph, model, and PPO hyperparameters default to [`proposal_model/config.py`](config.py). Any CLI flag passed to `proposal_model.train` overrides only that specific option; omitted flags inherit from `config.py`.

Available local scenarios (`smart_buildings/training_scenarios/`, 6 buildings × 5 climates = 30 scenarios):
`building_train_1`, `building_train_2`, `building_train_4`, `building_train_5`, `building_train_7`, `building_train_8`.

```bash
# Train using all defaults from config.py across all 30 scenarios
python -m proposal_model.train

# Train/validation building holdout split (e.g., train on 4 buildings, hold out 2 unseen buildings)
python -m proposal_model.train \
    --buildings building_train_1 building_train_2 building_train_4 building_train_5 \
    --scenarios-per-update 2

# Quick smoke run overriding only a few flags from CLI
python -m proposal_model.train \
    --buildings building_train_1 building_train_8 \
    --weathers fairbanks_1 atlanta_1 \
    --total-timesteps 128 --rollout-steps 64 --seq-len 16 --scenarios-per-update 2
```

Checkpoints are written to `proposal_model/checkpoints/` (`hvac_grace_best.pt` and `hvac_grace_latest.pt`) alongside human-readable config logs (`train_config.json`, `*_config.json` sidecars, and `train_history.json` containing the full serialized `HVACGraceConfig` and scenario list).

## Generating Additional Random Buildings & Scenarios

You can generate unlimited additional buildings (using the same floor-plan and stratified-material generator as the hidden evaluation set) and pair them with any of the 48 recorded weather strips:

```bash
# 1. Generate 10 new random building YAMLs (seeds 500-509, skip PDF previews)
python -m smart_buildings.run_floor_generator \
    --start-seed 500 --count 10 \
    --output-dir smart_buildings/custom_buildings --no-pdf

# 2. Pair generated buildings with weather strips into a separate scenario directory
python -m smart_buildings.run_scenario_generator \
    --buildings smart_buildings/custom_buildings/building_0500.yaml smart_buildings/custom_buildings/building_0501.yaml \
    --weathers fairbanks_1 phoenix_5 singapore_6 \
    --output-dir smart_buildings/custom_scenarios

# 3. Train or evaluate on the custom scenarios
python -m proposal_model.train --scenarios-dir smart_buildings/custom_scenarios
python -m proposal_model.evaluate --scenarios-dir smart_buildings/custom_scenarios --steps 288
```

## Evaluation

```bash
# Zero-shot validation on held-out unseen buildings (deterministic eval mode by default)
python -m proposal_model.evaluate \
    --checkpoint proposal_model/checkpoints/hvac_grace_best.pt \
    --buildings building_train_7 building_train_8 \
    --steps 288

# Full 30-day (8,640-step) evaluation across all 30 scenarios
python -m proposal_model.evaluate \
    --checkpoint proposal_model/checkpoints/hvac_grace_best.pt \
    --steps 8640

# Or via the official competition evaluator (uses HVAC_GRACE_CHECKPOINT env var or default checkpoint)
python -m smart_buildings.evaluate --policies hvac_grace \
    --buildings building_train_7 building_train_8 --steps 288
```

## Running Tests

```bash
python -m unittest discover -s proposal_model/tests -v
```

## Kaggle Submission Compatibility

- **Offline execution:** Pure PyTorch + NumPy + OpenCV (already required by the competition simulator); no `torch_geometric`, no internet downloads, and offline local checkpoint loading.
- **Runtime efficiency:** Static topology and field index tables are cached once in `__init__`; per-step inference runs inside `torch.inference_mode()`.
- **Variable building sizes:** Every layer shares parameters by node type and edge type; zero building-specific parameters or fixed zone/AHU counts.

See [`TODO.md`](TODO.md) for all unresolved research decisions requiring human review before large-scale training.
