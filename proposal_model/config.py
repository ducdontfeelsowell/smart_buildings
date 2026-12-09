"""Configuration dataclasses for HVAC-GRACE and its NeurIPS 2026 competition adaptation.

Defaults follow the experimental setup reported in:
    "HVAC-GRACE: Transferable Building Control via Graph Recurrent Neural Networks"
    - Hidden dimension: 64
    - Message-passing depth K: 2
    - PPO learning rate: 3e-4
    - Training timesteps: 50,000

All architectural and training hyperparameters are exposed here so human researchers
can ablate or revise underspecified paper decisions without editing model internals.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class GraphConfig:
    """Configuration for heterogeneous building graph construction."""

    # Competition adaptation: include explicit equipment node types (AHU and HWS)
    # in addition to the paper's three node types (conditioned_zone,
    # unconditioned_zone, outdoor).
    include_ahu_nodes: bool = True
    include_hws_node: bool = True
    include_unconditioned_type: bool = False  # current simulator serves no unconditioned zone, leave option for future study
    # When True (with `include_unconditioned_type=True`), rooms absent from
    # `zone_action_indices` are partitioned into `unconditioned_zone` nodes
    # instead of `conditioned_zone`.
    partition_unconditioned_zones: bool = False

    # Edge directionality for equipment <-> zone relations:
    # True (default) = bidirectional (faithful to paper's bidirectional message flow);
    # False = unidirectional top-down only (ahu -> zone, hws -> zone).
    bidirectional_ahu_zone_edges: bool = True
    bidirectional_hws_zone_edges: bool = True

    # Thermal adjacency extraction from floor_plan / zone_map.
    # When zone_map is present, rooms sharing an interior wall or doorway are
    # connected bidirectionally via ("conditioned_zone", "thermal_adj", "conditioned_zone").
    use_floorplan_thermal_adjacency: bool = True
    # Maximum wall thickness in control volumes (CVs) across which two rooms are
    # treated as sharing an interior partition (shipped buildings use 1-2 CVs).
    max_shared_wall_cvs: int = 2
    # If floor_plan/zone_map is absent, do NOT fabricate thermal adjacency unless
    # explicitly opted in.
    fallback_co_ahu_edges_if_no_floorplan: bool = False

    # Configurable geometric edge attributes (derived deterministically from
    # zone_map and floor_plan; NO fabricated material properties).
    # Set `use_weighted_thermal_edges=True` to switch from unweighted edges
    # (paper default) to attributed edges, and toggle each of the 3 geometric
    # attributes independently:
    use_weighted_thermal_edges: bool = False
    include_shared_wall_length: bool = False    # on thermal_adj (zone <-> zone)
    include_doorway_opening: bool = True       # on thermal_adj (zone <-> zone)
    include_exterior_wall_length: bool = True  # on env_influence (outdoor -> zone)

    # Environmental influence edges:
    # Paper Section 2.2: unidirectional Outdoor -> zones with exterior surfaces.
    # If False, connect Outdoor -> all zones (useful ablation for core rooms).
    outdoor_only_perimeter_zones: bool = True
    connect_outdoor_to_ahu: bool = True

    # Competition adaptation: optional bidirectional plant coordination edge
    # between AHU and HWS (air-side saturation <-> water-side reset).
    connect_ahu_to_hws: bool = True

    # Self-loop edges per active node type (Paper Section 2.2).
    include_self_loops: bool = True

    # TODO(HUMAN-REVIEW):
    # Paper Appendix B ("Outdoor node gradient isolation" & "Future research directions")
    # notes that strictly unidirectional Outdoor -> Zone edges prevent the outdoor node
    # hidden state from receiving policy gradients. Setting `inject_outdoor_into_zones`
    # to True allows ablating direct weather/time concatenation into zone features
    # instead of (or alongside) dedicated outdoor message passing.
    inject_outdoor_into_zones: bool = False


@dataclass
class ModelConfig:
    """Configuration for the HVAC-GRACE Graph RNN policy and critic."""

    # Paper experimental defaults (Section 3):
    hidden_dim: int = 64
    num_mp_layers: int = 2  # K = 2 message-passing layers inside each GRU gate

    # Type-specific encoder / message / update MLP settings.
    # TODO(HUMAN-REVIEW):
    # The paper does not specify internal MLP depths, activations, normalization,
    # or aggregation operators for InputMLP, f_msg, and f_update.
    # Defaults below are modular and independently configurable.
    encoder_hidden_dim: int = 64
    encoder_num_layers: int = 2
    msg_hidden_dim: int = 64
    msg_num_layers: int = 2
    update_hidden_dim: int = 64
    update_num_layers: int = 2
    message_mode: str = "source_only"  # Options: "source_only" (paper f_msg(h_u)), "pairwise" ([h_u, h_v, h_u - h_v])
    aggregation: str = "gat"  # Options: "mean", "sum", "max", "gat"
    gat_heads: int = 4  # Used when aggregation == "gat" (must divide hidden_dim)
    use_layer_norm: bool = True
    use_residual_mp: bool = True
    activation: str = "silu"  # Options: "relu", "gelu", "silu", "tanh"

    # Paper Eq. (1)-(3) passes x^t (current encoded features) into HeteroGNN_{reset,update,new}.
    # An alternative research variant passes concatenated [x^t, h^{t-1}] or x^t + h^{t-1}
    # into the gate GNNs so messages directly carry neighbor recurrent state.
    gate_gnn_input_mode: str = "x_only"  # Options: "x_only" (paper Eq. 1-3), "x_plus_h"

    # Recurrent hidden-state transformation in Eqs. (4)-(6):
    # - "local_linear" (default, exact paper): W^(type(v)) h_v^{t-1}
    # - "dcrnn": separate HeteroGNNs spatially propagate h^{t-1} for each gate
    recurrent_mp_mode: str = "local_linear"  # Options: "local_linear", "dcrnn"

    # Positive update-gate bias init (b_z > 0) biases z_v^t toward state retention
    # at initialization for multi-hour thermal inertia and BPTT gradient stability.
    # Set to None to keep PyTorch default linear bias initialization.
    update_gate_bias_init: float | None = 1.0

    # Temporal stacking depth of GraphGRUCells (default 1 = original paper setup).
    num_gru_layers: int = 1

    # Action distribution / policy head bounds
    log_std_min: float = -5.0
    log_std_max: float = 2.0
    init_log_std: float = -0.5
    # True = state-dependent log_std_head(z); False = state-independent nn.Parameter per action dim.
    state_dependent_std: bool = True
    # When True, mask AHU/HWS continuous log_prob and entropy when their discrete command == 0 (OFF).
    mask_off_continuous_actions: bool = True

    # Critic readout strategy (Paper does not specify V_phi architecture):
    # - "additive" (default): per-node-type scalar MLP scored on every node BEFORE
    #   averaging per type and summing across types (preserves outlier zones across
    #   variable building sizes).
    # - "monolithic": pool each node type via `critic_pooling`, concatenate, then MLP.
    critic_mode: str = "additive"  # Options: "additive", "monolithic"
    critic_pooling: str = "mean_max"  # Used when critic_mode == "monolithic": "mean", "sum", "mean_max", "attention"
    critic_hidden_dim: int = 64
    critic_num_layers: int = 2

    # Feature dimensions per node type (must match ObservationAdapter / FeatureExtractor).
    node_input_dims: dict[str, int] = field(
        default_factory=lambda: {
            "conditioned_zone": 10,
            "unconditioned_zone": 10,
            "outdoor": 12,
            "ahu": 16,
            "hws": 7,
        }
    )


@dataclass
class PPOConfig:
    """Configuration for Recurrent PPO training."""

    # Paper experimental defaults (Section 3):
    learning_rate: float = 3e-4
    total_timesteps: int = 50_000

    # Standard PPO hyperparameters (not fully specified in paper; configurable).
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    clip_vloss: bool = False
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = 0.05

    # Rollout & recurrent sequence chunking (truncated BPTT).
    # TODO(HUMAN-REVIEW):
    # The paper does not specify rollout horizon, episode truncation, or truncated
    # BPTT chunk length for training the Graph RNN with PPO.
    rollout_steps: int = 288  # 1 simulated day at 5-minute timesteps
    seq_len: int = 32  # Truncated BPTT chunk length during PPO updates
    # Optional hidden-state burn-in steps prepended to each chunk (no_grad warmup
    # before computing PPO loss on the main `seq_len` steps). 0 = disabled.
    burn_in_steps: int = 0
    # Log-ratio normalization across variable-size building action dimensions:
    # - "mean" (default): log_ratio / active_dims (building-size invariant clipping & KL)
    # - "sqrt": log_ratio / sqrt(active_dims)
    # - "none": raw joint sum (standard PPO)
    log_ratio_norm: str = "mean"
    update_epochs: int = 3
    chunks_per_minibatch: int = 8
    normalize_advantages: bool = True
    anneal_lr: bool = True

    # Multi-building / multi-scenario training settings.
    max_episode_steps: int = 2016  # 1 full week (weekday + weekend); full eval episode is 8640 steps
    eval_steps: int = 288
    # Performance acceleration (mathematically equivalent to sequential execution):
    # - `use_disjoint_batching`: merges minibatch chunks (even across different buildings)
    #   into a single block-diagonal disjoint graph per timestep during PPO updates.
    # - `num_rollout_workers`: persistent multiprocessing CPU workers for parallel
    #   simulator rollouts across scenarios (<= 1 disables multiprocessing).
    use_disjoint_batching: bool = True
    num_rollout_workers: int = 4
    seed: int = 42
    device: str = "cpu"  # "auto" (cuda if available), "cpu", "cuda"

    # Reward scaling (keeps authoritative simulator reward; optional constant scaling
    # for numerical stability only, default 1.0 = exact raw simulator reward).
    reward_scale: float = 1.0


@dataclass
class RulesConfig:
    """Configuration for hardcoded Tier 1 physics interlocks (see proposal_model/RULES.md).

    All rules are zero-downside physics interlocks applied in `CompetitionActionAdapter.assemble`
    during both training rollouts and evaluation inference. They do not change model weights,
    so any rule can be toggled on/off on an existing checkpoint without retraining.
    """

    # Master switch for all Tier 1 physics interlocks.
    enable_tier1_interlocks: bool = True

    # Rule T1-1: Close VAV reheat valve (-1.0) when zone air temperature exceeds
    # `zone_heat_sp_kelvin + reheat_warm_margin_k` (prevents simultaneous heating & cooling).
    vav_no_reheat_when_warm: bool = True
    reheat_warm_margin_k: float = 0.5

    # Rule T1-2: Force HWS (boiler/pump) OFF (0) when no VAV reheat valve is open
    # (`max(reheat_cmd) <= reheat_closed_threshold`) and every zone is >= `heat_sp`.
    hws_off_when_no_reheat_demand: bool = True
    reheat_closed_threshold: float = -0.95

    # Rule T1-3: Force AHU k OFF (0) in Eco mode (`comfort_mode_now == 0` and
    # `comfort_mode_soon == 0`) whenever all zones served by AHU k are inside their
    # sensor deadband `[heat_sp, cool_sp]`. Leaves `comfort_mode_soon == 1` unmasked
    # so HVAC-GRACE retains full control over pre-conditioning timing.
    ahu_off_in_eco_when_in_band: bool = True


@dataclass
class BCConfig:
    """Optional Behavior Cloning (BC) warm-start from `PIDWaterResetPolicy` (`PID+`).

    When `enable_bc_pretrain=True`, `HVACGraceTrainer.train()` runs supervised
    pre-training on `PID+` rollouts across the selected training scenarios and
    saves `hvac_grace_bc.pt` before launching Recurrent PPO fine-tuning.
    """

    # Master switch (default False = pure PPO from scratch).
    enable_bc_pretrain: bool = False
    # Number of simulation steps rolled out peMr scenario with PID+ to collect BC data.
    steps_per_scenario: int = 288
    # Supervised pre-training epochs over `seq_len` chunks.
    epochs: int = 10
    # Supervised Adam learning rate for BC pre-training.
    learning_rate: float = 1e-3
    # Loss weights: continuous MSE (on tanh(mu)), discrete BCE, and critic return MSE.
    continuous_loss_coef: float = 1.0
    discrete_loss_coef: float = 1.0
    value_loss_coef: float = 0.25
    # Chunk length and minibatch size for recurrent BC (None = inherit from PPOConfig).
    seq_len: int | None = None
    chunks_per_minibatch: int | None = None
    max_grad_norm: float = 1.0
    # Optional exploration log_std reset after BC completes (tighter than scratch -0.5
    # prevents noisy early PPO exploration from shaking the warm-started policy).
    post_bc_log_std: float | None = -1.0
    # Save warm-started checkpoint to `<checkpoint_dir>/hvac_grace_bc.pt` before PPO.
    save_bc_checkpoint: bool = True


@dataclass
class HVACGraceConfig:
    """Top-level configuration container serialized inside checkpoints."""

    graph: GraphConfig = field(default_factory=GraphConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    rules: RulesConfig = field(default_factory=RulesConfig)
    bc: BCConfig = field(default_factory=BCConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HVACGraceConfig":
        return cls(
            graph=GraphConfig(**data.get("graph", {})),
            model=ModelConfig(**data.get("model", {})),
            ppo=PPOConfig(**data.get("ppo", {})),
            rules=RulesConfig(**data.get("rules", {})),
            bc=BCConfig(**data.get("bc", {})),
        )
