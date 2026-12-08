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
    include_shared_wall_length: bool = True    # on thermal_adj (zone <-> zone)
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
    aggregation: str = "mean"  # Options: "mean", "sum", "max", "gat"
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
    clip_vloss: bool = True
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
    update_epochs: int = 4
    chunks_per_minibatch: int = 4
    normalize_advantages: bool = True
    anneal_lr: bool = True

    # Multi-building / multi-scenario training settings.
    max_episode_steps: int = 288  # Configurable; full evaluation episode is 8640 steps
    eval_steps: int = 288
    seed: int = 42
    device: str = "auto"  # "auto", "cpu", "cuda"

    # Reward scaling (keeps authoritative simulator reward; optional constant scaling
    # for numerical stability only, default 1.0 = exact raw simulator reward).
    reward_scale: float = 1.0


@dataclass
class HVACGraceConfig:
    """Top-level configuration container serialized inside checkpoints."""

    graph: GraphConfig = field(default_factory=GraphConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HVACGraceConfig":
        return cls(
            graph=GraphConfig(**data.get("graph", {})),
            model=ModelConfig(**data.get("model", {})),
            ppo=PPOConfig(**data.get("ppo", {})),
        )
