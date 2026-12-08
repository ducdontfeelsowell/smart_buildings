"""Unified HVAC-GRACE Actor-Critic model (Stages 1, 2, 3 + Graph Critic).

Connects:
    Stage 1: TypeSpecificInputEncoders (InputMLP per node type)
    Stage 2: GraphGRUCell (Heterogeneous message passing inside GRU gates, Eqs. 1-7)
    Stage 3: ConditionedZonePolicyHead (paper core) + AHUPolicyHead & HWSPolicyHead
             (competition hybrid-action adaptation)
    Critic : GraphCritic (permutation-invariant graph readout V_phi)

All weights are strictly node-type and edge-type shared so the exact same model
checkpoint executes zero-shot on unseen buildings with arbitrary zone/AHU counts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
import torch.nn as nn

from proposal_model.competition.action_adapter import EntityActions
from proposal_model.config import GraphConfig, HVACGraceConfig, ModelConfig
from proposal_model.graph.features import expected_node_input_dims
from proposal_model.graph.schema import (
    NODE_AHU,
    NODE_CONDITIONED_ZONE,
    NODE_HWS,
    NODE_OUTDOOR,
    NODE_UNCONDITIONED_ZONE,
    HeteroGraphData,
    StaticBuildingTopology,
    canonical_edge_types,
    expected_edge_attr_dims,
)
from proposal_model.models.critic import GraphCritic
from proposal_model.models.encoders import TypeSpecificInputEncoders
from proposal_model.models.graph_gru import (
    GraphGRUCell,
    HiddenStateDict,
    StackedGraphGRU,
)
from proposal_model.models.policy_heads import (
    AHUPolicyHead,
    ConditionedZonePolicyHead,
    HWSPolicyHead,
    PolicyHeadOutputs,
)
from proposal_model.rl.distributions import HybridActionSample, HybridHVACDistribution


class HVACGraceModel(nn.Module):
    """End-to-end HVAC-GRACE Graph Recurrent Actor-Critic network."""

    def __init__(
        self,
        graph_config: GraphConfig | None = None,
        model_config: ModelConfig | None = None,
    ) -> None:
        super().__init__()
        self.graph_config = graph_config or GraphConfig()
        self.model_config = model_config or ModelConfig()

        # Derive consistent node_types, edge_types, and input dims from GraphConfig.
        input_dims = expected_node_input_dims(self.graph_config)
        # Allow explicit overrides from model_config if custom dimensions are supplied.
        for nt, dim in input_dims.items():
            if nt in self.model_config.node_input_dims and not self.graph_config.inject_outdoor_into_zones:
                input_dims[nt] = self.model_config.node_input_dims[nt]

        self.node_types: tuple[str, ...] = tuple(input_dims.keys())
        self.edge_types = canonical_edge_types(
            include_ahu=self.graph_config.include_ahu_nodes,
            include_hws=self.graph_config.include_hws_node,
            include_unconditioned=self.graph_config.include_unconditioned_type,
            connect_outdoor_to_ahu=self.graph_config.connect_outdoor_to_ahu,
            connect_ahu_to_hws=self.graph_config.connect_ahu_to_hws,
            include_self_loops=self.graph_config.include_self_loops,
            bidirectional_ahu_zone=self.graph_config.bidirectional_ahu_zone_edges,
            bidirectional_hws_zone=self.graph_config.bidirectional_hws_zone_edges,
        )

        self.edge_attr_dims = expected_edge_attr_dims(
            use_weighted_thermal_edges=self.graph_config.use_weighted_thermal_edges,
            include_shared_wall_length=self.graph_config.include_shared_wall_length,
            include_doorway_opening=self.graph_config.include_doorway_opening,
            include_exterior_wall_length=self.graph_config.include_exterior_wall_length,
            include_unconditioned=self.graph_config.include_unconditioned_type,
        )

        # Stage 1: Type-specific InputMLPs
        self.input_encoders = TypeSpecificInputEncoders(
            node_input_dims=input_dims,
            hidden_dim=self.model_config.hidden_dim,
            encoder_hidden_dim=self.model_config.encoder_hidden_dim,
            num_layers=self.model_config.encoder_num_layers,
            activation=self.model_config.activation,
            use_layer_norm=self.model_config.use_layer_norm,
        )

        # Stage 2: Spatial-Temporal Graph RNN (GraphGRUCell / StackedGraphGRU, Eqs. 1-7)
        self.graph_gru = StackedGraphGRU(
            num_layers=self.model_config.num_gru_layers,
            node_types=self.node_types,
            edge_types=self.edge_types,
            hidden_dim=self.model_config.hidden_dim,
            num_mp_layers=self.model_config.num_mp_layers,
            msg_hidden_dim=self.model_config.msg_hidden_dim,
            msg_num_layers=self.model_config.msg_num_layers,
            update_hidden_dim=self.model_config.update_hidden_dim,
            update_num_layers=self.model_config.update_num_layers,
            message_mode=self.model_config.message_mode,
            aggregation=self.model_config.aggregation,
            gat_heads=self.model_config.gat_heads,
            activation=self.model_config.activation,
            use_layer_norm=self.model_config.use_layer_norm,
            use_residual_mp=self.model_config.use_residual_mp,
            gate_gnn_input_mode=self.model_config.gate_gnn_input_mode,
            recurrent_mp_mode=self.model_config.recurrent_mp_mode,
            update_gate_bias_init=self.model_config.update_gate_bias_init,
            edge_attr_dims=self.edge_attr_dims,
        )

        # Stage 3a: Paper core conditioned-zone Gaussian policy head
        self.zone_policy_head = ConditionedZonePolicyHead(
            hidden_dim=self.model_config.hidden_dim,
            action_dim=2,  # Competition VAV: [damper, reheat]
            activation=self.model_config.activation,
            log_std_min=self.model_config.log_std_min,
            log_std_max=self.model_config.log_std_max,
            init_log_std=self.model_config.init_log_std,
            state_dependent_std=self.model_config.state_dependent_std,
        )

        # Stage 3b: Competition adaptation policy heads (AHU + HWS)
        self.ahu_policy_head = AHUPolicyHead(
            hidden_dim=self.model_config.hidden_dim,
            activation=self.model_config.activation,
            log_std_min=self.model_config.log_std_min,
            log_std_max=self.model_config.log_std_max,
            init_log_std=self.model_config.init_log_std,
            state_dependent_std=self.model_config.state_dependent_std,
        )
        self.hws_policy_head = HWSPolicyHead(
            hidden_dim=self.model_config.hidden_dim,
            activation=self.model_config.activation,
            log_std_min=self.model_config.log_std_min,
            log_std_max=self.model_config.log_std_max,
            init_log_std=self.model_config.init_log_std,
            state_dependent_std=self.model_config.state_dependent_std,
        )

        # Critic / Value function V_phi sharing the Graph RNN representations
        self.critic = GraphCritic(
            node_types=self.node_types,
            hidden_dim=self.model_config.hidden_dim,
            critic_hidden_dim=self.model_config.critic_hidden_dim,
            critic_num_layers=self.model_config.critic_num_layers,
            critic_mode=self.model_config.critic_mode,
            pooling=self.model_config.critic_pooling,
            activation=self.model_config.activation,
        )

    @classmethod
    def from_config(cls, config: HVACGraceConfig) -> "HVACGraceModel":
        return cls(graph_config=config.graph, model_config=config.model)

    def init_hidden(
        self,
        num_nodes: Mapping[str, int],
        device: torch.device | str | None = None,
    ) -> HiddenStateDict:
        """Initialize zero recurrent hidden states for a new building/episode."""
        if device is None:
            device = next(self.parameters()).device
        filtered = {nt: int(num_nodes.get(nt, 0)) for nt in self.node_types if nt in num_nodes or nt in (NODE_CONDITIONED_ZONE, NODE_OUTDOOR)}
        # Include zero-row tensors for optional node types present in graph_config
        for nt in self.node_types:
            if nt not in filtered:
                if nt == NODE_UNCONDITIONED_ZONE and self.graph_config.include_unconditioned_type:
                    filtered[nt] = int(num_nodes.get(nt, 0))
                elif nt == NODE_AHU and self.graph_config.include_ahu_nodes:
                    filtered[nt] = int(num_nodes.get(nt, 0))
                elif nt == NODE_HWS and self.graph_config.include_hws_node:
                    filtered[nt] = int(num_nodes.get(nt, 0))
        return self.graph_gru.init_hidden(filtered, device=device)

    @staticmethod
    def _pool_ahu_representations_from_zones(
        h_zones: torch.Tensor, topology: StaticBuildingTopology
    ) -> torch.Tensor:
        """Fallback topology-aware pooling when `include_ahu_nodes=False`."""
        if topology.num_ahus == 0:
            return h_zones.new_zeros((0, h_zones.shape[-1]))
        pooled = []
        for ahu_idx in range(topology.num_ahus):
            z_indices = topology.ahu_to_zone_indices.get(ahu_idx, ())
            if len(z_indices) > 0:
                idx_t = torch.as_tensor(z_indices, dtype=torch.long, device=h_zones.device)
                pooled.append(h_zones[idx_t].mean(dim=0))
            else:
                pooled.append(h_zones.mean(dim=0) if h_zones.shape[0] > 0 else h_zones.new_zeros((h_zones.shape[-1],)))
        return torch.stack(pooled, dim=0)

    def forward_step(
        self,
        graph: HeteroGraphData,
        prev_hidden: HiddenStateDict | None = None,
        topology: StaticBuildingTopology | None = None,
    ) -> tuple[HybridHVACDistribution, torch.Tensor, HiddenStateDict]:
        """Run Stages 1-3 + Critic for a single environment timestep.

        Args:
            graph: Current timestep `HeteroGraphData`.
            prev_hidden: Recurrent hidden states from timestep `t-1` (or None at t=0).
            topology: Optional `StaticBuildingTopology` (needed only if equipment nodes
                are disabled and AHU/HWS heads pool from zone hidden states).

        Returns:
            `(distribution, value_scalar, next_hidden)`
        """
        # Stage 1: Type-specific input encoding
        x_t = self.input_encoders(graph.node_features)

        # Stage 2: Integrated spatial-temporal Graph GRU update
        h_t, next_hidden = self.graph_gru(
            x_t, graph.edge_index, prev_hidden, edge_attr=graph.edge_attr
        )

        # Stage 3a: Conditioned zone policy head (Paper core)
        h_zones = h_t[NODE_CONDITIONED_ZONE]
        zone_mu, zone_log_std = self.zone_policy_head(h_zones)

        # Stage 3b: Competition AHU & HWS policy heads
        if NODE_AHU in h_t:
            h_ahu = h_t[NODE_AHU]
        elif topology is not None:
            h_ahu = self._pool_ahu_representations_from_zones(h_zones, topology)
        else:
            h_ahu = h_zones.new_zeros((0, self.model_config.hidden_dim))
        ahu_mu, ahu_log_std, ahu_logits = self.ahu_policy_head(h_ahu)

        if NODE_HWS in h_t and h_t[NODE_HWS].shape[0] > 0:
            h_hws = h_t[NODE_HWS]
        else:
            # Topology-aware global readout fallback if HWS node is disabled
            h_hws = (
                h_zones.mean(dim=0, keepdim=True)
                if h_zones.shape[0] > 0
                else h_zones.new_zeros((1, self.model_config.hidden_dim))
            )
        hws_mu, hws_log_std, hws_logits = self.hws_policy_head(h_hws)

        head_outputs = PolicyHeadOutputs(
            zone_mu=zone_mu,
            zone_log_std=zone_log_std,
            ahu_mu=ahu_mu,
            ahu_log_std=ahu_log_std,
            ahu_discrete_logits=ahu_logits,
            hws_mu=hws_mu,
            hws_log_std=hws_log_std,
            hws_discrete_logits=hws_logits,
        )
        dist = HybridHVACDistribution(
            head_outputs,
            mask_off_continuous_actions=self.model_config.mask_off_continuous_actions,
        )

        # Critic value estimate from shared heterogeneous Graph RNN representation
        value = self.critic(h_t)
        return dist, value, next_hidden

    def act(
        self,
        graph: HeteroGraphData,
        prev_hidden: HiddenStateDict | None = None,
        deterministic: bool | None = None,
        topology: StaticBuildingTopology | None = None,
    ) -> tuple[HybridActionSample, EntityActions, torch.Tensor, torch.Tensor, HiddenStateDict]:
        """Select hybrid actions and compute value + log-prob for one timestep.

        When `deterministic` is `None` (default), automatically uses deterministic
        outputs in eval/test mode (`not self.training`) and stochastic sampling in
        training mode (`self.training`).
        """
        dist, value, next_hidden = self.forward_step(
            graph=graph, prev_hidden=prev_hidden, topology=topology
        )
        use_deterministic = (not self.training) if deterministic is None else deterministic
        sample = dist.deterministic() if use_deterministic else dist.sample()
        log_prob = dist.log_prob(sample)
        entity_actions = sample.to_entity_actions()
        return sample, entity_actions, log_prob, value, next_hidden

    def evaluate_sequence(
        self,
        graphs: Sequence[HeteroGraphData],
        actions: Sequence[HybridActionSample],
        dones: Sequence[bool],
        initial_hidden: HiddenStateDict,
        topology: StaticBuildingTopology | None = None,
        burn_in_graphs: Sequence[HeteroGraphData] | None = None,
        burn_in_dones: Sequence[bool] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Unroll the Graph RNN sequentially over a trajectory chunk for Recurrent PPO.

        Optionally warms up `initial_hidden` over `burn_in_graphs` with `torch.no_grad()`
        before computing BPTT gradients on the main chunk. Resets hidden states cleanly
        whenever a previous step ended an episode (`dones[t - 1] == True`).

        Returns:
            `(log_probs [T], entropies [T], values [T])`
        """
        device = next(self.parameters()).device
        hidden = initial_hidden

        if burn_in_graphs:
            b_dones = burn_in_dones if burn_in_dones is not None else [False] * len(burn_in_graphs)
            with torch.no_grad():
                for t, b_graph in enumerate(burn_in_graphs):
                    if t > 0 and b_dones[t - 1]:
                        hidden = self.init_hidden(b_graph.num_nodes, device=device)
                    _, _, hidden = self.forward_step(
                        graph=b_graph, prev_hidden=hidden, topology=topology
                    )
                if b_dones[-1] and len(graphs) > 0:
                    hidden = self.init_hidden(graphs[0].num_nodes, device=device)
            hidden = {nt: h.detach() for nt, h in hidden.items()}

        log_probs: list[torch.Tensor] = []
        entropies: list[torch.Tensor] = []
        values: list[torch.Tensor] = []

        for t, (graph, action) in enumerate(zip(graphs, actions)):
            if t > 0 and dones[t - 1]:
                hidden = self.init_hidden(graph.num_nodes, device=device)
            dist, value, hidden = self.forward_step(
                graph=graph, prev_hidden=hidden, topology=topology
            )
            log_probs.append(dist.log_prob(action))
            entropies.append(dist.entropy(mean_per_dim=True, sample=action))
            values.append(value)

        return (
            torch.stack(log_probs, dim=0),
            torch.stack(entropies, dim=0),
            torch.stack(values, dim=0),
        )
