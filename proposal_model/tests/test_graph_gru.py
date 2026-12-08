"""Unit tests for the HVAC-GRACE GraphGRUCell and HeteroGNN spatial-temporal mechanics."""

from __future__ import annotations

import unittest

import torch

from proposal_model.config import GraphConfig, HVACGraceConfig, ModelConfig
from proposal_model.graph.schema import (
    EDGE_AHU_SERVES_ZONE,
    EDGE_HWS_HEATS_ZONE,
    EDGE_OUTDOOR_C,
    EDGE_THERMAL_C_C,
    EDGE_THERMAL_C_U,
    EDGE_THERMAL_U_C,
    EDGE_ZONE_HEATED_BY_HWS,
    EDGE_ZONE_SERVED_BY_AHU,
    HeteroGraphData,
    NODE_AHU,
    NODE_CONDITIONED_ZONE,
    NODE_HWS,
    NODE_OUTDOOR,
    NODE_UNCONDITIONED_ZONE,
    canonical_edge_types,
    self_loop_edge_type,
)
from proposal_model.models.graph_gru import GraphGRUCell
from proposal_model.models.hvac_grace import HVACGraceModel


def _make_synthetic_graph(
    num_zones: int = 4,
    num_uncond: int = 0,
    num_ahus: int = 2,
    hidden_dim: int = 16,
    connected: bool = True,
    seed: int = 0,
) -> tuple[dict[str, torch.Tensor], dict]:
    g = torch.Generator().manual_seed(seed)
    x = {
        NODE_CONDITIONED_ZONE: torch.randn((num_zones, hidden_dim), generator=g),
        NODE_UNCONDITIONED_ZONE: torch.randn((num_uncond, hidden_dim), generator=g),
        NODE_OUTDOOR: torch.randn((1, hidden_dim), generator=g),
        NODE_AHU: torch.randn((num_ahus, hidden_dim), generator=g),
        NODE_HWS: torch.randn((1, hidden_dim), generator=g),
    }

    edges: dict = {}
    if connected and num_zones >= 2:
        src = list(range(num_zones - 1)) + list(range(1, num_zones))
        dst = list(range(1, num_zones)) + list(range(num_zones - 1))
        edges[EDGE_THERMAL_C_C] = torch.tensor([src, dst], dtype=torch.long)
    else:
        edges[EDGE_THERMAL_C_C] = torch.zeros((2, 0), dtype=torch.long)

    if connected:
        edges[EDGE_OUTDOOR_C] = torch.tensor(
            [[0] * num_zones, list(range(num_zones))], dtype=torch.long
        )
        ahu_src = [i % num_ahus for i in range(num_zones)]
        z_dst = list(range(num_zones))
        edges[EDGE_AHU_SERVES_ZONE] = torch.tensor([ahu_src, z_dst], dtype=torch.long)
        edges[EDGE_ZONE_SERVED_BY_AHU] = torch.tensor([z_dst, ahu_src], dtype=torch.long)
        edges[EDGE_HWS_HEATS_ZONE] = torch.tensor(
            [[0] * num_zones, list(range(num_zones))], dtype=torch.long
        )
        edges[EDGE_ZONE_HEATED_BY_HWS] = torch.tensor(
            [list(range(num_zones)), [0] * num_zones], dtype=torch.long
        )
        if num_uncond > 0:
            edges[EDGE_THERMAL_C_U] = torch.tensor([[0], [0]], dtype=torch.long)
            edges[EDGE_THERMAL_U_C] = torch.tensor([[0], [0]], dtype=torch.long)
    for nt, feat in x.items():
        n = feat.shape[0]
        edges[self_loop_edge_type(nt)] = torch.tensor(
            [list(range(n)), list(range(n))], dtype=torch.long
        )
    return x, edges


class TestGraphGRUCell(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(123)
        self.node_types = (
            NODE_CONDITIONED_ZONE,
            NODE_UNCONDITIONED_ZONE,
            NODE_OUTDOOR,
            NODE_AHU,
            NODE_HWS,
        )
        self.edge_types = canonical_edge_types()
        self.cell = GraphGRUCell(
            node_types=self.node_types,
            edge_types=self.edge_types,
            hidden_dim=16,
            num_mp_layers=2,
            msg_hidden_dim=16,
            update_hidden_dim=16,
        )

    def test_all_three_gates_execute_and_receive_gradients(self) -> None:
        x, edges = _make_synthetic_graph(num_zones=4, num_uncond=1, num_ahus=2, hidden_dim=16)
        h0 = self.cell.init_hidden({k: v.shape[0] for k, v in x.items()})
        h1 = self.cell(x, edges, h0)
        h2 = self.cell(x, edges, h1)

        loss = sum(v.pow(2).mean() for v in h2.values() if v.numel() > 0)
        loss.backward()

        # Verify all three HeteroGNN gates and all three recurrent transforms got non-zero grads
        for gate_name, mod in [
            ("gnn_reset", self.cell.gnn_reset),
            ("gnn_update", self.cell.gnn_update),
            ("gnn_new", self.cell.gnn_new),
            ("W_r", self.cell.W_r),
            ("W_z", self.cell.W_z),
            ("W_h", self.cell.W_h),
        ]:
            grad_norm = sum(
                p.grad.abs().sum().item() for p in mod.parameters() if p.grad is not None
            )
            self.assertGreater(
                grad_norm, 0.0, f"Expected non-zero gradients in {gate_name}"
            )

    def test_hidden_state_evolves_across_timesteps_and_resets_cleanly(self) -> None:
        x, edges = _make_synthetic_graph(num_zones=5, num_ahus=2, hidden_dim=16)
        h0 = self.cell.init_hidden({k: v.shape[0] for k, v in x.items()})
        h1 = self.cell(x, edges, h0)
        h2 = self.cell(x, edges, h1)

        # Hidden state must change from t=0 -> t=1 -> t=2 even with constant input x
        diff_01 = (h1[NODE_CONDITIONED_ZONE] - h0[NODE_CONDITIONED_ZONE]).abs().max().item()
        diff_12 = (h2[NODE_CONDITIONED_ZONE] - h1[NODE_CONDITIONED_ZONE]).abs().max().item()
        self.assertGreater(diff_01, 1e-4)
        self.assertGreater(diff_12, 1e-4)

        # Re-initializing hidden state reproduces exact h1
        h0_reset = self.cell.init_hidden({k: v.shape[0] for k, v in x.items()})
        h1_reset = self.cell(x, edges, h0_reset)
        self.assertTrue(
            torch.allclose(h1[NODE_CONDITIONED_ZONE], h1_reset[NODE_CONDITIONED_ZONE], atol=1e-6)
        )

    def test_spatial_message_passing_contributes_to_node_updates(self) -> None:
        x_a, edges_conn = _make_synthetic_graph(
            num_zones=4, num_ahus=1, hidden_dim=16, connected=True, seed=7
        )
        # Perturb neighbor zone 1 ONLY
        x_b = {k: v.clone() for k, v in x_a.items()}
        x_b[NODE_CONDITIONED_ZONE][1] += 5.0

        h0 = self.cell.init_hidden({k: v.shape[0] for k, v in x_a.items()})
        h1_a = self.cell(x_a, edges_conn, h0)
        h1_b = self.cell(x_b, edges_conn, h0)

        # Zone 0 is connected to Zone 1 via thermal_adj -> Zone 0 hidden state MUST change!
        delta_zone0_conn = (
            (h1_b[NODE_CONDITIONED_ZONE][0] - h1_a[NODE_CONDITIONED_ZONE][0]).abs().max().item()
        )
        self.assertGreater(delta_zone0_conn, 1e-4)

        # Now test WITHOUT inter-node edges (self-loops only): Zone 0 must be completely unaffected
        _, edges_iso = _make_synthetic_graph(
            num_zones=4, num_ahus=1, hidden_dim=16, connected=False, seed=7
        )
        h1_a_iso = self.cell(x_a, edges_iso, h0)
        h1_b_iso = self.cell(x_b, edges_iso, h0)
        delta_zone0_iso = (
            (h1_b_iso[NODE_CONDITIONED_ZONE][0] - h1_a_iso[NODE_CONDITIONED_ZONE][0])
            .abs()
            .max()
            .item()
        )
        self.assertAlmostEqual(delta_zone0_iso, 0.0, places=6)

    def test_variable_node_counts_and_aggregation_modes(self) -> None:
        for agg in ("mean", "sum", "max", "gat"):
            cfg = HVACGraceConfig(
                graph=GraphConfig(),
                model=ModelConfig(
                    hidden_dim=16,
                    encoder_hidden_dim=16,
                    msg_hidden_dim=16,
                    update_hidden_dim=16,
                    critic_hidden_dim=16,
                    aggregation=agg,
                    gat_heads=4,
                ),
            )
            model = HVACGraceModel.from_config(cfg)
            for n_zones, n_ahus in [(3, 1), (12, 3), (45, 5)]:
                x_raw = {
                    NODE_CONDITIONED_ZONE: torch.randn(n_zones, 10),
                    NODE_UNCONDITIONED_ZONE: torch.zeros(0, 10),
                    NODE_OUTDOOR: torch.randn(1, 12),
                    NODE_AHU: torch.randn(n_ahus, 16),
                    NODE_HWS: torch.randn(1, 7),
                }
                _, edges = _make_synthetic_graph(
                    num_zones=n_zones, num_ahus=n_ahus, hidden_dim=16
                )
                graph = HeteroGraphData(
                    node_features=x_raw,
                    edge_index=edges,
                    num_nodes={k: v.shape[0] for k, v in x_raw.items()},
                )
                dist, val, h = model.forward_step(graph)
                self.assertEqual(h[NODE_CONDITIONED_ZONE].shape, (n_zones, 16))
                self.assertEqual(dist.outputs.ahu_mu.shape, (n_ahus, 3))
                self.assertTrue(torch.isfinite(val))

    def test_pairwise_messages_gat_and_mlp_depths_gradients(self) -> None:
        for msg_layers, upd_layers in [(1, 1), (3, 2)]:
            cfg = HVACGraceConfig(
                graph=GraphConfig(),
                model=ModelConfig(
                    hidden_dim=16,
                    encoder_hidden_dim=16,
                    msg_hidden_dim=24,
                    msg_num_layers=msg_layers,
                    update_hidden_dim=24,
                    update_num_layers=upd_layers,
                    critic_hidden_dim=16,
                    message_mode="pairwise",
                    aggregation="gat",
                    gat_heads=4,
                ),
            )
            model = HVACGraceModel.from_config(cfg)
            x_raw = {
                NODE_CONDITIONED_ZONE: torch.randn(6, 10),
                NODE_OUTDOOR: torch.randn(1, 12),
                NODE_AHU: torch.randn(2, 16),
                NODE_HWS: torch.randn(1, 7),
            }
            _, edges = _make_synthetic_graph(num_zones=6, num_ahus=2, hidden_dim=16)
            graph = HeteroGraphData(
                node_features=x_raw,
                edge_index=edges,
                num_nodes={k: v.shape[0] for k, v in x_raw.items()},
            )
            dist, val, h = model.forward_step(graph)
            loss = val + dist.outputs.zone_mu.pow(2).mean() + dist.outputs.ahu_mu.pow(2).mean()
            loss.backward()
            # Confirm GAT attention parameters and pairwise message MLPs receive gradients
            layer0 = model.graph_gru.gnn_new.layers[0]
            assert layer0.gat_attn_vec is not None
            self.assertGreater(
                layer0.gat_attn_vec[NODE_CONDITIONED_ZONE].grad.abs().sum().item(), 0.0
            )
            self.assertTrue(torch.isfinite(h[NODE_CONDITIONED_ZONE]).all())

    def test_bias_init_dcrnn_and_stacked_gru_layers(self) -> None:
        # 1. Verify update-gate bias init on default local_linear mode
        default_model = HVACGraceModel(
            graph_config=GraphConfig(),
            model_config=ModelConfig(hidden_dim=16, update_gate_bias_init=1.5),
        )
        assert default_model.graph_gru.cells[0].W_z is not None
        self.assertTrue(
            torch.allclose(
                default_model.graph_gru.cells[0].W_z[NODE_CONDITIONED_ZONE].bias,
                torch.full((16,), 1.5),
            )
        )

        # 2. Verify DCRNN recurrent MP + 2-layer stacked GraphGRU forward & backward
        cfg = HVACGraceConfig(
            graph=GraphConfig(),
            model=ModelConfig(
                hidden_dim=16,
                encoder_hidden_dim=16,
                msg_hidden_dim=16,
                update_hidden_dim=16,
                critic_hidden_dim=16,
                recurrent_mp_mode="dcrnn",
                update_gate_bias_init=1.0,
                num_gru_layers=2,
            ),
        )
        model = HVACGraceModel.from_config(cfg)
        assert model.graph_gru.cells[0].b_z is not None
        self.assertTrue(
            torch.allclose(
                model.graph_gru.cells[0].b_z[NODE_CONDITIONED_ZONE],
                torch.ones(16),
            )
        )

        x_raw = {
            NODE_CONDITIONED_ZONE: torch.randn(5, 10),
            NODE_OUTDOOR: torch.randn(1, 12),
            NODE_AHU: torch.randn(2, 16),
            NODE_HWS: torch.randn(1, 7),
        }
        _, edges = _make_synthetic_graph(num_zones=5, num_ahus=2, hidden_dim=16)
        graph = HeteroGraphData(
            node_features=x_raw,
            edge_index=edges,
            num_nodes={k: v.shape[0] for k, v in x_raw.items()},
        )
        h0 = model.init_hidden(graph.num_nodes)
        self.assertEqual(h0[NODE_CONDITIONED_ZONE].shape, (2, 5, 16))

        _, val1, h1 = model.forward_step(graph, prev_hidden=h0)
        dist2, val2, h2 = model.forward_step(graph, prev_hidden=h1)
        self.assertEqual(h2[NODE_CONDITIONED_ZONE].shape, (2, 5, 16))
        (val1 + val2 + dist2.outputs.zone_mu.pow(2).mean()).backward()

        # Both stacked cells and their DCRNN recurrent GNNs must receive gradients
        for layer_idx, cell in enumerate(model.graph_gru.cells):
            assert cell.gnn_h_reset is not None
            assert cell.gnn_h_update is not None
            assert cell.gnn_h_new is not None
            for gname, gmod in [
                ("gnn_h_reset", cell.gnn_h_reset),
                ("gnn_h_update", cell.gnn_h_update),
                ("gnn_h_new", cell.gnn_h_new),
            ]:
                gnorm = sum(
                    p.grad.abs().sum().item() for p in gmod.parameters() if p.grad is not None
                )
                self.assertGreater(
                    gnorm, 0.0, f"Expected non-zero grads in layer {layer_idx} {gname}"
                )

    def test_additive_and_monolithic_critic_modes(self) -> None:
        for mode in ("additive", "monolithic"):
            cfg = HVACGraceConfig(
                graph=GraphConfig(),
                model=ModelConfig(
                    hidden_dim=16,
                    encoder_hidden_dim=16,
                    msg_hidden_dim=16,
                    update_hidden_dim=16,
                    critic_hidden_dim=16,
                    critic_num_layers=2,
                    critic_mode=mode,
                ),
            )
            model = HVACGraceModel.from_config(cfg)
            for n_zones, n_ahus in [(4, 1), (18, 3)]:
                x_raw = {
                    NODE_CONDITIONED_ZONE: torch.randn(n_zones, 10),
                    NODE_OUTDOOR: torch.randn(1, 12),
                    NODE_AHU: torch.randn(n_ahus, 16),
                    NODE_HWS: torch.randn(1, 7),
                }
                _, edges = _make_synthetic_graph(
                    num_zones=n_zones, num_ahus=n_ahus, hidden_dim=16
                )
                graph = HeteroGraphData(
                    node_features=x_raw,
                    edge_index=edges,
                    num_nodes={k: v.shape[0] for k, v in x_raw.items()},
                )
                _, val, _ = model.forward_step(graph)
                self.assertEqual(val.shape, ())
                self.assertTrue(torch.isfinite(val))
                val.backward()
                c_grad = sum(
                    p.grad.abs().sum().item()
                    for p in model.critic.parameters()
                    if p.grad is not None
                )
                self.assertGreater(c_grad, 0.0)
                model.zero_grad()


if __name__ == "__main__":
    unittest.main()
