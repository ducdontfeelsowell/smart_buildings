"""Unit tests for hybrid action distributions and metadata-driven action assembly."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import torch

from proposal_model.competition.action_adapter import (
    DAMPER_FIELD,
    REHEAT_FIELD,
    CompetitionActionAdapter,
    EntityActions,
)
from proposal_model.config import GraphConfig
from proposal_model.graph.topology import extract_static_topology
from proposal_model.models.policy_heads import PolicyHeadOutputs
from proposal_model.rl.distributions import HybridHVACDistribution
from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment

SCENARIO_B1 = Path("smart_buildings/training_scenarios/building_train_1/fairbanks_1")
SCENARIO_B8 = Path("smart_buildings/training_scenarios/building_train_8/atlanta_1")


class TestActionsAndDistributions(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scenarios = []
        for scen in (SCENARIO_B1, SCENARIO_B8):
            env = load_hybrid_environment(scen / "config.gin")
            env.metrics_path = None
            env._occupancy_normalization_constant = 125.0
            meta = create_building_meta_data(env, scen)
            spec = env.action_spec()
            cls.scenarios.append((scen.parent.name, meta, spec))

    def test_exact_metadata_index_scattering_and_complete_coverage(self) -> None:
        for bldg_name, meta, spec in self.scenarios:
            topo = extract_static_topology(meta, GraphConfig())
            adapter = CompetitionActionAdapter(meta, spec, topo)

            # Verify zero unassigned slots on real simulator buildings
            self.assertEqual(
                adapter.unassigned_continuous_indices,
                (),
                f"{bldg_name} has unassigned continuous slots",
            )
            self.assertEqual(
                adapter.unassigned_discrete_indices,
                (),
                f"{bldg_name} has unassigned discrete slots",
            )

            K = topo.num_ahus
            V = topo.num_zones
            self.assertEqual(adapter.n_discrete, K + 1)
            self.assertEqual(adapter.n_continuous, 3 * K + 2 + 2 * V)

            # Construct distinct recognizable sentinel values in [-1, 1] per actuator
            ahu_c = np.zeros((K, 3), dtype=np.float32)
            for i in range(K):
                ahu_c[i, 0] = -0.9 + 0.05 * i  # temp
                ahu_c[i, 1] = -0.4 + 0.05 * i  # pressure
                ahu_c[i, 2] = 0.2 + 0.05 * i  # recirc
            ahu_d = np.array([i % 2 for i in range(K)], dtype=np.int32)
            hws_c = np.array([0.77, -0.66], dtype=np.float32)
            hws_d = np.array([1], dtype=np.int32)
            zone_c = np.zeros((V, 2), dtype=np.float32)
            for v in range(V):
                zone_c[v, 0] = -0.8 + (v / max(V, 1)) * 0.7
                zone_c[v, 1] = 0.1 + (v / max(V, 1)) * 0.7

            action = adapter.assemble(
                EntityActions(
                    zone_continuous=zone_c,
                    ahu_continuous=ahu_c,
                    ahu_discrete=ahu_d,
                    hws_continuous=hws_c,
                    hws_discrete=hws_d,
                )
            )

            cont = action["continuous_action"]
            disc = action["discrete_action"]
            self.assertEqual(cont.dtype, np.float32)
            self.assertEqual(disc.dtype, np.int32)
            self.assertEqual(cont.shape, (3 * K + 2 + 2 * V,))
            self.assertEqual(disc.shape, (K + 1,))
            self.assertTrue(np.all(np.isfinite(cont)))
            self.assertTrue(np.all((cont >= -1.0) & (cont <= 1.0)))
            self.assertTrue(np.all((disc == 0) | (disc == 1)))

            # Verify exact scatter locations against metadata indices
            for i, idx in enumerate(meta["temp_indices"]):
                self.assertAlmostEqual(float(cont[idx]), float(ahu_c[i, 0]), places=5)
            for i, idx in enumerate(meta["pressure_indices"][:K]):
                self.assertAlmostEqual(float(cont[idx]), float(ahu_c[i, 1]), places=5)
            for i, idx in enumerate(meta["recirculation_indices"]):
                self.assertAlmostEqual(float(cont[idx]), float(ahu_c[i, 2]), places=5)
            self.assertAlmostEqual(float(cont[meta["water_indices"][0]]), 0.77, places=5)
            self.assertAlmostEqual(float(cont[meta["pressure_indices"][-1]]), -0.66, places=5)
            self.assertEqual(int(disc[-1]), 1)

            for z_idx, vav_id in enumerate(topo.vav_ids):
                zmap = meta["zone_action_indices"][vav_id]
                self.assertAlmostEqual(
                    float(cont[zmap[DAMPER_FIELD]]), float(zone_c[z_idx, 0]), places=5
                )
                self.assertAlmostEqual(
                    float(cont[zmap[REHEAT_FIELD]]), float(zone_c[z_idx, 1]), places=5
                )

    def test_hybrid_distribution_math_and_bounds(self) -> None:
        torch.manual_seed(0)
        outputs = PolicyHeadOutputs(
            zone_mu=torch.randn(10, 2, requires_grad=True),
            zone_log_std=torch.full((10, 2), -0.5, requires_grad=True),
            ahu_mu=torch.randn(3, 3, requires_grad=True),
            ahu_log_std=torch.full((3, 3), -0.5, requires_grad=True),
            ahu_discrete_logits=torch.randn(3, requires_grad=True),
            hws_mu=torch.randn(1, 2, requires_grad=True),
            hws_log_std=torch.full((1, 2), -0.5, requires_grad=True),
            hws_discrete_logits=torch.randn(1, requires_grad=True),
        )
        dist = HybridHVACDistribution(outputs)
        sample = dist.sample()
        det = dist.deterministic()

        # Bounds check
        for t in (
            sample.zone_continuous,
            sample.ahu_continuous,
            sample.hws_continuous,
            det.zone_continuous,
            det.ahu_continuous,
            det.hws_continuous,
        ):
            self.assertTrue(torch.all((t >= -1.0) & (t <= 1.0)))
            self.assertTrue(torch.all(torch.isfinite(t)))

        for d in (sample.ahu_discrete, sample.hws_discrete, det.ahu_discrete, det.hws_discrete):
            self.assertTrue(torch.all((d == 0) | (d == 1)))

        # Log-prob and entropy are finite and differentiable
        lp = dist.log_prob(sample)
        ent = dist.entropy(mean_per_dim=True, sample=sample)
        self.assertTrue(torch.isfinite(lp))
        self.assertTrue(torch.isfinite(ent))

        (lp + ent).backward()
        self.assertIsNotNone(outputs.zone_mu.grad)
        self.assertIsNotNone(outputs.ahu_discrete_logits.grad)
        self.assertIsNotNone(outputs.hws_discrete_logits.grad)

    def test_off_masking_zeroes_continuous_gradients_when_discrete_is_off(self) -> None:
        torch.manual_seed(7)
        outputs = PolicyHeadOutputs(
            zone_mu=torch.randn(4, 2, requires_grad=True),
            zone_log_std=torch.full((4, 2), -0.5, requires_grad=True),
            ahu_mu=torch.randn(3, 3, requires_grad=True),
            ahu_log_std=torch.full((3, 3), -0.5, requires_grad=True),
            ahu_discrete_logits=torch.randn(3, requires_grad=True),
            hws_mu=torch.randn(1, 2, requires_grad=True),
            hws_log_std=torch.full((1, 2), -0.5, requires_grad=True),
            hws_discrete_logits=torch.randn(1, requires_grad=True),
        )
        dist = HybridHVACDistribution(outputs, mask_off_continuous_actions=True)
        sample = dist.sample()
        # Force AHU 0 ON, AHUs 1 & 2 OFF, HWS OFF
        sample.ahu_discrete = torch.tensor([1.0, 0.0, 0.0])
        sample.hws_discrete = torch.tensor([0.0])

        lp = dist.log_prob(sample)
        ent = dist.entropy(mean_per_dim=True, sample=sample)
        (lp + ent).backward()

        assert outputs.ahu_mu.grad is not None
        assert outputs.ahu_log_std.grad is not None
        assert outputs.hws_mu.grad is not None
        assert outputs.hws_log_std.grad is not None
        assert outputs.ahu_discrete_logits.grad is not None
        assert outputs.hws_discrete_logits.grad is not None

        # Active AHU 0 has non-zero continuous grad; OFF AHUs 1,2 and OFF HWS have exact zero grad
        self.assertGreater(float(outputs.ahu_mu.grad[0].abs().sum()), 0.0)
        self.assertEqual(float(outputs.ahu_mu.grad[1:].abs().sum()), 0.0)
        self.assertEqual(float(outputs.ahu_log_std.grad[1:].abs().sum()), 0.0)
        self.assertEqual(float(outputs.hws_mu.grad.abs().sum()), 0.0)
        self.assertEqual(float(outputs.hws_log_std.grad.abs().sum()), 0.0)
        # Discrete logits still receive gradients for all units
        self.assertGreater(float(outputs.ahu_discrete_logits.grad.abs().sum()), 0.0)
        self.assertGreater(float(outputs.hws_discrete_logits.grad.abs().sum()), 0.0)

    def test_state_dependent_std_and_eval_mode_deterministic_default(self) -> None:
        from proposal_model.config import GraphConfig, ModelConfig
        from proposal_model.graph.builder import BuildingGraphBuilder
        from proposal_model.models.hvac_grace import HVACGraceModel

        _, meta, _ = self.scenarios[0]
        gcfg = GraphConfig()
        builder = BuildingGraphBuilder(meta, gcfg)
        obs = np.zeros(builder.obs_adapter.expected_obs_dim, dtype=np.float32)
        graph = builder.build(obs)

        # Verify state_dependent_std=True vs False
        for state_dep in (True, False):
            mcfg = ModelConfig(hidden_dim=16, encoder_hidden_dim=16, msg_hidden_dim=16,
                               update_hidden_dim=16, critic_hidden_dim=16,
                               state_dependent_std=state_dep)
            model = HVACGraceModel(gcfg, mcfg)
            h_in = torch.randn(5, 16)
            _, log_std = model.zone_policy_head(h_in)
            if state_dep:
                self.assertFalse(torch.allclose(log_std[0], log_std[1]))
            else:
                self.assertTrue(torch.allclose(log_std[0], log_std[1]))

        # Verify model.act() defaults to deterministic in eval() mode and stochastic in train() mode
        model = HVACGraceModel(
            gcfg,
            ModelConfig(hidden_dim=16, encoder_hidden_dim=16, msg_hidden_dim=16,
                        update_hidden_dim=16, critic_hidden_dim=16),
        )
        hidden = model.init_hidden(graph.num_nodes)

        model.eval()
        with torch.no_grad():
            s1, _, _, _, _ = model.act(graph, hidden, topology=builder.topology)
            s2, _, _, _, _ = model.act(graph, hidden, topology=builder.topology)
        self.assertTrue(torch.equal(s1.zone_continuous, s2.zone_continuous))
        self.assertTrue(torch.equal(s1.ahu_continuous, s2.ahu_continuous))
        self.assertTrue(torch.equal(s1.ahu_discrete, s2.ahu_discrete))

        model.train()
        torch.manual_seed(1)
        t1, _, _, _, _ = model.act(graph, hidden, topology=builder.topology)
        torch.manual_seed(2)
        t2, _, _, _, _ = model.act(graph, hidden, topology=builder.topology)
        self.assertFalse(torch.allclose(t1.zone_continuous, t2.zone_continuous))

    def test_ppo_mean_log_ratio_and_optional_burn_in(self) -> None:
        from proposal_model.config import GraphConfig, ModelConfig, PPOConfig
        from proposal_model.graph.builder import BuildingGraphBuilder
        from proposal_model.models.hvac_grace import HVACGraceModel
        from proposal_model.rl.buffer import MultiTopologyRolloutBuffer, RolloutTrajectory
        from proposal_model.rl.ppo import RecurrentPPOUpdater

        _, meta, _ = self.scenarios[0]
        gcfg = GraphConfig()
        mcfg = ModelConfig(
            hidden_dim=16,
            encoder_hidden_dim=16,
            msg_hidden_dim=16,
            update_hidden_dim=16,
            critic_hidden_dim=16,
        )
        builder = BuildingGraphBuilder(meta, gcfg)
        model = HVACGraceModel(gcfg, mcfg)
        obs = np.zeros(builder.obs_adapter.expected_obs_dim, dtype=np.float32)

        traj = RolloutTrajectory(scenario_name="test", graph_builder=builder)
        hidden = model.init_hidden(builder.topology.num_nodes_by_type)
        model.eval()
        with torch.no_grad():
            for step in range(12):
                nf = builder.build_node_features_numpy(obs)
                g = builder.build_from_node_features(nf)
                sample, _, lp, val, next_h = model.act(
                    g, hidden, deterministic=False, topology=builder.topology
                )
                traj.add(
                    node_features=nf,
                    action=sample,
                    reward=-1.0,
                    done=(step == 5),
                    log_prob=float(lp.item()),
                    value=float(val.item()),
                    pre_step_hidden=hidden,
                )
                hidden = (
                    model.init_hidden(builder.topology.num_nodes_by_type)
                    if step == 5
                    else next_h
                )
        traj.compute_gae(last_value=0.0, last_done=False)

        buf = MultiTopologyRolloutBuffer()
        buf.add_trajectory(traj)

        # Verify burn_in_steps=0 produces empty burn-in prefixes, burn_in_steps=3 attaches up to 3
        chunks_no_bi = buf.build_chunks(seq_len=4, burn_in_steps=0)
        self.assertTrue(all(len(c.burn_in_node_features) == 0 for c in chunks_no_bi))
        chunks_bi = buf.build_chunks(seq_len=4, burn_in_steps=3)
        self.assertEqual(len(chunks_bi[0].burn_in_node_features), 0)
        self.assertEqual(len(chunks_bi[1].burn_in_node_features), 3)
        self.assertEqual(len(chunks_bi[2].burn_in_node_features), 3)

        # Run PPO updates across log_ratio_norm modes and with burn_in_steps=3
        for norm_mode, bi in (("mean", 0), ("sqrt", 0), ("none", 0), ("mean", 3)):
            pcfg = PPOConfig(
                seq_len=4,
                burn_in_steps=bi,
                log_ratio_norm=norm_mode,
                update_epochs=2,
                chunks_per_minibatch=2,
            )
            updater = RecurrentPPOUpdater(model=model, ppo_config=pcfg)
            metrics = updater.update(buf)
            self.assertTrue(np.isfinite(metrics["policy_loss"]))
            self.assertTrue(np.isfinite(metrics["approx_kl"]))


if __name__ == "__main__":
    unittest.main()
