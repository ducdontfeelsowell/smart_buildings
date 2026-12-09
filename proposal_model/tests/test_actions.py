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

    def test_tier1_physics_interlocks(self) -> None:
        from proposal_model.competition.observation_adapter import ParsedObservation
        from proposal_model.config import RulesConfig

        _, meta, spec = self.scenarios[0]
        topo = extract_static_topology(meta, GraphConfig())
        K = topo.num_ahus
        V = topo.num_zones

        def _make_parsed(
            temps: np.ndarray,
            heat_sp: np.ndarray,
            cool_sp: np.ndarray,
            comfort_now: float,
            comfort_soon: float,
        ) -> ParsedObservation:
            z0 = np.zeros(V, dtype=np.float32)
            a0 = np.zeros(K, dtype=np.float32)
            return ParsedObservation(
                zone_temp_norm=z0,
                zone_temp_kelvin=temps.astype(np.float32),
                zone_heat_sp_kelvin=heat_sp.astype(np.float32),
                zone_cool_sp_kelvin=cool_sp.astype(np.float32),
                zone_damper_norm=z0,
                zone_reheat_norm=z0,
                zone_airflow_sp=z0,
                ahu_sat_sensor=a0,
                ahu_sat_setpoint=a0,
                ahu_pressure_sensor=a0,
                ahu_pressure_setpoint=a0,
                ahu_airflow_sensor=a0,
                ahu_airflow_setpoint=a0,
                ahu_oa_airflow_sensor=a0,
                ahu_oat_sensor=a0,
                ahu_recirc_cmd=a0,
                ahu_cooling_req=a0,
                ahu_run_cmd=a0,
                ahu_supply_fan_cmd=a0,
                ahu_exhaust_fan_cmd=a0,
                ahu_supply_fan_speed=a0,
                ahu_discharge_fan_speed=a0,
                hws_swt_sensor=330.0,
                hws_swt_setpoint=330.0,
                hws_dp_sensor=1000.0,
                hws_dp_setpoint_norm=0.0,
                hws_heating_req=0.0,
                hws_run_status_norm=0.0,
                hws_run_cmd_norm=0.0,
                outside_air_temp_kelvin=290.0,
                hod_cos=1.0,
                hod_sin=0.0,
                dow_cos=1.0,
                dow_sin=0.0,
                comfort_mode_now=comfort_now,
                comfort_mode_soon=comfort_soon,
                num_occupants_norm=0.0,
            )

        adapter = CompetitionActionAdapter(meta, spec, topo, rules_config=RulesConfig())
        entity = EntityActions(
            zone_continuous=np.full((V, 2), 0.8, dtype=np.float32),  # reheat open (+0.8)
            ahu_continuous=np.zeros((K, 3), dtype=np.float32),
            ahu_discrete=np.ones(K, dtype=np.int32),  # all AHUs ON
            hws_continuous=np.zeros(2, dtype=np.float32),
            hws_discrete=np.array([1], dtype=np.int32),  # HWS ON
        )

        # Case 1: Eco mode (now=0, soon=0), all zones warm & in band [290, 298] ->
        # T1-1 closes all reheat (-1.0), T1-2 turns HWS OFF (0), T1-3 turns all AHUs OFF (0).
        parsed_eco = _make_parsed(
            temps=np.full(V, 294.0),
            heat_sp=np.full(V, 290.0),
            cool_sp=np.full(V, 298.0),
            comfort_now=0.0,
            comfort_soon=0.0,
        )
        act_eco = adapter.assemble(entity, parsed_obs=parsed_eco)
        for z_idx, vav_id in enumerate(topo.vav_ids):
            r_idx = meta["zone_action_indices"][vav_id][REHEAT_FIELD]
            self.assertAlmostEqual(float(act_eco["continuous_action"][r_idx]), -1.0, places=5)
        self.assertTrue(np.all(act_eco["discrete_action"] == 0))

        # Case 2: Pre-conditioning (now=0, soon=1) -> T1-3 does NOT force AHUs OFF.
        parsed_pre = _make_parsed(
            temps=np.full(V, 294.0),
            heat_sp=np.full(V, 290.0),
            cool_sp=np.full(V, 298.0),
            comfort_now=0.0,
            comfort_soon=1.0,
        )
        act_pre = adapter.assemble(entity, parsed_obs=parsed_pre)
        self.assertTrue(np.all(act_pre["discrete_action"][:K] == 1))
        self.assertEqual(int(act_pre["discrete_action"][-1]), 0)  # HWS still OFF via T1-1 + T1-2

        # Case 3: Master switch disabled -> raw actions pass through unchanged.
        adapter_off = CompetitionActionAdapter(
            meta, spec, topo, rules_config=RulesConfig(enable_tier1_interlocks=False)
        )
        act_off = adapter_off.assemble(entity, parsed_obs=parsed_eco)
        self.assertTrue(np.all(act_off["discrete_action"] == 1))

    def test_disassemble_roundtrip_and_pid_plus_bc_pretrain(self) -> None:
        import tempfile
        from proposal_model.config import BCConfig, HVACGraceConfig, ModelConfig, PPOConfig
        from proposal_model.models.hvac_grace import HVACGraceModel
        from proposal_model.rl.bc import run_pid_plus_bc

        # 1. Verify exact assemble <-> disassemble roundtrip on real building metadata
        _, meta, spec = self.scenarios[0]
        topo = extract_static_topology(meta, GraphConfig())
        adapter = CompetitionActionAdapter(meta, spec, topo)
        rng = np.random.default_rng(123)
        orig = EntityActions(
            zone_continuous=rng.uniform(-0.9, 0.9, size=(topo.num_zones, 2)).astype(np.float32),
            ahu_continuous=rng.uniform(-0.9, 0.9, size=(topo.num_ahus, 3)).astype(np.float32),
            ahu_discrete=rng.integers(0, 2, size=(topo.num_ahus,), dtype=np.int32),
            hws_continuous=rng.uniform(-0.9, 0.9, size=(2,)).astype(np.float32),
            hws_discrete=np.array([1], dtype=np.int32),
        )
        flat = adapter.assemble(orig)
        recovered = adapter.disassemble(flat)
        np.testing.assert_allclose(recovered.zone_continuous, orig.zone_continuous, atol=1e-5)
        np.testing.assert_allclose(recovered.ahu_continuous, orig.ahu_continuous, atol=1e-5)
        np.testing.assert_array_equal(recovered.ahu_discrete, orig.ahu_discrete)
        np.testing.assert_allclose(recovered.hws_continuous, orig.hws_continuous, atol=1e-5)
        np.testing.assert_array_equal(recovered.hws_discrete, orig.hws_discrete)

        # 2. Verify end-to-end PID+ Behavior Cloning warm-start + checkpoint save + post_bc_log_std
        cfg = HVACGraceConfig(
            graph=GraphConfig(),
            model=ModelConfig(
                hidden_dim=16,
                encoder_hidden_dim=16,
                msg_hidden_dim=16,
                update_hidden_dim=16,
                critic_hidden_dim=16,
            ),
            ppo=PPOConfig(seq_len=4, chunks_per_minibatch=2, device="cpu"),
            bc=BCConfig(
                enable_bc_pretrain=True,
                steps_per_scenario=8,
                epochs=2,
                learning_rate=1e-3,
                post_bc_log_std=-1.0,
                save_bc_checkpoint=True,
            ),
        )
        model = HVACGraceModel.from_config(cfg)
        with tempfile.TemporaryDirectory() as tmpdir:
            summary = run_pid_plus_bc(
                model=model,
                scenario_dirs=[SCENARIO_B1],
                config=cfg,
                device="cpu",
                checkpoint_dir=Path(tmpdir),
                verbose=False,
            )
            self.assertEqual(summary["epochs"], 2)
            self.assertTrue(np.isfinite(summary["history"][-1]["total_loss"]))
            self.assertTrue((Path(tmpdir) / "hvac_grace_bc.pt").exists())
            self.assertTrue((Path(tmpdir) / "hvac_grace_bc_config.json").exists())
            assert model.zone_policy_head.log_std_head is not None
            self.assertTrue(
                torch.allclose(
                    model.zone_policy_head.log_std_head.bias,
                    torch.full_like(model.zone_policy_head.log_std_head.bias, -1.0),
                )
            )

    def test_disjoint_batched_evaluate_matches_sequential_exact(self) -> None:
        from proposal_model.config import GraphConfig, ModelConfig
        from proposal_model.graph.builder import BuildingGraphBuilder
        from proposal_model.models.hvac_grace import HVACGraceModel

        # Mix two DIFFERENT buildings (building_train_1 and building_train_8) in one disjoint batch
        gcfg = GraphConfig()
        mcfg = ModelConfig(
            hidden_dim=16,
            encoder_hidden_dim=16,
            msg_hidden_dim=16,
            update_hidden_dim=16,
            critic_hidden_dim=16,
        )
        model = HVACGraceModel(gcfg, mcfg)
        model.eval()

        builders = [BuildingGraphBuilder(meta, gcfg) for _, meta, _ in self.scenarios]
        T = 5
        T_bi = 2
        chunk_graphs = []
        chunk_bi_graphs = []
        chunk_nf_t = []
        chunk_bi_nf_t = []
        chunk_actions = []
        chunk_dones = [[False, True, False, False, False], [False, False, False, True, False]]
        chunk_bi_dones = [[False, False], [True, False]]
        chunk_h0 = []

        torch.manual_seed(123)
        for b_idx, builder in enumerate(builders):
            obs = np.random.default_rng(b_idx).normal(
                0.0, 0.5, size=(builder.obs_adapter.expected_obs_dim,)
            ).astype(np.float32)
            h0 = {
                nt: torch.randn_like(h)
                for nt, h in model.init_hidden(builder.topology.num_nodes_by_type).items()
            }
            chunk_h0.append(h0)
            bi_g, bi_nf = [], []
            for _ in range(T_bi):
                g = builder.build(obs)
                bi_g.append(g)
                bi_nf.append(g.node_features)
            chunk_bi_graphs.append(bi_g)
            chunk_bi_nf_t.append(bi_nf)

            gs, nfs, acts = [], [], []
            h_cur = h0
            with torch.no_grad():
                for _ in range(T):
                    g = builder.build(obs)
                    s, _, _, _, h_cur = model.act(g, h_cur, deterministic=False, topology=builder.topology)
                    gs.append(g)
                    nfs.append(g.node_features)
                    acts.append(s)
            chunk_graphs.append(gs)
            chunk_nf_t.append(nfs)
            chunk_actions.append(acts)

        # Sequential reference (fixed seed for MC entropy)
        model.train()
        model.zero_grad()
        seq_lps, seq_vals = [], []
        for b_idx, builder in enumerate(builders):
            lp, _, val = model.evaluate_sequence(
                graphs=chunk_graphs[b_idx],
                actions=chunk_actions[b_idx],
                dones=chunk_dones[b_idx],
                initial_hidden=chunk_h0[b_idx],
                topology=builder.topology,
                burn_in_graphs=chunk_bi_graphs[b_idx],
                burn_in_dones=chunk_bi_dones[b_idx],
            )
            seq_lps.append(lp)
            seq_vals.append(val)
        seq_lp_t = torch.stack(seq_lps, dim=0)
        seq_val_t = torch.stack(seq_vals, dim=0)
        (seq_lp_t.sum() + seq_val_t.sum()).backward()
        seq_grads = {
            k: p.grad.detach().clone()
            for k, p in model.named_parameters()
            if p.grad is not None
        }

        # Disjoint-batched evaluation
        model.zero_grad()
        bat_lp_t, _, bat_val_t = model.evaluate_sequences_batched(
            chunk_node_features=chunk_nf_t,
            chunk_edge_indices=[b.static_edge_index for b in builders],
            chunk_edge_attrs=[b.static_edge_attr for b in builders],
            chunk_num_nodes=[b.topology.num_nodes_by_type for b in builders],
            chunk_actions=chunk_actions,
            chunk_dones=chunk_dones,
            chunk_initial_hiddens=chunk_h0,
            chunk_topologies=[b.topology for b in builders],
            chunk_burn_in_node_features=chunk_bi_nf_t,
            chunk_burn_in_dones=chunk_bi_dones,
        )
        (bat_lp_t.sum() + bat_val_t.sum()).backward()

        self.assertTrue(
            torch.allclose(seq_lp_t, bat_lp_t, atol=1e-4, rtol=1e-4),
            f"log_prob mismatch max={(seq_lp_t - bat_lp_t).abs().max().item()}",
        )
        self.assertTrue(
            torch.allclose(seq_val_t, bat_val_t, atol=1e-4, rtol=1e-4),
            f"value mismatch max={(seq_val_t - bat_val_t).abs().max().item()}",
        )
        for name, p in model.named_parameters():
            if name in seq_grads:
                assert p.grad is not None
                self.assertTrue(
                    torch.allclose(seq_grads[name], p.grad, atol=1e-4, rtol=1e-4),
                    f"grad mismatch on {name}: max={(seq_grads[name] - p.grad).abs().max().item()}",
                )


if __name__ == "__main__":
    unittest.main()
