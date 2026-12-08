"""Unit and simulator tests for heterogeneous graph construction and feature extraction."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from proposal_model.config import GraphConfig, HVACGraceConfig
from proposal_model.graph.builder import BuildingGraphBuilder
from proposal_model.graph.schema import (
    EDGE_AHU_SERVES_ZONE,
    EDGE_HWS_HEATS_ZONE,
    EDGE_OUTDOOR_C,
    EDGE_OUTDOOR_U,
    EDGE_THERMAL_C_C,
    EDGE_THERMAL_C_U,
    EDGE_THERMAL_U_C,
    EDGE_ZONE_HEATED_BY_HWS,
    EDGE_ZONE_SERVED_BY_AHU,
    NODE_AHU,
    NODE_CONDITIONED_ZONE,
    NODE_HWS,
    NODE_OUTDOOR,
    NODE_UNCONDITIONED_ZONE,
    self_loop_edge_type,
)
from proposal_model.models.hvac_grace import HVACGraceModel
from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment

SCENARIO_B1 = Path("smart_buildings/training_scenarios/building_train_1/fairbanks_1")
SCENARIO_B8 = Path("smart_buildings/training_scenarios/building_train_8/atlanta_1")


class TestGraphConstruction(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.env1 = load_hybrid_environment(SCENARIO_B1 / "config.gin")
        cls.env1.metrics_path = None
        cls.env1._occupancy_normalization_constant = 125.0
        cls.meta1 = create_building_meta_data(cls.env1, SCENARIO_B1)
        cls.obs1, _ = cls.env1.reset()

        cls.env8 = load_hybrid_environment(SCENARIO_B8 / "config.gin")
        cls.env8.metrics_path = None
        cls.env8._occupancy_normalization_constant = 125.0
        cls.meta8 = create_building_meta_data(cls.env8, SCENARIO_B8)
        cls.obs8, _ = cls.env8.reset()

    def test_topology_and_edges_valid_on_real_buildings(self) -> None:
        cfg = GraphConfig()
        b1 = BuildingGraphBuilder(self.meta1, graph_config=cfg)
        b8 = BuildingGraphBuilder(self.meta8, graph_config=cfg)

        # Building 1: 39 zones, 4 AHUs; Building 8: 30 zones, 3 AHUs.
        self.assertEqual(b1.topology.num_zones, 39)
        self.assertEqual(b1.topology.num_ahus, 4)
        self.assertEqual(b8.topology.num_zones, 30)
        self.assertEqual(b8.topology.num_ahus, 3)

        for builder, obs in [(b1, self.obs1), (b8, self.obs8)]:
            graph = builder.build(obs)

            # Check node feature tensors exist and have finite values
            for nt, feat in graph.node_features.items():
                self.assertEqual(feat.shape[0], graph.num_nodes[nt])
                self.assertTrue(np.all(np.isfinite(feat.numpy())))

            # Verify every edge index is strictly within bounds of src/dst node counts
            for et, eidx in graph.edge_index.items():
                src_t, _rel, dst_t = et
                self.assertEqual(eidx.shape[0], 2)
                if eidx.shape[1] > 0:
                    self.assertGreaterEqual(int(eidx[0].min()), 0)
                    self.assertLess(int(eidx[0].max()), graph.num_nodes[src_t])
                    self.assertGreaterEqual(int(eidx[1].min()), 0)
                    self.assertLess(int(eidx[1].max()), graph.num_nodes[dst_t])

            # Self-loops exist for every active node type
            for nt in (NODE_CONDITIONED_ZONE, NODE_OUTDOOR, NODE_AHU, NODE_HWS):
                sl = graph.edge_index[self_loop_edge_type(nt)]
                self.assertEqual(sl.shape[1], graph.num_nodes[nt])

            # Shared-wall thermal adjacency was deterministically extracted from zone_map
            self.assertGreater(graph.edge_index[EDGE_THERMAL_C_C].shape[1], 0)
            # Unidirectional Outdoor -> Zone edges only (no Zone -> Outdoor edge)
            self.assertGreater(graph.edge_index[EDGE_OUTDOOR_C].shape[1], 0)
            for et in graph.edge_index:
                if et[2] == NODE_OUTDOOR:
                    self.assertEqual(et[0], NODE_OUTDOOR)  # only self-loop may enter outdoor

            # AHU <-> Zone edges match exact number of assigned zones
            self.assertEqual(
                graph.edge_index[EDGE_AHU_SERVES_ZONE].shape[1], builder.topology.num_zones
            )
            self.assertEqual(
                graph.edge_index[EDGE_ZONE_SERVED_BY_AHU].shape[1], builder.topology.num_zones
            )

    def test_entity_feature_alignment(self) -> None:
        builder = BuildingGraphBuilder(self.meta8, graph_config=GraphConfig())
        g_base = builder.build(self.obs8)

        # Perturb VAV_5 zone air temperature sensor ONLY -> only room_5 node should change
        obs_mod = self.obs8.copy()
        vav5_field = "VAV_5_zone_air_temperature_sensor"
        idx_vav5 = self.meta8["observation_field_names"].index(vav5_field)
        obs_mod[idx_vav5] += 1.5
        g_mod = builder.build(obs_mod)

        target_zone_idx = builder.topology.vav_ids.index("VAV_5")
        diff_zones = (
            g_mod.node_features[NODE_CONDITIONED_ZONE]
            - g_base.node_features[NODE_CONDITIONED_ZONE]
        ).abs().sum(dim=-1)
        for i in range(builder.topology.num_zones):
            if i == target_zone_idx:
                self.assertGreater(float(diff_zones[i]), 0.1)
            else:
                self.assertAlmostEqual(float(diff_zones[i]), 0.0, places=6)

        # Perturb ahs_ahu_2 static pressure sensor ONLY -> only ahu_2 node should change
        obs_mod2 = self.obs8.copy()
        ahu2_field = "ahs_ahu_2_supply_air_static_pressure_sensor"
        idx_ahu2 = self.meta8["observation_field_names"].index(ahu2_field)
        obs_mod2[idx_ahu2] += 500.0
        g_mod2 = builder.build(obs_mod2)

        target_ahu_idx = builder.topology.ahu_ids.index("ahu_2")
        diff_ahus = (
            g_mod2.node_features[NODE_AHU] - g_base.node_features[NODE_AHU]
        ).abs().sum(dim=-1)
        for i in range(builder.topology.num_ahus):
            if i == target_ahu_idx:
                self.assertGreater(float(diff_ahus[i]), 0.1)
            else:
                self.assertAlmostEqual(float(diff_ahus[i]), 0.0, places=6)

    def test_variable_building_sizes_same_model_parameters(self) -> None:
        cfg = HVACGraceConfig()
        model = HVACGraceModel.from_config(cfg)
        param_count_before = sum(p.numel() for p in model.parameters())

        b1 = BuildingGraphBuilder(self.meta1, graph_config=cfg.graph)
        b8 = BuildingGraphBuilder(self.meta8, graph_config=cfg.graph)

        g1 = b1.build(self.obs1)
        g8 = b8.build(self.obs8)
        self.assertNotEqual(
            g1.num_nodes[NODE_CONDITIONED_ZONE], g8.num_nodes[NODE_CONDITIONED_ZONE]
        )

        d1, v1, h1 = model.forward_step(g1)
        d8, v8, h8 = model.forward_step(g8)

        self.assertEqual(h1[NODE_CONDITIONED_ZONE].shape, (39, cfg.model.hidden_dim))
        self.assertEqual(h8[NODE_CONDITIONED_ZONE].shape, (30, cfg.model.hidden_dim))
        self.assertEqual(d1.outputs.zone_mu.shape, (39, 2))
        self.assertEqual(d8.outputs.zone_mu.shape, (30, 2))
        self.assertEqual(d1.outputs.ahu_mu.shape, (4, 3))
        self.assertEqual(d8.outputs.ahu_mu.shape, (3, 3))
        self.assertEqual(v1.shape, ())
        self.assertEqual(v8.shape, ())

        param_count_after = sum(p.numel() for p in model.parameters())
        self.assertEqual(param_count_before, param_count_after)

    def test_weighted_thermal_edge_attribute_switches(self) -> None:
        # 1. Default unweighted mode: edge_attr is empty
        unweighted_cfg = GraphConfig(use_weighted_thermal_edges=False)
        b_unw = BuildingGraphBuilder(self.meta8, graph_config=unweighted_cfg)
        g_unw = b_unw.build(self.obs8)
        self.assertEqual(g_unw.edge_attr, {})

        # 2. All 3 geometric attributes enabled
        full_cfg = GraphConfig(
            use_weighted_thermal_edges=True,
            include_shared_wall_length=True,
            include_doorway_opening=True,
            include_exterior_wall_length=True,
        )
        b_full = BuildingGraphBuilder(self.meta8, graph_config=full_cfg)
        g_full = b_full.build(self.obs8)
        e_th = g_full.edge_index[EDGE_THERMAL_C_C].shape[1]
        e_out = g_full.edge_index[EDGE_OUTDOOR_C].shape[1]
        self.assertEqual(g_full.edge_attr[EDGE_THERMAL_C_C].shape, (e_th, 2))
        self.assertEqual(g_full.edge_attr[EDGE_OUTDOOR_C].shape, (e_out, 1))
        self.assertTrue(np.all(np.isfinite(g_full.edge_attr[EDGE_THERMAL_C_C].numpy())))
        self.assertTrue(np.all(np.isfinite(g_full.edge_attr[EDGE_OUTDOOR_C].numpy())))
        # Building 8 has doorways between rooms (floor_plan != zone_map)
        self.assertGreater(float(g_full.edge_attr[EDGE_THERMAL_C_C][:, 1].sum()), 0.0)
        self.assertGreater(float(g_full.edge_attr[EDGE_OUTDOOR_C].min()), 0.0)

        # Forward + backward pass through weighted model on both buildings (variable sizes)
        model = HVACGraceModel(graph_config=full_cfg)
        b1_full = BuildingGraphBuilder(self.meta1, graph_config=full_cfg)
        g1_full = b1_full.build(self.obs1)
        dist1, val1, _ = model.forward_step(g1_full)
        dist8, val8, _ = model.forward_step(g_full)
        (val1 + val8 + dist1.outputs.zone_mu.mean() + dist8.outputs.zone_mu.mean()).backward()
        self.assertEqual(dist1.outputs.zone_mu.shape, (39, 2))
        self.assertEqual(dist8.outputs.zone_mu.shape, (30, 2))

        # 3. Individual attribute subsets
        subset_cases = [
            (True, False, False, 1, None),
            (False, True, False, 1, None),
            (False, False, True, None, 1),
        ]
        for sw, dr, ex, exp_th_dim, exp_out_dim in subset_cases:
            scfg = GraphConfig(
                use_weighted_thermal_edges=True,
                include_shared_wall_length=sw,
                include_doorway_opening=dr,
                include_exterior_wall_length=ex,
            )
            sb = BuildingGraphBuilder(self.meta8, graph_config=scfg)
            sg = sb.build(self.obs8)
            if exp_th_dim is None:
                self.assertNotIn(EDGE_THERMAL_C_C, sg.edge_attr)
            else:
                self.assertEqual(
                    sg.edge_attr[EDGE_THERMAL_C_C].shape,
                    (sg.edge_index[EDGE_THERMAL_C_C].shape[1], exp_th_dim),
                )
            if exp_out_dim is None:
                self.assertNotIn(EDGE_OUTDOOR_C, sg.edge_attr)
            else:
                self.assertEqual(
                    sg.edge_attr[EDGE_OUTDOOR_C].shape,
                    (sg.edge_index[EDGE_OUTDOOR_C].shape[1], exp_out_dim),
                )
            smodel = HVACGraceModel(graph_config=scfg)
            _, sval, _ = smodel.forward_step(sg)
            self.assertTrue(np.isfinite(float(sval.item())))

    def test_zone_partitioning_and_unidirectional_equipment_switches(self) -> None:
        # 1. Zone partitioning: remove VAV_1 and VAV_2 from zone_action_indices
        meta_mixed = dict(self.meta8)
        meta_mixed["zone_action_indices"] = {
            k: v
            for k, v in self.meta8["zone_action_indices"].items()
            if k not in ("VAV_1", "VAV_2")
        }
        part_cfg = GraphConfig(
            include_unconditioned_type=True,
            partition_unconditioned_zones=True,
            use_weighted_thermal_edges=True,
        )
        b_part = BuildingGraphBuilder(meta_mixed, graph_config=part_cfg)
        g_part = b_part.build(self.obs8)
        self.assertEqual(g_part.num_nodes[NODE_CONDITIONED_ZONE], 28)
        self.assertEqual(g_part.num_nodes[NODE_UNCONDITIONED_ZONE], 2)
        self.assertEqual(g_part.node_features[NODE_UNCONDITIONED_ZONE].shape, (2, 10))
        self.assertGreater(g_part.edge_index[EDGE_THERMAL_C_U].shape[1], 0)
        self.assertGreater(g_part.edge_index[EDGE_THERMAL_U_C].shape[1], 0)
        self.assertIn(EDGE_OUTDOOR_U, g_part.edge_index)
        part_model = HVACGraceModel(graph_config=part_cfg)
        dist_p, val_p, h_p = part_model.forward_step(g_part)
        self.assertEqual(dist_p.outputs.zone_mu.shape, (28, 2))
        self.assertEqual(h_p[NODE_UNCONDITIONED_ZONE].shape, (2, 64))
        self.assertTrue(np.isfinite(float(val_p.item())))

        # 2. Unidirectional equipment edges (top-down only)
        uni_cfg = GraphConfig(
            bidirectional_ahu_zone_edges=False,
            bidirectional_hws_zone_edges=False,
        )
        b_uni = BuildingGraphBuilder(self.meta8, graph_config=uni_cfg)
        g_uni = b_uni.build(self.obs8)
        self.assertIn(EDGE_AHU_SERVES_ZONE, g_uni.edge_index)
        self.assertNotIn(EDGE_ZONE_SERVED_BY_AHU, g_uni.edge_index)
        self.assertIn(EDGE_HWS_HEATS_ZONE, g_uni.edge_index)
        self.assertNotIn(EDGE_ZONE_HEATED_BY_HWS, g_uni.edge_index)
        uni_model = HVACGraceModel(graph_config=uni_cfg)
        _, val_u, _ = uni_model.forward_step(g_uni)
        self.assertTrue(np.isfinite(float(val_u.item())))


if __name__ == "__main__":
    unittest.main()
