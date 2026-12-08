"""End-to-end simulator integration, transferability, and training smoke tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from proposal_model.config import GraphConfig, HVACGraceConfig, ModelConfig, PPOConfig
from proposal_model.policy import HVACGracePolicy
from proposal_model.rl.trainer import HVACGraceTrainer, load_checkpoint
from smart_buildings.evaluate import (
    create_building_meta_data,
    load_hybrid_environment,
    validate_action,
)

SCENARIO_B1 = Path("smart_buildings/training_scenarios/building_train_1/fairbanks_1")
SCENARIO_B8 = Path("smart_buildings/training_scenarios/building_train_8/atlanta_1")


class TestSimulatorPolicyIntegration(unittest.TestCase):
    def test_multi_building_zero_shot_rollout_and_checkpoint_reload(self) -> None:
        """Train briefly on 2 distinct buildings, save checkpoint, reload, and roll out on both."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_dir = Path(tmpdir) / "checkpoints"
            cfg = HVACGraceConfig(
                graph=GraphConfig(),
                model=ModelConfig(hidden_dim=64, num_mp_layers=2),
                ppo=PPOConfig(
                    learning_rate=3e-4,
                    total_timesteps=16,
                    rollout_steps=8,
                    max_episode_steps=16,
                    seq_len=4,
                    update_epochs=2,
                    chunks_per_minibatch=2,
                    device="cpu",
                    seed=7,
                ),
            )

            trainer = HVACGraceTrainer(
                scenario_dirs=[SCENARIO_B1, SCENARIO_B8],
                config=cfg,
                checkpoint_dir=ckpt_dir,
            )
            params_before = [p.detach().clone() for p in trainer.model.parameters()]
            summary = trainer.train(
                total_timesteps=16,
                scenarios_per_update=2,
                save_every_updates=1,
                verbose=False,
            )
            self.assertEqual(summary["global_step"], 16)
            ckpt_path = Path(summary["latest_checkpoint"])
            self.assertTrue(ckpt_path.exists())

            # Verify PPO actually updated model weights and all params remain finite
            changed = False
            for p_old, p_new in zip(params_before, trainer.model.parameters()):
                self.assertTrue(torch.all(torch.isfinite(p_new)))
                if not torch.allclose(p_old, p_new):
                    changed = True
            self.assertTrue(changed, "Expected PPO update to modify model parameters.")

            # Reload checkpoint offline and verify zero-shot transfer across BOTH buildings
            loaded_model, loaded_cfg, _ = load_checkpoint(ckpt_path, device="cpu")
            self.assertEqual(loaded_cfg.model.hidden_dim, 64)
            self.assertEqual(loaded_cfg.model.num_mp_layers, 2)

            for scen_dir in (SCENARIO_B1, SCENARIO_B8):
                env = load_hybrid_environment(scen_dir / "config.gin")
                env.metrics_path = None
                env._occupancy_normalization_constant = 125.0
                meta = create_building_meta_data(env, scen_dir)
                spec = env.action_spec()

                policy_a = HVACGracePolicy(
                    meta,
                    spec,
                    checkpoint_path=ckpt_path,
                    deterministic=True,
                    device="cpu",
                )
                policy_b = HVACGracePolicy(
                    meta,
                    spec,
                    model=loaded_model,
                    config=loaded_cfg,
                    deterministic=True,
                    device="cpu",
                )

                obs, _ = env.reset()
                prev_h_norm = 0.0
                for step in range(5):
                    act_a = policy_a.get_action(obs)
                    act_b = policy_b.get_action(obs)
                    # Identical deterministic output from checkpoint reload
                    self.assertTrue(
                        np.allclose(act_a["continuous_action"], act_b["continuous_action"], atol=1e-6)
                    )
                    self.assertTrue(
                        np.array_equal(act_a["discrete_action"], act_b["discrete_action"])
                    )
                    # Validate with official simulator validator and step real env
                    validated = validate_action(act_a, spec)
                    obs, reward, terminated, truncated, _ = env.step(validated)
                    self.assertTrue(np.isfinite(reward))
                    cur_h_norm = float(
                        policy_a.hidden_state["conditioned_zone"].norm().item()
                    )
                    if step == 0:
                        self.assertGreater(cur_h_norm, 0.0)
                    else:
                        self.assertNotAlmostEqual(cur_h_norm, prev_h_norm, places=6)
                    prev_h_norm = cur_h_norm
                    if terminated or truncated:
                        break


if __name__ == "__main__":
    unittest.main()
