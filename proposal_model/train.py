#!/usr/bin/env python3
"""CLI training script for HVAC-GRACE on NeurIPS 2026 Smart Buildings scenarios.

Examples:
    # Fast multi-building smoke training run
    python -m proposal_model.train \
        --buildings building_train_1 building_train_8 \
        --total-timesteps 128 --rollout-steps 64 --seq-len 16 --scenarios-per-update 2

    # Full paper-default 50,000-step multi-building PPO training run
    python -m proposal_model.train \
        --total-timesteps 50000 --rollout-steps 288 --seq-len 32 --scenarios-per-update 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from proposal_model.config import GraphConfig, HVACGraceConfig, ModelConfig, PPOConfig
from proposal_model.rl.trainer import HVACGraceTrainer
from smart_buildings.evaluate import DEFAULT_SCENARIOS_DIR, resolve_config_dirs


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train HVAC-GRACE with Recurrent PPO on Smart Buildings scenarios."
    )
    parser.add_argument(
        "--scenarios-dir",
        type=Path,
        default=DEFAULT_SCENARIOS_DIR,
        help="Directory containing generated training scenarios.",
    )
    parser.add_argument(
        "--buildings",
        nargs="+",
        default=None,
        help="Optional building filter (e.g. building_train_1 building_train_8).",
    )
    parser.add_argument(
        "--weathers",
        nargs="+",
        default=None,
        help="Optional weather strip filter (e.g. fairbanks_1 atlanta_1).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("proposal_model/checkpoints"),
        help="Output directory for checkpoints and training history.",
    )
    parser.add_argument(
        "--checkpoint-name",
        type=str,
        default="hvac_grace_latest.pt",
        help="Filename for latest checkpoint inside checkpoint-dir.",
    )
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="Optional saved .pt checkpoint to initialize model weights (e.g. hvac_grace_bc.pt).",
    )

    # Model hyperparameters (None = inherit from proposal_model/config.py)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--num-mp-layers", type=int, default=None)
    parser.add_argument(
        "--aggregation",
        type=str,
        default=None,
        choices=["mean", "sum", "max", "gat"],
    )
    parser.add_argument(
        "--critic-pooling",
        type=str,
        default=None,
        choices=["mean", "sum", "mean_max", "attention"],
    )

    # PPO hyperparameters (None = inherit from proposal_model/config.py)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--rollout-steps", type=int, default=None)
    parser.add_argument("--max-episode-steps", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--update-epochs", type=int, default=None)
    parser.add_argument("--chunks-per-minibatch", type=int, default=None)
    parser.add_argument("--scenarios-per-update", type=int, default=2)
    parser.add_argument("--ent-coef", type=float, default=None)
    parser.add_argument("--vf-coef", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--device", type=str, default=None, choices=["auto", "cpu", "cuda"]
    )
    parser.add_argument("--save-every", type=int, default=5)
    return parser


def main(argv: list[str] | None = None) -> dict:
    args = build_arg_parser().parse_args(argv)
    scenario_dirs = resolve_config_dirs(
        scenarios_dir=args.scenarios_dir,
        buildings=args.buildings,
        weathers=args.weathers,
        generate_scenarios=False,
    )
    if not scenario_dirs:
        raise FileNotFoundError(
            f"No scenarios matched under {args.scenarios_dir} "
            f"(buildings={args.buildings}, weathers={args.weathers})."
        )

    # Start from config.py defaults; only override fields explicitly passed on CLI.
    model_cfg = ModelConfig()
    if args.hidden_dim is not None:
        model_cfg.hidden_dim = args.hidden_dim
        model_cfg.encoder_hidden_dim = args.hidden_dim
        model_cfg.msg_hidden_dim = args.hidden_dim
        model_cfg.update_hidden_dim = args.hidden_dim
        model_cfg.critic_hidden_dim = args.hidden_dim
    if args.num_mp_layers is not None:
        model_cfg.num_mp_layers = args.num_mp_layers
    if args.aggregation is not None:
        model_cfg.aggregation = args.aggregation
    if args.critic_pooling is not None:
        model_cfg.critic_pooling = args.critic_pooling

    ppo_cfg = PPOConfig()
    if args.lr is not None:
        ppo_cfg.learning_rate = args.lr
    if args.total_timesteps is not None:
        ppo_cfg.total_timesteps = args.total_timesteps
    if args.rollout_steps is not None:
        ppo_cfg.rollout_steps = args.rollout_steps
    if args.max_episode_steps is not None:
        ppo_cfg.max_episode_steps = args.max_episode_steps
    if args.seq_len is not None:
        ppo_cfg.seq_len = args.seq_len
    if args.update_epochs is not None:
        ppo_cfg.update_epochs = args.update_epochs
    if args.chunks_per_minibatch is not None:
        ppo_cfg.chunks_per_minibatch = args.chunks_per_minibatch
    if args.ent_coef is not None:
        ppo_cfg.ent_coef = args.ent_coef
    if args.vf_coef is not None:
        ppo_cfg.vf_coef = args.vf_coef
    if args.seed is not None:
        ppo_cfg.seed = args.seed
    if args.device is not None:
        ppo_cfg.device = args.device

    config = HVACGraceConfig(
        graph=GraphConfig(),
        model=model_cfg,
        ppo=ppo_cfg,
    )

    print(f"Training HVAC-GRACE on {len(scenario_dirs)} scenario(s):")
    for sd in scenario_dirs:
        print(f"  - {sd.parent.name}/{sd.name}")

    trainer = HVACGraceTrainer(
        scenario_dirs=scenario_dirs,
        config=config,
        checkpoint_dir=args.checkpoint_dir,
        init_checkpoint=args.init_checkpoint,
    )
    summary = trainer.train(
        total_timesteps=config.ppo.total_timesteps,
        scenarios_per_update=args.scenarios_per_update,
        checkpoint_name=args.checkpoint_name,
        save_every_updates=args.save_every,
        verbose=True,
    )

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    history_path = args.checkpoint_dir / "train_history.json"
    with open(history_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved checkpoints to {args.checkpoint_dir} and history to {history_path}")
    return summary


if __name__ == "__main__":
    main()
