#!/usr/bin/env python3
"""Evaluate a trained (or freshly initialized) HVAC-GRACE checkpoint on real scenarios.

Uses the official `smart_buildings.evaluate.evaluate_policy_for_config` runner and
`SimulationTracker` so saved results (`summary.json`, CSVs, plots) match the official
competition scoring format (`score_leaderboard.py`).

Examples:
    # Evaluate trained checkpoint on two distinct building topologies (1-day smoke test)
    python -m proposal_model.evaluate \
        --checkpoint proposal_model/checkpoints/hvac_grace_latest.pt \
        --buildings building_train_1 building_train_8 \
        --weathers fairbanks_1 atlanta_1 \
        --steps 288

    # Full 30-day (8,640-step) evaluation across all 30 competition scenarios
    python -m proposal_model.evaluate \
        --checkpoint proposal_model/checkpoints/hvac_grace_best.pt \
        --steps 8640
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from proposal_model.policy import HVACGracePolicy
from smart_buildings.evaluate import (
    DEFAULT_RESULTS_DIR,
    DEFAULT_SCENARIOS_DIR,
    evaluate_policy_for_config,
    resolve_config_dirs,
    write_comparison_json,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate HVAC-GRACE policy on Smart Buildings scenarios."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to saved HVAC-GRACE checkpoint (.pt). If omitted, auto-discovers or uses random init.",
    )
    parser.add_argument(
        "--scenarios-dir",
        type=Path,
        default=DEFAULT_SCENARIOS_DIR,
        help="Directory containing generated scenarios.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory where evaluation summaries and charts are written.",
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
        "--steps",
        type=int,
        default=8640,
        help="Number of simulation steps per scenario (full episode = 8640).",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample stochastically instead of deterministic mode during evaluation.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["auto", "cpu", "cuda"],
        help="Inference device (default: cpu).",
    )
    parser.add_argument(
        "--no-auto-checkpoint",
        action="store_true",
        help="Do not auto-load default checkpoint if --checkpoint is omitted.",
    )
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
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

    policy_factory = HVACGracePolicy.make_policy_factory(
        checkpoint_path=args.checkpoint,
        deterministic=not args.stochastic,
        device=args.device,
        auto_load_checkpoint=not args.no_auto_checkpoint,
    )

    results: dict[str, Any] = {}
    mean_rewards: list[float] = []

    for scen_dir in scenario_dirs:
        scen_key = f"{scen_dir.parent.name}/{scen_dir.name}"
        scen_results_dir = args.results_dir / scen_dir.parent.name / scen_dir.name
        scen_results_dir.mkdir(parents=True, exist_ok=True)
        print(f"\nEvaluating HVAC-GRACE on {scen_key} ({args.steps} steps)...")
        summary = evaluate_policy_for_config(
            scenario_results_dir=scen_results_dir,
            input_dir=scen_dir,
            policy_key="hvac_grace",
            policy_class=policy_factory,
            num_steps=args.steps,
            save_video=False,
        )
        write_comparison_json(scen_results_dir, {"hvac_grace": summary})
        results[scen_key] = summary
        mean_rewards.append(float(summary["avg_reward"]))
        print(
            f"  total_reward={summary['total_reward']:.2f} | "
            f"avg_reward={summary['avg_reward']:.4f} | "
            f"AHUs={summary['num_ahus']} | zones={summary['num_zone_temp_features']} | "
            f"sec/step={summary['seconds_per_step']:.4f}"
        )

    mae_zero = float(np.mean(np.abs(mean_rewards))) if mean_rewards else 0.0
    print("\n" + "=" * 70)
    print(
        f"Evaluated {len(results)} scenario(s) at {args.steps} steps | "
        f"Mean |avg_reward| (lower is better) = {mae_zero:.4f}"
    )
    print("=" * 70)
    return {"scenarios": results, "mae_against_zero": mae_zero}


if __name__ == "__main__":
    main()
