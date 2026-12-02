"""Compare notebook controllers on the local Smart Buildings simulator.

Public Kaggle notebooks are loaded as source artifacts: only their imports,
helpers, and policy classes are executed.  Kaggle gateway/path setup cells are
deliberately skipped so the comparison uses this checkout's simulator.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
NOTEBOOK_POLICIES = {
    "rls": (
        ROOT / "results/public_kernels/neurips-smart-buildings-0-01002-bounded-rls/neurips-smart-buildings-0-01002-bounded-rls.ipynb",
        1,
        "ApexZeroRegretV28",
    ),
    "physics": (
        ROOT / "results/public_kernels/smart-buildings-apex-physics-mpc-0-01006/smart-buildings-apex-physics-mpc-0-01006.ipynb",
        2,
        "ApexPhysicsMPCv2Policy",
    ),
    "apex_v8": (
        ROOT / "results/public_kernels/smart-buildings-apex-sovereign-v8/smart-buildings-apex-sovereign-v8.ipynb",
        2,
        "ApexSovereignController",
    ),
    "storage340": (
        ROOT / "results/public_kernels/smart-buildings-hot-storage340-nov14/smart-buildings-hot-storage340-nov14.ipynb",
        2,
        "TightHotStorageReservePolicy",
    ),
}


def _load_notebook_policy(name: str):
    path, cell_index, class_name = NOTEBOOK_POLICIES[name]
    notebook = json.loads(path.read_text(encoding="utf-8"))
    source = "".join(notebook["cells"][cell_index]["source"])
    tree = ast.parse(source, filename=str(path))
    safe_nodes = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            safe_nodes.append(node)
        elif isinstance(node, ast.ImportFrom):
            if node.module != "kaggle_evaluation":
                safe_nodes.append(node)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            safe_nodes.append(node)
        elif isinstance(node, ast.ClassDef) and node.name != "SubmissionPolicy":
            safe_nodes.append(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            # Keep harmless numeric/module constants but omit Kaggle path and
            # gateway objects from the one-cell RLS notebook.
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = {target.id for target in targets if isinstance(target, ast.Name)}
            if not names.intersection({"candidates", "DATA_ROOT", "smart_buildings_inference_server"}):
                safe_nodes.append(node)
    module = ast.Module(body=safe_nodes, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {"__name__": f"benchmark_{name}"}
    exec(compile(module, str(path), "exec"), namespace)
    return namespace[class_name]


def _load_grace_policy():
    path = ROOT / "results/hvac_grace/optimized_pressure/bundle/transfer_policy.py"
    spec = importlib.util.spec_from_file_location("benchmark_grace", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TransferPolicy


def load_policy(name: str):
    if name == "grace":
        return _load_grace_policy()
    return _load_notebook_policy(name)


def run_one(job: tuple[str, str, int, int]) -> dict[str, object]:
    policy_name, scenario, steps, seed = job
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment

    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    path = ROOT / "smart_buildings/training_scenarios" / scenario / "config.gin"
    env = load_hybrid_environment(path)
    try:
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        metadata = create_building_meta_data(env, path.parent)
        policy = load_policy(policy_name)(metadata, env.action_spec())
        obs, _ = env.reset(seed=seed)
        rewards = []
        for _ in range(steps):
            obs, reward, terminated, truncated, _ = env.step(policy.get_action(obs))
            rewards.append(float(reward))
            if terminated or truncated:
                break
        result = {
            "policy": policy_name,
            "scenario": scenario,
            "steps": len(rewards),
            "score": abs(float(np.mean(rewards))),
        }
        print(json.dumps(result), flush=True)
        return result
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policies", nargs="+", default=["grace", "rls", "apex_v8"])
    parser.add_argument("--scenarios", nargs="+")
    parser.add_argument("--steps", type=int, default=2016, help="7 days at five-minute intervals")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path, default=ROOT / "results/controller_benchmark.json")
    args = parser.parse_args()

    unknown = set(args.policies) - ({"grace"} | set(NOTEBOOK_POLICIES))
    if unknown:
        parser.error(f"unknown policies: {sorted(unknown)}")
    scenarios = args.scenarios or sorted(
        str(path.parent.relative_to(ROOT / "smart_buildings/training_scenarios")).replace("\\", "/")
        for path in (ROOT / "smart_buildings/training_scenarios").glob("building_*/*/config.gin")
    )
    jobs = [(policy, scenario, args.steps, args.seed) for scenario in scenarios for policy in args.policies]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run_one, jobs))

    summary = {}
    for policy in args.policies:
        scores = [row["score"] for row in results if row["policy"] == policy]
        summary[policy] = {"mean": float(np.mean(scores)), "worst": float(np.max(scores)), "n": len(scores)}
    payload = {"steps": args.steps, "seed": args.seed, "summary": summary, "results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
