"""Multi-building / multi-scenario Recurrent PPO trainer and checkpoint utilities.

Connects the actual NeurIPS 2026 Smart Buildings simulator (`HybridActionEnvironment`)
to the complete HVAC-GRACE pipeline:
    simulator obs -> BuildingGraphBuilder -> InputMLPs -> GraphGRUCell
    -> Hybrid Policy Heads -> CompetitionActionAdapter -> env.step(action)
    -> authoritative simulator reward -> MultiTopologyRolloutBuffer
    -> RecurrentPPOUpdater -> Checkpoint saving.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import random
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from proposal_model.competition.action_adapter import CompetitionActionAdapter
from proposal_model.config import HVACGraceConfig
from proposal_model.graph.builder import BuildingGraphBuilder
from proposal_model.rl.buffer import MultiTopologyRolloutBuffer, RolloutTrajectory
from proposal_model.rl.ppo import RecurrentPPOUpdater

if TYPE_CHECKING:
    from proposal_model.models.hvac_grace import HVACGraceModel


def resolve_device(device_str: str = "auto") -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def save_checkpoint(
    path: Path | str,
    model: HVACGraceModel,
    config: HVACGraceConfig,
    optimizer: torch.optim.Optimizer | None = None,
    global_step: int = 0,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Serialize model weights, full HVACGraceConfig, and training state."""
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format_version": 1,
        "config": config.to_dict(),
        "model_state_dict": model.state_dict(),
        "global_step": int(global_step),
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if extra is not None:
        payload["extra"] = extra
    torch.save(payload, ckpt_path)

    # Also write a human-readable JSON sidecar with the exact config & metadata.
    sidecar_path = ckpt_path.parent / f"{ckpt_path.stem}_config.json"
    sidecar_payload: dict[str, Any] = {
        "format_version": 1,
        "checkpoint": ckpt_path.name,
        "global_step": int(global_step),
        "config": config.to_dict(),
    }
    if extra is not None:
        sidecar_payload["extra"] = extra
    with open(sidecar_path, "w") as f:
        json.dump(sidecar_payload, f, indent=2)

    return ckpt_path


def load_checkpoint(
    path: Path | str,
    device: torch.device | str = "cpu",
) -> tuple[HVACGraceModel, HVACGraceConfig, dict[str, Any]]:
    """Load an HVAC-GRACE checkpoint offline (weights + config, no internet required)."""
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = HVACGraceConfig.from_dict(payload["config"])
    from proposal_model.models.hvac_grace import HVACGraceModel

    model = HVACGraceModel.from_config(config).to(device)
    model.load_state_dict(payload["model_state_dict"])
    return model, config, payload


class _ScenarioRuntime:
    """Cached simulator environment + static graph/action adapters for one scenario."""

    def __init__(
        self,
        scenario_dir: Path,
        config: HVACGraceConfig,
        device: torch.device,
    ) -> None:
        # Lazy import simulator helpers so unit tests on pure model/graph modules
        # do not pay simulator/gin import overhead unless needed.
        from smart_buildings.evaluate import (
            create_building_meta_data,
            load_hybrid_environment,
        )

        self.scenario_dir = scenario_dir
        self.name = f"{scenario_dir.parent.name}/{scenario_dir.name}"
        self.env = load_hybrid_environment(scenario_dir / "config.gin")
        self.env.metrics_path = None
        self.env._occupancy_normalization_constant = 125.0

        self.meta = create_building_meta_data(self.env, scenario_dir)
        self.action_spec = self.env.action_spec()
        self.graph_builder = BuildingGraphBuilder(
            building_meta_data=self.meta,
            graph_config=config.graph,
            device=device,
        )
        self.action_adapter = CompetitionActionAdapter(
            building_meta_data=self.meta,
            action_spec=self.action_spec,
            topology=self.graph_builder.topology,
            rules_config=config.rules,
        )

        self.obs: np.ndarray | None = None
        self.episode_step: int = 0
        self.hidden = None

    def reset(self, model: HVACGraceModel, device: torch.device) -> np.ndarray:
        obs, _ = self.env.reset()
        self.obs = np.asarray(obs, dtype=np.float32)
        self.episode_step = 0
        self.hidden = model.init_hidden(
            self.graph_builder.topology.num_nodes_by_type, device=device
        )
        return self.obs


def _rollout_worker_loop(
    conn: Any,
    config_dict: dict[str, Any],
    worker_seed: int,
) -> None:
    """Persistent CPU worker process that steps simulator scenarios in parallel."""
    try:
        torch.set_num_threads(1)
    except Exception:
        pass
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)

    cfg = HVACGraceConfig.from_dict(config_dict)
    cpu_dev = torch.device("cpu")
    from proposal_model.models.hvac_grace import HVACGraceModel

    model = HVACGraceModel.from_config(cfg).to(cpu_dev)
    model.eval()
    runtimes: dict[str, _ScenarioRuntime] = {}
    sent_meta: set[str] = set()

    while True:
        try:
            msg = conn.recv()
        except EOFError:
            break
        cmd = msg[0]
        if cmd == "close":
            break
        if cmd != "rollout":
            continue

        _, state_dict_cpu, scenario_dir_str, num_steps = msg
        model.load_state_dict(state_dict_cpu)
        model.eval()

        if scenario_dir_str not in runtimes:
            runtimes[scenario_dir_str] = _ScenarioRuntime(
                scenario_dir=Path(scenario_dir_str),
                config=cfg,
                device=cpu_dev,
            )
        rt = runtimes[scenario_dir_str]
        if rt.obs is None or rt.hidden is None:
            rt.reset(model, cpu_dev)

        traj = RolloutTrajectory(
            scenario_name=rt.name,
            graph_builder=rt.graph_builder,
        )
        raw_rewards: list[float] = []
        episodes_finished = 0
        last_done = False

        with torch.no_grad():
            for _ in range(int(num_steps)):
                assert rt.obs is not None and rt.hidden is not None
                node_feats_np = rt.graph_builder.build_node_features_numpy(rt.obs)
                graph = rt.graph_builder.build_from_node_features(
                    node_feats_np, device=cpu_dev
                )
                pre_hidden = rt.hidden
                sample, entity_actions, log_prob, value, next_hidden = model.act(
                    graph=graph,
                    prev_hidden=pre_hidden,
                    deterministic=False,
                    topology=rt.graph_builder.topology,
                )
                env_action = rt.action_adapter.assemble(
                    entity_actions, parsed_obs=rt.graph_builder.last_parsed_obs
                )
                next_obs, reward, terminated, truncated, _info = rt.env.step(env_action)

                rt.episode_step += 1
                max_ep = cfg.ppo.max_episode_steps
                horizon_reached = max_ep > 0 and rt.episode_step >= max_ep
                done = bool(terminated or truncated or horizon_reached)

                raw_reward = float(reward)
                scaled_reward = raw_reward * cfg.ppo.reward_scale
                raw_rewards.append(raw_reward)

                traj.add(
                    node_features=node_feats_np,
                    action=sample,
                    reward=scaled_reward,
                    done=done,
                    log_prob=float(log_prob.item()),
                    value=float(value.item()),
                    pre_step_hidden=pre_hidden,
                )
                last_done = done
                if done:
                    episodes_finished += 1
                    rt.reset(model, cpu_dev)
                else:
                    rt.obs = np.asarray(next_obs, dtype=np.float32)
                    rt.hidden = next_hidden

            if last_done:
                last_value = 0.0
            else:
                assert rt.obs is not None and rt.hidden is not None
                last_graph = rt.graph_builder.build(rt.obs)
                _, last_val_t, _ = model.forward_step(
                    last_graph,
                    prev_hidden=rt.hidden,
                    topology=rt.graph_builder.topology,
                )
                last_value = float(last_val_t.item())

        traj.compute_gae(
            last_value=last_value,
            last_done=last_done,
            gamma=cfg.ppo.gamma,
            gae_lambda=cfg.ppo.gae_lambda,
        )

        meta_payload = None
        if scenario_dir_str not in sent_meta:
            meta_payload = rt.meta
            sent_meta.add(scenario_dir_str)

        payload = {
            "scenario_dir": scenario_dir_str,
            "scenario_name": rt.name,
            "meta": meta_payload,
            "node_features": traj.node_features,
            "actions": traj.actions,
            "rewards": traj.rewards,
            "dones": traj.dones,
            "log_probs": traj.log_probs,
            "values": traj.values,
            "pre_step_hiddens": traj.pre_step_hiddens,
            "advantages": traj.advantages,
            "returns": traj.returns,
        }
        stats = {
            "scenario": rt.name,
            "steps": len(raw_rewards),
            "mean_step_reward": float(np.mean(raw_rewards)) if raw_rewards else 0.0,
            "total_rollout_reward": float(np.sum(raw_rewards)) if raw_rewards else 0.0,
            "episodes_finished": episodes_finished,
            "num_zones": rt.graph_builder.topology.num_zones,
            "num_ahus": rt.graph_builder.topology.num_ahus,
        }
        conn.send((payload, stats))


class _ParallelRolloutPool:
    """Persistent pool of CPU worker processes for parallel simulator rollouts."""

    def __init__(self, num_workers: int, config: HVACGraceConfig, base_seed: int) -> None:
        # Ensure spawned child processes inherit the project root on PYTHONPATH
        # (critical when launched from notebooks where sys.path was modified in-process).
        proj_root = str(Path(__file__).resolve().parents[2])
        existing_py_path = os.environ.get("PYTHONPATH", "")
        parts = [p for p in existing_py_path.split(os.pathsep) if p]
        if proj_root not in parts:
            os.environ["PYTHONPATH"] = os.pathsep.join([proj_root, *parts])

        ctx = mp.get_context("spawn")
        self._conns: list[Any] = []
        self._procs: list[Any] = []
        cfg_dict = config.to_dict()
        for w in range(num_workers):
            parent_conn, child_conn = ctx.Pipe()
            proc = ctx.Process(
                target=_rollout_worker_loop,
                args=(child_conn, cfg_dict, base_seed + 1000 * (w + 1)),
                daemon=True,
            )
            proc.start()
            child_conn.close()
            self._conns.append(parent_conn)
            self._procs.append(proc)

    def collect_many(
        self,
        state_dict_cpu: dict[str, torch.Tensor],
        jobs: Sequence[tuple[Path, int]],
    ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        """Dispatch `(scenario_dir, num_steps)` jobs in parallel across workers."""
        results: list[tuple[dict[str, Any], dict[str, Any]]] = []
        n_w = len(self._conns)
        for batch_start in range(0, len(jobs), n_w):
            batch = jobs[batch_start : batch_start + n_w]
            for idx, (scen_dir, n_steps) in enumerate(batch):
                self._conns[idx].send(("rollout", state_dict_cpu, str(scen_dir), int(n_steps)))
            for idx in range(len(batch)):
                results.append(self._conns[idx].recv())
        return results

    def close(self) -> None:
        for conn in self._conns:
            try:
                conn.send(("close",))
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass
        for proc in self._procs:
            proc.join(timeout=5.0)
            if proc.is_alive():
                proc.terminate()
        self._conns.clear()
        self._procs.clear()


class HVACGraceTrainer:
    """Multi-building Recurrent PPO trainer over competition scenarios."""

    def __init__(
        self,
        scenario_dirs: Sequence[Path],
        config: HVACGraceConfig | None = None,
        checkpoint_dir: Path | str = Path("proposal_model/checkpoints"),
        init_checkpoint: Path | str | None = None,
    ) -> None:
        if not scenario_dirs:
            raise ValueError("At least one scenario directory is required for training.")
        self.scenario_dirs = [Path(p) for p in scenario_dirs]
        self.config = config or HVACGraceConfig()
        self.checkpoint_dir = Path(checkpoint_dir)
        self.init_checkpoint = Path(init_checkpoint) if init_checkpoint is not None else None
        self.device = resolve_device(self.config.ppo.device)

        self._seed_everything(self.config.ppo.seed)
        self.rng = random.Random(self.config.ppo.seed)

        from proposal_model.models.hvac_grace import HVACGraceModel

        self.model = HVACGraceModel.from_config(self.config).to(self.device)
        if self.init_checkpoint is not None:
            payload = torch.load(
                self.init_checkpoint, map_location=self.device, weights_only=False
            )
            self.model.load_state_dict(payload["model_state_dict"])
        self.updater = RecurrentPPOUpdater(
            model=self.model,
            ppo_config=self.config.ppo,
            device=self.device,
        )

        self._runtimes: dict[Path, _ScenarioRuntime] = {}
        self._graph_builders: dict[str, BuildingGraphBuilder] = {}
        self.global_step: int = 0

    @staticmethod
    def _seed_everything(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _get_runtime(self, scenario_dir: Path) -> _ScenarioRuntime:
        if scenario_dir not in self._runtimes:
            self._runtimes[scenario_dir] = _ScenarioRuntime(
                scenario_dir=scenario_dir,
                config=self.config,
                device=self.device,
            )
        return self._runtimes[scenario_dir]

    def collect_rollout(
        self,
        scenario_dir: Path,
        num_steps: int,
    ) -> tuple[RolloutTrajectory, dict[str, float]]:
        """Collect `num_steps` transitions on one scenario using authoritative simulator rewards."""
        rt = self._get_runtime(scenario_dir)
        if rt.obs is None or rt.hidden is None:
            rt.reset(self.model, self.device)

        self.model.eval()
        traj = RolloutTrajectory(
            scenario_name=rt.name,
            graph_builder=rt.graph_builder,
        )

        raw_rewards: list[float] = []
        episodes_finished = 0
        last_done = False

        with torch.no_grad():
            for _ in range(num_steps):
                assert rt.obs is not None and rt.hidden is not None
                node_feats_np = rt.graph_builder.build_node_features_numpy(rt.obs)
                graph = rt.graph_builder.build_from_node_features(
                    node_feats_np, device=self.device
                )
                pre_hidden = rt.hidden

                sample, entity_actions, log_prob, value, next_hidden = self.model.act(
                    graph=graph,
                    prev_hidden=pre_hidden,
                    deterministic=False,
                    topology=rt.graph_builder.topology,
                )
                env_action = rt.action_adapter.assemble(
                    entity_actions, parsed_obs=rt.graph_builder.last_parsed_obs
                )
                next_obs, reward, terminated, truncated, _info = rt.env.step(env_action)

                rt.episode_step += 1
                max_ep = self.config.ppo.max_episode_steps
                horizon_reached = max_ep > 0 and rt.episode_step >= max_ep
                done = bool(terminated or truncated or horizon_reached)

                # Use authoritative simulator reward directly (no manual reward replacement).
                raw_reward = float(reward)
                scaled_reward = raw_reward * self.config.ppo.reward_scale
                raw_rewards.append(raw_reward)

                traj.add(
                    node_features=node_feats_np,
                    action=sample,
                    reward=scaled_reward,
                    done=done,
                    log_prob=float(log_prob.item()),
                    value=float(value.item()),
                    pre_step_hidden=pre_hidden,
                )

                self.global_step += 1
                last_done = done

                if done:
                    episodes_finished += 1
                    rt.reset(self.model, self.device)
                else:
                    rt.obs = np.asarray(next_obs, dtype=np.float32)
                    rt.hidden = next_hidden

            # Bootstrap value at end of rollout segment
            if last_done:
                last_value = 0.0
            else:
                assert rt.obs is not None and rt.hidden is not None
                last_graph = rt.graph_builder.build(rt.obs)
                _, last_val_t, _ = self.model.forward_step(
                    last_graph,
                    prev_hidden=rt.hidden,
                    topology=rt.graph_builder.topology,
                )
                last_value = float(last_val_t.item())

        traj.compute_gae(
            last_value=last_value,
            last_done=last_done,
            gamma=self.config.ppo.gamma,
            gae_lambda=self.config.ppo.gae_lambda,
        )

        stats = {
            "scenario": rt.name,
            "steps": len(raw_rewards),
            "mean_step_reward": float(np.mean(raw_rewards)) if raw_rewards else 0.0,
            "total_rollout_reward": float(np.sum(raw_rewards)) if raw_rewards else 0.0,
            "episodes_finished": episodes_finished,
            "num_zones": rt.graph_builder.topology.num_zones,
            "num_ahus": rt.graph_builder.topology.num_ahus,
        }
        return traj, stats

    def train(
        self,
        total_timesteps: int | None = None,
        scenarios_per_update: int = 1,
        checkpoint_name: str = "hvac_grace_latest.pt",
        save_every_updates: int = 5,
        verbose: bool = True,
    ) -> dict[str, Any]:
        """Run multi-building Recurrent PPO training loop and save checkpoints."""
        target_steps = int(
            total_timesteps
            if total_timesteps is not None
            else self.config.ppo.total_timesteps
        )
        rollout_steps = int(self.config.ppo.rollout_steps)
        scenarios_per_update = max(1, min(scenarios_per_update, len(self.scenario_dirs)))

        history: list[dict[str, Any]] = []
        update_idx = 0
        best_mean_reward = float("-inf")
        best_ckpt_path = self.checkpoint_dir / "hvac_grace_best.pt"
        latest_ckpt_path = self.checkpoint_dir / checkpoint_name
        scenario_names = [f"{p.parent.name}/{p.name}" for p in self.scenario_dirs]

        # Log and persist active training configuration immediately at start of run.
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        run_config_path = self.checkpoint_dir / "train_config.json"
        with open(run_config_path, "w") as f:
            json.dump(
                {
                    "scenarios": scenario_names,
                    "scenarios_per_update": scenarios_per_update,
                    "target_timesteps": target_steps,
                    "device": str(self.device),
                    "config": self.config.to_dict(),
                },
                f,
                indent=2,
            )
        if verbose:
            print("Active HVAC-GRACE config:")
            print(json.dumps(self.config.to_dict(), indent=2))

        # Optional Behavior Cloning warm-start from PID+ (`PIDWaterResetPolicy`)
        bc_summary: dict[str, Any] | None = None
        if self.config.bc.enable_bc_pretrain and self.init_checkpoint is None:
            from proposal_model.rl.bc import run_pid_plus_bc

            bc_summary = run_pid_plus_bc(
                model=self.model,
                scenario_dirs=self.scenario_dirs,
                config=self.config,
                device=self.device,
                checkpoint_dir=self.checkpoint_dir,
                rng=self.rng,
                verbose=verbose,
            )

        # Spawn persistent CPU rollout workers when num_rollout_workers > 1 and >1 scenario per update.
        n_workers = min(
            max(1, int(self.config.ppo.num_rollout_workers)),
            scenarios_per_update,
            max(1, os.cpu_count() or 1),
        )
        pool: _ParallelRolloutPool | None = (
            _ParallelRolloutPool(
                num_workers=n_workers,
                config=self.config,
                base_seed=self.config.ppo.seed,
            )
            if n_workers > 1
            else None
        )

        t_start = time.time()
        try:
            while self.global_step < target_steps:
                update_idx += 1
                if self.config.ppo.anneal_lr and target_steps > 0:
                    frac = max(0.05, 1.0 - (self.global_step / float(target_steps)))
                    self.updater.set_learning_rate(self.config.ppo.learning_rate * frac)

                buffer = MultiTopologyRolloutBuffer()
                rollout_stats: list[dict[str, Any]] = []

                # Sample distinct scenarios (potentially different buildings!) per update.
                chosen = self.rng.sample(self.scenario_dirs, k=scenarios_per_update)
                steps_remaining = target_steps - self.global_step
                per_scen_steps = max(
                    1, min(rollout_steps, (steps_remaining + scenarios_per_update - 1) // scenarios_per_update)
                )

                if pool is not None:
                    jobs: list[tuple[Path, int]] = []
                    budget = target_steps - self.global_step
                    for scen_dir in chosen:
                        if budget <= 0:
                            break
                        steps_to_run = min(per_scen_steps, budget)
                        jobs.append((scen_dir, steps_to_run))
                        budget -= steps_to_run
                    state_dict_cpu = {
                        k: v.detach().cpu() for k, v in self.model.state_dict().items()
                    }
                    worker_outputs = pool.collect_many(state_dict_cpu, jobs)
                    for payload, st in worker_outputs:
                        s_key = payload["scenario_dir"]
                        if s_key not in self._graph_builders:
                            assert payload["meta"] is not None
                            self._graph_builders[s_key] = BuildingGraphBuilder(
                                building_meta_data=payload["meta"],
                                graph_config=self.config.graph,
                                device=self.device,
                            )
                        traj = RolloutTrajectory(
                            scenario_name=payload["scenario_name"],
                            graph_builder=self._graph_builders[s_key],
                            node_features=payload["node_features"],
                            actions=payload["actions"],
                            rewards=payload["rewards"],
                            dones=payload["dones"],
                            log_probs=payload["log_probs"],
                            values=payload["values"],
                            pre_step_hiddens=payload["pre_step_hiddens"],
                            advantages=payload["advantages"],
                            returns=payload["returns"],
                        )
                        buffer.add_trajectory(traj)
                        rollout_stats.append(st)
                        self.global_step += int(st["steps"])
                else:
                    for scen_dir in chosen:
                        if self.global_step >= target_steps:
                            break
                        steps_to_run = min(per_scen_steps, target_steps - self.global_step)
                        traj, st = self.collect_rollout(scen_dir, num_steps=steps_to_run)
                        buffer.add_trajectory(traj)
                        rollout_stats.append(st)

                ppo_metrics = self.updater.update(buffer, rng=self.rng)
                mean_step_reward = float(
                    np.mean([s["mean_step_reward"] for s in rollout_stats])
                )

                record = {
                    "update": update_idx,
                    "global_step": self.global_step,
                    "mean_step_reward": mean_step_reward,
                    "scenarios": [s["scenario"] for s in rollout_stats],
                    "elapsed_sec": time.time() - t_start,
                    **ppo_metrics,
                }
                history.append(record)

                if verbose:
                    sc_str = ", ".join(record["scenarios"])
                    print(
                        f"[Update {update_idx:4d} | Step {self.global_step:6d}/{target_steps}] "
                        f"mean_r={mean_step_reward:8.4f} | pg={ppo_metrics['policy_loss']:7.4f} "
                        f"| vf={ppo_metrics['value_loss']:7.4f} | ent={ppo_metrics['entropy']:6.3f} "
                        f"| kl={ppo_metrics['approx_kl']:6.4f} | scenarios=[{sc_str}]"
                    )

                if mean_step_reward > best_mean_reward:
                    best_mean_reward = mean_step_reward
                    save_checkpoint(
                        best_ckpt_path,
                        model=self.model,
                        config=self.config,
                        optimizer=self.updater.optimizer,
                        global_step=self.global_step,
                        extra={"mean_step_reward": best_mean_reward},
                    )

                if save_every_updates > 0 and update_idx % save_every_updates == 0:
                    save_checkpoint(
                        latest_ckpt_path,
                        model=self.model,
                        config=self.config,
                        optimizer=self.updater.optimizer,
                        global_step=self.global_step,
                        extra={"mean_step_reward": mean_step_reward},
                    )
        finally:
            if pool is not None:
                pool.close()

        # Always save final checkpoint at end of training.
        save_checkpoint(
            latest_ckpt_path,
            model=self.model,
            config=self.config,
            optimizer=self.updater.optimizer,
            global_step=self.global_step,
            extra={"history_len": len(history)},
        )

        return {
            "global_step": self.global_step,
            "updates": update_idx,
            "scenarios": scenario_names,
            "config": self.config.to_dict(),
            "config_path": str(run_config_path),
            "bc_summary": bc_summary,
            "latest_checkpoint": str(latest_ckpt_path),
            "best_checkpoint": str(best_ckpt_path),
            "best_mean_step_reward": best_mean_reward,
            "history": history,
        }
