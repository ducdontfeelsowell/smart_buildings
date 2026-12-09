"""Competition-facing HVAC-GRACE policy implementing the NeurIPS 2026 starter-kit contract.

Official competition contract verified against `smart_buildings/evaluate.py` and
`smart_buildings/baselines/transfer_policy.py`:

    class HVACGracePolicy:
        def __init__(self, building_meta_data, action_spec):
            ...

        def get_action(self, obs) -> dict:
            # Returns:
            # {
            #     "continuous_action": np.ndarray(shape=(3K+2+2V,), dtype=np.float32),
            #     "discrete_action":   np.ndarray(shape=(K+1,), dtype=np.int32),
            # }

Performance & Kaggle offline constraints:
- All static metadata, floor-plan topology, observation index tables, and action
  scatter maps are built ONCE in `__init__` (never repeated inside `get_action`).
- Pure PyTorch inference under `torch.inference_mode()` with zero internet access
  and zero external graph library requirements.
- Recurrent Graph RNN hidden states persist across timesteps within an episode and
  reset cleanly via `reset()` or upon re-instantiation for a new building.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from proposal_model.competition.action_adapter import CompetitionActionAdapter
from proposal_model.config import HVACGraceConfig
from proposal_model.graph.builder import BuildingGraphBuilder
from proposal_model.models.graph_gru import HiddenStateDict
from proposal_model.models.hvac_grace import HVACGraceModel
from proposal_model.rl.trainer import load_checkpoint, resolve_device

DEFAULT_CHECKPOINT_ENV = "HVAC_GRACE_CHECKPOINT"
DEFAULT_CHECKPOINT_CANDIDATES = (
    Path(__file__).resolve().parent / "checkpoints" / "hvac_grace_best.pt",
    Path(__file__).resolve().parent / "checkpoints" / "hvac_grace_latest.pt",
)


class HVACGracePolicy:
    """Transferable HVAC-GRACE policy compatible with `smart_buildings.evaluate`."""

    name = "hvac_grace"

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Mapping[str, Any],
        *,
        model: HVACGraceModel | None = None,
        config: HVACGraceConfig | None = None,
        checkpoint_path: Path | str | None = None,
        deterministic: bool = True,
        device: str = "cpu",
        auto_load_checkpoint: bool = True,
    ) -> None:
        self.metadata = building_meta_data
        self.action_spec = action_spec
        self.deterministic = bool(deterministic)
        self.device = resolve_device(device)
        self.checkpoint_loaded: Path | None = None

        # 1. Load or construct model + config (offline only).
        if model is not None:
            self.model = model.to(self.device)
            self.config = config or HVACGraceConfig(
                graph=model.graph_config, model=model.model_config
            )
        else:
            resolved_ckpt = self._resolve_checkpoint_path(
                checkpoint_path, auto_load=auto_load_checkpoint
            )
            if resolved_ckpt is not None:
                loaded_model, loaded_cfg, _ = load_checkpoint(
                    resolved_ckpt, device=self.device
                )
                self.model = loaded_model
                self.config = loaded_cfg
                self.checkpoint_loaded = resolved_ckpt
            else:
                self.config = config or HVACGraceConfig()
                self.model = HVACGraceModel.from_config(self.config).to(self.device)

        self.model.eval()

        # 2. Precompute static topology, observation index tables, and action index maps ONCE.
        self.graph_builder = BuildingGraphBuilder(
            building_meta_data=building_meta_data,
            graph_config=self.config.graph,
            device=self.device,
        )
        self.action_adapter = CompetitionActionAdapter(
            building_meta_data=building_meta_data,
            action_spec=action_spec,
            topology=self.graph_builder.topology,
            rules_config=self.config.rules,
        )

        # 3. Initialize episode-level Graph RNN hidden states.
        self._hidden: HiddenStateDict = {}
        self.step_count: int = 0
        self.reset()

    @staticmethod
    def _resolve_checkpoint_path(
        checkpoint_path: Path | str | None,
        auto_load: bool = True,
    ) -> Path | None:
        if checkpoint_path is not None:
            p = Path(checkpoint_path)
            if not p.exists():
                raise FileNotFoundError(f"Specified checkpoint does not exist: {p}")
            return p
        if not auto_load:
            return None
        env_path = os.environ.get(DEFAULT_CHECKPOINT_ENV)
        if env_path:
            p = Path(env_path)
            if not p.exists():
                raise FileNotFoundError(
                    f"{DEFAULT_CHECKPOINT_ENV} points to missing file: {p}"
                )
            return p
        for candidate in DEFAULT_CHECKPOINT_CANDIDATES:
            if candidate.exists():
                return candidate
        return None

    @classmethod
    def make_policy_factory(
        cls,
        checkpoint_path: Path | str | None = None,
        model: HVACGraceModel | None = None,
        config: HVACGraceConfig | None = None,
        deterministic: bool = True,
        device: str = "cpu",
        auto_load_checkpoint: bool = True,
    ):
        """Return a 2-arg callable `(building_meta_data, action_spec) -> HVACGracePolicy`.

        Pre-loads checkpoint weights once so evaluating across all 30 scenarios
        reuses the same in-memory weights while initializing fresh static topology
        and recurrent hidden states per building.
        """
        shared_model = model
        shared_config = config
        if shared_model is None and checkpoint_path is not None:
            resolved_dev = resolve_device(device)
            shared_model, shared_config, _ = load_checkpoint(
                checkpoint_path, device=resolved_dev
            )
            shared_model.eval()

        def _factory(
            building_meta_data: Mapping[str, Any],
            action_spec: Mapping[str, Any],
        ) -> HVACGracePolicy:
            return cls(
                building_meta_data=building_meta_data,
                action_spec=action_spec,
                model=shared_model,
                config=shared_config,
                checkpoint_path=None if shared_model is not None else checkpoint_path,
                deterministic=deterministic,
                device=device,
                auto_load_checkpoint=auto_load_checkpoint,
            )

        return _factory

    @property
    def hidden_state(self) -> HiddenStateDict:
        """Read-only accessor to current recurrent Graph RNN hidden states."""
        return self._hidden

    def reset(self) -> None:
        """Reset recurrent Graph RNN hidden states for a new episode."""
        self._hidden = self.model.init_hidden(
            self.graph_builder.topology.num_nodes_by_type,
            device=self.device,
        )
        self.step_count = 0

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Compute one validated hybrid action from the current flat observation."""
        with torch.inference_mode():
            graph = self.graph_builder.build(obs)
            _, entity_actions, _, _, next_hidden = self.model.act(
                graph=graph,
                prev_hidden=self._hidden,
                deterministic=self.deterministic,
                topology=self.graph_builder.topology,
            )
            self._hidden = next_hidden
            self.step_count += 1
            return self.action_adapter.assemble(
                entity_actions, parsed_obs=self.graph_builder.last_parsed_obs
            )
