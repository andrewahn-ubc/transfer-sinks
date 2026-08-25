"""Configuration loading and validation for the transfer-sink pilot."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


CONDITIONS = ("scratch", "carry_all", "carry_actor_reset_critic")
PILOT_SEEDS = (0, 1, 2)


class ExperimentConfig:
    """Small typed facade over the checked-in YAML configuration."""

    def __init__(self, data: Dict[str, Any], path: Optional[Path] = None):
        self.data = copy.deepcopy(data)
        self.path = path
        self.runtime_env_spec = None
        self.runtime_device = None
        self.module_factory = None
        self.validate()

    def validate(self) -> None:
        required = (
            "experiment",
            "source",
            "target",
            "algorithm",
            "evaluation",
            "checkpointing",
            "logging",
        )
        missing = [key for key in required if key not in self.data]
        if missing:
            raise ValueError("Missing configuration sections: {}".format(missing))

        seeds = tuple(self.data["experiment"]["seeds"])
        if seeds != PILOT_SEEDS:
            raise ValueError("Pilot seeds must be exactly [0, 1, 2]")
        conditions = tuple(self.data["experiment"]["conditions"])
        if conditions != CONDITIONS:
            raise ValueError(
                "MVP conditions must be exactly {}".format(list(CONDITIONS))
            )
        if self.data["source"]["task_index"] != 46:
            raise ValueError("Source task index must be 46")
        if self.data["target"]["task_index"] != 39:
            raise ValueError("Target task index must be 39")
        if self.data["algorithm"]["name"].lower() != "sac":
            raise ValueError("This experiment layer supports SAC only")
        if list(self.data["algorithm"]["hidden_sizes"]) != [256, 256]:
            raise ValueError("MVP actor and critic hidden sizes must be [256, 256]")
        if self.data["algorithm"]["batch_size"] != 64:
            raise ValueError("MVP batch size must be 64")
        if self.data["algorithm"]["updates_per_env_step"] != 1:
            raise ValueError("MVP requires one gradient update per training step")
        if self.data["runtime"]["max_episode_length"] != 500:
            raise ValueError("MetaWorld MVP maximum episode length must be 500")
        if not self.data["evaluation"].get("evaluate_at_step_zero", False):
            raise ValueError("Evaluation at step zero is required")
        if self.data["logging"].get("wandb", True):
            raise ValueError("Weights & Biases must be disabled")

        smoke = bool(self.data["experiment"].get("smoke", False))
        if not smoke:
            if self.data["source"]["total_steps"] != 3_000_000:
                raise ValueError("Full source budget must be 3,000,000 steps")
            if self.data["target"]["total_steps"] != 3_000_000:
                raise ValueError("Full target budget must be 3,000,000 steps")
            if self.data["evaluation"]["interval_steps"] != 100_000:
                raise ValueError("Full evaluation interval must be 100,000 steps")
            if self.data["evaluation"]["episodes"] != 50:
                raise ValueError("Full evaluation must use 50 episodes")

        interval = int(self.data["checkpointing"]["interval_steps"])
        if interval <= 0:
            raise ValueError("Checkpoint interval must be positive")

    @property
    def is_smoke(self) -> bool:
        return bool(self.data["experiment"].get("smoke", False))

    @property
    def conditions(self) -> List[str]:
        return list(self.data["experiment"]["conditions"])

    def total_steps(self, stage: str) -> int:
        return int(self.data[stage]["total_steps"])

    def initial_random_steps(self, stage: str) -> int:
        section = self.data[stage]
        return int(
            section.get(
                "initial_random_steps",
                self.data["algorithm"].get("initial_random_steps", 10_000),
            )
        )

    def derived_seeds(self, experiment_seed: int, stage: str) -> Dict[str, int]:
        if experiment_seed not in PILOT_SEEDS:
            raise ValueError("Seed must be one of {}".format(PILOT_SEEDS))
        stage_offset = 0 if stage == "source" else 100_000
        return {
            "experiment": experiment_seed,
            "fresh_actor": 10_000 + experiment_seed,
            "fresh_critic": 20_000 + experiment_seed,
            "module_source_actor": 30_000 + experiment_seed,
            "module_source_critic": 40_000 + experiment_seed,
            "training": stage_offset + 50_000 + experiment_seed,
            "environment": stage_offset + 60_000 + experiment_seed,
            "warmup_actions": stage_offset + 70_000 + experiment_seed,
            "replay_sampling": stage_offset + 80_000 + experiment_seed,
            "evaluation_tasks": stage_offset + 90_000 + experiment_seed,
            "evaluation_episodes": stage_offset + 95_000 + experiment_seed,
        }

    def bind_runtime(self, env_spec: Any, device: Any, module_factory: Any = None):
        bound = ExperimentConfig(self.data, self.path)
        bound.runtime_env_spec = env_spec
        bound.runtime_device = device
        bound.module_factory = module_factory
        return bound

    def effective_dict(
        self,
        seed: int,
        stage: str,
        condition: Optional[str] = None,
        total_steps_override: Optional[int] = None,
    ) -> Dict[str, Any]:
        effective = copy.deepcopy(self.data)
        if total_steps_override is not None:
            effective[stage]["total_steps"] = int(total_steps_override)
            effective.setdefault("runtime_overrides", {})["total_steps"] = int(
                total_steps_override
            )
        effective["derived_seeds"] = self.derived_seeds(seed, stage)
        effective["run"] = {
            "stage": stage,
            "seed": seed,
            "condition": condition,
        }
        return effective


def load_config(path: str) -> ExperimentConfig:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError("Configuration root must be a mapping")
    return ExperimentConfig(data, config_path)


def write_effective_config(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")
