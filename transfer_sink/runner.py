"""Single-task experiment runner around the official Reset-Distill SAC update."""

from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

from transfer_sink.agent import build_sac_initialization
from transfer_sink.checkpointing import (
    atomic_torch_save,
    load_checkpoint,
    restore_training_checkpoint,
    source_checkpoint,
    training_checkpoint,
)
from transfer_sink.conditions import TargetInitialization, initialize_target_agent
from transfer_sink.config import ExperimentConfig, write_effective_config
from transfer_sink.evaluation import evaluate_policy
from transfer_sink.tasks import make_metaworld_env, validate_task_mapping
from transfer_sink.version_info import write_version_info


METRICS_FIELDS = (
    "stage", "seed", "condition", "source_task", "target_task", "env_step",
    "eval_index", "success_mean", "success_std", "return_mean", "return_std",
    "actor_loss", "q1_loss", "q2_loss", "alpha", "replay_size",
    "wall_time_seconds", "peak_gpu_memory_mb",
)


def configure_device(require_cuda: bool = False):
    from garage.torch import global_device, set_gpu_mode

    available = torch.cuda.is_available()
    if require_cuda and not available:
        raise RuntimeError("CUDA was required but PyTorch cannot see a CUDA device")
    set_gpu_mode(available, 0)
    return global_device()


def _set_training_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _run_directory(
    output_root: Path, stage: str, seed: int, condition: Optional[str]
) -> Path:
    if stage == "source":
        return output_root / "source" / "seed_{}".format(seed)
    return output_root / "target" / "seed_{}".format(seed) / str(condition)


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _append_event(path: Path, payload: Dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def _append_metric(path: Path, row: Dict[str, Any]) -> None:
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=METRICS_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in METRICS_FIELDS})


def _last_recorded_step(metrics_path: Path) -> Optional[int]:
    if not metrics_path.exists():
        return None
    with metrics_path.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return None
    return max(int(row["env_step"]) for row in rows)


def _source_metadata_matches(checkpoint: Dict[str, Any], seed: int, config) -> None:
    metadata = checkpoint.get("metadata", {})
    if metadata.get("stage") != "source":
        raise ValueError("Source checkpoint metadata has the wrong stage")
    if int(metadata.get("seed", -1)) != seed:
        raise ValueError("Source checkpoint seed does not match target seed")
    source = config.data["source"]
    if metadata.get("task_name") != source["task_name"]:
        raise ValueError("Source checkpoint task name mismatch")
    if int(metadata.get("task_index", -1)) != int(source["task_index"]):
        raise ValueError("Source checkpoint task index mismatch")


def _make_env(config, stage: str, seeds: Dict[str, int], evaluation: bool = False):
    section = config.data[stage]
    seed_key = "evaluation_tasks" if evaluation else "environment"
    env_seed = seeds["evaluation_episodes"] if evaluation else seeds["environment"]
    return make_metaworld_env(
        section["task_name"],
        int(section["task_index"]),
        benchmark_seed=seeds[seed_key],
        env_seed=env_seed,
        max_episode_length=int(config.data["runtime"]["max_episode_length"]),
    )


def _save_resume(
    initialization: TargetInitialization,
    run_dir: Path,
    metadata: Dict[str, Any],
    completed_steps: int,
    warmup_rng: np.random.RandomState,
    losses: Dict[str, Optional[float]],
) -> None:
    payload = training_checkpoint(
        initialization, metadata, completed_steps, warmup_rng, losses
    )
    atomic_torch_save(payload, run_dir / "checkpoints" / "latest.pt")


def run_training(
    config: ExperimentConfig,
    stage: str,
    seed: int,
    output_root: Path,
    resume: str = "auto",
    condition: Optional[str] = None,
    source_checkpoint_path: Optional[Path] = None,
    total_steps_override: Optional[int] = None,
    require_cuda: bool = False,
) -> Path:
    if stage not in ("source", "target"):
        raise ValueError("stage must be source or target")
    if seed not in config.data["experiment"]["seeds"]:
        raise ValueError("Unsupported pilot seed: {}".format(seed))
    if stage == "target" and condition not in config.conditions:
        raise ValueError("Unsupported target condition: {}".format(condition))
    validate_task_mapping(config.data["source"], config.data["target"])

    device = configure_device(require_cuda=require_cuda)
    seeds = config.derived_seeds(seed, stage)
    _set_training_seed(seeds["training"])
    env, env_metadata = _make_env(config, stage, seeds, evaluation=False)
    runtime_config = ExperimentConfig(config.data, config.path)
    runtime_config.data["_runtime_seeds"] = seeds
    runtime_config.data["_runtime_initial_random_steps"] = config.initial_random_steps(stage)
    runtime_config = runtime_config.bind_runtime(env.spec, device)

    loaded_source = None
    if stage == "source":
        initialization = build_sac_initialization(
            runtime_config,
            seeds["module_source_actor"],
            seeds["module_source_critic"],
        )
    else:
        if source_checkpoint_path is not None:
            loaded_source = load_checkpoint(source_checkpoint_path, device="cpu")
            _source_metadata_matches(loaded_source, seed, config)
        initialization = initialize_target_agent(
            str(condition), loaded_source, seed, runtime_config
        )

    initialization.agent.to(device)
    # Module construction uses independent seeds; reset the stochastic training
    # stream after construction so it is not implicitly tied to critic init.
    _set_training_seed(seeds["training"])
    run_dir = _run_directory(output_root, stage, seed, condition)
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = run_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.csv"
    events_path = run_dir / "events.jsonl"
    audit_path = run_dir / "initialization_audit.json"

    total_steps = (
        int(total_steps_override)
        if total_steps_override is not None
        else config.total_steps(stage)
    )
    effective = config.effective_dict(
        seed, stage, condition, total_steps_override=total_steps_override
    )
    effective["runtime"]["device"] = str(device)
    effective["runtime"]["environment"] = env_metadata
    if stage == "target":
        effective["run"]["paired_source_seed"] = seed
    if source_checkpoint_path is not None:
        effective["run"]["source_checkpoint"] = str(source_checkpoint_path.resolve())
    write_effective_config(run_dir / "config.json", effective)
    versions = write_version_info(run_dir / "versions.json")
    if stage == "target":
        _write_json(audit_path, initialization.audit)

    metadata = {
        "stage": stage,
        "seed": seed,
        "condition": condition,
        "task_name": config.data[stage]["task_name"],
        "task_index": int(config.data[stage]["task_index"]),
        "source_task": config.data["source"]["task_name"],
        "paired_source_seed": seed if stage == "target" else None,
        "target_task": config.data["target"]["task_name"],
        "requested_total_steps": total_steps,
        "git_commit": versions["git_commit"],
        "versions": versions,
        "effective_config": effective,
        "architecture": {
            "hidden_sizes": list(config.data["algorithm"]["hidden_sizes"]),
            "activation": config.data["algorithm"]["activation"],
        },
    }

    warmup_rng = np.random.RandomState(seeds["warmup_actions"])
    completed_steps = 0
    losses: Dict[str, Optional[float]] = {
        "actor_loss": None,
        "q1_loss": None,
        "q2_loss": None,
    }
    latest_path = checkpoints_dir / "latest.pt"
    if resume not in ("auto", "never", "required"):
        raise ValueError("--resume must be auto, never, or required")
    if resume == "required" and not latest_path.exists():
        raise FileNotFoundError("Resume checkpoint not found: {}".format(latest_path))
    if resume in ("auto", "required") and latest_path.exists():
        resume_checkpoint = load_checkpoint(latest_path, device=device)
        resume_metadata = resume_checkpoint["metadata"]
        if resume_metadata["stage"] != stage:
            raise ValueError("Resume checkpoint stage mismatch")
        if int(resume_metadata.get("seed", -1)) != seed:
            raise ValueError("Resume checkpoint seed mismatch")
        if resume_metadata.get("condition") != condition:
            raise ValueError("Resume checkpoint condition mismatch")
        if resume_metadata.get("task_name") != config.data[stage]["task_name"]:
            raise ValueError("Resume checkpoint task mismatch")
        losses.update(
            restore_training_checkpoint(initialization, resume_checkpoint, warmup_rng)
        )
        completed_steps = int(resume_checkpoint["completed_steps"])
        _append_event(
            events_path,
            {"event": "resumed", "env_step": completed_steps, "time": time.time()},
        )
    elif resume == "never" and latest_path.exists():
        raise FileExistsError(
            "Run already has a checkpoint; choose --resume auto or a new output root"
        )

    if completed_steps > total_steps:
        raise ValueError("Checkpoint is beyond the requested total step budget")
    if config.is_smoke:
        print("WARNING: smoke-run metrics have no scientific meaning.")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start_wall = time.time()
    observation, _ = env.reset()
    interval = int(config.data["evaluation"]["interval_steps"])
    checkpoint_interval = int(config.data["checkpointing"]["interval_steps"])
    eval_episodes = int(config.data["evaluation"]["episodes"])
    max_episode_length = int(config.data["runtime"]["max_episode_length"])
    initial_random_steps = config.initial_random_steps(stage)
    eval_index = (completed_steps // interval) if completed_steps else 0

    def evaluation_factory():
        evaluation_env, _ = _make_env(config, stage, seeds, evaluation=True)
        return evaluation_env

    def record_evaluation(step: int, index: int) -> Dict[str, float]:
        # MetaWorld construction and seeding may touch process-wide RNGs. Keep
        # evaluation strictly outside the target training RNG streams.
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            result = evaluate_policy(
                initialization.actor,
                evaluation_factory,
                episodes=eval_episodes,
                max_episode_length=max_episode_length,
                episode_seed_base=seeds["evaluation_episodes"],
            )
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.set_rng_state(torch_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state_all(cuda_state)
        peak_memory = (
            torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            if torch.cuda.is_available()
            else None
        )
        row = {
            "stage": stage,
            "seed": seed,
            "condition": condition if condition is not None else "source",
            "source_task": config.data["source"]["task_name"],
            "target_task": config.data["target"]["task_name"] if stage == "target" else "",
            "env_step": step,
            "eval_index": index,
            **result,
            "actor_loss": losses["actor_loss"],
            "q1_loss": losses["q1_loss"],
            "q2_loss": losses["q2_loss"],
            "alpha": float(initialization.log_alpha.detach().exp().cpu().item()),
            "replay_size": initialization.replay_buffer.n_transitions_stored,
            "wall_time_seconds": time.time() - start_wall,
            "peak_gpu_memory_mb": peak_memory,
        }
        if _last_recorded_step(metrics_path) != step:
            _append_metric(metrics_path, row)
            _append_event(
                events_path,
                {"event": "evaluation", "env_step": step, **result},
            )
        print(
            "{} seed={} condition={} step={} success={:.3f} return={:.3f}".format(
                stage, seed, condition or "source", step,
                result["success_mean"], result["return_mean"]
            )
        )
        return result

    final_evaluation: Optional[Dict[str, float]] = None
    if completed_steps == 0 and config.data["evaluation"]["evaluate_at_step_zero"]:
        final_evaluation = record_evaluation(0, 0)

    for env_step in range(completed_steps + 1, total_steps + 1):
        if env_step <= initial_random_steps:
            action = warmup_rng.uniform(
                low=-1.0,
                high=1.0,
                size=env.spec.action_space.shape,
            ).astype(np.float32)
        else:
            action, _ = initialization.actor.get_action(observation, 0)

        step = env.step(action)
        initialization.replay_buffer.add_path(
            {
                "observation": np.asarray(observation).reshape(1, -1),
                "action": np.asarray(step.action).reshape(1, -1),
                "reward": np.asarray([[step.reward]], dtype=np.float32),
                "next_observation": np.asarray(step.observation).reshape(1, -1),
                "terminal": np.asarray([[step.terminal]], dtype=np.float32),
            }
        )
        observation = step.observation
        if initialization.replay_buffer.n_transitions_stored >= initial_random_steps:
            actor_loss, q1_loss, q2_loss = initialization.agent.train_once(0)
            losses = {
                "actor_loss": float(actor_loss.detach().cpu().item()),
                "q1_loss": float(q1_loss.detach().cpu().item()),
                "q2_loss": float(q2_loss.detach().cpu().item()),
            }
        initialization.training_step = env_step
        initialization.agent.global_step = env_step
        if step.last:
            observation, _ = env.reset()

        if env_step % interval == 0 or env_step == total_steps:
            eval_index += 1
            final_evaluation = record_evaluation(env_step, eval_index)
        if env_step % checkpoint_interval == 0 or env_step == total_steps:
            _save_resume(
                initialization, run_dir, metadata, env_step, warmup_rng, losses
            )

    if final_evaluation is None:
        final_evaluation = record_evaluation(total_steps, eval_index)

    final_metadata = dict(metadata)
    final_metadata["completed_environment_steps"] = total_steps
    final_payload = source_checkpoint(
        initialization, final_metadata, final_evaluation
    )
    final_payload["checkpoint_type"] = (
        "source_final" if stage == "source" else "target_final"
    )
    atomic_torch_save(final_payload, checkpoints_dir / "final.pt")
    elapsed = time.time() - start_wall
    steps_this_process = total_steps - completed_steps
    steps_per_second = steps_this_process / elapsed if elapsed > 0 else None
    peak_memory = (
        torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        if torch.cuda.is_available()
        else None
    )
    runtime_summary = {
        "completed_environment_steps": total_steps,
        "steps_this_process": steps_this_process,
        "wall_time_seconds": elapsed,
        "steps_per_second": steps_per_second,
        "environment_steps_per_hour": (
            steps_per_second * 3600.0 if steps_per_second is not None else None
        ),
        "estimated_hours_for_3m_steps": (
            3_000_000.0 / (steps_per_second * 3600.0)
            if steps_per_second is not None and steps_per_second > 0
            else None
        ),
        "peak_gpu_memory_mb": peak_memory,
    }
    _write_json(run_dir / "runtime_summary.json", runtime_summary)
    _append_event(events_path, {"event": "completed", **runtime_summary})
    print(json.dumps(runtime_summary, indent=2, sort_keys=True))
    env.close()
    return run_dir
