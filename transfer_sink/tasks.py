"""MetaWorld v2 task mapping and deterministic environment construction."""

from __future__ import annotations

from typing import Any, Dict, Tuple


MT50_ENV_SEQS = (
    "assembly-v2", "basketball-v2", "bin-picking-v2", "box-close-v2",
    "button-press-topdown-v2", "button-press-topdown-wall-v2",
    "button-press-v2", "button-press-wall-v2", "coffee-button-v2",
    "coffee-pull-v2", "coffee-push-v2", "dial-turn-v2", "disassemble-v2",
    "door-close-v2", "door-lock-v2", "door-open-v2", "door-unlock-v2",
    "drawer-close-v2", "drawer-open-v2", "faucet-open-v2",
    "faucet-close-v2", "hammer-v2", "hand-insert-v2",
    "handle-press-side-v2", "handle-press-v2", "handle-pull-side-v2",
    "handle-pull-v2", "lever-pull-v2", "peg-insert-side-v2",
    "peg-unplug-side-v2", "pick-out-of-hole-v2", "pick-place-v2",
    "pick-place-wall-v2", "plate-slide-back-side-v2",
    "plate-slide-back-v2", "plate-slide-side-v2", "plate-slide-v2",
    "push-back-v2", "push-v2", "push-wall-v2", "reach-v2",
    "reach-wall-v2", "shelf-place-v2", "soccer-v2", "stick-pull-v2",
    "stick-push-v2", "sweep-into-v2", "sweep-v2", "window-close-v2",
    "window-open-v2",
)


def task_name_at(index: int) -> str:
    try:
        return MT50_ENV_SEQS[index]
    except IndexError as exc:
        raise ValueError("Invalid MT50 task index: {}".format(index)) from exc


def validate_task_mapping(source: Dict[str, Any], target: Dict[str, Any]) -> None:
    expected = ((source, 46, "sweep-into-v2"), (target, 39, "push-wall-v2"))
    for section, required_index, required_name in expected:
        index = int(section["task_index"])
        name = section["task_name"]
        resolved = task_name_at(index)
        if index != required_index or name != required_name or resolved != name:
            raise RuntimeError(
                "MT50 mapping mismatch: index {} resolved to {!r}, configured {!r}; "
                "expected index {} -> {!r}".format(
                    index, resolved, name, required_index, required_name
                )
            )


def _seed_raw_env(env: Any, seed: int) -> None:
    if hasattr(env, "seed"):
        env.seed(seed)
    if hasattr(env, "action_space") and hasattr(env.action_space, "seed"):
        env.action_space.seed(seed)


def make_metaworld_env(
    task_name: str,
    task_index: int,
    benchmark_seed: int,
    env_seed: int,
    max_episode_length: int = 500,
) -> Tuple[Any, Dict[str, Any]]:
    """Construct the same fixed-goal MetaWorld task used by upstream CLTaskSampler."""
    import metaworld

    from garage.envs import GymEnv, normalize
    from garage.envs.task_name_wrapper import TaskNameWrapper

    resolved = task_name_at(task_index)
    if resolved != task_name:
        raise RuntimeError(
            "Task index {} resolved to {}, not {}".format(
                task_index, resolved, task_name
            )
        )
    benchmark = metaworld.MT50(seed=benchmark_seed)
    if task_name not in benchmark.train_classes:
        raise RuntimeError(
            "Installed MetaWorld does not expose required v2 task {}".format(
                task_name
            )
        )
    matching_tasks = [
        task for task in benchmark.train_tasks if task.env_name == task_name
    ]
    if not matching_tasks:
        raise RuntimeError("No train tasks found for {}".format(task_name))

    raw_env = benchmark.train_classes[task_name]()
    raw_env.set_task(matching_tasks[0])
    _seed_raw_env(raw_env, env_seed)
    env = GymEnv(raw_env, max_episode_length=max_episode_length)
    env = TaskNameWrapper(env, task_name=task_name)
    env = normalize(env)
    metadata = {
        "task_name": task_name,
        "task_index": task_index,
        "benchmark_seed": benchmark_seed,
        "environment_seed": env_seed,
        "goal_index": 0,
        "available_goals": len(matching_tasks),
    }
    return env, metadata


def reseed_environment(env: Any, seed: int) -> None:
    """Best-effort seed propagation through Garage wrappers."""
    current = env
    seen = set()
    while id(current) not in seen:
        seen.add(id(current))
        if hasattr(current, "seed"):
            try:
                current.seed(seed)
            except TypeError:
                pass
        if hasattr(current, "action_space") and hasattr(current.action_space, "seed"):
            current.action_space.seed(seed)
        if hasattr(current, "_env"):
            current = current._env
        elif hasattr(current, "env"):
            current = current.env
        else:
            break
