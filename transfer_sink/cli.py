"""Command-line interface for validation and source/target training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from transfer_sink.config import load_config
from transfer_sink.runner import configure_device, run_training
from transfer_sink.tasks import make_metaworld_env, validate_task_mapping
from transfer_sink.version_info import collect_version_info


def validate_environment(args) -> None:
    config = load_config(args.config)
    validate_task_mapping(config.data["source"], config.data["target"])
    device = configure_device(require_cuda=args.require_cuda)
    versions = collect_version_info()
    print(json.dumps(versions, indent=2, sort_keys=True))
    print("Selected device: {}".format(device))
    for stage in ("source", "target"):
        section = config.data[stage]
        env, metadata = make_metaworld_env(
            section["task_name"],
            int(section["task_index"]),
            benchmark_seed=1234,
            env_seed=5678,
            max_episode_length=int(config.data["runtime"]["max_episode_length"]),
        )
        try:
            env.reset()
            for _ in range(10):
                action = np.random.uniform(-1.0, 1.0, env.action_space.shape)
                step = env.step(action)
                if step.last:
                    env.reset()
            print("Validated {}: {}".format(stage, json.dumps(metadata, sort_keys=True)))
        finally:
            env.close()


def _train_source(args) -> None:
    config = load_config(args.config)
    run_dir = run_training(
        config,
        "source",
        args.seed,
        Path(args.output_root).expanduser().resolve(),
        resume=args.resume,
        total_steps_override=args.total_steps,
        require_cuda=args.require_cuda,
    )
    print("Source run complete: {}".format(run_dir))


def _train_target(args) -> None:
    config = load_config(args.config)
    source_checkpoint = (
        Path(args.source_checkpoint).expanduser().resolve()
        if args.source_checkpoint
        else None
    )
    if args.condition != "scratch" and source_checkpoint is None:
        raise SystemExit("--source-checkpoint is required for transfer conditions")
    run_dir = run_training(
        config,
        "target",
        args.seed,
        Path(args.output_root).expanduser().resolve(),
        resume=args.resume,
        condition=args.condition,
        source_checkpoint_path=source_checkpoint,
        total_steps_override=args.total_steps,
        require_cuda=args.require_cuda,
    )
    print("Target run complete: {}".format(run_dir))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate-env")
    validate.add_argument("--config", required=True)
    validate.add_argument("--require-cuda", action="store_true")
    validate.set_defaults(func=validate_environment)

    source = subparsers.add_parser("train-source")
    source.add_argument("--config", required=True)
    source.add_argument("--seed", required=True, type=int, choices=(0, 1, 2))
    source.add_argument("--output-root", required=True)
    source.add_argument("--resume", default="auto", choices=("auto", "never", "required"))
    source.add_argument("--total-steps", type=int, default=None, help=argparse.SUPPRESS)
    source.add_argument("--require-cuda", action="store_true")
    source.set_defaults(func=_train_source)

    target = subparsers.add_parser("train-target")
    target.add_argument("--config", required=True)
    target.add_argument("--seed", required=True, type=int, choices=(0, 1, 2))
    target.add_argument(
        "--condition",
        required=True,
        choices=("scratch", "carry_all", "carry_actor_reset_critic"),
    )
    target.add_argument("--source-checkpoint")
    target.add_argument("--output-root", required=True)
    target.add_argument("--resume", default="auto", choices=("auto", "never", "required"))
    target.add_argument("--total-steps", type=int, default=None, help=argparse.SUPPRESS)
    target.add_argument("--require-cuda", action="store_true")
    target.set_defaults(func=_train_target)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
