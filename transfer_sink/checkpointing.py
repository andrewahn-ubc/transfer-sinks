"""Structured network checkpoints and resumable training snapshots."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

from transfer_sink.conditions import TargetInitialization, network_hashes


FORMAT_VERSION = 1


def _network_states(initialization: TargetInitialization) -> Dict[str, Any]:
    return {
        name: module.state_dict()
        for name, module in initialization.networks.items()
    }


def source_checkpoint(
    initialization: TargetInitialization,
    metadata: Dict[str, Any],
    final_metrics: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "format_version": FORMAT_VERSION,
        "checkpoint_type": "source_final",
        "networks": _network_states(initialization),
        "network_hashes": network_hashes(initialization),
        "metadata": metadata,
        "final_evaluation": final_metrics,
    }


def training_checkpoint(
    initialization: TargetInitialization,
    metadata: Dict[str, Any],
    completed_steps: int,
    warmup_rng: np.random.RandomState,
    last_losses: Dict[str, Optional[float]],
) -> Dict[str, Any]:
    checkpoint: Dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "checkpoint_type": "training_resume",
        "networks": _network_states(initialization),
        "network_hashes": network_hashes(initialization),
        "metadata": metadata,
        "completed_steps": int(completed_steps),
        "optimizers": {
            "actor": initialization.actor_optimizer.state_dict(),
            "q1": initialization.q1_optimizer.state_dict(),
            "q2": initialization.q2_optimizer.state_dict(),
            "entropy": initialization.entropy_optimizer.state_dict(),
        },
        "log_alpha": initialization.log_alpha.detach().cpu(),
        "replay": initialization.replay_buffer.checkpoint_state(),
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "warmup": warmup_rng.get_state(),
        },
        "last_losses": last_losses,
    }
    if torch.cuda.is_available():
        checkpoint["rng"]["torch_cuda"] = torch.cuda.get_rng_state_all()
    return checkpoint


def atomic_torch_save(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, str(temporary))
    os.replace(str(temporary), str(path))


def load_checkpoint(path: Path, device: Any = "cpu") -> Dict[str, Any]:
    try:
        # PyTorch 2.6+ defaults to weights_only=True, but resume snapshots also
        # contain NumPy/Python RNG tuples and replay arrays. PyTorch 1.13 does
        # not expose this keyword, hence the compatibility fallback.
        checkpoint = torch.load(str(path), map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(str(path), map_location=device)
    if checkpoint.get("format_version") != FORMAT_VERSION:
        raise ValueError("Unsupported checkpoint format in {}".format(path))
    return checkpoint


def restore_training_checkpoint(
    initialization: TargetInitialization,
    checkpoint: Dict[str, Any],
    warmup_rng: np.random.RandomState,
) -> Dict[str, Any]:
    for name, module in initialization.networks.items():
        module.load_state_dict(checkpoint["networks"][name], strict=True)
    initialization.actor_optimizer.load_state_dict(checkpoint["optimizers"]["actor"])
    initialization.q1_optimizer.load_state_dict(checkpoint["optimizers"]["q1"])
    initialization.q2_optimizer.load_state_dict(checkpoint["optimizers"]["q2"])
    initialization.log_alpha.data.copy_(
        checkpoint["log_alpha"].to(initialization.log_alpha.device)
    )
    initialization.entropy_optimizer.load_state_dict(
        checkpoint["optimizers"]["entropy"]
    )
    initialization.replay_buffer.restore_checkpoint_state(checkpoint["replay"])
    random.setstate(checkpoint["rng"]["python"])
    np.random.set_state(checkpoint["rng"]["numpy"])
    torch.set_rng_state(checkpoint["rng"]["torch"].cpu())
    if torch.cuda.is_available() and "torch_cuda" in checkpoint["rng"]:
        torch.cuda.set_rng_state_all(checkpoint["rng"]["torch_cuda"])
    warmup_rng.set_state(checkpoint["rng"]["warmup"])
    initialization.training_step = int(checkpoint["completed_steps"])
    initialization.agent.global_step = int(checkpoint["completed_steps"])
    return checkpoint.get("last_losses", {})
