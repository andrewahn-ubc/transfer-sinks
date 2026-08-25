"""Runtime and provenance capture with no network access."""

from __future__ import annotations

import importlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict


PACKAGES = (
    "torch",
    "gym",
    "metaworld",
    "mujoco",
    "mujoco_py",
    "numpy",
    "pandas",
    "matplotlib",
    "yaml",
    "dowel",
    "akro",
)


def _package_version(name: str) -> str:
    try:
        module = importlib.import_module(name)
    except Exception as exc:  # version capture must not hide the original run
        return "unavailable: {}: {}".format(type(exc).__name__, exc)
    version = getattr(module, "__version__", None)
    if version is not None:
        return str(version)
    try:
        import importlib_metadata

        distribution_name = "PyYAML" if name == "yaml" else name
        return importlib_metadata.version(distribution_name)
    except Exception:
        return "installed (version attribute unavailable)"


def _git_output(repo_root: Path, *args: str) -> str:
    try:
        return subprocess.check_output(
            ["git"] + list(args),
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            universal_newlines=True,
        ).strip()
    except Exception:
        return "unavailable"


def collect_version_info(repo_root: Path = None) -> Dict[str, Any]:
    if repo_root is None:
        repo_root = Path(__file__).resolve().parents[1]
    packages = {name: _package_version(name) for name in PACKAGES}
    info: Dict[str, Any] = {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "packages": packages,
        "garage": "vendored from Reset-Distill",
        "git_commit": _git_output(repo_root, "rev-parse", "HEAD"),
        "git_describe": _git_output(repo_root, "describe", "--always", "--dirty"),
        "upstream_reset_distill_commit": "0fa3158f6f0f41631a57e27b6c3243cffe74f957",
    }
    try:
        import torch

        info["pytorch_cuda"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cudnn_version"] = (
            torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
        )
        if torch.cuda.is_available():
            info["cuda_device"] = torch.cuda.get_device_name(torch.cuda.current_device())
            info["cuda_device_count"] = torch.cuda.device_count()
    except Exception as exc:
        info["cuda_available"] = False
        info["torch_error"] = str(exc)
    return info


def write_version_info(path: Path, info: Dict[str, Any] = None) -> Dict[str, Any]:
    if info is None:
        info = collect_version_info()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(info, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return info
