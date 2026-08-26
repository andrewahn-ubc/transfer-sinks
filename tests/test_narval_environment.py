"""Regression tests for the Narval container build manifest."""

from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def _conda_package_names():
    manifest = yaml.safe_load(
        (ROOT / "apptainer" / "environment-narval.yml").read_text(
            encoding="utf-8"
        )
    )
    return {
        entry.split("=", 1)[0]
        for entry in manifest["dependencies"]
        if isinstance(entry, str)
    }


def test_scientific_environment_pins_are_preserved():
    manifest = yaml.safe_load(
        (ROOT / "apptainer" / "environment-narval.yml").read_text(
            encoding="utf-8"
        )
    )
    dependencies = manifest["dependencies"]
    pip_dependencies = next(
        item["pip"] for item in dependencies if isinstance(item, dict)
    )

    assert "python=3.7.15=h7a1cb2a_1" in dependencies
    assert (
        "--extra-index-url https://download.pytorch.org/whl/cu116"
        in pip_dependencies
    )
    assert "torch==1.13.1+cu116" in pip_dependencies
    assert "numpy==1.21.6" in pip_dependencies
    assert "gym==0.26.2" in pip_dependencies
    assert "metaworld==0.1.0" in pip_dependencies
    assert "mujoco==2.3.6" in pip_dependencies
    assert "mujoco-py==2.1.2.14" in pip_dependencies
    assert "ray==2.2.0" in pip_dependencies


def test_unpublished_deepmind_lab_is_not_requested_from_pypi():
    manifest = yaml.safe_load(
        (ROOT / "apptainer" / "environment-narval.yml").read_text(
            encoding="utf-8"
        )
    )
    pip_dependencies = next(
        item["pip"]
        for item in manifest["dependencies"]
        if isinstance(item, dict)
    )

    assert "deepmind-lab==1.0" not in pip_dependencies

    task_sampler = (
        ROOT / "garage" / "experiment" / "task_sampler.py"
    ).read_text(encoding="utf-8")
    assert "try:\n    import deepmind_lab\nexcept ImportError:" in task_sampler
    assert "if deepmind_lab is None:" in task_sampler


def test_unused_cuda_developer_stack_is_not_pinned():
    names = _conda_package_names()

    unused = {
        "cuda",
        "cuda-command-line-tools",
        "cuda-compiler",
        "cuda-cudart-dev",
        "cuda-libraries-dev",
        "cuda-nvcc",
        "cuda-nvprof",
        "cuda-samples",
        "cuda-toolkit",
        "cuda-tools",
        "cuda-visual-tools",
        "cudatoolkit",
        "nsight-compute",
        "pytorch",
        "pytorch-cuda",
    }
    assert names.isdisjoint(unused)
    assert not any(name.startswith("cuda-") for name in names)


def test_build_job_has_extended_cpu_only_time_limit():
    script = (ROOT / "scripts" / "slurm" / "build_container.sbatch").read_text(
        encoding="utf-8"
    )
    assert "#SBATCH --time=12:00:00" in script
    assert "#SBATCH --cpus-per-task=8" in script
    assert "#SBATCH --mem=32G" in script
    assert "#SBATCH --gpus" not in script
