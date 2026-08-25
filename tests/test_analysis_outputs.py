import json
from pathlib import Path

import pandas as pd

from transfer_sink.analyze import analyze
from transfer_sink.config import load_config


def _write_metrics(path, stage, condition, successes):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {
            "stage": [stage] * 3,
            "seed": [0] * 3,
            "condition": [condition] * 3,
            "source_task": ["sweep-into-v2"] * 3,
            "target_task": ["push-wall-v2" if stage == "target" else ""] * 3,
            "env_step": [0, 10000, 20000],
            "eval_index": [0, 1, 2],
            "success_mean": successes,
            "success_std": [0.0] * 3,
            "return_mean": [0.0, 1.0, 2.0],
            "return_std": [0.0] * 3,
        }
    )
    frame.to_csv(path, index=False)


def test_smoke_config_and_required_analysis_outputs(tmp_path):
    config_path = Path(__file__).resolve().parents[1] / "configs" / "transfer_sink_smoke.yaml"
    config = load_config(str(config_path))
    assert config.is_smoke
    assert config.total_steps("target") == 20000

    run_root = tmp_path / "runs"
    source_dir = run_root / "source" / "seed_0"
    source_dir.mkdir(parents=True)
    with (source_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config.data, handle)
    with (source_dir / "versions.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "git_commit": "test-commit",
                "upstream_reset_distill_commit": "upstream-test",
                "packages": {"torch": "test"},
            },
            handle,
        )
    _write_metrics(source_dir / "metrics.csv", "source", "source", [0.0, 0.9, 0.9])
    curves = {
        "scratch": [0.0, 0.8, 0.9],
        "carry_all": [0.0, 0.1, 0.2],
        "carry_actor_reset_critic": [0.0, 0.6, 0.8],
    }
    for condition, successes in curves.items():
        _write_metrics(
            run_root / "target" / "seed_0" / condition / "metrics.csv",
            "target",
            condition,
            successes,
        )

    output = run_root / "analysis"
    analyze(run_root, output)
    required = (
        "success_curves.png",
        "paired_auc.png",
        "source_learning_curves.png",
        "summary_table.csv",
        "summary_table.md",
        "per_seed_metrics.csv",
        "decision_report.md",
    )
    assert all((output / name).exists() for name in required)
    report = (output / "decision_report.md").read_text(encoding="utf-8")
    assert "one-seed scientific screen" in report
    assert "Gate A" in report and "NOT EVALUATED" in report
    assert "p-value" not in report
