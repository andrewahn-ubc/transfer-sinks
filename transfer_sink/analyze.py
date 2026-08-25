"""Aggregate completed runs, plot individual seeds, and apply pilot gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from transfer_sink.config import CONDITIONS, PILOT_SEEDS
from transfer_sink.metrics import curve_metrics, paired_effects


COLORS = {
    "scratch": "#3366CC",
    "carry_all": "#CC3333",
    "carry_actor_reset_critic": "#2E8B57",
}


def _load_csv(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    if frame.empty:
        return None
    return frame


def _discover_config(run_root: Path) -> Dict[str, Any]:
    candidates = sorted(run_root.glob("source/seed_*/config.json"))
    candidates += sorted(run_root.glob("target/seed_*/*/config.json"))
    if not candidates:
        raise FileNotFoundError("No run config.json found under {}".format(run_root))
    with candidates[0].open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _collect(
    run_root: Path, config: Dict[str, Any]
) -> Tuple[Dict[int, pd.DataFrame], Dict[Tuple[int, str], pd.DataFrame], List[str]]:
    source_curves: Dict[int, pd.DataFrame] = {}
    target_curves: Dict[Tuple[int, str], pd.DataFrame] = {}
    incomplete: List[str] = []
    source_total = int(config["source"]["total_steps"])
    target_total = int(config["target"]["total_steps"])
    for seed in PILOT_SEEDS:
        source_path = run_root / "source" / "seed_{}".format(seed) / "metrics.csv"
        source = _load_csv(source_path)
        if source is None or int(source["env_step"].max()) < source_total:
            incomplete.append("source seed {}".format(seed))
        else:
            source_curves[seed] = source
        for condition in CONDITIONS:
            target_path = (
                run_root
                / "target"
                / "seed_{}".format(seed)
                / condition
                / "metrics.csv"
            )
            target = _load_csv(target_path)
            key = (seed, condition)
            if target is None or int(target["env_step"].max()) < target_total:
                incomplete.append("target seed {} {}".format(seed, condition))
            else:
                target_curves[key] = target
    return source_curves, target_curves, incomplete


def _per_seed_metrics(
    source_curves: Dict[int, pd.DataFrame],
    target_curves: Dict[Tuple[int, str], pd.DataFrame],
    config: Dict[str, Any],
) -> pd.DataFrame:
    target_total = int(config["target"]["total_steps"])
    rows: List[Dict[str, Any]] = []
    source_success = {
        seed: float(frame.sort_values("env_step")["success_mean"].iloc[-1])
        for seed, frame in source_curves.items()
    }
    for seed in PILOT_SEEDS:
        condition_results: Dict[str, Dict[str, Any]] = {}
        for condition in CONDITIONS:
            frame = target_curves.get((seed, condition))
            if frame is None:
                continue
            condition_results[condition] = curve_metrics(frame, target_total)
        effects = None
        if all(condition in condition_results for condition in CONDITIONS):
            effects = paired_effects(
                {
                    condition: condition_results[condition]["auc_success"]
                    for condition in CONDITIONS
                }
            )
        for condition, result in condition_results.items():
            row = {
                "seed": seed,
                "condition": condition,
                "source_final_success": source_success.get(seed, np.nan),
                **result,
                "sink_gap": effects["sink_gap"] if effects else np.nan,
                "critic_rescue": effects["critic_rescue"] if effects else np.nan,
                "rescue_fraction": (
                    effects["rescue_fraction"]
                    if effects and effects["rescue_fraction"] is not None
                    else np.nan
                ),
            }
            rows.append(row)
    return pd.DataFrame(rows)


def _summary_table(per_seed: pd.DataFrame) -> pd.DataFrame:
    if per_seed.empty:
        return per_seed
    numeric = (
        "source_final_success", "auc_success", "final_success", "best_success",
        "step_to_0_5", "step_to_0_8", "auc_return", "sink_gap",
        "critic_rescue", "rescue_fraction",
    )
    aggregate_rows: List[Dict[str, Any]] = []
    for condition in CONDITIONS:
        group = per_seed[per_seed["condition"] == condition]
        if group.empty:
            continue
        for statistic in ("mean", "std"):
            row: Dict[str, Any] = {"seed": statistic, "condition": condition}
            for column in numeric:
                values = pd.to_numeric(group[column], errors="coerce")
                row[column] = (
                    values.mean()
                    if statistic == "mean"
                    else values.std(ddof=1)
                )
            aggregate_rows.append(row)
    return pd.concat([per_seed, pd.DataFrame(aggregate_rows)], ignore_index=True)


def _plot_success_curves(
    target_curves: Dict[Tuple[int, str], pd.DataFrame], output: Path
) -> None:
    fig, axis = plt.subplots(figsize=(8, 5))
    for condition in CONDITIONS:
        curves = [
            frame[["env_step", "success_mean"]].rename(
                columns={"success_mean": "seed_{}".format(seed)}
            )
            for (seed, current), frame in sorted(target_curves.items())
            if current == condition
        ]
        if not curves:
            continue
        merged = curves[0]
        for curve in curves[1:]:
            merged = merged.merge(curve, on="env_step", how="inner")
        values = merged.drop(columns=["env_step"]).to_numpy(dtype=float)
        mean = values.mean(axis=1)
        axis.plot(
            merged["env_step"], mean, label=condition,
            color=COLORS[condition], linewidth=2,
        )
        if values.shape[1] >= 3:
            axis.fill_between(
                merged["env_step"], values.min(axis=1), values.max(axis=1),
                color=COLORS[condition], alpha=0.16,
                label="{} min/max (3 seeds)".format(condition),
            )
    axis.set_xlabel("Target environment steps")
    axis.set_ylabel("Success rate")
    axis.set_ylim(-0.02, 1.02)
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(str(output), dpi=180)
    plt.close(fig)


def _plot_paired_auc(per_seed: pd.DataFrame, output: Path) -> None:
    fig, axis = plt.subplots(figsize=(8, 5))
    x = np.arange(len(CONDITIONS))
    for seed in sorted(per_seed["seed"].unique()) if not per_seed.empty else []:
        group = per_seed[per_seed["seed"] == seed].set_index("condition")
        if not all(condition in group.index for condition in CONDITIONS):
            continue
        values = [float(group.loc[condition, "auc_success"]) for condition in CONDITIONS]
        axis.plot(x, values, marker="o", linewidth=1.5, label="seed {}".format(seed))
    axis.set_xticks(x)
    axis.set_xticklabels(CONDITIONS, rotation=12, ha="right")
    axis.set_ylabel("Normalized success AUC")
    axis.set_ylim(-0.02, 1.02)
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(str(output), dpi=180)
    plt.close(fig)


def _plot_source_curves(
    source_curves: Dict[int, pd.DataFrame], output: Path
) -> None:
    fig, axis = plt.subplots(figsize=(8, 5))
    for seed, frame in sorted(source_curves.items()):
        ordered = frame.sort_values("env_step")
        axis.plot(
            ordered["env_step"], ordered["success_mean"],
            label="source seed {}".format(seed), linewidth=1.8,
        )
    axis.set_xlabel("Source environment steps")
    axis.set_ylabel("Success rate")
    axis.set_ylim(-0.02, 1.02)
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(str(output), dpi=180)
    plt.close(fig)


def _gate_report(
    per_seed: pd.DataFrame,
    incomplete: List[str],
    run_root: Path,
) -> str:
    complete_seeds = []
    for seed in PILOT_SEEDS:
        group = per_seed[per_seed["seed"] == seed]
        if len(group) == len(CONDITIONS) and group["source_final_success"].notna().all():
            complete_seeds.append(seed)

    lines = ["# Transfer-sink pilot decision report", ""]
    if complete_seeds == [0]:
        lines.append(
            "> Warning: this report contains only the one-seed scientific screen; "
            "Gates A-D require the complete three-seed pilot."
        )
    elif complete_seeds == list(PILOT_SEEDS):
        lines.append(
            "> This report contains the complete three-seed pilot. Three seeds are "
            "a screen, not publication-level evidence."
        )
    else:
        lines.append(
            "> Warning: the run set is incomplete; gate results are not scientifically usable."
        )
    lines.extend(["", "## Completion", ""])
    lines.append("Complete paired seeds: {}".format(complete_seeds or "none"))
    lines.append("")
    lines.append("Incomplete runs: {}".format(", ".join(incomplete) if incomplete else "none"))

    seed_zero = per_seed[per_seed["seed"] == 0].set_index("condition")
    lines.extend(["", "## Seed-0 launch gate", ""])
    if all(condition in seed_zero.index for condition in CONDITIONS):
        source_success = float(seed_zero["source_final_success"].iloc[0])
        scratch_final = float(seed_zero.loc["scratch", "final_success"])
        sink_gap = float(seed_zero.loc["scratch", "sink_gap"])
        critic_rescue = float(seed_zero.loc["scratch", "critic_rescue"])
        checks = {
            "source final success >= 0.80": source_success >= 0.80,
            "scratch final success >= 0.70": scratch_final >= 0.70,
            "scratch minus carry_all AUC >= 0.10": sink_gap >= 0.10,
            "critic reset rescue AUC >= 0.05": critic_rescue >= 0.05,
        }
        for label, passed in checks.items():
            lines.append("- {}: **{}**".format(label, "PASS" if passed else "FAIL"))
        lines.append("")
        lines.append(
            "Seed-0 follow-up recommendation: **{}**".format(
                "LAUNCH CONFIRMATION" if all(checks.values()) else "PAUSE AND INSPECT"
            )
        )
    else:
        lines.append("Not evaluated: all three seed-0 target conditions are required.")

    lines.extend(["", "## Confirmation Gates A-D", ""])
    if complete_seeds == list(PILOT_SEEDS):
        one_per_seed = per_seed[per_seed["condition"] == "scratch"]
        source_values = one_per_seed["source_final_success"].astype(float)
        scratch = per_seed[per_seed["condition"] == "scratch"]
        gate_a = bool((source_values >= 0.80).all())
        gate_b = bool(
            scratch["final_success"].mean() >= 0.70
            and (scratch["final_success"] >= 0.60).sum() >= 2
        )
        sink_gaps = one_per_seed["sink_gap"].astype(float)
        rescues = one_per_seed["critic_rescue"].astype(float)
        gate_c = bool(sink_gaps.mean() >= 0.15 and (sink_gaps >= 0.10).sum() >= 2)
        gate_d = bool(rescues.mean() >= 0.10 and (rescues > 0).sum() >= 2)
        lines.append("- Gate A — source training worked: **{}**".format("PASS" if gate_a else "FAIL"))
        lines.append("- Gate B — target learnable from scratch: **{}**".format("PASS" if gate_b else "FAIL"))
        lines.append("- Gate C — sink-like transfer reproduced: **{}**".format("PASS" if gate_c else "FAIL"))
        lines.append("- Gate D — critic reset meaningful rescue: **{}**".format("PASS" if gate_d else "FAIL"))
    else:
        for gate in ("A", "B", "C", "D"):
            lines.append("- Gate {}: **NOT EVALUATED — complete three-seed pilot required**".format(gate))

    lines.extend(["", "## Per-seed effects", ""])
    if per_seed.empty:
        lines.append("No complete target curves.")
    else:
        for seed in sorted(per_seed["seed"].unique()):
            group = per_seed[per_seed["seed"] == seed].set_index("condition")
            lines.append("### Seed {}".format(seed))
            lines.append("")
            for condition in CONDITIONS:
                if condition in group.index:
                    lines.append(
                        "- `{}` success AUC: {:.4f}".format(
                            condition, float(group.loc[condition, "auc_success"])
                        )
                    )
            if "scratch" in group.index:
                gap = float(group.loc["scratch", "sink_gap"])
                rescue = float(group.loc["scratch", "critic_rescue"])
                fraction = group.loc["scratch", "rescue_fraction"]
                lines.append("- Sink gap: {:.4f}".format(gap))
                lines.append("- Critic rescue: {:.4f}".format(rescue))
                lines.append(
                    "- Rescue fraction: {}".format(
                        "not_applicable" if pd.isna(fraction) else "{:.4f}".format(float(fraction))
                    )
                )
            lines.append("")

    version_paths = sorted(run_root.glob("source/seed_*/versions.json"))
    lines.extend(["## Provenance", ""])
    if version_paths:
        with version_paths[0].open("r", encoding="utf-8") as handle:
            versions = json.load(handle)
        lines.append("- Git commit: `{}`".format(versions.get("git_commit", "unavailable")))
        lines.append(
            "- Upstream Reset-Distill commit: `{}`".format(
                versions.get("upstream_reset_distill_commit", "unavailable")
            )
        )
        for name, version in sorted(versions.get("packages", {}).items()):
            lines.append("- {}: `{}`".format(name, version))
    else:
        lines.append("No versions.json was found.")
    lines.extend(
        [
            "",
            "This pilot tests one reported transition. It does not establish a general "
            "transfer-sink phenomenon or a publication-level statistical claim.",
            "",
        ]
    )
    return "\n".join(lines)


def analyze(run_root: Path, output_dir: Path) -> None:
    config = _discover_config(run_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    source_curves, target_curves, incomplete = _collect(run_root, config)
    per_seed = _per_seed_metrics(source_curves, target_curves, config)
    summary = _summary_table(per_seed)
    per_seed.to_csv(output_dir / "per_seed_metrics.csv", index=False)
    summary.to_csv(output_dir / "summary_table.csv", index=False)
    with (output_dir / "summary_table.md").open("w", encoding="utf-8") as handle:
        handle.write(summary.to_markdown(index=False) if not summary.empty else "No complete runs.\n")
        handle.write("\n")
    _plot_success_curves(target_curves, output_dir / "success_curves.png")
    _plot_paired_auc(per_seed, output_dir / "paired_auc.png")
    _plot_source_curves(source_curves, output_dir / "source_learning_curves.png")
    report = _gate_report(per_seed, incomplete, run_root)
    with (output_dir / "decision_report.md").open("w", encoding="utf-8") as handle:
        handle.write(report)
    print("Analysis written to {}".format(output_dir))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    analyze(
        Path(args.run_root).expanduser().resolve(),
        Path(args.output_dir).expanduser().resolve(),
    )


if __name__ == "__main__":
    main()
