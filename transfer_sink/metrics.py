"""Metric calculations and paired pilot effects."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

import numpy as np


def trapezoid_auc(values: Iterable[float], steps: Iterable[int], total_steps: int) -> float:
    values_array = np.asarray(list(values), dtype=float)
    steps_array = np.asarray(list(steps), dtype=float)
    if len(values_array) != len(steps_array) or len(values_array) < 2:
        raise ValueError("AUC requires at least two aligned evaluation points")
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    integrate = getattr(np, "trapezoid", np.trapz)
    return float(integrate(values_array, steps_array) / float(total_steps))


def first_step_at(
    values: Iterable[float], steps: Iterable[int], threshold: float
) -> Optional[int]:
    for value, step in zip(values, steps):
        if float(value) >= threshold:
            return int(step)
    return None


def curve_metrics(frame: Any, total_steps: int) -> Dict[str, Any]:
    ordered = frame.sort_values("env_step")
    steps = ordered["env_step"].astype(int).to_numpy()
    successes = ordered["success_mean"].astype(float).to_numpy()
    returns = ordered["return_mean"].astype(float).to_numpy()
    return {
        "auc_success": trapezoid_auc(successes, steps, total_steps),
        "final_success": float(np.mean(successes[-5:])),
        "best_success": float(np.max(successes)),
        "step_to_0_5": first_step_at(successes, steps, 0.5),
        "step_to_0_8": first_step_at(successes, steps, 0.8),
        "auc_return": trapezoid_auc(returns, steps, total_steps),
    }


def paired_effects(condition_auc: Dict[str, float]) -> Dict[str, Any]:
    scratch = float(condition_auc["scratch"])
    carry_all = float(condition_auc["carry_all"])
    reset_critic = float(condition_auc["carry_actor_reset_critic"])
    sink_gap = scratch - carry_all
    critic_rescue = reset_critic - carry_all
    rescue_fraction = critic_rescue / sink_gap if sink_gap > 0 else None
    return {
        "sink_gap": sink_gap,
        "critic_rescue": critic_rescue,
        "rescue_fraction": rescue_fraction,
    }
