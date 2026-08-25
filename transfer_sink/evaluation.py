"""Deterministic, replay-free policy evaluation."""

from __future__ import annotations

from typing import Any, Callable, Dict, List

import numpy as np
import torch

from garage.torch import np_to_torch

from transfer_sink.tasks import reseed_environment


def deterministic_action(policy: Any, observation: np.ndarray) -> np.ndarray:
    """Return the actor distribution mean without consuming the training RNG."""
    tensor = np_to_torch(np.asarray(observation)).unsqueeze(0)
    with torch.no_grad():
        distribution, _ = policy(tensor, seq_idx=0)
        action = distribution.mean[0]
    return action.detach().cpu().numpy()


def evaluate_policy(
    policy: Any,
    env_factory: Callable[[], Any],
    episodes: int,
    max_episode_length: int,
    episode_seed_base: int,
) -> Dict[str, float]:
    """Evaluate with max-over-episode success and undiscounted return."""
    was_training = policy.training
    policy.eval()
    successes: List[float] = []
    returns: List[float] = []
    env = env_factory()
    try:
        for episode_index in range(episodes):
            reseed_environment(env, episode_seed_base + episode_index)
            observation, _ = env.reset()
            episode_return = 0.0
            episode_success = 0.0
            for _ in range(max_episode_length):
                action = deterministic_action(policy, observation)
                step = env.step(action)
                episode_return += float(step.reward)
                episode_success = max(
                    episode_success, float(step.env_info.get("success", 0.0))
                )
                observation = step.observation
                if step.last:
                    break
            successes.append(episode_success)
            returns.append(episode_return)
    finally:
        env.close()
        policy.train(was_training)

    return {
        "success_mean": float(np.mean(successes)),
        "success_std": float(np.std(successes)),
        "return_mean": float(np.mean(returns)),
        "return_std": float(np.std(returns)),
    }
