"""Construction of the official Garage SAC implementation."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from garage.torch.algos.sac import SAC
from garage.torch.policies import TanhGaussianMLPPolicy
from garage.torch.q_functions import ContinuousMLPQFunction

from transfer_sink.replay import SeededPathBuffer


def _seed_torch(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_sac_initialization(config: Any, actor_seed: int, critic_seed: int):
    """Build modules and delegate all SAC losses/updates to upstream SAC."""
    from transfer_sink.conditions import TargetInitialization

    spec = config.runtime_env_spec
    if spec is None:
        raise RuntimeError("ExperimentConfig must be bound to an environment spec")
    algo_config = config.data["algorithm"]
    hidden_sizes = tuple(algo_config["hidden_sizes"])

    _seed_torch(actor_seed)
    actor = TanhGaussianMLPPolicy(
        env_spec=spec,
        n_tasks=1,
        hidden_sizes=hidden_sizes,
        hidden_nonlinearity=nn.ReLU,
        output_nonlinearity=None,
        min_std=np.exp(-20.0),
        max_std=np.exp(2.0),
        infer=False,
        adaptor=False,
        ReDo=False,
        no_stats=True,
    )

    _seed_torch(critic_seed)
    qf1 = ContinuousMLPQFunction(
        env_spec=spec,
        infer=False,
        hidden_sizes=hidden_sizes,
        hidden_nonlinearity=F.relu,
    )
    qf2 = ContinuousMLPQFunction(
        env_spec=spec,
        infer=False,
        hidden_sizes=hidden_sizes,
        hidden_nonlinearity=F.relu,
    )

    replay_seed = int(config.data["_runtime_seeds"]["replay_sampling"])
    replay = SeededPathBuffer(
        capacity_in_transitions=int(algo_config["replay_capacity"]),
        seed=replay_seed,
    )
    sac = SAC(
        env_spec=spec,
        policy=actor,
        qf1=qf1,
        qf2=qf2,
        replay_buffer=replay,
        sampler=None,
        seed=int(config.data["_runtime_seeds"]["experiment"]),
        gradient_steps_per_itr=1,
        fixed_alpha=None
        if algo_config["automatic_entropy_tuning"]
        else float(algo_config["fixed_alpha"]),
        discount=float(algo_config["gamma"]),
        buffer_batch_size=int(algo_config["batch_size"]),
        min_buffer_size=int(config.data["_runtime_initial_random_steps"]),
        target_update_tau=float(algo_config["target_tau"]),
        policy_lr=float(algo_config["actor_lr"]),
        qf_lr=float(algo_config["critic_lr"]),
        reward_scale=1.0,
        steps_per_epoch=1,
        num_evaluation_episodes=int(config.data["evaluation"]["episodes"]),
        eval_env=None,
        use_deterministic_evaluation=True,
        use_exploration=False,
        q_reset=False,
        policy_reset=False,
        first_task=None,
        use_wandb=False,
        infer=False,
        crelu=False,
        wasserstein=0,
        ReDo=False,
        no_stats=True,
    )
    # SAC constructor deep-copies the corresponding fresh online critics.
    initialization = TargetInitialization(
        agent=sac,
        actor=sac.policy,
        q1=sac._qf1,
        q2=sac._qf2,
        target_q1=sac._target_qf1,
        target_q2=sac._target_qf2,
        replay_buffer=replay,
        actor_optimizer=sac._policy_optimizer,
        q1_optimizer=sac._qf1_optimizer,
        q2_optimizer=sac._qf2_optimizer,
        entropy_optimizer=sac._alpha_optimizer,
        log_alpha=sac._log_alpha,
        training_step=0,
    )
    return initialization
