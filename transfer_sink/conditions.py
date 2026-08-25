"""Explicit actor/critic transfer conditions and reset audits."""

from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class TargetInitialization:
    agent: Any
    actor: Any
    q1: Any
    q2: Any
    target_q1: Any
    target_q2: Any
    replay_buffer: Any
    actor_optimizer: Any
    q1_optimizer: Any
    q2_optimizer: Any
    entropy_optimizer: Any
    log_alpha: Any
    training_step: int = 0
    audit: Dict[str, Any] = field(default_factory=dict)

    @property
    def networks(self) -> Dict[str, Any]:
        return {
            "actor": self.actor,
            "q1": self.q1,
            "q2": self.q2,
            "target_q1": self.target_q1,
            "target_q2": self.target_q2,
        }


def _build_fresh_agent(config, actor_seed: int, critic_seed: int):
    if config.module_factory is not None:
        return config.module_factory(config, actor_seed, critic_seed)
    from transfer_sink.agent import build_sac_initialization

    return build_sac_initialization(config, actor_seed, critic_seed)


def _load_network(module: Any, state: Dict[str, Any], name: str) -> None:
    if state is None:
        raise ValueError("Source checkpoint is missing network {!r}".format(name))
    module.load_state_dict(state, strict=True)


def _state_hash(module: Any) -> str:
    """Stable tensor-content hash used for the step-zero transfer audit."""
    digest = hashlib.sha256()
    state = module.state_dict()
    for name in sorted(state):
        value = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def network_hashes(initialization: TargetInitialization) -> Dict[str, str]:
    return {
        name: _state_hash(module)
        for name, module in initialization.networks.items()
    }


def _optimizer_is_fresh(optimizer: Any) -> bool:
    return len(optimizer.state) == 0


def assert_fresh_target_state(initialization: TargetInitialization) -> None:
    if initialization.replay_buffer.n_transitions_stored != 0:
        raise AssertionError("Target replay buffer is not empty")
    optimizers = (
        initialization.actor_optimizer,
        initialization.q1_optimizer,
        initialization.q2_optimizer,
        initialization.entropy_optimizer,
    )
    if not all(_optimizer_is_fresh(optimizer) for optimizer in optimizers):
        raise AssertionError("A target optimizer contains inherited state")
    if initialization.training_step != 0:
        raise AssertionError("Target training counter did not start at zero")


def initialize_target_agent(
    condition: str,
    source_checkpoint: Optional[Dict[str, Any]],
    experiment_seed: int,
    config: Any,
) -> TargetInitialization:
    """Initialize exactly one of the three pre-registered target conditions."""
    if condition not in ("scratch", "carry_all", "carry_actor_reset_critic"):
        raise ValueError("Unsupported MVP condition: {}".format(condition))
    if condition != "scratch" and source_checkpoint is None:
        raise ValueError("{} requires a source checkpoint".format(condition))

    actor_seed = 10_000 + experiment_seed
    critic_seed = 20_000 + experiment_seed
    initialization = _build_fresh_agent(config, actor_seed, critic_seed)

    # Enforce corresponding online/target equality even if a future builder changes.
    initialization.target_q1.load_state_dict(
        copy.deepcopy(initialization.q1.state_dict()), strict=True
    )
    initialization.target_q2.load_state_dict(
        copy.deepcopy(initialization.q2.state_dict()), strict=True
    )
    fresh_hashes = network_hashes(initialization)

    source_hashes = None
    if source_checkpoint is not None:
        source_networks = source_checkpoint.get("networks", {})
        source_hashes = {}
        for name, state in source_networks.items():
            # Hashes are recalculated after loading below; checkpoint hashes remain audit data.
            source_hashes[name] = source_checkpoint.get("network_hashes", {}).get(name)

        if condition in ("carry_all", "carry_actor_reset_critic"):
            _load_network(initialization.actor, source_networks.get("actor"), "actor")
        if condition == "carry_all":
            _load_network(initialization.q1, source_networks.get("q1"), "q1")
            _load_network(initialization.q2, source_networks.get("q2"), "q2")
            _load_network(
                initialization.target_q1,
                source_networks.get("target_q1"),
                "target_q1",
            )
            _load_network(
                initialization.target_q2,
                source_networks.get("target_q2"),
                "target_q2",
            )

    assert_fresh_target_state(initialization)
    initialized_hashes = network_hashes(initialization)
    matches_source = {
        name: (
            initialized_hashes[name] == source_hashes.get(name)
            if source_hashes and source_hashes.get(name)
            else None
        )
        for name in initialized_hashes
    }
    target_matches_online = {
        "q1": initialized_hashes["target_q1"] == initialized_hashes["q1"],
        "q2": initialized_hashes["target_q2"] == initialized_hashes["q2"],
    }
    fresh_critic_match = {
        name: initialized_hashes[name] == fresh_hashes[name]
        for name in ("q1", "q2", "target_q1", "target_q2")
    }

    if condition == "carry_all" and not all(
        matches_source[name] for name in initialized_hashes
    ):
        raise AssertionError("carry_all did not load all five source networks")
    if condition == "carry_actor_reset_critic":
        if not matches_source["actor"]:
            raise AssertionError("carry_actor_reset_critic did not load source actor")
        if not all(fresh_critic_match.values()) or not all(target_matches_online.values()):
            raise AssertionError("Critic reset did not preserve matched fresh critics")
    if condition == "scratch":
        if not all(fresh_critic_match.values()) or not all(target_matches_online.values()):
            raise AssertionError("Scratch critics are not matched to fresh targets")

    initialization.audit = {
        "condition": condition,
        "experiment_seed": experiment_seed,
        "fresh_actor_seed": actor_seed,
        "fresh_critic_seed": critic_seed,
        "fresh_hashes_before_transfer": fresh_hashes,
        "initialized_hashes": initialized_hashes,
        "source_checkpoint_hashes": source_hashes,
        "matches_source": matches_source,
        "fresh_critic_match": fresh_critic_match,
        "target_matches_online": target_matches_online,
        "replay_size": initialization.replay_buffer.n_transitions_stored,
        "optimizer_states_empty": {
            "actor": _optimizer_is_fresh(initialization.actor_optimizer),
            "q1": _optimizer_is_fresh(initialization.q1_optimizer),
            "q2": _optimizer_is_fresh(initialization.q2_optimizer),
            "entropy": _optimizer_is_fresh(initialization.entropy_optimizer),
        },
        "training_step": initialization.training_step,
        "initial_log_alpha": float(initialization.log_alpha.detach().cpu().item()),
    }
    return initialization
