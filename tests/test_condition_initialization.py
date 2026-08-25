import copy

import torch

from conftest import modules_equal, tiny_factory
from transfer_sink.conditions import initialize_target_agent


def _state_module_like(module, state):
    result = copy.deepcopy(module)
    result.load_state_dict(state)
    return result


def test_carry_all_loads_all_five_networks(fake_config, source_checkpoint):
    initialized = initialize_target_agent("carry_all", source_checkpoint, 0, fake_config)
    for name, module in initialized.networks.items():
        expected = _state_module_like(module, source_checkpoint["networks"][name])
        assert modules_equal(module, expected), name


def test_carry_actor_reset_critic(fake_config, source_checkpoint):
    initialized = initialize_target_agent(
        "carry_actor_reset_critic", source_checkpoint, 0, fake_config
    )
    source_actor = _state_module_like(
        initialized.actor, source_checkpoint["networks"]["actor"]
    )
    source_q1 = _state_module_like(initialized.q1, source_checkpoint["networks"]["q1"])
    source_q2 = _state_module_like(initialized.q2, source_checkpoint["networks"]["q2"])
    assert modules_equal(initialized.actor, source_actor)
    assert not modules_equal(initialized.q1, source_q1)
    assert not modules_equal(initialized.q2, source_q2)
    assert modules_equal(initialized.target_q1, initialized.q1)
    assert modules_equal(initialized.target_q2, initialized.q2)


def test_matched_fresh_critic_initialization(fake_config, source_checkpoint):
    scratch = initialize_target_agent("scratch", None, 0, fake_config)
    reset = initialize_target_agent(
        "carry_actor_reset_critic", source_checkpoint, 0, fake_config
    )
    assert modules_equal(scratch.q1, reset.q1)
    assert modules_equal(scratch.q2, reset.q2)
    assert modules_equal(scratch.target_q1, reset.target_q1)
    assert modules_equal(scratch.target_q2, reset.target_q2)


def test_target_q2_is_not_loaded_from_target_q1(fake_config, source_checkpoint):
    initialized = initialize_target_agent("carry_all", source_checkpoint, 0, fake_config)
    expected_q2 = _state_module_like(
        initialized.target_q2, source_checkpoint["networks"]["target_q2"]
    )
    wrong_q1 = _state_module_like(
        initialized.target_q2, source_checkpoint["networks"]["target_q1"]
    )
    assert modules_equal(initialized.target_q2, expected_q2)
    assert not modules_equal(initialized.target_q2, wrong_q1)
