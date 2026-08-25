"""Small Torch-only fixtures; MetaWorld is not needed for transfer semantics."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from transfer_sink.conditions import TargetInitialization, network_hashes


class FakeReplay:
    def __init__(self):
        self.values = []
        self.rng = np.random.RandomState(123)

    @property
    def n_transitions_stored(self):
        return len(self.values)

    def checkpoint_state(self):
        return {
            "values": list(self.values),
            "rng_state": self.rng.get_state(),
        }

    def restore_checkpoint_state(self, state):
        self.values = list(state["values"])
        self.rng.set_state(state["rng_state"])


def tiny_factory(config, actor_seed, critic_seed):
    torch.manual_seed(actor_seed)
    actor = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.ReLU(), torch.nn.Linear(4, 2))
    torch.manual_seed(critic_seed)
    q1 = torch.nn.Sequential(torch.nn.Linear(5, 4), torch.nn.ReLU(), torch.nn.Linear(4, 1))
    q2 = torch.nn.Sequential(torch.nn.Linear(5, 4), torch.nn.ReLU(), torch.nn.Linear(4, 1))
    target_q1 = copy.deepcopy(q1)
    target_q2 = copy.deepcopy(q2)
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)
    q1_optimizer = torch.optim.Adam(q1.parameters(), lr=3e-4)
    q2_optimizer = torch.optim.Adam(q2.parameters(), lr=3e-4)
    log_alpha = torch.tensor([0.0], requires_grad=True)
    entropy_optimizer = torch.optim.Adam([log_alpha], lr=3e-4)
    agent = SimpleNamespace(global_step=0)
    return TargetInitialization(
        agent=agent,
        actor=actor,
        q1=q1,
        q2=q2,
        target_q1=target_q1,
        target_q2=target_q2,
        replay_buffer=FakeReplay(),
        actor_optimizer=actor_optimizer,
        q1_optimizer=q1_optimizer,
        q2_optimizer=q2_optimizer,
        entropy_optimizer=entropy_optimizer,
        log_alpha=log_alpha,
        training_step=0,
    )


def fill_module(module, value):
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.fill_(value)


@pytest.fixture
def fake_config():
    return SimpleNamespace(module_factory=tiny_factory)


@pytest.fixture
def source_checkpoint(fake_config):
    source = tiny_factory(fake_config, 30000, 40000)
    for value, module in enumerate(source.networks.values(), start=1):
        fill_module(module, float(value))
    return {
        "format_version": 1,
        "checkpoint_type": "source_final",
        "networks": {
            name: copy.deepcopy(module.state_dict())
            for name, module in source.networks.items()
        },
        "network_hashes": network_hashes(source),
        "metadata": {"stage": "source", "seed": 0},
    }


def modules_equal(left, right):
    return all(
        torch.equal(left.state_dict()[name], right.state_dict()[name])
        for name in left.state_dict()
    )
