import copy

import numpy as np
import torch

from conftest import modules_equal, tiny_factory
from transfer_sink.checkpointing import (
    atomic_torch_save,
    load_checkpoint,
    restore_training_checkpoint,
    training_checkpoint,
)


def _one_update(initialization):
    loss = sum((parameter ** 2).sum() for parameter in initialization.actor.parameters())
    initialization.actor_optimizer.zero_grad()
    loss.backward()
    initialization.actor_optimizer.step()
    alpha_loss = initialization.log_alpha.pow(2).sum()
    initialization.entropy_optimizer.zero_grad()
    alpha_loss.backward()
    initialization.entropy_optimizer.step()


def test_checkpoint_resume_restores_step_outputs_and_rng(tmp_path, fake_config):
    original = tiny_factory(fake_config, 10, 20)
    original.replay_buffer.values.extend([1, 2, 3])
    _one_update(original)
    warmup = np.random.RandomState(99)
    warmup.uniform(size=5)
    payload = training_checkpoint(
        original,
        {"stage": "target", "seed": 0},
        completed_steps=12,
        warmup_rng=warmup,
        last_losses={"actor_loss": 1.0, "q1_loss": 2.0, "q2_loss": 3.0},
    )
    path = tmp_path / "checkpoints" / "latest.pt"
    atomic_torch_save(payload, path)
    assert path.exists()

    resumed = tiny_factory(fake_config, 10, 20)
    resumed_warmup = np.random.RandomState(99)
    losses = restore_training_checkpoint(
        resumed, load_checkpoint(path), resumed_warmup
    )
    assert resumed.training_step == 12
    assert resumed.agent.global_step == 12
    assert resumed.replay_buffer.values == [1, 2, 3]
    assert modules_equal(resumed.actor, original.actor)
    assert losses["q2_loss"] == 3.0
    assert resumed_warmup.uniform() == warmup.uniform()
