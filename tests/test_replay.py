import numpy as np

from transfer_sink.replay import SeededPathBuffer


def _path(values):
    values = np.asarray(values, dtype=np.float32).reshape(-1, 1)
    return {"observation": values, "action": values + 10.0}


def test_ring_replay_wrap_and_exact_restore():
    replay = SeededPathBuffer(capacity_in_transitions=4, seed=7)
    replay.add_path(_path([0, 1, 2]))
    replay.add_path(_path([3, 4]))
    assert replay.n_transitions_stored == 4
    state = replay.checkpoint_state()
    expected = replay.sample_transitions(6)

    restored = SeededPathBuffer(capacity_in_transitions=4, seed=999)
    restored.restore_checkpoint_state(state)
    actual = restored.sample_transitions(6)
    assert restored.n_transitions_stored == 4
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])
