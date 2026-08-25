"""Replay buffer with an isolated, checkpointable sampling RNG."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

class SeededPathBuffer:
    """Compact ring replay with sampling detached from global NumPy RNG.

    The upstream PathBuffer stores path-range bookkeeping. This runner inserts
    one transition before each update, so retaining a million one-step path
    objects would waste substantial memory. SAC only consumes the interface
    implemented here: add_path, sample_transitions, size, clear, and export.
    """

    def __init__(self, capacity_in_transitions: int, seed: int):
        self._capacity = int(capacity_in_transitions)
        self._transitions_stored = 0
        self._next_index = 0
        self._buffer: Dict[str, np.ndarray] = {}
        self.rng = np.random.RandomState(seed)

    @property
    def n_transitions_stored(self) -> int:
        return self._transitions_stored

    def add_path(self, path: Dict[str, np.ndarray]) -> None:
        if not path:
            raise ValueError("Nothing in path")
        lengths = {len(value) for value in path.values()}
        if len(lengths) != 1:
            raise ValueError("Path arrays have inconsistent lengths")
        path_length = lengths.pop()
        if path_length <= 0 or path_length > self._capacity:
            raise ValueError("Invalid path length: {}".format(path_length))
        for key, value in path.items():
            array = np.asarray(value)
            if array.ndim != 2:
                raise ValueError("Replay array {} must be two-dimensional".format(key))
            if key not in self._buffer:
                self._buffer[key] = np.zeros(
                    (self._capacity, array.shape[1]), dtype=array.dtype
                )
            elif self._buffer[key].shape[1] != array.shape[1]:
                raise ValueError("Replay array {} has the wrong shape".format(key))
        indices = (np.arange(path_length) + self._next_index) % self._capacity
        for key, value in path.items():
            self._buffer[key][indices] = value
        self._next_index = int((self._next_index + path_length) % self._capacity)
        self._transitions_stored = min(
            self._capacity, self._transitions_stored + path_length
        )

    def sample_transitions(self, batch_size: int, idx=None):
        if idx is None:
            idx = self.rng.randint(self._transitions_stored, size=batch_size)
        return {key: value[idx] for key, value in self._buffer.items()}

    def get_all_transitions(self) -> Dict[str, np.ndarray]:
        if self._transitions_stored < self._capacity:
            indices = np.arange(self._transitions_stored)
        else:
            # Preserve chronological order so resume reconstructs the same ring.
            indices = (np.arange(self._capacity) + self._next_index) % self._capacity
        return {key: value[indices].copy() for key, value in self._buffer.items()}

    def clear(self) -> None:
        self._transitions_stored = 0
        self._next_index = 0
        self._buffer = {}

    def checkpoint_state(self) -> Dict[str, Any]:
        return {
            "capacity": self._capacity,
            "size": self._transitions_stored,
            "next_index": self._next_index,
            "buffer": {
                key: value.copy() for key, value in self._buffer.items()
            },
            "rng_state": self.rng.get_state(),
        }

    def restore_checkpoint_state(self, state: Dict[str, Any]) -> None:
        self.clear()
        if int(state["capacity"]) != self._capacity:
            raise ValueError("Replay capacity differs from checkpoint")
        self._transitions_stored = int(state["size"])
        self._next_index = int(state["next_index"])
        self._buffer = {
            key: np.asarray(value).copy()
            for key, value in state.get("buffer", {}).items()
        }
        self.rng.set_state(state["rng_state"])
