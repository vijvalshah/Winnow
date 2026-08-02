"""Reservoir replay buffer (DESIGN.md §9.3).

Mitigates catastrophic forgetting when fine-tuning heads on recent data
only — sample across the full history, not just what arrived this week.
Standard reservoir sampling (Vitter, 1985): each new item has capacity/n
probability of displacing a random existing item, giving every item seen
so far an equal chance of being in the final sample regardless of when it
arrived — no timestamp bookkeeping required.
"""

from __future__ import annotations

import random
from typing import Generic, TypeVar

T = TypeVar("T")


class ReservoirBuffer(Generic[T]):
    def __init__(self, capacity: int, seed: int | None = None):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._buffer: list[T] = []
        self._n_seen = 0
        self._rng = random.Random(seed)

    def add(self, item: T) -> None:
        self._n_seen += 1
        if len(self._buffer) < self.capacity:
            self._buffer.append(item)
            return
        j = self._rng.randint(0, self._n_seen - 1)
        if j < self.capacity:
            self._buffer[j] = item

    def extend(self, items: list[T]) -> None:
        for item in items:
            self.add(item)

    def sample(self, n: int) -> list[T]:
        n = min(n, len(self._buffer))
        return self._rng.sample(self._buffer, n)

    def __len__(self) -> int:
        return len(self._buffer)

    @property
    def n_seen(self) -> int:
        return self._n_seen
