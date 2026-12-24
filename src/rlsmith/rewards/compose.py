"""Composition and format rewards."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

Reward = Callable[[str, dict], float]


def combine(*rewards: Reward, weights: Sequence[float] | None = None) -> Reward:
    """A weighted sum (weights default to equal and summing to 1)."""
    if not rewards:
        raise ValueError("combine needs at least one reward")
    w = list(weights) if weights is not None else [1 / len(rewards)] * len(rewards)
    if len(w) != len(rewards):
        raise ValueError("one weight per reward")

    def reward(completion: str, row: dict) -> float:
        return sum(
            wi * float(r(completion, row)) for wi, r in zip(w, rewards, strict=True)
        )

    return reward


def gate(first: Reward, then: Reward, credit: float = 0.1) -> Reward:
    """0 unless `first` passes (>= 1); then credit + (1 - credit) * then."""

    def reward(completion: str, row: dict) -> float:
        if float(first(completion, row)) < 1.0:
            return 0.0
        return credit + (1 - credit) * float(then(completion, row))

    return reward


def regex(pattern: str, flags: int = re.S) -> Reward:
    """1.0 if the whole completion (stripped) matches the pattern."""
    rx = re.compile(pattern, flags)

    def reward(completion: str, row: dict) -> float:
        return 1.0 if rx.fullmatch(completion.strip()) else 0.0

    return reward


def contains(key: str, case: bool = False) -> Reward:
    """1.0 if row[key] appears in the completion."""

    def reward(completion: str, row: dict) -> float:
        a, b = str(row[key]), completion
        if not case:
            a, b = a.casefold(), b.casefold()
        return 1.0 if a and a in b else 0.0

    return reward
