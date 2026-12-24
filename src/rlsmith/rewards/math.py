"""Math answer rewards, from nanoserve's checker (rl/tasks.py, unchanged).

A completion's answer is its last \\boxed{...}, else its last number; both
sides are normalized the same way before an exact comparison.
"""

from __future__ import annotations

from collections.abc import Callable

from rlsmith._vendor.nanoserve.rl import tasks as _t


def exact_number(key: str = "answer") -> Callable[[str, dict], float]:
    """1.0 if the completion's final answer equals str(row[key]) after
    normalization (commas, "$", a trailing ".0")."""

    def reward(completion: str, row: dict) -> float:
        ans, _ = _t.extract(completion)
        return 1.0 if ans is not None and ans == _t.normalize(str(row[key])) else 0.0

    reward.__name__ = f"exact_number[{key}]"
    return reward


def boxed_math(key: str = "answer") -> Callable[[str, dict], float]:
    """MATH-style answers: the last \\boxed{} (else last number) against
    row[key], both through nanoserve's math_normalize (string equality after
    canonicalization, not symbolic equivalence)."""

    def reward(completion: str, row: dict) -> float:
        prob = _t.Problem("", _t.math_normalize(str(row[key])))
        return _t.math_reward(completion, prob)

    reward.__name__ = f"boxed_math[{key}]"
    return reward
