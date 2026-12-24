"""The `math` example: GSM8K grade-school math, zero-RL from a base model.

Data, template and checker are nanoserve's (rl/data.py, rl/tasks.py,
unchanged): OpenAI's GSM8K files (MIT) fetched once and checked against
pinned sha256s; train 7,473 problems, held-out = the 1,319 test problems.
"""

from __future__ import annotations

from rlsmith._vendor.nanoserve.rl import data as _data
from rlsmith._vendor.nanoserve.rl import tasks as _tasks

STOPS = ("\nQuestion:", "\n\nQuestion")


def rows(split: str) -> list[dict]:
    src = "train" if split == "train" else "test"
    return [{"question": p.question, "answer": p.answer} for p in _data.gsm8k(src)]


def prompt(row: dict) -> str:
    return _tasks.TEMPLATE.format(question=row["question"])
