"""GSM8K grade-school math, zero-RL from a base model (rlsmith's math example)."""

import rlsmith as rs
from rlsmith.examples import math_gsm8k as ex

task = rs.Task(
    name="gsm8k",
    data=ex.rows,  # GSM8K train / test, sha256-pinned
    prompt=ex.prompt,  # "Question: ...\nAnswer: Let's think step by step ..."
    reward=rs.rewards.exact_number("answer"),  # last \boxed{} or last number
    max_tokens=512,
    stop=ex.STOPS,
    model="Qwen/Qwen2.5-0.5B",
)
