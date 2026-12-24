"""MBPP with unit-test rewards (rlsmith's code example).

The reward executes model-written code in a subprocess with time and memory
limits. That is not a security sandbox: run this in a disposable notebook or
container.
"""

import rlsmith as rs
from rlsmith.examples import code_mbpp as ex

task = rs.Task(
    name="mbpp",
    data=ex.rows,
    prompt=ex.prompt,  # shows the first test only; the reward runs all of them
    reward=rs.rewards.python_tests("test_list", setup_key="setup"),
    metric=rs.rewards.python_tests("test_list", setup_key="setup", all_or_nothing=True),
    max_tokens=384,
    model="Qwen/Qwen2.5-0.5B-Instruct",
)
