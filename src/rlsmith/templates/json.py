"""Structured extraction: prose in, schema-valid JSON out (rlsmith's json example).

Edit freely: swap `data` for your own rows (a .jsonl path works), keep the
reward/metric pair, and run `rlsmith check task.py`.
"""

import rlsmith as rs
from rlsmith.examples import json_extract as ex

task = rs.Task(
    name="json-extract",
    data=ex.rows,  # rows(split) -> list of dicts; held-out uses unseen templates
    prompt=ex.prompt,  # chat messages: system + schema + text
    # partial credit while training: 0.1 for valid JSON + 0.9 x fields right
    reward=rs.rewards.json_fields(key="fields", schema_key="schema"),
    # the held-out metric the verdict uses: every field right
    metric=rs.rewards.json_exact(key="fields", schema_key="schema"),
    # with a schema, runs also score base and tuned under constrained decoding
    json_schema=ex.schema,
    max_tokens=200,
    model="Qwen/Qwen2.5-0.5B-Instruct",
)
