"""The `code` example: MBPP (sanitized) with unit-test rewards.

MBPP sanitized (Austin et al. 2021, CC BY 4.0): 427 problems with three
assert tests each. Its own split by task id: 1-10 prompt, 11-510 test,
511-600 validation, 601+ train. Training uses prompt + validation + train
(170 problems); held-out is test (257).

The prompt shows only the first test (it fixes the function name and call
shape); the reward runs all of them, so a completion that hard-codes the
shown case doesn't score full marks.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/sanitized-mbpp.json"
SHA256 = "ca95deaa9a01ef0a6f439f88bcf0dd3db3563d22f22aad6cae04ebb9a8d8c8e9"

SYSTEM = (
    "You are an expert Python programmer. Reply with the complete function in "
    "one ```python code block."
)


def _cache() -> Path:
    d = Path(os.environ.get("RLSMITH_DATA", Path.home() / ".cache" / "rlsmith"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load() -> list[dict]:
    path = _cache() / "sanitized-mbpp.json"
    if not path.exists():
        with urllib.request.urlopen(URL, timeout=60) as r:
            data = r.read()
        got = hashlib.sha256(data).hexdigest()
        if got != SHA256:
            raise ValueError(f"MBPP: sha256 {got}, pinned {SHA256}")
        path.write_bytes(data)
    data = path.read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if got != SHA256:
        raise ValueError(f"MBPP cache {path}: sha256 {got}, pinned {SHA256}")
    return json.loads(data)


def rows(split: str) -> list[dict]:
    def held(tid: int) -> bool:
        return 11 <= tid <= 510

    want = split == "heldout"
    return [
        {
            "task_id": r["task_id"],
            "prompt": r["prompt"],
            "test_list": r["test_list"],
            "setup": "\n".join(r["test_imports"]),
        }
        for r in _load()
        if held(r["task_id"]) == want
    ]


def prompt(row: dict) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": f"{row['prompt']}\nYour code should pass this test:\n\n"
            f"{row['test_list'][0]}",
        },
    ]
