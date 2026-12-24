"""The task: data, prompt, reward, held-out metric, and deterministic splits.

A task file is a Python module that defines `task = rlsmith.Task(...)`. The
trainer, the preflight and the evaluation all read it the same way, so the
reward a model trains on and the metric it is judged on are both declared in
one place, next to the data.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import warnings
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

Row = dict[str, Any]
Prompt = str | list[dict[str, str]]
SPLITS = ("train", "heldout")


class RewardError(RuntimeError):
    """A task's reward or metric raised."""


@dataclass(frozen=True)
class Item:
    """One prompt, rendered to text, with its source row.

    `prompt` is the attribute the vendored GRPO trainer reads; the reward
    adapter hands `row` back to the task's reward."""

    prompt: str
    row: Row
    key: str  # sha256 of the row's canonical JSON


def row_key(row: Row) -> str:
    blob = json.dumps(row, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def _read_rows(src: Any) -> list[Row]:
    if isinstance(src, (str, Path)):
        p = Path(src)
        text = p.read_text()
        if p.suffix == ".jsonl":
            return [json.loads(line) for line in text.splitlines() if line.strip()]
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError(f"{p}: expected a JSON list of objects")
        return data
    if callable(src):
        return list(src())
    return list(src)


@dataclass
class Task:
    """A trainable task.

    data: a .jsonl/.json path, a list of row dicts, a callable returning rows,
        or a dict {"train": <any of those>, "heldout": <any of those>} for
        explicit splits. A callable taking one argument is called with the
        split name ("train" or "heldout").
    prompt: row -> a string (raw completion) or chat messages.
    reward: (completion, row) -> float; 1.0 means solved.
    metric: (completion, row) -> float, the held-out score (solved when >=
        1.0); defaults to the reward.
    heldout: a fraction (by row hash, independent of row order) or a count,
        when the data has no explicit splits.
    json_schema: for JSON tasks, a schema dict or row -> schema. Runs then
        add base and tuned rows decoded under that schema (constrained
        decoding), to separate "learned the format" from "learned the task".
    """

    name: str
    data: Any
    prompt: Callable[[Row], Prompt]
    reward: Callable[[str, Row], float]
    metric: Callable[[str, Row], float] | None = None
    heldout: float | int = 0.2
    max_tokens: int = 256
    stop: Sequence[str] = ()
    model: str | None = None
    description: str = ""
    # for JSON tasks: a schema dict, or row -> schema. When set, runs also
    # score the base and tuned models under schema-constrained decoding
    json_schema: Any = None
    _cache: dict[str, list[Row]] = field(default_factory=dict, repr=False)

    def score(self, completion: str, row: Row) -> float:
        """The held-out metric (the reward if no metric was given)."""
        return self._call(self.metric or self.reward, "metric", completion, row)

    def schema_for(self, row: Row) -> dict | None:
        js = self.json_schema
        return js(row) if callable(js) else js

    def reward_of(self, completion: str, row: Row) -> float:
        return self._call(self.reward, "reward", completion, row)

    def _call(self, fn, what: str, completion: str, row: Row) -> float:
        try:
            return float(fn(completion, row))
        except Exception as e:  # name the row: a bare traceback can't
            raise RewardError(
                f"task {self.name!r}: {what} raised on row {row_key(row)[:12]}: {e!r}"
            ) from e

    def rows(self, split: str) -> list[Row]:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        if split not in self._cache:
            self._cache.update(self._load())
        return self._cache[split]

    def _load(self) -> dict[str, list[Row]]:
        d = self.data
        if isinstance(d, dict) and set(d) == set(SPLITS):
            return self._explicit({s: _read_rows(d[s]) for s in SPLITS})
        if callable(d) and _takes_split(d):
            return self._explicit({s: list(d(s)) for s in SPLITS})
        return split_rows(_read_rows(d), self.heldout)

    def _explicit(self, splits: dict[str, list[Row]]) -> dict[str, list[Row]]:
        """Splits the task supplied itself: warn when a held-out row is also
        a training row, since a gain on it is not a gain on unseen data."""
        train = {row_key(r) for r in splits["train"]}
        shared = sum(row_key(r) in train for r in splits["heldout"])
        if shared:
            warnings.warn(
                f"task {self.name!r}: {shared} of {len(splits['heldout'])} held-out "
                "rows are also training rows; the verdict would count them as unseen",
                stacklevel=2,
            )
        return splits

    def items(self, split: str, render: Callable[[Prompt], str]) -> list[Item]:
        return [Item(render(self.prompt(r)), r, row_key(r)) for r in self.rows(split)]


def _takes_split(fn: Callable) -> bool:
    import inspect

    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    required = [
        p
        for p in params.values()
        if p.default is p.empty
        and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    return len(required) == 1


def split_rows(rows: Iterable[Row], heldout: float | int) -> dict[str, list[Row]]:
    """Deterministic split by row content: the same row lands in the same
    split whatever the file order, and duplicates never straddle splits."""
    rows = list(rows)
    keyed = sorted(((row_key(r), i) for i, r in enumerate(rows)))
    if isinstance(heldout, float):
        if not 0 < heldout < 1:
            raise ValueError("a held-out fraction must be in (0, 1)")
        cut = 2**64 * heldout
        held = {i for k, i in keyed if int(k[:16], 16) < cut}
    else:
        if not 0 < heldout < len(rows):
            raise ValueError(f"held-out count {heldout} vs {len(rows)} rows")
        held = {i for _, i in keyed[:heldout]}
    return {
        "train": [r for i, r in enumerate(rows) if i not in held],
        "heldout": [r for i, r in enumerate(rows) if i in held],
    }


def load_task(path: str | Path) -> Task:
    """Import a task file and return its `task`."""
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    name = f"rlsmith_task_{hashlib.sha1(str(path).encode()).hexdigest()[:8]}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    sys.path.insert(0, str(path.parent))  # a task may import its neighbours
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(path.parent))
    task = getattr(mod, "task", None)
    if not isinstance(task, Task):
        raise TypeError(f"{path} must define `task = rlsmith.Task(...)`")
    return task


def renderer(tokenizer) -> Callable[[Prompt], str]:
    """Prompt -> the text the model sees: strings as written, chat messages
    through the tokenizer's chat template with the generation prompt."""

    def render(p: Prompt) -> str:
        if isinstance(p, str):
            return p
        return tokenizer.apply_chat_template(
            p, tokenize=False, add_generation_prompt=True
        )

    return render
