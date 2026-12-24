"""JSON output rewards: parse, validate, and per-field accuracy.

By default the whole completion must be one JSON value (surrounding
whitespace allowed): prose or a markdown fence around it is a format failure,
because a caller parsing the model's output would fail on it too. Pass
strict=False to accept the first JSON object found anywhere in the text.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

_MISSING = object()


def extract_json(text: str, strict: bool = True) -> Any:
    """The JSON value in the completion, or _MISSING."""
    s = text.strip()
    try:
        return json.loads(s)
    except (json.JSONDecodeError, ValueError):
        if strict:
            return _MISSING
    i = s.find("{")
    while i >= 0:
        try:
            obj, _ = json.JSONDecoder().raw_decode(s, i)
            return obj
        except (json.JSONDecodeError, ValueError):
            i = s.find("{", i + 1)
    return _MISSING


def _schema_obj(schema: Any) -> dict | None:
    if schema is None or isinstance(schema, dict):
        return schema
    return json.loads(Path(schema).read_text())


@lru_cache(maxsize=64)
def _validator(blob: str):
    import jsonschema

    schema = json.loads(blob)
    cls = jsonschema.validators.validator_for(schema)
    cls.check_schema(schema)
    return cls(schema)


def is_valid(obj: Any, schema: dict | None) -> bool:
    if schema is None:
        return True
    return _validator(json.dumps(schema, sort_keys=True)).is_valid(obj)


def norm(v: Any) -> Any:
    """Canonical form for field comparison: strings with whitespace collapsed,
    numbers as floats, containers recursively. Bools are tagged, because in
    Python True == 1.0 and JSON's `true` is not `1`."""
    if isinstance(v, bool):
        return ("bool", v)
    if v is None:
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        return " ".join(v.split())
    if isinstance(v, list):
        return [norm(x) for x in v]
    if isinstance(v, dict):
        return {k: norm(x) for k, x in v.items()}
    return v


def _equal(a: Any, b: Any) -> bool:
    a, b = norm(a), norm(b)
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))
    return a == b


def _row_schema(row: dict, schema: Any, schema_key: str | None) -> dict | None:
    if schema_key is not None:
        return _schema_obj(row[schema_key])
    return _schema_obj(schema)


def json_valid(strict: bool = True) -> Callable[[str, dict], float]:
    """1.0 if the completion parses as JSON."""

    def reward(completion: str, row: dict) -> float:
        return 0.0 if extract_json(completion, strict) is _MISSING else 1.0

    return reward


def json_schema(
    schema: Any = None, schema_key: str | None = None, strict: bool = True
) -> Callable[[str, dict], float]:
    """1.0 if the completion parses and validates against the schema (a dict,
    a path, or the row's `schema_key` field)."""

    def reward(completion: str, row: dict) -> float:
        obj = extract_json(completion, strict)
        if obj is _MISSING:
            return 0.0
        return 1.0 if is_valid(obj, _row_schema(row, schema, schema_key)) else 0.0

    return reward


def field_accuracy(obj: Any, ref: dict) -> float:
    if not isinstance(obj, dict) or not ref:
        return 0.0
    hits = sum(_equal(obj.get(k, _MISSING), v) for k, v in ref.items())
    return hits / len(ref)


def json_fields(
    key: str = "fields",
    schema: Any = None,
    schema_key: str | None = None,
    credit: float = 0.1,
    strict: bool = True,
) -> Callable[[str, dict], float]:
    """Partial credit for structured extraction against row[key] (a dict).

    0 if the output doesn't parse. Otherwise `credit` if it validates (no
    schema: if it parses) plus (1 - credit) times the fraction of reference
    fields whose values match. 1.0 exactly when it validates and every field
    matches."""

    def reward(completion: str, row: dict) -> float:
        obj = extract_json(completion, strict)
        if obj is _MISSING:
            return 0.0
        ok = is_valid(obj, _row_schema(row, schema, schema_key))
        return (credit if ok else 0.0) + (1 - credit) * field_accuracy(obj, row[key])

    return reward


def json_exact(
    key: str = "fields",
    schema: Any = None,
    schema_key: str | None = None,
    strict: bool = True,
) -> Callable[[str, dict], float]:
    """1.0 if the output validates and every reference field matches (the
    held-out metric for extraction)."""
    inner = json_fields(key, schema, schema_key, credit=0.1, strict=strict)

    def metric(completion: str, row: dict) -> float:
        return 1.0 if inner(completion, row) >= 1.0 - 1e-12 else 0.0

    return metric
