"""JSON output rewards: parse, validate, and per-field accuracy.

By default the whole completion must be one JSON value (surrounding
whitespace allowed): prose or a markdown fence around it is a format failure,
because a caller parsing the model's output would fail on it too. Pass
strict=False to accept the first JSON object found anywhere in the text.

`NaN`, `Infinity` and `-Infinity` are not JSON and never parse here, though
Python's json module accepts them by default. A number literal too large for
a float (`1e400`) is JSON: it parses, as infinity, and equals no reference
value.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

_MISSING = object()


def _not_json(name: str):
    raise ValueError(f"{name} is not JSON")


_DECODER = json.JSONDecoder(parse_constant=_not_json)


def extract_json(text: str, strict: bool = True) -> Any:
    """The JSON value in the completion, or _MISSING."""
    s = text.strip()
    try:
        obj, end = _DECODER.raw_decode(s)
        if end == len(s):
            return obj
    except ValueError:  # JSONDecodeError is one
        pass
    if strict:
        return _MISSING
    i = s.find("{")
    while i >= 0:
        try:
            obj, _ = _DECODER.raw_decode(s, i)
            return obj
        except ValueError:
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


def _equal(a: Any, b: Any) -> bool:
    """Field equality between an output value and a reference value.

    - Strings: equal after collapsing whitespace; case matters.
    - Booleans equal only booleans (in Python True == 1; in JSON `true` is
      not `1`), and null equals only null. A missing key equals nothing.
    - Integers compare exactly, at any size. An integer and a float compare
      exactly too (30 equals 30.0). Two floats compare to a relative 1e-9.
    - Lists and objects compare element by element.
    """
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b  # Python compares an int with a float exactly
    if isinstance(a, str) and isinstance(b, str):
        return " ".join(a.split()) == " ".join(b.split())
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    return a is None and b is None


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
