"""A run's config.json "args": written with their types, read in one place.

Runs before rlsmith 0.1 wrote every argument as text ("seed": "0"). A
scorer that compared that with a number voided a whole session
(docs/json_seeds_t4.md, outcome). Runs now write JSON numbers, booleans
and null; `train_args` reads either form, so every reader of a run's
arguments goes through it."""

from __future__ import annotations

import dataclasses
import typing
from pathlib import Path
from typing import Any

from rlsmith.trainer import TrainArgs

_HINTS = typing.get_type_hints(TrainArgs)


def config_args(a: TrainArgs) -> dict[str, Any]:
    """The arguments as JSON values: paths as text, everything else as is."""
    out = {}
    for f in dataclasses.fields(TrainArgs):
        v = getattr(a, f.name)
        out[f.name] = str(v) if isinstance(v, Path) else v
    return out


def _kind(name: str) -> type:
    hint = _HINTS[name]
    args = [t for t in typing.get_args(hint) if t is not type(None)]
    return args[0] if args else hint


def _parse(name: str, v: Any) -> Any:
    kind = _kind(name)
    if v is None or v == "None":
        if type(None) not in typing.get_args(_HINTS[name]):
            raise ValueError(f"config arg {name!r} is null but has no default of None")
        return None
    if kind is bool:
        if isinstance(v, bool):
            return v
        if v in ("True", "False"):
            return v == "True"
        raise ValueError(f"config arg {name!r}: {v!r} is not a boolean")
    if kind is int:
        if isinstance(v, bool):
            raise ValueError(f"config arg {name!r}: {v!r} is not an integer")
        if isinstance(v, int):
            return v
        if isinstance(v, str) and v.lstrip("-").isdigit():
            return int(v)
        raise ValueError(f"config arg {name!r}: {v!r} is not an integer")
    if kind is float:
        if isinstance(v, bool):
            raise ValueError(f"config arg {name!r}: {v!r} is not a number")
        return float(v)
    if kind is Path:
        return str(v)
    if not isinstance(v, str):
        raise ValueError(f"config arg {name!r}: {v!r} is not text")
    return v


def train_args(cfg: dict) -> dict[str, Any]:
    """A run config's arguments with their types (paths stay text), from a
    config.json written as text (before 0.1) or with types (since). Names
    rlsmith doesn't know are refused, so a reader never guesses."""
    raw = cfg["args"]
    unknown = set(raw) - set(_HINTS)
    if unknown:
        raise ValueError(f"unknown config args: {sorted(unknown)}")
    return {k: _parse(k, v) for k, v in raw.items()}
