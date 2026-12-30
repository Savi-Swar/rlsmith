"""config.json "args": written with types, read in one place, from both the
pre-0.1 text form (committed Kaggle records) and the typed form."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from rlsmith import runconfig, trainer

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def real_configs() -> list[tuple[str, dict]]:
    """Every run config committed under results/ (pre-0.1, text args)."""
    out = [
        (
            "json_t4_scored",
            json.loads((RES / "json_t4_scored.json").read_text())["config"],
        )
    ]
    seeds = json.loads((RES / "json_seeds.json").read_text())["seeds"]
    out += [(f"json_seeds/{s}", seeds[s]["config"]) for s in sorted(seeds)]
    return out


def kind_ok(name: str, v) -> bool:
    k = runconfig._kind(name)
    if v is None:
        return type(None) in __import__("typing").get_args(runconfig._HINTS[name])
    if k is Path:
        return isinstance(v, str)
    if k is float:
        return isinstance(v, float)
    if k is int:
        return isinstance(v, int) and not isinstance(v, bool)
    return isinstance(v, k)


def test_the_trainer_writes_typed_json_values():
    a = trainer.TrainArgs(model="tiny", out=Path("/r"), seed=2, minutes=25.0)
    c = runconfig.config_args(a)
    assert json.loads(json.dumps(c)) == c  # plain JSON, nothing lost
    assert set(c) == {f.name for f in dataclasses.fields(trainer.TrainArgs)}
    assert c["seed"] == 2 and type(c["seed"]) is int
    assert c["minutes"] == 25.0 and type(c["minutes"]) is float
    assert c["save"] is True and c["num_blocks"] is None and c["out"] == "/r"
    assert all(kind_ok(k, v) for k, v in c.items())
    assert runconfig.train_args({"args": c}) == c


@pytest.mark.parametrize(
    "name,cfg", real_configs(), ids=lambda x: x if isinstance(x, str) else ""
)
def test_committed_text_records_read_with_their_types(name, cfg):
    raw = cfg["args"]
    assert all(isinstance(v, str) for v in raw.values()), "pre-0.1 records are text"
    got = runconfig.train_args(cfg)
    assert all(kind_ok(k, v) for k, v in got.items()), got
    assert got["seed"] == cfg["cfg"]["seed"]  # the trainer's own typed copy
    assert got["steps"] == cfg["cfg"]["steps"]
    # every committed run saved its model and scored constrained rows
    assert got["save"] is True and got["constrained"] is True
    # the same arguments written today read back the same
    a = trainer.TrainArgs(
        **{
            k: (Path(v) if k in ("out", "task_file") and v else v)
            for k, v in got.items()
        }
    )
    assert runconfig.train_args({"args": runconfig.config_args(a)}) == got


def test_the_seeds_session_reads_as_seeds_0_1_2():
    seeds = json.loads((RES / "json_seeds.json").read_text())["seeds"]
    assert [runconfig.train_args(seeds[s]["config"])["seed"] for s in "012"] == [
        0,
        1,
        2,
    ]


@pytest.mark.parametrize(
    "args,msg",
    [
        ({"seed": "zero"}, "not an integer"),
        ({"seed": True}, "not an integer"),
        ({"seed": 1.5}, "not an integer"),
        ({"save": "yes"}, "not a boolean"),
        ({"minutes": False}, "not a number"),
        ({"seed": None}, "null"),
        ({"model": 3}, "not text"),
        ({"sead": "0"}, "unknown config args"),
    ],
)
def test_a_value_that_does_not_fit_is_refused(args, msg):
    with pytest.raises(ValueError, match=msg):
        runconfig.train_args({"args": args})


def test_text_forms_of_none_and_booleans():
    got = runconfig.train_args(
        {"args": {"num_blocks": "None", "save": "False", "seed": "-1", "lr": "3e-06"}}
    )
    assert got == {"num_blocks": None, "save": False, "seed": -1, "lr": 3e-06}
    both = runconfig.train_args({"args": {"save": "True", "constrained": "False"}})
    assert both == {"save": True, "constrained": False}
