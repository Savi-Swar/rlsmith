"""Scorer for the json example's scored T4 session (docs/json_t4.md,
"Session 2: the scored run").

    python bench/json_t4_summary.py <kernel output dir or rlsmith_json.tar.gz>

It reads the kernel's out/final.result.json (the train part's record if the
session stopped before the end), decides whether the session is VALID, and
scores each predicted item HIT or MISS. A VOID session scores nothing.

The constants below restate the frozen prediction in docs/json_t4.md. They
are frozen with it: a change after the pin is a dated addendum, never an
edit.
"""

from __future__ import annotations

import json
import sys
import tarfile
from pathlib import Path

# --- the session the prediction is about --------------------------------
PIN_SHA = "__PIN__"  # the scored kernel's commit, filled in the pin PR
MODE = "scored"
SEED = 1  # the rehearsal used seed 0
HELD_OUT = 300  # every held-out item
PARTS = ("install", "check", "train", "eval", "serve")
REQUIRED = ("install", "check", "train")  # without these there is no result

# --- the prediction (bands are closed intervals) ------------------------
VERDICTS = ("IMPROVED",)  # the labels that count as a hit
DIFF_BAND = (None, None)  # tuned minus base, share of items solved
CONSTRAINED_ALONE_BAND = (None, None)  # constrained base minus base
OUTCOME = None  # one of OUTCOMES
M1_MAX_MIN = None  # install start to check's verdict, minutes
M1B_MAX_MIN = None  # install start to the end of train, minutes
EVAL_STRICT_RC0 = None  # True: `rlsmith eval --strict` exits 0

ALONE_WINS = "constrained decoding alone wins"
TRAINING_WINS = "training beats constrained decoding"
UNCLEAR = "training ahead of constrained decoding, not clearly"
OUTCOMES = (ALONE_WINS, TRAINING_WINS, UNCLEAR)


def outcome(constrained: dict) -> str:
    """Which of the three stated outcomes the constrained summary shows.
    Alone wins when the constrained base solves at least as many items as
    the tuned model (plain decoding); training wins when the paired 95%
    interval of tuned minus constrained base is above 0."""
    acc = constrained["accuracy"]
    if acc["base+constrained"] >= acc["tuned"]:
        return ALONE_WINS
    if constrained["tuned_vs_constrained_base"]["ci95"][0] > 0:
        return TRAINING_WINS
    return UNCLEAR


def load(path: Path) -> dict | None:
    """The kernel's last record: final, else train."""
    names = ("out/final.result.json", "out/train.result.json")
    if path.is_file() and path.name.endswith(".tar.gz"):
        with tarfile.open(path) as t:
            have = set(t.getnames())
            for n in names:
                if n in have:
                    f = t.extractfile(n)
                    return json.load(f) if f else None
        return None
    for n in names:
        p = path / n
        if p.is_file():
            return json.loads(p.read_text())
    return None


def void_reasons(res: dict | None) -> list[str]:
    if res is None:
        return ["no final or train record"]
    why = []
    if res.get("sha") != PIN_SHA:
        why.append(f"sha {res.get('sha')} is not the pin {PIN_SHA}")
    if res.get("mode") != MODE:
        why.append(f"mode {res.get('mode')!r}")
    if res.get("seed") != SEED:
        why.append(f"seed {res.get('seed')}")
    parts = res.get("parts", {})
    for p in REQUIRED:
        if parts.get(p, {}).get("rc") != 0:
            why.append(f"part {p} rc {parts.get(p, {}).get('rc')}")
    s = res.get("summary") or {}
    if "verdict" not in s:
        why.append("no verdict in summary.json")
    elif s.get("n") != HELD_OUT:
        why.append(f"verdict on {s.get('n')} items, not {HELD_OUT}")
    if s and not s.get("constrained"):
        why.append(f"no constrained summary ({s.get('constrained_error')})")
    return why


def inside(x: float, band: tuple) -> bool:
    return band[0] <= x <= band[1]


def score(res: dict | None) -> dict:
    for name, v in (
        ("DIFF_BAND", DIFF_BAND[0]),
        ("CONSTRAINED_ALONE_BAND", CONSTRAINED_ALONE_BAND[0]),
        ("OUTCOME", OUTCOME),
        ("M1_MAX_MIN", M1_MAX_MIN),
        ("M1B_MAX_MIN", M1B_MAX_MIN),
        ("EVAL_STRICT_RC0", EVAL_STRICT_RC0),
    ):
        if v is None:
            raise SystemExit(f"{name} is not set: the prediction is not frozen")
    why = void_reasons(res)
    if why:
        return {"status": "VOID", "why": why, "items": {}}
    s, parts = res["summary"], res["parts"]
    c = s["constrained"]
    alone = c["constrained_alone"]["diff"]
    got = {
        "verdict": (s["verdict"], s["verdict"] in VERDICTS),
        "diff": (s["diff"], inside(s["diff"], DIFF_BAND)),
        "constrained_alone": (alone, inside(alone, CONSTRAINED_ALONE_BAND)),
        "outcome": (outcome(c), outcome(c) == OUTCOME),
        "m1": (res["first_verdict_min"], res["first_verdict_min"] <= M1_MAX_MIN),
        "m1b": (
            parts["train"]["t_end_min"],
            parts["train"]["t_end_min"] <= M1B_MAX_MIN,
        ),
        "eval_strict": (
            parts.get("eval", {}).get("rc"),
            (parts.get("eval", {}).get("rc") == 0) == EVAL_STRICT_RC0,
        ),
        "ran_as_planned": (
            {p: parts.get(p, {}).get("rc") for p in PARTS},
            all(parts.get(p, {}).get("rc") == 0 for p in PARTS),
        ),
    }
    items = {k: {"value": v, "hit": h} for k, (v, h) in got.items()}
    return {
        "status": "VALID",
        "why": [],
        "items": items,
        "hits": sum(i["hit"] for i in items.values()),
        "of": len(items),
    }


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    r = score(load(Path(argv[1])))
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
