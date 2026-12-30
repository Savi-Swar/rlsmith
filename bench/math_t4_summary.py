"""Scores the math example's scored Kaggle session against the prediction
frozen in docs/math_t4.md (SPEC.md metric M2).

    python bench/math_t4_summary.py <kernel output dir or rlsmith_json.tar.gz>

It reads out/final.result.json, or, when the session stopped early, the
latest record the kernel wrote. It prints VOID with the reasons when the
session can't be scored, else each item's value and whether it hit. The
constants restate the doc; this file is frozen once pushed, and the scored
commit is the one the tag PIN_TAG names (the tag must hold this exact file).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tarfile
from fractions import Fraction
from pathlib import Path

PIN_TAG = "math-t4-pin"
MODE = "math"
EXAMPLE = "math"
HELD_OUT = 1319  # all of GSM8K's test split
MODEL = "Qwen/Qwen2.5-0.5B"
MINUTES = 40
EVAL_LIMIT = 0  # every held-out problem
SEED = 0
REQUIRED = ("install", f"check_{EXAMPLE}", f"train_{EXAMPLE}")

# The prediction (docs/math_t4.md). Every band includes its ends.
VERDICT = "IMPROVED"  # item 1
M2_MAX_MIN = 120  # item 2: lower end > 0 in a session of at most 2 hours
GAIN_BAND = ("0.08", "0.20")  # item 3, shares, compared as counts
BASE_BAND = ("0.33", "0.42")  # item 4
STEPS_BAND = (30, 55)  # item 5
# item 6: no flags; item 7: eval --strict exits 0 and re-scores the same
ITEMS = 7

ORDER = ["final", f"eval_{EXAMPLE}", f"train_{EXAMPLE}"]


def load(path: Path) -> dict | None:
    """The most complete record the kernel wrote: final, else the last
    part's, from a kernel output directory or the bundle."""
    path = Path(path)
    names = [f"out/{n}.result.json" for n in ORDER]
    if path.is_dir():
        for n in names:
            if (path / n).is_file():
                return json.loads((path / n).read_text())
        return None
    with tarfile.open(path) as t:
        have = set(t.getnames())
        for n in names:
            if n in have:
                return json.load(t.extractfile(n))
    return None


def pin_sha() -> str:
    root = Path(__file__).resolve().parents[1]
    git = ["git", "-C", str(root)]
    sha = subprocess.run(
        [*git, "rev-parse", f"{PIN_TAG}^{{commit}}"],
        capture_output=True,
        text=True,
    )
    if sha.returncode:
        raise SystemExit(f"no tag {PIN_TAG}: the prediction is not pinned")
    sha = sha.stdout.strip()
    pinned = subprocess.run(
        [*git, "show", f"{sha}:bench/math_t4_summary.py"], capture_output=True
    )
    if pinned.returncode or pinned.stdout != Path(__file__).read_bytes():
        raise SystemExit(f"{PIN_TAG} does not hold this scorer")
    return sha


def num(v) -> float | None:
    """A setting as a number, whether the record wrote it as a number or as
    text (runs before PR 8 wrote text)."""
    if isinstance(v, bool) or v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def count(share: float, n: int) -> int:
    """A share of n items as a count of items."""
    return round(share * n)


def band(shares: tuple[str, str], n: int) -> tuple[int, int]:
    """A band of shares as counts of n items, ends exact: the low end
    rounds up and the high end down, so a count inside it is a share
    inside it."""
    lo, hi = (Fraction(s) * n for s in shares)
    return math.ceil(lo), math.floor(hi)


def void_reasons(res: dict | None, pin: str) -> list[str]:
    if res is None:
        return ["no result record"]
    why = []
    if res.get("sha") != pin:
        why.append(f"ran {res.get('sha')}, not the pinned {pin}")
    if res.get("mode") != MODE:
        why.append(f"mode {res.get('mode')!r}, not {MODE!r}")
    if res.get("examples_planned") != [EXAMPLE]:
        why.append(f"planned {res.get('examples_planned')}, not {[EXAMPLE]}")
    parts = res.get("parts") or {}
    for name in REQUIRED:
        if (parts.get(name) or {}).get("rc") != 0:
            why.append(f"{name} did not exit 0")
    ex = (res.get("examples") or {}).get(EXAMPLE) or {}
    summ = ex.get("summary") or {}
    if not summ.get("verdict"):
        why.append("no verdict")
    if summ.get("n") != HELD_OUT:
        why.append(f"verdict on {summ.get('n')} items, not {HELD_OUT}")
    cfg = ex.get("config") or {}
    args = cfg.get("args") or {}
    if cfg.get("model") != MODEL or args.get("model") != MODEL:
        why.append(f"model {cfg.get('model')!r}, not {MODEL!r}")
    for name, want in (
        ("minutes", MINUTES),
        ("eval_limit", EVAL_LIMIT),
        ("seed", SEED),
    ):
        if num(args.get(name)) != want:
            why.append(f"{name} {args.get(name)!r}, not {want}")
    return why


def score_example(ex: dict, parts: dict, total_min: float) -> dict:
    """The seven items from one example's record. The bands are converted
    to counts at the record's own n, so this reads any run of the example;
    void_reasons() requires n to be HELD_OUT for a scored session."""
    summ = ex["summary"]
    n = summ["n"]
    items = {}

    def item(name: str, value, hit: bool) -> None:
        items[name] = {"value": value, "hit": bool(hit)}

    item("verdict", summ["verdict"], summ["verdict"] == VERDICT)
    lo = summ["ci95"][0]
    item(
        "m2",
        {"ci95_low": lo, "total_min": total_min},
        lo > 0 and total_min <= M2_MAX_MIN,
    )
    g_lo, g_hi = band(GAIN_BAND, n)
    item("gain", summ["diff"], g_lo <= count(summ["diff"], n) <= g_hi)
    b_lo, b_hi = band(BASE_BAND, n)
    item("base", summ["base"], b_lo <= count(summ["base"], n) <= b_hi)
    steps = ex["steps"]["n"]
    item("steps", steps, STEPS_BAND[0] <= steps <= STEPS_BAND[1])
    flags = [f.get("flag") for f in summ.get("flags") or []]
    item("no_flags", flags, flags == [])
    want = {e["name"]: (e["accuracy"], e["n"]) for e in ex.get("evals") or []}
    got = {e["name"]: (e["accuracy"], e["n"]) for e in ex.get("reeval") or [] if e}
    rc = (parts.get(f"eval_{EXAMPLE}") or {}).get("rc")
    item(
        "ran_as_planned",
        {
            "eval_rc": rc,
            "rescore_equal": got == want and set(want) == {"base", "tuned"},
        },
        rc == 0 and got == want and set(want) == {"base", "tuned"},
    )
    return items


def session_min(res: dict) -> float:
    """The session's minutes: total_min when the final record exists, else
    the last part's end (a session the hard stop ended has no final)."""
    if res.get("total_min") is not None:
        return res["total_min"]
    return max((p.get("t_end_min") or 0) for p in res["parts"].values())


def score(res: dict | None, pin: str) -> dict:
    why = void_reasons(res, pin)
    if why:
        return {"status": "VOID", "why": why}
    items = score_example(res["examples"][EXAMPLE], res["parts"], session_min(res))
    hits = sum(v["hit"] for v in items.values())
    out = {"status": "VALID", "why": [], "items": items, "hits": hits, "of": ITEMS}
    return json.loads(json.dumps(out))


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    print(json.dumps(score(load(Path(argv[1])), pin_sha()), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
