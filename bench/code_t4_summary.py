"""Scores the code example's scored Kaggle session against the prediction
frozen in docs/code_t4.md (SPEC.md metric M2).

    python bench/code_t4_summary.py <kernel output dir or rlsmith_json.tar.gz>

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

PIN_TAG = "code-t4-pin"
MODE = "code"
EXAMPLE = "code"
HELD_OUT = 257  # all of MBPP sanitized's held-out problems
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MINUTES = 30
EVAL_LIMIT = 0  # every held-out problem
SEED = 0
REQUIRED = ("install", f"check_{EXAMPLE}", f"train_{EXAMPLE}")

# The prediction (docs/code_t4.md). Every band includes its ends.
M2_MIN_GAIN = "0.03"  # item 1: a point gain of at least +3 points
GAIN_BAND = ("-0.02", "0.12")  # item 2, shares, compared as counts
NOT_VERDICT = "WORSE"  # item 3: IMPROVED or NO CLEAR CHANGE
BASE_SOLVED = 113  # item 4, of 257: the rehearsal's base, exactly
FLAG = "length drift"  # item 5: raised
STEPS_BAND = (20, 40)  # item 6
# item 7: eval --strict exits 0 and re-scores the same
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
        [*git, "show", f"{sha}:bench/code_t4_summary.py"], capture_output=True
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

    gain = count(summ["diff"], n)
    m2_min = math.ceil(Fraction(M2_MIN_GAIN) * n)
    item("m2", summ["diff"], gain >= m2_min)
    g_lo, g_hi = band(GAIN_BAND, n)
    item("gain", summ["diff"], g_lo <= gain <= g_hi)
    item("verdict", summ["verdict"], summ["verdict"] != NOT_VERDICT)
    item("base_repeats", count(summ["base"], n), count(summ["base"], n) == BASE_SOLVED)
    flags = [f.get("flag") for f in summ.get("flags") or []]
    item("length_drift", flags, FLAG in flags)
    steps = ex["steps"]["n"]
    item("steps", steps, STEPS_BAND[0] <= steps <= STEPS_BAND[1])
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
