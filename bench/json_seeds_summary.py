"""Scores the json example's three-seed Kaggle session against the
prediction frozen in docs/json_seeds_t4.md (SPEC.md metric M2).

    python bench/json_seeds_summary.py <kernel output dir or rlsmith_json.tar.gz>

It reads out/final.result.json, or, when the session stopped early, the
latest record the kernel wrote. It prints VOID with the reasons when the
session can't be scored, else each item's value and whether it hit. The
constants restate the doc; this file is frozen once pushed, and the scored
commit is the one the tag PIN_TAG names (the tag must hold this exact file).
"""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
import tarfile
from pathlib import Path

PIN_TAG = "json-seeds-pin"
MODE = "seeds"
SEEDS = (0, 1, 2)
STEPS = 80
HELD_OUT = 300
REQUIRED = ("install", "check")  # and every seed's train part

ALONE_WINS = "constrained decoding alone wins"
TRAINING_WINS = "training beats constrained decoding"
UNCLEAR = "training ahead of constrained decoding, not clearly"

# The prediction (docs/json_seeds_t4.md). Every band includes its ends.
VERDICT = "IMPROVED"  # item 1, every seed
M2_MIN_GAIN = 0.15  # item 2, every seed, with the interval's lower end > 0
GAIN_BAND = (0.50, 0.76)  # item 3, every seed
MEAN_BAND = (0.60, 0.76)  # item 4
SPREAD_MAX = 0.15  # item 5
BASE_SOLVED = 73  # item 6, of 300, every seed (session 2's base)
BASE_C_SOLVED = 131  # item 6, constrained base
OUTCOME = TRAINING_WINS  # item 7, every seed
# item 8: every seed trains STEPS steps and its eval --strict exits 0

ORDER = ["final"] + [f"{p}_s{s}" for s in reversed(SEEDS) for p in ("eval", "train")]


def outcome(constrained: dict) -> str:
    """docs/json_t4.md's rule, in its order."""
    acc = constrained["accuracy"]
    if acc["base+constrained"] >= acc["tuned"]:
        return ALONE_WINS
    if constrained["tuned_vs_constrained_base"]["ci95"][0] > 0:
        return TRAINING_WINS
    return UNCLEAR


def load(path: Path) -> dict | None:
    """The most complete record the kernel wrote: final, else the last
    per-seed record, from a kernel output directory or the bundle."""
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
        [*git, "show", f"{sha}:bench/json_seeds_summary.py"], capture_output=True
    )
    if pinned.returncode or pinned.stdout != Path(__file__).read_bytes():
        raise SystemExit(f"{PIN_TAG} does not hold this scorer")
    return sha


def solved(share: float) -> int:
    """A share of the held-out items as a count of items. The bands are
    compared in counts, so their ends are exact (no float rounding)."""
    return round(share * HELD_OUT)


def void_reasons(res: dict | None, pin: str) -> list[str]:
    if res is None:
        return ["no result record"]
    why = []
    if res.get("sha") != pin:
        why.append(f"ran {res.get('sha')}, not the pinned {pin}")
    if res.get("mode") != MODE:
        why.append(f"mode {res.get('mode')!r}, not {MODE!r}")
    if res.get("seeds_planned") != list(SEEDS):
        why.append(f"planned seeds {res.get('seeds_planned')}, not {list(SEEDS)}")
    parts = res.get("parts", {})
    for name in REQUIRED:
        if parts.get(name, {}).get("rc") != 0:
            why.append(f"{name} did not exit 0")
    seeds = res.get("seeds") or {}
    for s in SEEDS:
        if parts.get(f"train_s{s}", {}).get("rc") != 0:
            why.append(f"seed {s}: train did not exit 0")
            continue
        rec = seeds.get(str(s)) or {}
        summ = rec.get("summary") or {}
        if not summ.get("verdict"):
            why.append(f"seed {s}: no verdict")
        if summ.get("n") != HELD_OUT:
            why.append(f"seed {s}: verdict on {summ.get('n')} items, not {HELD_OUT}")
        if not summ.get("constrained"):
            why.append(f"seed {s}: no constrained summary")
        if (rec.get("config") or {}).get("args", {}).get("seed") != s:
            why.append(f"seed {s}: its run is not seed {s}")
    return why


def score(res: dict | None, pin: str) -> dict:
    for name, v in (
        ("GAIN_BAND", GAIN_BAND[0]),
        ("MEAN_BAND", MEAN_BAND[0]),
        ("SPREAD_MAX", SPREAD_MAX),
        ("BASE_SOLVED", BASE_SOLVED),
        ("OUTCOME", OUTCOME),
    ):
        if v is None:
            raise SystemExit(f"{name} is not set: the prediction is not frozen")
    why = void_reasons(res, pin)
    if why:
        return {"status": "VOID", "why": why}
    summ = {s: res["seeds"][str(s)]["summary"] for s in SEEDS}
    gains = {s: summ[s]["diff"] for s in SEEDS}
    items = {}

    def item(name: str, value, hit: bool) -> None:
        items[name] = {"value": value, "hit": bool(hit)}

    verdicts = {s: summ[s]["verdict"] for s in SEEDS}
    item("verdicts", verdicts, all(v == VERDICT for v in verdicts.values()))
    n = {s: solved(g) for s, g in gains.items()}  # gains in items
    m2 = {s: {"diff": gains[s], "ci95_low": summ[s]["ci95"][0]} for s in SEEDS}
    item(
        "m2",
        m2,
        all(summ[s]["ci95"][0] > 0 and n[s] >= solved(M2_MIN_GAIN) for s in SEEDS),
    )
    lo, hi = solved(GAIN_BAND[0]), solved(GAIN_BAND[1])
    item("gain_per_seed", gains, all(lo <= v <= hi for v in n.values()))
    mean = statistics.fmean(gains.values())
    total = sum(n.values())  # the mean's band, times three, in items
    item(
        "gain_mean",
        mean,
        3 * solved(MEAN_BAND[0]) <= total <= 3 * solved(MEAN_BAND[1]),
    )
    spread = max(gains.values()) - min(gains.values())
    item("spread", spread, max(n.values()) - min(n.values()) <= solved(SPREAD_MAX))
    base = {
        s: {
            "base": solved(summ[s]["base"]),
            "base+constrained": solved(
                summ[s]["constrained"]["accuracy"]["base+constrained"]
            ),
        }
        for s in SEEDS
    }
    item(
        "base_repeats",
        base,
        all(
            v == {"base": BASE_SOLVED, "base+constrained": BASE_C_SOLVED}
            for v in base.values()
        ),
    )
    outcomes = {s: outcome(summ[s]["constrained"]) for s in SEEDS}
    item("outcome", outcomes, all(o == OUTCOME for o in outcomes.values()))
    planned = {
        s: {
            "steps": res["seeds"][str(s)]["steps"]["n"],
            "eval_rc": res["parts"].get(f"eval_s{s}", {}).get("rc"),
        }
        for s in SEEDS
    }
    item(
        "ran_as_planned",
        planned,
        all(v["steps"] == STEPS and v["eval_rc"] == 0 for v in planned.values()),
    )
    hits = sum(v["hit"] for v in items.values())
    out = {"status": "VALID", "why": [], "items": items, "hits": hits, "of": 8}
    return json.loads(json.dumps(out))  # seed keys as JSON writes them


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    print(json.dumps(score(load(Path(argv[1])), pin_sha()), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
