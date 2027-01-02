"""Scores the three sessions of rlsmith against TRL's GRPO on GSM8K against
the prediction frozen in docs/trl_h2h_t4.md (SPEC.md metric M4, and M2's
three seeds for the math row).

    python bench/trl_h2h_summary.py <seed 0> <seed 1> <seed 2>

Each argument is one session's kernel output directory, its
rlsmith_h2h.tar.gz, or its final.result.json, in any order. It prints VOID
with the reasons when a session can't be scored, else each item's value and
whether it hit, M4's two targets, and each session's figures. The constants
restate the doc; this file is frozen once pushed, and the scored commit is
the one the tag PIN_TAG names (the tag must hold this exact file).
"""

from __future__ import annotations

import json
import math
import random
import subprocess
import sys
import tarfile
from fractions import Fraction
from pathlib import Path

PIN_TAG = "trl-h2h-t4-pin"
SEEDS = (0, 1, 2)
ORDER = {0: ["rlsmith", "trl"], 1: ["trl", "rlsmith"], 2: ["rlsmith", "trl"]}
ARMS = ("rlsmith", "trl")
HELD_OUT = 1319  # all of GSM8K's test split
MODEL = "Qwen/Qwen2.5-0.5B"
MINUTES = 40
TRL_CONFIG = "ddp2-b8"  # fixed from the rehearsal's record
STEP_CAP = 200  # a run that reached it did not stop on its budget
PARTS = (
    "install",
    "eval_base",
    "train_rlsmith",
    "eval_rlsmith",
    "train_trl",
    "eval_trl",
)

# The prediction (docs/trl_h2h_t4.md). Every band includes its ends.
VERDICT = "IMPROVED"  # items 1 and 3
GAIN_BAND = ("0.10", "0.17")  # item 2, rlsmith's mean gain, compared as counts
DIFF_BAND = ("-0.04", "0.04")  # item 4, rlsmith minus TRL, compared as counts
STEP_BAND = ("0.85", "1.10")  # item 5, in every session
ROLLOUT_S_BAND = ("1.15", "1.45")  # item 6, in every session
M4_ROLLOUT = "1.5"  # item 7: predicted missed
M4_STEP = "1.2"
# item 8: TRL completes more steps in every session
# item 9: the evaluations repeat
ITEMS = 9

# What every session's record must say, as (path, value). Numbers are
# compared as numbers.
EXPECT = (
    ("mode", "scored"),
    ("example", "math"),
    ("trl_version", "1.21.0"),
    ("settings.minutes", MINUTES),
    ("settings.trl_budget_s", MINUTES * 60),
    ("settings.eval_limit", 0),
    ("base.model", MODEL),
    ("arms.rlsmith.config.model", MODEL),
    ("arms.rlsmith.config.devices.kind", "two-gpu"),
    ("arms.rlsmith.config.args.minutes", MINUTES),
    ("arms.rlsmith.config.args.eval_limit", 0),
    ("arms.rlsmith.config.args.prompts", 32),
    ("arms.rlsmith.config.args.group", 8),
    ("arms.rlsmith.config.args.lr", 3e-6),
    ("arms.trl.config_used", TRL_CONFIG),
    ("arms.trl.summary.stopped", "budget"),
    ("arms.trl.summary.optimizer.class", "AdamW"),
    ("arms.trl.summary.optimizer.betas", [[0.9, 0.99]]),
    ("arms.trl.summary.optimizer.weight_decay", [0.0]),
    ("arms.trl.config.model", MODEL),
    ("arms.trl.config.processes", 2),
    ("arms.trl.config.args.budget_s", MINUTES * 60),
    ("arms.trl.config.args.prompts", 32),
    ("arms.trl.config.args.group", 8),
    ("arms.trl.config.args.lr", 3e-6),
    ("arms.trl.config.args.per_device_batch", 8),
    ("arms.trl.config.grpo.loss_type", "dr_grpo"),
    ("arms.trl.config.grpo.scale_rewards", "none"),
    ("arms.trl.config.grpo.max_completion_length", 512),
    ("arms.trl.config.stop_strings_passed", True),
    ("arms.trl.config.prompt_tokens_equal", True),
)
SERIES = {
    "rlsmith": ("step_s", "rollout_s", "rollout_tokens"),
    "trl": ("step_s", "rollout_s", "completion_tokens"),
}


def load(path: Path) -> dict | None:
    """A session's final record; None if it did not write one (a session
    that stopped early is not scored)."""
    path = Path(path)
    name = "out/final.result.json"
    if path.is_dir():
        f = path / name
        return json.loads(f.read_text()) if f.is_file() else None
    if path.suffix == ".json":
        return json.loads(path.read_text())
    with tarfile.open(path) as t:
        return json.load(t.extractfile(name)) if name in t.getnames() else None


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
        [*git, "show", f"{sha}:bench/trl_h2h_summary.py"], capture_output=True
    )
    if pinned.returncode or pinned.stdout != Path(__file__).read_bytes():
        raise SystemExit(f"{PIN_TAG} does not hold this scorer")
    return sha


def get(o, path: str):
    """The value at a dotted path, or None."""
    for k in path.split("."):
        if not isinstance(o, dict):
            return None
        o = o.get(k)
    return o


def num(v) -> float | None:
    """A number, whether the record wrote it as a number or as text; a
    boolean is not one."""
    if isinstance(v, bool) or v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def same(got, want) -> bool:
    if isinstance(want, (int, float)) and not isinstance(want, bool):
        return num(got) == want
    return type(got) is type(want) and got == want


def band(shares: tuple[str, str], n: int) -> tuple[int, int]:
    """A band of shares as counts of n items, ends exact: the low end
    rounds up and the high end down."""
    lo, hi = (Fraction(s) * n for s in shares)
    return math.ceil(lo), math.floor(hi)


def within(x: Fraction, ends: tuple[str, str]) -> bool:
    return Fraction(ends[0]) <= x <= Fraction(ends[1])


def evals(res: dict) -> dict:
    """The shared evaluation of the base model and of each arm's model."""
    return {
        "base": get(res, "base") or {},
        **{a: get(res, f"arms.{a}.eval") or {} for a in ARMS},
    }


def void_reasons(res: dict | None, pin: str) -> list[str]:
    """Why one session can't be scored."""
    if res is None:
        return ["no final record"]
    why = []
    if res.get("sha") != pin:
        why.append(f"ran {res.get('sha')}, not the pinned {pin}")
    seed = num(res.get("seed"))
    if seed not in SEEDS:
        return [*why, f"seed {res.get('seed')!r}, not one of {list(SEEDS)}"]
    if res.get("order") != ORDER[seed]:
        why.append(f"order {res.get('order')}, not {ORDER[seed]}")
    for path, want in EXPECT:
        if not same(get(res, path), want):
            why.append(f"{path} {get(res, path)!r}, not {want!r}")
    for a in ARMS:
        got = get(res, f"arms.{a}.config.args.seed")
        if num(got) != seed:
            why.append(f"{a} trained on seed {got!r}, not {seed:g}")
    if num(res.get("total_min")) is None:
        why.append("no total_min: the session did not finish")
    for name in PARTS:
        if get(res, f"parts.{name}.rc") != 0:
            why.append(f"{name} did not exit 0")
    ev = evals(res)
    for name, e in ev.items():
        marks = e.get("solved") or ""
        if get(e, "summary.n") != HELD_OUT or len(marks) != HELD_OUT:
            why.append(f"{name} scored {len(marks)} items, not {HELD_OUT}")
        if set(marks) - {"0", "1"} or e.get("solved_count") != marks.count("1"):
            why.append(f"{name}: the count solved is not its items' marks")
        if not e.get("keys_sha") or e["keys_sha"] != ev["base"].get("keys_sha"):
            why.append(f"{name} was not scored on the base model's items")
    for a in ARMS:
        if not get(ev[a], "vs_base.verdict"):
            why.append(f"{a}: no verdict against the base model")
        s = get(res, f"arms.{a}.steps") or {}
        n = s.get("n")
        if not isinstance(n, int) or not 1 <= n < STEP_CAP:
            why.append(f"{a} ran {n!r} steps, not 1 to {STEP_CAP - 1}")
            continue
        for key in SERIES[a]:
            v = s.get(key) or []
            if len(v) != n or not all((num(x) or 0) > 0 for x in v):
                why.append(f"{a}: {key} is not {n} positive numbers")
    return why


def total(values: list) -> Fraction:
    """The exact sum of the numbers as the record prints them."""
    return sum((Fraction(str(v)) for v in values), Fraction(0))


def ratios(res: dict) -> dict:
    """TRL against rlsmith over the steps both arms ran (0 up to the shorter
    run's last), above 1 when rlsmith is faster. step: TRL's seconds over
    rlsmith's. rollout_s: the same for the rollout alone, TRL's being its
    slower process's. rollout_tok: rlsmith's tokens per rollout second over
    TRL's (M4's measure)."""
    r, t = (get(res, f"arms.{a}.steps") for a in ARMS)
    k = min(r["n"], t["n"])
    r_roll, t_roll = total(r["rollout_s"][:k]), total(t["rollout_s"][:k])
    return {
        "steps_compared": k,
        "step": total(t["step_s"][:k]) / total(r["step_s"][:k]),
        "rollout_s": t_roll / r_roll,
        "rollout_tok": (total(r["rollout_tokens"][:k]) / r_roll)
        / (total(t["completion_tokens"][:k]) / t_roll),
    }


def pooled_interval(recs: list[dict], resamples: int = 2000) -> list[float]:
    """The paired 95% interval of rlsmith minus TRL, resampling the held-out
    items with each item's three seeds kept together. It carries the items'
    noise and not the seeds'. Reported, not an item."""
    marks = [[evals(r)[a]["solved"] for a in ARMS] for r in recs]
    n = len(marks[0][0])
    d = [sum(int(m[0][i]) - int(m[1][i]) for m in marks) for i in range(n)]
    rng = random.Random(0)
    means = sorted(sum(rng.choices(d, k=n)) / (n * len(recs)) for _ in range(resamples))
    return [means[round(0.025 * resamples)], means[round(0.975 * resamples) - 1]]


def score_sessions(recs: list[dict]) -> dict:
    """The nine items, M4's targets and each session's figures. Bands of
    shares convert to counts at the records' own n, so this reads any three
    records; void_reasons() requires n to be HELD_OUT for a scored one."""
    solved = {
        who: [evals(r)[who]["solved_count"] for r in recs] for who in ("base", *ARMS)
    }
    n = sum(len(r["base"]["solved"]) for r in recs)
    verdicts = {a: [evals(r)[a]["vs_base"]["verdict"] for r in recs] for a in ARMS}
    steps = {a: [get(r, f"arms.{a}.steps.n") for r in recs] for a in ARMS}
    x = [ratios(r) for r in recs]
    items = {}

    def item(name: str, value, hit: bool) -> None:
        items[name] = {"value": value, "hit": bool(hit)}

    def floats(key: str) -> list[float]:
        return [float(v[key]) for v in x]

    gained = sum(solved["rlsmith"]) - sum(solved["base"])
    ahead = sum(solved["rlsmith"]) - sum(solved["trl"])
    item(
        "rlsmith_improved",
        verdicts["rlsmith"],
        all(v == VERDICT for v in verdicts["rlsmith"]),
    )
    lo, hi = band(GAIN_BAND, n)
    item("rlsmith_gain", {"items": gained, "share": gained / n}, lo <= gained <= hi)
    item("trl_improved", verdicts["trl"], all(v == VERDICT for v in verdicts["trl"]))
    lo, hi = band(DIFF_BAND, n)
    item("rlsmith_minus_trl", {"items": ahead, "share": ahead / n}, lo <= ahead <= hi)
    item("step_ratio", floats("step"), all(within(v["step"], STEP_BAND) for v in x))
    item(
        "rollout_seconds_ratio",
        floats("rollout_s"),
        all(within(v["rollout_s"], ROLLOUT_S_BAND) for v in x),
    )
    m4 = {
        "rollout": all(v["rollout_tok"] >= Fraction(M4_ROLLOUT) for v in x),
        "step": all(v["step"] >= Fraction(M4_STEP) for v in x),
    }
    item("m4_rollout_missed", floats("rollout_tok"), not m4["rollout"])
    item(
        "trl_runs_more_steps",
        steps,
        all(t > r for r, t in zip(steps["rlsmith"], steps["trl"], strict=True)),
    )
    repeat = {
        "base_same_in_every_session": len({r["base"]["solved"] for r in recs}) == 1,
        "in_run_equals_shared": all(
            get(r, "arms.rlsmith.inrun_equal") == {"base": True, "tuned": True}
            for r in recs
        ),
    }
    item("evaluations_repeat", repeat, all(repeat.values()))
    return {
        "items": items,
        "m4_met": m4,
        "pooled_ci95": pooled_interval(recs),
        "sessions": {
            str(r["seed"]): {
                "solved": {who: solved[who][i] for who in solved},
                "ci95_vs_base": {a: evals(r)[a]["vs_base"]["ci95"] for a in ARMS},
                "steps_compared": x[i]["steps_compared"],
                "total_min": r["total_min"],
                "versions": r.get("versions"),
            }
            for i, r in enumerate(recs)
        },
    }


def score(recs: list[dict | None], pin: str) -> dict:
    """The study: all three seeds valid, or VOID."""
    why = []
    for i, r in enumerate(recs):
        name = f"seed {r.get('seed')}" if r else f"argument {i + 1}"
        why += [f"{name}: {w}" for w in void_reasons(r, pin)]
    if not why:
        recs = sorted(recs, key=lambda r: num(r["seed"]))
        if [num(r["seed"]) for r in recs] != list(SEEDS):
            why = [f"seeds {[r['seed'] for r in recs]}, not {list(SEEDS)}"]
    if why:
        return {"status": "VOID", "why": why}
    got = score_sessions(recs)
    hits = sum(v["hit"] for v in got["items"].values())
    out = {"status": "VALID", "why": [], "hits": hits, "of": ITEMS, **got}
    return json.loads(json.dumps(out))


def main(argv: list[str]) -> int:
    if len(argv) != 1 + len(SEEDS):
        print(__doc__)
        return 2
    print(json.dumps(score([load(Path(p)) for p in argv[1:]], pin_sha()), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
