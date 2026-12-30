"""The scored math and code sessions' scorers (bench/math_t4_summary.py,
bench/code_t4_summary.py) on crafted records, the kernel's own math and
code records, and the numbers docs/math_t4.md and docs/code_t4.md state.
tests/test_scorers_on_real_records.py runs them on the rehearsal's real
record."""

from __future__ import annotations

import copy
import importlib.util
import io
import json
import math
import os
import re
import subprocess
import tarfile
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PIN = "d" * 40


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def scorer(example: str):
    return load_module(
        f"{example}_t4_summary", ROOT / "bench" / f"{example}_t4_summary.py"
    )


def doc(example: str) -> str:
    return " ".join((ROOT / "docs" / f"{example}_t4.md").read_text().split())


# Inside every band of its scorer: (base, tuned, ci95, steps, flags)
GOOD = {
    "math": (0.37, 0.50, [0.10, 0.16], 40, []),
    "code": (113 / 257, 113 / 257 + 0.05, [-0.01, 0.11], 30, ["length drift"]),
}
N = {"math": 1319, "code": 257}


def example_record(
    example: str, base=None, tuned=None, ci=None, steps=None, flags=None
):
    sc = scorer(example)
    g = GOOD[example]
    base = g[0] if base is None else base
    tuned = g[1] if tuned is None else tuned
    ci = g[2] if ci is None else ci
    steps = g[3] if steps is None else steps
    flags = g[4] if flags is None else flags
    n = sc.HELD_OUT
    lo, hi = ci
    verdict = "IMPROVED" if lo > 0 else ("WORSE" if hi < 0 else "NO CLEAR CHANGE")

    def ev(name, acc):
        return {
            "step": 0,
            "name": name,
            "n": n,
            "accuracy": acc,
            "ci95": [acc - 0.03, acc + 0.03],
        }

    evals = [ev("base", base), ev("tuned", tuned)]
    return {
        "check": {"verdict": "GO", "pass@1": 0.2, "pass@8": 0.6},
        "check_min": 1.0,
        "config": {
            "model": sc.MODEL,
            "args": {
                "model": sc.MODEL,
                "minutes": float(sc.MINUTES),
                "eval_limit": 0,
                "seed": 0,
            },
        },
        "evals": evals,
        "reeval": copy.deepcopy(evals),
        "steps": {
            "n": steps,
            "step_s": [50.0, 51.0],
            "accuracy": [0.3, 0.4],
            "len": [200.0, 190.0],
        },
        "summary": {
            "verdict": verdict,
            "base": base,
            "tuned": tuned,
            "diff": tuned - base,
            "ci95": [lo, hi],
            "n": n,
            "flags": [{"flag": f, "detail": "x"} for f in flags],
        },
    }


def record(example: str, **kw) -> dict:
    sc = scorer(example)
    parts = {
        name: {"rc": 0, "seconds": 10.0, "t_end_min": float(i + 1)}
        for i, name in enumerate(
            ["install", f"check_{example}", f"train_{example}", f"eval_{example}"]
        )
    }
    return {
        "sha": PIN,
        "mode": sc.MODE,
        "seed": 0,
        "examples_planned": [example],
        "examples": {example: example_record(example, **kw)},
        "parts": parts,
        "total_min": 50.0,
    }


def hits(sc, r: dict) -> dict:
    s = sc.score(r, PIN)
    assert s["status"] == "VALID", s
    return {k: v["hit"] for k, v in s["items"].items()}


@pytest.mark.parametrize("example", ["math", "code"])
def test_a_record_inside_every_band_hits_seven_of_seven(example):
    sc = scorer(example)
    s = sc.score(record(example), PIN)
    assert s["status"] == "VALID" and s["hits"] == s["of"] == 7, s
    assert len(s["items"]) == 7


def setter(path: str, value):
    def f(r):
        o = r
        keys = path.split(".")
        for k in keys[:-1]:
            o = o[int(k)] if isinstance(o, list) else o[k]
        o[keys[-1]] = value

    return f


def drop(path: str):
    def f(r):
        o = r
        keys = path.split(".")
        for k in keys[:-1]:
            o = o[k]
        del o[keys[-1]]

    return f


def void_cases(example: str):
    e = f"examples.{example}"
    return [
        (setter("sha", "e" * 40), "not the pinned"),
        (setter("mode", "mathcode"), "mode"),
        (setter("examples_planned", ["math", "code"]), "planned"),
        (setter("parts.install.rc", 1), "install did not exit 0"),
        (setter(f"parts.check_{example}.rc", 1), f"check_{example} did not exit 0"),
        (drop(f"parts.train_{example}"), f"train_{example} did not exit 0"),
        (setter(f"{e}.summary.verdict", ""), "no verdict"),
        (setter(f"{e}.summary.n", 300), "verdict on 300 items"),
        (setter(f"{e}.config.model", "Qwen/other"), "model"),
        (setter(f"{e}.config.args.model", "Qwen/other"), "model"),
        (setter(f"{e}.config.args.minutes", 15.0), "minutes 15.0"),
        (setter(f"{e}.config.args.eval_limit", 300), "eval_limit 300"),
        (setter(f"{e}.config.args.seed", 1), "seed 1"),
        (setter(f"{e}.config.args.seed", True), "seed True"),
        (setter(f"{e}.config.args.seed", False), "seed False"),
        (setter(f"{e}.config.args.seed", None), "seed None"),
        (drop(f"examples.{example}"), "no verdict"),
    ]


@pytest.mark.parametrize("example", ["math", "code"])
def test_void_cases(example):
    sc = scorer(example)
    for change, why in void_cases(example):
        r = record(example)
        change(r)
        s = sc.score(r, PIN)
        assert s["status"] == "VOID", (why, s)
        assert any(why in w for w in s["why"]), (why, s["why"])
    assert sc.score(None, PIN) == {"status": "VOID", "why": ["no result record"]}


@pytest.mark.parametrize("example", ["math", "code"])
def test_settings_written_as_text_are_read_as_numbers(example):
    """The PR 8 lesson: a record from before PR 8 writes args as text."""
    sc = scorer(example)
    r = record(example)
    args = r["examples"][example]["config"]["args"]
    args.update(minutes=str(float(sc.MINUTES)), eval_limit="0", seed="0")
    assert sc.score(r, PIN)["status"] == "VALID"
    args["seed"] = "1"
    assert any("seed '1'" in w for w in sc.score(r, PIN)["why"])


def gain_record(example: str, items: int, ci=None) -> dict:
    sc = scorer(example)
    n = sc.HELD_OUT
    base = GOOD[example][0]
    return record(example, base=base, tuned=base + items / n, ci=ci)


def test_the_math_bands_include_their_ends():
    sc = scorer("math")
    lo, hi = sc.band(sc.GAIN_BAND, 1319)
    assert (lo, hi) == (106, 263)  # docs/math_t4.md
    for items, hit in ((105, False), (106, True), (263, True), (264, False)):
        assert hits(sc, gain_record("math", items))["gain"] is hit, items
    b_lo, b_hi = sc.band(sc.BASE_BAND, 1319)
    assert (b_lo, b_hi) == (436, 553)
    for solved, hit in ((435, False), (436, True), (553, True), (554, False)):
        r = record("math", base=solved / 1319, tuned=solved / 1319 + 0.13)
        assert hits(sc, r)["base"] is hit, solved
    for steps, hit in ((29, False), (30, True), (55, True), (56, False)):
        assert hits(sc, record("math", steps=steps))["steps"] is hit, steps


def test_the_code_bands_include_their_ends():
    sc = scorer("code")
    assert sc.band(sc.GAIN_BAND, 257) == (-5, 30)  # docs/code_t4.md
    assert math.ceil(Fraction(sc.M2_MIN_GAIN) * 257) == 8
    for items, gain, m2 in (
        (-6, False, False),
        (-5, True, False),
        (7, True, False),
        (8, True, True),
        (30, True, True),
        (31, False, True),
    ):
        h = hits(sc, gain_record("code", items))
        assert (h["gain"], h["m2"]) == (gain, m2), items
    for steps, hit in ((19, False), (20, True), (40, True), (41, False)):
        assert hits(sc, record("code", steps=steps))["steps"] is hit, steps


def test_math_m2_needs_the_lower_end_above_zero_in_two_hours():
    sc = scorer("math")
    assert hits(sc, record("math", ci=[0.0, 0.2]))["m2"] is False
    assert hits(sc, record("math", ci=[0.001, 0.2]))["m2"] is True
    r = record("math")
    r["total_min"] = 120.0
    assert hits(sc, r)["m2"] is True
    r["total_min"] = 120.1
    assert hits(sc, r)["m2"] is False


def test_a_session_without_its_final_record_uses_the_last_parts_end():
    sc = scorer("math")
    r = record("math")
    del r["total_min"]
    assert sc.session_min(r) == 4.0
    r["parts"]["eval_math"]["t_end_min"] = 121.0
    assert hits(sc, r)["m2"] is False


def test_each_math_item_can_miss_alone():
    sc = scorer("math")
    cases = {
        "verdict": dict(ci=[-0.01, 0.2]),  # NO CLEAR CHANGE also misses m2
        "gain": dict(tuned=0.37 + 0.30),
        "base": dict(base=0.30, tuned=0.43),
        "steps": dict(steps=20),
        "no_flags": dict(flags=["length drift"]),
    }
    for name, kw in cases.items():
        h = hits(sc, record("math", **kw))
        missed = {k for k, v in h.items() if not v}
        want = {name, "m2"} if name == "verdict" else {name}
        assert missed == want, (name, missed)


def test_each_code_item_can_miss_alone():
    sc = scorer("code")
    b = 113 / 257
    cases = {
        "verdict": dict(ci=[-0.12, -0.001], tuned=b + 0.031),
        "base_repeats": dict(base=114 / 257, tuned=114 / 257 + 0.05),
        "length_drift": dict(flags=[]),
        "steps": dict(steps=50),
    }
    for name, kw in cases.items():
        h = hits(sc, record("code", **kw))
        missed = {k for k, v in h.items() if not v}
        assert missed == {name}, (name, missed)
    # another flag is not the length flag
    assert hits(sc, record("code", flags=["collapse"]))["length_drift"] is False


@pytest.mark.parametrize("example", ["math", "code"])
def test_ran_as_planned_needs_eval_exit_0_and_the_same_rescore(example):
    sc = scorer(example)
    r = record(example)
    r["parts"][f"eval_{example}"]["rc"] = 1
    assert hits(sc, r)["ran_as_planned"] is False
    r = record(example)
    del r["parts"][f"eval_{example}"]
    assert hits(sc, r)["ran_as_planned"] is False
    r = record(example)
    r["examples"][example]["reeval"][1]["accuracy"] += 1 / sc.HELD_OUT
    assert hits(sc, r)["ran_as_planned"] is False
    r = record(example)
    r["examples"][example]["reeval"] = r["examples"][example]["reeval"][:1]
    assert hits(sc, r)["ran_as_planned"] is False
    r = record(example)
    for key in ("evals", "reeval"):
        r["examples"][example][key] = r["examples"][example][key][:1]
    assert hits(sc, r)["ran_as_planned"] is False  # no tuned score at all


def test_the_constants_restate_the_docs():
    m, c = scorer("math"), scorer("code")
    d = doc("math")
    for s in (
        f"`{m.PIN_TAG}`",
        "between **+0.08 and +0.20**",
        "between **0.33 and 0.42**",
        "**30 to 55 steps**",
        "**at most 120 minutes**",
        "**IMPROVED**",
        "item 3 is 106 to 263 problems gained",
        "item 4 is 436 to 553 solved",
        f"model `{m.MODEL}`",
        f"{m.MINUTES} minutes, every held-out problem (eval limit 0), seed 0",
        "all 1,319",
    ):
        assert s in d, s
    assert (m.GAIN_BAND, m.BASE_BAND, m.STEPS_BAND) == (
        ("0.08", "0.20"),
        ("0.33", "0.42"),
        (30, 55),
    )
    assert m.M2_MAX_MIN == 120 and m.VERDICT == "IMPROVED" and m.HELD_OUT == 1319
    d = doc("code")
    for s in (
        f"`{c.PIN_TAG}`",
        "**at least +3 points** (0.03)",
        "between **-0.02 and +0.12**",
        "**not WORSE**",
        "**113 of 257**",
        "the **length drift** flag",
        "**20 to 40 steps**",
        "item 1 is at least 8 problems gained",
        "item 2 is -5 to 30 problems",
        f"`{c.MODEL}`, {c.MINUTES} minutes, every held-out problem (eval limit 0), seed 0",
    ):
        assert s in d, s
    assert (c.M2_MIN_GAIN, c.GAIN_BAND, c.STEPS_BAND) == (
        "0.03",
        ("-0.02", "0.12"),
        (20, 40),
    )
    assert (c.BASE_SOLVED, c.FLAG, c.NOT_VERDICT, c.HELD_OUT) == (
        113,
        "length drift",
        "WORSE",
        257,
    )
    # the doc's arithmetic for the band ends
    for share, n, shown in (
        ("0.08", 1319, "105.52"),
        ("0.20", 1319, "263.8"),
        ("0.03", 257, "7.71"),
        ("-0.02", 257, "-5.14"),
        ("0.12", 257, "30.84"),
    ):
        assert str(float(Fraction(share) * n)) == shown


def test_the_rehearsal_figures_the_docs_quote():
    r = json.loads((ROOT / "results" / "mathcode_rehearsal.json").read_text())
    m, c = r["examples"]["math"], r["examples"]["code"]
    dm, dc = doc("math"), doc("code")
    assert m["summary"]["ci95"] == [0.05, pytest.approx(0.15666666666666668)]
    assert "+0.050 to +0.157 after 17 steps on 300 problems" in dm
    assert m["steps"]["n"] == 17 and m["summary"]["n"] == 300
    assert "gained +0.103 after 17 steps of 32 prompts (544 prompts)" in dm
    assert m["config"]["args"]["prompts"] == 32 and 17 * 32 == 544
    assert "0.370 of the first 300 (95% 0.317 to 0.427)" in dm
    top = Decimal(repr(max(m["steps"]["step_s"]))).quantize(
        Decimal("0.1"), ROUND_HALF_UP
    )
    assert f"median 46.5 s and up to {top} s" in dm  # docs round half up
    assert (
        f"grew from {m['steps']['len'][0]:.0f} to {max(m['steps']['len']):.0f} tokens"
        in dm
    )
    assert m["summary"]["flags"] == [] and "the rehearsal raised none" in dm.lower()
    assert c["summary"]["n"] == 257 and round(c["summary"]["base"] * 257) == 113
    assert "trained the code example for 8 minutes, 6 steps, on all 257" in dc
    assert "+0.031, NO CLEAR CHANGE, with a length-drift flag" in dc
    rm = c["steps"]["reward_mean"]
    assert f"reward rose from {rm[0]:.3f} to {rm[-1]:.3f}" in dc
    assert "interval ran from -0.027 to +0.086" in dc
    assert "went from 105 to 39 tokens (0.37x) in 6 steps" in dc
    assert f"from {c['steps']['len'][0]} to {c['steps']['len'][-1]} tokens" in dc
    assert f"median 65.8 s and {min(c['steps']['step_s']):.1f} s at its fastest" in dc
    assert "gained +0.031 (8 problems)" in dc
    assert round(c["summary"]["diff"] * 257) == 8


def test_the_docs_planning_numbers_follow_the_trainer_rule():
    """docs: training gets the budget minus one step and 1.5 times the base
    evaluation plus 30 s (src/rlsmith/trainer.py)."""
    src = (ROOT / "src" / "rlsmith" / "trainer.py").read_text()
    assert (
        "* 1.5 + 30.0" in src and 'rec["wall_s"] + mean_step + reserve > budget' in src
    )
    r = json.loads((ROOT / "results" / "mathcode_rehearsal.json").read_text())
    base_s = r["examples"]["code"]["evals"][0]["seconds"]
    left = 30 * 60 - (1.5 * base_s + 30) - 60
    assert round(left, -1) == 1680 and "about 1,680 s" in doc("code")
    assert (math.floor(left / 75), math.floor(left / 45)) == (22, 37)
    assert "22 to 37 steps" in doc("code")
    math_base_s = 100  # about 4.4 times the rehearsal's 23 s on 300 problems
    assert round(r["examples"]["math"]["evals"][0]["seconds"]) == 23
    assert round(1319 / 300, 1) == 4.4
    left = 40 * 60 - (1.5 * math_base_s + 30) - 50
    assert round(left, -1) == 2170 and "about 2,170 s" in doc("math")
    assert (math.floor(left / 70), math.floor(left / 45)) == (31, 48)
    assert "31 to 48 steps" in doc("math")


def write_records(d: Path, example: str, names: list[str]) -> dict:
    (d / "out").mkdir(parents=True, exist_ok=True)
    recs = {}
    for n in names:
        r = record(example)
        r["tag"] = n
        (d / "out" / f"{n}.result.json").write_text(json.dumps(r))
        recs[n] = r
    return recs


@pytest.mark.parametrize("example", ["math", "code"])
@pytest.mark.parametrize(
    ("names", "want"),
    [
        (["final", "eval_X", "train_X"], "final"),
        (["eval_X", "train_X"], "eval_X"),
        (["train_X"], "train_X"),
    ],
)
def test_load_takes_the_most_complete_record(tmp_path, example, names, want):
    sc = scorer(example)
    names = [n.replace("X", example) for n in names]
    want = want.replace("X", example)
    write_records(tmp_path, example, names)
    assert sc.load(tmp_path)["tag"] == want
    buf = tmp_path / "b.tar.gz"
    with tarfile.open(buf, "w:gz") as t:
        for n in names:
            data = (tmp_path / "out" / f"{n}.result.json").read_bytes()
            info = tarfile.TarInfo(f"out/{n}.result.json")
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    assert sc.load(buf)["tag"] == want
    (tmp_path / "empty").mkdir()
    assert sc.load(tmp_path / "empty") is None


def git(repo: Path, *a: str) -> str:
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "HOME": str(repo)}
    env |= {"GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    env |= {"PATH": os.environ["PATH"]}
    return subprocess.run(
        ["git", "-C", str(repo), *a],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    ).stdout.strip()


@pytest.mark.parametrize("example", ["math", "code"])
def test_the_pin_must_hold_this_scorer(tmp_path, example):
    repo = tmp_path / "r"
    (repo / "bench").mkdir(parents=True)
    name = f"{example}_t4_summary.py"
    src = (ROOT / "bench" / name).read_bytes()
    f = repo / "bench" / name
    f.write_bytes(src)
    git(repo, "init", "-q")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "pin")
    m = load_module(f"pinned_{example}", f)
    with pytest.raises(SystemExit, match="not pinned"):
        m.pin_sha()
    git(repo, "tag", m.PIN_TAG)
    assert m.pin_sha() == git(repo, "rev-parse", "HEAD")
    f.write_bytes(src + b"# edited after the pin\n")
    with pytest.raises(SystemExit, match="does not hold this scorer"):
        m.pin_sha()


@pytest.mark.parametrize("example", ["math", "code"])
def test_the_kernels_record_scores(tmp_path, monkeypatch, example):
    """The kernel's math or code mode, run with a fake shell that leaves
    what rlsmith would, writes a record the scorer reads as VALID."""
    sc = scorer(example)
    k = load_module(f"kaggle_json_{example}", ROOT / "scripts" / "kaggle_json.py")
    monkeypatch.setattr(k, "SHA", PIN)
    monkeypatch.setattr(k, "MODE", example)
    monkeypatch.setattr(k, "OUT", str(tmp_path / "out"))
    monkeypatch.setattr(k, "BUNDLE", str(tmp_path / "rlsmith_json.tar.gz"))
    monkeypatch.setattr(k, "WORK", str(tmp_path / "w"))
    monkeypatch.setattr(k, "out", lambda cmd: "")
    ex = example_record(example)
    calls = []

    def sh(cmd, cap_s, log, cwd=None):
        calls.append(cmd)
        argv = cmd.split()
        if "check" in argv:
            d = Path(argv[argv.index("--out") + 1])
            d.mkdir(parents=True, exist_ok=True)
            (d / "check.json").write_text(json.dumps(ex["check"]))
        if "train" in argv:
            run = Path(argv[argv.index("--out") + 1])
            run.mkdir(parents=True)
            row = {
                "step_s": 50.0,
                "reward_mean": 0.4,
                "accuracy": 0.4,
                "completion_len_mean": 200.0,
                "groups_learning": 20,
                "mem_gb": {"0": 11.0, "1": 3.5},
            }
            (run / "steps.jsonl").write_text(
                (json.dumps(row) + "\n") * ex["steps"]["n"]
            )
            (run / "summary.json").write_text(json.dumps(ex["summary"]))
            minutes = float(argv[argv.index("--minutes") + 1])
            args = {"model": sc.MODEL, "minutes": minutes, "eval_limit": 0, "seed": 0}
            (run / "config.json").write_text(
                json.dumps({"model": sc.MODEL, "args": args})
            )
            (run / "evals.jsonl").write_text(
                "".join(json.dumps({"summary": e}) + "\n" for e in ex["evals"])
            )
        if argv[:1] and argv[0].endswith("rlsmith") and "eval" in argv:
            Path(argv[argv.index("eval") + 1], "reeval.jsonl").write_text(
                "".join(json.dumps({"summary": e}) + "\n" for e in ex["reeval"])
            )
        return 0, 1.0

    monkeypatch.setattr(k, "sh", sh)
    assert k.main() == 0
    assert not any("--eval-limit" in c for c in calls)  # every held-out item
    assert any(f"--minutes {sc.MINUTES} " in c for c in calls)
    for where in (tmp_path, tmp_path / "rlsmith_json.tar.gz"):
        s = sc.score(sc.load(where), PIN)
        assert s["status"] == "VALID" and s["hits"] == 7, (where, s)
    other = "code" if example == "math" else "math"
    monkeypatch.setattr(k, "MODE", other)
    assert sc.score(sc.load(tmp_path), PIN)["status"] == "VALID"  # file unchanged
    rec = sc.load(tmp_path)
    rec["mode"] = other
    assert sc.score(rec, PIN)["status"] == "VOID"
    assert re.fullmatch(r"[0-9a-f]{40}", PIN)


def _directed():
    m = load_module("readme_numbers_t4", ROOT / "scripts" / "readme_numbers.py")
    return m.directed


def test_the_addenda_round_the_rehearsal_figures_against_rlsmith():
    """Verifier 1 on PR 11: ours down, costs up, interval ends outward."""
    d = _directed()
    r = json.loads((ROOT / "results" / "mathcode_rehearsal.json").read_text())
    m, c = r["examples"]["math"], r["examples"]["code"]
    am = doc("math").split("## Addendum (2026-12-30)")[1]
    ac = doc("code").split("## Addendum (2026-12-30)")[1]
    lo, hi = m["evals"][0]["ci95"]
    assert f"interval is {d(lo, '.3f', 'down')} to {d(hi, '.3f', 'up')}" in am
    secs = d(m["evals"][0]["seconds"], ".0f", "up")
    assert f"base evaluation took {secs} s" in am
    assert f"4.4 times {secs} s is about {round(4.4 * int(secs))} s" in am
    lo, hi = c["summary"]["ci95"]
    assert f"ran from {d(lo, '+.3f', 'down')} to {d(hi, '+.3f', 'up')}" in ac
    rm = c["steps"]["reward_mean"]
    assert f"rose from {d(rm[0], '.3f', 'down')} to {d(rm[-1], '.3f', 'down')}" in ac
    fast = d(min(c["steps"]["step_s"]), ".1f", "up")
    assert f"fastest rehearsal step took {fast} s" in ac
    for a in (am, ac):
        assert "The bands, items and scorer are unchanged." in a


def test_math_item_6_misses_on_any_flag():
    """Verifier 1: not only length drift."""
    sc = scorer("math")
    for flag in ("truncation", "reward-metric gap", "train-heldout gap", "collapse"):
        assert hits(sc, record("math", flags=[flag]))["no_flags"] is False, flag


def test_code_item_5_hits_with_length_drift_among_other_flags():
    """Verifier 1: the drift flag beside another still hits."""
    sc = scorer("code")
    for flags in (["length drift", "truncation"], ["collapse", "length drift"]):
        assert hits(sc, record("code", flags=flags))["length_drift"] is True, flags


def test_math_addendum_says_item_2_counts_quota_hours():
    a = doc("math").split("## Addendum (2026-12-30)")[1]
    assert "120 session minutes, not 2 GPUs times 60 minutes" in a
    k = load_module("kaggle_json_hours", ROOT / "scripts" / "kaggle_json.py")
    assert (k.SETTINGS["math"]["session_s"] + 60) / 60 == 61
