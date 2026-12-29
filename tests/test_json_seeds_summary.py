"""The three-seed session's scorer (bench/json_seeds_summary.py) on crafted
kernel records, the kernel's own seeds-mode record, and the numbers
docs/json_seeds_t4.md states."""

from __future__ import annotations

import copy
import importlib.util
import io
import json
import os
import subprocess
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PIN = "c" * 40
DOC = ROOT / "docs" / "json_seeds_t4.md"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def sc():
    return load_module("json_seeds_summary", ROOT / "bench" / "json_seeds_summary.py")


def seed_summary(
    diff=0.65, low=None, base=73, base_c=131, tuned=None, vs_low=0.40, n=300
):
    b = base / 300
    t = b + diff if tuned is None else tuned
    return {
        "verdict": "IMPROVED",
        "base": b,
        "tuned": t,
        "diff": diff,
        "ci95": [diff - 0.05 if low is None else low, diff + 0.05],
        "n": n,
        "constrained": {
            "accuracy": {
                "base": b,
                "tuned": t,
                "base+constrained": base_c / 300,
                "tuned+constrained": t,
            },
            "tuned_vs_constrained_base": {"diff": 0.5, "ci95": [vs_low, 0.6]},
        },
    }


def record(diffs=(0.65, 0.70, 0.62)):
    res = {
        "sha": PIN,
        "mode": "seeds",
        "seed": 0,
        "seeds_planned": [0, 1, 2],
        "parts": {"install": {"rc": 0}, "check": {"rc": 0}},
        "seeds": {},
    }
    for s, d in zip((0, 1, 2), diffs, strict=True):
        res["parts"][f"train_s{s}"] = {"rc": 0}
        res["parts"][f"eval_s{s}"] = {"rc": 0}
        res["seeds"][str(s)] = {
            "summary": seed_summary(diff=d),
            "config": {"args": {"seed": s}},
            "steps": {"n": 80},
        }
    return res


def hits(r: dict) -> dict:
    return {k: v["hit"] for k, v in r["items"].items()}


def test_a_record_inside_every_band_hits_eight_of_eight(sc):
    r = sc.score(record(), PIN)
    assert r["status"] == "VALID" and (r["hits"], r["of"]) == (8, 8)
    assert list(r["items"]) == [
        "verdicts",
        "m2",
        "gain_per_seed",
        "gain_mean",
        "spread",
        "base_repeats",
        "outcome",
        "ran_as_planned",
    ]
    assert r["items"]["gain_mean"]["value"] == pytest.approx((0.65 + 0.70 + 0.62) / 3)
    assert r["items"]["spread"]["value"] == pytest.approx(0.08)
    assert r["items"]["base_repeats"]["value"]["1"] == {
        "base": 73,
        "base+constrained": 131,
    }
    assert json.loads(json.dumps(r)) == r


def drop(path):
    def f(res):
        node = res
        for k in path[:-1]:
            node = node[k]
        del node[path[-1]]

    return f


def setter(path, value):
    def f(res):
        node = res
        for k in path[:-1]:
            node = node[k]
        node[path[-1]] = value

    return f


VOID_CASES = {
    "other sha": setter(["sha"], "d" * 40),
    "other mode": setter(["mode"], "scored"),
    "other seeds": setter(["seeds_planned"], [0, 1]),
    "install failed": setter(["parts", "install", "rc"], 1),
    "check failed": setter(["parts", "check", "rc"], 124),
    "seed train failed": setter(["parts", "train_s1", "rc"], 1),
    "seed train missing": drop(["parts", "train_s2"]),
    "no verdict": setter(["seeds", "0", "summary", "verdict"], None),
    "fewer items": setter(["seeds", "2", "summary", "n"], 100),
    "no constrained": drop(["seeds", "1", "summary", "constrained"]),
    "wrong seed": setter(["seeds", "2", "config", "args", "seed"], 1),
    "seed record missing": drop(["seeds", "0"]),
}


@pytest.mark.parametrize("case", sorted(VOID_CASES))
def test_void_cases(sc, case):
    res = record()
    VOID_CASES[case](res)
    r = sc.score(res, PIN)
    assert r["status"] == "VOID" and r["why"], case


def test_no_record_is_void(sc):
    assert sc.score(None, PIN) == {"status": "VOID", "why": ["no result record"]}


def items(*counts):
    """Gains as counts of the 300 items, the way the record's shares are."""
    return tuple(c / 300 for c in counts)


@pytest.mark.parametrize(
    "diffs, item, hit",
    [
        (items(150, 180, 195), "gain_per_seed", True),  # the low end counts
        (items(149, 180, 195), "gain_per_seed", False),
        (items(228, 210, 198), "gain_per_seed", True),  # the top counts
        (items(229, 210, 198), "gain_per_seed", False),
        (items(180, 180, 180), "gain_mean", True),  # 540 in all
        (items(179, 180, 180), "gain_mean", False),
        (items(228, 228, 228), "gain_mean", True),  # 684 in all
        (items(150, 195, 180), "spread", True),  # 45 counts
        (items(150, 196, 180), "spread", False),
        (items(0.76 * 300, 0.76 * 300, 0.76 * 300), "gain_mean", True),
        (items(0.50 * 300, 0.65 * 300, 0.60 * 300), "spread", True),
    ],
)
def test_the_gain_bands_include_their_ends(sc, diffs, item, hit):
    assert hits(sc.score(record(diffs), PIN))[item] is hit


def test_the_counts_in_the_doc_derive_from_the_bands(sc):
    text = " ".join(DOC.read_text().split())
    lo, hi = (round(b * 300) for b in sc.GAIN_BAND)
    mlo, mhi = (3 * round(b * 300) for b in sc.MEAN_BAND)
    want = (
        f"item 3 is {lo} to {hi} items, item 4 a sum over the three seeds of "
        f"{mlo} to {mhi}, item 5 at most {round(sc.SPREAD_MAX * 300)}, item 2 "
        f"at least {round(sc.M2_MIN_GAIN * 300)}."
    )
    assert want in text


def test_m2_needs_the_lower_end_above_zero_and_a_gain_of_015(sc):
    res = record()
    assert hits(sc.score(res, PIN))["m2"]
    res["seeds"]["1"]["summary"]["ci95"][0] = 0.0
    assert not hits(sc.score(res, PIN))["m2"]
    res = record(items(45, 195, 195))
    res["seeds"]["0"]["summary"]["ci95"][0] = 0.01
    assert hits(sc.score(res, PIN))["m2"]
    res["seeds"]["0"]["summary"]["diff"] = 44 / 300
    assert not hits(sc.score(res, PIN))["m2"]


def test_a_verdict_that_is_not_improved_misses_item_one_only(sc):
    res = record()
    res["seeds"]["2"]["summary"]["verdict"] = "NO CLEAR CHANGE"
    h = hits(sc.score(res, PIN))
    assert not h["verdicts"] and sum(h.values()) == 7


@pytest.mark.parametrize(
    "key, solved", [("base", 74), ("base", 72), ("base_c", 130), ("base_c", 132)]
)
def test_the_base_must_repeat_exactly_in_every_seed(sc, key, solved):
    res = record()
    kw = {"diff": 0.65, key: solved}
    res["seeds"]["1"]["summary"] = seed_summary(**kw)
    h = hits(sc.score(res, PIN))
    assert not h["base_repeats"]
    assert h["gain_per_seed"] and h["m2"]


def test_the_outcome_rule_and_its_tie(sc):
    res = record()
    # constrained base ties the tuned model: constrained decoding alone wins
    s = res["seeds"]["0"]["summary"]
    s["constrained"]["accuracy"]["base+constrained"] = s["tuned"]
    r = sc.score(res, PIN)
    assert r["items"]["outcome"]["value"]["0"] == sc.ALONE_WINS
    assert not r["items"]["outcome"]["hit"]
    res = record()
    res["seeds"]["2"]["summary"]["constrained"]["tuned_vs_constrained_base"]["ci95"][
        0
    ] = 0.0
    r = sc.score(res, PIN)
    assert r["items"]["outcome"]["value"]["2"] == sc.UNCLEAR
    assert not r["items"]["outcome"]["hit"]


def test_a_seed_stopped_by_its_budget_or_a_failed_eval_misses_item_eight(sc):
    res = record()
    res["seeds"]["1"]["steps"]["n"] = 79
    r = sc.score(res, PIN)
    assert r["status"] == "VALID" and not hits(r)["ran_as_planned"]
    assert sum(hits(r).values()) == 7
    res = record()
    res["parts"]["eval_s2"]["rc"] = 1
    assert not hits(sc.score(res, PIN))["ran_as_planned"]
    res = record()
    del res["parts"]["eval_s0"]  # the session stopped before seed 0's eval
    r = sc.score(res, PIN)
    assert r["items"]["ran_as_planned"]["value"]["0"]["eval_rc"] is None
    assert not hits(r)["ran_as_planned"]


def write_records(d: Path, names: list[str]) -> dict:
    out = d / "out"
    out.mkdir(parents=True)
    recs = {}
    for n in names:
        r = record()
        r["tag"] = n
        recs[n] = r
        (out / f"{n}.result.json").write_text(json.dumps(r))
    return recs


@pytest.mark.parametrize(
    "names, want",
    [
        (["install", "check", "train_s0", "eval_s0", "final"], "final"),
        (["train_s0", "eval_s0", "train_s1", "eval_s1", "train_s2"], "train_s2"),
        (["train_s0", "eval_s0", "train_s1", "eval_s1"], "eval_s1"),
        (["train_s0", "eval_s0", "train_s1"], "train_s1"),
        (["train_s0"], "train_s0"),
    ],
)
def test_load_takes_the_most_complete_record(sc, tmp_path, names, want):
    write_records(tmp_path / "k", names)
    assert sc.load(tmp_path / "k")["tag"] == want
    # and from the bundle
    buf = tmp_path / "b.tar.gz"
    with tarfile.open(buf, "w:gz") as t:
        for n in names:
            data = (tmp_path / "k" / "out" / f"{n}.result.json").read_bytes()
            info = tarfile.TarInfo(f"out/{n}.result.json")
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    assert sc.load(buf)["tag"] == want


def test_no_record_loads_as_none(sc, tmp_path):
    (tmp_path / "k" / "out").mkdir(parents=True)
    assert sc.load(tmp_path / "k") is None


def test_an_unfrozen_band_refuses_to_score(sc):
    sc.GAIN_BAND = (None, None)
    with pytest.raises(SystemExit, match="not frozen"):
        sc.score(record(), PIN)


def test_the_constants_restate_the_doc(sc):
    doc = DOC.read_text()
    assert (sc.MODE, sc.SEEDS, sc.STEPS, sc.HELD_OUT) == ("seeds", (0, 1, 2), 80, 300)
    assert "`MODE=seeds`" in doc and "--steps 80 --minutes 25" in doc
    assert "seeds 0, 1 and 2" in doc and "all 300 held-out" in doc
    assert f"`{sc.PIN_TAG}`" in doc
    assert sc.VERDICT == "IMPROVED" and "**IMPROVED** for all three seeds" in doc
    assert sc.M2_MIN_GAIN == 0.15 and "**at least +0.15**" in doc
    assert "lower end **above 0**" in doc
    assert sc.GAIN_BAND == (0.50, 0.76) and "**+0.50 and +0.76**" in doc
    assert sc.MEAN_BAND == (0.60, 0.76) and "**+0.60 and +0.76**" in doc
    assert sc.SPREAD_MAX == 0.15 and "**at most 0.15**" in doc
    assert (sc.BASE_SOLVED, sc.BASE_C_SOLVED) == (73, 131)
    assert "**73 of 300**" in doc and "**131 of 300**" in doc
    assert sc.OUTCOME == sc.TRAINING_WINS and f"**{sc.TRAINING_WINS}**" in doc
    assert "**all 80 steps**" in doc and "**exits 0**" in doc
    assert "Every band includes its ends." in doc


def test_the_constants_match_the_kernel_and_session_2(sc):
    k = load_module("kaggle_json", ROOT / "scripts" / "kaggle_json.py")
    cfg = k.SETTINGS["seeds"]
    assert tuple(cfg["seeds"]) == sc.SEEDS and cfg["steps"] == sc.STEPS
    assert cfg["eval_limit"] == 0
    r = json.loads((ROOT / "results" / "json_t4_scored.json").read_text())
    s = r["summary"]
    assert round(s["base"] * 300) == sc.BASE_SOLVED
    assert round(s["constrained"]["accuracy"]["base+constrained"] * 300) == (
        sc.BASE_C_SOLVED
    )
    # the gain band's top is the ceiling when base solves 73 of 300
    assert sc.GAIN_BAND[1] == round(1 - sc.BASE_SOLVED / 300, 2)


def test_the_docs_planning_numbers_derive_from_their_sources():
    """Every planning figure in the doc, from session 2's record, the
    kernel's settings or the ledger's figures."""
    k = load_module("kaggle_json", ROOT / "scripts" / "kaggle_json.py")
    cfg = k.SETTINGS["seeds"]
    r = json.loads((ROOT / "results" / "json_t4_scored.json").read_text())
    log = json.loads((ROOT / "results" / "json_t4_scored.log").read_text())
    st = r["steps"]["step_s"]
    p = r["parts"]
    first80 = sum(st[:80])
    overhead = p["train"]["seconds"] - sum(st)
    seed_train_min = (first80 + overhead) / 60
    session = p["install"]["seconds"] + p["check"]["seconds"]
    session += 3 * (first80 + overhead + p["eval"]["seconds"])
    used_h = (778 + log[-1]["time"]) / 3600
    text = " ".join(DOC.read_text().split())
    assert f"first 80 steps took {round(first80):,} s" in text
    assert f"took {round(overhead)} s more than its steps" in text
    assert f"about {round(seed_train_min)} minutes to train" in text
    assert f"about {round(session / 60)} minutes with install and check" in text
    assert f"about {used_h:.2f} h by their kernel logs" in text
    assert f"about {3.0 - used_h:.1f} h are left" in text
    hard_h = (cfg["session_s"] + 60) / 3600
    stated = float(text.split("so at most ")[1].split(" h.")[0])
    assert hard_h <= stated < hard_h + 0.01  # rounded up, not down
    assert f"**Session:** {cfg['session_s'] // 60} min" in text
    assert f"train {cfg['caps']['train'] // 60} min" in text
    assert f"eval {cfg['caps']['eval'] // 60} min" in text
    # the post hoc figures the step budget leans on
    acc = r["steps"]["accuracy"]
    groups = r["steps"]["groups_learning"]
    import statistics

    assert f"a median of {statistics.median(groups[40:80]):g} of the" in text
    assert f"was {statistics.median(acc[40:80]):.2f} (median)" in text
    assert f"it was {statistics.median(acc[80:]):.2f} after step 80" in text
    # the bands' reasons
    t4 = " ".join((ROOT / "docs" / "json_t4.md").read_text().split())
    assert "21 steps in the 8-minute budget" in t4 and "Tuned minus base +0.44" in t4
    assert "gained +0.44 on 100 items after 21 steps (8 minutes)" in text
    s = r["summary"]
    assert f"gained {s['diff']:+.3f} after {r['steps']['n']} steps" in text
    half = (s["ci95"][1] - s["ci95"][0]) / 2
    assert f"about ±{half:.2f} at 300 items" in text
    assert f"(1 − {s['base']:.3f} = {1 - s['base']:.3f})" in text
    assert f"and {round(p['eval']['seconds'] / 60)} to re-score" in text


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


def test_the_pin_must_hold_this_scorer(tmp_path):
    repo = tmp_path / "r"
    (repo / "bench").mkdir(parents=True)
    src = (ROOT / "bench" / "json_seeds_summary.py").read_bytes()
    f = repo / "bench" / "json_seeds_summary.py"
    f.write_bytes(src)
    git(repo, "init", "-q")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "pin")
    m = load_module("pinned_seeds", f)
    with pytest.raises(SystemExit, match="not pinned"):
        m.pin_sha()  # no tag
    git(repo, "tag", m.PIN_TAG)
    assert m.pin_sha() == git(repo, "rev-parse", "HEAD")
    f.write_bytes(src + b"# edited after the pin\n")
    with pytest.raises(SystemExit, match="does not hold this scorer"):
        m.pin_sha()


def test_the_kernels_seeds_record_scores(sc, tmp_path, monkeypatch):
    """The kernel's seeds mode, run with a fake shell that leaves what
    rlsmith train would, writes a record the scorer reads as VALID."""
    k = load_module("kaggle_json_seeds", ROOT / "scripts" / "kaggle_json.py")
    monkeypatch.setattr(k, "SHA", PIN)
    monkeypatch.setattr(k, "MODE", "seeds")
    monkeypatch.setattr(k, "OUT", str(tmp_path / "out"))
    monkeypatch.setattr(k, "BUNDLE", str(tmp_path / "rlsmith_json.tar.gz"))
    monkeypatch.setattr(k, "WORK", str(tmp_path / "w"))
    monkeypatch.setattr(k, "out", lambda cmd: "")

    def sh(cmd, cap_s, log, cwd=None):
        argv = cmd.split()
        if "train" in argv:
            run = Path(argv[argv.index("--out") + 1])
            seed = int(argv[argv.index("--seed") + 1])
            run.mkdir(parents=True)
            steps = int(argv[argv.index("--steps") + 1])
            row = {
                "step_s": 9.0,
                "reward_mean": 0.9,
                "accuracy": 0.9,
                "completion_len_mean": 60.0,
                "groups_learning": 3,
                "mem_gb": {"0": 10.0, "1": 3.0},
            }
            (run / "steps.jsonl").write_text((json.dumps(row) + "\n") * steps)
            summ = seed_summary(diff=0.6 + seed / 100)
            (run / "summary.json").write_text(json.dumps(summ))
            (run / "config.json").write_text(json.dumps({"args": {"seed": seed}}))
            (run / "evals.jsonl").write_text("")
        if "eval" in argv:
            Path(argv[argv.index("eval") + 1], "reeval.jsonl").write_text("")
        return 0, 1.0

    monkeypatch.setattr(k, "sh", sh)
    assert k.main() == 0
    for where in (tmp_path, tmp_path / "rlsmith_json.tar.gz"):
        r = sc.score(sc.load(where), PIN)
        assert r["status"] == "VALID" and r["hits"] == 8, where
    # a seed record mid-session (the hard stop after seed 1) is void
    res = sc.load(tmp_path)
    mid = copy.deepcopy(res)
    del mid["seeds"]["2"], mid["parts"]["train_s2"], mid["parts"]["eval_s2"]
    assert sc.score(mid, PIN)["status"] == "VOID"
