"""The scored session's scorer (bench/json_t4_summary.py) on crafted
kernel records: what makes a session VOID, and how each item is decided."""

from __future__ import annotations

import copy
import importlib.util
import io
import json
import subprocess
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def scorer():
    spec = importlib.util.spec_from_file_location(
        "json_t4_summary", ROOT / "bench" / "json_t4_summary.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PIN = "a" * 40


@pytest.fixture
def sc():
    """The scorer with test bands of its own, so these tests read the rules
    and not the frozen numbers (test_the_constants_restate_the_doc does)."""
    m = scorer()
    m.DIFF_BAND = (0.05, 0.30)
    m.CONSTRAINED_ALONE_BAND = (0.00, 0.25)
    m.OUTCOME = m.TRAINING_WINS
    m.M1_MAX_MIN = 10.0
    m.M1B_MAX_MIN = 45.0
    m.EVAL_STRICT_RC0 = True
    return m


def cmp(a: str, b: str, diff: float, lo: float, hi: float) -> dict:
    return {"a": a, "b": b, "diff": diff, "ci95": [lo, hi], "n": 300}


def record(sc, **over) -> dict:
    acc = {
        "base": 0.40,
        "tuned": 0.60,
        "base+constrained": 0.50,
        "tuned+constrained": 0.65,
    }
    res = {
        "sha": PIN,
        "mode": "scored",
        "seed": sc.SEED,
        "parts": {
            p: {"rc": 0, "seconds": 1.0, "t_end_min": t}
            for p, t in zip(sc.PARTS, (3.0, 6.0, 40.0, 44.0, 45.0), strict=True)
        },
        "first_verdict_min": 6.0,
        "summary": {
            "verdict": "IMPROVED",
            "base": 0.40,
            "tuned": 0.60,
            "diff": 0.20,
            "ci95": [0.14, 0.26],
            "n": 300,
            "constrained": {
                "accuracy": acc,
                "constrained_alone": cmp("base", "base+constrained", 0.10, 0.05, 0.15),
                "tuned_vs_constrained_base": cmp(
                    "base+constrained", "tuned", 0.10, 0.04, 0.16
                ),
                "tuned_constrained_vs_constrained_base": cmp(
                    "base+constrained", "tuned+constrained", 0.15, 0.1, 0.2
                ),
            },
            "constrained_error": None,
        },
    }
    for k, v in over.items():
        res[k] = v
    return res


def test_a_session_as_predicted_hits_every_item(sc):
    r = sc.score(record(sc), PIN)
    assert r["status"] == "VALID" and r["hits"] == r["of"] == 8


@pytest.mark.parametrize(
    "change, reason",
    [
        (lambda r: r.update(sha="b" * 40), "is not the pin"),
        (lambda r: r.update(mode="rehearsal"), "mode"),
        (lambda r: r.update(seed=0), "seed 0"),
        (lambda r: r["parts"]["install"].update(rc=1), "part install rc 1"),
        (lambda r: r["parts"]["check"].update(rc=124), "part check rc 124"),
        (lambda r: r["parts"].pop("train"), "part train rc None"),
        (lambda r: r["summary"].update(n=100), "on 100 items"),
        (lambda r: r["summary"].pop("verdict"), "no verdict"),
        (
            lambda r: r["summary"].update(constrained=None, constrained_error=["x"]),
            "no constrained summary",
        ),
    ],
)
def test_void_sessions_score_nothing(sc, change, reason):
    res = record(sc)
    change(res)
    r = sc.score(res, PIN)
    assert r["status"] == "VOID" and r["items"] == {}
    assert any(reason in w for w in r["why"]), r["why"]


def test_no_record_is_void(sc):
    assert sc.score(None, PIN)["status"] == "VOID"


def test_eval_and_serve_failures_miss_items_without_voiding(sc):
    res = record(sc)
    res["parts"]["eval"]["rc"] = 1
    res["parts"]["serve"]["rc"] = 7
    r = sc.score(res, PIN)
    assert r["status"] == "VALID"
    assert not r["items"]["eval_strict"]["hit"]
    assert not r["items"]["ran_as_planned"]["hit"]
    assert r["hits"] == 6


def test_bands_are_closed_and_each_item_reads_its_own_field(sc):
    res = record(sc)
    res["summary"]["diff"] = sc.DIFF_BAND[1]
    assert sc.score(res, PIN)["items"]["diff"]["hit"]
    res["summary"]["diff"] = sc.DIFF_BAND[1] + 1e-9
    r = sc.score(res, PIN)["items"]
    assert not r["diff"]["hit"] and r["verdict"]["hit"]
    res = record(sc, first_verdict_min=sc.M1_MAX_MIN + 0.01)
    r = sc.score(res, PIN)["items"]
    assert not r["m1"]["hit"] and r["m1b"]["hit"]
    res = record(sc)
    res["parts"]["train"]["t_end_min"] = sc.M1B_MAX_MIN + 0.01
    r = sc.score(res, PIN)["items"]
    assert not r["m1b"]["hit"] and r["m1"]["hit"]
    res = record(sc)
    res["summary"]["constrained"]["constrained_alone"]["diff"] = -0.01
    r = sc.score(res, PIN)["items"]
    assert not r["constrained_alone"]["hit"] and r["diff"]["hit"]
    res = record(sc)
    res["summary"]["verdict"] = "NO CLEAR CHANGE"
    r = sc.score(res, PIN)["items"]
    assert not r["verdict"]["hit"] and r["diff"]["hit"]


def test_every_bound_is_inclusive(sc):
    res = record(sc, first_verdict_min=sc.M1_MAX_MIN)
    res["summary"]["diff"] = sc.DIFF_BAND[0]
    res["summary"]["constrained"]["constrained_alone"]["diff"] = (
        sc.CONSTRAINED_ALONE_BAND[0]
    )
    res["parts"]["train"]["t_end_min"] = sc.M1B_MAX_MIN
    r = sc.score(res, PIN)["items"]
    assert all(r[k]["hit"] for k in ("diff", "constrained_alone", "m1", "m1b"))
    res["summary"]["constrained"]["constrained_alone"]["diff"] = (
        sc.CONSTRAINED_ALONE_BAND[1]
    )
    assert sc.score(res, PIN)["items"]["constrained_alone"]["hit"]


def test_the_three_outcomes(sc):
    c = record(sc)["summary"]["constrained"]
    assert sc.outcome(c) == sc.TRAINING_WINS
    tie = copy.deepcopy(c)
    tie["accuracy"]["base+constrained"] = tie["accuracy"]["tuned"]
    assert sc.outcome(tie) == sc.ALONE_WINS  # a tie goes to the free decoder
    unclear = copy.deepcopy(c)
    unclear["tuned_vs_constrained_base"]["ci95"] = [0.0, 0.2]
    assert sc.outcome(unclear) == sc.UNCLEAR
    res = record(sc)
    res["summary"]["constrained"] = unclear
    assert not sc.score(res, PIN)["items"]["outcome"]["hit"]


def test_it_reads_the_final_record_else_eval_else_train_from_a_dir_or_bundle(
    sc, tmp_path
):
    final, ev, train = record(sc), record(sc, seed=98), record(sc, seed=99)
    d = tmp_path / "k" / "out"
    d.mkdir(parents=True)
    (d / "train.result.json").write_text(json.dumps(train))
    assert sc.load(tmp_path / "k")["seed"] == 99
    (d / "eval.result.json").write_text(json.dumps(ev))
    assert sc.load(tmp_path / "k")["seed"] == 98
    (d / "final.result.json").write_text(json.dumps(final))
    assert sc.load(tmp_path / "k")["seed"] == sc.SEED
    tgz = tmp_path / "rlsmith_json.tar.gz"
    with tarfile.open(tgz, "w:gz") as t:
        data = json.dumps(train).encode()
        ti = tarfile.TarInfo("out/train.result.json")
        ti.size = len(data)
        t.addfile(ti, io.BytesIO(data))
    assert sc.load(tgz)["seed"] == 99
    assert sc.load(tmp_path / "empty") is None


def test_an_unfrozen_prediction_refuses_to_score():
    m = scorer()
    m.OUTCOME = None
    m.DIFF_BAND = (0.0, 1.0)
    m.CONSTRAINED_ALONE_BAND = (0.0, 1.0)
    m.M1_MAX_MIN = m.M1B_MAX_MIN = 1.0
    m.EVAL_STRICT_RC0 = True
    with pytest.raises(SystemExit, match="OUTCOME is not set"):
        m.score(None, PIN)


def test_the_constants_restate_the_doc():
    """The scorer's frozen numbers are the ones docs/json_t4.md states."""
    m = scorer()
    doc = (ROOT / "docs" / "json_t4.md").read_text()
    assert m.VERDICTS == ("IMPROVED",) and "| Verdict" in doc
    assert m.DIFF_BAND == (0.30, 0.70) and "**+0.30 and +0.70**" in doc
    assert m.CONSTRAINED_ALONE_BAND == (0.10, 0.32)
    assert "**+0.10 and +0.32**" in doc
    assert m.OUTCOME == m.TRAINING_WINS and f"**{m.TRAINING_WINS}**" in doc
    assert m.M1_MAX_MIN == 10.0 and "at most **10.0 min**" in doc
    assert m.M1B_MAX_MIN == 40.0 and "at most **40.0 min**" in doc
    assert m.EVAL_STRICT_RC0 is True and "**exits 0**" in doc
    assert (m.MODE, m.SEED, m.HELD_OUT) == ("scored", 1, 300)
    assert "seed 1 (the rehearsal used 0)" in doc and "all 300 held-out" in doc
    assert f"`{m.PIN_TAG}`" in doc
    for name in m.OUTCOMES:
        assert name[0].upper() + name[1:] in doc, name


def git(repo: Path, *a: str) -> str:
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "HOME": str(repo)}
    env |= {"GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    env |= {"PATH": __import__("os").environ["PATH"]}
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
    src = (ROOT / "bench" / "json_t4_summary.py").read_bytes()
    f = repo / "bench" / "json_t4_summary.py"
    f.write_bytes(src)
    git(repo, "init", "-q")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "pin")
    spec = importlib.util.spec_from_file_location("pinned", f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    with pytest.raises(subprocess.CalledProcessError):
        m.pin_sha()  # no tag
    git(repo, "tag", m.PIN_TAG)
    assert m.pin_sha() == git(repo, "rev-parse", "HEAD")
    f.write_bytes(src + b"# edited after the pin\n")
    with pytest.raises(SystemExit, match="not the one"):
        m.pin_sha()


def test_an_eval_that_passed_counts_when_the_session_stopped_in_serve(sc, tmp_path):
    """The hard stop or a stuck serve leaves no final record: the eval
    part's record still carries eval's exit code, so item 7 can hit and only
    item 8 misses."""
    ev = record(sc)
    del ev["parts"]["serve"]
    d = tmp_path / "k" / "out"
    d.mkdir(parents=True)
    (d / "train.result.json").write_text(json.dumps(record(sc, parts={})))
    (d / "eval.result.json").write_text(json.dumps(ev))
    r = sc.score(sc.load(tmp_path / "k"), PIN)
    assert r["status"] == "VALID"
    assert r["items"]["eval_strict"]["hit"]
    assert not r["items"]["ran_as_planned"]["hit"]
    assert r["items"]["ran_as_planned"]["value"]["serve"] is None
