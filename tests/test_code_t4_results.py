"""The code example's scored Kaggle session (docs/code_t4.md, outcome): the
committed record, the pinned scorer's output, and what the doc says about
them that a number check can't read.

Every figure in the outcome section and in the README's code block is
recomputed by scripts/readme_numbers.py (tests/docs_numbers.toml,
tests/readme_numbers.toml); this file checks the rest."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DOC = ROOT / "docs" / "code_t4.md"
PIN = "d139736037a3311d486f17c7844a523782356546"
CAP_H = 0.85  # docs/code_t4.md, Caps
FENCE = re.compile(r"```.*?(```|$)", re.S)
# docs/code_t4.md before the outcome was appended (the pin and two addenda)
BEFORE_SHA256 = "2d3caf8aebef2f2a760314b0b4f2140c08661c35ad81188c69e80335609e8da9"


def real(name: str) -> dict:
    return json.loads((RES / name).read_text())


def log() -> list:
    return json.loads((RES / "code_t4_scored.log").read_text())


def evals() -> tuple[dict, dict]:
    text = (RES / "code_t4_scored.evals.jsonl").read_text()
    base, tuned = (json.loads(row) for row in text.splitlines())
    return base, tuned


def scorer():
    spec = importlib.util.spec_from_file_location(
        "code_t4_summary", ROOT / "bench" / "code_t4_summary.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def flat(t: str) -> str:
    return re.sub(r"\s+", " ", t)


def outcome() -> str:
    t = DOC.read_text()
    return flat(t[t.index("## Outcome (2027-01-02)") :])


def test_the_record_is_the_pinned_session():
    r = real("code_t4_scored.json")
    assert r["sha"] == PIN and r["mode"] == "code" and r["seed"] == 0
    assert r["examples_planned"] == ["code"] and set(r["examples"]) == {"code"}
    assert list(r["parts"]) == ["install", "check_code", "train_code", "eval_code"]
    assert all(p["rc"] == 0 for p in r["parts"].values())
    assert f"rlsmith@{PIN}" in log()[1]["data"]
    assert PIN in outcome()


def test_the_log_is_this_records_and_fits_the_cap():
    data = "".join(e["data"] for e in log())
    s = real("code_t4_scored.json")["examples"]["code"]["summary"]
    assert json.dumps(s["diff"]) in data and "VERDICT: NO CLEAR CHANGE" in data
    assert log()[-1]["time"] / 3600 <= CAP_H


def test_the_evals_file_is_this_records():
    e = real("code_t4_scored.json")["examples"]["code"]
    for row, want in zip(evals(), e["evals"], strict=True):
        assert row["name"] == want["name"] and row["seconds"] == want["seconds"]
        assert len(row["solved"]) == want["n"]
        assert sum(map(bool, row["solved"])) / want["n"] == want["accuracy"]


def test_the_frozen_scorer_gives_the_committed_score():
    r, sc = real("code_t4_scored.json"), scorer()
    got = json.loads(json.dumps(sc.score(r, PIN)))
    assert got == real("code_t4_scored.score.json")
    assert got["status"] == "VALID" and got["why"] == []
    assert got["of"] == sc.ITEMS == 7
    assert [k for k, i in got["items"].items() if not i["hit"]] == ["m2"]


def test_the_outcome_table_says_what_the_scorer_says():
    rows = re.findall(r"\| (\d) \| [^|]+\| [^|]+\| [^|]+\| (yes|no) \|", outcome())
    items = real("code_t4_scored.score.json")["items"].values()
    assert rows == [
        (str(i), "yes" if x["hit"] else "no") for i, x in enumerate(items, 1)
    ]


def test_the_flags_the_doc_names_are_the_runs():
    s = real("code_t4_scored.json")["examples"]["code"]["summary"]
    assert [f["flag"] for f in s["flags"]] == ["train-heldout gap", "length drift"]
    readme = flat((ROOT / "README.md").read_text())
    for f in s["flags"]:
        assert f["flag"] in outcome().lower()
    assert "train-heldout gap flag fired" in readme
    assert "length-drift flag fired too" in readme


def test_the_rescore_matched_the_run():
    e = real("code_t4_scored.json")["examples"]["code"]
    strip = [
        [{k: v for k, v in x.items() if k not in ("seconds", "step")} for x in e[w]]
        for w in ("evals", "reeval")
    ]
    assert strip[0] == strip[1]
    assert [x["name"] for x in strip[0]] == ["base", "tuned"]


def test_what_the_doc_says_about_the_saved_answers():
    base, tuned = evals()
    for row in (base, tuned):
        assert row["kept"] == 50 and all(row["completions"][:50])
        assert not any(row["completions"][50:])
    outside = [
        sum(bool(FENCE.sub("", c).strip()) for c in row["completions"][:50])
        for row in (base, tuned)
    ]
    assert outside == [12, 0] and "12 have text outside the code block" in outcome()
    assert not any("#" in c for c in tuned["completions"][:50])
    hard = [i for i, c in enumerate(tuned["completions"][:50]) if '== "383"' in c]
    assert len(hard) == 1 and tuned["solved"][hard[0]] and not base["solved"][hard[0]]
    assert 'return str(number) == "383"' in tuned["completions"][hard[0]]
    assert 'return str(number) == "383"' in outcome()


def test_the_shared_start_with_the_rehearsal():
    """The doc discloses it: same seed, model and problems, the same first
    batch, and the runs differ from step 1 on."""
    now = real("code_t4_scored.json")["examples"]["code"]
    then = real("mathcode_rehearsal.json")["examples"]["code"]
    for k in ("seed", "model", "prompts", "group", "lr"):
        a, b = (str(x["config"]["args"][k]) for x in (now, then))
        assert a == b or float(a) == float(b), k
    assert now["summary"]["n"] == then["summary"]["n"]
    assert now["steps"]["n"] == 5 * then["steps"]["n"]
    for k in ("accuracy", "len"):
        assert now["steps"][k][0] == then["steps"][k][0], k
        assert now["steps"][k][1] != then["steps"][k][1], k


def test_the_readme_reports_the_miss():
    readme = flat((ROOT / "README.md").read_text())
    for p in (
        "| code, 1 seed |",
        "NO CLEAR CHANGE; target missed",
        "short of its target",
        "so it is missed, and the interval includes zero",
        "One seed; SPEC.md asks for three",
    ):
        assert p in readme, p
    for p in ("It is one seed", "not independent of the rehearsal", "includes both"):
        assert p in outcome(), p


def test_the_prediction_is_still_the_pushed_text():
    """The outcome was appended: the text before it is the pushed file."""
    t = DOC.read_text()
    before = t[: t.index("\n## Outcome (2027-01-02)")]
    assert hashlib.sha256(before.encode()).hexdigest() == BEFORE_SHA256
