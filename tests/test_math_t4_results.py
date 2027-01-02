"""The math example's scored Kaggle session (docs/math_t4.md, outcome): the
committed record, the pinned scorer's output, and what the doc says about
them that a number check can't read.

Every figure in the outcome section and in the README's math block is
recomputed by scripts/readme_numbers.py (tests/docs_numbers.toml,
tests/readme_numbers.toml); this file checks the rest."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DOC = ROOT / "docs" / "math_t4.md"
PIN = "d139736037a3311d486f17c7844a523782356546"
CAP_H = 1.02  # docs/math_t4.md, Caps


def real(name: str) -> dict:
    return json.loads((RES / name).read_text())


def log() -> list:
    return json.loads((RES / "math_t4_scored.log").read_text())


def scorer():
    spec = importlib.util.spec_from_file_location(
        "math_t4_summary", ROOT / "bench" / "math_t4_summary.py"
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
    r = real("math_t4_scored.json")
    assert r["sha"] == PIN and r["mode"] == "math" and r["seed"] == 0
    assert r["examples_planned"] == ["math"] and set(r["examples"]) == {"math"}
    assert list(r["parts"]) == ["install", "check_math", "train_math", "eval_math"]
    assert all(p["rc"] == 0 for p in r["parts"].values())
    assert f"rlsmith@{PIN}" in log()[1]["data"]
    assert PIN in outcome()


def test_the_log_is_this_records_and_fits_the_cap():
    data = "".join(e["data"] for e in log())
    s = real("math_t4_scored.json")["examples"]["math"]["summary"]
    assert json.dumps(s["diff"]) in data and "VERDICT: IMPROVED" in data
    assert log()[-1]["time"] / 3600 <= CAP_H


def test_the_frozen_scorer_gives_the_committed_score():
    r, sc = real("math_t4_scored.json"), scorer()
    got = json.loads(json.dumps(sc.score(r, PIN)))
    assert got == real("math_t4_scored.score.json")
    assert got["status"] == "VALID" and got["why"] == []
    assert got["hits"] == got["of"] == sc.ITEMS == 7
    assert all(i["hit"] for i in got["items"].values())


def test_the_outcome_table_says_what_the_scorer_says():
    rows = re.findall(r"\| (\d) \| [^|]+\| [^|]+\| [^|]+\| (yes|no) \|", outcome())
    items = real("math_t4_scored.score.json")["items"].values()
    assert rows == [
        (str(i), "yes" if x["hit"] else "no") for i, x in enumerate(items, 1)
    ]


def test_55_steps_is_the_bands_top_end():
    n = real("math_t4_scored.json")["examples"]["math"]["steps"]["n"]
    assert n == scorer().STEPS_BAND[1]
    assert f"{n}, the band's top end" in outcome()


def test_the_rescore_matched_the_run():
    """The record carries summaries; the doc's "every completion" was checked
    on the run directory (evals.jsonl against reeval.jsonl, all 1,319, base
    and tuned) and is pinned here through the summaries it implies."""
    e = real("math_t4_scored.json")["examples"]["math"]
    strip = [
        [{k: v for k, v in x.items() if k not in ("seconds", "step")} for x in e[w]]
        for w in ("evals", "reeval")
    ]
    assert strip[0] == strip[1]
    assert [x["name"] for x in strip[0]] == ["base", "tuned"]


def test_the_shared_start_with_the_rehearsal():
    """The doc discloses it: same seed and model, the same first batch, and
    the runs differ from step 1 on."""
    now = real("math_t4_scored.json")["examples"]["math"]
    then = real("mathcode_rehearsal.json")["examples"]["math"]
    for k in ("seed", "model", "prompts", "group", "lr"):
        assert float_or_text(now, k) == float_or_text(then, k), k
    for k in ("accuracy", "len"):
        assert now["steps"][k][0] == then["steps"][k][0], k
        assert now["steps"][k][1] != then["steps"][k][1], k


def float_or_text(example: dict, arg: str):
    v = example["config"]["args"][arg]
    try:
        return float(v)
    except ValueError:
        return v


def test_the_outcome_and_the_readme_state_the_limits():
    spec = (ROOT / "SPEC.md").read_text()
    m2 = next(x for x in spec.splitlines() if x.startswith("| M2 "))
    assert "3 seeds for the README row" in m2
    t, readme = outcome(), flat((ROOT / "README.md").read_text())
    for p in (
        "It is one seed.",
        "the other two have not been run",
        "It is not independent of the rehearsal",
        "nothing about other trainers",
    ):
        assert p in t, p
    for p in (
        "the other two have not been run",
        "not that the gain replicates",
        "| math, 1 seed |",
    ):
        assert p in readme, p


def test_the_prediction_is_still_the_pinned_text():
    """The outcome was appended: the text before it is the pushed file."""
    import hashlib

    t = DOC.read_text()
    before = t[: t.index("\n## Outcome (2027-01-02)")]
    assert hashlib.sha256(before.encode()).hexdigest() == PINNED_DOC_SHA256


PINNED_DOC_SHA256 = "11e3bffe9d00706ea779aa6b9f37ad36b2e71ad3719299fd098c7af3cb1f2704"  # docs/math_t4.md at math-t4-pin
