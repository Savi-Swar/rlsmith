"""The json example's scored Kaggle session (docs/json_t4.md, session 2):
the committed record, the pinned scorer's output, and the numbers the
README and the doc quote from them."""

from __future__ import annotations

import importlib.util
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "results" / "json_t4_scored.json"
SCORE = ROOT / "results" / "json_t4_scored.score.json"
PIN = "736947fe8294db7267a1744ed626aef494434151"


def scorer():
    spec = importlib.util.spec_from_file_location(
        "json_t4_summary", ROOT / "bench" / "json_t4_summary.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def record() -> dict:
    return json.loads(RECORD.read_text())


def test_the_committed_score_is_the_scorers_output_on_the_record():
    res = record()
    assert res["sha"] == PIN
    assert scorer().score(res, PIN) == json.loads(SCORE.read_text())


def test_seven_of_eight_and_the_miss_is_the_gain():
    s = json.loads(SCORE.read_text())
    assert s["status"] == "VALID"
    assert (s["hits"], s["of"]) == (7, 8)
    missed = [k for k, v in s["items"].items() if not v["hit"]]
    assert missed == ["diff"]
    assert s["items"]["diff"]["value"] > 0.70


def f3(x: float) -> str:
    return f"{x:.3f}"


def signed(x: float) -> str:
    return f"+{x:.3f}"


def test_the_readme_and_doc_quote_the_record():
    r = record()["summary"]
    c = r["constrained"]
    readme = (ROOT / "README.md").read_text()
    doc = (ROOT / "docs" / "json_t4.md").read_text()
    row = (
        f"| json    | {f3(r['base'])}           | {f3(r['tuned'])} | "
        f"{signed(r['diff'])} ({signed(r['ci95'][0])} to {signed(r['ci95'][1])}) "
        f"| {r['verdict']} |"
    )
    assert row in readme
    acc = c["accuracy"]
    alone = c["constrained_alone"]
    vs = c["tuned_vs_constrained_base"]
    assert f"solved {f3(acc['base+constrained'])}, {signed(alone['diff'])}" in readme
    assert (
        f"{signed(vs['diff'])} (95% {signed(vs['ci95'][0])} to "
        f"{signed(vs['ci95'][1])})" in readme
    )
    assert acc["tuned"] == acc["tuned+constrained"]
    for text in (
        f"base {f3(r['base'])}, constrained base {f3(acc['base+constrained'])}, tuned",
        f"{signed(alone['diff'])} (95% {signed(alone['ci95'][0])} to "
        f"{signed(alone['ci95'][1])})",
        f"**{signed(r['diff'])}** (95% {signed(r['ci95'][0])} to "
        f"{signed(r['ci95'][1])})",
    ):
        assert text in doc.replace("\n", " "), text


def test_the_post_hoc_table_restates_the_training_steps():
    steps = record()["steps"]
    acc, groups = steps["accuracy"], steps["groups_learning"]
    assert len(acc) == len(groups) == steps["n"] == 163
    doc = (ROOT / "docs" / "json_t4.md").read_text()
    for lo, hi in ((0, 20), (20, 40), (40, 80), (80, 163)):
        a, g = acc[lo:hi], groups[lo:hi]
        label = f"{lo}-{hi - 1}"
        cells = (
            f"{statistics.median(a):.2f} ({min(a):.2f} to {max(a):.2f})",
            f"{statistics.median(g):g} ({min(g)} to {max(g)})",
        )
        line = next(x for x in doc.splitlines() if x.startswith(f"| {label} "))
        for cell in cells:
            assert cell in line, (label, cell, line)
    share = sum(steps["step_s"][40:]) / sum(steps["step_s"])
    assert 0.55 <= share < 0.65  # "about three fifths of the step time"
