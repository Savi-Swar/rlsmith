"""The json example's scored Kaggle session (docs/json_t4.md, session 2):
the committed record, the pinned scorer's output, and every number the
README and the doc quote from them.

Each number in the doc's outcome section and the README's json block must
come from somewhere this file names: the record, the kernel log, the
scorer's frozen constants, or a constant listed below with its source."""

from __future__ import annotations

import importlib.util
import json
import math
import re
import statistics
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "results" / "json_t4_scored.json"
SCORE = ROOT / "results" / "json_t4_scored.score.json"
LOG = ROOT / "results" / "json_t4_scored.log"
DOC = ROOT / "docs" / "json_t4.md"
README = ROOT / "README.md"
PIN = "736947fe8294db7267a1744ed626aef494434151"

# Constants with their sources (not in the record).
REHEARSAL_LOG_S = 778  # doc, "What the rehearsal measured": log ends at 778 s
REHEARSAL_ITEMS = 100  # doc, session 1: the first 100 held-out items
REHEARSAL_MIN = 8  # doc, session 1: --minutes 8
REHEARSAL_DIFF = "+0.44"  # doc, rehearsal: tuned minus base +0.44
ALLOCATION_H = "1.5"  # doc header: 1.5 Kaggle hours, Control's allocation
CI_LEVEL = "95"  # the verdict rule's 95% interval
SESSION = "2"  # the doc's session number
TIMES = {  # Kaggle push output and the 5-minute status polls (ledger row)
    "20:03:47Z": "push accepted",
    "20:34Z": "last QUEUED poll",
    "20:39Z": "first RUNNING poll",
}
DATE = "2026-12-29"
WINDOWS = ((0, 20), (20, 40), (40, 80), (80, 163))  # post hoc table rows
FROM_STEP = 40  # the post hoc text's "from step 40 on"


def scorer():
    spec = importlib.util.spec_from_file_location(
        "json_t4_summary", ROOT / "bench" / "json_t4_summary.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def record() -> dict:
    return json.loads(RECORD.read_text())


def log_seconds() -> float:
    return json.loads(LOG.read_text())[-1]["time"]


def hu(x: float, nd: int) -> str:
    """Round half up, from the number as the record prints it."""
    q = Decimal(1).scaleb(-nd)
    return str(Decimal(str(x)).quantize(q, rounding=ROUND_HALF_UP))


def whole(x: float) -> str:
    return f"{int(Decimal(str(x)).quantize(Decimal(1), ROUND_HALF_UP)):,}"


def signed(x: float) -> str:
    return f"+{x:.3f}"


def f3(x: float) -> str:
    return f"{x:.3f}"


def floor2(x: float) -> str:
    return f"{math.floor(Fraction(x) * 100) / 100:.2f}"


def ceil2(x: float) -> str:
    return f"{math.ceil(Fraction(x) * 100) / 100:.2f}"


def ci(pair: list) -> str:
    return f"(95% {signed(pair[0])} to {signed(pair[1])})"


def window_cells(lo: int, hi: int) -> tuple[str, str]:
    steps = record()["steps"]
    a, g = steps["accuracy"][lo:hi], steps["groups_learning"][lo:hi]
    return (
        f"{statistics.median(a):.2f} ({floor2(min(a))} to {ceil2(max(a))})",
        f"{statistics.median(g):g} ({min(g)} to {max(g)})",
    )


def derived() -> dict:
    """Every quoted figure, as the text prints it, from its source."""
    r = record()
    s, p, ck, st = r["summary"], r["parts"], r["check"], r["steps"]
    c = s["constrained"]
    acc = c["accuracy"]
    sc = scorer()
    log_s = log_seconds()
    g = st["groups_learning"]
    med_g = {w: statistics.median(g[w[0] : w[1]]) for w in WINDOWS}
    words = "zero one two three four five six seven eight".split()
    d = {
        "seed": str(r["seed"]),
        "n": str(s["n"]),
        "base": f3(s["base"]),
        "base_c": f3(acc["base+constrained"]),
        "tuned": f3(s["tuned"]),
        "tuned_c": f3(acc["tuned+constrained"]),
        "diff": signed(s["diff"]),
        "diff_ci": ci(s["ci95"]),
        "alone": signed(c["constrained_alone"]["diff"]),
        "alone_ci": ci(c["constrained_alone"]["ci95"]),
        "vs": signed(c["tuned_vs_constrained_base"]["diff"]),
        "vs_ci": ci(c["tuned_vs_constrained_base"]["ci95"]),
        "m1": hu(r["first_verdict_min"], 1),
        "m1b": hu(p["train"]["t_end_min"], 2),
        "m1b_whole": whole(p["train"]["t_end_min"]),
        "install_s": whole(p["install"]["seconds"]),
        "install_end": hu(p["install"]["t_end_min"], 1),
        "check_s": whole(p["check"]["seconds"]),
        "pass1": hu(ck["pass@1"], 2),
        "pass8": hu(ck["pass@8"], 2),
        "learnable": hu(ck["learnable_groups"], 1),
        "probe": hu(max(ck["probes"].values()), 3),
        "train_s": whole(p["train"]["seconds"]),
        "minutes": whole(r["config"]["args"]["minutes"]),
        "steps": str(st["n"]),
        "eval_s": whole(p["eval"]["seconds"]),
        "serve_s": whole(p["serve"]["seconds"]),
        "total": hu(r["total_min"], 1),
        "total_whole": whole(r["total_min"]),
        "median_step": hu(statistics.median(st["step_s"]), 1),
        "first_step": whole(st["step_s"][0]),
        "mem0": hu(st["mem_gb"]["0"], 1),
        "mem1": hu(st["mem_gb"]["1"], 1),
        "log_s": whole(log_s),
        "gpu_h": hu(log_s / 3600, 2),
        "used_h": hu((REHEARSAL_LOG_S + log_s) / 3600, 2),
        "prompts": str(r["config"]["cfg"]["prompts"]),
        "group": str(r["config"]["cfg"]["group"]),
        "group_word": words[r["config"]["cfg"]["group"]],
        "after": str(st["n"] - FROM_STEP),
        "from_step": str(FROM_STEP),
        "g40": f"{med_g[(40, 80)]:g}",
        "g80": f"{med_g[(80, 163)]:g}",
        "acc40": f"{statistics.median(st['accuracy'][40:80]):.2f}",
        "hits": str(json.loads(SCORE.read_text())["hits"]),
        "of": str(json.loads(SCORE.read_text())["of"]),
        "band_lo": f"+{sc.DIFF_BAND[0]:.2f}",
        "band_hi": f"+{sc.DIFF_BAND[1]:.2f}",
        "alone_lo": f"+{sc.CONSTRAINED_ALONE_BAND[0]:.2f}",
        "alone_hi": f"+{sc.CONSTRAINED_ALONE_BAND[1]:.2f}",
        "m1_max": f"{sc.M1_MAX_MIN:.1f}",
        "m1b_max": f"{sc.M1B_MAX_MIN:.1f}",
        "m1_target": f"{sc.M1_MAX_MIN:g}",
    }
    return d


def rounding():
    spec = importlib.util.spec_from_file_location(
        "readme_numbers", ROOT / "scripts" / "readme_numbers.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.directed


def readme_derived() -> dict:
    """The README's figures, rounded against rlsmith (scripts/readme_numbers.py):
    ours down, baselines and costs up, interval ends outward. The doc rounds
    to nearest; the README may differ in the last digit."""
    rd = rounding()
    r = record()
    s, c = r["summary"], r["summary"]["constrained"]
    acc, vs = c["accuracy"], c["tuned_vs_constrained_base"]

    def iv(pair: list) -> str:
        return f"(95% {rd(pair[0], '+.3f', 'down')} to {rd(pair[1], '+.3f', 'up')})"

    return {
        **derived(),
        "base": rd(s["base"], ".3f", "up"),
        "base_c": rd(acc["base+constrained"], ".3f", "up"),
        "tuned": rd(s["tuned"], ".3f", "down"),
        "tuned_c": rd(acc["tuned+constrained"], ".3f", "down"),
        "diff": rd(s["diff"], "+.3f", "down"),
        "diff_ci": iv(s["ci95"]),
        "alone": rd(c["constrained_alone"]["diff"], "+.3f", "up"),
        "vs": rd(vs["diff"], "+.3f", "down"),
        "vs_ci": iv(vs["ci95"]),
        "m1": rd(r["first_verdict_min"], ".1f", "up"),
        "m1b_whole": rd(r["parts"]["train"]["t_end_min"], "d", "up"),
        "total_whole": rd(log_seconds() / 60, "d", "up"),  # the log: GPU time
        "acc40": rd(statistics.median(r["steps"]["accuracy"][40:80]), ".2f", "down"),
        # the block also quotes the three-seed session (tests/readme_numbers.toml
        # recomputes both): its time to GO and its lowest tuned share
        "seeds_go": "3.0",
        "seeds_tuned_lo": rd(
            min(x["summary"]["tuned"] for x in seeds_record()["seeds"].values()),
            ".3f",
            "down",
        ),
    }


def seeds_record() -> dict:
    return json.loads((ROOT / "results" / "json_seeds.json").read_text())


def flat(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def outcome_section() -> str:
    # up to the later addendum, which tests/docs_numbers.toml maps
    doc = DOC.read_text()
    return doc[
        doc.index("## Session 2 outcome") : doc.index(
            "## Addendum (2026-12-30): figures rounded against rlsmith"
        )
    ]


def readme_block() -> str:
    t = README.read_text()
    return t[
        t.index("**The 1-seed run**") : t.index(
            "**Math and code: one unscored rehearsal**"
        )
    ]


NUM = re.compile(r"(?<![\w.@:+-])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\w.]?\w)")


def numbers(text: str) -> list[str]:
    """The number tokens a reader sees, after the SHA, date, times and step
    ranges are checked and taken out."""
    for sha in re.findall(r"\b[0-9a-f]{40}\b", text):
        assert sha == PIN
    text = re.sub(r"\b[0-9a-f]{40}\b", " ", text)
    for date in re.findall(r"\b\d{4}-\d\d-\d\d\b", text):
        assert date == DATE
    text = re.sub(r"\b\d{4}-\d\d-\d\d\b", " ", text)
    for t in re.findall(r"\b\d\d:\d\d(?::\d\d)?Z", text):
        assert t in TIMES, t
    text = re.sub(r"\b\d\d:\d\d(?::\d\d)?Z", " ", text)
    text = re.sub(r"(?<![\w.])(\d+)-(\d+)(?![\w.])", r"\1 to \2", text)
    return NUM.findall(text)


def allowed() -> set[str]:
    d = derived()
    ok = set(d.values())
    for v in d.values():  # the ends of the quoted intervals
        ok |= set(numbers(v))
    ok |= {REHEARSAL_DIFF, ALLOCATION_H, CI_LEVEL, SESSION}
    ok |= {str(REHEARSAL_ITEMS), str(REHEARSAL_MIN)}
    ok |= {str(i) for i in range(1, 9)}  # the prediction's item numbers
    for lo, hi in WINDOWS:  # the post hoc table's step labels and cells
        ok |= {str(lo), str(hi - 1)}
        for cell in window_cells(lo, hi):
            ok |= set(numbers(cell))
    return ok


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


def test_the_constants_restate_the_doc():
    doc = flat(DOC.read_text())
    assert f"log ends at {REHEARSAL_LOG_S} s" in doc
    assert f"the first {REHEARSAL_ITEMS} held-out items" in doc
    assert f"--minutes {REHEARSAL_MIN} --eval-limit {REHEARSAL_ITEMS}" in doc
    assert f"Tuned minus base {REHEARSAL_DIFF} (95%" in doc
    assert f"Budget: {ALLOCATION_H} Kaggle hours" in doc


@pytest.mark.parametrize("where", ["doc", "readme"])
def test_every_quoted_number_has_a_source(where):
    text = outcome_section() if where == "doc" else readme_block()
    ok = allowed()
    if where == "readme":
        for v in readme_derived().values():
            ok |= set(numbers(v)) | {v}
    stray = [n for n in numbers(text) if n not in ok]
    assert not stray, f"numbers with no source in {where}: {stray}"


def test_the_doc_puts_each_figure_where_it_belongs():
    d = derived()
    doc = flat(outcome_section())
    phrases = [
        f"**The scorer: VALID, {d['hits']} of {d['of']} items hit.**",
        f"started between two status polls at 20:34Z and 20:39Z, and ran "
        f"{d['total_whole']} minutes",
        f"kernel log ends at {d['log_s']} s (about {d['gpu_h']} GPU hours; "
        f"{ALLOCATION_H} h allocated, about {d['used_h']} h used by both sessions)",
        f"| {d['band_lo']} to {d['band_hi']} | **{d['diff']}** {d['diff_ci']} | **no** |",
        f"| {d['alone_lo']} to {d['alone_hi']} | {d['alone']} {d['alone_ci']} | yes |",
        f"tuned minus constrained base {d['vs']} {d['vs_ci']} | yes |",
        f"| at most {d['m1_max']} min | {d['m1']} min | yes |",
        f"| at most {d['m1b_max']} min | {d['m1b']} min | yes |",
        f"above the band's top end, {d['diff']} against {d['band_hi']}",
        f"base {d['base']}, constrained base {d['base_c']}, tuned {d['tuned']}, "
        f"tuned constrained {d['tuned_c']}",
        f"install {d['install_s']} s (ended at {d['install_end']} min), check "
        f"{d['check_s']} s (GO at {d['m1']} min: pass@1 {d['pass1']}, pass@8 "
        f"{d['pass8']}, learnable groups {d['learnable']}, highest probe {d['probe']}),",
        f"train {d['train_s']} s (the {d['minutes']}-minute budget ran out at "
        f"{d['steps']} steps), eval {d['eval_s']} s, serve {d['serve_s']} s; "
        f"{d['total']} min in all",
        f"Median step {d['median_step']} s ({d['first_step']} s at the first step)",
        f"Peak memory {d['mem0']} GB on the training card, {d['mem1']} GB on the "
        f"rollout card",
        f"Each step samples {d['prompts']} prompts x {d['group']}.",
        f"whose {d['group_word']} samples all score the same",
        f"From step {d['from_step']} on, a median of {d['g80']} or {d['g40']} of "
        f"the {d['prompts']} groups",
        f"most of the last {d['after']} steps (about three fifths of the step time)",
    ]
    missing = [ph for ph in phrases if flat(ph) not in doc]
    assert not missing, missing


def test_the_readme_puts_each_figure_where_it_belongs():
    d = readme_derived()
    t = flat(readme_block())
    row = (
        f"| json, 1 seed | {d['base']} | {d['tuned']} | {d['diff']} "
        f"({d['diff_ci'][5:-1]}) | IMPROVED | {d['minutes']} min training, "
        f"{d['total_whole']} min in all |"
    )
    assert row in re.sub(r" +", " ", flat(README.read_text()))
    phrases = [
        "**The 1-seed run**",
        f"**{d['n']} held-out items**",
        f"solved {d['base_c']}, {d['alone']} over plain decoding",
        f"beat that by {d['vs']} {d['vs_ci']}",
        f"added nothing: {d['tuned']} both ways",
        f"**The prediction scored {d['hits']} of {d['of']}.** The miss: the gain, "
        f"{d['diff']}, was above the frozen band of {d['band_lo']} to {d['band_hi']}.",
        f"from a {REHEARSAL_ITEMS}-item rehearsal that trained for {REHEARSAL_MIN} "
        f"minutes",
        f"{d['m1']} minutes here and 3.0 in the three-seed session (its doc gives 3.1, "
        f"counted from the kernel's start). SPEC.md's "
        f"target is {d['m1_target']} minutes as a median of three clean kernels; "
        f"these are two runs. To the end of training, {d['m1b_whole']} minutes.",
        f"in steps 40 to 79, median training accuracy was {d['acc40']} and a "
        f"median of {d['g40']} of the {d['prompts']} prompt groups",
        f"scripts/kaggle_prepare.sh scored {PIN} {d['seed']}",
    ]
    table = re.sub(r" +", " ", t)
    missing = [ph for ph in phrases if ph not in table]
    assert not missing, missing
    assert d["tuned"] == d["tuned_c"]


def test_the_post_hoc_table_restates_the_training_steps():
    steps = record()["steps"]
    assert len(steps["accuracy"]) == len(steps["groups_learning"]) == steps["n"]
    doc = DOC.read_text()
    for lo, hi in WINDOWS:
        a = steps["accuracy"][lo:hi]
        line = next(x for x in doc.splitlines() if x.startswith(f"| {lo}-{hi - 1} "))
        for cell in window_cells(lo, hi):
            assert cell in line, (lo, cell, line)
        # outward rounding: the stated range contains every step's value
        low, high = re.search(r"\((\d\.\d\d) to (\d\.\d\d)\)", line).groups()
        assert float(low) <= min(a) and max(a) <= float(high)
    assert WINDOWS[-1][1] == steps["n"]


def test_three_fifths_is_the_share_of_step_time_after_step_40():
    st = record()["steps"]["step_s"]
    share = sum(st[FROM_STEP:]) / sum(st)
    assert 0.55 <= share < 0.65
    assert "three fifths of the step time" in flat(outcome_section())


def test_the_log_is_the_scored_kernels():
    log = json.loads(LOG.read_text())
    text = "".join(e["data"] for e in log)
    assert "ALL DONE in" in text
    assert f"@{PIN}" in text
    assert f"ALL DONE in {record()['total_min']:.2f} min" in text
