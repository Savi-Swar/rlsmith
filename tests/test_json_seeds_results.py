"""The json example's three-seed Kaggle session (docs/json_seeds_t4.md):
the committed record, the pinned scorer's VOID and why, the post hoc
rescore, and every number the doc's outcome and the README quote.

Each number in the doc's outcome section and in the README's three-seed
block and row must come from the record, the kernel log, session 2's
record, the scorer, or a constant listed below with its source."""

from __future__ import annotations

import copy
import importlib.util
import json
import re
import statistics
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DOC = ROOT / "docs" / "json_seeds_t4.md"
README = ROOT / "README.md"
PIN = "6856b5435738602a72bf14955d6bbf5102a31604"
SEEDS = ("0", "1", "2")

# Constants with their sources (not in this session's record).
TIMES = {"23:32:31Z": "push accepted", "23:33:18Z": "RUNNING status check"}
DATE = "2026-12-30"
ALLOCATION = "3.0"  # Control, 2026-12-29 23:02Z (this doc's header)
EARLIER_LOG_S = 778 + 2042.6  # the first two sessions' kernel logs
EXPECTED_MIN = "62"  # this doc's frozen "Expected time"


def scorer():
    spec = importlib.util.spec_from_file_location(
        "json_seeds_summary", ROOT / "bench" / "json_seeds_summary.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def record() -> dict:
    return json.loads((RES / "json_seeds.json").read_text())


def log_seconds() -> float:
    return json.loads((RES / "json_seeds.log").read_text())[-1]["time"]


def hu(x: float, nd: int) -> str:
    return str(Decimal(str(x)).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def down(x: float) -> str:
    """A lower range end, rounded outward (down) to 3 places, signed."""
    return f"+{Decimal(str(x)).quantize(Decimal('0.001'), rounding=ROUND_FLOOR)}"


def up(x: float) -> str:
    """An upper range end, rounded outward (up) to 3 places, signed."""
    return f"+{Decimal(str(x)).quantize(Decimal('0.001'), rounding=ROUND_CEILING)}"


def whole(x: float) -> str:
    return f"{int(Decimal(str(x)).quantize(Decimal(1), ROUND_HALF_UP)):,}"


def signed(x: float) -> str:
    return f"+{x:.3f}"


def f3(x: float) -> str:
    return f"{x:.3f}"


def ci(pair: list) -> str:
    return f"({signed(pair[0])} to {signed(pair[1])})"


def first_divergence() -> int:
    """Steps seed 1 here and session 2's seed 1 had in common."""
    a = record()["seeds"]["1"]["steps"]["accuracy"]
    b = json.loads((RES / "json_t4_scored.json").read_text())["steps"]["accuracy"]
    return next(i for i in range(len(a)) if a[i] != b[i])


def per_seed() -> dict:
    r = record()
    out = {}
    for s in SEEDS:
        rec = r["seeds"][s]
        sm = rec["summary"]
        c = sm["constrained"]
        vs = c["tuned_vs_constrained_base"]
        out[s] = {
            "base": f"{round(sm['base'] * 300)}/300",
            "base_c": f"{round(c['accuracy']['base+constrained'] * 300)}/300",
            "tuned": f3(sm["tuned"]),
            "diff": signed(sm["diff"]),
            "ci": ci(sm["ci95"]),
            "vs": signed(vs["diff"]),
            "vs_ci": ci(vs["ci95"]),
            "steps": str(rec["steps"]["n"]),
            "train_s": f"{whole(r['parts'][f'train_s{s}']['seconds'])} s",
        }
    return out


def derived() -> dict:
    r = record()
    summ = [r["seeds"][s]["summary"] for s in SEEDS]
    diffs = [s["diff"] for s in summ]
    evals = [r["parts"][f"eval_s{s}"]["seconds"] for s in SEEDS]
    log_s = log_seconds()
    post = json.loads((RES / "json_seeds.posthoc_score.json").read_text())
    vs = [s["constrained"]["tuned_vs_constrained_base"]["diff"] for s in summ]
    return {
        "log_s": whole(log_s),
        "gpu_h": hu(log_s / 3600, 2),
        "used_h": hu((EARLIER_LOG_S + log_s) / 3600, 2),
        "mean": signed(statistics.fmean(diffs)),
        "spread": f3(max(diffs) - min(diffs)),
        "eval_lo": f"{min(evals):.1f}",
        "eval_hi": f"{max(evals):.1f}",
        "install": whole(r["parts"]["install"]["seconds"]),
        "go": hu(r["first_verdict_min"], 1),
        "total": hu(r["total_min"], 1),
        "total_whole": whole(r["total_min"]),
        "post_hits": str(post["hits"]),
        "post_of": str(post["of"]),
        "common": str(first_divergence()),
        "tuned_lo": f3(min(s["tuned"] for s in summ)),
        "tuned_hi": f3(max(s["tuned"] for s in summ)),
        "diff_lo": down(min(diffs)),
        "diff_hi": up(max(diffs)),
        "low_min": down(min(s["ci95"][0] for s in summ)),
        "vs_min": down(min(vs)),
        "steps": str(r["seeds"]["0"]["steps"]["n"]),
        "m2": f"+{scorer().M2_MIN_GAIN:.2f}",
        "n": str(summ[0]["n"]),
    }


def readme_derived() -> dict:
    """The README's figures, rounded against rlsmith (scripts/readme_numbers.py):
    our gains down, the base model (a baseline) and costs up. The doc rounds
    to nearest; the README may differ in the last digit."""
    spec = importlib.util.spec_from_file_location(
        "readme_numbers", ROOT / "scripts" / "readme_numbers.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rd = mod.directed
    r = record()
    diffs = [r["seeds"][s]["summary"]["diff"] for s in SEEDS]
    return {
        **derived(),
        "gains": [rd(x, "+.3f", "down") for x in diffs],
        "mean": rd(statistics.fmean(diffs), "+.3f", "down"),
        # the top of the span of our gains is still a gain: down
        "diff_hi": rd(max(diffs), "+.3f", "down"),
        "base_up": rd(r["seeds"]["0"]["summary"]["base"], ".3f", "up"),
        "total_whole": rd(log_seconds() / 60, "d", "up"),  # the log: GPU time
    }


def flat(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def outcome_section() -> str:
    # up to the later rounding addendum, which tests/docs_numbers.toml maps
    doc = DOC.read_text()
    return doc[
        doc.index("## Outcome (2026-12-30)") : doc.index(
            "## Addendum (2026-12-30): the outcome's figures rounded against rlsmith"
        )
    ]


def readme_block() -> str:
    t = README.read_text()
    return t[t.index("**Three seeds**") : t.index("**The 1-seed run**")]


def readme_row() -> str:
    line = next(x for x in README.read_text().splitlines() if "| json, 3 seeds" in x)
    return line


NUM = re.compile(r"(?<![\w.@:+-])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\w.]?\w)")


def numbers(text: str) -> list[str]:
    for sha in re.findall(r"\b[0-9a-f]{40}\b", text):
        assert sha == PIN
    text = re.sub(r"\b[0-9a-f]{40}\b", " ", text)
    for date in re.findall(r"\b\d{4}-\d\d-\d\d\b", text):
        assert date == DATE
    text = re.sub(r"\b\d{4}-\d\d-\d\d\b", " ", text)
    for t in re.findall(r"\b\d\d:\d\d(?::\d\d)?Z", text):
        assert t in TIMES, t
    text = re.sub(r"\b\d\d:\d\d(?::\d\d)?Z", " ", text)
    return NUM.findall(text)


def allowed() -> set[str]:
    ok = set()
    for v in list(derived().values()) + [
        x for seed in per_seed().values() for x in seed.values()
    ]:
        ok |= set(numbers(v)) | {v}
    ok |= {ALLOCATION, EXPECTED_MIN, "95"}
    ok |= set(SEEDS) | {"6", "8"}  # seed labels; the doc's item 6; 8 items
    ok |= {str(len(SEEDS))}  # "3 seeds"
    ok |= {"2"}  # "2x T4" is cut by the tokenizer; "the first 2 steps" is derived
    return ok


def test_the_raw_files_are_the_kernels():
    r = record()
    assert r["sha"] == PIN and r["mode"] == "seeds" and r["seeds_planned"] == [0, 1, 2]
    text = "".join(e["data"] for e in json.loads((RES / "json_seeds.log").read_text()))
    assert f"@{PIN}" in text
    # printed a moment after total_min was stored
    done = float(re.search(r"ALL DONE in (\d+\.\d+) min", text).group(1))
    assert 0 <= done - r["total_min"] <= 0.02


def test_the_committed_score_is_the_pinned_scorers_void():
    sc = scorer()
    got = sc.score(record(), PIN)
    assert got == json.loads((RES / "json_seeds.score.json").read_text())
    assert got == {
        "status": "VOID",
        "why": [f"seed {s}: its run is not seed {s}" for s in SEEDS],
    }


def test_the_void_comes_from_seeds_written_as_text():
    """rlsmith train writes every argument as text; the run's own config
    still carries its seed, as a number under cfg."""
    r = record()
    for s in SEEDS:
        cfg = r["seeds"][s]["config"]
        assert cfg["args"]["seed"] == s  # text, not the number
        assert cfg["cfg"]["seed"] == int(s)
    s2 = json.loads((RES / "json_t4_scored.json").read_text())
    assert s2["config"]["args"]["seed"] == "1"  # session 2's record showed it


def test_the_posthoc_rescore_changes_only_the_seed_read():
    sc = scorer()
    fixed = copy.deepcopy(record())
    for s in SEEDS:
        fixed["seeds"][s]["config"]["args"]["seed"] = int(s)
    want = json.loads((RES / "json_seeds.posthoc_score.json").read_text())
    assert sc.score(fixed, PIN) == want
    assert want["status"] == "VALID" and (want["hits"], want["of"]) == (8, 8)


def test_every_parts_ran_and_each_seed_trained_80_steps():
    r = record()
    assert all(p["rc"] == 0 for p in r["parts"].values())
    assert len(r["parts"]) == 8
    for s in SEEDS:
        assert r["seeds"][s]["steps"]["n"] == 80
        assert r["seeds"][s]["summary"]["verdict"] == "IMPROVED"


def test_the_doc_table_restates_each_seed():
    lines = outcome_section().splitlines()
    for s, v in per_seed().items():
        line = next(x for x in lines if x.startswith(f"| {s} "))
        cells = [c.strip() for c in line.strip("|").split("|")]
        assert cells == [
            s,
            v["base"],
            v["base_c"],
            v["tuned"],
            f"{v['diff']} {v['ci']}",
            f"{v['vs']} {v['vs_ci']}",
            v["steps"],
            v["train_s"],
        ], (s, cells)


def test_the_doc_puts_each_figure_where_it_belongs():
    d = derived()
    text = flat(outcome_section())
    phrases = [
        f"The kernel log ends at {d['log_s']} s (about {d['gpu_h']} GPU hours; "
        f"about {d['used_h']} h of the {ALLOCATION} h used by all three sessions)",
        f"all three seeds trained their {d['steps']} steps",
        f"{PIN}",
        f"VALID, {d['post_hits']} of {d['post_of']} items hit",
        f"Mean gain {d['mean']}; largest minus smallest {d['spread']}",
        f"exited 0 in {d['eval_lo']} to {d['eval_hi']} s",
        f"Install {d['install']} s, the check's GO at {d['go']} min, "
        f"{d['total']} min in all ({EXPECTED_MIN} expected)",
        f"matched for the first {d['common']} steps and first differed at the third",
        f"a gain of at least {d['m2']}) is met on every seed, as a measurement; "
        "the prediction that said so is void.",
        f"({d['n']} held-out items each",
    ]
    missing = [p for p in phrases if p not in text]
    assert not missing, missing
    assert d["common"] == "2"  # "the third" is the step after
    v = per_seed()
    assert len({x["base"] for x in v.values()}) == 1
    b, bc = v["0"]["base"].split("/")[0], v["0"]["base_c"].split("/")[0]
    assert (
        f"same in every seed ({b} and {bc} of 300) and the same as in session 2" in text
    )
    s2 = json.loads((RES / "json_t4_scored.json").read_text())["summary"]
    assert round(s2["base"] * 300) == int(b)
    assert round(s2["constrained"]["accuracy"]["base+constrained"] * 300) == int(bc)
    # "greedy decoding (temperature 0)": what the held-out evaluation uses
    src = (ROOT / "src" / "rlsmith" / "evaluate.py").read_text()
    assert "temperature=0.0" in src and "greedy decoding (temperature 0)" in text


def test_the_readme_puts_each_figure_where_it_belongs():
    d = readme_derived()
    v = per_seed()
    row = re.sub(r" +", " ", readme_row())
    assert row == (
        f"| json, 3 seeds | {d['base_up']} | {d['tuned_lo']} to {d['tuned_hi']} | "
        f"{d['diff_lo']} to {d['diff_hi']}, each lower end {d['low_min']} or above "
        f"| IMPROVED, all three; prediction void | {d['steps']} steps each, {d['total_whole']} min "
        "in all |"
    )
    s2 = json.loads((RES / "json_t4_scored.json").read_text())["summary"]
    assert record()["seeds"]["0"]["summary"]["base"] == s2["base"]  # one base
    text = flat(readme_block())
    phrases = [
        f"{d['steps']} training steps each, on all {d['n']} held-out items: "
        f"gains {d['gains'][0]}, {d['gains'][1]} and {d['gains'][2]}, mean "
        f"{d['mean']}",
        f"a gain of at least {d['m2']}) is met on every seed as a measurement; "
        "the frozen prediction that said so is void. "
        "- **The frozen prediction is void.** Its scorer compared",
        f"{v['0']['base'].replace('/', ' of ')} plain and "
        f"{v['0']['base_c'].replace('/', ' of ')} under constrained decoding",
        f"tuned minus constrained base {d['vs_min']} or more",
        f"all {d['post_hits']} items hit; that rescore is not a prediction result",
        "matched the 1-seed run's seed 1 for two steps, then differed",
    ]
    missing = [p for p in phrases if p not in text]
    assert not missing, missing
    assert d["common"] == "2"  # "two steps"
    assert len({x["base"] for x in v.values()}) == 1
    assert len({x["base_c"] for x in v.values()}) == 1


def test_every_quoted_number_has_a_source():
    ok = allowed()
    for v in readme_derived().values():
        ok |= {v} if isinstance(v, str) else set(v)
    for name, text in (
        ("doc", outcome_section()),
        ("readme", readme_block()),
        ("row", readme_row()),
    ):
        stray = [n for n in numbers(text) if n not in ok]
        assert not stray, f"numbers with no source in {name}: {stray}"


def test_the_readme_lead_in_marks_the_three_seed_prediction_void():
    t = flat(README.read_text())
    lead = t[t.index("## Results") : t.index("| Example | Base (held-out)")]
    assert (
        "with a prediction frozen before the run (the 3-seed prediction is void: "
        "its scorer had a bug, below)" in lead
    )


def test_the_readme_status_line_quotes_the_record():
    d = readme_derived()
    t = flat(README.read_text())
    status = t[t.index("> Status:") : t.index("## ")].replace(" > ", " ")
    base = d["base_up"]
    s2 = json.loads((RES / "json_t4_scored.json").read_text())["summary"]
    assert record()["seeds"]["0"]["summary"]["base"] == s2["base"]  # one base
    assert (
        f"Held-out accuracy went from {base} to between {d['tuned_lo']} and "
        f"{d['tuned_hi']}." in status
    ), status
    assert (
        "one seed through the whole path (train, eval, serve), then three seeds "
        "through train and eval" in status
    )
    # the 1-seed run's tuned share falls inside the quoted range too
    assert float(d["tuned_lo"]) <= s2["tuned"] <= float(d["tuned_hi"])
