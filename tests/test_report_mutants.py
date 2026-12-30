"""report.py line by line: the whole report for hand-written run directories,
compared with text written out here. Written from the survivors of the
mutation sweep (docs/mutation.md)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rlsmith import evaluate, report

CFG = {
    "task": "demo",
    "model": "tiny",
    "rlsmith": "0.1.0",
    "nanoserve_sha": "0123456789abcdef0123",
    "model_revision": None,
    "devices": {"train": "cpu", "roll": "cpu", "kind": "cpu"},
    "train_items": 16,
    "heldout_items": 20,
}


def rec(name, step, solved, **kw):
    n = len(solved)
    d = {
        "step": step,
        "name": name,
        "keys": [f"k{i}" for i in range(n)],
        "solved": solved,
        "metric": [float(s) for s in solved],
        "reward": [0.25 * s for s in solved],
        "lengths": [40] * n,
        "truncated": [0] * n,
        "seconds": 1.0,
        "completions": [f"c{i}" for i in range(n)],
        "kept": n,
    }
    d.update(kw)
    return d


BASE = rec("base", 0, [1] * 4 + [0] * 16)
MID = rec("tuned", 10, [1] * 20)
TUNED = rec(
    "tuned",
    20,
    [1] * 16 + [0] * 4,
    reward=[0.5] * 20,
    lengths=[90] * 10 + [100] * 10,
    truncated=[1] * 5 + [0] * 15,
    completions=["same"] * 12 + [f"c{i}" for i in range(8)],
)
STEPS = [
    {
        "step": i + 1,
        "reward_mean": 0.01 * i,
        "accuracy": 0.02 * i,
        "completion_len_mean": 10.0 + 4 * i,
        "groups_learning": i % 4,
        "step_s": 1.0 + 0.6 * (i % 2),
        "wall_s": 30.0 * (i + 1),
    }
    for i in range(20)
]
CHECK = {"verdict": "GO", "pass@1": 0.13, "learnable_groups": 0.5, "reward_mean": 0.31}
SAMPLES = [
    {"base_metric": 0.0, "tuned_metric": 0.0, "base": "same b", "tuned": "same t"},
    {"base_metric": 0.0, "tuned_metric": 1.0, "base": "b" * 401, "tuned": "t" * 400},
    {"base_metric": 1.0, "tuned_metric": 0.5, "base": "second b", "tuned": "second t"},
    {"base_metric": 0.25, "tuned_metric": 1.0, "base": "third b", "tuned": "third t"},
    {"base_metric": 0.0, "tuned_metric": 1.0, "base": "fourth b", "tuned": "fourth t"},
]


def write_run(d, evals=(), steps=(), check=None, samples=(), summary=None, cfg=CFG):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(cfg))
    if evals is not None:
        (d / "evals.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evals))
    if steps:
        (d / "steps.jsonl").write_text("\n".join(json.dumps(s) for s in steps) + "\n\n")
    if check is not None:
        (d / "check.json").write_text(json.dumps(check))
    if samples:
        (d / "samples.jsonl").write_text("".join(json.dumps(s) + "\n" for s in samples))
    if summary is not None:
        (d / "summary.json").write_text(json.dumps(summary))
    return d


C = evaluate.CONSTRAINED
TITLE = "# rlsmith run: demo on tiny\n\n"
RUN = (
    "\n## Run\n\nrlsmith 0.1.0, nanoserve 0123456789ab, model revision None, "
    "devices cpu, 16 train / 20 held-out items.\n"
)
RULE = f"Rule: {evaluate.VERDICT_RULE}.\n\n"
TABLE = (
    "## Held-out evaluations\n\n"
    "| step | model | solved | 95% CI | reward | mean len | truncated |\n"
    "|---:|---|---:|---|---:|---:|---:|\n"
)
BASE_ROW = "| 0 | base | 0.200 | [0.050, 0.400] | 0.050 | 40 | 0% |\n"
TUNED_ROW = "| 20 | tuned | 0.800 | [0.600, 0.950] | 0.500 | 95 | 25% |\n"
VERDICT = (
    "## Verdict: IMPROVED\n\n"
    "Held-out metric 0.200 -> 0.800 on 20 items: +0.600, "
    "95% interval [+0.400, +0.800].\n\n" + RULE + "### Flags\n\n"
    "- **length drift**: mean held-out completion length 40 -> 95 tokens (2.38x)\n"
    "- **truncation**: 25% of tuned completions hit max_tokens\n"
    "- **collapse**: 12 of 20 sampled held-out completions are identical\n\n"
)
FLAGS = [
    {
        "flag": "length drift",
        "detail": "mean held-out completion length 40 -> 95 tokens (2.38x)",
    },
    {"flag": "truncation", "detail": "25% of tuned completions hit max_tokens"},
    {
        "flag": "collapse",
        "detail": "12 of 20 sampled held-out completions are identical",
    },
]
TRAINING = (
    "\n## Training\n\n"
    "| steps | reward | solved | mean len | groups learning | s/step |\n"
    "|---|---:|---:|---:|---:|---:|\n"
    "| 1-2 | 0.005 | 0.010 | 12 | 0.5 | 1.3 |\n"
    "| 3-4 | 0.025 | 0.050 | 20 | 2.5 | 1.3 |\n"
    "| 5-6 | 0.045 | 0.090 | 28 | 0.5 | 1.3 |\n"
    "| 7-8 | 0.065 | 0.130 | 36 | 2.5 | 1.3 |\n"
    "| 9-10 | 0.085 | 0.170 | 44 | 0.5 | 1.3 |\n"
    "| 11-12 | 0.105 | 0.210 | 52 | 2.5 | 1.3 |\n"
    "| 13-14 | 0.125 | 0.250 | 60 | 0.5 | 1.3 |\n"
    "| 15-16 | 0.145 | 0.290 | 68 | 2.5 | 1.3 |\n"
    "| 17-18 | 0.165 | 0.330 | 76 | 0.5 | 1.3 |\n"
    "| 19-20 | 0.185 | 0.370 | 84 | 2.5 | 1.3 |\n"
    "\n20 steps in 10.0 min.\n"
)
PREFLIGHT = (
    "\n## Preflight\n\n"
    "Verdict GO; pass@1 0.13, learnable_groups 0.50, reward_mean 0.31.\n"
)
SAMPLES_TEXT = (
    "\n## Samples where the score changed\n\n"
    "**base 0.00 -> tuned 1.00**\n\n"
    "```text\n" + "base:  " + "b" * 400 + "\n" + "tuned: " + "t" * 400 + "\n```\n\n"
    "**base 1.00 -> tuned 0.50**\n\n"
    "```text\nbase:  second b\ntuned: second t\n```\n\n"
    "**base 0.25 -> tuned 1.00**\n\n"
    "```text\nbase:  third b\ntuned: third t\n```\n\n"
)


def test_the_whole_report_of_a_full_run(tmp_path):
    run = write_run(tmp_path, [BASE, MID, TUNED], STEPS, CHECK, SAMPLES)
    text, v = report.build(run)
    mid_row = "| 10 | tuned | 1.000 | [1.000, 1.000] | 0.250 | 40 | 0% |\n"
    assert text == (
        TITLE
        + VERDICT
        + TABLE
        + BASE_ROW
        + mid_row
        + TUNED_ROW
        + TRAINING
        + PREFLIGHT
        + SAMPLES_TEXT
        + RUN
    )
    # the verdict is base against the last tuned row, with the flags added
    assert v == {**evaluate.verdict(_rec(BASE), _rec(TUNED)), "flags": FLAGS}
    assert (v["verdict"], v["base"], v["tuned"], v["n"]) == ("IMPROVED", 0.2, 0.8, 20)


def _rec(d):
    return evaluate.EvalRecord(**d)


def test_build_takes_a_path_as_text_and_write_saves_what_build_returns(tmp_path):
    run = write_run(tmp_path, [BASE, MID, TUNED], STEPS, CHECK, SAMPLES)
    text, v = report.build(str(run))
    path, wv = report.write(str(run))
    assert path == run / "report.md" and path.read_text() == text
    assert wv == v and wv["flags"] == FLAGS


def test_a_run_with_no_evaluations_says_so(tmp_path):
    for evals in ([], None):  # an empty evals.jsonl, and none at all
        run = write_run(tmp_path / str(evals), evals, STEPS, CHECK, SAMPLES)
        assert report.build(run) == (TITLE + "No base evaluation recorded.\n", {})
    # a tuned row alone is not a base
    run = write_run(tmp_path / "tuned", [TUNED])
    assert report.build(run) == (TITLE + "No base evaluation recorded.\n", {})


def test_a_run_with_no_tuned_evaluation_is_incomplete(tmp_path):
    run = write_run(tmp_path, [BASE])
    text, v = report.build(run)
    assert text == (
        TITLE
        + "**Run incomplete:** no tuned evaluation (killed or still running).\n\n"
        + TABLE
        + BASE_ROW
        + RUN
    )
    assert v == {}


def test_no_flags_prints_none_and_optional_sections_are_left_out(tmp_path):
    same = rec("tuned", 3, [1] * 4 + [0] * 16)
    unchanged = [SAMPLES[0], SAMPLES[0]]
    run = write_run(tmp_path, [BASE, same], samples=unchanged, summary={"verdict": "x"})
    text, v = report.build(run)
    assert text == (
        TITLE
        + "## Verdict: NO CLEAR CHANGE\n\n"
        + "Held-out metric 0.200 -> 0.200 on 20 items: +0.000, "
        + "95% interval [+0.000, +0.000].\n\n"
        + RULE
        + "### Flags\n\n- none\n\n"
        + TABLE
        + BASE_ROW
        + "| 3 | tuned | 0.200 | [0.050, 0.400] | 0.050 | 40 | 0% |\n"
        + RUN
    )
    assert v["flags"] == [] and v["verdict"] == "NO CLEAR CHANGE"


def test_the_constrained_rows_get_their_own_table(tmp_path):
    base_c = rec("base" + C, 0, [1] * 8 + [0] * 12)
    tuned_c = rec("tuned" + C, 20, [1] * 18 + [0] * 2)
    # a summary with an error is not read when the four rows are there
    run = write_run(
        tmp_path,
        [BASE, TUNED, base_c, tuned_c],
        summary={"constrained_error": ["not shown"]},
    )
    text, _ = report.build(run)
    assert text == (
        TITLE
        + VERDICT
        + TABLE
        + BASE_ROW
        + TUNED_ROW
        + "| 0 | base+constrained | 0.400 | [0.200, 0.600] | 0.100 | 40 | 0% |\n"
        + "| 20 | tuned+constrained | 0.900 | [0.750, 1.000] | 0.225 | 40 | 0% |\n"
        + "\n## Constrained decoding\n\n"
        + "Schema-constrained decoding forces valid JSON with no training. "
        + "These paired differences separate what it gives for free from "
        + "what training adds.\n\n"
        + "| comparison | diff | 95% CI |\n"
        + "|---|---:|---|\n"
        + "| constrained base - base | +0.200 | [+0.050, +0.400] |\n"
        + "| tuned - constrained base | +0.400 | [+0.200, +0.600] |\n"
        + "| tuned constrained - constrained base | +0.500 | [+0.300, +0.700] |\n"
        + RUN
    )


def test_a_recorded_constraint_error_is_reported_in_place_of_the_table(tmp_path):
    same = rec("tuned", 3, [1] * 4 + [0] * 16)
    errors = ["base+constrained: 2 rows left the schema", "second"]
    run = write_run(tmp_path / "a", [BASE, same], summary={"constrained_error": errors})
    text, _ = report.build(run)
    section = (
        "\n## Constrained decoding\n\n"
        "Not reported: a constrained row left its schema, which is a bug "
        "in the decoder's mask and not a result. The verdict above does "
        "not use these rows.\n\n"
        "- base+constrained: 2 rows left the schema\n"
        "- second\n"
    )
    assert text.endswith(section + RUN)
    assert text.count("## Constrained decoding") == 1
    for quiet in ({"constrained_error": None}, {"constrained_error": []}):
        run = write_run(
            tmp_path / str(len(quiet)) / str(quiet), [BASE, same], summary=quiet
        )
        assert "Constrained decoding" not in report.build(run)[0]


def training_rows(text: str) -> list[str]:
    part = text.split("## Training\n\n", 1)[1].split("\n\n", 1)[0]
    return [x.split(" | ")[0][2:] for x in part.splitlines()[2:]]


def test_training_rows_are_tenths_of_the_run(tmp_path):
    def steps(n):
        return [{**STEPS[0], "step": i + 1, "wall_s": 6.0 * (i + 1)} for i in range(n)]

    def rows(n):
        run = write_run(tmp_path / str(n), [BASE], steps(n))
        return report.build(run)[0]

    assert training_rows(rows(5)) == ["1-1", "2-2", "3-3", "4-4", "5-5"]
    assert training_rows(rows(18)) == [f"{i}-{i}" for i in range(1, 19)]
    assert training_rows(rows(20)) == [f"{i}-{i + 1}" for i in range(1, 20, 2)]
    # 25 steps: twelve pairs and a last row of one
    assert training_rows(rows(25)) == [
        *[f"{i}-{i + 1}" for i in range(1, 24, 2)],
        "25-25",
    ]
    assert "\n5 steps in 0.5 min.\n" in rows(5)
    assert "\n25 steps in 2.5 min.\n" in rows(25)
    assert "## Training" not in report.build(write_run(tmp_path / "none", [BASE]))[0]


def test_at_most_three_changed_samples_cut_at_400_characters(tmp_path):
    run = write_run(tmp_path, [BASE], samples=SAMPLES)
    text, _ = report.build(run)
    assert text.count("**base ") == 3 and "fourth" not in text and "same b" not in text
    assert "b" * 400 + "\n" in text and "b" * 401 not in text
    assert "t" * 400 + "\n" in text
    assert text.endswith(SAMPLES_TEXT + RUN)


def test_the_jsonl_reader_skips_blank_lines_and_missing_files(tmp_path):
    assert report._jsonl(tmp_path / "missing.jsonl") == []
    p = tmp_path / "x.jsonl"
    p.write_text('{"a": 1}\n\n  \n{"a": 2}\n')
    assert report._jsonl(p) == [{"a": 1}, {"a": 2}]


def test_a_record_is_rebuilt_without_its_summary():
    line = evaluate.EvalRecord(**BASE).to_json()
    assert "summary" in line
    assert report._rec(line) == evaluate.EvalRecord(**BASE)
    with pytest.raises(TypeError):
        evaluate.EvalRecord(**line)
