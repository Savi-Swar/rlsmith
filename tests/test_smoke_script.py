"""scripts/smoke.py's checks on hand-made run directories.

No model and no training loop here (tests/test_train_e2e.py has those): the
scratch directory below is written by hand, with figures that are not all
zero, and each test breaks one thing in it and reads the failure the script
prints. The expected lines are spelled out, not built with the script's own
formatters.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import struct
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "smoke.py"
_spec = importlib.util.spec_from_file_location("rlsmith_smoke_script", SCRIPT)
smoke = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(smoke)

N = 60
KEYS = [f"k{i:02d}" for i in range(N)]
VERDICT_LINE = (
    "VERDICT: IMPROVED  held-out 0.250 -> 0.500 (+0.250, 95% [+0.100, +0.400], n=60)"
)
FLAG = {"flag": "truncation", "detail": "70% of tuned completions hit max_tokens"}
REPORT = """# rlsmith run: json-extract on tiny

## Verdict: IMPROVED

Held-out metric 0.250 -> 0.500 on 60 items: +0.250, 95% interval [+0.100, +0.400].

Rule: the rule.

### Flags

- **truncation**: 70% of tuned completions hit max_tokens

## Held-out evaluations

| step | model | solved | 95% CI | reward | mean len | truncated |
|---:|---|---:|---|---:|---:|---:|
| 0 | base | 0.250 | [0.150, 0.367] | 0.125 | 10 | 10% |
| 0 | base+constrained | 0.250 | [0.150, 0.367] | 0.125 | 20 | 100% |
| 2 | tuned | 0.500 | [0.383, 0.633] | 0.250 | 12 | 5% |
| 2 | tuned+constrained | 0.750 | [0.633, 0.850] | 0.375 | 20 | 100% |

## Constrained decoding

| comparison | diff | 95% CI |
|---|---:|---|
| constrained base - base | +0.000 | [-0.100, +0.100] |
| tuned - constrained base | +0.250 | [+0.100, +0.400] |
| tuned constrained - constrained base | +0.500 | [+0.350, +0.650] |

## Training

2 steps in 1.1 min.

## Preflight

Verdict TOO HARD; pass@1 0.00, learnable_groups 0.25, reward_mean 0.13.
"""
EVAL_OUT = f"""base: 0.250 on 60 held-out items
base+constrained: 0.250 on 60 held-out items
tuned: 0.500 on 60 held-out items
tuned+constrained: 0.750 on 60 held-out items
{VERDICT_LINE}
matches the training run's evaluation, item by item (base, base+constrained, tuned, tuned+constrained)
"""
EXAMPLES_OUT = """json   rlsmith.examples.json_extract  (rlsmith init <dir> --example json)
math   rlsmith.examples.math_gsm8k  (rlsmith init <dir> --example math)
code   rlsmith.examples.code_mbpp  (rlsmith init <dir> --example code)
measured results: see the README's results table
"""
MODULES = {"json": "json_extract", "math": "math_gsm8k", "code": "code_mbpp"}


def _row(name, step, solved, ci, length, truncated):
    return {
        "step": step,
        "name": name,
        "keys": KEYS,
        "solved": [int(i < solved) for i in range(N)],
        "metric": [float(i < solved) for i in range(N)],
        "reward": [0.5 * (i < solved) for i in range(N)],
        "lengths": [length] * N,
        "truncated": [int(i < truncated) for i in range(N)],
        "seconds": 1.5,
        "completions": [f"{name} {i}" if i < 50 else "" for i in range(N)],
        "kept": 50,
        "summary": {"ci95": ci},
    }


def _rows():
    return [
        _row("base", 0, 15, [0.15, 0.367], 10, 6),
        _row("base+constrained", 0, 15, [0.15, 0.367], 20, 60),
        _row("tuned", 2, 30, [0.383, 0.633], 12, 3),
        _row("tuned+constrained", 2, 45, [0.633, 0.85], 20, 60),
    ]


def _summary():
    def cmp(a, b, diff, ci):
        return {"a": a, "b": b, "diff": diff, "ci95": ci, "n": N}

    return {
        "verdict": "IMPROVED",
        "base": 0.25,
        "tuned": 0.5,
        "diff": 0.25,
        "ci95": [0.1, 0.4],
        "n": N,
        "rule": "the rule",
        "flags": [FLAG],
        "steps": 2,
        "train_wall_s": 66.0,
        "constrained": {
            "accuracy": {
                "base": 0.25,
                "tuned": 0.5,
                "base+constrained": 0.25,
                "tuned+constrained": 0.75,
            },
            "constrained_alone": cmp("base", "base+constrained", 0.0, [-0.1, 0.1]),
            "tuned_vs_constrained_base": cmp(
                "base+constrained", "tuned", 0.25, [0.1, 0.4]
            ),
            "tuned_constrained_vs_constrained_base": cmp(
                "base+constrained", "tuned+constrained", 0.5, [0.35, 0.65]
            ),
        },
        "constrained_error": None,
    }


def _config():
    return {
        "rlsmith": "9.9.9",
        "task": "json-extract",
        "model": "tiny",
        "devices": {"train": "cpu", "roll": "cpu", "kind": "cpu"},
        "args": {
            "model": "tiny",
            "out": "runs/json",
            "steps": 2,
            "prompts": 4,
            "group": 4,
            "seed": 3,
            "eval_limit": 60,
            "devices": "cpu",
            "task_file": "tasks/json/task.py",
        },
        "cfg": {"prompts": 4, "group": 4, "steps": 2, "seed": 3},
        "heldout_items": N,
    }


def _jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _edit(path: Path, change) -> None:
    """Rewrite a JSON file after `change(value)` edits it in place."""
    value = json.loads(path.read_text())
    change(value)
    path.write_text(json.dumps(value))


def _edit_row(path: Path, name: str, change) -> None:
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    change(next(r for r in rows if r["name"] == name))
    _jsonl(path, rows)


def _log(scratch: Path, stage: str, stdout="", stderr="", rc=0) -> None:
    rec = {"argv": ["rlsmith", stage], "limit": 120.0, "rc": rc, "timed_out": False}
    rec |= {"stdout": stdout, "stderr": stderr, "seconds": 1.0}
    (scratch / "logs" / f"{stage}.json").write_text(json.dumps(rec))


@pytest.fixture
def scratch(tmp_path):
    """What a passing smoke leaves behind, written by hand."""
    run = tmp_path / "runs" / "json"
    (run / "model").mkdir(parents=True)
    (tmp_path / "logs").mkdir()
    for name, module in MODULES.items():
        d = tmp_path / "tasks" / name
        d.mkdir(parents=True)
        (d / "task.py").write_text(
            f"import rlsmith as rs\nfrom rlsmith.examples import {module} as ex\n\n"
            "task = rs.Task(name='t', data=ex.rows)\n"
        )
        rel = f"tasks/{name}/task.py"
        _log(tmp_path, f"init-{name}", f"wrote {rel}\nnext: rlsmith check {rel}\n")
    (run / "task.py").write_text((tmp_path / "tasks/json/task.py").read_text())
    (run / "config.json").write_text(json.dumps(_config()))
    (run / "split.json").write_text(json.dumps({"heldout": KEYS}))
    (run / "summary.json").write_text(json.dumps(_summary()))
    _jsonl(run / "evals.jsonl", _rows())
    _jsonl(run / "reeval.jsonl", [dict(r, step=0, seconds=9.0) for r in _rows()])
    _jsonl(
        run / "steps.jsonl",
        [
            {"step": 0, "wall_s": 30.0, "step_s": 30.0, "rollout_s": 20.0},
            {"step": 1, "wall_s": 66.0, "step_s": 36.0, "rollout_s": 25.0},
        ],
    )
    base, tuned = _rows()[0], _rows()[2]
    _jsonl(
        run / "samples.jsonl",
        [
            {
                "key": KEYS[i],
                "prompt": "p",
                "base": base["completions"][i],
                "tuned": tuned["completions"][i],
                "base_metric": base["metric"][i],
                "tuned_metric": tuned["metric"][i],
            }
            for i in range(50)
        ],
    )
    check = {"verdict": "TOO HARD", "model": "tiny", "prompts": 4, "group": 4}
    check |= {"pass@1": 0.0, "learnable_groups": 0.25, "reward_mean": 0.13}
    (run / "check.json").write_text(json.dumps(check))
    (run / "report.md").write_text(REPORT)
    (run / "model" / "config.json").write_text("{}")
    (run / "model" / "rlsmith_tiny_tokenizer.json").write_text("{}")
    header = json.dumps(
        {
            "__metadata__": {"format": "pt"},
            "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
            "b": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]},
        }
    ).encode()
    (run / "model" / "model.safetensors").write_bytes(
        struct.pack("<Q", len(header)) + header + bytes(8)
    )
    _log(tmp_path, "version", "rlsmith 9.9.9\n")
    _log(tmp_path, "examples", EXAMPLES_OUT)
    _log(
        tmp_path,
        "check",
        "model tiny   prompts 4 x 4   devices cpu\npass@1 0.00\nVERDICT: TOO HARD\n",
    )
    _log(
        tmp_path,
        "train",
        f"loading tiny\n\n{VERDICT_LINE}\nflag: {FLAG['flag']}: {FLAG['detail']}\n"
        "report: runs/json/report.md\n",
    )
    _log(tmp_path, "eval", EVAL_OUT)
    _log(tmp_path, "report", REPORT + "\n")
    _log(
        tmp_path,
        "train-again",
        stderr="Traceback (most recent call last):\n  File ...\n"
        "FileExistsError: runs/json already holds a run; pass a new --out\n",
        rc=1,
    )
    files = {"summary.json": "aa", "model/model.safetensors": "bb"}
    for name in ("run-before", "run-after"):
        (tmp_path / "logs" / f"{name}.json").write_text(json.dumps(files))
    return tmp_path


def recheck(scratch: Path, capsys) -> tuple[int, list[str]]:
    capsys.readouterr()
    rc = smoke.main(["rlsmith", str(scratch), "--recheck"])
    out = capsys.readouterr().out
    return rc, [x.strip() for x in out.splitlines() if x.strip().startswith("FAIL")]


def test_a_good_run_passes_every_check(scratch, capsys):
    rc, failures = recheck(scratch, capsys)
    assert failures == []
    assert rc == 0


def _edit_jsonl(path: Path, index: int, **kw) -> None:
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    rows[index].update(kw)
    _jsonl(path, rows)


def _delete(rel):
    return lambda s: (s / rel).unlink()


def _write(rel, text):
    return lambda s: (s / rel).write_text(text)


def _summary_set(**kw):
    return lambda s: _edit(s / "runs/json/summary.json", lambda v: v.update(kw))


def _log_set(stage, **kw):
    return lambda s: _edit(s / f"logs/{stage}.json", lambda v: v.update(kw))


def _row_set(file, name, field, index, value):
    def change(row):
        row[field][index] = value

    return lambda s: _edit_row(s / "runs/json" / file, name, change)


def _args_set(**kw):
    return lambda s: _edit(s / "runs/json/config.json", lambda v: v["args"].update(kw))


def _report_set(old, new):
    def change(s):
        text = REPORT.replace(old, new)
        assert text != REPORT
        (s / "runs/json/report.md").write_text(text)
        _edit(s / "logs/report.json", lambda v: v.update(stdout=text + "\n"))

    return change


def _truncate(rel, drop):
    return lambda s: (s / rel).write_bytes((s / rel).read_bytes()[:-drop])


BROKEN = {
    # a run file that is missing, empty or cut short
    "summary.json missing": (
        _delete("runs/json/summary.json"),
        "FAIL [train] summary.json exists and parses: expected a JSON file, "
        "found FileNotFoundError",
    ),
    "summary.json empty": (
        _write("runs/json/summary.json", ""),
        "FAIL [train] summary.json exists and parses: expected a JSON file, "
        "found JSONDecodeError",
    ),
    "evals.jsonl empty": (
        _write("runs/json/evals.jsonl", ""),
        "FAIL [train] evals.jsonl exists and parses: expected at least one line, "
        "all objects, found 0 lines",
    ),
    "report.md missing": (
        _delete("runs/json/report.md"),
        "FAIL [train] report.md exists: expected a file with content, found none",
    ),
    "model cut short": (
        _truncate("runs/json/model/model.safetensors", 3),
        "FAIL [train] model/model.safetensors exists and parses: expected",
    ),
    "tokenizer mark missing": (
        _delete("runs/json/model/rlsmith_tiny_tokenizer.json"),
        "FAIL [train] the saved model is the tiny model's",
    ),
    # the verdict and its interval
    "verdict outside the allowed set": (
        _summary_set(verdict="BETTER"),
        "FAIL [train] summary.json verdict is one of the three: expected one of "
        "('IMPROVED', 'NO CLEAR CHANGE', 'WORSE'), found 'BETTER'",
    ),
    "interval above the gain": (
        _summary_set(ci95=[0.3, 0.4]),
        "FAIL [train] summary.json interval brackets the point gain: expected "
        "lower end <= 0.25 <= upper end, found [0.3, 0.4]",
    ),
    "interval below the gain": (
        _summary_set(ci95=[0.1, 0.2]),
        "FAIL [train] summary.json interval brackets the point gain: expected "
        "lower end <= 0.25 <= upper end, found [0.1, 0.2]",
    ),
    "interval is not two numbers": (
        _summary_set(ci95=[0.1, None]),
        "FAIL [train] summary.json figures are numbers",
    ),
    "verdict against its own interval": (
        _summary_set(verdict="NO CLEAR CHANGE"),
        "FAIL [train] summary.json verdict follows its rule from the interval: "
        "expected 'IMPROVED', found 'NO CLEAR CHANGE'",
    ),
    "gain is not tuned minus base": (
        _summary_set(diff=0.3),
        "FAIL [train] summary.json gain is tuned minus base: expected "
        "0.5 - 0.25 = 0.25, found 0.3",
    ),
    "tuned is not the share solved": (
        _row_set("evals.jsonl", "tuned", "solved", 59, 1),
        "FAIL [train] summary.json base and tuned are evals.jsonl's shares solved",
    ),
    "constrained block is not the rows'": (
        _row_set("evals.jsonl", "tuned+constrained", "solved", 59, 1),
        "FAIL [train] summary.json constrained block is evals.jsonl's shares solved",
    ),
    "a broken constraint": (
        _summary_set(constrained_error=["tuned+constrained: 1 rows left"]),
        "FAIL [train] summary.json reports no broken constraint: expected None",
    ),
    # the settings passed
    "one step too many": (
        _summary_set(steps=3),
        "FAIL [train] summary.json steps is the --steps passed: expected 2, found 3",
    ),
    "a step record missing": (
        _write(
            "runs/json/steps.jsonl",
            '{"step": 0, "wall_s": 66.0, "step_s": 66.0, "rollout_s": 40.0}\n',
        ),
        "FAIL [train] steps.jsonl has one record per step: expected [0, 1], found [0]",
    ),
    "a step time below zero": (
        lambda s: _edit_jsonl(s / "runs/json/steps.jsonl", 1, step_s=-1.0),
        "FAIL [train] steps.jsonl step times are finite and positive",
    ),
    "a step time missing": (
        lambda s: _edit_jsonl(s / "runs/json/steps.jsonl", 0, rollout_s=None),
        "FAIL [train] steps.jsonl step times are finite and positive",
    ),
    "the tuned row scored at step 0": (
        lambda s: _edit_row(
            s / "runs/json/evals.jsonl", "tuned", lambda r: r.update(step=0)
        ),
        "FAIL [train] evals.jsonl rows were scored before training and after the last step",
    ),
    "a sample's prompt blank": (
        lambda s: _edit_jsonl(s / "runs/json/samples.jsonl", 7, prompt=" "),
        "FAIL [train] samples.jsonl holds each item's prompt",
    ),
    "seed recorded as text": (
        _args_set(seed="3"),
        "FAIL [train] config.json holds the settings passed: expected",
    ),
    "another seed": (
        _args_set(seed=0),
        "FAIL [train] config.json holds the settings passed: expected",
    ),
    "the loop got another group size": (
        lambda s: _edit(
            s / "runs/json/config.json", lambda v: v["cfg"].update(group=8)
        ),
        "FAIL [train] config.json gave the loop those settings: expected",
    ),
    "not a CPU run": (
        lambda s: _edit(
            s / "runs/json/config.json", lambda v: v["devices"].update(kind="one-gpu")
        ),
        "FAIL [train] config.json records a CPU run: expected 'cpu', found 'one-gpu'",
    ),
    "another version": (
        lambda s: _edit(
            s / "runs/json/config.json", lambda v: v.update(rlsmith="0.0.1")
        ),
        "FAIL [train] config.json holds the version: expected '9.9.9', found '0.0.1'",
    ),
    "another task file": (
        _write("runs/json/task.py", "task = 2\n"),
        "FAIL [train] the run's task.py is the task file passed",
    ),
    "eval limit ignored": (
        lambda s: _edit(
            s / "runs/json/config.json", lambda v: v.update(heldout_items=300)
        ),
        "FAIL [train] the held-out split is the --eval-limit passed: expected",
    ),
    "a row missing": (
        lambda s: _jsonl(s / "runs/json/evals.jsonl", _rows()[:3]),
        "FAIL [train] evals.jsonl rows: expected ['base', 'base+constrained', "
        "'tuned', 'tuned+constrained'], found ['base', 'base+constrained', 'tuned']",
    ),
    "a row on other items": (
        _row_set("evals.jsonl", "tuned", "keys", 0, "other"),
        "FAIL [train] evals.jsonl tuned is on the split's items",
    ),
    "a row short of an item": (
        lambda s: _edit_row(
            s / "runs/json/evals.jsonl", "base", lambda r: r["lengths"].pop()
        ),
        "FAIL [train] evals.jsonl base has every item",
    ),
    "a completion past the first 50": (
        _row_set("evals.jsonl", "base", "completions", 55, "kept"),
        "FAIL [train] evals.jsonl rows keep the first 50 completions",
    ),
    "samples are not the rows'": (
        _row_set("evals.jsonl", "tuned", "completions", 4, "other"),
        "FAIL [train] samples.jsonl is the first 50 items, base against tuned",
    ),
    # what each command printed
    "train printed another verdict": (
        _log_set("train", stdout=VERDICT_LINE.replace("IMPROVED", "WORSE") + "\n"),
        f"FAIL [train] prints summary.json's verdict line: expected the line "
        f"{VERDICT_LINE!r}, found no such line; the nearest is",
    ),
    "train printed no flag": (
        _log_set("train", stdout=VERDICT_LINE + "\nreport: runs/json/report.md\n"),
        "FAIL [train] prints summary.json's flags: expected",
    ),
    "train did not name the report": (
        _log_set(
            "train", stdout=f"{VERDICT_LINE}\nflag: truncation: {FLAG['detail']}\n"
        ),
        "FAIL [train] says where the report is",
    ),
    "train exited 1": (
        _log_set("train", rc=1),
        "FAIL [train] exit code: expected 0, found 1",
    ),
    "train hit its time limit": (
        _log_set("train", rc=None, timed_out=True),
        "FAIL [train] finished inside its time limit: expected an exit within "
        "120 s, found still running at the limit (killed)",
    ),
    "no version": (
        _log_set("version", stdout="rlsmith\n"),
        "FAIL [version] prints its version: expected 'rlsmith <version>'",
    ),
    "an example not listed": (
        _log_set("examples", stdout=EXAMPLES_OUT.replace("code ", "kode ")),
        "FAIL [examples] lists the examples init accepts: expected "
        "['code', 'json', 'math'], found ['json', 'math']",
    ),
    "init printed another path": (
        _log_set("init-math", stdout="wrote task.py\n"),
        "FAIL [init math] says what it wrote and what to run next",
    ),
    "init wrote no file": (
        _delete("tasks/code/task.py"),
        "FAIL [init code] tasks/code/task.py exists and parses: expected a Python "
        "file, found FileNotFoundError",
    ),
    "init wrote another example": (
        lambda s: (s / "tasks/math/task.py").write_text(
            (s / "tasks/json/task.py").read_text()
        ),
        "FAIL [init math] tasks/math/task.py is the math example's task: expected "
        "['math_gsm8k'], found ['json_extract']",
    ),
    "init wrote no task": (
        _write("tasks/code/task.py", "from rlsmith.examples import code_mbpp\n"),
        "FAIL [init code] tasks/code/task.py defines `task`",
    ),
    "check printed other settings": (
        _log_set(
            "check", stdout="model tiny   prompts 3 x 4   devices cpu\nVERDICT: GO\n"
        ),
        "FAIL [check] prints the settings passed: expected "
        "'model tiny   prompts 4 x 4   devices cpu'",
    ),
    "check printed no verdict": (
        _log_set(
            "check", stdout="model tiny   prompts 4 x 4   devices cpu\nVERDICT: FINE\n"
        ),
        "FAIL [check] ends with a preflight verdict",
    ),
    "check.json has another verdict": (
        lambda s: _edit(s / "runs/json/check.json", lambda v: v.update(verdict="GO")),
        "FAIL [check] check.json holds the printed verdict: expected 'TOO HARD', "
        "found 'GO'",
    ),
    "check.json has other settings": (
        lambda s: _edit(s / "runs/json/check.json", lambda v: v.update(prompts=64)),
        "FAIL [check] check.json holds the settings passed: expected",
    ),
    # eval against the run
    "eval solved another item": (
        _row_set("reeval.jsonl", "tuned", "solved", 40, 1),
        "FAIL [eval] eval reproduces tuned item by item (solved): expected the "
        "run's 60 values, found 1 differ, the first at item 40: the run recorded 0, "
        "eval gave 1",
    ),
    "eval paid another reward": (
        _row_set("reeval.jsonl", "base+constrained", "reward", 7, 0.25),
        "FAIL [eval] eval reproduces base+constrained item by item (reward): "
        "expected the run's 60 values, found 1 differ, the first at item 7",
    ),
    "eval decoded another completion": (
        _row_set("reeval.jsonl", "base", "completions", 2, "other"),
        "FAIL [eval] eval reproduces base item by item (completions)",
    ),
    "eval left a row out": (
        lambda s: _jsonl(s / "runs/json/reeval.jsonl", _rows()[::2]),
        "FAIL [eval] reeval.jsonl rows: expected",
    ),
    "eval wrote no file": (
        _delete("runs/json/reeval.jsonl"),
        "FAIL [eval] reeval.jsonl exists and parses",
    ),
    "eval printed another share": (
        _log_set("eval", stdout=EVAL_OUT.replace("tuned: 0.500", "tuned: 0.250")),
        "FAIL [eval] prints tuned's share solved: expected the line "
        "'tuned: 0.500 on 60 held-out items'",
    ),
    "eval printed another verdict": (
        _log_set("eval", stdout=EVAL_OUT.replace("n=60", "n=61")),
        "FAIL [eval] prints summary.json's verdict line",
    ),
    "eval reported a difference": (
        _log_set("eval", stdout=EVAL_OUT.replace("matches", "differs from")),
        "FAIL [eval] says it matches the training run",
    ),
    "eval --strict exited 1": (
        _log_set("eval", rc=1),
        "FAIL [eval] exit code: expected 0, found 1",
    ),
    # report against the run
    "report printed another verdict": (
        _report_set("## Verdict: IMPROVED", "## Verdict: WORSE"),
        "FAIL [report] prints summary.json's verdict: expected the line "
        "'## Verdict: IMPROVED', found no such line; the nearest is "
        "'## Verdict: WORSE'",
    ),
    "report printed another gain": (
        _report_set("items: +0.250", "items: +0.350"),
        "FAIL [report] prints summary.json's figures",
    ),
    "report printed no flag": (
        _report_set(
            "- **truncation**: 70% of tuned completions hit max_tokens", "- none"
        ),
        "FAIL [report] prints summary.json's flags: expected",
    ),
    "report printed another reward": (
        _report_set("| 0.375 | 20 |", "| 0.125 | 20 |"),
        "FAIL [report] prints the tuned+constrained row's figures",
    ),
    "report printed another comparison": (
        _report_set("| +0.500 | [+0.350, +0.650] |", "| +0.250 | [+0.350, +0.650] |"),
        "FAIL [report] prints summary.json's 'tuned constrained - constrained "
        "base' comparison",
    ),
    "report printed another step count": (
        _report_set("2 steps in", "3 steps in"),
        "FAIL [report] prints the step count: expected the line '2 steps in 1.1 min.'",
    ),
    "report printed another preflight": (
        _report_set("Verdict TOO HARD;", "Verdict GO;"),
        "FAIL [report] prints check.json's preflight verdict",
    ),
    "report printed something else than it wrote": (
        _log_set("report", stdout=REPORT),
        "FAIL [report] prints the report.md it wrote",
    ),
    # the second train into the same run
    "second train exited 0": (
        _log_set("train-again", rc=0),
        "FAIL [train again] exit code: expected 1, found 0",
    ),
    "second train gave another reason": (
        _log_set("train-again", stderr="ValueError: no\n"),
        "FAIL [train again] refuses a directory that holds a run: expected stderr "
        "ending in 'runs/json already holds a run; pass a new --out', found "
        "'ValueError: no'",
    ),
    "second train changed a file": (
        lambda s: _edit(
            s / "logs/run-after.json", lambda v: v.update({"summary.json": "cc"})
        ),
        "FAIL [train again] leaves the run byte for byte as it was: expected the "
        "same 2 files, found changed, added or removed: ['summary.json']",
    ),
    "second train added a file": (
        lambda s: _edit(s / "logs/run-after.json", lambda v: v.update(extra="dd")),
        "FAIL [train again] leaves the run byte for byte as it was",
    ),
}


@pytest.mark.parametrize("case", BROKEN)
def test_each_broken_run_fails_the_check_that_names_it(scratch, capsys, case):
    change, want = BROKEN[case]
    change(scratch)
    rc, failures = recheck(scratch, capsys)
    assert rc == 1
    assert any(f.startswith(want) for f in failures), failures


def test_summary_checks_alone():
    c = smoke.Checks("t")
    assert smoke.check_summary(c, _summary()) is True
    assert c.failures == [] and c.passed == 5

    for change, name in (
        ({"verdict": "GOOD"}, "verdict is one of the three"),
        ({"ci95": [0.26, 0.4]}, "interval brackets the point gain"),
        ({"ci95": [0.4, 0.1]}, "interval brackets the point gain"),
        ({"ci95": [-0.1, 0.4]}, "verdict follows its rule"),
    ):
        c = smoke.Checks("t")
        smoke.check_summary(c, _summary() | change)
        assert any(name in f for f in c.failures), (change, c.failures)

    # an empty verdict file stops there: no interval to judge
    c = smoke.Checks("t")
    assert smoke.check_summary(c, {}) is False
    assert len(c.failures) == 2


def test_the_rule_is_the_reports_rule():
    assert smoke.verdict_by_rule(0.01, 0.2) == "IMPROVED"
    assert smoke.verdict_by_rule(-0.2, -0.01) == "WORSE"
    for lo, hi in ((0.0, 0.2), (-0.2, 0.0), (0.0, 0.0), (-0.1, 0.1)):
        assert smoke.verdict_by_rule(lo, hi) == "NO CLEAR CHANGE"


def test_read_run_names_each_missing_file(scratch):
    run = scratch / "runs" / "json"
    c = smoke.Checks("t")
    assert smoke.read_run(c, run) is not None and c.failures == []
    for rel in ("config.json", "split.json", "steps.jsonl", "samples.jsonl"):
        saved = (run / rel).read_bytes()
        (run / rel).unlink()
        c = smoke.Checks("t")
        assert smoke.read_run(c, run) is None
        assert [f.split(": expected")[0] for f in c.failures] == [
            f"FAIL [t] {rel} exists and parses"
        ]
        (run / rel).write_bytes(saved)


def test_equal_is_typed():
    assert smoke.same(2, 2) and smoke.same({"a": [1, 2.5]}, {"a": [1, 2.5]})
    for a, b in ((2, 2.0), (2, "2"), (True, 1), (None, 0), ([1], [1, 1])):
        assert not smoke.same(a, b), (a, b)


def test_location_refuses_the_source_tree(tmp_path):
    def judge(found: str) -> list[str]:
        c = smoke.Checks("location")
        log = {"rc": 0, "timed_out": False, "limit": 1.0, "stdout": found + "\n"}
        smoke.check_location(c, log, str(tmp_path / "repo"))
        return c.failures

    assert judge(str(tmp_path / "venv/lib/site-packages/rlsmith/__init__.py")) == []
    assert judge(str(tmp_path / "repository/rlsmith/__init__.py")) == []
    (bad,) = judge(str(tmp_path / "repo/src/rlsmith/__init__.py"))
    assert "the package is not the source tree's: expected a path outside" in bad
    assert len(judge("")) == 1  # nothing printed is not a pass


def test_a_command_past_its_time_limit_is_killed(tmp_path):
    """A real child that would sleep for a minute: it is stopped at the
    limit, it is gone afterwards, and the check says so."""
    pid_file = tmp_path / "pid"
    code = "import os, sys, time\n"
    code += "open(sys.argv[1], 'w').write(str(os.getpid()))\ntime.sleep(60)\n"
    log = smoke.run_command([sys.executable, "-c", code, str(pid_file)], tmp_path, 3.0)
    assert log["timed_out"] is True and log["rc"] is None
    assert 3.0 <= log["seconds"] < 30.0
    pid = int(pid_file.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    c = smoke.Checks("train")
    assert smoke.finished(c, log) is False
    assert c.failures == [
        "FAIL [train] finished inside its time limit: expected an exit within 3 s, "
        "found still running at the limit (killed)"
    ]


def test_a_command_that_ends_is_recorded(tmp_path):
    code = "import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)"
    log = smoke.run_command([sys.executable, "-c", code], tmp_path, 60.0)
    assert (log["rc"], log["timed_out"]) == (3, False)
    assert (log["stdout"], log["stderr"]) == ("out\n", "err\n")
    c = smoke.Checks("x")
    assert smoke.finished(c, log, rc=3) is True
    assert smoke.finished(c, log) is False
    assert c.failures == ["FAIL [x] exit code: expected 0, found 3"]


def test_a_live_run_stops_at_the_first_failed_command(tmp_path, capsys):
    """Driven end to end with a stand-in executable that only knows
    --version: the smoke runs it, fails at `examples`, and runs nothing
    after that."""
    exe = tmp_path / "rlsmith"
    exe.write_text(
        f"#!{sys.executable}\nimport sys\n"
        "open('calls', 'a').write(' '.join(sys.argv[1:]) + '\\n')\n"
        "if sys.argv[1:] == ['--version']:\n    print('rlsmith 0.0')\n"
        "else:\n    print('nothing'); sys.exit(4)\n"
    )
    exe.chmod(0o755)
    scratch = tmp_path / "scratch"
    with pytest.raises(SystemExit) as stop:
        smoke.main([str(exe), str(scratch)])
    assert stop.value.code == 1
    out = capsys.readouterr().out
    assert "ok   [version]" in out
    assert "FAIL [examples] exit code: expected 0, found 4" in out
    assert "SMOKE FAILED: 2 checks failed" in out
    assert (scratch / "calls").read_text().splitlines() == ["--version", "examples"]


def test_refuses_a_scratch_directory_with_files_in_it(tmp_path, capsys):
    (tmp_path / "mine.txt").write_text("keep")
    assert smoke.main([sys.executable, str(tmp_path)]) == 2
    assert "is not empty" in capsys.readouterr().out
    assert [p.name for p in tmp_path.iterdir()] == ["mine.txt"]
    assert smoke.main([sys.executable, str(tmp_path / "new"), "--recheck"]) == 2


def test_the_script_imports_only_the_standard_library():
    """CI's wheel job runs it with the fresh venv's Python from outside the
    repository; it must need nothing but that Python."""
    tree = ast.parse(SCRIPT.read_text())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            names.add(node.module.split(".")[0])
    assert names and "rlsmith" not in names
    assert names <= set(sys.stdlib_module_names), names - set(sys.stdlib_module_names)


# -- the checkers' own edges (Verifier 2's mutants on PR 14) ---------------------


def test_a_bool_or_a_non_finite_value_is_not_a_number():
    assert smoke.is_number(0) and smoke.is_number(1.5)
    for x in (True, False, float("nan"), float("inf"), "1", None):
        assert not smoke.is_number(x), x


def test_a_line_must_be_whole():
    c = smoke.Checks("t")
    assert smoke.Checks.line(c, "a", "x\nreport: r.md\n", "report: r.md")
    assert not c.line("b", "x\nreport: r.md (old)\n", "report: r.md")
    assert not c.line("c", "report: r.md", "report:")
    assert c.passed == 1 and len(c.failures) == 2


def test_the_manifest_covers_the_weights(tmp_path):
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "model.safetensors").write_bytes(b"w")
    (tmp_path / "a.json").write_text("{}")
    m = smoke.manifest(tmp_path)
    assert sorted(m) == ["a.json", "model/model.safetensors"]
    (tmp_path / "model" / "model.safetensors").write_bytes(b"v")
    assert smoke.manifest(tmp_path) != m


def test_the_share_of_nothing_is_zero():
    assert smoke.share([]) == 0.0
    assert smoke.share([1, 0, 1, 0]) == 0.5


def test_a_second_train_with_no_run_before_it_fails():
    log = {"rc": 1, "seconds": 1.0, "limit": 480.0, "timed_out": False}
    log["stderr"] = f"Traceback\nFileExistsError: {smoke.REFUSAL}\n"
    c = smoke.Checks("t")
    smoke.check_train_again(c, log, {}, {})
    assert any("leaves the run byte for byte" in f for f in c.failures), c.failures


def test_a_safetensors_file_with_bytes_after_its_tensors_fails(tmp_path):
    header = json.dumps({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}})
    body = struct.pack("<Q", len(header)) + header.encode() + b"\0" * 4
    f = tmp_path / "m.safetensors"
    f.write_bytes(body)
    c = smoke.Checks("t")
    assert smoke.read_safetensors(c, f, "m") == {"a": json.loads(header)["a"]}
    f.write_bytes(body + b"\0")
    c = smoke.Checks("t")
    assert smoke.read_safetensors(c, f, "m") is None
    assert c.failures and "bytes for its tensors" in c.failures[0]


@pytest.mark.parametrize("key", ["step_s", "rollout_s", "wall_s"])
@pytest.mark.parametrize("value", [0.0, None, -1.0, float("inf")])
def test_each_step_time_alone_must_be_finite_and_positive(scratch, capsys, key, value):
    assert key in smoke.STEP_TIMES
    _edit_jsonl(scratch / "runs/json/steps.jsonl", 1, **{key: value})
    rc, failures = recheck(scratch, capsys)
    assert rc == 1
    assert any(
        f.startswith("FAIL [train] steps.jsonl step times are finite and positive")
        for f in failures
    ), failures


def test_the_step_times_checked_are_these_three():
    assert smoke.STEP_TIMES == ("step_s", "rollout_s", "wall_s")
