#!/usr/bin/env python3
"""End-to-end CPU smoke of an installed `rlsmith`, with every output checked.

    python scripts/smoke.py <rlsmith executable> <scratch dir>
    python scripts/smoke.py <rlsmith executable> <scratch dir> --not-from <dir>
    python scripts/smoke.py <rlsmith executable> <scratch dir> --recheck

It drives the real command line as subprocesses on `--model tiny` (a random
2-layer model, no download), inside a fresh scratch directory:

    rlsmith --version
    rlsmith examples
    rlsmith init tasks/<name> --example <name>     for every example listed
    rlsmith check  tasks/json/task.py ... --devices cpu --out runs/json
    rlsmith train  tasks/json/task.py --steps 2 ... --devices cpu --out runs/json
    rlsmith eval   runs/json --constrained --strict --devices cpu
    rlsmith report runs/json --strict
    rlsmith train  ... --out runs/json             again, into the same run

After each command it checks the result, not only the exit code: the files
of the run directory parse, summary.json holds a verdict and an interval that
agree with each other and with evals.jsonl, config.json holds the settings
passed, `eval` reproduces every recorded held-out row item by item, `report`
prints summary.json's verdict and figures, and a second `train` into the same
directory is refused and leaves it byte for byte as it was. A failed check
prints what it expected and what it found, and the smoke stops at that
command. Each command has a time limit.

Only the json example goes further than `init` here. Its rows are generated
by seeded code inside the package, so check, train, eval and report need no
network. The math example downloads GSM8K and the code example downloads
MBPP the first time their rows are read (`rlsmith check` already reads
them), so for those two the smoke stops after `init`, which only copies the
task template.

What this run cannot show: the tiny model never earns a reward on the json
task, so its two steps train no rows, the tuned weights equal the base
weights, and every accuracy and gain is 0. A base/tuned mix-up therefore
passes here; tests/test_eval_cli.py trains a task the tiny model can learn
and covers that.

`--recheck` runs the same checks again over a scratch directory an earlier
run left, without running any command (each command's output is saved under
<scratch>/logs). `--not-from DIR` also fails if the `rlsmith` package next to
the executable is imported from under DIR: CI's wheel-install job passes the
repository, so a pass there is the wheel's and not the source tree's.

This file uses the standard library only and imports nothing from rlsmith,
so any Python 3.11+ can run it against any installed `rlsmith`.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
import time
from pathlib import Path

# the settings the smoke passes, and so the ones the run must record
MODEL, STEPS, PROMPTS, GROUP, SEED, EVAL_LIMIT = "tiny", 2, 4, 4, 3, 60
DEVICES = "cpu"  # a CPU smoke on any machine, one with a GPU included
TASK, RUN = "tasks/json/task.py", "runs/json"
SETTINGS = ["--model", MODEL, "--prompts", str(PROMPTS), "--group", str(GROUP)]
SETTINGS += ["--seed", str(SEED), "--devices", DEVICES]
TRAIN = ["train", TASK, *SETTINGS, "--steps", str(STEPS)]
TRAIN += ["--eval-limit", str(EVAL_LIMIT), "--out", RUN]

EXAMPLES = ("json", "math", "code")  # what `rlsmith init --example` accepts
VERDICTS = ("IMPROVED", "NO CLEAR CHANGE", "WORSE")
PREFLIGHT_VERDICTS = ("GO", "TOO HARD", "TOO EASY", "REWARD LOOKS GAMEABLE")
# a json task is scored plain and under its schema, before and after training
ROWS = ("base", "base+constrained", "tuned", "tuned+constrained")
ITEM_FIELDS = ("keys", "solved", "metric", "reward", "lengths", "truncated")
ITEM_FIELDS += ("completions",)
KEPT = 50  # a row keeps the completions of its first 50 items
STEP_TIMES = ("step_s", "rollout_s", "wall_s")  # seconds, every steps.jsonl record
REFUSAL = f"{RUN} already holds a run; pass a new --out"

# seconds; a hosted macOS runner is several times slower than a laptop
LIMITS = {"light": 120.0, "check": 240.0, "train": 480.0, "eval": 480.0}


class Checks:
    """One command's checks: counts the passes, keeps the failures as text."""

    def __init__(self, stage: str):
        self.stage, self.passed, self.failures = stage, 0, []

    def expect(self, name: str, ok: bool, expected: str, found: str) -> bool:
        if ok:
            self.passed += 1
        else:
            self.failures.append(
                f"FAIL [{self.stage}] {name}: expected {expected}, found {found}"
            )
        return bool(ok)

    def equal(self, name: str, expected, found) -> bool:
        return self.expect(name, same(expected, found), short(expected), short(found))

    def line(self, name: str, text: str, line: str) -> bool:
        """`text` has `line` as one whole line."""
        lines = text.splitlines()
        near = difflib.get_close_matches(line, lines, n=1, cutoff=0.0)
        found = f"no such line; the nearest is {near[0]!r}" if near else "no output"
        return self.expect(name, line in lines, f"the line {line!r}", found)


def same(a, b) -> bool:
    """Equal as JSON: 2 is not 2.0 or "2", and true is not 1."""
    try:
        return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    except (TypeError, ValueError):
        return type(a) is type(b) and a == b


def short(value, limit: int = 300) -> str:
    text = repr(value)
    return text if len(text) <= limit else text[:limit] + f"... ({len(text)} chars)"


def is_number(x) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x)


def _text(x) -> bool:
    return isinstance(x, str) and bool(x.strip())


def share(flags: list) -> float:
    return sum(flags) / len(flags) if flags else 0.0


# ---------------------------------------------------------------- readers


def read_json(c: Checks, path: Path, label: str):
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        c.expect(f"{label} exists and parses", False, "a JSON file", _err(e))
        return None
    c.passed += 1
    return value


def read_jsonl(c: Checks, path: Path, label: str) -> list[dict] | None:
    name = f"{label} exists and parses"
    try:
        rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    except (OSError, ValueError) as e:
        c.expect(name, False, "one JSON object per line", _err(e))
        return None
    ok = bool(rows) and all(isinstance(r, dict) for r in rows)
    found = f"{len(rows)} lines, {sum(isinstance(r, dict) for r in rows)} objects"
    return rows if c.expect(name, ok, "at least one line, all objects", found) else None


def read_safetensors(c: Checks, path: Path, label: str) -> dict | None:
    """The tensor table of a safetensors file: an 8-byte little-endian header
    length, that many bytes of JSON, then the tensor bytes and nothing else."""
    name = f"{label} exists and parses"
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            if n > size:
                raise ValueError(f"header length {n} in a {size}-byte file")
            header = json.loads(f.read(n))
        tensors = {k: v for k, v in header.items() if k != "__metadata__"}
        end = max(v["data_offsets"][1] for v in tensors.values())
    except (OSError, ValueError, KeyError, TypeError, struct.error) as e:
        c.expect(name, False, "a safetensors file with tensors", _err(e))
        return None
    whole = c.expect(
        name, size == 8 + n + end, f"{8 + n + end} bytes for its tensors", f"{size}"
    )
    return tensors if whole else None


def _err(e: Exception) -> str:
    return f"{type(e).__name__}: {e}"


def manifest(root: Path) -> dict[str, str]:
    """sha256 of every file under `root`, by relative path."""
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


# ------------------------------------------- the product's own line formats


def verdict_line(s: dict) -> str:
    lo, hi = s["ci95"]
    return (
        f"VERDICT: {s['verdict']}  held-out {s['base']:.3f} -> {s['tuned']:.3f} "
        f"({s['diff']:+.3f}, 95% [{lo:+.3f}, {hi:+.3f}], n={s['n']})"
    )


def report_figures_line(s: dict) -> str:
    lo, hi = s["ci95"]
    return (
        f"Held-out metric {s['base']:.3f} -> {s['tuned']:.3f} on {s['n']} items: "
        f"{s['diff']:+.3f}, 95% interval [{lo:+.3f}, {hi:+.3f}]."
    )


def report_eval_row(row: dict) -> str:
    """A row of the report's held-out table, from the row's own items (the
    interval is the one the run recorded)."""
    n = len(row["solved"])
    lo, hi = row["summary"]["ci95"]
    return (
        f"| {row['step']} | {row['name']} | {share(row['solved']):.3f} | "
        f"[{lo:.3f}, {hi:.3f}] | {sum(row['reward']) / n:.3f} | "
        f"{sum(row['lengths']) / n:.0f} | {sum(row['truncated']) / n:.0%} |"
    )


def report_constrained_rows(cs: dict) -> list[str]:
    def row(label: str, c: dict) -> str:
        lo, hi = c["ci95"]
        return f"| {label} | {c['diff']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |"

    return [
        row("constrained base - base", cs["constrained_alone"]),
        row("tuned - constrained base", cs["tuned_vs_constrained_base"]),
        row(
            "tuned constrained - constrained base",
            cs["tuned_constrained_vs_constrained_base"],
        ),
    ]


def flag_lines(flags: list[dict], report: bool) -> list[str]:
    if report:
        return [f"- **{f['flag']}**: {f['detail']}" for f in flags] or ["- none"]
    return [f"flag: {f['flag']}: {f['detail']}" for f in flags]


def verdict_by_rule(lo: float, hi: float) -> str:
    """The rule every report prints (DECISIONS.md, D-V-1)."""
    return "IMPROVED" if lo > 0 else "WORSE" if hi < 0 else "NO CLEAR CHANGE"


# ----------------------------------------------------------------- checks


def finished(c: Checks, log: dict, rc: int = 0) -> bool:
    """The command ended inside its time limit with the exit code `rc`."""
    inside = c.expect(
        "finished inside its time limit",
        not log["timed_out"],
        f"an exit within {log['limit']:g} s",
        "still running at the limit (killed)",
    )
    return inside and c.equal("exit code", rc, log["rc"])


def check_version(c: Checks, log: dict) -> str | None:
    finished(c, log)
    m = re.fullmatch(r"rlsmith (\S+)\n", log["stdout"])
    c.expect("prints its version", bool(m), "'rlsmith <version>'", short(log["stdout"]))
    return m.group(1) if m else None


def check_location(c: Checks, log: dict, not_from: str) -> None:
    """The package next to the executable is not imported from `not_from`."""
    finished(c, log)
    found = log["stdout"].strip()
    banned = os.path.realpath(not_from)
    inside = os.path.realpath(found or banned).startswith(banned + os.sep)
    c.expect(
        "the package is not the source tree's",
        bool(found) and not inside,
        f"a path outside {banned}",
        repr(found),
    )


def check_examples(c: Checks, log: dict) -> dict[str, str]:
    """`rlsmith examples` lists each example with its module: {name: module}."""
    finished(c, log)
    pat = r"(\S+)\s+(rlsmith\.examples\.\w+)\s+\(rlsmith init <dir> --example (\S+)\)"
    found = {}
    for line in log["stdout"].splitlines():
        m = re.fullmatch(pat, line)
        if m and m.group(1) == m.group(3):
            found[m.group(1)] = m.group(2)
    c.equal("lists the examples init accepts", sorted(EXAMPLES), sorted(found))
    return found


def check_init(c: Checks, scratch: Path, log: dict, name: str, module: str) -> None:
    finished(c, log)
    rel = f"tasks/{name}/task.py"
    c.equal(
        "says what it wrote and what to run next",
        f"wrote {rel}\nnext: rlsmith check {rel}\n",
        log["stdout"],
    )
    try:
        tree = ast.parse((scratch / rel).read_text())
    except (OSError, SyntaxError, ValueError) as e:
        c.expect(f"{rel} exists and parses", False, "a Python file", _err(e))
        return
    c.passed += 1
    wanted = module.rsplit(".", 1)[-1]
    imported = sorted(
        a.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "rlsmith.examples"
        for a in node.names
    )
    c.equal(f"{rel} is the {name} example's task", [wanted], imported)
    assigned = {
        t.id
        for node in tree.body
        if isinstance(node, ast.Assign)
        for t in node.targets
        if isinstance(t, ast.Name)
    }
    c.expect(f"{rel} defines `task`", "task" in assigned, "task = ...", short(assigned))


def check_preflight(c: Checks, scratch: Path, log: dict) -> None:
    if not finished(c, log):
        return
    lines = log["stdout"].splitlines()
    c.equal(
        "prints the settings passed",
        f"model {MODEL}   prompts {PROMPTS} x {GROUP}   devices cpu",
        lines[0] if lines else "",
    )
    last = lines[-1] if lines else ""
    printed = last.removeprefix("VERDICT: ")
    c.expect(
        "ends with a preflight verdict",
        last.startswith("VERDICT: ") and printed in PREFLIGHT_VERDICTS,
        f"'VERDICT: ' and one of {PREFLIGHT_VERDICTS}",
        repr(last),
    )
    res = read_json(c, scratch / RUN / "check.json", "check.json")
    if res is None:
        return
    c.equal("check.json holds the printed verdict", printed, res.get("verdict"))
    c.equal(
        "check.json holds the settings passed",
        {"model": MODEL, "prompts": PROMPTS, "group": GROUP},
        {k: res.get(k) for k in ("model", "prompts", "group")},
    )


def read_run(c: Checks, run: Path) -> dict | None:
    """Every file `rlsmith train` writes, parsed; None if one is missing or
    does not parse."""
    out = {
        "config": read_json(c, run / "config.json", "config.json"),
        "split": read_json(c, run / "split.json", "split.json"),
        "summary": read_json(c, run / "summary.json", "summary.json"),
        "evals": read_jsonl(c, run / "evals.jsonl", "evals.jsonl"),
        "steps": read_jsonl(c, run / "steps.jsonl", "steps.jsonl"),
        "samples": read_jsonl(c, run / "samples.jsonl", "samples.jsonl"),
        "model_config": read_json(
            c, run / "model" / "config.json", "model/config.json"
        ),
        "tensors": read_safetensors(
            c, run / "model" / "model.safetensors", "model/model.safetensors"
        ),
    }
    for name in ("task.py", "report.md"):
        ok = (run / name).is_file() and (run / name).stat().st_size > 0
        out[name] = (
            c.expect(f"{name} exists", ok, "a file with content", "none") or None
        )
    return None if any(v is None for v in out.values()) else out


def check_summary(c: Checks, s: dict) -> bool:
    """The verdict and its interval, on their own terms."""
    c.expect(
        "summary.json verdict is one of the three",
        s.get("verdict") in VERDICTS,
        f"one of {VERDICTS}",
        short(s.get("verdict")),
    )
    ci = s.get("ci95")
    numbers = [s.get(k) for k in ("base", "tuned", "diff")]
    numbers += ci if isinstance(ci, list) and len(ci) == 2 else [None, None]
    if not c.expect(
        "summary.json figures are numbers",
        all(is_number(x) for x in numbers) and type(s.get("n")) is int,
        "base, tuned, diff, both interval ends and n as numbers",
        short({k: s.get(k) for k in ("base", "tuned", "diff", "ci95", "n")}),
    ):
        return False
    lo, hi = ci
    c.expect(
        "summary.json interval brackets the point gain",
        lo <= s["diff"] <= hi,
        f"lower end <= {s['diff']} <= upper end",
        f"[{lo}, {hi}]",
    )
    c.equal(
        "summary.json verdict follows its rule from the interval",
        verdict_by_rule(lo, hi),
        s.get("verdict"),
    )
    c.expect(
        "summary.json gain is tuned minus base",
        abs(s["diff"] - (s["tuned"] - s["base"])) < 1e-9,
        f"{s['tuned']} - {s['base']} = {s['tuned'] - s['base']}",
        f"{s['diff']}",
    )
    return True


def check_rows(c: Checks, rows: list[dict], keys: list, label: str) -> bool:
    """The four held-out rows, each over the split's items in order."""
    if not c.equal(f"{label} rows", list(ROWS), [r.get("name") for r in rows]):
        return False
    ok = True
    for r in rows:
        ok &= c.equal(f"{label} {r['name']} is on the split's items", keys, r["keys"])
        sizes = {f: len(r[f]) for f in ITEM_FIELDS}
        ok &= c.equal(
            f"{label} {r['name']} has every item",
            dict.fromkeys(ITEM_FIELDS, len(keys)),
            sizes,
        )
    return ok


def check_train(
    c: Checks, scratch: Path, log: dict, version: str | None
) -> dict | None:
    if not finished(c, log):
        return None
    run = read_run(c, scratch / RUN)
    if run is None:
        return None
    s, cfg, evals = run["summary"], run["config"], run["evals"]
    keys = run["split"].get("heldout")
    if not check_summary(c, s):
        return None

    c.equal("summary.json steps is the --steps passed", STEPS, s.get("steps"))
    c.equal(
        "steps.jsonl has one record per step",
        list(range(STEPS)),
        [r.get("step") for r in run["steps"]],
    )
    timed = [{k: r.get(k) for k in STEP_TIMES} for r in run["steps"]]
    c.expect(
        "steps.jsonl step times are finite and positive",
        all(is_number(v) and v > 0 for r in timed for v in r.values()),
        f"{', '.join(STEP_TIMES)} > 0 in every record",
        short(timed),
    )
    args = cfg.get("args", {})
    passed = {
        "model": MODEL,
        "out": RUN,
        "steps": STEPS,
        "prompts": PROMPTS,
        "group": GROUP,
        "seed": SEED,
        "eval_limit": EVAL_LIMIT,
        "devices": DEVICES,
        "task_file": TASK,
    }
    c.equal(
        "config.json holds the settings passed",
        passed,
        {k: args.get(k) for k in passed},
    )
    loop = {"prompts": PROMPTS, "group": GROUP, "steps": STEPS, "seed": SEED}
    c.equal(
        "config.json gave the loop those settings",
        loop,
        {k: cfg.get("cfg", {}).get(k) for k in loop},
    )
    c.equal("config.json records a CPU run", "cpu", cfg.get("devices", {}).get("kind"))
    c.equal("config.json holds the version", version, cfg.get("rlsmith"))
    c.equal(
        "the run's task.py is the task file passed",
        (scratch / TASK).read_text(),
        (scratch / RUN / "task.py").read_text(),
    )

    sizes = {
        "summary.json n": s["n"],
        "split.json held-out items": len(keys) if isinstance(keys, list) else None,
        "config.json heldout_items": cfg.get("heldout_items"),
    }
    c.equal(
        "the held-out split is the --eval-limit passed",
        dict.fromkeys(sizes, EVAL_LIMIT),
        sizes,
    )
    if not isinstance(keys, list) or not check_rows(c, evals, keys, "evals.jsonl"):
        return None
    by_name = {r["name"]: r for r in evals}
    c.equal(
        "evals.jsonl rows were scored before training and after the last step",
        {k: 0 if k.startswith("base") else STEPS for k in ROWS},
        {k: by_name[k].get("step") for k in ROWS},
    )
    c.equal(
        "summary.json base and tuned are evals.jsonl's shares solved",
        {k: share(by_name[k]["solved"]) for k in ("base", "tuned")},
        {k: s[k] for k in ("base", "tuned")},
    )
    cs = s.get("constrained") or {}
    c.equal(
        "summary.json constrained block is evals.jsonl's shares solved",
        {k: share(by_name[k]["solved"]) for k in ROWS},
        cs.get("accuracy"),
    )
    c.equal("summary.json reports no broken constraint", None, s["constrained_error"])
    kept = min(KEPT, len(keys))
    c.equal(
        "evals.jsonl rows keep the first 50 completions",
        dict.fromkeys(ROWS, (kept, 0)),
        {
            k: (r["kept"], sum(1 for x in r["completions"][kept:] if x))
            for k, r in by_name.items()
        },
    )
    base, tuned = by_name["base"], by_name["tuned"]
    c.equal(
        "samples.jsonl is the first 50 items, base against tuned",
        [
            {
                "key": keys[i],
                "base": base["completions"][i],
                "tuned": tuned["completions"][i],
                "base_metric": base["metric"][i],
                "tuned_metric": tuned["metric"][i],
            }
            for i in range(kept)
        ],
        [{k: v for k, v in x.items() if k != "prompt"} for x in run["samples"]],
    )
    blank = [i for i, x in enumerate(run["samples"]) if not _text(x.get("prompt"))]
    c.expect(
        "samples.jsonl holds each item's prompt",
        not blank,
        "a non-empty prompt in every sample",
        f"{len(blank)} blank, the first at {blank[0]}" if blank else "",
    )
    c.expect(
        "the saved model is the tiny model's",
        (scratch / RUN / "model" / "rlsmith_tiny_tokenizer.json").is_file()
        and len(run["tensors"]) > 1,
        "a byte-tokenizer mark and the weight tensors",
        f"{len(run['tensors'])} tensors",
    )
    out = log["stdout"]
    c.line("prints summary.json's verdict line", out, verdict_line(s))
    c.equal(
        "prints summary.json's flags",
        flag_lines(s["flags"], report=False),
        [x for x in out.splitlines() if x.startswith("flag: ")],
    )
    c.line("says where the report is", out, f"report: {RUN}/report.md")
    return run


def check_eval(c: Checks, scratch: Path, log: dict, run: dict) -> None:
    """`rlsmith eval` scored the saved model as the run did, item by item."""
    if not finished(c, log):
        return
    again = read_jsonl(c, scratch / RUN / "reeval.jsonl", "reeval.jsonl")
    keys = run["split"]["heldout"]
    if again is None or not check_rows(c, again, keys, "reeval.jsonl"):
        return
    recorded = {r["name"]: r for r in run["evals"]}
    out = log["stdout"]
    for r in again:
        was = recorded[r["name"]]
        for f in ITEM_FIELDS[1:]:  # the keys were checked against the split above
            off = [
                i for i, (a, b) in enumerate(zip(was[f], r[f], strict=True)) if a != b
            ]
            c.expect(
                f"eval reproduces {r['name']} item by item ({f})",
                not off,
                f"the run's {len(was[f])} values",
                f"{len(off)} differ, the first at item {off[0]}: the run recorded "
                f"{short(was[f][off[0]], 80)}, eval gave {short(r[f][off[0]], 80)}"
                if off
                else "",
            )
        c.line(
            f"prints {r['name']}'s share solved",
            out,
            f"{r['name']}: {share(r['solved']):.3f} on {len(keys)} held-out items",
        )
    c.line("prints summary.json's verdict line", out, verdict_line(run["summary"]))
    c.line(
        "says it matches the training run",
        out,
        "matches the training run's evaluation, item by item "
        f"({', '.join(r['name'] for r in again)})",
    )


def check_report(c: Checks, scratch: Path, log: dict, run: dict) -> None:
    """`rlsmith report` prints the run's own verdict and figures."""
    if not finished(c, log):
        return
    out, s = log["stdout"], run["summary"]
    c.equal(
        "prints the report.md it wrote",
        (scratch / RUN / "report.md").read_text() + "\n",
        out,
    )
    c.line("prints summary.json's verdict", out, f"## Verdict: {s['verdict']}")
    c.line("prints summary.json's figures", out, report_figures_line(s))
    lines = out.splitlines()
    start = lines.index("### Flags") + 1 if "### Flags" in lines else len(lines)
    end = next(
        (i for i in range(start, len(lines)) if lines[i].startswith("## ")),
        len(lines),
    )
    c.equal(
        "prints summary.json's flags",
        flag_lines(s["flags"], report=True),
        [x for x in lines[start:end] if x],
    )
    for row in run["evals"]:
        c.line(f"prints the {row['name']} row's figures", out, report_eval_row(row))
    for want in report_constrained_rows(s["constrained"]):
        label = want.split("|")[1].strip()
        c.line(f"prints summary.json's '{label}' comparison", out, want)
    wall = run["steps"][-1]["wall_s"]
    c.line(
        "prints the step count",
        out,
        f"{s['steps']} steps in {wall / 60:.1f} min.",
    )
    check = read_json(c, scratch / RUN / "check.json", "check.json")
    if check is not None:
        c.line(
            "prints check.json's preflight verdict",
            out,
            f"Verdict {check['verdict']}; "
            + ", ".join(
                f"{k} {check[k]:.2f}"
                for k in ("pass@1", "learnable_groups", "reward_mean")
            )
            + ".",
        )


def check_train_again(c: Checks, log: dict, before: dict, after: dict) -> None:
    """What a second `train` into a finished run does today: it raises
    FileExistsError before touching the directory (trainer.train), so the
    command exits 1 with the message on stderr and the run is unchanged."""
    finished(c, log, rc=1)
    last = (log["stderr"].strip().splitlines() or [""])[-1]
    c.expect(
        "refuses a directory that holds a run",
        last.endswith(REFUSAL),
        f"stderr ending in {REFUSAL!r}",
        repr(last),
    )
    changed = sorted(
        k for k in before.keys() | after.keys() if before.get(k) != after.get(k)
    )
    c.expect(
        "leaves the run byte for byte as it was",
        bool(before) and not changed,
        f"the same {len(before)} files",
        f"changed, added or removed: {changed}" if changed else "no files before",
    )


# ----------------------------------------------------------------- runner


def run_command(argv: list[str], cwd: Path, limit: float) -> dict:
    """Run one command to its end or to `limit` seconds, whichever is first."""
    rec = {"argv": argv, "limit": limit, "rc": None, "timed_out": False}
    t0 = time.monotonic()
    try:
        p = subprocess.run(
            argv,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=limit,
        )
        rec["rc"], out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:  # run() has killed and reaped it
        rec["timed_out"], out, err = True, e.stdout or b"", e.stderr or b""
    except OSError as e:
        out, err = b"", _err(e).encode()
    rec["stdout"] = out.decode("utf-8", "replace")
    rec["stderr"] = err.decode("utf-8", "replace")
    rec["seconds"] = time.monotonic() - t0
    return rec


class Smoke:
    def __init__(self, exe: str, scratch: Path, recheck: bool, scale: float = 1.0):
        self.exe, self.scratch, self.recheck = exe, scratch, recheck
        self.scale = scale
        self.logs = scratch / "logs"
        self.passed, self.failed, self.count = 0, 0, 0
        self.t0 = time.monotonic()

    def command(self, stage: str, args: list[str], limit: str = "light", exe=None):
        """Run a command and save its record, or load the record of the
        run being rechecked."""
        path = self.logs / f"{stage}.json"
        if self.recheck:
            return json.loads(path.read_text())
        log = run_command(
            [exe or self.exe, *args], self.scratch, LIMITS[limit] * self.scale
        )
        path.write_text(json.dumps(log, indent=1))
        return log

    def saved(self, name: str, make):
        """A value kept beside the logs: made now, or read back on recheck."""
        path = self.logs / f"{name}.json"
        if not self.recheck:
            path.write_text(json.dumps(make(), indent=1))
        return json.loads(path.read_text())

    def stage(self, name: str, log: dict | None, fn):
        """Run one command's checks and print the outcome. A failure ends a
        live run there: the later commands build on this one."""
        c = Checks(name)
        value = None
        try:
            value = fn(c)
        except Exception as e:  # a run file with the wrong shape, not a crash
            c.expect("the checks ran", False, "outputs they can read", _err(e))
        self.count += 1
        self.passed += c.passed
        self.failed += len(c.failures)
        secs = f"{log['seconds']:6.1f} s" if log else " " * 8
        state = "FAIL" if c.failures else "ok  "
        print(f"{state} [{name}] {secs}  {c.passed} checks passed", flush=True)
        for f in c.failures:
            print(f"  {f}")
        if c.failures and log:
            print(f"  command: {' '.join(log['argv'])}  (exit code {log['rc']})")
            for stream in ("stdout", "stderr"):
                tail = log[stream].splitlines()[-25:]
                print(f"  --- {stream}, last {len(tail)} lines")
                print("\n".join(f"  | {x}" for x in tail))
        if c.failures and not self.recheck:
            raise SystemExit(self.finish())
        return value

    def finish(self) -> int:
        secs = time.monotonic() - self.t0
        what = "rechecked" if self.recheck else "ran"
        if self.failed:
            print(f"SMOKE FAILED: {self.failed} checks failed ({self.passed} passed)")
            return 1
        print(
            f"SMOKE OK: {what} {self.count} commands, {self.passed} checks, "
            f"{secs:.0f} s; outputs in {self.scratch}"
        )
        return 0


def run(sm: Smoke, not_from: str | None) -> int:
    scratch = sm.scratch
    log = sm.command("version", ["--version"])
    version = sm.stage("version", log, lambda c: check_version(c, log))
    if not_from:
        python = str(Path(sm.exe).parent / "python")
        where = ["-c", "import rlsmith; print(rlsmith.__file__)"]
        loc = sm.command("location", where, exe=python)
        sm.stage("location", loc, lambda c: check_location(c, loc, not_from))

    log = sm.command("examples", ["examples"])
    examples = sm.stage("examples", log, lambda c: check_examples(c, log)) or {}
    for name, module in examples.items():
        ilog = sm.command(f"init-{name}", ["init", f"tasks/{name}", "--example", name])
        sm.stage(
            f"init {name}",
            ilog,
            lambda c, a=ilog, n=name, m=module: check_init(c, scratch, a, n, m),
        )

    log = sm.command("check", ["check", TASK, *SETTINGS, "--out", RUN], "check")
    sm.stage("check", log, lambda c: check_preflight(c, scratch, log))

    tlog = sm.command("train", TRAIN, "train")
    result = sm.stage("train", tlog, lambda c: check_train(c, scratch, tlog, version))
    if result is None:  # only on recheck: nothing below can be checked
        return sm.finish()

    elog = sm.command(
        "eval", ["eval", RUN, "--constrained", "--strict", "--devices", DEVICES], "eval"
    )
    sm.stage("eval", elog, lambda c: check_eval(c, scratch, elog, result))

    rlog = sm.command("report", ["report", RUN, "--strict"])
    sm.stage("report", rlog, lambda c: check_report(c, scratch, rlog, result))

    before = sm.saved("run-before", lambda: manifest(scratch / RUN))
    alog = sm.command("train-again", TRAIN)
    after = sm.saved("run-after", lambda: manifest(scratch / RUN))
    sm.stage("train again", alog, lambda c: check_train_again(c, alog, before, after))
    return sm.finish()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("rlsmith", help="path to the rlsmith executable under test")
    ap.add_argument("scratch", help="a directory that is new or empty")
    ap.add_argument(
        "--recheck",
        action="store_true",
        help="run no command: check again what an earlier run left in scratch",
    )
    ap.add_argument(
        "--not-from",
        metavar="DIR",
        help="fail if the rlsmith package is imported from under DIR",
    )
    ap.add_argument(
        "--time-scale",
        type=float,
        default=1.0,
        help="multiply every command's time limit (default 1)",
    )
    args = ap.parse_args(argv)
    # abspath, not resolve: a venv's executables may be links out of it
    scratch = Path(os.path.abspath(args.scratch))
    exe = os.path.abspath(args.rlsmith)
    if args.recheck:
        if not (scratch / "logs").is_dir():
            print(f"{scratch} holds no earlier run to recheck")
            return 2
    else:
        if scratch.exists() and any(scratch.iterdir()):
            print(f"{scratch} is not empty; pass a new directory")
            return 2
        if not os.access(exe, os.X_OK):
            print(f"{exe} is not an executable")
            return 2
        (scratch / "logs").mkdir(parents=True)
    return run(Smoke(exe, scratch, args.recheck, args.time_scale), args.not_from)


if __name__ == "__main__":
    sys.exit(main())
