"""A local CPU look at the base model on bench/tasks/snips_slots.py, on
TRAINING rows only. UNSCORED: it sized the task's difficulty and compared
drafts of the prompt before any GPU session (docs/extract_bench_choice.md).
Nothing in it is a result, and no held-out row is read.

    uv run python bench/snips_cpu_look.py look --n 48 --out raw.json \\
        bench/tasks/snips_slots.py [a draft of the task file ...]
    uv run python bench/snips_cpu_look.py finish raw.json \\
        --check <dir of rlsmith check>/check.json --out look.json

`look` decodes a fixed subset of the training split greedily with the task's
base model, plain and under the schema, for each task file given, and
records the exact-record rate, the reward and the published metrics.
`finish` names the record whose prompt is the committed task's (by the
prompt's sha256), keeps the others as drafts, and folds in the record of an
`rlsmith check` run on the committed file. No completion and no utterance is
written.

`look` needs the network once (the pinned dataset and the model) and about
ten minutes of CPU per task file; no test runs it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "bench" / "tasks" / "snips_slots.py"
KEPT = ("intent_accuracy", "slot_f1", "frame_accuracy", "exact_record")
CHECK_KEPT = (
    "verdict",
    "rule",
    "prompts",
    "group",
    "pass@1",
    "pass@8",
    "learnable_groups",
    "reward_mean",
    "reward_sd",
    "mean_len",
    "truncated_frac",
)


def subset(items: list, n: int) -> list:
    """The first n training items by a hash of their key: fixed, and not
    the file's order."""
    return sorted(items, key=lambda i: hashlib.sha256(i.key.encode()).hexdigest())[:n]


def prompt_sha(system: str) -> str:
    return hashlib.sha256(system.encode()).hexdigest()


def summary(solved: list, reward: list, metrics: dict) -> dict:
    return {
        "solved": int(sum(solved)),
        "reward_mean": sum(reward) / len(reward),
        **{k: metrics[k] for k in KEPT},
    }


def look(paths: list[Path], n: int, devices: str = "cpu") -> list[dict]:
    from rlsmith import engine, evaluate
    from rlsmith.task import load_task, renderer

    plan = engine.plan_devices(devices)
    out: list[dict] = []
    m = None
    for path in paths:
        task = load_task(path)
        mod = sys.modules[task.metric.__module__]
        if m is None:
            m = engine.load(task.model, plan, 0, policy=False)
        items = subset(task.items("train", renderer(m.tokenizer)), n)
        ids = engine.encode(m.tokenizer, [i.prompt for i in items])
        longest = max(len(x) for x in ids)
        blocks = engine.pool_blocks(plan.kind, len(items), longest + task.max_tokens)
        be = engine.backend(m.runner, task.stop, blocks)
        maskers = engine.Maskers(m.tokenizer, m.runner.eos_id)
        keys = "\n".join(i.key for i in items)
        rec: dict = {
            "task": task.name,
            "model": task.model,
            "split": "train",
            "n": len(items),
            "rows_sha256": hashlib.sha256(keys.encode()).hexdigest(),
            "prompt_sha256": prompt_sha(mod.SYSTEM),
            "prompt_chars": len(mod.SYSTEM),
            "prompt_tokens_max": longest,
        }
        for name, mk in (("base", None), ("base+constrained", maskers)):
            t = time.perf_counter()
            r = evaluate.evaluate(
                task, items, be, m.tokenizer, 0, name, keep=len(items), maskers=mk
            )
            sm = mod.standard_metrics(r.completions, [i.row for i in items])
            rec[name] = summary(r.solved, r.reward, sm)
            rec[name]["seconds"] = time.perf_counter() - t
        out.append(rec)
        del be
    return out


def finish(records: list[dict], committed_sha: str, check: dict | None) -> dict:
    """The committed prompt's record, the drafts', and the check's."""
    mine = [r for r in records if r["prompt_sha256"] == committed_sha]
    if len(mine) != 1:
        raise SystemExit(f"{len(mine)} records are of the committed prompt")
    if len({(r["n"], r["rows_sha256"]) for r in records}) != 1:
        raise SystemExit("the records are not of the same rows")
    res: dict = {
        "scored": False,
        "prompt": mine[0],
        "draft_prompts": [r for r in records if r is not mine[0]],
    }
    if check is not None:
        res["check"] = {k: check[k] for k in CHECK_KEPT if k in check}
    return res


def committed_prompt_sha() -> str:
    from rlsmith.task import load_task

    task = load_task(TASK)
    return prompt_sha(sys.modules[task.metric.__module__].SYSTEM)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("look")
    p.add_argument("tasks", nargs="*", type=Path, default=[TASK])
    p.add_argument("--n", type=int, default=48)
    p.add_argument("--devices", default="cpu")
    p.add_argument("--out", required=True, type=Path)
    p = sub.add_parser("finish")
    p.add_argument("raw", type=Path)
    p.add_argument("--check", type=Path, default=None)
    p.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "look":
        res: object = look(a.tasks, a.n, a.devices)
    else:
        check = json.loads(a.check.read_text()) if a.check else None
        res = finish(json.loads(a.raw.read_text()), committed_prompt_sha(), check)
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
