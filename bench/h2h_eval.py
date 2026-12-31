"""The head-to-head's shared evaluation: one model on a task's held-out
split with rlsmith's own evaluator (docs/trl_h2h_rehearsal_t4.md).

    python bench/h2h_eval.py score task.py --name base --out base.eval.json
    python bench/h2h_eval.py score task.py --model <dir> --name trl \\
        --out trl.eval.json --against base.eval.json [--limit 100]
    python bench/h2h_eval.py compare trl.eval.json rlsmith.eval.json --out pair.json

`score` does for one model what `rlsmith eval` does for a run's two
(src/rlsmith/cli.py, cmd_eval): the engine's device plan and precision,
greedy decoding, `rlsmith.evaluate.evaluate`. The base model, the model
rlsmith trained and the model TRL trained all go through it, each in a
fresh process, so the three scores differ only by the weights. With
--against it adds the run verdict against that record (the paired 95%
interval of `evaluate.verdict`). `compare` is the paired difference of two
records on the same items, second minus first.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path


def record_from(d: dict):
    """An EvalRecord from its JSON (the file `score` wrote)."""
    from rlsmith.evaluate import EvalRecord

    names = [f.name for f in dataclasses.fields(EvalRecord)]
    return EvalRecord(**{k: d[k] for k in names})


def score(a) -> int:
    from rlsmith import engine, evaluate
    from rlsmith.cli import DEFAULT_MODEL
    from rlsmith.task import load_task, renderer

    task = load_task(a.task)
    model = a.model or task.model or DEFAULT_MODEL  # rlsmith's own rule
    plan = engine.plan_devices(a.devices)
    m = engine.load(model, plan, a.seed, policy=False)
    held = task.items("heldout", renderer(m.tokenizer))
    if a.limit:
        held = held[: a.limit]
    if not held:
        raise SystemExit("the task has no held-out rows")
    longest = max(len(x) for x in engine.encode(m.tokenizer, [i.prompt for i in held]))
    be = engine.backend(
        m.runner,
        task.stop,
        engine.pool_blocks(plan.kind, len(held), longest + task.max_tokens),
    )
    r = evaluate.evaluate(task, held, be, m.tokenizer, 0, a.name)
    out = r.to_json()
    out["model"] = model
    out["task"] = task.name
    out["solved_count"] = sum(r.solved)
    out["devices"] = {"train": plan.train, "roll": plan.roll, "kind": plan.kind}
    s = out["summary"]
    print(f"{a.name}: {out['solved_count']} of {s['n']} held-out items solved")
    if a.against:
        base = record_from(json.loads(Path(a.against).read_text()))
        v = out["vs_base"] = evaluate.verdict(base, r)
        lo, hi = v["ci95"]
        print(
            f"VERDICT: {v['verdict']}  held-out {v['base']:.3f} -> {v['tuned']:.3f} "
            f"({v['diff']:+.3f}, 95% [{lo:+.3f}, {hi:+.3f}], n={v['n']})"
        )
    Path(a.out).write_text(json.dumps(out))
    return 0


def compare(a) -> int:
    from rlsmith import evaluate

    first, second = (
        record_from(json.loads(Path(p).read_text())) for p in (a.first, a.second)
    )
    c = evaluate.compare(first, second)
    lo, hi = c["ci95"]
    print(f"{c['b']} minus {c['a']}: {c['diff']:+.3f} (95% [{lo:+.3f}, {hi:+.3f}])")
    Path(a.out).write_text(json.dumps(c))
    return 0


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("score", help="one model on the held-out split")
    p.add_argument("task")
    p.add_argument("--model", default=None, help="default: the task's model")
    p.add_argument("--name", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0, help="first N items; 0 = all")
    p.add_argument("--against", default=None, help="a base record: add the verdict")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--devices", default="auto")
    p.set_defaults(fn=score)
    p = sub.add_parser("compare", help="paired difference, second minus first")
    p.add_argument("first")
    p.add_argument("second")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=compare)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
