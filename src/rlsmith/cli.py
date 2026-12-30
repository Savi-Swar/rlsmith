"""The `rlsmith` command line (SPEC.md section 4)."""

from __future__ import annotations

import argparse
import json
import sys
from importlib.resources import files
from pathlib import Path

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def _model(args, task) -> str:
    return args.model or task.model or DEFAULT_MODEL


def cmd_init(args) -> int:
    from rlsmith.examples import EXAMPLES

    if args.example not in EXAMPLES:
        print(f"unknown example {args.example!r}; one of {sorted(EXAMPLES)}")
        return 2
    d = Path(args.dir)
    target = d / "task.py"
    if target.exists():
        print(f"{target} exists; not overwriting")
        return 1
    d.mkdir(parents=True, exist_ok=True)
    target.write_text((files("rlsmith.templates") / f"{args.example}.py").read_text())
    print(f"wrote {target}\nnext: rlsmith check {target}")
    return 0


def cmd_check(args) -> int:
    import random

    from rlsmith import engine, preflight
    from rlsmith.task import load_task, renderer

    task = load_task(args.task)
    model = _model(args, task)
    plan = engine.plan_devices(args.devices)
    m = engine.load(model, plan, args.seed, policy=False)
    items = task.items("train", renderer(m.tokenizer))
    rng = random.Random(args.seed)
    items = rng.sample(items, min(args.prompts, len(items)))
    longest = max(len(x) for x in engine.encode(m.tokenizer, [i.prompt for i in items]))
    blocks = engine.pool_blocks(
        plan.kind, len(items) * args.group, longest + task.max_tokens
    )
    be = engine.backend(m.runner, task.stop, blocks)
    res = preflight.run(task, items, be, m.tokenizer, args.group, args.seed)
    res["model"] = model
    print(preflight.format_check(res, model, plan.kind))
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "check.json").write_text(json.dumps(res, indent=1))
    return 0


def cmd_train(args) -> int:
    from rlsmith import report, trainer
    from rlsmith.task import load_task

    task = load_task(args.task)
    out = Path(args.out or f"runs/{task.name}")
    a = trainer.TrainArgs(
        model=_model(args, task),
        out=out,
        steps=args.steps,
        minutes=args.minutes,
        prompts=args.prompts,
        group=args.group,
        lr=args.lr,
        temperature=args.temperature,
        micro=args.micro,
        seed=args.seed,
        devices=args.devices,
        eval_limit=args.eval_limit,
        save=not args.no_save,
        constrained=not args.no_constrained,
        task_file=Path(args.task),
    )
    s = trainer.train(task, a)
    path, _ = report.write(out)
    lo, hi = s["ci95"]
    print(
        f"\nVERDICT: {s['verdict']}  held-out {s['base']:.3f} -> {s['tuned']:.3f} "
        f"({s['diff']:+.3f}, 95% [{lo:+.3f}, {hi:+.3f}], n={s['n']})"
    )
    for f in s["flags"]:
        print(f"flag: {f['flag']}: {f['detail']}")
    print(f"report: {path}")
    return 0


def cmd_eval(args) -> int:
    """Re-score a finished run from what it saved: the base model by id, the
    tuned model from the run's model/ directory, on the recorded held-out
    items. A row matches when every item is solved or not as the training
    run recorded it."""
    from rlsmith import engine, evaluate, runconfig
    from rlsmith.task import load_task, renderer

    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    if not (run / "task.py").exists() or not (run / "model").exists():
        print(f"{run} has no task.py or model/ (was it trained with --no-save?)")
        return 1
    task = load_task(run / "task.py")
    want = json.loads((run / "split.json").read_text())["heldout"]
    plan = engine.plan_devices(args.devices)
    out = run / "reeval.jsonl"
    out.unlink(missing_ok=True)
    recs = {}
    for name, model in (("base", cfg["model"]), ("tuned", str(run / "model"))):
        m = engine.load(model, plan, runconfig.train_args(cfg)["seed"], policy=False)
        wanted = set(want)
        held = [
            i for i in task.items("heldout", renderer(m.tokenizer)) if i.key in wanted
        ]
        if [i.key for i in held] != want:
            print("the task's held-out items differ from the run's split.json")
            return 1
        longest = max(
            len(x) for x in engine.encode(m.tokenizer, [i.prompt for i in held])
        )
        be = engine.backend(
            m.runner,
            task.stop,
            engine.pool_blocks(plan.kind, len(held), longest + task.max_tokens),
        )
        maskers = None
        if args.constrained and task.json_schema is not None:
            maskers = engine.Maskers(m.tokenizer, m.runner.eos_id)
        for suffix, mk in (("", None), (evaluate.CONSTRAINED, maskers)):
            if suffix and mk is None:
                continue
            r = evaluate.evaluate(
                task, held, be, m.tokenizer, 0, name + suffix, maskers=mk
            )
            with open(out, "a") as f:
                f.write(json.dumps(r.to_json()) + "\n")
            s = r.summary()
            print(f"{r.name}: {s['accuracy']:.3f} on {s['n']} held-out items")
            recs[r.name] = r
        del m, be
    v = evaluate.verdict(recs["base"], recs["tuned"])
    lo, hi = v["ci95"]
    print(
        f"VERDICT: {v['verdict']}  held-out {v['base']:.3f} -> {v['tuned']:.3f} "
        f"({v['diff']:+.3f}, 95% [{lo:+.3f}, {hi:+.3f}], n={v['n']})"
    )
    # item by item, against every row the training run recorded
    trained = {}
    for line in (run / "evals.jsonl").read_text().splitlines():
        e = json.loads(line)
        trained[e["name"]] = e
    diffs = evaluate.rescore_diffs(trained, recs)
    if not diffs:
        print(
            f"matches the training run's evaluation, item by item ({', '.join(recs)})"
        )
    else:
        for name, why in diffs.items():
            print(f"differs from the training run: {name}: {why}")
    return 0 if not diffs or not args.strict else 1


def cmd_report(args) -> int:
    from rlsmith import report

    path, v = report.write(Path(args.run))
    print(path.read_text())
    return 0 if v or not args.strict else 1


def _model_dir(target: str) -> str:
    p = Path(target)
    if (p / "model" / "config.json").exists():
        return str(p / "model")
    return target


def cmd_serve(args) -> int:
    from rlsmith import engine
    from rlsmith._vendor.nanoserve import serve

    model = _model_dir(args.target)
    if model == engine.TINY or (Path(model) / engine._TINY_MARK).exists():
        # The tiny smoke model has a byte tokenizer that transformers cannot
        # load, so the vendored server gets rlsmith's own tiny runner (the
        # one `train` and `eval` use) in place of its loader.
        plan = engine.plan_devices(args.device or "cpu")
        serve.ModelRunner = lambda *_, **__: (
            engine.load(model, plan, policy=False).runner
        )
    argv = ["--model", model, "--port", str(args.port)]
    argv += ["--host", args.host]
    if args.device:
        argv += ["--device", args.device]
    sys.argv = ["rlsmith serve", *argv]
    return serve.main() or 0


def cmd_export(args) -> int:
    import shutil

    src = Path(_model_dir(args.run))
    if not (src / "config.json").exists():
        print(f"no saved model under {args.run}")
        return 1
    dst = Path(args.dir)
    if dst.exists():
        print(f"{dst} exists; not overwriting")
        return 1
    shutil.copytree(src, dst)
    print(f"exported {src} -> {dst} (HF safetensors, fp16)")
    return 0


def cmd_examples(args) -> int:
    from rlsmith.examples import EXAMPLES

    for name, mod in EXAMPLES.items():
        print(f"{name:6s} {mod}  (rlsmith init <dir> --example {name})")
    print("measured results: see the README's results table")
    return 0


def _common(p, prompts: int) -> None:
    p.add_argument("task", help="a task file defining `task = rlsmith.Task(...)`")
    p.add_argument(
        "--model", default=None, help="HF id or path; 'tiny' for a smoke run"
    )
    p.add_argument("--prompts", type=int, default=prompts)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--devices", default="auto", help="auto | cuda:0,cuda:1 | cuda:0 | cpu"
    )


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="rlsmith",
        description="RL fine-tuning for small open models: check, train, report, serve.",
    )
    from rlsmith import __version__

    ap.add_argument("--version", action="version", version=f"rlsmith {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("init", help="scaffold a task from an example")
    p.add_argument("dir")
    p.add_argument("--example", default="json", choices=["json", "math", "code"])
    p.set_defaults(fn=cmd_init)

    p = sub.add_parser("check", help="preflight: can RL work on this task?")
    _common(p, prompts=64)
    p.add_argument("--out", default=None, help="also write check.json here")
    p.set_defaults(fn=cmd_check)

    p = sub.add_parser("train", help="GRPO, then the held-out verdict")
    _common(p, prompts=32)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--minutes", type=float, default=0.0, help="wall budget (0 = none)")
    p.add_argument("--lr", type=float, default=3e-6)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--micro", type=int, default=4)
    p.add_argument("--eval-limit", type=int, default=0)
    p.add_argument("--out", default=None)
    p.add_argument("--no-save", action="store_true")
    p.add_argument(
        "--no-constrained",
        action="store_true",
        help="skip the constrained-decoding rows of a JSON task",
    )
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser(
        "eval", help="re-score a run's saved model on its held-out items"
    )
    p.add_argument("run")
    p.add_argument("--constrained", action="store_true")
    p.add_argument("--devices", default="auto")
    p.add_argument("--strict", action="store_true", help="exit 1 on a mismatch")
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("report", help="write report.md for a run")
    p.add_argument("run")
    p.add_argument("--strict", action="store_true", help="exit 1 if no verdict")
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("serve", help="OpenAI-compatible server (nanoserve)")
    p.add_argument("target", help="a run directory or a model id/path")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--device", default=None)
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("export", help="copy a run's model (HF safetensors)")
    p.add_argument("run")
    p.add_argument("dir")
    p.set_defaults(fn=cmd_export)

    p = sub.add_parser("examples", help="list the bundled examples")
    p.set_defaults(fn=cmd_examples)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
