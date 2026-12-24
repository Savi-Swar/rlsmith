"""`rlsmith report`: the run directory as report.md (text tables only)."""

from __future__ import annotations

import json
from pathlib import Path

from rlsmith import evaluate


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def _rec(d: dict) -> evaluate.EvalRecord:
    d = {k: v for k, v in d.items() if k != "summary"}
    return evaluate.EvalRecord(**d)


def build(run: Path) -> tuple[str, dict]:
    run = Path(run)
    cfg = json.loads((run / "config.json").read_text())
    evals = [_rec(e) for e in _jsonl(run / "evals.jsonl")]
    steps = _jsonl(run / "steps.jsonl")
    base = next((e for e in evals if e.name == "base"), None)
    tuned = next((e for e in reversed(evals) if e.name == "tuned"), None)
    lines = [f"# rlsmith run: {cfg['task']} on {cfg['model']}", ""]
    v: dict = {}
    if base is None:
        lines.append("No base evaluation recorded.")
        return "\n".join(lines) + "\n", v
    if tuned is None:
        lines += [
            "**Run incomplete:** no tuned evaluation (killed or still running).",
            "",
        ]
    else:
        v = evaluate.verdict(base, tuned)
        fl = evaluate.flags(base, tuned, steps, v)
        lo, hi = v["ci95"]
        lines += [
            f"## Verdict: {v['verdict']}",
            "",
            f"Held-out metric {v['base']:.3f} -> {v['tuned']:.3f} on {v['n']} items: "
            f"{v['diff']:+.3f}, 95% interval [{lo:+.3f}, {hi:+.3f}].",
            "",
            f"Rule: {v['rule']}.",
            "",
            "### Flags",
            "",
        ]
        lines += [f"- **{f['flag']}**: {f['detail']}" for f in fl] or ["- none"]
        v = {**v, "flags": fl}
        lines.append("")
    lines += [
        "## Held-out evaluations",
        "",
        "| step | model | solved | 95% CI | reward | mean len | truncated |",
        "|---:|---|---:|---|---:|---:|---:|",
    ]
    for e in evals:
        s = e.summary()
        lines.append(
            f"| {s['step']} | {s['name']} | {s['accuracy']:.3f} | "
            f"[{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}] | {s['reward_mean']:.3f} | "
            f"{s['mean_len']:.0f} | {s['truncated_frac']:.0%} |"
        )
    cs = evaluate.constrained_summary({e.name: e for e in evals})
    if cs:

        def row(label: str, c: dict) -> str:
            lo, hi = c["ci95"]
            return f"| {label} | {c['diff']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |"

        lines += [
            "",
            "## Constrained decoding",
            "",
            "Schema-constrained decoding forces valid JSON with no training. "
            "These paired differences separate what it gives for free from "
            "what training adds.",
            "",
            "| comparison | diff | 95% CI |",
            "|---|---:|---|",
            row("constrained base - base", cs["constrained_alone"]),
            row("tuned - constrained base", cs["tuned_vs_constrained_base"]),
            row(
                "tuned constrained - constrained base",
                cs["tuned_constrained_vs_constrained_base"],
            ),
        ]
    else:
        summary = run / "summary.json"
        err = (
            json.loads(summary.read_text()).get("constrained_error")
            if summary.exists()
            else None
        )
        if err:
            lines += [
                "",
                "## Constrained decoding",
                "",
                "Not reported: a constrained row left its schema, which is a bug "
                "in the decoder's mask and not a result. The verdict above does "
                "not use these rows.",
                "",
            ]
            lines += [f"- {e}" for e in err]
    if steps:
        lines += ["", "## Training", ""]
        lines += [
            "| steps | reward | solved | mean len | groups learning | s/step |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        k = max(1, len(steps) // 10)
        for i in range(0, len(steps), k):
            w = steps[i : i + k]
            n = len(w)
            lines.append(
                f"| {w[0]['step']}-{w[-1]['step']} | "
                f"{sum(x['reward_mean'] for x in w) / n:.3f} | "
                f"{sum(x['accuracy'] for x in w) / n:.3f} | "
                f"{sum(x['completion_len_mean'] for x in w) / n:.0f} | "
                f"{sum(x['groups_learning'] for x in w) / n:.1f} | "
                f"{sum(x['step_s'] for x in w) / n:.1f} |"
            )
        lines += ["", f"{len(steps)} steps in {steps[-1]['wall_s'] / 60:.1f} min."]
    check = run / "check.json"
    if check.exists():
        c = json.loads(check.read_text())
        lines += [
            "",
            "## Preflight",
            "",
            f"Verdict {c['verdict']}; "
            + ", ".join(
                f"{k} {c[k]:.2f}" for k in ("pass@1", "learnable_groups", "reward_mean")
            )
            + ".",
        ]
    samples = _jsonl(run / "samples.jsonl")
    changed = [s for s in samples if s["base_metric"] != s["tuned_metric"]][:3]
    if changed:
        lines += ["", "## Samples where the score changed", ""]
        for s in changed:
            lines += [
                f"**base {s['base_metric']:.2f} -> tuned {s['tuned_metric']:.2f}**",
                "",
                "```text",
                f"base:  {s['base'][:400]}",
                f"tuned: {s['tuned'][:400]}",
                "```",
                "",
            ]
    lines += [
        "",
        "## Run",
        "",
        f"rlsmith {cfg['rlsmith']}, nanoserve {cfg['nanoserve_sha'][:12]}, "
        f"model revision {cfg.get('model_revision')}, devices {cfg['devices']['kind']}, "
        f"{cfg['train_items']} train / {cfg['heldout_items']} held-out items.",
    ]
    return "\n".join(lines) + "\n", v


def write(run: Path) -> tuple[Path, dict]:
    text, v = build(run)
    path = Path(run) / "report.md"
    path.write_text(text)
    return path, v
