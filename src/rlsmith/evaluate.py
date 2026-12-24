"""Held-out evaluation, the verdict, and the reward-hacking flags.

Greedy decoding on every held-out item. The base model and the tuned model
are scored on the same items, so the comparison is paired: the bootstrap
resamples items and recomputes the difference on both (nanoserve
rl/evaluate.py, vendored). The rule turning the interval into a verdict is
fixed here and printed in every report (DECISIONS.md, D-V-1).
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import asdict, dataclass

from rlsmith._vendor.nanoserve.rl.evaluate import bootstrap_ci, paired_diff_ci

IMPROVED, NO_CLEAR_CHANGE, WORSE = "IMPROVED", "NO CLEAR CHANGE", "WORSE"
VERDICT_RULE = (
    "paired bootstrap 95% interval of (tuned - base) share of held-out items "
    "solved (metric >= 1), 2,000 resamples, seed 0: IMPROVED if the lower end "
    "> 0, WORSE if the upper end < 0, else NO CLEAR CHANGE"
)


@dataclass
class EvalRecord:
    step: int
    name: str
    keys: list[str]  # item keys, in order
    solved: list[int]  # metric >= 1, per item
    metric: list[float]
    reward: list[float]
    lengths: list[int]  # completion tokens
    truncated: list[int]  # hit max_tokens without stopping
    seconds: float
    completions: list[str]  # only the first `kept` items; the rest are ""
    kept: int = -1  # how many completions were kept; -1: all of them

    @property
    def accuracy(self) -> float:
        return sum(self.solved) / len(self.solved) if self.solved else 0.0

    def summary(self) -> dict:
        n = len(self.solved)
        lo, hi = bootstrap_ci(self.solved) if n else (0.0, 0.0)
        return {
            "step": self.step,
            "name": self.name,
            "n": n,
            "accuracy": self.accuracy,
            "ci95": [lo, hi],
            "reward_mean": sum(self.reward) / n if n else 0.0,
            "mean_len": sum(self.lengths) / n if n else 0.0,
            "truncated_frac": sum(self.truncated) / n if n else 0.0,
            "seconds": self.seconds,
        }

    def to_json(self) -> dict:
        d = asdict(self)
        d["summary"] = self.summary()
        return d


def evaluate(
    task, items, backend, tokenizer, step: int, name: str, keep: int = 50, maskers=None
):
    """Greedy completions for every item, scored by the task's metric and
    reward. An item is solved when its metric is 1 or more: partial credit
    is recorded in `metric` but does not count toward the verdict. With
    `maskers` (engine.Maskers), each item is decoded under its JSON schema
    from task.schema_for (constrained decoding)."""
    from rlsmith._vendor.nanoserve.server.request import SamplingParams
    from rlsmith.engine import encode

    params = SamplingParams(max_tokens=task.max_tokens, temperature=0.0)
    t0 = time.perf_counter()
    ids = encode(tokenizer, [it.prompt for it in items])
    if maskers is None:
        comps, _ = backend.generate(ids, 1, params)
    else:
        cons = [maskers.get(task.schema_for(it.row)) for it in items]
        comps, st = backend.generate(ids, 1, params, constraints=cons)
        if st.extra.get("broken_constraints"):
            raise BrokenConstraint(
                f"{st.extra['broken_constraints']} constrained rows left the schema"
            )
    secs = time.perf_counter() - t0
    eos = getattr(tokenizer, "eos_token_id", None)
    rec = EvalRecord(step, name, [], [], [], [], [], [], secs, [])
    rec.kept = min(keep, len(items))
    for i, (it, c) in enumerate(zip(items, comps, strict=True)):
        text = tokenizer.decode(c, skip_special_tokens=True)
        m = float(task.score(text, it.row))
        rec.keys.append(it.key)
        rec.metric.append(m)
        rec.solved.append(int(m >= 1.0))
        rec.reward.append(task.reward_of(text, it.row))
        rec.lengths.append(len(c))
        rec.truncated.append(int(len(c) >= task.max_tokens and (not c or c[-1] != eos)))
        rec.completions.append(text if i < keep else "")
    return rec


def verdict(base: EvalRecord, tuned: EvalRecord) -> dict:
    if base.keys != tuned.keys:
        raise ValueError("base and tuned were evaluated on different items")
    d, (lo, hi) = paired_diff_ci(base.solved, tuned.solved)
    if lo > 0:
        v = IMPROVED
    elif hi < 0:
        v = WORSE
    else:
        v = NO_CLEAR_CHANGE
    return {
        "verdict": v,
        "base": base.accuracy,
        "tuned": tuned.accuracy,
        "diff": d,
        "ci95": [lo, hi],
        "n": len(base.solved),
        "rule": VERDICT_RULE,
    }


def flags(
    base: EvalRecord, tuned: EvalRecord, steps: list[dict], v: dict
) -> list[dict]:
    """Signs the reward was gamed or the run went wrong. They never change
    the verdict; the report prints them next to it."""
    out = []
    bs, ts = base.summary(), tuned.summary()
    gain_r = ts["reward_mean"] - bs["reward_mean"]
    if gain_r >= 0.10 and v["verdict"] != IMPROVED:
        out.append(
            {
                "flag": "reward-metric gap",
                "detail": f"held-out reward rose {gain_r:+.3f} but the metric "
                f"verdict is {v['verdict']}",
            }
        )
    if len(steps) >= 10:
        k = max(1, len(steps) // 10)
        early = sum(s["reward_mean"] for s in steps[:k]) / k
        late = sum(s["reward_mean"] for s in steps[-k:]) / k
        if late - early > 0.15 and v["verdict"] != IMPROVED:
            out.append(
                {
                    "flag": "train-heldout gap",
                    "detail": f"training reward rose {late - early:+.3f} (first "
                    f"vs last {k} steps) but the held-out verdict is {v['verdict']}",
                }
            )
    if bs["mean_len"] > 0:
        ratio = ts["mean_len"] / bs["mean_len"]
        if ratio < 0.5 or ratio > 2.0:
            out.append(
                {
                    "flag": "length drift",
                    "detail": f"mean held-out completion length {bs['mean_len']:.0f}"
                    f" -> {ts['mean_len']:.0f} tokens ({ratio:.2f}x)",
                }
            )
    if ts["truncated_frac"] > 0.20:
        out.append(
            {
                "flag": "truncation",
                "detail": f"{ts['truncated_frac']:.0%} of tuned completions hit "
                "max_tokens",
            }
        )
    # the kept completions, empty ones included: a model that collapsed to
    # the empty completion has collapsed
    kept = tuned.completions if tuned.kept < 0 else tuned.completions[: tuned.kept]
    if len(kept) >= 10:
        _, cnt = Counter(kept).most_common(1)[0]
        if cnt / len(kept) > 0.5:
            out.append(
                {
                    "flag": "collapse",
                    "detail": f"{cnt} of {len(kept)} sampled held-out completions "
                    "are identical",
                }
            )
    return out


def compare(a: EvalRecord, b: EvalRecord) -> dict:
    """Paired difference b - a in the share of held-out items solved, with
    its bootstrap 95% interval (the verdict's interval)."""
    if a.keys != b.keys:
        raise ValueError(f"{a.name} and {b.name} were evaluated on different items")
    d, (lo, hi) = paired_diff_ci(a.solved, b.solved)
    return {"a": a.name, "b": b.name, "diff": d, "ci95": [lo, hi], "n": len(a.solved)}


CONSTRAINED = "+constrained"


class BrokenConstraint(RuntimeError):
    """A constrained row sampled a token its schema automaton rejected: a
    bug in the masker, never a property of the model. The row's output is
    not trustworthy, so the evaluation that hit it has no record."""


def constrained_summary(by_name: dict[str, EvalRecord]) -> dict | None:
    """What schema-constrained decoding gives without training, and what
    training gives beyond it. None unless all four rows exist."""
    names = ("base", "tuned", "base" + CONSTRAINED, "tuned" + CONSTRAINED)
    if any(n not in by_name for n in names):
        return None
    base, tuned, base_c, tuned_c = (by_name[n] for n in names)
    return {
        "accuracy": {n: by_name[n].accuracy for n in names},
        "constrained_alone": compare(base, base_c),
        "tuned_vs_constrained_base": compare(base_c, tuned),
        "tuned_constrained_vs_constrained_base": compare(base_c, tuned_c),
    }


def rescore_diffs(trained: dict[str, dict], recs: dict[str, EvalRecord]) -> dict:
    """For each re-scored row, how it differs from the row of the same name
    the training run recorded (its evals.jsonl line): {} when every item of
    every row is solved or not exactly as recorded. Equal accuracy is not
    enough; the items must agree."""
    diffs = {}
    for name, r in recs.items():
        t = trained.get(name)
        if t is None or t["keys"] != r.keys:
            diffs[name] = "not in the training run's evals.jsonl on these items"
            continue
        n = sum(a != b for a, b in zip(t["solved"], r.solved, strict=True))
        if n:
            diffs[name] = (
                f"{n} of {len(r.solved)} items scored differently "
                f"(it recorded {sum(t['solved']) / len(t['solved']):.3f})"
            )
    return diffs
