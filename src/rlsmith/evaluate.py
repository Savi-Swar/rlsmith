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


def evaluate(task, items, backend, tokenizer, step: int, name: str, keep: int = 50):
    """Greedy completions for every item, scored by the task's metric and
    reward. An item is solved when its metric is 1 or more: partial credit
    is recorded in `metric` but does not count toward the verdict."""
    from rlsmith._vendor.nanoserve.server.request import SamplingParams
    from rlsmith.engine import encode

    params = SamplingParams(max_tokens=task.max_tokens, temperature=0.0)
    t0 = time.perf_counter()
    comps, _ = backend.generate(
        encode(tokenizer, [it.prompt for it in items]), 1, params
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
