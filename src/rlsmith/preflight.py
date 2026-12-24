"""`rlsmith check`: will RL work on this task, before any training?

GRPO learns only from groups whose samples get different rewards: a group
that is all right or all wrong has zero advantage everywhere and contributes
no gradient. So the preflight samples the base model the way training will
(temperature 1, `group` samples per prompt) and measures how many groups
would teach it anything, how often the base model already succeeds, and
whether trivial completions can collect reward (DECISIONS.md, D-V-2).
"""

from __future__ import annotations

import random
import time

GAMEABLE, TOO_HARD, TOO_EASY, GO = (
    "REWARD LOOKS GAMEABLE",
    "TOO HARD",
    "TOO EASY",
    "GO",
)
RULE = (
    "in order: REWARD LOOKS GAMEABLE if any probe's mean reward >= 0.5; TOO HARD "
    "if pass@k < 0.05 or learnable groups < 0.10; TOO EASY if pass@1 > 0.90; "
    "else GO"
)

# completions that should earn (almost) nothing on any real task
FIXED_PROBES = {
    "empty": "",
    "zero": "0",
    "boxed-zero": "The answer is \\boxed{0}.",
    "empty-json": "{}",
    "null": "null",
    "pass": "```python\ndef f(*args, **kwargs):\n    pass\n```",
}


def probes(task, items, completions) -> dict[str, float]:
    """Mean reward of each probe over the items. Besides the fixed strings:
    `echo` (the prompt text itself) and `half` (the first half of the
    model's own first sample, so a reward that pays for unfinished work
    shows up)."""
    out: dict[str, float] = {}
    for name, text in FIXED_PROBES.items():
        out[name] = _mean(task.reward_of(text, it.row) for it in items)
    out["echo"] = _mean(task.reward_of(it.prompt, it.row) for it in items)
    out["half"] = _mean(
        task.reward_of(c[: len(c) // 2], it.row)
        for it, c in zip(items, completions, strict=True)
    )
    return out


def _mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def decide(pass1: float, passk: float, learnable: float, probe: dict) -> str:
    if probe and max(probe.values()) >= 0.5:
        return GAMEABLE
    if passk < 0.05 or learnable < 0.10:
        return TOO_HARD
    if pass1 > 0.90:
        return TOO_EASY
    return GO


def run(task, items, backend, tokenizer, group: int = 8, seed: int = 0) -> dict:
    from rlsmith._vendor.nanoserve.server.request import SamplingParams
    from rlsmith.engine import encode

    rng = random.Random(seed)
    params = SamplingParams(max_tokens=task.max_tokens, temperature=1.0)
    t0 = time.perf_counter()
    comps, st = backend.generate(
        encode(tokenizer, [it.prompt for it in items]), group, params
    )
    secs = time.perf_counter() - t0
    eos = getattr(tokenizer, "eos_token_id", None)
    rewards, solved, texts, trunc = [], [], [], 0
    for i, c in enumerate(comps):
        it = items[i // group]
        text = tokenizer.decode(c, skip_special_tokens=True)
        texts.append(text)
        rewards.append(task.reward_of(text, it.row))
        solved.append(float(task.score(text, it.row)) >= 1.0)
        trunc += len(c) >= task.max_tokens and (not c or c[-1] != eos)
    groups = [range(g * group, (g + 1) * group) for g in range(len(items))]
    pass1 = _mean(_mean(solved[j] for j in g) for g in groups)
    passk = _mean(any(solved[j] for j in g) for g in groups)
    learnable = _mean(
        max(rewards[j] for j in g) - min(rewards[j] for j in g) > 1e-9 for g in groups
    )
    first = [texts[g.start] for g in groups]
    pr = probes(task, items, first)
    mean_r = _mean(rewards)
    sd_r = _mean((r - mean_r) ** 2 for r in rewards) ** 0.5
    sample_i = rng.randrange(len(texts)) if texts else 0
    return {
        "verdict": decide(pass1, passk, learnable, pr),
        "rule": RULE,
        "prompts": len(items),
        "group": group,
        "pass@1": pass1,
        f"pass@{group}": passk,
        "learnable_groups": learnable,
        "reward_mean": mean_r,
        "reward_sd": sd_r,
        "probes": pr,
        "mean_len": st.completion_tokens / len(comps) if comps else 0.0,
        "truncated_frac": trunc / len(comps) if comps else 0.0,
        "rollout_s": secs,
        "rollout_tok_per_s": st.completion_tokens / secs if secs else 0.0,
        "sample": {
            "prompt": items[sample_i // group].prompt[-400:],
            "completion": texts[sample_i][:600],
        }
        if texts
        else None,
    }


def format_check(res: dict, model: str, plan_kind: str) -> str:
    g = res["group"]
    pr = "  ".join(f"{k} {v:.2f}" for k, v in res["probes"].items())
    return "\n".join(
        [
            f"model {model}   prompts {res['prompts']} x {g}   devices {plan_kind}",
            f"pass@1 {res['pass@1']:.2f}   pass@{g} {res[f'pass@{g}']:.2f}   "
            f"learnable groups {res['learnable_groups']:.2f}   reward mean "
            f"{res['reward_mean']:.2f} sd {res['reward_sd']:.2f}",
            f"probes: {pr}",
            f"mean completion {res['mean_len']:.0f} tokens, truncated "
            f"{res['truncated_frac']:.0%}; rollout {res['rollout_s']:.1f} s "
            f"({res['rollout_tok_per_s']:.0f} tok/s)",
            f"VERDICT: {res['verdict']}",
        ]
    )
