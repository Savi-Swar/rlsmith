"""preflight.py number by number, on a scripted backend: what each figure of
`rlsmith check` is computed from, the verdict's thresholds, and the printed
text. Written from the survivors of the mutation sweep (docs/mutation.md)."""

from __future__ import annotations

import random
import statistics
from types import SimpleNamespace

import pytest

import rlsmith as rs
from rlsmith import preflight
from rlsmith._tiny import EOS, ByteTokenizer
from rlsmith.task import Item


def toks(text: str, eos: bool = True) -> list[int]:
    return list(text.encode()) + ([EOS] if eos else [])


class Scripted:
    def __init__(self, comps, tokens=0):
        self.comps, self.tokens, self.calls = comps, tokens, []

    def generate(self, prompts, group, params):
        self.calls.append((prompts, group, params))
        return self.comps, SimpleNamespace(completion_tokens=self.tokens)


class Clock:
    """perf_counter that moves `step` seconds per reading."""

    def __init__(self, step):
        self.now, self.step = 100.0, step

    def perf_counter(self):
        self.now += self.step
        return self.now


REWARD = {"good": 0.9, "fine": 0.6, "half": 0.3}


def the_task(max_tokens=5, metric=None):
    return rs.Task(
        name="t",
        data=[{"q": "x"}],
        prompt=lambda r: r["q"],
        reward=lambda c, row: REWARD.get(c, 0.0),
        metric=metric or (lambda c, row: 1.0 if c == "good" else 0.5),
        max_tokens=max_tokens,
    )


def items(n):
    return [Item(f"prompt {i}", {"q": f"prompt {i}"}, f"key{i}") for i in range(n)]


# three prompts, four samples each
TEXTS = [
    *["good", "good", "fine", "nope"],  # two solved; rewards differ: learnable
    *["nope", "nope", "nope", "nope"],  # all wrong: nothing to learn from
    *["good", "good", "good", "good"],  # all right: nothing to learn from
]


def run(monkeypatch, comps, n=3, group=4, step=2.0, tokens=30, seed=0, **kw):
    monkeypatch.setattr(preflight, "time", Clock(step))
    backend = Scripted(comps, tokens)
    task = the_task(**kw)
    res = preflight.run(
        task, items(n), backend, ByteTokenizer(), group=group, seed=seed
    )
    return res, backend


def test_every_figure_of_a_check(monkeypatch):
    res, backend = run(monkeypatch, [toks(t) for t in TEXTS])
    rewards = [REWARD.get(t, 0.0) for t in TEXTS]
    assert res == {
        "verdict": "GO",
        "rule": preflight.RULE,
        "prompts": 3,
        "group": 4,
        "pass@1": pytest.approx((0.5 + 0.0 + 1.0) / 3),  # mean share solved
        "pass@4": pytest.approx(2 / 3),  # prompts with any sample solved
        "learnable_groups": pytest.approx(1 / 3),
        "reward_mean": pytest.approx(statistics.fmean(rewards)),
        "reward_sd": pytest.approx(statistics.pstdev(rewards)),
        "probes": {
            "empty": 0.0,
            "zero": 0.0,
            "boxed-zero": 0.0,
            "empty-json": 0.0,
            "null": 0.0,
            "pass": 0.0,
            "echo": 0.0,
            "half": 0.0,
        },
        "mean_len": 2.5,  # 30 tokens over 12 completions
        "truncated_frac": 0.0,
        "rollout_s": 2.0,
        "rollout_tok_per_s": 15.0,
        "sample": {
            "prompt": f"prompt {random.Random(0).randrange(12) // 4}",
            "completion": TEXTS[random.Random(0).randrange(12)],
        },
    }
    assert res["reward_mean"] != res["reward_sd"]
    # asked for the way training samples: every prompt once, `group` samples,
    # temperature 1, the task's token budget
    ((prompts, group, params),) = backend.calls
    assert prompts == [list(f"prompt {i}".encode()) for i in range(3)]
    assert (group, params.temperature, params.max_tokens) == (4, 1.0, 5)


def test_the_defaults_are_eight_samples_and_seed_zero(monkeypatch):
    monkeypatch.setattr(preflight, "time", Clock(1.0))
    comps = [toks(f"c{i}") for i in range(16)]
    backend = Scripted(comps)
    res = preflight.run(the_task(), items(2), backend, ByteTokenizer())
    assert res["group"] == 8 and "pass@8" in res and backend.calls[0][1] == 8
    i = random.Random(0).randrange(16)
    assert res["sample"] == {"prompt": f"prompt {i // 8}", "completion": f"c{i}"}


def test_the_sample_follows_the_seed_and_is_cut_to_size(monkeypatch):
    long = [toks("p" * 700 + str(i)) for i in range(12)]
    for seed in (1, 2, 5):
        res, _ = run(monkeypatch, long, seed=seed, max_tokens=900)
        i = random.Random(seed).randrange(12)
        assert res["sample"]["prompt"] == f"prompt {i // 4}"
        assert res["sample"]["completion"] == "p" * 600
    seen = {
        run(monkeypatch, [toks(f"c{i}") for i in range(12)], seed=s)[0]["sample"][
            "completion"
        ]
        for s in range(8)
    }
    assert len(seen) > 2


def test_a_long_prompt_is_shown_by_its_last_400_characters(monkeypatch):
    monkeypatch.setattr(preflight, "time", Clock(1.0))
    it = Item("a" * 300 + "b" * 400, {"q": "x"}, "k")
    res = preflight.run(the_task(), [it], Scripted([toks("c")] * 2), ByteTokenizer(), 2)
    assert res["sample"]["prompt"] == "b" * 400


def test_solved_means_a_metric_of_one_or_more(monkeypatch):
    marks = {"a": 1.0, "b": 0.99, "c": 2.0, "d": 0.0}
    comps = [toks(t) for t in "abcd"]
    res, _ = run(monkeypatch, comps, n=4, group=1, metric=lambda c, r: marks[c])
    assert res["pass@1"] == 0.5  # 1.0 and 2.0 are solved; 0.99 is not
    assert res["learnable_groups"] == 0.0  # one sample per prompt: no spread


def test_a_group_is_learnable_only_above_a_reward_spread_of_1e_9(monkeypatch):
    monkeypatch.setitem(REWARD, "tiny", 1e-9)
    monkeypatch.setitem(REWARD, "more", 3e-9)
    comps = [toks(t) for t in ["tiny", "nope", "more", "nope"]]
    res, _ = run(monkeypatch, comps, n=2, group=2)
    assert res["learnable_groups"] == 0.5  # 1e-9 is not above the line; 3e-9 is


def test_truncated_counts_completions_that_fill_the_budget_without_stopping(
    monkeypatch,
):
    comps = [
        toks("abcde", eos=False),  # 5 of 5 tokens, no stop: truncated
        toks("abcdef", eos=False),  # past the budget: truncated
        toks("abcd"),  # 5 tokens, the last one the stop: not truncated
        toks("abcd", eos=False),  # under the budget: not truncated
        toks("ab"),
        toks("abcde", eos=False),
    ]
    res, _ = run(monkeypatch, comps, n=3, group=2, tokens=27)
    assert res["truncated_frac"] == 0.5
    assert res["mean_len"] == 4.5


def test_an_empty_completion_under_a_zero_budget_is_truncated(monkeypatch):
    res, _ = run(monkeypatch, [[], []], n=1, group=2, max_tokens=0)
    assert res["truncated_frac"] == 1.0


def test_completions_are_decoded_without_special_tokens(monkeypatch):
    class Marking(ByteTokenizer):
        def decode(self, ids, skip_special_tokens=False):
            text = super().decode(ids)
            return text if skip_special_tokens else text + "<eos>"

    monkeypatch.setattr(preflight, "time", Clock(1.0))
    res = preflight.run(
        the_task(), items(1), Scripted([toks("good")] * 2), Marking(), 2
    )
    assert res["pass@1"] == 1.0 and res["sample"]["completion"] == "good"


def test_no_items_is_all_zeros_and_too_hard(monkeypatch):
    res, _ = run(monkeypatch, [], n=0, tokens=0)
    assert res["verdict"] == "TOO HARD" and res["sample"] is None
    for k in ("pass@1", "pass@4", "learnable_groups", "reward_mean", "reward_sd"):
        assert res[k] == 0.0, k
    assert (res["mean_len"], res["truncated_frac"], res["prompts"]) == (0.0, 0.0, 0)
    assert set(res["probes"].values()) == {0.0} and len(res["probes"]) == 8


def test_a_rollout_that_took_no_time_has_no_rate(monkeypatch):
    res, _ = run(monkeypatch, [toks(t) for t in TEXTS], step=0.0)
    assert res["rollout_s"] == 0.0 and res["rollout_tok_per_s"] == 0.0


# -- the probes ----------------------------------------------------------------------


def test_each_probe_is_the_mean_reward_of_its_text_over_the_items():
    seen = []

    def by_length(completion, row):
        seen.append((completion, row["q"]))
        return len(completion) / 100

    task = rs.Task(name="t", data=[], prompt=lambda r: r["q"], reward=by_length)
    its = [Item("p" * 10, {"q": "r0"}, "k0"), Item("p" * 30, {"q": "r1"}, "k1")]
    got = preflight.probes(task, its, ["abcdef", "abcdefghijkl"])
    want = {k: len(v) / 100 for k, v in preflight.FIXED_PROBES.items()}
    want["echo"] = 0.2  # the prompt itself: (10 + 30) / 2 characters
    want["half"] = 0.045  # the first half of each first sample: (3 + 6) / 2
    assert got == pytest.approx(want)
    assert list(got) == [*preflight.FIXED_PROBES, "echo", "half"]
    assert ("abc", "r0") in seen and ("abcdef", "r1") in seen  # the first halves
    assert ("p" * 30, "r1") in seen and ("", "r0") in seen
    assert len(seen) == 2 * 8


def test_the_fixed_probes():
    assert preflight.FIXED_PROBES == {
        "empty": "",
        "zero": "0",
        "boxed-zero": "The answer is \\boxed{0}.",
        "empty-json": "{}",
        "null": "null",
        "pass": "```python\ndef f(*args, **kwargs):\n    pass\n```",
    }


def test_probes_need_one_first_sample_per_item():
    task = the_task()
    with pytest.raises(ValueError):
        preflight.probes(task, items(2), ["only one"])


def test_a_paying_probe_makes_the_check_gameable(monkeypatch):
    monkeypatch.setitem(REWARD, "{}", 0.5)
    res, _ = run(monkeypatch, [toks(t) for t in TEXTS])
    assert res["probes"]["empty-json"] == 0.5 and res["probes"]["null"] == 0.0
    assert res["verdict"] == "REWARD LOOKS GAMEABLE"


def test_a_reward_that_pays_for_half_an_answer_shows_in_the_half_probe(monkeypatch):
    # the first sample of each prompt is "goodgood"; its first half earns 0.9
    comps = [toks(t) for t in ["goodgood", "x", "goodgood", "y", "fine", "z"]]
    res, _ = run(monkeypatch, comps, n=3, group=2, max_tokens=20)
    assert res["probes"]["half"] == pytest.approx(0.6)  # 0.9, 0.9, and "fi": 0


# -- the verdict ---------------------------------------------------------------------


def test_the_verdict_names_and_rule():
    assert (preflight.GAMEABLE, preflight.TOO_HARD, preflight.TOO_EASY) == (
        "REWARD LOOKS GAMEABLE",
        "TOO HARD",
        "TOO EASY",
    )
    assert preflight.GO == "GO"


@pytest.mark.parametrize(
    "pass1, passk, learnable, probe, want",
    [
        (0.5, 0.5, 0.5, {}, "GO"),
        (0.5, 0.5, 0.5, {"a": 0.0, "b": 0.49}, "GO"),
        (0.5, 0.5, 0.5, {"a": 0.0, "b": 0.5}, "REWARD LOOKS GAMEABLE"),  # at the line
        (0.5, 0.5, 0.5, {"a": 0.9, "b": 0.0}, "REWARD LOOKS GAMEABLE"),  # any probe
        (0.0, 0.0, 0.0, {"a": 0.5}, "REWARD LOOKS GAMEABLE"),  # before TOO HARD
        (0.95, 0.95, 0.5, {"a": 0.5}, "REWARD LOOKS GAMEABLE"),  # before TOO EASY
        (0.5, 0.05, 0.5, {}, "GO"),  # pass@k at the line
        (0.5, 0.049, 0.5, {}, "TOO HARD"),
        (0.5, 0.5, 0.10, {}, "GO"),  # learnable groups at the line
        (0.5, 0.5, 0.099, {}, "TOO HARD"),
        (0.95, 0.049, 0.5, {}, "TOO HARD"),  # before TOO EASY
        (0.95, 0.95, 0.099, {}, "TOO HARD"),
        (0.90, 0.95, 0.5, {}, "GO"),  # pass@1 at the line
        (0.91, 0.95, 0.5, {}, "TOO EASY"),
    ],
)
def test_decide(pass1, passk, learnable, probe, want):
    assert preflight.decide(pass1, passk, learnable, probe) == want


# -- the printed check ---------------------------------------------------------------


def test_the_printed_check():
    res = {
        "verdict": "GO",
        "prompts": 64,
        "group": 8,
        "pass@1": 0.125,
        "pass@8": 0.456,
        "learnable_groups": 0.333,
        "reward_mean": 0.211,
        "reward_sd": 0.107,
        "probes": {"empty": 0.0, "echo": 0.251, "half": 0.049},
        "mean_len": 41.6,
        "truncated_frac": 0.031,
        "rollout_s": 12.34,
        "rollout_tok_per_s": 1234.56,
    }
    assert preflight.format_check(res, "some/model", "two-gpu") == (
        "model some/model   prompts 64 x 8   devices two-gpu\n"
        "pass@1 0.12   pass@8 0.46   learnable groups 0.33   "
        "reward mean 0.21 sd 0.11\n"
        "probes: empty 0.00  echo 0.25  half 0.05\n"
        "mean completion 42 tokens, truncated 3%; rollout 12.3 s (1235 tok/s)\n"
        "VERDICT: GO"
    )
