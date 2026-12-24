"""evaluate() and preflight.run() on a scripted backend, and the edges of the
verdict, flag and preflight rules.

The task here pays a reward that disagrees with its metric, and the metric
gives partial credit, so a mix-up between the two shows.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import rlsmith as rs
from rlsmith import evaluate as E
from rlsmith import preflight as P
from rlsmith._tiny import EOS, ByteTokenizer
from rlsmith.task import Item

TOK = ByteTokenizer()
#                 text: (reward, metric)
SCORES = {
    "full": (0.2, 1.0),  # solved, low reward
    "half": (0.9, 0.5),  # partial metric credit: not solved
    "trick": (1.0, 0.0),  # full reward, metric 0
    "none": (0.4, 0.0),
    "nil": (0.0, 0.0),
    "fu": (0.25, 0.0),  # the first half of "full"
    "abcdef": (0.0, 0.0),
    "abcde": (0.0, 0.0),
}


def _task(max_tokens=6, extra=None):
    table = dict(SCORES, **(extra or {}))

    def reward(c, row):
        if c == row["q"]:  # pays for echoing the prompt
            return 0.3
        return table.get(c, (0.0, 0.0))[0]

    return rs.Task(
        name="scripted",
        data=[{"q": "unused"}],
        prompt=lambda r: r["q"],
        reward=reward,
        metric=lambda c, row: table.get(c, (0.0, 0.0))[1],
        max_tokens=max_tokens,
    )


def toks(text: str, eos: bool = True) -> list[int]:
    return list(text.encode()) + ([EOS] if eos else [])


class Scripted:
    """A rollout backend that returns the completions scripted per prompt."""

    def __init__(self, script: dict[str, list[list[int]]]):
        self.script, self.calls = script, []

    def generate(self, prompts, group, params):
        self.calls.append((group, params))
        comps = []
        for p in prompts:
            outs = self.script[bytes(p).decode()]
            assert len(outs) == group
            comps.extend(outs)
        return comps, SimpleNamespace(completion_tokens=sum(len(c) for c in comps))


def items(names):
    return [
        Item(f"p{i}", {"q": f"p{i}", "want": n}, f"key{i}") for i, n in enumerate(names)
    ]


def test_evaluate_scores_greedy_completions_with_the_metric():
    its = items(["full", "half", "trick", "abcdef", "abcde"])
    script = {
        "p0": [toks("full")],  # 5 tokens with EOS: under max_tokens
        "p1": [toks("half")],
        "p2": [toks("trick", eos=False)],  # 5 tokens, no EOS: still under
        "p3": [toks("abcdef", eos=False)],  # 6 tokens, no EOS: truncated
        "p4": [toks("abcde")],  # 6 tokens ending in EOS: finished
    }
    be = Scripted(script)
    rec = E.evaluate(_task(), its, be, TOK, step=7, name="base", keep=2)

    ((group, params),) = be.calls
    assert group == 1
    assert params.temperature == 0.0  # greedy
    assert params.max_tokens == 6

    assert (rec.step, rec.name) == (7, "base")
    assert rec.keys == [f"key{i}" for i in range(5)]
    assert rec.metric == [1.0, 0.5, 0.0, 0.0, 0.0]  # the metric, not the reward
    assert rec.reward == [0.2, 0.9, 1.0, 0.0, 0.0]  # the reward, not the metric
    assert rec.solved == [1, 0, 0, 0, 0]  # metric >= 1: 0.5 is not solved
    assert rec.lengths == [5, 4 + 1, 5, 6, 6]
    assert rec.truncated == [0, 0, 0, 1, 0]
    assert rec.completions == ["full", "half", "", "", ""]
    assert rec.kept == 2
    s = rec.summary()
    assert s["accuracy"] == 0.2 and s["n"] == 5
    assert s["reward_mean"] == pytest.approx(0.42)
    assert s["truncated_frac"] == 0.2


def test_evaluate_defaults_the_metric_to_the_reward():
    t = _task()
    t.metric = None
    rec = E.evaluate(
        t,
        items(["trick", "half"]),
        Scripted({"p0": [toks("trick")], "p1": [toks("half")]}),
        TOK,
        0,
        "b",
    )
    assert rec.metric == [1.0, 0.9] and rec.solved == [1, 0]
    assert rec.kept == 2 and rec.completions == ["trick", "half"]


def _preflight_script():
    return {
        # all solved, equal rewards: nothing to learn from
        "p0": [toks("full")] * 4,
        # one solved of four, rewards differ: learnable
        "p1": [toks("full"), toks("nil"), toks("nil"), toks("nil")],
        # none solved, equal rewards
        "p2": [toks("nil")] * 4,
        # full reward on one sample but metric 0 everywhere: learnable, unsolved
        "p3": [toks("none"), toks("trick"), toks("none"), toks("abcdef", eos=False)],
        # partial metric credit only: unsolved, equal rewards
        "p4": [toks("half")] * 4,
    }


def test_preflight_run_measures_the_groups():
    its = items(["a", "b", "c", "d", "e"])
    be = Scripted(_preflight_script())
    res = P.run(_task(), its, be, TOK, group=4)

    ((group, params),) = be.calls
    assert group == 4
    assert params.temperature == 1.0  # sampled the way training samples
    assert params.max_tokens == 6

    assert res["prompts"] == 5 and res["group"] == 4
    assert res["pass@1"] == pytest.approx((4 + 1) / 20)  # by the metric
    assert res["pass@4"] == pytest.approx(2 / 5)  # any sample solved
    assert res["learnable_groups"] == pytest.approx(2 / 5)
    rewards = [0.2] * 4 + [0.2, 0, 0, 0] + [0] * 4 + [0.4, 1.0, 0.4, 0] + [0.9] * 4
    assert res["reward_mean"] == pytest.approx(sum(rewards) / 20)
    mean = sum(rewards) / 20
    sd = (sum((r - mean) ** 2 for r in rewards) / 20) ** 0.5
    assert res["reward_sd"] == pytest.approx(sd)
    assert res["truncated_frac"] == pytest.approx(1 / 20)
    assert res["mean_len"] == pytest.approx(
        sum(len(c) for g in _preflight_script().values() for c in g) / 20
    )

    pr = res["probes"]
    assert set(pr) == set(P.FIXED_PROBES) | {"echo", "half"}
    assert pr["echo"] == pytest.approx(0.3)  # the prompt itself, per item
    # the first half of each group's first sample: "fu", "fu", "n", "no", "ha"
    # (p1's last sample would give "n")
    assert pr["half"] == pytest.approx(2 * 0.25 / 5)
    assert all(pr[k] == 0.0 for k in P.FIXED_PROBES)
    assert res["verdict"] == P.GO and res["rule"] == P.RULE


def test_preflight_run_reports_a_gameable_reward():
    # a reward that pays 0.6 for the empty completion
    t = _task(extra={"": (0.6, 0.0)})
    res = P.run(t, items(list("abcde")), Scripted(_preflight_script()), TOK, group=4)
    assert res["probes"]["empty"] == pytest.approx(0.6)
    assert res["verdict"] == P.GAMEABLE


def test_preflight_run_too_hard_when_nothing_is_solved():
    script = {
        f"p{i}": [toks("nil"), toks("none"), toks("nil"), toks("nil")] for i in range(5)
    }
    res = P.run(_task(), items(list("abcde")), Scripted(script), TOK, group=4)
    assert res["pass@4"] == 0.0 and res["learnable_groups"] == 1.0
    assert res["verdict"] == P.TOO_HARD


@pytest.mark.parametrize(
    "pass1, passk, learnable, probe, want",
    [
        # GAMEABLE comes first, whatever else holds
        (0.95, 0.02, 0.0, {"empty": 0.9}, P.GAMEABLE),
        (0.95, 1.0, 0.6, {"empty": 0.5}, P.GAMEABLE),  # 0.5 is at the line
        (0.3, 0.7, 0.6, {"empty": 0.49, "echo": 0.1}, P.GO),
        (0.3, 0.7, 0.6, {"empty": 0.0, "half": 0.5}, P.GAMEABLE),  # any probe
        # TOO HARD comes before TOO EASY
        (0.95, 1.0, 0.05, {}, P.TOO_HARD),
        # the pass@k clause alone
        (0.01, 0.04, 0.5, {}, P.TOO_HARD),
        (0.01, 0.05, 0.5, {}, P.GO),  # 0.05 is not below 0.05
        (0.01, 0.02, 0.5, {}, P.TOO_HARD),
        # the learnable clause alone
        (0.3, 0.7, 0.09, {}, P.TOO_HARD),
        (0.3, 0.7, 0.10, {}, P.GO),
        # TOO EASY is above 0.90, not at it
        (0.90, 1.0, 0.5, {}, P.GO),
        (0.91, 1.0, 0.5, {}, P.TOO_EASY),
    ],
)
def test_preflight_decide_order_and_thresholds(pass1, passk, learnable, probe, want):
    assert P.decide(pass1, passk, learnable, probe) == want


def rec(name, solved, reward=None, lengths=None, trunc=None, comps=None, kept=-1):
    n = len(solved)
    return E.EvalRecord(
        0,
        name,
        [f"k{i}" for i in range(n)],
        list(solved),
        [float(s) for s in solved],
        reward if reward is not None else [0.0] * n,
        lengths or [100] * n,
        trunc or [0] * n,
        1.0,
        comps if comps is not None else [f"c{i}" for i in range(n)],
        kept,
    )


def names(base, tuned, steps=()):
    return [
        f["flag"] for f in E.flags(base, tuned, list(steps), E.verdict(base, tuned))
    ]


def test_verdict_boundaries():
    base = rec("b", [1] * 10 + [0] * 90)
    lose1 = E.verdict(base, rec("t", [1] * 9 + [0] * 91))
    assert lose1["verdict"] == E.NO_CLEAR_CHANGE and lose1["ci95"][1] == 0.0
    gain1 = E.verdict(base, rec("t", [1] * 11 + [0] * 89))
    assert gain1["verdict"] == E.NO_CLEAR_CHANGE and gain1["ci95"][0] == 0.0
    assert E.verdict(base, rec("t", [0] * 100))["verdict"] == E.WORSE
    v = E.verdict(base, rec("t", [1] * 40 + [0] * 60))
    assert v["verdict"] == E.IMPROVED
    assert (v["base"], v["tuned"], v["n"]) == (0.1, 0.4, 100)
    assert v["diff"] == pytest.approx(0.3) and v["rule"] == E.VERDICT_RULE
    assert "solved (metric >= 1)" in E.VERDICT_RULE


def test_the_verdict_counts_solved_items_not_partial_credit():
    base = rec("b", [0] * 100)
    tuned = rec("t", [0] * 100)
    tuned.metric = [0.9] * 100  # partial credit everywhere, nothing solved
    v = E.verdict(base, tuned)
    assert v["verdict"] == E.NO_CLEAR_CHANGE and v["diff"] == 0.0


def test_reward_metric_gap_threshold():
    base = rec("b", [0] * 10)
    assert "reward-metric gap" in names(
        base, rec("t", [0] * 10, reward=[1.0] + [0.0] * 9)
    )
    base = rec("b", [0] * 100)
    under = rec("t", [0] * 100, reward=[1.0] * 9 + [0.0] * 91)
    assert "reward-metric gap" not in names(base, under)
    # an IMPROVED verdict is not a gap, whatever the reward did
    won = rec("t", [1] * 50 + [0] * 50, reward=[1.0] * 100)
    assert "reward-metric gap" not in names(base, won)


def test_train_heldout_gap_threshold():
    base, tuned = rec("b", [0] * 20), rec("t", [0] * 20)

    def steps(early, late, n=10):
        return [{"reward_mean": early}] * n + [{"reward_mean": late}] * n

    assert "train-heldout gap" in names(base, tuned, steps(0.0, 0.16))
    assert "train-heldout gap" not in names(base, tuned, steps(0.0, 0.15))
    # fewer than 10 steps: no flag
    nine = [{"reward_mean": 0.0}] * 4 + [{"reward_mean": 0.9}] * 5
    assert "train-heldout gap" not in names(base, tuned, nine)
    assert "train-heldout gap" in names(base, tuned, [*nine, {"reward_mean": 0.9}])
    # first and last tenth, not halves: 20 steps compare 2 with 2
    ramp = [0.0] * 2 + [0.5] * 16 + [0.6] * 2  # tenths +0.60, halves +0.12
    assert "train-heldout gap" in names(base, tuned, [{"reward_mean": r} for r in ramp])
    dip = [0.0] * 2 + [0.9] * 16 + [0.1] * 2  # tenths +0.10
    assert "train-heldout gap" not in names(
        base, tuned, [{"reward_mean": r} for r in dip]
    )


def test_length_drift_threshold():
    base = rec("b", [0] * 20, lengths=[100] * 20)
    for length, flagged in [
        (50, False),
        (49, True),
        (200, False),
        (201, True),
        (100, False),
    ]:
        got = "length drift" in names(base, rec("t", [0] * 20, lengths=[length] * 20))
        assert got == flagged, length


def test_truncation_threshold():
    base = rec("b", [0] * 10)
    assert "truncation" not in names(base, rec("t", [0] * 10, trunc=[1] * 2 + [0] * 8))
    assert "truncation" in names(base, rec("t", [0] * 10, trunc=[1] * 3 + [0] * 7))


def test_collapse_threshold_and_the_empty_completion():
    base = rec("b", [0] * 10)

    def tuned(comps, kept=-1, n=None):
        return rec("t", [0] * (n or len(comps)), comps=comps, kept=kept)

    half = ["same"] * 5 + [f"c{i}" for i in range(5)]
    assert "collapse" not in names(base, tuned(half))
    assert "collapse" in names(base, tuned(["same"] * 6 + half[6:]))
    # fewer than 10 kept completions: too few to call
    base9 = rec("b", [0] * 9)
    assert "collapse" not in names(base9, tuned(["same"] * 9))
    # a collapse to the empty completion is a collapse
    base60 = rec("b", [0] * 60)
    assert names(base60, tuned([""] * 60, kept=50)) == ["collapse"]
    assert names(base60, tuned([""] * 60)) == ["collapse"]
    # the "" placeholders past `kept` are not completions
    mixed = [f"c{i}" for i in range(10)] + [""] * 50
    assert "collapse" not in names(base60, tuned(mixed, kept=10))
    assert "collapse" not in names(base60, tuned(["x", "y"] + [""] * 58, kept=2))
