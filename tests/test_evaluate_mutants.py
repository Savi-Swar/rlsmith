"""evaluate.py at its edges: the empty record, the windows of the
train-heldout flag, a base model that writes nothing, and what evaluate()
asks of the tokenizer and the backend. Written from the survivors of the
mutation sweep (docs/mutation.md)."""

from __future__ import annotations

from dataclasses import asdict
from types import SimpleNamespace

import pytest

import rlsmith as rs
from rlsmith import evaluate as E
from rlsmith._tiny import EOS, ByteTokenizer
from rlsmith.task import Item


def rec(name, solved, reward=None, lengths=None, trunc=None, comps=None, **kw):
    n = len(solved)
    return E.EvalRecord(
        step=0,
        name=name,
        keys=[f"k{i}" for i in range(n)],
        solved=list(solved),
        metric=[float(s) for s in solved],
        reward=reward if reward is not None else [0.0] * n,
        lengths=lengths if lengths is not None else [100] * n,
        truncated=trunc or [0] * n,
        seconds=1.5,
        completions=comps if comps is not None else [f"c{i}" for i in range(n)],
        **kw,
    )


def names(base, tuned, steps=()):
    return [
        f["flag"] for f in E.flags(base, tuned, list(steps), E.verdict(base, tuned))
    ]


def steps_of(rewards):
    return [{"reward_mean": r} for r in rewards]


# -- the record ----------------------------------------------------------------------


def test_a_record_keeps_every_completion_unless_told_otherwise():
    r = rec("b", [1, 0])
    assert r.kept == -1  # -1: all of them
    assert r.to_json()["kept"] == -1


def test_an_empty_record_summarises_to_zeros():
    r = rec("b", [])
    assert r.accuracy == 0.0
    assert r.summary() == {
        "step": 0,
        "name": "b",
        "n": 0,
        "accuracy": 0.0,
        "ci95": [0.0, 0.0],
        "reward_mean": 0.0,
        "mean_len": 0.0,
        "truncated_frac": 0.0,
        "seconds": 1.5,
    }


def test_a_summary_is_means_over_the_items():
    r = rec(
        "t",
        [1, 0, 0, 1],
        reward=[1.0, 0.5, 0.0, 0.5],
        lengths=[10, 20, 30, 60],
        trunc=[0, 1, 0, 0],
    )
    s = r.summary()
    assert (s["n"], s["accuracy"]) == (4, 0.5)
    assert (s["reward_mean"], s["mean_len"], s["truncated_frac"]) == (0.5, 30.0, 0.25)
    lo, hi = s["ci95"]
    assert 0.0 <= lo <= 0.5 <= hi <= 1.0
    assert r.to_json() == {**asdict(r), "summary": s}


# -- evaluate() ----------------------------------------------------------------------


def toks(text: str, eos: bool = True) -> list[int]:
    return list(text.encode()) + ([EOS] if eos else [])


class Fixed:
    """A backend that returns the same completions whatever it is asked."""

    def __init__(self, comps):
        self.comps = comps

    def generate(self, prompts, group, params):
        return self.comps, SimpleNamespace(completion_tokens=0)


def simple_task(max_tokens=8):
    return rs.Task(
        name="t",
        data=[{"q": "x"}],
        prompt=lambda r: r["q"],
        reward=lambda c, row: 1.0 if c == "ok" else 0.0,
        max_tokens=max_tokens,
    )


def items(n):
    return [Item(f"p{i}", {"q": f"p{i}"}, f"key{i}") for i in range(n)]


def test_evaluate_keeps_the_first_fifty_completions_by_default():
    its = items(52)
    r = E.evaluate(
        simple_task(), its, Fixed([toks("ok")] * 52), ByteTokenizer(), 0, "b"
    )
    assert r.kept == 50
    assert r.completions == ["ok"] * 50 + ["", ""]
    assert r.solved == [1] * 52  # the items past `keep` are still scored
    assert 0.0 <= r.seconds < 60.0


def test_evaluate_needs_one_completion_per_item():
    with pytest.raises(ValueError):
        E.evaluate(
            simple_task(), items(3), Fixed([toks("ok")] * 2), ByteTokenizer(), 0, "b"
        )


def test_evaluate_decodes_without_special_tokens():
    class Recording(ByteTokenizer):
        def decode(self, ids, skip_special_tokens=False):
            text = super().decode(ids)
            return text if skip_special_tokens else text + "<eos>"

    r = E.evaluate(simple_task(), items(1), Fixed([toks("ok")]), Recording(), 0, "b")
    assert r.completions == ["ok"] and r.solved == [1]


def test_an_empty_completion_under_a_zero_budget_is_truncated_not_an_error():
    # max_tokens 0: the completion is empty, and it did hit the limit
    r = E.evaluate(simple_task(0), items(1), Fixed([[]]), ByteTokenizer(), 0, "b")
    assert r.truncated == [1] and r.lengths == [0]


# -- flags ---------------------------------------------------------------------------


def test_train_heldout_gap_compares_the_first_and_last_tenth():
    base, tuned = rec("b", [0] * 20), rec("t", [0] * 20)
    flag = "train-heldout gap"
    # 10 steps: one step at each end. A window of two would see 0.45 and 0.45.
    ten = [0.0, 0.9] + [0.9] * 6 + [0.0, 0.9]
    assert flag in names(base, tuned, steps_of(ten))
    # 18 steps: still one step at each end (18 // 10)
    assert flag in names(base, tuned, steps_of([0.0, 0.9] + [0.9] * 14 + [0.0, 0.9]))
    # 20 steps: two at each end, 0.2 against 0.3; single steps would see +0.2
    twenty = [0.4, 0.0] + [0.9] * 16 + [0.0, 0.6]
    assert flag not in names(base, tuned, steps_of(twenty))
    # the means of the two windows, not their sums: 0.1 against 0.3 is +0.2
    assert flag in names(base, tuned, steps_of([0.1, 0.1] + [0.0] * 16 + [0.3, 0.3]))
    # 0.2 against 0.3 is +0.1: under the line, though the sums differ by 0.2
    # and late plus early is 0.5
    assert flag not in names(
        base, tuned, steps_of([0.2, 0.2] + [0.0] * 16 + [0.3, 0.3])
    )
    # the last tenth, not everything after the first
    assert flag not in names(base, tuned, steps_of([0.0] + [0.1] * 9))


def test_length_drift_needs_a_base_length_to_compare_with():
    # a base model that wrote nothing: no ratio, no flag, no division by zero
    silent = rec("b", [0] * 20, lengths=[0] * 20)
    assert "length drift" not in names(silent, rec("t", [0] * 20, lengths=[50] * 20))
    # a mean base length under one token still counts
    short = rec("b", [0] * 20, lengths=[1] * 10 + [0] * 10)
    assert "length drift" in names(short, rec("t", [0] * 20, lengths=[5] * 20))


def test_collapse_with_no_kept_completions_is_not_a_collapse():
    base = rec("b", [0] * 60)
    assert "collapse" not in names(base, rec("t", [0] * 60, comps=[""] * 60, kept=0))


# -- rescore_diffs -------------------------------------------------------------------


def test_rescore_says_other_items_even_when_the_scores_differ_too():
    r = rec("tuned", [1, 0, 1])
    trained = {"tuned": {"keys": ["k0", "k1", "other"], "solved": [0, 1, 0]}}
    assert E.rescore_diffs(trained, {"tuned": r}) == {
        "tuned": "not in the training run's evals.jsonl on these items"
    }
    assert E.rescore_diffs({}, {"tuned": r}) == {
        "tuned": "not in the training run's evals.jsonl on these items"
    }


def test_rescore_counts_the_items_that_differ():
    r = rec("tuned", [1, 0, 1, 1])
    same = {"tuned": {"keys": r.keys, "solved": [1, 0, 1, 1]}}
    assert E.rescore_diffs(same, {"tuned": r}) == {}
    # equal accuracy, different items
    moved = {"tuned": {"keys": r.keys, "solved": [1, 1, 0, 1]}}
    assert E.rescore_diffs(moved, {"tuned": r}) == {
        "tuned": "2 of 4 items scored differently (it recorded 0.750)"
    }


def test_rescore_refuses_a_recorded_row_with_missing_scores():
    r = rec("tuned", [1, 0, 1])
    short = {"tuned": {"keys": r.keys, "solved": [1, 0]}}
    with pytest.raises(ValueError):
        E.rescore_diffs(short, {"tuned": r})
