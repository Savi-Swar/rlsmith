from __future__ import annotations

import pytest

from rlsmith import evaluate as E
from rlsmith import preflight as P


def rec(name, solved, reward=None, lengths=None, trunc=None, comps=None):
    n = len(solved)
    return E.EvalRecord(
        step=0,
        name=name,
        keys=[f"k{i}" for i in range(n)],
        solved=list(solved),
        metric=[float(s) for s in solved],
        reward=reward or [float(s) for s in solved],
        lengths=lengths or [50] * n,
        truncated=trunc or [0] * n,
        seconds=1.0,
        completions=comps or [f"c{i}" for i in range(n)],
    )


def test_verdict_rule():
    base = rec("base", [0] * 100)
    assert E.verdict(base, rec("t", [1] * 30 + [0] * 70))["verdict"] == E.IMPROVED
    assert E.verdict(rec("b", [1] * 30 + [0] * 70), base)["verdict"] == E.WORSE
    same = E.verdict(base, rec("t", [1] + [0] * 99))
    assert same["verdict"] == E.NO_CLEAR_CHANGE
    assert same["ci95"][0] <= 0 <= same["ci95"][1]


def test_verdict_refuses_different_items():
    a, b = rec("a", [0, 1]), rec("b", [0, 1])
    b.keys = ["x", "y"]
    with pytest.raises(ValueError):
        E.verdict(a, b)


def test_flags():
    base = rec("base", [0] * 50, lengths=[100] * 50)
    hack = rec(
        "t",
        [0] * 50,
        reward=[0.5] * 50,
        lengths=[300] * 50,
        trunc=[1] * 50,
        comps=["same"] * 50,
    )
    v = E.verdict(base, hack)
    steps = [{"reward_mean": 0.0}] * 10 + [{"reward_mean": 0.5}] * 10
    names = {f["flag"] for f in E.flags(base, hack, steps, v)}
    assert names == {
        "reward-metric gap",
        "train-heldout gap",
        "length drift",
        "truncation",
        "collapse",
    }
    clean = rec("t", [1] * 25 + [0] * 25, lengths=[110] * 50)
    assert E.flags(base, clean, steps, E.verdict(base, clean)) == []


def test_preflight_decision_order():
    assert P.decide(0.5, 0.9, 0.6, {"empty": 0.6}) == P.GAMEABLE
    assert P.decide(0.0, 0.02, 0.0, {"empty": 0.0}) == P.TOO_HARD
    assert P.decide(0.2, 0.5, 0.05, {}) == P.TOO_HARD
    assert P.decide(0.95, 1.0, 0.1, {}) == P.TOO_EASY
    assert P.decide(0.3, 0.7, 0.6, {"empty": 0.1}) == P.GO


def test_bundled_rewards_pay_nothing_for_probes():
    import pathlib
    import tempfile
    from importlib.resources import files

    from rlsmith.examples import json_extract as ex
    from rlsmith.task import Item, load_task

    d = pathlib.Path(tempfile.mkdtemp())
    (d / "task.py").write_text((files("rlsmith.templates") / "json.py").read_text())
    task = load_task(d / "task.py")
    rows = ex.rows("train", 30)
    items = [Item(r["text"], r, str(i)) for i, r in enumerate(rows)]
    pr = P.probes(task, items, ["{" for _ in items])
    assert max(pr.values()) < 0.5, pr


def test_pool_blocks_fits_the_batch_up_to_the_plan_cap():
    from rlsmith import engine

    # 8 rows of 100 tokens: 7 blocks each, plus slack, with a floor
    assert engine.pool_blocks("cpu", 8, 100) == 256
    assert engine.pool_blocks("two-gpu", 256, 500) == 256 * 32 + 64
    assert engine.pool_blocks("one-gpu", 512, 1024) == engine.POOL_CAP["one-gpu"]
    assert engine.pool_blocks("two-gpu", 512, 1024) == engine.POOL_CAP["two-gpu"]
