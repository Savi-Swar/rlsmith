from __future__ import annotations

import json

import pytest

import rlsmith as rs
from rlsmith.task import load_task, row_key, split_rows


def _task(data, **kw):
    return rs.Task(
        name="t", data=data, prompt=lambda r: r["q"], reward=lambda c, r: 0.0, **kw
    )


ROWS = [{"q": f"question {i}", "a": i} for i in range(400)]


def test_fraction_split_is_by_content_not_order():
    a = split_rows(ROWS, 0.2)
    b = split_rows(list(reversed(ROWS)), 0.2)
    assert {row_key(r) for r in a["heldout"]} == {row_key(r) for r in b["heldout"]}
    assert 50 <= len(a["heldout"]) <= 110  # ~80 expected
    assert len(a["train"]) + len(a["heldout"]) == len(ROWS)
    assert not {row_key(r) for r in a["train"]} & {row_key(r) for r in a["heldout"]}


def test_count_split_and_bad_values():
    s = split_rows(ROWS, 25)
    assert len(s["heldout"]) == 25
    with pytest.raises(ValueError):
        split_rows(ROWS, 1.5)
    with pytest.raises(ValueError):
        split_rows(ROWS, 400)


def test_explicit_splits_and_split_callables():
    t = _task({"train": ROWS[:10], "heldout": ROWS[10:12]})
    assert len(t.rows("train")) == 10 and len(t.rows("heldout")) == 2

    def by_split(split, n=None):  # a second, defaulted parameter is fine
        return ROWS[:5] if split == "train" else ROWS[5:7]

    t = _task(by_split)
    assert len(t.rows("train")) == 5 and len(t.rows("heldout")) == 2
    t = _task(lambda: ROWS, heldout=40)
    assert len(t.rows("heldout")) == 40
    with pytest.raises(ValueError):
        t.rows("test")


def test_jsonl_and_json_paths(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in ROWS[:50]) + "\n")
    assert len(_task(str(p), heldout=10).rows("train")) == 40
    q = tmp_path / "d.json"
    q.write_text(json.dumps(ROWS[:50]))
    assert len(_task(q, heldout=10).rows("heldout")) == 10


def test_items_render_chat_and_metric_defaults_to_reward():
    t = rs.Task(
        name="t",
        data=ROWS[:20],
        prompt=lambda r: [{"role": "user", "content": r["q"]}],
        reward=lambda c, r: 1.0 if c == str(r["a"]) else 0.0,
        heldout=5,
    )
    items = t.items("train", lambda msgs: "U:" + msgs[0]["content"])
    assert items[0].prompt.startswith("U:question")
    assert t.score(str(items[0].row["a"]), items[0].row) == 1.0


def test_load_task_imports_a_file_and_rejects_others(tmp_path):
    f = tmp_path / "task.py"
    f.write_text(
        "import rlsmith as rs\n"
        "task = rs.Task(name='x', data=[{'q': 'a'}] * 3, prompt=lambda r: r['q'],"
        " reward=lambda c, r: 0.0, heldout=1)\n"
    )
    assert load_task(f).name == "x"
    g = tmp_path / "bad.py"
    g.write_text("task = 3\n")
    with pytest.raises(TypeError):
        load_task(g)
    with pytest.raises(FileNotFoundError):
        load_task(tmp_path / "missing.py")


def test_explicit_splits_warn_when_a_heldout_row_is_a_training_row():
    import warnings

    train, held = ROWS[:300], ROWS[300:]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        t = _task({"train": train, "heldout": held})
        assert len(t.rows("heldout")) == 100  # disjoint: no warning
        t = _task(lambda split, n=None: train if split == "train" else held)
        assert len(t.rows("train")) == 300
    with pytest.warns(UserWarning, match="3 of 103 held-out rows are also training"):
        _task({"train": train, "heldout": held + train[:3]}).rows("heldout")
    with pytest.warns(UserWarning, match="2 of 2 held-out rows"):
        _task(lambda split: train[:2] if split == "heldout" else train).rows("train")
