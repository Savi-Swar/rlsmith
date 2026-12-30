"""task.py at its edges: the row key, the split cut, what counts as a split
callable, and what load_task leaves behind. Written from the survivors of the
mutation sweep (docs/mutation.md)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
import warnings

import pytest

import rlsmith as rs
from rlsmith import task as T
from rlsmith.task import Item, RewardError, load_task, row_key, split_rows

ROWS = [{"q": f"question {i}", "a": i} for i in range(400)]


def make(data, **kw):
    kw.setdefault("reward", lambda c, r: 0.0)
    return rs.Task(name="t", data=data, prompt=lambda r: r["q"], **kw)


def head(row) -> int:
    """The first 64 bits of a row's key, computed here and not by task.py."""
    blob = json.dumps(row, sort_keys=True, ensure_ascii=False, default=str)
    return int(hashlib.sha256(blob.encode()).hexdigest()[:16], 16)


# -- the row key ---------------------------------------------------------------------


def test_row_key_is_the_sha256_of_the_sorted_unescaped_json():
    row = {"b": 1, "a": "é"}
    assert row_key(row) == hashlib.sha256('{"a": "é", "b": 1}'.encode()).hexdigest()
    assert row_key(row) == row_key({"a": "é", "b": 1})  # key order does not count
    assert row_key({"a": 1}) != row_key({"a": 2})


def test_row_key_takes_values_json_cannot_write_as_text():
    from pathlib import Path

    assert row_key({"p": Path("x/y")}) == row_key({"p": "x/y"})


def test_an_item_cannot_be_changed():
    it = Item("p", {"q": 1}, "k")
    with pytest.raises(dataclasses.FrozenInstanceError):
        it.prompt = "other"


# -- reading rows --------------------------------------------------------------------


def test_jsonl_skips_blank_lines_and_json_must_be_a_list(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text('{"q": "a"}\n\n   \n{"q": "b"}\n')
    assert T._read_rows(p) == [{"q": "a"}, {"q": "b"}]
    assert T._read_rows(str(p)) == [{"q": "a"}, {"q": "b"}]
    j = tmp_path / "d.json"
    j.write_text('[{"q": "a"}]')
    assert T._read_rows(j) == [{"q": "a"}]
    j.write_text('{"q": "a"}')
    with pytest.raises(ValueError, match="expected a JSON list of objects"):
        T._read_rows(j)
    # a .json file is read whole, not line by line
    j.write_text('[\n{"q": "a"},\n{"q": "b"}\n]')
    assert len(T._read_rows(j)) == 2


def test_rows_come_from_a_callable_or_any_iterable():
    rows = [{"q": "a"}, {"q": "b"}]
    assert T._read_rows(lambda: iter(rows)) == rows
    assert T._read_rows(iter(rows)) == rows
    got = T._read_rows(rows)
    assert got == rows and got is not rows


# -- the Task ------------------------------------------------------------------------


def test_task_defaults():
    t = make(ROWS)
    assert (t.heldout, t.max_tokens, t.stop) == (0.2, 256, ())
    assert (t.metric, t.model, t.description, t.json_schema) == (None, None, "", None)
    assert "_cache" not in repr(t)


def test_score_is_the_metric_when_there_is_one():
    t = make(ROWS, reward=lambda c, r: 0.25, metric=lambda c, r: 0.75)
    assert t.score("x", ROWS[0]) == 0.75
    assert t.reward_of("x", ROWS[0]) == 0.25
    assert make(ROWS, reward=lambda c, r: 0.25).score("x", ROWS[0]) == 0.25


def test_scores_are_floats_whatever_the_function_returns():
    t = make(ROWS, reward=lambda c, r: True, metric=lambda c, r: "0.5")
    r, s = t.reward_of("x", ROWS[0]), t.score("x", ROWS[0])
    assert (r, s) == (1.0, 0.5) and type(r) is float and type(s) is float


def test_a_reward_that_raises_names_the_task_the_part_and_the_row():
    def boom(completion, row):
        raise KeyError("answer")

    t = make(ROWS, reward=boom, metric=boom)
    key = row_key(ROWS[3])[:12]
    with pytest.raises(RewardError) as e:
        t.reward_of("x", ROWS[3])
    assert str(e.value) == f"task 't': reward raised on row {key}: KeyError('answer')"
    assert isinstance(e.value.__cause__, KeyError)
    with pytest.raises(RewardError) as e:
        t.score("x", ROWS[3])
    assert str(e.value) == f"task 't': metric raised on row {key}: KeyError('answer')"


def test_a_schema_is_a_dict_or_made_from_the_row():
    schema = {"type": "object"}
    assert make(ROWS).schema_for(ROWS[0]) is None
    assert make(ROWS, json_schema=schema).schema_for(ROWS[0]) is schema
    t = make(ROWS, json_schema=lambda row: {"const": row["a"]})
    assert t.schema_for(ROWS[7]) == {"const": 7}


def test_rows_are_loaded_once_and_only_for_a_real_split():
    calls = []

    def data():
        calls.append(1)
        return ROWS

    t = make(data)
    with pytest.raises(ValueError, match="split must be one of"):
        t.rows("test")
    assert calls == []
    first = t.rows("train")
    assert t.rows("heldout") and t.rows("train") is first
    assert calls == [1]


def test_only_a_dict_with_exactly_the_two_splits_is_explicit():
    t = make({"train": ROWS[:3], "heldout": ROWS[3:5]})
    assert t.rows("train") == ROWS[:3] and t.rows("heldout") == ROWS[3:5]
    # the two values go through the same readers as unsplit data
    t = make({"train": lambda: ROWS[:3], "heldout": iter(ROWS[3:5])})
    assert t.rows("train") == ROWS[:3] and t.rows("heldout") == ROWS[3:5]


def test_a_split_callable_is_called_once_per_split_with_its_name():
    seen = []

    def by_split(split):
        seen.append(split)
        return iter(ROWS[:4] if split == "train" else ROWS[4:6])

    t = make(by_split)
    assert t.rows("heldout") == ROWS[4:6] and t.rows("train") == ROWS[:4]
    assert seen == ["train", "heldout"]


def test_the_overlap_warning_counts_held_out_rows_and_returns_the_splits():
    train, held = ROWS[:10], [*ROWS[10:13], ROWS[0]]
    with pytest.warns(UserWarning) as w:
        t = make({"train": train, "heldout": held})
        assert t.rows("heldout") == held and t.rows("train") == train
    assert len(w) == 1
    assert str(w[0].message) == (
        "task 't': 1 of 4 held-out rows are also training rows; "
        "the verdict would count them as unseen"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        make({"train": train, "heldout": ROWS[10:13]}).rows("train")


def test_items_carry_the_rendered_prompt_the_row_and_its_key():
    t = make({"train": ROWS[:2], "heldout": ROWS[2:3]})
    assert t.items("train", lambda p: p.upper()) == [
        Item("QUESTION 0", ROWS[0], row_key(ROWS[0])),
        Item("QUESTION 1", ROWS[1], row_key(ROWS[1])),
    ]
    assert [i.row for i in t.items("heldout", str)] == ROWS[2:3]


# -- what counts as a split callable -------------------------------------------------


class NoSignature:
    """Callable, but inspect cannot read its signature."""

    __signature__ = "not a signature"

    def __call__(self):
        return ROWS


def test_takes_split_is_exactly_one_required_positional_parameter():
    assert T._takes_split(lambda split: 0) is True
    assert T._takes_split(lambda split, n=None: 0) is True
    assert T._takes_split(lambda split, *, key: 0) is True  # keyword-only: not counted
    assert T._takes_split(lambda split, *rest, **kw: 0) is True
    assert T._takes_split(lambda: 0) is False
    assert T._takes_split(lambda a, b: 0) is False
    assert T._takes_split(lambda split=None: 0) is False
    assert T._takes_split(lambda *rest: 0) is False
    assert T._takes_split(lambda *, key: 0) is False
    assert T._takes_split(lambda n=0, *, key: 0) is False
    assert T._takes_split(NoSignature()) is False


def test_a_callable_with_no_readable_signature_is_called_without_a_split():
    assert len(make(NoSignature(), heldout=40).rows("heldout")) == 40


# -- the split -----------------------------------------------------------------------


def test_the_fraction_split_holds_out_the_rows_under_the_cut():
    for frac in (0.2, 0.5, 0.03):
        s = split_rows(ROWS, frac)
        want = [r for r in ROWS if head(r) < frac * 2**64]
        assert s["heldout"] == want, frac  # in the order they came
        assert s["train"] == [r for r in ROWS if r not in want]
    assert [r["a"] for r in split_rows(ROWS, 0.2)["heldout"]][:6] == [
        0,
        1,
        5,
        19,
        20,
        22,
    ]
    assert len(split_rows(ROWS, 0.2)["heldout"]) == 78


def test_a_row_exactly_on_the_cut_trains():
    # the key of {"q": 1955} starts with 64 bits that a float holds exactly
    row = {"q": 1955}
    assert head(row) == 4103045165855477760 and head(row) % 2048 == 0
    frac = head(row) / 2**64
    assert frac * 2**64 == head(row)
    assert split_rows([row], frac) == {"train": [row], "heldout": []}
    just_over = frac + 2**-50
    assert split_rows([row], just_over) == {"train": [], "heldout": [row]}


def test_a_fraction_must_be_strictly_between_zero_and_one():
    for bad in (0.0, 1.0, -0.2, 1.5):
        with pytest.raises(ValueError, match=r"fraction must be in \(0, 1\)"):
            split_rows(ROWS, bad)
    for ok in (1e-9, 0.999999):
        split_rows(ROWS, ok)


def test_the_count_split_holds_out_the_rows_with_the_smallest_keys():
    s = split_rows(ROWS, 3)
    smallest = sorted(ROWS, key=row_key)[:3]
    assert sorted(s["heldout"], key=row_key) == smallest
    assert [r["a"] for r in s["heldout"]] == [22, 119, 199]  # in the order they came
    assert s["train"] == [r for r in ROWS if r not in smallest]
    # the same rows in another order: the same split
    again = split_rows(ROWS[::-1], 3)
    assert [r["a"] for r in again["heldout"]] == [199, 119, 22]


def test_a_count_must_leave_a_row_on_each_side():
    assert len(split_rows(ROWS, 1)["heldout"]) == 1
    assert len(split_rows(ROWS, 399)["train"]) == 1
    for bad in (0, 400, -1, 401):
        with pytest.raises(ValueError, match=f"held-out count {bad} vs 400 rows"):
            split_rows(ROWS, bad)


def test_split_rows_takes_any_iterable():
    s = split_rows(iter(ROWS), 0.2)
    assert len(s["train"]) + len(s["heldout"]) == 400 and len(s["heldout"]) == 78


def test_duplicates_stay_together_in_a_fraction_split():
    s = split_rows(ROWS + ROWS, 0.2)
    assert len(s["heldout"]) == 2 * 78
    assert not {row_key(r) for r in s["train"]} & {row_key(r) for r in s["heldout"]}


@pytest.mark.xfail(
    strict=True,
    reason="split_rows's docstring says duplicates never straddle splits, but "
    "a count split cuts the sorted (key, index) list at the count, so a row "
    "that appears twice can land once in each split: a held-out row is then "
    "trained on, and no warning is raised (the overlap warning covers only "
    "explicit splits). Reported, not fixed here: this change is tests only.",
)
def test_duplicates_stay_together_in_a_count_split():
    a, b, c = {"q": "a"}, {"q": "b"}, {"q": "c"}
    assert sorted(map(row_key, (a, b, c)))[0] == row_key(b)  # b has the smallest key
    s = split_rows([b, b, a, c], 1)
    assert not {row_key(r) for r in s["train"]} & {row_key(r) for r in s["heldout"]}


# -- load_task -----------------------------------------------------------------------

TASK = (
    "import rlsmith as rs\n"
    "{extra}"
    "task = rs.Task(name={name!r}, data=[{{'q': 'a'}}] * 3, "
    "prompt=lambda r: r['q'], reward=lambda c, r: 0.0, heldout=1)\n"
)


def test_load_task_registers_the_module_under_the_paths_hash(tmp_path, monkeypatch):
    f = tmp_path / "task.py"
    f.write_text(TASK.format(extra="", name="x"))
    before = list(sys.path)
    t = load_task(f)
    name = "rlsmith_task_" + hashlib.sha1(str(f.resolve()).encode()).hexdigest()[:8]
    assert sys.modules[name].task is t
    assert sys.modules[name].__file__ == str(f.resolve())
    assert sys.path == before  # the neighbour directory is taken off again
    # a relative path is the same file
    monkeypatch.chdir(tmp_path)
    assert load_task("task.py").name == "x"
    assert sys.path == before


def test_a_task_imports_its_neighbour_ahead_of_anything_else(tmp_path, monkeypatch):
    other, mine = tmp_path / "other", tmp_path / "mine"
    other.mkdir()
    mine.mkdir()
    (other / "rlsmith_mutant_neighbour.py").write_text("NAME = 'other'\n")
    (mine / "rlsmith_mutant_neighbour.py").write_text("NAME = 'mine'\n")
    extra = "from rlsmith_mutant_neighbour import NAME\n"
    (mine / "task.py").write_text(
        TASK.format(extra=extra, name="x").replace("'x'", "NAME")
    )
    monkeypatch.syspath_prepend(str(other))
    monkeypatch.delitem(sys.modules, "rlsmith_mutant_neighbour", raising=False)
    try:
        assert load_task(mine / "task.py").name == "mine"
    finally:
        sys.modules.pop("rlsmith_mutant_neighbour", None)
    assert str(mine) not in sys.path


def test_a_task_file_that_raises_leaves_sys_path_as_it_was(tmp_path):
    f = tmp_path / "task.py"
    f.write_text("raise RuntimeError('broken task file')\n")
    before = list(sys.path)
    with pytest.raises(RuntimeError, match="broken task file"):
        load_task(f)
    assert sys.path == before


def test_load_task_errors_say_what_is_wrong(tmp_path):
    with pytest.raises(FileNotFoundError) as e:
        load_task(tmp_path / "missing.py")
    assert str(e.value) == str((tmp_path / "missing.py").resolve())
    notpy = tmp_path / "task.txt"
    notpy.write_text("task = 3\n")
    with pytest.raises(ImportError, match="cannot import"):
        load_task(notpy)
    bad = tmp_path / "bad.py"
    bad.write_text("task = 3\n")
    with pytest.raises(TypeError, match=r"must define `task = rlsmith.Task\(...\)`"):
        load_task(bad)
    none = tmp_path / "none.py"
    none.write_text("x = 3\n")
    with pytest.raises(TypeError):
        load_task(none)


# -- the renderer --------------------------------------------------------------------


def test_the_renderer_leaves_text_alone_and_templates_chat_messages():
    calls = []

    class Tok:
        def apply_chat_template(self, messages, **kw):
            calls.append((messages, kw))
            return "templated"

    render = T.renderer(Tok())
    assert render("as written") == "as written" and calls == []
    msgs = [{"role": "user", "content": "hi"}]
    assert render(msgs) == "templated"
    assert calls == [(msgs, {"tokenize": False, "add_generation_prompt": True})]
