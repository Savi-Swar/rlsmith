"""`rlsmith init` for the three examples, the packaged templates themselves,
and the code and math example modules, with no network: the datasets are
small stand-ins read through the real loaders, and any attempt to download
fails the test."""

from __future__ import annotations

import hashlib
import importlib
import io
import json
import urllib.request
from importlib.resources import files

import pytest

from rlsmith import cli
from rlsmith._vendor.nanoserve.rl import data as vdata
from rlsmith.examples import EXAMPLES, code_mbpp, math_gsm8k
from rlsmith.task import Task, load_task

MBPP = [
    {
        "task_id": tid,
        "prompt": f"Write a function f{tid}.",
        "test_list": [
            f"assert f{tid}(1) == {tid + 1}",
            f"assert f{tid}(2) == {tid + 2}",
        ],
        "test_imports": ["import math", "import re"] if tid == 10 else [],
        "code": "unused",
    }
    for tid in (2, 10, 11, 12, 510, 511, 600, 601, 700)
]
GSM = [
    {"question": "Two plus two?", "answer": "2 + 2 = 4\n#### 4"},
    {"question": "A thousand and one?", "answer": "so\n#### 1,001"},
]
GSM_TEST = [{"question": "Three threes?", "answer": "3 * 3 = 9\n#### 9"}]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError(f"a test tried to download {a[0] if a else k}")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)


@pytest.fixture
def mbpp(tmp_path, monkeypatch):
    """A stand-in MBPP file in the cache, pinned by its own hash."""
    blob = json.dumps(MBPP).encode()
    monkeypatch.setenv("RLSMITH_DATA", str(tmp_path / "cache"))
    monkeypatch.setattr(code_mbpp, "SHA256", hashlib.sha256(blob).hexdigest())
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache" / "sanitized-mbpp.json").write_bytes(blob)
    return blob


@pytest.fixture
def gsm(tmp_path, monkeypatch):
    monkeypatch.setenv("NANOSERVE_RL_DATA", str(tmp_path / "gsm"))
    (tmp_path / "gsm").mkdir()
    for split, rows in (("train", GSM), ("test", GSM_TEST)):
        blob = "".join(json.dumps(r) + "\n" for r in rows).encode()
        (tmp_path / "gsm" / f"gsm8k_{split}.jsonl").write_bytes(blob)
        monkeypatch.setitem(vdata.GSM8K_SHA256, split, hashlib.sha256(blob).hexdigest())


# -- init ----------------------------------------------------------------------


@pytest.mark.parametrize("example", sorted(EXAMPLES))
def test_init_writes_the_packaged_template_byte_for_byte(tmp_path, capsys, example):
    d = tmp_path / "deep" / "er" / example  # parents are created
    assert cli.main(["init", str(d), "--example", example]) == 0
    out = capsys.readouterr().out
    assert out == f"wrote {d / 'task.py'}\nnext: rlsmith check {d / 'task.py'}\n"
    packaged = (files("rlsmith.templates") / f"{example}.py").read_text()
    assert (d / "task.py").read_text() == packaged
    assert [p.name for p in d.iterdir()] == ["task.py"]


def test_init_defaults_to_the_json_example(tmp_path):
    assert cli.main(["init", str(tmp_path / "t")]) == 0
    assert (tmp_path / "t" / "task.py").read_text() == (
        files("rlsmith.templates") / "json.py"
    ).read_text()


def test_init_never_overwrites(tmp_path, capsys):
    d = tmp_path / "t"
    d.mkdir()
    (d / "task.py").write_text("mine\n")
    assert cli.main(["init", str(d), "--example", "math"]) == 1
    assert (d / "task.py").read_text() == "mine\n"
    assert capsys.readouterr().out == f"{d / 'task.py'} exists; not overwriting\n"


def test_init_into_an_existing_directory_keeps_what_is_there(tmp_path):
    d = tmp_path / "t"
    d.mkdir()
    (d / "notes.txt").write_text("keep")
    assert cli.main(["init", str(d), "--example", "code"]) == 0
    assert (d / "notes.txt").read_text() == "keep"
    assert (d / "task.py").exists()


def test_init_refuses_an_example_that_does_not_exist(tmp_path, capsys):
    # argparse stops a wrong --example first; cmd_init checks again for callers
    with pytest.raises(SystemExit) as e:
        cli.main(["init", str(tmp_path / "t"), "--example", "poetry"])
    assert e.value.code == 2
    capsys.readouterr()
    args = cli.parser().parse_args(["init", str(tmp_path / "t")])
    args.example = "poetry"
    assert cli.cmd_init(args) == 2
    assert capsys.readouterr().out == (
        "unknown example 'poetry'; one of ['code', 'json', 'math']\n"
    )
    assert not (tmp_path / "t").exists()


def test_the_examples_command_lists_each_example_with_its_init_line(capsys):
    assert cli.main(["examples"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        "json   rlsmith.examples.json_extract  (rlsmith init <dir> --example json)",
        "math   rlsmith.examples.math_gsm8k  (rlsmith init <dir> --example math)",
        "code   rlsmith.examples.code_mbpp  (rlsmith init <dir> --example code)",
        "measured results: see the README's results table",
    ]
    for mod in EXAMPLES.values():
        importlib.import_module(mod)
    assert sorted(EXAMPLES) == sorted(
        p.name[:-3] for p in files("rlsmith.templates").iterdir() if p.name[0] != "_"
    )


# -- the packaged templates, imported as they ship --------------------------------


def template(name: str) -> Task:
    mod = importlib.import_module(f"rlsmith.templates.{name}")
    assert isinstance(mod.task, Task)
    return mod.task


def test_the_json_template():
    from rlsmith.examples import json_extract as ex

    t = template("json")
    assert (t.name, t.model, t.max_tokens) == (
        "json-extract",
        "Qwen/Qwen2.5-0.5B-Instruct",
        200,
    )
    assert t.stop == () and t.heldout == 0.2
    row = t.rows("heldout")[0]
    assert row == ex.rows("heldout")[0]
    assert len(t.rows("train")) == len(ex.rows("train"))
    assert t.schema_for(row) == row["schema"]  # constrained rows use the row's schema
    right = json.dumps(row["fields"])
    assert t.reward_of(right, row) == 1.0 and t.score(right, row) == 1.0
    # valid against the schema but one field wrong: partial reward, not solved
    key = next(k for k, v in row["fields"].items() if isinstance(v, str) and v)
    wrong = json.dumps({**row["fields"], key: row["fields"][key] + " x"})
    n = len(row["fields"])
    assert t.reward_of(wrong, row) == pytest.approx(0.1 + 0.9 * (n - 1) / n)
    assert t.score(wrong, row) == 0.0
    assert t.reward_of("not json", row) == 0.0
    msgs = t.prompt(row)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert row["text"] in msgs[-1]["content"]


def test_the_math_template(gsm):
    t = template("math")
    assert (t.name, t.model, t.max_tokens) == ("gsm8k", "Qwen/Qwen2.5-0.5B", 512)
    assert t.stop == math_gsm8k.STOPS == ("\nQuestion:", "\n\nQuestion")
    assert t.metric is None and t.json_schema is None
    t._cache.clear()  # the module is imported once; read the stand-in files
    train, held = t.rows("train"), t.rows("heldout")
    assert train == [
        {"question": "Two plus two?", "answer": "4"},
        {"question": "A thousand and one?", "answer": "1001"},
    ]
    assert held == [{"question": "Three threes?", "answer": "9"}]  # the test file
    assert t.prompt(train[0]) == (
        "Question: Two plus two?\n"
        "Answer: Let's think step by step and put the final answer in \\boxed{}.\n"
    )
    assert t.reward_of("2 + 2 is \\boxed{4}", train[0]) == 1.0
    assert t.score("so the answer is 1,001.", train[1]) == 1.0  # metric: the reward
    assert t.reward_of("\\boxed{5}", train[0]) == 0.0
    assert t.reward_of("no number here", train[0]) == 0.0
    t._cache.clear()


def test_the_code_template(mbpp):
    t = template("code")
    assert (t.name, t.model, t.max_tokens) == (
        "mbpp",
        "Qwen/Qwen2.5-0.5B-Instruct",
        384,
    )
    assert t.stop == () and t.json_schema is None
    t._cache.clear()
    row = next(r for r in t.rows("train") if r["task_id"] == 10)
    good = "```python\ndef f10(x):\n    return math.floor(x) + 10\n```"
    half = "```python\ndef f10(x):\n    return 11\n```"
    assert t.reward_of(good, row) == 1.0 and t.score(good, row) == 1.0
    # one of two tests: half the reward, and the all-or-nothing metric says no
    assert t.reward_of(half, row) == 0.5 and t.score(half, row) == 0.0
    # `setup` reaches the child: without the row's imports, `math` is unbound
    assert t.reward_of(good, {**row, "setup": ""}) == 0.0
    t._cache.clear()


# -- examples/code_mbpp.py ---------------------------------------------------------


def test_mbpp_splits_by_task_id(mbpp):
    held = code_mbpp.rows("heldout")
    train = code_mbpp.rows("train")
    assert [r["task_id"] for r in held] == [11, 12, 510]  # 11..510, both ends
    assert [r["task_id"] for r in train] == [2, 10, 511, 600, 601, 700]
    assert code_mbpp.rows("anything else") == train
    assert held[0] == {
        "task_id": 11,
        "prompt": "Write a function f11.",
        "test_list": ["assert f11(1) == 12", "assert f11(2) == 13"],
        "setup": "",
    }
    assert train[1]["setup"] == "import math\nimport re"


def test_mbpp_prompt_shows_only_the_first_test(mbpp):
    row = code_mbpp.rows("heldout")[0]
    system, user = code_mbpp.prompt(row)
    assert system == {"role": "system", "content": code_mbpp.SYSTEM}
    assert user == {
        "role": "user",
        "content": "Write a function f11.\nYour code should pass this test:\n\n"
        "assert f11(1) == 12",
    }
    assert "f11(2)" not in user["content"]


def test_mbpp_cache_directory_comes_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("RLSMITH_DATA", str(tmp_path / "a" / "b"))
    assert code_mbpp._cache() == tmp_path / "a" / "b"
    assert (tmp_path / "a" / "b").is_dir()
    assert code_mbpp._cache() == tmp_path / "a" / "b"  # twice is fine
    monkeypatch.delenv("RLSMITH_DATA")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert code_mbpp._cache() == tmp_path / "home" / ".cache" / "rlsmith"


def test_mbpp_refuses_a_cached_file_with_the_wrong_hash(mbpp, tmp_path):
    path = tmp_path / "cache" / "sanitized-mbpp.json"
    path.write_bytes(mbpp + b" ")
    with pytest.raises(ValueError, match="MBPP cache .*sanitized-mbpp.json: sha256"):
        code_mbpp.rows("train")


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_mbpp_downloads_once_and_checks_the_hash(mbpp, tmp_path, monkeypatch):
    path = tmp_path / "cache" / "sanitized-mbpp.json"
    path.unlink()
    calls = []

    def fake(url, timeout):
        calls.append((url, timeout))
        return _Response(mbpp)

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    assert len(code_mbpp.rows("heldout")) == 3
    assert calls == [(code_mbpp.URL, 60)]
    assert path.read_bytes() == mbpp
    assert len(code_mbpp.rows("train")) == 6
    assert len(calls) == 1  # the second read is the cached file


def test_mbpp_writes_nothing_when_the_download_has_the_wrong_hash(
    mbpp, tmp_path, monkeypatch
):
    path = tmp_path / "cache" / "sanitized-mbpp.json"
    path.unlink()
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda url, timeout: _Response(b"[]")
    )
    with pytest.raises(ValueError, match="^MBPP: sha256 .* pinned "):
        code_mbpp.rows("train")
    assert not path.exists()


def test_the_pinned_mbpp_hash_is_a_sha256():
    assert len(code_mbpp.SHA256) == 64 and int(code_mbpp.SHA256, 16) >= 0
    assert code_mbpp.URL.startswith(
        "https://raw.githubusercontent.com/google-research/"
    )


# -- examples/math_gsm8k.py --------------------------------------------------------


def test_gsm8k_rows_map_heldout_to_the_test_file(gsm, monkeypatch):
    asked = []
    real = vdata.gsm8k

    def spy(split):
        asked.append(split)
        return real(split)

    monkeypatch.setattr(math_gsm8k._data, "gsm8k", spy)
    assert math_gsm8k.rows("train") == [
        {"question": "Two plus two?", "answer": "4"},
        {"question": "A thousand and one?", "answer": "1001"},
    ]
    assert math_gsm8k.rows("heldout") == [{"question": "Three threes?", "answer": "9"}]
    assert asked == ["train", "test"]


def test_gsm8k_refuses_a_file_with_the_wrong_hash(gsm, tmp_path):
    (tmp_path / "gsm" / "gsm8k_train.jsonl").write_bytes(b"{}\n")
    with pytest.raises(ValueError, match="gsm8k train: sha256"):
        math_gsm8k.rows("train")


def test_a_task_loaded_from_an_init_file_reads_the_same_rows(gsm, tmp_path):
    d = tmp_path / "t"
    assert cli.main(["init", str(d), "--example", "math"]) == 0
    t = load_task(d / "task.py")
    assert t.rows("heldout") == math_gsm8k.rows("heldout")
    assert t.items("train", lambda p: p)[0].prompt.startswith("Question: Two plus two?")
