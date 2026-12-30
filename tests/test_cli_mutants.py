"""cli.py at its edges: defaults, what each command hands on, what it
prints and what it returns. Written from the survivors of the mutation sweep
(docs/mutation.md)."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from rlsmith import _tiny, cli, engine, preflight, report, trainer
from rlsmith.task import load_task

TASK = """
import rlsmith as rs


def lower_share(text, row):
    return sum(c.islower() and c.isascii() for c in text) / max(1, len(text))


task = rs.Task(
    name="lower",
    data={
        "train": [{"q": f"question {i}"} for i in range(9)],
        "heldout": [{"q": f"h{i}"} for i in range(12)],
    },
    prompt=lambda r: r["q"],
    reward=lower_share,
    metric=lambda c, r: 1.0 if lower_share(c, r) >= 0.25 else 0.0,
    max_tokens=10,
    MODEL
)
"""


def task_file(d: Path, model: str | None = None) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    line = f"model={model!r}," if model else ""
    (d / "task.py").write_text(TASK.replace("MODEL", line))
    return d / "task.py"


# -- the parser ---------------------------------------------------------------------


def test_train_defaults_are_the_trainers():
    a = cli.parser().parse_args(["train", "t.py"])
    d = trainer.TrainArgs(model="m", out=Path("o"))
    assert (a.steps, a.minutes, a.prompts, a.group) == (200, 0.0, 32, 8)
    assert (a.lr, a.temperature, a.micro, a.seed) == (3e-6, 1.0, 4, 0)
    assert (a.eval_limit, a.devices, a.model, a.out) == (0, "auto", None, None)
    assert a.no_save is False and a.no_constrained is False
    for name in ("steps", "minutes", "prompts", "group", "lr", "temperature"):
        assert getattr(a, name) == getattr(d, name), name
    for name in ("micro", "seed", "eval_limit", "devices"):
        assert getattr(a, name) == getattr(d, name), name
    assert type(a.minutes) is float and type(a.steps) is int


def test_the_other_commands_defaults():
    p = cli.parser()
    a = p.parse_args(["check", "t.py"])
    assert (a.prompts, a.group, a.seed, a.devices) == (64, 8, 0, "auto")
    assert a.model is None and a.out is None
    a = p.parse_args(["init", "d"])
    assert a.example == "json"
    a = p.parse_args(["eval", "r"])
    assert (a.constrained, a.strict, a.devices) == (False, False, "auto")
    a = p.parse_args(["report", "r"])
    assert a.strict is False
    a = p.parse_args(["serve", "r"])
    assert (a.port, a.host, a.device) == (8000, "127.0.0.1", None)
    assert cli.DEFAULT_MODEL == "Qwen/Qwen2.5-0.5B-Instruct"


def test_a_command_is_required(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main([])
    assert e.value.code == 2
    assert "required" in capsys.readouterr().err


def test_version(capsys):
    import rlsmith

    with pytest.raises(SystemExit) as e:
        cli.main(["--version"])
    assert e.value.code == 0
    assert capsys.readouterr().out == f"rlsmith {rlsmith.__version__}\n"


def test_the_model_is_the_flag_then_the_tasks_then_the_default():
    flag, none = SimpleNamespace(model="flag/m"), SimpleNamespace(model=None)
    has, hasnt = SimpleNamespace(model="task/m"), SimpleNamespace(model=None)
    assert cli._model(flag, has) == "flag/m"
    assert cli._model(flag, hasnt) == "flag/m"
    assert cli._model(none, has) == "task/m"
    assert cli._model(none, hasnt) == cli.DEFAULT_MODEL


# -- check --------------------------------------------------------------------------


def test_check_samples_prompts_sizes_the_pool_and_writes_its_result(
    tmp_path, capsys, monkeypatch
):
    tf = task_file(tmp_path / "t", model="tiny")  # the task names the model
    loads, pools = [], []
    real_load, real_pool = engine.load, engine.pool_blocks

    def load(model, plan, seed=0, policy=True):
        loads.append((model, seed, policy))
        return real_load(model, plan, seed, policy=policy)

    def pool(kind, rows, row_tokens):
        pools.append((kind, rows, row_tokens))
        return real_pool(kind, rows, row_tokens)

    monkeypatch.setattr(engine, "load", load)
    monkeypatch.setattr(engine, "pool_blocks", pool)
    out = tmp_path / "new" / "dir"
    argv = ["check", str(tf), "--prompts", "4", "--group", "3", "--seed", "5"]
    assert cli.main([*argv, "--devices", "cpu", "--out", str(out)]) == 0
    printed = capsys.readouterr().out

    assert loads == [("tiny", 5, False)]  # no trainable copy for a preflight
    # 4 of the 9 training prompts, drawn with the seed
    items = load_task(tf).items("train", lambda p: p)
    drawn = random.Random(5).sample(items, 4)
    longest = max(len(i.prompt.encode()) for i in drawn)
    assert pools == [("cpu", 4 * 3, longest + 10)]
    text = (out / "check.json").read_text()
    res = json.loads(text)
    assert text == json.dumps(res, indent=1)
    assert (res["prompts"], res["group"], res["model"]) == (4, 3, "tiny")
    assert res["sample"]["prompt"] in {i.prompt for i in drawn}
    assert printed == preflight.format_check(res, "tiny", "cpu") + "\n"
    assert printed.startswith("model tiny   prompts 4 x 3   devices cpu\n")

    # more prompts asked for than the task has: all of them, and --out may exist
    argv = ["check", str(tf), "--prompts", "50", "--group", "2", "--out", str(out)]
    assert cli.main([*argv, "--model", "tiny"]) == 0
    assert json.loads((out / "check.json").read_text())["prompts"] == 9
    assert pools[-1][1] == 9 * 2


def test_check_without_out_writes_nothing(tmp_path, capsys, monkeypatch):
    tf = task_file(tmp_path / "t")
    monkeypatch.chdir(tmp_path)
    assert cli.main(["check", str(tf), "--model", "tiny", "--prompts", "2"]) == 0
    assert "VERDICT: " in capsys.readouterr().out
    assert sorted(p.name for p in tmp_path.iterdir()) == ["t"]


# -- train --------------------------------------------------------------------------


def fake_train(monkeypatch, summary):
    seen = {}

    def train(task, a):
        seen.update(task=task, a=a)
        return summary

    monkeypatch.setattr(trainer, "train", train)
    monkeypatch.setattr(
        report, "write", lambda out: (Path(out) / "report.md", {"verdict": "x"})
    )
    return seen


SUMMARY = {
    "verdict": "NO CLEAR CHANGE",
    "base": 0.1,
    "tuned": 0.15,
    "diff": 0.05,
    "ci95": [-0.05, 0.15],
    "n": 20,
    "flags": [
        {"flag": "collapse", "detail": "12 of 20 completions are identical"},
        {"flag": "truncation", "detail": "30% hit max_tokens"},
    ],
}


def test_train_hands_every_flag_to_the_trainer(tmp_path, capsys, monkeypatch):
    tf = task_file(tmp_path / "t", model="task/model")
    seen = fake_train(monkeypatch, SUMMARY)
    argv = ["train", str(tf), "--steps", "7", "--minutes", "1.5", "--prompts", "3"]
    argv += ["--group", "5", "--lr", "0.01", "--temperature", "0.7", "--micro", "2"]
    argv += ["--seed", "9", "--devices", "cpu", "--eval-limit", "11"]
    argv += ["--out", str(tmp_path / "o"), "--model", "flag/model"]
    assert cli.main(argv) == 0
    assert seen["task"].name == "lower"
    assert seen["a"] == trainer.TrainArgs(
        model="flag/model",
        out=tmp_path / "o",
        steps=7,
        minutes=1.5,
        prompts=3,
        group=5,
        lr=0.01,
        temperature=0.7,
        micro=2,
        seed=9,
        devices="cpu",
        eval_limit=11,
        save=True,
        constrained=True,
        task_file=tf,
    )
    assert capsys.readouterr().out == (
        "\nVERDICT: NO CLEAR CHANGE  held-out 0.100 -> 0.150 "
        "(+0.050, 95% [-0.050, +0.150], n=20)\n"
        "flag: collapse: 12 of 20 completions are identical\n"
        "flag: truncation: 30% hit max_tokens\n"
        f"report: {tmp_path / 'o' / 'report.md'}\n"
    )


def test_train_defaults_the_model_and_the_run_directory(tmp_path, capsys, monkeypatch):
    tf = task_file(tmp_path / "t", model="task/model")
    seen = fake_train(monkeypatch, {**SUMMARY, "flags": []})
    assert cli.main(["train", str(tf), "--no-save", "--no-constrained"]) == 0
    a = seen["a"]
    assert a.model == "task/model"  # the task's, when no --model
    assert a.out == Path("runs/lower")  # runs/<task name>, when no --out
    assert a.save is False and a.constrained is False
    assert (a.steps, a.prompts, a.minutes) == (200, 32, 0.0)
    out = capsys.readouterr().out
    assert "flag:" not in out and out.endswith("report: runs/lower/report.md\n")
    # neither the flag nor the task names a model: the default
    seen = fake_train(monkeypatch, {**SUMMARY, "flags": []})
    assert cli.main(["train", str(task_file(tmp_path / "u"))]) == 0
    assert seen["a"].model == cli.DEFAULT_MODEL


# -- eval ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    d = tmp_path_factory.mktemp("climut")
    tf = task_file(d)
    out = d / "run"
    argv = ["train", str(tf), "--model", "tiny", "--steps", "2", "--prompts", "2"]
    assert cli.main([*argv, "--group", "2", "--seed", "4", "--out", str(out)]) == 0
    return out


def evals(run: Path, name: str = "evals.jsonl") -> list[dict]:
    return [json.loads(x) for x in (run / name).read_text().splitlines()]


def test_eval_prints_each_row_and_rewrites_reeval(run, capsys, monkeypatch):
    loads, pools = [], []
    real_load, real_pool = engine.load, engine.pool_blocks

    def load(model, plan, seed=0, policy=True):
        loads.append((model, seed, policy))
        return real_load(model, plan, seed, policy=policy)

    def pool(kind, rows, row_tokens):
        pools.append((kind, rows, row_tokens))
        return real_pool(kind, rows, row_tokens)

    monkeypatch.setattr(engine, "load", load)
    monkeypatch.setattr(engine, "pool_blocks", pool)
    capsys.readouterr()
    assert cli.main(["eval", str(run), "--devices", "cpu"]) == 0
    lines = capsys.readouterr().out.splitlines()
    base, tuned = evals(run)
    s = json.loads((run / "summary.json").read_text())
    lo, hi = s["ci95"]
    assert lines == [
        f"base: {base['summary']['accuracy']:.3f} on 12 held-out items",
        f"tuned: {tuned['summary']['accuracy']:.3f} on 12 held-out items",
        f"VERDICT: {s['verdict']}  held-out {s['base']:.3f} -> {s['tuned']:.3f} "
        f"({s['diff']:+.3f}, 95% [{lo:+.3f}, {hi:+.3f}], n=12)",
        "matches the training run's evaluation, item by item (base, tuned)",
    ]
    # the base model by id, then the run's own model/; the run's seed; no policy
    assert loads == [("tiny", 4, False), (str(run / "model"), 4, False)]
    assert pools == [("cpu", 12, 3 + 10)] * 2  # "h11" is 3 tokens, max_tokens 10
    re = evals(run, "reeval.jsonl")
    assert [(r["name"], r["step"]) for r in re] == [("base", 0), ("tuned", 0)]
    # a second eval replaces the file, it does not append to it
    assert cli.main(["eval", str(run)]) == 0
    assert len(evals(run, "reeval.jsonl")) == 2


def test_eval_says_which_row_differs_and_strict_fails(run, capsys):
    path = run / "evals.jsonl"
    saved = path.read_text()
    rows = evals(run)
    rows[1]["solved"][0] = 1 - rows[1]["solved"][0]
    was = sum(rows[1]["solved"]) / 12
    try:
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        capsys.readouterr()
        assert cli.main(["eval", str(run)]) == 0  # reported, not an error
        out = capsys.readouterr().out
        assert out.splitlines()[-1] == (
            "differs from the training run: tuned: 1 of 12 items scored "
            f"differently (it recorded {was:.3f})"
        )
        assert "matches the training run" not in out
        assert cli.main(["eval", str(run), "--strict"]) == 1
    finally:
        path.write_text(saved)
    assert cli.main(["eval", str(run), "--strict"]) == 0


@pytest.mark.parametrize("have", ["task.py", "model", ""])
def test_eval_needs_both_the_task_and_the_model(tmp_path, capsys, have):
    (tmp_path / "config.json").write_text(json.dumps({"model": "tiny", "args": {}}))
    if have == "task.py":
        task_file(tmp_path)
    elif have == "model":
        (tmp_path / "model").mkdir()
    assert cli.main(["eval", str(tmp_path)]) == 1
    assert capsys.readouterr().out == (
        f"{tmp_path} has no task.py or model/ (was it trained with --no-save?)\n"
    )
    assert not (tmp_path / "reeval.jsonl").exists()


# -- report -------------------------------------------------------------------------


def test_report_prints_the_file_it_wrote(run, capsys):
    capsys.readouterr()
    assert cli.main(["report", str(run)]) == 0
    assert capsys.readouterr().out == (run / "report.md").read_text() + "\n"
    assert cli.main(["report", str(run), "--strict"]) == 0  # it has a verdict


def test_report_strict_fails_only_without_a_verdict(run, tmp_path, capsys):
    half = tmp_path / "half"
    half.mkdir()
    (half / "config.json").write_text((run / "config.json").read_text())
    (half / "evals.jsonl").write_text(
        (run / "evals.jsonl").read_text().splitlines()[0] + "\n"
    )
    assert cli.main(["report", str(half)]) == 0
    assert "**Run incomplete:**" in capsys.readouterr().out
    assert cli.main(["report", str(half), "--strict"]) == 1
    assert (half / "report.md").exists()  # still written


# -- serve and export ---------------------------------------------------------------


def test_model_dir_is_the_runs_model_or_the_target_itself(tmp_path):
    assert cli._model_dir("Qwen/Qwen2.5-0.5B") == "Qwen/Qwen2.5-0.5B"
    assert cli._model_dir(str(tmp_path)) == str(tmp_path)
    (tmp_path / "model").mkdir()
    assert cli._model_dir(str(tmp_path)) == str(tmp_path)  # no config.json in it
    (tmp_path / "model" / "config.json").write_text("{}")
    assert cli._model_dir(str(tmp_path)) == str(tmp_path / "model")


@pytest.fixture
def served(monkeypatch):
    """The vendored server's entry point, replaced by a recorder."""
    import rlsmith._vendor.nanoserve as pkg

    calls = []
    fake = SimpleNamespace(result=None)
    fake.main = lambda: (calls.append(list(sys.argv)), fake.result)[1]
    monkeypatch.setitem(sys.modules, "rlsmith._vendor.nanoserve.serve", fake)
    monkeypatch.setattr(pkg, "serve", fake, raising=False)
    monkeypatch.setattr(sys, "argv", ["before"])
    return fake, calls


def test_serve_passes_the_model_port_and_host(served, tmp_path):
    fake, calls = served
    assert cli.main(["serve", "some/model"]) == 0  # the server returned None
    assert calls[-1] == ["rlsmith serve", "--model", "some/model", "--port", "8000"] + [
        "--host",
        "127.0.0.1",
    ]
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.json").write_text("{}")
    fake.result = 3
    argv = ["serve", str(tmp_path), "--port", "9001", "--host", "0.0.0.0"]
    assert cli.main([*argv, "--device", "cpu"]) == 3  # the server's own status
    assert calls[-1] == [
        "rlsmith serve",
        "--model",
        str(tmp_path / "model"),  # a run directory serves its model/
        "--port",
        "9001",
        "--host",
        "0.0.0.0",
        "--device",
        "cpu",
    ]


def model_dir(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "config.json").write_text('{"dtype": "float32"}')
    (path / "model.safetensors").write_bytes(b"weights")
    return path


def test_export_copies_a_runs_model(tmp_path, capsys):
    src = model_dir(tmp_path / "run" / "model")
    dst = tmp_path / "exported"
    assert cli.main(["export", str(tmp_path / "run"), str(dst)]) == 0
    assert capsys.readouterr().out.startswith(f"exported {src} -> {dst} (HF ")
    assert sorted(p.name for p in dst.iterdir()) == ["config.json", "model.safetensors"]
    assert (dst / "model.safetensors").read_bytes() == b"weights"
    # a model directory itself can be exported too
    assert cli.main(["export", str(src), str(tmp_path / "again")]) == 0
    assert (tmp_path / "again" / "config.json").exists()


def test_export_never_overwrites_and_needs_a_saved_model(tmp_path, capsys):
    model_dir(tmp_path / "run" / "model")
    dst = tmp_path / "there"
    dst.mkdir()
    assert cli.main(["export", str(tmp_path / "run"), str(dst)]) == 1
    assert capsys.readouterr().out == f"{dst} exists; not overwriting\n"
    assert list(dst.iterdir()) == []
    empty = tmp_path / "empty"
    empty.mkdir()
    assert cli.main(["export", str(empty), str(tmp_path / "x")]) == 1
    assert capsys.readouterr().out == f"no saved model under {empty}\n"
    assert not (tmp_path / "x").exists()


@pytest.mark.xfail(
    strict=True,
    reason="cmd_export always prints 'fp16', but a model trained on a CPU is "
    "saved in fp32 (trainer.save_model takes the engine's dtype; CLAUDE.md, "
    "'Models are saved in the engine's dtype'). The message is wrong for every "
    "CPU run. Reported, not fixed here: this change is tests only.",
)
def test_export_names_the_dtype_the_model_was_saved_in(tmp_path, capsys):
    import torch

    trainer.save_model(
        _tiny.tiny_model(), _tiny.ByteTokenizer(), tmp_path / "m", torch.float32
    )
    assert json.loads((tmp_path / "m" / "config.json").read_text())["dtype"] == (
        "float32"
    )
    assert cli.main(["export", str(tmp_path / "m"), str(tmp_path / "out")]) == 0
    assert "fp16" not in capsys.readouterr().out
