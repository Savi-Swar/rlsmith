"""trainer.py at its edges: the wall budget on a scripted clock, the run
directory's files, the defaults, and save_model. Written from the survivors
of the mutation sweep (docs/mutation.md)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import rlsmith as rs
from rlsmith import _tiny, engine, trainer
from rlsmith import evaluate as E


def lower_share(text: str, row: dict) -> float:
    return sum(c.islower() and c.isascii() for c in text) / max(1, len(text))


def task(train=16, heldout=12, max_tokens=12, **kw):
    return rs.Task(
        name="lower",
        data={
            "train": [{"q": f"q{i}"} for i in range(train)],
            "heldout": [{"q": f"h{i}"} for i in range(heldout)],
        },
        prompt=lambda r: r["q"],
        reward=kw.pop("reward", lower_share),
        metric=lambda c, r: 1.0 if lower_share(c, r) >= 0.25 else 0.0,
        max_tokens=max_tokens,
        **kw,
    )


def quiet(*_):
    pass


def args(out, **kw):
    base = dict(model="tiny", out=out, steps=2, prompts=2, group=2, save=False)
    return trainer.TrainArgs(**{**base, **kw})


def jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()]


# -- the wall budget -------------------------------------------------------------

START = 1000.0  # the clock does not start at zero


def budget_run(tmp_path, monkeypatch, walls, base_seconds=20.0, **kw):
    """A tiny run on a scripted clock: step s ends `walls[s]` seconds after
    the first step started, and the base evaluation took `base_seconds`."""
    ticks = iter([START, *[START + w for w in walls]])
    monkeypatch.setattr(
        trainer, "time", SimpleNamespace(perf_counter=lambda: next(ticks))
    )
    real = E.evaluate

    def timed(*a, **k):
        r = real(*a, **k)
        r.seconds = base_seconds
        return r

    monkeypatch.setattr(E, "evaluate", timed)
    logs: list[str] = []
    out = tmp_path / "run"
    s = trainer.train(task(), args(out, steps=12, **kw), log=logs.append)
    return s, jsonl(out / "steps.jsonl"), logs


EVEN = [10.0 * k for k in range(1, 14)]  # every step takes 10 s


def test_budget_stops_when_the_next_step_and_the_final_eval_would_not_fit(
    tmp_path, monkeypatch
):
    # reserve = 20 * 1.5 + 30 = 60 s; budget = 2 min = 120 s.
    # after step 4: 50 + 10 + 60 = 120, not over: one more step.
    # after step 5: 60 + 10 + 60 = 130 > 120: stop.
    s, steps, logs = budget_run(tmp_path, monkeypatch, EVEN, minutes=2.0)
    assert s["steps"] == 6 and [r["step"] for r in steps] == [0, 1, 2, 3, 4, 5]
    assert [r["wall_s"] for r in steps] == EVEN[:6]
    assert s["train_wall_s"] == 70.0  # the clock's next reading, from the start
    assert "budget: stopping after step 5 (2 min)" in logs


def test_budget_stops_as_soon_as_the_sum_passes_the_budget(tmp_path, monkeypatch):
    # after step 4: 50.5 + 50.5 / 5 + 60 = 120.6 > 120: stop, where reserves
    # of 59 s or a 122 s budget would have gone on
    walls = [10.0, 20.0, 30.0, 40.0, 50.5, 60.0, 70.0, 80.0]
    s, steps, _ = budget_run(tmp_path, monkeypatch, walls, minutes=2.0)
    assert s["steps"] == 5 and steps[-1]["wall_s"] == 50.5


def test_budget_reserve_scales_with_the_base_evaluation(tmp_path, monkeypatch):
    # a 40 s base evaluation: reserve 90 s. after step 1: 20 + 10 + 90 = 120,
    # not over; after step 2: 130: stop
    s, _, _ = budget_run(tmp_path, monkeypatch, EVEN, base_seconds=40.0, minutes=2.0)
    assert s["steps"] == 3


def test_no_budget_runs_every_step_however_long_they_take(tmp_path, monkeypatch):
    slow = [1e6 * k for k in range(1, 14)]
    s, steps, logs = budget_run(tmp_path, monkeypatch, slow)  # minutes: the default
    assert s["steps"] == 12 and len(steps) == 12
    assert not [x for x in logs if x.startswith("budget")]


def test_budget_minutes_are_minutes(tmp_path, monkeypatch):
    # 1.5 min = 90 s: after step 1, 20 + 10 + 60 = 90, not over; after step 2: stop
    s, _, logs = budget_run(tmp_path, monkeypatch, EVEN, minutes=1.5)
    assert s["steps"] == 3
    assert "budget: stopping after step 2 (1.5 min)" in logs


# -- defaults ----------------------------------------------------------------------


def test_trainargs_defaults():
    a = trainer.TrainArgs(model="m", out=Path("o"))
    got = {f: getattr(a, f) for f in a.__dataclass_fields__}
    assert got == {
        "model": "m",
        "out": Path("o"),
        "steps": 200,
        "minutes": 0.0,
        "prompts": 32,
        "group": 8,
        "lr": 3e-6,
        "temperature": 1.0,
        "clip": 0.2,
        "micro": 4,
        "seed": 0,
        "devices": "auto",
        "eval_limit": 0,
        "num_blocks": None,
        "save": True,
        "constrained": True,
        "task_file": None,
    }
    assert type(a.save) is bool and type(a.constrained) is bool


# -- the run directory ---------------------------------------------------------------


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """One saved tiny run with 60 held-out items, in a directory whose
    parent does not exist yet."""
    out = tmp_path_factory.mktemp("trainer") / "not" / "yet" / "run"
    logs: list[str] = []
    t = task(heldout=60)
    src = out.parent.parent.parent / "task.py"
    src.write_text("# the task file\n")
    a = args(out, steps=3, save=True, eval_limit=55, task_file=src, seed=3)
    a.devices = "cpu"
    s = trainer.train(t, a, log=logs.append)
    return SimpleNamespace(out=out, s=s, logs=logs, task=t, args=a, src=src)


def test_the_run_directory_is_made_with_its_parents(run):
    assert sorted(p.name for p in run.out.iterdir()) == [
        "config.json",
        "evals.jsonl",
        "model",
        "samples.jsonl",
        "split.json",
        "steps.jsonl",
        "summary.json",
        "task.py",
    ]


def test_an_existing_empty_directory_is_a_fine_place_for_a_run(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    (out / "check.json").write_text("{}")  # `rlsmith check --out` was here first
    s = trainer.train(task(), args(out, steps=1), log=lambda *_: None)
    assert s["steps"] == 1 and (out / "check.json").exists()
    assert not (out / "model").exists()  # save=False
    assert not (out / "task.py").exists()  # no task_file given


def test_config_json_records_the_run(run):
    text = (run.out / "config.json").read_text()
    cfg = json.loads(text)
    assert text == json.dumps(cfg, indent=1)  # one line per value: diffable
    assert cfg["rlsmith"] == rs.__version__ and cfg["task"] == "lower"
    assert cfg["model"] == "tiny" and cfg["model_revision"] is None
    assert cfg["devices"] == {"train": "cpu", "roll": "cpu", "kind": "cpu"}
    assert cfg["train_items"] == 16
    assert cfg["heldout_items"] == 55  # eval_limit cut 60 to 55
    assert cfg["cfg"]["grad_checkpointing"] is False  # the tiny model: off
    assert cfg["cfg"]["prompts"] == 2 and cfg["cfg"]["steps"] == 3
    assert cfg["cfg"]["max_tokens"] == 12 and cfg["cfg"]["seed"] == 3
    assert cfg["args"]["task_file"] == str(run.src)


def test_grad_checkpointing_is_on_for_every_model_but_tiny(tmp_path, monkeypatch):
    seen = {}
    from rlsmith._vendor.nanoserve.rl import train as vtrain

    real = vtrain.Config

    def spy(**kw):
        seen.update(kw)
        return real(**kw)

    monkeypatch.setattr(vtrain, "Config", spy)
    # a model directory a tiny run saved loads as a real model would
    saved = tmp_path / "saved"
    trainer.train(task(), args(saved, save=True, steps=1), log=lambda *_: None)
    assert seen["grad_checkpointing"] is False
    a = args(tmp_path / "again", model=str(saved / "model"), steps=1)
    trainer.train(task(), a, log=lambda *_: None)
    assert seen["grad_checkpointing"] is True


def test_split_json_and_eval_limit(run):
    keys = json.loads((run.out / "split.json").read_text())["heldout"]
    every = [i.key for i in run.task.items("heldout", lambda p: p)]
    assert len(every) == 60 and keys == every[:55]  # the first 55, in order
    base, tuned = jsonl(run.out / "evals.jsonl")
    assert base["keys"] == tuned["keys"] == keys


def test_evals_record_the_step_they_were_taken_at(run):
    base, tuned = jsonl(run.out / "evals.jsonl")
    assert (base["name"], base["step"]) == ("base", 0)
    assert (tuned["name"], tuned["step"]) == ("tuned", 3)  # after 3 steps
    assert base["kept"] == tuned["kept"] == 50


def test_samples_are_the_first_fifty_heldout_items(run):
    samples = jsonl(run.out / "samples.jsonl")
    base, tuned = jsonl(run.out / "evals.jsonl")
    assert len(samples) == 50  # of 55 evaluated
    items = run.task.items("heldout", lambda p: p)
    for i, s in enumerate(samples):
        assert s == {
            "key": items[i].key,
            "prompt": items[i].prompt,
            "base": base["completions"][i],
            "tuned": tuned["completions"][i],
            "base_metric": base["metric"][i],
            "tuned_metric": tuned["metric"][i],
        }


def test_summary_json_is_the_returned_summary(run):
    text = (run.out / "summary.json").read_text()
    assert json.loads(text) == run.s
    assert text == json.dumps(run.s, indent=1)
    assert run.s["steps"] == 3
    assert run.s["constrained"] is None  # no json_schema: no constrained rows
    assert run.s["constrained_error"] is None  # None, not an empty list
    assert run.s["train_wall_s"] > 0
    steps = jsonl(run.out / "steps.jsonl")
    walls = [r["wall_s"] for r in steps]
    assert 0 < walls[0] < walls[1] < walls[2] <= run.s["train_wall_s"]
    assert all("mem_gb" not in r for r in steps) or torch.cuda.is_available()


def test_the_task_file_is_copied_into_the_run(run):
    assert (run.out / "task.py").read_text() == "# the task file\n"


def test_the_log_names_each_evaluation(run):
    base = next(x for x in run.logs if x.startswith("base: "))
    tuned = next(x for x in run.logs if x.startswith("tuned: "))
    rec = jsonl(run.out / "evals.jsonl")[0]["summary"]
    lo, hi = rec["ci95"]
    assert base == (
        f"base: {rec['accuracy']:.3f} [{lo:.3f}, {hi:.3f}] solved on 55 held-out "
        f"items, reward {rec['reward_mean']:.3f}, len {rec['mean_len']:.0f} "
        f"({rec['seconds']:.1f}s)"
    )
    assert " solved on 55 held-out items, reward " in tuned
    assert "evaluating the base model on 55 held-out items" in run.logs


def test_a_task_needs_rows_in_both_splits(tmp_path):
    for k, (tr, he) in enumerate([(0, 4), (4, 0), (0, 0)]):
        with pytest.raises(ValueError, match="needs train and held-out rows"):
            trainer.train(task(train=tr, heldout=he), args(tmp_path / str(k)), quiet)
    s = trainer.train(task(train=1, heldout=1), args(tmp_path / "ok"), log=quiet)
    assert s["n"] == 1


def test_an_eval_limit_of_zero_keeps_every_heldout_item(tmp_path):
    s = trainer.train(task(heldout=7), args(tmp_path / "r", steps=1), log=quiet)
    assert s["n"] == 7


def test_the_kv_pool_is_sized_for_the_larger_of_training_and_evaluation(
    tmp_path, monkeypatch
):
    sized = []
    real = engine.backend

    def spy(runner, stops, blocks):
        sized.append(blocks)
        return real(runner, stops, blocks)

    monkeypatch.setattr(engine, "backend", spy)
    t = task(heldout=100, max_tokens=40)
    tok = _tiny.ByteTokenizer()

    def longest(n):
        return max(len(x) for x in engine.encode(tok, [f"h{i}" for i in range(n)]))

    # 2 prompts x 2 samples = 4 rows in training, 100 in evaluation: 100
    trainer.train(t, args(tmp_path / "a", steps=1, devices="cpu"), log=quiet)
    want = engine.pool_blocks("cpu", 100, longest(100) + 40)
    assert sized == [want] and want > 256  # above the floor, so the sizes show
    # 8 x 16 = 128 rows in training, 5 evaluated: 128
    a = args(tmp_path / "b", prompts=8, group=16, steps=1, devices="cpu", eval_limit=5)
    trainer.train(t, a, log=quiet)
    want = engine.pool_blocks("cpu", 128, longest(5) + 40)
    assert sized[1] == want
    assert want != engine.pool_blocks("cpu", 5, longest(5) + 40)
    assert want != engine.pool_blocks("cpu", 128, longest(5) - 40)
    # an explicit num_blocks wins
    a = args(tmp_path / "c", steps=1, devices="cpu", num_blocks=300)
    trainer.train(t, a, log=quiet)
    assert sized[2] == 300


def test_stop_strings_reach_the_backend(tmp_path, monkeypatch):
    seen = []
    real = engine.backend

    def spy(runner, stops, blocks):
        seen.append(stops)
        return real(runner, stops, blocks)

    monkeypatch.setattr(engine, "backend", spy)
    trainer.train(task(stop=("\n\n",)), args(tmp_path / "r", steps=1), log=quiet)
    assert seen == [("\n\n",)]


class _TorchWithGPUs:
    """torch as trainer.py sees it on a two-GPU machine."""

    def __init__(self):
        self.cuda = SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 2,
            max_memory_allocated=lambda i: (i + 1) * 3 * 2**29,
        )

    def __getattr__(self, name):
        return getattr(torch, name)


def test_steps_record_peak_gpu_memory_in_gib(tmp_path, monkeypatch):
    monkeypatch.setattr(trainer, "torch", _TorchWithGPUs())
    out = tmp_path / "r"
    trainer.train(task(), args(out, steps=2, devices="cpu"), log=quiet)
    assert [r["mem_gb"] for r in jsonl(out / "steps.jsonl")] == [
        {"0": 1.5, "1": 3.0}
    ] * 2


def test_steps_on_a_cpu_record_no_gpu_memory(tmp_path, monkeypatch):
    fake = _TorchWithGPUs()
    fake.cuda.is_available = lambda: False
    monkeypatch.setattr(trainer, "torch", fake)
    out = tmp_path / "r"
    trainer.train(task(), args(out, steps=1, devices="cpu"), log=quiet)
    assert "mem_gb" not in jsonl(out / "steps.jsonl")[0]


# -- seeds ---------------------------------------------------------------------------


def _steps_of(out):
    drop = ("wall_s", "step_s", "rollout_s", "update_s", "tok_per_s")
    return [
        {k: v for k, v in r.items() if not k.endswith("_s") and k not in drop}
        for r in jsonl(out / "steps.jsonl")
    ]


def test_a_run_reseeds_torch_so_the_same_seed_gives_the_same_run(tmp_path):
    # from a saved model directory: loading it does not seed anything, so the
    # sampled rollouts repeat only because train() seeds torch itself
    saved = tmp_path / "saved"
    trainer.train(task(), args(saved, save=True, steps=1), log=quiet)
    model = str(saved / "model")
    runs = []
    for k, noise in enumerate((11, 22)):
        torch.manual_seed(noise)  # whatever ran before must not matter
        out = tmp_path / f"r{k}"
        trainer.train(task(), args(out, model=model, steps=3, seed=5), log=quiet)
        runs.append(_steps_of(out))
    assert runs[0] == runs[1]
    other = tmp_path / "other"
    trainer.train(task(), args(other, model=model, steps=3, seed=6), log=quiet)
    assert _steps_of(other) != runs[0]  # the premise: the seed matters here


def test_a_run_reseeds_random_for_a_reward_that_draws_from_it(tmp_path):
    def noisy(text, row):
        return lower_share(text, row) * 0.5 + random.random() * 0.5

    runs = []
    for k, noise in enumerate((11, 22)):
        random.seed(noise)
        out = tmp_path / f"r{k}"
        trainer.train(task(reward=noisy), args(out, steps=2), log=quiet)
        runs.append([r["reward_mean"] for r in jsonl(out / "steps.jsonl")])
    assert runs[0] == runs[1]


# -- save_model ------------------------------------------------------------------------


def test_save_model_makes_parents_and_can_save_over_itself(tmp_path):
    m = _tiny.tiny_model()
    path = tmp_path / "a" / "b" / "model"
    trainer.save_model(m, _tiny.ByteTokenizer(), path, torch.float32)
    first = (path / "model.safetensors").read_bytes()
    trainer.save_model(m, _tiny.ByteTokenizer(), path, torch.float32)
    assert (path / "model.safetensors").read_bytes() == first


def test_save_model_writes_a_config_that_caches_and_ends_in_a_newline(tmp_path):
    m = _tiny.tiny_model()
    m.config.use_cache = False  # what gradient checkpointing leaves behind
    trainer.save_model(m, _tiny.ByteTokenizer(), tmp_path / "m", torch.float32)
    assert m.config.use_cache is True
    text = (tmp_path / "m" / "config.json").read_text()
    cfg = json.loads(text)
    assert text == json.dumps(cfg, indent=2) + "\n"
    assert cfg.get("use_cache", True) is True
    from transformers import AutoModelForCausalLM

    assert AutoModelForCausalLM.from_pretrained(tmp_path / "m").config.use_cache


def test_save_model_defaults_to_fp16(tmp_path):
    from safetensors import safe_open

    trainer.save_model(_tiny.tiny_model(), _tiny.ByteTokenizer(), tmp_path / "m")
    with safe_open(tmp_path / "m" / "model.safetensors", "pt") as f:
        assert {f.get_tensor(k).dtype for k in f.keys()} == {torch.float16}


def test_a_saved_run_holds_the_tokenizer_too(run):
    assert (run.out / "model" / engine._TINY_MARK).exists()
    assert (run.out / "model" / "model.safetensors").exists()
    m = engine.load(str(run.out / "model"), engine.plan_devices("cpu"), policy=False)
    assert m.policy is None and m.tokenizer("ab")["input_ids"]


def test_vendored_sha_is_the_pinned_commit():
    from importlib.resources import files

    meta = json.loads(
        (files("rlsmith._vendor.nanoserve") / "VENDORED.json").read_text()
    )
    assert trainer.vendored_sha() == meta["sha"] and len(meta["sha"]) == 40
