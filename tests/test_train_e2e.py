"""The product path end to end on the tiny CPU model: rlsmith's Task through
the vendored GRPO loop, evaluation, verdict, report and saved model."""

from __future__ import annotations

import json

import pytest

import rlsmith as rs
from rlsmith import report, trainer


def lower_share(text: str, row: dict) -> float:
    """Dense reward the tiny model can learn (nanoserve's synthetic test
    reward): the share of ASCII lowercase letters."""
    return sum(c.islower() and c.isascii() for c in text) / max(1, len(text))


def task(**kw):
    return rs.Task(
        name="lower",
        data={
            "train": [{"q": f"q{i}"} for i in range(16)],
            "heldout": [{"q": f"h{i}"} for i in range(12)],
        },
        prompt=lambda r: r["q"],
        reward=lower_share,
        metric=lambda c, r: 1.0 if lower_share(c, r) >= 0.25 else 0.0,
        max_tokens=12,
        **kw,
    )


def test_tiny_model_learns_and_the_run_directory_is_complete(tmp_path):
    out = tmp_path / "run"
    a = trainer.TrainArgs(
        model="tiny", out=out, steps=20, prompts=4, group=8, lr=3e-3, micro=16
    )
    s = trainer.train(task(), a, log=lambda *_: None)
    steps = [json.loads(x) for x in (out / "steps.jsonl").read_text().splitlines()]
    assert [r["step"] for r in steps] == list(range(20))
    first = sum(r["reward_mean"] for r in steps[:4]) / 4
    last = sum(r["reward_mean"] for r in steps[-4:]) / 4
    assert last > first + 0.10, (first, last)
    assert any(r["rows_trained"] > 0 for r in steps)
    for f in (
        "config.json",
        "split.json",
        "evals.jsonl",
        "samples.jsonl",
        "summary.json",
    ):
        assert (out / f).exists(), f
    evals = [json.loads(x) for x in (out / "evals.jsonl").read_text().splitlines()]
    assert [e["name"] for e in evals] == ["base", "tuned"]
    assert evals[0]["keys"] == evals[1]["keys"]
    assert s["verdict"] in ("IMPROVED", "NO CLEAR CHANGE", "WORSE")
    cfg = json.loads((out / "config.json").read_text())
    assert len(cfg["nanoserve_sha"]) == 40
    # args keep their types, and the one reader gives them back unchanged
    assert cfg["args"]["seed"] == a.seed and type(cfg["args"]["seed"]) is int
    assert type(cfg["args"]["save"]) is bool
    from rlsmith import runconfig

    assert runconfig.train_args(cfg) == cfg["args"]
    path, v = report.write(out)
    text = path.read_text()
    assert f"Verdict: {v['verdict']}" in text and "Rule:" in text
    # the saved model loads in plain transformers and matches the policy
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(out / "model")
    assert m.config.num_hidden_layers == 2
    # the engine's dtype on disk (fp32 on CPU; fp16 on a GPU), and the tied LM
    # head is stored once, as the embedding
    from safetensors import safe_open

    with safe_open(out / "model" / "model.safetensors", "pt") as f:
        assert "lm_head.weight" not in set(f.keys())
        assert f.get_tensor("model.embed_tokens.weight").dtype.itemsize == 4
    assert json.loads((out / "model" / "config.json").read_text())["dtype"] == "float32"
    assert m.lm_head.weight is m.model.embed_tokens.weight


def test_refuses_to_overwrite_a_run(tmp_path):
    out = tmp_path / "run"
    a = trainer.TrainArgs(
        model="tiny", out=out, steps=1, prompts=2, group=2, save=False
    )
    trainer.train(task(), a, log=lambda *_: None)
    with pytest.raises(FileExistsError):
        trainer.train(task(), a, log=lambda *_: None)


def test_minutes_budget_stops_early(tmp_path):
    a = trainer.TrainArgs(
        model="tiny",
        out=tmp_path / "r",
        steps=10_000,
        minutes=0.01,
        prompts=2,
        group=2,
        save=False,
    )
    s = trainer.train(task(), a, log=lambda *_: None)
    assert s["steps"] < 10_000


def test_reward_errors_name_the_item(tmp_path):
    def bad(text, row):
        raise KeyError("missing")

    t = task()
    t.reward = bad
    a = trainer.TrainArgs(
        model="tiny", out=tmp_path / "r", steps=1, prompts=2, group=2, save=False
    )
    with pytest.raises(Exception, match="reward raised on row"):
        trainer.train(t, a, log=lambda *_: None)


def test_save_model_fp16_keeps_the_tie_and_records_the_dtype(tmp_path):
    import torch
    from safetensors import safe_open

    from rlsmith import _tiny

    m = _tiny.tiny_model()
    trainer.save_model(m, _tiny.ByteTokenizer(), tmp_path / "m", torch.float16)
    with safe_open(tmp_path / "m" / "model.safetensors", "pt") as f:
        assert "lm_head.weight" not in set(f.keys())
        assert f.get_tensor("model.embed_tokens.weight").dtype == torch.float16
    assert (
        json.loads((tmp_path / "m" / "config.json").read_text())["dtype"] == "float16"
    )


def test_a_long_prompt_does_not_cost_vocabulary_scores(tmp_path):
    """The update runs the policy's LM head on completion tokens only, a
    chunk at a time. Scoring every position, the prompt's included, made
    memory grow with the longest prompt and ran nanoserve's MATH run out of
    a T4's memory (nanoserve PR 152)."""
    import torch

    n_prompt, n_new, micro = 900, 12, 4
    seen: list[tuple[int, ...]] = []

    def watch(module, args, output):
        # the policy's update only: the engine's copy and the evaluations
        # run without gradients
        head = isinstance(module, torch.nn.Linear) and module.out_features == 258
        if head and output.requires_grad:
            seen.append(tuple(output.shape))

    t = task()
    t.prompt = lambda r: r["q"].ljust(n_prompt, ".")
    a = trainer.TrainArgs(
        model="tiny", out=tmp_path / "run", steps=1, prompts=2, group=8, micro=micro
    )
    hook = torch.nn.modules.module.register_module_forward_hook(watch)
    try:
        trainer.train(t, a, log=lambda *_: None)
    finally:
        hook.remove()
    step = json.loads((tmp_path / "run" / "steps.jsonl").read_text().splitlines()[0])
    assert step["rows_trained"] > 0 and seen
    positions = [shape[:-1] for shape in seen]
    assert all(len(x) == 1 and x[0] <= micro * n_new for x in positions), positions
