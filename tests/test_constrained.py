"""Schema-constrained decoding through the product path, on the tiny model."""

from __future__ import annotations

import json

import jsonschema
import pytest
import torch

from rlsmith import _tiny, cli, engine, evaluate
from rlsmith._vendor.nanoserve.rl.rollout import NanoserveRollout
from rlsmith._vendor.nanoserve.server.request import SamplingParams
from rlsmith.examples import json_extract as ex

PROMPTS = [list(b"order: "), list(b"an event in Lisbon "), list(b"x")]


def _backend(seed=0):
    runner = _tiny.tiny_runner(_tiny.tiny_model(seed))
    return runner, engine.backend(runner, (), 1024)


def test_unconstrained_path_matches_the_vendored_generate():
    params = SamplingParams(max_tokens=24, temperature=0.0)
    runner, be = _backend()
    mine, _ = be.generate(PROMPTS, 2, params, constraints=[None] * len(PROMPTS))
    runner2 = _tiny.tiny_runner(_tiny.tiny_model(0))
    ref = NanoserveRollout(runner2, num_blocks=1024, block_size=16, stops=())
    theirs, _ = ref.generate(PROMPTS, 2, params)
    assert mine == theirs
    with pytest.raises(ValueError):
        be.generate(PROMPTS, 1, params, constraints=[None])


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_constrained_rows_are_schema_valid_json(temperature):
    torch.manual_seed(0)
    runner, be = _backend()
    maskers = engine.Maskers(runner.tokenizer, runner.eos_id)
    kinds = list(ex.SCHEMAS)
    cons = [maskers.get(ex.SCHEMAS[k]) for k in kinds]
    assert maskers.get(ex.SCHEMAS[kinds[0]]) is cons[0]  # compiled once
    assert maskers.get(None) is None
    params = SamplingParams(max_tokens=200, temperature=temperature)
    comps, st = be.generate(PROMPTS, 2, params, constraints=cons)
    assert st.extra["broken_constraints"] == 0
    for i, c in enumerate(comps):
        text = runner.tokenizer.decode(c, skip_special_tokens=True)
        jsonschema.validate(json.loads(text), ex.SCHEMAS[kinds[i // 2]])
    # the same rows without the constraint are not JSON (a random model)
    plain, _ = be.generate(PROMPTS, 2, params)
    with pytest.raises(ValueError):
        json.loads(runner.tokenizer.decode(plain[0], skip_special_tokens=True))


def test_train_adds_the_constrained_rows_and_eval_reproduces_them(tmp_path, capsys):
    d = tmp_path / "t"
    cli.main(["init", str(d), "--example", "json"])
    run = tmp_path / "run"
    args = ["train", str(d / "task.py"), "--model", "tiny", "--steps", "1"]
    args += ["--prompts", "2", "--group", "2", "--eval-limit", "6", "--out", str(run)]
    assert cli.main(args) == 0
    evals = [json.loads(x) for x in (run / "evals.jsonl").read_text().splitlines()]
    names = [e["name"] for e in evals]
    assert names == ["base", "base+constrained", "tuned", "tuned+constrained"]
    by = {e["name"]: e for e in evals}
    # valid JSON earns the 0.1 schema credit on every row; plain rows earn 0
    assert min(by["base+constrained"]["reward"]) >= 0.1 - 1e-9
    assert max(by["base"]["reward"]) == 0.0
    summary = json.loads((run / "summary.json").read_text())
    assert set(summary["constrained"]["accuracy"]) == set(names)
    assert summary["constrained"]["constrained_alone"]["n"] == 6
    assert "## Constrained decoding" in (run / "report.md").read_text()
    assert (run / "task.py").exists()
    capsys.readouterr()
    assert cli.main(["eval", str(run), "--constrained", "--strict"]) == 0
    assert "matches the training run" in capsys.readouterr().out
    re = [json.loads(x) for x in (run / "reeval.jsonl").read_text().splitlines()]
    for e in re:  # the saved model reproduces every completion's score
        assert e["metric"] == by[e["name"]]["metric"], e["name"]
        assert e["reward"] == by[e["name"]]["reward"], e["name"]


def test_no_constrained_flag_and_schemaless_tasks_skip_it(tmp_path):
    d = tmp_path / "t"
    cli.main(["init", str(d), "--example", "json"])
    run = tmp_path / "run"
    args = ["train", str(d / "task.py"), "--model", "tiny", "--steps", "1", "--no-save"]
    args += ["--prompts", "2", "--group", "2", "--eval-limit", "4", "--out", str(run)]
    assert cli.main([*args, "--no-constrained"]) == 0
    evals = [json.loads(x) for x in (run / "evals.jsonl").read_text().splitlines()]
    assert [e["name"] for e in evals] == ["base", "tuned"]
    assert json.loads((run / "summary.json").read_text())["constrained"] is None
    assert cli.main(["eval", str(run)]) == 1  # nothing saved to re-score


def test_compare_is_paired_and_refuses_other_items():
    def rec(name, solved):
        n = len(solved)
        keys = [f"k{i}" for i in range(n)]
        z = [0] * n
        return evaluate.EvalRecord(0, name, keys, solved, z, z, z, z, 0.0, [""] * n)

    a, b = rec("base", [0] * 40), rec("base+constrained", [1] * 20 + [0] * 20)
    c = evaluate.compare(a, b)
    assert c["diff"] == 0.5 and c["ci95"][0] > 0
    b.keys = b.keys[::-1]
    with pytest.raises(ValueError):
        evaluate.compare(a, b)
    assert evaluate.constrained_summary({"base": a}) is None
