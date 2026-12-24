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
    with pytest.raises(ValueError, match="one constraint"):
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
    assert [e["name"] for e in re] == names
    for e in re:  # the saved model reproduces every completion's score
        assert e["metric"] == by[e["name"]]["metric"], e["name"]
        assert e["reward"] == by[e["name"]]["reward"], e["name"]

    # a row that scored differently in the training run is named, and
    # --strict fails on it; the constrained rows are compared too
    lines = (run / "evals.jsonl").read_text().splitlines()
    for target in ("tuned+constrained", "base"):
        out = []
        for line in lines:
            e = json.loads(line)
            if e["name"] == target:
                e["solved"][0] = 1 - e["solved"][0]
            out.append(json.dumps(e))
        (run / "evals.jsonl").write_text("\n".join(out) + "\n")
        capsys.readouterr()
        assert cli.main(["eval", str(run), "--constrained", "--strict"]) == 1
        text = capsys.readouterr().out
        assert f"differs from the training run: {target}: 1 of 6 items" in text
        assert "matches the training run" not in text
        assert cli.main(["eval", str(run), "--constrained"]) == 0  # not strict
    # the report's three rows come from the recorded rows, each in its place
    crafted = {
        "base": [0, 0, 0, 0, 0, 0],
        "base+constrained": [1, 1, 1, 0, 0, 0],
        "tuned": [1, 0, 0, 0, 0, 0],
        "tuned+constrained": [1, 1, 1, 1, 0, 0],
    }
    out = []
    for line in lines:
        e = json.loads(line)
        e["solved"] = crafted[e["name"]]
        out.append(json.dumps(e))
    (run / "evals.jsonl").write_text("\n".join(out) + "\n")
    from rlsmith import report

    text, _ = report.build(run)
    assert "| constrained base - base | +0.500 |" in text
    assert "| tuned - constrained base | -0.333 |" in text
    assert "| tuned constrained - constrained base | +0.167 |" in text

    # without --constrained only the plain rows are re-scored and compared
    out = []
    for line in lines:
        e = json.loads(line)
        if e["name"] == "base":
            e["solved"][0] = 1 - e["solved"][0]
        out.append(json.dumps(e))
    (run / "evals.jsonl").write_text("\n".join(out) + "\n")
    capsys.readouterr()
    assert cli.main(["eval", str(run), "--strict"]) == 1
    assert "differs from the training run: base:" in capsys.readouterr().out
    (run / "evals.jsonl").write_text("\n".join(lines) + "\n")
    assert cli.main(["eval", str(run), "--strict"]) == 0
    re = [json.loads(x) for x in (run / "reeval.jsonl").read_text().splitlines()]
    assert [e["name"] for e in re] == ["base", "tuned"]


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


def test_constrained_summary_takes_each_difference_from_the_right_pair():
    def rec(name, k, n=20):
        keys = [f"k{i}" for i in range(n)]
        z = [0] * n
        solved = [1] * k + [0] * (n - k)
        return evaluate.EvalRecord(0, name, keys, solved, z, z, z, z, 0.0, [""] * n)

    by = {
        "base": rec("base", 2),
        "base+constrained": rec("base+constrained", 10),
        "tuned": rec("tuned", 6),
        "tuned+constrained": rec("tuned+constrained", 12),
    }
    cs = evaluate.constrained_summary(by)
    assert cs["accuracy"] == {
        "base": 0.1,
        "tuned": 0.3,
        "base+constrained": 0.5,
        "tuned+constrained": 0.6,
    }
    assert cs["constrained_alone"]["diff"] == pytest.approx(0.4)
    assert cs["constrained_alone"]["ci95"][0] > 0
    assert (cs["constrained_alone"]["a"], cs["constrained_alone"]["b"]) == (
        "base",
        "base+constrained",
    )
    assert cs["tuned_vs_constrained_base"]["diff"] == pytest.approx(-0.2)
    assert cs["tuned_vs_constrained_base"]["ci95"][1] < 0  # constrained base wins
    assert cs["tuned_constrained_vs_constrained_base"]["diff"] == pytest.approx(0.1)
    for name in by:  # any row missing: no summary
        assert (
            evaluate.constrained_summary({k: v for k, v in by.items() if k != name})
            is None
        )


def test_a_row_that_left_its_schema_stops_the_evaluation():
    from types import SimpleNamespace

    import rlsmith as rs
    from rlsmith.task import Item

    class Backend:
        def __init__(self, broken):
            self.broken, self.constraints = broken, None

        def generate(self, prompts, group, params, constraints=None):
            self.constraints = constraints
            st = SimpleNamespace(
                completion_tokens=0, extra={"broken_constraints": self.broken}
            )
            return [list(b"{}") for _ in prompts], st

    class OneMasker:
        def get(self, schema):
            return ("masker", schema["title"]) if schema else None

    task = rs.Task(
        name="t",
        data=[{"q": "x"}],
        prompt=lambda r: r["q"],
        reward=lambda c, r: 0.0,
        json_schema=lambda row: row.get("schema"),
    )
    items = [
        Item("a", {"q": "a", "schema": {"title": "A"}}, "ka"),
        Item("b", {"q": "b"}, "kb"),  # no schema for this row: unconstrained
    ]
    tok = _tiny.ByteTokenizer()
    ok = Backend(0)
    rec = evaluate.evaluate(
        task, items, ok, tok, 0, "base+constrained", maskers=OneMasker()
    )
    assert ok.constraints == [("masker", "A"), None]  # each item's own schema
    assert rec.keys == ["ka", "kb"]
    with pytest.raises(RuntimeError, match="1 constrained rows left the schema"):
        evaluate.evaluate(task, items, Backend(1), tok, 0, "x", maskers=OneMasker())
    plain = Backend(1)
    evaluate.evaluate(task, items, plain, tok, 0, "base")  # no maskers: no constraints
    assert plain.constraints is None


def test_rows_the_automaton_rejected_are_counted(monkeypatch):
    from rlsmith._vendor.nanoserve.server import constrained as vc

    def advance(self, token_id):  # every constrained row breaks at once
        self.used += 1
        self.done = self.broken = True

    monkeypatch.setattr(vc.TokenConstraint, "advance", advance)
    runner, be = _backend()
    maskers = engine.Maskers(runner.tokenizer, runner.eos_id)
    one = maskers.get(ex.SCHEMAS["order"])
    params = SamplingParams(max_tokens=8, temperature=0.0)
    _, st = be.generate(PROMPTS, 2, params, constraints=[one, None, one])
    assert st.extra["broken_constraints"] == 4  # two prompts x two samples
    _, st = be.generate(PROMPTS, 2, params, constraints=[None, None, None])
    assert st.extra["broken_constraints"] == 0


def test_rescore_diffs_compares_items_not_accuracy():
    def rec(name, solved, keys=None):
        n = len(solved)
        z = [0] * n
        keys = keys or [f"k{i}" for i in range(n)]
        return evaluate.EvalRecord(0, name, keys, solved, z, z, z, z, 0.0, [""] * n)

    trained = {
        "base": rec("base", [1, 0, 1, 0]).to_json(),
        "tuned": rec("tuned", [1, 1, 0, 0]).to_json(),
    }
    same = {"base": rec("base", [1, 0, 1, 0]), "tuned": rec("tuned", [1, 1, 0, 0])}
    assert evaluate.rescore_diffs(trained, same) == {}
    # the same accuracy on different items is a difference
    moved = {"base": rec("base", [0, 1, 1, 0]), "tuned": rec("tuned", [1, 1, 0, 0])}
    d = evaluate.rescore_diffs(trained, moved)
    assert list(d) == ["base"] and d["base"].startswith("2 of 4 items")
    assert "recorded 0.500" in d["base"]
    # a row the run never recorded, or recorded on other items
    extra = evaluate.rescore_diffs(trained, {"base+constrained": rec("x", [0] * 4)})
    assert "not in the training run" in extra["base+constrained"]
    other = {"base": rec("base", [1, 0, 1, 0], keys=["a", "b", "c", "d"])}
    assert "not in the training run" in evaluate.rescore_diffs(trained, other)["base"]
