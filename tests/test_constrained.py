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


def _stats(st):
    return (st.steps, st.generated_tokens, st.completion_tokens, st.prompt_tokens)


@pytest.mark.parametrize(
    "blocks, stops, temperature",
    [(1024, (), 0.0), (6, (), 0.0), (6, ("e",), 0.0), (6, (), 1.0)],
)
def test_no_constraints_is_the_vendored_generate(blocks, stops, temperature):
    """Tokens and counters equal the vendored generate's: with room for every
    row, with a pool that holds two rows at a time, with a stop text, and
    sampling from the same seed."""
    params = SamplingParams(max_tokens=24, temperature=temperature)
    runner = _tiny.tiny_runner(_tiny.tiny_model(0))
    be = engine.backend(runner, stops, blocks)
    torch.manual_seed(5)
    mine, st = be.generate(PROMPTS, 2, params, constraints=[None] * len(PROMPTS))
    runner2 = _tiny.tiny_runner(_tiny.tiny_model(0))
    ref = NanoserveRollout(runner2, num_blocks=blocks, block_size=16, stops=stops)
    torch.manual_seed(5)
    theirs, st2 = ref.generate(PROMPTS, 2, params)
    assert mine == theirs
    assert _stats(st) == _stats(st2)
    assert st.extra["broken_constraints"] == 0
    with pytest.raises(ValueError, match="one constraint"):
        be.generate(PROMPTS, 1, params, constraints=[None])


def _valid(runner, tokens, schema) -> bool:
    try:
        jsonschema.validate(
            json.loads(runner.tokenizer.decode(tokens, skip_special_tokens=True)),
            schema,
        )
    except (ValueError, jsonschema.ValidationError):
        return False
    return True


@pytest.mark.parametrize("blocks", [1024, 30])
def test_each_row_gets_its_own_prompts_constraint(blocks):
    """Rows are matched to prompts by request id: with two rows per prompt,
    a pool that admits rows in several waves, and on a second call (whose
    ids no longer start at 0)."""
    runner = _tiny.tiny_runner(_tiny.tiny_model(0))
    be = engine.backend(runner, (), blocks)
    maskers = engine.Maskers(runner.tokenizer, runner.eos_id)
    order, event = ex.SCHEMAS["order"], ex.SCHEMAS["event"]
    params = SamplingParams(max_tokens=200, temperature=0.0)
    plain, _ = be.generate(PROMPTS, 2, params)
    for cons in ([order, None, event], [event, order, None]):  # two calls
        comps, st = be.generate(
            PROMPTS, 2, params, constraints=[maskers.get(c) for c in cons]
        )
        assert st.extra["broken_constraints"] == 0
        for j, c in enumerate(comps):
            schema = cons[j // 2]
            if schema is None:  # untouched: the plain run's row
                assert c == plain[j], j
                continue
            other = event if schema is order else order
            assert _valid(runner, c, schema), j
            assert not _valid(runner, c, other), j
    # the batch's own add is back, so a plain call attaches nothing
    assert "add" not in vars(be.state)
    again, _ = be.generate(PROMPTS, 2, params)
    assert again == plain


def test_the_wrapper_is_removed_when_generate_raises_and_logprobs_pass_through():
    runner = _tiny.tiny_runner(_tiny.tiny_model(0))
    maskers = engine.Maskers(runner.tokenizer, runner.eos_id)
    one = maskers.get(ex.SCHEMAS["order"])
    small = engine.backend(runner, (), 2)  # no row fits
    with pytest.raises(RuntimeError, match="does not fit the KV pool"):
        small.generate(
            PROMPTS, 1, SamplingParams(max_tokens=200), constraints=[one] * 3
        )
    assert "add" not in vars(small.state)
    # logprobs come from the vendored generate, constrained or not
    be = engine.backend(_tiny.tiny_runner(_tiny.tiny_model(0)), (), 1024)
    params = SamplingParams(max_tokens=40, temperature=1.0, logprobs=True)
    comps, st = be.generate(PROMPTS, 2, params, constraints=[one, None, one])
    assert [len(x) for x in st.logprobs] == [len(c) for c in comps]
    assert all(lp <= 0.0 for row in st.logprobs for lp in row)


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
    assert summary["constrained_error"] is None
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
    with pytest.raises(evaluate.BrokenConstraint, match="1 constrained rows left"):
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


def test_a_broken_constraint_costs_the_constrained_rows_not_the_run(
    tmp_path, monkeypatch
):
    from rlsmith._vendor.nanoserve.server import constrained as vc

    def advance(self, token_id):
        self.used += 1
        self.done = self.broken = True

    monkeypatch.setattr(vc.TokenConstraint, "advance", advance)
    d = tmp_path / "t"
    cli.main(["init", str(d), "--example", "json"])
    run = tmp_path / "run"
    args = ["train", str(d / "task.py"), "--model", "tiny", "--steps", "1"]
    args += ["--prompts", "2", "--group", "2", "--eval-limit", "4", "--out", str(run)]
    assert cli.main(args) == 0
    names = [
        json.loads(x)["name"] for x in (run / "evals.jsonl").read_text().splitlines()
    ]
    assert names == ["base", "tuned"]  # no record for a row that broke
    s = json.loads((run / "summary.json").read_text())
    assert s["verdict"] in ("IMPROVED", "NO CLEAR CHANGE", "WORSE")
    assert s["constrained"] is None
    assert [e.split(":")[0] for e in s["constrained_error"]] == [
        "base+constrained",
        "tuned+constrained",
    ]
    assert "4 constrained rows left the schema" in s["constrained_error"][0]
    assert (run / "model" / "model.safetensors").exists()
    text = (run / "report.md").read_text()
    assert "## Verdict:" in text
    assert "Not reported: a constrained row left its schema" in text
    assert "- tuned+constrained: 4 constrained rows left the schema" in text
