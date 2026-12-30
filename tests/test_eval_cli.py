"""`rlsmith eval` scores the run's own saved model: a run where training
changed which held-out items are solved, so the tuned row cannot be the base
model's."""

from __future__ import annotations

import json

import pytest

from rlsmith import cli

TASK = """
import rlsmith as rs


def lower_share(text, row):
    return sum(c.islower() and c.isascii() for c in text) / max(1, len(text))


task = rs.Task(
    name="lower",
    data={
        "train": [{"q": f"q{i}"} for i in range(16)],
        "heldout": [{"q": f"h{i}"} for i in range(12)],
    },
    prompt=lambda r: r["q"],
    reward=lower_share,
    metric=lambda c, r: 1.0 if lower_share(c, r) >= 0.25 else 0.0,
    max_tokens=12,
)
"""


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    d = tmp_path_factory.mktemp("evalcli")
    (d / "task.py").write_text(TASK)
    out = d / "run"
    args = ["train", str(d / "task.py"), "--model", "tiny", "--steps", "20"]
    args += ["--prompts", "4", "--group", "8", "--lr", "3e-3", "--micro", "16"]
    assert cli.main([*args, "--out", str(out)]) == 0
    return out


def _rows(path):
    return {e["name"]: e for e in map(json.loads, path.read_text().splitlines())}


def test_eval_rescores_the_saved_model_not_the_base(run, capsys):
    trained = _rows(run / "evals.jsonl")
    # the premise: training changed which items are solved
    assert trained["base"]["solved"] != trained["tuned"]["solved"]
    capsys.readouterr()
    assert cli.main(["eval", str(run), "--strict"]) == 0
    text = capsys.readouterr().out
    assert "matches the training run's evaluation, item by item (base, tuned)" in text
    re = _rows(run / "reeval.jsonl")
    assert list(re) == ["base", "tuned"]
    for name in ("base", "tuned"):
        assert re[name]["solved"] == trained[name]["solved"], name
        assert re[name]["metric"] == trained[name]["metric"], name
        assert re[name]["reward"] == trained[name]["reward"], name
    # the verdict line is base against tuned, with the run's own numbers
    s = json.loads((run / "summary.json").read_text())
    assert s["base"] != s["tuned"]
    assert (
        f"VERDICT: {s['verdict']}  held-out {s['base']:.3f} -> {s['tuned']:.3f}" in text
    )
    assert f"({s['tuned'] - s['base']:+.3f}," in text


def test_eval_refuses_a_task_whose_held_out_items_are_not_the_runs(run, capsys):
    split = json.loads((run / "split.json").read_text())
    try:
        changed = dict(split, heldout=[*split["heldout"], "not-a-key"])
        (run / "split.json").write_text(json.dumps(changed))
        capsys.readouterr()
        assert cli.main(["eval", str(run)]) == 1
        assert (
            "held-out items differ from the run's split.json" in capsys.readouterr().out
        )
        assert not (run / "reeval.jsonl").exists()
        # the same items in another order are not the run's split either
        changed = dict(split, heldout=split["heldout"][::-1])
        (run / "split.json").write_text(json.dumps(changed))
        assert cli.main(["eval", str(run)]) == 1
    finally:
        (run / "split.json").write_text(json.dumps(split))
    assert cli.main(["eval", str(run), "--strict"]) == 0


def test_eval_needs_the_saved_model_and_task(run, tmp_path, capsys):
    bare = tmp_path / "bare"
    bare.mkdir()
    (bare / "config.json").write_text((run / "config.json").read_text())
    assert cli.main(["eval", str(bare)]) == 1
    assert "has no task.py or model/" in capsys.readouterr().out


def test_eval_reads_a_pre_01_text_seed_as_a_number(tmp_path, monkeypatch):
    """Every committed Kaggle record wrote "seed": "3"; eval must hand the
    engine the number, through runconfig, not the text."""
    from rlsmith import engine

    (tmp_path / "task.py").write_text(TASK)
    (tmp_path / "model").mkdir()
    (tmp_path / "split.json").write_text(json.dumps({"heldout": []}))
    (tmp_path / "config.json").write_text(
        json.dumps({"model": "tiny", "args": {"seed": "3", "save": "True"}})
    )
    seen = []

    class Stop(Exception):
        pass

    def fake_load(model, plan, seed, policy):
        seen.append(seed)
        raise Stop

    monkeypatch.setattr(engine, "load", fake_load)
    with pytest.raises(Stop):
        cli.main(["eval", str(tmp_path)])
    assert seen == [3] and type(seen[0]) is int
