from __future__ import annotations

import json

import pytest

from rlsmith import cli


def test_version_and_examples(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--version"])
    assert cli.main(["examples"]) == 0
    assert "json" in capsys.readouterr().out


@pytest.mark.parametrize("example", ["json", "math", "code"])
def test_init_writes_a_loadable_task(tmp_path, example):
    from rlsmith.task import load_task

    d = tmp_path / example
    assert cli.main(["init", str(d), "--example", example]) == 0
    assert load_task(d / "task.py").name
    assert cli.main(["init", str(d), "--example", example]) == 1  # no overwrite


def test_check_train_report_on_tiny(tmp_path, capsys):
    d = tmp_path / "t"
    cli.main(["init", str(d)])
    assert (
        cli.main(
            [
                "check",
                str(d / "task.py"),
                "--model",
                "tiny",
                "--prompts",
                "3",
                "--group",
                "2",
                "--out",
                str(tmp_path / "c"),
            ]
        )
        == 0
    )
    assert "VERDICT:" in capsys.readouterr().out
    assert json.loads((tmp_path / "c" / "check.json").read_text())["verdict"]
    run = tmp_path / "run"
    rc = cli.main(
        [
            "train",
            str(d / "task.py"),
            "--model",
            "tiny",
            "--steps",
            "1",
            "--prompts",
            "2",
            "--group",
            "2",
            "--eval-limit",
            "6",
            "--out",
            str(run),
        ]
    )
    assert rc == 0
    assert "VERDICT:" in capsys.readouterr().out
    assert cli.main(["report", str(run), "--strict"]) == 0
    assert cli.main(["export", str(run), str(tmp_path / "exp")]) == 0
    assert (tmp_path / "exp" / "model.safetensors").exists()
