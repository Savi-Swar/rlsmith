"""The Kaggle kernel script's budget and guards (no GPU needed)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Control, week of 2026-12-26: 1.5 h, raised to 3.0 h at 23:02Z on 12-29
ALLOCATION_S = 3.0 * 3600
# the two sessions already run, by their kernel logs (docs/json_t4.md)
USED_S = 778 + 2042.6


def _script():
    spec = importlib.util.spec_from_file_location(
        "kaggle_json", ROOT / "scripts" / "kaggle_json.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_seeds_session_with_its_hard_stop_fits_what_is_left():
    k = _script()
    assert USED_S + k.SETTINGS["seeds"]["session_s"] + 60 <= ALLOCATION_S
    # the first two sessions fitted the first 1.5 h with their hard stops
    first = sum(k.SETTINGS[m]["session_s"] + 60 for m in ("rehearsal", "scored"))
    assert first <= 1.5 * 3600
    for mode, cfg in k.SETTINGS.items():
        # the training budget and its cap fit inside the session
        assert cfg["minutes"] * 60 < cfg["caps"]["train"] < cfg["session_s"], mode
        assert set(cfg["caps"]) == {"install", "check", "train", "eval", "serve"}
    assert k.SETTINGS["scored"]["eval_limit"] == 0  # every held-out item
    assert k.SETTINGS["rehearsal"]["minutes"] < k.SETTINGS["scored"]["minutes"]


def test_refuses_to_run_without_a_pinned_commit_and_mode(capsys):
    k = _script()
    assert k.SHA == "__SHA__" and k.MODE == "__MODE__"  # placeholders in the repo
    assert k.main() == 2
    assert "set SHA and MODE" in capsys.readouterr().out


def test_caps_shrink_to_what_is_left_of_the_session(monkeypatch):
    k = _script()
    cfg = k.SETTINGS["rehearsal"]
    monkeypatch.setattr(k, "T0", k.time.time() - cfg["session_s"] + 100)
    assert 99 <= k.cap("train", cfg) <= 100
    monkeypatch.setattr(k, "T0", k.time.time() - cfg["session_s"] - 5)
    assert k.cap("train", cfg) == 1.0


def test_every_rlsmith_command_the_kernel_runs_parses():
    from rlsmith import cli

    k = _script()
    ap = cli.parser()
    for mode, cfg in k.SETTINGS.items():
        a = ap.parse_args(k.train_args(cfg, 3, "/r"))
        assert (a.minutes, a.seed, a.out) == (cfg["minutes"], 3, "/r"), mode
        assert a.eval_limit == cfg["eval_limit"] and not a.no_constrained
    a = ap.parse_args(k.check_args(3))
    assert a.seed == 3 and a.out.endswith("/check") and (a.prompts, a.group) == (64, 8)
    a = ap.parse_args(k.eval_args("/r"))
    assert (a.run, a.constrained, a.strict) == ("/r", True, True)
    a = ap.parse_args(k.serve_args("/r"))
    assert (a.target, a.port) == ("/r", k.PORT)
    ap.parse_args(["init", "task", "--example", "json"])
    # the script builds its command lines from these functions only
    src = (ROOT / "scripts" / "kaggle_json.py").read_text()
    for name in ("check_args(SEED)", "train_args(cfg, SEED, run)", "eval_args(run)"):
        assert name in src, name
    assert "serve_args(run)" in src


def test_the_install_line_cannot_take_the_cpu_only_torch_source():
    """`uv pip install git+<repo>` applies [tool.uv.sources] and gives
    CPU-only torch on Linux; the kernel installs with pip."""
    k = _script()
    cmd = k.install_cmd("a" * 40)
    assert "uv pip install" not in cmd
    assert f"{k.VENV}/bin/python -m pip install" in cmd
    assert "uv venv -q --seed" in cmd  # --seed puts pip in the venv
    assert f"git+{k.REPO_URL}@{'a' * 40}" in cmd
    assert "install_cmd(SHA)" in (ROOT / "scripts" / "kaggle_json.py").read_text()
    # the pin this guards against is still in pyproject, and says so
    text = (ROOT / "pyproject.toml").read_text()
    assert "pytorch-cpu" in text and "--no-sources" in text
    for cfg in k.SETTINGS.values():
        assert cfg["gpus"] == 2  # Kaggle's 2x T4: one for rollouts, one to train


def test_the_install_part_fails_when_torch_sees_too_few_gpus():
    import subprocess
    import sys

    import torch

    k = _script()
    have = torch.cuda.device_count()
    ok = subprocess.run([sys.executable, "-c", k.gpu_check(have)], capture_output=True)
    assert ok.returncode == 0 and b"TORCH" in ok.stdout and b"devices" in ok.stdout
    short = subprocess.run(
        [sys.executable, "-c", k.gpu_check(have + 1)], capture_output=True, text=True
    )
    assert short.returncode == 1
    assert f"needs {have + 1} GPUs and torch sees {have}" in short.stderr
    src = (ROOT / "scripts" / "kaggle_json.py").read_text()
    assert "gpu_check(cfg['gpus'])" in src


SEEDS_PIN = "b" * 40


def fake_shell(k, tmp_path, fail_train=(), fail_eval=()):
    """Stands in for k.sh: records each command and its cap, and writes what
    the real rlsmith command would leave behind, from its arguments."""
    calls = []

    def sh(cmd, cap_s, log, cwd=None):
        calls.append((log, cmd, cap_s))
        argv = cmd.split()
        if " train " in f" {cmd} ":
            run = Path(argv[argv.index("--out") + 1])
            seed = int(argv[argv.index("--seed") + 1])
            run.mkdir(parents=True)
            (run / "model").mkdir()
            (run / "model" / "weights.bin").write_bytes(b"x")
            n = int(argv[argv.index("--steps") + 1]) if "--steps" in argv else 200
            rows = [
                {
                    "step_s": 9.0,
                    "reward_mean": 0.9,
                    "accuracy": 0.9,
                    "completion_len_mean": 60.0,
                    "groups_learning": 3,
                    "mem_gb": {"0": 10.0, "1": 3.0},
                }
                for _ in range(n)
            ]
            (run / "steps.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows)
            )
            (run / "summary.json").write_text(json.dumps({"verdict": "IMPROVED"}))
            (run / "config.json").write_text(json.dumps({"args": {"seed": seed}}))
            (run / "evals.jsonl").write_text(json.dumps({"summary": {"n": 300}}) + "\n")
            return (1 if seed in fail_train else 0), 1.0
        if " eval " in f" {cmd} ":
            run = Path(argv[argv.index("eval") + 1])
            (run / "reeval.jsonl").write_text(
                json.dumps({"summary": {"n": 300}}) + "\n"
            )
            seed = int(run.name.removeprefix("run_s")) if "_s" in run.name else -1
            return (1 if seed in fail_eval else 0), 1.0
        if log == "check.log":
            (Path(k.OUT) / "check").mkdir(parents=True, exist_ok=True)
            (Path(k.OUT) / "check" / "check.json").write_text('{"verdict": "GO"}')
        return 0, 1.0

    return sh, calls


def run_seeds_mode(monkeypatch, tmp_path, **fail):
    k = _script()
    monkeypatch.setattr(k, "SHA", SEEDS_PIN)
    monkeypatch.setattr(k, "MODE", "seeds")
    monkeypatch.setattr(k, "OUT", str(tmp_path / "out"))
    monkeypatch.setattr(k, "BUNDLE", str(tmp_path / "b.tar.gz"))
    monkeypatch.setattr(k, "WORK", str(tmp_path / "work"))
    monkeypatch.setattr(k, "out", lambda cmd: "")
    sh, calls = fake_shell(k, tmp_path, **fail)
    monkeypatch.setattr(k, "sh", sh)
    rc = k.main()
    res = json.loads((tmp_path / "out" / "final.result.json").read_text())
    return k, rc, res, calls


def test_the_seeds_settings_fit_a_slow_seed_at_its_budget():
    k = _script()
    cfg = k.SETTINGS["seeds"]
    assert cfg["seeds"] == (0, 1, 2) and cfg["steps"] == 80
    assert cfg["eval_limit"] == 0  # every held-out item
    # a seed stopped by its minute budget, plus model loads and four evals
    # (~2 min), plus its eval cap: all three fit after install and check
    slow_seed = cfg["minutes"] * 60 + 120 + cfg["caps"]["eval"]
    worst = cfg["caps"]["install"] + cfg["caps"]["check"] + 3 * slow_seed
    assert worst <= cfg["session_s"]
    assert cfg["minutes"] * 60 + 120 < cfg["caps"]["train"]


def test_the_seeds_train_command_parses_with_its_step_budget():
    from rlsmith import cli

    k = _script()
    cfg = k.SETTINGS["seeds"]
    a = cli.parser().parse_args(k.train_args(cfg, 2, "/r"))
    assert (a.steps, a.minutes, a.seed, a.out) == (80, 25, 2, "/r")
    assert a.eval_limit == 0 and not a.no_constrained
    # the other modes keep their command lines (no --steps)
    assert "--steps" not in k.train_args(k.SETTINGS["scored"], 1, "/r")


def test_seeds_mode_trains_and_rescores_each_seed_in_turn(monkeypatch, tmp_path):
    k, rc, res, calls = run_seeds_mode(monkeypatch, tmp_path)
    assert rc == 0
    logs = [c[0] for c in calls]
    assert logs == [
        "install.log",
        "check.log",
        "train_s0.log",
        "eval_s0.log",
        "train_s1.log",
        "eval_s1.log",
        "train_s2.log",
        "eval_s2.log",
    ]
    for log, cmd, cap_s in calls:
        if log.startswith("train_s"):
            assert "--steps 80 " in cmd
            # the train cap, not the eval cap (the session is young here)
            assert cap_s == k.SETTINGS["seeds"]["caps"]["train"] == 1800
            assert f"--seed {log[7]} " in cmd and f"run_s{log[7]}" in cmd
        if log.startswith("eval_s"):
            assert "--constrained --strict" in cmd
            assert cap_s == k.SETTINGS["seeds"]["caps"]["eval"] == 300
    assert res["mode"] == "seeds" and res["sha"] == SEEDS_PIN
    assert res["seeds_planned"] == [0, 1, 2]
    assert sorted(res["seeds"]) == ["0", "1", "2"]
    for s in "012":
        rec = res["seeds"][s]
        assert rec["steps"]["n"] == 80 and rec["summary"]["verdict"] == "IMPROVED"
        assert rec["reeval"] == [{"n": 300}]
        assert res["parts"][f"train_s{s}"]["rc"] == 0
        assert res["parts"][f"eval_s{s}"]["rc"] == 0
        assert not (tmp_path / "out" / f"run_s{s}" / "model").exists()
    assert "serve" not in res["parts"] and "train" not in res["parts"]
    assert "total_min" in res


def test_a_failed_seed_does_not_stop_the_next(monkeypatch, tmp_path):
    k, rc, res, calls = run_seeds_mode(monkeypatch, tmp_path, fail_train=(1,))
    assert rc == 1
    logs = [c[0] for c in calls]
    assert "eval_s1.log" not in logs and logs[-2:] == ["train_s2.log", "eval_s2.log"]
    assert res["parts"]["train_s1"]["rc"] == 1
    assert res["parts"]["eval_s2"]["rc"] == 0
    _, rc, res, _ = run_seeds_mode(monkeypatch, tmp_path / "e", fail_eval=(0,))
    assert rc == 1 and res["parts"]["eval_s0"]["rc"] == 1
    assert res["parts"]["eval_s2"]["rc"] == 0


def test_the_scored_mode_record_keeps_its_layout(monkeypatch, tmp_path):
    """The seeds mode shares train_record with the scored path: the scored
    record still has the fields bench/json_t4_summary.py reads."""
    k = _script()
    monkeypatch.setattr(k, "SHA", SEEDS_PIN)
    monkeypatch.setattr(k, "MODE", "scored")
    monkeypatch.setattr(k, "OUT", str(tmp_path / "out"))
    monkeypatch.setattr(k, "BUNDLE", str(tmp_path / "b.tar.gz"))
    monkeypatch.setattr(k, "WORK", str(tmp_path / "work"))
    monkeypatch.setattr(k, "out", lambda cmd: "")
    sh, calls = fake_shell(k, tmp_path)
    monkeypatch.setattr(k, "sh", sh)
    k.main()
    res = json.loads((tmp_path / "out" / "final.result.json").read_text())
    assert [c[0] for c in calls] == [
        "install.log",
        "check.log",
        "train.log",
        "eval.log",
        "serve.log",
    ]
    assert "--steps" not in calls[2][1] and "--minutes 30 " in calls[2][1]
    assert res["summary"]["verdict"] == "IMPROVED" and res["steps"]["n"] == 200
    assert set(res["steps"]) >= {"n", "step_s", "accuracy", "groups_learning"}
    assert "config" in res and "evals" in res and "reeval" in res
    assert "seeds" not in res and set(res["parts"]) == {
        "install",
        "check",
        "train",
        "eval",
        "serve",
    }
