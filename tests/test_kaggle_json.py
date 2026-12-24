"""The Kaggle kernel script's budget and guards (no GPU needed)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOCATION_S = 1.5 * 3600  # Control, week of 2026-12-26 (docs/json_t4.md)


def _script():
    spec = importlib.util.spec_from_file_location(
        "kaggle_json", ROOT / "scripts" / "kaggle_json.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_both_sessions_with_their_hard_stops_fit_the_allocation():
    k = _script()
    total = sum(cfg["session_s"] + 60 for cfg in k.SETTINGS.values())
    assert total <= ALLOCATION_S, total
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
