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
