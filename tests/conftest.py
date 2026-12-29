"""Suite-wide test setup."""

from __future__ import annotations

import os

import pytest


@pytest.fixture(autouse=True)
def _no_git_env(monkeypatch):
    """A git hook (the pre-push gate) exports GIT_DIR and friends, which
    would point every `git -C <tmp repo>` a test runs at the outer repo."""
    for k in [k for k in os.environ if k.startswith("GIT_")]:
        monkeypatch.delenv(k)
