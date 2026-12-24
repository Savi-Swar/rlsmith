"""The vendored nanoserve code is upstream's, byte for byte, apart from the
recorded import rewrite (DECISIONS.md, D-S-1)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "src" / "rlsmith" / "_vendor" / "nanoserve"
META = json.loads((VENDOR / "VENDORED.json").read_text())


def _vendor_tool():
    spec = importlib.util.spec_from_file_location("vendor", ROOT / "scripts/vendor.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_every_vendored_file_matches_its_recorded_upstream_hash():
    tool = _vendor_tool()
    assert META["files"], "empty manifest"
    for path, want in META["files"].items():
        src = tool.unrewrite((VENDOR / path).read_text())
        assert hashlib.sha256(src.encode()).hexdigest() == want, path


def test_no_unlisted_python_files_in_the_vendor_tree():
    listed = set(META["files"]) | {"__init__.py"}
    found = {str(p.relative_to(VENDOR)) for p in VENDOR.rglob("*.py")}
    assert found == listed


def test_no_import_escapes_to_the_top_level_packages():
    for p in VENDOR.rglob("*.py"):
        for line in p.read_text().splitlines():
            s = line.strip()
            for top in ("server", "rl", "serve"):
                assert not s.startswith((f"from {top}.", f"from {top} import")), (p, s)
                assert not s.startswith(f"import {top}"), (p, s)


def test_rewrite_round_trips():
    tool = _vendor_tool()
    src = "from server.request import X\n    from rl import grpo\nimport serve\nx = 'from server.y'\n"
    assert tool.unrewrite(tool.rewrite(src)) == src
    assert "rlsmith._vendor.nanoserve.server.request" in tool.rewrite(src)


def test_against_the_pinned_commit_in_a_local_clone():
    repo = os.environ.get("NANOSERVE_REPO")
    if not repo:
        # CI's vendor job sets REQUIRE_UPSTREAM_CHECK, so a lost variable
        # fails there; a skip would read as a pass
        assert not os.environ.get("REQUIRE_UPSTREAM_CHECK"), "NANOSERVE_REPO unset"
        pytest.skip("set NANOSERVE_REPO to a nanoserve clone")
    tool = _vendor_tool()
    for path in META["files"]:
        up = subprocess.run(
            ["git", "-C", repo, "show", f"{META['sha']}:{path}"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert tool.unrewrite((VENDOR / path).read_text()) == up, path


def test_the_licence_ships_with_the_vendored_code():
    lic = (VENDOR / "LICENSE").read_text()
    assert lic.startswith("MIT License") and "Savitur Swarup" in lic
    assert "MIT" in META["license"]
    assert "MIT License" in (VENDOR / "__init__.py").read_text()
    pyproject = (ROOT / "pyproject.toml").read_text()
    assert "src/rlsmith/_vendor/nanoserve/LICENSE" in pyproject  # in the wheel
