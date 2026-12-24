"""Vendor nanoserve's rl/ and the server/ modules it imports, unchanged.

    uv run python scripts/vendor.py --repo ~/Projects/nanoserve --sha <sha>

Reads files with `git show <sha>:<path>` (the working tree is never read),
follows every import of `server`, `rl` and `serve` (top-level and inside
functions, absolute and relative) from the roots, and writes the closure to
src/rlsmith/_vendor/nanoserve/ with one mechanical edit: absolute imports of
those top-level packages are rewritten to the vendored package path.
tests/test_vendor.py reverses the rewrite and checks each file against the
pinned blob (DECISIONS.md, D-S-1).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "src" / "rlsmith" / "_vendor" / "nanoserve"
PKG = "rlsmith._vendor.nanoserve"
TOP = ("server", "rl", "serve")
ROOTS = [
    "rl/__init__.py",
    "rl/data.py",
    "rl/evaluate.py",
    "rl/grpo.py",
    "rl/rollout.py",
    "rl/sync.py",
    "rl/tasks.py",
    "rl/train.py",
    "serve.py",
    "server/constrained.py",
]


def show(repo: Path, sha: str, path: str) -> str | None:
    p = subprocess.run(
        ["git", "-C", str(repo), "show", f"{sha}:{path}"],
        capture_output=True,
        text=True,
    )
    return p.stdout if p.returncode == 0 else None


def module_files(mod: str) -> list[str]:
    """Candidate repo paths for a dotted module name."""
    base = mod.replace(".", "/")
    return [base + ".py", base + "/__init__.py"]


def imports_of(path: str, src: str) -> set[str]:
    """Dotted names of the server/rl/serve modules a file imports."""
    pkg = path.rsplit("/", 1)[0].replace("/", ".") if "/" in path else ""
    if path.endswith("__init__.py"):
        pkg = path[: -len("/__init__.py")].replace("/", ".")
    out: set[str] = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] in TOP:
                    out.add(a.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = pkg.split(".") if pkg else []
                parts = parts[: len(parts) - (node.level - 1)]
                base = ".".join(parts + ([node.module] if node.module else []))
            else:
                base = node.module or ""
            if base.split(".")[0] not in TOP:
                continue
            out.add(base)
            for a in node.names:  # `from server import model` names a module
                out.add(f"{base}.{a.name}")
    return out


def rewrite(src: str) -> str:
    """The one edit: absolute imports of the top-level packages."""
    lines = []
    for line in src.splitlines(keepends=True):
        s = line.lstrip()
        ind = line[: len(line) - len(s)]
        for t in TOP:
            for kw in ("from ", "import "):
                if s.startswith(f"{kw}{t}.") or s.startswith(f"{kw}{t} "):
                    s = f"{kw}{PKG}.{s[len(kw) :]}"
                    break
            else:
                continue
            break
        lines.append(ind + s)
    return "".join(lines)


def unrewrite(src: str) -> str:
    return src.replace(f"from {PKG}.", "from ").replace(f"import {PKG}.", "import ")


def closure(repo: Path, sha: str) -> dict[str, str]:
    files: dict[str, str] = {}
    todo = list(ROOTS)
    while todo:
        path = todo.pop()
        if path in files:
            continue
        src = show(repo, sha, path)
        if src is None:
            raise FileNotFoundError(f"{path} at {sha}")
        files[path] = src
        for mod in imports_of(path, src):
            for cand in module_files(mod):
                if cand not in files and show(repo, sha, cand) is not None:
                    todo.append(cand)
                    break
        # a package's __init__ runs on import of any module in it
        parts = path.split("/")[:-1]
        for i in range(1, len(parts) + 1):
            init = "/".join(parts[:i]) + "/__init__.py"
            if init not in files and show(repo, sha, init) is not None:
                todo.append(init)
    return files


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--sha", required=True)
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    repo = Path(args.repo).expanduser()
    sha = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", f"{args.sha}^{{commit}}"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    files = closure(repo, sha)
    if args.dry:
        for p in sorted(files):
            print(f"{len(files[p].splitlines()):6d} {p}")
        print(sum(len(s.splitlines()) for s in files.values()), "lines")
        return 0
    if DEST.exists():
        for f in sorted(DEST.rglob("*"), reverse=True):
            f.unlink() if f.is_file() else f.rmdir()
    manifest = {}
    for path, src in sorted(files.items()):
        out = DEST / path
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rewrite(src))
        manifest[path] = hashlib.sha256(src.encode()).hexdigest()
    (DEST.parent / "__init__.py").write_text(
        '"""Vendored third-party code, kept unchanged (scripts/vendor.py)."""\n'
    )
    (DEST / "__init__.py").write_text(
        f'"""nanoserve {sha[:12]}, vendored by scripts/vendor.py (VENDORED.json).\n\n'
        "MIT License, Copyright (c) 2026 Savitur Swarup: the full text is in the\n"
        "LICENSE file next to this one and ships in the wheel. Upstream's source\n"
        "files carry no per-file headers, and they are kept byte for byte, so the\n"
        'notice lives here.\n"""\n'
    )
    lic = show(repo, sha, "LICENSE")
    if lic:
        (DEST / "LICENSE").write_text(lic)
    (DEST / "VENDORED.json").write_text(
        json.dumps(
            {
                "repo": "https://github.com/Savi-Swar/nanoserve",
                "sha": sha,
                "license": "MIT (LICENSE in this directory)",
                "rewrite": f"absolute imports of {list(TOP)} -> {PKG}.<name>",
                "files": manifest,
            },
            indent=1,
        )
        + "\n"
    )
    print(f"vendored {len(files)} files at {sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
