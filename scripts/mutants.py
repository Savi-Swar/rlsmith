"""Mutation testing for rlsmith's core modules (docs/mutation.md).

    uv run python scripts/mutants.py list  [--modules M ...]
    uv run python scripts/mutants.py run   --out part.json [--modules M ...]
                                           [--shard i/n] [--jobs N] [--limit K]
    uv run python scripts/mutants.py orders --out orders.json [--modules M ...]
    uv run python scripts/mutants.py merge --out all.json part1.json part2.json ...
    uv run python scripts/mutants.py show  all.json [--status survived]

A mutant is one small edit to one source file: a flipped comparison, a
moved boundary, `and` for `or`, a constant off by one, a dropped `not`, a
return value replaced by None, a dropped statement, a swapped arithmetic
operator. The run applies each one to a copy of the committed tree, runs the
whole test suite against it (the module's own test files first, stopping at
the first failure) and records whether a test failed (killed), every test
passed (survived) or the time limit hit (timeout).

What keeps a result honest (each from an earlier incident):

- The tree under test is `git archive HEAD`, exported to a scratch
  directory. The working tree must be clean (commit first) and is never
  edited, so a stop at any point leaves no mutant applied.
- Python runs with -B and PYTHONDONTWRITEBYTECODE, and a `__pycache__`
  directory in the copy is an error: a same-length edit would otherwise
  reuse a stale .pyc.
- Each mutant's test run has a time limit and its own process group, killed
  as a group. A mutant that removes a bound can loop or grow without end.
- Each run has its own pytest --basetemp.
- Before any mutant, the unmutated copy must pass, and a canary (a module
  that raises on import) must fail, so the tests are known to import the
  copy and not the installed package.
- TERM and INT kill the running tests, remove the scratch copies, write the
  results so far (`complete: false`) and exit 75.
- The results file is rewritten after every mutant.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import hashlib
import io
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import tokenize
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCHEMA = 1
EXIT_STOPPED = 75

# the core paths (engine.py's GPU branches and the vendored tree are out)
MODULES = [
    "src/rlsmith/evaluate.py",
    "src/rlsmith/task.py",
    "src/rlsmith/cli.py",
    "src/rlsmith/report.py",
    "src/rlsmith/trainer.py",
    "src/rlsmith/preflight.py",
    "src/rlsmith/runconfig.py",
    "src/rlsmith/rewards/json.py",
    "src/rlsmith/rewards/code.py",
    "src/rlsmith/rewards/compose.py",
    "src/rlsmith/rewards/math.py",
]

# Test files that go first for a module (an ordering, not a filter: every
# test file runs unless one fails first). Files that do not exist are skipped.
FIRST = {
    "src/rlsmith/evaluate.py": [
        "tests/test_evaluate_mutants.py",
        "tests/test_evaluate.py",
        "tests/test_eval_run.py",
        "tests/test_train_e2e.py",
        "tests/test_eval_cli.py",
    ],
    "src/rlsmith/task.py": [
        "tests/test_task_mutants.py",
        "tests/test_task.py",
        "tests/test_evaluate.py",
        "tests/test_train_e2e.py",
    ],
    "src/rlsmith/cli.py": [
        "tests/test_cli_mutants.py",
        "tests/test_init_examples.py",
        "tests/test_eval_cli.py",
        "tests/test_cli.py",
    ],
    "src/rlsmith/report.py": [
        "tests/test_report_mutants.py",
        "tests/test_train_e2e.py",
        "tests/test_eval_cli.py",
    ],
    "src/rlsmith/trainer.py": [
        "tests/test_trainer_mutants.py",
        "tests/test_train_e2e.py",
        "tests/test_eval_cli.py",
    ],
    "src/rlsmith/preflight.py": [
        "tests/test_preflight_mutants.py",
        "tests/test_eval_run.py",
        "tests/test_evaluate.py",
    ],
    "src/rlsmith/runconfig.py": [
        "tests/test_runconfig.py",
        "tests/test_train_e2e.py",
    ],
    "src/rlsmith/rewards/json.py": [
        "tests/test_rewards_mutants.py",
        "tests/test_rewards.py",
        "tests/test_json_example.py",
    ],
    "src/rlsmith/rewards/code.py": [
        "tests/test_rewards_mutants.py",
        "tests/test_rewards.py",
        "tests/test_code_reward.py",
    ],
    "src/rlsmith/rewards/compose.py": [
        "tests/test_rewards_mutants.py",
        "tests/test_rewards.py",
    ],
    "src/rlsmith/rewards/math.py": [
        "tests/test_rewards_mutants.py",
        "tests/test_rewards.py",
    ],
}
# slow files go last for every module that does not list them
LAST = ["tests/test_cli.py", "tests/test_kaggle_json.py", "tests/test_constrained.py"]
# the mutation tool's own tests say nothing about rlsmith's modules
EXCLUDE = ["tests/test_mutants_tool.py", "tests/test_mutation_results.py"]

OPERATORS = {
    "cmp": "a comparison negated: == / !=, < / >=, <= / >, is / is not, in / not in",
    "boundary": "a boundary moved: < / <=, > / >=",
    "bool": "`and` swapped with `or`",
    "const": "a number literal plus one and minus one",
    "const_bool": "True swapped with False",
    "not": "a `not` removed",
    "neg": "a unary minus removed (non-literal operand)",
    "arith": "+ / -, * / /, // -> /, ** -> *, and the same for += -= *= /=",
    "return": "a returned expression replaced by None",
    "drop": "a statement replaced by `pass`: a call, an augmented assignment, "
    "a re-assignment, an attribute or item assignment, raise, continue, "
    "break, del",
}
EXCLUDED = [
    "docstrings and every other string literal (messages, log text, the "
    "code reward's child harness, which is a string)",
    "expressions inside f-strings (report cells, log lines)",
    "type hints",
    "import statements",
    "the first assignment of a local name (dropping it is a NameError)",
    "module-level and class-level assignments as statements (their numbers "
    "and booleans are still mutated)",
    "calls to a callback named `log` (progress text)",
    'the `if __name__ == "__main__":` block',
]

_CMP = {
    ast.Eq: "!=",
    ast.NotEq: "==",
    ast.Lt: ">=",
    ast.LtE: ">",
    ast.Gt: "<=",
    ast.GtE: "<",
    ast.Is: "is not",
    ast.IsNot: "is",
    ast.In: "not in",
    ast.NotIn: "in",
}
_BOUNDARY = {ast.Lt: "<=", ast.LtE: "<", ast.Gt: ">=", ast.GtE: ">"}
_ARITH = {
    ast.Add: "-",
    ast.Sub: "+",
    ast.Mult: "/",
    ast.Div: "*",
    ast.FloorDiv: "/",
    ast.Pow: "*",
}
_CMP_TOKENS = {"==", "!=", "<", "<=", ">", ">=", "is", "not", "in"}
_ARITH_TOKENS = {"+", "-", "*", "/", "//", "**"}


@dataclasses.dataclass(frozen=True)
class Mutant:
    file: str
    line: int  # 1-based, where the replaced text starts
    col: int  # 0-based, in bytes
    op: str
    variant: str  # what was put there, short
    start: int  # byte offsets of the replaced text
    end: int
    replacement: str
    original: str  # the affected source lines, stripped
    mutated: str

    @property
    def id(self) -> str:
        return f"{self.file}:{self.line}:{self.col}:{self.op}:{self.variant}"


class _Source:
    """A source file with byte offsets for AST and token positions."""

    def __init__(self, text: str):
        self.text = text
        self.data = text.encode()
        self.lines = text.splitlines(keepends=True)
        self.starts = [0]
        for ln in self.lines:
            self.starts.append(self.starts[-1] + len(ln.encode()))
        self.tokens = []  # (start, end, type, string)
        for t in tokenize.generate_tokens(io.StringIO(text).readline):
            if t.type in (tokenize.OP, tokenize.NAME):
                self.tokens.append(
                    (self._tok(*t.start), self._tok(*t.end), t.type, t.string)
                )

    def _tok(self, row: int, col: int) -> int:
        if row > len(self.lines):
            return len(self.data)
        return self.starts[row - 1] + len(self.lines[row - 1][:col].encode())

    def at(self, lineno: int, col: int) -> int:
        return self.starts[lineno - 1] + col

    def span(self, node: ast.AST) -> tuple[int, int]:
        return (
            self.at(node.lineno, node.col_offset),
            self.at(node.end_lineno, node.end_col_offset),
        )

    def between(self, a: int, b: int, wanted: set[str]) -> tuple[int, int] | None:
        """The byte span of the operator tokens in [a, b), or None when there
        is not exactly one run of them."""
        hit = [t for t in self.tokens if t[0] >= a and t[1] <= b and t[3] in wanted]
        if not hit:
            return None
        for x, y in zip(hit, hit[1:], strict=False):
            if self.data[x[1] : y[0]].strip():
                return None
        return hit[0][0], hit[-1][1]

    def line_of(self, off: int) -> int:
        lo, hi = 0, len(self.starts) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.starts[mid] <= off:
                lo = mid
            else:
                hi = mid - 1
        return lo + 1


def _is_main_guard(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and isinstance(node.test.left, ast.Name)
        and node.test.left.id == "__name__"
    )


def _number(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    )


class _Generator:
    def __init__(self, src: _Source, relpath: str):
        self.src = src
        self.relpath = relpath
        self.edits: list[tuple[str, str, int, int, str]] = []
        self.scopes: list[set[str]] = []  # names bound so far, per function

    # -- recording ---------------------------------------------------------

    def edit(self, op: str, variant: str, start: int, end: int, new: str) -> None:
        self.edits.append((op, variant, start, end, new))

    # -- statements --------------------------------------------------------

    def body(self, stmts: list[ast.stmt]) -> None:
        for s in stmts:
            self.stmt(s)

    def bind(self, target: ast.AST) -> None:
        if self.scopes:
            for n in ast.walk(target):
                if isinstance(n, ast.Name):
                    self.scopes[-1].add(n.id)

    def rebinds(self, targets: list[ast.expr]) -> bool:
        """Whether dropping an assignment to these targets leaves every name
        bound: attribute and item targets, and names already assigned in this
        function. Module and class level: never."""
        if not self.scopes:
            return False
        flat: list[ast.expr] = []
        for t in targets:
            flat.extend(t.elts if isinstance(t, (ast.Tuple, ast.List)) else [t])
        for t in flat:
            if isinstance(t, (ast.Attribute, ast.Subscript)):
                continue
            if isinstance(t, ast.Name) and t.id in self.scopes[-1]:
                continue
            return False
        return True

    def drop(self, node: ast.stmt) -> None:
        a, b = self.src.span(node)
        self.edit("drop", "pass", a, b, "pass")

    def stmt(self, node: ast.stmt) -> None:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if self.scopes:
                    self.scopes[-1].add((alias.asname or alias.name).split(".")[0])
            return
        if _is_main_guard(node):
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self.bind(ast.Name(id=node.name))
            for d in node.decorator_list:
                self.expr(d)
            for d in [*node.args.defaults, *node.args.kw_defaults]:
                if d is not None:
                    self.expr(d)
            a = node.args
            names = [x.arg for x in [*a.posonlyargs, *a.args, *a.kwonlyargs]]
            names += [x.arg for x in (a.vararg, a.kwarg) if x is not None]
            self.scopes.append(set(names))
            self.body(node.body)
            self.scopes.pop()
            return
        if isinstance(node, ast.ClassDef):
            for d in [*node.decorator_list, *node.bases]:
                self.expr(d)
            saved, self.scopes = self.scopes, []
            self.body(node.body)
            self.scopes = saved
            return
        if isinstance(node, ast.Expr):
            if isinstance(node.value, ast.Constant):
                return  # a docstring or a bare literal
            self.expr(node.value)
            if isinstance(node.value, ast.Call):
                f = node.value.func
                if not (isinstance(f, ast.Name) and f.id == "log"):
                    self.drop(node)
            return
        if isinstance(node, ast.Assign):
            self.expr(node.value)
            for t in node.targets:
                self.target(t)
            if self.rebinds(node.targets):
                self.drop(node)
            for t in node.targets:
                self.bind(t)
            return
        if isinstance(node, ast.AnnAssign):
            if node.value is not None:
                self.expr(node.value)
            self.target(node.target)
            self.bind(node.target)
            return
        if isinstance(node, ast.AugAssign):
            self.expr(node.value)
            self.target(node.target)
            new = _ARITH.get(type(node.op))
            if new is not None:
                a = self.src.span(node.target)[1]
                b = self.src.span(node.value)[0]
                want = {t + "=" for t in _ARITH_TOKENS}
                hit = self.src.between(a, b, want)
                if hit:
                    self.edit("arith", new + "=", hit[0], hit[1], new + "=")
            if self.scopes:
                self.drop(node)
            return
        if isinstance(node, ast.Return):
            v = node.value
            if v is not None:
                self.expr(v)
                plain = isinstance(v, ast.Constant) and (
                    v.value is None or isinstance(v.value, (bool, int, float))
                )
                if not plain:
                    a, b = self.src.span(v)
                    self.edit("return", "None", a, b, "None")
            return
        if isinstance(node, (ast.Raise, ast.Continue, ast.Break, ast.Delete)):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.expr) and not isinstance(node, ast.Delete):
                    self.expr(child)
            self.drop(node)
            return
        if isinstance(node, (ast.For, ast.AsyncFor)):
            self.expr(node.iter)
            self.bind(node.target)
            self.body(node.body)
            self.body(node.orelse)
            return
        if isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                self.expr(item.context_expr)
                if item.optional_vars is not None:
                    self.bind(item.optional_vars)
            self.body(node.body)
            return
        if isinstance(node, ast.Try):
            self.body(node.body)
            for h in node.handlers:
                if h.type is not None:
                    self.expr(h.type)
                if h.name and self.scopes:
                    self.scopes[-1].add(h.name)
                self.body(h.body)
            self.body(node.orelse)
            self.body(node.finalbody)
            return
        # if, while, assert, match and the rest: expressions, then blocks
        for _name, value in ast.iter_fields(node):
            if isinstance(value, ast.expr):
                self.expr(value)
            elif isinstance(value, list):
                for v in value:
                    if isinstance(v, ast.stmt):
                        self.stmt(v)
                    elif isinstance(v, ast.expr):
                        self.expr(v)
                    elif isinstance(v, ast.match_case):
                        self.body(v.body)

    def target(self, node: ast.expr) -> None:
        """An assignment target: its index and attribute-base expressions."""
        if isinstance(node, (ast.Tuple, ast.List)):
            for e in node.elts:
                self.target(e)
        elif isinstance(node, ast.Subscript):
            self.expr(node.value)
            self.expr(node.slice)
        elif isinstance(node, ast.Attribute):
            self.expr(node.value)

    # -- expressions -------------------------------------------------------

    def expr(self, node: ast.AST) -> None:
        if isinstance(node, ast.JoinedStr):
            return  # f-string interiors
        if isinstance(node, ast.Lambda):
            self.expr(node.body)
            return
        if isinstance(node, ast.NamedExpr):
            self.bind(node.target)
        if isinstance(node, ast.Compare):
            left = node.left
            for op, right in zip(node.ops, node.comparators, strict=True):
                a, b = self.src.span(left)[1], self.src.span(right)[0]
                hit = self.src.between(a, b, _CMP_TOKENS)
                if hit:
                    self.edit("cmp", _CMP[type(op)], *hit, _CMP[type(op)])
                    if type(op) in _BOUNDARY:
                        new = _BOUNDARY[type(op)]
                        self.edit("boundary", new, *hit, new)
                left = right
        elif isinstance(node, ast.BoolOp):
            new = "or" if isinstance(node.op, ast.And) else "and"
            for x, y in zip(node.values, node.values[1:], strict=False):
                a, b = self.src.span(x)[1], self.src.span(y)[0]
                hit = self.src.between(a, b, {"and", "or"})
                if hit:
                    self.edit("bool", new, *hit, new)
        elif isinstance(node, ast.BinOp):
            new = _ARITH.get(type(node.op))
            if new is not None:
                a, b = self.src.span(node.left)[1], self.src.span(node.right)[0]
                hit = self.src.between(a, b, _ARITH_TOKENS)
                if hit:
                    self.edit("arith", new, *hit, new)
        elif isinstance(node, ast.UnaryOp):
            a = self.src.span(node)[0]
            b = self.src.span(node.operand)[0]
            if isinstance(node.op, ast.Not):
                hit = self.src.between(a, b, {"not"})
                if hit:
                    end = hit[1]
                    while self.src.data[end : end + 1] == b" ":
                        end += 1
                    self.edit("not", "removed", hit[0], end, "")
            elif isinstance(node.op, ast.USub) and not _number(node.operand):
                hit = self.src.between(a, b, {"-"})
                if hit:
                    self.edit("neg", "removed", hit[0], hit[1], "")
        elif isinstance(node, ast.Constant):
            a, b = self.src.span(node)
            if isinstance(node.value, bool):
                new = "False" if node.value else "True"
                self.edit("const_bool", new, a, b, new)
            elif _number(node):
                for delta, name in ((1, "+1"), (-1, "-1")):
                    new = repr(node.value + delta)
                    if new.startswith("-"):
                        new = f"({new})"
                    self.edit("const", name, a, b, new)
            return
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.expr, ast.comprehension, ast.keyword)):
                self.expr(child)
            elif isinstance(child, ast.arguments):
                continue  # a lambda's own parameters

    # -- the list ----------------------------------------------------------

    def mutants(self, tree: ast.Module) -> list[Mutant]:
        self.body(tree.body)
        base = ast.dump(tree)
        out: dict[tuple[int, int, str], Mutant] = {}
        s = self.src
        for op, variant, start, end, new in self.edits:
            if (start, end, new) in out:
                continue
            data = s.data[:start] + new.encode() + s.data[end:]
            try:
                text = data.decode()
                if ast.dump(ast.parse(text)) == base:
                    continue
            except (SyntaxError, ValueError):
                continue
            l0, l1 = s.line_of(start), s.line_of(max(start, end - 1))
            head, tail = s.starts[l0 - 1], len(s.data) - s.starts[l1]
            out[(start, end, new)] = Mutant(
                file=self.relpath,
                line=l0,
                col=start - s.starts[l0 - 1],
                op=op,
                variant=variant,
                start=start,
                end=end,
                replacement=new,
                original=_squash(s.data[head : len(s.data) - tail].decode()),
                mutated=_squash(data[head : len(data) - tail].decode()),
            )
        return sorted(out.values(), key=lambda m: (m.start, m.end, m.op, m.variant))


def _squash(text: str) -> str:
    return "\n".join(ln.strip() for ln in text.strip("\n").splitlines())


def generate(text: str, relpath: str) -> list[Mutant]:
    """Every mutant of one source file, in a fixed order."""
    src = _Source(text)
    out = _Generator(src, relpath).mutants(ast.parse(text))
    if len({m.id for m in out}) != len(out):
        raise RuntimeError(f"{relpath}: two mutants share an id")
    return out


def apply(text: str, m: Mutant) -> str:
    data = text.encode()
    return (data[: m.start] + m.replacement.encode() + data[m.end :]).decode()


def shard_of(mutants: list, i: int, n: int) -> list:
    """Shard i of n (1-based), interleaved so the shards cost about the same."""
    if not 1 <= i <= n:
        raise ValueError(f"shard {i}/{n}: need 1 <= i <= n")
    return [m for k, m in enumerate(mutants) if k % n == i - 1]


# -- the tree under test -----------------------------------------------------


def git(root: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    ).stdout


def export_head(root: Path, dest: Path) -> None:
    """`git archive HEAD` into dest: the committed tree, nothing else."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    blob = subprocess.run(
        ["git", "-C", str(root), "archive", "--format=tar", "HEAD"],
        check=True,
        capture_output=True,
        env=env,
    ).stdout
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
        tar.extractall(dest, filter="data")


def clean_head(root: Path) -> str:
    """HEAD's sha, after checking nothing differs from it (commit first)."""
    dirty = git(root, "status", "--porcelain").strip()
    if dirty:
        raise SystemExit(
            "mutants: the working tree differs from HEAD; commit first\n" + dirty
        )
    return git(root, "rev-parse", "HEAD").strip()


def pycaches(tree: Path) -> list[Path]:
    return sorted(p for p in tree.rglob("__pycache__") if p.is_dir())


def order_tests(tree: Path, module: str, cfg: Config) -> list[str]:
    """Every test file, the module's own first and the slow ones last."""
    every = sorted(
        p.relative_to(tree).as_posix()
        for p in tree.glob(cfg.tests_glob)
        if p.relative_to(tree).as_posix() not in cfg.exclude
    )
    first = [t for t in cfg.first.get(module, []) if t in every]
    last = [t for t in cfg.last if t in every and t not in first]
    mid = [t for t in every if t not in first and t not in last]
    return first + mid + last


# -- running -----------------------------------------------------------------


@dataclasses.dataclass
class Config:
    root: Path
    modules: list[str]
    pythonpath: str = "src"
    tests_glob: str = "tests/test_*.py"
    first: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    last: list[str] = dataclasses.field(default_factory=list)
    exclude: list[str] = dataclasses.field(default_factory=list)
    timeout_factor: float = 4.0
    min_timeout: float = 120.0
    jobs: int = 1
    work: Path | None = None
    python: str = sys.executable


class Stopped(Exception):
    """A stop (TERM or INT) arrived: the run that was in flight says nothing."""


class Children:
    """The test processes now running, so a stop can kill every one."""

    def __init__(self):
        self.lock = threading.Lock()
        self.live: set[subprocess.Popen] = set()
        self.stopping = threading.Event()

    def kill_all(self) -> None:
        with self.lock:
            for p in list(self.live):
                kill_group(p)


def kill_group(p: subprocess.Popen) -> None:
    """KILL the child's whole process group (it leads its own session)."""
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def run_limited(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    timeout: float,
    children: Children | None = None,
) -> tuple[int | None, str, float]:
    """Run cmd in its own session with a time limit. Returns (exit status or
    None on a timeout, combined output, seconds). On a timeout, and after a
    normal exit, the whole process group is killed, so nothing the command
    started outlives it."""
    t0 = time.perf_counter()
    with tempfile.TemporaryFile() as out:
        p = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        if children is not None:
            with children.lock:
                children.live.add(p)
        try:
            rc: int | None = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            rc = None
        finally:
            kill_group(p)
            p.wait()
            if children is not None:
                with children.lock:
                    children.live.discard(p)
        out.seek(0)
        text = out.read().decode(errors="replace")
    return rc, text, time.perf_counter() - t0


def child_env(tree: Path, cfg: Config) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("GIT_", "PYTEST_", "COV_"))
    }
    env["PYTHONPATH"] = str(tree / cfg.pythonpath)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    return env


def pytest_cmd(cfg: Config, tests: list[str], basetemp: Path) -> list[str]:
    return [
        cfg.python,
        "-B",
        "-m",
        "pytest",
        "-x",
        "-q",
        "--tb=no",
        "-rfE",
        "-p",
        "no:cacheprovider",
        "--basetemp",
        str(basetemp),
        *tests,
    ]


def read_outcome(rc: int | None, output: str) -> tuple[str, str | None]:
    """(status, the test that failed) from pytest's exit status and its
    short summary. Exit 0 is survived, a timeout is timeout; exit 1 (a test
    failed) and 2 (collection stopped on an error) are killed; a crash of
    the interpreter is killed; anything else is a harness error."""
    if rc is None:
        return "timeout", None
    if rc == 0:
        return "survived", None
    who = None
    for line in output.splitlines():
        if line.startswith(("FAILED ", "ERROR ")):
            who = line.split(" - ", 1)[0].split(" ", 1)[1].strip()
            break
    if rc < 0:
        return "killed", f"crash (signal {-rc})"
    if rc in (1, 2) and who is not None:
        return "killed", who
    return "error", None


class Runner:
    def __init__(self, cfg: Config, work: Path, children: Children):
        self.cfg, self.work, self.children = cfg, work, children
        self.seq = 0
        self.seq_lock = threading.Lock()

    def tests(self, tree: Path, tests: list[str], timeout: float):
        with self.seq_lock:
            self.seq += 1
            bt = self.work / f"basetemp-{self.seq}"
        try:
            rc, out, secs = run_limited(
                pytest_cmd(self.cfg, tests, bt),
                tree,
                child_env(tree, self.cfg),
                timeout,
                self.children,
            )
        finally:
            shutil.rmtree(bt, ignore_errors=True)
        if self.children.stopping.is_set():
            raise Stopped
        made = pycaches(tree)
        if made:
            raise RuntimeError(f"bytecode was written under {tree}: {made[0]}")
        return rc, out, secs

    def mutant(self, tree: Path, m: Mutant, timeout: float) -> dict:
        path = tree / m.file
        original = path.read_bytes()
        digest = hashlib.sha256(original).hexdigest()
        path.write_bytes(apply(original.decode(), m).encode())
        try:
            rc, out, secs = self.tests(
                tree, order_tests(tree, m.file, self.cfg), timeout
            )
        finally:
            path.write_bytes(original)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"{path} was not restored")
        status, who = read_outcome(rc, out)
        rec = {
            "id": m.id,
            "file": m.file,
            "line": m.line,
            "op": m.op,
            "original": m.original,
            "mutated": m.mutated,
            "status": status,
            "killed_by": who,
            "rc": rc,
            "seconds": round(secs, 2),
        }
        if status == "error":
            rec["output_tail"] = out[-2000:]
        return rec


def all_mutants(tree: Path, modules: list[str]) -> list[Mutant]:
    out: list[Mutant] = []
    for mod in modules:
        out.extend(generate((tree / mod).read_text(), mod))
    return out


def write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    os.replace(tmp, path)


def tool_sha(tree: Path) -> str | None:
    p = tree / "scripts" / "mutants.py"
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def header(cfg: Config, head: str, tree: Path) -> dict:
    return {
        "schema": SCHEMA,
        "head": head,
        "tool_sha256": tool_sha(tree),
        "modules": {
            m: hashlib.sha256((tree / m).read_bytes()).hexdigest() for m in cfg.modules
        },
        "python": platform.python_version(),
        "platform": sys.platform,
        "jobs": cfg.jobs,
        "timeout_factor": cfg.timeout_factor,
        "min_timeout_s": cfg.min_timeout,
    }


def prepare(cfg: Config, work: Path, n: int) -> tuple[str, list[Path]]:
    head = clean_head(cfg.root)
    trees = [work / f"tree-{k}" for k in range(n)]
    for t in trees:
        export_head(cfg.root, t)
    return head, trees


def check_baseline(runner: Runner, tree: Path, cfg: Config, modules: list[str]):
    """The unmutated copy must pass, and each module's canary must fail."""
    order = order_tests(tree, "", cfg)
    rc, out, secs = runner.tests(tree, order, 3600.0)
    if rc != 0:
        raise SystemExit(
            f"mutants: the unmutated tree fails its tests (rc {rc}); no result\n"
            + out[-3000:]
        )
    timeout = max(cfg.min_timeout, cfg.timeout_factor * secs)
    base = {"rc": rc, "seconds": round(secs, 2), "timeout_s": round(timeout, 1)}
    base["summary"] = out.strip().splitlines()[-1] if out.strip() else ""
    for mod in modules:
        path = tree / mod
        original = path.read_bytes()
        path.write_bytes(b'raise RuntimeError("mutants canary")\n' + original)
        try:
            rc, out, _ = runner.tests(tree, order_tests(tree, mod, cfg), timeout)
        finally:
            path.write_bytes(original)
        if rc == 0:
            raise SystemExit(
                f"mutants: the tests pass with {mod} raising on import, so they "
                "do not import the copy; no result"
            )
    base["canaries"] = len(modules)
    return base, timeout


def run(cfg: Config, out: Path, shard: tuple[int, int], limit: int, ids: list[str]):
    children = Children()

    def stop(signum, _frame):
        children.stopping.set()
        children.kill_all()

    old = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGINT)}
    work = Path(tempfile.mkdtemp(prefix="mutants-", dir=cfg.work))
    status_before = git(cfg.root, "status", "--porcelain")
    doc: dict = {}
    try:
        head, trees = prepare(cfg, work, cfg.jobs)
        mutants = all_mutants(trees[0], cfg.modules)
        mine = shard_of(mutants, *shard)
        if ids:
            mine = [m for m in mutants if m.id in set(ids)]
        if limit:
            mine = mine[:limit]
        doc = header(cfg, head, trees[0])
        doc.update(
            shard=list(shard),
            total_mutants=len(mutants),
            shard_mutants=len(mine),
            complete=False,
            mutants=[],
        )
        write_json(out, doc)
        runner = Runner(cfg, work, children)
        mods = sorted({m.file for m in mine})
        doc["baseline"], timeout = check_baseline(runner, trees[0], cfg, mods)
        write_json(out, doc)
        print(
            f"mutants: {len(mine)} of {len(mutants)} (shard {shard[0]}/{shard[1]}), "
            f"baseline {doc['baseline']['seconds']} s, limit {timeout:.0f} s",
            flush=True,
        )
        free = list(trees)
        lock = threading.Lock()
        done: list[dict] = []
        position = {m.id: k for k, m in enumerate(mine)}

        def one(m: Mutant) -> None:
            if children.stopping.is_set():
                return
            with lock:
                tree = free.pop()
            try:
                rec = runner.mutant(tree, m, timeout)
            except Stopped:
                return  # its tests were killed by the stop, not by the mutant
            except BaseException:
                children.stopping.set()  # a harness fault: stop the others too
                children.kill_all()
                raise
            finally:
                with lock:
                    free.append(tree)
            with lock:
                done.append(rec)
                doc["mutants"] = sorted(done, key=lambda r: position[r["id"]])
                write_json(out, doc)
                print(
                    f"[{len(done)}/{len(mine)}] {rec['status']:8s} {rec['id']} "
                    f"{rec['seconds']} s {rec['killed_by'] or ''}",
                    flush=True,
                )

        with ThreadPoolExecutor(max_workers=cfg.jobs) as pool:
            futures = [pool.submit(one, m) for m in mine]
            for f in futures:
                f.result()
        if children.stopping.is_set():
            raise Stopped
        doc["complete"] = True
        write_json(out, doc)
    except Stopped:
        if doc:
            doc["stopped"] = True
            write_json(out, doc)
        print("mutants: stopped; the results so far are written", flush=True)
        return EXIT_STOPPED
    finally:
        children.kill_all()
        shutil.rmtree(work, ignore_errors=True)
        for s, h in old.items():
            signal.signal(s, h)
    if git(cfg.root, "status", "--porcelain") != status_before:
        raise SystemExit("mutants: the working tree changed during the run")
    counts = count(doc["mutants"])
    print(f"RESULT {json.dumps(counts)} complete={doc['complete']}", flush=True)
    return 3 if counts.get("error") else 0


def orders(cfg: Config, out: Path) -> int:
    """The unmutated suite in each module's test order: it must pass in
    every one, or a kill could be the order's and not the mutant's."""
    children = Children()
    work = Path(tempfile.mkdtemp(prefix="mutants-", dir=cfg.work))
    try:
        head, trees = prepare(cfg, work, 1)
        runner = Runner(cfg, work, children)
        doc = header(cfg, head, trees[0])
        doc["orders"] = {}
        bad = 0
        for mod in cfg.modules:
            order = order_tests(trees[0], mod, cfg)
            rc, text, secs = runner.tests(trees[0], order, 3600.0)
            last = text.strip().splitlines()[-1] if text.strip() else ""
            doc["orders"][mod] = {
                "rc": rc,
                "seconds": round(secs, 2),
                "summary": last,
                "first": order[:6],
            }
            bad += rc != 0
            write_json(out, doc)
            print(f"order {mod}: rc {rc} in {secs:.1f} s: {last}", flush=True)
    finally:
        children.kill_all()
        shutil.rmtree(work, ignore_errors=True)
    print(f"RESULT orders={len(cfg.modules)} failing={bad}", flush=True)
    return 1 if bad else 0


# -- reading results ---------------------------------------------------------


def count(mutants: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for m in mutants:
        out[m["status"]] = out.get(m["status"], 0) + 1
    return out


def floor_pct(num: int, den: int) -> float:
    """num/den as a percentage, rounded down to one decimal."""
    return (1000 * num // den) / 10 if den else 0.0


def summarize(doc: dict, equivalent: set[str] | frozenset = frozenset()) -> dict:
    """Per module and in total: mutants, killed (a test failed), timeouts,
    survived, equivalent (survivors on the reviewed list), and the score:
    killed plus timeouts over mutants minus equivalent, rounded down."""
    rows: dict[str, dict] = {}
    for m in doc["mutants"]:
        r = rows.setdefault(
            m["file"],
            {"mutants": 0, "killed": 0, "timeout": 0, "survived": 0, "equivalent": 0},
        )
        r["mutants"] += 1
        if m["status"] == "survived" and m["id"] in equivalent:
            r["equivalent"] += 1
        else:
            r[m["status"]] = r.get(m["status"], 0) + 1
    total = {"mutants": 0, "killed": 0, "timeout": 0, "survived": 0, "equivalent": 0}
    for r in rows.values():
        for k in total:
            total[k] += r[k]
    for r in [*rows.values(), total]:
        r["score"] = floor_pct(
            r["killed"] + r["timeout"], r["mutants"] - r["equivalent"]
        )
    return {"modules": rows, "total": total}


def merge(parts: list[Path], out: Path, orders_path: Path | None = None) -> int:
    docs = [json.loads(p.read_text()) for p in parts]
    same = ("schema", "head", "tool_sha256", "modules", "total_mutants")
    for d in docs[1:]:
        for k in same:
            if d[k] != docs[0][k]:
                raise SystemExit(f"mutants merge: parts disagree on {k!r}")
    seen: dict[str, dict] = {}
    for p, d in zip(parts, docs, strict=True):
        if not d["complete"]:
            raise SystemExit(f"mutants merge: {p} is not complete")
        for m in d["mutants"]:
            if m["id"] in seen:
                raise SystemExit(f"mutants merge: {m['id']} is in two parts")
            seen[m["id"]] = m
    if len(seen) != docs[0]["total_mutants"]:
        raise SystemExit(
            f"mutants merge: {len(seen)} results for {docs[0]['total_mutants']} mutants"
        )
    doc = {k: docs[0][k] for k in same}
    doc["operators"] = OPERATORS
    doc["excluded"] = EXCLUDED
    doc["complete"] = True
    doc["shards"] = [
        {
            "shard": d["shard"],
            "python": d["python"],
            "platform": d["platform"],
            "jobs": d["jobs"],
            "baseline": d["baseline"],
            "mutants": len(d["mutants"]),
        }
        for d in sorted(docs, key=lambda d: d["shard"])
    ]

    def where(m: dict):
        f, line, col = m["id"].split(":")[:3]
        return (list(doc["modules"]).index(f), int(line), int(col), m["id"])

    if orders_path is not None:
        o = json.loads(orders_path.read_text())
        for k in ("head", "tool_sha256", "modules"):
            if o[k] != doc[k]:
                raise SystemExit(f"mutants merge: the orders file disagrees on {k!r}")
        if any(v["rc"] != 0 for v in o["orders"].values()):
            raise SystemExit("mutants merge: a test order fails without a mutant")
        doc["orders"] = o["orders"]
    doc["mutants"] = sorted(seen.values(), key=where)
    write_json(out, doc)
    print(f"RESULT merged={len(seen)} {json.dumps(count(doc['mutants']))}")
    return 0


def show(path: Path, status: str, module: str | None) -> int:
    doc = json.loads(path.read_text())
    for m in doc["mutants"]:
        if m["status"] != status or (module and module not in m["file"]):
            continue
        print(f"{m['id']}\n  - {m['original']}\n  + {m['mutated']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--root", default=".", help="the repository")
        p.add_argument("--modules", nargs="*", default=MODULES)

    p = sub.add_parser("list", help="print every mutant")
    common(p)
    p = sub.add_parser("run", help="run mutants, writing results after each")
    common(p)
    p.add_argument("--out", required=True)
    p.add_argument("--shard", default="1/1", help="i/n, 1-based")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--limit", type=int, default=0, help="only the first K")
    p.add_argument("--ids", nargs="*", default=[], help="only these mutants")
    p.add_argument("--work", default=None, help="where the scratch copies go")
    p.add_argument("--timeout-factor", type=float, default=4.0)
    p.add_argument("--min-timeout", type=float, default=120.0)
    p = sub.add_parser("orders", help="the unmutated suite in each test order")
    common(p)
    p.add_argument("--out", required=True)
    p.add_argument("--work", default=None)
    p = sub.add_parser("merge", help="join complete shard results")
    p.add_argument("--out", required=True)
    p.add_argument("--orders", default=None, help="an `orders` result to include")
    p.add_argument("parts", nargs="+")
    p = sub.add_parser("show", help="print the mutants with one status")
    p.add_argument("results")
    p.add_argument("--status", default="survived")
    p.add_argument("--module", default=None)
    args = ap.parse_args(argv)

    if args.cmd == "merge":
        return merge(
            [Path(p) for p in args.parts],
            Path(args.out),
            Path(args.orders) if args.orders else None,
        )
    if args.cmd == "show":
        return show(Path(args.results), args.status, args.module)
    root = Path(args.root).resolve()
    if args.cmd == "list":
        for mod in args.modules:
            for m in generate((root / mod).read_text(), mod):
                print(f"{m.id}\n  - {m.original}\n  + {m.mutated}")
        return 0
    cfg = Config(
        root=root,
        modules=list(args.modules),
        first=FIRST,
        last=LAST,
        exclude=EXCLUDE,
        work=Path(args.work) if args.work else None,
    )
    if cfg.work is not None:
        cfg.work.mkdir(parents=True, exist_ok=True)
    if args.cmd == "orders":
        return orders(cfg, Path(args.out).resolve())
    i, n = (int(x) for x in args.shard.split("/"))
    cfg.jobs = max(1, args.jobs)
    cfg.timeout_factor, cfg.min_timeout = args.timeout_factor, args.min_timeout
    return run(cfg, Path(args.out).resolve(), (i, n), args.limit, args.ids)


if __name__ == "__main__":
    raise SystemExit(main())
