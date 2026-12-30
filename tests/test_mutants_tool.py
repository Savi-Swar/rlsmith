"""scripts/mutants.py: the mutant generator and the runner.

The generator tests are pure. The runner tests use a toy project in a
temporary git repository and real child processes: the time limit, the stop
on TERM and the kill of a whole process group are tested by starting
processes and checking they are gone."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "scripts" / "mutants.py"


def load():
    spec = importlib.util.spec_from_file_location("mutants_tool", TOOL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["mutants_tool"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mt():
    return load()


def gen(mt, code: str):
    return mt.generate(textwrap.dedent(code), "m.py")


def pairs(mt, code: str) -> set[tuple[str, str]]:
    return {(m.op, m.mutated) for m in gen(mt, code)}


# -- the generator -----------------------------------------------------------


def test_comparisons_are_negated_and_boundaries_moved(mt):
    got = pairs(mt, "def f(a, b):\n    return a < b\n")
    assert ("cmp", "return a >= b") in got
    assert ("boundary", "return a <= b") in got
    got = pairs(mt, "def f(a, b):\n    return a >= b\n")
    assert ("cmp", "return a < b") in got
    assert ("boundary", "return a > b") in got
    got = pairs(mt, "def f(a, b):\n    return a == b\n")
    assert ("cmp", "return a != b") in got
    assert not [p for p in got if p[0] == "boundary"]


def test_identity_and_membership_are_negated(mt):
    assert ("cmp", "return a is not None") in pairs(
        mt, "def f(a):\n    return a is None\n"
    )
    assert ("cmp", "return a is None") in pairs(
        mt, "def f(a):\n    return a is not None\n"
    )
    assert ("cmp", "return a not in b") in pairs(
        mt, "def f(a, b):\n    return a in b\n"
    )
    assert ("cmp", "return a in b") in pairs(
        mt, "def f(a, b):\n    return a not in b\n"
    )


def test_each_operator_of_a_chain_is_mutated_alone(mt):
    got = pairs(mt, "def f(x):\n    return 0 < x < 1\n")
    assert ("boundary", "return 0 <= x < 1") in got
    assert ("boundary", "return 0 < x <= 1") in got
    assert ("cmp", "return 0 >= x < 1") in got
    assert ("cmp", "return 0 < x >= 1") in got


def test_and_or_are_swapped_one_at_a_time(mt):
    got = pairs(mt, "def f(a, b, c):\n    return a and b and c\n")
    assert ("bool", "return a or b and c") in got
    assert ("bool", "return a and b or c") in got
    assert ("bool", "return a and b") in pairs(mt, "def f(a, b):\n    return a or b\n")


def test_numbers_move_by_one_both_ways(mt):
    got = pairs(mt, "def f(x):\n    return x[:16] + 0.5\n")
    assert ("const", "return x[:17] + 0.5") in got
    assert ("const", "return x[:15] + 0.5") in got
    assert ("const", "return x[:16] + 1.5") in got
    assert ("const", "return x[:16] + (-0.5)") in got
    # a negative literal: the digits move, the sign stays
    got = pairs(mt, "def f(x):\n    return x[-1]\n")
    assert ("const", "return x[-2]") in got
    assert ("const", "return x[-0]") in got
    assert not [p for p in got if p[0] == "neg"]


def test_booleans_flip(mt):
    got = pairs(mt, "def f(x, strict=True):\n    return zip(x, x, strict=False)\n")
    assert ("const_bool", "def f(x, strict=False):") in got
    assert ("const_bool", "return zip(x, x, strict=True)") in got


def test_not_is_removed_whatever_follows(mt):
    assert ("not", "return x") in pairs(mt, "def f(x):\n    return not x\n")
    assert ("not", "return (a or b)") in pairs(
        mt, "def f(a, b):\n    return not (a or b)\n"
    )
    # `not in` and `is not` are comparisons, not a `not`
    assert not [
        p for p in pairs(mt, "def f(a, b):\n    return a not in b\n") if p[0] == "not"
    ]


def test_unary_minus_is_removed_from_an_expression(mt):
    assert ("neg", "return x[k:]") in pairs(mt, "def f(x, k):\n    return x[-k:]\n")


def test_arithmetic_is_swapped(mt):
    got = pairs(mt, "def f(a, b):\n    return a * 1.5 + b // 2 - a / b ** 2\n")
    want = {
        "return a / 1.5 + b // 2 - a / b ** 2",
        "return a * 1.5 - b // 2 - a / b ** 2",
        "return a * 1.5 + b / 2 - a / b ** 2",
        "return a * 1.5 + b // 2 + a / b ** 2",
        "return a * 1.5 + b // 2 - a * b ** 2",
        "return a * 1.5 + b // 2 - a / b * 2",
    }
    assert want <= {text for op, text in got if op == "arith"}
    got = pairs(mt, "def f(a):\n    a += 1\n    return a\n")
    assert ("arith", "a -= 1") in got


def test_the_operator_is_found_between_parenthesised_operands(mt):
    got = pairs(mt, "def f(a, b):\n    return (a) < (b)\n")
    assert ("boundary", "return (a) <= (b)") in got
    got = pairs(mt, "def f(a, b):\n    return (a + 1) * (b - 1)\n")
    assert ("arith", "return (a + 1) / (b - 1)") in got
    assert ("arith", "return (a - 1) * (b - 1)") in got


def test_a_returned_expression_becomes_none(mt):
    got = pairs(mt, "def f(a):\n    return {'a': a}\n")
    assert ("return", "return None") in got
    # None and literals are left to the other operators
    for code in ("def f():\n    return None\n", "def f():\n    return 0.0\n"):
        assert not [p for p in pairs(mt, code) if p[0] == "return"]
    assert not [p for p in pairs(mt, "def f():\n    return\n")]


def test_statements_are_dropped(mt):
    code = """
    def f(out, d, xs):
        total = 0
        for x in xs:
            if x is None:
                continue
            if x < 0:
                break
            total += x
            out.append(x)
            d["k"] = x
            d.attr = x
        total = total * 2
        if not xs:
            raise ValueError("empty")
        del d["k"]
        return total
    """
    dropped = {m.original for m in gen(mt, code) if m.op == "drop"}
    assert dropped == {
        "continue",
        "break",
        "total += x",
        "out.append(x)",
        'd["k"] = x',
        "d.attr = x",
        "total = total * 2",
        'raise ValueError("empty")',
        'del d["k"]',
    }
    assert {m.mutated for m in gen(mt, code) if m.op == "drop"} == {"pass"}


def test_a_first_assignment_is_not_dropped(mt):
    code = """
    LIMIT = 3

    class C:
        size = 4

    def f(a):
        lo, hi = a
        n = len(a)
        a = sorted(a)
        return lo, hi, n, a
    """
    dropped = {m.original for m in gen(mt, code) if m.op == "drop"}
    assert dropped == {"a = sorted(a)"}  # a parameter, so already bound
    # the module's and the class's numbers are still mutated
    lines = {m.line for m in gen(mt, code) if m.op == "const"}
    assert {2, 5} <= lines


def test_a_dropped_multi_line_statement_shows_all_its_lines(mt):
    code = "def f(out):\n    out.append(\n        1,\n    )\n    return out\n"
    (m,) = [m for m in gen(mt, code) if m.op == "drop"]
    assert m.original == "out.append(\n1,\n)"
    assert m.mutated == "pass"
    assert "pass\n    return out" in mt.apply(code, m)


def test_what_is_never_mutated(mt):
    code = '''
    """Module docstring with 1 < 2 and not True."""
    from __future__ import annotations

    import os

    def f(x: list[int] = None, *, log=print) -> dict[str, int]:
        """Docstring: return 3 if x > 4."""
        y: tuple[int, int] = x
        log(f"step {x[0] + 1} of {len(x) - 1}")
        msg = f"{x[0] + 1}"
        return {"n": y, "msg": msg, "home": os.sep}

    if __name__ == "__main__":
        raise SystemExit(f(1 + 1))
    '''
    ms = gen(mt, code)
    assert {m.op for m in ms} == {"return"}, [(m.op, m.original) for m in ms]
    assert [m.mutated for m in ms] == ["return None"]


def test_bytes_and_characters_are_not_confused(mt):
    # a non-ASCII character before the operator: AST columns count bytes
    code = 'def f(a, b):\n    return "é→" if a < b else "ü"\n'
    got = pairs(mt, code)
    assert ("boundary", 'return "é→" if a <= b else "ü"') in got
    for m in mt.generate(code, "m.py"):
        ast.parse(mt.apply(code, m))


def test_ids_are_unique_stable_and_say_where(mt):
    code = "def f(a, b):\n    if a < b and b > 0:\n        return a - 1\n    return b\n"
    a, b = mt.generate(code, "pkg/m.py"), mt.generate(code, "pkg/m.py")
    assert a == b
    assert len({m.id for m in a}) == len(a)
    first = next(m for m in a if m.op == "boundary")
    assert first.id == "pkg/m.py:2:9:boundary:<="
    assert [m.start for m in a] == sorted(m.start for m in a)


def test_mutants_of_the_core_modules_compile_and_differ(mt):
    total = 0
    for mod in mt.MODULES:
        text = (ROOT / mod).read_text()
        base = ast.dump(ast.parse(text))
        ms = mt.generate(text, mod)
        assert ms, mod
        for m in ms:
            assert m.op in mt.OPERATORS
            assert m.original != m.mutated, m.id
        for m in ms[::9]:  # the generator checks every one; this is a second look
            changed = mt.apply(text, m)
            compile(changed, mod, "exec")
            assert ast.dump(ast.parse(changed)) != base, m.id
        total += len(ms)
    assert total > 500
    assert not [m for m in mt.MODULES if "_vendor" in m or m.endswith("engine.py")]


def test_shards_partition_the_list(mt):
    items = list(range(23))
    shards = [mt.shard_of(items, i, 5) for i in range(1, 6)]
    assert sorted(x for s in shards for x in s) == items
    assert max(map(len, shards)) - min(map(len, shards)) <= 1
    assert shards[0][:2] == [0, 5]  # interleaved
    for bad in ((0, 5), (6, 5)):
        with pytest.raises(ValueError):
            mt.shard_of(items, *bad)


# -- reading pytest ----------------------------------------------------------


def test_outcomes(mt):
    out = "..F\nFAILED tests/test_a.py::test_x - assert 1 == 2\n1 failed, 2 passed\n"
    assert mt.read_outcome(1, out) == ("killed", "tests/test_a.py::test_x")
    out = "ERROR tests/test_a.py - RuntimeError: boom\nInterrupted: 1 error\n"
    assert mt.read_outcome(2, out) == ("killed", "tests/test_a.py")
    assert mt.read_outcome(0, "3 passed") == ("survived", None)
    assert mt.read_outcome(None, "") == ("timeout", None)
    assert mt.read_outcome(-11, "") == ("killed", "crash (signal 11)")
    # exit statuses that say the harness, not the mutant, went wrong
    assert mt.read_outcome(4, "ERROR: file or directory not found: x")[0] == "error"
    assert mt.read_outcome(5, "no tests ran")[0] == "error"
    assert mt.read_outcome(3, "INTERNALERROR> boom")[0] == "error"
    assert mt.read_outcome(1, "no summary line")[0] == "error"


def test_the_command_writes_no_bytecode_and_has_its_own_basetemp(mt, tmp_path):
    cfg = mt.Config(root=tmp_path, modules=[])
    cmd = mt.pytest_cmd(cfg, ["tests/test_a.py"], tmp_path / "bt")
    assert cmd[1] == "-B" and "-x" in cmd
    assert cmd[cmd.index("--basetemp") + 1] == str(tmp_path / "bt")
    assert cmd[cmd.index("-p") + 1] == "no:cacheprovider"
    env = mt.child_env(tmp_path, cfg)
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env["PYTHONPATH"] == str(tmp_path / "src")
    assert not [k for k in env if k.startswith(("GIT_", "PYTEST_"))]
    (tmp_path / "a" / "__pycache__").mkdir(parents=True)
    assert mt.pycaches(tmp_path) == [tmp_path / "a" / "__pycache__"]


def test_test_order_puts_the_modules_files_first_and_slow_ones_last(mt, tmp_path):
    (tmp_path / "tests").mkdir()
    for n in ("a", "b", "c", "slow", "tool"):
        (tmp_path / "tests" / f"test_{n}.py").write_text("")
    cfg = mt.Config(
        root=tmp_path,
        modules=[],
        first={"src/m.py": ["tests/test_c.py", "tests/test_missing.py"]},
        last=["tests/test_slow.py"],
        exclude=["tests/test_tool.py"],
    )
    assert mt.order_tests(tmp_path, "src/m.py", cfg) == [
        "tests/test_c.py",
        "tests/test_a.py",
        "tests/test_b.py",
        "tests/test_slow.py",
    ]
    # an ordering, never a filter: every module runs every file
    assert sorted(mt.order_tests(tmp_path, "src/other.py", cfg)) == sorted(
        mt.order_tests(tmp_path, "src/m.py", cfg)
    )


def test_the_real_configuration_names_real_files(mt):
    for mod, files in mt.FIRST.items():
        assert mod in mt.MODULES
        assert (ROOT / mod).exists()
        assert [f for f in files if (ROOT / f).exists()], mod
    for f in mt.LAST:
        assert (ROOT / f).exists(), f
    assert "tests/test_mutants_tool.py" in mt.EXCLUDE
    cfg = mt.Config(
        root=ROOT, modules=mt.MODULES, first=mt.FIRST, last=mt.LAST, exclude=mt.EXCLUDE
    )
    every = {p.relative_to(ROOT).as_posix() for p in ROOT.glob("tests/test_*.py")}
    for mod in mt.MODULES:
        order = mt.order_tests(ROOT, mod, cfg)
        assert set(order) == every - set(mt.EXCLUDE)
        assert len(order) == len(set(order))


# -- the time limit, with real processes --------------------------------------


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # a killed child we have not waited for is a zombie: not running
    try:
        st = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
        ).stdout.strip()
    except OSError:
        return True
    return bool(st) and not st.startswith("Z")


def gone(pid: int, within: float = 10.0) -> bool:
    end = time.monotonic() + within
    while time.monotonic() < end:
        if not alive(pid):
            return True
        time.sleep(0.05)
    return False


def test_the_time_limit_kills_the_command_and_what_it_started(mt, tmp_path):
    pids = tmp_path / "pids"
    code = (
        "import os, subprocess, sys, time\n"
        "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        f"open({str(pids)!r}, 'w').write(f'{{os.getpid()}} {{c.pid}}')\n"
        "print('started', flush=True)\n"
        "time.sleep(120)\n"
    )
    t0 = time.monotonic()
    rc, out, secs = mt.run_limited(
        [sys.executable, "-c", code], tmp_path, dict(os.environ), timeout=2.0
    )
    assert rc is None  # a timeout, not an exit status
    assert "started" in out
    assert 2.0 <= secs < 30 and time.monotonic() - t0 < 30
    parent, child = (int(x) for x in pids.read_text().split())
    assert gone(parent) and gone(child)


def test_a_command_that_finishes_leaves_nothing_behind(mt, tmp_path):
    pids = tmp_path / "pids"
    code = (
        "import subprocess, sys\n"
        "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        f"open({str(pids)!r}, 'w').write(str(c.pid))\n"
        "sys.exit(7)\n"
    )
    rc, _out, _secs = mt.run_limited(
        [sys.executable, "-c", code], tmp_path, dict(os.environ), timeout=60.0
    )
    assert rc == 7
    assert gone(int(pids.read_text()))


# -- a toy project, end to end -------------------------------------------------

CALC = """\
def clamp(x, lo, hi):
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x
"""
LOOP = """\
import os


def spin(n):
    i = 0
    while i < n:
        i += 1
        if i == -1000:  # only a mutant gets here; it says which process loops
            with open(os.environ.get("TOY_PIDFILE", os.devnull), "w") as f:
                f.write(str(os.getpid()))
    return i
"""
TESTS = """\
from toy.calc import clamp
from toy.loop import spin


def test_clamp_low():
    assert clamp(-5, 0, 10) == 0


def test_clamp_mid():
    assert clamp(5, 0, 10) == 5


def test_spin():
    assert spin(3) == 3
"""


def git(repo: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    ).stdout


def make_toy(path: Path) -> Path:
    (path / "src" / "toy").mkdir(parents=True)
    (path / "tests").mkdir()
    (path / "src" / "toy" / "__init__.py").write_text("")
    (path / "src" / "toy" / "calc.py").write_text(CALC)
    (path / "src" / "toy" / "loop.py").write_text(LOOP)
    (path / "src" / "toy" / "unused.py").write_text("def f(a):\n    return a + 1\n")
    (path / "tests" / "test_calc.py").write_text(TESTS)
    git(path, "init", "-q")
    git(path, "add", "-A")
    git(path, "commit", "-q", "-m", "toy")
    return path


def toy_cfg(mt, repo: Path, work: Path, modules: list[str], limit: float = 60.0):
    work.mkdir(exist_ok=True)
    return mt.Config(
        root=repo, modules=modules, min_timeout=limit, timeout_factor=1.0, work=work
    )


@pytest.fixture(scope="module")
def toy(mt, tmp_path_factory):
    """One run of the toy's calc.py mutants, shared by the tests below."""
    base = tmp_path_factory.mktemp("toy")
    repo = make_toy(base / "repo")
    out = base / "out" / "calc.json"
    cfg = toy_cfg(mt, repo, base / "work", ["src/toy/calc.py"])
    cfg.jobs = 2  # two copies of the tree, two mutants at a time
    rc = mt.run(cfg, out, (1, 1), 0, [])
    return {"repo": repo, "out": out, "rc": rc, "base": base}


def test_a_run_kills_what_the_tests_catch_and_names_the_test(mt, toy):
    assert toy["rc"] == 0
    doc = json.loads(toy["out"].read_text())
    by = {m["id"]: m for m in doc["mutants"]}
    assert doc["complete"] is True
    assert doc["total_mutants"] == doc["shard_mutants"] == len(by) == 7
    assert doc["head"] == git(toy["repo"], "rev-parse", "HEAD").strip()
    assert doc["baseline"]["rc"] == 0 and doc["baseline"]["canaries"] == 1
    low = by["src/toy/calc.py:2:9:cmp:>="]
    assert low["status"] == "killed"
    assert low["killed_by"] == "tests/test_calc.py::test_clamp_low"
    assert (low["original"], low["mutated"]) == ("if x < lo:", "if x >= lo:")
    mid = by["src/toy/calc.py:4:9:cmp:<="]
    assert mid["killed_by"] == "tests/test_calc.py::test_clamp_mid"
    # no test reaches the upper clamp, and x == lo returns lo either way
    assert by["src/toy/calc.py:5:15:return:None"]["status"] == "survived"
    assert by["src/toy/calc.py:2:9:boundary:<="]["status"] == "survived"
    assert by["src/toy/calc.py:2:9:boundary:<="]["killed_by"] is None
    assert mt.count(doc["mutants"]) == {"killed": 4, "survived": 3}


def test_a_run_leaves_the_repository_and_the_scratch_space_clean(mt, toy):
    repo = toy["repo"]
    assert git(repo, "status", "--porcelain") == ""
    assert (repo / "src" / "toy" / "calc.py").read_text() == CALC
    assert not list(repo.rglob("__pycache__"))
    assert list((toy["base"] / "work").iterdir()) == []


def test_a_mutant_that_never_finishes_is_a_timeout(mt, toy, tmp_path, monkeypatch):
    pidfile = tmp_path / "pid"
    monkeypatch.setenv("TOY_PIDFILE", str(pidfile))
    out = tmp_path / "loop.json"
    cfg = toy_cfg(mt, toy["repo"], tmp_path / "work", ["src/toy/loop.py"], 1.5)
    (looping,) = [
        m.id for m in mt.generate(LOOP, "src/toy/loop.py") if m.mutated == "i -= 1"
    ]
    assert mt.run(cfg, out, (1, 1), 0, [looping]) == 0
    doc = json.loads(out.read_text())
    (rec,) = doc["mutants"]
    assert rec["status"] == "timeout" and rec["rc"] is None
    assert rec["seconds"] >= doc["baseline"]["timeout_s"] >= 1.5
    assert (toy["repo"] / "src" / "toy" / "loop.py").read_text() == LOOP
    # the looping test process itself is gone
    assert not pidfile.exists() or gone(int(pidfile.read_text()))


def test_term_stops_the_run_and_leaves_no_mutant_applied(mt, toy, tmp_path):
    pidfile, out, work = tmp_path / "pid", tmp_path / "t.json", tmp_path / "work"
    work.mkdir()
    (looping,) = [
        m.id for m in mt.generate(LOOP, "src/toy/loop.py") if m.mutated == "i -= 1"
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["TOY_PIDFILE"] = str(pidfile)
    cmd = [sys.executable, "-B", str(TOOL), "run", "--root", str(toy["repo"])]
    cmd += ["--modules", "src/toy/loop.py", "--ids", looping, "--out", str(out)]
    cmd += ["--work", str(work), "--min-timeout", "300"]
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        end = time.monotonic() + 60
        while time.monotonic() < end:
            if pidfile.exists() and pidfile.read_text().strip():
                break  # the mutant's test is now looping
            time.sleep(0.05)
        assert pidfile.exists(), "the looping test never started"
        test_pid = int(pidfile.read_text())
        assert alive(test_pid)
        p.send_signal(signal.SIGTERM)
        text = p.communicate(timeout=60)[0].decode()
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
    assert p.returncode == mt.EXIT_STOPPED, text
    assert gone(test_pid)
    doc = json.loads(out.read_text())
    assert doc["complete"] is False and doc["stopped"] is True
    assert doc["mutants"] == []  # a run the stop killed is not a result
    assert list(work.iterdir()) == []
    assert (toy["repo"] / "src" / "toy" / "loop.py").read_text() == LOOP
    assert git(toy["repo"], "status", "--porcelain") == ""


def test_an_uncommitted_change_is_refused(mt, tmp_path):
    repo = make_toy(tmp_path / "repo")
    (repo / "src" / "toy" / "calc.py").write_text(CALC + "\n# edited\n")
    cfg = toy_cfg(mt, repo, tmp_path / "work", ["src/toy/calc.py"])
    with pytest.raises(SystemExit, match="commit first"):
        mt.run(cfg, tmp_path / "o.json", (1, 1), 0, [])
    assert list((tmp_path / "work").iterdir()) == []


def test_a_failing_unmutated_tree_gives_no_result(mt, tmp_path):
    repo = make_toy(tmp_path / "repo")
    (repo / "tests" / "test_calc.py").write_text(TESTS.replace("== 5", "== 6"))
    git(repo, "commit", "-q", "-am", "a failing test")
    cfg = toy_cfg(mt, repo, tmp_path / "work", ["src/toy/calc.py"])
    with pytest.raises(SystemExit, match="unmutated tree fails"):
        mt.run(cfg, tmp_path / "o.json", (1, 1), 0, [])


def test_a_module_no_test_imports_gives_no_result(mt, tmp_path):
    # the canary: a module that raises on import must fail the tests, or the
    # tests are not running the copy that gets mutated
    repo = make_toy(tmp_path / "repo")
    cfg = toy_cfg(mt, repo, tmp_path / "work", ["src/toy/unused.py"])
    with pytest.raises(SystemExit, match="do not import the copy"):
        mt.run(cfg, tmp_path / "o.json", (1, 1), 0, [])


# -- merging and scoring -------------------------------------------------------


def part(shard, ids, statuses, **over):
    doc = {
        "schema": 1,
        "head": "h",
        "tool_sha256": "t",
        "modules": {"src/a.py": "x", "src/b.py": "y"},
        "total_mutants": 4,
        "python": "3.12.0",
        "platform": "linux",
        "jobs": 1,
        "baseline": {"rc": 0, "seconds": 1.0},
        "shard": shard,
        "complete": True,
        "mutants": [
            {"id": i, "file": i.split(":")[0], "status": s}
            for i, s in zip(ids, statuses, strict=True)
        ],
    }
    doc.update(over)
    return doc


IDS = ["src/a.py:2:0:cmp:<", "src/a.py:10:4:drop:pass", "src/b.py:1:0:const:+1"]
IDS.append("src/b.py:1:0:const:-1")


def write_parts(tmp_path, *docs):
    paths = []
    for k, d in enumerate(docs):
        p = tmp_path / f"p{k}.json"
        p.write_text(json.dumps(d))
        paths.append(p)
    return paths


def test_merge_joins_complete_shards_in_source_order(mt, tmp_path):
    a = part([1, 2], [IDS[3], IDS[1]], ["survived", "killed"])
    b = part([2, 2], [IDS[2], IDS[0]], ["timeout", "killed"])
    out = tmp_path / "all.json"
    assert mt.merge(write_parts(tmp_path, b, a), out) == 0
    doc = json.loads(out.read_text())
    assert [m["id"] for m in doc["mutants"]] == IDS  # line 2 before line 10
    assert doc["complete"] is True and len(doc["shards"]) == 2
    assert doc["shards"][0]["shard"] == [1, 2]
    assert doc["operators"] == mt.OPERATORS and doc["excluded"] == mt.EXCLUDED
    assert out.read_text().endswith("\n")


def test_merge_refuses_what_is_not_one_whole_sweep(mt, tmp_path):
    a = part([1, 2], IDS[:2], ["killed", "killed"])
    b = part([2, 2], IDS[2:], ["killed", "killed"])
    out = tmp_path / "all.json"
    cases = {
        "not complete": [a, {**b, "complete": False}],
        "in two parts": [a, {**b, "mutants": a["mutants"]}],
        "results for 4 mutants": [a],
        "disagree on 'head'": [a, {**b, "head": "other"}],
        "disagree on 'tool_sha256'": [a, {**b, "tool_sha256": "other"}],
        "disagree on 'modules'": [a, {**b, "modules": {"src/a.py": "z"}}],
    }
    for why, docs in cases.items():
        d = tmp_path / why.replace(" ", "_").replace("'", "")
        d.mkdir()
        with pytest.raises(SystemExit, match=why):
            mt.merge(write_parts(d, *docs), out)
    assert not out.exists()


def test_scores_round_down_and_leave_out_equivalent_survivors(mt):
    doc = {
        "mutants": [
            {"id": "a:1", "file": "a", "status": "killed"},
            {"id": "a:2", "file": "a", "status": "killed"},
            {"id": "a:3", "file": "a", "status": "survived"},
            {"id": "b:1", "file": "b", "status": "timeout"},
            {"id": "b:2", "file": "b", "status": "survived"},
            {"id": "b:3", "file": "b", "status": "survived"},
        ]
    }
    s = mt.summarize(doc)
    assert s["modules"]["a"] == {
        "mutants": 3,
        "killed": 2,
        "timeout": 0,
        "survived": 1,
        "equivalent": 0,
        "score": 66.6,  # 66.67 rounds down
    }
    assert s["modules"]["b"]["score"] == 33.3
    assert s["total"]["score"] == 50.0
    s = mt.summarize(doc, {"b:2", "a:1"})  # a killed mutant is never equivalent
    assert s["modules"]["b"] == {
        "mutants": 3,
        "killed": 0,
        "timeout": 1,
        "survived": 1,
        "equivalent": 1,
        "score": 50.0,
    }
    assert s["modules"]["a"]["equivalent"] == 0
    assert s["total"] == {
        "mutants": 6,
        "killed": 2,
        "timeout": 1,
        "survived": 2,
        "equivalent": 1,
        "score": 60.0,
    }
    assert mt.floor_pct(999, 1000) == 99.9 and mt.floor_pct(1999, 2000) == 99.9
    assert mt.floor_pct(0, 0) == 0.0
