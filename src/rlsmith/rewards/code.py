"""Code rewards: run the model's code against unit tests in a subprocess.

Not a security sandbox. The subprocess gets a temporary working directory,
an empty environment, isolated mode (-I), a wall-clock timeout, and on Linux
CPU-time and address-space limits. It still runs with your user's
permissions and network access. Train code tasks in a disposable notebook
or container (README, Limits).

Not forgery-proof either. The solution and the tests run in one
interpreter and one process, so the score is only as honest as the code
under test. Three known ways to forge it (examples, not a complete list):

- a function that returns an object whose `__eq__` is always True passes
  any `assert f(x) == y`;
- code that reaches the harness's stack frame (sys._getframe, gc, or
  sys.settrace) can read the result marker, print a result line of its own
  and exit;
- code that swaps the process's stdout file descriptor for a pipe can
  rewrite the count in the harness's own result line on its way out.

What the harness does stop is the cheapest versions: a completion that
prints a result line without the per-run marker, that exits early, that
rebinds `exec`, `compile`, `json.dumps` or `sys.stdout`, or that reaches for
the harness's state through `__main__` (the state is local to a function,
and the tests are compiled and the output functions bound before the
solution runs). tests/test_code_reward.py has one test per case, on both
sides of the line.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
from collections.abc import Callable

_FENCE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)

# Runs in the child: exec the solution, then each test in its own try, and
# print one JSON line with the counts. Everything the result depends on is a
# local of _main, bound before the solution runs.
_HARNESS = r"""
def _main():
    import json, sys
    src, setup, tests, nonce = json.loads(sys.stdin.read())
    run, dumps, write, flush = exec, json.dumps, sys.stdout.write, sys.stdout.flush
    compiled = []
    for t in tests:
        try:
            compiled.append(compile(t, "<test>", "exec", optimize=0))
        except BaseException:
            compiled.append(None)
    compiled = tuple(compiled)
    g = {"__name__": "__solution__"}
    passed = 0
    try:
        run(compile(setup + "\n" + src, "<solution>", "exec"), g)
        ok = True
    except BaseException:
        ok = False
    if ok:
        for c in compiled:
            if c is None:
                continue
            try:
                run(c, g)
                passed += 1
            except BaseException:
                pass
    write("\n" + nonce + dumps({"loaded": ok, "passed": passed}) + "\n")
    flush()


_main()
"""


def extract_code(text: str) -> str:
    """The last fenced code block, else the whole completion."""
    blocks = _FENCE.findall(text)
    return blocks[-1] if blocks else text


def _limits(memory_mb: int, cpu_s: int):
    def apply():
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
        if sys.platform.startswith("linux"):
            b = memory_mb * 2**20
            resource.setrlimit(resource.RLIMIT_AS, (b, b))

    return apply


def run_tests(
    code: str,
    tests: list[str],
    setup: str = "",
    timeout: float = 5.0,
    memory_mb: int = 1024,
) -> tuple[int, bool]:
    """(tests passed, whether the code loaded). A timeout or crash is 0."""
    # a per-run marker: a result line printed without it is ignored. Code
    # that inspects the harness's frames can still read it (module docstring).
    nonce = "__rlsmith_" + secrets.token_hex(16) + "__"
    payload = json.dumps([code, setup, list(tests), nonce])
    with tempfile.TemporaryDirectory(prefix="rlsmith-code-") as tmp:
        try:
            p = subprocess.run(
                [sys.executable, "-I", "-c", _HARNESS],
                input=payload,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=tmp,
                env={"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0"},
                preexec_fn=_limits(memory_mb, max(1, int(timeout) + 1))
                if os.name == "posix"
                else None,
            )
        except subprocess.TimeoutExpired:
            return 0, False
    tail = p.stdout.rsplit("\n" + nonce, 1)
    if len(tail) != 2:
        return 0, False
    try:
        res = json.loads(tail[1])
    except json.JSONDecodeError:
        return 0, False
    return min(int(res["passed"]), len(tests)), bool(res["loaded"])


def python_tests(
    tests_key: str = "test_list",
    setup_key: str | None = None,
    timeout: float = 5.0,
    memory_mb: int = 1024,
    all_or_nothing: bool = False,
) -> Callable[[str, dict], float]:
    """The fraction of row[tests_key] (assert statements) that pass after
    executing the completion's code; with all_or_nothing, 1.0 only when all
    pass (the pass@1 metric). The tests run in the solution's interpreter,
    so the score can be forged by code written to do that (module
    docstring): read sampled completions before trusting a gain."""

    def reward(completion: str, row: dict) -> float:
        tests = list(row[tests_key])
        if not tests:
            raise ValueError(f"row has no tests under {tests_key!r}")
        setup = str(row.get(setup_key, "")) if setup_key else ""
        passed, _ = run_tests(
            extract_code(completion), tests, setup, timeout, memory_mb
        )
        if all_or_nothing:
            return 1.0 if passed == len(tests) else 0.0
        return passed / len(tests)

    return reward
