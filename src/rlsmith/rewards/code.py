"""Code rewards: run the model's code against unit tests in a subprocess.

Not a security sandbox. The subprocess gets a temporary working directory,
an empty environment, isolated mode (-I), a wall-clock timeout, and on Linux
CPU-time and address-space limits. It still runs with your user's
permissions and network access. Train code tasks in a disposable notebook
or container (README, Limits).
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

# runs in the child: exec the solution, then each test in its own try, and
# print one JSON line with the counts
_HARNESS = r"""
import json, sys
src, setup, tests, nonce = json.loads(sys.stdin.read())
g = {"__name__": "__solution__"}
passed = 0
try:
    exec(compile(setup + "\n" + src, "<solution>", "exec"), g)
    ok = True
except BaseException:
    ok = False
if ok:
    for t in tests:
        try:
            exec(compile(t, "<test>", "exec"), g)
            passed += 1
        except BaseException:
            pass
sys.stdout.write("\n" + nonce + json.dumps({"loaded": ok, "passed": passed}) + "\n")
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
    # a per-run marker, so code that prints a fake result line can't forge it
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
    pass (the pass@1 metric)."""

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
