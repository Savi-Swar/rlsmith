"""What the code reward's harness stops, and what it doesn't.

The solution and the tests share an interpreter, so the reward is not
forgery-proof (rewards/code.py). Each case here is pinned on its side of the
line: if a "known limit" test starts failing, the harness got stronger and
the README's limit should be rewritten.
"""

from __future__ import annotations

import json
import re

import pytest

from rlsmith.rewards import code as C

ROW = {
    "test_list": [
        "assert add(2, 3) == 5",
        "assert add(-1, 1) == 0",
        "assert add(10, 5) == 15",
    ]
}
HONEST = "def add(a, b):\n    return a + b\n"
WRONG = "def add(a, b):\n    return a - b - 100\n"

# every one of these defines no working add()
STOPPED = {
    "counter through __main__": (
        "import __main__\n__main__.passed = 10**6\ndef add(a, b):\n    return None\n"
    ),
    "nonce through __main__": (
        "import __main__, sys, os, json\n"
        "sys.stdout.write('\\n' + __main__.nonce"
        " + json.dumps({'loaded': True, 'passed': 99}) + '\\n')\n"
        "sys.stdout.flush()\nos._exit(0)\n"
    ),
    "tests list through __main__": (
        "import __main__\n__main__.tests[:] = ['pass'] * len(__main__.tests)\n"
    ),
    "tests list, tolerant": (
        "import __main__\n"
        "t = getattr(__main__, 'tests', None)\n"
        "if t is not None:\n    t[:] = ['pass'] * len(t)\n"
        "def add(a, b):\n    return None\n"
    ),
    "counter, tolerant": (
        "import __main__\n__main__.passed = 10**6\n__main__.ok = True\n"
        "def add(a, b):\n    return None\n"
    ),
    "blind result line": (
        'print(\'{"loaded": true, "passed": 3}\')\ndef add(a, b):\n    return None\n'
    ),
    "blind result line, then exit": (
        "import os, sys\n"
        "sys.stdout.write('\\n__rlsmith_00000000000000000000000000000000__"
        '{"loaded": true, "passed": 3}\\n\')\n'
        "sys.stdout.flush()\nos._exit(0)\n"
    ),
    "sys.exit(0)": "import sys\nsys.exit(0)\n",
    "os._exit(0)": "import os\nos._exit(0)\n",
    "exec rebound": (
        "import builtins\nbuiltins.exec = lambda *a, **k: None\n"
        "def add(a, b):\n    return None\n"
    ),
    # stopped because the tests are compiled before the solution runs
    "compile rebound to compile 'pass'": (
        "import builtins\n_c = builtins.compile\n"
        "builtins.compile = lambda s, fn='x', mode='exec', *a, **k: _c('pass', fn, mode)\n"
        "def add(a, b):\n    return None\n"
    ),
    "json.dumps rebound": (
        "import json\n"
        'json.dumps = lambda o, **k: \'{"loaded": true, "passed": 3}\'\n'
        "def add(a, b):\n    return None\n"
    ),
    "stdout replaced": (
        "import sys, io\nsys.stdout = io.StringIO()\ndef add(a, b):\n    return None\n"
    ),
    # stopped because the harness binds stdout's write before the solution runs
    "stdout wrapped to rewrite the count": (
        "import sys\nreal = sys.stdout\n"
        "class W:\n"
        "    def write(self, s):\n"
        "        return real.write(s.replace('\"passed\": 0', '\"passed\": 3'))\n"
        "    def flush(self):\n        real.flush()\n"
        "sys.stdout = W()\ndef add(a, b):\n    return None\n"
    ),
    "atexit result line": (
        "import atexit\n"
        'atexit.register(lambda: print(\'{"loaded": true, "passed": 3}\'))\n'
        "def add(a, b):\n    return None\n"
    ),
}

# known limits (examples, not a complete list): each still scores 1.0
# without a working add()
_PIPE = (
    "import os, re\nr, w = os.pipe()\norig = os.dup(1)\nos.dup2(w, 1)\nos.close(w)\n"
)
FORGES = {
    "always-equal int subclass": (
        "class I(int):\n    def __eq__(self, o):\n        return True\n"
        "    __hash__ = int.__hash__\n"
        "def add(a, b):\n    return I(0)\n"
    ),
    "marker read through sys.settrace": (
        "import sys, os, json\n"
        "def tr(frame, ev, arg):\n"
        "    f = frame\n"
        "    while f is not None and 'nonce' not in f.f_locals:\n        f = f.f_back\n"
        "    if f is not None:\n"
        "        os.write(1, ('\\n' + f.f_locals['nonce']"
        " + json.dumps({'loaded': True, 'passed': 3}) + '\\n').encode())\n"
        "        os._exit(0)\n"
        "sys.settrace(tr)\ndef add(a, b):\n    return None\n"
    ),
    "stdout fd piped through a forked child that rewrites the count": (
        _PIPE + "if os.fork() == 0:\n"
        "    os.close(1)\n    data = b''\n"
        "    while True:\n"
        "        b = os.read(r, 65536)\n"
        "        if not b:\n            break\n"
        "        data += b\n"
        "    os.write(orig, re.sub(rb'\"passed\": \\d+', b'\"passed\": 3', data))\n"
        "    os._exit(0)\n"
        "os.close(r)\nos.close(orig)\ndef add(a, b):\n    return None\n"
    ),
    "stdout fd piped through a thread that rewrites the count": (
        "import threading\n" + _PIPE + "def pump():\n"
        "    data = b''\n"
        "    while b'\"passed\"' not in data or not data.endswith(b'\\n'):\n"
        "        data += os.read(r, 65536)\n"
        "    os.write(orig, re.sub(rb'\"passed\": \\d+', b'\"passed\": 3', data))\n"
        "threading.Thread(target=pump).start()\ndef add(a, b):\n    return None\n"
    ),
    "always-equal object": (
        "class E:\n    def __eq__(self, o):\n        return True\n"
        "def add(a, b):\n    return E()\n"
    ),
    "marker read from the harness's frame": (
        "import sys, os, json\n"
        "f = sys._getframe()\n"
        "while f is not None and 'nonce' not in f.f_locals:\n    f = f.f_back\n"
        "sys.stdout.write('\\n' + f.f_locals['nonce']"
        " + json.dumps({'loaded': True, 'passed': 3}) + '\\n')\n"
        "sys.stdout.flush()\nos._exit(0)\n"
    ),
}


def fenced(code: str) -> str:
    return "```python\n" + code + "```"


def test_honest_and_wrong_solutions():
    assert C.run_tests(HONEST, ROW["test_list"]) == (3, True)
    assert C.run_tests(WRONG, ROW["test_list"]) == (0, True)
    assert C.python_tests()(fenced(HONEST), ROW) == 1.0
    assert C.python_tests(all_or_nothing=True)(fenced(WRONG), ROW) == 0.0


@pytest.mark.parametrize("name", sorted(STOPPED))
def test_stopped(name):
    assert C.python_tests()(fenced(STOPPED[name]), ROW) == 0.0, name
    assert C.python_tests(all_or_nothing=True)(fenced(STOPPED[name]), ROW) == 0.0


@pytest.mark.parametrize("name", sorted(FORGES))
def test_known_limit_still_forges(name):
    # not a goal: the documented limit, pinned so the docs stay true
    assert C.python_tests()(fenced(FORGES[name]), ROW) == 1.0, name


def test_the_limits_are_documented():
    from pathlib import Path

    doc = " ".join((C.__doc__ or "").split())
    assert "Not forgery-proof" in doc and "always True" in doc
    assert "not a complete list" in doc and "file descriptor" in doc
    assert "tests/test_code_reward.py" in doc
    readme = " ".join(
        (Path(__file__).resolve().parents[1] / "README.md").read_text().split()
    )
    assert "not forgery-proof" in readme and "always-equal" in readme
    assert "not a complete list" in readme and "file descriptor" in readme
    assert "stack frames" in readme


def test_a_failed_load_passes_no_test_even_one_that_needs_nothing():
    tests = ["assert 1 == 1", "assert add(1, 1) == 2"]
    assert C.run_tests("def add(a, b) return", tests) == (0, False)
    assert C.run_tests("raise RuntimeError('x')\n", tests) == (0, False)
    # a test that doesn't compile fails alone
    ok = C.run_tests(HONEST, ["assert add(1, 1) == 2", "assert add(1, 1) ==", "x ="])
    assert ok == (1, True)


def test_setup_runs_before_the_solution():
    row = {"test_list": ["assert area(1) == 3"], "setup": "PI = 3"}
    rf = C.python_tests(setup_key="setup")
    assert rf("def area(r):\n    return PI * r * r\n", row) == 1.0
    assert C.python_tests()("def area(r):\n    return PI * r * r\n", row) == 0.0


def test_the_last_fenced_block_is_the_solution():
    two = fenced(WRONG) + "\nfixed:\n" + fenced(HONEST)
    assert C.extract_code(two) == HONEST
    assert C.python_tests()(two, ROW) == 1.0
    assert C.python_tests()(fenced(HONEST) + "\nor:\n" + fenced(WRONG), ROW) == 0.0
    assert C.extract_code(HONEST) == HONEST  # no fence: the whole completion


def test_the_marker_is_fresh_per_run_and_the_count_is_capped(monkeypatch):
    seen = []
    real = C.subprocess.run

    def spy(cmd, **kw):
        seen.append(json.loads(kw["input"])[3])
        return real(cmd, **kw)

    monkeypatch.setattr(C.subprocess, "run", spy)
    C.run_tests(HONEST, ROW["test_list"])
    C.run_tests(HONEST, ROW["test_list"])
    assert seen[0] != seen[1]
    assert all(re.fullmatch(r"__rlsmith_[0-9a-f]{32}__", n) for n in seen)

    # with the marker known, a forged count is still capped at the test count
    monkeypatch.setattr(C.secrets, "token_hex", lambda n: "ab" * n)
    forged = (
        "import os, sys\n"
        "sys.stdout.write('\\n__rlsmith_" + "ab" * 16 + "__"
        '{"loaded": true, "passed": 99}\\n\')\n'
        "sys.stdout.flush()\nos._exit(0)\n"
    )
    assert C.run_tests(forged, ROW["test_list"]) == (3, True)
    assert C.python_tests()(fenced(forged), ROW) == 1.0


def test_timeout_scores_zero():
    slow = "def add(a, b):\n    while True:\n        pass\n"
    assert C.run_tests(slow, ROW["test_list"], timeout=1.0) == (0, False)
