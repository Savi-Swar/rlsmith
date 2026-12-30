"""`rlsmith serve` as a real child process, over real HTTP, on the model a
tiny CPU run saved.

What this pins: the server starts on a run directory, answers the health,
models and info routes, serves the run's own saved weights (its greedy text
equals a plain transformers forward on `run/model`) on both
`/v1/chat/completions` and `/v1/completions`, returns OpenAI-shaped bodies
whose usage counts add up, respects `max_tokens`, answers a malformed
request with a 4xx and keeps serving, repeats itself under greedy decoding,
and is gone with its port free after TERM (KILL after 2 s).

What it does not: a real model (the tiny model has a byte tokenizer and
random weights), a GPU, streaming, constrained decoding over HTTP, or load.

Every process this file starts is a `Child`. A Child is stopped by its
fixture, by the session's safety net, at interpreter exit, and, if this
process is killed outright (a time limit's SIGALRM or SIGKILL), by a
watchdog process. Nothing here signals a pid it did not start.
"""

from __future__ import annotations

import atexit
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

HOST = "127.0.0.1"
GRACE = 2.0  # seconds between TERM and KILL
READY_S = 180.0  # the server's start; a hosted macOS runner is several times slower
HTTP_S = 60.0  # one request
GONE_S = 20.0  # a signalled process leaving the process table

TASK = """
import rlsmith as rs


def lower_share(text, row):
    return sum(c.islower() and c.isascii() for c in text) / max(1, len(text))


task = rs.Task(
    name="lower",
    data={
        "train": [{"q": f"q{i}"} for i in range(8)],
        "heldout": [{"q": f"h{i}"} for i in range(4)],
    },
    prompt=lambda r: r["q"],
    reward=lower_share,
    metric=lambda c, r: 1.0 if lower_share(c, r) >= 0.25 else 0.0,
    max_tokens=8,
)
"""
# not the seed `--model tiny` builds by default, so the run's saved weights
# are not the ones a fresh tiny model has
SEED = 3

# --- processes ---------------------------------------------------------------

# Stops `pid` when the process that started it is gone: stdin is a pipe from
# that process, and it closes however the process ends. The pid is signalled
# only while its command line still holds `mark`, so a recycled pid is never
# touched.
WATCHDOG = r"""
import os, signal, subprocess, sys, time

pid, grace, mark = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
    signal.signal(s, signal.SIG_IGN)


def ours():
    try:
        out = subprocess.run(
            ["ps", "-ww", "-o", "command=", "-p", str(pid)],
            capture_output=True, text=True, timeout=10,
        ).stdout
    except Exception:
        return False
    return mark in out


sys.stdin.buffer.read()
if ours():
    os.kill(pid, signal.SIGTERM)
    end = time.monotonic() + grace
    while time.monotonic() < end and ours():
        time.sleep(0.05)
    if ours():
        os.kill(pid, signal.SIGKILL)
"""


def alive(pid: int) -> bool:
    """Whether `pid` is a running process (a zombie is not). Reads `ps`;
    sends nothing."""
    out = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)],
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout.strip()
    return bool(out) and not out.startswith("Z")


def wait_gone(pid: int, seconds: float) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not alive(pid):
            return True
        time.sleep(0.05)
    return not alive(pid)


class Child:
    """A process this file started. `mark` is a string in its command line
    that no other process has (a path under the test's own temp directory)."""

    def __init__(self, argv, mark: str, log: Path, grace: float = GRACE, live=None):
        assert mark in " ".join(argv), "the watchdog finds the child by its mark"
        self.mark, self.log, self.grace = mark, Path(log), grace
        self.how: str | None = None
        self._live = LIVE if live is None else live
        with open(self.log, "wb") as out:
            self.proc = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                cwd=self.log.parent,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
        self.pid = self.proc.pid
        self._live.append(self)
        try:
            self.watchdog = subprocess.Popen(
                [sys.executable, "-c", WATCHDOG, str(self.pid), str(grace), mark],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except BaseException:
            self.stop()
            raise

    def tail(self, n: int = 30) -> str:
        return "\n".join(self.log.read_text(errors="replace").splitlines()[-n:])

    def stop(self) -> str:
        """TERM, up to `grace` seconds, then KILL. Returns how it ended the
        first time: "exited" (already gone), "term" or "kill". Signals go
        through Popen, which sends none once the child is reaped."""
        try:
            if self.proc.poll() is not None:
                how = "exited"
            else:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=self.grace)
                    how = "term"
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=GONE_S)
                    how = "kill"
            self.how = self.how or how
        finally:
            # the child is reaped (or unkillable); the watchdog must not
            # outlive this process's interest in it
            dog = getattr(self, "watchdog", None)
            if dog is not None and dog.poll() is None:
                dog.kill()
                dog.wait(timeout=GONE_S)
            if dog is not None and dog.stdin and not dog.stdin.closed:
                dog.stdin.close()
            if self.proc.poll() is not None and self in self._live:
                self._live.remove(self)
        return self.how


LIVE: list[Child] = []  # every Child of this process that is not yet stopped


def reap(children: list) -> None:
    """Stop whatever is left, whatever a stop raises."""
    for c in list(children):
        try:
            c.stop()
        except Exception:  # noqa: BLE001 (the next child still has to go)
            pass


atexit.register(reap, LIVE)


@pytest.fixture(scope="session", autouse=True)
def _nothing_left_behind():
    """The session's safety net: a fixture that failed between starting a
    child and yielding it has no finalizer of its own."""
    yield
    reap(LIVE)


# --- the server --------------------------------------------------------------


def free_port() -> int:
    with socket.socket() as s:
        s.bind((HOST, 0))
        return s.getsockname()[1]


def call(port: int, method: str, path: str, body=None, raw: bytes | None = None):
    """(status, content type, text) of one request on a fresh connection."""
    data = raw if raw is not None else body
    if data is not None and not isinstance(data, bytes):
        data = json.dumps(data).encode()
    conn = http.client.HTTPConnection(HOST, port, timeout=HTTP_S)
    try:
        headers = {"Content-Type": "application/json"} if data is not None else {}
        conn.request(method, path, body=data, headers=headers)
        r = conn.getresponse()
        return r.status, r.getheader("Content-Type"), r.read().decode()
    finally:
        conn.close()


def post(port: int, path: str, body) -> dict:
    status, ctype, text = call(port, "POST", path, body)
    assert status == 200, (status, text)
    assert ctype == "application/json"
    return json.loads(text)


class Server:
    def __init__(self, run: Path, logs: Path):
        self.run = run
        last = ""
        for attempt in range(3):  # the port is free when picked; rarely not after
            self.port = free_port()
            # 8000 is the command's default port: this test never serves there
            assert self.port != 8000
            argv = [sys.executable, "-m", "rlsmith.cli", "serve", str(run)]
            argv += ["--port", str(self.port), "--host", HOST]
            self.child = Child(argv, mark=str(run), log=logs / f"server{attempt}.log")
            self.pid = self.child.pid
            if self._ready():
                return
            last = self.child.tail()
            self.child.stop()
            if "Address already in use" not in last:
                break
        raise AssertionError(f"`rlsmith serve` did not come up:\n{last}")

    def _ready(self) -> bool:
        end = time.monotonic() + READY_S
        while time.monotonic() < end:
            if self.child.proc.poll() is not None:
                return False
            try:
                if call(self.port, "GET", "/healthz")[0] == 200:
                    return True
            except OSError:
                pass
            time.sleep(0.1)
        return False

    def running(self) -> bool:
        return self.child.proc.poll() is None

    def stop(self) -> str:
        return self.child.stop()


@pytest.fixture(scope="module")
def run(tmp_path_factory) -> Path:
    """A 2-step run on the tiny model, with its saved model."""
    from rlsmith import cli

    d = tmp_path_factory.mktemp("serve")
    (d / "task.py").write_text(TASK)
    args = ["train", str(d / "task.py"), "--model", "tiny", "--steps", "2"]
    args += ["--prompts", "2", "--group", "2", "--lr", "3e-3", "--seed", str(SEED)]
    assert cli.main([*args, "--out", str(d / "run")]) == 0
    return d / "run"


@pytest.fixture(scope="module")
def _servers(run, tmp_path_factory):
    logs = tmp_path_factory.mktemp("serve-logs")
    box: dict = {}

    def ensure() -> Server:
        if "server" not in box or not box["server"].running():
            box["server"] = Server(run, logs)
        return box["server"]

    try:
        yield ensure
    finally:
        if "server" in box:
            box["server"].stop()


@pytest.fixture()
def server(_servers) -> Server:
    """The module's one server; started again only if a test stopped it."""
    return _servers()


def greedy(model_dir: Path | None, prompt: str, n: int) -> str:
    """`n` greedy tokens after `prompt` from a plain transformers forward,
    with no cache and none of the server's code: the saved model in
    `model_dir`, or a fresh `--model tiny` when it is None."""
    import torch
    from transformers import Qwen2ForCausalLM

    from rlsmith import _tiny

    if model_dir is None:
        m = _tiny.tiny_model().eval()
    else:
        m = Qwen2ForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()
    ids, out = list(prompt.encode()), []
    with torch.no_grad():
        for _ in range(n):
            logits = m(input_ids=torch.tensor([ids + out])).logits[0, -1]
            out.append(int(logits.argmax()))
    return _tiny.ByteTokenizer().decode(out)


def chat_prompt(messages) -> str:
    from rlsmith import _tiny

    return _tiny.ByteTokenizer().apply_chat_template(messages)


MESSAGES = [{"role": "user", "content": "hi"}]


def check_usage(usage: dict, prompt: str, completion: int) -> None:
    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
        assert type(usage[k]) is int, (k, usage[k])
    # the tiny tokenizer is one token per byte
    assert usage["prompt_tokens"] == len(prompt.encode())
    assert usage["completion_tokens"] == completion
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]


def test_health_models_and_info_routes(server):
    assert call(server.port, "GET", "/healthz") == (200, "text/plain", "ok\n")
    status, ctype, text = call(server.port, "GET", "/v1/models")
    assert (status, ctype) == (200, "application/json")
    models = json.loads(text)
    assert models["object"] == "list"
    assert [(m["id"], m["object"]) for m in models["data"]] == [("tiny", "model")]
    status, _, text = call(server.port, "GET", "/info")
    info = json.loads(text)
    assert status == 200
    # a tiny run is served on CPU in fp32, the precision it was saved in
    assert (info["model"], info["device"]) == ("tiny", "cpu")
    assert info["dtype"] == info["weights_dtype"] == "torch.float32"
    # `rlsmith serve` passes no --engine, so this is the vendored server's
    # default, not the paged engine the rollouts use
    assert info["engine"] == "continuous"
    assert call(server.port, "GET", "/nope")[0] == 404
    assert call(server.port, "POST", "/nope", {})[0] == 404


@pytest.mark.parametrize("n", [5, 9])
def test_chat_completion_is_openai_shaped_and_serves_the_runs_weights(server, run, n):
    body = {"messages": MESSAGES, "max_tokens": n, "temperature": 0}
    r = post(server.port, "/v1/chat/completions", {**body, "ignore_eos": True})
    assert r["id"].startswith("chatcmpl-")
    assert r["object"] == "chat.completion"
    assert type(r["created"]) is int and abs(r["created"] - time.time()) < 3600
    assert r["model"] == "tiny"
    assert len(r["choices"]) == 1
    choice = r["choices"][0]
    assert choice["index"] == 0
    assert set(choice["message"]) == {"role", "content"}
    assert choice["message"]["role"] == "assistant"
    # max_tokens is respected: with EOS ignored, exactly that many
    assert choice["finish_reason"] == "length"
    prompt = chat_prompt(MESSAGES)
    check_usage(r["usage"], prompt, n)
    # the model served is the one the run saved, not a fresh tiny model
    want = greedy(run / "model", prompt, n)
    assert choice["message"]["content"] == want
    assert greedy(None, prompt, 9) != greedy(run / "model", prompt, 9)
    # without ignore_eos the cap still holds, and the reason says which end
    r = post(server.port, "/v1/chat/completions", body)
    used = r["usage"]["completion_tokens"]
    reason = r["choices"][0]["finish_reason"]
    assert reason in ("length", "stop") and used <= n
    assert (reason == "length") == (used == n)
    if reason == "length":
        assert r["choices"][0]["message"]["content"] == want


def test_completions_route(server, run):
    """Nothing had called /v1/completions before this test (README)."""
    body = {"prompt": "abc", "max_tokens": 7, "ignore_eos": True}
    r = post(server.port, "/v1/completions", body)
    assert r["id"].startswith("cmpl-")
    assert r["object"] == "text_completion"
    assert type(r["created"]) is int
    assert r["model"] == "tiny"
    assert len(r["choices"]) == 1
    choice = r["choices"][0]
    assert set(choice) == {"index", "text", "logprobs", "finish_reason"}
    assert (choice["index"], choice["logprobs"]) == (0, None)
    assert choice["finish_reason"] == "length"
    # the raw prompt, with no chat template around it
    check_usage(r["usage"], "abc", 7)
    assert choice["text"] == greedy(run / "model", "abc", 7)
    # a one-item list is the same prompt
    again = post(server.port, "/v1/completions", {**body, "prompt": ["abc"]})
    assert again["choices"] == r["choices"] and again["usage"] == r["usage"]


def test_greedy_decoding_repeats_itself(server):
    body = {"messages": MESSAGES, "max_tokens": 12, "ignore_eos": True}
    a = post(server.port, "/v1/chat/completions", {**body, "temperature": 0})
    b = post(server.port, "/v1/chat/completions", {**body, "temperature": 0})
    c = post(server.port, "/v1/chat/completions", body)  # greedy is the default
    assert a["choices"] == b["choices"] == c["choices"]
    assert a["usage"] == b["usage"] == c["usage"]
    assert len({a["id"], b["id"], c["id"]}) == 3
    assert a["choices"][0]["message"]["content"]


BAD = [
    ("/v1/chat/completions", b"{not json", "bad json"),
    ("/v1/chat/completions", b'{"messages": []}', "non-empty list"),
    ("/v1/chat/completions", b'{"messages": "hi"}', "non-empty list"),
    ("/v1/chat/completions", b'{"max_tokens": 4}', "non-empty list"),
    (
        "/v1/chat/completions",
        b'{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0}',
        "max_tokens must be >= 1",
    ),
    (
        "/v1/chat/completions",
        b'{"messages": [{"role": "user", "content": "hi"}], "max_tokens": "x"}',
        "bad parameter",
    ),
    (
        "/v1/chat/completions",
        b'{"messages": [{"role": "user", "content": "hi"}], "n": 2}',
        "n > 1 is not supported",
    ),
    ("/v1/completions", b'{"prompt": 5}', "prompt must be a string"),
    ("/v1/completions", b'{"prompt": ["a", "b"]}', "only one prompt"),
]


@pytest.mark.parametrize(("path", "raw", "why"), BAD)
def test_a_malformed_request_is_a_400_and_the_server_keeps_serving(
    server, path, raw, why
):
    status, ctype, text = call(server.port, "POST", path, raw=raw)
    assert (status, ctype) == (400, "application/json"), text
    err = json.loads(text)["error"]
    assert err["type"] == "invalid_request_error" and why in err["message"]
    assert server.running()
    assert call(server.port, "GET", "/healthz")[0] == 200
    ok = {"messages": MESSAGES, "max_tokens": 2}
    assert post(server.port, "/v1/chat/completions", ok)["choices"]


NOT_AN_OBJECT = [b"[1, 2]", b'"hi"', b"null", b"7"]


@pytest.mark.parametrize("raw", NOT_AN_OBJECT)
def test_a_json_body_that_is_not_an_object_does_not_stop_the_server(server, raw):
    """What is true today: the request gets no HTTP response at all (see the
    xfail below), and the server goes on answering."""
    for path in ("/v1/chat/completions", "/v1/completions"):
        try:
            status = call(server.port, "POST", path, raw=raw)[0]
        except (http.client.HTTPException, OSError):
            status = None  # the connection was closed with no response
        assert status is None or 400 <= status < 500
    assert server.running()
    assert call(server.port, "GET", "/healthz")[0] == 200
    ok = {"messages": MESSAGES, "max_tokens": 2}
    assert post(server.port, "/v1/chat/completions", ok)["choices"]


@pytest.mark.xfail(
    strict=True,
    raises=(http.client.HTTPException, OSError),
    reason="vendored nanoserve server/service.py reads body.get() before it "
    "checks that the JSON body is an object: an array, string, number or null "
    "raises AttributeError in the handler thread and the connection closes "
    "with no response. The fix belongs upstream (a 400), then a re-vendor.",
)
@pytest.mark.parametrize("raw", NOT_AN_OBJECT)
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/completions"])
def test_a_json_body_that_is_not_an_object_is_a_400(server, path, raw):
    assert call(server.port, "POST", path, raw=raw)[0] == 400


def port_is_free(port: int) -> bool:
    """Nothing accepts on the port, and it can be bound again."""
    with socket.socket() as s:
        s.settimeout(5)
        if s.connect_ex((HOST, port)) == 0:
            return False
    with socket.socket() as s:
        # a closed server's connections may linger in TIME_WAIT; a second
        # listener would still be refused
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((HOST, port))
        except OSError:
            return False
    return True


def test_stop_ends_the_process_and_frees_the_port(server):
    """TERM, up to 2 s, then KILL. Either way the process is gone and the
    port is free. When TERM was enough, the exit was the server's clean one."""
    pid, port = server.pid, server.port
    assert alive(pid) and not port_is_free(port)
    how = server.stop()
    assert how in ("term", "kill"), how
    rc = server.child.proc.returncode
    if how == "term":
        assert rc == 0, server.child.tail()
        assert server.child.tail().endswith("bye.")
    else:
        assert rc == -signal.SIGKILL
    assert not server.running()
    assert not alive(pid)
    assert port_is_free(port)
    assert server.child not in LIVE
    assert server.child.watchdog.poll() is not None
    assert server.stop() == how  # stopping twice signals nothing


# --- the reaping itself, on a cheap child ------------------------------------

SLEEPER = """
import signal, sys, time
if sys.argv[1] == "deaf":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
print("up", flush=True)
time.sleep(300)
"""


def sleeper(tmp_path: Path, kind: str, live: list, grace: float = 0.3) -> Child:
    mark = str(tmp_path / f"mark-{kind}")
    argv = [sys.executable, "-c", SLEEPER, kind, mark]
    c = Child(argv, mark=mark, log=tmp_path / f"{kind}.log", grace=grace, live=live)
    wait_for(lambda: "up" in c.log.read_text(), "the sleeper to start")
    return c


def wait_for(cond, what: str, seconds: float = GONE_S) -> None:
    end = time.monotonic() + seconds
    while not cond():
        assert time.monotonic() < end, f"timed out waiting for {what}"
        time.sleep(0.02)


@pytest.mark.parametrize(
    ("kind", "how", "sig"),
    [("hears", "term", signal.SIGTERM), ("deaf", "kill", signal.SIGKILL)],
)
def test_stop_is_term_then_kill(tmp_path, kind, how, sig):
    live: list = []
    c = sleeper(tmp_path, kind, live)
    try:
        assert live == [c] and alive(c.pid)
        t = time.monotonic()
        assert c.stop() == how
        took = time.monotonic() - t
        assert c.proc.returncode == -sig
        assert how == "term" or took >= c.grace
        assert not alive(c.pid) and live == []
        assert c.watchdog.poll() is not None
    finally:
        c.stop()


def test_the_safety_net_stops_what_a_fixture_left(tmp_path):
    live: list = []
    a, b = sleeper(tmp_path, "hears", live), sleeper(tmp_path, "deaf", live)
    try:
        reap(live)
        assert not alive(a.pid) and not alive(b.pid) and live == []
    finally:
        a.stop(), b.stop()


# a second Python process that starts a sleeper through this file's Child and
# then either ends without stopping it or hangs, as a stuck test would
DRIVER = """
import sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import test_serve as t
tmp, kind, then = Path(sys.argv[2]), sys.argv[3], sys.argv[4]
c = t.sleeper(tmp, kind, t.LIVE)
(tmp / "pid").write_text(str(c.pid))
if then == "hang":
    time.sleep(300)
"""


def drive(tmp_path: Path, kind: str, then: str):
    argv = [sys.executable, "-c", DRIVER, str(Path(__file__).parent)]
    log = open(tmp_path / "driver.log", "wb")
    driver = subprocess.Popen(
        [*argv, str(tmp_path), kind, then], stdout=log, stderr=subprocess.STDOUT
    )
    log.close()
    return driver


def child_of(driver, tmp_path: Path) -> int:
    def started() -> bool:
        assert driver.poll() in (None, 0), (tmp_path / "driver.log").read_text()
        return (tmp_path / "pid").exists() and (tmp_path / "pid").read_text() != ""

    wait_for(started, "the driver's child")
    return int((tmp_path / "pid").read_text())


def kill_ours(pid: int, mark: str) -> None:
    """Last resort for a sleeper a failed test left: only while the pid still
    runs the command carrying this test's own mark."""
    cmd = subprocess.run(
        ["ps", "-ww", "-o", "command=", "-p", str(pid)],
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout
    if mark in cmd:
        os.kill(pid, signal.SIGKILL)


@pytest.mark.parametrize("kind", ["hears", "deaf"])
def test_a_killed_test_process_leaves_no_child(tmp_path, kind):
    """The time-limit case: the process that started the child gets SIGKILL
    (no finalizer, no atexit), and the watchdog stops the child."""
    driver = drive(tmp_path, kind, "hang")
    pid = None
    try:
        pid = child_of(driver, tmp_path)
        assert alive(pid)
        driver.kill()
        driver.wait(timeout=GONE_S)
        assert wait_gone(pid, GONE_S)
    finally:
        if driver.poll() is None:
            driver.kill()
            driver.wait(timeout=GONE_S)
        if pid is not None:
            kill_ours(pid, str(tmp_path / f"mark-{kind}"))


def test_a_process_that_ends_without_stopping_its_child_reaps_it_at_exit(tmp_path):
    driver = drive(tmp_path, "deaf", "exit")
    pid = None
    try:
        pid = child_of(driver, tmp_path)
        assert driver.wait(timeout=GONE_S) == 0
        # already gone when the driver returned: its own exit hook did it,
        # not the watchdog, which waits out the grace period first
        assert not alive(pid)
    finally:
        if driver.poll() is None:
            driver.kill()
            driver.wait(timeout=GONE_S)
        if pid is not None:
            kill_ours(pid, str(tmp_path / "mark-deaf"))
