"""scripts/kaggle_extract.py: the SNIPS rehearsal kernel's budget, guards and
command lines (no GPU and no network needed)."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "extract_bench_rehearsal_t4.md"
PIN = "c" * 40
# the brief's target for this rehearsal: at most half a GPU hour
TARGET_S = 0.5 * 3600


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _script(monkeypatch=None, sha: str | None = None):
    if monkeypatch is not None and sha:
        monkeypatch.setenv("RLSMITH_SHA", sha)
    return _load("kaggle_extract")


def test_the_worst_case_is_half_a_gpu_hour():
    e = _script()
    cfg = e.SETTINGS["extract"]
    assert e.worst_case_s() == cfg["session_s"] + e.HARD_STOP_S == 1800 <= TARGET_S
    assert e.HARD_STOP_S == 60 and cfg["session_s"] % 60 == 0
    # the training budget and its cap fit inside the session
    assert cfg["minutes"] * 60 < cfg["caps"]["train"] < cfg["session_s"]
    assert set(cfg["caps"]) == {"install", "check", "train", "eval", "metrics"}
    assert all(v % 60 == 0 for v in cfg["caps"].values())
    assert (cfg["gpus"], cfg["minutes"], cfg["eval_limit"]) == (2, 12, 300)


def test_the_session_holds_every_part_at_the_slowest_seen_so_far():
    """EXPECTED_S is each part at its slowest in the sessions run so far,
    with the training budget (the doc derives it): all of it fits the
    session with room, and each part fits its own cap."""
    e = _script()
    cfg = e.SETTINGS["extract"]
    assert set(e.EXPECTED_S) == set(cfg["caps"])
    for name, s in e.EXPECTED_S.items():
        assert s <= cfg["caps"][name], name
    assert e.EXPECTED_S["train"] >= cfg["minutes"] * 60 + 120
    assert sum(e.EXPECTED_S.values()) == 1380
    assert cfg["session_s"] - sum(e.EXPECTED_S.values()) >= 300
    # the committed sessions' parts are inside what EXPECTED_S allows
    seen = {"install": [], "check": [], "eval": []}
    for name in ("json_t4_rehearsal", "json_t4_scored", "json_seeds"):
        parts = json.loads((ROOT / "results" / f"{name}.json").read_text())["parts"]
        for part, rec in parts.items():
            key = part.split("_")[0]
            if key in seen:
                seen[key].append(rec["seconds"])
    math = json.loads((ROOT / "results" / "mathcode_rehearsal.json").read_text())
    seen["install"].append(math["parts"]["install"]["seconds"])
    seen["check"].append(math["parts"]["check_math"]["seconds"])
    seen["eval"].append(math["parts"]["eval_math"]["seconds"])
    for key, secs in seen.items():
        assert len(secs) >= 4 and max(secs) <= e.EXPECTED_S[key], (key, secs)


def test_the_existing_kernel_and_its_modes_are_untouched():
    e, k = _script(), _load("kaggle_json")
    assert e.MODE == "extract" and list(e.SETTINGS) == ["extract"]
    assert list(k.SETTINGS) == [
        "rehearsal",
        "scored",
        "seeds",
        "mathcode",
        "math",
        "code",
    ]
    # its bundle and its placeholders are its own
    assert k.BUNDLE != e.BUNDLE and k.SHA == "__SHA__" and k.MODE == "__MODE__"
    prepare = (ROOT / "scripts" / "kaggle_prepare.sh").read_text()
    assert "extract" not in prepare


def test_refuses_to_run_without_a_pinned_commit(capsys, monkeypatch):
    e = _script()
    assert e.SHA == "__SHA__"  # the placeholder in the repo
    assert e.main() == 2
    assert "set SHA to a full commit" in capsys.readouterr().out
    e = _script(monkeypatch, "abc1234")  # a short hash is not a pin
    assert e.main() == 2


def test_the_helpers_are_the_json_kernels_own_file(monkeypatch):
    e = _script(monkeypatch, PIN)
    k = e.helpers()
    assert Path(k.__file__) == ROOT / "scripts" / "kaggle_json.py"
    # this session's clock and bundle
    assert (
        k.T0 == e.T0
        and k.BUNDLE == e.BUNDLE == "/kaggle/working/rlsmith_extract.tar.gz"
    )
    cfg = e.SETTINGS["extract"]
    monkeypatch.setattr(k, "T0", time.time() - cfg["session_s"] + 100)
    assert 99 <= k.cap("metrics", cfg) <= 100
    monkeypatch.setattr(k, "T0", time.time() - cfg["session_s"] - 5)
    assert k.cap("train", cfg) == 1.0


def test_without_a_file_beside_it_the_helpers_come_from_the_pinned_commit(
    monkeypatch, tmp_path
):
    """On Kaggle the kernel is one file: it fetches scripts/kaggle_json.py at
    the commit it installs."""
    e = _script(monkeypatch, PIN)
    asked = []

    def fake(url, timeout):
        asked.append(url)
        return io.BytesIO((ROOT / "scripts" / "kaggle_json.py").read_bytes())

    monkeypatch.setattr(e.urllib.request, "urlopen", fake)
    monkeypatch.delitem(e.__dict__, "__file__")
    k = e.helpers(cache=str(tmp_path / "h"))
    assert asked == [
        f"https://raw.githubusercontent.com/Savi-Swar/rlsmith/{PIN}/scripts/kaggle_json.py"
    ]
    assert Path(k.__file__) == tmp_path / "h" / "kaggle_json.py"
    assert k.install_cmd(PIN).endswith(
        f"'git+https://github.com/Savi-Swar/rlsmith@{PIN}'"
    )


def test_every_command_the_kernel_runs_parses(monkeypatch):
    from rlsmith import cli
    from rlsmith.task import load_task

    e = _script(monkeypatch, PIN)
    k = e.helpers()
    cfg = e.SETTINGS["extract"]
    ap = cli.parser()
    a = ap.parse_args(k.train_args(cfg, 3, "/r", e.TASK_DIR))
    assert a.task == "task_snips/task.py" and (a.minutes, a.seed, a.out) == (
        12,
        3,
        "/r",
    )
    assert a.eval_limit == 300 and not a.no_constrained
    # a time budget only: no step budget is passed
    assert "--steps" not in k.train_args(cfg, 3, "/r", e.TASK_DIR)
    a = ap.parse_args(k.check_args(3, e.TASK_DIR))
    assert a.task == "task_snips/task.py" and (a.prompts, a.group) == (64, 8)
    a = ap.parse_args(k.eval_args("/r"))
    assert (a.run, a.constrained, a.strict) == ("/r", True, True)
    # the metrics command is the task file's own
    assert e.metrics_args("/r") == ["/r/task.py", "metrics", "/r"]
    assert (ROOT / e.TASK_PATH).exists()
    task = load_task(ROOT / e.TASK_PATH)
    mod = sys.modules[task.metric.__module__]
    with pytest.raises(SystemExit) as stop:
        mod.main(["metrics"])  # the run is required
    assert stop.value.code == 2
    # the task file comes from the pinned commit, and a 404 stops the part
    fetch = e.fetch_task_cmd(PIN)
    assert f"/Savi-Swar/rlsmith/{PIN}/bench/tasks/snips_slots.py" in fetch
    assert "curl --fail" in fetch and "-o task_snips/task.py" in fetch
    assert "grep -q '^task = rs.Task' task_snips/task.py" in fetch
    assert "\ntask = rs.Task(" in (ROOT / e.TASK_PATH).read_text()


def fake_session(monkeypatch, tmp_path, fail=()):
    e = _script(monkeypatch, PIN)
    k = e.helpers()
    monkeypatch.setattr(k, "OUT", str(tmp_path / "out"))
    monkeypatch.setattr(k, "BUNDLE", str(tmp_path / "b.tar.gz"))
    monkeypatch.setattr(k, "WORK", str(tmp_path / "work"))
    monkeypatch.setattr(k, "out", lambda cmd: "")
    calls = []

    def sh(cmd, cap_s, log, cwd=None):
        calls.append((log, cmd, cap_s))
        name = log.removesuffix(".log")
        out = tmp_path / "out"
        run = out / "run"
        if name == "check":
            (out / "check").mkdir(parents=True)
            (out / "check" / "check.json").write_text('{"verdict": "GO"}')
        if name == "train":
            (run / "model").mkdir(parents=True)
            (run / "model" / "weights.bin").write_bytes(b"x")
            step = {
                "step_s": 30.0,
                "reward_mean": 0.5,
                "accuracy": 0.2,
                "completion_len_mean": 40.0,
                "groups_learning": 9,
                "mem_gb": {"0": 11.0, "1": 4.0},
            }
            (run / "steps.jsonl").write_text((json.dumps(step) + "\n") * 14)
            (run / "summary.json").write_text('{"verdict": "IMPROVED"}')
            (run / "config.json").write_text('{"task": "snips-slots"}')
            (run / "evals.jsonl").write_text('{"summary": {"n": 300}}\n' * 4)
        if name == "eval":
            (run / "reeval.jsonl").write_text('{"summary": {"n": 300}}\n' * 2)
        if name == "metrics":
            row = {
                "n": 300,
                "slot_f1": 0.5,
                "ids": ["a"] * 300,
                "completions": ["{}"] * 300,
            }
            (run / "standard_metrics.json").write_text(
                json.dumps({"matches_run": True, "rows": {"base": row, "tuned": row}})
            )
        return (1 if name in fail else 0), 1.0

    monkeypatch.setattr(k, "sh", sh)
    monkeypatch.setattr(e, "helpers", lambda: k)
    started = []

    class FakeTimer:
        def __init__(self, interval, fn):
            started.append(interval)
            self.daemon = False

        def start(self):
            pass

    monkeypatch.setattr(e.threading, "Timer", FakeTimer)
    rc = e.main()
    out = tmp_path / "out"
    last = max(out.glob("*.result.json"), key=lambda p: p.stat().st_mtime_ns)
    return e, k, rc, json.loads(last.read_text()), calls, started


def test_the_session_runs_its_parts_in_order_under_their_caps(monkeypatch, tmp_path):
    e, k, rc, res, calls, started = fake_session(monkeypatch, tmp_path)
    assert rc == 0
    cfg = e.SETTINGS["extract"]
    assert [c[0] for c in calls] == [
        "install.log",
        "check.log",
        "train.log",
        "eval.log",
        "metrics.log",
    ]
    for log, _, cap_s in calls:  # the session is young: each part's own cap
        assert cap_s == cfg["caps"][log.removesuffix(".log")]
    cmds = {c[0].removesuffix(".log"): c[1] for c in calls}
    assert f"'git+https://github.com/Savi-Swar/rlsmith@{PIN}'" in cmds["install"]
    assert "device_count()" in cmds["install"] and ">= 2" in cmds["install"]
    assert cmds["check"].startswith("mkdir -p task_snips && curl --fail ")
    assert f"/{PIN}/bench/tasks/snips_slots.py" in cmds["check"]
    assert "/rlsmith check task_snips/task.py --seed 0 " in cmds["check"]
    assert "/rlsmith train task_snips/task.py --minutes 12 --seed 0 " in cmds["train"]
    assert cmds["train"].endswith(f"--out {tmp_path}/out/run --eval-limit 300")
    assert cmds["eval"].endswith(
        f"/rlsmith eval {tmp_path}/out/run --constrained --strict"
    )
    assert cmds["metrics"].endswith(
        f"/python {tmp_path}/out/run/task.py metrics {tmp_path}/out/run"
    )
    # the hard stop: one timer, the worst case counted from the kernel's start
    assert len(started) == 1 and 1790 < started[0] <= e.worst_case_s() == 1800
    # the record
    assert res["sha"] == PIN and res["mode"] == "extract" and res["scored"] is False
    assert res["settings"] == {"minutes": 12, "eval_limit": 300, "session_s": 1740}
    assert list(res["parts"]) == ["install", "check", "train", "eval", "metrics"]
    assert res["check"] == {"verdict": "GO"} and res["steps"]["n"] == 14
    assert res["summary"] == {"verdict": "IMPROVED"} and len(res["evals"]) == 4
    assert res["reeval"] == [{"n": 300}] * 2
    # the metrics without each row's 300 completions; those stay in the bundle
    assert res["standard_metrics"] == {
        "matches_run": True,
        "rows": {
            "base": {"n": 300, "slot_f1": 0.5},
            "tuned": {"n": 300, "slot_f1": 0.5},
        },
    }
    assert "total_min" in res and not (tmp_path / "out" / "run" / "model").exists()
    import tarfile

    with tarfile.open(tmp_path / "b.tar.gz") as t:
        names = t.getnames()
    assert "out/run/standard_metrics.json" in names and "out/final.result.json" in names


@pytest.mark.parametrize(
    ("fail", "ran", "rc"),
    [
        ("install", ["install"], 1),
        ("check", ["install", "check"], 1),
        ("train", ["install", "check", "train"], 1),
        # a mismatch on re-scoring fails the session but not the metrics part
        ("eval", ["install", "check", "train", "eval", "metrics"], 1),
        ("metrics", ["install", "check", "train", "eval", "metrics"], 1),
    ],
)
def test_a_failed_part_stops_what_depends_on_it(monkeypatch, tmp_path, fail, ran, rc):
    _, _, got, res, calls, _ = fake_session(monkeypatch, tmp_path, fail=(fail,))
    assert got == rc and [c[0].removesuffix(".log") for c in calls] == ran
    assert res["parts"][fail]["rc"] == 1


def test_the_doc_states_the_kernels_settings():
    import math

    e = _script()
    cfg = e.SETTINGS["extract"]
    doc = " ".join(DOC.read_text().split())
    hours = math.ceil(e.worst_case_s() / 3600 * 100) / 100
    want = [
        f"stops itself at {cfg['session_s'] // 60} minutes",
        f"at most {hours:.2f} GPU hours",
        f"`rlsmith train --minutes {cfg['minutes']} --eval-limit {cfg['eval_limit']}`",
        "`rlsmith-extract-rehearsal`",
    ]
    rows = {
        cells[0]: cells[1:]
        for line in DOC.read_text().splitlines()
        if line.startswith("| ")
        for cells in [[x.strip() for x in line.strip("|").split("|")]]
    }
    for name, cap_s in cfg["caps"].items():
        assert rows[name][1] == f"{cap_s // 60} min", name
        assert rows[name][2] == f"{e.EXPECTED_S[name]} s", name
    assert rows["all"][2] == f"{sum(e.EXPECTED_S.values()):,} s"
    missing = [w for w in want if w not in doc]
    assert not missing, missing


def _prepare(tmp_path, sha=PIN, files_missing=False):
    """Run scripts/kaggle_extract_prepare.sh against a stub git that serves
    this tree."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    stub = bin_dir / "git"
    stub.write_text(
        "#!/bin/sh\n"
        'case "$*" in\n'
        f'  *rev-parse*) echo "{ROOT}" ;;\n'
        f'  *"cat-file -e {sha}:"*) exit {1 if files_missing else 0} ;;\n'
        "  *cat-file*) exit 0 ;;\n"
        '  *"branch -r"*) echo origin/stub ;;\n'
        f'  *show*) cat "{ROOT}/scripts/kaggle_extract.py" ;;\n'
        "  *) exit 9 ;;\n"
        "esac\n"
    )
    stub.chmod(0o755)
    env = {
        **os.environ,
        "HOME": str(tmp_path),
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
    }
    env.pop("RLSMITH_SHA", None)
    r = subprocess.run(
        ["sh", str(ROOT / "scripts" / "kaggle_extract_prepare.sh"), sha, "4"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return r, tmp_path / "Projects" / "notes" / "colab"


def test_prepare_writes_the_kernel_at_the_commit_and_does_not_push(tmp_path):
    r, colab = _prepare(tmp_path)
    assert r.returncode == 0, r.stderr + r.stdout
    name = "rlsmith-extract-rehearsal"
    assert [p.name for p in colab.iterdir()] == [f"kaggle-{name}"]
    meta = json.loads((colab / f"kaggle-{name}" / "kernel-metadata.json").read_text())
    assert meta["id"].endswith(f"/{name}") and meta["code_file"] == f"{name}.py"
    assert meta["enable_gpu"] and meta["enable_internet"] and meta["is_private"]
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    kernel = (colab / f"kaggle-{name}" / f"{name}.py").read_text()
    assert f'"RLSMITH_SHA", "{PIN}")' in kernel and '"RLSMITH_SEED", "4")' in kernel
    # only the pin and the seed differ from the committed script
    src = (ROOT / "scripts" / "kaggle_extract.py").read_text()
    assert kernel == src.replace(
        '"RLSMITH_SHA", "__SHA__")', f'"RLSMITH_SHA", "{PIN}")'
    ).replace('"RLSMITH_SEED", "0")', '"RLSMITH_SEED", "4")')
    assert "kaggle kernels push -p" in r.stdout and "after the allocation" in r.stdout
    script = (ROOT / "scripts" / "kaggle_extract_prepare.sh").read_text()
    code = [
        ln for ln in script.splitlines() if not ln.lstrip().startswith(("#", "echo"))
    ]
    assert not any("kaggle kernels" in ln for ln in code)  # it never pushes


def test_prepare_refuses_a_short_sha_or_a_commit_without_the_task(tmp_path):
    r, colab = _prepare(tmp_path, sha="abc1234")
    assert r.returncode == 2 and "full 40-character SHA" in r.stdout
    r, colab = _prepare(tmp_path, files_missing=True)
    assert r.returncode == 2 and "bench/tasks/snips_slots.py is not in" in r.stdout
    assert not colab.exists()


DRIVER = """
import importlib.util, os, sys, time
root, tmp, how = sys.argv[1:4]
os.environ["RLSMITH_SHA"] = "c" * 40
spec = importlib.util.spec_from_file_location("kaggle_extract", root + "/scripts/kaggle_extract.py")
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)
e.SETTINGS["extract"]["session_s"] = 3
e.HARD_STOP_S = 2
real = e.helpers
def helpers():
    if how == "hang":
        time.sleep(120)
    k = real()
    k.OUT, k.WORK, k.BUNDLE = tmp + "/out", tmp + "/work", tmp + "/b.tar.gz"
    k.out = lambda cmd: ""
    run = k.sh  # its default directory is the kernel's /tmp path
    k.sh = lambda cmd, cap_s, log: run(cmd, cap_s, log, cwd=k.WORK)
    k.install_cmd = lambda sha: "while :; do echo x >> " + tmp + "/beat; sleep 0.2; done"
    return k
e.helpers = helpers
raise SystemExit(e.main())
"""


def _drive(tmp_path, how):
    script = tmp_path / "driver.py"
    script.write_text(DRIVER)
    t = time.time()
    r = subprocess.run(
        [sys.executable, str(script), str(ROOT), str(tmp_path), how],
        capture_output=True,
        text=True,
        timeout=100,
    )
    return r, time.time() - t


def test_a_part_that_outlives_the_session_is_killed_with_its_children(tmp_path):
    """A real child: the install part loops forever in a 3 s session. The
    part's cap is what is left of the session, the whole process group is
    killed (the loop stops writing), and the session ends with the part
    recorded as timed out."""
    r, secs = _drive(tmp_path, "cap")
    assert r.returncode == 1 and "Traceback" not in r.stderr, r.stdout + r.stderr
    assert "TIMEOUT after" in r.stdout
    assert secs < 60  # 3 s plus a loaded machine's start, not forever
    res = json.loads((tmp_path / "out" / "install.result.json").read_text())
    assert res["parts"]["install"]["rc"] == 124 and list(res["parts"]) == ["install"]
    assert res["parts"]["install"]["seconds"] < 30
    beat = tmp_path / "beat"
    size = beat.stat().st_size
    assert size > 0
    time.sleep(1.5)
    assert beat.stat().st_size == size  # the shell and its loop are gone
    assert (tmp_path / "b.tar.gz").exists()


def test_the_hard_stop_ends_a_session_that_is_stuck_outside_a_part(tmp_path):
    """A real process: the helper fetch hangs for 120 s, so no part's cap
    can act. The timer set at the start ends the process at session + stop
    (3 + 2 s here), with exit code 3."""
    r, secs = _drive(tmp_path, "hang")
    assert r.returncode == 3, r.stdout + r.stderr
    assert secs < 60
