"""scripts/kaggle_h2h.py, the head-to-head kernel (rlsmith against TRL's
GRPO on GSM8K): its budget, its guards, its command lines and the record it
writes, with a fake shell in place of the GPU box. No GPU needed."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PIN = "c" * 40


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _script():
    return load_module("kaggle_h2h", ROOT / "scripts" / "kaggle_h2h.py")


def _json_kernel():
    return load_module("kaggle_json", ROOT / "scripts" / "kaggle_json.py")


arm = load_module("trl_arm", ROOT / "bench" / "trl_arm.py")
h2h = load_module("h2h_eval", ROOT / "bench" / "h2h_eval.py")


# -- settings and budget -------------------------------------------------------


def test_the_scored_rlsmith_arm_is_the_frozen_math_mode():
    """One rlsmith arm of a scored session is scripts/kaggle_json.py's
    1-seed math mode: the same budget, held-out set and command line."""
    k, j = _script(), _json_kernel()
    cfg, math = k.SETTINGS["scored"], j.SETTINGS["math"]
    assert k.EXAMPLE == "math" == math["examples"][0]["example"]
    assert cfg["minutes"] == math["minutes"] == 40
    assert cfg["eval_limit"] == math["eval_limit"] == 0  # all 1,319 problems
    assert cfg["gpus"] == math["gpus"] == 2
    assert cfg["caps"]["train"] == math["caps"]["train"] == 3000
    assert cfg["caps"]["eval"] == math["caps"]["eval"] == 600
    for seed in (0, 1, 2):
        ours = k.train_args(cfg, seed, "/r", "task_math")
        theirs = j.train_args({**math, **math["examples"][0]}, seed, "/r", "task_math")
        assert ours == theirs
        assert ours == [
            "train", "task_math/task.py", "--minutes", "40",
            "--seed", str(seed), "--out", "/r",
        ]  # fmt: skip
    # the install and the GPU check are that kernel's own
    assert k.install_cmd(PIN).startswith(j.install_cmd(PIN) + " && ")
    assert k.gpu_check(2) == j.gpu_check(2)
    assert (k.REPO_URL, k.VENV) == (j.REPO_URL, j.VENV)


def test_the_scored_session_cap_is_the_sum_of_its_parts():
    """install + the base evaluation + two trainings + two evaluations, each
    at its cap, and 60 s for the hard stop: 2.44 h a seed at most."""
    k = _script()
    cfg = k.SETTINGS["scored"]
    assert cfg["caps"] == {"install": 900, "eval_base": 600, "train": 3000, "eval": 600}
    assert cfg["session_s"] == 900 + 600 + 2 * 3000 + 2 * 600 == 8700
    worst = cfg["session_s"] + k.HARD_STOP_S
    assert worst == 8760 and k.HARD_STOP_S == 60
    assert worst / 3600 <= 2.44 and 3 * worst / 3600 <= 7.3
    assert cfg["trl_configs"] == ("ddp2-b8",)  # one fixed configuration
    # a training that stops on its budget fits its cap: the model loads, the
    # in-run base evaluation and the save have 10 minutes
    assert cfg["minutes"] * 60 + 600 <= cfg["caps"]["train"]


def test_the_rehearsal_stops_itself_within_half_an_hour():
    k = _script()
    cfg = k.SETTINGS["rehearsal"]
    assert cfg["session_s"] + k.HARD_STOP_S == 1800  # 0.5 h, hard stop included
    assert cfg["minutes"] == 4 and cfg["eval_limit"] == 100 and cfg["gpus"] == 2
    assert cfg["caps"] == {"install": 600, "eval_base": 180, "train": 480, "eval": 180}
    assert cfg["minutes"] * 60 < cfg["caps"]["train"]
    # every TRL configuration is tried, the default launch first
    assert cfg["trl_configs"] == ("ddp2-b8", "ddp2-b4", "gpu1-b8", "gpu1-b4")
    assert set(cfg["trl_configs"]) == set(k.TRL_CONFIGS)
    # with the first TRL configuration working, every part at its cap fits
    # but for 360 s; one failed attempt at its cap does not, so the caps
    # shrink to what is left (test_caps_shrink_to_what_is_left)
    caps = cfg["caps"]
    one_pass = (
        caps["install"] + caps["eval_base"] + 2 * caps["train"] + 2 * caps["eval"]
    )
    assert one_pass == 2100 and one_pass - cfg["session_s"] == 360
    # the same parts as the scored mode, so the rehearsal runs its code paths
    assert set(cfg) == set(k.SETTINGS["scored"])
    assert set(cfg["caps"]) == set(k.SETTINGS["scored"]["caps"])
    assert set(k.SETTINGS) == {"rehearsal", "scored"}


def test_trl_gets_at_least_rlsmiths_training_time():
    """rlsmith's --minutes covers its training and its final evaluation
    (the trainer holds back a reserve); TRL's budget is the same number of
    seconds for training steps alone."""
    k = _script()
    for mode, cfg in k.SETTINGS.items():
        assert k.trl_budget_s(cfg) == cfg["minutes"] * 60, mode
        cmd = k.trl_cmd(cfg, "ddp2-b8", 0, "/r", "task_math")
        assert f"--budget-s {cfg['minutes'] * 60} " in cmd
    src = (ROOT / "src" / "rlsmith" / "trainer.py").read_text()
    assert "reserve = sum(r.seconds for r in by_name.values()) * 1.5 + 30.0" in src
    assert 'if rec["wall_s"] + mean_step + reserve > budget:' in src
    # and TRL stops by the same rule with no reserve (tests/test_trl_arm.py)
    assert (
        "wall_s + wall_s / steps_done > budget_s"
        in (ROOT / "bench" / "trl_arm.py").read_text()
    )


def test_the_arm_order_alternates_across_the_three_seeds():
    k = _script()
    assert k.ORDER == {
        0: ("rlsmith", "trl"),
        1: ("trl", "rlsmith"),
        2: ("rlsmith", "trl"),
    }
    assert all(sorted(o) == sorted(k.ARMS) for o in k.ORDER.values())


def test_the_rehearsal_runs_a_seed_no_scored_session_runs():
    k = _script()
    assert k.REHEARSAL_SEED == 3 and k.REHEARSAL_SEED not in k.ORDER
    assert k.order_of("rehearsal", 3) == ("rlsmith", "trl")
    for s in (0, 1, 2, 4, None):
        assert k.order_of("rehearsal", s) is None
    for s in (0, 1, 2):
        assert k.order_of("scored", s) == k.ORDER[s]
    assert k.order_of("scored", 3) is None and k.order_of("later", 0) is None


def test_caps_shrink_to_what_is_left_of_the_session(monkeypatch):
    k = _script()
    cfg = k.SETTINGS["rehearsal"]
    assert k.cap("train", cfg) == pytest.approx(480, abs=1)
    monkeypatch.setattr(k, "T0", k.time.time() - cfg["session_s"] + 100)
    assert 99 <= k.cap("train", cfg) <= 100
    monkeypatch.setattr(k, "T0", k.time.time() - cfg["session_s"] - 5)
    assert k.cap("train", cfg) == 1.0


def test_refuses_to_run_without_a_pinned_commit_mode_and_seed(capsys, monkeypatch):
    k = _script()
    # placeholders in the repo
    assert (k.SHA, k.MODE, k.SEED) == ("__SHA__", "__MODE__", "__SEED__")
    assert k.main() == 2
    assert "set SHA, MODE and SEED" in capsys.readouterr().out
    monkeypatch.setattr(k, "SHA", PIN)
    assert k.main() == 2  # no mode
    monkeypatch.setattr(k, "MODE", "scored")
    assert k.main() == 2  # no seed
    monkeypatch.setattr(k, "SEED", "3")
    assert k.main() == 2  # not one of the three seeds
    monkeypatch.setattr(k, "SEED", "-1")
    assert k.main() == 2


# -- the command lines ---------------------------------------------------------


def test_every_command_the_kernel_runs_parses():
    from rlsmith import cli

    k = _script()
    for mode, cfg in k.SETTINGS.items():
        a = cli.parser().parse_args(k.train_args(cfg, 2, "/r", "task_math"))
        assert (a.task, a.minutes, a.seed) == ("task_math/task.py", cfg["minutes"], 2)
        assert a.eval_limit == cfg["eval_limit"], mode
        # everything else is rlsmith's default, which the TRL arm shares
        assert (a.prompts, a.group, a.lr, a.steps) == (32, 8, 3e-6, 200)
        for name, c in k.TRL_CONFIGS.items():
            argv = k.trl_cmd(cfg, name, 2, "/r", "task_math").split()
            at = argv.index(f"{k.SRC}/bench/trl_arm.py")
            t = arm.parser().parse_args(argv[at + 1 :])
            assert (t.task, t.out, t.seed) == ("task_math/task.py", "/r", 2)
            assert t.budget_s == cfg["minutes"] * 60
            assert t.per_device_batch == c["per_device"]
            assert (t.prompts, t.group, t.lr, t.max_steps) == (32, 8, 3e-6, 200)
            assert t.model is None and not t.cpu and t.precision == "auto"
            # and one optimizer step is still 256 completions
            assert arm.grad_accum(32, 8, c["procs"], c["per_device"]) * c["procs"] * c[
                "per_device"
            ] == (256)
        base = k.eval_cmd(cfg, "task_math", "base").split()
        e = h2h.parser().parse_args(base[base.index("score") :])
        assert (e.cmd, e.model, e.against) == ("score", None, None)
        assert (e.name, e.limit) == ("base", cfg["eval_limit"])
        assert e.out == f"{k.OUT}/base.eval.json"
        tuned = k.eval_cmd(cfg, "task_math", "trl", "/r/model", "/b.json").split()
        e = h2h.parser().parse_args(tuned[tuned.index("score") :])
        assert (e.model, e.against, e.limit) == (
            "/r/model",
            "/b.json",
            cfg["eval_limit"],
        )
    p = k.pair_cmd().split()
    e = h2h.parser().parse_args(p[p.index("compare") :])
    # second minus first: rlsmith minus TRL
    assert e.first.endswith("/trl.eval.json") and e.second.endswith(
        "/rlsmith.eval.json"
    )
    assert e.out == f"{k.OUT}/pair.json"
    cli.parser().parse_args(["init", "task_math", "--example", "math"])


def test_trl_is_launched_the_way_its_own_cli_launches_it():
    """`trl grpo` runs torchrun with one process per GPU (trl 1.21.0,
    trl/cli/commands/training.py); one process may see one GPU only."""
    k = _script()
    cfg = k.SETTINGS["scored"]
    two = k.trl_cmd(cfg, "ddp2-b8", 0, "/r", "task_math")
    assert two.startswith(
        f"{k.VENV}/bin/python -m torch.distributed.run --local_addr 127.0.0.1 "
        f"--nproc_per_node 2 {k.SRC}/bench/trl_arm.py "
    )
    assert "CUDA_VISIBLE_DEVICES" not in two and "--per-device-batch 8" in two
    one = k.trl_cmd(cfg, "gpu1-b4", 0, "/r", "task_math")
    assert one.startswith(
        f"CUDA_VISIBLE_DEVICES=0 {k.VENV}/bin/python {k.SRC}/bench/trl_arm.py "
    )
    assert "torch.distributed" not in one and "--per-device-batch 4" in one
    assert k.TRL_CONFIGS["ddp2-b8"] == {"procs": 2, "per_device": 8}
    spec = importlib.util.find_spec("trl.cli.commands.training")
    src = Path(spec.origin).read_text()
    assert "from torch.distributed.run import" in src
    assert (
        'launch_args = ["--nproc_per_node", str(nproc_per_node), *launch_args]' in src
    )


def test_the_install_part_pins_the_commit_trl_and_the_bench_scripts():
    k = _script()
    cmd = k.install_cmd(PIN)
    assert "uv pip install" not in cmd  # would take the CPU-only torch source
    assert f"{k.VENV}/bin/python -m pip install -q 'git+{k.REPO_URL}@{PIN}'" in cmd
    assert f"{k.VENV}/bin/python -m pip install -q 'trl=={k.TRL_VERSION}'" in cmd
    assert cmd.index("git+") < cmd.index("trl==")  # rlsmith's torch first
    assert f"git clone -q {k.REPO_URL} {k.SRC}" in cmd
    assert f"git -C {k.SRC} checkout -q {PIN}" in cmd
    assert cmd.endswith(f'test "$(git -C {k.SRC} rev-parse HEAD)" = {PIN}')
    src = (ROOT / "scripts" / "kaggle_h2h.py").read_text()
    assert "install_cmd(SHA)" in src and "gpu_check(cfg['gpus'])" in src
    assert "versions_check(TRL_VERSION)" in src


def test_the_install_part_fails_on_the_wrong_trl():
    k = _script()
    ok = subprocess.run(
        [sys.executable, "-c", k.versions_check(k.TRL_VERSION)],
        capture_output=True,
        text=True,
    )
    assert ok.returncode == 0, ok.stderr
    line = next(x for x in ok.stdout.splitlines() if x.startswith("VERSIONS "))
    v = json.loads(line.removeprefix("VERSIONS "))
    assert v["trl"] == k.TRL_VERSION
    assert set(v) == {
        "rlsmith", "trl", "torch", "transformers", "accelerate", "datasets"
    }  # fmt: skip
    bad = subprocess.run(
        [sys.executable, "-c", k.versions_check("0.0.1")],
        capture_output=True,
        text=True,
    )
    assert bad.returncode == 1 and "VERSIONS " in bad.stdout
    assert "not the version this session pins" in bad.stderr
    # the transformers bounds are rlsmith's own pin
    import tomllib

    deps = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"][
        "dependencies"
    ]
    assert "transformers>=5.0,<5.40" in deps
    assert "(5, 0) <= t < (5, 40)" in k.versions_check(k.TRL_VERSION)
    for version, want in (("5.39.9", 0), ("5.40.0", 1), ("4.57.0", 1), ("6.0.0", 1)):
        fake = k.versions_check(k.TRL_VERSION).replace(
            "v = {n: m.version(n) for n in",
            f"m.version = lambda n, real=m.version: {version!r} "
            "if n == 'transformers' else real(n); v = {n: m.version(n) for n in",
        )
        assert version in fake
        got = subprocess.run([sys.executable, "-c", fake], capture_output=True)
        assert got.returncode == want, version


def test_read_versions_takes_the_install_logs_last_line(tmp_path):
    k = _script()
    log = tmp_path / "install.log"
    log.write_text('noise\nVERSIONS {"trl": "0"}\nTORCH 2\nVERSIONS {"trl": "1"}\nx\n')
    assert k.read_versions(str(log)) == {"trl": "1"}
    log.write_text("no line\n")
    assert k.read_versions(str(log)) is None
    assert k.read_versions(str(tmp_path / "absent.log")) is None


# -- running a part: a real child ---------------------------------------------------

CHILD = """
import subprocess, sys, time
# as torchrun starts a worker: a session of its own
w = subprocess.Popen(
    [sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True
)
open(sys.argv[1], "w").write(str(w.pid))
print("started", flush=True)
time.sleep(120)
"""


def test_a_part_that_runs_out_of_time_takes_its_workers_with_it(monkeypatch, tmp_path):
    """torchrun's workers are in sessions of their own: a kill of the
    command's process group would leave them holding the GPUs."""
    k = _script()
    monkeypatch.setattr(k, "OUT", str(tmp_path))
    (tmp_path / "child.py").write_text(CHILD)
    pidfile = tmp_path / "worker.pid"
    t = k.time.time()
    rc, secs = k.sh(
        f"{sys.executable} {tmp_path}/child.py {pidfile}",
        3.0,
        "part.log",
        str(tmp_path),
    )
    assert rc == 124 and 3.0 <= secs < 30
    worker = int(pidfile.read_text())
    for _ in range(50):
        if not k.alive(worker):
            break
        k.time.sleep(0.1)
    assert not k.alive(worker), "the worker outlived its part"
    assert k.time.time() - t < 40
    assert "started" in (tmp_path / "part.log").read_text()
    # a part that ends in time keeps its own exit code and its output
    rc, _ = k.sh("echo fine; exit 7", 30.0, "ok.log", str(tmp_path))
    assert rc == 7 and (tmp_path / "ok.log").read_text() == "fine\n"
    rc, _ = k.sh("true", 30.0, "zero.log", str(tmp_path))
    assert rc == 0


def test_descendants_finds_children_of_children():
    k = _script()
    p = subprocess.Popen(
        [sys.executable, "-c",
         "import subprocess, sys, time; "
         "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], "
         "start_new_session=True); print('up', flush=True); time.sleep(60)"],
        stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    try:
        assert p.stdout.readline().strip() == "up"
        below = k.descendants(p.pid)
        assert len(below) == 1 and p.pid not in below
        assert k.descendants(below[0]) == []
        pids = k.kill_tree(p.pid, grace_s=5.0)
        assert pids == [p.pid, *below]
        p.wait(timeout=10)
        for _ in range(50):
            if not k.alive(below[0]):
                break
            k.time.sleep(0.1)
        assert not k.alive(below[0])
    finally:
        p.kill()
        p.stdout.close()


# -- the session, with a fake shell ----------------------------------------------

N_HELD = 20


def eval_json(name: str, solved: list[int], model: str = "m") -> dict:
    return {
        "name": name,
        "keys": [f"k{i}" for i in range(len(solved))],
        "metric": [float(x) for x in solved],
        "reward": [float(x) for x in solved],
        "solved": [bool(x) for x in solved],
        "seconds": 3.0,
        "tokens": 99,
        "completions": [""] * len(solved),
        "summary": {
            "name": name,
            "n": len(solved),
            "accuracy": sum(solved) / len(solved),
        },
        "model": model,
        "solved_count": sum(solved),
    }


SOLVED = {
    "base": [1] * 6 + [0] * 14,
    "rlsmith": [1] * 10 + [0] * 10,
    "tuned": [1] * 10 + [0] * 10,
    "trl": [1] * 8 + [0] * 12,
}


def fake_shell(k, fail=(), timeout=(), inrun_differs=False):
    """Stands in for k.sh: records each command and its cap, and writes what
    the real command would leave behind, from its own arguments."""
    calls = []

    def after(argv, flag):
        return argv[argv.index(flag) + 1]

    def sh(cmd, cap_s, log, cwd=None):
        calls.append((log, cmd, cap_s))
        name = log.removesuffix(".log")
        argv = cmd.split()
        out = Path(k.OUT)
        bad = name in fail or name in timeout
        if name == "install":
            (out / log).write_text(
                "TORCH 2.6 cuda 12 devices 2\n"
                'VERSIONS {"rlsmith": "0.1", "trl": "1.21.0", "torch": "2.6"}\n'
            )
        elif "trl_arm.py" in cmd:
            run = Path(after(argv, "--out"))
            run.mkdir(parents=True)
            procs = 2 if "--nproc_per_node" in argv else 1
            if bad:
                (out / log).write_text("torch.OutOfMemoryError: CUDA out of memory.\n")
                (run / "rank0.jsonl").write_text(
                    json.dumps({"step": 0, "rollout_s": 5.0, "max_allocated_gb": 14.2,
                                "max_reserved_gb": 14.6, "device": 0}) + "\n"
                )  # fmt: skip
            else:
                (out / log).write_text("saved\n")
                steps = [
                    {"step": i, "wall_s": 20.0 * (i + 1), "step_s": 20.0,
                     "rollout_s": 8.0, "reward_mean": 0.3, "completion_len_mean": 400.0,
                     "completion_tokens": 102400, "clipped_ratio": 0.5,
                     "frac_reward_zero_std": 0.25, "rank0_completions": 256 // procs,
                     "rank0_tokens": 102400 // procs, "rank0_kept_tokens": 30000,
                     "rank0_stop_cut_frac": 0.9}
                    for i in range(3)
                ]  # fmt: skip
                (run / "steps.jsonl").write_text(
                    "".join(json.dumps(s) + "\n" for s in steps)
                )
                for r in range(procs):
                    rows = [
                        {"step": i, "rollout_s": 8.0 + r, "device": r,
                         "max_allocated_gb": 9.0 + r + i, "max_reserved_gb": 10.0 + r + i}
                        for i in range(3)
                    ]  # fmt: skip
                    (run / f"rank{r}.jsonl").write_text(
                        "".join(json.dumps(x) + "\n" for x in rows)
                    )
                (run / "summary.json").write_text(
                    json.dumps({"steps": 3, "stopped": "budget", "processes": procs})
                )
                (run / "config.json").write_text(
                    json.dumps({"tool": "trl", "processes": procs})
                )
                (run / "model").mkdir()
                (run / "model" / "model.safetensors").write_bytes(b"x" * 64)
        elif "/bin/rlsmith train " in cmd:
            run = Path(after(argv, "--out"))
            run.mkdir(parents=True)
            (out / log).write_text("VERDICT\n")
            steps = [
                {"step": i, "step_s": 9.0, "reward_mean": 0.4, "accuracy": 0.4,
                 "completion_len_mean": 200.0, "groups_learning": 20,
                 "mem_gb": {"cuda:0": 11.0, "cuda:1": 3.5}, "wall_s": 9.0 * (i + 1),
                 "rollout_s": 3.0, "train_s": 5.5, "rollout_tokens": 51200,
                 "generated_tokens": 60000, "rows_trained": 160}
                for i in range(5)
            ]  # fmt: skip
            (run / "steps.jsonl").write_text(
                "".join(json.dumps(s) + "\n" for s in steps)
            )
            (run / "summary.json").write_text(json.dumps({"verdict": "IMPROVED"}))
            (run / "config.json").write_text(
                json.dumps({"args": {"seed": int(after(argv, "--seed"))}})
            )
            tuned = list(SOLVED["tuned"])
            if inrun_differs:
                tuned[0] = 0
            (run / "evals.jsonl").write_text(
                json.dumps(eval_json("base", SOLVED["base"])) + "\n"
                + json.dumps(eval_json("tuned", tuned)) + "\n"
            )  # fmt: skip
            if not bad:
                (run / "model").mkdir()
                (run / "model" / "model.safetensors").write_bytes(b"x" * 64)
        elif "h2h_eval.py score" in cmd:
            (out / log).write_text("scored\n")
            if not bad:
                who = after(argv, "--name")
                model = after(argv, "--model") if "--model" in argv else "the task's"
                if who != "base":
                    assert Path(model, "model.safetensors").exists(), model
                rec = eval_json(who, SOLVED[who], model)
                if "--against" in argv:
                    rec["vs_base"] = {
                        "diff": rec["summary"]["accuracy"] - 0.3,
                        "ci95": [-0.1, 0.4],
                        "n": N_HELD,
                    }
                Path(after(argv, "--out")).write_text(json.dumps(rec))
                if " compare " in cmd:
                    tail = argv[argv.index("compare") :]
                    Path(after(tail, "--out")).write_text(
                        json.dumps({"a": "trl", "b": "rlsmith", "diff": 0.1,
                                    "ci95": [-0.1, 0.3]})
                    )  # fmt: skip
        rc = 124 if name in timeout else int(name in fail)
        return rc, 1.0

    return sh, calls


def run_kernel(monkeypatch, tmp_path, mode="scored", seed=None, **kw):
    if seed is None:
        seed = 3 if mode == "rehearsal" else 0
    k = _script()
    monkeypatch.setattr(k, "SHA", PIN)
    monkeypatch.setattr(k, "MODE", mode)
    monkeypatch.setattr(k, "SEED", str(seed))
    monkeypatch.setattr(k, "OUT", str(tmp_path / "out"))
    monkeypatch.setattr(k, "BUNDLE", str(tmp_path / "b.tar.gz"))
    monkeypatch.setattr(k, "WORK", str(tmp_path / "work"))
    smi = iter(range(10**6))
    monkeypatch.setattr(
        k,
        "out",
        lambda cmd, timeout=120: f"{next(smi)}\n7" if "memory.used" in cmd else "",
    )
    timers = []

    class Timer:
        def __init__(self, interval, fn):
            timers.append(self)
            self.interval, self.fn, self.started, self.cancelled = interval, fn, 0, 0

        def start(self):
            self.started += 1

        def cancel(self):
            self.cancelled += 1

    monkeypatch.setattr(k.threading, "Timer", Timer)
    sh, calls = fake_shell(k, **kw)
    monkeypatch.setattr(k, "sh", sh)
    rc = k.main()
    out = tmp_path / "out"
    final = out / "final.result.json"
    res = json.loads(final.read_text()) if final.exists() else None
    return k, rc, res, calls, timers


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_scored_session_runs_both_arms_in_the_seeds_order(
    monkeypatch, tmp_path, seed
):
    k, rc, res, calls, timers = run_kernel(monkeypatch, tmp_path, seed=seed)
    assert rc == 0
    first, second = k.ORDER[seed]
    logs = [c[0] for c in calls]
    assert logs == [
        "install.log",
        "eval_base.log",
        f"train_{first}.log",
        f"eval_{first}.log",
        f"train_{second}.log",
        f"eval_{second}.log",
    ]
    by_log = {c[0]: c for c in calls}
    caps = k.SETTINGS["scored"]["caps"]
    assert by_log["install.log"][2] == caps["install"] == 900
    assert by_log["eval_base.log"][2] == caps["eval_base"] == 600
    for a in k.ARMS:
        assert by_log[f"train_{a}.log"][2] == caps["train"] == 3000
        assert by_log[f"eval_{a}.log"][2] == caps["eval"] == 600
        assert f"--seed {seed} " in by_log[f"train_{a}.log"][1]
    out = tmp_path / "out"
    # the commands: the pinned install, rlsmith's own line, TRL's default launch
    assert (
        PIN in by_log["install.log"][1]
        and "rlsmith --version" in by_log["install.log"][1]
    )
    assert by_log["eval_base.log"][1].startswith(
        f"{k.VENV}/bin/rlsmith init task_math --example math && "
    )
    assert "--model" not in by_log["eval_base.log"][1]
    assert "--limit" not in by_log["eval_base.log"][1]  # every held-out item
    assert by_log["train_rlsmith.log"][1] == (
        f"{k.VENV}/bin/rlsmith train task_math/task.py --minutes 40 "
        f"--seed {seed} --out {out}/run_rlsmith"
    )
    assert "--nproc_per_node 2 " in by_log["train_trl.log"][1]
    assert "--budget-s 2400 " in by_log["train_trl.log"][1]
    for a in k.ARMS:
        cmd = by_log[f"eval_{a}.log"][1]
        assert f"--model {out}/run_{a}/model " in cmd
        assert f"--against {out}/base.eval.json" in cmd and f"--name {a} " in cmd
    # the pair is computed once, with the second arm's evaluation
    assert " compare " not in by_log[f"eval_{first}.log"][1]
    assert by_log[f"eval_{second}.log"][1].endswith(k.pair_cmd())

    assert res["sha"] == PIN and res["mode"] == "scored" and res["seed"] == seed
    assert res["order"] == [first, second] and list(res["arms"]) == [first, second]
    assert res["example"] == "math" and res["trl_version"] == k.TRL_VERSION
    assert res["settings"] == {
        "minutes": 40,
        "trl_budget_s": 2400,
        "eval_limit": 0,
        "trl_configs": ["ddp2-b8"],
        "session_s": 8700,
    }
    assert res["versions"] == {"rlsmith": "0.1", "trl": "1.21.0", "torch": "2.6"}
    assert list(res["parts"]) == [x.removesuffix(".log") for x in logs]
    for p in res["parts"].values():
        assert p["rc"] == 0 and p["seconds"] == 1.0 and "t_end_min" in p
        assert len(p["gpu_peak_mib"]) == 2 and p["gpu_peak_mib"][1] == 7
    peaks = [p["gpu_peak_mib"][0] for p in res["parts"].values()]
    assert peaks == sorted(peaks) and len(set(peaks)) == len(peaks)  # per part

    base = res["base"]
    assert base["solved_count"] == 6 and base["summary"]["n"] == N_HELD
    assert base["solved"] == "1" * 6 + "0" * 14 and base["vs_base"] is None
    rl, trl = res["arms"]["rlsmith"], res["arms"]["trl"]
    assert rl["eval"]["solved_count"] == 10 and trl["eval"]["solved_count"] == 8
    for a in (rl, trl):
        assert a["eval"]["keys_sha"] == base["keys_sha"]  # the same items
        assert (
            a["eval"]["vs_base"]["n"] == N_HELD and len(a["eval"]["solved"]) == N_HELD
        )
    assert res["rlsmith_minus_trl"] == {
        "a": "trl",
        "b": "rlsmith",
        "diff": 0.1,
        "ci95": [-0.1, 0.3],
    }
    # rlsmith: kaggle_json's record plus the series the speed ratios read
    assert (
        rl["summary"] == {"verdict": "IMPROVED"}
        and rl["config"]["args"]["seed"] == seed
    )
    assert rl["steps"]["n"] == 5 and rl["steps"]["wall_s"] == [
        9.0,
        18.0,
        27.0,
        36.0,
        45.0,
    ]
    assert rl["steps"]["rollout_s"] == [3.0] * 5 and rl["steps"]["step_s"] == [9.0] * 5
    assert rl["steps"]["rollout_tokens"] == [51200] * 5
    assert rl["steps"]["reward_mean"] == [0.4] * 5
    assert rl["steps"]["mem_gb"] == {"cuda:0": 11.0, "cuda:1": 3.5}
    assert rl["inrun_equal"] == {"base": True, "tuned": True}
    assert [e["name"] for e in rl["evals"]] == ["base", "tuned"]
    # TRL: its configuration, its steps, each process's memory
    assert trl["config_used"] == "ddp2-b8" and trl["summary"]["stopped"] == "budget"
    assert trl["attempts"] == [
        {
            "config": "ddp2-b8",
            "procs": 2,
            "per_device": 8,
            "part": "train_trl",
            "rc": 0,
            "steps_n": 3,
            "mem_gb": trl["steps"]["mem_gb"],
            "oom": False,
            "tail": "saved\n",
        }
    ]
    assert trl["steps"]["n"] == 3 and trl["steps"]["wall_s"] == [20.0, 40.0, 60.0]
    assert trl["steps"]["rollout_s"] == [9.0] * 3  # the slower process
    assert trl["steps"]["rollout_s_rank0"] == [8.0] * 3
    assert trl["steps"]["completion_tokens"] == [102400] * 3
    assert trl["steps"]["reward_mean"] == [0.3] * 3
    assert trl["steps"]["mem_gb"] == {
        "0": {"device": 0, "max_allocated_gb": 11.0, "max_reserved_gb": 12.0},
        "1": {"device": 1, "max_allocated_gb": 12.0, "max_reserved_gb": 13.0},
    }
    assert "inrun_equal" not in trl and "total_min" in res
    # the models were scored and removed; the bundle never holds one
    for a in k.ARMS:
        assert not (out / f"run_{a}" / "model").exists()
        assert (out / f"run_{a}" / "steps.jsonl").exists()
    with tarfile.open(tmp_path / "b.tar.gz") as t:
        names = t.getnames()
    assert "out/final.result.json" in names and "out/run_trl/rank1.jsonl" in names
    assert not any("/model" in n for n in names)
    # the record after every part, and the hard stop 60 s after the session cap
    for name in res["parts"]:
        assert (out / f"{name}.result.json").exists(), name
    assert [t.interval for t in timers] == [8700 + 60]
    assert timers[0].started == 1 and timers[0].cancelled == 1


def test_the_rehearsal_runs_the_scored_modes_parts_on_a_short_budget(
    monkeypatch, tmp_path
):
    k, rc, res, calls, timers = run_kernel(monkeypatch, tmp_path, mode="rehearsal")
    assert rc == 0
    assert [c[0] for c in calls] == [
        "install.log",
        "eval_base.log",
        "train_rlsmith.log",
        "eval_rlsmith.log",
        "train_trl.log",
        "eval_trl.log",
    ]
    by_log = {c[0]: c for c in calls}
    assert " --minutes 4 " in by_log["train_rlsmith.log"][1]
    assert by_log["train_rlsmith.log"][1].endswith("--eval-limit 100")
    assert "--budget-s 240 " in by_log["train_trl.log"][1]
    for log in ("eval_base.log", "eval_rlsmith.log", "eval_trl.log"):
        assert "--limit 100" in by_log[log][1]
    caps = k.SETTINGS["rehearsal"]["caps"]
    assert [c[2] for c in calls] == [
        caps["install"], caps["eval_base"], caps["train"], caps["eval"],
        caps["train"], caps["eval"],
    ]  # fmt: skip
    assert res["mode"] == "rehearsal" and res["order"] == ["rlsmith", "trl"]
    assert res["arms"]["trl"]["config_used"] == "ddp2-b8"
    assert set(res) == {
        "sha", "mode", "seed", "example", "order", "trl_version", "settings",
        "parts", "arms", "host", "versions", "base", "rlsmith_minus_trl",
        "total_min",
    }  # fmt: skip
    assert [t.interval for t in timers] == [1800]


def test_the_rehearsal_finds_the_trl_configuration_that_runs(monkeypatch, tmp_path):
    """Two configurations run out of memory; the third trains and is the
    one scored. Each attempt keeps its own directory, log and memory."""
    k, rc, res, calls, _ = run_kernel(
        monkeypatch, tmp_path, mode="rehearsal", fail=("train_trl", "train_trl_2")
    )
    assert rc == 0
    logs = [c[0] for c in calls]
    assert logs[4:] == [
        "train_trl.log",
        "train_trl_2.log",
        "train_trl_3.log",
        "eval_trl.log",
    ]
    by_log = {c[0]: c[1] for c in calls}
    out = tmp_path / "out"
    assert "--nproc_per_node 2 " in by_log["train_trl.log"]
    assert "--per-device-batch 8" in by_log["train_trl.log"]
    assert f"--out {out}/run_trl " in by_log["train_trl.log"]
    assert "--nproc_per_node 2 " in by_log["train_trl_2.log"]
    assert "--per-device-batch 4" in by_log["train_trl_2.log"]
    assert f"--out {out}/run_trl_2 " in by_log["train_trl_2.log"]
    assert by_log["train_trl_3.log"].startswith("CUDA_VISIBLE_DEVICES=0 ")
    assert "--per-device-batch 8" in by_log["train_trl_3.log"]
    assert f"--model {out}/run_trl_3/model " in by_log["eval_trl.log"]
    trl = res["arms"]["trl"]
    assert trl["config_used"] == "gpu1-b8"
    assert [
        (a["config"], a["rc"], a["oom"], a["steps_n"]) for a in trl["attempts"]
    ] == [
        ("ddp2-b8", 1, True, 0),
        ("ddp2-b4", 1, True, 0),
        ("gpu1-b8", 0, False, 3),
    ]
    assert trl["attempts"][0]["mem_gb"] == {
        "0": {"device": 0, "max_allocated_gb": 14.2, "max_reserved_gb": 14.6}
    }
    assert "out of memory" in trl["attempts"][0]["tail"]
    assert trl["attempts"][2]["procs"] == 1 and trl["config"]["processes"] == 1
    assert trl["steps"]["n"] == 3 and trl["eval"]["solved_count"] == 8
    assert set(res["parts"]) >= {"train_trl", "train_trl_2", "train_trl_3", "eval_trl"}
    assert res["parts"]["train_trl_2"]["rc"] == 1
    assert not (out / "run_trl_3" / "model").exists()
    assert "rlsmith_minus_trl" in res


def test_a_trl_attempt_that_runs_out_of_time_ends_the_search(monkeypatch, tmp_path):
    k, rc, res, calls, _ = run_kernel(
        monkeypatch, tmp_path, mode="rehearsal", timeout=("train_trl",)
    )
    assert rc == 1
    assert [c[0] for c in calls][4:] == ["train_trl.log"]
    trl = res["arms"]["trl"]
    assert [a["rc"] for a in trl["attempts"]] == [124]
    assert "config_used" not in trl and "eval" not in trl
    # rlsmith's items are whole without TRL
    assert res["arms"]["rlsmith"]["eval"]["solved_count"] == 10
    assert "rlsmith_minus_trl" not in res


def test_no_trl_configuration_working_leaves_rlsmiths_record_whole(
    monkeypatch, tmp_path
):
    every = ("train_trl", "train_trl_2", "train_trl_3", "train_trl_4")
    k, rc, res, calls, _ = run_kernel(
        monkeypatch, tmp_path, mode="rehearsal", fail=every
    )
    assert rc == 1
    assert [c[0] for c in calls][4:] == [f"{x}.log" for x in every]
    assert [a["config"] for a in res["arms"]["trl"]["attempts"]] == list(
        k.SETTINGS["rehearsal"]["trl_configs"]
    )
    assert "config_used" not in res["arms"]["trl"]
    assert res["arms"]["rlsmith"]["inrun_equal"] == {"base": True, "tuned": True}


def test_a_failed_arm_does_not_stop_the_other(monkeypatch, tmp_path):
    # seed 0: rlsmith first, and its training fails
    k, rc, res, calls, _ = run_kernel(monkeypatch, tmp_path, fail=("train_rlsmith",))
    assert rc == 1
    assert [c[0] for c in calls] == [
        "install.log",
        "eval_base.log",
        "train_rlsmith.log",
        "train_trl.log",
        "eval_trl.log",
    ]
    assert " compare " not in calls[-1][1]  # nothing to pair with
    assert res["parts"]["train_rlsmith"]["rc"] == 1
    assert (
        "eval" not in res["arms"]["rlsmith"]
        and res["arms"]["rlsmith"]["steps"]["n"] == 5
    )
    assert res["arms"]["trl"]["eval"]["solved_count"] == 8
    assert "rlsmith_minus_trl" not in res
    # seed 1: TRL first, and its one scored configuration fails
    k, rc, res, calls, _ = run_kernel(
        monkeypatch, tmp_path / "s1", seed=1, fail=("train_trl",)
    )
    assert rc == 1
    assert [c[0] for c in calls][2:] == [
        "train_trl.log",
        "train_rlsmith.log",
        "eval_rlsmith.log",
    ]
    assert res["arms"]["rlsmith"]["eval"]["vs_base"]["n"] == N_HELD
    assert len(res["arms"]["trl"]["attempts"]) == 1
    # a failed evaluation is a failed session, and the other arm still runs
    k, rc, res, calls, _ = run_kernel(
        monkeypatch, tmp_path / "e", fail=("eval_rlsmith",)
    )
    assert rc == 1 and [c[0] for c in calls][-1] == "eval_trl.log"
    assert "missing" in res["arms"]["rlsmith"]["eval"]
    assert res["arms"]["rlsmith"]["inrun_equal"] == {"base": True}
    assert "rlsmith_minus_trl" not in res


def test_the_session_stops_at_a_failed_install_or_base_evaluation(
    monkeypatch, tmp_path
):
    k, rc, res, calls, timers = run_kernel(monkeypatch, tmp_path, fail=("install",))
    assert rc == 1 and res is None and [c[0] for c in calls] == ["install.log"]
    rec = json.loads((tmp_path / "out" / "install.result.json").read_text())
    assert rec["parts"]["install"]["rc"] == 1 and rec["arms"] == {}
    assert timers[0].cancelled == 1
    k, rc, res, calls, _ = run_kernel(monkeypatch, tmp_path / "b", fail=("eval_base",))
    assert rc == 1 and res is None
    assert [c[0] for c in calls] == ["install.log", "eval_base.log"]
    rec = json.loads((tmp_path / "b" / "out" / "eval_base.result.json").read_text())
    assert "missing" in rec["base"]


def test_an_in_run_evaluation_that_differs_from_the_shared_one_is_recorded(
    monkeypatch, tmp_path
):
    k, rc, res, _, _ = run_kernel(monkeypatch, tmp_path, inrun_differs=True)
    assert rc == 0
    assert res["arms"]["rlsmith"]["inrun_equal"] == {"base": True, "tuned": False}


def test_in_run_equality_needs_the_same_items_not_only_the_same_marks(tmp_path):
    k = _script()
    keys, solved = ["a", "b", "c"], [1, 0, 1]
    shared = {
        "base": {"keys_sha": k.keys_sha(keys), "solved": "101"},
        "tuned": {"keys_sha": k.keys_sha(keys), "solved": "101"},
        "gone": {"missing": "x"},
    }
    rows = [
        {"name": "base", "keys": keys, "solved": solved},
        {"name": "tuned", "keys": ["a", "b", "d"], "solved": solved},  # other items
        {"name": "gone", "keys": keys, "solved": solved},
        {"name": "other", "keys": keys, "solved": solved},
    ]
    (tmp_path / "evals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert k.inrun_equal(str(tmp_path), shared) == {"base": True, "tuned": False}
    # the order of the items is part of it
    rows[0]["keys"] = ["b", "a", "c"]
    (tmp_path / "evals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert k.inrun_equal(str(tmp_path), shared) == {"base": False, "tuned": False}


# -- the record's pieces ---------------------------------------------------------


def test_eval_record_is_compact_and_names_the_items(tmp_path):
    k = _script()
    f = tmp_path / "e.json"
    rec = eval_json("trl", [1, 0, 1, 1])
    rec["vs_base"] = {"diff": 0.25}
    f.write_text(json.dumps(rec))
    got = k.eval_record(str(f))
    assert got == {
        "summary": rec["summary"],
        "model": "m",
        "solved_count": 3,
        "solved": "1011",
        "keys_sha": k.keys_sha(["k0", "k1", "k2", "k3"]),
        "vs_base": {"diff": 0.25},
    }
    assert k.keys_sha(["k0", "k1"]) != k.keys_sha(["k1", "k0"])  # order counts
    assert k.keys_sha(["ab", "c"]) != k.keys_sha(["a", "bc"])
    assert "missing" in k.eval_record(str(tmp_path / "absent.json"))


def test_trl_record_takes_each_steps_slowest_rollout(tmp_path):
    k = _script()
    steps = [{"step": i, "step_s": 30.0, "rollout_s": 10.0} for i in range(3)]
    (tmp_path / "steps.jsonl").write_text("".join(json.dumps(s) + "\n" for s in steps))
    r0 = [{"step": i, "rollout_s": 10.0, "max_allocated_gb": 5.0 + i,
           "max_reserved_gb": 6.0, "device": 0} for i in range(3)]  # fmt: skip
    r1 = [{"step": i, "rollout_s": [12.0, 9.0][i], "max_allocated_gb": 9.0 - i,
           "max_reserved_gb": 9.5, "device": 1} for i in range(2)]  # fmt: skip
    (tmp_path / "rank0.jsonl").write_text("".join(json.dumps(s) + "\n" for s in r0))
    (tmp_path / "rank1.jsonl").write_text("".join(json.dumps(s) + "\n" for s in r1))
    got = k.trl_record(str(tmp_path))["steps"]
    assert got["n"] == 3 and got["rollout_s"] == [12.0, 10.0, 10.0]
    assert got["rollout_s_rank0"] == [10.0, 10.0, 10.0]
    assert got["mem_gb"] == {
        "0": {"device": 0, "max_allocated_gb": 7.0, "max_reserved_gb": 6.0},
        "1": {"device": 1, "max_allocated_gb": 9.0, "max_reserved_gb": 9.5},
    }
    assert got["reward_mean"] == [None] * 3  # absent, not a crash
    # a CPU run records no memory
    (tmp_path / "cpu").mkdir()
    (tmp_path / "cpu" / "rank0.jsonl").write_text('{"step": 0, "rollout_s": 1.0}\n')
    empty = k.trl_record(str(tmp_path / "cpu"))
    assert empty["steps"]["n"] == 0 and empty["steps"]["rollout_s"] == []
    assert "missing" in empty["summary"]
    assert k.trl_record(str(tmp_path / "nothing"))["steps"]["mem_gb"] is None


def test_log_tail_flags_an_out_of_memory_log(tmp_path):
    k = _script()
    f = tmp_path / "x.log"
    f.write_text("a" * 1000 + "\ntorch.OutOfMemoryError: CUDA out of memory. Tried")
    got = k.log_tail(str(f))
    assert got["oom"] is True and len(got["tail"]) == 600
    assert got["tail"].endswith("Tried")
    f.write_text("RuntimeError: CUDA Out Of Memory\n")
    assert k.log_tail(str(f))["oom"] is True
    f.write_text("Traceback\nValueError: x\n")
    assert k.log_tail(str(f)) == {"oom": False, "tail": "Traceback\nValueError: x\n"}
    assert k.log_tail(str(tmp_path / "absent")) == {"oom": False, "tail": ""}


def test_the_gpu_peak_is_the_most_each_card_held_since_the_last_reset(monkeypatch):
    k = _script()
    reads = iter(["100\n200", "300\n150", "", "50\n60", "x y", "10\n20\n30"])
    monkeypatch.setattr(k, "out", lambda cmd, timeout=120: next(reads))
    g = k.GpuPeak()
    g.sample()
    g.sample()
    g.sample()  # nvidia-smi gave nothing: the peak stands
    assert g.peak == [300, 200]
    assert g.reset() == [300, 200]  # 50, 60 are under the peak
    assert g.peak == []
    assert g.reset() == []  # unreadable output is no reading
    assert g.reset() == [10, 20, 30]


def test_the_bundle_leaves_the_models_out(monkeypatch, tmp_path):
    k = _script()
    out = tmp_path / "out"
    (out / "run_trl" / "model").mkdir(parents=True)
    (out / "run_trl" / "model" / "model.safetensors").write_bytes(b"x")
    (out / "run_trl" / "steps.jsonl").write_text("{}\n")
    monkeypatch.setattr(k, "OUT", str(out))
    monkeypatch.setattr(k, "BUNDLE", str(tmp_path / "b.tar.gz"))
    k.emit("part", {"a": 1})
    with tarfile.open(tmp_path / "b.tar.gz") as t:
        names = set(t.getnames())
    assert {"out/run_trl/steps.jsonl", "out/part.result.json"} <= names
    assert not any(n.endswith("model.safetensors") for n in names)
    assert not (tmp_path / "b.tar.gz.tmp").exists()


def test_a_long_record_is_printed_in_numbered_pieces(monkeypatch, tmp_path, capsys):
    k = _script()
    monkeypatch.setattr(k, "OUT", str(tmp_path))
    monkeypatch.setattr(k, "BUNDLE", str(tmp_path / "b.tar.gz"))
    k.emit("small", {"a": 1})
    assert '===RESULT small===\n{"a":1}\n===END===' in capsys.readouterr().out
    obj = {"x": "y" * 2000}
    k.emit("big", obj)
    text = capsys.readouterr().out
    pieces = [b.split("\n", 1)[1] for b in text.split("===RESULT ")[1:]]
    assert text.count("===RESULT big ") == 3 and "big 3/3===" in text
    joined = "".join(p.removesuffix("\n===END===\n") for p in pieces)
    assert json.loads(joined) == obj
    assert json.loads((tmp_path / "big.result.json").read_text()) == obj


# -- preparing the kernel directory -------------------------------------------------


def test_fill_sets_each_placeholder_once():
    k = _script()
    src = (ROOT / "scripts" / "kaggle_h2h.py").read_text()
    text = k.fill(src, PIN, "scored", 2)
    assert f'os.environ.get("RLSMITH_SHA", "{PIN}")' in text
    assert 'os.environ.get("RLSMITH_MODE", "scored")' in text
    assert 'os.environ.get("RLSMITH_SEED", "2")' in text
    for mark in k.PLACEHOLDERS:
        assert f', "{mark}")' not in text
    assert k.PLACEHOLDERS == ("__SHA__", "__MODE__", "__SEED__")
    # nothing else changed
    assert len(text) - len(src) == (40 - 7) + (6 - 8) + (1 - 8)
    with pytest.raises(SystemExit, match="__SHA__"):
        k.fill(text, PIN, "scored", 2)  # already filled
    twice = src + '\nX = os.environ.get("Y", "__MODE__")\n'
    with pytest.raises(SystemExit, match="__MODE__"):
        k.fill(twice, PIN, "scored", 2)


def test_the_filled_script_runs_the_mode_and_seed_it_was_prepared_for(tmp_path):
    k = _script()
    src = (ROOT / "scripts" / "kaggle_h2h.py").read_text()
    f = tmp_path / "kernel.py"
    f.write_text(k.fill(src, PIN, "scored", 1))
    m = load_module("filled", f)
    assert (m.SHA, m.MODE, m.SEED) == (PIN, "scored", "1")
    assert m.seed_of(m.SEED) == 1 and m.ORDER[1] == ("trl", "rlsmith")


def test_one_kernel_per_seed_so_two_sessions_can_run_at_once():
    k = _script()
    slugs = [k.slug_of("scored", s) for s in (0, 1, 2)]
    assert slugs == ["rlsmith-h2h-seed0", "rlsmith-h2h-seed1", "rlsmith-h2h-seed2"]
    assert k.slug_of("rehearsal", 0) == "rlsmith-h2h-rehearsal"
    meta = k.metadata("rlsmith-h2h-seed1")
    assert meta["id"] == "saviturswarup1/rlsmith-h2h-seed1"
    assert meta["code_file"] == "rlsmith-h2h-seed1.py"
    assert meta["enable_gpu"] and meta["enable_internet"] and meta["is_private"]
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    # the same metadata the json kernel's prepare script writes
    sh = (ROOT / "scripts" / "kaggle_prepare.sh").read_text()
    for key, value in meta.items():
        if key in ("id", "title", "code_file"):
            continue
        assert f'"{key}": {json.dumps(value)}' in sh, key


def test_prepare_refuses_what_it_cannot_pin(capsys, tmp_path):
    k = _script()
    assert k.prepare([]) == 2
    assert k.prepare(["later", PIN]) == 2
    assert k.prepare(["scored", PIN, "3"]) == 2
    capsys.readouterr()
    for seed in ("0", "1", "2"):
        assert k.prepare(["rehearsal", PIN, seed]) == 2
        assert (
            capsys.readouterr().out.strip()
            == "the rehearsal runs seed 3, none of the scored seeds"
        )
    assert k.prepare(["scored", "abc123", "0"]) == 2
    assert "full 40-character SHA" in capsys.readouterr().out
    assert k.prepare(["scored", PIN, "0", str(tmp_path / "k")]) == 2
    assert "unknown commit" in capsys.readouterr().out
    assert not (tmp_path / "k").exists()


def git(repo: Path, *a: str) -> str:
    r = subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *a],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def test_prepare_writes_the_kernel_for_a_pushed_commit_only(capsys, tmp_path):
    k = _script()
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    git(repo, "init", "-q")
    (repo / "README").write_text("x")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "without the script")
    bare = git(repo, "rev-parse", "HEAD")
    src = (ROOT / "scripts" / "kaggle_h2h.py").read_text()
    (repo / "scripts" / "kaggle_h2h.py").write_text(src)
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "the script")
    head = git(repo, "rev-parse", "HEAD")
    d = tmp_path / "k"
    assert k.prepare(["scored", head, "2", str(d)], top=repo) == 2
    assert f"{head} is not pushed" in capsys.readouterr().out and not d.exists()
    git(repo, "update-ref", "refs/remotes/origin/claude/x", head)  # "pushed"
    assert k.prepare(["scored", bare, "2", str(d)], top=repo) == 2
    assert "has no scripts/kaggle_h2h.py" in capsys.readouterr().out
    assert k.prepare(["scored", head, "2", str(d)], top=repo) == 0
    text = (d / "rlsmith-h2h-seed2.py").read_text()
    assert text == k.fill(src, head, "scored", 2)
    assert f'"RLSMITH_SHA", "{head}")' in text and '"RLSMITH_SEED", "2")' in text
    meta = json.loads((d / "kernel-metadata.json").read_text())
    assert meta == k.metadata("rlsmith-h2h-seed2")
    said = capsys.readouterr().out
    assert f"kaggle kernels push -p {d}" in said and "after the ledger row" in said
    # the rehearsal: seed 3 (the default), its own kernel
    r = tmp_path / "r"
    assert k.prepare(["rehearsal", head, "3", str(r)], top=repo) == 0
    filled = load_module("rehearsal_kernel", r / "rlsmith-h2h-rehearsal.py")
    assert (filled.SHA, filled.MODE, filled.SEED) == (head, "rehearsal", "3")


# -- the plan doc states the kernel's own settings -------------------------------

DOC = ROOT / "docs" / "trl_h2h_rehearsal_t4.md"


def flat(text: str) -> str:
    return " ".join(text.split())


def hours_up(seconds: float, digits: int = 2) -> str:
    """Seconds as hours, rounded up (a cost)."""
    import math

    scale = 10**digits
    return f"{math.ceil(seconds / 3600 * scale - 1e-9) / scale:.{digits}f}"


def test_the_doc_states_the_rehearsals_parts_and_caps():
    k = _script()
    doc = flat(DOC.read_text())
    cfg = k.SETTINGS["rehearsal"]
    caps = cfg["caps"]
    for part, key in (
        ("install", "install"),
        ("eval_base", "eval_base"),
        ("train_rlsmith", "train"),
        ("eval_rlsmith", "eval"),
        ("train_trl", "train"),
        ("eval_trl", "eval"),
    ):
        row = next(
            x for x in DOC.read_text().splitlines() if x.startswith(f"| `{part}`")
        )
        assert row.rstrip(" |").endswith(f"| {caps[key]} s"), part
    assert f"`pip install trl=={k.TRL_VERSION}`" in doc
    assert f"`trl=={k.TRL_VERSION}` (the latest on PyPI on 2026-12-30)" in doc
    assert (
        f"--minutes {cfg['minutes']} --seed {k.REHEARSAL_SEED} --eval-limit {cfg['eval_limit']}"
        in doc
    )
    assert f"{k.trl_budget_s(cfg)} s of training steps" in doc
    assert f"each attempt has the {caps['train']} s cap" in doc
    worst = cfg["session_s"] + k.HARD_STOP_S
    assert f"stops itself at {cfg['session_s']:,} s" in doc
    assert (
        f"kills it {k.HARD_STOP_S} s later: {worst:,} s, 0.5 GPU hours at most" in doc
    )
    assert worst / 3600 == 0.5
    at_caps = caps["install"] + caps["eval_base"] + 2 * caps["train"] + 2 * caps["eval"]
    assert f"The parts at their caps add up to {at_caps:,} s" in doc
    # the expected times add up as the doc says, hours rounded up
    expected = [240, 50, 270, 25, 310, 25]
    assert (
        "install 240 s, `eval_base` 50 s, `train_rlsmith` 270 s, `eval_rlsmith` 25 s, "
        f"`train_trl` 310 s, `eval_trl` 25 s: {sum(expected)} s, "
        f"{hours_up(sum(expected))} GPU hours."
    ) in doc
    assert f"adds an estimated 120 s: {hours_up(sum(expected) + 120)} GPU hours" in doc
    assert sum(expected) + 120 < cfg["session_s"]
    assert all(
        e < c
        for e, c in zip(
            expected,
            [caps["install"], caps["eval_base"], caps["train"], caps["eval"]] * 2,
            strict=False,
        )
    )
    # the launch and the configurations, in the order they are tried
    assert (
        "`python -m torch.distributed.run --local_addr 127.0.0.1 --nproc_per_node 2`"
        in doc
    )
    rows = [x for x in DOC.read_text().splitlines() if x.lstrip().startswith("| `")]
    table = [x for x in rows if any(f"`{n}`" in x for n in k.TRL_CONFIGS)]
    assert [x.split("`")[1] for x in table] == list(cfg["trl_configs"])
    for line, name in zip(table, cfg["trl_configs"], strict=True):
        c = k.TRL_CONFIGS[name]
        cells = [x.strip() for x in line.strip().strip("|").split("|")]
        assert cells[1].startswith(str(c["procs"])), name
        assert cells[2].startswith(str(c["per_device"])), name
        accum = arm.grad_accum(32, 8, c["procs"], c["per_device"])
        assert cells[3].startswith(str(accum)), name
    assert "until then `scored` names `ddp2-b8`" in doc
    assert k.SETTINGS["scored"]["trl_configs"] == ("ddp2-b8",)


def test_the_doc_states_the_scored_sessions_caps_and_order():
    k = _script()
    doc = flat(DOC.read_text())
    cfg = k.SETTINGS["scored"]
    caps = cfg["caps"]
    assert (
        f"Caps: install {caps['install']} s, the base evaluation {caps['eval_base']} s, "
        f"each training {caps['train']:,} s, each evaluation {caps['eval']} s."
    ) in doc
    worst = cfg["session_s"] + k.HARD_STOP_S
    assert (
        f"900 + 600 + 2 x 3,000 + 2 x 600 = {cfg['session_s']:,} s, and the timer "
        f"kills it at {worst:,} s: {hours_up(worst)} GPU hours a seed at most, "
        f"{hours_up(3 * worst, 1)} for the three."
    ) in doc
    assert (hours_up(worst), hours_up(3 * worst, 1)) == ("2.44", "7.3")
    assert f"`--minutes {cfg['minutes']}`, all 1,319 GSM8K test problems" in doc
    assert f"TRL's arm: {k.trl_budget_s(cfg):,} s of training steps." in doc
    expected = {"install": 240, "base": 140, "rl": 2530, "trl": 2470, "eval": 120}
    total = sum(expected.values()) + expected["eval"]  # two evaluations
    assert (
        "install 240 s, the base evaluation 140 s, `train_rlsmith` 2,530 s, "
        f"`train_trl` 2,470 s, each evaluation 120 s: {total:,} s, "
        f"{hours_up(total)} GPU hours; {hours_up(3 * total, 1)} for the three."
    ) in doc
    assert total < cfg["session_s"]
    order = " ".join(
        f"seed {s} {' then '.join('TRL' if a == 'trl' else a for a in k.ORDER[s])}"
        for s in (0, 1, 2)
    )
    assert order.replace(" seed", ", seed") + "." in doc
    # the model the doc names is the example's own
    from rlsmith.templates import math as template

    assert (
        f"`{template.task.model}`" in doc and template.task.model == "Qwen/Qwen2.5-0.5B"
    )
    assert template.task.max_tokens == 512 and "512 tokens" in doc
    # and it promises no prediction
    assert "It makes no prediction" in doc and "no prediction is frozen" in doc
    # the scored sessions' prediction is its own doc, which the kernel names
    assert "docs/trl_h2h_t4.md has the prediction" in flat(k.__doc__)
