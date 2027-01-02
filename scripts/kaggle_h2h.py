"""Kaggle GPU kernel (two T4s, internet on): rlsmith against Hugging Face
TRL's GRPO on one example, in one session (SPEC.md M4 and M5;
docs/trl_h2h_rehearsal_t4.md).

One script, two modes (MODE below, set when the kernel is prepared):

    rehearsal   UNSCORED. Both arms on REHEARSAL_SEED (3, none of the scored
                sessions' seeds) with a short training budget,
                scored on the first `eval_limit` held-out items. It runs every
                code path the scored mode runs, and it finds out how TRL
                runs on this box: it tries TRL_CONFIGS in order and stops at
                the first that trains and saves.
    scored      one seed per session: one rlsmith arm and one TRL arm on
                that seed, in ORDER[seed], the full training budget, every
                held-out item. docs/trl_h2h_t4.md has the prediction.

Parts, each under its own cap (the session stops itself at session_s, and a
timer kills it 60 s later):

    install        a fresh venv; `pip install git+<repo>@SHA` (the user's
                   path); `pip install trl==TRL_VERSION`; the repo at SHA
                   for bench/trl_arm.py and bench/h2h_eval.py
    eval_base      rlsmith init; the base model on the held-out items, once
    train_rlsmith  rlsmith train --minutes N (its own base and tuned
                   evaluations, the verdict, the saved model)
    train_trl      bench/trl_arm.py: TRL's GRPOTrainer on the same task for
                   N minutes of training steps, the saved model
    eval_<arm>     each saved model on the same held-out items, by the same
                   evaluator as the base model (bench/h2h_eval.py); the
                   second one also writes rlsmith minus TRL, paired

Every part's output is written under OUT as it finishes and bundled into a
tar.gz rewritten after each part; each part prints a compact JSON between
===RESULT <name>=== and ===END===.

    python scripts/kaggle_h2h.py prepare <rehearsal|scored> <full-sha> [seed]

writes the kernel directory for a pushed commit and prints the push
command. It does not push: the ledger row comes first.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

SHA = os.environ.get("RLSMITH_SHA", "__SHA__")
MODE = os.environ.get("RLSMITH_MODE", "__MODE__")
SEED = os.environ.get("RLSMITH_SEED", "__SEED__")
EXAMPLE = os.environ.get("RLSMITH_EXAMPLE", "math")
TRL_VERSION = "1.21.0"
REPO_URL = "https://github.com/Savi-Swar/rlsmith"
OUT = "/kaggle/working/out"
BUNDLE = "/kaggle/working/rlsmith_h2h.tar.gz"
VENV = "/tmp/rlsmith-venv"
WORK = "/tmp/rlsmith-work"
SRC = "/tmp/rlsmith-src"
T0 = time.time()
HARD_STOP_S = 60

# How TRL is launched. `trl grpo` starts one process per visible GPU under
# torchrun, and GRPOTrainer refuses two GPUs in one process (trl 1.21.0), so
# two processes is TRL's own default on this box; 8 completions per device is
# its default micro-batch. The rest are what is left if that does not fit a
# 15 GB T4.
TRL_CONFIGS = {
    "ddp2-b8": {"procs": 2, "per_device": 8},
    "ddp2-b4": {"procs": 2, "per_device": 4},
    "gpu1-b8": {"procs": 1, "per_device": 8},
    "gpu1-b4": {"procs": 1, "per_device": 4},
}

SETTINGS = {
    # minutes of rlsmith's --minutes, which is also TRL's budget for its
    # training steps; held-out items (0 = all); caps per part (s)
    "rehearsal": {
        "gpus": 2,
        "minutes": 4,
        "eval_limit": 100,
        "trl_configs": ("ddp2-b8", "ddp2-b4", "gpu1-b8", "gpu1-b4"),
        "caps": {"install": 600, "eval_base": 180, "train": 480, "eval": 180},
        "session_s": 1740,  # 29 min; with the 60 s hard stop, 0.5 h at most
    },
    "scored": {
        "gpus": 2,
        "minutes": 40,  # scripts/kaggle_json.py, mode "math"
        "eval_limit": 0,
        # the configuration that ran in the rehearsal
        # (results/trl_h2h_rehearsal.json)
        "trl_configs": ("ddp2-b8",),
        "caps": {"install": 900, "eval_base": 600, "train": 3000, "eval": 600},
        # install + the base evaluation + two trainings + two evaluations
        "session_s": 900 + 600 + 2 * 3000 + 2 * 600,
    },
}
# the arm order alternates across the three seeds' sessions
ORDER = {0: ("rlsmith", "trl"), 1: ("trl", "rlsmith"), 2: ("rlsmith", "trl")}
# the rehearsal shares no seed with the scored sessions, so a prediction
# whose bands it sets has not seen any scored seed's run
REHEARSAL_SEED = 3
ARMS = ("rlsmith", "trl")


def minutes(since: float = T0) -> float:
    return round((time.time() - since) / 60, 2)


def order_of(mode: str, seed: int | None) -> tuple[str, str] | None:
    """The arm order of a session, or None for a seed the mode does not run."""
    if mode == "rehearsal":
        return ("rlsmith", "trl") if seed == REHEARSAL_SEED else None
    return ORDER.get(seed) if mode == "scored" else None


def cap(name: str, cfg: dict) -> float:
    return max(1.0, min(cfg["caps"][name], cfg["session_s"] - (time.time() - T0)))


def trl_budget_s(cfg: dict) -> int:
    """TRL's budget covers its training steps only, and is the whole of
    rlsmith's --minutes, which also has to cover rlsmith's final evaluation:
    TRL never gets less training time than rlsmith."""
    return int(cfg["minutes"] * 60)


def descendants(pid: int) -> list[int]:
    """Every process below pid, in whatever session. torchrun starts each of
    its workers in a session of its own, so killing the command's process
    group would leave them training on the GPUs."""
    table = subprocess.run(
        ["ps", "-eo", "pid=,ppid="], capture_output=True, text=True
    ).stdout
    kids: dict[int, list[int]] = {}
    for line in table.splitlines():
        a = line.split()
        if len(a) == 2 and a[0].isdigit() and a[1].isdigit():
            kids.setdefault(int(a[1]), []).append(int(a[0]))
    found, todo = [], [pid]
    while todo:
        for child in kids.get(todo.pop(), []):
            found.append(child)
            todo.append(child)
    return found


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def kill_tree(pid: int, grace_s: float = 10.0) -> list[int]:
    """TERM, then KILL after grace_s, to pid and everything below it. The
    list is taken first: once a parent dies its children belong to init."""
    pids = [pid, *descendants(pid)]
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for x in pids:
            try:
                os.kill(x, sig)
            except (ProcessLookupError, PermissionError):
                pass
        end = time.time() + (grace_s if sig == signal.SIGTERM else 0)
        while time.time() < end and any(alive(x) for x in pids[1:]):
            time.sleep(0.2)
    return pids


def sh(cmd: str, cap_s: float, log: str, cwd: str | None = None) -> tuple[int, float]:
    """Run cmd under bash in its own session, output tee'd to OUT/<log>;
    (exit code, seconds). 124 on timeout, after killing everything it
    started."""
    print(f"\n$ {cmd}  [{minutes()} min, cap {cap_s:.0f} s]", flush=True)
    full = f"set -o pipefail; ( {cmd} ) 2>&1 | tee {OUT}/{log}"
    t = time.time()
    p = subprocess.Popen(
        full,
        shell=True,
        cwd=cwd or WORK,
        executable="/bin/bash",
        start_new_session=True,
    )
    try:
        rc = p.wait(timeout=cap_s)
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT after {cap_s:.0f} s: {cmd}", flush=True)
        kill_tree(p.pid)
        p.wait()
        rc = 124
    return rc, time.time() - t


def out(cmd: str, timeout: float = 120) -> str:
    try:
        r = subprocess.run(
            cmd, shell=True, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        return ""
    return r.stdout.strip()


def load(path: str):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as ex:  # noqa: BLE001
        return {"missing": path, "error": repr(ex)}


def jsonl(path: str) -> list[dict]:
    try:
        with open(path) as f:
            return [json.loads(x) for x in f if x.strip()]
    except OSError:
        return []


def bundle(tmp: str = ".tmp") -> None:
    with tarfile.open(BUNDLE + tmp, "w:gz") as t:
        # results and logs, not the models
        t.add(
            OUT, arcname="out", filter=lambda ti: None if "/model/" in ti.name else ti
        )
    os.replace(BUNDLE + tmp, BUNDLE)


def emit(name: str, obj: dict) -> None:
    with open(f"{OUT}/{name}.result.json", "w") as f:
        json.dump(obj, f)
    text = json.dumps(obj, separators=(",", ":"))
    parts = [text[i : i + 900] for i in range(0, len(text), 900)] or [""]
    for i, part in enumerate(parts, 1):
        tag = name if len(parts) == 1 else f"{name} {i}/{len(parts)}"
        print(f"===RESULT {tag}===\n{part}\n===END===", flush=True)
    bundle()


# --- the commands -----------------------------------------------------------


def install_cmd(sha: str) -> str:
    """rlsmith as scripts/kaggle_json.py installs it (plain pip into a fresh
    venv: uv would apply this repo's CPU-only torch source), then TRL at its
    pinned version into the same venv, then the repo at the same commit for
    the two bench scripts, which are not in the package."""
    return (
        f"python3 -m pip install -q uv && uv venv -q --seed {VENV} && "
        f"{VENV}/bin/python -m pip install -q 'git+{REPO_URL}@{sha}' && "
        f"{VENV}/bin/python -m pip install -q 'trl=={TRL_VERSION}' && "
        f"rm -rf {SRC} && git clone -q {REPO_URL} {SRC} && "
        f"git -C {SRC} checkout -q {sha} && "
        f'test "$(git -C {SRC} rev-parse HEAD)" = {sha}'
    )


def gpu_check(need: int) -> str:
    """Python source that prints the installed torch and exits 1 unless it
    sees at least `need` GPUs (scripts/kaggle_json.py's check)."""
    return (
        "import sys, torch; n = torch.cuda.device_count(); "
        "print('TORCH', torch.__version__, 'cuda', torch.version.cuda, 'devices', n); "
        f"sys.exit(0 if n >= {int(need)} else "
        f"'this session needs {int(need)} GPUs and torch sees ' + str(n))"
    )


def versions_check(trl_version: str) -> str:
    """Python source that prints `VERSIONS <json>` for the venv and exits 1
    unless TRL is the pinned version and TRL's install left transformers
    inside rlsmith's own pin (below 5.40)."""
    return (
        "import json, sys; from importlib import metadata as m; "
        "v = {n: m.version(n) for n in "
        "('rlsmith', 'trl', 'torch', 'transformers', 'accelerate', 'datasets')}; "
        "print('VERSIONS ' + json.dumps(v)); "
        "t = tuple(int(x) for x in v['transformers'].split('.')[:2]); "
        f"sys.exit(0 if v['trl'] == {trl_version!r} and (5, 0) <= t < (5, 40) "
        "else 'trl or transformers is not the version this session pins')"
    )


def read_versions(log: str) -> dict | None:
    """The VERSIONS line the install part printed."""
    try:
        lines = Path(log).read_text().splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        if line.startswith("VERSIONS "):
            return json.loads(line[len("VERSIONS ") :])
    return None


def train_args(cfg: dict, seed: int, run: str, task: str) -> list[str]:
    """rlsmith's command line: scripts/kaggle_json.py's for its math mode
    (tests/test_kaggle_h2h.py compares them). Everything it leaves out is
    rlsmith's default, and bench/trl_arm.py's defaults are the same."""
    a = ["train", f"{task}/task.py", "--minutes", str(cfg["minutes"])]
    a += ["--seed", str(seed), "--out", run]
    if cfg["eval_limit"]:
        a += ["--eval-limit", str(cfg["eval_limit"])]
    return a


def trl_cmd(cfg: dict, name: str, seed: int, run: str, task: str) -> str:
    """TRL's command line under configuration `name`: torchrun with one
    process per GPU, as `trl grpo` launches (bench/trl_arm.py's `launcher`:
    the loopback address is for the two processes' meeting point), or one
    process on one GPU."""
    c = TRL_CONFIGS[name]
    arm = (
        f"{SRC}/bench/trl_arm.py {task}/task.py --out {run} "
        f"--budget-s {trl_budget_s(cfg)} --seed {seed} "
        f"--per-device-batch {c['per_device']}"
    )
    if c["procs"] == 1:
        return f"CUDA_VISIBLE_DEVICES=0 {VENV}/bin/python {arm}"
    return (
        f"{VENV}/bin/python -m torch.distributed.run --local_addr 127.0.0.1 "
        f"--nproc_per_node {c['procs']} {arm}"
    )


def eval_cmd(
    cfg: dict, task: str, name: str, model: str = "", against: str = ""
) -> str:
    """The shared evaluation of one model. No --model: the task's own base
    model."""
    c = (
        f"{VENV}/bin/python {SRC}/bench/h2h_eval.py score {task}/task.py "
        f"--name {name} --out {OUT}/{name}.eval.json"
    )
    if model:
        c += f" --model {model}"
    if against:
        c += f" --against {against}"
    if cfg["eval_limit"]:
        c += f" --limit {cfg['eval_limit']}"
    return c


def pair_cmd() -> str:
    """rlsmith minus TRL on the same held-out items, paired."""
    return (
        f"{VENV}/bin/python {SRC}/bench/h2h_eval.py compare "
        f"{OUT}/trl.eval.json {OUT}/rlsmith.eval.json --out {OUT}/pair.json"
    )


# --- the record -------------------------------------------------------------


def keys_sha(keys: list) -> str:
    return hashlib.sha256("\n".join(keys).encode()).hexdigest()


def eval_record(path: str) -> dict:
    """What the shared evaluation left for one model, compactly: the summary,
    the count solved, every item's 0/1 as one string, and a hash of the item
    keys (equal hashes: the same items in the same order)."""
    e = load(path)
    if "missing" in e:
        return e
    return {
        "summary": e.get("summary"),
        "model": e.get("model"),
        "solved_count": e.get("solved_count"),
        "solved": "".join(str(int(x)) for x in e.get("solved") or []),
        "keys_sha": keys_sha(e.get("keys") or []),
        "vs_base": e.get("vs_base"),
    }


def rlsmith_record(run: str) -> dict:
    """What `rlsmith train` left: scripts/kaggle_json.py's train_record, key
    for key, plus the per-step series the head-to-head reads (wall time, the
    rollout's seconds and tokens)."""
    steps = jsonl(f"{run}/steps.jsonl")
    return {
        "summary": load(f"{run}/summary.json"),
        "config": load(f"{run}/config.json"),
        "evals": [e.get("summary") for e in jsonl(f"{run}/evals.jsonl")],
        "steps": {
            "n": len(steps),
            "step_s": [round(s["step_s"], 2) for s in steps],
            "reward_mean": [round(s["reward_mean"], 4) for s in steps],
            "accuracy": [round(s["accuracy"], 4) for s in steps],
            "len": [round(s["completion_len_mean"], 1) for s in steps],
            "groups_learning": [s["groups_learning"] for s in steps],
            "mem_gb": steps[-1].get("mem_gb") if steps else None,
            "wall_s": [round(s["wall_s"], 2) for s in steps],
            "rollout_s": [round(s["rollout_s"], 3) for s in steps],
            "train_s": [round(s["train_s"], 3) for s in steps],
            "rollout_tokens": [s["rollout_tokens"] for s in steps],
            "generated_tokens": [s["generated_tokens"] for s in steps],
            "rows_trained": [s["rows_trained"] for s in steps],
        },
    }


def trl_record(run: str) -> dict:
    """What bench/trl_arm.py left: its config and summary, the per-step
    series, and what each process recorded for itself (its rollout seconds
    and its peak GPU memory). `rollout_s` is the slowest process's rollout
    of each step: the processes generate at the same time, so that is how
    long the box spent on the step's rollout."""
    steps = jsonl(f"{run}/steps.jsonl")
    ranks = {}
    for f in sorted(Path(run).glob("rank*.jsonl")):
        rows = jsonl(str(f))
        if rows:
            ranks[f.name[len("rank") : -len(".jsonl")]] = rows
    mem = {
        r: {
            "device": rows[-1].get("device"),
            "max_allocated_gb": max(x.get("max_allocated_gb", 0.0) for x in rows),
            "max_reserved_gb": max(x.get("max_reserved_gb", 0.0) for x in rows),
        }
        for r, rows in ranks.items()
    }
    slowest = [
        round(max(rows[i]["rollout_s"] for rows in ranks.values() if i < len(rows)), 3)
        for i in range(len(steps))
        if any(i < len(rows) for rows in ranks.values())
    ]

    def series(key: str, digits: int) -> list:
        return [None if s.get(key) is None else round(s[key], digits) for s in steps]

    return {
        "summary": load(f"{run}/summary.json"),
        "config": load(f"{run}/config.json"),
        "steps": {
            "n": len(steps),
            "step_s": series("step_s", 2),
            "reward_mean": series("reward_mean", 4),
            "len": series("completion_len_mean", 1),
            "wall_s": series("wall_s", 2),
            "rollout_s": slowest,
            "rollout_s_rank0": series("rollout_s", 3),
            "completion_tokens": [s.get("completion_tokens") for s in steps],
            "clipped_ratio": series("clipped_ratio", 4),
            "rank0_completions": [s.get("rank0_completions") for s in steps],
            "rank0_tokens": [s.get("rank0_tokens") for s in steps],
            "rank0_kept_tokens": [s.get("rank0_kept_tokens") for s in steps],
            "rank0_stop_cut_frac": series("rank0_stop_cut_frac", 4),
            "frac_reward_zero_std": series("frac_reward_zero_std", 4),
            "mem_gb": mem or None,
        },
    }


def inrun_equal(run: str, shared: dict) -> dict:
    """Whether rlsmith's own evaluations inside its run solved exactly the
    items the shared evaluation did, for the base and the tuned model."""
    got = {}
    for e in jsonl(f"{run}/evals.jsonl"):
        want = shared.get(e.get("name"))
        if want is None or "missing" in want:
            continue
        got[e["name"]] = (
            keys_sha(e["keys"]) == want["keys_sha"]
            and "".join(str(int(x)) for x in e["solved"]) == want["solved"]
        )
    return got


def log_tail(path: str, chars: int = 600) -> dict:
    try:
        text = Path(path).read_text(errors="replace")
    except OSError:
        return {"oom": False, "tail": ""}
    return {"oom": "out of memory" in text.lower(), "tail": text[-chars:]}


class GpuPeak:
    """The most memory each GPU held during a part, from nvidia-smi every
    few seconds: both arms measured the same way, CUDA's own overhead
    included."""

    def __init__(self, every_s: float = 5.0):
        self.every_s = every_s
        self.peak: list[int] = []
        self._lock = threading.Lock()
        self._done = threading.Event()

    @staticmethod
    def read() -> list[int]:
        text = out(
            "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits",
            timeout=10,
        )
        try:
            return [int(x) for x in text.split()]
        except ValueError:
            return []

    def sample(self) -> None:
        now = self.read()
        with self._lock:
            old = self.peak + [0] * (len(now) - len(self.peak))
            self.peak = [max(a, b) for a, b in zip(old, now, strict=False)] or old

    def reset(self) -> list[int]:
        """The peak since the last reset."""
        self.sample()
        with self._lock:
            peak, self.peak = self.peak, []
        return peak

    def start(self) -> None:
        def loop():
            while not self._done.wait(self.every_s):
                self.sample()

        threading.Thread(target=loop, daemon=True).start()

    def stop(self) -> None:
        self._done.set()


# --- the session ------------------------------------------------------------


def seed_of(text: str) -> int | None:
    return int(text) if text.isdigit() else None


def main() -> int:
    seed = seed_of(SEED)
    if SHA.startswith("__") or MODE not in SETTINGS or not order_of(MODE, seed):
        print(f"set SHA, MODE and SEED (got {SHA!r}, {MODE!r}, {SEED!r})")
        return 2
    cfg = SETTINGS[MODE]
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(WORK, exist_ok=True)
    stop = threading.Timer(
        cfg["session_s"] + HARD_STOP_S, lambda: (bundle(".hard"), os._exit(3))
    )
    stop.daemon = True
    stop.start()
    gpu = GpuPeak()
    gpu.start()
    try:
        return session(cfg, seed, gpu)
    finally:
        gpu.stop()
        stop.cancel()


def session(cfg: dict, seed: int, gpu: GpuPeak) -> int:
    """The parts, in the seed's order. The record is written after each."""
    rl = f"{VENV}/bin/rlsmith"
    task = f"task_{EXAMPLE}"
    order = order_of(MODE, seed)
    res: dict = {
        "sha": SHA,
        "mode": MODE,
        "seed": seed,
        "example": EXAMPLE,
        "order": list(order),
        "trl_version": TRL_VERSION,
        "settings": {
            "minutes": cfg["minutes"],
            "trl_budget_s": trl_budget_s(cfg),
            "eval_limit": cfg["eval_limit"],
            "trl_configs": list(cfg["trl_configs"]),
            "session_s": cfg["session_s"],
        },
        "parts": {},
        "arms": {},
    }
    res["host"] = {
        "gpus": out(
            "nvidia-smi --query-gpu=name,memory.total,driver_version "
            "--format=csv,noheader"
        ),
        "cpu_count": os.cpu_count(),
        "python": out("python3 --version"),
    }

    def part(name: str, cmd: str, key: str) -> int:
        gpu.reset()
        rc, secs = sh(cmd, cap(key, cfg), f"{name}.log")
        res["parts"][name] = {
            "rc": rc,
            "seconds": round(secs, 1),
            "t_end_min": minutes(),
            "gpu_peak_mib": gpu.reset(),
        }
        return rc

    rc = part(
        "install",
        f"{install_cmd(SHA)} && {rl} --version && "
        f"{VENV}/bin/python -c {shlex.quote(gpu_check(cfg['gpus']))} && "
        f"{VENV}/bin/python -c {shlex.quote(versions_check(TRL_VERSION))}",
        "install",
    )
    res["versions"] = read_versions(f"{OUT}/install.log")
    emit("install", res)
    if rc:
        return 1

    # the base model, once: every arm's gain is against this record
    base_file = f"{OUT}/base.eval.json"
    rc = part(
        "eval_base",
        f"{rl} init {task} --example {EXAMPLE} && {eval_cmd(cfg, task, 'base')}",
        "eval_base",
    )
    res["base"] = eval_record(base_file)
    emit("eval_base", res)
    if rc:
        return 1

    def train_trl() -> tuple[int, str]:
        """TRL under each configuration in turn, until one trains and saves.
        A configuration that failed keeps its directory and its log. One
        that ran out of time ends the search: a smaller batch is no faster."""
        rec = res["arms"]["trl"]
        rec["attempts"] = []
        rc, run = 1, f"{OUT}/run_trl"
        for i, name in enumerate(cfg["trl_configs"]):
            run = f"{OUT}/run_trl" if i == 0 else f"{OUT}/run_trl_{i + 1}"
            pname = "train_trl" if i == 0 else f"train_trl_{i + 1}"
            rc = part(pname, trl_cmd(cfg, name, seed, run, task), "train")
            full = trl_record(run)
            rec["attempts"].append(
                {
                    "config": name,
                    **TRL_CONFIGS[name],
                    "part": pname,
                    "rc": rc,
                    "steps_n": full["steps"]["n"],
                    "mem_gb": full["steps"]["mem_gb"],
                    **log_tail(f"{OUT}/{pname}.log"),
                }
            )
            if rc == 0:
                rec["config_used"] = name
                rec.update(full)
            emit(pname, res)
            if rc in (0, 124):
                break
        return rc, run

    failed = 0
    for arm in order:
        run = f"{OUT}/run_{arm}"
        rec = res["arms"][arm] = {}
        if arm == "rlsmith":
            rc = part(
                "train_rlsmith",
                f"{rl} {' '.join(train_args(cfg, seed, run, task))}",
                "train",
            )
            rec.update(rlsmith_record(run))
            emit("train_rlsmith", res)
        else:
            rc, run = train_trl()
        if rc:
            failed += 1
            continue
        cmd = eval_cmd(cfg, task, arm, f"{run}/model", base_file)
        if all(os.path.exists(f"{OUT}/{a}.eval.json") for a in ARMS if a != arm):
            cmd += f" && {pair_cmd()}"  # the second arm scored: the pair
        rc = part(f"eval_{arm}", cmd, "eval")
        rec["eval"] = eval_record(f"{OUT}/{arm}.eval.json")
        if arm == "rlsmith":
            rec["inrun_equal"] = inrun_equal(
                run, {"base": res["base"], "tuned": rec["eval"]}
            )
        if os.path.exists(f"{OUT}/pair.json"):
            res["rlsmith_minus_trl"] = load(f"{OUT}/pair.json")
        failed += bool(rc)
        # the model has been scored; it isn't bundled or needed again
        shutil.rmtree(f"{run}/model", ignore_errors=True)
        emit(f"eval_{arm}", res)
    res["total_min"] = minutes()
    emit("final", res)
    print(f"\nALL DONE in {minutes()} min", flush=True)
    return 1 if failed else 0


# --- preparing the kernel directory (run on the laptop, not on Kaggle) -------

PLACEHOLDERS = tuple(f"__{n}__" for n in ("SHA", "MODE", "SEED"))


def slug_of(mode: str, seed: int) -> str:
    return "rlsmith-h2h-rehearsal" if mode == "rehearsal" else f"rlsmith-h2h-seed{seed}"


def fill(source: str, sha: str, mode: str, seed: int) -> str:
    """The script with its three placeholders set. Each must occur exactly
    once as a default, so a renamed constant can't leave one unset."""
    for mark, value in zip(PLACEHOLDERS, (sha, mode, str(seed)), strict=True):
        default = f', "{mark}")'
        if source.count(default) != 1:
            raise SystemExit(f"{mark} must be a default exactly once")
        source = source.replace(default, f', "{value}")')
    return source


def metadata(slug: str) -> dict:
    return {
        "id": f"saviturswarup1/{slug}",
        "title": slug,
        "code_file": f"{slug}.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "keywords": ["gpu"],
        "dataset_sources": [],
        "kernel_sources": [],
        "competition_sources": [],
        "model_sources": [],
        "machine_shape": "NvidiaTeslaT4",
    }


def prepare(argv: list[str], top: Path | None = None) -> int:
    """Write the kernel directory for a pushed commit of the repo at `top`
    (this file's own). It does NOT push."""
    import ast

    if len(argv) not in (2, 3, 4):
        print("prepare <rehearsal|scored> <full-sha> [seed] [directory]")
        return 2
    mode, sha = argv[0], argv[1]
    default = REHEARSAL_SEED if mode == "rehearsal" else 0
    seed = seed_of(argv[2]) if len(argv) > 2 else default
    if mode not in SETTINGS:
        print(f"mode: one of {sorted(SETTINGS)}")
        return 2
    if not order_of(mode, seed):
        print(
            f"the rehearsal runs seed {REHEARSAL_SEED}, none of the scored seeds"
            if mode == "rehearsal"
            else f"seed: one of {sorted(ORDER)}"
        )
        return 2
    if len(sha) != 40:
        print("give the full 40-character SHA")
        return 2
    git = ["git", "-C", str(top or Path(__file__).resolve().parents[1])]

    def run(*a: str) -> subprocess.CompletedProcess:
        return subprocess.run([*git, *a], capture_output=True, text=True)

    if run("cat-file", "-e", f"{sha}^{{commit}}").returncode:
        print(f"unknown commit {sha}")
        return 2
    if not run("branch", "-r", "--contains", sha).stdout.strip():
        print(f"{sha} is not pushed")
        return 2
    shown = run("show", f"{sha}:scripts/kaggle_h2h.py")
    if shown.returncode:
        print(f"{sha} has no scripts/kaggle_h2h.py")
        return 2
    text = fill(shown.stdout, sha, mode, seed)
    ast.parse(text)
    slug = slug_of(mode, seed)
    d = (
        Path(argv[3])
        if len(argv) > 3
        else (Path.home() / "Projects" / "notes" / "colab" / f"kaggle-{slug}")
    )
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{slug}.py").write_text(text)
    (d / "kernel-metadata.json").write_text(json.dumps(metadata(slug), indent=2) + "\n")
    digest = hashlib.sha256(text.encode()).hexdigest()[:16]
    print(f"prepared {d} ({digest}...)")
    print(f"after the ledger row is logged: kaggle kernels push -p {d}")
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["prepare"]:
        raise SystemExit(prepare(sys.argv[2:]))
    raise SystemExit(main())
