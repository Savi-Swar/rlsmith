"""Kaggle GPU kernel (two T4s, internet on): the SNIPS slot-filling benchmark
task through the product path. UNSCORED: a rehearsal
(docs/extract_bench_rehearsal_t4.md). Nothing it prints is a result.

One mode, `extract`, in its own file so that scripts/kaggle_json.py and what
its modes generate stay byte for byte as they are. It runs that script's
helpers unchanged (`sh`, `emit`, `bundle`, `install_cmd`, `gpu_check`,
`check_args`, `train_args`, `eval_args`, `train_record`): from the file
beside this one in a checkout, and on Kaggle from the same pinned commit as
the install.

Parts, each under its own cap (the session stops itself at session_s, and a
timer kills it 60 s later):

    install   a fresh venv, `pip install git+<repo>@SHA`, both GPUs visible
    check     fetch bench/tasks/snips_slots.py at SHA; rlsmith check on it
              (64 prompts x 8). The task downloads its pinned dataset here.
    train     rlsmith train --minutes 12 --eval-limit 300: base and tuned on
              the first 300 held-out items, plain and under the schema
    eval      rlsmith eval --constrained --strict: the saved model re-scored
    metrics   python <run>/task.py metrics <run>: the four rows decoded again
              with every completion kept; intent accuracy, slot F1 and frame
              accuracy; fails if an item is solved differently from the run

Every part's output is written under OUT as it finishes and bundled into a
tar.gz rewritten after each part. __SHA__ is replaced at prepare time
(scripts/kaggle_extract_prepare.sh), or taken from the environment.
"""

from __future__ import annotations

import importlib.util
import os
import shlex
import shutil
import threading
import time
import urllib.request
from pathlib import Path

SHA = os.environ.get("RLSMITH_SHA", "__SHA__")
MODE = "extract"
SEED = int(os.environ.get("RLSMITH_SEED", "0"))
RAW_URL = "https://raw.githubusercontent.com/Savi-Swar/rlsmith/{sha}/{path}"
TASK_PATH = "bench/tasks/snips_slots.py"
HELPERS_PATH = "scripts/kaggle_json.py"
TASK_DIR = "task_snips"
BUNDLE = "/kaggle/working/rlsmith_extract.tar.gz"
T0 = time.time()

SETTINGS = {
    "extract": {
        "gpus": 2,
        "minutes": 12,  # the training budget
        "eval_limit": 300,  # the first 300 of the 700 held-out utterances
        "caps": {
            "install": 600,
            "check": 480,
            "train": 1080,
            "eval": 300,
            "metrics": 300,
        },
        # 29 min; with the 60 s hard stop, 0.5 GPU hours at most
        "session_s": 1740,
    },
}
HARD_STOP_S = 60
# what the parts took in the four sessions run so far, at their slowest
# (docs/extract_bench_rehearsal_t4.md derives each): the session must hold
# them with the training budget
EXPECTED_S = {"install": 240, "check": 120, "train": 840, "eval": 90, "metrics": 90}


def worst_case_s(mode: str = MODE) -> int:
    """The most GPU time a session can use: its own stop plus the timer."""
    return SETTINGS[mode]["session_s"] + HARD_STOP_S


def helpers(sha: str = SHA, cache: str = "/tmp/rlsmith-helpers"):
    """scripts/kaggle_json.py as a module: the file beside this one when
    there is one (a checkout), else fetched at the pinned commit."""
    here = globals().get("__file__")
    path = Path(here).resolve().parent / "kaggle_json.py" if here else None
    if path is None or not path.exists():
        path = Path(cache) / "kaggle_json.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        url = RAW_URL.format(sha=sha, path=HELPERS_PATH)
        with urllib.request.urlopen(url, timeout=60) as r:
            path.write_bytes(r.read())
    spec = importlib.util.spec_from_file_location("kaggle_json", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # this session's clock and bundle, not the json kernel's
    mod.T0 = T0
    mod.BUNDLE = BUNDLE
    return mod


def fetch_task_cmd(sha: str, task: str = TASK_DIR) -> str:
    """Shell: the benchmark task file at the pinned commit. It is not part
    of the installed package, so the kernel fetches it; --fail stops the
    part on a 404 instead of saving an error page as task.py."""
    url = RAW_URL.format(sha=sha, path=TASK_PATH)
    return (
        f"mkdir -p {task} && curl --fail -sSL -o {task}/task.py {shlex.quote(url)} && "
        f"grep -q '^task = rs.Task' {task}/task.py"
    )


def metrics_args(run: str) -> list[str]:
    """Arguments to python: the run's own copy of the task file."""
    return [f"{run}/task.py", "metrics", run]


def compact(metrics: dict) -> dict:
    """The metrics record without each row's 300 completions (those stay in
    the bundle's standard_metrics.json)."""
    rows = {
        name: {k: v for k, v in r.items() if k not in ("completions", "ids")}
        for name, r in metrics.get("rows", {}).items()
    }
    return {**{k: v for k, v in metrics.items() if k != "rows"}, "rows": rows}


def hard_stop(k=None) -> None:
    """The timer's action: bundle what there is, then end the process."""
    try:
        if k is not None:
            k.bundle(".hard")
    finally:
        os._exit(3)


def main() -> int:
    if SHA.startswith("__") or len(SHA) != 40:
        print(f"set SHA to a full commit (got {SHA!r})")
        return 2
    cfg = SETTINGS[MODE]
    loaded: list = []
    # the timer counts from T0, before anything is fetched
    stop = threading.Timer(
        max(1.0, worst_case_s() - (time.time() - T0)),
        lambda: hard_stop(loaded[0] if loaded else None),
    )
    stop.daemon = True
    stop.start()
    k = helpers()
    loaded.append(k)
    os.makedirs(k.OUT, exist_ok=True)
    os.makedirs(k.WORK, exist_ok=True)
    rl, py = f"{k.VENV}/bin/rlsmith", f"{k.VENV}/bin/python"
    run = f"{k.OUT}/run"
    res: dict = {
        "sha": SHA,
        "mode": MODE,
        "seed": SEED,
        "scored": False,
        "task_path": TASK_PATH,
        "settings": {x: cfg[x] for x in ("minutes", "eval_limit", "session_s")},
        "parts": {},
    }
    res["host"] = {
        "gpus": k.out(
            "nvidia-smi --query-gpu=name,memory.total,driver_version "
            "--format=csv,noheader"
        ),
        "cpu_count": os.cpu_count(),
        "python": k.out("python3 --version"),
    }

    def part(name: str, cmd: str) -> int:
        rc, secs = k.sh(cmd, k.cap(name, cfg), f"{name}.log")
        res["parts"][name] = {"rc": rc, "seconds": round(secs, 1)}
        res["parts"][name]["t_end_min"] = k.minutes(T0)
        return rc

    rc = part(
        "install",
        f"{k.install_cmd(SHA)} && {rl} --version && "
        f"{py} -c {shlex.quote(k.gpu_check(cfg['gpus']))}",
    )
    k.emit("install", res)
    if rc:
        return 1

    # check: the task file at the pinned commit, then the preflight; the
    # task downloads its pinned dataset here and checks every digest
    rc = part(
        "check",
        f"{fetch_task_cmd(SHA)} && {rl} {' '.join(k.check_args(SEED, TASK_DIR))}",
    )
    res["check"] = k.load(f"{k.OUT}/check/check.json")
    res["first_verdict_min"] = k.minutes(T0)
    k.emit("check", res)
    if rc:
        return 1

    rc = part("train", f"{rl} {' '.join(k.train_args(cfg, SEED, run, TASK_DIR))}")
    res.update(k.train_record(run))
    k.emit("train", res)
    if rc:
        return 1

    rc_eval = part("eval", f"{rl} {' '.join(k.eval_args(run))}")
    res["reeval"] = [e.get("summary") for e in k.jsonl(f"{run}/reeval.jsonl")]
    k.emit("eval", res)

    rc_metrics = part("metrics", f"{py} {' '.join(metrics_args(run))}")
    res["standard_metrics"] = compact(k.load(f"{run}/standard_metrics.json"))
    # the 1 GB model has been re-scored; it isn't bundled or needed
    shutil.rmtree(f"{run}/model", ignore_errors=True)
    res["total_min"] = k.minutes(T0)
    k.emit("final", res)
    print(f"\nALL DONE in {k.minutes(T0)} min", flush=True)
    return 1 if (rc_eval or rc_metrics) else 0


if __name__ == "__main__":
    raise SystemExit(main())
