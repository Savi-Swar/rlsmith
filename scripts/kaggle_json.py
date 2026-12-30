"""Kaggle GPU kernel (two T4s, internet on): an example through the
product path, from `pip install` to a verdict (docs/json_t4.md).

One script, four modes (MODE below, set at push time):

    rehearsal   UNSCORED, exploratory. Proves the GPU path runs and measures
                what the scored session's prediction needs: install and
                first-verdict times, the base model's held-out accuracy,
                seconds per step, memory. A short training budget and the
                first EVAL_LIMIT held-out items.
    scored      the session docs/json_t4.md's frozen prediction is about:
                the full held-out split and the full training budget.
    seeds       docs/json_seeds_t4.md's frozen prediction: one install and
                one check, then train + eval for each of SEEDS in turn, a
                fixed step budget each, every held-out item, each seed under
                its own caps. No serve part.
    mathcode    UNSCORED rehearsal of the math and then the code example
                (docs/mathcode_rehearsal_t4.md): one install, then check,
                train and eval for each example in turn, each under its own
                caps and training budget, on the first EVAL_LIMIT held-out
                items. It measures what their scored predictions need. No
                serve part; the code part gets what the session has left.
    math        docs/math_t4.md's frozen prediction: check, train and eval
                of the math example on all 1,319 held-out problems, a
                40-minute training budget. No serve part.
    code        docs/code_t4.md's frozen prediction: the same for the code
                example on all 257 held-out problems, a 30-minute budget.

Parts, each under its own cap (the session stops itself at SESSION_S):

    install   a fresh venv, `pip install git+<repo>@SHA` (the user's path)
    check     rlsmith init + rlsmith check (64 prompts x 8)
    train     rlsmith train --minutes N (base and tuned held-out evals,
              plain and schema-constrained; the verdict; the saved model)
    eval      rlsmith eval --constrained --strict: the saved model re-scored
    serve     rlsmith serve on the saved model, one chat completion

Every part's output is written under OUT as it finishes and bundled into a
tar.gz rewritten after each part; each part prints a compact JSON between
===RESULT <name>=== and ===END===. __SHA__ and __MODE__ are replaced at
push time (scripts/kaggle_push.sh), or taken from the environment.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import tarfile
import threading
import time

SHA = os.environ.get("RLSMITH_SHA", "__SHA__")
MODE = os.environ.get("RLSMITH_MODE", "__MODE__")
REPO_URL = "https://github.com/Savi-Swar/rlsmith"
OUT = "/kaggle/working/out"
BUNDLE = "/kaggle/working/rlsmith_json.tar.gz"
VENV = "/tmp/rlsmith-venv"
WORK = "/tmp/rlsmith-work"
T0 = time.time()

SETTINGS = {
    # minutes of training, held-out items (0 = all 300), caps per part (s)
    "rehearsal": {
        "gpus": 2,
        "minutes": 8,
        "eval_limit": 100,
        "caps": {
            "install": 600,
            "check": 480,
            "train": 1080,
            "eval": 300,
            "serve": 180,
        },
        "session_s": 1500,  # 25 min
    },
    "scored": {
        "gpus": 2,
        "minutes": 30,
        "eval_limit": 0,
        "caps": {
            "install": 600,
            "check": 480,
            "train": 2700,
            "eval": 480,
            "serve": 180,
        },
        "session_s": 3300,  # 55 min
    },
    "seeds": {
        "gpus": 2,
        "seeds": (0, 1, 2),
        "steps": 80,  # each seed stops at 80 steps or 25 minutes, first
        "minutes": 25,
        "eval_limit": 0,
        "caps": {
            "install": 600,
            "check": 480,
            "train": 1800,  # per seed: the process is killed past this
            "eval": 300,  # per seed
            "serve": 180,  # unused in this mode
        },
        "session_s": 6900,  # 115 min; a slow seed at its 25-minute budget fits
    },
    "mathcode": {
        "gpus": 2,
        # each example's own budget and caps; math first, code takes the rest
        "examples": (
            {
                "example": "math",
                "minutes": 15,
                "eval_limit": 300,  # of GSM8K's 1,319 test problems
                "caps": {"check": 480, "train": 1680, "eval": 540},
            },
            {
                "example": "code",
                "minutes": 8,
                "eval_limit": 0,  # all 257 MBPP test problems
                "caps": {"check": 480, "train": 1200, "eval": 420},
            },
        ),
        "minutes": 15,  # the longest example budget (the shared tests read it)
        "eval_limit": 300,
        "caps": {
            "install": 600,
            "check": 480,
            "train": 1680,
            "eval": 540,
            "serve": 180,  # unused in this mode
        },
        "session_s": 3780,  # 63 min; with the 60 s hard stop, 1.07 h at most
    },
    # docs/math_t4.md: the scored math session
    "math": {
        "gpus": 2,
        "examples": (
            {
                "example": "math",
                "minutes": 40,
                "eval_limit": 0,  # all 1,319 GSM8K test problems
                "caps": {"check": 480, "train": 3000, "eval": 600},
            },
        ),
        "minutes": 40,
        "eval_limit": 0,
        "caps": {
            "install": 600,
            "check": 480,
            "train": 3000,
            "eval": 600,
            "serve": 180,  # unused in this mode
        },
        "session_s": 3600,  # 60 min; with the 60 s hard stop, 1.02 h at most
    },
    # docs/code_t4.md: the scored code session
    "code": {
        "gpus": 2,
        "examples": (
            {
                "example": "code",
                "minutes": 30,
                "eval_limit": 0,  # all 257 MBPP test problems
                "caps": {"check": 480, "train": 2400, "eval": 420},
            },
        ),
        "minutes": 30,
        "eval_limit": 0,
        "caps": {
            "install": 600,
            "check": 480,
            "train": 2400,
            "eval": 420,
            "serve": 180,  # unused in this mode
        },
        "session_s": 3000,  # 50 min; with the 60 s hard stop, 0.85 h at most
    },
}
SEED = int(os.environ.get("RLSMITH_SEED", "0"))
PORT = 8011


def minutes(since: float = T0) -> float:
    return round((time.time() - since) / 60, 2)


def cap(name: str, cfg: dict) -> float:
    return max(1.0, min(cfg["caps"][name], cfg["session_s"] - (time.time() - T0)))


def sh(cmd: str, cap_s: float, log: str, cwd: str = WORK) -> tuple[int, float]:
    """Run cmd under bash in its own session, output tee'd to OUT/<log>;
    (exit code, seconds). 124 on timeout, after killing the whole group."""
    print(f"\n$ {cmd}  [{minutes()} min, cap {cap_s:.0f} s]", flush=True)
    full = f"set -o pipefail; ( {cmd} ) 2>&1 | tee {OUT}/{log}"
    t = time.time()
    p = subprocess.Popen(
        full, shell=True, cwd=cwd, executable="/bin/bash", start_new_session=True
    )
    try:
        rc = p.wait(timeout=cap_s)
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT after {cap_s:.0f} s: {cmd}", flush=True)
        os.killpg(p.pid, 9)
        p.wait()
        rc = 124
    return rc, time.time() - t


def out(cmd: str) -> str:
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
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
        # results and logs, not the 1 GB model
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


def install_cmd(sha: str) -> str:
    """A fresh venv and plain pip, as the README says. Not `uv pip install`:
    uv applies this repo's [tool.uv.sources] to a git install too, and on
    Linux that pins torch to the CPU-only index."""
    return (
        f"python3 -m pip install -q uv && uv venv -q --seed {VENV} && "
        f"{VENV}/bin/python -m pip install -q 'git+{REPO_URL}@{sha}'"
    )


def gpu_check(need: int) -> str:
    """Python source that prints the installed torch and exits 1 unless it
    sees at least `need` GPUs, so a CPU-only or mismatched torch stops the
    session in the install part and not after a model has trained on CPU."""
    return (
        "import sys, torch; n = torch.cuda.device_count(); "
        "print('TORCH', torch.__version__, 'cuda', torch.version.cuda, 'devices', n); "
        f"sys.exit(0 if n >= {int(need)} else "
        f"'this session needs {int(need)} GPUs and torch sees ' + str(n))"
    )


def check_args(seed: int, task: str = "task", out: str = "check") -> list[str]:
    return ["check", f"{task}/task.py", "--seed", str(seed), "--out", f"{OUT}/{out}"]


def train_args(cfg: dict, seed: int, run: str, task: str = "task") -> list[str]:
    a = ["train", f"{task}/task.py", "--minutes", str(cfg["minutes"])]
    if cfg.get("steps"):
        a += ["--steps", str(cfg["steps"])]
    a += ["--seed", str(seed), "--out", run]
    if cfg["eval_limit"]:
        a += ["--eval-limit", str(cfg["eval_limit"])]
    return a


def eval_args(run: str) -> list[str]:
    return ["eval", run, "--constrained", "--strict"]


def serve_args(run: str) -> list[str]:
    return ["serve", run, "--port", str(PORT)]


def train_record(run: str) -> dict:
    """What a training run left in its directory, compactly."""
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
        },
    }


def run_seeds(cfg: dict, rl: str, res: dict, part) -> int:
    """seeds mode, after install and check: train and re-score each seed in
    turn. A failed seed doesn't stop the next; the exit code says if any
    part failed."""
    res["seeds"] = {}
    failed = 0
    for seed in cfg["seeds"]:
        run = f"{OUT}/run_s{seed}"
        rc = part(
            f"train_s{seed}",
            f"{rl} {' '.join(train_args(cfg, seed, run))}",
            f"train_s{seed}.log",
            "train",
        )
        rec = res["seeds"][str(seed)] = train_record(run)
        emit(f"train_s{seed}", res)
        if rc:
            failed += 1
            continue
        rc = part(
            f"eval_s{seed}",
            f"{rl} {' '.join(eval_args(run))}",
            f"eval_s{seed}.log",
            "eval",
        )
        rec["reeval"] = [e.get("summary") for e in jsonl(f"{run}/reeval.jsonl")]
        failed += bool(rc)
        # the 1 GB model has been re-scored; it isn't bundled or needed
        shutil.rmtree(f"{run}/model", ignore_errors=True)
        emit(f"eval_s{seed}", res)
    res["total_min"] = minutes()
    emit("final", res)
    print(f"\nALL DONE in {minutes()} min", flush=True)
    return 1 if failed else 0


def run_examples(cfg: dict, rl: str, res: dict, part) -> int:
    """mathcode, math and code modes, after install: check, train and
    re-score each example
    in turn, under that example's caps. A failed part doesn't stop the next
    example; the exit code says if any part failed."""
    res["examples"] = {}
    failed = 0
    for ex in cfg["examples"]:
        name = ex["example"]
        task, run = f"task_{name}", f"{OUT}/run_{name}"
        caps = {**cfg["caps"], **ex["caps"]}
        sub = {**cfg, **ex, "caps": caps}
        rec = res["examples"][name] = {}
        t = time.time()
        rc = part(
            f"check_{name}",
            f"{rl} init {task} --example {name} && "
            f"{rl} {' '.join(check_args(SEED, task, f'check_{name}'))}",
            f"check_{name}.log",
            "check",
            sub,
        )
        rec["check"] = load(f"{OUT}/check_{name}/check.json")
        rec["check_min"] = minutes(t)
        emit(f"check_{name}", res)
        if rc:
            failed += 1
            continue
        rc = part(
            f"train_{name}",
            f"{rl} {' '.join(train_args(sub, SEED, run, task))}",
            f"train_{name}.log",
            "train",
            sub,
        )
        rec.update(train_record(run))
        emit(f"train_{name}", res)
        if rc:
            failed += 1
            continue
        rc = part(
            f"eval_{name}",
            f"{rl} {' '.join(eval_args(run))}",
            f"eval_{name}.log",
            "eval",
            sub,
        )
        rec["reeval"] = [e.get("summary") for e in jsonl(f"{run}/reeval.jsonl")]
        failed += bool(rc)
        shutil.rmtree(f"{run}/model", ignore_errors=True)
        emit(f"eval_{name}", res)
    res["total_min"] = minutes()
    emit("final", res)
    print(f"\nALL DONE in {minutes()} min", flush=True)
    return 1 if failed else 0


def main() -> int:
    if SHA.startswith("__") or MODE not in SETTINGS:
        print(f"set SHA and MODE (got {SHA!r}, {MODE!r})")
        return 2
    cfg = SETTINGS[MODE]
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(WORK, exist_ok=True)
    stop = threading.Timer(
        cfg["session_s"] + 60, lambda: (bundle(".hard"), os._exit(3))
    )
    stop.daemon = True
    stop.start()
    rl = f"{VENV}/bin/rlsmith"
    run = f"{OUT}/run"
    res: dict = {"sha": SHA, "mode": MODE, "seed": SEED, "parts": {}}
    res["host"] = {
        "gpus": out(
            "nvidia-smi --query-gpu=name,memory.total,driver_version "
            "--format=csv,noheader"
        ),
        "cpu_count": os.cpu_count(),
        "python": out("python3 --version"),
    }

    def part(name: str, cmd: str, log: str, key: str = "", c: dict = cfg) -> int:
        rc, secs = sh(cmd, cap(key or name, c), log)
        res["parts"][name] = {"rc": rc, "seconds": round(secs, 1)}
        res["parts"][name]["t_end_min"] = minutes()
        return rc

    # install: a fresh venv and pip, the way a user in a clean environment
    # would; fails here if torch does not see the session's GPUs
    rc = part(
        "install",
        f"{install_cmd(SHA)} && {rl} --version && "
        f"{VENV}/bin/python -c {shlex.quote(gpu_check(cfg['gpus']))}",
        "install.log",
    )
    emit("install", res)
    if rc:
        return 1
    if "examples" in cfg:  # mathcode, math, code
        res["examples_planned"] = [e["example"] for e in cfg["examples"]]
        return run_examples(cfg, rl, res, part)

    # check: the first verdict (M1 is install start to this part's end)
    rc = part(
        "check",
        f"{rl} init task --example json && {rl} {' '.join(check_args(SEED))}",
        "check.log",
    )
    res["check"] = load(f"{OUT}/check/check.json")
    res["first_verdict_min"] = minutes()
    emit("check", res)
    if rc:
        return 1
    if MODE == "seeds":
        res["seeds_planned"] = list(cfg["seeds"])
        return run_seeds(cfg, rl, res, part)

    # train: base evals, GRPO inside the budget, tuned evals, verdict, model
    rc = part("train", f"{rl} {' '.join(train_args(cfg, SEED, run))}", "train.log")
    res.update(train_record(run))
    emit("train", res)
    if rc:
        return 1

    # eval: the saved model, re-scored; --strict fails on any mismatch
    rc_eval = part("eval", f"{rl} {' '.join(eval_args(run))}", "eval.log")
    res["reeval"] = [e.get("summary") for e in jsonl(f"{run}/reeval.jsonl")]
    emit("eval", res)

    # serve: the saved model behind the OpenAI API, one request
    body = json.dumps(
        {
            "messages": [{"role": "user", "content": "Reply with one word: hello."}],
            "max_tokens": 8,
            "temperature": 0,
        }
    )
    rc_serve = part(
        "serve",
        f"({rl} {' '.join(serve_args(run))} > {OUT}/server.log 2>&1 & "
        "echo $! > /tmp/s.pid); "
        "for i in $(seq 1 60); do curl -sf -o /dev/null "
        f"localhost:{PORT}/healthz && break; "
        "sleep 2; done; "
        f"curl -sf -XPOST localhost:{PORT}/v1/chat/completions "
        f"-H 'content-type: application/json' -d '{body}'; rc=$?; "
        "kill $(cat /tmp/s.pid); exit $rc",
        "serve.log",
    )
    res["total_min"] = minutes()
    emit("final", res)
    print(f"\nALL DONE in {minutes()} min", flush=True)
    return 1 if (rc_eval or rc_serve) else 0


if __name__ == "__main__":
    raise SystemExit(main())
