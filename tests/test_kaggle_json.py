"""The Kaggle kernel script's budget and guards (no GPU needed)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Control, week of 2026-12-26: 1.5 h, raised to 3.0 h at 23:02Z on 12-29
ALLOCATION_S = 3.0 * 3600
# the two sessions already run, by their kernel logs (docs/json_t4.md)
USED_S = 778 + 2042.6
# the three-seed session's kernel log (docs/json_seeds_t4.md, outcome)
SEEDS_USED_S = 3596.5


def _script():
    spec = importlib.util.spec_from_file_location(
        "kaggle_json", ROOT / "scripts" / "kaggle_json.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_seeds_session_with_its_hard_stop_fits_what_is_left():
    k = _script()
    assert USED_S + k.SETTINGS["seeds"]["session_s"] + 60 <= ALLOCATION_S
    # the first two sessions fitted the first 1.5 h with their hard stops
    first = sum(k.SETTINGS[m]["session_s"] + 60 for m in ("rehearsal", "scored"))
    assert first <= 1.5 * 3600
    for mode, cfg in k.SETTINGS.items():
        # the training budget and its cap fit inside the session
        assert cfg["minutes"] * 60 < cfg["caps"]["train"] < cfg["session_s"], mode
        assert set(cfg["caps"]) == {"install", "check", "train", "eval", "serve"}
    assert k.SETTINGS["scored"]["eval_limit"] == 0  # every held-out item
    assert k.SETTINGS["rehearsal"]["minutes"] < k.SETTINGS["scored"]["minutes"]


def test_refuses_to_run_without_a_pinned_commit_and_mode(capsys):
    k = _script()
    assert k.SHA == "__SHA__" and k.MODE == "__MODE__"  # placeholders in the repo
    assert k.main() == 2
    assert "set SHA and MODE" in capsys.readouterr().out


def test_caps_shrink_to_what_is_left_of_the_session(monkeypatch):
    k = _script()
    cfg = k.SETTINGS["rehearsal"]
    monkeypatch.setattr(k, "T0", k.time.time() - cfg["session_s"] + 100)
    assert 99 <= k.cap("train", cfg) <= 100
    monkeypatch.setattr(k, "T0", k.time.time() - cfg["session_s"] - 5)
    assert k.cap("train", cfg) == 1.0


def test_every_rlsmith_command_the_kernel_runs_parses():
    from rlsmith import cli

    k = _script()
    ap = cli.parser()
    for mode, cfg in k.SETTINGS.items():
        a = ap.parse_args(k.train_args(cfg, 3, "/r"))
        assert (a.minutes, a.seed, a.out) == (cfg["minutes"], 3, "/r"), mode
        assert a.eval_limit == cfg["eval_limit"] and not a.no_constrained
    a = ap.parse_args(k.check_args(3))
    assert a.seed == 3 and a.out.endswith("/check") and (a.prompts, a.group) == (64, 8)
    a = ap.parse_args(k.eval_args("/r"))
    assert (a.run, a.constrained, a.strict) == ("/r", True, True)
    a = ap.parse_args(k.serve_args("/r"))
    assert (a.target, a.port) == ("/r", k.PORT)
    ap.parse_args(["init", "task", "--example", "json"])
    # the script builds its command lines from these functions only
    src = (ROOT / "scripts" / "kaggle_json.py").read_text()
    for name in ("check_args(SEED)", "train_args(cfg, SEED, run)", "eval_args(run)"):
        assert name in src, name
    assert "serve_args(run)" in src


def test_the_install_line_cannot_take_the_cpu_only_torch_source():
    """`uv pip install git+<repo>` applies [tool.uv.sources] and gives
    CPU-only torch on Linux; the kernel installs with pip."""
    k = _script()
    cmd = k.install_cmd("a" * 40)
    assert "uv pip install" not in cmd
    assert f"{k.VENV}/bin/python -m pip install" in cmd
    assert "uv venv -q --seed" in cmd  # --seed puts pip in the venv
    assert f"git+{k.REPO_URL}@{'a' * 40}" in cmd
    assert "install_cmd(SHA)" in (ROOT / "scripts" / "kaggle_json.py").read_text()
    # the pin this guards against is still in pyproject, and says so
    text = (ROOT / "pyproject.toml").read_text()
    assert "pytorch-cpu" in text and "--no-sources" in text
    for cfg in k.SETTINGS.values():
        assert cfg["gpus"] == 2  # Kaggle's 2x T4: one for rollouts, one to train


def test_the_install_part_fails_when_torch_sees_too_few_gpus():
    import subprocess
    import sys

    import torch

    k = _script()
    have = torch.cuda.device_count()
    ok = subprocess.run([sys.executable, "-c", k.gpu_check(have)], capture_output=True)
    assert ok.returncode == 0 and b"TORCH" in ok.stdout and b"devices" in ok.stdout
    short = subprocess.run(
        [sys.executable, "-c", k.gpu_check(have + 1)], capture_output=True, text=True
    )
    assert short.returncode == 1
    assert f"needs {have + 1} GPUs and torch sees {have}" in short.stderr
    src = (ROOT / "scripts" / "kaggle_json.py").read_text()
    assert "gpu_check(cfg['gpus'])" in src


SEEDS_PIN = "b" * 40


def fake_shell(k, tmp_path, fail_train=(), fail_eval=(), fail_check=()):
    """Stands in for k.sh: records each command and its cap, and writes what
    the real rlsmith command would leave behind, from its arguments."""
    calls = []

    def sh(cmd, cap_s, log, cwd=None):
        calls.append((log, cmd, cap_s))
        argv = cmd.split()
        if " train " in f" {cmd} ":
            run = Path(argv[argv.index("--out") + 1])
            seed = int(argv[argv.index("--seed") + 1])
            run.mkdir(parents=True)
            (run / "model").mkdir()
            (run / "model" / "weights.bin").write_bytes(b"x")
            n = int(argv[argv.index("--steps") + 1]) if "--steps" in argv else 200
            rows = [
                {
                    "step_s": 9.0,
                    "reward_mean": 0.9,
                    "accuracy": 0.9,
                    "completion_len_mean": 60.0,
                    "groups_learning": 3,
                    "mem_gb": {"0": 10.0, "1": 3.0},
                }
                for _ in range(n)
            ]
            (run / "steps.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows)
            )
            (run / "summary.json").write_text(json.dumps({"verdict": "IMPROVED"}))
            (run / "config.json").write_text(json.dumps({"args": {"seed": seed}}))
            (run / "evals.jsonl").write_text(json.dumps({"summary": {"n": 300}}) + "\n")
            return (1 if seed in fail_train else 0), 1.0
        if " eval " in f" {cmd} ":
            run = Path(argv[argv.index("eval") + 1])
            (run / "reeval.jsonl").write_text(
                json.dumps({"summary": {"n": 300}}) + "\n"
            )
            seed = int(run.name.removeprefix("run_s")) if "_s" in run.name else -1
            return (1 if seed in fail_eval else 0), 1.0
        if log.startswith("check"):
            d = Path(argv[argv.index("--out") + 1])
            d.mkdir(parents=True, exist_ok=True)
            (d / "check.json").write_text('{"verdict": "GO"}')
            return (1 if log in fail_check else 0), 1.0
        return 0, 1.0

    return sh, calls


def run_seeds_mode(monkeypatch, tmp_path, **fail):
    k = _script()
    monkeypatch.setattr(k, "SHA", SEEDS_PIN)
    monkeypatch.setattr(k, "MODE", "seeds")
    monkeypatch.setattr(k, "OUT", str(tmp_path / "out"))
    monkeypatch.setattr(k, "BUNDLE", str(tmp_path / "b.tar.gz"))
    monkeypatch.setattr(k, "WORK", str(tmp_path / "work"))
    monkeypatch.setattr(k, "out", lambda cmd: "")
    sh, calls = fake_shell(k, tmp_path, **fail)
    monkeypatch.setattr(k, "sh", sh)
    rc = k.main()
    res = json.loads((tmp_path / "out" / "final.result.json").read_text())
    return k, rc, res, calls


def test_the_seeds_settings_fit_a_slow_seed_at_its_budget():
    k = _script()
    cfg = k.SETTINGS["seeds"]
    assert cfg["seeds"] == (0, 1, 2) and cfg["steps"] == 80
    assert cfg["eval_limit"] == 0  # every held-out item
    # a seed stopped by its minute budget, plus model loads and four evals
    # (~2 min), plus its eval cap: all three fit after install and check
    slow_seed = cfg["minutes"] * 60 + 120 + cfg["caps"]["eval"]
    worst = cfg["caps"]["install"] + cfg["caps"]["check"] + 3 * slow_seed
    assert worst <= cfg["session_s"]
    assert cfg["minutes"] * 60 + 120 < cfg["caps"]["train"]


def test_the_seeds_train_command_parses_with_its_step_budget():
    from rlsmith import cli

    k = _script()
    cfg = k.SETTINGS["seeds"]
    a = cli.parser().parse_args(k.train_args(cfg, 2, "/r"))
    assert (a.steps, a.minutes, a.seed, a.out) == (80, 25, 2, "/r")
    assert a.eval_limit == 0 and not a.no_constrained
    # the other modes keep their command lines (no --steps)
    assert "--steps" not in k.train_args(k.SETTINGS["scored"], 1, "/r")


def test_seeds_mode_trains_and_rescores_each_seed_in_turn(monkeypatch, tmp_path):
    k, rc, res, calls = run_seeds_mode(monkeypatch, tmp_path)
    assert rc == 0
    logs = [c[0] for c in calls]
    assert logs == [
        "install.log",
        "check.log",
        "train_s0.log",
        "eval_s0.log",
        "train_s1.log",
        "eval_s1.log",
        "train_s2.log",
        "eval_s2.log",
    ]
    for log, cmd, cap_s in calls:
        if log.startswith("train_s"):
            assert "--steps 80 " in cmd
            # the train cap, not the eval cap (the session is young here)
            assert cap_s == k.SETTINGS["seeds"]["caps"]["train"] == 1800
            assert f"--seed {log[7]} " in cmd and f"run_s{log[7]}" in cmd
        if log.startswith("eval_s"):
            assert "--constrained --strict" in cmd
            assert cap_s == k.SETTINGS["seeds"]["caps"]["eval"] == 300
    assert res["mode"] == "seeds" and res["sha"] == SEEDS_PIN
    assert res["seeds_planned"] == [0, 1, 2]
    assert sorted(res["seeds"]) == ["0", "1", "2"]
    for s in "012":
        rec = res["seeds"][s]
        assert rec["steps"]["n"] == 80 and rec["summary"]["verdict"] == "IMPROVED"
        assert rec["reeval"] == [{"n": 300}]
        assert res["parts"][f"train_s{s}"]["rc"] == 0
        assert res["parts"][f"eval_s{s}"]["rc"] == 0
        assert not (tmp_path / "out" / f"run_s{s}" / "model").exists()
    assert "serve" not in res["parts"] and "train" not in res["parts"]
    assert "total_min" in res


def test_a_failed_seed_does_not_stop_the_next(monkeypatch, tmp_path):
    k, rc, res, calls = run_seeds_mode(monkeypatch, tmp_path, fail_train=(1,))
    assert rc == 1
    logs = [c[0] for c in calls]
    assert "eval_s1.log" not in logs and logs[-2:] == ["train_s2.log", "eval_s2.log"]
    assert res["parts"]["train_s1"]["rc"] == 1
    assert res["parts"]["eval_s2"]["rc"] == 0
    _, rc, res, _ = run_seeds_mode(monkeypatch, tmp_path / "e", fail_eval=(0,))
    assert rc == 1 and res["parts"]["eval_s0"]["rc"] == 1
    assert res["parts"]["eval_s2"]["rc"] == 0


def test_the_scored_mode_record_keeps_its_layout(monkeypatch, tmp_path):
    """The seeds mode shares train_record with the scored path: the scored
    record still has the fields bench/json_t4_summary.py reads."""
    k = _script()
    monkeypatch.setattr(k, "SHA", SEEDS_PIN)
    monkeypatch.setattr(k, "MODE", "scored")
    monkeypatch.setattr(k, "OUT", str(tmp_path / "out"))
    monkeypatch.setattr(k, "BUNDLE", str(tmp_path / "b.tar.gz"))
    monkeypatch.setattr(k, "WORK", str(tmp_path / "work"))
    monkeypatch.setattr(k, "out", lambda cmd: "")
    sh, calls = fake_shell(k, tmp_path)
    monkeypatch.setattr(k, "sh", sh)
    k.main()
    res = json.loads((tmp_path / "out" / "final.result.json").read_text())
    assert [c[0] for c in calls] == [
        "install.log",
        "check.log",
        "train.log",
        "eval.log",
        "serve.log",
    ]
    assert "--steps" not in calls[2][1] and "--minutes 30 " in calls[2][1]
    assert res["summary"]["verdict"] == "IMPROVED" and res["steps"]["n"] == 200
    assert set(res["steps"]) >= {"n", "step_s", "accuracy", "groups_learning"}
    assert "config" in res and "evals" in res and "reeval" in res
    assert "seeds" not in res and set(res["parts"]) == {
        "install",
        "check",
        "train",
        "eval",
        "serve",
    }


# -- mathcode: the unscored math and code rehearsal ---------------------------


def test_the_mathcode_session_with_its_hard_stop_fits_control_s_cap():
    """Control, 12-30: rehearse math (and code if it fits) on what is left of
    the week's 3.0 h, capped at 1.1 h with a self-stop."""
    k = _script()
    cfg = k.SETTINGS["mathcode"]
    worst = cfg["session_s"] + 60  # the timer's hard stop
    assert worst <= 1.1 * 3600
    assert USED_S + SEEDS_USED_S + worst <= ALLOCATION_S
    assert [e["example"] for e in cfg["examples"]] == ["math", "code"]
    for ex in cfg["examples"]:
        caps = {**cfg["caps"], **ex["caps"]}
        # each budget fits its cap, and each cap the session
        assert ex["minutes"] * 60 < caps["train"] < cfg["session_s"], ex
    # math alone, start to finish under its caps, fits the session
    math = {**cfg["caps"], **cfg["examples"][0]["caps"]}
    assert (
        math["install"] + math["check"] + math["train"] + math["eval"]
        <= (cfg["session_s"])
    )


def test_the_mathcode_commands_parse():
    from rlsmith import cli

    k = _script()
    ap = cli.parser()
    cfg = k.SETTINGS["mathcode"]
    for ex in cfg["examples"]:
        name = ex["example"]
        sub = {**cfg, **ex}
        a = ap.parse_args(k.train_args(sub, 3, "/r", f"task_{name}"))
        assert a.task == f"task_{name}/task.py"
        assert (a.minutes, a.eval_limit, a.seed) == (ex["minutes"], ex["eval_limit"], 3)
        a = ap.parse_args(k.check_args(3, f"task_{name}", f"check_{name}"))
        assert a.task == f"task_{name}/task.py" and a.out.endswith(f"/check_{name}")
        ap.parse_args(["init", f"task_{name}", "--example", name])


def run_mathcode(monkeypatch, tmp_path, **fail):
    k = _script()
    monkeypatch.setattr(k, "SHA", SEEDS_PIN)
    monkeypatch.setattr(k, "MODE", "mathcode")
    monkeypatch.setattr(k, "OUT", str(tmp_path / "out"))
    monkeypatch.setattr(k, "BUNDLE", str(tmp_path / "b.tar.gz"))
    monkeypatch.setattr(k, "WORK", str(tmp_path / "work"))
    monkeypatch.setattr(k, "out", lambda cmd: "")
    sh, calls = fake_shell(k, tmp_path, **fail)
    monkeypatch.setattr(k, "sh", sh)
    rc = k.main()
    res = json.loads((tmp_path / "out" / "final.result.json").read_text())
    return k, rc, res, calls


def test_mathcode_checks_trains_and_rescores_each_example_in_turn(
    monkeypatch, tmp_path
):
    k, rc, res, calls = run_mathcode(monkeypatch, tmp_path)
    assert rc == 0
    assert [c[0] for c in calls] == [
        "install.log",
        "check_math.log",
        "train_math.log",
        "eval_math.log",
        "check_code.log",
        "train_code.log",
        "eval_code.log",
    ]
    cfg = k.SETTINGS["mathcode"]
    by = {c[0]: c for c in calls}
    for ex in cfg["examples"]:
        name, caps = ex["example"], {**cfg["caps"], **ex["caps"]}
        for part in ("check", "train", "eval"):
            assert by[f"{part}_{name}.log"][2] == caps[part], (name, part)
        assert f"init task_{name} --example {name} && " in by[f"check_{name}.log"][1]
        train = by[f"train_{name}.log"][1]
        assert f" train task_{name}/task.py --minutes {ex['minutes']} " in train
        assert ("--eval-limit" in train) == bool(ex["eval_limit"])
        assert (
            f"eval {k.OUT}/run_{name} --constrained --strict"
            in by[f"eval_{name}.log"][1]
        )
        assert not (tmp_path / "out" / f"run_{name}" / "model").exists()
    assert by["train_math.log"][2] == 1680 and by["train_code.log"][2] == 1200
    assert "--eval-limit 300" in by["train_math.log"][1]
    assert res["mode"] == "mathcode" and res["examples_planned"] == ["math", "code"]
    assert set(res["examples"]) == {"math", "code"}
    for name in ("math", "code"):
        rec = res["examples"][name]
        assert rec["check"] == {"verdict": "GO"} and rec["steps"]["n"] == 200
        assert rec["summary"]["verdict"] == "IMPROVED" and rec["reeval"]
    assert "check" not in res["parts"] and "serve" not in res["parts"]
    assert set(res["parts"]) == {"install"} | {
        f"{p}_{n}" for p in ("check", "train", "eval") for n in ("math", "code")
    }


def test_a_failed_math_part_does_not_stop_code(monkeypatch, tmp_path):
    _, rc, res, calls = run_mathcode(
        monkeypatch, tmp_path, fail_check=("check_math.log",)
    )
    assert rc == 1
    logs = [c[0] for c in calls]
    assert "train_math.log" not in logs and logs[-3:] == [
        "check_code.log",
        "train_code.log",
        "eval_code.log",
    ]
    assert res["parts"]["check_math"]["rc"] == 1 and "steps" in res["examples"]["code"]


def test_the_rehearsal_doc_states_the_kernels_settings():
    k = _script()
    cfg = k.SETTINGS["mathcode"]
    doc = " ".join((ROOT / "docs" / "mathcode_rehearsal_t4.md").read_text().split())
    m, c = ({**cfg["caps"], **e["caps"]} for e in cfg["examples"])
    math, code = cfg["examples"]
    worst_h = -(-(cfg["session_s"] + 60) * 100 // 3600) / 100  # rounded up
    want = [
        f"stops itself at {cfg['session_s'] // 60} minutes",
        f"at most {worst_h:.2f} GPU hours",
    ]
    rows = {
        cells[0]: cells[1:]
        for line in (ROOT / "docs" / "mathcode_rehearsal_t4.md")
        .read_text()
        .splitlines()
        if line.startswith("| ")
        for cells in [[x.strip() for x in line.strip("|").split("|")]]
    }
    assert rows["check"] == [
        f"`rlsmith init` + `rlsmith check`, {m['check'] // 60} min cap",
        f"the same, {c['check'] // 60} min cap",
    ]
    assert rows["train"] == [
        f"`--minutes {math['minutes']}`, first {math['eval_limit']} of 1,319 GSM8K "
        f"test problems, {m['train'] // 60} min cap",
        f"`--minutes {code['minutes']}`, all 257 MBPP test problems, "
        f"{c['train'] // 60} min cap",
    ]
    assert rows["eval"] == [
        f"`rlsmith eval --constrained --strict`, {m['eval'] // 60} min cap",
        f"the same, {c['eval'] // 60} min cap",
    ]
    missing = [w for w in want if w not in doc]
    assert not missing, missing
    assert cfg["session_s"] % 60 == 0 and all(
        v % 60 == 0 for v in (*m.values(), *c.values())
    )


def test_the_mathcode_hard_stop_is_60_s_after_the_session(monkeypatch, tmp_path):
    """The 1.1 h cap rests on the Timer: session_s + 60, and the doc's 1.07 h."""
    import math
    import threading

    started = []

    class FakeTimer:
        def __init__(self, interval, fn):
            started.append(interval)
            self.daemon = False

        def start(self):
            pass

    monkeypatch.setattr(threading, "Timer", FakeTimer)
    k, rc, _, _ = run_mathcode(monkeypatch, tmp_path)
    assert rc == 0
    cfg = k.SETTINGS["mathcode"]
    assert started == [cfg["session_s"] + 60]
    assert started[0] <= 1.1 * 3600  # Control's cap, 12-30
    hours = math.ceil(started[0] / 3600 * 100) / 100
    doc = (ROOT / "docs" / "mathcode_rehearsal_t4.md").read_text()
    assert f"at most {hours:.2f} GPU hours" in " ".join(doc.split())


def _prepare(tmp_path, mode):
    """Run scripts/kaggle_prepare.sh against a stub git that serves this tree."""
    import os
    import subprocess

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    stub = bin_dir / "git"
    stub.write_text(
        "#!/bin/sh\n"
        'case "$*" in\n'
        f'  *rev-parse*) echo "{ROOT}" ;;\n'
        "  *cat-file*) exit 0 ;;\n"
        '  *"branch -r"*) echo origin/stub ;;\n'
        f'  *show*) cat "{ROOT}/scripts/kaggle_json.py" ;;\n'
        "  *) exit 9 ;;\n"
        "esac\n"
    )
    stub.chmod(0o755)
    env = {
        **os.environ,
        "HOME": str(tmp_path),
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
    }
    sha = "a" * 40
    r = subprocess.run(
        ["sh", str(ROOT / "scripts" / "kaggle_prepare.sh"), mode, sha],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr + r.stdout
    return tmp_path / "Projects" / "notes" / "colab", sha


def test_prepare_names_the_mathcode_kernel_as_the_doc_and_ledger_do(tmp_path):
    colab, sha = _prepare(tmp_path, "mathcode")
    name = "rlsmith-mathcode-rehearsal"
    assert [p.name for p in colab.iterdir()] == [f"kaggle-{name}"]
    meta = json.loads((colab / f"kaggle-{name}" / "kernel-metadata.json").read_text())
    assert meta["id"] == f"saviturswarup1/{name}" and meta["code_file"] == f"{name}.py"
    kernel = (colab / f"kaggle-{name}" / f"{name}.py").read_text()
    assert f'"RLSMITH_SHA", "{sha}")' in kernel
    assert '"RLSMITH_MODE", "mathcode")' in kernel
    assert f"`{name}`" in (ROOT / "docs" / "mathcode_rehearsal_t4.md").read_text()


def test_prepare_keeps_the_json_kernel_names(tmp_path):
    colab, _ = _prepare(tmp_path, "seeds")
    assert [p.name for p in colab.iterdir()] == ["kaggle-rlsmith-json-seeds"]


# -- math and code: the scored sessions (docs/math_t4.md, docs/code_t4.md) -----

# the rehearsal's install and check parts, minutes (results/mathcode_rehearsal.json)
REHEARSAL_BEFORE_TRAIN_MIN = {"math": 2.38 + 0.78, "code": 2.38 + 3.98}


def test_the_scored_sessions_fit_what_their_docs_state():
    import math as m

    k = _script()
    for mode, hours in (("math", "1.02"), ("code", "0.85")):
        cfg = k.SETTINGS[mode]
        (ex,) = cfg["examples"]
        assert ex["example"] == mode and ex["eval_limit"] == 0
        assert (cfg["minutes"], cfg["eval_limit"]) == (ex["minutes"], 0)
        caps = {**cfg["caps"], **ex["caps"]}
        assert caps == cfg["caps"] | {"serve": 180}
        worst = cfg["session_s"] + 60
        assert f"{m.ceil(worst / 36) / 100:.2f}" == hours
        doc = " ".join((ROOT / "docs" / f"{mode}_t4.md").read_text().split())
        assert f"so it uses at most {hours} GPU hours" in doc
        assert f"stops itself at {cfg['session_s'] // 60} minutes" in doc
        assert (
            f"**Caps:** check {caps['check'] // 60} min, train {caps['train'] // 60} "
            f"min, eval {caps['eval'] // 60} min, install {caps['install'] // 60} min"
        ) in doc
        assert f"--minutes {ex['minutes']} --seed 0" in doc
        # the budget fits the train cap, and the train cap is never cut by
        # the session after a rehearsal-length install and check
        assert ex["minutes"] * 60 < caps["train"]
        start = REHEARSAL_BEFORE_TRAIN_MIN[mode] * 60
        assert start + caps["train"] <= cfg["session_s"]


def test_the_rehearsal_parts_the_scored_sessions_plan_from():
    r = json.loads((ROOT / "results" / "mathcode_rehearsal.json").read_text())
    p = r["parts"]
    assert p["install"]["t_end_min"] == 2.38
    assert r["examples"]["math"]["check_min"] == 0.78
    assert r["examples"]["code"]["check_min"] == 3.98


def test_the_scored_commands_parse():
    from rlsmith import cli

    k = _script()
    ap = cli.parser()
    for mode in ("math", "code"):
        cfg = k.SETTINGS[mode]
        (ex,) = cfg["examples"]
        argv = k.train_args({**cfg, **ex}, 0, "/r", f"task_{mode}")
        assert "--eval-limit" not in argv  # every held-out item
        a = ap.parse_args(argv)
        assert a.task == f"task_{mode}/task.py"
        assert (a.minutes, a.seed) == (ex["minutes"], 0)
        assert not a.eval_limit


def test_prepare_names_the_scored_kernels(tmp_path):
    for mode in ("math", "code"):
        d = tmp_path / mode
        d.mkdir()
        colab, sha = _prepare(d, mode)
        name = f"rlsmith-{mode}-scored"
        assert [p.name for p in colab.iterdir()] == [f"kaggle-{name}"]
        kernel = (colab / f"kaggle-{name}" / f"{name}.py").read_text()
        assert f'"RLSMITH_MODE", "{mode}")' in kernel
        doc = (ROOT / "docs" / f"{mode}_t4.md").read_text()
        assert f"`{name}`" in doc and f"`MODE={mode}`" in doc
