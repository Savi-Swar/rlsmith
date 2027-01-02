"""The head-to-head's scorer (bench/trl_h2h_summary.py) on crafted records
and on records the kernel writes, and the numbers docs/trl_h2h_t4.md
states. tests/test_scorers_on_real_records.py runs it on the rehearsal's
real record."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import statistics
import subprocess
import tarfile
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PIN = "d" * 40
N = 1319
BASE = 500


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def scorer():
    return load_module("trl_h2h_summary", ROOT / "bench" / "trl_h2h_summary.py")


def kernel():
    return load_module("kaggle_h2h", ROOT / "scripts" / "kaggle_h2h.py")


def doc() -> str:
    return " ".join((ROOT / "docs" / "trl_h2h_t4.md").read_text().split())


def evaluation(solved: int, against_base: bool) -> dict:
    e = {
        "summary": {"n": N},
        "model": "Qwen/Qwen2.5-0.5B",
        "solved_count": solved,
        "solved": "1" * solved + "0" * (N - solved),
        "keys_sha": "k" * 64,
    }
    if against_base:
        d = (solved - BASE) / N
        e["vs_base"] = {"verdict": "IMPROVED", "ci95": [d - 0.03, d + 0.03]}
    return e


def record(seed: int, rl=670, trl=665, rl_steps=55, trl_steps=59) -> dict:
    """A session inside every band: TRL's steps 41 s (30 s of rollout, 1,500
    tokens a second), rlsmith's 41 s (23 s of rollout, 2,000)."""
    order = [["rlsmith", "trl"], ["trl", "rlsmith"]][seed % 2]
    arms = {
        "rlsmith": {
            "config": {
                "model": "Qwen/Qwen2.5-0.5B",
                "devices": {"kind": "two-gpu"},
                "args": {
                    "minutes": 40.0,
                    "eval_limit": 0,
                    "prompts": 32,
                    "group": 8,
                    "lr": 3e-6,
                    "seed": seed,
                },
            },
            "steps": {
                "n": rl_steps,
                "step_s": [41.0] * rl_steps,
                "rollout_s": [23.0] * rl_steps,
                "rollout_tokens": [46000] * rl_steps,
            },
            "eval": evaluation(rl, True),
            "inrun_equal": {"base": True, "tuned": True},
        },
        "trl": {
            "config_used": "ddp2-b8",
            "summary": {
                "stopped": "budget",
                "optimizer": {
                    "class": "AdamW",
                    "betas": [[0.9, 0.99]],
                    "weight_decay": [0.0],
                },
            },
            "config": {
                "model": "Qwen/Qwen2.5-0.5B",
                "processes": 2,
                "args": {
                    "budget_s": 2400.0,
                    "prompts": 32,
                    "group": 8,
                    "lr": 3e-6,
                    "per_device_batch": 8,
                    "seed": seed,
                },
                "grpo": {
                    "loss_type": "dr_grpo",
                    "scale_rewards": "none",
                    "max_completion_length": 512,
                },
                "stop_strings_passed": True,
                "prompt_tokens_equal": True,
            },
            "steps": {
                "n": trl_steps,
                "step_s": [41.0] * trl_steps,
                "rollout_s": [30.0] * trl_steps,
                "completion_tokens": [45000] * trl_steps,
            },
            "eval": evaluation(trl, True),
        },
    }
    parts = ["install", "eval_base"]
    parts += [f"{p}_{a}" for a in order for p in ("train", "eval")]
    return {
        "sha": PIN,
        "mode": "scored",
        "seed": seed,
        "example": "math",
        "order": order,
        "trl_version": "1.21.0",
        "settings": {"minutes": 40, "trl_budget_s": 2400, "eval_limit": 0},
        "parts": {p: {"rc": 0} for p in parts},
        "base": evaluation(BASE, False),
        "arms": arms,
        "versions": {"trl": "1.21.0"},
        "total_min": 88.0,
    }


def study(**kw) -> list[dict]:
    return [record(s, **kw) for s in (0, 1, 2)]


def put(rec: dict, path: str, value) -> None:
    *head, last = path.split(".")
    for k in head:
        rec = rec[k]
    if value is KeyError:
        del rec[last]
    else:
        rec[last] = value


def missed(recs: list[dict]) -> set[str]:
    s = scorer().score(recs, PIN)
    assert s["status"] == "VALID", s
    assert s["hits"] == sum(v["hit"] for v in s["items"].values())
    return {k for k, v in s["items"].items() if not v["hit"]}


def test_a_study_inside_every_band_hits_nine_of_nine():
    s = scorer().score(study(), PIN)
    assert s["status"] == "VALID" and s["hits"] == s["of"] == 9 == len(s["items"]), s
    assert s["m4_met"] == {"rollout": False, "step": False}
    assert s["items"]["rlsmith_gain"]["value"]["items"] == 3 * 170
    assert s["items"]["rlsmith_minus_trl"]["value"]["items"] == 3 * 5
    assert list(s["sessions"]) == ["0", "1", "2"]
    assert s["sessions"]["1"]["solved"] == {"base": 500, "rlsmith": 670, "trl": 665}
    lo, hi = s["pooled_ci95"]
    assert lo <= 5 / N <= hi


def test_the_records_can_come_in_any_order():
    a, b, c = study()
    assert scorer().score([c, a, b], PIN) == scorer().score([a, b, c], PIN)


VOID = [
    ("sha", "e" * 40, "not the pinned"),
    ("mode", "rehearsal", "mode 'rehearsal'"),
    ("example", "code", "example 'code'"),
    ("seed", 3, "seed 3, not one of"),
    ("seed", True, "seed True, not one of"),
    ("seed", None, "seed None, not one of"),
    ("order", ["rlsmith", "trl"], "order ['rlsmith', 'trl']"),
    ("trl_version", "1.22.0", "trl_version '1.22.0'"),
    ("total_min", KeyError, "did not finish"),
    ("settings.minutes", 4, "settings.minutes 4"),
    ("settings.trl_budget_s", 240, "settings.trl_budget_s 240"),
    ("settings.eval_limit", 100, "settings.eval_limit 100"),
    ("parts.install.rc", 1, "install did not exit 0"),
    ("parts.eval_base.rc", 1, "eval_base did not exit 0"),
    ("parts.train_rlsmith", KeyError, "train_rlsmith did not exit 0"),
    ("parts.eval_rlsmith.rc", 124, "eval_rlsmith did not exit 0"),
    ("parts.train_trl.rc", 1, "train_trl did not exit 0"),
    ("parts.eval_trl.rc", 1, "eval_trl did not exit 0"),
    ("base.model", "Qwen/other", "base.model"),
    ("base.summary.n", 100, "base scored"),
    ("base.keys_sha", "x", "not scored on the base model's items"),
    ("arms.trl.eval.keys_sha", "x", "trl was not scored on the base"),
    ("arms.rlsmith.eval.keys_sha", "x", "rlsmith was not scored on the base"),
    ("arms.trl.eval.solved", "1" * 665, "trl scored 665 items"),
    ("arms.trl.eval.solved_count", 666, "not its items' marks"),
    ("arms.trl.eval.vs_base", None, "trl: no verdict"),
    ("arms.rlsmith.eval.vs_base.verdict", "", "rlsmith: no verdict"),
    ("arms.trl.eval", KeyError, "trl scored 0 items"),
    ("arms.rlsmith.config.model", "Qwen/other", "arms.rlsmith.config.model"),
    ("arms.rlsmith.config.devices.kind", "one-gpu", "devices.kind 'one-gpu'"),
    ("arms.rlsmith.config.args.seed", 2, "rlsmith trained on seed 2"),
    ("arms.rlsmith.config.args.seed", True, "rlsmith trained on seed True"),
    ("arms.rlsmith.config.args.minutes", 4.0, "args.minutes 4.0"),
    ("arms.rlsmith.config.args.eval_limit", 100, "args.eval_limit 100"),
    ("arms.rlsmith.config.args.prompts", 16, "args.prompts 16"),
    ("arms.rlsmith.config.args.group", 4, "args.group 4"),
    ("arms.rlsmith.config.args.lr", 1e-6, "args.lr 1e-06"),
    ("arms.trl.config_used", "ddp2-b4", "config_used 'ddp2-b4'"),
    ("arms.trl.summary.stopped", "max_steps", "summary.stopped"),
    ("arms.trl.summary.optimizer.class", "SGD", "optimizer.class"),
    ("arms.trl.summary.optimizer.betas", [[0.9, 0.999]], "optimizer.betas"),
    ("arms.trl.summary.optimizer.weight_decay", [0.01], "weight_decay"),
    ("arms.trl.config.model", "Qwen/other", "arms.trl.config.model"),
    ("arms.trl.config.processes", 1, "processes 1"),
    ("arms.trl.config.args.seed", 0, "trl trained on seed 0"),
    ("arms.trl.config.args.budget_s", 240.0, "budget_s 240.0"),
    ("arms.trl.config.args.prompts", 1, "trl.config.args.prompts 1"),
    ("arms.trl.config.args.group", 4, "trl.config.args.group 4"),
    ("arms.trl.config.args.lr", 1e-6, "trl.config.args.lr 1e-06"),
    ("arms.trl.config.args.per_device_batch", 4, "per_device_batch 4"),
    ("arms.trl.config.grpo.loss_type", "dapo", "loss_type 'dapo'"),
    ("arms.trl.config.grpo.scale_rewards", "group", "scale_rewards"),
    ("arms.trl.config.grpo.max_completion_length", 256, "max_completion_length"),
    ("arms.trl.config.stop_strings_passed", False, "stop_strings_passed False"),
    ("arms.trl.config.stop_strings_passed", 1, "stop_strings_passed 1"),
    ("arms.trl.config.prompt_tokens_equal", False, "prompt_tokens_equal False"),
    ("arms.trl.steps", KeyError, "trl ran None steps"),
    ("arms.rlsmith.steps.n", 200, "rlsmith ran 200 steps"),
    ("arms.trl.steps.n", 0, "trl ran 0 steps"),
    ("arms.trl.steps.rollout_s", [30.0] * 58, "rollout_s is not 59"),
    ("arms.trl.steps.completion_tokens", [None] * 59, "completion_tokens is not"),
    ("arms.trl.steps.step_s", [0.0] * 59, "trl: step_s is not"),
    ("arms.rlsmith.steps.step_s", [41.0] * 54, "rlsmith: step_s is not"),
    ("arms.rlsmith.steps.rollout_s", KeyError, "rlsmith: rollout_s is not"),
    ("arms.rlsmith.steps.rollout_tokens", [0] * 55, "rollout_tokens is not"),
]


@pytest.mark.parametrize(("path", "value", "why"), VOID)
def test_one_bad_session_voids_the_study(path, value, why):
    """Session 1 is changed: TRL first, so its order differs from the others'."""
    recs = study()
    put(recs[1], path, value)
    s = scorer().score(recs, PIN)
    assert s["status"] == "VOID" and set(s) == {"status", "why"}, s
    assert any(why in w for w in s["why"]), s["why"]
    assert all(w.startswith("seed ") for w in s["why"])


def test_every_expected_setting_has_a_void_case():
    sc = scorer()
    assert {p for p, _ in sc.EXPECT} <= {p for p, _, _ in VOID}
    assert {f"parts.{p}" for p in sc.PARTS} <= {
        p.removesuffix(".rc") for p, _, _ in VOID
    }


def test_the_study_needs_each_seed_once():
    sc = scorer()
    a, b, c = study()
    assert sc.score([a, b, b], PIN)["why"] == ["seeds [0, 1, 1], not [0, 1, 2]"]
    assert sc.score([a, b], PIN)["status"] == "VOID"
    assert sc.score([a, None, c], PIN)["why"] == ["argument 2: no final record"]
    assert sc.score([], PIN)["status"] == "VOID"


def test_settings_written_as_text_are_read_as_numbers():
    recs = study()
    recs[2]["arms"]["rlsmith"]["config"]["args"].update(
        seed="2", minutes="40.0", lr="3e-06"
    )
    assert missed(recs) == set()


def solved_by(total: int) -> list[int]:
    return [total // 3 + (i < total % 3) for i in range(3)]


def test_the_count_bands_include_their_ends():
    sc = scorer()
    assert sc.band(sc.GAIN_BAND, 3 * N) == (396, 672)
    assert sc.band(sc.DIFF_BAND, 3 * N) == (-158, 158)
    for gain, hit in ((395, False), (396, True), (672, True), (673, False)):
        recs = [record(s, rl=BASE + g, trl=BASE + g) for s, g in
                zip((0, 1, 2), solved_by(gain), strict=True)]  # fmt: skip
        assert missed(recs) == (set() if hit else {"rlsmith_gain"}), gain
    for ahead, hit in ((-159, False), (-158, True), (158, True), (159, False)):
        recs = [record(s, rl=670, trl=670 - d) for s, d in
                zip((0, 1, 2), solved_by(ahead), strict=True)]  # fmt: skip
        assert missed(recs) == (set() if hit else {"rlsmith_minus_trl"}), ahead


def series(recs: list[dict], i: int, arm: str, key: str, value) -> None:
    s = recs[i]["arms"][arm]["steps"]
    s[key] = [value] * s["n"]


@pytest.mark.parametrize("i", [0, 1, 2])
def test_the_speed_bands_hold_in_every_session(i):
    """rlsmith's step is set to 40 s and its rollout to 20 s in one session, so
    each ratio is TRL's seconds over a round number."""
    for trl_s, hit in ((33.99, 0), (34.0, 1), (44.0, 1), (44.01, 0)):
        recs = study()
        series(recs, i, "rlsmith", "step_s", 40.0)
        series(recs, i, "trl", "step_s", trl_s)
        assert missed(recs) == (set() if hit else {"step_ratio"}), trl_s
    for trl_s, hit in ((22.99, 0), (23.0, 1), (29.0, 1), (29.01, 0)):
        recs = study()
        series(recs, i, "rlsmith", "rollout_s", 20.0)
        series(recs, i, "trl", "rollout_s", trl_s)
        # the same tokens a second in both arms: only the seconds differ
        series(recs, i, "rlsmith", "rollout_tokens", 20000)
        series(recs, i, "trl", "completion_tokens", trl_s * 1000)
        assert missed(recs) == (set() if hit else {"rollout_seconds_ratio"}), trl_s


def test_m4s_rollout_target_is_met_only_in_every_session():
    sc = scorer()
    recs = study()
    for i in range(3):
        series(recs, i, "rlsmith", "rollout_tokens", 51750)  # 2,250 a second: 1.5x
        s = sc.score(recs, PIN)
        met = i == 2
        assert s["m4_met"] == {"rollout": met, "step": False}
        assert s["items"]["m4_rollout_missed"]["hit"] is not met
    assert s["items"]["m4_rollout_missed"]["value"] == [1.5] * 3


def test_m4s_step_target_is_met_only_in_every_session():
    sc = scorer()
    recs = study()
    for i in range(3):
        series(recs, i, "rlsmith", "step_s", 40.0)
        series(recs, i, "trl", "step_s", 48.0)
        assert sc.score(recs, PIN)["m4_met"]["step"] is (i == 2)


def test_ratios_use_the_steps_both_arms_ran():
    sc = scorer()
    r = record(0, rl_steps=2, trl_steps=4)
    r["arms"]["rlsmith"]["steps"].update(
        step_s=[40.0, 60.0], rollout_s=[10.0, 30.0], rollout_tokens=[100, 300]
    )
    r["arms"]["trl"]["steps"].update(
        step_s=[50.0, 70.0, 999.0, 999.0],
        rollout_s=[20.0, 40.0, 999.0, 999.0],
        completion_tokens=[100, 200, 9, 9],
    )
    # sums over sums: not the mean of the steps' own ratios
    assert sc.ratios(r) == {
        "steps_compared": 2,
        "step": Fraction(120, 100),
        "rollout_s": Fraction(60, 40),
        "rollout_tok": Fraction(400, 40) / Fraction(300, 60),
    }
    r = record(0, rl_steps=4, trl_steps=2)
    assert sc.ratios(r)["steps_compared"] == 2


def test_each_remaining_item_can_miss_alone():
    for arm, name in (("rlsmith", "rlsmith_improved"), ("trl", "trl_improved")):
        for i in range(3):
            recs = study()
            recs[i]["arms"][arm]["eval"]["vs_base"]["verdict"] = "NO CLEAR CHANGE"
            assert missed(recs) == {name}
    for i in range(3):
        for trl_steps in (55, 54):  # as many steps is not more
            recs = study()
            recs[i] = record(i, trl_steps=trl_steps)
            assert missed(recs) == {"trl_runs_more_steps"}
        recs = study()
        b = recs[i]["base"]
        b["solved"] = "0" + b["solved"][1:-1] + "1"  # as many, not the same ones
        assert missed(recs) == {"evaluations_repeat"}
        for got in ({"base": True, "tuned": False}, {"base": True}, {}, None):
            recs = study()
            recs[i]["arms"]["rlsmith"]["inrun_equal"] = got
            assert missed(recs) == {"evaluations_repeat"}


def test_the_pooled_interval_is_paired_and_keeps_an_items_seeds_together():
    sc = scorer()
    recs = study(rl=670, trl=670)
    assert sc.pooled_interval(recs) == [0.0, 0.0]  # the same items: no noise
    for r in recs:  # rlsmith ahead on 60 items, behind on 30, in every seed
        r["arms"]["rlsmith"]["eval"]["solved"] = "1" * 60 + "0" * (N - 60)
        r["arms"]["trl"]["eval"]["solved"] = "0" * 60 + "1" * 30 + "0" * (N - 90)
    lo, hi = sc.pooled_interval(recs)
    mean = 30 / N
    # one item's difference has a variance of about 90/N; the seeds agree, so
    # three of them don't narrow it
    half = 1.96 * ((90 / N - mean**2) / N) ** 0.5
    assert lo == pytest.approx(mean - half, abs=0.002)
    assert hi == pytest.approx(mean + half, abs=0.002)


# -- the kernel's own record -----------------------------------------------------


def test_the_kernels_settings_are_the_ones_the_scorer_expects():
    sc, k = scorer(), kernel()
    cfg = k.SETTINGS["scored"]
    want = dict(sc.EXPECT)
    assert want["settings.minutes"] == cfg["minutes"] == sc.MINUTES
    assert want["settings.trl_budget_s"] == k.trl_budget_s(cfg)
    assert want["settings.eval_limit"] == cfg["eval_limit"]
    assert want["trl_version"] == k.TRL_VERSION
    assert cfg["trl_configs"] == (sc.TRL_CONFIG,)
    c = k.TRL_CONFIGS[sc.TRL_CONFIG]
    assert want["arms.trl.config.processes"] == c["procs"]
    assert want["arms.trl.config.args.per_device_batch"] == c["per_device"]
    assert {s: list(o) for s, o in k.ORDER.items()} == sc.ORDER
    assert tuple(k.ORDER) == sc.SEEDS and k.ARMS == sc.ARMS


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_kernels_record_has_what_the_scorer_reads(tmp_path, monkeypatch, seed):
    """A scored session with a fake shell. The stand-in's 20 items and short
    configs void it; the parts, the order, the seed, the steps and the series
    are the kernel's own, so none of those may be a reason."""
    sc = scorer()
    t = load_module("t_kaggle_h2h", ROOT / "tests" / "test_kaggle_h2h.py")
    k, rc, res, _, _ = t.run_kernel(monkeypatch, tmp_path, seed=seed)
    assert rc == 0
    assert sc.load(tmp_path) == res
    why = " | ".join(sc.void_reasons(res, k.SHA))
    assert "scored 20 items" in why  # the reasons are read
    for never in ("pinned", "order", "exit 0", "steps", "positive", "finish",
                  "mode '", "settings", "marks", "base model's items", "seed 0, not",
                  "rlsmith trained on"):  # fmt: skip
        assert never not in why, (never, why)
    assert sc.ratios(res)["steps_compared"] == 3


def test_load_reads_a_directory_a_bundle_or_the_record(tmp_path):
    sc = scorer()
    (tmp_path / "out").mkdir()
    assert sc.load(tmp_path) is None
    f = tmp_path / "out" / "final.result.json"
    f.write_text(json.dumps({"seed": 1}))
    (tmp_path / "out" / "eval_trl.result.json").write_text("{}")
    assert sc.load(tmp_path) == sc.load(f) == {"seed": 1}
    for name, want in (("out/final.result.json", {"seed": 1}), ("out/x.json", None)):
        b = tmp_path / "b.tar.gz"
        with tarfile.open(b, "w:gz") as t:
            info = tarfile.TarInfo(name)
            info.size = f.stat().st_size
            t.addfile(info, io.BytesIO(f.read_bytes()))
        assert sc.load(b) == want


def git(repo: Path, *a: str) -> str:
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "HOME": str(repo)}
    env |= {"GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    env |= {"PATH": os.environ["PATH"]}
    return subprocess.run(
        ["git", "-C", str(repo), *a],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    ).stdout.strip()


def test_main_scores_three_files_at_a_pin_that_holds_this_scorer(tmp_path, capsys):
    repo = tmp_path / "r"
    (repo / "bench").mkdir(parents=True)
    src = (ROOT / "bench" / "trl_h2h_summary.py").read_bytes()
    f = repo / "bench" / "trl_h2h_summary.py"
    f.write_bytes(src)
    git(repo, "init", "-q")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "pin")
    m = load_module("pinned_h2h", f)
    with pytest.raises(SystemExit, match="not pinned"):
        m.pin_sha()
    git(repo, "tag", m.PIN_TAG)
    head = git(repo, "rev-parse", "HEAD")
    assert m.pin_sha() == head
    paths = []
    for r in study():
        r["sha"] = head
        paths.append(tmp_path / f"{r['seed']}.json")
        paths[-1].write_text(json.dumps(r))
    assert m.main(["x", *map(str, paths)]) == 0
    assert json.loads(capsys.readouterr().out)["hits"] == 9
    assert m.main(["x", *map(str, paths[:2])]) == 2
    assert "<seed 0> <seed 1> <seed 2>" in capsys.readouterr().out
    f.write_bytes(src + b"# edited after the pin\n")
    with pytest.raises(SystemExit, match="does not hold this scorer"):
        m.pin_sha()


# -- the doc -----------------------------------------------------------------------


def test_the_constants_restate_the_doc():
    sc, d = scorer(), doc()
    for s in (
        f"`{sc.PIN_TAG}`",
        "| 1 | rlsmith improves | the verdict against the base model is "
        "**IMPROVED in all three sessions** |",
        "| 3 | TRL improves | the verdict against the base model is "
        "**IMPROVED in all three sessions** |",
        "the three-seed mean is between **+0.10 and +0.17**",
        "the three-seed mean is between **-0.04 and +0.04**",
        "TRL's seconds over rlsmith's are between **0.85 and 1.10 in every session**",
        "TRL's seconds over rlsmith's are between **1.15 and 1.45 in every session**",
        "**below 1.5 in at least one session**",
        "**TRL completes more steps than rlsmith in every session**",
        "3 x 1,319 = 3,957",
        "item 2 is 396 to 672 problems gained and item 4 is -158 to 158",
        "rollout at least 1.5x, step at least 1.2x",
        "40 minutes, the seed, 32 prompts of 8 completions, learning rate 3e-6",
        "an arm reached the 200-step cap",
    ):
        assert s in d, s
    assert (sc.GAIN_BAND, sc.DIFF_BAND) == (("0.10", "0.17"), ("-0.04", "0.04"))
    assert (sc.STEP_BAND, sc.ROLLOUT_S_BAND) == (("0.85", "1.10"), ("1.15", "1.45"))
    assert (sc.M4_ROLLOUT, sc.M4_STEP, sc.STEP_CAP) == ("1.5", "1.2", 200)
    assert sc.VERDICT == "IMPROVED" and 3 * sc.HELD_OUT == 3957
    rows = [x for x in (ROOT / "docs" / "trl_h2h_t4.md").read_text().splitlines()]
    assert [x.split("|")[1].strip() for x in rows if x[:3] in
            {f"| {i}" for i in range(1, 10)} and len(x) > 60] == [
        str(i) for i in range(1, sc.ITEMS + 1)
    ]  # fmt: skip


def test_the_doc_states_the_kernels_sessions():
    sc, k, d = scorer(), kernel(), doc()
    cfg = k.SETTINGS["scored"]
    worst = cfg["session_s"] + k.HARD_STOP_S
    assert (
        f"stops itself at {cfg['session_s']:,} s and a timer kills it 60 s later" in d
    )
    assert k.HARD_STOP_S == 60 and -(-worst * 100 // 3600) == 244
    assert "2.44 GPU hours each at most" in d and "7.32 h at most" in d
    assert f"`rlsmith train --minutes {cfg['minutes']}`" in d
    assert f"TRL {k.TRL_VERSION}:** {k.trl_budget_s(cfg):,} s" in d
    names = {"trl": "TRL", "rlsmith": "rlsmith"}
    for s in sc.SEEDS:
        a, b = (names[x] for x in k.ORDER[s])
        assert f"| {s} | {a} | {b} |" in d
    assert (k.slug_of("scored", 0), k.slug_of("scored", 2)) == (
        "rlsmith-h2h-seed0",
        "rlsmith-h2h-seed2",
    )
    assert "`rlsmith-h2h-seed0` to `rlsmith-h2h-seed2`" in d
    total = 180 + 80 + 2430 + 2430 + 2 * 90
    assert f"{total:,} s, 1.48 GPU hours a session, 4.5 for the three" in d
    assert -(-total * 100 // 3600) == 148 and -(-3 * total * 10 // 3600) == 45


def test_the_earlier_figures_the_doc_quotes():
    d = doc()
    r = json.loads((ROOT / "results" / "trl_h2h_rehearsal.json").read_text())
    x = scorer().ratios(r)
    for key, shown in (
        ("step", "0.98"),
        ("rollout_s", "1.33"),
        ("rollout_tok", "1.71"),
    ):
        assert int(x[key] * 100) == int(shown.replace(".", ""))  # rounded down
    assert "the rehearsal's ratio was 0.98 over four steps" in d
    assert (
        "the rehearsal's ratio was 1.33." in d
        and "the rehearsal's ratio was 1.71," in d
    )
    assert x["steps_compared"] == 4 and r["seed"] == 3
    rl, trl = (r["arms"][a]["steps"] for a in ("rlsmith", "trl"))
    longer = sum(rl["rollout_tokens"][:4]) / sum(trl["completion_tokens"][:4])
    assert f"{longer:.2f} times as long" in d
    assert (trl["n"], rl["n"]) == (5, 4) and "TRL ran 5 steps and rlsmith 4" in d
    after = trl["step_s"][1:]
    assert 39.8 <= min(after) and max(after) <= 41.0 and "took 39.8 to 41.0 s" in d
    assert r["rlsmith_minus_trl"]["diff"] == 0.02
    assert r["rlsmith_minus_trl"]["ci95"] == [-0.09, 0.13]
    assert "+0.02 (95% -0.09 to +0.13)" in d
    assert all(29 < s < 30 for s in trl["rollout_s"][1:])
    m = json.loads((ROOT / "results" / "math_t4_scored.json").read_text())
    m = m["examples"]["math"]
    s = m["steps"]["step_s"]
    assert (len(s), round(statistics.median(s), 1)) == (55, 41.4)
    assert (round(min(s), 1), max(s)) == (34.2, 48.0)
    assert "55 steps had a median of 41.4 s and ran from 34.2 to 48.0 s" in d
    assert "gained +0.137 (95% +0.109 to +0.166) in 55 steps on seed 0" in d
    assert int(m["summary"]["diff"] * 1000) == 137
    reserve = 1.5 * m["evals"][0]["seconds"] + 30
    assert round(reserve, -1) == 110 and "(about 110 s)" in d
    assert round(2400 / 40.5) == 59 and "about 59 steps, against the 55" in d
