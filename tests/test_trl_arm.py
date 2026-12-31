"""bench/trl_arm.py, the TRL arm of the head-to-head: the adapter between
an rlsmith Task and TRL's GRPOTrainer, its settings against rlsmith's own,
and the real TRL (the pinned version, from the dev dependency group) on a
tiny model on CPU, one process and two. What only a GPU can show is listed
in docs/trl_h2h_rehearsal_t4.md."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tomllib
from importlib import metadata
from pathlib import Path

import pytest

import rlsmith as rs
from rlsmith import _tiny, engine
from rlsmith._vendor.nanoserve.rl import rollout as vr
from rlsmith._vendor.nanoserve.rl import train as vtrain
from rlsmith.task import renderer
from rlsmith.trainer import TrainArgs

ROOT = Path(__file__).resolve().parents[1]

# Two torchrun processes on CPU hang on GitHub's hosted macOS runners: both
# workers print nothing and time out at 240 s (PR 15's CI runs 52921907555 and
# 52924253626; naming gloo's loopback interface did not help). They pass on a
# local Mac and on both ubuntu jobs, and the GPU sessions run on Linux, so the
# pair is skipped only on a hosted macOS runner.
HOSTED_MAC = pytest.mark.skipif(
    sys.platform == "darwin" and os.environ.get("GITHUB_ACTIONS") == "true",
    reason="two torchrun processes hang on hosted macOS runners (CI runs "
    "52921907555 and 52924253626); ubuntu runs them",
)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


arm = load_module("trl_arm", ROOT / "bench" / "trl_arm.py")
h2h = load_module("h2h_eval", ROOT / "bench" / "h2h_eval.py")


def args(*extra: str) -> argparse.Namespace:
    return arm.parser().parse_args(["task.py", "--out", "o", *extra])


# -- the pin -----------------------------------------------------------------


def test_the_trl_pin_is_one_version_everywhere():
    """The arm, the kernel's install line, the dev dependency and the
    installed package: one TRL version."""
    dev = tomllib.loads((ROOT / "pyproject.toml").read_text())["dependency-groups"]
    assert f"trl=={arm.TRL_VERSION}" in dev["dev"]
    assert metadata.version("trl") == arm.TRL_VERSION
    kernel = load_module("kaggle_h2h", ROOT / "scripts" / "kaggle_h2h.py")
    assert kernel.TRL_VERSION == arm.TRL_VERSION
    assert f"'trl=={arm.TRL_VERSION}'" in kernel.install_cmd("a" * 40)
    # rlsmith itself does not depend on TRL
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert not any("trl" in d for d in project["dependencies"])
    assert "trl" not in (ROOT / "src" / "rlsmith" / "cli.py").read_text()


def test_importing_the_arm_does_not_import_trl():
    code = (
        "import importlib.util, sys; "
        f"s = importlib.util.spec_from_file_location('a', {str(ROOT / 'bench' / 'trl_arm.py')!r}); "
        "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); "
        "sys.exit(int('trl' in sys.modules or 'torch' in sys.modules))"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


# -- the settings: rlsmith's value for every knob both tools have -------------


def test_the_arms_defaults_are_rlsmiths_defaults():
    a = args()
    d = TrainArgs(model="m", out=Path("o"))
    assert (a.prompts, a.group, a.lr) == (d.prompts, d.group, d.lr) == (32, 8, 3e-6)
    assert (a.temperature, a.clip) == (d.temperature, d.clip) == (1.0, 0.2)
    assert (a.max_steps, a.seed) == (d.steps, d.seed) == (200, 0)
    assert a.budget_s == 0.0 and a.per_device_batch == 8 and a.precision == "auto"


def test_grpo_kwargs_carry_rlsmiths_recipe():
    a = args("--seed", "2")
    kw = arm.grpo_kwargs(a, 512, 2, True)
    c = vtrain.Config()  # what rlsmith's trainer leaves at the vendored default
    assert kw["num_generations"] == a.group == 8
    assert kw["max_completion_length"] == 512
    assert kw["temperature"] == a.temperature and kw["top_p"] == c.top_p == 1.0
    assert kw["top_k"] == 0 and kw["repetition_penalty"] == 1.0
    assert kw["learning_rate"] == a.lr == 3e-6
    assert kw["lr_scheduler_type"] == "constant" and kw["warmup_steps"] == 0
    assert kw["weight_decay"] == c.weight_decay == 0.0
    assert kw["max_grad_norm"] == c.max_grad_norm == 1.0
    assert kw["beta"] == c.beta == 0.0 and kw["epsilon"] == a.clip == c.clip
    # Dr. GRPO's constant normalizer and no division by the group's std
    assert c.dr_norm and kw["loss_type"] == "dr_grpo"
    assert not c.std_norm and kw["scale_rewards"] == "none"
    assert kw["num_iterations"] == 1 and kw["max_steps"] == 200 and kw["seed"] == 2
    # 32 prompts x 8 completions per optimizer step, over two processes
    assert kw["per_device_train_batch_size"] * 2 * kw[
        "gradient_accumulation_steps"
    ] == (a.prompts * a.group)
    assert kw["gradient_accumulation_steps"] == 16
    assert (kw["fp16"], kw["bf16"], kw["use_cpu"]) == (True, False, False)
    assert kw["logging_steps"] == 1 and kw["save_strategy"] == "no"
    assert kw["report_to"] == "none"
    # the optimizer's betas are the ones the vendored trainer hard-codes
    src = (
        ROOT / "src" / "rlsmith" / "_vendor" / "nanoserve" / "rl" / "train.py"
    ).read_text()
    assert f"betas=({kw['adam_beta1']}, {kw['adam_beta2']})" in src
    assert (kw["adam_beta1"], kw["adam_beta2"]) == (0.9, 0.99)


def test_trl_accepts_the_settings_and_they_differ_from_its_defaults_where_said():
    from trl import GRPOConfig

    kw = arm.grpo_kwargs(args(), 512, 1, False)
    cfg = GRPOConfig(output_dir="unused", **kw)
    for k, v in kw.items():
        if k == "report_to":
            continue  # normalised to a list
        assert getattr(cfg, k) == v, k
    assert cfg.steps_per_generation == cfg.gradient_accumulation_steps == 32
    assert cfg.generation_batch_size == 32 * 8  # one rollout per optimizer step
    assert not cfg.use_vllm and not cfg.use_transformers_continuous_batching
    # TRL's own defaults for the knobs the arm moves to rlsmith's values
    d = GRPOConfig(output_dir="unused", use_cpu=True, bf16=False)
    assert (d.learning_rate, d.adam_beta2) == (1e-6, 0.999)
    assert d.loss_type == "dapo" and d.scale_rewards == "group"
    assert str(d.lr_scheduler_type).endswith("linear") or (
        getattr(d.lr_scheduler_type, "value", "") == "linear"
    )
    # and the ones that already agree
    assert (d.num_generations, d.max_completion_length) == (8, 512)
    assert (d.temperature, d.top_p, d.epsilon, d.beta) == (1.0, 1.0, 0.2, 0.0)
    assert (d.max_grad_norm, d.weight_decay) == (1.0, 0.0)
    assert d.per_device_train_batch_size == args().per_device_batch == 8


@pytest.mark.parametrize(
    ("procs", "per_device", "want"), [(2, 8, 16), (2, 4, 32), (1, 8, 32), (1, 4, 64)]
)
def test_one_optimizer_step_is_one_rollout_of_256(procs, per_device, want):
    assert arm.grad_accum(32, 8, procs, per_device) == want
    assert want * procs * per_device == 256


def test_grad_accum_refuses_a_batch_that_does_not_divide():
    with pytest.raises(ValueError, match="whole number"):
        arm.grad_accum(32, 8, 2, 12)
    with pytest.raises(ValueError, match="whole number"):
        arm.grad_accum(32, 8, 0, 8)
    with pytest.raises(ValueError, match="whole number"):
        arm.grad_accum(32, 8, 2, 0)
    # 3 prompts x 8 over 2 processes: 12 completions each would split a group
    with pytest.raises(ValueError, match="split a group"):
        arm.grad_accum(3, 8, 2, 4)
    assert arm.grad_accum(4, 8, 2, 4) == 4


def test_precision_is_fp16_on_a_gpu_and_fp32_on_cpu():
    assert arm.precision_flags("auto", True) == {"fp16": True, "bf16": False}
    assert arm.precision_flags("auto", False) == {"fp16": False, "bf16": False}
    assert arm.precision_flags("bf16", True) == {"fp16": False, "bf16": True}
    assert arm.precision_flags("fp32", True) == {"fp16": False, "bf16": False}
    assert arm.precision_flags("fp16", False) == {"fp16": True, "bf16": False}
    with pytest.raises(ValueError):
        arm.precision_flags("fp8", True)


# -- the budget ---------------------------------------------------------------


def test_the_budget_stop_is_rlsmiths_rule_without_the_reserve():
    # after 3 steps in 90 s (30 s each): one more would end at 120 s
    assert not arm.budget_stop(90.0, 3, 120.0)
    assert arm.budget_stop(90.0, 3, 119.9)
    assert not arm.budget_stop(90.0, 3, 0.0)  # no budget: the step cap only
    assert not arm.budget_stop(0.0, 0, 10.0)
    # the same expression rlsmith's trainer evaluates, with its reserve
    src = (ROOT / "src" / "rlsmith" / "trainer.py").read_text()
    assert 'if rec["wall_s"] + mean_step + reserve > budget:' in src
    assert 'mean_step = rec["wall_s"] / (s + 1)' in src


# -- the task behind TRL's signatures ------------------------------------------

STOPS = ("\nQuestion:", "\n\nQuestion")


def toy_task(n: int = 8, stop=STOPS) -> rs.Task:
    return rs.Task(
        name="toy",
        data={
            "train": [{"q": f"q{i}", "want": "a"} for i in range(n)],
            "heldout": [{"q": f"h{i}", "want": "a"} for i in range(4)],
        },
        prompt=lambda r: f"Question: {r['q']}\nAnswer:",
        reward=lambda text, row: text.count(row["want"]) / max(1, len(text)),
        stop=stop,
        max_tokens=8,
    )


def ids_of(text: str) -> list[int]:
    return list(text.encode())


def test_the_reward_sees_the_text_rlsmiths_reward_would_see():
    tok = _tiny.ByteTokenizer()
    eos = tok.eos_token_id
    cases = [
        "aab",  # no stop, no EOS
        "aa\nQuestion: next\nAnswer: aaaa",  # a stop: the rest is cut
        "a\n\nQuestion: b",  # the earlier of two stops
        "",
    ]
    for text in cases:
        for tail in ([], [eos], [eos, *ids_of("aaa")]):
            ids = ids_of(text) + tail
            got, kept = arm.reward_text(ids, tok, eos, STOPS)
            # the vendored engine's cut, then the vendored trainer's decode
            want_ids = vr.cut_at_stop(ids, vr._decoder(tok), eos, STOPS)
            assert got == tok.decode(want_ids, skip_special_tokens=True)
            assert kept == len(want_ids)
            assert "Question" not in got and "aaa\n" not in got
    assert arm.reward_text(ids_of("aa\nQuestion: a"), tok, eos, STOPS) == ("aa", 2)
    assert arm.reward_text(ids_of("aa\nQuestion: a"), tok, eos, ()) == (
        "aa\nQuestion: a",
        14,
    )
    # EOS is kept as a token (the policy learns to stop) and not as text
    assert arm.reward_text([*ids_of("ab"), eos, 97], tok, eos, STOPS) == ("ab", 3)


def test_the_reward_adapter_scores_each_completion_against_its_own_row():
    task = toy_task()
    tok = _tiny.ByteTokenizer()
    data, rows = arm.dataset_rows(task, renderer(tok))
    rows = {k: dict(r) for k, r in rows.items()}
    rows[data[1]["row_key"]]["want"] = "b"  # row 1 wants something else
    stats: dict = {}
    f = arm.reward_adapter(task, rows, tok, stats)
    assert f.__name__ == arm.REWARD_NAME == "task_reward"
    comps = ["aa", "ab\nQuestion: bbbb", "bb"]
    got = f(
        prompts=["p"] * 3,
        completions=["ignored: the tokens are scored"] * 3,
        completion_ids=[ids_of(c) for c in comps],
        row_key=[data[0]["row_key"], data[1]["row_key"], data[1]["row_key"]],
        trainer_state=None,
        log_extra=None,
        log_metric=None,
    )
    assert got == [1.0, 0.5, 1.0]  # "aa" for a; "ab" (cut) and "bb" for b
    assert all(isinstance(x, float) for x in got)
    assert stats == {"completions": 3, "tokens": 21, "kept_tokens": 6, "stop_cuts": 1}
    f(completions=["x"], completion_ids=[ids_of("a")], row_key=[data[0]["row_key"]])
    assert stats["completions"] == 4 and stats["tokens"] == 22
    # without the stats dict it still scores
    g = arm.reward_adapter(task, rows, tok)
    assert g(completion_ids=[ids_of("a")], row_key=[data[0]["row_key"]]) == [1.0]
    with pytest.raises(ValueError, match="row_key"):
        f(completions=["x"], completion_ids=[ids_of("a")])
    with pytest.raises(ValueError, match="completion_ids"):
        f(completions=["x"], row_key=[data[0]["row_key"]])
    with pytest.raises(ValueError):  # one key per completion
        f(completion_ids=[ids_of("a"), ids_of("b")], row_key=[data[0]["row_key"]])


def test_the_dataset_is_the_training_split_as_rlsmith_renders_it():
    task = toy_task()
    tok = _tiny.ByteTokenizer()
    data, rows = arm.dataset_rows(task, renderer(tok))
    items = task.items("train", renderer(tok))
    assert [d["prompt"] for d in data] == [i.prompt for i in items]
    assert [d["row_key"] for d in data] == [i.key for i in items]
    assert all(set(d) == {"prompt", "row_key"} for d in data)
    assert rows == {i.key: i.row for i in items} and len(rows) == 8
    held = {i.key for i in task.items("heldout", renderer(tok))}
    assert not held & set(rows)  # no held-out row is trained on
    empty = toy_task()
    empty.data = {"train": [], "heldout": [{"q": "h", "want": "a"}]}
    with pytest.raises(ValueError):
        arm.dataset_rows(empty, renderer(tok))


def test_a_step_row_reads_trls_log_of_the_step():
    logs = {
        "reward": 0.25,
        "completions/mean_length": 100.5,
        "completions/clipped_ratio": 0.5,
        "frac_reward_zero_std": 0.75,
        "loss": 0.01,
        "grad_norm": 0.3,
        "learning_rate": 3e-6,
        "step_time": 11.0,
        "num_tokens": 9000.0,
    }
    row = arm.step_row(4, 60.0, 12.0, 8.0, 256, logs)
    assert row == {
        "step": 4,
        "wall_s": 60.0,
        "step_s": 12.0,
        "rollout_s": 8.0,
        "reward_mean": 0.25,
        "completion_len_mean": 100.5,
        "completion_tokens": 25728,  # 100.5 x 256
        "tok_per_s": 3216.0,
        "completions": 256,
        "clipped_ratio": 0.5,
        "frac_reward_zero_std": 0.75,
        "loss": 0.01,
        "grad_norm": 0.3,
        "learning_rate": 3e-6,
        "trl_step_time": 11.0,
        "trl_num_tokens": 9000.0,
    }
    bare = arm.step_row(0, 1.0, 1.0, 0.0, 8, {"reward": 0.0})
    assert bare["completion_tokens"] is None and bare["tok_per_s"] is None
    assert arm.step_row(0, 1.0, 1.0, 0.0, 8, logs)["tok_per_s"] is None


# -- the real TRL on CPU --------------------------------------------------------

TASK = """
import rlsmith as rs


def lower_share(text, row):
    return sum(c.islower() and c.isascii() for c in text) / max(1, len(text))


task = rs.Task(
    name="lower",
    data={
        "train": [{"q": f"q{i}"} for i in range(16)],
        "heldout": [{"q": f"h{i}"} for i in range(12)],
    },
    prompt=lambda r: "Question: " + r["q"] + "\\nAnswer:",
    reward=lower_share,
    metric=lambda c, r: 1.0 if lower_share(c, r) >= 0.25 else 0.0,
    # a random model writes one of these within a few tokens
    stop=tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"),
    max_tokens=12,
)
"""
STOPS_TINY = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")


def byte_chars() -> dict[int, str]:
    """The character the byte-level tokenizer writes each byte as (GPT-2's
    table: printable bytes as themselves, the rest moved past 255)."""
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rest = [b for b in range(256) if b not in keep]
    return {
        **{b: chr(b) for b in keep},
        **{b: chr(256 + i) for i, b in enumerate(rest)},
    }


def tiny_hf_model(d: Path) -> Path:
    """rlsmith's tiny random model as a Hugging Face directory that
    AutoModelForCausalLM and AutoTokenizer load: its weights, and a byte-level
    tokenizer with the tiny model's ids (bytes 0..255, EOS 256, pad 257)."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {ch: b for b, ch in byte_chars().items()}
    assert set(vocab) == set(pre_tokenizers.ByteLevel.alphabet())
    vocab["<|endoftext|>"], vocab["<|pad|>"] = 256, 257
    tk = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tk, eos_token="<|endoftext|>", pad_token="<|pad|>"
    )
    _tiny.tiny_model(0).save_pretrained(d)
    tok.save_pretrained(d)
    return d


def run_arm(*argv: str, procs: int = 1, timeout: int = 600, env_extra=None):
    """The arm as the kernel launches it: its own process(es), CPU only."""
    script = str(ROOT / "bench" / "trl_arm.py")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1")
    env.update(env_extra or {})
    return subprocess.run(
        [sys.executable, "-B", *arm.launcher(procs), script, *argv, "--cpu"],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    d = tmp_path_factory.mktemp("trlarm")
    (d / "task.py").write_text(TASK)
    return {"dir": d, "task": str(d / "task.py"), "model": str(tiny_hf_model(d / "m"))}


SMALL = ["--prompts", "4", "--group", "4", "--per-device-batch", "4", "--lr", "3e-3"]


@pytest.fixture(scope="module")
def trained(world):
    out = world["dir"] / "run"
    r = run_arm(
        world["task"], "--model", world["model"], "--out", str(out), *SMALL,
        "--max-steps", "3", "--seed", "1",
    )  # fmt: skip
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    return out, r


def test_trl_trains_the_task_and_the_arm_records_every_step(world, trained):
    out, r = trained
    steps = read_jsonl(out / "steps.jsonl")
    assert [s["step"] for s in steps] == [0, 1, 2]
    wall = 0.0
    for s in steps:
        assert s["completions"] == 16 and s["rank0_completions"] == 16
        assert 0.0 <= s["reward_mean"] <= 1.0
        assert 0 < s["completion_len_mean"] <= 12
        assert s["completion_tokens"] == round(s["completion_len_mean"] * 16)
        # the stop cut can only shorten what TRL generated
        assert s["rank0_kept_tokens"] <= s["rank0_tokens"] == s["completion_tokens"]
        assert 0 < s["rollout_s"] < s["step_s"] and s["wall_s"] > wall
        assert s["tok_per_s"] == s["completion_tokens"] / s["rollout_s"]
        assert s["learning_rate"] == 3e-3  # constant: no decay
        assert s["loss"] is not None and s["trl_step_time"] > 0
        wall = s["wall_s"]
    assert abs(sum(s["step_s"] for s in steps) - steps[-1]["wall_s"]) < 1e-6
    mine = read_jsonl(out / "rank0.jsonl")
    assert [m["step"] for m in mine] == [0, 1, 2]
    assert [m["rollout_s"] for m in mine] == [s["rollout_s"] for s in steps]
    summary = json.loads((out / "summary.json").read_text())
    # the optimizer TRL built: rlsmith's AdamW settings, in every group
    assert summary.pop("optimizer") == {
        "class": "AdamW",
        "lr": [3e-3],
        "betas": [[0.9, 0.99]],
        "weight_decay": [0.0],
        "eps": [1e-8],
    }
    assert summary == {
        "steps": 3,
        "train_wall_s": steps[-1]["wall_s"],
        "stopped": "max_steps",
        "budget_s": 0.0,
        "processes": 1,
        "saved": True,
    }
    assert "saved" in r.stdout and "step 2 reward" in r.stdout


def test_the_arm_records_what_it_ran(world, trained):
    out, _ = trained
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["tool"] == "trl" and cfg["versions"]["trl"] == arm.TRL_VERSION
    assert cfg["versions"]["torch"] == metadata.version("torch")
    assert cfg["versions"]["transformers"] == metadata.version("transformers")
    assert cfg["task"] == "lower" and cfg["model"] == world["model"]
    assert cfg["processes"] == 1 and cfg["device"] == "cpu"
    assert cfg["model_dtype"] == "float32" and cfg["train_items"] == 16
    assert cfg["prompt_tokens_equal"] is True
    assert cfg["completions_per_step"] == cfg["generation_batch_size"] == 16
    assert cfg["steps_per_generation"] == cfg["grpo"]["gradient_accumulation_steps"]
    assert cfg["grpo"]["gradient_accumulation_steps"] == 4
    assert cfg["grpo"]["loss_type"] == "dr_grpo" and cfg["grpo"]["seed"] == 1
    assert cfg["args"]["seed"] == 1 and cfg["args"]["max_steps"] == 3
    gen = cfg["generation"]
    assert gen["do_sample"] is True and gen["max_new_tokens"] == 12
    assert gen["temperature"] == 1.0 and gen["top_p"] == 1.0
    # the task's stop texts reach `generate`, and EOS is the pad token
    assert cfg["stops"] == STOPS_TINY and cfg["stop_strings_passed"] is True
    assert gen["stop_strings"] == STOPS_TINY
    assert gen["pad_token_id"] == 256 and gen["eos_token_id"] == [256]
    assert cfg["grpo"]["generation_kwargs"] == {"stop_strings": STOPS_TINY}
    assert cfg["args"]["no_stop"] is False


def test_the_reward_never_sees_a_special_token(world):
    """rlsmith's reward gets text decoded without special tokens; a pad or
    control token TRL sampled mid-completion must not reach the reward."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(world["model"])
    assert tok.decode([97, 257, 98], skip_special_tokens=False) == "a<|pad|>b"
    assert arm.reward_text([97, 257, 98], tok, 256, ()) == ("ab", 3)
    # the cut keeps EOS (inclusive, as the vendored cut_at_stop does) and
    # nothing after it
    assert arm.reward_text([97, 257, 98, 256, 99], tok, 256, ()) == ("ab", 4)


BOS_TASK = TASK.replace('"Question: " + r["q"]', '"<|endoftext|>Question: " + r["q"]')


def test_the_arm_refuses_prompts_trl_tokenizes_differently(world, tmp_path):
    """A tokenizer that adds a BOS: rlsmith's engine lets it, TRL does not
    when the prompt text already starts with one. The arms would train on
    different prompt tokens, so the arm stops before the first step."""
    from tokenizers import processors
    from transformers import AutoTokenizer

    assert BOS_TASK != TASK
    (tmp_path / "task.py").write_text(BOS_TASK)
    m = tiny_hf_model(tmp_path / "m")
    tok = AutoTokenizer.from_pretrained(str(m))
    tok.bos_token = "<|endoftext|>"
    tok.backend_tokenizer.post_processor = processors.TemplateProcessing(
        single="<|endoftext|> $A", special_tokens=[("<|endoftext|>", 256)]
    )
    tok.save_pretrained(str(m))
    again = AutoTokenizer.from_pretrained(str(m))
    assert again("<|endoftext|>Q")["input_ids"] == [256, 256, 81]
    out = tmp_path / "run"
    r = run_arm(
        str(tmp_path / "task.py"), "--model", str(m), "--out", str(out), *SMALL,
        "--max-steps", "1",
    )  # fmt: skip
    assert r.returncode != 0
    assert "TRL tokenizes the task's prompts differently" in r.stderr
    assert not (out / "steps.jsonl").exists() and not (out / "model").exists()


def test_the_saved_model_is_the_trained_one_and_rlsmith_scores_it(world, trained):
    """TRL's saved model loads in rlsmith's engine, differs from the base
    model, and the shared evaluation scores both on the same items."""
    import torch
    from transformers import AutoModelForCausalLM

    out, _ = trained
    base = AutoModelForCausalLM.from_pretrained(world["model"])
    tuned = AutoModelForCausalLM.from_pretrained(str(out / "model"))
    moved = [
        k
        for (k, a), (_, b) in zip(
            base.state_dict().items(), tuned.state_dict().items(), strict=True
        )
        if not torch.equal(a, b)
    ]
    assert moved, "TRL's saved weights are the base model's"
    d = world["dir"]
    common = ["score", world["task"], "--devices", "cpu"]
    assert h2h.main([*common, "--model", world["model"], "--name", "base",
                     "--out", str(d / "base.eval.json")]) == 0  # fmt: skip
    assert h2h.main([*common, "--model", str(out / "model"), "--name", "trl",
                     "--out", str(d / "trl.eval.json"),
                     "--against", str(d / "base.eval.json")]) == 0  # fmt: skip
    b = json.loads((d / "base.eval.json").read_text())
    t = json.loads((d / "trl.eval.json").read_text())
    assert b["keys"] == t["keys"] and len(b["keys"]) == 12
    assert b["name"] == "base" and t["name"] == "trl"
    assert b["solved_count"] == sum(b["solved"]) and "vs_base" not in b
    v = t["vs_base"]
    assert v["n"] == 12 and v["base"] == b["summary"]["accuracy"]
    assert v["tuned"] == t["summary"]["accuracy"]
    assert abs(v["diff"] - (v["tuned"] - v["base"])) < 1e-12
    assert v["ci95"][0] <= v["diff"] <= v["ci95"][1]
    # the verdict is tuned minus base: against a base record that solved
    # everything (or nothing, if TRL's model solved everything)
    all_or_none = int(t["summary"]["accuracy"] < 1.0)
    crafted = dict(b, solved=[all_or_none] * 12, name="base")
    (d / "crafted.eval.json").write_text(json.dumps(crafted))
    assert h2h.main([*common, "--model", str(out / "model"), "--name", "trl",
                     "--out", str(d / "trl2.eval.json"),
                     "--against", str(d / "crafted.eval.json")]) == 0  # fmt: skip
    v2 = json.loads((d / "trl2.eval.json").read_text())["vs_base"]
    assert v2["base"] == float(all_or_none) and v2["tuned"] == v["tuned"]
    assert v2["diff"] == pytest.approx(v["tuned"] - all_or_none) and v2["diff"] != 0
    # --model wins over the task's own model, as in rlsmith's cli
    named = world["dir"] / "named_task.py"
    named.write_text(TASK.replace('name="lower",', 'name="lower",\n    model="tiny",'))
    assert 'model="tiny"' in named.read_text()
    assert h2h.main(["score", str(named), "--devices", "cpu", "--model",
                     str(out / "model"), "--name", "trl",
                     "--out", str(d / "named.eval.json")]) == 0  # fmt: skip
    nm = json.loads((d / "named.eval.json").read_text())
    assert nm["model"] == str(out / "model") and nm["solved"] == t["solved"]
    # --limit: the first items only, in the same order
    assert h2h.main([*common, "--model", world["model"], "--name", "base",
                     "--limit", "5", "--out", str(d / "base5.eval.json")]) == 0  # fmt: skip
    b5 = json.loads((d / "base5.eval.json").read_text())
    assert b5["keys"] == b["keys"][:5] and b5["solved"] == b["solved"][:5]
    assert b5["summary"]["n"] == 5 and b5["model"] == world["model"]
    assert t["model"] == str(out / "model")
    # the second run of the same model is the same record: greedy
    assert h2h.main([*common, "--model", world["model"], "--name", "base",
                     "--out", str(d / "base2.eval.json")]) == 0  # fmt: skip
    b2 = json.loads((d / "base2.eval.json").read_text())
    assert b2["solved"] == b["solved"] and b2["completions"] == b["completions"]


@pytest.fixture(scope="module")
def unstopped(world):
    """TRL as shipped (no stop texts), stopped by a budget it has used up
    after its first step."""
    out = world["dir"] / "run_budget"
    r = run_arm(
        world["task"], "--model", world["model"], "--out", str(out), *SMALL,
        "--max-steps", "50", "--budget-s", "0.001", "--no-stop",
    )  # fmt: skip
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    return out


def test_the_budget_stops_trl_before_its_step_cap(world, unstopped):
    out = unstopped
    summary = json.loads((out / "summary.json").read_text())
    # the first step is always taken; the rule stops it there
    assert summary["steps"] == 1 and summary["stopped"] == "budget"
    assert summary["budget_s"] == 0.001
    assert len(read_jsonl(out / "steps.jsonl")) == 1
    assert (out / "model" / "config.json").exists()
    # a second run into the same directory is refused before any work
    again = [world["task"], "--model", world["model"], "--out", str(out), *SMALL]
    with pytest.raises(SystemExit, match="already holds a run"):
        arm.main([*again, "--max-steps", "1", "--cpu"])
    assert len(read_jsonl(out / "steps.jsonl")) == 1


def test_the_stop_texts_end_trls_completions_where_rlsmiths_end(trained, unstopped):
    """With the tokenizer handed to `generate`, a completion ends at the
    task's stop text; as shipped, TRL writes on to the length limit."""
    out, _ = trained
    with_stop = read_jsonl(out / "steps.jsonl")
    without = read_jsonl(unstopped / "steps.jsonl")
    cfg = json.loads((unstopped / "config.json").read_text())
    assert cfg["stop_strings_passed"] is False and cfg["args"]["no_stop"] is True
    assert cfg["generation"]["stop_strings"] is None
    assert "generation_kwargs" not in cfg["grpo"]
    assert cfg["generation"]["pad_token_id"] == 257  # the tokenizer's own
    # 16 completions of at most 12 tokens a step
    for s in with_stop:
        assert s["rank0_stop_cut_frac"] > 0.25  # most rows meet a stop text
        assert s["completion_len_mean"] < 9 and s["clipped_ratio"] < 0.75
        # the stop text itself, and the EOS fill after it, are not kept
        assert s["rank0_kept_tokens"] < s["rank0_tokens"]
    for s in without:
        assert s["completion_len_mean"] > 9 and s["clipped_ratio"] > 0.75
        # the reward still sees the cut text, as rlsmith's reward would
        assert s["rank0_stop_cut_frac"] > 0.25
        assert s["rank0_kept_tokens"] < s["rank0_tokens"]
    assert max(s["completion_len_mean"] for s in with_stop) < min(
        s["completion_len_mean"] for s in without
    )


def test_stop_kwargs_and_the_launcher():
    assert arm.stop_kwargs(("a", "bc"), False) == {
        "generation_kwargs": {"stop_strings": ["a", "bc"]}
    }
    assert arm.stop_kwargs(("a", ""), False) == {
        "generation_kwargs": {"stop_strings": ["a"]}
    }
    assert arm.stop_kwargs(("a",), True) == {}  # --no-stop
    assert arm.stop_kwargs((), False) == {} and arm.stop_kwargs(("",), False) == {}
    assert arm.launcher(1) == [] and arm.launcher(0) == []
    assert arm.launcher(2) == [
        "-m", "torch.distributed.run", "--local_addr", "127.0.0.1",
        "--nproc_per_node", "2",
    ]  # fmt: skip
    assert arm.launcher(4)[-1] == "4"
    # the kernel launches the arm with exactly these arguments
    kernel = load_module("kaggle_h2h", ROOT / "scripts" / "kaggle_h2h.py")
    cmd = kernel.trl_cmd(kernel.SETTINGS["scored"], "ddp2-b8", 0, "/r", "task_math")
    assert cmd.startswith(
        f"{kernel.VENV}/bin/python {' '.join(arm.launcher(2))} {kernel.SRC}/bench/"
    )
    one = kernel.trl_cmd(kernel.SETTINGS["scored"], "gpu1-b8", 0, "/r", "task_math")
    assert f"/bin/python {kernel.SRC}/bench/trl_arm.py" in one


def test_stopping_generate_hands_generate_the_tokenizer():
    class Model:
        def generate(self, *a, **kw):
            return a, kw

    m, tok = Model(), object()
    arm.stopping_generate(m, tok)
    assert m.generate(1, x=2) == ((1,), {"x": 2, "tokenizer": tok})
    assert Model().generate(1) == ((1,), {})  # other models are untouched


@HOSTED_MAC
def test_two_processes_split_the_step_and_stop_together(world):
    """The launch `trl grpo` uses for two GPUs (torchrun, one process each),
    on CPU: each process generates half of every step's completions, the
    log covers both, and process 0's budget stop reaches the other."""
    out = world["dir"] / "run_ddp"
    r = run_arm(
        world["task"], "--model", world["model"], "--out", str(out),
        "--prompts", "4", "--group", "4", "--per-device-batch", "4",
        "--max-steps", "50", "--budget-s", "0.001", procs=2, timeout=240,
    )  # fmt: skip
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["processes"] == 2 and cfg["completions_per_step"] == 16
    assert cfg["grpo"]["gradient_accumulation_steps"] == 2  # 16 / (2 x 4)
    steps = read_jsonl(out / "steps.jsonl")
    assert len(steps) == 1 and steps[0]["completions"] == 16
    assert steps[0]["rank0_completions"] == 8  # the other half is process 1's
    assert cfg["stop_strings_passed"] is True  # through the DDP wrapper too
    assert steps[0]["completion_len_mean"] < 9
    for rank in (0, 1):
        assert [m["step"] for m in read_jsonl(out / f"rank{rank}.jsonl")] == [0]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["steps"] == 1 and summary["stopped"] == "budget"
    assert summary["processes"] == 2 and (out / "model" / "config.json").exists()


# process 1's clock runs 10^9 times fast: by its own clock the budget is spent
# after the first step, by process 0's it never is
SLOW_RANK1 = """
import os, time
if os.environ.get("LOCAL_RANK") == "1":
    _real = time.perf_counter
    time.perf_counter = lambda: _real() * 1e9
"""


@HOSTED_MAC
def test_two_processes_whose_clocks_disagree_both_follow_process_0(world, tmp_path):
    """The budget stop at its call site, in a real run: process 1 thinks its
    budget is spent after the first step and process 0 does not. Both must
    keep training on process 0's word. A process that stopped on its own
    clock would leave the other waiting in the next step's collective until
    the time limit."""
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(SLOW_RANK1)
    out = world["dir"] / "run_skew"
    r = run_arm(
        world["task"], "--model", world["model"], "--out", str(out),
        "--prompts", "4", "--group", "4", "--per-device-batch", "4",
        "--max-steps", "3", "--budget-s", "1000000", procs=2, timeout=240,
        env_extra={"PYTHONPATH": str(site)},
    )  # fmt: skip
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    rank1 = read_jsonl(out / "rank1.jsonl")
    assert [m["step"] for m in rank1] == [0, 1, 2]
    # process 1's own clock said stop: its wall time is past the budget
    assert rank1[0]["wall_s"] > 1000000
    assert [m["step"] for m in read_jsonl(out / "rank0.jsonl")] == [0, 1, 2]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["steps"] == 3 and summary["stopped"] == "max_steps"


FLAG = """
import importlib.util, json, sys
import torch.distributed as dist

spec = importlib.util.spec_from_file_location("trl_arm", sys.argv[1])
arm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(arm)
alone = [arm._from_rank0(True, "cpu"), arm._from_rank0(False, "cpu")]
dist.init_process_group("gloo")
rank = dist.get_rank()
mine = [arm._from_rank0(rank == 0, "cpu"), arm._from_rank0(rank != 0, "cpu")]
with open(sys.argv[2] + f"/flags{rank}.json", "w") as f:
    json.dump({"alone": alone, "in_group": mine}, f)
"""


@HOSTED_MAC
def test_process_0s_stop_decision_reaches_every_process(tmp_path):
    """Each process asks its own clock whether the budget is spent; they
    must all act on process 0's answer, or one stops a step early and the
    other waits for it. Before the group exists the flag is the caller's."""
    script = tmp_path / "flag.py"
    script.write_text(FLAG)
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    r = subprocess.run(
        [sys.executable, "-B", *arm.launcher(2), str(script),
         str(ROOT / "bench" / "trl_arm.py"), str(tmp_path)],
        capture_output=True, text=True, timeout=240, env=env,
    )  # fmt: skip
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    for rank in (0, 1):  # rank 1 said False, then True: it gets rank 0's
        got = json.loads((tmp_path / f"flags{rank}.json").read_text())
        assert got == {"alone": [True, False], "in_group": [True, False]}, rank


def test_the_shared_evaluation_compares_two_records_on_the_same_items(tmp_path):
    def rec(name, solved):
        return {
            "step": 0,
            "name": name,
            "keys": [f"k{i}" for i in range(len(solved))],
            "solved": solved,
            "metric": [float(x) for x in solved],
            "reward": [float(x) for x in solved],
            "lengths": [3] * len(solved),
            "truncated": [0] * len(solved),
            "seconds": 1.0,
            "completions": [""] * len(solved),
            "kept": -1,
        }

    a = tmp_path / "trl.eval.json"
    b = tmp_path / "rlsmith.eval.json"
    a.write_text(json.dumps(rec("trl", [1, 0, 0, 0])))
    b.write_text(json.dumps(rec("rlsmith", [1, 1, 1, 0])))
    assert h2h.main(["compare", str(a), str(b), "--out", str(tmp_path / "p.json")]) == 0
    p = json.loads((tmp_path / "p.json").read_text())
    assert (p["a"], p["b"]) == ("trl", "rlsmith")
    assert p["diff"] == 0.5 and p["n"] == 4  # second minus first
    assert p["ci95"][0] <= 0.5 <= p["ci95"][1]
    # records on different items are refused, not compared
    other = rec("rlsmith", [1, 1, 1, 0])
    other["keys"][0] = "another"
    b.write_text(json.dumps(other))
    with pytest.raises(ValueError, match="different items"):
        h2h.main(["compare", str(a), str(b), "--out", str(tmp_path / "q.json")])
    assert not (tmp_path / "q.json").exists()


def test_the_tiny_tokenizer_agrees_with_rlsmiths_byte_tokenizer(world):
    """The CPU fixture is a fair stand-in: the Hugging Face tokenizer the
    arm loads gives rlsmith's tiny tokenizer's ids."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(world["model"])
    ours = _tiny.ByteTokenizer()
    for text in ("Question: q1\nAnswer:", "a b\n\nc", "é"):
        assert engine.encode(tok, [text]) == engine.encode(ours, [text])
    assert (tok.eos_token_id, tok.pad_token_id) == (256, 257)


# -- guards Verifier 1's mutants on PR 15 found untested -----------------------


def test_the_arm_refuses_another_trl_version(monkeypatch):
    """The arm's own check, before any work (the kernel checks the install)."""
    import trl

    monkeypatch.setattr(trl, "__version__", "1.20.0")
    with pytest.raises(SystemExit, match="trl 1.20.0 is installed, not the 1.21.0"):
        arm.run(argparse.Namespace())


class _Loaded(Exception):
    pass


def _score_args(task: str, **kw) -> argparse.Namespace:
    a = dict(model=None, name="base", out="unused", limit=0, against=None)
    a.update(seed=0, devices="auto", task=task)
    a.update(kw)
    return argparse.Namespace(**a)


def test_the_evaluator_loads_the_tasks_model_as_an_engine_only_load(
    world, monkeypatch, tmp_path
):
    """With no --model it scores the task's own model, as `rlsmith eval`
    does, and loads no trainable policy copy."""
    from rlsmith import engine

    named = tmp_path / "named.py"
    named.write_text(
        TASK.replace('name="lower",', 'name="lower",\n    model="own/model",')
    )
    seen = {}

    def load(model, plan, seed=0, policy=True):
        seen.update(model=model, seed=seed, policy=policy)
        raise _Loaded

    monkeypatch.setattr(engine, "load", load)
    with pytest.raises(_Loaded):
        h2h.score(_score_args(str(named), seed=4))
    assert seen == {"model": "own/model", "seed": 4, "policy": False}
    with pytest.raises(_Loaded):
        h2h.score(_score_args(str(named), model=world["model"]))
    assert seen["model"] == world["model"]


def test_the_evaluator_refuses_a_task_with_no_held_out_rows(world, monkeypatch):
    from rlsmith import task as task_mod

    real = task_mod.Task.items
    monkeypatch.setattr(
        task_mod.Task,
        "items",
        lambda self, split, render: (
            [] if split == "heldout" else real(self, split, render)
        ),
    )
    with pytest.raises(SystemExit, match="the task has no held-out rows"):
        h2h.score(_score_args(world["task"], model=world["model"], devices="cpu"))
