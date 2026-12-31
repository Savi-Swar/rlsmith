"""Hugging Face TRL's GRPO on an rlsmith Task: the named baseline of the
head-to-head (SPEC.md M4 and M5, docs/trl_h2h_rehearsal_t4.md).

    python bench/trl_arm.py task.py --out runs/trl --budget-s 2400 --seed 0
    python -m torch.distributed.run --local_addr 127.0.0.1 \\
        --nproc_per_node 2 bench/trl_arm.py ...

TRL is driven the way its own `trl grpo` command drives it (trl 1.21.0,
trl/scripts/grpo.py and trl/cli/commands/training.py): `GRPOTrainer` with
the model given by name, Hugging Face `generate` rollouts (no vLLM), then
`save_model`; one process per GPU under torchrun, or plain `python` for
one. With two GPUs and one process, GRPOTrainer refuses to start, so the
launcher decides how many GPUs TRL uses, not this file.

The task is rlsmith's: the same training rows, the same prompt text (the
prompt rlsmith's trainer tokenizes) and the same reward function, behind
TRL's reward signature. Every optimizer setting both tools expose is set
to rlsmith's value (`grpo_kwargs`), so TRL runs its own loop on rlsmith's
recipe. What cannot be made equal is listed in the doc.

One change is made to TRL, in its favour. An rlsmith task can name stop
texts, and rlsmith's engine ends a completion there. TRL takes
`stop_strings` in `generation_kwargs` but calls `generate` without the
tokenizer that Hugging Face needs to apply them, so out of the box every
completion would run to EOS or the length limit. `stopping_generate` hands
`generate` the tokenizer. `--no-stop` runs TRL without it.

It writes, under --out:

    config.json     every setting, the tool versions, the process count
    steps.jsonl     one row per optimizer step, appended as it finishes
    rank<r>.jsonl   each process's own clock and peak GPU memory per step
    summary.json    steps, training seconds, why it stopped
    model/          TRL's saved model and tokenizer (the shared evaluation
                    loads it: bench/h2h_eval.py)

rlsmith does not depend on TRL: this file is not in the package, and TRL
is imported only inside `run`. Everything above `run` is plain Python,
tested without TRL (tests/test_trl_arm.py).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

TRL_VERSION = "1.21.0"  # the version this file was written against and pins
REWARD_NAME = "task_reward"


# --- the adapter: plain Python, no TRL --------------------------------------


def reward_text(ids: list[int], tokenizer, eos_id: int | None, stops) -> tuple:
    """The text rlsmith's reward would see for these completion tokens, and
    how many tokens it keeps. rlsmith's engine cuts a completion at EOS or
    just before a stop text, on a token boundary, and the trainer decodes
    what is left without special tokens (the vendored rl/rollout.py and
    rl/train.py). `generate` cannot stop on text here, so TRL's completions
    run on to EOS or the length limit and the same cut is made afterwards,
    by the same function."""
    from rlsmith._vendor.nanoserve.rl import rollout as vr

    kept = vr.cut_at_stop(list(ids), vr._decoder(tokenizer), eos_id, tuple(stops))
    return tokenizer.decode(kept, skip_special_tokens=True), len(kept)


def reward_adapter(task, rows: dict, tokenizer, stats: dict | None = None):
    """TRL's reward signature over the task's reward. TRL calls
    f(prompts=, completions=, completion_ids=, **dataset columns) and wants
    one float per completion; the dataset carries each row's key, and `rows`
    maps a key back to its row. `stats` counts this process's completions,
    their tokens, and what the stop cut kept."""
    eos_id = tokenizer.eos_token_id

    def task_reward(completions=None, completion_ids=None, row_key=None, **_):
        if completion_ids is None or row_key is None:
            raise ValueError("TRL must pass completion_ids and the row_key column")
        out = []
        for ids, key in zip(completion_ids, row_key, strict=True):
            text, kept = reward_text(ids, tokenizer, eos_id, task.stop)
            if stats is not None:
                stats["completions"] = stats.get("completions", 0) + 1
                stats["tokens"] = stats.get("tokens", 0) + len(ids)
                stats["kept_tokens"] = stats.get("kept_tokens", 0) + kept
                stats["stop_cuts"] = stats.get("stop_cuts", 0) + (kept < len(ids))
            out.append(float(task.reward_of(text, rows[key])))
        return out

    task_reward.__name__ = REWARD_NAME
    return task_reward


def dataset_rows(task, render) -> tuple[list[dict], dict]:
    """The training split as TRL dataset rows ({"prompt", "row_key"}) and
    the key -> row map the reward needs. The prompt is the text rlsmith's
    trainer tokenizes (task.items), so both arms see the same characters.
    Rows stay out of the dataset: Arrow would merge rows of different
    shapes into one schema and hand the reward fields the row never had."""
    items = task.items("train", render)
    if not items:
        raise ValueError("the task has no training rows")
    return (
        [{"prompt": i.prompt, "row_key": i.key} for i in items],
        {i.key: i.row for i in items},
    )


def grad_accum(prompts: int, group: int, procs: int, per_device: int) -> int:
    """Micro-batches per optimizer step so that one step trains
    prompts x group completions over `procs` processes."""
    rows = prompts * group
    if per_device <= 0 or procs <= 0 or rows % (procs * per_device):
        raise ValueError(
            f"{prompts} prompts x {group} is not a whole number of micro-batches "
            f"of {per_device} on {procs} process(es)"
        )
    if (rows // procs) % group:
        raise ValueError(f"{procs} process(es) would split a group of {group}")
    return rows // (procs * per_device)


def precision_flags(precision: str, cuda: bool) -> dict:
    """TRL's default is bf16 autocast, which a T4 has no fast path for;
    rlsmith trains under fp16 autocast. "auto" is fp16 on CUDA (rlsmith's
    setting, and the fast one for TRL on a T4) and fp32 elsewhere."""
    if precision == "auto":
        precision = "fp16" if cuda else "fp32"
    if precision not in ("fp16", "bf16", "fp32"):
        raise ValueError(f"precision {precision!r}")
    return {"fp16": precision == "fp16", "bf16": precision == "bf16"}


def grpo_kwargs(a, max_tokens: int, procs: int, cuda: bool) -> dict:
    """GRPOConfig arguments. The left column of the table in the doc: each
    is rlsmith's value for the same knob (rlsmith.trainer.TrainArgs and the
    vendored rl/train.py Config, checked in tests/test_trl_arm.py). TRL's own
    defaults differ where the comment says so."""
    return {
        "num_generations": a.group,
        "per_device_train_batch_size": a.per_device_batch,
        # one rollout of prompts x group per optimizer step, as rlsmith does
        # (steps_per_generation defaults to this)
        "gradient_accumulation_steps": grad_accum(
            a.prompts, a.group, procs, a.per_device_batch
        ),
        "max_completion_length": max_tokens,
        "temperature": a.temperature,
        "top_p": 1.0,
        "top_k": 0,
        "repetition_penalty": 1.0,
        "learning_rate": a.lr,  # TRL's default: 1e-6
        "lr_scheduler_type": "constant",  # TRL's default: linear decay
        "warmup_steps": 0,
        "adam_beta1": 0.9,
        "adam_beta2": 0.99,  # TRL's default: 0.999
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "beta": 0.0,  # no KL term
        "epsilon": a.clip,
        "loss_type": "dr_grpo",  # TRL's default: dapo
        "scale_rewards": "none",  # TRL's default: divide by the group's std
        "num_iterations": 1,
        "max_steps": a.max_steps,
        "seed": a.seed,
        "logging_steps": 1,
        "save_strategy": "no",
        "report_to": "none",
        "disable_tqdm": True,
        "use_cpu": not cuda,
        **precision_flags(a.precision, cuda),
    }


def budget_stop(wall_s: float, steps_done: int, budget_s: float) -> bool:
    """rlsmith's stop rule (src/rlsmith/trainer.py) with no reserve: stop
    when one more step of the mean length so far would pass the budget.
    The budget covers training steps only."""
    if not budget_s or steps_done <= 0:
        return False
    return wall_s + wall_s / steps_done > budget_s


def step_row(
    step: int, wall_s: float, step_s: float, rollout_s: float, rows: int, logs: dict
) -> dict:
    """One steps.jsonl row from the clock and TRL's own log of the step.
    `step` counts from 0 like rlsmith's. Tokens are TRL's mean completion
    length times the completions of the step, over every process."""
    length = logs.get("completions/mean_length")
    tokens = None if length is None else round(length * rows)
    return {
        "step": step,
        "wall_s": wall_s,
        "step_s": step_s,
        "rollout_s": rollout_s,
        "reward_mean": logs.get("reward"),
        "completion_len_mean": length,
        "completion_tokens": tokens,
        "tok_per_s": tokens / rollout_s if tokens is not None and rollout_s else None,
        "completions": rows,
        "clipped_ratio": logs.get("completions/clipped_ratio"),
        "frac_reward_zero_std": logs.get("frac_reward_zero_std"),
        "loss": logs.get("loss"),
        "grad_norm": logs.get("grad_norm"),
        "learning_rate": logs.get("learning_rate"),
        "trl_step_time": logs.get("step_time"),
        "trl_num_tokens": logs.get("num_tokens"),
    }


def launcher(procs: int) -> list[str]:
    """Python's arguments in front of this file: nothing for one process;
    torchrun with one process per GPU for more, as `trl grpo` launches.
    `--local_addr` names the loopback address for the processes' meeting
    point (one box; without it torchrun looks the hostname up)."""
    if procs <= 1:
        return []
    return [
        "-m",
        "torch.distributed.run",
        "--local_addr",
        "127.0.0.1",
        "--nproc_per_node",
        str(procs),
    ]


def stop_kwargs(stops, no_stop: bool) -> dict:
    """GRPOConfig's generation_kwargs for the task's stop texts."""
    stops = [s for s in stops if s]
    return (
        {"generation_kwargs": {"stop_strings": stops}} if stops and not no_stop else {}
    )


def stopping_generate(model, tokenizer) -> None:
    """Make `model.generate` pass the tokenizer, which Hugging Face needs to
    apply `stop_strings` and TRL's call leaves out."""
    import functools

    model.generate = functools.partial(model.generate, tokenizer=tokenizer)


def optimizer_record(opt) -> dict:
    """What the optimizer TRL built actually holds, per parameter group."""
    groups = opt.param_groups
    return {
        "class": type(getattr(opt, "optimizer", opt)).__name__,
        "lr": sorted({g["lr"] for g in groups}),
        "betas": sorted({tuple(g["betas"]) for g in groups}),
        "weight_decay": sorted({g["weight_decay"] for g in groups}),
        "eps": sorted({g["eps"] for g in groups}),
    }


def append(path: Path, rec: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def versions() -> dict:
    """Installed versions of what the arm runs on."""
    from importlib import metadata

    out = {"python": sys.version.split()[0]}
    for name in ("trl", "transformers", "torch", "accelerate", "datasets", "rlsmith"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("task", help="a task file defining `task = rlsmith.Task(...)`")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=None, help="default: the task's model")
    ap.add_argument("--budget-s", type=float, default=0.0, help="training steps only")
    ap.add_argument("--max-steps", type=int, default=200)  # rlsmith's --steps
    ap.add_argument("--prompts", type=int, default=32)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-6)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-device-batch", type=int, default=8)  # TRL's default
    ap.add_argument("--precision", default="auto", help="auto | fp16 | bf16 | fp32")
    ap.add_argument(
        "--no-stop", action="store_true", help="TRL as shipped: no stop texts"
    )
    ap.add_argument("--cpu", action="store_true", help="CPU only (tests)")
    return ap


# --- the TRL call ------------------------------------------------------------


def run(a) -> int:
    import torch
    import trl
    from accelerate import PartialState
    from datasets import Dataset
    from transformers import AutoTokenizer, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    from rlsmith import engine
    from rlsmith.cli import DEFAULT_MODEL
    from rlsmith.task import load_task, renderer

    if trl.__version__ != TRL_VERSION:
        raise SystemExit(f"trl {trl.__version__} is installed, not the {TRL_VERSION}")
    cuda = torch.cuda.is_available() and not a.cpu
    ps = PartialState(cpu=not cuda)  # joins the process group under torchrun
    procs, rank, main, dev = (
        ps.num_processes,
        ps.process_index,
        ps.is_main_process,
        ps.device,
    )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    task = load_task(a.task)
    model = a.model or task.model or DEFAULT_MODEL
    # as GRPOTrainer loads it when given none
    tok = AutoTokenizer.from_pretrained(
        model, truncation_side="left", padding_side="left"
    )
    data, rows = dataset_rows(task, renderer(tok))
    stats: dict = {}
    kw = grpo_kwargs(a, task.max_tokens, procs, cuda)
    stopping = stop_kwargs(task.stop, a.no_stop)
    if stopping:
        # a row that stops on a stop text is filled with the pad token, and
        # TRL keeps a completion up to its first EOS: pad with EOS, so the
        # fill is not trained on (Qwen2.5-0.5B already pads with its EOS)
        if tok.eos_token is None:
            raise SystemExit("stop texts need a tokenizer with an EOS token")
        tok.pad_token = tok.eos_token
        kw.update(stopping)
    per_step = a.prompts * a.group

    class Clock(TrainerCallback):
        """Wall time per optimizer step, the budget stop, and the logs."""

        def __init__(self):
            self.t0 = self.last = self.rollout_s = 0.0
            self.pending: dict | None = None
            self.stopped = "max_steps"

        def on_train_begin(self, args, state, control, **_):
            self.t0 = time.perf_counter()
            self.last = self.rollout_s = 0.0

        def on_step_end(self, args, state, control, **_):
            wall = time.perf_counter() - self.t0
            self.pending = {
                "wall_s": wall,
                "step_s": wall - self.last,
                "rollout_s": self.rollout_s,
            }
            self.last, self.rollout_s = wall, 0.0
            mine = {"step": state.global_step - 1, **self.pending}
            if cuda:
                mine["device"] = str(dev)
                mine["max_allocated_gb"] = torch.cuda.max_memory_allocated(dev) / 2**30
                mine["max_reserved_gb"] = torch.cuda.max_memory_reserved(dev) / 2**30
            append(out / f"rank{rank}.jsonl", mine)
            # every process must stop at the same step: process 0 decides
            if _from_rank0(budget_stop(wall, state.global_step, a.budget_s), dev):
                control.should_training_stop = True
                self.stopped = "budget"

        def on_log(self, args, state, control, logs=None, **_):
            if not state.is_world_process_zero or self.pending is None:
                return
            if not logs or "reward" not in logs:
                return  # the end-of-training log has no step in it
            p, self.pending = self.pending, None
            row = step_row(
                state.global_step - 1,
                p["wall_s"],
                p["step_s"],
                p["rollout_s"],
                per_step,
                logs,
            )
            # this process's share of the step, by rlsmith's own cut
            n = stats.get("completions", 0)
            row["rank0_completions"] = n
            row["rank0_tokens"] = stats.get("tokens", 0)
            row["rank0_kept_tokens"] = stats.get("kept_tokens", 0)
            row["rank0_stop_cut_frac"] = stats.get("stop_cuts", 0) / n if n else None
            stats.clear()
            append(out / "steps.jsonl", row)
            print(
                f"step {row['step']} reward {row['reward_mean']} "
                f"len {row['completion_len_mean']} rollout {row['rollout_s']:.1f}s "
                f"{row['step_s']:.1f}s",
                flush=True,
            )

    clock = Clock()

    class Timed(GRPOTrainer):
        """GRPOTrainer with a stopwatch on its rollout: `_generate`
        tokenizes the prompts, calls `generate` and decodes. Each process
        times its own share; the processes generate at the same time."""

        def _generate(self, prompts):
            t = time.perf_counter()
            try:
                return super()._generate(prompts)
            finally:
                clock.rollout_s += time.perf_counter() - t

    trainer = Timed(
        model=model,
        reward_funcs=reward_adapter(task, rows, tok, stats),
        args=GRPOConfig(output_dir=str(out / "trl"), **kw),
        train_dataset=Dataset.from_list(data),
        processing_class=tok,
        callbacks=[clock],
    )
    if stopping:
        stopping_generate(trainer.model, tok)
    # the same prompt builder must give the same tokens in both arms
    sample = [d["prompt"] for d in data[: a.prompts]]
    theirs, _ = trainer._tokenize_prompts(sample)
    ours = engine.encode(tok, sample)
    if [list(x) for x in theirs] != ours:
        raise SystemExit("TRL tokenizes the task's prompts differently from rlsmith")
    if main:
        gen = trainer.generation_config.to_dict()
        (out / "config.json").write_text(
            json.dumps(
                {
                    "tool": "trl",
                    "versions": versions(),
                    "task": task.name,
                    "model": model,
                    "model_dtype": str(trainer.model.dtype).removeprefix("torch."),
                    "processes": procs,
                    "device": str(dev),
                    "cuda_devices": torch.cuda.device_count() if cuda else 0,
                    "args": {k: v for k, v in vars(a).items() if k != "fn"},
                    "grpo": kw,
                    "completions_per_step": per_step,
                    "generation_batch_size": trainer.args.generation_batch_size,
                    "steps_per_generation": trainer.args.steps_per_generation,
                    "optimizer": str(trainer.args.optim),
                    "generation": {
                        k: gen.get(k)
                        for k in (
                            "do_sample",
                            "max_new_tokens",
                            "temperature",
                            "top_p",
                            "top_k",
                            "repetition_penalty",
                            "eos_token_id",
                            "pad_token_id",
                            "stop_strings",
                        )
                    },
                    "stop_strings_passed": bool(stopping),
                    "train_items": len(data),
                    "stops": list(task.stop),
                    "prompt_tokens_equal": True,
                },
                indent=1,
                default=str,
            )
        )
    trainer.train()
    if main:
        steps = [
            json.loads(x)
            for x in (out / "steps.jsonl").read_text().splitlines()
            if x.strip()
        ]
        if not steps:
            raise SystemExit("TRL logged no step")
        trainer.save_model(str(out / "model"))
        (out / "summary.json").write_text(
            json.dumps(
                {
                    "steps": len(steps),
                    "train_wall_s": steps[-1]["wall_s"],
                    "stopped": clock.stopped,
                    "budget_s": a.budget_s,
                    "processes": procs,
                    "optimizer": optimizer_record(trainer.optimizer),
                    "saved": True,
                },
                indent=1,
            )
        )
        print(f"saved {out / 'model'} after {len(steps)} steps ({clock.stopped})")
    if hasattr(trainer, "end"):  # as trl/scripts/grpo.py ends a run
        trainer.end()
    return 0


def _from_rank0(flag: bool, device) -> bool:
    """Process 0's flag, on every process. One process: the flag itself."""
    import torch
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return flag
    if dist.get_world_size() == 1:
        return flag
    t = torch.tensor([int(flag)], device=device)
    dist.broadcast(t, src=0)
    return bool(t.item())


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    if (Path(a.out) / "steps.jsonl").exists():  # every process, before any work
        raise SystemExit(f"{a.out} already holds a run; pass a new --out")
    if a.cpu:  # before torch looks for a GPU
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
