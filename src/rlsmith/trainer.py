"""`rlsmith train`: GRPO on a task with nanoserve rollouts, then the verdict.

The loop is nanoserve's GRPOTrainer (rl/train.py, vendored unchanged). This
module adapts a Task to it, evaluates the base model on the held-out split
before the first step and the tuned model after the last, and writes the run
directory (SPEC.md section 4). Every step's record is appended as it
finishes, so a run killed mid-way keeps what it did.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from rlsmith import __version__, engine, evaluate
from rlsmith.task import Task, renderer


@dataclass
class TrainArgs:
    model: str
    out: Path
    steps: int = 200
    minutes: float = 0.0  # wall budget from the first step; 0 = steps only
    prompts: int = 32
    group: int = 8
    lr: float = 3e-6
    temperature: float = 1.0
    clip: float = 0.2
    micro: int = 4
    seed: int = 0
    devices: str = "auto"
    eval_limit: int = 0  # 0 = every held-out item
    num_blocks: int | None = None
    save: bool = True
    constrained: bool = True  # also score under task.json_schema, if it has one
    task_file: Path | None = None  # copied into the run for `rlsmith eval`


def vendored_sha() -> str:
    from importlib.resources import files

    meta = json.loads(
        (files("rlsmith._vendor.nanoserve") / "VENDORED.json").read_text()
    )
    return meta["sha"]


def _write(path: Path, rec: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def reward_adapter(task: Task):
    """The vendored trainer calls reward_fn(text, problem, n_tokens); our
    problems are Items carrying their row."""

    def fn(text, item, n_tokens):
        return task.reward_of(text, item.row)

    return fn


def train(task: Task, a: TrainArgs, log=print) -> dict:
    from rlsmith._vendor.nanoserve.rl import train as vtrain

    out = Path(a.out)
    if (out / "steps.jsonl").exists():
        raise FileExistsError(f"{out} already holds a run; pass a new --out")
    out.mkdir(parents=True, exist_ok=True)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    plan = engine.plan_devices(a.devices)
    log(f"loading {a.model} (trainer {plan.train}, engine {plan.roll})")
    m = engine.load(a.model, plan, a.seed)
    render = renderer(m.tokenizer)
    train_items = task.items("train", render)
    held = task.items("heldout", render)
    if a.eval_limit:
        held = held[: a.eval_limit]
    if not train_items or not held:
        raise ValueError("the task needs train and held-out rows")
    cfg = vtrain.Config(
        prompts=min(a.prompts, len(train_items)),
        group=a.group,
        max_tokens=task.max_tokens,
        temperature=a.temperature,
        lr=a.lr,
        clip=a.clip,
        micro=a.micro,
        seed=a.seed,
        steps=a.steps,
        grad_checkpointing=a.model != engine.TINY,
    )
    from rlsmith import runconfig  # imports this module

    (out / "config.json").write_text(
        json.dumps(
            {
                "rlsmith": __version__,
                "nanoserve_sha": vendored_sha(),
                "task": task.name,
                "model": a.model,
                "model_revision": m.revision,
                "devices": {"train": plan.train, "roll": plan.roll, "kind": plan.kind},
                "args": runconfig.config_args(a),
                "cfg": asdict(cfg),
                "train_items": len(train_items),
                "heldout_items": len(held),
            },
            indent=1,
        )
    )
    (out / "split.json").write_text(json.dumps({"heldout": [i.key for i in held]}))
    longest = max(len(x) for x in engine.encode(m.tokenizer, [i.prompt for i in held]))
    rows = max(cfg.prompts * cfg.group, len(held))
    blocks = a.num_blocks or engine.pool_blocks(
        plan.kind, rows, longest + task.max_tokens
    )
    be = engine.backend(m.runner, task.stop, blocks)
    trainer = vtrain.GRPOTrainer(
        m.policy, m.tokenizer, be, m.runner, reward_adapter(task), cfg
    )

    if a.task_file is not None:
        (out / "task.py").write_text(Path(a.task_file).read_text())
    maskers = None
    if a.constrained and task.json_schema is not None:
        maskers = engine.Maskers(m.tokenizer, m.runner.eos_id)

    broken: list[str] = []

    def score(step: int, name: str) -> dict[str, evaluate.EvalRecord]:
        """The held-out split, plain and (for a JSON task) constrained."""
        recs = {}
        for suffix, mk in (("", None), (evaluate.CONSTRAINED, maskers)):
            if suffix and mk is None:
                continue
            try:
                r = evaluate.evaluate(
                    task, held, be, m.tokenizer, step, name + suffix, maskers=mk
                )
            except evaluate.BrokenConstraint as e:
                # a masker bug costs the constrained rows, never the run:
                # the plain verdict and the saved model do not depend on them
                broken.append(f"{name + suffix}: {e}")
                log(f"no {name + suffix} row: {e}")
                continue
            _write(out / "evals.jsonl", r.to_json())
            log(_eval_line(r))
            recs[r.name] = r
        return recs

    log(f"evaluating the base model on {len(held)} held-out items")
    by_name = score(0, "base")
    base = by_name["base"]

    # the budget covers training and the final evaluation
    t_start = time.perf_counter()
    budget = a.minutes * 60.0
    reserve = sum(r.seconds for r in by_name.values()) * 1.5 + 30.0
    steps: list[dict] = []
    for s in range(cfg.steps):
        rec = asdict(trainer.step(s, train_items))
        rec["wall_s"] = time.perf_counter() - t_start
        if torch.cuda.is_available():
            rec["mem_gb"] = {
                str(i): torch.cuda.max_memory_allocated(i) / 2**30
                for i in range(torch.cuda.device_count())
            }
        _write(out / "steps.jsonl", rec)
        steps.append(rec)
        log(
            f"step {s} reward {rec['reward_mean']:.3f} solved {rec['accuracy']:.3f} "
            f"len {rec['completion_len_mean']:.0f} groups {rec['groups_learning']}"
            f"/{cfg.prompts} {rec['step_s']:.1f}s"
        )
        if budget:
            mean_step = rec["wall_s"] / (s + 1)
            if rec["wall_s"] + mean_step + reserve > budget:
                log(f"budget: stopping after step {s} ({a.minutes:g} min)")
                break

    log("evaluating the tuned model")
    by_name.update(score(len(steps), "tuned"))
    tuned = by_name["tuned"]
    v = evaluate.verdict(base, tuned)
    fl = evaluate.flags(base, tuned, steps, v)
    with open(out / "samples.jsonl", "w") as f:
        for i, it in enumerate(held[:50]):
            f.write(
                json.dumps(
                    {
                        "key": it.key,
                        "prompt": it.prompt,
                        "base": base.completions[i],
                        "tuned": tuned.completions[i],
                        "base_metric": base.metric[i],
                        "tuned_metric": tuned.metric[i],
                    }
                )
                + "\n"
            )
    summary = {
        **v,
        "flags": fl,
        "steps": len(steps),
        "train_wall_s": time.perf_counter() - t_start,
        "constrained": evaluate.constrained_summary(by_name),
        "constrained_error": broken or None,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    if a.save:
        # the engine's precision, so the saved model is the one just scored
        save_model(m.policy, m.tokenizer, out / "model", engine.engine_dtype(plan.roll))
    return summary


def save_model(policy, tokenizer, path: Path, dtype=torch.float16) -> None:
    """HF safetensors plus the tokenizer: loadable by transformers, vLLM and
    nanoserve. `dtype` is the rollout engine's (fp16 on a GPU, fp32 on CPU),
    so the file holds exactly the weights the final evaluation ran.
    Tensors that share storage in the policy (a tied LM head and embedding)
    are converted once and stay shared, so the file holds them once."""
    path.mkdir(parents=True, exist_ok=True)
    policy.eval()
    if hasattr(policy, "config"):
        policy.config.use_cache = True
    seen: dict[int, torch.Tensor] = {}
    sd = {}
    for k, v in policy.state_dict().items():
        ptr = v.data_ptr()
        if ptr not in seen:
            seen[ptr] = v.detach().to("cpu", dtype)
        sd[k] = seen[ptr]
    policy.save_pretrained(path, state_dict=sd, safe_serialization=True)
    cfg_path = path / "config.json"
    cfg = json.loads(cfg_path.read_text())
    for key in ("dtype", "torch_dtype"):  # the file's dtype, not the fp32 policy's
        if key in cfg:
            cfg[key] = str(dtype).removeprefix("torch.")
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
    tokenizer.save_pretrained(path)


def _eval_line(r: evaluate.EvalRecord) -> str:
    s = r.summary()
    lo, hi = s["ci95"]
    return (
        f"{r.name}: {s['accuracy']:.3f} [{lo:.3f}, {hi:.3f}] solved on {s['n']} "
        f"held-out items, reward {s['reward_mean']:.3f}, len {s['mean_len']:.0f} "
        f"({s['seconds']:.1f}s)"
    )
