"""Models, devices and rollout backends around vendored nanoserve.

Device plans (DECISIONS.md, D-T-1):
- two CUDA GPUs: trainer on cuda:0, engine on cuda:1 (Kaggle 2x T4), the
  layout nanoserve's RL sessions measured;
- one CUDA GPU: both colocated on cuda:0 (not yet measured);
- otherwise CPU for both: smoke runs only.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch

TINY = "tiny"


@dataclass
class Plan:
    train: str
    roll: str

    @property
    def kind(self) -> str:
        if self.train.startswith("cuda") and self.roll.startswith("cuda"):
            return "two-gpu" if self.train != self.roll else "one-gpu"
        return "cpu"


def plan_devices(spec: str = "auto") -> Plan:
    if spec != "auto":
        parts = [p.strip() for p in spec.split(",") if p.strip()]
        if len(parts) == 1:
            return Plan(parts[0], parts[0])
        if len(parts) == 2:
            return Plan(parts[0], parts[1])
        raise ValueError(f"--devices: one or two devices, got {spec!r}")
    n = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n >= 2:
        return Plan("cuda:0", "cuda:1")
    if n == 1:
        return Plan("cuda:0", "cuda:0")
    return Plan("cpu", "cpu")


def engine_dtype(device: str) -> torch.dtype:
    return torch.float16 if device.startswith("cuda") else torch.float32


@dataclass
class Models:
    policy: torch.nn.Module  # fp32, trainable
    runner: object  # vendored ModelRunner on the rollout device
    tokenizer: object
    revision: str | None


def load(model: str, plan: Plan, seed: int = 0, policy: bool = True) -> Models:
    """The engine's runner and (if asked) a trainable fp32 policy. The
    policy is a separate copy: nanoserve swaps its own model's attention
    implementation, and the update must run the stock forward."""
    if model == TINY:
        from rlsmith import _tiny

        base = _tiny.tiny_model(seed)
        pol = copy.deepcopy(base).to(plan.train).train() if policy else None
        runner = _tiny.tiny_runner(base, plan.roll)
        return Models(pol, runner, runner.tokenizer, None)
    from rlsmith._vendor.nanoserve.server.model import ModelRunner

    runner = ModelRunner(model, device=plan.roll, dtype=engine_dtype(plan.roll))
    pol = None
    if policy:
        from transformers import AutoModelForCausalLM

        pol = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float32).to(
            plan.train
        )
        pol.train()
    rev = getattr(runner.model.config, "_commit_hash", None)
    return Models(pol, runner, runner.tokenizer, rev)


# KV pool caps in 16-token blocks. A block of Qwen2.5-0.5B's KV is ~0.2 MB in
# fp16, so 24,000 blocks (nanoserve's RL sessions) is ~4.7 GB: fine on a GPU
# the engine has to itself, too much next to the trainer on one T4.
POOL_CAP = {"two-gpu": 24_000, "one-gpu": 8_192, "cpu": 2_048}
BLOCK = 16


def pool_blocks(kind: str, rows: int, row_tokens: int) -> int:
    """Blocks for `rows` sequences of up to `row_tokens` tokens (prompt +
    max_tokens) at once, capped per device plan. Under the cap every row is
    admitted in one wave; over it nanoserve refills the batch as rows
    finish, which is slower but still correct."""
    need = rows * -(-row_tokens // BLOCK) + 64
    return max(256, min(need, POOL_CAP[kind]))


def backend(runner, stops=(), num_blocks: int | None = None):
    """nanoserve's paged rollout engine over the runner."""
    from rlsmith._vendor.nanoserve.rl.rollout import NanoserveRollout

    if num_blocks is None:
        num_blocks = 1024 if str(runner.device) == "cpu" else 8192
    return NanoserveRollout(
        runner, num_blocks=num_blocks, block_size=BLOCK, stops=tuple(stops)
    )


def encode(tokenizer, texts: list[str]) -> list[list[int]]:
    return [list(tokenizer(t)["input_ids"]) for t in texts]
