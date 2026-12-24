"""A tiny random-weight Qwen2 for CPU smoke runs (`--model tiny`).

Adapted from nanoserve's tests/tiny.py (same author, MIT): two layers,
hidden size 64, a byte-level tokenizer (256 bytes + EOS + PAD), no download.
Its outputs are gibberish, so rewards stay near zero; it exists to run every
code path (preflight, rollouts, the GRPO update, weight sync, evaluation,
the report) in seconds, in CI and in a fresh install.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

EOS, PAD = 256, 257


class ByteTokenizer:
    eos_token_id = EOS
    pad_token_id = PAD
    all_special_ids = [EOS, PAD]
    name_or_path = "tiny"

    def __len__(self):
        return 258

    def __call__(self, text, return_tensors=None, add_special_tokens=True):
        return {"input_ids": list(str(text).encode("utf-8"))}

    def decode(self, ids, skip_special_tokens=True):
        data = bytes(int(i) for i in ids if int(i) < 256)
        return data.decode("utf-8", errors="replace")

    def get_vocab(self):
        return {f"<{i}>": i for i in range(258)}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        text = "".join(f"<{m['role']}>{m['content']}\n" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "rlsmith_tiny_tokenizer.json").write_text(
            json.dumps({"kind": "bytes", "eos": EOS, "pad": PAD})
        )


def tiny_config():
    from transformers import Qwen2Config

    return Qwen2Config(
        vocab_size=258,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=4096,
        tie_word_embeddings=True,
        eos_token_id=EOS,
        pad_token_id=PAD,
        initializer_range=0.5,
    )


def tiny_model(seed: int = 0):
    from transformers import Qwen2ForCausalLM

    torch.manual_seed(seed)
    return Qwen2ForCausalLM(tiny_config())


def tiny_runner(model, device: str = "cpu"):
    """A vendored-nanoserve ModelRunner around `model`, without loading."""
    from rlsmith._vendor.nanoserve.server.model import ModelRunner

    r = ModelRunner.__new__(ModelRunner)
    r.pipeline = False
    r.device = device
    r.dtype = torch.float32
    r.tokenizer = ByteTokenizer()
    r.model = model.to(device).eval()
    r.eos_id = EOS
    r.model_name = "tiny"
    r.quant = None
    r.quant_report = None
    return r
