# rlsmith

A CLI and library for RL (GRPO) fine-tuning of small open models on a user's
own task: preflight, train, held-out verdict, serve. The spec is in SPEC.md,
and the product calls in DECISIONS.md (signed by Savi 2026-12-29, except the
PyPI release, D-R-1, and the F-1 rule, which binds without a signature).

## Commands

```bash
uv sync                                   # dev env; CPU torch on Linux via [tool.uv.sources]
~/Projects/bin/guarded uv run pytest -q --basetemp "$(mktemp -d)"   # all tests (CPU, ~20 s); own temp folder: other sessions' pytest runs prune the shared one
uv run ruff check . && uv run ruff format --check .
NANOSERVE_REPO=~/Projects/nanoserve uv run pytest tests/test_vendor.py   # byte check vs upstream
uv run rlsmith init /tmp/t --example json && uv run rlsmith check /tmp/t/task.py --model tiny --prompts 4 --group 4
uv run rlsmith train /tmp/t/task.py --model tiny --steps 2 --prompts 4 --group 4 --out /tmp/r && uv run rlsmith report /tmp/r
~/Projects/bin/guarded uv run python scripts/smoke.py .venv/bin/rlsmith "$(mktemp -d)"   # CLI end to end on tiny, every output checked (~1 min); CI runs it in `tests` and on the wheel
uv run python scripts/vendor.py --repo ~/Projects/nanoserve --sha <sha>   # re-vendor
```

GPU sessions (docs/json_t4.md, docs/json_seeds_t4.md, docs/mathcode_rehearsal_t4.md,
docs/math_t4.md, docs/code_t4.md): `scripts/kaggle_prepare.sh <rehearsal|scored|seeds|mathcode|math|code> <full-sha>`
writes the kernel directory under ~/Projects/notes/colab/ and prints the push
command. It does not push.

There is no deploy yet. PyPI waits for Savi's explicit OK through Control
(D-R-1). GPU runs go through Kaggle only, with Control's allocation and a
ledger row in ~/Projects/notes/kaggle-gpu-ledger.md logged before the push.

## Architecture

- `task.py`: Task (data, prompt, reward, metric) and deterministic content-hash splits.
- `rewards/`: json, code (subprocess tests), math (nanoserve's checker), compose.
- `engine.py`: device plan (two GPUs / one / CPU), model loading, nanoserve rollout backend; `_tiny.py` is the CPU smoke model.
- `trainer.py`: Task -> the vendored nanoserve GRPOTrainer. `evaluate.py`: greedy held-out eval, verdict, flags. `preflight.py`: `rlsmith check`.
- `report.py`, `cli.py`. `_vendor/nanoserve/` is upstream code, never edited by hand.

## Gotchas

- **Before a push that touches `.github/workflows/`, run `actionlint`.**
  The local pre-push hook does (it tests a clean `git archive` export of
  the pushed commit, not the working tree).
- **Never edit `src/rlsmith/_vendor/`.** `tests/test_vendor.py` fails on any
  byte change. To change engine code, change nanoserve upstream and
  re-vendor. Ruff and pre-commit exclude the tree.
- **transformers is pinned below 5.40.** The vendored engine passes
  `past_key_values`, which 5.40 removes.
- **The policy is a separate model copy from the engine's.** nanoserve
  swaps its own model's attention implementation, and the update needs the
  stock forward.
- **Rewards run in the trainer process**, so a slow reward slows every
  step. `python_tests` spawns one subprocess per completion.
- **Constrained decoding supports a schema subset** (no type unions, no
  anyOf; nanoserve server/constrained.py). The json example uses "" for an
  absent field for that reason. A task whose schema is outside the subset
  raises SchemaError: pass `--no-constrained`.
- **Models are saved in the engine's dtype** (fp16 on CUDA, fp32 on CPU),
  so `rlsmith eval` scores the weights the run evaluated. On CPU it matches
  the run item by item (tested). At fp16 on a T4 it matched too, in both
  Kaggle sessions (docs/json_t4.md); CI does not test that.
- **`uv pip install git+<this repo>` gives CPU-only torch on Linux**: uv
  applies `[tool.uv.sources]` to a git install. The Kaggle kernel installs
  with pip for that reason (tests/test_kaggle_json.py), and its install part
  fails if torch sees fewer GPUs than the session needs.
- **`engine.Rollout` attaches constraints by wrapping `state.add`** around
  the vendored `generate()`; it relies on the vendored code numbering a
  call's requests from `_next_id` in prompt order. tests/test_constrained.py
  fails if that changes.
- **A broken constraint** (a masker bug) drops that constrained row from a
  training run and is recorded in `summary.json` (`constrained_error`); the
  verdict and the saved model are still written. `rlsmith eval` raises.
- **The code reward is not forgery-proof** (rewards/code.py docstring).
  tests/test_code_reward.py pins what the harness stops and the known
  limits (examples, not a complete list); if a limit test fails, the
  harness got stronger: rewrite the README's limit.
- **Read a run's arguments with `runconfig.train_args(cfg)`**, never
  `cfg["args"][...]` directly. Records before 0.1 (every committed Kaggle
  record so far) wrote them as text (`"seed": "0"`). A scorer that compared
  that with a number voided the three-seed session (docs/json_seeds_t4.md).
- **A new scorer in `bench/` goes into tests/test_scorers_on_real_records.py
  before its pin**, with a real committed record. Its synthetic test record
  must match that record's paths and JSON types.
- **Every number in README.md's prose is mapped in tests/readme_numbers.toml**
  and rounded against rlsmith: our gains and accuracies down; costs and
  the top of a range or interval up; a baseline (base model, constrained
  decoding) in its own favour. `uv run python scripts/readme_numbers.py
  --check` lists any number without an entry or rounded the flattering way.
  A new README number needs an entry with `round` (or `exact` for counts).
- **A held-out item is solved when its metric is >= 1.** The verdict is on
  the share solved; partial metric credit is recorded but doesn't count.
- **JSON rewards are strict by default.** Fences or prose around the JSON
  score 0.
- **`--model tiny` is a random 2-layer model** with a byte tokenizer, so its
  rewards stay near 0 on real tasks. Learning tests use a dense synthetic
  reward (tests/test_train_e2e.py).
- **F-1:** no money, no sponsors, no company (DECISIONS.md D-F-1). Never
  add FUNDING.yml or sponsor links.
