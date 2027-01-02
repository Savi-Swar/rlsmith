# rlsmith

**Can reinforcement learning make a small open model better at _your_
task?** rlsmith answers that before you spend GPU hours on it. Then it runs
the training on a free GPU, tests the gain against the base model on
held-out data (a paired bootstrap interval on one held-out split), and
serves the result behind an OpenAI-compatible endpoint.

```bash
pip install git+https://github.com/Savi-Swar/rlsmith   # PyPI release pending
rlsmith init my-task --example json
rlsmith check my-task/task.py        # GO / TOO HARD / TOO EASY / REWARD LOOKS GAMEABLE
rlsmith train my-task/task.py --minutes 30
rlsmith eval runs/json-extract       # re-score the saved model: same numbers?
rlsmith serve runs/json-extract      # POST /v1/chat/completions
```

> Status: **pre-release (v0.1 in progress).** The product path runs end to
> end on CPU with a tiny model and is tested in CI, except `rlsmith serve`,
> which has no test. On Kaggle's free 2x T4 the json example ran in two
> sessions: one seed through the whole path (train, eval, serve), then
> three seeds through train and eval. Held-out accuracy went from 0.244 to
> between 0.940 and 0.960. The math example ran once, scored, on one seed:
> 0.381 to 0.518 on GSM8K's test split. The code example also ran once,
> scored, and showed **no clear change**: 0.440 to 0.463 on MBPP's test
> problems, short of its target.

## The problem

RL post-training on verifiable rewards (GRPO, RLVR) can teach a 0.5B model a
narrow skill. The open tools (TRL, Unsloth, OpenPipe ART) run the training
loop well. They leave you to find out three things on your own:

- **Can RL work on this task at all?** GRPO learns only from prompts where
  the model _sometimes_ succeeds. If the base model always fails, or always
  succeeds, the gradient is zero and the GPU hours are wasted.
- **Can the reward be gamed?** An empty answer, an echoed prompt or a
  half-finished output shouldn't score.
- **Is the gain real?** A rising training-reward curve is not a gain on
  data the model never saw.

## What rlsmith does

1. **`rlsmith check` (preflight):** samples the base model the way training
   will. It reports:
   - pass@1 and pass@k;
   - the **fraction of prompt groups that would teach the model anything**
     (samples with different rewards);
   - what trivial "probe" completions earn.

   It ends with a verdict: GO, TOO HARD, TOO EASY, or REWARD LOOKS
   GAMEABLE.

2. **`rlsmith train`:**
   - **The loop:** GRPO (Dr. GRPO normalization, no KL), with rollouts
     from [nanoserve](https://github.com/Savi-Swar/nanoserve)'s paged
     engine and an in-place weight sync after every step.
   - **The verdict:** it evaluates base and tuned greedily on the same
     held-out items, then labels the run **IMPROVED**, **NO CLEAR CHANGE**
     or **WORSE** from a paired bootstrap 95% interval on the share of
     items solved (metric of 1 or more; partial credit doesn't count). The
     rule is fixed in code and printed in every report.
   - **The flags:** reward-hacking flags sit next to the verdict:
     - the reward rose while the metric didn't;
     - the training reward rose while the held-out score didn't;
     - completion length drifted;
     - truncation;
     - collapse to one answer.
3. **Constrained decoding, as an honest baseline.** For a JSON task with a
   schema, every run also scores the base and tuned models under
   schema-constrained decoding (nanoserve's JSON-schema masker). The report
   prints three paired differences, so you can see what the free decoder
   gives without training and what training adds beyond it. If constrained
   decoding alone matches the tuned model, the report shows that.
4. **`rlsmith eval`:** re-scores the saved model on the run's recorded
   held-out items and says, row by row, whether every item scored as it did
   in the training run. It matched on CPU and, in both Kaggle sessions, at
   fp16 on a T4.
5. **`rlsmith serve` / `rlsmith export`:**
   - `serve` puts the tuned model behind `/v1/completions` and
     `/v1/chat/completions` on the same engine the rollouts used. It is
     untested in CI: its only check is one `/v1/chat/completions` request
     in the 1-seed Kaggle session, and nothing has called
     `/v1/completions`.
   - `export` writes Hugging Face safetensors in the rollout engine's
     precision (fp16 on a GPU).

## A task is one Python file

```python
import rlsmith as rs

task = rs.Task(
    name="invoice-json",
    data="invoices.jsonl",  # or rows(split), or {"train": ..., "heldout": ...}
    heldout=0.2,  # split by row content: deterministic
    prompt=lambda row: [{"role": "user", "content": row["text"]}],
    reward=rs.rewards.json_fields(key="fields", schema="schema.json"),  # partial credit
    metric=rs.rewards.json_exact(
        key="fields", schema="schema.json"
    ),  # the verdict's metric
    max_tokens=256,
)
```

**Bundled rewards:**

- `exact_number` and `boxed_math`: nanoserve's GSM8K-checked math checker;
- `json_valid`, `json_schema` and `json_fields`/`json_exact`: strict JSON
  with per-field accuracy;
- `python_tests`: unit tests in a subprocess;
- `regex` and `contains`, plus `combine` and `gate` to compose rewards.

## Bundled examples

| Example | Data                                                                           | Reward / metric                                   | Model                 |
| ------- | ------------------------------------------------------------------------------ | ------------------------------------------------- | --------------------- |
| `json`  | synthetic prose -> JSON extraction, seeded; held-out uses **unseen templates** | 0.1 valid + 0.9 x fields right / all fields right | Qwen2.5-0.5B-Instruct |
| `math`  | GSM8K (MIT), sha256-pinned                                                     | final answer exact match                          | Qwen2.5-0.5B (base)   |
| `code`  | MBPP sanitized (CC BY 4.0), its own split                                      | fraction of asserts passing / all pass            | Qwen2.5-0.5B-Instruct |

## Results

Each row comes from a run of `rlsmith` itself on Kaggle's free 2x T4
(Qwen2.5-0.5B-Instruct for json and code, the Qwen2.5-0.5B base model for
math), with a prediction frozen before the run (the 3-seed prediction is
void: its scorer had a bug, below). The numbers are the share of held-out
items solved (json: every field right; math: the exact final answer; code:
every test passing), greedy decoding. Every number here is rounded against rlsmith: gains and our accuracies down
(both ends of a span of them), times up, an interval's ends outward, and a
baseline (the base model, constrained decoding) in its own favour. The
docs' older sections rounded to nearest; their addenda restate each figure
that differs.

| Example       | Base (held-out) | Tuned          | Gain, 95% CI                                     | Verdict                              | Session time (2 GPUs)          |
| ------------- | --------------- | -------------- | ------------------------------------------------ | ------------------------------------ | ------------------------------ |
| json, 3 seeds | 0.244           | 0.940 to 0.960 | +0.696 to +0.716, each lower end +0.643 or above | IMPROVED, all three; prediction void | 80 steps each, 60 min in all   |
| json, 1 seed  | 0.244           | 0.960          | +0.716 (+0.666 to +0.770)                        | IMPROVED                             | 30 min training, 35 min in all |
| math, 1 seed  | 0.381           | 0.518          | +0.137 (+0.109 to +0.166)                        | IMPROVED                             | 40 min training, 47 min in all |
| code, 1 seed  | 0.440           | 0.463          | +0.023 (-0.036 to +0.082)                        | NO CLEAR CHANGE; target missed       | 30 min training, 42 min in all |

**Three seeds** ([docs/json_seeds_t4.md](docs/json_seeds_t4.md), record in
[results/json_seeds.json](results/json_seeds.json)):

- Seeds 0, 1 and 2, 80 training steps each, on all 300 held-out items:
  gains +0.716, +0.696 and +0.706, mean +0.706. SPEC.md's M2 target for
  json (the 95% interval's lower end above 0 and a gain of at least +0.15)
  is met on every seed as a measurement; the frozen prediction that said so
  is void.
- **The frozen prediction is void.** Its scorer compared each run's seed,
  which `rlsmith train` wrote as text before PR 8, with a number, so it voids every
  real record. Rescored post hoc with only that read fixed, all 8 items
  hit; that rescore is not a prediction result.
- The base model repeated exactly: 73 of 300 plain and 131 of 300 under
  constrained decoding, in every seed. That is expected: it is the
  untrained model decoded greedily, which the training seed doesn't touch.
  Training beat constrained decoding in every seed (tuned minus
  constrained base +0.503 or more).
- Post hoc: seed 1 matched the 1-seed run's seed 1 for two steps, then
  differed. Training on these GPUs is not repeatable step for step; the
  held-out scoring is.

**The 1-seed run** ([docs/json_t4.md](docs/json_t4.md), record in
[results/json_t4_scored.json](results/json_t4_scored.json)):

- **300 held-out items** from templates training never saw.
- **Constrained decoding, the free baseline:** the base model under
  schema-constrained decoding solved 0.437, +0.194 over plain decoding. The
  tuned model beat that by +0.523 (95% +0.470 to +0.587). Constraining the
  tuned model added nothing: 0.960 both ways.
- **The prediction scored 7 of 8.** The miss: the gain, +0.716, was above
  the frozen band of +0.30 to +0.70. That band was placed from a 100-item
  rehearsal that trained for 8 minutes.
- **Time:** from `pip install` to the preflight's GO, 3.1 minutes here and
  3.0 in the three-seed session (its doc gives 3.1, counted from the
  kernel's start). SPEC.md's target is 10 minutes as a median
  of three clean kernels; these are two runs. To the end of training, 33
  minutes.
- **Repeatable:** `rlsmith eval --strict` re-scored the saved fp16 model and
  matched the run on every item, plain and constrained.
- **Post hoc (not predicted):** in steps 40 to 79, median training accuracy
  was 0.93 and a median of 3 of the 32 prompt groups still had a learning
  signal. The three-seed session then trained 80 steps per seed and
  reached 0.940 to 0.960, against 0.960 at 163 steps here. That is another
  session at another commit, so it suggests a shorter budget does about as
  well; it is not a controlled comparison.
- Reproduce with `scripts/kaggle_prepare.sh scored
  736947fe8294db7267a1744ed626aef494434151 1` (docs/json_t4.md).

**Math, 1 seed** ([docs/math_t4.md](docs/math_t4.md), record in
[results/math_t4_scored.json](results/math_t4_scored.json)):

- **All 1,319 GSM8K test problems:** the base model solved 502, and 684
  after 55 training steps. SPEC.md's M2 threshold for math (the 95%
  interval's lower end above 0 within 2 GPU hours) is met on this seed.
  SPEC.md asks for three seeds behind a README row; the other two have not
  been run.
- **The prediction hit all 7 items.** Its bands came from the rehearsal below,
  which used the same seed and 300 of the same problems, so the hit shows
  that a longer run behaved as expected, not that the gain replicates.
- No flags. `rlsmith eval --strict` re-scored the saved model and matched the
  run on every problem.
- Reproduce with `scripts/kaggle_prepare.sh math
  d139736037a3311d486f17c7844a523782356546` (docs/math_t4.md).

**Code, 1 seed: a miss** ([docs/code_t4.md](docs/code_t4.md), record in
[results/code_t4_scored.json](results/code_t4_scored.json)):

- **All 257 MBPP test problems:** the base model solved 113, and 119 after 30
  training steps. SPEC.md's M2 target for code is a gain of at least +0.03,
  so it is missed, and the interval includes zero.
- **Training accuracy rose while held-out accuracy barely moved**, and
  rlsmith's train-heldout gap flag fired. The training split has only 170
  problems.
- The length-drift flag fired too. In the 50 answers the run saved, the
  tuned model had dropped all comments and explanations. One of its 29
  passes there hardcoded the answer to the test it was shown.
- The prediction hit 6 of 7 items; the miss is the target itself. Its bands
  came from the rehearsal below, on the same seed and problems.
- One seed; SPEC.md asks for three. Reproduce with
  `scripts/kaggle_prepare.sh code d139736037a3311d486f17c7844a523782356546`
  (docs/code_t4.md).

**Math and code: one unscored rehearsal**
([docs/mathcode_rehearsal_t4.md](docs/mathcode_rehearsal_t4.md), record in
[results/mathcode_rehearsal.json](results/mathcode_rehearsal.json)). No
prediction was frozen for it, so it is not a scored result.

- Math gained +0.103 (95% +0.050 to +0.157) after 17 training steps, on 300
  held-out problems.
- Code showed no clear change: +0.031 (95% -0.028 to +0.086) after 6 steps,
  on 257 problems. Its length-drift flag fired: the tuned model's answers
  got much shorter.

**Inherited, measured in nanoserve at commit 4db1d7e** (Kaggle 2x T4,
Qwen2.5-0.5B base on GSM8K; record copied to
[results/inherited/](results/inherited/nanoserve_rl_s1_t4_summary.json),
with the nanoserve commit and path it was copied from, and its hash, in
[SOURCE.json](results/inherited/SOURCE.json)):
the rollout engine ran at **1.86x Hugging Face `generate`'s throughput in
the rollout bench** (round median). Inside a GRPO loop the rollout ran
1.73x faster, which made **GRPO steps 1.34x faster**. The weight sync is in
place. None of this was re-measured on the nanoserve code rlsmith vendors
(94671a1), whose rollout, trainer and engine files have changed since. The
scored rows above ran on the code vendored before it (f6e6c13). The trainer
now keeps vocabulary scores for completion tokens only, so a long prompt no
longer costs GPU memory for them; nanoserve's tests check that the loss and
gradients match the old code on a CPU. The new code has not been timed in
rlsmith on a GPU. See
[nanoserve docs/rl_s1_t4.md](https://github.com/Savi-Swar/nanoserve/blob/main/docs/rl_s1_t4.md).
rlsmith has not been measured against vLLM-backed rollouts.

## How it compares

|                                   | rlsmith   | TRL | Unsloth       | OpenPipe ART  |
| --------------------------------- | --------- | --- | ------------- | ------------- |
| Preflight: will RL work here?     | yes       | not built in | not built in | not built in |
| Held-out verdict vs base, with CI | every run | left to the user | left to the user | left to the user |
| Reward-hacking flags              | yes       | logged metrics, no flags | a truncation warning, and docs | none found |
| Serve the result (OpenAI API)     | yes       | no (its vLLM server is for training rollouts) | Unsloth Studio (GGUF models) | vLLM          |
| Model scale                       | 0.5B      | any | 1.5B-20B in its RL guide (LoRA / QLoRA) | agents (LoRA) |

The TRL and Unsloth cells for serving and scale were re-read on 2026-12-24
against [TRL's vLLM integration](https://huggingface.co/docs/trl/main/en/vllm_integration),
[Unsloth's API page](https://unsloth.ai/docs/basics/api.md) and
[Unsloth's RL guide](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide.md).
Unsloth also supports full fine-tuning outside its RL guide.

The first three rows say what each tool ships built in, as read in its docs
on 2026-12-30. "Not built in" and "none found" mean nothing was found in
the pages linked here; their source code was not searched, and each can be
done by hand. What they do ship:

- **TRL:** its [GRPO trainer page](https://huggingface.co/docs/trl/main/en/grpo_trainer)
  lists logged metrics for completion length, the clipped ratio and the
  share of samples with no reward spread. Its [callbacks page](https://huggingface.co/docs/trl/main/en/callbacks)
  has one callback that scores outputs, and its [rewards page](https://huggingface.co/docs/trl/main/en/rewards)
  has a repetition penalty, which it describes as aimed at a reward-hacking
  strategy.
- **Unsloth:** its [first-model tutorial](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/train-your-first-model-with-grpo.md)
  asks its 12 held-out questions before and after training, in tutorial
  code and as plain counts. Its [log guide](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/train-your-first-model-with-grpo/how-to-read-grpo-training-logs.md)
  says it warns when more than 10% of answers are cut off. Its
  [reward-hacking page](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/advanced-rl-documentation/rl-reward-hacking.md)
  is advice with one code pattern. The [RL guide](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide.md) is the entry page.
- **ART:** its [FAQ](https://art.openpipe.ai/getting-started/faq) says to
  start from a task the base model completes at least 30% of the time, and
  its [metrics page](https://art.openpipe.ai/features/tracking-metrics)
  lists a validation reward. Its [README](https://github.com/OpenPipe/ART)
  names none of the three rows.

**Pick something else for:**

- models above ~1.5B, or LoRA on 7B+: Unsloth;
- multi-turn agents: ART, or verifiers;
- maximum throughput or multiple nodes: TRL + vLLM, verl, OpenRLHF.

[SPEC.md](SPEC.md) section 7 has the long version.

## Limits

- **Models:**
  - Qwen2/Qwen2.5-architecture models only. These are what nanoserve's
    engine and weight sync support.
  - Built for 0.5B. 1.5B is unmeasured.
  - Full fine-tuning only (LoRA is planned).
- **Hardware:** NVIDIA CUDA for real training; tested target T4 (fp16).
  CPU runs are smoke tests on a tiny random model (`--model tiny`). Apple
  MPS is not supported for training.
- **One GPU** (trainer and engine colocated) is implemented but not yet
  measured. Two GPUs (Kaggle 2x T4) is the path nanoserve measured.
- **`rlsmith eval` needs a self-contained task file.** A run keeps a copy
  of `task.py` only. If the task imports or reads a file next to it, run
  `eval` with that file in the run directory too.
- **Installing with uv on a GPU machine:** use `uv pip install --no-sources
  git+...`, or plain pip. Without the flag uv applies this repo's
  development setting and installs CPU-only torch on Linux.
- **Single-turn tasks only.**
- **The code reward is not a security sandbox.** Model-written code runs in
  a subprocess with a timeout, a CPU limit, a memory limit (Linux only),
  an empty environment
  and a temp directory, but with your user's permissions and network. Use a
  disposable notebook or container.
- **The code reward is not forgery-proof.** The model's code and the unit
  tests run in one interpreter and one process, so code written to cheat
  can pass. Three known ways (examples, not a complete list):
  - an always-equal object (`__eq__` returns True) passes any
    `assert f(x) == y`;
  - code that inspects the test harness's stack frames can print its own
    result;
  - code that swaps the process's stdout file descriptor for a pipe can
    rewrite the harness's result on its way out.

  The harness stops only the cheapest versions: a printed result line, an
  early exit, a rebound `exec`, `compile` or `sys.stdout`, and edits to its
  state through `__main__` (`tests/test_code_reward.py` has a test per
  case). The preflight probes see none of these cheats, so read sampled
  completions before trusting a gain on a code task.
- **Statistics:**
  - One run is one seed.
  - The verdict is about the held-out split, not the task in the wild.
  - The preflight thresholds are heuristics.
- **No telemetry.** rlsmith sends nothing anywhere.

## Development

```bash
uv sync
uv run pytest            # CPU: unit tests, vendored-code integrity, tiny-model end to end
uv run ruff check . && uv run ruff format --check .
```

nanoserve's `rl/` and the `server/` modules it imports are vendored
unchanged in `src/rlsmith/_vendor/nanoserve/`, at the commit in
`VENDORED.json`. The only edit is a rewrite of their top-level imports, and
`tests/test_vendor.py` checks every file against the pinned upstream bytes.
Re-vendor with `uv run python scripts/vendor.py --repo <nanoserve clone> --sha <sha>`.

## License and money

MIT. rlsmith is a free, non-commercial open-source project. It has no paid
tier, no hosted service, and accepts no sponsorships or donations.
