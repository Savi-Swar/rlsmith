# rlsmith against TRL's GRPO on GSM8K: the rehearsal on Kaggle's 2x T4 (unscored)

**Status:** an UNSCORED session. It ran on 2027-01-02; what it recorded is in
the last section. Every other section is the plan as it was written before the
run. It makes no prediction, and nothing in it will be a figure for the
README.

Kernel: `scripts/kaggle_h2h.py`, mode `rehearsal`.
`python scripts/kaggle_h2h.py prepare rehearsal <full-sha>` writes the
kernel directory `rlsmith-h2h-rehearsal` for a pushed commit and prints the
push command. It does not push.

## What it is for

SPEC.md's M4 and M5 compare rlsmith with a named baseline: Hugging Face
TRL's `GRPOTrainer` on the same task, model, batch and GPUs. The comparison
itself is planned as three scored sessions (below). TRL has never run in
this project on a GPU, so a prediction frozen now would be a guess about a
program that may not start. This session runs both arms once, briefly, to:

- find out how TRL's GRPO runs on two 15 GB T4s at this batch: under its
  default two-process launch, or only in a smaller configuration;
- time a TRL step and its rollout, and an rlsmith step in the same session,
  so the scored prediction can be written from numbers;
- run every part of the scored session's code once: the install of both
  tools at pinned versions, both trainings, both saved models, the shared
  evaluation, the per-step logs, the record after every part and the
  self-stop.

The scored prediction and its scorer are written after this session's
record exists, in their own pull request.

## What runs

The bundled math example: GSM8K, `Qwen/Qwen2.5-0.5B` (the example's model,
the base model and not the Instruct one), seed 3, rlsmith first. Seed 3
is none of the scored sessions' seeds (0, 1 and 2), so whatever the
prediction takes from this record comes from a run on another seed.

| Part            | What                                                                                                                                             | Cap   |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ | ----- |
| `install`       | a fresh venv; `pip install git+<repo>@<sha>`; `pip install trl==1.21.0`; the repo at `<sha>` for the two bench scripts; the GPU and version check | 600 s |
| `eval_base`     | `rlsmith init task_math --example math`; the base model on the first 100 held-out problems, greedy (`bench/h2h_eval.py`)                         | 180 s |
| `train_rlsmith` | `rlsmith train task_math/task.py --minutes 4 --seed 3 --eval-limit 100`                                                                          | 480 s |
| `eval_rlsmith`  | rlsmith's saved model on the same 100 problems, by the same evaluator                                                                            | 180 s |
| `train_trl`     | `bench/trl_arm.py`: TRL's GRPO on the same task, 240 s of training steps, then its saved model                                                   | 480 s |
| `eval_trl`      | TRL's saved model on the same 100 problems, by the same evaluator; then rlsmith minus TRL, paired                                                | 180 s |

If a TRL configuration fails, the next one is tried as `train_trl_2`, and so
on (see below); each attempt has the 480 s cap.

The session stops itself at 1,740 s (`session_s`: each part's cap shrinks to
what is left), and a timer kills it 60 s later: 1,800 s, 0.5 GPU hours at
most. The parts at their caps add up to 2,100 s, so a session in which every
part runs to its cap is cut short, and the record says which part was.

Expected, from the math rehearsal's times (`docs/mathcode_rehearsal_t4.md`:
install 143 s, 300 problems scored in 24 s) and guesses for what TRL adds:
install 240 s, `eval_base` 50 s, `train_rlsmith` 270 s, `eval_rlsmith` 25 s,
`train_trl` 310 s, `eval_trl` 25 s: 920 s, 0.26 GPU hours. One failed TRL
configuration adds an estimated 120 s: 0.29 GPU hours.

## How TRL is run

- **Version:** `trl==1.21.0` (the latest on PyPI on 2026-12-30), pinned in
  the kernel, in `bench/trl_arm.py` and in this repo's dev dependencies, so
  CI runs the same version. The install part fails if another version is
  installed, or if installing TRL moved `transformers` outside rlsmith's own
  pin. rlsmith itself does not depend on TRL.
- **Driver:** `bench/trl_arm.py` does what TRL's own `trl grpo` script does:
  `GRPOTrainer` with the model given by name, a reward function, a dataset
  with a `prompt` column, `train()`, `save_model()`. Rollouts are TRL's
  default: Hugging Face `generate` in the training process (no vLLM).
- **Two GPUs:** TRL 1.21.0's `GRPOTrainer` refuses to start with two GPUs
  visible to one process, and `trl grpo` launches `torchrun` with one
  process per GPU. So TRL's own default on this box is two processes, each
  with a full copy of the model on its own T4, each generating and training
  half of every step's completions. The kernel launches
  `python -m torch.distributed.run --local_addr 127.0.0.1 --nproc_per_node 2`
  (`--local_addr` only names the loopback address the two processes meet
  on).
- **Whether it fits is not known.** Full fine-tuning in fp32 with AdamW
  holds the weights, the gradients and two moments (about 8 GB for 0.5B
  parameters) before any activation, and TRL also generates on the same
  card. rlsmith's trainer card peaked at 11.9 GB on this example with 4
  rows per forward pass. So the rehearsal tries these in order and stops at
  the first that trains and saves its model:

  | Configuration | Processes | Completions per forward pass | Forward passes per step |
  | ------------- | --------- | ---------------------------- | ----------------------- |
  | `ddp2-b8`     | 2         | 8 (TRL's default)            | 16 on each GPU          |
  | `ddp2-b4`     | 2         | 4                            | 32 on each GPU          |
  | `gpu1-b8`     | 1 (GPU 0) | 8                            | 32                      |
  | `gpu1-b4`     | 1 (GPU 0) | 4                            | 64                      |

  Every one of them is 256 completions per optimizer step. An attempt that
  runs out of time ends the search (a smaller batch is no faster). Each
  attempt's exit code, log tail, steps and peak memory are recorded. The
  scored sessions use one configuration, fixed from this record before the
  prediction is frozen; until then `scored` names `ddp2-b8`.

## Settings held equal

`bench/trl_arm.py` sets every knob both tools have to rlsmith's value
(`tests/test_trl_arm.py` checks them against rlsmith's own defaults and
against the vendored trainer):

| Setting                         | Both arms                                             | TRL's own default |
| ------------------------------- | ----------------------------------------------------- | ----------------- |
| Task, training rows, prompt text | the math example; the text rlsmith's trainer tokenizes | n/a               |
| Reward                          | the task's reward, on the completion cut as rlsmith cuts it | n/a          |
| Prompts x completions per step  | 32 x 8, one optimizer step per rollout                | 8 completions     |
| Completion length limit         | 512 tokens                                            | 512               |
| Sampling                        | temperature 1.0, top-p 1.0, no top-k                  | the same          |
| Learning rate                   | 3e-6, constant                                        | 1e-6, linear decay |
| AdamW                           | betas (0.9, 0.99), weight decay 0                     | betas (0.9, 0.999) |
| Loss                            | Dr. GRPO: sum over tokens / (512 x 256)               | `dapo`            |
| Advantage                       | reward minus the group's mean, not divided by its std | divided by the std |
| Clip, KL weight, gradient clip  | 0.2, 0, 1.0                                           | the same          |
| Training precision              | fp32 weights, fp16 autocast, gradient checkpointing   | bf16 autocast     |
| Step cap                        | 200 (not reached in the budget)                       | by epochs         |
| Held-out evaluation             | rlsmith's evaluator, greedy, the same items, a fresh process per model | n/a |

## Settings that differ, and which arm each favours

- **The rollout engine** is the difference being measured (M4): rlsmith
  generates with its paged engine in fp16 on the second GPU; TRL generates
  with `generate` from the fp32 training weights on each training GPU.
- **Use of the two GPUs.** rlsmith trains on one GPU and rolls out on the
  other. TRL trains and rolls out on both. Each is the tool's own way to
  use the box.
- **Budget: favours TRL.** rlsmith's `--minutes` covers its training steps
  and its final evaluation: it stops once another step, plus a reserve of
  1.5 times the base evaluation's seconds plus 30 s, would pass the budget.
  TRL's budget is the same number of seconds for training steps alone, by
  the same rule with no reserve. In a scored session the reserve is an
  estimated 185 s of the 2,400.
- **Stop texts: a change to TRL, in its favour.** The math prompt is a
  question-and-answer template, and a completion ends at the next
  "Question:". rlsmith's engine stops there. TRL accepts `stop_strings` but
  does not hand `generate` the tokenizer that applying them needs, so as
  shipped every completion would run to EOS or 512 tokens, and TRL would
  generate and train on text the reward never reads. The arm hands
  `generate` the tokenizer (one line, `stopping_generate`). What remains:
  TRL's completion keeps the stop text and one EOS token and trains on
  them; rlsmith cuts just before the stop text. TRL as shipped
  (`--no-stop`) is not part of this session.
- **Token counts: favour TRL slightly.** TRL's tokens per second count the
  stop text and the EOS; rlsmith's count the tokens it keeps.
- **Rows with no signal: favours rlsmith.** rlsmith skips the forward and
  backward pass for a group whose completions all scored the same (their
  gradient is zero). TRL runs them. This is part of what the step ratio
  measures.
- **Rows per forward pass.** rlsmith 4 (its default), TRL 8 per GPU (its
  default) unless the rehearsal shows it does not fit.
- **Precision: favours TRL against its own default.** TRL's default is bf16
  autocast, which a T4 has no fast path for; the arm uses fp16, as rlsmith
  does.
- **Which prompts each step sees.** rlsmith draws 32 training rows at
  random each step; TRL walks a shuffled pass over the training set. The
  same seed number gives different random streams in the two tools.
- **TRL's algorithm settings are moved off its defaults** (the table
  above) so the two arms run the same update. TRL with its own defaults is
  not part of this session.

## What the record holds

`out/final.result.json`, rewritten after every part:

- `parts`: each part's exit code, seconds, end time, and each GPU's peak
  memory during it (from `nvidia-smi`, the same way for both arms);
- `versions`: torch, transformers, TRL, accelerate, datasets and rlsmith as
  installed; `sha`: the rlsmith commit;
- `base`: the base model's held-out summary, the count solved, every item's
  0 or 1, and a hash of the item keys;
- `arms.rlsmith`: its run summary and config, per-step series (seconds,
  wall time, rollout seconds and tokens, reward, completion length, groups
  learning, rows trained), its memory per GPU, the shared evaluation of its
  saved model with the paired 95% interval against the base model, and
  whether rlsmith's in-run evaluations solved exactly the items the shared
  evaluation did;
- `arms.trl`: each attempt (configuration, exit code, log tail, an
  out-of-memory flag, steps, memory), the configuration that ran, its
  config (every GRPOConfig argument, the generation settings, the process
  count), per-step series (seconds, wall time, each step's rollout seconds
  on the slower process, completion tokens, reward, the share of
  completions that hit the length limit), each process's peak memory, and
  the shared evaluation of its saved model;
- `rlsmith_minus_trl`: the paired difference on the same held-out items
  with its 95% interval.

## The scored sessions this rehearses

Not allocated, and no prediction is frozen for them yet. Mode `scored`, one
session per seed (0, 1, 2), each with one rlsmith arm and one TRL arm on
that seed, so a failed session loses one seed. The order alternates: seed 0
rlsmith then TRL, seed 1 TRL then rlsmith, seed 2 rlsmith then TRL.

- rlsmith's arm is the frozen 1-seed math mode of `scripts/kaggle_json.py`
  (`docs/math_t4.md`): `--minutes 40`, all 1,319 GSM8K test problems,
  rlsmith's defaults otherwise. A test compares the two command lines.
- TRL's arm: 2,400 s of training steps.
- The base model is evaluated once per session on all 1,319 problems.
  Greedy decoding should give the same answers in every session; the record
  holds every item's 0 or 1 so the three can be compared.
- Caps: install 900 s, the base evaluation 600 s, each training 3,000 s,
  each evaluation 600 s. The session stops itself at their sum,
  900 + 600 + 2 x 3,000 + 2 x 600 = 8,700 s, and the timer kills it at
  8,760 s: 2.44 GPU hours a seed at most, 7.3 for the three.
- Expected a seed, from the math rehearsal's times: install 240 s, the base
  evaluation 140 s, `train_rlsmith` 2,530 s, `train_trl` 2,470 s, each
  evaluation 120 s: 5,620 s, 1.57 GPU hours; 4.7 for the three.

## What stays untested until it runs

On CPU, CI runs the pinned TRL through `bench/trl_arm.py` on a tiny random
model, as one process and as two under `torchrun`, with and without stop
texts, and runs the shared evaluation on TRL's saved model. The kernel is
run against a fake shell in both modes and all three orders. Not covered by
any of that:

- TRL on a GPU at all: its memory, fp16 autocast with fp32 weights, the two
  processes on two cards;
- `generate` with stop texts on the real tokenizer (whole words, not single
  bytes) and a batch of 128 prompts per GPU;
- rlsmith's engine loading the fp32 model TRL saves, on a GPU;
- the two tools' installs in one venv on Kaggle's image, and the clone of
  the repo there;
- every time in this document.

## Outcome (2027-01-02): every part ran; unscored

Kernel `rlsmith-h2h-rehearsal` version 1, accepted at 09:26Z, waited in
Kaggle's queue until between 11:36Z and 11:42Z, and ended COMPLETE. It
installed `a547c652e4f7439c9abd1d8eb3cd8dfd4da68024`. The kernel log ends at
750.9 s (about 0.21 GPU hours of the 0.5 allowed). The record is
`results/trl_h2h_rehearsal.json` (the kernel's `out/final.result.json`, byte
for byte) and the log `results/trl_h2h_rehearsal.log`. Figures here are
rounded against rlsmith: its gains and speed-ups down, its costs up, and
TRL's and the base model's in their own favour.

**TRL's configuration:** `ddp2-b8`, the first one tried, trained and saved its
model. Nothing ran out of memory. Its two cards peaked at 12,627 and 12,611
MiB; rlsmith's training card at 11,191 MiB and its rollout card at 4,033 MiB.
The scored sessions use `ddp2-b8`.

| On the steps both ran (4)                     | rlsmith | TRL    | rlsmith's speed-up |
| --------------------------------------------- | ------- | ------ | ------------------ |
| Whole step, mean                              | 43.0 s  | 42.2 s | 0.98x              |
| Rollout, mean (TRL: its slower process)       | 22.6 s  | 30.1 s | 1.33x              |
| Rollout, tokens per second                    | 2,586   | 1,512  | 1.71x              |

- **rlsmith's whole step was no faster than TRL's.** Its rollouts were, but
  outside the rollout its steps took 20.5 s on average and TRL's 12.0 s: TRL
  trains on both cards, and rlsmith on one while the other waits.
- **The tokens-per-second figure is helped by longer completions.** rlsmith's
  averaged 227.6 tokens over those steps and TRL's 177.9.
- In the 4 minutes, rlsmith ran 4 steps and TRL 5.

**Held-out, the first 100 GSM8K test problems:** base 34 solved, rlsmith 44
(+0.10, 95% 0.00 to +0.21), TRL 42 (+0.08, 95% -0.01 to +0.17). rlsmith minus
TRL is +0.02 (95% -0.09 to +0.13). None of these is a clear difference, and a
run this short was not meant to show one. rlsmith's in-run evaluations solved
exactly the items the shared evaluation did, base and tuned.
