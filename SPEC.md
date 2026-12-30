# rlsmith: spec v0.1 (draft, 2026-12-24)

**Status:** Phase 1, the spec. Every product call in it is in
[DECISIONS.md](DECISIONS.md); Savi signed them as their defaults on
2026-12-29, except the PyPI release (D-R-1). The name itself is one of
those calls (D-P-1).

**One line:** `pip install rlsmith`, hand it a dataset and a reward function,
and it tells you whether reinforcement learning can improve a small open model
on your task. Then it does it on a free GPU, proves the gain on held-out data
against the base model, and serves the result behind an OpenAI-compatible
endpoint.

## 1. Why this, and why it is different

RL post-training of small models on verifiable rewards (RLVR, GRPO) is the
most active part of open post-training. The tooling for it is good at one
thing, running the training loop, and leaves the rest to the user:

- whether RL can work on a task at all;
- whether the reward can be gamed;
- whether the rising reward curve is a real gain on data the model never
  trained on.

TRL's `trl grpo`, Unsloth's notebooks and OpenPipe's ART all end at a
checkpoint and a reward curve. Section 7 has the full comparison.

**rlsmith's wedge is the honest loop around the trainer.** It's what Savi's
portfolio is already known for: systems that check their own work.

1. **`rlsmith check` (preflight):** a few minutes on the GPU before any
   training. It samples the base model on your prompts and reports:
   - pass@1 and pass@8;
   - the fraction of prompts whose 8 samples get _different_ rewards. GRPO
     learns only from those prompts: a group with equal rewards has zero
     advantage;
   - the reward's spread;
   - a set of probes that try to game the reward: six fixed strings
     (empty, `0`, a boxed zero, `{}`, `null`, a function that does
     nothing), the prompt copied back, and the first half of the model's
     own sample.

   It ends with one verdict: **GO**, **TOO HARD** (almost no group has a
   success to learn from), **TOO EASY** (nothing left to gain), or **REWARD
   LOOKS GAMEABLE** (a probe scores well). An estimate of the time per
   training step is planned and not built (section 11).

2. **Every run ends in a verdict, not a curve.**
   - The tuned model and the base model are evaluated greedily on the same
     held-out items.
   - The gain gets a paired bootstrap 95% interval, and the run is labelled
     **IMPROVED**, **NO CLEAR CHANGE** or **WORSE** by a rule fixed before
     training.
   - **Reward-hacking flags** are attached: the training reward rose but
     the held-out score didn't; completion length drifted; completions hit
     the token limit (truncation); the reward and the held-out metric
     disagree; completions collapse to one answer.
3. **One command, free hardware.** `rlsmith train task.py` runs on Kaggle's
   free 2x T4 or one consumer CUDA card. It uses nanoserve's paged engine for
   rollouts. nanoserve measured it at 1.86x Hugging Face `generate` in its
   rollout bench, and at 1.73x on rollouts and 1.34x on whole steps inside
   a GRPO loop (nanoserve `docs/rl_s1_t4.md`, at nanoserve 4db1d7e, not
   re-measured on the vendored f6e6c13), with a 0.29 s in-place weight
   sync.
4. **The model you get is the model you serve.** `rlsmith serve` puts the
   tuned weights behind `/v1/completions` and `/v1/chat/completions` on the
   same engine the rollouts used. `rlsmith export` writes Hugging Face
   safetensors that vLLM, llama.cpp converters and transformers can read.

**What it is not:** it's not a cluster trainer, not a multi-turn agent
framework (v0.1), not a hosted service, and not a business (section 9).

## 2. The target user and their first 10 minutes

**Primary user:** a developer or student with a narrow, checkable task and
no RL background or GPU budget. For example:

- extract fields from text into JSON;
- answer domain questions with a checkable final answer;
- write a function that passes tests;
- produce SQL that returns the right rows.

They have, or can write in ten lines, a function that scores an output. They
know Python and `pip` and can open a free Kaggle or Colab notebook. They do
not want to learn TRL's config surface, pick a KL coefficient, or write
their own evaluation.

**Secondary user:** a researcher or student who wants a small, readable,
reproducible GRPO baseline with paired held-out evaluation built in. The
loop is about 500 lines of nanoserve's `rl/` code, vendored unchanged.

**The first 10 minutes** (Kaggle notebook, 2x T4, internet on):

```bash
pip install rlsmith                      # ~1 min: torch is already in the image
rlsmith init json-demo --example json    # writes json-demo/task.py and a README
cd json-demo
rlsmith check task.py                    # ~3-5 min: model download plus 64 prompts x 8 samples
```

```
model Qwen/Qwen2.5-0.5B-Instruct   prompts 64 x 8   T4 x2
pass@1 0.31   pass@8 0.72   learnable groups 0.66   reward mean 0.41 sd 0.33
probes: empty 0.00  zero 0.00  boxed-zero 0.00  empty-json 0.00  null 0.00  pass 0.00  echo 0.00  half 0.05
mean completion 61 tokens, truncated 2%; rollout 95.0 s (330 tok/s)
VERDICT: GO
```

(The figures above are illustrative, not measured.)

```bash
rlsmith train task.py --minutes 30       # stops at the budget, keeps every step's record
rlsmith report runs/latest               # report.md: verdict, interval, flags, samples
rlsmith serve runs/latest --port 8000    # OpenAI-compatible
```

Ten minutes gets them to a GO or NO-GO on their own task. Thirty to sixty
minutes gets them to a verdict and a served model. Section 6, M1, sets the
measured target.

## 3. The task interface (Python API)

A task is a Python file that defines `task`:

```python
# task.py
import rlsmith as rs

task = rs.Task(
    name="invoice-json",
    # rows: a JSONL path, a list of dicts, a Hugging Face dataset id, or a
    # callable split -> iterable of dicts
    data="invoices.jsonl",
    heldout=0.2,  # or {"train": ..., "heldout": ...} explicit splits
    prompt=lambda row: [  # a string (raw completion) or chat messages
        {"role": "system", "content": "Reply with JSON only."},
        {"role": "user", "content": row["text"]},
    ],
    reward=rs.rewards.json_fields(schema="schema.json", key="fields"),
    metric=None,  # held-out metric; defaults to reward >= 1
    max_tokens=256,
    stop=None,  # extra stop strings; EOS always stops
)
```

**The contract:**

- `reward(completion: str, row: dict) -> float` is a plain function. 1.0
  means solved; partial credit is allowed. It runs in the trainer process
  between rollout and update, so it must be fast: under about 10 ms per
  call, or 50 ms with the `processes=N` pool.
- `metric`, if given, is the held-out score. The verdict is computed on it,
  and it can be stricter than the reward. A reward that gives format credit
  and a metric of exact match is the standard way to catch hacking.
- The splits are deterministic. The held-out split is hashed and recorded in
  the run, so rerunning the evaluation reads the same items.

**Bundled rewards** (`rlsmith.rewards`):

| Reward                                                          | Scores                                                            | Notes                                                                                                           |
| --------------------------------------------------------------- | ----------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| `exact_number`, `boxed_math`                                    | the final numeric answer, or `\boxed{}` (nanoserve `rl/tasks.py`) | GSM8K-checked normalization                                                                                     |
| `json_valid`, `json_schema(schema)`, `json_fields(schema, key)` | parses / validates / per-field accuracy against the reference     | stdlib `json` plus `jsonschema`                                                                                 |
| `python_tests(tests_key, timeout=5)`                            | fraction of unit tests passing                                    | runs model code in a subprocess with time and memory limits: **not a security sandbox** (section 8) |
| `regex(pattern)`, `contains(...)`                               | format checks                                                     |                                                                                                                 |
| `combine(*rewards, weights=...)`, `gate(format, then=correct)`  | composition                                                       |                                                                                                                 |

## 4. The CLI surface

```
rlsmith init <dir> [--example json|math|code]   scaffold a task from an example
rlsmith check <task.py> [--model M] [--prompts 64] [--group 8]
rlsmith train <task.py> [--model M] [--minutes N | --steps N] [--out runs/<name>]
                        [--lr 3e-6] [--prompts 32] [--group 8] [--seed 0]
                        [--devices auto|cuda:0,cuda:1|cuda:0|cpu]
rlsmith eval <run> [--constrained] [--strict]    re-score the saved model
rlsmith report <run>                            write report.md and print the verdict
rlsmith serve <run|model> [--port 8000]         OpenAI-compatible server (nanoserve)
rlsmith export <run> <dir>                      HF safetensors + tokenizer, fp16
rlsmith examples                                list the bundled tasks and their measured results
```

**Defaults (D-T-1):**

- **Model:** Qwen2.5-0.5B-Instruct for chat-style tasks; Qwen2.5-0.5B base
  for the math example, matching nanoserve's measured runs.
- **Learning rate:** 3e-6, nanoserve session 1's calibrated rate.
- **Batch:** 32 prompts x 8 samples per step; temperature 1.0.
- **Algorithm:** Dr. GRPO normalization, no KL term, clip 0.2.
- **Evaluation:** held-out evaluation at step 0 and at the end.
- **Precision:** fp16 autocast. T4s have no bf16.

**Devices:**

- **Two GPUs:** the trainer on one, the engine on the other (Kaggle 2x
  T4). This is the measured path.
- **One GPU:** both are colocated. To be built and measured; it's the
  Colab and consumer-card path.
- **CPU:** a truncated model, for CI and a smoke test only.

**Run directory:**

```
runs/<name>/
  config.json      every argument, model revision, rlsmith + vendored nanoserve SHA
  split.json       held-out item hashes
  check.json       the preflight, if run
  steps.jsonl      one record per step, appended as each finishes (crash-safe)
  evals.jsonl      per-item 0/1 results for base and each evaluated checkpoint
  samples.jsonl    base vs tuned completions on 50 held-out items
  model/           final weights (HF safetensors, fp16) + tokenizer
  report.md        verdict, interval, flags, curves (text tables; no plotting dependency)
```

**The verdict rule (D-V-1), fixed in code and printed in every
report:**

- An item is **solved** when its metric is 1 or more. Partial credit is
  recorded but does not count here.
- Let d = the tuned model's share of held-out items solved minus the base
  model's, with a paired bootstrap 95% interval (2,000 resamples, seed 0;
  nanoserve `rl/evaluate.py`).
- **IMPROVED** if the interval's lower end is above 0.
- **WORSE** if its upper end is below 0.
- **NO CLEAR CHANGE** otherwise.

**The flags** never change the verdict. They are printed next to it.

- **Reward-metric gap:** the held-out *reward* rose by 0.10 or more while
  the verdict is not IMPROVED.
- **Train-heldout gap:** the training reward over the last 10% of steps
  rose by more than 0.15 over the first 10%, while d is not IMPROVED.
- **Length drift:** the tuned model's mean held-out completion length is
  below 0.5x or above 2x the base model's.
- **Truncation:** more than 20% of held-out completions hit `max_tokens`.
- **Collapse:** more than half of the sampled held-out completions (the
  first 50, empty ones included) are identical. With fewer than 10 sampled,
  the flag is not computed.

(Amended 2026-12-24 while building: the draft's "probe now scores well on
the tuned model" flag was dropped. Probes are fixed strings, so their reward
doesn't depend on the model; they belong to the preflight only. The
reward-metric gap and collapse flags replace it.)

## 5. The three bundled example tasks

Each example is a real task with a real reward, a pinned dataset and a
held-out split. Each has a result in the README produced by `rlsmith`
itself, on free hardware, with the command that reproduces it.

### 5.1 `json`: structured extraction (the quickstart)

- **Data:** a seeded, synthetic generator. It needs no licence and has no
  contamination.
  - Each record (an order, an event or a person) is drawn from typed
    fields: names, dates in mixed formats, amounts with currency, enums,
    optional fields, and lists.
  - The record is written into prose from about 40 templates, with
    distractor numbers, reordered facts and fields that are absent.
  - The model gets the prose and a JSON schema and must output the JSON.
  - The held-out split uses **different templates** and seeds from
    training, so the gain has to transfer to new phrasings.
- **Reward:** 0 if the output doesn't parse. Otherwise 0.1 for parsing and
  validating, plus 0.9 times the fraction of fields that exactly equal the
  reference after normalization (dates to ISO, amounts to cents, strings
  trimmed and case-folded for enums).
- **Metric:** exact match of the whole record (all fields right).
- **Why it's first:** completions are about 60-120 tokens, so steps are
  fast. Small instruct models fail it often in instructive ways (they
  invent absent fields, get dates wrong, wrap the JSON in prose), so there
  is headroom.
- **A free comparison no other tool ships:** nanoserve already has
  JSON-schema constrained decoding (`server/constrained.py`). The report
  shows four rows: base, base + constrained decoding, tuned, and tuned +
  constrained. This separates "learned the format", which constrained
  decoding gives for free, from "learned to extract", which only training
  gives.

### 5.2 `math`: GSM8K (zero-RL)

- **Data:** GSM8K train for training (7,473) and test for held-out (1,319),
  from OpenAI's repository (MIT). The files are sha256-pinned exactly as in
  nanoserve `rl/data.py`.
- **Reward and metric:** exact match of the last `\boxed{}`, else the last
  number (nanoserve `rl/tasks.py`, unchanged).
- **Model:** Qwen2.5-0.5B base. Base greedy accuracy is 0.381, 95% interval
  [0.355, 0.406], measured in nanoserve RL session 1 (PR 118).
- **Context:** SimpleRL-Zoo reports 36.7 -> 49.5 at this size with far more
  compute. nanoserve's session 2 (three seeds, 100 steps) will measure this
  loop. rlsmith's math example reruns a shorter budget through the product
  path and must land within that result's range; it is a check that the
  packaging didn't break the loop.

### 5.3 `code`: MBPP with unit tests

- **Data:** MBPP sanitized (427 problems, CC BY 4.0). The training split is
  its train and validation parts (~170 problems). Held-out is its test part
  (257).
  - HumanEval (164, MIT) is a second, out-of-distribution held-out set.
- **Reward:** the fraction of the problem's assert tests that pass, run in
  a subprocess with a 5 s wall limit, CPU and memory limits (memory on
  Linux), an empty environment and a temp working directory. Network is
  **not** blocked: that would need a sandbox the free notebooks don't
  offer.
  - If the code doesn't parse or define the named function, the reward
    is 0.
- **Metric:** all tests pass (pass@1, greedy).
- **Model:** Qwen2.5-0.5B-Instruct by default. Qwen2.5-Coder-0.5B-Instruct
  is the alternative if base pass@8 is too low (preflight decides; D-T-2).
- **Why:** code with tests is the canonical verifiable reward, and the
  subprocess reward stresses the reward-throughput path.

## 6. Success metrics

Each metric is measured by a script in `bench/`. Each scored run gets a
prediction written and frozen before it, in the style of Savi's other
projects. Targets are in D-M-1.

| #   | Metric                                                                                                                                              | Target                                                                                                                                                     | How measured                                                                                                |
| --- | --------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| M1  | **Time to first verdict on a free T4:** from a fresh Kaggle 2x T4 notebook, `pip install` to `rlsmith check` printing a verdict on the json example | <= 10 min                                                                                                                                                  | `bench/first_run.py` timestamps each stage in a clean Kaggle kernel; median of 3                            |
| M1b | **Time to first tuned model:** same notebook, through `train --minutes 30` and `report`                                                             | <= 45 min, verdict IMPROVED                                                                                                                                | same kernel                                                                                                 |
| M2  | **Held-out gain over the base model**, paired 95% interval, per example                                                                             | json: lower end > 0 and point gain >= +15 points exact-record; math: lower end > 0 within 2 GPU-h; code: point gain >= +3 points (reported whatever it is) | `rlsmith eval` on the frozen held-out split; 3 seeds for the README row                                     |
| M3  | **Install-to-result success rate in clean environments**                                                                                            | 100% of the matrix: ubuntu CPU smoke (CI, every push), macOS CPU smoke (CI), Kaggle 2x T4 (per release), one-GPU path (per release, once built)            | `rlsmith init --example json && rlsmith train --smoke` in a fresh venv / kernel; pass = exit 0 and a report |
| M4  | **Rollout and step speed vs TRL's default** (`trl grpo`, HF generate) on the same task, model and batch                                             | rollout >= 1.5x, step >= 1.2x (nanoserve measured 1.73x and 1.34x in the loop)                                                                                         | A B B A interleaved, same session                                                                           |
| M5  | **Gain per GPU-hour vs TRL** at an equal budget on the json task                                                                                    | report; no target                                                                                                                                          | same seeds, same eval                                                                                       |
| M6  | **Users (a bonus, not a goal):** PyPI downloads (pypistats), GitHub stars, issues and PRs from people other than Savi                               | tracked monthly in `docs/usage.md`, no target                                                                                                              | public counters                                                                                             |

Negative results are reported. If M2 misses on an example, the README says
so with the numbers.

## 7. Comparison with existing tools

|                                                 | rlsmith                               | TRL (`GRPOTrainer`, `trl grpo` CLI) | Unsloth                   | OpenPipe ART                     | verl / OpenRLHF          | Hosted RFT (Tinker, OpenAI RFT) |
| ----------------------------------------------- | ------------------------------------- | ----------------------------------- | ------------------------- | -------------------------------- | ------------------------ | ------------------------------- |
| Shape                                           | CLI + small library                   | library + CLI                       | library + notebooks       | client/server library            | cluster frameworks (Ray) | paid API                        |
| Target scale                                    | 0.5B run (1.5B unmeasured), 1-2 GPUs  | any                                 | 1.5B-20B in its RL guide, LoRA / QLoRA, one GPU | agents, LoRA + vLLM              | multi-GPU, multi-node    | any (their GPUs)                |
| Rollout engine                                  | nanoserve (own engine, in-place sync) | HF generate or vLLM                 | vLLM (fast inference)     | vLLM                             | vLLM / SGLang            | n/a                             |
| "Will RL work on this task?" preflight          | **yes**                               | no                                  | no                        | no                               | no                       | no                              |
| Held-out eval vs base with interval and verdict | **built in, every run**               | write your own                      | write your own            | write your own                   | scripts                  | partial                         |
| Reward-hacking flags                            | **yes** (gaps, length, collapse)      | no                                  | guidance in docs          | no                               | no                       | no                              |
| Serve the result                                | `rlsmith serve` (OpenAI API)          | no (its vLLM server is for training rollouts) | Unsloth Studio serves GGUF models (OpenAI API) | vLLM                             | no                       | yes (theirs)                    |
| Cost                                            | free                                  | free                                | free                      | free (plus a paid hosted option) | free                     | paid                            |

In the preflight, eval and flag rows, "no" and "write your own" mean
nothing built in was found in the tool's docs. TRL, Unsloth and ART were
re-read on 2026-12-30 (README.md, "How it compares", lists the pages and
what each does ship: TRL logs completion length and the clipped ratio,
Unsloth warns on truncated completions). Their source code was not
searched, and the verl / OpenRLHF and hosted columns were not re-read.

**Why someone would pick rlsmith:** they have a narrow task and a checker,
and they want to know quickly and honestly whether RL helps:

- a GO / NO-GO before spending GPU hours;
- a held-out verdict they can trust at the end;
- a served model;
- all of it in one `pip install` on a free GPU, without assembling TRL,
  vLLM, an eval script and a server.

**When to pick something else:**

- models above ~1.5B, or LoRA on 7B+: Unsloth;
- multi-turn agents with tools: ART, or verifiers;
- maximum throughput with vLLM, or multi-GPU and multi-node: verl,
  OpenRLHF, TRL + vLLM;
- you want someone else's GPUs: Tinker, OpenAI RFT.

**Honesty about speed:** nanoserve's measured edge in the RL loop is over HF
`generate`, which is TRL's default without vLLM. rlsmith has **not** been
measured against vLLM-backed rollouts. As a server, nanoserve measured 1.11x
vLLM on shared prefixes, but that is not an RL-loop number. The README must
not imply more.

## 8. Limits (v0.1)

- **Models:**
  - v0.1 supports what nanoserve's engine and weight sync support:
    Qwen2/Qwen2.5-architecture causal LMs.
  - Run end to end on Qwen2.5-0.5B-Instruct (the json example, Kaggle
    2x T4). The base Qwen2.5-0.5B (math) and the Instruct model on code
    have run through train and eval once, in an unscored rehearsal
    (docs/mathcode_rehearsal_t4.md). 1.5B is expected to fit two T4s in full fine-tuning, but
    that is unmeasured.
  - Llama-architecture support is a v0.2 item.
- **Full fine-tuning only:**
  - nanoserve's weight sync refuses LoRA engines today. LoRA with a
    merged-delta sync is the v0.2 route to 1.5-3B on one T4 (D-T-3).
  - Full fine-tuning in fp32 with AdamW needs ~16 bytes a parameter: 8 GB
    at 0.5B.
- **Hardware:**
  - NVIDIA CUDA only for training; tested on T4 (sm75, fp16, no bf16).
  - CPU only for smoke tests.
  - Apple MPS is not supported for training.
- **Tasks:** single-turn only. No multi-turn, tools or environments in v0.1.
- **Rewards run as local Python in the trainer process.** The code reward
  runs model-written code in a subprocess with time and memory limits, an
  empty environment and a temp directory, but with network access. That is **not a security sandbox**: run it
  in a disposable notebook or container. The README must say so before the
  quickstart. It is **not forgery-proof** either: the model's code shares
  an interpreter and a process with the tests, so an always-equal object,
  code that inspects the harness, or code that rewrites the process's
  output can pass without solving the problem. `rewards/code.py` lists the
  known ways (examples, not a complete list) and what the harness stops.
- **Statistics:**
  - One run is one seed; RL results vary by seed. Example results in the
    README use 3 seeds.
  - The verdict is about the held-out split, not the task in the wild.
  - The preflight thresholds are heuristics, calibrated on the three
    examples only.
- **No hosted service, no telemetry.** rlsmith sends nothing anywhere.
  Usage is counted only from public PyPI and GitHub numbers.
- **Kaggle's free tier:**
  - ~30 GPU-hours a week and sessions capped at 12 h.
  - A run longer than a session must be split by the user. `--minutes`
    and resumable checkpoints (v0.2) make that possible.

## 9. Constraints that shape the product

- **F-1 visa, no money (D-F-1, not optional):**
  - Free and open source (MIT).
  - No payments, paid tiers, ads, sponsorships, donations or bounties. No
    GitHub Sponsors and no `FUNDING.yml`.
  - No hosted service, no consulting, no company or LLC.
  - DECISIONS.md lists the things that could look like self-employment
    and must not be done.
- **No spending:**
  - Free GPUs only.
  - Kaggle hours are shared with nanoserve and logged in
    `~/Projects/notes/kaggle-gpu-ledger.md`. rlsmith gets its own small
    allocation from Control.
- **No accounts without Savi's own words:** the PyPI account and the v0.1
  release need Savi's OK, asked through Control. Until then, the install
  path is `pip install git+https://github.com/Savi-Swar/rlsmith`.
- **Reuse, not rewrite:**
  - nanoserve's `rl/` and the parts of `server/` it imports are vendored
    unchanged at a pinned SHA into `rlsmith/_vendor/nanoserve/`.
  - The only edit is a mechanical rewrite of the top-level imports
    (`server.` and `rl.` to the vendored package path).
  - A test checks every vendored file against the upstream blob at the
    pinned SHA, with that rewrite reversed (D-S-1).

## 10. Architecture

```
rlsmith/
  cli.py          argparse subcommands (no extra CLI dependency)
  task.py         Task, data loading, deterministic splits, prompt rendering (chat template)
  rewards/        math.py (re-exports nanoserve rl/tasks), json.py, code.py, compose.py
  preflight.py    pass@k, learnable fraction, probes, verdict (step-time estimate: planned)
  trainer.py      adapter: Task -> the vendored GRPOTrainer (its reward_fn and Problem shape)
  evaluate.py     greedy held-out eval, paired interval, verdict, flags
  report.py       report.md from the run directory
  export.py       HF safetensors + tokenizer
  serve.py        the vendored nanoserve OpenAI server on the run's weights
  devices.py      auto device plan: two GPUs / one GPU / CPU
  examples/       json (generator + templates), math (GSM8K), code (MBPP + HumanEval)
  _vendor/nanoserve/  rl/ + the server/ modules it imports, pinned; VENDORED.md
bench/            first_run.py (M1/M3), trl_compare.py (M4/M5), prediction docs
scripts/vendor.py re-vendors from a nanoserve SHA and rewrites the imports
tests/            unit tests (CPU), vendor-integrity test, CPU smoke on a tiny model
```

**Build order:**

1. The scaffold, with CI and the vendor tool.
2. The Task API, rewards and the json generator, all CPU-testable.
3. Evaluate, verdict, report.
4. Preflight.
5. The trainer adapter, with a CPU smoke on a truncated model.
6. Serve and export.
7. The first Kaggle run of the json example, with a prediction frozen first.
8. The math and code examples.
9. The one-GPU path.
10. v0.1 on PyPI, only after Savi's OK.

## 11. Build status (updated 2026-12-30)

This spec is the target. What exists today:

**Built and tested on CPU:**

- `init`, `check`, `train`, `eval`, `report`, `serve`, `export`,
  `examples`;
- the Task API and every bundled reward;
- the json, math and code examples (data, prompts, rewards);
- the verdict rule and flags;
- the constrained-decoding rows for JSON tasks;
- the vendored nanoserve code, with its integrity checks.

**Checked once on CPU with the real Qwen2.5-0.5B-Instruct:** `check` on the
json example, base against constrained decoding on 12 held-out items, and
the saved model behind `serve`.

**Run on Kaggle's 2x T4 (json example, Qwen2.5-0.5B-Instruct):** an
unscored rehearsal and a 1-seed scored session through the whole path,
serve included (docs/json_t4.md), and a 3-seed session through train and
eval (docs/json_seeds_t4.md).

**Run once on Kaggle's 2x T4, unscored (math on Qwen2.5-0.5B, code on
Qwen2.5-0.5B-Instruct):** check, a short train and `eval --strict` for
each (docs/mathcode_rehearsal_t4.md).

**Not built yet:**

- a Hugging Face dataset id as `data` (paths, rows and callables work);
- the `processes=N` reward pool;
- the step-time estimate in `check`'s output;
- `runs/latest`;
- HumanEval as a second held-out set for the code example;
- the `bench/` scripts for M1, M4 and M5.

**Not run yet:**

- scored math and code sessions (each has only the unscored rehearsal);
- the one-GPU path.
