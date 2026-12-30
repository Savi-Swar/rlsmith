# The json example on two T4s: the first GPU sessions

rlsmith's first runs on a real GPU. They take the json example through the
product path a user follows on Kaggle's free 2x T4: `pip install`,
`rlsmith check`, `rlsmith train`, `rlsmith eval`, `rlsmith serve`.

The kernel is `scripts/kaggle_json.py`, pinned to a commit. Budget: 1.5
Kaggle hours in the week of 2026-12-26 (Control's allocation; each session
is logged in the shared ledger before its push).

## Session 1: the rehearsal (unscored, exploratory)

**No prediction is scored on this session.** Nothing in rlsmith has run on a
GPU yet, so its job is to find what breaks and to measure what a prediction
needs.

**What it runs** (`MODE=rehearsal`, seed 0, session cap 25 min):

1. **install:** a fresh venv and `pip install git+<repo>@<sha>`, then a
   check that the installed torch sees both GPUs; the part fails if it sees
   fewer.
   - The kernel installs with pip, not `uv pip`: uv would apply this repo's
     CPU-only torch source to the install.
   - It installs torch 2.16.0+cu132 (CUDA 13.2). nanoserve's Kaggle
     sessions ran torch 2.15.0+cu132 on the same T4s, so the driver was
     known to take a CUDA 13.2 build.
2. **check:** `rlsmith init` and `rlsmith check` on 64 prompts x 8 samples.
3. **train:** `rlsmith train --minutes 8 --eval-limit 100`.
   - base and tuned are scored on the first 100 held-out items, each plain
     and under schema-constrained decoding;
   - the training budget is 8 minutes.
4. **eval:** `rlsmith eval --constrained --strict` re-scores the base and
   saved models, plain and constrained, and fails if any item is solved in
   one and not the other. This has only ever run on CPU; fp16 on a GPU may
   not repeat exactly, and the rehearsal is where that shows.
5. **serve:** `rlsmith serve` on the saved model answers one chat request.

**What it measures:**

- minutes from the start of the install to the first verdict (metric M1 in
  SPEC.md);
- whether every part exits 0 on Kaggle's image (M3);
- seconds per GRPO step at 32 prompts x 8, and peak GPU memory on each
  card;
- the base model's held-out accuracy, plain and constrained, on 100 items;
- whether the training reward moves at the default learning rate (3e-6) in
  the steps 8 minutes allow.

**What it may change before the scored session:**

- Bugs it finds get fixed.
- The learning rate or batch may change, but only from _training_ reward
  and step time, never from a held-out number.
- The held-out numbers it prints are used for one thing: placing the
  prediction's bands.

### What the rehearsal measured (2026-12-29)

Kernel `rlsmith-json-rehearsal` v1 at 6ea8fb9b956ab99fce826ba10ba82b3dfd75168c,
seed 0, on Kaggle's 2x T4 (driver 580.178.04, Python 3.13.16, 4 CPUs). It
waited about 90 minutes in Kaggle's queue, then ran 12.9 minutes; the kernel
log ends at 778 s. Every part exited 0.

| Part    | Seconds | Ended at (min) | Result                                                                |
| ------- | ------: | -------------: | --------------------------------------------------------------------- |
| install |     233 |            3.9 | torch 2.16.0+cu132, CUDA 13.2, 2 devices                              |
| check   |      36 |            4.5 | **GO**: pass@1 0.12, pass@8 0.41, learnable groups 0.98, probes all 0 |
| train   |     460 |           12.1 | 21 steps in the 8-minute budget; verdict IMPROVED                     |
| eval    |      34 |           12.7 | matches the training run item by item, all four rows                  |
| serve   |       8 |           12.9 | one chat completion answered                                          |

- **Held-out, first 100 items:** base 0.24, constrained base 0.45, tuned
  0.68, tuned constrained 0.68. Tuned minus base +0.44 (95% +0.33 to
  +0.55). Constrained base minus base +0.21 (+0.13 to +0.29). Tuned minus
  constrained base +0.23 (+0.13 to +0.34). No flags.
- **Training:** reward mean 0.73 at step 0, 0.95 to 0.98 from step 10;
  training accuracy 0.09 at step 0, 0.68 to 0.86 in the last five steps.
  Groups with a learning signal fell from 32 of 32 to 8. Mean completion
  length rose from 63 to 70 tokens.
- **Step time** 32 s at the first step, 13.5 to 18.6 s from step 10 (32
  prompts x 8). **Peak memory:** 10.3 GB on the training card, 2.9 GB on
  the rollout card.
- **fp16 on a GPU repeats:** `rlsmith eval --strict` re-scored all four
  rows from the saved model and matched every item.
- **Noise in the logs, not a failure:** every Python start in the fresh
  venv prints `Error in sitecustomize ... No module named 'wrapt'` (Kaggle's
  image customizes Python startup; the venv lacks that module).
- **Nothing changes before the scored session.** No bug turned up, and the
  training reward rose at the default learning rate, so the batch and the
  learning rate stay.

## Session 2: the scored run

The prediction below was written after the rehearsal and frozen before the
run. Its bands were placed from the rehearsal's held-out numbers, as
session 1 allowed, and from nothing else. The scorer is
`bench/json_t4_summary.py`. A verifier read it before the pin.

**What it runs:** `scripts/kaggle_prepare.sh scored <sha> 1`, so
`MODE=scored`, seed 1 (the rehearsal used 0), session cap 55 min. The same
five parts, with `--minutes 30` and all 300 held-out items. The commit is
the one the tag `json-t4-pin` names.

### The prediction

| #   | Item                                | Predicted                                                   | Field the scorer reads                       |
| --- | ----------------------------------- | ----------------------------------------------------------- | -------------------------------------------- |
| 1   | Verdict                             | **IMPROVED**                                                | `summary.verdict`                            |
| 2   | Tuned minus base                    | between **+0.30 and +0.70** (share of the 300 items solved) | `summary.diff`                               |
| 3   | Constrained base minus base         | between **+0.10 and +0.32**                                 | `summary.constrained.constrained_alone.diff` |
| 4   | Outcome                             | **training beats constrained decoding**                     | `summary.constrained` (rules below)          |
| 5   | M1, install to first verdict        | at most **10.0 min**                                        | `first_verdict_min`                          |
| 6   | M1b, install to the end of training | at most **40.0 min**                                        | `parts.train.t_end_min`                      |
| 7   | Reproducibility                     | `rlsmith eval --constrained --strict` **exits 0**           | `parts.eval.rc`                              |
| 8   | Ran as planned                      | all five parts **exit 0**                                   | `parts.*.rc`                                 |

Every band includes its ends.

**The three outcomes** (item 4), decided in this order:

1. **Constrained decoding alone wins:** the constrained base solves at
   least as many held-out items as the tuned model decoding freely. That
   would mean that on this task the free decoder gives what 30 minutes of
   training gives, and the README will say so.
2. **Training beats constrained decoding:** the paired 95% interval of
   tuned minus constrained base is above 0.
3. **Training ahead of constrained decoding, not clearly:** anything else.

**Why these bands:**

- The base model decodes greedily, so its 300-item accuracy doesn't depend
  on the seed. Its first 100 items scored 0.24 (95% 0.16 to 0.32).
- Thirty minutes allow about five times the rehearsal's 21 steps.
  Training accuracy was still rising at step 21, and the share of groups
  with a learning signal was falling (8 of 32), so the gain may level off.
  The band on item 2 runs from below the rehearsal's +0.44 to well above it.
- Item 3 involves no training. Its band is the rehearsal's 95% interval
  (+0.13 to +0.29), widened by 0.03 on each side.
- Item 5: the rehearsal took 4.5 min, and SPEC.md's M1 target is 10.
- Item 6: the train part takes about its budget (460 s for 8 minutes), so
  about 4.5 + 30 + 1 min. SPEC.md's M1b target is 45.

**When the session is void.** The scorer scores nothing and the session
can't be rerun without a dated addendum here and another verifier pass if:

- the kernel didn't run the pinned commit, `MODE=scored` or seed 1;
- install, check or train didn't exit 0;
- the verdict isn't on all 300 held-out items, or the constrained summary
  is missing.

Eval and serve failures don't void the session; they miss items 7 and 8.

**The result is only a hit or a miss on each item.** No later number
changes these bands; a correction is a dated addendum below.

## Limits

- **One seed and one 30-minute budget.** It's a first data point for the
  README's json row. The 3-seed row in SPEC.md (M2) needs a later
  allocation.
- **The held-out items share a generator with training** (different
  templates and seeds). A gain is a gain on unseen phrasings of the same
  three record kinds, not on other extraction tasks.
- **The bands come from 100 items of one rehearsal.** The base model's 300
  items may score differently from its first 100.

## Session 2 outcome (2026-12-29): 7 of 8

Kernel `rlsmith-json-scored` v1 at the pinned commit
736947fe8294db7267a1744ed626aef494434151, `MODE=scored`, seed 1, Kaggle 2x
T4. Kaggle refused the first push (the account's limit of two GPU sessions
was in use), so it was pushed at 20:03:47Z, waited in the queue, started
between two status polls at 20:34Z and 20:39Z, and ran 34 minutes. The
kernel log ends at 2,043 s (about 0.57 GPU hours; 1.5 h allocated, about
0.78 h used by both sessions). The record is
`results/json_t4_scored.json`, the kernel log
`results/json_t4_scored.log`, and the pinned scorer's output
`results/json_t4_scored.score.json`.

**The scorer: VALID, 7 of 8 items hit.**

| #   | Item                                  | Predicted                           | Measured                                                                                        | Hit    |
| --- | ------------------------------------- | ----------------------------------- | ----------------------------------------------------------------------------------------------- | ------ |
| 1   | Verdict                               | IMPROVED                            | IMPROVED                                                                                        | yes    |
| 2   | Tuned minus base                      | +0.30 to +0.70                      | **+0.717** (95% +0.667 to +0.770)                                                               | **no** |
| 3   | Constrained base minus base           | +0.10 to +0.32                      | +0.193 (95% +0.147 to +0.240)                                                                   | yes    |
| 4   | Outcome                               | training beats constrained decoding | training beats constrained decoding: tuned minus constrained base +0.523 (95% +0.470 to +0.587) | yes    |
| 5   | M1, install to first verdict          | at most 10.0 min                    | 3.1 min                                                                                         | yes    |
| 6   | M1b, install to the end of training   | at most 40.0 min                    | 32.95 min                                                                                       | yes    |
| 7   | `rlsmith eval --constrained --strict` | exits 0                             | exits 0; all four rows match item by item                                                       | yes    |
| 8   | All five parts                        | exit 0                              | all exit 0                                                                                      | yes    |

**Item 2 is a miss.** The gain was above the band's top end, +0.717 against
+0.70. The band was placed from 100 held-out items of one rehearsal that
trained for 8 minutes (+0.44 there), and this run trained for 30. The
prediction did not expect the gain to go this high.

**Held-out, all 300 items:** base 0.243, constrained base 0.437, tuned
0.960, tuned constrained 0.960. No flags. Constrained decoding adds nothing
to the tuned model: both tuned rows solve the same share.

**The parts:** install 153 s (ended at 2.6 min), check 33 s (GO at 3.1
min: pass@1 0.16, pass@8 0.55, learnable groups 1.0, highest probe 0.012),
train 1,791 s (the 30-minute budget ran out at 163 steps), eval 50 s, serve
8 s; 33.9 min in all. Median step 8.7 s (31 s at the first step). Peak
memory 10.7 GB on the training card, 3.1 GB on the rollout card.

### Post hoc: when training stopped teaching (not predicted, not scored)

Read from the training steps after the run, for choosing the next run's
step budget. Each step samples 32 prompts x 8. Ranges are rounded
outward, so each contains every step's value.

| Steps  | Training accuracy, median (range) | Groups with a learning signal, of 32, median (range) |
| ------ | --------------------------------- | ---------------------------------------------------- |
| 0-19   | 0.59 (0.17 to 0.81)               | 19 (11 to 32)                                        |
| 20-39  | 0.85 (0.76 to 0.95)               | 10 (3 to 16)                                         |
| 40-79  | 0.94 (0.80 to 0.99)               | 3 (0 to 7)                                           |
| 80-162 | 0.99 (0.89 to 1.00)               | 2 (0 to 7)                                           |

GRPO learns nothing from a group whose eight samples all score the same.
From step 40 on, a median of 2 or 3 of the 32 groups had anything to teach,
so most of the last 123 steps (about three fifths of the step time) had
little to learn from. The held-out score was measured only at the end, so
this run doesn't show when the held-out gain levelled off.

## Addendum (2026-12-30): figures rounded against rlsmith

The rehearsal's figures, the scored session's outcome and its post hoc note
above were pushed before the rule of PR 10: every printed figure rounds
against rlsmith. Gains and accuracies round down; costs (times, memory, GPU
hours) and the baselines round up; interval ends, and the ranges given for
per-step figures, round outward; where a rise starts rounds up. A single
highest value of ours is given one digit finer with its raw value, so it
is not rounded up to a better-looking figure. Those sections rounded to
nearest. Pushed text stays as it is, so the figures the
rule changes are restated here. Every other figure in those sections reads
the same under the rule. One figure was wrong, not only rounded: the lowest
reward mean the rehearsal reached after its first ten steps. It is marked
below. The check part's figures (pass@k, learnable groups, probes),
completion lengths and the count of groups with a learning signal describe
the task, and stay rounded to nearest.

No verdict, band, item or hit changes. The gain still misses its band from
above: +0.716 against +0.70.

`tests/docs_numbers.toml` maps every figure in those sections to the
committed records. The rehearsal's record was not committed before; it is
now `results/json_t4_rehearsal.json` (the kernel's `out/final.result.json`,
byte for byte) with its kernel log `results/json_t4_rehearsal.log`.

- Rehearsal, train part, seconds: 461, not 460.
- Rehearsal, train part ended at, minutes: 12.2, not 12.1.
- Rehearsal, eval part, seconds: 35, not 34.
- Rehearsal, eval part ended at, minutes: 12.8, not 12.7.
- Rehearsal, serve part, seconds: 9, not 8.
- Rehearsal, lowest reward mean from step 10: 0.93, not 0.95 (a wrong figure, not a rounding).
- Rehearsal, highest reward mean from step 10: 0.981 (raw 0.9801), not 0.98.
- Rehearsal, training accuracy at step 0: 0.10, not 0.09.
- Rehearsal, lowest training accuracy in the last five steps: 0.67, not 0.68.
- Rehearsal, first step, seconds: 33, not 32.
- Rehearsal, slowest step from step 10, seconds: 18.7, not 18.6.
- Rehearsal, peak memory, rollout card, GB: 3.0, not 2.9.
- GPU hours used by both json sessions: 0.79, not 0.78.
- Session 2, gain: +0.716, not +0.717.
- Session 2, gain's low end: +0.666, not +0.667.
- Session 2, constrained base minus base: +0.194, not +0.193.
- Session 2, constrained base minus base, low end: +0.146, not +0.147.
- Session 2, base: 0.244, not 0.243.
- Session 2, check part, seconds: 34, not 33.
- Session 2, train part, seconds: 1,792, not 1,791.
- Session 2, eval part, seconds: 51, not 50.
- Session 2, serve part, seconds: 9, not 8.
- Session 2, whole session, minutes: 34.0, not 33.9.
- Session 2, first step, seconds: 32, not 31.
- Session 2, peak memory, training card, GB: 10.8, not 10.7.
- Session 2, peak memory, rollout card, GB: 3.2, not 3.1.
- Session 2, median training accuracy, steps 0 to 19: 0.58, not 0.59.
- Session 2, median training accuracy, steps 40 to 79: 0.93, not 0.94.
