# SNIPS slot filling on Kaggle's 2x T4: the rehearsal plan (unscored)

**Status (2026-12-30): planned, not run.** This is an UNSCORED, exploratory
session on the benchmark task `bench/tasks/snips_slots.py`
([why this dataset](extract_bench_choice.md)). It makes no prediction, there
is no scorer for it, and nothing it prints is a number for the README. It
runs the task once through the product path so that a scored three-seed
session can be sized and predicted from numbers instead of guesses.

Kernel: `scripts/kaggle_extract.py`
(`scripts/kaggle_extract_prepare.sh <sha>` writes
`rlsmith-extract-rehearsal` and prints the push command; it does not push).
The session needs Control's allocation and a ledger row before any push. The
pull request that adds this plan pushes nothing and uses no GPU.

## What runs

Five parts in turn, each under its own cap. "Slowest so far" is what the
part is expected to take at most, from the four sessions already run (derived
below); it is an expectation, not a limit.

| part    | what it runs                                                                                                                                                                                         | cap                  | slowest so far |
| ------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------- | -------------- |
| install | a fresh venv, `pip install git+<repo>@<sha>`, and a check that torch sees both GPUs                                                                                                                  | 10 min               | 240 s          |
| check   | fetch `bench/tasks/snips_slots.py` at the same commit, then `rlsmith check` on it (64 training prompts x 8). The task downloads the seven pinned source files here and checks every digest           | 8 min                | 120 s          |
| train   | `rlsmith train --minutes 12 --eval-limit 300`: the base and the tuned model on the first 300 held-out utterances, plain and under constrained decoding; the verdict; the saved model                 | 18 min               | 840 s          |
| eval    | `rlsmith eval --constrained --strict`: the saved model scored again, item by item against the run                                                                                                    | 5 min                | 90 s           |
| metrics | `python <run>/task.py metrics <run>`: the four rows decoded again with every completion kept, then intent accuracy, slot F1 and frame accuracy; it fails if any item is solved differently from the run | 5 min                | 90 s           |
| all     |                                                                                                                                                                                                      | 29 min (the session) | 1,380 s        |

A failed install, check or train part ends the session, since the next part
needs it. A failed eval part does not stop the metrics part. Every part's
record is written and bundled as it finishes, so a session cut short keeps
what it finished.

The first 300 held-out utterances are a fixed subset: the 700 are ordered by
a hash of their text and position, not by file order.

## The time limit

The session stops itself at 29 minutes (`session_s` = 1,740 s): a part's cap
is the smaller of its own cap and what is left of the session, and a part
that reaches it is killed with its whole process group. A timer set when the
kernel starts ends the process 60 s after that whatever it is doing. So the
kernel uses at most 0.50 GPU hours (1,800 s). Kaggle's own start-up and
teardown are outside what the kernel can see or stop.
`tests/test_kaggle_extract.py` pins the 1,800 s, runs a part that outlives a
short session as a real child process, and checks the timer on a real
process.

Where "slowest so far" comes from (`results/json_t4_rehearsal.json`,
`json_t4_scored.json`, `json_seeds.json`, `mathcode_rehearsal.json`; times
rounded up):

- **install, 240 s.** The four installs took 143, 145, 153 and 233 s.
- **check, 120 s.** The json checks took 34 to 37 s and the math check 47 s
  (the code check's 240 s ran tests in subprocesses and doesn't apply). This
  task's prompt is long (918 tokens on average, for a 49-token reference
  answer), and the part also fetches the task file and 4.4 MB of
  data, so the figure is set well above those.
- **train, 840 s.** A train part has taken about its budget: 461 s for an
  8-minute budget, 1,792 s for 30 minutes, 855 s for 15 minutes. The budget
  clock starts after the base evaluations and reserves time for the final
  ones, and a run stops before a step that wouldn't fit. The code run
  overshot its 8-minute budget by 122 s, at 66 s per step. 12 minutes is
  720 s; 840 s allows the same overshoot.
- **eval, 90 s.** 35 to 56 s in the six eval parts of the json and math
  sessions (code's 184 s ran tests).
- **metrics, 90 s.** New, so a guess: it loads two models and makes four
  greedy passes over 300 utterances, where the eval part loads one and makes
  two.

Together 1,380 s (23 minutes), which leaves 360 s of the session. If the
parts run longer than that, the metrics part is the one cut, and the
train part's record is already bundled by then.

## What it is for

It answers five questions, and decides nothing by itself:

1. **Is the task in range for the 0.5B model?** The check part's pass@1 and
   pass@8 on 64 training prompts, and its verdict. `rlsmith check` says TOO
   HARD below 0.05 pass@8 or below 0.10 learnable groups, and TOO EASY above
   0.90 pass@1. The base model's exact-record rate on the 300 held-out
   utterances, plain and constrained, is the same question on held-out data.
2. **What does a step cost?** Seconds per step, completion lengths and
   memory per GPU with a 918-token prompt. This is the number the scored
   session's size depends on most (below).
3. **Does a short run move it?** Tuned against base after 12 minutes, with
   its interval. The direction is all this can show; 12 minutes may be a
   dozen steps.
4. **Do the published metrics come out of real outputs?** Intent accuracy,
   slot F1 and frame accuracy for the four rows, from completions that are
   checked to be the ones the verdict was computed on.
5. **Does the data path work from Kaggle?** The seven files fetched from the
   pinned commit, with their digests and the split's digests passing.

What is carried from this session into a scored one is step time, memory,
evaluation time and the check part's figures on training prompts. The task
file (prompt, reward, schema) is not tuned on the held-out numbers seen
here: the 300 utterances are part of the 700 a scored session would use. A
change to the task after this session has to be argued from training-split
evidence and named in the scored prediction.

If the check says TOO HARD or TOO EASY, no scored session is planned on this
task, and the dataset choice is reopened
([what would change it](extract_bench_choice.md)). The prompt is fixed: it is
not changed after this session.

## First estimate of the scored three-seed session

Not a plan yet: the scored session gets its own doc, a frozen prediction and
a scorer once this rehearsal has run. The estimate is here so the GPU time
can be asked for early.

One install and one check, then for each of three seeds a train part with a
fixed step budget, an eval part and a metrics part, all on the 700 held-out
utterances. With `S` steps per seed at `t` seconds per step:

- install and check: 240 + 120 = 360 s, as above;
- per seed, apart from the steps: 720 s. That is a model load (30 s) and four
  evaluation passes in the train part (270 s), one load and two passes in
  the eval part (150 s), and two loads and four passes in the metrics part
  (300 s), at a guessed 60 s per pass over 700 long prompts. The json runs'
  passes over 300 short prompts took 7 to 12 s and math's 22 to 24 s;
- session = 360 + 3 x (720 + S x t) = 2,520 + 3 x S x t seconds.

`t` is the unknown. Two measured step times bracket it, at S = 40:

| if a step costs                                            | session                         | cap: +15%, whole minutes, +60 s |
| ---------------------------------------------------------- | ------------------------------- | ------------------------------- |
| 12 s, as the json seeds' did (medians 10.9 to 11.7 s)      | 2,520 + 1,440 = 3,960 s, 66 min | 76 min + 60 s = 1.29 GPU hours  |
| 47 s, as the math rehearsal's did (median 46.5 s)          | 2,520 + 5,640 = 8,160 s, 136 min | 157 min + 60 s = 2.64 GPU hours |

So the first estimate of the cap is **2.64 GPU hours at most, and 1.29 if
steps cost what the json example's did**. The rehearsal's step time picks
the row; if it is the upper one, `S` or the number of seeds per session has
to come down to fit a week's allocation. `S` = 40 is itself a placeholder:
the step budget is chosen from the rehearsal's training curve on training
prompts, not from a held-out number.

## What this is not

Nothing in this session is scored. It has no frozen prediction and no
scorer, it uses 300 of the 700 held-out utterances and one seed, and its
training budget is 12 minutes. Its record will be committed under
`results/` labelled unscored, and no figure from it goes in the README.
