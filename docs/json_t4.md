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
   - On a Linux runner with no GPU the same line took 109 s and installed
     torch 2.16.0+cu132 (CUDA 13.2) in a 5.8 GB venv, and the GPU check
     exited 1 as it should there. This repo has never run that build on a
     T4. nanoserve's Kaggle sessions ran torch 2.15.0+cu132 on the same
     T4s, so the driver is known to take a CUDA 13.2 build.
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

## Session 2: the scored run

Its prediction, with bands and a scorer, is added to this file and frozen
in its own PR after the rehearsal and before the run. A verifier reads the
scorer first.

**What it will run** (`MODE=scored`, session cap 55 min): the same five
parts, with `--minutes 30`, a training seed the rehearsal did not use, and
all 300 held-out items.

**What the prediction will cover:**

1. **The verdict:** tuned against base on exact-record accuracy, with the
   paired 95% interval.
2. **Constrained decoding against training:** the three paired differences
   the report prints.
   - constrained base minus base;
   - tuned minus constrained base;
   - tuned constrained minus constrained base.

   The stated outcomes will include **"constrained decoding alone wins"**:
   constrained base at or above tuned. That would mean that on this task
   the free decoder gives what 30 minutes of training gives, and the README
   will say so.

3. **Time:** install to first verdict (M1) and install to the tuned verdict
   (M1b).
4. **Reproducibility:** `rlsmith eval --constrained --strict` exits 0, if
   the rehearsal shows it can on a GPU; otherwise the number of items that
   differ.
5. **Ran as planned:** every part exits 0.

## Limits

- **One seed and one 30-minute budget.** It's a first data point for the
  README's json row. The 3-seed row in SPEC.md (M2) needs a later
  allocation.
- **The held-out items share a generator with training** (different
  templates and seeds). A gain is a gain on unseen phrasings of the same
  three record kinds, not on other extraction tasks.
- **A local look at the base model exists, on CPU.** On 12 held-out items
  it solved 5 plain and 7 constrained. That is far too few to place a band;
  the rehearsal's 100 items are for that.
