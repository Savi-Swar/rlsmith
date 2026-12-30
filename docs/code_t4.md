# The code example on two T4s, scored (SPEC M2)

The README's code row needs a scored session (SPEC.md, metric M2: for code,
"point gain >= +3 points (reported whatever it is)"). The unscored
rehearsal ([docs/mathcode_rehearsal_t4.md](mathcode_rehearsal_t4.md))
trained the code example for 8 minutes, 6 steps, on all 257 held-out
problems: +0.031, NO CLEAR CHANGE, with a length-drift flag. This session
trains for 30 minutes on the same 257.

Budget: Kaggle hours for the week starting 2027-01-02, from Control's
allocation for that week. The session is logged in the shared ledger
before its push.

## What it runs

`scripts/kaggle_prepare.sh code <sha>`, so `MODE=code` and the kernel
`rlsmith-code-scored`. The commit is the one the tag `code-t4-pin` names.

1. **install:** a fresh venv and `pip install git+<repo>@<sha>`, as before.
2. **check_code:** `rlsmith init task_code --example code` and
   `rlsmith check`, seed 0.
3. **train_code:** `rlsmith train --minutes 30 --seed 0` on all 257
   held-out MBPP problems (sanitized split): the base model's greedy
   score, GRPO inside the budget, the tuned model's score, the verdict, the
   saved model. A problem is solved when the completion passes all its
   tests.
4. **eval_code:** `rlsmith eval --constrained --strict` on the saved model.
5. No serve part.

**Caps:** check 8 min, train 40 min, eval 7 min, install 10 min. The
session stops itself at 50 minutes, and a timer kills it 60 s later, so it
uses at most 0.85 GPU hours.

**Expected time:** install about 2.4 min and check about 4 min, as in the
rehearsal; train about 31 min; eval about 3 min. About 40 minutes in all.

## The prediction

Frozen before the push. The scorer is `bench/code_t4_summary.py`; a
verifier reads it before the pin. "Gain" is tuned minus base, as a share
of the 257 held-out problems solved.

| #   | Item           | Predicted                                                                         | Field the scorer reads                                 |
| --- | -------------- | --------------------------------------------------------------------------------- | ------------------------------------------------------ |
| 1   | M2             | a point gain of **at least +3 points** (0.03)                                     | `examples.code.summary.diff`                           |
| 2   | Gain           | between **-0.02 and +0.12**                                                       | `examples.code.summary.diff`                           |
| 3   | Verdict        | **not WORSE** (IMPROVED or NO CLEAR CHANGE)                                       | `examples.code.summary.verdict`                        |
| 4   | Base repeats   | base solves **113 of 257**, the rehearsal's count                                 | `examples.code.summary.base`                           |
| 5   | Length drift   | the run raises the **length drift** flag                                          | `examples.code.summary.flags`                          |
| 6   | Steps          | training runs **20 to 40 steps** inside its 30 minutes                            | `examples.code.steps.n`                                |
| 7   | Ran as planned | `eval --strict` **exits 0** and its base and tuned scores equal the run's         | `parts.eval_code.rc`, `examples.code.reeval`, `.evals` |

Every band includes its ends. The scorer compares shares as counts of
problems, so the ends are exact: item 1 is at least 8 problems gained (0.03
× 257 = 7.71 rounds up), and item 2 is -5 to 30 problems (-0.02 × 257 =
-5.14 rounds up, 0.12 × 257 = 30.84 rounds down).

**Why these bands:**

- Item 1: the rehearsal's 6 steps gained +0.031 (8 problems). Training
  reward rose from 0.322 to 0.447 in those steps; thirty minutes trains
  about four to six times as many steps (item 6).
- Item 2: the bottom allows for a small loss, since the rehearsal's
  interval ran from -0.027 to +0.086 and the policy changed fast (below).
  The top is well above anything the rehearsal suggests.
- Item 3: a WORSE verdict needs the interval's top end below 0. The
  rehearsal's point gain was positive and its bottom end -0.027.
- Item 4: base decodes greedily and doesn't depend on training; the
  rehearsal re-scored it in a fresh process and matched every problem.
  The json example's base repeated exactly across two sessions
  (docs/json_seeds_t4.md).
- Item 5: the flag fires when held-out completions end up below half or
  above twice the base model's length. In the rehearsal they went from 105
  to 39 tokens (0.37x) in 6 steps, and training completions from 126.5 to
  45.4 tokens. This item says they stay below half.
- Item 6: from the trainer's rule, training gets about 30 minutes minus
  one step and 1.5 times the base evaluation (about 19 s) plus 30 s, so
  about 1,680 s. The rehearsal's steps took a median 65.8 s and 55.6 s at
  its fastest, as completions got shorter. At 45 to 75 s a step that is 22
  to 37 steps.

**When the session is void.** The scorer scores nothing, and the session
can't be rerun without a dated addendum here and another verifier pass, if:

- the kernel didn't run the pinned commit or `MODE=code`, or didn't plan
  the code example alone;
- install, check_code or train_code didn't exit 0;
- the record lacks a verdict, or the verdict is not on all 257 problems;
- the run's settings are not the ones above: model
  `Qwen/Qwen2.5-0.5B-Instruct`, 30 minutes, every held-out problem (eval
  limit 0), seed 0. Settings are read as numbers whether the record writes
  them as numbers or as text.

A failed `eval --strict` is not void: it misses item 7.

**The result is only a hit or a miss on each item.** No later number
changes these bands; a correction is a dated addendum below.

## Limits

- **One seed, one model, one 30-minute budget**, as M2 asks for code.
- **257 problems give a wide interval**, about ±0.06 at these accuracies,
  so a gain of +3 to +6 points can come with NO CLEAR CHANGE. M2 asks for
  the point gain, reported whatever it is; the verdict is reported beside
  it.
- **The code reward is not a sandbox and not forgery-proof** (README,
  Limits). A shrinking completion length is the first thing to read in
  the samples when the session is done.

## Addendum (2026-12-30): rehearsal figures rounded against rlsmith

Verifier 1 asked that the rehearsal record (PR 11) round every printed
figure against the project, the same rule as the README: ours down, costs
up, interval ends outward. The text above rounded the rehearsal to
nearest. Under that rule, three of the figures it quotes read differently.
The bands, items and scorer are unchanged.

- Items 2 and 3's reasons: the rehearsal's interval ran from -0.028 to
  +0.086, not from -0.027 (low end -0.02724, outward).
- Item 1's reason: training reward rose from 0.322 to 0.446, not 0.447
  (0.4466, ours, down).
- Item 6's reason: the fastest rehearsal step took 55.7 s, not 55.6 s
  (55.62 s, a cost, up).

## Addendum (2026-12-30): where the reward's rise starts, rounded against rlsmith

The addendum above rounded the training reward's starting point down. Under
the rule, where a rise starts rounds up: a lower start makes the rise look
larger.

- Item 1's reason: training reward rose from 0.323, not 0.322 (0.3221,
  where the rise starts, up).

The bands, items and scorer are unchanged.
