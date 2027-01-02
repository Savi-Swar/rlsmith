# The math example on two T4s, scored (SPEC M2)

The README's math row needs a scored session (SPEC.md, metric M2: for math,
"lower end > 0 within 2 GPU-h"). The unscored rehearsal
([docs/mathcode_rehearsal_t4.md](mathcode_rehearsal_t4.md)) trained the math
example for 15 minutes on the first 300 held-out problems. This session
trains for 40 minutes and scores all 1,319.

Budget: Kaggle hours for the week starting 2027-01-02, from Control's
allocation for that week. The session is logged in the shared ledger
before its push.

## What it runs

`scripts/kaggle_prepare.sh math <sha>`, so `MODE=math` and the kernel
`rlsmith-math-scored`. The commit is the one the tag `math-t4-pin` names.

1. **install:** a fresh venv and `pip install git+<repo>@<sha>`, as before.
2. **check_math:** `rlsmith init task_math --example math` and
   `rlsmith check`, seed 0.
3. **train_math:** `rlsmith train --minutes 40 --seed 0` on all 1,319
   held-out GSM8K test problems: the base model's greedy score, GRPO
   inside the budget, the tuned model's score, the verdict, the saved
   model. The budget runs from the first step and covers the final
   evaluation (the trainer stops when one more step and the final
   evaluation would pass it).
4. **eval_math:** `rlsmith eval --constrained --strict` on the saved model.
5. No serve part.

**Caps:** check 8 min, train 50 min, eval 10 min, install 10 min. The
session stops itself at 60 minutes, and a timer kills it 60 s later, so it
uses at most 1.02 GPU hours.

**Expected time:** install about 2.4 min and check about 0.8 min, as in the
rehearsal; train about 43 min (40 of budget plus the base evaluation,
about 4.4 times the rehearsal's 23 s on 300 problems); eval about 4 min.
About 50 minutes in all.

## The prediction

Frozen before the push. The scorer is `bench/math_t4_summary.py`; a
verifier reads it before the pin. "Gain" is tuned minus base, as a share
of the 1,319 held-out problems solved (exact numeric answer).

| #   | Item          | Predicted                                                                           | Field the scorer reads                                      |
| --- | ------------- | ----------------------------------------------------------------------------------- | ----------------------------------------------------------- |
| 1   | Verdict       | **IMPROVED**                                                                        | `examples.math.summary.verdict`                             |
| 2   | M2            | the 95% interval's lower end **above 0**, in a session of **at most 120 minutes**   | `examples.math.summary.ci95`, `total_min`                   |
| 3   | Gain          | between **+0.08 and +0.20**                                                         | `examples.math.summary.diff`                                |
| 4   | Base          | base solves between **0.33 and 0.42** of the problems                               | `examples.math.summary.base`                                |
| 5   | Steps         | training runs **30 to 55 steps** inside its 40 minutes                              | `examples.math.steps.n`                                     |
| 6   | No flags      | the run raises **no flag** (reward-metric gap, length drift, truncation, collapse)  | `examples.math.summary.flags`                               |
| 7   | Ran as planned | `eval --strict` **exits 0** and its base and tuned scores equal the run's          | `parts.eval_math.rc`, `examples.math.reeval`, `.evals`      |

Every band includes its ends. The scorer compares shares as counts of
problems, so the ends are exact: at 1,319 problems item 3 is 106 to 263
problems gained (0.08 × 1,319 = 105.52 rounds up, 0.20 × 1,319 = 263.8
rounds down), and item 4 is 436 to 553 solved.

**Why these bands:**

- Items 1 and 2: the rehearsal's interval was +0.050 to +0.157 after 17
  steps on 300 problems. Forty minutes trains more than twice as long, and
  1,319 problems narrow the interval.
- Item 3: the rehearsal gained +0.103 after 17 steps of 32 prompts (544
  prompts). nanoserve's GSM8K runs on the same base model and learning rate
  (nanoserve docs/rl_s2_t4.md) gained 0.126 by step 25 of 64 prompts (1,600
  prompts) and 0.148 by step 100, mean of three seeds. Forty minutes should
  train about 1,000 to 1,500 prompts (item 5), near nanoserve's step 25. The band
  allows for the 300-problem rehearsal's ±0.05 and for prompts that differ
  from nanoserve's.
- Item 4: the rehearsal's base solved 0.370 of the first 300 (95% 0.317 to
  0.427); nanoserve's base solved 0.381 of all 1,319 with its own prompt.
- Item 5: from the trainer's rule, training gets about 40 minutes minus
  one step and 1.5 times the base evaluation plus 30 s. The rehearsal's
  steps took a median 46.5 s and up to 62.7 s as completions grew from 201
  to 371 tokens. With a base evaluation
  of about 100 s, that leaves about 2,170 s: 31 to 48 steps at 45 to 70 s a
  step. The band's ends allow for slower and faster steps.
- Item 6: the rehearsal raised none. A longer run could drift in length;
  this item says it won't.

**When the session is void.** The scorer scores nothing, and the session
can't be rerun without a dated addendum here and another verifier pass, if:

- the kernel didn't run the pinned commit or `MODE=math`, or didn't plan
  the math example alone;
- install, check_math or train_math didn't exit 0;
- the record lacks a verdict, or the verdict is not on all 1,319 problems;
- the run's settings are not the ones above: model `Qwen/Qwen2.5-0.5B`,
  40 minutes, every held-out problem (eval limit 0), seed 0. Settings are
  read as numbers whether the record writes them as numbers or as text.

A failed `eval --strict` is not void: it misses item 7.

**The result is only a hit or a miss on each item.** No later number
changes these bands; a correction is a dated addendum below.

## Limits

- **One seed, one model, one 40-minute budget.** The README's math row
  would rest on one session; M2 asks for no more for math.
- **Held-out is GSM8K's test split**, the standard one, not a split of the
  training problems. The training problems are GSM8K's train split.
- **The bands use one unscored rehearsal** of 300 problems and nanoserve's
  runs, which use the same base model with another prompt and batch.

## Addendum (2026-12-30): rehearsal figures rounded against rlsmith

Verifier 1 asked that the rehearsal record (PR 11) round every printed
figure against the project, the same rule as the README: ours down, costs
up, interval ends outward. The text above rounded the rehearsal to
nearest. Under that rule, two of the figures it quotes read differently.
The bands, items and scorer are unchanged.

- Item 4's reason: the rehearsal base's 95% interval is 0.316 to 0.427,
  not 0.317 to 0.427 (low end 0.31667, outward).
- Expected time: the rehearsal's base evaluation took 24 s, not 23 s
  (23.44 s, a cost, up). 4.4 times 24 s is about 106 s, inside "about
  100 s" at the precision this doc plans to; the step band is unchanged.
- Item 2's "at most 120 minutes" is SPEC M2's "2 GPU-h" counted as Kaggle
  quota hours: one hour of a two-T4 session uses one hour of quota, so it
  is 120 session minutes, not 2 GPUs times 60 minutes. With the session's
  61-minute stop, item 2's time limit can't be what misses.

## Outcome (2027-01-02): 7 of 7

Kernel `rlsmith-math-scored` version 1, accepted at 02:17:33Z, waited in
Kaggle's queue until between 02:43Z and 02:48Z, and ended COMPLETE. It
installed the pinned commit, `d139736037a3311d486f17c7844a523782356546`. The
kernel log ends at 2771.9 s (about 0.77 GPU hours of the 1.02 allowed). The
record is `results/math_t4_scored.json` (the kernel's
`out/final.result.json`, byte for byte), the log
`results/math_t4_scored.log`, and the pinned scorer's output
`results/math_t4_scored.score.json`. Figures here are rounded against
rlsmith: gains and accuracies down, costs (times, memory) up, interval ends
outward, and the base model in its own favour (up). Completion lengths and
the check's figures round to nearest.

**The scorer: VALID, 7 of 7 items hit.**

| #   | Item           | Predicted                          | Measured                                           | Hit |
| --- | -------------- | ---------------------------------- | -------------------------------------------------- | --- |
| 1   | Verdict        | IMPROVED                           | IMPROVED                                           | yes |
| 2   | M2             | lower end above 0, at most 120 min | lower end +0.109, session 46.1 min                 | yes |
| 3   | Gain           | +0.08 to +0.20                     | **+0.137** (95% +0.109 to +0.166)                  | yes |
| 4   | Base           | 0.33 to 0.42                       | 0.381                                              | yes |
| 5   | Steps          | 30 to 55                           | 55, the band's top end                             | yes |
| 6   | No flags       | none                               | none                                               | yes |
| 7   | Ran as planned | `eval --strict` exits 0, same scores | exited 0, same scores                            | yes |

**Held-out, all 1,319 GSM8K test problems:** base 0.381 (502 solved), tuned
0.518 (684 solved). Mean completion length 169 -> 226 tokens.
`rlsmith eval --strict` re-scored the saved model in a fresh process, and
every completion and score matched the run's, base and tuned.

**The run:** check GO (pass@1 0.145, pass@8 0.500, learnable groups 0.500,
highest probe 0.047), 3.5 minutes from the install command to the GO line.
Training took 55 steps (median step 41.4 s), and training accuracy went from
0.125 at step 0 to a median of 0.583 over steps 27-54. Peak memory 12.0 GB on
the training card, 5.9 GB on the rollout card.

**What this result does not show:**

- **It is one seed.** SPEC.md's M2 row asks for 3 seeds behind a README row.
  The Limits above say M2 asks for no more than one session for math. That
  was wrong. M2's math threshold (lower end above 0 within 2 GPU-h) is met on
  this seed; the other two have not been run.
- **It is not independent of the rehearsal that set its bands.** Both used
  seed 0 and the same model, and the rehearsal's 300 held-out problems are
  part of these 1,319. The two runs started from the same first batch (0.125
  both times) and differed from step 1 on.
- **It compares the tuned model only with its own base model.** It says
  nothing about other trainers, or about a larger model left untuned.
