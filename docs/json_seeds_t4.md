# The json example on two T4s: three seeds (SPEC M2)

The README's json row needs three seeds (SPEC.md, metric M2). The first
scored session ([docs/json_t4.md](json_t4.md)) ran one seed with a
30-minute budget. This session runs three seeds, each with a fixed step
budget, in one Kaggle session.

Budget: Control raised rlsmith's Kaggle share for the week of 2026-12-26
from 1.5 h to 3.0 h (2026-12-29, 23:02Z). The first two sessions used about
0.78 h by their kernel logs, so about 2.2 h are left. The session is logged
in the shared ledger before its push.

## What it runs

`scripts/kaggle_prepare.sh seeds <sha>`, so `MODE=seeds`. The commit is the
one the tag `json-seeds-pin` names.

1. **install:** a fresh venv and `pip install git+<repo>@<sha>`, as before.
2. **check:** `rlsmith init` and `rlsmith check`, seed 0, as before.
3. **For seeds 0, 1 and 2, in turn:**
   - `rlsmith train --steps 80 --minutes 25 --seed <s>` on all 300 held-out
     items: base and tuned, each plain and under schema-constrained
     decoding, the verdict, the saved model. Training stops at 80 steps or
     at 25 minutes, whichever comes first.
   - `rlsmith eval --constrained --strict` on that seed's saved model.
4. No serve part: the first scored session showed it.

**Caps, per seed:** train 30 min (the process is killed past that), eval 5
min. **Session:** 115 min, and a hard stop 60 s after that, so at most
1.94 h. A seed that runs to its 25-minute budget still fits.

**Expected time:** the first scored session's first 80 steps took 1,075 s,
and its train part took 56 s more than its steps. Each seed should take
about 19 minutes to train and 1 to re-score, so the session should take
about 62 minutes with install and check.

### The step budget is a post hoc choice

The 80 steps come from the first scored session's post hoc note on its
training steps (docs/json_t4.md). In steps 40 to 79 a median of 3 of the
32 prompt groups still had a learning signal, and training accuracy was
0.94 (median); it was 0.99 after step 80. The choice was made after reading
that run and before any data from this one. It is a choice of budget, not
a measured optimum: no held-out score was taken at step 80.

## The prediction

Frozen before the push. The scorer is `bench/json_seeds_summary.py`; a
verifier reads it before the pin. "Gain" is tuned minus base, as a share
of the 300 held-out items solved (every field right).

| #   | Item                    | Predicted                                                                                          | Field the scorer reads                                  |
| --- | ----------------------- | -------------------------------------------------------------------------------------------------- | ------------------------------------------------------- |
| 1   | Verdicts                | **IMPROVED** for all three seeds                                                                   | `seeds.<s>.summary.verdict`                             |
| 2   | M2, per seed            | all three: the 95% interval's lower end **above 0** and the gain **at least +0.15**                | `seeds.<s>.summary.diff`, `.ci95`                       |
| 3   | Gain, per seed          | all three between **+0.50 and +0.76**                                                              | `seeds.<s>.summary.diff`                                |
| 4   | Gain, mean of the three | between **+0.60 and +0.76**                                                                        | the three `diff`s                                       |
| 5   | Spread across seeds     | largest gain minus smallest **at most 0.15**                                                       | the three `diff`s                                       |
| 6   | The base model repeats  | in all three seeds, base solves **73 of 300** and constrained base **131 of 300**, as in session 2 | `seeds.<s>.summary.base`, `.constrained.accuracy`       |
| 7   | Outcome, per seed       | **training beats constrained decoding** in all three                                               | `seeds.<s>.summary.constrained` (docs/json_t4.md rules) |
| 8   | Ran as planned          | every seed trains **all 80 steps** and its `eval --strict` **exits 0**                             | `seeds.<s>.steps.n`, `parts.eval_s<s>.rc`               |

Every band includes its ends. The scorer compares gains as counts of
items (a gain times 300, rounded), so the ends are exact: item 3 is 150 to
228 items, item 4 a sum over the three seeds of 540 to 684, item 5 at most
45, item 2 at least 45. Item 7 uses docs/json_t4.md's rule: training beats
constrained decoding when the paired 95% interval of tuned minus
constrained base is above 0.

**Why these bands:**

- Item 2 is SPEC.md's M2 target for json.
- Item 3: the rehearsal gained +0.44 on 100 items after 21 steps (8
  minutes); session 2 gained +0.717 after 163 steps. By step 80 session 2's
  training accuracy was near its end value. The top, +0.76, is the most a
  seed can gain when base solves 73 of 300 (1 − 0.243 = 0.757).
- Item 4 asks more of the mean than item 3 asks of any one seed.
- Item 5: each gain's 95% interval is about ±0.05 at 300 items. The seeds
  also train different policies; 0.15 allows for that.
- Item 6: base and constrained base decode greedily and don't depend on
  the training seed. Session 2's `eval --strict` re-scored them in a fresh
  process and matched every item, so they should repeat here exactly.

**When the session is void.** The scorer scores nothing, and the session
can't be rerun without a dated addendum here and another verifier pass, if:

- the kernel didn't run the pinned commit or `MODE=seeds`, or didn't plan
  seeds 0, 1 and 2;
- install or check didn't exit 0;
- any seed's train part didn't exit 0, or its record lacks a verdict on all
  300 held-out items, the constrained summary, or its own seed.

A seed stopped by its 25-minute budget is not void: it misses item 8. An
eval failure misses item 8.

**The result is only a hit or a miss on each item.** No later number
changes these bands; a correction is a dated addendum below.

## Limits

- **Three seeds of one task, one model and one 80-step budget.** The
  held-out items share a generator with training (different templates), as
  in docs/json_t4.md.
- **Seed 1 ran before** in session 2, with a 30-minute budget. Here it
  trains 80 steps.
- **The step budget was picked post hoc** from session 2's training steps
  (above).
