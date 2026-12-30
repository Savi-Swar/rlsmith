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

## Outcome (2026-12-30): VOID under the frozen scorer

Kernel `rlsmith-json-seeds` v1 at the pinned commit
6856b5435738602a72bf14955d6bbf5102a31604, `MODE=seeds`, Kaggle 2x T4.
Kaggle accepted the push at 23:32:31Z on the first try, and it was running
at 23:33:18Z. The kernel log ends at 3,597 s (about 1.00 GPU hours; about
1.78 h of the 3.0 h used by all three sessions). Every part exited 0, and
all three seeds trained their 80 steps. The record is
`results/json_seeds.json`, the kernel log `results/json_seeds.log`, the
pinned scorer's output `results/json_seeds.score.json`.

**The pinned scorer: VOID.** Its reasons are "seed 0: its run is not seed
0", and the same for seeds 1 and 2. The session didn't cause this; the
scorer did. `rlsmith train` writes every command-line argument into
`config.json` as text (`"seed": "0"`), and the scorer compared that with
the number 0, so it voids every real record. The first scored session's
committed record already showed `"seed": "1"`. The scorer's tests and the
verifier's mutants built records with numeric seeds, so none of them saw
it. Under this doc's rules the session can't be rerun without an addendum
and another verifier pass; a rerun at the pinned commit would hit the same
check, so there is none.

**What the session measured** (300 held-out items each; gain is tuned minus
base):

| Seed | Base   | Constrained base | Tuned | Gain (95%)                | Tuned minus constrained base (95%) | Steps | Train part |
| ---- | ------ | ---------------- | ----- | ------------------------- | ---------------------------------- | ----- | ---------- |
| 0    | 73/300 | 131/300          | 0.960 | +0.717 (+0.667 to +0.770) | +0.523 (+0.467 to +0.587)          | 80    | 1,121 s    |
| 1    | 73/300 | 131/300          | 0.940 | +0.697 (+0.643 to +0.750) | +0.503 (+0.447 to +0.567)          | 80    | 1,031 s    |
| 2    | 73/300 | 131/300          | 0.950 | +0.707 (+0.653 to +0.757) | +0.513 (+0.460 to +0.577)          | 80    | 1,097 s    |

- Every verdict is IMPROVED. SPEC.md's M2 target for json (the interval's
  lower end above 0 and a gain of at least +0.15) is met on every seed, as
  a measurement; the prediction that said so is void.
- Base and constrained base are the same in every seed (73 and 131 of 300) and the same as in session 2. That is expected, not a copy error:
  both are the untrained model, scored before the first training step with
  greedy decoding (temperature 0), so the training seed can't change them.
- Mean gain +0.707; largest minus smallest 0.020. Each eval re-score
  (`--strict`) exited 0 in 52.7 to 53.6 s.
- Install 144 s, the check's GO at 3.0 min, 59.8 min in all (62 expected).

### Post hoc: rescored with only the seed read fixed (not a prediction result)

`results/json_seeds.posthoc_score.json` is the pinned scorer run on the
record with each seed's text turned into a number and nothing else changed:
VALID, 8 of 8 items hit. It shows what the frozen bands would have said; it
is not a hit, because the frozen scorer is the one that counts.

### Post hoc: seed 1 didn't repeat session 2's seed 1

Seed 1 here and seed 1 in session 2 started from the same model and seed.
Their training accuracy matched for the first 2 steps and first differed
at the third. GRPO training on these GPUs is not repeatable step for step,
even with the same seed; the held-out evaluation is (item 6's base and
constrained base repeated exactly in all three seeds, and session 2's
`eval --strict` matched).

## Addendum (2026-12-30): seeds are typed since PR 8

The outcome above says `rlsmith train` writes every argument as text. That
was true of every record before PR 8 (merged 2026-12-30), including this
session's. Since PR 8 the trainer writes numbers as numbers, and
`runconfig.train_args` reads both forms; the frozen scorer here is
unchanged.

## Addendum (2026-12-30): the outcome's figures rounded against rlsmith

The step-budget note and the outcome above were pushed before the rule of
PR 10: every printed figure rounds against rlsmith. Gains and accuracies
round down; costs (times, GPU hours) and the baselines round up; interval
ends and ranges round outward. Those sections rounded to nearest. Pushed
text stays as it is, so the figures the rule changes are restated here.
Every other figure in those sections reads the same under the rule.

Nothing else changes. Every verdict is still IMPROVED, and SPEC.md's target
for json is still met on every seed as a measurement: the smallest gain is
+0.696, and every interval's lower end is above zero. The pinned scorer's
VOID stands.

- Session 2's median training accuracy, steps 40 to 79: 0.93, not 0.94.
- GPU hours used by all three json sessions: 1.79, not 1.78.
- Seed 0, gain: +0.716, not +0.717.
- Seed 0, gain's low end: +0.666, not +0.667.
- Seed 0, tuned minus constrained base, low end: +0.466, not +0.467.
- Seed 0, train part, seconds: 1,122, not 1,121.
- Seed 1, gain: +0.696, not +0.697.
- Seed 1, tuned minus constrained base, low end: +0.446, not +0.447.
- Seed 2, gain: +0.706, not +0.707.
- Mean gain of the three seeds: +0.706, not +0.707.
- Install, seconds: 145, not 144.
- The check's GO, minutes: 3.1, not 3.0.
- Whole session, minutes: 59.9, not 59.8.
