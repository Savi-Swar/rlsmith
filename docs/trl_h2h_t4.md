# rlsmith against TRL's GRPO on GSM8K, three seeds on two T4s, scored (SPEC M4)

SPEC.md's metric M4 compares rlsmith's rollout and step speed with Hugging
Face TRL's `GRPOTrainer` on the same task, model and batch: rollout at least
1.5x, step at least 1.2x. These three sessions score that, and whether the
two tools' models differ on held-out problems after the same training time.

They also give the math example its three seeds (SPEC.md, M2: "3 seeds for
the README row"): each session's rlsmith arm is the run of
[docs/math_t4.md](math_t4.md) on its own seed.

Both arms' settings, what differs between them and which arm each difference
favours are in [docs/trl_h2h_rehearsal_t4.md](trl_h2h_rehearsal_t4.md), and
are unchanged.

Budget: Kaggle hours for the week starting 2027-01-02, from Control's
allocation (7.32 h at most for the three). Each session is logged in the
shared ledger before its push.

## What was seen before this was frozen

- **The rehearsal** (docs/trl_h2h_rehearsal_t4.md): unscored, seed 3, which is
  none of the scored seeds; 0.5 GPU hours at most; 4 minutes of training an
  arm; the first 100 held-out problems. It measured which TRL configuration
  fits, both arms' step and rollout times, and both models' held-out scores.
  Its 100 problems are part of these 1,319. The bands it set are marked **R**
  below.
- **The scored math session** (docs/math_t4.md): rlsmith alone on seed 0, with
  this session's command line. So seed 0's rlsmith arm has been seen once, at
  an earlier commit whose engine used more memory. It is a repeat, not new
  evidence. Seeds 1 and 2 have not been run, and TRL has not been run on any
  scored seed.

## What it runs

`python scripts/kaggle_h2h.py prepare scored <sha> <seed>` for seeds 0, 1 and
2: three kernels, `rlsmith-h2h-seed0` to `rlsmith-h2h-seed2`. The commit is
the one the tag `trl-h2h-t4-pin` names.

| Seed | First arm | Second arm |
| ---- | --------- | ---------- |
| 0    | rlsmith   | TRL        |
| 1    | TRL       | rlsmith    |
| 2    | rlsmith   | TRL        |

Each session installs both tools, scores the base model once, then for each
arm trains and scores the saved model. All scores are on all 1,319 GSM8K test
problems, greedy, by the same evaluator.

- **rlsmith:** `rlsmith train --minutes 40`, its defaults otherwise.
- **TRL 1.21.0:** 2,400 s of training steps, configuration `ddp2-b8` (two
  processes, 8 completions per forward pass). **R**

**Caps:** each session stops itself at 8,700 s and a timer kills it 60 s
later: 2.44 GPU hours each at most. **Expected:** install 180 s, the base
evaluation 80 s, `train_rlsmith` 2,430 s, `train_trl` 2,430 s, each evaluation
90 s: 5,300 s, 1.48 GPU hours a session, 4.5 for the three.

## The prediction

Frozen before the first push. The scorer is `bench/trl_h2h_summary.py`; a
verifier reads it before the pin. It takes all three records together.

| #   | Item                     | Predicted                                                                                      |
| --- | ------------------------ | ---------------------------------------------------------------------------------------------- |
| 1   | rlsmith improves         | the verdict against the base model is **IMPROVED in all three sessions**                       |
| 2   | rlsmith's gain           | the three-seed mean is between **+0.10 and +0.17**                                             |
| 3   | TRL improves             | the verdict against the base model is **IMPROVED in all three sessions**                       |
| 4   | rlsmith minus TRL        | the three-seed mean is between **-0.04 and +0.04**                                             |
| 5   | Step speed (**R**)       | TRL's seconds over rlsmith's are between **0.85 and 1.10 in every session**: M4's 1.2x is missed |
| 6   | Rollout seconds (**R**)  | TRL's seconds over rlsmith's are between **1.15 and 1.45 in every session**                    |
| 7   | M4's rollout target (**R**) | tokens per second, rlsmith's over TRL's, is **below 1.5 in at least one session**: M4's 1.5x is missed |
| 8   | Steps in the budget (**R**) | **TRL completes more steps than rlsmith in every session**                                  |
| 9   | The evaluations repeat   | the base model solves **the same problems in all three sessions**, and rlsmith's in-run evaluations solve the same problems as the shared ones |

**How each is computed:**

- Items 2 and 4 count problems over the three sessions, 3 x 1,319 = 3,957.
  Every band includes its ends, so item 2 is 396 to 672 problems gained and
  item 4 is -158 to 158.
- Items 5, 6 and 7 use the steps both arms ran in that session: step 0 up to
  the shorter run's last step, sums over sums, the first step included. A
  ratio above 1 means rlsmith is faster. TRL's rollout seconds are its slower
  process's.
- Item 7 is M4's measure. rlsmith's tokens are the ones it keeps; TRL's
  include the stop text and the end token, which favours TRL slightly.
- M4's targets count as met only if they hold in every session, so in both
  arm orders. The scorer prints both answers whatever the items say.

**Why these bands:**

- Items 1 and 2: the scored math session gained +0.137 (95% +0.109 to +0.166)
  in 55 steps on seed 0. nanoserve's GSM8K runs on the same base model and
  learning rate (nanoserve docs/rl_s2_t4.md) gained 0.126 by step 25 of 64
  prompts and 0.148 by step 100, mean of three seeds.
- Items 3 and 4: both arms run the same update, at the same batch and learning
  rate, for about as many steps, so they should land close together. The
  rehearsal's +0.02 (95% -0.09 to +0.13) is too wide to say more. The width of
  item 4's band is a judgement.
- Item 5: the rehearsal's ratio was 0.98 over four steps. TRL's steps after
  its first took 39.8 to 41.0 s. rlsmith's over the scored math session's 55
  steps had a median of 41.4 s and ran from 34.2 to 48.0 s.
- Item 6: the rehearsal's ratio was 1.33. TRL's rollout lasts as long as its
  longest completion, and with 128 in each process one usually reaches the
  512-token limit, so its time should stay near 29 to 30 s.
- Item 7: the rehearsal's ratio was 1.71, but rlsmith's completions were 1.28
  times as long as TRL's there. If the two policies' lengths were equal, it
  would be near item 6's ratio. This is the least certain item.
- Item 8: in the rehearsal TRL ran 5 steps and rlsmith 4. rlsmith's 40 minutes
  also hold back time for its final evaluation (about 110 s), and TRL's do
  not. At 40.5 s a step TRL should run about 59 steps, against the 55
  rlsmith ran on seed 0.
- Item 9: `rlsmith eval --strict` has matched every earlier session's scores
  item by item, and the rehearsal's in-run and shared evaluations agreed.

**When the study is void.** The scorer scores nothing if any session's record
is missing or unfinished, or if in any session:

- the kernel didn't run the pinned commit in mode `scored`, or ran a seed or
  an arm order that is not in the table above;
- a part didn't exit 0;
- a model was not scored on all 1,319 problems, or the three models were not
  scored on the same ones;
- a setting is not the planned one: for both arms the model, 40 minutes, the
  seed, 32 prompts of 8 completions, learning rate 3e-6; for TRL also the
  version, `ddp2-b8`, its optimizer and loss, the stop texts being passed,
  and its prompts having the same tokens as rlsmith's;
- an arm reached the 200-step cap, or its step records are incomplete.

A void session may be run once more at the same pin, after a dated addendum
here says why and a verifier has read it, and only inside the allocation
above. The other sessions stand. A missed item is never a reason to rerun.

**The result is only a hit or a miss on each item.** No later number changes
these bands; a correction is a dated addendum below.

## Limits

- **One task, one 0.5B model, one batch size, one kind of GPU.** Nothing here
  says how the two compare on a larger model, on one GPU, or against TRL with
  vLLM rollouts.
- **TRL's settings are moved off its defaults** so that both arms run the same
  update. TRL as shipped is not measured.
- **Three seeds.** The scorer's pooled interval resamples problems, not seeds,
  so it understates how much a fourth seed could differ.
- **The arm order alternates between sessions, not inside one.** SPEC.md asks
  for A B B A in one session. Two 40-minute arms twice over would be about
  three hours of one session, so each session runs each arm once, and a speed
  claim must hold in every session.
- **Library versions are what pip installs on the day**, except TRL's, which is
  pinned. Each record holds them, and the scorer prints them.
