# Math and code rehearsal on Kaggle's 2x T4 (unscored)

**Status:** an UNSCORED, exploratory session. It makes no prediction and
nothing in it is a result for the README. It runs the math and code examples
through the product path once, so their scored predictions can be written
from measured numbers rather than guesses.

Kernel: `scripts/kaggle_json.py`, `MODE=mathcode`
(`scripts/kaggle_prepare.sh mathcode <sha>` writes
`rlsmith-mathcode-rehearsal`). Control's cap for it, 12-30: 1.1 GPU hours,
with a self-stop, from what is left of rlsmith's 3.0 h for the week of 12-26.

## What runs

One install (a fresh venv, `pip install git+<repo>@<sha>`), then for **math**
and then **code**, each under its own caps:

| Part  | math                                                               | code                                                  |
| ----- | ------------------------------------------------------------------ | ----------------------------------------------------- |
| check | `rlsmith init` + `rlsmith check`, 8 min cap                        | the same, 8 min cap                                   |
| train | `--minutes 15`, first 300 of 1,319 GSM8K test problems, 28 min cap | `--minutes 8`, all 257 MBPP test problems, 20 min cap |
| eval  | `rlsmith eval --constrained --strict`, 9 min cap                   | the same, 7 min cap                                   |

The session stops itself at 63 minutes (`session_s`), and a timer kills it
60 s later, so it uses at most 1.07 GPU hours. Code runs on what math leaves:
if math takes its caps in full, code is cut short, and the record says so.
A failed part doesn't stop the next example.

## What it measures, for the scored predictions

- install and check times; each check's verdict;
- the base model's held-out accuracy on the evaluated items, and the tuned
  model's after the short budget;
- seconds per step, completion lengths, steps per minute, memory per GPU;
- the learning curve inside the budget (`steps.accuracy`,
  `groups_learning`);
- whether `rlsmith eval --strict` matches the training run's own scores,
  item by item, for math and for code on these GPUs.

The record is `out/final.result.json` with a part per example
(`check_math`, `train_math`, `eval_math`, `check_code`, ...). It is committed
under `results/` when the session ends, labelled unscored.

## Outcome (2026-12-30): both examples ran; unscored

Kernel version 1, pushed at 04:28:40Z (after capacity refusals from 02:27Z),
installed `476066b5861a54b86856210c38692585069dead3`. It ended COMPLETE; the
kernel log ends at 2129.2 s (about 0.60 GPU hours of the 1.1 allowed). The
record is `results/mathcode_rehearsal.json` (the kernel's
`out/final.result.json`, byte for byte) and the log
`results/mathcode_rehearsal.log`. Figures here are rounded against rlsmith:
gains and accuracies down, costs (times, memory) up, interval ends outward,
and the base model in its own favour (up). The check part's descriptive
figures (pass@k, learnable groups, the probe, completion lengths) round to
nearest.

| Part       | seconds | ended at (min) |
| ---------- | ------- | -------------- |
| install    | 142.9   | 2.38           |
| check_math | 46.8    | 3.16           |
| train_math | 854.8   | 17.41          |
| eval_math  | 55.1    | 18.33          |
| check_code | 239.1   | 22.31          |
| train_code | 601.8   | 32.34          |
| eval_code  | 183.1   | 35.4           |

**Math** (Qwen2.5-0.5B base, GSM8K, first 300 of 1,319 test problems):

- check: GO, from the install command to the GO line 3.2 minutes; pass@1
  0.162, pass@8 0.547, learnable groups 0.547, highest probe 0.078.
- train: the 15-minute budget stopped it at 17 steps (median step 46.5 s,
  38.2 s at the first). Training accuracy went from 0.125 at step 0 to a
  median of 0.511 over steps 8-16. Peak memory 11.9 GB on the training card,
  3.8 GB on the rollout card.
- held-out: base 0.370, tuned 0.473, **+0.103 (95% +0.050 to +0.157),
  IMPROVED**, n 300. No flags. Mean completion length 160 -> 207 tokens.
- `rlsmith eval --strict` matched the run on every item, base and tuned
  (300 of 300 completions, scores and solved flags each).

**Code** (Qwen2.5-0.5B-Instruct, MBPP sanitized, all 257 held-out
problems):

- check: GO; pass@1 0.234, pass@8 0.656, learnable groups 0.797, highest
  probe 0.031.
- train: the 8-minute budget stopped it at 6 steps (median step 65.8 s,
  87.4 s at the first): each completion's tests run in a subprocess.
  Peak memory 11.6 GB and 3.4 GB.
- held-out: base 0.440, tuned 0.470, **+0.031 (95% -0.028 to +0.086), NO
  CLEAR CHANGE**, n 257.
- flag: **length drift**, mean held-out completion length 105 -> 39 tokens
  (0.37x). Training completions shrank from 126.5 to 45.4 tokens by step 5.
- `rlsmith eval --strict` matched the run on every item, base and tuned
  (257 of 257).

What this says for the scored predictions (not a result; the predictions
state their own bands before their runs):

- math gains inside 15 minutes; its interval cleared zero at 17 steps;
- code's six steps moved the point gain by about 3 points with an interval
  that spans zero, and the policy got much shorter, so a longer code run
  needs the length flag watched, not only the verdict;
- one session fits both examples with room: 35.4 of the 63 minutes.
