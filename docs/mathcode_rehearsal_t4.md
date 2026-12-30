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
