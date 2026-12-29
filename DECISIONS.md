# rlsmith decisions

Product calls Savi signs. Every entry has a "Savi:" line. A signed entry
changes only by a new dated entry below it.

**2026-12-29:** Savi signed every proposed entry as its default:
"are you waiting on things for me. i okay everything!" (relayed by
Control, 16:48Z). That OK does not cover three things, which still need
Savi's specific OK: the PyPI account and any public release (D-R-1),
money, and the F-1 rule (D-F-1, binding either way).

## F-1 visa (binding from the start, not a proposal)

### D-F-1 No money, no business, ever (while on F-1)

rlsmith is a free, MIT-licensed open-source project. It is never a business.

**Not allowed:**

- payments, paid tiers, a hosted paid service;
- ads, affiliate links;
- sponsorships, donations, GitHub Sponsors, `FUNDING.yml`, Open Collective,
  "buy me a coffee";
- bounties paid or received;
- consulting or paid support built on it;
- a company, LLC or DBA around it.

**Things that could look like self-employment, flagged:**

- **Compute credits, grants or "startup programs"** (cloud credits, GPU
  grants, accelerator perks) offered to the project. They can be read as
  compensation. Don't accept them without Savi checking with Penn ISSS
  first.
- **A company asking for paid integration, a contract, or "a version for
  us."** Decline. Pointing to the public repo is fine.
- **Swag, gifts or prizes** tied to the project (hackathon prizes included):
  ask ISSS first.
- **Job offers** that arrive through the project are normal recruiting.
  Accepting work is governed by Savi's CPT/OPT status, never done as
  contracting.
- **Unpaid** issues, PRs, reviews and answers to users are ordinary
  open-source participation and allowed.

Savi: ______ (not covered by the 2026-12-29 OK; binding without a signature)

## Product

### D-P-1 Name: `rlsmith` (signed 2026-12-29)

- **Free on PyPI** (checked 2026-12-24: 404 on pypi.org/pypi/rlsmith/json).
- **No meaningful GitHub collision:** 4 repos match, all unrelated, 0
  stars.
- **Rejected names:**
  - `nanogrpo`: joey00072/nanoGRPO has 145 stars.
  - `rlfit`: taken on PyPI. `rlcheck`: free, but it names only the preflight.
  - `smolrl`: could read as Hugging Face's "smol" brand.
- The command reads as a verb: `rlsmith check`, `rlsmith train`.

Savi: signed as the default, 2026-12-29 ("are you waiting on things for me. i okay everything!", relayed by Control, 16:48Z).

### D-P-2 Direction: a CLI for RL fine-tuning of small models, with the honest loop as the wedge (signed 2026-12-29)

- **Validated, as Control recommended, with a sharpened wedge.**
- The training loop alone is a crowded space: TRL's `trl grpo` CLI already
  takes a custom reward by dotted path, and Unsloth ships free-Colab GRPO
  notebooks.
- What nobody ships is the loop around the trainer: a preflight that says
  whether RL can work on the task, a paired held-out verdict on every run,
  reward-hacking flags, and serving on the same engine.
- **Alternatives considered and set aside:**
  - **An agent / multi-turn RL framework:** ART and verifiers own it, and
    it's heavier to finish.
  - **nanoserve as a product (an inference server):** it competes with
    Ollama and vLLM, and doesn't cover the "product" gap.
  - **An eval-only tool:** less cutting edge, and doesn't use the RL work.

Savi: signed as the default, 2026-12-29 ("are you waiting on things for me. i okay everything!", relayed by Control, 16:48Z).

### D-P-3 Users are a bonus; the bar is a finished product (signed 2026-12-29)

Done for v0.1 means:

- three examples with measured held-out gains;
- M1 and M3 met (or reported missed);
- the README with numbers and limits;
- CI green;
- PyPI only after Savi's OK.

Downloads, stars and issues are tracked, not targeted.

Savi: signed as the default, 2026-12-29 ("are you waiting on things for me. i okay everything!", relayed by Control, 16:48Z).

## Scope and source

### D-S-1 Vendor nanoserve's `rl/` and the `server/` modules it needs, unchanged (signed 2026-12-29)

- **Why not a dependency:** nanoserve isn't a package (`[tool.uv] package =
false`), and its top-level packages are named `server` and `rl`, which
  would collide in anyone's site-packages. Making nanoserve installable
  would mean changing a repo another session is working in.
- **The edit:** vendoring at a pinned SHA, with a mechanical rewrite of
  those imports, keeps the code byte-for-byte reviewable against upstream.
- **The check:** `tests/test_vendor.py` reverses the rewrite and compares
  each file against `git show <sha>:<path>`.
- **Re-vendoring** is one script run plus a new pin.

Savi: signed as the default, 2026-12-29 ("are you waiting on things for me. i okay everything!", relayed by Control, 16:48Z).

### D-S-2 The repo: public `Savi-Swar/rlsmith`, MIT (signed 2026-12-29)

- Python via uv, ruff and pytest; CI on every push from the first commit.
- **The repo's own CI runs CPU only.** GPU runs go through Kaggle under the
  shared ledger.

Savi: signed as the default, 2026-12-29 ("are you waiting on things for me. i okay everything!", relayed by Control, 16:48Z).

## Defaults

### D-T-1 Training defaults (signed 2026-12-29)

| Setting       | Default                                                      | Source                                                                       |
| ------------- | ------------------------------------------------------------ | ---------------------------------------------------------------------------- |
| Model         | Qwen2.5-0.5B-Instruct (chat tasks); Qwen2.5-0.5B base (math) | nanoserve's measured model                                                   |
| Learning rate | 3e-6                                                         | nanoserve RL session 1's calibration, PR 118                                 |
| Batch         | 32 prompts x 8 samples                                       | half of nanoserve's 64 x 8, for a faster first run on short-completion tasks |
| Sampling      | temperature 1.0                                              |                                                                              |
| Algorithm     | Dr. GRPO normalization, no KL, clip 0.2                      | nanoserve D-A-2, D-A-3                                                       |
| Evaluation    | held-out at step 0 and at the end, greedy                    |                                                                              |

Savi: signed as the default, 2026-12-29 ("are you waiting on things for me. i okay everything!", relayed by Control, 16:48Z).

### D-T-2 Code example model: Qwen2.5-0.5B-Instruct unless the preflight says TOO HARD, then Qwen2.5-Coder-0.5B-Instruct (signed 2026-12-29)

Savi: signed as the default, 2026-12-29 ("are you waiting on things for me. i okay everything!", relayed by Control, 16:48Z).

### D-T-3 Full fine-tuning in v0.1; LoRA with a merged-delta weight sync in v0.2 (signed 2026-12-29)

- Full fine-tuning is the path nanoserve measured.
- LoRA is the route to 1.5-3B on one T4. It needs a sync that writes
  W0 + scale x BA into the engine's tensors, since nanoserve's sync refuses
  LoRA engines.

Savi: signed as the default, 2026-12-29 ("are you waiting on things for me. i okay everything!", relayed by Control, 16:48Z).

### D-V-1 Verdict rule (signed 2026-12-29)

- **Solved:** a held-out item is solved when its metric is 1 or more.
  Partial credit doesn't count toward the verdict.
- **The interval:** the paired bootstrap 95% interval of the tuned model's
  share of held-out items solved minus the base model's (2,000 resamples,
  seed 0).
- **The labels:**
  - **IMPROVED** if the interval's lower end is above 0;
  - **WORSE** if its upper end is below 0;
  - **NO CLEAR CHANGE** otherwise.
- **The flags** (reward-metric gap, train-heldout gap, length drift,
  truncation, collapse; thresholds in SPEC.md section 4) are printed next
  to the verdict and never change it.

Savi: signed as the default, 2026-12-29 ("are you waiting on things for me. i okay everything!", relayed by Control, 16:48Z).

### D-V-2 Preflight thresholds (signed 2026-12-29; heuristic, recalibrated after the three examples)

The verdicts are tested in order:

1. **REWARD LOOKS GAMEABLE:** any probe's mean reward is 0.5 or more.
2. **TOO HARD:** pass@8 is below 0.05, or the learnable fraction is below
   0.10.
3. **TOO EASY:** pass@1 is above 0.90.
4. **GO:** otherwise.

Savi: signed as the default, 2026-12-29 ("are you waiting on things for me. i okay everything!", relayed by Control, 16:48Z).

### D-M-1 Success-metric targets (signed 2026-12-29): see SPEC.md section 6

Savi: signed as the default, 2026-12-29 ("are you waiting on things for me. i okay everything!", relayed by Control, 16:48Z).

## Release

### D-R-1 PyPI v0.1 only after Savi's explicit OK, asked through Control

- Creating the PyPI account is Savi's.
- The release uses a GitHub Actions trusted publisher, so no token is ever
  stored.
- Until then, installs use `pip install git+https://github.com/Savi-Swar/rlsmith`.

Savi: ______ (not covered by the 2026-12-29 OK; needs Savi's specific OK)
