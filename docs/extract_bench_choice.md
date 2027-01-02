# A public extraction benchmark for rlsmith: the dataset choice

**Status (2026-12-30): a choice and a built task. Nothing has run on a GPU
and nothing here is a score of rlsmith.**

rlsmith's one scored result is on its own synthetic JSON-extraction
generator. This doc picks one public structured-extraction dataset with
published baselines to build as a benchmark task, says why, and records what
was checked about it. The task is `bench/tasks/snips_slots.py`; the plan for
its first GPU session is [the rehearsal plan](extract_bench_rehearsal_t4.md).

**The choice is SNIPS intent and slot filling, in the standard split of Goo
et al.** The runner-up is MultiWOZ dialogue state tracking.

## How to read this

Every outside fact names its source, and the sources are listed with their
URLs at the end. All were read on 2026-12-30. There are two kinds of reading:

- **direct**: the page, file or API response was fetched and its text or
  table read as written. Licences marked direct were read in the
  repository's own licence file or README.
- **†**: read through a fetch tool's summary of the page and not checked
  against the page's text. Treat these as unverified. The choice doesn't
  rest on any of them.

A published figure is quoted exactly as its source prints it. Counts about
the task as built come from `bench/snips_dataset_check.py`, which ran once on
the real data and wrote `results/extract_bench_dataset.json`.

## What the task needs

1. **Licence.** The data can be downloaded inside a public Kaggle kernel and
   scores on it published, with no sign-up, access request or terms beyond a
   standard open licence.
2. **A published baseline that can be computed the same way**: exact match,
   or slot or entity F1 with the standard script, ideally from both a small
   fine-tuned model and an LLM.
3. **Fit.** A flat or shallow record inside the constrained decoder's schema
   subset, short inputs, a standard split with enough training rows and a
   held-out split of a few hundred to a few thousand, a deterministic reward.
4. **Headroom.** A 0.5B model should start somewhere between hopeless and
   solved, with some correct answers in eight tries.
5. **Honesty risk.** Label noise, contamination, and conventions a model
   can't guess unless the prompt states them.

## Candidates

Splits are train / test. "Small" is a fine-tuned model of BERT-base size or
below; "LLM" is zero-shot.

| dataset                     | kind             | licence                                           | split                    | small, as published                                       | LLM, as published                                      | decision                                                                      |
| --------------------------- | ---------------- | ------------------------------------------------- | ------------------------ | --------------------------------------------------------- | ------------------------------------------------------ | ----------------------------------------------------------------------------- |
| SNIPS, Goo et al. split     | slot filling     | CC0-1.0, direct                                   | 13,084 / 700             | frame accuracy 92.8, slot F1 97.0 (Joint BERT)            | frame accuracy 28.86, slot F1 58.24 (ChatGPT)          | **chosen**                                                                    |
| ATIS                        | slot filling     | not verified: the LDC page was down; a mirror states none | 4,478 / 893      | frame accuracy 88.2, slot F1 96.1 (Joint BERT)            | slot F1 15.71 (ChatGPT)                                | no open licence found                                                         |
| MultiWOZ 2.4                | dialogue state   | MIT, direct                                       | 1,000 test dialogues     | joint goal accuracy 55.05 (TRADE)                         | joint goal accuracy 31.5 (ChatGPT, on version 2.1)     | **runner-up**: long inputs, noisy training labels                             |
| WNUT-17                     | short-text NER   | CC-BY-4.0, direct                                 | 3,394 / 1,287 †          | entity F1 52.8 (XLM-R base) †                             | none found                                             | built on unseen entities, so a low ceiling; entity F1 only                    |
| Few-NERD, supervised        | NER              | CC-BY-SA-4.0, direct                              | 131,767 / 37,648         | F1 67.13 (BERT-Tagger)                                    | none found                                             | 66 entity types †; the test split is far too large; share-alike               |
| MIT Restaurant              | short-text NER   | none stated on the download page †                | counts differ by source † | entity F1 81.02 (BERT-base)                              | entity F1 32.8 (ChatGPT)                               | no licence                                                                    |
| CoNLL-2003                  | NER              | not open: the text is Reuters' †                  | not looked up            | F1 92.40 (BERT-base)                                      | not looked up                                          | licence                                                                       |
| SROIE                       | receipt fields   | not verified at its source †                      | 626 / 347 †              | F1 0.9099 (BERT-base, text only) †                        | none found                                             | licence; OCR text is long; receipts share templates across the split †        |
| CORD                        | receipt fields   | CC-BY-4.0, direct                                 | 800 / 100 †              | none found for text only                                  | none found                                             | nested records; 100 test receipts give too wide an interval                   |

Where each published figure comes from: Joint BERT is Chen et al., Table 2;
the ChatGPT rows for SNIPS and ATIS are Pan et al., Tables 3 and 5; TRADE on
MultiWOZ 2.4 is Ye et al., Table 4; ChatGPT on MultiWOZ is Heck et al.;
Few-NERD's sizes and BERT-Tagger are Ding et al., Tables 3 and 4; BERT-base
on MIT Restaurant and CoNLL-2003 and ChatGPT on MIT Restaurant are Zhou et
al., Table 2 and the zero-shot table; ATIS's split is Goo et al., Table 1.

Three candidates fail on the first criterion alone. ATIS is the closest
sibling of SNIPS (same papers, same three metrics, and more room: ChatGPT's
slot F1 is 15.71) and would be the runner-up with a licence; none could be
verified. Two of the NER sets with a clear licence, WNUT-17 and Few-NERD,
publish entity F1 only, so there is no whole-record figure to stand beside
an exact-match verdict.

## Why SNIPS

**Licence.** The source repository's licence file is CC0 1.0 Universal, and
GitHub reports CC0-1.0 for it. There is no sign-up. Its README asks any
publication that uses the data to cite Coucke et al.; this doc and the task
file do. CC0 would allow a sample in the tests, but none is committed: the
tests need no real row, so they use hand-written rows in the source's shape,
marked as such.

**Baselines that can be computed the same way.** Papers on this benchmark
report three numbers on the same 700 test utterances: intent accuracy, slot
F1 and sentence-level frame accuracy. Goo et al.'s released code computes
slot F1 with a port of `conlleval` (micro F1 over chunks) and frame accuracy
as "the intent is right and every tag is right". The task file's
`standard_metrics` computes those three from the model's JSON outputs, next
to the exact-record verdict. Frame accuracy is a published whole-utterance
exact-match number, which is what the verdict is.

**Fit.** The record is flat: an intent and a list of slot and value pairs.
The schema is inside the constrained decoder's subset (tested). Utterances
are short: 9 words on average and 35 at most. The split is standard and its
sizes suit: 13,084 training and 700 test utterances.

**Headroom.** Fine-tuned small models reach 75.5 (a BiLSTM, Goo et al.) to
92.8 (Joint BERT) frame accuracy. ChatGPT, zero-shot, reaches 9.29 to 28.86
depending on the prompt (Pan et al., Table 5). Nothing published was found
for a 0.5B model, so where it starts is unknown until the preflight.

**Honesty risk.** Lower than the alternatives' but not nothing; the list is
under Limits.

## The task as built

**Pinned revision.** `sonos/nlu-benchmark` at commit
`b86ac7f1577868c42158d0dec77db50956046696`, the seven
`2017-06-custom-intent-engines/<Intent>/train_<Intent>_full.json` files, each
checked against a sha256 pinned in the task file on every read. The two
splits' rows are also pinned by digest, so a change to the text
normalization or the split fails at load instead of moving a score.

**The split.** Goo et al.'s files are the widely used form of this
benchmark, but their repository states no licence, so nothing is read from
it at run time. The task rebuilds the same split from the CC0 source: the
seven files hold 13,784 utterances, of which the standard test split is 700
and the standard training split the other 13,084. The task file lists the
700 by position. Rebuilt with the same text normalization (lower case, six
punctuation characters replaced by a space), the words, tags and intents
equal Goo et al.'s test and training files row for row. That list of
positions is the one thing derived from the unlicensed files: it records
which rows are test rows, and holds none of their text.

- **Held-out:** all 700 standard test utterances, 699 distinct texts,
  ordered by a content hash so that "the first 300" is fixed.
- **Train:** 13,020. The standard training split holds 64 utterances whose
  text is also a test utterance's (26 of the test utterances have such a
  twin). The published baselines trained with them; the task drops them, so
  no held-out text is ever a training prompt.

**The record.** `{"intent": ..., "slots": [{"slot": ..., "value": ...}, ...]}`
with the slots in the order their words appear. There are 7 intents, 39 slot
names (72 tag labels in the standard files) and 1 to 8 slots per utterance.
The slots are a list because a slot name can repeat: 61 of the 13,784
utterances repeat one.

**The prompt** states the format, the rules (copy the words, lower case, in
order, at least one slot) and, for each intent, its slots with what goes in
each. It gives 123 example values, every one of them a value the training
split gives that slot, and one hand-written worked example that is not a
dataset utterance. Both properties are asserted by the check script. A
prompt is 918 tokens on average and 940 at most with the model's tokenizer;
a reference answer is 49 on average and 126 at most, under a 200-token
limit.

**The verdict's metric** is the exact record, strict: one JSON value and
nothing else, valid under the schema, the right intent, and the reference's
slot list pair for pair and in order. The training reward gives partial
credit (validity, the intent, and an order-aware F1 over the pairs) and is
1.0 only when the metric is.

**Checked on the real data** (`results/extract_bench_dataset.json`): all
13,784 references validate against the schema and score 1.0 under both the
metric and the reward. The constrained decoder can produce every held-out
reference. It cannot produce 1 training reference, which holds the
replacement character U+FFFD because one source file has an invalid byte;
the standard files hold the same character.

## The published baselines

On the 700 test utterances, as printed (percent):

| model                        | source              | intent accuracy | slot F1 | frame accuracy |
| ---------------------------- | ------------------- | --------------- | ------- | -------------- |
| Joint Seq.                   | Goo et al., Table 3 | 96.9            | 87.3    | 73.2           |
| Attention BiRNN              | Goo et al., Table 3 | 96.7            | 87.8    | 74.1           |
| Slot-Gated, full attention   | Goo et al., Table 3 | 97.0            | 88.8    | 75.5           |
| Slot-Gated, intent attention | Goo et al., Table 3 | 96.8            | 88.3    | 74.6           |
| Joint BERT                   | Chen et al., Table 2 | 98.6           | 97.0    | 92.8           |
| Joint BERT + CRF             | Chen et al., Table 2 | 98.4           | 96.7    | 92.6           |
| GPT-3.5, zero-shot           | Pan et al., Table 3 | 98.00           | 68.90   | not given      |
| Codex, zero-shot             | Pan et al., Table 3 | 98.42           | 68.90   | not given      |
| ChatGPT, slot names only     | Pan et al., Table 5 | 96.43           | 25.78   | 9.29           |
| ChatGPT, with descriptions   | Pan et al., Table 5 | 96.00           | 33.88   | 12.57          |
| ChatGPT, with an example     | Pan et al., Table 5 | 97.71           | 58.24   | 28.86          |
| ChatGPT, with both           | Pan et al., Table 5 | 96.00           | 59.08   | 26.29          |

What the sources do and don't say:

- Goo et al.'s figures are averages over 20 runs. Their code defines the two
  slot-level metrics as described above.
- Chen et al. use "the same data division as Goo et al." and don't describe
  how the metrics are computed.
- Pan et al. call the third column "overall". They don't say how slot F1 is
  computed from generated text, or how many test utterances were used. Their
  figures are a reference point for a prompted model, not a number this task
  can be held to.

## How the comparison is not like for like

- **Training signal.** The published small models are taggers trained on a
  label per token. rlsmith's model writes JSON and learns from a reward
  computed from the same labels.
- **Strictness.** The verdict needs strict JSON, schema validity and slot
  order. Frame accuracy needs none of those, so `standard_metrics` reports it
  separately and doesn't ask for schema validity. Fences or prose around the
  JSON still count as no prediction.
- **Projection.** A tagger's output has positions; a record doesn't.
  `standard_metrics` places each predicted value back on the utterance's
  words, in order. One held-out reference has a value that occurs more than
  once in its utterance and lands on the wrong occurrence, so 699 of the 700
  references project back to their own tags (13,777 of all 13,784). A
  perfect model would therefore score 699 of 700 on frame accuracy here.
  The error can only lower rlsmith's figures.
- **Training rows.** The published models trained on all 13,084 rows; this
  task trains on 13,020.

## Runner-up, and what would change the choice

**MultiWOZ 2.4 dialogue state tracking.** Its headline metric, joint goal
accuracy, is an exact match over a flat record, the licence is MIT, and there
are both small-model and LLM figures: TRADE scores 48.62 on version 2.0,
45.60 on 2.1 and 55.05 on 2.4 (Ye et al., Table 4), and ChatGPT 31.5
zero-shot on 2.1's 1,000 test dialogues (Heck et al.). It is second for
three reasons. The input is a whole dialogue, far longer than an utterance,
which costs GPU time this project is short of. Version 2.4 corrected the
state annotations of 41.17 percent of the validation and test turns and left
the training split as it was (Ye et al., Table 2), so the training labels are
known to be noisy. And papers normalize slot values differently before
scoring, which weakens "computed the same way".

What would move the choice to it:

- the rehearsal's check, on 64 training prompts, says TOO HARD or TOO EASY.
  That reopens the dataset choice, not the prompt, which is fixed (below);
- the owner judges that a split list derived from an unlicensed copy is not
  acceptable. A fallback inside SNIPS exists for that case: the source's own
  700 `validate_*` utterances are Goo et al.'s development split and need no
  derived list, but published figures are on the test split;
- a headline exact-match metric with more LLM baselines matters more than
  GPU cost.

## CPU look and the prompt choice (unscored, 2026-12-31)

Before any GPU session, prompt drafts were run on CPU on the base model, on
TRAINING rows only. The table has the two the choice was between: a greedy look at 48 rows
([record](../results/extract_bench_cpu_look.json)) and `rlsmith check` at
16 prompts x 8 samples, seed 0. Nothing here is a held-out figure or a
score of rlsmith.

| Prompt | Characters | Longest prompt (tokens) | Greedy reward mean, plain / constrained | Intent accuracy | Slot F1 | Exact records of 48 | `rlsmith check` | pass@1 | pass@8 | Learnable groups | Sampled reward mean |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| one worked example (used) | 3,520 | 930 | 0.323 / 0.399 | 0.667 | 0.151 | 1 | GO | 0.016 | 0.125 | 1.00 | 0.256 |
| seven worked examples | 5,228 | 1,420 | 0.444 / 0.444 | 0.8125 | 0.285 | 1 | TOO HARD | 0.000 | 0.000 | 1.00 | 0.359 |

The seven-example check is its own [record](../results/extract_bench_cpu_check_v3.json).
Two other seven-example drafts were tried and dropped: one had a dataset
utterance among its examples, and one had a tightened rule about slots.

**The check separates these prompts only weakly.** At 16 prompts, GO is 2
prompts solved at least once in eight samples, and TOO HARD is none. An
[earlier check](../results/extract_bench_cpu_checks_earlier.json) of the same
one-example prompt solved 1 of 16, also GO; one fewer would have been TOO
HARD. The first seven-example draft also solved none. The rehearsal's check
part runs 64 prompts and is the better reading of whether the task is GO.

**A dated rule change (2026-12-31).** Control, the session that coordinates
this project's work, ruled it in its message of 08:54Z that day: "v1. A
benchmark of rlsmith on a task its own check rejects undercuts the product's
main pitch." It asked for this note and for no second look after the
rehearsal; v1 is the one-example prompt. The rule written
for this choice on 2026-12-30 was to keep the draft with the higher plain
greedy reward mean, which is the seven-example prompt. It is replaced, before
any GPU run, by this one: the benchmark uses a prompt that rlsmith's own
preflight accepts (GO). A benchmark of rlsmith on a task its own check
rejects as too hard would contradict the advice the product gives its users.
So the task keeps the one-example prompt, and the prompt choice is not
revisited after the rehearsal. If the rehearsal's check says TOO HARD on 64
prompts, the dataset choice is reopened (above), not the prompt.

## Unknown until the preflight

- The 0.5B model's starting point: its exact-record rate, pass@1 and pass@8.
  No published figure for a model this size was found.
- Whether eight samples per prompt find enough correct records for GRPO to
  learn from.
- Step time and memory with a 918-token prompt. The step times on record
  are the json, math and code examples', on their own prompts.
- How far constrained decoding moves the base rate.

## Limits

- **Contamination.** The dataset has been public since 2017, so the base
  model has probably seen its text and maybe its labels. That raises the
  base and the tuned model alike; the verdict is their difference.
- **The standard split's overlap.** 26 test utterances have a twin in the
  standard training split. The task removes the twins from training; the
  published baselines didn't.
- **The split list** comes from aligning the CC0 source with an unlicensed
  preprocessed copy (above).
- **Labels.** One utterance in the corpus is annotated two ways. Slot names
  are terse (`object_type`, `sort`) and several conventions can't be guessed
  (a playlist's value leaves out the word "playlist"), which is why the
  prompt carries a gloss and training-split examples per slot.
- **Intent is nearly free.** Every model in the table is above 96 percent on
  intent, so the record is decided by the slots.
- **The prompt is the one the check accepts, not the one with the best
  base.** On the 48 training rows its greedy reward mean is 0.323 against the
  seven-example draft's 0.444 and its slot F1 is 0.151 against 0.285; both
  solve 1 of 48. So a base figure on this prompt doesn't state what the model
  can do on SNIPS, and a tuned gain starts from a weaker base than the other
  draft's.
- **Interval width.** With 700 held-out utterances a rate near one half has
  a 95% interval of about 3.8 points either side; on the rehearsal's 300 it
  is about 5.7.
- **The † facts** were not read at their source.

## Sources

All read on 2026-12-30.

- Coucke et al., 2018, "Snips Voice Platform", <https://arxiv.org/abs/1805.10190>.
  The data: <https://github.com/sonos/nlu-benchmark> (licence file and
  GitHub's licence field, direct).
- Goo et al., 2018, "Slot-Gated Modeling for Joint Slot Filling and Intent
  Prediction", NAACL, <https://aclanthology.org/N18-2118/> (the paper's PDF,
  direct). Code and preprocessed files:
  <https://github.com/MiuLab/SlotGated-SLU> at
  `61f0307c729b1fad479ef1de94aa5ac5dee601b0` (no licence; direct).
- Chen et al., 2019, "BERT for Joint Intent Classification and Slot
  Filling", <https://arxiv.org/abs/1902.10909> (direct).
- Pan et al., 2023, "A Preliminary Evaluation of ChatGPT for Zero-shot
  Dialogue Understanding", <https://arxiv.org/abs/2304.04256> (direct).
- ATIS: the LDC catalogue, <https://catalog.ldc.upenn.edu/>, was down for
  maintenance; a mirror, <https://github.com/tuetschek/atis>, states no
  licence.
- MultiWOZ: <https://github.com/budzianowski/multiwoz> and
  <https://github.com/smartyfh/MultiWOZ2.4> (GitHub's licence field,
  direct). Ye et al., 2021, "MultiWOZ 2.4", <https://arxiv.org/abs/2104.00773>
  (direct). Heck et al., 2023, "ChatGPT for Zero-shot Dialogue State
  Tracking", <https://arxiv.org/abs/2306.01386> (direct).
- WNUT-17: <https://github.com/leondz/emerging_entities_17> (README,
  direct). Its sizes and the XLM-R figure: †.
- Few-NERD: <https://github.com/thunlp/Few-NERD> (README, direct). Ding et
  al., 2021, <https://arxiv.org/abs/2105.07464> (direct).
- MIT Restaurant: <https://sls.csail.mit.edu/downloads/restaurant/> (†).
  Zhou et al., 2023, "UniversalNER", <https://arxiv.org/abs/2308.03279>
  (direct).
- CoNLL-2003 and SROIE: †. SROIE's BERT-base figure is from the LayoutLM
  paper, <https://arxiv.org/abs/1912.13318> (†).
- CORD: <https://github.com/clovaai/cord> (README, direct).
