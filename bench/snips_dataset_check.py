"""Check bench/tasks/snips_slots.py against the real dataset, once, and
write the counts docs/extract_bench_choice.md quotes.

    RLSMITH_BENCH_DATA=<empty dir> uv run python -I bench/snips_dataset_check.py \\
        --standard <dir> --tokenizer Qwen/Qwen2.5-0.5B-Instruct \\
        --out results/extract_bench_dataset.json

It downloads the seven pinned source files (4.5 MB) through the task's own
loader, so it needs the network; no test runs it. `--standard` is a
directory holding the widely used preprocessed files of Goo et al. (2018),
github.com/MiuLab/SlotGated-SLU at 61f0307c729b1fad479ef1de94aa5ac5dee601b0,
its `data/snips` directory (`{train,valid,test}/{seq.in,seq.out,label}`).
That repository states no licence, so its files are read
here for the comparison and never committed.

Every check is an assertion: the script fails rather than write a count
that does not hold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "bench" / "tasks" / "snips_slots.py"


def standard_rows(d: Path, split: str) -> list[tuple]:
    """(words, tags, intent) per utterance of the standard files."""
    cols = [
        (d / split / name).read_text(encoding="utf-8").split("\n")
        for name in ("seq.in", "seq.out", "label")
    ]
    return [
        (tuple(a.split()), tuple(b.split()), c.strip())
        for a, b, c in zip(*cols, strict=True)
        if a.strip() or c.strip()
    ]


def as_standard(row: dict) -> tuple:
    return (tuple(row["text"].split()), tuple(row["tags"]), row["record"]["intent"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--standard", required=True, type=Path)
    ap.add_argument("--tokenizer", default=None, help="a model id, for token counts")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)

    import jsonschema

    from rlsmith._vendor.nanoserve.server.constrained import JsonAutomaton
    from rlsmith.task import load_task, row_key

    task = load_task(TASK)
    t = sys.modules[task.metric.__module__]
    assert t.sample_dir() is None and task.name == t.NAME
    train, held = task.rows("train"), task.rows("heldout")
    every = train + held
    res: dict = {
        "task": task.name,
        "source": {
            "repo": "sonos/nlu-benchmark",
            "commit": t.SOURCE_COMMIT,
            "licence": "CC0-1.0",
            "sha256": t.SOURCE_SHA256,
        },
        "rows": {"train": len(train), "heldout": len(held)},
        "rows_sha256": {"train": t.rows_digest(train), "heldout": t.rows_digest(held)},
    }
    assert res["rows"] == t.COUNTS and res["rows_sha256"] == t.ROWS_SHA256

    # the source: every utterance of the seven files
    source = [r for i in t.INTENTS for r in t.source_rows(i, t.source(i))]
    res["source_rows"] = len(source)
    res["source_rows_by_intent"] = dict(Counter(r["record"]["intent"] for r in source))
    res["heldout_by_intent"] = dict(Counter(r["record"]["intent"] for r in held))
    res["heldout_first_300_by_intent"] = dict(
        Counter(r["record"]["intent"] for r in held[:300])
    )

    # the standard split, row for row
    std = {s: standard_rows(a.standard, s) for s in ("train", "valid", "test")}
    res["standard"] = {s: len(v) for s, v in std.items()}
    assert Counter(as_standard(r) for r in held) == Counter(std["test"])
    dropped = [r for r in source if r["id"] not in {x["id"] for x in every}]
    assert Counter(as_standard(r) for r in train + dropped) == Counter(std["train"])
    held_text = {r["text"] for r in held}
    assert all(r["text"] in held_text for r in dropped)
    assert not held_text & {r["text"] for r in train}
    res["train_rows_dropped_for_heldout_text"] = len(dropped)
    res["heldout_rows_whose_text_was_in_standard_train"] = sum(
        r["text"] in {d["text"] for d in dropped} for r in held
    )
    res["heldout_distinct_texts"] = len(held_text)
    assert len({row_key(r) for r in every}) == len(every)

    # the labels
    tags = {x for r in source for x in r["tags"]}
    res["tag_labels_in_source"] = len(tags)
    res["tag_labels_in_standard_train"] = len(
        {x for _, ys, _ in std["train"] for x in ys}
    )
    res["slot_names"] = len(t.SLOT_NAMES)
    res["intent_slot_pairs"] = sum(len(v) for v in t.SLOTS.values())
    seen = {
        (r["record"]["intent"], s["slot"]) for r in source for s in r["record"]["slots"]
    }
    assert seen == {(i, s) for i, v in t.SLOTS.items() for s in v}
    res["rows_repeating_a_slot"] = {
        name: sum(
            len({s["slot"] for s in r["record"]["slots"]}) < len(r["record"]["slots"])
            for r in rows
        )
        for name, rows in (("source", source), ("heldout", held))
    }
    n_slots = [len(r["record"]["slots"]) for r in source]
    res["slots_per_row"] = {"min": min(n_slots), "max": max(n_slots)}
    res["words_per_row"] = {
        "mean": sum(len(r["tags"]) for r in source) / len(source),
        "max": max(len(r["tags"]) for r in source),
    }
    res["value_chars_max"] = max(
        len(s["value"]) for r in source for s in r["record"]["slots"]
    )
    assert res["slots_per_row"]["max"] <= t.MAX_SLOTS
    assert res["value_chars_max"] <= t.MAX_VALUE_CHARS

    # every reference is valid, scores 1.0, is inside the constrained
    # decoder's subset, and projects back onto its own tags
    auto = JsonAutomaton(t.SCHEMA)

    def round_trips(r: dict) -> bool:
        pairs = [(s["slot"], s["value"]) for s in r["record"]["slots"]]
        spans, unplaced = t.project(r["text"].split(), pairs)
        return not unplaced and t.tags_of(len(r["tags"]), spans) == r["tags"]

    # The decoder never emits U+FFFD (it is what half a UTF-8 character
    # decodes to), so a reference holding one can't be produced under the
    # schema. One training utterance does (the source file's invalid byte);
    # no held-out utterance may.
    outside = []
    for r in source:
        out = json.dumps(r["record"], ensure_ascii=False)
        jsonschema.validate(r["record"], t.SCHEMA)
        assert t.exact(out, r) == 1.0 and t.reward(out, r) == 1.0, r["id"]
        if not auto.accepts(out):
            assert "\ufffd" in out, r["id"]
            outside.append(r["id"])
        assert t.tags_of(len(r["tags"]), sorted(t.chunks(r["tags"]))) == r["tags"]
    res["references_valid_and_scoring_one"] = len(source)
    held_ids = {r["id"] for r in held}
    assert not held_ids & set(outside)
    res["references_the_constrained_decoder_cannot_produce"] = {
        "source": len(outside),
        "heldout": len(held_ids & set(outside)),
        "ids": outside,
    }
    res["rows_with_non_ascii_text"] = {
        "source": sum(not r["text"].isascii() for r in source),
        "heldout": sum(not r["text"].isascii() for r in held),
    }
    res["references_whose_projection_is_their_tags"] = {
        "source": sum(map(round_trips, source)),
        "heldout": sum(map(round_trips, held)),
    }
    gold = [json.dumps(r["record"], ensure_ascii=False) for r in held]
    m = t.standard_metrics(gold, held)
    res["standard_metrics_of_the_references"] = {
        k: m[k]
        for k in ("intent_accuracy", "slot_f1", "frame_accuracy", "exact_record")
    }
    res["heldout_reference_chunks"] = m["chunks"]["reference"]
    # a value that occurs twice in its utterance: where projection could err
    res["heldout_rows_with_a_value_occurring_twice"] = sum(
        any(
            sum(
                r["text"].split()[i : i + len(v)] == v
                for i in range(len(r["tags"]) - len(v) + 1)
            )
            > 1
            for v in (s["value"].split() for s in r["record"]["slots"])
        )
        for r in held
    )

    # the prompt: no worked example is a dataset utterance, and every example
    # value in its glossary is a value the TRAINING split gives that slot
    texts = {r["text"] for r in source}
    for text, intent, pairs in t.EXAMPLES:
        assert text not in texts, text
        assert all(slot in t.SLOTS[intent] for slot, _ in pairs), text
        _, unplaced = t.project(text.split(), list(pairs))
        assert not unplaced, text
    res["prompt_examples"] = len(t.EXAMPLES)
    train_values = {
        (r["record"]["intent"], s["slot"], s["value"])
        for r in train
        for s in r["record"]["slots"]
    }
    examples = [
        (intent, slot, e)
        for intent, slots in t.SLOTS.items()
        for slot, (_, ex) in slots.items()
        for e in ex
    ]
    missing = [e for e in examples if e not in train_values]
    assert not missing, missing
    res["glossary_examples"] = len(examples)
    res["glossary_examples_that_are_training_values"] = len(examples) - len(missing)
    res["prompt_chars"] = len(t.SYSTEM)
    res["prompt_sha256"] = hashlib.sha256(t.SYSTEM.encode()).hexdigest()

    if a.tokenizer:
        from transformers import AutoTokenizer

        from rlsmith.task import renderer

        tok = AutoTokenizer.from_pretrained(a.tokenizer)
        render = renderer(tok)
        p_len = [len(tok(render(t.prompt(r)))["input_ids"]) for r in held]
        c_len = [
            len(tok(json.dumps(r["record"], ensure_ascii=False))["input_ids"])
            for r in source
        ]
        res["tokens"] = {
            "tokenizer": a.tokenizer,
            "heldout_prompt_max": max(p_len),
            "heldout_prompt_mean": sum(p_len) / len(p_len),
            "reference_max": max(c_len),
            "reference_mean": sum(c_len) / len(c_len),
            "max_tokens": t.MAX_TOKENS,
        }
        assert max(c_len) < t.MAX_TOKENS
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
