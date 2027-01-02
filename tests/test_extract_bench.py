"""bench/tasks/snips_slots.py: the SNIPS slot-filling benchmark task.

No test here touches the network. The rows below are HAND-WRITTEN in the
shape of the source's `train_<Intent>_full.json` files; none is copied from
the dataset. The pinned dataset itself was checked once by
bench/snips_dataset_check.py, whose counts are results/extract_bench_dataset.json.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path

import jsonschema
import pytest

from rlsmith import cli
from rlsmith.task import load_task, row_key

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "bench" / "tasks" / "snips_slots.py"


def U(*chunks) -> dict:
    """One utterance in the source's shape: plain text chunks and
    (text, entity) chunks."""
    return {
        "data": [
            {"text": c} if isinstance(c, str) else {"text": c[0], "entity": c[1]}
            for c in chunks
        ]
    }


# hand-written, in the source's shape (see the module docstring)
SAMPLE = {
    "AddToPlaylist": [
        U(
            "Add ",
            ("Blue Monday", "entity_name"),
            " to ",
            ("my", "playlist_owner"),
            " ",
            ("Sunday Morning", "playlist"),
            " playlist.",
        ),  # fmt: skip
        U(
            "add the ",
            ("song", "music_item"),
            " by ",
            ("Nina Simone", "artist"),
            " to ",
            ("Rainy Day", "playlist"),
        ),  # fmt: skip
        U(
            "Put ",
            ("Lela's", "playlist_owner"),
            " ",
            ("track", "music_item"),
            " in ",
            ("Evening Run", "playlist"),
            ", please!",
        ),  # fmt: skip
        U(
            "add ",
            ("new", "playlist"),
            " ",
            ("tune", "music_item"),
            " to the ",
            ("deep focus", "playlist"),
            " list",
        ),  # fmt: skip
    ],
    "BookRestaurant": [
        U(
            "Book a ",
            ("bar", "restaurant_type"),
            " for ",
            ("two", "party_size_number"),
            " in ",
            ("Salem", "city"),
            ", ",
            ("OR", "state"),
        ),  # fmt: skip
        U(
            "I need a table for ",
            ("me and my dad", "party_size_description"),
            " at a ",
            ("pub", "restaurant_type"),
            " ",
            ("nearby", "spatial_relation"),
        ),  # fmt: skip
        U(
            "book a ",
            ("highly rated", "sort"),
            " ",
            ("diner", "restaurant_type"),
            " for ",
            ("six", "party_size_number"),
            " ",
            ("next week", "timeRange"),
        ),  # fmt: skip
        U(
            "reserve a ",
            ("cafe", "restaurant_type"),
            " with ",
            ("wifi", "facility"),
            " in ",
            ("Chile", "country"),
        ),  # fmt: skip
    ],
    "GetWeather": [
        U(
            "Will it ",
            ("rain", "condition_description"),
            " in ",
            ("Oslo", "city"),
            " ",
            ("tomorrow", "timeRange"),
            "?",
        ),  # fmt: skip
        U(
            "is it ",
            ("cold", "condition_temperature"),
            " ",
            ("here", "current_location"),
            " ",
            ("now", "timeRange"),
        ),  # fmt: skip
        U("weather in ", ("Peru", "country"), " ", ("next week", "timeRange")),
        U("What's the forecast for ", ("Pine Ridge Park", "geographic_poi")),
    ],
    "PlayMusic": [
        U("Play some ", ("techno", "genre"), " on ", ("Spotify", "service")),
        U(
            "play the ",
            ("newest", "sort"),
            " ",
            ("album", "music_item"),
            " by ",
            ("Otis Clay", "artist"),
        ),  # fmt: skip
        U("play ", ("eighties", "year"), " music"),
        U("Play the ", ("song", "music_item"), " ", ("Paper Boats", "track")),
    ],
    "RateBook": [
        U(
            "Rate ",
            ("this", "object_select"),
            " ",
            ("novel", "object_type"),
            " ",
            ("4", "rating_value"),
            " ",
            ("stars", "rating_unit"),
        ),  # fmt: skip
        U(
            "give ",
            ("The Long Road", "object_name"),
            " ",
            ("two", "rating_value"),
            " out of ",
            ("6", "best_rating"),
        ),  # fmt: skip
        U(
            "rate the ",
            ("current", "object_select"),
            " ",
            ("saga", "object_part_of_series_type"),
            " ",
            ("zero", "rating_value"),
            " ",
            ("points", "rating_unit"),
        ),  # fmt: skip
        U(
            "Rate ",
            ("this", "object_select"),
            " ",
            ("novel", "object_type"),
            " ",
            ("4", "rating_value"),
            " ",
            ("stars", "rating_unit"),
            ".",
        ),  # fmt: skip
    ],
    "SearchCreativeWork": [
        U(
            "Find the ",
            ("tv show", "object_type"),
            " ",
            ("Quiet Harbor", "object_name"),
        ),
        U("look up ", ("Seven Lamps", "object_name")),
        U("show me the ", ("game", "object_type"), " ", ("Lantern", "object_name")),
        U("find ", ("north by north", "object_name"), " ", ("trailer", "object_type")),
    ],
    "SearchScreeningEvent": [
        U(
            "Find ",
            ("movie times", "object_type"),
            " at the ",
            ("nearest", "spatial_relation"),
            " ",
            ("cinema", "object_location_type"),
        ),  # fmt: skip
        U(
            "is ",
            ("Glass River", "movie_name"),
            " playing at ",
            ("Star Theatres", "location_name"),
        ),  # fmt: skip
        U(
            "show ",
            ("animated movies", "movie_type"),
            " ",
            ("nearby", "spatial_relation"),
        ),
        U("what ", ("films", "movie_type"), " are on ", ("in one hour", "timeRange")),
    ],
}
# RateBook rows 0 and 3 are the same utterance once normalized: 3 is held
# out, so 0 must leave the training split
HELDOUT = {
    "AddToPlaylist": [0, 3],
    "BookRestaurant": [2],
    "GetWeather": [0],
    "PlayMusic": [1],
    "RateBook": [3],
    "SearchCreativeWork": [3],
    "SearchScreeningEvent": [1],
}


def write_sample(d: Path, sample=SAMPLE, heldout=HELDOUT) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    for intent, rows in sample.items():
        (d / f"train_{intent}_full.json").write_text(json.dumps({intent: rows}))
    (d / "heldout.json").write_text(json.dumps(heldout))
    return d


def load(monkeypatch, sample: Path | None):
    """The task and its module, freshly imported."""
    if sample is None:
        monkeypatch.delenv("RLSMITH_SNIPS_SAMPLE", raising=False)
    else:
        monkeypatch.setenv("RLSMITH_SNIPS_SAMPLE", str(sample))
    task = load_task(TASK)
    return task, sys.modules[task.metric.__module__]


@pytest.fixture
def sample(tmp_path):
    return write_sample(tmp_path / "sample")


@pytest.fixture
def t(monkeypatch, sample):
    return load(monkeypatch, sample)[1]


@pytest.fixture
def row(t):
    """RateBook: rate this novel 4 stars."""
    return next(r for r in t.rows("heldout") if r["id"] == "RateBook-3")


def reply(intent: str, *pairs: tuple[str, str]) -> str:
    return json.dumps(
        {"intent": intent, "slots": [{"slot": s, "value": v} for s, v in pairs]}
    )


GOLD = (
    ("object_select", "this"),
    ("object_type", "novel"),
    ("rating_value", "4"),
    ("rating_unit", "stars"),
)


# --- the data ----------------------------------------------------------------


def test_an_utterance_is_normalized_as_the_standard_files_are(t):
    words, tags, slots = t.utterance(
        U(
            "Put ",
            ("Lela's", "playlist_owner"),
            " ",
            ("Top-40 Hits", "playlist"),
            " on; ok? Yes, 5:30!",
        )["data"]  # fmt: skip
    )
    # lower case; . ? ' , ! ; become spaces; - and : stay
    assert words == ["put", "lela", "s", "top-40", "hits", "on", "ok", "yes", "5:30"]
    assert tags == ["O", "B-playlist_owner", "I-playlist_owner", "B-playlist"] + [
        "I-playlist",
        "O",
        "O",
        "O",
        "O",
    ]
    assert slots == [
        {"slot": "playlist_owner", "value": "lela s"},
        {"slot": "playlist", "value": "top-40 hits"},
    ]


def test_a_source_file_that_is_not_utf8_is_read_with_replacement(t):
    data = b'{"PlayMusic": [{"data": [{"text": "play "}, {"text": "caf\xe9 sol", "entity": "album"}]}]}'
    (r,) = t.source_rows("PlayMusic", data)
    assert r["text"] == "play caf\ufffd sol" and r["id"] == "PlayMusic-0"
    assert r["record"] == {
        "intent": "PlayMusic",
        "slots": [{"slot": "album", "value": "caf\ufffd sol"}],
    }
    assert r["tags"] == ["O", "B-album", "I-album"]


def test_split_sizes_and_no_text_is_in_both_splits(t):
    train, held = t.rows("train"), t.rows("heldout")
    assert len(held) == sum(len(v) for v in HELDOUT.values()) == 8
    # 28 rows, 8 held out, and RateBook-0 dropped: its text is a held-out text
    assert len(train) == 28 - 8 - 1
    assert "RateBook-0" not in {r["id"] for r in train + held}
    assert not {r["text"] for r in train} & {r["text"] for r in held}
    assert not {row_key(r) for r in train} & {row_key(r) for r in held}
    assert {r["id"] for r in held} == {
        f"{i}-{k}" for i, idx in HELDOUT.items() for k in idx
    }
    for r in train + held:
        assert set(r) == {"id", "text", "record", "tags"}
        assert len(r["tags"]) == len(r["text"].split())


def test_the_task_object_serves_the_same_rows_without_a_warning(monkeypatch, sample):
    import warnings

    task, t = load(monkeypatch, sample)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # Task warns on a shared row
        assert task.rows("heldout") == t.rows("heldout")
        assert task.rows("train") == t.rows("train")
    assert task.name == "snips-slots-sample"  # never mistaken for the pinned data
    assert task.metric is t.exact and task.reward is t.reward
    assert task.schema_for(task.rows("heldout")[0]) == t.SCHEMA
    assert task.max_tokens == 200 and task.model == "Qwen/Qwen2.5-0.5B-Instruct"


def test_the_heldout_order_is_a_content_hash_not_the_file_order(t, tmp_path):
    held = t.rows("heldout")
    keys = [
        hashlib.sha256(f"{r['text']}\t{r['id']}".encode()).hexdigest() for r in held
    ]
    assert keys == sorted(keys)
    assert [r["id"] for r in held] != sorted(r["id"] for r in held)
    # the positions' order in heldout.json does not matter
    files = {i: (tmp_path / "sample" / f"train_{i}_full.json").read_bytes() for i in t.INTENTS}  # fmt: skip
    flipped = {i: list(reversed(v)) for i, v in HELDOUT.items()}
    assert t.build(files, flipped) == t.build(files, HELDOUT)


def test_bad_heldout_positions_are_refused(t, tmp_path):
    files = {i: (tmp_path / "sample" / f"train_{i}_full.json").read_bytes() for i in t.INTENTS}  # fmt: skip
    for bad in ([0, 0], [4], [-1]):
        with pytest.raises(ValueError, match="held-out positions"):
            t.build(files, {**HELDOUT, "PlayMusic": bad})


def test_the_pins_describe_the_standard_split():
    """The module's constants, without loading any data."""
    task = load_task(TASK)
    t = sys.modules[task.metric.__module__]
    idx = t.heldout_index()
    assert set(idx) == set(t.INTENTS) == set(t.SLOTS) and len(t.INTENTS) == 7
    assert sum(len(v) for v in idx.values()) == 700 == t.COUNTS["heldout"]
    assert all(len(set(v)) == len(v) and v == sorted(v) for v in idx.values())
    assert len(t.SLOT_NAMES) == 39 and sum(len(v) for v in t.SLOTS.values()) == 53
    assert len(t.SOURCE_COMMIT) == 40 and t.SOURCE_COMMIT in t.SOURCE_URL.format(
        commit=t.SOURCE_COMMIT, intent="RateBook"
    )
    for digest in [*t.SOURCE_SHA256.values(), *t.ROWS_SHA256.values()]:
        assert len(digest) == 64 and set(digest) <= set("0123456789abcdef")


def test_the_committed_dataset_check_is_of_these_pins():
    """results/extract_bench_dataset.json (bench/snips_dataset_check.py) was
    written from the pinned source: it must name this file's pins."""
    task = load_task(TASK)
    t = sys.modules[task.metric.__module__]
    rec = json.loads((ROOT / "results" / "extract_bench_dataset.json").read_text())
    assert rec["source"]["commit"] == t.SOURCE_COMMIT
    assert rec["source"]["sha256"] == t.SOURCE_SHA256
    assert rec["rows"] == t.COUNTS and rec["rows_sha256"] == t.ROWS_SHA256
    assert rec["rows"]["heldout"] == rec["standard"]["test"] == 700
    assert rec["rows"]["train"] == (
        rec["standard"]["train"] - rec["train_rows_dropped_for_heldout_text"]
    )
    assert rec["slot_names"] == len(t.SLOT_NAMES)
    assert rec["references_valid_and_scoring_one"] == rec["source_rows"]
    assert rec["tokens"]["reference_max"] < t.MAX_TOKENS == rec["tokens"]["max_tokens"]
    # and this file's prompt: its token counts are of the committed text
    assert rec["prompt_sha256"] == hashlib.sha256(t.SYSTEM.encode()).hexdigest()
    assert rec["prompt_chars"] == len(t.SYSTEM)
    assert rec["prompt_examples"] == len(t.EXAMPLES) == 1


def cpu_look():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "snips_cpu_look", ROOT / "bench" / "snips_cpu_look.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_committed_cpu_look_is_of_this_prompt_and_of_training_rows():
    """results/extract_bench_cpu_look.json (bench/snips_cpu_look.py) is an
    unscored local look. It must be of the committed prompt, on training
    rows, and its drafts must be of the same rows."""
    look = cpu_look()
    rec = json.loads((ROOT / "results" / "extract_bench_cpu_look.json").read_text())
    assert rec["scored"] is False
    mine = rec["prompt"]
    assert mine["prompt_sha256"] == look.committed_prompt_sha()
    assert mine["split"] == "train" and mine["n"] == 48
    for r in [mine, *rec["draft_prompts"]]:
        assert r["split"] == "train" and r["task"] == "snips-slots"
        assert (r["n"], r["rows_sha256"]) == (mine["n"], mine["rows_sha256"])
        for arm in ("base", "base+constrained"):
            assert 0 <= r[arm]["solved"] <= r["n"]
            # the verdict counts exact records
            assert r[arm]["exact_record"] == r[arm]["solved"] / r["n"]
    assert all(
        r["prompt_sha256"] != mine["prompt_sha256"] for r in rec["draft_prompts"]
    )
    assert rec["check"]["verdict"] in ("GO", "TOO HARD", "TOO EASY")
    assert rec["check"]["group"] == 8 and 0 <= rec["check"]["pass@8"] <= 1


def test_the_cpu_look_names_the_committed_prompt_by_its_hash():
    look = cpu_look()
    a = {"prompt_sha256": "a" * 64, "n": 4, "rows_sha256": "r"}
    b = {"prompt_sha256": "b" * 64, "n": 4, "rows_sha256": "r"}
    check = {"verdict": "GO", "pass@8": 0.5, "sample": {"prompt": "x"}}
    res = look.finish([a, b], "b" * 64, check)
    assert res["scored"] is False
    assert res["prompt"] is b and res["draft_prompts"] == [a]
    # the check's sample (a prompt and a completion) is not kept
    assert res["check"] == {"verdict": "GO", "pass@8": 0.5}
    assert "check" not in look.finish([a], "a" * 64, None)
    with pytest.raises(SystemExit, match="0 records"):
        look.finish([a], "b" * 64, None)
    with pytest.raises(SystemExit, match="2 records"):
        look.finish([a, dict(a)], "a" * 64, None)
    with pytest.raises(SystemExit, match="same rows"):
        look.finish([a, dict(b, rows_sha256="other")], "a" * 64, None)
    with pytest.raises(SystemExit, match="same rows"):
        look.finish([a, dict(b, n=5)], "a" * 64, None)


def test_the_cpu_looks_rows_are_a_fixed_subset_by_hash():
    look = cpu_look()

    class Item:
        def __init__(self, key):
            self.key = key

    items = [Item(f"k{i}") for i in range(40)]
    got = [i.key for i in look.subset(items, 8)]
    assert got == [i.key for i in look.subset(items[::-1], 8)] and len(got) == 8
    assert got != [i.key for i in items[:8]]
    assert got == sorted(got, key=lambda k: hashlib.sha256(k.encode()).hexdigest())
    assert set(got) < {i.key for i in look.subset(items, 9)}
    assert look.summary([True, False], [1.0, 0.5], dict.fromkeys(look.KEPT, 0.5)) == {
        "solved": 1,
        "reward_mean": 0.75,
        **dict.fromkeys(look.KEPT, 0.5),
    }


def pinned(t, monkeypatch, tmp_path, sample):
    """The pinned loader, pointed at the sample: the cache holds the sample
    files, and the pins are the sample's."""
    monkeypatch.delenv("RLSMITH_SNIPS_SAMPLE", raising=False)
    monkeypatch.setenv("RLSMITH_BENCH_DATA", str(tmp_path / "cache"))
    files = {i: (sample / f"train_{i}_full.json").read_bytes() for i in t.INTENTS}
    for i, data in files.items():
        t.cache_dir().mkdir(parents=True, exist_ok=True)
        (t.cache_dir() / f"train_{i}_full.json").write_bytes(data)
    sha = {i: hashlib.sha256(d).hexdigest() for i, d in files.items()}
    monkeypatch.setattr(t, "SOURCE_SHA256", sha)
    monkeypatch.setattr(
        t, "HELDOUT_INDEX", {i: " ".join(map(str, v)) for i, v in HELDOUT.items()}
    )
    splits = t.build(files, HELDOUT)
    monkeypatch.setattr(t, "COUNTS", {k: len(v) for k, v in splits.items()})
    monkeypatch.setattr(
        t, "ROWS_SHA256", {k: t.rows_digest(v) for k, v in splits.items()}
    )
    return files, splits


def test_the_pinned_loader_checks_every_file_count_and_digest(
    t, monkeypatch, tmp_path, sample
):
    files, splits = pinned(t, monkeypatch, tmp_path, sample)

    def no_network(*a, **k):
        raise AssertionError("the cache holds every file: nothing to fetch")

    monkeypatch.setattr(t.urllib.request, "urlopen", no_network)
    assert t.load_splits() == splits

    # a file whose bytes differ from its pin is refused
    path = t.cache_dir() / "train_GetWeather_full.json"
    path.write_bytes(files["GetWeather"] + b"\n")
    with pytest.raises(ValueError, match="train_GetWeather_full.json: sha256"):
        t.load_splits()
    path.write_bytes(files["GetWeather"])

    # a count or a row that differs from its pin is refused, per split
    for split in ("train", "heldout"):
        monkeypatch.setattr(t, "COUNTS", {**t.COUNTS, split: t.COUNTS[split] + 1})
        with pytest.raises(ValueError, match=f"{split}: .* rows, pinned"):
            t.load_splits()
        monkeypatch.setattr(t, "COUNTS", {k: len(v) for k, v in splits.items()})
        good = dict(t.ROWS_SHA256)
        monkeypatch.setattr(t, "ROWS_SHA256", {**good, split: "0" * 64})
        with pytest.raises(ValueError, match=f"{split}: rows sha256"):
            t.load_splits()
        monkeypatch.setattr(t, "ROWS_SHA256", good)
    assert t.load_splits() == splits


def test_a_missing_file_is_fetched_once_from_the_pinned_commit_and_checked(
    t, monkeypatch, tmp_path, sample
):
    files, splits = pinned(t, monkeypatch, tmp_path, sample)
    (t.cache_dir() / "train_RateBook_full.json").unlink()
    asked = []

    def fake(url, timeout):
        asked.append(url)
        return io.BytesIO(files["RateBook"])

    monkeypatch.setattr(t.urllib.request, "urlopen", fake)
    assert t.load_splits() == splits and t.load_splits() == splits
    assert asked == [
        "https://raw.githubusercontent.com/sonos/nlu-benchmark/"
        "b86ac7f1577868c42158d0dec77db50956046696/2017-06-custom-intent-engines/"
        "RateBook/train_RateBook_full.json"
    ]
    assert (t.cache_dir() / "train_RateBook_full.json").read_bytes() == files[
        "RateBook"
    ]

    # fetched bytes that miss the pin are refused and never cached
    (t.cache_dir() / "train_RateBook_full.json").unlink()
    monkeypatch.setattr(t.urllib.request, "urlopen", lambda u, timeout: io.BytesIO(b"{}"))  # fmt: skip
    with pytest.raises(ValueError, match="sha256"):
        t.load_splits()
    assert not (t.cache_dir() / "train_RateBook_full.json").exists()


def test_the_rows_digest_sees_a_changed_row_and_a_changed_order(t):
    held = t.rows("heldout")
    d = t.rows_digest(held)
    assert d == t.rows_digest(json.loads(json.dumps(held)))
    assert d != t.rows_digest(list(reversed(held)))
    changed = json.loads(json.dumps(held))
    changed[0]["tags"][0] = "B-artist"
    assert d != t.rows_digest(changed)


# --- the prompt and the schema -------------------------------------------------


def test_the_prompt_states_the_format_every_intent_and_every_slot(t, row):
    system, user = t.prompt(row)
    assert system["role"] == "system" and user == {
        "role": "user",
        "content": "rate this novel 4 stars",
    }
    text = system["content"]
    assert '{"intent": "<intent>", "slots": [{"slot": "<slot>", "value": "<words>"}' in text  # fmt: skip
    for intent, slots in t.SLOTS.items():
        line = next(ln for ln in text.splitlines() if ln.startswith(f"{intent}: "))
        for s in slots:
            assert f"{s} (" in line, (intent, s)
    for rule in ("no code fences", "in the order", "lower case", "at least one slot"):
        assert rule in text
    assert text == t.SYSTEM and "\nExample request: " in text
    # the reference never appears in its own prompt
    assert json.dumps(row["record"]) not in text + user["content"]


def test_the_prompt_has_one_valid_worked_example(t):
    # one example: the seven-example draft was TOO HARD for rlsmith check
    # (docs/extract_bench_choice.md, the 2026-12-31 rule change)
    assert len(t.EXAMPLES) == 1 and t.SYSTEM.count("Example request: ") == 1
    rows = {r["text"] for r in t.rows("train") + t.rows("heldout")}
    for text, intent, pairs in t.EXAMPLES:
        record = {
            "intent": intent,
            "slots": [{"slot": s, "value": v} for s, v in pairs],
        }
        assert (text, record) == (t.EXAMPLE_TEXT, t.EXAMPLE_RECORD)
        ex = {"id": "example", "text": text, "record": record, "tags": []}
        out = json.dumps(record)
        assert f"Example request: {text}\nExample reply: {out}" in t.SYSTEM
        jsonschema.validate(record, t.SCHEMA)
        assert t.exact(out, ex) == 1.0 and t.reward(out, ex) == 1.0
        # it follows the rules it illustrates: the words are the request's,
        # in order, and the slots are the intent's
        spans, unplaced = t.project(text.split(), list(pairs))
        assert unplaced == 0
        assert [a for _, a, _ in spans] == sorted(a for _, a, _ in spans)
        assert {s for s, _ in pairs} <= set(t.SLOTS[intent])
        assert text == text.lower() and not t._DROP.search(text)
        # hand-written: not one of the sample's utterances either
        assert text not in rows


def test_the_schema_is_inside_the_constrained_decoders_subset(t):
    from rlsmith._vendor.nanoserve.server.constrained import JsonAutomaton

    auto = JsonAutomaton(t.SCHEMA)  # raises SchemaError outside the subset
    blob = json.dumps(t.SCHEMA)
    assert "anyOf" not in blob and "oneOf" not in blob
    assert not any(isinstance(v, list) for v in _types(t.SCHEMA))
    for r in t.rows("train") + t.rows("heldout"):
        jsonschema.validate(r["record"], t.SCHEMA)
        out = json.dumps(r["record"], ensure_ascii=False)
        # the decoder's canonical spacing is json.dumps' default
        assert auto.accepts(out), r["id"]
        assert not auto.accepts(out[:-1]) and not auto.accepts(out + "}")
    assert not auto.accepts(reply("RateBook"))  # at least one slot
    assert not auto.accepts(reply("Rate", ("object_select", "this")))
    assert not auto.accepts(reply("RateBook", ("book", "this")))
    assert auto.accepts(reply("RateBook", *[("city", "x")] * t.MAX_SLOTS))
    assert not auto.accepts(reply("RateBook", *[("city", "x")] * (t.MAX_SLOTS + 1)))


def _types(schema):
    if isinstance(schema, dict):
        if "type" in schema:
            yield schema["type"]
        for v in schema.values():
            yield from _types(v)
    elif isinstance(schema, list):
        for v in schema:
            yield from _types(v)


def test_every_reference_validates_and_scores_one(t):
    for r in t.rows("train") + t.rows("heldout"):
        out = json.dumps(r["record"], ensure_ascii=False)
        assert t.exact(out, r) == 1.0 and t.reward(out, r) == 1.0, r["id"]


# --- the reward and the verdict's metric ---------------------------------------


def test_a_correct_reply_scores_one(t, row):
    out = reply("RateBook", *GOLD)
    assert t.exact(out, row) == 1.0 and t.reward(out, row) == 1.0
    # surrounding whitespace, and whitespace inside a value, are not errors
    assert t.exact(f"\n  {out}\n", row) == 1.0
    spaced = reply("RateBook", ("object_select", " this "), *GOLD[1:])
    assert t.exact(spaced, row) == 1.0 and t.reward(spaced, row) == 1.0
    # nor is the key order inside an object
    swapped = out.replace('"slot": "rating_unit", "value": "stars"', '"value": "stars", "slot": "rating_unit"')  # fmt: skip
    assert swapped != out and t.exact(swapped, row) == 1.0


def test_partially_correct_replies_get_partial_reward_and_no_metric(t, row):
    r = {}
    r["exact"] = t.reward(reply("RateBook", *GOLD), row)
    r["wrong intent"] = t.reward(reply("PlayMusic", *GOLD), row)
    r["one missing"] = t.reward(reply("RateBook", *GOLD[:3]), row)
    r["one wrong value"] = t.reward(reply("RateBook", *GOLD[:3], ("rating_unit", "points")), row)  # fmt: skip
    r["one extra"] = t.reward(reply("RateBook", *GOLD, ("best_rating", "6")), row)
    r["half"] = t.reward(reply("RateBook", *GOLD[:2]), row)
    r["none right"] = t.reward(reply("RateBook", ("object_name", "novel")), row)
    r["nothing right"] = t.reward(reply("PlayMusic", ("artist", "novel")), row)
    # hand-computed: 0.1 valid + 0.9 * (0.2 intent + 0.8 * ordered F1)
    assert r["exact"] == 1.0
    assert r["wrong intent"] == pytest.approx(0.1 + 0.9 * 0.8)
    assert r["one missing"] == pytest.approx(0.1 + 0.9 * (0.2 + 0.8 * (6 / 7)))
    assert r["one wrong value"] == pytest.approx(0.1 + 0.9 * (0.2 + 0.8 * 0.75))
    assert r["one extra"] == pytest.approx(0.1 + 0.9 * (0.2 + 0.8 * (8 / 9)))
    assert r["half"] == pytest.approx(0.1 + 0.9 * (0.2 + 0.8 * (2 / 3)))
    assert r["none right"] == pytest.approx(0.1 + 0.9 * 0.2)
    assert r["nothing right"] == pytest.approx(0.1)
    assert (
        r["exact"]
        > r["one extra"]
        > r["one missing"]
        > r["one wrong value"]
        > r["half"]
        > r["none right"]
        > r["nothing right"]
    )
    for name, out in (
        ("wrong intent", reply("PlayMusic", *GOLD)),
        ("one missing", reply("RateBook", *GOLD[:3])),
        ("one extra", reply("RateBook", *GOLD, ("best_rating", "6"))),
        ("case", reply("RateBook", ("object_select", "This"), *GOLD[1:])),
        (
            "a value's words reordered",
            reply("RateBook", *GOLD[:3], ("rating_unit", "s tars")),
        ),  # fmt: skip
    ):
        assert t.exact(out, row) == 0.0, name
        assert 0.0 < t.reward(out, row) < 1.0, name


def test_the_slot_order_is_part_of_the_record(t, row):
    out = reply("RateBook", GOLD[1], GOLD[0], *GOLD[2:])
    assert t.exact(out, row) == 0.0
    # three of the four pairs still agree in order
    assert t.reward(out, row) == pytest.approx(0.1 + 0.9 * (0.2 + 0.8 * 0.75))
    assert t.ordered_f1(list(reversed(GOLD)), list(GOLD)) == pytest.approx(0.25)
    assert t.ordered_f1(list(GOLD), list(GOLD)) == 1.0
    assert t.ordered_f1([], list(GOLD)) == 0.0 == t.ordered_f1([("a", "b")], list(GOLD))
    # malformed entries count against precision
    assert t.ordered_f1(list(GOLD), list(GOLD), extra=4) == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    "wrap",
    [
        "```json\n{}\n```",
        "```\n{}\n```",
        "Here is the JSON:\n{}",
        "{}\nLet me know if you need anything else.",
        "{} {}",
        "Sure! {}",
    ],
)
def test_a_fenced_or_prose_wrapped_reply_scores_zero(t, row, wrap):
    out = wrap.replace("{}", reply("RateBook", *GOLD))
    assert t.exact(out, row) == 0.0 and t.reward(out, row) == 0.0
    assert t.parse(out) is t._NO_JSON
    # the lenient parser, which only standard_metrics may ask for, finds it
    assert t.parse(out, strict=False) == json.loads(reply("RateBook", *GOLD))


@pytest.mark.parametrize(
    "out",
    [
        "",
        "   ",
        "0",
        "null",
        '{"intent": "RateBook", "slots": [{"slot": "object_select", "value": "this"}',
        "{'intent': 'RateBook', 'slots': []}",
        '{"intent": "RateBook", "slots": [{"slot": "rating_value", "value": NaN}]}',
        "rate this novel 4 stars",
        "\\boxed{0}",
    ],
)
def test_a_malformed_reply_scores_zero(t, row, out):
    assert t.exact(out, row) == 0.0
    # "0" and "null" are JSON, but hold no intent, no slots and no schema
    assert t.reward(out, row) == 0.0


def test_json_outside_the_schema_never_counts_as_exact(t, row):
    gold = json.loads(reply("RateBook", *GOLD))
    cases = {
        "an extra key": {**gold, "confidence": 1},
        "an extra key in a slot": {
            **gold,
            "slots": [{**s, "start": 0} for s in gold["slots"]],
        },
        "slots as an object": {**gold, "slots": {s: v for s, v in GOLD}},
        "a list of pairs": {**gold, "slots": [list(p) for p in GOLD]},
        "a number for a value": {
            **gold,
            "slots": [
                *gold["slots"][:2],
                {"slot": "rating_value", "value": 4},
                gold["slots"][3],
            ],  # fmt: skip
        },
        "no intent": {"slots": gold["slots"]},
        "a top-level list": gold["slots"],
    }
    for name, obj in cases.items():
        out = json.dumps(obj)
        assert t.exact(out, row) == 0.0, name
        assert t.reward(out, row) <= 0.9 + 1e-9, name
    # hand-computed: no validity credit, the intent, and the pairs it still has
    assert t.reward(json.dumps(cases["an extra key"]), row) == pytest.approx(0.9)
    assert t.reward(json.dumps(cases["a number for a value"]), row) == pytest.approx(
        0.9 * (0.2 + 0.8 * 0.75)
    )
    assert t.reward(json.dumps(cases["no intent"]), row) == pytest.approx(0.9 * 0.8)
    assert t.reward(json.dumps(cases["slots as an object"]), row) == pytest.approx(0.18)
    assert t.reward(json.dumps(cases["a top-level list"]), row) == 0.0
    # a slot name the schema doesn't have, and an empty slot list
    assert t.exact(reply("RateBook", *GOLD[:3], ("unit", "stars")), row) == 0.0
    assert t.reward(reply("RateBook"), row) == pytest.approx(0.18)
    assert t.reward("{}", row) == 0.0


def test_no_constant_reply_earns_much_on_any_row(t):
    """What `rlsmith check` probes: a reply that ignores the request."""
    rows = t.rows("train") + t.rows("heldout")
    for probe in ("", "0", "{}", "null", "\\boxed{0}", reply("RateBook", *GOLD)):
        scores = [t.reward(probe, r) for r in rows]
        assert sum(scores) / len(scores) < 0.2, probe
    for r in rows:  # echoing the request is no JSON
        assert t.reward(r["text"], r) == 0.0


# --- the published metrics -----------------------------------------------------


def test_chunks_are_counted_as_conlleval_counts_them(t):
    c = t.chunks
    assert c([]) == set() == c(["O", "O"])
    assert c(["B-a", "I-a", "O", "B-b"]) == {("a", 0, 2), ("b", 3, 4)}
    # B- always starts a chunk, also right after one of the same slot
    assert c(["B-a", "B-a", "I-a"]) == {("a", 0, 1), ("a", 1, 3)}
    # I- continues only its own slot; otherwise it starts a chunk
    assert c(["I-a", "I-a", "O"]) == {("a", 0, 2)}
    assert c(["B-a", "I-b", "I-b"]) == {("a", 0, 1), ("b", 1, 3)}
    assert c(["O", "I-a"]) == {("a", 1, 2)}
    # a slot name may hold a hyphen or an underscore
    assert c(["B-x-y", "I-x-y", "I-x"]) == {("x-y", 0, 2), ("x", 2, 3)}
    assert c(["B-party_size_number"]) == {("party_size_number", 0, 1)}


def test_values_are_placed_back_on_the_words(t):
    w = "add new tune to the new deep focus list".split()
    # in order: each value on its first free occurrence after the last one
    assert t.project(
        w, [("playlist", "new"), ("music_item", "tune"), ("playlist", "deep focus")]
    ) == (  # fmt: skip
        [("playlist", 1, 2), ("music_item", 2, 3), ("playlist", 6, 8)],
        0,
    )
    # a repeated value takes the next occurrence, then runs out
    assert t.project(w, [("a", "new"), ("b", "new"), ("c", "new")]) == (
        [("a", 1, 2), ("b", 5, 6)],
        1,
    )
    # out of order: found before the cursor
    assert t.project(w, [("a", "deep focus"), ("b", "tune")]) == (
        [("a", 6, 8), ("b", 2, 3)],
        0,
    )
    # after the cursor first, even when an earlier occurrence is free
    assert t.project(w, [("a", "tune"), ("b", "new")]) == (
        [("a", 2, 3), ("b", 5, 6)],
        0,
    )
    # not a run of the words, a partial word, an empty value, an overlap
    assert t.project(w, [("a", "focus deep"), ("b", "ne"), ("c", ""), ("d", "  ")]) == ([], 4)  # fmt: skip
    assert t.project(w, [("a", "new deep"), ("b", "deep focus")]) == ([("a", 5, 7)], 1)
    assert t.project([], [("a", "x")]) == ([], 1)
    assert t.tags_of(4, [("a", 1, 3)]) == ["O", "B-a", "I-a", "O"]
    assert t.tags_of(3, [("a", 0, 1), ("a", 1, 3)]) == ["B-a", "B-a", "I-a"]


def test_every_reference_projects_back_to_its_own_tags(t):
    for r in t.rows("train") + t.rows("heldout"):
        pairs = [(s["slot"], s["value"]) for s in r["record"]["slots"]]
        spans, unplaced = t.project(r["text"].split(), pairs)
        assert unplaced == 0 and t.tags_of(len(r["tags"]), spans) == r["tags"], r["id"]
        assert set(spans) == t.chunks(r["tags"])


def three_rows(t):
    by = {r["id"]: r for r in t.rows("train") + t.rows("heldout")}
    # rate this novel 4 stars | add new tune to the deep focus list |
    # play the newest album by otis clay
    return [by["RateBook-3"], by["AddToPlaylist-3"], by["PlayMusic-1"]]


def test_the_published_metrics_against_hand_computed_cases(t):
    rows = three_rows(t)
    assert [len(t.chunks(r["tags"])) for r in rows] == [4, 3, 3]
    outs = [
        # 4 reference chunks: 2 right; "4 stars" as one value matches neither
        # of the two chunks it covers
        reply("RateBook", GOLD[0], GOLD[1], ("rating_value", "4 stars")),
        # 3 reference chunks: 2 right, 1 right words under the wrong slot,
        # and one value that is not in the request; the intent is wrong
        reply(
            "PlayMusic",
            ("playlist", "new"),
            ("track", "tune"),
            ("playlist", "deep focus"),
            ("artist", "moby"),
        ),
        # 3 reference chunks, all right, in another order: the frame is
        # right, the record is not
        reply(
            "PlayMusic",
            ("artist", "otis clay"),
            ("sort", "newest"),
            ("music_item", "album"),
        ),
    ]
    m = t.standard_metrics(outs, rows)
    assert m["chunks"] == {"right": 2 + 2 + 3, "predicted": 3 + 4 + 3, "reference": 10}
    assert m["slot_precision"] == pytest.approx(7 / 10)
    assert m["slot_recall"] == pytest.approx(7 / 10)
    assert m["slot_f1"] == pytest.approx(0.7)
    assert m["intent_accuracy"] == pytest.approx(2 / 3)
    assert m["frame_accuracy"] == pytest.approx(1 / 3)
    assert m["exact_record"] == 0.0 and m["n"] == 3
    # precision and recall differ when the counts do
    m = t.standard_metrics([outs[0], reply("AddToPlaylist", ("playlist", "new")), outs[2]], rows)  # fmt: skip
    assert m["chunks"] == {"right": 6, "predicted": 7, "reference": 10}
    assert m["slot_precision"] == pytest.approx(6 / 7)
    assert m["slot_recall"] == pytest.approx(0.6)
    assert m["slot_f1"] == pytest.approx(2 * (6 / 7) * 0.6 / (6 / 7 + 0.6))


def test_the_references_score_one_on_every_published_metric(t):
    rows = t.rows("heldout") + t.rows("train")
    m = t.standard_metrics([json.dumps(r["record"]) for r in rows], rows)
    for k in ("intent_accuracy", "slot_f1", "frame_accuracy", "exact_record"):
        assert m[k] == 1.0, k
    assert m["chunks"]["right"] == m["chunks"]["predicted"] == m["chunks"]["reference"]
    assert m["chunks"]["reference"] == sum(len(r["record"]["slots"]) for r in rows)


def test_a_reply_that_is_not_json_predicts_nothing(t):
    rows = three_rows(t)
    gold = [json.dumps(r["record"]) for r in rows]
    fenced = [f"```json\n{g}\n```" for g in gold]
    m = t.standard_metrics(fenced, rows)
    assert m["chunks"] == {"right": 0, "predicted": 0, "reference": 10}
    assert m["slot_f1"] == 0.0 == m["frame_accuracy"] == m["intent_accuracy"]
    assert m["slot_precision"] == 0.0 == m["slot_recall"]
    # asked to be lenient, it reads the object inside; the record stays strict
    m = t.standard_metrics(fenced, rows, strict=False)
    assert m["slot_f1"] == 1.0 == m["frame_accuracy"] and m["exact_record"] == 0.0
    # one of three right
    m = t.standard_metrics([gold[0], "", "null"], rows)
    assert m["chunks"] == {"right": 4, "predicted": 4, "reference": 10}
    assert m["frame_accuracy"] == pytest.approx(1 / 3) == m["exact_record"]
    assert m["slot_f1"] == pytest.approx(2 * 1.0 * 0.4 / 1.4)
    with pytest.raises(ValueError, match="one completion per row"):
        t.standard_metrics(gold[:2], rows)
    assert t.standard_metrics([], [])["slot_f1"] == 0.0


def test_a_frame_needs_every_reference_chunk(t):
    (row,) = three_rows(t)[:1]
    # right intent, every value placed and right, but one chunk short: the
    # slots are not the frame, so neither the frame nor the record counts
    m = t.standard_metrics([reply("RateBook", *GOLD[:3])], [row])
    assert m["intent_accuracy"] == 1.0
    assert m["chunks"] == {"right": 3, "predicted": 3, "reference": 4}
    assert m["frame_accuracy"] == 0.0 == m["exact_record"]
    # all four: both count
    m = t.standard_metrics([reply("RateBook", *GOLD)], [row])
    assert m["frame_accuracy"] == 1.0 == m["exact_record"]


def test_what_cannot_be_placed_is_a_wrong_prediction(t):
    (row,) = three_rows(t)[:1]
    gold = json.loads(reply("RateBook", *GOLD))
    # a malformed slot entry, and a value that is not in the request
    obj = {**gold, "slots": [*gold["slots"], ["rating_unit", "stars"], {"slot": "x"}]}
    m = t.standard_metrics([json.dumps(obj)], [row])
    assert m["chunks"] == {"right": 4, "predicted": 6, "reference": 4}
    assert m["frame_accuracy"] == 0.0 and m["intent_accuracy"] == 1.0
    m = t.standard_metrics([reply("RateBook", *GOLD, ("object_name", "dune"))], [row])
    assert m["chunks"] == {"right": 4, "predicted": 5, "reference": 4}
    assert m["frame_accuracy"] == 0.0
    # schema validity is not asked of a tagger: an unknown slot name is
    # just a wrong chunk, and an extra key costs nothing here
    m = t.standard_metrics([json.dumps({**gold, "note": 1})], [row])
    assert m["frame_accuracy"] == 1.0 and m["exact_record"] == 0.0
    m = t.standard_metrics([reply("RateBook", *GOLD[:3], ("unit", "stars"))], [row])
    assert m["chunks"] == {"right": 3, "predicted": 4, "reference": 4}
    # the right slots with the wrong intent: slot F1 1, frame 0
    m = t.standard_metrics([reply("PlayMusic", *GOLD)], [row])
    assert m["slot_f1"] == 1.0 and m["frame_accuracy"] == 0.0 == m["intent_accuracy"]


# --- end to end, on the CPU's tiny model --------------------------------------


def test_check_train_eval_and_the_metrics_command_accept_the_task_by_path(
    monkeypatch, sample, tmp_path, capsys
):
    task, t = load(monkeypatch, sample)
    run, out = tmp_path / "run", tmp_path / "check"
    common = ["--model", "tiny", "--prompts", "4", "--group", "4", "--devices", "cpu"]
    assert cli.main(["check", str(TASK), *common, "--out", str(out)]) == 0
    chk = json.loads((out / "check.json").read_text())
    assert chk["verdict"] and max(chk["probes"].values()) < 0.5
    assert (
        cli.main(
            ["train", str(TASK), *common, "--steps", "2", "--eval-limit", "6"]
            + ["--out", str(run)]
        )
        == 0
    )
    cfg = json.loads((run / "config.json").read_text())
    assert cfg["task"] == "snips-slots-sample"
    assert cfg["heldout_items"] == 6 and cfg["train_items"] == 19
    evals = [json.loads(x) for x in (run / "evals.jsonl").read_text().splitlines()]
    assert [e["name"] for e in evals] == [
        "base",
        "base+constrained",
        "tuned",
        "tuned+constrained",
    ]
    held = t.rows("heldout")[:6]
    assert evals[0]["keys"] == [row_key(r) for r in held]
    summary = json.loads((run / "summary.json").read_text())
    assert summary["n"] == 6 and summary["constrained_error"] is None
    # under the schema even a random model's output is valid, so it earns
    # the validity credit; unconstrained, the tiny model writes no JSON
    for e in evals:
        if e["name"].endswith("+constrained"):
            assert min(e["reward"]) >= 0.1
            for c in e["completions"]:
                if c:
                    jsonschema.validate(json.loads(c), t.SCHEMA)
        else:
            assert max(e["reward"]) == 0.0
    capsys.readouterr()
    assert cli.main(["eval", str(run), "--constrained", "--strict", "--devices", "cpu"]) == 0  # fmt: skip
    assert "matches the training run's evaluation, item by item" in capsys.readouterr().out  # fmt: skip

    # the published metrics, from the run's own copy of the task file
    assert (run / "task.py").read_text() == TASK.read_text()
    assert t.main(["metrics", str(run), "--devices", "cpu"]) == 0
    printed = capsys.readouterr().out
    res = json.loads((run / "standard_metrics.json").read_text())
    assert res["matches_run"] is True and res["run_task"] == "snips-slots-sample"
    assert list(res["rows"]) == [e["name"] for e in evals]
    for e in evals:
        r = res["rows"][e["name"]]
        assert r["n"] == 6 and r["matches_run"] and r["ids"] == [x["id"] for x in held]
        assert len(r["completions"]) == 6 and r["completions"][:6] == e["completions"][:6]  # fmt: skip
        assert r["exact_record"] == sum(e["solved"]) / 6
        assert r == {
            **t.standard_metrics(r["completions"], held),
            "matches_run": True,
            "ids": r["ids"],
            "completions": r["completions"],
        }
        assert f"{e['name']}: exact record" in printed
    assert "DIFFERS" not in printed

    # a run whose recorded results differ is reported, and the command fails
    lines = (run / "evals.jsonl").read_text().splitlines()
    first = json.loads(lines[0])
    first["solved"][0] = 1 - first["solved"][0]
    (run / "evals.jsonl").write_text("\n".join([json.dumps(first), *lines[1:]]) + "\n")
    assert t.main(["metrics", str(run), "--devices", "cpu", "--no-constrained", "--out", str(tmp_path / "m.json")]) == 1  # fmt: skip
    res = json.loads((tmp_path / "m.json").read_text())
    assert list(res["rows"]) == ["base", "tuned"]
    assert not res["rows"]["base"]["matches_run"] and res["rows"]["tuned"]["matches_run"]  # fmt: skip
    assert "base: " in capsys.readouterr().out


def test_the_run_cannot_be_rescored_on_other_data(monkeypatch, sample, tmp_path):
    """`rlsmith eval` and the metrics command refuse a run whose held-out
    items are not the task's: a sample run is never scored as the pinned
    data, or the other way round."""
    task, t = load(monkeypatch, sample)
    run = tmp_path / "run"
    args = ["--model", "tiny", "--prompts", "2", "--group", "2", "--devices", "cpu"]
    assert cli.main(["train", str(TASK), *args, "--steps", "1", "--out", str(run), "--no-constrained"]) == 0  # fmt: skip
    other = write_sample(
        tmp_path / "other", heldout={**HELDOUT, "PlayMusic": [0], "GetWeather": [1]}
    )
    task2, t2 = load(monkeypatch, other)
    with pytest.raises(ValueError, match="held-out items differ"):
        t2.rescore(run, "cpu", constrained=False)
    assert cli.main(["eval", str(run), "--devices", "cpu"]) == 1
