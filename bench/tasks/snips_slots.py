"""SNIPS intent and slot filling as an rlsmith benchmark task.

A public structured-extraction benchmark with published baselines, built to
answer "the only scored task is the project's own synthetic generator"
(docs/extract_bench_choice.md has the choice and the sources). It is a
benchmark task, not a bundled example: run it by path.

    rlsmith check bench/tasks/snips_slots.py
    rlsmith train bench/tasks/snips_slots.py --minutes 12 --eval-limit 300
    python bench/tasks/snips_slots.py metrics <run>   # slot F1, frame accuracy

**Data.** Snips' 2017 custom-intent-engines benchmark (Coucke et al., 2018,
arXiv:1805.10190), CC0 1.0, read from github.com/sonos/nlu-benchmark at a
pinned commit; each of the seven files is checked against a pinned sha256.

**Split.** The standard one of Goo et al. (2018), which every published
number on this benchmark uses: 13,084 training and 700 test utterances, all
drawn from the source's seven `train_<Intent>_full.json` files (their 700
development utterances are the source's `validate_*` files, unused here).
HELDOUT_INDEX names the 700 test utterances by their position in the source
files. The text is normalized as in the standard files: lower case, the
characters . ? ' , ! ; replaced by a space, split on whitespace. Rebuilt this
way, the utterances, tags and intents equal the standard files row for row
(checked once against them; the counts are in the doc).

- held-out: the 700 test utterances, ordered by a content hash, so "the
  first 300" is a fixed subset that no file order chose;
- train: the standard training utterances, less the 64 whose text is also a
  test utterance (the standard split has that overlap, and the published
  baselines trained with it): 13,020.

**Output.** One JSON object: the intent and the slots in the order their
words appear, `{"intent": "RateBook", "slots": [{"slot": "object_select",
"value": "this"}, ...]}`. A slot name can repeat (61 of the source's 14,484
utterances repeat one), which is why the slots are a list, not an object.

**Metric (the verdict).** Exact record, strict: the completion is one JSON
value and nothing else, it validates against SCHEMA, the intent is right and
the slot list equals the reference pair for pair, in order.

**The published metrics** (`standard_metrics`): intent accuracy, slot F1
(conlleval chunks, micro) and sentence-level semantic frame accuracy, from
the same completions. Each predicted value is placed back on the
utterance's words (`project`) and compared with the reference tags.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request
from pathlib import Path

import rlsmith as rs
from rlsmith.rewards.json import is_valid

NAME = "snips-slots"
SOURCE_COMMIT = "b86ac7f1577868c42158d0dec77db50956046696"
SOURCE_URL = (
    "https://raw.githubusercontent.com/sonos/nlu-benchmark/{commit}/"
    "2017-06-custom-intent-engines/{intent}/train_{intent}_full.json"
)
# sha256 of each train_<Intent>_full.json at SOURCE_COMMIT
SOURCE_SHA256 = {
    "AddToPlaylist": "fee1b4645352e70ed8a40f1f87c3b53fc3bf75f8ebc82252a22b82c107e75b01",
    "BookRestaurant": "7677e82cd6e9a8191f0a4502568c786278c984900b4796d3628e46f1abf73ef4",
    "GetWeather": "86f414b2ad8a993134d85d16e25e5d337beae47cef993c0af2a5f440405c60f6",
    "PlayMusic": "901ddbe9781d1fdb8196e789c543f80df3d29ca6e237da64947905adcc0312e4",
    "RateBook": "bb43e4b74134300d5766f6b420d0357a63402987a225f6dc92c806c9c040ce04",
    "SearchCreativeWork": "87b3432de48c71c205aa5238b41d9e3f2d70bdfcd0bea2427544fb9e4bd5e5bb",
    "SearchScreeningEvent": "5447e9440c02e2fb08c3ae16b9f58a4d1332b4bc77fd34691402b02aa4399765",
}
INTENTS = tuple(SOURCE_SHA256)

# Each intent's slots: (what goes in it, example values). Every example is a
# value the TRAINING split gives that slot (bench/snips_dataset_check.py
# asserts it); none was chosen by looking at the held-out split.
SLOTS = {
    "AddToPlaylist": {
        "music_item": (
            "the kind of item",
            ("song", "track", "tune", "album", "artist"),
        ),
        "artist": ("an artist's name", ()),
        "entity_name": ("the title of the song or album to add", ()),
        "playlist": ('the playlist\'s name, without the word "playlist"', ()),
        "playlist_owner": ("whose playlist", ("my", "letha s")),
    },
    "BookRestaurant": {
        "restaurant_type": (
            "",
            ("restaurant", "bar", "pub", "brasserie", "food truck"),
        ),
        "restaurant_name": ("the name of the place", ()),
        "party_size_number": ("how many people", ("4", "two")),
        "party_size_description": ("the people, in words", ("my mom and i",)),
        "city": ("a city", ()),
        "state": ("a state, also abbreviated", ("north dakota", "sd")),
        "country": ("a country", ()),
        "poi": ("a landmark or area", ("downtown", "my hostel")),
        "spatial_relation": (
            "",
            ("nearby", "close", "not far", "within walking distance"),
        ),
        "cuisine": ("", ("brazilian", "indonesian")),
        "served_dish": ("", ("pizza", "souvlaki")),
        "facility": ("", ("pool", "parking", "wifi", "smoking room")),
        "sort": ("", ("highly rated", "top-rated", "popular", "best")),
        "timeRange": (
            "a date or time",
            ("now", "next week", "in one minute", "midday"),
        ),
    },
    "GetWeather": {
        "city": ("a city", ()),
        "state": ("a state, also abbreviated", ("rhode island", "id")),
        "country": ("a country", ()),
        "geographic_poi": ("a park, reserve or landmark", ("ecola state park",)),
        "current_location": ("", ("here", "current location", "current spot")),
        "spatial_relation": ("", ("close", "nearby", "far", "within walking distance")),
        "condition_description": ("", ("rain", "cloudy", "blizzard", "windy")),
        "condition_temperature": ("", ("hot", "cold", "warmer", "chilly", "freezing")),
        "timeRange": ("a date or time", ("now", "today", "next week", "midnight")),
    },
    "PlayMusic": {
        "music_item": ("the kind of item", ("song", "album", "track", "soundtrack")),
        "artist": ("an artist's name", ()),
        "album": ("an album's title", ()),
        "track": ("a song's title", ()),
        "playlist": ("a playlist's name", ()),
        "genre": ("", ("opera", "techno", "slow rock")),
        "service": ("", ("spotify", "youtube", "google music", "itunes")),
        "sort": ("", ("top", "most popular", "newest", "last", "best")),
        "year": ("", ("1958", "twenties", "eighties")),
    },
    "RateBook": {
        "object_name": ("the title of the work", ()),
        "object_type": ("", ("book", "novel", "essay", "textbook", "album")),
        "object_part_of_series_type": ("", ("series", "saga", "chronicle")),
        "object_select": ("which one", ("this", "current", "next", "previous")),
        "rating_value": ("the rating given", ("4", "four", "zero")),
        "best_rating": ('the top of the scale, as in "out of 6"', ("6",)),
        "rating_unit": ("", ("stars", "points")),
    },
    "SearchCreativeWork": {
        "object_name": ("the title of the work", ()),
        "object_type": (
            "",
            ("tv show", "saga", "trailer", "picture", "game", "tv series"),
        ),
    },
    "SearchScreeningEvent": {
        "movie_name": ("a film's title", ()),
        "movie_type": ("", ("movies", "films", "animated movies")),
        "object_type": ("", ("movie schedule", "movie times", "schedule")),
        "object_location_type": ("", ("movie house", "cinema", "movie theatre")),
        "location_name": ("a cinema chain", ("amc theaters", "malco theatres")),
        "spatial_relation": (
            "",
            ("nearest", "closest", "in the neighborhood", "nearby"),
        ),
        "timeRange": ("a date or time", ("now", "sunset", "in one hour")),
    },
}
SLOT_NAMES = tuple(sorted({s for slots in SLOTS.values() for s in slots}))

# The standard test split (Goo et al., 2018): positions in each
# train_<Intent>_full.json at SOURCE_COMMIT. Rows that are equal after
# normalization are interchangeable; the lowest position was taken.
HELDOUT_INDEX = {
    "AddToPlaylist": (
        "31 34 64 70 81 92 108 133 153 168 183 193 196 200 237 243 256 264 270 287 "
        "289 305 316 333 361 366 367 395 411 418 440 450 457 463 471 498 504 510 "
        "516 523 536 557 558 566 574 646 675 690 691 693 731 734 744 748 767 769 "
        "805 829 836 837 852 860 928 932 972 990 1001 1004 1018 1034 1039 1045 1049 "
        "1059 1080 1085 1090 1108 1169 1178 1206 1210 1237 1248 1308 1310 1324 1335 "
        "1347 1364 1374 1386 1395 1399 1425 1436 1437 1464 1495 1502 1511 1513 1529 "
        "1542 1576 1577 1579 1658 1673 1702 1704 1742 1753 1811 1816 1823 1833 1837 "
        "1843 1853 1860 1861 1908 1935"
    ),
    "BookRestaurant": (
        "11 44 67 68 88 89 95 149 156 192 207 263 265 282 294 299 349 372 464 480 "
        "504 537 538 546 553 561 564 603 671 693 698 700 707 737 742 745 750 754 "
        "875 922 959 978 989 1004 1022 1025 1059 1069 1090 1094 1120 1121 1135 1160 "
        "1182 1250 1269 1279 1280 1302 1385 1392 1417 1418 1437 1439 1464 1494 1499 "
        "1572 1585 1605 1625 1650 1668 1670 1671 1673 1689 1720 1775 1786 1789 1839 "
        "1849 1869 1895 1904 1923 1934 1947 1968"
    ),
    "GetWeather": (
        "7 19 53 72 87 187 191 205 220 232 242 249 278 288 289 301 411 412 432 440 "
        "485 504 507 508 560 562 605 619 621 623 629 665 719 748 757 778 786 796 "
        "806 813 844 855 860 866 875 878 914 926 929 949 956 967 973 974 987 993 "
        "1024 1034 1074 1081 1091 1161 1204 1206 1207 1229 1238 1258 1271 1276 1281 "
        "1299 1315 1334 1371 1388 1422 1423 1446 1497 1533 1536 1541 1545 1558 1570 "
        "1571 1592 1664 1711 1721 1747 1792 1832 1857 1864 1902 1923 1937 1954 1968 "
        "1980 1981 1994"
    ),
    "PlayMusic": (
        "13 14 43 51 66 94 100 115 120 139 141 165 203 204 205 212 309 343 360 366 "
        "407 424 432 469 486 505 509 537 591 599 608 629 637 647 671 725 727 756 "
        "783 809 848 864 889 918 922 931 936 971 1001 1005 1089 1097 1123 1136 1141 "
        "1188 1202 1225 1256 1267 1276 1295 1307 1337 1368 1378 1416 1463 1468 1514 "
        "1537 1569 1585 1618 1663 1677 1691 1699 1710 1726 1740 1773 1833 1852 1890 "
        "1893"
    ),
    "RateBook": (
        "12 51 52 59 91 94 105 106 116 124 154 158 170 231 232 254 314 401 421 432 "
        "437 459 476 540 543 610 621 622 625 645 665 681 699 708 743 800 807 832 "
        "875 882 908 925 962 1049 1089 1095 1125 1142 1148 1175 1194 1195 1201 1209 "
        "1225 1289 1294 1329 1344 1375 1397 1507 1517 1531 1547 1568 1579 1602 1613 "
        "1631 1756 1758 1773 1803 1821 1844 1880 1885 1888 1940"
    ),
    "SearchCreativeWork": (
        "19 63 86 87 97 113 118 122 169 193 197 210 222 249 276 282 289 291 316 318 "
        "322 323 336 339 348 407 420 422 424 426 428 432 438 464 473 489 546 585 "
        "622 628 633 638 673 716 733 759 760 791 809 819 873 891 900 907 912 932 "
        "934 942 967 968 1034 1044 1111 1128 1139 1145 1155 1205 1266 1288 1297 "
        "1304 1318 1362 1409 1418 1446 1450 1473 1484 1485 1494 1550 1565 1580 1596 "
        "1617 1637 1653 1678 1681 1693 1705 1711 1721 1776 1797 1799 1800 1810 1818 "
        "1823 1872 1876 1936 1941 1949"
    ),
    "SearchScreeningEvent": (
        "2 25 29 49 88 96 107 112 114 132 144 152 164 168 173 188 217 221 222 226 "
        "265 273 308 321 325 348 362 411 453 468 469 481 497 498 557 583 600 605 "
        "607 675 677 678 689 702 749 750 761 773 774 810 813 828 839 885 903 906 "
        "927 942 943 982 1021 1033 1048 1102 1108 1116 1149 1154 1200 1203 1207 "
        "1211 1214 1218 1234 1236 1247 1255 1269 1278 1313 1335 1371 1386 1453 1464 "
        "1508 1571 1577 1591 1643 1644 1661 1693 1724 1727 1734 1760 1805 1817 1838 "
        "1846 1884 1903 1906 1913 1930"
    ),
}
COUNTS = {"train": 13020, "heldout": 700}
# sha256 of each split's rows as canonical JSON (`rows_digest`): a change to
# the normalization or the split shows here, not in a score
ROWS_SHA256 = {
    "train": "156cc99c51bdb804b0479e55d412ebce3c14dd512afd9165f47a1f903c2c04f5",
    "heldout": "aaf6a2c4edf6a967ae0941fd3a28b74566503da77f71f8581d897018be007a6c",
}

SAMPLE_ENV = "RLSMITH_SNIPS_SAMPLE"
CACHE_ENV = "RLSMITH_BENCH_DATA"
_DROP = re.compile(r"[.?',!;]")
MAX_TOKENS = 200
MAX_SLOTS = 12  # the most in one source utterance is 8
MAX_VALUE_CHARS = 200

SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"enum": list(INTENTS)},
        "slots": {
            "type": "array",
            "minItems": 1,
            "maxItems": MAX_SLOTS,
            "items": {
                "type": "object",
                "properties": {
                    "slot": {"enum": list(SLOT_NAMES)},
                    "value": {"type": "string", "maxLength": MAX_VALUE_CHARS},
                },
                "required": ["slot", "value"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["intent", "slots"],
    "additionalProperties": False,
}


# --- data ------------------------------------------------------------------


def sample_dir() -> Path | None:
    """A directory of files in the source's shape to read instead of the
    pinned source, for tests: the seven `train_<Intent>_full.json` and a
    `heldout.json` of positions per intent. Nothing is pinned in this mode,
    and the task's name says so."""
    d = os.environ.get(SAMPLE_ENV)
    return Path(d) if d else None


def cache_dir() -> Path:
    d = Path(os.environ.get(CACHE_ENV, Path.home() / ".cache" / "rlsmith-bench"))
    return d / "snips" / SOURCE_COMMIT[:12]


def _checked(data: bytes, want: str, what: str) -> bytes:
    got = hashlib.sha256(data).hexdigest()
    if got != want:
        raise ValueError(f"{what}: sha256 {got}, pinned {want}")
    return data


def source(intent: str) -> bytes:
    """The intent's source file at the pinned commit: downloaded once into
    the cache, and checked against its pinned sha256 on every read."""
    name = f"train_{intent}_full.json"
    path = cache_dir() / name
    if not path.exists():
        url = SOURCE_URL.format(commit=SOURCE_COMMIT, intent=intent)
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
        _checked(data, SOURCE_SHA256[intent], name)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    return _checked(path.read_bytes(), SOURCE_SHA256[intent], name)


def utterance(chunks: list[dict]) -> tuple[list[str], list[str], list[dict]]:
    """A source utterance (text chunks, some with an `entity`) as the
    standard files have it: words, IOB2 tags, and the slots in order."""
    words: list[str] = []
    tags: list[str] = []
    slots: list[dict] = []
    for c in chunks:
        ws = _DROP.sub(" ", c["text"].lower()).split()
        ent = c.get("entity")
        if ent and ws:
            slots.append({"slot": ent, "value": " ".join(ws)})
        for i, w in enumerate(ws):
            words.append(w)
            tags.append("O" if not ent else ("B-" if i == 0 else "I-") + ent)
    return words, tags, slots


def source_rows(intent: str, data: bytes) -> list[dict]:
    """One row per utterance of a source file. The bytes are decoded as
    UTF-8 with replacement: one source file is not valid UTF-8, and the
    standard files hold U+FFFD where it is not."""
    doc = json.loads(data.decode("utf-8", errors="replace"))
    out = []
    for i, r in enumerate(doc[intent]):
        words, tags, slots = utterance(r["data"])
        out.append(
            {
                "id": f"{intent}-{i}",
                "text": " ".join(words),
                "record": {"intent": intent, "slots": slots},
                "tags": tags,
            }
        )
    return out


def _order(row: dict) -> str:
    return hashlib.sha256(f"{row['text']}\t{row['id']}".encode()).hexdigest()


def build(sources: dict[str, bytes], heldout: dict[str, list[int]]) -> dict:
    """{"train": rows, "heldout": rows} from the source files and the
    held-out positions. A training row whose text is a held-out row's text
    is dropped; the held-out rows are ordered by a content hash."""
    held: list[dict] = []
    rest: list[dict] = []
    for intent in INTENTS:
        rows = source_rows(intent, sources[intent])
        pick = set(heldout[intent])
        if len(pick) != len(heldout[intent]) or not pick <= set(range(len(rows))):
            raise ValueError(f"{intent}: held-out positions are not rows of the file")
        for i, r in enumerate(rows):
            (held if i in pick else rest).append(r)
    seen = {r["text"] for r in held}
    return {
        "train": [r for r in rest if r["text"] not in seen],
        "heldout": sorted(held, key=_order),
    }


def rows_digest(rows: list[dict]) -> str:
    blob = json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def heldout_index() -> dict[str, list[int]]:
    return {k: [int(x) for x in v.split()] for k, v in HELDOUT_INDEX.items()}


_SPLITS: dict[str, list[dict]] = {}


def load_splits() -> dict[str, list[dict]]:
    """Both splits. From the pinned source, every count and digest is
    checked; from a sample directory nothing is."""
    d = sample_dir()
    if d is not None:
        files = {i: (d / f"train_{i}_full.json").read_bytes() for i in INTENTS}
        return build(files, json.loads((d / "heldout.json").read_text()))
    splits = build({i: source(i) for i in INTENTS}, heldout_index())
    for name, rows in splits.items():
        if len(rows) != COUNTS[name]:
            raise ValueError(f"{name}: {len(rows)} rows, pinned {COUNTS[name]}")
        got = rows_digest(rows)
        if got != ROWS_SHA256[name]:
            raise ValueError(f"{name}: rows sha256 {got}, pinned {ROWS_SHA256[name]}")
    return splits


def rows(split: str) -> list[dict]:
    if not _SPLITS:
        _SPLITS.update(load_splits())
    return _SPLITS[split]


# --- prompt ----------------------------------------------------------------

# One worked example per intent. HAND-WRITTEN: none is a dataset utterance
# (bench/snips_dataset_check.py asserts it against all 13,784).
EXAMPLES = (
    (
        "add the song yesterday by the beatles to my road trip playlist",
        "AddToPlaylist",
        (
            ("music_item", "song"),
            ("entity_name", "yesterday"),
            ("artist", "the beatles"),
            ("playlist_owner", "my"),
            ("playlist", "road trip"),
        ),
    ),
    (
        "book a table for four at an italian restaurant in austin tx tomorrow night",
        "BookRestaurant",
        (
            ("party_size_number", "four"),
            ("cuisine", "italian"),
            ("restaurant_type", "restaurant"),
            ("city", "austin"),
            ("state", "tx"),
            ("timeRange", "tomorrow night"),
        ),
    ),
    (
        "will it be colder in denver colorado next weekend",
        "GetWeather",
        (
            ("condition_temperature", "colder"),
            ("city", "denver"),
            ("state", "colorado"),
            ("timeRange", "next weekend"),
        ),
    ),
    (
        "play the latest album by nina simone on spotify",
        "PlayMusic",
        (
            ("sort", "latest"),
            ("music_item", "album"),
            ("artist", "nina simone"),
            ("service", "spotify"),
        ),
    ),
    (
        "rate the novel winter harbor four out of 6 stars",
        "RateBook",
        (
            ("object_type", "novel"),
            ("object_name", "winter harbor"),
            ("rating_value", "four"),
            ("best_rating", "6"),
            ("rating_unit", "stars"),
        ),
    ),
    (
        "find the tv show paper lanterns",
        "SearchCreativeWork",
        (("object_type", "tv show"), ("object_name", "paper lanterns")),
    ),
    (
        "what time is silver creek playing at the nearest cinema",
        "SearchScreeningEvent",
        (
            ("movie_name", "silver creek"),
            ("spatial_relation", "nearest"),
            ("object_location_type", "cinema"),
        ),
    ),
)


def example_record(intent: str, pairs) -> dict:
    return {"intent": intent, "slots": [{"slot": s, "value": v} for s, v in pairs]}


def gloss(slot: str, what: str, examples: tuple[str, ...]) -> str:
    """`slot (what: example, example)`, as the prompt lists it."""
    inner = ": ".join(x for x in (what, ", ".join(examples)) if x)
    return f"{slot} ({inner})"


def _system() -> str:
    lines = [
        "You label requests made to a voice assistant. Reply with exactly one "
        "JSON object and nothing else: no prose, no markdown, no code fences.",
        "",
        'Format: {"intent": "<intent>", "slots": [{"slot": "<slot>", '
        '"value": "<words>"}, ...]}',
        "",
        "Rules:",
        "- intent: one of the seven intents below.",
        "- slots: only the slots the request has words for, in the order those "
        "words appear. Most requests fill one to four slots, and a request has "
        "at least one slot. Use only the slots listed for the intent. A slot "
        "can appear twice.",
        "- value: words copied from the request, in the same order and "
        "spelling, lower case, nothing added. Never output a slot whose value "
        "is not in the request: do not guess a city, a date or a service.",
        "",
        "Intents, their slots, and what goes in each:",
    ]
    for intent, slots in SLOTS.items():
        lines.append(f"{intent}: " + "; ".join(gloss(s, *d) for s, d in slots.items()))
    lines += ["", "Examples:"]
    for text, intent, pairs in EXAMPLES:
        lines += [
            f"Request: {text}",
            f"Reply: {json.dumps(example_record(intent, pairs))}",
        ]
    return "\n".join(lines)


SYSTEM = _system()


def prompt(row: dict) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": row["text"]},
    ]


# --- reward and metric -----------------------------------------------------

_NO_JSON = object()
_one_json = rs.rewards.json_valid(strict=True)
_some_json = rs.rewards.json_valid(strict=False)


def parse(completion: str, strict: bool = True):
    """The completion's JSON value, or _NO_JSON. Strict: the whole completion
    is one JSON value, so a fence or prose around it is no JSON at all."""
    ok = (_one_json if strict else _some_json)(completion, {})
    if ok < 1.0:
        return _NO_JSON
    return rs.rewards.extract_json(completion, strict)


def _squash(text: str) -> str:
    return " ".join(text.split())


def pairs_of(obj) -> tuple[list[tuple[str, str]], int]:
    """(slot, value) pairs of a parsed completion, values with whitespace
    collapsed, and how many entries of its `slots` were not such a pair."""
    slots = obj.get("slots") if isinstance(obj, dict) else None
    if not isinstance(slots, list):
        return [], 0
    out, bad = [], 0
    for e in slots:
        if (
            isinstance(e, dict)
            and isinstance(e.get("slot"), str)
            and isinstance(e.get("value"), str)
        ):
            out.append((e["slot"], _squash(e["value"])))
        else:
            bad += 1
    return out, bad


def _common(a: list, b: list) -> int:
    """The length of the longest common subsequence."""
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def ordered_f1(pred: list, gold: list, extra: int = 0) -> float:
    """F1 of the predicted pairs against the reference pairs, counting a
    pair only where the two lists agree in order (longest common
    subsequence). `extra` malformed predictions count against precision.
    1.0 exactly when the lists are equal."""
    n = _common(pred, gold)
    if not n:
        return 0.0
    p, r = n / (len(pred) + extra), n / len(gold)
    return 2 * p * r / (p + r)


def exact(completion: str, row: dict) -> float:
    """The verdict's metric: 1.0 if the completion is one JSON value that
    validates against SCHEMA, with the right intent and exactly the
    reference slots, in order. Values compare after collapsing whitespace;
    case matters."""
    obj = parse(completion)
    if obj is _NO_JSON or not is_valid(obj, SCHEMA):
        return 0.0
    gold = row["record"]
    pred, _ = pairs_of(obj)
    want = [(s["slot"], _squash(s["value"])) for s in gold["slots"]]
    return 1.0 if obj["intent"] == gold["intent"] and pred == want else 0.0


def reward(completion: str, row: dict) -> float:
    """Partial credit for training. 0 if the completion is not one JSON
    value. Otherwise 0.1 if it validates against SCHEMA, plus 0.9 times
    (0.2 for the right intent + 0.8 times the ordered F1 of its slot pairs).
    1.0 exactly when `exact` is 1.0."""
    obj = parse(completion)
    if obj is _NO_JSON:
        return 0.0
    gold = row["record"]
    pred, bad = pairs_of(obj)
    want = [(s["slot"], _squash(s["value"])) for s in gold["slots"]]
    intent = isinstance(obj, dict) and obj.get("intent") == gold["intent"]
    part = 0.2 * bool(intent) + 0.8 * ordered_f1(pred, want, bad)
    return 0.1 * is_valid(obj, SCHEMA) + 0.9 * part


# --- the published metrics -------------------------------------------------


def chunks(tags: list[str]) -> set[tuple[str, int, int]]:
    """(slot, start, end) of every chunk in an IOB2 tag sequence, as
    conlleval counts them: B- starts a chunk; I- continues one of its own
    slot and starts one otherwise."""
    out: set[tuple[str, int, int]] = set()
    start, kind = None, ""
    for i, tag in enumerate([*tags, "O"]):
        p, _, t = tag.partition("-")
        if start is not None and (p != "I" or t != kind):
            out.add((kind, start, i))
            start = None
        if p == "B" or (p == "I" and start is None):
            start, kind = i, t
    return out


def _find(words: list[str], value: list[str], taken: list[bool], lo: int):
    n = len(value)
    for i in range(lo, len(words) - n + 1):
        if words[i : i + n] == value and not any(taken[i : i + n]):
            return i
    return None


def project(words: list[str], pairs: list[tuple[str, str]]):
    """Place each predicted pair on the utterance's words: (spans, unplaced).

    A value is placed on its first free occurrence at or after the end of
    the pair placed before it, else on its first free occurrence anywhere
    (so a list in the wrong order still lands). A value that is not a run of
    the utterance's words, or whose words are all taken, is unplaced."""
    taken = [False] * len(words)
    spans: list[tuple[str, int, int]] = []
    unplaced, cursor = 0, 0
    for slot, value in pairs:
        v = value.split()
        at = _find(words, v, taken, cursor) if v else None
        if at is None and v:
            at = _find(words, v, taken, 0)
        if at is None:
            unplaced += 1
            continue
        taken[at : at + len(v)] = [True] * len(v)
        spans.append((slot, at, at + len(v)))
        cursor = at + len(v)
    return spans, unplaced


def tags_of(n: int, spans: list[tuple[str, int, int]]) -> list[str]:
    tags = ["O"] * n
    for slot, a, b in spans:
        tags[a] = f"B-{slot}"
        tags[a + 1 : b] = [f"I-{slot}"] * (b - a - 1)
    return tags


def standard_metrics(completions: list[str], rows: list[dict], strict: bool = True):
    """Intent accuracy, slot F1 and sentence-level frame accuracy, as the
    slot-filling papers report them on this benchmark, from completions.

    - **Slot F1:** conlleval's: micro F1 over chunks; a predicted chunk is
      right when its slot and both ends equal a reference chunk's. A
      predicted pair that can't be placed on the words (or isn't a pair) is
      a predicted chunk that matches nothing.
    - **Frame accuracy:** the intent is right and the predicted chunks are
      exactly the reference chunks (every tag right).
    - A completion that is not one JSON value predicts nothing (strict;
      `strict=False` takes the first JSON object found anywhere in it).
      Schema validity is not required here: a tagger has no schema.
    Fractions, not percentages."""
    if len(completions) != len(rows):
        raise ValueError("one completion per row")
    hit = found = want = intents = frames = records = 0
    for c, row in zip(completions, rows, strict=True):
        gold = chunks(row["tags"])
        obj = parse(c, strict)
        pred, bad = ([], 0) if obj is _NO_JSON else pairs_of(obj)
        spans, unplaced = project(row["text"].split(), pred)
        right = isinstance(obj, dict) and obj.get("intent") == row["record"]["intent"]
        hit += len(gold & set(spans))
        found += len(spans) + unplaced + bad
        want += len(gold)
        intents += bool(right)
        frames += bool(right and not unplaced and not bad and set(spans) == gold)
        records += exact(c, row) >= 1.0
    p = hit / found if found else 0.0
    r = hit / want if want else 0.0
    n = len(rows)
    return {
        "n": n,
        "intent_accuracy": intents / n if n else 0.0,
        "slot_precision": p,
        "slot_recall": r,
        "slot_f1": 2 * p * r / (p + r) if p + r else 0.0,
        "frame_accuracy": frames / n if n else 0.0,
        "exact_record": records / n if n else 0.0,
        "chunks": {"right": hit, "predicted": found, "reference": want},
    }


def schema(row: dict) -> dict:
    return SCHEMA


task = rs.Task(
    name=NAME if sample_dir() is None else f"{NAME}-sample",
    data=rows,  # rows(split): the pinned source, checked at load
    prompt=prompt,
    reward=reward,  # partial credit while training
    metric=exact,  # the verdict: the whole record right
    json_schema=schema,  # base and tuned are also scored under constrained decoding
    max_tokens=MAX_TOKENS,
    model="Qwen/Qwen2.5-0.5B-Instruct",
    description="SNIPS intent and slot filling (Goo et al. split), exact record",
)


# --- `python snips_slots.py metrics <run>` -----------------------------------


def rescore(run: str | Path, devices: str = "auto", constrained: bool = True) -> dict:
    """The published metrics for a finished run. `rlsmith train` keeps only
    the first 50 completions of an evaluation, so this decodes the run's
    held-out items again (the base model, then the saved one; greedy; plain
    and under SCHEMA) with every completion kept, through rlsmith's own
    evaluation. Each row says whether its items are solved exactly as the
    training run recorded, so the metrics are of the outputs the verdict
    was computed on."""
    from rlsmith import engine, evaluate, runconfig
    from rlsmith.task import renderer

    run = Path(run)
    cfg = json.loads((run / "config.json").read_text())
    want = json.loads((run / "split.json").read_text())["heldout"]
    trained = {}
    for line in (run / "evals.jsonl").read_text().splitlines():
        e = json.loads(line)
        trained[e["name"]] = e
    plan = engine.plan_devices(devices)
    seed = runconfig.train_args(cfg)["seed"]
    out: dict = {"task": task.name, "run_task": cfg["task"], "rows": {}}
    for name, model in (("base", cfg["model"]), ("tuned", str(run / "model"))):
        m = engine.load(model, plan, seed, policy=False)
        wanted = set(want)
        held = [
            i for i in task.items("heldout", renderer(m.tokenizer)) if i.key in wanted
        ]
        if [i.key for i in held] != want:
            raise ValueError("the task's held-out items differ from the run's")
        longest = max(
            len(x) for x in engine.encode(m.tokenizer, [i.prompt for i in held])
        )
        blocks = engine.pool_blocks(plan.kind, len(held), longest + task.max_tokens)
        be = engine.backend(m.runner, task.stop, blocks)
        maskers = engine.Maskers(m.tokenizer, m.runner.eos_id) if constrained else None
        for suffix, mk in (("", None), (evaluate.CONSTRAINED, maskers)):
            if suffix and mk is None:
                continue
            r = evaluate.evaluate(
                task,
                held,
                be,
                m.tokenizer,
                0,
                name + suffix,
                keep=len(held),
                maskers=mk,
            )
            res = standard_metrics(r.completions, [i.row for i in held])
            was = trained.get(r.name)
            res["matches_run"] = bool(
                was and was["keys"] == r.keys and was["solved"] == r.solved
            )
            res["ids"] = [i.row["id"] for i in held]
            res["completions"] = r.completions
            out["rows"][r.name] = res
        del m, be
    out["matches_run"] = all(r["matches_run"] for r in out["rows"].values())
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("metrics", help="the published metrics for a finished run")
    p.add_argument("run")
    p.add_argument("--devices", default="auto")
    p.add_argument("--no-constrained", action="store_true")
    p.add_argument("--out", default=None, help="default: <run>/standard_metrics.json")
    a = ap.parse_args(argv)
    res = rescore(a.run, a.devices, not a.no_constrained)
    path = Path(a.out or Path(a.run) / "standard_metrics.json")
    path.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for name, r in res["rows"].items():
        print(
            f"{name}: exact record {r['exact_record']:.3f}  frame "
            f"{r['frame_accuracy']:.3f}  slot F1 {r['slot_f1']:.3f}  intent "
            f"{r['intent_accuracy']:.3f}  (n={r['n']}, "
            f"{'matches' if r['matches_run'] else 'DIFFERS FROM'} the run)"
        )
    print(f"wrote {path}")
    return 0 if res["matches_run"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
