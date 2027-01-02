"""Every pinned scorer in bench/ against real committed run records.

The three-seed scorer's tests built records by hand with numeric seeds, and
the real record held text seeds, so the scorer voided its own session
(docs/json_seeds_t4.md, outcome). Synthetic tests can't catch that kind of
mismatch; these do:

1. Every scorer is listed here with a real committed record and what it
   gives on that record. A new scorer is added before its pin, with the
   closest real record, so its reads are checked against a real producer.
2. Every leaf a scorer's synthetic test record sets has the same JSON type
   as the real record's leaf at that path, and exists there. Known
   differences are listed, each with its cause, and must be exactly the
   ones found.
3. A synthetic config's args have the types the current trainer writes."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from rlsmith import runconfig, trainer

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def real(name: str) -> dict:
    return json.loads((RES / name).read_text())


def t4_synthetic() -> dict:
    t = load("t_json_t4_summary", ROOT / "tests" / "test_json_t4_summary.py")
    return t.record(t.scorer())


def seeds_synthetic() -> dict:
    t = load("t_json_seeds_summary", ROOT / "tests" / "test_json_seeds_summary.py")
    return t.record()


def t4_example_synthetic(example: str):
    def build() -> dict:
        t = load("t_math_code_t4", ROOT / "tests" / "test_math_code_t4_summary.py")
        return t.record(example)

    return build


def h2h_synthetic() -> dict:
    t = load("t_trl_h2h_summary", ROOT / "tests" / "test_trl_h2h_summary.py")
    # as many steps as the real record: each step is a leaf
    return t.record(0, rl_steps=4, trl_steps=5)


PRE_01_TEXT_SEED = (
    "number",
    "str",
    "pre-0.1 runs wrote config args as text; the frozen scorer reads a number "
    "(docs/json_seeds_t4.md, outcome)",
)

# scorer file -> (real record, the score it gives there, synthetic builder,
#                 known type differences {path: (synthetic, real, cause)})
SCORERS = {
    "json_t4_summary.py": (
        "json_t4_scored.json",
        "json_t4_scored.score.json",
        t4_synthetic,
        {},
    ),
    "json_seeds_summary.py": (
        "json_seeds.json",
        "json_seeds.score.json",
        seeds_synthetic,
        {f"seeds.{s}.config.args.seed": PRE_01_TEXT_SEED for s in "012"},
    ),
    "math_t4_summary.py": (
        "math_t4_scored.json",
        "math_t4_scored.score.json",
        t4_example_synthetic("math"),
        {},
    ),
    "code_t4_summary.py": (
        "code_t4_scored.json",
        "code_t4_scored.score.json",
        t4_example_synthetic("code"),
        {},
    ),
    "trl_h2h_summary.py": (
        "trl_h2h_rehearsal.json",
        "trl_h2h_rehearsal.score.json",
        h2h_synthetic,
        {},
    ),
}

# scorer file -> how it is called on that one real record. The head-to-head
# scores three sessions together; before they run, its closest real record is
# the rehearsal's one.
CALL = {"trl_h2h_summary.py": lambda sc, r: sc.score([r, r, r], r["sha"])}

# Scorers whose items read one example's record: their items on the real
# rehearsal example, so every field they read is read from a real producer
# (bands convert to counts at the record's own n).
ITEMS = {
    "math_t4_summary.py": ("math", "mathcode_rehearsal.math_t4_items.json"),
    "code_t4_summary.py": ("code", "mathcode_rehearsal.code_t4_items.json"),
}


def leaves(o, path=()):
    """Every node, containers included (empty ones too), so a list where the
    real record has a dict, or a container where it has a value, differs."""
    yield ".".join(path), o
    if isinstance(o, dict):
        for k, v in o.items():
            yield from leaves(v, (*path, str(k)))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from leaves(v, (*path, str(i)))


def kind(v) -> str:
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, (int, float)):
        return "number"
    return "null" if v is None else type(v).__name__


def type_differences(synthetic: dict, record: dict) -> tuple[dict, list]:
    have = dict(leaves(record))
    diff, missing = {}, []
    for p, v in leaves(synthetic):
        if p not in have:
            missing.append(p)
        elif kind(v) != kind(have[p]):
            diff[p] = (kind(v), kind(have[p]))
    return diff, missing


def problems(synthetic: dict, record: dict, known: dict) -> list:
    """Missing paths, unlisted type differences, and listed ones not found."""
    diff, missing = type_differences(synthetic, record)
    want = {p: k[:2] for p, k in known.items()}
    out = [("missing", p) for p in missing]
    out += [("unlisted", p, k) for p, k in diff.items() if want.get(p) != k]
    out += [("stale", p) for p in want if p not in diff]
    return out


def test_every_scorer_in_bench_is_listed_with_a_real_record():
    found = {p.name for p in (ROOT / "bench").glob("*_summary.py")}
    assert found == set(SCORERS), "add the new scorer here before its pin"
    for rec, score, _, _ in SCORERS.values():
        assert (RES / rec).exists() and (RES / score).exists()


def test_each_scorer_gives_its_committed_score_on_its_real_record():
    for name, (rec, score, _, _) in SCORERS.items():
        sc = load(name[:-3], ROOT / "bench" / name)
        r = real(rec)
        call = CALL.get(name, lambda sc, r: sc.score(r, r["sha"]))
        assert call(sc, r) == real(score), name


def test_the_math_and_code_scorers_still_void_the_rehearsal():
    """What each gave before its pin, when the rehearsal was the closest record."""
    r = real("mathcode_rehearsal.json")
    for x in ("math", "code"):
        sc = load(f"{x}_t4_summary", ROOT / "bench" / f"{x}_t4_summary.py")
        got = sc.score(r, r["sha"])
        assert got == real(f"mathcode_rehearsal.{x}_t4_score.json"), x
        assert got["status"] == "VOID"


def test_each_example_scorer_reads_every_item_from_the_real_record():
    r = real("mathcode_rehearsal.json")
    for name, (example, want) in ITEMS.items():
        sc = load(name[:-3], ROOT / "bench" / name)
        got = sc.score_example(r["examples"][example], r["parts"], sc.session_min(r))
        assert json.loads(json.dumps(got)) == real(want), name
        assert len(got) == sc.ITEMS


def test_the_head_to_head_scorer_reads_every_item_from_the_real_record():
    """The rehearsal in place of all three sessions: void as a study (seed 3),
    and every item still has a value from a real producer's fields."""
    r = real("trl_h2h_rehearsal.json")
    sc = load("trl_h2h_summary", ROOT / "bench" / "trl_h2h_summary.py")
    got = json.loads(json.dumps(sc.score_sessions([r, r, r])))
    assert got == real("trl_h2h_rehearsal.items.json")
    assert len(got["items"]) == sc.ITEMS
    # as if it had been the scored seed 0: only what a rehearsal differs in
    as_scored = {**r, "seed": 0, "mode": "scored"}
    why = sc.void_reasons(as_scored, r["sha"])
    assert sorted(w.split(",")[0] for w in why) == sorted(
        [
            "settings.minutes 4",
            "settings.trl_budget_s 240",
            "settings.eval_limit 100",
            "arms.rlsmith.config.args.minutes 4.0",
            "arms.rlsmith.config.args.eval_limit 100",
            "arms.trl.config.args.budget_s 240.0",
            "rlsmith trained on seed 3",
            "trl trained on seed 3",
            "base scored 100 items",
            "rlsmith scored 100 items",
            "trl scored 100 items",
        ]
    )


def test_synthetic_records_have_the_real_records_types():
    for name, (rec, _, synthetic, known) in SCORERS.items():
        assert problems(synthetic(), real(rec), known) == [], name


def test_the_check_finds_a_type_difference_and_a_missing_path():
    syn = {"a": {"seed": 0, "n": 1.0, "ok": True}, "b": [1, "x"], "gone": 1}
    rec = {"a": {"seed": "0", "n": 3, "ok": 1}, "b": [2, "y"]}
    diff, missing = type_differences(syn, rec)
    assert diff == {"a.seed": ("number", "str"), "a.ok": ("bool", "number")}
    assert missing == ["gone"]
    # a list where the real record has a dict, and empty containers
    assert type_differences({"seeds": [{"a": 1}]}, {"seeds": {"0": {"a": 1}}}) == (
        {"seeds": ("list", "dict")},
        [],
    )
    assert type_differences({"x": [], "y": {}}, {"x": "text", "y": 5}) == (
        {"x": ("list", "str"), "y": ("dict", "number")},
        [],
    )
    assert type_differences({"x": []}, {}) == ({}, ["x"])
    known = {"a.seed": ("number", "str", "why"), "a.x": ("number", "str", "why")}
    assert problems(syn, rec, known) == [
        ("missing", "gone"),
        ("unlisted", "a.ok", ("bool", "number")),
        ("stale", "a.x"),
    ]
    # a listed path whose types differ some other way is still unlisted
    wrong = {"a.seed": ("number", "null", "why"), "a.ok": ("bool", "number", "why")}
    assert problems(syn, rec, wrong) == [
        ("missing", "gone"),
        ("unlisted", "a.seed", ("number", "str")),
    ]


def test_synthetic_config_args_have_the_trainers_types():
    """What a run writes today: numbers stay numbers."""
    today = runconfig.config_args(trainer.TrainArgs(model="m", out=Path("/o")))
    for name, (_, _, synthetic, _) in SCORERS.items():
        for p, v in leaves(synthetic()):
            if p.startswith("arms.trl."):
                continue  # TRL's arm has its own arguments (bench/trl_arm.py)
            if ".config.args." in f".{p}" or p.startswith("config.args."):
                arg = p.rsplit(".", 1)[1]
                assert kind(v) == kind(today[arg]), (name, p)
