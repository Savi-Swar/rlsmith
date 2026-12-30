"""Every number in README.md's prose has a source and is rounded against
rlsmith (scripts/readme_numbers.py, tests/readme_numbers.toml)."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def rn():
    spec = importlib.util.spec_from_file_location(
        "readme_numbers", ROOT / "scripts" / "readme_numbers.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def m():
    return rn()


def readme(m) -> str:
    return m.README.read_text()


def test_the_readme_matches_its_results(m):
    assert m.check() == []


@pytest.mark.parametrize(
    ("value", "fmt", "way", "shown"),
    [
        (0.7166666666666667, "+.3f", "down", "+0.716"),  # a gain never rounds up
        (0.7166666666666667, "+.3f", "up", "+0.717"),  # the top of a range does
        (0.24333333333333335, ".3f", "up", "0.244"),  # a baseline, its favour
        (0.24333333333333335, ".3f", "down", "0.243"),
        (0.93555, ".2f", "down", "0.93"),
        (33.93, "d", "up", "34"),  # a cost
        (59.83, "d", "up", "60"),
        (3.1, ".1f", "up", "3.1"),  # exact stays exact
        (0.1 + 0.2, ".1f", "up", "0.3"),  # float noise is not a display unit
        (0.47, "+.3f", "down", "+0.470"),
        (0.96, ".3f", "down", "0.960"),
        (-0.0308, "+.3f", "down", "-0.031"),  # a loss grows
    ],
)
def test_directed_rounding(m, value, fmt, way, shown):
    assert m.directed(value, fmt, way) == shown


def test_an_unknown_direction_is_refused(m):
    with pytest.raises(ValueError):
        m.directed(1.0, ".1f", "nearest")


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # each number rounded the flattering way, or nearest where that
        # flatters, is caught
        ("gains +0.716, +0.696 and", "gains +0.717, +0.696 and"),
        ("went from 0.244 to", "went from 0.243 to"),  # the baseline rounded down
        ("| 30 min training, 35 min in all |", "| 30 min training, 34 min in all |"),
        ("each lower end +0.643 or above", "each lower end +0.644 or above"),
        ("decoding solved 0.437, +0.194 over", "decoding solved 0.437, +0.193 over"),
        ("  was 0.93 and a median", "  was 0.94 and a median"),
        ("| +0.716 (+0.666 to +0.770)", "| +0.716 (+0.667 to +0.770)"),
        ("| +0.696 to +0.717, each", "| +0.696 to +0.716, each"),  # range top down
        ("1.73x faster, which made", "1.74x faster, which made"),  # a speed-up
        ("**1.86x Hugging", "**1.87x Hugging"),
        ("80 steps each, 60 min in all", "80 steps each, 59 min in all"),
    ],
)
def test_a_flattering_or_changed_number_is_caught(m, old, new):
    text = readme(m)
    assert text.count(old) == 1, old
    assert m.check_numbers(text.replace(old, new), m.manifest()) != []


def test_a_new_number_needs_an_entry(m):
    text = readme(m).replace("## Limits\n", "## Limits\n\nNew claim: 42% faster.\n")
    probs = m.check_numbers(text, m.manifest())
    assert any("unmapped number '42%'" in p for p in probs), probs


def test_a_round_field_changes_what_the_checker_accepts(m):
    man = m.manifest()
    e = next(e for e in man["n"] if e.get("near") == "the gain, +0.716, was above")
    e["round"] = "up"
    probs = m.check_numbers(readme(m), man)
    assert any("results give '+0.717'" in p for p in probs), probs


def test_a_result_entry_needs_a_direction_or_exact(m):
    man = m.manifest()
    e = next(e for e in man["n"] if e.get("near") == "the gain, +0.716, was above")
    del e["round"]
    assert any("no round direction" in p for p in m.check_numbers(readme(m), man))


def test_an_exact_entry_must_be_a_whole_count(m):
    man = m.manifest()
    e = next(e for e in man["n"] if e.get("near") == "**300 held-out items**")
    e["expr"] = "300.5"
    assert any("exact entry" in p for p in m.check_numbers(readme(m), man))


def test_a_definition_needs_a_reason_and_a_unique_phrase(m):
    man = copy.deepcopy(m.manifest())
    d = next(e for e in man["n"] if e.get("near") == "re-read on 2026-12-24")
    del d["reason"]
    assert any("has no reason" in p for p in m.check_numbers(readme(m), man))
    man = m.manifest()
    man["n"].append({"near": "held-out", "kind": "definition", "reason": "x"})
    assert any("occurs" in p for p in m.check_numbers(readme(m), man))


def test_code_and_link_targets_are_not_claims(m):
    text = "Run `rlsmith train --steps 80` per [docs](docs/x_2.md).\n"
    assert m.tokens(m.prose(text)) == []
    wrapped = "Reproduce with `kaggle_prepare.sh scored\n  abc 1` (docs).\n"
    assert m.tokens(m.prose(wrapped)) == []
    assert [t for _, t in m.tokens("a gap of -0.58 and 95% and 1,319")] == [
        "-0.58",
        "95%",
        "1,319",
    ]


def test_every_result_entry_recomputes_from_committed_files(m):
    """No entry hard-codes its value: each expr reads results/ or bench/."""
    for e in m.manifest()["n"]:
        if e.get("kind") == "definition":
            continue
        assert any(f in e["expr"] for f in ("J(", "SC(", "L(", "LT(")), e


def test_blockquotes_and_speedups_are_read(m):
    text = "> line one ends\n> with 1.73x and 0.244 here\n"
    assert [t for _, t in m.tokens(m.prose(text))] == ["1.73x", "0.244"]
    assert "ends with 1.73x" in m.prose(text)


def test_log_times_come_from_the_kernel_log(m):
    assert abs(m.L("json_t4_scored") - 2042.6) < 0.1  # docs/json_t4.md
    assert m.directed(m.L("json_t4_scored") / 60, "d", "up") == "35"


def _without(man, text):
    """The manifest minus the result entry for text."""
    before = len(man["n"])
    man["n"] = [e for e in man["n"] if e.get("text") != text]
    assert len(man["n"]) == before - 1
    return man


def test_a_definition_cannot_hide_a_result_number(m):
    """Verifier 2, PR 10: "(95% +0.470" is a definition for 95% only."""
    man = _without(m.manifest(), "+0.470")
    probs = m.check_numbers(readme(m), man)
    assert any("unmapped number '+0.470'" in p for p in probs), probs
    text = readme(m).replace("(95% +0.470", "(95% +0.480")
    assert m.check_numbers(text, man) != []


def test_a_definition_must_name_what_it_covers(m):
    man = m.manifest()
    d = next(e for e in man["n"] if e.get("near") == "(95% +0.470")
    d["covers"] = ["95%", "+0.470"]  # also claims the result's number
    probs = m.check_numbers(readme(m), man)
    assert any("is both a result and a definition" in p for p in probs), probs
    del d["covers"]
    probs = m.check_numbers(readme(m), man)
    assert any("has no covers list" in p for p in probs), probs
    d["covers"] = ["95%", "95%"]
    probs = m.check_numbers(readme(m), man)
    assert any("covers '95%' 2 times; it occurs 1" in p for p in probs), probs


def test_a_result_entry_covers_only_its_own_number(m):
    """Verifier 2's N11: a second number in a result's phrase is unmapped."""
    text = "The gain was +0.716 over 9 items.\n"
    man = {
        "n": [
            {
                "near": "gain was +0.716 over 9 items",
                "text": "+0.716",
                "expr": "J('json_t4_scored')['summary']['diff']",
                "fmt": "+.3f",
                "round": "down",
            }
        ]
    }
    assert m.check_numbers(text, man) == [
        "unmapped number '9' near 'The gain was +0.716 over 9 items. '"
    ]


def test_the_go_time_is_read_from_the_kernel_log(m):
    go = m.LT("json_t4_scored", "VERDICT: GO")
    pip = m.LT("json_t4_scored", "$ python3 -m pip install")
    assert 3.0 < (go - pip) / 60 <= 3.1  # docs/json_t4.md: GO at 3.1 min
    with pytest.raises(KeyError):
        m.LT("json_t4_scored", "no such line")


def test_a_log_time_is_the_first_line_that_starts_with_the_text(tmp_path):
    """An echo of the text inside an earlier line doesn't count."""
    import json

    mod = rn()  # fresh module: LT is cached
    mod.RESULTS = tmp_path
    lines = [
        {
            "stream_name": "stdout",
            "time": 5.0,
            "data": "$ rlsmith check  # until VERDICT: GO\n",
        },
        {"stream_name": "stdout", "time": 9.5, "data": "VERDICT: GO\n"},
        {"stream_name": "stdout", "time": 12.0, "data": "VERDICT: GO\n"},
    ]
    (tmp_path / "x.log").write_text(json.dumps(lines))
    assert mod.LT("x", "VERDICT: GO") == 9.5


def test_a_definition_must_list_a_repeated_number_each_time(m):
    """Verifier 2's N16: listing "1" once must not cover all three."""
    man = m.manifest()
    d = next(
        e
        for e in man["n"]
        if e.get("near") == "seed 1 matched the 1-seed run's seed 1 for"
    )
    assert d["covers"] == ["1", "1", "1"]
    d["covers"] = ["1"]
    probs = m.check_numbers(readme(m), man)
    assert any("covers '1' 1 times; it occurs 3" in p for p in probs), probs
