"""docs/*.md: every section is classified, and every number in a results
section is recomputed from the committed records and rounded against
rlsmith (scripts/readme_numbers.py, tests/docs_numbers.toml)."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REHEARSAL_SHA = "6ea8fb9b956ab99fce826ba10ba82b3dfd75168c"


@pytest.fixture(scope="module")
def rn():
    spec = importlib.util.spec_from_file_location(
        "readme_numbers", ROOT / "scripts" / "readme_numbers.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["readme_numbers"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def man(rn) -> dict:
    return copy.deepcopy(rn.docs_manifest())


def doc_of(man: dict, path: str) -> dict:
    return next(d for d in man["doc"] if d["path"] == path)


def sec_of(man: dict, path: str, start: str) -> dict:
    return next(
        s for s in doc_of(man, path)["section"] if s["heading"].startswith(start)
    )


def check(rn, man: dict, path: str, text: str | None = None) -> list[str]:
    text = (ROOT / path).read_text() if text is None else text
    return rn.check_doc(path, text, doc_of(man, path))


T4, SEEDS, CODE = "docs/json_t4.md", "docs/json_seeds_t4.md", "docs/code_t4.md"
REH = "docs/mathcode_rehearsal_t4.md"


def test_the_docs_match_their_results(rn):
    assert rn.check_docs() == []


def test_the_command_line_checks_the_readme_and_the_docs(rn, monkeypatch, capsys):
    import runpy

    monkeypatch.setattr(sys, "argv", ["readme_numbers.py", "--check"])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(str(ROOT / "scripts" / "readme_numbers.py"), run_name="__main__")
    assert e.value.code == 0
    assert capsys.readouterr().out.strip() == "0 problem(s)"


def test_every_doc_and_every_section_is_listed(rn, man):
    on_disk = sorted(
        p.relative_to(ROOT).as_posix() for p in (ROOT / "docs").glob("*.md")
    )
    assert sorted(d["path"] for d in man["doc"]) == on_disk
    for d in man["doc"]:
        heads = [h for h, _ in rn.sections((ROOT / d["path"]).read_text())]
        assert sorted(s["heading"] for s in d["section"]) == sorted(heads)
        assert {s["kind"] for s in d["section"]} <= set(rn.KINDS)


def test_a_doc_missing_from_the_manifest_is_a_problem(rn, man):
    man["doc"] = [d for d in man["doc"] if d["path"] != REH]
    assert f"{REH}: not in the manifest" in rn.check_docs(man)


def test_a_listed_doc_must_exist(rn, man):
    man["doc"].append({"path": "docs/nope.md", "section": []})
    assert "docs/nope.md: listed, but there is no such doc" in rn.check_docs(man)


def test_a_new_section_needs_a_place_in_the_manifest(rn, man):
    text = (
        ROOT / REH
    ).read_text() + "\n## Outcome (2027-01-02): a new run\n\nGain +0.5.\n"
    probs = check(rn, man, REH, text)
    assert probs == [
        f"{REH}: section '## Outcome (2027-01-02): a new run' is not in the manifest"
    ]


def test_a_new_results_section_needs_every_number_mapped(rn, man):
    head = "## Outcome (2027-01-02): a new run"
    text = (ROOT / REH).read_text() + f"\n{head}\n\nGain +0.5 in 12 steps.\n"
    doc_of(man, REH)["section"].append({"heading": head, "kind": "results", "n": []})
    probs = check(rn, man, REH, text)
    assert len(probs) == 2
    assert all(p.startswith(f"{REH} [{head}]: unmapped number") for p in probs)


@pytest.mark.parametrize(
    "heading",
    [
        "## Outcome (2027-01-02): a new run",
        "## Addendum (2027-01-03): a correction",
        "### Post hoc: something read later",
        "## Session 3 results",
        "### What the run measured",
    ],
)
def test_a_results_heading_cannot_be_a_plan(rn, man, heading):
    text = (ROOT / REH).read_text() + f"\n{heading}\n\nGain +0.5.\n"
    doc_of(man, REH)["section"].append(
        {"heading": heading, "kind": "plan", "reason": "written before"}
    )
    probs = check(rn, man, REH, text)
    assert probs == [f"{REH} [{heading}]: this heading holds results, not a plan"]


def test_a_plan_needs_a_reason_and_holds_no_entries(rn, man):
    s = sec_of(man, REH, "## What runs")
    s["reason"] = ""
    s["n"] = [{"near": "x", "kind": "definition", "covers": [], "reason": "r"}]
    probs = check(rn, man, REH)
    assert f"{REH} [## What runs]: a plan section needs a reason" in probs
    assert f"{REH} [## What runs]: a plan section has no entries" in probs


def test_an_unknown_kind_is_refused(rn, man):
    sec_of(man, REH, "## What runs")["kind"] = "notes"
    assert any("kind is 'notes'" in p for p in check(rn, man, REH))


def test_a_section_listed_twice_or_gone_is_a_problem(rn, man):
    d = doc_of(man, REH)
    d["section"].append(copy.deepcopy(sec_of(man, REH, "## What runs")))
    d["section"].append({"heading": "## Gone", "kind": "plan", "reason": "r"})
    probs = check(rn, man, REH)
    assert f"{REH}: section '## What runs' is listed 2 times" in probs
    assert f"{REH}: listed section '## Gone' is not in the doc" in probs


def test_a_repeated_heading_is_a_problem(rn, man):
    text = (ROOT / REH).read_text() + "\n## What runs\n\nAgain.\n"
    assert f"{REH}: heading '## What runs' occurs 2 times" in check(rn, man, REH, text)


# -- the numbers ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "old", "new"),
    [
        (REH, "tuned 0.473", "tuned 0.474"),  # ours, rounded up
        (REH, "kernel log ends at 2129.2 s", "kernel log ends at 2129.1 s"),
        (REH, "(95% -0.028 to +0.086)", "(95% -0.027 to +0.086)"),  # a low end, inward
        (REH, "base 0.370", "base 0.369"),  # the baseline, rounded down
        (REH, "0.162, pass@8", "0.163, pass@8"),  # a nearest figure, changed
        (
            T4,
            "- Session 2, gain: +0.716, not +0.717.",
            "- Session 2, gain: +0.717, not +0.717.",
        ),
        (T4, "| **+0.717** (95%", "| **+0.718** (95%"),  # frozen text, changed
        (T4, "0.94 (0.80 to 0.99)", "0.94 (0.81 to 0.99)"),  # a range, inward
        (
            SEEDS,
            "- Install, seconds: 145, not 144.",
            "- Install, seconds: 144, not 144.",
        ),
        (SEEDS, "the smallest gain is\n+0.696", "the smallest gain is\n+0.697"),
        (CODE, "rose from 0.323, not 0.322", "rose from 0.322, not 0.322"),
        ("docs/math_t4.md", "interval is 0.316 to 0.427", "interval is 0.317 to 0.427"),
        # the top of a hyphenated range, a denominator, a clock time, a date
        (REH, "over steps 8-16.", "over steps 8-15."),
        (T4, "| 80-162 |", "| 80-161 |"),
        (T4, "| 0-19   |", "| 0-18   |"),
        (SEEDS, "| 0    | 73/300 |", "| 0    | 73/301 |"),
        (SEEDS, "| 131/300          | 0.940", "| 131/299          | 0.940"),
        (T4, "status polls at 20:34Z", "status polls at 20:35Z"),
        # the highest of our own values: one digit finer with its raw value
        (T4, "step 10: 0.981 (raw 0.9801)", "step 10: 0.99 (raw 0.9801)"),
        (T4, "step 10: 0.981 (raw 0.9801)", "step 10: 0.980 (raw 0.9801)"),
        (T4, "(raw 0.9801), not 0.98.", "(raw 0.9802), not 0.98."),
        (SEEDS, "(merged 2026-12-30)", "(merged 2026-12-31)"),
    ],
)
def test_a_flattering_or_changed_number_is_caught(rn, man, path, old, new):
    text = (ROOT / path).read_text()
    assert text.count(old) == 1, old
    assert check(rn, man, path, text) == []
    assert check(rn, man, path, text.replace(old, new)) != []


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("tuned 0.94-0.96 on all", ["0.94", "0.96"]),  # both ends of a range
        ("73/999 items", ["73", "999"]),  # a denominator
        ("at 20:34Z and 04:28:40Z", ["20:34Z", "04:28:40Z"]),  # a time is one token
        ("on 2026-12-30 and 2026-12-30T15:03Z", ["2026-12-30", "2026-12-30T15:03Z"]),
        ("a ratio of 2:1", ["2", "1"]),
        ("(95% -0.028 to +0.086)", ["95%", "-0.028", "+0.086"]),  # signs stay signs
        ("5%-10% of steps", ["5%", "10%"]),  # after a percent, a separator
        ("steps 16-19 and 40 to 79", ["16", "19", "40", "79"]),
        ("1+2 and (3)-4 and [5]-6", ["1", "2", "3", "4", "5", "6"]),
        ("1,319 problems, 1.86x, v1.2.3, Qwen2.5-0.5B, pass@8", ["1,319", "1.86x"]),
    ],
)
def test_what_counts_as_a_number(rn, text, want):
    assert [t for _, t in rn.tokens(text)] == want


@pytest.mark.parametrize(
    ("text", "near", "covered", "missed"),
    [
        ("tuned 0.94-0.96 on all seeds", "tuned 0.94", "0.94", "0.96"),
        ("solved 73/999 of them", "solved 73", "73", "999"),
        ("a ratio of 2:1 here", "ratio of 2", "2", "1"),
        ("steps 16-19 ran", "steps 16", "16", "19"),
    ],
)
def test_an_unmapped_range_top_or_denominator_is_a_problem(
    rn, text, near, covered, missed
):
    one = {"near": near, "kind": "definition", "covers": [covered], "reason": "x"}
    probs = rn.check_numbers(text, {"n": [one]})
    assert len(probs) == 1 and f"unmapped number {missed!r}" in probs[0], probs


@pytest.mark.parametrize(
    ("text", "token"),
    [("polled at 20:34Z", "20:34Z"), ("merged 2026-12-30", "2026-12-30")],
)
def test_a_time_or_a_date_is_mapped_whole(rn, text, token):
    whole = {"near": text, "kind": "definition", "covers": [token], "reason": "x"}
    assert rn.check_numbers(text, {"n": [whole]}) == []
    part = dict(whole, covers=[token[:2] if ":" in token else token[:4]])
    assert rn.check_numbers(text, {"n": [part]}) != []
    assert f"unmapped number {token!r}" in rn.check_numbers(text, {"n": []})[0]


def test_the_highest_of_our_values_is_restated_one_digit_finer(rn, man):
    """Control's ruling, 2026-12-30: a highest reward mean printed as a
    figure of its own is 0.981 (raw 0.9801), never rounded up to 0.99."""
    sec = sec_of(man, T4, "### What the rehearsal measured")
    e = next(e for e in sec["n"] if e.get("against_fmt"))
    assert (e["text"], e["fmt"], e["against"], e["against_fmt"], e["restated"]) == (
        "0.98",
        ".2f",
        "up",
        ".3f",
        "0.981",
    )
    assert [x for s in doc_of(man, T4)["section"] for x in s.get("n", [])].count(e) == 1
    assert check(rn, man, T4) == []
    del e["against_fmt"]  # at the text's own precision the rule would print 0.99
    probs = check(rn, man, T4)
    assert any("rounded up it is '0.99'; restated says '0.981'" in p for p in probs)
    e["restated"] = "0.99"  # and nothing in the addendum prints that
    probs = check(rn, man, T4)
    assert any("no results section restates '0.99'" in p for p in probs), probs


def test_a_finer_format_needs_a_direction(rn, man):
    sec = sec_of(man, T4, "## Addendum (2026-12-30): figures rounded")
    e = next(e for e in sec["n"] if e.get("text") == "0.981")
    e["against_fmt"] = ".4f"
    assert any("against_fmt needs against" in p for p in check(rn, man, T4))


def test_nearest_needs_a_neutral_reason_in_a_results_section(rn, man):
    s = sec_of(man, REH, "## Outcome")
    e = next(x for x in s["n"] if x.get("text") == "0.162")
    del e["neutral"]
    probs = check(rn, man, REH)
    assert probs[0] == (
        f"{REH} [{s['heading']}]: '0.162' in 'pass@1 0.162' rounds to nearest "
        "without a neutral reason"
    )
    assert len(probs) == 2 and "unmapped number '0.162'" in probs[1]


def test_against_belongs_to_a_legacy_section_only(rn, man):
    s = sec_of(man, REH, "## Outcome")
    e = next(x for x in s["n"] if x.get("text") == "0.473")
    e.update(round="nearest", against="down")
    assert any(
        "rounds to nearest without a neutral reason" in p for p in check(rn, man, REH)
    )
    e.update(round="down")
    assert any(
        "against/restated belong to a nearest entry" in p for p in check(rn, man, REH)
    )


def test_the_readme_has_no_nearest_figures(rn):
    assert [e for e in rn.manifest()["n"] if e.get("round") == "nearest"] == []


@pytest.mark.parametrize(
    ("value", "fmt", "shown"),
    [
        (0.7166666, ".3f", "0.717"),
        (0.0625, ".3f", "0.063"),  # half goes up, not to even
        (62.5, "d", "63"),
        (3596.54, ",d", "3,597"),
        (-0.02724, "+.3f", "-0.027"),
        (0.1 + 0.2, ".1f", "0.3"),
    ],
)
def test_nearest_rounds_half_up(rn, value, fmt, shown):
    assert rn.nearest(value, fmt) == shown


# -- legacy sections -----------------------------------------------------------


def test_the_legacy_sections_are_exactly_the_listed_ones(rn, man):
    got = {
        (d["path"], s["heading"])
        for d in man["doc"]
        for s in d["section"]
        if s["kind"] == "legacy"
    }
    assert got == rn.LEGACY


def test_no_other_section_may_be_legacy(rn, man):
    s = sec_of(man, REH, "## Outcome")
    s.update(kind="legacy", reason="r")
    assert check(rn, man, REH) == [
        f"{REH} [{s['heading']}]: only the sections in LEGACY may be legacy"
    ]


def test_a_legacy_section_needs_a_reason(rn, man):
    s = sec_of(man, T4, "## Session 2 outcome")
    s["reason"] = ""
    assert check(rn, man, T4) == [
        f"{T4} [{s['heading']}]: a legacy section needs a reason"
    ]


def test_a_legacy_figure_names_the_direction_the_rule_rounds_it(rn, man):
    s = sec_of(man, T4, "## Session 2 outcome")
    e = next(x for x in s["n"] if x.get("restated") == "+0.716")
    del e["against"]
    assert any("needs against = down or up" in p for p in check(rn, man, T4))


def test_a_figure_the_rule_changes_must_carry_the_restated_figure(rn, man):
    s = sec_of(man, T4, "## Session 2 outcome")
    e = next(x for x in s["n"] if x.get("restated") == "+0.716")
    del e["restated"]
    probs = check(rn, man, T4)
    assert "rounded down it is '+0.716'; restated says None" in probs[0]
    assert len(probs) == 2 and "unmapped number '+0.717'" in probs[1]
    e["restated"] = "+0.717"
    assert "restated says '+0.717'" in check(rn, man, T4)[0]


def test_restated_is_refused_where_the_rule_changes_nothing(rn, man):
    s = sec_of(man, T4, "## Session 2 outcome")
    e = next(
        x for x in s["n"] if x.get("text") == "0.960" and "tuned {" not in x["near"]
    )
    e["restated"] = "0.960"
    assert any("restated, but the rule gives the same" in p for p in check(rn, man, T4))


def test_the_direction_decides_what_must_be_restated(rn, man):
    """+0.587 is a high end: up keeps it. Called ours (down), the rule
    would give +0.586 and the addendum would have to say so."""
    s = sec_of(man, SEEDS, "## Outcome")
    e = next(x for x in s["n"] if x.get("text") == "+0.587")
    assert e["against"] == "up" and "restated" not in e
    e["against"] = "down"
    assert any("rounded down it is '+0.586'" in p for p in check(rn, man, SEEDS))


@pytest.mark.parametrize(
    ("path", "bullet"),
    [
        (T4, "- Session 2, base: 0.244, not 0.243.\n"),
        (T4, "- Rehearsal, serve part, seconds: 9, not 8.\n"),
        (
            T4,
            "- Rehearsal, lowest reward mean from step 10: 0.93, not 0.95 "
            "(a wrong figure, not a rounding).\n",
        ),
        (SEEDS, "- Seed 1, gain: +0.696, not +0.697.\n"),
        (SEEDS, "- Whole session, minutes: 59.9, not 59.8.\n"),
    ],
)
def test_every_restated_figure_is_printed_in_an_addendum(rn, man, path, bullet):
    text = (ROOT / path).read_text()
    assert text.count(bullet) == 1
    for d in man["doc"]:  # drop the bullet and its entries
        for s in d["section"]:
            s["n"] = [e for e in s.get("n", []) if e["near"] != bullet.strip()]
    probs = check(rn, man, path, text.replace(bullet, ""))
    assert len(probs) == 1 and "no results section restates" in probs[0]


def test_a_restated_figure_must_round_the_way_the_rule_says(rn, man):
    add = sec_of(man, T4, "## Addendum (2026-12-30): figures rounded")
    e = next(
        x
        for x in add["n"]
        if x.get("text") == "+0.716" and "Session 2, gain:" in x["near"]
    )
    e["round"] = "up"
    probs = check(rn, man, T4)
    assert any("results give '+0.717'" in p for p in probs)


def test_the_rehearsal_s_wrong_figure_is_an_error_entry(rn, man):
    s = sec_of(man, T4, "### What the rehearsal measured")
    errs = [e for e in s["n"] if e.get("kind") == "error"]
    assert [(e["text"], e["restated"]) for e in errs] == [("0.95", "0.93")]
    steps = json.loads((ROOT / "results/json_t4_rehearsal.json").read_text())["steps"]
    low = [(i, v) for i, v in enumerate(steps["reward_mean"]) if i >= 10 and v < 0.945]
    assert [i for i, _ in low] == [11, 15]  # the two steps the text missed
    assert (
        "- Rehearsal, lowest reward mean from step 10: 0.93, not 0.95 "
        "(a wrong figure, not a rounding)." in (ROOT / T4).read_text()
    )


def test_an_error_entry_is_checked(rn, man):
    s = sec_of(man, T4, "### What the rehearsal measured")
    e = next(x for x in s["n"] if x.get("kind") == "error")
    keep = copy.deepcopy(e)
    e["reason"] = ""
    assert any("an error entry needs a reason" in p for p in check(rn, man, T4))
    e.update(keep, restated="0.94")
    assert any(
        "rounded down it is '0.93'; restated says '0.94'" in p
        for p in check(rn, man, T4)
    )
    e.update(keep)
    del e["against"]
    assert any("an error entry needs against" in p for p in check(rn, man, T4))
    # a figure the results do give is not an error
    e.update(keep, expr="0.95")
    assert any("is not an error: the results give it" in p for p in check(rn, man, T4))


def test_an_error_entry_lives_in_a_legacy_section_only(rn, man):
    s = sec_of(man, REH, "## Outcome")
    e = next(x for x in s["n"] if x.get("text") == "0.473")
    e.update(kind="error", against="down", restated="0.473", reason="r")
    assert any(
        "only a legacy section may hold an error entry" in p
        for p in check(rn, man, REH)
    )


# -- the mechanics -------------------------------------------------------------


def test_sections_split_on_second_and_third_level_headings(rn):
    text = "intro 1\n\n## A\n\na 2\n\n### B\n\nb 3\n\n```\n## not a heading\n```\n\n## C\n\nc 4\n"
    got = rn.sections(text)
    assert [h for h, _ in got] == ["(top)", "## A", "### B", "## C"]
    assert "## not a heading" in dict(got)["### B"]
    assert "".join(([b for h, b in got][0], *(h + b for h, b in got[1:]))) == text
    assert rn.sections("no headings 5\n") == [("(top)", "no headings 5\n")]


def test_an_alias_may_use_an_earlier_one(rn, man):
    d = doc_of(man, REH)
    assert d["alias"]["M"].startswith("R[")
    d["alias"] = {"M": d["alias"]["M"], "R": d["alias"]["R"]}  # wrong order
    probs = check(rn, man, REH)
    assert len(probs) == 1 and probs[0].startswith(f"{REH}: alias: NameError")


def test_a_broken_expression_is_a_problem_not_a_crash(rn, man):
    s = sec_of(man, REH, "## Outcome")
    next(x for x in s["n"] if x.get("text") == "0.473")["expr"] = "M['nope']"
    probs = check(rn, man, REH)
    assert len(probs) == 2 and "KeyError('nope')" in probs[0]
    assert "unmapped number '0.473'" in probs[1]


def test_the_json_rehearsal_s_record_is_the_run_the_doc_describes(rn):
    r = json.loads((ROOT / "results/json_t4_rehearsal.json").read_text())
    assert (r["sha"], r["mode"], r["seed"]) == (REHEARSAL_SHA, "rehearsal", 0)
    assert all(p["rc"] == 0 for p in r["parts"].values())
    text = (ROOT / T4).read_text()
    assert f"`rlsmith-json-rehearsal` v1 at {REHEARSAL_SHA}" in " ".join(text.split())
    # the kernel log is the same run: it ends just after the last part does
    end_min = rn.L("json_t4_rehearsal") / 60
    assert 0 <= end_min - r["total_min"] <= 0.2
    assert "results/json_t4_rehearsal.json" in text


def test_every_entry_of_a_results_or_legacy_section_recomputes(rn, man):
    """No entry is dead: each result entry's text is what its expr gives."""
    n = 0
    for d in man["doc"]:
        alias: dict = {}
        for k, v in d.get("alias", {}).items():
            alias[k] = rn.value_of({"expr": v}, alias)
        for s in d["section"]:
            for e in s.get("n", []):
                if e.get("kind") in ("definition", "error"):
                    continue
                assert rn.evaluate(e, alias=alias) == e["text"], (d["path"], e)
                n += 1
    assert n >= 300


def test_a_legacy_section_cannot_restate_a_figure_itself(rn, man, monkeypatch):
    """The restated figure has to be printed in a results section: text
    written under the rule."""
    add = sec_of(man, SEEDS, "## Addendum (2026-12-30): the outcome's figures")
    monkeypatch.setattr(rn, "LEGACY", rn.LEGACY | {(SEEDS, add["heading"])})
    add.update(kind="legacy", reason="r")
    probs = check(rn, man, SEEDS)
    assert len(probs) == 13
    assert all("no results section restates" in p for p in probs)


@pytest.mark.parametrize("broken", ["check", "check_docs"])
def test_the_command_fails_on_a_readme_or_a_docs_problem(
    rn, monkeypatch, capsys, broken
):
    monkeypatch.setattr(rn, "check", lambda: [])
    monkeypatch.setattr(rn, "check_docs", lambda: [])
    assert rn.main(["--check"]) == 0
    assert capsys.readouterr().out == "0 problem(s)\n"
    monkeypatch.setattr(rn, broken, lambda: ["a problem"])
    assert rn.main(["--check"]) == 1
    assert capsys.readouterr().out == "a problem\n1 problem(s)\n"


def test_the_section_option_lists_a_section_s_numbers(rn, capsys):
    head = "## Addendum (2026-12-30): seeds are typed since PR 8"
    assert rn.main(["--section", SEEDS, head]) == 0
    assert [ln.split()[0] for ln in capsys.readouterr().out.splitlines()] == [
        "8",
        "2026-12-30",
        "8",
    ]


def test_the_inherited_record_names_its_source():
    """results/inherited/ is a byte copy from nanoserve: SOURCE.json says
    which commit and path, and pins the copy's hash."""
    import hashlib
    import os
    import subprocess

    src = json.loads((ROOT / "results/inherited/SOURCE.json").read_text())
    rec = (ROOT / "results/inherited" / src["file"]).read_bytes()
    assert hashlib.sha256(rec).hexdigest() == src["sha256"]
    assert len(src["copied_from_commit"]) == len(src["measured_at_commit"]) == 40
    readme = (ROOT / "README.md").read_text()
    assert f"at commit {src['measured_at_commit'][:7]}**" in readme
    assert "(results/inherited/SOURCE.json)" in readme
    repo = os.environ.get("NANOSERVE_REPO")
    if not repo:
        return  # the byte check against upstream needs a nanoserve checkout
    show = subprocess.run(
        ["git", "-C", repo, "show", f"{src['copied_from_commit']}:{src['path']}"],
        capture_output=True,
    )
    if show.returncode != 0:
        pytest.skip("that nanoserve checkout doesn't have the commit")
    assert show.stdout == rec
    anc = subprocess.run(
        [
            "git",
            "-C",
            repo,
            "merge-base",
            "--is-ancestor",
            src["measured_at_commit"],
            src["copied_from_commit"],
        ]
    )
    assert anc.returncode == 0
