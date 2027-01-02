"""Every number in README.md's prose is mapped to its source, and rounded
against rlsmith.

The manifest is tests/readme_numbers.toml. Each entry names a `near` phrase,
which must occur exactly once in the README with whitespace collapsed. An
entry covers numbers inside that phrase, one of two ways:

- A **result** entry gives `text` (the number as printed), `expr` (Python
  over the committed results: J("name") loads results/name.json, and SC("name")
  imports bench/name.py) and `fmt`. It also gives either `round = "down"` or
  `"up"`, or `exact = true` for a count the text states as is. `suffix`
  ("x") follows the formatted value. L("name") is the end time, in
  seconds, of the kernel log results/name.log; LT("name", "text") the time
  of its first line starting with text.
- A **definition** entry (`kind = "definition"`) gives a `reason` and
  `covers`, the numbers in `near` it names, each listed as many times as
  it occurs there. These are settings, targets, labels, list numbers, dates and
  names, not results. It covers only those, so a result number in the same
  phrase still needs its own result entry, and a number a result entry
  recomputes can't also be a definition's.

**What counts as a number.** A date (2026-12-30) or a clock time (20:34Z)
is one token, so a changed day or minute is a changed number. Both ends of
a hyphenated range ("steps 16-19"), a denominator ("73/300") and both
sides of a ratio ("2:1") are numbers of their own. Code blocks, code spans
and link targets are not read.

The rounding rule: every result is rounded in the direction unfavourable to
rlsmith.
- Our gains, accuracies and lower bounds round **down**.
- Costs (minutes, hours) and upper bounds ("at most", the top of an
  interval) round **up**, so the bound still covers its value.
- A baseline printed beside ours (the base model, constrained decoding)
  rounds in its own favour: up.
A confidence interval is a lower bound and an upper bound, so it rounds
outward. A span of our own results (the three seeds' gains, "+0.696 to
+0.716") is ours at both ends, so both round down. A range a doc gives to
contain every value of a per-step series rounds outward, and says so.
A single highest value of ours, reported as a figure of its own, is not
rounded up at the text's precision: it is printed one digit finer, rounded
up, with its raw value ("0.981 (raw 0.9801)"; `against_fmt` below).

    uv run python scripts/readme_numbers.py --check

**The docs.** tests/docs_numbers.toml does the same for docs/*.md, one
section at a time. A section is the text under a `## ` or `### ` heading, up
to the next one; the text before the first heading is the section "(top)".
Every section of every doc is listed there with a `kind`:

- `results`: text written after a run. Every number in it is mapped, the
  same way as in the README.
- `plan`: text written before the run it describes (what will run, the
  prediction and its bands). It needs a `reason`. Its numbers are
  settings and predictions, which the scorers' tests read, and earlier
  measurements a prediction cites as its reason, which this check does NOT
  read: a plan's numbers are not mapped. A heading that says outcome,
  addendum, post hoc, result or measured can't be a plan.
- `legacy`: a results section pushed before the rounding rule, which
  rounded to nearest. Pushed text is frozen, so it is checked as printed
  (`round = "nearest"`), and each figure says which way the rule would
  round it (`against`). Where that gives a different figure, the entry
  carries it as `restated`, and a `results` section of the same doc (a
  dated addendum) must print exactly that figure from the same `expr`.
  `against_fmt` gives the restated figure a finer format than the printed
  one (the highest of our own values: see the rounding rule).
  LEGACY below lists the only sections that may be legacy.
  A legacy section may also hold an `error` entry (`kind = "error"`, with a
  `reason`): a printed figure the results don't give under any rounding.
  It is restated the same way, so the addendum has to correct it.

A section the manifest doesn't list is a problem, so a new outcome section
can't be pushed without its numbers mapped.

In a results section a descriptive figure with no favourable direction (a
check part's pass@k, a completion length) may be `round = "nearest"` with a
`neutral` reason. The README has none.
"""

from __future__ import annotations

import decimal
import importlib.util
import json
import re
import statistics
import sys
import tomllib
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
MANIFEST = ROOT / "tests" / "readme_numbers.toml"
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"
DOCS_MANIFEST = ROOT / "tests" / "docs_numbers.toml"
TOP = "(top)"
KINDS = ("results", "plan", "legacy")
# a heading with one of these words holds results: it can't be a plan
RESULT_WORDS = re.compile(r"outcome|addendum|post hoc|result|measured", re.I)
# the results sections pushed before the rounding rule (2026-12-30, PR 10).
# Nothing else may be legacy.
LEGACY = {
    ("docs/json_t4.md", "### What the rehearsal measured (2026-12-29)"),
    ("docs/json_t4.md", "## Session 2 outcome (2026-12-29): 7 of 8"),
    (
        "docs/json_t4.md",
        "### Post hoc: when training stopped teaching (not predicted, not scored)",
    ),
    (
        "docs/code_t4.md",
        "## Addendum (2026-12-30): rehearsal figures rounded against rlsmith",
    ),
    ("docs/json_seeds_t4.md", "### The step budget is a post hoc choice"),
    ("docs/json_seeds_t4.md", "## Outcome (2026-12-30): VOID under the frozen scorer"),
    (
        "docs/json_seeds_t4.md",
        "### Post hoc: rescored with only the seed read fixed (not a prediction result)",
    ),
    (
        "docs/json_seeds_t4.md",
        "### Post hoc: seed 1 didn't repeat session 2's seed 1",
    ),
}

# a token is a date or timestamp (2026-12-30, 2026-12-30T15:03Z), a clock
# time (20:34Z, 04:28:40Z), or a number: optional sign, thousands groups,
# decimals, an optional percent or "x" (a speed-up: 1.86x). A date or a
# time is one token, so a changed day or minute is a changed token.
# A "+" or "-" is a sign only at the start of a number: after a digit, a
# letter, "%", ")" or "]" it is a separator, so both ends of "16-19", the
# 300 of "73/300" and the 1 of "2:1" are tokens of their own.
NUM = re.compile(
    r"(?<![\w.@])(?:"
    r"\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2})?Z?)?"
    r"|\d{1,2}:\d{2}(?::\d{2})?Z?"
    r"|(?:(?<![\w.%)\]])[+-])?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:%|x)?"
    r")(?![\w.]?\w)"
)


@cache
def J(name: str):  # noqa: N802 (the manifest's name for it)
    return json.loads((RESULTS / f"{name}.json").read_text())


@cache
def JL(name: str) -> list:  # noqa: N802
    """The rows of results/name.jsonl."""
    text = (RESULTS / f"{name}.jsonl").read_text()
    return [json.loads(row) for row in text.splitlines()]


@cache
def L(name: str) -> float:  # noqa: N802
    """Seconds at the end of results/name.log, a Kaggle kernel log."""
    return json.loads((RESULTS / f"{name}.log").read_text())[-1]["time"]


@cache
def LT(name: str, start: str) -> float:  # noqa: N802
    """Seconds at the first line of results/name.log that starts with start."""
    for e in json.loads((RESULTS / f"{name}.log").read_text()):
        if e["data"].startswith(start):
            return e["time"]
    raise KeyError(f"no line starting {start!r} in {name}.log")


@cache
def SC(name: str):  # noqa: N802
    spec = importlib.util.spec_from_file_location(name, ROOT / "bench" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def directed(value: float, fmt: str, way: str) -> str:
    """`value` rounded down or up (`way`) at `fmt`'s precision, then
    formatted. `fmt` is a format spec: ".3f", "+.3f", ".1f", "d". The value is
    first snapped to 10 decimals, so float noise (0.1 + 0.2) doesn't move it
    a whole display unit."""
    if way not in ("down", "up"):
        raise ValueError(f"round must be 'down' or 'up', not {way!r}")
    m = re.search(r"\.(\d+)f", fmt)
    places = int(m.group(1)) if m else 0
    d = decimal.Decimal(repr(float(value)))
    d = d.quantize(decimal.Decimal("1e-10"), rounding=decimal.ROUND_HALF_EVEN)
    mode = decimal.ROUND_FLOOR if way == "down" else decimal.ROUND_CEILING
    q = d.quantize(decimal.Decimal(1).scaleb(-places), rounding=mode)
    if not m:
        return format(int(q), fmt)
    return format(float(q), fmt)


def nearest(value: float, fmt: str) -> str:
    """`value` rounded half up at `fmt`'s precision, after the same snap
    as directed()."""
    m = re.search(r"\.(\d+)f", fmt)
    places = int(m.group(1)) if m else 0
    d = decimal.Decimal(repr(float(value)))
    d = d.quantize(decimal.Decimal("1e-10"), rounding=decimal.ROUND_HALF_EVEN)
    q = d.quantize(decimal.Decimal(1).scaleb(-places), rounding=decimal.ROUND_HALF_UP)
    if not m:
        return format(int(q), fmt)
    return format(float(q), fmt)


def flat(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def prose(text: str) -> str:
    """The README with code blocks, code spans and link targets blanked
    (same length, so positions hold), whitespace collapsed after."""

    def blank(m: re.Match) -> str:
        return re.sub(r"\S", " ", m.group(0))

    text = re.sub(r"```.*?```", blank, text, flags=re.S)
    text = re.sub(r"`[^`]*`", blank, text)  # a span may wrap a line
    text = re.sub(r"\]\([^)]*\)", blank, text)
    text = re.sub(r"(?m)^>", " ", text)  # blockquote markers
    return flat(text)


def tokens(text: str) -> list[tuple[int, str]]:
    return [(m.start(), m.group(0)) for m in NUM.finditer(text)]


def manifest() -> dict:
    return tomllib.loads(MANIFEST.read_text())


def value_of(entry: dict, alias: dict | None = None):
    names = dict(alias or {})
    names |= {"J": J, "JL": JL, "L": L, "LT": LT, "SC": SC, "median": statistics.median}
    names |= {f.__name__: f for f in (len, max, min, sum, round, float, int, abs, bool)}
    names |= {"sorted": sorted, "str": str, "range": range, "zip": zip}
    names |= {"next": next, "enumerate": enumerate, "fmean": statistics.fmean}
    return eval(entry["expr"], names)  # noqa: S307


def evaluate(entry: dict, way: str | None = None, alias: dict | None = None) -> str:
    """The entry's number as the results give it, rounded `way` (the
    entry's own `round` when None). `alias` holds a doc's shorthands."""
    value = value_of(entry, alias)
    if entry.get("exact"):
        if float(value) != int(value):
            raise ValueError(f"{entry['text']!r}: exact entry gives {value!r}")
        return format(int(value), entry.get("fmt", "d"))
    way = way or entry.get("round", "?")
    if way == "nearest":
        shown = nearest(value, entry["fmt"])
    else:
        shown = directed(value, entry["fmt"], way)
    return shown + entry.get("suffix", "")


def direction_problem(e: dict, legacy: bool) -> str | None:
    """What is wrong with a result entry's rounding fields, or None."""
    if e.get("exact"):
        return None
    way = e.get("round")
    where = f"{e['text']!r} in {e['near']!r}"
    if "against_fmt" in e and "against" not in e:
        return f"{where}: against_fmt needs against"
    if way in ("down", "up"):
        if "against" in e or "restated" in e:
            return f"{where}: against/restated belong to a nearest entry"
        return None
    if way != "nearest":
        return f"{where} has no round direction"
    if e.get("neutral"):
        if "against" in e:
            return f"{where} is both neutral and against"
        return None
    if not legacy:
        return f"{where} rounds to nearest without a neutral reason"
    if e.get("against") not in ("down", "up"):
        return f"{where}: a legacy nearest entry needs against = down or up"
    return None


def error_problem(e: dict, legacy: bool, alias: dict | None) -> str | None:
    """What is wrong with an error entry, or None. An error is a printed
    figure the results give under no rounding; it names the figure the
    rule gives (`restated`), which a results section must print."""
    where = f"{e['text']!r} in {e['near']!r}"
    if not legacy:
        return f"{where}: only a legacy section may hold an error entry"
    if not e.get("reason"):
        return f"{where}: an error entry needs a reason"
    if e.get("against") not in ("down", "up"):
        return f"{where}: an error entry needs against = down or up"
    try:
        shown = {evaluate(e, way, alias) for way in ("nearest", "down", "up")}
        ruled = evaluate(e, e["against"], alias)
    except Exception as ex:  # noqa: BLE001
        return f"{where}: {ex!r}"
    if e["text"] in shown:
        return f"{where} is not an error: the results give it"
    if e.get("restated") != ruled:
        return f"{where}: rounded {e['against']} it is {ruled!r}; restated says {e.get('restated')!r}"
    return None


def check_numbers(
    readme: str,
    m: dict,
    legacy: bool = False,
    restate: list | None = None,
    alias: dict | None = None,
) -> list[str]:
    """Problems with README (or doc section) text against manifest m; []
    when every number in the prose is covered and every result entry
    recomputes. In a `legacy` section a nearest entry names the direction
    the rule would round it (`against`); where that differs from the
    printed figure, (expr, restated, against) is appended to `restate`."""
    text = prose(readme)
    problems: list[str] = []
    covered: set[int] = set()  # positions a result entry recomputes
    by_def: set[int] = set()  # positions a definition names
    for e in m.get("n", []):
        near = flat(e["near"])
        at = [i.start() for i in re.finditer(re.escape(near), text)]
        if len(at) != 1:
            problems.append(f"near {e['near']!r} occurs {len(at)} times")
            continue
        start = at[0]
        inside = [(start + i, t) for i, t in tokens(near)]
        if e.get("kind") == "definition":
            if not e.get("reason"):
                problems.append(f"definition {e['near']!r} has no reason")
            if "covers" not in e:
                problems.append(f"definition {e['near']!r} has no covers list")
                continue
            # a definition covers only the numbers it names, so it can't hide
            # a result number that sits in the same phrase
            for t in sorted(set(e["covers"])):
                pos = [i for i, u in inside if u == t]
                if len(pos) != e["covers"].count(t):
                    problems.append(
                        f"definition {e['near']!r} covers {t!r} "
                        f"{e['covers'].count(t)} times; it occurs {len(pos)}"
                    )
                    continue
                by_def |= set(pos)
            continue
        hits = [(i, t) for i, t in inside if t == e["text"]]
        if len(hits) != 1:
            problems.append(f"{e['text']!r} occurs {len(hits)} times in {e['near']!r}")
            continue
        if e.get("kind") == "error":
            bad = error_problem(e, legacy, alias)
            if bad:
                problems.append(bad)
                continue
            if restate is not None:
                restate.append((e["expr"], e["restated"], e["against"]))
            covered.add(hits[0][0])
            continue
        bad = direction_problem(e, legacy)
        if bad:
            problems.append(bad)
            continue
        try:
            want = evaluate(e, alias=alias)
            # the rule's figure, in a finer format where the entry asks
            finer = dict(e, fmt=e.get("against_fmt", e.get("fmt")))
            ruled = evaluate(finer, e["against"], alias) if "against" in e else want
        except Exception as ex:  # noqa: BLE001
            problems.append(f"{e['text']!r} in {e['near']!r}: {ex!r}")
            continue
        if want != e["text"]:
            problems.append(f"{e['text']!r} in {e['near']!r}: results give {want!r}")
            continue
        if ruled != want:
            # the rule gives another figure than the frozen text prints
            if e.get("restated") != ruled:
                problems.append(
                    f"{e['text']!r} in {e['near']!r}: rounded {e['against']} it is "
                    f"{ruled!r}; restated says {e.get('restated')!r}"
                )
                continue
            if restate is not None:
                restate.append((e["expr"], ruled, e["against"]))
        elif "restated" in e:
            problems.append(
                f"{e['text']!r} in {e['near']!r}: restated, but the rule gives the same"
            )
            continue
        covered.add(hits[0][0])
    for i, t in tokens(text):
        if i in covered and i in by_def:
            ctx = text[max(0, i - 30) : i + 30]
            problems.append(f"{t!r} near {ctx!r} is both a result and a definition")
        if i not in covered | by_def:
            ctx = text[max(0, i - 30) : i + 30]
            problems.append(f"unmapped number {t!r} near {ctx!r}")
    return problems


def check() -> list[str]:
    return check_numbers(README.read_text(), manifest())


def sections(text: str) -> list[tuple[str, str]]:
    """(heading, body) pairs: "(top)" for the text before the first `## `
    or `### ` heading, then one per heading, each body running to the next
    heading. A heading line inside a fenced block is not a heading."""

    def blank(m: re.Match) -> str:
        return re.sub(r"[^\n]", " ", m.group(0))

    scan = re.sub(r"```.*?```", blank, text, flags=re.S)
    marks = [(m.start(), m.end()) for m in re.finditer(r"(?m)^#{2,3} .*$", scan)]
    out = [(TOP, text[: marks[0][0]] if marks else text)]
    for k, (a, b) in enumerate(marks):
        end = marks[k + 1][0] if k + 1 < len(marks) else len(text)
        out.append((text[a:b].strip(), text[b:end]))
    return out


def docs_manifest() -> dict:
    return tomllib.loads(DOCS_MANIFEST.read_text())


def check_doc(path: str, text: str, doc: dict) -> list[str]:
    """Problems with one doc's text against its manifest table."""
    problems: list[str] = []
    found = sections(text)
    heads = [h for h, _ in found]
    listed = [s.get("heading", "?") for s in doc.get("section", [])]
    for h in heads:
        if heads.count(h) > 1:
            problems.append(f"{path}: heading {h!r} occurs {heads.count(h)} times")
        if h not in listed:
            problems.append(f"{path}: section {h!r} is not in the manifest")
    for h in sorted(set(listed)):
        if listed.count(h) > 1:
            problems.append(f"{path}: section {h!r} is listed {listed.count(h)} times")
        if h not in heads:
            problems.append(f"{path}: listed section {h!r} is not in the doc")
    bodies = dict(found)
    try:
        alias: dict = {}
        for k, v in doc.get("alias", {}).items():  # a later one may use an earlier
            alias[k] = value_of({"expr": v}, alias)
    except Exception as ex:  # noqa: BLE001
        return [*problems, f"{path}: alias: {ex!r}"]
    restate: list = []
    printed: list = []  # (expr, text, round) of every results entry
    for s in doc.get("section", []):
        h, kind = s.get("heading", "?"), s.get("kind")
        tag = f"{path} [{h}]"
        if kind not in KINDS:
            problems.append(f"{tag}: kind is {kind!r}, not one of {KINDS}")
            continue
        if h not in bodies or heads.count(h) != 1:
            continue
        if kind == "plan":
            if not s.get("reason"):
                problems.append(f"{tag}: a plan section needs a reason")
            if h != TOP and RESULT_WORDS.search(h):
                problems.append(f"{tag}: this heading holds results, not a plan")
            if s.get("n"):
                problems.append(f"{tag}: a plan section has no entries")
            continue
        if kind == "legacy":
            if not s.get("reason"):
                problems.append(f"{tag}: a legacy section needs a reason")
            if (path, h) not in LEGACY:
                problems.append(f"{tag}: only the sections in LEGACY may be legacy")
        probs = check_numbers(
            bodies[h],
            {"n": s.get("n", [])},
            legacy=kind == "legacy",
            restate=restate,
            alias=alias,
        )
        problems += [f"{tag}: {p}" for p in probs]
        if kind == "results":
            printed += [
                (e.get("expr"), e.get("text"), e.get("round"))
                for e in s.get("n", [])
                if e.get("kind") != "definition"
            ]
    for expr, ruled, against in restate:
        if (expr, ruled, against) not in printed:
            problems.append(
                f"{path}: no results section restates {ruled!r} "
                f"(rounded {against}) from {expr!r}"
            )
    return problems


def check_docs(manifest: dict | None = None, root: Path = ROOT) -> list[str]:
    """Problems across docs/*.md: every doc is in the manifest, every
    section is listed, and every results and legacy section checks."""
    m = docs_manifest() if manifest is None else manifest
    problems: list[str] = []
    on_disk = sorted(
        p.relative_to(root).as_posix() for p in (root / "docs").glob("*.md")
    )
    by_path = {d.get("path"): d for d in m.get("doc", [])}
    if len(by_path) != len(m.get("doc", [])):
        problems.append("a doc is listed twice")
    for path in on_disk:
        if path not in by_path:
            problems.append(f"{path}: not in the manifest")
    for path, doc in by_path.items():
        if path not in on_disk:
            problems.append(f"{path}: listed, but there is no such doc")
            continue
        problems += check_doc(path, (root / path).read_text(), doc)
    return problems


def unmapped(path: str, heading: str) -> None:
    """Print one section's prose and its numbers, for writing entries."""
    body = dict(sections((ROOT / path).read_text()))[heading]
    text = prose(body)
    for i, t in tokens(text):
        print(f"{t:>10}  ...{text[max(0, i - 45) : i + len(t) + 25]}...")


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[0] == "--section":
        unmapped(argv[1], argv[2])
        return 0
    probs = check() + check_docs()
    for p in probs:
        print(p)
    print(f"{len(probs)} problem(s)")
    return 1 if probs else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
