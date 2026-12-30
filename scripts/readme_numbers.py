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

The rounding rule: every result is rounded in the direction unfavourable to
rlsmith.
- Our gains, accuracies and lower bounds round **down**.
- Costs (minutes, hours) and upper bounds ("at most", the top of a range or
  an interval) round **up**, so the bound still covers its value.
- A baseline printed beside ours (the base model, constrained decoding)
  rounds in its own favour: up.
A range of values ("+0.696 to +0.717") is a lower bound and an upper bound,
so it rounds outward.

    uv run python scripts/readme_numbers.py --check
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

# a number: optional sign, thousands groups, decimals, an optional percent
# or "x" (a speed-up: 1.86x)
NUM = re.compile(
    r"(?<![\w.@:/+-])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:%|x)?(?![\w.]?\w)"
)


@cache
def J(name: str):  # noqa: N802 (the manifest's name for it)
    return json.loads((RESULTS / f"{name}.json").read_text())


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


def evaluate(entry: dict) -> str:
    names = {"J": J, "L": L, "LT": LT, "SC": SC, "median": statistics.median}
    names |= {f.__name__: f for f in (len, max, min, sum, round, float, int)}
    value = eval(entry["expr"], names)  # noqa: S307
    if entry.get("exact"):
        if float(value) != int(value):
            raise ValueError(f"{entry['text']!r}: exact entry gives {value!r}")
        return format(int(value), entry.get("fmt", "d"))
    shown = directed(value, entry["fmt"], entry.get("round", "?"))
    return shown + entry.get("suffix", "")


def check_numbers(readme: str, m: dict) -> list[str]:
    """Problems with README text against manifest m; [] when every number
    in the prose is covered and every result entry recomputes."""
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
        if not e.get("exact") and e.get("round") not in ("down", "up"):
            problems.append(f"{e['text']!r} in {e['near']!r} has no round direction")
            continue
        try:
            want = evaluate(e)
        except Exception as ex:  # noqa: BLE001
            problems.append(f"{e['text']!r} in {e['near']!r}: {ex!r}")
            continue
        if want != e["text"]:
            problems.append(f"{e['text']!r} in {e['near']!r}: results give {want!r}")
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


if __name__ == "__main__":
    probs = check()
    for p in probs:
        print(p)
    print(f"{len(probs)} problem(s)")
    sys.exit(1 if probs else 0)
