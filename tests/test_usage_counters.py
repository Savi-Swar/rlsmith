"""scripts/usage_counters.py and docs/usage.md (SPEC.md, metric M6), with no
network: the script is fed tests/usage_api_sample.json, a hand-written
sample of the API's JSON shape whose counts are invented."""

from __future__ import annotations

import copy
import importlib.util
import json
import shutil
import sys
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOC = "docs/usage.md"
NOW = datetime(2031, 3, 6, 12, 30, 5, tzinfo=UTC)  # as invented as the sample


def load(script: str, name: str | None = None):
    """scripts/<script>.py as a module of its own (`name` for a second copy)."""
    name = name or script
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / f"{script}.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def uc():
    return load("usage_counters")


@pytest.fixture()
def sample() -> dict:
    s = json.loads((ROOT / "tests" / "usage_api_sample.json").read_text())
    assert s["_sample"].startswith("HAND-WRITTEN SAMPLE, NOT A READ")
    return s


def reduced(uc, s: dict) -> dict:
    return uc.reduce(s["repository"], s["issues"], s["pulls"], "2031-03-06T12:30:05Z")


def test_counts_come_from_the_rows_and_only_other_people_count(uc, sample):
    read = reduced(uc, sample)
    assert read["counters"] == {
        "stars": 7,
        "forks": 2,
        "issues": 4,  # 8 and 5 from a visitor, 6 from a bot, 3 from the owner
        "issues_from_others": 2,
        "pulls": 5,  # 9 from a visitor, 7 from a bot, 4, 2 and 1 from the owner
        "pulls_from_others": 1,
    }
    assert uc.counters(read) == read["counters"]
    assert [r["number"] for r in read["issues"]] == [3, 5, 6, 8]
    assert [r["author"] for r in read["issues"]] == ["owner", "other", "bot", "other"]
    assert [(r["number"], r["author"]) for r in read["pulls"]] == [
        (1, "owner"),
        (2, "owner"),
        (4, "owner"),
        (7, "bot"),
        (9, "other"),
    ]
    assert read["repository"] == {
        "stargazers_count": 7,
        "forks_count": 2,
        "subscribers_count": 3,
    }
    assert read["pypi"] is None
    assert read["source"]["issues"] == (
        "GET /repos/sample-owner/sample-repo/issues?state=all&per_page=100"
    )
    # no account name but the repository's own
    text = json.dumps(read)
    assert "sample-visitor" not in text and "[bot]" not in text
    assert text.count("sample-owner") == text.count("sample-owner/sample-repo")


def test_a_full_page_or_lists_that_disagree_stop_the_read(uc, sample):
    full = copy.deepcopy(sample)
    extra = [dict(full["issues"][1], number=100 + k) for k in range(uc.PAGE)]
    full["issues"] = (full["issues"] + extra)[: uc.PAGE]
    with pytest.raises(ValueError, match="a full page"):
        reduced(uc, full)
    short = copy.deepcopy(sample)
    short["pulls"].pop()
    with pytest.raises(ValueError, match="the pulls list 4"):
        reduced(uc, short)
    private = copy.deepcopy(sample)
    private["repository"]["private"] = True
    with pytest.raises(ValueError, match="private"):
        reduced(uc, private)


@pytest.fixture()
def tree(tmp_path, uc, sample):
    """A copy of the doc, the manifest and the committed reads, and the
    script's main() with the sample in place of the network."""
    for rel in (DOC, "tests/docs_numbers.toml"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, tmp_path / rel)
    shutil.copytree(ROOT / "results" / "usage", tmp_path / "results" / "usage")
    asked = []

    def fetch(path: str):
        asked.append(path)
        name = path.split("/")[-1].split("?")[0]
        return sample.get(name, sample["repository"])

    def run(now=NOW) -> int:
        return uc.main([], root=tmp_path, fetch=fetch, now=now)

    return tmp_path, run, asked


def problems(root: Path) -> list[str]:
    """The number checker's verdict on the copy's docs/usage.md."""
    # a copy of its own: its results cache and RESULTS path are this root's
    rn = load("readme_numbers", "readme_numbers_for_usage_test")
    rn.RESULTS = root / "results"
    man = tomllib.loads((root / "tests" / "docs_numbers.toml").read_text())
    doc = next(d for d in man["doc"] if d["path"] == DOC)
    return rn.check_doc(DOC, (root / DOC).read_text(), doc)


def test_one_command_adds_a_month_that_the_number_check_accepts(tree, uc, capsys):
    root, run, asked = tree
    before = (root / DOC).read_text()
    assert problems(root) == []
    assert run() == 0
    # one call per endpoint, to this repository
    assert asked == [
        "repos/Savi-Swar/rlsmith",
        "repos/Savi-Swar/rlsmith/issues?state=all&per_page=100",
        "repos/Savi-Swar/rlsmith/pulls?state=all&per_page=100",
    ]
    read = json.loads((root / "results" / "usage" / "2031-03-06.json").read_text())
    assert read["read_at"] == "2031-03-06T12:30:05Z"
    assert read["counters"]["issues_from_others"] == 2
    after = (root / DOC).read_text()
    assert after.startswith(before.rstrip("\n").rsplit("\n## Counts", 1)[0])
    rows = [line for line in after.splitlines() if line.startswith("| 2031-03-06 ")]
    assert [[c.strip() for c in r.strip("|").split("|")][1:] for r in rows] == [
        ["GitHub stars", "7"],
        ["GitHub forks", "2"],
        ["Issues from others", "2"],
        ["Pull requests from others", "1"],
        ["PyPI downloads", "no release yet"],
    ]
    # the earlier rows are still there, above the new ones, in one even table
    table = after.split("## Counts\n\n")[1].splitlines()
    assert len({len(line) for line in table}) == 1
    assert table[:-5] == before.split("## Counts\n\n")[1].splitlines()
    assert problems(root) == []
    assert (
        "next: uv run python scripts/readme_numbers.py --check"
        in capsys.readouterr().out
    )
    # a count changed by hand no longer matches its read
    edited = after.replace(rows[0], rows[0].replace("| 7 ", "| 8 "))
    assert edited != after
    (root / DOC).write_text(edited)
    assert any("GitHub stars" in p for p in problems(root))


def test_a_second_read_on_one_date_is_refused_and_changes_nothing(tree):
    root, run, asked = tree
    assert run() == 0
    files = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    del asked[:]
    assert run(NOW.replace(hour=23)) == 1
    assert asked == []
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == files
    # another day is another read
    assert run(NOW.replace(day=7)) == 0
    assert problems(root) == []


def test_a_read_that_fails_writes_nothing(tree, sample):
    root, run, _ = tree
    files = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    sample["pulls"].pop()
    with pytest.raises(ValueError):
        run()
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == files


def test_the_script_needs_the_counts_table_last(uc, sample):
    read = reduced(uc, sample)
    doc = (ROOT / DOC).read_text()
    with pytest.raises(ValueError, match="must end with the table"):
        uc.add_rows(doc + "\nA closing paragraph.\n", read)
    with pytest.raises(ValueError, match="must end with the table"):
        uc.add_rows(doc.replace("## Counts", "## Tallies"), read)
    man = (ROOT / "tests" / "docs_numbers.toml").read_text()
    with pytest.raises(ValueError, match="must end with the section"):
        uc.add_entries(
            man + '\n[[doc.section]]\nheading = "## After"\nkind = "results"\n', read
        )


def test_the_committed_reads_are_what_the_page_shows(uc):
    """Every committed read recomputes to its own counters, and the page has
    that date's rows; the number check ties each printed count to the read."""
    reads = sorted((ROOT / "results" / "usage").glob("*.json"))
    assert reads
    doc = (ROOT / DOC).read_text()
    for path in reads:
        read = json.loads(path.read_text())
        assert read["read_at"][:10] == path.stem
        assert read["repo"] == uc.REPO
        assert uc.counters(read) == read["counters"]
        assert {r["author"] for r in read["issues"] + read["pulls"]} <= {
            "owner",
            "other",
            "bot",
        }
        for cells in uc.table_rows(read):
            flat = " ".join(doc.split())
            assert "| " + " | ".join(cells) + " |" in flat
    # the page says what it is, and that PyPI has nothing to read
    assert "There is no target" in " ".join(doc.split())
    assert "counters, not results" in doc
    assert "no release yet" in doc
