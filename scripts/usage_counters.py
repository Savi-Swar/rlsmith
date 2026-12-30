"""The public counters docs/usage.md tracks (SPEC.md, metric M6), read once a
month. They are counters, not results, and there is no target.

    uv run python scripts/usage_counters.py

reads three public GitHub endpoints through `gh api` (one call each), writes
what it read to results/usage/<UTC date>.json, adds that date's rows to the
table at the end of docs/usage.md, and adds their entries to
tests/docs_numbers.toml, so `uv run python scripts/readme_numbers.py --check`
recomputes every count in the table from the committed read.

The committed read is reduced: the repository's three counts and, per issue
and pull request, its number, state, creation time and who opened it as one
of "owner", "other" or "bot". No login but the repository's own name is kept.

PyPI: there is no release, so nothing is read and the row says so. A
download count needs a pypistats read added here once a release exists.

It never runs in CI or in a test against the network: tests/test_usage_counters.py
feeds it tests/usage_api_sample.json, a hand-written sample with invented
counts.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "Savi-Swar/rlsmith"
DOC = "docs/usage.md"
MANIFEST = "tests/docs_numbers.toml"
HEADING = "## Counts"
PAGE = 100  # one page per list; a full page stops the read (see reduce)
NO_RELEASE = "no release yet"
# table label -> key in the read's "counters"
ROWS = {
    "GitHub stars": "stars",
    "GitHub forks": "forks",
    "Issues from others": "issues_from_others",
    "Pull requests from others": "pulls_from_others",
}
PYPI_ROW = "PyPI downloads"


def endpoints(repo: str) -> dict[str, str]:
    return {
        "repository": f"repos/{repo}",
        "issues": f"repos/{repo}/issues?state=all&per_page={PAGE}",
        "pulls": f"repos/{repo}/pulls?state=all&per_page={PAGE}",
    }


def gh(path: str):
    """One GET through the gh CLI."""
    out = subprocess.run(
        ["gh", "api", path], capture_output=True, text=True, timeout=120, check=True
    )
    return json.loads(out.stdout)


def _author(item: dict, owner: str) -> str:
    user = item["user"]
    if user["login"] == owner:
        return "owner"
    return "bot" if user["type"] == "Bot" else "other"


def _row(item: dict, owner: str) -> dict:
    return {
        "number": item["number"],
        "state": item["state"],
        "created_at": item["created_at"],
        "author": _author(item, owner),
    }


def reduce(repository: dict, issues: list, pulls: list, read_at: str) -> dict:
    """The committed form of one read. `issues` is GitHub's issues list,
    which also holds every pull request (marked by a `pull_request` key)."""
    for name, page in (("issues", issues), ("pulls", pulls)):
        if len(page) >= PAGE:
            raise ValueError(
                f"{name}: a full page of {PAGE}; the count would be cut short. "
                "Add paging before this read."
            )
    if repository.get("private"):
        raise ValueError("M6 counts public counters; this repository is private")
    owner = repository["owner"]["login"]
    only_issues = [i for i in issues if "pull_request" not in i]
    if len(issues) - len(only_issues) != len(pulls):
        raise ValueError(
            f"the issues list holds {len(issues) - len(only_issues)} pull "
            f"requests, the pulls list {len(pulls)}"
        )
    read = {
        "read_at": read_at,
        "repo": repository["full_name"],
        "source": {
            k: f"GET /{v}" for k, v in endpoints(repository["full_name"]).items()
        },
        "repository": {
            k: repository[k]
            for k in ("stargazers_count", "forks_count", "subscribers_count")
        },
        "issues": sorted(
            (_row(i, owner) for i in only_issues), key=lambda r: r["number"]
        ),
        "pulls": sorted((_row(p, owner) for p in pulls), key=lambda r: r["number"]),
        "pypi": None,  # no release yet
    }
    read["counters"] = counters(read)
    return read


def counters(read: dict) -> dict:
    """The table's counts, from a read's own rows."""

    def others(rows: list) -> int:
        return sum(r["author"] == "other" for r in rows)

    return {
        "stars": read["repository"]["stargazers_count"],
        "forks": read["repository"]["forks_count"],
        "issues": len(read["issues"]),
        "issues_from_others": others(read["issues"]),
        "pulls": len(read["pulls"]),
        "pulls_from_others": others(read["pulls"]),
    }


def table_rows(read: dict) -> list[list[str]]:
    date = read["read_at"][:10]
    rows = [[date, label, str(read["counters"][key])] for label, key in ROWS.items()]
    return [*rows, [date, PYPI_ROW, NO_RELEASE]]


def manifest_lines(read: dict) -> list[str]:
    """One definition (the date) and one exact count per row; the PyPI row
    has no count, only its date."""
    date = read["read_at"][:10]
    out = []
    for d, label, shown in table_rows(read):
        near = f"| {d} | {label} | {shown} |"
        out.append(
            f'  {{near = "{near}", kind = "definition", covers = ["{d[:4]}"], '
            'reason = "the date of the read"},'
        )
        if label in ROWS:
            expr = f"J('usage/{date}')['counters']['{ROWS[label]}']"
            out.append(
                f'  {{near = "{near}", text = "{shown}", expr = "{expr}", exact = true}},'
            )
    return out


def add_rows(doc: str, read: dict) -> str:
    """The doc with the read's rows at the end of its last table, which
    must be the table under HEADING and the end of the doc. The whole table
    is laid out again, each column as wide as its longest cell."""
    lines = doc.rstrip("\n").split("\n")
    start = len(lines)
    while start and lines[start - 1].startswith("|"):
        start -= 1
    heads = [line for line in lines[:start] if line.startswith("#")]
    if len(lines) - start < 2 or not heads or heads[-1] != HEADING:
        raise ValueError(f"{DOC} must end with the table under {HEADING!r}")
    table = [[c.strip() for c in line.strip("|").split("|")] for line in lines[start:]]
    date = read["read_at"][:10]
    if any(row[0] == date for row in table):
        raise ValueError(f"{DOC} already has rows for {date}")
    table = [table[0], *table[2:], *table_rows(read)]  # the rule is redrawn
    widths = [max(3, *(len(row[k]) for row in table)) for k in range(len(table[0]))]

    def line(cells: list[str]) -> str:
        cells = [c.ljust(w) for c, w in zip(cells, widths, strict=True)]
        return "| " + " | ".join(cells) + " |"

    out = [line(table[0]), line(["-" * w for w in widths]), *map(line, table[1:])]
    return "\n".join([*lines[:start], *out]) + "\n"


def add_entries(manifest: str, read: dict) -> str:
    """The manifest with the read's entries at the end of the Counts
    section's list, which is the end of the file."""
    last = manifest.rfind("heading = ")
    if not manifest[last:].startswith(f'heading = "{HEADING}"'):
        raise ValueError(f"{MANIFEST} must end with the section {HEADING!r}")
    if f'path = "{DOC}"' not in manifest or not manifest.endswith("\n]\n"):
        raise ValueError(f"{MANIFEST} must end with that section's n = [ ... ] list")
    return manifest[: -len("]\n")] + "\n".join(manifest_lines(read)) + "\n]\n"


def main(argv: list[str], root: Path = ROOT, fetch=gh, now=None) -> int:
    if argv:
        print(__doc__)
        return 2
    read_at = (now or datetime.now(UTC)).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = root / "results" / "usage" / f"{read_at[:10]}.json"
    if out.exists():
        print(f"{out} exists: one read per date, and a committed read is not rewritten")
        return 1
    got = {name: fetch(path) for name, path in endpoints(REPO).items()}
    read = reduce(got["repository"], got["issues"], got["pulls"], read_at)
    doc = add_rows((root / DOC).read_text(), read)
    manifest = add_entries((root / MANIFEST).read_text(), read)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(read, indent=1) + "\n")
    (root / DOC).write_text(doc)
    (root / MANIFEST).write_text(manifest)
    for cells in table_rows(read):
        print(" | ".join(cells))
    print(f"wrote {out.relative_to(root)}; added the rows to {DOC} and {MANIFEST}")
    print("next: uv run python scripts/readme_numbers.py --check")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
