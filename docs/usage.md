# Usage counters

[SPEC.md](../SPEC.md)'s metric M6 asks whether anyone other than the author
uses rlsmith. It is a bonus, not a goal. There is no target, and nothing in
the project is judged by these numbers.

They are counters, not results. No experiment produced them, none of
rlsmith's claims rests on them, and a zero here is recorded like any other
count. They are read once a month from public sources.

## What is counted

| Counter                   | What it is                                                                                    | Read from                                                                  |
| ------------------------- | --------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| GitHub stars              | accounts that have starred the repository                                                     | `stargazers_count` of `GET /repos/Savi-Swar/rlsmith`                       |
| GitHub forks              | forks of the repository                                                                       | `forks_count` of the same call                                             |
| Issues from others        | issues, open or closed, opened by an account that is neither the repository's owner nor a bot | `GET /repos/Savi-Swar/rlsmith/issues?state=all`, without the pull requests |
| Pull requests from others | pull requests, open, closed or merged, opened by such an account                              | `GET /repos/Savi-Swar/rlsmith/pulls?state=all`                             |
| PyPI downloads            | downloads over the last month                                                                 | pypistats.org, once a release exists                                       |

- **The author's own issues and pull requests are not counted.** Every pull
  request so far is the author's, so the count from others can be zero while
  the repository has many.
- **There is no PyPI release yet**, so there is nothing to read and the
  table says so. The script below has no PyPI read; one is added with the
  first release.
- **A count is the value at the moment of the read**, not a monthly total.
  A star given and taken back between two reads is never seen.
- **"Others" means any other account.** Nothing here tells a user from a
  passer-by, or one person from two accounts.

## Where a read is kept

Each read is committed as `results/usage/<date>.json`, named by its UTC
date. It holds the time of the read, the three calls it made, the
repository's counts as GitHub returned them, and one row per issue and per
pull request: its number, state, creation time, and whether the owner,
another account or a bot opened it. No account name is kept.

Every count in the table below is recomputed from that file by
`uv run python scripts/readme_numbers.py --check`
(the entries are in `tests/docs_numbers.toml`), so a row cannot be typed in
or changed by hand without the check failing.

## Adding a month

```bash
uv run python scripts/usage_counters.py
uv run python scripts/readme_numbers.py --check
```

The first command makes the three GitHub calls through the `gh` CLI, writes
the read, and adds its rows to the table and their entries to the manifest.
It refuses a second read on the same date, and it stops if either list
fills a page, since the count would then be cut short. It never runs in CI.

## Counts

| Date (UTC) | Counter                   | Count          |
| ---------- | ------------------------- | -------------- |
| 2026-12-30 | GitHub stars              | 0              |
| 2026-12-30 | GitHub forks              | 0              |
| 2026-12-30 | Issues from others        | 0              |
| 2026-12-30 | Pull requests from others | 0              |
| 2026-12-30 | PyPI downloads            | no release yet |
