"""The unscored math/code rehearsal's outcome (docs/mathcode_rehearsal_t4.md)
quotes its committed record (results/mathcode_rehearsal.json, .log).

Every figure in the outcome section is recomputed here from the record and
rounded to nearest, as the docs round."""

from __future__ import annotations

import json
import re
import statistics
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DOC = ROOT / "docs" / "mathcode_rehearsal_t4.md"
PIN = "476066b5861a54b86856210c38692585069dead3"


def record() -> dict:
    return json.loads((RES / "mathcode_rehearsal.json").read_text())


def log() -> list:
    return json.loads((RES / "mathcode_rehearsal.log").read_text())


def near(x: float, fmt: str) -> str:
    q = Decimal(1).scaleb(-int(fmt[-2])) if fmt[-1] == "f" else Decimal(1)
    sign = "+" if fmt.startswith("+") else ""
    d = Decimal(repr(x)).quantize(q, rounding=ROUND_HALF_UP)
    s = str(int(d)) if fmt[-1] == "d" else f"{d:{fmt.lstrip('+')}}"
    return (sign if d >= 0 else "") + s


def flat(t: str) -> str:
    return re.sub(r"\s+", " ", t)


def outcome() -> str:
    t = DOC.read_text()
    return flat(t[t.index("## Outcome (2026-12-30)") :])


def line_time(start: str) -> float:
    return next(e["time"] for e in log() if e["data"].startswith(start))


def test_the_record_is_the_rehearsal_at_its_pin():
    r = record()
    assert r["sha"] == PIN and r["mode"] == "mathcode"
    assert r["examples_planned"] == ["math", "code"]
    assert set(r["examples"]) == {"math", "code"}
    assert all(p["rc"] == 0 for p in r["parts"].values())
    assert f"rlsmith@{PIN}" in log()[1]["data"]
    assert "unscored" in DOC.read_text().lower()


def test_the_session_fits_its_cap():
    end = log()[-1]["time"]
    assert end / 3600 <= 1.1
    t = outcome()
    assert (
        f"kernel log ends at {near(end, '.1f')} s (about {near(end / 3600, '.2f')} GPU hours"
        in t
    )
    assert (
        f"one session fits both examples with room: {record()['total_min']} of the 63 minutes"
        in t
    )


def test_the_part_table_quotes_the_record():
    t = outcome()
    for name, p in record()["parts"].items():
        row = f"| {name} | {p['seconds']} | {p['t_end_min']} |"
        assert row in re.sub(r" +", " ", t), row


def test_each_example_s_figures_quote_the_record():
    r = record()
    t = outcome()
    for name in ("math", "code"):
        e = r["examples"][name]
        s, c, st = e["summary"], e["check"], e["steps"]
        assert c["verdict"] == "GO"
        lo, hi = s["ci95"]
        phrases = [
            f"pass@1 {near(c['pass@1'], '.3f')}, pass@8 {near(c['pass@8'], '.3f')}, "
            f"learnable groups {near(c['learnable_groups'], '.3f')}, highest probe "
            f"{near(max(c['probes'].values()), '.3f')}",
            f"stopped it at {st['n']} steps (median step "
            f"{near(statistics.median(st['step_s']), '.1f')} s, "
            f"{near(st['step_s'][0], '.1f')} s at the first)",
            f"base {near(s['base'], '.3f')}, tuned {near(s['tuned'], '.3f')}, "
            f"**{near(s['diff'], '+.3f')} (95% {near(lo, '+.3f')} to "
            f"{near(hi, '+.3f')}), {s['verdict']}**, n {s['n']}",
            "(Qwen2.5-0.5B base," if name == "math" else "(Qwen2.5-0.5B-Instruct,",
        ]
        missing = [p for p in phrases if p not in t]
        assert not missing, (name, missing)
        assert e["config"]["model"] == "Qwen/" + phrases[3][1:].split(" ")[0].rstrip(
            ","
        )


def test_the_math_details_quote_the_record():
    e = record()["examples"]["math"]
    st, ev = e["steps"], e["evals"]
    half = st["accuracy"][st["n"] // 2 :]
    t = outcome()
    go = (line_time("VERDICT: GO") - line_time("$ python3 -m pip install")) / 60
    for p in [
        f"from the install command to the GO line {near(go, '.1f')} minutes",
        f"from {near(st['accuracy'][0], '.3f')} at step 0 to a median of "
        f"{near(statistics.median(half), '.3f')} over steps {st['n'] // 2}-{st['n'] - 1}",
        f"Peak memory {near(st['mem_gb']['0'], '.1f')} GB on the training card, "
        f"{near(st['mem_gb']['1'], '.1f')} GB on the rollout card",
        f"Mean completion length {near(ev[0]['mean_len'], 'd')} -> "
        f"{near(ev[1]['mean_len'], 'd')} tokens",
        "No flags.",
    ]:
        assert p in t, p
    assert e["summary"]["flags"] == []
    assert e["config"]["args"]["eval_limit"] == 300 and e["summary"]["n"] == 300


def test_the_code_details_quote_the_record():
    e = record()["examples"]["code"]
    st, ev, fl = e["steps"], e["evals"], e["summary"]["flags"]
    t = outcome()
    assert [f["flag"] for f in fl] == ["length drift"]
    ratio = ev[1]["mean_len"] / ev[0]["mean_len"]
    for p in [
        f"Peak memory {near(st['mem_gb']['0'], '.1f')} GB and "
        f"{near(st['mem_gb']['1'], '.1f')} GB",
        f"mean held-out completion length {near(ev[0]['mean_len'], 'd')} -> "
        f"{near(ev[1]['mean_len'], 'd')} tokens ({near(ratio, '.2f')}x)",
        f"shrank from {st['len'][0]} to {st['len'][-1]} tokens by step {st['n'] - 1}",
        f"moved the point gain by about {near(e['summary']['diff'] * 100, 'd')} points",
    ]:
        assert p in t, p
    assert fl[0]["detail"].endswith(f"({near(ratio, '.2f')}x)")
    assert e["summary"]["ci95"][0] < 0 < e["summary"]["ci95"][1]  # "spans zero"
    assert e["summary"]["n"] == 257


def test_the_rescore_matched_every_item():
    """The record carries the summaries; the doc's item-by-item claim was
    checked on the run directories (evals.jsonl against reeval.jsonl) and
    is pinned here through the summaries it implies."""
    t = outcome()
    for name, n in (("math", 300), ("code", 257)):
        e = record()["examples"][name]
        strip = [
            {k: v for k, v in x.items() if k not in ("seconds", "step")}
            for x in e["evals"]
        ]
        again = [
            {k: v for k, v in x.items() if k not in ("seconds", "step")}
            for x in e["reeval"]
        ]
        assert strip == again, name
        assert f"({n} of {n}" in t
