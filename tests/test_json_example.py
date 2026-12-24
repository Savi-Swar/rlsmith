"""The json example's generator: deterministic, solvable from the text, and
with held-out phrasings disjoint from training."""

from __future__ import annotations

import json

import jsonschema

from rlsmith import rewards as R
from rlsmith.examples import json_extract as ex


def test_rows_are_deterministic_and_sized():
    a, b = ex.rows("heldout", 50), ex.rows("heldout", 50)
    assert a == b
    assert len(ex.rows("heldout")) == 300
    assert ex.rows("train", 3)[0]["id"] == "train-0"


def test_heldout_templates_are_disjoint_from_training():
    tr = {r["template"] for r in ex.rows("train", 600)}
    he = {r["template"] for r in ex.rows("heldout", 200)}
    assert tr <= set(ex.TRAIN_TEMPLATES) and he <= set(ex.HELDOUT_TEMPLATES)
    assert not tr & he
    texts = {r["text"] for r in ex.rows("train", 3000)}
    assert not texts & {r["text"] for r in ex.rows("heldout")}


def test_every_reference_validates_and_scores_one():
    rf = R.json_fields(schema_key="schema")
    me = R.json_exact(schema_key="schema")
    for r in ex.rows("train", 300) + ex.rows("heldout", 100):
        jsonschema.validate(r["fields"], r["schema"])
        out = json.dumps(r["fields"])
        assert rf(out, r) == 1.0 and me(out, r) == 1.0


def test_string_fields_appear_in_the_text_and_absent_ones_are_null():
    for r in ex.rows("train", 400) + ex.rows("heldout", 150):
        for k, v in r["fields"].items():
            if isinstance(v, str) and k not in (
                "order_date",
                "date",
                "start_time",
                "role",
                "currency",
            ):
                assert v in r["text"], (k, v, r["text"])
        # an absent optional field adds no clause; a present one adds exactly one
        opts = {"order": ex.ORDER_OPT, "event": ex.EVENT_OPT, "contact": ex.CONTACT_OPT}
        key = {"order": "coupon", "event": "organizer", "contact": "manager"}[r["kind"]]
        v = r["fields"][key]
        stems = [
            o.split("{")[0].strip() or o.split("}")[-1].strip() for o in opts[r["kind"]]
        ]
        hits = sum(st in r["text"] for st in stems)
        assert (hits >= 1) == (v != ""), (v, r["text"])


def test_prompt_is_chat_with_schema():
    m = ex.prompt(ex.rows("train", 1)[0])
    assert m[0]["role"] == "system" and "Schema:" in m[1]["content"]


def test_schemas_are_inside_the_constrained_decoders_subset():
    from rlsmith._vendor.nanoserve.server.constrained import JsonAutomaton

    for kind, sch in ex.SCHEMAS.items():
        auto = JsonAutomaton(sch)
        ref = next(r for r in ex.rows("train", 50) if r["kind"] == kind)["fields"]
        # the decoder's canonical spacing is json.dumps' default
        assert auto.accepts(json.dumps(ref, ensure_ascii=False)), kind
        assert not auto.accepts(json.dumps(ref)[:-1]), kind


def test_a_quantity_after_x_is_written_in_digits():
    import re

    rows = ex.rows("train") + ex.rows("heldout")
    after_x = [m for r in rows for m in re.findall(r" x(\w+)", r["text"])]
    assert len(after_x) > 50
    assert all(m.isdigit() for m in after_x), sorted(set(after_x))[:5]
