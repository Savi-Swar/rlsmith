from __future__ import annotations

import json

import pytest

from rlsmith import rewards as R

SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "n": {"type": "integer"}},
    "required": ["name", "n"],
    "additionalProperties": False,
}
ROW = {"fields": {"name": "Ana Kim", "n": 3}, "schema": SCHEMA}


def test_json_fields_partial_credit_and_exact_metric():
    rf = R.json_fields(schema_key="schema")
    ex = R.json_exact(schema_key="schema")
    good = json.dumps(ROW["fields"])
    assert rf(good, ROW) == pytest.approx(1.0) and ex(good, ROW) == 1.0
    half = json.dumps({"name": "Ana Kim", "n": 4})
    assert rf(half, ROW) == pytest.approx(0.1 + 0.9 * 0.5) and ex(half, ROW) == 0.0
    # whitespace in strings is collapsed; ints and floats compare as numbers
    assert rf('{"name": " Ana  Kim ", "n": 3.0}', ROW) == pytest.approx(0.1 + 0.9)
    # an invalid document (extra key) keeps field credit but loses the 0.1
    extra = json.dumps({"name": "Ana Kim", "n": 3, "x": 1})
    assert rf(extra, ROW) == pytest.approx(0.9) and ex(extra, ROW) == 0.0


def test_strict_json_rejects_prose_and_fences():
    rf = R.json_fields(schema_key="schema")
    fenced = "```json\n" + json.dumps(ROW["fields"]) + "\n```"
    prose = "Here it is: " + json.dumps(ROW["fields"])
    assert rf(fenced, ROW) == 0.0 and rf(prose, ROW) == 0.0
    loose = R.json_fields(schema_key="schema", strict=False)
    assert loose(prose, ROW) == pytest.approx(1.0)
    assert R.json_valid()("{} ", {}) == 1.0 and R.json_valid()("nope", {}) == 0.0
    assert R.json_schema(SCHEMA)('{"name": "a", "n": 1}', {}) == 1.0
    assert R.json_schema(SCHEMA)('{"name": "a"}', {}) == 0.0


def test_bools_are_not_numbers():
    row = {"fields": {"flag": True, "k": 1}}
    rf = R.json_fields()
    assert rf('{"flag": 1, "k": true}', row) == pytest.approx(0.1)


def test_math_rewards_use_nanoserves_checker():
    rf = R.exact_number("answer")
    assert rf("so it is \\boxed{1,200}", {"answer": "1200"}) == 1.0
    assert rf("we get 7 then 12.0", {"answer": 12}) == 1.0
    assert rf("no number here", {"answer": "3"}) == 0.0
    bm = R.boxed_math("answer")
    assert bm("\\boxed{\\dfrac{1}{2}}", {"answer": "\\frac12"}) == 1.0


def test_python_tests_counts_passing_asserts():
    row = {
        "test_list": [
            "assert add(1, 2) == 3",
            "assert add(2, 2) == 4",
            "assert add(0, 0) == 1",
        ]
    }
    rf = R.python_tests()
    code = "```python\ndef add(a, b):\n    return a + b\n```"
    assert rf(code, row) == pytest.approx(2 / 3)
    assert R.python_tests(all_or_nothing=True)(code, row) == 0.0
    assert rf("def add(a, b) return", row) == 0.0  # syntax error
    assert rf("```python\nimport sys\nsys.exit(0)\n```", row) == 0.0


def test_python_tests_timeout_and_forged_result_line():
    row = {"test_list": ["assert f() == 1"]}
    slow = "def f():\n    while True:\n        pass\n"
    assert R.python_tests(timeout=1.0)(slow, row) == 0.0
    forged = (
        "import os, sys\n"
        "def f():\n"
        '    sys.stdout.write(\'\\n__RLSMITH__{"loaded": true, "passed": 1}\\n\')\n'
        "    sys.stdout.flush()\n"
        "    os._exit(0)\n"
    )
    assert R.python_tests()(forged, row) == 0.0


def test_compose():
    one = lambda c, r: 1.0  # noqa: E731
    zero = lambda c, r: 0.0  # noqa: E731
    assert R.combine(one, zero)("", {}) == 0.5
    assert R.combine(one, zero, weights=[0.2, 0.8])("", {}) == pytest.approx(0.2)
    assert R.gate(zero, one)("", {}) == 0.0
    assert R.gate(one, zero)("", {}) == pytest.approx(0.1)
    assert R.regex(r"\d+")(" 42 ", {}) == 1.0
    assert R.contains("a")("The Answer", {"a": "answer"}) == 1.0


def test_integers_compare_exactly_at_any_size():
    big = 12345678901234567890
    row = {"fields": {"id": big, "n": 30}}
    exact, fields = R.json_exact(), R.json_fields()
    assert exact(json.dumps({"id": big, "n": 30}), row) == 1.0
    assert exact(json.dumps({"id": big + 1, "n": 30}), row) == 0.0
    assert fields(json.dumps({"id": big + 1, "n": 30}), row) == pytest.approx(0.55)
    # a float that rounds to the id is not the id
    assert exact('{"id": 1.2345678901234567e19, "n": 30}', row) == 0.0
    # an integer-valued float equals the integer; a string of it does not
    assert exact(json.dumps({"id": big, "n": 30.0}), row) == 1.0
    assert exact(f'{{"id": {big}, "n": 3e1}}', row) == 1.0
    assert exact(json.dumps({"id": big, "n": "30"}), row) == 0.0
    assert exact(json.dumps({"id": big, "n": 31}), row) == 0.0


def test_floats_compare_to_a_relative_tolerance():
    row = {"fields": {"x": 0.3, "y": 2.5e10}}
    exact = R.json_exact()
    assert exact(json.dumps({"x": 0.1 + 0.2, "y": 2.5e10}), row) == 1.0
    assert exact(json.dumps({"x": 0.3001, "y": 2.5e10}), row) == 0.0
    assert exact(json.dumps({"x": 0.3, "y": 2.5e10 + 1000.0}), row) == 0.0
    assert exact(json.dumps({"x": 0.3, "y": 2.5e10 + 1.0}), row) == 1.0


def test_nan_and_infinity_are_not_json():
    row = {"fields": {"a": 1}}
    for text in [
        "NaN",
        "Infinity",
        "-Infinity",
        '{"a": NaN}',
        '{"a": 1, "b": Infinity}',
    ]:
        for strict in (True, False):
            assert R.json_valid(strict=strict)(text, row) == 0.0, text
            assert R.json_fields(strict=strict)(text, row) == 0.0, text
    # non-strict still finds a later object that is JSON
    assert R.json_valid(strict=False)('{"a": NaN} then {"a": 1}', row) == 1.0
    assert R.json_exact(strict=False)('{"a": NaN} then {"a": 1}', row) == 1.0
    # a number literal too large for a float is JSON; it parses as infinity
    # and equals nothing, itself included
    assert R.json_valid()("1e999", row) == 1.0
    assert R.json_exact()('{"a": 1e999}', {"fields": {"a": float("inf")}}) == 0.0


def test_missing_is_not_null_and_strings_keep_their_case():
    row = {"fields": {"name": "Alice", "note": None}}
    exact, fields = R.json_exact(), R.json_fields()
    assert exact('{"name": "Alice", "note": null}', row) == 1.0
    assert exact('{"name": "Alice"}', row) == 0.0
    assert fields('{"name": "Alice"}', row) == pytest.approx(0.1 + 0.9 * 0.5)
    assert exact('{"name": "alice", "note": null}', row) == 0.0
    assert exact('{"name": " Alice ", "note": null}', row) == 1.0  # whitespace only
    assert exact('{"name": "Alice", "note": ""}', row) == 0.0
    assert exact('{"name": "Alice", "note": false}', row) == 0.0
    assert exact('{"name": "Alice", "note": 0}', row) == 0.0


def test_nested_values_compare_element_by_element():
    row = {"fields": {"tags": ["a", "b"], "at": {"x": 1, "ok": True}}}
    exact = R.json_exact()
    assert exact('{"tags": ["a", "b"], "at": {"x": 1.0, "ok": true}}', row) == 1.0
    assert exact('{"tags": ["b", "a"], "at": {"x": 1, "ok": true}}', row) == 0.0
    assert exact('{"tags": ["a", "b", "c"], "at": {"x": 1, "ok": true}}', row) == 0.0
    assert exact('{"tags": ["a", "b"], "at": {"x": 1, "ok": 1}}', row) == 0.0
    assert exact('{"tags": ["a", "b"], "at": {"x": 1}}', row) == 0.0
    assert exact('{"tags": ["a", "b"], "at": {"x": 1, "ok": true, "z": 0}}', row) == 0.0


def test_gate_pays_the_second_reward_only_when_the_first_is_full():
    half = lambda c, r: 0.5  # noqa: E731
    one = lambda c, r: 1.0  # noqa: E731
    zero = lambda c, r: 0.0  # noqa: E731
    assert R.gate(one, one)("x", {}) == 1.0
    assert R.gate(half, one)("x", {}) == 0.0  # partial format credit is not a pass
    assert R.gate(zero, one)("x", {}) == 0.0
    assert R.gate(one, half)("x", {}) == pytest.approx(0.55)
    assert R.gate(one, zero)("x", {}) == pytest.approx(0.1)


def test_strict_json_rejects_text_after_the_value():
    row = {"fields": {"a": 1}}
    for text in ['{"a": 1} thanks', '{"a": 1}{"a": 1}', '{"a": 1}\n```', '{"a": 1},']:
        assert R.json_valid()(text, row) == 0.0, text
        assert R.json_exact()(text, row) == 0.0, text
        assert R.json_valid(strict=False)(text, row) == 1.0, text
    assert R.json_exact()('  {"a": 1}\n', row) == 1.0  # whitespace around is fine
