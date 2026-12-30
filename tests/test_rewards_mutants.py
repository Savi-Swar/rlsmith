"""The rewards at their edges: exact return values, defaults, boundaries, and
what the code reward hands its subprocess. Written from the survivors of the
mutation sweep (docs/mutation.md)."""

from __future__ import annotations

import json
import os
import re
import sys
from types import SimpleNamespace

import pytest

from rlsmith import rewards as R
from rlsmith.rewards import code as C
from rlsmith.rewards import json as J

SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "n": {"type": "integer"}},
    "required": ["name", "n"],
    "additionalProperties": False,
}
ROW = {"fields": {"name": "Ana Kim", "n": 3}, "schema": SCHEMA}
GOOD = '{"name": "Ana Kim", "n": 3}'


def one(c, r):
    return 1.0


def zero(c, r):
    return 0.0


# -- compose -------------------------------------------------------------------------


def test_combine_needs_rewards_and_one_weight_each():
    with pytest.raises(ValueError, match="at least one reward"):
        R.combine()
    with pytest.raises(ValueError, match="one weight per reward"):
        R.combine(one, zero, weights=[1.0])
    with pytest.raises(ValueError, match="one weight per reward"):
        R.combine(one, weights=[0.5, 0.5])


def test_combine_is_a_weighted_sum_with_equal_weights_by_default():
    half = lambda c, r: "0.5"  # noqa: E731  (anything float() takes)
    assert R.combine(one)("", {}) == 1.0
    assert R.combine(one, one, zero, zero)("", {}) == 0.5
    assert R.combine(one, half, weights=(2.0, 4.0))("", {}) == 4.0
    assert R.combine(one, one, weights=[0, 0])("", {}) == 0.0  # zeros are weights too
    seen = []
    R.combine(lambda c, r: seen.append((c, r)) or 0.0)("text", {"k": 1})
    assert seen == [("text", {"k": 1})]


def test_gate_opens_at_a_first_reward_of_exactly_one():
    assert R.gate(lambda c, r: 0.999, one)("", {}) == 0.0
    assert R.gate(one, one)("", {}) == 1.0
    assert R.gate(lambda c, r: 1.5, one)("", {}) == 1.0
    assert R.gate(one, lambda c, r: 0.5)("", {}) == pytest.approx(0.1 + 0.9 * 0.5)
    assert R.gate(one, lambda c, r: 0.5, credit=0.4)("", {}) == pytest.approx(0.7)
    assert R.gate(one, zero, credit=0.4)("", {}) == 0.4


def test_regex_is_a_full_match_of_the_stripped_text_and_dot_spans_lines():
    digits = R.regex(r"\d+")
    assert digits("\n 42\t", {}) == 1.0
    assert digits("42 apples", {}) == 0.0  # the whole completion, not a prefix
    assert digits("", {}) == 0.0
    assert R.regex(r"a.b")("a\nb", {}) == 1.0  # re.S by default
    assert R.regex(r"a.b", flags=0)("a\nb", {}) == 0.0
    assert R.regex(r"abc", flags=re.I)("ABC", {}) == 1.0


def test_contains_needs_the_value_to_be_there_and_not_empty():
    has = R.contains("a")
    assert has("The Answer", {"a": "answer"}) == 1.0
    assert has("something else", {"a": "answer"}) == 0.0
    assert has("anything", {"a": ""}) == 0.0  # an empty value is in every text
    assert has("it is 12", {"a": 12}) == 1.0  # the value as text
    cased = R.contains("a", case=True)
    assert cased("The Answer", {"a": "answer"}) == 0.0
    assert cased("The answer", {"a": "answer"}) == 1.0


# -- math ----------------------------------------------------------------------------


def test_exact_number_is_one_or_zero_and_carries_its_key_in_its_name():
    rf = R.exact_number()
    assert rf.__name__ == "exact_number[answer]"
    assert R.exact_number("gold").__name__ == "exact_number[gold]"
    assert rf("The answer is 1,234.0", {"answer": "1234"}) == 1.0
    assert rf("it is 5", {"answer": "1234"}) == 0.0  # a number, the wrong one
    assert rf("no number here", {"answer": "1234"}) == 0.0
    assert rf("12", {"answer": 12}) == 1.0  # the reference as a number


def test_boxed_math_is_one_or_zero_and_carries_its_key_in_its_name():
    bm = R.boxed_math("sol")
    assert bm.__name__ == "boxed_math[sol]"
    assert R.boxed_math().__name__ == "boxed_math[answer]"
    assert bm(r"so \boxed{\frac{1}{2}}", {"sol": r"\frac12"}) == 1.0
    assert bm(r"\boxed{3}", {"sol": "4"}) == 0.0
    assert bm("nothing", {"sol": "4"}) == 0.0


# -- json: finding the value ---------------------------------------------------------


def test_extract_json_strict_is_the_whole_text_and_any_json_value():
    assert J.extract_json(" \n" + GOOD + "\n ") == {"name": "Ana Kim", "n": 3}
    assert J.extract_json("42") == 42
    assert J.extract_json("[1, 2]") == [1, 2]
    assert J.extract_json("null") is None  # null is a value, not a miss
    assert J.extract_json(GOOD + " and more") is J._MISSING
    assert J.extract_json("") is J._MISSING
    assert J.extract_json("see " + GOOD) is J._MISSING


def test_extract_json_lenient_is_the_first_object_that_parses():
    lenient = lambda t: J.extract_json(t, strict=False)  # noqa: E731
    assert lenient(GOOD + " and more") == {"name": "Ana Kim", "n": 3}  # at index 0
    assert lenient('prose {"a": 1} then {"b": 2}') == {"a": 1}
    assert lenient('{bad} {"a": 1}') == {"a": 1}
    assert lenient('{{"a": 1}') == {"a": 1}  # the very next brace
    assert lenient("the answer is 42") is J._MISSING  # only objects are searched for
    assert lenient("{never closed") is J._MISSING
    assert lenient("  [1, 2]  ") == [1, 2]  # a whole value still parses first


def test_json_valid_follows_strict():
    assert R.json_valid()(GOOD, {}) == 1.0
    assert R.json_valid()("see " + GOOD, {}) == 0.0
    assert R.json_valid(strict=False)("see " + GOOD, {}) == 1.0
    assert R.json_valid(strict=False)("nothing", {}) == 0.0


# -- json: the schema ----------------------------------------------------------------


def test_a_schema_is_a_dict_a_path_or_a_row_field(tmp_path):
    p = tmp_path / "schema.json"
    p.write_text(json.dumps(SCHEMA))
    bad = '{"name": "Ana Kim", "n": "three"}'
    for rf in (
        R.json_schema(SCHEMA),
        R.json_schema(str(p)),
        R.json_schema(p),
        R.json_schema(schema_key="schema"),
        R.json_schema({"type": "string"}, schema_key="schema"),  # the row's wins
    ):
        assert rf(GOOD, ROW) == 1.0
        assert rf(bad, ROW) == 0.0
        assert rf("not json", ROW) == 0.0
    assert R.json_schema(schema_key="path")(GOOD, {"path": str(p)}) == 1.0
    assert R.json_schema()(bad, ROW) == 1.0  # no schema: parsing is enough
    assert R.json_schema(SCHEMA)("see " + GOOD, ROW) == 0.0
    assert R.json_schema(SCHEMA, strict=False)("see " + GOOD, ROW) == 1.0
    assert J._schema_obj(None) is None and J._schema_obj(SCHEMA) is SCHEMA


def test_a_schema_that_is_not_a_schema_is_refused():
    import jsonschema

    with pytest.raises(jsonschema.SchemaError):
        R.json_schema({"type": "no-such-type"})(GOOD, ROW)


def test_one_validator_is_built_per_schema_whatever_its_key_order():
    J._validator.cache_clear()
    a = {"type": "object", "required": ["n"]}
    b = {"required": ["n"], "type": "object"}
    assert J.is_valid({"n": 1}, a) is True and J.is_valid({}, b) is False
    info = J._validator.cache_info()
    assert (info.misses, info.hits) == (1, 1)
    assert J.is_valid("anything", None) is True


# -- json: field equality ------------------------------------------------------------


def test_float_fields_compare_to_a_relative_1e_9_with_a_floor_of_one():
    assert J._equal(0.0, 1e-9) is True  # at the line
    assert J._equal(0.0, 1.5e-9) is False
    assert J._equal(1.0, 1.0) is True
    assert J._equal(2.5, 2.6) is False
    assert J._equal(1e6, 1e6 + 1e-4) is True  # relative: 1e-9 of a million is 1e-3
    assert J._equal(1e6, 1e6 + 1e-2) is False
    assert J._equal(-1e6, -1e6 - 1e-4) is True  # by magnitude, either side
    assert J._equal(-1e6 - 1e-4, -1e6) is True


def test_only_null_equals_null_and_kinds_do_not_mix():
    assert J._equal(None, None) is True
    for other in (0, 0.0, "", [], {}, False):
        assert J._equal(None, other) is False
        assert J._equal(other, None) is False
    assert J._equal("1", 1) is False and J._equal([1], {"a": 1}) is False
    assert J._equal(True, True) is True and J._equal(True, False) is False
    assert J._equal(1, True) is False and J._equal(False, 0) is False


def test_lists_and_objects_need_the_same_shape():
    assert J._equal([1, "a b"], [1, "a  b"]) is True
    assert J._equal([1, 2], [1, 2, 3]) is False
    assert J._equal([1, 2, 3], [1, 2]) is False
    assert J._equal([1, 2], [1, 3]) is False
    assert J._equal({"a": 1, "b": [2]}, {"b": [2], "a": 1}) is True
    assert J._equal({"a": 1}, {"a": 1, "b": 2}) is False
    assert J._equal({"a": 1, "b": 2}, {"a": 1}) is False
    assert J._equal({"a": 1}, {"a": 2}) is False
    assert J._equal({"a": 1}, {"b": 1}) is False


def test_field_accuracy_is_the_share_of_reference_fields_matched():
    ref = {"name": "Ana Kim", "n": 3, "city": None, "tags": ["a"]}
    assert J.field_accuracy(dict(ref), ref) == 1.0
    assert J.field_accuracy({"name": "Ana  Kim", "n": 4, "tags": ["a"]}, ref) == 0.5
    assert J.field_accuracy({"extra": 1}, ref) == 0.0
    assert J.field_accuracy({"name": "Ana Kim"}, {}) == 0.0  # nothing to match
    for not_an_object in ([ref], "text", 3, None):
        assert J.field_accuracy(not_an_object, ref) == 0.0
    assert J.field_accuracy([], {}) == 0.0


# -- json: the rewards ---------------------------------------------------------------


def test_json_fields_is_credit_for_validity_plus_the_rest_for_fields():
    rf = R.json_fields(schema=SCHEMA)
    assert rf(GOOD, ROW) == 1.0
    assert rf('{"name": "Ana Kim", "n": 4}', ROW) == pytest.approx(0.1 + 0.9 * 0.5)
    assert rf('{"name": "x", "n": 4}', ROW) == pytest.approx(0.1)  # valid, no field
    # every field right but not valid under the schema: no credit for validity
    assert rf('{"name": "Ana Kim", "n": 3, "more": 1}', ROW) == pytest.approx(0.9)
    assert rf('{"name": "Ana Kim"}', ROW) == pytest.approx(0.45)
    assert rf("not json", ROW) == 0.0
    assert rf("[1]", ROW) == 0.0  # parses, not valid, and has no fields
    custom = R.json_fields(key="gold", schema_key="schema", credit=0.4)
    row = {"gold": ROW["fields"], "schema": SCHEMA}
    assert custom('{"name": "Ana Kim", "n": 4}', row) == pytest.approx(0.4 + 0.6 * 0.5)
    assert R.json_fields()("[1]", ROW) == pytest.approx(0.1)  # no schema: parsing
    assert R.json_fields()("see " + GOOD, ROW) == 0.0
    assert R.json_fields(strict=False)("see " + GOOD, ROW) == 1.0


def test_json_exact_is_one_only_when_valid_and_every_field_matches():
    em = R.json_exact(schema=SCHEMA)
    assert em(GOOD, ROW) == 1.0
    assert em('{"name": "Ana Kim", "n": 4}', ROW) == 0.0
    assert em('{"name": "x", "n": 4}', ROW) == 0.0  # valid, every field wrong
    assert em('{"name": "Ana Kim", "n": 3, "more": 1}', ROW) == 0.0  # not valid
    assert em("not json", ROW) == 0.0
    assert (
        R.json_exact(key="gold", schema_key="s")(
            GOOD, {"gold": ROW["fields"], "s": SCHEMA}
        )
        == 1.0
    )
    assert R.json_exact()("see " + GOOD, ROW) == 0.0
    assert R.json_exact(strict=False)("see " + GOOD, ROW) == 1.0
    # one wrong field is under the line, however many fields there are
    many = {f"k{i}": i for i in range(300)}
    almost = dict(many, k7=-1)
    row = {"fields": many}
    assert R.json_exact()(json.dumps(many), row) == 1.0
    assert R.json_exact()(json.dumps(almost), row) == 0.0


# -- code: the subprocess ------------------------------------------------------------


def test_extract_code_is_the_last_fence_or_everything():
    assert R.extract_code("no fence here") == "no fence here"
    two = "```python\nfirst = 1\n```\ntext\n```py\nsecond = 2\n```\n"
    assert R.extract_code(two) == "second = 2\n"
    assert R.extract_code("```\nplain = 3\n```") == "plain = 3\n"


@pytest.fixture
def faked(monkeypatch):
    """run_tests with the child replaced: records what it would have been
    given and returns scripted output. The marker is fixed at 32 hex digits
    made from the length asked for."""
    calls, limits = [], []
    out = SimpleNamespace(stdout="", raises=None)

    def token_hex(n):
        return "ab" * n

    def run(cmd, **kw):
        calls.append((cmd, kw, os.path.isdir(kw["cwd"])))
        if out.raises:
            raise out.raises
        return SimpleNamespace(stdout=out.stdout)

    def fake_limits(memory_mb, cpu_s):
        limits.append((memory_mb, cpu_s))
        return None

    monkeypatch.setattr(C.secrets, "token_hex", token_hex)
    monkeypatch.setattr(C.subprocess, "run", run)
    monkeypatch.setattr(C, "_limits", fake_limits)
    out.calls, out.limits = calls, limits
    out.nonce = "__rlsmith_" + "ab" * 16 + "__"
    return out


def test_run_tests_starts_an_isolated_child_with_the_payload(faked, monkeypatch):
    monkeypatch.setenv("PATH", "/some/bin")
    monkeypatch.setenv("SECRET_TOKEN", "do-not-pass")
    faked.stdout = "\n" + faked.nonce + '{"loaded": true, "passed": 2}\n'
    assert C.run_tests("code", ("t1", "t2"), setup="s") == (2, True)
    ((cmd, kw, cwd_was_there),) = faked.calls
    assert cmd == [sys.executable, "-I", "-c", C._HARNESS]
    assert json.loads(kw["input"]) == ["code", "s", ["t1", "t2"], faked.nonce]
    assert len(faked.nonce) == len("__rlsmith_") + 32 + 2
    assert kw["env"] == {"PATH": "/some/bin", "PYTHONHASHSEED": "0"}
    assert (kw["timeout"], kw["text"], kw["capture_output"]) == (5.0, True, True)
    assert os.path.basename(kw["cwd"]).startswith("rlsmith-code-")
    assert cwd_was_there and not os.path.exists(kw["cwd"])  # made, then removed
    assert kw["preexec_fn"] is None  # what the stand-in for _limits returned
    assert faked.limits == [(1024, 6)]  # CPU seconds: the timeout, plus one


def test_run_tests_sets_the_cpu_limit_from_the_timeout(faked):
    faked.stdout = "\n" + faked.nonce + '{"loaded": true, "passed": 0}\n'
    C.run_tests("c", ["t"], timeout=0.2, memory_mb=64)
    C.run_tests("c", ["t"], timeout=2.9)
    assert faked.limits == [(64, 1), (1024, 3)]
    assert [kw["timeout"] for _, kw, _ in faked.calls] == [0.2, 2.9]
    assert json.loads(faked.calls[0][1]["input"])[1] == ""  # no setup by default


def test_run_tests_without_path_passes_an_empty_one(faked, monkeypatch):
    monkeypatch.delenv("PATH")
    C.run_tests("c", ["t"])
    assert faked.calls[0][1]["env"] == {"PATH": "", "PYTHONHASHSEED": "0"}


def test_run_tests_reads_only_the_last_marked_line(faked):
    n = faked.nonce
    cases = {
        "": (0, False),  # no result line
        '{"loaded": true, "passed": 1}\n': (0, False),  # no marker
        "\n" + n + "not json\n": (0, False),
        "\n" + n + '{"loaded": false, "passed": 0}\n': (0, False),
        "\n" + n + '{"loaded": true, "passed": 0}\n': (0, True),
        "\n" + n + '{"loaded": true, "passed": 1}\n': (1, True),
        "\n" + n + '{"loaded": true, "passed": 9}\n': (3, True),  # capped at the tests
        # two marked lines: the last one counts
        "\n" + n + '{"loaded": true, "passed": 3}\n'
        "\n" + n + '{"loaded": true, "passed": 1}\n': (1, True),
        "noise\n" + n + '{"loaded": 1, "passed": "2"}\n': (2, True),
    }
    for stdout, want in cases.items():
        faked.stdout = stdout
        got = C.run_tests("c", ["a", "b", "c"])
        assert got == want and type(got[1]) is bool, stdout


def test_a_timeout_is_zero_passed_and_not_loaded(faked):
    faked.raises = C.subprocess.TimeoutExpired("python", 5.0)
    got = C.run_tests("c", ["a"])
    assert got == (0, False) and got[1] is False


def test_the_limits_are_cpu_seconds_and_on_linux_address_space(monkeypatch):
    import resource

    calls = []
    monkeypatch.setattr(
        resource, "setrlimit", lambda what, lim: calls.append((what, lim))
    )
    apply = C._limits(64, 7)
    assert calls == []  # nothing until the child calls it
    with monkeypatch.context() as m:
        m.setattr(sys, "platform", "linux")
        apply()
    assert calls == [
        (resource.RLIMIT_CPU, (7, 7)),
        (resource.RLIMIT_AS, (64 * 1024 * 1024, 64 * 1024 * 1024)),
    ]
    calls.clear()
    with monkeypatch.context() as m:
        m.setattr(sys, "platform", "darwin")
        apply()
    assert calls == [(resource.RLIMIT_CPU, (7, 7))]


def test_a_real_child_gets_the_limits_and_an_empty_environment(monkeypatch):
    monkeypatch.setenv("RLSMITH_TEST_SECRET", "do-not-pass")
    code = (
        "import os, resource\n"
        "ENV = sorted(os.environ)\n"
        "CPU = resource.getrlimit(resource.RLIMIT_CPU)\n"
        "CWD = os.path.basename(os.getcwd())\n"
    )
    tests = [
        "assert 'RLSMITH_TEST_SECRET' not in ENV",
        "assert 'PYTHONHASHSEED' in ENV and os.environ['PYTHONHASHSEED'] == '0'",
        "assert CPU == (3, 3), CPU",
        "assert CWD.startswith('rlsmith-code-'), CWD",
        "assert os.listdir('.') == []",
    ]
    assert C.run_tests(code, tests, timeout=2.0) == (5, True)


# -- code: the reward ----------------------------------------------------------------


@pytest.fixture
def counted(monkeypatch):
    """python_tests with run_tests replaced by a recorder."""
    box = SimpleNamespace(calls=[], passed=0)

    def run_tests(code, tests, setup="", timeout=None, memory_mb=None):
        box.calls.append((code, tests, setup, timeout, memory_mb))
        return box.passed, True

    monkeypatch.setattr(C, "run_tests", run_tests)
    return box


def test_python_tests_hands_on_the_code_the_tests_and_its_settings(counted):
    row = {"test_list": ("t1", "t2", "t3"), "pre": "import math", "other": ["x"]}
    counted.passed = 2
    assert R.python_tests()("```python\ncode\n```", row) == pytest.approx(2 / 3)
    assert counted.calls[-1] == ("code\n", ["t1", "t2", "t3"], "", 5.0, 1024)
    rf = R.python_tests("other", setup_key="pre", timeout=1.5, memory_mb=256)
    counted.passed = 1
    assert rf("plain", row) == 1.0
    assert counted.calls[-1] == ("plain", ["x"], "import math", 1.5, 256)
    # a row without the setup field: empty setup
    R.python_tests(setup_key="missing")("plain", row)
    assert counted.calls[-1][2] == ""


def test_python_tests_all_or_nothing_and_no_tests(counted):
    row = {"test_list": ["t1", "t2"]}
    strict = R.python_tests(all_or_nothing=True)
    for passed, want_strict, want in ((0, 0.0, 0.0), (1, 0.0, 0.5), (2, 1.0, 1.0)):
        counted.passed = passed
        assert strict("c", row) == want_strict
        assert R.python_tests()("c", row) == want
    with pytest.raises(ValueError, match="row has no tests under 'test_list'"):
        R.python_tests()("c", {"test_list": []})
    assert len(counted.calls) == 6  # the empty row never reached the child
