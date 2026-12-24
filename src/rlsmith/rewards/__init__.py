"""Reward functions: (completion, row) -> float, where 1.0 means solved.

Each constructor returns a plain function, so rewards compose with
`combine` and `gate` and a task can always use its own function instead.
"""

from rlsmith.rewards.code import extract_code, python_tests
from rlsmith.rewards.compose import combine, contains, gate, regex
from rlsmith.rewards.json import (
    extract_json,
    json_exact,
    json_fields,
    json_schema,
    json_valid,
)
from rlsmith.rewards.math import boxed_math, exact_number

__all__ = [
    "boxed_math",
    "combine",
    "contains",
    "exact_number",
    "extract_code",
    "extract_json",
    "gate",
    "json_exact",
    "json_fields",
    "json_schema",
    "json_valid",
    "python_tests",
    "regex",
]
