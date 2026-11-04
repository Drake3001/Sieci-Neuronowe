"""Selectable experiment cases, sharing one execution and reporting engine."""

from functools import partial

from ..config import build_test_groups as build_test_case1
from .test_case2 import build_test_groups as build_test_case2


TEST_CASES = {
    "test_case1": build_test_case1,
    # Configure the second case's depth here; its other comparisons stay fixed.
    "test_case2": partial(build_test_case2, hidden_layer_count=1),
}
