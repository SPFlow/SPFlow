"""Tests of the combination rules against the reference values of the research code.

The fixture stores node outputs, that is rule outputs after the clip to ``[0, 1]`` that a circuit node
applies. The rules themselves do not clip, so every comparison clamps the rule output first.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from torch import Tensor

from spflow.zoo.mc.combination import (
    SumNodeContext,
    WeightedArithmeticMean,
    am_k_coefficients,
    am_sqrtw_coefficients,
)
from tests.zoo.mc.mc_test_utils import (
    PRODUCT_RULE_KEYS,
    SUM_RULE_KEYS,
    assert_pvalues_close,
    load_fixture,
    nan_tensor,
    product_rule,
    sum_rule,
)

pytestmark = [pytest.mark.numerical]

FIXTURE = load_fixture()
PRODUCT_CASES = FIXTURE["product_rules"]["cases"]
ZERO_CASES = FIXTURE["product_rules_zero"]["cases"]
NAN_CASE = FIXTURE["product_rules_nan"]
SUM_CASES = FIXTURE["sum_rules"]["cases"]

RTOL = 1e-9
RTOL_GRID = 1e-8
RTOL_COEFFICIENTS = 1e-12
MASKED_SLOT_VALUES = (0.0, 0.5, 1.0, float("nan"), float("inf"))


def _rtol(key: str) -> float:
    """Return the tolerance of the comparison with the reference values for a product rule."""
    return RTOL_GRID if key == "HMean_grid" else RTOL


def _num_children_id(case: dict[str, Any]) -> str:
    """Name a product-rule case of the fixture by its fan-in."""
    return f"k={case['k']}"


def _weights_id(case: dict[str, Any]) -> str:
    """Name a sum-rule case of the fixture by its weights."""
    return "w=" + "_".join(str(weight) for weight in case["weights"])


def _am_minw_coefficients(weights: Tensor, context: SumNodeContext) -> tuple[Tensor, Tensor]:
    """Coefficients of the user-defined example of the fixture: ``a = w`` and ``c = 1 / min(w)`` (valid)."""
    return weights, 1.0 / weights.amin(-1)


COEFFICIENT_FUNCTIONS = {
    "AM_k": am_k_coefficients,
    "AM_sqrtW": am_sqrtw_coefficients,
    "custom_example_AM_minW": _am_minw_coefficients,
}


def test_fixture_has_the_expected_product_cases():
    assert [case["k"] for case in PRODUCT_CASES] == [1, 2, 3, 4, 5, 8, 16, 30]
    assert [case["k"] for case in ZERO_CASES] == [2, 3, 5]
    for case in [*PRODUCT_CASES, *ZERO_CASES, NAN_CASE]:
        assert set(case["expected"]) == set(PRODUCT_RULE_KEYS)


@pytest.mark.parametrize("key", PRODUCT_RULE_KEYS)
@pytest.mark.parametrize("case", PRODUCT_CASES, ids=_num_children_id)
def test_product_rule_matches_fixture_for_complete_rows(case, key):
    p = nan_tensor(case["p"])
    assert p.shape[-1] == case["k"]

    actual = product_rule(key).combine(p).clamp(0.0, 1.0)

    assert_pvalues_close(actual, case["expected"][key], rtol=_rtol(key), exact_zero_one=True)


@pytest.mark.parametrize("key", PRODUCT_RULE_KEYS)
@pytest.mark.parametrize("case", ZERO_CASES, ids=_num_children_id)
def test_product_rule_matches_fixture_for_exact_zero_input(case, key):
    p = nan_tensor(case["p"])
    assert bool((p == 0.0).any(-1).all())

    actual = product_rule(key).combine(p).clamp(0.0, 1.0)

    assert_pvalues_close(actual, case["expected"][key], rtol=_rtol(key), exact_zero_one=True)


@pytest.mark.parametrize("key", ["Bonferroni", "Simes", "HMean_star", "HMean_grid"])
@pytest.mark.parametrize("case", ZERO_CASES, ids=_num_children_id)
def test_selection_rules_return_exact_zero_for_exact_zero_input(case, key):
    actual = product_rule(key).combine(nan_tensor(case["p"]))

    assert torch.equal(actual, torch.zeros_like(actual))


@pytest.mark.parametrize("key", PRODUCT_RULE_KEYS)
def test_product_rule_matches_fixture_with_missing_children(key):
    p = nan_tensor(NAN_CASE["p"])
    observed = ~torch.isnan(p)
    assert p.shape[-1] == NAN_CASE["k"]
    assert observed.sum(-1).tolist() == NAN_CASE["k_obs"]

    actual = product_rule(key).combine(p, observed=observed)

    assert actual.shape == p.shape[:-1]
    assert_pvalues_close(
        actual.clamp(0.0, 1.0), NAN_CASE["expected"][key], rtol=_rtol(key), exact_zero_one=True
    )


@pytest.mark.parametrize("value", MASKED_SLOT_VALUES)
@pytest.mark.parametrize("key", PRODUCT_RULE_KEYS)
def test_product_rule_ignores_values_at_missing_children(key, value):
    p = nan_tensor(NAN_CASE["p"])
    observed = ~torch.isnan(p)
    rule = product_rule(key)
    reference = rule.combine(p, observed=observed)

    actual = rule.combine(torch.where(observed, p, value), observed=observed)

    # The same observed values go through the same operations, so the results are identical.
    assert torch.equal(actual, reference)
    assert_pvalues_close(
        actual.clamp(0.0, 1.0), NAN_CASE["expected"][key], rtol=_rtol(key), exact_zero_one=True
    )


@pytest.mark.parametrize("value", MASKED_SLOT_VALUES)
@pytest.mark.parametrize("key", PRODUCT_RULE_KEYS)
def test_product_rule_returns_exact_one_without_observed_children(key, value):
    k_obs = torch.tensor(NAN_CASE["k_obs"])
    p = nan_tensor(NAN_CASE["p"])
    observed = ~torch.isnan(p)

    actual = product_rule(key).combine(torch.where(observed, p, value), observed=observed)

    assert int((k_obs == 0).sum()) == 1
    assert actual[k_obs.to(actual.device) == 0].tolist() == [1.0]


@pytest.mark.parametrize("key", SUM_RULE_KEYS)
@pytest.mark.parametrize("case", SUM_CASES, ids=_weights_id)
def test_sum_rule_matches_fixture(case, key):
    weights = nan_tensor(case["weights"])
    p = nan_tensor(case["p"])

    actual = sum_rule(key).combine(p, weights=weights)

    assert actual.shape == p.shape[:-1]
    assert_pvalues_close(actual.clamp(0.0, 1.0), case["expected"][key], rtol=RTOL, exact_zero_one=True)


@pytest.mark.parametrize("case", SUM_CASES, ids=_weights_id)
def test_custom_coefficient_function_matches_fixture(case):
    rule = WeightedArithmeticMean(_am_minw_coefficients, name="AM_minW")
    weights = nan_tensor(case["weights"])
    p = nan_tensor(case["p"])

    actual = rule.combine(p, weights=weights).clamp(0.0, 1.0)

    assert_pvalues_close(actual, case["expected"]["custom_example_AM_minW"], rtol=RTOL, exact_zero_one=True)


@pytest.mark.parametrize("key", list(COEFFICIENT_FUNCTIONS))
@pytest.mark.parametrize("case", SUM_CASES, ids=_weights_id)
def test_coefficients_match_fixture(case, key):
    weights = nan_tensor(case["weights"])
    expected = case["coefficients"][key]

    a, c = COEFFICIENT_FUNCTIONS[key](weights, SumNodeContext(num_children=weights.shape[-1]))

    assert a.shape == weights.shape
    assert c.shape == weights.shape[:-1]
    assert_pvalues_close(a, expected["a"], rtol=RTOL_COEFFICIENTS, exact_zero_one=True)
    assert_pvalues_close(c.reshape(1), [expected["c"]], rtol=RTOL_COEFFICIENTS, exact_zero_one=True)
