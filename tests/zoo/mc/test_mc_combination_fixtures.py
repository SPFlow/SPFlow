"""Tests of the combination rules against the reference values of the research code.

The fixture stores node outputs after the clip to ``[0, 1]``; the rules do not clip, so every
comparison clamps first.
"""

from __future__ import annotations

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


def _am_minw_coefficients(weights: Tensor, context: SumNodeContext) -> tuple[Tensor, Tensor]:
    """User-defined example of the fixture: ``a = w`` and ``c = 1 / min(w)``."""
    return weights, 1.0 / weights.amin(-1)


COEFFICIENT_FUNCTIONS = {
    "AM_k": am_k_coefficients,
    "AM_sqrtW": am_sqrtw_coefficients,
    "custom_example_AM_minW": _am_minw_coefficients,
}


def test_fixture_has_the_expected_product_cases():
    assert [case["k"] for case in PRODUCT_CASES] == [1, 2, 3, 4, 5, 8, 16, 30]
    for case in [*PRODUCT_CASES, *ZERO_CASES, NAN_CASE]:
        assert set(case["expected"]) == set(PRODUCT_RULE_KEYS)


def test_product_rule_matches_fixture_for_complete_rows():
    for case in PRODUCT_CASES:
        p = nan_tensor(case["p"])
        for key in PRODUCT_RULE_KEYS:
            actual = product_rule(key).combine(p).clamp(0.0, 1.0)

            assert_pvalues_close(actual, case["expected"][key], rtol=_rtol(key), exact_zero_one=True)


def test_product_rule_matches_fixture_for_exact_zero_input():
    for case in ZERO_CASES:
        p = nan_tensor(case["p"])
        assert bool((p == 0.0).any(-1).all())
        for key in PRODUCT_RULE_KEYS:
            actual = product_rule(key).combine(p).clamp(0.0, 1.0)

            assert_pvalues_close(actual, case["expected"][key], rtol=_rtol(key), exact_zero_one=True)
        for key in ["Bonferroni", "Simes", "HMean_star", "HMean_grid"]:
            actual = product_rule(key).combine(p)

            assert torch.equal(actual, torch.zeros_like(actual)), (case["k"], key)


def test_product_rule_matches_fixture_with_missing_children():
    p = nan_tensor(NAN_CASE["p"])
    observed = ~torch.isnan(p)
    assert observed.sum(-1).tolist() == NAN_CASE["k_obs"]
    for key in PRODUCT_RULE_KEYS:
        actual = product_rule(key).combine(p, observed=observed)

        assert_pvalues_close(
            actual.clamp(0.0, 1.0), NAN_CASE["expected"][key], rtol=_rtol(key), exact_zero_one=True
        )


def test_product_rule_ignores_values_at_missing_children():
    p = nan_tensor(NAN_CASE["p"])
    observed = ~torch.isnan(p)
    k_obs = torch.tensor(NAN_CASE["k_obs"])
    assert int((k_obs == 0).sum()) == 1
    for key in PRODUCT_RULE_KEYS:
        rule = product_rule(key)
        reference = rule.combine(p, observed=observed)
        for value in MASKED_SLOT_VALUES:
            actual = rule.combine(torch.where(observed, p, value), observed=observed)

            # The same observed values go through the same operations, so the results are identical.
            assert torch.equal(actual, reference), (key, value)
            assert_pvalues_close(
                actual.clamp(0.0, 1.0), NAN_CASE["expected"][key], rtol=_rtol(key), exact_zero_one=True
            )
            # Without observed children the rule returns an exact one.
            assert actual[k_obs.to(actual.device) == 0].tolist() == [1.0], (key, value)


def test_sum_rule_matches_fixture():
    for case in SUM_CASES:
        weights = nan_tensor(case["weights"])
        p = nan_tensor(case["p"])
        for key in SUM_RULE_KEYS:
            actual = sum_rule(key).combine(p, weights=weights)

            assert_pvalues_close(
                actual.clamp(0.0, 1.0), case["expected"][key], rtol=RTOL, exact_zero_one=True
            )


def test_custom_coefficient_function_matches_fixture():
    rule = WeightedArithmeticMean(_am_minw_coefficients, name="AM_minW")
    for case in SUM_CASES:
        weights = nan_tensor(case["weights"])
        p = nan_tensor(case["p"])

        actual = rule.combine(p, weights=weights).clamp(0.0, 1.0)

        assert_pvalues_close(
            actual, case["expected"]["custom_example_AM_minW"], rtol=RTOL, exact_zero_one=True
        )


def test_coefficients_match_fixture():
    for case in SUM_CASES:
        weights = nan_tensor(case["weights"])
        for key, function in COEFFICIENT_FUNCTIONS.items():
            expected = case["coefficients"][key]

            a, c = function(weights, SumNodeContext(num_children=weights.shape[-1]))

            assert_pvalues_close(a, expected["a"], rtol=RTOL_COEFFICIENTS, exact_zero_one=True)
            assert_pvalues_close(c.reshape(1), [expected["c"]], rtol=RTOL_COEFFICIENTS, exact_zero_one=True)
