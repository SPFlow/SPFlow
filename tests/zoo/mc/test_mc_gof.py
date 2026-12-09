"""Tests of the goodness-of-fit functions on root p-values.

Oracles: the fixture vectors of the research code, sums of binomial probabilities, and the exact
one-sided Kolmogorov-Smirnov distribution of Birnbaum and Tingey in rational arithmetic.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from fractions import Fraction
from typing import Any

import numpy as np
import pytest
import torch
from torch import Tensor

from spflow.exceptions import InvalidParameterError, InvalidTypeError, ShapeError
from spflow.zoo.mc.gof import binomial_gof, gof_report, ks_gof
from tests.zoo.mc.mc_test_utils import assert_pvalues_close, load_fixture

pytestmark = [pytest.mark.numerical]

ALPHAS = (0.01, 0.05, 0.1)
CASE_NAMES = ("anti_conservative", "conservative", "ties_at_one", "near_uniform")
GOF_FUNCTIONS = (binomial_gof, ks_gof, gof_report)


def _with_non_finite(p: list[float]) -> list[float]:
    """Insert NaN and infinite entries at the start, in the middle and at the end."""
    return [math.nan, *p[:5], math.inf, *p[5:], -math.inf, math.nan]


# Builders, not values: tensors must be created inside the test, on the device that the test uses.
INPUT_VARIANTS: dict[str, Callable[[list[float]], Any]] = {
    "numpy_2d": lambda p: np.asarray(p, dtype=np.float64).reshape(4, -1),
    "tensor_2d": lambda p: torch.tensor(p, dtype=torch.float64).reshape(-1, 4),
    "tensor_requires_grad": lambda p: torch.tensor(p, dtype=torch.float64, requires_grad=True),
    "tensor_with_non_finite": lambda p: torch.tensor(_with_non_finite(p), dtype=torch.float64),
}

NO_FINITE_ENTRY: dict[str, Callable[[], Any]] = {
    "empty_list": lambda: [],
    "empty_numpy_2d": lambda: np.empty((0, 3), dtype=np.float64),
    "only_non_finite_tensor": lambda: torch.tensor([math.inf, -math.inf, math.nan], dtype=torch.float64),
}

# The neighbours of 0 and 1 in float64: the range check has no tolerance.
OUT_OF_RANGE = ([0.2, math.nextafter(0.0, -1.0)], [0.2, math.nextafter(1.0, 2.0)], [math.nan, 2.0, 0.5])

NOT_REAL_PVALUES: dict[str, Callable[[], Any]] = {
    "none": lambda: None,
    "string": lambda: "0.5",
    "list_with_none": lambda: [None, 0.5],
    "complex_array": lambda: np.array([0.1 + 0.5j, 0.2]),
    "complex_tensor": lambda: torch.tensor([0.1 + 0.5j, 0.2]),
    "generator": lambda: (value for value in (0.1, 0.2)),
}

# The numbers 0, 1, 1 in real number types other than float64.
REAL_NOT_FLOAT64: dict[str, Callable[[], Any]] = {
    "numpy_float32": lambda: np.array([0, 1, 1], dtype=np.float32),
    "list_of_int": lambda: [0, 1, 1],
    "tensor_int64": lambda: torch.tensor([0, 1, 1], dtype=torch.int64),
}

# (level, number of p_i <= level) for p_i = ((i - 1/2) / 60)^2: the largest i <= 60 * sqrt(level) + 1/2.
SQUARED_GRID_COUNTS = ((0.01, 6), (0.05, 13), (0.1, 19), (0.3, 33))

# (p-values, tail) with no p-value above 1/n: the tail is (max p)^n.
ALL_AT_MOST_ONE_OVER_N: dict[str, tuple[list[float], float]] = {
    "two": ([1e-20, 3e-25], 1e-40),
    "three_equal": ([5e-17] * 3, 1.25e-49),
    "four": ([1e-5, 2e-7, 3e-6, 1e-8], 1e-20),
}

AROUND_ONE_OVER_N: dict[str, list[float]] = {
    "largest_at_boundary": [1.0 / 3.0] * 3,
    "largest_just_below": [math.nextafter(1.0 / 3.0, 0.0)] * 3,
    "largest_just_above": [math.nextafter(1.0 / 3.0, 1.0)] * 3,
    # Above the boundary the tail is no longer (max p)^n.
    "largest_above": [0.5] * 3,
    "zeros_below_larger_value": [0.0, 0.0, 0.5],
}


@pytest.fixture(scope="module")
def gof_cases() -> dict[str, dict[str, Any]]:
    """Return the fixture vectors of section ``gof`` by name."""
    return {case["name"]: case for case in load_fixture()["gof"]["cases"]}


def _assert_close(actual: float, expected: float, *, rtol: float, exact_zero_one: bool = False) -> None:
    """Compare two scalars with the relative-tolerance helper of the package tests."""
    assert_pvalues_close(
        torch.tensor([actual], dtype=torch.float64, device="cpu"),
        [expected],
        rtol=rtol,
        exact_zero_one=exact_zero_one,
    )


def _seeded_uniform(n: int, seed: int) -> Tensor:
    """Draw ``n`` uniform numbers on the CPU from a private generator."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.rand(n, generator=generator, dtype=torch.float64, device="cpu")


def _binomial_upper_tail(count: int, n: int, alpha: float) -> float:
    """Return ``P(Bin(n, alpha) >= count)`` as a sum of positive terms (no cancellation)."""
    return math.fsum(math.comb(n, j) * alpha**j * (1.0 - alpha) ** (n - j) for j in range(count, n + 1))


def _ks_one_sided_tail(p: list[float]) -> float:
    """Return the exact ``P(D+ >= d)`` for the ``D+`` of ``p`` (Birnbaum and Tingey, 1951).

    Every float is taken as the rational number that it is, so neither ``D+`` nor a term of the sum
    is rounded. In floating point ``D+`` loses ``1 - D+`` when all p-values are tiny.
    """
    n = len(p)
    d_plus = max(Fraction(i + 1, n) - Fraction(value) for i, value in enumerate(sorted(p)))
    if d_plus <= 0:
        return 1.0
    total = Fraction(0)
    for j in range(math.floor(n * (1 - d_plus)) + 1):
        total += (
            math.comb(n, j) * (1 - d_plus - Fraction(j, n)) ** (n - j) * (d_plus + Fraction(j, n)) ** (j - 1)
        )
    return float(d_plus * total)


def test_gof_matches_fixture(gof_cases: dict[str, dict[str, Any]]) -> None:
    assert set(gof_cases) == set(CASE_NAMES)
    for case in gof_cases.values():
        expected = case["expected"]
        assert len(expected) == 1 + 2 * len(ALPHAS)
        for alpha in ALPHAS:
            result = binomial_gof(case["p"], alpha)
            assert type(result) is float
            _assert_close(result, expected[f"binomial_gof_at_{alpha}"], rtol=1e-9, exact_zero_one=True)
        # The default level is 0.05.
        _assert_close(
            binomial_gof(case["p"]), expected["binomial_gof_at_0.05"], rtol=1e-9, exact_zero_one=True
        )
        result = ks_gof(case["p"])
        assert type(result) is float
        _assert_close(result, expected["ks_gof"], rtol=1e-9, exact_zero_one=True)

        # The fixture keys are looked up as they are spelled, so this also pins the key format.
        report = gof_report(case["p"])
        for key, value in expected.items():
            if key.startswith("count_at_"):
                assert type(report[key]) is int
                assert report[key] == value
            else:
                assert type(report[key]) is float
                _assert_close(report[key], value, rtol=1e-9, exact_zero_one=True)


def test_gof_is_identical_for_every_input_form(gof_cases: dict[str, dict[str, Any]]) -> None:
    for name in ("anti_conservative", "ties_at_one"):
        p = gof_cases[name]["p"]
        for variant, build in INPUT_VARIANTS.items():
            pvalues = build(p)

            # Exact equality is intended: every form holds the same float64 numbers in the same order
            # once the non-finite entries are gone, so the computation is the same.
            assert gof_report(pvalues) == gof_report(p), (name, variant)
            assert ks_gof(pvalues) == ks_gof(p), (name, variant)
            assert binomial_gof(pvalues, 0.1) == binomial_gof(p, 0.1), (name, variant)


def test_gof_accepts_real_number_types_other_than_float64() -> None:
    expected = gof_report([0.0, 1.0, 1.0])
    for variant, build in REAL_NOT_FLOAT64.items():
        assert gof_report(build()) == expected, variant


def test_gof_does_not_modify_its_input() -> None:
    # A float64 CPU tensor's array is a view of the caller's memory: sorting in place would reorder it.
    pvalues = _seeded_uniform(50, seed=3)
    before = pvalues.clone()
    for function in GOF_FUNCTIONS:
        function(pvalues)
    assert torch.equal(pvalues, before)


def test_gof_raises_for_invalid_pvalues() -> None:
    for function in GOF_FUNCTIONS:
        for build in NO_FINITE_ENTRY.values():
            with pytest.raises(InvalidParameterError, match="finite"):
                function(build())
        for pvalues in OUT_OF_RANGE:
            with pytest.raises(InvalidParameterError, match=r"\[0, 1\]"):
                function(pvalues)
            with pytest.raises(InvalidParameterError, match=r"\[0, 1\]"):
                function(torch.tensor(pvalues, dtype=torch.float64))
        for build in NOT_REAL_PVALUES.values():
            with pytest.raises(InvalidTypeError, match="pvalues must hold real numbers"):
                function(build())
        with pytest.raises(ShapeError, match="equal lengths"):
            function([[0.1, 0.2], [0.3]])
        # One tensor that requires grad is valid, but torch refuses its conversion inside a sequence.
        batch = torch.tensor([0.1, 0.2], dtype=torch.float64, requires_grad=True)
        with pytest.raises(InvalidTypeError, match=r"torch\.cat"):
            function([batch, batch])


def test_gof_raises_for_invalid_alpha() -> None:
    for alpha in (0.0, 1.0, -0.05, math.nan, math.inf):
        with pytest.raises(InvalidParameterError, match="alpha"):
            binomial_gof([0.2, 0.5, 0.7], alpha)
        with pytest.raises(InvalidParameterError, match="alpha"):
            gof_report([0.2, 0.5, 0.7], alphas=(0.05, alpha))
    for alpha in (None, "0.05", 0.05 + 0j, [0.05]):
        with pytest.raises(InvalidTypeError, match="alpha must be a real number"):
            binomial_gof([0.2, 0.5, 0.7], alpha)
        with pytest.raises(InvalidTypeError, match="alpha must be a real number"):
            gof_report([0.2, 0.5, 0.7], alphas=(0.05, alpha))
    # A single number is the likely slip: binomial_gof takes one level in the same position.
    for alphas in (0.05, "0.05", None):
        with pytest.raises(InvalidTypeError, match="alphas must be a sequence"):
            gof_report([0.2, 0.5, 0.7], alphas)


def test_gof_report_has_flat_keys_and_types(gof_cases: dict[str, dict[str, Any]]) -> None:
    pvalues = torch.tensor(gof_cases["near_uniform"]["p"], dtype=torch.float64).reshape(10, -1)
    report = gof_report(pvalues)
    assert set(report) == {"n", "ks_gof"} | {
        f"{prefix}_at_{alpha}" for alpha in ALPHAS for prefix in ("count", "rate", "binomial_gof")
    }
    integer_keys = {"n"} | {f"count_at_{alpha}" for alpha in ALPHAS}
    for key, value in report.items():
        assert type(value) is (int if key in integer_keys else float), key

    report = gof_report([0.01, 0.3, 0.6, 0.9], alphas=[0.025, 0.5])
    assert set(report) == {"n", "ks_gof"} | {
        f"{prefix}_at_{alpha}" for alpha in (0.025, 0.5) for prefix in ("count", "rate", "binomial_gof")
    }


def test_gof_report_is_consistent_with_single_functions(gof_cases: dict[str, dict[str, Any]]) -> None:
    alphas = (0.01, 0.05, 0.1, 0.3)
    for name in CASE_NAMES:
        p = gof_cases[name]["p"]
        report = gof_report(_with_non_finite(p), alphas)

        # Non-finite entries do not count as rows.
        assert report["n"] == len(p)
        _assert_close(report["ks_gof"], ks_gof(p), rtol=1e-12)
        for alpha in alphas:
            count = sum(value <= alpha for value in p)
            assert report[f"count_at_{alpha}"] == count
            _assert_close(report[f"rate_at_{alpha}"], count / len(p), rtol=1e-12)
            _assert_close(report[f"binomial_gof_at_{alpha}"], binomial_gof(p, alpha), rtol=1e-12)


def test_binomial_gof_matches_sum_of_binomial_probabilities() -> None:
    # Squaring moves mass towards 0, so that the counts are not all near n * alpha. The counts are
    # derived by hand, so the test also pins the counting.
    n = 60
    p = [((i - 0.5) / n) ** 2 for i in range(1, n + 1)]
    for alpha, count in SQUARED_GRID_COUNTS:
        _assert_close(binomial_gof(p, alpha), _binomial_upper_tail(count, n, alpha), rtol=1e-9)
    # Two of four p-values are exactly at the level: k = 2, not 0.
    _assert_close(
        binomial_gof([0.05, 0.05, 0.3, 0.9], alpha=0.05), _binomial_upper_tail(2, 4, 0.05), rtol=1e-9
    )


def test_ks_gof_matches_hand_computed_values() -> None:
    # n = 1: D+ = 1 - p and P(1 - U >= 1 - p) = p. A test against the wrong side would give 1 - p.
    for p in (0.25, 0.75):
        _assert_close(ks_gof([p]), p, rtol=1e-12)
    # Sorted (0, 0.5, 1): D+ = 1/3 and the exact tail for n = 3 is 11/27. 0 and 1 are valid p-values.
    _assert_close(ks_gof([0.0, 1.0, 0.5]), 11.0 / 27.0, rtol=1e-12)


def test_ks_gof_matches_exact_one_sided_distribution() -> None:
    for n in (5, 12, 40):
        for power in (1.0, 2.0):
            p = (_seeded_uniform(n, seed=7) ** power).tolist()
            _assert_close(ks_gof(p), _ks_one_sided_tail(p), rtol=1e-9)


def test_ks_gof_keeps_relative_precision_when_all_pvalues_are_tiny() -> None:
    # D+ is within rounding of 1 here and the tail depends on 1 - D+; taken through D+, the results are
    # an exact 0 or wrong from the fifth digit.
    for p, expected in ALL_AT_MOST_ONE_OVER_N.values():
        _assert_close(ks_gof(p), expected, rtol=1e-12)
        _assert_close(ks_gof(p), _ks_one_sided_tail(p), rtol=1e-12)


def test_ks_gof_matches_exact_distribution_around_largest_pvalue_of_one_over_n() -> None:
    # At max p = 1/n the computation changes from (max p)^n to the general distribution.
    for p in AROUND_ONE_OVER_N.values():
        _assert_close(ks_gof(p), _ks_one_sided_tail(p), rtol=1e-12)


def test_ks_gof_edge_values() -> None:
    # The tail is 1e-900, below the float64 range: an exact 0 by definition, not an exception.
    assert ks_gof([1e-3] * 300) == 0.0
    # A negative zero is a valid p-value, but the result must not carry its sign.
    result = ks_gof([0.0, -0.0, 0.0])
    assert result == 0.0
    assert math.copysign(1.0, result) == 1.0
    # D+ = 0 and no p-value is at or below any level: both results are 1 by definition.
    assert ks_gof([1.0] * 7) == 1.0
    assert binomial_gof([1.0] * 7, 0.05) == 1.0


def test_gof_is_large_for_uniformly_spread_pvalues() -> None:
    # The mid-points (i - 1/2) / n are the ideal uniform sample; each count is the median n * alpha.
    n = 2000
    pvalues = [(i - 0.5) / n for i in range(1, n + 1)]

    assert ks_gof(pvalues) > 0.5
    for alpha in ALPHAS:
        assert binomial_gof(pvalues, alpha) > 0.5


def test_gof_does_not_decrease_when_pvalues_are_raised() -> None:
    # Why a conservative rule cannot cause a false alarm: raising p-values raises neither a count nor D+.
    pvalues = _seeded_uniform(500, seed=2) ** 2
    raised = pvalues.sqrt()
    assert ks_gof(raised) >= ks_gof(pvalues)
    for alpha in ALPHAS:
        assert binomial_gof(raised, alpha) >= binomial_gof(pvalues, alpha)
