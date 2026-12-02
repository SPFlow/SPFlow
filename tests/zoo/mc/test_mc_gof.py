"""Tests of the goodness-of-fit functions on root p-values."""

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
    "tuple": tuple,
    "numpy": lambda p: np.asarray(p, dtype=np.float64),
    "numpy_2d": lambda p: np.asarray(p, dtype=np.float64).reshape(4, -1),
    "tensor": lambda p: torch.tensor(p, dtype=torch.float64),
    "tensor_2d": lambda p: torch.tensor(p, dtype=torch.float64).reshape(-1, 4),
    "tensor_requires_grad": lambda p: torch.tensor(p, dtype=torch.float64, requires_grad=True),
    "list_with_non_finite": _with_non_finite,
    "numpy_with_non_finite": lambda p: np.asarray(_with_non_finite(p), dtype=np.float64),
    "tensor_with_non_finite": lambda p: torch.tensor(_with_non_finite(p), dtype=torch.float64),
}

NO_FINITE_ENTRY: dict[str, Callable[[], Any]] = {
    "empty_list": lambda: [],
    "empty_tensor": lambda: torch.empty(0, dtype=torch.float64),
    "empty_numpy_2d": lambda: np.empty((0, 3), dtype=np.float64),
    "only_nan": lambda: [math.nan, math.nan],
    "only_non_finite_tensor": lambda: torch.tensor([math.inf, -math.inf, math.nan], dtype=torch.float64),
}

OUT_OF_RANGE: dict[str, list[float]] = {
    "slightly_negative": [0.2, -1e-12, 0.7],
    "slightly_above_one": [0.2, 1.0 + 1e-12, 0.7],
    "negative": [-1.0],
    "above_one_next_to_nan": [math.nan, 2.0, 0.5],
    # The neighbours of 0 and 1 in float64: the range check has no tolerance.
    "largest_negative_float": [0.2, math.nextafter(0.0, -1.0)],
    "smallest_float_above_one": [0.2, math.nextafter(1.0, 2.0)],
}

INVALID_ALPHAS = (0.0, 1.0, -0.05, 1.5, math.nan, math.inf, -math.inf)

NOT_REAL_ALPHAS = (None, "0.05", 0.05 + 0j, [0.05])

NOT_REAL_PVALUES: dict[str, Callable[[], Any]] = {
    "none": lambda: None,
    "string": lambda: "0.5",
    "list_of_strings": lambda: ["0.1", "0.2"],
    "list_with_none": lambda: [None, 0.5],
    "object_array": lambda: np.array([0.1, 0.2], dtype=object),
    "complex_array": lambda: np.array([0.1 + 0.5j, 0.2]),
    "complex_tensor": lambda: torch.tensor([0.1 + 0.5j, 0.2]),
    "generator": lambda: (value for value in (0.1, 0.2)),
}

RAGGED_PVALUES: dict[str, list[Any]] = {
    "rows_of_unequal_length": [[0.1, 0.2], [0.3]],
    "number_next_to_list": [0.1, [0.2]],
}

# The numbers 0, 1, 1 in real number types other than float64.
REAL_NOT_FLOAT64: dict[str, Callable[[], Any]] = {
    "list_of_int": lambda: [0, 1, 1],
    "numpy_uint8": lambda: np.array([0, 1, 1], dtype=np.uint8),
    "numpy_float32": lambda: np.array([0, 1, 1], dtype=np.float32),
    "numpy_bool": lambda: np.array([False, True, True]),
    "tensor_int64": lambda: torch.tensor([0, 1, 1], dtype=torch.int64),
    "tensor_bool": lambda: torch.tensor([False, True, True]),
}

# (level, number of p_i <= level) for p_i = ((i - 1/2) / 60)^2: the largest i <= 60 * sqrt(level) + 1/2.
SQUARED_GRID_COUNTS = ((0.01, 6), (0.05, 13), (0.1, 19), (0.3, 33))

# (p-values, tail) with no p-value above 1/n. The tail is P(n uniform numbers are all <= max p),
# that is (max p)^n.
ALL_AT_MOST_ONE_OVER_N: dict[str, tuple[list[float], float]] = {
    "two": ([1e-20, 3e-25], 1e-40),
    "three_equal": ([5e-17] * 3, 1.25e-49),
    "single": ([1e-12], 1e-12),
    "three_equal_larger": ([1e-9] * 3, 1e-27),
    "four": ([1e-5, 2e-7, 3e-6, 1e-8], 1e-20),
}

AROUND_ONE_OVER_N: dict[str, list[float]] = {
    "largest_at_boundary": [1.0 / 3.0] * 3,
    "largest_just_below": [math.nextafter(1.0 / 3.0, 0.0)] * 3,
    "largest_just_above": [math.nextafter(1.0 / 3.0, 1.0)] * 3,
    "largest_at_boundary_two": [0.5, 0.25],
    "largest_at_boundary_ten": [0.1] * 10,
    # Above the boundary the tail is no longer (max p)^n: 1/6 and 1/27 instead of 1/8.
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


# ----------------------------------------------------------------------------------------------
# Fixture values
# ----------------------------------------------------------------------------------------------


def test_fixture_holds_the_four_named_vectors(gof_cases: dict[str, dict[str, Any]]) -> None:
    assert set(gof_cases) == set(CASE_NAMES)


@pytest.mark.parametrize("alpha", ALPHAS)
@pytest.mark.parametrize("name", CASE_NAMES)
def test_binomial_gof_matches_fixture(gof_cases: dict[str, dict[str, Any]], name: str, alpha: float) -> None:
    case = gof_cases[name]
    result = binomial_gof(case["p"], alpha)
    assert type(result) is float
    _assert_close(result, case["expected"][f"binomial_gof_at_{alpha}"], rtol=1e-9, exact_zero_one=True)


@pytest.mark.parametrize("name", CASE_NAMES)
def test_binomial_gof_uses_level_0_05_by_default(gof_cases: dict[str, dict[str, Any]], name: str) -> None:
    case = gof_cases[name]
    _assert_close(
        binomial_gof(case["p"]), case["expected"]["binomial_gof_at_0.05"], rtol=1e-9, exact_zero_one=True
    )


@pytest.mark.parametrize("name", CASE_NAMES)
def test_ks_gof_matches_fixture(gof_cases: dict[str, dict[str, Any]], name: str) -> None:
    case = gof_cases[name]
    result = ks_gof(case["p"])
    assert type(result) is float
    _assert_close(result, case["expected"]["ks_gof"], rtol=1e-9, exact_zero_one=True)


@pytest.mark.parametrize("name", CASE_NAMES)
def test_gof_report_matches_fixture(gof_cases: dict[str, dict[str, Any]], name: str) -> None:
    case = gof_cases[name]
    report = gof_report(case["p"])
    assert len(case["expected"]) == 1 + 2 * len(ALPHAS)
    # The fixture keys are looked up as they are spelled, so this also pins the key format.
    for key, expected in case["expected"].items():
        if key.startswith("count_at_"):
            assert type(report[key]) is int
            assert report[key] == expected
        else:
            assert type(report[key]) is float
            _assert_close(report[key], expected, rtol=1e-9, exact_zero_one=True)


def test_gof_returns_exactly_one_where_fixture_is_exactly_one(gof_cases: dict[str, dict[str, Any]]) -> None:
    conservative, ties_at_one = gof_cases["conservative"], gof_cases["ties_at_one"]
    # Guard the premise: these two fixture values are the exact ones.
    assert conservative["expected"]["count_at_0.01"] == 0
    assert conservative["expected"]["binomial_gof_at_0.01"] == 1.0
    assert ties_at_one["expected"]["ks_gof"] == 1.0

    assert binomial_gof(conservative["p"], 0.01) == 1.0
    assert ks_gof(ties_at_one["p"]) == 1.0


# ----------------------------------------------------------------------------------------------
# Input forms and return types
# ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("variant", INPUT_VARIANTS)
@pytest.mark.parametrize("name", ("anti_conservative", "ties_at_one"))
def test_gof_is_identical_for_every_input_form(
    gof_cases: dict[str, dict[str, Any]], name: str, variant: str
) -> None:
    p = gof_cases[name]["p"]
    pvalues = INPUT_VARIANTS[variant](p)

    # Exact equality is intended: every form holds the same float64 numbers in the same order once
    # the non-finite entries are gone, so the computation is the same.
    assert gof_report(pvalues) == gof_report(p)
    assert ks_gof(pvalues) == ks_gof(p)
    for alpha in ALPHAS:
        assert binomial_gof(pvalues, alpha) == binomial_gof(p, alpha)


def test_gof_returns_plain_python_numbers_for_tensor_input(gof_cases: dict[str, dict[str, Any]]) -> None:
    pvalues = torch.tensor(gof_cases["near_uniform"]["p"], dtype=torch.float64).reshape(10, -1)

    assert type(binomial_gof(pvalues)) is float
    assert type(ks_gof(pvalues)) is float
    report = gof_report(pvalues)
    integer_keys = {"n"} | {f"count_at_{alpha}" for alpha in ALPHAS}
    for key, value in report.items():
        assert type(value) is (int if key in integer_keys else float), key


@pytest.mark.parametrize("variant", REAL_NOT_FLOAT64)
def test_gof_accepts_real_number_types_other_than_float64(variant: str) -> None:
    # Exact equality is intended: 0 and 1 are the same float64 numbers from every type.
    assert gof_report(REAL_NOT_FLOAT64[variant]()) == gof_report([0.0, 1.0, 1.0])


def test_gof_accepts_numpy_numbers_as_levels() -> None:
    # The type check of the levels must not turn away the scalars that NumPy code produces.
    pvalues = [0.004, 0.03, 0.2, 0.6, 0.9]
    assert binomial_gof(pvalues, np.float64(0.05)) == binomial_gof(pvalues, 0.05)
    assert gof_report(pvalues, np.array([0.01, 0.05])) == gof_report(pvalues, (0.01, 0.05))


def test_count_excludes_pvalue_rounded_up_by_float32() -> None:
    # The float32 number nearest to 0.05 lies above 0.05. The count is taken in float64 and does not
    # round it back; this is why the docstrings ask for float64 p-values.
    pvalues = [0.05, 0.3]
    assert gof_report(torch.tensor(pvalues, dtype=torch.float64))["count_at_0.05"] == 1
    assert gof_report(torch.tensor(pvalues, dtype=torch.float32))["count_at_0.05"] == 0


def test_gof_does_not_modify_its_input() -> None:
    # The array of a float64 CPU tensor is a view of the caller's memory, and a float64 array is
    # taken as it is: sorting in place inside the functions would reorder the caller's data.
    pvalues = _seeded_uniform(50, seed=3)
    array = pvalues.numpy().copy()
    before, array_before = pvalues.clone(), array.copy()

    for function in GOF_FUNCTIONS:
        function(pvalues)
        function(array)

    assert torch.equal(pvalues, before)
    assert np.array_equal(array, array_before)


# ----------------------------------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("function", GOF_FUNCTIONS)
@pytest.mark.parametrize("variant", NO_FINITE_ENTRY)
def test_gof_raises_without_finite_pvalue(function: Callable[..., Any], variant: str) -> None:
    with pytest.raises(InvalidParameterError, match="finite"):
        function(NO_FINITE_ENTRY[variant]())


@pytest.mark.parametrize("function", GOF_FUNCTIONS)
@pytest.mark.parametrize("variant", OUT_OF_RANGE)
def test_gof_raises_for_pvalue_outside_unit_interval(function: Callable[..., Any], variant: str) -> None:
    pvalues = OUT_OF_RANGE[variant]
    with pytest.raises(InvalidParameterError, match=r"\[0, 1\]"):
        function(pvalues)
    with pytest.raises(InvalidParameterError, match=r"\[0, 1\]"):
        function(torch.tensor(pvalues, dtype=torch.float64))


@pytest.mark.parametrize("alpha", INVALID_ALPHAS)
def test_binomial_gof_raises_for_alpha_outside_open_unit_interval(alpha: float) -> None:
    with pytest.raises(InvalidParameterError, match="alpha"):
        binomial_gof([0.2, 0.5, 0.7], alpha)


@pytest.mark.parametrize("alpha", INVALID_ALPHAS)
def test_gof_report_raises_for_alpha_outside_open_unit_interval(alpha: float) -> None:
    with pytest.raises(InvalidParameterError, match="alpha"):
        gof_report([0.2, 0.5, 0.7], alphas=(0.05, alpha))


@pytest.mark.parametrize("function", GOF_FUNCTIONS)
@pytest.mark.parametrize("variant", NOT_REAL_PVALUES)
def test_gof_raises_for_pvalues_that_are_no_real_numbers(function: Callable[..., Any], variant: str) -> None:
    with pytest.raises(InvalidTypeError, match="pvalues must hold real numbers"):
        function(NOT_REAL_PVALUES[variant]())


@pytest.mark.parametrize("function", GOF_FUNCTIONS)
@pytest.mark.parametrize("variant", RAGGED_PVALUES)
def test_gof_raises_for_ragged_pvalues(function: Callable[..., Any], variant: str) -> None:
    with pytest.raises(ShapeError, match="equal lengths"):
        function(RAGGED_PVALUES[variant])


@pytest.mark.parametrize("function", GOF_FUNCTIONS)
def test_gof_raises_for_sequence_of_tensors_that_require_grad(function: Callable[..., Any]) -> None:
    # One tensor that requires grad is a valid input (INPUT_VARIANTS), but inside a sequence torch
    # refuses its conversion with a RuntimeError. The likely slip is a list of batch results.
    batch = torch.tensor([0.1, 0.2], dtype=torch.float64, requires_grad=True)
    with pytest.raises(InvalidTypeError, match=r"torch\.cat"):
        function([batch, batch])


@pytest.mark.parametrize("alpha", NOT_REAL_ALPHAS)
def test_binomial_gof_raises_for_alpha_that_is_no_real_number(alpha: Any) -> None:
    with pytest.raises(InvalidTypeError, match="alpha must be a real number"):
        binomial_gof([0.2, 0.5, 0.7], alpha)


@pytest.mark.parametrize("alpha", NOT_REAL_ALPHAS)
def test_gof_report_raises_for_level_that_is_no_real_number(alpha: Any) -> None:
    with pytest.raises(InvalidTypeError, match="alpha must be a real number"):
        gof_report([0.2, 0.5, 0.7], alphas=(0.05, alpha))


# A single number is the likely slip: binomial_gof takes one level in the same position.
@pytest.mark.parametrize("alphas", (0.05, "0.05", None))
def test_gof_report_raises_for_alphas_that_are_no_sequence(alphas: Any) -> None:
    with pytest.raises(InvalidTypeError, match="alphas must be a sequence"):
        gof_report([0.2, 0.5, 0.7], alphas)


# ----------------------------------------------------------------------------------------------
# Report layout
# ----------------------------------------------------------------------------------------------


def test_gof_report_has_flat_keys_for_default_alphas(gof_cases: dict[str, dict[str, Any]]) -> None:
    report = gof_report(gof_cases["conservative"]["p"])
    assert set(report) == {
        "n",
        "ks_gof",
        "count_at_0.01",
        "rate_at_0.01",
        "binomial_gof_at_0.01",
        "count_at_0.05",
        "rate_at_0.05",
        "binomial_gof_at_0.05",
        "count_at_0.1",
        "rate_at_0.1",
        "binomial_gof_at_0.1",
    }


def test_gof_report_has_keys_of_given_alphas() -> None:
    report = gof_report([0.01, 0.3, 0.6, 0.9], alphas=[0.025, 0.5])
    assert set(report) == {
        "n",
        "ks_gof",
        "count_at_0.025",
        "rate_at_0.025",
        "binomial_gof_at_0.025",
        "count_at_0.5",
        "rate_at_0.5",
        "binomial_gof_at_0.5",
    }
    assert report["count_at_0.025"] == 1
    assert report["count_at_0.5"] == 2


@pytest.mark.parametrize("name", CASE_NAMES)
def test_gof_report_is_consistent_with_single_functions(
    gof_cases: dict[str, dict[str, Any]], name: str
) -> None:
    p = gof_cases[name]["p"]
    alphas = (0.01, 0.05, 0.1, 0.3)
    report = gof_report(_with_non_finite(p), alphas)

    # Non-finite entries do not count as rows.
    assert report["n"] == len(p)
    _assert_close(report["ks_gof"], ks_gof(p), rtol=1e-12)
    for alpha in alphas:
        count = sum(value <= alpha for value in p)
        assert report[f"count_at_{alpha}"] == count
        _assert_close(report[f"rate_at_{alpha}"], count / len(p), rtol=1e-12)
        _assert_close(report[f"binomial_gof_at_{alpha}"], binomial_gof(p, alpha), rtol=1e-12)


# ----------------------------------------------------------------------------------------------
# Independent references
# ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("alpha", "count"), SQUARED_GRID_COUNTS)
def test_binomial_gof_matches_sum_of_binomial_probabilities(alpha: float, count: int) -> None:
    # Squaring moves mass towards 0, so that the counts are not all near n * alpha. The counts are
    # derived by hand, so the test also pins the counting.
    n = 60
    p = [((i - 0.5) / n) ** 2 for i in range(1, n + 1)]

    _assert_close(binomial_gof(p, alpha), _binomial_upper_tail(count, n, alpha), rtol=1e-9)


def test_binomial_gof_counts_pvalues_equal_to_alpha() -> None:
    # Two of four p-values are exactly at the level: k = 2, not 0.
    result = binomial_gof([0.05, 0.05, 0.3, 0.9], alpha=0.05)
    _assert_close(result, _binomial_upper_tail(2, 4, 0.05), rtol=1e-9)


@pytest.mark.parametrize("p", (0.25, 0.5, 0.75))
def test_ks_gof_of_single_pvalue_is_that_pvalue(p: float) -> None:
    # n = 1: D+ = 1 - p and P(1 - U >= 1 - p) = p. A test against the wrong side would give 1 - p.
    _assert_close(ks_gof([p]), p, rtol=1e-12)


def test_ks_gof_matches_hand_computed_value_with_boundary_pvalues() -> None:
    # Sorted (0, 0.5, 1): i/n - p_(i) = (1/3, 1/6, 0), so D+ = 1/3, and the exact tail for n = 3 is
    # d * ((1 - d)^3 / d + 3 * (2/3 - d)^2) = 11/27. The values 0 and 1 are valid p-values.
    _assert_close(ks_gof([0.0, 1.0, 0.5]), 11.0 / 27.0, rtol=1e-12)


@pytest.mark.parametrize("n", (5, 12, 40))
@pytest.mark.parametrize("power", (1.0, 2.0))
def test_ks_gof_matches_exact_one_sided_distribution(n: int, power: float) -> None:
    p = (_seeded_uniform(n, seed=7) ** power).tolist()
    _assert_close(ks_gof(p), _ks_one_sided_tail(p), rtol=1e-9)


@pytest.mark.parametrize("name", ALL_AT_MOST_ONE_OVER_N)
def test_ks_gof_keeps_relative_precision_when_all_pvalues_are_tiny(name: str) -> None:
    # D+ is within rounding of 1 here and the tail depends on 1 - D+. Taken through D+, the first
    # two results are an exact 0 and the others are wrong from the fifth to the eleventh digit.
    p, expected = ALL_AT_MOST_ONE_OVER_N[name]
    _assert_close(ks_gof(p), expected, rtol=1e-12)
    _assert_close(ks_gof(p), _ks_one_sided_tail(p), rtol=1e-12)


@pytest.mark.parametrize("name", AROUND_ONE_OVER_N)
def test_ks_gof_matches_exact_distribution_around_largest_pvalue_of_one_over_n(name: str) -> None:
    # At max p = 1/n the computation changes from (max p)^n to the general distribution.
    p = AROUND_ONE_OVER_N[name]
    _assert_close(ks_gof(p), _ks_one_sided_tail(p), rtol=1e-12)


def test_ks_gof_is_zero_without_error_when_tail_underflows() -> None:
    # The tail is 1e-900, below the float64 range: an exact 0 by definition, not an exception.
    assert ks_gof([1e-3] * 300) == 0.0


@pytest.mark.parametrize("pvalues", ([0.0], [-0.0], [0.0, -0.0, 0.0]))
def test_ks_gof_is_positive_zero_when_all_pvalues_are_zero(pvalues: list[float]) -> None:
    result = ks_gof(pvalues)
    assert result == 0.0
    # A negative zero is a valid p-value, but the result must not carry its sign.
    assert math.copysign(1.0, result) == 1.0


def test_gof_is_exactly_one_when_all_pvalues_are_one() -> None:
    # D+ = 0 and no p-value is at or below any level: both results are 1 by definition.
    pvalues = [1.0] * 7
    assert ks_gof(pvalues) == 1.0
    assert binomial_gof(pvalues, 0.05) == 1.0


# ----------------------------------------------------------------------------------------------
# Behaviour
# ----------------------------------------------------------------------------------------------


def test_gof_is_large_for_uniformly_spread_pvalues() -> None:
    # The mid-points (i - 1/2) / n are the ideal uniform sample and need no random numbers, so the
    # test does not depend on the stream of a generator. D+ is 1 / (2 n), which gives 0.9996. The
    # count at each level is exactly n * alpha; this is the median of Bin(n, alpha), so each
    # binomial result is at least 1/2 (0.530, 0.514 and 0.511).
    n = 2000
    pvalues = [(i - 0.5) / n for i in range(1, n + 1)]

    assert ks_gof(pvalues) > 0.5
    for alpha in ALPHAS:
        assert binomial_gof(pvalues, alpha) > 0.5


def test_gof_is_small_for_sample_with_many_tiny_pvalues() -> None:
    pvalues = _seeded_uniform(2000, seed=1)
    # A fifth of the rows gets a p-value below 0.001: about 400 instead of 2 at this level.
    pvalues[:400] *= 1e-3

    assert ks_gof(pvalues) < 1e-10
    for alpha in ALPHAS:
        assert binomial_gof(pvalues, alpha) < 1e-10


def test_gof_does_not_decrease_when_pvalues_are_raised() -> None:
    # The mechanism behind "a conservative rule cannot cause a false alarm": moving p-values up
    # raises neither a count nor D+.
    pvalues = _seeded_uniform(500, seed=2) ** 2
    raised = pvalues.sqrt()
    assert bool((raised >= pvalues).all())

    assert ks_gof(raised) >= ks_gof(pvalues)
    for alpha in ALPHAS:
        assert binomial_gof(raised, alpha) >= binomial_gof(pvalues, alpha)
