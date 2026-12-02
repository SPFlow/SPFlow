"""Tests of the scalar constants of the harmonic combination rules."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from spflow.exceptions import InvalidParameterError, InvalidTypeError
from spflow.zoo.mc.constants import (
    constant_table,
    harmonic_mean_multiplier,
    harmonic_number,
    harmonic_root,
    harmonic_star_inv_c,
    harmonic_star_inv_d,
)
from tests.zoo.mc.mc_test_utils import assert_pvalues_close, load_fixture

pytestmark = [pytest.mark.numerical]

CONSTANT_ROWS = load_fixture()["constants"]["rows"]
ROOT_ROWS = [row for row in CONSTANT_ROWS if row["k"] >= 3]


def _assert_scalar_close(actual: float, expected: float, *, rtol: float, fixture: bool = False) -> None:
    """Compare two Python floats with a purely relative tolerance."""
    assert isinstance(actual, float)
    actual_tensor = torch.tensor([actual], dtype=torch.float64)
    assert_pvalues_close(actual_tensor, [expected], rtol=rtol, exact_zero_one=fixture)


def _root_equation_sides(k: int, y: float) -> tuple[float, float]:
    """Return both sides of ``k * ((y + 1) * log(y + 1) - y) = y^2``."""
    return k * ((y + 1.0) * math.log1p(y) - y), y * y


@pytest.mark.parametrize("row", CONSTANT_ROWS, ids=lambda row: f"k={row['k']}")
def test_harmonic_number_and_multiplier_match_fixture(row):
    _assert_scalar_close(harmonic_number(row["k"]), row["l_k"], rtol=1e-12, fixture=True)
    _assert_scalar_close(harmonic_mean_multiplier(row["k"]), row["a_k"], rtol=1e-12, fixture=True)


@pytest.mark.parametrize("row", ROOT_ROWS, ids=lambda row: f"k={row['k']}")
def test_root_and_star_constants_match_fixture(row):
    k = row["k"]
    _assert_scalar_close(harmonic_root(k), row["y_k"], rtol=1e-12, fixture=True)
    _assert_scalar_close(harmonic_star_inv_c(k), row["inv_c"], rtol=1e-12, fixture=True)
    _assert_scalar_close(harmonic_star_inv_d(k), row["inv_d"], rtol=1e-12, fixture=True)
    _assert_scalar_close(1.0 / harmonic_star_inv_c(k), row["c"], rtol=1e-12, fixture=True)
    _assert_scalar_close(1.0 / harmonic_star_inv_d(k), row["d"], rtol=1e-12, fixture=True)


def test_fixture_covers_all_expected_k():
    assert [row["k"] for row in CONSTANT_ROWS] == [*range(1, 65), 100, 128, 256, 1000]


def test_constants_are_exact_for_one_and_two_children():
    assert harmonic_number(1) == 1.0
    assert harmonic_number(2) == 1.5
    assert harmonic_mean_multiplier(1) == 1.0
    assert harmonic_mean_multiplier(2) == 2.0
    assert harmonic_star_inv_c(1) == 1.0
    assert harmonic_star_inv_c(2) == 2.0


@pytest.mark.parametrize("k", [3, 4, 10, 64, 1000])
def test_harmonic_root_solves_its_equation(k):
    y = harmonic_root(k)
    assert y > 0.0
    left, right = _root_equation_sides(k, y)
    _assert_scalar_close(left, right, rtol=1e-12)


@pytest.mark.parametrize(("k", "expected"), [(3, 2.74564), (10, 4.55978), (100, 7.45868)])
def test_multiplier_matches_published_values(k, expected):
    _assert_scalar_close(harmonic_mean_multiplier(k), expected, rtol=1e-5)


@pytest.mark.parametrize(("k", "expected"), [(3, 0.585), (10, 0.729), (30, 0.798)])
def test_star_ratio_bound_matches_published_values(k, expected):
    _assert_scalar_close(1.0 / harmonic_star_inv_d(k), expected, rtol=1e-3)


@pytest.mark.parametrize("k", [3, 5, 30, 256])
def test_last_star_term_equals_harmonic_mean_multiplier(k):
    # The term m = k of the harmonic* rule is the harmonic-mean rule: 1/c + (k - 1)/d = a_k * k.
    inv_c, inv_d = harmonic_star_inv_c(k), harmonic_star_inv_d(k)
    _assert_scalar_close(inv_c + (k - 1) * inv_d, harmonic_mean_multiplier(k) * k, rtol=1e-12)
    assert 1.0 < inv_d < inv_c


@pytest.mark.parametrize("k", [78031, 100000])
def test_constants_for_large_k_do_not_raise(k):
    # A root bracket that ends at 1e6 has no sign change for k > 78030.
    y = harmonic_root(k)
    assert y > 1e6
    left, right = _root_equation_sides(k, y)
    _assert_scalar_close(left, right, rtol=1e-12)
    assert harmonic_star_inv_c(k) == y + k
    assert math.isfinite(harmonic_mean_multiplier(k))
    assert math.isfinite(harmonic_star_inv_d(k))
    assert math.isfinite(harmonic_number(k))


INVALID_COUNTS = [0, -1, 2.0, "3", True, None, np.int64(0), np.float64(2.0), np.bool_(True)]


@pytest.mark.parametrize("k", INVALID_COUNTS, ids=repr)
@pytest.mark.parametrize("function", [harmonic_number, harmonic_mean_multiplier, harmonic_star_inv_c])
def test_constants_raise_for_invalid_k(function, k):
    with pytest.raises(InvalidParameterError):
        function(k)


@pytest.mark.parametrize("integer_type", [np.int64, np.int32, np.uint8])
@pytest.mark.parametrize("k", [1, 2, 3, 7])
def test_constants_accept_numpy_integers(k, integer_type):
    functions = [harmonic_number, harmonic_mean_multiplier, harmonic_star_inv_c]
    if k >= 3:
        functions += [harmonic_root, harmonic_star_inv_d]

    for function in functions:
        actual = function(integer_type(k))

        # The NumPy integer is converted to the same int, so the same computation gives the value.
        assert type(actual) is float
        assert actual == function(k)


def test_constant_table_accepts_numpy_integers():
    device = torch.tensor(0.0).device
    table = constant_table(
        harmonic_star_inv_d, np.int64(5), dtype=torch.float64, device=device, first=np.int64(3), fill=0.0
    )
    expected = constant_table(harmonic_star_inv_d, 5, dtype=torch.float64, device=device, first=3, fill=0.0)
    assert table.tolist() == expected.tolist()


@pytest.mark.parametrize("k", [0, 1, 2, 3.0])
@pytest.mark.parametrize("function", [harmonic_root, harmonic_star_inv_d])
def test_root_constants_raise_below_three_children(function, k):
    with pytest.raises(InvalidParameterError):
        function(k)


def test_constant_table_has_shape_dtype_and_values():
    device = torch.tensor(0.0).device
    table = constant_table(harmonic_mean_multiplier, 6, dtype=torch.float64, device=device)
    assert table.shape == (7,)
    assert table.dtype == torch.float64
    assert table.device == device
    assert table.tolist() == [1.0] + [harmonic_mean_multiplier(k) for k in range(1, 7)]


def test_constant_table_with_counts_computes_the_counts_that_occur_only():
    device = torch.tensor(0.0).device
    calls: list[int] = []

    def recording(k: int) -> float:
        calls.append(k)
        return harmonic_star_inv_d(k)

    counts = torch.tensor([[7, 0, 2], [3, 7, 9]], device=device)
    table = constant_table(recording, 9, dtype=torch.float64, device=device, first=3, fill=0.0, counts=counts)
    full = constant_table(harmonic_star_inv_d, 9, dtype=torch.float64, device=device, first=3, fill=0.0)

    # Counts below ``first`` are not passed to the function; they keep the fill value.
    assert calls == [3, 7, 9]
    assert table.shape == full.shape
    assert table.dtype == full.dtype
    assert torch.equal(table[counts], full[counts])
    expected = torch.zeros(10, dtype=torch.float64, device=device)
    expected[[3, 7, 9]] = full[[3, 7, 9]]
    assert torch.equal(table, expected)


@pytest.mark.parametrize("dtype", [torch.int8, torch.int16, torch.int32, torch.uint8])
def test_constant_table_accepts_counts_of_every_integer_dtype(dtype):
    device = torch.tensor(0.0).device
    counts = torch.tensor([7, 0, 2, 3, 7, 9], dtype=dtype, device=device)
    table = constant_table(harmonic_number, 9, dtype=torch.float64, device=device, counts=counts)
    full = constant_table(harmonic_number, 9, dtype=torch.float64, device=device)

    assert torch.equal(table[counts.long()], full[counts.long()])


@pytest.mark.parametrize(
    "counts", [torch.tensor([1.0, 2.0]), torch.tensor([True, False])], ids=["float", "bool"]
)
def test_constant_table_raises_for_counts_that_are_no_integers(counts):
    with pytest.raises(InvalidTypeError, match="counts must be an integer tensor"):
        constant_table(harmonic_number, 9, dtype=torch.float64, device=counts.device, counts=counts)


@pytest.mark.parametrize("count", [-1, 10])
def test_constant_table_raises_for_counts_outside_the_table(count):
    counts = torch.tensor([3, count])

    with pytest.raises(InvalidParameterError, match=r"counts must lie in \[0, 9\]"):
        constant_table(harmonic_number, 9, dtype=torch.float64, device=counts.device, counts=counts)


def test_constant_table_with_empty_counts_holds_the_fill_value():
    device = torch.tensor(0.0).device
    counts = torch.empty(0, 5, dtype=torch.long, device=device)
    table = constant_table(harmonic_number, 4, dtype=torch.float64, device=device, fill=0.5, counts=counts)

    assert table.tolist() == [0.5] * 5


def test_constant_table_fills_entries_below_first():
    device = torch.tensor(0.0).device
    table = constant_table(harmonic_star_inv_d, 5, dtype=torch.float64, device=device, first=3, fill=0.0)
    assert table.tolist() == [0.0, 0.0, 0.0] + [harmonic_star_inv_d(k) for k in (3, 4, 5)]


def test_constant_table_is_all_fill_if_max_k_is_below_first():
    device = torch.tensor(0.0).device
    table = constant_table(harmonic_star_inv_d, 1, dtype=torch.float64, device=device, first=3, fill=0.0)
    assert table.tolist() == [0.0, 0.0]
    assert constant_table(harmonic_number, 0, dtype=torch.float64, device=device).tolist() == [1.0]


def test_constant_table_uses_requested_dtype():
    device = torch.tensor(0.0).device
    table = constant_table(harmonic_number, 4, dtype=torch.float32, device=device)
    assert table.dtype == torch.float32
    assert table.shape == (5,)


@pytest.mark.parametrize(("max_k", "first"), [(-1, 1), (2.0, 1), (3, -1), (3, 1.0), (True, 1), (3, False)])
def test_constant_table_raises_for_invalid_arguments(max_k, first):
    device = torch.tensor(0.0).device
    with pytest.raises(InvalidParameterError):
        constant_table(harmonic_number, max_k, dtype=torch.float64, device=device, first=first)
