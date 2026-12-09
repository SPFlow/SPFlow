"""Tests of the scalar constants of the harmonic combination rules.

Oracles: the fixture rows of the research code, the published values and the defining equations.
"""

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
from tests.zoo.mc.mc_test_utils import (
    assert_no_failures,
    assert_pvalues_close,
    collect_failures,
    load_fixture,
)

pytestmark = [pytest.mark.numerical]

CONSTANT_ROWS = load_fixture()["constants"]["rows"]


def _assert_scalar_close(actual: float, expected: float, *, rtol: float, fixture: bool = False) -> None:
    """Compare two Python floats with a purely relative tolerance."""
    assert isinstance(actual, float)
    assert_pvalues_close(
        torch.tensor([actual], dtype=torch.float64), [expected], rtol=rtol, exact_zero_one=fixture
    )


def _root_equation_sides(k: int, y: float) -> tuple[float, float]:
    """Return both sides of ``k * ((y + 1) * log(y + 1) - y) = y^2``."""
    return k * ((y + 1.0) * math.log1p(y) - y), y * y


def _table(function, max_k: int, **kwargs) -> torch.Tensor:
    """Build a float64 constant table on the default device."""
    return constant_table(function, max_k, dtype=torch.float64, device=torch.tensor(0.0).device, **kwargs)


def test_constants_match_fixture():
    assert [row["k"] for row in CONSTANT_ROWS] == [*range(1, 65), 100, 128, 256, 1000]
    for row in CONSTANT_ROWS:
        k = row["k"]
        _assert_scalar_close(harmonic_number(k), row["l_k"], rtol=1e-12, fixture=True)
        _assert_scalar_close(harmonic_mean_multiplier(k), row["a_k"], rtol=1e-12, fixture=True)
        if k >= 3:
            _assert_scalar_close(harmonic_root(k), row["y_k"], rtol=1e-12, fixture=True)
            _assert_scalar_close(harmonic_star_inv_c(k), row["inv_c"], rtol=1e-12, fixture=True)
            _assert_scalar_close(harmonic_star_inv_d(k), row["inv_d"], rtol=1e-12, fixture=True)
            _assert_scalar_close(1.0 / harmonic_star_inv_c(k), row["c"], rtol=1e-12, fixture=True)
            _assert_scalar_close(1.0 / harmonic_star_inv_d(k), row["d"], rtol=1e-12, fixture=True)


def test_constants_are_exact_for_one_and_two_children():
    assert [harmonic_number(1), harmonic_number(2)] == [1.0, 1.5]
    assert [harmonic_mean_multiplier(1), harmonic_mean_multiplier(2)] == [1.0, 2.0]
    assert [harmonic_star_inv_c(1), harmonic_star_inv_c(2)] == [1.0, 2.0]


def test_harmonic_root_solves_its_equation():
    for k in [3, 4, 10, 64, 1000]:
        y = harmonic_root(k)
        assert y > 0.0
        _assert_scalar_close(*_root_equation_sides(k, y), rtol=1e-12)


def test_published_values():
    for k, expected in [(3, 2.74564), (10, 4.55978), (100, 7.45868)]:
        _assert_scalar_close(harmonic_mean_multiplier(k), expected, rtol=1e-5)
    for k, expected in [(3, 0.585), (10, 0.729), (30, 0.798)]:
        _assert_scalar_close(1.0 / harmonic_star_inv_d(k), expected, rtol=1e-3)


def test_last_star_term_equals_harmonic_mean_multiplier():
    # The term m = k of the harmonic* rule is the harmonic-mean rule: 1/c + (k - 1)/d = a_k * k.
    for k in [3, 5, 30, 256]:
        inv_c, inv_d = harmonic_star_inv_c(k), harmonic_star_inv_d(k)
        _assert_scalar_close(inv_c + (k - 1) * inv_d, harmonic_mean_multiplier(k) * k, rtol=1e-12)
        assert 1.0 < inv_d < inv_c


def test_constants_for_large_k_do_not_raise():
    # A root bracket that ends at 1e6 has no sign change for k > 78030.
    for k in [78031, 100000]:
        y = harmonic_root(k)
        assert y > 1e6
        _assert_scalar_close(*_root_equation_sides(k, y), rtol=1e-12)
        assert harmonic_star_inv_c(k) == y + k
        assert all(
            math.isfinite(f(k)) for f in (harmonic_mean_multiplier, harmonic_star_inv_d, harmonic_number)
        )


def test_constants_raise_for_invalid_k():
    failures = []
    invalid_counts = [0, -1, 2.0, "3", True, None, np.int64(0), np.float64(2.0), np.bool_(True)]
    for function in [harmonic_number, harmonic_mean_multiplier, harmonic_star_inv_c]:
        for k in invalid_counts:
            with collect_failures(failures, f"{function.__name__}({k!r})"):
                with pytest.raises(InvalidParameterError):
                    function(k)
    assert_no_failures(failures)
    for function in [harmonic_root, harmonic_star_inv_d]:
        for k in [0, 2, 3.0]:
            with pytest.raises(InvalidParameterError):
                function(k)


def test_constants_accept_numpy_integers():
    for integer_type in [np.int64, np.uint8]:
        for k in [2, 7]:
            for function in [harmonic_number, harmonic_mean_multiplier, harmonic_star_inv_c]:
                assert type(function(integer_type(k))) is float
                assert function(integer_type(k)) == function(k)
    assert harmonic_root(np.int32(7)) == harmonic_root(7)
    assert harmonic_star_inv_d(np.int32(7)) == harmonic_star_inv_d(7)
    table = _table(harmonic_star_inv_d, np.int64(5), first=np.int64(3), fill=0.0)
    assert table.tolist() == _table(harmonic_star_inv_d, 5, first=3, fill=0.0).tolist()


def test_constant_table_has_shape_dtype_and_values():
    table = _table(harmonic_mean_multiplier, 6)
    assert table.shape == (7,)
    assert table.dtype == torch.float64
    assert table.device == torch.tensor(0.0).device
    assert table.tolist() == [1.0] + [harmonic_mean_multiplier(k) for k in range(1, 7)]
    assert constant_table(harmonic_number, 4, dtype=torch.float32, device=table.device).dtype == torch.float32


def test_constant_table_fills_entries_below_first():
    table = _table(harmonic_star_inv_d, 5, first=3, fill=0.0)
    assert table.tolist() == [0.0, 0.0, 0.0] + [harmonic_star_inv_d(k) for k in (3, 4, 5)]
    assert _table(harmonic_star_inv_d, 1, first=3, fill=0.0).tolist() == [0.0, 0.0]
    assert _table(harmonic_number, 0).tolist() == [1.0]


def test_constant_table_with_counts_computes_the_counts_that_occur_only():
    calls: list[int] = []

    def recording(k: int) -> float:
        calls.append(k)
        return harmonic_star_inv_d(k)

    device = torch.tensor(0.0).device
    counts = torch.tensor([[7, 0, 2], [3, 7, 9]], device=device)
    table = _table(recording, 9, first=3, fill=0.0, counts=counts)
    full = _table(harmonic_star_inv_d, 9, first=3, fill=0.0)

    # Counts below ``first`` are not passed to the function; they keep the fill value.
    assert calls == [3, 7, 9]
    expected = torch.zeros(10, dtype=torch.float64, device=device)
    expected[[3, 7, 9]] = full[[3, 7, 9]]
    assert torch.equal(table, expected)

    for dtype in [torch.int8, torch.uint8]:
        small = torch.tensor([7, 0, 2, 3, 7, 9], dtype=dtype, device=device)
        table = _table(harmonic_number, 9, counts=small)
        assert torch.equal(table[small.long()], _table(harmonic_number, 9)[small.long()]), dtype

    empty = torch.empty(0, 5, dtype=torch.long, device=device)
    assert _table(harmonic_number, 4, fill=0.5, counts=empty).tolist() == [0.5] * 5


def test_constant_table_raises_for_invalid_arguments():
    for counts in [torch.tensor([1.0, 2.0]), torch.tensor([True, False])]:
        with pytest.raises(InvalidTypeError, match="counts must be an integer tensor"):
            _table(harmonic_number, 9, counts=counts)
    for count in [-1, 10]:
        with pytest.raises(InvalidParameterError, match=r"counts must lie in \[0, 9\]"):
            _table(harmonic_number, 9, counts=torch.tensor([3, count]))
    for max_k, first in [(-1, 1), (2.0, 1), (3, -1), (3, 1.0), (True, 1), (3, False)]:
        with pytest.raises(InvalidParameterError):
            _table(harmonic_number, max_k, first=first)
