"""Scalar constants of the harmonic p-value combination rules.

The harmonic rules for ``k`` p-values (Vovk and Wang, 2020, "Combining p-values via averaging"; Vovk,
Wang and Wang, 2022, "Admissible ways of merging p-values under arbitrary dependence") use constants
that depend on ``k`` only:

- ``l_k``, the harmonic number ``1 + 1/2 + ... + 1/k``;
- ``y_k``, the positive root of ``y^2 = k * ((y + 1) * log(y + 1) - y)``, defined for ``k >= 3``;
- ``a_k``, the multiplier of the harmonic mean, with ``a_1 = 1``, ``a_2 = 2`` and
  ``a_k = (y_k + k)^2 / ((y_k + 1) * k)`` for ``k >= 3``;
- ``1/c`` and ``1/d`` of the harmonic* rule, with ``1/c = y_k + k`` and
  ``1/d = (y_k + k) / (y_k + 1)`` for ``k >= 3``.

All functions return Python floats. ``k`` can be an ``int`` or another integer type such as a NumPy
integer; a ``bool`` is rejected. The two expensive quantities, ``l_k`` and ``y_k``, are cached per
``k`` for the lifetime of the process.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import cache
from numbers import Integral

import torch
from scipy.optimize import brentq
from torch import Tensor

from spflow.exceptions import InvalidParameterError, InvalidTypeError

# Bracket of the root search for y_k. The equation also holds at y = 0, so the bracket starts above 0.
# The root grows like k * log(k): the upper end is max(1e6, k^2), because 1e6 alone lies below the
# root for k > 78030, whereas k^2 lies above it for every k >= 3.
_ROOT_BRACKET_LOWER = 1e-6
_ROOT_BRACKET_UPPER = 1e6


def _as_int_at_least(k: int, minimum: int, name: str = "k") -> int:
    """Return ``k`` as an ``int``; raise unless it is an integer (not a ``bool``) of at least ``minimum``.

    Integer types other than ``int``, such as NumPy integers, are converted, so that every caller and
    every cache of this module works with a plain ``int``.
    """
    # A bool is an Integral, but as a count it is a mistake of the caller.
    if isinstance(k, bool) or not isinstance(k, Integral) or k < minimum:
        raise InvalidParameterError(f"{name} must be an integer >= {minimum}, got {k!r}.")
    return int(k)


@cache
def _harmonic_number(k: int) -> float:
    """Return ``l_k`` for a validated ``k``."""
    return math.fsum(1.0 / j for j in range(1, k + 1))


def _root_equation(y: float, k: int) -> float:
    """Return ``y^2 - k * ((y + 1) * log(y + 1) - y)``, which is zero at ``y_k``."""
    return y * y - k * ((y + 1.0) * math.log(y + 1.0) - y)


@cache
def _harmonic_root(k: int) -> float:
    """Return ``y_k`` for a validated ``k``."""
    upper = max(_ROOT_BRACKET_UPPER, float(k) * float(k))
    return float(brentq(_root_equation, _ROOT_BRACKET_LOWER, upper, args=(k,)))


def harmonic_number(k: int) -> float:
    """Return the harmonic number ``l_k = 1 + 1/2 + ... + 1/k``.

    Args:
        k: Number of p-values, at least 1.

    Returns:
        The harmonic number ``l_k``.

    Raises:
        InvalidParameterError: If ``k`` is not an integer of at least 1.
    """
    return _harmonic_number(_as_int_at_least(k, 1))


def harmonic_root(k: int) -> float:
    """Return ``y_k``, the positive root of ``y^2 = k * ((y + 1) * log(y + 1) - y)``.

    Args:
        k: Number of p-values, at least 3. For ``k <= 2`` the equation has no positive root.

    Returns:
        The root ``y_k``.

    Raises:
        InvalidParameterError: If ``k`` is not an integer of at least 3.
    """
    return _harmonic_root(_as_int_at_least(k, 3))


def harmonic_mean_multiplier(k: int) -> float:
    """Return ``a_k``, the multiplier that makes the harmonic mean of ``k`` p-values a valid p-value.

    ``a_k * (harmonic mean)`` is a valid p-value under any dependence between the ``k`` p-values.
    ``a_k`` is the full multiplier; it is not multiplied by ``log(k)``.

    Args:
        k: Number of p-values, at least 1.

    Returns:
        ``1`` for ``k = 1``, ``2`` for ``k = 2`` and ``(y_k + k)^2 / ((y_k + 1) * k)`` for ``k >= 3``.

    Raises:
        InvalidParameterError: If ``k`` is not an integer of at least 1.
    """
    k = _as_int_at_least(k, 1)
    if k <= 2:
        return float(k)
    y = _harmonic_root(k)
    return (y + k) ** 2 / ((y + 1.0) * k)


def harmonic_star_inv_c(k: int) -> float:
    """Return ``1/c`` of the harmonic* rule, the factor of the smallest of ``k`` p-values.

    Args:
        k: Number of p-values, at least 1.

    Returns:
        ``1`` for ``k = 1``, ``2`` for ``k = 2`` and ``y_k + k`` for ``k >= 3``.

    Raises:
        InvalidParameterError: If ``k`` is not an integer of at least 1.
    """
    k = _as_int_at_least(k, 1)
    if k <= 2:
        return float(k)
    return _harmonic_root(k) + k


def harmonic_star_inv_d(k: int) -> float:
    """Return ``1/d`` of the harmonic* rule.

    ``d`` is also the smallest possible ratio of the harmonic* p-value to the harmonic-mean p-value.

    Args:
        k: Number of p-values, at least 3.

    Returns:
        ``(y_k + k) / (y_k + 1)``.

    Raises:
        InvalidParameterError: If ``k`` is not an integer of at least 3.
    """
    k = _as_int_at_least(k, 3)
    y = _harmonic_root(k)
    return (y + k) / (y + 1.0)


def constant_table(
    function: Callable[[int], float],
    max_k: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
    first: int = 1,
    fill: float = 1.0,
    counts: Tensor | None = None,
) -> Tensor:
    """Tabulate a constant for ``k = 0, ..., max_k`` so that a tensor of counts can index it.

    Args:
        function: Constant function of this module, called with every ``k`` from ``first`` to
            ``max_k``.
        max_k: Largest ``k`` of the table.
        dtype: Data type of the table.
        device: Device of the table.
        first: Smallest ``k`` for which ``function`` is defined.
        fill: Value of the entries below ``first``, where the constant is not defined.
        counts: Integer tensor with the counts in ``[0, max_k]`` that will index the table. If given,
            ``function`` is called for the counts that occur only, and every other entry holds
            ``fill``. For a node with many children and few different counts this avoids most of
            the evaluations of the constant.

    Returns:
        Tensor of shape ``(max_k + 1,)`` whose entry ``k`` is ``function(k)`` for ``k >= first`` (with
        ``counts``: for every ``k >= first`` among the counts) and ``fill`` otherwise.

    Raises:
        InvalidParameterError: If ``max_k`` or ``first`` is not a non-negative integer, or if a count
            lies outside ``[0, max_k]``.
        InvalidTypeError: If ``counts`` is not an integer tensor.
    """
    max_k = _as_int_at_least(max_k, 0, "max_k")
    first = _as_int_at_least(first, 0, "first")
    if counts is None:
        values = [float(fill)] * min(first, max_k + 1)
        values.extend(function(k) for k in range(first, max_k + 1))
        return torch.tensor(values, dtype=dtype, device=device)
    if counts.is_floating_point() or counts.is_complex() or counts.dtype == torch.bool:
        raise InvalidTypeError(f"counts must be an integer tensor, got dtype {counts.dtype}.")
    counts = counts.reshape(-1).long()
    if counts.numel() > 0 and (int(counts.min()) < 0 or int(counts.max()) > max_k):
        raise InvalidParameterError(
            f"counts must lie in [0, {max_k}], got values from {int(counts.min())} to {int(counts.max())}."
        )
    occurs = torch.zeros(max_k + 1, dtype=torch.bool, device=counts.device)
    occurs[counts] = True
    needed = [k for k in occurs.nonzero().reshape(-1).tolist() if k >= first]
    table = torch.full((max_k + 1,), float(fill), dtype=dtype, device=device)
    if needed:
        table[needed] = torch.tensor([function(k) for k in needed], dtype=dtype, device=device)
    return table
