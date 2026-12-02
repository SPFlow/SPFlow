"""Shared helpers for the Membership Circuit tests."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import torch
from scipy import optimize, special
from torch import Tensor

from spflow.meta.data.scope import Scope
from spflow.modules.leaves.normal import Normal
from spflow.modules.module import Module
from spflow.modules.products.product import Product
from spflow.modules.sums.sum import Sum

FIXTURES_DIR = Path(__file__).parent / "fixtures"
FIXTURE_PATH = FIXTURES_DIR / "mc_reference_fixtures.json"

# Fixture rule keys. The fixture uses its own names, which differ from the rules' ``name`` attributes.
SUM_RULE_KEYS = ("AM_k", "AM_sqrtW", "maxP")
PRODUCT_RULE_KEYS = ("Fisher", "Bonferroni", "Simes", "HMean", "HMean_star", "HMean_grid", "maxP")


def load_fixture() -> dict[str, Any]:
    """Load the reference fixtures of the Membership Circuits research code."""
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def nan_tensor(values: Any) -> Tensor:
    """Convert nested lists to a ``float64`` tensor; ``None`` (JSON ``null``) becomes NaN."""

    def convert(value: Any) -> Any:
        if isinstance(value, list):
            return [convert(item) for item in value]
        return float("nan") if value is None else float(value)

    return torch.tensor(convert(values), dtype=torch.float64)


def sum_rule(key: str):
    """Return the sum rule that a fixture key names."""
    from spflow.zoo.mc.combination import ArithmeticMeanK, ArithmeticMeanSqrtW, MaxP

    return {"AM_k": ArithmeticMeanK, "AM_sqrtW": ArithmeticMeanSqrtW, "maxP": MaxP}[key]()


def product_rule(key: str):
    """Return the product rule that a fixture key names."""
    from spflow.zoo.mc.combination import (
        Bonferroni,
        Fisher,
        GridHarmonic,
        HarmonicMean,
        HarmonicMeanStar,
        MaxP,
        Simes,
    )

    return {
        "Fisher": Fisher,
        "Bonferroni": Bonferroni,
        "Simes": Simes,
        "HMean": HarmonicMean,
        "HMean_star": HarmonicMeanStar,
        "HMean_grid": GridHarmonic,
        "maxP": MaxP,
    }[key]()


def assert_pvalues_close(
    actual: Tensor,
    expected: Any,
    *,
    rtol: float,
    exact_zero_one: bool = False,
) -> None:
    """Compare p-values with a purely relative tolerance.

    Many expected values are far below 1e-10, so an absolute tolerance would accept everything.

    Args:
        actual: Computed p-values.
        expected: Expected p-values (tensor or nested lists; ``None`` becomes NaN).
        rtol: Relative tolerance.
        exact_zero_one: If ``True``, expected values that are exactly 0 or exactly 1 must be matched
            exactly. Use it for comparisons against fixture values only.
    """
    if not isinstance(expected, Tensor):
        expected = nan_tensor(expected)
    expected = expected.to(dtype=torch.float64, device=actual.device)
    if exact_zero_one:
        exact = (expected == 0.0) | (expected == 1.0)
        assert torch.equal(actual[exact], expected[exact])
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=0.0, equal_nan=True)


@contextmanager
def default_dtype(dtype: torch.dtype) -> Iterator[None]:
    """Temporarily set the default dtype, for models that create buffers in the default dtype."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


# ----------------------------------------------------------------------------------------------------------
# The circuit of the fixture section ``circuit``
# ----------------------------------------------------------------------------------------------------------


def build_fixture_circuit(structure: dict[str, Any] | None = None) -> Module:
    """Build the SPFlow circuit that a JSON ``structure`` of the fixture section ``circuit`` describes.

    Every parameter is an explicit ``float64`` tensor: a model that is built in ``float32`` and cast
    afterwards carries the rounding of its parameters into the p-values.

    Args:
        structure: Nested dictionaries with the node types ``"gaussian"`` (keys ``scope``, ``mean``,
            ``stdev``), ``"product"`` (key ``children``) and ``"sum"`` (keys ``weights``, ``children``).
            ``None`` selects the structure of the fixture.

    Returns:
        The root module: ``Normal`` leaves with one node each, ``Product`` and ``Sum`` over the list of
        their children.
    """
    if structure is None:
        structure = load_fixture()["circuit"]["structure"]
    kind = structure["type"]
    if kind == "gaussian":
        return Normal(
            scope=Scope([structure["scope"]]),
            loc=torch.tensor([[[structure["mean"]]]], dtype=torch.float64),
            scale=torch.tensor([[[structure["stdev"]]]], dtype=torch.float64),
        )
    children = [build_fixture_circuit(child) for child in structure["children"]]
    if kind == "product":
        return Product(inputs=children)
    if kind == "sum":
        return Sum(inputs=children, weights=torch.tensor(structure["weights"], dtype=torch.float64))
    raise ValueError(f"Unknown node type '{kind}' in the structure of a fixture circuit.")


# ----------------------------------------------------------------------------------------------------------
# Plain-python reference of the pass over such a structure
#
# It uses math, fractions and scipy only. It must stay independent of spflow.zoo.mc.combination,
# spflow.zoo.mc.constants and spflow.zoo.mc.inference, because it is the oracle for them. The formulas
# are those of the reference implementation that produced the fixture file.
# ----------------------------------------------------------------------------------------------------------

# Lower limit of a leaf p-value, and of an input of the logarithm and of the reciprocal in the rules.
REFERENCE_FLOOR = 1e-300


def reference_harmonic_number(k: int) -> Fraction:
    """Return ``l_k = 1 + 1/2 + ... + 1/k`` as an exact fraction."""
    return sum((Fraction(1, j) for j in range(1, k + 1)), Fraction(0))


def reference_harmonic_root(k: int) -> float:
    """Return the root ``y > 0`` of ``y^2 = k ((y + 1) ln(y + 1) - y)``, which exists for ``k >= 3``."""

    def equation(y: float) -> float:
        return y * y - k * ((y + 1.0) * math.log1p(y) - y)

    # y = 0 solves the equation too, so the bracket starts above it.
    return float(optimize.brentq(equation, 1e-6, 1e6, xtol=1e-15, rtol=1e-15))


def reference_harmonic_multiplier(k: int) -> float:
    """Return the multiplier ``a_k`` of the harmonic mean rule (``a_1 = 1``, ``a_2 = 2``)."""
    if k <= 2:
        return float(k)
    y = reference_harmonic_root(k)
    return (y + k) ** 2 / ((y + 1.0) * k)


def _reference_fisher(p: list[float]) -> float:
    half_statistic = -math.fsum(math.log(max(value, REFERENCE_FLOOR)) for value in p)
    return float(special.gammaincc(len(p), half_statistic))


def _reference_bonferroni(p: list[float]) -> float:
    return len(p) * min(p)


def _reference_simes(p: list[float]) -> float:
    return min(len(p) / rank * value for rank, value in enumerate(sorted(p), start=1))


def _reference_harmonic_mean(p: list[float]) -> float:
    k = len(p)
    return reference_harmonic_multiplier(k) * k / math.fsum(1.0 / max(value, REFERENCE_FLOOR) for value in p)


def _reference_harmonic_star(p: list[float]) -> float:
    k = len(p)
    ordered = sorted(p)
    if ordered[0] == 0.0:
        return 0.0
    if k == 2:
        return min(2.0 * ordered[0], 1.0)
    y = reference_harmonic_root(k)
    inv_c, inv_d = y + k, (y + k) / (y + 1.0)
    best = ordered[0] * inv_c
    reciprocals = 1.0 / ordered[0]
    for m in range(2, k + 1):
        reciprocals += 1.0 / ordered[m - 1]
        best = min(best, (inv_c + (m - 1) * inv_d) / reciprocals)
    return min(best, 1.0)


def _reference_grid_harmonic(p: list[float]) -> float:
    """Return the smallest candidate ``k l_k p_j / i`` that is inside, in exact rational arithmetic."""
    k = len(p)
    if min(p) == 0.0:
        return 0.0
    harmonic = reference_harmonic_number(k)
    scaled = [k * harmonic * Fraction(value) for value in p]
    for epsilon in sorted({value / divisor for value in scaled for divisor in range(1, k + 1)}):
        # The indicator l_k p_i <= epsilon of the definition is the same as steps <= k.
        steps = [math.ceil(value / epsilon) for value in scaled]
        if sum(Fraction(1, step) for step in steps if step <= k) >= 1:
            return min(float(epsilon), 1.0)
    raise AssertionError("The largest candidate, k l_k max(p), is always inside.")


# Product rules by fixture key, for at least two observed children; the results are not clipped.
REFERENCE_PRODUCT_RULES: dict[str, Callable[[list[float]], float]] = {
    "Fisher": _reference_fisher,
    "Bonferroni": _reference_bonferroni,
    "Simes": _reference_simes,
    "HMean": _reference_harmonic_mean,
    "HMean_star": _reference_harmonic_star,
    "HMean_grid": _reference_grid_harmonic,
    "maxP": max,
}


def reference_product_rule(key: str, p: Sequence[float]) -> float:
    """Merge the p-values of the observed children of one product node, without clipping.

    Args:
        key: Fixture key of the product rule, one of ``PRODUCT_RULE_KEYS``.
        p: P-values of the observed children; at least one. A single one is returned unchanged.
    """
    values = [float(value) for value in p]
    if len(values) == 1:
        return values[0]
    return REFERENCE_PRODUCT_RULES[key](values)


def _reference_am_k(p: list[float], weights: list[float]) -> float:
    return len(p) * math.fsum(weight * value for weight, value in zip(weights, p))


def _reference_am_sqrtw(p: list[float], weights: list[float]) -> float:
    # c * sum(a_i p_i) with a_i = sqrt(w_i) / S and c = S^2, where S = sum(sqrt(w_i)).
    roots = [math.sqrt(weight) for weight in weights]
    return math.fsum(roots) * math.fsum(root * value for root, value in zip(roots, p))


def _reference_max_p(p: list[float], weights: list[float]) -> float:
    return max(p)


# Sum rules by fixture key, as functions of the p-values and the normalized weights; not clipped.
REFERENCE_SUM_RULES: dict[str, Callable[[list[float], list[float]], float]] = {
    "AM_k": _reference_am_k,
    "AM_sqrtW": _reference_am_sqrtw,
    "maxP": _reference_max_p,
}


def reference_sum_rule(key: str, p: Sequence[float], weights: Sequence[float]) -> float:
    """Merge the p-values of all children of one sum node, without clipping.

    Args:
        key: Fixture key of the sum rule, one of ``SUM_RULE_KEYS``.
        p: P-values of the children.
        weights: Positive weights of the children; they are normalized here.
    """
    total = math.fsum(weights)
    return REFERENCE_SUM_RULES[key]([float(value) for value in p], [weight / total for weight in weights])


def reference_normal_pvalue(x: float, mean: float, stdev: float, side: str) -> float:
    """Return the p-value of ``x`` at a Normal leaf for the side ``"left"``, ``"right"`` or ``"both"``."""
    z = (x - mean) / (stdev * math.sqrt(2.0))
    left, right = 0.5 * math.erfc(-z), 0.5 * math.erfc(z)
    p = {"left": left, "right": right, "both": 2.0 * min(left, right)}[side]
    return min(max(p, REFERENCE_FLOOR), 1.0)


def reference_circuit_pvalue(
    structure: dict[str, Any],
    row: Sequence[float | None],
    *,
    side: str,
    sum_key: str,
    product_key: str,
    empty_product: Literal["missing", "one"],
) -> float:
    """Compute the root p-value of one row by a recursion over the JSON ``structure`` of a circuit.

    A leaf with a missing value is missing. A product node merges its observed children only, with their
    number as ``k``, and returns a single observed child unchanged. A sum node is missing if all its
    children are missing and merges all of them otherwise. Every inner node clips to ``[0, 1]`` and a
    missing root gives 1.

    Args:
        structure: Circuit as in :func:`build_fixture_circuit`.
        row: Values of the variables; ``None`` or NaN marks a missing value.
        side: Test side of the leaves, ``"left"``, ``"right"`` or ``"both"``.
        sum_key: Fixture key of the sum rule.
        product_key: Fixture key of the product rule.
        empty_product: What a product node without an observed child returns. ``"missing"`` is the
            marginal semantics of ``spflow.zoo.mc``: the node is missing, so its parent does not count
            it. ``"one"`` is the semantics of the research code that wrote the fixture: the node
            returns 1 and its parent counts it as an observed child.

    Returns:
        The p-value of the root.

    Raises:
        ValueError: If ``empty_product`` or a node type is unknown, or if only some of the children of a
            sum node are missing (the circuit is not smooth).
    """
    if empty_product not in ("missing", "one"):
        raise ValueError(f"empty_product must be 'missing' or 'one', got '{empty_product}'.")

    def evaluate(node: dict[str, Any]) -> float | None:
        kind = node["type"]
        if kind == "gaussian":
            value = row[node["scope"]]
            if value is None or math.isnan(value):
                return None
            return reference_normal_pvalue(float(value), node["mean"], node["stdev"], side)
        children = [evaluate(child) for child in node["children"]]
        observed = [child for child in children if child is not None]
        if kind == "product":
            if not observed:
                return None if empty_product == "missing" else 1.0
            return min(max(reference_product_rule(product_key, observed), 0.0), 1.0)
        if kind == "sum":
            if not observed:
                return None
            if len(observed) != len(children):
                raise ValueError("Only some of the children of a sum node are missing: it is not smooth.")
            return min(max(reference_sum_rule(sum_key, observed, node["weights"]), 0.0), 1.0)
        raise ValueError(f"Unknown node type '{kind}' in the structure of a fixture circuit.")

    root = evaluate(structure)
    return 1.0 if root is None else root
