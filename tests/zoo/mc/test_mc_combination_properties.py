"""Property tests of the combination rules.

No test in this file reads the fixture. The references are closed forms, exact rational arithmetic,
SciPy, a second definition of the same quantity, or the rule itself on a rearranged input.
"""

from __future__ import annotations

import itertools
import math
from fractions import Fraction

import numpy as np
import pytest
import torch
from scipy import special
from torch import Tensor

from spflow.exceptions import InvalidParameterError, InvalidTypeError, ShapeError
from spflow.zoo.mc.combination import (
    ArithmeticMeanK,
    ArithmeticMeanSqrtW,
    Bonferroni,
    Fisher,
    GridHarmonic,
    HarmonicMean,
    HarmonicMeanStar,
    MaxP,
    ProductCombination,
    PValueCombination,
    Simes,
    SumCombination,
    SumNodeContext,
    WeightedArithmeticMean,
    am_k_coefficients,
    am_sqrtw_coefficients,
)
from spflow.zoo.mc.constants import (
    harmonic_mean_multiplier,
    harmonic_number,
    harmonic_star_inv_c,
    harmonic_star_inv_d,
)
from tests.zoo.mc.mc_test_utils import (
    PRODUCT_RULE_KEYS,
    SUM_RULE_KEYS,
    assert_pvalues_close,
    product_rule,
    sum_rule,
)

pytestmark = [pytest.mark.numerical]

PRODUCT_ONLY_KEYS = tuple(key for key in PRODUCT_RULE_KEYS if key != "maxP")
# Rules that claim validity under any dependence between the children of a product node.
ANY_DEPENDENCE_KEYS = ("Bonferroni", "HMean", "HMean_star", "HMean_grid", "maxP")
MONOTONICITY_SLACK = 1e-12
GRID_SIZE = 200_000
LEVELS = (0.01, 0.05, 0.1)


# --------------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------------


def _default_device() -> torch.device:
    """Return the default device, which the root conftest may set to CUDA."""
    return torch.empty(0).device


def _generator(seed: int) -> torch.Generator:
    """Return a seeded CPU generator, so that the inputs are the same on every test device."""
    return torch.Generator(device="cpu").manual_seed(seed)


def _uniform(shape: tuple[int, ...], generator: torch.Generator) -> Tensor:
    """Draw ``float64`` uniforms on the CPU."""
    return torch.rand(shape, generator=generator, dtype=torch.float64, device="cpu")


def _random_pvalues(shape: tuple[int, ...], seed: int) -> Tensor:
    """Return seeded p-values on the default device: half uniform, half log-uniform down to 1e-12."""
    generator = _generator(seed)
    uniform = _uniform(shape, generator)
    log_uniform = 10.0 ** (-12.0 * _uniform(shape, generator))
    return torch.where(_uniform(shape, generator) < 0.5, uniform, log_uniform).to(_default_device())


def _random_mask(shape: tuple[int, ...], seed: int) -> Tensor:
    """Return a seeded boolean mask on the default device with about 70 percent ``True``."""
    return (_uniform(shape, _generator(seed)) < 0.7).to(_default_device())


def _random_weights(shape: tuple[int, ...], seed: int) -> Tensor:
    """Return seeded mixture weights on the default device, normalized along the last axis."""
    logits = 2.0 * torch.randn(shape, generator=_generator(seed), dtype=torch.float64, device="cpu")
    return torch.softmax(logits, dim=-1).to(_default_device())


def _monotonicity_pair(shape: tuple[int, int], seed: int) -> tuple[Tensor, Tensor]:
    """Return p-values and a copy in which one entry per row is raised by a factor in (1 + 1e-6, 2]."""
    generator = _generator(seed)
    p = _random_pvalues(shape, seed + 1)
    column = torch.randint(shape[-1], (shape[0], 1), generator=generator, device="cpu").to(p.device)
    factor = (1.0 + 10.0 ** (-6.0 * _uniform((shape[0], 1), generator))).to(p.device)
    # Halving first keeps the raised entry inside [0, 1] without a clip that could shrink the step.
    lowered = 0.5 * p.gather(-1, column)
    return p.scatter(-1, column, lowered), p.scatter(-1, column, lowered * factor)


def _harmonic_mean(p: Tensor) -> Tensor:
    """Return the harmonic mean along the last axis."""
    return p.shape[-1] / p.reciprocal().sum(-1)


def _fisher_reference(p: Tensor) -> Tensor:
    """Return Fisher's p-value from the upper incomplete gamma function of SciPy."""
    values = p.detach().cpu().numpy()
    half_statistic = -np.log(values).sum(-1)
    return torch.from_numpy(special.gammaincc(values.shape[-1], half_statistic))


def _exact_grid_harmonic(values: list[float]) -> Fraction:
    """Return the grid harmonic p-value by exact enumeration.

    The infimum of the set of ``eps`` that are inside is the smallest candidate
    ``eps = k * l_k * p_j / i`` that is inside.
    """
    k = len(values)
    p = [Fraction(value) for value in values]
    harmonic = sum(Fraction(1, j) for j in range(1, k + 1))

    def inside(eps: Fraction) -> bool:
        terms = (Fraction(1, math.ceil(k * harmonic * p_i / eps)) for p_i in p if harmonic * p_i <= eps)
        return sum(terms, Fraction(0)) >= 1

    candidates = sorted({k * harmonic * p_j / i for p_j in p for i in range(1, k + 1)})
    smallest = next((eps for eps in candidates if inside(eps)), Fraction(1))
    return min(smallest, Fraction(1))


def _grid_harmonic_inputs(num_children: int, seed: int) -> Tensor:
    """Return CPU inputs for the comparison with the exact enumeration, with and without ties."""
    generator = _generator(seed)
    rows = 12
    uniform = _uniform((rows, num_children), generator)
    log_uniform = 10.0 ** (-8.0 * _uniform((rows, num_children), generator))
    # Multiples of a common base: the unit fractions at the threshold then sum to exactly 1, where a
    # floating-point sum can fall just below 1.
    base = 10.0 ** (-6.0 * _uniform((rows, 1), generator))
    multiples = torch.randint(1, 7, (rows, num_children), generator=generator, device="cpu")
    common_base = (base * multiples).clamp_max(1.0)
    dyadic = torch.randint(1, 5, (rows, num_children), generator=generator, device="cpu").to(torch.float64)
    equal = (0.2 * _uniform((4, 1), generator)).expand(4, num_children)
    return torch.cat([uniform, log_uniform, common_base, dyadic / 64.0, equal])


def _exact_harmonic_mean_star(values: list[float]) -> Fraction:
    """Return the harmonic* p-value of three or more inputs from its formula in exact arithmetic.

    Only the two constants are floating-point numbers; no sum of reciprocals can overflow.
    """
    k = len(values)
    p = sorted(Fraction(value) for value in values)
    inv_c, inv_d = Fraction(harmonic_star_inv_c(k)), Fraction(harmonic_star_inv_d(k))
    terms = [(inv_c + (m - 1) * inv_d) / sum(1 / p_j for p_j in p[:m]) for m in range(1, k + 1)]
    return min(*terms, Fraction(1))


def _slot_ranks(shape: tuple[int, ...], seed: int) -> Tensor:
    """Return a seeded random order of the children of each row on the CPU: ranks ``0, ..., K - 1``."""
    return _uniform(shape, _generator(seed)).argsort(-1).argsort(-1)


def _uniform_grid() -> Tensor:
    """Return ``u_i = (i + 0.5) / n``, a deterministic stand-in for a Uniform(0, 1) sample."""
    index = torch.arange(GRID_SIZE, dtype=torch.float64, device=_default_device())
    return (index + 0.5) / GRID_SIZE


def _antithetic_pair(bound: float) -> Tensor:
    """Return ``(U1, U2)`` with ``U2 = bound - U1`` on ``{U1 <= bound}`` and ``U2 = U1`` otherwise.

    Both columns are uniform, and below ``bound`` they are perfectly negatively dependent.
    """
    u = _uniform_grid()
    return torch.stack([u, torch.where(u <= bound, bound - u, u)], dim=-1)


def _rejections(pvalues: Tensor, level: float) -> int:
    """Count the rows that are rejected at ``level``."""
    return int((pvalues <= level).sum())


def _am_minw_coefficients(weights: Tensor, context: SumNodeContext) -> tuple[Tensor, Tensor]:
    """User-defined coefficients ``a = w`` and ``c = 1 / min(w)``, a valid choice."""
    return weights, 1.0 / weights.amin(-1)


def _old_adaptive_coefficients(weights: Tensor, context: SumNodeContext) -> tuple[Tensor, Tensor]:
    """Old default of the research code: ``a = w`` and ``c = min(2, 1 / max(w))``, not valid."""
    return weights, (1.0 / weights.amax(-1)).clamp_max(2.0)


def _weights(values: list[float]) -> Tensor:
    """Return a ``float64`` weight vector on the default device."""
    return torch.tensor(values, dtype=torch.float64, device=_default_device())


# --------------------------------------------------------------------------------------------------
# Roles and names
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("key", PRODUCT_ONLY_KEYS)
def test_product_rule_is_not_a_sum_rule(key):
    rule = product_rule(key)

    assert isinstance(rule, ProductCombination)
    assert not isinstance(rule, SumCombination)


@pytest.mark.parametrize("rule_class", [ArithmeticMeanK, ArithmeticMeanSqrtW])
def test_arithmetic_mean_is_not_a_product_rule(rule_class):
    rule = rule_class()

    assert isinstance(rule, WeightedArithmeticMean)
    assert isinstance(rule, SumCombination)
    assert not isinstance(rule, ProductCombination)


def test_max_p_has_both_roles():
    rule = MaxP()

    assert isinstance(rule, SumCombination)
    assert isinstance(rule, ProductCombination)


@pytest.mark.parametrize("base", [PValueCombination, SumCombination, ProductCombination])
def test_base_class_is_abstract(base):
    with pytest.raises(TypeError):
        base()


def test_rules_have_stable_names():
    rules = [
        MaxP(),
        ArithmeticMeanK(),
        ArithmeticMeanSqrtW(),
        Fisher(),
        Bonferroni(),
        Simes(),
        HarmonicMean(),
        HarmonicMeanStar(),
        GridHarmonic(),
    ]

    assert {type(rule).__name__: rule.name for rule in rules} == {
        "MaxP": "maxP",
        "ArithmeticMeanK": "AMean_K",
        "ArithmeticMeanSqrtW": "AMean_sqrtW",
        "Fisher": "Fish",
        "Bonferroni": "Bonf",
        "Simes": "Simes",
        "HarmonicMean": "HMean_ada2",
        "HarmonicMeanStar": "HMean_star",
        "GridHarmonic": "HMean_grid",
    }
    assert repr(Fisher()) == "Fisher(name='Fish')"


# --------------------------------------------------------------------------------------------------
# Product rules: conventions for one child, no child and the tensor layout
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("key", PRODUCT_RULE_KEYS)
def test_single_child_is_returned_unchanged(key):
    values = [0.0, 1e-310, 1e-300, 3e-17, 0.3, 0.9999999999999999, 1.0]
    p = torch.tensor(values, dtype=torch.float64, device=_default_device()).unsqueeze(-1)

    actual = product_rule(key).combine(p)

    # The identity is strict: the output holds the bits of the input.
    assert torch.equal(actual, p.squeeze(-1))


@pytest.mark.parametrize("key", PRODUCT_RULE_KEYS)
def test_single_observed_child_is_returned_unchanged(key):
    p = _random_pvalues((200, 5), seed=1)
    column = torch.randint(5, (200, 1), generator=_generator(2), device="cpu").to(p.device)
    observed = torch.zeros_like(p, dtype=torch.bool).scatter(-1, column, True)

    actual = product_rule(key).combine(torch.where(observed, p, math.nan), observed=observed)

    assert torch.equal(actual, p.gather(-1, column).squeeze(-1))


@pytest.mark.parametrize("num_children", [1, 2, 3, 4, 8, 30])
@pytest.mark.parametrize("key", PRODUCT_RULE_KEYS)
def test_all_ones_input_gives_one_after_node_clip(key, num_children):
    ones = torch.ones((3, num_children), dtype=torch.float64, device=_default_device())

    actual = product_rule(key).combine(ones)

    # Bonferroni and the harmonic mean exceed 1 before the clip that the node applies.
    assert torch.equal(actual.clamp(0.0, 1.0), torch.ones_like(actual))


@pytest.mark.parametrize("family", ["mixed", "moderate"])
@pytest.mark.parametrize("key", PRODUCT_RULE_KEYS)
def test_masked_rule_equals_rule_on_observed_children(key, family):
    shape = (4, 3, 2, 6)  # (B, F, C, K)
    if family == "mixed":
        p = _random_pvalues(shape, seed=11)
    else:
        # Without one dominating child every observed child counts. GridHarmonic then stays below
        # Hommel's bound, so that the constants of k_obs inside its bisection decide the result.
        p = (0.2 * _uniform(shape, _generator(11))).to(_default_device())
    # Node n gets k_obs = n mod 7 observed children at random positions.
    k_obs = (torch.arange(24, device="cpu") % 7).reshape(4, 3, 2, 1)
    position = _slot_ranks(shape, seed=12)
    observed = (position < k_obs).to(p.device)
    rule = product_rule(key)

    actual = rule.combine(torch.where(observed, p, math.nan), observed=observed)

    expected = torch.ones(shape[:-1], dtype=torch.float64, device=p.device)
    for node in itertools.product(*(range(size) for size in shape[:-1])):
        children = p[node][observed[node]]
        if children.numel() > 0:
            expected[node] = rule.combine(children)
    assert set(observed.sum(-1).flatten().tolist()) == set(range(7))
    assert actual.shape == shape[:-1]
    assert_pvalues_close(actual, expected, rtol=1e-12)
    without_children = actual[~observed.any(-1)]
    assert without_children.numel() == 4
    assert torch.equal(without_children, torch.ones_like(without_children))


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("key", PRODUCT_RULE_KEYS)
def test_product_rule_returns_nan_for_nan_at_observed_child(key, masked):
    shape = (48, 7)
    clean = _random_pvalues(shape, seed=13)
    ranks = _slot_ranks(shape, seed=14).to(clean.device)
    row = torch.arange(shape[0], device=clean.device)
    # Row n has n mod 8 observed children; the child of rank 0 is observed whenever any child is.
    k_obs = row % 8 if masked else torch.full_like(row, shape[-1])
    observed = ranks < k_obs.unsqueeze(-1)
    with_nan_row = (row // 8) % 2 == 0
    with_nan = torch.where((ranks == 0) & with_nan_row.unsqueeze(-1), math.nan, clean)
    rule = product_rule(key)
    mask = observed if masked else None

    # The unobserved slots hold NaN as well: only a NaN at an observed child may show.
    actual = rule.combine(torch.where(observed, with_nan, math.nan), observed=mask)

    expect_nan = with_nan_row & (k_obs >= 1)
    reference = rule.combine(torch.where(observed, clean, math.nan), observed=mask)
    assert int(expect_nan.sum()) == (21 if masked else 24)
    assert torch.equal(torch.isnan(actual), expect_nan)
    assert_pvalues_close(actual[~expect_nan], reference[~expect_nan], rtol=1e-12)


@pytest.mark.parametrize("key", PRODUCT_RULE_KEYS)
def test_product_rule_returns_nan_for_nan_next_to_exact_zero(key):
    # The exact zero decides the selection rules, but it must not hide the NaN.
    values = [[0.0, math.nan, 0.3, 0.4, 0.5], [math.nan, 0.0, 0.0, 0.4, 0.5]]
    p = torch.tensor(values, dtype=torch.float64, device=_default_device())

    actual = product_rule(key).combine(p)

    assert bool(torch.isnan(actual).all())


@pytest.mark.parametrize("key", PRODUCT_RULE_KEYS)
def test_product_rule_treats_leading_axes_as_batch(key):
    p = _random_pvalues((3, 4, 2, 5), seed=21)
    observed = _random_mask((3, 4, 2, 5), seed=22)
    rule = product_rule(key)

    actual = rule.combine(p, observed=observed)

    flat = rule.combine(p.reshape(-1, 5), observed=observed.reshape(-1, 5))
    assert actual.shape == (3, 4, 2)
    assert actual.dtype == torch.float64
    assert_pvalues_close(actual, flat.reshape(3, 4, 2), rtol=1e-12)


@pytest.mark.parametrize("key", PRODUCT_RULE_KEYS)
def test_product_rule_broadcasts_observed_mask(key):
    p = _random_pvalues((6, 3, 5), seed=23)
    per_feature = _random_mask((3, 5), seed=24)
    rule = product_rule(key)

    actual = rule.combine(p, observed=per_feature)

    assert_pvalues_close(actual, rule.combine(p, observed=per_feature.expand(6, 3, 5)), rtol=1e-12)


@pytest.mark.parametrize("key", PRODUCT_ONLY_KEYS)
def test_product_rule_ignores_weights_and_context(key):
    p = _random_pvalues((20, 4), seed=25)
    rule = product_rule(key)

    actual = rule.combine(p, weights=_random_weights((4,), seed=26), context=SumNodeContext(num_children=9))

    assert torch.equal(actual, rule.combine(p))


@pytest.mark.parametrize("key", PRODUCT_RULE_KEYS)
def test_product_rule_does_not_modify_its_input(key):
    p = _random_pvalues((50, 6), seed=27)
    observed = _random_mask((50, 6), seed=28)
    p_before, observed_before = p.clone(), observed.clone()

    product_rule(key).combine(p, observed=observed)

    assert torch.equal(p, p_before)
    assert torch.equal(observed, observed_before)


@pytest.mark.parametrize("key", PRODUCT_RULE_KEYS)
def test_product_rule_casts_float32_input_to_float64(key):
    p = _random_pvalues((20, 5), seed=29).to(torch.float32)
    rule = product_rule(key)

    actual = rule.combine(p)

    assert actual.dtype == torch.float64
    assert_pvalues_close(actual, rule.combine(p.to(torch.float64)), rtol=1e-12)


@pytest.mark.parametrize("key", PRODUCT_RULE_KEYS)
def test_product_rule_accepts_input_that_requires_grad(key):
    p = _random_pvalues((50, 6), seed=31)
    observed = _random_mask((50, 6), seed=32)
    rule = product_rule(key)

    actual = rule.combine(p.clone().requires_grad_(), observed=observed)

    assert actual.grad_fn is None
    assert not actual.requires_grad
    assert_pvalues_close(actual, rule.combine(p, observed=observed), rtol=1e-12)


@pytest.mark.parametrize("key", PRODUCT_RULE_KEYS)
def test_product_rule_raises_for_invalid_shapes_and_mask_type(key):
    rule = product_rule(key)
    p = _random_pvalues((4, 3), seed=33)

    with pytest.raises(ShapeError):
        rule.combine(p[0, 0])
    with pytest.raises(ShapeError):
        rule.combine(p[:, :0])
    with pytest.raises(ShapeError):
        rule.combine(p, observed=torch.ones((4, 2), dtype=torch.bool, device=p.device))
    with pytest.raises(ShapeError):
        rule.combine(p, observed=torch.ones((2, 4, 3), dtype=torch.bool, device=p.device))
    with pytest.raises(InvalidTypeError):
        rule.combine(p, observed=torch.ones_like(p))


# --------------------------------------------------------------------------------------------------
# Monotonicity
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("num_children", [2, 3, 4, 5, 8, 16])
@pytest.mark.parametrize("key", PRODUCT_RULE_KEYS)
def test_product_rule_does_not_decrease_if_one_input_is_raised(key, num_children):
    p, raised = _monotonicity_pair((2000, num_children), seed=40 + num_children)
    observed = _random_mask((2000, num_children), seed=60 + num_children)
    rule = product_rule(key)

    for mask in (None, observed):
        before = rule.combine(p, observed=mask)
        after = rule.combine(raised, observed=mask)

        # Fisher and GridHarmonic are monotone only up to rounding, hence the slack.
        assert bool((after >= before * (1.0 - MONOTONICITY_SLACK)).all())
        assert bool((after > before).any())


@pytest.mark.parametrize("num_children", [2, 3, 8])
@pytest.mark.parametrize("key", SUM_RULE_KEYS)
def test_sum_rule_does_not_decrease_if_one_input_is_raised(key, num_children):
    p, raised = _monotonicity_pair((2000, num_children), seed=80 + num_children)
    weights = _random_weights((num_children,), seed=90 + num_children)
    rule = sum_rule(key)

    before = rule.combine(p, weights=weights)
    after = rule.combine(raised, weights=weights)

    assert bool((after >= before * (1.0 - MONOTONICITY_SLACK)).all())
    assert bool((after > before).any())


# --------------------------------------------------------------------------------------------------
# Orderings, closed forms and independent references
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("num_children", [1, 2, 3, 8, 30])
def test_simes_is_at_most_bonferroni(num_children):
    p = _random_pvalues((2000, num_children), seed=100 + num_children)
    observed = _random_mask((2000, num_children), seed=110 + num_children)

    for mask in (None, observed):
        simes = Simes().combine(p, observed=mask)
        bonferroni = Bonferroni().combine(p, observed=mask)

        # The first Simes term is the Bonferroni value, computed by the same operations.
        assert bool((simes <= bonferroni).all())


@pytest.mark.parametrize("num_children", [2, 5, 20])
def test_fisher_matches_scipy_upper_gamma_tail(num_children):
    p = _random_pvalues((1000, num_children), seed=115 + num_children)

    actual = Fisher().combine(p)

    assert_pvalues_close(actual, _fisher_reference(p), rtol=1e-9)


@pytest.mark.parametrize("num_children", [21, 30, 64])
def test_fisher_stays_within_documented_accuracy_for_many_children(num_children):
    # Uniform inputs put T / 2 within 30 percent of k, where torch.special.gammaincc has a relative
    # error of about 2e-9 for more than 20 children. Hence the wider tolerance of this test.
    p = _uniform((1000, num_children), _generator(118 + num_children)).to(_default_device())

    actual = Fisher().combine(p)

    assert_pvalues_close(actual, _fisher_reference(p), rtol=1e-8)


@pytest.mark.parametrize("num_children", [2, 3, 4, 5, 8, 16, 30])
def test_harmonic_mean_star_is_at_most_harmonic_mean(num_children):
    p = _random_pvalues((2000, num_children), seed=120 + num_children)
    observed = _random_mask((2000, num_children), seed=130 + num_children)

    for mask in (None, observed):
        star = HarmonicMeanStar().combine(p, observed=mask)
        harmonic = HarmonicMean().combine(p, observed=mask)

        assert bool((star <= harmonic * (1.0 + 1e-12)).all())


@pytest.mark.parametrize("num_children", [3, 4, 5, 8, 16, 30])
def test_harmonic_mean_star_is_at_least_d_times_harmonic_mean(num_children):
    p = _random_pvalues((2000, num_children), seed=140 + num_children)
    d = 1.0 / harmonic_star_inv_d(num_children)

    star = HarmonicMeanStar().combine(p)
    harmonic = HarmonicMean().combine(p)

    # The bound holds for unclipped values; HarmonicMeanStar contains the clip at 1.
    unclipped = star < 1.0
    assert int(unclipped.sum()) > 100
    assert bool((star[unclipped] >= d * harmonic[unclipped] * (1.0 - 1e-12)).all())
    assert bool((star[unclipped] < harmonic[unclipped]).any())


@pytest.mark.parametrize("num_children", [2, 3, 4, 5, 8, 16, 30])
def test_harmonic_rules_agree_for_equal_inputs(num_children):
    values = [1e-300, 1e-12, 1e-3, 0.2, 0.9, 1.0]
    column = torch.tensor(values, dtype=torch.float64, device=_default_device()).unsqueeze(-1)
    p = column.expand(len(values), num_children)

    star = HarmonicMeanStar().combine(p)
    harmonic = HarmonicMean().combine(p)

    assert_pvalues_close(harmonic, harmonic_mean_multiplier(num_children) * column.squeeze(-1), rtol=1e-12)
    assert_pvalues_close(star, harmonic.clamp_max(1.0), rtol=1e-12)


@pytest.mark.parametrize("num_children", [2, 3, 4, 5, 8, 16, 30])
@pytest.mark.parametrize("small", [1e-300, 1e-12, 1e-4])
def test_harmonic_mean_star_of_one_small_input_among_ones(num_children, small):
    p = torch.ones((num_children, num_children), dtype=torch.float64, device=_default_device())
    p.fill_diagonal_(small)  # the small input at every position

    star = HarmonicMeanStar().combine(p)

    assert_pvalues_close(star, torch.full_like(star, small) * harmonic_star_inv_c(num_children), rtol=1e-12)


@pytest.mark.parametrize("num_children", [3, 10, 30])
def test_harmonic_mean_star_reaches_ratio_d_for_one_small_input(num_children):
    p = torch.ones((1, num_children), dtype=torch.float64, device=_default_device())
    p[0, 0] = 1e-12

    ratio = HarmonicMeanStar().combine(p) / HarmonicMean().combine(p)

    assert_pvalues_close(ratio, [1.0 / harmonic_star_inv_d(num_children)], rtol=1e-9)


@pytest.mark.parametrize("num_children", [2, 3, 4, 5, 8, 16])
def test_grid_harmonic_lies_between_its_bounds(num_children):
    p = _random_pvalues((2000, num_children), seed=150 + num_children)
    l_k = harmonic_number(num_children)

    grid = GridHarmonic().combine(p)

    lower = (l_k * _harmonic_mean(p)).clamp_max(1.0)
    hommel = (l_k * Simes().combine(p)).clamp_max(1.0)
    assert bool((grid >= lower * (1.0 - 1e-12)).all())
    assert bool((grid <= hommel * (1.0 + 1e-12)).all())


@pytest.mark.parametrize("num_children", [2, 3, 4, 5, 8, 16, 30])
def test_grid_harmonic_of_equal_inputs_is_l_k_times_input(num_children):
    values = [1e-300, 1e-12, 1e-3, 0.2, 0.9, 1.0]
    column = torch.tensor(values, dtype=torch.float64, device=_default_device()).unsqueeze(-1)

    grid = GridHarmonic().combine(column.expand(len(values), num_children))

    expected = (harmonic_number(num_children) * column.squeeze(-1)).clamp_max(1.0)
    assert_pvalues_close(grid, expected, rtol=1e-12)


def test_grid_harmonic_of_two_children_has_closed_form():
    p = _random_pvalues((2000, 2), seed=160)

    grid = GridHarmonic().combine(p)

    expected = torch.minimum(3.0 * p.amin(-1), 1.5 * p.amax(-1)).clamp_max(1.0)
    assert_pvalues_close(grid, expected, rtol=1e-12)


def test_harmonic_mean_star_of_two_children_is_clipped_bonferroni():
    # For two children only the term m = 1 exists, with 1/c = 2.
    p = _random_pvalues((2000, 2), seed=161)

    star = HarmonicMeanStar().combine(p)

    assert_pvalues_close(star, (2.0 * p.amin(-1)).clamp_max(1.0), rtol=1e-12)


@pytest.mark.parametrize("num_children", range(2, 11))
def test_grid_harmonic_matches_exact_enumeration(num_children):
    p = _grid_harmonic_inputs(num_children, seed=170 + num_children)

    actual = GridHarmonic().combine(p.to(_default_device()))

    expected = [float(_exact_grid_harmonic(row)) for row in p.tolist()]
    assert_pvalues_close(actual, expected, rtol=1e-12)


@pytest.mark.parametrize("num_children", [8, 10, 12])
def test_grid_harmonic_with_missing_children_matches_exact_enumeration(num_children):
    generator = _generator(180 + num_children)
    # The last rows have no dominating child: there the result lies below Hommel's bound.
    moderate = 0.2 * _uniform((24, num_children), generator)
    p = torch.cat([_grid_harmonic_inputs(num_children, seed=280 + num_children), moderate])
    observed = _uniform(tuple(p.shape), generator) < 0.7
    device = _default_device()
    masked_p, mask = torch.where(observed, p, math.nan).to(device), observed.to(device)

    actual = GridHarmonic().combine(masked_p, observed=mask)

    expected = [float(_exact_grid_harmonic(row[kept].tolist())) for row, kept in zip(p, observed)]
    assert_pvalues_close(actual, expected, rtol=1e-12)
    # The test has to reach the bisection with fewer observed children than slots, and with a result
    # that the bisection decides: Hommel's bound is computed outside of it.
    k_obs = observed.sum(-1)
    l_k = torch.tensor([harmonic_number(max(int(k), 1)) for k in k_obs], dtype=torch.float64, device=device)
    hommel = l_k * Simes().combine(masked_p, observed=mask)
    in_bisection = ((k_obs >= 4) & (k_obs < num_children)).to(device)
    assert int((in_bisection & (actual < hommel * (1.0 - 1e-9)) & (actual < 1.0)).sum()) >= 10


@pytest.mark.parametrize("num_children", [4, 6, 10])
def test_grid_harmonic_matches_exact_enumeration_where_product_of_bounds_underflows(num_children):
    # Both ends of the bisection are near 1e-200, and their product is below the smallest float: the
    # midpoint has to come from the logarithms of the ends.
    p = 1e-200 * _uniform((24, num_children), _generator(185 + num_children))

    actual = GridHarmonic().combine(p.to(_default_device()))

    expected = [float(_exact_grid_harmonic(row)) for row in p.tolist()]
    assert_pvalues_close(actual, expected, rtol=1e-12)
    # A result equal to Hommel's bound does not depend on any midpoint.
    hommel = harmonic_number(num_children) * Simes().combine(p.to(actual.device))
    assert int((actual < hommel * (1.0 - 1e-9)).sum()) >= 4


@pytest.mark.parametrize("num_children", [3, 4, 5, 8, 16, 30])
def test_harmonic_mean_star_matches_second_definition(num_children):
    # Second definition of the rule: p <= eps  <=>  a_k * HM(min(p_i, eps * d)) <= eps, for eps in (0, 1).
    p = _random_pvalues((300, num_children), seed=190 + num_children)
    a_k = harmonic_mean_multiplier(num_children)
    d = 1.0 / harmonic_star_inv_d(num_children)

    star = HarmonicMeanStar().combine(p).unsqueeze(-1)

    fixed = torch.logspace(-13.0, -0.001, 80, dtype=torch.float64, device=p.device).expand(300, 80)
    # Levels right below and right above the result pin its value to six digits.
    eps = torch.cat([fixed, star * (1.0 - 1e-6), star * (1.0 + 1e-6), 0.5 * star, 2.0 * star], dim=-1)
    capped = torch.minimum(p.unsqueeze(1), (eps * d).unsqueeze(-1))
    second = a_k * _harmonic_mean(capped) <= eps
    # A level within rounding distance of the result has no defined decision.
    decided = (eps < 1.0) & ((star / eps - 1.0).abs() > 1e-9)
    assert int(decided.sum()) > 0.9 * decided.numel()
    assert torch.equal((star <= eps)[decided], second[decided])


def test_harmonic_mean_star_uses_first_term_for_subnormal_input():
    # 1 / 1e-310 overflows, so every term with m >= 2 would be 0 without the guard.
    p = torch.tensor([[1e-310, 0.3, 0.4, 0.5, 0.6]], dtype=torch.float64, device=_default_device())
    observed = torch.tensor([True, True, False, True, True], device=p.device)

    full = HarmonicMeanStar().combine(p)
    masked = HarmonicMeanStar().combine(p, observed=observed)

    assert bool((full > 0.0).all())
    assert_pvalues_close(full, p[:, 0] * harmonic_star_inv_c(5), rtol=1e-12)
    assert_pvalues_close(masked, p[:, 0] * harmonic_star_inv_c(4), rtol=1e-12)


def test_harmonic_mean_star_is_upper_bound_of_formula_where_reciprocal_sums_overflow():
    # A sum of m reciprocals overflows for inputs below about m * 5.6e-309. Its term is left out of
    # the minimum, which can only raise the result: it stays valid, but it is no longer the formula.
    overflowing = [
        [1.1e-308, 1.1e-308, 0.5, 1.0, 1.0],
        [1e-308, 1e-308, 1e-308, 1e-308, 1e-308],
        [1e-310, 2e-310, 0.4, 0.5, 0.6],
    ]
    # The first two rows are rows of the other list with raised inputs, just above the limit.
    regular = [
        [1.1e-308, 1.5e-308, 0.5, 1.0, 1.0],
        [3e-308, 3e-308, 3e-308, 3e-308, 3e-308],
        [1e-300, 1e-300, 0.5, 1.0, 1.0],
        [1e-300, 1e-300, 1e-300, 1e-300, 1e-300],
    ]
    p = torch.tensor(overflowing + regular, dtype=torch.float64, device=_default_device())

    actual = HarmonicMeanStar().combine(p)

    exact_values = [float(_exact_harmonic_mean_star(row)) for row in overflowing + regular]
    exact = torch.tensor(exact_values, dtype=torch.float64, device=actual.device)
    first_term = p.amin(-1) * harmonic_star_inv_c(5)
    assert bool(p[: len(overflowing)].reciprocal().sum(-1).isinf().all())
    assert bool(p[len(overflowing) :].reciprocal().sum(-1).isfinite().all())
    assert bool((actual >= exact * (1.0 - 1e-12)).all())
    assert bool((actual <= first_term * (1.0 + 1e-12)).all())
    assert_pvalues_close(actual[len(overflowing) :], exact[len(overflowing) :], rtol=1e-12)


def test_grid_harmonic_is_exact_for_subnormal_input():
    # Only the subnormal input can be inside at a tiny level, so the result is k * l_k * p_(1).
    p = torch.tensor([[1e-310, 0.3, 0.4, 0.5, 0.6]], dtype=torch.float64, device=_default_device())

    actual = GridHarmonic().combine(p)

    assert_pvalues_close(actual, 5.0 * harmonic_number(5) * p[:, 0], rtol=1e-12)


@pytest.mark.parametrize("key", ["HMean_star", "HMean_grid"])
@pytest.mark.parametrize("num_children", [2, 3, 4, 8])
def test_clipping_rules_stay_in_unit_interval(key, num_children):
    p = _random_pvalues((2000, num_children), seed=200 + num_children)

    actual = product_rule(key).combine(p)

    assert bool(((actual >= 0.0) & (actual <= 1.0)).all())
    assert bool((actual == 1.0).any())


# --------------------------------------------------------------------------------------------------
# Sum rules
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("num_children", [2, 3, 5, 16])
def test_am_sqrtw_equals_am_k_for_uniform_weights(num_children):
    p = _random_pvalues((500, num_children), seed=210 + num_children)
    weights = torch.full((num_children,), 1.0 / num_children, dtype=torch.float64, device=p.device)

    am_sqrtw = ArithmeticMeanSqrtW().combine(p, weights=weights)

    assert_pvalues_close(am_sqrtw, ArithmeticMeanK().combine(p, weights=weights), rtol=1e-12)
    assert_pvalues_close(am_sqrtw, p.sum(-1), rtol=1e-12)


def test_am_sqrtw_changes_coefficients_and_constant_together():
    weights = _weights([0.9, 0.1])

    a, c = am_sqrtw_coefficients(weights, SumNodeContext(num_children=2))

    root_sum = math.sqrt(0.9) + math.sqrt(0.1)
    assert_pvalues_close(a, [math.sqrt(0.9) / root_sum, math.sqrt(0.1) / root_sum], rtol=1e-12)
    assert_pvalues_close(c.reshape(1), [root_sum**2], rtol=1e-12)
    assert float(c) < 2.0


def test_am_k_counts_zero_weight_child():
    weights = _weights([0.7, 0.3, 0.0])
    p = _random_pvalues((100, 3), seed=220)

    actual = ArithmeticMeanK().combine(p, weights=weights)

    assert_pvalues_close(actual, 3.0 * (0.7 * p[:, 0] + 0.3 * p[:, 1]), rtol=1e-12)


@pytest.mark.parametrize("key", SUM_RULE_KEYS)
def test_sum_rule_broadcasts_over_leading_axes_of_weights(key):
    # Layout of a sum layer: p is (B, F, 1, R, Ci), the weights are (F, Co, R, Ci).
    p = _random_pvalues((5, 3, 1, 2, 4), seed=230)
    weights = _random_weights((3, 6, 2, 4), seed=231)
    rule = sum_rule(key)

    actual = rule.combine(p, weights=weights)

    assert actual.shape == (5, 3, 6, 2)
    assert actual.dtype == torch.float64
    for out_channel in range(6):
        expected = rule.combine(p[:, :, 0], weights=weights[:, out_channel])
        assert_pvalues_close(actual[:, :, out_channel], expected, rtol=1e-12)


def test_weighted_arithmetic_mean_is_c_times_weighted_sum():
    p = _random_pvalues((100, 3), seed=232)
    weights = _random_weights((3,), seed=233)
    rule = WeightedArithmeticMean(_am_minw_coefficients, name="AM_minW")

    actual = rule.combine(p, weights=weights)

    assert_pvalues_close(actual, (p * weights).sum(-1) / weights.amin(), rtol=1e-12)


def test_max_p_takes_maximum_in_both_roles():
    p = _random_pvalues((100, 4), seed=234)
    weights = _random_weights((4,), seed=235)

    assert torch.equal(MaxP().combine(p), p.amax(-1))
    assert torch.equal(MaxP().combine(p, weights=weights), p.amax(-1))


@pytest.mark.parametrize("key", SUM_RULE_KEYS)
def test_sum_rule_returns_one_for_rows_without_observed_children(key):
    p = _random_pvalues((6, 4), seed=240)
    weights = _random_weights((4,), seed=241)
    row_observed = torch.tensor([True, False, True, True, False, True], device=p.device)
    observed = row_observed.unsqueeze(-1).expand(6, 4)
    rule = sum_rule(key)

    for value in (0.0, 0.5, 1.0, math.nan, math.inf):
        actual = rule.combine(torch.where(observed, p, value), weights=weights, observed=observed)

        expected = rule.combine(p, weights=weights)
        assert_pvalues_close(actual[row_observed], expected[row_observed], rtol=1e-12)
        assert actual[~row_observed].tolist() == [1.0, 1.0]


@pytest.mark.parametrize("key", SUM_RULE_KEYS)
def test_sum_rule_accepts_inputs_that_require_grad(key):
    p = _random_pvalues((50, 4), seed=242)
    weights = _random_weights((3, 4), seed=243)
    rule = sum_rule(key)

    actual = rule.combine(p.unsqueeze(1).clone().requires_grad_(), weights=weights.clone().requires_grad_())

    assert actual.shape == (50, 3)
    assert actual.grad_fn is None
    assert not actual.requires_grad
    assert_pvalues_close(actual, rule.combine(p.unsqueeze(1), weights=weights), rtol=1e-12)


@pytest.mark.parametrize("key", SUM_RULE_KEYS)
def test_sum_rule_casts_float32_input_to_float64(key):
    p = _random_pvalues((20, 4), seed=244).to(torch.float32)
    weights = _random_weights((4,), seed=245).to(torch.float32)
    rule = sum_rule(key)

    actual = rule.combine(p, weights=weights)

    assert actual.dtype == torch.float64
    expected = rule.combine(p.to(torch.float64), weights=weights.to(torch.float64))
    assert_pvalues_close(actual, expected, rtol=1e-12)


@pytest.mark.parametrize("key", ["AM_k", "AM_sqrtW"])
def test_arithmetic_mean_raises_without_weights(key):
    with pytest.raises(InvalidParameterError, match="weights"):
        sum_rule(key).combine(_random_pvalues((5, 3), seed=246))


@pytest.mark.parametrize("key", SUM_RULE_KEYS)
def test_sum_rule_raises_for_shape_mismatch(key):
    rule = sum_rule(key)
    p = _random_pvalues((5, 3), seed=247)

    with pytest.raises(ShapeError):
        rule.combine(p, weights=_random_weights((4,), seed=248))
    with pytest.raises(ShapeError):
        rule.combine(p, weights=_random_weights((2, 3), seed=249))
    with pytest.raises(ShapeError):
        rule.combine(p, weights=torch.tensor(1.0, dtype=torch.float64, device=p.device))
    with pytest.raises(ShapeError):
        observed = torch.ones((5, 2), dtype=torch.bool, device=p.device)
        rule.combine(p, weights=_random_weights((3,), seed=250), observed=observed)


# --------------------------------------------------------------------------------------------------
# Coefficient function and validity check
# --------------------------------------------------------------------------------------------------


def test_coefficient_function_is_called_once_with_float64_weights_and_default_context():
    calls: list[tuple[Tensor, SumNodeContext]] = []

    def coefficients(weights: Tensor, context: SumNodeContext) -> tuple[Tensor, Tensor]:
        calls.append((weights, context))
        return am_k_coefficients(weights, context)

    rule = WeightedArithmeticMean(coefficients, name="probe")
    weights = _random_weights((3, 4), seed=260).to(torch.float32).requires_grad_()

    rule.combine(_random_pvalues((7, 3, 4), seed=261), weights=weights)

    assert len(calls) == 1
    seen_weights, seen_context = calls[0]
    assert seen_weights.shape == (3, 4)
    assert seen_weights.dtype == torch.float64
    assert not seen_weights.requires_grad
    assert seen_context == SumNodeContext(num_children=4)


def test_coefficient_function_receives_given_context():
    seen: list[SumNodeContext] = []

    def coefficients(weights: Tensor, context: SumNodeContext) -> tuple[Tensor, Tensor]:
        seen.append(context)
        return am_k_coefficients(weights, context)

    # K = 9 is deliberately not the number of children: the constant must come from the context.
    context = SumNodeContext(num_children=9)
    p = _random_pvalues((10, 3), seed=262)
    weights = _random_weights((3,), seed=263)

    actual = WeightedArithmeticMean(coefficients, name="probe").combine(p, weights=weights, context=context)

    assert seen == [context]
    assert seen[0] is context
    assert_pvalues_close(actual, 9.0 * (p * weights).sum(-1), rtol=1e-12)


VALID_WEIGHTS = (
    [0.5, 0.5],
    [0.9, 0.1],
    [0.6, 0.3, 0.1],
    [0.4, 0.3, 0.15, 0.1, 0.05],
    [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
)


@pytest.mark.parametrize("weights", [*VALID_WEIGHTS, [0.7, 0.3, 0.0], [1.0, 0.0]])
@pytest.mark.parametrize("coefficients", [am_k_coefficients, am_sqrtw_coefficients])
def test_validity_check_accepts_shipped_coefficients(coefficients, weights):
    rule = WeightedArithmeticMean(coefficients, name="shipped", check_validity=True)
    p = _random_pvalues((10, len(weights)), seed=270)

    actual = rule.combine(p, weights=_weights(weights))

    assert bool(torch.isfinite(actual).all())


@pytest.mark.parametrize("weights", VALID_WEIGHTS)
def test_validity_check_accepts_am_minw_example(weights):
    rule = WeightedArithmeticMean(_am_minw_coefficients, name="AM_minW", check_validity=True)
    p = _random_pvalues((10, len(weights)), seed=271)

    actual = rule.combine(p, weights=_weights(weights))

    assert bool(torch.isfinite(actual).all())


def test_validity_check_accepts_softmax_weights_of_a_layer():
    weights = _random_weights((8, 5, 3, 16), seed=272)
    p = _random_pvalues((4, 8, 1, 3, 16), seed=273)

    for rule in (ArithmeticMeanK(), ArithmeticMeanSqrtW()):
        assert rule.check_validity
        assert rule.combine(p, weights=weights).shape == (4, 8, 5, 3)


@pytest.mark.parametrize("weights", [[0.9, 0.1], [0.6, 0.3, 0.1]])
def test_validity_check_rejects_old_adaptive_constant_for_skewed_weights(weights):
    rule = WeightedArithmeticMean(_old_adaptive_coefficients, name="old_adaptive")
    p = _random_pvalues((10, len(weights)), seed=274)

    with pytest.raises(InvalidParameterError, match="old_adaptive"):
        rule.combine(p, weights=_weights(weights))


def test_validity_check_rejects_old_adaptive_constant_with_zero_weight_child():
    # A child with weight zero must stay out of sum_i w_i / a_i: its term 0 / 0 is NaN, and a
    # comparison with NaN would let the invalid constant c = 1 / 0.9 < 2 pass.
    rule = WeightedArithmeticMean(_old_adaptive_coefficients, name="old_adaptive")
    p = _random_pvalues((10, 3), seed=282)

    with pytest.raises(InvalidParameterError, match="valid test"):
        rule.combine(p, weights=_weights([0.9, 0.1, 0.0]))


def _short_constant_rule(shortfall: float) -> WeightedArithmeticMean:
    """Return the rule with ``a = w`` and ``c = 3 * (1 - shortfall)``.

    Three positive weights need ``c >= 3``.
    """

    def coefficients(weights: Tensor, context: SumNodeContext) -> tuple[Tensor, Tensor]:
        return weights, weights.new_full(weights.shape[:-1], 3.0 * (1.0 - shortfall))

    return WeightedArithmeticMean(coefficients, name="short_constant")


def test_validity_check_rejects_constant_that_is_short_by_more_than_its_tolerance():
    p = _random_pvalues((10, 3), seed=283)

    with pytest.raises(InvalidParameterError, match="valid test"):
        _short_constant_rule(1e-8).combine(p, weights=_weights([0.5, 0.3, 0.2]))


def test_validity_check_accepts_constant_that_is_short_by_less_than_its_tolerance():
    # The tolerance is for rounding only: it is 1e-9, between the two shortfalls of these tests.
    p = _random_pvalues((10, 3), seed=283)
    weights = _weights([0.5, 0.3, 0.2])

    actual = _short_constant_rule(1e-10).combine(p, weights=weights)

    assert_pvalues_close(actual, 3.0 * (1.0 - 1e-10) * (p * weights).sum(-1), rtol=1e-12)


def test_coefficients_that_require_grad_give_result_without_graph():
    scale = torch.ones((), dtype=torch.float64, device=_default_device(), requires_grad=True)

    def coefficients(weights: Tensor, context: SumNodeContext) -> tuple[Tensor, Tensor]:
        a, c = am_k_coefficients(weights, context)
        return a * scale, c * scale

    p = _random_pvalues((10, 3), seed=284)
    weights = _weights([0.5, 0.3, 0.2])

    actual = WeightedArithmeticMean(coefficients, name="learned").combine(p, weights=weights)

    assert actual.grad_fn is None
    assert not actual.requires_grad
    assert_pvalues_close(actual, 3.0 * (p * weights).sum(-1), rtol=1e-12)


def test_validity_check_accepts_old_adaptive_constant_for_two_equal_weights():
    # c = min(2, 1 / 0.5) = 2 = K: for this weight vector the old constant is the AM-k constant.
    rule = WeightedArithmeticMean(_old_adaptive_coefficients, name="old_adaptive")
    p = _random_pvalues((10, 2), seed=275)

    actual = rule.combine(p, weights=_weights([0.5, 0.5]))

    assert_pvalues_close(actual, p.sum(-1), rtol=1e-12)


def test_validity_check_rejects_one_invalid_node_of_a_layer():
    rule = WeightedArithmeticMean(_old_adaptive_coefficients, name="old_adaptive")
    weights = _weights([0.5, 0.5]).repeat(4, 1)
    weights[2] = _weights([0.9, 0.1])

    with pytest.raises(InvalidParameterError):
        rule.combine(_random_pvalues((10, 4, 2), seed=276), weights=weights)


@pytest.mark.parametrize("coefficients", [am_k_coefficients, am_sqrtw_coefficients, _am_minw_coefficients])
def test_validity_check_does_not_change_the_result(coefficients):
    p = _random_pvalues((100, 3), seed=277)
    weights = _weights([0.6, 0.3, 0.1])

    checked = WeightedArithmeticMean(coefficients, name="checked", check_validity=True)
    unchecked = WeightedArithmeticMean(coefficients, name="unchecked", check_validity=False)

    # Both calls run the same operations on the same input.
    assert torch.equal(checked.combine(p, weights=weights), unchecked.combine(p, weights=weights))


def test_invalid_coefficients_are_used_as_given_without_the_check():
    rule = WeightedArithmeticMean(_old_adaptive_coefficients, name="old_adaptive", check_validity=False)
    p = _random_pvalues((100, 2), seed=278)

    actual = rule.combine(p, weights=_weights([0.9, 0.1]))

    assert_pvalues_close(actual, (0.9 * p[:, 0] + 0.1 * p[:, 1]) / 0.9, rtol=1e-12)


@pytest.mark.parametrize(
    ("a", "c"),
    [
        ([0.0, 1.0], 2.0),  # a_i = 0 at a positive weight
        ([-0.5, 0.5], 2.0),
        ([math.nan, 0.5], 2.0),
        ([math.inf, 0.5], 2.0),
        ([0.5, 0.5], 0.0),
        ([0.5, 0.5], -2.0),
        ([0.5, 0.5], math.inf),
        ([0.5, 0.5], math.nan),
        ([0.5, 0.5], 1.9),  # c below sum_i w_i / a_i = 2
    ],
)
def test_validity_check_rejects_invalid_coefficients(a, c):
    def coefficients(weights: Tensor, context: SumNodeContext) -> tuple[Tensor, Tensor]:
        return weights.new_tensor(a), weights.new_tensor(c)

    rule = WeightedArithmeticMean(coefficients, name="invalid")

    with pytest.raises(InvalidParameterError):
        rule.combine(_random_pvalues((5, 2), seed=279), weights=_weights([0.5, 0.5]))


def test_validity_check_ignores_coefficient_of_zero_weight_child():
    def coefficients(weights: Tensor, context: SumNodeContext) -> tuple[Tensor, Tensor]:
        return weights.new_tensor([1.0, 0.0]), weights.new_tensor(1.0)

    p = _random_pvalues((5, 2), seed=280)

    actual = WeightedArithmeticMean(coefficients, name="one_child").combine(p, weights=_weights([1.0, 0.0]))

    assert_pvalues_close(actual, p[:, 0], rtol=1e-12)


def test_coefficient_function_with_wrong_output_raises():
    p = _random_pvalues((5, 2), seed=281)
    weights = _weights([0.5, 0.5])

    def scalar_a(w: Tensor, context: SumNodeContext) -> tuple[Tensor, Tensor]:
        return w.new_tensor(0.5), w.new_tensor(2.0)

    def vector_c(w: Tensor, context: SumNodeContext) -> tuple[Tensor, Tensor]:
        return w, w.new_tensor([2.0])

    def float_c(w: Tensor, context: SumNodeContext) -> tuple[Tensor, float]:
        return w, 2.0

    with pytest.raises(ShapeError):
        WeightedArithmeticMean(scalar_a, name="scalar_a").combine(p, weights=weights)
    with pytest.raises(ShapeError):
        WeightedArithmeticMean(vector_c, name="vector_c").combine(p, weights=weights)
    with pytest.raises(InvalidTypeError):
        WeightedArithmeticMean(float_c, name="float_c").combine(p, weights=weights)


@pytest.mark.parametrize("num_children", [2, 3])
def test_coefficient_function_that_does_not_return_a_pair_raises(num_children):
    p = _random_pvalues((5, num_children), seed=285)
    weights = _random_weights((num_children,), seed=286)

    def bare_tensor(w: Tensor, context: SumNodeContext) -> Tensor:
        return w

    def triple(w: Tensor, context: SumNodeContext) -> tuple[Tensor, Tensor, Tensor]:
        return w, w.sum(-1), w.sum(-1)

    def nothing(w: Tensor, context: SumNodeContext) -> None:
        return None

    # Unpacking such a result would raise a builtin error, or split a tensor of two weights.
    for coefficients in (bare_tensor, triple, nothing):
        with pytest.raises(InvalidTypeError, match="tuple"):
            WeightedArithmeticMean(coefficients, name="no_pair").combine(p, weights=weights)


def test_weighted_arithmetic_mean_raises_for_invalid_constructor_arguments():
    with pytest.raises(InvalidTypeError):
        WeightedArithmeticMean("am_k", name="not_callable")
    with pytest.raises(InvalidTypeError):
        WeightedArithmeticMean(am_k_coefficients, name=3)
    with pytest.raises(InvalidParameterError):
        WeightedArithmeticMean(am_k_coefficients, name="")


# --------------------------------------------------------------------------------------------------
# Dependence between the children (on p-value matrices)
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("num_children", [2, 3, 5])
@pytest.mark.parametrize("key", ANY_DEPENDENCE_KEYS)
def test_rule_keeps_level_for_comonotone_inputs(key, num_children):
    p = _uniform_grid().unsqueeze(-1).expand(GRID_SIZE, num_children)

    pvalues = product_rule(key).combine(p)

    for level in LEVELS:
        assert _rejections(pvalues, level) <= round(level * GRID_SIZE)


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("key", ANY_DEPENDENCE_KEYS)
def test_rule_keeps_level_for_antithetic_pair(key, level):
    pvalues = product_rule(key).combine(_antithetic_pair(level))

    assert _rejections(pvalues, level) <= round(level * GRID_SIZE) + 2


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("key", ["Bonferroni", "HMean_star", "HMean"])
def test_rule_rejects_antithetic_pair_at_exactly_the_level(key, level):
    # This coupling is the worst case for two children: it fixes a_2 = 2.
    pvalues = product_rule(key).combine(_antithetic_pair(level))

    assert abs(_rejections(pvalues, level) - level * GRID_SIZE) <= 2


@pytest.mark.parametrize("level", LEVELS)
def test_old_constant_exceeds_level_where_harmonic_mean_keeps_it(level):
    old_constant = math.e * math.log(2.0)
    bound = 2.0 * level / old_constant
    pair = _antithetic_pair(bound)

    # The harmonic mean with the old constant e * log(2) as plain arithmetic: it is not a rule.
    old_pvalues = old_constant * _harmonic_mean(pair)
    pvalues = HarmonicMean().combine(pair)

    old_rate = _rejections(old_pvalues, level) / GRID_SIZE
    assert abs(old_rate - bound) <= 2.0 / GRID_SIZE
    assert 1.05 * level < old_rate < 1.07 * level
    assert _rejections(pvalues, level) <= round(level * GRID_SIZE)


# --------------------------------------------------------------------------------------------------
# Devices
# --------------------------------------------------------------------------------------------------


def test_rules_do_not_create_tensors_on_default_device():
    # With "meta" as default device, any tensor that a rule creates without an explicit device
    # cannot be combined with the CPU inputs and raises.
    generator = _generator(300)
    p = _uniform((40, 6), generator)
    observed = _uniform((40, 6), generator) < 0.7
    weights = torch.softmax(_uniform((6,), generator), dim=-1)
    previous = _default_device()

    torch.set_default_device("meta")
    try:
        product_results = [product_rule(key).combine(p, observed=observed) for key in PRODUCT_RULE_KEYS]
        sum_results = [sum_rule(key).combine(p, weights=weights, observed=observed) for key in SUM_RULE_KEYS]
    finally:
        torch.set_default_device(previous)

    for result in [*product_results, *sum_results]:
        assert result.device.type == "cpu"
        assert result.shape == (40,)
        assert bool(torch.isfinite(result).all())
