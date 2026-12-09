"""Property tests of the combination rules.

The references are closed forms, exact rational arithmetic, SciPy, a second definition of the same
quantity, worst-case dependent inputs on a uniform grid, or the rule itself on a rearranged input. Value
checks against the research-code fixture are in ``test_mc_combination_fixtures.py``.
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
# Rules with a_2 = 2, which the antithetic pair attains.
EXACT_FOR_ANTITHETIC_KEYS = ("Bonferroni", "HMean_star", "HMean")
MONOTONICITY_SLACK = 1e-12
GRID_SIZE = 200_000
# Comonotone inputs make every rule a function of one uniform; level * n stays an integer.
COMONOTONE_GRID_SIZE = 20_000
LEVELS = (0.01, 0.05, 0.1)


def _default_device() -> torch.device:
    return torch.empty(0).device


def _generator(seed: int) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(seed)


def _uniform(shape: tuple[int, ...], generator: torch.Generator) -> Tensor:
    return torch.rand(shape, generator=generator, dtype=torch.float64, device="cpu")


def _random_pvalues(shape: tuple[int, ...], seed: int) -> Tensor:
    """Return p-values on the default device: half uniform, half log-uniform down to 1e-12."""
    generator = _generator(seed)
    uniform = _uniform(shape, generator)
    log_uniform = 10.0 ** (-12.0 * _uniform(shape, generator))
    return torch.where(_uniform(shape, generator) < 0.5, uniform, log_uniform).to(_default_device())


def _random_mask(shape: tuple[int, ...], seed: int) -> Tensor:
    return (_uniform(shape, _generator(seed)) < 0.7).to(_default_device())


def _random_weights(shape: tuple[int, ...], seed: int) -> Tensor:
    logits = 2.0 * torch.randn(shape, generator=_generator(seed), dtype=torch.float64, device="cpu")
    return torch.softmax(logits, dim=-1).to(_default_device())


def _weights(values: list[float]) -> Tensor:
    return torch.tensor(values, dtype=torch.float64, device=_default_device())


def _monotonicity_pair(shape: tuple[int, int], seed: int) -> tuple[Tensor, Tensor]:
    """Return p-values and a copy in which one entry per row is raised by a factor in (1 + 1e-6, 2]."""
    generator = _generator(seed)
    p = _random_pvalues(shape, seed + 1)
    column = torch.randint(shape[-1], (shape[0], 1), generator=generator, device="cpu").to(p.device)
    factor = (1.0 + 10.0 ** (-6.0 * _uniform((shape[0], 1), generator))).to(p.device)
    # Halving first keeps the raised entry inside [0, 1] without a clip.
    lowered = 0.5 * p.gather(-1, column)
    return p.scatter(-1, column, lowered), p.scatter(-1, column, lowered * factor)


def _harmonic_mean(p: Tensor) -> Tensor:
    return p.shape[-1] / p.reciprocal().sum(-1)


def _exact_grid_harmonic(values: list[float]) -> Fraction:
    """Return the grid harmonic p-value: the smallest candidate ``k * l_k * p_j / i`` that is inside."""
    k = len(values)
    p = [Fraction(value) for value in values]
    harmonic = sum(Fraction(1, j) for j in range(1, k + 1))

    def inside(eps: Fraction) -> bool:
        terms = (Fraction(1, math.ceil(k * harmonic * p_i / eps)) for p_i in p if harmonic * p_i <= eps)
        return sum(terms, Fraction(0)) >= 1

    candidates = sorted({k * harmonic * p_j / i for p_j in p for i in range(1, k + 1)})
    return min(next((eps for eps in candidates if inside(eps)), Fraction(1)), Fraction(1))


def _grid_harmonic_inputs(num_children: int, seed: int) -> Tensor:
    """Return CPU inputs for the exact enumeration, with and without ties."""
    generator = _generator(seed)
    rows = 12
    uniform = _uniform((rows, num_children), generator)
    log_uniform = 10.0 ** (-8.0 * _uniform((rows, num_children), generator))
    # Multiples of a common base sum to exactly 1 at the threshold, where a float sum can fall below 1.
    base = 10.0 ** (-6.0 * _uniform((rows, 1), generator))
    multiples = torch.randint(1, 7, (rows, num_children), generator=generator, device="cpu")
    common_base = (base * multiples).clamp_max(1.0)
    dyadic = torch.randint(1, 5, (rows, num_children), generator=generator, device="cpu").to(torch.float64)
    equal = (0.2 * _uniform((4, 1), generator)).expand(4, num_children)
    return torch.cat([uniform, log_uniform, common_base, dyadic / 64.0, equal])


def _exact_harmonic_mean_star(values: list[float]) -> Fraction:
    """Return the harmonic* p-value of three or more inputs in exact arithmetic (constants are floats)."""
    k = len(values)
    p = sorted(Fraction(value) for value in values)
    inv_c, inv_d = Fraction(harmonic_star_inv_c(k)), Fraction(harmonic_star_inv_d(k))
    terms = [(inv_c + (m - 1) * inv_d) / sum(1 / p_j for p_j in p[:m]) for m in range(1, k + 1)]
    return min(*terms, Fraction(1))


def _uniform_grid(size: int = GRID_SIZE) -> Tensor:
    """Return ``u_i = (i + 0.5) / n``, a deterministic stand-in for a Uniform(0, 1) sample."""
    index = torch.arange(size, dtype=torch.float64, device=_default_device())
    return (index + 0.5) / size


def _antithetic_pair(bound: float) -> Tensor:
    """Return uniform ``(U1, U2)`` with ``U2 = bound - U1`` on ``{U1 <= bound}`` and ``U2 = U1`` otherwise."""
    u = _uniform_grid()
    return torch.stack([u, torch.where(u <= bound, bound - u, u)], dim=-1)


def _rejections(pvalues: Tensor, level: float) -> int:
    return int((pvalues <= level).sum())


def _am_minw_coefficients(weights: Tensor, context: SumNodeContext) -> tuple[Tensor, Tensor]:
    """Valid user-defined coefficients: ``a = w`` and ``c = 1 / min(w)``."""
    return weights, 1.0 / weights.amin(-1)


def _old_adaptive_coefficients(weights: Tensor, context: SumNodeContext) -> tuple[Tensor, Tensor]:
    """Old default of the research code, not valid: ``a = w`` and ``c = min(2, 1 / max(w))``."""
    return weights, (1.0 / weights.amax(-1)).clamp_max(2.0)


def _constant_only_coefficients(weights: Tensor, context: SumNodeContext) -> tuple[Tensor, Tensor]:
    """Not valid: the AM-sqrtW constant ``(sum sqrt(w))^2`` with the AM-k coefficients ``a = w``."""
    return weights, weights.sqrt().sum(-1) ** 2


def test_rules_have_their_roles_and_stable_names():
    for key in PRODUCT_ONLY_KEYS:
        assert isinstance(product_rule(key), ProductCombination)
        assert not isinstance(product_rule(key), SumCombination)
    for rule in (ArithmeticMeanK(), ArithmeticMeanSqrtW()):
        assert isinstance(rule, WeightedArithmeticMean) and not isinstance(rule, ProductCombination)
    assert isinstance(MaxP(), SumCombination) and isinstance(MaxP(), ProductCombination)
    for base in (PValueCombination, SumCombination, ProductCombination):
        with pytest.raises(TypeError):
            base()
    rules = [MaxP, ArithmeticMeanK, ArithmeticMeanSqrtW, Fisher, Bonferroni, Simes]
    rules += [HarmonicMean, HarmonicMeanStar, GridHarmonic]
    names = ["maxP", "AMean_K", "AMean_sqrtW", "Fish", "Bonf", "Simes", "HMean_ada2", "HMean_star"]
    assert [rule().name for rule in rules] == [*names, "HMean_grid"]
    assert repr(Fisher()) == "Fisher(name='Fish')"


def test_masked_rule_equals_rule_on_observed_children():
    shape = (4, 3, 2, 6)  # (B, F, C, K)
    inputs = {
        "mixed": _random_pvalues(shape, seed=11),
        # Without a dominating child GridHarmonic stays below Hommel's bound, so the constants of k_obs
        # inside its bisection decide the result.
        "moderate": (0.2 * _uniform(shape, _generator(11))).to(_default_device()),
    }
    # Node n gets k_obs = n mod 7 observed children at random positions.
    k_obs = (torch.arange(24, device="cpu") % 7).reshape(4, 3, 2, 1)
    ranks = _uniform(shape, _generator(12)).argsort(-1).argsort(-1)
    observed = (ranks < k_obs).to(_default_device())
    k_obs = observed.sum(-1)

    for key, (family, p) in itertools.product(PRODUCT_RULE_KEYS, inputs.items()):
        rule = product_rule(key)

        actual = rule.combine(torch.where(observed, p, math.nan), observed=observed)

        expected = torch.ones(shape[:-1], dtype=torch.float64, device=p.device)
        for num_observed in range(2, 7):
            nodes = k_obs == num_observed
            expected[nodes] = rule.combine(p[nodes][observed[nodes]].reshape(-1, num_observed))
        # One observed child is returned bit for bit; no observed child gives exactly 1.
        expected[k_obs == 1] = p[k_obs == 1][observed[k_obs == 1]]
        assert torch.equal(actual[k_obs <= 1], expected[k_obs <= 1]), f"{key}, {family}"
        assert_pvalues_close(actual, expected, rtol=1e-12)


def test_product_rule_tensor_contract():
    # Leading axes are batch axes, the mask broadcasts, weights and context are ignored, the input is
    # left alone, float32 is cast to float64, an input that requires grad gives no graph, and a NaN at
    # an observed child gives NaN, also next to an exact zero that decides the selection rules.
    p = _random_pvalues((3, 4, 2, 5), seed=21)
    observed = _random_mask((3, 4, 2, 5), seed=22)
    per_feature = _random_mask((4, 2, 5), seed=24)
    p_before, observed_before = p.clone(), observed.clone()
    nan = math.nan
    with_nan = [[0.1, nan, 0.3, 0.4], [0.0, nan, 0.3, 0.4], [nan, 0.0, 0.0, 0.4], [0.1, nan, 0.3, 0.4]]
    with_nan = torch.tensor(with_nan + [[nan] * 4], dtype=torch.float64, device=p.device)
    nan_observed = torch.ones_like(with_nan, dtype=torch.bool)
    nan_observed[3, 1] = False
    nan_observed[4, 1:] = False

    for key in PRODUCT_RULE_KEYS:
        rule = product_rule(key)
        actual = rule.combine(p, observed=observed)
        assert torch.equal(p, p_before) and torch.equal(observed, observed_before), key
        flat = rule.combine(p.reshape(-1, 5), observed=observed.reshape(-1, 5))
        assert_pvalues_close(actual, flat.reshape(3, 4, 2), rtol=1e-12)
        expanded = rule.combine(p, observed=per_feature.expand(3, 4, 2, 5))
        assert_pvalues_close(rule.combine(p, observed=per_feature), expanded, rtol=1e-12)
        with_grad = rule.combine(p.clone().requires_grad_(), observed=observed)
        assert not with_grad.requires_grad, key
        assert_pvalues_close(with_grad, actual, rtol=1e-12)
        single = rule.combine(p.to(torch.float32), observed=observed)
        double = rule.combine(p.to(torch.float32).double(), observed=observed)
        assert_pvalues_close(single, double, rtol=1e-12)  # also checks the dtype
        if key != "maxP":
            context = SumNodeContext(num_children=9)
            assert torch.equal(rule.combine(p, weights=p, context=context, observed=observed), actual), key

        nan_result = rule.combine(with_nan, observed=nan_observed)
        assert torch.isnan(nan_result).tolist() == [True, True, True, False, True], key
        assert_pvalues_close(nan_result[3:4], rule.combine(with_nan[3:4, [0, 2, 3]]), rtol=1e-12)


def test_product_rule_raises_for_invalid_shapes_and_mask_type():
    p = _random_pvalues((4, 3), seed=33)
    cases = [
        (ShapeError, lambda rule: rule.combine(p[0, 0])),
        (ShapeError, lambda rule: rule.combine(p[:, :0])),
        (ShapeError, lambda rule: rule.combine(p, observed=p[:, :2] > 0)),
        (InvalidTypeError, lambda rule: rule.combine(p, observed=torch.ones_like(p))),
    ]
    for key, (exception, call) in itertools.product(PRODUCT_RULE_KEYS, cases):
        with pytest.raises(exception):
            call(product_rule(key))


def _assert_monotone(before: Tensor, after: Tensor, label: str) -> None:
    """Assert ``after >= before`` up to rounding (Fisher, GridHarmonic) and ``after > before`` somewhere."""
    assert bool((after >= before * (1.0 - MONOTONICITY_SLACK)).all()), f"{label}: decreases"
    assert bool((after > before).any()), f"{label}: never increases"


def test_rule_does_not_decrease_if_one_input_is_raised():
    for num_children in (2, 3, 4, 5, 8, 16):
        p, raised = _monotonicity_pair((2000, num_children), seed=40 + num_children)
        observed = _random_mask((2000, num_children), seed=60 + num_children)
        for key, mask in itertools.product(PRODUCT_RULE_KEYS, (None, observed)):
            rule = product_rule(key)
            before, after = rule.combine(p, observed=mask), rule.combine(raised, observed=mask)
            _assert_monotone(before, after, f"{key}, K={num_children}, masked={mask is not None}")
    for key, num_children in itertools.product(SUM_RULE_KEYS, (2, 3, 8)):
        p, raised = _monotonicity_pair((2000, num_children), seed=80 + num_children)
        weights = _random_weights((num_children,), seed=90 + num_children)
        rule = sum_rule(key)
        before, after = rule.combine(p, weights=weights), rule.combine(raised, weights=weights)
        _assert_monotone(before, after, f"{key}, K={num_children}")


def test_fisher_matches_scipy_upper_gamma_tail():
    # Uniform inputs put T / 2 within 30 percent of k, where torch.special.gammaincc has a relative
    # error of about 2e-9 for more than 20 children; hence the wider tolerance there.
    cases = [(k, 1e-9, _random_pvalues((1000, k), seed=115 + k)) for k in (2, 5, 20)]
    cases += [(k, 1e-8, _uniform((1000, k), _generator(118 + k)).to(_default_device())) for k in (21, 30, 64)]

    for num_children, rtol, p in cases:
        expected = special.gammaincc(num_children, -np.log(p.cpu().numpy()).sum(-1))
        assert_pvalues_close(Fisher().combine(p), torch.from_numpy(expected), rtol=rtol)


def test_harmonic_rules_closed_forms():
    values = [1e-300, 1e-12, 1e-3, 0.2, 0.9, 1.0]
    column = torch.tensor(values, dtype=torch.float64, device=_default_device())

    for num_children in (2, 3, 4, 5, 8, 16, 30):
        equal = column.unsqueeze(-1).expand(len(values), num_children)
        harmonic = HarmonicMean().combine(equal)
        l_k = harmonic_number(num_children)
        assert_pvalues_close(harmonic, harmonic_mean_multiplier(num_children) * column, rtol=1e-12)
        assert_pvalues_close(HarmonicMeanStar().combine(equal), harmonic.clamp_max(1.0), rtol=1e-12)
        assert_pvalues_close(GridHarmonic().combine(equal), (l_k * column).clamp_max(1.0), rtol=1e-12)
        # HarmonicMeanStar of one small input among ones, at every position, is (1/c) * small.
        for small in (1e-300, 1e-12, 1e-4):
            p = torch.ones((num_children, num_children), dtype=torch.float64, device=column.device)
            star = HarmonicMeanStar().combine(p.fill_diagonal_(small))
            assert_pvalues_close(
                star, torch.full_like(star, small * harmonic_star_inv_c(num_children)), rtol=1e-12
            )
    # For two children: GridHarmonic is min(3 p_(1), 1.5 p_(2)), HarmonicMeanStar the clipped Bonferroni.
    p = _random_pvalues((2000, 2), seed=160)
    expected = torch.minimum(3.0 * p.amin(-1), 1.5 * p.amax(-1)).clamp_max(1.0)
    assert_pvalues_close(GridHarmonic().combine(p), expected, rtol=1e-12)
    assert_pvalues_close(HarmonicMeanStar().combine(p), (2.0 * p.amin(-1)).clamp_max(1.0), rtol=1e-12)


def test_grid_harmonic_matches_exact_enumeration():
    for num_children in range(2, 11):
        regular = _grid_harmonic_inputs(num_children, seed=170 + num_children)
        # Both ends of the bisection near 1e-200: their product underflows, the midpoint uses logs.
        tiny = 1e-200 * _uniform((24, num_children), _generator(185 + num_children))
        for rows in (regular, tiny):
            actual = GridHarmonic().combine(rows.to(_default_device()))
            expected = [float(_exact_grid_harmonic(row)) for row in rows.tolist()]
            assert_pvalues_close(actual, expected, rtol=1e-12)
        # A result equal to Hommel's bound does not depend on any midpoint.
        hommel = harmonic_number(num_children) * Simes().combine(tiny.to(actual.device))
        assert num_children < 4 or int((actual < hommel * (1.0 - 1e-9)).sum()) >= 4, num_children


def test_grid_harmonic_with_missing_children_matches_exact_enumeration():
    device = _default_device()
    for num_children in (8, 10, 12):
        generator = _generator(180 + num_children)
        # Without a dominating child the result lies below Hommel's bound.
        moderate = 0.2 * _uniform((24, num_children), generator)
        p = torch.cat([_grid_harmonic_inputs(num_children, seed=280 + num_children), moderate])
        observed = _uniform(tuple(p.shape), generator) < 0.7
        masked_p, mask = torch.where(observed, p, math.nan).to(device), observed.to(device)

        actual = GridHarmonic().combine(masked_p, observed=mask)

        expected = [float(_exact_grid_harmonic(row[kept].tolist())) for row, kept in zip(p, observed)]
        assert_pvalues_close(actual, expected, rtol=1e-12)
        # The bisection must decide rows with fewer observed children than slots.
        k_obs = observed.sum(-1)
        l_k = torch.tensor([harmonic_number(max(int(k), 1)) for k in k_obs], dtype=torch.float64)
        hommel = l_k.to(device) * Simes().combine(masked_p, observed=mask)
        in_bisection = ((k_obs >= 4) & (k_obs < num_children)).to(device)
        decided = int((in_bisection & (actual < hommel * (1.0 - 1e-9)) & (actual < 1.0)).sum())
        assert decided >= 10, f"K={num_children}: only {decided} rows decided by the bisection"


def test_harmonic_mean_star_matches_second_definition():
    # p <= eps  <=>  a_k * HM(min(p_i, eps * d)) <= eps, for eps in (0, 1).
    for num_children in (3, 4, 5, 8, 16, 30):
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
        assert int(decided.sum()) > 0.9 * decided.numel(), num_children
        assert torch.equal((star <= eps)[decided], second[decided]), num_children


def test_harmonic_rules_of_subnormal_input():
    # 1 / 1e-310 overflows: HarmonicMeanStar keeps the term m = 1, GridHarmonic gives k * l_k * p_(1).
    p = torch.tensor([[1e-310, 0.3, 0.4, 0.5, 0.6]], dtype=torch.float64, device=_default_device())
    observed = torch.tensor([True, True, False, True, True], device=p.device)

    full = HarmonicMeanStar().combine(p)
    masked = HarmonicMeanStar().combine(p, observed=observed)

    assert bool((full > 0.0).all())
    assert_pvalues_close(full, p[:, 0] * harmonic_star_inv_c(5), rtol=1e-12)
    assert_pvalues_close(masked, p[:, 0] * harmonic_star_inv_c(4), rtol=1e-12)
    assert_pvalues_close(GridHarmonic().combine(p), 5.0 * harmonic_number(5) * p[:, 0], rtol=1e-12)


def test_harmonic_mean_star_is_upper_bound_of_formula_where_reciprocal_sums_overflow():
    # A term whose reciprocal sum overflows is left out of the minimum: valid, but only an upper bound.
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
    n = len(overflowing)

    actual = HarmonicMeanStar().combine(p)

    exact_values = [float(_exact_harmonic_mean_star(row)) for row in overflowing + regular]
    exact = torch.tensor(exact_values, dtype=torch.float64, device=actual.device)
    assert bool(p[:n].reciprocal().sum(-1).isinf().all())
    assert bool(p[n:].reciprocal().sum(-1).isfinite().all())
    assert bool((actual >= exact * (1.0 - 1e-12)).all())
    assert bool((actual <= p.amin(-1) * harmonic_star_inv_c(5) * (1.0 + 1e-12)).all())
    assert_pvalues_close(actual[n:], exact[n:], rtol=1e-12)


def test_sum_rule_closed_forms():
    p = _random_pvalues((100, 3), seed=232)
    weights = _random_weights((3,), seed=233)

    for num_children in (2, 3, 5, 16):
        uniform_p = _random_pvalues((500, num_children), seed=210 + num_children)
        uniform = torch.full((num_children,), 1.0 / num_children, dtype=torch.float64, device=p.device)
        assert_pvalues_close(
            ArithmeticMeanSqrtW().combine(uniform_p, weights=uniform), uniform_p.sum(-1), rtol=1e-12
        )
        assert_pvalues_close(
            ArithmeticMeanK().combine(uniform_p, weights=uniform), uniform_p.sum(-1), rtol=1e-12
        )
    a, c = am_sqrtw_coefficients(_weights([0.9, 0.1]), SumNodeContext(num_children=2))
    root_sum = math.sqrt(0.9) + math.sqrt(0.1)
    assert_pvalues_close(a, [math.sqrt(0.9) / root_sum, math.sqrt(0.1) / root_sum], rtol=1e-12)
    assert_pvalues_close(c.reshape(1), [root_sum**2], rtol=1e-12)
    # AM-k counts a child with weight zero in K.
    actual = ArithmeticMeanK().combine(p, weights=_weights([0.7, 0.3, 0.0]))
    assert_pvalues_close(actual, 3.0 * (0.7 * p[:, 0] + 0.3 * p[:, 1]), rtol=1e-12)
    assert torch.equal(MaxP().combine(p, weights=weights), p.amax(-1))
    # With or without the validity check, the coefficients are used as given.
    for check in (True, False):
        rule = WeightedArithmeticMean(_am_minw_coefficients, name="AM_minW", check_validity=check)
        assert_pvalues_close(
            rule.combine(p, weights=weights), (p * weights).sum(-1) / weights.amin(), rtol=1e-12
        )
    invalid = WeightedArithmeticMean(_old_adaptive_coefficients, name="old_adaptive", check_validity=False)
    actual = invalid.combine(p[:, :2], weights=_weights([0.9, 0.1]))
    assert_pvalues_close(actual, (0.9 * p[:, 0] + 0.1 * p[:, 1]) / 0.9, rtol=1e-12)


def test_sum_rule_tensor_contract():
    # Layout of a sum layer: p is (B, F, 1, R, Ci), the weights are (F, Co, R, Ci). Inputs that require
    # grad give no graph, float32 is cast to float64, and rows without observed children give exactly 1
    # whatever their values.
    p = _random_pvalues((5, 3, 1, 2, 4), seed=230)
    weights = _random_weights((3, 6, 2, 4), seed=231)
    row_observed = _random_mask((5, 3, 1, 2, 1), seed=240)
    observed = row_observed.expand(p.shape)

    for key in SUM_RULE_KEYS:
        rule = sum_rule(key)
        actual = rule.combine(p, weights=weights)
        per_channel = [rule.combine(p[:, :, 0], weights=weights[:, o]) for o in range(6)]
        assert_pvalues_close(actual, torch.stack(per_channel, dim=2), rtol=1e-12)
        with_grad = rule.combine(p.clone().requires_grad_(), weights=weights.clone().requires_grad_())
        assert not with_grad.requires_grad, key
        assert_pvalues_close(with_grad, actual, rtol=1e-12)
        single = rule.combine(p.to(torch.float32), weights=weights.to(torch.float32))
        double = rule.combine(p.to(torch.float32).double(), weights=weights.to(torch.float32).double())
        assert_pvalues_close(single, double, rtol=1e-12)  # also checks the dtype
        for value in (0.0, 0.5, 1.0, math.nan, math.inf):
            masked = rule.combine(torch.where(observed, p, value), weights=weights, observed=observed)
            assert_pvalues_close(masked, torch.where(row_observed.squeeze(-1), actual, 1.0), rtol=1e-12)


def test_sum_rule_raises_for_missing_weights_and_shape_mismatch():
    p = _random_pvalues((5, 3), seed=247)
    calls = [
        lambda rule: rule.combine(p, weights=_random_weights((4,), seed=248)),
        lambda rule: rule.combine(p, weights=_random_weights((2, 3), seed=249)),
        lambda rule: rule.combine(p, weights=p[0].softmax(-1), observed=p[:, :2] > 0),
    ]
    for key, call in itertools.product(SUM_RULE_KEYS, calls):
        with pytest.raises(ShapeError):
            call(sum_rule(key))
    for key in ("AM_k", "AM_sqrtW"):
        with pytest.raises(InvalidParameterError, match="weights"):
            sum_rule(key).combine(p)


def test_coefficient_function_contract():
    # Called once per call with float64 weights without grad and the given or default context; a
    # result that requires grad gives no graph.
    calls: list[tuple[Tensor, SumNodeContext]] = []
    scale = torch.ones((), dtype=torch.float64, device=_default_device(), requires_grad=True)

    def coefficients(weights: Tensor, context: SumNodeContext) -> tuple[Tensor, Tensor]:
        calls.append((weights, context))
        a, c = am_k_coefficients(weights, context)
        return a * scale, c * scale

    rule = WeightedArithmeticMean(coefficients, name="probe")
    weights = _random_weights((3, 4), seed=260).to(torch.float32).requires_grad_()
    p = _random_pvalues((7, 3, 4), seed=261)
    # K = 9 is not the number of children: the constant must come from the context.
    context = SumNodeContext(num_children=9)

    actual = rule.combine(p, weights=weights)
    with_context = rule.combine(p, weights=weights, context=context)

    assert len(calls) == 2
    assert calls[0][0].shape == (3, 4) and calls[0][0].dtype == torch.float64
    assert not calls[0][0].requires_grad and not actual.requires_grad
    assert calls[0][1] == SumNodeContext(num_children=4) and calls[1][1] is context
    expected = (p * weights.detach().double()).sum(-1)
    assert_pvalues_close(actual, 4.0 * expected, rtol=1e-12)
    assert_pvalues_close(with_context, 9.0 * expected, rtol=1e-12)


def test_validity_check_accepts_valid_coefficients():
    # The shipped coefficients also hold with zero weights; AM-minW is a valid user-defined choice; for
    # two equal weights the old adaptive constant min(2, 1 / 0.5) = 2 is the AM-k constant.
    valid = ([0.5, 0.5], [0.9, 0.1], [0.6, 0.3, 0.1], [0.4, 0.3, 0.15, 0.1, 0.05], [1 / 3] * 3)
    shipped = (am_k_coefficients, am_sqrtw_coefficients)
    cases = [*itertools.product(shipped, [*valid, [0.7, 0.3, 0.0], [1.0, 0.0]])]
    cases += [*itertools.product([_am_minw_coefficients], valid), (_old_adaptive_coefficients, [0.5, 0.5])]

    for coefficients, weights in cases:
        rule = WeightedArithmeticMean(coefficients, name="valid", check_validity=True)
        actual = rule.combine(_random_pvalues((10, len(weights)), seed=270), weights=_weights(weights))
        assert bool(torch.isfinite(actual).all()), f"{coefficients.__name__}, {weights}"


def test_validity_check_tolerates_rounding_only_and_ignores_zero_weight_child():
    # The tolerance is 1e-9, between the two shortfalls of c = 3 * (1 - shortfall) below.
    p = _random_pvalues((10, 3), seed=283)
    weights = _weights([0.5, 0.3, 0.2])

    def short_constant(shortfall: float) -> WeightedArithmeticMean:
        def coefficients(w: Tensor, context: SumNodeContext) -> tuple[Tensor, Tensor]:
            return w, w.new_full(w.shape[:-1], 3.0 * (1.0 - shortfall))

        return WeightedArithmeticMean(coefficients, name="short_constant")

    def one_child(w: Tensor, context: SumNodeContext) -> tuple[Tensor, Tensor]:
        return w.new_tensor([1.0, 0.0]), w.new_tensor(1.0)

    with pytest.raises(InvalidParameterError, match="valid test"):
        short_constant(1e-8).combine(p, weights=weights)
    actual = short_constant(1e-10).combine(p, weights=weights)
    assert_pvalues_close(actual, 3.0 * (1.0 - 1e-10) * (p * weights).sum(-1), rtol=1e-12)
    actual = WeightedArithmeticMean(one_child, name="one_child").combine(
        p[:, :2], weights=_weights([1.0, 0.0])
    )
    assert_pvalues_close(actual, p[:, 0], rtol=1e-12)


def test_validity_check_rejects_invalid_coefficients():
    p = _random_pvalues((10, 3), seed=274)
    # Coefficients a that are not finite and non-negative (a_i = 0 at a positive weight included),
    # constants c that are not finite and positive, and c = 1.9 below sum_i w_i / a_i = 2.
    invalid = [(a, 2.0) for a in ([0.0, 1.0], [-0.5, 0.5], [math.nan, 0.5], [math.inf, 0.5])]
    invalid += [([0.5, 0.5], c) for c in (0.0, -2.0, math.inf, math.nan, 1.9)]
    for a, c in invalid:

        def coefficients(weights: Tensor, context: SumNodeContext) -> tuple[Tensor, Tensor]:
            return weights.new_tensor(a), weights.new_tensor(c)

        with pytest.raises(InvalidParameterError):
            WeightedArithmeticMean(coefficients, name="invalid").combine(
                p[:, :2], weights=_weights([0.5, 0.5])
            )
    # The two invalid rules of the level tests fall short of sum_i w_i / a_i. A zero weight must stay out
    # of that sum (0 / 0 is NaN and would let c = 1 / 0.9 pass); one invalid node of a layer suffices.
    layer_weights = _weights([0.5, 0.5]).repeat(4, 1)
    layer_weights[2] = _weights([0.9, 0.1])
    cases = [
        (_old_adaptive_coefficients, p, _weights([0.6, 0.3, 0.1])),
        (_old_adaptive_coefficients, p, _weights([0.9, 0.1, 0.0])),
        (_old_adaptive_coefficients, _random_pvalues((10, 4, 2), seed=276), layer_weights),
        (_constant_only_coefficients, p[:, :2], _weights([0.9, 0.1])),
    ]
    for coefficients, values, weights in cases:
        rule = WeightedArithmeticMean(coefficients, name=coefficients.__name__)
        with pytest.raises(InvalidParameterError, match=f"{coefficients.__name__}.*do not give a valid test"):
            rule.combine(values, weights=weights)


def test_weighted_arithmetic_mean_raises_for_invalid_arguments():
    # A result that is not a pair is checked before unpacking, which would raise a builtin error or
    # split a tensor of two weights.
    cases = [
        (ShapeError, None, lambda w, context: (w.new_tensor(0.5), w.new_tensor(2.0))),
        (ShapeError, None, lambda w, context: (w, w.new_tensor([2.0]))),
        (InvalidTypeError, None, lambda w, context: (w, 2.0)),
        (InvalidTypeError, "tuple", lambda w, context: w),
        (InvalidTypeError, "tuple", lambda w, context: (w, w.sum(-1), w.sum(-1))),
        (InvalidTypeError, "tuple", lambda w, context: None),
    ]
    for num_children, (exception, match, coefficients) in itertools.product((2, 3), cases):
        p = _random_pvalues((5, num_children), seed=285)
        with pytest.raises(exception, match=match):
            WeightedArithmeticMean(coefficients, name="wrong").combine(
                p, weights=_weights([0.5] * num_children)
            )
    with pytest.raises(InvalidTypeError):
        WeightedArithmeticMean("am_k", name="not_callable")
    with pytest.raises(InvalidTypeError):
        WeightedArithmeticMean(am_k_coefficients, name=3)
    with pytest.raises(InvalidParameterError):
        WeightedArithmeticMean(am_k_coefficients, name="")


def test_rule_keeps_level_for_comonotone_inputs():
    for num_children, key in itertools.product((2, 3, 5), ANY_DEPENDENCE_KEYS):
        p = _uniform_grid(COMONOTONE_GRID_SIZE).unsqueeze(-1).expand(COMONOTONE_GRID_SIZE, num_children)
        pvalues = product_rule(key).combine(p)
        for level in LEVELS:
            rejections = _rejections(pvalues, level)
            assert rejections <= round(level * COMONOTONE_GRID_SIZE), (key, num_children, level, rejections)


def test_rule_keeps_level_for_antithetic_pair():
    for level, key in itertools.product(LEVELS, ANY_DEPENDENCE_KEYS):
        rejections = _rejections(product_rule(key).combine(_antithetic_pair(level)), level)
        assert rejections <= round(level * GRID_SIZE) + 2, (key, level, rejections)
        # The worst case for two children: the rules with a_2 = 2 reject at exactly the level.
        if key in EXACT_FOR_ANTITHETIC_KEYS:
            assert abs(rejections - level * GRID_SIZE) <= 2, (key, level, rejections)


def test_old_constant_exceeds_level_where_harmonic_mean_keeps_it():
    old_constant = math.e * math.log(2.0)
    for level in LEVELS:
        bound = 2.0 * level / old_constant
        pair = _antithetic_pair(bound)

        # The harmonic mean with the old constant e * log(2), as plain arithmetic.
        old_rate = _rejections(old_constant * _harmonic_mean(pair), level) / GRID_SIZE

        assert abs(old_rate - bound) <= 2.0 / GRID_SIZE and 1.05 * level < old_rate < 1.07 * level, old_rate
        assert _rejections(HarmonicMean().combine(pair), level) <= round(level * GRID_SIZE), level


def test_rules_do_not_create_tensors_on_default_device():
    # With "meta" as default device, a tensor that a rule creates without an explicit device cannot be
    # combined with the CPU inputs and raises.
    generator = _generator(300)
    p = _uniform((40, 6), generator)
    observed = _uniform((40, 6), generator) < 0.7
    weights = torch.softmax(_uniform((6,), generator), dim=-1)
    previous = _default_device()

    torch.set_default_device("meta")
    try:
        results = [product_rule(key).combine(p, observed=observed) for key in PRODUCT_RULE_KEYS]
        results += [sum_rule(key).combine(p, weights=weights, observed=observed) for key in SUM_RULE_KEYS]
    finally:
        torch.set_default_device(previous)

    for result in results:
        assert result.device.type == "cpu" and result.shape == (40,)
        assert bool(torch.isfinite(result).all())
