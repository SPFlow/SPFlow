"""Level simulations of the membership test.

A p-value is valid if a row that is a sample of the circuit gets ``p <= eps`` with a probability of at
most ``eps``. Each test takes ``NUM_ROWS`` rows sampled from one circuit, evaluates several
configurations on these rows and compares the rejection rates at the levels ``LEVELS`` with what the
theory allows. With ``sigma(r) = sqrt(r * (1 - r) / NUM_ROWS)`` the acceptance is

- validity, for every configuration: ``rate(p <= eps) <= eps + 3 * sigma(eps)``;
- exactness, where the true rate is known: ``abs(rate - true rate) <= 4 * sigma(true rate)``.

The exactness checks use the factor 4 and not 3, because about 60 of them have a true rate at their
bound and the random stream differs between devices and torch versions: at 3 sigma about one new
stream in ten would fail one of them, at 4 sigma one in 300. The validity checks keep the factor 3:
every valid configuration without a known true rate is conservative and lies far below its bound.

The true rate is known in three situations:

- A mixture whose components are far apart, so that every component but the one that generated the
  row has the p-value 0: all three sum rules are exact.
- A product of leaves with uniform p-values (continuous leaves, or discrete leaves in randomized
  mode): Fisher and Simes are exact and Bonferroni has a closed form.
- A circuit whose mixture components are far apart in every variable, with maxP at the sum nodes
  and Fisher or Simes at the product nodes: the p-value of the root is uniform, with and without
  missing values.

Everywhere else a valid configuration is conservative, often by a wide margin. A validity check
therefore sees only an error that makes p-values much too small, while an exactness check also sees
a small error and an error that makes p-values larger. Neither replaces the comparisons with
reference values in the other test files. The negative controls show that the checks fail for an
invalid sum rule and for the mid-p p-values of a discrete leaf, which give no guarantee.

The dependence checks of the rules (comonotone and antithetic p-values) are checks of
single rules and live in ``test_mc_combination_properties.py``. Under the null hypothesis of a
circuit the children of a product node are independent, and the validity of a sum rule does not
depend on the dependence between its children. The one dependence that the pass itself adds is
checked here: the randomized mode uses the same random number for all leaves of a variable.

Runtime: about 17 s on eight CPU cores (budget 30 s), in one process and also with
``pytest -n 4``. The fixture ``_module_resources`` shares the cores between the workers of
pytest-xdist; without it the module takes more than twice as long there.

If a slower machine needs less, trim the validity checks, which see the least, in this order:

1. The discrete circuit: ``REDUCED_PAIRS`` instead of ``ALL_PAIRS`` (saves about 2 s). Its rates are
   at least 35 standard deviations below the level for every pair.
2. ``REDUCED_PAIRS``: one pair per sum rule, namely AM-k with Simes, AM-sqrtW with Fisher and maxP
   with Fisher (about 4 s). On the RatSPN and with missing values these have the rates closest to
   the level.
3. The nested circuit: ``REDUCED_PAIRS`` instead of ``ALL_PAIRS`` (about 1 s).

Never remove an entry of ``EXACT_CASES``, a negative control, or rows. The RatSPN entries of
``EXACT_CASES`` are the only checks of the layered modules that see an error in either direction,
and the tolerance of every check grows with ``1 / sqrt(NUM_ROWS)``.
"""

from __future__ import annotations

import functools
import itertools
import math
import os
from collections.abc import Callable, Iterator

import numpy as np
import pytest
import torch
from torch import Tensor

from spflow.exceptions import InvalidParameterError
from spflow.meta.data.scope import Scope
from spflow.modules.leaves.bernoulli import Bernoulli
from spflow.modules.leaves.categorical import Categorical
from spflow.modules.leaves.normal import Normal
from spflow.modules.leaves.poisson import Poisson
from spflow.modules.module import Module
from spflow.modules.products.product import Product
from spflow.modules.sums.sum import Sum
from spflow.zoo.mc.combination import SumNodeContext, WeightedArithmeticMean
from spflow.zoo.mc.config import MembershipTestConfig
from spflow.zoo.mc.inference import membership_pvalues
from spflow.zoo.rat.rat_spn import RatSPN
from tests.zoo.mc.mc_test_utils import (
    PRODUCT_RULE_KEYS,
    SUM_RULE_KEYS,
    default_dtype,
    product_rule,
    sum_rule,
)

pytestmark = [pytest.mark.slow, pytest.mark.numerical, pytest.mark.integration_style]

NUM_ROWS = 200_000
LEVELS = (0.01, 0.05, 0.1)
NUM_SIGMAS = 4.0  # exactness checks: the true rate is known
VALIDITY_SIGMAS = 3.0  # validity checks: the rate may not exceed the level
MISSING_FRACTION = 0.3
SIDES = ("both", "left", "right")

ALL_PAIRS = tuple(itertools.product(SUM_RULE_KEYS, PRODUCT_RULE_KEYS))
# Every rule at least once and every sum rule three times. The least conservative product rules are
# preferred, because their rates are the closest to the level.
REDUCED_PAIRS = (
    ("AM_k", "Simes"),
    ("AM_k", "HMean"),
    ("AM_k", "maxP"),
    ("AM_sqrtW", "Fisher"),
    ("AM_sqrtW", "Bonferroni"),
    ("AM_sqrtW", "HMean_grid"),
    ("maxP", "Fisher"),
    ("maxP", "Simes"),
    ("maxP", "HMean_star"),
)
# A circuit without a product node never calls the product rule, and one without a sum node never
# calls the sum rule: only the distinct configurations are evaluated there.
ANY_SUM_KEY = "AM_k"
ANY_PRODUCT_KEY = "Fisher"
# (circuit, product rule) with a uniform root p-value if the sum rule is maxP: the mixture components
# are far apart in every variable, and the product rule returns a uniform p-value for independent
# uniform children. Fisher is used on the RatSPNs because it also sees a child that is merged twice.
EXACT_CASES = (
    ("nested_separated", "Fisher"),
    ("nested_separated", "Simes"),
    ("rat_separated", "Fisher"),
    ("rat_outer_separated", "Fisher"),
)
SEPARATED_MIXTURE_WEIGHTS = (0.9, 0.1)
POISSON_RATE = 3.0

RateFunction = Callable[[float], float]
CoefficientFunction = Callable[[Tensor, SumNodeContext], tuple[Tensor, Tensor]]


# --------------------------------------------------------------------------------------------------
# Circuits
# --------------------------------------------------------------------------------------------------


def _parameter(value: float | list[float]) -> Tensor:
    """Return a ``float64`` parameter of one leaf node: shape ``(1, 1, 1)``, or ``(1, 1, 1, K)``."""
    return torch.tensor([[[value]]], dtype=torch.float64)


def _normal(variable: int, loc: float, scale: float) -> Normal:
    return Normal(scope=Scope([variable]), loc=_parameter(loc), scale=_parameter(scale))


def _mixture(weights: list[float], children: list[Module]) -> Sum:
    return Sum(inputs=children, weights=torch.tensor(weights, dtype=torch.float64))


def _mixture_separated() -> Module:
    """Two components 12 standard deviations apart: the p-value of the wrong component is 0."""
    return _mixture(list(SEPARATED_MIXTURE_WEIGHTS), [_normal(0, 0.0, 1.0), _normal(0, 12.0, 1.0)])


def _mixture_overlap() -> Module:
    return _mixture([0.5, 0.3, 0.2], [_normal(0, -1.0, 1.0), _normal(0, 0.5, 1.5), _normal(0, 2.5, 0.8)])


def _product5() -> Module:
    return Product(inputs=[_normal(i, float(i), 1.0 + 0.3 * i) for i in range(5)])


def _nested(separation: float) -> Module:
    """Two levels of sums and products over four variables.

    ``separation = 0`` gives the circuit of the reference fixture. A large ``separation`` moves the
    children of both sum nodes apart in every variable: a child that did not generate the row then
    has the p-value 0, also if only a part of the row is observed.
    """
    inner = _mixture(
        [0.6, 0.4],
        [
            Product(inputs=[_normal(2, 0.0, 1.0), _normal(3, 0.0, 1.0)]),
            Product(inputs=[_normal(2, 2.0 + separation, 1.0), _normal(3, -1.0 - separation, 0.5)]),
        ],
    )
    first = Product(inputs=[_normal(0, 0.0, 1.0), _normal(1, 1.0, 2.0), inner])
    second = Product(
        inputs=[
            Product(inputs=[_normal(0, 2.0 + separation, 1.5), _normal(1, -1.0 - separation, 1.0)]),
            _normal(2, 1.0 - separation, 1.0),
            _normal(3, separation, 2.0),
        ]
    )
    return _mixture([0.3, 0.7], [first, second])


def _mixed_product(rate: float, success: float, probs: list[float], loc: float, scale: float) -> Product:
    """Product of a Poisson, a Bernoulli, a Categorical and a Normal leaf over the variables 0 to 3."""
    return Product(
        inputs=[
            Poisson(scope=Scope([0]), rate=_parameter(rate)),
            Bernoulli(scope=Scope([1]), probs=_parameter(success)),
            Categorical(scope=Scope([2]), probs=_parameter(probs)),
            _normal(3, loc, scale),
        ]
    )


def _discrete_product() -> Module:
    return _mixed_product(POISSON_RATE, 0.3, [0.5, 0.3, 0.2], 0.0, 1.0)


def _poisson_leaf() -> Module:
    return Poisson(scope=Scope([0]), rate=_parameter(POISSON_RATE))


def _discrete() -> Module:
    return _mixture(
        [0.35, 0.65], [_discrete_product(), _mixed_product(7.5, 0.8, [0.1, 0.25, 0.65], 1.5, 0.7)]
    )


def _rat_spn(separation: float, outer_product: bool) -> Module:
    """RatSPN over six variables: depth 2, two repetitions, two region nodes, Normal leaves.

    A large ``separation`` moves the four leaf nodes of a variable (two channels in two repetitions)
    apart. A row then has a p-value above 0 only at the leaf nodes that generated it, and maxP passes
    the p-values of the products of these leaf nodes on to the root, whatever the weights are.
    """
    shape = (6, 2, 2)  # (features, channels, repetitions)
    generator = torch.Generator(device="cpu").manual_seed(0)
    loc = 2.0 * torch.randn(shape, generator=generator, dtype=torch.float64, device="cpu")
    loc = loc + separation * torch.arange(4, dtype=torch.float64, device="cpu").reshape(1, 2, 2)
    scale = 0.5 + torch.rand(shape, generator=generator, dtype=torch.float64, device="cpu")
    device = torch.empty(0).device
    # RatSPN creates its weights and buffers in the default dtype.
    with default_dtype(torch.float64):
        leaf = Normal(scope=Scope(list(range(6))), loc=loc.to(device), scale=scale.to(device))
        return RatSPN(
            leaf_modules=[leaf],
            n_root_nodes=1,
            n_region_nodes=2,
            num_repetitions=2,
            depth=2,
            outer_product=outer_product,
        )


# Name -> (builder, seed of the circuit and of its sample).
CIRCUITS: dict[str, tuple[Callable[[], Module], int]] = {
    "mixture_separated": (_mixture_separated, 101),
    "mixture_overlap": (_mixture_overlap, 102),
    "product5": (_product5, 103),
    "nested": (functools.partial(_nested, 0.0), 104),
    "nested_separated": (functools.partial(_nested, 30.0), 105),
    "discrete": (_discrete, 106),
    "discrete_product": (_discrete_product, 107),
    "rat_small": (functools.partial(_rat_spn, 0.0, False), 108),
    "rat_separated": (functools.partial(_rat_spn, 50.0, False), 109),
    "rat_outer_separated": (functools.partial(_rat_spn, 50.0, True), 110),
    "poisson": (_poisson_leaf, 111),
}


# A cache and not a module-scoped fixture: a fixture of a wider scope runs before the conftest fixture
# that sets the default device of a test, so its tensors could be on another device than the test's.
@functools.cache
def _null_sample(name: str) -> tuple[Module, Tensor]:
    """Build the circuit ``name`` and sample ``NUM_ROWS`` rows from it, once per run of the module."""
    build, seed = CIRCUITS[name]
    # RatSPN draws its weights from torch's global generator and its feature groups from numpy's.
    torch.manual_seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    model = build()
    num_columns = max(model.scope.query) + 1
    with torch.no_grad():
        # sample(num_samples=...) returns float32 rows; a float64 evidence tensor keeps the dtype.
        data = model.sample(data=torch.full((NUM_ROWS, num_columns), float("nan"), dtype=torch.float64))
    assert data.dtype == torch.float64
    assert not bool(torch.isnan(data).any())
    return model, data


@pytest.fixture(autouse=True, scope="module")
def _module_resources() -> Iterator[None]:
    """Share the cores between the workers of pytest-xdist, and release the samples after the module.

    torch starts one thread per core for the tensors of ``NUM_ROWS`` rows. With several workers on
    the same cores that makes the module slower than a run in one process.
    """
    num_workers = int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1"))
    previous = torch.get_num_threads()
    if num_workers > 1:
        torch.set_num_threads(max(1, min(previous, (os.cpu_count() or 1) // num_workers)))
    try:
        yield
    finally:
        torch.set_num_threads(previous)
        # The cache would otherwise keep the samples (about 70 MB) until the test process ends.
        _null_sample.cache_clear()


def _with_missing_values(data: Tensor, seed: int) -> Tensor:
    """Set every entry to NaN with probability ``MISSING_FRACTION``, independently of the values."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    missing = (
        torch.rand(data.shape, generator=generator, dtype=torch.float64, device="cpu") < MISSING_FRACTION
    )
    return data.masked_fill(missing.to(data.device), float("nan"))


# --------------------------------------------------------------------------------------------------
# Acceptance
# --------------------------------------------------------------------------------------------------


def _config(sum_key: str, product_key: str, **options: str) -> MembershipTestConfig:
    return MembershipTestConfig(sum_rule=sum_rule(sum_key), product_rule=product_rule(product_key), **options)


def _rejection_rates(pvalues: Tensor) -> dict[float, float]:
    """Return the fraction of the rows with ``p <= eps`` for every level ``eps``."""
    return {level: float((pvalues <= level).double().mean()) for level in LEVELS}


def _sigma(rate: float, num_rows: int) -> float:
    """Return the standard deviation of an observed rejection rate whose true value is ``rate``."""
    return math.sqrt(rate * (1.0 - rate) / num_rows)


def _nominal_rate(level: float) -> float:
    """Return the rejection rate of an exact test, which is the level itself."""
    return level


def _level_failures(label: str, pvalues: Tensor, true_rate: RateFunction | None = None) -> list[str]:
    """Describe every level at which the rejection rate of ``pvalues`` is not accepted.

    Without ``true_rate`` the check is the validity of the p-values: the rate may exceed the level by
    the tolerance at most. With ``true_rate`` the check is two-sided: the rate must be
    ``true_rate(level)`` up to the tolerance.
    """
    num_rows = pvalues.numel()
    failures = []
    for level, rate in _rejection_rates(pvalues).items():
        if true_rate is None:
            bound = level + VALIDITY_SIGMAS * _sigma(level, num_rows)
            accepted, expectation = rate <= bound, f"at most {bound:.6f}"
        else:
            expected = true_rate(level)
            tolerance = NUM_SIGMAS * _sigma(expected, num_rows)
            accepted, expectation = abs(rate - expected) <= tolerance, f"{expected:.6f} +- {tolerance:.6f}"
        if not accepted:
            failures.append(f"{label}: rate(p <= {level}) = {rate:.6f}, accepted: {expectation}")
    return failures


def _independent_product_rates(num_children: int) -> dict[str, RateFunction]:
    """Return the known rejection rates of a product node with independent uniform children.

    Fisher and Simes are exact. Bonferroni rejects if the smallest of the ``k`` p-values is at most
    ``eps / k``, which has the probability ``1 - (1 - eps / k) ** k``.
    """
    return {
        "Fisher": _nominal_rate,
        "Simes": _nominal_rate,
        "Bonferroni": lambda level: 1.0 - (1.0 - level / num_children) ** num_children,
    }


def _assert_no_failures(failures: list[str]) -> None:
    assert not failures, f"{len(failures)} level check(s) failed:\n" + "\n".join(failures)


# --------------------------------------------------------------------------------------------------
# Sum rules
# --------------------------------------------------------------------------------------------------


def test_sum_rule_is_exact_on_separated_mixture():
    # A row of component i has p = c * a_i * p_i with a uniform p_i, because the other p-value is 0.
    # AM-k and AM-sqrtW meet their validity condition with equality, and maxP returns p_i.
    model, data = _null_sample("mixture_separated")

    failures = []
    for sum_key in SUM_RULE_KEYS:
        config = _config(sum_key, ANY_PRODUCT_KEY)
        failures += _level_failures(config.name(), membership_pvalues(model, data, config), _nominal_rate)

    _assert_no_failures(failures)


def test_sum_rule_keeps_level_on_overlapping_mixture():
    model, data = _null_sample("mixture_overlap")

    failures = []
    for sum_key, side in itertools.product(SUM_RULE_KEYS, SIDES):
        config = _config(sum_key, ANY_PRODUCT_KEY, side=side)
        failures += _level_failures(config.name(), membership_pvalues(model, data, config))

    _assert_no_failures(failures)


# --------------------------------------------------------------------------------------------------
# Product rules
# --------------------------------------------------------------------------------------------------


def test_product_rule_keeps_level_on_product_of_normal_leaves():
    model, data = _null_sample("product5")
    true_rates = _independent_product_rates(num_children=5)

    failures = []
    for product_key in PRODUCT_RULE_KEYS:
        config = _config(ANY_SUM_KEY, product_key)
        pvalues = membership_pvalues(model, data, config)
        failures += _level_failures(config.name(), pvalues, true_rates.get(product_key))

    _assert_no_failures(failures)


# --------------------------------------------------------------------------------------------------
# Sum and product rules together
# --------------------------------------------------------------------------------------------------


def test_every_rule_pair_keeps_level_on_nested_circuit():
    model, data = _null_sample("nested")
    configs = [_config(sum_key, product_key) for sum_key, product_key in ALL_PAIRS]
    # One-sided tests for the two pairs whose rates are the closest to the level.
    for sum_key, side in itertools.product(["maxP", "AM_sqrtW"], ["left", "right"]):
        configs.append(_config(sum_key, "Fisher", side=side))

    failures = []
    for config in configs:
        failures += _level_failures(config.name(), membership_pvalues(model, data, config))

    _assert_no_failures(failures)


def test_reduced_rule_pairs_keep_level_on_rat_spn():
    model, data = _null_sample("rat_small")

    failures = []
    for sum_key, product_key in REDUCED_PAIRS:
        config = _config(sum_key, product_key)
        failures += _level_failures(config.name(), membership_pvalues(model, data, config))

    _assert_no_failures(failures)


@pytest.mark.parametrize(("circuit", "product_key"), EXACT_CASES)
def test_max_p_with_exact_product_rule_is_exact_on_separated_circuit(circuit, product_key):
    # maxP returns the p-value of the one child that fits the row (the others have p = 0), and Fisher
    # and Simes of independent uniform p-values are uniform. The p-value of the root is then uniform,
    # so that the two-sided check also sees errors at inner nodes that make a p-value larger.
    model, data = _null_sample(circuit)
    config = _config("maxP", product_key)

    pvalues = membership_pvalues(model, data, config)

    _assert_no_failures(_level_failures(config.name(), pvalues, _nominal_rate))


# --------------------------------------------------------------------------------------------------
# Discrete leaves
# --------------------------------------------------------------------------------------------------


def test_every_rule_pair_keeps_level_on_discrete_circuit():
    model, data = _null_sample("discrete")

    failures = []
    for sum_key, product_key in ALL_PAIRS:
        config = _config(sum_key, product_key)
        failures += _level_failures(config.name(), membership_pvalues(model, data, config))

    _assert_no_failures(failures)


def test_randomized_mode_keeps_level_on_discrete_circuit():
    # All leaves of a variable share their random number, so the p-values of the children of the sum
    # node are more dependent than the data make them. A sum rule must be valid for that.
    model, data = _null_sample("discrete")
    pairs = [("AM_k", "Fisher"), ("AM_sqrtW", "Simes"), ("maxP", "Bonferroni"), ("maxP", "HMean_star")]

    failures = []
    for sum_key, product_key in pairs:
        config = _config(sum_key, product_key, discrete_mode="randomized")
        failures += _level_failures(config.name(), membership_pvalues(model, data, config, seed=11))

    _assert_no_failures(failures)


def test_randomized_mode_is_exact_on_product_of_discrete_leaves():
    # A randomized leaf p-value is uniform, and the leaves have different variables and therefore
    # independent random numbers.
    model, data = _null_sample("discrete_product")

    failures = []
    for product_key, true_rate in _independent_product_rates(num_children=4).items():
        config = _config(ANY_SUM_KEY, product_key, discrete_mode="randomized")
        pvalues = membership_pvalues(model, data, config, seed=12)
        failures += _level_failures(config.name(), pvalues, true_rate)

    _assert_no_failures(failures)


# --------------------------------------------------------------------------------------------------
# Missing values (marginal semantics)
# --------------------------------------------------------------------------------------------------


def test_reduced_rule_pairs_keep_level_with_values_missing_completely_at_random():
    model, data = _null_sample("nested")
    data = _with_missing_values(data, seed=21)

    failures = []
    for sum_key, product_key in REDUCED_PAIRS:
        config = _config(sum_key, product_key)
        failures += _level_failures(config.name(), membership_pvalues(model, data, config))

    _assert_no_failures(failures)


@pytest.mark.parametrize(("circuit", "product_key"), EXACT_CASES)
def test_marginal_semantics_is_exact_with_values_missing_completely_at_random(circuit, product_key):
    # The p-value of a row with missing values is the p-value of its observed part under the
    # marginal circuit, which is uniform here as it is for complete rows. A missing child that is
    # counted as an observed child with p = 1 would make the test conservative instead.
    model, data = _null_sample(circuit)
    data = _with_missing_values(data, seed=22)
    config = _config("maxP", product_key)

    pvalues = membership_pvalues(model, data, config)

    # A row without any observed value has p = 1 and is never rejected: it is left out of the rate.
    has_observed_value = ~torch.isnan(data).all(dim=1)
    _assert_no_failures(_level_failures(config.name(), pvalues[has_observed_value], _nominal_rate))


# --------------------------------------------------------------------------------------------------
# Negative controls: the level check fails for an invalid sum rule and for mid-p p-values
# --------------------------------------------------------------------------------------------------


def _old_adaptive_coefficients(weights: Tensor, context: SumNodeContext) -> tuple[Tensor, Tensor]:
    """Old default of the research code: ``a = w`` and ``c = min(2, 1 / max(w))``, not valid."""
    return weights, (1.0 / weights.amax(-1)).clamp_max(2.0)


def _constant_only_coefficients(weights: Tensor, context: SumNodeContext) -> tuple[Tensor, Tensor]:
    """The constant of AM-sqrtW with the coefficients of AM-k: ``a = w``, ``c = (sum sqrt(w))^2``."""
    return weights, weights.sqrt().sum(-1) ** 2


# Name -> (coefficients, number of sigmas by which the rate must exceed the level).
# The true rate of the second rule is 1.25 * eps. At eps = 0.01 that is 11.2 sigma above the level,
# and the observed excess has a standard deviation of 1.1 sigma: a threshold of 10 sigma would fail
# for about one random stream in eight.
INVALID_SUM_RULES: dict[str, tuple[CoefficientFunction, float]] = {
    "old_adaptive_constant": (_old_adaptive_coefficients, 10.0),
    "am_sqrtw_constant_with_am_k_coefficients": (_constant_only_coefficients, 6.0),
}


@pytest.mark.parametrize("name", INVALID_SUM_RULES)
def test_invalid_sum_rule_exceeds_level_on_separated_mixture(name):
    coefficients, num_sigmas = INVALID_SUM_RULES[name]
    rule = WeightedArithmeticMean(coefficients, name=name, check_validity=False)
    config = MembershipTestConfig(sum_rule=rule, product_rule=product_rule(ANY_PRODUCT_KEY))
    model, data = _null_sample("mixture_separated")

    pvalues = membership_pvalues(model, data, config)

    # The check that the valid rules pass fails at every level ...
    assert len(_level_failures(name, pvalues)) == len(LEVELS)
    # ... and by a wide margin.
    for level, rate in _rejection_rates(pvalues).items():
        assert rate > level + num_sigmas * _sigma(level, NUM_ROWS)
    # A row of component i has p = c * w_i * p_i here, so that the rate is K * eps / c.
    weights = torch.tensor(SEPARATED_MIXTURE_WEIGHTS, dtype=torch.float64)
    constant = float(coefficients(weights, SumNodeContext(num_children=len(weights)))[1])
    _assert_no_failures(_level_failures(name, pvalues, lambda level: len(weights) * level / constant))


@pytest.mark.parametrize("name", INVALID_SUM_RULES)
def test_invalid_sum_rule_is_refused_by_validity_check(name):
    rule = WeightedArithmeticMean(INVALID_SUM_RULES[name][0], name=name, check_validity=True)
    config = MembershipTestConfig(sum_rule=rule, product_rule=product_rule(ANY_PRODUCT_KEY))
    model, data = _null_sample("mixture_separated")

    # The pass raises this exception for other reasons too: the message names the validity check.
    with pytest.raises(InvalidParameterError, match="do not give a valid test"):
        membership_pvalues(model, data[:8], config)


def test_mid_p_exceeds_level_on_poisson_leaf():
    # The exact mode counts the whole probability of the observed value in both tails and is valid.
    # Mid-p counts half of it and gives no guarantee: here it is the invalid configuration.
    model, data = _null_sample("poisson")
    exact = _config(ANY_SUM_KEY, ANY_PRODUCT_KEY)
    mid_p = _config(ANY_SUM_KEY, ANY_PRODUCT_KEY, discrete_mode="midp")

    exact_pvalues = membership_pvalues(model, data, exact)
    mid_p_pvalues = membership_pvalues(model, data, mid_p)

    _assert_no_failures(_level_failures(exact.name(), exact_pvalues))
    # The check that the exact mode passes fails for mid-p ...
    assert _level_failures(mid_p.name(), mid_p_pvalues)
    # ... at the level 0.05 and by a wide margin. Mid-p rejects x = 0 (p = exp(-3) = 0.0498) and
    # x >= 7 (p <= 0.0454) there, which has the probability 0.0833; the exact mode rejects x >= 8.
    level = 0.05
    rate = _rejection_rates(mid_p_pvalues)[level]
    assert rate > level + 10.0 * _sigma(level, NUM_ROWS)
    pmf = [math.exp(-POISSON_RATE) * POISSON_RATE**x / math.factorial(x) for x in range(7)]
    true_rate = pmf[0] + 1.0 - math.fsum(pmf)
    assert abs(rate - true_rate) <= NUM_SIGMAS * _sigma(true_rate, NUM_ROWS)
