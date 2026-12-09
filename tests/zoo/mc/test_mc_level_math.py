"""Level simulations of the membership test.

A p-value is valid if a sample of the circuit gets ``p <= eps`` with a probability of at most ``eps``. Each
test samples ``NUM_ROWS`` rows from one circuit and compares the rejection rates at ``LEVELS`` with the
theory. With ``sigma(r) = sqrt(r * (1 - r) / NUM_ROWS)``, an exactness check (true rate known) accepts
``abs(rate - true rate) <= 4 * sigma(true rate)``, a validity check ``rate <= eps + 3 * sigma(eps)``.
Exactness checks also see small errors and errors that make p-values larger, so they are used wherever the
true rate is known: on circuits whose mixture components are far apart (every component but the generating
one has the p-value 0) and on products of leaves with uniform p-values. The rules and the pass are checked
deterministically in ``test_mc_combination_properties.py`` and ``test_mc_structure.py``.
"""

from __future__ import annotations

import functools
import math
import os
from collections.abc import Callable, Iterator

import numpy as np
import pytest
import torch
from torch import Tensor

from spflow.meta.data.scope import Scope
from spflow.modules.leaves.bernoulli import Bernoulli
from spflow.modules.leaves.categorical import Categorical
from spflow.modules.leaves.normal import Normal
from spflow.modules.leaves.poisson import Poisson
from spflow.modules.module import Module
from spflow.modules.products.product import Product
from spflow.modules.sums.sum import Sum
from spflow.zoo.mc.config import MembershipTestConfig
from spflow.zoo.mc.inference import membership_pvalues
from spflow.zoo.rat.rat_spn import RatSPN
from tests.zoo.mc.mc_test_utils import (
    SUM_RULE_KEYS,
    assert_no_failures,
    default_dtype,
    product_rule,
    sum_rule,
)

pytestmark = [pytest.mark.numerical, pytest.mark.integration_style]

NUM_ROWS = 50_000
LEVELS = (0.01, 0.05, 0.1)
NUM_SIGMAS = 4.0  # exactness checks
VALIDITY_SIGMAS = 3.0  # validity checks
MISSING_FRACTION = 0.3
POISSON_RATE = 3.0
# A circuit without product (sum) nodes never calls the product (sum) rule: any rule can fill that role.
ANY_SUM_KEY = "AM_k"
ANY_PRODUCT_KEY = "Fisher"

RateFunction = Callable[[float], float]


def _parameter(value: float | list[float]) -> Tensor:
    """Return a ``float64`` parameter of one leaf node: shape ``(1, 1, 1)``, or ``(1, 1, 1, K)``."""
    return torch.tensor([[[value]]], dtype=torch.float64)


def _normal(variable: int, loc: float, scale: float) -> Normal:
    return Normal(scope=Scope([variable]), loc=_parameter(loc), scale=_parameter(scale))


def _mixture(weights: list[float], children: list[Module]) -> Sum:
    return Sum(inputs=children, weights=torch.tensor(weights, dtype=torch.float64))


def _mixture_separated() -> Module:
    """Two components 12 standard deviations apart: the p-value of the wrong component is 0."""
    return _mixture([0.9, 0.1], [_normal(0, 0.0, 1.0), _normal(0, 12.0, 1.0)])


def _nested_separated(separation: float = 30.0) -> Module:
    """Sums and products in two levels over four variables; the children of a sum are far apart."""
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


def _discrete() -> Module:
    return _mixture(
        [0.35, 0.65], [_discrete_product(), _mixed_product(7.5, 0.8, [0.1, 0.25, 0.65], 1.5, 0.7)]
    )


def _poisson_leaf() -> Module:
    return Poisson(scope=Scope([0]), rate=_parameter(POISSON_RATE))


def _rat_spn_separated(outer_product: bool, separation: float = 50.0) -> Module:
    """RatSPN over six Normal variables (depth 2, two repetitions, two region nodes).

    ``separation`` moves the four leaf nodes of a variable apart, so that maxP passes the p-value of the
    leaf nodes that generated a row on to the root, whatever the weights are.
    """
    shape = (6, 2, 2)  # (features, channels, repetitions)
    generator = torch.Generator(device="cpu").manual_seed(0)
    loc = 2.0 * torch.randn(shape, generator=generator, dtype=torch.float64, device="cpu")
    loc = loc + separation * torch.arange(4, dtype=torch.float64, device="cpu").reshape(1, 2, 2)
    scale = 0.5 + torch.rand(shape, generator=generator, dtype=torch.float64, device="cpu")
    device = torch.empty(0).device
    with default_dtype(torch.float64):  # RatSPN creates its weights and buffers in the default dtype.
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
    "nested_separated": (_nested_separated, 105),
    "discrete": (_discrete, 106),
    "discrete_product": (_discrete_product, 107),
    "rat_separated": (functools.partial(_rat_spn_separated, False), 109),
    "rat_outer_separated": (functools.partial(_rat_spn_separated, True), 110),
    "poisson": (_poisson_leaf, 111),
}


# A cache and not a module-scoped fixture: a wider-scoped fixture runs before the conftest fixture that
# sets the test's default device.
@functools.cache
def _null_sample(name: str) -> tuple[Module, Tensor]:
    """Build the circuit ``name`` and sample ``NUM_ROWS`` float64 rows from it."""
    build, seed = CIRCUITS[name]
    torch.manual_seed(seed)  # RatSPN draws its weights from torch's generator ...
    np.random.seed(seed)  # noqa: NPY002  # ... and its feature groups from numpy's.
    model = build()
    num_columns = max(model.scope.query) + 1
    with torch.no_grad():
        # A float64 evidence tensor keeps the dtype; sample(num_samples=...) would return float32 rows.
        data = model.sample(data=torch.full((NUM_ROWS, num_columns), float("nan"), dtype=torch.float64))
    assert data.dtype == torch.float64
    assert not bool(torch.isnan(data).any())
    return model, data


@pytest.fixture(autouse=True, scope="module")
def _module_resources() -> Iterator[None]:
    """Share the cores between pytest-xdist workers, and release the cached samples after the module.

    torch starts one thread per core for the large tensors, which slows down workers on shared cores.
    """
    num_workers = int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1"))
    previous = torch.get_num_threads()
    if num_workers > 1:
        torch.set_num_threads(max(1, min(previous, (os.cpu_count() or 1) // num_workers)))
    try:
        yield
    finally:
        torch.set_num_threads(previous)
        _null_sample.cache_clear()


def _config(sum_key: str, product_key: str, **options: str) -> MembershipTestConfig:
    return MembershipTestConfig(sum_rule=sum_rule(sum_key), product_rule=product_rule(product_key), **options)


def _rejection_rates(pvalues: Tensor) -> dict[float, float]:
    return {level: float((pvalues <= level).double().mean()) for level in LEVELS}


def _sigma(rate: float, num_rows: int) -> float:
    """Return the standard deviation of an observed rejection rate whose true value is ``rate``."""
    return math.sqrt(rate * (1.0 - rate) / num_rows)


def _nominal_rate(level: float) -> float:
    return level


def _level_failures(label: str, pvalues: Tensor, true_rate: RateFunction | None = None) -> list[str]:
    """Describe every level at which the rejection rate is not accepted.

    Without ``true_rate`` the check is one-sided (validity), with it two-sided against ``true_rate(level)``.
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


def test_sum_rule_is_exact_on_separated_mixture():
    # A row of component i has p = c * a_i * p_i with a uniform p_i: AM-k and AM-sqrtW meet their validity
    # condition with equality, and maxP returns p_i.
    model, data = _null_sample("mixture_separated")
    failures = []
    for sum_key in SUM_RULE_KEYS:
        config = _config(sum_key, ANY_PRODUCT_KEY)
        failures += _level_failures(config.name(), membership_pvalues(model, data, config), _nominal_rate)
    assert_no_failures(failures)


@pytest.mark.parametrize("circuit", ["nested_separated", "rat_separated", "rat_outer_separated"])
def test_max_p_with_fisher_is_exact_on_separated_circuit(circuit: str):
    # maxP returns the p-value of the one child that fits the row, and Fisher of independent uniform
    # p-values is uniform: the root p-value is uniform, also for the observed part of a row with missing
    # values (a missing child counted as p = 1 would make the test conservative instead).
    model, data = _null_sample(circuit)
    config = _config("maxP", "Fisher")
    failures = _level_failures(config.name(), membership_pvalues(model, data, config), _nominal_rate)

    generator = torch.Generator(device="cpu").manual_seed(22)
    missing = torch.rand(data.shape, generator=generator, dtype=data.dtype, device="cpu") < MISSING_FRACTION
    data = data.masked_fill(missing.to(data.device), float("nan"))
    pvalues = membership_pvalues(model, data, config)
    has_observed_value = ~torch.isnan(data).all(dim=1)  # a fully missing row has p = 1
    failures += _level_failures(
        f"{config.name()}, missing values", pvalues[has_observed_value], _nominal_rate
    )
    assert_no_failures(failures)


def test_randomized_mode_is_exact_on_product_of_discrete_leaves():
    # Randomized leaf p-values are uniform and, for different variables, independent: Fisher and Simes
    # are exact, and Bonferroni rejects with the probability 1 - (1 - eps / k) ** k.
    model, data = _null_sample("discrete_product")
    num_children = 4
    true_rates: dict[str, RateFunction] = {
        "Fisher": _nominal_rate,
        "Simes": _nominal_rate,
        "Bonferroni": lambda level: 1.0 - (1.0 - level / num_children) ** num_children,
    }
    failures = []
    for product_key, true_rate in true_rates.items():
        config = _config(ANY_SUM_KEY, product_key, discrete_mode="randomized")
        failures += _level_failures(
            config.name(), membership_pvalues(model, data, config, seed=12), true_rate
        )
    assert_no_failures(failures)


def test_randomized_mode_keeps_level_on_discrete_circuit():
    # All leaves of a variable share their random number, which makes the children of the sum node more
    # dependent than the data do. A sum rule must be valid for that.
    model, data = _null_sample("discrete")
    failures = []
    for sum_key, product_key in [("AM_k", "Fisher"), ("AM_sqrtW", "Simes"), ("maxP", "Bonferroni")]:
        config = _config(sum_key, product_key, discrete_mode="randomized")
        failures += _level_failures(config.name(), membership_pvalues(model, data, config, seed=11))
    assert_no_failures(failures)


def test_mid_p_exceeds_level_on_poisson_leaf():
    # Negative control: the exact mode counts the whole probability of the observed value in both tails;
    # mid-p counts half of it and gives no guarantee.
    model, data = _null_sample("poisson")
    exact = _config(ANY_SUM_KEY, ANY_PRODUCT_KEY)
    mid_p = _config(ANY_SUM_KEY, ANY_PRODUCT_KEY, discrete_mode="midp")
    mid_p_pvalues = membership_pvalues(model, data, mid_p)

    assert_no_failures(_level_failures(exact.name(), membership_pvalues(model, data, exact)))
    assert _level_failures(mid_p.name(), mid_p_pvalues)
    # At 0.05 mid-p rejects x = 0 (p = exp(-3) = 0.0498) and x >= 7 (p <= 0.0454), probability 0.0833.
    level = 0.05
    rate = _rejection_rates(mid_p_pvalues)[level]
    assert rate > level + 10.0 * _sigma(level, NUM_ROWS)
    pmf = [math.exp(-POISSON_RATE) * POISSON_RATE**x / math.factorial(x) for x in range(7)]
    true_rate = pmf[0] + 1.0 - math.fsum(pmf)
    assert abs(rate - true_rate) <= NUM_SIGMAS * _sigma(true_rate, NUM_ROWS)
