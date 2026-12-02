"""Tests for the leaf p-values of Membership Circuits (``spflow.zoo.mc.leaves``)."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest
import torch
from scipy import special, stats
from torch import Tensor

from spflow.exceptions import (
    InvalidParameterCombinationError,
    InvalidParameterError,
    InvalidTypeError,
    ShapeError,
    UnsupportedOperationError,
)
from spflow.meta.data.scope import Scope
from spflow.modules.leaves.bernoulli import Bernoulli
from spflow.modules.leaves.binomial import Binomial
from spflow.modules.leaves.categorical import Categorical
from spflow.modules.leaves.cltree import CLTree
from spflow.modules.leaves.exponential import Exponential
from spflow.modules.leaves.gamma import Gamma
from spflow.modules.leaves.geometric import Geometric
from spflow.modules.leaves.histogram import Histogram
from spflow.modules.leaves.hypergeometric import Hypergeometric
from spflow.modules.leaves.laplace import Laplace
from spflow.modules.leaves.leaf import LeafModule
from spflow.modules.leaves.log_normal import LogNormal
from spflow.modules.leaves.negative_binomial import NegativeBinomial
from spflow.modules.leaves.normal import Normal
from spflow.modules.leaves.piecewise_linear import PiecewiseLinear
from spflow.modules.leaves.poisson import Poisson
from spflow.modules.leaves.uniform import Uniform
from spflow.modules.products.product import Product
from spflow.zoo.mc.leaves import leaf_pvalues
from tests.zoo.mc.mc_test_utils import assert_pvalues_close, load_fixture, nan_tensor

pytestmark = [pytest.mark.numerical]

FLOOR = 1e-300
SIDES = ("left", "right", "both")
MODES = ("exact", "midp", "randomized")
# (features, channels, repetitions) of the leaves in the reference tests.
SHAPE = (2, 3, 2)

Tails = tuple[np.ndarray, np.ndarray | float, np.ndarray]


@dataclass(frozen=True)
class LeafCase:
    """A leaf, observed values and an independent reference for its tail probabilities.

    Attributes:
        leaf: Leaf module built from explicit ``float64`` parameters of shape ``(F, C, R)``.
        x: Observed values of shape ``(N, F)``.
        tails: Maps ``x`` of shape ``(N, F, 1, 1)`` to ``(P(X < x), P(X = x), P(X > x))``, each
            broadcastable to ``(N, F, C, R)``. For an unordered family the three entries are the masses
            of the less likely values, of the equally likely values and (unused) zero.
        ordered: ``False`` for the Categorical family.
        loose: Marks the entries where torch's incomplete gamma functions are accurate to about 2e-9
            only; ``None`` if there are none.
    """

    leaf: LeafModule
    x: Tensor
    tails: Callable[[np.ndarray], Tails]
    ordered: bool = True
    loose: Callable[[np.ndarray], np.ndarray] | None = None


def to_numpy(tensor: Tensor) -> np.ndarray:
    """Move a tensor to CPU and convert it to numpy."""
    return tensor.detach().cpu().numpy()


def grid(
    low: float, high: float, device: torch.device | str | None, shape: tuple[int, ...] = SHAPE
) -> Tensor:
    """Return distinct ``float64`` parameter values in ``[low, high]``, one per leaf node."""
    return torch.linspace(low, high, math.prod(shape), dtype=torch.float64, device=device).reshape(shape)


def columns(device: torch.device | str | None, *values: list[float]) -> Tensor:
    """Stack one list of observed values per feature into ``x`` of shape ``(N, F)``."""
    return torch.tensor(values, dtype=torch.float64, device=device).T.contiguous()


def continuous_tails(distribution, mirrored=None) -> Callable[[np.ndarray], Tails]:
    """Reference tails of a continuous scipy distribution.

    scipy computes the survival function of some families as ``1 - cdf``. For those the upper tail is
    the cdf of ``-x`` under the mirrored distribution.
    """

    def tails(x: np.ndarray) -> Tails:
        upper = distribution.sf(x) if mirrored is None else mirrored.cdf(-x)
        return distribution.cdf(x), 0.0, upper

    return tails


def discrete_tails(distribution) -> Callable[[np.ndarray], Tails]:
    """Reference tails of an integer-valued scipy distribution with an infinite support."""

    def tails(x: np.ndarray) -> Tails:
        return distribution.cdf(np.ceil(x) - 1.0), distribution.pmf(x), distribution.sf(np.floor(x))

    return tails


def table_tails(distribution, size: int) -> Callable[[np.ndarray], Tails]:
    """Reference tails of a scipy distribution on ``0..size-1`` from direct sums of its pmf."""
    k = np.arange(size, dtype=np.float64).reshape(size, 1, 1, 1, 1)

    def tails(x: np.ndarray) -> Tails:
        pmf = distribution.pmf(k)  # (S, 1, F, C, R)
        return (
            np.where(k < x, pmf, 0.0).sum(axis=0),
            np.where(k == x, pmf, 0.0).sum(axis=0),
            np.where(k > x, pmf, 0.0).sum(axis=0),
        )

    return tails


def categorical_tails(probs: np.ndarray) -> Callable[[np.ndarray], Tails]:
    """Minimum-likelihood masses by hand: plain loops over rows and leaf nodes."""
    num_categories = probs.shape[-1]

    def tails(x: np.ndarray) -> Tails:
        less = np.zeros((x.shape[0], *probs.shape[:-1]))
        equal = np.zeros_like(less)
        for row, feature, channel, repetition in np.ndindex(*less.shape):
            value = x[row, feature, 0, 0]
            if value != np.floor(value) or not 0 <= value < num_categories:
                continue
            pmf = probs[feature, channel, repetition]
            less[row, feature, channel, repetition] = pmf[pmf < pmf[int(value)]].sum()
            equal[row, feature, channel, repetition] = pmf[pmf == pmf[int(value)]].sum()
        return less, equal, np.zeros_like(less)

    return tails


def histogram_tails(probs: np.ndarray, edges: np.ndarray) -> Callable[[np.ndarray], Tails]:
    """Reference tails of a Histogram leaf with one feature from ``scipy.stats.rv_histogram``."""

    def tails(x: np.ndarray) -> Tails:
        lower = np.zeros((x.shape[0], *probs.shape[:-1]))
        upper = np.zeros_like(lower)
        for channel, repetition in np.ndindex(*probs.shape[1:-1]):
            mass = probs[0, channel, repetition]
            forward = stats.rv_histogram((mass, edges), density=False)
            # rv_histogram.sf is 1 - cdf; the mirrored histogram gives the upper tail without that.
            mirrored = stats.rv_histogram((mass[::-1], -edges[::-1]), density=False)
            lower[:, 0, channel, repetition] = forward.cdf(x[:, 0, 0, 0])
            upper[:, 0, channel, repetition] = mirrored.cdf(-x[:, 0, 0, 0])
        return lower, 0.0, upper

    return tails


def loose_region(shape: np.ndarray, argument: np.ndarray) -> np.ndarray:
    """Mark where torch's incomplete gamma functions have a relative error of about 2e-9.

    This is the region of their asymptotic series: shape > 20 and the argument within 30 percent of the
    shape. For shapes between 200 and 225 the series reaches a little further (to 4.5 / sqrt(shape) of
    the shape); no reference case lies in that sliver. A value that fails at rtol 1e-9 next to the
    region is this effect and no error of the leaf code.
    """
    ratio = argument / np.where(shape > 20, shape, 1.0)
    return (shape > 20) & (ratio >= 0.7) & (ratio <= 1.3)


def gamma_case(concentration: Tensor, rate: Tensor, x: Tensor) -> LeafCase:
    """Build a Gamma case; the incomplete gamma function gets (concentration, rate * x)."""
    a, b = to_numpy(concentration), to_numpy(rate)
    return LeafCase(
        Gamma(Scope([0, 1]), concentration=concentration, rate=rate),
        x,
        continuous_tails(stats.gamma(a=a, scale=1.0 / b)),
        loose=lambda x: loose_region(a, b * x),
    )


def poisson_case(rate: Tensor, x: Tensor) -> LeafCase:
    """Build a Poisson case; the incomplete gamma functions get (ceil x, rate) and (floor x + 1, rate)."""
    mu = to_numpy(rate)
    return LeafCase(
        Poisson(Scope([0, 1]), rate=rate),
        x,
        discrete_tails(stats.poisson(mu)),
        loose=lambda x: loose_region(np.ceil(x), mu) | loose_region(np.floor(x) + 1.0, mu),
    )


def build_case(family: str, device: torch.device | str | None = None) -> LeafCase:
    """Build the reference case of a leaf family with parameters of shape ``(2, 3, 2)``.

    The Histogram leaf is univariate and has the shape ``(1, 3, 2)``. The two columns of ``x`` hold
    different values, and the parameters differ between the features, so a mix-up of columns fails.
    """
    scope = Scope([0, 1])
    if family == "Normal":
        loc, scale = grid(-1.0, 1.0, device), grid(0.5, 2.0, device)
        x = columns(device, [-80, -17, -3, 0.5, 1, 4, 18, 90], [-60, -9.5, -0.25, 0, 2.5, 7, 12, 75])
        reference = stats.norm(to_numpy(loc), to_numpy(scale))
        return LeafCase(Normal(scope, loc=loc, scale=scale), x, continuous_tails(reference))
    if family == "LogNormal":
        loc, scale = grid(-0.5, 1.0, device), grid(0.3, 1.5, device)
        x = columns(device, [-1, 0, 1e-30, 0.01, 1, 3, 50, 1e30], [-0.5, 0, 1e-12, 0.2, 0.9, 2.5, 400, 1e12])
        reference = stats.lognorm(s=to_numpy(scale), scale=np.exp(to_numpy(loc)))
        return LeafCase(LogNormal(scope, loc=loc, scale=scale), x, continuous_tails(reference))
    if family == "Exponential":
        rate = grid(0.2, 3.0, device)
        x = columns(device, [-2, 0, 1e-12, 0.3, 1, 5, 40, 300], [-0.1, 0, 1e-6, 0.05, 2, 9, 120, 2000])
        reference = stats.expon(scale=1.0 / to_numpy(rate))
        return LeafCase(Exponential(scope, rate=rate), x, continuous_tails(reference))
    if family == "Gamma":
        x = columns(device, [-1, 0, 1e-8, 0.5, 2, 10, 80, 400], [-3, 0, 1e-3, 1, 4, 7.5, 30, 150])
        return gamma_case(grid(0.5, 20.0, device), grid(0.5, 3.0, device), x)
    if family == "Gamma_large_shape":
        x = columns(device, [1, 10, 30, 100, 300, 600, 1500, 5000], [5, 20, 60, 150, 250, 450, 900, 3000])
        return gamma_case(grid(21.0, 800.0, device), grid(0.5, 2.0, device), x)
    if family == "Laplace":
        loc, scale = grid(-1.0, 1.0, device), grid(0.5, 2.0, device)
        x = columns(device, [-700, -30, -1, 0, 0.5, 2, 30, 700], [-1500, -8, -0.5, 0.25, 1, 3.5, 60, 1500])
        reference = stats.laplace(to_numpy(loc), to_numpy(scale))
        return LeafCase(Laplace(scope, loc=loc, scale=scale), x, continuous_tails(reference))
    if family == "Uniform":
        low = grid(-2.0, 0.0, device)
        high = low + grid(0.5, 3.0, device)
        x = columns(
            device, [-5, -2, -1.5, -0.5, 0, 0.75, 0.9999999, 10], [-2.5, -0.9, 0, 0.3, 1, 2.9999999, 3, 4]
        )
        low_np, width = to_numpy(low), to_numpy(high) - to_numpy(low)
        return LeafCase(
            Uniform(scope, low=low, high=high),
            x,
            continuous_tails(
                stats.uniform(loc=low_np, scale=width), stats.uniform(loc=-to_numpy(high), scale=width)
            ),
        )
    if family == "Histogram":
        # Bin edges that float32 holds exactly, with different bin widths.
        edges = [-1.5, -0.25, 0.0, 0.5, 2.0, 4.0]
        logits = grid(-1.2, 1.5, device, (1, 3, 2, 5)).flip(-1) ** 2
        x = columns(device, [-3, -1.5, -1, -0.25, 0.1, 0.5, 1.99, 3.5, 3.9999999, 4, 7])
        leaf = Histogram(Scope([0]), bin_edges=torch.tensor(edges, device=device), logits=logits)
        return LeafCase(leaf, x, histogram_tails(special.softmax(to_numpy(logits), axis=-1), np.array(edges)))
    if family == "Bernoulli":
        probs = grid(0.05, 0.95, device)
        x = columns(device, [-1, 0, 0.5, 1, 2, 0, 1, 1.5], [0, 1, 1, 0, -0.5, 0.25, 3, 1])
        return LeafCase(Bernoulli(scope, probs=probs), x, table_tails(stats.bernoulli(to_numpy(probs)), 2))
    if family == "Categorical":
        generator = torch.Generator(device="cpu").manual_seed(11)
        drawn = torch.randn((*SHAPE, 5), generator=generator, dtype=torch.float64, device="cpu")
        logits = torch.tensor(drawn.tolist(), dtype=torch.float64, device=device)
        # Ties: two equally likely categories in every node, and one node with five of them.
        logits[..., 3] = logits[..., 1]
        logits[1, 2, 0] = 0.25
        x = columns(device, [0, 1, 2, 3, 4, 5, -1, 1.5], [4, 3, 3, 0, 1, 2.5, 7, 2])
        leaf = Categorical(scope, logits=logits)
        # The tie test is on the model's own probabilities.
        probs = to_numpy(torch.softmax(leaf.logits.detach().to(torch.float64), dim=-1))
        return LeafCase(leaf, x, categorical_tails(probs), ordered=False)
    if family == "Poisson":
        x = columns(
            device, [-3, 0, 0.5, 1, 2.5, 3, 9, 19, 40, 300], [0, 2, 3.5, 7, 12, 19.5, 20, 25, 60, -0.5]
        )
        return poisson_case(grid(0.3, 6.0, device), x)
    if family == "Poisson_large_rate":
        x = columns(device, [0, 15, 30, 100, 250, 500, 799.5, 1200], [10, 25, 50, 120, 400, 640, 800, 2000])
        return poisson_case(grid(21.0, 800.0, device), x)
    if family == "Geometric":
        probs = grid(0.02, 0.9, device)
        x = columns(
            device, [-2, 0, 0.5, 1, 2.5, 3, 10, 50, 500, 3000], [0, 1, 1.5, 4, 7, 7.5, 20, 100, 1000, -0.5]
        )
        # SPFlow's Geometric counts the failures before the first success: support 0, 1, ...
        reference = stats.geom(to_numpy(probs), loc=-1)
        return LeafCase(Geometric(scope, probs=probs), x, discrete_tails(reference))
    if family == "Binomial":
        total_count = torch.tensor(
            [5, 12, 30, 7, 1, 20, 3, 40, 16, 9, 25, 2], dtype=torch.float64, device=device
        ).reshape(SHAPE)
        probs = grid(0.05, 0.9, device)
        x = columns(device, [-1, 0, 0.5, 1, 3, 4.5, 5, 12, 30, 41], [0, 2, 2.5, 3, 9, 16, 25, 40, 40.5, -0.5])
        reference = stats.binom(to_numpy(total_count), to_numpy(probs))
        return LeafCase(Binomial(scope, total_count=total_count, probs=probs), x, table_tails(reference, 41))
    if family == "Hypergeometric":
        # SPFlow requires equal parameters for all features; they differ between channels and repetitions.
        def per_node(values: list[float]) -> Tensor:
            return torch.tensor(values, dtype=torch.float64, device=device).reshape(1, 3, 2).repeat(2, 1, 1)

        successes, population = per_node([7, 3, 5, 2, 6, 4]), per_node([10, 12, 9, 20, 15, 8])
        draws = per_node([5, 4, 6, 7, 10, 3])
        x = columns(device, [-1, 0, 1, 1.5, 2, 3, 4, 5, 6, 7], [0, 0.5, 2, 2.5, 3, 5, 5.5, 6, 3, 1])
        reference = stats.hypergeom(M=to_numpy(population), n=to_numpy(successes), N=to_numpy(draws))
        return LeafCase(
            Hypergeometric(scope, K=successes, N=population, n=draws), x, table_tails(reference, 8)
        )
    raise AssertionError(f"Unknown test family {family}.")


SUPPORTED_FAMILIES = (
    "Normal",
    "LogNormal",
    "Exponential",
    "Gamma",
    "Laplace",
    "Uniform",
    "Histogram",
    "Bernoulli",
    "Categorical",
    "Poisson",
    "Geometric",
    "Binomial",
    "Hypergeometric",
)
ORDERED_DISCRETE_FAMILIES = ("Bernoulli", "Poisson", "Geometric", "Binomial", "Hypergeometric")
REFERENCE_FAMILIES = SUPPORTED_FAMILIES + ("Gamma_large_shape", "Poisson_large_rate")


def expected_pvalues(case: LeafCase, side: str, mode: str, uniforms: Tensor | None = None) -> Tensor:
    """Assemble the expected p-values from the reference tails of a case."""
    lower, atom, upper = case.tails(to_numpy(case.x)[:, :, None, None])
    if mode == "randomized":
        u = to_numpy(uniforms)[:, :, None, None]
        weight_left, weight_right = 1.0 - u, u
    else:
        weight_left = weight_right = 1.0 if mode == "exact" else 0.5
    left, right = lower + weight_left * atom, upper + weight_right * atom
    if not case.ordered:
        pvalues = lower + weight_right * atom
    else:
        pvalues = {"left": left, "right": right, "both": 2.0 * np.minimum(left, right)}[side]
    shape = (case.x.shape[0], *case.leaf.out_shape)
    return torch.from_numpy(np.clip(np.broadcast_to(pvalues, shape), FLOOR, 1.0))


def assert_matches_reference(actual: Tensor, expected: Tensor, case: LeafCase) -> None:
    """Compare at rtol 1e-9, and at rtol 1e-8 exactly where the incomplete gamma function is less accurate."""
    assert actual.dtype == torch.float64
    assert actual.shape == expected.shape
    actual = actual.cpu()
    loose = torch.zeros(expected.shape, dtype=torch.bool, device="cpu")
    if case.loose is not None:
        region = case.loose(to_numpy(case.x)[:, :, None, None])
        loose = torch.from_numpy(np.broadcast_to(region, expected.shape).copy())
    assert_pvalues_close(actual[~loose], expected[~loose], rtol=1e-9)
    assert_pvalues_close(actual[loose], expected[loose], rtol=1e-8)


def seeded_uniforms(shape: tuple[int, ...], seed: int = 3) -> Tensor:
    """Draw reproducible uniforms in ``[0, 1)`` on CPU."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.rand(shape, generator=generator, dtype=torch.float64, device="cpu")


def node(value: float | list[float]) -> Tensor:
    """Return a ``float64`` parameter tensor for one leaf node, shape ``(1, 1, 1)`` or ``(1, 1, 1, K)``."""
    tensor = torch.tensor(value, dtype=torch.float64)
    return tensor.reshape(1, 1, 1, -1) if tensor.dim() == 1 else tensor.reshape(1, 1, 1)


def column(values: list[float]) -> Tensor:
    """Return observed values of one feature as ``x`` of shape ``(N, 1)``."""
    return torch.tensor(values, dtype=torch.float64).reshape(-1, 1)


# --------------------------------------------------------------------------------------------------
# Reference values: fixture and scipy
# --------------------------------------------------------------------------------------------------


def fixture_leaf(case: dict) -> LeafModule:
    """Build the leaf of a fixture case."""
    params, scope = case["params"], Scope([0])
    if case["leaf"] == "Gaussian":
        return Normal(scope, loc=node(params["mean"]), scale=node(params["stdev"]))
    if case["leaf"] == "Poisson":
        return Poisson(scope, rate=node(params["rate"]))
    if case["leaf"] == "Bernoulli":
        return Bernoulli(scope, probs=node(params["p"]))
    if case["leaf"] == "Categorical":
        return Categorical(scope, probs=node(params["probs"]))
    raise AssertionError(f"Unknown fixture leaf {case['leaf']}.")


FIXTURE_CASES = [
    pytest.param(case, key, id=f"{case['leaf']}-{key}")
    for case in load_fixture()["leaves"]["cases"]
    for key in case["expected"]
]


@pytest.mark.parametrize("case, key", FIXTURE_CASES)
def test_leaf_pvalues_match_fixture(case: dict, key: str):
    side, mode = key.split("__")
    x, expected = nan_tensor(case["x"]), nan_tensor(case["expected"][key])
    # Missing values are the business of the circuit pass; the leaf function gets observed values only.
    observed = ~torch.isnan(x)

    actual = leaf_pvalues(fixture_leaf(case), x[observed].reshape(-1, 1), side=side, discrete_mode=mode)

    assert actual.shape == (int(observed.sum()), 1, 1, 1)
    assert_pvalues_close(actual.reshape(-1), expected[observed], rtol=1e-9, exact_zero_one=True)


@pytest.mark.parametrize("mode", ["exact", "midp"])
@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("family", REFERENCE_FAMILIES)
def test_leaf_pvalues_match_scipy(family: str, side: str, mode: str):
    case = build_case(family)

    actual = leaf_pvalues(case.leaf, case.x, side=side, discrete_mode=mode)

    assert_matches_reference(actual, expected_pvalues(case, side, mode), case)


@pytest.mark.parametrize(
    "family, has_loose_entries",
    [("Gamma", False), ("Poisson", False), ("Gamma_large_shape", True), ("Poisson_large_rate", True)],
)
def test_reference_cases_use_the_wider_tolerance_only_for_large_shapes(family: str, has_loose_entries: bool):
    # Guards the tolerance rule of the scipy comparison: only the large-shape cases have entries at
    # rtol 1e-8, and they also have entries at rtol 1e-9.
    case = build_case(family)
    region = case.loose(to_numpy(case.x)[:, :, None, None])

    assert region.any() == has_loose_entries
    assert not region.all()


def test_normal_deep_tails_keep_relative_accuracy():
    leaf = Normal(Scope([0]), loc=node(0.5), scale=node(2.0))
    # z = -8.75 and z = +8.75: 1 - cdf is exactly 0 there, the direct tail is 1.07e-18.
    x = column([-17.0, 18.0])
    tail = stats.norm.cdf(-8.75)

    left = leaf_pvalues(leaf, x, side="left").reshape(-1)
    right = leaf_pvalues(leaf, x, side="right").reshape(-1)
    both = leaf_pvalues(leaf, x, side="both").reshape(-1)

    assert 1e-18 < tail < 1.1e-18
    assert_pvalues_close(left, [tail, 1.0], rtol=1e-9)
    assert_pvalues_close(right, [1.0, tail], rtol=1e-9)
    assert_pvalues_close(both, [2.0 * tail, 2.0 * tail], rtol=1e-9)


@pytest.mark.parametrize("z", [38.0, 40.0, 1e6])
def test_normal_beyond_erfc_underflow_gives_the_floor(z: float):
    # The tail is below 1e-300 from z = 37.1 (erfc argument 26.2) and exactly 0 from z = 38.6.
    leaf = Normal(Scope([0]), loc=node(0.5), scale=node(2.0))
    x = column([0.5 - 2.0 * z, 0.5 + 2.0 * z])

    left = leaf_pvalues(leaf, x, side="left").reshape(-1)
    right = leaf_pvalues(leaf, x, side="right").reshape(-1)
    both = leaf_pvalues(leaf, x, side="both").reshape(-1)

    assert_pvalues_close(left, [FLOOR, 1.0], rtol=1e-12)
    assert_pvalues_close(right, [1.0, FLOOR], rtol=1e-12)
    assert_pvalues_close(both, [FLOOR, FLOOR], rtol=1e-12)


def test_x_columns_map_to_features_in_order():
    # The scope order plays no role: column i of x belongs to feature i of the leaf.
    loc, scale = grid(-1.0, 1.0, None), grid(0.5, 2.0, None)
    leaf = Normal(Scope([5, 2]), loc=loc, scale=scale)
    x = columns(None, [-3.0, 0.5, 4.0], [1.0, 9.0, -6.0])

    actual = leaf_pvalues(leaf, x)

    for feature in range(2):
        single = Normal(Scope([0]), loc=loc[feature : feature + 1], scale=scale[feature : feature + 1])
        expected = leaf_pvalues(single, x[:, feature : feature + 1])
        assert_pvalues_close(actual[:, feature : feature + 1], expected, rtol=1e-12)
    assert not torch.allclose(actual[:, 0], actual[:, 1])


def float64_twin(leaf: LeafModule) -> LeafModule:
    """Build a ``float64`` leaf that has exactly the parameter values of the given leaf."""
    parameters = {name: value.detach().to(torch.float64) for name, value in leaf.params().items()}
    if isinstance(leaf, Histogram):
        parameters["bin_edges"] = leaf.bin_edges
    return type(leaf)(leaf.scope, **parameters)


@pytest.mark.parametrize("mode", ["exact", "randomized"])
@pytest.mark.parametrize("family", SUPPORTED_FAMILIES)
def test_float32_leaf_gives_float64_pvalues_without_gradients(family: str, mode: str):
    case = build_case(family)
    leaf32 = copy.deepcopy(case.leaf).float()
    twin = float64_twin(leaf32)
    # float32 data, and data and uniforms that require gradients: the result is attached to neither.
    x = case.x.float().requires_grad_()
    uniforms = seeded_uniforms(tuple(x.shape)).requires_grad_() if mode == "randomized" else None

    def pvalues_of_all_sides(leaf: LeafModule, values: Tensor) -> Tensor:
        results = [
            leaf_pvalues(leaf, values, side=side, discrete_mode=mode, uniforms=uniforms) for side in SIDES
        ]
        return torch.stack(results)

    actual = pvalues_of_all_sides(leaf32, x)
    same_parameters = pvalues_of_all_sides(twin, x.detach().double())
    unrounded_parameters = pvalues_of_all_sides(case.leaf, x.detach().double())

    assert all(value.dtype == torch.float32 for value in leaf32.params().values())
    assert actual.dtype == torch.float64
    assert not actual.requires_grad
    # Every case has values whose p-value is the floor, which float32 cannot hold.
    assert (same_parameters == FLOOR).any()
    assert (actual >= FLOOR).all()
    # A float32 leaf is evaluated in float64 at its own parameter values, deep tails included.
    assert_pvalues_close(actual, same_parameters, rtol=1e-9)
    # The rounding of the parameters to float32 is amplified in the tails: by about 2 * abs(log p) for a
    # Normal leaf, which gives up to about 1e-4 at the floor.
    assert_pvalues_close(actual, unrounded_parameters, rtol=1e-3)


def test_integer_data_is_accepted():
    leaf = Poisson(Scope([0]), rate=node(3.5))
    x = torch.tensor([[0], [3], [9]], dtype=torch.int64)

    assert_pvalues_close(leaf_pvalues(leaf, x), leaf_pvalues(leaf, x.to(torch.float64)), rtol=0.0)


# --------------------------------------------------------------------------------------------------
# Values that are not integers or lie outside the support
# --------------------------------------------------------------------------------------------------


def hypergeometric_leaf() -> Hypergeometric:
    """Hypergeometric leaf with population 10, 7 success states and 5 draws: support 2..5."""
    return Hypergeometric(Scope([0]), K=node(7.0), N=node(10.0), n=node(5.0))


HYPERGEOMETRIC_PMF = stats.hypergeom(M=10, n=7, N=5).pmf(np.arange(6))
HISTOGRAM_EDGES = [-1.0, 0.0, 2.0]

# (leaf factory, x, P(X < x), P(X > x)). The observed value has no atom in any of these cases.
ATOMLESS_CASES = [
    pytest.param(
        lambda: Poisson(Scope([0]), rate=node(3.0)),
        2.5,
        stats.poisson(3.0).cdf(2),
        stats.poisson(3.0).sf(2),
        id="poisson-non-integer",
    ),
    pytest.param(lambda: Poisson(Scope([0]), rate=node(3.0)), -1.0, 0.0, 1.0, id="poisson-negative-integer"),
    pytest.param(lambda: Poisson(Scope([0]), rate=node(3.0)), -0.5, 0.0, 1.0, id="poisson-negative"),
    pytest.param(lambda: Bernoulli(Scope([0]), probs=node(0.3)), 0.5, 0.7, 0.3, id="bernoulli-non-integer"),
    pytest.param(lambda: Bernoulli(Scope([0]), probs=node(0.3)), 2.0, 1.0, 0.0, id="bernoulli-above"),
    pytest.param(lambda: Bernoulli(Scope([0]), probs=node(0.3)), -1.0, 0.0, 1.0, id="bernoulli-below"),
    pytest.param(
        lambda: Geometric(Scope([0]), probs=node(0.25)),
        1.5,
        1.0 - 0.75**2,
        0.75**2,
        id="geometric-non-integer",
    ),
    pytest.param(lambda: Geometric(Scope([0]), probs=node(0.25)), -3.0, 0.0, 1.0, id="geometric-below"),
    pytest.param(
        lambda: Binomial(Scope([0]), total_count=node(5.0), probs=node(0.4)),
        2.5,
        stats.binom(5, 0.4).pmf([0, 1, 2]).sum(),
        stats.binom(5, 0.4).pmf([3, 4, 5]).sum(),
        id="binomial-non-integer",
    ),
    pytest.param(
        lambda: Binomial(Scope([0]), total_count=node(5.0), probs=node(0.4)),
        9.0,
        1.0,
        0.0,
        id="binomial-above",
    ),
    pytest.param(
        lambda: Binomial(Scope([0]), total_count=node(5.0), probs=node(0.4)),
        -2.0,
        0.0,
        1.0,
        id="binomial-below",
    ),
    pytest.param(
        hypergeometric_leaf,
        2.5,
        HYPERGEOMETRIC_PMF[2],
        HYPERGEOMETRIC_PMF[3:].sum(),
        id="hypergeometric-non-integer",
    ),
    pytest.param(hypergeometric_leaf, 1.0, 0.0, 1.0, id="hypergeometric-integer-below-support"),
    pytest.param(hypergeometric_leaf, 6.0, 1.0, 0.0, id="hypergeometric-above"),
    pytest.param(lambda: Exponential(Scope([0]), rate=node(2.0)), -0.5, 0.0, 1.0, id="exponential-negative"),
    pytest.param(
        lambda: Gamma(Scope([0]), concentration=node(2.0), rate=node(1.5)),
        -0.5,
        0.0,
        1.0,
        id="gamma-negative",
    ),
    pytest.param(
        lambda: LogNormal(Scope([0]), loc=node(0.2), scale=node(0.7)), 0.0, 0.0, 1.0, id="lognormal-zero"
    ),
    pytest.param(
        lambda: LogNormal(Scope([0]), loc=node(0.2), scale=node(0.7)), -2.0, 0.0, 1.0, id="lognormal-negative"
    ),
    pytest.param(
        lambda: Uniform(Scope([0]), low=node(1.0), high=node(3.0)), 0.5, 0.0, 1.0, id="uniform-below"
    ),
    pytest.param(
        lambda: Uniform(Scope([0]), low=node(1.0), high=node(3.0)), 3.5, 1.0, 0.0, id="uniform-above"
    ),
    pytest.param(
        lambda: Histogram(Scope([0]), bin_edges=torch.tensor(HISTOGRAM_EDGES), probs=node([0.25, 0.75])),
        -1.5,
        0.0,
        1.0,
        id="histogram-below",
    ),
    pytest.param(
        lambda: Histogram(Scope([0]), bin_edges=torch.tensor(HISTOGRAM_EDGES), probs=node([0.25, 0.75])),
        2.5,
        1.0,
        0.0,
        id="histogram-above",
    ),
]


@pytest.mark.parametrize("mode", ["exact", "midp"])
@pytest.mark.parametrize("make_leaf, value, lower, upper", ATOMLESS_CASES)
def test_value_without_atom_uses_strict_tails(make_leaf, value: float, lower: float, upper: float, mode: str):
    leaf, x = make_leaf(), column([value])
    expected = {"left": lower, "right": upper, "both": 2.0 * min(lower, upper)}

    for side in SIDES:
        actual = leaf_pvalues(leaf, x, side=side, discrete_mode=mode)
        assert_pvalues_close(actual.reshape(-1), [min(max(expected[side], FLOOR), 1.0)], rtol=1e-9)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("side", SIDES)
def test_categorical_value_outside_categories_gives_the_floor(side: str, mode: str):
    leaf = Categorical(Scope([0]), probs=node([0.5, 0.2, 0.2, 0.1]))
    x = column([-1.0, 0.5, 2.5, 4.0, 1000.0])
    uniforms = torch.full_like(x, 0.4) if mode == "randomized" else None

    actual = leaf_pvalues(leaf, x, side=side, discrete_mode=mode, uniforms=uniforms)

    assert_pvalues_close(actual.reshape(-1), [FLOOR] * 5, rtol=1e-12)


@pytest.mark.parametrize("family", REFERENCE_FAMILIES)
def test_infinite_and_huge_values_give_finite_pvalues(family: str):
    # The large Poisson rates matter: the pmf formula of a huge count is inf - inf from rate 6.1 on.
    case = build_case(family)
    num_features = case.leaf.out_shape.features
    inf = float("inf")
    x = columns(None, [inf, -inf, 1e308, -1e308], [-inf, inf, -1e308, 1e308])[:, :num_features]
    uniforms = seeded_uniforms(tuple(x.shape))

    for side in SIDES:
        for mode in MODES:
            actual = leaf_pvalues(
                case.leaf,
                x,
                side=side,
                discrete_mode=mode,
                uniforms=uniforms if mode == "randomized" else None,
            )
            assert actual.shape == (4, *case.leaf.out_shape)
            assert torch.isfinite(actual).all(), (side, mode)
            assert (actual >= FLOOR).all() and (actual <= 1.0).all(), (side, mode)


@pytest.mark.parametrize("family", [name for name in SUPPORTED_FAMILIES if name != "Categorical"])
def test_infinite_value_lies_beyond_every_ordered_support(family: str):
    case = build_case(family)
    x = columns(None, [float("inf"), float("-inf")], [float("inf"), float("-inf")])
    x = x[:, : case.leaf.out_shape.features]
    one = torch.ones((1, *case.leaf.out_shape), dtype=torch.float64)

    left = leaf_pvalues(case.leaf, x, side="left").cpu()
    right = leaf_pvalues(case.leaf, x, side="right").cpu()
    both = leaf_pvalues(case.leaf, x, side="both").cpu()

    assert_pvalues_close(left, torch.cat([one, FLOOR * one]), rtol=1e-12)
    assert_pvalues_close(right, torch.cat([FLOOR * one, one]), rtol=1e-12)
    assert_pvalues_close(both, torch.cat([FLOOR * one, FLOOR * one]), rtol=1e-12)


# --------------------------------------------------------------------------------------------------
# Extreme and degenerate parameters
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("logit", [800.0, -800.0, float("inf"), float("-inf")])
@pytest.mark.parametrize("family", ["Bernoulli", "Geometric", "Binomial"])
def test_degenerate_success_probability_gives_finite_pvalues(family: str, logit: float):
    # sigmoid(-800) is exactly 0 in float64, so these leaves have a success probability of 0 or 1.
    logits = torch.full(SHAPE, 0.0, dtype=torch.float64)
    if family == "Binomial":
        leaf = Binomial(Scope([0, 1]), total_count=torch.full(SHAPE, 4.0, dtype=torch.float64), logits=logits)
    else:
        leaf = {"Bernoulli": Bernoulli, "Geometric": Geometric}[family](Scope([0, 1]), logits=logits)
    leaf.logits = torch.full(SHAPE, logit, dtype=torch.float64)
    inf = float("inf")
    x = columns(None, [0, 1, 2.5, 4, inf, -inf, 1e308], [4, 0, -1, 1, -inf, inf, 3])

    for side in SIDES:
        for mode in ("exact", "midp"):
            actual = leaf_pvalues(leaf, x, side=side, discrete_mode=mode)
            assert torch.isfinite(actual).all(), (side, mode)
            assert (actual >= FLOOR).all() and (actual <= 1.0).all(), (side, mode)


def failure_probability(logit: float) -> float:
    """Return ``1 - sigmoid(logit)`` in a form without cancellation."""
    return math.exp(-logit) / (1.0 + math.exp(-logit))


def binomial_pmf(k: int, n: int, q: float) -> float:
    """Probability of ``k`` successes in ``n`` trials with the failure probability ``q``."""
    return math.comb(n, k) * (1.0 - q) ** k * q ** (n - k)


# 1 - sigmoid(logit) in float64 is exactly 0 for the logit 40 and has three correct digits for the logit 30.
Q_40, Q_30 = failure_probability(40.0), failure_probability(30.0)

# (leaf factory, x, side, mode, expected p-value). The leaves are built from logits, and every expected
# value is a closed form in the small failure probability.
NEAR_CERTAIN_SUCCESS_CASES = [
    pytest.param(
        lambda: Bernoulli(Scope([0]), logits=node(40.0)), 0.0, "left", "exact", Q_40, id="bernoulli-left"
    ),
    pytest.param(
        lambda: Bernoulli(Scope([0]), logits=node(40.0)),
        0.0,
        "both",
        "exact",
        2.0 * Q_40,
        id="bernoulli-both",
    ),
    pytest.param(
        lambda: Bernoulli(Scope([0]), logits=node(40.0)),
        0.0,
        "left",
        "midp",
        0.5 * Q_40,
        id="bernoulli-left-midp",
    ),
    pytest.param(
        lambda: Geometric(Scope([0]), logits=node(30.0)), 2.0, "right", "exact", Q_30**2, id="geometric-right"
    ),
    pytest.param(
        lambda: Geometric(Scope([0]), logits=node(30.0)),
        2.0,
        "right",
        "midp",
        Q_30**3 + 0.5 * Q_30**2 * (1.0 - Q_30),
        id="geometric-right-midp",
    ),
    pytest.param(
        lambda: Binomial(Scope([0]), total_count=node(10.0), logits=node(30.0)),
        8.0,
        "left",
        "exact",
        math.fsum(binomial_pmf(k, 10, Q_30) for k in range(9)),
        id="binomial-left",
    ),
    pytest.param(
        lambda: Binomial(Scope([0]), total_count=node(10.0), logits=node(30.0)),
        8.0,
        "left",
        "midp",
        math.fsum(binomial_pmf(k, 10, Q_30) for k in range(8)) + 0.5 * binomial_pmf(8, 10, Q_30),
        id="binomial-left-midp",
    ),
]


@pytest.mark.parametrize("make_leaf, value, side, mode, expected", NEAR_CERTAIN_SUCCESS_CASES)
def test_small_failure_probability_keeps_relative_accuracy(
    make_leaf, value: float, side: str, mode: str, expected: float
):
    # Fails for a failure probability that is computed as 1 - sigmoid(logits) or read from leaf.probs.
    actual = leaf_pvalues(make_leaf(), column([value]), side=side, discrete_mode=mode)

    assert_pvalues_close(actual.reshape(-1), [expected], rtol=1e-9)


def with_stored_parameter(leaf: LeafModule, name: str, value: float) -> LeafModule:
    """Overwrite a stored parameter of a leaf in place; the constructor would reject the value."""
    getattr(leaf, name).data.fill_(value)
    return leaf


# (leaf factory, x, class name). The observed value is one where the degenerate parameter gives NaN.
DEGENERATE_PARAMETER_CASES = [
    pytest.param(
        lambda: with_stored_parameter(Exponential(Scope([0]), rate=node(1.0)), "log_rate", -800.0),
        float("inf"),
        "Exponential",
        id="exponential-rate-zero",
    ),
    pytest.param(
        lambda: with_stored_parameter(
            Gamma(Scope([0]), concentration=node(2.0), rate=node(1.0)), "log_rate", -800.0
        ),
        float("inf"),
        "Gamma",
        id="gamma-rate-zero",
    ),
    pytest.param(
        lambda: with_stored_parameter(
            Normal(Scope([0]), loc=node(0.5), scale=node(1.0)), "log_scale", -800.0
        ),
        0.5,
        "Normal",
        id="normal-scale-zero",
    ),
    pytest.param(
        lambda: with_stored_parameter(
            Laplace(Scope([0]), loc=node(0.5), scale=node(1.0)), "log_scale", 800.0
        ),
        float("inf"),
        "Laplace",
        id="laplace-scale-infinite",
    ),
    pytest.param(
        lambda: with_stored_parameter(Poisson(Scope([0]), rate=node(1.0)), "log_rate", 800.0),
        1.0,
        "Poisson",
        id="poisson-rate-infinite",
    ),
    pytest.param(
        # exp(89) overflows in float32: a float32 model reaches this without any NaN in its parameters.
        lambda: with_stored_parameter(Poisson(Scope([0]), rate=node(1.0).float()), "log_rate", 89.0),
        1.0,
        "Poisson",
        id="poisson-float32-rate-overflow",
    ),
]


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("make_leaf, value, name", DEGENERATE_PARAMETER_CASES)
def test_degenerate_parameters_raise_instead_of_returning_nan(make_leaf, value: float, name: str, side: str):
    # Every side: in the Poisson and Uniform cases only the atom or the lower tail is NaN, and the right
    # p-value alone would be a number (1 or the floor).
    with pytest.raises(InvalidParameterError, match=rf"{name} with scope.*NaN.*degenerate"):
        leaf_pvalues(make_leaf(), column([value]), side=side)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
@pytest.mark.parametrize("name", ["K", "N", "n"])
def test_hypergeometric_leaf_with_a_count_that_is_not_finite_raises(name: str, value: float):
    # The constructor refuses such a count; a buffer that was overwritten later must not end in a builtin
    # error of the table size, or in p-values without any error.
    leaf = Hypergeometric(
        Scope([0]), K=torch.tensor([[[5]]]), N=torch.tensor([[[12]]]), n=torch.tensor([[[6]]])
    )
    setattr(leaf, name, torch.full((1, 1, 1), value, dtype=torch.float64))

    with pytest.raises(InvalidParameterError, match="Hypergeometric with scope.*must be finite"):
        leaf_pvalues(leaf, column([2.0]))


@pytest.mark.parametrize(
    "x",
    [
        [[0.5]],
        np.zeros((1, 1)),
        torch.zeros(1, 1, dtype=torch.bool),
        torch.zeros(1, 1, dtype=torch.complex64),
    ],
    ids=["list", "numpy", "bool", "complex"],
)
def test_values_that_are_not_a_real_tensor_raise(x: object):
    leaf = Normal(Scope([0]), loc=node(0.0), scale=node(1.0))

    with pytest.raises(InvalidTypeError, match="x must be"):
        leaf_pvalues(leaf, x)  # type: ignore[arg-type]


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("value", [-1e308, 0.0, 1e307, 1e308])
def test_uniform_leaf_whose_width_overflows_raises_for_every_value(value: float, side: str):
    # high - low is infinite in float64. Only a value at a bound gives a NaN tail; every value inside the
    # support would get both tails 0 and with them the smallest p-value, also the centre of the leaf.
    leaf = Uniform(Scope([0]), low=node(-1e308), high=node(1e308))

    with pytest.raises(InvalidParameterError, match=r"Uniform with scope.*'high - low' must be finite"):
        leaf_pvalues(leaf, column([value]), side=side)


# --------------------------------------------------------------------------------------------------
# Large rates and concentrations
# --------------------------------------------------------------------------------------------------

# (shape a, value x, P(a, x)): the regularized lower incomplete gamma function for x below a, from its
# power series summed to convergence with 50 digits. For a Gamma(a, 1) variable X it is P(X <= x); for an
# integer a it is P(Y >= a) of a Poisson(x) variable Y. scipy and torch stop this series after 2000
# terms, which is too early for a above about 3e5 and x more than 4.5 * sqrt(a) below a. The cases at
# 4.39, 4.41 and 4.45 standard deviations lie around the point where the formula changes, and the two
# cases at 4.5 lie exactly on the point where torch itself changes to the series.
LARGE_SHAPE_REFERENCES = [
    pytest.param(490000.0, 486780.0, 2.0168483022060169e-06, id="4.9e5-4.6sd"),
    pytest.param(1.96e8, 195937000.0, 3.3903533611396774e-06, id="1.96e8-4.5sd"),
    pytest.param(4.84e8, 483901000.0, 3.3930136780152539e-06, id="4.84e8-4.5sd"),
    pytest.param(1e6, 995400.0, 2.0451657660631525e-06, id="1e6-4.6sd"),
    pytest.param(1e6, 988000.0, 9.935030455836757e-34, id="1e6-12sd"),
    pytest.param(1e7, 9986117.60107186, 5.617503590683688e-06, id="1e7-4.39sd"),
    pytest.param(1e7, 9986054.355518658, 5.122277265818934e-06, id="1e7-4.41sd"),
    pytest.param(1e7, 9984188.611699158, 2.829105758297979e-07, id="1e7-5sd"),
    pytest.param(1e7, 9936754.446796633, 1.1801471862986284e-89, id="1e7-20sd"),
    pytest.param(2500000.5, 2491999.936719718, 2.0398917882864389e-07, id="2.5e6-5sd"),
    pytest.param(1e8, 99955500.0, 4.2809986766992286e-06, id="1e8-4.45sd"),
    pytest.param(1e8, 99950000.0, 2.854642139958626e-07, id="1e8-5sd"),
    pytest.param(1e8, 99700000.0, 1.990882289646706e-198, id="1e8-30sd"),
    pytest.param(1e9, 999841886.1169916, 2.8627566018052669e-07, id="1e9-5sd"),
]


@pytest.mark.parametrize("shape, value, expected", LARGE_SHAPE_REFERENCES)
def test_gamma_left_tail_is_accurate_for_large_concentrations(shape: float, value: float, expected: float):
    leaf = Gamma(Scope([0]), concentration=node(shape), rate=node(1.0))

    left = leaf_pvalues(leaf, column([value]), side="left")
    both = leaf_pvalues(leaf, column([value]), side="both")

    torch.testing.assert_close(
        left.reshape(()), torch.tensor(expected, dtype=torch.float64), rtol=1e-8, atol=0
    )
    torch.testing.assert_close(both, 2.0 * left, rtol=1e-15, atol=0)


@pytest.mark.parametrize(
    "count, rate, expected", [case for case in LARGE_SHAPE_REFERENCES if float(case.values[0]).is_integer()]
)
def test_poisson_right_tail_is_accurate_for_large_rates(count: float, rate: float, expected: float):
    leaf = Poisson(Scope([0]), rate=node(rate))

    right = leaf_pvalues(leaf, column([count]), side="right")
    both = leaf_pvalues(leaf, column([count]), side="both")

    # The atom of the Poisson leaf limits the accuracy for counts of this size.
    torch.testing.assert_close(
        right.reshape(()), torch.tensor(expected, dtype=torch.float64), rtol=1e-7, atol=0
    )
    torch.testing.assert_close(both, 2.0 * right, rtol=1e-15, atol=0)


def test_gamma_left_tail_keeps_its_accuracy_in_the_deep_tail_of_a_moderate_shape():
    # 30 standard deviations below a shape of 100001: the second term of the expansion matters here.
    leaf = Gamma(Scope([0]), concentration=node(100001.0), rate=node(1.0))

    left = leaf_pvalues(leaf, column([90514.11958544854]), side="left")

    expected = torch.tensor(2.3918490380480219e-211, dtype=torch.float64)
    torch.testing.assert_close(left.reshape(()), expected, rtol=2e-10, atol=0)


def test_large_tail_is_the_complement_of_the_small_one_for_large_shapes():
    # 5 standard deviations below a shape of 1e9: the small tail is 2.86e-7.
    shape, value, small = 1e9, 999841886.1169916, 2.8627566018052669e-07
    gamma = Gamma(Scope([0]), concentration=node(shape), rate=node(1.0))
    poisson = Poisson(Scope([0]), rate=node(value))

    gamma_right = leaf_pvalues(gamma, column([value]), side="right").item()
    # P(Y <= shape - 1) = 1 - P(Y >= shape) for the Poisson variable Y.
    poisson_left = leaf_pvalues(poisson, column([shape - 1.0]), side="left").item()

    assert 1.0 - gamma_right == pytest.approx(small, rel=1e-6)
    assert 1.0 - poisson_left == pytest.approx(small, rel=1e-6)


# --------------------------------------------------------------------------------------------------
# Parameters outside the supported range
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("rate", [5.1e14, 9e15])
def test_poisson_rate_above_the_limit_raises(rate: float):
    leaf = Poisson(Scope([0]), rate=node(rate))

    with pytest.raises(InvalidParameterError, match=r"Poisson with scope.*rates above 5e\+14"):
        leaf_pvalues(leaf, column([rate]))


def test_leaf_with_one_node_outside_the_supported_range_raises():
    rate = torch.tensor([1e3, 6e14, 5.0], dtype=torch.float64).reshape(1, 3, 1)
    leaf = Poisson(Scope([0]), rate=rate)

    with pytest.raises(InvalidParameterError, match="rates above"):
        leaf_pvalues(leaf, column([4.0]))


def test_poisson_rate_below_the_limit_has_tails_zero_and_one_at_huge_counts():
    leaf = Poisson(Scope([0]), rate=node(5e14))
    x = column([1e15, 1e300, float("inf")])

    torch.testing.assert_close(
        leaf_pvalues(leaf, x, side="left"), torch.ones(3, 1, 1, 1, dtype=torch.float64)
    )
    torch.testing.assert_close(
        leaf_pvalues(leaf, x, side="right"),
        torch.full((3, 1, 1, 1), FLOOR, dtype=torch.float64),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("concentration", [1.1e15, float("inf")])
def test_gamma_concentration_above_the_limit_raises(concentration: float):
    leaf = with_stored_parameter(
        Gamma(Scope([0]), concentration=node(2.0), rate=node(1.0)),
        "log_concentration",
        math.log(concentration),
    )

    with pytest.raises(InvalidParameterError, match=r"Gamma with scope.*concentrations above 1e\+15"):
        leaf_pvalues(leaf, column([3.0]))


def test_gamma_concentration_at_the_limit_is_accepted():
    leaf = Gamma(Scope([0]), concentration=node(1e15), rate=node(1.0))

    pvalues = leaf_pvalues(leaf, column([1e15, 0.5e15, 2e15]), side="left")

    assert 0.4 < pvalues[0].item() < 0.6
    assert pvalues[1].item() == FLOOR
    assert pvalues[2].item() == 1.0


@pytest.mark.parametrize("total_count", [float("nan"), float("inf"), -1.0, 2.5])
@pytest.mark.parametrize("side", SIDES)
def test_binomial_with_invalid_total_count_raises(total_count: float, side: str):
    leaf = with_stored_parameter(
        Binomial(Scope([0]), total_count=node(5.0), probs=node(0.3)), "total_count", total_count
    )

    with pytest.raises(InvalidParameterError, match="Binomial with scope.*'total_count' must be a finite"):
        leaf_pvalues(leaf, column([1.0]), side=side)


@pytest.mark.parametrize("high", [-1.0, 0.0], ids=["below", "equal"])
@pytest.mark.parametrize("side", SIDES)
def test_uniform_whose_high_is_not_above_low_raises(side: str, high: float):
    # Without the check the two tails would change places and no NaN would show it.
    leaf = with_stored_parameter(Uniform(Scope([0]), low=node(0.0), high=node(1.0)), "high", high)

    with pytest.raises(InvalidParameterError, match="Uniform with scope.*'high' must be larger than 'low'"):
        leaf_pvalues(leaf, column([-0.25]), side=side)


# --------------------------------------------------------------------------------------------------
# Exactness at the boundaries of the support
# --------------------------------------------------------------------------------------------------

NUM_PARAMETER_SETS = 1000


def random_parameters(scale: float, seed: int, *trailing: int) -> Tensor:
    """Draw normal parameters for 1000 leaf nodes (one feature, 1000 channels) on CPU."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    shape = (1, NUM_PARAMETER_SETS, 1, *trailing)
    return scale * torch.randn(shape, generator=generator, dtype=torch.float64, device="cpu")


def random_counts(low: int, high: int, seed: int) -> Tensor:
    """Draw integer parameters in ``[low, high]`` for 1000 leaf nodes on CPU, as ``float64``."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    counts = torch.randint(low, high + 1, (1, NUM_PARAMETER_SETS, 1), generator=generator, device="cpu")
    return counts.to(torch.float64)


def at_row_per_channel(pvalues: Tensor, rows: Tensor) -> Tensor:
    """Select ``pvalues[rows[c], 0, c, 0]`` for every channel ``c``."""
    rows = rows.reshape(-1).long().to(pvalues.device)
    return pvalues[rows, 0, torch.arange(rows.numel(), device=pvalues.device), 0]


def assert_exactly_one(pvalues: Tensor) -> None:
    """These p-values are 1 by definition; rounding of the model probabilities must not show."""
    assert pvalues.numel() == NUM_PARAMETER_SETS
    assert torch.equal(pvalues, torch.ones_like(pvalues))


def test_bernoulli_is_exactly_one_at_support_boundaries():
    leaf = Bernoulli(Scope([0]), logits=random_parameters(5.0, seed=0))
    x = column([0.0, 1.0])

    assert_exactly_one(leaf_pvalues(leaf, x, side="right")[0, 0, :, 0])
    assert_exactly_one(leaf_pvalues(leaf, x, side="left")[1, 0, :, 0])


@pytest.mark.parametrize("family", ["Poisson", "Geometric"])
def test_right_pvalue_is_exactly_one_at_support_minimum(family: str):
    if family == "Poisson":
        leaf = Poisson(Scope([0]), rate=torch.exp(random_parameters(2.0, seed=1)))
    else:
        leaf = Geometric(Scope([0]), logits=random_parameters(4.0, seed=2))

    assert_exactly_one(leaf_pvalues(leaf, column([0.0]), side="right")[0, 0, :, 0])


def test_binomial_is_exactly_one_at_support_boundaries():
    total_count = random_counts(1, 40, seed=3)
    leaf = Binomial(Scope([0]), total_count=total_count, logits=random_parameters(3.0, seed=4))
    x = column([float(value) for value in range(41)])

    assert_exactly_one(leaf_pvalues(leaf, x, side="right")[0, 0, :, 0])
    assert_exactly_one(at_row_per_channel(leaf_pvalues(leaf, x, side="left"), total_count))


def test_hypergeometric_is_exactly_one_at_support_boundaries():
    population = random_counts(1, 30, seed=5)
    # Integers in 0..population.
    successes = torch.floor((population + 1.0) * seeded_uniforms(tuple(population.shape), seed=6))
    draws = torch.floor((population + 1.0) * seeded_uniforms(tuple(population.shape), seed=7))
    leaf = Hypergeometric(Scope([0]), K=successes, N=population, n=draws)
    x = column([float(value) for value in range(31)])
    minimum = (draws + successes - population).clamp_min(0.0)
    maximum = torch.minimum(draws, successes)

    assert (minimum > 0).any() and (maximum < draws).any()
    assert_exactly_one(at_row_per_channel(leaf_pvalues(leaf, x, side="right"), minimum))
    assert_exactly_one(at_row_per_channel(leaf_pvalues(leaf, x, side="left"), maximum))


@pytest.mark.parametrize("side", SIDES)
def test_categorical_mode_is_exactly_one(side: str):
    # Rounded logits give many ties, also among the most likely categories.
    logits = torch.round(random_parameters(1.5, 8, 6))
    leaf = Categorical(Scope([0]), logits=logits)
    x = column([float(value) for value in range(6)])
    mode = torch.softmax(leaf.logits.detach().to(torch.float64), dim=-1).argmax(dim=-1)

    actual = leaf_pvalues(leaf, x, side=side)

    assert (logits == logits.amax(dim=-1, keepdim=True)).sum(dim=-1).max() > 1
    assert_exactly_one(at_row_per_channel(actual, mode))


# --------------------------------------------------------------------------------------------------
# Discrete modes
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("family", ORDERED_DISCRETE_FAMILIES + ("Categorical", "Normal"))
def test_randomized_pvalues_match_reference_for_given_uniforms(family: str, side: str):
    case = build_case(family)
    uniforms = seeded_uniforms(tuple(case.x.shape))

    actual = leaf_pvalues(case.leaf, case.x, side=side, discrete_mode="randomized", uniforms=uniforms)

    assert_matches_reference(actual, expected_pvalues(case, side, "randomized", uniforms), case)


@pytest.mark.parametrize("family", ORDERED_DISCRETE_FAMILIES)
def test_randomized_left_pvalue_lies_between_strict_and_exact_tail(family: str):
    case = build_case(family)
    uniforms = seeded_uniforms(tuple(case.x.shape))
    lower, atom, _ = case.tails(to_numpy(case.x)[:, :, None, None])

    left = to_numpy(
        leaf_pvalues(case.leaf, case.x, side="left", discrete_mode="randomized", uniforms=uniforms)
    )

    assert (left >= np.clip(lower, FLOOR, 1.0) * (1.0 - 1e-9)).all()
    assert (left <= np.clip(lower + atom, FLOOR, 1.0) * (1.0 + 1e-9)).all()
    # The atom is not negligible in these cases, so the bracket is a real constraint.
    assert (atom > 0.01).any()


@pytest.mark.parametrize("family", ORDERED_DISCRETE_FAMILIES)
def test_randomized_left_and_right_pvalues_sum_to_one(family: str):
    case = build_case(family)
    uniforms = seeded_uniforms(tuple(case.x.shape))

    left = leaf_pvalues(case.leaf, case.x, side="left", discrete_mode="randomized", uniforms=uniforms)
    right = leaf_pvalues(case.leaf, case.x, side="right", discrete_mode="randomized", uniforms=uniforms)

    assert_pvalues_close(left + right, torch.ones_like(left), rtol=1e-12)


@pytest.mark.parametrize("family", ["Poisson", "Categorical"])
def test_randomized_pvalues_are_reproducible_and_depend_on_the_uniforms(family: str):
    case = build_case(family)
    uniforms = seeded_uniforms(tuple(case.x.shape))

    first = leaf_pvalues(case.leaf, case.x, discrete_mode="randomized", uniforms=uniforms)
    second = leaf_pvalues(case.leaf, case.x, discrete_mode="randomized", uniforms=uniforms.clone())
    other = leaf_pvalues(case.leaf, case.x, discrete_mode="randomized", uniforms=1.0 - uniforms - 1e-12)

    assert_pvalues_close(second, first, rtol=0.0)
    assert not torch.equal(other, first)


def test_randomized_mode_uses_the_uniform_of_the_row_and_feature_in_every_node():
    # Every node (feature, channel, repetition) equals a leaf with that node alone, called with the
    # column of x and the column of the uniforms of its feature.
    rate = grid(0.5, 6.0, None)
    leaf = Poisson(Scope([0, 1]), rate=rate)
    x = columns(None, [0, 3, 4, 9], [2, 2, 5, 1])
    uniforms = seeded_uniforms(tuple(x.shape))

    actual = leaf_pvalues(leaf, x, side="left", discrete_mode="randomized", uniforms=uniforms)

    for feature, channel, repetition in np.ndindex(*SHAPE):
        single = Poisson(Scope([0]), rate=rate[feature, channel, repetition].reshape(1, 1, 1))
        expected = leaf_pvalues(
            single,
            x[:, feature : feature + 1],
            side="left",
            discrete_mode="randomized",
            uniforms=uniforms[:, feature : feature + 1],
        )
        # Not rtol 0: vectorized kernels may round equal inputs differently at different positions.
        assert_pvalues_close(actual[:, feature, channel, repetition], expected.reshape(-1), rtol=1e-12)


@pytest.mark.parametrize("side", SIDES)
def test_randomized_poisson_pvalue_is_uniform_under_the_leaf(side: str):
    num_rows, rate = 200_000, 3.5
    generator = torch.Generator(device="cpu").manual_seed(20261125)
    x = torch.poisson(torch.full((num_rows, 1), rate, dtype=torch.float64, device="cpu"), generator=generator)
    uniforms = torch.rand((num_rows, 1), generator=generator, dtype=torch.float64, device="cpu")
    leaf = Poisson(Scope([0]), rate=node(rate))

    pvalues = leaf_pvalues(leaf, x, side=side, discrete_mode="randomized", uniforms=uniforms).reshape(-1)

    for epsilon in (0.01, 0.05, 0.1):
        rejection_rate = (pvalues <= epsilon).double().mean().item()
        sigma = math.sqrt(epsilon * (1.0 - epsilon) / num_rows)
        # Two-sided: the randomized p-value is exactly uniform, so the rate is neither above nor below.
        assert abs(rejection_rate - epsilon) <= 4.0 * sigma, (epsilon, rejection_rate)


def test_exact_poisson_pvalue_is_conservative_under_the_leaf():
    num_rows, rate = 200_000, 3.5
    generator = torch.Generator(device="cpu").manual_seed(20261125)
    x = torch.poisson(torch.full((num_rows, 1), rate, dtype=torch.float64, device="cpu"), generator=generator)
    leaf = Poisson(Scope([0]), rate=node(rate))

    for side in SIDES:
        pvalues = leaf_pvalues(leaf, x, side=side).reshape(-1)
        for epsilon in (0.01, 0.05, 0.1):
            sigma = math.sqrt(epsilon * (1.0 - epsilon) / num_rows)
            assert (pvalues <= epsilon).double().mean().item() <= epsilon + 4.0 * sigma


def test_midp_is_not_a_valid_pvalue_for_fair_bernoulli():
    # Both outcomes get p = 0.5, so P(p <= 0.5) = 1 > 0.5.
    leaf = Bernoulli(Scope([0]), probs=node(0.5))

    midp = leaf_pvalues(leaf, column([0.0, 1.0]), side="both", discrete_mode="midp")
    exact = leaf_pvalues(leaf, column([0.0, 1.0]), side="both", discrete_mode="exact")

    assert_pvalues_close(midp.reshape(-1), [0.5, 0.5], rtol=1e-12)
    assert_pvalues_close(exact.reshape(-1), [1.0, 1.0], rtol=1e-12)


def test_continuous_leaf_ignores_the_discrete_mode():
    case = build_case("Laplace")
    exact = leaf_pvalues(case.leaf, case.x)

    midp = leaf_pvalues(case.leaf, case.x, discrete_mode="midp")
    randomized = leaf_pvalues(
        case.leaf, case.x, discrete_mode="randomized", uniforms=seeded_uniforms(tuple(case.x.shape))
    )

    assert_pvalues_close(midp, exact, rtol=0.0)
    assert_pvalues_close(randomized, exact, rtol=0.0)


# --------------------------------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------------------------------


class _OverridingNormal(Normal):
    """Normal leaf whose log-likelihood is not the one of its parameters."""

    def log_likelihood(self, data, cache=None):
        return 2.0 * super().log_likelihood(data, cache=cache)


def conditional_normal() -> LeafModule:
    """Build a Normal leaf whose parameters come from a parameter function."""
    return Normal(
        Scope([0], evidence=[1]),
        parameter_fn=lambda evidence: {"loc": evidence, "scale": torch.ones_like(evidence)},
    )


# (leaf factory, pattern). The pattern has the class name at a place where the list of the supported
# families in the same message cannot satisfy it ("Normal" alone would match that list).
UNSUPPORTED_LEAVES = [
    pytest.param(conditional_normal, r"conditional leaf Normal \(parameter_fn", id="conditional-normal"),
    pytest.param(
        lambda: NegativeBinomial(Scope([0]), total_count=node(3.0), probs=node(0.4)),
        r"leaf family NegativeBinomial\.",
        id="negative-binomial",
    ),
    pytest.param(
        lambda: PiecewiseLinear(Scope([0])), r"leaf family PiecewiseLinear\.", id="piecewise-linear"
    ),
    pytest.param(lambda: CLTree(Scope([0, 1]), K=2), r"leaf family CLTree\.", id="cltree"),
    pytest.param(
        lambda: _OverridingNormal(Scope([0]), loc=node(0.0), scale=node(1.0)),
        r"for _OverridingNormal, because it overrides log_likelihood",
        id="subclass-overriding-log-likelihood",
    ),
]


@pytest.mark.parametrize("make_leaf, pattern", UNSUPPORTED_LEAVES)
def test_unsupported_leaf_raises_with_class_name_and_supported_families(make_leaf, pattern: str):
    leaf = make_leaf()
    x = torch.zeros((2, leaf.out_shape.features), dtype=torch.float64)

    with pytest.raises(UnsupportedOperationError, match=pattern) as error:
        leaf_pvalues(leaf, x)

    for family in SUPPORTED_FAMILIES:
        assert family in str(error.value)


def test_module_that_is_no_leaf_raises():
    module = Product(Normal(Scope([0, 1]), loc=grid(-1.0, 1.0, None), scale=grid(0.5, 2.0, None)))

    with pytest.raises(InvalidTypeError, match="Product"):
        leaf_pvalues(module, torch.zeros((2, 2), dtype=torch.float64))


def test_low_rank_parameters_raise_shape_error():
    loc = torch.tensor([0.0, 10.0], dtype=torch.float64)
    leaf = Normal(Scope([0, 1]), loc=loc, scale=torch.ones_like(loc))

    with pytest.raises(ShapeError, match=r"Normal.*loc: \(2,\).*\(features, channels, repetitions\)"):
        leaf_pvalues(leaf, torch.zeros((3, 2), dtype=torch.float64))


@pytest.mark.parametrize(
    "make_leaf, name",
    [
        pytest.param(
            lambda: Binomial(
                Scope([0, 1]),
                total_count=torch.tensor([5.0, 12.0], dtype=torch.float64),
                probs=torch.tensor([0.3, 0.4], dtype=torch.float64),
            ),
            "Binomial",
            id="binomial",
        ),
        pytest.param(
            lambda: Categorical(Scope([0]), probs=torch.tensor([[0.5, 0.2, 0.2, 0.1]], dtype=torch.float64)),
            "Categorical",
            id="categorical",
        ),
        pytest.param(
            lambda: Histogram(
                Scope([0]),
                bin_edges=torch.tensor([0.0, 1.0, 2.0]),
                logits=torch.zeros((1, 2), dtype=torch.float64),
            ),
            "Histogram",
            id="histogram",
        ),
        pytest.param(
            lambda: Hypergeometric(
                Scope([0, 1]),
                K=torch.tensor([7.0, 7.0], dtype=torch.float64),
                N=torch.tensor([10.0, 10.0], dtype=torch.float64),
                n=torch.tensor([5.0, 5.0], dtype=torch.float64),
            ),
            "Hypergeometric",
            id="hypergeometric",
        ),
    ],
)
def test_low_rank_parameters_of_table_families_raise_shape_error(make_leaf, name: str):
    leaf = make_leaf()
    x = torch.zeros((3, leaf.out_shape.features), dtype=torch.float64)

    with pytest.raises(ShapeError, match=rf"{name}.*\(features, channels, repetitions\)"):
        leaf_pvalues(leaf, x)


def test_single_feature_leaf_with_one_dimensional_parameters_works():
    leaf = Normal(
        Scope([0]),
        loc=torch.tensor([0.5], dtype=torch.float64),
        scale=torch.tensor([2.0], dtype=torch.float64),
    )

    actual = leaf_pvalues(leaf, column([-3.0, 0.5, 4.0]), side="left")

    assert actual.shape == (3, 1, 1, 1)
    assert_pvalues_close(actual.reshape(-1), stats.norm(0.5, 2.0).cdf([-3.0, 0.5, 4.0]).tolist(), rtol=1e-9)


@pytest.mark.parametrize("shape", [(3,), (3, 1), (3, 3), (3, 2, 1)])
def test_wrong_x_shape_raises_shape_error(shape: tuple[int, ...]):
    leaf = build_case("Normal").leaf

    with pytest.raises(ShapeError, match=r"\(N, 2\)"):
        leaf_pvalues(leaf, torch.zeros(shape, dtype=torch.float64))


def test_nan_in_x_raises():
    leaf = build_case("Normal").leaf
    x = torch.tensor([[0.0, float("nan")]], dtype=torch.float64)

    with pytest.raises(InvalidParameterError, match="NaN"):
        leaf_pvalues(leaf, x)


def test_unknown_side_or_mode_raises():
    case = build_case("Poisson")

    with pytest.raises(InvalidParameterError, match="side"):
        leaf_pvalues(case.leaf, case.x, side="upper")
    with pytest.raises(InvalidParameterError, match="discrete_mode"):
        leaf_pvalues(case.leaf, case.x, discrete_mode="mid-p")


@pytest.mark.parametrize("family", ["Poisson", "Normal"])
def test_randomized_mode_without_uniforms_raises(family: str):
    case = build_case(family)

    with pytest.raises(InvalidParameterCombinationError, match="uniforms"):
        leaf_pvalues(case.leaf, case.x, discrete_mode="randomized")


@pytest.mark.parametrize("mode", ["exact", "midp"])
def test_uniforms_outside_randomized_mode_raise(mode: str):
    case = build_case("Poisson")

    with pytest.raises(InvalidParameterCombinationError, match="uniforms"):
        leaf_pvalues(case.leaf, case.x, discrete_mode=mode, uniforms=seeded_uniforms(tuple(case.x.shape)))


def test_invalid_uniforms_raise():
    case = build_case("Poisson")
    uniforms = seeded_uniforms(tuple(case.x.shape))

    with pytest.raises(ShapeError, match="uniforms"):
        leaf_pvalues(case.leaf, case.x, discrete_mode="randomized", uniforms=uniforms[:, :1])
    for bad_value in (1.0, -0.1, float("nan")):
        bad = uniforms.clone()
        bad[0, 0] = bad_value
        with pytest.raises(InvalidParameterError, match=r"\[0, 1\)"):
            leaf_pvalues(case.leaf, case.x, discrete_mode="randomized", uniforms=bad)


# --------------------------------------------------------------------------------------------------
# Device
# --------------------------------------------------------------------------------------------------


def test_leaf_pvalues_do_not_depend_on_the_default_device():
    # A tensor that the implementation creates without an explicit device lands on the default device.
    # With the default set to "meta", combining it with CPU operands raises.
    cases = [build_case(family, device="cpu") for family in SUPPORTED_FAMILIES]
    expected = [leaf_pvalues(case.leaf, case.x) for case in cases]
    previous = torch.tensor(0.0).device
    actual, shapes = [], []
    torch.set_default_device("meta")
    try:
        for case in cases:
            actual.append(leaf_pvalues(case.leaf, case.x))
            uniforms = seeded_uniforms(tuple(case.x.shape))
            for side in SIDES:
                for mode in MODES:
                    pvalues = leaf_pvalues(
                        case.leaf,
                        case.x,
                        side=side,
                        discrete_mode=mode,
                        uniforms=uniforms if mode == "randomized" else None,
                    )
                    shapes.append(
                        (pvalues.device.type, tuple(pvalues.shape[1:]) == tuple(case.leaf.out_shape))
                    )
    finally:
        torch.set_default_device(previous)

    assert all(device == "cpu" and shape_ok for device, shape_ok in shapes)
    for case_actual, case_expected in zip(actual, expected):
        assert_pvalues_close(case_actual, case_expected.cpu(), rtol=0.0)
