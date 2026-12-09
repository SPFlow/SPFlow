"""Tests for the leaf p-values of Membership Circuits (``spflow.zoo.mc.leaves``).

Oracles: the research-code fixture, SciPy tail probabilities for every family, side and mode (the cases
include non-integers and values outside the support), 50-digit reference values of the incomplete gamma
function for large shapes, closed forms for near-certain successes, and a level simulation.
"""

from __future__ import annotations

import copy
import math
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
from spflow.modules.leaves.poisson import Poisson
from spflow.modules.leaves.uniform import Uniform
from spflow.modules.products.product import Product
from spflow.zoo.mc.leaves import leaf_pvalues
from tests.zoo.mc.mc_test_utils import (
    assert_no_failures,
    assert_pvalues_close,
    collect_failures,
    load_fixture,
    nan_tensor,
)

pytestmark = [pytest.mark.numerical]

FLOOR = 1e-300
SIDES = ("left", "right", "both")
MODES = ("exact", "midp", "randomized")
# (features, channels, repetitions) of the leaves in the reference tests.
SHAPE = (2, 3, 2)

Tails = tuple[np.ndarray, np.ndarray | float, np.ndarray]


@dataclass(frozen=True)
class LeafCase:
    """A leaf, observed values ``x`` of shape ``(N, F)`` and SciPy reference tails at ``x``.

    ``tails`` is ``(P(X < x), P(X = x), P(X > x))`` broadcastable to ``(N, F, C, R)``; for the unordered
    Categorical family the masses of the less likely and of the equally likely values. ``loose`` marks the
    entries where torch's incomplete gamma functions are accurate to about 2e-9 only.
    """

    leaf: LeafModule
    x: Tensor
    tails: Tails
    ordered: bool = True
    loose: np.ndarray | None = None


def to_numpy(tensor: Tensor) -> np.ndarray:
    """Move a tensor to CPU and convert it to numpy."""
    return tensor.detach().cpu().numpy()


def cells(x: Tensor) -> np.ndarray:
    """Return ``x`` of shape ``(N, F)`` as a numpy array of shape ``(N, F, 1, 1)``."""
    return to_numpy(x)[:, :, None, None]


def grid(
    low: float, high: float, device: torch.device | str | None, shape: tuple[int, ...] = SHAPE
) -> Tensor:
    """Return distinct ``float64`` parameter values in ``[low, high]``, one per leaf node."""
    return torch.linspace(low, high, math.prod(shape), dtype=torch.float64, device=device).reshape(shape)


def columns(device: torch.device | str | None, *values: list[float]) -> Tensor:
    """Stack one list of observed values per feature into ``x`` of shape ``(N, F)``."""
    return torch.tensor(values, dtype=torch.float64, device=device).T.contiguous()


def continuous_tails(distribution, x: Tensor, mirrored=None) -> Tails:
    """Reference tails of a continuous scipy distribution.

    scipy computes the survival function of some families as ``1 - cdf``; for those the upper tail is the
    cdf of ``-x`` under the mirrored distribution.
    """
    upper = distribution.sf(cells(x)) if mirrored is None else mirrored.cdf(-cells(x))
    return distribution.cdf(cells(x)), 0.0, upper


def discrete_tails(distribution, x: Tensor) -> Tails:
    """Reference tails of an integer-valued scipy distribution with an infinite support."""
    x = cells(x)
    return distribution.cdf(np.ceil(x) - 1.0), distribution.pmf(x), distribution.sf(np.floor(x))


def table_tails(distribution, size: int, x: Tensor) -> Tails:
    """Reference tails of a scipy distribution on ``0..size-1`` from direct sums of its pmf."""
    k = np.arange(size, dtype=np.float64).reshape(size, 1, 1, 1, 1)
    pmf, x = distribution.pmf(k), cells(x)  # pmf: (S, 1, F, C, R)
    return tuple(np.where(relation, pmf, 0.0).sum(axis=0) for relation in (k < x, k == x, k > x))


def categorical_tails(probs: np.ndarray, x: Tensor) -> Tails:
    """Minimum-likelihood masses by hand: plain loops over rows and leaf nodes."""
    less = np.zeros((x.shape[0], *probs.shape[:-1]))
    equal = np.zeros_like(less)
    for row, feature, channel, repetition in np.ndindex(*less.shape):
        value = x[row, feature].item()
        if value != math.floor(value) or not 0 <= value < probs.shape[-1]:
            continue
        pmf = probs[feature, channel, repetition]
        less[row, feature, channel, repetition] = pmf[pmf < pmf[int(value)]].sum()
        equal[row, feature, channel, repetition] = pmf[pmf == pmf[int(value)]].sum()
    return less, equal, np.zeros_like(less)


def histogram_tails(probs: np.ndarray, edges: np.ndarray, x: Tensor) -> Tails:
    """Reference tails of a Histogram leaf with one feature from ``scipy.stats.rv_histogram``."""
    lower = np.zeros((x.shape[0], *probs.shape[:-1]))
    upper = np.zeros_like(lower)
    values = to_numpy(x[:, 0])
    for channel, repetition in np.ndindex(*probs.shape[1:-1]):
        mass = probs[0, channel, repetition]
        forward = stats.rv_histogram((mass, edges), density=False)
        # rv_histogram.sf is 1 - cdf; the mirrored histogram gives the upper tail without that.
        mirrored = stats.rv_histogram((mass[::-1], -edges[::-1]), density=False)
        lower[:, 0, channel, repetition] = forward.cdf(values)
        upper[:, 0, channel, repetition] = mirrored.cdf(-values)
    return lower, 0.0, upper


def loose_region(shape: np.ndarray, argument: np.ndarray) -> np.ndarray:
    """Mark the asymptotic-series region of torch's incomplete gamma functions (rel. error about 2e-9).

    It is shape > 20 with the argument within 30 percent of the shape; for shapes between 200 and 225 it
    reaches a little further, but no reference case lies in that sliver.
    """
    ratio = argument / np.where(shape > 20, shape, 1.0)
    return (shape > 20) & (ratio >= 0.7) & (ratio <= 1.3)


def gamma_case(concentration: Tensor, rate: Tensor, x: Tensor) -> LeafCase:
    """Build a Gamma case; the incomplete gamma function gets (concentration, rate * x)."""
    a, b = to_numpy(concentration), to_numpy(rate)
    leaf = Gamma(Scope([0, 1]), concentration=concentration, rate=rate)
    tails = continuous_tails(stats.gamma(a=a, scale=1.0 / b), x)
    return LeafCase(leaf, x, tails, loose=loose_region(a, b * cells(x)))


def poisson_case(rate: Tensor, x: Tensor) -> LeafCase:
    """Build a Poisson case; the incomplete gamma functions get (ceil x, rate) and (floor x + 1, rate)."""
    mu, values = to_numpy(rate), cells(x)
    loose = loose_region(np.ceil(values), mu) | loose_region(np.floor(values) + 1.0, mu)
    return LeafCase(Poisson(Scope([0, 1]), rate=rate), x, discrete_tails(stats.poisson(mu), x), loose=loose)


def build_case(family: str, device: torch.device | str | None = None) -> LeafCase:
    """Build the reference case of a leaf family with parameters of shape ``(2, 3, 2)``.

    The Histogram leaf is univariate, shape ``(1, 3, 2)``. Columns of ``x`` and parameters differ between
    the features, so a mix-up of columns fails.
    """
    scope = Scope([0, 1])
    if family == "Normal":
        loc, scale = grid(-1.0, 1.0, device), grid(0.5, 2.0, device)
        x = columns(device, [-80, -17, -3, 0.5, 1, 4, 18, 90], [-60, -9.5, -0.25, 0, 2.5, 7, 12, 75])
        reference = stats.norm(to_numpy(loc), to_numpy(scale))
        # Column i of x belongs to feature i; the order of the scope plays no role.
        return LeafCase(Normal(Scope([5, 2]), loc=loc, scale=scale), x, continuous_tails(reference, x))
    if family == "LogNormal":
        loc, scale = grid(-0.5, 1.0, device), grid(0.3, 1.5, device)
        x = columns(device, [-1, 0, 1e-30, 0.01, 1, 3, 50, 1e30], [-0.5, 0, 1e-12, 0.2, 0.9, 2.5, 400, 1e12])
        reference = stats.lognorm(s=to_numpy(scale), scale=np.exp(to_numpy(loc)))
        return LeafCase(LogNormal(scope, loc=loc, scale=scale), x, continuous_tails(reference, x))
    if family == "Exponential":
        rate = grid(0.2, 3.0, device)
        x = columns(device, [-2, 0, 1e-12, 0.3, 1, 5, 40, 300], [-0.1, 0, 1e-6, 0.05, 2, 9, 120, 2000])
        reference = stats.expon(scale=1.0 / to_numpy(rate))
        return LeafCase(Exponential(scope, rate=rate), x, continuous_tails(reference, x))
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
        return LeafCase(Laplace(scope, loc=loc, scale=scale), x, continuous_tails(reference, x))
    if family == "Uniform":
        low = grid(-2.0, 0.0, device)
        high = low + grid(0.5, 3.0, device)
        x = columns(
            device, [-5, -2, -1.5, -0.5, 0, 0.75, 0.9999999, 10], [-2.5, -0.9, 0, 0.3, 1, 2.9999999, 3, 4]
        )
        low_np, width = to_numpy(low), to_numpy(high) - to_numpy(low)
        reference = continuous_tails(
            stats.uniform(loc=low_np, scale=width), x, stats.uniform(loc=-to_numpy(high), scale=width)
        )
        return LeafCase(Uniform(scope, low=low, high=high), x, reference)
    if family == "Histogram":
        # Bin edges that float32 holds exactly, with different bin widths.
        edges = [-1.5, -0.25, 0.0, 0.5, 2.0, 4.0]
        logits = grid(-1.2, 1.5, device, (1, 3, 2, 5)).flip(-1) ** 2
        x = columns(device, [-3, -1.5, -1, -0.25, 0.1, 0.5, 1.99, 3.5, 3.9999999, 4, 7])
        leaf = Histogram(Scope([0]), bin_edges=torch.tensor(edges, device=device), logits=logits)
        return LeafCase(
            leaf, x, histogram_tails(special.softmax(to_numpy(logits), axis=-1), np.array(edges), x)
        )
    if family == "Bernoulli":
        probs = grid(0.05, 0.95, device)
        x = columns(device, [-1, 0, 0.5, 1, 2, 0, 1, 1.5], [0, 1, 1, 0, -0.5, 0.25, 3, 1])
        return LeafCase(Bernoulli(scope, probs=probs), x, table_tails(stats.bernoulli(to_numpy(probs)), 2, x))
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
        return LeafCase(leaf, x, categorical_tails(probs, x), ordered=False)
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
        return LeafCase(Geometric(scope, probs=probs), x, discrete_tails(reference, x))
    if family == "Binomial":
        counts = [5, 12, 30, 7, 1, 20, 3, 40, 16, 9, 25, 2]
        total_count = torch.tensor(counts, dtype=torch.float64, device=device).reshape(SHAPE)
        probs = grid(0.05, 0.9, device)
        x = columns(device, [-1, 0, 0.5, 1, 3, 4.5, 5, 12, 30, 41], [0, 2, 2.5, 3, 9, 16, 25, 40, 40.5, -0.5])
        reference = stats.binom(to_numpy(total_count), to_numpy(probs))
        return LeafCase(
            Binomial(scope, total_count=total_count, probs=probs), x, table_tails(reference, 41, x)
        )
    if family == "Hypergeometric":
        # SPFlow requires equal parameters for all features; they differ between channels and repetitions.
        counts = torch.tensor(
            [[7, 3, 5, 2, 6, 4], [10, 12, 9, 20, 15, 8], [5, 4, 6, 7, 10, 3]],
            dtype=torch.float64,
            device=device,
        )
        successes, population, draws = counts.reshape(3, 1, 3, 2).repeat(1, 2, 1, 1)
        x = columns(device, [-1, 0, 1, 1.5, 2, 3, 4, 5, 6, 7], [0, 0.5, 2, 2.5, 3, 5, 5.5, 6, 3, 1])
        reference = stats.hypergeom(M=to_numpy(population), n=to_numpy(successes), N=to_numpy(draws))
        leaf = Hypergeometric(scope, K=successes, N=population, n=draws)
        return LeafCase(leaf, x, table_tails(reference, 8, x))
    raise AssertionError(f"Unknown test family {family}.")


CONTINUOUS_FAMILIES = ("Normal", "LogNormal", "Exponential", "Gamma", "Laplace", "Uniform", "Histogram")
ORDERED_DISCRETE_FAMILIES = ("Bernoulli", "Poisson", "Geometric", "Binomial", "Hypergeometric")
SUPPORTED_FAMILIES = CONTINUOUS_FAMILIES + ("Categorical",) + ORDERED_DISCRETE_FAMILIES
REFERENCE_FAMILIES = SUPPORTED_FAMILIES + ("Gamma_large_shape", "Poisson_large_rate")


def expected_pvalues(case: LeafCase, side: str, mode: str, uniforms: Tensor | None = None) -> Tensor:
    """Assemble the expected p-values from the reference tails of a case."""
    lower, atom, upper = case.tails
    if mode == "randomized":
        u = cells(uniforms)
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
        loose = torch.from_numpy(np.broadcast_to(case.loose, expected.shape).copy())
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


def all_pvalues(leaf: LeafModule, x: Tensor, mode: str, uniforms: Tensor | None) -> Tensor:
    """Stack the p-values of all sides; ``uniforms`` is used in randomized mode only."""
    uniforms = uniforms if mode == "randomized" else None
    return torch.stack([leaf_pvalues(leaf, x, side=s, discrete_mode=mode, uniforms=uniforms) for s in SIDES])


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


def test_leaf_pvalues_match_fixture():
    failures: list[str] = []
    for case in load_fixture()["leaves"]["cases"]:
        for key, values in case["expected"].items():
            side, mode = key.split("__")
            x, expected = nan_tensor(case["x"]), nan_tensor(values)
            # The circuit pass handles missing values; the leaf function gets observed values only.
            observed = ~torch.isnan(x)
            with collect_failures(failures, f"{case['leaf']}-{key}"):
                actual = leaf_pvalues(
                    fixture_leaf(case), x[observed].reshape(-1, 1), side=side, discrete_mode=mode
                )

                assert actual.shape == (int(observed.sum()), 1, 1, 1)
                assert_pvalues_close(actual.reshape(-1), expected[observed], rtol=1e-9, exact_zero_one=True)
    assert_no_failures(failures)


@pytest.mark.parametrize("family", REFERENCE_FAMILIES)
def test_leaf_pvalues_match_scipy(family: str):
    case = build_case(family)
    if case.loose is not None:
        # Only the large-shape cases use the wider tolerance, and not for all of their entries.
        assert case.loose.any() == family.endswith(("_large_shape", "_large_rate"))
        assert not case.loose.all()
    failures: list[str] = []
    for side in SIDES:
        for mode in ("exact", "midp"):
            with collect_failures(failures, f"{side}-{mode}"):
                actual = leaf_pvalues(case.leaf, case.x, side=side, discrete_mode=mode)
                assert_matches_reference(actual, expected_pvalues(case, side, mode), case)
    assert_no_failures(failures)


def test_randomized_pvalues_match_reference_for_given_uniforms():
    failures: list[str] = []
    for family in ORDERED_DISCRETE_FAMILIES + ("Categorical", "Normal"):
        case = build_case(family)
        uniforms = seeded_uniforms(tuple(case.x.shape))
        actual = all_pvalues(case.leaf, case.x, "randomized", uniforms)
        for side, pvalues in zip(SIDES, actual):
            with collect_failures(failures, f"{family}-{side}"):
                assert_matches_reference(pvalues, expected_pvalues(case, side, "randomized", uniforms), case)
        if case.ordered:
            with collect_failures(failures, f"{family}-left+right"):
                assert_pvalues_close(actual[0] + actual[1], torch.ones_like(actual[0]), rtol=1e-12)
    assert_no_failures(failures)


def float64_twin(leaf: LeafModule) -> LeafModule:
    """Build a ``float64`` leaf that has exactly the parameter values of the given leaf."""
    parameters = {name: value.detach().to(torch.float64) for name, value in leaf.params().items()}
    if isinstance(leaf, Histogram):
        parameters["bin_edges"] = leaf.bin_edges
    return type(leaf)(leaf.scope, **parameters)


def test_float32_leaf_gives_float64_pvalues_without_gradients():
    failures: list[str] = []
    for family in SUPPORTED_FAMILIES:
        case = build_case(family)
        leaf32 = copy.deepcopy(case.leaf).float()
        twin = float64_twin(leaf32)
        for mode in ("exact", "randomized"):
            # float32 data, and data and uniforms that require gradients: the result is attached to neither.
            x = case.x.float().requires_grad_()
            uniforms = seeded_uniforms(tuple(x.shape)).requires_grad_()
            with collect_failures(failures, f"{family}-{mode}"):
                actual = all_pvalues(leaf32, x, mode, uniforms)
                same_parameters = all_pvalues(twin, x.detach().double(), mode, uniforms)
                unrounded_parameters = all_pvalues(case.leaf, x.detach().double(), mode, uniforms)

                assert all(value.dtype == torch.float32 for value in leaf32.params().values())
                assert actual.dtype == torch.float64
                assert not actual.requires_grad
                # Every case has p-values at the floor, which float32 cannot hold.
                assert (same_parameters == FLOOR).any()
                assert (actual >= FLOOR).all()
                assert_pvalues_close(actual, same_parameters, rtol=1e-9)
                # The rounding of the parameters is amplified in the tails, to about 1e-4 at the floor.
                assert_pvalues_close(actual, unrounded_parameters, rtol=1e-3)
    assert_no_failures(failures)


def test_integer_data_is_accepted():
    leaf = Poisson(Scope([0]), rate=node(3.5))
    x = torch.tensor([[0], [3], [9]], dtype=torch.int64)

    assert_pvalues_close(leaf_pvalues(leaf, x), leaf_pvalues(leaf, x.to(torch.float64)), rtol=0.0)


def test_single_feature_leaf_with_one_dimensional_parameters_works():
    loc, scale = torch.tensor([0.5], dtype=torch.float64), torch.tensor([2.0], dtype=torch.float64)
    leaf = Normal(Scope([0]), loc=loc, scale=scale)

    actual = leaf_pvalues(leaf, column([-3.0, 0.5, 4.0]), side="left")

    assert actual.shape == (3, 1, 1, 1)
    assert_pvalues_close(actual.reshape(-1), stats.norm(0.5, 2.0).cdf([-3.0, 0.5, 4.0]).tolist(), rtol=1e-9)


def test_infinite_and_huge_values_lie_beyond_every_support():
    # The large Poisson rates matter: the pmf formula of a huge count is inf - inf from rate 6.1 on.
    inf = math.inf
    for family in REFERENCE_FAMILIES:
        case = build_case(family)
        x = columns(None, [inf, -inf, 1e308, -1e308], [-inf, inf, -1e308, 1e308])
        x = x[:, : case.leaf.out_shape.features]
        above = (x > 0)[:, :, None, None].expand(4, *case.leaf.out_shape).to(torch.float64)
        floor = torch.full_like(above, FLOOR)
        expected = torch.stack([above.clamp_min(FLOOR), (1.0 - above).clamp_min(FLOOR), floor])
        if not case.ordered:
            expected = torch.stack([floor] * 3)
        for mode in MODES:
            actual = all_pvalues(case.leaf, x, mode, seeded_uniforms(tuple(x.shape)))

            assert_pvalues_close(actual, expected, rtol=1e-12)


def success_leaf(family: str, logits: Tensor) -> LeafModule:
    """Build a Bernoulli, Geometric or Binomial (10 trials) leaf from logits."""
    scope = Scope(list(range(logits.shape[0])))
    if family == "Binomial":
        return Binomial(scope, total_count=torch.full_like(logits, 10.0), logits=logits)
    return {"Bernoulli": Bernoulli, "Geometric": Geometric}[family](scope, logits=logits)


def test_degenerate_success_probability_gives_finite_pvalues():
    # sigmoid(-800) is exactly 0 in float64, so these leaves have a success probability of 0 or 1.
    inf = math.inf
    x = columns(None, [0, 1, 2.5, 4, inf, -inf, 1e308], [4, 0, -1, 1, -inf, inf, 3])
    for family in ("Bernoulli", "Geometric", "Binomial"):
        for logit in (800.0, -800.0, inf, -inf):
            leaf = success_leaf(family, torch.zeros(SHAPE, dtype=torch.float64))
            leaf.logits = torch.full(SHAPE, logit, dtype=torch.float64)
            for mode in ("exact", "midp"):
                actual = all_pvalues(leaf, x, mode, None)
                assert ((actual >= FLOOR) & (actual <= 1.0)).all(), (family, logit, mode)


def failure_probability(logit: float) -> float:
    """Return ``1 - sigmoid(logit)`` in a form without cancellation."""
    return math.exp(-logit) / (1.0 + math.exp(-logit))


def binomial_pmf(k: int, n: int, q: float) -> float:
    """Probability of ``k`` successes in ``n`` trials with the failure probability ``q``."""
    return math.comb(n, k) * (1.0 - q) ** k * q ** (n - k)


# 1 - sigmoid(logit) in float64 is exactly 0 for the logit 40 and has three correct digits for the logit 30.
Q_40, Q_30 = failure_probability(40.0), failure_probability(30.0)
BINOMIAL_BELOW_8 = math.fsum(binomial_pmf(k, 10, Q_30) for k in range(8))

# (family, logit, x, side, mode, closed form in the small failure probability).
NEAR_CERTAIN_SUCCESS_CASES = [
    ("Bernoulli", 40.0, 0.0, "left", "exact", Q_40),
    ("Bernoulli", 40.0, 0.0, "left", "midp", 0.5 * Q_40),
    ("Geometric", 30.0, 2.0, "right", "exact", Q_30**2),
    ("Geometric", 30.0, 2.0, "right", "midp", Q_30**3 + 0.5 * Q_30**2 * (1.0 - Q_30)),
    ("Binomial", 30.0, 8.0, "left", "exact", BINOMIAL_BELOW_8 + binomial_pmf(8, 10, Q_30)),
    ("Binomial", 30.0, 8.0, "left", "midp", BINOMIAL_BELOW_8 + 0.5 * binomial_pmf(8, 10, Q_30)),
]


def test_small_failure_probability_keeps_relative_accuracy():
    # Fails for a failure probability that is computed as 1 - sigmoid(logits) or read from leaf.probs.
    failures: list[str] = []
    for family, logit, value, side, mode, expected in NEAR_CERTAIN_SUCCESS_CASES:
        with collect_failures(failures, f"{family}-{mode}"):
            actual = leaf_pvalues(
                success_leaf(family, node(logit)), column([value]), side=side, discrete_mode=mode
            )

            assert_pvalues_close(actual.reshape(-1), [expected], rtol=1e-9)
    assert_no_failures(failures)


def stored(family: type[LeafModule], name: str, value: float, dtype=torch.float64, **params) -> LeafModule:
    """Build a one-node leaf, then overwrite a stored parameter with a value the constructor would reject."""
    leaf = family(Scope([0]), **{key: node(param).to(dtype) for key, param in params.items()})
    getattr(leaf, name).data.fill_(value)
    return leaf


def test_invalid_parameters_raise_for_every_side():
    # One case per kind of parameter error. Every side: in some cases only the atom or one tail is NaN,
    # and one p-value alone would be a number.
    nan = "NaN.*degenerate"
    rates = torch.tensor([1e3, 6e14, 5.0], dtype=torch.float64).reshape(1, 3, 1)
    cases = [
        (stored(Exponential, "log_rate", -800.0, rate=1.0), math.inf, nan),
        (stored(Gamma, "log_rate", -800.0, concentration=2.0, rate=1.0), math.inf, nan),
        (stored(Normal, "log_scale", -800.0, loc=0.5, scale=1.0), 0.5, nan),
        (stored(Laplace, "log_scale", 800.0, loc=0.5, scale=1.0), math.inf, nan),
        (stored(Poisson, "log_rate", 800.0, rate=1.0), 1.0, nan),
        # exp(89) overflows in float32: a float32 model reaches this without any NaN in its parameters.
        (stored(Poisson, "log_rate", 89.0, dtype=torch.float32, rate=1.0), 1.0, nan),
        # An overwritten buffer must not end in a builtin error of the table size.
        (stored(Hypergeometric, "n", math.inf, K=5.0, N=12.0, n=6.0), 2.0, "must be finite"),
        (stored(Binomial, "total_count", 2.5, total_count=5.0, probs=0.3), 1.0, "'total_count' must be"),
        # Without the check the two tails would change places and no NaN would show it.
        (stored(Uniform, "high", 0.0, low=0.0, high=1.0), -0.25, "'high' must be larger than 'low'"),
        # Only a value at a bound gives a NaN tail; a value inside would get both tails 0.
        (Uniform(Scope([0]), low=node(-1e308), high=node(1e308)), 0.0, "'high - low' must be finite"),
        (Poisson(Scope([0]), rate=rates), 4.0, r"rates above 5e\+14"),
        (stored(Gamma, "log_concentration", 35.0, concentration=2.0, rate=1.0), 3.0, r"above 1e\+15"),
    ]
    failures: list[str] = []
    for leaf, value, problem in cases:
        pattern = rf"{type(leaf).__name__} with scope.*{problem}"
        for side in SIDES:
            with collect_failures(failures, f"{pattern}-{side}"):
                with pytest.raises(InvalidParameterError, match=pattern):
                    leaf_pvalues(leaf, column([value]), side=side)
    assert_no_failures(failures)


def test_parameters_at_the_limits_are_accepted():
    poisson = Poisson(Scope([0]), rate=node(5e14))
    huge = column([1e15, 1e300, math.inf])
    gamma = Gamma(Scope([0]), concentration=node(1e15), rate=node(1.0))

    assert_pvalues_close(leaf_pvalues(poisson, huge, side="left").reshape(-1), [1.0] * 3, rtol=0.0)
    assert_pvalues_close(leaf_pvalues(poisson, huge, side="right").reshape(-1), [FLOOR] * 3, rtol=0.0)
    pvalues = leaf_pvalues(gamma, column([1e15, 0.5e15, 2e15]), side="left").reshape(-1)
    assert 0.4 < pvalues[0].item() < 0.6
    assert pvalues[1].item() == FLOOR
    assert pvalues[2].item() == 1.0


# (shape a, value x < a, P(a, x)): the regularized lower incomplete gamma function from its power series
# with 50 digits. P(X <= x) of Gamma(a, 1), and for an integer a P(Y >= a) of Poisson(x). scipy and torch
# stop the series after 2000 terms, too early for a above about 3e5 and x more than 4.5 * sqrt(a) below
# a. The cases at 4.39 to 4.45 standard deviations surround the switch of the formula; the two at 4.5
# lie exactly where torch itself switches to the series.
LARGE_SHAPE_REFERENCES = [
    (490000.0, 486780.0, 2.0168483022060169e-06),
    (1.96e8, 195937000.0, 3.3903533611396774e-06),
    (4.84e8, 483901000.0, 3.3930136780152539e-06),
    (1e6, 995400.0, 2.0451657660631525e-06),
    (1e6, 988000.0, 9.935030455836757e-34),
    (1e7, 9986117.60107186, 5.617503590683688e-06),
    (1e7, 9986054.355518658, 5.122277265818934e-06),
    (1e7, 9984188.611699158, 2.829105758297979e-07),
    (1e7, 9936754.446796633, 1.1801471862986284e-89),
    (2500000.5, 2491999.936719718, 2.0398917882864389e-07),
    (1e8, 99955500.0, 4.2809986766992286e-06),
    (1e8, 99950000.0, 2.854642139958626e-07),
    (1e8, 99700000.0, 1.990882289646706e-198),
    (1e9, 999841886.1169916, 2.8627566018052669e-07),
]


def test_gamma_and_poisson_tails_are_accurate_for_large_shapes():
    failures: list[str] = []
    for shape, value, expected in LARGE_SHAPE_REFERENCES:
        gamma = Gamma(Scope([0]), concentration=node(shape), rate=node(1.0))
        cases = [(gamma, value, "left", 1e-8)]
        if float(shape).is_integer():
            # The atom of the Poisson leaf limits the accuracy for counts of this size.
            cases.append((Poisson(Scope([0]), rate=node(value)), shape, "right", 1e-7))
        for leaf, x, side, rtol in cases:
            with collect_failures(failures, f"{type(leaf).__name__}-{shape}-{value}"):
                pvalue = leaf_pvalues(leaf, column([x]), side=side)
                both = leaf_pvalues(leaf, column([x]), side="both")

                assert_pvalues_close(pvalue.reshape(-1), [expected], rtol=rtol)
                assert_pvalues_close(both, 2.0 * pvalue, rtol=1e-15)
    assert_no_failures(failures)

    # 30 standard deviations below a shape of 100001: the second term of the expansion matters here.
    gamma = Gamma(Scope([0]), concentration=node(100001.0), rate=node(1.0))
    left = leaf_pvalues(gamma, column([90514.11958544854]), side="left")
    assert_pvalues_close(left.reshape(-1), [2.3918490380480219e-211], rtol=2e-10)

    # The large tails are the complements of the small one (P(Y <= a - 1) = 1 - P(Y >= a) for Poisson).
    shape, value, small = LARGE_SHAPE_REFERENCES[-1]
    gamma = Gamma(Scope([0]), concentration=node(shape), rate=node(1.0))
    poisson = Poisson(Scope([0]), rate=node(value))
    gamma_right = leaf_pvalues(gamma, column([value]), side="right")
    poisson_left = leaf_pvalues(poisson, column([shape - 1.0]), side="left")
    large = [gamma_right, poisson_left]
    assert_pvalues_close(1.0 - torch.cat(large).reshape(-1), [small, small], rtol=1e-6)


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


def at_row_per_channel(pvalues: Tensor, rows: Tensor | float) -> Tensor:
    """Select ``pvalues[rows[c], 0, c, 0]`` for every channel ``c``."""
    rows = torch.as_tensor(rows).expand(1, NUM_PARAMETER_SETS, 1).reshape(-1).long().to(pvalues.device)
    return pvalues[rows, 0, torch.arange(rows.numel(), device=pvalues.device), 0]


def test_exact_pvalue_is_exactly_one_at_the_support_boundaries():
    # These p-values are 1 by definition; rounding of the model probabilities must not show.
    population = random_counts(1, 30, seed=5)
    successes = torch.floor((population + 1.0) * seeded_uniforms(tuple(population.shape), seed=6))
    draws = torch.floor((population + 1.0) * seeded_uniforms(tuple(population.shape), seed=7))
    minimum = (draws + successes - population).clamp_min(0.0)
    maximum = torch.minimum(draws, successes)
    assert (minimum > 0).any() and (maximum < draws).any()
    total_count = random_counts(1, 40, seed=3)
    # Rounded logits give many ties, also among the most likely categories.
    categorical_logits = torch.round(random_parameters(1.5, 8, 6))
    assert (categorical_logits == categorical_logits.amax(dim=-1, keepdim=True)).sum(dim=-1).max() > 1
    categorical = Categorical(Scope([0]), logits=categorical_logits)
    mode = torch.softmax(categorical.logits.detach().to(torch.float64), dim=-1).argmax(dim=-1)

    bernoulli = Bernoulli(Scope([0]), logits=random_parameters(5.0, seed=0))
    binomial = Binomial(Scope([0]), total_count=total_count, logits=random_parameters(3.0, seed=4))
    hypergeometric = Hypergeometric(Scope([0]), K=successes, N=population, n=draws)
    # (leaf, side, row of x = 0, 1, ..., 40 per channel where the p-value is 1)
    cases = [
        (bernoulli, "right", 0.0),
        (bernoulli, "left", 1.0),
        (Poisson(Scope([0]), rate=torch.exp(random_parameters(2.0, seed=1))), "right", 0.0),
        (Geometric(Scope([0]), logits=random_parameters(4.0, seed=2)), "right", 0.0),
        (binomial, "right", 0.0),
        (binomial, "left", total_count),
        (hypergeometric, "right", minimum),
        (hypergeometric, "left", maximum),
    ] + [(categorical, side, mode) for side in SIDES]
    x = column([float(value) for value in range(41)])
    for leaf, side, rows in cases:
        pvalues = at_row_per_channel(leaf_pvalues(leaf, x, side=side), rows)
        assert torch.equal(pvalues, torch.ones_like(pvalues)), (type(leaf).__name__, side)


def test_poisson_pvalue_under_the_leaf_is_uniform_if_randomized_and_conservative_if_exact():
    num_rows, rate = 200_000, 3.5
    generator = torch.Generator(device="cpu").manual_seed(20261125)
    x = torch.poisson(torch.full((num_rows, 1), rate, dtype=torch.float64, device="cpu"), generator=generator)
    uniforms = torch.rand((num_rows, 1), generator=generator, dtype=torch.float64, device="cpu")
    leaf = Poisson(Scope([0]), rate=node(rate))

    randomized = all_pvalues(leaf, x, "randomized", uniforms)
    exact = all_pvalues(leaf, x, "exact", None)
    for side, side_randomized, side_exact in zip(SIDES, randomized, exact):
        for epsilon in (0.01, 0.05, 0.1):
            rejection_rate = (side_randomized <= epsilon).double().mean().item()
            sigma = math.sqrt(epsilon * (1.0 - epsilon) / num_rows)
            # Two-sided: the randomized p-value is exactly uniform, so the rate is neither above nor below.
            assert abs(rejection_rate - epsilon) <= 4.0 * sigma, (side, epsilon, rejection_rate)
            assert (side_exact <= epsilon).double().mean().item() <= epsilon + 4.0 * sigma, (side, epsilon)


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


def test_unsupported_leaf_raises_with_class_name_and_supported_families():
    # One case per branch: a conditional leaf, an unsupported class, an overridden method. The patterns
    # put the class name where the list of supported families cannot match it.
    cases = [
        (conditional_normal(), r"conditional leaf Normal \(parameter_fn"),
        (NegativeBinomial(Scope([0]), total_count=node(3.0), probs=node(0.4)), r"family NegativeBinomial\."),
        (_OverridingNormal(Scope([0]), loc=node(0.0), scale=node(1.0)), r"for _OverridingNormal, because it"),
    ]
    for leaf, pattern in cases:
        with pytest.raises(UnsupportedOperationError, match=pattern) as error:
            leaf_pvalues(leaf, torch.zeros((2, 1), dtype=torch.float64))

        assert all(family in str(error.value) for family in SUPPORTED_FAMILIES), pattern

    with pytest.raises(InvalidTypeError, match="Product"):
        leaf_pvalues(Product(build_case("Normal").leaf), torch.zeros((2, 2), dtype=torch.float64))


def test_low_rank_parameters_raise_shape_error():
    def flat(*values: float) -> Tensor:
        return torch.tensor(values, dtype=torch.float64)

    leaves = {
        # The output shape check: a family without a lookup table.
        "Normal": Normal(Scope([0, 1]), loc=flat(0.0, 10.0), scale=flat(1.0, 1.0)),
        "Binomial": Binomial(Scope([0, 1]), total_count=flat(5.0, 12.0), probs=flat(0.3, 0.4)),
        "Categorical": Categorical(Scope([0]), probs=flat(0.5, 0.2, 0.2, 0.1).reshape(1, 4)),
        "Histogram": Histogram(
            Scope([0]), bin_edges=torch.tensor([0.0, 1.0]), logits=flat(0.0).reshape(1, 1)
        ),
        "Hypergeometric": Hypergeometric(
            Scope([0, 1]), K=flat(7.0, 7.0), N=flat(10.0, 10.0), n=flat(5.0, 5.0)
        ),
    }
    for name, leaf in leaves.items():
        x = torch.zeros((3, leaf.out_shape.features), dtype=torch.float64)

        with pytest.raises(ShapeError, match=rf"{name}.*\(features, channels, repetitions\)"):
            leaf_pvalues(leaf, x)


def test_invalid_arguments_raise():
    case = build_case("Poisson")
    x = case.x
    uniforms = seeded_uniforms(tuple(x.shape))
    bad_uniforms = uniforms.clone()
    bad_uniforms[0, 0] = 1.0
    cases = [
        (InvalidParameterError, "side", {"side": "upper"}),
        (InvalidParameterError, "discrete_mode", {"discrete_mode": "mid-p"}),
        (InvalidTypeError, "x must be", {"x": [[0.5, 1.0]]}),
        (InvalidTypeError, "x must be", {"x": torch.zeros(1, 2, dtype=torch.complex64)}),
        (ShapeError, r"\(N, 2\)", {"x": torch.zeros(3, dtype=torch.float64)}),
        (ShapeError, r"\(N, 2\)", {"x": torch.zeros((3, 3), dtype=torch.float64)}),
        (InvalidParameterError, "NaN", {"x": torch.tensor([[0.0, math.nan]], dtype=torch.float64)}),
        (InvalidParameterCombinationError, "uniforms", {"discrete_mode": "randomized"}),
        (InvalidParameterCombinationError, "uniforms", {"discrete_mode": "midp", "uniforms": uniforms}),
        (ShapeError, "uniforms", {"discrete_mode": "randomized", "uniforms": uniforms[:, :1]}),
        (InvalidParameterError, r"\[0, 1\)", {"discrete_mode": "randomized", "uniforms": bad_uniforms}),
    ]
    failures: list[str] = []
    for error, pattern, arguments in cases:
        arguments = {"x": x, **arguments}
        with collect_failures(failures, f"{error.__name__}-{pattern}"):
            with pytest.raises(error, match=pattern):
                leaf_pvalues(case.leaf, **arguments)
    assert_no_failures(failures)


def test_leaf_pvalues_do_not_depend_on_the_default_device():
    # A tensor that the implementation creates without an explicit device lands on the default device.
    # With the default set to "meta", combining it with CPU operands raises.
    cases = [build_case(family, device="cpu") for family in SUPPORTED_FAMILIES]
    expected = [leaf_pvalues(case.leaf, case.x) for case in cases]
    previous = torch.tensor(0.0).device
    actual = []
    torch.set_default_device("meta")
    try:
        for case in cases:
            uniforms = seeded_uniforms(tuple(case.x.shape))
            actual.append([all_pvalues(case.leaf, case.x, mode, uniforms) for mode in MODES])
    finally:
        torch.set_default_device(previous)

    for case, case_actual, case_expected in zip(cases, actual, expected):
        for pvalues in case_actual:
            assert pvalues.device.type == "cpu"
            assert tuple(pvalues.shape[2:]) == tuple(case.leaf.out_shape)
        assert_pvalues_close(case_actual[0][2], case_expected, rtol=0.0)
