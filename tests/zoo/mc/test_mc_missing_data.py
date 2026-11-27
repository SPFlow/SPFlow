"""Tests of the missing-data semantics of the membership pass.

NaN marks a missing value and the pass uses marginal semantics. A node is missing if and only if every
variable of its scope is missing in the row. A product node merges its observed children only, with
their number as ``k``, and is missing itself if it has none. A sum node is missing or merges all its
children. A missing root gives exactly 1.

The reference fixture cannot check this: its rows with a fully missing inner node follow the semantics
of the research code (see ``test_mc_circuit_fixture.py``). Three oracles that do not depend on each
other take its place:

(a) Structural marginalization. The p-value of a row with missing values equals the p-value of the
    row under the circuit from which the core has removed the missing variables.
(b) Literals that can be checked by hand. A Uniform(0, 1) leaf with ``side="left"`` has the p-value
    ``x``, so the result of every rule on a small circuit is a short calculation. For a RAT-SPN, whose
    layers the core cannot marginalize, a row with one observed variable has a closed form too.
(c) Properties: a row without any observed value, a missing leaf as the root, infinite values (they are
    observed: NaN is the only marker), independence of the rows, sums that are not smooth and the
    number of data columns.

A comparison of two p-values that a clip has set to 1 proves little. The comparisons of (a) and of the
row properties in (c) therefore also count the values strictly between 0 and 1, see ``MIN_INFORMATIVE``.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import pytest
import torch
from torch import Tensor

from spflow.exceptions import ShapeError, StructureError
from spflow.meta.data.scope import Scope
from spflow.modules.leaves.bernoulli import Bernoulli
from spflow.modules.leaves.categorical import Categorical
from spflow.modules.leaves.laplace import Laplace
from spflow.modules.leaves.normal import Normal
from spflow.modules.leaves.poisson import Poisson
from spflow.modules.leaves.uniform import Uniform
from spflow.modules.module import Module
from spflow.modules.ops.cat import Cat
from spflow.modules.ops.split import SplitMode
from spflow.modules.products.product import Product
from spflow.modules.rat.factorize import Factorize
from spflow.modules.sums.elementwise_sum import ElementwiseSum
from spflow.modules.sums.repetition_mixing_layer import RepetitionMixingLayer
from spflow.modules.sums.sum import Sum
from spflow.zoo.mc.config import MembershipTestConfig
from spflow.zoo.mc.inference import membership_pvalues
from spflow.zoo.mc.leaves import leaf_pvalues
from spflow.zoo.rat.rat_spn import RatSPN
from tests.zoo.mc.mc_test_utils import (
    PRODUCT_RULE_KEYS,
    SUM_RULE_KEYS,
    assert_pvalues_close,
    build_fixture_circuit,
    default_dtype,
    load_fixture,
    nan_tensor,
    product_rule,
    reference_normal_pvalue,
    sum_rule,
)

pytestmark = [pytest.mark.integration_style, pytest.mark.numerical]

NAN = float("nan")
SIDES = ("both", "left", "right")
RULE_PAIRS = tuple((sum_key, product_key) for sum_key in SUM_RULE_KEYS for product_key in PRODUCT_RULE_KEYS)
# The test circuits "fixture", "layered" and "discrete" have four variables each.
NUM_VARIABLES = 4
# Stands in the columns of marginalized variables. A circuit that read one of them would give a p-value
# near 0, so the comparison also shows that a marginalized circuit does not look at these columns.
FILLER = 777.0

# A root p-value that the clip of a node has set to 1 says little about the nodes below: a comparison of
# two such values passes for a wrong pass too. The arithmetic-mean sum rules clip most rows near the
# centre of a circuit, and a one-sided test clips every row that does not lie on its side. The row sets
# of the continuous circuits therefore end with NUM_TAIL_ROWS rows in a tail of every leaf, two in the
# left tails followed by two in the right tails. With a test of its side or of both sides, such a row
# has a root p-value below 0.85 for every rule pair, whatever is missing.
NUM_TAIL_ROWS = 4
# Smallest accepted number of values strictly between 0 and 1 in one comparison of oracle (a): the two
# tail rows of the test side.
MIN_INFORMATIVE = 2

LAYERED_ROWS = [
    [0.31, -1.42, 0.85, 2.10],
    [-2.25, 0.47, -0.36, -1.18],
    [4.50, -3.70, -2.60, 5.20],
    [-0.08, -0.91, 1.44, -3.30],
    [-2.60, -3.10, -2.20, -3.40],
    [-3.30, -4.00, -1.80, -2.60],
    [3.00, 4.40, 3.40, 4.60],
    [2.40, 5.30, 2.90, 5.50],
]
# Follow the nine complete rows of the fixture, none of which lies on one side of every leaf.
FIXTURE_TAIL_ROWS = [
    [-2.40, -3.90, -2.10, -3.60],
    [-1.50, -2.80, -1.30, -2.90],
    [3.10, 4.60, 3.80, 3.30],
    [4.40, 3.20, 4.90, 5.40],
]
DISCRETE_ROWS = [
    [0.0, 3.0, 1.0, 2.0],
    [2.0, 2.0, 0.0, 0.0],
    [5.0, 0.0, 1.0, 1.0],
    [1.0, 7.0, 0.0, 2.0],
    [3.0, 1.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
]
WIDE_ROWS = [
    [0.20, -0.70, 1.30, 0.05, -1.90, 0.60],
    [-1.10, 0.90, -0.40, 2.20, 0.30, -0.80],
    [2.60, 0.10, 0.75, -1.35, 1.10, 3.10],
    [-2.60, -2.20, -2.90, -2.40, -3.10, -2.00],
    [-1.90, -2.80, -1.70, -3.30, -2.20, -2.70],
    [2.30, 2.90, 2.10, 3.40, 2.60, 3.80],
    [3.10, 2.00, 3.60, 2.50, 4.20, 2.80],
]
# Three sets of each size from 1 to 5 out of six variables.
WIDE_MISSING_SETS = [
    (0,),
    (3,),
    (5,),
    (0, 1),
    (2, 5),
    (3, 4),
    (0, 2, 4),
    (1, 3, 5),
    (0, 1, 2),
    (0, 1, 2, 3),
    (1, 2, 4, 5),
    (0, 3, 4, 5),
    (0, 1, 2, 3, 4),
    (1, 2, 3, 4, 5),
    (0, 1, 3, 4, 5),
]


def make_config(
    sum_key: str, product_key: str, side: str = "both", discrete_mode: str = "exact"
) -> MembershipTestConfig:
    """Return a configuration from the fixture keys of its two rules."""
    return MembershipTestConfig(
        sum_rule=sum_rule(sum_key),
        product_rule=product_rule(product_key),
        side=side,
        discrete_mode=discrete_mode,
    )


def grid(low: float, high: float, *shape: int) -> Tensor:
    """Return distinct ``float64`` values in ``[low, high]``, one per entry of a parameter tensor."""
    return torch.linspace(low, high, math.prod(shape), dtype=torch.float64).reshape(shape)


def build_layered_circuit() -> Module:
    """Build a circuit over four variables from layers with several channels.

    The root is a Sum over a Product with three inputs: a Sum over a Product over an ElementwiseSum
    (variables 0 and 1), a Cat of two leaves along the channels (variable 2) and a Sum over a leaf
    (variable 3). The inner Product and the Sum above it lose their whole scope if the variables 0
    and 1 are missing.
    """
    with default_dtype(torch.float64):
        mixed = ElementwiseSum(
            inputs=[
                Normal(scope=Scope([0, 1]), loc=grid(-1.0, 1.0, 2, 2, 1), scale=grid(0.7, 1.6, 2, 2, 1)),
                # One channel only: it is mixed with every channel of the other input.
                Laplace(scope=Scope([0, 1]), loc=grid(-0.5, 0.8, 2, 1, 1), scale=grid(0.6, 1.2, 2, 1, 1)),
            ],
            weights=torch.softmax(grid(-1.0, 1.0, 2, 2, 2, 2, 1), dim=3),
        )
        pair = Sum(inputs=Product(inputs=mixed), weights=torch.softmax(grid(-1.0, 2.0, 1, 4, 2, 1), dim=1))
        single = Cat(
            inputs=[
                Normal(scope=Scope([2]), loc=grid(0.2, 0.2, 1, 1, 1), scale=grid(1.1, 1.1, 1, 1, 1)),
                Laplace(scope=Scope([2]), loc=grid(0.5, 0.5, 1, 1, 1), scale=grid(0.9, 0.9, 1, 1, 1)),
            ],
            dim=2,
        )
        last = Sum(
            inputs=Normal(scope=Scope([3]), loc=grid(-1.0, 1.5, 1, 3, 1), scale=grid(0.8, 1.4, 1, 3, 1)),
            weights=torch.softmax(grid(-0.7, 1.1, 1, 3, 2, 1), dim=1),
        )
        return Sum(
            inputs=Product(inputs=[pair, single, last]),
            weights=torch.tensor([0.35, 0.65], dtype=torch.float64),
        )


def build_discrete_circuit() -> Module:
    """Build a Sum over a Product of Poisson (variables 0 and 1), Bernoulli (2) and Categorical (3) leaves.

    The Poisson leaf has two features under a Product of its own, and every leaf has two channels.
    """
    counts = Poisson(scope=Scope([0, 1]), rate=grid(0.8, 4.0, 2, 2, 1))
    flag = Bernoulli(scope=Scope([2]), probs=grid(0.3, 0.6, 1, 2, 1))
    label = Categorical(
        scope=Scope([3]),
        probs=torch.tensor([[0.2, 0.5, 0.3], [0.6, 0.1, 0.3]], dtype=torch.float64).reshape(1, 2, 1, 3),
    )
    return Sum(
        inputs=Product(inputs=[Product(inputs=counts), flag, label]),
        weights=torch.tensor([0.4, 0.6], dtype=torch.float64),
    )


def count_informative(pvalues: Tensor) -> int:
    """Return how many p-values lie strictly between 0 and 1, where no clip hides the nodes below."""
    return int(((pvalues > 0.0) & (pvalues < 1.0)).sum())


def model_and_rows(name: str) -> tuple[Module, Tensor]:
    """Build one of the test circuits over four variables together with complete rows for it.

    The rows of the circuits "fixture" and "layered" end with the ``NUM_TAIL_ROWS`` tail rows.
    """
    if name == "fixture":
        rows = nan_tensor(load_fixture()["circuit"]["x"][:9])
        return build_fixture_circuit(), torch.cat([rows, torch.tensor(FIXTURE_TAIL_ROWS, dtype=rows.dtype)])
    if name == "layered":
        return build_layered_circuit(), torch.tensor(LAYERED_ROWS, dtype=torch.float64)
    if name == "discrete":
        return build_discrete_circuit(), torch.tensor(DISCRETE_ROWS, dtype=torch.float64)
    raise KeyError(name)


def proper_missing_sets(num_variables: int) -> list[tuple[int, ...]]:
    """Return every non-empty set of variables that leaves at least one variable observed."""
    return [
        missing
        for size in range(1, num_variables)
        for missing in itertools.combinations(range(num_variables), size)
    ]


def with_columns(x: Tensor, columns: Sequence[int], value: float) -> Tensor:
    """Return a copy of ``x`` in which the given columns hold ``value``."""
    out = x.clone()
    out[:, list(columns)] = value
    return out


def mixed_rows(x: Tensor) -> Tensor:
    """Return 16 rows, one per missing pattern of four variables, with the values of the rows of ``x``.

    Row ``i`` has the pattern of the binary digits of ``i`` (variable 3 is the lowest digit): row 0 is
    complete and row 15 has no observed value.
    """
    rows = []
    for index, pattern in enumerate(itertools.product([False, True], repeat=NUM_VARIABLES)):
        row = x[index % x.shape[0]].clone()
        row[torch.tensor(pattern, dtype=torch.bool)] = NAN
        rows.append(row)
    return torch.stack(rows)


def uniform_leaf(variable: int, high: float = 1.0) -> Uniform:
    """Return a Uniform(0, high) leaf; its left p-value is ``x / high``, so ``x`` itself for ``high = 1``."""
    return Uniform(
        scope=Scope([variable]),
        low=torch.zeros((1, 1, 1), dtype=torch.float64),
        high=torch.full((1, 1, 1), high, dtype=torch.float64),
    )


def build_nested_product() -> Module:
    """Build ``Product[Product[U0, U1], U2, U3]`` from Uniform(0, 1) leaves."""
    return Product(
        inputs=[Product(inputs=[uniform_leaf(0), uniform_leaf(1)]), uniform_leaf(2), uniform_leaf(3)]
    )


def build_nested_sum() -> Module:
    """Build ``Product[Sum[Product[U0, U1], Product[V0, V1]], U2, U3]``.

    ``U`` is Uniform(0, 1) and ``V`` is Uniform(0, 2), whose left p-value is ``x / 2``. The weights of the
    sum are 0.36 and 0.64, with the square roots 0.6 and 0.8.
    """
    inner = Sum(
        inputs=[
            Product(inputs=[uniform_leaf(0), uniform_leaf(1)]),
            Product(inputs=[uniform_leaf(0, 2.0), uniform_leaf(1, 2.0)]),
        ],
        weights=torch.tensor([0.36, 0.64], dtype=torch.float64),
    )
    return Product(inputs=[inner, uniform_leaf(2), uniform_leaf(3)])


def fisher_of_two(first: float, second: float) -> float:
    """Fisher's rule for two p-values: the upper tail ``exp(-t) (1 + t)`` of chi-square with 4 d.o.f."""
    product = first * second
    return product * (1.0 - math.log(product))


# Root p-value of ``Product[inner, U2, U3]`` for x = (nan, nan, 0.2, 0.3) and side "left". The inner node
# is missing, so the root merges k = 2 children, 0.2 and 0.3. In the semantics of the research code the
# inner node would be a third child with the p-value 1: Bonferroni 0.6, Simes 0.45, maxP 1.
INNER_NODE_MISSING = {
    "Fisher": 0.2288046430056022,  # 0.06 (1 - ln 0.06)
    "Bonferroni": 0.4,  # 2 * 0.2
    "Simes": 0.3,  # min(2 * 0.2, 0.3)
    "HMean": 0.48,  # a_2 * 2 / (1 / 0.2 + 1 / 0.3) with a_2 = 2
    "HMean_star": 0.4,  # Bonferroni for k = 2
    "HMean_grid": 0.45,  # min(3 * 0.2, 1.5 * 0.3)
    "maxP": 0.3,
}

# Root p-value of ``Product[Product[U0, U1], U2, U3]`` for x = (0.1, 0.4, nan, 0.16) and side "left": the
# inner product merges 0.1 and 0.4, the root merges the result with 0.16 only (k = 2, not 3).
LEAF_UNDER_ROOT_MISSING = {
    "Fisher": fisher_of_two(fisher_of_two(0.1, 0.4), 0.16),
    "Bonferroni": 0.32,  # inner 2 * 0.1 = 0.2; root 2 * 0.16
    "Simes": 0.2,  # inner min(2 * 0.1, 0.4) = 0.2; root min(2 * 0.16, 0.2)
    "HMean": 32.0 / 75.0,  # inner 4 / (10 + 2.5) = 0.32; root 4 / (3.125 + 6.25)
    "HMean_star": 0.32,  # Bonferroni for k = 2 at both nodes
    "HMean_grid": 0.45,  # inner min(3 * 0.1, 1.5 * 0.4) = 0.3; root min(3 * 0.16, 1.5 * 0.3)
    "maxP": 0.4,
}

# Root p-value of the circuit of ``build_nested_sum`` for x = (nan, 0.37, nan, nan) and side "left". Both
# inner products pass their only observed leaf on, 0.37 and 0.37 / 2 = 0.185, and the root product passes
# the sum on. The sum node in between still merges its two children.
ONE_VARIABLE_UNDER_SUM = {
    "AM_k": 0.5032,  # 2 * (0.36 * 0.37 + 0.64 * 0.185)
    "AM_sqrtW": 0.518,  # (0.6 + 0.8) * (0.6 * 0.37 + 0.8 * 0.185)
    "maxP": 0.37,
}


# ----------------------------------------------------------------------------------------------------------
# (a) Structural marginalization
# ----------------------------------------------------------------------------------------------------------


def side_and_prune(turn: int) -> tuple[str, bool]:
    """Return one of the six combinations of a test side and the ``prune`` flag of ``marginalize``.

    Three consecutive turns give the three sides and both values of ``prune``.
    """
    return SIDES[turn % len(SIDES)], turn % 2 == 0


@pytest.mark.parametrize("name", ["fixture", "layered"])
def test_nan_equals_structural_marginalization(name: str):
    model, x = model_and_rows(name)
    missing_sets = proper_missing_sets(NUM_VARIABLES)
    marginalized = {
        (missing, prune): model.marginalize(list(missing), prune=prune)
        for missing in missing_sets
        for prune in (True, False)
    }
    for (missing, _), circuit in marginalized.items():
        assert set(circuit.scope.query) == set(range(NUM_VARIABLES)) - set(missing)
    # All missing sets in one batch: one call of the pass per configuration.
    x_nan = torch.cat([with_columns(x, missing, NAN) for missing in missing_sets])

    for pair_index, (sum_key, product_key) in enumerate(RULE_PAIRS):
        actual = {
            side: membership_pvalues(model, x_nan, make_config(sum_key, product_key, side)).reshape(
                len(missing_sets), x.shape[0]
            )
            for side in SIDES
        }
        for set_index, missing in enumerate(missing_sets):
            # Every missing set meets every rule pair. The side and the prune flag take turns, because
            # the full product of the four factors needs six times as many calls of the pass. The turns
            # are laid out so that every rule pair meets all six combinations, and so does every missing
            # set with every sum rule; with every product rule it meets every side and both values of
            # prune.
            side, prune = side_and_prune(pair_index + set_index)
            expected = membership_pvalues(
                marginalized[missing, prune],
                with_columns(x, missing, FILLER),
                make_config(sum_key, product_key, side),
            )
            try:
                assert_pvalues_close(actual[side][set_index], expected, rtol=1e-12)
                assert count_informative(expected) >= MIN_INFORMATIVE, "too few informative rows"
            except AssertionError as error:
                raise AssertionError(
                    f"missing={missing}, prune={prune}, {side}, {sum_key}, {product_key}: {error}"
                ) from error


def test_nan_equals_structural_marginalization_of_a_wide_product():
    # One product node with six children. In the batch the rows have one to five observed children, so
    # that a rule needs the constants of five values of k side by side; a marginalized circuit has the
    # same k in every row.
    leaf = Normal(scope=Scope(list(range(6))), loc=grid(-1.0, 1.0, 6, 2, 1), scale=grid(0.7, 1.5, 6, 2, 1))
    model = Sum(inputs=Product(inputs=leaf), weights=torch.tensor([0.45, 0.55], dtype=torch.float64))
    x = torch.tensor(WIDE_ROWS, dtype=torch.float64)
    x_nan = torch.cat([with_columns(x, missing, NAN) for missing in WIDE_MISSING_SETS])

    for rule_index, product_key in enumerate(PRODUCT_RULE_KEYS):
        sum_key = SUM_RULE_KEYS[rule_index % len(SUM_RULE_KEYS)]
        actual = {
            side: membership_pvalues(model, x_nan, make_config(sum_key, product_key, side)).reshape(
                len(WIDE_MISSING_SETS), x.shape[0]
            )
            for side in SIDES
        }
        for set_index, missing in enumerate(WIDE_MISSING_SETS):
            side, prune = side_and_prune(rule_index + set_index)
            expected = membership_pvalues(
                model.marginalize(list(missing), prune=prune),
                with_columns(x, missing, FILLER),
                make_config(sum_key, product_key, side),
            )
            try:
                assert_pvalues_close(actual[side][set_index], expected, rtol=1e-12)
                assert count_informative(expected) >= MIN_INFORMATIVE, "too few informative rows"
            except AssertionError as error:
                raise AssertionError(
                    f"missing={missing}, prune={prune}, {side}, {product_key}: {error}"
                ) from error


def test_nan_equals_structural_marginalization_in_randomized_mode():
    model, x = model_and_rows("discrete")
    seed = 20261126

    for set_index, missing in enumerate(proper_missing_sets(NUM_VARIABLES)):
        # Three configurations per missing set, which together use every sum rule and every side; the
        # product rules and the prune flag take turns.
        for offset in range(3):
            turn = set_index + offset
            sum_key = SUM_RULE_KEYS[(set_index + 2 * offset) % len(SUM_RULE_KEYS)]
            product_key = PRODUCT_RULE_KEYS[turn % len(PRODUCT_RULE_KEYS)]
            side, prune = side_and_prune(turn)
            config = make_config(sum_key, product_key, side, "randomized")

            actual = membership_pvalues(model, with_columns(x, missing, NAN), config, seed=seed)
            # The random numbers belong to the cells of the data, not to the leaves: the same seed gives a
            # leaf the same numbers in both circuits, although the smaller one has fewer leaf nodes.
            expected = membership_pvalues(
                model.marginalize(list(missing), prune=prune),
                with_columns(x, missing, FILLER),
                config,
                seed=seed,
            )
            try:
                assert_pvalues_close(actual, expected, rtol=1e-12)
                # The counts of the discrete rows have no tail rows; one value below the clip is enough.
                assert count_informative(expected) >= 1, "no informative row"
            except AssertionError as error:
                raise AssertionError(
                    f"missing={missing}, prune={prune}, {side}, {sum_key}, {product_key}: {error}"
                ) from error


def test_randomized_mode_of_the_discrete_circuit_depends_on_the_seed():
    # Guard of the test above: it would hold trivially if the random numbers had no effect.
    model, x = model_and_rows("discrete")
    config = make_config("AM_k", "Simes", "both", "randomized")

    first = membership_pvalues(model, x, config, seed=20261126)
    second = membership_pvalues(model, x, config, seed=20261127)

    assert not torch.equal(first, second)
    assert not torch.equal(first, membership_pvalues(model, x, make_config("AM_k", "Simes")))


def test_randomized_numbers_belong_to_the_data_columns_and_restart_in_every_call():
    # The layout that the comparison with the marginalized circuit relies on, and what it means for a
    # caller: the numbers are drawn row by row with one number per data column, also for a column outside
    # the scope of the model, and every call with the same seed draws the same numbers again.
    # Bernoulli(0.3) with side "right" at x = 1: the p-value is P(X > 1) + u P(X = 1) = 0.3 u.
    leaf = Bernoulli(scope=Scope([0]), probs=torch.full((1, 1, 1), 0.3, dtype=torch.float64))
    config = make_config("maxP", "maxP", "right", "randomized")
    seed = 11
    generator = torch.Generator(device="cpu").manual_seed(seed)
    draws = torch.rand(6, generator=generator, dtype=torch.float64, device="cpu")
    one_column = torch.ones((3, 1), dtype=torch.float64)
    two_columns = torch.cat([one_column, torch.full((3, 1), 5.0, dtype=torch.float64)], dim=1)

    assert_pvalues_close(membership_pvalues(leaf, one_column, config, seed=seed), 0.3 * draws[:3], rtol=1e-12)
    # The unused second column takes every second number: only the first row keeps its p-value.
    assert_pvalues_close(
        membership_pvalues(leaf, two_columns, config, seed=seed), 0.3 * draws[0::2], rtol=1e-12
    )
    # The last two rows in a call of their own get the numbers of the first two rows.
    assert_pvalues_close(
        membership_pvalues(leaf, one_column[1:], config, seed=seed), 0.3 * draws[:2], rtol=1e-12
    )


# ----------------------------------------------------------------------------------------------------------
# (b) Literals that can be checked by hand
# ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("product_key", PRODUCT_RULE_KEYS)
def test_fully_missing_inner_product_is_dropped_from_k(product_key: str):
    x = torch.tensor([[NAN, NAN, 0.2, 0.3]], dtype=torch.float64)

    pvalues = membership_pvalues(build_nested_product(), x, make_config("maxP", product_key, "left"))

    assert_pvalues_close(pvalues, [INNER_NODE_MISSING[product_key]], rtol=1e-12)


@pytest.mark.parametrize("product_key", PRODUCT_RULE_KEYS)
def test_fully_missing_inner_sum_is_dropped_from_k(product_key: str):
    model = build_nested_sum()
    x = torch.tensor([[NAN, NAN, 0.2, 0.3]], dtype=torch.float64)

    # The sum node is missing, so the result does not depend on the sum rule.
    for sum_key in SUM_RULE_KEYS:
        pvalues = membership_pvalues(model, x, make_config(sum_key, product_key, "left"))
        assert_pvalues_close(pvalues, [INNER_NODE_MISSING[product_key]], rtol=1e-12)


@pytest.mark.parametrize("product_key", PRODUCT_RULE_KEYS)
def test_missing_leaf_under_root_product_is_dropped_from_k(product_key: str):
    x = torch.tensor([[0.1, 0.4, NAN, 0.16]], dtype=torch.float64)

    pvalues = membership_pvalues(build_nested_product(), x, make_config("maxP", product_key, "left"))

    assert_pvalues_close(pvalues, [LEAF_UNDER_ROOT_MISSING[product_key]], rtol=1e-12)


@pytest.mark.parametrize("product_key", PRODUCT_RULE_KEYS)
def test_single_observed_variable_passes_unchanged_through_every_product(product_key: str):
    leaves = [uniform_leaf(variable) for variable in range(NUM_VARIABLES)]
    model = Product(inputs=[Product(inputs=leaves[:2]), leaves[2], leaves[3]])
    values = [0.11, 0.37, 0.52, 0.93]
    # Row i observes the variable i only.
    x = torch.full((NUM_VARIABLES, NUM_VARIABLES), NAN, dtype=torch.float64)
    for variable, value in enumerate(values):
        x[variable, variable] = value

    pvalues = membership_pvalues(model, x, make_config("maxP", product_key, "left"))

    assert_pvalues_close(pvalues, values, rtol=1e-12)
    # A product node with one observed child is the identity, so the p-value of the leaf arrives bit for
    # bit at the root.
    for variable, leaf in enumerate(leaves):
        leaf_pvalue = leaf_pvalues(leaf, x[variable : variable + 1, [variable]], side="left")
        assert torch.equal(pvalues[variable], leaf_pvalue.reshape(()))


@pytest.mark.parametrize("sum_key", SUM_RULE_KEYS)
def test_single_observed_variable_is_still_merged_by_the_sum_rule(sum_key: str):
    model = build_nested_sum()
    x = torch.tensor([[NAN, 0.37, NAN, NAN]], dtype=torch.float64)

    for product_key in PRODUCT_RULE_KEYS:
        pvalues = membership_pvalues(model, x, make_config(sum_key, product_key, "left"))
        assert_pvalues_close(pvalues, [ONE_VARIABLE_UNDER_SUM[sum_key]], rtol=1e-12)


@pytest.mark.parametrize(
    ("num_variables", "outer_product", "interleaved"),
    [(6, False, True), (7, True, False)],
    ids=["elementwise-interleaved", "outer-consecutive"],
)
def test_single_observed_variable_in_rat_spn_gives_largest_pvalue_of_its_leaf_nodes(
    num_variables: int, outer_product: bool, interleaved: bool
):
    # The core cannot marginalize the layers of a RAT-SPN, so oracle (a) does not reach them. This
    # literal does: if a row observes one variable, every product node on the way to the root has one
    # observed child and passes it on, and with the sum rule maxP every sum node returns the largest
    # of its children. The root then holds the largest p-value among the leaf nodes of the variable,
    # whatever the product rule and the random groups of the variables are.
    channels, repetitions = 4, 3
    loc = grid(-1.0, 1.0, num_variables, channels, repetitions)
    scale = grid(0.6, 1.8, num_variables, channels, repetitions)
    with default_dtype(torch.float64):
        model = RatSPN(
            leaf_modules=[Normal(scope=Scope(list(range(num_variables))), loc=loc, scale=scale)],
            n_root_nodes=1,
            n_region_nodes=2,
            num_repetitions=repetitions,
            depth=2,
            outer_product=outer_product,
            **({"split_mode": SplitMode.interleaved(num_splits=2)} if interleaved else {}),
        )
    values = [0.3 * variable - 0.5 for variable in range(num_variables)]
    # Row i observes the variable i only; the last row observes nothing.
    x = torch.full((num_variables + 1, num_variables), NAN, dtype=torch.float64)
    for variable, value in enumerate(values):
        x[variable, variable] = value
    parameters = list(zip(loc.reshape(num_variables, -1).tolist(), scale.reshape(num_variables, -1).tolist()))

    for index, product_key in enumerate(PRODUCT_RULE_KEYS):
        side = SIDES[index % len(SIDES)]
        expected = [
            max(reference_normal_pvalue(value, mean, stdev, side) for mean, stdev in zip(means, stdevs))
            for value, (means, stdevs) in zip(values, parameters)
        ]

        pvalues = membership_pvalues(model, x, make_config("maxP", product_key, side))

        assert_pvalues_close(pvalues[:-1], expected, rtol=1e-12)
        assert pvalues[-1].item() == 1.0


# ----------------------------------------------------------------------------------------------------------
# (c) Further properties
# ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["fixture", "layered", "discrete"])
def test_row_without_observed_value_gives_exactly_one(name: str):
    model, x = model_and_rows(name)
    empty = torch.full((1, NUM_VARIABLES), NAN, dtype=torch.float64)
    # Rows without any observed value between complete rows.
    data = torch.cat([x[:2], empty, empty, x[2:4], empty])
    empty_rows = [2, 3, 6]
    modes = ("exact", "randomized") if name == "discrete" else ("exact",)

    # Nothing is left of the circuit, so there is nothing to test: the p-value is 1.
    assert model.marginalize(list(range(NUM_VARIABLES)), prune=True) is None
    assert model.marginalize(list(range(NUM_VARIABLES)), prune=False) is None
    for index, (sum_key, product_key) in enumerate(RULE_PAIRS):
        for mode in modes:
            config = make_config(sum_key, product_key, SIDES[index % len(SIDES)], mode)
            pvalues = membership_pvalues(model, data, config, seed=3)
            assert torch.equal(pvalues[empty_rows], torch.ones_like(pvalues[empty_rows])), (
                sum_key,
                product_key,
            )


@pytest.mark.parametrize("root_is_cat", [False, True], ids=["leaf", "cat-of-leaf"])
def test_missing_root_leaf_gives_exactly_one(root_is_cat: bool):
    # Above, a sum node or a product node is the root. Here no inner node stands between the missing leaf
    # and the result, so the 1 must come from the leaf itself.
    leaf = uniform_leaf(0)
    model = Cat(inputs=[leaf], dim=1) if root_is_cat else leaf
    x = torch.tensor([[NAN], [0.3]], dtype=torch.float64)

    pvalues = membership_pvalues(model, x, make_config("maxP", "Bonferroni", "left"))

    assert pvalues[0].item() == 1.0
    assert_pvalues_close(pvalues[1:], [0.3], rtol=1e-12)


@pytest.mark.parametrize(
    ("value", "expected"), [(math.inf, 0.4), (-math.inf, 2e-300)], ids=["plus-inf", "minus-inf"]
)
def test_infinite_value_is_observed_not_missing(value: float, expected: float):
    # NaN is the only marker of a missing value. With side "left" a Uniform(0, 1) leaf gives p(+inf) = 1
    # and p(-inf) = 1e-300, the smallest p-value of a leaf, and Bonferroni merges k = 2 children with
    # 0.2. A pass that took the infinite value for a missing one would return 0.2, as in the second row.
    model = Product(inputs=[uniform_leaf(0), uniform_leaf(1)])
    x = torch.tensor([[value, 0.2], [NAN, 0.2]], dtype=torch.float64)

    pvalues = membership_pvalues(model, x, make_config("maxP", "Bonferroni", "left"))

    assert_pvalues_close(pvalues, [expected, 0.2], rtol=1e-12)


@pytest.mark.parametrize("name", ["fixture", "layered"])
def test_rows_are_independent(name: str):
    model, x = model_and_rows(name)
    # Rows that observe 4, 3, 2, 2, 3, 2, 1 and 0 variables: in the batch the number of observed children of
    # a product node differs from row to row, and the rules look their constants up per row. The values
    # are those of the tail rows: four rows lie in the left tail, three in the right one, and the last
    # row is empty. A one-sided test is informative for the rows of its side only.
    data = mixed_rows(x[-NUM_TAIL_ROWS:])[[0, 1, 3, 6, 8, 12, 14, 15]]

    for index, product_key in enumerate(PRODUCT_RULE_KEYS):
        config = make_config(
            SUM_RULE_KEYS[index % len(SUM_RULE_KEYS)], product_key, SIDES[index % len(SIDES)]
        )
        batch = membership_pvalues(model, data, config)
        alone = torch.cat(
            [membership_pvalues(model, data[row : row + 1], config) for row in range(data.shape[0])]
        )
        try:
            assert_pvalues_close(batch, alone, rtol=1e-12)
            assert count_informative(alone) >= 3, "too few informative rows"
        except AssertionError as error:
            raise AssertionError(f"{product_key}: {error}") from error


@pytest.mark.parametrize("name", ["fixture", "layered"])
def test_other_rows_do_not_influence_a_row(name: str):
    model, x = model_and_rows(name)
    # Six missing sets that take the whole scope of inner nodes: in both circuits a product node covers the
    # variables 0 and 1 only, in the layered circuit a sum node too, and in the fixture circuit a sum node
    # covers the variables 2 and 3 only. Each set gets a batch of its own with the four tail rows. In
    # such a batch every node is observed in all rows or in none, so no row can take anything from another.
    missing_sets = ((0, 1), (0, 1, 2), (0, 1, 3), (2, 3), (0, 2, 3), (1, 2, 3))
    batches = [with_columns(x[-NUM_TAIL_ROWS:], missing, NAN) for missing in missing_sets]
    kept = torch.cat(batches)
    # The same 24 rows in one batch, in turn with 24 rows that have other values and other patterns and
    # that observe every variable somewhere.
    data = mixed_rows(x)
    others = torch.cat([data[:12], -1.7 * data[:12].flip(0) + 0.3])
    mixed = torch.stack([others, kept], dim=1).reshape(-1, NUM_VARIABLES)
    positions = list(range(1, mixed.shape[0], 2))
    assert torch.equal(torch.isnan(mixed[positions]), torch.isnan(kept))
    assert bool((~torch.isnan(others)).any(0).all())

    for index, product_key in enumerate(PRODUCT_RULE_KEYS):
        config = make_config(
            SUM_RULE_KEYS[index % len(SUM_RULE_KEYS)], product_key, SIDES[index % len(SIDES)]
        )
        expected = torch.cat([membership_pvalues(model, batch, config) for batch in batches])
        actual = membership_pvalues(model, mixed, config)[positions]
        try:
            assert_pvalues_close(actual, expected, rtol=1e-12)
            # A one-sided test is informative for the tail rows of its side, which are half of the rows.
            assert count_informative(expected) >= kept.shape[0] // 2, "too few informative rows"
        except AssertionError as error:
            raise AssertionError(f"{product_key}: {error}") from error


@pytest.mark.parametrize("sum_key", SUM_RULE_KEYS)
def test_sum_over_inputs_with_differently_ordered_scopes_raises_for_partly_missing_rows(sum_key: str):
    # Feature 0 of the sum mixes variable 0 of the first input with variable 1 of the second one.
    first = Normal(scope=Scope([0, 1]), loc=grid(-1.0, 1.0, 2, 1, 1), scale=grid(1.0, 2.0, 2, 1, 1))
    second = Normal(scope=Scope([1, 0]), loc=grid(0.0, 1.0, 2, 1, 1), scale=grid(1.5, 2.5, 2, 1, 1))
    weights = torch.tensor([0.4, 0.6], dtype=torch.float64).reshape(1, 2, 1, 1).repeat(2, 1, 1, 1)
    model = Product(inputs=Sum(inputs=[first, second], weights=weights))
    config = make_config(sum_key, "Simes")
    harmless = torch.tensor([[0.3, -0.2], [NAN, NAN], [1.0, 2.0]], dtype=torch.float64)

    # Complete rows and rows without any value do not show that the sum is not smooth.
    pvalues = membership_pvalues(model, harmless, config)
    assert pvalues.shape == (3,)
    assert pvalues[1].item() == 1.0
    for row in ([NAN, 0.5], [0.5, NAN]):
        with pytest.raises(StructureError, match="smooth"):
            membership_pvalues(model, torch.tensor([row], dtype=torch.float64), config)
    with pytest.raises(StructureError, match="smooth"):
        membership_pvalues(
            model, torch.cat([harmless, torch.tensor([[NAN, 0.5]], dtype=torch.float64)]), config
        )


def test_mixture_over_differently_grouped_repetitions_raises_for_partly_missing_rows():
    with default_dtype(torch.float64):
        # Factorize draws its groups at random: take the first seed whose two repetitions differ.
        for seed in range(64):
            torch.manual_seed(seed)
            leaf = Normal(scope=Scope([0, 1, 2]), loc=grid(-1.0, 1.0, 3, 1, 2), scale=grid(1.0, 2.0, 3, 1, 2))
            factorize = Factorize(inputs=[leaf], depth=1, num_repetitions=2)
            groups = [
                [set(factorize.feature_to_scope[feature, repetition].query) for repetition in range(2)]
                for feature in range(2)
            ]
            if any(first != second for first, second in groups):
                break
        else:
            raise AssertionError("No seed gave two repetitions with different groups.")
        model = Product(inputs=RepetitionMixingLayer(inputs=factorize, out_channels=1, num_repetitions=2))
    config = make_config("AM_k", "Simes")
    complete = torch.tensor([[0.3, -0.2, 0.1]], dtype=torch.float64)

    def raises(data: Tensor) -> bool:
        try:
            membership_pvalues(model, data, config)
        except StructureError:
            return True
        return False

    assert not raises(complete)
    assert membership_pvalues(model, with_columns(complete, [0, 1, 2], NAN), config).item() == 1.0
    # A node of the mixing layer has one child per repetition. The two disagree if the missing variables
    # cover the group of one repetition, but not that of the other one.
    must_raise = {
        missing: any((first <= set(missing)) != (second <= set(missing)) for first, second in groups)
        for missing in proper_missing_sets(3)
    }
    assert any(must_raise.values())
    assert {missing: raises(with_columns(complete, missing, NAN)) for missing in must_raise} == must_raise


def test_data_columns_outside_the_scope_are_ignored():
    # The scope is {1, 3}: the columns 0 and 2 and every column from 4 on belong to no leaf.
    model = Product(inputs=[uniform_leaf(1), uniform_leaf(3)])
    config = make_config("maxP", "Bonferroni", "left")
    narrow = torch.tensor(
        [[9.0, 0.2, 9.0, 0.3], [9.0, NAN, 9.0, 0.45], [9.0, NAN, 9.0, NAN]], dtype=torch.float64
    )
    wide = torch.tensor(
        [
            [NAN, 0.2, -5.0, 0.3, NAN, 4.0],
            [1e30, NAN, NAN, 0.45, 2.0, NAN],
            [0.5, NAN, 0.5, NAN, 0.5, 0.5],
        ],
        dtype=torch.float64,
    )
    # 2 * min(0.2, 0.3); the only observed leaf; no observed variable of the scope.
    expected = [0.4, 0.45, 1.0]

    assert_pvalues_close(membership_pvalues(model, narrow, config), expected, rtol=1e-12)
    assert_pvalues_close(membership_pvalues(model, wide, config), expected, rtol=1e-12)
    assert membership_pvalues(model, wide, config)[2].item() == 1.0


@pytest.mark.parametrize("num_columns", [0, 1, 3])
def test_too_few_data_columns_raise_shape_error(num_columns: int):
    model = Product(inputs=[uniform_leaf(1), uniform_leaf(3)])
    data = torch.full((2, num_columns), 0.5, dtype=torch.float64)

    with pytest.raises(ShapeError, match="columns"):
        membership_pvalues(model, data, make_config("maxP", "Bonferroni", "left"))
