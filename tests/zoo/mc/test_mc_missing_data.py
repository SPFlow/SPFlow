"""Tests of the missing-data semantics of the membership pass.

NaN marks a missing value. A node is missing if every variable of its scope is missing in the row; a
product node merges its observed children only (their number is ``k``), a sum node is missing or merges
all its children, and a missing root gives exactly 1. Oracles: (a) structural marginalization of the
missing variables, (b) literals with Uniform(0, 1) leaves, whose left p-value is ``x``, and a closed
form for RAT-SPNs, (c) row properties. Comparisons also count the values strictly between 0 and 1,
since two p-values clipped to 1 prove little.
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
from spflow.modules.leaves import Bernoulli, Categorical, Laplace, Normal, Poisson, Uniform
from spflow.modules.module import Module
from spflow.modules.ops.cat import Cat
from spflow.modules.ops.split import SplitMode
from spflow.modules.products.product import Product
from spflow.modules.rat.factorize import Factorize
from spflow.modules.sums import ElementwiseSum, RepetitionMixingLayer, Sum
from spflow.zoo.mc.config import MembershipTestConfig
from spflow.zoo.mc.inference import membership_pvalues
from spflow.zoo.rat.rat_spn import RatSPN
from tests.zoo.mc.mc_test_utils import (
    PRODUCT_RULE_KEYS,
    SUM_RULE_KEYS,
    assert_no_failures,
    assert_pvalues_close,
    build_fixture_circuit,
    collect_failures,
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
NUM_VARIABLES = 4
# Fills marginalized columns: a circuit that read one would give a p-value near 0.
FILLER = 777.0
# The continuous row sets end with NUM_TAIL_ROWS rows, two in the left tails of every leaf and two in the
# right tails, so that a one-sided test keeps some root p-values below the clip at 1.
NUM_TAIL_ROWS = 4
TAIL_ROWS = [[-2.6, -3.9, -2.2, -3.6], [-3.3, -4.0, -1.8, -2.9], [3.1, 4.6, 3.8, 4.6], [4.4, 5.3, 4.9, 5.5]]
LAYERED_ROWS = [[0.3, -1.4, 0.8, 2.1], [-2.2, 0.5, -0.4, -1.2], [4.5, -3.7, -2.6, 5.2], [0, -1, 1.4, -3.3]]
DISCRETE_ROWS = [[0, 3, 1, 2], [2, 2, 0, 0], [5, 0, 1, 1], [1, 7, 0, 2], [3, 1, 1, 0], [0, 0, 0, 1]]
EMPTY_ROW = [[NAN] * NUM_VARIABLES]
CIRCUITS = ("fixture", "layered", "discrete")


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
    """Build ``Sum[Product[Sum[Product[ElementwiseSum]] (0, 1), Cat (2), Sum (3)]]`` with several channels."""
    with default_dtype(torch.float64):
        mixed = ElementwiseSum(
            inputs=[
                Normal(scope=Scope([0, 1]), loc=grid(-1.0, 1.0, 2, 2, 1), scale=grid(0.7, 1.6, 2, 2, 1)),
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
    """Build ``Sum[Product[Product[Poisson (0, 1)], Bernoulli (2), Categorical (3)]]`` with two channels."""
    counts = Poisson(scope=Scope([0, 1]), rate=grid(0.8, 4.0, 2, 2, 1))
    flag = Bernoulli(scope=Scope([2]), probs=grid(0.3, 0.6, 1, 2, 1))
    probs = torch.tensor([[0.2, 0.5, 0.3], [0.6, 0.1, 0.3]], dtype=torch.float64).reshape(1, 2, 1, 3)
    return Sum(
        inputs=Product(inputs=[Product(inputs=counts), flag, Categorical(scope=Scope([3]), probs=probs)]),
        weights=torch.tensor([0.4, 0.6], dtype=torch.float64),
    )


def model_and_rows(name: str) -> tuple[Module, Tensor]:
    """Return a test circuit over four variables and complete rows for it."""
    if name == "discrete":
        return build_discrete_circuit(), torch.tensor(DISCRETE_ROWS, dtype=torch.float64)
    if name == "fixture":
        model, rows = build_fixture_circuit(), nan_tensor(load_fixture()["circuit"]["x"][:9])
    else:
        model, rows = build_layered_circuit(), torch.tensor(LAYERED_ROWS, dtype=torch.float64)
    return model, torch.cat([rows, torch.tensor(TAIL_ROWS, dtype=rows.dtype)])


def count_informative(pvalues: Tensor) -> int:
    """Return how many p-values lie strictly between 0 and 1."""
    return int(((pvalues > 0.0) & (pvalues < 1.0)).sum())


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


def uniform_leaf(variable: int, high: float = 1.0) -> Uniform:
    """Return a Uniform(0, high) leaf, whose left p-value is ``x / high``."""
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
    """Build ``Product[Sum[Product[U0, U1], Product[V0, V1]], U2, U3]``; weights 0.36, 0.64, V ~ U(0, 2)."""
    inner = Sum(
        inputs=[
            Product(inputs=[uniform_leaf(0), uniform_leaf(1)]),
            Product(inputs=[uniform_leaf(0, 2.0), uniform_leaf(1, 2.0)]),
        ],
        weights=torch.tensor([0.36, 0.64], dtype=torch.float64),
    )
    return Product(inputs=[inner, uniform_leaf(2), uniform_leaf(3)])


# x = (nan, nan, 0.2, 0.3), side "left": the root merges k = 2 children, 0.2 and 0.3. The research code
# would count the missing inner node as a third child with p-value 1 (Bonferroni 0.6, Simes 0.45, maxP 1).
INNER_NODE_MISSING = {
    "Fisher": 0.2288046430056022,  # 0.06 (1 - ln 0.06)
    "Bonferroni": 0.4,
    "Simes": 0.3,  # min(2 * 0.2, 0.3)
    "HMean": 0.48,  # a_2 * 2 / (1 / 0.2 + 1 / 0.3) with a_2 = 2
    "HMean_star": 0.4,
    "HMean_grid": 0.45,  # min(3 * 0.2, 1.5 * 0.3)
    "maxP": 0.3,
}
# x = (0.1, 0.4, nan, 0.16), side "left": the inner product merges 0.1 and 0.4, the root that result with
# 0.16 (k = 2, not 3).
LEAF_UNDER_ROOT_MISSING = {
    "Fisher": 0.12452470574100508,  # q (1 - ln q) at both nodes, q = 0.04, then 0.16 * inner
    "Bonferroni": 0.32,  # inner 0.2; root 2 * 0.16
    "Simes": 0.2,  # inner 0.2; root min(2 * 0.16, 0.2)
    "HMean": 32.0 / 75.0,  # inner 0.32; root 4 / (3.125 + 6.25)
    "HMean_star": 0.32,
    "HMean_grid": 0.45,  # inner 0.3; root min(3 * 0.16, 1.5 * 0.3)
    "maxP": 0.4,
}
# x = (nan, 0.37, nan, nan) in ``build_nested_sum``: the sum merges 0.37 and 0.185.
ONE_VARIABLE_UNDER_SUM = {
    "AM_k": 0.5032,  # 2 * (0.36 * 0.37 + 0.64 * 0.185)
    "AM_sqrtW": 0.518,  # (0.6 + 0.8) * (0.6 * 0.37 + 0.8 * 0.185)
    "maxP": 0.37,
}


def rotation(turn: int) -> tuple[str, str, str, bool]:
    """Return sum rule, product rule, side and ``prune`` of one turn; 14 turns meet each value of each.

    The semantics do not depend on the rules (their masking is tested in test_mc_combination_properties).
    """
    return (
        SUM_RULE_KEYS[turn % len(SUM_RULE_KEYS)],
        PRODUCT_RULE_KEYS[turn % len(PRODUCT_RULE_KEYS)],
        SIDES[(turn // 3) % len(SIDES)],
        turn % 2 == 0,
    )


@pytest.mark.parametrize("name", CIRCUITS)
def test_nan_equals_structural_marginalization(name: str):
    model, x = model_and_rows(name)
    randomized = name == "discrete"
    mode, seed = ("randomized", 20261126) if randomized else ("exact", None)
    missing_sets = proper_missing_sets(NUM_VARIABLES)
    empty = torch.tensor(EMPTY_ROW, dtype=torch.float64)
    # In exact mode one batch holds all missing sets, so k of a product node varies from row to row. The
    # random numbers belong to the data cells, so randomized mode keeps the rows in their positions.
    batch = torch.cat([*[with_columns(x, missing, NAN) for missing in missing_sets], empty])
    failures = []

    # The circuits start their turns at 0, 1 and 2; from 0 the discrete rows would all be clipped to 1.
    for index, missing in enumerate(missing_sets):
        sum_key, product_key, side, prune = rotation(index + CIRCUITS.index(name))
        config = make_config(sum_key, product_key, side, mode)
        circuit = model.marginalize(list(missing), prune=prune)
        expected = membership_pvalues(circuit, with_columns(x, missing, FILLER), config, seed=seed)
        if randomized:
            actual = membership_pvalues(
                model, torch.cat([with_columns(x, missing, NAN), empty]), config, seed=seed
            )
        else:
            actual = membership_pvalues(model, batch, config)
            actual = torch.cat([actual[:-1].reshape(len(missing_sets), -1)[index], actual[-1:]])
        with collect_failures(
            failures, f"missing={missing}, prune={prune}, {side}, {sum_key}, {product_key}"
        ):
            assert set(circuit.scope.query) == set(range(NUM_VARIABLES)) - set(missing)
            assert_pvalues_close(actual[:-1], expected, rtol=1e-12)
            assert count_informative(expected) >= (1 if randomized else 2), "too few informative rows"
            assert actual[-1].item() == 1.0, "row without observed value"
    assert_no_failures(failures)

    if randomized:
        # Guard: the comparison would hold trivially if the random numbers had no effect.
        config = make_config("AM_k", "Simes", "both", "randomized")
        first = membership_pvalues(model, x, config, seed=seed)
        assert not torch.equal(first, membership_pvalues(model, x, config, seed=seed + 1))
        exact = membership_pvalues(model, torch.cat([x, empty]), make_config("AM_k", "Simes"))
        assert not torch.equal(first, exact[:-1])
        assert exact[-1].item() == 1.0


@pytest.mark.parametrize(
    ("build", "row", "expected"),
    [
        (build_nested_product, [NAN, NAN, 0.2, 0.3], INNER_NODE_MISSING),
        (build_nested_sum, [NAN, NAN, 0.2, 0.3], INNER_NODE_MISSING),
        (build_nested_product, [0.1, 0.4, NAN, 0.16], LEAF_UNDER_ROOT_MISSING),
    ],
    ids=["inner-product", "inner-sum", "leaf-under-root"],
)
def test_missing_child_of_a_product_is_dropped_from_k(build, row: list[float], expected: dict[str, float]):
    x = torch.tensor([row], dtype=torch.float64)
    failures = []

    # No sum node is observed, so the sum rules take turns.
    for index, product_key in enumerate(PRODUCT_RULE_KEYS):
        sum_key = SUM_RULE_KEYS[index % len(SUM_RULE_KEYS)]
        pvalues = membership_pvalues(build(), x, make_config(sum_key, product_key, "left"))
        with collect_failures(failures, f"{sum_key}, {product_key}"):
            assert_pvalues_close(pvalues, [expected[product_key]], rtol=1e-12)
    assert_no_failures(failures)


def test_single_observed_variable_passes_unchanged_through_every_product():
    model = build_nested_product()
    values = torch.tensor([0.11, 0.37, 0.52, 0.93], dtype=torch.float64)
    x = torch.full((NUM_VARIABLES, NUM_VARIABLES), NAN, dtype=torch.float64)
    x[range(NUM_VARIABLES), range(NUM_VARIABLES)] = values

    for product_key in PRODUCT_RULE_KEYS:
        pvalues = membership_pvalues(model, x, make_config("maxP", product_key, "left"))
        # A product node with one observed child is the identity: the leaf p-value x arrives bit for bit.
        assert torch.equal(pvalues, values), product_key


def test_single_observed_variable_is_still_merged_by_the_sum_rule():
    x = torch.tensor([[NAN, 0.37, NAN, NAN]], dtype=torch.float64)
    failures = []

    # Every product node has one observed child, so the product rules take turns.
    for index, product_key in enumerate(PRODUCT_RULE_KEYS):
        sum_key = SUM_RULE_KEYS[index % len(SUM_RULE_KEYS)]
        pvalues = membership_pvalues(build_nested_sum(), x, make_config(sum_key, product_key, "left"))
        with collect_failures(failures, f"{sum_key}, {product_key}"):
            assert_pvalues_close(pvalues, [ONE_VARIABLE_UNDER_SUM[sum_key]], rtol=1e-12)
    assert_no_failures(failures)


@pytest.mark.parametrize(
    ("num_variables", "outer_product", "interleaved"),
    [(6, False, True), (7, True, False)],
    ids=["elementwise-interleaved", "outer-consecutive"],
)
def test_single_observed_variable_in_rat_spn_gives_largest_pvalue_of_its_leaf_nodes(
    num_variables: int, outer_product: bool, interleaved: bool
):
    # The core cannot marginalize RAT-SPN layers. With one observed variable every product passes its
    # child on and maxP sums take the largest child: the root holds the largest leaf p-value.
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
    x[range(num_variables), range(num_variables)] = torch.tensor(values, dtype=torch.float64)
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


@pytest.mark.parametrize("root_is_cat", [False, True], ids=["leaf", "cat-of-leaf"])
def test_missing_root_leaf_gives_exactly_one(root_is_cat: bool):
    # No inner node stands between the missing leaf and the result.
    leaf = uniform_leaf(0)
    model = Cat(inputs=[leaf], dim=1) if root_is_cat else leaf
    x = torch.tensor([[NAN], [0.3]], dtype=torch.float64)

    pvalues = membership_pvalues(model, x, make_config("maxP", "Bonferroni", "left"))

    assert pvalues[0].item() == 1.0
    assert_pvalues_close(pvalues[1:], [0.3], rtol=1e-12)


def test_infinite_value_is_observed_not_missing():
    # p(+inf) = 1 and p(-inf) = 1e-300 merge with 0.2 at k = 2; a missing value would give 0.2.
    model = Product(inputs=[uniform_leaf(0), uniform_leaf(1)])
    config = make_config("maxP", "Bonferroni", "left")

    for value, expected in [(math.inf, 0.4), (-math.inf, 2e-300)]:
        x = torch.tensor([[value, 0.2], [NAN, 0.2]], dtype=torch.float64)
        assert_pvalues_close(membership_pvalues(model, x, config), [expected, 0.2], rtol=1e-12)


@pytest.mark.parametrize(
    ("name", "sum_key", "product_key", "side"),
    [("fixture", "AM_k", "HMean", "both"), ("layered", "AM_sqrtW", "Fisher", "left")],
)
def test_rows_are_independent(name: str, sum_key: str, product_key: str, side: str):
    # HMean looks its constants up by the k of each row, Fisher has none.
    model, x = model_and_rows(name)
    tail = x[-NUM_TAIL_ROWS:]
    # Missing sets that take the whole scope of an inner node: a product over {0, 1} in both circuits,
    # a sum too in the layered one, a sum over {2, 3} in the fixture.
    whole_nodes = [(0, 1), (0, 1, 2), (0, 1, 3), (2, 3), (0, 2, 3), (1, 2, 3)]
    # After them 16 rows of every missing pattern, so k varies from row to row.
    patterns = torch.tensor(list(itertools.product([False, True], repeat=NUM_VARIABLES)))
    mixed = x[torch.arange(len(patterns)) % len(x)]
    mixed[patterns] = NAN
    data = torch.cat([*[with_columns(tail, missing, NAN) for missing in whole_nodes], mixed])
    config = make_config(sum_key, product_key, side)

    batch = membership_pvalues(model, data, config)
    alone = torch.cat([membership_pvalues(model, data[row : row + 1], config) for row in range(len(data))])

    assert_pvalues_close(batch, alone, rtol=1e-12)
    # A one-sided test is informative for the tail rows of its side, half of the whole-node rows.
    assert (
        count_informative(alone[: -len(patterns)]) >= len(whole_nodes) * NUM_TAIL_ROWS // 2
    ), "too few informative rows"


def test_sum_over_inputs_with_differently_ordered_scopes_raises_for_partly_missing_rows():
    # Feature 0 of the sum mixes variable 0 of the first input with variable 1 of the second one.
    first = Normal(scope=Scope([0, 1]), loc=grid(-1.0, 1.0, 2, 1, 1), scale=grid(1.0, 2.0, 2, 1, 1))
    second = Normal(scope=Scope([1, 0]), loc=grid(0.0, 1.0, 2, 1, 1), scale=grid(1.5, 2.5, 2, 1, 1))
    weights = torch.tensor([0.4, 0.6], dtype=torch.float64).reshape(1, 2, 1, 1).repeat(2, 1, 1, 1)
    model = Product(inputs=Sum(inputs=[first, second], weights=weights))
    config = make_config("AM_k", "Simes")
    # Complete rows and rows without any value do not show that the sum is not smooth.
    data = torch.tensor([[0.3, -0.2], [NAN, NAN], [NAN, 0.5]], dtype=torch.float64)

    assert membership_pvalues(model, data[:2], config)[1].item() == 1.0
    with pytest.raises(StructureError, match="smooth"):
        membership_pvalues(model, data, config)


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
    # The two repetition children disagree if the missing set covers the group of one only.
    must_raise = {
        missing: any((first <= set(missing)) != (second <= set(missing)) for first, second in groups)
        for missing in proper_missing_sets(3)
    }
    assert any(must_raise.values())
    assert {missing: raises(with_columns(complete, missing, NAN)) for missing in must_raise} == must_raise


def test_data_columns_outside_the_scope_are_ignored_but_must_exist():
    model = Product(inputs=[uniform_leaf(1), uniform_leaf(3)])
    config = make_config("maxP", "Bonferroni", "left")
    wide = torch.tensor(
        [
            [NAN, 0.2, -5.0, 0.3, NAN, 4.0],
            [1e30, NAN, NAN, 0.45, 2.0, NAN],
            [0.5, NAN, 0.5, NAN, 0.5, 0.5],
        ],
        dtype=torch.float64,
    )

    pvalues = membership_pvalues(model, wide, config)

    # 2 * min(0.2, 0.3); the only observed leaf; no observed variable of the scope.
    assert_pvalues_close(pvalues, [0.4, 0.45, 1.0], rtol=1e-12)
    assert pvalues[2].item() == 1.0
    # The scope {1, 3} needs four columns, more than its two variables.
    with pytest.raises(ShapeError, match="columns"):
        membership_pvalues(model, wide[:, :3], config)
