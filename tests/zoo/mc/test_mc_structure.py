"""Structure tests of the membership pass (``spflow.zoo.mc.inference``).

The pass is compared on the 31 models of the zoo with the node-wise reference of ``mc_structure_utils``,
whose node graph comes from the core's own log-likelihood: a wrong child, fan-in, weight or missing flag
changes the root. Literal expectations check the extracted graph, meta-tests check that the zoo keeps the
comparison strong, and hand-computed values cover what the reference cannot describe.
"""

from __future__ import annotations

from operator import attrgetter

import pytest
import torch

from spflow.exceptions import ShapeError
from spflow.meta.data.scope import Scope
from spflow.modules.leaves.leaf import LeafModule
from spflow.modules.leaves.uniform import Uniform
from spflow.modules.module import Module
from spflow.modules.ops.cat import Cat
from spflow.modules.ops.split_by_index import SplitByIndex
from spflow.modules.ops.split_consecutive import SplitConsecutive
from spflow.modules.ops.split_interleaved import SplitInterleaved
from spflow.modules.products.elementwise_product import ElementwiseProduct
from spflow.modules.products.outer_product import OuterProduct
from spflow.modules.products.product import Product
from spflow.modules.rat.factorize import Factorize
from spflow.modules.sums.elementwise_sum import ElementwiseSum
from spflow.modules.sums.repetition_mixing_layer import RepetitionMixingLayer
from spflow.modules.sums.sum import Sum
from spflow.zoo.mc.combination import (
    ArithmeticMeanK,
    ArithmeticMeanSqrtW,
    Bonferroni,
    Fisher,
    GridHarmonic,
    HarmonicMean,
    HarmonicMeanStar,
    MaxP,
    Simes,
)
from spflow.zoo.mc.config import MembershipTestConfig
from spflow.zoo.mc.inference import membership_pvalues
from spflow.zoo.rat.rat_spn import RatSPN
from tests.zoo.mc.mc_structure_utils import (
    COLUMN_KINDS,
    DISCRETE_KINDS,
    ZOO_NAMES,
    ZooModel,
    extract_graph,
    inner_nodes,
    missing_nodes,
    node_scopes,
    reference_pvalues,
    zoo_model,
)
from tests.zoo.mc.mc_test_utils import (
    assert_no_failures,
    assert_pvalues_close,
    collect_failures,
    default_dtype,
)

pytestmark = [pytest.mark.contract, pytest.mark.integration_style, pytest.mark.numerical]

RTOL = 1e-9
# Fewest rows (of 16) per configuration with a reference value strictly between 0 and 1: a comparison of
# ones that a clip produced would pass for a wrong wiring too. One-sided tests give the fewest.
MIN_INFORMATIVE_ROWS = 4
SUM_RULES = (ArithmeticMeanK, ArithmeticMeanSqrtW, MaxP)
PRODUCT_RULES = (Fisher, Bonferroni, Simes, HarmonicMean, HarmonicMeanStar, GridHarmonic, MaxP)
# The wiring does not depend on the rules, the side or the discrete mode, which have their own tests.
# Configuration c (counted along the zoo, two per RatSPN) uses SUM_RULES[c % 3], PRODUCT_RULES[c % 7] and
# SIDES[c % 4]: the coprime periods run the 36 configurations through all 21 rule pairs, and every rule
# meets a RatSPN and a dropped inner node (test_rotation_meets_every_rule_... keeps this true).
RAT_SPN_CONFIGS = 2
SIDES = ("both", "left", "both", "right")
# Rule pairs (MODE_SUM_RULES[i], MODE_PRODUCT_RULES[i]) of the discrete models in the discrete modes.
DISCRETE_ZOO_NAMES = ("cat_features_mixed", "ep_split_by_index", "elementwise_sum", "rat_mixed_leaves")
MODE_SUM_RULES = (ArithmeticMeanK, ArithmeticMeanSqrtW, MaxP, ArithmeticMeanK)
MODE_PRODUCT_RULES = (Fisher, HarmonicMean, Bonferroni, MaxP)
RANDOMIZED_SEED = 20260917
SUPPORTED_MODULE_TYPES = {Sum, RepetitionMixingLayer, ElementwiseSum, Product, ElementwiseProduct, RatSPN}
SUPPORTED_MODULE_TYPES |= {OuterProduct, Factorize, Cat, SplitConsecutive, SplitInterleaved, SplitByIndex}


def rotation() -> list[tuple[ZooModel, MembershipTestConfig]]:
    """Return the zoo models with their configurations for the comparison with the reference."""
    models = [zoo_model(name) for name in ZOO_NAMES]
    models = [zoo for zoo in models for _ in range(RAT_SPN_CONFIGS if isinstance(zoo.model, RatSPN) else 1)]
    schedule = []
    for c, zoo in enumerate(models):
        rules = {"sum_rule": SUM_RULES[c % 3](), "product_rule": PRODUCT_RULES[c % 7]()}
        schedule.append((zoo, MembershipTestConfig(**rules, side=SIDES[c % 4])))
    return schedule


def reference_failures(zoo: ZooModel, config: MembershipTestConfig, *, seed: int | None = None) -> list[str]:
    """Compare the pass with the node-wise reference on the rows of a zoo model; return the failures."""
    fully_missing = torch.isnan(zoo.rows[:, list(zoo.model.scope.query)]).all(dim=1)
    actual = membership_pvalues(zoo.model, zoo.rows, config, seed=seed).cpu()
    expected = reference_pvalues(zoo.graph, zoo.model, zoo.rows, config, seed=seed)
    informative = int(((expected > 0.0) & (expected < 1.0)).sum())
    failures: list[str] = []
    with collect_failures(failures, f"{zoo.name}, {config.name()}"):
        assert_pvalues_close(actual, expected, rtol=RTOL)
        # A row without any observed variable of the model gives exactly 1, whatever the rules.
        assert bool(fully_missing.any()), "no row without observed variables"
        assert torch.equal(actual[fully_missing], torch.ones_like(actual[fully_missing]))
        assert informative >= MIN_INFORMATIVE_ROWS, f"only {informative} informative rows"
    return failures


def drops_an_inner_node(zoo: ZooModel) -> bool:
    """Return whether an inner node is missing in a row with observed values: its parent must drop it."""
    partly_observed = ~torch.isnan(zoo.rows[:, list(zoo.model.scope.query)]).all(dim=1)
    missing = missing_nodes(zoo.graph, zoo.model, zoo.rows)
    return any(
        missing[key][row] and bool(partly_observed[row])
        for key in inner_nodes(zoo.graph, zoo.model)
        for row in range(len(zoo.rows))
    )


# The graph extractor against literal expectations

# Zoo model: (layer, a node, its input entries as (position of the input module, entry)). Every gradient
# is 1. A split module is no layer: the product reads the leaf below it.
PRODUCT_CASES = {
    "layered_sum_product": (Product, (0, 1, 0), [(0, (f, 1, 0)) for f in range(4)]),
    # Feature 11: the second feature of the Poisson leaf, the tenth input.
    "cat_features_mixed": (Cat, (11, 1, 0), [(9, (1, 1, 0))]),
    # Channels 0-1, 2-4 and 5 come from the three inputs.
    "cat_channels": (Cat, (1, 4, 0), [(1, (1, 2, 0))]),
    "ep_list_broadcast": (ElementwiseProduct, (1, 1, 0), [(0, (1, 1, 0)), (1, (1, 0, 0)), (2, (1, 1, 0))]),
    "ep_split_consecutive_k2": (ElementwiseProduct, (1, 0, 1), [(0, (1, 0, 1)), (0, (4, 0, 1))]),
    "ep_split_consecutive_k3": (ElementwiseProduct, (1, 2, 0), [(0, (f, 2, 0)) for f in (1, 3, 5)]),
    "ep_split_interleaved_k2": (ElementwiseProduct, (1, 1, 1), [(0, (2, 1, 1)), (0, (3, 1, 1))]),
    "ep_split_interleaved_k4": (ElementwiseProduct, (1, 3, 0), [(0, (f, 3, 0)) for f in (4, 5, 6, 7)]),
    "ep_split_by_index": (ElementwiseProduct, (1, 0, 0), [(0, (1, 0, 0)), (0, (5, 0, 0))]),
    # Output channel c is (c // 3, c % 3) of 2 x 3 channels, (c // 6, c // 2 % 3, c % 2) of 2 x 3 x 2.
    "outer_list_2x3": (OuterProduct, (0, 4, 0), [(0, (0, 1, 0)), (1, (0, 1, 0))]),
    "outer_list_three_inputs": (OuterProduct, (1, 7, 0), [(0, (1, 1, 0)), (1, (1, 0, 0)), (2, (1, 1, 0))]),
    "outer_split_interleaved": (OuterProduct, (1, 2, 1), [(0, (2, 1, 1)), (0, (3, 0, 1))]),
    "outer_split_consecutive": (OuterProduct, (1, 1, 0), [(0, (1, 0, 0)), (0, (3, 1, 0))]),
    "outer_split_by_index": (OuterProduct, (0, 2, 0), [(0, (1, 0, 0)), (0, (3, 1, 0))]),
    "rat_interleaved_r3_depth3": (RatSPN, (0, 0, 0), [(0, (0, 0, 0))]),
}
# Zoo model: [(layer type or attribute path, a node, its input entries, the index of its weights)].
SUM_CASES = {
    # Weights with two repetitions over an input with one, then the other way round.
    "sum_repetition_broadcast": [
        ("inputs.inputs.inputs", (2, 1, 1), [(0, (2, c, 0)) for c in range(3)], (2, ..., 1, 1)),
        ("inputs", (0, 0, 1), [(0, (0, 0, 1)), (0, (0, 1, 1))], (0, ..., 0, 0)),
    ],
    "mixing_layer_four_features": [
        (RepetitionMixingLayer, (3, 1, 0), [(0, (3, 1, r)) for r in range(3)], (3, 1, ...))
    ],
    # Output channel 3 is input channel 1 with the second set of weights; input 1 has a single channel.
    "elementwise_sum": [
        (ElementwiseSum, (2, 3, 1), [(0, (2, 1, 1)), (1, (2, 0, 1)), (2, (2, 1, 1))], (2, 1, 1, ..., 1))
    ],
    "elementwise_sum_ci3_co2": [
        (ElementwiseSum, (4, 4, 0), [(i, (4, 0 if i == 1 else 2, 0)) for i in range(4)], (4, 2, 0, ..., 0))
    ],
}


def test_graph_matches_literal_expectations():
    failures = []
    cases = [(name, layer, node, children, None) for name, (layer, node, children) in PRODUCT_CASES.items()]
    cases += [(name, *case) for name, sum_cases in SUM_CASES.items() for case in sum_cases]
    for name, select, node, children, index in cases:
        zoo = zoo_model(name)
        module = zoo.layer(select) if isinstance(select, type) else attrgetter(select)(zoo.model)
        edges = sorted(zoo.graph[module].edges[node], key=lambda edge: (edge.position, edge.node))
        gradients = torch.tensor([edge.gradient for edge in edges], dtype=torch.float64)
        expected = torch.ones_like(gradients) if index is None else module.weights.detach().cpu()[index]
        with collect_failures(failures, f"{name}, {type(module).__name__}"):
            assert zoo.graph[module].child_nodes(node) == children
            assert_pvalues_close(gradients, expected, rtol=1e-12)

    assert_no_failures(failures)


def test_graph_factorize_reads_the_features_of_its_group():
    # (model, group sizes, distinct groupings): the groupings differ between the repetitions of a layer,
    # so that the pass cannot use one grouping for all.
    for name, sizes, num_groupings in (
        ("factorize_d7_depth2", [1, 2, 2, 2], 3),
        ("factorize_d7_depth1_product", [3, 4], 2),
        ("factorize_one_repetition_over_two", [2, 3], 1),
    ):
        zoo = zoo_model(name)
        layer = zoo.layer(Factorize)
        member = layer.indices.detach().cpu() == 1  # (input features, groups, groupings)
        leaf_repetitions = zoo.graph[layer.inputs[0]].shape[2]
        num_groups, _, repetitions = zoo.graph[layer].shape
        groupings = [
            [torch.nonzero(member[:, group, grouping]).flatten().tolist() for group in range(num_groups)]
            for grouping in range(member.shape[2])
        ]
        assert repetitions == max(member.shape[2], leaf_repetitions), name
        assert len({str(groups) for groups in groupings}) == num_groupings, name
        for groups in groupings:
            assert sorted(len(features) for features in groups) == sizes, name
            assert sorted(sum(groups, [])) == list(range(sum(sizes))), name
        # A layer with one grouping applies it to every repetition of its input, and a leaf with one
        # repetition serves every repetition of the layer.
        for group, channel, repetition in zoo.graph[layer].nodes():
            features = groupings[repetition % len(groupings)][group]
            expected = [(0, (f, channel, repetition % leaf_repetitions)) for f in features]
            assert zoo.graph[layer].child_nodes((group, channel, repetition)) == expected, name


def test_graph_scopes_and_shared_modules():
    zoo = zoo_model("ep_split_by_index")
    scopes = node_scopes(zoo.graph, zoo.model)
    # Leaf columns (4, 0, 5, 1, 3, 2), parts: the features (0, 5, 2) and (4, 1, 3).
    assert [scopes[(zoo.layer(ElementwiseProduct), (f, 0, 0))] for f in range(3)] == [{4, 3}, {2, 0}, {5, 1}]
    zoo = zoo_model("cat_features_mixed")
    assert node_scopes(zoo.graph, zoo.model)[(zoo.layer(Cat), (11, 1, 0))] == {4}

    # One Sum module is the input of the two Cat modules of two Product modules.
    zoo = zoo_model("node_dag_shared")
    cats = [module for module in zoo.graph if isinstance(module, Cat) and module.dim == 1]
    shared = [module for module in zoo.graph if isinstance(module, Sum) and module is not zoo.model]
    assert len(cats) == 2 and len(shared) == 1
    assert all(shared[0] in zoo.graph[cat].children for cat in cats)


def test_leaf_feature_is_missing_with_the_column_of_its_scope():
    # The reference calls feature f of a leaf missing if column scope.query[f] is NaN; the core must
    # marginalize exactly that feature (log-likelihood 0).
    for name in ("cat_features_mixed", "ep_split_by_index", "rat_mixed_leaves"):
        zoo = zoo_model(name)
        row = zoo.rows[0:1]
        assert not bool(torch.isnan(row).any())
        for leaf in zoo.leaves():
            columns = leaf.scope.query
            with torch.no_grad():
                assert bool((leaf.log_likelihood(row) != 0.0).all())
                for column in range(zoo.num_columns):
                    changed = row.clone()
                    changed[0, column] = float("nan")
                    marginalized = (leaf.log_likelihood(changed)[0] == 0.0).flatten(start_dim=1).cpu()
                    expected = [columns[f] == column for f in range(len(columns))]
                    assert marginalized.all(dim=1).tolist() == expected, name
                    assert marginalized.any(dim=1).tolist() == expected, name


# The zoo keeps the comparison strong


def test_zoo_covers_every_module_type_leaf_family_and_discrete_model():
    present = {type(module) for name in ZOO_NAMES for module in zoo_model(name).model.modules()}

    assert set(SUPPORTED_MODULE_TYPES) <= present
    assert {cls for cls in present if issubclass(cls, LeafModule)} == set(COLUMN_KINDS)
    assert len(COLUMN_KINDS) == 13
    discrete = [
        name
        for name in ZOO_NAMES
        if any(COLUMN_KINDS[type(leaf)] in DISCRETE_KINDS for leaf in zoo_model(name).leaves())
    ]
    assert tuple(discrete) == DISCRETE_ZOO_NAMES


def test_zoo_weights_tell_the_children_apart():
    # The core's weight setters store log(weights): with such logits a pass that takes exp(logits) for
    # the weights would give the same p-values.
    checked = set()
    for name in ZOO_NAMES:
        for module in zoo_model(name).model.modules():
            if isinstance(module, (Sum, ElementwiseSum)):  # RepetitionMixingLayer is a Sum
                total = module.logits.detach().exp().sum(dim=module.sum_dim)
                assert float((total - 1.0).abs().min()) > 0.3, name
                checked.add(type(module))
    assert checked == {Sum, RepetitionMixingLayer, ElementwiseSum}
    # The weights of a mixing layer differ between the repetitions and between the features, so the
    # pass cannot exchange them unnoticed.
    weights = zoo_model("mixing_layer_two_channels").layer(RepetitionMixingLayer).weights.detach()
    assert float((weights.amax(dim=2) - weights.amin(dim=2)).min()) > 0.05
    weights = zoo_model("mixing_layer_four_features").layer(RepetitionMixingLayer).weights.detach()
    assert float((weights - weights.flip(0)).abs().amax(dim=(1, 2)).min()) > 0.05


def test_zoo_rows_cover_the_missing_patterns():
    problems = []
    for name in ZOO_NAMES:
        zoo = zoo_model(name)
        num_variables = len(zoo.model.scope.query)
        num_missing = torch.isnan(zoo.rows[:, list(zoo.model.scope.query)]).sum(dim=1).tolist()
        missing = missing_nodes(zoo.graph, zoo.model, zoo.rows)
        # Some product node has neither all nor none of its children observed in some row.
        partly_observed = any(
            0 < sum(missing[(graph.children[edge.position], edge.node)][row] for edge in edges) < len(edges)
            for graph in zoo.graph.values()
            if graph.kind == "product"
            for edges in graph.edges.values()
            for row in range(zoo.rows.shape[0])
        )
        if num_missing.count(0) != 4 or num_missing.count(num_variables) != 1:
            problems.append(f"{name}: not 4 complete rows and 1 empty row: {num_missing}")
        if num_missing.count(num_variables - 1) < 2:
            problems.append(f"{name}: fewer than 2 rows with one observed variable: {num_missing}")
        if not partly_observed:
            problems.append(f"{name}: no product node with partly observed children")
        if inner_nodes(zoo.graph, zoo.model) and not drops_an_inner_node(zoo):
            problems.append(f"{name}: no inner node between a leaf and the root is ever dropped")

    assert not problems, "\n".join(problems)


def test_rotation_meets_every_rule_with_a_rat_spn_and_a_dropped_inner_node():
    # MaxP is a sum and a product rule, so a rule is kept with its role.
    schedule = rotation()
    every_rule = {("sum", rule) for rule in SUM_RULES} | {("product", rule) for rule in PRODUCT_RULES}
    rat_rules, dropping_rules = set(), set()
    for zoo, config in schedule:
        rules = {("sum", type(config.sum_rule)), ("product", type(config.product_rule))}
        if isinstance(zoo.model, RatSPN):
            rat_rules |= rules
        if drops_an_inner_node(zoo):
            dropping_rules |= rules
    pairs = {(type(config.sum_rule), type(config.product_rule)) for _, config in schedule}

    assert {zoo.name for zoo, _ in schedule} == set(ZOO_NAMES)
    assert rat_rules == every_rule
    assert dropping_rules == every_rule
    assert len(pairs) == len(SUM_RULES) * len(PRODUCT_RULES)
    assert {config.side for _, config in schedule} == set(SIDES)


# The pass against the node-wise reference


def test_pvalues_match_node_reference():
    failures = [failure for zoo, config in rotation() for failure in reference_failures(zoo, config)]

    assert_no_failures(failures)


def test_pvalues_match_node_reference_in_the_discrete_modes():
    # One rule pair per discrete model and mode; the pairs are rotated by 2 between the modes.
    failures = []
    for mode, shift in (("midp", 0), ("randomized", 2)):
        for index, name in enumerate(DISCRETE_ZOO_NAMES):
            zoo, pair = zoo_model(name), (index + shift) % len(MODE_SUM_RULES)
            rules = {"sum_rule": MODE_SUM_RULES[pair](), "product_rule": MODE_PRODUCT_RULES[pair]()}
            config = MembershipTestConfig(**rules, discrete_mode=mode)
            failures += reference_failures(zoo, config, seed=RANDOMIZED_SEED)
            if mode == "randomized":
                # The random numbers matter on these rows: another seed gives other p-values.
                first = membership_pvalues(zoo.model, zoo.rows, config, seed=RANDOMIZED_SEED)
                second = membership_pvalues(zoo.model, zoo.rows, config, seed=RANDOMIZED_SEED + 1)
                if torch.equal(first, second):
                    failures.append(f"{name}, {config.name()}: the seed does not change the p-values")

    assert_no_failures(failures)


def test_randomized_mode_without_seed_draws_from_the_global_cpu_generator():
    zoo = zoo_model("ep_split_by_index")
    config = MembershipTestConfig(
        sum_rule=ArithmeticMeanK(), product_rule=Fisher(), discrete_mode="randomized"
    )

    # A fresh seeded CPU generator and the global one after manual_seed with that seed draw alike.
    torch.manual_seed(RANDOMIZED_SEED)
    unseeded = membership_pvalues(zoo.model, zoo.rows, config)
    seeded = membership_pvalues(zoo.model, zoo.rows, config, seed=RANDOMIZED_SEED)

    assert torch.equal(unseeded, seeded)
    assert not torch.equal(unseeded, membership_pvalues(zoo.model, zoo.rows, config))


# Cases that the node-wise reference cannot describe: literal values


def unit_uniform(scope: list[int], repetitions: int = 1) -> Uniform:
    """Return Uniform(0, 1) leaves: with ``side="left"`` the p-value of a value is the value itself."""
    shape = (len(scope), 1, repetitions)
    return Uniform(
        scope=Scope(scope),
        low=torch.zeros(shape, dtype=torch.float64),
        high=torch.ones(shape, dtype=torch.float64),
    )


def mixing_layer_over_one_repetition() -> Module:
    """Return a product of a leaf and a mixing layer with three weights over an input with one repetition."""
    with default_dtype(torch.float64):
        mixing = RepetitionMixingLayer(
            inputs=Product(inputs=unit_uniform([0, 1])), out_channels=1, num_repetitions=3
        )
        mixing.log_weights = torch.tensor([[[0.2, 0.3, 0.5]]], dtype=torch.float64).log()
        return Product(inputs=[mixing, unit_uniform([2])])


@pytest.mark.parametrize(
    ("sum_rule", "factor"),
    [(ArithmeticMeanK, 3.0), (ArithmeticMeanSqrtW, (0.2**0.5 + 0.3**0.5 + 0.5**0.5) ** 2), (MaxP, 1.0)],
    ids=["AMean_K", "AMean_sqrtW", "maxP"],
)
def test_repetition_mixing_layer_over_one_repetition_has_one_child_per_weight(sum_rule, factor: float):
    # The pass counts one child per weight, all with the p-value p of the single repetition: the node is
    # K * sum_r w_r * p = 3 p under AMean_K and (sum_r sqrt(w_r))^2 * p under AMean_sqrtW.
    config = MembershipTestConfig(sum_rule=sum_rule(), product_rule=Bonferroni(), side="left")
    nan = float("nan")
    data = torch.tensor(
        [[0.02, 0.05, nan], [0.10, 0.30, nan], [nan, 0.25, nan], [nan, nan, 0.30], [nan, nan, nan]],
        dtype=torch.float64,
    )
    # Children of the mixing node: Bonferroni 2 * min, or the only observed value. In the fourth row the
    # mixing node is missing; counted as observed with p-value 1 it would give 2 * min(1, 0.3) = 0.6.
    expected = [factor * p for p in (0.04, 0.20, 0.25)] + [0.30, 1.0]

    actual = membership_pvalues(mixing_layer_over_one_repetition(), data, config)

    assert_pvalues_close(actual, expected, rtol=1e-12)


def test_reference_refuses_a_mixing_layer_over_one_repetition():
    # The gradient shows one input entry for the three edges: the reference would count one child.
    with pytest.raises(AssertionError, match=r"read \[1\] input entries, but have 3 weights"):
        extract_graph(mixing_layer_over_one_repetition(), 3)


def test_cat_over_inputs_with_different_repetitions_raises_shape_error():
    # The constructor of Cat does not compare the repetitions of its inputs, and the core then fails
    # inside torch.cat; the pass promises a ShapeError.
    cat = Cat(inputs=[unit_uniform([0]), unit_uniform([1], repetitions=2)], dim=1)
    config = MembershipTestConfig(sum_rule=ArithmeticMeanK(), product_rule=Fisher())

    with pytest.raises(ShapeError, match="Cat"):
        membership_pvalues(Product(inputs=cat), torch.tensor([[0.3, 0.6]], dtype=torch.float64), config)
