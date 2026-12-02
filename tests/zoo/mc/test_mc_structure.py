"""Structure tests of the membership pass (``spflow.zoo.mc.inference``).

Every supported module type is compared with a node-wise reference whose node graph comes from the
core's own log-likelihood (see ``mc_structure_utils``): a wrong child, a wrong number of observed
children, a wrong fan-in, a wrong weight or a wrong missing flag changes the p-value of the root.
The first part of the file checks the extracted graph itself against literal expectations. The last
part holds the cases that the reference cannot describe, with values computed by hand.
"""

from __future__ import annotations

import pytest
import torch
from torch import Tensor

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
    ProductCombination,
    Simes,
    SumCombination,
)
from spflow.zoo.mc.config import MembershipTestConfig
from spflow.zoo.mc.inference import membership_pvalues
from spflow.zoo.rat.rat_spn import RatSPN
from tests.zoo.mc.mc_structure_utils import (
    COLUMN_KINDS,
    ZOO_NAMES,
    Node,
    ZooModel,
    extract_graph,
    missing_nodes,
    node_scopes,
    reference_pvalues,
    zoo_model,
)
from tests.zoo.mc.mc_test_utils import assert_pvalues_close, default_dtype

pytestmark = [pytest.mark.contract, pytest.mark.integration_style, pytest.mark.numerical]

RTOL = 1e-9
# Smallest accepted number of rows (of 16) per configuration with a reference value strictly between 0
# and 1. A p-value that the clip of some node has set to 1 says little about the nodes below: a
# comparison of ones would pass for a wrong wiring too. The rows of the zoo give at least 6.
MIN_INFORMATIVE_ROWS = 4
RulePair = tuple[type[SumCombination], type[ProductCombination]]

SUM_RULES: tuple[type[SumCombination], ...] = (ArithmeticMeanK, ArithmeticMeanSqrtW, MaxP)
PRODUCT_RULES: tuple[type[ProductCombination], ...] = (
    Fisher,
    Bonferroni,
    Simes,
    HarmonicMean,
    HarmonicMeanStar,
    GridHarmonic,
    MaxP,
)
ALL_PAIRS: tuple[RulePair, ...] = tuple((s, p) for s in SUM_RULES for p in PRODUCT_RULES)
# A model with at most this number of nodes above its leaves gets all 21 pairs, a larger one the
# reduced set: the time per configuration hardly depends on the model, so the limit sets the budget.
SMALL_MODEL_NODES = 25
# Every rule at least once, MaxP in both roles.
REDUCED_PAIRS: tuple[RulePair, ...] = (
    (ArithmeticMeanK, Fisher),
    (ArithmeticMeanSqrtW, Bonferroni),
    (MaxP, Simes),
    (ArithmeticMeanK, HarmonicMean),
    (ArithmeticMeanSqrtW, HarmonicMeanStar),
    (MaxP, GridHarmonic),
    (ArithmeticMeanSqrtW, MaxP),
)
# The test side and the discrete mode change the leaf p-values only; the wiring above the leaves is
# the same as in the two-sided exact test, so a few pairs are enough.
SIDE_PAIRS: dict[str, tuple[RulePair, ...]] = {
    "left": ((ArithmeticMeanK, Fisher), (MaxP, HarmonicMeanStar)),
    "right": ((ArithmeticMeanSqrtW, Simes), (MaxP, Bonferroni)),
}
MODE_PAIRS: tuple[RulePair, ...] = (
    (ArithmeticMeanK, Fisher),
    (ArithmeticMeanSqrtW, HarmonicMean),
    (MaxP, Bonferroni),
    (ArithmeticMeanK, MaxP),
)
# Models with discrete leaves; test_discrete_models_are_listed keeps the list complete.
DISCRETE_ZOO_NAMES = ("cat_features_mixed", "ep_split_by_index", "elementwise_sum", "rat_mixed_leaves")
RANDOMIZED_SEED = 20260917

SUPPORTED_MODULE_TYPES: tuple[type[Module], ...] = (
    Sum,
    RepetitionMixingLayer,
    ElementwiseSum,
    Product,
    ElementwiseProduct,
    OuterProduct,
    Factorize,
    Cat,
    SplitConsecutive,
    SplitInterleaved,
    SplitByIndex,
    RatSPN,
)


def assert_matches_reference(
    zoo: ZooModel,
    pairs: tuple[RulePair, ...],
    *,
    side: str = "both",
    discrete_mode: str = "exact",
    seed: int | None = None,
) -> None:
    """Compare the pass with the node-wise reference on the rows of a zoo model for several rule pairs.

    Args:
        zoo: Model, node graph and rows.
        pairs: Classes of the sum rule and of the product rule of every configuration.
        side: Test side.
        discrete_mode: Discrete mode.
        seed: Seed of the randomized mode.
    """
    fully_missing = torch.isnan(zoo.rows[:, list(zoo.model.scope.query)]).all(dim=1)
    failures = []
    for sum_rule, product_rule in pairs:
        config = MembershipTestConfig(
            sum_rule=sum_rule(), product_rule=product_rule(), side=side, discrete_mode=discrete_mode
        )
        actual = membership_pvalues(zoo.model, zoo.rows, config, seed=seed).cpu()
        expected = reference_pvalues(zoo.graph, zoo.model, zoo.rows, config, seed=seed)
        informative = int(((expected > 0.0) & (expected < 1.0)).sum())
        try:
            assert_pvalues_close(actual, expected, rtol=RTOL)
            # A row without any observed variable of the model gives exactly 1, whatever the rules.
            assert torch.equal(actual[fully_missing], torch.ones_like(actual[fully_missing]))
            assert informative >= MIN_INFORMATIVE_ROWS, f"only {informative} informative rows"
        except AssertionError as error:
            failures.append(f"{zoo.name}, {config.name()}:\n{error}")
    assert bool(fully_missing.any())
    assert not failures, "\n\n".join(failures)


# --------------------------------------------------------------------------------------------------
# The graph extractor: literal expectations for one hand-built layer per module family
# --------------------------------------------------------------------------------------------------


def children_of(zoo: ZooModel, module: Module, node: Node) -> list[tuple[int, Node]]:
    """Return the input entries of a node as sorted ``(index of the input module, entry)`` pairs."""
    return zoo.graph[module].child_nodes(node)


def gradients_of(zoo: ZooModel, module: Module, node: Node) -> Tensor:
    """Return the gradients of a node in the order of :func:`children_of`."""
    edges = sorted(zoo.graph[module].edges[node], key=lambda edge: (edge.position, edge.node))
    return torch.tensor([edge.gradient for edge in edges], dtype=torch.float64)


def test_graph_product_reads_all_features_of_its_channel():
    zoo = zoo_model("layered_sum_product")
    product = zoo.layer(Product)

    assert zoo.graph[product].shape == (1, 2, 1)
    assert children_of(zoo, product, (0, 1, 0)) == [(0, (f, 1, 0)) for f in range(4)]
    assert all(edge.gradient == 1.0 for edge in zoo.graph[product].edges[(0, 1, 0)])


def test_graph_sum_reads_all_input_channels_with_its_weights():
    zoo = zoo_model("sum_repetition_broadcast")
    mixing = zoo.model
    shared = mixing.inputs
    widened = shared.inputs.inputs

    # The input of this Sum has one repetition and its weights have two: both repetitions read the
    # same input entries, each with its own weights.
    assert zoo.graph[widened].shape == (3, 2, 2)
    for repetition in (0, 1):
        node = (2, 1, repetition)
        assert children_of(zoo, widened, node) == [(0, (2, 0, 0)), (0, (2, 1, 0)), (0, (2, 2, 0))]
        expected = widened.weights[2, :, 1, repetition].detach().cpu()
        assert_pvalues_close(gradients_of(zoo, widened, node), expected, rtol=1e-12)

    # The input of this Sum has two repetitions and its weights have one.
    assert zoo.graph[shared].shape == (1, 1, 2)
    for repetition in (0, 1):
        node = (0, 0, repetition)
        assert children_of(zoo, shared, node) == [(0, (0, 0, repetition)), (0, (0, 1, repetition))]
        expected = shared.weights[0, :, 0, 0].detach().cpu()
        assert_pvalues_close(gradients_of(zoo, shared, node), expected, rtol=1e-12)


def test_graph_repetition_mixing_layer_reads_all_repetitions_with_its_weights():
    zoo = zoo_model("mixing_layer_two_channels")
    mixing = zoo.layer(RepetitionMixingLayer)

    assert zoo.graph[mixing].shape == (1, 2, 1)
    for channel in (0, 1):
        node = (0, channel, 0)
        assert children_of(zoo, mixing, node) == [(0, (0, channel, r)) for r in range(3)]
        expected = mixing.weights[0, channel, :].detach().cpu()
        assert_pvalues_close(gradients_of(zoo, mixing, node), expected, rtol=1e-12)
        # The weights differ, so the pass cannot exchange two repetitions unnoticed.
        assert float(expected.max() - expected.min()) > 0.05

    zoo = zoo_model("mixing_layer_four_features")
    mixing = zoo.layer(RepetitionMixingLayer)
    weights = mixing.weights.detach().cpu()
    # Every feature has its own weights over the three repetitions of its own input entries.
    assert tuple(weights.shape) == (4, 2, 3)
    assert zoo.graph[mixing].shape == (4, 2, 1)
    for feature in range(4):
        node = (feature, 1, 0)
        assert children_of(zoo, mixing, node) == [(0, (feature, 1, r)) for r in range(3)]
        assert_pvalues_close(gradients_of(zoo, mixing, node), weights[feature, 1], rtol=1e-12)
    # The weights differ between the features, so the pass cannot use those of another feature unnoticed.
    assert float((weights - weights.flip(0)).abs().amax(dim=(1, 2)).min()) > 0.05


def test_graph_elementwise_sum_reads_one_entry_per_input_with_its_weights():
    zoo = zoo_model("elementwise_sum")
    layer = zoo.layer(ElementwiseSum)

    # Output channel 3 is input channel 1 with the second set of weights; the input in the middle has
    # one channel, which every output channel reads.
    assert zoo.graph[layer].shape == (3, 4, 2)
    assert children_of(zoo, layer, (2, 3, 1)) == [(0, (2, 1, 1)), (1, (2, 0, 1)), (2, (2, 1, 1))]
    expected = layer.weights[2, 1, 1, :, 1].detach().cpu()
    assert_pvalues_close(gradients_of(zoo, layer, (2, 3, 1)), expected, rtol=1e-12)
    assert children_of(zoo, layer, (0, 1, 0)) == [(0, (0, 0, 0)), (1, (0, 0, 0)), (2, (0, 0, 0))]
    expected = layer.weights[0, 0, 1, :, 0].detach().cpu()
    assert_pvalues_close(gradients_of(zoo, layer, (0, 1, 0)), expected, rtol=1e-12)

    zoo = zoo_model("elementwise_sum_ci3_co2")
    layer = zoo.layer(ElementwiseSum)
    # Three input channels and two sets of weights: output channel c is input channel c // 2 with
    # the set c % 2. Of the four inputs, the one at position 1 has a single channel.
    assert tuple(layer.weights.shape) == (5, 3, 2, 4, 1)
    assert zoo.graph[layer].shape == (5, 6, 1)
    assert children_of(zoo, layer, (4, 4, 0)) == [(i, (4, 0 if i == 1 else 2, 0)) for i in range(4)]
    expected = layer.weights[4, 2, 0, :, 0].detach().cpu()
    assert_pvalues_close(gradients_of(zoo, layer, (4, 4, 0)), expected, rtol=1e-12)
    assert children_of(zoo, layer, (1, 3, 0)) == [(i, (1, 0 if i == 1 else 1, 0)) for i in range(4)]
    expected = layer.weights[1, 1, 1, :, 0].detach().cpu()
    assert_pvalues_close(gradients_of(zoo, layer, (1, 3, 0)), expected, rtol=1e-12)


def test_graph_cat_passes_single_entries_through():
    zoo = zoo_model("cat_features_mixed")
    cat = zoo.layer(Cat)
    # Features 10 and 11 belong to the Poisson leaf, the tenth input; its second feature is column 4.
    assert zoo.graph[cat].shape == (15, 2, 1)
    assert children_of(zoo, cat, (11, 1, 0)) == [(9, (1, 1, 0))]
    assert node_scopes(zoo.graph, zoo.model)[(cat, (11, 1, 0))] == {4}

    zoo = zoo_model("cat_channels")
    cat = zoo.layer(Cat)
    # Channels: 0 and 1 from the first input, 2 to 4 from the second, 5 from the third.
    assert zoo.graph[cat].shape == (3, 6, 1)
    assert children_of(zoo, cat, (1, 4, 0)) == [(1, (1, 2, 0))]
    assert children_of(zoo, cat, (2, 5, 0)) == [(2, (2, 0, 0))]


def test_graph_elementwise_product_over_list_broadcasts_single_channel():
    zoo = zoo_model("ep_list_broadcast")
    layer = zoo.layer(ElementwiseProduct)

    assert zoo.graph[layer].shape == (3, 2, 1)
    assert children_of(zoo, layer, (1, 1, 0)) == [(0, (1, 1, 0)), (1, (1, 0, 0)), (2, (1, 1, 0))]
    assert children_of(zoo, layer, (2, 0, 0)) == [(0, (2, 0, 0)), (1, (2, 0, 0)), (2, (2, 0, 0))]


@pytest.mark.parametrize(
    ("name", "shape", "node", "input_features"),
    [
        pytest.param("ep_split_consecutive_k2", (3, 2, 2), (1, 0, 1), [1, 4], id="consecutive-2"),
        pytest.param("ep_split_consecutive_k3", (2, 3, 2), (1, 2, 0), [1, 3, 5], id="consecutive-3"),
        pytest.param("ep_split_interleaved_k2", (3, 2, 2), (1, 1, 1), [2, 3], id="interleaved-2"),
        pytest.param("ep_split_interleaved_k4", (2, 4, 1), (1, 3, 0), [4, 5, 6, 7], id="interleaved-4"),
        pytest.param("ep_split_by_index", (3, 2, 1), (0, 1, 0), [0, 4], id="by-index-first"),
        pytest.param("ep_split_by_index", (3, 2, 1), (1, 0, 0), [1, 5], id="by-index-second"),
        pytest.param("ep_split_by_index", (3, 2, 1), (2, 1, 0), [2, 3], id="by-index-third"),
    ],
)
def test_graph_elementwise_product_over_split_reads_one_feature_per_part(
    name: str, shape: Node, node: Node, input_features: list[int]
):
    zoo = zoo_model(name)
    layer = zoo.layer(ElementwiseProduct)
    _, channel, repetition = node

    # The split module is no layer of its own: the input of the product is the input of the split.
    assert zoo.graph[layer].children == (layer.inputs[0].inputs,)
    assert zoo.graph[layer].shape == shape
    assert children_of(zoo, layer, node) == [(0, (f, channel, repetition)) for f in input_features]


def test_graph_split_by_index_composes_with_the_columns_of_the_leaf():
    zoo = zoo_model("ep_split_by_index")
    layer = zoo.layer(ElementwiseProduct)
    scopes = node_scopes(zoo.graph, zoo.model)

    # The leaf has the columns (4, 0, 5, 1, 3, 2) and the parts are the features (0, 5, 2), (4, 1, 3).
    assert zoo.leaves()[0].scope.query == (4, 0, 5, 1, 3, 2)
    assert [scopes[(layer, (f, 0, 0))] for f in range(3)] == [{4, 3}, {2, 0}, {5, 1}]


def test_graph_outer_product_over_list_reads_the_channel_combination():
    zoo = zoo_model("outer_list_2x3")
    layer = zoo.layer(OuterProduct)
    # Output channel c of 2 x 3 channels is (c // 3, c % 3).
    assert zoo.graph[layer].shape == (2, 6, 1)
    assert children_of(zoo, layer, (0, 4, 0)) == [(0, (0, 1, 0)), (1, (0, 1, 0))]
    assert children_of(zoo, layer, (1, 2, 0)) == [(0, (1, 0, 0)), (1, (1, 2, 0))]

    zoo = zoo_model("outer_list_three_inputs")
    layer = zoo.layer(OuterProduct)
    # Output channel c of 2 x 3 x 2 channels is (c // 6, (c // 2) % 3, c % 2).
    assert zoo.graph[layer].shape == (2, 12, 1)
    assert children_of(zoo, layer, (1, 7, 0)) == [(0, (1, 1, 0)), (1, (1, 0, 0)), (2, (1, 1, 0))]
    assert children_of(zoo, layer, (0, 4, 0)) == [(0, (0, 0, 0)), (1, (0, 2, 0)), (2, (0, 0, 0))]


def test_graph_outer_product_over_split_reads_the_channel_combination_of_the_parts():
    zoo = zoo_model("outer_split_interleaved")
    layer = zoo.layer(OuterProduct)
    # Output feature 1 reads the input features 2 (first part) and 3 (second part); output channel 2
    # of 2 x 2 channels is (1, 0).
    assert zoo.graph[layer].shape == (3, 4, 2)
    assert children_of(zoo, layer, (1, 2, 1)) == [(0, (2, 1, 1)), (0, (3, 0, 1))]

    zoo = zoo_model("outer_split_consecutive")
    layer = zoo.layer(OuterProduct)
    # The parts are the features (0, 1) and (2, 3); output channel 1 is (0, 1).
    assert zoo.graph[layer].shape == (2, 4, 1)
    assert children_of(zoo, layer, (1, 1, 0)) == [(0, (1, 0, 0)), (0, (3, 1, 0))]

    zoo = zoo_model("outer_split_by_index")
    layer = zoo.layer(OuterProduct)
    # The parts are the features (3, 0) and (1, 2); output channel 2 is (1, 0).
    assert zoo.graph[layer].shape == (2, 4, 1)
    assert children_of(zoo, layer, (0, 2, 0)) == [(0, (1, 0, 0)), (0, (3, 1, 0))]
    assert children_of(zoo, layer, (1, 1, 0)) == [(0, (0, 0, 0)), (0, (2, 1, 0))]


@pytest.mark.parametrize(
    ("name", "group_sizes", "leaf_repetitions"),
    [
        pytest.param("factorize_d7_depth2", [1, 2, 2, 2], 1, id="depth2-leaf-with-one-repetition"),
        pytest.param("factorize_d7_depth1_product", [3, 4], 2, id="depth1"),
    ],
)
def test_graph_factorize_reads_the_features_of_its_group(
    name: str, group_sizes: list[int], leaf_repetitions: int
):
    zoo = zoo_model(name)
    layer = zoo.layer(Factorize)
    member = layer.indices.detach().cpu() == 1  # (input features, groups, repetitions)
    num_groups, channels, repetitions = zoo.graph[layer].shape

    assert (num_groups, repetitions) == (len(group_sizes), member.shape[2])
    assert zoo.graph[layer.inputs[0]].shape[2] == leaf_repetitions
    groupings = set()
    for repetition in range(repetitions):
        groups = []
        for group in range(num_groups):
            features = torch.nonzero(member[:, group, repetition]).flatten().tolist()
            # A leaf with one repetition serves every repetition of the layer.
            source = repetition if leaf_repetitions > 1 else 0
            for channel in range(channels):
                node = (group, channel, repetition)
                assert children_of(zoo, layer, node) == [(0, (f, channel, source)) for f in features]
            groups.append(tuple(features))
        assert sorted(len(features) for features in groups) == group_sizes
        assert sorted(f for features in groups for f in features) == list(range(7))
        groupings.add(tuple(groups))
    # The repetitions group the features differently; otherwise the pass could use one grouping for all.
    assert len(groupings) == repetitions


def test_graph_factorize_with_one_repetition_groups_every_repetition_of_its_input_alike():
    zoo = zoo_model("factorize_one_repetition_over_two")
    layer = zoo.layer(Factorize)
    member = layer.indices.detach().cpu() == 1  # (input features, groups, repetitions)

    # The layer has one grouping, but its nodes have the two repetitions of the leaf.
    assert tuple(member.shape) == (5, 2, 1)
    assert zoo.graph[layer.inputs[0]].shape == (5, 2, 2)
    assert zoo.graph[layer].shape == (2, 2, 2)
    groups = [torch.nonzero(member[:, group, 0]).flatten().tolist() for group in (0, 1)]
    assert sorted(len(features) for features in groups) == [2, 3]
    for group, features in enumerate(groups):
        for channel in (0, 1):
            for repetition in (0, 1):
                node = (group, channel, repetition)
                assert children_of(zoo, layer, node) == [(0, (f, channel, repetition)) for f in features]


def test_graph_rat_spn_is_its_root_node():
    zoo = zoo_model("rat_interleaved_r3_depth3")
    model = zoo.model

    assert zoo.graph[model].children == (model.root_node,)
    assert zoo.graph[model].shape == (1, 1, 1)
    assert children_of(zoo, model, (0, 0, 0)) == [(0, (0, 0, 0))]
    # Three root nodes: the root is a Sum over the three channels of the mixing layer.
    assert children_of(zoo, model.root_node, (0, 0, 0)) == [(0, (0, c, 0)) for c in range(3)]


def test_graph_shares_a_module_with_two_parents():
    zoo = zoo_model("node_dag_shared")
    cats = [module for module in zoo.graph if isinstance(module, Cat) and module.dim == 1]
    shared = [module for module in zoo.graph if isinstance(module, Sum) and module is not zoo.model]

    assert len(cats) == 2 and len(shared) == 1
    assert all(shared[0] in zoo.graph[cat].children for cat in cats)


@pytest.mark.parametrize("name", ["cat_features_mixed", "ep_split_by_index", "rat_mixed_leaves"])
def test_leaf_feature_is_missing_with_the_column_of_its_scope(name: str):
    # The reference reads column scope.query[f] for feature f of a leaf and calls the feature missing
    # if that column is NaN. The core must agree: it marginalizes feature f (log-likelihood exactly
    # 0) if and only if that column is missing.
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
                assert marginalized.all(dim=1).tolist() == expected
                assert marginalized.any(dim=1).tolist() == expected


# --------------------------------------------------------------------------------------------------
# The zoo
# --------------------------------------------------------------------------------------------------


def test_zoo_contains_every_supported_module_type_and_leaf_family():
    modules = [module for name in ZOO_NAMES for module in zoo_model(name).model.modules()]
    present = {type(module) for module in modules}

    assert set(SUPPORTED_MODULE_TYPES) <= present
    assert {cls for cls in present if issubclass(cls, LeafModule)} == set(COLUMN_KINDS)
    assert len(COLUMN_KINDS) == 13


def test_discrete_models_are_listed():
    discrete = tuple(name for name in ZOO_NAMES if zoo_model(name).has_discrete_leaves())

    assert discrete == DISCRETE_ZOO_NAMES


def test_zoo_logits_are_not_the_logarithms_of_the_weights():
    # The weights of a sum node are softmax(logits). The weight setters of the core store log(weights);
    # with such logits a pass that takes exp(logits) for the weights would give the same p-values.
    checked = set()
    for name in ZOO_NAMES:
        for module in zoo_model(name).model.modules():
            if isinstance(module, (Sum, ElementwiseSum)):  # RepetitionMixingLayer is a Sum
                total = module.logits.detach().exp().sum(dim=module.sum_dim)
                assert float((total - 1.0).abs().min()) > 0.3, name
                checked.add(type(module))

    assert checked == {Sum, RepetitionMixingLayer, ElementwiseSum}


@pytest.mark.parametrize("name", ZOO_NAMES)
def test_zoo_rows_cover_the_missing_patterns(name: str):
    zoo = zoo_model(name)
    graph = zoo.graph
    num_variables = len(zoo.model.scope.query)
    num_rows = zoo.rows.shape[0]
    num_missing = torch.isnan(zoo.rows[:, list(zoo.model.scope.query)]).sum(dim=1).tolist()
    missing = missing_nodes(graph, zoo.model, zoo.rows)
    scopes = node_scopes(graph, zoo.model)

    assert zoo.rows.shape == (16, zoo.num_columns)
    assert num_missing.count(0) == 4
    assert num_missing.count(num_variables) == 1
    assert num_missing.count(num_variables - 1) >= 2

    # Some product node has neither all nor none of its children observed in some row.
    partly_observed = False
    for module, module_graph in graph.items():
        if module_graph.kind != "product":
            continue
        for edges in module_graph.edges.values():
            children = [missing[(module_graph.children[edge.position], edge.node)] for edge in edges]
            partly_observed |= any(
                0 < sum(child[row] for child in children) < len(edges) for row in range(num_rows)
            )
    assert partly_observed

    # If the model has sum or product nodes between a single variable and the whole scope, one of them
    # is missing in a row with observed values: its parent must not count it as a child.
    between = [
        key
        for key, scope in scopes.items()
        if graph[key[0]].kind in ("sum", "product") and 1 < len(scope) < num_variables
    ]
    dropped = any(
        missing[key][row] for key in between for row in range(num_rows) if num_missing[row] < num_variables
    )
    assert dropped == bool(between)


# --------------------------------------------------------------------------------------------------
# The pass against the node-wise reference
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ZOO_NAMES)
def test_pvalues_match_node_reference(name: str):
    zoo = zoo_model(name)

    pairs = ALL_PAIRS if zoo.num_inner_nodes() <= SMALL_MODEL_NODES else REDUCED_PAIRS

    assert_matches_reference(zoo, pairs)


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("name", ZOO_NAMES)
def test_pvalues_match_node_reference_one_sided(name: str, side: str):
    assert_matches_reference(zoo_model(name), SIDE_PAIRS[side], side=side)


@pytest.mark.parametrize("name", DISCRETE_ZOO_NAMES)
def test_pvalues_match_node_reference_midp(name: str):
    assert_matches_reference(zoo_model(name), MODE_PAIRS, discrete_mode="midp")


@pytest.mark.parametrize("name", DISCRETE_ZOO_NAMES)
def test_pvalues_match_node_reference_randomized(name: str):
    zoo = zoo_model(name)

    assert_matches_reference(zoo, MODE_PAIRS, discrete_mode="randomized", seed=RANDOMIZED_SEED)
    # The random numbers matter on these rows: another seed gives other p-values.
    config = MembershipTestConfig(
        sum_rule=ArithmeticMeanK(), product_rule=Fisher(), discrete_mode="randomized"
    )
    first = membership_pvalues(zoo.model, zoo.rows, config, seed=RANDOMIZED_SEED)
    second = membership_pvalues(zoo.model, zoo.rows, config, seed=RANDOMIZED_SEED + 1)
    assert not torch.equal(first, second)


def test_randomized_mode_without_seed_draws_from_the_global_cpu_generator():
    zoo = zoo_model("ep_split_by_index")
    config = MembershipTestConfig(
        sum_rule=ArithmeticMeanK(), product_rule=Fisher(), discrete_mode="randomized"
    )

    # A fresh CPU generator with a seed and the global CPU generator after manual_seed with the same
    # seed give the same numbers, so both calls draw the same table.
    torch.manual_seed(RANDOMIZED_SEED)
    unseeded = membership_pvalues(zoo.model, zoo.rows, config)
    seeded = membership_pvalues(zoo.model, zoo.rows, config, seed=RANDOMIZED_SEED)

    assert torch.equal(unseeded, seeded)
    assert not torch.equal(unseeded, membership_pvalues(zoo.model, zoo.rows, config))


# --------------------------------------------------------------------------------------------------
# Cases that the node-wise reference cannot describe: literal values
# --------------------------------------------------------------------------------------------------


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
    [
        pytest.param(ArithmeticMeanK, 3.0, id="AMean_K"),
        pytest.param(ArithmeticMeanSqrtW, (0.2**0.5 + 0.3**0.5 + 0.5**0.5) ** 2, id="AMean_sqrtW"),
        pytest.param(MaxP, 1.0, id="maxP"),
    ],
)
def test_repetition_mixing_layer_over_one_repetition_has_one_child_per_weight(
    sum_rule: type[SumCombination], factor: float
):
    # The core adds the three log-weights to the single repetition of the input. The pass counts one
    # child per weight, all with the p-value p of that repetition: the node is K * sum_r w_r * p = 3 p
    # under AMean_K and (sum_r sqrt(w_r))^2 * p under AMean_sqrtW. The distribution of the node is
    # that of its input, so the result is valid, but up to K times larger than p.
    model = mixing_layer_over_one_repetition()
    config = MembershipTestConfig(sum_rule=sum_rule(), product_rule=Bonferroni(), side="left")
    nan = float("nan")
    data = torch.tensor(
        [
            [0.02, 0.05, nan],
            [0.10, 0.30, nan],
            [nan, 0.25, nan],
            [nan, nan, 0.30],
            [nan, nan, nan],
        ],
        dtype=torch.float64,
    )
    # The input of the mixing layer is a Bonferroni product of two leaves: 2 * min, or the only
    # observed value. The root never has more than one observed child and returns it unchanged.
    child = [0.04, 0.20, 0.25]
    # Fourth row: the mixing node is missing. If it counted as observed with the p-value 1, the root
    # would be 2 * min(1, 0.3) = 0.6.
    expected = [factor * p for p in child] + [0.30, 1.0]

    actual = membership_pvalues(model, data, config)

    assert_pvalues_close(actual, expected, rtol=1e-12)


def test_reference_refuses_a_mixing_layer_over_one_repetition():
    # The gradient of the core shows one input entry (with the gradient 1) for the three edges, so the
    # node-wise reference would count one child. It must not be used for such a model.
    with pytest.raises(AssertionError, match=r"read \[1\] input entries, but have 3 weights"):
        extract_graph(mixing_layer_over_one_repetition(), 3)


@pytest.mark.parametrize("dim", [1, 2], ids=["along-features", "along-channels"])
def test_cat_over_inputs_with_different_repetitions_raises_shape_error(dim: int):
    # The constructor of Cat compares the features and the channels of its inputs but not their
    # repetitions, and the log-likelihood of the core then fails inside torch.cat. The pass promises
    # a ShapeError for inputs whose shapes do not fit together.
    scopes = ([0], [1]) if dim == 1 else ([0, 1], [0, 1])
    cat = Cat(inputs=[unit_uniform(scopes[0]), unit_uniform(scopes[1], repetitions=2)], dim=dim)
    model = Product(inputs=cat)
    config = MembershipTestConfig(sum_rule=ArithmeticMeanK(), product_rule=Fisher())
    data = torch.tensor([[0.3, 0.6]], dtype=torch.float64)

    with pytest.raises(ShapeError, match="Cat"):
        membership_pvalues(model, data, config)
