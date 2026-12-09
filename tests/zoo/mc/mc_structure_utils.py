"""Node graph, node-wise reference and model zoo for the structure tests of Membership Circuits.

``extract_graph`` reads the node graph from the core's own log-likelihood: the input tensors of a module
are replaced by autograd leaves, and the gradient of an output entry marks the input entries that this
node reads (with its weight, for a sum). ``reference_pvalues`` then computes the p-values node by node
in plain Python and calls the shipped rules on exactly the observed children of a node, without masks.
``zoo_model`` builds the 31 models of the comparison, each with 16 test rows.
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from typing import Literal

import numpy as np
import torch
from torch import Tensor, nn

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
from spflow.modules.leaves.normal import Normal
from spflow.modules.leaves.poisson import Poisson
from spflow.modules.leaves.uniform import Uniform
from spflow.modules.module import Module
from spflow.modules.ops.cat import Cat
from spflow.modules.ops.split import Split, SplitMode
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
from spflow.utils.cache import Cache
from spflow.zoo.mc.combination import SumNodeContext
from spflow.zoo.mc.config import MembershipTestConfig
from spflow.zoo.mc.leaves import leaf_pvalues
from spflow.zoo.rat.rat_spn import RatSPN
from tests.zoo.mc.mc_test_utils import build_fixture_circuit, default_dtype

# A node is the entry (feature, channel, repetition) of the tensor of its module.
Node = tuple[int, int, int]
NodeKind = Literal["leaf", "product", "sum", "structural"]
# Key under which the core's @cached decorator stores the result of Module.log_likelihood.
_LL_KEY = "log_likelihood"
# The reference puts this value into missing entries and never reads their leaf p-values. The pass uses
# another placeholder, so a leak on either side shows up.
_PLACEHOLDER = 1.0


@dataclass(frozen=True)
class Edge:
    """Entry ``node`` of the input module at ``position``; ``gradient`` is 1 or the normalized sum weight."""

    position: int
    node: Node
    gradient: float


@dataclass(frozen=True)
class ModuleGraph:
    """Nodes of one module (``shape`` of its real tensor) and the input entries that every node reads."""

    kind: NodeKind
    shape: Node
    children: tuple[Module, ...]
    edges: dict[Node, tuple[Edge, ...]]

    def nodes(self) -> list[Node]:
        """Return all nodes of the module."""
        return _nodes(self.shape)

    def child_nodes(self, node: Node) -> list[tuple[int, Node]]:
        """Return the input entries of a node as sorted ``(position, node)`` pairs."""
        return sorted((edge.position, edge.node) for edge in self.edges[node])


Graph = dict[Module, ModuleGraph]


def _nodes(shape: Node) -> list[Node]:
    features, channels, repetitions = shape
    return [(f, c, r) for f in range(features) for c in range(channels) for r in range(repetitions)]


def child_modules(module: Module) -> list[Module]:
    """Return the modules whose log-likelihood tensors ``module`` reads; a split is replaced by its input."""
    if isinstance(module, RatSPN):
        return [module.root_node]
    inputs = module.inputs
    children = list(inputs) if isinstance(inputs, nn.ModuleList) else [inputs]
    return [child.inputs if isinstance(child, Split) else child for child in children]


def _node_kind(module: Module) -> NodeKind:
    if isinstance(module, LeafModule):
        return "leaf"
    if isinstance(module, (Sum, ElementwiseSum)):  # RepetitionMixingLayer is a Sum
        return "sum"
    if isinstance(module, (Product, ElementwiseProduct, OuterProduct, Factorize)):
        return "product"
    if isinstance(module, (Cat, RatSPN)):
        return "structural"
    raise AssertionError(f"The reference has no node rule for {type(module).__name__}.")


def _shapes(model: Module, num_columns: int) -> tuple[dict[Module, Node], Tensor]:
    """Return the real tensor shape of every module below ``model`` and the probe row that gave them."""
    # A row without observed values is in the support of every leaf.
    probe = torch.full(
        (1, num_columns), float("nan"), dtype=torch.float64, device=next(model.parameters()).device
    )
    forward = Cache()
    with torch.no_grad():
        model.log_likelihood(probe, cache=forward)
    # Split modules cache a list of tensors; they are no node layer (see child_modules).
    shapes = {
        module: tuple(result.shape[1:])
        for module, result in forward[_LL_KEY].items()
        if isinstance(result, Tensor)
    }
    return shapes, probe


def extract_graph(model: Module, num_columns: int) -> Graph:
    """Extract the node graph of every module that the log-likelihood of ``model`` evaluates."""
    shapes, probe = _shapes(model, num_columns)
    graph: Graph = {}

    def visit(module: Module) -> None:
        if module in graph:
            return
        kind = _node_kind(module)
        if kind == "leaf":
            graph[module] = ModuleGraph(kind, shapes[module], (), {})
            return
        children = child_modules(module)
        for child in children:
            visit(child)
        edges = _module_edges(module, children, shapes, probe)
        _check_edges(module, kind, edges)
        graph[module] = ModuleGraph(kind, shapes[module], tuple(children), edges)

    visit(model)
    return graph


def _module_edges(
    module: Module, children: Sequence[Module], shapes: dict[Module, Node], probe: Tensor
) -> dict[Node, tuple[Edge, ...]]:
    """Return the input entries of every node of ``module`` with the gradient of the node."""
    cache = Cache()
    variables = []
    for child in children:
        variable = torch.zeros(
            (1, *shapes[child]), dtype=torch.float64, device=probe.device, requires_grad=True
        )
        # The module now reads this tensor instead of evaluating its input.
        cache.set(_LL_KEY, child, variable)
        variables.append(variable)
    with torch.enable_grad():
        out = module.log_likelihood(probe, cache=cache)
        assert tuple(out.shape[1:]) == shapes[module], (type(module).__name__, out.shape, shapes[module])
        edges = {}
        for node in _nodes(shapes[module]):
            gradients = torch.autograd.grad(out[(0, *node)], variables, allow_unused=True, retain_graph=True)
            found = []
            for position, gradient in enumerate(gradients):
                if gradient is None:
                    continue
                gradient = gradient[0].detach().cpu()
                for index in torch.nonzero(gradient).tolist():
                    found.append(Edge(position, tuple(index), float(gradient[tuple(index)])))
            edges[node] = tuple(found)
    return edges


def _check_edges(module: Module, kind: NodeKind, edges: dict[Node, tuple[Edge, ...]]) -> None:
    """Assert that the gradients are those of the kind: 1 per input, or normalized weights for a sum."""
    name = type(module).__name__
    if kind == "sum":
        # A weight of exactly zero would hide a child from the gradient.
        assert bool((module.weights > 0.0).all()), f"{name}: a weight is zero."
    for node, node_edges in edges.items():
        assert node_edges, f"{name}: node {node} reads no input entry."
        entries = [(edge.position, edge.node) for edge in node_edges]
        assert len(set(entries)) == len(entries), f"{name}: node {node} reads an input entry twice."
        gradients = [edge.gradient for edge in node_edges]
        if kind == "sum":
            assert all(gradient > 0.0 for gradient in gradients), f"{name}: node {node}: {gradients}."
            assert abs(math.fsum(gradients) - 1.0) < 1e-12, f"{name}: node {node}: {gradients}."
        else:
            assert all(gradient == 1.0 for gradient in gradients), f"{name}: node {node}: {gradients}."
        if kind == "structural":
            assert len(node_edges) == 1, f"{name}: node {node} reads {len(node_edges)} entries."
    if kind == "sum":
        # An input with a single entry along the mixed axis is broadcast against all weights: the
        # gradient then shows one child where the pass counts one per weight, out of reach of this oracle.
        num_weights = module.logits.shape[module.sum_dim]
        fan_ins = {len(node_edges) for node_edges in edges.values()}
        message = (
            f"{name}: the sum nodes read {sorted(fan_ins)} input entries, but have {num_weights} weights."
        )
        assert fan_ins == {num_weights}, message


def node_scopes(graph: Graph, model: Module) -> dict[tuple[Module, Node], frozenset[int]]:
    """Return the data columns that every node below ``model`` depends on."""
    scopes: dict[tuple[Module, Node], frozenset[int]] = {}

    def visit(module: Module) -> None:
        module_graph = graph[module]
        if (module, module_graph.nodes()[0]) in scopes:
            return
        if module_graph.kind == "leaf":
            columns = module.scope.query
            for node in module_graph.nodes():
                scopes[(module, node)] = frozenset({columns[node[0]]})
            return
        for child in module_graph.children:
            visit(child)
        for node, edges in module_graph.edges.items():
            parts = [scopes[(module_graph.children[edge.position], edge.node)] for edge in edges]
            scopes[(module, node)] = frozenset().union(*parts)

    visit(model)
    return scopes


def missing_nodes(graph: Graph, model: Module, data: Tensor) -> dict[tuple[Module, Node], list[bool]]:
    """Return for every node and row whether all columns of the scope of the node are missing."""
    missing = torch.isnan(data).tolist()
    return {
        key: [all(row[column] for column in scope) for row in missing]
        for key, scope in node_scopes(graph, model).items()
    }


# Value of one node for every row; None stands for a missing node.
Values = list[float | None]


def _clip(value: float) -> float:
    return min(max(value, 0.0), 1.0)


def _tensor(values: Sequence) -> Tensor:
    return torch.tensor(values, dtype=torch.float64, device="cpu")


def _leaf_values(
    leaf: Module, shape: Node, data: Tensor, config: MembershipTestConfig, uniforms: Tensor | None
) -> dict[Node, Values]:
    """Return the p-values of the nodes of a leaf module; a node is missing where its column is NaN."""
    columns = list(leaf.scope.query)
    missing = torch.isnan(data[:, columns]).tolist()
    table = leaf_pvalues(
        leaf,
        torch.where(torch.isnan(data), _PLACEHOLDER, data)[:, columns],
        side=config.side,
        discrete_mode=config.discrete_mode,
        uniforms=None if uniforms is None else uniforms[:, columns],
    )
    assert tuple(table.shape[1:]) == shape
    table = table.detach().cpu().tolist()
    return {
        (f, c, r): [None if missing[row][f] else table[row][f][c][r] for row in range(len(table))]
        for f, c, r in _nodes(shape)
    }


def _inner_values(
    module_graph: ModuleGraph,
    inputs: Sequence[dict[Node, Values]],
    num_rows: int,
    config: MembershipTestConfig,
) -> dict[Node, Values]:
    """Return the p-values of the nodes of a sum, product or pass-through module from those of its inputs.

    A node merges exactly its observed children in a row and is missing without any. The cases with the same
    number of observed children share one call of the rule, on a tensor that holds exactly these children.
    """
    if module_graph.kind == "structural":
        return {node: inputs[edges[0].position][edges[0].node] for node, edges in module_graph.edges.items()}
    result: dict[Node, Values] = {node: [None] * num_rows for node in module_graph.edges}
    # Number of observed children -> cases (node, row, their p-values, normalized weights of the node).
    groups: dict[int, list[tuple[Node, int, list[float], list[float]]]] = {}
    for node, edges in module_graph.edges.items():
        children = [inputs[edge.position][edge.node] for edge in edges]
        # The gradients of a sum node are its weights; they sum to 1 up to rounding only.
        total = math.fsum(edge.gradient for edge in edges)
        weights = [edge.gradient / total for edge in edges]
        for row in range(num_rows):
            observed = [child[row] for child in children if child[row] is not None]
            if not observed:
                continue
            if module_graph.kind == "sum":
                assert len(observed) == len(children), "The children of a sum node are not missing together."
            groups.setdefault(len(observed), []).append((node, row, observed, weights))
    for count, cases in groups.items():
        p = _tensor([case[2] for case in cases])
        if module_graph.kind == "sum":
            weights = _tensor([case[3] for case in cases])
            merged = config.sum_rule.combine(p, weights=weights, context=SumNodeContext(num_children=count))
        else:  # a single observed child is passed on unchanged
            merged = p[:, 0] if count == 1 else config.product_rule.combine(p)
        for (node, row, _, _), value in zip(cases, merged.tolist()):
            result[node][row] = _clip(value)
    return result


def reference_pvalues(
    graph: Graph, model: Module, data: Tensor, config: MembershipTestConfig, *, seed: int | None = None
) -> Tensor:
    """Compute the membership p-values of the rows ``data`` node by node, as ``float64`` on the CPU.

    The children of a node come from ``graph`` alone. A leaf node is missing if its column is NaN, a
    product node merges its observed children and is missing without any, a sum node is missing or
    merges all its children, and a missing root gives 1. ``seed`` seeds the randomized mode.
    """
    data = data.detach().to(device="cpu", dtype=torch.float64)
    uniforms = None
    if config.discrete_mode == "randomized":
        assert seed is not None, "The reference needs the seed of the randomized mode."
        # The documented table of the pass: one number per row and data column.
        generator = torch.Generator(device="cpu").manual_seed(seed)
        uniforms = torch.rand(tuple(data.shape), generator=generator, dtype=torch.float64, device="cpu")

    values: dict[Module, dict[Node, Values]] = {}

    def evaluate(module: Module) -> dict[Node, Values]:
        if module not in values:
            module_graph = graph[module]
            if module_graph.kind == "leaf":
                values[module] = _leaf_values(module, module_graph.shape, data, config, uniforms)
            else:
                inputs = [evaluate(child) for child in module_graph.children]
                values[module] = _inner_values(module_graph, inputs, data.shape[0], config)
        return values[module]

    assert graph[model].shape == (1, 1, 1), "The reference needs a model with a single root node."
    root = evaluate(model)[(0, 0, 0)]
    return _tensor([1.0 if value is None else value for value in root])


# Model zoo

NUM_CATEGORIES = 4
DISCRETE_KINDS = ("binary", "category", "count", "decreasing count")
# Every supported leaf family: (kind of the values of its columns in the test rows, its scope in the model
# cat_features_mixed, its parameters). A pair (low, high) is drawn per entry, a number is constant; the
# tail values of the test rows are unlikely in every node. In cat_features_mixed the scopes are neither
# sorted nor contiguous and two run in descending column order: a feature index is not a column index.
_FAMILIES: dict[type[LeafModule], tuple[str, list[int], dict[str, float | tuple[float, float]]]] = {
    Normal: ("real", [9, 0], {"loc": (-1.0, 1.0), "scale": (0.6, 1.6)}),
    LogNormal: ("positive", [3], {"loc": (-0.5, 0.5), "scale": (0.4, 0.7)}),
    Exponential: ("decreasing positive", [12], {"rate": (0.5, 2.0)}),
    Gamma: ("positive", [1], {"concentration": (3.0, 5.0), "rate": (1.5, 3.0)}),
    Laplace: ("real", [7], {"loc": (-1.0, 1.0), "scale": (0.3, 0.6)}),
    # The core fills a missing value with the lower bound, which must be in the support of every node.
    Uniform: ("bounded", [5], {"low": -4.1, "high": (4.05, 4.2)}),
    Histogram: ("real", [14], {}),
    Bernoulli: ("binary", [2], {"probs": (0.01, 0.04)}),
    Categorical: ("category", [10], {}),
    Poisson: ("count", [13, 4], {"rate": (6.0, 9.0)}),
    Geometric: ("decreasing count", [6], {"probs": (0.3, 0.6)}),
    Binomial: ("count", [11], {"total_count": 30.0, "probs": (0.35, 0.65)}),
    Hypergeometric: ("count", [8], {"K": 12.0, "N": 30.0, "n": 10.0}),
}
COLUMN_KINDS = {cls: kind for cls, (kind, _, _) in _FAMILIES.items()}


class _Source:
    """Seeded source of ``float64`` parameters on the default device, drawn with a CPU generator."""

    def __init__(self, seed: int) -> None:
        self._generator = torch.Generator(device="cpu").manual_seed(seed)
        self.device = torch.empty(0).device

    def tensor(self, values: Sequence) -> Tensor:
        return torch.tensor(values, dtype=torch.float64, device=self.device)

    def uniform(self, low: float, high: float, *shape: int) -> Tensor:
        drawn = torch.rand(shape, generator=self._generator, dtype=torch.float64, device="cpu")
        return (low + (high - low) * drawn).to(self.device)

    def weights(self, *shape: int, dim: int) -> Tensor:
        """Return positive weights that sum to 1 along ``dim`` and are far from uniform."""
        drawn = self.uniform(0.1, 1.0, *shape)
        return drawn / drawn.sum(dim=dim, keepdim=True)


@contextmanager
def _global_seed(seed: int) -> Iterator[None]:
    """Seed (and afterwards restore) the global streams that Factorize and RatSPN draw from."""
    torch_state, numpy_state = torch.get_rng_state(), np.random.get_state()  # noqa: NPY002
    torch.manual_seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    try:
        yield
    finally:
        torch.set_rng_state(torch_state)
        np.random.set_state(numpy_state)  # noqa: NPY002


def _leaf(
    s: _Source, cls: type[LeafModule], scope: Sequence[int], channels: int = 1, repetitions: int = 1, **kwargs
) -> LeafModule:
    """Build a leaf with the parameters of ``_FAMILIES``; ``kwargs`` holds those of other families."""
    shape = (len(scope), channels, repetitions)
    for name, value in _FAMILIES[cls][2].items():
        if isinstance(value, tuple):
            kwargs[name] = s.uniform(*value, *shape)
        else:
            kwargs[name] = torch.full(shape, value, dtype=torch.float64, device=s.device)
    return cls(scope=Scope(list(scope)), **kwargs)


def _mixed_family_leaves(s: _Source) -> list[LeafModule]:
    """Return one leaf with two channels per family; the outer bins and the last category are unlikely."""
    shape = (1, 2, 1)
    inner = s.uniform(-1.0, 1.0, *shape, 3)
    outer = s.uniform(-6.0, -5.0, *shape, 1)
    common = s.uniform(-0.5, 0.5, *shape, NUM_CATEGORIES - 1)
    rare = s.uniform(-5.0, -4.0, *shape, 1)
    kwargs = {
        # Bin edges that float32 holds exactly.
        Histogram: {
            "bin_edges": s.tensor([-12.0, -2.5, -1.0, 0.5, 2.5, 12.0]),
            "logits": torch.cat([outer, inner, outer + 0.5], dim=-1),
        },
        Categorical: {"logits": torch.cat([common, rare], dim=-1)},
    }
    return [_leaf(s, cls, family[1], 2, **kwargs.get(cls, {})) for cls, family in _FAMILIES.items()]


def _sum(s: _Source, inputs: Module | list[Module], *shape: int) -> Sum:
    """Return a Sum with random weights of the given shape, normalized over the input channels."""
    return Sum(inputs=inputs, weights=s.weights(*shape, dim=1))


def _mixing_layer(s: _Source, inputs: Module, channels: int, repetitions: int, features: int = 1) -> Module:
    """Return a RepetitionMixingLayer whose weights differ between the repetitions."""
    layer = RepetitionMixingLayer(inputs=inputs, out_channels=channels, num_repetitions=repetitions)
    # The constructor normalizes along the channels: with one channel the weights start uniform.
    layer.log_weights = s.weights(features, channels, repetitions, dim=2).log()
    return layer


def _shift_logits(s: _Source, model: Module) -> None:
    """Add a constant per sum node to the logits of every sum module, which leaves the weights unchanged.

    The weight setters of the core store log(weights): without the shift a pass that takes exp(logits)
    for the weights would give the same p-values.
    """
    for module in model.modules():
        if not isinstance(module, (Sum, ElementwiseSum)):  # RepetitionMixingLayer is a Sum
            continue
        shape = list(module.logits.shape)
        shape[module.sum_dim] = 1
        # At least 0.5 away from zero: exp(logits) sums to less than 0.61 or to more than 1.64.
        distance = s.uniform(0.5, 1.5, *shape)
        shift = torch.where(s.uniform(0.0, 1.0, *shape) < 0.5, -distance, distance)
        module.log_weights = module.logits.detach() + shift


def _head(s: _Source, layer: Module) -> Module:
    """Put sums, a product over the features and mixtures down to a single root on top of a layer.

    The sums directly above the layer have their own weights for every node, so the root changes if two
    nodes of the layer are exchanged; a plain product would not notice an exchange of features.
    """
    features, channels, repetitions = _shapes(layer, max(layer.scope.query) + 1)[0][layer]
    inner = _sum(s, layer, features, channels, 2, repetitions)
    root = _sum(s, Product(inputs=inner), 1, 2, 1, repetitions)
    return _mixing_layer(s, root, 1, repetitions) if repetitions > 1 else root


Builder = Callable[[_Source], Module]
Leaf = tuple  # (family, scope[, channels[, repetitions]]), the arguments of _leaf


def _over_leaves(layer: Callable[..., Module], *leaves: Leaf, **kwargs) -> Builder:
    """Return the builder of ``_head`` over ``layer(inputs=[leaves], **kwargs)``."""
    return lambda s: _head(s, layer(inputs=[_leaf(s, *leaf) for leaf in leaves], **kwargs))


def _over_split(layer: Callable[..., Module], split: type[Split], leaf: Leaf, **kwargs) -> Builder:
    """Return the builder of ``_head`` over ``layer`` over a split (``kwargs``) of a leaf."""
    return lambda s: _head(s, layer(inputs=split(_leaf(s, *leaf), **kwargs)))


def _elementwise_sum(inputs: Sequence[tuple[type[LeafModule], int]], *weight_shape: int) -> Builder:
    """Return the builder of an ElementwiseSum over leaves (family, channels), weights (F, Ci, Co, I, R)."""

    def build(s: _Source) -> Module:
        leaves = [
            _leaf(s, cls, range(weight_shape[0]), channels, weight_shape[4]) for cls, channels in inputs
        ]
        return _head(s, ElementwiseSum(inputs=leaves, weights=s.weights(*weight_shape, dim=3)))

    return build


def _rat_spn(leaves: Sequence[Leaf], *, roots: int, repetitions: int, **kwargs) -> Builder:
    """Return the builder of a RatSPN with two nodes per region over leaves with two channels."""

    def build(s: _Source) -> Module:
        modules = [_leaf(s, cls, scope, 2, repetitions) for cls, scope in leaves]
        model = RatSPN(
            leaf_modules=modules, n_root_nodes=roots, n_region_nodes=2, num_repetitions=repetitions, **kwargs
        )
        mixing = model.root_node if roots == 1 else model.root_node.inputs
        mixing.log_weights = s.weights(1, roots, repetitions, dim=2).log()  # see _mixing_layer
        return model

    return build


def _node_dag_shared(s: _Source) -> Module:
    """A directed acyclic graph: one Sum module is an input of two Product modules."""
    shared = _sum(s, _leaf(s, Normal, [2, 3], 3), 2, 3, 1, 1)
    left = Product(inputs=[_leaf(s, Normal, [0, 1]), shared])
    right = Product(inputs=[shared, _leaf(s, Laplace, [1, 0])])
    return _sum(s, [left, right], 1, 2, 1, 1)


def _node_product_root(s: _Source) -> Module:
    """A product node at the root, over two leaves and a sum of two products."""
    components = [Product(inputs=[_leaf(s, Normal, [1]), _leaf(s, Laplace, [2])]) for _ in range(2)]
    mixture = _sum(s, components, 1, 2, 1, 1)
    return Product(inputs=[_leaf(s, Normal, [0]), mixture, _leaf(s, Laplace, [3])])


def _node_separated_mixture(s: _Source) -> Module:
    """A mixture of two far apart products: the product rule can exceed 1 while the sum stays below 1."""
    leaves = [
        [{"type": "gaussian", "scope": v, "mean": c + 0.3 * v, "stdev": 1.0 + 0.2 * v} for v in range(3)]
        for c in (-4.0, 4.0)
    ]
    components = [{"type": "product", "children": children} for children in leaves]
    return build_fixture_circuit({"type": "sum", "weights": [0.3, 0.7], "children": components})


def _layered_sum_product(s: _Source) -> Module:
    inner = _sum(s, _leaf(s, Normal, range(4), 3), 4, 3, 2, 1)
    return _sum(s, Product(inputs=inner), 1, 2, 1, 1)


def _factorize_below_product(s: _Source) -> Module:
    """Factorize of 7 features into groups of 4 and 3, directly below a Product."""
    factorize = Factorize(inputs=[_leaf(s, Laplace, range(7), 3, 2)], depth=1, num_repetitions=2)
    return _mixing_layer(s, _sum(s, Product(inputs=factorize), 1, 3, 1, 2), 1, 2)


def _sum_repetition_broadcast(s: _Source) -> Module:
    """Sums whose weights have more (lower Sum) or fewer (upper Sum) repetitions than their input."""
    widened = _sum(s, _leaf(s, Normal, range(3), 3), 3, 3, 2, 2)
    return _mixing_layer(s, _sum(s, Product(inputs=widened), 1, 2, 1, 1), 1, 2)


def _mixing_layer_two_channels(s: _Source) -> Module:
    mixing = _mixing_layer(s, Product(inputs=_leaf(s, Normal, range(3), 2, 3)), 2, 3)
    return _sum(s, mixing, 1, 2, 1, 1)


# The configurations of the comparison rotate along this order, with the RatSPN models last.
_BUILDERS: dict[str, Builder] = {
    # The node-style circuit of the reference fixtures: every module holds a single node.
    "node_fixture": lambda s: build_fixture_circuit(),
    "node_dag_shared": _node_dag_shared,
    "node_product_root": _node_product_root,
    "node_separated_mixture": _node_separated_mixture,
    "layered_sum_product": _layered_sum_product,
    "cat_features_mixed": lambda s: _head(s, Cat(inputs=_mixed_family_leaves(s), dim=1)),
    "cat_channels": _over_leaves(
        Cat, (Normal, range(3), 2), (Laplace, range(3), 3), (Normal, range(3)), dim=2
    ),
    # The input in the middle has one channel and is broadcast.
    "ep_list_broadcast": _over_leaves(
        ElementwiseProduct, (Normal, [0, 1, 2], 2), (Laplace, [3, 4, 5]), (Normal, [6, 7, 8], 2)
    ),
    # A split input needs channels divisible by the number of splits (2 by default).
    "ep_split_consecutive_k2": _over_split(ElementwiseProduct, SplitConsecutive, (Normal, range(6), 2, 2)),
    "ep_split_consecutive_k3": _over_split(
        ElementwiseProduct, SplitConsecutive, (Normal, range(6), 3, 2), num_splits=3
    ),
    "ep_split_interleaved_k2": _over_split(ElementwiseProduct, SplitInterleaved, (Normal, range(6), 2, 2)),
    "ep_split_interleaved_k4": _over_split(
        ElementwiseProduct, SplitInterleaved, (Laplace, range(8), 4), num_splits=4
    ),
    # A discrete leaf whose features are not in column order.
    "ep_split_by_index": _over_split(
        ElementwiseProduct, SplitByIndex, (Poisson, [4, 0, 5, 1, 3, 2], 2), indices=[[0, 5, 2], [4, 1, 3]]
    ),
    "outer_list_2x3": _over_leaves(OuterProduct, (Normal, [0, 1], 2), (Laplace, [2, 3], 3)),
    "outer_list_three_inputs": _over_leaves(
        OuterProduct, (Normal, [0, 1], 2), (Normal, [2, 3], 3), (Laplace, [4, 5], 2)
    ),
    "outer_split_interleaved": _over_split(OuterProduct, SplitInterleaved, (Normal, range(6), 2, 2)),
    "outer_split_consecutive": _over_split(OuterProduct, SplitConsecutive, (Laplace, range(4), 2)),
    # Unlike an elementwise product, an outer product depends on the order of the parts.
    "outer_split_by_index": _over_split(
        OuterProduct, SplitByIndex, (Normal, [2, 0, 3, 1], 2), indices=[[3, 0], [1, 2]]
    ),
    # Discrete inputs; the one in the middle has one channel.
    "elementwise_sum": _elementwise_sum([(Poisson, 2), (Binomial, 1), (Poisson, 2)], 3, 2, 2, 3, 2),
    # Five different axis lengths of the weights, so that a count taken from the wrong axis shows up.
    "elementwise_sum_ci3_co2": _elementwise_sum(
        [(Normal, 3), (Laplace, 1), (Normal, 3), (Laplace, 3)], 5, 3, 2, 4, 1
    ),
    # Groups of 2, 2, 2 and 1; the leaf has one repetition, the layer three.
    "factorize_d7_depth2": _over_leaves(Factorize, (Normal, range(7), 2), depth=2, num_repetitions=3),
    "factorize_d7_depth1_product": _factorize_below_product,
    # One grouping (of 3 and 2) for both repetitions of the leaf.
    "factorize_one_repetition_over_two": _over_leaves(
        Factorize, (Normal, range(5), 2, 2), depth=1, num_repetitions=1
    ),
    "sum_repetition_broadcast": _sum_repetition_broadcast,
    "mixing_layer_two_channels": _mixing_layer_two_channels,
    # Every feature and channel has its own weights; the other mixing layers have one feature.
    "mixing_layer_four_features": lambda s: _head(
        s, _mixing_layer(s, _leaf(s, Normal, range(4), 2, 3), 2, 3, features=4)
    ),
    "rat_ep_d6": _rat_spn([(Normal, range(6))], roots=1, repetitions=2, depth=2, outer_product=False),
    "rat_outer_d7": _rat_spn([(Normal, range(7))], roots=1, repetitions=2, depth=2, outer_product=True),
    "rat_interleaved_r3_depth3": _rat_spn(
        [(Normal, range(9))], roots=3, repetitions=3, depth=3, split_mode=SplitMode.interleaved(num_splits=2)
    ),
    "rat_one_repetition_two_roots": _rat_spn([(Laplace, range(8))], roots=2, repetitions=1, depth=2),
    # Interleaved columns of a continuous and a discrete leaf.
    "rat_mixed_leaves": _rat_spn(
        [(Normal, [0, 2, 4, 6]), (Poisson, [7, 5, 3, 1])], roots=1, repetitions=2, depth=2, outer_product=True
    ),
}
ZOO_NAMES = tuple(_BUILDERS)
# Models with a last data column that belongs to no leaf.
_UNUSED_COLUMN = ("cat_features_mixed", "rat_mixed_leaves")


@dataclass(frozen=True)
class ZooModel:
    """A ``float64`` model of the zoo with one root node, its node graph and its CPU test rows."""

    name: str
    model: Module
    num_columns: int
    graph: Graph
    rows: Tensor

    def leaves(self) -> list[LeafModule]:
        """Return the leaf modules of the model."""
        return [module for module in self.graph if isinstance(module, LeafModule)]

    def layer(self, cls: type[Module]) -> Module:
        """Return the only module of exactly this class in the model."""
        found = [module for module in self.graph if type(module) is cls]
        assert len(found) == 1, f"{self.name} has {len(found)} modules of type {cls.__name__}."
        return found[0]


@cache
def zoo_model(name: str) -> ZooModel:
    """Build a model of the zoo, its node graph and its test rows; the result is reused."""
    # The seed depends on the name alone: a new model does not change the other models.
    seed = zlib.crc32(name.encode())
    # Several modules create buffers (and partly weights) in the default dtype.
    with default_dtype(torch.float64), _global_seed(seed):
        source = _Source(seed)
        model = _BUILDERS[name](source)
        _shift_logits(source, model)
    num_columns = max(model.scope.query) + 1 + (name in _UNUSED_COLUMN)
    graph = extract_graph(model, num_columns)
    return ZooModel(name, model, num_columns, graph, _test_rows(model, graph, num_columns, seed))


# Test rows


def _uniform(generator: torch.Generator) -> float:
    return float(torch.rand((), generator=generator, dtype=torch.float64, device="cpu"))


def _draw_value(kind: str, generator: torch.Generator, distance: float, tail: int) -> float:
    """Draw the value of one column, see :func:`_test_rows`; ``tail`` is +1 or -1."""

    def integer(low: int, high: int) -> float:
        return float(torch.randint(low, high, (), generator=generator, device="cpu"))

    central = distance == 0.0
    # Bernoulli, Geometric and Exponential leaves have one unlikely tail only (the zoo makes the outcome
    # 1 unlikely), and categories have no order.
    if kind == "binary":
        return 0.0 if central else 1.0
    if kind == "category":
        return integer(0, NUM_CATEGORIES - 1) if central else NUM_CATEGORIES - 1.0
    if kind in ("count", "decreasing count"):
        if central:
            return integer(4, 9)
        return integer(25, 31) if tail > 0 or kind == "decreasing count" else 0.0
    if central:
        value = float(torch.randn((), generator=generator, dtype=torch.float64, device="cpu"))
    elif kind == "bounded":
        # Just inside the support of the Uniform leaf, whose bounds are about -4.1 and 4.1.
        value = tail * (4.0 - 0.08 * _uniform(generator))
    else:
        value = tail * distance * (1.0 + 0.3 * _uniform(generator))
    if kind in ("real", "bounded"):
        return value
    return math.exp(0.7 * (value if kind == "positive" or central else abs(value)))


def inner_nodes(graph: Graph, model: Module) -> dict[tuple[Module, Node], frozenset[int]]:
    """Return the sum and product nodes over more than one but not all variables, with their scopes."""
    num_variables = len(model.scope.query)
    return {
        key: scope
        for key, scope in node_scopes(graph, model).items()
        if graph[key[0]].kind in ("sum", "product") and 1 < len(scope) < num_variables
    }


def _engineered_scopes(model: Module, graph: Graph) -> list[list[int]]:
    """Return the scope of a small and of a large inner node, or the two halves of the variables."""
    variables = sorted(model.scope.query)
    ordered = sorted(set(inner_nodes(graph, model).values()), key=lambda scope: (len(scope), sorted(scope)))
    half = len(variables) // 2
    small = sorted(ordered[0]) if ordered else variables[:half]
    large = sorted(ordered[-1]) if len(ordered) > 1 else variables[half:]
    return [small, large]


def _test_rows(model: Module, graph: Graph, num_columns: int, seed: int) -> Tensor:
    """Build the 16 rows of a model: complete rows, random missing values and engineered patterns.

    A row draws its values ``distance`` scale units into a tail (0: near the centre), in the upper or
    lower tail (``sign`` +1 or -1) or in a random tail per column (``sign`` 0). The rules at sum nodes
    multiply with the fan-in, so the root is 1 unless the leaf p-values of a row are small.
    """
    generator = torch.Generator(device="cpu").manual_seed(seed)
    variables = sorted(model.scope.query)
    nan = float("nan")
    leaf_kinds = {
        column: COLUMN_KINDS[type(leaf)]
        for leaf in graph
        if isinstance(leaf, LeafModule)
        for column in leaf.scope.query
    }
    # A column that belongs to no leaf holds real values.
    kinds = [leaf_kinds.get(column, "real") for column in range(num_columns)]

    def draw(distance: float, sign: int) -> list[float]:
        row = []
        for kind in kinds:
            tail = sign or (1 if _uniform(generator) < 0.5 else -1)  # sign 0: a random tail per column
            row.append(_draw_value(kind, generator, distance, tail))
        return row

    def keep(row: list[float], observed: Sequence[int]) -> list[float]:
        return [value if column in observed else nan for column, value in enumerate(row)]

    def drop(row: list[float], missing: Sequence[int]) -> list[float]:
        return [nan if column in missing else value for column, value in enumerate(row)]

    rows = [draw(0.0, 0), draw(3.0, 1), draw(3.0, -1), draw(5.0, 0)]
    # Missing completely at random, about 35 percent, with at least one variable missing and one observed.
    for distance, sign in ((0.0, 0), (3.0, 0), (5.0, 1), (5.0, -1), (8.0, 0)):
        drawn = torch.rand(len(variables), generator=generator, dtype=torch.float64, device="cpu")
        mask = (drawn < 0.35).tolist()
        position = int(torch.randint(0, len(variables), (), generator=generator, device="cpu"))
        if not any(mask) or all(mask):
            mask[position] = not mask[position]
        rows.append(drop(draw(distance, sign), [v for v, hidden in zip(variables, mask) if hidden]))
    rows.append([nan] * num_columns)
    rows.append(keep(draw(3.0, 1), variables[:1]))
    rows.append(keep(draw(5.0, -1), variables[-2:-1]))
    # A missing small or large inner node, which its parent must drop. One tail per row: a one-sided
    # test is informative only if no observed value lies in the other tail.
    for scope, sign in zip(_engineered_scopes(model, graph), (1, -1)):
        rows.append(drop(draw(3.0, sign), scope))
        rows.append(keep(draw(5.0, sign), scope))
    return torch.tensor(rows, dtype=torch.float64, device="cpu")
