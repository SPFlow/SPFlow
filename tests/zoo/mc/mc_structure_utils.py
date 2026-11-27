"""Node graph, node-wise reference and model zoo for the structure tests of Membership Circuits.

The reference in this file does not know how a module indexes its inputs. It takes the node graph of
a model from the core's own forward pass: the log-likelihood tensors of the inputs of a module are
replaced by leaf variables of autograd, and the gradient of one output entry marks the input entries
that this node reads. The membership p-values are then computed node by node in plain Python: the
children of every node are collected from the graph, and the shipped combination rules are called on
tensors that hold exactly the observed children of nodes, without masks. The rules and the leaf
p-values have their own tests; this file is about the wiring.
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
from tests.zoo.mc.mc_test_utils import default_dtype, load_fixture

# A node is the entry (feature, channel, repetition) of the tensor of its module.
Node = tuple[int, int, int]
NodeKind = Literal["leaf", "product", "sum", "structural"]
# Key under which the core's @cached decorator stores the result of Module.log_likelihood.
_LL_KEY = "log_likelihood"
# Value that the reference puts into missing entries before it asks for leaf p-values. It never reads
# the p-value of such an entry. The pass uses another placeholder, so a leak on either side shows up.
_PLACEHOLDER = 1.0


@dataclass(frozen=True)
class Edge:
    """One input entry that a node reads.

    Attributes:
        position: Index of the input module in ``ModuleGraph.children``.
        node: Entry of the tensor of that input module.
        gradient: Derivative of the log-likelihood of the node with respect to the log-likelihood of
            the input entry, at equal inputs: 1 for a product or a pass-through, the normalized
            mixture weight for a sum.
    """

    position: int
    node: Node
    gradient: float


@dataclass(frozen=True)
class ModuleGraph:
    """Nodes of one module and the input entries that each of them reads.

    Attributes:
        kind: Role of the nodes of the module in the reference.
        shape: ``(features, channels, repetitions)`` of the real log-likelihood tensor of the module.
        children: Modules whose log-likelihood tensors the module reads; empty for a leaf.
        edges: Input entries of every node; empty for a leaf.
    """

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
    """Return all entries of a tensor with the shape ``(features, channels, repetitions)``."""
    features, channels, repetitions = shape
    return [(f, c, r) for f in range(features) for c in range(channels) for r in range(repetitions)]


# --------------------------------------------------------------------------------------------------
# Node graph from the core's forward pass
# --------------------------------------------------------------------------------------------------


def module_device(module: Module) -> torch.device:
    """Return the device of the parameters (or buffers) of a module."""
    for tensor in list(module.parameters()) + list(module.buffers()):
        return tensor.device
    return torch.device("cpu")


def child_modules(module: Module) -> list[Module]:
    """Return the modules whose log-likelihood tensors ``module`` reads.

    A split module returns a list of tensors and is no node layer of its own: it is replaced by its
    input, so that the gradient describes the slicing of the split module too.
    """
    if isinstance(module, RatSPN):
        return [module.root_node]
    inputs = module.inputs
    children = list(inputs) if isinstance(inputs, nn.ModuleList) else [inputs]
    return [child.inputs if isinstance(child, Split) else child for child in children]


def _node_kind(module: Module) -> NodeKind:
    """Return how the reference treats the nodes of a module."""
    if isinstance(module, LeafModule):
        return "leaf"
    if isinstance(module, (Sum, ElementwiseSum)):  # RepetitionMixingLayer is a Sum
        return "sum"
    if isinstance(module, (Product, ElementwiseProduct, OuterProduct, Factorize)):
        return "product"
    if isinstance(module, (Cat, RatSPN)):
        return "structural"
    raise AssertionError(f"The reference has no node rule for {type(module).__name__}.")


def extract_graph(model: Module, num_columns: int) -> Graph:
    """Extract the node graph of every module of a model from the core's log-likelihood.

    Args:
        model: Circuit.
        num_columns: Number of data columns.

    Returns:
        The graph of every module that the log-likelihood of ``model`` evaluates.
    """
    # A row without observed values is in the support of every leaf, and only the shapes are needed.
    probe = torch.full((1, num_columns), float("nan"), dtype=torch.float64, device=module_device(model))
    forward = Cache()
    with torch.no_grad():
        model.log_likelihood(probe, cache=forward)
    # Split modules cache a list of tensors; they are no node layer (see child_modules).
    shapes = {
        module: tuple(result.shape[1:])
        for module, result in forward[_LL_KEY].items()
        if isinstance(result, Tensor)
    }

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
    """Assert that the gradients look as the kind of the module promises.

    A product or pass-through node has the gradient 1 for each of its inputs. The gradients of a sum
    node are its normalized weights. A weight of exactly zero would hide a child from the gradient,
    so a sum module must not have one, and every node must show one child per weight.
    """
    name = type(module).__name__
    if kind == "sum":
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
        # The core broadcasts an input with a single entry along the mixed axis against all weights of
        # that axis. The gradient then shows one input entry with the gradient 1 for several edges, and
        # the reference would see one child where the pass counts one child per weight: such a module
        # is out of the reach of this oracle.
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


# --------------------------------------------------------------------------------------------------
# Node-wise reference
# --------------------------------------------------------------------------------------------------

# Value of one node for every row; None stands for a missing node.
Values = list[float | None]


def _clip(value: float) -> float:
    return min(max(value, 0.0), 1.0)


def _tensor(values: Sequence) -> Tensor:
    return torch.tensor(values, dtype=torch.float64, device="cpu")


def _merge_product_cases(cases: Sequence[Sequence[float]], config: MembershipTestConfig) -> list[float]:
    """Return the p-values of product nodes from the p-values of their observed children.

    Args:
        cases: One entry per product node and row: the p-values of the observed children, at least one.
        config: Test configuration.

    Returns:
        One p-value per case, clipped to ``[0, 1]``.
    """
    merged = [float("nan")] * len(cases)
    by_count: dict[int, list[int]] = {}
    for index, children in enumerate(cases):
        by_count.setdefault(len(children), []).append(index)
    for count, members in by_count.items():
        if count == 1:
            for index in members:
                merged[index] = cases[index][0]
            continue
        # The cases with the same number of observed children share one call of the rule, on a tensor
        # of shape (cases, k_obs) that holds exactly these children: no mask and no padding.
        out = config.product_rule.combine(_tensor([cases[index] for index in members]))
        for index, value in zip(members, out.tolist()):
            merged[index] = _clip(value)
    return merged


def _merge_sum_cases(
    cases: Sequence[Sequence[float]], weights: Sequence[Sequence[float]], config: MembershipTestConfig
) -> list[float]:
    """Return the p-values of sum nodes from the p-values of all their children.

    Args:
        cases: One entry per sum node and row: the p-values of all ``K`` children.
        weights: The normalized weights of the node of each case.
        config: Test configuration.

    Returns:
        One p-value per case, clipped to ``[0, 1]``.
    """
    context = SumNodeContext(num_children=len(cases[0]))
    out = config.sum_rule.combine(_tensor(cases), weights=_tensor(weights), context=context)
    return [_clip(value) for value in out.tolist()]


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
    """Return the p-values of the nodes of a sum, product or pass-through module from those of its inputs."""
    if module_graph.kind == "structural":
        return {node: inputs[edges[0].position][edges[0].node] for node, edges in module_graph.edges.items()}

    result: dict[Node, Values] = {node: [None] * num_rows for node in module_graph.edges}
    # One case per node and row in which the node is not missing.
    slots: list[tuple[Node, int]] = []
    cases: list[list[float]] = []
    weights: list[list[float]] = []
    for node, edges in module_graph.edges.items():
        children = [inputs[edge.position][edge.node] for edge in edges]
        # The gradients of a sum node are its weights; they sum to 1 up to rounding only.
        total = math.fsum(edge.gradient for edge in edges)
        node_weights = [edge.gradient / total for edge in edges]
        for row in range(num_rows):
            observed = [child[row] for child in children if child[row] is not None]
            if not observed:
                continue
            if module_graph.kind == "sum":
                assert len(observed) == len(children), "The children of a sum node are not missing together."
            slots.append((node, row))
            cases.append(observed)
            weights.append(node_weights)
    if cases:
        if module_graph.kind == "sum":
            merged = _merge_sum_cases(cases, weights, config)
        else:
            merged = _merge_product_cases(cases, config)
        for (node, row), value in zip(slots, merged):
            result[node][row] = value
    return result


def reference_pvalues(
    graph: Graph, model: Module, data: Tensor, config: MembershipTestConfig, *, seed: int | None = None
) -> Tensor:
    """Compute the membership p-values node by node in plain Python.

    The children of a node come from ``graph`` alone. A leaf node is missing if its column is NaN, a
    product node merges its observed children and is missing without any, a sum node is missing or
    merges all its children, and a missing root gives 1.

    Args:
        graph: Node graph of ``model`` from :func:`extract_graph`.
        model: Circuit with a single root node.
        data: Rows of shape ``(N, D)``; NaN marks a missing value.
        config: Test configuration.
        seed: Seed of the random numbers of the randomized mode.

    Returns:
        P-values of shape ``(N,)`` in ``float64`` on the CPU.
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


# --------------------------------------------------------------------------------------------------
# Model zoo
# --------------------------------------------------------------------------------------------------

NUM_CATEGORIES = 4
# Kind of values that the test rows hold in the columns of a leaf family; one entry per supported family.
COLUMN_KINDS: dict[type[LeafModule], str] = {
    Normal: "real",
    Laplace: "real",
    Uniform: "bounded",
    Histogram: "real",
    LogNormal: "positive",
    Exponential: "decreasing positive",
    Gamma: "positive",
    Bernoulli: "binary",
    Categorical: "category",
    Poisson: "count",
    Geometric: "decreasing count",
    Binomial: "count",
    Hypergeometric: "count",
}
_DISCRETE_KINDS = ("binary", "category", "count", "decreasing count")


class _Source:
    """Seeded source of ``float64`` parameter tensors on the default device.

    The numbers come from a CPU generator of its own, so they depend neither on the device nor on the
    global random state.
    """

    def __init__(self, seed: int) -> None:
        self._generator = torch.Generator(device="cpu").manual_seed(seed)
        self.device = torch.empty(0).device

    def tensor(self, values: Sequence) -> Tensor:
        return torch.tensor(values, dtype=torch.float64, device=self.device)

    def full(self, value: float, *shape: int) -> Tensor:
        return torch.full(shape, value, dtype=torch.float64, device=self.device)

    def uniform(self, low: float, high: float, *shape: int) -> Tensor:
        drawn = torch.rand(shape, generator=self._generator, dtype=torch.float64, device="cpu")
        return (low + (high - low) * drawn).to(self.device)

    def weights(self, *shape: int, dim: int) -> Tensor:
        """Return positive weights that sum to 1 along ``dim`` and are far from uniform."""
        drawn = self.uniform(0.1, 1.0, *shape)
        return drawn / drawn.sum(dim=dim, keepdim=True)


@contextmanager
def _global_seed(seed: int) -> Iterator[None]:
    """Seed the global random streams for modules that draw their own structure or weights.

    The streams are restored afterwards: the zoo is built lazily inside a test and must not change
    what that test draws later.
    """
    # Factorize shuffles its group sizes with the legacy global generator of numpy.
    torch_state, numpy_state = torch.get_rng_state(), np.random.get_state()  # noqa: NPY002
    torch.manual_seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    try:
        yield
    finally:
        torch.set_rng_state(torch_state)
        np.random.set_state(numpy_state)  # noqa: NPY002


def _shape(scope: Sequence[int], channels: int, repetitions: int) -> Node:
    return (len(scope), channels, repetitions)


def _normal(source: _Source, scope: Sequence[int], channels: int = 1, repetitions: int = 1) -> Normal:
    shape = _shape(scope, channels, repetitions)
    return Normal(
        scope=Scope(list(scope)),
        loc=source.uniform(-1.0, 1.0, *shape),
        scale=source.uniform(0.6, 1.6, *shape),
    )


def _laplace(source: _Source, scope: Sequence[int], channels: int = 1, repetitions: int = 1) -> Laplace:
    shape = _shape(scope, channels, repetitions)
    return Laplace(
        scope=Scope(list(scope)),
        loc=source.uniform(-1.0, 1.0, *shape),
        scale=source.uniform(0.3, 0.6, *shape),
    )


def _poisson(source: _Source, scope: Sequence[int], channels: int = 1, repetitions: int = 1) -> Poisson:
    return Poisson(
        scope=Scope(list(scope)), rate=source.uniform(6.0, 9.0, *_shape(scope, channels, repetitions))
    )


def _geometric(source: _Source, scope: Sequence[int], channels: int = 1, repetitions: int = 1) -> Geometric:
    return Geometric(
        scope=Scope(list(scope)), probs=source.uniform(0.3, 0.6, *_shape(scope, channels, repetitions))
    )


def _binomial(source: _Source, scope: Sequence[int], channels: int = 1, repetitions: int = 1) -> Binomial:
    shape = _shape(scope, channels, repetitions)
    return Binomial(
        scope=Scope(list(scope)),
        total_count=source.full(30.0, *shape),
        probs=source.uniform(0.35, 0.65, *shape),
    )


def _mixed_family_leaves(source: _Source, channels: int) -> list[LeafModule]:
    """Return one leaf module of each of the 13 supported families, on the columns 0 to 14.

    The scopes are neither sorted nor contiguous, and two leaves have two features in descending
    column order: a feature index is not a column index anywhere. The parameters are chosen so that
    the tail values of the test rows (see ``_draw_row``) are unlikely in every node of every leaf.
    """

    def shape(scope: Sequence[int]) -> Node:
        return _shape(scope, channels, 1)

    # Bin edges that float32 holds exactly; the two outer bins are unlikely in every node.
    edges = torch.tensor([-12.0, -2.5, -1.0, 0.5, 2.5, 12.0], device=source.device)
    inner = source.uniform(-1.0, 1.0, *shape([14]), 3)
    outer = source.uniform(-6.0, -5.0, *shape([14]), 1)
    # The last category is rare in every node, so that a row can hold an unlikely category.
    common = source.uniform(-0.5, 0.5, *shape([10]), NUM_CATEGORIES - 1)
    rare = source.uniform(-5.0, -4.0, *shape([10]), 1)
    return [
        _normal(source, [9, 0], channels),
        LogNormal(
            scope=Scope([3]),
            loc=source.uniform(-0.5, 0.5, *shape([3])),
            scale=source.uniform(0.4, 0.7, *shape([3])),
        ),
        Exponential(scope=Scope([12]), rate=source.uniform(0.5, 2.0, *shape([12]))),
        Gamma(
            scope=Scope([1]),
            concentration=source.uniform(3.0, 5.0, *shape([1])),
            rate=source.uniform(1.5, 3.0, *shape([1])),
        ),
        _laplace(source, [7], channels),
        # The core fills a missing value of a Uniform leaf with its lower bound before it evaluates the
        # density, and raises if that is outside the support of a node: all nodes share the lower bound.
        Uniform(
            scope=Scope([5]), low=source.full(-4.1, *shape([5])), high=source.uniform(4.05, 4.2, *shape([5]))
        ),
        Histogram(scope=Scope([14]), bin_edges=edges, logits=torch.cat([outer, inner, outer + 0.5], dim=-1)),
        Bernoulli(scope=Scope([2]), probs=source.uniform(0.01, 0.04, *shape([2]))),
        Categorical(scope=Scope([10]), logits=torch.cat([common, rare], dim=-1)),
        _poisson(source, [13, 4], channels),
        _geometric(source, [6], channels),
        _binomial(source, [11], channels),
        Hypergeometric(
            scope=Scope([8]),
            K=source.full(12.0, *shape([8])),
            N=source.full(30.0, *shape([8])),
            n=source.full(10.0, *shape([8])),
        ),
    ]


def _mixing_layer(
    source: _Source, inputs: Module, channels: int, repetitions: int, features: int = 1
) -> RepetitionMixingLayer:
    """Build a RepetitionMixingLayer with weights that differ between the repetitions.

    The constructor of the core normalizes and checks its weights along the channels, although the
    layer mixes over the repetitions: a layer with one channel always starts with uniform weights.
    The weights are therefore set after the construction.
    """
    layer = RepetitionMixingLayer(inputs=inputs, out_channels=channels, num_repetitions=repetitions)
    layer.log_weights = source.weights(features, channels, repetitions, dim=2).log()
    return layer


def _shift_logits(source: _Source, model: Module) -> None:
    """Add a constant per sum node to the logits of every sum module of a model.

    The weights are the softmax of the logits along the mixed axis, so they stay as they are, and with
    them the gradients of the core and the reference. But the weight setters of the core store the
    logarithm of normalized weights: without the shift, ``exp(logits)`` would be the weights in every
    model, and a pass that does not normalize the logits would give the same p-values.
    """
    for module in model.modules():
        if not isinstance(module, (Sum, ElementwiseSum)):  # RepetitionMixingLayer is a Sum
            continue
        shape = list(module.logits.shape)
        shape[module.sum_dim] = 1
        # At least 0.5 away from zero: exp(logits) sums to less than 0.61 or to more than 1.64.
        distance = source.uniform(0.5, 1.5, *shape)
        shift = torch.where(source.uniform(0.0, 1.0, *shape) < 0.5, -distance, distance)
        module.log_weights = module.logits.detach() + shift


def _head(source: _Source, layer: Module, features: int, channels: int, repetitions: int) -> Module:
    """Put sums, a product over the features and the mixtures down to a single root on top of a layer.

    The sums directly above the layer have their own random weights for every feature, channel and
    repetition, so that the root changes if two nodes of the layer are exchanged. A plain product
    directly above the layer would not notice an exchange of features.

    Args:
        source: Source of the weights.
        layer: Module under test.
        features: Features of the real log-likelihood tensor of ``layer``.
        channels: Its channels.
        repetitions: Its repetitions.
    """
    inner = Sum(inputs=layer, weights=source.weights(features, channels, 2, repetitions, dim=1))
    root: Module = Sum(inputs=Product(inputs=inner), weights=source.weights(1, 2, 1, repetitions, dim=1))
    if repetitions > 1:
        root = _mixing_layer(source, root, 1, repetitions)
    return root


Builder = Callable[[_Source], tuple[Module, int]]
_BUILDERS: dict[str, Builder] = {}


def _register(name: str) -> Callable[[Builder], Builder]:
    def decorator(builder: Builder) -> Builder:
        _BUILDERS[name] = builder
        return builder

    return decorator


@_register("node_fixture")
def _node_fixture(source: _Source) -> tuple[Module, int]:
    """The node-style circuit of the reference fixtures: every module holds a single node."""

    def build(node: dict) -> Module:
        if node["type"] == "gaussian":
            return Normal(
                scope=Scope([node["scope"]]),
                loc=source.tensor([[[node["mean"]]]]),
                scale=source.tensor([[[node["stdev"]]]]),
            )
        children = [build(child) for child in node["children"]]
        if node["type"] == "product":
            return Product(inputs=children)
        return Sum(inputs=children, weights=source.tensor(node["weights"]))

    return build(load_fixture()["circuit"]["structure"]), 4


@_register("node_dag_shared")
def _node_dag_shared(source: _Source) -> tuple[Module, int]:
    """A directed acyclic graph: one Sum module is an input of two Product modules."""
    shared = Sum(inputs=_normal(source, [2, 3], channels=3), weights=source.weights(2, 3, 1, 1, dim=1))
    left = Product(inputs=[_normal(source, [0, 1]), shared])
    right = Product(inputs=[shared, _laplace(source, [1, 0])])
    return Sum(inputs=[left, right], weights=source.weights(1, 2, 1, 1, dim=1)), 4


@_register("node_product_root")
def _node_product_root(source: _Source) -> tuple[Module, int]:
    """A product node at the root, over two leaves and a sum of two products."""
    components = [Product(inputs=[_normal(source, [1]), _laplace(source, [2])]) for _ in range(2)]
    mixture = Sum(inputs=components, weights=source.weights(1, 2, 1, 1, dim=1))
    return Product(inputs=[_normal(source, [0]), mixture, _laplace(source, [3])]), 4


@_register("node_separated_mixture")
def _node_separated_mixture(source: _Source) -> tuple[Module, int]:
    """A mixture of two products whose leaves lie far apart, so that a row fits one component at most.

    The product rule of the fitting component can exceed 1 while the sum node stays below 1: the clip
    of the product node changes the result. In the other models all components are close together.
    """

    def component(centre: float) -> Product:
        leaves = [
            Normal(
                scope=Scope([variable]),
                loc=source.tensor([[[centre + 0.3 * variable]]]),
                scale=source.tensor([[[1.0 + 0.2 * variable]]]),
            )
            for variable in range(3)
        ]
        return Product(inputs=leaves)

    return Sum(inputs=[component(-4.0), component(4.0)], weights=source.tensor([0.3, 0.7])), 3


@_register("layered_sum_product")
def _layered_sum_product(source: _Source) -> tuple[Module, int]:
    inner = Sum(inputs=_normal(source, [0, 1, 2, 3], channels=3), weights=source.weights(4, 3, 2, 1, dim=1))
    return Sum(inputs=Product(inputs=inner), weights=source.weights(1, 2, 1, 1, dim=1)), 4


@_register("cat_features_mixed")
def _cat_features_mixed(source: _Source) -> tuple[Module, int]:
    """Cat along the features over all 13 leaf families; column 15 belongs to no leaf."""
    cat = Cat(inputs=_mixed_family_leaves(source, channels=2), dim=1)
    return _head(source, cat, 15, 2, 1), 16


@_register("cat_channels")
def _cat_channels(source: _Source) -> tuple[Module, int]:
    scope = [0, 1, 2]
    parts = [_normal(source, scope, channels=2), _laplace(source, scope, channels=3), _normal(source, scope)]
    return _head(source, Cat(inputs=parts, dim=2), 3, 6, 1), 3


@_register("ep_list_broadcast")
def _ep_list_broadcast(source: _Source) -> tuple[Module, int]:
    """ElementwiseProduct over a list; the input in the middle has one channel and is broadcast."""
    inputs = [
        _normal(source, [0, 1, 2], channels=2),
        _laplace(source, [3, 4, 5]),
        _normal(source, [6, 7, 8], channels=2),
    ]
    return _head(source, ElementwiseProduct(inputs=inputs), 3, 2, 1), 9


@_register("ep_split_consecutive_k2")
def _ep_split_consecutive_k2(source: _Source) -> tuple[Module, int]:
    leaf = _normal(source, range(6), channels=2, repetitions=2)
    layer = ElementwiseProduct(inputs=SplitConsecutive(leaf, num_splits=2))
    return _head(source, layer, 3, 2, 2), 6


@_register("ep_split_consecutive_k3")
def _ep_split_consecutive_k3(source: _Source) -> tuple[Module, int]:
    # The core accepts a split input only if its channels are divisible by the number of splits.
    leaf = _normal(source, range(6), channels=3, repetitions=2)
    layer = ElementwiseProduct(inputs=SplitConsecutive(leaf, num_splits=3))
    return _head(source, layer, 2, 3, 2), 6


@_register("ep_split_interleaved_k2")
def _ep_split_interleaved_k2(source: _Source) -> tuple[Module, int]:
    leaf = _normal(source, range(6), channels=2, repetitions=2)
    layer = ElementwiseProduct(inputs=SplitInterleaved(leaf, num_splits=2))
    return _head(source, layer, 3, 2, 2), 6


@_register("ep_split_interleaved_k4")
def _ep_split_interleaved_k4(source: _Source) -> tuple[Module, int]:
    leaf = _laplace(source, range(8), channels=4)
    layer = ElementwiseProduct(inputs=SplitInterleaved(leaf, num_splits=4))
    return _head(source, layer, 2, 4, 1), 8


@_register("ep_split_by_index")
def _ep_split_by_index(source: _Source) -> tuple[Module, int]:
    """Split by index over a discrete leaf whose features are not in column order."""
    leaf = _poisson(source, [4, 0, 5, 1, 3, 2], channels=2)
    layer = ElementwiseProduct(inputs=SplitByIndex(leaf, indices=[[0, 5, 2], [4, 1, 3]]))
    return _head(source, layer, 3, 2, 1), 6


@_register("outer_list_2x3")
def _outer_list_2x3(source: _Source) -> tuple[Module, int]:
    layer = OuterProduct(inputs=[_normal(source, [0, 1], channels=2), _laplace(source, [2, 3], channels=3)])
    return _head(source, layer, 2, 6, 1), 4


@_register("outer_list_three_inputs")
def _outer_list_three_inputs(source: _Source) -> tuple[Module, int]:
    inputs = [
        _normal(source, [0, 1], channels=2),
        _normal(source, [2, 3], channels=3),
        _laplace(source, [4, 5], channels=2),
    ]
    return _head(source, OuterProduct(inputs=inputs), 2, 12, 1), 6


@_register("outer_split_interleaved")
def _outer_split_interleaved(source: _Source) -> tuple[Module, int]:
    leaf = _normal(source, range(6), channels=2, repetitions=2)
    layer = OuterProduct(inputs=SplitInterleaved(leaf, num_splits=2))
    return _head(source, layer, 3, 4, 2), 6


@_register("outer_split_consecutive")
def _outer_split_consecutive(source: _Source) -> tuple[Module, int]:
    leaf = _laplace(source, range(4), channels=2)
    layer = OuterProduct(inputs=SplitConsecutive(leaf, num_splits=2))
    return _head(source, layer, 2, 4, 1), 4


@_register("outer_split_by_index")
def _outer_split_by_index(source: _Source) -> tuple[Module, int]:
    """OuterProduct over a split by index; other than an elementwise product, it depends on the part order."""
    leaf = _normal(source, [2, 0, 3, 1], channels=2)
    layer = OuterProduct(inputs=SplitByIndex(leaf, indices=[[3, 0], [1, 2]]))
    return _head(source, layer, 2, 4, 1), 4


@_register("elementwise_sum")
def _elementwise_sum(source: _Source) -> tuple[Module, int]:
    """ElementwiseSum over three discrete inputs; the one in the middle has one channel."""
    scope = [0, 1, 2]
    inputs = [
        _poisson(source, scope, channels=2, repetitions=2),
        _binomial(source, scope, channels=1, repetitions=2),
        _poisson(source, scope, channels=2, repetitions=2),
    ]
    layer = ElementwiseSum(inputs=inputs, weights=source.weights(3, 2, 2, 3, 2, dim=3))
    return _head(source, layer, 3, 4, 2), 3


@_register("elementwise_sum_ci3_co2")
def _elementwise_sum_ci3_co2(source: _Source) -> tuple[Module, int]:
    """ElementwiseSum whose weights have five different axis lengths: (F, Ci, Co, I, R) = (5, 3, 2, 4, 1).

    In the model above the input and the output channels (and the features and the inputs) agree in
    number, so a pass that takes a count from the wrong axis of the weights would go unnoticed.
    """
    scope = [0, 1, 2, 3, 4]
    inputs = [
        _normal(source, scope, channels=3),
        _laplace(source, scope, channels=1),
        _normal(source, scope, channels=3),
        _laplace(source, scope, channels=3),
    ]
    layer = ElementwiseSum(inputs=inputs, weights=source.weights(5, 3, 2, 4, 1, dim=3))
    return _head(source, layer, 5, 6, 1), 5


@_register("factorize_d7_depth2")
def _factorize_d7_depth2(source: _Source) -> tuple[Module, int]:
    """Factorize of 7 features into groups of 2, 2, 2 and 1; the leaf has one repetition, the layer 3."""
    leaf = _normal(source, range(7), channels=2)
    return _head(source, Factorize(inputs=[leaf], depth=2, num_repetitions=3), 4, 2, 3), 7


@_register("factorize_d7_depth1_product")
def _factorize_d7_depth1_product(source: _Source) -> tuple[Module, int]:
    """Factorize of 7 features into groups of 4 and 3, directly below a Product."""
    leaf = _laplace(source, range(7), channels=3, repetitions=2)
    product = Product(inputs=Factorize(inputs=[leaf], depth=1, num_repetitions=2))
    root = Sum(inputs=product, weights=source.weights(1, 3, 1, 2, dim=1))
    return _mixing_layer(source, root, 1, 2), 7


@_register("factorize_one_repetition_over_two")
def _factorize_one_repetition_over_two(source: _Source) -> tuple[Module, int]:
    """Factorize with one repetition over a leaf with two, which the core gives the same groups of 3 and 2."""
    leaf = _normal(source, range(5), channels=2, repetitions=2)
    return _head(source, Factorize(inputs=[leaf], depth=1, num_repetitions=1), 2, 2, 2), 5


@_register("sum_repetition_broadcast")
def _sum_repetition_broadcast(source: _Source) -> tuple[Module, int]:
    """Two Sum modules whose weights and inputs disagree on the number of repetitions.

    The first has an input with one repetition and weights with two, the second an input with two
    repetitions and weights with one.
    """
    widened = Sum(inputs=_normal(source, [0, 1, 2], channels=3), weights=source.weights(3, 3, 2, 2, dim=1))
    shared = Sum(inputs=Product(inputs=widened), weights=source.weights(1, 2, 1, 1, dim=1))
    return _mixing_layer(source, shared, 1, 2), 3


@_register("mixing_layer_two_channels")
def _mixing_layer_two_channels(source: _Source) -> tuple[Module, int]:
    """A RepetitionMixingLayer with two channels, each with its own weights over three repetitions."""
    product = Product(inputs=_normal(source, [0, 1, 2], channels=2, repetitions=3))
    mixing = _mixing_layer(source, product, 2, 3)
    return Sum(inputs=mixing, weights=source.weights(1, 2, 1, 1, dim=1)), 3


@_register("mixing_layer_four_features")
def _mixing_layer_four_features(source: _Source) -> tuple[Module, int]:
    """A RepetitionMixingLayer with four features: every feature and channel has its own weights.

    All other mixing layers of the zoo have one feature, as in a RatSPN.
    """
    leaf = _normal(source, [0, 1, 2, 3], channels=2, repetitions=3)
    return _head(source, _mixing_layer(source, leaf, 2, 3, features=4), 4, 2, 1), 4


def _rat_spn(
    source: _Source, leaves: list[LeafModule], *, roots: int, repetitions: int, **arguments
) -> RatSPN:
    """Build a RatSPN with two nodes per region and non-uniform weights of its mixture over repetitions."""
    model = RatSPN(
        leaf_modules=leaves, n_root_nodes=roots, n_region_nodes=2, num_repetitions=repetitions, **arguments
    )
    mixing = model.root_node if roots == 1 else model.root_node.inputs
    assert isinstance(mixing, RepetitionMixingLayer)
    # A fresh mixing layer with one channel has uniform weights (see _mixing_layer).
    mixing.log_weights = source.weights(1, roots, repetitions, dim=2).log()
    return model


@_register("rat_ep_d6")
def _rat_ep_d6(source: _Source) -> tuple[Module, int]:
    leaf = _normal(source, range(6), channels=2, repetitions=2)
    return _rat_spn(source, [leaf], roots=1, repetitions=2, depth=2, outer_product=False), 6


@_register("rat_outer_d7")
def _rat_outer_d7(source: _Source) -> tuple[Module, int]:
    leaf = _normal(source, range(7), channels=2, repetitions=2)
    return _rat_spn(source, [leaf], roots=1, repetitions=2, depth=2, outer_product=True), 7


@_register("rat_interleaved_r3_depth3")
def _rat_interleaved_r3_depth3(source: _Source) -> tuple[Module, int]:
    leaf = _normal(source, range(9), channels=2, repetitions=3)
    mode = SplitMode.interleaved(num_splits=2)
    return _rat_spn(source, [leaf], roots=3, repetitions=3, depth=3, outer_product=False, split_mode=mode), 9


@_register("rat_one_repetition_two_roots")
def _rat_one_repetition_two_roots(source: _Source) -> tuple[Module, int]:
    leaf = _laplace(source, range(8), channels=2)
    return _rat_spn(source, [leaf], roots=2, repetitions=1, depth=2, outer_product=False), 8


@_register("rat_mixed_leaves")
def _rat_mixed_leaves(source: _Source) -> tuple[Module, int]:
    """RatSPN over a continuous and a discrete leaf module with interleaved columns; column 8 is unused."""
    leaves = [
        _normal(source, [0, 2, 4, 6], channels=2, repetitions=2),
        _poisson(source, [7, 5, 3, 1], channels=2, repetitions=2),
    ]
    return _rat_spn(source, leaves, roots=1, repetitions=2, depth=2, outer_product=True), 9


ZOO_NAMES = tuple(_BUILDERS)


@dataclass(frozen=True)
class ZooModel:
    """A model of the zoo with its node graph and its test rows.

    Attributes:
        name: Name in ``ZOO_NAMES``.
        model: Circuit in ``float64`` with a single root node.
        num_columns: Number of data columns ``D``.
        graph: Node graph of the model from the core's forward pass.
        rows: Test rows of shape ``(N, D)`` on the CPU; NaN marks a missing value.
    """

    name: str
    model: Module
    num_columns: int
    graph: Graph
    rows: Tensor

    def num_inner_nodes(self) -> int:
        """Return the number of nodes above the leaves."""
        return sum(len(module_graph.edges) for module_graph in self.graph.values())

    def leaves(self) -> list[LeafModule]:
        """Return the leaf modules of the model."""
        return [module for module in self.graph if isinstance(module, LeafModule)]

    def layer(self, cls: type[Module]) -> Module:
        """Return the only module of exactly this class in the model."""
        found = [module for module in self.graph if type(module) is cls]
        assert len(found) == 1, f"{self.name} has {len(found)} modules of type {cls.__name__}."
        return found[0]

    def has_discrete_leaves(self) -> bool:
        """Return whether a leaf of the model belongs to a discrete family."""
        return any(COLUMN_KINDS[type(leaf)] in _DISCRETE_KINDS for leaf in self.leaves())


@cache
def zoo_model(name: str) -> ZooModel:
    """Build a model of the zoo, its node graph and its test rows; the result is reused."""
    builder = _BUILDERS[name]
    # The seed depends on the name alone: a new model does not change the other models.
    seed = zlib.crc32(name.encode())
    # Sum, ElementwiseSum, RepetitionMixingLayer, Factorize and RatSPN create buffers (and partly
    # weights) in the default dtype.
    with default_dtype(torch.float64), _global_seed(seed):
        source = _Source(seed)
        model, num_columns = builder(source)
        _shift_logits(source, model)
    graph = extract_graph(model, num_columns)
    return ZooModel(name, model, num_columns, graph, _test_rows(model, graph, num_columns, seed))


# --------------------------------------------------------------------------------------------------
# Test rows
# --------------------------------------------------------------------------------------------------


def _draw_value(kind: str, generator: torch.Generator, distance: float, tail: int) -> float:
    """Draw the value of one column, see :func:`_draw_row`; ``tail`` is +1 or -1."""

    def uniform() -> float:
        return float(torch.rand((), generator=generator, dtype=torch.float64, device="cpu"))

    def integer(low: int, high: int) -> float:
        return float(torch.randint(low, high, (), generator=generator, device="cpu"))

    central = distance == 0.0
    # A Bernoulli, a Geometric and an Exponential leaf have one unlikely tail only (the leaves of the
    # zoo make the outcome 1 unlikely), and the categories of a Categorical leaf have no order.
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
        value = tail * (4.0 - 0.08 * uniform())
    else:
        value = tail * distance * (1.0 + 0.3 * uniform())
    if kind in ("real", "bounded"):
        return value
    return math.exp(0.7 * (value if kind == "positive" or central else abs(value)))


def _draw_row(kinds: Sequence[str], generator: torch.Generator, *, distance: float, sign: int) -> list[float]:
    """Draw one complete row.

    Args:
        kinds: Kind of values of every column.
        generator: CPU generator.
        distance: 0 draws values near the centre of the leaf distributions. A positive number puts
            every value about that many scale units into a tail. The rules at sum nodes multiply
            with the fan-in, so the root is 1 unless the leaf p-values of a row are small.
        sign: +1 or -1 for the upper or the lower tail in every column, 0 for a random tail per column.
    """
    row = []
    for kind in kinds:
        tail = sign
        if sign == 0:
            tail = (
                1
                if float(torch.rand((), generator=generator, dtype=torch.float64, device="cpu")) < 0.5
                else -1
            )
        row.append(_draw_value(kind, generator, distance, tail))
    return row


def _engineered_scopes(model: Module, graph: Graph) -> list[list[int]]:
    """Return two sets of columns: the scope of a small and of a large inner node of the model.

    A row in which exactly such a set is missing has a missing inner node, which its parent must drop
    from the number of its children. A model without an inner node between a single variable and the
    whole scope gets the two halves of its variables.
    """
    variables = sorted(model.scope.query)
    inner = {
        scope
        for (module, _), scope in node_scopes(graph, model).items()
        if graph[module].kind != "leaf" and 1 < len(scope) < len(variables)
    }
    ordered = sorted(inner, key=lambda scope: (len(scope), sorted(scope)))
    half = len(variables) // 2
    small = sorted(ordered[0]) if ordered else variables[:half]
    large = sorted(ordered[-1]) if len(ordered) > 1 else variables[half:]
    return [small, large]


def _test_rows(model: Module, graph: Graph, num_columns: int, seed: int) -> Tensor:
    """Build the 16 rows of a model: complete rows, random missing values and engineered patterns."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    variables = sorted(model.scope.query)
    nan = float("nan")
    # A column that belongs to no leaf holds real values.
    kinds = ["real"] * num_columns
    for leaf in graph:
        if isinstance(leaf, LeafModule):
            for column in leaf.scope.query:
                kinds[column] = COLUMN_KINDS[type(leaf)]

    def draw(distance: float, sign: int) -> list[float]:
        return _draw_row(kinds, generator, distance=distance, sign=sign)

    def keep(row: list[float], observed: Sequence[int]) -> list[float]:
        return [value if column in observed else nan for column, value in enumerate(row)]

    def drop(row: list[float], missing: Sequence[int]) -> list[float]:
        return [nan if column in missing else value for column, value in enumerate(row)]

    rows = [draw(0.0, 0), draw(3.0, 1), draw(3.0, -1), draw(5.0, 0)]
    # Missing completely at random, about 35 percent; at least one variable of the model is missing
    # and at least one is observed.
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
    # One tail per row: a one-sided test is informative only if no observed value lies in the other tail.
    for scope, sign in zip(_engineered_scopes(model, graph), (1, -1)):
        rows.append(drop(draw(3.0, sign), scope))
        rows.append(keep(draw(5.0, sign), scope))
    return torch.tensor(rows, dtype=torch.float64, device="cpu")
