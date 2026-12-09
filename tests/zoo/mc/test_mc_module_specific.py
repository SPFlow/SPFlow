"""Tests of the ``MembershipCircuit`` wrapper and of the argument handling of the p-value pass.

The wrapper and its delegation, the validation when a circuit is wrapped, unsupported modules and
subclasses, argument, dtype, seed and device handling, and the contract checks of user-defined rules.
Oracles: the unwrapped model, structural marginalization, closed forms on Uniform(0, 1) leaves (left
p-value = x) and a hand-built table of randomized Poisson p-values.
"""

from __future__ import annotations

import copy
import math
import sys
from collections.abc import Callable

import numpy as np
import pytest
import torch
from torch import Tensor

from spflow.exceptions import (
    InvalidParameterError,
    InvalidTypeError,
    InvalidWeightsError,
    ShapeError,
    StructureError,
    UnsupportedOperationError,
)
from spflow.learn.expectation_maximization import expectation_maximization
from spflow.meta.data.interval_evidence import IntervalEvidence
from spflow.meta.data.scope import Scope
from spflow.modules.leaves.normal import Normal
from spflow.modules.leaves.poisson import Poisson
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
from spflow.modules.sums.signed_sum import SignedSum
from spflow.modules.sums.sum import Sum
from spflow.utils.cache import Cache
from spflow.zoo.mc.combination import (
    ArithmeticMeanK,
    Bonferroni,
    Fisher,
    HarmonicMean,
    MaxP,
    ProductCombination,
    SumCombination,
    SumNodeContext,
    WeightedArithmeticMean,
    am_k_coefficients,
)
from spflow.zoo.mc.config import MembershipTestConfig
from spflow.zoo.mc.inference import membership_pvalues
from spflow.zoo.mc.membership_circuit import MembershipCircuit
from spflow.zoo.rat.rat_spn import RatSPN
from tests.zoo.mc.mc_structure_utils import zoo_model
from tests.zoo.mc.mc_test_utils import (
    assert_no_failures,
    assert_pvalues_close,
    collect_failures,
    default_dtype,
)

pytestmark = [pytest.mark.integration_style]

NAN = float("nan")
# (loc, scale) of the variables 0 and 1 in each component, and the weights.
MIXTURE = (((0.0, 1.0, 1.0, 2.0), (2.0, 1.5, -1.0, 1.0)), (0.3, 0.7))
SEPARATED = (((-5.0, 0.1, -5.0, 0.1), (5.0, 0.1, 5.0, 0.1)), (0.5, 0.5))


def _config(**options: str) -> MembershipTestConfig:
    return MembershipTestConfig(sum_rule=ArithmeticMeanK(), product_rule=Bonferroni(), **options)


def _normal(variable: int, loc: float, scale: float) -> Normal:
    loc_, scale_ = (torch.tensor([[[value]]], dtype=torch.float64) for value in (loc, scale))
    return Normal(scope=Scope([variable]), loc=loc_, scale=scale_)


def _uniform(variable: int) -> Uniform:
    low, high = torch.zeros(1, 1, 1, dtype=torch.float64), torch.ones(1, 1, 1, dtype=torch.float64)
    return Uniform(scope=Scope([variable]), low=low, high=high)


def _mixture(components=MIXTURE[0], weights=MIXTURE[1]) -> Sum:
    """Mixture of products over the variables 0 and 1."""
    products = [Product(inputs=[_normal(0, a, b), _normal(1, c, d)]) for a, b, c, d in components]
    return Sum(inputs=products, weights=torch.tensor(weights, dtype=torch.float64))


def _normal_layer(num_features: int, channels: int = 2, repetitions: int = 1) -> Normal:
    generator = torch.Generator(device="cpu").manual_seed(num_features * 100 + channels * 10 + repetitions)
    shape = (num_features, channels, repetitions)
    device = torch.tensor(0.0).device
    loc = torch.randn(shape, generator=generator, dtype=torch.float64, device="cpu")
    scale = torch.rand(shape, generator=generator, dtype=torch.float64, device="cpu") + 0.5
    return Normal(scope=Scope(list(range(num_features))), loc=loc.to(device), scale=scale.to(device))


def _rat_spn() -> RatSPN:
    with default_dtype(torch.float64):
        leaves = [_normal_layer(6, channels=4, repetitions=2)]
        return RatSPN(
            leaves, n_root_nodes=2, n_region_nodes=2, num_repetitions=2, depth=2, outer_product=False
        )


def _single_root(module: Module) -> Module:
    with default_dtype(torch.float64):
        return Sum(inputs=Product(inputs=module), out_channels=1)


def _data(num_rows: int, num_columns: int) -> Tensor:
    generator = torch.Generator(device="cpu").manual_seed(0)
    values = torch.randn((num_rows, num_columns), generator=generator, dtype=torch.float64, device="cpu")
    return values.to(torch.tensor(0.0).device)


def _state(model: Module) -> dict[str, Tensor]:
    return {name: value.clone() for name, value in model.state_dict().items()}


def _poisson_product() -> Module:
    rate = torch.tensor([[[2.0]], [[5.0]], [[0.7]]], dtype=torch.float64)
    return Product(inputs=Poisson(scope=Scope([0, 1, 2]), rate=rate))


COUNTS = [[1.0, 4.0, 0.0], [3.0, 6.0, 1.0], [0.0, 9.0, 2.0], [2.0, 5.0, 0.0]]


# The wrapper


def test_forward_returns_the_pvalues_of_the_pass():
    root, config = _mixture(), _config()
    wrapper = MembershipCircuit(root, config)
    x = _data(10, 2)
    x[1, 0] = NAN
    x[2] = NAN
    x[3:7] = torch.tensor([[float("inf"), 0.0], [-float("inf"), float("inf")], [1e308, -1e308], [NAN, 1e308]])

    pvalues = wrapper(x)

    assert wrapper.module is root and wrapper.config is config
    assert pvalues.shape == (10,) and pvalues.dtype == torch.float64 and not pvalues.requires_grad
    assert bool(((pvalues >= 0) & (pvalues <= 1)).all()) and pvalues[2] == 1.0
    assert torch.equal(pvalues, membership_pvalues(root, x, config))
    assert torch.equal(pvalues, wrapper.pvalues(x))


def test_log_likelihood_is_delegated_and_keeps_gradients():
    root = _mixture()
    wrapper = MembershipCircuit(root, _config())
    cache = Cache()

    log_likelihood = wrapper.log_likelihood(_data(4, 2), cache=cache)

    assert torch.equal(log_likelihood, root.log_likelihood(_data(4, 2)))
    # A parent module looks up its inputs in the cache under their own key.
    assert cache.get("log_likelihood", wrapper) is log_likelihood
    log_likelihood.sum().backward()
    assert root.logits.grad is not None


def test_sampling_is_delegated_with_its_arguments():
    model = _mixture(*SEPARATED)
    wrapper = MembershipCircuit(model, _config())
    evidence = torch.full((200, 2), NAN, dtype=torch.float64)
    evidence[:, 0] = 5.0

    torch.manual_seed(3)
    completed = wrapper.sample_with_evidence(evidence.clone())
    torch.manual_seed(3)
    assert torch.equal(completed, model.sample_with_evidence(evidence.clone()))
    # The value 5 of variable 0 belongs to the second component, whose variable 1 is near 5.
    assert bool((completed[:, 1] > 0).all())
    assert torch.equal(wrapper.mpe(num_samples=2), model.mpe(num_samples=2))


def test_expectation_maximization_trains_the_wrapped_circuit_with_its_arguments():
    generator = torch.Generator(device="cpu").manual_seed(0)
    data = 3.0 * torch.randn((12, 2), generator=generator, dtype=torch.float64, device="cpu")
    results = {}
    for bias_correction in (True, False):
        for wrap in (True, False):
            model = _mixture(*SEPARATED)
            trained = MembershipCircuit(model, _config()) if wrap else model
            expectation_maximization(
                trained, data.to(model.device), max_steps=1, bias_correction=bias_correction
            )
            results[bias_correction, wrap] = _state(model)
        for name, value in results[bias_correction, False].items():
            torch.testing.assert_close(results[bias_correction, True][name], value, rtol=1e-12, atol=0.0)
    # The two settings differ on this data, so the comparison sees the argument.
    first, second = results[True, False], results[False, False]
    assert any(not torch.equal(first[name], second[name]) for name in first)


def test_marginalize_wraps_the_marginal_circuit_with_the_same_test():
    root, config = _mixture(), _config()
    wrapper = MembershipCircuit(root, config)
    x = _data(6, 2)
    with_missing = x.clone()
    with_missing[:, 1] = NAN

    marginal = wrapper.marginalize([1])

    assert isinstance(marginal, MembershipCircuit) and marginal.config is config
    assert list(marginal.scope.query) == [0]
    # Structural marginalization and a missing value are the same test of the observed variable.
    assert_pvalues_close(marginal(x), wrapper(with_missing), rtol=1e-12)
    assert wrapper.marginalize([0, 1]) is None
    product = Product(inputs=[_normal(0, 0.0, 1.0), _normal(1, 1.0, 2.0)])
    for prune in (True, False):
        marginal = MembershipCircuit(product, config).marginalize([1], prune=prune)
        assert type(marginal.module) is type(product.marginalize([1], prune=prune))


def test_validate_choice_holds_for_the_wrapper_and_its_marginals():
    class _NanFromTwoChildren(ProductCombination):
        name = "nan_from_two"

        def combine(self, p, *, weights=None, observed=None, context=None):
            return torch.where(torch.tensor(p.shape[-1] == 2), NAN, p.amax(-1))

    two_roots = Product(inputs=_normal_layer(2, channels=2))
    with pytest.raises(ShapeError, match="single root node"):
        MembershipCircuit(two_roots, _config())
    unvalidated = MembershipCircuit(two_roots, _config(), validate=False)
    for wrapper, num_columns in ((unvalidated, 2), (unvalidated.marginalize([1]), 1)):
        with pytest.raises(ShapeError, match="single root node"):
            wrapper(_data(3, num_columns))

    # Valid with three children; its marginal has two and must be validated as well.
    model = Product(inputs=[_normal(0, 0.0, 1.0), _normal(1, 1.0, 2.0), _normal(2, 0.0, 1.0)])
    validated = MembershipCircuit(model, MembershipTestConfig(ArithmeticMeanK(), _NanFromTwoChildren()))
    with pytest.raises(InvalidParameterError, match="NaN"):
        validated.marginalize([2])


def test_extra_repr_names_the_test_and_wrong_arguments_raise():
    wrapper = MembershipCircuit(_mixture(), _config(side="left", discrete_mode="midp"))
    assert "test=left_S_AMean_K_P_Bonf_D_midp" in repr(wrapper)

    with pytest.raises(InvalidTypeError, match="module must be"):
        MembershipCircuit("no module", _config())  # type: ignore[arg-type]
    with pytest.raises(InvalidTypeError, match="config must be"):
        MembershipCircuit(_mixture(), "both")  # type: ignore[arg-type]


# Validation when a circuit is wrapped


def test_wrapping_raises_for_a_sum_whose_children_have_different_scopes():
    def leaf(order: list[int]) -> Normal:
        loc, scale = torch.zeros(2, 1, 1, dtype=torch.float64), torch.ones(2, 1, 1, dtype=torch.float64)
        return Normal(scope=Scope(order), loc=loc, scale=scale)

    weights = torch.tensor([0.4, 0.6], dtype=torch.float64).reshape(1, 2, 1, 1).repeat(2, 1, 1, 1)
    model = Product(inputs=Sum(inputs=[leaf([0, 1]), leaf([1, 0])], weights=weights))
    x = _data(4, 2)

    # Complete rows cannot show the defect: the probe rows with one observed variable do.
    assert membership_pvalues(model, x, _config()).shape == (4,)
    with pytest.raises(StructureError, match="smooth"):
        MembershipCircuit(model, _config())
    x[0, 0] = NAN
    with pytest.raises(StructureError, match="smooth"):
        MembershipCircuit(model, _config(), validate=False)(x)


def test_wrapping_raises_for_invalid_sum_rule_coefficients():
    def too_small(weights: Tensor, context: SumNodeContext) -> tuple[Tensor, Tensor]:
        return weights, torch.ones_like(weights[..., 0])

    config = MembershipTestConfig(WeightedArithmeticMean(too_small, name="too_small"), Bonferroni())

    with pytest.raises(InvalidParameterError, match="too_small"):
        MembershipCircuit(_mixture(), config)


def test_validation_splits_the_probe_rows_by_the_budget(monkeypatch):
    model = _rat_spn()
    values_per_row = sum(
        math.prod(module.out_shape) for module in model.modules() if isinstance(module, Module)
    )
    probes: list[Tensor] = []

    def recording(module, data, config, *, seed=None):
        probes.append(data.clone())
        return membership_pvalues(module, data, config, seed=seed)

    monkeypatch.setattr("spflow.zoo.mc.membership_circuit.membership_pvalues", recording)
    for rows_per_pass, expected in ((1, [1] * 7), (4, [1, 4, 2]), (100, [1, 6])):
        monkeypatch.setattr("spflow.zoo.mc.membership_circuit._PROBE_VALUES", rows_per_pass * values_per_row)
        probes.clear()

        MembershipCircuit(model, _config())

        assert [probe.shape[0] for probe in probes] == expected
        # The complete row first, then one row per variable in which only that variable is observed.
        observed = ~torch.isnan(torch.cat(probes))
        assert bool(observed[0].all())
        assert torch.equal(observed[1:], torch.eye(6, dtype=torch.bool, device=observed.device))


# Unsupported modules and subclasses

# Class name -> (builder of a circuit that contains it, number of variables, part of the message)
UNSUPPORTED = {
    "SignedSum": (lambda: SignedSum(inputs=Product(inputs=_normal_layer(2)), out_channels=1), 2, "of type"),
    "MembershipCircuit": (
        lambda: MembershipCircuit(_mixture(), _config()),
        2,
        "do not look into the wrapper",
    ),
    "SplitConsecutive": (lambda: SplitConsecutive(_normal_layer(4)), 4, "only as the direct input of"),
}


def test_unsupported_module_raises_with_its_class_name():
    failures = []
    for name, (build, num_columns, message) in UNSUPPORTED.items():
        with collect_failures(failures, name):
            with default_dtype(torch.float64):
                model = build()
            with pytest.raises(UnsupportedOperationError, match=f"{message}.*'{name}'|'{name}'.*{message}"):
                membership_pvalues(model, _data(3, num_columns), _config())

    assert_no_failures(failures)


# (supported class, model of the structure zoo that contains a module of exactly this class)
GUARDED_CLASSES = [
    (RatSPN, "rat_ep_d6"),
    (Cat, "cat_features_mixed"),
    (RepetitionMixingLayer, "mixing_layer_two_channels"),
    (Sum, "layered_sum_product"),
    (ElementwiseSum, "elementwise_sum"),
    (Product, "layered_sum_product"),
    (Factorize, "factorize_d7_depth2"),
    (ElementwiseProduct, "ep_list_broadcast"),
    (OuterProduct, "outer_list_2x3"),
    (SplitConsecutive, "ep_split_consecutive_k2"),
    (SplitInterleaved, "ep_split_interleaved_k2"),
    (SplitByIndex, "ep_split_by_index"),
]


def test_subclass_of_a_supported_type_raises_only_if_it_overrides_the_log_likelihood():
    config = MembershipTestConfig(ArithmeticMeanK(), Fisher())
    failures = []
    for cls, name in GUARDED_CLASSES:
        zoo = zoo_model(name)
        module = next(module for module in zoo.model.modules() if type(module) is cls)

        def log_likelihood(self, data, cache=None, cls=cls):
            return cls.log_likelihood(self, data, cache=cache)

        expected = membership_pvalues(zoo.model, zoo.rows, config)
        try:
            with collect_failures(failures, cls.__name__):
                module.__class__ = type(f"Renamed{cls.__name__}", (cls,), {})
                assert torch.equal(membership_pvalues(zoo.model, zoo.rows, config), expected)
                module.__class__ = type(f"Own{cls.__name__}", (cls,), {"log_likelihood": log_likelihood})
                with pytest.raises(UnsupportedOperationError, match=f"'Own{cls.__name__}'.*overrides"):
                    membership_pvalues(zoo.model, zoo.rows, config)
        finally:
            # The models of the zoo are reused by other tests.
            module.__class__ = cls

    assert_no_failures(failures)


# Arguments and data of the pass


def test_arguments_of_wrong_type_or_value_raise():
    x = _data(3, 2)
    cases = [
        (dict(model="model"), InvalidTypeError, "model must be"),
        (dict(config={"side": "both"}), InvalidTypeError, "config must be"),
        (
            dict(data=IntervalEvidence(low=torch.zeros(1, 2), high=torch.ones(1, 2))),
            InvalidTypeError,
            "data must",
        ),
        (dict(data=torch.zeros(1, 2, dtype=torch.bool)), InvalidTypeError, "data must be"),
        (dict(data=torch.zeros(2, dtype=torch.float64)), ShapeError, r"shape \(N, D\)"),
        (dict(data=x[:, :1]), ShapeError, "1 columns.*at least 2"),
        (dict(seed=True), InvalidTypeError, "seed must be"),
        (dict(seed=1.5), InvalidTypeError, "seed must be"),
        (dict(seed=2**64), InvalidParameterError, "seed must lie in"),
    ]
    failures = []
    for change, error, message in cases:
        arguments = dict(model=_mixture(), data=x, config=_config(), seed=None) | change
        with collect_failures(failures, str(change)):
            with pytest.raises(error, match=message):
                membership_pvalues(
                    arguments["model"], arguments["data"], arguments["config"], seed=arguments["seed"]
                )

    assert_no_failures(failures)


def test_accepted_data_variants_give_the_same_pvalues():
    x = torch.tensor([[0.0, 1.0], [2.0, -3.0], [4.0, 0.0]], dtype=torch.float64)
    expected = membership_pvalues(_mixture(), x, _config())
    variants = {
        "float32": x.float(),
        "int64": x.long(),
        "requires_grad": x.clone().requires_grad_(True),
        "extra_columns": torch.cat([x, torch.full((3, 3), NAN, dtype=torch.float64)], dim=1),
    }
    for name, data in variants.items():
        pvalues = membership_pvalues(_mixture(), data, _config())

        assert pvalues.dtype == torch.float64 and not pvalues.requires_grad, name
        assert torch.equal(pvalues, expected), name

    empty = membership_pvalues(_mixture(), torch.zeros((0, 2), dtype=torch.float64), _config())
    assert empty.shape == (0,) and empty.dtype == torch.float64


# What the pass must leave alone


def test_float32_model_is_accepted_and_not_changed():
    model = _rat_spn().float().train()
    before = _state(model)
    twin = copy.deepcopy(model).double()
    x = (3.0 * _data(8, 6)).to(torch.float32)
    x[0, 3] = NAN
    config = MembershipTestConfig(ArithmeticMeanK(), Fisher())

    with default_dtype(torch.float32), torch.enable_grad():
        pvalues = membership_pvalues(model, x, config)
        assert torch.is_grad_enabled() and torch.get_default_dtype() == torch.float32

    assert pvalues.dtype == torch.float64 and not pvalues.requires_grad and model.training
    after = model.state_dict()
    assert all(
        after[name].dtype == value.dtype and torch.equal(after[name], value) for name, value in before.items()
    )
    assert all(value.dtype != torch.float64 for value in after.values())
    assert all(parameter.grad is None for parameter in model.parameters())
    # Values clipped to 1 could not show a difference to the float64 twin, which agrees up to float32
    # accuracy only because the leaves compute their scale in float32.
    assert int(((pvalues > 0) & (pvalues < 1)).sum()) >= 6
    assert_pvalues_close(pvalues, membership_pvalues(twin, x, config), rtol=1e-4)


def test_sum_weights_are_normalized_in_float64_and_zero_weights_count_in_k():
    # Every child gives x, so AM-k gives K * x * (sum of the weights): exact only if the pass normalizes
    # the float32 weights itself, and K counts a child of weight zero.
    generator = torch.Generator(device="cpu").manual_seed(23)
    logits = torch.randn((1, 7, 1, 1), generator=generator, dtype=torch.float32, device="cpu")
    leaves = [_uniform(0) for _ in range(7)]
    root = Sum(inputs=leaves, weights=torch.softmax(logits, dim=1).to(leaves[0].device))
    x = torch.tensor([[0.01], [0.1], [0.137]], dtype=torch.float64)

    assert root.logits.dtype == torch.float32 and float(root.weights.double().sum()) != 1.0
    assert_pvalues_close(membership_pvalues(root, x, _config(side="left")), 7 * x[:, 0], rtol=1e-14)
    with torch.no_grad():
        root.logits[:, 2] = -float("inf")
    assert_pvalues_close(membership_pvalues(root, x, _config(side="left")), 7 * x[:, 0], rtol=1e-12)


def test_result_does_not_depend_on_the_default_device():
    # A tensor created without an explicit device lands on "meta" and cannot combine with CPU operands.
    rate = torch.tensor([[2.0, 4.0], [5.0, 1.0], [3.0, 3.5], [0.5, 7.0]], dtype=torch.float64, device="cpu")
    leaf = Poisson(scope=Scope([0, 1, 2, 3]), rate=rate.unsqueeze(-1))
    with default_dtype(torch.float64):
        model = Sum(inputs=Product(inputs=leaf), weights=torch.tensor([0.5, 0.5], device="cpu")).to("cpu")
    x = torch.tensor([[1.0, 4.0, 2.0, 0.0], [NAN, 9.0, 3.0, NAN]], dtype=torch.float64, device="cpu")
    configs = [
        MembershipTestConfig(ArithmeticMeanK(), product_rule, discrete_mode=mode)
        for product_rule in (HarmonicMean(), Fisher())
        for mode in ("exact", "randomized")
    ]
    expected = [membership_pvalues(model, x, config, seed=3) for config in configs]
    previous = torch.tensor(0.0).device

    torch.set_default_device("meta")
    try:
        actual = [membership_pvalues(model, x, config, seed=3) for config in configs]
        MembershipCircuit(model, configs[1])
    finally:
        torch.set_default_device(previous)

    for got, want in zip(actual, expected):
        assert got.device.type == "cpu" and torch.equal(got, want.cpu())


# Random numbers


def test_randomized_mode_uses_the_seed_or_else_the_global_generator():
    model, config, x = (
        _poisson_product(),
        _config(discrete_mode="randomized"),
        torch.tensor(COUNTS, dtype=torch.float64),
    )

    first = membership_pvalues(model, x, config, seed=7)

    assert torch.equal(first, MembershipCircuit(model, config)(x, seed=7))
    assert torch.equal(first, membership_pvalues(model, x, config, seed=np.uint8(7)))
    assert not torch.equal(first, membership_pvalues(model, x, config, seed=8))
    for seed in (2**64 - 1, -(2**63)):
        assert bool(torch.isfinite(membership_pvalues(model, x, config, seed=seed)).all())

    torch.manual_seed(21)
    first = membership_pvalues(model, x, config)
    second = membership_pvalues(model, x, config)
    torch.manual_seed(21)
    assert torch.equal(first, membership_pvalues(model, x, config))
    assert not torch.equal(first, second)


def test_randomized_mode_draws_one_number_per_row_and_column():
    # One uniform u per row and column from a seeded CPU generator; the left Poisson p-value is
    # P(X < x) + (1 - u) * P(X = x).
    rate = torch.tensor([2.0, 5.0, 0.7], dtype=torch.float64, device="cpu")
    x = torch.tensor(COUNTS, dtype=torch.float64, device="cpu")
    generator = torch.Generator(device="cpu").manual_seed(4)
    uniforms = torch.rand(tuple(x.shape), generator=generator, dtype=torch.float64, device="cpu")
    poisson = torch.distributions.Poisson(rate)
    cdf_below = torch.stack(
        [poisson.log_prob(torch.full_like(rate, float(k))).exp() for k in range(10)]
    ).cumsum(0)
    below = torch.where(x > 0, cdf_below[(x - 1).clamp(min=0).long(), torch.arange(3, device="cpu")], 0.0)
    leaf_p = below + (1.0 - uniforms) * poisson.log_prob(x).exp()
    expected = (3.0 * leaf_p.min(dim=1).values).clamp(max=1.0)
    config = _config(side="left", discrete_mode="randomized")

    pvalues = membership_pvalues(_poisson_product(), x.to(torch.tensor(0.0).device), config, seed=4)
    assert_pvalues_close(pvalues, expected, rtol=1e-12)


def test_pass_and_wrapping_leave_the_global_generator_alone():
    model, x = _poisson_product(), torch.tensor(COUNTS, dtype=torch.float64)
    torch.manual_seed(2)
    state = torch.get_rng_state()

    # The seed is ignored outside the randomized mode; wrapping evaluates its probe rows with a seed.
    for mode in ("exact", "midp"):
        with_seed = membership_pvalues(model, x, _config(discrete_mode=mode), seed=1)
        assert torch.equal(with_seed, membership_pvalues(model, x, _config(discrete_mode=mode), seed=2))
        assert torch.equal(with_seed, membership_pvalues(model, x, _config(discrete_mode=mode)))
    MembershipCircuit(model, _config(discrete_mode="randomized"))

    assert torch.equal(torch.get_rng_state(), state)


# Weights, shared modules and the arguments of the sum rule


def test_shared_module_is_evaluated_once_per_call():
    shared = Sum(inputs=[_uniform(0), _uniform(0)], weights=torch.tensor([0.5, 0.5], dtype=torch.float64))
    root = Sum(
        inputs=[Product(inputs=[shared, _uniform(1)]), Product(inputs=[shared, _uniform(1)])],
        weights=torch.tensor([0.2, 0.8], dtype=torch.float64),
    )
    calls: list[int] = []

    def counting(weights: Tensor, context: SumNodeContext) -> tuple[Tensor, Tensor]:
        calls.append(context.num_children)
        return am_k_coefficients(weights, context)

    config = MembershipTestConfig(
        WeightedArithmeticMean(counting, name="counting"), Bonferroni(), side="left"
    )
    x = torch.tensor([[0.1, 0.2], [0.03, 0.9]], dtype=torch.float64)

    first = membership_pvalues(root, x, config)
    calls_of_first = len(calls)
    second = membership_pvalues(root, x * 0.5, config)

    # Two sum modules, one call each per pass, whatever the number of rows and parents.
    assert calls_of_first == 2 and len(calls) == 4
    # shared: 2 * x0 (clipped); products: min(1, 2 * min(...)); root as shared. No reuse for new data.
    assert_pvalues_close(first, torch.tensor([0.8, 0.24], dtype=torch.float64), rtol=1e-12)
    assert_pvalues_close(second, torch.tensor([0.4, 0.12], dtype=torch.float64), rtol=1e-12)


def test_weights_that_are_not_finite_or_unchecked_nan_coefficients_raise():
    root = _mixture()
    with torch.no_grad():
        root.logits[:, 0] = NAN
    with pytest.raises(InvalidWeightsError, match="weights are not finite"):
        membership_pvalues(root, _data(3, 2), _config())

    def broken(weights: Tensor, context: SumNodeContext) -> tuple[Tensor, Tensor]:
        return weights, torch.full_like(weights[..., 0], NAN)

    config = MembershipTestConfig(
        WeightedArithmeticMean(broken, name="broken", check_validity=False), Bonferroni()
    )
    with pytest.raises(InvalidParameterError, match="NaN"):
        membership_pvalues(_mixture(), _data(3, 2), config)


def test_sum_rule_receives_the_context_and_the_mask_of_the_observed_children():
    calls: list[tuple[SumNodeContext, Tensor | None]] = []

    class _Recording(SumCombination):
        name = "recording"

        def combine(self, p, *, weights=None, observed=None, context=None):
            calls.append((context, observed))
            return ArithmeticMeanK().combine(p, weights=weights, observed=observed, context=context)

    root = _mixture()
    x = _data(3, 2)
    x[1] = NAN

    membership_pvalues(root, x, MembershipTestConfig(_Recording(), Bonferroni()))

    [(context, mask)] = calls
    assert context.module is root and context.num_children == 2 and list(context.scope.query) == [0, 1]
    assert mask is not None and mask.dtype == torch.bool
    assert mask.reshape(3, 2).tolist() == [[True, True], [False, False], [True, True]]


# Nesting depth


def _deepest_call(function: Callable[[], object]) -> int:
    """Return the largest number of nested Python calls that ``function()`` reaches."""
    depth = deepest = 0

    def count(frame: object, event: str, argument: object) -> None:
        nonlocal depth, deepest
        if event == "call":
            depth += 1
            deepest = max(deepest, depth)
        elif event == "return":
            depth -= 1

    previous = sys.getprofile()
    sys.setprofile(count)
    try:
        function()
    finally:
        sys.setprofile(previous)
    return deepest


@pytest.mark.parametrize("list_of_inputs", [False, True], ids=["single_input", "list_of_inputs"])
def test_pass_needs_no_more_stack_per_module_than_log_likelihood(list_of_inputs: bool):
    # More frames per module than the core would raise a RecursionError on circuits the core still
    # evaluates. Frames are counted on short chains; a list of inputs goes through a Cat module.
    short, long = 10, 30

    def frames_per_product(evaluate: Callable[[Module, Tensor], Tensor]) -> float:
        deepest = {}
        for depth in (short, short, long):  # The first call imports modules: it is measured again.
            chain: Module = _normal(0, 0.0, 1.0)
            for level in range(1, depth + 1):
                chain = Product(inputs=[chain, _normal(level, 0.0, 1.0)] if list_of_inputs else chain)
            data = torch.full((1, max(chain.scope.query) + 1), 0.5, dtype=torch.float64)
            deepest[depth] = _deepest_call(lambda: evaluate(chain, data))
        return (deepest[long] - deepest[short]) / (long - short)

    core = frames_per_product(lambda model, data: model.log_likelihood(data))
    membership_pass = frames_per_product(lambda model, data: membership_pvalues(model, data, _config()))

    assert (
        membership_pass <= core
    ), f"frames per Product: {membership_pass:g} in the pass, {core:g} in the core"


# Inputs that do not fit together


def test_inputs_and_weights_of_mismatched_shapes_raise():
    with default_dtype(torch.float64):
        third = Normal(scope=Scope([2]), loc=torch.zeros(1, 2, 1), scale=torch.ones(1, 2, 1))
        layer = _normal_layer(2, channels=3, repetitions=2)
        # The constructor accepts weights for three repetitions over an input with two.
        mismatched_sum = Product(inputs=Sum(inputs=layer, out_channels=1, num_repetitions=3))
        repetition_root = Sum(inputs=Product(inputs=layer), out_channels=1, num_repetitions=2)
    unequal = "4 features cannot be split into 3 parts of equal size"
    weights_mismatch = "Sum with scope.*do not fit the weights"
    cases = [
        *[
            (_single_root(ElementwiseProduct(split(_normal_layer(4), num_splits=3))), 4, None, unequal)
            for split in (SplitConsecutive, SplitInterleaved)
        ],
        (_single_root(ElementwiseProduct([_normal_layer(2), third])), 3, None, "same number of features"),
        (mismatched_sum, 2, None, weights_mismatch),
        (mismatched_sum, 2, MaxP(), weights_mismatch),
        (repetition_root, 2, None, "single root node.*RepetitionMixingLayer over the repetitions"),
    ]
    failures = []
    for model, num_columns, sum_rule, message in cases:
        config = MembershipTestConfig(sum_rule or ArithmeticMeanK(), Bonferroni())
        with collect_failures(failures, message):
            with pytest.raises(ShapeError, match=message):
                membership_pvalues(model, _data(3, num_columns), config)

    assert_no_failures(failures)


# User-defined rules


class _ChangedSumRule(SumCombination):
    name = "changed_sum"

    def __init__(self, change: Callable[[Tensor], object]) -> None:
        self.change = change

    def combine(self, p, *, weights=None, observed=None, context=None):
        return self.change(ArithmeticMeanK().combine(p, weights=weights, observed=observed, context=context))


class _ChangedProductRule(ProductCombination):
    name = "changed_product"

    def __init__(self, change: Callable[[Tensor], object]) -> None:
        self.change = change

    def combine(self, p, *, weights=None, observed=None, context=None):
        return self.change(Bonferroni().combine(p, observed=observed))


# Change of the result -> (exception, part of the message); a scalar would broadcast to every row.
BROKEN_RESULTS = {
    lambda result: result.float(): (InvalidTypeError, "must return float64"),
    lambda result: result.tolist(): (InvalidTypeError, "must return a torch.Tensor"),
    lambda result: result.unsqueeze(-1): (ShapeError, "must return one p-value per node"),
    lambda result: result.mean(): (ShapeError, "must return one p-value per node"),
}


def test_rule_with_a_result_of_wrong_type_or_shape_raises():
    x = _data(6, 2)
    x[4, 1] = NAN
    x[5] = NAN
    # Unchanged, the user-defined rules give the result of the built-in ones.
    unchanged = MembershipTestConfig(_ChangedSumRule(lambda r: r), _ChangedProductRule(lambda r: r))
    assert torch.equal(
        membership_pvalues(_mixture(), x, unchanged), membership_pvalues(_mixture(), x, _config())
    )

    failures = []
    for change, (error, message) in BROKEN_RESULTS.items():
        configs = {
            "_ChangedSumRule": MembershipTestConfig(_ChangedSumRule(change), Bonferroni()),
            "_ChangedProductRule": MembershipTestConfig(ArithmeticMeanK(), _ChangedProductRule(change)),
        }
        for rule_name, config in configs.items():
            with collect_failures(failures, f"{rule_name} {message}"):
                with pytest.raises(error, match=f"{rule_name} {message}"):
                    membership_pvalues(_mixture(), x, config)

    assert_no_failures(failures)


def test_sum_rule_may_return_its_input_without_the_children_axis():
    class _MaxWithoutWeights(SumCombination):
        name = "max_without_weights"

        def combine(self, p, *, weights=None, observed=None, context=None):
            return p.amax(-1)

    # The inner Sum has four output channels: the result of the rule has one channel and is broadcast.
    with default_dtype(torch.float64):
        model = _single_root(Sum(inputs=_normal_layer(2, channels=3), out_channels=4))
    x = _data(5, 2)

    expected = membership_pvalues(model, x, MembershipTestConfig(MaxP(), Bonferroni()))
    assert torch.equal(
        membership_pvalues(model, x, MembershipTestConfig(_MaxWithoutWeights(), Bonferroni())), expected
    )


def test_package_exports_resolve():
    import spflow.zoo.mc as package

    assert len(set(package.__all__)) == len(package.__all__)
    assert all(hasattr(package, name) for name in package.__all__)
    assert {"MembershipCircuit", "MembershipTestConfig", "membership_pvalues", "gof_report"} <= set(
        package.__all__
    )
