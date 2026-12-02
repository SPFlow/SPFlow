"""Tests of the ``MembershipCircuit`` wrapper and of the argument handling of the p-value pass.

The numerical correctness of the pass is tested in ``test_mc_circuit_fixture.py``,
``test_mc_missing_data.py`` and ``test_mc_structure.py``. This file tests what surrounds it: the
wrapper and its delegation, the validation when a circuit is wrapped, the errors for unsupported
modules, and that the pass leaves the model, the random number generator and the grad mode alone.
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
from spflow.modules.conv.prod_conv import ProdConv
from spflow.modules.conv.sum_conv import SumConv
from spflow.modules.einsum.einsum_layer import EinsumLayer
from spflow.modules.einsum.linsum_layer import LinsumLayer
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
from spflow.modules.sos.socs import SOCS
from spflow.modules.sums.elementwise_sum import ElementwiseSum
from spflow.modules.sums.repetition_mixing_layer import RepetitionMixingLayer
from spflow.modules.sums.signed_sum import SignedSum
from spflow.modules.sums.sum import Sum
from spflow.modules.wrapper.image_wrapper import ImageWrapper
from spflow.utils.cache import Cache
from spflow.zoo.cms.joint import JointLogLikelihood
from spflow.zoo.einet.einet import Einet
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
from tests.zoo.mc.mc_test_utils import assert_pvalues_close, default_dtype

pytestmark = [pytest.mark.integration_style]

NAN = float("nan")


def _config(**options: str) -> MembershipTestConfig:
    return MembershipTestConfig(sum_rule=ArithmeticMeanK(), product_rule=Bonferroni(), **options)


def _normal(variable: int, loc: float, scale: float) -> Normal:
    """Build a single Normal node in ``float64``."""
    return Normal(
        scope=Scope([variable]),
        loc=torch.tensor([[[loc]]], dtype=torch.float64),
        scale=torch.tensor([[[scale]]], dtype=torch.float64),
    )


def _uniform(variable: int) -> Uniform:
    """Build a Uniform(0, 1) node: its left p-value is the observed value itself."""
    return Uniform(
        scope=Scope([variable]),
        low=torch.zeros(1, 1, 1, dtype=torch.float64),
        high=torch.ones(1, 1, 1, dtype=torch.float64),
    )


def _mixture() -> Sum:
    """Build a mixture of two products over the variables 0 and 1."""
    return Sum(
        inputs=[
            Product(inputs=[_normal(0, 0.0, 1.0), _normal(1, 1.0, 2.0)]),
            Product(inputs=[_normal(0, 2.0, 1.5), _normal(1, -1.0, 1.0)]),
        ],
        weights=torch.tensor([0.3, 0.7], dtype=torch.float64),
    )


def _normal_layer(num_features: int, channels: int = 2, repetitions: int = 1) -> Normal:
    """Build a Normal leaf layer with seeded parameters in ``float64``."""
    generator = torch.Generator(device="cpu").manual_seed(num_features * 100 + channels * 10 + repetitions)
    shape = (num_features, channels, repetitions)
    return Normal(
        scope=Scope(list(range(num_features))),
        loc=torch.randn(shape, generator=generator, dtype=torch.float64, device="cpu").to(
            torch.tensor(0.0).device
        ),
        scale=(torch.rand(shape, generator=generator, dtype=torch.float64, device="cpu") + 0.5).to(
            torch.tensor(0.0).device
        ),
    )


def _rat_spn(n_root_nodes: int = 3) -> RatSPN:
    """Build a small RAT-SPN over six variables in ``float64``."""
    with default_dtype(torch.float64):
        return RatSPN(
            leaf_modules=[_normal_layer(6, channels=4, repetitions=2)],
            n_root_nodes=n_root_nodes,
            n_region_nodes=2,
            num_repetitions=2,
            depth=2,
            outer_product=False,
        )


def _data(num_rows: int, num_columns: int, seed: int = 0) -> Tensor:
    """Draw seeded data on the default device."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    values = torch.randn((num_rows, num_columns), generator=generator, dtype=torch.float64, device="cpu")
    return values.to(torch.tensor(0.0).device)


def _state(model: Module) -> dict[str, Tensor]:
    return {name: value.clone() for name, value in model.state_dict().items()}


# ---------------------------------------------------------------------------------------------------
# The wrapper
# ---------------------------------------------------------------------------------------------------


def test_forward_returns_the_pvalues_of_the_pass():
    root, config = _mixture(), _config()
    wrapper = MembershipCircuit(root, config)
    x = _data(7, 2)
    x[1, 0] = NAN
    x[2] = NAN

    pvalues = wrapper(x)

    assert wrapper.module is root
    assert wrapper.config is config
    assert pvalues.shape == (7,)
    assert pvalues.dtype == torch.float64
    assert not pvalues.requires_grad
    assert bool(((pvalues >= 0) & (pvalues <= 1)).all())
    # The wrapper adds nothing to the pass: the same function runs on the same input.
    assert torch.equal(pvalues, membership_pvalues(root, x, config))
    assert torch.equal(pvalues, wrapper.pvalues(x))
    assert torch.equal(pvalues, wrapper.forward(x))


def test_pvalues_of_a_rat_spn_have_one_value_per_row():
    model = _rat_spn(n_root_nodes=3)
    wrapper = MembershipCircuit(model, _config())
    x = _data(5, 6)
    x[0] = 40.0  # far away from every leaf

    pvalues = wrapper(x)

    assert pvalues.shape == (5,)
    assert bool(torch.isfinite(pvalues).all())
    assert pvalues[0] < 1e-6


def test_pvalues_are_finite_for_extreme_and_missing_values():
    wrapper = MembershipCircuit(_mixture(), _config())
    x = torch.tensor(
        [
            [float("inf"), 0.0],
            [-float("inf"), float("inf")],
            [1e308, -1e308],
            [NAN, 1e308],
            [NAN, NAN],
            [0.0, NAN],
        ],
        dtype=torch.float64,
    )

    pvalues = wrapper(x)

    assert bool(torch.isfinite(pvalues).all())
    assert bool(((pvalues >= 0) & (pvalues <= 1)).all())
    assert pvalues[4] == 1.0


def test_log_likelihood_is_delegated_and_keeps_gradients():
    root = _mixture()
    wrapper = MembershipCircuit(root, _config())
    x = _data(4, 2)
    cache = Cache()

    log_likelihood = wrapper.log_likelihood(x, cache=cache)

    assert torch.equal(log_likelihood, root.log_likelihood(x))
    # A parent module looks up its inputs in the cache under their own key.
    assert cache.get("log_likelihood", wrapper) is log_likelihood
    log_likelihood.sum().backward()
    assert root.logits.grad is not None
    assert not wrapper(x).requires_grad


@pytest.mark.parametrize("n_root_nodes", [1, 3])
def test_sample_is_delegated_to_the_public_sample_of_the_circuit(n_root_nodes: int):
    model = _rat_spn(n_root_nodes=n_root_nodes)
    wrapper = MembershipCircuit(model, _config())

    torch.manual_seed(11)
    from_wrapper = wrapper.sample(num_samples=6)
    torch.manual_seed(11)
    from_model = model.sample(num_samples=6)

    assert torch.equal(from_wrapper, from_model)
    # The most probable values do not depend on random numbers.
    torch.manual_seed(12)
    most_probable = wrapper.mpe(num_samples=2)
    torch.manual_seed(13)
    assert torch.equal(most_probable, model.mpe(num_samples=2))
    evidence = torch.full((3, 6), NAN, dtype=torch.float64)
    evidence[:, 0] = 0.25
    completed = wrapper.sample_with_evidence(evidence)
    assert not bool(torch.isnan(completed).any())
    assert torch.equal(completed[:, 0], evidence[:, 0])


def test_expectation_maximization_trains_the_wrapped_circuit():
    model = _rat_spn(n_root_nodes=1)
    twin = copy.deepcopy(model)
    wrapper = MembershipCircuit(model, _config())
    with torch.no_grad():
        data = model.sample(data=torch.full((200, 6), NAN, dtype=torch.float64))
    before = _state(model)

    expectation_maximization(wrapper, data, max_steps=2)
    expectation_maximization(twin, data, max_steps=2)

    after = model.state_dict()
    assert any(not torch.equal(before[name], after[name]) for name in before)
    for name, value in twin.state_dict().items():
        torch.testing.assert_close(after[name], value, rtol=1e-12, atol=0.0)


def test_marginalize_wraps_the_marginal_circuit_with_the_same_test():
    root, config = _mixture(), _config()
    wrapper = MembershipCircuit(root, config)
    x = _data(6, 2)
    with_missing = x.clone()
    with_missing[:, 1] = NAN

    marginal = wrapper.marginalize([1])

    assert isinstance(marginal, MembershipCircuit)
    assert marginal.config is config
    assert list(marginal.scope.query) == [0]
    # Structural marginalization and a missing value are the same test of the observed variable.
    assert_pvalues_close(marginal(x), wrapper(with_missing), rtol=1e-12)
    assert wrapper.marginalize([0, 1]) is None


def test_extra_repr_names_the_test_configuration():
    wrapper = MembershipCircuit(_mixture(), _config(side="left", discrete_mode="midp"))

    assert "test=left_S_AMean_K_P_Bonf_D_midp" in wrapper.extra_repr()
    assert "test=left_S_AMean_K_P_Bonf_D_midp" in repr(wrapper)


def test_wrapper_exposes_the_parameters_of_the_circuit():
    root = _mixture()
    wrapper = MembershipCircuit(root, _config())

    assert [id(parameter) for parameter in wrapper.parameters()] == [
        id(parameter) for parameter in root.parameters()
    ]


@pytest.mark.parametrize(
    ("module", "config"),
    [("no module", _config()), (None, _config())],
    ids=["string", "none"],
)
def test_wrapper_rejects_a_module_of_wrong_type(module: object, config: MembershipTestConfig):
    with pytest.raises(InvalidTypeError, match="module must be"):
        MembershipCircuit(module, config)  # type: ignore[arg-type]


@pytest.mark.parametrize("validate", [True, False])
def test_wrapper_rejects_a_config_of_wrong_type(validate: bool):
    with pytest.raises(InvalidTypeError, match="config must be"):
        MembershipCircuit(_mixture(), "both", validate=validate)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------------------------------
# Validation when a circuit is wrapped
# ---------------------------------------------------------------------------------------------------


def _two_roots() -> Module:
    """Build a circuit whose output has two channels, that is two root nodes."""
    return Product(inputs=_normal_layer(2, channels=2))


def _non_smooth_sum() -> Module:
    """Build a sum whose children have the variables 0 and 1 in opposite feature order.

    Feature 0 of the sum mixes variable 0 with variable 1, so its children have different scopes.
    """

    def leaf(order: list[int]) -> Normal:
        return Normal(
            scope=Scope(order),
            loc=torch.zeros(2, 1, 1, dtype=torch.float64),
            scale=torch.ones(2, 1, 1, dtype=torch.float64),
        )

    weights = torch.tensor([0.4, 0.6], dtype=torch.float64).reshape(1, 2, 1, 1).repeat(2, 1, 1, 1)
    return Product(inputs=Sum(inputs=[leaf([0, 1]), leaf([1, 0])], weights=weights))


def test_wrapping_raises_for_a_circuit_without_single_root():
    with pytest.raises(ShapeError, match="single root node"):
        MembershipCircuit(_two_roots(), _config())


def test_wrapping_without_validation_defers_the_error_to_the_first_call():
    wrapper = MembershipCircuit(_two_roots(), _config(), validate=False)

    with pytest.raises(ShapeError, match="single root node"):
        wrapper(_data(3, 2))


def test_wrapping_raises_for_a_sum_whose_children_have_different_scopes():
    model = _non_smooth_sum()
    complete = _data(4, 2)

    # Complete rows cannot show the defect: the probe rows with one observed variable do.
    assert membership_pvalues(model, complete, _config()).shape == (4,)
    with pytest.raises(StructureError, match="smooth"):
        MembershipCircuit(model, _config())
    one_missing = complete.clone()
    one_missing[0, 0] = NAN
    with pytest.raises(StructureError, match="smooth"):
        MembershipCircuit(model, _config(), validate=False)(one_missing)


def test_wrapping_raises_for_invalid_sum_rule_coefficients():
    def too_small(weights: Tensor, context: SumNodeContext) -> tuple[Tensor, Tensor]:
        return weights, torch.ones_like(weights[..., 0])

    config = MembershipTestConfig(
        sum_rule=WeightedArithmeticMean(too_small, name="too_small"), product_rule=Bonferroni()
    )

    with pytest.raises(InvalidParameterError, match="too_small"):
        MembershipCircuit(_mixture(), config)


def test_wrapping_does_not_use_the_global_random_number_generator():
    leaf = Poisson(scope=Scope([0, 1]), rate=torch.tensor([[[2.0]], [[5.0]]], dtype=torch.float64))
    config = _config(discrete_mode="randomized")
    torch.manual_seed(5)
    expected = torch.rand(3, device="cpu")

    torch.manual_seed(5)
    MembershipCircuit(Product(inputs=leaf), config)

    assert torch.equal(torch.rand(3, device="cpu"), expected)


def test_wrapping_a_membership_circuit_raises():
    inner = MembershipCircuit(_mixture(), _config())

    with pytest.raises(UnsupportedOperationError, match="MembershipCircuit"):
        MembershipCircuit(inner, _config())


# ---------------------------------------------------------------------------------------------------
# Unsupported modules
# ---------------------------------------------------------------------------------------------------


def _single_root(module: Module) -> Module:
    with default_dtype(torch.float64):
        return Sum(inputs=Product(inputs=module), out_channels=1)


def _build_unsupported(name: str) -> tuple[Module, int]:
    """Build a circuit that contains the named unsupported module; return it with its number of variables."""
    with default_dtype(torch.float64):
        if name == "EinsumLayer":
            return _single_root(EinsumLayer(inputs=_normal_layer(2), out_channels=2)), 2
        if name == "LinsumLayer":
            return _single_root(LinsumLayer(inputs=_normal_layer(2), out_channels=2)), 2
        if name == "SignedSum":
            return SignedSum(inputs=Product(inputs=_normal_layer(2)), out_channels=1), 2
        if name == "SOCS":
            return SOCS([_single_root(_normal_layer(2))]), 2
        if name == "SumConv":
            return _single_root(SumConv(inputs=_normal_layer(4), out_channels=2, kernel_size=2)), 4
        if name == "ProdConv":
            return _single_root(ProdConv(inputs=_normal_layer(4), kernel_size_h=2, kernel_size_w=2)), 4
        if name == "Einet":
            leaf = _normal_layer(4, channels=2, repetitions=2)
            return Einet(leaf_modules=[leaf], num_sums=2, num_leaves=2, depth=1, num_repetitions=2), 4
        if name == "JointLogLikelihood":
            return JointLogLikelihood(_normal_layer(2, channels=1)), 2
        if name == "ImageWrapper":
            return ImageWrapper(_single_root(_normal_layer(4)), num_channel=1, height=2, width=2), 4
        if name == "SplitConsecutive":
            return SplitConsecutive(_normal_layer(4)), 4
    raise AssertionError(name)


# Class name and the part of the message that belongs to its branch of the pass.
UNSUPPORTED = {
    "EinsumLayer": "do not support modules of type",
    "LinsumLayer": "do not support modules of type",
    "SignedSum": "do not support modules of type",
    "SOCS": "do not support modules of type",
    "SumConv": "do not support modules of type",
    "ProdConv": "do not support modules of type",
    "Einet": "do not support modules of type",
    "JointLogLikelihood": "do not look into the wrapper module",
    "ImageWrapper": "do not look into the wrapper module",
    "SplitConsecutive": "only as the direct input of",
}


@pytest.mark.parametrize("name", list(UNSUPPORTED))
def test_unsupported_module_raises_with_its_class_name(name: str):
    model, num_columns = _build_unsupported(name)
    message = f"{UNSUPPORTED[name]}.*'{name}'|'{name}'.*{UNSUPPORTED[name]}"

    with pytest.raises(UnsupportedOperationError, match=message):
        membership_pvalues(model, _data(3, num_columns), _config())
    with pytest.raises(UnsupportedOperationError, match=message):
        MembershipCircuit(model, _config())


class _RenamedSum(Sum):
    """A subclass that keeps the log-likelihood of ``Sum``."""


class _OwnLikelihoodSum(Sum):
    """A subclass that connects its children in its own way."""

    def log_likelihood(self, data: Tensor, cache: Cache | None = None) -> Tensor:
        return super().log_likelihood(data, cache=cache) * 1.0


def _mixture_of(sum_class: type[Sum]) -> Sum:
    return sum_class(
        inputs=[_normal(0, 0.0, 1.0), _normal(0, 3.0, 0.5)],
        weights=torch.tensor([0.25, 0.75], dtype=torch.float64),
    )


def test_subclass_that_keeps_the_log_likelihood_is_supported():
    x = _data(5, 1)

    assert torch.equal(
        membership_pvalues(_mixture_of(_RenamedSum), x, _config()),
        membership_pvalues(_mixture_of(Sum), x, _config()),
    )


def test_subclass_that_overrides_the_log_likelihood_raises():
    with pytest.raises(UnsupportedOperationError, match="'_OwnLikelihoodSum'.*overrides"):
        membership_pvalues(_mixture_of(_OwnLikelihoodSum), _data(5, 1), _config())


# ---------------------------------------------------------------------------------------------------
# Arguments of the pass
# ---------------------------------------------------------------------------------------------------


def test_model_of_wrong_type_raises():
    with pytest.raises(InvalidTypeError, match="model must be"):
        membership_pvalues("model", _data(2, 2), _config())  # type: ignore[arg-type]


def test_config_of_wrong_type_raises():
    with pytest.raises(InvalidTypeError, match="config must be"):
        membership_pvalues(_mixture(), _data(2, 2), {"side": "both"})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "data",
    [
        [[0.0, 1.0]],
        IntervalEvidence(low=torch.zeros(1, 2), high=torch.ones(1, 2)),
        torch.zeros(1, 2, dtype=torch.bool),
        torch.zeros(1, 2, dtype=torch.complex128),
    ],
    ids=["list", "interval_evidence", "bool", "complex"],
)
def test_data_of_wrong_type_raises(data: object):
    with pytest.raises(InvalidTypeError, match="data must be"):
        membership_pvalues(_mixture(), data, _config())  # type: ignore[arg-type]


@pytest.mark.parametrize("shape", [(2,), (2, 2, 1)], ids=["one_dimension", "three_dimensions"])
def test_data_that_is_not_two_dimensional_raises(shape: tuple[int, ...]):
    with pytest.raises(ShapeError, match=r"shape \(N, D\)"):
        membership_pvalues(_mixture(), torch.zeros(shape, dtype=torch.float64), _config())


def test_data_with_too_few_columns_raises():
    with pytest.raises(ShapeError, match="1 columns.*at least 2"):
        membership_pvalues(_mixture(), _data(3, 1), _config())


@pytest.mark.parametrize("seed", [True, 1.5, "0"], ids=["bool", "float", "string"])
def test_seed_of_wrong_type_raises(seed: object):
    with pytest.raises(InvalidTypeError, match="seed must be"):
        membership_pvalues(_mixture(), _data(2, 2), _config(), seed=seed)  # type: ignore[arg-type]


def test_empty_batch_gives_empty_result():
    pvalues = membership_pvalues(_mixture(), torch.zeros((0, 2), dtype=torch.float64), _config())

    assert pvalues.shape == (0,)
    assert pvalues.dtype == torch.float64


@pytest.mark.parametrize("dtype", [torch.float32, torch.int64], ids=["float32", "int64"])
def test_data_of_another_real_dtype_is_cast_to_float64(dtype: torch.dtype):
    x = torch.tensor([[0.0, 1.0], [2.0, -3.0], [4.0, 0.0]], dtype=torch.float64)

    pvalues = membership_pvalues(_mixture(), x.to(dtype), _config())

    assert pvalues.dtype == torch.float64
    assert torch.equal(pvalues, membership_pvalues(_mixture(), x, _config()))


def test_data_that_requires_grad_gives_pvalues_without_gradients():
    x = _data(4, 2).requires_grad_(True)

    pvalues = membership_pvalues(_mixture(), x, _config())

    assert not pvalues.requires_grad
    assert torch.equal(pvalues, membership_pvalues(_mixture(), x.detach(), _config()))


def test_extra_data_columns_are_ignored():
    x = _data(4, 2)
    wide = torch.cat([x, torch.full((4, 3), NAN, dtype=torch.float64, device=x.device)], dim=1)

    assert torch.equal(
        membership_pvalues(_mixture(), wide, _config()), membership_pvalues(_mixture(), x, _config())
    )


# ---------------------------------------------------------------------------------------------------
# What the pass must leave alone
# ---------------------------------------------------------------------------------------------------


def _float32_rat_spn() -> RatSPN:
    """Build a small RAT-SPN whose parameters and buffers are all ``float32``."""
    generator = torch.Generator(device="cpu").manual_seed(17)
    device = torch.tensor(0.0).device
    with default_dtype(torch.float32):
        leaf = Normal(
            scope=Scope(list(range(6))),
            loc=torch.randn((6, 4, 2), generator=generator, device="cpu").to(device),
            scale=(torch.rand((6, 4, 2), generator=generator, device="cpu") + 0.5).to(device),
        )
        return RatSPN(
            leaf_modules=[leaf],
            n_root_nodes=2,
            n_region_nodes=2,
            num_repetitions=2,
            depth=2,
            outer_product=False,
        )


def test_float32_model_is_accepted_and_not_changed():
    model = _float32_rat_spn()
    model.train()
    before = _state(model)
    twin = copy.deepcopy(model).double()
    x = (3.0 * _data(8, 6)).to(torch.float32)
    x[0, 3] = NAN
    config = MembershipTestConfig(sum_rule=ArithmeticMeanK(), product_rule=Fisher())

    with torch.enable_grad():
        pvalues = membership_pvalues(model, x, config)
        grad_enabled_after = torch.is_grad_enabled()

    assert pvalues.dtype == torch.float64
    assert not pvalues.requires_grad
    assert grad_enabled_after
    assert model.training
    assert torch.get_default_dtype() == torch.float32
    after = model.state_dict()
    assert all(
        after[name].dtype == value.dtype and torch.equal(after[name], value) for name, value in before.items()
    )
    assert all(value.dtype != torch.float64 for value in after.values())
    assert all(parameter.grad is None for parameter in model.parameters())
    # Values that are clipped to 1 could not show a difference to the float64 twin.
    assert int(((pvalues > 0) & (pvalues < 1)).sum()) >= 6
    # The leaves compute their scale in float32, so the twin agrees up to float32 accuracy only.
    assert_pvalues_close(pvalues, membership_pvalues(twin, x, config), rtol=1e-4)


def test_weights_of_a_float32_sum_are_normalized_in_float64():
    # Every child gives the left p-value x, so AM-k gives K * x * (sum of the weights). The weights of
    # a float32 module sum to one only up to float32 rounding, unless the pass normalizes them itself.
    num_children = 7
    generator = torch.Generator(device="cpu").manual_seed(23)
    logits = torch.randn((1, num_children, 1, 1), generator=generator, dtype=torch.float32, device="cpu")
    leaves = [_uniform(0) for _ in range(num_children)]
    root = Sum(inputs=leaves, weights=torch.softmax(logits, dim=1).to(leaves[0].device))
    config = MembershipTestConfig(sum_rule=ArithmeticMeanK(), product_rule=Bonferroni(), side="left")
    x = torch.tensor([[0.01], [0.1], [0.137]], dtype=torch.float64)

    assert root.logits.dtype == torch.float32
    assert float(root.weights.double().sum()) != 1.0
    assert_pvalues_close(membership_pvalues(root, x, config), num_children * x[:, 0], rtol=1e-14)


def test_result_does_not_depend_on_the_default_device():
    # A tensor that the pass creates without an explicit device lands on the default device. With the
    # default set to "meta", combining it with CPU operands raises.
    rate = torch.tensor([[2.0, 4.0], [5.0, 1.0], [3.0, 3.5], [0.5, 7.0]], dtype=torch.float64, device="cpu")
    leaf = Poisson(scope=Scope([0, 1, 2, 3]), rate=rate.unsqueeze(-1))  # (features, channels, repetitions)
    with default_dtype(torch.float64):
        model = Sum(inputs=Product(inputs=leaf), weights=torch.tensor([0.5, 0.5], device="cpu")).to("cpu")
    x = torch.tensor([[1.0, 4.0, 2.0, 0.0], [NAN, 9.0, 3.0, NAN]], dtype=torch.float64, device="cpu")
    configs = [
        MembershipTestConfig(sum_rule=sum_rule, product_rule=product_rule, discrete_mode=mode)
        for sum_rule, product_rule in ((ArithmeticMeanK(), HarmonicMean()), (ArithmeticMeanK(), Fisher()))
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
        assert got.device.type == "cpu"
        assert torch.equal(got, want.cpu())


# ---------------------------------------------------------------------------------------------------
# Random numbers of the randomized mode
# ---------------------------------------------------------------------------------------------------


def _poisson_product() -> Module:
    return Product(
        inputs=Poisson(
            scope=Scope([0, 1, 2]), rate=torch.tensor([[[2.0]], [[5.0]], [[0.7]]], dtype=torch.float64)
        )
    )


def _counts() -> Tensor:
    return torch.tensor(
        [[1.0, 4.0, 0.0], [3.0, 6.0, 1.0], [0.0, 9.0, 2.0], [2.0, 5.0, 0.0]], dtype=torch.float64
    )


def test_randomized_mode_is_reproducible_with_a_seed():
    model, config, x = _poisson_product(), _config(discrete_mode="randomized"), _counts()

    first = membership_pvalues(model, x, config, seed=7)

    assert torch.equal(first, membership_pvalues(model, x, config, seed=7))
    assert not torch.equal(first, membership_pvalues(model, x, config, seed=8))
    assert torch.equal(first, MembershipCircuit(model, config)(x, seed=7))


def test_randomized_mode_without_seed_uses_the_global_generator():
    model, config, x = _poisson_product(), _config(discrete_mode="randomized"), _counts()

    torch.manual_seed(21)
    first = membership_pvalues(model, x, config)
    second = membership_pvalues(model, x, config)
    torch.manual_seed(21)
    repeated = membership_pvalues(model, x, config)

    assert torch.equal(first, repeated)
    assert not torch.equal(first, second)


def test_randomized_mode_draws_one_number_per_row_and_column():
    # The documented table: one uniform number per row and data column from a seeded CPU generator.
    # With side="left" a Poisson leaf gives P(X < x) + (1 - u) * P(X = x).
    rate = torch.tensor([2.0, 5.0, 0.7], dtype=torch.float64, device="cpu")
    x = _counts()
    config = MembershipTestConfig(
        sum_rule=ArithmeticMeanK(), product_rule=Bonferroni(), side="left", discrete_mode="randomized"
    )
    uniforms = torch.rand(
        tuple(x.shape),
        generator=torch.Generator(device="cpu").manual_seed(4),
        dtype=torch.float64,
        device="cpu",
    )
    poisson = torch.distributions.Poisson(rate)
    below = torch.stack(
        [poisson.log_prob(torch.full_like(rate, float(k))).exp() for k in range(10)]
    )  # (10, 3)
    cdf_below = torch.stack(
        [below[: int(count)].sum(0)[column] for row in x.cpu() for column, count in enumerate(row)]
    ).reshape(x.shape)
    atom = poisson.log_prob(x.cpu()).exp()
    leaf_p = cdf_below + (1.0 - uniforms) * atom
    expected = (3.0 * leaf_p.min(dim=1).values).clamp(max=1.0)

    assert_pvalues_close(membership_pvalues(_poisson_product(), x, config, seed=4), expected, rtol=1e-12)


@pytest.mark.parametrize("mode", ["exact", "midp"])
def test_seed_is_ignored_outside_the_randomized_mode(mode: str):
    model, config, x = _poisson_product(), _config(discrete_mode=mode), _counts()
    torch.manual_seed(2)
    state = torch.get_rng_state()

    with_seed = membership_pvalues(model, x, config, seed=1)

    assert torch.equal(with_seed, membership_pvalues(model, x, config, seed=2))
    assert torch.equal(with_seed, membership_pvalues(model, x, config))
    assert torch.equal(torch.get_rng_state(), state)


# ---------------------------------------------------------------------------------------------------
# Weights, shared modules and failures inside the pass
# ---------------------------------------------------------------------------------------------------


def _counting(counter: list[int]) -> Callable[[Tensor, SumNodeContext], tuple[Tensor, Tensor]]:
    def coefficients(weights: Tensor, context: SumNodeContext) -> tuple[Tensor, Tensor]:
        counter.append(context.num_children)
        return am_k_coefficients(weights, context)

    return coefficients


def test_shared_module_is_evaluated_once_per_call():
    shared = Sum(inputs=[_uniform(0), _uniform(0)], weights=torch.tensor([0.5, 0.5], dtype=torch.float64))
    root = Sum(
        inputs=[Product(inputs=[shared, _uniform(1)]), Product(inputs=[shared, _uniform(1)])],
        weights=torch.tensor([0.2, 0.8], dtype=torch.float64),
    )
    calls: list[int] = []
    config = MembershipTestConfig(
        sum_rule=WeightedArithmeticMean(_counting(calls), name="counting"),
        product_rule=Bonferroni(),
        side="left",
    )
    x = torch.tensor([[0.1, 0.2], [0.03, 0.9]], dtype=torch.float64)

    first = membership_pvalues(root, x, config)
    calls_of_first = len(calls)
    second = membership_pvalues(root, x * 0.5, config)

    # Two sum modules, one call each and per pass, whatever the number of rows and of parents.
    assert calls_of_first == 2
    assert len(calls) == 4
    # shared: 2 * (0.5 x0 + 0.5 x0) = 2 x0, clipped; products: min(1, 2 * min(...)); root as shared.
    assert_pvalues_close(first, torch.tensor([0.8, 0.24], dtype=torch.float64), rtol=1e-12)
    # No value of the first call is reused for other data.
    assert_pvalues_close(second, torch.tensor([0.4, 0.12], dtype=torch.float64), rtol=1e-12)


def test_child_with_weight_zero_counts_in_the_number_of_children():
    root = Sum(
        inputs=[_uniform(0), _uniform(0), _uniform(0)],
        weights=torch.tensor([1 / 3, 1 / 3, 1 / 3], dtype=torch.float64),
    )
    with torch.no_grad():
        root.logits[:, 2] = -float("inf")
    config = MembershipTestConfig(sum_rule=ArithmeticMeanK(), product_rule=Bonferroni(), side="left")
    x = torch.tensor([[0.1], [0.25]], dtype=torch.float64)

    # K = 3 although one weight is zero: 3 * (0.5 x + 0.5 x + 0 x).
    assert_pvalues_close(membership_pvalues(root, x, config), 3.0 * x[:, 0], rtol=1e-12)


def test_weights_that_are_not_finite_raise():
    root = _mixture()
    with torch.no_grad():
        root.logits[:, 0] = NAN

    with pytest.raises(InvalidWeightsError, match="weights are not finite"):
        membership_pvalues(root, _data(3, 2), _config())


def test_nan_from_unchecked_coefficients_raises():
    def broken(weights: Tensor, context: SumNodeContext) -> tuple[Tensor, Tensor]:
        return weights, torch.full_like(weights[..., 0], NAN)

    config = MembershipTestConfig(
        sum_rule=WeightedArithmeticMean(broken, name="broken", check_validity=False),
        product_rule=Bonferroni(),
    )

    with pytest.raises(InvalidParameterError, match="NaN"):
        membership_pvalues(_mixture(), _data(3, 2), config)


def test_sum_rule_receives_the_module_and_its_scope():
    contexts: list[SumNodeContext] = []

    def recording(weights: Tensor, context: SumNodeContext) -> tuple[Tensor, Tensor]:
        contexts.append(context)
        return am_k_coefficients(weights, context)

    root = _mixture()
    config = MembershipTestConfig(
        sum_rule=WeightedArithmeticMean(recording, name="recording"), product_rule=Bonferroni()
    )

    membership_pvalues(root, _data(2, 2), config)

    assert len(contexts) == 1
    assert contexts[0].module is root
    assert contexts[0].num_children == 2
    assert list(contexts[0].scope.query) == [0, 1]


# --------------------------------------------------------------------------------------------------
# Nesting depth
# --------------------------------------------------------------------------------------------------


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


def _product_chain(depth: int, list_of_inputs: bool) -> Module:
    """Chain of ``depth`` nested products over standard Normal leaves.

    With ``list_of_inputs`` every product has the previous one and a new leaf as inputs, which the
    core holds in a ``Cat`` module. Otherwise the previous product is its only input.
    """
    chain: Module = _normal(0, 0.0, 1.0)
    for level in range(1, depth + 1):
        chain = Product(inputs=[chain, _normal(level, 0.0, 1.0)] if list_of_inputs else chain)
    return chain


@pytest.mark.parametrize("list_of_inputs", [False, True], ids=["single_input", "list_of_inputs"])
def test_pass_needs_no_more_stack_per_module_than_log_likelihood(list_of_inputs: bool):
    # The pass recurses over the modules as log_likelihood does. With more Python frames per module
    # than the core it raises a RecursionError on a nested circuit that the core still evaluates.
    # The frames are counted on short chains, so that the test itself never comes near that limit.
    # Before Python 3.12 a list comprehension is a call of its own: a branch of the pass that
    # evaluates a list of inputs in one needs a frame more there than the loop of the core.
    config = _config()
    short, long = 10, 30

    def frames_per_product(evaluate: Callable[[Module, Tensor], Tensor]) -> float:
        deepest = {}
        for depth in (short, short, long):  # The first call imports modules: it is measured again.
            model = _product_chain(depth, list_of_inputs)
            data = torch.full((1, max(model.scope.query) + 1), 0.5, dtype=torch.float64)
            deepest[depth] = _deepest_call(lambda: evaluate(model, data))
        return (deepest[long] - deepest[short]) / (long - short)

    core = frames_per_product(lambda model, data: model.log_likelihood(data))
    membership_pass = frames_per_product(lambda model, data: membership_pvalues(model, data, config))

    message = f"Python frames per nested Product: {membership_pass:g} in the pass, {core:g} in log_likelihood"
    assert membership_pass <= core, message


# ---------------------------------------------------------------------------------------------------
# Arguments that the wrapper passes on
# ---------------------------------------------------------------------------------------------------


def _separated_mixture() -> Sum:
    """Build a mixture of two products whose components lie far apart in both variables."""
    return Sum(
        inputs=[
            Product(inputs=[_normal(0, -5.0, 0.1), _normal(1, -5.0, 0.1)]),
            Product(inputs=[_normal(0, 5.0, 0.1), _normal(1, 5.0, 0.1)]),
        ],
        weights=torch.tensor([0.5, 0.5], dtype=torch.float64),
    )


def test_sample_with_evidence_uses_the_evidence():
    model = _separated_mixture()
    wrapper = MembershipCircuit(model, _config())
    evidence = torch.full((200, 2), NAN, dtype=torch.float64)
    evidence[:, 0] = 5.0

    torch.manual_seed(3)
    from_wrapper = wrapper.sample_with_evidence(evidence.clone())
    torch.manual_seed(3)
    from_model = model.sample_with_evidence(evidence.clone())

    assert torch.equal(from_wrapper, from_model)
    # The value 5 of variable 0 belongs to the second component, whose variable 1 is near 5.
    assert bool((from_wrapper[:, 1] > 0).all())


def test_sample_returns_the_leaf_parameters_on_request():
    model = _separated_mixture()
    wrapper = MembershipCircuit(model, _config())

    torch.manual_seed(4)
    result = wrapper.sample(num_samples=5, return_leaf_params=True)
    torch.manual_seed(4)
    expected = model.sample(num_samples=5, return_leaf_params=True)

    assert isinstance(result, tuple) and isinstance(expected, tuple)
    assert torch.equal(result[0], expected[0])
    assert len(result[1]) == len(expected[1]) > 0


def _em_result(wrap: bool, bias_correction: bool) -> dict[str, Tensor]:
    """Return the parameters of the separated mixture after one EM step on fixed data."""
    model = _separated_mixture()
    generator = torch.Generator(device="cpu").manual_seed(0)
    data = (torch.randn((12, 2), generator=generator, dtype=torch.float64, device="cpu") * 3.0).to(
        model.device
    )
    trained = MembershipCircuit(model, _config()) if wrap else model
    expectation_maximization(trained, data, max_steps=1, bias_correction=bias_correction)
    return _state(model)


@pytest.mark.parametrize("bias_correction", [True, False])
def test_expectation_maximization_passes_the_bias_correction_on(bias_correction: bool):
    wrapped = _em_result(wrap=True, bias_correction=bias_correction)
    plain = _em_result(wrap=False, bias_correction=bias_correction)

    for name, value in plain.items():
        torch.testing.assert_close(wrapped[name], value, rtol=1e-12, atol=0.0)
    # The two settings give different parameters on this data, so the comparison sees the argument.
    other = _em_result(wrap=False, bias_correction=not bias_correction)
    assert any(not torch.equal(plain[name], other[name]) for name in plain)


def test_marginalize_passes_prune_on():
    model = Product(inputs=[_normal(0, 0.0, 1.0), _normal(1, 1.0, 2.0)])
    wrapper = MembershipCircuit(model, _config())

    pruned = wrapper.marginalize([1], prune=True)
    kept = wrapper.marginalize([1], prune=False)

    assert pruned is not None and kept is not None
    assert type(pruned.module) is type(model.marginalize([1], prune=True))
    assert type(kept.module) is type(model.marginalize([1], prune=False))
    assert type(pruned.module) is not type(kept.module)


def test_marginalize_keeps_the_choice_not_to_validate():
    unvalidated = MembershipCircuit(_two_roots(), _config(), validate=False)

    marginal = unvalidated.marginalize([1])

    # The marginal circuit still has two roots: the error comes at the first use, as for the wrapper.
    assert isinstance(marginal, MembershipCircuit)
    with pytest.raises(ShapeError, match="single root node"):
        marginal(_data(3, 1))


def test_marginalize_validates_the_marginal_of_a_validated_wrapper():
    class _NanFromTwoChildren(ProductCombination):
        """Product rule that works for three observed children and gives NaN for two."""

        name = "nan_from_two"

        def combine(self, p, *, weights=None, observed=None, context=None):
            return torch.where(torch.tensor(p.shape[-1] == 2), NAN, p.amax(-1))

    model = Product(inputs=[_normal(0, 0.0, 1.0), _normal(1, 1.0, 2.0), _normal(2, 0.0, 1.0)])
    wrapper = MembershipCircuit(
        model, MembershipTestConfig(sum_rule=ArithmeticMeanK(), product_rule=_NanFromTwoChildren())
    )

    with pytest.raises(InvalidParameterError, match="NaN"):
        wrapper.marginalize([2])


# ---------------------------------------------------------------------------------------------------
# The probe rows of the validation
# ---------------------------------------------------------------------------------------------------


class _NanForSeveralChildren(ProductCombination):
    """A broken product rule: NaN as soon as a node has two observed children."""

    name = "nan_for_several"

    def combine(self, p, *, weights=None, observed=None, context=None):
        observed = torch.ones_like(p, dtype=torch.bool) if observed is None else observed.expand(p.shape)
        single = torch.where(observed, p, 0.0).sum(-1)
        return torch.where(observed.sum(-1) >= 2, NAN, single)


def test_validation_evaluates_a_complete_row():
    # In the rows with one observed variable every product node has one observed child at most.
    config = MembershipTestConfig(sum_rule=ArithmeticMeanK(), product_rule=_NanForSeveralChildren())
    model = Product(inputs=[_normal(0, 0.0, 1.0), _normal(1, 1.0, 2.0)])

    with pytest.raises(InvalidParameterError, match="NaN"):
        MembershipCircuit(model, config)


def _non_smooth_sum_over_the_last_variables() -> Module:
    """Build a product over six variables whose last two meet in a sum with children of different scopes."""

    def pair(order: list[int]) -> Normal:
        return Normal(
            scope=Scope(order),
            loc=torch.zeros(2, 1, 1, dtype=torch.float64),
            scale=torch.ones(2, 1, 1, dtype=torch.float64),
        )

    weights = torch.tensor([0.4, 0.6], dtype=torch.float64).reshape(1, 2, 1, 1).repeat(2, 1, 1, 1)
    mixed = Sum(inputs=[pair([4, 5]), pair([5, 4])], weights=weights)
    return Product(
        inputs=[_normal(0, 0.0, 1.0), _normal(1, 0.0, 1.0), _normal(2, 0.0, 1.0), _normal(3, 0.0, 1.0), mixed]
    )


@pytest.mark.parametrize("values_per_pass", [1, 42, 2**22], ids=["one_row", "two_rows", "one_pass"])
def test_validation_in_several_passes_reaches_every_variable(values_per_pass: int, monkeypatch):
    # Only the probe rows of the variables 4 and 5 show the defect. With a small budget they lie in a
    # later pass than the rows of the first variables.
    monkeypatch.setattr("spflow.zoo.mc.membership_circuit._PROBE_VALUES", values_per_pass)

    with pytest.raises(StructureError, match="smooth"):
        MembershipCircuit(_non_smooth_sum_over_the_last_variables(), _config())


@pytest.mark.parametrize(
    "rows_per_pass, expected",
    [(1, [1, 1, 1, 1, 1, 1, 1]), (2, [1, 2, 2, 2]), (4, [1, 4, 2]), (6, [1, 6]), (100, [1, 6])],
)
def test_validation_splits_the_probe_rows_by_the_budget(rows_per_pass: int, expected: list[int], monkeypatch):
    model = _rat_spn(n_root_nodes=1)
    values_per_row = sum(
        math.prod(module.out_shape) for module in model.modules() if isinstance(module, Module)
    )
    probes: list[Tensor] = []

    def recording(module, data, config, *, seed=None):
        probes.append(data.clone())
        return membership_pvalues(module, data, config, seed=seed)

    monkeypatch.setattr("spflow.zoo.mc.membership_circuit.membership_pvalues", recording)
    monkeypatch.setattr("spflow.zoo.mc.membership_circuit._PROBE_VALUES", rows_per_pass * values_per_row)

    MembershipCircuit(model, _config())

    assert [probe.shape[0] for probe in probes] == expected
    observed = ~torch.isnan(torch.cat(probes))
    # The complete row comes first, then one row per variable in which only that variable is observed.
    assert bool(observed[0].all())
    assert torch.equal(observed[1:], torch.eye(6, dtype=torch.bool, device=observed.device))


def test_validation_in_several_passes_accepts_a_valid_circuit(monkeypatch):
    monkeypatch.setattr("spflow.zoo.mc.membership_circuit._PROBE_VALUES", 1)
    model = _rat_spn(n_root_nodes=1)

    wrapper = MembershipCircuit(model, _config())

    assert wrapper(_data(4, 6)).shape == (4,)


# ---------------------------------------------------------------------------------------------------
# Subclasses of every supported module type
# ---------------------------------------------------------------------------------------------------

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


@pytest.mark.parametrize(("cls", "name"), GUARDED_CLASSES, ids=[cls.__name__ for cls, _ in GUARDED_CLASSES])
def test_subclass_of_every_supported_type_that_overrides_the_log_likelihood_raises(cls: type, name: str):
    zoo = zoo_model(name)
    config = MembershipTestConfig(sum_rule=ArithmeticMeanK(), product_rule=Fisher())
    module = next(module for module in zoo.model.modules() if type(module) is cls)

    def log_likelihood(self, data, cache=None):
        return cls.log_likelihood(self, data, cache=cache)

    own = type(f"Own{cls.__name__}", (cls,), {"log_likelihood": log_likelihood})
    assert bool(torch.isfinite(membership_pvalues(zoo.model, zoo.rows, config)).all())
    module.__class__ = own
    try:
        with pytest.raises(UnsupportedOperationError, match=f"'Own{cls.__name__}'.*overrides"):
            membership_pvalues(zoo.model, zoo.rows, config)
    finally:
        # The models of the zoo are reused by other tests.
        module.__class__ = cls


# ---------------------------------------------------------------------------------------------------
# Inputs of the product layers that do not fit together
# ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("split_class", [SplitConsecutive, SplitInterleaved])
def test_split_into_parts_of_unequal_size_raises(split_class: type):
    model = _single_root(ElementwiseProduct(split_class(_normal_layer(4), num_splits=3)))

    with pytest.raises(ShapeError, match="4 features cannot be split into 3 parts of equal size"):
        membership_pvalues(model, _data(3, 4), _config())


def test_elementwise_product_of_inputs_with_different_numbers_of_features_raises():
    def layer(variables: list[int]) -> Normal:
        shape = (len(variables), 2, 1)
        return Normal(
            scope=Scope(variables),
            loc=torch.zeros(shape, dtype=torch.float64),
            scale=torch.ones(shape, dtype=torch.float64),
        )

    model = _single_root(ElementwiseProduct([layer([0, 1]), layer([2])]))

    with pytest.raises(ShapeError, match="the inputs must have the same number of features"):
        membership_pvalues(model, _data(3, 3), _config())


@pytest.mark.parametrize("sum_rule", [ArithmeticMeanK(), MaxP()], ids=["AMean_K", "maxP"])
def test_sum_whose_weights_have_another_number_of_repetitions_than_its_input_raises(sum_rule: SumCombination):
    # The constructor accepts weights for three repetitions over an input with two.
    with default_dtype(torch.float64):
        model = Product(
            inputs=Sum(inputs=_normal_layer(2, channels=3, repetitions=2), out_channels=1, num_repetitions=3)
        )
    config = MembershipTestConfig(sum_rule=sum_rule, product_rule=Bonferroni())

    with pytest.raises(ShapeError, match="Sum with scope.*do not fit the weights"):
        membership_pvalues(model, _data(3, 2), config)


def test_root_shape_error_names_the_module_for_the_repetitions():
    with default_dtype(torch.float64):
        leaves = _normal_layer(2, channels=3, repetitions=2)
        model = Sum(inputs=Product(inputs=leaves), out_channels=1, num_repetitions=2)

    with pytest.raises(ShapeError, match="single root node.*RepetitionMixingLayer over the repetitions"):
        membership_pvalues(model, _data(3, 2), _config())


# ---------------------------------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [np.int64(7), np.uint8(7)], ids=["int64", "uint8"])
def test_numpy_integer_seed_equals_the_python_integer(seed: object):
    config = _config(discrete_mode="randomized")

    from_numpy = membership_pvalues(_poisson_product(), _counts(), config, seed=seed)  # type: ignore[arg-type]

    assert torch.equal(from_numpy, membership_pvalues(_poisson_product(), _counts(), config, seed=7))


@pytest.mark.parametrize("mode", ["exact", "randomized"])
@pytest.mark.parametrize("seed", [2**64, -(2**63) - 1], ids=["too_large", "too_small"])
def test_seed_outside_the_range_of_a_generator_raises(seed: int, mode: str):
    with pytest.raises(InvalidParameterError, match="seed must lie in"):
        membership_pvalues(_poisson_product(), _counts(), _config(discrete_mode=mode), seed=seed)


@pytest.mark.parametrize("seed", [2**64 - 1, -(2**63)], ids=["largest", "smallest"])
def test_seed_at_the_end_of_the_range_is_accepted(seed: int):
    pvalues = membership_pvalues(
        _poisson_product(), _counts(), _config(discrete_mode="randomized"), seed=seed
    )

    assert bool(torch.isfinite(pvalues).all())


def test_numpy_bool_seed_raises():
    with pytest.raises(InvalidTypeError, match="seed must be"):
        membership_pvalues(_mixture(), _data(2, 2), _config(), seed=np.bool_(True))  # type: ignore[arg-type]


# ---------------------------------------------------------------------------------------------------
# User-defined rules
# ---------------------------------------------------------------------------------------------------


class _ChangedSumRule(SumCombination):
    """The arithmetic mean with a change applied to its result."""

    name = "changed_sum"

    def __init__(self, change: Callable[[Tensor], object]) -> None:
        self.change = change

    def combine(self, p, *, weights=None, observed=None, context=None):
        return self.change(ArithmeticMeanK().combine(p, weights=weights, observed=observed, context=context))


class _ChangedProductRule(ProductCombination):
    """Bonferroni's rule with a change applied to its result."""

    name = "changed_product"

    def __init__(self, change: Callable[[Tensor], object]) -> None:
        self.change = change

    def combine(self, p, *, weights=None, observed=None, context=None):
        return self.change(Bonferroni().combine(p, observed=observed))


# (change of the result, exception, part of the message)
BROKEN_RESULTS = [
    pytest.param(lambda result: result.float(), InvalidTypeError, "must return float64", id="float32"),
    pytest.param(lambda result: result.tolist(), InvalidTypeError, "must return a torch.Tensor", id="list"),
    pytest.param(
        lambda result: result.unsqueeze(-1),
        ShapeError,
        "must return one p-value per node",
        id="children_axis_kept",
    ),
    # A scalar would broadcast against the nodes: every row would get the same p-value.
    pytest.param(lambda result: result.mean(), ShapeError, "must return one p-value per node", id="scalar"),
]


@pytest.mark.parametrize("change, error, message", BROKEN_RESULTS)
def test_sum_rule_with_a_result_of_wrong_type_or_shape_raises(change, error: type, message: str):
    config = MembershipTestConfig(sum_rule=_ChangedSumRule(change), product_rule=Bonferroni())

    with pytest.raises(error, match=f"_ChangedSumRule {message}"):
        membership_pvalues(_mixture(), _data(3, 2), config)


@pytest.mark.parametrize("change, error, message", BROKEN_RESULTS)
def test_product_rule_with_a_result_of_wrong_type_or_shape_raises(change, error: type, message: str):
    config = MembershipTestConfig(sum_rule=ArithmeticMeanK(), product_rule=_ChangedProductRule(change))

    with pytest.raises(error, match=f"_ChangedProductRule {message}"):
        membership_pvalues(_mixture(), _data(3, 2), config)


def test_user_defined_rules_that_keep_the_contract_give_the_result_of_the_built_in_rules():
    def unchanged(result: Tensor) -> Tensor:
        return result

    config = MembershipTestConfig(
        sum_rule=_ChangedSumRule(unchanged), product_rule=_ChangedProductRule(unchanged)
    )
    x = _data(6, 2)
    x[4, 1] = NAN
    x[5] = NAN

    assert torch.equal(
        membership_pvalues(_mixture(), x, config), membership_pvalues(_mixture(), x, _config())
    )


class _MaxWithoutWeights(SumCombination):
    """Sum rule that ignores the weights: its result has the shape of ``p`` without the children axis."""

    name = "max_without_weights"

    def combine(self, p, *, weights=None, observed=None, context=None):
        return p.amax(-1)


def test_sum_rule_may_return_its_input_without_the_children_axis():
    # The inner Sum has four output channels: the result of the rule has one channel and is broadcast.
    with default_dtype(torch.float64):
        inner = Sum(inputs=_normal_layer(2, channels=3), out_channels=4)
        model = Sum(inputs=Product(inputs=inner), out_channels=1)
    x = _data(5, 2)
    own = MembershipTestConfig(sum_rule=_MaxWithoutWeights(), product_rule=Bonferroni())
    built_in = MembershipTestConfig(sum_rule=MaxP(), product_rule=Bonferroni())

    assert torch.equal(membership_pvalues(model, x, own), membership_pvalues(model, x, built_in))


def test_sum_rule_receives_the_mask_of_the_observed_children():
    masks: list[Tensor | None] = []

    class _Recording(SumCombination):
        name = "recording"

        def combine(self, p, *, weights=None, observed=None, context=None):
            masks.append(observed)
            return ArithmeticMeanK().combine(p, weights=weights, observed=observed, context=context)

    x = _data(3, 2)
    x[1] = NAN

    membership_pvalues(_mixture(), x, MembershipTestConfig(sum_rule=_Recording(), product_rule=Bonferroni()))

    assert len(masks) == 1
    mask = masks[0]
    assert mask is not None and mask.dtype == torch.bool
    # Rows 0 and 2 are observed for both children of the root, row 1 for none.
    assert mask.reshape(3, 2).tolist() == [[True, True], [False, False], [True, True]]


# ---------------------------------------------------------------------------------------------------
# Names of the package
# ---------------------------------------------------------------------------------------------------

# name -> submodule that defines it
EXPORTS = {
    "MembershipCircuit": "membership_circuit",
    "MembershipTestConfig": "config",
    "membership_pvalues": "inference",
    "PValueCombination": "combination",
    "SumCombination": "combination",
    "ProductCombination": "combination",
    "MaxP": "combination",
    "WeightedArithmeticMean": "combination",
    "ArithmeticMeanK": "combination",
    "ArithmeticMeanSqrtW": "combination",
    "am_k_coefficients": "combination",
    "am_sqrtw_coefficients": "combination",
    "SumNodeContext": "combination",
    "Fisher": "combination",
    "Bonferroni": "combination",
    "Simes": "combination",
    "HarmonicMean": "combination",
    "HarmonicMeanStar": "combination",
    "GridHarmonic": "combination",
    "leaf_pvalues": "leaves",
    "binomial_gof": "gof",
    "ks_gof": "gof",
    "gof_report": "gof",
}


def test_package_exports_the_documented_names():
    import spflow.zoo.mc as package

    assert list(package.__all__) == list(EXPORTS)


@pytest.mark.parametrize("name", list(EXPORTS))
def test_exported_name_is_the_object_of_its_submodule(name: str):
    import importlib

    import spflow.zoo.mc as package

    submodule = importlib.import_module(f"spflow.zoo.mc.{EXPORTS[name]}")

    assert getattr(package, name) is getattr(submodule, name)


def test_star_import_gives_every_exported_name():
    namespace: dict[str, object] = {}

    exec("from spflow.zoo.mc import *", namespace)

    assert set(EXPORTS) <= set(namespace)
