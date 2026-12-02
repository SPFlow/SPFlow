"""Contract tests for ``LeafModule.instantiate_for_scope``.

Structure learners use leaves as templates and instantiate them on scope partitions, so the
template's fixed configuration must survive while learnable parameters are re-initialized.
"""

from itertools import product

import pytest
import torch

from spflow.exceptions import InvalidParameterError
from spflow.meta import Scope
from spflow.modules import leaves
from spflow.modules.leaves.binomial import BinomialDifferentiableSamplingMethod
from tests.modules.leaves.leaf_contract_data import LEAF_CLS_VALUES
from tests.utils.leaves import make_leaf

pytestmark = pytest.mark.contract

TEMPLATE_FEATURES = 4
# Unsorted on purpose: per-feature configuration must follow the scope order, not the template order.
SUB_SCOPE = Scope([3, 1])
SUB_SCOPE_INDICES = [3, 1]


@pytest.mark.parametrize(
    "leaf_cls, out_channels, num_reps",
    list(product(LEAF_CLS_VALUES, [1, 3], [1, 2])),
)
def test_instantiate_for_scope_preserves_configuration(leaf_cls, out_channels: int, num_reps: int):
    template = make_leaf(
        leaf_cls, out_channels=out_channels, out_features=TEMPLATE_FEATURES, num_repetitions=num_reps
    )

    leaf = template.instantiate_for_scope(SUB_SCOPE)

    assert type(leaf) is type(template)
    assert tuple(leaf.scope.query) == tuple(SUB_SCOPE.query)
    assert tuple(leaf.out_shape) == (len(SUB_SCOPE.query), out_channels, num_reps)
    assert leaf._validate_args == template._validate_args

    # Buffers hold fixed configuration (e.g. total_count, bounds); per-feature ones follow the sub-scope.
    template_buffers = dict(template.named_buffers())
    leaf_buffers = dict(leaf.named_buffers())
    assert leaf_buffers.keys() == template_buffers.keys()
    for name, template_buffer in template_buffers.items():
        if template_buffer.dim() > 0 and template_buffer.shape[0] == TEMPLATE_FEATURES:
            expected = template_buffer[SUB_SCOPE_INDICES]
        else:
            expected = template_buffer
        torch.testing.assert_close(leaf_buffers[name], expected, msg=f"buffer '{name}' differs")


@pytest.mark.parametrize("leaf_cls", LEAF_CLS_VALUES)
def test_instantiate_for_scope_rejects_invalid_scopes(leaf_cls):
    template = make_leaf(leaf_cls, out_channels=1, out_features=TEMPLATE_FEATURES)

    with pytest.raises(InvalidParameterError, match="not a subset"):
        template.instantiate_for_scope(Scope([1, TEMPLATE_FEATURES]))
    with pytest.raises(InvalidParameterError, match="empty scope"):
        template.instantiate_for_scope(Scope([]))


def test_instantiate_for_scope_keeps_categorical_k():
    template = leaves.Categorical(scope=Scope([0, 1, 2]), out_channels=2, K=7)

    leaf = template.instantiate_for_scope(Scope([2]))

    assert leaf.K == 7
    assert leaf.probs.shape[-1] == 7


def test_instantiate_for_scope_slices_per_feature_binomial_total_count():
    total_count = torch.tensor([3.0, 5.0, 7.0]).view(3, 1, 1)
    template = leaves.Binomial(
        scope=Scope([0, 1, 2]),
        out_channels=2,
        total_count=total_count,
        differentiable_sampling_method=BinomialDifferentiableSamplingMethod.SIMPLE,
    )

    leaf = template.instantiate_for_scope(Scope([2, 0]))

    assert leaf.total_count[:, :, 0].tolist() == [[7.0, 7.0], [3.0, 3.0]]
    assert leaf.differentiable_sampling_method == BinomialDifferentiableSamplingMethod.SIMPLE


def test_instantiate_for_scope_keeps_uniform_support_outside():
    shape = (3, 1, 1)
    template = leaves.Uniform(
        scope=Scope([0, 1, 2]),
        low=torch.tensor([-1.0, 0.0, 1.0]).view(shape),
        high=torch.tensor([2.0, 3.0, 4.0]).view(shape),
        support_outside=False,
    )

    leaf = template.instantiate_for_scope(Scope([1]))

    assert not bool(leaf._support_outside)
    assert leaf.low.flatten().tolist() == [0.0]
    assert leaf.high.flatten().tolist() == [3.0]


def test_instantiate_for_scope_keeps_validate_args():
    template = leaves.Normal(scope=Scope([0, 1]), validate_args=False)

    leaf = template.instantiate_for_scope(Scope([1]))

    assert leaf._validate_args is False


def test_instantiate_for_scope_keeps_histogram_configuration():
    bin_edges = torch.tensor([0.0, 0.5, 2.0, 4.0])
    template = leaves.Histogram(scope=Scope([5]), bin_edges=bin_edges, out_channels=2, min_prob=1e-6)

    leaf = template.instantiate_for_scope(Scope([5]))

    torch.testing.assert_close(leaf.bin_edges, bin_edges)
    assert leaf._min_prob == 1e-6
    assert leaf.out_shape.channels == 2


def test_instantiate_for_scope_keeps_cltree_configuration():
    template = leaves.CLTree(scope=Scope([0, 1, 2]), out_channels=2, K=4, alpha=0.5)

    leaf = template.instantiate_for_scope(Scope([0, 2]))

    assert leaf.K == 4
    assert leaf.alpha == 0.5
    assert tuple(leaf.scope.query) == (0, 2)


def test_instantiate_for_scope_keeps_piecewise_linear_alpha():
    template = leaves.PiecewiseLinear(scope=Scope([0, 1]), out_channels=2, alpha=0.3)

    leaf = template.instantiate_for_scope(Scope([1]))

    assert leaf.alpha == 0.3
    assert leaf.out_shape.channels == 2
