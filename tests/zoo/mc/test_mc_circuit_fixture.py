"""End-to-end tests of the membership pass on the circuit of the reference fixture.

The fixture section ``circuit`` holds a circuit over four Gaussian variables with nested sum and product
nodes, 14 rows (rows 9 to 13 have missing values) and the root p-values of 23 configurations.

The fixture was written by research code in which a product node without an observed child returns 1
and is counted by its parent. ``spflow.zoo.mc`` uses marginal semantics: such a node is missing and
its parent does not count it. The two semantics differ in rows 10 and 11 only, where the whole scope
of an inner product node and of an inner sum node is missing. The tests therefore check:

* the pass against the fixture on the twelve other rows,
* a plain-python reference in the semantics of the research code against all 14 rows, which
  certifies the reference with external numbers,
* the pass against the same reference in marginal semantics on all 14 rows, and
* how many fixture values of rows 10 and 11 marginal semantics changes (37 of 46).
"""

from __future__ import annotations

import math
from typing import Literal

import pytest
import torch
from torch import Tensor

from spflow.zoo.mc.config import MembershipTestConfig
from spflow.zoo.mc.inference import membership_pvalues
from tests.zoo.mc.mc_test_utils import (
    PRODUCT_RULE_KEYS,
    SUM_RULE_KEYS,
    assert_pvalues_close,
    build_fixture_circuit,
    load_fixture,
    nan_tensor,
    product_rule,
    reference_circuit_pvalue,
    sum_rule,
)

pytestmark = [pytest.mark.integration_style, pytest.mark.numerical]

CIRCUIT = load_fixture()["circuit"]
KEYS = tuple(CIRCUIT["expected"])
NUM_ROWS = len(CIRCUIT["x"])
COMPLETE_ROWS = list(range(9))
# Rows in which a product node loses all its children, so that the two semantics differ.
SEMANTICS_ROWS = (10, 11)
# Rows whose fixture values hold in both semantics.
SHARED_ROWS = [row for row in range(NUM_ROWS) if row not in SEMANTICS_ROWS]


def config_of(key: str) -> MembershipTestConfig:
    """Return the configuration that a fixture key ``side__sumrule__productrule`` names."""
    side, sum_key, product_key = key.split("__")
    return MembershipTestConfig(sum_rule=sum_rule(sum_key), product_rule=product_rule(product_key), side=side)


def reference_pvalues(key: str, empty_product: Literal["missing", "one"]) -> Tensor:
    """Evaluate the plain-python reference on every row of the fixture."""
    side, sum_key, product_key = key.split("__")
    return torch.tensor(
        [
            reference_circuit_pvalue(
                CIRCUIT["structure"],
                row,
                side=side,
                sum_key=sum_key,
                product_key=product_key,
                empty_product=empty_product,
            )
            for row in CIRCUIT["x"]
        ],
        dtype=torch.float64,
    )


def normal_pdf(x: float, mean: float, stdev: float) -> float:
    """Return the density of a normal distribution at ``x``."""
    return math.exp(-0.5 * ((x - mean) / stdev) ** 2) / (stdev * math.sqrt(2.0 * math.pi))


def hand_density(x0: float, x1: float, x2: float, x3: float) -> float:
    """Return the density of the fixture circuit, written out by hand from the fixture file."""
    inner_first = normal_pdf(x2, 0.0, 1.0) * normal_pdf(x3, 0.0, 1.0)
    inner_second = normal_pdf(x2, 2.0, 1.0) * normal_pdf(x3, -1.0, 0.5)
    first = normal_pdf(x0, 0.0, 1.0) * normal_pdf(x1, 1.0, 2.0) * (0.6 * inner_first + 0.4 * inner_second)
    second = normal_pdf(x0, 2.0, 1.5) * normal_pdf(x1, -1.0, 1.0)
    second *= normal_pdf(x2, 1.0, 1.0) * normal_pdf(x3, 0.0, 2.0)
    return 0.3 * first + 0.7 * second


def test_fixture_section_has_the_documented_layout():
    sides = [key.split("__")[0] for key in KEYS]
    pairs = {tuple(key.split("__")[1:]) for key in KEYS if key.startswith("both__")}

    assert len(KEYS) == 23
    assert pairs == {(sum_key, product_key) for sum_key in SUM_RULE_KEYS for product_key in PRODUCT_RULE_KEYS}
    assert sorted(sides) == ["both"] * 21 + ["left", "right"]
    assert NUM_ROWS == 14
    assert all(len(row) == 4 for row in CIRCUIT["x"])
    assert all(len(CIRCUIT["expected"][key]) == NUM_ROWS for key in KEYS)
    assert [row for row in range(NUM_ROWS) if None in CIRCUIT["x"][row]] == [9, 10, 11, 12, 13]
    # Row 10 loses the scope of the inner product node, row 11 that of the inner sum node, row 13 all.
    assert [[value is None for value in CIRCUIT["x"][row]] for row in (10, 11, 13)] == [
        [True, True, False, False],
        [False, False, True, True],
        [True, True, True, True],
    ]


def test_builder_log_likelihood_matches_hand_computed_density():
    model = build_fixture_circuit()
    x = nan_tensor(CIRCUIT["x"])[COMPLETE_ROWS]

    with torch.no_grad():
        log_likelihood = model.log_likelihood(x).reshape(len(COMPLETE_ROWS))

    expected = [math.log(hand_density(*CIRCUIT["x"][row])) for row in COMPLETE_ROWS]
    assert tuple(model.scope.query) == (0, 1, 2, 3)
    assert all(parameter.dtype == torch.float64 for parameter in model.parameters())
    torch.testing.assert_close(
        log_likelihood,
        torch.tensor(expected, dtype=torch.float64, device=log_likelihood.device),
        rtol=1e-12,
        atol=0.0,
    )


@pytest.mark.parametrize("key", KEYS)
def test_circuit_matches_fixture(key: str):
    model = build_fixture_circuit()
    x = nan_tensor(CIRCUIT["x"])

    pvalues = membership_pvalues(model, x, config_of(key))

    assert pvalues.shape == (NUM_ROWS,)
    assert pvalues.dtype == torch.float64
    assert not pvalues.requires_grad
    assert bool(((pvalues >= 0.0) & (pvalues <= 1.0)).all())
    assert_pvalues_close(
        pvalues[SHARED_ROWS],
        nan_tensor(CIRCUIT["expected"][key])[SHARED_ROWS],
        rtol=1e-8,
        exact_zero_one=True,
    )


@pytest.mark.parametrize("key", KEYS)
def test_reference_reproduces_full_fixture(key: str):
    # In the semantics of the research code the reference must give every fixture value, rows 10 and 11
    # included. Only then is it an oracle for the pass in marginal semantics.
    assert_pvalues_close(
        reference_pvalues(key, "one"), CIRCUIT["expected"][key], rtol=1e-9, exact_zero_one=True
    )


@pytest.mark.parametrize("key", KEYS)
def test_circuit_matches_reference_in_marginal_semantics(key: str):
    model = build_fixture_circuit()
    x = nan_tensor(CIRCUIT["x"])

    pvalues = membership_pvalues(model, x, config_of(key))

    assert_pvalues_close(pvalues, reference_pvalues(key, "missing"), rtol=1e-9)


def test_marginal_semantics_changes_fixture_rows_10_and_11_only():
    model = build_fixture_circuit()
    x = nan_tensor(CIRCUIT["x"])

    changed: dict[int, set[str]] = {row: set() for row in range(NUM_ROWS)}
    for key in KEYS:
        pvalues = membership_pvalues(model, x, config_of(key)).cpu()
        expected = nan_tensor(CIRCUIT["expected"][key]).cpu()
        differs = (pvalues - expected).abs() > 1e-9 * expected.abs()
        for row in torch.nonzero(differs).flatten().tolist():
            changed[row].add(key)

    # 37 of the 46 fixture values of these two rows do not hold in marginal semantics.
    assert {row: len(keys) for row, keys in changed.items() if keys} == {10: 20, 11: 17}
    # In the other nine values a clip to 1 hides the change: at the root in row 10 and at the product
    # node above the missing sum node in row 11.
    assert set(KEYS) - changed[10] == {"both__AM_k__maxP", "both__AM_sqrtW__maxP", "right__AM_k__HMean"}
    assert set(KEYS) - changed[11] == {
        f"both__{sum_key}__{product_key}"
        for sum_key in SUM_RULE_KEYS
        for product_key in ("HMean", "HMean_grid")
    }
