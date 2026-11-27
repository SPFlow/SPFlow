"""Tests of the configuration object of the membership test."""

from __future__ import annotations

import dataclasses

import pytest

from spflow.exceptions import InvalidParameterError, InvalidTypeError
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

PRODUCT_ONLY_RULES = (Fisher, Bonferroni, Simes, HarmonicMean, HarmonicMeanStar, GridHarmonic)
SUM_ONLY_RULES = (ArithmeticMeanK, ArithmeticMeanSqrtW)


def test_config_requires_both_rules():
    with pytest.raises(TypeError):
        MembershipTestConfig()
    with pytest.raises(TypeError):
        MembershipTestConfig(sum_rule=ArithmeticMeanK())
    with pytest.raises(TypeError):
        MembershipTestConfig(product_rule=HarmonicMean())


def test_config_has_documented_defaults():
    config = MembershipTestConfig(sum_rule=ArithmeticMeanK(), product_rule=HarmonicMean())

    assert config.side == "both"
    assert config.discrete_mode == "exact"


def test_config_keeps_the_rules_it_was_given():
    sum_rule, product_rule = ArithmeticMeanSqrtW(), Fisher()

    config = MembershipTestConfig(sum_rule=sum_rule, product_rule=product_rule)

    assert config.sum_rule is sum_rule
    assert config.product_rule is product_rule


@pytest.mark.parametrize("rule_class", PRODUCT_ONLY_RULES)
def test_config_raises_for_product_rule_as_sum_rule(rule_class):
    with pytest.raises(InvalidTypeError, match="sum_rule"):
        MembershipTestConfig(sum_rule=rule_class(), product_rule=HarmonicMean())


@pytest.mark.parametrize("rule_class", SUM_ONLY_RULES)
def test_config_raises_for_sum_rule_as_product_rule(rule_class):
    with pytest.raises(InvalidTypeError, match="product_rule"):
        MembershipTestConfig(sum_rule=ArithmeticMeanK(), product_rule=rule_class())


def test_role_error_is_a_type_error():
    # A caller that catches TypeError catches the SPFlow exception as well.
    assert issubclass(InvalidTypeError, TypeError)
    with pytest.raises(TypeError):
        MembershipTestConfig(sum_rule=Fisher(), product_rule=Fisher())


@pytest.mark.parametrize("not_a_rule", [None, "AMean_K", ArithmeticMeanK, MaxP])
def test_config_raises_for_objects_that_are_not_rule_instances(not_a_rule):
    with pytest.raises(InvalidTypeError):
        MembershipTestConfig(sum_rule=not_a_rule, product_rule=HarmonicMean())
    with pytest.raises(InvalidTypeError):
        MembershipTestConfig(sum_rule=ArithmeticMeanK(), product_rule=not_a_rule)


def test_config_accepts_max_p_in_both_roles():
    config = MembershipTestConfig(sum_rule=MaxP(), product_rule=MaxP())

    assert config.name() == "both_S_maxP_P_maxP"


@pytest.mark.parametrize("sum_rule_class", [*SUM_ONLY_RULES, MaxP])
@pytest.mark.parametrize("product_rule_class", [*PRODUCT_ONLY_RULES, MaxP])
def test_config_accepts_every_rule_in_its_role(sum_rule_class, product_rule_class):
    sum_rule, product_rule = sum_rule_class(), product_rule_class()

    config = MembershipTestConfig(sum_rule=sum_rule, product_rule=product_rule)

    assert config.name() == f"both_S_{sum_rule.name}_P_{product_rule.name}"


@pytest.mark.parametrize("side", ["two-sided", "BOTH", "", None, 1])
def test_config_raises_for_unknown_side(side):
    with pytest.raises(InvalidParameterError, match="side"):
        MembershipTestConfig(sum_rule=ArithmeticMeanK(), product_rule=HarmonicMean(), side=side)


@pytest.mark.parametrize("discrete_mode", ["mid-p", "random", "", None, 0])
def test_config_raises_for_unknown_discrete_mode(discrete_mode):
    with pytest.raises(InvalidParameterError, match="discrete_mode"):
        MembershipTestConfig(
            sum_rule=ArithmeticMeanK(), product_rule=HarmonicMean(), discrete_mode=discrete_mode
        )


@pytest.mark.parametrize("side", ["both", "left", "right"])
@pytest.mark.parametrize("discrete_mode", ["exact", "midp", "randomized"])
def test_config_accepts_every_documented_option(side, discrete_mode):
    config = MembershipTestConfig(
        sum_rule=ArithmeticMeanK(), product_rule=HarmonicMean(), side=side, discrete_mode=discrete_mode
    )

    suffix = "" if discrete_mode == "exact" else f"_D_{discrete_mode}"
    assert config.name() == f"{side}_S_AMean_K_P_HMean_ada2{suffix}"


def test_config_is_frozen():
    config = MembershipTestConfig(sum_rule=ArithmeticMeanK(), product_rule=HarmonicMean())

    with pytest.raises(dataclasses.FrozenInstanceError):
        config.side = "left"
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.sum_rule = MaxP()


def test_name_has_the_documented_form_for_default_options():
    config = MembershipTestConfig(sum_rule=ArithmeticMeanK(), product_rule=HarmonicMean())

    assert config.name() == "both_S_AMean_K_P_HMean_ada2"


def test_name_appends_discrete_mode_if_not_exact():
    config = MembershipTestConfig(sum_rule=MaxP(), product_rule=Fisher(), side="left", discrete_mode="midp")

    assert config.name() == "left_S_maxP_P_Fish_D_midp"


class _NamelessSumRule(SumCombination):
    """Sum rule that does not define the attribute ``name``."""

    def combine(self, p, *, weights=None, observed=None, context=None):
        return p.amax(-1)


class _EmptyNameProductRule(ProductCombination):
    """Product rule whose name is empty."""

    name = ""

    def combine(self, p, *, weights=None, observed=None, context=None):
        return p.amax(-1)


def test_config_raises_for_rule_without_a_name():
    # Without the check the configuration is built, and name() and repr() fail later.
    with pytest.raises(InvalidTypeError, match="sum_rule of type _NamelessSumRule.*'name'"):
        MembershipTestConfig(sum_rule=_NamelessSumRule(), product_rule=Fisher())
    with pytest.raises(InvalidTypeError, match="product_rule of type _EmptyNameProductRule.*'name'"):
        MembershipTestConfig(sum_rule=MaxP(), product_rule=_EmptyNameProductRule())
