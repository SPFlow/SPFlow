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


def _config(**kwargs) -> MembershipTestConfig:
    """Build a configuration, by default with ``ArithmeticMeanK`` and ``HarmonicMean``."""
    kwargs.setdefault("sum_rule", ArithmeticMeanK())
    kwargs.setdefault("product_rule", HarmonicMean())
    return MembershipTestConfig(**kwargs)


class _NamelessSumRule(SumCombination):
    """Sum rule that does not define the attribute ``name``."""

    def combine(self, p, *, weights=None, observed=None, context=None):
        return p.amax(-1)


class _EmptyNameProductRule(ProductCombination):
    """Product rule whose name is empty."""

    name = ""

    def combine(self, p, *, weights=None, observed=None, context=None):
        return p.amax(-1)


def test_config_requires_both_rules():
    with pytest.raises(TypeError):
        MembershipTestConfig()
    with pytest.raises(TypeError):
        MembershipTestConfig(sum_rule=ArithmeticMeanK())


def test_config_has_documented_defaults_and_keeps_its_rules():
    sum_rule, product_rule = ArithmeticMeanSqrtW(), Fisher()
    config = MembershipTestConfig(sum_rule=sum_rule, product_rule=product_rule)

    assert (config.side, config.discrete_mode) == ("both", "exact")
    assert config.sum_rule is sum_rule
    assert config.product_rule is product_rule
    assert _config().name() == "both_S_AMean_K_P_HMean_ada2"


def test_config_raises_for_rules_in_the_wrong_role():
    for rule_class in PRODUCT_ONLY_RULES:
        with pytest.raises(InvalidTypeError, match="sum_rule"):
            _config(sum_rule=rule_class())
    for rule_class in SUM_ONLY_RULES:
        with pytest.raises(InvalidTypeError, match="product_rule"):
            _config(product_rule=rule_class())
    # A caller that catches TypeError catches the SPFlow exception as well.
    with pytest.raises(TypeError):
        _config(sum_rule=Fisher())


def test_config_raises_for_objects_that_are_not_rule_instances():
    for not_a_rule in [None, ArithmeticMeanK, MaxP]:
        with pytest.raises(InvalidTypeError):
            _config(sum_rule=not_a_rule)
        with pytest.raises(InvalidTypeError):
            _config(product_rule=not_a_rule)


def test_config_raises_for_rule_without_a_name():
    # Without the check the configuration is built, and name() and repr() fail later.
    with pytest.raises(InvalidTypeError, match="sum_rule of type _NamelessSumRule.*'name'"):
        _config(sum_rule=_NamelessSumRule())
    with pytest.raises(InvalidTypeError, match="product_rule of type _EmptyNameProductRule.*'name'"):
        _config(sum_rule=MaxP(), product_rule=_EmptyNameProductRule())


def test_config_raises_for_unknown_options():
    for side in ["two-sided", None]:
        with pytest.raises(InvalidParameterError, match="side"):
            _config(side=side)
    for discrete_mode in ["mid-p", None]:
        with pytest.raises(InvalidParameterError, match="discrete_mode"):
            _config(discrete_mode=discrete_mode)


def test_config_accepts_every_rule_and_option_and_names_it():
    for sum_rule_class in [*SUM_ONLY_RULES, MaxP]:
        for product_rule_class in [*PRODUCT_ONLY_RULES, MaxP]:
            sum_rule, product_rule = sum_rule_class(), product_rule_class()
            config = _config(sum_rule=sum_rule, product_rule=product_rule)
            assert config.name() == f"both_S_{sum_rule.name}_P_{product_rule.name}"

    for side in ["both", "left", "right"]:
        for discrete_mode in ["exact", "midp", "randomized"]:
            config = _config(side=side, discrete_mode=discrete_mode)
            suffix = "" if discrete_mode == "exact" else f"_D_{discrete_mode}"
            assert config.name() == f"{side}_S_AMean_K_P_HMean_ada2{suffix}"


def test_config_is_frozen():
    config = _config()
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.side = "left"
