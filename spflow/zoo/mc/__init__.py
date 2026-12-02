"""Paper Zoo: Membership Circuits.

A Membership Circuit turns a smooth and decomposable probabilistic circuit into a hypothesis test of
the membership hypothesis "this row is a sample of the circuit". One bottom-up pass computes a
p-value per row: leaves give univariate p-values from their cumulative distribution functions,
product nodes and sum nodes merge the p-values of their children with p-value combination rules.

Entry points:

- :class:`MembershipCircuit` wraps a circuit; calling it on data returns the p-values.
- :func:`membership_pvalues` is the same pass as a function.
- :class:`MembershipTestConfig` holds the sum rule, the product rule, the test side and the p-value
  definition at discrete leaves.
- :func:`gof_report`, :func:`binomial_gof` and :func:`ks_gof` test the fit of a circuit on the
  p-values of held-out rows.

Reference:
    Wittelsbach, Skryagin, Seng, Willig and Kersting, "Membership Circuits: Tractable Membership
    Testing via Probabilistic Circuits", ICML 2026 Workshop on Hypothesis Testing (2026),
    https://openreview.net/forum?id=L8NjngLFRV
"""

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
    PValueCombination,
    Simes,
    SumCombination,
    SumNodeContext,
    WeightedArithmeticMean,
    am_k_coefficients,
    am_sqrtw_coefficients,
)
from spflow.zoo.mc.config import MembershipTestConfig
from spflow.zoo.mc.gof import binomial_gof, gof_report, ks_gof
from spflow.zoo.mc.inference import membership_pvalues
from spflow.zoo.mc.leaves import leaf_pvalues
from spflow.zoo.mc.membership_circuit import MembershipCircuit

__all__ = [
    # Test
    "MembershipCircuit",
    "MembershipTestConfig",
    "membership_pvalues",
    # Rule interfaces
    "PValueCombination",
    "SumCombination",
    "ProductCombination",
    # Rules for sum nodes
    "MaxP",
    "WeightedArithmeticMean",
    "ArithmeticMeanK",
    "ArithmeticMeanSqrtW",
    "am_k_coefficients",
    "am_sqrtw_coefficients",
    "SumNodeContext",
    # Rules for product nodes
    "Fisher",
    "Bonferroni",
    "Simes",
    "HarmonicMean",
    "HarmonicMeanStar",
    "GridHarmonic",
    # Leaves
    "leaf_pvalues",
    # Goodness of fit
    "binomial_gof",
    "ks_gof",
    "gof_report",
]
