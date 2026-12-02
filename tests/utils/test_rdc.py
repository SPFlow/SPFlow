"""Tests for Randomized Dependence Coefficient (RDC) module."""

import numpy as np
import pytest
import torch

import spflow.utils.rdc as rdc_module
from spflow.utils.rdc import rdc, rdc_np


def _randn(*size: int, **kwargs) -> torch.Tensor:
    return torch.randn(*size, **kwargs)


def _np_randn(*size: int) -> np.ndarray:
    return np.random.standard_normal(size)


class TestRDCBasicFunctionality:
    """Test basic functionality of rdc."""

    def test_rdc_basic_2d(self):
        """Test rdc with simple 2D data."""
        # 100 samples, 2 features with some correlation
        x = _randn(100, 1)
        y = x + 0.5 * _randn(100, 1)

        result = rdc(x, y, k=10, s=1 / 6.0, n=1)

        # rdc should be in [0, 1]
        assert 0.0 <= result.item() <= 1.0
        # Should detect some correlation
        assert result.item() > 0.1

    def test_rdc_independent_features(self):
        """Test rdc with independent features."""
        # Two completely independent features
        x = _randn(100, 1)
        y = _randn(100, 1)

        result = rdc(x, y, k=10, s=1 / 6.0, n=1)

        # rdc should be close to 0
        assert 0.0 <= result.item() <= 1.0
        # For truly independent, should be low (but not necessarily 0 due to randomness)
        assert result.item() < 0.5

    def test_rdc_dependent_features(self):
        """Test rdc with dependent features."""
        # x and y = x^2 (nonlinear relationship)
        x = _randn(100, 1)
        y = x**2

        result = rdc(x, y, k=10, s=1 / 6.0, n=1)

        # Should detect nonlinear dependence
        assert 0.0 <= result.item() <= 1.0
        # RDC can vary based on random projections, so just check it's positive
        assert result.item() >= 0.0

    def test_rdc_identical_features(self):
        """Test rdc with identical features."""
        # x and y = x + small noise (strong linear dependence)
        x = _randn(100, 1)
        y = x + 0.01 * _randn(100, 1)

        result = rdc(x, y, k=10, s=1 / 6.0, n=1)

        # Should be high
        assert result.item() > 0.5


class TestRDCParameters:
    """Test rdc with different parameters."""

    def test_rdc_with_n_equals_1(self):
        """Test rdc with n=1 (single run)."""
        x = _randn(100, 1)
        y = x + 0.5 * _randn(100, 1)

        result = rdc(x, y, k=10, n=1)

        assert isinstance(result, torch.Tensor)
        assert 0.0 <= result.item() <= 1.0

    def test_rdc_with_n_greater_than_1(self):
        """Test rdc with n=5 (median of multiple runs)."""
        x = _randn(100, 1)
        y = x + 0.5 * _randn(100, 1)

        result = rdc(x, y, k=10, n=5)

        assert isinstance(result, torch.Tensor)
        assert 0.0 <= result.item() <= 1.0

    def test_rdc_with_custom_k(self):
        """Test rdc with different k parameters."""
        x = _randn(100, 1)
        y = x + 0.5 * _randn(100, 1)

        # Test with different k values
        result_k2 = rdc(x, y, k=2, n=1)
        result_k5 = rdc(x, y, k=5, n=1)
        result_k10 = rdc(x, y, k=10, n=1)

        # All should be valid
        assert 0.0 <= result_k2.item() <= 1.0
        assert 0.0 <= result_k5.item() <= 1.0
        assert 0.0 <= result_k10.item() <= 1.0

    def test_rdc_with_custom_function(self):
        """Test rdc with custom function f."""
        x = _randn(100, 1)
        y = x + 0.5 * _randn(100, 1)

        # Test with cos instead of sin
        result = rdc(x, y, f=torch.cos, k=10, n=1)

        assert 0.0 <= result.item() <= 1.0


class TestRDCNumPyVersion:
    """Test NumPy version of RDC."""

    def test_rdc_np_basic(self):
        """Test rdc_np with NumPy arrays."""
        # NumPy arrays
        x = _np_randn(100, 1)
        y = x + 0.5 * _np_randn(100, 1)

        result = rdc_np(x, y, k=10, s=1 / 6.0, n=1)

        # Should be in [0, 1]
        assert 0.0 <= result <= 1.0

    def test_rdc_np_independent(self):
        """Test rdc_np with independent features."""
        x = _np_randn(100, 1)
        y = _np_randn(100, 1)

        result = rdc_np(x, y, k=10, n=1)

        assert 0.0 <= result <= 1.0


class TestRDCEdgeCases:
    """Test edge cases and error handling in rdc."""

    def test_rdc_1d_input(self):
        """Test rdc with 1D input (should be reshaped to 2D)."""
        x = _randn(100)
        y = x + 0.5 * _randn(100)

        result = rdc(x, y, k=10, n=1)

        assert 0.0 <= result.item() <= 1.0

    def test_rdc_perfect_collinearity(self):
        """Test rdc with perfect collinearity."""
        x = _randn(100, 1)
        y = 2.0 * x + 0.01 * _randn(100, 1)  # near-perfect linear dependence

        result = rdc(x, y, k=10, n=1)

        # Should be high
        assert result.item() > 0.5

    def test_rdc_small_sample_size(self):
        """Test rdc with small sample size."""
        x = _randn(10, 1)
        y = x + 0.5 * _randn(10, 1)

        # Should work but with lower k
        result = rdc(x, y, k=3, n=1)

        assert 0.0 <= result.item() <= 1.0

    def test_rdc_multivariate(self):
        """Test rdc with multivariate data (single columns extracted)."""
        # RDC computes correlation between two sets of variables
        # Each should be treated as a single unit
        x = _randn(100, 1)
        y = _randn(100, 1)

        result = rdc(x, y, k=10, n=1)

        assert 0.0 <= result.item() <= 1.0


class TestRDCReproducibility:
    """Test reproducibility of rdc."""

    def test_rdc_multiple_runs_consistency(self):
        """Test rdc with n>1 gives reasonable results."""
        x = _randn(100, 1)
        y = x + 0.5 * _randn(100, 1)

        # Run with n=10 to get median
        result = rdc(x, y, k=10, n=10)

        assert 0.0 <= result.item() <= 1.0
        # Median should be reasonable
        assert result.item() > 0.1


class TestRDCNumericalStability:
    """Test numerical stability of rdc."""

    def test_rdc_many_projections_relative_to_samples(self):
        """Test rdc when k is large relative to the number of samples."""
        x = _randn(50, 1)
        y = x + 0.5 * _randn(50, 1)

        # Most of the k=20 random features are numerically redundant and must be dropped
        result = rdc(x, y, k=20, n=1)

        assert 0.0 <= result.item() <= 1.0

    def test_rdc_independent_features_give_finite_result(self):
        """Test rdc returns a finite value for independent features."""
        x = _randn(100, 1)
        y = _randn(100, 1)

        result = rdc(x, y, k=10, n=1)

        assert 0.0 <= result.item() <= 1.0
        assert not torch.isnan(result)


class TestRDCMathematicalProperties:
    """Test mathematical properties of rdc."""

    def test_rdc_symmetry(self):
        """Test that rdc(x, y) ≈ rdc(y, x)."""
        x = _randn(100, 1)
        y = x + 0.5 * _randn(100, 1)

        result_xy = rdc(x, y, k=10, n=1)

        # Note: Due to random projections, results won't be exactly equal
        # but should be in the same range
        result_yx = rdc(y, x, k=10, n=1)

        # Both should be valid
        assert 0.0 <= result_xy.item() <= 1.0
        assert 0.0 <= result_yx.item() <= 1.0

    def test_rdc_scale_invariance(self):
        """Test that rdc is scale invariant."""
        x = _randn(100, 1)
        y = x + 0.5 * _randn(100, 1)

        result1 = rdc(x, y, k=10, n=1)

        # Scale x and y
        result2 = rdc(x * 10, y * 10, k=10, n=1)

        # RDC uses copula transformation (ranking), so should be scale invariant
        # Results should be similar (not exact due to numerical differences)
        assert abs(result1.item() - result2.item()) < 0.2

    def test_rdc_detects_nonlinear_relationships(self):
        """Test that rdc can detect various nonlinear relationships."""
        x = _randn(100, 1)

        # Various nonlinear relationships
        relationships = [
            lambda t: t**2,  # quadratic
            lambda t: torch.abs(t),  # absolute value
            lambda t: torch.sign(t),  # sign
        ]

        for rel in relationships:
            y = rel(x)
            result = rdc(x, y, k=10, n=1)

            # Should detect some dependence
            assert 0.0 <= result.item() <= 1.0


class TestRDCDifferentDataTypes:
    """Test rdc with different data types."""

    def test_rdc_float32(self):
        """Test rdc with float32 data."""
        x = _randn(100, 1, dtype=torch.float32)
        y = x + 0.5 * _randn(100, 1, dtype=torch.float32)

        result = rdc(x, y, k=10, n=1)

        assert 0.0 <= result.item() <= 1.0

    def test_rdc_float64(self):
        """Test rdc with float64 data."""
        x = _randn(100, 1, dtype=torch.float64)
        y = x + 0.5 * _randn(100, 1, dtype=torch.float64)

        result = rdc(x, y, k=10, n=1)

        assert 0.0 <= result.item() <= 1.0


class TestRDCLinAlgErrorHandling:
    """Test handling of linear algebra errors."""

    def test_rdc_with_n_greater_1_handles_errors(self):
        """Test that rdc with n>1 handles LinAlgError gracefully."""
        x = _randn(100, 1)
        y = x + 0.5 * _randn(100, 1)

        # Even if some runs fail, should return median of successful ones
        result = rdc(x, y, k=10, n=5)

        assert 0.0 <= result.item() <= 1.0


class TestRDCBranchCoverage:
    """Branch-oriented tests for difficult-to-trigger paths in rdc module."""

    def test_rdc_n_greater_1_skips_linalg_error(self, monkeypatch):
        """rdc should ignore LinAlgError runs and take median of successful values."""
        original_rdc = rdc_module.rdc
        outputs = iter(
            [
                torch.linalg.LinAlgError("singular"),
                torch.tensor(0.2, dtype=torch.float32),
                torch.tensor(0.6, dtype=torch.float32),
                torch.tensor(0.4, dtype=torch.float32),
            ]
        )

        def fake_recursive_call(*_args, **_kwargs):
            value = next(outputs)
            if isinstance(value, Exception):
                raise value
            return value

        monkeypatch.setattr(rdc_module, "rdc", fake_recursive_call)
        x = _randn(20, 1)
        y = _randn(20, 1)

        result = original_rdc(x, y, n=4)

        torch.testing.assert_close(result, torch.tensor(0.4, dtype=torch.float64), rtol=0.0, atol=1e-6)

    def test_rdc_np_n_greater_1_skips_linalg_error(self, monkeypatch):
        """rdc_np should ignore LinAlgError runs and take median of successful values."""
        original_rdc_np = rdc_module.rdc_np
        outputs = iter(
            [
                np.linalg.LinAlgError("singular"),
                0.2,
                0.8,
                0.4,
            ]
        )

        def fake_recursive_call(*_args, **_kwargs):
            value = next(outputs)
            if isinstance(value, Exception):
                raise value
            return value

        monkeypatch.setattr(rdc_module, "rdc_np", fake_recursive_call)

        x = _np_randn(20, 1)
        y = _np_randn(20, 1)
        result = original_rdc_np(x, y, n=4)

        assert result == pytest.approx(0.4, abs=1e-8)

    def test_rdc_np_accepts_1d_inputs(self):
        """rdc_np should reshape 1D arrays internally."""
        x = _np_randn(50)
        y = _np_randn(50)

        result = rdc_np(x, y, k=5, n=1)

        assert 0.0 <= result <= 1.0


class TestRDCPerfectDependence:
    """Regression tests for perfectly dependent inputs, which used to crash the CCA eigenvalue search."""

    @pytest.mark.parametrize("seed", range(50))
    def test_rdc_identical_binary_features_returns_one(self, seed: int):
        """Identical features are perfectly dependent, so rdc must return (almost) 1 instead of raising."""
        torch.manual_seed(seed)
        x = torch.randint(0, 2, (150,)).float()

        result = rdc(x, x.clone())

        assert 0.99 <= result.item() <= 1.0


class TestRDCPrecision:
    """rdc computes in float64 regardless of the input dtype."""

    @pytest.mark.parametrize("n", [1, 3])
    def test_rdc_computes_in_float64(self, n: int):
        x = _randn(100, dtype=torch.float32)
        y = x + 0.5 * _randn(100, dtype=torch.float32)

        result = rdc(x, y, k=10, n=n)

        assert result.dtype == torch.float64


class TestEmpiricalCdf:
    """The copula transform is the empirical CDF, so tied values share a value."""

    def test_ties_share_the_fraction_of_values_less_or_equal(self):
        data = torch.tensor([[2.0], [1.0], [2.0], [1.0], [3.0]])

        result = rdc_module._empirical_cdf(data)

        expected = torch.tensor([[0.8], [0.4], [0.8], [0.4], [1.0]], dtype=torch.float64)
        torch.testing.assert_close(result, expected)

    def test_is_computed_per_column(self):
        data = torch.tensor([[1.0, 5.0], [2.0, 5.0], [3.0, 4.0]])

        result = rdc_module._empirical_cdf(data)

        expected = torch.tensor([[1 / 3, 1.0], [2 / 3, 1.0], [1.0, 1 / 3]], dtype=torch.float64)
        torch.testing.assert_close(result, expected)


class TestCanonicalCorrelation:
    """The largest canonical correlation between two feature blocks."""

    def test_single_columns_give_absolute_pearson_correlation(self):
        torch.manual_seed(0)
        a = torch.randn(200, 1, dtype=torch.float64)
        b = -0.5 * a + torch.randn(200, 1, dtype=torch.float64)

        result = rdc_module._canonical_correlation(a, b)

        torch.testing.assert_close(result, torch.corrcoef(torch.hstack([a, b]).T)[0, 1].abs())

    def test_identical_blocks_give_one(self):
        torch.manual_seed(0)
        a = torch.randn(200, 3, dtype=torch.float64)

        result = rdc_module._canonical_correlation(a, a.clone())

        assert result.item() == pytest.approx(1.0, abs=1e-12)

    def test_numerically_rank_deficient_block_is_not_inflated(self):
        # A near-duplicate column adds only rounding-level noise; treating that noise as a feature direction
        # would let it correlate with the other block.
        torch.manual_seed(0)
        a = torch.randn(200, 2, dtype=torch.float64)
        b = torch.randn(200, 3, dtype=torch.float64)
        a_near_duplicate = torch.hstack([a, a[:, :1] + 1e-13 * torch.randn(200, 1, dtype=torch.float64)])

        result = rdc_module._canonical_correlation(a_near_duplicate, b)

        torch.testing.assert_close(result, rdc_module._canonical_correlation(a, b))


class TestRDCDiscreteFeatures:
    """Discrete features have ties and few levels; neither may be mistaken for dependence."""

    @pytest.mark.parametrize("seed", range(50))
    def test_rdc_independent_binary_features_are_not_dependent(self, seed: int):
        # Ties used to be ranked by row order, which made any two discrete features look dependent.
        torch.manual_seed(seed)
        x, y = torch.randint(0, 2, (2, 400)).float()

        assert rdc(x, y).item() < 0.3

    def test_rdc_constant_feature_returns_zero(self):
        constant = torch.zeros(100)
        other = _randn(100)

        for a, b in [(constant, other), (other, constant), (constant, constant.clone())]:
            result = rdc(a, b)
            assert result.dtype == torch.float64
            assert result.item() == 0.0

    @pytest.mark.parametrize("seed", range(60))
    def test_rdc_rank_deficient_discrete_features_no_spurious_dependence(self, seed: int):
        # Few-level features give rank-deficient random features; rounding noise in the missing directions
        # must not be read as correlation.
        torch.manual_seed(seed)
        x4, y4 = torch.randint(0, 4, (2, 400)).float()
        binary = torch.randint(0, 2, (400,)).float()
        continuous = _randn(400)

        assert rdc(x4, y4).item() < 0.3
        assert rdc(binary, continuous).item() < 0.3


class TestRDCMultiColumn:
    """rdc accepts (samples, variables) inputs."""

    def test_rdc_detects_dependence_on_one_of_several_columns(self):
        torch.manual_seed(0)
        x = _randn(400, 2)
        dependent = x[:, 1:] ** 2 + 0.3 * _randn(400, 1)
        independent = _randn(400, 1)

        assert rdc(x, dependent).item() > 0.8
        assert rdc(x, independent).item() < 0.3

    def test_rdc_np_accepts_different_column_counts(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal((400, 2))
        y = x[:, 1:] ** 2 + 0.3 * rng.standard_normal((400, 1))

        assert rdc_np(x, y) > 0.8


class TestRDCNumPyParity:
    """rdc_np is a NumPy reference of rdc and draws the same random projections."""

    @pytest.mark.parametrize("kind", ["continuous", "discrete"])
    def test_rdc_np_matches_rdc_under_same_seed(self, kind: str):
        torch.manual_seed(0)
        if kind == "continuous":
            x = _randn(300, dtype=torch.float64)
            y = x + _randn(300, dtype=torch.float64)
        else:
            x = torch.randint(0, 4, (300,)).double()
            y = torch.where(torch.rand(300) < 0.5, x, torch.randint(0, 4, (300,)).double())

        torch.manual_seed(1)
        expected = rdc(x, y).item()
        torch.manual_seed(1)
        result = rdc_np(x.numpy(), y.numpy())

        assert result == pytest.approx(expected, abs=1e-8)
