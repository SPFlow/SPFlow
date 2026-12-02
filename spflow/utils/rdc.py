import numpy as np
import torch
from scipy.stats import rankdata

# Relative singular-value cutoff for the numerical rank of a block of random features. It matches the default
# tolerance of R's qr(), which cancor() uses for rank detection in the paper's reference implementation. Smaller
# values admit near-noise feature directions and inflate the coefficient.
_RANK_RTOL = 1e-7


def rdc(x, y, f=torch.sin, k=20, s=1 / 6.0, n=1):
    """Computes the Randomized Dependence Coefficient.

    Source: https://github.com/garydoranjr/rdc/blob/master/rdc/rdc.py

    Reference: Lopez-Paz, Hennig and Schölkopf, "The Randomized Dependence Coefficient", NIPS 2013.

    According to the paper, the coefficient should be relatively insensitive to
    the settings of the f, k, and s parameters. The copula transformation is the
    empirical CDF of each variable, so tied values (e.g. of discrete variables)
    share a value. Canonical correlations are computed from the numerical column
    space of the random features, so the few directions spanned by the features of
    a discrete variable do not let rounding noise pass as correlation. The
    computation runs in float64 regardless of the input dtype: in float32 the
    canonical correlations are too noisy to compare against an independence
    threshold.

    Args:
        x: Input tensor of shape (samples,) or (samples, variables).
        y: Input tensor of shape (samples,) or (samples, variables).
        f: Function to use for random projection. Defaults to torch.sin.
        k: Number of random projections to use. Defaults to 20.
        s: Scale parameter. Defaults to 1/6.0.
        n: Number of times to compute the RDC and return the median for stability.
            Defaults to 1.

    Returns:
        Tensor: Scalar float64 tensor with the Randomized Dependence Coefficient in [0, 1].
        It is exactly 0 if ``x`` or ``y`` is constant, since a constant is independent
        of every variable.
    """
    if n > 1:
        values = []
        for i in range(n):
            try:
                values.append(rdc(x, y, f, k, s, 1))
            except torch.linalg.LinAlgError:
                pass
        return torch.median(torch.tensor(values, device=x.device, dtype=torch.float64))

    if len(x.shape) == 1:
        x = x.reshape((-1, 1))
    if len(y.shape) == 1:
        y = y.reshape((-1, 1))

    # Centering the features of a constant leaves a rounding residue along the same direction for x and y, which
    # would read as perfect correlation.
    if torch.all(x == x[0]) or torch.all(y == y[0]):
        return torch.zeros((), dtype=torch.float64, device=x.device)

    # Copula transformation, plus a vector of ones so that w.x + b is just a dot product
    X = torch.cat([_empirical_cdf(x), torch.ones(x.shape[0], 1, dtype=torch.float64, device=x.device)], dim=1)
    Y = torch.cat([_empirical_cdf(y), torch.ones(y.shape[0], 1, dtype=torch.float64, device=y.device)], dim=1)

    # Random linear projections
    Rx = (s / X.shape[1]) * torch.randn(X.shape[1], k, device=X.device, dtype=X.dtype)
    Ry = (s / Y.shape[1]) * torch.randn(Y.shape[1], k, device=Y.device, dtype=Y.dtype)

    # Apply non-linear function to random projections
    fX = f(X @ Rx)
    fY = f(Y @ Ry)

    return _canonical_correlation(fX, fY)


def _empirical_cdf(x):
    """Evaluates the empirical CDF of each column at its samples.

    This is Eq. (3) of the RDC paper, ``P_n(x) = #{X_i <= x} / n``, so tied values share a value.

    Args:
        x: Tensor of shape (samples, variables).

    Returns:
        Tensor: float64 tensor of the same shape with values in (0, 1].
    """
    columns = x.T.contiguous()
    counts = torch.searchsorted(torch.sort(columns, dim=1).values, columns, right=True)
    return (counts.to(torch.float64) / x.shape[0]).T


def _canonical_correlation(fX, fY):
    """Computes the largest canonical correlation between two blocks of features.

    Both blocks are centered and replaced by orthonormal bases of their numerical column
    spaces; the canonical correlations are the singular values of ``Qx^T Qy`` (Björck and
    Golub), as in R's ``cancor``. Directions whose singular value is below ``_RANK_RTOL``
    times the largest one are dropped, so rounding noise of rank-deficient blocks is not
    read as correlation.

    Args:
        fX: Tensor of shape (samples, features).
        fY: Tensor of shape (samples, features).

    Returns:
        Tensor: Scalar tensor with the largest canonical correlation in [0, 1].
    """
    Qx = _column_basis(fX)
    Qy = _column_basis(fY)
    if Qx.shape[1] == 0 or Qy.shape[1] == 0:
        # No feature varies, so there is nothing to correlate.
        return torch.zeros((), dtype=fX.dtype, device=fX.device)
    return torch.linalg.svdvals(Qx.T @ Qy)[0].clamp(0.0, 1.0)


def _column_basis(F):
    """Orthonormal basis of the numerical column space of the centered ``F``."""
    U, S, _ = torch.linalg.svd(F - F.mean(dim=0), full_matrices=False)
    return U[:, : int((S > _RANK_RTOL * S[0]).sum())]


def rdc_np(x, y, f=np.sin, k=20, s=1 / 6.0, n=1):
    """Computes the Randomized Dependence Coefficient using NumPy.

    NumPy reference of :func:`rdc`. It draws the same random projections with torch, so
    both return the same value under the same torch seed.

    Args:
        x: Input array of shape (samples,) or (samples, variables).
        y: Input array of shape (samples,) or (samples, variables).
        f: Function to use for random projection. Defaults to np.sin.
        k: Number of random projections to use. Defaults to 20.
        s: Scale parameter. Defaults to 1/6.0.
        n: Number of times to compute the RDC and return the median for stability.
            Defaults to 1.

    Returns:
        float: The Randomized Dependence Coefficient in [0, 1]. It is exactly 0 if ``x``
        or ``y`` is constant.
    """
    if n > 1:
        values = []
        for i in range(n):
            try:
                values.append(rdc_np(x, y, f, k, s, 1))
            except np.linalg.LinAlgError:
                pass
        return np.median(values)

    if len(x.shape) == 1:
        x = x.reshape((-1, 1))
    if len(y.shape) == 1:
        y = y.reshape((-1, 1))

    if np.all(x == x[0]) or np.all(y == y[0]):
        return 0.0

    # Copula transformation (rankdata's "max" ranks are the empirical CDF times n), plus a vector of ones
    X = np.column_stack([rankdata(x, method="max", axis=0) / x.shape[0], np.ones(x.shape[0])])
    Y = np.column_stack([rankdata(y, method="max", axis=0) / y.shape[0], np.ones(y.shape[0])])

    # Random linear projections
    Rx = (s / X.shape[1]) * torch.randn(X.shape[1], k, dtype=torch.float64).numpy()
    Ry = (s / Y.shape[1]) * torch.randn(Y.shape[1], k, dtype=torch.float64).numpy()

    # Apply non-linear function to random projections
    fX = f(X @ Rx)
    fY = f(Y @ Ry)

    return _canonical_correlation_np(fX, fY)


def _canonical_correlation_np(fX, fY):
    """NumPy version of :func:`_canonical_correlation`."""
    Qx = _column_basis_np(fX)
    Qy = _column_basis_np(fY)
    if Qx.shape[1] == 0 or Qy.shape[1] == 0:
        return 0.0
    return np.clip(np.linalg.svd(Qx.T @ Qy, compute_uv=False)[0], 0.0, 1.0)


def _column_basis_np(F):
    """NumPy version of :func:`_column_basis`."""
    U, S, _ = np.linalg.svd(F - F.mean(axis=0), full_matrices=False)
    return U[:, : int(np.sum(S > _RANK_RTOL * S[0]))]
