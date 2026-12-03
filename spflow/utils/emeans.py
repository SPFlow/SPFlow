"""Pure-PyTorch implementation of the e-means clustering algorithm.

Implements the mini-batch exponential moving average (EMA) k-means algorithm
introduced by Meta FAIR in *"e-means: outperforming k-means (in one-tenth the
epochs)"* (Bessa et al., arXiv:2611.09501) and shipped in ``faiss.contrib.e_means``.

Key components:
- Empirical scaling laws for automatic mini-batch size ``B`` and initial EMA
  step size ``alpha0`` (with ``"throughput"``, ``"quality"``, and ``"auto"``
  batch laws).
- Cosine decay schedule annealing ``alpha`` from ``alpha0`` to
  ``alpha_min_ratio * alpha0``.
- Fused GEMM nearest-centroid assignment and ``O(B * d)`` ``index_add_``
  sufficient-statistic accumulation.
- Dead-cluster revival via size-proportional donor splitting.
- Exact last-epoch mean finalization with zero extra assignment passes during
  ``fit()``.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from typing import Any, Literal

import torch
import torch.nn.functional as fn
from torch import Tensor

from spflow.exceptions import InvalidParameterError, InvalidTypeError, ShapeError

logger = logging.getLogger(__name__)

BatchLaw = Literal["auto", "throughput", "quality"]

# Empirical scaling-law constants from Faiss contrib/e_means (arXiv:2611.09501).
_THROUGHPUT_BATCH_COEFF = 0.035134
_QUALITY_BATCH_COEFF = 0.00439175  # _THROUGHPUT_BATCH_COEFF / 8
_BATCH_EXP_K = 0.134749
_BATCH_EXP_N = 0.876473
_BATCH_EXP_T = 0.813344

_ALPHA_COEFF = 0.8244
_ALPHA_EXP_K = -0.4617
_ALPHA_EXP_B = 0.9003
_ALPHA_EXP_N = -0.4498
_ALPHA_EXP_T = -0.1057

_ALPHA_MIN_CLAMP = 1e-4
_ALPHA_MAX_CLAMP = 1.0
_DEFAULT_SCORE_MATRIX_ELEMENTS = 16 * 1024 * 1024
_MIN_AUTO_BATCH_FLOOR = 64


def _nearest_power_of_two(value: float) -> int:
    """Round a positive scalar to the nearest power of two (at least 1)."""
    if value <= 1.0:
        return 1
    return 1 << round(math.log2(value))


def _resolve_batch_law(batch_law: BatchLaw, d: int) -> Literal["throughput", "quality"]:
    """Validate and resolve ``batch_law`` into ``'throughput'`` or ``'quality'``."""
    if batch_law not in ("auto", "throughput", "quality"):
        raise InvalidParameterError(
            f"Unknown batch_law '{batch_law}'. Expected 'auto', 'throughput', or 'quality'."
        )
    if batch_law == "auto":
        return "quality" if d <= 16 else "throughput"
    return batch_law


def _resolve_batch_size(
    n: int,
    k: int,
    nepochs: float,
    resolved_law: Literal["throughput", "quality"],
    batch_size: int | None,
) -> int:
    """Resolve mini-batch size via manual override or empirical scaling law."""
    if batch_size is not None:
        if batch_size < 1:
            raise InvalidParameterError(f"'batch_size' must be >= 1, got {batch_size}.")
        return min(int(batch_size), n)

    coeff = _THROUGHPUT_BATCH_COEFF if resolved_law == "throughput" else _QUALITY_BATCH_COEFF
    raw_b = coeff * (k**_BATCH_EXP_K) * (n**_BATCH_EXP_N) * (nepochs**_BATCH_EXP_T)
    max_auto_b = max(1, n // 2)
    min_auto_b = min(max(_MIN_AUTO_BATCH_FLOOR, k), max_auto_b)
    return max(min_auto_b, min(_nearest_power_of_two(raw_b), max_auto_b))


def _resolve_alpha0(n: int, k: int, batch_size: int, nepochs: float, alpha0: float | None) -> float:
    """Resolve initial EMA step size via manual override or empirical scaling law."""
    if alpha0 is not None:
        if not (0.0 < alpha0 <= 1.0):
            raise InvalidParameterError(f"'alpha0' must be in (0, 1], got {alpha0}.")
        return float(alpha0)

    raw_alpha0 = (
        _ALPHA_COEFF
        * (k**_ALPHA_EXP_K)
        * (batch_size**_ALPHA_EXP_B)
        * (n**_ALPHA_EXP_N)
        * (nepochs**_ALPHA_EXP_T)
    )
    return max(_ALPHA_MIN_CLAMP, min(_ALPHA_MAX_CLAMP, float(raw_alpha0)))


def compute_emeans_recipe(
    n: int,
    d: int,
    k: int,
    *,
    nepochs: float = 3.0,
    batch_size: int | None = None,
    alpha0: float | None = None,
    alpha_min_ratio: float = 0.1,
    batch_law: BatchLaw = "auto",
) -> dict[str, Any]:
    """Compute e-means optimization hyperparameters via Faiss scaling laws.

    Args:
        n: Number of training samples.
        d: Feature dimensionality.
        k: Number of clusters.
        nepochs: Training budget in data passes (epochs).
        batch_size: Optional explicit mini-batch size override.
        alpha0: Optional explicit initial EMA step size override.
        alpha_min_ratio: Final-to-initial step size ratio for cosine decay.
        batch_law: Batch-size scaling law (``"auto"``, ``"throughput"``, or
            ``"quality"``). ``"auto"`` selects ``"quality"`` for ``d <= 16``
            and ``"throughput"`` otherwise.

    Returns:
        Dictionary containing resolved ``batch_size``, ``alpha0``,
        ``alpha_min``, ``batch_law``, ``steps_per_pass``, ``total_steps``,
        ``n_train``, and ``nepochs``.

    Raises:
        InvalidParameterError: If any argument is outside its valid domain.
    """
    if n < 1:
        raise InvalidParameterError(f"Number of samples 'n' must be >= 1, got {n}.")
    if d < 1:
        raise InvalidParameterError(f"Feature dimension 'd' must be >= 1, got {d}.")
    if k < 1 or k > n:
        raise InvalidParameterError(f"Number of clusters 'k' must satisfy 1 <= k <= n ({n}), got {k}.")
    if nepochs <= 0.0:
        raise InvalidParameterError(f"'nepochs' must be > 0, got {nepochs}.")
    if not (0.0 < alpha_min_ratio <= 1.0):
        raise InvalidParameterError(f"'alpha_min_ratio' must be in (0, 1], got {alpha_min_ratio}.")

    resolved_law = _resolve_batch_law(batch_law, d)
    resolved_batch_size = _resolve_batch_size(n, k, nepochs, resolved_law, batch_size)
    resolved_alpha0 = _resolve_alpha0(n, k, resolved_batch_size, nepochs, alpha0)

    return {
        "batch_size": resolved_batch_size,
        "alpha0": resolved_alpha0,
        "alpha_min": resolved_alpha0 * alpha_min_ratio,
        "batch_law": resolved_law,
        "steps_per_pass": max(1, n // resolved_batch_size),
        "total_steps": max(1, round(nepochs * n / resolved_batch_size)),
        "n_train": n,
        "nepochs": float(nepochs),
    }


def _make_generator(device: torch.device, seed: int | None) -> tuple[torch.Generator | None, torch.device]:
    """Create a PyTorch RNG generator compatible with the target device."""
    if seed is None:
        return None, device
    # MPS generators do not support all random ops (e.g. randperm/multinomial) across PyTorch builds.
    gen_device = torch.device("cpu") if device.type == "mps" else device
    generator = torch.Generator(device=gen_device)
    generator.manual_seed(seed)
    return generator, gen_device


def _randperm(
    n: int,
    *,
    device: torch.device,
    generator: torch.Generator | None,
    gen_device: torch.device,
) -> Tensor:
    """Generate a random permutation of ``0..n-1`` on ``device``."""
    if generator is None:
        return torch.randperm(n, device=device)
    perm = torch.randperm(n, generator=generator, device=gen_device)
    return perm.to(device) if gen_device != device else perm


def _assign_batch_labels(
    x_batch: Tensor,
    centroids_t: Tensor,
    neg_half_c_norm_sq: Tensor | None,
    *,
    spherical: bool,
    out_scores: Tensor | None = None,
) -> Tensor:
    """Assign each row in ``x_batch`` to its nearest centroid index."""
    if spherical:
        scores = torch.mm(x_batch, centroids_t, out=out_scores)
    else:
        assert neg_half_c_norm_sq is not None
        scores = torch.addmm(neg_half_c_norm_sq, x_batch, centroids_t, out=out_scores)
    return scores.argmax(dim=1)


def _cosine_alpha(step: int, total_steps: int, alpha0: float, alpha_min: float) -> float:
    """Compute cosine-annealed EMA step size for ``step``."""
    if total_steps <= 1:
        return alpha0
    progress = float(step) / float(total_steps - 1)
    return alpha_min + 0.5 * (alpha0 - alpha_min) * (1.0 + math.cos(math.pi * progress))


def _update_centroids_from_stats(
    centroids: Tensor,
    sums: Tensor,
    counts: Tensor,
    *,
    one_minus_alpha: float,
    spherical: bool,
) -> Tensor:
    """Update centroids in-place from EMA sufficient statistics."""
    # When alpha < 1.0, counts remains strictly positive from stationary init.
    if one_minus_alpha > 0.0:
        torch.div(sums, counts.unsqueeze(1), out=centroids)
    else:
        nonzero = counts > 0.0
        if bool(nonzero.all().item()):
            torch.div(sums, counts.unsqueeze(1), out=centroids)
        else:
            centroids[nonzero] = sums[nonzero] / counts[nonzero].unsqueeze(1)
    if spherical:
        centroids = fn.normalize(centroids, dim=-1, eps=1e-12)
    return centroids


def _validate_positive_optional(name: str, value: int | None) -> None:
    """Validate that an optional integer parameter is >= 1."""
    if value is not None and value < 1:
        raise InvalidParameterError(f"'{name}' must be >= 1, got {value}.")


class Emeans:
    """Mini-batch Exponential Moving Average (EMA) k-means clustering in PyTorch.

    Follows the algorithm and API of ``faiss.contrib.e_means.Emeans`` (Bessa et
    al., arXiv:2611.09501), while also exposing ``fit``, ``predict``, and
    ``fit_predict`` methods compatible with ``fast_pytorch_kmeans.KMeans``.
    """

    def __init__(
        self,
        d: int | None = None,
        k: int = 2,
        *,
        nepochs: float = 3.0,
        batch_size: int | None = None,
        alpha0: float | None = None,
        alpha_min_ratio: float = 0.1,
        batch_law: BatchLaw = "auto",
        spherical: bool = False,
        max_points_per_centroid: int | None = None,
        dead_cluster_threshold: float = 0.1,
        revive_dead_clusters: bool = True,
        revive_perturb_eps: float = 1e-4,
        exact_finalization: bool = True,
        seed: int | None = None,
        assign_chunk_size: int | None = None,
        verbose: int = 0,
    ) -> None:
        """Initialize an Emeans clustering estimator.

        Args:
            d: Feature dimensionality. If ``None``, inferred during ``fit()``.
            k: Number of clusters (centroids).
            nepochs: Number of passes over the training set. Defaults to ``3.0``.
            batch_size: Optional explicit mini-batch size. When ``None``, derived
                automatically via the e-means scaling law.
            alpha0: Optional explicit initial EMA step size in ``(0, 1]``. When
                ``None``, derived automatically via the e-means scaling law.
            alpha_min_ratio: Ratio of final to initial step size under cosine
                annealing. Defaults to ``0.1``.
            batch_law: Scaling-law variant (``"auto"``, ``"throughput"``, or
                ``"quality"``). Defaults to ``"auto"``.
            spherical: If ``True``, L2-normalizes vectors and centroids to the
                unit sphere (cosine / maximum inner-product clustering).
            max_points_per_centroid: Optional cap on training points per centroid
                (matching ``faiss.Kmeans``).
            dead_cluster_threshold: Cluster mass threshold (as a fraction of the
                mean cluster mass) below which a cluster is revived by splitting
                a live donor cluster. Defaults to ``0.1``.
            revive_dead_clusters: Whether to enable proportional donor-splitting
                revival for dead clusters. Defaults to ``True``.
            revive_perturb_eps: Relative perturbation scale applied symmetrically
                when splitting a donor centroid. Defaults to ``1e-4``.
            exact_finalization: Whether to finalize centroids using the exact
                last-epoch cluster means. Defaults to ``True``.
            seed: Optional random seed for deterministic execution.
            assign_chunk_size: Optional chunk size for ``assign()`` / ``predict()``.
            verbose: Verbosity level (``0`` = silent, ``>= 1`` = log summary).
        """
        _validate_positive_optional("d", d)
        _validate_positive_optional("batch_size", batch_size)
        _validate_positive_optional("max_points_per_centroid", max_points_per_centroid)
        _validate_positive_optional("assign_chunk_size", assign_chunk_size)
        if k < 1:
            raise InvalidParameterError(f"Number of clusters 'k' must be >= 1, got {k}.")
        if nepochs <= 0.0:
            raise InvalidParameterError(f"'nepochs' must be > 0, got {nepochs}.")
        if alpha0 is not None and not (0.0 < alpha0 <= 1.0):
            raise InvalidParameterError(f"'alpha0' must be in (0, 1], got {alpha0}.")
        if not (0.0 < alpha_min_ratio <= 1.0):
            raise InvalidParameterError(f"'alpha_min_ratio' must be in (0, 1], got {alpha_min_ratio}.")
        if batch_law not in ("auto", "throughput", "quality"):
            raise InvalidParameterError(
                f"Unknown batch_law '{batch_law}'. Expected 'auto', 'throughput', or 'quality'."
            )
        if dead_cluster_threshold < 0.0:
            raise InvalidParameterError(
                f"'dead_cluster_threshold' must be >= 0, got {dead_cluster_threshold}."
            )
        if revive_perturb_eps <= 0.0:
            raise InvalidParameterError(f"'revive_perturb_eps' must be > 0, got {revive_perturb_eps}.")

        self.d = d
        self.k = k
        self.nepochs = float(nepochs)
        self.batch_size = batch_size
        self.alpha0 = alpha0
        self.alpha_min_ratio = float(alpha_min_ratio)
        self.batch_law: BatchLaw = batch_law
        self.spherical = spherical
        self.max_points_per_centroid = max_points_per_centroid
        self.dead_cluster_threshold = float(dead_cluster_threshold)
        self.revive_dead_clusters = revive_dead_clusters
        self.revive_perturb_eps = float(revive_perturb_eps)
        self.exact_finalization = exact_finalization
        self.seed = seed
        self.assign_chunk_size = assign_chunk_size
        self.verbose = verbose

        self.centroids: Tensor | None = None
        self.recipe: dict[str, Any] = {}
        self.num_revivals: int = 0

    def _validate_input(self, x: Tensor) -> tuple[int, int]:
        if not isinstance(x, Tensor):
            raise InvalidTypeError(f"Expected input 'x' to be a torch.Tensor, got {type(x).__name__}.")
        if not x.is_floating_point():
            raise InvalidTypeError(f"Expected floating-point tensor for 'x', got dtype={x.dtype}.")
        if x.ndim != 2:
            raise ShapeError(f"Expected 2D tensor (n_samples, n_features), got shape {tuple(x.shape)}.")
        n, d = x.shape
        if n < 1 or d < 1:
            raise ShapeError(f"Input tensor must be non-empty, got shape {tuple(x.shape)}.")
        if self.d is not None and d != self.d:
            raise ShapeError(f"Expected feature dimension d={self.d}, got {d}.")
        return n, d

    def _compute_dtype(self, x: Tensor) -> torch.dtype:
        return torch.float64 if x.dtype == torch.float64 else torch.float32

    def _prepare_training_data(
        self,
        x: Tensor,
        compute_dtype: torch.dtype,
        *,
        generator: torch.Generator | None,
        gen_device: torch.device,
    ) -> Tensor:
        """Subsample (if configured), cast to compute dtype, and optionally normalize."""
        n = x.shape[0]
        x_train = x
        if self.max_points_per_centroid is not None:
            max_train = self.k * self.max_points_per_centroid
            if n > max_train:
                sub_idx = _randperm(n, device=x.device, generator=generator, gen_device=gen_device)[
                    :max_train
                ]
                x_train = x[sub_idx]

        x_work = x_train.to(compute_dtype) if x_train.dtype != compute_dtype else x_train
        if self.spherical:
            x_work = fn.normalize(x_work, dim=-1, eps=1e-12)
        return x_work

    def _init_centroids(
        self,
        x_train_work: Tensor,
        centroids: Tensor | None,
        *,
        generator: torch.Generator | None,
        gen_device: torch.device,
    ) -> Tensor:
        """Initialize centroids from user tensor or random distinct training points."""
        n_train, d = x_train_work.shape
        if centroids is not None:
            if centroids.shape != (self.k, d):
                raise ShapeError(
                    f"Initial centroids must have shape ({self.k}, {d}), got {tuple(centroids.shape)}."
                )
            c = centroids.to(device=x_train_work.device, dtype=x_train_work.dtype).clone()
        else:
            init_idx = _randperm(
                n_train, device=x_train_work.device, generator=generator, gen_device=gen_device
            )[: self.k]
            c = x_train_work[init_idx].clone()

        if self.spherical:
            c = fn.normalize(c, dim=-1, eps=1e-12)
        return c

    def _revive_dead_clusters(
        self,
        centroids: Tensor,
        sums: Tensor,
        counts: Tensor,
        *,
        generator: torch.Generator | None,
        gen_device: torch.device,
    ) -> int:
        """Revive underused/dead clusters by proportionally splitting live donors."""
        mean_count = counts.mean()
        if float(mean_count.item()) <= 0.0:
            return 0

        thresh = self.dead_cluster_threshold * mean_count
        if self.dead_cluster_threshold == 0.0:
            dead_indices = torch.nonzero(counts <= 0.0, as_tuple=False).squeeze(1)
        else:
            dead_indices = torch.nonzero(counts < thresh, as_tuple=False).squeeze(1)

        num_dead = int(dead_indices.numel())
        if num_dead == 0:
            return 0

        min_donor_count = max(float((2.0 * thresh).item()), 1e-12)
        live_indices = torch.nonzero(counts >= min_donor_count, as_tuple=False).squeeze(1)
        num_live = int(live_indices.numel())
        if num_live == 0:
            return 0

        weights = counts[live_indices]
        if num_live >= num_dead:
            if generator is not None and gen_device != counts.device:
                donor_pos = torch.multinomial(
                    weights.to(gen_device),
                    num_samples=num_dead,
                    replacement=False,
                    generator=generator,
                ).to(counts.device)
            else:
                donor_pos = torch.multinomial(
                    weights, num_samples=num_dead, replacement=False, generator=generator
                )
            donor_indices = live_indices[donor_pos]
            self._split_unique_donors(
                centroids,
                sums,
                counts,
                donor_indices,
                dead_indices,
                generator=generator,
                gen_device=gen_device,
            )
            return num_dead

        # More dead clusters than live donors: split up to num_live unique donors this step.
        revived_dead = dead_indices[:num_live]
        self._split_unique_donors(
            centroids,
            sums,
            counts,
            live_indices,
            revived_dead,
            generator=generator,
            gen_device=gen_device,
        )
        return num_live

    def _split_unique_donors(
        self,
        centroids: Tensor,
        sums: Tensor,
        counts: Tensor,
        donor_indices: Tensor,
        dead_indices: Tensor,
        *,
        generator: torch.Generator | None,
        gen_device: torch.device,
    ) -> None:
        """Symmetrically split each unique donor centroid into (donor, dead) children."""
        m = int(donor_indices.numel())
        d = centroids.shape[1]
        donor_centroids = centroids[donor_indices]

        if generator is not None and gen_device != centroids.device:
            direction = torch.randn((m, d), generator=generator, device=gen_device, dtype=centroids.dtype).to(
                centroids.device
            )
        else:
            direction = torch.randn(
                (m, d), generator=generator, device=centroids.device, dtype=centroids.dtype
            )
        direction = fn.normalize(direction, dim=-1, eps=1e-12)

        donor_scale = donor_centroids.norm(dim=-1, keepdim=True).clamp_min(1.0)
        delta = direction * (self.revive_perturb_eps * donor_scale)

        c_pos = donor_centroids + delta
        c_neg = donor_centroids - delta
        if self.spherical:
            c_pos = fn.normalize(c_pos, dim=-1, eps=1e-12)
            c_neg = fn.normalize(c_neg, dim=-1, eps=1e-12)

        half_counts = 0.5 * counts[donor_indices]
        counts[donor_indices] = half_counts
        counts[dead_indices] = half_counts

        centroids[donor_indices] = c_pos
        centroids[dead_indices] = c_neg

        half_counts_col = half_counts.unsqueeze(1)
        sums[donor_indices] = c_pos * half_counts_col
        sums[dead_indices] = c_neg * half_counts_col

    def _run_ema_loop(
        self,
        x_train_work: Tensor,
        c: Tensor,
        recipe: dict[str, Any],
        *,
        generator: torch.Generator | None,
        gen_device: torch.device,
    ) -> Tensor:
        """Execute mini-batch EMA updates with cosine schedule, revival, and finalization."""
        n_train, d = x_train_work.shape
        device = x_train_work.device
        compute_dtype = x_train_work.dtype

        batch_size = int(recipe["batch_size"])
        alpha0 = float(recipe["alpha0"])
        alpha_min = float(recipe["alpha_min"])
        total_steps = int(recipe["total_steps"])
        steps_per_pass = int(recipe["steps_per_pass"])

        # Stationary EMA initialization: E[n_j] = B / k.
        init_mass = float(batch_size) / float(self.k)
        counts = torch.full((self.k,), init_mass, device=device, dtype=compute_dtype)
        sums = c * init_mass

        batch_sums = torch.empty((self.k, d), device=device, dtype=compute_dtype)
        scores_buf = torch.empty((batch_size, self.k), device=device, dtype=compute_dtype)
        final_start_step = max(0, total_steps - steps_per_pass)
        final_sums = (
            torch.zeros((self.k, d), device=device, dtype=compute_dtype) if self.exact_finalization else None
        )
        final_counts = (
            torch.zeros((self.k,), device=device, dtype=compute_dtype) if self.exact_finalization else None
        )
        # Stop reviving before final-epoch accumulation so splits do not mix into finalized means.
        revive_cutoff = (
            min(int(0.85 * total_steps), final_start_step)
            if self.exact_finalization
            else int(0.85 * total_steps)
        )
        revive_interval = max(1, steps_per_pass // 4)

        perm = _randperm(n_train, device=device, generator=generator, gen_device=gen_device)
        cursor = 0

        for step in range(total_steps):
            end = cursor + batch_size
            if end <= n_train:
                batch_idx = perm[cursor:end]
                cursor = end
                if cursor == n_train and step + 1 < total_steps:
                    perm = _randperm(n_train, device=device, generator=generator, gen_device=gen_device)
                    cursor = 0
            else:
                tail = perm[cursor:]
                perm = _randperm(n_train, device=device, generator=generator, gen_device=gen_device)
                needed = batch_size - tail.numel()
                batch_idx = torch.cat((tail, perm[:needed]), dim=0)
                cursor = needed

            x_batch = x_train_work[batch_idx]
            neg_half_c_norm_sq = None if self.spherical else -0.5 * c.square().sum(dim=1)
            labels = _assign_batch_labels(
                x_batch, c.t(), neg_half_c_norm_sq, spherical=self.spherical, out_scores=scores_buf
            )

            batch_counts = torch.bincount(labels, minlength=self.k).to(compute_dtype)
            batch_sums.zero_()
            batch_sums.index_add_(0, labels, x_batch)

            if final_sums is not None and final_counts is not None and step >= final_start_step:
                final_sums.add_(batch_sums)
                final_counts.add_(batch_counts)

            alpha = _cosine_alpha(step, total_steps, alpha0, alpha_min)
            one_minus_alpha = 1.0 - alpha
            sums.mul_(one_minus_alpha).add_(batch_sums, alpha=alpha)
            counts.mul_(one_minus_alpha).add_(batch_counts, alpha=alpha)
            c = _update_centroids_from_stats(
                c, sums, counts, one_minus_alpha=one_minus_alpha, spherical=self.spherical
            )

            if self.revive_dead_clusters and 0 < step < revive_cutoff and (step % revive_interval == 0):
                self.num_revivals += self._revive_dead_clusters(
                    c, sums, counts, generator=generator, gen_device=gen_device
                )

        if final_sums is not None and final_counts is not None:
            c = _update_centroids_from_stats(
                c, final_sums, final_counts, one_minus_alpha=0.0, spherical=self.spherical
            )
        return c

    @torch.no_grad()
    def fit(self, x: Tensor, centroids: Tensor | None = None) -> Emeans:
        """Fit e-means centroids to ``x`` without returning per-sample labels.

        Args:
            x: Training data tensor of shape ``(n_samples, n_features)``.
            centroids: Optional initial centroids of shape ``(k, n_features)``.

        Returns:
            ``self`` with fitted ``self.centroids`` and ``self.recipe``.
        """
        n, d = self._validate_input(x)
        if self.k > n:
            raise InvalidParameterError(f"Cannot fit k={self.k} clusters on n={n} samples.")

        self.d = d
        self.num_revivals = 0
        compute_dtype = self._compute_dtype(x)
        generator, gen_device = _make_generator(x.device, self.seed)

        x_train_work = self._prepare_training_data(
            x, compute_dtype, generator=generator, gen_device=gen_device
        )
        n_train = x_train_work.shape[0]
        self.recipe = compute_emeans_recipe(
            n=n_train,
            d=d,
            k=self.k,
            nepochs=self.nepochs,
            batch_size=self.batch_size,
            alpha0=self.alpha0,
            alpha_min_ratio=self.alpha_min_ratio,
            batch_law=self.batch_law,
        )

        if self.k == 1:
            c = x_train_work.mean(dim=0, keepdim=True)
            if self.spherical:
                c = fn.normalize(c, dim=-1, eps=1e-12)
            self.centroids = c.to(x.dtype)
            return self

        c = self._init_centroids(x_train_work, centroids, generator=generator, gen_device=gen_device)
        c = self._run_ema_loop(x_train_work, c, self.recipe, generator=generator, gen_device=gen_device)

        self.centroids = c.to(x.dtype)
        if self.verbose >= 1:
            logger.info(
                "Emeans trained on n=%d (n_train=%d), d=%d, k=%d: batch_size=%d, alpha0=%.4f, "
                "steps=%d, revivals=%d",
                n,
                n_train,
                d,
                self.k,
                self.recipe["batch_size"],
                self.recipe["alpha0"],
                self.recipe["total_steps"],
                self.num_revivals,
            )
        return self

    @torch.no_grad()
    def assign(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Assign each row in ``x`` to its nearest fitted centroid.

        Args:
            x: Query data tensor of shape ``(n_samples, n_features)``.

        Returns:
            Tuple ``(distances, labels)`` where:
            - ``distances`` has shape ``(n_samples,)`` containing squared
              Euclidean distances (when ``spherical=False``) or cosine
              similarities (when ``spherical=True``).
            - ``labels`` has shape ``(n_samples,)`` and dtype ``torch.long``.

        Raises:
            RuntimeError: If called before ``fit()`` / ``train()``.
        """
        if self.centroids is None:
            raise RuntimeError("Emeans model must be fitted via fit() or train() before calling assign().")

        n, _ = self._validate_input(x)
        compute_dtype = self._compute_dtype(x)
        c = self.centroids.to(device=x.device, dtype=compute_dtype)
        c_t = c.t()
        neg_half_c_norm_sq = None if self.spherical else -0.5 * c.square().sum(dim=1)

        if self.assign_chunk_size is not None:
            chunk_size = min(n, self.assign_chunk_size)
        else:
            chunk_size = min(n, max(1, _DEFAULT_SCORE_MATRIX_ELEMENTS // max(self.k, 1)))

        if chunk_size >= n:
            x_work = x.to(compute_dtype) if x.dtype != compute_dtype else x
            if self.spherical:
                x_work = fn.normalize(x_work, dim=-1, eps=1e-12)
                scores = torch.mm(x_work, c_t)
                max_scores, labels = scores.max(dim=1)
                return max_scores.to(x.dtype), labels

            assert neg_half_c_norm_sq is not None
            scores = torch.addmm(neg_half_c_norm_sq, x_work, c_t)
            max_scores, labels = scores.max(dim=1)
            sq_dists = (x_work.square().sum(dim=1) - 2.0 * max_scores).clamp_min_(0.0)
            return sq_dists.to(x.dtype), labels

        distances = torch.empty((n,), device=x.device, dtype=x.dtype)
        labels = torch.empty((n,), device=x.device, dtype=torch.long)

        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            x_chunk = x[start:end]
            x_work = x_chunk.to(compute_dtype) if x_chunk.dtype != compute_dtype else x_chunk
            if self.spherical:
                x_work = fn.normalize(x_work, dim=-1, eps=1e-12)
                scores = torch.mm(x_work, c_t)
                max_scores, chunk_labels = scores.max(dim=1)
                distances[start:end] = max_scores.to(x.dtype)
                labels[start:end] = chunk_labels
            else:
                assert neg_half_c_norm_sq is not None
                scores = torch.addmm(neg_half_c_norm_sq, x_work, c_t)
                max_scores, chunk_labels = scores.max(dim=1)
                sq_dists = (x_work.square().sum(dim=1) - 2.0 * max_scores).clamp_min_(0.0)
                distances[start:end] = sq_dists.to(x.dtype)
                labels[start:end] = chunk_labels

        return distances, labels

    @torch.no_grad()
    def predict(self, x: Tensor) -> Tensor:
        """Predict nearest cluster index for each sample in ``x``.

        Args:
            x: Query data tensor of shape ``(n_samples, n_features)``.

        Returns:
            1D ``torch.long`` tensor of cluster assignments.
        """
        if self.centroids is None:
            raise RuntimeError("Emeans model must be fitted via fit() or train() before calling predict().")

        n, _ = self._validate_input(x)
        compute_dtype = self._compute_dtype(x)
        c = self.centroids.to(device=x.device, dtype=compute_dtype)
        c_t = c.t()
        neg_half_c_norm_sq = None if self.spherical else -0.5 * c.square().sum(dim=1)

        if self.assign_chunk_size is not None:
            chunk_size = min(n, self.assign_chunk_size)
        else:
            chunk_size = min(n, max(1, _DEFAULT_SCORE_MATRIX_ELEMENTS // max(self.k, 1)))

        if chunk_size >= n:
            x_work = x.to(compute_dtype) if x.dtype != compute_dtype else x
            if self.spherical:
                x_work = fn.normalize(x_work, dim=-1, eps=1e-12)
            return _assign_batch_labels(x_work, c_t, neg_half_c_norm_sq, spherical=self.spherical)

        labels = torch.empty((n,), device=x.device, dtype=torch.long)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            x_chunk = x[start:end]
            x_work = x_chunk.to(compute_dtype) if x_chunk.dtype != compute_dtype else x_chunk
            if self.spherical:
                x_work = fn.normalize(x_work, dim=-1, eps=1e-12)
            labels[start:end] = _assign_batch_labels(
                x_work, c_t, neg_half_c_norm_sq, spherical=self.spherical
            )
        return labels

    @torch.no_grad()
    def train(self, x: Tensor, *, init_centroids: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Train e-means and return ``(centroids, labels)`` (Faiss-compatible API).

        Args:
            x: Training data tensor of shape ``(n_samples, n_features)``.
            init_centroids: Optional initial centroids of shape ``(k, n_features)``.

        Returns:
            Tuple ``(centroids, labels)``.
        """
        self.fit(x, centroids=init_centroids)
        assert self.centroids is not None
        labels = self.predict(x)
        return self.centroids, labels

    @torch.no_grad()
    def fit_predict(self, x: Tensor, centroids: Tensor | None = None) -> Tensor:
        """Fit e-means centroids and return cluster labels for ``x``.

        Args:
            x: Training data tensor of shape ``(n_samples, n_features)``.
            centroids: Optional initial centroids of shape ``(k, n_features)``.

        Returns:
            1D ``torch.long`` tensor of cluster assignments.
        """
        self.fit(x, centroids=centroids)
        return self.predict(x)


def cluster_by_emeans(
    data: Tensor,
    n_clusters: int = 2,
    preprocessing: Callable[[Tensor], Tensor] | None = None,
    *,
    nepochs: float = 3.0,
    batch_law: BatchLaw = "auto",
    spherical: bool = False,
    seed: int | None = None,
) -> Tensor:
    """Cluster rows of ``data`` using e-means.

    Drop-in clustering callable compatible with ``learn_spn`` and
    ``learn_prometheus`` ``clustering_method`` hooks.

    Args:
        data: 2D tensor of shape ``(n_samples, n_features)``.
        n_clusters: Number of clusters. Defaults to ``2``.
        preprocessing: Optional transform applied to ``data`` before clustering.
        nepochs: Number of passes over ``data``. Defaults to ``3.0``.
        batch_law: Batch-size scaling law (``"auto"``, ``"throughput"``, or
            ``"quality"``).
        spherical: Whether to use spherical (cosine) e-means.
        seed: Optional random seed.

    Returns:
        1D ``torch.long`` tensor of cluster labels of length ``n_samples``.
    """
    clustering_data = preprocessing(data) if preprocessing is not None else data
    model = Emeans(
        d=clustering_data.shape[1],
        k=n_clusters,
        nepochs=nepochs,
        batch_law=batch_law,
        spherical=spherical,
        seed=seed,
    )
    return model.fit_predict(clustering_data)
