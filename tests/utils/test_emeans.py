"""Unit tests for the pure-PyTorch e-means implementation."""

from __future__ import annotations

import math

import pytest
import torch

from spflow.exceptions import InvalidParameterError, InvalidTypeError, ShapeError
from spflow.utils.emeans import Emeans, cluster_by_emeans, compute_emeans_recipe


def _make_gaussian_blobs(
    *,
    n_per_cluster: int,
    centers: torch.Tensor,
    std: float = 0.2,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    k, d = centers.shape
    points = []
    true_labels = []
    for idx in range(k):
        noise = torch.randn((n_per_cluster, d), generator=gen, dtype=centers.dtype) * std
        points.append(centers[idx].unsqueeze(0) + noise)
        true_labels.append(torch.full((n_per_cluster,), idx, dtype=torch.long))
    x = torch.cat(points, dim=0)
    y = torch.cat(true_labels, dim=0)
    perm = torch.randperm(x.shape[0], generator=gen)
    return x[perm], y[perm]


def _mse(x: torch.Tensor, centroids: torch.Tensor, labels: torch.Tensor) -> float:
    return float((x - centroids[labels]).square().sum(dim=1).mean().item())


def test_compute_emeans_recipe_auto_law_and_scaling():
    """Auto batch law selects quality for d<=16 and throughput for d>16."""
    recipe_low_d = compute_emeans_recipe(n=100_000, d=16, k=256, nepochs=3.0, batch_law="auto")
    recipe_high_d = compute_emeans_recipe(n=100_000, d=128, k=256, nepochs=3.0, batch_law="auto")

    assert recipe_low_d["batch_law"] == "quality"
    assert recipe_high_d["batch_law"] == "throughput"
    # Quality batch law uses ~8x smaller batch sizes than throughput.
    assert recipe_high_d["batch_size"] == 8 * recipe_low_d["batch_size"]
    assert 1e-4 <= recipe_low_d["alpha0"] <= 1.0
    assert 1e-4 <= recipe_high_d["alpha0"] <= 1.0
    assert math.isclose(recipe_high_d["alpha_min"], 0.1 * recipe_high_d["alpha0"])


def test_compute_emeans_recipe_overrides_and_validation():
    """Manual recipe overrides are honored and invalid parameters raise errors."""
    recipe = compute_emeans_recipe(
        n=500, d=32, k=8, nepochs=4.0, batch_size=128, alpha0=0.25, alpha_min_ratio=0.2
    )
    assert recipe["batch_size"] == 128
    assert recipe["alpha0"] == pytest.approx(0.25)
    assert recipe["alpha_min"] == pytest.approx(0.05)

    with pytest.raises(InvalidParameterError):
        compute_emeans_recipe(n=0, d=8, k=1)
    with pytest.raises(InvalidParameterError):
        compute_emeans_recipe(n=10, d=8, k=11)
    with pytest.raises(InvalidParameterError):
        compute_emeans_recipe(n=100, d=8, k=4, nepochs=0.0)
    with pytest.raises(InvalidParameterError):
        compute_emeans_recipe(n=100, d=8, k=4, batch_law="invalid")  # type: ignore[arg-type]


def test_emeans_recovers_well_separated_clusters():
    """Emeans accurately recovers well-separated Gaussian blobs."""
    centers = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0, 0.0],
            [0.0, 10.0, 0.0, 0.0],
            [10.0, 10.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    x, true_labels = _make_gaussian_blobs(n_per_cluster=400, centers=centers, std=0.25, seed=42)

    em = Emeans(d=4, k=4, nepochs=5.0, seed=7)
    centroids, labels = em.train(x)

    assert centroids.shape == (4, 4)
    assert labels.shape == (x.shape[0],)
    assert labels.dtype == torch.long
    assert torch.equal(labels, em.predict(x))

    # Each ground-truth cluster maps cleanly to a unique predicted cluster.
    mapped = set()
    for gt in range(4):
        cluster_preds = labels[true_labels == gt]
        dominant = int(torch.mode(cluster_preds).values.item())
        purity = float((cluster_preds == dominant).float().mean().item())
        assert purity > 0.99
        mapped.add(dominant)
    assert len(mapped) == 4


def test_emeans_assign_distances_exact_and_chunked():
    """Chunked and unchunked assign() return exact squared L2 distances."""
    gen = torch.Generator().manual_seed(123)
    x = torch.randn((250, 12), generator=gen)

    em_full = Emeans(d=12, k=8, nepochs=3.0, seed=0)
    em_full.fit(x)
    dists_full, labels_full = em_full.assign(x)

    em_chunked = Emeans(d=12, k=8, nepochs=3.0, seed=0, assign_chunk_size=37)
    em_chunked.fit(x)
    dists_chunked, labels_chunked = em_chunked.assign(x)

    assert torch.equal(labels_full, labels_chunked)
    assert torch.allclose(dists_full, dists_chunked, atol=1e-5)

    assert em_full.centroids is not None
    expected_dists = (x - em_full.centroids[labels_full]).square().sum(dim=1)
    assert torch.allclose(dists_full, expected_dists, atol=1e-4)
    assert torch.equal(labels_full, em_chunked.predict(x))


def test_emeans_dead_cluster_revival():
    """Proportional donor splitting revives dead centroids and lowers MSE."""
    centers = torch.tensor(
        [
            [-8.0, 0.0, 0.0, 0.0],
            [0.0, 8.0, 0.0, 0.0],
            [8.0, 0.0, 0.0, 0.0],
            [0.0, -8.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    x, _ = _make_gaussian_blobs(n_per_cluster=300, centers=centers, std=0.25, seed=11)

    # Deliberately place 3 of the 4 initial centroids far away so they start dead.
    bad_init = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],
            [500.0, 500.0, 500.0, 500.0],
            [600.0, 600.0, 600.0, 600.0],
            [700.0, 700.0, 700.0, 700.0],
        ],
        dtype=torch.float32,
    )

    em_revive = Emeans(d=4, k=4, nepochs=6.0, revive_dead_clusters=True, seed=0)
    c_revive, l_revive = em_revive.train(x, init_centroids=bad_init)

    em_no_revive = Emeans(d=4, k=4, nepochs=6.0, revive_dead_clusters=False, seed=0)
    c_no_revive, l_no_revive = em_no_revive.train(x, init_centroids=bad_init)

    assert em_revive.num_revivals > 0
    assert torch.unique(l_revive).numel() == 4
    assert _mse(x, c_revive, l_revive) < 0.1 * _mse(x, c_no_revive, l_no_revive)


def test_emeans_spherical_mode():
    """Spherical mode normalizes centroids and clusters by direction."""
    centers = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    x, true_labels = _make_gaussian_blobs(n_per_cluster=300, centers=centers, std=0.05, seed=5)
    # Rescale norms wildly to ensure clustering relies on direction, not magnitude.
    scales = torch.linspace(0.5, 50.0, x.shape[0]).unsqueeze(1)
    x_scaled = x * scales

    em = Emeans(d=3, k=3, nepochs=5.0, spherical=True, seed=1)
    centroids, labels = em.train(x_scaled)

    norms = centroids.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    sims, assign_labels = em.assign(x_scaled)
    assert torch.equal(labels, assign_labels)
    assert float(sims.mean().item()) > 0.99

    mapped = {int(torch.mode(labels[true_labels == gt]).values.item()) for gt in range(3)}
    assert len(mapped) == 3


def test_emeans_determinism_dtypes_k1_and_subsampling():
    """Emeans is deterministic with seed and supports k=1, subsampling, and dtypes."""
    gen = torch.Generator().manual_seed(99)
    x = torch.randn((400, 10), generator=gen)

    em1 = Emeans(d=10, k=6, nepochs=3.0, seed=1234)
    c1, l1 = em1.train(x)
    em2 = Emeans(d=10, k=6, nepochs=3.0, seed=1234)
    c2, l2 = em2.train(x)
    assert torch.equal(c1, c2)
    assert torch.equal(l1, l2)

    # Single-cluster fast path.
    em_k1 = Emeans(k=1, nepochs=2.0, seed=0)
    c_k1, l_k1 = em_k1.train(x)
    assert torch.allclose(c_k1, x.mean(dim=0, keepdim=True), atol=1e-5)
    assert torch.equal(l_k1, torch.zeros(x.shape[0], dtype=torch.long))

    # Subsampling via max_points_per_centroid still assigns all n samples.
    em_sub = Emeans(k=4, nepochs=2.0, max_points_per_centroid=25, seed=0)
    c_sub, l_sub = em_sub.train(x)
    assert em_sub.recipe["n_train"] == 100
    assert c_sub.shape == (4, 10)
    assert l_sub.shape == (400,)

    # Dtype preservation (float64 and bfloat16).
    for dtype in (torch.float64, torch.bfloat16):
        x_cast = x.to(dtype)
        em_dt = Emeans(k=4, nepochs=2.0, seed=0)
        c_dt, l_dt = em_dt.train(x_cast)
        assert c_dt.dtype == dtype
        assert l_dt.dtype == torch.long


def test_cluster_by_emeans_and_validation_errors():
    """Helper wrapper supports preprocessing and rejects invalid inputs."""
    gen = torch.Generator().manual_seed(7)
    x = torch.randn((200, 6), generator=gen)

    labels = cluster_by_emeans(x, n_clusters=4, seed=0)
    assert labels.shape == (200,)
    assert labels.dtype == torch.long

    called = {"flag": False}

    def preprocess(t: torch.Tensor) -> torch.Tensor:
        called["flag"] = True
        return t * 2.0

    labels_pre = cluster_by_emeans(x, n_clusters=4, preprocessing=preprocess, seed=0)
    assert called["flag"]
    assert labels_pre.shape == (200,)

    em = Emeans(d=6, k=4)
    with pytest.raises(RuntimeError):
        em.predict(x)
    with pytest.raises(RuntimeError):
        em.assign(x)
    with pytest.raises(InvalidTypeError):
        em.fit(torch.randint(0, 10, (50, 6)))
    with pytest.raises(ShapeError):
        em.fit(torch.randn(50))
    with pytest.raises(ShapeError):
        em.fit(torch.randn(50, 5))
    with pytest.raises(InvalidParameterError):
        Emeans(k=100).fit(torch.randn(20, 6))
