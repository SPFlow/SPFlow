"""Benchmark pure-PyTorch Emeans against fast_pytorch_kmeans locally."""

from __future__ import annotations

import argparse
import gc
import statistics
import time
from dataclasses import dataclass

import torch
from fast_pytorch_kmeans import KMeans as FastPyTorchKMeans

from spflow.utils.emeans import BatchLaw, Emeans


@dataclass(frozen=True)
class Workload:
    """Clustering benchmark workload specification."""

    name: str
    n: int
    d: int
    k: int


WORKLOADS: list[Workload] = [
    Workload("learnspn-small", n=1_000, d=16, k=2),
    Workload("learnspn-med", n=10_000, d=32, k=4),
    Workload("piecewise-k32", n=10_000, d=16, k=32),
    Workload("piecewise-k64", n=25_000, d=32, k=64),
    Workload("embed-k128", n=20_000, d=64, k=128),
    Workload("embed-k256", n=50_000, d=64, k=256),
    Workload("embed-k512", n=50_000, d=128, k=512),
]


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _make_data(n: int, d: int, k: int, *, distribution: str, device: torch.device, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if distribution == "mixture":
        centers = torch.randn((k, d), generator=gen, dtype=torch.float32) * 3.0
        assignments = torch.randint(0, k, (n,), generator=gen)
        noise = torch.randn((n, d), generator=gen, dtype=torch.float32)
        x = centers[assignments] + noise
    elif distribution == "embeddings":
        # Correlated low-rank + residual continuous distribution (typical of embeddings/tabular data).
        rank = max(2, min(d // 2, 16))
        z = torch.randn((n, rank), generator=gen, dtype=torch.float32)
        proj = torch.randn((rank, d), generator=gen, dtype=torch.float32) / (rank**0.5)
        x = z @ proj + 0.3 * torch.randn((n, d), generator=gen, dtype=torch.float32)
    else:
        raise ValueError(f"Unknown distribution: {distribution}")
    return x.to(device)


def _compute_mse(x: torch.Tensor, centroids: torch.Tensor, labels: torch.Tensor) -> float:
    return float((x - centroids[labels]).square().sum(dim=1).mean().item())


def _benchmark_method(
    fn,
    *,
    device: torch.device,
    warmup: int,
    repeats: int,
) -> tuple[float, float, int]:
    for _ in range(warmup):
        fn()
        _sync(device)

    times_ms: list[float] = []
    last_mse = 0.0
    last_active = 0
    for _ in range(repeats):
        gc.collect()
        _sync(device)
        t0 = time.perf_counter()
        mse, active = fn()
        _sync(device)
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)
        last_mse = mse
        last_active = active

    return statistics.median(times_ms), last_mse, last_active


def main() -> None:
    """Run the Emeans vs fast_pytorch_kmeans benchmark suite."""
    parser = argparse.ArgumentParser(description="Benchmark Emeans vs fast_pytorch_kmeans.")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--distribution", type=str, default="embeddings", choices=["embeddings", "mixture"])
    parser.add_argument("--nepochs", type=float, default=3.0)
    parser.add_argument("--batch-law", type=str, default="auto", choices=["auto", "throughput", "quality"])
    parser.add_argument("--kmeans-max-iter", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device(args.device)
    batch_law: BatchLaw = args.batch_law

    print(
        f"Benchmarking on device={device} (torch={torch.__version__}, threads={torch.get_num_threads()}) | "
        f"dist={args.distribution} | Emeans(nepochs={args.nepochs}, batch_law={batch_law}) vs "
        f"fast_pytorch_kmeans(max_iter={args.kmeans_max_iter})"
    )
    print()
    header = (
        f"{'Workload':<15} {'Shape (N,D,K)':<18} "
        f"{'FKM ms':>9} {'EM ms':>9} {'Speedup':>9} "
        f"{'FKM MSE':>10} {'EM MSE':>10} {'MSE Ratio':>10} "
        f"{'Active (FKM/EM)':>16} {'Recipe (B, steps)'}"
    )
    print(header)
    print("-" * len(header))

    for wl in WORKLOADS:
        x = _make_data(wl.n, wl.d, wl.k, distribution=args.distribution, device=device, seed=args.seed)

        def run_fkm() -> tuple[float, int]:
            torch.manual_seed(args.seed)
            km = FastPyTorchKMeans(
                n_clusters=wl.k,
                max_iter=args.kmeans_max_iter,
                mode="euclidean",
                verbose=0,
            )
            labels = km.fit_predict(x)
            mse = _compute_mse(x, km.centroids, labels)
            active = int(torch.unique(labels).numel())
            return mse, active

        recipe_holder: dict[str, int] = {}

        def run_emeans() -> tuple[float, int]:
            em = Emeans(
                d=wl.d,
                k=wl.k,
                nepochs=args.nepochs,
                batch_law=batch_law,
                seed=args.seed,
            )
            centroids, labels = em.train(x)
            recipe_holder["B"] = int(em.recipe["batch_size"])
            recipe_holder["steps"] = int(em.recipe["total_steps"])
            mse = _compute_mse(x, centroids, labels)
            active = int(torch.unique(labels).numel())
            return mse, active

        fkm_ms, fkm_mse, fkm_active = _benchmark_method(
            run_fkm, device=device, warmup=args.warmup, repeats=args.repeats
        )
        em_ms, em_mse, em_active = _benchmark_method(
            run_emeans, device=device, warmup=args.warmup, repeats=args.repeats
        )

        speedup = fkm_ms / em_ms if em_ms > 0 else float("inf")
        mse_ratio = em_mse / fkm_mse if fkm_mse > 0 else float("nan")
        shape_str = f"({wl.n},{wl.d},{wl.k})"
        active_str = f"{fkm_active}/{em_active} (/{wl.k})"
        recipe_str = f"B={recipe_holder['B']}, steps={recipe_holder['steps']}"

        print(
            f"{wl.name:<15} {shape_str:<18} "
            f"{fkm_ms:>9.2f} {em_ms:>9.2f} {speedup:>8.2f}x "
            f"{fkm_mse:>10.2f} {em_mse:>10.2f} {mse_ratio:>10.4f} "
            f"{active_str:>16} {recipe_str}"
        )


if __name__ == "__main__":
    main()
