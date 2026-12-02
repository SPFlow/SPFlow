# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).


## [Unreleased]

## [1.2.0] - 2026-12-02

### Added
- Added Membership Circuits in `spflow.zoo.mc`: the `MembershipCircuit` wrapper and the `membership_pvalues` function test for every data row whether it is a sample of a circuit and return a p-value, with combination rules for sum and product nodes (arithmetic mean, Fisher, Simes, Bonferroni, harmonic mean variants, maximum), exact, mid-p and randomized p-values at discrete leaves, marginal handling of missing values, and goodness-of-fit tests on the resulting p-values.
- Added convenience re-exports of the high-level zoo models (`AutoencodingPC`, `ConvPc`, `Einet`, `NaiveBayes`, `RatSPN`, `SOCS`, `ExpSOCS`, `SOSModel`, `ExpSOSModel`) from `spflow.zoo`, so they can be imported directly, e.g. `from spflow.zoo import RatSPN`.

### Changed
- `rdc` now computes in float64 regardless of the input dtype and returns a float64 tensor. It previously ran in float32 despite `partition_by_rdc` switching the default dtype, which made RDC estimates much noisier than the reference implementation. Together with the RDC fixes below, structures learned with RDC-based partitioning (`learn_spn`, `learn_prometheus(similarity="rdc")`) may differ from earlier versions, substantially so on discrete data.

### Removed
- Removed the internal helpers `cca_loop`, `cca_loop_np` and `rankdata_ordinal` from `spflow.utils.rdc`.

### Fixed
- Fixed sum weights possibly becoming NaN during EM-based optimization
- Fixed `rdc` (and therefore `learn_spn` and `learn_prometheus(similarity="rdc")`) crashing with `max(): Expected reduction dim to be specified` on perfectly dependent features, e.g. duplicated discrete columns. `rdc_np` with `n > 1` now aggregates its own runs instead of calling the torch implementation.
- Fixed `rdc` judging independent discrete features as strongly dependent: tied values were ranked by row order, so e.g. two independent binary features got an RDC of about 0.87 and `learn_spn` and `learn_prometheus(similarity="rdc")` almost never separated binary features. The copula transformation is now the empirical CDF, as in the RDC paper.
- Fixed spurious RDC values close to 1 for discrete features with few values and for constant features. Canonical correlations are now computed from the numerical column space of the random features, as R's `cancor` does in the paper's reference implementation, instead of a binary search over the number of projections. Constant features now have an RDC of 0.
- Fixed `rdc` failing on multi-column inputs and `rdc_np` failing when `x` and `y` have different numbers of columns.
- Fixed `learn_spn` and `learn_prometheus` dropping leaf hyperparameters when instantiating leaf templates on scope partitions (e.g. Categorical `K`, Binomial `total_count`, Uniform bounds), which made them fail for any leaf with required constructor arguments. Leaf templates with more than one repetition are now rejected explicitly instead of being reduced to one. Added `LeafModule.instantiate_for_scope` for creating an untrained leaf with the same configuration over a sub-scope.
- Fixed Bernoulli and Geometric MLE/EM updates letting the success probability reach exactly 1.0, which stored infinite logits and turned log-likelihoods and sum weights NaN during EM; the estimate now stays strictly below 1.
- Fixed `expectation_maximization` iterating forever once the log-likelihood became NaN; both EM entry points now raise the new `spflow.exceptions.NumericalInstabilityError` on a NaN or infinite log-likelihood.

## [1.1.0] - 2026-03-08

### Added
- Added the `spflow.zoo.NaiveBayes` model for density estimation and classification, including configurable class priors and classifier-compatible posterior training outputs.

### Changed
- Improved einsum-layer log-likelihood performance and reduced peak memory usage, with A100 benchmarks showing 3.38x to 4.71x speedups on the main workloads and peak allocated memory dropping from 2491.656 MB to 1435.656 MB or from 2339.656 MB to 803.656 MB depending on shape.
- Simplified `PiecewiseLinear` runtime paths to the packed vectorized implementation, with CPU log-likelihood benchmarks improving by 5.3x to 30.7x, GPU log-likelihood improving by 168.4x to 4431.5x, CPU sampling improving by 3.5x to 9.2x, and GPU sampling improving by 11.7x to 15.0x on the recorded workloads.
- Optimized histogram `log_prob` to lower allocations and improve throughput, with CPU benchmarks improving from 0.094 ms to 0.041 ms on the small case and from 7.201 ms to 1.302 ms on the large case, while A100 peak allocated memory dropped from 10.380 MB to 4.148 MB on the target workload and from 31.135 MB to 12.419 MB on the large workload.
- Reused cached classification forwards in gradient descent so `log_posterior` and `log_likelihood` share traversals during training and validation, improving CPU train and validation times by roughly 1.66x to 1.92x, GPU train times by up to 1.81x, and reducing GPU peak allocation from 59.23 MB to 41.52 MB on the target workload.
- Removed the legacy factorize routing path in RAT sampling to reduce allocation overhead and improve throughput, with CPU workloads improving by 1.04x to 1.18x, GPU workloads improving by 1.08x to 2.94x, and GPU peak allocated memory dropping from 4378.008 MB to 811.259 MB on the largest recorded case.

### Fixed
- Removed unnecessary `retain_graph` overhead in expectation-maximization while preserving the cached likelihood gradients needed by the M-step, reducing GPU peak allocation from 488.2 MB to 430.8 MB on the target full-batch workload and from 3040.8 MB to 2688.5 MB on the large full-batch workload while keeping runtime approximately neutral overall.

## [1.0.2] - 2026-03-07

### Fixed
- Fixed CUDA/default-device bugs across learning, inference, and zoo modules so the full pytest suite now passes on GPU hosts with a CUDA default device.
- Corrected device handling for one-hot conversion, learned leaf instantiation, leaf likelihood evaluation, and inferred discrete domains on non-CPU devices.
- Fixed device-compatible generator usage in APC, CNet, and SOS training/build paths.
- Fixed PIC/QPC materialization, tensorized execution, functional sharing, and weighted-sum paths to keep CUDA computations device-consistent.
- Updated sklearn wrapper defaults and related doctest/test expectations to follow the active torch device.

## [1.0.1] - 2026-03-07

### Fixed
- Corrected the published package contents so PyPI distributions only ship the runtime `spflow` package instead of also including repository-only files such as `tests/`, `docs/`, and `scripts`.
- Added the `py.typed` marker to the published wheel so the typed package metadata matches the actual distribution contents.

## [1.0.0] - 2026-03-04

This is a complete rewrite of SPFlow using a modular PyTorch-based design, providing significant performance improvements and GPU acceleration (read [README.md](README.md) and the documentation at [spflow.github.io](https://spflow.github.io) for more details).

### Legacy Support
- The previous non-PyTorch version of SPFlow remains available as `spflow==0.0.48` on PyPI and via the `legacy` branch in the repository.


[Unreleased]: https://github.com/SPFlow/SPFlow/compare/v1.2.0...HEAD
[1.2.0]: https://github.com/SPFlow/SPFlow/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/SPFlow/SPFlow/compare/v1.0.2...v1.1.0
[1.0.2]: https://github.com/SPFlow/SPFlow/compare/v1.0.1...v1.0.2
[1.0.1]: https://github.com/SPFlow/SPFlow/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/SPFlow/SPFlow/releases/tag/v1.0.0
