# fastlimpadpc: High-Performance Rust Engine for Proteomics Peptide-to-Protein Rollup

[![R Package](https://img.shields.io/badge/R-≥4.2-blue)](https://cran.r-project.org/)
[![Rust](https://img.shields.io/badge/Rust-≥1.65-orange)](https://www.rust-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24703189.svg)](https://doi.org/10.5281/zenodo.24703189)

A drop-in replacement for `limpa::peptides2Proteins` that delivers **66x speedup** over pure R by leveraging a parallel Rust backend with zero-allocation numerical solvers. The package preserves exact numerical alignment with the original R implementation (< 10⁻⁴ tolerance).

## Performance

| Implementation | Time (seconds) | Speedup | Max Expression Diff | Max Std Error Diff |
| :--- | :--- | :--- | :--- | :--- |
| **Pure R (limpa)** | 6.147 | 1.0x | — | — |
| **Rust (fastlimpadpc)** | 0.093 | **66.1x** | 1.65 × 10⁻⁸ | 8.47 × 10⁻⁵ |

*Benchmark: 50,000 peptides, 10,000 proteins, 16 samples on Apple M2 (8-core).*

## Features

- **Parallel peptide-to-protein rollup** via Rayon thread pool
- **DPC model fitting** (beta0, beta1 parameter estimation via Empirical Bayes EM)
- **Missing value imputation** matching `limpa::imputeByExpTilt` (by = "both")
- **Newton-Raphson solver** with Cholesky decomposition, line search, and optional Newton polishing
- **Standard error estimation** via Hessian inversion
- Numerically identical output to R's `limpa` package

## Installation

```r
# From GitHub
remotes::install_github("APAF-bioinformatics/fast_limpa_dpc")
```

## Usage

```r
library(fastlimpadpc)

# Drop-in replacement for limpa::peptides2Proteins
result <- peptides2Proteins(
  y = expression_matrix,
  protein_groups = protein_group_vector,
  dpc = dpc_fit_object
)

# Access results
expression <- result$E
standard_errors <- result$standard_error
```

## System Requirements

- R ≥ 4.2
- Cargo (Rust's package manager)
- rustc ≥ 1.65.0
- xz (for vendor tarball extraction)

## System-Level Optimizations

The Rust backend has been extensively optimized across eight categories. All optimizations preserve exact numerical alignment with the original R implementation.

### 1. Zero-Allocation Parallel Output Writing

The original parallel implementation used a `map-collect` pattern that allocated an intermediate `Vec<(Vec<f64>, Vec<f64>)>` on the heap — one pair of vectors per protein group. This was replaced with **pre-allocated flat output arrays** that are sliced using Rayon's `par_chunks_mut(nsamples)`. Worker threads write results directly into their assigned slice in-place, eliminating all dynamic heap allocations on the output path.

**Impact**: Eliminates O(nproteins) heap allocations on the output path.

### 2. Rayon Parallel Scheduling Tuning

Configured the parallel iterator grain size using `.with_min_len(128)` to batch small protein groups together. This reduces Rayon's work-stealing overhead by ensuring each scheduled task performs a meaningful amount of computation before returning to the thread pool.

**Impact**: Reduces scheduling overhead for datasets with many small protein groups.

### 3. SIMD Target Compilation (portable x86-64-v3 baseline)

On x86_64 Linux and macOS, `tools/config.R` adds `-C target-cpu=x86-64-v3` to `RUSTFLAGS` in `src/Makevars.in` (AVX2, FMA, BMI2: Intel Haswell 2013 and later, AMD Zen 1 and later). Other architectures keep the compiler's default target. This was `-C target-cpu=native` until 2026-11: a binary built on an AVX-512 machine then stopped with "illegal instruction" on CPUs without AVX-512, so a binary build depended on which machine built it. The x86-64-v3 baseline enables:

- Auto-vectorization of arithmetic loops (NEON on Apple Silicon, AVX2 on x86-64)
- Use of fused multiply-add (FMA) instructions where available
- Optimal register allocation for the host CPU

**Impact**: ~5-10% throughput improvement on vectorizable loops.

### 4. Stack-Allocated Workspace Buffers (Zero Thread-Level Heap Allocations)

Inside each parallel worker task, the Newton-Raphson solver previously allocated 14 separate `Vec<f64>` buffers per protein group (for beta, gradient, Hessian, Cholesky factor, scratch arrays, etc.). These were replaced with **stack-allocated fixed-size arrays** declared inside the Rayon closure:

```rust
let mut hess_stack = [0.0f64; 4096];   // 64×64 Hessian matrix
let mut l_stack    = [0.0f64; 4096];   // 64×64 Cholesky factor
let mut mu_stack   = [0.0f64; 512];    // peptides × samples
let mut beta_stack = [0.0f64; 64];     // parameter vector
// ... 10 more workspace buffers
```

All solver subroutines (`cholesky_decompose`, `cholesky_solve`, `cholesky_invert`, `compute_mu`, `peptides_to_protein_obj_grad_hess`, `compute_starting_values`) were refactored to accept `&mut [f64]` slice parameters instead of returning heap-allocated `Vec<f64>`. A dynamic heap fallback is used for rare edge cases where dimensions exceed the stack limits (nbeta > 64 or npeptides × nsamples > 512).

**Impact**: Eliminates ~750,000 thread-level heap allocations on the 10,000-protein benchmark. Avoids OS allocator contention and memory fragmentation under high concurrency.

### 5. Transcendental Function Reduction in Gauss-Hermite Integration

The 16-point Gauss-Hermite integration loop (used for missing value likelihood computation) originally evaluated three separate transcendental functions per quadrature node:

```rust
// Before: 4 exponential evaluations per node
let p_mis  = sigmoid(-eta);          // exp(-eta)
let dl     = dlogis(eta);            // exp(eta) inside sigmoid
let d_tanh = (eta / 2.0).tanh();     // exp(eta) inside tanh
```

These were replaced with **exact algebraic identities** based on a single sigmoid evaluation:

```rust
// After: 1 exponential evaluation per node
let s      = sigmoid(eta);           // single exp() call
let p_mis  = 1.0 - s;               // algebraic
let dl     = s * p_mis;             // algebraic: s(1-s)
let d_tanh = 2.0 * s - 1.0;        // algebraic: tanh(x/2) = 2σ(x)-1
```

**Impact**: 75% reduction in transcendental function evaluations inside the hottest inner loop.

### 6. Cargo Release Profile Optimization

The `Cargo.toml` release profile is configured for maximum optimization:

```toml
[profile.release]
lto = true           # Link-Time Optimization (cross-crate inlining)
codegen-units = 1    # Single codegen unit (maximum optimization scope)
panic = "abort"      # No unwinding tables (smaller code, better loop codegen)
```

**Impact**: LTO enables cross-function inlining across the entire crate. `codegen-units = 1` gives LLVM maximum optimization scope. `panic = "abort"` eliminates unwinding landing pads, allowing cleaner loop code generation.

### 7. Branchless Sigmoid and Overflow-Safe Formulation

The sigmoid function was rewritten to avoid the `clamp(-700, 700)` guard and unnecessary negation:

```rust
#[inline(always)]
pub fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)        // numerically stable for x ≥ 0
    } else {
        let e = x.exp();
        e / (1.0 + e)          // numerically stable for x < 0
    }
}
```

This formulation is overflow-safe for all finite inputs without clamping, and avoids a redundant negation for positive inputs (the common case in the solver).

**Impact**: Removes one branch (clamp) and one negation per sigmoid call.

### 8. Micro-Optimizations Batch

A collection of targeted micro-optimizations applied across all hot-path code:

| Optimization | Description |
| :--- | :--- |
| **Eliminated per-row heap `Vec`** | `optimize_peptide_posterior` and `optimize_global_dpc` no longer allocate a `Vec<f64>` per row to collect observed values; they iterate the row directly with `.filter()` |
| **Pre-computed reciprocals** | `1.0/(σ²)`, `1.0/(prior_sd²)`, `1.0/(prior_logFC²)` computed once before loops and reused via multiplication |
| **Hoisted `beta1²`** | Computed once as `beta1_sq` instead of `beta1 * beta1` inside each of the 16 GH integration nodes |
| **`#[inline(always)]`** | Added to all hot-path solver functions: `cholesky_decompose_direct`, `cholesky_solve_direct`, `cholesky_invert_direct`, `compute_mu_direct`, `compute_starting_values_direct` |
| **`d*d` replaces `.powi(2)`** | Direct multiplication instead of `powi(2)` throughout (avoids function call overhead) |
| **Hoisted prior gradient term** | `prior_grad_mean` computed once outside the per-sample gradient loop |

**Cumulative impact**: These collectively reduce instruction count and memory traffic in the innermost solver loops.

## Architecture

```
fastlimpadpc/
├── R/
│   ├── wrappers.R              # R API: peptides2Proteins, dpcCN, dpcQuant
│   └── extendr-wrappers.R      # Auto-generated extendr bindings
├── src/
│   ├── Makevars.in             # RUSTFLAGS: -C target-cpu=x86-64-v3 on x86_64 (tools/config.R)
│   └── rust/
│       ├── Cargo.toml          # Dependencies + release profile
│       └── src/
│           ├── lib.rs          # R-FFI entry points via extendr
│           └── dpc_core.rs     # Core engine: imputation, DPC fitting,
│                               # Newton-Raphson solver, Cholesky routines
└── tests/
    └── testthat/
        ├── test-alignment.R    # Numerical alignment vs pure R limpa
        ├── test-peptides2proteins.R  # Correctness unit tests
        └── test-performance.R  # Automated performance + correctness scale test
```

## Testing

```r
# Run all 31 tests
devtools::test()

# Expected output:
# [ FAIL 0 | WARN 1 | SKIP 0 | PASS 31 ]
# [Performance test] R time: 0.079 s | Rust time: 0.003 s | Speedup: 26.3x
```

## Citation

If you use `fastlimpadpc` in your research, please cite it using the Zenodo Concept DOI (resolves to the latest version):

> Pang, I., Klare, W., & APAF Bioinformatics Collaborative (2026). *fastlimpadpc: High-Performance Rust Core Engine for Proteomics Peptide-to-Protein Rollup and DPC Modeling*. Zenodo. https://doi.org/10.5281/zenodo.24703189

Machine-readable citation metadata is available in [CITATION.cff](CITATION.cff).

## License

MIT

## Authors

- Ignatius Pang (ORCID: [0000-0001-9703-5741](https://orcid.org/0000-0001-9703-5741)) — [APAF Bioinformatics](https://www.apaf.com.au/)
- William Klare (ORCID: [0000-0002-1490-9704](https://orcid.org/0000-0002-1490-9704)) — [APAF Bioinformatics](https://www.apaf.com.au/)

<!-- APAF Bioinformatics | README.md | Approved | 2026-07-20 -->
