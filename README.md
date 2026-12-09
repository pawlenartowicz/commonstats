# commonstats

[![crates.io](https://img.shields.io/crates/v/commonstats.svg)](https://crates.io/crates/commonstats)
[![docs.rs](https://img.shields.io/docsrs/commonstats)](https://docs.rs/commonstats)
[![CI](https://github.com/pawlenartowicz/commonstats/actions/workflows/ci.yml/badge.svg)](https://github.com/pawlenartowicz/commonstats/actions/workflows/ci.yml)
[![License](https://img.shields.io/crates/l/commonstats.svg)](#license)

**Everyday statistics in pure Rust — descriptives, classical tests, distributions, density, transforms and resampling, made for reliability, predictability and speed. Also builds for WebAssembly.**

## What's in it

- **Descriptives** — mean, variance, median, skewness, kurtosis, covariance, correlation.
- **Hypothesis tests** — t-tests (one-sample, two-sample, Welch, paired), one-way ANOVA, F-test, χ² tests, correlation test, exact binomial test, linear regression (OLS: coefficient t-tests and the partial F of a set of columns), each one- or two-sided, with effect sizes and confidence intervals, and Benjamini–Hochberg adjusted p-values. Fit the data once, then ask the fit for a test, a confidence interval or an effect size.
- **Linear algebra** — Householder QR least squares, Cholesky and its solves, the Gram matrix, the top-k eigenpairs of a symmetric tridiagonal matrix, in pure Rust.
- **Distributions** (feature `dist`) — continuous and discrete distributions with CDF, quantile, density and sampling.
- **Density** — kernel density estimation and histograms.
- **Transforms** — ranks, normal scores, Box–Cox, Yeo–Johnson, quantile normalisation.
- **Resampling** — permutation p-values for the tests (`Method::Permutation`), FWE and min-p p-values and the z of a statistic against its stored permutation null, and permutation and bootstrap draws from a seeded, reproducible random number generator.

Plain `&[f64]` slices go in and results come out. There are no system libraries to install. Every function states its convention and is checked against SciPy, R or mpmath.

## Install

```toml
[dependencies]
commonstats = "0.4"   # optional features: "dist", "bit-parity"
```

Minimum supported Rust version: **1.85**.

## Accuracy

Usually commonstats is accurate to 15–16 significant digits, never worse than 12 digits, against exact values from mpmath on about 150,000 test points.

Usually more accurate than SciPy, R or statrs, and better documented: the worst measured error of every distribution and special function is published in its docs.

## Same bits on every platform

With the feature `bit-parity`, every result has the same bits on every target: x86_64, aarch64 and WebAssembly. Develop and test on your machine, and the browser or another OS gives exactly the same numbers. All float math then goes through [`libm`](https://crates.io/crates/libm), pure Rust.

```toml
commonstats = { version = "0.4", features = ["bit-parity"] }
```

This holds for the same commonstats and `libm` versions, so pin both in `Cargo.lock`.

By default (feature `std`), float math goes through the host's math library, which is faster (`exp` about 2x, `pow` about 4x on x86_64 Linux) but may differ between hosts by about an ulp. `bit-parity` wins over `std`: if any crate in your build turns it on, the whole build gets it, so a dependency cannot switch it off. Libraries that depend on commonstats should leave both choices to the final application. For targets without `std`, use `default-features = false`; float math then goes through `libm` too.

## Example

```rust
use commonstats::htest::*;
use commonstats::mean;

let a = [5.1, 4.9, 6.2, 5.5, 5.8];
let b = [6.1, 5.9, 7.0, 6.5, 6.8];
let m = mean(&a).unwrap();
let fit = TwoSample::fit(&a, &b).unwrap();
let h = TwoSampleH::MeanDiff { var: VarAssumption::Welch };
let result = fit.test(h, Sidedness::TwoSided, Method::Analytic).unwrap();
let ci = fit.ci(h, 0.95).unwrap();
let d = fit.effect_size(h, EffectKind::Default).unwrap(); // Cohen's d
println!("mean {m}, t = {}, p = {}", result.statistic, result.p_value);
println!("95% CI [{}, {}], d = {}", ci.lower, ci.upper, d.value);
```

The same test takes its p-value from 9999 label shuffles (the observed split included) instead of the t distribution:

```rust
let perm = Method::Permutation { n_perm: 9999, seed: 42 };
let r = fit.test(h, Sidedness::TwoSided, perm).unwrap();
println!("permutation p = {}", r.p_value);
```

## Documentation

- [docs.rs/commonstats](https://docs.rs/commonstats) — every function, with its convention and the reference it is checked against
- [Crate guide](Documentation/rust/README.md) — API overview, feature flags, accuracy, how the reference values are made
- [Python](Documentation/python/README.md) — not bound yet

## Citing

See [`CITATION.cff`](CITATION.cff).

## License

Dual-licensed under [MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE), at your option.

---
**Paweł Lenartowicz** — [Personal site](https://pawlenartowicz.pl) · [GitHub](https://github.com/pawlenartowicz/) · [ORCID](https://orcid.org/0000-0002-6906-7217)
