# commonstats

[![crates.io](https://img.shields.io/crates/v/commonstats.svg)](https://crates.io/crates/commonstats)
[![docs.rs](https://img.shields.io/docsrs/commonstats)](https://docs.rs/commonstats)
[![CI](https://github.com/pawlenartowicz/commonstats/actions/workflows/ci.yml/badge.svg)](https://github.com/pawlenartowicz/commonstats/actions/workflows/ci.yml)
[![License](https://img.shields.io/crates/l/commonstats.svg)](#license)

**Everyday statistics, accurate over the whole f64 range: descriptives, classical tests, distributions, density, transforms and resampling.**

Results of the distributions and special functions are usually correct to 15–16 significant digits and to at least 12. It avoids the usual inaccuracies at extreme values. Its speed usually matches or beats other packages. Built for WASM. See the [accuracy summary](accuracy_summary.md). The reference values for the distributions and special functions, and the code that computes them, are in [commonstats-ref](https://github.com/pawlenartowicz/commonstats-ref).

## Features

### Separate fit and inference layers

`fit` checks and stores the data. `test`, `ci` and `effect_size` read from the fit, so one fit answers all of them:

```rust
use commonstats::htest::*;

let a = [5.1, 4.9, 6.2, 5.5, 5.8];
let b = [6.1, 5.9, 7.0, 6.5, 6.8];
let fit = TwoSample::fit(&a, &b).unwrap();
let h = TwoSampleH::Mean { var: VarAssumption::Welch };

let result = fit.test(h, Sidedness::TwoSided, Method::Analytic).unwrap();
let ci = fit.ci(h, 0.95).unwrap();
let d = fit.effect_size(h, EffectKind::Default).unwrap(); // Cohen's d
println!("t = {}, p = {}", result.statistic, result.p_value);
println!("95% CI [{}, {}], d = {}", ci.lower, ci.upper, d.value);

// The same test with a permutation p-value, from 9999 label shuffles, the observed split included.
let perm = Method::Permutation { n_perm: 9999, seed: 42 };
let r = fit.test(h, Sidedness::TwoSided, perm).unwrap();
println!("permutation p = {}", r.p_value);
```

The [crate guide](Documentation/rust/README.md) lists which tests have a permutation p-value, a confidence interval and an effect size.

### Automatic method selection

P-values of the rank, correlation, Kolmogorov–Smirnov and two-sample Anderson–Darling tests are exact where the computation is short and approximate elsewhere, with the error in the docs. For two groups, `RankMethod::Auto` uses Brunner–Munzel when both have at least 10 values, do not separate completely and are not all tied, otherwise Mann–Whitney. `TestResult::rank_method` names the test that ran. Either test can also be chosen by name.

## What's in it

### **Descriptives**

mean, variance, median, quantiles, skewness, kurtosis, covariance, correlation (Pearson, Spearman, Kendall).

### **Hypothesis tests** 

t-tests (one-sample, two-sample, Welch, paired), F-test of two variances, one-way ANOVA, rank tests (Wilcoxon signed-rank, Mann–Whitney, Brunner–Munzel), Kolmogorov–Smirnov (one- and two-sample), Anderson–Darling (against a distribution, for normality, two-sample), D'Agostino's skewness test, χ² tests (independence, goodness of fit), Fisher's exact test, exact binomial test, correlation tests (Pearson, Spearman, Kendall), linear regression (OLS: coefficient t-tests and the partial F of a set of columns) and logistic regression (score test of an added column). Tests are one- or two-sided and come with effect sizes and confidence intervals, where these apply. Benjamini–Hochberg adjusted p-values are also included.

### **Linear algebra** 

least squares with rank detection, residuals and the coefficient covariance; Cholesky factorisation and solves for symmetric positive-definite matrices; Gram matrices; the largest eigenvalues and eigenvectors of a symmetric tridiagonal matrix.

### **Distributions** 

(feature `dist`) continuous and discrete distributions with CDF, quantile, density and sampling, a location and scale for every continuous one (`.loc_scale(loc, scale)`), from the built-in seeded generator or any other (`rng::RandomSource`, `rng::from_fn`).

### **Density**

kernel density estimation and histograms.

### **Transforms** 

ranks, normal scores, Box–Cox, Yeo–Johnson, quantile normalisation.

### **Resampling**

permutation p-values for the tests (`Method::Permutation`), FWE and min-p p-values and the z of a statistic against its stored permutation null, and permutation and bootstrap draws from a seeded, reproducible random number generator.

Plain `&[f64]` slices go in and results come out. There are no system libraries to install. Every function states its convention and is checked against SciPy, R or mpmath.

## Goals

- **Safe.** No panic or wrong number for valid input, and no hang or runaway cost on hard inputs. NaN appears only where it is the correct answer, such as 0/0 or NaN in the data. Invalid input returns an error, or NaN from functions that return a plain `f64`. Where full accuracy isn't reached, the docs say where and by how much.
- **Fast and Predictable.** Every function documents its domain, and the module docs give the measured accuracy of the special functions and distributions. Hard input does not blow up the computational cost, and no function is slower than its accuracy goal requires. With `bit-parity`, results do not depend on the host's math library: the same commonstats and `libm` versions give the same bits. CI pins this on x86_64 and wasm32.

## Install

```toml
[dependencies]
commonstats = "0.5"   # optional features: "dist", "bit-parity"
```

Minimum supported Rust version: **1.85**.


```toml
commonstats = { version = "0.5", features = ["bit-parity"] }
```

By default (std), float math uses the host's math library: faster (exp about 2x, pow about 4x on x86_64 Linux), but results may differ between hosts by about an ulp. bit-parity uses libm everywhere for the same bits on every host. It takes priority over std for the whole build, so libraries should leave the choice to the final application. Without std, use default-features = false. Float math then uses libm.

## Documentation

- [docs.rs/commonstats](https://docs.rs/commonstats) — every function, with its convention and the reference it is checked against
- [Crate guide](Documentation/rust/README.md) — API overview, feature flags, accuracy and how it is checked
- [Python](Documentation/python/README.md) — not bound yet

## Citing

See [`CITATION.cff`](CITATION.cff).

## License

Dual-licensed under [MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE), at your option.

---
**Paweł Lenartowicz** — [Personal site](https://pawlenartowicz.pl) · [GitHub](https://github.com/pawlenartowicz/) · [ORCID](https://orcid.org/0000-0002-6906-7217)
