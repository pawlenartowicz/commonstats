# Changelog

All notable changes to this crate are documented in this file. Earlier
releases (0.1.0–0.2.2) predate it.

## [0.5.0] — 2026-12-30

0.5.0 is close to a new package. This section describes what the crate offers now. What to change in code written for 0.4 is at the end.

### Principles

- **No silent failure.** An invalid call returns a `StatError`. Nothing panics, and NaN appears only where it is the mathematically correct answer.
- **NaN in data propagates**, in batch functions, accumulators, transforms and tests. `Table`, `Counts`, `p_adjust_bh` and `quantile_map` return an error for it instead. `nan::complete`, `nan::complete_pairs` and `nan::complete_rows` drop NaN, `nan::check` turns it into an error.
- **Measured accuracy.** The distributions and special functions are checked against reference values correct to about 1 ulp of f64: 1e-14 relative on ordinary inputs, 1e-12 at worst. The tables in the module docs give the measured error of each function and list every exception.
- **Reproducible randomness.** Every permutation, sign flip and bootstrap draw is a function of `(seed, draw_id)`, whatever the number of threads.
- **The same code everywhere.** Pure Rust, `no_std` with `alloc`, native and WebAssembly. With `bit-parity`, results do not depend on the host's math library: the same commonstats and `libm` versions give the same bits. CI pins this on x86_64 and wasm32.

### Descriptives and accumulators

- `count`, `sum`, `mean`, `var`, `sd`, `skewness`, `kurtosis_excess`, `min`, `max`, `range`, `median`, `quantile`, `cov`, `pearson`, `spearman`, `kendall_tau` and `describe`. Any finite data is accepted, up to the ends of the f64 range.
- Mergeable accumulators for streaming and parallel use: `Count`, `Sum`, `MinMax`, `Variance`, `Moments`, `CoMoment`, `Histogram` and `TDigest`. Merging two that do not fit together is an error.

### Hypothesis tests

- One pattern for every test: fit the data once, then ask the fit for `test`, `ci` or `effect_size`. Tests are one- or two-sided where that makes sense, and most take their p-value from the reference distribution or from permutations.
- One sample and pairs: the t-test, the Wilcoxon signed-rank test, D'Agostino's skewness test, the Kolmogorov–Smirnov and Anderson–Darling tests against any distribution, your own included, and the Anderson–Darling test of normality. The signed-rank p-value is exact at every sample size, with ties and zeros. SciPy drops zeros by default, and R and SciPy switch to the normal approximation from about 50 values. The one-sample Kolmogorov–Smirnov p-value is within 1e-12 of the exact one at every sample size. The Anderson–Darling p-values are for the sample size at hand: against a distribution within 1e-12 of the reference values, for normality within 0.04% for p from 0.001 up.
- Two samples: Student's and Welch's t, the variance ratio F, Mann–Whitney, Brunner–Munzel, Kolmogorov–Smirnov and Anderson–Darling. The Kolmogorov–Smirnov and Anderson–Darling p-values take ties into account at every sample size. The Anderson–Darling one is exact in small samples and an approximation above, with its errors in the docs; SciPy keeps its p between 0.001 and 0.25. The Mann–Whitney p-value is exact without ties at every sample size, and with ties wherever that is quick; R and SciPy switch to the normal approximation much earlier. Mann–Whitney and Brunner–Munzel are one hypothesis, `TwoSampleH::Rank`. `RankMethod::Auto`, the default, chooses between them from the group sizes and from whether the groups separate or are all tied, and `TestResult::rank_method` names the test that ran.
- Several groups: one-way ANOVA.
- Samples of one value are accepted wherever the statistic exists: Mann–Whitney, Kolmogorov–Smirnov, Anderson–Darling, the signed-rank test, the pooled t and one-way ANOVA. `describe` accepts one value too.
- Correlation: Pearson, Spearman and Kendall. Without ties the p-value is exact up to 20 pairs for Spearman and 100 pairs for Kendall. Above 20 pairs Spearman's is an approximation within 0.1% for p from 0.0001 up. With ties it comes from the null distribution given the ties, exact wherever that is quick; R and SciPy use the plain t and the normal approximation at every sample size, so their p-values with ties differ.
- Counts: χ² goodness of fit, independence, and the exact binomial test. `TableH::Independence { method }` tests a table by Fisher's exact test (the default for 2×2), by χ², or by χ² with Yates' correction. For a 2×2 table each method gives a one-sided p, the odds ratio and an interval that always agrees with the two-sided p.
- Regression: `Ols` with the t-test of a coefficient and the partial F of a set of columns, and `Logistic` with Rao's score test of an added column.
- Permutation p-values are exact counts: draws that are equal on paper tie however they round, and distinct ones never do, for data typed with decimals. For other data, and for `Ols`, draws within the rounding error of the statistic tie.
- Many tests at once: Benjamini–Hochberg adjusted p-values, and familywise and min-p p-values from stored permutation nulls.

### Distributions (feature `dist`)

- Continuous: `Normal`, `StudentT`, `ChiSquared`, `FisherF`, `Uniform`, `Exponential`, `Cauchy`, `Weibull`, `LogNormal`, `Gamma`, `Beta`, `InverseGaussian` and `StudentizedRange`, with `cdf`, `sf`, `ln_cdf`, `ln_sf`, `quantile`, `isf`, `density` and `log_density`.
- `.loc_scale(loc, scale)` moves and scales any continuous distribution, your own included, as `loc` and `scale` in SciPy.
- Discrete: `Bernoulli`, `Binomial`, `Poisson`, `Geometric`, `NegBinomial` and `Hypergeometric`.
- `MultivariateNormal`, from a covariance matrix or its Cholesky factor. It switches to double-double arithmetic when the covariance is ill-conditioned.
- Samplers for all of them except `StudentizedRange`, from the built-in seeded generator or from any other through `rng::RandomSource` and `rng::from_fn`.

### Density, transforms, linear algebra and resampling

- Kernel density estimates with Gaussian and Epanechnikov kernels, and histograms with NumPy's bin rules, a fixed count or width, or your own edges.
- `rank`, `normal_scores`, `box_cox`, `yeo_johnson`, `quantile_normalize` and `quantile_map`. The first five give one output per input; `quantile_map` maps a single value.
- Householder QR least squares, Cholesky and its solves, the Gram matrix, and the largest eigenpairs of a symmetric tridiagonal matrix.
- Permutation and bootstrap index draws, sign flips, and the `NullDist` and `BootDist` accumulators.
- `special::logit` and `special::logistic`, between a probability and its log-odds, accurate next to ½ and in both tails.

### Upgrading from 0.4

- NaN in the data used to be dropped by the descriptives, accumulators, tests, transforms and `Ols`, and now gives NaN. Call `nan::complete` (the new name of `nan::clean`), `nan::complete_pairs` or `nan::complete_rows` first for the old results.
- `Mergeable::merge` returns `Result<(), StatError>`.
- `CommonStatsRng::bounded` takes a `NonZeroU32`.
- `Sampler::sample`, `Sampler::sample_inverse_cdf` and `DiscreteSampler::sample` are generic over `rng::RandomSource`, so `dyn Sampler` and `dyn DiscreteSampler` no longer compile. An argument that relied on deref coercion needs an explicit reborrow, such as `&mut *cell.borrow_mut()`.
- `ln_cdf` and `ln_sf` are required methods of `dist::ContinuousCdf`. A type of your own must implement them, and calling them needs the trait in scope.
- The enums that choose a hypothesis, method, effect size, kernel, bandwidth, binning or resampling scheme, the variance assumption, the tie rule of `rank` and the infinity rule of `quantile_normalize` are `#[non_exhaustive]`, so a `match` on them needs a `_` arm.
- `accum::HistResult` has a new public field `nan`. It and `linalg::SymEig` are `#[non_exhaustive]`, so neither can be built by hand and a pattern needs `..`.
- `TestResult::df` is an `Option<f64>`: `None` for a test without degrees of freedom (Mann–Whitney, Kolmogorov–Smirnov, Kendall, Fisher, skewness, the logistic score test), which gave NaN.
- The results of `Ols` and `Logistic` are methods, not fields: `fit.coef()`, `se()`, `t()`, `df_resid()`, `sigma()`, `r_squared()`, `mu()`, `separated()`. The p-values of `Ols` are `fit.p_values()`; the field was `p`.
- `Logistic::mu` can differ in the last digit where the log-odds are negative. For log-odds between about −745 and −709.8 it is a subnormal number; it was 0.
- `accum::from_slice` needs an accumulator with `Default`. It no longer compiles for `Histogram`, `NullDist` and `BootDist`, where it gave an empty or NaN result. An accumulator of your own needs a `Default` that equals `empty()`.
- The submodules of `transform` are private. Every item is at `transform::`, for example `transform::rank` and `transform::Ties`.
- `EffectSize` is `Clone` but no longer `Copy`.
- `TestResult::df2` is `Some(nB − 1)` for the variance-ratio test; it was `None`.
- `TwoSampleH::MeanDiff` is now `TwoSampleH::Mean`, and `TwoSampleH::VarRatio` is now `TwoSampleH::Var`.
- `CountsH::Gof { expected: &e }` is now `CountsH::Expected(&e)`.
- `OneSampleH` has a lifetime parameter, `OneSampleH<'_>` in a struct field, and can no longer be compared with `==`.
- `TestResult` has a new field `rank_method`, `None` except for the rank tests of two groups. Every option type has a `Default`, the usual choice: `Sidedness::TwoSided`, `Method::Analytic`, `VarAssumption::Welch`, `CorMethod::Pearson`, `Ddof::Sample`, `Ties::Average`, `Infinities::AsExtremes`, `Kernel::Gaussian`, `Bandwidth::Scott`, `Rule::Sturges`, `Norm::Count`.
- `accum::quantile_edges` returns each edge once, so tied data can give fewer than `k + 1`.
- `Variance::mean` and `Moments::mean` give NaN before the first value; they gave 0.
- `NullDist` gives p = NaN for a NaN observed statistic; it gave 1.
- `NullDist` keeps every draw, 8 bytes each; it kept two counts.
- `resample::p_fwe` and `resample::min_p_value` take the rounding errors of their values as a last argument, `None` when they are not known. `PermInfo::null_err` holds those of a permutation test, and `NullDist::with_error` sets one.
- The tests of any difference (`Groups`, `Counts`, `Table`, and `Ols` with several columns) take `Sidedness::TwoSided`; it was `Greater`, which is now an error. The exception is an analytic test of a 2×2 `Table`, where `Greater` is now the one-sided p of an odds ratio above 1.
- `TableH::Independence` has a new field `method`; `TableMethod::ChiSq` is the test of 0.4. The default effect size of a 2×2 `Table` is now the odds ratio; it was Cramér's V, which is still there as `EffectKind::CramersV`.
- `erf_inv` gives NaN outside [−1, 1] and `erfc_inv` outside [0, 2]; they gave ±∞. `inv_beta_reg` gives NaN for p outside [0, 1]; it gave 0 or 1.
- Some calls that were errors now have a result: `var`, `sd` and `cov` of one value under `Ddof::Population` (0), `StudentT::new(f64::INFINITY)` (the standard normal), and `Binomial` with `n = 0`, `Poisson` with rate 0 and `NegBinomial::from_mean_size` with mean 0 (all mass at 0).
- `transform::pit` and `transform::inv_pit` are gone: call `dist.cdf(x)` and `dist.quantile(u)`. `Groups::ci` and `Counts::ci`, which always returned an error, are gone too.
- `StatError` has four new variants, which take cases that were `DomainError`: `Unsupported` (no such CI, effect size, permutation scheme or side for this hypothesis), `NonFinite` (NaN or ±∞ where it cannot be taken, `nan::check` included), `TooLarge` (past a size, memory or cost limit, or a quantile above `i64::MAX`) and `MergeMismatch` (`merge` of accumulators with different settings).
- More invalid input is an error:
  - a subnormal scale, shape, rate or df of a continuous distribution;
  - `NegBinomial::from_mean_size` where `mu/(mu + size)` is subnormal;
  - a `Hypergeometric` population above 2⁵³ or sd above 1e7, and a `Proportion` test with `n` above 2⁵³;
  - a histogram of more than 1e7 bins, or with a range too narrow for distinct edges;
  - a negative or non-finite count in `Counts`;
  - a NaN or infinite `lambda` in `box_cox` and `yeo_johnson`, and ±∞ in the `y` of a `Qr` method;
  - a zero on the diagonal in `solve_lower` and `solve_lower_t`;
  - `gram` for vectors longer than 10,000;
  - `linalg::tridiag_top_k` with `m·k` above 1e8.
- `Bandwidth::Silverman` and `Scott` are 2.214 times wider for the Epanechnikov kernel, the same smoothing as for the Gaussian.
- `Kde::fit` with a rule bandwidth returns a fit with NaN densities, not an error, for constant data.
- `Counts` drops a category with observed and expected both 0, and `Table` counts only rows and columns with a non-zero total in its df.
- `NegBinomial::new(r, p)` counts failures before the `r`-th success, with `p` the success probability, as SciPy's `nbinom` and R's `dnbinom`. It counted successes before the `r`-th failure: replace `p` by `1 − p` for the old distribution, or, for a very small old `p`, use `from_mean_size(r·p/(1 − p), r)`. `from_mean_size` is unchanged. A subnormal `p` is an error.
- `ProportionH::Rate` has a new field `method`, which picks the test and the interval together: `ProportionMethod::Exact` (the `Default`), the exact binomial test with the Clopper–Pearson interval; `Wilson`, the score test with Wilson's interval, as R `prop.test(correct = FALSE)`; or `WilsonCorr`, both with continuity correction, as R `prop.test`. The Wald interval is gone. The two-sided p of the exact test is twice the smaller tail, so it always agrees with the interval; it was the p of R `binom.test`, which differs unless `p0` is 0.5. `Rule::Scott` follows NumPy.
- Numbers can differ from 0.4. Most move in the last digits. Larger changes are corrections, mainly for data far from zero relative to its spread, far tails and extreme parameters. Most samplers give other draws for the same seed. So does the permutation test of `Table`, which draws whole tables with the observed margins and not the shuffles of `draw_permutation`: its p-value moves within simulation noise.

## [0.4.1] — 2026-12-09

### Added

- `linalg::tridiag_top_k(d, e, k)` and `linalg::SymEig`: the `k` largest eigenpairs of a symmetric tridiagonal matrix, by bisection and inverse iteration (LAPACK `dstebz` + `dstein`), checked against SciPy's `eigh_tridiagonal`. New error variant `StatError::NoConvergence { iterations }`.

## [0.4.0] — 2026-12-08

### Breaking

- The `rng` and `resample` features are gone: the RNG, the resampling module and `Method::Permutation` are always compiled, and `rand_philox` is a normal dependency. Remove `"rng"` and `"resample"` from `features = [...]`.
- New default feature `std`: elementary float functions (`exp`, `ln`, `powf` and the rest, except `log1p`) call `std`'s `f64` methods, the host's math library, instead of `libm`. Results can differ from 0.3.0 and between hosts by about an ulp. Turn on `bit-parity` for 0.3.0's float math. Targets without `std` need `default-features = false`.
- `Sidedness` moved from `resample` to the crate root and is compiled without any feature. `commonstats::Sidedness` is unchanged; `commonstats::resample::Sidedness` is gone.
- `density::kde(xs, kernel, bw)` is now `density::Kde::fit(xs, kernel, bw)`.
- `density::histogram_auto(xs, bins, norm)` is now `density::histogram(xs, bins) -> HistResult`. Normalise with the new `HistResult::values(norm)`. On the `Bins::Edges` path, values outside the edges are now the result's `underflow` and `overflow`. `Norm::Density` divides by each bin's own width `edges[i+1] − edges[i]`; on the uniform-width paths this can differ from 0.3.0 in the last bits (within 4 ulps).
- `Variance::var_pop`, `Variance::var_sample` and `Variance::sd_sample` are replaced by `Variance::var(Ddof)` and `Variance::sd(Ddof)`.
- `Moments::var_sample` is replaced by `Moments::var(Ddof)`.
- `CoMoment::covariance_sample` is replaced by `CoMoment::cov(Ddof)`.
- `cov(a, b)` is now `cov(a, b, ddof)`; 0.3.0 was fixed at `Ddof::Sample`.
- `Distribution::std_dev()` is now `Distribution::sd()`.
- `Describe.sd` is now `Describe.sd_sample`.
- `kurtosis`, `Distribution::kurtosis` and `Describe.kurtosis` are now `kurtosis_excess`, `Distribution::kurtosis_excess` and `Describe.kurtosis_excess`.
- `transform::quantile_normalize(matrix)` and `transform::quantile_normalize_with(matrix, infinities)` are one function, `transform::quantile_normalize(matrix, infinities)`. Pass `Infinities::AsMissing` for the old one-argument behaviour.
- `special` renames: `lgamma` to `ln_gamma`, `lbeta` to `ln_beta`, `gammp` to `gamma_p`, `gammq` to `gamma_q`, `ln_gammp` to `ln_gamma_p`, `ln_gammq` to `ln_gamma_q`, `betai` to `beta_reg`, `ln_betai` to `ln_beta_reg`. The hidden ln-tail helpers follow the same names (`betai_parts` is `beta_reg_parts`, `lgamma_1p` is `ln_gamma_1p`).
- Hypothesis tests are fit types. Fit the data once, then call `test(h, side, method)`, `ci(h, level)` or `effect_size(h, kind)` on the fit. Removed from `htest` and the crate root, with their replacements:
  - `t_test_one(v, mu0)`: `OneSample::fit(v)?.test(OneSampleH::Mean { mu0 }, Sidedness::TwoSided, Method::Analytic)`.
  - `t_test_paired(a, b)`: `OneSample::fit_paired(a, b)?` with `OneSampleH::Mean { mu0: 0.0 }`.
  - `t_test_two(a, b, va)`: `TwoSample::fit(a, b)?` with `TwoSampleH::MeanDiff { var: va }`.
  - `f_test_var(a, b)`: `TwoSample::fit(a, b)?` with `TwoSampleH::VarRatio`.
  - `anova_one_way(groups)`: `Groups::fit(groups)?` with `GroupsH::Omnibus` and `Sidedness::Greater`.
  - `cor_test(a, b, method)`: `Bivariate::fit(a, b, method)?` with `BivariateH::Zero`.
  - `chi2_gof(observed, expected)`: `Counts::fit(observed)?` with `CountsH::Gof { expected }` and `Sidedness::Greater`.
  - `chi2_independence(table)`: `Table::fit(table)?` with `TableH::Independence` and `Sidedness::Greater`.
  - `ci_mean`, `ci_mean_diff`, `ci_mean_diff_welch`, `ci_correlation`, `ci_proportion`: the `ci` method of `OneSample`, `TwoSample` (`MeanDiff { var: Equal }` or `{ var: Welch }`), `Bivariate` and `Proportion::fit(successes, n)`.
  - `cohen_d`, `eta_squared`, `cramers_v`: the `effect_size` method of `TwoSample`, `Groups` and `Table`.
- `TestResult` no longer has `effect_size` and `ci` (use the fit's methods). It has two new fields: `side`, the side of `p_value`, and `perm`, `None` for analytic tests.
- `EffectSize` is a struct `{ kind: EffectKind, value: f64 }` instead of an enum with one variant per measure.
- The `htest` submodules (`htest::ttest`, `htest::anova`, …) are private; every `htest` item is at `commonstats::htest::` and at the crate root.
- Every analytic statistic, p-value, CI and effect size the removed functions returned is unchanged, bit for bit, through its new route, except the goodness-of-fit χ² when `expected` does not sum to the observed total: `expected` is now rescaled to that total, as R `chisq.test(obs, p = exp/sum(exp))`, so proportions work.
- `BootDist::new(level)` returns `Result<BootDist, StatError>`: a level outside (0, 1) is `ProbabilityOutOfRange`. 0.3.0 accepted it and then panicked (level above 1) or swapped the bounds (level below 0) at `finalize`.
- `NullDist` counts a NaN draw as extreme, and a NaN observed statistic gives p = 1, as the fits' permutation p does. 0.3.0 gave the smallest p for a NaN observed statistic.
- `accum::moments::Mean` is removed; nothing used it.
- The crate root keeps only the descriptives, the `htest` items, `StatError` and `Sidedness`. Import the rest from its module: `accum::{Histogram, HistResult}`; `resample::{BootDist, NullDist, Scheme, gen_resample_indices, gen_sign_flips, run_serial}`; `rng::{CommonStatsRng, STREAM_TAG_RESAMPLE, STREAM_TAG_RLRT, STREAM_TAG_SIGNFLIP, STREAM_TAG_SIMULATE}`.
- `TestResult`, `PermInfo`, `Ci`, `EffectSize` and `Describe` are `#[non_exhaustive]`: code outside the crate can read their fields but can no longer build them with a struct literal or match them without `..`.
- `min`, `max` and `range` of an empty slice return `EmptyInput` instead of `AllNaN`.
- `run_serial` numbers its draws `1..=b` instead of `0..b`, for `Scheme::Permutation` and `Scheme::Bootstrap` alike, so `run_serial` with `b` draws and the `NullDist` p gives the p of a permutation test with `n_perm = b + 1` and the same seed. This changes `run_serial` p-values and bootstrap intervals for a given seed. `gen_resample_indices` and `gen_sign_flips` are unchanged.

### Added

- Feature `bit-parity`: all float math through `libm`, even when `std` is on, so the same commonstats and `libm` versions give the same bits on every target, native or WASM. It wins over `std`, so no dependency can switch it off. CI checks it by running bit-pinned sampler draws, recorded on x86_64, on `wasm32-wasip1`.
- Fit types `OneSample`, `TwoSample`, `Groups`, `Bivariate`, `Table`, `Counts` and `Proportion`, with the hypothesis enums `OneSampleH`, `TwoSampleH`, `GroupsH`, `BivariateH`, `TableH`, `CountsH` and `ProportionH`, and the shared types `Method`, `EffectKind`, `EffectSize`, `Group` and `PermInfo`. All are re-exported at the crate root, with `Ci`.
- One-sided tests: `Sidedness::Less` and `Sidedness::Greater` for the one-sample, paired and two-sample t-tests, the variance-ratio F-test and the correlation test. Each side's p is computed from its own tail. The ANOVA and χ² tests take only `Greater`.
- Exact binomial test: `Proportion::fit(successes, n)?.test(ProportionH::Rate { p0 }, side, Method::Analytic)`, all three sides, matching R `binom.test`.
- Effect sizes: Hedges' g with the exact small-sample factor, Glass's Δ with either group as control, the unstandardised difference, the variance ratio, ω², r² and Cohen's w.
- Permutation tests: `Method::Permutation { n_perm, seed }` for the one-sample and paired t-tests (sign flips, all `2ⁿ` patterns when `n < 64` and `2ⁿ ≤ n_perm`), the two-sample t-tests, the one-way ANOVA, the correlation test and the χ² test of independence (label shuffles). `n_perm` counts the draws with the observed data as draw 0; p = `#{T ≥ T_observed} / n_perm`; `TestResult.perm` reports the draw count, whether the draws were enumerated, the largest null statistic, the number of failed draws (NaN statistics, counted as extreme), and the null itself: every draw's statistic oriented by the side. The variance-ratio, goodness-of-fit and binomial tests return `DomainError` under `Permutation`, as does an `n_perm` whose null (8 bytes per draw) does not fit in memory.
- Regression: `Ols::fit(x, n, p, y)` with `OlsH::Columns(&[usize])`. Least squares by Householder QR; `coef`, `se`, `t`, two-sided `p`, `df_resid`, `sigma`, `r_squared` on the fit; `test` gives the t of one column (all three sides) or the partial F of several (`Greater`), analytic or by permutation (Smith method); `ci` gives the t CI of one coefficient; `effect_size` gives `PartialR2` and `CohenF2`. A rank-deficient `x` is an error. Re-exported at the crate root. Checked against R `lm`, `confint` and `anova`, the NIST StRD sets and a per-draw refit.
- `linalg` module (always compiled): `qr` and `Qr` (Householder QR, least squares, `Q'y`, `Qy`, projection, `(X'X)⁻¹`, `refactor` without allocation), `cholesky`, `solve_lower`, `solve_lower_t`, `gram`. Column-major `f64`. Every function checks its slice lengths and returns an error on a mismatch. New `StatError` variants `RankDeficient { column }` and `NotPositiveDefinite { column }`.
- `htest` re-exports `Sidedness`, so `use commonstats::htest::*;` brings in everything a test call needs.
- `p_adjust_bh(p)`: Benjamini–Hochberg adjusted p-values, as R `p.adjust(p, "BH")`.
- In `resample`: `p_fwe(null_max, stat)` (single-step max-statistic FWE p), `min_p_value(nulls)` (min-p combination of nulls drawn with the same draws), `null_z(null)` (z of the observed statistic against its null) and `sign_flip_draws(n, n_perm)` (the sign-flip draw count and enumeration flag). `p_fwe` and `min_p_value` count a NaN draw as extreme whatever its sign bit; in `min_p_value` a NaN shuffled draw gets p 0, so one null gives its own permutation p.
- `TestResult.df2` also holds the `n − p` of a regression's partial F.
- `draw_permutation(n, draw, seed, out)` and `draw_sign_flips(n, draw, seed, exact, out)` in `resample`: the draws of a permutation test, with draw 0 the identity and the sign-flip enumeration.

### Changed

- License: `MIT OR Apache-2.0`, was `LGPL-3.0-or-later`.

- `Binomial::mass` and `Poisson::mass` form the mass from an f64 exponent, as R's `dbinom` and `dpois` do, instead of a double-double one. The relative error is now about |ln mass|·ε: a few ε near the mode, at most about 6e-14 at the worst point measured, `Poisson::new(1e-300).mass(1)`. `log_mass`, `cdf`, `sf` and the exact binomial test are unchanged.
- The normal quantile (`erf_inv`, `erfc_inv`, the `Normal` and `LogNormal` quantiles, `transform::normal_scores` and the normal CI critical values) uses Wichura's AS 241 instead of Acklam's approximation with a Halley step. Results can move by a few ulps, and so do the draws of the `Normal`, `LogNormal`, `InverseGaussian`, `Gamma` and `ChiSquared` samplers for a given seed (the `NegBinomial` sampler's gamma mixture too, though its integer draws rarely change).
- The sum of squared deviations in the two-pass variance (the t-tests, ANOVA and their permutation draws) is a plain sum; the mean stays compensated. Variances can differ in the last bits.
- `median` uses selection instead of a full sort. The result is unchanged.

### Fixed

- `mean` sums with Neumaier compensation, and `describe` takes its mean and `sd_sample` from the same two-pass path as `var`, `sd` and the t-tests. For `[1e16, 1, −1e16]` both now give 1/3 instead of 0; ordinary data moves in the last bits at most.
- `box_cox` and `yeo_johnson` use `expm1` and `log1p`, as scipy does, so small λ and small |x| keep their digits (`box_cox([2], 1e-12)` was off by 1e-4 relative).
- `Table::fit` rejects negative and non-finite counts with `DomainError`; the analytic test used to return a χ² for them.
- `density::histogram` with `Bins::Edges` accepts data whose values are all equal.
- A value on a bin edge of `Histogram` (and `density::histogram`) goes into the bin numpy puts it in; the bin index could round across the edge.
- `TDigest::new` rejects a non-finite `delta`; an infinite one never flushed its buffer.
- The correlation test gives t = ±∞ for |r| = 1, where it gave NaN.
- `StudentizedRange::cdf` and `sf` at a finite df cost one 2-D integral instead of two on the far side of the median: the smaller tail is picked first from the range cdf at `q·√m`, `m` the median of `χ²_ν/ν`. Within about 0.02 of the median both tails may still be integrated. Values can move in the last bits near the median only; quantiles and the df = ∞ case are unchanged.

## [0.3.0] — 2026-10-26

### Breaking

- Removed `NanPolicy` (and its `NanPolicy::Propagate` mode). Every slice entry
  point omits NaN.
- `nan::clean(xs, policy)` is now `nan::clean(xs)`. It drops NaN, keeps ±∞,
  and returns `EmptyInput` for an empty slice and `AllNaN` when nothing is
  left.
- Removed `rng::philox`. Use `rand_philox::philox4x32_10` directly.
- New errors where 0.2.2 returned a value or panicked:
  - `htest::ci_proportion` returns `DomainError` when `successes > n`.
  - `htest::eta_squared` returns `TooFewObservations` for fewer than 2 groups.
  - `htest::cramers_v` returns `TooFewObservations` for fewer than 2 rows and
    `DomainError` for a ragged table or fewer than 2 columns.
  - `density::kde` with `Bandwidth::Silverman` or `Bandwidth::Scott` returns
    `DomainError` when the sd is not finite (±∞ in the data, or overflow).
  - `density::histogram_auto` returns `DomainError` when `max − min` is not
    finite (±∞ in the data, or a span past `f64::MAX`), except on the
    `Bins::Edges` path, and when a `Bins::Width` last edge overflows.
  - `density::histogram_auto` and `accum::Histogram::new` return `DomainError`
    when the bin count reaches `isize::MAX / 8`, instead of panicking with
    "capacity overflow".
- `density::histogram_auto` bin rules: `Rule::FreedmanDiaconis` with IQR = 0
  and `Rule::Scott` with sd = 0 now give one bin (FD used to fall back to
  Scott, or error).

### Added

- `dist::StudentizedRange`: Tukey's studentized range `q(k, ν)`, with `cdf`,
  `sf`, `density`, `quantile` and `isf`. `new(k, df)` takes `1 < k ≤ 1e6`
  and `df > 0`, `df = ∞` allowed. Validated against mpmath; no moments and no
  `Sampler`. One `cdf`/`sf`/`density` costs 2–30 ms, one quantile 20–80 ms
  (release build).

### Changed

- `dist::FisherF::density(0)` and `log_density(0)` return the limit: ∞ for
  dfn < 2, 1 for dfn = 2, 0 for dfn > 2 (as R `df(0, ...)`). They used to
  return 0.
- `dist::Uniform` stays finite when `b − a` overflows (e.g.
  `Uniform(-1e308, 1e308)`) in `density`, `cdf`, `sf`, `entropy`, `mean` and
  `variance`. `quantile` and `isf` are clamped to `[a, b]`, with
  `quantile(0) = a` and `quantile(1) = b` exactly.
- `Uniform` sampling now goes through `quantile`, so draws for a given seed
  can differ from 0.2.2 in the last bits.
- `Binomial` sampling (inversion branch, `n·min(p, 1−p) < 10`) starts from
  `exp(n·log1p(−p))`. Draws are now correct for `n ≳ 1e15`; for a given seed
  they can differ from 0.2.2 in rare cases.
- `dist::Beta::log_density` is more accurate for `α < 0.5`, and
  `dist::FisherF::log_density` for tiny `dfn`.
- `dist::Hypergeometric::mean` returns `Some(0.0)` for `N = 0` (was NaN).
- `density::histogram_auto` with `Bins::Width(w)`: the last edge is
  `min + n_bins·w`, so the last bin can extend past the data maximum. Edges
  and densities differ from 0.2.2.
- `density::histogram_auto` with `Bins::Edges` and `Norm::Density` or
  `Norm::Probability` normalises by the count inside the edges, as numpy does
  (was the total count). ±∞ values are dropped on this path.
- `accum::Histogram::merge` with an empty right-hand side is a no-op (it used
  to panic), and `accum::TDigest::merge` with an empty digest of a different
  `delta` no longer panics in debug builds.
