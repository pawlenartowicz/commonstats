# commonstats — crate guide

`commonstats` is the WASM-first Rust statistical core: special functions,
mergeable accumulators, descriptives, hypothesis tests, kernel density and
auto-histograms, and distribution-free transforms, all `&[f64]` in / struct
out with no binding glue. Front page: [`README.md`](../../README.md). Per-item
conventions and references: `cargo doc --open` or [docs.rs](https://docs.rs/commonstats).

## Modules and features

| Module        | Feature gate | Purpose                                                        |
|----------------|--------------|------------------------------------------------------------------|
| `special`      | (base)       | special functions backing the rest of the crate                  |
| `accum`        | (base)       | mergeable accumulator core, plus `accum::histogram` (fixed-bin histogram + ECDF) |
| `descriptive`  | (base)       | descriptives and moments                                          |
| `density`      | (base)       | kernel density estimation and auto-histograms                     |
| `transform`    | (base)       | distribution-free transforms (rank, normal-scores, Box–Cox, Yeo–Johnson, quantile-normalize); with feature `dist` also `quantile_map` |
| `htest`        | (base)       | hypothesis tests (OLS regression included), effect sizes, confidence intervals, Benjamini–Hochberg adjusted p |
| `linalg`       | (base)       | Householder QR least squares, Cholesky and its triangular solves, the Gram matrix, top-k tridiagonal eigenpairs (column-major `f64`) |
| `error`        | (base)       | `StatError`                                                       |
| `nan`          | (base)       | `check`, `complete`, `complete_pairs`, `complete_rows`             |
| `dist`         | `dist`       | continuous + discrete distribution objects (CDF/SF/PDF/quantile) and samplers; the traits `ContinuousCdf` and `Distribution` and the enum `Bound` are in the base |
| `rng`          | (base)       | counter-based Philox RNG (`CommonStatsRng`); `RandomSource`, the trait the samplers draw from, and `from_fn`, which makes one from any 64-bit generator |
| `resample`     | (base)       | permutation/bootstrap index generation, permutation-test draws (`draw_permutation`, `draw_sign_flips`, `sign_flip_draws`), `Method::Permutation` for the tests, p-values from stored nulls (`p_fwe`, `min_p_value`, `null_z`), `NullDist`/`BootDist` |

Float math has two more features, neither of which changes the API:

| Feature | Float math through | Results |
|---|---|---|
| `std` (default) | `std`'s `f64` methods, the host's math library | faster; may differ between hosts by about an ulp |
| `bit-parity` | `libm` (pure Rust), even when `std` is on | the same bits on every target |
| `default-features = false` | `libm`; the crate is `no_std` + `alloc` | the same bits as `bit-parity` |

`bit-parity` wins over `std`, so no dependency can switch it off. The bit-parity promise holds for the same commonstats and `libm` versions, on targets with IEEE `f64` hardware arithmetic (not `i586`), NaN payload bits aside. `log1p` and the functions `std` lacks (`erf`, `erfc`, `tgamma`, `frexp`, `ldexp`, `scalbn`, `nextafter`) use `libm` in every build. The accuracy tables describe the `bit-parity` build.

## API reference

`&[f64]` in, value or struct out. Fallible items return `Result<T, StatError>`, abbreviated `Result<T>` below.

NaN in the data propagates:

- The accumulators in `accum` and `resample` count it and their readers return NaN. The batch functions wrap them and return NaN too.
- The transforms (`rank`, `normal_scores`, `box_cox`, `yeo_johnson`, `quantile_normalize`) give one output per input, NaN at a NaN input.
- `Kde` densities are NaN with NaN in the data, and `density::histogram` counts NaN in its result's `nan`.
- To omit NaN, call `nan::complete` first (`nan::complete_pairs` for paired data, `nan::complete_rows` for a regression design). To reject it, call `nan::check`, which returns `NonFinite("NaN in data")`.

±∞ is an ordinary value: `mean(&[1.0, inf])` is ∞ and `median(&[2.0, 3.0, inf, inf])` is ∞.

### A. Descriptives & moments

```rust
count(xs: &[f64])             -> usize          // number of values, NaN included
sum(xs: &[f64])               -> f64            // Neumaier-compensated sum
min(xs: &[f64])               -> Result<f64>    // minimum; NaN if any value is NaN
max(xs: &[f64])               -> Result<f64>    // maximum; NaN if any value is NaN
range(xs: &[f64])             -> Result<f64>    // max − min
median(xs: &[f64])            -> Result<f64>    // type-7 sample median
quantile(xs: &[f64], q: f64)  -> Result<f64>    // type-7 sample quantile, q from 0 to 1
mean(xs: &[f64])              -> Result<f64>    // arithmetic mean
var(xs: &[f64], ddof: Ddof)   -> Result<f64>    // variance; ddof = Sample (n−1) | Population (n)
sd(xs: &[f64], ddof: Ddof)    -> Result<f64>    // standard deviation; ddof = Sample | Population
skewness(xs: &[f64])          -> Result<f64>    // Fisher–Pearson g1 (no bias corr.)
kurtosis_excess(xs: &[f64])   -> Result<f64>    // excess kurtosis (Fisher)
cov(a: &[f64], b: &[f64], ddof: Ddof) -> Result<f64> // covariance; ddof = Sample | Population
pearson(a: &[f64], b: &[f64])    -> Result<f64> // Pearson correlation r
spearman(a: &[f64], b: &[f64])   -> Result<f64> // Spearman rank correlation: r of the midranks
kendall_tau(a: &[f64], b: &[f64]) -> Result<f64> // Kendall rank correlation τ_b, O(n log n)
describe(xs: &[f64])          -> Result<Describe> // 5-number summary + moments; one value gives NaN sd, skewness and kurtosis
```

### B. Hypothesis tests, confidence intervals and effect sizes

The `htest` page of the docs says [which test to choose](https://docs.rs/commonstats/latest/commonstats/htest/index.html#choosing-a-test) and [how results differ from R and SciPy](https://docs.rs/commonstats/latest/commonstats/htest/index.html#coming-from-r-or-scipy). A search on docs.rs for the R or SciPy name of a test, such as `wilcox.test`, finds it.

Each test is a fit type. `Type::fit(data)` checks and stores the data once; the fit then answers three questions about a hypothesis `h`:

```rust
fit.test(h, side: Sidedness, method: Method) -> Result<TestResult> // statistic, df, df2, p_value, side, perm, rank_method
fit.ci(h, level: f64)                        -> Result<Ci>         // two-sided CI { lower, upper, level }
fit.effect_size(h, kind: EffectKind)         -> Result<EffectSize> // { kind, value }; kind never Default
```

`Sidedness` is `Less`, `Greater` or `TwoSided`; `Greater` means the parameter is above its null value. `Method::Analytic` uses the reference distribution (t, F, χ², exact binomial). `EffectKind::Default` picks the hypothesis's usual measure (`ProbSuperiority`, `RankBiserial` and `OddsRatio` are the kinds of the rank tests and Fisher's test), and the returned `EffectSize.kind` names it. Tests without degrees of freedom (Wilcoxon signed-rank, Mann–Whitney, Kendall, Kolmogorov–Smirnov, Anderson–Darling, skewness, Fisher, the logistic score test) return `df` = `None`. `Groups` and `Counts` have no `ci`, and `Logistic` has neither `ci` nor `effect_size`. Any other side, CI or effect kind that a hypothesis does not have is `Unsupported`; a NaN hypothesis value (`OneSampleH::Mean { mu0: NaN }`, `ProportionH::Rate { p0: NaN }`) is a `DomainError`.

`OneSample`, `TwoSample`, `Groups` and `Bivariate` propagate NaN in the data: the statistic, p, CI and effect sizes are NaN (call `nan::complete` or `nan::complete_pairs` first to omit it). A ±∞ value makes t, F, Pearson's r, the skewness test, `Normality` and the standardised effect sizes NaN, while the rank tests, Spearman and Kendall included, take it as the largest or smallest value, as do Kolmogorov–Smirnov and `AndersonDarling`; a mean difference carries the ∞. Data without spread gives NaN for 0/0 (`[2, 2]` against `[2, 2]`) and ±∞ for a nonzero difference over it, with p from the limit (0, or 1 on the other side) and a CI of width 0.

A fit takes any sample its tests can use, and a test that needs more values returns `TooFewObservations`. With one value in a group, Mann–Whitney, Kolmogorov–Smirnov, Anderson–Darling and the pooled t work (the pooled t needs 3 values in both groups together); Welch's t, the variance ratio and Brunner–Munzel need 2 in each group.

`Method::Permutation { n_perm, seed }` takes the p-value from a permutation null instead:

- There are `n_perm` draws in total. Draw 0 is the observed data and draws `1..n_perm` are random, so p = `#{draws with T ≥ T_observed} / n_perm` ≥ `1/n_perm`.
- `T` is the statistic for `Greater`, its negation for `Less` and its absolute value for `TwoSided`.
- A draw equal to the observed statistic on paper counts, however its arithmetic rounds, and `perm.null` holds it as the observed value. Data typed with decimals are compared exactly; for data without a decimal step (logs, residuals), and for `Ols`, draws within the rounding error of the statistic tie. The `resample` module docs have the rule.
- Sign flips enumerate all `2ⁿ` patterns instead when `n < 64` and `2ⁿ ≤ n_perm`. Then `perm.n_draws = 2ⁿ` and `perm.exact` is true.
- `statistic` and `df` stay the analytic test's.
- The draws are the published stream of `draw_permutation` and `draw_sign_flips`, except for `TableH::Independence`, which draws whole tables with the observed margins at a cost that does not depend on the counts (rule in the docs of `Table::test`).
- A hypothesis without a permutation column below returns `Unsupported`. `n_perm = 0` is a `DomainError`; `n_perm` above `u32::MAX`, or more draws than memory can hold (16 bytes each), is `TooLarge`.

The result's `perm` field holds the details:

- `perm.null` holds `T` of every draw in draw order, draw 0 the observed data, NaN for a failed draw. It goes straight into `resample::null_z` and `resample::min_p_value`.
- `perm.null_err` holds how far rounding can have moved each value of `null`, 0 where it is exact or ties the observed one. `min_p_value(&[&null], Some(&[&null_err]))` equals `p_value`.
- `perm.null_max` is the largest `T` among the random draws. It shows how far the observed statistic is past the `1/n_perm` floor.
- `perm.failed` counts the draws whose statistic is NaN (no spread, or a degenerate OLS design). Each counts as extreme and makes `null_max` +∞. A NaN observed statistic gives p = NaN. An infinite draw is not a failed one.

Five tests draw a statistic of their own. For `SignedRank` it is W⁺ less its mean, so `null` and `null_max` are on that centred scale while `statistic` is W⁺. For Mann–Whitney it is U − nA·nB/2, so `null` and `null_max` are on that centred scale while `statistic` is U. For Brunner–Munzel it is the statistic itself, ±∞ for a draw that separates the groups. For `KolmogorovSmirnov` it is the side's own statistic (D⁺, D⁻ or D), counted upward on every side, never negated. For the two-sample `AndersonDarling` it is A².

| Fit | Hypothesis `h` | Test | Sides | Permutation | CI | Effect kinds (default first) |
|---|---|---|---|---|---|---|
| `OneSample::fit(x)` | `OneSampleH::Mean { mu0 }` | one-sample t, df n − 1 | all | sign flips of `x − mu0` | t CI of the mean | `CohenD`, `HedgesG`, `Unstandardised` |
| `OneSample::fit_paired(a, b)` | `OneSampleH::Mean { mu0 }` on `a − b` | paired t | all | sign flips of `a − b − mu0` | t CI of the mean difference | `CohenD` (d_z), `HedgesG`, `Unstandardised` |
| `OneSample::fit(x)`, `OneSample::fit_paired(a, b)` | `OneSampleH::SignedRank { mu0 }` | Wilcoxon signed-rank W⁺, the sum of the ranks of \|d\| over d = x − mu0 > 0 (or a − b − mu0), df `None`; p exact with ties and zeros; zeros keep their place in the ranking, as in R; p = 1 when every d is 0 | all | sign flips of the ranks | — | `RankBiserial` |
| `OneSample::fit(x)`, `OneSample::fit_paired(a, b)` | `OneSampleH::Skewness` | D'Agostino skewness Z (n ≥ 8), df `None`; NaN on constant data | all | — | — | — |
| | `OneSampleH::KolmogorovSmirnov { dist, exact }`, `dist` any `&dyn dist::ContinuousCdf` (the ready-made ones need feature `dist`) | one-sample Kolmogorov–Smirnov D⁺ (`Greater`: ECDF above `dist`'s CDF, as R and SciPy), D⁻ or D, df `None`; one-sided p exact; two-sided p as `exact: KsExact` says (`Auto`: within 1e-12 at every n, from a table, Durbin's matrix or a corrected approximation; `Always`: the matrix; `Never`: the approximation) | all | — | — | — |
| | `OneSampleH::AndersonDarling { dist }`, `dist` as for `KolmogorovSmirnov` | Anderson–Darling A² against `dist`, more weight in the tails than Kolmogorov–Smirnov, df `None`; p from the null distribution at the given n (stored series, within 1e-12) | `TwoSided` | — | — | — |
| | `OneSampleH::Normality` | Anderson–Darling A² with the mean and sd of the data (n ≥ 3), df `None`; p from the null distribution at the given n (stored series, within 0.04% for p from 0.001 up); NaN on constant data | `TwoSided` | — | — | — |
| `TwoSample::fit(a, b)` | `TwoSampleH::Mean { var }`, `var` = `VarAssumption::Equal` (pooled) or `Welch` | two-sample t | all | shuffle the pooled values, first nA are group A | pooled or Welch t CI of `mean(a) − mean(b)` | `CohenD` (pooled sd), `HedgesG`, `GlassDelta { control: Group::A \| Group::B }`, `Unstandardised` |
| | `TwoSampleH::Var` | F = var(a)/var(b), df nA − 1, df2 nB − 1 | all | — | — | `VarianceRatio` |
| | `TwoSampleH::Rank { method: RankMethod::Auto }` | Brunner–Munzel when both groups have at least 10 values, do not separate completely and are not all tied, else Mann–Whitney; `rank_method` of the result names it | all | Brunner–Munzel, or Mann–Whitney where a group has one value or every value is tied | where the analytic test is Brunner–Munzel | `ProbSuperiority`, `RankBiserial` |
| | `TwoSampleH::Rank { method: RankMethod::MannWhitney }` | Mann–Whitney U of a, df `None`; exact without ties, and with ties where that is quick, else an approximation (rule in the docs of `TwoSample::test`) | all | shuffle the pooled values, first nA are group A | — | `ProbSuperiority`, `RankBiserial` |
| | `TwoSampleH::Rank { method: RankMethod::BrunnerMunzel }` | Brunner–Munzel t (positive when A tends larger), t df; for separated groups ±∞ with df and p NaN, NaN when all tied | all | shuffle the pooled values, first nA are group A; each draw recomputes the statistic; gives a p for separated groups too | t CI of P(A > B) + ½·P(A = B), clipped to [0, 1] | `ProbSuperiority`, `RankBiserial` |
| | `TwoSampleH::KolmogorovSmirnov` | Kolmogorov–Smirnov D⁺ (`Greater`: CDF of a above b's, as R and SciPy), D⁻ or D, df `None`; p conditional on the pooled values, so ties count; exact while that is quick, and longer where the large-sample form would be more than 1% off, else that form (rule in the docs of `TwoSample::test`) | all | relabel the pooled sorted values, first nA shuffled positions are a | — | — |
| | `TwoSampleH::AndersonDarling` | Anderson–Darling A² (Scholz & Stephens, not standardized), df `None`; p conditional on the pooled values, so ties count; exact in small samples, else an approximation (rule and errors in the docs of `TwoSample::test`) | `TwoSided` | relabel the pooled sorted values, first nA shuffled positions are a | — | — |
| `Groups::fit(&[&[f64]])` | `GroupsH::Omnibus` | one-way ANOVA F | `TwoSided` (any difference) | shuffle the pooled values, refill the groups in order | — | `EtaSquared`, `OmegaSquared` |
| `Bivariate::fit(a, b, CorMethod::Pearson)` | `BivariateH::Zero` | t of r, df n − 2 | all | shuffle `b` against `a` | Fisher-z CI of ρ (needs 4 pairs) | `R`, `RSquared` |
| `Bivariate::fit(a, b, CorMethod::Spearman)` | `BivariateH::Zero` | t of r_s, df n − 2; p exact without ties up to n = 20, above that a corrected t tail; with ties exact where that is quick, else an approximation (see below) | all | shuffle `b` against `a` | Fisher-z CI with the Bonett–Wright standard error (needs 4 pairs) | `SpearmanRho` |
| `Bivariate::fit(a, b, CorMethod::Kendall)` | `BivariateH::Zero` | S, concordant minus discordant pairs, df `None`; p exact without ties up to n = 100, and with ties where that is quick, else an approximation (see below) | all | shuffle `b` against `a` | — | `KendallTauB` |
| `Table::fit(&[&[f64]])` | `TableH::Independence { method: TableMethod::Auto }` (the `Default` method) | `Exact` for a 2×2 table, `ChiSq` for a larger one, by the shape alone | as the method | as `ChiSq` | as the method | 2×2: `OddsRatio`, `CramersV`; larger: `CramersV` |
| | `method: Exact` | Fisher's exact test of a 2×2 table of whole counts, statistic the top-left count, df `None`; two-sided twice the smaller tail, so it agrees with the CI | all, `Greater` an odds ratio above 1 | — | conditional CI of the odds ratio | `OddsRatio` (conditional), `CramersV` |
| | `method: ChiSq` | Pearson χ², no Yates correction | `TwoSided` (any association); 2×2: all | random tables with the observed margins, the law of shuffling the column labels of the counted units (integer counts, `TwoSided`) | 2×2 of whole counts: Cornfield's CI of the odds ratio, agrees with the test | 2×2: `OddsRatio` (sample), `CramersV`; larger: `CramersV` |
| | `method: ChiSqCorr` | χ² of a 2×2 table of whole counts with Yates' correction, as R `chisq.test` | all | — | Cornfield's CI with continuity correction, agrees with the test | `OddsRatio` (sample), `CramersV` |
| `Counts::fit(observed)` | `CountsH::Expected(expected)` | χ² goodness of fit | `TwoSided` (any difference) | — | — | `CohenW` |
| `Proportion::fit(successes, n)` | `ProportionH::Rate { p0, method }` | `method: Exact` (the `Default`): exact binomial, two-sided twice the smaller tail; `Wilson`: score test, as R `prop.test(correct = FALSE)`; `WilsonCorr`: with continuity correction, as R `prop.test`; n ≤ 2⁵³ | all | — | of the same `method`, so it agrees with the test: Clopper–Pearson, as R `binom.test`; Wilson; Wilson with continuity correction | `Unstandardised` (p̂ − p0) |
| `Ols::fit(x, n, p, y)` | `OlsH::Columns(&[usize])` | one column: t of its coefficient, df n − p; more: partial F on (k, n − p) | one column: all; more: `TwoSided` (any difference) | Smith method: the tested columns residualised against the others, row-shuffled, projected off the others again | one column: t CI of the coefficient | `PartialR2`, `CohenF2` |
| `Logistic::fit(x, n, p, y)`, `y` of 0 and 1 | `LogisticH::Added(&[f64])` | score z of one column added to `x`, from the fit without it, df `None` | all | — | — | — |

**Spearman's p without ties above n = 20 is this crate's own approximation**, so it differs from SciPy's and R's. It is the t tail with the exact 4th and 6th moments of r_s and a series fitted to exact p-values. Largest error of the two-sided p against the exact p:

| n | p ≥ 0.01 | p ≥ 0.001 | p ≥ 1e-4 | p ≥ 1e-6 | p ≥ 1e-8 | p ≥ 1e-10 | plain t near p = 0.01, too small by | plain t near p = 0.001, too small by |
|---|---|---|---|---|---|---|---|---|
| 21 | 0.02% | 0.05% | 0.07% | 0.3% | 0.6% | 2.1% | 11% | 27% |
| 24 | 0.02% | 0.02% | 0.10% | 0.2% | 0.3% | 0.6% | 9% | 24% |

For n = 30 to 200 it is within 1.2% of simulated tails down to 1e-10. Next to a perfect order, below 1e-12, p can be hundreds of times too small. It is not below 2/n!, the p of a perfect order, which is exact.

SciPy's p is the plain t, with ties or without: `2.0 * dist::StudentT::new(r.df.unwrap())?.sf(r.statistic.abs())` from the result `r`, with the trait `dist::ContinuousCdf` in scope. R's is an Edgeworth series, which returns 0 for small p. An exact two-sided p, Spearman's or Kendall's, is min(1, 2·smaller tail).

**With ties, Spearman's and Kendall's p come from the null distribution given the ties in both samples.** SciPy and R use the plain t and the normal there, which can be off by about 60% at p = 0.01 (3 levels, n = 10). The p is exact where the count is quick: always up to 13 pairs, up to about 30 pairs on 3 equally common levels under Spearman and 60 under Kendall, and for thousands of pairs on few levels where one value takes up nearly all of both samples. A sample with two distinct values makes it the rank-sum test of the other sample. Elsewhere p is a sum of Pearson curves with the moments of the null, which is also what Kendall uses without ties above n = 100. Its error is about 0.3% in the median for p ≥ 0.001. The worst cases have one dominant value in each sample, where p can be about half of the true one. With three equally common values in both samples and about 120 pairs, Spearman's is up to 23% off. Below 1e-5 p can be 10 times too small and more. `Method::Permutation` avoids the approximation. The docs of `Bivariate::test` have the full rule and the error tables.

`Ols::fit` takes `x` column-major `n × p` with the intercept column included by the caller (none is added) and propagates NaN: a NaN in `x` or `y` makes every output NaN (drop rows first with `nan::complete_rows`). The fit's methods `coef()`, `se()`, `t()` and `p_values()` (two-sided) give one value per column, and `df_resid()`, `sigma()` and `r_squared()` one for the fit (R² centred when a column is constant, as R `summary.lm` with an intercept; uncentred otherwise). A rank-deficient `x` is a `RankDeficient { column }` error naming the column R's `lm` reports as `NA` (in a dummy trap with the intercept last it names the last dummy, where R reports the intercept); nothing is dropped. Under `Permutation`, a constant tested column (the intercept) is a `DomainError`.

`Logistic::fit` takes `x` the same way and `y` of 0 and 1, and propagates NaN too. Its methods are `coef()` (log-odds), `mu()` (the fitted probabilities) and `separated()`, true when a combination of the columns splits the 0s from the 1s: the coefficients then have no finite value, and the score z stays finite and is that of the rows not split off. One fit serves any number of added columns, each tested on its own.

```rust
use commonstats::htest::*; // every fit, hypothesis and option type, and Sidedness
use commonstats::resample;
let f = TwoSample::fit(&a, &b)?;
let h = TwoSampleH::Mean { var: VarAssumption::Welch };
let r = f.test(h, Sidedness::Greater, Method::Analytic)?; // H1: mean(a) > mean(b)
f.ci(h, 0.95)?;
f.effect_size(h, EffectKind::GlassDelta { control: Group::B })?;
f.test(TwoSampleH::Var, Sidedness::TwoSided, Method::Analytic)?;
// the same test with a permutation p
let r = f.test(h, Sidedness::Greater, Method::Permutation { n_perm: 9999, seed: 42 })?;
let info = r.perm.unwrap();
info.null_max;
resample::null_z(&info.null)?; // how far t is past its null, in sds
```

p-values across many tests:

```rust
p_adjust_bh(p: &[f64])                     -> Result<Vec<f64>> // Benjamini–Hochberg, as R p.adjust(p, "BH")
// in `resample`; nulls hold one statistic per draw, draw 0 observed, larger more extreme
// err, errs: the rounding error of each value, which sets the ties; with None they are guessed from the spread of the null
resample::p_fwe(null_max: &[f64], stat: &[f64], err: Option<(&[f64], &[f64])>) -> Result<Vec<f64>> // #{b : null_max[b] ≥ stat[j]} / B; NaN draws count as extreme, a NaN stat[j] gives NaN
resample::min_p_value(nulls: &[&[f64]], errs: Option<&[&[f64]]>) -> Result<f64> // min-p combination of nulls drawn with the same draws
resample::null_z(null: &[f64])                  -> Result<f64>      // (s_0 − mean s_{b≥1}) / population sd s_{b≥1}
resample::sign_flip_draws(n: usize, n_perm: u64) -> (u64, bool)     // (2ⁿ, true) when n < 64 and 2ⁿ ≤ n_perm, else (n_perm, false)
```

### C. Distributions *(requires feature `dist`)*

All items in this section live in the `commonstats::dist` module (not the crate
root). Each constructor returns `Result<Self>`. All implement `.cdf(x)`, `.sf(x)`,
`.quantile(p) -> Result<_>` (continuous also `.isf(q) -> Result<f64>`, the
upper-tail critical value solved on `q` directly), the moment accessors (`.mean()`, `.variance()`,
`.sd()`, `.skewness()`, `.kurtosis_excess()`, `.entropy()`), plus `.density(x)` /
`.log_density(x)` (continuous) or `.mass(k)` / `.log_mass(k)` (discrete).
A moment is `None` where it is undefined or where the type does not provide it: skewness and excess kurtosis come from Normal, StudentT, ChiSquared, Uniform, Exponential, Gamma, InverseGaussian and Poisson only, entropy from Normal, Uniform, Exponential and Cauchy.
The continuous types also have `.ln_cdf(x)` and `.ln_sf(x)`, required methods of the trait `ContinuousCdf`: the natural log of the cdf and sf, computed in log form, so they stay finite and accurate where the tail underflows (`Normal::new(0.0, 1.0)?.ln_cdf(-40.0)` ≈ −804.6).
`ContinuousCdf`, `Distribution` and `Bound` are compiled without the feature too, so `OneSampleH::KolmogorovSmirnov` and `OneSampleH::AndersonDarling` can take a distribution of your own.

Continuous distributions (all but StudentizedRange) implement `Sampler::sample(&mut rng) -> f64` and discrete ones `DiscreteSampler::sample(&mut rng) -> i64`. A word is one 32-bit output of the RNG. A draw takes a number of words, given per sampler in its doc, and is a deterministic function of the words it reads.

| Distribution | How `sample` draws |
|---|---|
| Normal, LogNormal | the ziggurat normal (Marsaglia & Tsang 2000, with Doornik's 2005 separate layer and position bits): one 64-bit word (two words) on about 99% of draws, more on a rejection or in the tail. A Normal draw reaches about ±13σ. |
| Exponential, Weibull | the Exponential's own ziggurat, with the same word counts. An Exponential draw reaches about 52/λ. |
| Cauchy | the ratio of two ziggurat normals. It reaches about 5·10¹⁷ times its scale. |
| Uniform | inversion of a 52-bit uniform (two words, a 2⁻⁵² grid on `[a, b]`) |
| Gamma, ChiSquared | Marsaglia–Tsang rejection on the ziggurat normal (the Exponential draw at shape 1, half a squared normal at shape ½); a variable number of words |
| StudentT, FisherF, Beta | composed normal and gamma draws (in logs below shape 0.1); a variable number of words |
| InverseGaussian | Michael–Schucany–Haas; a variable number of words |
| Bernoulli | `u < p`; below min(p, 1−p) = 10⁻³ an exact draw of the rarer outcome from a 52-bit uniform |
| Poisson | sequential inversion below λ = 25, PTRS rejection above |
| Binomial | sequential inversion below n·min(p, 1−p) = 25, BTRS rejection above |
| NegBinomial | Gamma–Poisson mixture |
| Hypergeometric | inversion searched outward from the mode below sd = 15, HRUA rejection above |
| Geometric | 1 plus the integer part of a scaled Exponential draw |

Inversion takes one word, and a second one within 2⁻¹⁰ of either end, so it reaches tail probabilities down to 2⁻⁶⁵.

`Sampler::sample_inverse_cdf` gives the inverse draw for every continuous family, so draws from one seed stay coupled across a grid of parameters, at the cost of a quantile per draw. `sample` is coupled only where a draw is one parameter-free draw moved by the parameters: Uniform, Normal, LogNormal, Exponential, Weibull and Cauchy.

`sample` takes any `rng::RandomSource`. `CommonStatsRng` is the default and the only source with the `(seed, draw_id)` reproducibility contract. Another crate's 64-bit generator goes through `rng::from_fn`: `dist::Normal::new(0.0, 1.0)?.sample(&mut rng::from_fn(|| small_rng.next_u64()))`. For a 32-bit generator, implement `RandomSource::next_u32` on your own type. With `from_fn` a word, 32-bit or 64-bit, is one call of the closure.

Every scale, shape, rate and df parameter of the continuous families must be finite and at least `f64::MIN_POSITIVE`; a subnormal one is a `DomainError`.

```rust
// continuous
dist::Normal::new(mean: f64, sd: f64)          // N(μ, σ)
dist::StudentT::new(df: f64)                   // Student's t; df = ∞ allowed, the standard normal
dist::ChiSquared::new(k: f64)                  // χ²(k)
dist::FisherF::new(dfn: f64, dfd: f64)         // F(d1, d2)
dist::Uniform::new(a: f64, b: f64)             // Uniform[a, b]
dist::Exponential::new(rate: f64)              // Exp(λ)
dist::Cauchy::new(loc: f64, scale: f64)        // Cauchy (no moments)
dist::Weibull::new(shape: f64, scale: f64)     // Weibull
dist::LogNormal::new(mu: f64, sigma: f64)      // Log-normal
dist::Gamma::new(shape: f64, rate: f64)        // Γ(α, β)
dist::Beta::new(alpha: f64, beta: f64)         // Beta on [0, 1]
dist::InverseGaussian::new(mean: f64, shape: f64) // IG(μ, λ), variance μ³/λ
dist::StudentizedRange::new(k: f64, df: f64)  // Tukey's q(k, ν); 1 < k ≤ 1e6, df = ∞ allowed, no moments
dist::StudentT::new(5.0)?.loc_scale(10.0, 2.0)? // any continuous type: the distribution of loc + scale·X

// multivariate
dist::MultivariateNormal::new(mean: &[f64], cov: &[f64]) // N_p(μ, Σ), Σ column-major p × p, symmetric; log_density, density, mahalanobis_sq, entropy, sample(rng, out)
dist::MultivariateNormal::from_cholesky(mean: &[f64], l: &[f64]) // from the lower Cholesky factor L of Σ = L·Lᵀ
dist::MultivariateNormal::new_with(mean, cov, precision: MvnPrecision) // and from_cholesky_with; Auto (default): double-double solve where the condition number of Σ with variances scaled to 1 passes ≈ 1e3; F64: f64 path only

// discrete
dist::Bernoulli::new(p: f64)                   // Bernoulli(p)
dist::Binomial::new(n: i64, p: f64)            // Binom(n, p)
dist::Poisson::new(lambda: f64)                // Poisson(λ)
dist::Geometric::new(p: f64)                   // trials until first success
dist::NegBinomial::new(r: f64, p: f64)         // failures before the r-th success, success probability p (SciPy nbinom(r, p), R dnbinom(size, prob))
dist::NegBinomial::from_mean_size(mu: f64, size: f64) // R's (size, mu): variance μ + μ²/size
dist::Hypergeometric::new(big_n: i64, k: i64, n: i64) // hypergeometric; TooLarge for sd above 1e7 or N above 2^53
```

### D. Transforms

All items in this section live in the `commonstats::transform` module (not the
crate root).

```rust
transform::rank(v: &[f64], ties: Ties)   -> Result<Vec<f64>> // 1-based ranks; ties = Average|Min|Max|Dense|Ordinal
transform::normal_scores(v: &[f64])      -> Result<Vec<f64>> // Blom (1958) rankits
transform::box_cox(v: &[f64], lambda: f64)     -> Result<Vec<f64>> // Box–Cox power (positive data)
transform::yeo_johnson(v: &[f64], lambda: f64) -> Result<Vec<f64>> // Yeo–Johnson power (all reals)
transform::quantile_normalize(matrix: &[&[f64]], infinities: Infinities) -> Result<Vec<Vec<f64>>> // column rank-averaging; infinities = AsMissing|AsExtremes

// requires feature `dist`
transform::quantile_map(x: f64, from: &D1, to: &D2) -> Result<f64> // transport between scales
```

### E. Density & histograms

`Kde` and `histogram` live in the `commonstats::density` module; `Histogram` and
`HistResult` live in `commonstats::accum`. `density::histogram` is the batch form
of the streaming `Histogram` accumulator, with bin rules and variable-width edges.

```rust
density::Kde::fit(xs: &[f64], kernel: density::Kernel, bandwidth: density::Bandwidth) -> Result<density::Kde>
                          // kernel = Gaussian|Epanechnikov; bandwidth = Silverman|Scott|Fixed(h); the two rules are widened 2.214-fold for Epanechnikov
                          // -> Kde { .density(x), .evaluate(grid), .bandwidth(), .n() }; an entry of .evaluate can differ from .density in the last digits
density::histogram(xs: &[f64], bins: density::Bins) -> Result<accum::HistResult>
                          // bins = Rule(Sturges|FreedmanDiaconis|…)|Fixed(k)|Width(w)|Edges
                          // HistResult { counts, edges, underflow, overflow, nan }
                          // .values(norm) -> Vec<f64>; norm = Count|Density|Probability

accum::Histogram::new(lo: f64, hi: f64, n_bins: usize) -> Result<Histogram> // fixed-bin accumulator, mergeable
                          // .counts(), .edges(), .underflow(), .overflow(), .ecdf()
```

A histogram has at most `accum::MAX_BINS` (1e7) bins, whether it comes from `Histogram::new`, `Bins::Fixed`, `Bins::Width`, a bin rule or `quantile_edges`; more is `TooLarge`. `Histogram::new` also needs a finite range with `hi − lo` finite and wide enough for strictly increasing edges.

### F. Linear algebra

All items in this section live in the `commonstats::linalg` module. Matrices are `f64`, column-major. Every function checks its slice lengths and returns `MismatchedLengths` (`DomainError` for `gram`) on a mismatch.

```rust
linalg::qr(x: &[f64], n: usize, p: usize) -> Result<Qr> // Householder QR, n ≥ p, no pivoting; RankDeficient { column } by R lm's rule (tol 1e-7)
    // Qr: .n(), .p(), .refactor(x) -> Result<()>, .solve_ls(y) -> Result<Vec<f64>>,
    //     .apply_qt(y) / .apply_q(y) / .project_out(y) (y ← (I − QQ')y) -> Result<()>,
    //     .xtx_inv() -> Vec<f64> (p × p)
linalg::cholesky(a: &mut [f64], n: usize) -> Result<()>  // in place, lower L; NotPositiveDefinite { column }
linalg::solve_lower(l: &[f64], n: usize, x: &mut [f64]) -> Result<()>   // x ← L⁻¹x
linalg::solve_lower_t(l: &[f64], n: usize, x: &mut [f64]) -> Result<()> // x ← L'⁻¹x
linalg::gram(vectors: &[f64], m: usize) -> Result<Vec<f64>>  // Σ v v' over contiguous vectors of length m; m × m
linalg::tridiag_top_k(d: &[f64], e: &[f64], k: usize) -> Result<SymEig> // k largest eigenpairs of the symmetric tridiagonal T (diagonal d, length m; off-diagonal e, length m − 1)
    // SymEig { n, values (ascending), vectors (column-major n × values.len()) }; largest-magnitude entry of each vector positive
    // bisection + inverse iteration, as LAPACK dstebz + dstein; NonFinite for non-finite entries, DomainError for k > m, TooLarge for m·k > 1e8; NoConvergence { iterations }
```

`cholesky`, its solves and `gram` fix their summation order (each entry sums its terms in a stated order, one at a time), so a result is the same bits wherever the same order is used.

### G. Accumulators and streaming

All items in this section live in the `commonstats::accum` module. An accumulator takes values one at a time, and two accumulators merge into one. So a statistic can be computed over a stream, or in chunks on several threads that are merged at the end. The batch functions of section A are wrappers over these accumulators, except where the statistic needs the data sorted (`median`, the quartiles of `describe`, `kendall_tau`).

```rust
// trait Accumulator
A::empty()               -> A            // the state before any data
a.update(x: A::Item)                     // fold one value in
a.finalize()             -> A::Output    // read the result; the accumulator stays usable
// trait Mergeable
a.merge(other: &A)       -> Result<()>   // fold another accumulator in
accum::from_slice::<A: Default>(xs: &[f64]) -> A  // A::default() with every value of xs folded in
```

| Accumulator | `finalize()` | Other readers |
|---|---|---|
| `accum::simple::Count` | `u64`, the number of values, NaN included | |
| `accum::simple::Sum` | `f64`, the Neumaier-compensated sum | |
| `accum::simple::MinMax` | `Option<(f64, f64)>`, `None` before the first value | |
| `accum::moments::Variance` | `f64`, the sample variance | `.count()`, `.mean()`, `.var(ddof)`, `.sd(ddof)` |
| `accum::moments::Moments` | `f64`, the excess kurtosis | `.count()`, `.mean()`, `.var(ddof)`, `.skewness()`, `.kurtosis_excess()` |
| `accum::moments::CoMoment`, fed pairs `(x, y)` | `f64`, Pearson's r | `.count()`, `.cov(ddof)`, `.pearson()` |
| `accum::TDigest` | `accum::TDigestResult`, a snapshot with the same readers | `.quantile(q) -> Result<f64>`, `.cdf(x)`, `.count()`, `.nan_count()`, `.min()`, `.max()` |
| `accum::Histogram` | `accum::HistResult` | section E |

```rust
accum::TDigest::new(delta: f64) -> Result<TDigest> // delta ≥ 1: larger is more accurate and keeps more centroids
accum::TDigest::empty()         -> TDigest         // the default delta, 100
accum::quantile_edges(digest: &TDigest, k: usize) -> Result<Vec<f64>> // up to k + 1 quantile-spaced bin edges, repeats dropped, for density::Bins::Edges
accum::moments::Variance::from_slice_two_pass(xs: &[f64]) -> Variance // more accurate than the one-pass fold when the whole slice is at hand
```

The readers of `Variance`, `Moments` and `CoMoment` are accurate while the data's spread is inside the range each one documents, and NaN past it. The batch functions rescale and cover all finite data.

`TDigest` quantiles are approximate. The error is one of rank, not of value, and the type's doc lists it. `min`, `max`, `quantile(0)` and `quantile(1)` are exact. `quantile` and `cdf` copy the digest on each call, so for many queries call `finalize()` once and query the snapshot.

`merge` returns `MergeMismatch` when the two accumulators are configured differently: a `Histogram` with other edges, a `TDigest` with another `delta`, a `BootDist` with another `level`, a `NullDist` with another `observed` or `side`. `from_slice` does not compile for a `Histogram`, `NullDist` or `BootDist`, which need a configuration. Start from their `new`, or use `density::histogram`.

```rust
use commonstats::Ddof;
use commonstats::accum::moments::Moments;
use commonstats::accum::{Accumulator, Mergeable, TDigest, from_slice};

// one pass over a stream
let mut m = Moments::empty();
for x in [2.0, 4.0, 4.0, 5.0] {
    m.update(x);
}
// a second chunk, folded somewhere else (another thread, another file)
let other: Moments = from_slice(&[7.0, 9.0]);
m.merge(&other)?; // m now holds all six values
m.mean();
m.var(Ddof::Sample);
m.skewness();

// quantiles of a stream without storing it
let mut d = TDigest::empty();
for x in [2.0, 4.0, 4.0, 5.0, 7.0, 9.0] {
    d.update(x);
}
d.quantile(0.5)?; // approximate median
```

### H. Special functions

All items in this section live in the `commonstats::special` module. Each returns a plain `f64`, not a `Result`; the domain is in the function's doc. The measured accuracy is in the tables at the top of the `special` and `special::incomplete` module docs.

```rust
special::erf(x: f64)       -> f64 // error function
special::erfc(x: f64)      -> f64 // 1 − erf(x)
special::erf_inv(x: f64)   -> f64 // inverse of erf, x in (−1, 1)
special::erfc_inv(p: f64)  -> f64 // inverse of erfc, p in (0, 2)
special::gamma(x: f64)     -> f64 // Γ(x)
special::ln_gamma(x: f64)  -> f64 // ln|Γ(x)|
special::beta(a: f64, b: f64)    -> f64 // B(a, b)
special::ln_beta(a: f64, b: f64) -> f64 // ln|B(a, b)|
special::digamma(x: f64)   -> f64 // ψ(x)
special::gamma_p(a: f64, x: f64) -> f64 // regularized lower incomplete gamma P(a, x)
special::gamma_q(a: f64, x: f64) -> f64 // regularized upper incomplete gamma Q(a, x) = 1 − P(a, x)
special::beta_reg(a: f64, b: f64, x: f64)     -> f64 // regularized incomplete beta I_x(a, b)
special::inv_beta_reg(a: f64, b: f64, p: f64) -> f64 // the x with I_x(a, b) = p, p in [0, 1]
special::logsumexp(xs: &[f64]) -> f64 // ln Σ exp(xᵢ); −∞ for an empty slice
special::logit(p: f64)     -> f64 // log-odds ln(p/(1 − p)), p in [0, 1]
special::logistic(x: f64)  -> f64 // 1/(1 + e^(−x)), the inverse of logit

// logs that stay accurate where the value itself underflows
special::incomplete::ln_gamma_p(a: f64, x: f64) -> f64 // ln P(a, x)
special::incomplete::ln_gamma_q(a: f64, x: f64) -> f64 // ln Q(a, x)
special::incomplete::ln_beta_reg(a: f64, b: f64, x: f64, y: f64) -> f64 // ln I_x(a, b), with y = 1 − x passed by the caller
```

### I. Random numbers and resampling

`CommonStatsRng` lives in `commonstats::rng`, the rest in `commonstats::resample`. A resample is a vector of row indices or signs over unchanged data, and the caller computes the statistic on it. Each draw is a function of `(seed, draw_id)` alone, so the results do not depend on the number of threads or on the order of the draws.

```rust
rng::CommonStatsRng::new(seed: u64, draw_id: u64) -> CommonStatsRng // the Philox4x32-10 word stream of one draw
    // .next_u32() -> u32, .fill_u32(dest: &mut [u32]), .bounded(n: NonZeroU32) -> u32 (unbiased integer in [0, n))
    // with feature `dist`: .uniform() and .uniform52() -> f64 inside (0, 1)
rng::CommonStatsRng::new_tagged(seed: u64, draw_id: u64, tag: u64) -> CommonStatsRng // a separate stream for the same (seed, draw_id); tag = one of rng::STREAM_TAG_*
rng::from_fn(f: F) -> FromFn<F> // F: FnMut() -> u64; any 64-bit generator as a source for the samplers of section C

resample::gen_resample_indices(scheme: Scheme, n: usize, draw_id: u64, seed: u64, out: &mut [u32]) -> Result<()>
                          // scheme = Permutation (a shuffle of 0..n) | Bootstrap (n draws with replacement); out.len() must be n
resample::gen_sign_flips(n: usize, draw_id: u64, seed: u64, out: &mut [f64]) -> Result<()> // +1.0 or −1.0 per row
resample::draw_permutation(n: usize, draw: u64, seed: u64, out: &mut [u32]) -> Result<()>  // the tests' draws, except for TableH::Independence: draw 0 is the identity, draw d ≥ 1 is gen_resample_indices
resample::draw_sign_flips(n: usize, draw: u64, seed: u64, exact: bool, out: &mut [f64]) -> Result<()> // the tests' draws: draw 0 is all +1.0; exact enumerates the 2ⁿ patterns
resample::run_serial(scheme: Scheme, base: &[&[f64]], n: usize, b: u64, seed: u64, statistic: F, dist: &mut D) -> Result<()>
                          // draws 1..=b on one thread: statistic(base, idx) -> f64 of each draw is folded into dist

resample::NullDist::new(observed: f64, side: Sidedness) -> NullDist // accumulator of a permutation p; finalize() is (#extreme + 1) / (B + 1)
resample::NullDist::with_error(self, err: f64) -> Result<NullDist> // a bound on the rounding of the statistic: draws within 2·err tie
resample::BootDist::new(level: f64) -> Result<BootDist>            // accumulator of a percentile bootstrap CI; finalize() is a Ci
```

`p_fwe`, `min_p_value`, `null_z` and `sign_flip_draws` are in section B. `run_serial` with `b` draws gives the p of a permutation test with `n_perm = b + 1` and the same seed, except for `TableH::Independence`, which draws whole tables.

```rust
use commonstats::accum::Accumulator;
use commonstats::resample::{BootDist, Scheme, gen_resample_indices};

// percentile bootstrap CI of the mean
let data = [5.1, 4.9, 6.2, 5.5, 5.8];
let mut idx = [0u32; 5];
let mut boot = BootDist::new(0.95)?;
for draw_id in 0..2000 {
    gen_resample_indices(Scheme::Bootstrap, data.len(), draw_id, 42, &mut idx)?;
    let mean = idx.iter().map(|&i| data[i as usize]).sum::<f64>() / data.len() as f64;
    boot.update(mean);
}
let ci = boot.finalize(); // Ci { lower, upper, level }
```

## Accuracy

Accuracy is checked against reference values correct to about 1 ulp of f64, for every `dist::continuous` and `dist::discrete` distribution, `dist::MultivariateNormal`, `gamma_p`/`gamma_q`/`beta_reg` and their `ln_*` forms, `ln_gamma`, `ln_beta`, `inv_beta_reg`, the other special functions, the moments and the null distributions of the rank-sum and Kolmogorov–Smirnov tests.

A row passes when its relative error is at most 1e-14. Up to 1e-12 it passes only with r ≤ 10, where r counts how many times larger the error is than that of a backward-stable algorithm, or as a speed exception, which the module tables list. A NaN, an error for a valid input, a hang and a wrong discrete quantile always fail. When the tables were measured, symmetries (bit for bit), complements (within 5 ulps), monotonicity and quantile round trips were checked too. The crate root docs give the full rule, the one for log-valued results included. A test whose p-value is an approximation has its measured error in its docs instead; the limits above do not apply to it.

The `special`, `special::incomplete`, `dist::continuous`, `dist::discrete`, `dist::multivariate` and `htest` module docs carry the per-function tables. A fixed sample of the reference values, up to 2,000 per function spread evenly over its input regimes and without the exceptions those tables list, is in `tests/fixtures/accuracy_*.json`, and `tests/accuracy.rs` replays it in `cargo test --features dist,bit-parity`. With the std float math the replay is ignored by default, because its last digits depend on the host; `cargo test --features dist --test accuracy -- --ignored` runs it.

The hypothesis tests, descriptives, density, transforms and linear algebra are checked against the oracle fixtures in `tests/fixtures/`, which `scripts/gen_oracle.py` makes. Most expected values come from mpmath at 60 decimal digits or from exact arithmetic, and SciPy and R, where they compute the quantity, are checked against them when a fixture is made (relative 1e-9 in most cases). The expected values of `Ols`, `Logistic` and `p_adjust_bh` come mainly from R, those of the linear algebra mainly from NumPy, SciPy and the NIST certified values. None of these is a dependency of the crate or of CI, which runs `cargo test` on the committed fixtures.

## Conventions policy

Every public statistic states its convention — `ddof`, definition, degrees of
freedom, sidedness, and any correction — plus the oracle it is validated
against, in its own rustdoc comment. `cargo doc --open` (or docs.rs) is the
reference for those per-item conventions; this guide does not restate them.
