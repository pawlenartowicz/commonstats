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
| `transform`    | (base)       | distribution-free transforms (rank, normal-scores, Box–Cox, Yeo–Johnson, quantile-normalize) |
| `htest`        | (base)       | hypothesis tests (OLS regression included), effect sizes, confidence intervals, Benjamini–Hochberg adjusted p |
| `linalg`       | (base)       | Householder QR least squares, Cholesky and its triangular solves, the Gram matrix, top-k tridiagonal eigenpairs (column-major `f64`) |
| `error`        | (base)       | `StatError`                                                       |
| `nan`          | (base)       | `clean`                                                            |
| `dist`         | `dist`       | continuous + discrete distribution objects (CDF/SF/PDF/quantile), PIT, and samplers |
| `rng`          | (base)       | counter-based Philox RNG (`CommonStatsRng`)                        |
| `resample`     | (base)       | permutation/bootstrap index generation, permutation-test draws (`draw_permutation`, `draw_sign_flips`, `sign_flip_draws`), `Method::Permutation` for the tests, p-values from stored nulls (`p_fwe`, `min_p_value`, `null_z`), `NullDist`/`BootDist` |

(Source: `Cargo.toml` `[features]`, `src/lib.rs` `pub mod` lines and header doc comment.)

Float math has two more features, neither of which changes the API:

| Feature | Float math through | Results |
|---|---|---|
| `std` (default) | `std`'s `f64` methods, the host's math library | faster; may differ between hosts by about an ulp |
| `bit-parity` | `libm` (pure Rust), even when `std` is on | the same bits on every target |
| `default-features = false` | `libm`; the crate is `no_std` + `alloc` | the same bits as `bit-parity` |

`bit-parity` wins over `std`, so no dependency can switch it off. The bit-parity promise holds for the same commonstats and `libm` versions, on targets with IEEE `f64` hardware arithmetic (not `i586`), NaN payload bits aside. `log1p` and the functions `std` lacks (`erf`, `erfc`, `tgamma`, `frexp`, `ldexp`, `scalbn`, `nextafter`) use `libm` in every build. The accuracy tables describe the `bit-parity` build.

## API reference

`&[f64]` in, value or struct out. NaNs are dropped (the crate's Omit
policy, `nan::clean`). Fallible items return `Result<T, StatError>`, abbreviated `Result<T>`
below.

### A. Descriptives & moments

```rust
count(xs: &[f64])             -> usize          // count of finite values
sum(xs: &[f64])               -> f64            // Neumaier-compensated sum
min(xs: &[f64])               -> Result<f64>    // minimum finite value
max(xs: &[f64])               -> Result<f64>    // maximum finite value
range(xs: &[f64])             -> Result<f64>    // max − min
median(xs: &[f64])            -> Result<f64>    // type-7 sample median
mean(xs: &[f64])              -> Result<f64>    // arithmetic mean
var(xs: &[f64], ddof: Ddof)   -> Result<f64>    // variance; ddof = Sample (n−1) | Population (n)
sd(xs: &[f64], ddof: Ddof)    -> Result<f64>    // standard deviation; ddof = Sample | Population
skewness(xs: &[f64])          -> Result<f64>    // Fisher–Pearson g1 (no bias corr.)
kurtosis_excess(xs: &[f64])   -> Result<f64>    // excess kurtosis (Fisher)
cov(a: &[f64], b: &[f64], ddof: Ddof) -> Result<f64> // covariance; ddof = Sample | Population
pearson(a: &[f64], b: &[f64])    -> Result<f64> // Pearson correlation r
describe(xs: &[f64])          -> Result<Describe> // 5-number summary + moments
```

### B. Hypothesis tests, confidence intervals and effect sizes

Each test is a fit type. `Type::fit(data)` checks and stores the data once (NaN dropped); the fit then answers three questions about a hypothesis `h`:

```rust
fit.test(h, side: Sidedness, method: Method) -> Result<TestResult> // statistic, df, df2, p_value, side, perm
fit.ci(h, level: f64)                        -> Result<Ci>         // two-sided CI { lower, upper, level }
fit.effect_size(h, kind: EffectKind)         -> Result<EffectSize> // { kind, value }; kind never Default
```

`Sidedness` is `Less`, `Greater` or `TwoSided`; `Greater` means the parameter is above its null value. `Method::Analytic` uses the reference distribution (t, F, χ², exact binomial). `EffectKind::Default` picks the hypothesis's usual measure, and the returned `EffectSize.kind` names it. A side, CI or effect kind that a hypothesis does not have is a `DomainError`.

`Method::Permutation { n_perm, seed }` takes the p-value from a permutation null instead: `n_perm` draws in total, draw 0 the observed data and draws `1..n_perm` random, so p = `#{draws with T ≥ T_observed} / n_perm` ≥ `1/n_perm`. `T` is the statistic for `Greater`, its negation for `Less` and its absolute value for `TwoSided`. Sign flips enumerate all `2ⁿ` patterns instead when `n < 64` and `2ⁿ ≤ n_perm` (then `perm.n_draws = 2ⁿ` and `perm.exact` is true). `statistic` and `df` stay the analytic test's. `perm.null_max` is the largest `T` among the random draws, to show how far the observed statistic is past the `1/n_perm` floor. `perm.failed` counts the draws whose statistic is NaN (no spread, or a degenerate OLS design); each counts as extreme and makes `null_max` +∞. `perm.null` holds `T` of every draw in draw order, draw 0 the observed data, NaN for a failed draw; it goes straight into `resample::null_z` and `resample::min_p_value`, and `min_p_value(&[&null])` equals `p_value`. The draws are the published stream of `draw_permutation` and `draw_sign_flips`, the same as neurostats's for the same data, seed and `n_perm`. A hypothesis without a permutation column below returns `DomainError`, as does `n_perm` of 0 or above `u32::MAX`, or more draws than memory can hold (8 bytes each).

| Fit | Hypothesis `h` | Test | Sides | Permutation | CI | Effect kinds (default first) |
|---|---|---|---|---|---|---|
| `OneSample::fit(x)` | `OneSampleH::Mean { mu0 }` | one-sample t, df n − 1 | all | sign flips of `x − mu0` | t CI of the mean | `CohenD`, `HedgesG`, `Unstandardised` |
| `OneSample::fit_paired(a, b)` | `OneSampleH::Mean { mu0 }` on `a − b` | paired t | all | sign flips of `a − b − mu0` | t CI of the mean difference | `CohenD` (d_z), `HedgesG`, `Unstandardised` |
| `TwoSample::fit(a, b)` | `TwoSampleH::MeanDiff { var }`, `var` = `VarAssumption::Equal` (pooled) or `Welch` | two-sample t | all | shuffle the pooled values, first nA are group A | pooled or Welch t CI of `mean(a) − mean(b)` | `CohenD` (pooled sd), `HedgesG`, `GlassDelta { control: Group::A \| Group::B }`, `Unstandardised` |
| | `TwoSampleH::VarRatio` | F = var(a)/var(b) | all | — | — | `VarianceRatio` |
| `Groups::fit(&[&[f64]])` | `GroupsH::Omnibus` | one-way ANOVA F | `Greater` | shuffle the pooled values, refill the groups in order | — | `EtaSquared`, `OmegaSquared` |
| `Bivariate::fit(a, b, CorMethod::Pearson)` | `BivariateH::Zero` | t of r, df n − 2 | all | shuffle `b` against `a` | Fisher-z CI of ρ (needs 4 pairs) | `R`, `RSquared` |
| `Table::fit(&[&[f64]])` | `TableH::Independence` | χ² independence (no Yates) | `Greater` | shuffle the column labels of the counted units (integer counts) | — | `CramersV` |
| `Counts::fit(observed)` | `CountsH::Gof { expected }` | χ² goodness of fit | `Greater` | — | — | `CohenW` |
| `Proportion::fit(successes, n)` | `ProportionH::Rate { p0 }` | exact binomial (as R `binom.test`) | all | — | Wald CI | `Unstandardised` (p̂ − p0) |
| `Ols::fit(x, n, p, y)` | `OlsH::Columns(&[usize])` | one column: t of its coefficient, df n − p; more: partial F on (k, n − p) | one column: all; more: `Greater` | Smith method: the tested columns residualised against the others, row-shuffled, projected off the others again | one column: t CI of the coefficient | `PartialR2`, `CohenF2` |

`Ols::fit` takes `x` column-major `n × p` with the intercept column included by the caller (none is added) and drops rows with a NaN in `x` or `y`. The fit's fields hold every coefficient's `coef`, `se`, `t` and two-sided `p`, with `df_resid`, `sigma` and `r_squared` (centred when a column is constant, as R `summary.lm` with an intercept; uncentred otherwise). A rank-deficient `x` is a `RankDeficient { column }` error naming the column R's `lm` reports as `NA`; nothing is dropped. Under `Permutation`, a constant tested column (the intercept) is a `DomainError`.

```rust
use commonstats::htest::*; // every fit, hypothesis and option type, and Sidedness
let f = TwoSample::fit(&a, &b)?;
let h = TwoSampleH::MeanDiff { var: VarAssumption::Welch };
let r = f.test(h, Sidedness::Greater, Method::Analytic)?; // H1: mean(a) > mean(b)
f.ci(h, 0.95)?;
f.effect_size(h, EffectKind::GlassDelta { control: Group::B })?;
f.test(TwoSampleH::VarRatio, Sidedness::TwoSided, Method::Analytic)?;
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
resample::p_fwe(null_max: &[f64], stat: &[f64]) -> Result<Vec<f64>> // #{b : null_max[b] ≥ stat[j]} / B; NaN draws count as extreme
resample::min_p_value(nulls: &[&[f64]])         -> Result<f64>      // min-p combination of nulls drawn with the same draws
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
Continuous distributions (all but StudentizedRange)
implement `Sampler::sample(&mut rng) -> f64` and discrete ones
`DiscreteSampler::sample(&mut rng) -> i64`. Sampling is inverse-CDF (one uniform
per draw) by default, with named fast paths: Bernoulli (`u < p`; below
min(p, 1−p) = 10⁻³ an exact draw of the rarer outcome from a 52-bit uniform), Poisson
(sequential inversion below λ = 10, PTRS rejection above), Binomial (sequential
inversion below n·min(p, 1−p) = 10, BTRS rejection above), NegBinomial
(Gamma–Poisson mixture), Hypergeometric (inversion searched outward from the
mode, one uniform), Gamma and ChiSquared (Marsaglia–Tsang rejection), and
InverseGaussian (Michael–Schucany–Haas). Rejection samplers use a variable number
of uniforms per draw; every draw is still a deterministic function of the
`(seed, draw_id)` stream.

```rust
// continuous
dist::Normal::new(mean: f64, sd: f64)          // N(μ, σ)
dist::StudentT::new(df: f64)                   // Student's t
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

// discrete
dist::Bernoulli::new(p: f64)                   // Bernoulli(p)
dist::Binomial::new(n: i64, p: f64)            // Binom(n, p)
dist::Poisson::new(lambda: f64)                // Poisson(λ)
dist::Geometric::new(p: f64)                   // trials until first success
dist::NegBinomial::new(r: f64, p: f64)         // negative binomial
dist::NegBinomial::from_mean_size(mu: f64, size: f64) // R's (size, mu): variance μ + μ²/size
dist::Hypergeometric::new(big_n: i64, k: i64, n: i64) // hypergeometric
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

// PIT (requires feature `dist`)
transform::pit(x: f64, dist: &D)                 -> f64         // probability-integral transform
transform::inv_pit(u: f64, dist: &D)             -> Result<f64> // inverse PIT
transform::quantile_map(x: f64, from: &D1, to: &D2) -> Result<f64> // transport between scales
```

### E. Density & histograms

`Kde` and `histogram` live in the `commonstats::density` module; `Histogram` and
`HistResult` live in `commonstats::accum`. `density::histogram` is the batch form
of the streaming `Histogram` accumulator, with bin rules and variable-width edges.

```rust
density::Kde::fit(xs: &[f64], kernel: density::Kernel, bandwidth: density::Bandwidth) -> Result<density::Kde>
                          // kernel = Gaussian|Epanechnikov; bandwidth = Silverman|Scott|Fixed(h)
                          // -> Kde { .density(x), .evaluate(xs), .bandwidth(), .n() }
density::histogram(xs: &[f64], bins: density::Bins) -> Result<accum::HistResult>
                          // bins = Rule(Sturges|FreedmanDiaconis|…)|Fixed(k)|Width(w)|Edges
                          // HistResult { counts, edges, underflow, overflow }
                          // .values(norm) -> Vec<f64>; norm = Count|Density|Probability

accum::Histogram::new(lo: f64, hi: f64, n_bins: usize) -> Result<Histogram> // fixed-bin accumulator, mergeable
                          // .counts(), .edges(), .underflow(), .overflow(), .ecdf()
```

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
    // bisection + inverse iteration, as LAPACK dstebz + dstein; DomainError for non-finite entries or k > m; NoConvergence { iterations }
```

`cholesky`, its solves and `gram` fix their summation order (each entry sums its terms in a stated order, one at a time), so a result is the same bits wherever the same order is used.

## Accuracy

The sweep in `scripts/accuracy_sweep.py` checks every `dist::continuous` and
`dist::discrete` distribution, `gamma_p`/`gamma_q`/`beta_reg` and their `ln_*` forms,
`ln_gamma`, `ln_beta`, and `inv_beta_reg` against mpmath; the crate root docs state
the accuracy policy and the `dist::continuous`, `dist::discrete`, and
`special::incomplete` module docs carry the per-function tables.

## Conventions policy

Every public statistic states its convention — `ddof`, definition, degrees of
freedom, sidedness, and any correction — plus the oracle it is validated
against, in its own rustdoc comment. `cargo doc --open` (or docs.rs) is the
reference for those per-item conventions; this guide does not restate them.

## Oracle harness

Fixtures are generated by `scripts/gen_oracle.py`, run manually on
a dev machine (`python scripts/gen_oracle.py [area ...]`, default all areas:
special, htest, dist, density, transform). It uses mpmath at 60 decimal digits
as the truth arbiter (Layer 1) and cross-checks bulk quantities against scipy
and R at generation time (Layer 2, `rel 1e-9`), stamping both cross-check
values into the fixture as permanent provenance. mpmath/scipy/R are
generation-time tools only, never crate or CI dependencies — CI runs `cargo
test` against the fixtures already committed in `tests/fixtures/`.

## CI gates

In `.github/workflows/ci.yml`:

- `cargo fmt --all -- --check`
- `cargo test --all-features` (the `test` profile is built at `opt-level = 2`; `--all-features` includes `bit-parity`)
- `cargo test --features dist` (the default `std` float math)
- `cargo clippy --all-targets --all-features -- -D warnings`, and again with `--features dist`
- `cargo doc --all-features --no-deps` with `RUSTDOCFLAGS=-D warnings`
- `cargo check --all-features --lib` on Rust 1.85, the MSRV (separate `msrv` job)
- `cargo build --all-features --target wasm32-unknown-unknown`, and again with `--features dist` (separate `wasm` job)
- `cargo test --features dist,bit-parity --target wasm32-wasip1 --test dist_oracle sampler_known_answers` under wasmtime: bit pins recorded on x86_64, checked on wasm32 (separate `parity` job)

The release workflow runs `cargo test --all-features` again before it publishes.
