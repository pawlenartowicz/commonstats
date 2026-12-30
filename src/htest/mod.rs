//! Hypothesis tests (named `htest` to avoid Cargo's `tests/` integration dir).
//!
//! Each test is a fit type: fit the data once, then ask the fit for the
//! `test`, `ci` or `effect_size` of a hypothesis; a fit has only the ones that
//! exist for it. Test statistics come off the accumulators; p-values come
//! straight from the `special` functions. No test needs the `dist` feature:
//! `OneSampleH::KolmogorovSmirnov` and `OneSampleH::AndersonDarling`, the tests of
//! a sample against a distribution, take any `ContinuousCdf`, and the feature adds
//! the ready-made ones.
//!
//! ## Choosing a test
//!
//! | Question | Data | Fit and hypothesis |
//! |---|---|---|
//! | Do the means differ? | two groups | [`TwoSample::fit`], [`TwoSampleH::Mean`] with [`VarAssumption::Welch`], which does not assume equal variances |
//! | Does one group tend to have larger values? | two groups | [`TwoSample::fit`], [`TwoSampleH::Rank`] with [`RankMethod::Auto`]: Brunner–Munzel when both groups have at least 10 values, do not separate completely and are not all tied, else Mann–Whitney |
//! | The same, at a level such as 0.001 with small groups | two groups | [`TwoSample::fit`], [`TwoSampleH::Rank`] with [`RankMethod::MannWhitney`] |
//! | Does the mean difference differ from 0? | pairs | [`OneSample::fit_paired`], [`OneSampleH::Mean`] |
//! | Do the differences tend to one side of 0? | pairs | [`OneSample::fit_paired`], [`OneSampleH::SignedRank`] |
//! | Do two groups have the same distribution? | two groups | [`TwoSample::fit`], [`TwoSampleH::AndersonDarling`] |
//! | Do the data come from a normal distribution? | one group | [`OneSample::fit`], [`OneSampleH::Normality`] |
//! | Do the data come from a given distribution, its parameters not estimated from them? | one group | [`OneSample::fit`], [`OneSampleH::AndersonDarling`], or [`OneSampleH::KolmogorovSmirnov`], which gives the tails less weight |
//!
//! ```
//! use commonstats::htest::*;
//!
//! let a = [5.1, 4.9, 6.2, 5.5, 5.8];
//! let b = [6.1, 5.9, 7.0, 6.5, 6.8];
//! let two = TwoSample::fit(&a, &b)?;
//! let (side, method) = (Sidedness::TwoSided, Method::Analytic);
//!
//! let means = two.test(TwoSampleH::Mean { var: VarAssumption::Welch }, side, method)?;
//! assert!((means.p_value - 0.015_578_914_185_812_5).abs() < 1e-14); // R: t.test(a, b)
//!
//! // Fewer than 10 values in a group, so `Auto` runs Mann–Whitney.
//! let ranks = two.test(TwoSampleH::Rank { method: RankMethod::Auto }, side, method)?;
//! assert_eq!(ranks.rank_method, Some(RankMethod::MannWhitney));
//! assert!((ranks.p_value - 8.0 / 252.0).abs() < 1e-15); // R: wilcox.test(a, b)
//!
//! let before = [1.0, 2.5, 3.0, 4.5, 5.0, 6.0, 7.5, 8.0];
//! let after = [1.0, 1.5, 3.5, 2.5, 5.0, 3.0, 6.0, 8.5];
//! let pairs = OneSample::fit_paired(&before, &after)?;
//! let signed = pairs.test(OneSampleH::SignedRank { mu0: 0.0 }, side, method)?;
//! assert!((signed.p_value - 7.0 / 32.0).abs() < 1e-15); // R: wilcox.test(before, after, paired = TRUE)
//! # Ok::<(), commonstats::StatError>(())
//! ```
//!
//! ## Coming from R or SciPy
//!
//! | Their call | The call here | What differs here |
//! |---|---|---|
//! | R `wilcox.test(a, b)` | [`TwoSampleH::Rank`] with [`RankMethod::MannWhitney`] | R uses the normal approximation when a group has 50 values or more. Where the p here is computed exactly, it equals R's with `exact = TRUE`. |
//! | SciPy `mannwhitneyu(a, b)` | [`TwoSampleH::Rank`] with [`RankMethod::MannWhitney`] | SciPy uses the normal approximation with ties, or when both groups have more than 8 values. |
//! | SciPy `brunnermunzel(a, b)` | [`TwoSampleH::Rank`] with [`RankMethod::BrunnerMunzel`] | The statistic has the opposite sign: here it is positive when `a` tends to have larger values. |
//! | R `wilcox.test(a, b, paired = TRUE)` | [`OneSample::fit_paired`], [`OneSampleH::SignedRank`] | Zero differences are treated the same. R uses the normal approximation from 50 pairs. It ranks the rounded differences, so equal differences of decimal data, such as 0.3 − 0.1 and 0.2, can miss their tie. |
//! | SciPy `wilcoxon(a, b)` | [`OneSample::fit_paired`], [`OneSampleH::SignedRank`] | SciPy drops zero differences by default, and for a two-sided test it reports the smaller of W⁺ and W⁻. Here zeros keep their place in the ranking, and the statistic is W⁺. |
//! | SciPy `ttest_ind(a, b)` | [`TwoSampleH::Mean`] | SciPy's default is Student's t. Here [`VarAssumption::default`] is Welch, as in R's `t.test`. |
//! | R `fisher.test(m)`, SciPy `fisher_exact(m)` | [`TableH::Independence`] with [`TableMethod::Exact`] | 2×2 tables only. The two-sided p is twice the smaller tail, so it always agrees with the interval. R and SciPy sum the outcomes no more likely than the observed one, which differs unless two row or column totals are equal. |
//! | R `chisq.test(m)`, SciPy `chi2_contingency(m)` | [`TableH::Independence`] with [`TableMethod::ChiSqCorr`] for a 2×2 table, [`TableMethod::ChiSq`] for a larger one | They apply Yates' correction to a 2×2 table by default. Here [`TableMethod::default`] is Fisher's exact test for one. |
//! | R `nortest::ad.test(x)`, statsmodels `normal_ad(x)` | [`OneSampleH::Normality`] | The statistic is the same. Their p is Stephens' formula. For p above 0.01 it is within 10% of the p here from n = 8 and within 6% from n = 20. `nortest` needs 8 values, this test 3. |
//! | SciPy `anderson(x)` | [`OneSampleH::Normality`] | The statistic is the same. SciPy before 1.17 gives critical values and no p. From 1.17, `method='interpolate'` gives a p kept between 0.01 and 0.15. |
//! | R `goftest::ad.test(x, "pnorm", mean, sd)` | [`OneSampleH::AndersonDarling`] with `dist::Normal` | The statistic is the same. R's p has an absolute error of up to 1e-4 from n = 7, so a small one can be far off: at n = 10 and A² = 15 it is 6e-5, where p is 9.4e-8. |
//! | SciPy `anderson_ksamp([a, b])` | [`TwoSampleH::AndersonDarling`] | SciPy standardizes the statistic and by default uses midranks: with `variant='right'` (`midrank=False` before 1.17) it is (A² − 1)/σ, with A² the statistic here and σ its sd without ties. Its p is kept between 0.001 and 0.25. |
//!
//! ## What the accuracy table covers
//!
//! The table below covers the null distributions of the rank-sum and
//! Kolmogorov–Smirnov p-values: the exact Mann–Whitney U and two-sample
//! Smirnov D without ties, and the one-sample D⁺ and D under `KsExact::Auto`.
//! It also has the Kolmogorov limit, which no p-value uses. The accuracy of the
//! two-sample Kolmogorov–Smirnov p-value with ties, and of its large-sample
//! form, is in the docs of [`TwoSample::test`]. The Anderson–Darling p-values are
//! approximations; their measured errors are in the docs of [`OneSample::test`]
//! and [`TwoSample::test`].
//!
//! Speed exception for the rank-sum p-value with ties, where it comes from a
//! Fourier inversion (rule in the docs of [`TwoSample::test`]): the absolute error
//! is below 1e-14, so the relative error is above 1e-12 for small p, up to 1e-5 at
//! p = 1e-9. For the largest samples the ranks are rounded, and it is an
//! approximation.
//!
//! <!-- accuracy:begin -->
//! ## Accuracy
//!
//! Worst relative error against the reference values (80999 rows). A cell shows the worst error in the bulk, then the worst over every row; "none" means no row of that function is in the bulk, and a dash means the function has no rows. The bulk is the regimes bulk, mean and mode, and quantile levels 0.01 to 0.99, with every shape parameter between 1e-3 and 1e6. `(n fail)` counts rows that miss the pass rule: relative error at most 1e-14, or at most 1e-12 with r at most 10, where r is the error in units of 2⁻⁵² times the condition scale of the row. A log-valued row whose exp(T) is a normal f64 with |T| above 1 must also have an absolute error at most 1e-12, with r at most 10 when it exceeds 1e-14.
//!
//! | Function | bulk / all |
//! |---|---|
//! | `Mann–Whitney exact: P(U ≤ k)` | 3.6e-14 / 3.6e-14 |
//! | `Mann–Whitney exact: P(U > k)` | 7.8e-14 / 7.8e-14 |
//! | `TwoSampleH::KolmogorovSmirnov: P(D > k/lcm(m, n))` | 9.2e-15 / 9.2e-15 |
//! | `Kolmogorov limit: P(K > z)` | 1.1e-15 / 1.9e-14 |
//! | `OneSampleH::KolmogorovSmirnov one-sided: P(D⁺ ≥ d)` | 8.6e-16 / 2.3e-15 |
//! | `OneSampleH::KolmogorovSmirnov two-sided: P(D ≥ d)` | 1.7e-13 / 1.8e-13 |
//!
//! - Exception for `Mann–Whitney exact` when `min(m, n) >= 22 and m + n >= 58 and U within 3.3 sd of its mean and p < 0.1`: speed exception, p is ½ less a Fourier sum with an absolute error of about 1e-16; counting takes 2 to 20 times longer (worst relative error 7.8e-14 over 10 rows, 6.2e-13 over 264,000 other points).
//! - Exception for `OneSampleH::KolmogorovSmirnov one-sided: P(D⁺ ≥ d)` when `n == 32 and x / scale < 0.01`: the sf steps backwards by one ulp between neighbouring points near sf 0.99 at n = 32, x = 7.8e-3 (libm build only) (1 point).
//! - Exception for `OneSampleH::KolmogorovSmirnov two-sided: P(D ≥ d)` when `n >= 12 and n·d² < 3.7 and p < 0.015`: speed exception, p is 1 − cdf there and the cdf comes from stored series; the exact matrix costs 14 to 230 times more at n = 17 to 80 (worst relative error 1.8e-13 over 7 rows, 3.4e-13 over 1.3 million random points).
//! <!-- accuracy:end -->
mod ad;
mod anova;
mod chi2;
pub(crate) mod ci;
mod cor;
mod effect;
mod fisher;
mod ks;
mod logistic;
mod mann_whitney_table;
mod ols;
mod one_sample;
mod padjust;
mod perm;
mod proportion;
mod rank;
mod rank_few;
mod rank_fourier;
mod rank_ties;
pub(crate) mod rankcor;
mod rankcor_count;
mod rankcor_ties;
mod result;
mod scale;
mod signed_rank;
mod signed_rank_table;
mod spearman_fit_table;
mod spearman_table;
mod steps;
mod stored_p;
mod tails;
mod two_sample;

pub use crate::Sidedness;
pub use anova::{Groups, GroupsH};
pub use chi2::{Counts, CountsH, Table, TableH, TableMethod};
pub use cor::{Bivariate, BivariateH, CorMethod};
pub use ks::KsExact;
pub use logistic::{Logistic, LogisticH};
pub use ols::{Ols, OlsH};
pub use one_sample::{OneSample, OneSampleH};
pub use padjust::p_adjust_bh;
pub use proportion::{Proportion, ProportionH, ProportionMethod};
pub use result::{Ci, EffectKind, EffectSize, Group, Method, PermInfo, TestResult};
pub use two_sample::{RankMethod, TwoSample, TwoSampleH, VarAssumption};

/// The null distributions behind the rank-sum, Kolmogorov–Smirnov,
/// Anderson–Darling, Spearman and Kendall p-values, at given sizes and without
/// data, for `tests/accuracy.rs`, `tests/htest_ad_oracle.rs` and
/// `tests/htest_rankcor_oracle.rs`.
/// Not part of the API.
#[doc(hidden)]
pub mod null {
    use crate::Sidedness;

    /// `P(U ≤ k)` of the Mann–Whitney U of samples of sizes `m` and `n` with
    /// no ties: the `Less` p-value of `RankMethod::MannWhitney` at `U = k`.
    pub fn mann_whitney_cdf(k: f64, m: usize, n: usize) -> f64 {
        super::rank::rank_sum_p(k, m, n, &[], Sidedness::Less)
    }

    /// `P(U > k)`: the `Greater` p-value at `U = k + 1`.
    pub fn mann_whitney_sf(k: f64, m: usize, n: usize) -> f64 {
        super::rank::rank_sum_p(k + 1.0, m, n, &[], Sidedness::Greater)
    }

    /// `P(D > k/lcm(m, n))` of the two-sided two-sample Smirnov D with no
    /// ties, the two-sided p-value of `TwoSampleH::KolmogorovSmirnov` at
    /// `m·n·D = (k + 1)·gcd(m, n)`. 1 for `k < 0`.
    pub fn smirnov2_sf(k: i64, m: usize, n: usize) -> f64 {
        let (mut a, mut b) = (m as u64, n as u64);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        let p = super::ks::Pooled2 {
            order: alloc::vec::Vec::new(),
            in_a: alloc::vec::Vec::new(),
            end: alloc::vec![true; m + n],
            m: m as u64,
            n: n as u64,
        };
        let dmn = u64::try_from(k + 1).unwrap_or(0) * a;
        super::ks::smirnov2_sf(&p, dmn, Sidedness::TwoSided)
    }

    /// `P(Σ(Rᵢ − Qᵢ)²/2 ≤ q)` of the ranks of `n ≥ 3` untied pairs: the
    /// `Greater` p-value of `CorMethod::Spearman` at `r_s = 1 − 12q/(n³ − n)`.
    pub fn spearman_cdf(q: f64, n: usize) -> f64 {
        let n = n as f64;
        super::rankcor::spearman_p(n * (n * n - 1.0) / 12.0 - q, n, Sidedness::Greater)
    }

    /// `P(D ≤ d)` of the discordant pairs of `n` untied pairs, exact for
    /// `n ≤ 100` only: the `Greater` p-value of `CorMethod::Kendall` at
    /// `S = n(n − 1)/2 − 2d`.
    pub fn kendall_cdf(d: f64, n: usize) -> f64 {
        let s = n as f64 * (n as f64 - 1.0) / 2.0 - 2.0 * d;
        super::rankcor::kendall_exact_p(s, n, Sidedness::Greater)
    }

    /// `P(K > z)` of the Kolmogorov limit distribution.
    pub fn kolmogorov_limit_sf(z: f64) -> f64 {
        super::ks::kolmogorov_limit_sf(z)
    }

    /// `P(D⁺_n ≥ d)`, the one-sided p-value of `OneSampleH::KolmogorovSmirnov`.
    pub fn smirnov_sf(n: usize, d: f64) -> f64 {
        super::ks::smirnov_sf(n, d)
    }

    /// `P(D_n ≥ d)`, the two-sided p-value of `OneSampleH::KolmogorovSmirnov`
    /// under `KsExact::Auto`.
    pub fn kolmogorov_sf(n: usize, d: f64) -> f64 {
        super::ks::kolmogorov_sf(n, d, super::KsExact::Auto).unwrap_or(f64::NAN)
    }

    /// `P(A²_n ≥ a)`, the p-value of `OneSampleH::AndersonDarling`.
    pub fn ad_sf(n: usize, a: f64) -> f64 {
        super::ad::ad_sf(n, a)
    }

    /// `P(A²_n ≥ a)` with the mean and sd estimated, the p-value of
    /// `OneSampleH::Normality`; NaN for `n < 3`.
    pub fn ad_normal_sf(n: usize, a: f64) -> f64 {
        super::ad::normality_sf(n, a)
    }

    /// `P(A²_n ≥ a)` in the limit of large n.
    pub fn ad_limit_sf(a: f64) -> f64 {
        super::ad::limit_sf(a)
    }
}
