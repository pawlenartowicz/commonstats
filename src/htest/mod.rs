//! Hypothesis tests (named `htest` to avoid Cargo's `tests/` integration dir).
//!
//! Each test is a fit type: fit the data once, then ask the fit for the
//! `test`, `ci` or `effect_size` of a hypothesis; a fit has only the ones that
//! exist for it. Test statistics come off the accumulators; p-values come
//! straight from the `special` functions. No test needs the `dist` feature:
//! `GofH::Ks`, the one-sample Kolmogorov–Smirnov test against a distribution,
//! takes any `ContinuousCdf`, and the feature adds the ready-made ones.
//!
//! The table below covers the null distributions of the rank-sum and
//! Kolmogorov–Smirnov p-values: the exact Mann–Whitney U and two-sample
//! Smirnov D without ties, and the one-sample D⁺ and D under `KsExact::Auto`.
//! It also has the Kolmogorov limit, which no p-value uses. The accuracy of the
//! two-sample Kolmogorov–Smirnov p-value with ties, and of its large-sample
//! form, is in the docs of [`TwoSample::test`].
//!
//! Speed exception for the rank-sum p-value with ties, where it comes from a
//! Fourier inversion (rule in the docs of [`TwoSample::test`]): the absolute error
//! is below 1e-14, so the relative error is above 1e-12 for small p, up to 1e-5 at
//! p = 1e-9.
//!
//! <!-- accuracy:begin -->
//! ## Accuracy
//!
//! Worst relative error against the reference values (80999 rows). A cell shows the worst error in the bulk, then the worst over every row; "none" means no row of that function is in the bulk, and a dash means the function has no rows. The bulk is the regimes bulk, mean and mode, and quantile levels 0.01 to 0.99, with every shape parameter between 1e-3 and 1e6. `(n fail)` counts rows that miss the pass rule: relative error at most 1e-14, or at most 1e-12 with r at most 10, where r is the error in units of 2⁻⁵² times the condition scale of the row. A log-valued row whose exp(T) is a normal f64 with |T| above 1 must also have an absolute error at most 1e-12, with r at most 10 when it exceeds 1e-14.
//!
//! | Function | bulk / all |
//! |---|---|
//! | `RankSum exact: P(U ≤ k)` | 1.1e-16 / 1.1e-16 |
//! | `RankSum exact: P(U > k)` | 1.1e-16 / 1.1e-16 |
//! | `TwoSampleH::Ks: P(D > k/lcm(m, n))` | 9.2e-15 / 9.2e-15 |
//! | `Kolmogorov limit: P(K > z)` | 1.1e-15 / 1.9e-14 |
//! | `GofH::Ks one-sided: P(D⁺ ≥ d)` | 8.6e-16 / 2.3e-15 |
//! | `GofH::Ks two-sided: P(D ≥ d)` | 8.0e-16 / 2.9e-15 |
//!
//! - Exception for `GofH::Ks one-sided: P(D⁺ ≥ d)` when `n == 32 and x / scale < 0.01`: the sf steps backwards by one ulp between neighbouring points near sf 0.99 at n = 32, x = 7.8e-3 (libm build only) (1 point).
//! <!-- accuracy:end -->
mod anova;
mod chi2;
pub(crate) mod ci;
mod cor;
mod effect;
mod fisher;
mod gof;
mod ks;
mod logistic;
mod ols;
mod one_sample;
mod padjust;
mod perm;
mod proportion;
mod rank;
mod rank_few;
mod rank_ties;
pub(crate) mod rankcor;
mod result;
mod scale;
mod tails;
mod two_sample;

pub use crate::Sidedness;
pub use anova::{Groups, GroupsH};
pub use chi2::{Counts, CountsH, Table, TableH};
pub use cor::{Bivariate, BivariateH, CorMethod};
pub use gof::{Gof, GofH, KsExact};
pub use logistic::{Logistic, LogisticH};
pub use ols::{Ols, OlsH};
pub use one_sample::{OneSample, OneSampleH};
pub use padjust::p_adjust_bh;
pub use proportion::{Proportion, ProportionH};
pub use result::{Ci, EffectKind, EffectSize, Group, Method, PermInfo, TestResult};
pub use two_sample::{TwoSample, TwoSampleH, VarAssumption};

/// The null distributions behind the rank-sum, Kolmogorov–Smirnov, Spearman
/// and Kendall p-values, at given sizes and without data, for
/// `tests/accuracy.rs` and `tests/htest_rankcor_oracle.rs`.
/// Not part of the API.
#[doc(hidden)]
pub mod null {
    use crate::Sidedness;

    /// `P(U ≤ k)` of the Mann–Whitney U of samples of sizes `m` and `n` with
    /// no ties: the `Less` p-value of `TwoSampleH::RankSum` at `U = k`.
    pub fn mann_whitney_cdf(k: f64, m: usize, n: usize) -> f64 {
        super::rank::rank_sum_p(k, m, n, &[], Sidedness::Less)
    }

    /// `P(U > k)`: the `Greater` p-value at `U = k + 1`.
    pub fn mann_whitney_sf(k: f64, m: usize, n: usize) -> f64 {
        super::rank::rank_sum_p(k + 1.0, m, n, &[], Sidedness::Greater)
    }

    /// `P(D > k/lcm(m, n))` of the two-sided two-sample Smirnov D with no
    /// ties, the two-sided p-value of `TwoSampleH::Ks` at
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

    /// `P(D⁺_n ≥ d)`, the one-sided p-value of `GofH::Ks`.
    pub fn smirnov_sf(n: usize, d: f64) -> f64 {
        super::ks::smirnov_sf(n, d)
    }

    /// `P(D_n ≥ d)`, the two-sided p-value of `GofH::Ks` under `KsExact::Auto`.
    pub fn kolmogorov_sf(n: usize, d: f64) -> f64 {
        super::ks::kolmogorov_sf(n, d, super::KsExact::Auto).unwrap_or(f64::NAN)
    }
}
