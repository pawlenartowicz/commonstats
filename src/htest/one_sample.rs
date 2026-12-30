//! The one-sample and paired t-test, Wilcoxon signed-rank test, D'Agostino's
//! skewness test, the one-sample Kolmogorov–Smirnov and Anderson–Darling tests,
//! and the Anderson–Darling test of normality ([`OneSample`]).
use crate::Sidedness;
use crate::accum::moments::Variance;
use crate::descriptive::{Ddof, need_n, need_one};
use crate::dist::ContinuousCdf;
use crate::error::StatError;
use crate::htest::ad::{ad_sf, known_stat, normality_sf, normality_stat};
use crate::htest::ci::{check_level, t_crit};
use crate::htest::effect::hedges_g;
use crate::htest::ks::{KsExact, kolmogorov_sf, smirnov_sf};
use crate::htest::perm::{Exact, Null};
use crate::htest::result::{
    Ci, EffectKind, EffectSize, Method, TestResult, analytic, check_h, effect, no_scheme,
    two_sided_only,
};
use crate::htest::scale::{in_range, scale_down, scale_exp};
use crate::htest::signed_rank::SignedRanks;
use crate::htest::steps::{exact_sum, max_abs, whole_steps};
use crate::htest::tails::{normal_p, t_p};
use crate::math;
use crate::{htest::perm, resample::draw_sign_flips};
use alloc::borrow::Cow;
use alloc::vec::Vec;
use core::fmt;

/// One-sample t = (mean − mu0)/(sd/√n), sd ddof 1. Unchecked sd: the
/// sign-flip draws of `x − mu0` are not rescaled, and a huge mu0 puts their
/// spread past the streaming range while t stays exact.
fn t_one(s: &Variance, mu0: f64) -> f64 {
    let se = math::sqrt(s.var_unchecked(Ddof::Sample)) / math::sqrt(s.count() as f64);
    s.mean_minus(mu0, 0.0) / se
}

/// The hypothesis of a [`OneSample`] fit.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub enum OneSampleH<'a> {
    /// The population mean (of the differences, for a paired fit) equals `mu0`.
    /// `Greater` is the alternative `mean > mu0`.
    #[doc(alias("t.test", "ttest_1samp", "ttest_rel"))]
    Mean {
        /// The mean under the null hypothesis.
        mu0: f64,
    },
    /// The Wilcoxon signed-rank test: the values (the differences, for a paired
    /// fit) are symmetric about `mu0`. `Greater` is the alternative that they
    /// tend to lie above it.
    #[doc(alias("wilcoxon", "wilcox.test", "signed-rank"))]
    SignedRank {
        /// The centre of symmetry under the null hypothesis.
        mu0: f64,
    },
    /// The data (the differences, for a paired fit) are symmetric (skewness
    /// 0): D'Agostino's (1970) test of the sample skewness `g1`. Needs n ≥ 8.
    #[doc(alias("skewtest", "agostino.test"))]
    Skewness,
    /// The data (the differences, for a paired fit) come from `dist`: the
    /// one-sample Kolmogorov–Smirnov test with the finite-n null. Needs n ≥ 1.
    #[doc(alias("ks", "ks.test", "ks_1samp", "kstest"))]
    KolmogorovSmirnov {
        /// The hypothesised continuous distribution, fully specified: a type
        /// of [`crate::dist`] (feature `dist`) or your own `ContinuousCdf`.
        dist: &'a dyn ContinuousCdf,
        /// How the two-sided p-value is computed; the one-sided p-value is
        /// always exact.
        exact: KsExact,
    },
    /// The data (the differences, for a paired fit) come from `dist`: the
    /// Anderson–Darling test with the finite-n null, which gives the tails of
    /// `dist` more weight than `KolmogorovSmirnov` does. `TwoSided` only. Needs
    /// n ≥ 1.
    ///
    /// The parameters of `dist` must not come from the same data: p would be far
    /// too large. For a normal distribution with the mean and sd of the data use
    /// [`OneSampleH::Normality`].
    #[doc(alias("ad.test", "anderson", "goodness of fit"))]
    AndersonDarling {
        /// The hypothesised continuous distribution, fully specified: a type
        /// of [`crate::dist`] (feature `dist`) or your own `ContinuousCdf`.
        dist: &'a dyn ContinuousCdf,
    },
    /// Anderson–Darling: the data come from a normal distribution whose mean and
    /// sd are not known. After a paired fit the data are the differences.
    /// `TwoSided` only. Needs n ≥ 3.
    ///
    /// For a normal distribution with a known mean and sd use
    /// [`OneSampleH::AndersonDarling`].
    #[doc(alias("normal_ad", "ad.test", "anderson"))]
    Normality,
}

impl fmt::Debug for OneSampleH<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Mean { mu0 } => f.debug_struct("Mean").field("mu0", &mu0).finish(),
            Self::SignedRank { mu0 } => f.debug_struct("SignedRank").field("mu0", &mu0).finish(),
            Self::Skewness => f.write_str("Skewness"),
            Self::KolmogorovSmirnov { exact, .. } => f
                .debug_struct("KolmogorovSmirnov")
                .field("dist", &format_args!(".."))
                .field("exact", &exact)
                .finish(),
            Self::AndersonDarling { .. } => f
                .debug_struct("AndersonDarling")
                .field("dist", &format_args!(".."))
                .finish(),
            Self::Normality => f.write_str("Normality"),
        }
    }
}

/// One sample, or the differences of paired samples, fitted once for the
/// one-sample t-test, the t CI of the mean and Cohen's d, and for the Wilcoxon
/// signed-rank test and its rank-biserial correlation, for D'Agostino's
/// skewness test, the one-sample Kolmogorov–Smirnov and Anderson–Darling tests,
/// and the Anderson–Darling test of normality.
///
/// ```
/// use commonstats::{EffectKind, Method, OneSample, OneSampleH, Sidedness};
/// let f = OneSample::fit(&[5.1, 4.9, 6.2, 5.5, 5.8, 6.0, 4.7, 5.3]).unwrap();
/// let h = OneSampleH::Mean { mu0: 5.0 };
/// let r = f.test(h, Sidedness::Greater, Method::Analytic).unwrap();
/// // R: t.test(x, mu = 5, alternative = "greater")$p.value
/// assert!((r.p_value - 0.026_864_629_686_607_484).abs() < 1e-14);
/// let d = f.effect_size(h, EffectKind::Default).unwrap();
/// assert_eq!(d.kind, EffectKind::CohenD);
/// ```
#[derive(Debug, Clone)]
pub struct OneSample {
    // Kept for the sign-flip permutation null and the ranks: the values, scaled
    // by 2^-scale_exp so the data's own magnitude never overflows the sums of
    // squares, then the two samples of a paired fit, as given. Scaling loses the
    // smallest values, so a scaled single sample is kept as given too, as a pair
    // with zeros. One buffer: an analytic paired test pays for a single
    // allocation.
    x: Vec<f64>,
    s: Variance,
    scale_exp: i32,
}

impl OneSample {
    /// Fit the observations `x`.
    ///
    /// NaN in `x` propagates: t, p, the CI and every effect size are NaN (omit
    /// with [`crate::nan::complete`] first). A ±inf value makes t, p, the CI
    /// and d NaN; the unstandardised difference carries the inf. Without spread,
    /// t and d are NaN when the mean equals `mu0` (0/0) and ±inf otherwise, with
    /// p from the limit (0, or 1 on the other side) and a CI of width 0.
    ///
    /// One value has no sd, so it has no t, CI or d; the signed-rank test and the
    /// unstandardised difference work.
    ///
    /// `Skewness`, `KolmogorovSmirnov` and `AndersonDarling` read the values as
    /// given; for the last two ±∞ is an ordinary value. `Normality` gives NaN for
    /// ±∞ and for values without spread.
    ///
    /// # Errors
    /// [`StatError::EmptyInput`] for an empty `x`.
    #[doc(alias = "ttest_1samp")]
    pub fn fit(x: &[f64]) -> Result<OneSample, StatError> {
        need_one(x)?;
        let s = Variance::two_pass(x);
        let x = x.to_vec();
        // One value has no squares to keep in range.
        if x.len() == 1 || in_range(s.var(Ddof::Sample)) {
            return Ok(OneSample { x, s, scale_exp: 0 });
        }
        let zeros = alloc::vec![0.0; x.len()];
        let mut f = OneSample::scaled(x.clone(), 0);
        f.x.extend(x);
        f.x.extend(zeros);
        Ok(f)
    }

    /// Scale `x` by its largest value; `extra` is a power of two already taken
    /// out of it.
    fn scaled(mut x: Vec<f64>, extra: i32) -> OneSample {
        let k = scale_exp(&[&x]);
        scale_down(&mut x, k);
        let s = Variance::two_pass(&x);
        OneSample {
            x,
            s,
            scale_exp: k + extra,
        }
    }

    /// Fit the differences `a[i] − b[i]` of paired samples. The tests, CI and
    /// effect sizes are those of [`OneSample::fit`] on the differences (Cohen's
    /// d is then d_z), NaN, ±inf and zero spread included; a pair of equal
    /// infinities gives a NaN difference. Omit pairs with
    /// [`crate::nan::complete_pairs`] first.
    ///
    /// `Skewness`, `KolmogorovSmirnov` and `AndersonDarling` test these
    /// differences. For them a difference beyond f64 counts as ±∞. `Normality`
    /// tests them too, and takes such a difference at its true size.
    ///
    /// # Errors
    /// [`StatError::MismatchedLengths`] when `a.len() != b.len()`; otherwise
    /// as [`OneSample::fit`] on the differences.
    #[doc(alias = "ttest_rel")]
    pub fn fit_paired(a: &[f64], b: &[f64]) -> Result<OneSample, StatError> {
        crate::linalg::check_len(a.len(), 1, b.len())?;
        need_one(a)?;
        let mut x = Vec::with_capacity(3 * a.len());
        x.extend(a.iter().zip(b).map(|(x, y)| x - y));
        let s = Variance::two_pass(&x);
        // A difference of finite values that overflows: halve every operand.
        let overflow =
            |((x, y), d): ((&f64, &f64), &f64)| d.is_infinite() && x.is_finite() && y.is_finite();
        let one = x.len() == 1 && x[0].is_finite();
        let mut f = if one || in_range(s.var(Ddof::Sample)) {
            OneSample { x, s, scale_exp: 0 }
        } else if a.iter().zip(b).zip(&x).any(overflow) {
            let half = a.iter().zip(b).map(|(x, y)| x * 0.5 - y * 0.5).collect();
            OneSample::scaled(half, 1)
        } else {
            OneSample::scaled(x, 0)
        };
        f.x.extend_from_slice(a);
        f.x.extend_from_slice(b);
        Ok(f)
    }

    /// The values, and the two samples of a paired fit, `b` after `a` (for one
    /// sample empty, or the sample and zeros where the values are scaled).
    fn parts(&self) -> (&[f64], &[f64]) {
        self.x.split_at(self.s.count() as usize)
    }

    /// The values as the caller gave them, or their paired differences.
    fn given(&self) -> Cow<'_, [f64]> {
        let (x, pair) = self.parts();
        if self.scale_exp == 0 {
            return Cow::Borrowed(x);
        }
        // A scaled single sample is stored as a pair with zeros.
        let (a, b) = pair.split_at(x.len());
        Cow::Owned(a.iter().zip(b).map(|(a, b)| a - b).collect())
    }

    /// The rules shared by the tests of the sample's shape: no permutation
    /// scheme, and a NaN value gives NaN before `test` checks n.
    fn shape_test(
        &self,
        side: Sidedness,
        method: Method,
        test: impl FnOnce(&[f64]) -> Result<TestResult, StatError>,
    ) -> Result<TestResult, StatError> {
        if matches!(method, Method::Permutation { .. }) {
            return Err(no_scheme());
        }
        let x = self.given();
        // A NaN value always makes the mean NaN; ±∞ can too.
        if self.s.mean().is_nan() && x.iter().any(|v| v.is_nan()) {
            return Ok(analytic(f64::NAN, None, None, f64::NAN, side));
        }
        test(&x)
    }

    /// One-sample t-test: `statistic` = t = (mean − mu0)/(sd/√n) (sd ddof 1),
    /// `df` = n − 1, `df2` = `None`, p of `side`.
    ///
    /// Matches R `t.test(x, mu = mu0, alternative = …)` and, paired,
    /// `t.test(a, b, paired = TRUE, alternative = …)`
    /// (`tests/fixtures/ttests.json`, `tests/fixtures/htest_sides.json`).
    ///
    /// [`OneSampleH::SignedRank`] is the Wilcoxon signed-rank test: `statistic` =
    /// W⁺, the sum of the ranks of `|x − mu0|` over the values above `mu0`, `df` and
    /// `df2` = `None`. Ties get their mean rank. Values equal to `mu0` keep their
    /// place in the ranking and count for neither side (Pratt 1959), as in R
    /// 4.6 `wilcox.test`; SciPy's `wilcoxon` drops them by default. p is exact at
    /// every sample size given the ranks: each value is above or below `mu0` with
    /// probability ½. Two-sided, it is twice the smaller tail, at most 1. ±inf
    /// counts as the largest rank. A NaN difference makes the statistic and p
    /// NaN; where every value equals `mu0`, W⁺ is 0 and p 1.
    ///
    /// Ties are those of the exact differences where the data have a decimal
    /// step: 0.3 − 0.1 ties with 0.2.
    ///
    /// The exact p with ties takes about 5 ms for 270 values, 60 ms for 20,000 and
    /// 6 s for a million, and up to 3 s where one value or `mu0` itself holds nearly
    /// all of them. Speed exception: with more than about 100,000 such values and
    /// more than about 100 others that are nearly all different, the sum is cut
    /// short, and p has a relative error of up to 1e-5 for 2 million values and
    /// 1.3e-3 for 5 million.
    ///
    /// Matches R `wilcox.test(x, mu = mu0, exact = TRUE)`
    /// (`tests/fixtures/htest_signedrank.json`).
    ///
    /// Under `Method::Permutation`: sign flips of
    /// `x − mu0` (of the differences − mu0, paired), each draw's t that of the
    /// flipped values against 0; all `2ⁿ` patterns when `n < 64` and
    /// `2ⁿ ≤ n_perm`.
    /// Matches `scipy.stats.permutation_test(permutation_type='samples')` when
    /// enumerated (`tests/fixtures/htest_perm.json`). The signed-rank test flips
    /// the signs of the ranks, and its draws are W⁺ less its mean.
    ///
    /// `Skewness`: the statistic is D'Agostino's Z, standard normal under
    /// symmetry; `Greater` is positive skew. `df` is `None`. With `g1` the
    /// Fisher–Pearson skewness of the sample (no bias correction, as
    /// [`crate::skewness`]), `y = g1·√((n + 1)(n + 3)/(6(n − 2)))`,
    /// `β₂ = 3(n² + 27n − 70)(n + 1)(n + 3)/((n − 2)(n + 5)(n + 7)(n + 9))`,
    /// `W² = −1 + √(2(β₂ − 1))`, `δ = 1/√(½·ln W²)`, `α = √(2/(W² − 1))` and
    /// `Z = δ·asinh(y/α)`. Each p tail comes from its own `erfc`, never as
    /// `1 − p`. Statistic and p are NaN for constant data, ±∞, or NaN in the
    /// data, and for a spread outside the skewness range of
    /// [`crate::accum::moments::Moments`] without rescaling, which it applies for finite
    /// data (that range depends on n: about 1.1e-100 to 1.1e99 for n = 1000). Cost
    /// O(n). Matches `scipy.stats.skewtest` except at `y = 0`, where SciPy
    /// replaces `y` by 1 and returns Z ≈ 1.01 for symmetric data, and this
    /// returns Z = 0 (`tests/fixtures/htest_skew.json`).
    ///
    /// `KolmogorovSmirnov { dist, exact }`: with `F_i = dist.cdf(x_(i))` over the sorted
    /// data, `Greater` gives `D⁺ = max(i/n − F_i)` (the empirical CDF above
    /// `F`, as R and SciPy name it, the opposite of the crate's "A larger"
    /// rule), `Less` gives `D⁻ = max(F_i − (i − 1)/n)` and `TwoSided` `D =
    /// max(D⁺, D⁻)`; `df` is `None`. ±∞ in the data is an ordinary value (F = 0
    /// or 1); NaN in the data gives NaN statistic and p. The p-value is the
    /// finite-n tail, never `1 − cdf` of a small tail in f64. One-sided:
    /// `P(D⁺_n ≥ d)` by the Birnbaum–Tingey (1951) sum of positive binomial
    /// terms, exact under every `exact`. Two-sided: `P(D_n ≥ d)` with `w =
    /// n·d²`: the exact Ruben–Gambino forms for `n·d ≤ 1`; `2·P(D⁺ ≥ d)` for
    /// `d ≥ ½` (exact) and for `w ≥ 6` (the left-out `P(D⁺ ≥ d, D⁻ ≥ d)` is
    /// under 2.3e-16 relative). Elsewhere [`KsExact`] chooses the
    /// method. The table (`Auto` for n ≥ 12 and `w < 3.7`) holds the
    /// eigenvalues and weights of Durbin's matrix as series in `1/(n·d)`, so
    /// it is the exact null at every n. Durbin's matrix (`Always`, and `Auto`
    /// outside the table for n < 40) takes one row of its n-th power and then
    /// `1 − cdf`, both in double-double. The approximation (`Never`) is
    /// `2·P(D⁺ ≥ d)` plus the `l ≥ 2` terms of the Pelz–Good (1976) expansion
    /// through `n^{−3/2}` in its large-z form, and `1 −` the Pelz–Good series
    /// itself below `w = 0.55`. `Auto` for the rest adds terms in `n^{−2}` to
    /// `n^{−4}`, fitted to Durbin's matrix.
    ///
    /// Accuracy against Durbin's matrix in ball arithmetic and mpmath
    /// (`tests/fixtures/htest_ks1.json`), n = 1 to 1e5 (the approximation to
    /// 3e5), w = 0.1 to 18: one-sided within 2.3e-16 relative; two-sided by
    /// Durbin's matrix or a closed form within 1.5e-16. The table is within
    /// 3.4e-13 of the matrix on 1.3 million points with `⌈n·d⌉ ≤ 500`, and the
    /// corrected approximation within 2.0e-15 on 50,480 (n = 40 to 40,000). The
    /// approximation is worst near `w = 0.3` and within 1e-12 from `w = 4.5`
    /// at every n ≥ 50; [`KsExact`] gives its error by n. Matches
    /// `scipy.stats.kstest(method='exact')` within SciPy's own error (2e-5 at
    /// n = 141). Cost: O(n log n) for the sort; the one-sided sum at most
    /// n·(1 − d) binomial masses, and fewer than 256·max(1, 2/w) where `n·d >
    /// 40 + 2w`; the approximation that plus a few `exp`; the table
    /// and Durbin's matrix as [`KsExact`] gives.
    ///
    /// `AndersonDarling { dist }`: with `F_i` and `S_i` the `cdf` and `sf` of
    /// `dist` at the sorted data, the statistic is `A² = −n − (1/n)·Σ (2i − 1)·
    /// [ln F_i + ln S_(n+1−i)]`, computed as a compensated sum of positive terms,
    /// because the formula subtracts two numbers of size n; `df` is `None`. The
    /// logarithm of an `F_i` or `S_i` below the smallest normal f64 comes from
    /// `ln_cdf` or `ln_sf`. Where the true `F_i` or `S_i` is 0 (a value outside
    /// the support, or ±∞) or its logarithm is beyond f64, A² is ∞ and p is 0. NaN
    /// in the data, or from `dist`, gives NaN statistic and p. A² is within
    /// 1.2e-15 relative of mpmath on the samples of
    /// `tests/fixtures/htest_ad.json`. On random normal samples against
    /// `dist::Normal` it is within 1e-14 at n = 20,000 and 3e-14 at n = 200,000:
    /// the rounding of the `cdf` and `sf` values adds up.
    ///
    /// p is the finite-n tail `P(A²_n ≥ A²)`: `1 − √(1 − 4·e^(−1 − A²))` for one
    /// value, and otherwise from stored Chebyshev series, fitted to 80-bit
    /// inversions of the Laplace transform of A²: for `A² < 20` a set for each n
    /// below 28, and from there the limit for large n plus a correction in `1/n`;
    /// for `A² ≥ 20` a series in A² and `A²/n`, except that below n = 8 the set of
    /// n covers every A². Largest relative error at the reference values left out
    /// of the fit (`tests/fixtures/ad_values.csv`, p down to the smallest normal
    /// f64), which reach n = 700, and n = 1000 for A² from 22 to 125 and from 220:
    ///
    /// | n | A² | error of p |
    /// |---|---|---|
    /// | 2 to 8 | below 20 | 8.6e-15 |
    /// | 2 to 7 | from 20 | 1.4e-14 |
    /// | 9 to 27 | below 20 | 6.6e-13 |
    /// | from 28 | below 20 | 2.1e-13 |
    /// | from 8 | 20 to 2.5·n | 4.3e-13 |
    /// | from 8 | from 20, above 2.5·n | 2.5e-13 |
    /// | limit | any | 3.4e-14 |
    ///
    /// Between those n and the limit there are no reference values. Cost: O(n log
    /// n) for the sort, then one `cdf` and one `sf` per value; the cost of p does
    /// not grow with n.
    ///
    /// `Normality`: the same A², with `F_i = Φ(z_i)`, `S_i = Φ(−z_i)`, `z_i =
    /// (x_(i) − mean)/sd` and the n − 1 sd; `df` is `None`. Statistic and p are
    /// NaN for constant data, ±∞ or NaN in the data. The statistic is that of
    /// `scipy.stats.anderson(x, 'norm')` and of R `nortest::ad.test`. It is
    /// within 1e-14 relative of mpmath for n = 3 to 200,000, on the samples of
    /// `tests/fixtures/htest_ad.json`, on random normal samples and on n − 1 equal
    /// values with one other.
    ///
    /// p is `P(A²_n ≥ A²)` for a normal sample of n values, not Stephens'
    /// formula, which `nortest` uses: from n = 10 a stored series in A² and
    /// `1/n`, below that one in A² for each n. Its accuracy is stated, not held
    /// to the limits of the crate. Largest relative error at the reference
    /// values (`tests/fixtures/ad_normal_values.csv`, n = 3 to 20, 40, 60, 100
    /// and the limit for large n, most of them also used in the fit):
    ///
    /// | p | n = 3 to 9 | from n = 10 |
    /// |---|---|---|
    /// | above 0.01 | 9.9e-5 | 3.3e-5 |
    /// | 0.001 to 0.01 | 3.1e-4 | 1.8e-4 |
    /// | 1e-5 to 0.001 | 3.4e-4 | 1.5e-3 |
    /// | 1e-8 to 1e-5 | 6.6e-4 | 2.4e-2 |
    ///
    /// For p from 1e-8 to 1e-5 the reference values themselves are known only to
    /// 8e-2 at n = 10 to 19. Below 1e-8, from n = 10, p comes from a formula:
    /// against simulations at n = 10 to 1000 it is within 6% to 1e-15, 13% to
    /// 1e-25 and 23% to 1e-40. Below 1e-40 its error is not measured. For n below
    /// 10 the series cover every p, with an error of at most 5.2e-5 at the 18
    /// reference values below 1e-8. Where all values but one are equal, A² is
    /// the largest that n values can have, and p is 0 up to rounding. Cost:
    /// O(n log n) for the sort, then two `erfc` per value; the cost of p does
    /// not grow with n.
    ///
    /// # Errors
    /// [`StatError::DomainError`] for a NaN `mu0`;
    /// [`StatError::TooFewObservations`] for `Mean` with one value, and for
    /// `Skewness` when n < 8 and `Normality` when n < 3 (checked after the NaN
    /// rule: data with a NaN gives NaN, not this error);
    /// [`StatError::TooLarge`] for two-sided `KolmogorovSmirnov` under
    /// `KsExact::Always` when Durbin's matrix would pass `k = ⌈n·d⌉ = 500`.
    /// [`StatError::Unsupported`] for `AndersonDarling` and `Normality` with a
    /// side other than `TwoSided`.
    /// Under `Permutation`: [`StatError::Unsupported`] for `Skewness`,
    /// `KolmogorovSmirnov`, `AndersonDarling` and `Normality`; for the others
    /// [`StatError::DomainError`] when `n_perm` is 0, and
    /// [`StatError::TooLarge`] when it is above `u32::MAX` or its draws do not fit
    /// in memory.
    // Inlined at every call, so a program links only the code and tables of the hypotheses it uses.
    #[inline(always)]
    pub fn test(
        &self,
        h: OneSampleH,
        side: Sidedness,
        method: Method,
    ) -> Result<TestResult, StatError> {
        let mu0 = match h {
            OneSampleH::Mean { mu0 } => mu0,
            OneSampleH::SignedRank { mu0 } => return self.signed_rank_test(mu0, side, method),
            OneSampleH::Skewness => {
                return self.shape_test(side, method, |x| {
                    let n = x.len();
                    if n < 8 {
                        return Err(StatError::TooFewObservations { needed: 8, got: n });
                    }
                    let unscaled = self.scale_exp == 0;
                    let g1 = match unscaled.then(|| self.s.skewness_of(x)).flatten() {
                        Some(g1) => g1,
                        None => crate::skewness(x)?,
                    };
                    let z = skew_z(g1, n as f64);
                    Ok(analytic(z, None, None, normal_p(z, side), side))
                });
            }
            OneSampleH::KolmogorovSmirnov { dist, exact } => {
                return self.shape_test(side, method, |x| ks_test(x, dist, side, exact));
            }
            OneSampleH::AndersonDarling { dist } => {
                two_sided_only(side)?;
                return self.shape_test(side, method, |x| {
                    let a = known_stat(x, dist);
                    Ok(analytic(a, None, None, ad_sf(x.len(), a), side))
                });
            }
            OneSampleH::Normality => {
                two_sided_only(side)?;
                return self.shape_test(side, method, |_| {
                    // The values as fitted: z has no scale.
                    let x = self.parts().0;
                    need_n(3, x.len())?;
                    let a = normality_stat(x, &self.s);
                    Ok(analytic(a, None, None, normality_sf(x.len(), a), side))
                });
            }
        };
        check_h(mu0)?;
        need_n(2, self.s.count() as usize)?;
        let t = t_one(&self.s, libm::scalbn(mu0, -self.scale_exp));
        let df = self.s.count() as f64 - 1.0;
        match method {
            Method::Analytic => Ok(analytic(t, Some(df), None, t_p(t, df, side), side)),
            Method::Permutation { n_perm, seed } => {
                let n = self.parts().0.len();
                perm::check(n_perm, n as u64)?;
                let (b, exact) = crate::resample::sign_flip_draws(n, n_perm);
                let stat = self.flip_stat(mu0, seed, exact);
                perm::result(t, Some(df), None, side, b, exact, stat)
            }
        }
    }

    /// `x − mu0`, or `a − b − mu0` of a paired fit, in whole numbers of the one
    /// step of all the values and `mu0`; `None` where they have none.
    fn whole_differences(&self, mu0: f64) -> Option<Vec<f64>> {
        let (x, pair) = self.parts();
        let n = x.len();
        let given = if pair.is_empty() { x } else { pair };
        let mut k = whole_steps(given.iter().chain([&mu0]))?;
        let mu0 = k.pop()?;
        let (x, b) = k.split_at_mut(n);
        x.iter_mut().for_each(|x| *x -= mu0);
        x.iter_mut().zip(b).for_each(|(x, b)| *x -= *b);
        k.truncate(n);
        Some(k)
    }

    /// `x − mu0`, or `a − b − mu0` of a paired fit, up to a common factor: whole
    /// where the values have one step, so that equal differences of decimals are
    /// equal here, else rounded.
    fn differences(&self, mu0: f64) -> Vec<f64> {
        self.whole_differences(mu0).unwrap_or_else(|| {
            let (x, pair) = self.parts();
            if pair.is_empty() {
                // Unscaled values are far too small for an overflow here, except
                // a single one, whose rank does not depend on its size.
                return x.iter().map(|x| x - mu0).collect();
            }
            let (a, b) = pair.split_at(x.len());
            let pairs = || a.iter().zip(b);
            let d: Vec<f64> = pairs().map(|(a, b)| a - b - mu0).collect();
            let overflow = |((a, b), d): ((&f64, &f64), &f64)| {
                d.is_infinite() && a.is_finite() && b.is_finite() && mu0.is_finite()
            };
            if pairs().zip(&d).any(overflow) {
                // Quarters, which can round the smallest subnormals to 0.
                let mu0 = 0.25 * mu0;
                return pairs().map(|(a, b)| 0.25 * a - 0.25 * b - mu0).collect();
            }
            d
        })
    }

    fn signed_rank_test(
        &self,
        mu0: f64,
        side: Sidedness,
        method: Method,
    ) -> Result<TestResult, StatError> {
        check_h(mu0)?;
        let ranks = SignedRanks::new(&self.differences(mu0));
        match method {
            Method::Analytic => Ok(analytic(ranks.w(), None, None, ranks.p(side), side)),
            Method::Permutation { n_perm, seed } => {
                let n = self.parts().0.len();
                perm::check(n_perm, n as u64)?;
                let (b, exact) = crate::resample::sign_flip_draws(n, n_perm);
                let mut signs = alloc::vec![0.0; n];
                perm::result(ranks.w(), None, None, side, b, exact, |d, null| {
                    draw_sign_flips(n, d, seed, exact, &mut signs)
                        .expect("buffer of length n; exact only when n < 64 and d < 2^n");
                    null.push(ranks.flipped(&signs), 0.0, || None);
                })
            }
        }
    }

    /// The t of sign-flip draw `d` of `x − mu0`, against 0, in whole numbers of
    /// their step where they have one. Draw 0 gives the analytic t: bit for bit
    /// where they have none and `mu0 = 0`, within rounding otherwise
    /// (`x − mu0` is formed once, the analytic t subtracts `mu0` from the
    /// mean).
    ///
    /// Bound on the rounding: `4ε·(M/se·(1 + |t|/√n) + |t|)`, `M` the largest
    /// value that enters a difference. No flip changes Σx², so t is an
    /// increasing function of the sum.
    pub(super) fn flip_stat(
        &self,
        mu0: f64,
        seed: u64,
        exact: bool,
    ) -> impl FnMut(u64, &mut Null) + '_ {
        let steps = self.whole_differences(mu0);
        let whole = steps.is_some();
        let down = |x: f64| libm::scalbn(x, -self.scale_exp);
        let mu0 = down(mu0);
        let (x, pair) = self.parts();
        let n = x.len();
        let y = steps.unwrap_or_else(|| x.iter().map(|&x| x - mu0).collect());
        let max = if whole {
            max_abs(&y)
        } else if pair.is_empty() {
            max_abs(x) + math::fabs(mu0)
        } else {
            let (a, b) = pair.split_at(n);
            down(max_abs(a)) + down(max_abs(b)) + math::fabs(mu0)
        };
        let root = math::sqrt(n as f64);
        let mut signs = alloc::vec![0.0; n];
        let mut z = alloc::vec![0.0; n];
        move |d, null| {
            draw_sign_flips(n, d, seed, exact, &mut signs)
                .expect("buffer of length n; exact only when n < 64 and d < 2^n");
            for ((zi, &s), &yi) in z.iter_mut().zip(&signs).zip(&y) {
                *zi = s * yi;
            }
            let s = Variance::two_pass(&z);
            let t = t_one(&s, 0.0);
            let abs = 4.0 * f64::EPSILON * max / (s.sd(Ddof::Sample) / root);
            let rel = abs / root + 4.0 * f64::EPSILON;
            null.push_ratio(t, (abs, rel), || whole.then(|| Exact::whole(exact_sum(&z))));
        }
    }

    /// Two-sided Student t confidence interval of the mean (df = n − 1) at
    /// coverage `level`; `mu0` is not used.
    ///
    /// Matches `scipy.stats.t.interval(level, df=n-1, loc=mean, scale=se)` and
    /// R `t.test(x)$conf.int` (`tests/fixtures/ttests.json`).
    ///
    /// # Errors
    /// [`StatError::DomainError`] for a NaN `mu0`;
    /// [`StatError::Unsupported`] for every hypothesis but
    /// [`OneSampleH::Mean`];
    /// [`StatError::ProbabilityOutOfRange`] if `level` ∉ (0, 1);
    /// [`StatError::TooFewObservations`] for one value.
    pub fn ci(&self, h: OneSampleH, level: f64) -> Result<Ci, StatError> {
        let mu0 = match h {
            OneSampleH::Mean { mu0 } => mu0,
            OneSampleH::SignedRank { .. } => {
                return Err(StatError::Unsupported("the signed-rank test has no CI"));
            }
            OneSampleH::Skewness
            | OneSampleH::KolmogorovSmirnov { .. }
            | OneSampleH::AndersonDarling { .. }
            | OneSampleH::Normality => {
                return Err(StatError::Unsupported(
                    "only the mean has a confidence interval",
                ));
            }
        };
        check_h(mu0)?;
        check_level(level)?;
        need_n(2, self.s.count() as usize)?;
        let n = self.s.count() as f64;
        let se = self.s.sd(Ddof::Sample) / math::sqrt(n);
        let t = t_crit(level, n - 1.0);
        Ok(Ci {
            lower: libm::scalbn(self.s.mean() - t * se, self.scale_exp),
            upper: libm::scalbn(self.s.mean() + t * se, self.scale_exp),
            level,
        })
    }

    /// Effect size of `h`: [`EffectKind::CohenD`] (the `Default`) =
    /// (mean − mu0)/sd, sd ddof 1; [`EffectKind::HedgesG`] = d·J(n − 1)
    /// (±0 at n = 2, where J(1) = 0, also for d = ±inf);
    /// [`EffectKind::Unstandardised`] = mean − mu0.
    /// [`OneSampleH::SignedRank`] has only [`EffectKind::RankBiserial`] =
    /// (W⁺ − W⁻)/(W⁺ + W⁻), W⁻ the rank sum of the values below `mu0`.
    ///
    /// Hedges' g matches R `effectsize::hedges_g(x, mu = mu0)` and, paired,
    /// `hedges_g(a, b, paired = TRUE)` (`tests/fixtures/htest_effects.json`).
    ///
    /// # Errors
    /// [`StatError::DomainError`] for a NaN `mu0`;
    /// [`StatError::Unsupported`] for any other kind, and for `Skewness`,
    /// `KolmogorovSmirnov`, `AndersonDarling` and `Normality` whatever the kind;
    /// [`StatError::TooFewObservations`] for d and g of one value.
    pub fn effect_size(&self, h: OneSampleH, kind: EffectKind) -> Result<EffectSize, StatError> {
        let mu0 = match h {
            OneSampleH::Mean { mu0 } => mu0,
            OneSampleH::SignedRank { mu0 } => {
                check_h(mu0)?;
                return effect(kind, EffectKind::RankBiserial, |k| {
                    let ranks = || SignedRanks::new(&self.differences(mu0));
                    (k == EffectKind::RankBiserial).then(|| ranks().rank_biserial())
                });
            }
            OneSampleH::Skewness
            | OneSampleH::KolmogorovSmirnov { .. }
            | OneSampleH::AndersonDarling { .. }
            | OneSampleH::Normality => {
                return Err(StatError::Unsupported(
                    "Skewness, KolmogorovSmirnov, AndersonDarling and Normality have no effect size",
                ));
            }
        };
        check_h(mu0)?;
        if matches!(
            kind,
            EffectKind::Default | EffectKind::CohenD | EffectKind::HedgesG
        ) {
            need_n(2, self.s.count() as usize)?;
        }
        let diff = self.s.mean_minus(libm::scalbn(mu0, -self.scale_exp), 0.0);
        let d = diff / self.s.sd(Ddof::Sample);
        let df = self.s.count() as f64 - 1.0;
        effect(kind, EffectKind::CohenD, |k| match k {
            EffectKind::CohenD => Some(d),
            EffectKind::HedgesG => Some(hedges_g(d, df)),
            EffectKind::Unstandardised => Some(libm::scalbn(diff, self.scale_exp)),
            _ => None,
        })
    }
}

/// The one-sample KS statistic for `side` and its exact p-value.
fn ks_test(
    x: &[f64],
    dist: &dyn ContinuousCdf,
    side: Sidedness,
    exact: KsExact,
) -> Result<TestResult, StatError> {
    let (n, nf) = (x.len(), x.len() as f64);
    let (mut dp, mut dm) = (0.0f64, 0.0f64);
    // i/n, the share of the values before this one.
    let mut before = 0.0;
    for (i, x) in math::sorted_total(x.iter().copied())
        .into_iter()
        .enumerate()
    {
        let f = dist.cdf(x);
        // f64::max would skip a NaN cdf.
        if f.is_nan() {
            return Ok(analytic(f64::NAN, None, None, f64::NAN, side));
        }
        let upto = (i + 1) as f64 / nf;
        // `f64::max` would add a NaN test to every value.
        let (above, below) = (upto - f, f - before);
        if above > dp {
            dp = above;
        }
        if below > dm {
            dm = below;
        }
        before = upto;
    }
    let (d, p) = match side {
        Sidedness::Greater => (dp, smirnov_sf(n, dp)),
        Sidedness::Less => (dm, smirnov_sf(n, dm)),
        Sidedness::TwoSided => (dp.max(dm), kolmogorov_sf(n, dp.max(dm), exact)?),
    };
    Ok(analytic(d, None, None, p, side))
}

/// D'Agostino's Z of the skewness `g1` of `n ≥ 8` values; NaN for NaN `g1`.
fn skew_z(g1: f64, n: f64) -> f64 {
    let y = g1 * math::sqrt((n + 1.0) * (n + 3.0) / (6.0 * (n - 2.0)));
    let b2 = 3.0 * (n * n + 27.0 * n - 70.0) * (n + 1.0) * (n + 3.0)
        / ((n - 2.0) * (n + 5.0) * (n + 7.0) * (n + 9.0));
    let w2 = -1.0 + math::sqrt(2.0 * (b2 - 1.0));
    let delta = 1.0 / math::sqrt(0.5 * math::log(w2));
    let alpha = math::sqrt(2.0 / (w2 - 1.0));
    let u = y / alpha;
    let asinh = math::copysign(
        libm::log1p(math::fabs(u) + u * u / (1.0 + math::sqrt(1.0 + u * u))),
        u,
    );
    delta * asinh
}
