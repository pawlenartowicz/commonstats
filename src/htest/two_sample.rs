//! Two-sample tests ([`TwoSample`]): t, variance-ratio F, Mann–Whitney,
//! Brunner–Munzel, Kolmogorov–Smirnov, Anderson–Darling.
use crate::Sidedness;
use crate::accum::moments::{Variance, pooled_var};
use crate::dd::{dd_add, dd_i128, dd_mul};
use crate::descriptive::{Ddof, max, min, need_n, need_one, variance_scaled};
use crate::error::StatError;
use crate::htest::ci::{check_level, t_crit};
use crate::htest::effect::hedges_g;
use crate::htest::ks::{Pooled2, pooled2};
use crate::htest::perm::{Exact, Null};
use crate::htest::rank::{brunner_munzel, pooled_ranks, rank_sum_p, u_a};
use crate::htest::result::{
    Ci, EffectKind, EffectSize, Group, Method, TestResult, analytic, effect, no_scheme,
};
use crate::htest::scale::{in_range, scale_exp, square_inexact};
use crate::htest::steps::{exact_sums, from_first, max_abs, sums_fit, whole_steps};
use crate::htest::tails::{f_cdf, f_sf, f_two_sided, t_p};
use crate::math::{self, scaled};
use crate::{htest::perm, resample::draw_split};
use alloc::borrow::Cow;
use alloc::vec::Vec;

mod edf;

/// Variance assumption for the two-sample t-test.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum VarAssumption {
    /// Pooled-variance Student's t (assumes equal population variances).
    Equal,
    /// Welch's t with Satterthwaite df (does not assume equal variances): the
    /// default, as in R `t.test`. SciPy `ttest_ind` defaults to [`Self::Equal`].
    #[default]
    Welch,
}

/// The rank test for two groups.
///
/// The p of Mann–Whitney assumes that both groups come from the same distribution
/// under the null. Groups that differ in spread alone make it reject too often or
/// too rarely: at level 0.05, 13.9% of the time for 10 values against 40 when the 10
/// have 3 times the spread, and 1.0% when the 40 have it. Brunner–Munzel allows for
/// unequal spread (5.5% and 5.0% there), but its t distribution is an approximation
/// that rejects too often in small groups: 7.9% for 5 against 5. The percentages are
/// from 100,000 simulated datasets each.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum RankMethod {
    /// Brunner–Munzel when both groups have at least 10 values, do not
    /// separate completely (every value of one above every value of the other)
    /// and are not all one value, else Mann–Whitney. Otherwise the spread of the
    /// data plays no part. A permutation p needs no t distribution, so under
    /// [`Method::Permutation`] it is Brunner–Munzel from 2 values in both groups,
    /// and Mann–Whitney where a group has one value or every value is tied, which
    /// leaves no rank variance.
    ///
    /// For a level far below 0.05 with small groups choose
    /// [`MannWhitney`](Self::MannWhitney): at level 0.001 with 10 against 10,
    /// Brunner–Munzel rejects 0.43% of the time and Mann–Whitney 0.08%. Close to
    /// complete separation its p can be far too small: 6.8e-43 for the whole
    /// numbers 0 to 14 against 14 to 28, where the exact Mann–Whitney p is 2.6e-8.
    #[default]
    Auto,
    /// Mann–Whitney U (Wilcoxon rank-sum), without a confidence interval.
    #[doc(alias("wilcox.test", "mannwhitneyu"))]
    MannWhitney,
    /// Brunner–Munzel t, with a confidence interval. No analytic p for
    /// completely separated groups. Needs 2 values in each group.
    #[doc(alias("brunnermunzel", "brunnermunzel.test"))]
    BrunnerMunzel,
}

/// Smallest group for which [`RankMethod::Auto`] takes Brunner–Munzel. At level
/// 0.05 its t approximation rejects 7.9% of the time at 5 against 5 and 5.5% at 10
/// against 10. A limit of 20 would leave 10 against 40 with unequal spread to
/// Mann–Whitney, which rejects up to 13.9%.
const BM_MIN: usize = 10;

/// Variance (data scaled to a largest value in [1, 2)) below which the squares
/// have lost digits to underflow.
const SPREAD_UNDERFLOW: f64 = 1e-290;

/// The Welch se `√(vA/nA + vB/nB)` and the Welch–Satterthwaite df
/// `(vA/nA + vB/nB)² / [(vA/nA)²/(nA−1) + (vB/nB)²/(nB−1)]`. `q` is vA/vB, which the fit may know
/// more accurately than the ratio of `sa` and `sb` (see [`TwoSample`]).
fn welch(sa: &Variance, sb: &Variance, q: f64) -> (f64, f64) {
    let (na, nb) = (sa.count() as f64, sb.count() as f64);
    let (va, vb) = (
        sa.var_unchecked(Ddof::Sample),
        sb.var_unchecked(Ddof::Sample),
    );
    let se_term = va / na + vb / nb;
    let a_term = va / na;
    let b_term = vb / nb;
    // A square outside the normal range (data at extreme scales) loses digits or
    // is 0 or inf, and both terms can underflow to 0; then the df depends only on
    // the ratio of the terms, r = smaller/larger, taken from q:
    // df = (1 + r)² / (1/(n_hi − 1) + r²/(n_lo − 1)).
    if (square_inexact(a_term)
        || square_inexact(b_term)
        || square_inexact(se_term)
        || se_term == 0.0)
        && !q.is_nan()
    {
        let ra = q * (nb / na);
        let (r, n_hi, n_lo) = if ra <= 1.0 {
            (ra, nb, na)
        } else {
            (1.0 / ra, na, nb)
        };
        let df = (1.0 + r) * (1.0 + r) / (1.0 / (n_hi - 1.0) + r * r / (n_lo - 1.0));
        return (math::sqrt(se_term), df);
    }
    let df =
        (se_term * se_term) / ((a_term * a_term) / (na - 1.0) + (b_term * b_term) / (nb - 1.0));
    (math::sqrt(se_term), df)
}

/// Standard error of `mean(a) − mean(b)` and its df: pooled Student or Welch.
/// `q` is vA/vB, as [`welch`].
fn mean_diff_se(sa: &Variance, sb: &Variance, var: VarAssumption, q: f64) -> (f64, f64) {
    let (na, nb) = (sa.count() as f64, sb.count() as f64);
    match var {
        VarAssumption::Equal => (
            math::sqrt(pooled_var(sa, sb) * (1.0 / na + 1.0 / nb)),
            na + nb - 2.0,
        ),
        VarAssumption::Welch => welch(sa, sb, q),
    }
}

/// Two-sample t of `mean(a) − mean(b)` and its df, as [`mean_diff_se`].
fn mean_diff_t(sa: &Variance, sb: &Variance, var: VarAssumption, q: f64) -> (f64, f64) {
    let (se, df) = mean_diff_se(sa, sb, var, q);
    (sa.mean_diff(sb) / se, df)
}

/// t² with the sign of t, for the t of [`mean_diff_t`] of two samples of whole
/// numbers, up to a factor common to every split of the same values. With `S`
/// the sum and `D = n·Σx² − S²` of a sample it is `(nB·S_A − nA·S_B)²` over
/// `w_A·D_A + w_B·D_B`, `w_A` = nB pooled and nB²·(nB − 1) for Welch.
fn exact_t(a: &[f64], b: &[f64], var: VarAssumption) -> Exact {
    let (na, nb) = (a.len() as i128, b.len() as i128);
    let ((sa, da), (sb, db)) = (exact_sums(a), exact_sums(b));
    let weight = |other: i128| match var {
        VarAssumption::Equal => other,
        VarAssumption::Welch => other * other * (other - 1),
    };
    let part = |d, other| dd_mul(dd_i128(d), dd_i128(weight(other)));
    Exact::signed_square(nb * sa - na * sb, dd_add(part(da, nb), part(db, na)))
}

/// Shuffle draw `d` of the pooled positions into `idx` and mark in `in_a`, of
/// the same length, the first `na` as group A.
fn mark_a(na: usize, d: u64, seed: u64, idx: &mut [u32], in_a: &mut [bool]) {
    draw_split(idx.len(), na, d, seed, idx).expect("buffer of length n ≤ u32::MAX");
    in_a.fill(false);
    for &i in &idx[..na] {
        in_a[i as usize] = true;
    }
}

/// The hypothesis of a [`TwoSample`] fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum TwoSampleH {
    /// `mean(a) − mean(b)`, 0 under the null; `var` picks the t statistic and
    /// its CI. `Greater` is the alternative `mean(a) > mean(b)`.
    #[doc(alias("t.test", "ttest_ind"))]
    Mean {
        /// Pooled (Student) or Welch.
        var: VarAssumption,
    },
    /// `var(a)/var(b)`, 1 under the null. `Greater` is the alternative
    /// `var(a)/var(b) > 1`.
    #[doc(alias = "var.test")]
    Var,
    /// Whether the values of one group tend to be larger. `Greater` is the
    /// alternative that those of A do. Brunner–Munzel tests
    /// `P(A > B) + ½·P(A = B) = ½`. The p of Mann–Whitney is exact when both
    /// groups come from the same distribution. The interval is for
    /// `P(A > B) + ½·P(A = B)`.
    #[doc(alias("wilcox.test", "mannwhitneyu", "ranksums", "rank-sum"))]
    Rank {
        /// Mann–Whitney, Brunner–Munzel or the choice between them.
        method: RankMethod,
    },
    /// Two-sample Kolmogorov–Smirnov: A and B have the same distribution.
    /// Unlike the other hypotheses, the sides follow R and SciPy: `Greater`
    /// is the alternative that the CDF of A lies above that of B (statistic
    /// `D⁺ = max(F_A − F_B)`, so A tends to have smaller values), `Less` the
    /// reverse (`D⁻ = max(F_B − F_A)`), `TwoSided` `D = max|F_A − F_B|`.
    #[doc(alias("ks", "ks.test", "ks_2samp"))]
    KolmogorovSmirnov,
    /// Two-sample Anderson–Darling: A and B have the same distribution. It gives
    /// the tails more weight than `KolmogorovSmirnov`. `TwoSided` only.
    #[doc(alias("ad.test", "anderson_ksamp", "ad_2samp"))]
    AndersonDarling,
}

/// The values of the samples A and B.
type Samples = (Vec<f64>, Vec<f64>);

/// The exponent `k`, the variance ratio vA/vB and both samples divided by
/// `2^k`, with `k` from the largest `|x − mean|` of either sample instead of
/// the largest `|x|`, so a sample whose spread is far below the other sample's
/// values keeps its variance. `None` when both samples are constant. The factor
/// is kept large enough that the scaled values, and their sums, stay finite; a
/// value beyond that makes t, F or d infinite. One sample's variance can still
/// underflow at the shared factor, so the variance ratio is formed from each
/// sample at its own factor.
fn spread_scaled(a: &[f64], b: &[f64]) -> Option<(i32, f64, Samples)> {
    // Per sample: its own scale `ka`, the values at that scale, and, unless
    // constant, the exponent `e` of its largest deviation from the mean with
    // the variance of the values divided by 2^e.
    let part = |x: &[f64]| {
        let ka = scale_exp(&[x]);
        let xs = scaled(x, ka);
        let m = Variance::two_pass(&xs).mean();
        let dev = xs.iter().fold(0.0_f64, |s, &v| s.max((v - m).abs()));
        let own = (dev > 0.0 && dev.is_finite()).then(|| {
            let e = libm::ilogb(dev);
            (
                e + ka,
                Variance::two_pass(&scaled(&xs, e)).var(Ddof::Sample),
            )
        });
        (ka, xs, own)
    };
    let ((ka, xa, oa), (kb, xb, ob)) = (part(a), part(b));
    let ks = oa.iter().chain(&ob).map(|o| o.0).max()?;
    // Largest |x| / 2^ks times the number of values must stay below 2^1023.
    let bits = (usize::BITS - (a.len() + b.len()).leading_zeros()) as i32;
    let ks = ks.max(scale_exp(&[a, b]) + 1 - 1022 + bits);
    // vA/vB = (va/vb)·2^(2(ea − eb)); a constant sample's variance is exactly 0.
    let var_ratio = match (oa, ob) {
        (Some((ea, va)), Some((eb, vb))) => libm::scalbn(va / vb, 2 * (ea - eb)),
        (Some(_), None) => f64::INFINITY,
        _ => 0.0,
    };
    Some((ks, var_ratio, (scaled(&xa, ks - ka), scaled(&xb, ks - kb))))
}

/// Two independent samples, fitted once for the tests of [`TwoSampleH`] and,
/// where a hypothesis has them, its CI and effect sizes.
///
/// ```
/// use commonstats::{EffectKind, Group, Method, Sidedness, TwoSample, TwoSampleH, VarAssumption};
/// let f = TwoSample::fit(&[89., 88., 97., 92.], &[84., 79., 81., 83.]).unwrap();
/// let h = TwoSampleH::Mean { var: VarAssumption::Welch };
/// let r = f.test(h, Sidedness::TwoSided, Method::Analytic).unwrap();
/// assert!(r.p_value < 0.05);
/// let ci = f.ci(h, 0.95).unwrap();
/// assert!(ci.lower > 0.0);
/// let g = f.effect_size(h, EffectKind::GlassDelta { control: Group::B }).unwrap();
/// assert!(g.value > 0.0);
/// ```
#[derive(Debug, Clone)]
pub struct TwoSample {
    // The samples as given, A then B: ranks come from these, since scaling can
    // underflow small values into ties. One buffer, which the rank tests and the
    // shuffles read as the pooled sample.
    pooled: Vec<f64>,
    // Of the samples scaled by 2^-scale_exp.
    sa: Variance,
    sb: Variance,
    scale_exp: i32,
    // var(a)/var(b), formed from each sample at its own scale where a scaled
    // variance underflows.
    var_ratio: f64,
    // Both samples scaled by 2^-scale_exp, for the shuffled t; `None` where
    // they need no scaling.
    scaled: Option<Samples>,
}

impl TwoSample {
    /// Fit the samples `a` and `b`, of at least one value each.
    ///
    /// A group of one value has no variance. The Welch t, the variance ratio and
    /// Brunner–Munzel then return [`StatError::TooFewObservations`]. The pooled t,
    /// d and g take the variance of the other group, and need 3 values in both
    /// together. Mann–Whitney, Kolmogorov–Smirnov and Anderson–Darling work at every size.
    ///
    /// NaN in either sample propagates: t, F, p, the CI and every effect size
    /// are NaN (omit with [`crate::nan::complete`] first). A ±inf value makes
    /// t, F, p, the CI and d NaN; the unstandardised difference carries the
    /// inf. Without spread in both samples, t and d are NaN for equal means
    /// (0/0) and ±inf otherwise, with p from the limit and a CI of width 0 at
    /// the difference (the Welch df is then NaN); F is NaN when both samples
    /// have no spread, and 0 or +inf with p from the limit when one has.
    ///
    /// # Errors
    /// [`StatError::EmptyInput`] when either sample is empty.
    pub fn fit(a: &[f64], b: &[f64]) -> Result<TwoSample, StatError> {
        need_one(a)?;
        need_one(b)?;
        let (sa, sb) = (Variance::two_pass(a), Variance::two_pass(b));
        let mut pooled = Vec::with_capacity(a.len() + b.len());
        pooled.extend_from_slice(a);
        pooled.extend_from_slice(b);
        // Never for a group of one value, whose variance is NaN.
        if in_range(sa.var(Ddof::Sample)) && in_range(sb.var(Ddof::Sample)) {
            return Ok(TwoSample {
                pooled,
                var_ratio: sa.var(Ddof::Sample) / sb.var(Ddof::Sample),
                sa,
                sb,
                scale_exp: 0,
                scaled: None,
            });
        }
        let mut k = scale_exp(&[a, b]);
        let mut down = (scaled(a, k), scaled(b, k));
        let (mut sa, mut sb) = (Variance::two_pass(&down.0), Variance::two_pass(&down.1));
        // One finite value has no spread, as constant data: 0.
        let var = |s: &Variance| match s.count() {
            1 => s.m2,
            _ => s.var_unchecked(Ddof::Sample),
        };
        let (va, vb) = (var(&sa), var(&sb));
        let mut var_ratio = va / vb;
        // The spread of a sample far below the largest value underflows in the
        // squares; then the factor is taken from the spread instead. A NaN
        // variance (NaN or ±∞ in the data) stays: every answer is NaN.
        if !(va.is_nan() || vb.is_nan()) && (va < SPREAD_UNDERFLOW || vb < SPREAD_UNDERFLOW) {
            if let Some((ks, q, at_spread)) = spread_scaled(a, b) {
                (k, var_ratio, down) = (ks, q, at_spread);
                (sa, sb) = (Variance::two_pass(&down.0), Variance::two_pass(&down.1));
            }
        }
        Ok(TwoSample {
            pooled,
            sa,
            sb,
            scale_exp: k,
            var_ratio,
            scaled: Some(down),
        })
    }

    /// Pooled midranks (a then b) and the tie-group sizes.
    pub(super) fn pooled_ranks(&self) -> (Vec<f64>, Vec<u32>) {
        pooled_ranks(&self.pooled)
    }

    /// The samples A and B as given.
    fn parts(&self) -> (&[f64], &[f64]) {
        self.pooled.split_at(self.sa.count() as usize)
    }

    /// The order of the pooled sample.
    pub(super) fn pooled_order(&self) -> Pooled2 {
        pooled2(&self.pooled, self.sa.count() as usize)
    }

    fn any_nan(&self) -> bool {
        self.pooled.iter().any(|x| x.is_nan())
    }

    /// The smaller group has the 2 values its own variance needs.
    fn need_variances(&self) -> Result<(), StatError> {
        let (a, b) = self.parts();
        need_n(2, a.len().min(b.len()))
    }

    /// The groups have the sizes that the t of `Mean` under `var` needs.
    fn need_t(&self, var: VarAssumption) -> Result<(), StatError> {
        match var {
            VarAssumption::Equal => need_n(3, self.pooled.len()),
            VarAssumption::Welch => self.need_variances(),
        }
    }

    /// Test of `h` with the p of `side`.
    ///
    /// `Mean { var: Equal }`: pooled Student t, `df` = nA + nB − 2.
    /// `Mean { var: Welch }`: Welch t, `df` = Welch–Satterthwaite. Matches
    /// R `t.test(a, b, var.equal = …, alternative = …)` and
    /// `scipy.stats.ttest_ind` (`tests/fixtures/ttests.json`,
    /// `tests/fixtures/htest_sides.json`).
    ///
    /// `Var`: F = var(a)/var(b) (ddof 1), `df` = nA − 1, `df2` =
    /// nB − 1. `Greater` is the upper F tail and `Less` the lower,
    /// each evaluated directly; `TwoSided` is min(1, 2·min(lower, upper)),
    /// NaN when F is NaN (two constant samples), as R. Matches R
    /// `var.test(a, b, alternative = …)` (`tests/fixtures/ftest.json`,
    /// `tests/fixtures/htest_sides.json`).
    ///
    /// `Rank { method: Auto }` is one of the two rank tests below, by the rule of
    /// [`RankMethod::Auto`]; `rank_method` of the result names it.
    ///
    /// `Rank { method: MannWhitney }`: the statistic `U` of A = (rank sum of A in the
    /// pooled sample, midranks for ties) − nA(nA + 1)/2 (counts the pairs with
    /// a > b, half a pair for each tie), `df` = `None`. `Less` is `P(U ≤ u)`,
    /// `Greater` `P(U ≥ u)`, each computed on its own, and `TwoSided`
    /// min(1, 2·min of the two).
    ///
    /// Without ties the p-value is exact at every sample size. For small samples,
    /// and for up to 6 values against almost any number, it is a ratio of integer
    /// counts, the coefficients of the Gaussian binomial (Harding 1984), rounded
    /// once. For others it is a contour integral of their generating function,
    /// within 1e-14 relative of that ratio for p down to 1e-10. With at least 22
    /// values in the smaller sample, 58 in both together and U within 3.3 standard
    /// deviations of its mean, it can come from a Fourier sum instead, within 1e-14
    /// for p from 0.1 up and within 1e-12 below. Cost O(N log N) for the ranks,
    /// then O(min(nA, nB)).
    ///
    /// With ties the p-value is conditional on the pooled values: every choice of
    /// nA of them is equally likely. It comes from the first of these that applies:
    ///
    /// - Counting, by the shift algorithm (Streitberg & Röhmel 1986) or by numerical
    ///   inversion of the generating function, while it is short enough and takes at
    ///   most 32 MB. That holds for both samples up to 700 with nearly all values
    ///   distinct, and up to 5000 with 3 to 20 distinct values. The relative error
    ///   is up to 1e-13.
    /// - A Fourier inversion, where at most 20 values of the smaller sample are
    ///   expected outside the largest tie group, for p from 1e-10 up. The absolute
    ///   error is below 1e-14 up to samples such as 10 against 50 000 with few ties,
    ///   or 20 against 400 000 with 90% of all values equal. For larger ones the
    ///   ranks are rounded; the largest relative error found is 0.1% for p from 0.001
    ///   up, and 8% below.
    /// - A double saddlepoint approximation (Robinson 1982). Its error for p from
    ///   0.001 up is mostly below 0.01%; the largest found is 7%, for 147 against
    ///   30 654 with 86% of all values equal.
    ///
    /// With every value tied, `U = nA·nB/2` and p is 1. A NaN in the data gives
    /// NaN. Matches R `wilcox.test(a, b, alternative = …, exact = TRUE)` and,
    /// without ties, `scipy.stats.mannwhitneyu(a, b, method = 'exact')`
    /// (`tests/fixtures/htest_ranksum.json`). Their defaults for large samples are
    /// the normal approximation, further from the exact p-value.
    ///
    /// `Rank { method: BrunnerMunzel }` (Brunner & Munzel 2000): with `p̂ = P(A > B) + ½·P(A = B)`
    /// and the rank variances `S²_A`, `S²_B` of the placements (pooled midrank
    /// minus midrank within the group), the statistic is
    /// `nA·nB·(R̄_A − R̄_B)/(N·√(nA·S²_A + nB·S²_B))`, positive when A tends
    /// larger (the negative of `scipy.stats.brunnermunzel`'s), with the
    /// Welch–Satterthwaite `df` of `nA·S²_A` and `nB·S²_B`, and the p-value
    /// from the t distribution with that `df`. With completely separated
    /// samples or every value tied both rank variances are 0, and `df`, the
    /// p-value and the CI are NaN (`p̂` stays defined). The statistic is then +∞
    /// where every value of A is the larger, −∞ where every value of B is, and NaN
    /// for tied values; a permutation p-value exists for separated samples. A NaN
    /// in the data gives NaN. Cost O(N log N). Matches `scipy.stats.brunnermunzel`
    /// and R `brunnermunzel.test(b, a, …)` (`tests/fixtures/htest_bm.json`).
    ///
    /// `KolmogorovSmirnov` (two-sample): the statistic is D⁺, D⁻ or D (see
    /// [`TwoSampleH::KolmogorovSmirnov`] for the sides, which follow R and
    /// SciPy) over the pooled sorted values, the ECDF difference taken only at
    /// the end of each group of tied values; `df` = `None`. It is `k/(nA·nB)` for
    /// an integer `k`, rounded once.
    ///
    /// The p-value is conditional on the pooled values: under the null every
    /// choice of nA of the N pooled values as group A is equally likely, as in a
    /// permutation test. Without ties it depends on nA, nB and the statistic only,
    /// with ties also on the sizes and the order of the tie groups.
    ///
    /// The p-value is exact while its estimated cost is low: at p = 0.05 and nA
    /// close to nB up to samples of about 50 000 two-sided and 33 000 one-sided
    /// without ties, and of about 95 000 and 65 000 with 100 to 1000 tie groups.
    /// Without ties it is exact for `nA = nB` at any size. It stays exact up to a
    /// higher cost where the large-sample form would be off by more than 1%: with
    /// fewer than 5000 values in the smaller sample, with many small tie groups of
    /// mixed sizes, and for p below 1e-8.
    ///
    /// The exact p-value is the probability that a random lattice path touches a
    /// point where the bound is reached (Schröer & Trenkler 1995), summed from
    /// positive terms only, never as `1 −` the probability of no touch. When
    /// `nA·nB ≤ 1 000 000` or `min(nA, nB) ≤ 20`, or two-sided when `nA·nB·N ≤
    /// 6.25e10`, a path without ties is followed over the lattice points where the
    /// bound is not reached, and the relative rounding error grows with N: at most
    /// about 1e-14 at N = 5000, 3e-14 at 1e5 and 2e-13 from 1e6 to 1e7. For `nA =
    /// nB` without ties it is the closed form of Gnedenko & Korolyuk (1951),
    /// within 1e-14 up to 1e7 values a sample, at most nA multiplications. In all
    /// other cases the path goes from one tie-group end to the next by the
    /// binomial probabilities of the group; the error is at most about 4e-14 with
    /// thousands of groups, 2e-15 in most cases, and within 1e-14 without ties.
    ///
    /// For other data the p-value of `KolmogorovSmirnov` is the probability
    /// that a random path passes the bound at a tie-group end, by an integral from
    /// one large group to the next (after Dimitrova, Jia & Kaishev 2026, Theorem
    /// 2.3) with binomial steps and a continuous path over the small groups, or
    /// the untied values, between. Against the exact p-value `test` was within
    /// 0.4% in 2642 random cases without ties, up to 4 million values and p down
    /// to 1e-20, and within 1.1% in 10 299 with ties, up to 1.8 million values and
    /// p down to 1e-8. In data too large for the exact count the large-sample form
    /// is, with ties, within 4% for p down to 0.001 and 6% down to 1e-8. Without
    /// ties those data have a smaller sample below 5000 and more than about 3
    /// million values in the larger one, or p below 1e-8; for p down to 0.001 the
    /// form is within 1.3% from 300 values in the smaller sample and within 6%
    /// below that. For p below 1e-20 it can have no correct digit.
    ///
    /// For `KolmogorovSmirnov` a NaN in the data gives NaN. Cost O(N log N) for
    /// the statistic. Matches R `ks.test(a, b, alternative = …, exact = TRUE)`
    /// (R ≥ 4.3) on the exact rows, and `scipy.stats.ks_2samp(a, b, method =
    /// 'exact')` on those without ties (`tests/fixtures/htest_ks2.json`). The
    /// default of R and SciPy for large samples is a limit form, further from
    /// the exact p-value.
    ///
    /// `AndersonDarling` (Scholz & Stephens 1987, equation 6 for two samples):
    /// `A² = (1/(nA·nB))·Σ l·(N·M − nA·B)²/(B·(N − B))` over the groups of tied
    /// values but the last, with `l` the size of the group and `B`, `M` the values
    /// and the values of A up to its end; `df` = `None`. It is within 1e-14 relative.
    /// `scipy.stats.anderson_ksamp(…, midrank=False)` reports it standardized,
    /// `(A² − 1)/σ`. Equal samples in every tie group give A² = 0 and p = 1, a NaN
    /// in the data gives NaN, and ±∞ is the largest or smallest value.
    ///
    /// The p-value is the share of the splits of the pooled values into nA and nB
    /// with an A² at least as large, given the ties. It is computed in one of four
    /// ways, with these relative errors in 9 of 10 random cases:
    ///
    /// | Data | p-value | at p = 0.05 | 0.01 | 0.001 |
    /// |---|---|---|---|---|
    /// | 10 against 10, one value against any number, 300 against 300 on 2 levels | every split | below 1e-13 | below 1e-13 | below 1e-13 |
    /// | up to 240 values in the smaller sample, or fewer than 100 of them expected outside the largest group of equal values | sum on 1000 to 8000 steps | 1.1% | 2.3% | 6.4% |
    /// | larger samples with ties | normal approximation | 1.6% | 2.4% | 6.0% |
    /// | no ties, nA·nB ≥ 40 000, both samples from 20 values | limit distribution | 0.3% | 0.6% | 2.0% |
    ///
    /// Where a third or more of the values are equal and the smaller sample has few
    /// values outside them, many splits can have almost the same A²: then the sum gave
    /// a p from a third too small to 5 times too large. With two or three large groups
    /// of equal values the normal approximation was up to 18% off.
    /// Use `Method::Permutation` for such data when p is near your threshold.
    ///
    /// Cost O(N log N) for the statistic. The p-value adds at most O(N) and, where it
    /// is the sum, up to 1.5·10⁹ multiplications with additions and 31 MB.
    ///
    /// `df2` is `None` for all but `Var`.
    ///
    /// Under `Method::Permutation`, all but `Var`
    /// (`RankMethod::Auto` is Brunner–Munzel from 2 values in both groups, unless
    /// every value is tied): the
    /// values of `a` then `b` are pooled and shuffled, the first nA after the
    /// shuffle are group A, and each draw's t is the pooled or Welch t (as
    /// `var`) of the regrouped values, or for Mann–Whitney the U of the pooled
    /// ranks at the group A positions (O(N) a draw). For Mann–Whitney the draw
    /// statistic T is U − nA·nB/2, so `perm.null` and `null_max` are on that
    /// centred scale while `statistic` stays U. For Brunner–Munzel each draw
    /// relabels the pooled values and recomputes the statistic itself (not
    /// centred or rescaled; the studentized permutation test of Neubert &
    /// Brunner 2007), O(N) a draw; a draw that separates the groups is ±∞. For
    /// `KolmogorovSmirnov` each draw relabels the pooled sorted values and
    /// takes the side's own statistic (O(N) a draw), so `perm.null` and
    /// `null_max` hold D⁺, D⁻ or D itself, never negated, and the count is of
    /// draws with a statistic at least the observed one. For `AndersonDarling` each
    /// draw's A² is taken the same way. Checked against a
    /// per-draw replay of the published stream
    /// (`tests/fixtures/htest_perm.json`).
    ///
    /// # Errors
    /// [`StatError::TooFewObservations`] for the pooled t with fewer than 3 values
    /// in both groups together, and for the Welch t, `Var` and
    /// `RankMethod::BrunnerMunzel` with a group of one value.
    /// [`StatError::Unsupported`] for `AndersonDarling` with another side than
    /// `TwoSided`. Under `Permutation`: [`StatError::Unsupported`] for `Var` (a
    /// label shuffle tests equal distributions, not equal variances);
    /// [`StatError::DomainError`] when `n_perm` is 0; [`StatError::TooLarge`] when
    /// it is above `u32::MAX` or its draws do not fit in memory.
    pub fn test(
        &self,
        h: TwoSampleH,
        side: Sidedness,
        method: Method,
    ) -> Result<TestResult, StatError> {
        let (sa, sb) = (&self.sa, &self.sb);
        let (na, nb) = (sa.count() as f64, sb.count() as f64);
        match h {
            TwoSampleH::Mean { var } => {
                self.need_t(var)?;
                let (t, df) = mean_diff_t(sa, sb, var, self.var_ratio);
                match method {
                    Method::Analytic => Ok(analytic(t, Some(df), None, t_p(t, df, side), side)),
                    Method::Permutation { n_perm, seed } => {
                        perm::check(n_perm, self.pooled.len() as u64)?;
                        let stat = self.shuffle_stat(var, seed);
                        perm::result(t, Some(df), None, side, n_perm, false, stat)
                    }
                }
            }
            TwoSampleH::Rank { method: rank } => {
                let rank = self.resolve(rank, method);
                let mut r = match rank {
                    RankMethod::MannWhitney => self.mann_whitney_test(side, method),
                    RankMethod::Auto | RankMethod::BrunnerMunzel => {
                        self.brunner_munzel_test(side, method)
                    }
                }?;
                r.rank_method = Some(rank);
                Ok(r)
            }
            TwoSampleH::KolmogorovSmirnov => self.ks_test(side, method),
            TwoSampleH::AndersonDarling => self.ad_test(side, method),
            TwoSampleH::Var => {
                if method != Method::Analytic {
                    return Err(no_scheme());
                }
                self.need_variances()?;
                let (d1, d2) = (na - 1.0, nb - 1.0);
                let f = self.var_ratio;
                let p = match side {
                    Sidedness::Greater => f_sf(f, d1, d2),
                    Sidedness::Less => f_cdf(f, d1, d2),
                    Sidedness::TwoSided => f_two_sided(f, d1, d2),
                };
                Ok(analytic(f, Some(d1), Some(d2), p, side))
            }
        }
    }

    /// The rank test `rank` stands for on these samples, never `Auto`. A NaN in
    /// the data counts neither as separation nor as a tie.
    fn resolve(&self, rank: RankMethod, method: Method) -> RankMethod {
        if rank != RankMethod::Auto {
            return rank;
        }
        let tied = self.pooled.iter().all(|&x| x == self.pooled[0]);
        if tied || self.need_variances().is_err() {
            return RankMethod::MannWhitney;
        }
        let (a, b) = self.parts();
        let above = |x, y| matches!((min(x), max(y)), (Ok(lo), Ok(hi)) if lo > hi);
        let small = a.len().min(b.len()) < BM_MIN;
        if method == Method::Analytic && (small || above(a, b) || above(b, a)) {
            RankMethod::MannWhitney
        } else {
            RankMethod::BrunnerMunzel
        }
    }

    fn mann_whitney_test(&self, side: Sidedness, method: Method) -> Result<TestResult, StatError> {
        if self.any_nan() {
            return self.nan_rank_result(None, side, method);
        }
        let (ranks, sizes) = self.pooled_ranks();
        let (a, b) = self.parts();
        let (ia, ib) = (a.len(), b.len());
        let u = u_a(&ranks, ia);
        match method {
            Method::Analytic => {
                let p = rank_sum_p(u, ia, ib, &sizes, side);
                Ok(analytic(u, None, None, p, side))
            }
            Method::Permutation { n_perm, seed } => {
                perm::check(n_perm, (ia + ib) as u64)?;
                let stat = self.rank_shuffle_stat(&ranks, seed);
                perm::result(u, None, None, side, n_perm, false, stat)
            }
        }
    }

    fn brunner_munzel_test(
        &self,
        side: Sidedness,
        method: Method,
    ) -> Result<TestResult, StatError> {
        self.need_variances()?;
        if self.any_nan() {
            return self.nan_rank_result(Some(f64::NAN), side, method);
        }
        let p = self.pooled_order();
        let bm = brunner_munzel(&p, &mut alloc::vec![0.0; self.pooled.len()]);
        match method {
            Method::Analytic => {
                // Without a df there is no t distribution; `t_p` would give the limit of ±∞.
                let p = if bm.df.is_nan() {
                    f64::NAN
                } else {
                    t_p(bm.stat, bm.df, side)
                };
                Ok(analytic(bm.stat, Some(bm.df), None, p, side))
            }
            Method::Permutation { n_perm, seed } => {
                perm::check(n_perm, self.pooled.len() as u64)?;
                let stat = self.bm_shuffle_stat(p, seed);
                perm::result(bm.stat, Some(bm.df), None, side, n_perm, false, stat)
            }
        }
    }

    /// The result of a rank test on data with a NaN: statistic and p are NaN,
    /// under `Permutation` every draw too, and the df is `df`.
    fn nan_rank_result(
        &self,
        df: Option<f64>,
        side: Sidedness,
        method: Method,
    ) -> Result<TestResult, StatError> {
        let nan = f64::NAN;
        match method {
            Method::Analytic => Ok(analytic(nan, df, None, nan, side)),
            Method::Permutation { n_perm, .. } => {
                perm::check(n_perm, self.pooled.len() as u64)?;
                perm::result(nan, df, None, side, n_perm, false, |_, null| {
                    null.push(nan, 0.0, || None);
                })
            }
        }
    }

    /// The t of label-shuffle draw `d`: group A is the values at the first nA
    /// shuffled positions, in whole numbers of their step where they have one
    /// ([`whole_steps`]). Draw 0 gives the analytic t, bit for bit where they
    /// have none.
    ///
    /// Bound on the rounding: `4ε·(M/se·(1 + |t|·h) + |t|)`, `M` the largest
    /// value and `h = √(1/nA + 1/nB)`: the difference of the means is off by
    /// about ε·M, and the sd by as much.
    pub(super) fn shuffle_stat(
        &self,
        var: VarAssumption,
        seed: u64,
    ) -> impl FnMut(u64, &mut Null) + '_ {
        let na = self.sa.count() as usize;
        let n = self.pooled.len();
        let steps = whole_steps(self.pooled.iter());
        let whole = steps.is_some();
        let x: Cow<[f64]> = match (steps, &self.scaled) {
            (Some(mut k), _) => {
                from_first(&mut k);
                k.into()
            }
            (None, Some((a, b))) => [&a[..], b].concat().into(),
            (None, None) => (&self.pooled).into(),
        };
        let max = max_abs(&x);
        let whole = whole && sums_fit(n, max);
        let h = math::sqrt(1.0 / na as f64 + 1.0 / (n - na) as f64);
        let mut idx = alloc::vec![0u32; n];
        let mut in_a = alloc::vec![false; n];
        let mut buf = alloc::vec![0.0; n];
        move |d, null| {
            mark_a(na, d, seed, &mut idx, &mut in_a);
            let (mut ka, mut kb) = (0, na);
            for (&x, &is_a) in x.iter().zip(&in_a) {
                // Without a branch, which a random label mispredicts half the time.
                buf[if is_a { ka } else { kb }] = x;
                ka += usize::from(is_a);
                kb += usize::from(!is_a);
            }
            let (a, b) = buf.split_at(na);
            let (sa, sb) = (Variance::two_pass(a), Variance::two_pass(b));
            let q = sa.var_unchecked(Ddof::Sample) / sb.var_unchecked(Ddof::Sample);
            let se = mean_diff_se(&sa, &sb, var, q).0;
            let t = sa.mean_diff(&sb) / se;
            let abs = 4.0 * f64::EPSILON * max / se;
            let rel = abs * h + 4.0 * f64::EPSILON;
            null.push_ratio(t, (abs, rel), || whole.then(|| exact_t(a, b, var)));
        }
    }

    /// The Mann–Whitney U − nA·nB/2 of label-shuffle draw `d`: the pooled
    /// midranks at the first nA shuffled positions, doubled and summed as
    /// integers, so equal U are equal bit for bit. Draw 0 gives the analytic
    /// U − nA·nB/2 bit for bit.
    pub(super) fn rank_shuffle_stat(
        &self,
        ranks: &[f64],
        seed: u64,
    ) -> impl FnMut(u64, &mut Null) + use<> {
        let na = self.sa.count() as usize;
        let n = ranks.len();
        let twice: Vec<u64> = ranks.iter().map(|r| (2.0 * r) as u64).collect();
        // 2·(nA(nA + 1)/2 + nA·nB/2), in u64 because it passes a 32-bit `usize`
        // (wasm32). Σ 2R ≤ n(n + 1) fits too, as n ≤ u32::MAX.
        let centre = na as u64 * (n as u64 + 1);
        let mut idx = alloc::vec![0u32; n];
        move |d, null| {
            draw_split(n, na, d, seed, &mut idx).expect("buffer of length n ≤ u32::MAX");
            let sum: u64 = idx[..na].iter().map(|&i| twice[i as usize]).sum();
            // |2U − nA·nB| ≤ nA·nB < 2⁶³.
            null.push(sum.wrapping_sub(centre) as i64 as f64 / 2.0, 0.0, || None);
        }
    }

    /// The Brunner–Munzel statistic of label-shuffle draw `d`: the pooled sorted
    /// values with the first nA shuffled positions labelled A. Draw 0 gives the
    /// analytic statistic bit for bit.
    ///
    /// U is exact, so only the variances of the placements round. They are plain
    /// sums of at most N terms, and rounding the mean moves each placement by
    /// at most ε·N; with `D² = nA·S²_A + nB·S²_B` that is a share of at most
    /// about `ε·N·(1 + √N/D)` of D.
    pub(super) fn bm_shuffle_stat(
        &self,
        mut p: Pooled2,
        seed: u64,
    ) -> impl FnMut(u64, &mut Null) + use<> {
        let na = self.sa.count() as usize;
        let n = self.pooled.len();
        let mut idx = alloc::vec![0u32; n];
        let mut in_a = alloc::vec![false; n];
        let mut place = alloc::vec![0.0; n];
        let (fa, fb) = (na as f64, (n - na) as f64);
        let fits = sums_fit(n, 2.0 * n as f64);
        move |d, null| {
            mark_a(na, d, seed, &mut idx, &mut in_a);
            for (lab, &k) in p.in_a.iter_mut().zip(&p.order) {
                *lab = in_a[k as usize];
            }
            let bm = brunner_munzel(&p, &mut place);
            let share = 1.0 + math::sqrt(fa + fb) / (fa * fb * bm.se);
            let err = 4.0 * f64::EPSILON * math::fabs(bm.stat) * (fa + fb) * share;
            null.push(bm.stat, err, || {
                // T² = (2U − nA·nB)² / (D_A/(nA − 1) + D_B/(nB − 1)), `D` the
                // n·Σv² − (Σv)² of the doubled placements.
                fits.then(|| {
                    place.iter_mut().for_each(|v| *v *= 2.0);
                    let (a, b) = place.split_at(na);
                    let (ia, ib) = (a.len() as i128, b.len() as i128);
                    let ((u, da), (_, db)) = (exact_sums(a), exact_sums(b));
                    let part = |d, w| dd_mul(dd_i128(d), dd_i128(w));
                    Exact::signed_square(u - ia * ib, dd_add(part(da, ib - 1), part(db, ia - 1)))
                })
            });
        }
    }

    /// Two-sided t confidence interval of `mean(a) − mean(b)` at coverage
    /// `level`: pooled (df = nA + nB − 2) for `Equal`, Welch (se
    /// `√(vA/nA + vB/nB)`, Welch–Satterthwaite df) for `Welch`, so each inverts
    /// to its test's two-sided p.
    ///
    /// Matches R `t.test(a, b, var.equal = …)$conf.int`
    /// (`tests/fixtures/ttests.json`).
    ///
    /// `Rank`: the Brunner–Munzel interval of `p̂ = P(A > B) + ½·P(A = B)`,
    /// `p̂ ± t_crit(level, df)·se` with `se = √(S²_A/(nA·nB²) + S²_B/(nA²·nB))`,
    /// clipped to [0, 1]; NaN when `df` is NaN (separated or every value tied).
    /// Matches R `brunnermunzel.test(b, a)`, which does not clip, where the
    /// interval lies inside [0, 1] (`tests/fixtures/htest_bm.json`).
    /// `RankMethod::Auto` has it where its analytic test is Brunner–Munzel: both
    /// groups with at least 10 values, not completely separated and not all tied.
    ///
    /// # Errors
    /// [`StatError::ProbabilityOutOfRange`] if `level` ∉ (0, 1);
    /// [`StatError::Unsupported`] for `Var`, `KolmogorovSmirnov`,
    /// `AndersonDarling` and a `Rank`
    /// that takes Mann–Whitney (`RankMethod::MannWhitney`, or `Auto` for other
    /// groups than those above), which have no CI here;
    /// [`StatError::TooFewObservations`] at the sizes where
    /// [`test`](Self::test) returns it.
    pub fn ci(&self, h: TwoSampleH, level: f64) -> Result<Ci, StatError> {
        let var = match h {
            TwoSampleH::Rank { method } => {
                if self.resolve(method, Method::Analytic) == RankMethod::MannWhitney {
                    return Err(StatError::Unsupported(
                        "Mann–Whitney has no confidence interval; RankMethod::BrunnerMunzel has one",
                    ));
                }
                check_level(level)?;
                self.need_variances()?;
                let place = &mut alloc::vec![0.0; self.pooled.len()];
                let bm = brunner_munzel(&self.pooled_order(), place);
                if bm.df.is_nan() || self.any_nan() {
                    return Ok(Ci {
                        lower: f64::NAN,
                        upper: f64::NAN,
                        level,
                    });
                }
                let half = t_crit(level, bm.df) * bm.se;
                return Ok(Ci {
                    lower: (bm.p_hat - half).max(0.0),
                    upper: (bm.p_hat + half).min(1.0),
                    level,
                });
            }
            TwoSampleH::Mean { var } => var,
            TwoSampleH::Var => {
                return Err(StatError::Unsupported("Var has no confidence interval"));
            }
            TwoSampleH::KolmogorovSmirnov => {
                return Err(StatError::Unsupported(
                    "KolmogorovSmirnov has no confidence interval",
                ));
            }
            TwoSampleH::AndersonDarling => {
                return Err(StatError::Unsupported(
                    "AndersonDarling has no confidence interval",
                ));
            }
        };
        check_level(level)?;
        self.need_t(var)?;
        let (sa, sb) = (&self.sa, &self.sb);
        let (se, df) = mean_diff_se(sa, sb, var, self.var_ratio);
        // No spread: width 0, also where the Welch df (and so t) is NaN.
        let half = if se == 0.0 {
            0.0
        } else {
            t_crit(level, df) * se
        };
        let d = sa.mean_diff(sb);
        Ok(Ci {
            lower: libm::scalbn(d - half, self.scale_exp),
            upper: libm::scalbn(d + half, self.scale_exp),
            level,
        })
    }

    /// Effect size of `h`.
    ///
    /// `Mean` (either `var`): [`EffectKind::CohenD`] (the `Default`) =
    /// (mean(a) − mean(b))/sp with the pooled sd sp (ddof 1);
    /// [`EffectKind::HedgesG`] = d·J(nA + nB − 2) (±0 at nA + nB = 3, where
    /// J(1) = 0, also for d = ±inf); [`EffectKind::GlassDelta`] =
    /// (mean(a) − mean(b))/sd(control) (ddof 1, no adjustment);
    /// [`EffectKind::Unstandardised`] = mean(a) − mean(b).
    /// `Var`: [`EffectKind::VarianceRatio`] (the `Default`) = var(a)/var(b).
    /// `Rank` (any `method`): [`EffectKind::ProbSuperiority`] (the `Default`) =
    /// U_A/(nA·nB) = P(A > B) + ½·P(A = B); [`EffectKind::RankBiserial`] =
    /// 2·ProbSuperiority − 1, both NaN when either sample has a NaN.
    /// Match R
    /// `effectsize::p_superiority(a, b, parametric = FALSE)` and
    /// `effectsize::rank_biserial(a, b)`
    /// (`tests/fixtures/htest_ranksum.json`).
    ///
    /// Hedges' g matches R `effectsize::hedges_g(a, b, pooled_sd = TRUE)`,
    /// Glass's Δ `effectsize::glass_delta(a, b, adjust = FALSE)` (control B)
    /// (`tests/fixtures/htest_effects.json`).
    ///
    /// `KolmogorovSmirnov` and `AndersonDarling` have no effect size.
    ///
    /// # Errors
    /// [`StatError::Unsupported`] for a kind not listed for `h`, and for
    /// `KolmogorovSmirnov` and `AndersonDarling`;
    /// [`StatError::TooFewObservations`] for d and g with fewer than 3 values in
    /// both groups together, Glass's Δ with one value in the control group, and
    /// the variance ratio with one value in either group.
    pub fn effect_size(&self, h: TwoSampleH, kind: EffectKind) -> Result<EffectSize, StatError> {
        let (sa, sb) = (&self.sa, &self.sb);
        match h {
            TwoSampleH::Mean { .. } => {
                match kind {
                    EffectKind::Default | EffectKind::CohenD | EffectKind::HedgesG => {
                        self.need_t(VarAssumption::Equal)?;
                    }
                    EffectKind::GlassDelta { control: Group::A } => {
                        need_n(2, self.parts().0.len())?
                    }
                    EffectKind::GlassDelta { control: Group::B } => {
                        need_n(2, self.parts().1.len())?
                    }
                    _ => {}
                }
                let diff = sa.mean_diff(sb);
                let d = diff / math::sqrt(pooled_var(sa, sb));
                let df = (sa.count() + sb.count()) as f64 - 2.0;
                effect(kind, EffectKind::CohenD, |k| match k {
                    EffectKind::CohenD => Some(d),
                    EffectKind::HedgesG => Some(hedges_g(d, df)),
                    EffectKind::GlassDelta { control } => {
                        // The control group's sd at its own scale: at the shared
                        // one a spread far below the other group's underflows.
                        let (v, k) = variance_scaled(match control {
                            Group::A => self.parts().0,
                            Group::B => self.parts().1,
                        });
                        let sd = math::sqrt(v.var_unchecked(Ddof::Sample));
                        Some(libm::scalbn(diff / sd, self.scale_exp - k))
                    }
                    EffectKind::Unstandardised => Some(libm::scalbn(diff, self.scale_exp)),
                    _ => None,
                })
            }
            TwoSampleH::Var => {
                let e = effect(kind, EffectKind::VarianceRatio, |k| {
                    (k == EffectKind::VarianceRatio).then_some(self.var_ratio)
                })?;
                self.need_variances()?;
                Ok(e)
            }
            TwoSampleH::Rank { .. } => {
                let (ranks, sizes) = self.pooled_ranks();
                // The ranks of A can all be finite when the NaN is in B; there are
                // no sizes for a NaN in either.
                let u2 = if sizes.is_empty() {
                    f64::NAN
                } else {
                    2.0 * u_a(&ranks, self.sa.count() as usize)
                };
                // In f64: the product can pass a 32-bit `usize` (wasm32).
                let pairs = sa.count() as f64 * sb.count() as f64;
                effect(kind, EffectKind::ProbSuperiority, |k| match k {
                    EffectKind::ProbSuperiority => Some(u2 / 2.0 / pairs),
                    EffectKind::RankBiserial => Some((u2 - pairs) / pairs),
                    _ => None,
                })
            }
            TwoSampleH::KolmogorovSmirnov => Err(StatError::Unsupported(
                "KolmogorovSmirnov has no effect size",
            )),
            TwoSampleH::AndersonDarling => {
                Err(StatError::Unsupported("AndersonDarling has no effect size"))
            }
        }
    }
}
