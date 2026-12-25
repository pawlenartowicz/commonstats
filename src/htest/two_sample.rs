//! Two-sample tests ([`TwoSample`]): t, variance-ratio F, Mann–Whitney,
//! Brunner–Munzel, Kolmogorov–Smirnov.
use crate::Sidedness;
use crate::accum::moments::{Variance, pooled_var};
use crate::descriptive::{Ddof, need_two, variance_scaled};
use crate::error::StatError;
use crate::htest::ci::{check_level, t_crit};
use crate::htest::effect::hedges_j;
use crate::htest::ks::{ks2_merged, ks2_stat, pooled2, smirnov2_sf};
use crate::htest::rank::{brunner_munzel, pooled_ranks, rank_sum_p, u_a};
use crate::htest::result::{
    Ci, EffectKind, EffectSize, Group, Method, TestResult, analytic, effect, no_scheme,
};
use crate::htest::scale::{in_range, scale_exp, square_inexact};
use crate::htest::tails::{f_cdf, f_sf, f_two_sided, t_p};
use crate::math::{self, scaled};
use crate::{htest::perm, resample::draw_permutation};
use alloc::vec::Vec;

/// Variance assumption for the two-sample t-test.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum VarAssumption {
    /// Pooled-variance Student's t (assumes equal population variances).
    Equal,
    /// Welch's t with Satterthwaite df (does not assume equal variances).
    Welch,
}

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

/// Shuffle draw `d` of the pooled positions into `idx` and mark in `in_a`, of
/// the same length, the first `na` as group A.
fn mark_a(na: usize, d: u64, seed: u64, idx: &mut [u32], in_a: &mut [bool]) {
    draw_permutation(idx.len(), d, seed, idx).expect("buffer of length n ≤ u32::MAX");
    in_a.fill(false);
    for &i in &idx[..na] {
        in_a[i as usize] = true;
    }
}

/// The hypothesis of a [`TwoSample`] fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum TwoSampleH {
    /// `mean(a) = mean(b)`; `var` picks the t statistic and its CI. `Greater`
    /// is the alternative `mean(a) > mean(b)`.
    MeanDiff {
        /// Pooled (Student) or Welch.
        var: VarAssumption,
    },
    /// `var(a) = var(b)`. `Greater` is the alternative `var(a)/var(b) > 1`.
    VarRatio,
    /// Mann–Whitney: `P(A > B) + ½·P(A = B) = ½`. `Greater` is the alternative
    /// that A tends to have larger values.
    RankSum,
    /// Brunner–Munzel: `P(A > B) + ½·P(A = B) = ½`, without assuming equal
    /// spread. `Greater` is the alternative that A tends to have larger values.
    BrunnerMunzel,
    /// Two-sample Kolmogorov–Smirnov: A and B have the same distribution.
    /// Unlike the other hypotheses, the sides follow R and SciPy: `Greater`
    /// is the alternative that the CDF of A lies above that of B (statistic
    /// `D⁺ = max(F_A − F_B)`, so A tends to have smaller values), `Less` the
    /// reverse (`D⁻ = max(F_B − F_A)`), `TwoSided` `D = max|F_A − F_B|`.
    Ks,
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
/// let h = TwoSampleH::MeanDiff { var: VarAssumption::Welch };
/// let r = f.test(h, Sidedness::TwoSided, Method::Analytic).unwrap();
/// assert!(r.p_value < 0.05);
/// let ci = f.ci(h, 0.95).unwrap();
/// assert!(ci.lower > 0.0);
/// let g = f.effect_size(h, EffectKind::GlassDelta { control: Group::B }).unwrap();
/// assert!(g.value > 0.0);
/// ```
#[derive(Debug, Clone)]
pub struct TwoSample {
    // The samples as given: ranks come from these, since scaling can underflow
    // small values into ties.
    a: Vec<f64>,
    b: Vec<f64>,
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
    /// Fit the samples `a` and `b`.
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
    /// For either sample: [`StatError::EmptyInput`] when empty,
    /// [`StatError::TooFewObservations`] for fewer than 2 values.
    pub fn fit(a: &[f64], b: &[f64]) -> Result<TwoSample, StatError> {
        need_two(a)?;
        need_two(b)?;
        let (sa, sb) = (Variance::two_pass(a), Variance::two_pass(b));
        let (a, b) = (a.to_vec(), b.to_vec());
        if in_range(sa.var(Ddof::Sample)) && in_range(sb.var(Ddof::Sample)) {
            return Ok(TwoSample {
                a,
                b,
                var_ratio: sa.var(Ddof::Sample) / sb.var(Ddof::Sample),
                sa,
                sb,
                scale_exp: 0,
                scaled: None,
            });
        }
        let mut k = scale_exp(&[&a, &b]);
        let mut down = (scaled(&a, k), scaled(&b, k));
        let (mut sa, mut sb) = (Variance::two_pass(&down.0), Variance::two_pass(&down.1));
        let (va, vb) = (
            sa.var_unchecked(Ddof::Sample),
            sb.var_unchecked(Ddof::Sample),
        );
        let mut var_ratio = va / vb;
        // The spread of a sample far below the largest value underflows in the
        // squares; then the factor is taken from the spread instead. A NaN
        // variance (NaN or ±∞ in the data) stays: every answer is NaN.
        if !(va.is_nan() || vb.is_nan()) && (va < SPREAD_UNDERFLOW || vb < SPREAD_UNDERFLOW) {
            if let Some((ks, q, at_spread)) = spread_scaled(&a, &b) {
                (k, var_ratio, down) = (ks, q, at_spread);
                (sa, sb) = (Variance::two_pass(&down.0), Variance::two_pass(&down.1));
            }
        }
        Ok(TwoSample {
            a,
            b,
            sa,
            sb,
            scale_exp: k,
            var_ratio,
            scaled: Some(down),
        })
    }

    /// Pooled midranks (a then b) and the tie-group sizes.
    fn pooled_ranks(&self) -> (Vec<f64>, Vec<u32>) {
        pooled_ranks(&self.a, &self.b)
    }

    /// Test of `h` with the p of `side`.
    ///
    /// `MeanDiff { var: Equal }`: pooled Student t, `df` = nA + nB − 2.
    /// `MeanDiff { var: Welch }`: Welch t, `df` = Welch–Satterthwaite. Matches
    /// R `t.test(a, b, var.equal = …, alternative = …)` and
    /// `scipy.stats.ttest_ind` (`tests/fixtures/ttests.json`,
    /// `tests/fixtures/htest_sides.json`).
    ///
    /// `VarRatio`: F = var(a)/var(b) (ddof 1), `df` = nA − 1, `df2` =
    /// nB − 1. `Greater` is the upper F tail and `Less` the lower,
    /// each evaluated directly; `TwoSided` is min(1, 2·min(lower, upper)),
    /// NaN when F is NaN (two constant samples), as R. Matches R
    /// `var.test(a, b, alternative = …)` (`tests/fixtures/ftest.json`,
    /// `tests/fixtures/htest_sides.json`).
    ///
    /// `RankSum`: the Mann–Whitney statistic `U` of A = (rank sum of A in the
    /// pooled sample, midranks for ties) − nA(nA + 1)/2 (counts the pairs with
    /// a > b, half a pair for each tie), `df` = `None`. `Less` is `P(U ≤ u)`,
    /// `Greater` `P(U ≥ u)`, each computed on its own, and `TwoSided`
    /// min(1, 2·min of the two).
    ///
    /// Without ties the p-value is exact at every sample size. For small samples,
    /// and for up to 6 values against almost any number, it is a ratio of integer
    /// counts, the coefficients of the Gaussian binomial (Harding 1984), rounded
    /// once. For others it is a contour integral of their generating function,
    /// within 1e-14 relative of that ratio for p down to 1e-10. Cost O(N log N)
    /// for the ranks, then O(min(nA, nB)): about 0.1 ms at 5000 against 5000 and
    /// 6 ms at 1e6 against 1e6.
    ///
    /// With ties the p-value is conditional on the pooled values: every choice of
    /// nA of them is equally likely. It is exact in two cases:
    ///
    /// - Counting is predicted to take about 50 ms and 32 MB at most, by the shift
    ///   algorithm (Streitberg & Röhmel 1986) or by numerical inversion of the
    ///   generating function. That holds for both samples up to 700 with nearly all
    ///   values distinct, and up to 5000 with 3 to 20 distinct values. The relative
    ///   error is up to 1e-13.
    /// - At most 20 values of the smaller sample are expected outside the largest
    ///   tie group, and a Fourier inversion is predicted to take less than 0.5 s.
    ///   That holds for 10 against 50 000. The absolute error is below 1e-14, for p
    ///   from 1e-10 up.
    ///
    /// Otherwise it is a double saddlepoint approximation (Robinson 1982). Its error
    /// for p from 0.001 up is mostly below 0.01%; the largest found is 9%, for 100
    /// against 15 000 with 90% of all values equal.
    ///
    /// With every value tied, `U = nA·nB/2` and p is NaN. A NaN in the data gives
    /// NaN. Matches R `wilcox.test(a, b, alternative = …, exact = TRUE)` and,
    /// without ties, `scipy.stats.mannwhitneyu(a, b, method = 'exact')`
    /// (`tests/fixtures/htest_ranksum.json`). Their defaults for large samples are
    /// the normal approximation, further from the exact p-value.
    ///
    /// `BrunnerMunzel` (Brunner & Munzel 2000): with `p̂ = P(A > B) + ½·P(A = B)`
    /// and the rank variances `S²_A`, `S²_B` of the placements (pooled midrank
    /// minus midrank within the group), the statistic is
    /// `nA·nB·(R̄_A − R̄_B)/(N·√(nA·S²_A + nB·S²_B))`, positive when A tends
    /// larger (the negative of `scipy.stats.brunnermunzel`'s), with the
    /// Welch–Satterthwaite `df` of `nA·S²_A` and `nB·S²_B`, and the p-value
    /// from the t distribution with that `df`. With completely separated
    /// samples or every value tied both rank variances are 0, and the
    /// statistic, `df`, p-value and CI are NaN (`p̂` stays defined). A NaN in
    /// the data gives NaN. Cost O(N log N). Matches `scipy.stats.brunnermunzel`
    /// and R `brunnermunzel.test(b, a, …)` (`tests/fixtures/htest_bm.json`).
    ///
    /// `Ks` (two-sample Kolmogorov–Smirnov): the statistic is D⁺, D⁻ or D (see
    /// [`TwoSampleH::Ks`] for the sides, which follow R and SciPy) over the pooled
    /// sorted values, the ECDF difference taken only at the end of each group of
    /// tied values; `df` = `None`. It is `k/(nA·nB)` for an integer `k`, rounded
    /// once.
    ///
    /// The p-value is conditional on the pooled values: under the null every
    /// choice of nA of the N pooled values as group A is equally likely, as in a
    /// permutation test. Without ties it depends on nA, nB and the statistic only,
    /// with ties also on the sizes and the order of the tie groups.
    ///
    /// The p-value is exact when its estimated cost is at most about 50 ms: at p =
    /// 0.05 and nA close to nB up to samples of about 50 000 two-sided and 33 000
    /// one-sided without ties, and of about 95 000 and 65 000 with 100 to 1000 tie
    /// groups. Without ties it is exact for `nA = nB` at any size. Up to a cost of
    /// about 0.9 s it is exact where the large-sample form would be off by more
    /// than 1%: with fewer than 5000 values in the smaller sample, with many small
    /// tie groups of mixed sizes, and for p below 1e-8.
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
    /// For other data the p-value of `Ks` is the probability that a random path
    /// passes the bound at a tie-group end, by an integral from one large group to
    /// the next (after Dimitrova, Jia & Kaishev 2026, Theorem 2.3) with binomial
    /// steps and a continuous path over the small groups, or the untied values,
    /// between; up to about 150 ms. Against the exact p-value `test` was within
    /// 0.4% in 2642 random cases without ties, up to 4 million values and p down
    /// to 1e-20, and within 1.1% in 10 299 with ties, up to 1.8 million values and
    /// p down to 1e-8. In data too large for the exact count the large-sample form
    /// is, with ties, within 4% for p down to 0.001 and 6% down to 1e-8. Without
    /// ties those data have a smaller sample below 5000 and more than about 3
    /// million values in the larger one, or p below 1e-8; for p down to 0.001 the
    /// form is within 1.3% from 300 values in the smaller sample and within 6%
    /// below that. For p below 1e-20 it can have no correct digit.
    ///
    /// For `Ks` a NaN in the data gives NaN. Cost O(N log N) for the statistic.
    /// Matches R `ks.test(a, b, alternative = …, exact = TRUE)` (R ≥ 4.3) on the
    /// exact rows, and `scipy.stats.ks_2samp(a, b, method = 'exact')` on those
    /// without ties (`tests/fixtures/htest_ks2.json`). The default of R and SciPy
    /// for large samples is a limit form, further from the exact p-value.
    ///
    /// `df2` is `None` for all but `VarRatio`.
    ///
    /// Under `Method::Permutation`, `MeanDiff`, `RankSum`, `BrunnerMunzel` and
    /// `Ks` only: the values of `a` then `b` are pooled and shuffled, the
    /// first nA after the shuffle are group A, and each draw's t is the pooled
    /// or Welch t (as `var`) of the regrouped values, or for `RankSum` the
    /// Mann–Whitney U of the pooled ranks at the group A positions (O(N) a
    /// draw). For `RankSum` the draw statistic T is U − nA·nB/2, so
    /// `perm.null` and `null_max` are on that centred scale while `statistic`
    /// stays U. For `BrunnerMunzel` each draw relabels the pooled values and
    /// recomputes the statistic itself (not centred or rescaled; the
    /// studentized permutation test of Neubert &
    /// Brunner 2007), O(N) a draw; a draw with both rank variances 0 is a
    /// failed draw (NaN). For `Ks` each draw relabels the pooled sorted values
    /// and takes the side's own statistic (O(N) a draw), so `perm.null` and
    /// `null_max` hold D⁺, D⁻ or D itself, never negated, and the count is of
    /// draws with a statistic at least the observed one. Checked against a
    /// per-draw replay of
    /// the published stream (`tests/fixtures/htest_perm.json`).
    ///
    /// # Errors
    /// None under [`Method::Analytic`]. Under `Permutation`:
    /// [`StatError::DomainError`] for `VarRatio` (a label shuffle tests equal
    /// distributions, not equal variances) and when `n_perm` is 0 or above
    /// `u32::MAX` or its draws do not fit in memory.
    pub fn test(
        &self,
        h: TwoSampleH,
        side: Sidedness,
        method: Method,
    ) -> Result<TestResult, StatError> {
        let (sa, sb) = (&self.sa, &self.sb);
        let (na, nb) = (sa.count() as f64, sb.count() as f64);
        match h {
            TwoSampleH::MeanDiff { var } => {
                let (t, df) = mean_diff_t(sa, sb, var, self.var_ratio);
                match method {
                    Method::Analytic => Ok(analytic(t, Some(df), None, t_p(t, df, side), side)),
                    Method::Permutation { n_perm, seed } => {
                        perm::check(n_perm, (self.a.len() + self.b.len()) as u64)?;
                        let stat = self.shuffle_stat(var, seed);
                        perm::result(t, Some(df), None, side, n_perm, false, stat)
                    }
                }
            }
            TwoSampleH::RankSum => {
                let (a, b) = (&self.a, &self.b);
                if a.iter().chain(b).any(|x| x.is_nan()) {
                    return self.nan_rank_result(None, side, method);
                }
                let (ranks, sizes) = self.pooled_ranks();
                let (ia, ib) = (self.a.len(), self.b.len());
                let u = u_a(&ranks, ia);
                match method {
                    Method::Analytic => Ok(analytic(
                        u,
                        None,
                        None,
                        rank_sum_p(u, ia, ib, &sizes, side),
                        side,
                    )),
                    Method::Permutation { n_perm, seed } => {
                        perm::check(n_perm, (ia + ib) as u64)?;
                        let stat = self.rank_shuffle_stat(seed);
                        perm::result(u, None, None, side, n_perm, false, stat)
                    }
                }
            }
            TwoSampleH::BrunnerMunzel => {
                let (a, b) = (&self.a, &self.b);
                if a.iter().chain(b).any(|x| x.is_nan()) {
                    return self.nan_rank_result(Some(f64::NAN), side, method);
                }
                let bm = brunner_munzel(&pooled2(a, b), &mut alloc::vec![0.0; a.len() + b.len()]);
                match method {
                    Method::Analytic => Ok(analytic(
                        bm.stat,
                        Some(bm.df),
                        None,
                        t_p(bm.stat, bm.df, side),
                        side,
                    )),
                    Method::Permutation { n_perm, seed } => {
                        perm::check(n_perm, (a.len() + b.len()) as u64)?;
                        let stat = self.bm_shuffle_stat(seed);
                        perm::result(bm.stat, Some(bm.df), None, side, n_perm, false, stat)
                    }
                }
            }
            TwoSampleH::Ks => {
                let (a, b) = (&self.a, &self.b);
                let nan = a.iter().chain(b).any(|x| x.is_nan());
                let (dmn, p) = ks2_merged(a, b, side);
                let mn = (p.m * p.n) as f64;
                let d = if nan { f64::NAN } else { dmn as f64 / mn };
                match method {
                    Method::Analytic => {
                        let pv = if nan {
                            f64::NAN
                        } else {
                            smirnov2_sf(&p, dmn, side)
                        };
                        Ok(analytic(d, None, None, pv, side))
                    }
                    Method::Permutation { n_perm, seed } => {
                        perm::check(n_perm, (a.len() + b.len()) as u64)?;
                        let stat = self.ks_shuffle_stat(side, seed);
                        // The side's own statistic is the one tested upward.
                        let mut r =
                            perm::result(d, None, None, Sidedness::Greater, n_perm, false, stat)?;
                        r.side = side;
                        Ok(r)
                    }
                }
            }
            TwoSampleH::VarRatio => {
                if method != Method::Analytic {
                    return Err(no_scheme());
                }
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
                perm::check(n_perm, (self.a.len() + self.b.len()) as u64)?;
                perm::result(nan, df, None, side, n_perm, false, |_| nan)
            }
        }
    }

    /// The t of label-shuffle draw `d`: group A is the values at the first nA
    /// shuffled positions. Each group is summed in pooled order, not shuffled
    /// order, so a draw that puts the observed values back in A, or swaps two
    /// equal-size groups, gives the observed t (or exactly −t) bit for bit and
    /// the `≥` count includes it. Draw 0 gives the analytic t bit for bit.
    pub(super) fn shuffle_stat(
        &self,
        var: VarAssumption,
        seed: u64,
    ) -> impl FnMut(u64) -> f64 + '_ {
        let (a, b) = match &self.scaled {
            Some((a, b)) => (a, b),
            None => (&self.a, &self.b),
        };
        let na = a.len();
        let n = na + b.len();
        let mut idx = alloc::vec![0u32; n];
        let mut in_a = alloc::vec![false; n];
        let mut buf = alloc::vec![0.0; n];
        move |d| {
            mark_a(na, d, seed, &mut idx, &mut in_a);
            let (mut ka, mut kb) = (0, na);
            for (&x, &is_a) in a.iter().chain(b).zip(&in_a) {
                if is_a {
                    buf[ka] = x;
                    ka += 1;
                } else {
                    buf[kb] = x;
                    kb += 1;
                }
            }
            let (sa, sb) = (
                Variance::two_pass(&buf[..na]),
                Variance::two_pass(&buf[na..]),
            );
            let q = sa.var_unchecked(Ddof::Sample) / sb.var_unchecked(Ddof::Sample);
            mean_diff_t(&sa, &sb, var, q).0
        }
    }

    /// The Mann–Whitney U − nA·nB/2 of label-shuffle draw `d`: the pooled
    /// midranks at the first nA shuffled positions, summed in a way that is
    /// exact (half-integers), so draw 0 gives the analytic U − nA·nB/2 bit for
    /// bit.
    pub(super) fn rank_shuffle_stat(&self, seed: u64) -> impl FnMut(u64) -> f64 + '_ {
        let na = self.a.len();
        let n = na + self.b.len();
        let (ranks, _) = self.pooled_ranks();
        // In f64: the products can pass a 32-bit `usize` (wasm32).
        let (fa, fb) = (na as f64, self.b.len() as f64);
        let centre = fa * (fa + 1.0) / 2.0 + fa * fb / 2.0;
        let mut idx = alloc::vec![0u32; n];
        move |d| {
            draw_permutation(n, d, seed, &mut idx).expect("buffer of length n ≤ u32::MAX");
            idx[..na].iter().map(|&i| ranks[i as usize]).sum::<f64>() - centre
        }
    }

    /// The Brunner–Munzel statistic of label-shuffle draw `d`: the pooled sorted
    /// values with the first nA shuffled positions labelled A. Draw 0 gives the
    /// analytic statistic bit for bit.
    pub(super) fn bm_shuffle_stat(&self, seed: u64) -> impl FnMut(u64) -> f64 + '_ {
        let mut p = pooled2(&self.a, &self.b);
        let na = self.a.len();
        let n = na + self.b.len();
        let mut idx = alloc::vec![0u32; n];
        let mut in_a = alloc::vec![false; n];
        let mut place = alloc::vec![0.0; n];
        move |d| {
            mark_a(na, d, seed, &mut idx, &mut in_a);
            for (lab, &k) in p.in_a.iter_mut().zip(&p.order) {
                *lab = in_a[k as usize];
            }
            brunner_munzel(&p, &mut place).stat
        }
    }

    /// D⁺, D⁻ or D (as `side`) of label-shuffle draw `d`: the pooled sorted
    /// values with the first nA shuffled positions labelled A. Draw 0 gives
    /// the analytic statistic bit for bit; NaN data gives NaN on every draw.
    pub(super) fn ks_shuffle_stat(
        &self,
        side: Sidedness,
        seed: u64,
    ) -> impl FnMut(u64) -> f64 + '_ {
        let (a, b) = (&self.a, &self.b);
        let nan = a.iter().chain(b).any(|x| x.is_nan());
        let mut p = pooled2(a, b);
        let na = a.len();
        let n = na + b.len();
        let mn = (p.m * p.n) as f64;
        let mut idx = alloc::vec![0u32; n];
        let mut in_a = alloc::vec![false; n];
        move |d| {
            if nan {
                return f64::NAN;
            }
            mark_a(na, d, seed, &mut idx, &mut in_a);
            for (lab, &k) in p.in_a.iter_mut().zip(&p.order) {
                *lab = in_a[k as usize];
            }
            ks2_stat(&p, side) as f64 / mn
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
    /// `BrunnerMunzel`: the interval of `p̂ = P(A > B) + ½·P(A = B)`,
    /// `p̂ ± t_crit(level, df)·se` with `se = √(S²_A/(nA·nB²) + S²_B/(nA²·nB))`,
    /// clipped to [0, 1]; NaN when `df` is NaN (separated or every value tied).
    /// Matches R `brunnermunzel.test(b, a)`, which does not clip, where the
    /// interval lies inside [0, 1] (`tests/fixtures/htest_bm.json`).
    ///
    /// # Errors
    /// [`StatError::ProbabilityOutOfRange`] if `level` ∉ (0, 1);
    /// [`StatError::DomainError`] for `VarRatio`, `RankSum` and `Ks`, which
    /// have no CI here.
    pub fn ci(&self, h: TwoSampleH, level: f64) -> Result<Ci, StatError> {
        let var = match h {
            TwoSampleH::BrunnerMunzel => {
                check_level(level)?;
                let (a, b) = (&self.a, &self.b);
                let bm = brunner_munzel(&pooled2(a, b), &mut alloc::vec![0.0; a.len() + b.len()]);
                if bm.df.is_nan() || a.iter().chain(b).any(|x| x.is_nan()) {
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
            TwoSampleH::MeanDiff { var } => var,
            TwoSampleH::VarRatio => {
                return Err(StatError::DomainError(
                    "VarRatio has no confidence interval",
                ));
            }
            TwoSampleH::RankSum => {
                return Err(StatError::DomainError("RankSum has no confidence interval"));
            }
            TwoSampleH::Ks => {
                return Err(StatError::DomainError("Ks has no confidence interval"));
            }
        };
        check_level(level)?;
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
    /// `MeanDiff` (either `var`): [`EffectKind::CohenD`] (the `Default`) =
    /// (mean(a) − mean(b))/sp with the pooled sd sp (ddof 1);
    /// [`EffectKind::HedgesG`] = d·J(nA + nB − 2); [`EffectKind::GlassDelta`] =
    /// (mean(a) − mean(b))/sd(control) (ddof 1, no adjustment);
    /// [`EffectKind::Unstandardised`] = mean(a) − mean(b).
    /// `VarRatio`: [`EffectKind::VarianceRatio`] (the `Default`) = var(a)/var(b).
    /// `RankSum`: [`EffectKind::ProbSuperiority`] (the `Default`) =
    /// U_A/(nA·nB) = P(A > B) + ½·P(A = B); [`EffectKind::RankBiserial`] =
    /// 2·ProbSuperiority − 1, both NaN when either sample has a NaN.
    /// `BrunnerMunzel` has the same two kinds. Match R
    /// `effectsize::p_superiority(a, b, parametric = FALSE)` and
    /// `effectsize::rank_biserial(a, b)`
    /// (`tests/fixtures/htest_ranksum.json`).
    ///
    /// Hedges' g matches R `effectsize::hedges_g(a, b, pooled_sd = TRUE)`,
    /// Glass's Δ `effectsize::glass_delta(a, b, adjust = FALSE)` (control B)
    /// (`tests/fixtures/htest_effects.json`).
    ///
    /// `Ks` has no effect size.
    ///
    /// # Errors
    /// [`StatError::DomainError`] for a kind not listed for `h`, and for `Ks`.
    pub fn effect_size(&self, h: TwoSampleH, kind: EffectKind) -> Result<EffectSize, StatError> {
        let (sa, sb) = (&self.sa, &self.sb);
        match h {
            TwoSampleH::MeanDiff { .. } => {
                let diff = sa.mean_diff(sb);
                let d = diff / math::sqrt(pooled_var(sa, sb));
                let df = (sa.count() + sb.count()) as f64 - 2.0;
                effect(kind, EffectKind::CohenD, |k| match k {
                    EffectKind::CohenD => Some(d),
                    EffectKind::HedgesG => Some(d * hedges_j(df)),
                    EffectKind::GlassDelta { control } => {
                        // The control group's sd at its own scale: at the shared
                        // one a spread far below the other group's underflows.
                        let (v, k) = variance_scaled(match control {
                            Group::A => &self.a,
                            Group::B => &self.b,
                        });
                        let sd = math::sqrt(v.var_unchecked(Ddof::Sample));
                        Some(libm::scalbn(diff / sd, self.scale_exp - k))
                    }
                    EffectKind::Unstandardised => Some(libm::scalbn(diff, self.scale_exp)),
                    _ => None,
                })
            }
            TwoSampleH::VarRatio => effect(kind, EffectKind::VarianceRatio, |k| {
                (k == EffectKind::VarianceRatio).then_some(self.var_ratio)
            }),
            TwoSampleH::RankSum | TwoSampleH::BrunnerMunzel => {
                let (ranks, sizes) = self.pooled_ranks();
                // The ranks of A can all be finite when the NaN is in B; there are
                // no sizes for a NaN in either.
                let u2 = if sizes.is_empty() {
                    f64::NAN
                } else {
                    2.0 * u_a(&ranks, self.a.len())
                };
                // In f64: the product can pass a 32-bit `usize` (wasm32).
                let pairs = self.a.len() as f64 * self.b.len() as f64;
                effect(kind, EffectKind::ProbSuperiority, |k| match k {
                    EffectKind::ProbSuperiority => Some(u2 / 2.0 / pairs),
                    EffectKind::RankBiserial => Some((u2 - pairs) / pairs),
                    _ => None,
                })
            }
            TwoSampleH::Ks => Err(StatError::DomainError("Ks has no effect size")),
        }
    }
}
