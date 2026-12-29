//! The one-sample and paired t-test and Wilcoxon signed-rank test ([`OneSample`]).
use crate::Sidedness;
use crate::accum::moments::Variance;
use crate::descriptive::{Ddof, need_n, need_one};
use crate::error::StatError;
use crate::htest::ci::{check_level, t_crit};
use crate::htest::effect::hedges_g;
use crate::htest::perm::{Exact, Null};
use crate::htest::result::{
    Ci, EffectKind, EffectSize, Method, TestResult, analytic, check_h, effect,
};
use crate::htest::scale::{in_range, scale_down, scale_exp};
use crate::htest::signed_rank::SignedRanks;
use crate::htest::steps::{exact_sum, max_abs, whole_steps};
use crate::htest::tails::t_p;
use crate::math;
use crate::{htest::perm, resample::draw_sign_flips};
use alloc::vec::Vec;

/// One-sample t = (mean − mu0)/(sd/√n), sd ddof 1. Unchecked sd: the
/// sign-flip draws of `x − mu0` are not rescaled, and a huge mu0 puts their
/// spread past the streaming range while t stays exact.
fn t_one(s: &Variance, mu0: f64) -> f64 {
    let se = math::sqrt(s.var_unchecked(Ddof::Sample)) / math::sqrt(s.count() as f64);
    s.mean_minus(mu0, 0.0) / se
}

/// The hypothesis of a [`OneSample`] fit.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum OneSampleH {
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
}

/// One sample, or the differences of paired samples, fitted once for the
/// one-sample t-test, the t CI of the mean and Cohen's d, and for the Wilcoxon
/// signed-rank test and its rank-biserial correlation.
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
    /// NaN; where every value equals `mu0`, W⁺ is 0 and p NaN.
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
    /// # Errors
    /// [`StatError::DomainError`] for a NaN `mu0`;
    /// [`StatError::TooFewObservations`] for `Mean` with one value. Under `Permutation`:
    /// [`StatError::DomainError`] when `n_perm` is 0, and [`StatError::TooLarge`]
    /// when it is above `u32::MAX` or its draws do not fit in memory.
    pub fn test(
        &self,
        h: OneSampleH,
        side: Sidedness,
        method: Method,
    ) -> Result<TestResult, StatError> {
        let mu0 = match h {
            OneSampleH::Mean { mu0 } => mu0,
            OneSampleH::SignedRank { mu0 } => return self.signed_rank_test(mu0, side, method),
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
        let mut v = if pair.is_empty() { x } else { pair }.to_vec();
        v.push(mu0);
        let mut k = whole_steps(&v)?;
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
    /// [`StatError::Unsupported`] for [`OneSampleH::SignedRank`];
    /// [`StatError::ProbabilityOutOfRange`] if `level` ∉ (0, 1);
    /// [`StatError::TooFewObservations`] for one value.
    pub fn ci(&self, h: OneSampleH, level: f64) -> Result<Ci, StatError> {
        let mu0 = match h {
            OneSampleH::Mean { mu0 } => mu0,
            OneSampleH::SignedRank { .. } => {
                return Err(StatError::Unsupported("the signed-rank test has no CI"));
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
    /// [`StatError::Unsupported`] for any other kind;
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
