//! The one-sample and paired t-test ([`OneSample`]).
use crate::Sidedness;
use crate::accum::moments::Variance;
use crate::descriptive::{Ddof, need_two};
use crate::error::StatError;
use crate::htest::ci::{check_level, t_crit};
use crate::htest::effect::hedges_j;
use crate::htest::result::{
    Ci, EffectKind, EffectSize, Method, TestResult, analytic, check_h, effect,
};
use crate::htest::scale::{in_range, scale_down, scale_exp};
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
    Mean {
        /// The mean under the null hypothesis.
        mu0: f64,
    },
}

/// One sample, or the differences of paired samples, fitted once for the
/// one-sample t-test, the t CI of the mean and Cohen's d.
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
    // Kept for the sign-flip permutation null. Scaled by 2^-scale_exp, so
    // the data's own magnitude never overflows the sums of squares.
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
    /// # Errors
    /// [`StatError::EmptyInput`] for an empty `x`,
    /// [`StatError::TooFewObservations`] for fewer than 2 values.
    pub fn fit(x: &[f64]) -> Result<OneSample, StatError> {
        need_two(x)?;
        let s = Variance::two_pass(x);
        let x = x.to_vec();
        if in_range(s.var(Ddof::Sample)) {
            return Ok(OneSample { x, s, scale_exp: 0 });
        }
        Ok(OneSample::scaled(x, 0))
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
    pub fn fit_paired(a: &[f64], b: &[f64]) -> Result<OneSample, StatError> {
        crate::linalg::check_len(a.len(), 1, b.len())?;
        need_two(a)?;
        let x: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
        let s = Variance::two_pass(&x);
        if in_range(s.var(Ddof::Sample)) {
            return Ok(OneSample { x, s, scale_exp: 0 });
        }
        // A difference of finite values that overflows: halve every operand.
        let overflow =
            |((x, y), d): ((&f64, &f64), &f64)| d.is_infinite() && x.is_finite() && y.is_finite();
        if a.iter().zip(b).zip(&x).any(overflow) {
            let half = a.iter().zip(b).map(|(x, y)| x * 0.5 - y * 0.5).collect();
            return Ok(OneSample::scaled(half, 1));
        }
        Ok(OneSample::scaled(x, 0))
    }

    /// One-sample t-test: `statistic` = t = (mean − mu0)/(sd/√n) (sd ddof 1),
    /// `df` = n − 1, `df2` = `None`, p of `side`.
    ///
    /// Matches R `t.test(x, mu = mu0, alternative = …)` and, paired,
    /// `t.test(a, b, paired = TRUE, alternative = …)`
    /// (`tests/fixtures/ttests.json`, `tests/fixtures/htest_sides.json`).
    ///
    /// Under `Method::Permutation`: sign flips of
    /// `x − mu0` (of the differences − mu0, paired), each draw's t that of the
    /// flipped values against 0; all `2ⁿ` patterns when `n < 64` and
    /// `2ⁿ ≤ n_perm`.
    /// Matches `scipy.stats.permutation_test(permutation_type='samples')` when
    /// enumerated (`tests/fixtures/htest_perm.json`).
    ///
    /// # Errors
    /// [`StatError::DomainError`] for a NaN `mu0`. Under `Permutation`:
    /// [`StatError::DomainError`] when `n_perm` is 0 or above `u32::MAX` or its draws do not fit in memory.
    pub fn test(
        &self,
        h: OneSampleH,
        side: Sidedness,
        method: Method,
    ) -> Result<TestResult, StatError> {
        let OneSampleH::Mean { mu0 } = h;
        check_h(mu0)?;
        let t = t_one(&self.s, libm::scalbn(mu0, -self.scale_exp));
        let df = self.s.count() as f64 - 1.0;
        match method {
            Method::Analytic => Ok(analytic(t, Some(df), None, t_p(t, df, side), side)),
            Method::Permutation { n_perm, seed } => {
                let n = self.x.len();
                perm::check(n_perm, n as u64)?;
                let (b, exact) = crate::resample::sign_flip_draws(n, n_perm);
                let stat = self.flip_stat(mu0, seed, exact);
                perm::result(t, Some(df), None, side, b, exact, stat)
            }
        }
    }

    /// The t of sign-flip draw `d` of `x − mu0`, against 0. Draw 0 gives the
    /// analytic t bit for bit when `mu0 = 0`, and within rounding otherwise
    /// (`x − mu0` is formed once, the analytic t subtracts `mu0` from the
    /// mean). Flipping the centred values keeps the full flip of an
    /// enumeration exactly `−t`, so the two-sided count includes it.
    pub(super) fn flip_stat(&self, mu0: f64, seed: u64, exact: bool) -> impl FnMut(u64) -> f64 {
        let mu0 = libm::scalbn(mu0, -self.scale_exp);
        let y: Vec<f64> = self.x.iter().map(|&x| x - mu0).collect();
        let n = y.len();
        let mut signs = alloc::vec![0.0; n];
        let mut z = alloc::vec![0.0; n];
        move |d| {
            draw_sign_flips(n, d, seed, exact, &mut signs)
                .expect("buffer of length n; exact only when n < 64 and d < 2^n");
            for ((zi, &s), &yi) in z.iter_mut().zip(&signs).zip(&y) {
                *zi = s * yi;
            }
            t_one(&Variance::two_pass(&z), 0.0)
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
    /// [`StatError::ProbabilityOutOfRange`] if `level` ∉ (0, 1).
    pub fn ci(&self, h: OneSampleH, level: f64) -> Result<Ci, StatError> {
        let OneSampleH::Mean { mu0 } = h;
        check_h(mu0)?;
        check_level(level)?;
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
    ///
    /// Hedges' g matches R `effectsize::hedges_g(x, mu = mu0)` and, paired,
    /// `hedges_g(a, b, paired = TRUE)` (`tests/fixtures/htest_effects.json`).
    ///
    /// # Errors
    /// [`StatError::DomainError`] for a NaN `mu0` and for any other kind.
    pub fn effect_size(&self, h: OneSampleH, kind: EffectKind) -> Result<EffectSize, StatError> {
        let OneSampleH::Mean { mu0 } = h;
        check_h(mu0)?;
        let diff = self.s.mean_minus(libm::scalbn(mu0, -self.scale_exp), 0.0);
        let d = diff / self.s.sd(Ddof::Sample);
        let df = self.s.count() as f64 - 1.0;
        let j = hedges_j(df);
        effect(kind, EffectKind::CohenD, |k| match k {
            EffectKind::CohenD => Some(d),
            // J(1) = 0 makes g = ±0 for every finite d, so also in the limit d = ±inf.
            EffectKind::HedgesG if j == 0.0 && d.is_infinite() => Some(math::copysign(0.0, d)),
            EffectKind::HedgesG => Some(d * j),
            EffectKind::Unstandardised => Some(libm::scalbn(diff, self.scale_exp)),
            _ => None,
        })
    }
}
