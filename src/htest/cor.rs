//! Correlation test ([`Bivariate`]). Pearson only; Spearman/Kendall would need
//! rank machinery (not yet implemented).
use crate::Sidedness;
use crate::accum::moments::{CoMoment, comoment_pairs};
use crate::error::StatError;
use crate::htest::ci::{check_level, z_crit};
use crate::htest::result::{Ci, EffectKind, EffectSize, Method, TestResult, analytic, effect};
use crate::htest::ttest::t_p;
use crate::math;
use crate::{accum::Accumulator, htest::perm, resample::draw_permutation};
use alloc::vec::Vec;

/// Correlation t = r·√(df/(1 − r²)) and its df = n − 2. |r| = 1, or |r|
/// rounded just past 1, is a perfect fit: t = ±∞.
fn t_of_r(c: &CoMoment) -> (f64, f64) {
    let r = c.pearson();
    let df = c.count() as f64 - 2.0;
    let t = if math::fabs(r) >= 1.0 {
        math::copysign(f64::INFINITY, r)
    } else {
        r * math::sqrt(df / (1.0 - r * r))
    };
    (t, df)
}

/// Correlation method. Only Pearson is implemented.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CorMethod {
    /// Pearson product-moment correlation.
    Pearson,
}

/// The hypothesis of a [`Bivariate`] fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BivariateH {
    /// The population correlation ρ is 0. `Greater` is the alternative ρ > 0.
    Zero,
}

/// Paired samples, fitted once for the correlation test, the Fisher-z CI of
/// ρ and r.
///
/// ```
/// use commonstats::{Bivariate, BivariateH, CorMethod, EffectKind, Method, Sidedness};
/// let a = [10., 8., 13., 9., 11., 14., 6., 4., 12., 7., 5.];
/// let b = [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68];
/// let f = Bivariate::fit(&a, &b, CorMethod::Pearson).unwrap();
/// let r = f.test(BivariateH::Zero, Sidedness::Greater, Method::Analytic).unwrap();
/// assert!(r.p_value < 0.01);
/// let e = f.effect_size(BivariateH::Zero, EffectKind::Default).unwrap();
/// assert!((e.value - commonstats::pearson(&a, &b).unwrap()).abs() == 0.0);
/// ```
#[derive(Debug, Clone)]
pub struct Bivariate {
    // The complete pairs; kept for the permutation null (shuffle `b`).
    a: Vec<f64>,
    b: Vec<f64>,
    c: CoMoment,
}

impl Bivariate {
    /// Fit paired `a`, `b` under `method`, a pair with a NaN in either value
    /// dropped. r comes from the same [`CoMoment`] as [`crate::pearson`].
    ///
    /// # Errors
    /// [`StatError::MismatchedLengths`] when `a.len() != b.len()`;
    /// [`StatError::TooFewObservations`] for fewer than 3 complete pairs.
    pub fn fit(a: &[f64], b: &[f64], method: CorMethod) -> Result<Bivariate, StatError> {
        let CorMethod::Pearson = method;
        if a.len() != b.len() {
            return Err(StatError::MismatchedLengths {
                a: a.len(),
                b: b.len(),
            });
        }
        let (a, b): (Vec<f64>, Vec<f64>) = a
            .iter()
            .zip(b)
            .filter(|(x, y)| !x.is_nan() && !y.is_nan())
            .map(|(&x, &y)| (x, y))
            .unzip();
        let c = comoment_pairs(&a, &b)?;
        if c.count() < 3 {
            return Err(StatError::TooFewObservations {
                needed: 3,
                got: c.count() as usize,
            });
        }
        Ok(Bivariate { a, b, c })
    }

    /// Correlation t-test: `statistic` = t = r·√(df/(1 − r²)), `df` = n − 2,
    /// `df2` = `None`, p of `side`.
    ///
    /// Matches `scipy.stats.pearsonr` and R `cor.test(a, b, alternative = …)`
    /// (`tests/fixtures/cor.json`, `tests/fixtures/htest_sides.json`).
    ///
    /// Under `Method::Permutation`: `a` stays, `b` is
    /// shuffled (draw `d` pairs `a[i]` with `b[π_d[i]]`), each draw's t that of
    /// the re-paired data. neurostats's test of a regressor without confounds
    /// is this test with `a` the brain data and `b` the regressor. Checked
    /// against a per-draw replay of the published stream
    /// (`tests/fixtures/htest_perm.json`).
    ///
    /// # Errors
    /// None under [`Method::Analytic`]. Under `Permutation`:
    /// [`StatError::DomainError`] when `n_perm` is 0 or above `u32::MAX` or its draws do not fit in memory.
    pub fn test(
        &self,
        h: BivariateH,
        side: Sidedness,
        method: Method,
    ) -> Result<TestResult, StatError> {
        let BivariateH::Zero = h;
        let (t, df) = t_of_r(&self.c);
        match method {
            Method::Analytic => Ok(analytic(t, df, None, t_p(t, df, side), side)),
            Method::Permutation { n_perm, seed } => {
                perm::check(n_perm, self.b.len() as u64)?;
                let stat = self.shuffle_stat(seed);
                perm::result(t, df, None, side, n_perm, false, stat)
            }
        }
    }

    /// The t of draw `d`, `a` against the shuffled `b`, folded in the order of
    /// `a` as the fit folds it, so draw 0 gives the analytic t bit for bit.
    pub(super) fn shuffle_stat(&self, seed: u64) -> impl FnMut(u64) -> f64 + '_ {
        let n = self.b.len();
        let mut idx = alloc::vec![0u32; n];
        move |d| {
            draw_permutation(n, d, seed, &mut idx).expect("buffer of length n ≤ u32::MAX");
            let mut c = CoMoment::empty();
            for (&x, &i) in self.a.iter().zip(&idx) {
                c.update((x, self.b[i as usize]));
            }
            t_of_r(&c).0
        }
    }

    /// Two-sided Fisher-z confidence interval of ρ at coverage `level`:
    /// `tanh(atanh(r) ∓ z_{1−α/2}/√(n − 3))`.
    ///
    /// Matches `scipy.stats.pearsonr(a, b).confidence_interval(level)`.
    ///
    /// # Errors
    /// [`StatError::ProbabilityOutOfRange`] if `level` ∉ (0, 1);
    /// [`StatError::TooFewObservations`] for fewer than 4 complete pairs.
    pub fn ci(&self, h: BivariateH, level: f64) -> Result<Ci, StatError> {
        let BivariateH::Zero = h;
        check_level(level)?;
        let n = self.c.count() as f64;
        if n < 4.0 {
            return Err(StatError::TooFewObservations {
                needed: 4,
                got: n as usize,
            });
        }
        let zr = math::atanh(self.c.pearson());
        let se = 1.0 / math::sqrt(n - 3.0);
        let zc = z_crit(level);
        Ok(Ci {
            lower: math::tanh(zr - zc * se),
            upper: math::tanh(zr + zc * se),
            level,
        })
    }

    /// Effect size: [`EffectKind::R`] (the `Default`) = Pearson's r;
    /// [`EffectKind::RSquared`] = r².
    ///
    /// # Errors
    /// [`StatError::DomainError`] for any other kind.
    pub fn effect_size(&self, h: BivariateH, kind: EffectKind) -> Result<EffectSize, StatError> {
        let BivariateH::Zero = h;
        let r = self.c.pearson();
        effect(kind, EffectKind::R, |k| match k {
            EffectKind::R => Some(r),
            EffectKind::RSquared => Some(r * r),
            _ => None,
        })
    }
}
