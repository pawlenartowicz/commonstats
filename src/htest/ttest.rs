//! t-tests and the variance-ratio F-test: [`OneSample`] and [`TwoSample`].
//! Group statistics from the Variance accumulator; p-values from beta_reg.
use crate::Sidedness;
use crate::accum::moments::{Variance, checked_variance, pooled_var};
use crate::descriptive::Ddof;
use crate::error::StatError;
use crate::htest::anova::{f_cdf, f_sf};
use crate::htest::ci::{check_level, t_crit};
use crate::htest::effect::hedges_j;
use crate::htest::result::{
    Ci, EffectKind, EffectSize, Group, Method, TestResult, analytic, effect, no_scheme,
};
use crate::math;
use crate::special::beta_reg;
use crate::special::incomplete::{beta_reg_parts, pq_from_parts};
use crate::{
    htest::perm,
    resample::{draw_permutation, draw_sign_flips},
};
use alloc::vec::Vec;

/// Variance assumption for the two-sample t-test.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VarAssumption {
    /// Pooled-variance Student's t (assumes equal population variances).
    Equal,
    /// Welch's t with Satterthwaite df (does not assume equal variances).
    Welch,
}

/// p-value of a t statistic with `df` degrees of freedom for `side`.
///
/// Two-sided: `I_x(df/2, ½)`, `x = df/(df + t²)`. One-sided: the tail beyond
/// `|t|` is `½·I_x(df/2, ½)` and the tail on the side of 0 is `½ + ½·I_y(½,
/// df/2)`, `y = t²/(df + t²)`, both from one kernel call given `x` and `y`
/// (each formed by its own division), so neither tail is `1 −` the other.
pub(crate) fn t_p(t: f64, df: f64, side: Sidedness) -> f64 {
    let t2 = t * t;
    let x = df / (df + t2);
    if side == Sidedness::TwoSided {
        return beta_reg(df / 2.0, 0.5, x);
    }
    if t.is_nan() {
        return f64::NAN;
    }
    let (i, i_c) = if t == 0.0 {
        (1.0, 0.0)
    } else if t2 == f64::INFINITY {
        (0.0, 1.0)
    } else {
        let (m, e, flipped) = beta_reg_parts(df / 2.0, 0.5, x, t2 / (df + t2));
        pq_from_parts(m, e, flipped)
    };
    let (beyond, near) = (0.5 * i, 0.5 + 0.5 * i_c);
    match (side, t > 0.0) {
        (Sidedness::Greater, true) | (Sidedness::Less, false) => beyond,
        _ => near,
    }
}

/// Welch–Satterthwaite df `(vA/nA + vB/nB)² / [(vA/nA)²/(nA−1) + (vB/nB)²/(nB−1)]`
/// and the Welch se `√(vA/nA + vB/nB)`.
fn welch(sa: &Variance, sb: &Variance) -> (f64, f64) {
    let (na, nb) = (sa.count() as f64, sb.count() as f64);
    let (va, vb) = (sa.var(Ddof::Sample), sb.var(Ddof::Sample));
    let se_term = va / na + vb / nb;
    let a_term = va / na;
    let b_term = vb / nb;
    let df =
        (se_term * se_term) / ((a_term * a_term) / (na - 1.0) + (b_term * b_term) / (nb - 1.0));
    (df, math::sqrt(se_term))
}

/// One-sample t = (mean − mu0)/(sd/√n), sd ddof 1.
fn t_one(s: &Variance, mu0: f64) -> f64 {
    let se = s.sd(Ddof::Sample) / math::sqrt(s.count() as f64);
    (s.mean() - mu0) / se
}

/// Two-sample t of `mean(a) − mean(b)` and its df: pooled Student or Welch.
fn mean_diff_t(sa: &Variance, sb: &Variance, var: VarAssumption) -> (f64, f64) {
    let (na, nb) = (sa.count() as f64, sb.count() as f64);
    match var {
        VarAssumption::Equal => {
            let se = math::sqrt(pooled_var(sa, sb) * (1.0 / na + 1.0 / nb));
            ((sa.mean() - sb.mean()) / se, na + nb - 2.0)
        }
        VarAssumption::Welch => {
            let (df, se) = welch(sa, sb);
            ((sa.mean() - sb.mean()) / se, df)
        }
    }
}

/// The hypothesis of a [`OneSample`] fit.
#[derive(Debug, Clone, Copy, PartialEq)]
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
    // Kept for the sign-flip permutation null.
    x: Vec<f64>,
    s: Variance,
}

impl OneSample {
    /// Fit the observations `x` (NaN dropped).
    ///
    /// # Errors
    /// [`StatError::EmptyInput`] for an empty `x`, [`StatError::AllNaN`] when
    /// every value is NaN, [`StatError::TooFewObservations`] for fewer than 2
    /// finite values.
    pub fn fit(x: &[f64]) -> Result<OneSample, StatError> {
        let (x, s) = checked_variance(x)?;
        Ok(OneSample { x, s })
    }

    /// Fit the differences `a[i] − b[i]` of paired samples, a pair with a NaN
    /// in either value dropped. The tests, CI and effect sizes are those of
    /// [`OneSample::fit`] on the differences (Cohen's d is then d_z).
    ///
    /// # Errors
    /// [`StatError::MismatchedLengths`] when `a.len() != b.len()`; otherwise
    /// as [`OneSample::fit`] on the differences.
    pub fn fit_paired(a: &[f64], b: &[f64]) -> Result<OneSample, StatError> {
        if a.len() != b.len() {
            return Err(StatError::MismatchedLengths {
                a: a.len(),
                b: b.len(),
            });
        }
        let diff: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
        OneSample::fit(&diff)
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
    /// `2ⁿ ≤ n_perm`. With `mu0 = 0` this is neurostats's one-sample test.
    /// Matches `scipy.stats.permutation_test(permutation_type='samples')` when
    /// enumerated (`tests/fixtures/htest_perm.json`).
    ///
    /// # Errors
    /// None under [`Method::Analytic`]. Under `Permutation`:
    /// [`StatError::DomainError`] when `n_perm` is 0 or above `u32::MAX` or its draws do not fit in memory.
    pub fn test(
        &self,
        h: OneSampleH,
        side: Sidedness,
        method: Method,
    ) -> Result<TestResult, StatError> {
        let OneSampleH::Mean { mu0 } = h;
        let t = t_one(&self.s, mu0);
        let df = self.s.count() as f64 - 1.0;
        match method {
            Method::Analytic => Ok(analytic(t, df, None, t_p(t, df, side), side)),
            Method::Permutation { n_perm, seed } => {
                let n = self.x.len();
                perm::check(n_perm, n as u64)?;
                let (b, exact) = crate::resample::sign_flip_draws(n, n_perm);
                let stat = self.flip_stat(mu0, seed, exact);
                perm::result(t, df, None, side, b, exact, stat)
            }
        }
    }

    /// The t of sign-flip draw `d` of `x − mu0`, against 0. Draw 0 gives the
    /// analytic t bit for bit when `mu0 = 0`, and within rounding otherwise
    /// (`x − mu0` is formed once, the analytic t subtracts `mu0` from the
    /// mean). Flipping the centred values keeps the full flip of an
    /// enumeration exactly `−t`, so the two-sided count includes it.
    pub(super) fn flip_stat(&self, mu0: f64, seed: u64, exact: bool) -> impl FnMut(u64) -> f64 {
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
    /// [`StatError::ProbabilityOutOfRange`] if `level` ∉ (0, 1).
    pub fn ci(&self, h: OneSampleH, level: f64) -> Result<Ci, StatError> {
        let OneSampleH::Mean { .. } = h;
        check_level(level)?;
        let n = self.s.count() as f64;
        let se = self.s.sd(Ddof::Sample) / math::sqrt(n);
        let t = t_crit(level, n - 1.0);
        Ok(Ci {
            lower: self.s.mean() - t * se,
            upper: self.s.mean() + t * se,
            level,
        })
    }

    /// Effect size of `h`: [`EffectKind::CohenD`] (the `Default`) =
    /// (mean − mu0)/sd, sd ddof 1; [`EffectKind::HedgesG`] = d·J(n − 1);
    /// [`EffectKind::Unstandardised`] = mean − mu0.
    ///
    /// Hedges' g matches R `effectsize::hedges_g(x, mu = mu0)` and, paired,
    /// `hedges_g(a, b, paired = TRUE)` (`tests/fixtures/htest_effects.json`).
    ///
    /// # Errors
    /// [`StatError::DomainError`] for any other kind.
    pub fn effect_size(&self, h: OneSampleH, kind: EffectKind) -> Result<EffectSize, StatError> {
        let OneSampleH::Mean { mu0 } = h;
        let diff = self.s.mean() - mu0;
        let d = diff / self.s.sd(Ddof::Sample);
        let df = self.s.count() as f64 - 1.0;
        effect(kind, EffectKind::CohenD, |k| match k {
            EffectKind::CohenD => Some(d),
            EffectKind::HedgesG => Some(d * hedges_j(df)),
            EffectKind::Unstandardised => Some(diff),
            _ => None,
        })
    }
}

/// The hypothesis of a [`TwoSample`] fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TwoSampleH {
    /// `mean(a) = mean(b)`; `var` picks the t statistic and its CI. `Greater`
    /// is the alternative `mean(a) > mean(b)`.
    MeanDiff {
        /// Pooled (Student) or Welch.
        var: VarAssumption,
    },
    /// `var(a) = var(b)`. `Greater` is the alternative `var(a)/var(b) > 1`.
    VarRatio,
}

/// Two independent samples, fitted once for the two-sample t-tests, the
/// variance-ratio F-test, their CIs and effect sizes.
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
    // Kept for the label-shuffle permutation null.
    a: Vec<f64>,
    b: Vec<f64>,
    sa: Variance,
    sb: Variance,
}

impl TwoSample {
    /// Fit the samples `a` and `b` (NaN dropped in each).
    ///
    /// # Errors
    /// For either sample: [`StatError::EmptyInput`] when empty,
    /// [`StatError::AllNaN`] when all NaN, [`StatError::TooFewObservations`]
    /// for fewer than 2 finite values.
    pub fn fit(a: &[f64], b: &[f64]) -> Result<TwoSample, StatError> {
        let (a, sa) = checked_variance(a)?;
        let (b, sb) = checked_variance(b)?;
        Ok(TwoSample { a, b, sa, sb })
    }

    /// Test of `h` with the p of `side`.
    ///
    /// `MeanDiff { var: Equal }`: pooled Student t, `df` = nA + nB − 2.
    /// `MeanDiff { var: Welch }`: Welch t, `df` = Welch–Satterthwaite. Matches
    /// R `t.test(a, b, var.equal = …, alternative = …)` and
    /// `scipy.stats.ttest_ind` (`tests/fixtures/ttests.json`,
    /// `tests/fixtures/htest_sides.json`).
    ///
    /// `VarRatio`: F = var(a)/var(b) (ddof 1), `df` = d1 = nA − 1 (d2 = nB − 1
    /// is not reported). `Greater` is the upper F tail and `Less` the lower,
    /// each evaluated directly; `TwoSided` is min(1, 2·min(lower, upper)),
    /// NaN when F is NaN (two constant samples), as R. Matches R
    /// `var.test(a, b, alternative = …)` (`tests/fixtures/ftest.json`,
    /// `tests/fixtures/htest_sides.json`).
    ///
    /// `df2` is `None` for both.
    ///
    /// Under `Method::Permutation`, `MeanDiff` only: the
    /// values of `a` then `b` are pooled and shuffled, the first nA after the
    /// shuffle are group A, and each draw's t is the pooled or Welch t (as
    /// `var`) of the regrouped values. Checked against a per-draw replay of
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
                let (t, df) = mean_diff_t(sa, sb, var);
                match method {
                    Method::Analytic => Ok(analytic(t, df, None, t_p(t, df, side), side)),
                    Method::Permutation { n_perm, seed } => {
                        perm::check(n_perm, (self.a.len() + self.b.len()) as u64)?;
                        let stat = self.shuffle_stat(var, seed);
                        perm::result(t, df, None, side, n_perm, false, stat)
                    }
                }
            }
            TwoSampleH::VarRatio => {
                if method != Method::Analytic {
                    return Err(no_scheme());
                }
                let (d1, d2) = (na - 1.0, nb - 1.0);
                let f = sa.var(Ddof::Sample) / sb.var(Ddof::Sample);
                let p = match side {
                    Sidedness::Greater => f_sf(f, d1, d2),
                    Sidedness::Less => f_cdf(f, d1, d2),
                    Sidedness::TwoSided => {
                        // `f64::min` drops a NaN, so a NaN tail (F = 0/0 for two
                        // constant samples) is passed on explicitly, as R does.
                        let (lo, hi) = (f_cdf(f, d1, d2), f_sf(f, d1, d2));
                        if lo.is_nan() || hi.is_nan() {
                            f64::NAN
                        } else {
                            (2.0 * lo.min(hi)).min(1.0)
                        }
                    }
                };
                Ok(analytic(f, d1, None, p, side))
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
        let na = self.a.len();
        let n = na + self.b.len();
        let mut idx = alloc::vec![0u32; n];
        let mut in_a = alloc::vec![false; n];
        let mut buf = alloc::vec![0.0; n];
        move |d| {
            draw_permutation(n, d, seed, &mut idx).expect("buffer of length n ≤ u32::MAX");
            in_a.fill(false);
            for &i in &idx[..na] {
                in_a[i as usize] = true;
            }
            let (mut ka, mut kb) = (0, na);
            for (&x, &is_a) in self.a.iter().chain(&self.b).zip(&in_a) {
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
            mean_diff_t(&sa, &sb, var).0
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
    /// # Errors
    /// [`StatError::ProbabilityOutOfRange`] if `level` ∉ (0, 1);
    /// [`StatError::DomainError`] for `VarRatio`, which has no CI here.
    pub fn ci(&self, h: TwoSampleH, level: f64) -> Result<Ci, StatError> {
        let TwoSampleH::MeanDiff { var } = h else {
            return Err(StatError::DomainError(
                "VarRatio has no confidence interval",
            ));
        };
        check_level(level)?;
        let (sa, sb) = (&self.sa, &self.sb);
        let (na, nb) = (sa.count() as f64, sb.count() as f64);
        let (se, df) = match var {
            VarAssumption::Equal => (
                math::sqrt(pooled_var(sa, sb) * (1.0 / na + 1.0 / nb)),
                na + nb - 2.0,
            ),
            VarAssumption::Welch => {
                let (df, se) = welch(sa, sb);
                (se, df)
            }
        };
        let t = t_crit(level, df);
        let d = sa.mean() - sb.mean();
        Ok(Ci {
            lower: d - t * se,
            upper: d + t * se,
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
    ///
    /// Hedges' g matches R `effectsize::hedges_g(a, b, pooled_sd = TRUE)`,
    /// Glass's Δ `effectsize::glass_delta(a, b, adjust = FALSE)` (control B)
    /// (`tests/fixtures/htest_effects.json`).
    ///
    /// # Errors
    /// [`StatError::DomainError`] for a kind not listed for `h`.
    pub fn effect_size(&self, h: TwoSampleH, kind: EffectKind) -> Result<EffectSize, StatError> {
        let (sa, sb) = (&self.sa, &self.sb);
        match h {
            TwoSampleH::MeanDiff { .. } => {
                let diff = sa.mean() - sb.mean();
                let d = diff / math::sqrt(pooled_var(sa, sb));
                let df = (sa.count() + sb.count()) as f64 - 2.0;
                effect(kind, EffectKind::CohenD, |k| match k {
                    EffectKind::CohenD => Some(d),
                    EffectKind::HedgesG => Some(d * hedges_j(df)),
                    EffectKind::GlassDelta { control } => Some(
                        diff / match control {
                            Group::A => sa.sd(Ddof::Sample),
                            Group::B => sb.sd(Ddof::Sample),
                        },
                    ),
                    EffectKind::Unstandardised => Some(diff),
                    _ => None,
                })
            }
            TwoSampleH::VarRatio => effect(kind, EffectKind::VarianceRatio, |k| {
                (k == EffectKind::VarianceRatio)
                    .then(|| sa.var(Ddof::Sample) / sb.var(Ddof::Sample))
            }),
        }
    }
}
