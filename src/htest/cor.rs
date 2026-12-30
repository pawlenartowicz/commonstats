//! Correlation tests ([`Bivariate`]). Spearman's is the Pearson fit of the
//! midranks; the rank counts and null distributions are in `rankcor`.
use crate::Sidedness;
use crate::accum::moments::{CoMoment, comoment_pairs};
use crate::dd::{two_prod, two_sum};
use crate::descriptive::need_n;
use crate::error::StatError;
use crate::htest::ci::{check_level, z_crit};
use crate::htest::perm::{Exact, Null};
use crate::htest::rankcor::{Kendall, Pairing, midranks, spearman_p, tied_pairs};
use crate::htest::rankcor_count::Score;
use crate::htest::rankcor_ties::grouped_p;
use crate::htest::result::{Ci, EffectKind, EffectSize, Method, TestResult, analytic, effect};
use crate::htest::scale::{in_range, scale_down, scale_exp};
use crate::htest::steps::{exact_sum, from_first, max_abs, sums_fit, whole_steps};
use crate::htest::tails::t_p;
use crate::math;
use crate::{htest::perm, resample::draw_permutation};
use alloc::borrow::Cow;
use alloc::vec::Vec;

/// `1 − r²` below which it is summed from the residuals: `1 − r·r` carries the
/// rounding of r, an error of about ε/(1 − r²) relative.
const NEAR_ONE: f64 = 0.1;

/// `1 − r²` up to which the pairs are a line rounded to f64: (4ε)².
const LINE: f64 = 16.0 * f64::EPSILON * f64::EPSILON;

/// `1 − r²` of the pairs of `a` and `b`, given their co-moment and its `r`; 0
/// for a perfect fit.
///
/// Near |r| = 1 it is RSS / Syy, from the residuals `e` of the line of slope
/// c2 / m2x through the first pair. Each is within a rounding of itself: the
/// differences and the product are taken with their rounding errors.
/// Regressing `e` on `a` once more removes the offset of the first pair and
/// the rounding of the slope.
fn unexplained(r: f64, c: &CoMoment, a: &[f64], b: &[f64]) -> f64 {
    let u = 1.0 - r * r;
    if u.is_nan() || u >= NEAR_ONE {
        return u;
    }
    let slope = c.c2() / c.m2x();
    let e: Vec<f64> = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| {
            let (dx, ex) = two_sum(x, -a[0]);
            let (dy, ey) = two_sum(y, -b[0]);
            let (h, l) = two_prod(slope, dx);
            ((dy - h) - l) + (ey - slope * ex)
        })
        .collect();
    let Ok(ce) = comoment_pairs(a, &e) else {
        return u;
    };
    let u = (ce.m2y() - ce.c2() * (ce.c2() / ce.m2x())) / c.m2y();
    if u <= LINE { 0.0 } else { u }
}

/// Correlation t = r·√(df/(1 − r²)) and its df = n − 2; ±∞ for a perfect fit.
fn t_of_r(c: &CoMoment, a: &[f64], b: &[f64]) -> (f64, f64) {
    let r = c.pearson();
    let df = c.count() as f64 - 2.0;
    (r * math::sqrt(df / unexplained(r, c, a, b)), df)
}

/// Correlation method of a [`Bivariate`] fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum CorMethod {
    /// Pearson product-moment correlation r.
    #[doc(alias = "pearsonr")]
    #[default]
    Pearson,
    /// Spearman's r_s: Pearson's r of the midranks ([`crate::spearman`]).
    #[doc(alias = "spearmanr")]
    Spearman,
    /// Kendall's τ_b, tested through S, the concordant minus the discordant
    /// pairs ([`crate::kendall_tau`]).
    #[doc(alias = "kendalltau")]
    Kendall,
}

/// What a method keeps beside the co-moment of its pairs.
#[derive(Debug, Clone)]
enum Kind {
    Pearson,
    Spearman { untied: bool },
    Kendall(Kendall),
}

/// The hypothesis of a [`Bivariate`] fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum BivariateH {
    /// The population correlation ρ is 0; for Spearman and Kendall, the two
    /// samples are independent. `Greater` is the alternative of a positive
    /// correlation.
    #[doc(alias = "cor.test")]
    Zero,
}

/// Paired samples, fitted once for the correlation test, the CI and the
/// correlation, by the [`CorMethod`] given.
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
///
/// // Exact p-values of the rank tests: 11 pairs without ties.
/// for (method, p) in [(CorMethod::Spearman, 0.003299262465929133), (CorMethod::Kendall, 0.005707170915504249)] {
///     let f = Bivariate::fit(&a, &b, method).unwrap();
///     let r = f.test(BivariateH::Zero, Sidedness::TwoSided, Method::Analytic).unwrap();
///     assert!((r.p_value - p).abs() < 1e-15);
/// }
/// ```
#[derive(Debug, Clone)]
pub struct Bivariate {
    // The pairs, midranks for the rank methods; kept for the permutation null
    // (shuffle `b`).
    a: Vec<f64>,
    b: Vec<f64>,
    c: CoMoment,
    kind: Kind,
}

impl Bivariate {
    /// Fit paired `a`, `b` under `method`. r comes from the same [`CoMoment`]
    /// as [`crate::pearson`]; Spearman and Kendall rank both samples first,
    /// ties at their midrank. Cost O(n) for Pearson, O(n log n) for the others.
    ///
    /// NaN in either sample propagates: r, the test, the CI and the effect
    /// sizes are NaN (omit with [`crate::nan::complete_pairs`] first). A sample
    /// without spread gives a NaN correlation and p (0/0); Kendall's S is 0
    /// then. A ±inf value gives NaN under Pearson and is the largest or
    /// smallest value under the rank methods.
    ///
    /// # Errors
    /// [`StatError::MismatchedLengths`] when `a.len() != b.len()`;
    /// [`StatError::TooFewObservations`] for fewer than 3 pairs, or fewer than
    /// 2 under Kendall, whose S has no degrees of freedom.
    pub fn fit(a: &[f64], b: &[f64], method: CorMethod) -> Result<Bivariate, StatError> {
        let pearson = method == CorMethod::Pearson;
        let (mut a, mut b) = if pearson {
            (a.to_vec(), b.to_vec())
        } else {
            (midranks(a), midranks(b))
        };
        let mut c = comoment_pairs(&a, &b)?;
        if pearson && !(in_range(c.m2x()) && in_range(c.m2y()) && c.c2().is_finite()) {
            // One power of two per axis; r and t don't depend on them.
            let (ka, kb) = (scale_exp(&[&a]), scale_exp(&[&b]));
            scale_down(&mut a, ka);
            scale_down(&mut b, kb);
            c = comoment_pairs(&a, &b)?;
        }
        // The t of Pearson and Spearman has n − 2 df.
        let needed = if method == CorMethod::Kendall { 2 } else { 3 };
        need_n(needed, c.count() as usize)?;
        let kind = match method {
            CorMethod::Pearson => Kind::Pearson,
            CorMethod::Spearman => Kind::Spearman {
                untied: tied_pairs(&a) + tied_pairs(&b) == 0,
            },
            CorMethod::Kendall => Kind::Kendall(Kendall::new(&a, &b)),
        };
        Ok(Bivariate { a, b, c, kind })
    }

    /// Test of no correlation; `df2` = `None`, p of `side`.
    ///
    /// **Pearson.** `statistic` = t = r·√(df/(1 − r²)), `df` = n − 2. For r²
    /// above 0.9 the `1 − r²` is summed from the residuals of the regression line, so t and p keep their digits
    /// up to |r| = 1 (mpmath, 1 − r² from 0.5 to 1e-28,
    /// `tests/fixtures/htest_cor_near.json`). A 1 − r² of 16ε² ≈ 8e-31 or less,
    /// a line whose values are rounded to f64, is a perfect fit: t = ±∞.
    /// Matches `scipy.stats.pearsonr` and R `cor.test(a, b, alternative = …)`
    /// (`tests/fixtures/cor.json`, `tests/fixtures/htest_sides.json`).
    ///
    /// **Spearman.** `statistic` = t = r_s·√(df/(1 − r_s²)), `df` = n − 2, on
    /// every route to p; t = ±∞ for a perfect order.
    /// - No ties, n ≤ 20: exact, a stored share of the n! orders.
    /// - No ties, n > 20: Student's t tail, half a lattice step inwards, times the
    ///   exponential of two terms from the 4th and 6th moments of r_s and of a
    ///   series fitted to exact p.
    /// - Ties in `a` or in `b`: see below.
    ///
    /// Largest error of the two-sided p without ties, against the exact p:
    ///
    /// | n | p ≥ 0.01 | p ≥ 1e-3 | p ≥ 1e-4 | p ≥ 1e-6 | p ≥ 1e-8 | p ≥ 1e-10 | plain t near p = 0.01, too small by |
    /// |---|---|---|---|---|---|---|---|
    /// | 21 | 0.02% | 0.05% | 0.07% | 0.3% | 0.6% | 2.1% | 11% |
    /// | 24 | 0.02% | 0.02% | 0.10% | 0.2% | 0.3% | 0.6% | 9% |
    ///
    /// For n = 30 to 200 it is within 1.2% of simulated tails down to 1e-10, about
    /// their sampling error. Next to a perfect order, below 1e-12, p can be hundreds
    /// of times too small. It is not below 2/n!, the p of a perfect order, which is
    /// exact.
    ///
    /// **Kendall.** `statistic` = S, the concordant minus the discordant pairs
    /// (exact below 2⁵³), `df` = `None`.
    /// - No ties, n ≤ 100: exact, within 3e-15.
    /// - No ties, n > 100: a Pearson type I curve with the variance and kurtosis
    ///   of S. At n = 101 it is within 0.01% of the exact p for p ≥ 1e-3, 0.5%
    ///   for p ≥ 1e-6 and 4% for p ≥ 1e-10; closer for larger n.
    /// - Ties in `a` or in `b`: see below.
    ///
    /// **Ties.** With a tie in either sample, p of both methods comes from the
    /// null distribution given the tie groups of both samples:
    /// - A sample with two distinct values: the rank-sum test of the other
    ///   sample, split by it ([`RankMethod::MannWhitney`](crate::RankMethod::MannWhitney)).
    /// - Exact while the count takes at most about 1e8 additions and 45 MB, up to
    ///   0.1 s. That covers every sample of up to 13 pairs. With equally common
    ///   values it covers about 30 pairs on 3 levels and 20 on 5 under Spearman,
    ///   60 and 33 under Kendall, and thousands of pairs on few levels where one
    ///   value takes up nearly all of both samples.
    /// - Otherwise a sum of Pearson type I curves over the ways the most common
    ///   values can meet, at most 30,000 of them and up to 0.1 s. One curve where
    ///   λ ≥ 40, with λ = (n − pairs with the most common value of `a`)·(the same
    ///   of `b`)/n, unless nearly all pairs lie on two values of each sample.
    ///
    /// Error of the one-sided approximate p with ties, over 1428 patterns with
    /// n = 15 to 20,000:
    ///
    /// | λ | p | median | worst, p over the true p |
    /// |---|---|---|---|
    /// | ≥ 40 | ≥ 1e-3 | 0.3% | 0.83 to 1.23 |
    /// | ≥ 40 | 1e-5 to 1e-3 | 1.1% | 0.78 to 1.33 |
    /// | < 40 | ≥ 1e-3 | 0.2% | 0.46 to 1.3 |
    /// | < 40 | 1e-5 to 1e-3 | 1.0% | 0.39 to 1.2 |
    ///
    /// The worst for λ ≥ 40 is Spearman with three equally common values in both
    /// samples and about 120 pairs; it falls to 1.12 at 380 pairs. Below 1e-5 p can
    /// be far too small: 10 times at 1e-8 and 2000 times at 1e-12. For p near
    /// 1e-5, [`Method::Permutation`] avoids the approximation.
    ///
    /// A two-sided exact p of either method is min(1, 2·smaller tail).
    ///
    /// **SciPy and R** use the plain t for Spearman and the normal for Kendall
    /// with ties, at every n, so their p differs. SciPy's Spearman p, with ties or
    /// without, is `2.0 * StudentT::new(r.df)?.sf(r.statistic.abs())` (feature
    /// `dist`, trait `ContinuousCdf`).
    ///
    /// The rank tests are checked against integer counts and mpmath, and without
    /// ties SciPy and R (`tests/fixtures/rankcor_null.json`, `tests/fixtures/htest_rankcor.json`).
    ///
    /// Under `Method::Permutation`: `a` stays, `b` is
    /// shuffled (draw `d` pairs `a[i]` with `b[π_d[i]]`), each draw's t (S under
    /// Kendall) that of the re-paired data. Checked against a per-draw replay
    /// of the published stream
    /// (`tests/fixtures/htest_perm.json`).
    ///
    /// # Errors
    /// None under [`Method::Analytic`]. Under `Permutation`:
    /// [`StatError::DomainError`] when `n_perm` is 0, and [`StatError::TooLarge`]
    /// when it is above `u32::MAX` or its draws do not fit in memory.
    pub fn test(
        &self,
        h: BivariateH,
        side: Sidedness,
        method: Method,
    ) -> Result<TestResult, StatError> {
        let BivariateH::Zero = h;
        let (stat, df) = match &self.kind {
            Kind::Kendall(k) => (k.s, f64::NAN),
            _ => t_of_r(&self.c, &self.a, &self.b),
        };
        let df_out = (!matches!(self.kind, Kind::Kendall(_))).then_some(df);
        match method {
            Method::Analytic => {
                let p = match &self.kind {
                    Kind::Pearson => t_p(stat, df, side),
                    Kind::Kendall(k) => k.p(&self.a, &self.b, side),
                    Kind::Spearman { untied: true } => spearman_p(self.c.c2(), df + 2.0, side),
                    Kind::Spearman { untied: false } => {
                        let s = 4.0 * self.c.c2();
                        grouped_p(s, &self.a, &self.b, Score::Spearman, side)
                    }
                };
                Ok(analytic(stat, df_out, None, p, side))
            }
            Method::Permutation { n_perm, seed } => {
                perm::check(n_perm, self.b.len() as u64)?;
                let draw = self.shuffle_stat(seed);
                perm::result(stat, df_out, None, side, n_perm, false, draw)
            }
        }
    }

    /// The statistic of draw `d`, `a` against the shuffled `b`, each in whole
    /// numbers of its step where it has one (midranks always do). Draw 0 gives
    /// the analytic statistic, bit for bit where they have none, and for S. t:
    /// means and sums of squares, which no shuffle changes, with the cross term
    /// of the draw's pairs.
    ///
    /// Bound on the rounding of r: `4ε·(M_a/sd_a + M_b/sd_b + 1)`, `M` the
    /// largest value of a sample; t as [`perm::t_err`]. S is a whole number.
    /// t is an increasing function of `n·Σab − Σa·Σb`.
    ///
    /// One closure for every method, with the only `draw_permutation` call: a
    /// second one keeps its error path, and with it the formatting of floats
    /// (about 20 KB on wasm32), in programs that only use Pearson.
    pub(super) fn shuffle_stat(&self, seed: u64) -> impl FnMut(u64, &mut Null) + '_ {
        let n = self.b.len();
        let mut idx = alloc::vec![0u32; n];
        let mut b = alloc::vec![0.0; n];
        let mut pairing = match self.kind {
            Kind::Kendall(_) => Some(Pairing::new(&self.a, &self.b)),
            _ => None,
        };
        let steps = |x: &[f64]| {
            let mut k = whole_steps(x.iter())?;
            from_first(&mut k);
            sums_fit(n, max_abs(&k)).then_some(k)
        };
        // Both or neither, so that draw 0 without them has the bits of the fit.
        let whole = if pairing.is_some() {
            None
        } else {
            steps(&self.a).zip(steps(&self.b))
        };
        let sums = whole.as_ref().map(|(a, b)| exact_sum(a) * exact_sum(b));
        let (x, y): (Cow<[f64]>, Cow<[f64]>) = match whole {
            Some((x, y)) => (x.into(), y.into()),
            None => ((&self.a).into(), (&self.b).into()),
        };
        let c = match sums {
            Some(_) => comoment_pairs(&x, &y).expect("two samples of one length n ≥ 3"),
            None => self.c.clone(),
        };
        let part = |x: &[f64], m2: f64| max_abs(x) / math::sqrt(m2 / n as f64);
        let eta = 4.0 * f64::EPSILON * (part(&x, c.m2x()) + part(&y, c.m2y()) + 1.0);
        move |d, null| {
            draw_permutation(n, d, seed, &mut idx).expect("buffer of length n ≤ u32::MAX");
            if let Some(pairing) = &mut pairing {
                return null.push(pairing.s(|i| idx[i] as usize), 0.0, || None);
            }
            let y = &y[..];
            for (v, &i) in b.iter_mut().zip(&idx) {
                *v = y[i as usize];
            }
            let (t, df) = t_of_r(&c.with_cross(&x, &b), &x, &b);
            null.push_ratio(t, perm::t_err(t, df, eta, NEAR_ONE), || {
                let cross = |(&a, &b): (&f64, &f64)| i128::from(a as i64) * i128::from(b as i64);
                let ab = || x.iter().zip(&b).map(cross).sum::<i128>();
                sums.map(|s| Exact::whole(n as i128 * ab() - s))
            });
        }
    }

    /// Two-sided Fisher-z confidence interval of the population correlation at
    /// coverage `level`: `tanh(atanh(r) ∓ z_{1−α/2}·se)`.
    ///
    /// Pearson: se = 1/√(n − 3). Matches
    /// `scipy.stats.pearsonr(a, b).confidence_interval(level)`; for r²
    /// above 0.9 atanh(r) comes from the same 1 − r² as the t of
    /// [`Bivariate::test`]. A perfect fit gives [1, 1] or [−1, −1].
    ///
    /// Spearman: se = √((1 + r_s²/2)/(n − 3)) (Bonett & Wright 2000,
    /// Psychometrika 65:23). Matches the documented example of R
    /// `statpsych::ci.spear`. A nominal 95% interval covers 95 to 97% for normal
    /// data and 88 to 93% for t data with 3 df at ρ = 0.9 (simulated, n = 10 to
    /// 100).
    ///
    /// # Errors
    /// [`StatError::Unsupported`] for Kendall, which has no interval here;
    /// [`StatError::ProbabilityOutOfRange`] if `level` ∉ (0, 1);
    /// [`StatError::TooFewObservations`] for fewer than 4 pairs.
    pub fn ci(&self, h: BivariateH, level: f64) -> Result<Ci, StatError> {
        let BivariateH::Zero = h;
        if let Kind::Kendall(_) = self.kind {
            return Err(StatError::Unsupported(
                "Kendall's tau has no confidence interval",
            ));
        }
        check_level(level)?;
        let n = self.c.count() as f64;
        if n < 4.0 {
            return Err(StatError::TooFewObservations {
                needed: 4,
                got: n as usize,
            });
        }
        let r = self.c.pearson();
        let u = unexplained(r, &self.c, &self.a, &self.b);
        // atanh r = ln((1 + |r|)/√(1 − r²)), which keeps its digits near 1.
        let zr = if u < NEAR_ONE {
            math::copysign(math::log((1.0 + math::fabs(r)) / math::sqrt(u)), r)
        } else {
            math::atanh(r)
        };
        let spread = match self.kind {
            Kind::Spearman { .. } => math::sqrt(1.0 + 0.5 * r * r),
            _ => 1.0,
        };
        let se = spread / math::sqrt(n - 3.0);
        let zc = z_crit(level);
        Ok(Ci {
            lower: math::tanh(zr - zc * se),
            upper: math::tanh(zr + zc * se),
            level,
        })
    }

    /// Effect size, the correlation itself. Pearson: [`EffectKind::R`] (the
    /// `Default`) = r and [`EffectKind::RSquared`] = r². Spearman:
    /// [`EffectKind::SpearmanRho`]. Kendall: [`EffectKind::KendallTauB`].
    ///
    /// # Errors
    /// [`StatError::Unsupported`] for a kind of another method, or any other.
    pub fn effect_size(&self, h: BivariateH, kind: EffectKind) -> Result<EffectSize, StatError> {
        let BivariateH::Zero = h;
        let (default, value) = match &self.kind {
            Kind::Pearson => (EffectKind::R, self.c.pearson()),
            Kind::Spearman { .. } => (EffectKind::SpearmanRho, self.c.pearson()),
            Kind::Kendall(k) => (EffectKind::KendallTauB, k.tau()),
        };
        effect(kind, default, |k| match k {
            EffectKind::RSquared if default == EffectKind::R => Some(value * value),
            k => (k == default).then_some(value),
        })
    }
}
