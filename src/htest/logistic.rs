//! Logistic regression of 0/1 data ([`Logistic`]) and the score test of one
//! added column.
//!
//! References: McCullagh & Nelder (1989), Generalized Linear Models, 2nd ed.,
//! §2.5 (iteratively reweighted least squares); Rao (1948), Large sample tests
//! of statistical hypotheses concerning several parameters with applications
//! to problems of estimation, Proc. Camb. Phil. Soc. 44:50 (score test).
use crate::Sidedness;
use crate::error::StatError;
use crate::htest::result::{Method, TestResult, analytic, no_scheme};
use crate::htest::scale::{scale_down, scale_exp};
use crate::htest::tails::normal_p;
use crate::linalg::{RANK_TOL, check_len, cholesky, dot, norm2, qr, solve_lower, solve_lower_t};
use crate::math;
use alloc::vec::Vec;

/// The hypothesis of a [`Logistic`] fit.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum LogisticH<'a> {
    /// The coefficient of this extra column (length `n`), added to the columns
    /// of `x`, is 0. `Greater` is the alternative that it is above 0.
    Added(&'a [f64]),
}

/// A logistic regression `P(y = 1) = 1 / (1 + e^{−x b})` by maximum
/// likelihood, fitted once for the score test of any number of added columns,
/// each tested on its own. The caller includes the intercept column; none is
/// added.
///
/// ```
/// use commonstats::{Logistic, LogisticH, Method, Sidedness};
/// // Columns: intercept, age (column-major, n = 8).
/// let x = [
///     1., 1., 1., 1., 1., 1., 1., 1.,
///     30., 41., 35., 52., 47., 38., 29., 44.,
/// ];
/// let y = [0., 1., 0., 0., 1., 1., 0., 1.];
/// let fit = Logistic::fit(&x, 8, 2, &y).unwrap();
/// assert!(!fit.separated() && fit.coef()[1] > 0.0);
/// // Does dose add to age?
/// let dose = [0., 3., 1., 0., 2., 3., 1., 2.];
/// let r = fit.test(LogisticH::Added(&dose), Sidedness::Greater, Method::Analytic).unwrap();
/// assert!(r.statistic > 1.5 && r.p_value < 0.05);
/// ```
#[derive(Debug, Clone)]
pub struct Logistic {
    coef: Vec<f64>,
    mu: Vec<f64>,
    separated: bool,
    // The weights `μ(1 − μ)` and residuals `y − μ`, length n, taken from the
    // linear predictor: `mu` has lost `1 − μ` where it rounds to 1. Empty for a
    // NaN fit.
    w: Vec<f64>,
    r: Vec<f64>,
    // Orthonormal basis Q of the columns of `x`, n × p column-major; empty for
    // a NaN fit.
    q: Vec<f64>,
    // `weighted_factor(q, w)` for the score tests. Its error is theirs, not that
    // of the fit.
    factor: Result<Vec<f64>, StatError>,
}

/// Steps allowed before the convergence rule holds. Separated data moves the
/// linear predictor by about 1 per step without end, so its deviance needs up
/// to about 80 steps to settle.
const MAX_STEPS: usize = 100;

/// `μ = 1 / (1 + e^{−η})`.
fn probabilities(eta: &[f64]) -> Vec<f64> {
    eta.iter().map(|&t| 1.0 / (1.0 + math::exp(-t))).collect()
}

/// The diagonal `μ(1 − μ)` of the weight matrix `W` and the residuals `y − μ`.
///
/// With `s = e^{−|η|}` the probability of the class that `η` favours is
/// `1/(1 + s)` and that of the other `s/(1 + s)`. From `μ`, `1 − μ` would be 0
/// from η ≈ 37 up, while the same row under the coding `1 − y` keeps its digits.
fn weights(eta: &[f64], y: &[f64]) -> (Vec<f64>, Vec<f64>) {
    eta.iter()
        .zip(y)
        .map(|(&t, &y)| {
            let s = math::exp(-math::fabs(t));
            let d = 1.0 + s;
            let miss = if (t > 0.0) == (y == 1.0) {
                s / d
            } else {
                1.0 / d
            };
            (s / (d * d), if y == 1.0 { miss } else { -miss })
        })
        .unzip()
}

/// `−2 ln L = 2 Σ ln(1 + e^t)`, `t = −η` where `y = 1` and `t = η` where
/// `y = 0`, with `ln(1 + e^t) = max(t, 0) + ln(1 + e^{−|t|})`, which does not
/// overflow.
fn deviance(eta: &[f64], y: &[f64]) -> f64 {
    let half: f64 = eta
        .iter()
        .zip(y)
        .map(|(&e, &y)| {
            let t = if y == 1.0 { -e } else { e };
            t.max(0.0) + libm::log1p(math::exp(-math::fabs(t)))
        })
        .sum();
    2.0 * half
}

/// The Cholesky factor of `Q'WQ`, `q` `n × p` column-major and `w` the diagonal
/// of `W`.
fn weighted_factor(q: &[f64], w: &[f64]) -> Result<Vec<f64>, StatError> {
    let n = w.len();
    let p = q.len() / n;
    let mut a = alloc::vec![0.0; p * p];
    // `cholesky` reads the lower triangle only.
    for (j, qj) in q.chunks_exact(n).enumerate() {
        let wq: Vec<f64> = qj.iter().zip(w).map(|(q, w)| q * w).collect();
        for (i, qi) in q.chunks_exact(n).enumerate().skip(j) {
            a[i + j * p] = dot(qi, &wq);
        }
    }
    cholesky(&mut a, p)?;
    Ok(a)
}

/// `Q g` with `(Q'WQ) g = Q't`, `factor` from [`weighted_factor`]: the fitted
/// values of the weighted least squares of `W⁻¹t` on the columns of `q`.
fn weighted_fit(q: &[f64], factor: &[f64], t: &[f64]) -> Result<Vec<f64>, StatError> {
    let n = t.len();
    let mut g: Vec<f64> = q.chunks_exact(n).map(|qj| dot(qj, t)).collect();
    let p = g.len();
    solve_lower(factor, p, &mut g)?;
    solve_lower_t(factor, p, &mut g)?;
    let mut out = alloc::vec![0.0; n];
    for (qj, gj) in q.chunks_exact(n).zip(&g) {
        for (o, q) in out.iter_mut().zip(qj) {
            *o += q * gj;
        }
    }
    Ok(out)
}

/// One step of iteratively reweighted least squares from the linear predictor
/// `eta` in the span of `q`: `Q'WQ g = Q'(y − μ)`, new `η + Qg`. Solving for
/// the change, not for the new `η`, leaves the error of the solve in
/// proportion to the change, which goes to 0.
fn step(q: &[f64], eta: &[f64], y: &[f64]) -> Result<Vec<f64>, StatError> {
    let (w, r) = weights(eta, y);
    let d = weighted_fit(q, &weighted_factor(q, &w)?, &r)?;
    Ok(eta.iter().zip(&d).map(|(e, d)| e + d).collect())
}

impl Logistic {
    /// Coefficients `b` on the log-odds scale, one per column of `x`. On a
    /// separated fit some have no finite maximum-likelihood value, and hold
    /// where the iteration stopped.
    pub fn coef(&self) -> &[f64] {
        &self.coef
    }

    /// Fitted probabilities `P(y_i = 1)`, length `n`. A row far on the side of
    /// 1 of a separated fit rounds to exactly 1 (from log-odds of about 37 up);
    /// one far on the side of 0 keeps its small value. The score test does not
    /// use `mu`, so its z does not depend on which class is coded 1.
    pub fn mu(&self) -> &[f64] {
        &self.mu
    }

    /// Whether a combination of the columns of `x` splits the 0s from the 1s,
    /// fully or on some rows, so that the likelihood has no finite maximum:
    /// the last step still moved the linear predictor of a row by more than
    /// 0.1.
    pub fn separated(&self) -> bool {
        self.separated
    }

    /// Fit the 0/1 data `y` on the columns of `x` by maximum likelihood.
    ///
    /// `x`: `n × p` column-major, the intercept column included by the caller.
    /// `y`: length `n`, each entry 0 or 1. Iteratively reweighted least squares
    /// from `b = 0` on an orthonormal basis of the columns of `x`, a step that
    /// raises the deviance halved until it does not, stopped by the rule of
    /// R's `glm.fit` (relative change of the deviance below 1e-8), then one
    /// more step, which takes the error the rule leaves in the score z from
    /// about 1e-7 to rounding. `coef` and `mu` match R
    /// `glm(y ~ 0 + x, family = binomial)` run to convergence
    /// (`tests/fixtures/htest_logistic.json`). On skewed columns, where full
    /// steps can diverge, they match the maximum in mpmath
    /// (`tests/fixtures/htest_logistic_skewed.json`). Separated data is not an
    /// error: see [`Logistic::separated`].
    ///
    /// A NaN in `x` or `y` makes `coef` and `mu` NaN, `separated` false and the
    /// later tests NaN. For R's listwise drop, pass the data through
    /// [`nan::complete_rows`](crate::nan::complete_rows) first.
    ///
    /// # Errors
    /// [`StatError::MismatchedLengths`] if `x.len() != n·p` or
    /// `y.len() != n`; [`StatError::TooFewObservations`] when `n ≤ p`;
    /// [`StatError::DomainError`] if `n·p` overflows `usize`, for ±∞ in `x`,
    /// when a column of `x` has a norm of 2¹⁰²¹ (≈ 2.2e307) or more, or for a
    /// `y` other than 0, 1 or NaN;
    /// [`StatError::RankDeficient`]` { column }` for the first column that is
    /// a linear combination of the earlier ones, by the rule of
    /// [`qr`](crate::linalg::qr); [`StatError::NoConvergence`] when the rule
    /// does not hold within 100 steps; [`StatError::NotPositiveDefinite`] when
    /// the weighted normal equations have no Cholesky factor, on some
    /// data, mostly separated, with entries thousands of times larger than the
    /// others.
    pub fn fit(x: &[f64], n: usize, p: usize, y: &[f64]) -> Result<Logistic, StatError> {
        check_len(n, p, x.len())?;
        check_len(n, 1, y.len())?;
        if n <= p {
            return Err(StatError::TooFewObservations {
                needed: p + 1,
                got: n,
            });
        }
        if x.iter().any(|v| v.is_infinite()) {
            return Err(StatError::DomainError("logistic: x has ±∞"));
        }
        if y.iter().any(|&v| !(v == 0.0 || v == 1.0 || v.is_nan())) {
            return Err(StatError::DomainError("logistic: y must be 0 or 1"));
        }
        if x.iter().chain(y).any(|v| v.is_nan()) {
            return Ok(Logistic {
                coef: alloc::vec![f64::NAN; p],
                mu: alloc::vec![f64::NAN; n],
                separated: false,
                w: Vec::new(),
                r: Vec::new(),
                q: Vec::new(),
                factor: Ok(Vec::new()),
            });
        }
        let f = qr(x, n, p)?;
        let mut q = alloc::vec![0.0; n * p];
        for (k, col) in q.chunks_exact_mut(n).enumerate() {
            col[k] = 1.0;
            f.apply_q(col)?;
        }
        let mut eta = alloc::vec![0.0; n]; // b = 0
        let mut dev = deviance(&eta, y);
        let mut settled = false;
        for _ in 0..MAX_STEPS {
            let (from, old) = (eta, dev);
            eta = step(&q, &from, y)?;
            dev = deviance(&eta, y);
            // A full step can overshoot and the next ones diverge, on skewed
            // columns above all; −ln L is convex, so a short enough part of
            // the step lowers the deviance.
            for _ in 0..MAX_STEPS {
                if dev - old < 1e-8 * (dev + 0.1) {
                    break;
                }
                eta = eta.iter().zip(&from).map(|(a, b)| 0.5 * (a + b)).collect();
                dev = deviance(&eta, y);
            }
            settled = math::fabs(dev - old) / (math::fabs(dev) + 0.1) < 1e-8;
            if settled {
                break;
            }
        }
        if !settled {
            return Err(StatError::NoConvergence {
                iterations: MAX_STEPS,
            });
        }
        let last = step(&q, &eta, y)?;
        // A regular fit is at its maximum here and barely moves; a separated
        // one still moves by about 1.
        let separated = last.iter().zip(&eta).any(|(a, b)| math::fabs(a - b) > 0.1);
        let (w, r) = weights(&last, y);
        Ok(Logistic {
            coef: f.solve_ls(&last)?,
            mu: probabilities(&last),
            separated,
            factor: weighted_factor(&q, &w),
            w,
            r,
            q,
        })
    }

    /// Rao's score test that the coefficient of a column added to `x` is 0,
    /// from the fit without that column.
    ///
    /// With `v` the added column, `r = y − μ`, `W = diag(μ(1 − μ))` and
    /// `u` the residual of `v` after the `W`-weighted regression on the
    /// columns of `x`, `statistic` is the signed `z = u'r / √(u'Wu)`, positive
    /// when the coefficient would be positive. `p_value` is from the standard
    /// normal for every side, each tail computed directly; `df` is `None`. `z`
    /// matches R `statmod::glm.scoretest`, and the two-sided p is that of `z²`
    /// on χ² with 1 df, R's `anova(m0, m1, test = "Rao")`
    /// (`tests/fixtures/htest_logistic.json`).
    ///
    /// `z` does not change when `v` is multiplied by a positive number or a
    /// combination of the columns of `x` is added to it, and changes only its
    /// sign when `y` is replaced by `1 − y`. On a separated fit it
    /// is the test within the rows that are not split off, and near 0 when all
    /// are. A NaN in `v`, or a NaN fit, gives NaN `statistic` and `p_value`.
    ///
    /// # Errors
    /// [`StatError::DomainError`] under [`Method::Permutation`] and for ±∞ in
    /// `v`; [`StatError::MismatchedLengths`] if `v.len() != n`;
    /// [`StatError::RankDeficient`]` { column: p }` when `v` is a linear
    /// combination of the columns of `x` (its residual norm at most 1e-7 of
    /// its norm); [`StatError::NotPositiveDefinite`] when the weighted normal
    /// equations have no Cholesky factor.
    pub fn test(
        &self,
        h: LogisticH<'_>,
        side: Sidedness,
        method: Method,
    ) -> Result<TestResult, StatError> {
        let LogisticH::Added(v) = h;
        if method != Method::Analytic {
            return Err(no_scheme());
        }
        let n = self.mu.len();
        check_len(n, 1, v.len())?;
        if v.iter().any(|v| v.is_infinite()) {
            return Err(StatError::DomainError("logistic: the added column has ±∞"));
        }
        if self.mu[0].is_nan() || v.iter().any(|v| v.is_nan()) {
            return Ok(analytic(f64::NAN, None, None, f64::NAN, side));
        }
        // e = (I − QQ')v, on v scaled to a largest entry in [1, 2).
        let mut e = v.to_vec();
        scale_down(&mut e, scale_exp(&[v]));
        let norm = norm2(&e);
        for col in self.q.chunks_exact(n) {
            let c = dot(col, &e);
            for (e, q) in e.iter_mut().zip(col) {
                *e -= c * q;
            }
        }
        // `<=` so that an all-zero v fails too.
        if norm2(&e) <= RANK_TOL * norm {
            return Err(StatError::RankDeficient {
                column: self.coef.len(),
            });
        }
        // u = e − Q (Q'WQ)⁻¹ Q'We, used in both U and V. The textbook U = e'r
        // and V = e'We − e'WQ (Q'WQ)⁻¹ Q'We are equal to these in exact
        // arithmetic, but on a separated fit V cancels to 0 or below and Q'r
        // is not 0, so their z is NaN or huge.
        let we: Vec<f64> = self.w.iter().zip(&e).map(|(w, e)| w * e).collect();
        let factor = self.factor.as_ref().map_err(Clone::clone)?;
        let fitted = weighted_fit(&self.q, factor, &we)?;
        let (mut num, mut var) = (0.0, 0.0);
        for i in 0..n {
            let u = e[i] - fitted[i];
            num += u * self.r[i];
            var += self.w[i] * u * u;
        }
        let z = num / math::sqrt(var);
        Ok(analytic(z, None, None, normal_p(z, side), side))
    }
}
