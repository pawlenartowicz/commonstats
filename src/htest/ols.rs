//! Ordinary least squares regression ([`Ols`]): coefficients, their t-tests,
//! the partial F of a set of columns, analytic or by permutation (Smith
//! method), coefficient CIs and partial R².
//!
//! References: Winkler, Ridgway, Webster, Smith & Nichols (2014),
//! Permutation inference for the general linear model, NeuroImage 92:381
//! (Smith method); Searle (1971), Linear Models (identifiability).
use crate::Sidedness;
use crate::error::StatError;
use crate::htest::anova::f_sf;
use crate::htest::ci::{check_level, t_crit};
use crate::htest::result::{
    Ci, EffectKind, EffectSize, Method, TestResult, analytic, effect, upper_only,
};
use crate::htest::ttest::t_p;
use crate::linalg::{Qr, qr};
use crate::math;
use crate::{htest::perm, resample::draw_permutation};
use alloc::vec::Vec;

/// The hypothesis of an [`Ols`] fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OlsH<'a> {
    /// The coefficients of these columns of `x` (indices from 0) are all 0,
    /// tested against the model without them. One column: `Greater` is the
    /// alternative that its coefficient is above 0. An omnibus test passes
    /// every non-intercept column.
    Columns(&'a [usize]),
}

/// An ordinary least squares fit `y = X b + e`, fitted once for the t-tests
/// of the coefficients, the partial F of a set of columns (analytic or by
/// permutation), coefficient CIs and partial R².
///
/// Least squares by Householder QR (`crate::linalg::qr`), as R `lm`. The
/// caller includes the intercept column; none is added. A row with a NaN in
/// `x` or `y` is dropped (listwise).
///
/// ```
/// use commonstats::{Method, Ols, OlsH, Sidedness};
/// // Columns: intercept, dose, age (column-major, n = 8).
/// let x = [
///     1., 1., 1., 1., 1., 1., 1., 1.,
///     0., 1., 2., 3., 0., 1., 2., 3.,
///     30., 41., 35., 52., 47., 38., 29., 44.,
/// ];
/// let y = [2.1, 3.9, 6.2, 7.8, 2.6, 4.1, 5.7, 8.3];
/// let fit = Ols::fit(&x, 8, 3, &y).unwrap();
/// assert!(fit.coef[1] > 1.5 && fit.p[1] < 0.001);
/// let r = fit.test(OlsH::Columns(&[1]), Sidedness::Greater, Method::Analytic).unwrap();
/// assert_eq!(r.statistic, fit.t[1]);
/// ```
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct Ols {
    /// Coefficients `b`, one per column of `x`.
    pub coef: Vec<f64>,
    /// Standard errors `σ √((X'X)⁻¹_jj)`.
    pub se: Vec<f64>,
    /// t statistics `coef / se`, on `df_resid` df.
    pub t: Vec<f64>,
    /// Two-sided analytic p of each `t`. A one-sided or permutation p of
    /// column `j` is [`Ols::test`] with `OlsH::Columns(&[j])`.
    pub p: Vec<f64>,
    /// Residual degrees of freedom `n − p`, `n` the rows kept.
    pub df_resid: f64,
    /// Residual standard deviation `σ = √(RSS / (n − p))`.
    pub sigma: f64,
    /// R²: centred, `1 − RSS / Σ(y − ȳ)²`, when a column of `x` is constant
    /// (the model spans the intercept); uncentred, `1 − RSS / Σy²`,
    /// otherwise. R's `summary.lm` for `lm(y ~ x)` and `lm(y ~ 0 + x)`.
    pub r_squared: f64,
    // The NaN-cleaned `x` (column-major, n × p) and `y`, kept for the
    // partial F and the permutation null; the residual sum of squares.
    x: Vec<f64>,
    y: Vec<f64>,
    rss: f64,
}

/// `Σ v²`.
fn sum_sq(v: &[f64]) -> f64 {
    v.iter().map(|a| a * a).sum()
}

/// All entries equal (a column that spans the intercept, or is a multiple
/// of it).
fn is_constant(col: &[f64]) -> bool {
    col.iter().all(|&v| v == col[0])
}

impl Ols {
    /// Fit `y` on the columns of `x` by least squares.
    ///
    /// `x`: `n × p` column-major, the intercept column included by the
    /// caller. `y`: length `n`. Rows with a NaN in `x` or `y` are dropped.
    /// `coef`, `se`, `t`, `p` match R `summary(lm(y ~ 0 + x))`, and
    /// `r_squared` R's rule given on the field
    /// (`tests/fixtures/htest_ols.json`), and the NIST StRD certified values
    /// (`tests/linalg_oracle.rs`).
    ///
    /// # Errors
    /// [`StatError::MismatchedLengths`] if `x.len() != n·p` or
    /// `y.len() != n`; [`StatError::DomainError`] for ±∞ in `x` or `y`;
    /// [`StatError::TooFewObservations`] when `n ≤ p` after dropping rows;
    /// [`StatError::RankDeficient`]` { column }` for the first column that is
    /// a linear combination of the earlier ones, by R's `lm` rule (the column
    /// R reports as `NA`). Rank deficiency is an error, not a dropped column:
    /// the coefficients of a rank-deficient `X` are not identified, and
    /// which column R drops depends on column order.
    pub fn fit(x: &[f64], n: usize, p: usize, y: &[f64]) -> Result<Ols, StatError> {
        if x.len() != n * p {
            return Err(StatError::MismatchedLengths {
                a: n * p,
                b: x.len(),
            });
        }
        if y.len() != n {
            return Err(StatError::MismatchedLengths { a: n, b: y.len() });
        }
        let keep: Vec<usize> = (0..n)
            .filter(|&i| !y[i].is_nan() && (0..p).all(|j| !x[i + j * n].is_nan()))
            .collect();
        let m = keep.len();
        if m <= p {
            return Err(StatError::TooFewObservations {
                needed: p + 1,
                got: m,
            });
        }
        let xc: Vec<f64> = (0..p)
            .flat_map(|j| keep.iter().map(move |&i| x[i + j * n]))
            .collect();
        let yc: Vec<f64> = keep.iter().map(|&i| y[i]).collect();
        if yc.iter().any(|v| v.is_infinite()) {
            return Err(StatError::DomainError("ols: y has ±∞"));
        }
        let f = qr(&xc, m, p)?;
        let coef = f.solve_ls(&yc)?;
        let mut r = yc.clone();
        f.project_out(&mut r)?;
        let rss = sum_sq(&r);
        let df = (m - p) as f64;
        let sigma = math::sqrt(rss / df);
        let inv = f.xtx_inv();
        let se: Vec<f64> = (0..p).map(|j| sigma * math::sqrt(inv[j + j * p])).collect();
        let t: Vec<f64> = coef.iter().zip(&se).map(|(b, s)| b / s).collect();
        let pv = t.iter().map(|&t| t_p(t, df, Sidedness::TwoSided)).collect();
        let tss = if xc.chunks_exact(m).any(is_constant) {
            let mean = yc.iter().sum::<f64>() / m as f64;
            yc.iter().map(|v| (v - mean) * (v - mean)).sum()
        } else {
            sum_sq(&yc)
        };
        Ok(Ols {
            coef,
            se,
            t,
            p: pv,
            df_resid: df,
            sigma,
            r_squared: 1.0 - rss / tss,
            x: xc,
            y: yc,
            rss,
        })
    }

    /// Rows kept by the fit.
    fn n(&self) -> usize {
        self.y.len()
    }

    /// Column `j` of the cleaned `x`.
    fn col(&self, j: usize) -> &[f64] {
        &self.x[j * self.n()..(j + 1) * self.n()]
    }

    /// `DomainError` unless `tested` is non-empty, in range and without
    /// repeats.
    fn check(&self, tested: &[usize]) -> Result<(), StatError> {
        let p = self.coef.len();
        let ok = !tested.is_empty()
            && tested.iter().all(|&j| j < p)
            && tested
                .iter()
                .enumerate()
                .all(|(i, j)| !tested[..i].contains(j));
        if ok {
            Ok(())
        } else {
            Err(StatError::DomainError(
                "OlsH::Columns: columns must be non-empty, in range and distinct",
            ))
        }
    }

    /// QR of `Z`, the columns not in `tested`. A subset of the columns of a
    /// full-rank `x` in their order, so the rank rule passes unless a
    /// column sits at its tolerance edge.
    fn z_qr(&self, tested: &[usize]) -> Result<Qr, StatError> {
        let p = self.coef.len();
        let z: Vec<f64> = (0..p)
            .filter(|j| !tested.contains(j))
            .flat_map(|j| self.col(j).iter().copied())
            .collect();
        qr(&z, self.n(), p - tested.len())
    }

    /// `RSS_Z`, the residual sum of squares of `y` on `Z`.
    fn rss_z(&self, tested: &[usize]) -> Result<f64, StatError> {
        let mut r = self.y.clone();
        self.z_qr(tested)?.project_out(&mut r)?;
        Ok(sum_sq(&r))
    }

    /// Test of `OlsH::Columns(tested)` against the model without them.
    ///
    /// One column `j`: `statistic` = `t[j]`, `df` = `n − p`, `df2` = `None`,
    /// p of `side` from its own tail (`Greater`: the coefficient is above 0);
    /// two-sided it equals `p[j]`. More columns, `k` of them: the partial F
    /// `((RSS_Z − RSS)/k) / (RSS/(n − p))`, `df` = `k`, `df2` =
    /// `Some(n − p)`, upper tail, `Greater` only. Matches R `summary.lm`,
    /// `pt(t, df, lower.tail = …)` and `anova(lm(y ~ 0 + Z), lm(y ~ 0 + x))`
    /// (`tests/fixtures/htest_ols.json`).
    ///
    /// Under `Method::Permutation`, the Smith method
    /// (Winkler et al. 2014): with `Q` an orthonormal basis of `Z`, the tested
    /// block is residualised, `E = (I − QQ')X_tested`; draw `d` shuffles the
    /// rows of `E` by [`crate::resample::draw_permutation`] (a gather,
    /// `E_d[i] = E[π_d[i]]`) and projects off `Z` again,
    /// `E_d = (I − QQ')π_d(E)`; `T_d` is the statistic of `y` on `[Z, E_d]`
    /// against `Z`, from `r = (I − QQ')y`: `RSS_full = ‖r‖² − ‖Q_d'r‖²`,
    /// `Q_d` from a QR of `E_d`. Draw 0 is `E`, the ordinary statistic. A
    /// draw with `RSS_full ≤ 4ε (n − p) ‖r‖²` (no residual variance beyond
    /// rounding) is a perfect fit: `T_d = ±∞` by the sign of the drop in RSS
    /// (NaN if there is no drop). A degenerate draw fails with `T_d = NaN`,
    /// counted in `PermInfo::failed`: a column of `E_d` at or below `1e-10`
    /// of its norm in `E`, or an `E_d` the QR rank rule refuses. Checked against a per-draw `numpy.linalg.lstsq` refit on
    /// `[Z, E_d]` (`tests/fixtures/htest_ols.json`).
    ///
    /// # Errors
    /// [`StatError::DomainError`] when `tested` is empty, out of range or
    /// repeats a column; for a side other than `Greater` with several
    /// columns; under `Permutation`, when a tested column is constant (a row
    /// shuffle leaves it unchanged, so every draw equals draw 0), or when
    /// `n_perm` is 0 or above `u32::MAX` or its draws do not fit in memory.
    pub fn test(
        &self,
        h: OlsH<'_>,
        side: Sidedness,
        method: Method,
    ) -> Result<TestResult, StatError> {
        let OlsH::Columns(tested) = h;
        self.check(tested)?;
        let k = tested.len();
        let df = self.df_resid;
        let (stat, df1, df2) = if k == 1 {
            (self.t[tested[0]], df, None)
        } else {
            upper_only(side)?;
            let rss_z = self.rss_z(tested)?;
            let f = ((rss_z - self.rss) / k as f64) / (self.rss / df);
            (f, k as f64, Some(df))
        };
        match method {
            Method::Analytic => {
                let p = match df2 {
                    None => t_p(stat, df, side),
                    Some(d2) => f_sf(stat, df1, d2),
                };
                Ok(analytic(stat, df1, df2, p, side))
            }
            Method::Permutation { n_perm, seed } => {
                if tested.iter().any(|&j| is_constant(self.col(j))) {
                    return Err(StatError::DomainError(
                        "Ols permutation: a constant tested column has no row shuffle",
                    ));
                }
                perm::check(n_perm, self.n() as u64)?;
                let draw = self.smith_stat(tested, seed)?;
                perm::result(stat, df1, df2, side, n_perm, false, draw)
            }
        }
    }

    /// The statistic of draw `d` of the Smith method (see [`Ols::test`]): t
    /// for one tested column, partial F for more. Buffers are allocated once
    /// here; a draw allocates nothing.
    fn smith_stat(
        &self,
        tested: &[usize],
        seed: u64,
    ) -> Result<impl FnMut(u64) -> f64 + '_, StatError> {
        // Relative norm below which a projected draw column is in the span of
        // Z, and the residual-variance floor: neurostats's `SPAN_TOL` and
        // `4ε · df`.
        const SPAN_TOL: f64 = 1e-10;
        let n = self.n();
        let k = tested.len();
        let df = self.df_resid;
        let qz = self.z_qr(tested)?;
        let mut e: Vec<f64> = tested
            .iter()
            .flat_map(|&j| self.col(j).iter().copied())
            .collect();
        for c in e.chunks_exact_mut(n) {
            qz.project_out(c)?;
        }
        let e_norm: Vec<f64> = e.chunks_exact(n).map(|c| math::sqrt(sum_sq(c))).collect();
        let mut r = self.y.clone();
        qz.project_out(&mut r)?;
        let rr = sum_sq(&r);
        let floor = 4.0 * f64::EPSILON * df * rr;
        // Any full-rank n × k matrix sizes the per-draw QR buffers; the first
        // k columns of the identity always pass the rank rule (n > p ≥ k).
        let mut unit = alloc::vec![0.0; n * k];
        for c in 0..k {
            unit[c + c * n] = 1.0;
        }
        let mut qd = qr(&unit, n, k)?;
        let mut idx = alloc::vec![0u32; n];
        let mut ed = unit;
        let mut qr_r = alloc::vec![0.0; n];
        Ok(move |d| {
            draw_permutation(n, d, seed, &mut idx).expect("buffer of length n ≤ u32::MAX");
            for (col, src) in ed.chunks_exact_mut(n).zip(e.chunks_exact(n)) {
                for (slot, &i) in col.iter_mut().zip(&idx) {
                    *slot = src[i as usize];
                }
                qz.project_out(col).expect("draw column of length n");
            }
            let degenerate = ed
                .chunks_exact(n)
                .zip(&e_norm)
                .any(|(c, &en)| math::sqrt(sum_sq(c)) <= SPAN_TOL * en);
            if degenerate {
                return f64::NAN;
            }
            if k == 1 {
                // e_d ⟂ Z, so its coefficient in y ~ [Z, e_d] is e_d'r/‖e_d‖²
                // and b = e_d'r/‖e_d‖ is the drop in RSS, signed.
                let b =
                    ed.iter().zip(&r).map(|(a, b)| a * b).sum::<f64>() / math::sqrt(sum_sq(&ed));
                let rss_full = rr - b * b;
                return if rss_full <= floor {
                    if b == 0.0 {
                        f64::NAN
                    } else {
                        math::copysign(f64::INFINITY, b)
                    }
                } else {
                    b / math::sqrt(rss_full / df)
                };
            }
            if qd.refactor(&ed).is_err() {
                return f64::NAN;
            }
            qr_r.copy_from_slice(&r);
            qd.apply_qt(&mut qr_r).expect("buffer of length n");
            let ss = sum_sq(&qr_r[..k]);
            let rss_full = rr - ss;
            if rss_full <= floor {
                if ss == 0.0 { f64::NAN } else { f64::INFINITY }
            } else {
                (ss / k as f64) / (rss_full / df)
            }
        })
    }

    /// Two-sided confidence interval of the coefficient of one column at
    /// coverage `level`: `coef ± t_{1−α/2, n−p} · se`. Matches R
    /// `confint(lm(y ~ 0 + x))` (`tests/fixtures/htest_ols.json`).
    ///
    /// # Errors
    /// [`StatError::ProbabilityOutOfRange`] if `level` ∉ (0, 1);
    /// [`StatError::DomainError`] when `h` does not name exactly one valid
    /// column.
    pub fn ci(&self, h: OlsH<'_>, level: f64) -> Result<Ci, StatError> {
        let OlsH::Columns(tested) = h;
        self.check(tested)?;
        check_level(level)?;
        let &[j] = tested else {
            return Err(StatError::DomainError(
                "Ols::ci: a CI is for one column only",
            ));
        };
        let half = t_crit(level, self.df_resid) * self.se[j];
        Ok(Ci {
            lower: self.coef[j] - half,
            upper: self.coef[j] + half,
            level,
        })
    }

    /// Effect size of the tested columns: [`EffectKind::PartialR2`] (the
    /// `Default`) = `(RSS_Z − RSS) / RSS_Z`, the share of the variance left
    /// by `Z` that the tested columns explain; [`EffectKind::CohenF2`] =
    /// partial R² / (1 − partial R²). Checked against the closed forms in
    /// mpmath (`tests/fixtures/htest_ols.json`).
    ///
    /// # Errors
    /// [`StatError::DomainError`] for an invalid `tested` (as
    /// [`Ols::test`]) or any other kind.
    pub fn effect_size(&self, h: OlsH<'_>, kind: EffectKind) -> Result<EffectSize, StatError> {
        let OlsH::Columns(tested) = h;
        self.check(tested)?;
        let rss_z = self.rss_z(tested)?;
        let pr2 = (rss_z - self.rss) / rss_z;
        effect(kind, EffectKind::PartialR2, |k| match k {
            EffectKind::PartialR2 => Some(pr2),
            EffectKind::CohenF2 => Some(pr2 / (1.0 - pr2)),
            _ => None,
        })
    }
}
