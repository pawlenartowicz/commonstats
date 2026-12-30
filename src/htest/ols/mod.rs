//! Ordinary least squares regression ([`Ols`]): coefficients, their t-tests,
//! the partial F of a set of columns, analytic or by permutation (Smith
//! method), coefficient CIs and partial R².
//!
//! References: Winkler, Ridgway, Webster, Smith & Nichols (2014),
//! Permutation inference for the general linear model, NeuroImage 92:381
//! (Smith method); Searle (1971), Linear Models (identifiability).
use crate::Sidedness;
use crate::descriptive::mean;
use crate::error::StatError;
use crate::htest::ci::{check_level, t_crit};
use crate::htest::perm::{Null, f_err, t_err};
use crate::htest::result::{
    Ci, EffectKind, EffectSize, Method, TestResult, analytic, effect, two_sided_only,
};
use crate::htest::scale::{scale_down, scale_exp};
use crate::htest::steps::whole_steps;
use crate::htest::tails::{f_sf, t_p};
use crate::linalg::{Qr, norm2, qr, qr_owned, sq_in_range, sum_sq};
use crate::math;
use crate::{htest::perm, resample::draw_permutation};
use alloc::vec::Vec;
use fit::is_constant;

mod fit;

/// The hypothesis of an [`Ols`] fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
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
/// When a column of `x` is constant (the intercept), the other columns and
/// `y` are centred on their means (unless a column or `y` has a norm of 2⁹⁹⁵ or
/// more), and the intercept and its SE are mapped back to the uncentred columns
/// at the end. Well-conditioned designs of that kind are solved by Cholesky of
/// the normal equations, all others by Householder QR (`crate::linalg::qr`), as
/// R `lm`. The rank rule compares each column with the norm of the uncentred
/// column. The caller includes the intercept column; none is added.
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
/// assert!(fit.coef()[1] > 1.5 && fit.p_values()[1] < 0.001);
/// let r = fit.test(OlsH::Columns(&[1]), Sidedness::Greater, Method::Analytic).unwrap();
/// assert_eq!(r.statistic, fit.t()[1]);
/// ```
#[derive(Debug, Clone)]
pub struct Ols {
    coef: Vec<f64>,
    se: Vec<f64>,
    t: Vec<f64>,
    p_values: Vec<f64>,
    df_resid: f64,
    sigma: f64,
    r_squared: f64,
    // `x` (column-major, n × p) and `y` as given, kept for the partial F and
    // the permutation null; the residual sum of squares.
    x: Vec<f64>,
    y: Vec<f64>,
    rss: f64,
    // `√rss`, from the residual norm where `rss` leaves the f64 range.
    rnorm: f64,
}

/// `v` in whole numbers of its step, where it has one.
fn in_steps(v: &[f64]) -> Vec<f64> {
    whole_steps(v.iter()).unwrap_or_else(|| v.to_vec())
}

impl Ols {
    /// Coefficients `b`, one per column of `x`.
    pub fn coef(&self) -> &[f64] {
        &self.coef
    }

    /// Standard errors `σ √((X'X)⁻¹_jj)`.
    pub fn se(&self) -> &[f64] {
        &self.se
    }

    /// t statistics `coef / se`, on `df_resid` df.
    pub fn t(&self) -> &[f64] {
        &self.t
    }

    /// Two-sided analytic p of each `t`. A one-sided or permutation p of
    /// column `j` is [`Ols::test`] with `OlsH::Columns(&[j])`.
    pub fn p_values(&self) -> &[f64] {
        &self.p_values
    }

    /// Residual degrees of freedom `n − p`, `n` the rows.
    pub fn df_resid(&self) -> f64 {
        self.df_resid
    }

    /// Residual standard deviation `σ = √(RSS / (n − p))`.
    pub fn sigma(&self) -> f64 {
        self.sigma
    }

    /// R²: centred, `1 − RSS / Σ(y − ȳ)²`, when a column of `x` is constant
    /// (the model spans the intercept); uncentred, `1 − RSS / Σy²`,
    /// otherwise. R's `summary.lm` for `lm(y ~ x)` and `lm(y ~ 0 + x)`.
    pub fn r_squared(&self) -> f64 {
        self.r_squared
    }

    /// Fit `y` on the columns of `x` by least squares.
    ///
    /// `x`: `n × p` column-major, the intercept column included by the
    /// caller. `y`: length `n`. A NaN in `x` or `y` makes every output NaN
    /// (`df_resid` is still `n − p`); the later tests and effect sizes are NaN
    /// too. For R's listwise drop, pass the data through
    /// [`nan::complete_rows`](crate::nan::complete_rows) first.
    /// `coef`, `se`, `t`, `p_values` match R `summary(lm(y ~ 0 + x))`, and
    /// `r_squared` R's rule given at [`Ols::r_squared`]
    /// (`tests/fixtures/htest_ols.json`), and the NIST StRD certified values
    /// (`tests/linalg_oracle.rs`).
    ///
    /// # Errors
    /// [`StatError::MismatchedLengths`] if `x.len() != n·p` or
    /// `y.len() != n`; [`StatError::NonFinite`] for ±∞ in `x` or `y`;
    /// [`StatError::TooLarge`] if `n·p` overflows `usize` or a column of `x` or
    /// `y` has a norm of 2¹⁰²¹ (≈ 2.2e307) or more;
    /// [`StatError::TooFewObservations`] when `n ≤ p`;
    /// [`StatError::RankDeficient`]` { column }` for the first column that is
    /// a linear combination of the earlier ones, by R's `lm` rule (the column
    /// R reports as `NA`). When `x` has a constant column and the fit is
    /// centred, the rule runs as if that column came first: in a dummy trap
    /// with the intercept last, the named column is the last dummy, where R
    /// reports the intercept. Rank deficiency is an error, not a dropped column:
    /// the coefficients of a rank-deficient `X` are not identified, and
    /// which column R drops depends on column order.
    pub fn fit(x: &[f64], n: usize, p: usize, y: &[f64]) -> Result<Ols, StatError> {
        crate::linalg::check_len(n, p, x.len())?;
        crate::linalg::check_len(n, 1, y.len())?;
        if n <= p {
            return Err(StatError::TooFewObservations {
                needed: p + 1,
                got: n,
            });
        }
        if let Some(f) = Ols::fast_fit(x, n, p, y) {
            return Ok(f);
        }
        Ols::qr_fit(x, n, p, y)
    }

    /// Rows of the fit.
    fn n(&self) -> usize {
        self.y.len()
    }

    /// Column `j` of `x`.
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

    /// The columns not in `tested`, in their order.
    fn others<'a>(&'a self, tested: &'a [usize]) -> impl Iterator<Item = &'a [f64]> {
        (0..self.coef.len())
            .filter(|j| !tested.contains(j))
            .map(|j| self.col(j))
    }

    /// QR of `Z`, the columns not in `tested`. A subset of the columns of a
    /// full-rank `x` in their order, so the rank rule passes unless a
    /// column sits at its tolerance edge.
    fn z_qr(&self, tested: &[usize]) -> Result<Qr, StatError> {
        let z: Vec<f64> = self.others(tested).flatten().copied().collect();
        qr_owned(z, self.n(), self.coef.len() - tested.len())
    }

    /// This fit with `y` and every column of `x` divided by the power of two
    /// that brings its largest value into [1, 2).
    fn rescaled(&self) -> Result<Ols, StatError> {
        let (mut x, mut y) = (self.x.clone(), self.y.clone());
        for c in x.chunks_exact_mut(self.n()).chain([&mut y[..]]) {
            let k = scale_exp(&[c]);
            scale_down(c, k);
        }
        Ols::fit(&x, self.n(), self.coef.len(), &y)
    }

    /// `√((RSS_Z − RSS) / RSS)`, Cohen's f of the tested columns; NaN for a
    /// NaN fit.
    ///
    /// The drop in RSS is the squared norm of what `Z` leaves of
    /// `X_tested b_tested`. The difference of the two sums would carry their
    /// rounding, ε·RSS, however small the drop is: about ε·n/(k·F) relative.
    fn effect_norm(&self, tested: &[usize]) -> Result<f64, StatError> {
        if self.rss.is_nan() {
            return Ok(f64::NAN);
        }
        // The ratio does not depend on the scales, but a coefficient can leave
        // the normal range with them, and the products below overflow.
        let scaled;
        let f = if sq_in_range(self.rss) && tested.iter().all(|&j| self.coef[j].is_normal()) {
            self
        } else {
            scaled = self.rescaled()?;
            &scaled
        };
        if let &[j] = tested {
            return Ok(math::fabs(f.t[j]) / math::sqrt(f.df_resid));
        }
        // With a constant column among the others, a tested column's mean
        // times its coefficient lies in the span of `Z`. It is left out here:
        // the projection would cancel it, which costs the digits by which
        // the mean exceeds the column's spread.
        let centre = (0..f.coef.len()).any(|j| !tested.contains(&j) && is_constant(f.col(j)));
        let mut v = alloc::vec![0.0; f.n()];
        for &j in tested {
            let b = f.coef[j];
            let m = if centre { mean(f.col(j))? } else { 0.0 };
            for (v, x) in v.iter_mut().zip(f.col(j)) {
                *v += (x - m) * b;
            }
        }
        f.z_qr(tested)?.project_out(&mut v)?;
        Ok(norm2(&v) / f.rnorm)
    }

    /// Test of `OlsH::Columns(tested)` against the model without them.
    ///
    /// One column `j`: `statistic` = `t[j]`, `df` = `n − p`, `df2` = `None`,
    /// p of `side` from its own tail (`Greater`: the coefficient is above 0);
    /// two-sided it equals `p[j]`. More columns, `k` of them: the partial F
    /// `((RSS_Z − RSS)/k) / (RSS/(n − p))`, `df` = `k`, `df2` =
    /// `Some(n − p)`, upper tail, `TwoSided` only. The drop `RSS_Z − RSS` is
    /// `‖(I − QQ')X_tested b_tested‖²`, with `Q` an orthonormal basis of `Z`,
    /// the other columns, so a small F keeps its digits at large `n`: within
    /// 1e-12 of the exact value up to n = 100 000 on well-conditioned designs
    /// (`tests/fixtures/htest_ols_large.json`). Matches R `summary.lm`,
    /// `pt(t, df, lower.tail = …)` and `anova(lm(y ~ 0 + Z), lm(y ~ 0 + x))`
    /// (`tests/fixtures/htest_ols.json`).
    ///
    /// Under `Method::Permutation`, the Smith method
    /// (Winkler et al. 2014): the tested
    /// block is residualised, `E = (I − QQ')X_tested`; draw `d` shuffles the
    /// rows of `E` by [`crate::resample::draw_permutation`] (a gather,
    /// `E_d[i] = E[π_d[i]]`) and projects off `Z` again,
    /// `E_d = (I − QQ')π_d(E)`; `T_d` is the statistic of `y` on `[Z, E_d]`
    /// against `Z`, from `r = (I − QQ')y`: `RSS_full = ‖r‖² − ‖Q_d'r‖²`,
    /// `Q_d` from a QR of `E_d`. Draw 0 is `E`, the ordinary statistic up to
    /// rounding. A draw with `RSS_full ≤ 4ε (n − p) ‖r‖²` is a perfect fit:
    /// `T_d = ±∞` by the sign of the drop in RSS (NaN if there is no drop).
    /// Below that `T_d` is mostly rounding, and draws that fit equally well
    /// would not tie. So in a near-perfect fit
    /// draw 0 of the null is ±∞ while `statistic` is finite. A degenerate
    /// draw fails with `T_d = NaN`, counted in `PermInfo::failed`: a column of `E_d` at or below `1e-10`
    /// of its norm in `E`, or an `E_d` the QR rank rule refuses. Checked against a per-draw `numpy.linalg.lstsq` refit on
    /// `[Z, E_d]` (`tests/fixtures/htest_ols.json`).
    ///
    /// # Errors
    /// [`StatError::DomainError`] when `tested` is empty, out of range or
    /// repeats a column, and under `Permutation` when a tested column is
    /// constant (a row shuffle leaves it unchanged, so every draw equals draw
    /// 0) or `n_perm` is 0; [`StatError::Unsupported`] for a side other than
    /// `TwoSided` with several columns; [`StatError::TooLarge`] when `n_perm` is
    /// above `u32::MAX` or its draws do not fit in memory.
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
            two_sided_only(side)?;
            let f = self.effect_norm(tested)?;
            (f * f * (df / k as f64), k as f64, Some(df))
        };
        match method {
            Method::Analytic => {
                let p = match df2 {
                    None => t_p(stat, df, side),
                    Some(d2) => f_sf(stat, df1, d2),
                };
                Ok(analytic(stat, Some(df1), df2, p, side))
            }
            Method::Permutation { n_perm, seed } => {
                if tested.iter().any(|&j| is_constant(self.col(j))) {
                    return Err(StatError::DomainError(
                        "Ols permutation: a constant tested column has no row shuffle",
                    ));
                }
                perm::check(n_perm, self.n() as u64)?;
                if self.rss.is_nan() {
                    return perm::result(stat, Some(df1), df2, side, n_perm, false, |_, null| {
                        null.push(f64::NAN, 0.0, || None);
                    });
                }
                let draw = self.smith_stat(tested, seed)?;
                perm::result(stat, Some(df1), df2, side, n_perm, false, draw)
            }
        }
    }

    /// The statistic of draw `d` of the Smith method (see [`Ols::test`]): t
    /// for one tested column, partial F for more. Neither depends on the scale
    /// of `y` or of a tested column, so each is first divided by a power of two
    /// that brings its largest value into [1, 2): no sum of squares leaves the
    /// f64 range, and ordinary data gives the same bits. Buffers are allocated
    /// once here; a draw allocates nothing.
    ///
    /// Each column and `y` first go to whole numbers of their step, where they
    /// have one. Bound on the rounding of the partial correlation b of a draw:
    /// `4ε√n·(κ_E + κ_Z + ‖y‖/‖r‖)`, with `κ_Z = ‖Z R⁻¹‖` over the columns of
    /// `Z` (`Qr::rinv_norm`), `κ_E` the same for the tested block as given
    /// against the `R` of the draw's (`‖x‖/‖E_d‖` for one column), and
    /// t and F from b (`perm::t_err`, `perm::f_err`). Against exact rational
    /// arithmetic, n = 21 to 10 001 and columns correlated up to r² = 1 − 3e-6, the
    /// error stays below 4% of it. Draws inside the bound tie: there is no exact
    /// comparison.
    fn smith_stat(
        &self,
        tested: &[usize],
        seed: u64,
    ) -> Result<impl FnMut(u64, &mut Null) + '_, StatError> {
        // Relative norm below which a projected draw column is in the span of
        // Z.
        const SPAN_TOL: f64 = 1e-10;
        // Share of the residual sum of squares `rr` left by the tested block
        // below which RSS is summed from the residuals: `rr − ss` carries a
        // relative error of about ε·rr/RSS, the direct sum ε·√(rr/RSS).
        const RSS_DIRECT: f64 = 1e-3;
        let n = self.n();
        let k = tested.len();
        let df = self.df_resid;
        let p = self.coef.len();
        let z: Vec<f64> = self.others(tested).flat_map(in_steps).collect();
        let z_norm: Vec<f64> = z.chunks_exact(n).map(norm2).collect();
        let qz = qr_owned(z, n, p - k)?;
        let mut e: Vec<f64> = tested.iter().flat_map(|&j| in_steps(self.col(j))).collect();
        let mut x_norm = Vec::with_capacity(k);
        for c in e.chunks_exact_mut(n) {
            let s = scale_exp(&[c]);
            scale_down(c, s);
            x_norm.push(math::sqrt(sum_sq(c)));
            qz.project_out(c)?;
        }
        let e_norm: Vec<f64> = e.chunks_exact(n).map(|c| math::sqrt(sum_sq(c))).collect();
        let mut r = in_steps(&self.y);
        let s = scale_exp(&[&r]);
        scale_down(&mut r, s);
        let y_norm = math::sqrt(sum_sq(&r));
        // The draws work in the coordinates of Q' past those of Z: lengths and
        // products there are those of the projections off Z.
        qz.apply_qt(&mut r)?;
        let r = r.split_off(qz.p());
        let m = r.len();
        let rr = sum_sq(&r);
        // Residual-variance floor, relative to `rr`: `4ε · df`.
        let floor = 4.0 * f64::EPSILON * df * rr;
        // Any full-rank m × k matrix sizes the per-draw QR buffers; the first
        // k columns of the identity always pass the rank rule (m > k).
        let mut unit = alloc::vec![0.0; m * k];
        for c in 0..k {
            unit[c + c * m] = 1.0;
        }
        let mut qd = qr(&unit, m, k)?;
        let mut idx = alloc::vec![0u32; n];
        let mut col = alloc::vec![0.0; n];
        let mut ed = unit;
        let mut qr_r = alloc::vec![0.0; m];
        let mut turn = alloc::vec![0.0; p];
        // The part of the rounding that no draw changes.
        let fixed = y_norm / math::sqrt(rr) + qz.rinv_norm(&z_norm, &mut turn);
        let factor = 4.0 * f64::EPSILON * math::sqrt(n as f64);
        Ok(move |d, null: &mut Null| {
            draw_permutation(n, d, seed, &mut idx).expect("buffer of length n ≤ u32::MAX");
            for (tail, src) in ed.chunks_exact_mut(m).zip(e.chunks_exact(n)) {
                for (slot, &i) in col.iter_mut().zip(&idx) {
                    *slot = src[i as usize];
                }
                // A row shuffle of a scaled column (largest entry below 2):
                // its norm is below 2·√n, far inside `apply_qt`'s range.
                qz.qt(&mut col);
                tail.copy_from_slice(&col[n - m..]);
            }
            if k == 1 {
                // e_d ⟂ Z, so its coefficient in y ~ [Z, e_d] is e_d'r/‖e_d‖²
                // and b = e_d'r/‖e_d‖ is the drop in RSS, signed.
                let norm = math::sqrt(sum_sq(&ed));
                if norm <= SPAN_TOL * e_norm[0] {
                    return null.push(f64::NAN, 0.0, || None);
                }
                let b = ed.iter().zip(&r).map(|(a, b)| a * b).sum::<f64>() / norm;
                let mut rss_full = rr - b * b;
                if rss_full <= RSS_DIRECT * rr {
                    let c = b / norm;
                    rss_full = ed
                        .iter()
                        .zip(&r)
                        .map(|(e, r)| (r - c * e) * (r - c * e))
                        .sum();
                }
                let t = if rss_full <= floor {
                    if b == 0.0 {
                        f64::NAN
                    } else {
                        math::copysign(f64::INFINITY, b)
                    }
                } else {
                    b / math::sqrt(rss_full / df)
                };
                let eta = factor * (x_norm[0] / norm + fixed);
                return null.push_ratio(t, t_err(t, df, eta, RSS_DIRECT), || None);
            }
            let degenerate = ed
                .chunks_exact(m)
                .zip(&e_norm)
                .any(|(c, &en)| math::sqrt(sum_sq(c)) <= SPAN_TOL * en);
            if degenerate || qd.refactor(&ed).is_err() {
                return null.push(f64::NAN, 0.0, || None);
            }
            qr_r.copy_from_slice(&r);
            // `r` was scaled like the columns, so its norm is in range too.
            qd.qt(&mut qr_r);
            let ss = sum_sq(&qr_r[..k]);
            let mut rss_full = rr - ss;
            if rss_full <= RSS_DIRECT * rr {
                rss_full = sum_sq(&qr_r[k..]);
            }
            let f = if rss_full <= floor {
                if ss == 0.0 { f64::NAN } else { f64::INFINITY }
            } else {
                (ss / k as f64) / (rss_full / df)
            };
            let eta = factor * (qd.rinv_norm(&x_norm, &mut turn) + fixed);
            null.push_ratio(f, f_err(f, k as f64, df, eta, RSS_DIRECT), || None);
        })
    }

    /// Two-sided confidence interval of the coefficient of one column at
    /// coverage `level`: `coef ± t_{1−α/2, n−p} · se`. Matches R
    /// `confint(lm(y ~ 0 + x))` (`tests/fixtures/htest_ols.json`).
    ///
    /// # Errors
    /// [`StatError::ProbabilityOutOfRange`] if `level` ∉ (0, 1);
    /// [`StatError::DomainError`] when `tested` is empty, out of range or
    /// repeats a column; [`StatError::Unsupported`] when it names more than one.
    pub fn ci(&self, h: OlsH<'_>, level: f64) -> Result<Ci, StatError> {
        let OlsH::Columns(tested) = h;
        self.check(tested)?;
        check_level(level)?;
        let &[j] = tested else {
            return Err(StatError::Unsupported(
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
    /// [`Ols::test`]); [`StatError::Unsupported`] for any other kind.
    pub fn effect_size(&self, h: OlsH<'_>, kind: EffectKind) -> Result<EffectSize, StatError> {
        let OlsH::Columns(tested) = h;
        self.check(tested)?;
        let f = self.effect_norm(tested)?;
        let cf2 = f * f;
        // f² / (1 + f²), 1 for a perfect fit.
        let pr2 = if cf2 > 1.0 {
            1.0 / (1.0 + 1.0 / cf2)
        } else {
            cf2 / (1.0 + cf2)
        };
        effect(kind, EffectKind::PartialR2, |k| match k {
            EffectKind::PartialR2 => Some(pr2),
            EffectKind::CohenF2 => Some(cf2),
            _ => None,
        })
    }
}
