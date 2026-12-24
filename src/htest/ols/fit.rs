//! The two ways [`Ols::fit`] solves the least squares problem: Cholesky of the
//! normal equations, and Householder QR.
use super::Ols;
use crate::Sidedness;
use crate::dd::{Dd, TWO_PROD_MAX, dd_add, two_prod};
use crate::descriptive::mean;
use crate::error::StatError;
use crate::htest::tails::t_p;
use crate::linalg::{
    Qr, RANK_TOL, cholesky, dot, norm2, norm2_from, rank_norms, solve_lower, solve_lower_t,
    sq_in_range, sum, sum_sq,
};
use crate::math;
use alloc::vec::Vec;

/// All entries equal (a column that spans the intercept, or is a multiple
/// of it).
pub(super) fn is_constant(col: &[f64]) -> bool {
    col.iter().all(|&v| v == col[0])
}

/// `(ȳ − Σ_{j≠c} b_j m_j) / v` for the constant column `c` of value `v`, the
/// sum in double-double. `ȳ` and each `m_j` are pairs `(m, e)` whose sum is
/// the mean; `b_j m_j = two_prod(b_j, m) + b_j e`. A `b_j` at or above 2⁹⁹⁵ is
/// out of `two_prod`'s range, and its product stays plain f64.
fn intercept_shift(coef: &[f64], c: usize, v: f64, ybar: Dd, means: &[Dd]) -> f64 {
    let mut acc = ybar;
    for j in (0..coef.len()).filter(|&j| j != c) {
        let (b, (mj, ej)) = (coef[j], means[j]);
        let h = b * mj;
        let prod = if b.abs() < TWO_PROD_MAX && h.is_finite() {
            two_prod(b, mj)
        } else {
            (h, 0.0)
        };
        acc = dd_add(acc, (-prod.0, -(prod.1 + b * ej)));
    }
    (acc.0 + acc.1) / v
}

/// R² from the share of the total sum of squares that the fit leaves,
/// `rest = RSS/TSS`, or the share it explains, `explained()`: the smaller of
/// the two, so that a small R² keeps its digits.
fn r_squared(rest: f64, explained: impl FnOnce() -> f64) -> f64 {
    if rest > 0.5 { explained() } else { 1.0 - rest }
}

/// κ₁ of the correlation-scaled Gram matrix above which the fast path of
/// [`Ols::fit`] hands the fit to the QR: the normal equations lose about
/// κ₁(C)·ε, the QR about √κ₁(C)·ε.
const KAPPA_MAX: f64 = 1e2;

impl Ols {
    /// The fast path of [`Ols::fit`]: the normal equations of the centred
    /// columns, for a design with a constant column. `None` hands the fit to
    /// [`Ols::qr_fit`], which then decides every refusal and error; a fit
    /// returned here is one the QR accepts too.
    ///
    /// With `c` the first constant column, value `v`, and the other `q = p − 1`
    /// columns `x_j`: `d_j = x_j − m_j` with `m_j = Σx_j / n`, and
    /// `e_j = Σd_j / n` what the rounded mean leaves, so the mean is
    /// `m_j + e_j` and `Σ (d_i − e_i)(d_k − e_k) = d_i·d_k − n e_i e_k`. The
    /// same for `y`. `G b = g` by Cholesky, `G = L Lᵀ`; `L_kk` is the QR's
    /// `|R_kk|` of the centred design in exact arithmetic, so the rank rule is
    /// the QR's with a factor 2 of margin. Var(b_c) = σ² (1/n + mᵀG⁻¹m) / v²,
    /// with `mᵀG⁻¹m = ‖L⁻¹m‖²`.
    #[expect(clippy::too_many_lines, reason = "one derivation, read top to bottom")]
    pub(super) fn fast_fit(x: &[f64], n: usize, p: usize, y: &[f64]) -> Option<Ols> {
        let c = x.chunks_exact(n).position(is_constant)?;
        let v = x[c * n];
        let nf = n as f64;
        // The QR refuses a zero column; above `TWO_PROD_MAX` it runs uncentred, where
        // its rank verdict can differ.
        if v == 0.0 || v.abs() * math::sqrt(nf) >= TWO_PROD_MAX {
            return None;
        }
        let q = p - 1;
        // Pass 1, `Σx²` in range: finite entries, no overflow, and no underflow
        // that would spoil the rank-rule norm. It also refuses an all-zero `y`.
        let pass1 = |col: &[f64]| {
            let ss = sum_sq(col);
            sq_in_range(ss).then(|| (sum(col) / nf, math::sqrt(ss)))
        };
        let (my, _) = pass1(y)?;
        let mut d = alloc::vec![0.0; n * q];
        let mut means: Vec<Dd> = alloc::vec![(0.0, 0.0); p];
        let mut norms = alloc::vec![0.0; q];
        for (k, j) in (0..p).filter(|&j| j != c).enumerate() {
            let col = &x[j * n..(j + 1) * n];
            let (mj, nj) = pass1(col)?;
            let dk = &mut d[k * n..(k + 1) * n];
            for (o, a) in dk.iter_mut().zip(col) {
                *o = a - mj;
            }
            means[j] = (mj, sum(dk) / nf);
            norms[k] = nj;
        }
        let mut yd: Vec<f64> = y.iter().map(|a| a - my).collect();
        let ey = sum(&yd) / nf;
        let col = |k: usize| &d[k * n..(k + 1) * n];
        let e = |k: usize| means[if k < c { k } else { k + 1 }].1;
        // `b` holds `g` until the solve below.
        let mut g = alloc::vec![0.0; q * q];
        let mut b = alloc::vec![0.0; q];
        for i in 0..q {
            for k in 0..=i {
                let gik = dot(col(i), col(k)) - nf * e(i) * e(k);
                g[i + k * q] = gik;
                g[k + i * q] = gik;
            }
            b[i] = dot(col(i), &yd) - nf * e(i) * ey;
        }
        let g0 = g.clone();
        cholesky(&mut g, q).ok()?;
        let tss = sum_sq(&yd) - nf * ey * ey;
        // A constant `y` whose mean does not round exactly gives 0 here.
        if tss.is_nan() || tss <= 0.0 {
            return None;
        }
        if (0..q).any(|k| g[k + k * q] < 2.0 * RANK_TOL * norms[k]) {
            return None;
        }
        // G⁻¹ column by column, for the SEs and κ₁(C) = ‖C‖₁‖C⁻¹‖₁,
        // C = S G S, S = diag(1/√G_kk).
        let mut inv = alloc::vec![0.0; q * q];
        for k in 0..q {
            let ck = &mut inv[k * q..(k + 1) * q];
            ck[k] = 1.0;
            solve_lower(&g, q, ck).ok()?;
            solve_lower_t(&g, q, ck).ok()?;
        }
        let sd: Vec<f64> = (0..q).map(|k| math::sqrt(g0[k + k * q])).collect();
        let norm1 = |a: &[f64], f: &dyn Fn(f64, f64) -> f64| {
            (0..q)
                .map(|k| {
                    (0..q)
                        .map(|i| f(a[i + k * q], sd[i] * sd[k]).abs())
                        .sum::<f64>()
                })
                // `f64::max` would drop a NaN column sum.
                .fold(0.0, |m, s| if s.is_nan() || s > m { s } else { m })
        };
        let kappa = norm1(&g0, &|a, s| a / s) * norm1(&inv, &|a, s| a * s);
        if kappa.is_nan() || kappa > KAPPA_MAX {
            return None;
        }
        let xy = b.clone();
        solve_lower(&g, q, &mut b).ok()?;
        solve_lower_t(&g, q, &mut b).ok()?;
        // Residuals y' − e₀ − Σ d_k b_k in place, e₀ = e_y − Σ e_k b_k.
        let e0 = ey - (0..q).map(|k| e(k) * b[k]).sum::<f64>();
        yd.iter_mut().for_each(|r| *r -= e0);
        for (k, &bk) in b.iter().enumerate() {
            for (r, dk) in yd.iter_mut().zip(col(k)) {
                *r -= dk * bk;
            }
        }
        let rss = sum_sq(&yd);
        // Residuals near 1e-160 and below have squares that underflow; the QR
        // takes √RSS from `norm2`.
        if !sq_in_range(rss) {
            return None;
        }
        // A near-perfect fit. With u = ε√(T/RSS), the QR's SE is off by about
        // u, what rounding the inputs already causes; here the RSS of the
        // computed `b` also carries ‖X δb‖² ≈ κ₁ε²T, which adds about κ₁u²/2.
        // κ₁u > 1 goes to the QR, so that term stays below the QR's own.
        if rss < (kappa * f64::EPSILON) * (kappa * f64::EPSILON) * tss {
            return None;
        }
        let df = (n - p) as f64;
        let sigma = math::sqrt(rss / df);
        let mut coef = alloc::vec![0.0; p];
        let mut se = alloc::vec![0.0; p];
        for (k, j) in (0..p).filter(|&j| j != c).enumerate() {
            coef[j] = b[k];
            se[j] = sigma * math::sqrt(inv[k + k * q]);
        }
        coef[c] = intercept_shift(&coef, c, v, (my, ey), &means);
        let mut z = alloc::vec![0.0; q + 1];
        for (k, zk) in z[1..].iter_mut().enumerate() {
            let (mj, ej) = means[if k < c { k } else { k + 1 }];
            *zk = mj + ej;
        }
        solve_lower(&g, q, &mut z[1..]).ok()?;
        z[0] = 1.0 / math::sqrt(nf);
        se[c] = sigma * (norm2(&z) / v.abs());
        let t: Vec<f64> = coef.iter().zip(&se).map(|(b, s)| b / s).collect();
        let pv = t.iter().map(|&t| t_p(t, df, Sidedness::TwoSided)).collect();
        Some(Ols {
            coef,
            se,
            t,
            p_values: pv,
            df_resid: df,
            sigma,
            // The explained sum of squares is b'X'y.
            r_squared: r_squared(rss / tss, || dot(&b, &xy) / tss),
            x: x.to_vec(),
            y: y.to_vec(),
            rss,
            rnorm: math::sqrt(rss),
        })
    }

    /// The Householder QR fit of [`Ols::fit`], for any input that passed its
    /// length and `n > p` checks.
    pub(super) fn qr_fit(x: &[f64], m: usize, p: usize, y: &[f64]) -> Result<Ols, StatError> {
        let (xc, yc) = (x.to_vec(), y.to_vec());
        // `v·0` is NaN exactly for a NaN or ±∞ entry, so one sum finds both.
        if xc.iter().chain(&yc).fold(0.0, |s, v| s + v * 0.0).is_nan() {
            if xc.iter().chain(&yc).any(|v| v.is_infinite()) {
                return Err(StatError::DomainError("ols: x or y has ±∞"));
            }
            // The QR would read NaN as rank deficiency, so a NaN fit skips it.
            let nans = alloc::vec![f64::NAN; p];
            return Ok(Ols {
                coef: nans.clone(),
                se: nans.clone(),
                t: nans.clone(),
                p_values: nans,
                df_resid: (m - p) as f64,
                sigma: f64::NAN,
                r_squared: f64::NAN,
                x: xc,
                y: yc,
                rss: f64::NAN,
                rnorm: f64::NAN,
            });
        }
        let mut norms = alloc::vec![0.0; p];
        rank_norms(&xc, m, &mut norms);
        // The first constant column `c` and its value `v`: the model spans the
        // intercept, so R² is centred and the fit can run on centred columns.
        let konst = xc
            .chunks_exact(m)
            .position(is_constant)
            .map(|c| (c, xc[c * m]));
        // y − ȳ, for the total sum of squares and as the centred y.
        let (ybar, yd): (f64, Vec<f64>) = match konst {
            Some(_) => {
                let b = mean(&yc)?;
                (b, yc.iter().map(|v| v - b).collect())
            }
            None => (0.0, Vec::new()),
        };
        let tss_vec: &[f64] = if konst.is_some() { &yd } else { &yc };
        let tss = sum_sq(tss_vec);
        let tnorm = norm2_from(tss, tss_vec);
        // Centred entries stay below 2⁹⁹⁶ and every mean within `two_prod`'s
        // range when all norms are below 2⁹⁹⁵.
        let center =
            konst.filter(|_| norms.iter().all(|&s| s < TWO_PROD_MAX) && norm2(&yc) < TWO_PROD_MAX);
        let mut means = alloc::vec![0.0; p];
        let mut design = xc.clone();
        if let Some((c, _)) = center {
            for (j, col) in design.chunks_exact_mut(m).enumerate() {
                if j != c {
                    means[j] = mean(col)?;
                    col.iter_mut().for_each(|v| *v -= means[j]);
                }
            }
        }
        let f = Qr::from_scanned(design, m, p, norms)?;
        // Qᵀy: R·coef = its first p entries, the residual norm is that of the
        // others.
        let mut r = if center.is_some() { yd } else { yc.clone() };
        f.apply_qt(&mut r)?;
        let mut coef = r[..p].to_vec();
        f.solve_r(&mut coef);
        let res = &r[p..];
        let rss = sum_sq(res);
        let rnorm = norm2_from(rss, res);
        let df = (m - p) as f64;
        let sigma = if sq_in_range(rss) {
            math::sqrt(rss / df)
        } else {
            rnorm / math::sqrt(df)
        };
        let row_norms = f.rinv_row_norms();
        let mut se: Vec<f64> = row_norms.iter().map(|(w, up)| sigma * w * up).collect();
        if let Some((c, v)) = center {
            // x b = x' b' with x'_j = x_j − m_j: b_c = b'_c + (ȳ − Σ b_j m_j)/v.
            let pairs: Vec<Dd> = means.iter().map(|&mj| (mj, 0.0)).collect();
            coef[c] += intercept_shift(&coef, c, v, (ybar, 0.0), &pairs);
            // Var(b_c) = σ² tᵀ(RᵀR)⁻¹t = σ²‖R⁻ᵀt‖², t = e_c − Σ (m_j/v) e_j,
            // by forward substitution on v·t, which cannot overflow.
            let mut z: Vec<f64> = (0..p).map(|j| if j == c { v } else { -means[j] }).collect();
            f.solve_rt(&mut z);
            se[c] = sigma * (norm2(&z) / v.abs());
        }
        let t: Vec<f64> = coef.iter().zip(&se).map(|(b, s)| b / s).collect();
        let pv = t.iter().map(|&t| t_p(t, df, Sidedness::TwoSided)).collect();
        let share = |norm: f64| (norm / tnorm) * (norm / tnorm);
        let rest = if sq_in_range(rss) && sq_in_range(tss) {
            rss / tss
        } else {
            share(rnorm)
        };
        // An uncentred QR of a design with a constant column has the mean of
        // `y` in the first p entries too.
        let r_squared = r_squared(rest, || {
            if konst.is_some() && center.is_none() {
                1.0 - rest
            } else {
                share(norm2(&r[..p]))
            }
        });
        Ok(Ols {
            coef,
            se,
            t,
            p_values: pv,
            df_resid: df,
            sigma,
            r_squared,
            x: xc,
            y: yc,
            rss,
            rnorm,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::Ols;
    use crate::error::StatError;
    use alloc::vec::Vec;
    use serde::Deserialize;
    use std::string::String;

    fn fixture<T: for<'de> Deserialize<'de>>(name: &str) -> T {
        let p = std::format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
        serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
    }

    #[derive(Deserialize)]
    struct RFixture {
        cases: Vec<RCase>,
    }

    #[derive(Deserialize)]
    struct RCase {
        kind: String,
        n: usize,
        p: usize,
        x: Vec<Option<f64>>,
        y: Vec<Option<f64>>,
    }

    /// The R fixture designs with an intercept take the fast path, the one
    /// through the origin does not; a near-collinear design (κ₁ near 1e11)
    /// that the QR fits takes the QR.
    #[test]
    fn both_paths_are_reached() {
        let f: RFixture = fixture("htest_ols.json");
        let mut fast = 0;
        for c in f.cases.iter().filter(|c| c.kind != "nan") {
            let x: Vec<f64> = c.x.iter().map(|v| v.unwrap()).collect();
            let y: Vec<f64> = c.y.iter().map(|v| v.unwrap()).collect();
            let got = Ols::fast_fit(&x, c.n, c.p, &y).is_some();
            assert_eq!(got, c.kind != "noint", "{}", c.kind);
            fast += usize::from(got);
        }
        assert_eq!(fast, 3);
        let n = 12;
        let t = (0..n).map(|i| i as f64);
        let x: Vec<f64> = core::iter::repeat_n(1.0, n)
            .chain(t.clone())
            .chain(t.map(|v| v + if v % 2.0 == 0.0 { 1e-5 } else { -1e-5 }))
            .collect();
        let y: Vec<f64> = (0..n).map(|i| (i * i % 7) as f64).collect();
        assert!(Ols::fast_fit(&x, n, 3, &y).is_none());
        assert!(Ols::fit(&x, n, 3, &y).is_ok());
    }

    #[derive(Deserialize)]
    struct Weird {
        name: String,
        n: usize,
        p: usize,
        x: Vec<u64>,
        y: Vec<u64>,
        exact: serde_json::Value,
    }

    /// Every output of a fit, as bits.
    fn bits(r: &Result<Ols, StatError>) -> Result<Vec<u64>, StatError> {
        let o = r.as_ref().map_err(Clone::clone)?;
        let scalars = [o.df_resid, o.sigma, o.r_squared, o.rss, o.rnorm];
        Ok([&o.coef, &o.se, &o.t, &o.p_values]
            .into_iter()
            .flatten()
            .chain(&scalars)
            .chain(&o.x)
            .chain(&o.y)
            .map(|v| v.to_bits())
            .collect())
    }

    /// The odd designs of `htest_ols_weird.json` (`scripts/gen_oracle.py
    /// htest_ols_weird`): a fit on the fast path meets the exact least-squares
    /// answer within 1e-12 relative (1e-12 absolute where it is 0) on the
    /// coefficients, SEs and R²; a fit that falls back is the QR fit, bit for
    /// bit, error or not.
    #[test]
    fn weird_designs() {
        let ws: Vec<Weird> = fixture("htest_ols_weird.json");
        let close = |what: &str, got: f64, want: f64| {
            let tol = if want == 0.0 {
                1e-12
            } else {
                1e-12 * want.abs()
            };
            assert!(
                (got - want).abs() <= tol,
                "{what}: got {got:e}, want {want:e}"
            );
        };
        let (mut fast, mut back) = (0, 0);
        for w in &ws {
            let x: Vec<f64> = w.x.iter().map(|&b| f64::from_bits(b)).collect();
            let y: Vec<f64> = w.y.iter().map(|&b| f64::from_bits(b)).collect();
            // `fast_fit` assumes the length and `n > p` checks of `fit`.
            let Some(f) = (w.n > w.p)
                .then(|| Ols::fast_fit(&x, w.n, w.p, &y))
                .flatten()
            else {
                let qr = if w.n > w.p {
                    Ols::qr_fit(&x, w.n, w.p, &y)
                } else {
                    Ols::fit(&x, w.n, w.p, &y)
                };
                assert_eq!(bits(&Ols::fit(&x, w.n, w.p, &y)), bits(&qr), "{}", w.name);
                back += 1;
                continue;
            };
            let num = |k: &str| -> Vec<f64> {
                w.exact[k]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_f64().unwrap())
                    .collect()
            };
            for (j, (g, e)) in f.coef.iter().zip(num("coef")).enumerate() {
                close(&std::format!("{} coef[{j}]", w.name), *g, e);
            }
            for (j, (g, e)) in f.se.iter().zip(num("se")).enumerate() {
                close(&std::format!("{} se[{j}]", w.name), *g, e);
            }
            close(
                &std::format!("{} r2", w.name),
                f.r_squared,
                w.exact["r2"].as_f64().unwrap(),
            );
            fast += 1;
        }
        assert_eq!((fast, back), (11, 35));
    }
}
