use super::positive_quantile;
use crate::dd::{dd_add, dd_div, dd_mul, two_prod, two_sum};
use crate::dist::draws::{DIRECT_FROM, gamma_draw, ln_gamma_pair_draw};
use crate::dist::{Bound, ContinuousCdf, ContinuousDensity, Distribution, Sampler};
use crate::error::StatError;
use crate::math::{self, TWO_64, ln_ratio, positive_normal, pow2};
use crate::rng::RandomSource;
use crate::special::elementary::ln_1m_exp;
use crate::special::incomplete::{
    BetaConst, const_or_new, f_sf_sum, inv_x_beta, ln_a_beta, ln_beta_const, ln_beta_reg_small_z,
    stored_beta_const,
};
use crate::special::inverse::{
    as109_seed, beta_root, bracketed_newton, cut_ln_mass, norm_quantile, polish_root,
};
use crate::special::saddle::{BetaPoint, log1pmx};

/// For a `FisherF` density `(c/x)·e^{t}` whose `c/x` overflows at a
/// subnormal `x`: `(c/(2⁶⁴·x), t + 64·ln 2)` (`2⁶⁴·x` is exact; `64·ln 2`
/// carries only the rounding of `ln 2`, 1.5e-15 absolute) where its `t`
/// is smaller in size than the log density `ln f`, so it rounds less than
/// `exp` of that log would, `|ln f|·ε` relative (5.6e-14 at `F(0.032,
/// 4.7e-6).pdf(1.1e-313)` ≈ 2e302). Otherwise `(∞, t)`, which sends
/// `density` to that `exp`.
fn over_x_scaled(c: f64, x: f64, t: f64) -> (f64, f64) {
    let (q, t1) = (c / (x * TWO_64), t + 64.0 * core::f64::consts::LN_2);
    if t1.abs() < (math::log(q) + t1).abs() {
        (q, t1)
    } else {
        (f64::INFINITY, t)
    }
}

/// Fisher–Snedecor F distribution `F(dfn, dfd)`.
///
/// Convention: `dfn` numerator df, `dfd` denominator df (both `> 0`). Mean
/// defined for `dfd>2`, variance `dfd>4`. CDF
/// `I_{dfn·x/(dfd+dfn·x)}(dfn/2, dfd/2)`; sf `I_{dfd/(dfd+dfn·x)}(dfd/2, dfn/2)`,
/// with both arguments formed directly and passed together to the
/// incomplete-beta kernel, which runs on the side whose argument is below its
/// reflection point; the other side is 1 minus it. At an even `dfn ≤ 120` the sf
/// is a finite sum (`beta_reg`'s integer-shape sum); at `dfn = 1` it is
/// `2·P(T > √x)`, `T` Student t on `dfd` df.
/// Quantile = Schwarzian–Newton steps on the incomplete beta (`beta_root`), the
/// tail that is smaller; where those give no root, the AS 109 beta seed (when
/// `dfn/2 > 1` and `dfd/2 > 1`, else Wilson–Hilferty) and a bracketed Newton
/// solve on `ln cdf` or `ln sf`.
/// Matches `scipy.stats.f(dfn, dfd)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FisherF {
    dfn: f64,
    dfd: f64,
    /// `stored_beta_const(dfn/2, dfd/2)`.
    k: BetaConst,
}

impl FisherF {
    /// Construct `F(dfn, dfd)` with both `> 0`.
    ///
    /// # Errors
    /// `DomainError` if either df is non-finite or below `f64::MIN_POSITIVE` (subnormal, zero or negative).
    ///
    /// ```
    /// use commonstats::dist::continuous::FisherF;
    /// use commonstats::dist::ContinuousCdf;
    /// let f = FisherF::new(5.0, 10.0).unwrap();
    /// assert!(f.cdf(1.0) > 0.0 && f.cdf(1.0) < 1.0);
    /// assert!(FisherF::new(0.0, 10.0).is_err());
    /// ```
    #[inline]
    pub fn new(dfn: f64, dfd: f64) -> Result<Self, StatError> {
        if !positive_normal(dfn) || !positive_normal(dfd) {
            return Err(StatError::DomainError(
                "FisherF: dfn and dfd must be finite and ≥ f64::MIN_POSITIVE (normal)",
            ));
        }
        let k = stored_beta_const(0.5 * dfn, 0.5 * dfd);
        Ok(FisherF { dfn, dfd, k })
    }
}

impl Distribution for FisherF {
    fn support_min(&self) -> Bound {
        Bound::Finite(0.0)
    }
    fn support_max(&self) -> Bound {
        Bound::PosInfinity
    }
    fn mean(&self) -> Option<f64> {
        if self.dfd > 2.0 {
            Some(self.dfd / (self.dfd - 2.0))
        } else {
            None
        }
    }
    /// `2·(n/(n−2))²·(((n−2)/(n−4))/m + 1/(n−4))`, `m` = `dfn`, `n` = `dfd`: ratios only, so no
    /// intermediate leaves the f64 range unless the variance does.
    fn variance(&self) -> Option<f64> {
        let (m, n) = (self.dfn, self.dfd);
        if n > 4.0 {
            let f = n / (n - 2.0);
            Some(2.0 * f * f * ((n - 2.0) / (n - 4.0) / m + 1.0 / (n - 4.0)))
        } else {
            None
        }
    }
    /// The root of the same sum, with `√m` divided out for `m < 1`, where the sum can overflow.
    fn sd(&self) -> Option<f64> {
        let (m, n) = (self.dfn, self.dfd);
        if n > 4.0 {
            let c = m.min(1.0);
            let v = (n - 2.0) / (n - 4.0) / m.max(1.0) + c / (n - 4.0);
            Some(n / (n - 2.0) * math::sqrt(2.0 * v) / math::sqrt(c))
        } else {
            None
        }
    }
}

impl ContinuousDensity for FisherF {
    /// `y^a·z^b/(x·B(a, b))` with `(y, z)` from `beta_args`, `a = dfn/2`, `b =
    /// dfd/2`: the incomplete beta prefactor `y^a·z^b/B(a, b) = m·e^{e}`
    /// (`brcomp`, with `λ = a − (a + b)·y = a·(1 − x)·z`), as
    /// `value_of_parts(m/x, e)`. `exp` of `log_density` would carry the
    /// rounding of that log's terms and of `ln x`. Where `y` or `z` is
    /// subnormal (their bits are lost) or `m/x` is not normal, the log
    /// density's own split `q·e^{t}`, `q` the factor `1/x` (`s/x` for the
    /// half-df `s < 1` whose `ln s` cancels against `−ln x`) that `exp` of the
    /// log would round with the size of `ln x`: for `dfn, dfd < 16`,
    /// `small_df_upper` or `small_df_lower`; for one `≥ 16`, `mixed_parts`.
    /// With both `≥ 16`, and where `q` is not normal, `exp` of `log_density`.
    /// At `x = 0` it is the limit (`density_at_zero`).
    fn density(&self, x: f64) -> f64 {
        if x < 0.0 {
            return 0.0;
        }
        if x == 0.0 {
            return self.density_at_zero();
        }
        if let Some((m, e)) = self.prefactor(x) {
            let s = m / x;
            if positive_normal(s) {
                return crate::special::incomplete::value_of_parts(s, e);
            }
        }
        let consts = self.ln_density_consts();
        if x < f64::INFINITY {
            let (a, b) = (0.5 * self.dfn, 0.5 * self.dfd);
            let u = self.u_at(x);
            let split = if a < 8.0 && b < 8.0 {
                Some(if u >= 1.0 {
                    self.small_df_upper(consts.2, x, u, self.ln_1pu(x, u))
                } else {
                    self.small_df_lower(x, u)
                })
            } else if a < 8.0 || b < 8.0 {
                let (small, t) = self.mixed_parts(consts.0, x, u);
                Some((small.min(1.0) / x, t))
            } else {
                None
            };
            if let Some((q, t)) = split {
                if positive_normal(q) {
                    return crate::special::incomplete::value_of_parts(q, t);
                }
            }
        }
        math::exp(self.log_density_with(consts, x))
    }
    fn log_density(&self, x: f64) -> f64 {
        // One evaluation: form only the constants the small-df branch at `x`
        // reads (`c₂` for `u ≥ 1`, else `k` and `c₁`), not all three as the
        // solvers do once per solve. For `u < 1` and `dfn < 1`, `1/(x·B(a, b))`
        // from `inv_x_beta` in place of `k`: at a tiny `dfn`, `k ≈ ln a` and
        // `(a − 1)·ln x` are each hundreds and cancel.
        let (a, b) = (0.5 * self.dfn, 0.5 * self.dfd);
        if a < 8.0 && b < 8.0 && x > 0.0 && x < f64::INFINITY {
            let u = self.u_at(x);
            if u >= 1.0 {
                let (q, t) = self.small_df_upper(self.small_df_c2(b), x, u, self.ln_1pu(x, u));
                return math::log(q) + t;
            }
            if let Some(s) = inv_x_beta(a, b, x) {
                return math::log(s) + a * self.ln_u(x, u) - (a + b) * libm::log1p(u);
            }
            let k = ln_beta_const(self.k, a, b);
            return self.log_density_with((k, a * math::log(self.dfn / self.dfd), f64::NAN), x);
        }
        self.log_density_with(self.ln_density_consts(), x)
    }
}

impl FisherF {
    /// The density's limit as `x → 0⁺`: `∞` for `dfn < 2`, `1` for `dfn = 2`
    /// (`(2/dfd)/B(1, dfd/2)`), `0` for `dfn > 2`. Matches R `df(0, dfn, dfd)`.
    fn density_at_zero(&self) -> f64 {
        if self.dfn < 2.0 {
            f64::INFINITY
        } else if self.dfn == 2.0 {
            1.0
        } else {
            0.0
        }
    }
    /// `(m, e)` with `y^a·z^b/B(a, b) = m·e^{e}` at `x > 0` (`brcomp`, see
    /// `density`; for `a, b ≥ 8` `brcomp_saddle`, which keeps this `λ`, formed
    /// from `x`, over the rounded `y` and `z`); `None` at `x = ∞` and where
    /// `y` or `z` is subnormal.
    fn prefactor(&self, x: f64) -> Option<(f64, f64)> {
        if x == f64::INFINITY {
            return None;
        }
        let (y, z) = self.beta_args(x);
        if y < f64::MIN_POSITIVE || z < f64::MIN_POSITIVE {
            return None;
        }
        let (a, b) = (0.5 * self.dfn, 0.5 * self.dfd);
        // `(1 − x)·z` first: it is about `−dfd/dfn` where `a·(1 − x)` overflows.
        let lambda = a * ((1.0 - x) * z);
        Some(if a.min(b) >= 8.0 {
            crate::special::incomplete::brcomp_saddle(a, b, y, z, lambda)
        } else {
            crate::special::incomplete::brcomp(self.k, a, b, y, z, lambda, true)
        })
    }
    /// The `x`-free terms of `log_density`, formed once per quantile solve:
    /// `(k, c₁, c₂)` for the branch `log_density_with` takes, with `a = dfn/2`,
    /// `b = dfd/2`. Both `< 8`: `(−ln B(a, b), a·ln(dfn/dfd), −ln B(a, b) −
    /// ln b)`, the last from `small_df_c2`. Both `≥ 8`:
    /// `(½·ln(ab/((a + b)·2π)) − bcorr(a, b), ln x₀, ln y₀)`, `x₀ = a/(a + b)`,
    /// `y₀ = b/(a + b)`. One `≥ 8`, `s` the smaller half-df and `l` the larger:
    /// `(−ln B(a, b) − s·ln l, 0, 0)`, `O(s²/l)` apart from `ln Γ(s)`, less
    /// `ln s` where `s < 1` (see `log_density_with`).
    fn ln_density_consts(&self) -> (f64, f64, f64) {
        let (a, b) = (0.5 * self.dfn, 0.5 * self.dfd);
        if a < 8.0 && b < 8.0 {
            (
                ln_beta_const(self.k, a, b),
                a * math::log(self.dfn / self.dfd),
                self.small_df_c2(b),
            )
        } else {
            self.ln_density_consts_large_df()
        }
    }
    /// `ln_density_consts` where `dfn` or `dfd` is `≥ 16`, out of line as
    /// `log_density_large_df`.
    #[inline(never)]
    fn ln_density_consts_large_df(&self) -> (f64, f64, f64) {
        let (a, b) = (0.5 * self.dfn, 0.5 * self.dfd);
        if a >= 8.0 && b >= 8.0 {
            (
                ln_beta_const(self.k, a, b),
                -libm::log1p(b / a),
                -libm::log1p(a / b),
            )
        } else {
            let (scale, rho) = const_or_new(self.k, a, b);
            let s = a.min(b).min(1.0);
            (math::log(scale / s) + rho, 0.0, 0.0)
        }
    }
    /// `log_density` given `consts = ln_density_consts()`. The density is
    /// `y^a·z^b/(x·B(a, b))` with `u = dfn·x/dfd`, `y = u/(1 + u)`,
    /// `z = 1/(1 + u)`, `a = dfn/2`, `b = dfd/2`. Its log is the sum of terms
    /// of size `a·ln` and `b·ln` whose total is `O(ln a + ln b)`, so a direct
    /// sum carries `ε·a·|ln|` (2e5 absolute at `dfn = 1e20`). Hence, by the
    /// sizes of `a` and `b`:
    ///
    /// - both `< 8`, `u ≥ 1`: `ln(b/x) + a·ln y + b·ln z + c₂` (`small_df_upper`).
    ///   With `b/x = a/u ≤ a`, every term but the bounded `c₂` is at most
    ///   `ln 8`, so none cancels: the sum of the next item's terms does where a
    ///   tiny `dfd` makes `a·ln(dfn/dfd)`, `(a − 1)·ln x` and `−ln B` each
    ///   thousands (`F(15.99, 1e-300)`, `x = 6e-294`, `ln f = −16.3`);
    /// - both `< 8`, `u < 1`: `a·ln(dfn/dfd) + (a − 1)·ln x − (a + b)·ln(1 +
    ///   u) − ln B`; where those terms exceed 16 in size, `ln m + e − ln x`
    ///   with `m·e^{e}` the `brcomp` prefactor `density` uses, if formed;
    /// - both `≥ 8`: the saddle-point form of `brcomp` (DiDonato & Morris 1992):
    ///   `k + a·(ln(1 + e₁) − e₁) + b·(ln(1 + e₂) − e₂) − ln x` with
    ///   `1 + e₁ = y/x₀`, `1 + e₂ = z/y₀`. `a·e₁ + b·e₂ = 0`, and both are
    ///   formed from `λ = a − (a + b)·y = a·(1 − x)·z` without rounding `y`:
    ///   `e₁ = (x − 1)·z`, `e₂ = (dfn/dfd)·(1 − x)·z`. `ln(1 + e) − e` stays
    ///   `O(1)` in the bulk (`e ~ 1/√a`);
    /// - one `≥ 8` (say `a`): `ln Γ(a + b)/Γ(a) − b·ln a` is `O(b²/a)`
    ///   (`beta_const`), so the density is written with `a·z` in place
    ///   of `z`, which is `dfn/(2(1 + u))`, the scale-free `dfd/(2x)` as
    ///   `dfn → ∞` (the `dfd/χ²_dfd` limit). `a·ln y` is `−a·ln(1 + 1/u)`, and
    ///   `−dfd/(2x)` where `u ≥ 1e17`. The mirror for large `b`. For `b < 1` the
    ///   `−ln Γ(b) = ln b − ln Γ(1 + b)` of `ln B` is split so that `ln b` and
    ///   `−ln x` enter as one `ln(b/x)`: at a tiny `b` they are each hundreds
    ///   and cancel (`F(16, 1e-100)`, `x = 5.7e-100`, `ln f = −2.5`).
    #[inline(always)]
    fn log_density_with(&self, (k, c1, c2): (f64, f64, f64), x: f64) -> f64 {
        if x == 0.0 {
            return math::log(self.density_at_zero());
        }
        if x < 0.0 || x == f64::INFINITY {
            return f64::NEG_INFINITY;
        }
        let (m, n) = (self.dfn, self.dfd);
        let (a, b) = (0.5 * m, 0.5 * n);
        let r = m / n;
        let u = self.u_at(x);
        if a < 8.0 && b < 8.0 {
            let ln_kernel = self.ln_1pu(x, u);
            if u >= 1.0 {
                let (q, t) = self.small_df_upper(c2, x, u, ln_kernel);
                return math::log(q) + t;
            }
            let terms = [c1, (a - 1.0) * math::log(x), k];
            let sum = terms[0] + terms[1] - (a + b) * ln_kernel + terms[2];
            if terms.iter().map(|t| t.abs()).sum::<f64>() > 16.0 {
                if let Some((m, e)) = self.prefactor(x) {
                    return math::log(m) - math::log(x) + e;
                }
            }
            return sum;
        }
        self.log_density_large_df((k, c1, c2), x, r, u)
    }
    /// `ln(1 + u)` for `u = dfn·x/dfd` at finite `x > 0`. Where `u` overflows
    /// it is `ln u + log1p(1/u)`, and the last term is below 1e-308.
    fn ln_1pu(&self, x: f64, u: f64) -> f64 {
        if u.is_finite() {
            libm::log1p(u)
        } else {
            self.ln_u(x, u)
        }
    }
    /// `−ln B(dfn/2, dfd/2) − ln s` for `dfn, dfd < 16`, `s` one of the
    /// half-dfs, as one log, so that nothing cancels where a tiny `s` makes
    /// `−ln B ≈ ln s` large.
    fn small_df_c2(&self, s: f64) -> f64 {
        math::log(const_or_new(self.k, 0.5 * self.dfn, 0.5 * self.dfd).0 / s)
    }
    /// `(q, t)` with the density `q·e^{t}` for `dfn, dfd < 16` at `u ≥ 1`,
    /// given `c₂ = −ln B(a, b) − ln b` (`ln_density_consts`) and
    /// `ln_1pu = ln(1 + u)`: `y^a·z^b/(x·B) = (b/x)·e^{c₂ + a·ln y + b·ln z}`
    /// with `ln y = −log1p(1/u)` and `ln z = −ln(1 + u)`; `q` is `b/x` where
    /// that is normal, else 1 with `ln(b/x)` moved to `t`.
    fn small_df_upper(&self, c2: f64, x: f64, u: f64, ln_1pu: f64) -> (f64, f64) {
        let (a, b) = (0.5 * self.dfn, 0.5 * self.dfd);
        let t = c2 - a * libm::log1p(1.0 / u) - b * ln_1pu;
        let q = b / x;
        if q >= f64::MIN_POSITIVE {
            (q, t)
        } else {
            (
                1.0,
                t + math::log(self.dfd) - core::f64::consts::LN_2 - math::log(x),
            )
        }
    }
    /// `(q, t)` with the density `q·e^{t}` for `dfn, dfd < 16` at `u < 1`, the
    /// mirror of `small_df_upper`: `y^a·z^b/(x·B) = (a/x)·e^{c₂' + a·ln u −
    /// (a + b)·ln(1 + u)}`, `c₂' = −ln B(a, b) − ln a` (`small_df_c2(a)`),
    /// with `ln y = ln u − ln(1 + u)` and `ln z = −ln(1 + u)`. `a·ln u` is the
    /// density's own sensitivity to `dfn`, so its rounding stays within the
    /// conditioning; `exp` of the whole log would add that of `ln x`. `q` is
    /// `a/x` where that is normal, else 1 with `ln(a/x)` moved to `t`; where it
    /// overflows, see `over_x_scaled`.
    fn small_df_lower(&self, x: f64, u: f64) -> (f64, f64) {
        let (a, b) = (0.5 * self.dfn, 0.5 * self.dfd);
        let t = self.small_df_c2(a) + a * self.ln_u(x, u) - (a + b) * libm::log1p(u);
        let q = a / x;
        if q == f64::INFINITY {
            over_x_scaled(a, x, t)
        } else if q >= f64::MIN_POSITIVE {
            (q, t)
        } else {
            (
                1.0,
                t + math::log(self.dfn) - core::f64::consts::LN_2 - math::log(x),
            )
        }
    }
    /// `log_density_with` where `dfn` or `dfd` is `≥ 16`, given `r = dfn/dfd`
    /// and `u = r·x`; kept out of line so the small-df branch stays small.
    #[inline(never)]
    fn log_density_large_df(&self, (k, c1, c2): (f64, f64, f64), x: f64, r: f64, u: f64) -> f64 {
        let (a, b) = (0.5 * self.dfn, 0.5 * self.dfd);
        let ln_y = || self.ln_y(x, u);
        let ln_1pu = || self.ln_1pu(x, u);
        let ln_x = math::log(x);
        if a >= 8.0 && b >= 8.0 {
            // `ρ = e/(2 + e)` and `1/(1 − ρ) = 1 + e/2` for each `e`, from
            // `2 + e₁ = (1 + x + 2u)/(1 + u)` and `2 + e₂ = (2 + u + r)/(1 + u)`
            // (`r·x = u`), so the divisions do not chain.
            let d1 = 1.0 + x + 2.0 * u;
            let (t1, t2) = if d1 < f64::INFINITY {
                let d2 = 2.0 + u + r;
                let w = 0.5 / (1.0 + u);
                let (n1, n2) = (x - 1.0, r * (1.0 - x));
                (
                    log1pmx(n1 / d1, d1 * w, 2.0 * w * n1, c1, || ln_y() - c1),
                    log1pmx(n2 / d2, d2 * w, 2.0 * w * n2, c2, || -ln_1pu() - c2),
                )
            } else {
                // `x > 1` here, `1/u` is below 1e-308, and both `e` are far
                // outside the series range.
                let t = 1.0 / x;
                let (e1, e2) = ((1.0 - t) / (r + t), t - 1.0);
                (
                    log1pmx(1.0, 0.0, e1, c1, || ln_y() - c1),
                    log1pmx(1.0, 0.0, e2, c2, || -ln_1pu() - c2),
                )
            };
            return k + a * t1 + b * t2 - ln_x;
        }
        let (small, t) = self.mixed_parts(k, x, u);
        // `−ln x` plus, for a small half-df `s < 1`, the `ln s` that
        // `ln_density_consts` leaves out, as ln(s/x).
        if small >= 1.0 {
            return t - ln_x;
        }
        t + ln_ratio(small, x)
    }
    /// The mixed branch of `log_density_large_df` (one half-df `≥ 8`) as `(s,
    /// t)`, `s` the small half-df: the log density is `t − ln x`, or `t +
    /// ln(s/x)` for `s < 1` (`ln_density_consts` leaves `ln s` out
    /// there).
    fn mixed_parts(&self, k: f64, x: f64, u: f64) -> (f64, f64) {
        let (m, n) = (self.dfn, self.dfd);
        let (a, b) = (0.5 * m, 0.5 * n);
        if a >= 8.0 {
            // a·ln y = −a·log1p(1/u); a/u = dfd/(2x) exactly.
            let a_ln_y = if u >= 1e17 {
                -0.5 * n / x
            } else {
                a * self.ln_y(x, u)
            };
            // ln(a·z) = ln(dfn/(2(1 + u))), or ln(dfd/(2x)) where `1 + u`
            // overflows.
            let d = 1.0 + u;
            let ln_az = if d < f64::INFINITY {
                math::log(a / d)
            } else {
                ln_ratio(0.5 * n, x)
            };
            return (b, k + a_ln_y + b * ln_az);
        }
        // b·ln z = −b·log1p(u); b·u = dfn·x/2 exactly.
        let b_ln_z = if u <= 1e-17 {
            -0.5 * m * x
        } else {
            -b * self.ln_1pu(x, u)
        };
        // ln(b·y) = ln(dfn·x/(2(1 + u))), from logs where that is not normal;
        // `ln b + ln y` for `u ≥ 1`, where `y ≥ ½`.
        let ln_by = if u < 1.0 {
            let by = 0.5 * m * x / (1.0 + u);
            if by >= f64::MIN_POSITIVE {
                math::log(by)
            } else {
                math::log(0.5 * m) + math::log(x) - libm::log1p(u)
            }
        } else {
            math::log(b) + self.ln_y(x, u)
        };
        (a, k + a * ln_by + b_ln_z)
    }
    /// `u = dfn·x/dfd` as `(dfn/dfd)·x`, or `dfn·(x/dfd)` where the ratio
    /// overflows (`dfd < 1` there, so `x/dfd` neither underflows nor loses
    /// bits beyond those of `x`) while `u` can be small.
    fn u_at(&self, x: f64) -> f64 {
        let r = self.dfn / self.dfd;
        if r < f64::INFINITY {
            r * x
        } else {
            self.dfn * (x / self.dfd)
        }
    }
    /// `ln u` for `u = dfn·x/dfd` at finite `x > 0`, from the logs of its
    /// factors where `u` is subnormal, underflows or overflows.
    fn ln_u(&self, x: f64, u: f64) -> f64 {
        if positive_normal(u) {
            math::log(u)
        } else {
            math::log(self.dfn) - math::log(self.dfd) + math::log(x)
        }
    }
    /// `ln y = ln(u/(1 + u))` at finite `x > 0`.
    fn ln_y(&self, x: f64, u: f64) -> f64 {
        if u >= 1.0 {
            -libm::log1p(1.0 / u)
        } else {
            self.ln_u(x, u) - libm::log1p(u)
        }
    }
}

/// Below this, `FisherF` hands the incomplete-beta kernel the small one of
/// `y = dfn·x/(dfd + dfn·x)` and `z = 1 − y` as its argument: `I_z(dfd/2,
/// dfn/2)` in place of `I_y(dfn/2, dfd/2)` where `z` is below it, the mirror
/// where `y` is, and the wanted tail is that value or its complement. The
/// kernel's `x` is then the small value, not one within 1e-8 of 1. Measured
/// against mpmath, the unswapped call errs by up to 46 ulp in `ln sf` and
/// `ln cdf` (`F(7, 1e20).ln_sf(2)`, `F(1e20, 7).ln_cdf(0.5)`).
const FISHERF_SMALL_ARG: f64 = 1e-8;

/// `ln(1 − I_x(a, b))` from the kernel's `(m, e, complement)`, `y = 1 − x`:
/// `ln m + e` where it evaluated the complement directly, else
/// `log1p(−m·e^{e})`; the mirror of `ln_beta_reg`.
fn ln_beta_reg_complement(a: f64, b: f64, x: f64, y: f64) -> f64 {
    let (m, e, complement) = crate::special::incomplete::beta_reg_parts(a, b, x, y);
    crate::special::incomplete::ln_from_parts(m, e, complement)
}

impl ContinuousCdf for FisherF {
    fn cdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        if x == f64::INFINITY {
            return 1.0;
        }
        self.cdf_sf(x).0
    }
    fn sf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 1.0;
        }
        if x == f64::INFINITY {
            return 0.0;
        }
        if let Some(sf) = f_sf_sum(x, self.dfn, self.dfd) {
            return sf;
        }
        self.cdf_sf(x).1
    }
    /// `ln cdf(x)` for finite `x > 0`, the mirror of `ln_sf`: the leading term
    /// of `ln_beta_reg_small_z` when `y = dfn·x/(dfd + dfn·x)` is small enough for
    /// it (which covers a `y` that underflows), else `ln_beta_reg`. Where `y` is
    /// subnormal, `ln y = ln dfn + ln x − ln dfd`, dropping
    /// `ln(1 + dfn·x/dfd) ≈ y`; elsewhere `ln y` directly (`beta_args` keeps
    /// a normal `y` to full precision also from a subnormal `dfn·x`), which
    /// avoids the rounding of three large logs that nearly cancel. Where `z`
    /// is subnormal or underflows, `ln_1m_exp(ln sf)`, the mirror of `ln_sf`.
    /// `−∞` for `x ≤ 0`, `0` at `+∞`.
    fn ln_cdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return f64::NEG_INFINITY;
        }
        let (y, z) = self.beta_args(x);
        if z < f64::MIN_POSITIVE {
            return ln_1m_exp(self.ln_sf_kernel(x, y, z));
        }
        let (a, b) = (0.5 * self.dfn, 0.5 * self.dfd);
        let point = self.beta_point(x).map(BetaPoint::swap);
        self.ln_beta_tail((a, b), (y, z), point, a * x * z, || {
            if y >= f64::MIN_POSITIVE {
                math::log(y)
            } else {
                math::log(self.dfn) + math::log(x) - math::log(self.dfd)
            }
        })
    }
    /// `ln sf(x)`, for finite `x > 0` the leading term of `ln_beta_reg_small_z`
    /// when `z = dfd/(dfd + dfn·x)` is small enough for it (which covers a
    /// subnormal or underflowed `z`), else `ln_beta_reg`, which keeps the log of an
    /// sf below the normal range. `ln z = ln dfd − ln dfn − ln x` drops
    /// `ln(1 + dfd/(dfn·x)) ≈ z`. Where `y` is subnormal or underflows, the
    /// sf is `1 − cdf` with the cdf from `ln_cdf`, which takes `ln y` from
    /// `ln x` (`ln_1m_exp`): at a small `dfn` the cdf there is not
    /// small (`F(0.0015, 2058).cdf(1e-320)` ≈ 0.57), and the kernel, given the
    /// rounded or zero `y`, would read it as 0 and the sf as 1. `0` for
    /// `x ≤ 0`, `−∞` at `+∞`.
    fn ln_sf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        let (y, z) = self.beta_args(x);
        if y < f64::MIN_POSITIVE {
            return ln_1m_exp(self.ln_cdf(x));
        }
        self.ln_sf_kernel(x, y, z)
    }
    /// Exactly 1 at `p = ½` for equal df: `1/F` has the law of `F`, so the
    /// median is 1 and is returned without the search.
    fn quantile(&self, p: f64) -> Result<f64, StatError> {
        if p == 0.5 && self.dfn == self.dfd {
            return Ok(1.0);
        }
        positive_quantile(p, false, |t, upper| self.solve(t, upper))
    }
    /// Solved on the tail mass `q` itself for `q ≤ 0.5`; see `solve`.
    /// Exactly 1 at `q = ½` for equal df, as in `quantile`.
    fn isf(&self, q: f64) -> Result<f64, StatError> {
        if q == 0.5 && self.dfn == self.dfd {
            return Ok(1.0);
        }
        positive_quantile(q, true, |t, upper| self.solve(t, upper))
    }
}

/// Smaller half-df from which `FisherF` hands the kernel a double-double
/// argument (`beta_point`). Against mpmath the cdf and sf from the rounded `y`
/// and `z` are within 9e-15 for dfs of 50 to 600 and off by 3e-14 above; the
/// double-double costs a third more at df = 3000 and twice as much at 30.
const FISHERF_POINT_FROM: f64 = 250.0;

impl FisherF {
    /// `(cdf, sf)` at `x > 0`: `cdf = I_y(dfn/2, dfd/2)`, `sf = I_z(dfd/2, dfn/2)`
    /// with `(y, z)` from `beta_args`. As in `StudentT::halves`, both go to the
    /// incomplete-beta kernel, which evaluates the side below its reflection
    /// point `(a + 1)/(a + b + 2)` to full relative precision and gives the
    /// other as `1 −` it. Evaluating the sf from a `z` that rounds to 1 would
    /// lose all of a small cdf, and the cdf from a `y` that rounds to 1 all of
    /// a small sf. A subnormal `y` keeps only its remaining bits (11 at
    /// 1e-320), and the kernel's `y^{dfn/2}` carries their error times
    /// `dfn/2`: with a small `dfn` the cdf there is not small
    /// (`F(0.01, 10).cdf(1e-320)` ≈ 0.0245) and would be off at 6e-5, and a
    /// `y` that underflows would give 0 for `F(1, 10).cdf(5e-324)` ≈ 1.7e-162.
    /// So a subnormal `y` takes the cdf as `exp` of `ln_cdf`, which forms
    /// `ln y` from `ln x`, and the sf as `−expm1` of it; a subnormal `z` the
    /// mirror, through `ln_sf`. NaN for a NaN `x`.
    fn cdf_sf(&self, x: f64) -> (f64, f64) {
        let (y, z) = self.beta_args(x);
        if y < f64::MIN_POSITIVE {
            let ln_cdf = self.ln_cdf(x);
            return (math::exp(ln_cdf), -math::expm1(ln_cdf));
        }
        if z < f64::MIN_POSITIVE {
            let ln_sf = self.ln_sf(x);
            return (-math::expm1(ln_sf), math::exp(ln_sf));
        }
        let (a, b) = (0.5 * self.dfn, 0.5 * self.dfd);
        if let Some(point) = self.beta_point(x) {
            let (m, e, complement) = crate::special::incomplete::beta_reg_parts_at(a, b, point);
            return crate::special::incomplete::pq_from_parts(m, e, complement);
        }
        if z < FISHERF_SMALL_ARG {
            let (m, e, complement) =
                crate::special::incomplete::beta_reg_parts_with(self.k, b, a, z, y);
            let (sf, cdf) = crate::special::incomplete::pq_from_parts(m, e, complement);
            return (cdf, sf);
        }
        let (m, e, complement) =
            crate::special::incomplete::beta_reg_parts_with(self.k, a, b, y, z);
        crate::special::incomplete::pq_from_parts(m, e, complement)
    }
    /// `y`, `z` and `λ = a − (a + b)·y = a·(1 − x)·z`, `a = dfn/2`, `b =
    /// dfd/2`, as double-doubles from `x`, for both half-dfs ≥ `FISHERF_POINT_FROM`. The `y` and `z` of `beta_args`
    /// are each rounded, which moves `λ` by `(a + b)·ε` times the smaller one.
    /// `None` elsewhere, where a product leaves the range of `two_prod`, and
    /// where `y` is subnormal (its quotient has no low part).
    fn beta_point(&self, x: f64) -> Option<BetaPoint> {
        let (a, b) = (0.5 * self.dfn, 0.5 * self.dfd);
        let ax = a * x;
        if a.min(b) < FISHERF_POINT_FROM
            || !(1e-250..1e250).contains(&ax)
            || a.max(b).max(x) > 1e250
            || ax / (b + ax) < f64::MIN_POSITIVE
        {
            return None;
        }
        let ax = two_prod(a, x);
        let den = dd_add((b, 0.0), ax);
        let z = dd_div((b, 0.0), den);
        Some(BetaPoint {
            x: dd_div(ax, den),
            y: z,
            lambda: dd_mul(dd_mul(two_sum(1.0, -x), z), (a, 0.0)),
        })
    }
    /// `(y, z) = (dfn·x/(dfd + dfn·x), dfd/(dfd + dfn·x))` for finite `x > 0`,
    /// each by its own division, so `z = 1 − y` keeps full relative precision
    /// where it is small (and `y` where it is). Where `dfd + dfn·x` overflows
    /// with both terms finite, the ratios use half of each term, in forms
    /// monotone in `x`. Where `dfn·x`
    /// itself overflows, both ratios are taken with numerator and denominator
    /// divided by `x` (halved too if `dfn + dfd/x` overflows), which keeps them
    /// finite: for small `dfd` the sf there is not negligible
    /// (`F(10, 0.01).sf(1e308)` ≈ 0.028). Where `dfn·x` is subnormal or
    /// underflows, `y` is formed from `x·2^256` (exact) and scaled back, which
    /// rounds once, so a `y` in the normal range (`dfd` small) keeps full
    /// relative precision and a subnormal one is correctly rounded.
    fn beta_args(&self, x: f64) -> (f64, f64) {
        // 2^256 and 2^-256.
        const UP: f64 = pow2(256);
        const DOWN: f64 = pow2(-256);
        let (m, n) = (self.dfn, self.dfd);
        let nx = m * x;
        let d = n + nx;
        if d < f64::INFINITY {
            // `x < 2^52` wherever `dfn·x < 2^-1022` (`dfn` ≥ 2^-1074), so
            // `x·2^256` stays finite.
            let y = if nx >= f64::MIN_POSITIVE {
                nx / d
            } else {
                m * (x * UP) / d * DOWN
            };
            (y, n / d)
        } else if nx < f64::INFINITY {
            // `dfd + dfn·x` overflowed with both terms finite: halve them, which
            // is exact at this size and keeps the sum finite. Each ratio has its
            // varying term in one place only (`hx/(hn + hx)` rounds both and
            // can fall as x rises), so both stay monotone in x.
            let (hn, hx) = (0.5 * n, 0.5 * nx);
            (1.0 / (1.0 + hn / hx), hn / (hn + hx))
        } else {
            let u = n / x;
            let s = m + u;
            if s < f64::INFINITY {
                (m / s, u / s)
            } else {
                // Monotone in x as in the halved branch above.
                let (hm, hu) = (0.5 * m, 0.5 * u);
                (hm / (hm + hu), 1.0 / (1.0 + hm / hu))
            }
        }
    }
    /// `ln_sf` for the `(y, z)` of `beta_args(x)` with `y` not subnormal.
    /// `ln_cdf` calls it directly where `z` is subnormal, so the two never
    /// call each other in a cycle.
    fn ln_sf_kernel(&self, x: f64, y: f64, z: f64) -> f64 {
        let (a, b) = (0.5 * self.dfd, 0.5 * self.dfn);
        self.ln_beta_tail((a, b), (z, y), self.beta_point(x), a * y / x, || {
            math::log(self.dfd) - math::log(self.dfn) - math::log(x)
        })
    }
    /// `ln I_z(a, b)`, `y = 1 − z`, for `ln_sf_kernel` and `ln_cdf`: from
    /// `swapped`, the point of `I_y(b, a)`, where given. `bz` is `b·z` formed
    /// without underflow, `ln_z` the log of `z`.
    fn ln_beta_tail(
        &self,
        (a, b): (f64, f64),
        (z, y): (f64, f64),
        swapped: Option<BetaPoint>,
        bz: f64,
        ln_z: impl Fn() -> f64,
    ) -> f64 {
        if let Some(point) = swapped {
            let (m, e, complement) = crate::special::incomplete::beta_reg_parts_at(b, a, point);
            return crate::special::incomplete::ln_from_parts(m, e, complement);
        }
        if let Some(l) = ln_beta_reg_small_z(a, b, z, &ln_z) {
            return l;
        }
        if z < f64::MIN_POSITIVE {
            // `b·z ≤ 2` here, so for a large `a` the log is that of the leading
            // term of the series to about `2/a`, whatever the size of `b`.
            if a > 1e20 {
                return a * ln_z() - ln_a_beta(a, b);
            }
            // Here `b > 1e290` (else the series above applies), so
            // `I_z(a, b)` is its large-`b` limit `P(a, t)` with
            // `t = (b + (a − 1)/2)·z`. Plain `b·z` is off by `(a − 1)/(2b)`
            // relative (7e-9 in `ln sf` at `F(1e300, 1e295)`, x = 1e303).
            // The kernel would take a `z` of a few bits or 0
            // (`F(MAX, 1e-15).cdf(2.26)` would be 1).
            crate::special::incomplete::ln_gamma_p(a, bz * (1.0 + (a - 1.0) / (2.0 * b)))
        } else if y < FISHERF_SMALL_ARG {
            ln_beta_reg_complement(b, a, y, z)
        } else {
            crate::special::incomplete::ln_beta_reg_with(self.k, a, b, z, y)
        }
    }
    /// Root of `cdf(x) = target` (`upper = false`) or `sf(x) = target`
    /// (`upper = true`), `target ∈ (0, ½]`: `x = dfd·y/(dfn·z)` from the beta root
    /// `(y, z)` of `beta_root`. Where that has none, or `x` leaves the normal
    /// range, the seed is the AS 109 beta seed (Cran, Martin & Thomas 1977;
    /// Majumder & Bhattacharjee 1973 for its AS 64 part)
    /// mapped through `x = dfd·y/(dfn·(1 − y))` when `dfn/2 > 1` and `dfd/2 > 1`,
    /// else Wilson–Hilferty on `χ²(dfn)/dfn`; at tiny df the AS 109 seed lands far
    /// from the root, where the mass is flat in `ln x`. Then `bracketed_newton` in
    /// `ln x`, then `polish_root` where its bound says it can change the root.
    fn solve(&self, target: f64, upper: bool) -> f64 {
        let dfn = self.dfn;
        let (a, b) = (0.5 * dfn, 0.5 * self.dfd);
        if let Some((y, z)) = beta_root(a, b, self.k, target, upper) {
            let x = self.dfd / dfn * (y / z);
            if positive_normal(x) {
                return x;
            }
        }
        let mut x = if a > 1.0 && b > 1.0 {
            if upper {
                let z = as109_seed(b, a, target);
                self.dfd * (1.0 - z) / (dfn * z)
            } else {
                let y = as109_seed(a, b, target);
                self.dfd * y / (dfn * (1.0 - y))
            }
        } else {
            let z = if upper {
                -norm_quantile(target)
            } else {
                norm_quantile(target)
            };
            let h = 2.0 / (9.0 * dfn);
            let wh_base = 1.0 - h + z * math::sqrt(h);
            let chi_seed = dfn * (wh_base * wh_base * wh_base);
            chi_seed / dfn
        };
        if !x.is_finite() || x <= 0.0 {
            // WH fails for very small p, as in `Gamma::solve`. Fall back to the
            // leading series term I_y(a, b) ≈ y^a/(a·B(a, b)) → p, with
            // `y = dfn·x/(dfd + dfn·x) ≈ dfn·x/dfd`.
            let p = if upper { 1.0 - target } else { target };
            let ln_beta = crate::special::ln_beta(a, b);
            let log_y = (math::log(p) + math::log(a) + ln_beta) / a;
            x = (self.dfd / dfn * math::exp(log_y)).max(1e-300);
            if !x.is_finite() {
                x = 1e-6;
            }
        }
        // Both tails are power laws in x (`cdf ∝ x^{dfn/2}`, `sf ∝ x^{−dfd/2}`).
        let ln_mass = |x: f64| cut_ln_mass(if upper { self.ln_sf(x) } else { self.ln_cdf(x) });
        let consts = self.ln_density_consts();
        let x = bracketed_newton(x, target, upper, true, &ln_mass, &|x| {
            self.log_density_with(consts, x)
        });
        polish_root(
            x,
            target,
            upper,
            &|x| {
                let (cdf, sf) = self.cdf_sf(x);
                if upper { sf } else { cdf }
            },
            &|x| self.log_density(x),
        )
    }
}

/// Composition: a ratio of gammas, `(G₁/a)/(G₂/b)` with `a = dfn/2`,
/// `b = dfd/2`, `G₁ ~ Gamma(a)` drawn before `G₂ ~ Gamma(b)` (a variable number
/// of words, as the `Gamma` sampler). Unless both shapes are at least 0.1
/// (`DIRECT_FROM`) it forms the ratio in log form, so a draw is 0 or `+∞` only where the true draw
/// is below the smallest subnormal or beyond `f64::MAX`. Draws for one seed are
/// not coupled across the parameters; [`Sampler::sample_inverse_cdf`] is.
impl Sampler for FisherF {
    fn sample<R: RandomSource + ?Sized>(&self, rng: &mut R) -> f64 {
        let (a, b) = (0.5 * self.dfn, 0.5 * self.dfd);
        if a.min(b) >= DIRECT_FROM {
            return (gamma_draw(a, rng) / a) / (gamma_draw(b, rng) / b);
        }
        let (l1, l2) = ln_gamma_pair_draw(a, b, rng);
        math::exp((l1 - math::log(a)) - (l2 - math::log(b)))
    }
}
