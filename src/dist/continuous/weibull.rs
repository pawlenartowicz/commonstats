use super::exponential::ln_neg_expm1;
use super::{WEIBULL_DD_FROM, ln_gamma_1p, ln_terms_dd_region};
use crate::dd::{Dd, dd_add, dd_div, dd_mul, dd_neg, ln_dd, two_sum};
use crate::dist::draws::std_exp_draw;
use crate::dist::{Bound, ContinuousCdf, ContinuousDensity, Distribution, Sampler};
use crate::error::{StatError, check_prob};
use crate::math::{self, positive_normal, pow2};
use crate::rng::RandomSource;
use crate::special::incomplete::value_of_dd;

/// Weibull distribution with shape `k` and scale `λ`.
///
/// Convention: location 0. Density `(k/λ)(x/λ)^{k−1} e^{−(x/λ)^k}` for `x ≥ 0`;
/// sf exact `e^{−(x/λ)^k}`.
/// Moments use `Γ`. Matches `scipy.stats.weibull_min(k, scale=λ)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Weibull {
    shape: f64,
    scale: f64,
    ln_shape: f64,
    ln_scale: f64,
}

impl Weibull {
    /// Construct with `shape k > 0`, `scale λ > 0`.
    ///
    /// # Errors
    /// `DomainError` if either parameter is non-finite or below `f64::MIN_POSITIVE` (subnormal, zero or negative).
    ///
    /// ```
    /// use commonstats::dist::continuous::Weibull;
    /// use commonstats::dist::ContinuousCdf;
    /// let w = Weibull::new(1.5, 2.0).unwrap();
    /// assert!(w.cdf(2.0) > 0.0);
    /// assert!(Weibull::new(0.0, 2.0).is_err());
    /// ```
    pub fn new(shape: f64, scale: f64) -> Result<Self, StatError> {
        if !positive_normal(shape) || !positive_normal(scale) {
            return Err(StatError::DomainError(
                "Weibull: shape and scale must be finite and ≥ f64::MIN_POSITIVE (normal)",
            ));
        }
        Ok(Weibull {
            shape,
            scale,
            ln_shape: math::log(shape),
            ln_scale: math::log(scale),
        })
    }
}

impl Distribution for Weibull {
    fn support_min(&self) -> Bound {
        Bound::Finite(0.0)
    }
    fn support_max(&self) -> Bound {
        Bound::PosInfinity
    }
    /// `λ·Γ(1 + 1/k)`; `exp(ln λ + lnΓ(1 + 1/k))` where `Γ` alone overflows (`k` below about 0.0059).
    fn mean(&self) -> Option<f64> {
        let a = 1.0 + 1.0 / self.shape;
        let g = crate::special::gamma(a);
        Some(if g.is_finite() {
            self.scale * g
        } else {
            math::exp(self.ln_scale + crate::special::ln_gamma(a))
        })
    }
    /// `λ²·(Γ(1 + 2t) − Γ(1 + t)²)`, `t = 1/k` (`spread`).
    fn variance(&self) -> Option<f64> {
        let (w, d) = self.spread();
        // Not `w·w·d`: `w²` can leave the f64 range where the variance does not.
        Some(w * (w * d))
    }
    fn sd(&self) -> Option<f64> {
        let (w, d) = self.spread();
        Some(w * math::sqrt(d))
    }
}

impl Weibull {
    /// `(w, d)` with the variance `w²·d = λ²·(Γ(1 + 2t) − Γ(1 + t)²)`, `t = 1/k`. The difference cancels
    /// as `k` grows, so it is formed by region of `t`: for `t < 0.05` its
    /// Taylor series `t²·Σ cₙtⁿ⁻²` (`n = 2..19`, coefficients from mpmath,
    /// truncation below 3e-18 relative), with `w = λt` so that `t²` is never
    /// formed; for
    /// `0.05 ≤ t < 0.5` `Γ(1 + t)²·expm1(lnΓ(1 + 2t) − 2·lnΓ(1 + t))`; else
    /// (`k ≤ 2`) the plain difference. Within 6e-15 relative against mpmath at
    /// 1500 random `k` in [0.3, 10⁵] and at `k` up to 10⁸ (the switch points
    /// are where the forms' measured errors cross). Where `Γ(1 + 2t)` overflows,
    /// `d = 1` and `w` is `exp` of
    /// `ln λ + ½·(lnΓ(1 + 2t) + log1p(−Γ(1 + t)²/Γ(1 + 2t)))`.
    fn spread(&self) -> (f64, f64) {
        let t = 1.0 / self.shape;
        let d = if t < 0.05 {
            // Γ(1 + 2t) − Γ(1 + t)² = Σ_{n≥2} cₙtⁿ.
            const C: [f64; 18] = [
                1.644_934_066_848_226_4,
                -4.303_077_228_549_151,
                11.718_339_177_218_882,
                -26.531_419_164_640_12,
                57.676_112_859_609_745,
                -120.625_407_747_692_8,
                247.658_400_419_811_36,
                -502.649_810_616_349,
                1_013.655_309_006_847_1,
                -2_036.654_281_516_084_2,
                4_083.654_929_882_950_5,
                -8_178.654_766_845_38,
                16_369.654_755_395_653,
                -32_752.654_672_804_18,
                65_519.654_613_867_395,
                -131_054.654_562_423_79,
                262_125.654_524_255_14,
                -524_268.654_496_078_6,
            ];
            let p = C.iter().rev().fold(0.0, |acc, &c| acc * t + c);
            return (self.scale * t, p);
        } else if t < 0.5 {
            let (l1, l2) = (ln_gamma_1p(t), ln_gamma_1p(2.0 * t));
            let g1 = math::exp(l1);
            g1 * g1 * math::expm1(l2 - 2.0 * l1)
        } else {
            let g1 = crate::special::gamma(1.0 + t);
            crate::special::gamma(1.0 + 2.0 * t) - g1 * g1
        };
        // The plain difference is inf − inf = NaN once Γ(1 + t) overflows too.
        if d.is_nan() || d == f64::INFINITY {
            let lg2 = crate::special::ln_gamma(1.0 + 2.0 * t);
            if lg2 == f64::INFINITY {
                return (f64::INFINITY, 1.0);
            }
            let lg1 = crate::special::ln_gamma(1.0 + t);
            let ln_diff = lg2 + libm::log1p(-math::exp(2.0 * lg1 - lg2));
            return (math::exp(self.ln_scale + 0.5 * ln_diff), 1.0);
        }
        (self.scale, d)
    }
}

impl ContinuousDensity for Weibull {
    /// `exp` of the f64 log density where its log terms (`ln k`, `ln λ`,
    /// `(k − 1)·ln z`) are at most `WEIBULL_DD_FROM` = 45 in size; past it,
    /// `exp` of the log with those terms in double-double (`ln_density_dd`),
    /// since `exp` of a rounded log carries their rounding:
    /// `Weibull::new(0.000676875000945854, 1.0)?.density(6.903880816236993e-236)`
    /// (≈ 3.4e231) would be off by 1.3e-13 relative from the f64 log.
    fn density(&self, x: f64) -> f64 {
        if x < 0.0 {
            return 0.0;
        }
        if x == 0.0 {
            return if self.shape < 1.0 {
                f64::INFINITY
            } else if self.shape == 1.0 {
                self.shape / self.scale
            } else {
                0.0
            };
        }
        let (l, s) = self.ln_density_f64(x);
        if ln_terms_dd_region(l, s, WEIBULL_DD_FROM) {
            value_of_dd(1.0, self.ln_density_dd(x))
        } else {
            math::exp(l)
        }
    }
    /// `ln k − ln λ + (k − 1)·ln z − z^k` in f64; where its log terms pass
    /// `WEIBULL_DD_FROM` in size, the double-double of `density` rounded once.
    fn log_density(&self, x: f64) -> f64 {
        if x < 0.0 || x == f64::INFINITY {
            return f64::NEG_INFINITY;
        }
        if x == 0.0 {
            // `(k − 1)·ln z` is 0·(−∞) at k = 1; `density` handles x = 0 by case.
            return math::log(self.density(0.0));
        }
        let (l, s) = self.ln_density_f64(x);
        if ln_terms_dd_region(l, s, WEIBULL_DD_FROM) {
            let v = self.ln_density_dd(x);
            v.0 + v.1
        } else {
            l
        }
    }
}

impl Weibull {
    /// `(ln f, s)` for `x > 0`: the f64 log density and the size of its log
    /// terms, `|ln k| + |ln λ| + |(k − 1)·ln z|`. The rounding of `z^k` is not
    /// counted: it is below `ε·z^k·ln(z^k)`, the density's own sensitivity to
    /// `k` wherever `z^k` is large.
    fn ln_density_f64(&self, x: f64) -> (f64, f64) {
        let (ln_z, zk) = self.ln_z_pow(x);
        if zk == f64::INFINITY {
            return (f64::NEG_INFINITY, 0.0);
        }
        let (lk, ll, t) = (self.ln_shape, self.ln_scale, (self.shape - 1.0) * ln_z);
        (
            lk - ll + t - zk,
            math::fabs(lk) + math::fabs(ll) + math::fabs(t),
        )
    }

    /// `ln k − ln λ + (k − 1)·ln z − z^k` with the log terms in double-double;
    /// `z^k` stays f64 (see `ln_density_f64`). For `z` in [½, 2], `ln z` is
    /// `ln_dd` of the double-double quotient `x/λ`, so it keeps its relative
    /// precision near `z = 1`, where a large `k` multiplies it; both are scaled
    /// by 2¹⁰⁰ first where `λ` is near either end of the f64 range, so
    /// `dd_div`'s products neither overflow nor go subnormal. Elsewhere
    /// `|ln z| ≥ ln 2` and `ln x − ln λ` is as good. `(k − 1)·ln z` is only
    /// formed for `ln z ≠ 0`: a `k ≥ 2⁹⁹⁵`, where `two_prod` overflows, puts
    /// any other `z` outside the region (`z^k` is 0 or ∞).
    fn ln_density_dd(&self, x: f64) -> Dd {
        const P100: f64 = pow2(100);
        let (k, lam) = (self.shape, self.scale);
        let ln_lam = ln_dd((lam, 0.0));
        let z = x / lam;
        let ln_z = if (0.5..=2.0).contains(&z) {
            let s = if lam > 1e290 {
                1.0 / P100
            } else if lam < 1e-290 {
                P100
            } else {
                1.0
            };
            ln_dd(dd_div((x * s, 0.0), (lam * s, 0.0)))
        } else {
            dd_add(ln_dd((x, 0.0)), dd_neg(ln_lam))
        };
        let t = if ln_z.0 == 0.0 {
            (0.0, 0.0)
        } else {
            dd_mul(two_sum(k, -1.0), ln_z)
        };
        let zk = self.ln_z_pow(x).1;
        let l = dd_add(dd_add(ln_dd((k, 0.0)), dd_neg(ln_lam)), t);
        dd_add(l, (-zk, 0.0))
    }

    /// `(ln z, z^k)`, `z = x/λ`, for `x ≥ 0`. Where `z` is subnormal, underflows
    /// or overflows, both come from `ln z = ln x − ln λ`: at a small `k`, `z^k`
    /// is still in range there (`Weibull(0.01, 1e10).cdf(1e-312)` ≈ 6.0e-4,
    /// where `z` = 1e-322 keeps 5 bits), and the rounding of `ln z`,
    /// `|ln z|·ε`, is what `z^k`'s own sensitivity to `k` already costs.
    /// Above shape 8, where the rounding of `z` (`k·ε/2`) can pass 1e-15 of
    /// `z^k`, the exact remainder `e = x − z·λ` (one `fma`) corrects it:
    /// `ln z = ln z̃ + e/x`, `z^k = z̃^k·e^{k·e/x}`.
    fn ln_z_pow(&self, x: f64) -> (f64, f64) {
        let z = x / self.scale;
        if positive_normal(z) {
            if self.shape > 8.0 {
                // 2^200 keeps `e` (about ε·x) out of the subnormal range, where it would round.
                const UP: f64 = pow2(200);
                let (xs, ls) = if x < 1e-200 {
                    (x * UP, self.scale * UP)
                } else {
                    (x, self.scale)
                };
                let r = math::fma(-z, ls, xs) / xs;
                let zk = math::pow(z, self.shape);
                let zk = if zk.is_normal() {
                    zk * math::exp(self.shape * r)
                } else {
                    zk
                };
                return (math::log(z) + r, zk);
            }
            (math::log(z), math::pow(z, self.shape))
        } else {
            let ln_z = math::log(x) - self.ln_scale;
            (ln_z, math::exp(self.shape * ln_z))
        }
    }
    /// `λ·t^{1/k}` for `t = −ln(tail mass) ≥ 0`, the quantile's closed form.
    /// Where `t^{1/k}` alone leaves the normal range (overflow for `k < 1`
    /// while a small `λ` brings the product back: `Weibull(0.01, 1e-100)
    /// .isf(1e-300)` ≈ 8.6e183), `exp(ln λ + ln t/k)`, whose rounding,
    /// `(|ln λ| + |ln t|/k)·ε`, is at most about the root's sensitivity to `k`
    /// there, `|ln t|/k > 708`.
    fn root(&self, t: f64) -> f64 {
        let r = if self.shape == 2.0 {
            math::sqrt(t)
        } else if self.shape == 1.0 {
            t
        } else {
            math::pow(t, 1.0 / self.shape)
        };
        if positive_normal(r) {
            self.scale * r
        } else {
            math::exp(self.ln_scale + math::log(t) / self.shape)
        }
    }
}

impl ContinuousCdf for Weibull {
    fn cdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        -math::expm1(-self.ln_z_pow(x).1)
    }
    fn sf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 1.0;
        }
        math::exp(-self.ln_z_pow(x).1)
    }
    /// `ln cdf(x) = ln(1 − e^{−z^k})`, `z = x/λ` (`ln_neg_expm1`), with
    /// `ln z^k = k·ln z`, so it stays finite where `z^k` underflows. `−∞` for
    /// `x ≤ 0`, `0` at `+∞`, NaN for a NaN `x`. Matches
    /// `scipy.stats.weibull_min(k, scale=λ).logcdf`.
    fn ln_cdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return f64::NEG_INFINITY;
        }
        let (ln_z, zk) = self.ln_z_pow(x);
        ln_neg_expm1(zk, self.shape * ln_z)
    }
    /// `ln sf(x) = −z^k`, `z = x/λ`, closed form. `0` for `x ≤ 0`, `−∞` at
    /// `+∞`, NaN for a NaN `x`. Matches
    /// `scipy.stats.weibull_min(k, scale=λ).logsf`.
    fn ln_sf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        -self.ln_z_pow(x).1
    }
    /// Closed form `scale·(−ln(1 − p))^{1/shape}`, with `ln(1 − p)` as
    /// `log1p(−p)`: `ln` of the rounded `1 − p` would keep only its ~1.1e-16
    /// absolute error, 100% relative below p = 1.1e-16.
    fn quantile(&self, p: f64) -> Result<f64, StatError> {
        check_prob(p)?;
        if p == 1.0 {
            return Ok(f64::INFINITY);
        }
        Ok(self.root(-libm::log1p(-p)))
    }
    /// Closed form `scale·(−ln q)^{1/shape}`.
    fn isf(&self, q: f64) -> Result<f64, StatError> {
        check_prob(q)?;
        if q == 0.0 {
            return Ok(f64::INFINITY);
        }
        Ok(self.root(-math::log(q)))
    }
}

/// `λ·E^{1/k}` with `E` the standard Exponential draw of the `Exponential`
/// sampler (its words), through the quantile's closed form (a square root at
/// `k = 2`), so `E` near 0 and in the tail keep their relative precision.
impl Sampler for Weibull {
    #[inline]
    fn sample<R: RandomSource + ?Sized>(&self, rng: &mut R) -> f64 {
        self.root(std_exp_draw(rng))
    }
}
