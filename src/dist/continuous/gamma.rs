use super::{POLISH_TAIL_FROM, ln_gamma_1p, positive_quantile};
use crate::dd::{dd_add, dd_mul, exp_dd, ln_dd};
use crate::dist::draws::{DIRECT_FROM, gamma_draw, ln_gamma_draw};
use crate::dist::{Bound, ContinuousCdf, ContinuousDensity, Distribution, Sampler};
use crate::error::StatError;
use crate::math::{self, ln_product, positive_normal};
use crate::rng::RandomSource;
use crate::special::elementary::{LN_SERIES_CUTOFF, ln_1m_exp};
use crate::special::incomplete::GAMMA_SMALL_DD_FROM;
use crate::special::inverse::{bracketed_newton, norm_quantile, polish_root};

/// Gamma distribution with shape `α` and **rate** `β`.
///
/// Convention: rate parameterization (`scale = 1/β`). Density
/// `β^α x^{α−1} e^{−βx} / Γ(α)` for `x > 0`. CDF `P(α, βx)`; sf via `Q`, finite
/// sums at an integer or half-integer `α ≤ 30` (`gamma_p`), and for `ln_sf`
/// also at `α ≤ 120` with `α ≤ βx ≤ 700`.
/// Quantile = a closed form at α = 1 and α = ½, else a Cornish–Fisher or tail
/// series start + Schwarzian–Newton steps (Segura 2017) on `ln P` or `ln Q`,
/// whichever tail is smaller. Where that gives no root (a tail below 1e-290,
/// `α > 1e15`, a root outside the normal f64 range), bracketed Newton on the same
/// log, and at a tail up to 1e-10 one step on the linear mass.
/// Matches `scipy.stats.gamma(α, scale=1/β)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gamma {
    pub(super) shape: f64,
    pub(super) rate: f64,
    pub(super) inv_rate: f64,
}

impl Gamma {
    /// Construct with `shape α > 0`, `rate β > 0`.
    ///
    /// # Errors
    /// `DomainError` if either parameter is non-finite or below `f64::MIN_POSITIVE` (subnormal, zero or negative).
    ///
    /// ```
    /// use commonstats::dist::continuous::Gamma;
    /// use commonstats::dist::Distribution;
    /// let g = Gamma::new(2.0, 4.0).unwrap(); // shape 2, rate 4
    /// assert_eq!(g.mean(), Some(0.5));
    /// assert!(Gamma::new(0.0, 1.0).is_err());
    /// ```
    pub fn new(shape: f64, rate: f64) -> Result<Self, StatError> {
        if !positive_normal(shape) || !positive_normal(rate) {
            return Err(StatError::DomainError(
                "Gamma: shape and rate must be finite and ≥ f64::MIN_POSITIVE (normal)",
            ));
        }
        Ok(Gamma {
            shape,
            rate,
            inv_rate: 1.0 / rate,
        })
    }
}

impl Distribution for Gamma {
    fn support_min(&self) -> Bound {
        Bound::Finite(0.0)
    }
    fn support_max(&self) -> Bound {
        Bound::PosInfinity
    }
    fn mean(&self) -> Option<f64> {
        Some(self.shape / self.rate)
    }
    fn variance(&self) -> Option<f64> {
        // Not over `rate²`, which can leave the f64 range on its own.
        Some(self.shape / self.rate / self.rate)
    }
    fn sd(&self) -> Option<f64> {
        Some(math::sqrt(self.shape) / self.rate)
    }
    fn skewness(&self) -> Option<f64> {
        Some(2.0 / math::sqrt(self.shape))
    }
    fn kurtosis_excess(&self) -> Option<f64> {
        Some(6.0 / self.shape)
    }
}

impl ContinuousDensity for Gamma {
    /// From the incomplete gamma prefactor at `β·x` (`gamma_density`), not
    /// as `exp` of `log_density`.
    fn density(&self, x: f64) -> f64 {
        if x < 0.0 {
            return 0.0;
        }
        gamma_density(self.shape, self.rate, x)
    }
    /// Plus `lo·(α/y − 1)` (the derivative of the log density in `y` as formed,
    /// `ln x` held exact) where `β·x = y + lo` is not exact (`Gamma::y_lo`).
    fn log_density(&self, x: f64) -> f64 {
        let l = gamma_log_density(self.shape, self.rate, x);
        let lo = self.y_lo(x);
        if lo == 0.0 {
            return l;
        }
        let c = lo * (self.shape / (self.rate * x) - 1.0);
        if c.is_finite() { l + c } else { l }
    }
}

/// `cdf` and `sf` are `P(α, β·x)` and `Q(α, β·x)`, except where `β·x` is
/// subnormal or underflows: there, as in `ln_cdf`, the cdf is `exp` of the
/// series' leading term with `ln(β·x) = ln β + ln x`, and the sf `−expm1` of
/// it. At a small shape the cdf there is not small
/// (`Gamma(0.0019, 1.4e-88).cdf(1.9e-279)` ≈ 0.20), and a subnormal `β·x`
/// keeps only its remaining bits.
impl ContinuousCdf for Gamma {
    fn cdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        let y = self.rate * x;
        if y < f64::MIN_POSITIVE {
            return self.cdf_small_y(x, self.ln_cdf(x));
        }
        crate::special::gamma_p(self.shape, y)
    }
    fn sf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 1.0;
        }
        let y = self.rate * x;
        if y < f64::MIN_POSITIVE {
            return -math::expm1(self.ln_cdf(x));
        }
        crate::special::gamma_q(self.shape, y)
    }
    /// `ln cdf(x) = ln P(α, β·x)`. Where `y = β·x < 1e-17`, the series
    /// `P(α, y) = y^α e^{−y}/Γ(α + 1)·(1 + y/(α + 1) + …)` (DLMF 8.7.1) is its
    /// leading term to f64 resolution (the dropped factor is `1 − O(y)`), taken
    /// in logs. That covers a subnormal `β·x`, which has lost bits, and one that
    /// underflows: there `ln y = ln β + ln x`. `ln Γ(α + 1)` comes from
    /// `ln_gamma_1p` up to α = 1.25: `ln_gamma(α + 1)` would round `1 + α`
    /// first, `ε/(2α)` relative in `ln Γ(1 + α) ≈ −γα` at a tiny α. Else
    /// `ln_gamma_p`, which keeps the log of a cdf below the normal range.
    /// `−∞` for `x ≤ 0`, `0` at `+∞`, NaN for a NaN `x`. Matches
    /// `scipy.stats.gamma(α, scale=1/β).logcdf`.
    fn ln_cdf(&self, x: f64) -> f64 {
        let y = self.rate * x;
        let ln_y = ln_product(self.rate, x);
        if ln_y < LN_SERIES_CUTOFF {
            self.shape * ln_y - ln_gamma_1p(self.shape)
        } else {
            let l = crate::special::incomplete::ln_gamma_p(self.shape, y);
            l + self.ln_tail_slope(x, y, l)
        }
    }
    /// `ln sf(x) = ln Q(α, β·x)` (`ln_gamma_q`, which keeps the log of an sf
    /// below the normal range), except where `β·x` is subnormal or underflows:
    /// there, as in `sf`, `ln(1 − e^{ln cdf})` (`ln_1m_exp`) with `ln cdf` from
    /// `ln_cdf`'s series, or `log1p(−cdf)` where `cdf` has its exponent as a
    /// double-double (`|ln cdf| > GAMMA_SMALL_DD_FROM`, so `cdf < e^{−30}`). `0` for `x ≤ 0`, `−∞` at `+∞`, NaN for a NaN `x`.
    /// Matches `scipy.stats.gamma(α, scale=1/β).logsf`.
    fn ln_sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return x;
        }
        if x <= 0.0 {
            return 0.0;
        }
        let y = self.rate * x;
        if y < f64::MIN_POSITIVE {
            let l = self.ln_cdf(x);
            if l.abs() <= GAMMA_SMALL_DD_FROM {
                return ln_1m_exp(l);
            }
            return libm::log1p(-self.cdf_small_y(x, l));
        }
        let l = crate::special::incomplete::ln_gamma_q(self.shape, y);
        l - self.ln_tail_slope(x, y, l)
    }
    fn quantile(&self, p: f64) -> Result<f64, StatError> {
        positive_quantile(p, false, |t, upper| self.solve(t, upper))
    }
    /// Solved on the tail mass `q` itself for `q ≤ 0.5`; see `solve`.
    fn isf(&self, q: f64) -> Result<f64, StatError> {
        positive_quantile(q, true, |t, upper| self.solve(t, upper))
    }
}

impl Gamma {
    /// The low part `lo` of `β·x = y + lo` (`fma`) for `1e4 ≤ α < 1e15`, else
    /// 0. The log functions take `y` rounded, which moves them by `lo` times
    /// their slope in `y`, about `ε/2·|α − y|` absolute in the tails: 1e-12 at
    /// α ≈ 1e5 (`Gamma(106818.6, 1000).ln_cdf(95.2)`). A log above −708 needs
    /// `(α − y)²/(2α) ≲ 708`, so below α = 1e4 that is at most about 4e-13 and
    /// the extra product is skipped. The first-order term `lo·slope` leaves
    /// about `ε²·α` out, and needs `lo` (≈ ε·α) far below the spread `√α`;
    /// from 1e15 on that no longer holds (at α = 1e154 one ulp of `y` is
    /// 1e61 standard deviations). Zero where `β·x` is exact (β a power of 2,
    /// so `ChiSquared`'s ½) or `y` is not a normal f64.
    fn y_lo(&self, x: f64) -> f64 {
        let y = self.rate * x;
        if !(1e4..1e15).contains(&self.shape) || !positive_normal(y) {
            return 0.0;
        }
        math::fma(self.rate, x, -y)
    }
    /// `lo·d ln P/dy = lo·f(y)/P(y)` for `l = ln P(α, y)` (`f` the
    /// `Gamma(α, 1)` density), the change in `ln cdf` from the rounding of
    /// `y` (`y_lo`); its negative is that of `ln sf` with `l = ln Q`. `f/P`,
    /// not the lower-tail approximation `α/y − 1`, which fails past the mean.
    /// Zero where `lo` is 0 or the product is not finite.
    fn ln_tail_slope(&self, x: f64, y: f64, l: f64) -> f64 {
        let lo = self.y_lo(x);
        if lo == 0.0 {
            return 0.0;
        }
        let c = lo * math::exp(gamma_log_density(self.shape, 1.0, y) - l);
        if c.is_finite() { c } else { 0.0 }
    }
    /// `cdf(x)` where `y = β·x` is subnormal or underflows, from `l = ln_cdf(x)`
    /// (the series' leading term `α·ln y − ln Γ(α + 1)`, `ln y = ln β + ln x`):
    /// `e^{l}`, except for `GAMMA_SMALL_DD_FROM < |l| ≤ 1e3`, where `α·ln y` is
    /// a double-double, as `gamma_prefactor` forms `a·ln x`: one f64 keeps its
    /// rounding, about `|α·ln y|·ε/2` relative (4.4e-14 at
    /// `ChiSquared(1).cdf(5e-324)`).
    fn cdf_small_y(&self, x: f64, l: f64) -> f64 {
        if !(GAMMA_SMALL_DD_FROM..=1e3).contains(&l.abs()) {
            return math::exp(l);
        }
        let ln_y = dd_add(ln_dd((self.rate, 0.0)), ln_dd((x, 0.0)));
        let e = dd_mul((self.shape, 0.0), ln_y);
        exp_dd(dd_add(e, (-ln_gamma_1p(self.shape), 0.0)))
    }
    /// [`Gamma::solve`] at rate 1 by the Schwarzian–Newton step (J. Segura, "The
    /// Schwarzian–Newton method for solving nonlinear equations, with
    /// applications", Math. Comp. 86(304), 2017) on `g(u) = ln mass − ln target`,
    /// `u = ln y`. From `g′ = r = ±y·pdf/mass`, `w = g″/g′ = α − y − r` and
    /// `w′ = −y − r·w`, Halley's step is `h = (g/r)/(1 − g·w/(2r))`, and with
    /// half the Schwarzian derivative `Ω = w′/2 − w²/4` the step is
    /// `h·(1 − Ω·h²/3)`, whose error is `Ω′·h⁴/12`. From `seed_unit_rate` one
    /// step is enough in the bulk. The residual is formed from the mass, not
    /// from its log, so it carries no `|ln target|·ε`. `None` for a target below
    /// 1e-290 or a shape above 1e15, where `y` leaves 1e-290 to 1e290, and where a
    /// step is 1 or more or four steps do not settle.
    fn solve_unit_rate(&self, target: f64, upper: bool) -> Option<f64> {
        let a = self.shape;
        if target < 1e-290 || a > 1e15 {
            return None;
        }
        let mut y = self.seed_unit_rate(target, upper);
        for _ in 0..4 {
            if !(1e-290..1e290).contains(&y) {
                return None;
            }
            let (mass, slope) = crate::special::incomplete::gamma_tail_slope(a, y, upper);
            let d = (mass - target) / target;
            let g = if d.abs() < 0.5 {
                libm::log1p(d)
            } else {
                math::log(mass / target)
            };
            let r = if upper { -slope / mass } else { slope / mass };
            let w = a - y - r;
            let dw = -y - r * w;
            let h = g / r;
            let h = h / (1.0 - 0.5 * h * w);
            let omega = 0.5 * dw - 0.25 * w * w;
            let t = omega * h * h;
            let step = h * (1.0 - t / 3.0);
            if !(step.abs() < 1.0 && t.abs() < 1.0) {
                return None;
            }
            y *= math::exp(-step);
            let d_omega = 0.5 * (-y - r * (w * w + dw) - w * dw);
            if t.abs() < 3e-7 && (d_omega * h * h * h * h).abs() < 6e-16 {
                return Some(y);
            }
        }
        None
    }

    /// Start of `solve_unit_rate`: the Cornish–Fisher expansion of the χ²
    /// quantile (Goldberg & Levine, Ann. Math. Statist. 17(2), 1946) to
    /// `α^{−5/2}` where the normal quantile `z` of the target is small next to
    /// `√α`; else in the lower tail the inverted series
    /// `P = y^α·e^{−y}/Γ(α + 1)·(1 + y/(α + 1) + …)`, and in the upper one two
    /// fixed-point steps on `Q ≈ y^{α−1}·e^{−y}/Γ(α)·(1 + (α − 1)/y)` (Gil,
    /// Segura & Temme, SIAM J. Sci. Comput. 34(6), 2012).
    fn seed_unit_rate(&self, target: f64, upper: bool) -> f64 {
        let a = self.shape;
        if a > 1.0 {
            let z = norm_quantile(target);
            let z = if upper { -z } else { z };
            let z2 = z * z;
            if z2 < if upper { 6.0 * a } else { 2.0 * a } {
                let s = 1.0 / math::sqrt(a);
                let c3 = (z2 - 7.0) * z / 36.0;
                let c4 = ((3.0 * z2 + 7.0) * z2 - 16.0) / -810.0;
                let c5 = ((9.0 * z2 + 256.0) * z2 - 433.0) * z / 38880.0;
                let c6 = (((12.0 * z2 - 243.0) * z2 - 923.0) * z2 + 1472.0) / 204120.0;
                let c7 =
                    (((3753.0 * z2 + 4353.0) * z2 - 289517.0) * z2 - 289717.0) * z / -146966400.0;
                return a
                    + math::sqrt(a) * z
                    + ((z2 - 1.0) / 3.0 + s * (c3 + s * (c4 + s * (c5 + s * (c6 + s * c7)))));
            }
        }
        let ln_g = ln_gamma_1p(self.shape);
        if !(upper && a > 1.0) {
            let p = if upper { 1.0 - target } else { target };
            let v = math::exp((math::log(p) + ln_g) / a);
            if !upper || (v < 0.6 && target > 0.01) {
                let (a1, a2) = (a + 1.0, a + 2.0);
                let c3 = (3.0 * a + 5.0) / (2.0 * a1 * a1 * a2);
                let c4 = ((8.0 * a + 33.0) * a + 31.0) / (3.0 * a1 * a1 * a1 * a2 * (a + 3.0));
                return v + v * v * (1.0 / a1 + v * (c3 + v * c4));
            }
        }
        // −ln(q·Γ(a))
        let l = math::log(a) - math::log(target) - ln_g;
        let next = |y: f64| l + math::log((y + (a - 1.0)) * math::pow(y, a - 2.0));
        next(next(l.max(1.0)).max(1.0)).max(0.1)
    }

    /// Root of `cdf(x) = target` (`upper = false`) or `sf(x) = target`
    /// (`upper = true`), `target ∈ (0, ½]`: in closed form at α = 1 and α = ½,
    /// else by `solve_unit_rate`. Where that has no answer or the root is not
    /// normal at either scale, Wilson–Hilferty seed, then `bracketed_newton`, in `ln x` on the power-law lower tail
    /// (`cdf ∝ x^α`) and in `x` on the exponential upper tail (`sf/pdf → 1/β`).
    fn solve(&self, target: f64, upper: bool) -> f64 {
        let (a, rate) = (self.shape, self.rate);
        let y = if a == 1.0 {
            Some(if upper {
                -math::log(target)
            } else {
                -libm::log1p(-target)
            })
        } else if a == 0.5 {
            // `P(½, z²) = erf(z)`.
            let z = if upper {
                crate::special::erfc_inv(target)
            } else {
                crate::special::erf_inv(target)
            };
            Some(z * z)
        } else {
            self.solve_unit_rate(target, upper)
        };
        if let Some(y) = y {
            let x = y / rate;
            if positive_normal(y) && positive_normal(x) {
                return x;
            }
        }
        // `bracketed_newton` anchors its open-bracket jumps at `x = 1`, so in
        // `x`-space Newton a root many decades from 1 costs extra steps: the
        // upper tail is solved on `β·x ~ Gamma(α, 1)` and scaled back (one
        // rounding). The lower tail stays at scale β, as its root can lie where
        // `x` is representable and `β·x` is below the smallest subnormal. Above
        // α = 1/ε² the sd `√α/β` is below one ulp of the mean, the cdf is a
        // step, and that rounding can move the root across it, so the solve
        // stays at scale β and returns the float the step lands on.
        if upper && rate != 1.0 && a * f64::EPSILON * f64::EPSILON < 1.0 {
            return Gamma {
                shape: a,
                rate: 1.0,
                inv_rate: 1.0,
            }
            .solve(target, true)
                / rate;
        }
        // Seed: χ²(2α) Wilson–Hilferty (Wilson & Hilferty 1931, PNAS 17:684), then
        // x = chi2/(2β).
        let k = 2.0 * a;
        let z = if upper {
            -norm_quantile(target)
        } else {
            norm_quantile(target)
        };
        let h = 2.0 / (9.0 * k);
        let wh_base = 1.0 - h + z * math::sqrt(h);
        let chi = k * (wh_base * wh_base * wh_base);
        let mut x = chi / (2.0 * rate);
        if !x.is_finite() || x <= 0.0 {
            // WH fails for very small p (chi becomes negative). Fall back to
            // the leading series term P(α,βx) ≈ (βx)^α/Γ(α+1) → p. Γ(α+1), not
            // Γ(α): with Γ(α) the seed is off by α^{-1/α} (4× at α = ½).
            let p = if upper { 1.0 - target } else { target };
            let log_x =
                (math::log(p) + crate::special::ln_gamma(a + 1.0) - a * math::log(rate)) / a;
            x = math::exp(log_x).max(1e-300);
            if !x.is_finite() || x <= 0.0 {
                x = (a / rate).max(1e-6);
            }
        }
        let ln_mass = |x: f64| {
            if upper {
                crate::special::incomplete::ln_gamma_q(a, rate * x)
            } else {
                self.ln_cdf(x)
            }
        };
        let consts = gamma_log_density_consts(a, rate);
        let ln_pdf = |x: f64| gamma_log_density_with(a, rate, consts, x);
        let x = bracketed_newton(x, target, upper, !upper, &ln_mass, &ln_pdf);
        if target > POLISH_TAIL_FROM {
            return x;
        }
        polish_root(
            x,
            target,
            upper,
            &|x| if upper { self.sf(x) } else { self.cdf(x) },
            &ln_pdf,
        )
    }
}

/// Marsaglia & Tsang (2000), "A simple method for generating gamma variables",
/// ACM Transactions on Mathematical Software 26(3):363–372: a rejection
/// sampler costing one normal and one uniform per attempt (the normal from the
/// ziggurat, one 64-bit word on most draws, as in the `Normal` sampler; the uniform
/// one word; below shape 1, one Exponential draw more for the boost `U^{1/α}`), against
/// the inverse CDF's Newton solve on the incomplete gamma function. Shape 1 is the Exponential
/// draw itself, shape ½ half the square of a normal. Draws
/// `Gamma(α, 1)` and multiplies by `1/β`, stored at construction; below shape
/// 0.1 the product is formed in logs, as `U^{1/α}` alone can underflow to 0
/// where the scaled draw is an f64.
impl Sampler for Gamma {
    #[inline]
    fn sample<R: RandomSource + ?Sized>(&self, rng: &mut R) -> f64 {
        if self.shape < DIRECT_FROM {
            return gamma_draw_in_logs(self.shape, self.rate, rng);
        }
        gamma_draw(self.shape, rng) * self.inv_rate
    }
}

/// The `Gamma` draw below shape 0.1. Its own function, so its copy of the
/// rejection loop stays out of the common path.
#[cold]
#[inline(never)]
fn gamma_draw_in_logs<R: RandomSource + ?Sized>(shape: f64, rate: f64, rng: &mut R) -> f64 {
    math::exp(ln_gamma_draw(shape, rng) - math::log(rate))
}

/// Log density of `Gamma(shape α, rate β)` at `x`, `ln(β^α·x^{α−1}·e^{−βx}/Γ(α))`.
/// At `x = 0`, `+∞` for `α < 1`, `ln β` for `α = 1` and `NEG_INFINITY` for
/// `α > 1`; `NEG_INFINITY` for `x < 0` and `x = +∞`. Shared by `Gamma` and `ChiSquared` (`χ²(k) = Gamma(k/2, 1/2)`).
///
/// For `α ≥ 8`, with `y = β·x`, the saddle-point form `½·ln(α/2π) − δ(α) −
/// α·(e − ln(1 + e)) − ln x`, `1 + e = y/α` (`gamma_saddle_dev`, DiDonato &
/// Morris 1986 `rcomp`): the sum `α·ln β + (α−1)·ln x − y − lnΓ(α)` would
/// keep the rounding of terms of size `α·|ln x|` (`0` for `−346.65` at
/// `χ²(1e300)`, `x = 1e300`). Past `|α·(e − ln(1 + e))| = 9` (to 1e3) that
/// exponent is `bd0(α, y)` in double-double, as in the incomplete gamma
/// prefactor. Where `y` is subnormal or 0 the sum, whose terms no longer cancel;
/// where `y` overflows the saddle-point form with `y` and `α` scaled down.
/// For `½ ≤ α < 8` the sum, `lnΓ(α)` from `ln_gamma_1p(α − 1)` up to
/// `α = 2.25`, which keeps its relative precision next to the zeros α = 1 and 2, and from
/// `rgamma_small` above.
/// For `α < ½` the sum with `lnΓ(α) = lnΓ(1 + α) − ln α`, as
/// `α·ln β + α·ln x + ln(α/x) − y − lnΓ(1 + α)`: at a tiny `α`, `(α − 1)·ln x` and `lnΓ(α)`
/// are each about `−ln x` and `−ln α` (690 at `χ²(1e-300)`, `x = 1.4e-300`)
/// and would keep the rounding of that size where the result is `O(1)`. The
/// split itself cancels as `α → 1` (`α·ln x` against `ln(α/x)`, relative
/// error `ε/(1 − α)`), and at `α = ½` `lnΓ(α)` is only 0.57, which leaves the
/// plain sum nothing to cancel, hence the cut at `½`.
pub(super) fn gamma_log_density(shape: f64, rate: f64, x: f64) -> f64 {
    gamma_log_density_with(shape, rate, gamma_log_density_consts(shape, rate), x)
}

/// The `x`-free terms of [`gamma_log_density`], for a caller (the Gamma
/// quantile solver) that evaluates it at many `x`: `(½·ln(α/2π) − δ(α), 0)`
/// for `α ≥ 8`, `(α·ln β, lnΓ(α))` for `½ ≤ α < 8` and `(α·ln β, lnΓ(1 +
/// α))` for `α < ½`.
fn gamma_log_density_consts(shape: f64, rate: f64) -> (f64, f64) {
    if shape >= 8.0 {
        (
            0.5 * math::log(shape / (2.0 * core::f64::consts::PI))
                - crate::special::elementary::stirling_del(shape),
            0.0,
        )
    } else if shape >= 0.5 {
        // Up to 2.25, `ln Γ(1 + t)` with `t = α − 1` (exact): `−ln(1/Γ(α))`
        // would keep `1/Γ(α)` only to ε absolute where it is near 1, a
        // relative error of `ε/|ln Γ(α)|` next to the zeros α = 1 and 2.
        let ln_gamma = if shape <= 2.25 {
            crate::special::elementary::ln_gamma_1p(shape - 1.0)
        } else {
            -math::log(crate::special::incomplete::rgamma_small(shape))
        };
        (shape * math::log(rate), ln_gamma)
    } else {
        (
            shape * math::log(rate),
            crate::special::elementary::ln_gamma_1p(shape),
        )
    }
}

/// `ln(a^a·e^{−a}/Γ(a))`, the log density of `Gamma(a, rate a)` at its mean 1.
pub(super) fn ln_gamma_at_mean(a: f64) -> f64 {
    let (c, ln_gamma) = gamma_log_density_consts(a, a);
    if a >= 8.0 {
        c
    } else if a >= 0.5 {
        c - a - ln_gamma
    } else {
        c - a + math::log(a) - ln_gamma
    }
}

/// Density of `Gamma(shape α, rate β)` at `x`, `β^α·x^{α−1}·e^{−βx}/Γ(α)`,
/// as the incomplete gamma prefactor `y^α·e^{−y}/Γ(α) = m·e^{e}`, `y = β·x`
/// (`gamma_prefactor`), over `x`: `value_of_parts(m/x, e)`. `exp` of
/// [`gamma_log_density`] would carry the rounding of that log's terms, up to
/// `α·|ln β|` (1.1e3 at `Gamma(5.1, 4.6e-94)`, `x = 1.1e94`), and of `ln x`.
/// Where `y` is subnormal (`α < 8`), it is formed as `2⁶⁴·y` from the exact
/// inputs and `2^{−64·α}` goes to the scale. Where `y` or `m/x` leaves the
/// normal range, and at `x = 0`, `exp` of the log density. Shared by `Gamma`
/// and `ChiSquared`.
pub(super) fn gamma_density(shape: f64, rate: f64, x: f64) -> f64 {
    if x > 0.0 {
        let y = rate * x;
        // `x·2⁶⁴` (`β ≥ 1`, so `x ≤ y`) and `β·2⁶⁴` are exact.
        let (y, scale) = if y >= f64::MIN_POSITIVE {
            (y, 1.0)
        } else if shape < 8.0 {
            let ys = if rate >= 1.0 {
                rate * (x * math::TWO_64)
            } else {
                (rate * math::TWO_64) * x
            };
            (ys, math::pow(2.0, -64.0 * shape))
        } else {
            (0.0, 0.0)
        };
        if math::positive_normal(y) {
            let (m, e) = crate::special::incomplete::gamma_prefactor(shape, y, true);
            // `m/x` before the scale: `m·2^{−64α}` can fall below the normal
            // range where the quotient is normal. Where `m/x` overflows, `m` is
            // large and the other order loses nothing.
            let s = m / x * scale;
            let s = if s.is_finite() { s } else { m * scale / x };
            if math::positive_normal(s) {
                return crate::special::incomplete::value_of_parts(s, e);
            }
        }
    }
    math::exp(gamma_log_density(shape, rate, x))
}

/// [`gamma_log_density`] given `(c, ln_gamma) = gamma_log_density_consts(..)`.
fn gamma_log_density_with(shape: f64, rate: f64, (c, ln_gamma): (f64, f64), x: f64) -> f64 {
    if x == 0.0 {
        // `(α − 1)·ln x` is 0·(−∞) at α = 1, where the density at 0 is β.
        return if shape < 1.0 {
            f64::INFINITY
        } else if shape == 1.0 {
            math::log(rate)
        } else {
            f64::NEG_INFINITY
        };
    }
    if x < 0.0 || x == f64::INFINITY {
        return f64::NEG_INFINITY;
    }
    let y = rate * x;
    if shape < 0.5 {
        let ln_q = math::ln_ratio(shape, x);
        return c + shape * math::log(x) + ln_q - y - ln_gamma;
    }
    if shape < 8.0 {
        return c + (shape - 1.0) * math::log(x) - y - ln_gamma;
    }
    if math::positive_normal(y) {
        let v = crate::special::incomplete::gamma_dev(shape, y);
        return (c + v.0) - (math::log(x) - v.1);
    }
    if y == f64::INFINITY {
        // `β·x` overflows (so `β, x > 1`), while `e = y/α − 1` can be small
        // enough for `α·rlog1(e)` to be finite. Form `y` and `α` scaled by
        // 2⁻¹⁰²⁴ (exact: `β·2⁻⁵¹²`, `x·2⁻⁵¹²` and `α·2⁻¹⁰²⁴` stay normal for
        // `α ≥ 8`), so `e` keeps the one rounding of `β·x`, as on the normal
        // path; `−∞` where `e` itself overflows.
        const S: f64 = math::pow2(-512);
        let (ys, a_s) = ((rate * S) * (x * S), shape * S * S);
        let e = (ys - a_s) / a_s;
        if !e.is_finite() {
            return f64::NEG_INFINITY;
        }
        return c - shape * crate::special::saddle::rlog1(e) - math::log(x);
    }
    let v = shape * math::log(rate) + (shape - 1.0) * math::log(x)
        - y
        - crate::special::ln_gamma(shape);
    if !v.is_nan() {
        return v;
    }
    // ∞ − ∞ at a huge shape: `ln β + ln x = ln y ≤ −708`, so the regrouped sum has nothing to cancel.
    shape * (math::log(rate) + math::log(x)) - math::log(x) - y - crate::special::ln_gamma(shape)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Residual of the tail mass at the returned root, in units of the mass a relative move of
    // the root makes: the closed forms, `solve_unit_rate` from each of its starts, and the
    // bracketed solve (1e-300).
    #[test]
    fn gamma_quantile_inverts_the_tail() {
        for shape in [0.05, 0.3, 0.5, 1.0, 1.5, 2.5, 7.3, 30.0, 45.6, 300.0, 1e5] {
            for rate in [1.0, 0.5, 3.7e-3] {
                let g = Gamma::new(shape, rate).unwrap();
                for t in [1e-300, 1e-200, 1e-20, 1e-5, 0.01, 0.1, 0.3, 0.5] {
                    let (lo, hi) = (g.quantile(t).unwrap(), g.isf(t).unwrap());
                    for (x, mass) in [(lo, g.cdf(lo)), (hi, g.sf(hi))] {
                        if x < f64::MIN_POSITIVE {
                            continue;
                        }
                        let e = (mass - t) / (x * g.density(x) + 4.0 * t);
                        assert!(e.abs() < 2e-15, "Gamma({shape}, {rate}) {t}: {x}, {e:e}");
                    }
                }
            }
        }
    }
}
