use super::{LOGNORMAL_DD_FROM, Normal, POLISH_TAIL_FROM, ln_terms_dd_region};
use crate::dd::{Dd, TWO_PROD_MAX, dd_add, dd_div, dd_mul, dd_neg, ln_dd, ln_minus_dd};
use crate::dist::draws::std_normal_draw;
use crate::dist::{Bound, ContinuousCdf, ContinuousDensity, Distribution, LN_SQRT_2PI_DD, Sampler};
use crate::error::StatError;
use crate::math::{self, positive_normal};
use crate::rng::RandomSource;
use crate::special::elementary::erfcx;
use crate::special::incomplete::value_of_dd;
use crate::special::inverse::polish_root;

/// `|z|` above which the log-normal's smaller tail takes `z = (ln x − μ)/σ` in
/// double-double, whose f64 rounding costs `|z|·δz` of the tail. Measured on
/// the reference values: the first cdf, sf, ln_cdf or ln_sf row off by more than
/// 5e-15 is at `|z|` = 4.75.
const LOGNORMAL_TAIL_DD_FROM: f64 = 4.0;

/// `|μ|·(1 + |z|)/σ` above which `z = (ln x − μ)/σ` comes from the
/// double-double difference (`z_near`). The rounding of `ln x` moves `z` by up
/// to `|μ|/σ·ε/2`, and so the cdf, the sf and the density by at most about
/// `1 + |z|` times that, relative: 7e-15 at 64.
const LOGNORMAL_MU_DD_FROM: f64 = 64.0;

const STD_NORMAL: Normal = Normal { mean: 0.0, sd: 1.0 };

/// `σ` below which `z` in double-double takes `ln x − μ` from `ln_minus_dd`:
/// the 1e-22 that `ln_dd` leaves in `ln x` is `1e-22/σ` in `z`, and up to 40
/// times that in a tail, 4e-15 here.
const LOGNORMAL_LN_DD_FROM: f64 = 1e-6;

/// Log-normal distribution: `ln X ~ N(μ, σ)`.
///
/// Convention: `μ`/`σ` are the mean/sd of the **log**. Matches
/// `scipy.stats.lognorm(s=σ, scale=e^μ)`. The cdf is `Φ(z)`, `z = (ln x − μ)/σ`,
/// with `z` in double-double in the cdf/sf tails past `|z| = 4` and, in every
/// function of `x`, where `|μ|` is large against `σ`; the density takes its whole
/// log in double-double where its terms are large. The quantile is `exp` of the
/// normal one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogNormal {
    mu: f64,
    sigma: f64,
}

impl LogNormal {
    /// Construct with `σ > 0`.
    ///
    /// # Errors
    /// `DomainError` if `mu` is non-finite, or `sigma` is non-finite or below `f64::MIN_POSITIVE` (subnormal, zero or negative).
    ///
    /// ```
    /// use commonstats::dist::continuous::LogNormal;
    /// use commonstats::dist::ContinuousCdf;
    /// let l = LogNormal::new(0.0, 1.0).unwrap();
    /// assert!((l.quantile(0.5).unwrap() - 1.0).abs() < 1e-9);
    /// assert!(LogNormal::new(0.0, -1.0).is_err());
    /// ```
    pub fn new(mu: f64, sigma: f64) -> Result<Self, StatError> {
        if !mu.is_finite() || !positive_normal(sigma) {
            return Err(StatError::DomainError(
                "LogNormal: mu must be finite, sigma finite and ≥ f64::MIN_POSITIVE (normal)",
            ));
        }
        Ok(LogNormal { mu, sigma })
    }
    /// `ln X ~ N(μ, σ)`.
    fn ln_normal(&self) -> Normal {
        Normal {
            mean: self.mu,
            sd: self.sigma,
        }
    }
}

impl Distribution for LogNormal {
    fn support_min(&self) -> Bound {
        Bound::Finite(0.0)
    }
    fn support_max(&self) -> Bound {
        Bound::PosInfinity
    }
    fn mean(&self) -> Option<f64> {
        Some(math::exp(self.mu + 0.5 * self.sigma * self.sigma))
    }
    /// `(e^{s²} − 1)·e^{2μ + s²}`, `s = σ`. Where a factor is not a normal
    /// finite number, `e^{2·ln sd}` (`ln_sd`).
    fn variance(&self) -> Option<f64> {
        let s2 = self.sigma * self.sigma;
        let em1 = math::expm1(s2);
        let e = math::exp(2.0 * self.mu + s2);
        Some(if positive_normal(em1) && positive_normal(e) {
            em1 * e
        } else {
            math::exp(2.0 * self.ln_sd())
        })
    }
    /// `√(e^{s²} − 1)·e^{μ + s²/2}`, `s = σ`; the first factor is `σ` where `s²` underflows. Where
    /// a factor is not a normal finite number, `e^{ln_sd}`.
    fn sd(&self) -> Option<f64> {
        let s2 = self.sigma * self.sigma;
        let r = if s2 < f64::MIN_POSITIVE {
            self.sigma
        } else {
            math::sqrt(math::expm1(s2))
        };
        let e = math::exp(self.mu + 0.5 * s2);
        Some(if positive_normal(r) && positive_normal(e) {
            r * e
        } else {
            math::exp(self.ln_sd())
        })
    }
}

impl LogNormal {
    /// `ln sd = μ + s²/2 + L/2`, `s = σ`, `L = ln expm1(s²)`: `2·ln σ` where `s²` underflows, `s² +
    /// log1p(−e^{−s²})` where `e^{s²}` overflows. Halved throughout, as `2μ` can overflow.
    fn ln_sd(&self) -> f64 {
        let s2 = self.sigma * self.sigma;
        let em1 = math::expm1(s2);
        let ln_em1 = if s2 < f64::MIN_POSITIVE {
            2.0 * math::log(self.sigma)
        } else if em1.is_finite() {
            math::log(em1)
        } else {
            s2 + libm::log1p(-math::exp(-s2))
        };
        self.mu + 0.5 * s2 + 0.5 * ln_em1
    }
}

impl ContinuousDensity for LogNormal {
    /// `e^{−z²/2}/(xσ√(2π))` directly while `z²/2 + |ln x| ≤
    /// LOGNORMAL_DD_FROM` = 860 (the size of what the rounding of `z` and of
    /// the exponent scales with); past it, `exp` of the log `−z²/2 − ln x − ln σ
    /// − ln√(2π)` in double-double (`ln_density_dd`):
    /// `LogNormal::new(0.0, 30.0)?.density(2.9293309292758e-310)` (≈ 1.2e185)
    /// would be off by 5.5e-14 relative from the f64 log. Where the quotient
    /// leaves the normal range, `exp` of the f64 log below the threshold.
    fn density(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        let lx = math::log(x);
        let z = self.z_near(x, lx);
        let c = self.sigma * math::sqrt(2.0 * core::f64::consts::PI);
        // A subnormal `x·σ·√(2π)` keeps only its remaining bits (5 at
        // 2e-320), so there the exact `x` divides last. Where `e^{−z²/2}` or
        // `e^{−z²/2}/(σ√(2π))` is not normal while the density can be (a
        // small `x`), `z²/2 > 670` (a subnormal `x·σ` bounds σ below 2e15)
        // and the log form's rounding, `(z²/2 + |ln x|)·ε`, is at most about
        // the density's own sensitivity to σ, `z²`.
        if 0.5 * z * z + math::fabs(lx) <= LOGNORMAL_DD_FROM {
            let e = math::exp(-0.5 * z * z);
            if e >= f64::MIN_POSITIVE {
                let d = x * c;
                // `d` overflows for a huge σ (or x), where `e / d` would read 0.
                if positive_normal(d) {
                    return e / d;
                }
                let n = e / c;
                if n >= f64::MIN_POSITIVE {
                    return n / x;
                }
            }
        }
        let (l, s) = self.ln_density_f64(x);
        if ln_terms_dd_region(l, s, LOGNORMAL_DD_FROM) {
            value_of_dd(1.0, self.ln_density_dd(x))
        } else {
            math::exp(l)
        }
    }
    /// `−z²/2 − ln x − ln σ − ln√(2π)` in f64; where its terms pass
    /// `LOGNORMAL_DD_FROM` in size, or cancel to less than 1e-3 of that size,
    /// the double-double of `density` rounded once.
    fn log_density(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return f64::NEG_INFINITY;
        }
        let (l, s) = self.ln_density_f64(x);
        if ln_terms_dd_region(l, s, LOGNORMAL_DD_FROM) || math::fabs(l) < 1e-3 * s {
            let v = self.ln_density_dd(x);
            v.0 + v.1
        } else {
            l
        }
    }
}

impl LogNormal {
    /// `(ln f, s)` for `x > 0`: the f64 log density and the size of its
    /// terms, `z²/2 + |ln x| + |ln σ|`.
    fn ln_density_f64(&self, x: f64) -> (f64, f64) {
        let lx = math::log(x);
        let z = self.z_near(x, lx);
        let ls = math::log(self.sigma);
        (
            -0.5 * z * z - lx - ls - 0.5 * math::log(2.0 * core::f64::consts::PI),
            0.5 * z * z + math::fabs(lx) + math::fabs(ls),
        )
    }
    /// `z = (ln x − μ)/σ` in f64, `lx = ln x`; from `z_dd` where the rounding of
    /// `lx` would show (`LOGNORMAL_MU_DD_FROM`; never at `μ = 0`).
    fn z_near(&self, x: f64, lx: f64) -> f64 {
        let z = (lx - self.mu) / self.sigma;
        let a = math::fabs(z);
        if math::fabs(self.mu) * (1.0 + a) > LOGNORMAL_MU_DD_FROM * self.sigma
            && a < TWO_PROD_MAX
            && self.sigma < TWO_PROD_MAX
        {
            self.z_dd(x).0
        } else {
            z
        }
    }
    /// `z = (ln x − μ)/σ` in double-double. For `σ < 2⁹⁹⁵` and `|z| < 2⁹⁹⁵`
    /// (`dd_div`'s range), which the callers' regions ensure.
    fn z_dd(&self, x: f64) -> Dd {
        let d = if self.sigma < LOGNORMAL_LN_DD_FROM {
            ln_minus_dd(x, self.mu)
        } else {
            dd_add(ln_dd((x, 0.0)), (-self.mu, 0.0))
        };
        dd_div(d, (self.sigma, 0.0))
    }
    /// `−z²/2 − ln x − ln σ − ln√(2π)` in double-double. Inside the region
    /// `z²/2 < 2453` (each other term is below 745). For `σ ≥ 2⁹⁹⁵`, where
    /// `dd_div` would overflow, `z²/2` is f64: then `|μ| > 2⁹⁸⁸`, and the
    /// rounding of `z` is covered by the sensitivity to `μ`.
    fn ln_density_dd(&self, x: f64) -> Dd {
        let lx = ln_dd((x, 0.0));
        let z2 = if self.sigma < TWO_PROD_MAX {
            let z = self.z_dd(x);
            dd_mul(z, z)
        } else {
            let z = (lx.0 - self.mu) / self.sigma;
            (z * z, 0.0)
        };
        let l = dd_add((-0.5 * z2.0, -0.5 * z2.1), dd_neg(lx));
        let l = dd_add(l, dd_neg(ln_dd((self.sigma, 0.0))));
        dd_add(l, dd_neg(LN_SQRT_2PI_DD))
    }
    /// The smaller tail at `x`, `z = z_near(x, ln x)`: `½·erfc(t)` with `t = |z|/√2`, where
    /// `LOGNORMAL_TAIL_DD_FROM < |z| < 40` and `σ < 2⁹⁹⁵`: `(upper, P, ln P)`,
    /// `upper` when it is the sf. There `z`'s f64 rounding (of `ln x`, of the
    /// division, of `σ√2`) costs `|z|·δz` of the tail, so `t = th + tl` is a
    /// double-double and, to first order, `erfc(th + tl) = erfc(th)·(1 −
    /// tl·g)` with `g = −d ln erfc/dt = 2/(√π·erfcx(th))`; `|tl·g| < 1e-13`,
    /// so the second order is below 1e-26. Past `|z| = 40` the tail is 0 and
    /// its log is `−z²/2` to a few ε relative; `None` outside the region.
    fn tail_dd(&self, x: f64, z: f64) -> Option<(bool, f64, f64)> {
        const FRAC_1_SQRT_2_DD: Dd = (core::f64::consts::FRAC_1_SQRT_2, -4.833_646_656_726_457e-17);
        let a = math::fabs(z);
        if !(a > LOGNORMAL_TAIL_DD_FROM && a < 40.0 && self.sigma < TWO_PROD_MAX) {
            return None;
        }
        let upper = z > 0.0;
        let zd = self.z_dd(x);
        let (th, tl) = dd_mul(if upper { zd } else { dd_neg(zd) }, FRAC_1_SQRT_2_DD);
        let d = tl * (core::f64::consts::FRAC_2_SQRT_PI / erfcx(th));
        let q = 0.5 * crate::special::erfc(th);
        // `ln(½·erfc(t)) = −t² + ln(½·erfcx(t))` where `q` is not normal.
        let ln_q = if q >= f64::MIN_POSITIVE {
            math::log(q)
        } else {
            -th * th + math::log(0.5 * erfcx(th))
        };
        Some((upper, q - q * d, ln_q - d))
    }
}

impl ContinuousCdf for LogNormal {
    /// `Φ(z)`, `z = (ln x − μ)/σ` (`z_near`); the lower tail past `|z| =
    /// LOGNORMAL_TAIL_DD_FROM` with `z` in double-double (`tail_dd`).
    fn cdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        let z = self.z_near(x, math::log(x));
        match self.tail_dd(x, z) {
            Some((false, p, _)) => p,
            _ => STD_NORMAL.cdf(z),
        }
    }
    /// Mirror of `cdf`.
    fn sf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 1.0;
        }
        let z = self.z_near(x, math::log(x));
        match self.tail_dd(x, z) {
            Some((true, p, _)) => p,
            _ => STD_NORMAL.sf(z),
        }
    }
    /// `ln cdf(x)`: the standard normal's `ln_cdf` at `z` (`z_near`), also where the
    /// cdf underflows; past `|z| = 4` from `z` in double-double, as `cdf`.
    /// `−∞` for `x ≤ 0`, `0` at `+∞`, NaN for a NaN `x`.
    /// Matches `scipy.stats.lognorm(s=σ, scale=e^μ).logcdf`.
    fn ln_cdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return f64::NEG_INFINITY;
        }
        let z = self.z_near(x, math::log(x));
        match self.tail_dd(x, z) {
            Some((false, _, ln_p)) => ln_p,
            Some((true, p, _)) => libm::log1p(-p),
            None => STD_NORMAL.ln_cdf(z),
        }
    }
    /// `ln sf(x)`: the standard normal's `ln_sf` at `z` (`z_near`); past `|z| = 4`
    /// from `z` in double-double, as `cdf`. `0` for
    /// `x ≤ 0`, `−∞` at `+∞`, NaN for a NaN `x`. Matches
    /// `scipy.stats.lognorm(s=σ, scale=e^μ).logsf`.
    fn ln_sf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        let z = self.z_near(x, math::log(x));
        match self.tail_dd(x, z) {
            Some((true, _, ln_p)) => ln_p,
            Some((false, p, _)) => libm::log1p(-p),
            None => STD_NORMAL.ln_sf(z),
        }
    }
    /// `exp` of the underlying normal's quantile, with one Newton step on the
    /// tail mass where that tail is at most 1e-10 and `σ·|z| > 16` (`polish_tail`).
    fn quantile(&self, p: f64) -> Result<f64, StatError> {
        Ok(self.polish_tail(self.ln_normal().quantile(p)?, p, false))
    }
    /// `exp` of the underlying normal's `isf`; see `quantile`.
    fn isf(&self, q: f64) -> Result<f64, StatError> {
        Ok(self.polish_tail(self.ln_normal().isf(q)?, q, true))
    }
}

impl LogNormal {
    /// `x = e^w` for the normal quantile `w = μ + σz` at tail mass `t` (the
    /// cdf, or the sf for `upper`). `x` keeps the rounding of `σz`, about
    /// `σ|z|·ε` relative, while its sensitivity to `t` is about `σ/|z|`.
    /// Where `t ≤ POLISH_TAIL_FROM` and `σ|z| > 16`, past which that rounding is above
    /// `polish_root`'s own skip bound (`|ln t|·ε/(2s)` with `ln t ≈ −z²/2` and
    /// `s ≈ |z|/σ`), one `polish_root` step on the tail mass, accurate there
    /// (`tail_dd`), recovers it: `LogNormal::new(0.0, 30.0)?.quantile(1e-20)`
    /// is off by 9e-14 relative without the step.
    fn polish_tail(&self, w: f64, t: f64, upper: bool) -> f64 {
        let x = math::exp(w);
        if t > POLISH_TAIL_FROM || math::fabs(w - self.mu) <= 16.0 {
            return x;
        }
        polish_root(
            x,
            t,
            upper,
            &|x| if upper { self.sf(x) } else { self.cdf(x) },
            &|x| self.log_density(x),
        )
    }
}

/// `exp(μ + σ·z)` with `z` the ziggurat normal (the words of the `Normal`
/// sampler). The `exp` adds a relative error of about `|μ + σ·z|·ε`, at most
/// about 1.6e-13 where the draw is near the ends of the f64 range.
impl Sampler for LogNormal {
    #[inline]
    fn sample<R: RandomSource + ?Sized>(&self, rng: &mut R) -> f64 {
        math::exp(self.mu + self.sigma * std_normal_draw(rng))
    }
}
