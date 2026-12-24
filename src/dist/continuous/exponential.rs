use crate::dist::draws::std_exp_draw;
use crate::dist::{Bound, ContinuousCdf, ContinuousDensity, Distribution, Sampler};
use crate::error::{StatError, check_prob};
use crate::math::{self, ln_product, positive_normal};
use crate::rng::RandomSource;
use crate::special::elementary::{LN_SERIES_CUTOFF, ln_1m_exp};

/// Exponential distribution with rate `λ`.
///
/// Convention: **rate** parameterization (`scale = 1/λ`). Density `λ·e^{−λx}`
/// for `x ≥ 0`. sf is the exact `e^{−λx}` (no `1−cdf`). Matches
/// `scipy.stats.expon(scale=1/λ)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Exponential {
    rate: f64,
    inv_rate: f64,
}

impl Exponential {
    /// Construct with `rate λ > 0`.
    ///
    /// # Errors
    /// `DomainError` if `rate` is non-finite or below `f64::MIN_POSITIVE` (subnormal, zero or negative).
    ///
    /// ```
    /// use commonstats::dist::continuous::Exponential;
    /// use commonstats::dist::Distribution;
    /// let e = Exponential::new(2.0).unwrap();
    /// assert_eq!(e.mean(), Some(0.5));
    /// assert!(Exponential::new(0.0).is_err());
    /// ```
    pub fn new(rate: f64) -> Result<Self, StatError> {
        if !positive_normal(rate) {
            return Err(StatError::DomainError(
                "Exponential: rate must be finite and ≥ f64::MIN_POSITIVE (normal)",
            ));
        }
        Ok(Exponential {
            rate,
            inv_rate: 1.0 / rate,
        })
    }
}

/// `ln(1 − e^{−t})` for `t ≥ 0`, given `t` and its log `ln_t` (formed by the
/// caller where `t` itself is subnormal or underflows). Where `ln t` is below
/// `LN_SERIES_CUTOFF`, `ln(1 − e^{−t}) = ln t − t/2 + t²/24 − …` is `ln t` to
/// f64 resolution; else `ln_1m_exp(−t)`. The `ln_cdf` of `Exponential` and
/// `Weibull`.
pub(super) fn ln_neg_expm1(t: f64, ln_t: f64) -> f64 {
    if ln_t < LN_SERIES_CUTOFF {
        ln_t
    } else {
        ln_1m_exp(-t)
    }
}

impl Distribution for Exponential {
    fn support_min(&self) -> Bound {
        Bound::Finite(0.0)
    }
    fn support_max(&self) -> Bound {
        Bound::PosInfinity
    }
    fn mean(&self) -> Option<f64> {
        Some(1.0 / self.rate)
    }
    fn variance(&self) -> Option<f64> {
        Some(self.inv_rate * self.inv_rate)
    }
    fn sd(&self) -> Option<f64> {
        Some(self.inv_rate)
    }
    fn skewness(&self) -> Option<f64> {
        Some(2.0)
    }
    fn kurtosis_excess(&self) -> Option<f64> {
        Some(6.0)
    }
    fn entropy(&self) -> Option<f64> {
        Some(1.0 - math::log(self.rate))
    }
}

impl ContinuousDensity for Exponential {
    fn density(&self, x: f64) -> f64 {
        if x < 0.0 {
            0.0
        } else {
            let e = math::exp(-self.rate * x);
            let d = self.rate * e;
            // `e` subnormal carries few digits; the log form keeps them.
            if e >= f64::MIN_POSITIVE && d.is_normal() {
                d
            } else {
                math::exp(self.log_density(x))
            }
        }
    }
    fn log_density(&self, x: f64) -> f64 {
        if x < 0.0 {
            f64::NEG_INFINITY
        } else {
            math::log(self.rate) - self.rate * x
        }
    }
}

impl ContinuousCdf for Exponential {
    fn cdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            0.0
        } else {
            -math::expm1(-self.rate * x)
        }
    }
    fn sf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            1.0
        } else {
            math::exp(-self.rate * x)
        }
    }
    /// `ln cdf(x) = ln(1 − e^{−λx})` (`ln_neg_expm1`), also where `λx` is
    /// subnormal or underflows. `−∞` for `x ≤ 0`, `0` at `+∞`, NaN for a NaN
    /// `x`. Matches `scipy.stats.expon(scale=1/λ).logcdf`.
    fn ln_cdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return f64::NEG_INFINITY;
        }
        ln_neg_expm1(self.rate * x, ln_product(self.rate, x))
    }
    /// `ln sf(x) = −λx`, exact up to one rounding. `0` for `x ≤ 0`, NaN for a
    /// NaN `x`. Matches `scipy.stats.expon(scale=1/λ).logsf`.
    fn ln_sf(&self, x: f64) -> f64 {
        if x <= 0.0 { 0.0 } else { -self.rate * x }
    }
    /// Closed form `−log1p(−p)/rate`: `ln` of the rounded `1 − p` would keep
    /// only its ~1.1e-16 absolute error, 100% relative below p = 1.1e-16.
    fn quantile(&self, p: f64) -> Result<f64, StatError> {
        check_prob(p)?;
        Ok(-libm::log1p(-p) / self.rate)
    }
    /// Closed form `−ln q / rate`.
    fn isf(&self, q: f64) -> Result<f64, StatError> {
        check_prob(q)?;
        if q == 0.0 {
            return Ok(f64::INFINITY);
        }
        Ok(-math::log(q) / self.rate)
    }
}

/// `E·(1/λ)` with `E` the standard Exponential draw by the ziggurat: one 64-bit
/// word on about 99% of draws, more on a rejection or in the
/// tail. Reaches about `52/λ`. `1/λ` is stored at construction.
impl Sampler for Exponential {
    #[inline]
    fn sample<R: RandomSource + ?Sized>(&self, rng: &mut R) -> f64 {
        std_exp_draw(rng) * self.inv_rate
    }
}
