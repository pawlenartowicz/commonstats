use crate::dist::draws::std_normal_draw;
use crate::dist::{Bound, ContinuousCdf, ContinuousDensity, Distribution, Sampler};
use crate::error::{StatError, check_prob};
use crate::math::{self, loc_scale, positive_normal};
use crate::rng::RandomSource;
use crate::special::elementary::erfcx;
use crate::special::inverse::norm_quantile;

/// Normal (Gaussian) distribution `N(μ, σ)`.
///
/// Convention: `σ` is the **standard deviation** (not variance). Density
/// `φ((x−μ)/σ)/σ`. `kurtosis_excess` is excess (0). Matches `scipy.stats.norm(μ, σ)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Normal {
    pub(super) mean: f64,
    pub(super) sd: f64,
}

impl Normal {
    /// Construct `N(mean, sd)`.
    ///
    /// # Parameters
    /// - `mean`: location `μ` (any finite real).
    /// - `sd`: standard deviation `σ > 0`.
    ///
    /// # Errors
    /// `DomainError` if `mean` is non-finite, or `sd` is non-finite or below `f64::MIN_POSITIVE` (subnormal, zero or negative).
    ///
    /// ```
    /// use commonstats::dist::continuous::Normal;
    /// use commonstats::dist::{ContinuousCdf, Distribution};
    /// let n = Normal::new(0.0, 1.0).unwrap();
    /// assert!((n.cdf(0.0) - 0.5).abs() < 1e-15);
    /// assert_eq!(n.quantile(0.0).unwrap(), f64::NEG_INFINITY);
    /// assert!(Normal::new(0.0, -1.0).is_err());
    /// ```
    pub fn new(mean: f64, sd: f64) -> Result<Self, StatError> {
        if !mean.is_finite() || !positive_normal(sd) {
            return Err(StatError::DomainError(
                "Normal: sd must be finite and ≥ f64::MIN_POSITIVE (normal)",
            ));
        }
        Ok(Normal { mean, sd })
    }
    /// `(x − μ)/(σ√2)`, the erfc argument. Fast path as is; where `x − μ` or
    /// `σ√2` overflows, `z/√2` with `z` from [`Normal::z`].
    fn erfc_arg(&self, x: f64) -> f64 {
        let d = x - self.mean;
        let s = self.sd * core::f64::consts::SQRT_2;
        if (d.is_finite() || !x.is_finite()) && s.is_finite() {
            d / s
        } else {
            self.z(x) / core::f64::consts::SQRT_2
        }
    }
    /// `z = (x − μ)/σ`; where `x − μ` overflows, `2·((x/2 − μ/2)/σ)`, which
    /// is exact up to the same rounding. `σ·√2` is never formed, so no
    /// intermediate overflows for any finite `σ`.
    fn z(&self, x: f64) -> f64 {
        let d = x - self.mean;
        if d.is_finite() || !x.is_finite() {
            d / self.sd
        } else {
            2.0 * ((0.5 * x - 0.5 * self.mean) / self.sd)
        }
    }
    /// `μ + σ·z`; where that is infinite, `2·(μ/2 + (σ/2)·z)`, as `σ·z` alone can overflow while
    /// the sum is an f64.
    fn at_z(&self, z: f64) -> f64 {
        loc_scale(self.mean, self.sd, z)
    }
}

/// `ln Φ(−z)`, the log of the standard normal upper tail. For `z < 0` the
/// tail is above ½ and its log is `log1p(−½·erfc(−z/√2))`, the small lower
/// tail taken directly. For `z ≥ 0`, `ln(½·erfc(z/√2))` while that is
/// normal; past it (`z ≳ 37.5`) `Φ(−z) = ½·e^{−z²/2}·erfcx(z/√2)`, so
/// `ln Φ(−z) = −z²/2 + ln(½·erfcx(z/√2))`, both terms negative (no
/// cancellation). `−(z/2)·z` overflows only where `z²/2` does.
pub(super) fn ln_norm_upper(z: f64) -> f64 {
    let u = z / core::f64::consts::SQRT_2;
    if z < 0.0 {
        return libm::log1p(-0.5 * crate::special::erfc(-u));
    }
    let q = 0.5 * crate::special::erfc(u);
    if q >= f64::MIN_POSITIVE {
        math::log(q)
    } else {
        -(0.5 * z) * z + math::log(0.5 * erfcx(u))
    }
}

impl Distribution for Normal {
    fn support_min(&self) -> Bound {
        Bound::NegInfinity
    }
    fn support_max(&self) -> Bound {
        Bound::PosInfinity
    }
    fn mean(&self) -> Option<f64> {
        Some(self.mean)
    }
    fn variance(&self) -> Option<f64> {
        Some(self.sd * self.sd)
    }
    fn sd(&self) -> Option<f64> {
        Some(self.sd)
    }
    fn skewness(&self) -> Option<f64> {
        Some(0.0)
    }
    fn kurtosis_excess(&self) -> Option<f64> {
        Some(0.0)
    }
    fn entropy(&self) -> Option<f64> {
        Some(
            0.5 * math::log(2.0 * core::f64::consts::PI * core::f64::consts::E)
                + math::log(self.sd),
        )
    }
}

impl ContinuousDensity for Normal {
    fn density(&self, x: f64) -> f64 {
        let z = self.z(x);
        let e = math::exp(-0.5 * z * z);
        let d = e / (self.sd * math::sqrt(2.0 * core::f64::consts::PI));
        // Past |z| ≈ 37.6 `e` is subnormal or the quotient leaves the normal
        // range, and the direct form loses digits or the value; go through the log.
        if e >= f64::MIN_POSITIVE && d.is_normal() {
            d
        } else {
            math::exp(self.log_density(x))
        }
    }
    fn log_density(&self, x: f64) -> f64 {
        let z = self.z(x);
        -0.5 * z * z - math::log(self.sd) - 0.5 * math::log(2.0 * core::f64::consts::PI)
    }
}

impl ContinuousCdf for Normal {
    fn cdf(&self, x: f64) -> f64 {
        // 0.5·erfc(−(x−μ)/(σ√2)) — no 1−cdf cancellation in either tail.
        0.5 * crate::special::erfc(-self.erfc_arg(x))
    }
    fn sf(&self, x: f64) -> f64 {
        0.5 * crate::special::erfc(self.erfc_arg(x))
    }
    /// `ln cdf(x) = ln Φ((x − μ)/σ)`, also where the cdf underflows. Same
    /// kernel as `ln_sf`, on `(μ − x)/σ`. `−∞` at `x = −∞`, `0` at `+∞`, NaN
    /// for a NaN `x`. Matches `scipy.stats.norm(μ, σ).logcdf`.
    fn ln_cdf(&self, x: f64) -> f64 {
        ln_norm_upper(-self.z(x))
    }
    /// `ln sf(x) = ln Φ(−(x − μ)/σ)`, also where the sf underflows; see
    /// `ln_norm_upper`. `0` at `x = −∞`, `−∞` at `+∞`, NaN for a NaN `x`.
    /// Matches `scipy.stats.norm(μ, σ).logsf`.
    fn ln_sf(&self, x: f64) -> f64 {
        ln_norm_upper(self.z(x))
    }
    fn quantile(&self, p: f64) -> Result<f64, StatError> {
        check_prob(p)?;
        Ok(self.at_z(norm_quantile(p)))
    }
    /// Symmetry: `isf(q) = μ − σ·Φ⁻¹(q)`.
    fn isf(&self, q: f64) -> Result<f64, StatError> {
        check_prob(q)?;
        Ok(self.at_z(-norm_quantile(q)))
    }
}

/// `μ + σ·z` with `z` a standard normal drawn by the ziggurat: one 64-bit
/// word on about 99% of draws, more on a rejection or in the
/// tail. Reaches about ±13σ.
impl Sampler for Normal {
    #[inline]
    fn sample<R: RandomSource + ?Sized>(&self, rng: &mut R) -> f64 {
        // Not `mul_add`: the first coordinate of `MultivariateNormal::sample`
        // is the same draw bit for bit, also where `σ·z` overflows.
        self.at_z(std_normal_draw(rng))
    }
}
