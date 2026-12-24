use super::Gamma;
use super::gamma::{gamma_density, gamma_log_density};
use crate::dist::{Bound, ContinuousCdf, ContinuousDensity, Distribution, Sampler};
use crate::error::StatError;
use crate::math::{self, positive_normal};
use crate::rng::RandomSource;

/// Chi-squared distribution `χ²(k)`.
///
/// Convention: `k` degrees of freedom (`> 0`, real-valued). `χ²(k) = Gamma(k/2,
/// rate 1/2)`. CDF `P(k/2, x/2)`; sf via `Q`, finite sums at whole `k ≤ 60`
/// (`gamma_p`), and for `ln_sf` also at whole `k ≤ 240` with `k ≤ x ≤ 1400`. Quantile = `Gamma`'s:
/// a closed form at `k = 1` and `k = 2`, else Schwarzian–Newton steps on `ln P` or `ln Q`,
/// whichever tail is smaller.
/// `density(0)` is `+∞` for `k < 2` (singular at 0), `½` at `k = 2` and `0`
/// for `k > 2`. Matches
/// `scipy.stats.chi2(k)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChiSquared {
    k: f64,
}

impl ChiSquared {
    /// Construct `χ²(k)` with `k > 0`.
    ///
    /// # Errors
    /// `DomainError` if `k` is non-finite or below `f64::MIN_POSITIVE` (subnormal, zero or negative).
    ///
    /// ```
    /// use commonstats::dist::continuous::ChiSquared;
    /// use commonstats::dist::Distribution;
    /// let c = ChiSquared::new(4.0).unwrap();
    /// assert_eq!(c.mean(), Some(4.0));
    /// assert!(ChiSquared::new(0.0).is_err());
    /// ```
    pub fn new(k: f64) -> Result<Self, StatError> {
        if !positive_normal(k) {
            return Err(StatError::DomainError(
                "ChiSquared: k must be finite and ≥ f64::MIN_POSITIVE (normal)",
            ));
        }
        Ok(ChiSquared { k })
    }
}

impl Distribution for ChiSquared {
    fn support_min(&self) -> Bound {
        Bound::Finite(0.0)
    }
    fn support_max(&self) -> Bound {
        Bound::PosInfinity
    }
    fn mean(&self) -> Option<f64> {
        Some(self.k)
    }
    fn variance(&self) -> Option<f64> {
        Some(2.0 * self.k)
    }
    // `2·√(k/2)` and `2·√(2/k)`: `2k` and `8/k` overflow at the ends of the range of `k`.
    fn sd(&self) -> Option<f64> {
        Some(2.0 * math::sqrt(0.5 * self.k))
    }
    fn skewness(&self) -> Option<f64> {
        Some(2.0 * math::sqrt(2.0 / self.k))
    }
    fn kurtosis_excess(&self) -> Option<f64> {
        Some(12.0 / self.k)
    }
}

impl ContinuousDensity for ChiSquared {
    /// `Gamma(k/2, ½)`'s density, from the incomplete gamma prefactor
    /// (`gamma_density`).
    fn density(&self, x: f64) -> f64 {
        if x < 0.0 {
            return 0.0;
        }
        gamma_density(0.5 * self.k, 0.5, x)
    }
    fn log_density(&self, x: f64) -> f64 {
        // χ²(k) = Gamma(shape k/2, rate 1/2).
        gamma_log_density(0.5 * self.k, 0.5, x)
    }
}

/// All are `Gamma(k/2, rate ½)`'s (`as_gamma`): `P(k/2, x/2)`, `Q(k/2, x/2)`,
/// their logs and its quantile solver.
impl ContinuousCdf for ChiSquared {
    fn cdf(&self, x: f64) -> f64 {
        self.as_gamma().cdf(x)
    }
    fn sf(&self, x: f64) -> f64 {
        self.as_gamma().sf(x)
    }
    /// `ln cdf(x) = ln P(k/2, x/2)`, also where the cdf underflows: `Gamma(k/2,
    /// rate ½)`'s `ln_cdf`. `−∞` for `x ≤ 0`, NaN for a NaN `x`. Matches
    /// `scipy.stats.chi2(k).logcdf`.
    fn ln_cdf(&self, x: f64) -> f64 {
        self.as_gamma().ln_cdf(x)
    }
    /// `ln sf(x) = ln Q(k/2, x/2)`, also where the sf underflows: `Gamma(k/2,
    /// rate ½)`'s `ln_sf`. `0` for `x ≤ 0`, `−∞` at `+∞`, NaN for a NaN `x`.
    /// Matches `scipy.stats.chi2(k).logsf`.
    fn ln_sf(&self, x: f64) -> f64 {
        self.as_gamma().ln_sf(x)
    }
    fn quantile(&self, p: f64) -> Result<f64, StatError> {
        self.as_gamma().quantile(p)
    }
    /// Solved on the tail mass `q` itself for `q ≤ 0.5`; see `Gamma::isf`.
    fn isf(&self, q: f64) -> Result<f64, StatError> {
        self.as_gamma().isf(q)
    }
}

impl ChiSquared {
    /// The same distribution as `Gamma(k/2, rate ½)`, whose cdf, sf, quantile
    /// solver and sampler are used.
    fn as_gamma(&self) -> Gamma {
        Gamma {
            shape: 0.5 * self.k,
            rate: 0.5,
            inv_rate: 2.0,
        }
    }
}

/// `Gamma(k/2, rate ½)`'s Marsaglia–Tsang sampler (a variable number of
/// uniforms per draw), not inversion: the same draws as `2·Gamma(k/2, 1)`.
impl Sampler for ChiSquared {
    fn sample<R: RandomSource + ?Sized>(&self, rng: &mut R) -> f64 {
        self.as_gamma().sample(rng)
    }
}
