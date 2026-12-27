use crate::dd::{dd_div, two_sum};
use crate::dist::{Bound, ContinuousCdf, ContinuousDensity, Distribution, Sampler};
use crate::error::StatError;
use crate::math::{self, positive_normal, standardize};
use crate::rng::RandomSource;

/// The distribution of `loc + scale·X` for `X` from `D`, built by [`ContinuousDensity::loc_scale`].
///
/// Convention: `loc` and `scale` as in `scipy.stats`. A finite end of the support is `loc + scale·end` rounded to
/// f64, and there every method gives the value of `D` at its own end. A moment that is `None` for `D` is `None` here.
/// `sample` reads the same random words as `D`.
///
/// Accuracy: that of `D` at `z = (x − loc)/scale`, plus what one rounding of `z` moves the result by. Where the upper
/// end is finite, `sf`, `ln_sf` and `ln_cdf` add that rounding back to first order. Exceptions, with the largest
/// relative error on random points against mpmath:
/// - `sf` and `ln_cdf` closer than about 1e-9 of the scale to a finite upper end: `Beta(2, 3)` 2.6e-14 at 1e-9,
///   2.5e-12 at 1e-10 and 2.6e-8 at 1e-12, `Beta(2, 30)` 3.7e-12 at 1e-9. `ln_sf`: 1.5e-10 at 1e-12. In the last few
///   f64s before the end no digit of `sf` is certain.
/// - `density` and `log_density` near a finite upper end, which have no such correction: `Beta(2, 3)` 3.3e-13 and
///   2.7e-14 at 1e-3 of the scale, 3.3e-10 and 1.3e-11 at 1e-6.
/// - `cdf` near a finite upper end where the density is unbounded there: `Beta(2, 0.1)` 3.2e-12 at 1e-6 of the scale
///   and 1.3e-9 at 1e-9.
/// - `cdf` near a finite lower end other than 0, and `ln_cdf` there where the upper end is infinite: `Uniform(2, 3)`
///   5.5e-10 at 1e-6 of the scale.
/// - A distribution very narrow for its position: `Gamma` with shape 1e6 reaches 5.4e-13 within 5 sd.
/// - `density` where that of `D` is below the normal f64 range and comes from its log: 1.1e-13 for `StudentT` with
///   1 df and scales from 1e-300 to 1e-160.
/// - `quantile` and `isf` where `loc` and `scale·z` nearly cancel keep their absolute accuracy only.
/// - An `x` whose `(x − loc)/scale` overflows or is subnormal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocScale<D> {
    d: D,
    loc: f64,
    scale: f64,
    /// The ends of the support, ±∞ where it has none.
    lo: f64,
    hi: f64,
}

impl<D: Distribution> LocScale<D> {
    pub(in crate::dist) fn new(d: D, loc: f64, scale: f64) -> Result<Self, StatError> {
        if !loc.is_finite() || !positive_normal(scale) {
            return Err(StatError::DomainError(
                "loc_scale: loc must be finite, scale finite and ≥ f64::MIN_POSITIVE (normal)",
            ));
        }
        let end = |b: Bound| match b {
            Bound::Finite(e) => math::loc_scale(loc, scale, e),
            b => b.as_f64(),
        };
        let (min, max) = (d.support_min(), d.support_max());
        let (lo, hi) = (end(min), end(max));
        let leaves = |b, e: f64| matches!(b, Bound::Finite(_)) && !e.is_finite();
        if leaves(min, lo) || leaves(max, hi) || lo == hi {
            return Err(StatError::DomainError(
                "loc_scale: the ends of the support must be finite and distinct after rescaling",
            ));
        }
        Ok(LocScale {
            d,
            loc,
            scale,
            lo,
            hi,
        })
    }
    /// The point of `D` at or beyond an end of the support: its own end or ±∞. `Err(ends of D)` inside, and for NaN.
    /// Compared in `x`, as `(x − loc)/scale` at a rounded end often misses the end of `D`.
    fn end_or(&self, x: f64) -> Result<f64, (f64, f64)> {
        let (lo, hi) = (self.d.support_min().as_f64(), self.d.support_max().as_f64());
        if x < self.lo {
            Ok(f64::NEG_INFINITY)
        } else if x > self.hi {
            Ok(f64::INFINITY)
        } else if x == self.lo {
            Ok(lo)
        } else if x == self.hi {
            Ok(hi)
        } else {
            Err((lo, hi))
        }
    }
    /// `(x − loc)/scale`, kept in the support of `D` for an `x` inside the support.
    fn z(&self, x: f64) -> f64 {
        match self.end_or(x) {
            Ok(z) => z,
            Err((lo, hi)) => {
                let z = standardize(self.loc, self.scale, x);
                if z < lo {
                    lo
                } else if z > hi {
                    hi
                } else {
                    z
                }
            }
        }
    }
    /// `z` and the part of `(x − loc)/scale` it does not hold, 0 unless the upper end is finite and `x` inside: near
    /// that end `sf` is a function of `1 − z`, and the rounding of `z` is large against it.
    fn z_lost(&self, x: f64) -> (f64, f64) {
        if self.hi.is_finite() && self.end_or(x).is_err() {
            let (z, lost) = dd_div(two_sum(x, -self.loc), (self.scale, 0.0));
            if z.is_finite() && lost.is_finite() {
                return (z, lost);
            }
        }
        (self.z(x), 0.0)
    }
}

impl<D: Distribution> Distribution for LocScale<D> {
    fn support_min(&self) -> Bound {
        match self.d.support_min() {
            Bound::Finite(_) => Bound::Finite(self.lo),
            b => b,
        }
    }
    fn support_max(&self) -> Bound {
        match self.d.support_max() {
            Bound::Finite(_) => Bound::Finite(self.hi),
            b => b,
        }
    }
    fn mean(&self) -> Option<f64> {
        Some(math::loc_scale(self.loc, self.scale, self.d.mean()?))
    }
    fn variance(&self) -> Option<f64> {
        self.sd().map(|s| s * s)
    }
    fn sd(&self) -> Option<f64> {
        Some(self.scale * self.d.sd()?)
    }
    fn skewness(&self) -> Option<f64> {
        self.d.skewness()
    }
    fn kurtosis_excess(&self) -> Option<f64> {
        self.d.kurtosis_excess()
    }
    fn entropy(&self) -> Option<f64> {
        Some(self.d.entropy()? + math::log(self.scale))
    }
}

impl<D: ContinuousDensity> ContinuousDensity for LocScale<D> {
    fn density(&self, x: f64) -> f64 {
        let f = self.d.density(self.z(x));
        if positive_normal(f) {
            f / self.scale
        } else {
            math::exp(self.log_density(x))
        }
    }
    fn log_density(&self, x: f64) -> f64 {
        self.d.log_density(self.z(x)) - math::log(self.scale)
    }
}

impl<D: ContinuousDensity + ContinuousCdf> ContinuousCdf for LocScale<D> {
    fn cdf(&self, x: f64) -> f64 {
        self.d.cdf(self.z(x))
    }
    fn sf(&self, x: f64) -> f64 {
        let (z, lost) = self.z_lost(x);
        let s = self.d.sf(z);
        if lost == 0.0 {
            return s;
        }
        let c = lost * self.d.density(z);
        if math::fabs(c) <= 0.5 * s {
            (s - c).min(1.0)
        } else {
            s
        }
    }
    fn ln_cdf(&self, x: f64) -> f64 {
        let (z, lost) = self.z_lost(x);
        let l = self.d.ln_cdf(z);
        if lost == 0.0 {
            return l;
        }
        let c = lost * self.d.density(z);
        let t = c / self.d.cdf(z);
        if math::fabs(c) <= 0.5 * self.d.sf(z) && math::fabs(t) <= 0.5 {
            l + t
        } else {
            l
        }
    }
    fn ln_sf(&self, x: f64) -> f64 {
        let (z, lost) = self.z_lost(x);
        let l = self.d.ln_sf(z);
        if lost == 0.0 {
            return l;
        }
        let c = lost * math::exp(self.d.log_density(z) - l);
        // Next to a lower end that rounding moved, l is 0 and `−c` can be above it.
        if math::fabs(c) <= 0.5 {
            (l - c).min(0.0)
        } else {
            l
        }
    }
    fn quantile(&self, p: f64) -> Result<f64, StatError> {
        Ok(math::loc_scale(self.loc, self.scale, self.d.quantile(p)?))
    }
    fn isf(&self, q: f64) -> Result<f64, StatError> {
        Ok(math::loc_scale(self.loc, self.scale, self.d.isf(q)?))
    }
}

impl<D: ContinuousDensity + Sampler> Sampler for LocScale<D> {
    #[inline]
    fn sample<R: RandomSource + ?Sized>(&self, rng: &mut R) -> f64 {
        math::loc_scale(self.loc, self.scale, self.d.sample(rng))
    }
}
