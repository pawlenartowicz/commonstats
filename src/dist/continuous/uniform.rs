use crate::dist::{Bound, ContinuousCdf, ContinuousDensity, Distribution, Sampler};
use crate::error::{StatError, check_prob};
use crate::math::{self, ln_ratio};
use crate::rng::{RandomSource, uniform52};

/// Continuous uniform on `[a, b]`.
///
/// Convention: `a < b`, inclusive support, constant density `1/(b−a)`. Matches
/// `scipy.stats.uniform(loc=a, scale=b−a)`. Where `b − a` overflows (e.g.
/// `Uniform(-1e308, 1e308)`), the density, cdf, sf and entropy use the halved
/// terms `½b − ½a` and `½x − ½a`, which stay finite; draws come from
/// `quantile`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Uniform {
    a: f64,
    b: f64,
}

impl Uniform {
    /// Construct `Uniform[a, b]` with `a < b`.
    ///
    /// # Errors
    /// `DomainError` if non-finite or `a ≥ b`.
    ///
    /// ```
    /// use commonstats::dist::continuous::Uniform;
    /// use commonstats::dist::ContinuousCdf;
    /// let u = Uniform::new(0.0, 1.0).unwrap();
    /// assert!((u.cdf(0.5) - 0.5).abs() < 1e-15);
    /// assert!(Uniform::new(1.0, 0.0).is_err());
    /// ```
    pub fn new(a: f64, b: f64) -> Result<Self, StatError> {
        if !a.is_finite() || !b.is_finite() || a >= b {
            return Err(StatError::DomainError("Uniform: require finite a < b"));
        }
        Ok(Uniform { a, b })
    }
    /// `(s, s·(b − a))`: `s = 1`, or `s = ½` where `b − a` overflows (then
    /// `a < 0 < b`, so `½b − ½a` is finite). Every caller scales its own
    /// differences by `s` too, and `1·v` is exact.
    fn scaled_width(&self) -> (f64, f64) {
        let w = self.b - self.a;
        if w.is_finite() {
            (1.0, w)
        } else {
            (0.5, 0.5 * self.b - 0.5 * self.a)
        }
    }
    /// `ln(b − a)` as `ln w + lo/w − ln s`, `lo` the rounding error of the
    /// width `w` (`two_sum`): near `w = 1` that error is all of `ln w`'s
    /// accuracy.
    fn ln_width(&self) -> f64 {
        let (s, w) = self.scaled_width();
        let (_, lo) = crate::dd::two_sum(s * self.b, -(s * self.a));
        math::log(w) + lo / w - math::log(s)
    }
}

impl Distribution for Uniform {
    fn support_min(&self) -> Bound {
        Bound::Finite(self.a)
    }
    fn support_max(&self) -> Bound {
        Bound::Finite(self.b)
    }
    fn mean(&self) -> Option<f64> {
        // `a + b` overflows only when both are huge and of one sign; halving
        // each first is then exact.
        let m = 0.5 * (self.a + self.b);
        Some(if m.is_finite() {
            m
        } else {
            0.5 * self.a + 0.5 * self.b
        })
    }
    fn variance(&self) -> Option<f64> {
        // `w · (w/12)`, not `w²/12`: `w²` overflows for w past ≈ 1.3e154 while
        // the variance stays finite up to ≈ 4.6e154.
        let w = self.b - self.a;
        Some(w * (w / 12.0))
    }
    fn sd(&self) -> Option<f64> {
        let (s, w) = self.scaled_width();
        Some(w / math::sqrt(12.0) / s)
    }
    fn skewness(&self) -> Option<f64> {
        Some(0.0)
    }
    fn kurtosis_excess(&self) -> Option<f64> {
        Some(-6.0 / 5.0)
    }
    fn entropy(&self) -> Option<f64> {
        Some(self.ln_width())
    }
}

impl ContinuousDensity for Uniform {
    fn density(&self, x: f64) -> f64 {
        // `x < a || x > b` is false for a NaN `x`, and neither branch below
        // reads `x`, so the range check alone would return the constant
        // 1/(b−a) instead of propagating the NaN.
        if x.is_nan() {
            x
        } else if x < self.a || x > self.b {
            0.0
        } else {
            let (s, w) = self.scaled_width();
            s / w
        }
    }
    fn log_density(&self, x: f64) -> f64 {
        if x.is_nan() {
            x
        } else if x < self.a || x > self.b {
            f64::NEG_INFINITY
        } else {
            -self.ln_width()
        }
    }
}

impl ContinuousCdf for Uniform {
    fn cdf(&self, x: f64) -> f64 {
        if x <= self.a {
            0.0
        } else if x >= self.b {
            1.0
        } else {
            let (s, w) = self.scaled_width();
            (s * x - s * self.a) / w
        }
    }
    /// `(b − x)/(b − a)`: `b − x` is exact near `b` (Sterbenz), where
    /// `1 − cdf` would keep only the absolute error of a value near 1.
    fn sf(&self, x: f64) -> f64 {
        if x <= self.a {
            1.0
        } else if x >= self.b {
            0.0
        } else {
            let (s, w) = self.scaled_width();
            (s * self.b - s * x) / w
        }
    }
    /// `ln cdf(x)`: `ln((x − a)/(b − a))` up to the median, `log1p(−sf)`
    /// above it, where `ln` of a cdf near 1 would keep only its absolute
    /// error. `−∞` for `x ≤ a`, `0` for `x ≥ b`, NaN for a NaN `x`. Matches
    /// `scipy.stats.uniform(loc=a, scale=b−a).logcdf`.
    fn ln_cdf(&self, x: f64) -> f64 {
        if x <= self.a {
            return f64::NEG_INFINITY;
        }
        if self.cdf(x) > 0.5 {
            return libm::log1p(-self.sf(x));
        }
        let (s, w) = self.scaled_width();
        ln_ratio(s * x - s * self.a, w)
    }
    /// `ln sf(x)`, the mirror of `ln_cdf`: `ln((b − x)/(b − a))` from the
    /// median up, `log1p(−cdf)` below it. `0` for `x ≤ a`, `−∞` for `x ≥ b`.
    /// Matches `scipy.stats.uniform(loc=a, scale=b−a).logsf`.
    fn ln_sf(&self, x: f64) -> f64 {
        if x >= self.b {
            return f64::NEG_INFINITY;
        }
        if self.sf(x) > 0.5 {
            return libm::log1p(-self.cdf(x));
        }
        let (s, w) = self.scaled_width();
        ln_ratio(s * self.b - s * x, w)
    }
    /// Closed form `a + p·(b − a)`, for `p > ½` from the top as `b − (1 −
    /// p)·(b − a)` (`1 − p` is exact there; `a + p·(b − a)` would lose the
    /// digits of a result small against `a`), clamped to `[a, b]`; `quantile(0)` is `a`
    /// and `quantile(1)` is `b` exactly (the product can round past `b`, and
    /// `0 · (b − a)` is NaN when `b − a` overflows). When `b − a` overflows
    /// (e.g. `Uniform(-1e308, 1e308)`) it uses `a·(1 − p) + b·p`, whose terms
    /// stay finite.
    fn quantile(&self, p: f64) -> Result<f64, StatError> {
        check_prob(p)?;
        if p == 0.0 {
            return Ok(self.a);
        }
        if p == 1.0 {
            return Ok(self.b);
        }
        Ok(self.draw_at(p))
    }
    /// Closed form `b − q·(b − a)`, for `q > ½` from the bottom as `a + (1 −
    /// q)·(b − a)`, clamped to `[a, b]`; `isf(0)` is `b` and
    /// `isf(1)` is `a` exactly. When `b − a` overflows it uses
    /// `b·(1 − q) + a·q`, as `quantile` does.
    fn isf(&self, q: f64) -> Result<f64, StatError> {
        check_prob(q)?;
        if q == 0.0 {
            return Ok(self.b);
        }
        if q == 1.0 {
            return Ok(self.a);
        }
        let w = self.b - self.a;
        let x = if !w.is_finite() {
            self.b * (1.0 - q) + self.a * q
        } else if q > 0.5 {
            self.a + (1.0 - q) * w
        } else {
            self.b - q * w
        };
        Ok(x.max(self.a))
    }
}

/// Inversion of [`CommonStatsRng::uniform52`](crate::rng::CommonStatsRng::uniform52) (two words): `u` on the odd
/// multiples of 2⁻⁵³ in `[2⁻⁵³, 1 − 2⁻⁵³]`, so the draws lie on a grid of step
/// `2⁻⁵²·(b − a)`, rounded to the floats near them.
impl Sampler for Uniform {
    #[inline]
    fn sample<R: RandomSource + ?Sized>(&self, rng: &mut R) -> f64 {
        self.draw_at(uniform52(rng))
    }
}

impl Uniform {
    /// The draw at uniform `p ∈ (0, 1)`: `quantile(p)` without its range check.
    #[inline]
    fn draw_at(&self, p: f64) -> f64 {
        let w = self.b - self.a;
        if !w.is_finite() {
            return (self.a * (1.0 - p) + self.b * p).min(self.b);
        }
        // Both formulas of `quantile`, then a select: no branch on the half.
        let hi = self.b - (1.0 - p) * w;
        let lo = self.a + p * w;
        (if p > 0.5 { hi } else { lo }).min(self.b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_entropy_near_width_one() {
        // ln(1.1 + 2⁻⁵⁰ − 0.1), mpmath; the rounded width alone gives 8.88e-16.
        let h = Uniform::new(0.1, 1.1 + 2f64.powi(-50))
            .unwrap()
            .entropy()
            .unwrap();
        assert!((h / 9.714451465470115e-16 - 1.0).abs() < 1e-15, "{h:e}");
    }

    // The extreme `uniform52` values, 2⁻⁵³ and 1 − 2⁻⁵³, give `a + 2⁻⁵³·w` and `b − 2⁻⁵³·w`
    // within one ulp of the larger end; the overflowing width takes the `quantile` fallback.
    #[test]
    fn uniform_extreme_draws() {
        let e = 2f64.powi(-53);
        for (a, b) in [(0.0, 1.0), (2.0, 6.0), (-3.0, 1e6), (-1e308, 1e308)] {
            let u = Uniform::new(a, b).unwrap();
            let ulp = f64::EPSILON * libm::fmax(libm::fabs(a), libm::fabs(b));
            let w = b - a;
            let (lo, hi) = if w.is_finite() {
                (a + e * w, b - e * w)
            } else {
                (a + e * b - e * a, b - e * b + e * a)
            };
            assert!(libm::fabs(u.draw_at(e) - lo) <= ulp, "{a} {b}");
            assert!(libm::fabs(u.draw_at(1.0 - e) - hi) <= ulp, "{a} {b}");
        }
    }
}
