use crate::dist::draws::std_normal_draw;
use crate::dist::{Bound, ContinuousCdf, ContinuousDensity, Distribution, Sampler};
use crate::error::{StatError, check_prob};
use crate::math::{self, ln_product, loc_scale, positive_normal};
use crate::rng::RandomSource;

/// Cauchy (Lorentz) distribution with location `loc` and scale `scale`.
///
/// Convention: no mean/variance (heavy tails); entropy `ln(4π·scale)`. CDF
/// `½ + atan(z)/π`, `z = (x−loc)/scale`, with the tail beyond `|z| = 1` as
/// `atan(1/|z|)/π` (sf the mirror); quantile `loc + scale·tan(π(p − ½))`,
/// exactly `loc` at `p = ½`. Matches `scipy.stats.cauchy(loc, scale)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cauchy {
    loc: f64,
    scale: f64,
}

impl Cauchy {
    /// Construct with `scale > 0`.
    ///
    /// # Errors
    /// `DomainError` if `loc` is non-finite, or `scale` is non-finite or below `f64::MIN_POSITIVE` (subnormal, zero or negative).
    ///
    /// ```
    /// use commonstats::dist::continuous::Cauchy;
    /// use commonstats::dist::ContinuousCdf;
    /// let c = Cauchy::new(0.0, 1.0).unwrap();
    /// assert!((c.cdf(0.0) - 0.5).abs() < 1e-15);
    /// assert!(Cauchy::new(0.0, 0.0).is_err());
    /// ```
    pub fn new(loc: f64, scale: f64) -> Result<Self, StatError> {
        if !loc.is_finite() || !positive_normal(scale) {
            return Err(StatError::DomainError(
                "Cauchy: loc must be finite, scale finite and ≥ f64::MIN_POSITIVE (normal)",
            ));
        }
        Ok(Cauchy { loc, scale })
    }
}

impl Distribution for Cauchy {
    fn support_min(&self) -> Bound {
        Bound::NegInfinity
    }
    fn support_max(&self) -> Bound {
        Bound::PosInfinity
    }
    fn entropy(&self) -> Option<f64> {
        const FOUR_PI: f64 = 4.0 * core::f64::consts::PI;
        // The sum of logs only where `4π·scale` overflows: near `scale = 1/(4π)` it cancels.
        Some(ln_product(FOUR_PI, self.scale))
    }
}

/// Density and tails are split at `|x − loc| = scale` (`|z| = 1`). Inside, `z =
/// (x − loc)/scale` is at most 1. Outside, `w = scale/|x − loc| = 1/|z| < 1`
/// is formed by one division and takes the place of `z`: `pdf =
/// (w/|x − loc|)/(π(1 + w²))`, its log likewise, tail mass `atan(w)/π`. So no `z²` is formed (it overflows at
/// `|z| ~ 1e154`), nor `z` itself (overflowing at a tiny scale), and the far
/// tail is not `½ − atan(|z|)/π`, which keeps only the ~1e-16 absolute error
/// of a value near ½.
impl ContinuousDensity for Cauchy {
    fn density(&self, x: f64) -> f64 {
        let d = x - self.loc;
        let inv_pi = core::f64::consts::FRAC_1_PI;
        if math::fabs(d) <= self.scale {
            let z = d / self.scale;
            // `(1/π)/scale` first: `π·scale` overflows for scale > 5.7e307.
            return inv_pi / self.scale / (1.0 + z * z);
        }
        let (w, abs_d) = self.tail_ratio(x, d);
        // `w/|x − loc| = scale/(x − loc)²`, formed without the square; where
        // `x − loc` overflowed, `abs_d` is half the distance.
        let q = if d.is_finite() { w } else { 0.5 * w } / abs_d;
        inv_pi * q / (1.0 + w * w)
    }
    fn log_density(&self, x: f64) -> f64 {
        let d = x - self.loc;
        if math::fabs(d) <= self.scale {
            let z = d / self.scale;
            return -math::log(core::f64::consts::PI) - math::log(self.scale) - libm::log1p(z * z);
        }
        let (w, abs_d) = self.tail_ratio(x, d);
        let tail = -libm::log1p(w * w) - math::log(core::f64::consts::PI);
        // `ln(scale/(x − loc)²)` as `ln(w/|x − loc|)` while that is normal:
        // `ln scale − 2·ln|z|` would cancel two logs of size `|ln scale|`.
        let q = w / abs_d;
        if positive_normal(q) && d.is_finite() {
            return math::log(q) + tail;
        }
        // Here the density is not normal, so `|ln pdf| > 708` bounds the
        // cancellation. `abs_d` is half an overflowed `|x − loc|`.
        let ln_d = ln_distance(d, abs_d);
        math::log(self.scale) - 2.0 * ln_d + tail
    }
}

impl Cauchy {
    /// `(w, |d|)` for `|d| > scale`, `d = x − loc`: `w = scale/|d| < 1`. Where
    /// `x − loc` overflows (both near the f64 limit, opposite signs), both
    /// are taken halved, so `|d|` is then half the distance and `w` still the
    /// ratio. NaN for a NaN `x`.
    fn tail_ratio(&self, x: f64, d: f64) -> (f64, f64) {
        if d.is_finite() || d.is_nan() {
            let abs_d = math::fabs(d);
            (self.scale / abs_d, abs_d)
        } else {
            let half = math::fabs(0.5 * x - 0.5 * self.loc);
            (0.5 * self.scale / half, half)
        }
    }
    /// `(cdf, sf)` at `x`: `½ ± atan(z)/π` for `|z| ≤ 1`, where neither is
    /// below ¼; outside, the tail beyond `x` is `atan(w)/π` (`atan(1/|z|) =
    /// π/2 − atan(|z|)`), formed directly, and the other side is `1 −` it.
    fn cdf_sf(&self, x: f64) -> (f64, f64) {
        let d = x - self.loc;
        if math::fabs(d) <= self.scale {
            let c = math::atan(d / self.scale) / core::f64::consts::PI;
            return (0.5 + c, 0.5 - c);
        }
        let tail = math::atan(self.tail_ratio(x, d).0) / core::f64::consts::PI;
        if d < 0.0 {
            (tail, 1.0 - tail)
        } else {
            (1.0 - tail, tail)
        }
    }
    /// `scale·tan(π(t − ½))` for `t ∈ [0, 1]`, the quantile minus `loc`,
    /// exactly 0 at `t = ½` and `∓∞` at the ends. Taken as `∓scale/tan(π·s)` on the smaller side
    /// `s = min(t, 1 − t)` (`1 − t` is exact there), whose `tan(π·s) ≈ π·s`
    /// keeps full relative precision where `tan` near `±π/2` would not. Below `s = 1e-9`, `cot(π·s) =
    /// 1/(π·s)·(1 − (π·s)²/3 − …)` is its leading term to 3e-18, formed as
    /// `(scale/π)/s`: `π·s` is subnormal for a subnormal `s`, and `cot` alone
    /// overflows below `s ≈ 1.8e-309` before the scale can bring it back.
    /// Above `s = ¼` it is `tan(π(½ − s))`.
    fn offset(&self, t: f64) -> f64 {
        if t == 0.5 {
            return 0.0;
        }
        let (s, sign) = if t < 0.5 { (t, -1.0) } else { (1.0 - t, 1.0) };
        if s == 0.25 {
            // The only quartile where `loc ± offset` can cancel to exactly 0: tan(π·r) at a
            // rational r is rational only for 0 and ±1 (Niven), and f64 `1/tan` here gives
            // 1 + 2⁻⁵². Elsewhere the cancellation error stays within ε·|offset|.
            return sign * self.scale;
        }
        if s < 1e-9 {
            // `fabs`: a `t` of −0 is 0, not a sign change.
            return sign * (self.scale * core::f64::consts::FRAC_1_PI) / math::fabs(s);
        }
        if s > 0.25 {
            // `½ − s` is exact here, and both branches stay within π/4, as `tan_small` needs.
            return sign * self.scale * math::tan_small(core::f64::consts::PI * (0.5 - s));
        }
        sign * self.scale / math::tan_small(core::f64::consts::PI * s)
    }
    /// `loc + side·offset(t)`; where that is infinite, twice the same from halved `loc` and
    /// `scale`, as the offset alone can overflow while the sum is an f64.
    fn at_offset(&self, t: f64, side: f64) -> f64 {
        let x = self.loc + side * self.offset(t);
        if x.is_finite() {
            return x;
        }
        let half = Cauchy {
            loc: 0.5 * self.loc,
            scale: 0.5 * self.scale,
        };
        2.0 * (half.loc + side * half.offset(t))
    }
    /// `ln(atan(w)/π)`, the log of the tail beyond `x` for `|d| > scale`, `w =
    /// scale/|d|` (`tail_ratio`). Where `w` is subnormal or 0 it has lost its
    /// bits, and `atan(w) = w·(1 − w²/3 + …)` is `w` to f64 resolution, so the
    /// log is `ln scale − ln|d| − ln π`; `|d|` is twice `tail_ratio`'s where
    /// `x − loc` overflowed. The two logs cancel by at most their size, ≤ 745,
    /// against a result below −708.
    fn ln_far_tail(&self, x: f64, d: f64) -> f64 {
        let (w, abs_d) = self.tail_ratio(x, d);
        let ln_pi = math::log(core::f64::consts::PI);
        if w >= f64::MIN_POSITIVE {
            return math::log(math::atan(w)) - ln_pi;
        }
        let ln_d = ln_distance(d, abs_d);
        math::log(self.scale) - ln_d - ln_pi
    }
}

/// `ln|x − loc|` for the `|x − loc|` of `Cauchy::tail_ratio`, which is halved where `d = x − loc`
/// overflows.
fn ln_distance(d: f64, abs_d: f64) -> f64 {
    math::log(abs_d)
        + if d.is_infinite() {
            core::f64::consts::LN_2
        } else {
            0.0
        }
}

impl ContinuousCdf for Cauchy {
    fn cdf(&self, x: f64) -> f64 {
        self.cdf_sf(x).0
    }
    fn sf(&self, x: f64) -> f64 {
        self.cdf_sf(x).1
    }
    /// `ln cdf(x)`: below `loc − scale` the log of the far tail
    /// (`ln_far_tail`), elsewhere `log1p(−sf)` with the sf from `cdf_sf`, at
    /// most ¾ there. `−∞` at `x = −∞`, `0` at `+∞`, NaN for a NaN `x`. Matches
    /// `scipy.stats.cauchy(loc, scale).logcdf`.
    fn ln_cdf(&self, x: f64) -> f64 {
        let d = x - self.loc;
        if d < -self.scale {
            self.ln_far_tail(x, d)
        } else {
            libm::log1p(-self.cdf_sf(x).1)
        }
    }
    /// `ln sf(x)`, the mirror of `ln_cdf`. Matches
    /// `scipy.stats.cauchy(loc, scale).logsf`.
    fn ln_sf(&self, x: f64) -> f64 {
        let d = x - self.loc;
        if d > self.scale {
            self.ln_far_tail(x, d)
        } else {
            libm::log1p(-self.cdf_sf(x).0)
        }
    }
    fn quantile(&self, p: f64) -> Result<f64, StatError> {
        check_prob(p)?;
        Ok(self.at_offset(p, 1.0))
    }
    /// Symmetry about `loc`: `isf(q) = loc − offset(q)`.
    fn isf(&self, q: f64) -> Result<f64, StatError> {
        check_prob(q)?;
        Ok(self.at_offset(q, -1.0))
    }
}

/// `loc + scale·z₁/z₂` with `z₁`, `z₂` standard normals drawn by the ziggurat,
/// four words on most draws. Reaches about `5·10¹⁷·scale`: `z₂` is never 0.
impl Sampler for Cauchy {
    #[inline]
    fn sample<R: RandomSource + ?Sized>(&self, rng: &mut R) -> f64 {
        let r = std_normal_draw(rng) / std_normal_draw(rng);
        // `scale·r` alone can overflow while the sum is an f64, as in `at_offset`.
        loc_scale(self.loc, self.scale, r)
    }
}
