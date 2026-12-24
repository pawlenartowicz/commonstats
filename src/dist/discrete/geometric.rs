use super::{EXP_700, HALF_ULP_1, TIE_REL, discrete_quantile};
use crate::dd::{dd_div, dd_mul, ln_dd, two_sum};
use crate::dist::draws::std_exp_draw;
use crate::dist::{Bound, DiscreteCdf, DiscreteMass, DiscreteSampler, Distribution};
use crate::error::{StatError, check_prob};
use crate::math::{self, count_f64};
use crate::rng::RandomSource;
use crate::special::incomplete::{value_of_dd, value_of_parts};

/// Geometric distribution (number of trials until first success).
///
/// Convention: **1-indexed** (support `{1, 2, …}`, like scipy `geom`), NOT the
/// number-of-failures form. `mass(k) = (1−p)^{k−1} p`. CDF `1 − (1−p)^k`.
/// Matches `scipy.stats.geom(p)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Geometric {
    p: f64,
    /// `ln(1 − p)`, the rate of every tail.
    ln_q: f64,
}

impl Geometric {
    /// Construct with `p ∈ (0, 1]`.
    ///
    /// # Errors
    /// `ProbabilityOutOfRange(p)` if `p ∉ (0, 1]` or non-finite.
    ///
    /// ```
    /// use commonstats::dist::discrete::Geometric;
    /// use commonstats::dist::DiscreteMass;
    /// let g = Geometric::new(0.25).unwrap();
    /// assert_eq!(g.mass(0), 0.0);
    /// assert!((g.mass(1) - 0.25).abs() < 1e-15);
    /// assert!(Geometric::new(0.0).is_err());
    /// ```
    pub fn new(p: f64) -> Result<Self, StatError> {
        if !p.is_finite() || p <= 0.0 || p > 1.0 {
            return Err(StatError::ProbabilityOutOfRange(p));
        }
        Ok(Geometric {
            p,
            ln_q: libm::log1p(-p),
        })
    }
}

impl Distribution for Geometric {
    fn support_min(&self) -> Bound {
        Bound::Finite(1.0)
    }
    fn support_max(&self) -> Bound {
        Bound::PosInfinity
    }
    fn mean(&self) -> Option<f64> {
        Some(1.0 / self.p)
    }
    fn variance(&self) -> Option<f64> {
        // Not over `p²`, which is subnormal below about 1.5e-154.
        Some((1.0 - self.p) / self.p / self.p)
    }
    fn sd(&self) -> Option<f64> {
        Some(math::sqrt(1.0 - self.p) / self.p)
    }
}

/// Largest `|E|` at which `Geometric::mass` keeps its f64 exponent `E = (k −
/// 1)·log1p(−p)`. Its rounding costs about 0.7ε·|E| (two roundings, no
/// cancellation), and on the reference values the first row above 5e-15 is at |E| =
/// 34.4; below 30 the worst is 4.5e-15.
const GEOMETRIC_DD_FROM: f64 = 30.0;

impl DiscreteMass for Geometric {
    /// `p·e^{E}`, `E = (k − 1)·ln(1 − p)`, rescaled where `e^{E}` alone would
    /// be subnormal, so a subnormal mass is rounded once. `ln p` stays out of
    /// the exponent: `exp(log_mass)` would carry `|ln p|·ε` more, 110ε at `p =
    /// 1e-300`, where `mass(1)` is `p` exactly. `E` is the f64
    /// `(k − 1)·log1p(−p)` while `|E| ≤ GEOMETRIC_DD_FROM` (30), about
    /// 0.7ε·`|E|` relative; past it a double-double (`ln_dd` of the exact `1 − p`, times
    /// the exact `k − 1`), so its size adds no error.
    fn mass(&self, k: i64) -> f64 {
        if k < 1 {
            return 0.0;
        }
        if self.p >= 1.0 {
            return if k == 1 { 1.0 } else { 0.0 };
        }
        let km1 = count_f64(k) - 1.0;
        let e = km1 * self.ln_q;
        if e.abs() <= GEOMETRIC_DD_FROM {
            return value_of_parts(self.p, e);
        }
        // `k − 1` exact as a double-double: past 2⁵³ the f64 `km1` is off by
        // up to 1, which the double-double `E` would show (3e-15 at k ≈ 1e16).
        let km1_lo = ((k as i128 - 1) - km1 as i128) as f64;
        value_of_dd(self.p, dd_mul(ln_dd(two_sum(1.0, -self.p)), (km1, km1_lo)))
    }
    fn log_mass(&self, k: i64) -> f64 {
        if k < 1 {
            return f64::NEG_INFINITY;
        }
        // p=1: only k=1 has mass; (1-p)=0 ⇒ ln 0 = −∞ for k>1, but k=1 term is p.
        if self.p >= 1.0 {
            return if k == 1 { 0.0 } else { f64::NEG_INFINITY };
        }
        (k as f64 - 1.0) * self.ln_q + math::log(self.p)
    }
}

impl DiscreteCdf for Geometric {
    fn cdf(&self, k: i64) -> f64 {
        if k < 1 {
            return 0.0;
        }
        -math::expm1(count_f64(k) * self.ln_q) // 1 - (1-p)^k
    }
    /// `(1 − p)^k` as `exp(k·log1p(−p))`.
    fn sf(&self, k: i64) -> f64 {
        if k < 1 {
            return 1.0;
        }
        math::exp(count_f64(k) * self.ln_q)
    }
    /// `DomainError` where the root exceeds `i64::MAX`: `p = 1` for any
    /// `self.p < 1` (the support is unbounded, so the quantile is +∞), or a
    /// tiny `self.p`. At `self.p = 1` all mass is at `k = 1`, so `quantile(1)`
    /// is 1. Above 2⁵³ the closed form `⌈ln(1 − p)/ln(1 − self.p)⌉` is a
    /// double-double, so the answer is the exact integer there too; many
    /// neighbouring `k` then share one f64 `cdf`, so `quantile(cdf(k))` need not be `k`.
    fn quantile(&self, p: f64) -> Result<i64, StatError> {
        check_prob(p)?;
        let k = self.root(p);
        let mut closed = false;
        // Near an integer ratio the rounded closed form can be one off: settle by
        // the same comparison as `discrete_quantile` on k − 1 and k.
        if p > 0.0 && p < 1.0 && self.p < 1.0 && (2.0..9.0e15).contains(&k) {
            let r = libm::log1p(-p) / self.ln_q;
            // Above 4ε·r = 0.5 the sf's own rounding (~ε·r in k) is as large as the
            // closed form's error, so the recheck would only add noise.
            let tol = 4.0 * f64::EPSILON * r;
            // The tie tolerance of `discrete_quantile`, in units of `k`.
            let slack = tol + (TIE_REL + HALF_ULP_1 / (1.0 - p)) / -self.ln_q;
            if tol >= 0.5 {
                // There the f64 closed form is a few units off: the
                // double-double one below.
                closed = true;
            } else if (r - math::floor(r + 0.5)).abs() <= slack {
                return discrete_quantile(self, p, 1, None, k, &|k| (self.cdf(k) - p) * EXP_700);
            }
        }
        // 2⁶³ = `i64::MAX + 1`, exact in f64.
        const TWO63: f64 = math::pow2(63);
        if closed || (9.0e15..=TWO63 * (1.0 + 1e-15)).contains(&k) {
            let r = if self.p < 1e-100 {
                // `ln(1 − t) = −t` to 1e-80 relative; 2⁶⁰⁰ keeps the low parts
                // of the division off the subnormal range.
                const SCALE: f64 = math::pow2(600);
                dd_div((p * SCALE, 0.0), (self.p * SCALE, 0.0))
            } else {
                dd_div(ln_dd(two_sum(1.0, -p)), ln_dd(two_sum(1.0, -self.p)))
            };
            let hi = math::floor(r.0);
            let ki = hi as i128 + math::ceil((r.0 - hi) + r.1) as i128;
            return i64::try_from(ki)
                .map_err(|_| StatError::DomainError("quantile exceeds i64::MAX"));
        }
        if k >= TWO63 {
            return Err(StatError::DomainError("quantile exceeds i64::MAX"));
        }
        Ok(k as i64)
    }
}

impl Geometric {
    /// The quantile as an f64, `≥ 1`: the smallest `k` with `1 − (1−p)^k ≥ q`,
    /// `⌈ln(1−q)/ln(1−p)⌉`; `+∞` at `q = 1`. `log1p`: `ln` of a rounded `1 −
    /// p` is off by ≈ ε/p relative for small `p`.
    fn root(&self, q: f64) -> f64 {
        if q == 0.0 || self.p >= 1.0 {
            return 1.0;
        }
        math::ceil(libm::log1p(-q) / self.ln_q).max(1.0)
    }
}

/// `1 + ⌊E/−ln(1 − p)⌋` with `E` the standard Exponential draw of the
/// `Exponential` sampler (its words): the integer part of an exponential
/// variate is geometric. `E` reaches 52, so `k` reaches about `52/p`. A draw
/// above `i64::MAX`, possible only for `p < 6·10⁻¹⁸`, saturates
/// to `i64::MAX`, as the `Poisson` sampler's does (`quantile` returns an error
/// there). Validated by `tests/dist_oracle/samplers.rs`: χ² fit in
/// `sampler_moments_and_fit`, moments at `p = 10⁻⁴` in
/// `sampler_fine_uniform_small_probability`.
impl DiscreteSampler for Geometric {
    fn sample<R: RandomSource + ?Sized>(&self, rng: &mut R) -> i64 {
        ((std_exp_draw(rng) / -self.ln_q) as i64).saturating_add(1)
    }
}
