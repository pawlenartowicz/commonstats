use super::{EXP_700, discrete_quantile};
use crate::dist::{Bound, DiscreteCdf, DiscreteMass, DiscreteSampler, Distribution};
use crate::error::{StatError, check_prob};
use crate::math;
use crate::rng::{RandomSource, uniform, uniform52};

/// Bernoulli distribution with success probability `p`.
///
/// Convention: support `{0, 1}`, `mass(1) = p`. At `p ∈ {0, 1}` `log_mass` is 0
/// for the certain outcome and `−∞` for the other. Matches
/// `scipy.stats.bernoulli(p)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bernoulli {
    p: f64,
}

impl Bernoulli {
    /// Construct with `p ∈ [0, 1]`.
    ///
    /// # Errors
    /// `ProbabilityOutOfRange(p)` if `p ∉ [0, 1]` or non-finite.
    ///
    /// ```
    /// use commonstats::dist::discrete::Bernoulli;
    /// use commonstats::dist::DiscreteCdf;
    /// let b = Bernoulli::new(0.3).unwrap();
    /// assert_eq!(b.quantile(0.8).unwrap(), 1);
    /// assert!(Bernoulli::new(-0.1).is_err());
    /// ```
    pub fn new(p: f64) -> Result<Self, StatError> {
        check_prob(p)?;
        Ok(Bernoulli { p })
    }
}

impl Distribution for Bernoulli {
    fn support_min(&self) -> Bound {
        Bound::Finite(0.0)
    }
    fn support_max(&self) -> Bound {
        Bound::Finite(1.0)
    }
    fn mean(&self) -> Option<f64> {
        Some(self.p)
    }
    fn variance(&self) -> Option<f64> {
        Some(self.p * (1.0 - self.p))
    }
}

impl DiscreteMass for Bernoulli {
    fn mass(&self, k: i64) -> f64 {
        match k {
            0 => 1.0 - self.p,
            1 => self.p,
            _ => 0.0,
        }
    }
    fn log_mass(&self, k: i64) -> f64 {
        // `log1p(−p)`: `ln(1 − p)` reads 0 once `1 − p` rounds to 1 (p < 1.1e-16).
        match k {
            0 => libm::log1p(-self.p),
            1 => math::log(self.p),
            _ => f64::NEG_INFINITY,
        }
    }
}

impl DiscreteCdf for Bernoulli {
    fn cdf(&self, k: i64) -> f64 {
        if k < 0 {
            0.0
        } else if k == 0 {
            1.0 - self.p
        } else {
            1.0
        }
    }
    /// `p` itself at `k = 0`, not `1 − cdf(0)`.
    fn sf(&self, k: i64) -> f64 {
        if k < 0 {
            1.0
        } else if k == 0 {
            self.p
        } else {
            0.0
        }
    }
    /// `0` iff `p + self.p ≤ 1`, up to the tie tolerance of `discrete_search`.
    /// `quantile(1)` is 1, also where `1 − self.p` rounds to 1; at `self.p = 0` it
    /// is 0.
    fn quantile(&self, p: f64) -> Result<i64, StatError> {
        let hi = i64::from(self.p > 0.0);
        discrete_quantile(self, p, 0, Some(hi), 0.0, &|k| (self.cdf(k) - p) * EXP_700)
    }
}

/// `(u < p) as i64` for one `u = rng.uniform()` when the rarer outcome has
/// probability `m = min(p, 1 − p) ≥ 10⁻³` (`FINE_U_BELOW_P`) or `p ∈ {0, 1}`.
/// For `0 < m < 10⁻³`, where the 2³² grid would put ≥ 1.2e-7 relative error on
/// `m` (and never fire at all for `m < 2⁻³³`), the rarer outcome is drawn
/// exactly: with `t = m·2⁵²` and `x ∈ [0, 2⁵²)` the integer behind one
/// `uniform52()`, it occurs if `x < ⌊t⌋`, not if `x > ⌊t⌋`, and on `x = ⌊t⌋`
/// (probability 2⁻⁵²) the test repeats with `m ← t − ⌊t⌋`, so `P = ⌊t⌋/2⁵² +
/// 2⁻⁵²·(t − ⌊t⌋) = m` exactly (`t`, `⌊t⌋`, `t − ⌊t⌋` and `1 − p` for `p ≥ ½`
/// are all exact in f64).
impl DiscreteSampler for Bernoulli {
    fn sample<R: RandomSource + ?Sized>(&self, rng: &mut R) -> i64 {
        const TWO52: f64 = math::pow2(52);
        let (rare, mut m) = if self.p <= 0.5 {
            (1, self.p)
        } else {
            (0, 1.0 - self.p)
        };
        if m >= FINE_U_BELOW_P || m == 0.0 {
            return (uniform(rng) < self.p) as i64;
        }
        loop {
            let t = m * TWO52;
            let floor_t = math::floor(t);
            let x = uniform52(rng) * TWO52 - 0.5;
            if x != floor_t {
                return if x < floor_t { rare } else { 1 - rare };
            }
            m = t - floor_t;
        }
    }
}

/// Probability of the rarer outcome below which `Bernoulli` takes its uniform
/// from `uniform52` (2⁵² grid) instead of `uniform` (2³²), and then draws it
/// exactly (see its sampler). A probability `P` read off a grid of `G` points is off by up to `1/G` absolute, so by `1/(G·P)`
/// relative: 2.3e-7 at `P = 10⁻³` with `G = 2³²`.
const FINE_U_BELOW_P: f64 = 1e-3;
