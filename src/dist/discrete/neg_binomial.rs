use super::poisson::poisson_draw;
use super::{cornish_fisher_guess, discrete_quantile, subnormal_margin};
use crate::dd::{Dd, dd_int};
use crate::dist::draws::gamma_draw;
use crate::dist::{Bound, DiscreteCdf, DiscreteMass, DiscreteSampler, Distribution};
use crate::error::StatError;
use crate::math::{self, MAX_EXACT_INT, count_f64};
use crate::rng::RandomSource;
use crate::special::incomplete::{beta_reg_parts, beta_reg_parts_dd, pq_from_parts, value_of_dd};
use crate::special::saddle::{binom_saddle, binom_saddle_dd};

/// Negative-binomial distribution: count of successes before the `r`-th
/// failure, success prob `p`.
///
/// Convention: `r > 0` (real-valued), `p ∈ (0, 1)` is the **success**
/// probability; support `{0, 1, …}`. Oracle is `scipy.stats.nbinom(n=r,
/// p=1−p)` (scipy's `p` is the *failure*-stop probability). `mass(k) =
/// C(k+r−1, k) (1−p)^r p^k`. CDF `P(X ≤ k) = I_{1−p}(r, k+1)`, `sf` its
/// complement `I_p(k+1, r)`, each evaluated directly.
///
/// `log_mass` is `ln(r/(r+k))` plus a binomial log pmf in Loader's
/// (2000) saddle-point form. Accuracy: see the table in `dist::discrete`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NegBinomial {
    r: f64,
    p: f64,
    /// Failure probability `1 − p`, stored rather than recomputed: from
    /// `from_mean_size` it is `θ/(μ + θ)` directly, which keeps its digits when
    /// `μ ≫ θ` puts `p` next to 1.
    q: f64,
}

impl NegBinomial {
    /// Construct with `r > 0`, `p ∈ (0, 1)`.
    ///
    /// # Errors
    /// `DomainError` if `r` non-finite or `≤ 0`; `ProbabilityOutOfRange(p)` if
    /// `p ∉ (0, 1)`.
    ///
    /// ```
    /// use commonstats::dist::discrete::NegBinomial;
    /// use commonstats::dist::DiscreteMass;
    /// let nb = NegBinomial::new(5.0, 0.4).unwrap();
    /// assert!((nb.mass(2) - 0.186624).abs() < 1e-10);
    /// assert!(NegBinomial::new(0.0, 0.4).is_err());
    /// assert!(NegBinomial::new(5.0, 0.0).is_err());
    /// ```
    pub fn new(r: f64, p: f64) -> Result<Self, StatError> {
        if !r.is_finite() || r <= 0.0 {
            return Err(StatError::DomainError(
                "NegBinomial: r must be finite and > 0",
            ));
        }
        if !p.is_finite() || p <= 0.0 || p >= 1.0 {
            return Err(StatError::ProbabilityOutOfRange(p));
        }
        Ok(NegBinomial { r, p, q: 1.0 - p })
    }
    /// Construct from mean `μ` and size `θ`, the parameterization of R's
    /// `dnbinom(k, size = θ, mu = μ)` / `rnbinom(n, size = θ, mu = μ)`:
    /// variance `μ + μ²/θ`. Maps to `r = θ`, `p = μ/(μ + θ)` (success
    /// probability in this type's convention), so `r·p/(1−p) = μ`.
    ///
    /// # Errors
    /// `DomainError` if `mu` or `size` is non-finite or `≤ 0`;
    /// `ProbabilityOutOfRange` if `μ/(μ + θ)` is below `f64::MIN_POSITIVE` or
    /// rounds to 1 in f64.
    ///
    /// ```
    /// use commonstats::dist::discrete::NegBinomial;
    /// use commonstats::dist::{DiscreteMass, Distribution};
    /// let nb = NegBinomial::from_mean_size(3.0, 0.5).unwrap();
    /// assert!((nb.mean().unwrap() - 3.0).abs() < 1e-12);
    /// assert!((nb.variance().unwrap() - (3.0 + 9.0 / 0.5)).abs() < 1e-10);
    /// // R: dnbinom(2, size = 0.5, mu = 3) = 0.104133069094378916
    /// assert!((nb.mass(2) - 0.104_133_069_094_378_92).abs() < 1e-14);
    /// assert!(NegBinomial::from_mean_size(3.0, 0.0).is_err());
    /// ```
    pub fn from_mean_size(mu: f64, size: f64) -> Result<Self, StatError> {
        if !mu.is_finite() || !size.is_finite() || mu <= 0.0 || size <= 0.0 {
            return Err(StatError::DomainError(
                "NegBinomial: mu and size must be finite and > 0",
            ));
        }
        let (p, q) = math::shares(mu, size);
        // A subnormal `p` has too few bits to give `μ` back.
        if p < f64::MIN_POSITIVE {
            return Err(StatError::ProbabilityOutOfRange(p));
        }
        let nb = Self::new(size, p)?;
        Ok(NegBinomial { q, ..nb })
    }
}

impl Distribution for NegBinomial {
    fn support_min(&self) -> Bound {
        Bound::Finite(0.0)
    }
    fn support_max(&self) -> Bound {
        Bound::PosInfinity
    }
    fn mean(&self) -> Option<f64> {
        // `p/q` first: `r·p` can be subnormal where the mean is not.
        Some(self.r * (self.p / self.q))
    }
    fn variance(&self) -> Option<f64> {
        Some(self.r * (self.p / self.q / self.q))
    }
    fn sd(&self) -> Option<f64> {
        Some(math::sqrt(self.r) * (math::sqrt(self.p) / self.q))
    }
}

impl DiscreteMass for NegBinomial {
    /// `r/(r+k)·e^{E}/√f`, `(E, f)` from `binom_saddle` for `b(r; r+k, q)`
    /// (`log_mass`'s form), the exponent kept as a double-double and applied
    /// by `value_of_dd`, so its size adds no
    /// error: `exp(log_mass)` would carry `|log_mass|·ε`, 1.2e-14
    /// relative at `NegBinomial::new(1, 2.2e-56).mass(1)`. What remains is the
    /// error of `E`'s terms: ≤ 7.7ε measured against mpmath, the most at a
    /// non-integer `r` in `(1, 8)` (`stirlerr`'s ln_gamma difference); for `r <
    /// 1` ≤ 4.4ε down to `r = 1e-307`, the `−½·ln r` of `δ(r)` being cancelled
    /// in `binom_saddle` before rounding. `r + k` is finite for every finite `r`, so the ratio needs no
    /// `k/r` overflow guard.
    fn mass(&self, k: i64) -> f64 {
        if k < 0 {
            return 0.0;
        }
        let (e, f) = self.saddle(k);
        value_of_dd(self.r / (self.r + k as f64) / math::sqrt(f), e)
    }
    fn log_mass(&self, k: i64) -> f64 {
        if k < 0 {
            return f64::NEG_INFINITY;
        }
        // `ln(r/(r+k)) + ln b(r; r+k, q)`, `b` the binomial pmf
        // in `ln_binom_saddle` form.
        let kf = count_f64(k);
        let (e, f) = self.saddle(k);
        let core = e.0 + (e.1 - 0.5 * math::log(f));
        let t = kf / self.r;
        let ln_frac = if t.is_finite() {
            -libm::log1p(t)
        } else {
            math::log(self.r) - math::log(self.r + kf)
        };
        ln_frac + core
    }
}

impl NegBinomial {
    /// `(E, f)` of `mass` and `log_mass`. The smaller of the stored `p`, `q` is taken as exact and
    /// the other as its complement: next to 1 the larger one's own rounding would swamp `ln` of it.
    #[inline(always)]
    fn saddle(&self, k: i64) -> (Dd, f64) {
        if k > MAX_EXACT_INT {
            self.saddle_above_exact(k)
        } else if self.q <= self.p {
            binom_saddle(self.r, count_f64(k), self.q)
        } else {
            binom_saddle(count_f64(k), self.r, self.p)
        }
    }
    /// `(E, f)` at a `k` above 2⁵³, which may not be an f64.
    #[cold]
    fn saddle_above_exact(&self, k: i64) -> (Dd, f64) {
        let k = dd_int(k);
        if self.q <= self.p {
            binom_saddle_dd((self.r, 0.0), k, self.q)
        } else {
            binom_saddle_dd(k, (self.r, 0.0), self.p)
        }
    }
    /// The one of `P(X ≤ k)`, `P(X > k)` the kernel evaluates, for `k ≥ 0`:
    /// `I_q(r, k+1)` and its complement `I_p(k+1, r)`, from one kernel call
    /// given both stored `q` and `p`
    /// (`beta_reg_parts`), which evaluates the smaller tail directly. Neither is
    /// rebuilt as `1 −` the other, which would put ε/(2p) relative on a small
    /// `p` (all of it once `1 − p` rounds to 1, as at `from_mean_size` with
    /// `θ ≫ μ`). `k as f64 + 1`: `k + 1` overflows at `k = i64::MAX`, which
    /// the quantile search probes. From 2⁵³ `k + 1` is an exact double-double.
    /// At `r = 1`, `k = 0` the sf is `p` itself; the kernel can be an ulp off.
    fn tail_parts(&self, k: i64) -> (f64, f64, bool) {
        if self.r == 1.0 && k == 0 {
            return (self.p, 0.0, true);
        }
        if k >= MAX_EXACT_INT {
            let (hi, lo) = dd_int(k);
            return beta_reg_parts_dd((self.r, 0.0), (hi, lo + 1.0), self.q, self.p);
        }
        beta_reg_parts(self.r, count_f64(k) + 1.0, self.q, self.p)
    }
    /// `(P(X ≤ k), P(X > k))` for `k ≥ 0`.
    fn tails(&self, k: i64) -> (f64, f64) {
        let (m, e, complement) = self.tail_parts(k);
        pq_from_parts(m, e, complement)
    }
}

impl DiscreteCdf for NegBinomial {
    fn cdf(&self, k: i64) -> f64 {
        if k < 0 {
            return 0.0;
        }
        // The mass at 0 is the stored `q`; `tail_parts` gives it as `1 − p`.
        if self.r == 1.0 && k == 0 {
            return self.q;
        }
        self.tails(k).0
    }
    fn sf(&self, k: i64) -> f64 {
        if k < 0 {
            return 1.0;
        }
        self.tails(k).1
    }
    /// `DomainError` where the quantile exceeds `i64::MAX`: at `p = 1` (the support
    /// is unbounded, so it is +∞), or for a large `r` or a `self.p` near 1.
    /// About 2 `cdf` calls when the Cornish–Fisher start is right, `O(log distance)` otherwise (at most about 126).
    fn quantile(&self, p: f64) -> Result<i64, StatError> {
        let mean = self.r * self.p / self.q;
        let sd = math::sqrt(mean / self.q);
        let guess = cornish_fisher_guess(mean, sd, (1.0 + self.p) / math::sqrt(self.r * self.p), p);
        discrete_quantile(self, p, 0, None, guess, &|k| {
            subnormal_margin(self.tail_parts(k), p)
        })
    }
}

/// Gamma–Poisson mixture: `λ ~ Gamma(shape r, rate (1−p)/p)`, then
/// `X ~ Poisson(λ)`, so `E[X] = E[λ] = r·p/(1−p)`. `λ` is drawn as
/// `G·p/(1−p)` with `G ~ Gamma(r, 1)` from the `Gamma` sampler
/// (Marsaglia–Tsang), which keeps the rate finite for `p` near 0; the Poisson
/// draw is the `Poisson` sampler's, including its saturation at `i64::MAX`. A
/// `λ` that underflows to 0 returns 0.
///
/// Validated by `tests/dist_oracle/samplers.rs`: χ² fit and moments in
/// `sampler_moments_and_fit`, pinned draws in `sampler_known_answers`.
impl DiscreteSampler for NegBinomial {
    fn sample<R: RandomSource + ?Sized>(&self, rng: &mut R) -> i64 {
        let lambda = gamma_draw(self.r, rng) * (self.p / self.q);
        if lambda > 0.0 {
            poisson_draw(lambda, rng)
        } else {
            0
        }
    }
}
