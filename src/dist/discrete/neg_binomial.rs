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

/// Negative-binomial distribution: count of failures before the `r`-th
/// success, success prob `p`.
///
/// Convention: that of `scipy.stats.nbinom(n=r, p=p)` and R's
/// `dnbinom(k, size = r, prob = p)`, with `r > 0` real-valued and
/// `p ∈ (0, 1]`; support `{0, 1, …}`. `mass(k) = C(k+r−1, k) p^r (1−p)^k`.
/// CDF `P(X ≤ k) = I_p(r, k+1)`, `sf` its complement `I_{1−p}(k+1, r)`, each
/// evaluated directly.
///
/// `log_mass` is `ln(r/(r+k))` plus a binomial log pmf in Loader's
/// (2000) saddle-point form. Accuracy: see the table in `dist::discrete`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NegBinomial {
    r: f64,
    p: f64,
    /// Failure probability `1 − p`, stored rather than recomputed: from
    /// `from_mean_size` it is `μ/(μ + θ)` directly, which keeps its digits when
    /// `θ ≫ μ` puts `p` next to 1.
    q: f64,
}

impl NegBinomial {
    /// Construct with `r > 0`, `p ∈ (0, 1]`. At `p = 1` all mass is at 0.
    ///
    /// # Errors
    /// `DomainError` if `r` non-finite or `≤ 0`; `ProbabilityOutOfRange(p)` if
    /// `p ∉ (0, 1]` or `p` is subnormal.
    ///
    /// ```
    /// use commonstats::dist::discrete::NegBinomial;
    /// use commonstats::dist::DiscreteMass;
    /// let nb = NegBinomial::new(5.0, 0.4).unwrap();
    /// // SciPy: nbinom.pmf(2, 5, 0.4); R: dnbinom(2, 5, 0.4)
    /// assert!((nb.mass(2) - 0.055296).abs() < 1e-14);
    /// assert!(NegBinomial::new(0.0, 0.4).is_err());
    /// assert!(NegBinomial::new(5.0, 0.0).is_err());
    /// assert!(NegBinomial::new(5.0, 1e-310).is_err());
    /// ```
    pub fn new(r: f64, p: f64) -> Result<Self, StatError> {
        if !r.is_finite() || r <= 0.0 {
            return Err(StatError::DomainError(
                "NegBinomial: r must be finite and > 0",
            ));
        }
        // `mass` forms `p·(r + k)`, which has too few bits at a subnormal `p`.
        if !math::positive_normal(p) || p > 1.0 {
            return Err(StatError::ProbabilityOutOfRange(p));
        }
        Ok(NegBinomial { r, p, q: 1.0 - p })
    }
    /// Construct from mean `μ` and size `θ`, the parameterization of R's
    /// `dnbinom(k, size = θ, mu = μ)` / `rnbinom(n, size = θ, mu = μ)`:
    /// variance `μ + μ²/θ`. Maps to `r = θ`, `p = θ/(μ + θ)`, so
    /// `r·(1−p)/p = μ`. At `μ = 0` all mass is at 0.
    ///
    /// # Errors
    /// `DomainError` if `mu` or `size` is non-finite, `mu < 0` or `size ≤ 0`;
    /// `ProbabilityOutOfRange` if `mu > 0` and `1 − p = μ/(μ + θ)` is below `f64::MIN_POSITIVE` or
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
        if !mu.is_finite() || !size.is_finite() || mu < 0.0 || size <= 0.0 {
            return Err(StatError::DomainError(
                "NegBinomial: mu must be finite and ≥ 0, size finite and > 0",
            ));
        }
        let (q, p) = math::shares(mu, size);
        // A subnormal `q` has too few bits to give `μ` back.
        if (mu > 0.0 && q < f64::MIN_POSITIVE) || q >= 1.0 {
            return Err(StatError::ProbabilityOutOfRange(q));
        }
        Ok(NegBinomial { r: size, p, q })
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
        Some(self.odds_times(self.r))
    }
    fn variance(&self) -> Option<f64> {
        Some(if self.q == 1.0 {
            self.r / self.p / self.p
        } else {
            self.r * (self.q / self.p / self.p)
        })
    }
    fn sd(&self) -> Option<f64> {
        Some(if self.q == 1.0 {
            math::sqrt(self.r) / self.p
        } else {
            math::sqrt(self.r) * (math::sqrt(self.q) / self.p)
        })
    }
}

impl DiscreteMass for NegBinomial {
    /// `r/(r+k)·e^{E}/√f`, `(E, f)` from `binom_saddle` for `b(r; r+k, p)`
    /// (`log_mass`'s form), the exponent kept as a double-double and applied
    /// by `value_of_dd`, so its size adds no
    /// error: `exp(log_mass)` would carry `|log_mass|·ε`, 1.2e-14
    /// relative at `NegBinomial::from_mean_size(2.2e-56, 1).mass(1)`. What remains is the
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
        // `ln(r/(r+k)) + ln b(r; r+k, p)`, `b` the binomial pmf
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
    /// `x·q/p`. `q/p` first: `x·q` can be subnormal where the product is not. At a tiny `p`, where
    /// `q` rounds to 1, `q/p` can overflow where the product does not, so there it is `x/p`.
    fn odds_times(&self, x: f64) -> f64 {
        if self.q == 1.0 {
            x / self.p
        } else {
            x * (self.q / self.p)
        }
    }
    /// `(E, f)` of `mass` and `log_mass`. The smaller of the stored `p`, `q` is taken as exact and
    /// the other as its complement: next to 1 the larger one's own rounding would swamp `ln` of it.
    #[inline(always)]
    fn saddle(&self, k: i64) -> (Dd, f64) {
        if k > MAX_EXACT_INT {
            self.saddle_above_exact(k)
        } else if self.p <= self.q {
            binom_saddle(self.r, count_f64(k), self.p)
        } else {
            binom_saddle(count_f64(k), self.r, self.q)
        }
    }
    /// `(E, f)` at a `k` above 2⁵³, which may not be an f64.
    #[cold]
    fn saddle_above_exact(&self, k: i64) -> (Dd, f64) {
        let k = dd_int(k);
        if self.p <= self.q {
            binom_saddle_dd((self.r, 0.0), k, self.p)
        } else {
            binom_saddle_dd(k, (self.r, 0.0), self.q)
        }
    }
    /// The one of `P(X ≤ k)`, `P(X > k)` the kernel evaluates, for `k ≥ 0`:
    /// `I_p(r, k+1)` and its complement `I_q(k+1, r)`, from one kernel call
    /// given both stored `p` and `q`
    /// (`beta_reg_parts`), which evaluates the smaller tail directly. Neither is
    /// rebuilt as `1 −` the other, which would put ε/(2q) relative on a small
    /// `q` (all of it once `p` rounds to 1, as at `from_mean_size` with
    /// `θ ≫ μ`). `k as f64 + 1`: `k + 1` overflows at `k = i64::MAX`, which
    /// the quantile search probes. From 2⁵³ `k + 1` is an exact double-double.
    fn tail_parts(&self, k: i64) -> (f64, f64, bool) {
        if k >= MAX_EXACT_INT {
            let (hi, lo) = dd_int(k);
            return beta_reg_parts_dd((self.r, 0.0), (hi, lo + 1.0), self.p, self.q);
        }
        beta_reg_parts(self.r, count_f64(k) + 1.0, self.p, self.q)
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
        // The mass at 0 is `p` itself; the kernel can be an ulp off, here and in `sf`.
        if self.r == 1.0 && k == 0 {
            return self.p;
        }
        self.tails(k).0
    }
    fn sf(&self, k: i64) -> f64 {
        if k < 0 {
            return 1.0;
        }
        if self.r == 1.0 && k == 0 {
            return self.q;
        }
        self.tails(k).1
    }
    /// `TooLarge` where the quantile exceeds `i64::MAX`: at `p = 1` (the support
    /// is unbounded, so it is +∞; 0 at a success probability of 1), or for a large `r` or a success probability near 0.
    /// About 2 `cdf` calls when the Cornish–Fisher start is right, `O(log distance)` otherwise (at most about 126).
    fn quantile(&self, p: f64) -> Result<i64, StatError> {
        let mean = self.r * self.q / self.p;
        let sd = math::sqrt(mean / self.p);
        let guess = cornish_fisher_guess(mean, sd, (1.0 + self.q) / math::sqrt(self.r * self.q), p);
        let hi = (self.q == 0.0).then_some(0);
        discrete_quantile(self, p, 0, hi, guess, &|k| {
            subnormal_margin(self.tail_parts(k), p)
        })
    }
}

/// Gamma–Poisson mixture: `λ ~ Gamma(shape r, rate p/(1−p))`, then
/// `X ~ Poisson(λ)`, so `E[X] = E[λ] = r·(1−p)/p`. `λ` is drawn as
/// `G·(1−p)/p` with `G ~ Gamma(r, 1)` from the `Gamma` sampler
/// (Marsaglia–Tsang), which keeps the rate finite for `p` near 1; the Poisson
/// draw is the `Poisson` sampler's, including its saturation at `i64::MAX`. A
/// `λ` that underflows to 0 returns 0.
///
/// Validated by `tests/dist_oracle/samplers.rs`: χ² fit and moments in
/// `sampler_moments_and_fit`, pinned draws in `sampler_known_answers`.
impl DiscreteSampler for NegBinomial {
    fn sample<R: RandomSource + ?Sized>(&self, rng: &mut R) -> i64 {
        let lambda = self.odds_times(gamma_draw(self.r, rng));
        if lambda > 0.0 {
            poisson_draw(lambda, rng)
        } else {
            0
        }
    }
}
