use super::{
    FINE_U_FROM, INVERT_BELOW, cornish_fisher_guess, discrete_quantile, floor_i64, invert_from_0,
    ln_fact_ratio_stirling, subnormal_margin,
};
use crate::dd::{Dd, dd_int};
use crate::dist::{Bound, DiscreteCdf, DiscreteMass, DiscreteSampler, Distribution};
use crate::error::StatError;
use crate::math::{self, MAX_EXACT_INT, count_f64};
use crate::rng::{RandomSource, uniform, uniform_fine_ends, uniform52};
use crate::special::elementary::{LN_SQRT_2PI, stirling_del};
use crate::special::incomplete::{poisson_tail_parts, pq_from_parts, value_of_dd};
use crate::special::masses::{poisson_direct, poisson_exponent};

/// `h ≤ f(k)` for the `Poisson(λ)` pmf `f`, the tail test of PTRS; see `binomial_accept`.
#[inline(never)]
fn poisson_accept(lambda: f64, k: f64, h: f64) -> bool {
    math::log(h) <= -lambda + k * math::log(lambda) - crate::special::ln_gamma(k + 1.0)
}

/// `ln 2π`.
const LN_2PI: f64 = 2.0 * LN_SQRT_2PI;

/// Poisson distribution with rate `λ`.
///
/// Convention: support `{0, 1, …}`, `mass(k) = e^{−λ}λ^k/k!`. CDF
/// `P(X ≤ k) = Q(k+1, λ)` (upper regularized incomplete gamma), `sf` the lower
/// `P(k+1, λ)`, each evaluated directly (a finite sum at `k ≤ 29`, see
/// `gamma_q`). Matches `scipy.stats.poisson(λ)`.
///
/// `log_mass` is Loader's (2000) saddle-point form, `−δ(k) − bd0(k, λ)
/// − ½·ln(2πk)`, where `−λ + k·ln λ − lnΓ(k+1)` loses ≈ ε·λ·ln λ. Accuracy: see the table in
/// `dist::discrete`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Poisson {
    lambda: f64,
}

impl Poisson {
    /// Construct with `λ ≥ 0`. At `λ = 0` all mass is at 0.
    ///
    /// # Errors
    /// `DomainError` if `λ` is non-finite or `< 0`.
    ///
    /// ```
    /// use commonstats::dist::discrete::Poisson;
    /// use commonstats::dist::DiscreteMass;
    /// let p = Poisson::new(3.0).unwrap();
    /// assert!((p.mass(2) - 0.22404180765538775).abs() < 1e-12);
    /// assert!(Poisson::new(-1.0).is_err());
    /// ```
    pub fn new(lambda: f64) -> Result<Self, StatError> {
        if !lambda.is_finite() || lambda < 0.0 {
            return Err(StatError::DomainError(
                "Poisson: lambda must be finite and ≥ 0",
            ));
        }
        Ok(Poisson { lambda })
    }
}

impl Distribution for Poisson {
    fn support_min(&self) -> Bound {
        Bound::Finite(0.0)
    }
    fn support_max(&self) -> Bound {
        Bound::PosInfinity
    }
    fn mean(&self) -> Option<f64> {
        Some(self.lambda)
    }
    fn variance(&self) -> Option<f64> {
        Some(self.lambda)
    }
    fn skewness(&self) -> Option<f64> {
        (self.lambda > 0.0).then(|| 1.0 / math::sqrt(self.lambda))
    }
    fn kurtosis_excess(&self) -> Option<f64> {
        (self.lambda > 0.0).then_some(1.0 / self.lambda)
    }
}

impl DiscreteMass for Poisson {
    /// `e^{E}/√(2πk)`, `E = −δ(k) − bd0(k, λ)` (`log_mass`'s form) from
    /// `poisson_exponent`. Rescaled where `e^{E}`
    /// alone would be subnormal. `e^{−λ}` at `k = 0`, and the product
    /// `e^{−λ}·λ^k/k!` of `poisson_direct` for `k` up to 255 where that is in
    /// range. `k − λ` is formed from the exact `k` also above 2⁵³, where `k` is
    /// not always an f64.
    fn mass(&self, k: i64) -> f64 {
        if k < 0 {
            return 0.0;
        }
        if k == 0 {
            return math::exp(-self.lambda);
        }
        if self.lambda == 0.0 {
            return 0.0;
        }
        if let Some(v) = poisson_direct(k, self.lambda) {
            return v;
        }
        let kf = count_f64(k);
        if k > MAX_EXACT_INT {
            return self.mass_above_exact(k);
        }
        value_of_dd(
            1.0 / math::sqrt(core::f64::consts::TAU * kf),
            poisson_exponent((kf, 0.0), self.lambda),
        )
    }
    fn log_mass(&self, k: i64) -> f64 {
        if k < 0 {
            return f64::NEG_INFINITY;
        }
        if k == 0 {
            return 0.0 - self.lambda; // not −0 at λ = 0
        }
        if self.lambda == 0.0 {
            return f64::NEG_INFINITY;
        }
        // Loader (2000): `−δ(k) − bd0(k, λ) − ½·ln(2πk)`, no term of
        // size λ·ln λ (see `ln_binom_saddle`); `E = −δ − bd0` as in `mass`.
        let kf = count_f64(k);
        let ln_f = 0.5 * (LN_2PI + math::log(kf));
        let e = if k > MAX_EXACT_INT {
            self.exponent_above_exact(k)
        } else {
            poisson_exponent((kf, 0.0), self.lambda)
        };
        e.0 + (e.1 - ln_f)
    }
}

impl Poisson {
    #[cold]
    fn mass_above_exact(&self, k: i64) -> f64 {
        let m = 1.0 / math::sqrt(core::f64::consts::TAU * k as f64);
        value_of_dd(m, self.exponent_above_exact(k))
    }
    /// `poisson_exponent` at a `k` above 2⁵³, which may not be an f64, with
    /// `k − λ` from the exact `k`.
    #[cold]
    fn exponent_above_exact(&self, k: i64) -> Dd {
        poisson_exponent(dd_int(k), self.lambda)
    }
}

impl DiscreteCdf for Poisson {
    fn cdf(&self, k: i64) -> f64 {
        if k < 0 {
            return 0.0;
        }
        let (m, e, lower) = poisson_tail_parts(k, self.lambda);
        pq_from_parts(m, e, lower).1
    }
    /// `P(k+1, λ)`, the lower incomplete gamma, the complement of `cdf`'s
    /// `Q(k+1, λ)` evaluated directly.
    fn sf(&self, k: i64) -> f64 {
        if k < 0 {
            return 1.0;
        }
        let (m, e, lower) = poisson_tail_parts(k, self.lambda);
        pq_from_parts(m, e, lower).0
    }
    /// `TooLarge` at `p = 1` (the support is unbounded, so the quantile is
    /// +∞; 0 at `λ = 0`), and where the quantile exceeds `i64::MAX`, e.g.
    /// `Poisson::new(1e19).quantile(0.5)`. About 2 `cdf` calls when the
    /// Cornish–Fisher start is right, `O(log distance)` otherwise (at most about 126).
    fn quantile(&self, p: f64) -> Result<i64, StatError> {
        let sd = math::sqrt(self.lambda);
        let guess = cornish_fisher_guess(self.lambda, sd, 1.0 / sd, p);
        let hi = (self.lambda == 0.0).then_some(0);
        discrete_quantile(self, p, 0, hi, guess, &|k| {
            let (m, e, lower) = poisson_tail_parts(k, self.lambda);
            subnormal_margin((m, e, !lower), p)
        })
    }
}

/// Inversion by sequential search from `k = 0` for `λ < 25` (`INVERT_BELOW`, one `uniform_fine_ends`);
/// PTRS transformed rejection from there (Hörmann 1993, "The transformed
/// rejection method for generating Poisson random variables", Insurance:
/// Mathematics and Economics 12(1):39–45; two uniforms per attempt). A draw
/// above `i64::MAX`, possible only for `λ ≳ 9.2e18`, saturates to `i64::MAX`.
///
/// PTRS accepts on `ln f(k)`. For `λ < 10⁶` it is `−λ + k·ln λ − lnΓ(k+1)`,
/// whose rounding, ≈ ε·λ·ln λ, is ≤ 1.2e-9 there but O(1) by `λ ≈ 10¹⁴` (the
/// variance of the draws would be 4% too large at `λ = 10¹⁵`, 63% at 10¹⁷). From
/// `λ = 10⁶` it is taken in Stirling-difference form, `ln f(k) = −[k·ln(1 +
/// d/λ) − d] − ½·ln(2πk) − δ(k)` with `d = k − λ` (`δ` the Stirling
/// correction; exact log-gammas for `k < 8`), accurate to ≈ ε·|d| absolute,
/// and `k` is formed as an `i64` offset from `⌊λ⌋`, so draws are exact
/// integers above 2⁵³ too (`λ` itself is an f64, so above 2⁵³ it is the
/// nearest representable value to the caller's rate).
///
/// The proposal's position uniform `u` is `uniform()` (2³² grid) below `λ =
/// 10⁶` and `uniform52()` (2⁵²) from there (`FINE_U_FROM`): each `k` near `λ`
/// is hit by ≈ (grid size)/(2.8·√λ) values of `u`, and a single probability
/// carries a lattice error up to that count's reciprocal, ≤ 6.5e-7 below the
/// switch and ≤ 1.9e-6 above it up to `λ = 9.2·10¹⁸`.
///
/// Validated by `tests/dist_oracle/samplers.rs`: χ² fit and moments in
/// `sampler_moments_and_fit`, moments at `λ` up to 10¹⁷ in
/// `sampler_huge_parameter_moments`, pinned draws in `sampler_known_answers`,
/// the `u` switch in `sampler_fine_uniform_above_threshold`.
impl DiscreteSampler for Poisson {
    fn sample<R: RandomSource + ?Sized>(&self, rng: &mut R) -> i64 {
        poisson_draw(self.lambda, rng)
    }
}

/// One `Poisson(λ)` draw, `λ > 0`; see the `Poisson` sampler doc. Takes `λ`
/// rather than a `Poisson` so the `NegBinomial` mixture can call it per draw.
pub(super) fn poisson_draw<R: RandomSource + ?Sized>(lambda: f64, rng: &mut R) -> i64 {
    if lambda < INVERT_BELOW {
        // pmf recurrence f(k) = f(k−1)·λ/k from f(0) = e^{−λ} > e^{−25}.
        let (end, u) = uniform_fine_ends(rng);
        return invert_from_0(end, u * math::exp(lambda), lambda, 0.0);
    }
    // PTRS constants (Hörmann 1993, Algorithm PTRS).
    let b = 0.931 + 2.53 * math::sqrt(lambda);
    let a = -0.059 + 0.02483 * b;
    let inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
    let v_r = 0.9277 - 3.6224 / (b - 2.0);
    if lambda >= FINE_U_FROM {
        // `k = ⌊λ⌋ + j` with integer `j`, so `d = k − λ = j − {λ}` never
        // subtracts two numbers of size λ. `ln f(k) = R(λ; k) − ½·ln(2πλ) −
        // δ(λ)`, R = `ln_fact_ratio_stirling`: the Stirling form above with the
        // `λ`-only terms split off.
        let lam_int = math::floor(lambda);
        let lam_frac = lambda - lam_int;
        let base = lam_int as i64;
        let del_lam = stirling_del(lambda);
        let ln_f_ref = -0.5 * math::log(2.0 * core::f64::consts::PI * lambda) - del_lam;
        loop {
            let u = uniform52(rng) - 0.5;
            let v = uniform(rng);
            let us = 0.5 - u.abs();
            let (ji, j) = floor_i64((2.0 * a / us + b) * u + (lam_frac + 0.43));
            // The tail test reads `kf`, consistent with `d = j − {λ}`. The draw
            // is the exact offset from `⌊λ⌋` while `⌊λ⌋` fits an `i64`; above
            // that the saturating cast (`base + j` would wrap below it).
            let kf = lam_int + j;
            let k = if base == i64::MAX {
                kf as i64
            } else {
                base.saturating_add(ji)
            };
            if us >= 0.07 && v <= v_r {
                return k;
            }
            if kf < 0.0 || (us < 0.013 && v > us) {
                continue;
            }
            let lhs = math::log(v * inv_alpha / (a / (us * us) + b));
            if lhs <= ln_f_ref + ln_fact_ratio_stirling(lambda, del_lam, kf, j - lam_frac) {
                return k;
            }
        }
    }
    loop {
        let u = uniform(rng) - 0.5;
        let v = uniform(rng);
        // `uniform() ∈ (0, 1)` keeps `us > 0`.
        let us = 0.5 - u.abs();
        let k = (2.0 * a / us + b) * u + lambda + 0.43;
        if us >= 0.07 && v <= v_r {
            return k as i64;
        }
        if k < 0.0 || (us < 0.013 && v > us) {
            continue;
        }
        let ki = k as i64;
        if poisson_accept(lambda, count_f64(ki), v * inv_alpha / (a / (us * us) + b)) {
            return ki;
        }
    }
}
