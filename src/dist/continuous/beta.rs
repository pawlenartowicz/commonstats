use crate::dist::draws::{DIRECT_FROM, gamma_draw, ln_gamma_pair_draw};
use crate::dist::{Bound, ContinuousCdf, ContinuousDensity, Distribution, Sampler};
use crate::error::{StatError, check_prob};
use crate::math::{self, positive_normal};
use crate::rng::RandomSource;
use crate::special::incomplete::{BetaConst, inv_x_beta, ln_beta_const, stored_beta_const};
use crate::special::inverse::{inv_beta_reg_upper, inv_beta_reg_with};
use crate::special::saddle::{BetaPoint, beta_lambda, beta_saddle_dev};

/// Beta distribution `Beta(α, β)` on `[0, 1]`.
///
/// Convention: standard two-parameter Beta. Density
/// `x^{α−1}(1−x)^{β−1}/B(α,β)`. CDF `I_x(α,β)`, sf `I_{1−x}(β,α)`, a finite sum
/// where the second shape is an integer up to 10 (`beta_reg`); quantile
/// `inv_beta_reg`, isf the root of the sf itself. Matches
/// `scipy.stats.beta(α, β)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Beta {
    alpha: f64,
    beta: f64,
    /// `stored_beta_const(alpha, beta)`.
    k: BetaConst,
}

impl Beta {
    /// Construct with `α > 0`, `β > 0`.
    ///
    /// # Errors
    /// `DomainError` if either parameter is non-finite or below `f64::MIN_POSITIVE` (subnormal, zero or negative).
    ///
    /// ```
    /// use commonstats::dist::continuous::Beta;
    /// use commonstats::dist::ContinuousCdf;
    /// let b = Beta::new(2.0, 3.0).unwrap();
    /// assert!((b.cdf(1.0) - 1.0).abs() < 1e-15);
    /// assert!(Beta::new(0.0, 3.0).is_err());
    /// ```
    #[inline]
    pub fn new(alpha: f64, beta: f64) -> Result<Self, StatError> {
        if !positive_normal(alpha) || !positive_normal(beta) {
            return Err(StatError::DomainError(
                "Beta: alpha and beta must be finite and ≥ f64::MIN_POSITIVE (normal)",
            ));
        }
        let k = stored_beta_const(alpha, beta);
        Ok(Beta { alpha, beta, k })
    }
}

impl Distribution for Beta {
    fn support_min(&self) -> Bound {
        Bound::Finite(0.0)
    }
    fn support_max(&self) -> Bound {
        Bound::Finite(1.0)
    }
    fn mean(&self) -> Option<f64> {
        Some(math::shares(self.alpha, self.beta).0)
    }
    /// `ab/((a+b)²(a+b+1))`; where `ab` or the denominator is not a normal
    /// finite number, `(a/(a+b))·(b/(a+b))/(a+b+1)`, from `a/2` and `b/2`
    /// where `a + b` overflows.
    fn variance(&self) -> Option<f64> {
        let (a, b) = (self.alpha, self.beta);
        let s = a + b;
        let (ab, den) = (a * b, s * s * (s + 1.0));
        if positive_normal(ab) && positive_normal(den) {
            return Some(ab / den);
        }
        let (m, n) = math::shares(a, b);
        Some(if s.is_finite() {
            m * n / (s + 1.0)
        } else {
            0.5 * (m * n) / (0.5 * a + 0.5 * b)
        })
    }
    /// `(√a/√h)·(√b/√h)/(√8·√(h + ½))`, `h = (a+b)/2`: roots first, so nothing overflows, and
    /// nothing underflows unless the sd does.
    fn sd(&self) -> Option<f64> {
        let (a, b) = (self.alpha, self.beta);
        let h = 0.5 * a + 0.5 * b;
        let r = math::sqrt(h);
        let den = math::sqrt(8.0) * math::sqrt(h + 0.5);
        Some((math::sqrt(a) / r) * (math::sqrt(b) / r) / den)
    }
}

/// `beta_saddle_dev` at `λ` from `x` and `y = 1 − x`, rounded from the
/// double-double where the kernel takes one.
fn beta_exponent(a: f64, b: f64, x: f64, y: f64) -> f64 {
    if crate::special::incomplete::shapes_take_dd(a, b) {
        return -BetaPoint::new((a, 0.0), (b, 0.0), x, y).deviance(a, b).0;
    }
    beta_saddle_dev(a, b, x, y, beta_lambda(a, b, x, y))
}

impl ContinuousDensity for Beta {
    /// For `0 < x < 1`, the incomplete beta prefactor `x^α·y^β/B(α, β) =
    /// m·e^{e}` (`brcomp`, DiDonato & Morris 1992), `y = 1 − x`, as
    /// `value_of_parts(m/(x·y), e)`: `exp` of `log_density` would carry the
    /// rounding of that log's terms, `−ln B(α, β)` of size `ln(1/α)` at a
    /// small `α` and `(α − 1)·ln x` against it. Elsewhere, and where
    /// `m/(x·y)` leaves the normal range, `exp` of `log_density`.
    fn density(&self, x: f64) -> f64 {
        // `(0.0..=1.0).contains(&NaN)` is false, so the range check alone
        // would read a NaN `x` as out of support and return the constant 0.
        if x.is_nan() {
            return x;
        }
        if !(0.0..=1.0).contains(&x) {
            return 0.0;
        }
        if 0.0 < x && x < 1.0 {
            let (a, b) = (self.alpha, self.beta);
            let y = 1.0 - x;
            let lambda = beta_lambda(a, b, x, y);
            let (m, e) = crate::special::incomplete::brcomp(self.k, a, b, x, y, lambda, true);
            let s = m / x / y;
            if positive_normal(s) {
                return crate::special::incomplete::value_of_parts(s, e);
            }
        }
        math::exp(self.log_density(x))
    }
    /// For `min(α, β) ≥ 8` and `0 < x < 1`, the saddle-point form of `brcomp`
    /// (DiDonato & Morris 1992): `ln(x^α·y^β/B(α, β)) − ln x − ln y`, `y = 1 −
    /// x`, with the first term `ln √(αβ/((α+β)·2π)) − bcorr(α, β) − α·(e₁ −
    /// ln(1 + e₁)) − β·(e₂ − ln(1 + e₂))`, `1 + e₁ = x/x₀`, `1 + e₂ = y/y₀`
    /// about the mean `x₀ = α/(α+β)`; the sum `(α−1)·ln x + (β−1)·ln y −
    /// ln B(α, β)` would keep the rounding of terms of size `α·|ln x|`.
    /// For `α < 0.5`, `ln(1/(x·B(α, β))) + α·ln x + (β − 1)·ln y` with
    /// `1/(x·B)` from `inv_x_beta` where that is normal: at a tiny `α` the
    /// sum's `(α − 1)·ln x` and `−ln B ≈ ln α` are each up to 745 and cancel
    /// (at `Beta(1e-300, 0.5)`, `x ≈ 2e-300`). Otherwise that
    /// sum, with `ln y = log1p(−x)` (`ln` of the rounded `1 − x` errs by up to
    /// ε/2 absolute against `|ln y| ≈ x` for small `x`) and `0·ln 0 = 0`:
    /// `x = 0` at `α = 1` and `x = 1` at `β = 1` are the finite `ln β` and
    /// `ln α`.
    fn log_density(&self, x: f64) -> f64 {
        if x.is_nan() {
            return x;
        }
        if !(0.0..=1.0).contains(&x) {
            return f64::NEG_INFINITY;
        }
        let (a, b) = (self.alpha, self.beta);
        if a.min(b) >= 8.0 && 0.0 < x && x < 1.0 {
            let y = 1.0 - x;
            return ln_beta_const(self.k, a, b) + beta_exponent(a, b, x, y)
                - math::log(x)
                - libm::log1p(-x);
        }
        let xlogy = |c: f64, l: f64| if c == 0.0 { 0.0 } else { c * l };
        if let Some(s) = inv_x_beta(a, b, x) {
            return math::log(s) + a * math::log(x) + xlogy(b - 1.0, libm::log1p(-x));
        }
        let (s, big) = (a.min(b), a.max(b));
        let l = ln_beta_const(self.k, a, b);
        let l = if big < 8.0 { l } else { l + s * math::log(big) };
        xlogy(a - 1.0, math::log(x)) + xlogy(b - 1.0, libm::log1p(-x)) + l
    }
}

impl ContinuousCdf for Beta {
    fn cdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            0.0
        } else if x >= 1.0 {
            1.0
        } else {
            let (m, e, complement) = crate::special::incomplete::beta_reg_parts_with(
                self.k,
                self.alpha,
                self.beta,
                x,
                1.0 - x,
            );
            crate::special::incomplete::pq_from_parts(m, e, complement).0
        }
    }
    /// `I_{1−x}(β, α)`, the kernel given the exact `x` beside `1 − x`, which
    /// evaluates the smaller of the two tails directly; `x` is never rebuilt
    /// as `1 − (1 − x)` (`Beta(2, 3).sf(0.99999999)` ≈ 4.0e-24).
    fn sf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            1.0
        } else if x >= 1.0 {
            0.0
        } else {
            let (m, e, complement) = crate::special::incomplete::beta_reg_parts_with(
                self.k,
                self.beta,
                self.alpha,
                1.0 - x,
                x,
            );
            crate::special::incomplete::pq_from_parts(m, e, complement).0
        }
    }
    /// `ln cdf(x) = ln I_x(α, β)` (`ln_beta_reg`, given `x` and `1 − x`),
    /// also where the cdf underflows. `−∞` for `x ≤ 0`, `0` for `x ≥ 1`, NaN
    /// for a NaN `x`. Matches `scipy.stats.beta(α, β).logcdf`.
    fn ln_cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return x;
        }
        crate::special::incomplete::ln_beta_reg(self.alpha, self.beta, x, 1.0 - x)
    }
    /// `ln sf(x) = ln I_{1−x}(β, α)`, the kernel given the exact `x` beside
    /// `1 − x`, as in `sf`. `0` for `x ≤ 0`, `−∞` for `x ≥ 1`, NaN for a NaN
    /// `x`. Matches `scipy.stats.beta(α, β).logsf`.
    fn ln_sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return x;
        }
        crate::special::incomplete::ln_beta_reg(self.beta, self.alpha, 1.0 - x, x)
    }
    fn quantile(&self, p: f64) -> Result<f64, StatError> {
        check_prob(p)?;
        if p == 0.0 {
            return Ok(0.0);
        }
        if p == 1.0 {
            return Ok(1.0);
        }
        Ok(inv_beta_reg_with(self.k, self.alpha, self.beta, p))
    }
    /// For `q ≤ 0.5` the root of `sf(x) = q`, solved on `x` itself
    /// (`inv_beta_reg_upper`)
    /// with the complement `1 − I_x(α, β)` evaluated directly, so a root near 0
    /// keeps its relative precision (`1 − I⁻¹_q(β, α)` would keep only the
    /// absolute error of a value near 1). For `q > 0.5`, `quantile(1 − q)`,
    /// exact in f64 for `q ∈ [0.5, 1]`.
    fn isf(&self, q: f64) -> Result<f64, StatError> {
        check_prob(q)?;
        if q == 0.0 {
            return Ok(1.0);
        }
        if q == 1.0 {
            return Ok(0.0);
        }
        Ok(if q > 0.5 {
            inv_beta_reg_with(self.k, self.alpha, self.beta, 1.0 - q)
        } else {
            inv_beta_reg_upper(self.k, self.alpha, self.beta, q)
        })
    }
}

/// Composition: a gamma ratio, `G₁/(G₁ + G₂)` with `G₁ ~ Gamma(α)` drawn
/// before `G₂ ~ Gamma(β)` (a variable number of words, as the `Gamma` sampler).
/// Unless both shapes are at least 0.1 (`DIRECT_FROM`) it works from `d = ln G₂ − ln G₁` as
/// `1/(1 + e^d)`, so a draw is exactly 0 only where the true draw is below the
/// smallest subnormal. Draws for one seed are not coupled across the
/// parameters; [`Sampler::sample_inverse_cdf`] is.
impl Sampler for Beta {
    fn sample<R: RandomSource + ?Sized>(&self, rng: &mut R) -> f64 {
        if self.alpha.min(self.beta) >= DIRECT_FROM {
            let x = gamma_draw(self.alpha, rng);
            let y = gamma_draw(self.beta, rng);
            return math::shares(x, y).0;
        }
        let (l1, l2) = ln_gamma_pair_draw(self.alpha, self.beta, rng);
        let d = l2 - l1;
        if d > 0.0 {
            let e = math::exp(-d);
            e / (1.0 + e)
        } else {
            1.0 / (1.0 + math::exp(d))
        }
    }
}
