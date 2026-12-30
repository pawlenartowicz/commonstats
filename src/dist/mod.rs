//! Distribution object suite.
//!
//! A decomposed trait set: [`Distribution`] (support + moments),
//! `ContinuousDensity`/`DiscreteMass` (pdf/pmf), [`ContinuousCdf`]/
//! `DiscreteCdf` (cdf + quantile), and `Sampler`/`DiscreteSampler`
//! (sampling, by the algorithm each type names on its impl). Every constructor
//! returns `Result<_, StatError>`; quantiles return
//! `Err(ProbabilityOutOfRange)` for `p ∉ [0,1]`.
//!
//! [`Bound`], [`Distribution`] and [`ContinuousCdf`] are always compiled:
//! [`OneSampleH::KolmogorovSmirnov`](crate::htest::OneSampleH::KolmogorovSmirnov)
//! and [`OneSampleH::AndersonDarling`](crate::htest::OneSampleH::AndersonDarling)
//! take any `ContinuousCdf`, a type of your own included. The rest of the
//! module needs the feature `dist`.
//!
//! Moments are **`None`** where undefined for the parameters or not provided
//! (never a NaN sentinel); `kurtosis_excess` is **excess** (Kurt − 3),
//! following `scipy.stats`.

use crate::error::StatError;
use crate::math;
#[cfg(feature = "dist")]
use crate::rng::{RandomSource, tail_uniform};

#[cfg(feature = "dist")]
pub mod continuous;
#[cfg(feature = "dist")]
pub mod discrete;
#[cfg(feature = "dist")]
mod draws;
#[cfg(feature = "dist")]
pub mod multivariate;
#[cfg(feature = "dist")]
mod ziggurat_table;

/// `ln √(2π)` as a double-double (mpmath).
#[cfg(feature = "dist")]
const LN_SQRT_2PI_DD: crate::dd::Dd = (
    crate::special::elementary::LN_SQRT_2PI,
    -3.878_294_158_067_241_4e-17,
);

/// Typed support boundary — no `±∞` float sentinel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Bound {
    /// Lower-unbounded support (`−∞`).
    NegInfinity,
    /// A finite boundary value.
    Finite(f64),
    /// Upper-unbounded support (`+∞`).
    PosInfinity,
}

impl Bound {
    /// Numeric value of the bound (`±INFINITY` for the infinite variants).
    pub fn as_f64(self) -> f64 {
        match self {
            Bound::NegInfinity => f64::NEG_INFINITY,
            Bound::Finite(x) => x,
            Bound::PosInfinity => f64::INFINITY,
        }
    }
}

/// Support boundaries + optional moments.
///
/// A moment is `None` when it is undefined for the parameters or the type does
/// not provide it, so `None` alone does not say that the moment does not exist.
/// A moment whose integral diverges, as the variance of `StudentT` with
/// `df ≤ 2`, counts as undefined. `kurtosis_excess` is **excess** (Kurt − 3).
/// A moment is 0 or `±∞` only where its own value is, or leaves the f64 range:
/// no intermediate of its formula overflows or underflows first.
pub trait Distribution {
    /// Lower edge of the support.
    fn support_min(&self) -> Bound;
    /// Upper edge of the support.
    fn support_max(&self) -> Bound;
    /// Mean, or `None` if undefined.
    fn mean(&self) -> Option<f64> {
        None
    }
    /// Variance, or `None` if undefined.
    fn variance(&self) -> Option<f64> {
        None
    }
    /// Standard deviation, or `None` if undefined. It is an ordinary f64 for
    /// scales whose square, the variance, is not: `Normal(0, 1e200)` has sd
    /// 1e200 and variance `∞`. The default, `variance().map(sqrt)`, is for
    /// types whose variance leaves the f64 range only where the sd does.
    fn sd(&self) -> Option<f64> {
        self.variance().map(math::sqrt)
    }
    /// Skewness, or `None` if undefined or not provided. `Normal`, `StudentT`,
    /// `ChiSquared`, `Uniform`, `Exponential`, `Gamma`, `InverseGaussian` and
    /// `Poisson` provide it.
    fn skewness(&self) -> Option<f64> {
        None
    }
    /// Excess kurtosis (Kurt − 3), or `None` if undefined or not provided. The
    /// types that provide `skewness` provide it.
    fn kurtosis_excess(&self) -> Option<f64> {
        None
    }
    /// Differential/Shannon entropy, or `None` if not provided.
    fn entropy(&self) -> Option<f64> {
        None
    }
}

/// Continuous density.
///
/// `log_density` is **required** and computed directly (not `density(x).ln()`)
/// so it stays finite in tails where `density` underflows to `0`. Outside the
/// support, `density` → `0.0` and `log_density` → `NEG_INFINITY`.
#[cfg(feature = "dist")]
pub trait ContinuousDensity: Distribution {
    /// Probability density at `x`.
    fn density(&self, x: f64) -> f64;
    /// Natural log of the density at `x`.
    fn log_density(&self, x: f64) -> f64;
    /// The distribution of `loc + scale·X` for `X` from this one, with `loc` and `scale` as in `scipy.stats`. Its
    /// accuracy near the ends of the support is in the doc of [`LocScale`].
    ///
    /// # Errors
    /// `DomainError` if `loc` is not finite, if `scale` is not finite or below `f64::MIN_POSITIVE`, or if the finite
    /// ends of the support leave the f64 range or round to the same f64.
    ///
    /// ```
    /// use commonstats::dist::{Beta, ContinuousCdf, ContinuousDensity, StudentT};
    /// let t = StudentT::new(5.0)?.loc_scale(10.0, 2.0)?;
    /// assert_eq!(t.cdf(10.0), 0.5);
    /// let b = Beta::new(2.0, 3.0)?.loc_scale(0.0, 4.0)?; // Beta on 0 to 4
    /// assert_eq!(b.quantile(1.0)?, 4.0);
    /// # Ok::<(), commonstats::StatError>(())
    /// ```
    fn loc_scale(self, loc: f64, scale: f64) -> Result<LocScale<Self>, StatError>
    where
        Self: Sized,
    {
        LocScale::new(self, loc, scale)
    }
}

/// Discrete mass.
///
/// `log_mass` is **required** (same tail-underflow reason as `log_density`).
#[cfg(feature = "dist")]
pub trait DiscreteMass: Distribution {
    /// Probability mass at integer `k`.
    fn mass(&self, k: i64) -> f64;
    /// Natural log of the mass at `k`.
    fn log_mass(&self, k: i64) -> f64;
}

/// Continuous CDF + quantile, both tails.
///
/// All six methods are required: each type evaluates its upper tail
/// (`sf`, `isf`) from its own complementary form, never `1 −` a value that is
/// itself near 1, as `1 − cdf` or `quantile(1 − q)` would be. That keeps only
/// the absolute accuracy of the value being subtracted: `1 − cdf` returns 0
/// for any tail below ~1e-16, and `1 − q` in f64 keeps only ~7 digits of a
/// `q = 1e-9` request. Taking `1 −` a value that is already a tail ≤ ½ is
/// fine, since there is no cancellation. `ln_cdf` and `ln_sf` have no default because
/// `ln` of a tail is `−∞` where the tail underflows. A NaN `x` gives NaN from
/// `cdf`, `sf`, `ln_cdf` and `ln_sf`. `quantile` and `isf` return
/// `Err(ProbabilityOutOfRange)` for an argument outside `[0, 1]` or NaN.
pub trait ContinuousCdf: Distribution {
    /// Cumulative probability `P(X ≤ x)`.
    fn cdf(&self, x: f64) -> f64;
    /// Survival function `P(X > x)`, evaluated directly on the upper tail, so
    /// a small tail keeps its relative precision. Same convention as
    /// `scipy.stats.<dist>.sf(x)`; checked against the
    /// reference values (`tests/fixtures/accuracy_continuous.json`).
    fn sf(&self, x: f64) -> f64;
    /// `ln cdf(x)`, computed in log form: finite and accurate also where the
    /// cdf underflows to 0 or rounds to 1.
    fn ln_cdf(&self, x: f64) -> f64;
    /// `ln sf(x)`, the mirror of `ln_cdf`.
    fn ln_sf(&self, x: f64) -> f64;
    /// Inverse CDF: smallest `x` with `cdf(x) ≥ p`.
    ///
    /// # Errors
    /// `ProbabilityOutOfRange(p)` when `p ∉ [0, 1]`.
    fn quantile(&self, p: f64) -> Result<f64, StatError>;
    /// Inverse survival function: smallest `x` with `sf(x) ≤ q`, i.e. the
    /// upper-tail critical value for tail mass `q`, solved on `q` itself
    /// (symmetry, `−ln q`, or a root of `sf`), never as `quantile(1 − q)`.
    /// Same convention as `scipy.stats.<dist>.isf(q)`; checked against the
    /// reference values (`tests/fixtures/accuracy_continuous.json`).
    ///
    /// # Errors
    /// `ProbabilityOutOfRange(q)` when `q ∉ [0, 1]`.
    fn isf(&self, q: f64) -> Result<f64, StatError>;
}

/// Discrete CDF + quantile, both tails.
///
/// All three methods are required: each type evaluates its upper tail `sf`
/// from its own complementary form (the complementary incomplete beta or
/// gamma, a closed form, or a sum from the top of the support), never `1 −`
/// a value that is itself near 1: `1 − cdf` returns 0 for any tail below
/// ~1e-16. Taking `1 −` a tail that is already ≤ ½ is fine (Hypergeometric's
/// `cdf`/`sf` do this) since there is no cancellation.
#[cfg(feature = "dist")]
pub trait DiscreteCdf: Distribution {
    /// Cumulative probability `P(X ≤ k)`.
    fn cdf(&self, k: i64) -> f64;
    /// Survival function `P(X > k)`, evaluated directly on the upper tail, so
    /// a small tail keeps its relative precision. Same convention as
    /// `scipy.stats.<dist>.sf(k)`; checked against the
    /// reference values (`tests/fixtures/accuracy_discrete.json`).
    fn sf(&self, k: i64) -> f64;
    /// Inverse CDF: smallest integer `k` with `cdf(k) ≥ p`; for `p > ½` the
    /// comparison is `sf(k) ≤ 1 − p` instead, because the f64 `cdf` rounds to 1
    /// near `p = 1` and would stop the search early, while `1 − p` is exact and
    /// the `sf` keeps its digits. A `p` that passes `cdf(k)` by no more than
    /// rounding (1e-13 relative to the smaller tail, plus half an ulp of a `p`
    /// above ½) counts as equal to it: `Hypergeometric::new(2, 1, 1)?.quantile(0.5)`
    /// is 0, although `cdf(0)` can compute as 0.49999999999999994. On a bounded
    /// support `quantile(1)` is the largest `k` with positive mass, as in
    /// `scipy.stats.<dist>.ppf(1)`, not the first `k` whose f64 `cdf` rounds
    /// to 1. `Binomial(n, 0)` and `Bernoulli(0)` have their entire mass at
    /// `k = 0`, where `cdf(0) = 1` exactly, so the definition gives
    /// `quantile(1) = 0`; scipy's `ppf(1)` returns `n` and `1` there, the top
    /// of the support.
    ///
    /// # Errors
    /// `ProbabilityOutOfRange(p)` when `p ∉ [0, 1]`; `TooLarge` when the
    /// quantile exceeds `i64::MAX`: at `p = 1` on an unbounded support
    /// (`Poisson` with rate > 0, `NegBinomial` and `Geometric` with success
    /// probability < 1),
    /// where it is +∞, or at `p < 1` for parameters that put it that far out.
    fn quantile(&self, p: f64) -> Result<i64, StatError>;
}

/// Sampling for continuous distributions.
///
/// Draws come from any [`RandomSource`], and each is a fixed function of the
/// words it reads. With [`CommonStatsRng`](crate::rng::CommonStatsRng) the same
/// `(seed, draw_id)` reproduces the same draws; no other source carries that
/// contract. Another crate's generator goes through
/// [`from_fn`](crate::rng::from_fn):
///
/// ```
/// use commonstats::dist::{Normal, Sampler};
/// use commonstats::rng::from_fn;
///
/// // SplitMix64, standing in for any 64-bit generator.
/// let mut state = 1u64;
/// let mut source = from_fn(|| {
///     state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
///     let mut z = state;
///     z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
///     z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
///     z ^ (z >> 31)
/// });
/// let x = Normal::new(0.0, 1.0).unwrap().sample(&mut source);
/// assert!(x.is_finite());
/// ```
///
/// What `sample` uses, per type (a word is one 32-bit word of `CommonStatsRng`
/// and a 64-bit word is two; with `from_fn` either is one call of the closure):
/// - `Normal` and `LogNormal`: the ziggurat normal, one 64-bit word on about
///   99% of draws, more on a rejection or in the tail.
/// - `Exponential` and `Weibull`: the Exponential ziggurat, with the same word
///   counts.
/// - `Gamma` and `ChiSquared`: Marsaglia–Tsang rejection on the ziggurat
///   normal (the Exponential draw at shape 1, half a squared normal at shape ½);
///   `Cauchy`: a ratio of two ziggurat normals; `StudentT`, `FisherF` and `Beta`: composition of normal and gamma
///   draws; `InverseGaussian`: the Michael–Schucany–Haas transform of one
///   ziggurat normal and one `uniform()`. All take a variable number of words.
/// - `Uniform`: one `uniform52()` (two words, a 2⁻⁵² grid on `[a, b]`),
///   since its inverse is bounded.
///
/// `sample` is the fast draw. Where the draws for one seed must move smoothly
/// with the parameters (common random numbers, power curves), use
/// `sample_inverse_cdf`: one uniform through the quantile, at the cost of a
/// quantile evaluation or solve per draw.
#[cfg(feature = "dist")]
pub trait Sampler: ContinuousCdf {
    /// Draw one sample.
    fn sample<R: RandomSource + ?Sized>(&self, rng: &mut R) -> f64;

    /// Draw one sample by inverse transform of one 64-bit uniform (two words):
    /// `quantile(u)` in the lower half, `isf(u)` in the upper half, with `u ∈
    /// [2⁻⁶⁵, ½]`, so both tails keep full relative precision (a standard
    /// normal reaches about ±9.1, an `Exponential(1)` about 45.1).
    ///
    /// Each draw is a non-decreasing function of one uniform, so the draws for
    /// one seed move smoothly with the parameters. Slower than `sample` where
    /// `sample` is not inversion (a quantile solve per draw).
    #[inline]
    fn sample_inverse_cdf<R: RandomSource + ?Sized>(&self, rng: &mut R) -> f64 {
        let (upper, u) = tail_uniform(rng);
        if upper { self.isf(u) } else { self.quantile(u) }
            .expect("u ∈ [2⁻⁶⁵, ½] is a valid probability")
    }
}

/// Sampling for integer-valued distributions.
///
/// The discrete counterpart of [`Sampler`], with no default body: plain
/// inversion, `quantile(rng.uniform())`, resolves a probability `P` only to ≈
/// 2⁻³²/`P` relative on the 32-bit uniform grid, so each type names its own
/// algorithm on its impl (`Geometric` takes the integer part of a scaled
/// Exponential draw; the others use rejection or search methods, the rejection
/// samplers consuming a variable number of uniforms per draw). As with
/// [`Sampler`], draws come from any [`RandomSource`], and only
/// [`CommonStatsRng`](crate::rng::CommonStatsRng) reproduces them by
/// `(seed, draw_id)`.
#[cfg(feature = "dist")]
pub trait DiscreteSampler: DiscreteCdf {
    /// Draw one sample, by the algorithm named on the type's impl.
    fn sample<R: RandomSource + ?Sized>(&self, rng: &mut R) -> i64;
}

#[cfg(feature = "dist")]
pub use continuous::{
    Beta, Cauchy, ChiSquared, Exponential, FisherF, Gamma, InverseGaussian, LocScale, LogNormal,
    Normal, StudentT, StudentizedRange, Uniform, Weibull,
};
#[cfg(feature = "dist")]
pub use discrete::{Bernoulli, Binomial, Geometric, Hypergeometric, NegBinomial, Poisson};
#[cfg(feature = "dist")]
pub use multivariate::{MultivariateNormal, MvnPrecision};

#[cfg(all(test, feature = "dist"))]
mod tests {
    use super::*;
    use crate::rng::{CommonStatsRng, tail_uniform_of};

    fn inverse_draws_match<D: Sampler>(d: &D, stream: u64) {
        let mut a = CommonStatsRng::new(7, stream);
        let mut b = a.clone();
        for _ in 0..1_000 {
            let (upper, u) = tail_uniform(&mut b);
            let want = if upper { d.isf(u) } else { d.quantile(u) }.unwrap();
            assert_eq!(d.sample_inverse_cdf(&mut a).to_bits(), want.to_bits());
        }
    }

    #[test]
    fn sample_inverse_cdf_is_quantile_or_isf_of_the_tail_uniform() {
        inverse_draws_match(&Normal::new(1.0, 2.0).unwrap(), 0);
        inverse_draws_match(&StudentT::new(5.0).unwrap(), 1);
        inverse_draws_match(&Beta::new(2.0, 5.0).unwrap(), 2);
        inverse_draws_match(&Exponential::new(3.0).unwrap(), 3);
        inverse_draws_match(&Cauchy::new(0.0, 1.0).unwrap(), 4);
        inverse_draws_match(&LogNormal::new(0.0, 1.0).unwrap(), 5);
        inverse_draws_match(&Weibull::new(2.0, 1.0).unwrap(), 6);
    }

    // The extreme words W = 0 and W = u64::MAX reach u = 2⁻⁶⁵ in each tail.
    #[test]
    fn tail_uniform_reach() {
        let at = |d: &dyn Fn(bool, f64) -> f64, w| {
            let (upper, u) = tail_uniform_of(w);
            d(upper, u)
        };
        let n = Normal::new(0.0, 1.0).unwrap();
        let n_inv = |upper: bool, u: f64| if upper { n.isf(u) } else { n.quantile(u) }.unwrap();
        let lo = at(&n_inv, 0);
        let hi = at(&n_inv, u64::MAX);
        assert_eq!(lo, n.quantile(2f64.powi(-65)).unwrap());
        assert_eq!(hi, n.isf(2f64.powi(-65)).unwrap());
        assert!((-9.2..-9.1).contains(&lo) && hi == -lo, "{lo} {hi}");
        let e = Exponential::new(1.0).unwrap();
        let e_inv = |upper: bool, u: f64| if upper { e.isf(u) } else { e.quantile(u) }.unwrap();
        let top = at(&e_inv, u64::MAX);
        assert!(
            (top - 65.0 * core::f64::consts::LN_2).abs() < 1e-12,
            "{top}"
        );
        assert_eq!(at(&e_inv, 0), 2f64.powi(-65));
        // The half boundary must not step back an ulp.
        let c = Cauchy::new(0.0, 1.0).unwrap();
        assert_eq!(
            e.quantile(0.5).unwrap().to_bits(),
            e.isf(0.5).unwrap().to_bits()
        );
        assert_eq!(
            n.quantile(0.5).unwrap().to_bits(),
            n.isf(0.5).unwrap().to_bits()
        );
        assert_eq!(
            c.quantile(0.5).unwrap().to_bits(),
            c.isf(0.5).unwrap().to_bits()
        );
    }
}
