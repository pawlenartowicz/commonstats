use super::{INVGAUSS_DD_FROM, ln_terms_dd_region, positive_quantile};
use crate::dd::{Dd, dd_add, dd_mul, dd_neg, ln_dd};
use crate::dist::draws::std_normal_draw;
use crate::dist::{Bound, ContinuousCdf, ContinuousDensity, Distribution, LN_SQRT_2PI_DD, Sampler};
use crate::error::StatError;
use crate::math::{self, ln_ratio, positive_normal};
use crate::rng::{RandomSource, uniform};
use crate::special::elementary::erfcx;
use crate::special::incomplete::value_of_dd;
use crate::special::inverse::{bracketed_newton, cut_ln_mass, norm_quantile, polish_root};

/// Inverse Gaussian (Wald) distribution with mean `μ` and shape `λ`.
///
/// Convention: `(μ, λ)` parameterization (Chhikara & Folks 1989). Density
/// `√(λ/(2πx³))·exp(−λ(x−μ)²/(2μ²x))` for `x > 0`; variance `μ³/λ`, so a GLM
/// dispersion `φ` corresponds to `λ = 1/φ`. With `a = √(λ/x)(x/μ − 1)` and
/// `b = √(λ/x)(x/μ + 1)`: CDF `Φ(a) + e^{2λ/μ}Φ(−b)`, sf `Φ(−a) − e^{2λ/μ}Φ(−b)`
/// (computed directly, not `1 − cdf`; where the two sf terms nearly cancel —
/// far above the mean, or `λ/x` tiny — as `Φ(−a)` times a series for their
/// relative difference). Quantile = normal-term seed + Newton.
/// Same convention as `scipy.stats.invgauss(μ/λ, scale=λ)` and R
/// `statmod::pinvgauss(x, mean=μ, shape=λ)`; checked against the reference
/// values (`tests/fixtures/accuracy_continuous.json`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InverseGaussian {
    mean: f64,
    shape: f64,
    /// `½·ln(λ/2π)`, the `x`-free term of `log_density`.
    ln_c: f64,
}

impl InverseGaussian {
    /// Construct with `mean μ > 0`, `shape λ > 0`.
    ///
    /// # Errors
    /// `DomainError` if either parameter is non-finite or below `f64::MIN_POSITIVE` (subnormal, zero or negative).
    ///
    /// ```
    /// use commonstats::dist::continuous::InverseGaussian;
    /// use commonstats::dist::{ContinuousCdf, Distribution};
    /// let ig = InverseGaussian::new(1.5, 2.0).unwrap();
    /// assert_eq!(ig.mean(), Some(1.5));
    /// assert!((ig.cdf(ig.quantile(0.9).unwrap()) - 0.9).abs() < 1e-14);
    /// assert!(InverseGaussian::new(1.5, 0.0).is_err());
    /// assert!(InverseGaussian::new(1.5, f64::NAN).is_err());
    /// ```
    pub fn new(mean: f64, shape: f64) -> Result<Self, StatError> {
        if !positive_normal(mean) || !positive_normal(shape) {
            return Err(StatError::DomainError(
                "InverseGaussian: mean and shape must be finite and ≥ f64::MIN_POSITIVE (normal)",
            ));
        }
        // From the two logs where the quotient is not normal (it underflows to 0 for a subnormal
        // `λ/2π`); elsewhere from the quotient, which keeps one rounding where `ln λ − ln 2π` would
        // keep that of `ln λ`.
        let two_pi = 2.0 * core::f64::consts::PI;
        let ln_c = 0.5 * ln_ratio(shape, two_pi);
        Ok(InverseGaussian { mean, shape, ln_c })
    }
}

impl Distribution for InverseGaussian {
    fn support_min(&self) -> Bound {
        Bound::Finite(0.0)
    }
    fn support_max(&self) -> Bound {
        Bound::PosInfinity
    }
    fn mean(&self) -> Option<f64> {
        Some(self.mean)
    }
    // `(μ/λ)·μ·μ`, not `μ³/λ`, and `√μ/√λ`, not `√(μ/λ)`: `μ³` and `μ/λ` can leave the f64 range
    // where the moment does not.
    fn variance(&self) -> Option<f64> {
        Some(self.mean / self.shape * self.mean * self.mean)
    }
    fn sd(&self) -> Option<f64> {
        Some(self.mean * (math::sqrt(self.mean) / math::sqrt(self.shape)))
    }
    fn skewness(&self) -> Option<f64> {
        Some(3.0 * (math::sqrt(self.mean) / math::sqrt(self.shape)))
    }
    fn kurtosis_excess(&self) -> Option<f64> {
        let k = 15.0 * self.mean / self.shape;
        Some(if k.is_finite() {
            k
        } else {
            15.0 * (self.mean / self.shape)
        })
    }
}

impl ContinuousDensity for InverseGaussian {
    /// `exp` of the f64 log density where its log terms (`½·ln(λ/2π)`,
    /// `1.5·ln x`) are at most `INVGAUSS_DD_FROM` = 340 in size; past it, `exp`
    /// of the log with those terms in double-double (`ln_density_dd`):
    /// `InverseGaussian::new(1.3984068927979006e-295, 1e-300)?
    /// .density(1.9230803246058083e-301)` (≈ 3.5e299) would be off by 2.5e-13
    /// relative from the f64 log.
    fn density(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        let (l, s) = self.ln_density_f64(x);
        if ln_terms_dd_region(l, s, INVGAUSS_DD_FROM) {
            value_of_dd(1.0, self.ln_density_dd(x))
        } else {
            math::exp(l)
        }
    }
    /// `½·ln(λ/2π) − 1.5·ln x − λ(x−μ)²/(2μ²x)` in f64; where its log terms
    /// pass `INVGAUSS_DD_FROM` in size, the double-double of `density` rounded
    /// once.
    fn log_density(&self, x: f64) -> f64 {
        let (l, s) = self.ln_density_f64(x);
        if ln_terms_dd_region(l, s, INVGAUSS_DD_FROM) {
            let v = self.ln_density_dd(x);
            v.0 + v.1
        } else {
            l
        }
    }
}

impl InverseGaussian {
    /// `(ln f, s)`: the f64 log density and the size of its log terms,
    /// `|ln_c| + 1.5·|ln x|`. The rounding of the
    /// quadratic term `Q` is not counted: it is a few `ε·Q`, below the
    /// density's own sensitivity to `x`, at least `Q`.
    fn ln_density_f64(&self, x: f64) -> (f64, f64) {
        if x <= 0.0 || x == f64::INFINITY {
            return (f64::NEG_INFINITY, 0.0);
        }
        let lx = math::log(x);
        (
            self.ln_c - 1.5 * lx - self.quad_term(x),
            math::fabs(self.ln_c) + 1.5 * math::fabs(lx),
        )
    }
    /// λ(x−μ)²/(2μ²x) as `½·(λ/μ)·(d/μ)·(d/x)`, `d = x − μ`: each factor is a
    /// ratio of like-scaled quantities, so neither `d²`, `μ²` nor `λ·d` is
    /// formed, any of which over- or underflows at extreme scales (`μ, λ ~
    /// 1e±160`) while the term itself is O(1).
    ///
    /// One factor can still leave the f64 range where the term does not (`d/x`
    /// overflows at `x ≪ μ`, `λ/μ` over- or underflows; 0·∞ = NaN): where the
    /// product is not finite, `½·(λ/x)·(d/μ)²`, or 0 at `d = 0`.
    fn quad_term(&self, x: f64) -> f64 {
        let (mu, lam) = (self.mean, self.shape);
        let d = x - mu;
        let q = 0.5 * (lam / mu) * (d / mu) * (d / x);
        if q.is_finite() {
            q
        } else if d == 0.0 {
            0.0
        } else {
            let r = d / mu;
            0.5 * (lam / x) * r * r
        }
    }
    /// `½·ln λ − ln√(2π) − 1.5·ln x − Q` with the log terms in double-double
    /// and `Q = quad_term(x)` in f64 (see `ln_density_f64`).
    fn ln_density_dd(&self, x: f64) -> Dd {
        let ll = ln_dd((self.shape, 0.0));
        let c = dd_add((0.5 * ll.0, 0.5 * ll.1), dd_neg(LN_SQRT_2PI_DD));
        let lx = ln_dd((x, 0.0));
        let l = dd_add(c, dd_mul((-1.5, 0.0), lx));
        dd_add(l, (-self.quad_term(x), 0.0))
    }
}

impl ContinuousCdf for InverseGaussian {
    fn cdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        if x == f64::INFINITY {
            return 1.0;
        }
        let (a, b) = self.shuster_args(x);
        // `clamp` keeps a NaN `x` NaN; `f64::min`/`max` would return the bound.
        (0.5 * crate::special::erfc(-a / core::f64::consts::SQRT_2) + reflected_term(a, b))
            .clamp(0.0, 1.0)
    }
    fn sf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 1.0;
        }
        if x == f64::INFINITY {
            return 0.0;
        }
        let (a, b) = self.shuster_args(x);
        // sf = ½e^{−u²}·[erfcx(u) − erfcx(u + h)] with u = a/√2 and
        // h = (b − a)/√2 = √(2λ/x). The bracket cancels when h is small against
        // max(u, 1): far above the mean (h/u = 2μ/(x − μ)), and anywhere when
        // λ/x is tiny. Its value is `erfcx(u)·erfcx_drop(u, h)`, so
        // sf = Φ(−a)·erfcx_drop(u, h), formed without the subtraction. Below the
        // mean `|u| < h/2`, so the switch there also bounds `u > −1/8`. Past the
        // switch the drop is ≥ ~1/8, and the direct difference below loses at
        // most about one digit.
        let u = a / core::f64::consts::SQRT_2;
        let h = self.sf_h(x);
        if h <= 0.25 * u.max(1.0) {
            return 0.5 * crate::special::erfc(u) * erfcx_drop(u, h);
        }
        // `clamp`, not `max`: see `cdf`.
        (0.5 * crate::special::erfc(u) - reflected_term(a, b)).clamp(0.0, 1.0)
    }
    /// `ln cdf(x)` for finite `x > 0`: `log1p(−sf)` where the cdf is above ½,
    /// as `ln` of a cdf within 1e-16 of 1 would keep none of the sf's digits;
    /// `ln cdf` below it; or where the cdf is subnormal or underflows (far
    /// below the mean), its log form. There both CDF terms are `½e^{−a²/2}`
    /// times `erfcx` of a positive argument, `Φ(a) = ½e^{−a²/2}·erfcx(−a/√2)`
    /// and `reflected_term`, so
    /// `ln cdf = −a²/2 + ln(½(erfcx(−a/√2) + erfcx(b/√2)))`.
    /// Finite wherever the log fits in f64, however far below `ln` of the
    /// smallest subnormal. `−∞` for `x ≤ 0`, `0` at `+∞`.
    fn ln_cdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return f64::NEG_INFINITY;
        }
        let cdf = self.cdf(x);
        if cdf > 0.5 {
            return libm::log1p(-self.sf(x));
        }
        if cdf >= f64::MIN_POSITIVE || cdf.is_nan() {
            return math::log(cdf);
        }
        let (a, b) = self.shuster_args(x);
        let s = core::f64::consts::SQRT_2;
        -0.5 * a * a + math::log(0.5 * (erfcx(-a / s) + erfcx(b / s)))
    }
    /// `ln sf(x)` for finite `x > 0`, the mirror of `ln_cdf`: `log1p(−cdf)`
    /// where the sf is above ½, `ln sf` below it, or where the sf is subnormal
    /// or underflows (far above the mean), its log form.
    /// Each branch of `sf` is `½e^{−a²/2}` times a factor in range, with
    /// `u = a/√2` and `h = √(2λ/x)`: `erfcx(u)·erfcx_drop(u, h)` past the same
    /// switch, else `erfcx(u) − erfcx(b/√2)`, so `ln sf = −a²/2 + ln(½·factor)`.
    /// Finite wherever the log fits in f64, however far below `ln` of the
    /// smallest subnormal.
    /// `0` for `x ≤ 0`, `−∞` at `+∞`.
    fn ln_sf(&self, x: f64) -> f64 {
        if x == f64::INFINITY {
            return f64::NEG_INFINITY;
        }
        let sf = self.sf(x);
        if sf > 0.5 {
            return libm::log1p(-self.cdf(x));
        }
        if sf >= f64::MIN_POSITIVE || sf.is_nan() {
            return math::log(sf);
        }
        let (a, b) = self.shuster_args(x);
        let s = core::f64::consts::SQRT_2;
        let u = a / s;
        let h = self.sf_h(x);
        // The product's two logs are added: far above the mean `erfcx(u) ·
        // erfcx_drop(u, h)` is ~1/(u√π) times ~h/u, which underflows to 0
        // while its log is an ordinary number.
        let ln_factor = if h <= 0.25 * u.max(1.0) {
            math::log(erfcx(u)) + math::log(erfcx_drop(u, h))
        } else {
            math::log(erfcx(u) - erfcx(b / s))
        };
        -0.5 * a * a + -core::f64::consts::LN_2 + ln_factor
    }
    fn quantile(&self, p: f64) -> Result<f64, StatError> {
        positive_quantile(p, false, |t, upper| self.solve(t, upper))
    }
    /// Newton on `ln sf(x) − ln q` for `q ≤ 0.5`; see `positive_quantile` and `solve`.
    fn isf(&self, q: f64) -> Result<f64, StatError> {
        positive_quantile(q, true, |t, upper| self.solve(t, upper))
    }
}

/// `e^{2λ/μ}·Φ(−b)`, the second CDF term, formed as `½·e^{−a²/2}·erfcx(b/√2)`
/// through the exact identity `2λ/μ − b²/2 = −a²/2`. Neither `e^{2λ/μ}` (which
/// overflows for `λ/μ ≳ 355`) nor `Φ(−b)` (which underflows for `b ≳ 38`,
/// while the product is still `O(1)` near `x = μ`) is ever formed on its own.
fn reflected_term(a: f64, b: f64) -> f64 {
    0.5 * math::exp(-0.5 * a * a) * erfcx(b / core::f64::consts::SQRT_2)
}

/// Relative drop `1 − erfcx(u + h)/erfcx(u)` for `u > −1/8`, `0 < h ≤ ¼·max(u, 1)`,
/// without forming the difference.
///
/// Taylor's series in `h` with `dⁿ/duⁿ erfcx(u) = (−2)ⁿ n!·Eₙ(u)`,
/// `Eₙ = e^{u²}·iⁿerfc(u)` (Abramowitz & Stegun 7.2.9), gives
/// `Σ_{n≥1} (−1)^{n+1} (2h)ⁿ Eₙ/E₀`. The recurrence `E_{n−2} = 2n·Eₙ + 2u·E_{n−1}`
/// (A&S 7.2.5) makes `E_{n−1}/(2Eₙ) = t_{n+1}`, the tails of the Laplace
/// continued fraction `t_k = u + (k/2)/t_{k+1}` (A&S 7.1.14; `t₁ = 1/(√π·erfcx(u))`),
/// so the series is `(h/t₂)(1 − (h/t₃)(1 − (h/t₄)(1 − …)))`: an alternating
/// sum whose ratio `h/t_k` is ≤ ~0.3 here (`t_k > u`, and `t₂ ≥ 0.8` for
/// `u > −1/8`), with no cancellation.
///
/// The tails are computed two ways, by stability. For `u ≥ 1.5`, backward from
/// depth `n` (`t_{n+1} ≈ u`), fused with a nested evaluation of the first `m`
/// terms: `m` is the least with `(h/u)^m ≤ 5e-18` (every ratio `h/t_k < h/u`), at
/// most 29. The depth `n = ⌊6 + 34/u + 200/u² + m/3⌋ + 1`, kept in `[m + 1, 120]`,
/// is a fit to the least depth that holds the truncation to 5e-18 against mpmath
/// (for small `h` that least depth is 115 at `u = 1.5`, 26 at 4, 12 at 10; the
/// fit gives 118, 28, 12); measured truncation ≤ 6.5e-18 over the branch.
/// Below 1.5 the continued fraction converges too slowly (depth 120 leaves
/// 2e-12 at `u = 1`), and the forward recurrence `t_{k+1} = (k/2)/(t_k − u)`
/// from `t₁` is used instead (for `u < 0` it has no subtraction at all),
/// summing until the terms drop below 1e-17 of the sum. Measured against
/// mpmath: ≤ 1.1e-15 relative for the forward branch (the `t₁ − u`
/// cancellation amplifies `erfcx`'s own error ~4×) and ≤ 3.7e-16 (3 ulp) for
/// the backward branch.
fn erfcx_drop(u: f64, h: f64) -> f64 {
    const TERMS: usize = 28;
    if u >= 1.5 {
        // ln(5e-18).
        const LN_TOL: f64 = -39.837_093_761_458_725;
        let m = ((LN_TOL / math::log(h / u)) as usize + 1).min(TERMS + 1);
        let n = ((6.0 + (34.0 + 200.0 / u) / u + m as f64 / 3.0) as usize + 1).clamp(m + 1, 120);
        let mut t = u;
        let mut nested = 1.0;
        for k in (2..=n).rev() {
            t = u + 0.5 * k as f64 / t;
            if k <= m + 1 {
                nested = if k == 2 {
                    h / t * nested
                } else {
                    1.0 - h / t * nested
                };
            }
        }
        return nested;
    }
    let mut t = 1.0 / (math::sqrt(core::f64::consts::PI) * erfcx(u));
    let mut term = 1.0;
    let mut sum = 0.0;
    for k in 1..=4 * TERMS {
        t = 0.5 * k as f64 / (t - u);
        term *= -h / t;
        sum -= term;
        if math::fabs(term) < 1e-17 * sum {
            break;
        }
    }
    sum
}

impl InverseGaussian {
    /// Shuster's arguments `a = √(λ/x)(x − μ)/μ`, `b = √(λ/x)(x + μ)/μ` for a
    /// finite `x > 0` (Shuster 1968, JASA 63:1514). `x − μ` is exact near the
    /// median (Sterbenz), where `x/μ − 1` would round first. Where `λ/x` or
    /// `√(λ/x)/μ` is not normal, or `b` overflows, they lose bits or become
    /// `0·∞`; there `(√λ/√x)·((x ∓ μ)/μ)`, whose factors stay in range (`x/μ +
    /// 1` where `x + μ` overflows).
    fn shuster_args(&self, x: f64) -> (f64, f64) {
        let (mu, lam) = (self.mean, self.shape);
        let q = lam / x;
        let r = math::sqrt(q) / mu;
        let (a, b) = ((x - mu) * r, (x + mu) * r);
        if q >= f64::MIN_POSITIVE && r >= f64::MIN_POSITIVE && b < f64::INFINITY {
            return (a, b);
        }
        let s = math::sqrt(lam) / math::sqrt(x);
        let sum = x + mu;
        let plus = if sum.is_finite() {
            sum / mu
        } else {
            x / mu + 1.0
        };
        (s * ((x - mu) / mu), s * plus)
    }
    /// `h = √(2λ/x)` for the sf's `erfcx` difference; `√2·√λ/√x` where `2λ/x`
    /// is not a normal finite number (it is subnormal past about `x = λ·9e307`,
    /// and `2λ` overflows for `λ > MAX/2`).
    fn sf_h(&self, x: f64) -> f64 {
        let q = 2.0 * self.shape / x;
        if positive_normal(q) {
            math::sqrt(q)
        } else {
            core::f64::consts::SQRT_2 * math::sqrt(self.shape) / math::sqrt(x)
        }
    }
    /// Root of `cdf(x) = target` (`upper = false`) or `sf(x) = target`
    /// (`upper = true`), `target ∈ (0, ½]`: normal-term seed, then
    /// `bracketed_newton` in `x` (`ln sf` is asymptotically linear in `x`, slope
    /// `−λ/(2μ²)`).
    fn solve(&self, target: f64, upper: bool) -> f64 {
        let (mu, lam) = (self.mean, self.shape);
        // Seed: root of the leading normal term alone, `a(x) = z` with
        // `Φ(z) = target` (lower) or `Φ(−z) = target` (upper). In `s = √x` this is
        // `√λ·s²/μ − z·s − √λ = 0`, so `x = μ²(z + √(z² + 4λ/μ))²/(4λ)`. The
        // reflected term is added to cdf and subtracted from sf, so at the seed
        // `cdf ≥ target` (lower) or `sf ≤ target` (upper): either way the seed
        // sits at or above the root. A moment-matched Gamma seed is not used:
        // the IG lower tail (`≈ e^{−λ/(2x)}`) is far thinner than Gamma's
        // `x^k`, so that seed lands where the pdf underflows.
        let z = if upper {
            -norm_quantile(target)
        } else {
            norm_quantile(target)
        };
        let c = 4.0 * lam / mu;
        let r = math::sqrt(z * z + c);
        // z + √(z² + c), rewritten for z < 0 to avoid cancellation.
        let w = if z >= 0.0 { z + r } else { c / (r - z) };
        // μ²w²/(4λ) with `c` in place of `4λ/μ`: `(μw)²` can leave f64 where
        // the seed does not.
        let x = mu * w * (w / c);
        let ln_mass = |x: f64| cut_ln_mass(if upper { self.ln_sf(x) } else { self.ln_cdf(x) });
        let x = bracketed_newton(x, target, upper, false, &ln_mass, &|x| {
            self.ln_density_f64(x).0
        });
        polish_root(
            x,
            target,
            upper,
            &|x| if upper { self.sf(x) } else { self.cdf(x) },
            &|x| self.ln_density_f64(x).0,
        )
    }
}

/// Michael, Schucany & Haas (1976), "Generating random variates using
/// transformations with multiple roots", The American Statistician
/// 30(2):88–90. With `ν ~ N(0, 1)` and `y = ν²`, the two roots
/// `x₁ ≤ μ ≤ x₂` of `λ(x − μ)²/(μ²x) = y` satisfy `x₁·x₂ = μ²`; return `x₁`
/// with probability `μ/(μ + x₁)`, else `x₂`. `ν` is the ziggurat normal of the
/// `Normal` sampler (one 64-bit word on most draws), the root choice one
/// `uniform()` (one word).
impl Sampler for InverseGaussian {
    fn sample<R: RandomSource + ?Sized>(&self, rng: &mut R) -> f64 {
        let mu = self.mean;
        let nu = std_normal_draw(rng);
        // With t = μy/(2λ), x₂ = μ·w and x₁ = μ/w for w = 1 + t + √(t(2 + t)).
        // The textbook x₁ = μ + μ²y/(2λ) − (μ/(2λ))√(4μλy + μ²y²) cancels when
        // μy/λ is large; w has no subtraction. `√t·√(2 + t)` keeps `t²` from
        // overflowing. x₁ is accepted with probability μ/(μ + x₁) = w/(1 + w).
        // `μ/λ` first: `μν²` and `2λ` can overflow where `t` does not.
        let t = 0.5 * (mu / self.shape) * nu * nu;
        let w = 1.0 + t + math::sqrt(t) * math::sqrt(2.0 + t);
        let u = uniform(rng);
        if !w.is_finite() {
            // `μν²/λ` is past f64: x₁ = μ/w = λ/ν², taken with probability
            // w/(1 + w) = 1. `min`: x₁ ≤ μ, and `ν = 0` is x = μ.
            (self.shape / (nu * nu)).min(mu)
        } else if u * (1.0 + w) <= w {
            mu / w
        } else {
            mu * w
        }
    }
}
