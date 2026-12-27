//! Digamma (ψ), numerically-stable log-sum-exp, and [`logit`] with its inverse [`logistic`].
//!
//! `digamma` keeps ≈ 1e-14 relative error, including next to its root at
//! x ≈ 1.4616; see [`digamma`] for the derivation.
use crate::accum::Accumulator;
use crate::accum::simple::Sum;
use crate::dd::{dd_add, dd_div, dd_neg, ln_dd, two_sum};
use crate::math;

/// The positive root of ψ, x₀ = 1.46163214496836234126…, as a double-double.
const ROOT_HI: f64 = 1.4616321449683622;
const ROOT_LO: f64 = 9.549995429965697e-17;
/// ψ is the series below in `x − x₀` for `|x − ROOT_HI| < ROOT_WIDTH`.
const ROOT_WIDTH: f64 = 0.1;
// ψ(x) = (x − x₀)·Σ cₙ(x − x₀)ⁿ, cₙ = ψ⁽ⁿ⁺¹⁾(x₀)/(n+1)!, from mpmath:
//   mp.dps = 60; x0 = findroot(digamma, mpf('1.4616321449683623'))
//   for n in range(14): print(repr(float(polygamma(n+1, x0)/factorial(n+1))))
// ROOT_LO is float(x0 - mpf(float(x0))).
const ROOT_SERIES: [f64; 14] = [
    0.9676722454476212,
    -0.4427631689835921,
    0.258499760955651,
    -0.16394270544240652,
    0.10782405069126237,
    -0.07219956125645471,
    0.04880428816414311,
    -0.03316112647484736,
    0.022597648232218104,
    -0.01542476590494896,
    0.010538791616612175,
    -0.007204534386356869,
    0.004926781395729853,
    -0.003369801655439328,
];

/// Digamma ψ(x) for every real x. At the poles x = −1, −2, … (and every x ≤ −2⁵²,
/// which are integers) it is NaN; at x = ±0 it is ∓∞ (ψ(+0) = −∞, ψ(−0) = +∞).
/// Cost is constant: at most 10 recurrence steps. For x < 0 the reflection
/// ψ(x) = ψ(1 − x) − π·cot(π·r), with r = x − round(x) in [−½, ½] taken
/// exactly. For x > 0, the recurrence
/// ψ(x) = ψ(x+1) − 1/x up to x ≥ 10, then
/// the asymptotic series (Abramowitz & Stegun 6.3.18) through the x⁻¹² term
///   ψ(x) ≈ ln x − 1/(2x) − 1/(12x²) + 1/(120x⁴) − 1/(252x⁶) + 1/(240x⁸)
///          − 1/(132x¹⁰) + 691/(32760x¹²).
/// At x ≥ 10 the first omitted term, 1/(12x¹⁴), is ≤ 8.3e-16 absolute, below the
/// rounding of the recurrence; measured against mpmath the relative error is
/// ≤ 1e-14 on 1e-6 ≤ x ≤ 1e6. Same convention as `scipy.special.digamma`;
/// checked against the reference values
/// (`tests/fixtures/accuracy_special.json`). Within 0.1 of the
/// root x₀ (a double-double constant), ψ is evaluated as a series in `x − x₀`,
/// so its relative error stays at a few ε there too.
pub fn digamma(mut x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::INFINITY.copysign(-x);
    }
    let d = x - ROOT_HI;
    if d.abs() < ROOT_WIDTH {
        // x − ROOT_HI is exact (Sterbenz), so only the final subtraction rounds.
        let d = d - ROOT_LO;
        return d * ROOT_SERIES.iter().rev().fold(0.0, |acc, &c| acc * d + c);
    }
    let mut result = 0.0;
    if x < 0.0 {
        if x == math::floor(x) {
            return f64::NAN;
        }
        // x + ½ is exact here (|x| < 2⁵², so ulp(x) ≤ ½), and r = x − n is exact.
        let r = x - math::floor(x + 0.5);
        let pi = core::f64::consts::PI;
        // cot(πr): near r = ±½ use tan(π(½ − |r|)) (the subtraction is exact), so
        // ψ keeps its relative accuracy at the half-integers, next to its roots.
        let cot = if r.abs() > 0.25 {
            math::tan_small(pi * (0.5 - r.abs())).copysign(r)
        } else {
            1.0 / math::tan_small(pi * r)
        };
        result = -pi * cot;
        if let Some(psi) = digamma_near_root(x, r, result) {
            return psi;
        }
        x = 1.0 - x;
    }
    // At most 10 steps: here x > 0 (x ≤ 0 is reflected above, or is a pole).
    while x < 10.0 {
        result -= 1.0 / x;
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    let series = 1.0 / 12.0
        - inv2
            * (1.0 / 120.0
                - inv2
                    * (1.0 / 252.0
                        - inv2 * (1.0 / 240.0 - inv2 * (1.0 / 132.0 - inv2 * (691.0 / 32760.0)))));
    result + math::log(x) - 0.5 * inv - inv2 * series
}

/// ψ(x) for x < 0 next to a root, where `ψ(1 − x)` and `π·cot(πr)` cancel
/// (30.08 and 30.2 at x ≈ −1.2e13); `None` elsewhere. Their large parts,
/// `ln(1 − x)` and `1/r`, are taken as double-doubles, and the rest of the
/// cotangent as `1/r − π·cot(πr) = 2·Σ_{k≥1} ζ(2k)·r^{2k−1}`. `r ≤ 0.1` holds
/// next to every root below about −1.5e4; above it the terms are under 10.
fn digamma_near_root(x: f64, r: f64, reflected: f64) -> Option<f64> {
    // ζ(2k), k = 1..8.
    const ZETA: [f64; 8] = [
        1.644_934_066_848_226_4,
        1.082_323_233_711_138_2,
        1.017_343_061_984_449,
        1.004_077_356_197_944_3,
        1.000_994_575_127_818,
        1.000_246_086_553_308,
        1.000_061_248_135_058_7,
        1.000_015_282_259_408_6,
    ];
    if !(0.0..=0.1).contains(&r) || x > -1e3 {
        return None;
    }
    let ln = math::log(1.0 - x);
    if (ln + reflected).abs() > 0.25 * ln {
        return None;
    }
    let cot_rest = 2.0 * r * ZETA.iter().rev().fold(0.0, |s, &z| s * (r * r) + z);
    let inv = 1.0 / (1.0 - x);
    // The next term of the asymptotic series, 1/(120·x⁴), is below 1e-14.
    let small = cot_rest - 0.5 * inv - inv * inv / 12.0;
    let large = dd_add(
        ln_dd(two_sum(1.0, -x)),
        dd_neg(dd_div((1.0, 0.0), (r, 0.0))),
    );
    Some(large.0 + (large.1 + small))
}

/// Numerically stable log(Σ exp(xᵢ)) over `xs`. Empty slice → −∞ (log of an
/// empty sum); a NaN in `xs` propagates to the result; a +∞ in `xs` (with no
/// NaN) gives +∞. One pass for the maximum and one for the sum, which is
/// compensated, so the error does not grow with the length (within 1e-14 at
/// 1e6 terms). Matches `scipy.special.logsumexp`
/// (`tests/fixtures/logsumexp.json`).
pub fn logsumexp(xs: &[f64]) -> f64 {
    // Not `f64::max`, which skips NaN: a NaN, once taken, stays.
    let m = xs.iter().copied().fold(
        f64::NEG_INFINITY,
        |m, x| {
            if x > m || x.is_nan() { x } else { m }
        },
    );
    if !m.is_finite() {
        return m;
    }
    // Plain over each block and compensated over the blocks: a plain sum of 1e6
    // terms is off by 1e-11, one of a block by a few 1e-15.
    const BLOCK: usize = 256;
    let plain = |xs: &[f64]| xs.iter().map(|&x| math::exp(x - m)).sum::<f64>();
    let sum = if xs.len() <= BLOCK {
        plain(xs)
    } else {
        let mut sum = Sum::empty();
        xs.chunks(BLOCK).for_each(|block| sum.update(plain(block)));
        sum.finalize()
    };
    m + math::log(sum)
}

/// Log-odds `ln(p/(1 − p))` of a probability `p`, the inverse of [`logistic`].
/// Same as `scipy.special.logit` and R's `qlogis`.
///
/// −∞ at 0, +∞ at 1 and 0 at ½; NaN outside [0, 1] and for NaN. The largest
/// relative error found against mpmath is 4.3e-16, next to the root at ½ too.
///
/// ```
/// use commonstats::special::logit;
/// assert!((logit(0.8) - 4f64.ln()).abs() < 1e-15);
/// ```
pub fn logit(p: f64) -> f64 {
    if (0.25..=0.75).contains(&p) {
        // `2p − 1` is exact here, so nothing cancels next to the root at ½.
        libm::log1p((2.0 * p - 1.0) / (1.0 - p))
    } else {
        math::log(p / (1.0 - p))
    }
}

/// Logistic function `1/(1 + e^(−x))`, the probability with log-odds `x`; the
/// inverse of [`logit`]. Same as `scipy.special.expit` and R's `plogis`.
///
/// 0 at −∞, 1 at +∞, NaN for NaN. For large `x` take `1 − logistic(x)` as
/// `logistic(−x)`, which keeps the digits that the subtraction loses. The
/// largest relative error found against mpmath is 3.0e-16; a result below
/// 2.2e-308, the smallest normal f64, is measured relative to that number. The
/// result is 0 from about x = −745.1 down, where the true value is below every f64.
///
/// ```
/// use commonstats::special::logistic;
/// assert_eq!(logistic(0.0), 0.5);
/// assert!(logistic(40.0) == 1.0 && logistic(-40.0) > 4e-18);
/// ```
pub fn logistic(x: f64) -> f64 {
    if x < 0.0 {
        // `e^(−x)` overflows below −709.8, where the result is still not 0.
        let e = math::exp(x);
        e / (1.0 + e)
    } else {
        1.0 / (1.0 + math::exp(-x))
    }
}

#[cfg(test)]
mod tests {
    use super::{digamma, logsumexp};

    #[test]
    fn logsumexp_edges() {
        assert!(logsumexp(&[f64::NAN]).is_nan());
        assert!(logsumexp(&[1.0, f64::NAN]).is_nan());
        assert!(logsumexp(&[f64::NAN, f64::INFINITY]).is_nan());
        assert_eq!(logsumexp(&[f64::INFINITY]), f64::INFINITY);
        assert_eq!(logsumexp(&[f64::INFINITY, 1.0]), f64::INFINITY);
        assert_eq!(
            logsumexp(&[f64::INFINITY, f64::NEG_INFINITY]),
            f64::INFINITY
        );
        assert_eq!(logsumexp(&[]), f64::NEG_INFINITY);
    }

    #[test]
    fn digamma_next_to_root() {
        // Reference values on both sides of the root.
        for (x, want) in [
            (1.4609999656677246, -6.119193793063274e-4),
            (1.4620000123977661, 3.559151967379671e-4),
        ] {
            assert!((digamma(x) / want - 1.0).abs() < 1e-14, "{x}");
        }
    }

    #[test]
    fn digamma_negative_is_fast_and_right() {
        assert_eq!(digamma(0.0), f64::NEG_INFINITY);
        assert_eq!(digamma(-0.0), f64::INFINITY);
        assert!(digamma(-1.0).is_nan());
        assert!(digamma(-1e16).is_nan());
        assert!(digamma(-4503599627370495.5).is_finite());
        // mpmath.digamma(-0.5) and digamma(-2.5)
        assert!((digamma(-0.5) / 0.03648997397857652 - 1.0).abs() < 1e-14);
        assert!((digamma(-2.5) / 1.103156640645243 - 1.0).abs() < 1e-14);
        let t = std::time::Instant::now();
        let _ = digamma(-1e9 - 0.5);
        assert!(t.elapsed().as_millis() < 50, "O(|x|) recurrence is back");
    }
}
