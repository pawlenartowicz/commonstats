//! Student's t: the upper tail, its inverse and the density far out, for
//! `StudentT` and the t-tests.
//!
//! With `a = df/2`, `x = df/(df + t²)`, `L = −ln x = ln(1 + t²/df)`, the tail is
//! `P(T > |t|) = ½·I_x(a, ½)`. Substituting `u = −ln s` in the beta integral
//! (DiDonato & Morris, ACM TOMS 18(3), 1992, §9, after Temme) gives
//! `I_x(a, ½) = 1/B(a, ½)·∫_L^∞ e^{−νu}·u^{−½}·Σ d_n·(u/2)^{2n} du`,
//! `ν = a − ¼`, `Σ d_n·s^{2n} = (sinh s/s)^{−½}`. At `b = ½` every incomplete
//! gamma function in it reduces to one `erfc(√(νL))`, whose coefficients sum to
//! `B(a, ½)`, so
//! `I_x(a, ½) = erfc(√z) + e^{−z}·√(z/π)·M·R`, `z = νL`,
//! with `M = Γ(ν + ¾)/(Γ(ν + ¼)·√ν)` and a short sum `R = O(1/ν²)`.
//! Away from the centre a series with positive terms takes over, and for small
//! even `df` a finite sum with positive terms. No form subtracts, so the
//! relative error does not grow as the tail falls.
use crate::dd::{Dd, pow_carry, two_prod, two_sum};
use crate::math;
use crate::special::elementary::{FRAC_1_SQRT_PI, erfcx_poly, poly4};
use crate::special::inverse::norm_quantile;

/// Below `a = 10` the expansion in `1/ν²` is too coarse; there `a` is raised by
/// whole steps to at least `SHIFT_TO`.
const SHIFT_BELOW: f64 = 10.0;
const SHIFT_TO: f64 = 12.0;

/// Smallest `x` at which `tail_density` takes the expansion: below it the sum
/// `R`, a series in `(L/2π)²`, needs more terms than the series in `w`.
const X_EXPANSION: f64 = 0.6;

/// Largest whole `df` for the finite sums; their cost grows with `df` and meets
/// that of `tail_density` between 50 and 60.
const WHOLE_MAX: f64 = 50.0;

/// Largest `t` for `tail_odd` at `df > 1`, a difference: below it the tail is
/// above 0.015 for `df ≤ 49`, and the error below 7e-15 (against mpmath, odd
/// `df` 3 to 49); at `t` 2.25 it passes 1e-14.
const ODD_T_MAX: f64 = 2.0;

/// Smallest tail given here; the incomplete beta kernel keeps the rest.
const TAIL_MIN: f64 = 1e-305;

/// `M = Γ(ν + ¾)/(Γ(ν + ¼)·√ν)` for `ν ≥ 9.75`, by its series in `1/ν²`
/// (first dropped term 2e-17).
#[inline(always)]
fn gamma_ratio(nu: f64) -> f64 {
    #[rustfmt::skip]
    const M: [[f64; 4]; 2] = [
        [1.0, 0.015_625, -0.002_319_335_937_5, 0.001_203_536_987_304_687_5],
        [-0.001_298_762_857_913_971, 0.002_385_557_512_752_711_8, -0.006_670_963_462_056_534, 0.026_412_154_660_064_857],
    ];
    poly4(&M, 1.0 / (nu * nu))
}

/// The density at 0, `1/(√df·B(½, df/2))`, for a normal `df > 0`: from
/// `M/√π = 1/(√ν·B(a, ½))`, after `1/B(a, ½) = a/(a + ½)·1/B(a + 1, ½)` up to
/// `SHIFT_TO`.
pub(crate) fn density_at_0(df: f64) -> f64 {
    let (mut a, mut num, mut den) = (0.5 * df, 1.0, 1.0);
    if a < SHIFT_BELOW {
        while a < SHIFT_TO {
            num *= a;
            den *= a + 0.5;
            a += 1.0;
        }
    }
    let nu = a - 0.25;
    math::sqrt(nu * core::f64::consts::FRAC_1_PI / df) * gamma_ratio(nu) * (num / den)
}

/// `(1 + t²/df)^{−p}`, `p = df/2` or a part of it (or `df/2 − ¼`), with the
/// rounding of `1 + t²/df` taken out to first order, so a power far below 1 stays
/// within a few ulp. Past `df = 1e8`, where `pow` of a base that close to 1 would
/// need more than first order, it is `e^{−(p/df)·t²·(1 − s)}`,
/// `s = u/2 − u²/3 + …`, `u = t²/df` (below 1e-4 wherever the value is a normal
/// f64).
fn kernel_pow(df: f64, t2: Dd, p: f64) -> f64 {
    if df > 1e8 {
        let u = t2.0 / df;
        let s = u * (0.5 - u * (1.0 / 3.0 - 0.25 * u));
        let h = p / df;
        // p/df as ¼ or ½ plus a remainder below 1e-8.
        let h0 = if h > 0.375 { 0.5 } else { 0.25 };
        let lo = h0 * (t2.1 - t2.0 * s) + (p - h0 * df) / df * t2.0 * (1.0 - s);
        return math::exp(-h0 * t2.0) * math::exp(-lo);
    }
    let (d, e) = two_sum(df, t2.0);
    let x = df / d;
    let (q, qe) = two_prod(x, d);
    let xl = ((df - q) - qe) - x * (e + t2.1);
    math::pow(x, p) * (1.0 + p * (xl / df))
}

/// The density at `t` where `exp` of a rounded log density would lose digits:
/// `c·√x·x^{df/2}`, `x = df/(df + t²)`, `c = density_at_0(df)`. The power `df/2` is
/// exact, `(df + 1)/2` would round; as the square of a half power a subnormal
/// value rounds once.
#[cfg_attr(not(feature = "dist"), allow(dead_code))]
pub(crate) fn density_far(df: f64, c: f64, t: f64) -> f64 {
    let t = math::fabs(t);
    // Also where `df/t²` is subnormal: `x` has lost digits there, or is 0.
    if (t > 1e140 || df / (t * t) < f64::MIN_POSITIVE) && df < 1e100 {
        let root = math::sqrt(df) / t;
        return c * math::pow(root, df) * root;
    }
    density_far_sq(df, c, two_prod(t, t))
}

/// [`density_far`] for `t ≤ 1e140` given `t²` as a double-double.
#[cfg_attr(not(feature = "dist"), allow(dead_code))]
pub(crate) fn density_far_sq(df: f64, c: f64, t2: Dd) -> f64 {
    let h = kernel_pow(df, t2, 0.25 * df);
    c * math::sqrt(df / (df + t2.0)) * h * h
}

/// `(P(T > t), density at t)` for `0 ≤ t ≤ 1e140` and real `df`; NaN outside
/// `1e-3 < df < 1e100` or for a tail below `TAIL_MIN`. `c` is
/// `density_at_0(df)`.
fn tail_density(df: f64, c: f64, t: f64) -> (f64, f64) {
    /// `d_1 …` of `(sinh s/s)^{−½}` (the coefficients of the module comment).
    #[rustfmt::skip]
    const D: [f64; 12] = [
        -0.083_333_333_333_333_33, 0.006_25, -0.000_504_298_941_798_941_8, 4.343_722_442_680_776e-5,
        -3.896_385_732_323_232e-6, 3.583_335_463_450_790_6e-7, -3.349_747_072_060_578e-8, 3.167_585_434_316_114_6e-9,
        -3.021_036_851_737_096_3e-10, 2.900_415_787_669_253e-11, -2.799_396_748_375_269e-12, 2.713_639_320_017_204e-13,
    ];
    if !(df > 1e-3 && df < 1e100) {
        return (f64::NAN, f64::NAN);
    }
    let t2 = two_prod(t, t);
    let r = 1.0 / (df + t2.0);
    let (x, y) = (df * r, t2.0 * r);
    let l = libm::log1p(t2.0 / df);
    // x^p: past z = 10 `exp` would keep the rounding of `z`, z·ε relative.
    let power = |p: f64| {
        let z = p * l;
        if z < 10.0 {
            math::exp(-z)
        } else {
            kernel_pow(df, t2, p)
        }
    };
    let mut a = 0.5 * df;
    if x < X_EXPANSION {
        // P = c/√df·x^a·Σ_j (df)_j/(a + 1)_j·w^j, w = (1 − √y)/2 (the quadratic
        // transformation of the hypergeometric series, A&S 15.3.26).
        let xa = power(a);
        let w = 0.5 * x / (1.0 + math::sqrt(y));
        let (mut s, mut q, mut j) = (1.0, 1.0, 0.0);
        while q > 0.25 * f64::EPSILON * s {
            for _ in 0..4 {
                q *= w * ((df + j) / (a + 1.0 + j));
                s += q;
                j += 1.0;
            }
        }
        // xa ≥ 2P, so it is normal where P is.
        let p = xa * (c / math::sqrt(df) * s);
        return if p > TAIL_MIN {
            (p, c * xa * math::sqrt(x))
        } else {
            (f64::NAN, f64::NAN)
        };
    }
    // I_x(a, ½) − I_x(a + n, ½) = x^a·√y/B(a, ½)·s/m (DLMF 8.17.20), over the
    // common denominator m = (a)_n.
    let (mut s, mut m) = (0.0, 1.0);
    if a < SHIFT_BELOW {
        let mut q = 1.0;
        while a < SHIFT_TO {
            s = s * a + q;
            m *= a;
            q *= (a + 0.5) * x;
            a += 1.0;
        }
    }
    let nu = a - 0.25;
    let z = nu * l;
    let w = math::sqrt(z);
    let v = 0.25 / (nu * nu);
    let l2 = 0.25 * l * l;
    let (mut q, mut pow, mut n2, mut sum) = (0.0, 1.0, 0.0, 0.0);
    for d in D {
        q = ((n2 + 0.5) * (n2 + 1.5) * q + (z + n2 + 1.5) * pow) * v;
        pow *= l2;
        n2 += 2.0;
        let dq = d * q;
        sum += dq;
        if math::fabs(dq) * (1.0 + z) <= 3e-17 {
            break;
        }
    }
    let upper = 0.5 * (erfcx_poly(w) + w * FRAC_1_SQRT_PI * gamma_ratio(nu) * sum);
    if s == 0.0 {
        let e = power(nu);
        let p = e * upper;
        let root = math::sqrt(x);
        return if p > TAIL_MIN {
            (p, c * e * root * math::sqrt(root))
        } else {
            (f64::NAN, f64::NAN)
        };
    }
    // Here z < 12·ln(1/0.6), so plain `exp` holds.
    let xa = math::exp(-0.5 * df * l);
    (
        math::exp(-z) * upper + 0.5 * c * math::sqrt(df * y) * xa * (s / m),
        c * xa * math::sqrt(x),
    )
}

/// Whether `tail_even` takes `df` and `t`: its powers stay normal there.
#[inline(always)]
fn is_even_small(df: f64, t: f64) -> bool {
    df <= WHOLE_MAX && t < 1e6 && 0.5 * df == math::floor(0.5 * df)
}

/// `P(T > t)`, `t ≥ 0`, for even `df = 2m`: `w^m·Σ_{j<m} C(m − 1 + j, j)·(1 − w)^j`,
/// `w = ½(1 − t/√(df + t²))`, the chance that `m` successes of probability `w`
/// come before `m` failures. `w` is formed as `m/(D + √(D·t²))`, `D = df + t²`,
/// without a subtraction, and its rounding carried into the power and the sum.
#[inline(always)]
fn tail_even(df: f64, t: f64) -> f64 {
    let t2 = two_prod(t, t);
    let (d, e) = two_sum(df, t2.0);
    let dl = e + t2.1;
    let (g2, ge) = two_prod(d, t2.0);
    let g = math::sqrt(g2);
    let (s, se) = two_prod(g, g);
    let gl = if g > 0.0 {
        (((g2 - s) - se) + (ge + (d * t2.1 + dl * t2.0))) / (2.0 * g)
    } else {
        0.0
    };
    let (q, qe) = two_sum(d, g);
    let m = 0.5 * df;
    let r = 1.0 / q;
    let w = m * r;
    let (p, pe) = two_prod(w, q);
    let wl = (((m - p) - pe) - w * (qe + dl + gl)) * r;
    let (power, pl) = pow_carry(w, wl, m as usize, m as usize);
    let v = 1.0 - w;
    let vl = ((1.0 - v) - w) - wl;
    let (mut sum, mut slope, mut c, mut j) = (1.0, 0.0, 1.0, 1.0);
    while j < m {
        c *= v * ((m - 1.0 + j) / j);
        sum += c;
        slope += j * c;
        j += 1.0;
    }
    power * (1.0 + pl) * (sum + slope * (vl / v))
}

/// `P(T > t)`, `t ≥ 0`, for odd `df` (Abramowitz & Stegun 26.7.3):
/// `(atan(√df/t) − sin θ·cos θ·Σ_k (2·4⋯2k)/(3·5⋯(2k + 1))·cos^{2k} θ)/π`,
/// `k ≤ (df − 3)/2`, `tan θ = t/√df`, with the rounding of `cos² θ` carried into
/// the sum. For `df = 1` there is no sum, and no cancellation at any `t`.
#[inline(always)]
fn tail_odd(df: f64, t: f64) -> f64 {
    let root = math::sqrt(df);
    let angle = math::atan(root / t);
    if df == 1.0 {
        return angle / core::f64::consts::PI;
    }
    let t2 = two_prod(t, t);
    let (d, e) = two_sum(df, t2.0);
    let r = 1.0 / d;
    let x = df * r;
    let (q, qe) = two_prod(x, d);
    let xl = (((df - q) - qe) - x * (e + t2.1)) * r;
    let (mut s, mut slope, mut k) = (1.0, 0.0, df - 3.0);
    while k > 0.0 {
        let f = k / (k + 1.0);
        slope = (s + x * slope) * f;
        s = 1.0 + s * x * f;
        k -= 2.0;
    }
    s += slope * xl;
    (angle - t * root * r * s) / core::f64::consts::PI
}

/// `P(T > |t|)` for `df` degrees of freedom, `c = density_at_0(df)`. NaN where it
/// is not formed here: a tail below `TAIL_MIN`, `df ≤ 1e-3` or `df ≥ 1e100`, and
/// a NaN argument.
pub(crate) fn tail(df: f64, c: f64, t: f64) -> f64 {
    let t = math::fabs(t);
    if t == 0.0 {
        return 0.5;
    }
    if is_even_small(df, t) {
        return tail_even(df, t);
    }
    if df == 1.0 || (t < ODD_T_MAX && df <= WHOLE_MAX && 0.5 * (df - 1.0) == math::floor(0.5 * df))
    {
        return tail_odd(df, t);
    }
    if t > 1e140 && df < 1e100 {
        // x^a = (√df/t)^df; every other factor is 1. In range only for df < 2.1.
        let p = c / math::sqrt(df) * math::pow(math::sqrt(df) / t, df);
        return if p > TAIL_MIN { p } else { f64::NAN };
    }
    // `min`: the rounding next to t = 0 could pass the median.
    let p = tail_density(df, c, t).0;
    if p > 0.5 { 0.5 } else { p }
}

/// `x` with `P(T > x) = q` for `0 < q ≤ ½`, `c = density_at_0(df)`. `None` for
/// `df < 1` or `df ≥ 1e100`, for a tail or density near the f64 range, and where
/// the iteration does not settle.
///
/// `df` 1, 2 and 4 have closed forms (4: the trigonometric root of its cubic,
/// for `q ≤ ¼`; nearer the median it cancels). Elsewhere a start and one
/// fourth-order step on the tail itself, more only where the start is poor: near
/// the median the power series of the quantile (Gil, Segura & Temme,
/// arXiv:2012.09789, §3.1), beyond it Cornish–Fisher or Hill (1970). Large `df`
/// take Cornish–Fisher alone once its next term is below rounding.
pub(crate) fn isf(df: f64, c: f64, q: f64) -> Option<f64> {
    use core::f64::consts::{FRAC_PI_2, PI};
    if df == 1.0 {
        return Some(if q > 0.25 {
            math::tan_small(PI * (0.5 - q))
        } else {
            1.0 / math::tan_small(PI * q)
        });
    }
    if df == 2.0 {
        return Some((1.0 - 2.0 * q) / math::sqrt(2.0 * q * (1.0 - q)));
    }
    if df == 4.0 && q <= 0.25 {
        let a = 2.0 * math::sqrt(q * (1.0 - q));
        let phi = if a > 0.5 {
            math::asin(1.0 - 2.0 * q)
        } else {
            FRAC_PI_2 - math::asin(a)
        };
        // cos(φ/3) from the tangent of its half.
        let t = math::tan_small(phi / 6.0);
        let cos = (1.0 - t * t) / (1.0 + t * t);
        return Some(2.0 * math::sqrt(cos / a - 1.0));
    }
    if !(q > TAIL_MIN && df > 1.0 && df < 1e100) {
        return None;
    }
    let (mut x, left_out) = if df > 20.0 {
        cornish_fisher(df, q)
    } else {
        (0.0, f64::INFINITY)
    };
    if left_out <= f64::EPSILON * x {
        return Some(x);
    }
    let centre = q > 0.25;
    if centre {
        x = centre_seed(df, (0.5 - q) / c);
    } else if left_out * (1.0 + x) >= 1e-4 {
        x = hill_seed(df, q);
    }
    for _ in 0..4 {
        let u = if centre {
            centre_residual(df, c, x, 0.5 - q)
        } else {
            let (p, f) = if is_even_small(df, x) {
                // The density only scales the residual: powi's rounding is harmless.
                let z = df / (df + x * x);
                (tail_even(df, x), c * math::sqrt(z) * powi(z, 0.5 * df))
            } else {
                tail_density(df, c, x)
            };
            if f < 1e-300 || f.is_nan() {
                return None;
            }
            (p - q) / f
        };
        // The inverse function's Taylor series in u, with g = −f′/f.
        let (n, r) = (df + 1.0, 1.0 / (df + x * x));
        let g = n * x * r;
        let g1 = n * (df - x * x) * r * r;
        let g2 = -2.0 * g * r * (3.0 * df - x * x) * r;
        let third = (g1 + 2.0 * g * g) / 6.0;
        let fourth = (g2 + g * (7.0 * g1 + 6.0 * g * g)) / 24.0;
        let size = math::fabs(u) * (g + 1.0 / (1.0 + x));
        x += u * (1.0 + u * (0.5 * g + u * (third + u * fourth)));
        // The first term left out is of order size⁵ relative.
        if size < 4e-4 {
            return Some(x);
        }
        if x <= 0.0 || x.is_nan() {
            return None;
        }
    }
    None
}

/// `z^m` for a whole `m < 2³²`, by squaring, to about `m·ε` relative.
#[inline(always)]
pub(crate) fn powi(z: f64, m: f64) -> f64 {
    let (mut k, mut b, mut p) = (m as u32, z, 1.0);
    while k > 0 {
        if k & 1 == 1 {
            p *= b;
        }
        b *= b;
        k >>= 1;
    }
    p
}

/// `(P(0 < T < x) − m)/f(x)`, negated, for a central mass `m`:
/// `P(0 < T < x) = x·f(x)·Σ_j ((df + 1)/2)_j/(3/2)_j·y^j`, `y = x²/(df + x²)`
/// (DLMF 8.17.8), so the root near 0 keeps its relative precision.
#[inline(always)]
fn centre_residual(df: f64, c: f64, x: f64, m: f64) -> f64 {
    let x2 = x * x;
    let a = 0.5 * (df + 1.0);
    let f = c * math::exp(-a * libm::log1p(x2 / df));
    let y = x2 / (df + x2);
    let (mut s, mut q, mut j) = (1.0, 1.0, 0.0);
    while q > 0.25 * f64::EPSILON * s {
        for _ in 0..4 {
            q *= y * ((a + j) / (1.5 + j));
            s += q;
            j += 1.0;
        }
    }
    m / f - x * s
}

/// The quantile's power series in `s = (½ − q)/c` through `s⁹`.
#[inline(always)]
fn centre_seed(df: f64, s: f64) -> f64 {
    let r = 1.0 / df;
    let s2 = s * s;
    let k1 = 1.0 / 6.0;
    let k2 = (7.0 + r) / 120.0;
    let k3 = (127.0 + r * (8.0 + r)) / 5040.0;
    let k4 = (4369.0 + r * (-537.0 + r * (135.0 + r))) / 362_880.0;
    s + s * s2 * (1.0 + r) * (k1 + s2 * (k2 + s2 * (k3 + s2 * k4)))
}

/// Cornish–Fisher expansion of the upper quantile in `1/df` (Abramowitz & Stegun
/// 26.7.5) through `df⁻³`, and the size of its next term.
#[inline(always)]
fn cornish_fisher(df: f64, q: f64) -> (f64, f64) {
    let z = -norm_quantile(q);
    let (w, r) = (z * z, 1.0 / df);
    let g1 = (w + 1.0) / 4.0;
    let g2 = ((5.0 * w + 16.0) * w + 3.0) / 96.0;
    let g3 = (((3.0 * w + 19.0) * w + 17.0) * w - 15.0) / 384.0;
    let g4 = ((((79.0 * w + 776.0) * w + 1482.0) * w - 1920.0) * w - 945.0) / 92_160.0;
    let r2 = r * r;
    (
        z + z * r * (g1 + r * (g2 + r * g3)),
        z * math::fabs(g4) * (r2 * r2),
    )
}

/// Start for the `x ≥ 0` with `P(X > x) = t`, `t ∈ (0, ½)`, `df > 1`, after Hill
/// (1970), "Algorithm 396: Student's t-quantiles", CACM 13(10). With
/// `P = 2t` the two-sided mass, three regimes: a normal-based expansion near
/// the centre (or `df < 2.1`, `P > ½`), a series in `y = (d·P)^(2/df)` in the
/// tail, and `√df·e^(−x)` when `y` underflows. Seed accuracy only: it can be 0 or
/// not finite, and the caller polishes it.
pub(crate) fn hill_seed(df: f64, t: f64) -> f64 {
    let pi = core::f64::consts::PI;
    let p = 2.0 * t;
    let a = 1.0 / (df - 0.5);
    let b = 48.0 / (a * a);
    let mut c = ((20700.0 * a / b - 98.0) * a - 16.0) * a + 96.36;
    let d = ((94.5 / (b + c) - 3.0) / b + 1.0) * math::sqrt(a * pi / 2.0) * df;
    let mut y = math::pow(d * p, 2.0 / df);
    let log_path = y < f64::EPSILON;
    let mut x = 0.0;
    if log_path {
        // ln(P/2) = ln t
        x = (math::log(d) + core::f64::consts::LN_2 + math::log(t)) / df;
        y = math::exp(2.0 * x);
    }
    if (df < 2.1 && p > 0.5) || y > 0.05 + a {
        let x = norm_quantile(t);
        if df < 5.0 {
            c += 0.3 * (df - 4.5) * (x + 0.6);
        }
        let x2 = x * x;
        c += (((0.05 * d * x - 5.0) * x - 7.0) * x - 2.0) * x + b;
        let y = (((((0.4 * x2 + 6.3) * x2 + 36.0) * x2 + 94.5) / c - x2 - 3.0) / b + 1.0) * x;
        math::sqrt(df * math::expm1(a * y * y))
    } else if log_path && x < -53.0 * core::f64::consts::LN_2 {
        math::sqrt(df) * math::exp(-x)
    } else {
        let y = ((1.0 / (((df + 6.0) / (df * y) - 0.089 * d - 0.822) * (df + 2.0) * 3.0)
            + 0.5 / (df + 4.0))
            * y
            - 1.0)
            * (df + 1.0)
            / (df + 2.0)
            + 1.0 / y;
        math::sqrt(df * y)
    }
}

#[cfg(test)]
mod tests {
    use super::{density_at_0, isf, tail};

    /// Both sides of every change of form. mpmath at 60 digits: `½·I_x(df/2, ½)`,
    /// above `df = 1e4` the integral of the density.
    #[test]
    fn tail_matches_mpmath() {
        for (df, t, want) in [
            (0.3, 0.5, 0.400_355_396_310_738_8),
            (0.3, 1e40, 3.495_007_233_838_563e-13),
            (1.0, 1e150, 3.183_098_861_837_907e-151),
            (1.5, 1e145, 1.192_448_240_555_657_8e-218),
            (2.0, 3.0, 0.047_732_983_133_354_56),
            (3.0, 0.75, 0.253_857_289_712_067_1),
            (3.0, 1.5, 0.115_291_932_622_411_52),
            (5.3, 0.2, 0.424_464_986_818_484_44),
            (5.3, 2.0, 0.049_356_176_511_432_87),
            (5.3, 1e20, 1.373_201_993_207_334_3e-105),
            (19.0, 0.999, 0.165_174_258_914_467_21),
            (19.0, 1.001, 0.164_702_777_747_198_66),
            (19.9, 3.0, 0.003_551_481_180_327_651_2),
            (20.1, 3.0, 0.003_524_575_873_755_188_3),
            (30.0, 2.0, 0.027_312_522_481_491_55),
            (30.0, 100000.0, 1.036_453_420_073_314_4e-129),
            (49.0, 0.9, 0.186_261_124_781_010_7),
            (50.0, 12.0, 1.231_190_312_666_272_3e-16),
            (52.0, 5.0, 3.443_644_070_743_706_3e-6),
            (52.0, 6.0, 9.627_132_146_444_839e-8),
            (1000.0, 2.0, 0.022_885_173_246_625_82),
            (1000.0, 30.0, 7.687_343_722_021_741e-142),
            (5e7, 35.0, 1.133_396_535_271_698_2e-268),
            (1.01e8, 2.0, 0.022_750_133_284_589_275),
            (1.01e8, 36.0, 4.200_076_164_933_883_5e-284),
            (1e12, 20.0, 2.753_624_229_301_250_6e-89),
        ] {
            let got = tail(df, density_at_0(df), t);
            let rel = ((got - want) / want).abs();
            assert!(rel < 2e-15, "df {df} t {t}: {got:e} vs {want:e} ({rel:e})");
        }
    }

    /// `isf` undoes `tail`: the error of `x` is the residual over `x·f(x)/q`,
    /// at least about ½ for `q ≤ 0.3`.
    #[test]
    fn isf_inverts_tail() {
        for df in [
            1.0, 1.3, 2.0, 3.0, 4.0, 5.5, 8.0, 20.5, 60.0, 250.0, 4e3, 1e6, 1e13,
        ] {
            let c = density_at_0(df);
            for q in [1e-280, 1e-100, 1e-20, 1e-6, 0.01, 0.2499, 0.2501, 0.3] {
                // A density near the f64 range is left to the caller.
                let Some(x) = isf(df, c, q) else {
                    assert!(q < 1e-200, "df {df} q {q}");
                    continue;
                };
                let back = tail(df, c, x);
                // q·|d ln q/d ln x|·ε: what the rounding of x alone moves.
                let slope = (tail(df, c, x * (1.0 - 1e-6)) / q - 1.0) * 1e6;
                let rel = ((back - q) / q).abs();
                assert!(
                    rel < 2e-15 + 2e-15 * slope,
                    "df {df} q {q}: {back:e} ({rel:e})"
                );
            }
        }
        assert!(isf(0.9, density_at_0(0.9), 0.1).is_none());
    }
}
