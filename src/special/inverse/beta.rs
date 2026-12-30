//! Inverse of the regularized incomplete beta.
use super::normal::norm_ppf;
use super::solve::{bisect_bits, bisect_bits_near, bracketed_newton};
use crate::dd::{ln_split, two_sum};
use crate::math;
use crate::special::elementary::{erfcx, ln_beta};
use crate::special::incomplete::{
    BetaConst, NO_CONST, beta_mass_and_slope, beta_reg, beta_reg_parts, beta_step, const_or_new,
    int_shape, ln_beta_reg, pq_from_parts,
};
use crate::special::masses::binom_tail_sum;
use crate::special::saddle::{beta_lambda, beta_saddle_dev};

/// Inverse regularized incomplete beta I⁻¹_p(a,b): the x with I_x(a,b) = p, for
/// t/F/beta quantiles. For p > ½ it solves 1 − I_x(a,b) = I_{1−x}(b,a) = 1 − p,
/// since with both I and p near 1 their difference would cancel. The solve is on
/// x itself, so a small root keeps its relative precision. Between arguments p an
/// ulp apart the result can step back by a few ulp.
///
/// `a`, `b`: shape parameters, > 0. At a shape of 0 or ∞ the limit, for p in
/// (0, 1): 0 for a = 0 or b = ∞, 1 for b = 0 or a = ∞, NaN at (0, 0) and
/// (∞, ∞), where it depends on the path. NaN for a negative or NaN shape.
/// `p`: probability; NaN outside \[0, 1\]; 0 returns 0, 1 returns 1. A root below half the smallest subnormal returns 0, and one
/// between that and the smallest subnormal returns the smallest subnormal.
///
/// Accuracy: see the table in `special`. The error is that of [`beta_reg`] (for
/// subnormal p, of [`ln_beta`]) divided by the slope of ln I in ln x, so it grows
/// as the shapes shrink. `a == b` with p = ½ returns ½ exactly. A subnormal root
/// is exact to its spacing. Same convention as `scipy.special.betaincinv`; checked
/// against the reference values (`tests/fixtures/accuracy_special.json`).
pub fn inv_beta_reg(a: f64, b: f64, p: f64) -> f64 {
    // Also taken for a NaN shape.
    if !(a > 0.0 && b > 0.0 && a <= f64::MAX && b <= f64::MAX) {
        return if !(a >= 0.0 && b >= 0.0) || !(0.0..=1.0).contains(&p) {
            f64::NAN
        } else if p > 0.0 && p < 1.0 {
            beta_step(a, b)
        } else {
            p
        };
    }
    inv_beta_reg_with(NO_CONST, a, b, p)
}

/// [`inv_beta_reg`] given the stored `beta_const` of the shapes or `NO_CONST`.
///
/// For p > ½, `inv_beta_reg_upper` at 1 − p. Else `beta_root`, which stops where
/// its error bound is below 1e-15 and does not search the neighbouring floats.
/// Where that gives none (a shape below 1e-3 or above 1e100, one above 1e8 beside
/// one below 1, a p below 1e-280, a root below 1e-290, steps that do not settle),
/// `bracketed_newton` on ln I from `as109_seed`, then `bisect_bits_near` on I from
/// that guess; the bracket keeps Newton safe where I_x is near-flat and plain
/// Newton crawls. For subnormal p, `bisect_bits` on ln I, which reaches every root down to the smallest
/// subnormal, then a Newton step by `tail_newton` for a root well below the mean,
/// by `subnormal_target_polish`, or by both.
pub(crate) fn inv_beta_reg_with(k: BetaConst, a: f64, b: f64, p: f64) -> f64 {
    if a.is_nan() || b.is_nan() || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return 1.0;
    }
    if a == b && p == 0.5 {
        // Exact by symmetry; at tiny shapes the computed I is ½ on nearly all
        // of (0, 1) and the search would end at 5e-324 (`a = b = 1e-20`).
        return 0.5;
    }
    if p > 0.5 {
        // 1 − p is exact (Sterbenz).
        return inv_beta_reg_upper(k, a, b, 1.0 - p);
    }
    if let Some((x, _)) = beta_root(a, b, k, p, false) {
        return x;
    }
    if p >= f64::MIN_POSITIVE {
        let lb = ln_beta(a, b);
        let ln_pdf = |x: f64| (a - 1.0) * math::log(x) + (b - 1.0) * libm::log1p(-x) - lb;
        let x = bracketed_newton(
            as109_seed(a, b, p),
            p,
            false,
            true,
            &|x| ln_beta_reg(a, b, x, 1.0 - x),
            &ln_pdf,
        );
        return bisect_bits_near(&|x| beta_reg(a, b, x), p, 0.0, 1.0, x);
    }
    // For subnormal p, `beta_reg` and p both keep only a few significant bits, so
    // compare ln I (`ln_beta_reg`, exact in the log) with ln p.
    let ln_i = |x: f64| ln_beta_reg(a, b, x, 1.0 - x);
    let x = bisect_bits(&ln_i, math::log(p), f64::NEG_INFINITY, 0.0);
    let tail = x > 0.0 && x <= 0.125 && (a + b) * x <= 0.125 * (a + 1.0);
    let x = if tail { tail_newton(a, b, p, x) } else { x };
    // `tail_newton`'s residual keeps the rounding of `ln B(a, b)`, the
    // kernel's parts that of `a·ln x` (its `x^a` underflows to the log form):
    // after the first, the second step is taken only where it is the more
    // precise (r 23 → 1 at `I⁻¹(3, 1e-315)` for p = 5e-324, where `ln B ≈ 725`;
    // 184ε kept off `I⁻¹(2, 0.5)` for p = 1.6e-314, where `a·ln x ≈ −720`).
    if !tail || math::fabs(ln_beta(a, b)) > math::fabs(a * math::log(x)) {
        subnormal_target_polish(a, b, p, x, false)
    } else {
        x
    }
}

/// Root `x` of `1 − I_x(a, b) = q`, the upper-tail inverse (`Beta::isf`, and
/// [`inv_beta_reg`] for p > ½ with q = 1 − p): `beta_root`, and outside its
/// range, for a normal q, `bracketed_newton` on `ln I_{1−x}(b, a)` from `1 − as109_seed(b, a, q)`, then
/// `bisect_bits_near` on the sf, the complement evaluated directly by the kernel
/// (`beta_reg_parts` with `y = 1 − x`, exact for x ≥ ½), so a small q is never
/// formed as 1 − p. For subnormal q it bisects on x, comparing
/// `−ln(1 − I_x(a, b)) = −ln I_{1−x}(b, a)` with `−ln q`, and polishes that
/// root by one Newton step on the kernel's parts (`subnormal_target_polish`).
/// q ≤ 0 returns 1, q ≥ 1 returns 0.
pub(crate) fn inv_beta_reg_upper(k: BetaConst, a: f64, b: f64, q: f64) -> f64 {
    if a.is_nan() || b.is_nan() || q.is_nan() {
        return f64::NAN;
    }
    if q <= 0.0 {
        return 1.0;
    }
    if q >= 1.0 {
        return 0.0;
    }
    if a == b && q == 0.5 {
        return 0.5; // as in `inv_beta_reg`
    }
    if let Some((x, _)) = beta_root(a, b, k, q, true) {
        return x;
    }
    if q < f64::MIN_POSITIVE {
        let neg_ln_sf = |x: f64| -ln_beta_reg(b, a, 1.0 - x, x);
        let x = bisect_bits(&neg_ln_sf, -math::log(q), 0.0, f64::INFINITY);
        return subnormal_target_polish(a, b, q, x, true);
    }
    let lb = ln_beta(a, b);
    let ln_pdf = |x: f64| (a - 1.0) * math::log(x) + (b - 1.0) * libm::log1p(-x) - lb;
    let x = bracketed_newton(
        1.0 - as109_seed(b, a, q),
        q,
        true,
        true,
        &|x| ln_beta_reg(b, a, 1.0 - x, x),
        &ln_pdf,
    );
    let sf = |x: f64| {
        let (m, e, complement) = beta_reg_parts(a, b, x, 1.0 - x);
        pq_from_parts(m, e, complement).1
    };
    bisect_bits_near(&|x| -sf(x), -q, -1.0, 0.0, x)
}

/// `(x, 1 − x)` with `I_x(a, b) = target`, or `1 − I_x(a, b) = target` for `upper`, `target ≤ ½`,
/// each of the two to full relative precision.
///
/// Segura's Schwarzian-Newton step (Math. Comp. 86(304), 865–879, 2017; arXiv:1505.01983) in
/// `z = ln(x/(1 − x))`. There `dI/dz = D = x^a·y^b/B(a, b)`, the prefactor the kernel forms anyway,
/// `l = d ln D/dz = a·y − b·x` and `d²ln D/dz² = −(a + b)·x·y`, so half the Schwarzian derivative of
/// `I − p` is `Ω = −½·((a + b)·x·y + ½·l²) < 0` for all shapes. With `h = f/(D − ½·f·l)`,
/// `f = I − p`, the step is `−artanh(√|Ω|·h)/√|Ω|`. `I` is exponential in `z` in both tails, where
/// `Ω` is constant and the step exact. Its error is `Ω′·δ⁴/12 + Ω″·δ⁵/60 + …`, with
/// `Ω′ = ½·(a + b)·x·y·(l − (y − x))`. Those two terms are subtracted. The rest, measured over shapes
/// from 3e-3 to 200, is at most `0.01·δ·((|Ω| + 1)·δ²)^{5/2}`, so the loop stops where that is below
/// 1e-15 without a call to confirm it.
///
/// `None` where the mass nears the end of the f64 range or the steps do not settle: the caller
/// then takes its bracketed solver.
pub(crate) fn beta_root(
    a: f64,
    b: f64,
    k: BetaConst,
    target: f64,
    upper: bool,
) -> Option<(f64, f64)> {
    // Beside a shape below 1 the bracketed solver is the closer one past 1e8.
    let max_shape = if a.min(b) < 1.0 { 1e8 } else { 1e100 };
    if target < 1e-280 || a.min(b) < 1e-3 || a.max(b) > max_shape {
        return None;
    }
    if a == 1.0 || b == 1.0 {
        // `1 − I = y^b` at `a = 1`, `I = x^a` at `b = 1`. Past 16 the rounding of the exponent
        // would show.
        let ln = if upper == (a == 1.0) {
            math::log(target)
        } else {
            libm::log1p(-target)
        };
        let e = ln / if a == 1.0 { b } else { a };
        if e > -16.0 {
            let (t, u) = (math::exp(e), -math::expm1(e));
            return Some(if a == 1.0 { (u, t) } else { (t, u) });
        }
    }
    let mut k = k;
    let (mut x, mut y) = beta_seed(a, b, target, upper);
    for _ in 0..8 {
        if !(x > 1e-290 && y > 1e-290) {
            return None;
        }
        let (v, complement, d) = tail_and_slope(&mut k, a, b, x, y);
        // I − p from whichever tail the kernel gave.
        let f = if complement == upper {
            v - target
        } else {
            (0.5 - v) + (0.5 - target)
        };
        let f = if upper { -f } else { f };
        let l = a * y - b * x;
        let h = f / (d - 0.5 * f * l);
        let xy = x * y;
        let (skew, sxy) = (y - x, (a + b) * xy);
        let w = 0.5 * (sxy + 0.5 * l * l);
        let t2 = w * h * h;
        let delta = if t2 < 0.05 {
            -h * ((1.0 + t2 * (1.0 / 3.0)) + t2 * t2 * (0.2 + t2 * (1.0 / 7.0)))
        } else if t2 < 0.98 {
            let t = math::sqrt(t2);
            -h * math::atanh(t) / t
        } else {
            // A mass many times off the target: Newton on its log, exact where the mass is a
            // power of `x` or of `y`.
            let mass = if complement == upper { v } else { 1.0 - v };
            let step = math::log(mass / target) * mass / d;
            if upper { step } else { -step }
        };
        // `e^δ − 1`, its series where the steps end.
        let (g, last) = if math::fabs(delta) < 0.1 {
            let d2 = delta * delta;
            let w1 = 0.5 * sxy * (l - skew);
            let w2 = 0.5 * sxy * (skew * (l - skew) - (a + b - 2.0) * xy);
            let delta = delta - d2 * d2 * (w1 * (1.0 / 12.0) + w2 * delta * (1.0 / 60.0));
            let q = (w + 1.0) * d2;
            let q2 = q * q;
            let d2 = delta * delta;
            let g = delta
                + d2 * ((0.5 + delta * (1.0 / 6.0)) + d2 * (1.0 / 24.0 + delta * (1.0 / 120.0)));
            (g, q2 * q2 * q * d2 < 1e-26)
        } else {
            (math::expm1(delta), false)
        };
        let s = 1.0 + x * g;
        if x <= y {
            x += xy * g / s;
            y = 1.0 - x;
        } else {
            y -= xy * g / s;
            x = 1.0 - y;
        }
        if last {
            return Some((x, y));
        }
    }
    None
}

/// Smaller shape from which [`tail_and_slope`] tries [`tail_over_slope`]: about where its terms,
/// up to 40 at the median, cost less than those of the continued fraction.
const TAIL_SERIES_FROM: f64 = 1000.0;

/// What `beta_mass_and_slope` gives, by a cheaper route where the shapes allow one. An error `e` in
/// the ratio of the tail to the slope moves the root and its complement by at most `e` relative, and
/// that ratio is near `√(1/a + 1/b)`, so at large shapes the tail needs fewer digits here than as a
/// value. `k` is filled where a route needs it.
fn tail_and_slope(k: &mut BetaConst, a: f64, b: f64, x: f64, y: f64) -> (f64, bool, f64) {
    let int = |s: f64| s == f64::from(s as i32);
    if a + b <= 256.0 && int(a) && int(b) {
        // `I_p(s, t) = P(X ≥ s)` for `X ~ Binomial(s + t − 1, p)`.
        let swap = y < x;
        let (s, t, p) = if swap { (b, a, y) } else { (a, b, x) };
        let (m, sum, above) = binom_tail_sum(s - 1.0, t, p);
        let v = m * sum;
        if v >= 1e-290 {
            let d = m * if above { s * (1.0 - p) } else { t * p };
            return (v, above == swap, d);
        }
    }
    if a.min(b) > TAIL_SERIES_FROM {
        let lambda = beta_lambda(a, b, x, y);
        let complement = lambda < 0.0;
        let r = if complement {
            tail_over_slope(b, a, y, x)
        } else {
            tail_over_slope(a, b, x, y)
        };
        if let Some(r) = r {
            *k = const_or_new(*k, a, b);
            let d = k.0 * math::exp(beta_saddle_dev(a, b, x, y, lambda) - k.1);
            return (d * r, complement, d);
        }
    }
    if !(int_shape(a) && int_shape(b)) {
        *k = const_or_new(*k, a, b);
    }
    beta_mass_and_slope(*k, a, b, x, y)
}

/// `I_x(a, b)` over `x^a·y^b/B(a, b)` for large shapes and `x` below the mean, to 2e-16 absolute.
///
/// With the variable of integration as `x·(1 − t/s)` it is `1/(y·s)·∫ e^{−m·t − t²/2}·W(t) dt` over
/// `t ≥ 0`, where `s² = (a − 1) + (b − 1)·ρ²`, `ρ = x/y`, `m = ((a − 1) − (b − 1)·ρ)/s`, and
/// `W = 1 + O(t³)`. `W` solves a linear differential equation with polynomial coefficients, so its
/// Taylor coefficients `e_j` follow a four-term recurrence, and the moments `M_j` of `t^j` follow
/// `M_{j+1} = j·M_{j−1} − m·M_j` from `M_0`, the Mills ratio at `m`. The terms `e_j·M_j` fall like powers of
/// `1/√min(a, b)`. `None` where they have not settled within `TERMS`.
fn tail_over_slope(a: f64, b: f64, x: f64, y: f64) -> Option<f64> {
    const TERMS: usize = 40;
    const INV: [f64; TERMS + 1] = {
        let mut t = [0.0; TERMS + 1];
        let mut i = 1;
        while i <= TERMS {
            t[i] = 1.0 / i as f64;
            i += 1;
        }
        t
    };
    let rho = x / y;
    let (a1, b1) = (a - 1.0, (b - 1.0) * rho);
    let s2 = a1 + b1 * rho;
    let s = math::sqrt(s2);
    let m = (a1 - b1) / s;
    let c1 = (rho - 1.0) / s;
    let c2 = rho / s2;
    let c3 = c1 - m * c2;
    let m0 = math::sqrt(core::f64::consts::FRAC_PI_2) * erfcx(m * core::f64::consts::FRAC_1_SQRT_2);
    // `M_{j−1}`, `M_j` and `e_{j−3}` to `e_j` at `j = 2`.
    let m1 = 1.0 - m * m0;
    let (mut m_prev, mut m_j) = (m1, m0 - m * m1);
    let (mut e3, mut e2, mut e1, mut e0) = (0.0, 1.0, 0.0, 0.0);
    let mut sum = m0;
    let mut before = f64::INFINITY;
    let scale = y * s;
    for (i, inv) in INV.iter().enumerate().skip(3) {
        let j = i as f64 - 1.0;
        let e = (c2 * ((j - 1.0) * e1 - e3) + c3 * e2 - c1 * j * e0) * inv;
        (e3, e2, e1, e0) = (e2, e1, e0, e);
        (m_prev, m_j) = (m_j, j * m_prev - m * m_j);
        let term = e * m_j;
        sum += term;
        // Two in a row, as a single one can be near 0 by a change of sign.
        if math::fabs(term) + before <= 2e-16 * scale {
            return Some(sum / scale);
        }
        before = math::fabs(term);
    }
    None
}

/// Starting point `(x, 1 − x)` of [`beta_root`]. With a shape `s ≤ 1` and `g` the other one, the
/// inverted power series of the mass on the side of `s` where its argument is small,
/// `u = w + (g − 1)/(s + 1)·w²`, `w = (t·s·B(a, b))^{1/s}` (DLMF 8.17.7), `t` the mass there.
/// Elsewhere `as109_seed` on the side of the target. Far in a tail that can land where the mass
/// underflows; there `w` is a lower bound of the root for `g ≥ 1`.
fn beta_seed(a: f64, b: f64, target: f64, upper: bool) -> (f64, f64) {
    let w = |s: f64, t: f64| math::exp((math::log(t * s) + ln_beta(a, b)) / s);
    let (s, g) = (a.min(b), a.max(b));
    if s <= 1.0 {
        let at_one = b < a;
        let w = w(
            s,
            if at_one == upper {
                target
            } else {
                1.0 - target
            },
        );
        let r = (g - 1.0) / (s + 1.0) * w;
        if w < 0.3 && r < 0.3 {
            let u = w * (1.0 + r);
            return if at_one { (1.0 - u, u) } else { (u, 1.0 - u) };
        }
    }
    let (a, b) = if upper { (b, a) } else { (a, b) };
    let mut x = as109_seed(a, b, target);
    if !(x > 0.0 && x < 1.0 - 1e-15) || target < 1e-10 {
        let w = w(a, target).min(0.5);
        x = if x < 1.0 - 1e-15 { w.max(x) } else { w };
    }
    if upper { (1.0 - x, x) } else { (x, 1.0 - x) }
}

/// Starting value for the root of `I_x(a, b) = p`, `0 < p ≤ ½`, after AS 109
/// (Cran, Martin & Thomas, Applied Statistics 26(1), 111–114, 1977), with
/// `y = −Φ⁻¹(p)` from `norm_ppf` in place of its Hastings approximation and
/// `lb = ln B(a, b)`. For `a, b > 1`, Carter's (1947) normal approximation:
/// `r = (y² − 3)/6`, `s = 1/(2a − 1)`, `t = 1/(2b − 1)`, `h = 2/(s + t)`,
/// `w = y·√(h + r)/h − (t − s)·(r + 5/6 − 2/(3h))`, `x = a/(a + b·e^{2w})`.
/// Otherwise AS 64's χ² route: `t = 2b·(1 − 1/(9b) + y·√(1/(9b)))³` (Wilson–
/// Hilferty); for `t ≤ 0`, `x = 1 − exp((ln((1 − p)·b) + lb)/b)`; for
/// `(4a + 2b − 2)/t ≤ 1`, `x = exp((ln(p·a) + lb)/a)`; else
/// `x = 1 − 2/((4a + 2b − 2)/t + 1)`. Not clamped: for extreme inputs it can be
/// ≤ 0 or not finite, which `bracketed_newton` replaces, or ≥ 1, which it
/// evaluates and so closes the bracket from above.
pub(crate) fn as109_seed(a: f64, b: f64, p: f64) -> f64 {
    let y = -norm_ppf(p);
    if a > 1.0 && b > 1.0 {
        let r = (y * y - 3.0) / 6.0;
        let s = 1.0 / (2.0 * a - 1.0);
        let t = 1.0 / (2.0 * b - 1.0);
        let h = 2.0 / (s + t);
        let w = y * math::sqrt(h + r) / h - (t - s) * (r + 5.0 / 6.0 - 2.0 / (3.0 * h));
        return a / (a + b * math::exp(2.0 * w));
    }
    let lb = ln_beta(a, b);
    let d = 1.0 / (9.0 * b);
    let c = 1.0 - d + y * math::sqrt(d);
    let t = 2.0 * b * c * c * c;
    if t <= 0.0 {
        return 1.0 - math::exp((math::log((1.0 - p) * b) + lb) / b);
    }
    let u = (4.0 * a + 2.0 * b - 2.0) / t;
    if u <= 1.0 {
        math::exp((math::log(p * a) + lb) / a)
    } else {
        1.0 - 2.0 / (u + 1.0)
    }
}

/// One Newton step in u = ln x on g(u) = ln I_x(a,b) − ln p, for a subnormal p
/// and a bisected root x ≤ 1/8 with (a+b)·x/(a+1) ≤ 1/8. There `x^a` leaves the
/// f64 range and `ln_beta_reg` forms a·ln x + b·ln y
/// − ln B (`brcomp`) from ln x rounded to |ln x|·ε, so its root is off by
/// ~|ln x|·ε relative (4e-14 at x = 1e-151), and in the subnormal range by up
/// to a unit. Here ln I comes from DLMF 8.17.8,
///   I_x(a,b) = x^a·y^b/(a·B(a,b))·S,  S = Σ_{n≥0} (a+b)_n/(a+1)_n·xⁿ,  y = 1 − x,
/// whose term ratio (a+b+n)/(a+1+n)·x ≤ 1/8 bounds the sum to ~20 terms, and
/// a·ln x − ln p is formed without the large logarithms rounding: each ln is
/// split as k·ln2_hi (exact) + (k·ln2_lo + ln m), m ∈ [√½, √2) (fdlibm's split
/// of ln 2), and a·k·ln2_hi keeps its rounding error by `fma`. What remains is
/// the rounding of ln B(a,b) and ln(S/a), divided by a in x. The slope is
/// dg/du = x·I′/I = a/(y·S). g is linear in u up to the O(x) change of S and y,
/// so a single step lands at the f64 resolution of the residual.
///
/// The series loop stops after 200 terms. The term ratio is at most 1/8 where this
/// is called, so about 20 terms suffice; the cap only stops a runaway, and a NaN
/// term ends the loop through the comparison.
fn tail_newton(a: f64, b: f64, p: f64, x: f64) -> f64 {
    let mut t = x * (a + b) / (a + 1.0);
    let mut s1 = t; // S − 1
    let mut count = 1_usize;
    while t > 1e-17 * s1 && count < 200 {
        let n = count as f64;
        t *= x * (a + b + n) / (a + 1.0 + n);
        s1 += t;
        count += 1;
    }
    let (hx, lx) = ln_split(x);
    let (hp, lp) = ln_split(p);
    let ahx = a * hx;
    let ahx_err = math::fma(a, hx, -ahx);
    // ln(S/a) as one log: ln a and ln B(a,b) cancel as a → 0.
    let ln_g = b * libm::log1p(-x) - ln_beta(a, b) + math::log((1.0 + s1) / a);
    let g = (ahx - hp) + (ahx_err + a * lx - lp + ln_g);
    let du = -g * (1.0 - x) * (1.0 + s1) / a;
    let x1 = if x < f64::MIN_POSITIVE {
        // A subnormal x has too few bits for x + x·(e^du − 1) to round once.
        x * math::exp(du)
    } else {
        x + x * math::expm1(du)
    };
    // False for NaN: keep the bisected x where the step leaves [0, 1].
    if (0.0..=1.0).contains(&x1) { x1 } else { x }
}

/// One Newton step in `u = ln x` on `g(u) = ln mass − ln p` for a subnormal
/// target `p`, `mass` = `I_x(a, b)` (or `1 − I_x(a, b)` for `upper`), from the
/// root `x` of a bisection on `ln mass`. That bisection's `ln mass` keeps
/// `|ln p|·ε/2` absolute (≥ 708·ε/2), so the root is off by that over the slope
/// `s = |dg/du|` relative (r 87 at `Beta(1e-310, 0.5).isf(1e-310)`); a linear
/// mass has no bits left to compare there. The kernel gives the mass as `m·e^{e}`
/// with `e` kept to twice f64 precision in `m`, so `g` is formed from those parts
/// against `ln p = hp + lp` (`ln_split`, `hp` exact): `e − hp` exactly by
/// TwoSum, then `ln m` split the same way, its exact part cancelling against
/// that difference. `s = x^a·y^{b−1}/(B(a, b)·mass)` from logs, needed only
/// to a few digits. `x` unchanged where the kernel evaluated the other side
/// (the mass is then `1 −` a value near 1, with nothing left of it) or the
/// step exceeds 1e-10.
fn subnormal_target_polish(a: f64, b: f64, p: f64, x: f64, upper: bool) -> f64 {
    if !(x > 0.0 && x < 1.0) {
        return x;
    }
    let (m, e, complement) = beta_reg_parts(a, b, x, 1.0 - x);
    if complement != upper || m.is_nan() || m <= 0.0 || m == f64::INFINITY {
        return x;
    }
    let (hp, lp) = ln_split(p);
    let (hm, lm) = ln_split(m);
    let (s, s_err) = two_sum(e, -hp);
    let g = (s + hm) + (s_err + (lm - lp));
    let ln_slope =
        a * math::log(x) + (b - 1.0) * libm::log1p(-x) - ln_beta(a, b) - (math::log(m) + e);
    let du = g / math::exp(ln_slope);
    let du = if upper { du } else { -du };
    if du.is_nan() || math::fabs(du) > 1e-10 {
        return x;
    }
    // The root is at most 1: a root within the step of 1 is 1 (`Beta(8,
    // 8).isf(1e-310)`, from `1 − 2⁻⁵³`).
    if x < f64::MIN_POSITIVE {
        x * math::exp(du)
    } else {
        (x + x * math::expm1(du)).min(1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::{as109_seed, beta_root, inv_beta_reg};
    use crate::math;
    use crate::special::incomplete::NO_CONST;

    #[test]
    fn inv_beta_reg_nan() {
        assert!(inv_beta_reg(f64::NAN, 0.5, 0.5).is_nan());
        assert!(inv_beta_reg(0.5, f64::NAN, 0.5).is_nan());
        assert!(inv_beta_reg(0.5, 0.5, f64::NAN).is_nan());
        for (a, b) in [(2.0, 3.0), (0.0, 3.0), (f64::INFINITY, 3.0)] {
            assert!(inv_beta_reg(a, b, -5e-324).is_nan() && inv_beta_reg(a, b, 1.1).is_nan());
            assert_eq!(
                (inv_beta_reg(a, b, 0.0), inv_beta_reg(a, b, 1.0)),
                (0.0, 1.0)
            );
        }
        assert!(super::inv_beta_reg_upper(NO_CONST, 0.5, 0.5, f64::NAN).is_nan());
    }

    /// `beta_root` in both arguments against mpmath (60 digits): the common
    /// shapes, a seed from the power series, far tails, and the closed forms at
    /// a shape of 1. `(a, b, p, upper, x, 1 − x)`.
    #[test]
    fn beta_root_matches_mpmath() {
        for (a, b, p, upper, x, y) in [
            (
                2.0,
                5.0,
                0.3,
                false,
                0.18180347131894916,
                0.818_196_528_681_050_9,
            ),
            (
                2.0,
                5.0,
                0.3,
                true,
                0.36035769038002026,
                0.639_642_309_619_979_7,
            ),
            (0.5, 0.5, 1e-9, false, 2.46740110027234e-18, 1.0),
            (0.5, 0.5, 1e-9, true, 1.0, 2.46740110027234e-18),
            (
                0.05,
                3.5,
                0.4,
                true,
                7.032783089859581e-6,
                0.999_992_967_216_910_1,
            ),
            (
                12.5,
                7.3,
                1e-200,
                false,
                4.373_125_282_600_02e-17,
                0.99999999999999996,
            ),
            (12.5, 7.3, 1e-200, true, 1.0, 9.029405476294691e-29),
            (
                300.0,
                200.0,
                0.01,
                false,
                0.5485576946086829,
                0.4514423053913171,
            ),
            (
                1e6,
                2.5,
                0.5,
                false,
                0.999_997_824_273_903,
                2.17572609685673e-6,
            ),
            (1.0, 7.0, 1e-20, false, 1.4285714285714285e-21, 1.0),
            (3.0, 1.0, 0.2, true, 0.9283177667225558, 0.07168223327744423),
            (
                40.0,
                0.3,
                0.1,
                true,
                0.9999918356748624,
                8.164325137641658e-6,
            ),
        ] {
            let got = beta_root(a, b, NO_CONST, p, upper).unwrap();
            for (got, want) in [(got.0, x), (got.1, y)] {
                assert!(
                    math::fabs(got / want - 1.0) < 1e-14,
                    "{a} {b} {p} {upper}: {got:e} vs {want:e}"
                );
            }
        }
        // Past its range it leaves the root to the bracketed solver.
        assert!(beta_root(1e-3, 5.0, NO_CONST, 0.5, false).is_none());
        assert!(beta_root(2.0, 5.0, NO_CONST, 1e-300, false).is_none());
    }

    /// The routes of `tail_and_slope`, against mpmath: the binomial sum, the tail series on either
    /// side, and the kernel at a shape above 1e8. `(a, b, p, upper, x)`.
    #[test]
    fn beta_root_of_counts_matches_mpmath() {
        for (a, b, p, upper, want) in [
            (30.0, 71.0, 0.025, false, 0.21240642048953662),
            (3001.0, 7000.0, 0.025, true, 0.3090889969760002),
            (30000.0, 70001.0, 0.4, false, 0.2996286199991708),
            (3.0, 999_999_998.0, 0.025, false, 6.186721233228958e-10),
        ] {
            let got = beta_root(a, b, NO_CONST, p, upper).unwrap().0;
            assert!(
                math::fabs(got / want - 1.0) < 1e-14,
                "{a} {b} {p} {upper}: {got:e} vs {want:e}"
            );
        }
    }

    /// One point per branch of the seed, against scipy `betaincinv`.
    #[test]
    fn as109_seed_is_near_the_root() {
        for (a, b, p, root) in [
            (2.0, 5.0, 0.3, 0.181803),    // Carter, a, b > 1
            (50.0, 0.5, 0.025, 0.950764), // chi-squared route (Wilson-Hilferty)
            (0.5, 5.0, 0.01, 1.65127e-5), // lower power-law tail
            (5.0, 0.05, 0.4, 0.999995),   // upper power-law tail
        ] {
            let x = as109_seed(a, b, p);
            assert!(
                (x / root - 1.0).abs() < 0.2,
                "seed({a}, {b}, {p}) = {x}, root {root}"
            );
        }
    }

    /// Deep lower tail, where halving [0, 1] in x would stall at ~4e-25
    /// (4.136e-25 for Beta(2,3) at 1e-300) and a subnormal p is easy to lose
    /// bits from (Beta(50,80): 5e-6 relative at 1e-320, 1.3e-2 at 5e-324); the
    /// p > 0.5 side with a small root, which 1 − I⁻¹(b, a, 1 − p) would leave
    /// with absolute precision only; and one
    /// normal-range point. Truth: mpmath at 60 dps, bisection on ln x of the
    /// DLMF 8.17.22 continued fraction for ln I_x (ln(1 − I) past the reflection
    /// point) to 1e-30, at the exact f64 inputs. The tolerance is set by `ln_beta`
    /// (2.7e-15 in ln B(2,3)), which enters x divided by a.
    #[test]
    fn inv_beta_reg_tails_match_mpmath() {
        for (a, b, p, want) in [
            (2.0, 3.0, 1e-300, 4.082_482_904_638_63e-151),
            (50.0, 80.0, 1e-320, 7.494_785_532_881_266e-8),
            (50.0, 80.0, 5e-324, 6.436_280_939_579e-8),
            (2.0, 3.0, 1e-310, 4.082_482_904_638_624e-156),
            (0.5, 0.5, 1e-30, 2.467_401_100_272_340_1e-60),
            (3.0, 1e8, 1e-310, 8.434_326_568_674_218e-112),
            (7.5, 0.25, 1e-200, 3.134_404_537_196_548_7e-27),
            (1.0, 1e6, 1e-300, 1e-306),
            (2.0, 1000.0, 0.99, 6.613_073_955_788_385e-3),
            (4.0, 5000.0, 0.999_999, 0.004_259_712_887_593_807),
            (2.0, 3.0, 0.05, 0.097_611_462_886_414_34),
            // t-quantile roots at df 1 and 2 (htest::ci t_crit at levels 1 − 1e-12 and
            // 1 − 1e-15): closed forms sin²(πp/2) for I(½, ½) and 2p − p² for I(1, ½),
            // mpmath 60 dps at the f64 p = 1 − level.
            (
                0.5,
                0.5,
                1.0 - 0.999_999_999_999,
                2.467_291_935_166_677_4e-24,
            ),
            (
                0.5,
                0.5,
                1.0 - 0.999_999_999_999_999,
                2.463_458_398_528_700_3e-30,
            ),
            (
                1.0,
                0.5,
                1.0 - 0.999_999_999_999_999,
                1.998_401_444_325_280_6e-15,
            ),
        ] {
            let got = inv_beta_reg(a, b, p);
            assert!(
                ((got - want) / want).abs() < 3e-15,
                "inv_beta_reg({a}, {b}, {p:e}) = {got:e}, want {want:e}"
            );
        }
        // Subnormal root: I_x(1, 30) = 1 − (1 − x)³⁰ ≈ 30x, true root
        // 3.3333e-322, whose nearest float is 67 units of 2^−1074.
        assert_eq!(inv_beta_reg(1.0, 30.0, 1e-320), 3.3e-322);
        // Roots below the f64 range (mpmath: 1.65e-621 and 3.68e-1001) give 0.
        assert_eq!(inv_beta_reg(0.5, 5.0, 1e-310), 0.0);
        assert_eq!(inv_beta_reg(0.001, 2.0, 0.1), 0.0);
    }
}
