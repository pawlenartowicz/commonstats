//! The odds ratio of a 2×2 table `[[a, b], [c, d]]`: the sample value and its
//! direction, Yates' corrected χ², and Cornfield's interval.
use super::ext::Ext;
use crate::htest::ci::z_crit;
use crate::math;
use crate::special::inverse::bracketed_newton;

/// `ad` and `bc`, for any finite counts.
fn products(cells: &[f64]) -> (Ext, Ext) {
    let mul = |i: usize, j: usize| Ext::new((cells[i], 0.0), 0).mul(Ext::new((cells[j], 0.0), 0));
    (mul(0, 3), mul(1, 2))
}

/// The sample odds ratio `ad/(bc)` of a table without an empty row or column.
pub(super) fn sample_or(cells: &[f64]) -> f64 {
    let (ad, bc) = products(cells);
    if bc.m == 0.0 {
        f64::INFINITY
    } else {
        ad.div(bc).value()
    }
}

/// `√chi2` with the sign of `a − E[a]`, which is that of `ad − bc`; the
/// difference `a − E[a]` itself loses its digits at large counts.
pub(super) fn signed_root(cells: &[f64], chi2: f64) -> f64 {
    let (ad, bc) = products(cells);
    let diff = ad.add(bc.neg()).m;
    if diff == 0.0 {
        0.0
    } else {
        math::sqrt(chi2).copysign(diff)
    }
}

/// Yates' corrected χ² `N·max(|ad − bc| − N/2, 0)²/(n1·n2·m1·m2)` of whole
/// counts with a total of at most 2⁵³, the difference exact.
pub(super) fn yates([a, b, c, d]: [i64; 4]) -> f64 {
    let wide = |x: i64, y: i64| i128::from(x) * i128::from(y);
    let n = a + b + c + d;
    let twice = 2 * (wide(a, d) - wide(b, c)).abs() - i128::from(n);
    let half = 0.5 * twice.max(0) as f64;
    let product = |x: i64, y: i64| x as f64 * y as f64;
    n as f64 * (half / product(a + b, c + d)) * (half / product(a + c, b + d))
}

/// Cornfield's interval of the odds ratio, the ψ whose χ² (with `shift` = ½,
/// corrected) stays within the normal quantile of `level`.
pub(super) fn cornfield([a, b, c, d]: [f64; 4], level: f64, shift: f64) -> (f64, f64) {
    let z = z_crit(level);
    let lower = lower_end([a, b, c, d], z, shift);
    // Swapping the columns inverts the odds ratio.
    let upper = 1.0 / lower_end([b, a, d, c], z, shift);
    // At a tiny level the two are within an ulp, and rounding can swap them.
    (lower.min(upper), upper)
}

/// The lower end. With the margins fixed, the counts expected at ψ are
/// `a − t`, `b + t`, `c + t` and `d − t`; this solves `t·√S = z`, `S` the sum
/// of their reciprocals, and gives the ψ of those counts. `t·√S` rises with t.
fn lower_end([a, b, c, d]: [f64; 4], z: f64, shift: f64) -> f64 {
    // `a` is the smallest count the margins allow.
    if a == 0.0 || d == 0.0 {
        return 0.0;
    }
    let (a, b, c, d) = (a - shift, b + shift, c + shift, d - shift);
    if z < 1e-100 && (b == 0.0 || c == 0.0) {
        // t is about z², which can leave the normal range.
        return a * (d / (b + c)) / z / z;
    }
    let end = a.min(d);
    let root_s = |t: f64| math::sqrt(1.0 / (a - t) + 1.0 / (d - t) + 1.0 / (b + t) + 1.0 / (c + t));
    let ln_mass = |t: f64| {
        if t >= end {
            f64::INFINITY
        } else {
            math::log(t * root_s(t) / z)
        }
    };
    let ln_slope = |t: f64| {
        // Divided twice: a square underflows for a small t.
        let falls = |x: f64| (x - 0.5 * t) / (x - t) / (x - t);
        let rises = |x: f64| (x + 0.5 * t) / (x + t) / (x + t);
        math::log((falls(a) + falls(d) + rises(b) + rises(c)) / (root_s(t) * z))
    };
    let s0 = root_s(0.0);
    let seed = if s0.is_finite() { z / s0 } else { z * z };
    let t = bracketed_newton(seed.min(0.5 * end), 1.0, false, true, &ln_mass, &ln_slope);
    (a - t) / (b + t) * ((d - t) / (c + t))
}
