//! The null distribution of A² against a known distribution in the limit of a
//! large sample.

use super::ad_limit_table::{COEF, PIECES, TAIL};
use super::{series, unit};
use crate::math;

/// `P(A² ≥ a)` for `a < 20`, uncut: rounding can put it above 1. With it what
/// the correction for finite n needs: the index of the piece of `PIECES`, `a`
/// mapped onto it, and the factor that undoes the scaling of its series.
pub(super) fn body(a: f64) -> (f64, usize, f64, f64) {
    // The last piece ends at 20, so the count is an index.
    let i = PIECES.iter().filter(|p| p.0 < a).count();
    let (hi, lo, scaled, start, len) = PIECES[i];
    let x = unit(a, lo, hi);
    let factor = if scaled {
        math::exp(-a) / math::sqrt(a)
    } else {
        1.0
    };
    let c = &COEF[usize::from(start)..][..usize::from(len)];
    (factor * series(x, c, &[]), i, x, factor)
}

/// `e^(−a)·√(3/(πa))`, the scale of p for `a ≥ 20`.
pub(super) fn tail_scale(a: f64) -> f64 {
    math::exp(-a) * math::sqrt(3.0 * core::f64::consts::FRAC_1_PI / a)
}

/// `P(A² ≥ a)`; NaN for a NaN `a`.
pub(in crate::htest) fn limit_sf(a: f64) -> f64 {
    if a <= 0.03 {
        1.0
    } else if a < 20.0 {
        body(a).0.min(1.0)
    } else {
        tail_scale(a) * series(40.0 / a - 1.0, &TAIL, &[])
    }
}
