//! Rescaling of data whose squares would leave the f64 range.
use crate::math::pow2_exp;

/// Whether a variance or sum of squares computed on unscaled data can be used
/// as it is: far enough from overflow and underflow that its squares (Welch df)
/// and ratios stay accurate. Outside it a fit rescales its data.
pub(crate) fn in_range(v: f64) -> bool {
    (1e-120..=1e120).contains(&v)
}

/// Whether `t²` is subnormal, 0 for a `t ≠ 0`, or not finite, and so has lost digits.
pub(crate) fn square_inexact(t: f64) -> bool {
    t != 0.0 && !(t * t).is_normal()
}

/// The exponent `k` of the largest finite `|x|` over `groups` (0 when there is
/// none or all are 0). Dividing by `2^k` puts that value in [1, 2), so sums of
/// squares neither overflow nor underflow; the scaling is exact.
pub(crate) fn scale_exp(groups: &[&[f64]]) -> i32 {
    let big = groups
        .iter()
        .flat_map(|g| g.iter())
        .filter(|x| x.is_finite())
        .fold(0.0_f64, |m, x| m.max(x.abs()));
    pow2_exp(big)
}

/// Divide every value by `2^k`.
pub(crate) fn scale_down(v: &mut [f64], k: i32) {
    for x in v {
        *x = libm::scalbn(*x, -k);
    }
}
