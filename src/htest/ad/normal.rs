//! The Anderson–Darling test of normality: A² with the mean and the sd of the
//! sample, and its null distribution, which does not depend on the true ones.

use super::ad_normal_table::{BIG, COEF, EDGES, PIECES, SMALL, TAIL};
use super::{a_squared, series, unit};
use crate::accum::moments::Variance;
use crate::descriptive::Ddof;
use crate::math;
use crate::special::elementary::ln_norm_upper;
use crate::special::erfc;
use alloc::vec::Vec;

/// A² of `x`, whose moments are `s`, against the normal distribution with the
/// mean and the n − 1 sd of `x`; NaN for ±∞ or NaN in `x` and without spread.
pub(in crate::htest) fn normality_stat(x: &[f64], s: &Variance) -> f64 {
    let sd = s.sd(Ddof::Sample);
    let z: Vec<f64> = x.iter().map(|&x| -s.mean_minus(x, 0.0) / sd).collect();
    let upper = |z: f64| 0.5 * erfc(z / core::f64::consts::SQRT_2);
    a_squared(
        &z,
        |z| upper(-z),
        upper,
        |z| ln_norm_upper(-z),
        ln_norm_upper,
    )
}

/// The largest A² that `n` values can have: one apart from the others, which
/// are tied.
fn largest(n: f64) -> f64 {
    let r = math::sqrt(n);
    let (top, rest) = ((n - 1.0) / r, 1.0 / r);
    let sum = (n - 1.0) * (n - 1.0) * ln_norm_upper(rest)
        + (2.0 * n - 1.0) * ln_norm_upper(-top)
        + ln_norm_upper(top)
        + (n * n - 1.0) * ln_norm_upper(-rest);
    -n - sum / n
}

/// `Σ c_k·x^k`.
fn poly(c: &[f64], x: f64) -> f64 {
    c.iter().rev().fold(0.0, |s, c| s * x + c)
}

/// `ln P(A² ≥ a)` for `3 ≤ n < 10`.
fn ln_p_few(n: usize, a: f64) -> f64 {
    let (first, count) = SMALL[n - 3];
    let row = &PIECES[usize::from(first)..][..usize::from(count)];
    let top = row[row.len() - 1].1;
    if a <= row[0].0 {
        return 0.0;
    }
    if a >= top {
        return f64::NEG_INFINITY;
    }
    // `a` is below the last end, so the count is an index.
    let (lo, hi, root, start, len) = row[row.iter().filter(|p| p.1 <= a).count()];
    let x = if root {
        2.0 * math::sqrt((a - lo) / (hi - lo)) - 1.0
    } else {
        unit(a, lo, hi)
    };
    let c = &COEF[usize::from(start)..][..usize::from(len)];
    series(x, &[], c) + (n as f64 - 2.0) * libm::log1p(-a / top)
}

/// `ln P(A² ≥ a)` for `n ≥ 10` and `a ≤ 3.2`, from the series in a and 1/n;
/// `top` is `largest(n)`.
fn ln_p_series(n: f64, top: f64, a: f64) -> f64 {
    if a <= EDGES[0] {
        return 0.0;
    }
    let i = EDGES[1..4].iter().filter(|&&e| e <= a).count();
    let at = BIG[i].each_ref().map(|c| series(20.0 / n - 1.0, &[], c));
    let u = a / top;
    series(unit(a, EDGES[i], EDGES[i + 1]), &at, &[]) + (n - 2.0) * (libm::log1p(-u) + u)
}

/// The limit law falls as `e^(−SLOPE·a)`.
const SLOPE: f64 = 5.079_701_07;

/// The shape of `ln P(A² ≥ a)` for `n ≥ 10` and very small p: the sum of two
/// terms, the second for samples near one outlier. `top` is `largest(n)`.
fn ln_p_tail(n: f64, top: f64, a: f64) -> f64 {
    let u = a / top;
    if u >= 1.0 {
        return f64::NEG_INFINITY;
    }
    let (c, v, ln_v) = (&TAIL, 1.0 - u, libm::log1p(-u));
    let one = c[0] + (c[1] + c[2] / a) / a - SLOPE * a - 0.5 * math::log(a)
        + (n - 2.0) * (ln_v + u)
        + a * u * poly(&c[3..8], u)
        + u * poly(&c[8..12], u)
        + (c[12] + c[13] * u + c[14] / a) / n;
    // The second term is negligible here, and its fit does not hold.
    if n > 300.0 && u < 0.3 {
        return one;
    }
    let two = (n - 2.0) * ln_v
        + c[15]
        + c[16] * n
        + c[17] * math::log(n)
        + n * v * poly(&c[18..21], v)
        + v * poly(&c[21..24], v);
    let (big, small) = (one.max(two), one.min(two));
    big + libm::log1p(math::exp(small - big))
}

/// `P(A² ≥ a)`, the p-value of A² = `a` of `n ≥ 3` values from a normal
/// distribution whose mean and sd are estimated; NaN for a smaller n or a NaN `a`.
pub(in crate::htest) fn normality_sf(n: usize, a: f64) -> f64 {
    if n < 3 || a.is_nan() {
        return f64::NAN;
    }
    let ln_p = if n < 10 {
        ln_p_few(n, a)
    } else {
        let n = n as f64;
        let top = largest(n);
        // Where p is about 1e-7. The formula is scaled to meet the series there.
        let join = 3.165 - (5.7 + 16.0 / n) / n;
        if a <= join {
            ln_p_series(n, top, a)
        } else {
            ln_p_tail(n, top, a) + (ln_p_series(n, top, join) - ln_p_tail(n, top, join))
        }
    };
    // Rounding and the fit can pass 0.
    math::exp(ln_p.min(0.0))
}
