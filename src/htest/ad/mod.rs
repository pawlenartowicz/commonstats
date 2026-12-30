//! The Anderson–Darling statistic of a sample against a distribution, and its
//! null distributions, read from stored Chebyshev series.

mod ad_limit_table;
mod ad_normal_table;
mod ad_table;
mod known;
mod limit;
mod normal;
mod two_sample;

use crate::accum::Accumulator;
use crate::accum::simple::Sum;
use crate::dist::ContinuousCdf;
use crate::math;
use crate::special::saddle::bd0_f64;

pub(super) use known::ad_sf;
pub(super) use limit::limit_sf;
pub(super) use normal::{normality_sf, normality_stat};
pub(super) use two_sample::{ad2_sf, ad2_stat};

/// Clenshaw's sum of a Chebyshev series in `x`, lowest degree first: the
/// coefficients in `hi`, then those in `lo`.
fn series(x: f64, hi: &[f64], lo: &[f32]) -> f64 {
    let (mut a, mut b) = (0.0, 0.0);
    for &c in lo.iter().rev() {
        (a, b) = (2.0 * x * a - b + f64::from(c), a);
    }
    for &c in hi.iter().rev() {
        (a, b) = (2.0 * x * a - b + c, a);
    }
    a - x * b
}

/// `v` in `[lo, hi]` mapped onto `[−1, 1]`.
fn unit(v: f64, lo: f64, hi: f64) -> f64 {
    ((v - lo) - (hi - v)) / (hi - lo)
}

/// A² of `x` against `dist`; NaN where `dist` gives a NaN, `x` has none.
pub(in crate::htest) fn known_stat(x: &[f64], dist: &dyn ContinuousCdf) -> f64 {
    a_squared(
        x.iter().copied(),
        |x| dist.cdf(x),
        |x| dist.sf(x),
        |x| dist.ln_cdf(x),
        |x| dist.ln_sf(x),
    )
}

/// A² of `x` against the distribution with these four functions.
///
/// With `m_i = (2i − 1)/(2n)` and `D(m, u) = m·ln(m/u) − m + u ≥ 0`, over the
/// sorted values, `A² = A²_min(n) + 2·Σ [D(m_i, F_i) + D(1 − m_i, S_i)]`. That
/// is the textbook `−n − (1/n)·Σ (2i − 1)·[ln F_i + ln S_(n+1−i)]` without its
/// difference of two numbers of size n. The sum is compensated: a plain one
/// loses 1e-14 relative at n = 200,000.
fn a_squared(
    x: impl ExactSizeIterator<Item = f64>,
    cdf: impl Fn(f64) -> f64,
    sf: impl Fn(f64) -> f64,
    ln_cdf: impl Fn(f64) -> f64,
    ln_sf: impl Fn(f64) -> f64,
) -> f64 {
    // `ln_u` only where u has lost digits or is 0.
    let dev = |m: f64, u: f64, ln_u: &dyn Fn() -> f64| {
        if math::positive_normal(u) {
            bd0_f64(m, u, m - u)
        } else {
            m * (math::log(m) - ln_u()) - m + u
        }
    };
    let n = x.len();
    let two_n = 2.0 * n as f64;
    let mut sum = Sum::empty();
    for (i, x) in math::sorted_total(x).into_iter().enumerate() {
        let below = (2.0 * i as f64 + 1.0) / two_n;
        let above = (2.0 * (n - 1 - i) as f64 + 1.0) / two_n;
        sum.update(dev(below, cdf(x), &|| ln_cdf(x)));
        sum.update(dev(above, sf(x), &|| ln_sf(x)));
    }
    least(n) + 2.0 * sum.finalize()
}

/// `A²_min(n) = −n − 2·Σ [m_i·ln m_i + (1 − m_i)·ln(1 − m_i)]`, the least value
/// of A², at `F_i = m_i`. From n = 28 by the Euler–Maclaurin formula:
/// `n·A²_min(n) = ln n/6 + (1 − ln 2)/6 − 2ζ'(−1) + Σ_(k≥2) c_k·n^(2−2k)`,
/// `c_k = 4·B_2k(½)·(2k − 3)!/(2k)!`. Three terms leave 1.2e-15 relative at 28.
fn least(n: usize) -> f64 {
    if let Some(&a) = ad_table::LEAST.get(n) {
        return a;
    }
    let n = n as f64;
    let r = 1.0 / (n * n);
    let c = 7.0 / 1440.0 - r * (31.0 / 40_320.0 - r * (127.0 / 322_560.0));
    (math::log(n) / 6.0 + (0.381_984_423_974_244_3 + r * c)) / n
}
