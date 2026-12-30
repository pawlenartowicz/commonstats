//! The null distribution of A² against a known distribution, for a sample of n
//! values. Its limit for large n is in `limit.rs`; `ad_table` has the pieces of
//! n < 28, the difference to the limit for n ≥ 28, and the far tail.

use super::ad_table::{BLOCK, FAR, HI, LO, NEAR, ROW, SEG, SMALL, Z};
use super::limit::{body, tail_scale};
use super::{ad_limit_table::PIECES, least, series, unit};
use crate::math;
use crate::special::elementary::stirling_del;

/// The coefficients of a row of `ROW`.
fn row(r: usize) -> (&'static [f64], &'static [f32]) {
    let (hi, lo, in_hi, len) = ROW[r];
    (
        &HI[usize::from(hi)..][..usize::from(in_hi)],
        &LO[usize::from(lo)..][..usize::from(len - in_hi)],
    )
}

/// A block `(first row, number of rows)`: the rows are Chebyshev series in `x`,
/// their values the coefficients of a series in `y`.
fn block(x: f64, y: f64, (first, rows): (u16, u8)) -> f64 {
    // `T_i(x)`. `add_block` in `scripts/gen_ad_table.py` refuses more than 24
    // coefficients or 16 rows, the sizes here: change them together.
    let mut cheb = [1.0; 24];
    cheb[1] = x;
    for i in 2..cheb.len() {
        cheb[i] = 2.0 * x * cheb[i - 1] - cheb[i - 2];
    }
    let mut at = [0.0; 16];
    let at = &mut at[..usize::from(rows)];
    for (r, v) in (usize::from(first)..).zip(at.iter_mut()) {
        let (hi, lo) = row(r);
        // Smallest terms first.
        let s = lo.iter().zip(&cheb[hi.len()..]).rev();
        let s = s.fold(0.0, |s, (&c, t)| s + f64::from(c) * t);
        *v = hi.iter().zip(&cheb).rev().fold(s, |s, (c, t)| s + c * t);
    }
    series(y, at, &[])
}

/// `C_n = 2·e^(−n)·nⁿ/n!`: `P(A²_n ≥ a)` falls as `C_n·e^(−a)` for `a ≫ n ≥ 2`.
fn tail_const(n: usize) -> f64 {
    let nf = n as f64;
    if n < 8 {
        // Stirling's δ is fitted from 8 up.
        let product = (1..=n).fold(2.0, |c, i| c * (nf / i as f64));
        product * math::exp(-nf)
    } else {
        math::sqrt(2.0 * core::f64::consts::FRAC_1_PI / nf) * math::exp(-stirling_del(nf))
    }
}

/// `P(A²_n ≥ a)` for `2 ≤ n < 28` and `a > A²_min(n)`, from the pieces of n.
fn few_sf(n: usize, a: f64) -> f64 {
    let (first, len) = SMALL[n];
    let per_n = a / n as f64;
    let pieces = &SEG[usize::from(first)..][..usize::from(len)];
    for &(lo, hi, kind, r) in pieces {
        let v = if kind == 3 { per_n } else { a };
        if v <= hi {
            let (c, d) = row(usize::from(r));
            let at = |x| series(x, c, d);
            return match kind {
                0 => at(unit(v, lo, hi)),
                1 => at(unit(v, lo, hi)) * math::exp(-a) / math::sqrt(a),
                // √ takes up the weak singularity of p at `lo`.
                2 => at(2.0 * math::sqrt((v - lo) / (hi - lo)) - 1.0) * math::exp(-a),
                _ => at(unit(v, lo, hi)) * tail_const(n) * math::exp(-a),
            };
        }
    }
    tail_const(n) * math::exp(-a)
}

/// `P(A²_n ≥ a)`, the p-value of A² = `a` for `n ≥ 1` values from the
/// hypothesised distribution; NaN for a NaN `a`.
pub(in crate::htest) fn ad_sf(n: usize, a: f64) -> f64 {
    if a.is_nan() {
        return a;
    }
    if n == 1 {
        // 1 − √(1 − x), from A² = −1 − ln(u·(1 − u)).
        let x = 4.0 * math::exp(-1.0 - a);
        return if x >= 1.0 {
            1.0
        } else {
            x / (1.0 + math::sqrt(1.0 - x))
        };
    }
    if a <= least(n) {
        return 1.0;
    }
    let (nf, per_n) = (n as f64, a / n as f64);
    let p = if n < 8 || (n < 28 && a < 20.0) {
        few_sf(n, a)
    } else if a <= 0.03 {
        1.0
    } else if a < 20.0 {
        let (limit, piece, x, factor) = body(a);
        let z = 1.0 / nf;
        // The lower end of the last range is 0, so the count is an index.
        let k = Z.iter().filter(|r| z < r.0).count();
        let y = unit(z, Z[k].0, Z[k].1);
        limit + z * factor * block(x, y, BLOCK[k * PIECES.len() + piece])
    } else if per_n <= 2.5 {
        tail_scale(a) * block(40.0 / a - 1.0, 0.8 * per_n - 1.0, NEAR)
    } else {
        let f = match FAR.iter().find(|r| per_n <= r.1) {
            Some(&(lo, hi, first, rows)) => {
                block(unit(per_n, lo, hi), 16.0 / nf - 1.0, (first, rows))
            }
            None => 1.0,
        };
        f * tail_const(n) * math::exp(-a)
    };
    // Rounding can pass 1.
    p.min(1.0)
}
