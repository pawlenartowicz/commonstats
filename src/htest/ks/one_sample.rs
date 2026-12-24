//! The Kolmogorov limit and the one-sample finite-n null distributions.
use crate::dd::{Dd, dd_add, dd_div, dd_mul, dd_neg, two_prod, two_sum};
use crate::error::StatError;
use crate::htest::gof::KsExact;
use crate::math::{self, pow2};
use crate::special::masses::binom_mass;
use alloc::vec::Vec;

/// `P(K > z)` of the Kolmogorov limit distribution. For `z ≥ 1` the
/// alternating series `2·Σ (−1)^(k−1)·e^(−2k²z²)`; below 1 the theta form
/// `1 − (√(2π)/z)·Σ e^(−(2k−1)²π²/(8z²))`, whose sum is below 0.73 there, so
/// the subtraction loses under 2 bits. 1 for `z ≤ 0`, NaN for NaN.
pub(in crate::htest) fn kolmogorov_limit_sf(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    if z <= 0.0 {
        return 1.0;
    }
    let mut sum = 0.0;
    if z >= 1.0 {
        let mut k = 1.0_f64;
        loop {
            let t = math::exp(-2.0 * k * k * z * z);
            sum += if k % 2.0 == 1.0 { t } else { -t };
            if t <= f64::EPSILON * sum {
                return 2.0 * sum;
            }
            k += 1.0;
        }
    }
    let c = core::f64::consts::PI * core::f64::consts::PI / (8.0 * z * z);
    let mut k = 1.0_f64;
    loop {
        let t = math::exp(-(2.0 * k - 1.0) * (2.0 * k - 1.0) * c);
        sum += t;
        if t <= f64::EPSILON * sum || sum == 0.0 {
            break;
        }
        k += 1.0;
    }
    1.0 - math::sqrt(2.0 * core::f64::consts::PI) / z * sum
}

/// `P(D⁺_n ≥ d)`, the one-sided one-sample KS tail, by the Birnbaum & Tingey
/// (1951) sum `d·Σ_j b(j; n, d + j/n)/(d + j/n)` over `d + j/n < 1`, with
/// `b(j; n, p)` the binomial mass in Loader's saddle-point form (no `ln C(n,
/// j)` cancellation). Every term is positive and the sum is compensated, so
/// the tail is never `1 − cdf`. 1 for `d ≤ 0`, 0 for `d ≥ 1`. Cost
/// O(n·(1 − d)) mass evaluations.
pub(in crate::htest) fn smirnov_sf(n: usize, d: f64) -> f64 {
    if d.is_nan() {
        return f64::NAN;
    }
    if d <= 0.0 {
        return 1.0;
    }
    if d >= 1.0 {
        return 0.0;
    }
    let nf = n as f64;
    let (mut sum, mut comp) = (0.0, 0.0);
    for j in 0..n {
        let (jf, rest) = (j as f64, (n - j) as f64);
        let q = dd_div((jf, 0.0), (nf, 0.0));
        let (p, lo) = two_sum(d, q.0);
        if p >= 1.0 {
            break;
        }
        // The mass moves by ln-slope (j − n·p)/(p(1 − p)), about −n·d/(1 − p), per unit of p, so
        // the rounding of p alone would cost up to n·d·ε relative; first order in the lost bits.
        let slope = jf / p - rest / (1.0 - p);
        let mass = binom_mass(jf, rest, p) * (1.0 + slope * (lo + q.1));
        let (s, e) = two_sum(sum, mass * (d / p));
        sum = s;
        comp += e;
    }
    sum + comp
}

/// `P(D_n ≥ d)`, the two-sided one-sample KS tail, with `w = n·d²`:
/// - `n·d ≤ ½`: 1; `d ≥ 1`: 0 (Ruben & Gambino 1982).
/// - `d ≥ ½`: `2·P(D⁺ ≥ d)`, exact, since `D⁺ ≥ d` and `D⁻ ≥ d` exclude each
///   other there (Miller 1956).
/// - `n·d ≤ 1`: `1 − n!/nⁿ·(2nd − 1)ⁿ` (Ruben & Gambino), the subtracted part
///   at most ½.
/// - `w ≥ 6`: `2·P(D⁺ ≥ d)` (Miller). Its excess over the exact tail,
///   `P(D⁺ ≥ d, D⁻ ≥ d)`, is under 2.3e-16 relative from `w = 6`.
/// - Otherwise, if `exact` asks for it (`Auto`: `k = ⌈n·d⌉ ≤ 100`),
///   [`durbin_sf`]; `Always` above `k = DURBIN_MAX_K` is a `DomainError`.
/// - Otherwise [`kolmogorov_approx_sf`].
pub(in crate::htest) fn kolmogorov_sf(n: usize, d: f64, exact: KsExact) -> Result<f64, StatError> {
    if d.is_nan() {
        return Ok(f64::NAN);
    }
    let nf = n as f64;
    let nd = nf * d;
    if nd <= 0.5 {
        return Ok(1.0);
    }
    if d >= 1.0 {
        return Ok(0.0);
    }
    if d >= 0.5 {
        return Ok(2.0 * smirnov_sf(n, d));
    }
    if nd <= 1.0 {
        let t = two_prod(2.0 * nf, d);
        let x = (t.0 - 1.0) + t.1;
        let mut c = 1.0;
        for i in 1..=n {
            c *= i as f64 / nf * x;
        }
        return Ok(1.0 - c);
    }
    if nd * d >= 6.0 {
        return Ok(2.0 * smirnov_sf(n, d));
    }
    let use_exact = match exact {
        KsExact::Always => true,
        KsExact::Never => false,
        KsExact::Auto => math::ceil(nd) <= 100.0,
    };
    if !use_exact {
        return Ok(kolmogorov_approx_sf(n, d));
    }
    if math::ceil(nd) > DURBIN_MAX_K {
        return Err(StatError::DomainError(
            "KsExact::Always: Durbin's matrix would pass about 1000 × 1000; use Auto or Never",
        ));
    }
    Ok(durbin_sf(n, d))
}

/// The largest `k = ⌈n·d⌉` that `KsExact::Always` takes to Durbin's matrix:
/// `m = 2k − 1 = 999`, at most three live matrices of `16·m²` bytes (48 MB).
const DURBIN_MAX_K: f64 = 500.0;

/// `P(D_n ≥ d)` for `n·d > 1`, `d < ½` without Durbin's matrix, `w = n·d²`.
/// From `w = PG_BELOW`: the exact one-sided pair `2·P(D⁺ ≥ d)` plus the
/// `l ≥ 2` terms of the large-z form of the Pelz & Good (1976) expansion
/// through `n^{−3/2}` (the series in `e^{−2l²w}` that their K₀…K₃ become
/// under Poisson summation; `l = 1` is what the exact pair replaces). Below,
/// `1 − ` the Pelz–Good series itself.
fn kolmogorov_approx_sf(n: usize, d: f64) -> f64 {
    let nf = n as f64;
    let w = nf * d * d;
    if w < PG_BELOW {
        return 1.0 - pelz_good_cdf(nf, d);
    }
    let (z, s) = (math::sqrt(w), 1.0 / math::sqrt(nf));
    let pair = 2.0 * smirnov_sf(n, d);
    let mut tail = 0.0;
    let mut l = 2.0_f64;
    loop {
        let l2 = l * l;
        let e = math::exp(-2.0 * l2 * w);
        let a1 = -2.0 * l2 * z / 3.0;
        let a2 =
            -(16.0 * l2 * l2 * w * w - 8.0 * l2 * l2 * w - 20.0 * l2 * w + 2.0 * l2 - 1.0) / 36.0;
        let a3 = l2
            * z
            * (240.0 * l2 * l2 * w * w - 40.0 * l2 * l2 * w - 476.0 * l2 * w + 30.0 * l2 + 87.0)
            / 810.0;
        let b2 = (4.0 * l2 * w - 1.0) / 36.0;
        let b3 = -l2 * z * (4.0 * l2 * w - 3.0) / 54.0;
        let alt = 1.0 + s * (a1 + s * (a2 + s * a3));
        let sign = if l % 2.0 == 0.0 { -2.0 } else { 2.0 };
        let t = e * (sign * alt - 2.0 * s * s * (b2 + s * b3));
        tail += t;
        // |t| is below 200·l⁶·e for any n ≥ 1 and w < 6.
        if 200.0 * l2 * l2 * l2 * e <= 1e-17 * pair {
            break;
        }
        l += 1.0;
    }
    pair + tail
}

/// Below this `w = n·d²` the approximate tail is `1 −` the Pelz–Good series:
/// measured n = 10 to 1e5, it is 2 to 3 times closer at `w ≤ 0.5`, and the
/// large-z form 5 to 30 times closer from `w = 0.6`.
const PG_BELOW: f64 = 0.55;

/// Durbin's (1968) matrix for `P(D_n < d)` with `n·d > ½`, in double-double:
/// `(k, m, H)` with `k = ⌈n·d⌉`, `h = k − n·d` in [0, 1), `m = 2k − 1` and the
/// m×m row-major `H`: `1/(i − j + 1)!` for `j ≤ i + 1`, else 0, except the
/// first column `(1 − h^{i+1})/(i + 1)!`, the last row `(1 − h^{m−j})/(m −
/// j)!` and the corner `(1 − 2hᵐ + max(0, 2h − 1)ᵐ)/m!`. Then `P(D_n < d) =
/// n!/nⁿ·(Hⁿ)[k−1][k−1]`. `n·d` is taken exactly, so `h` keeps all its digits.
fn durbin_h(n: usize, d: f64) -> (usize, usize, Vec<Dd>) {
    let nd = two_prod(n as f64, d);
    let mut kf = math::ceil(nd.0);
    if kf == nd.0 && nd.1 > 0.0 {
        kf += 1.0;
    }
    let h = two_sum(kf - nd.0, -nd.1);
    let (k, one) = (kf as usize, (1.0, 0.0));
    let m = 2 * k - 1;
    let mut fac = alloc::vec![one; m + 1];
    let mut hp = alloc::vec![one; m + 1];
    for j in 1..=m {
        fac[j] = dd_div(fac[j - 1], (j as f64, 0.0));
        hp[j] = dd_mul(hp[j - 1], h);
    }
    let one_minus = |v: Dd| dd_add(one, dd_neg(v));
    let mut hm = alloc::vec![(0.0, 0.0); m * m];
    for i in 0..m {
        for j in 0..=(i + 1).min(m - 1) {
            hm[i * m + j] = fac[i + 1 - j];
        }
    }
    for i in 0..m {
        hm[i * m] = dd_mul(one_minus(hp[i + 1]), fac[i + 1]);
        hm[(m - 1) * m + i] = dd_mul(one_minus(hp[m - i]), fac[m - i]);
    }
    let two_h_1 = dd_add(dd_mul((2.0, 0.0), h), (-1.0, 0.0));
    let mut tail = (0.0, 0.0);
    if two_h_1.0 > 0.0 {
        tail = one;
        for _ in 0..m {
            tail = dd_mul(tail, two_h_1);
        }
    }
    let corner = dd_add(one_minus(dd_mul((2.0, 0.0), hp[m])), tail);
    hm[(m - 1) * m] = dd_mul(corner, fac[m]);
    (k, m, hm)
}

/// Rows of `m` double-doubles times `2^ex`. `above` and `below` bound how far
/// from the diagonal a square matrix has nonzero entries.
#[derive(Clone)]
struct Rows {
    v: Vec<Dd>,
    ex: i64,
    above: usize,
    below: usize,
}

impl Rows {
    /// The m×m matrix `v·2^ex` without the entries below 2⁻¹⁰⁰ of the largest.
    /// An entry at distance t under the diagonal of H is about 1/t!, so H keeps
    /// about 30 diagonals at any m and its powers a band that widens slowly. On
    /// 636 points with n from 2 to 30 000 no bit of the tail depends on it.
    fn banded(mut v: Vec<Dd>, ex: i64, m: usize) -> Rows {
        let least = v.iter().fold(0.0, |t: f64, x| t.max(x.0)) * const { pow2(-100) };
        let (mut above, mut below) = (0, 0);
        for (i, row) in v.chunks_exact_mut(m).enumerate() {
            for (j, x) in row.iter_mut().enumerate() {
                if x.0 < least {
                    *x = (0.0, 0.0);
                } else {
                    above = above.max(j.saturating_sub(i));
                    below = below.max(i.saturating_sub(j));
                }
            }
        }
        Rows {
            v,
            ex,
            above,
            below,
        }
    }

    /// `self·b` for a matrix `b`, each entry summed in the Dot2 style (Ogita,
    /// Rump & Oishi 2005): `two_prod` and `two_sum` on the high parts, the rest
    /// into one error term. The exponent takes up `2^{256}` when an entry
    /// passes it; the entries never shrink, as H has ones on its inner diagonal.
    fn times(&self, b: &Rows, m: usize) -> (Vec<Dd>, i64) {
        const BIG: f64 = pow2(256);
        let mut c = alloc::vec![(0.0, 0.0); self.v.len()];
        for (row, arow) in c.chunks_exact_mut(m).zip(self.v.chunks_exact(m)) {
            for (l, (&ail, brow)) in arow.iter().zip(b.v.chunks_exact(m)).enumerate() {
                if ail.0 == 0.0 {
                    continue;
                }
                let band = l.saturating_sub(b.below)..(l + b.above + 1).min(m);
                for (cj, &bj) in row[band.clone()].iter_mut().zip(&brow[band]) {
                    let (p, e) = two_prod(ail.0, bj.0);
                    let (hi, q) = two_sum(cj.0, p);
                    *cj = (hi, cj.1 + (e + q + (ail.0 * bj.1 + ail.1 * bj.0)));
                }
            }
            for cj in row.iter_mut() {
                *cj = two_sum(cj.0, cj.1);
            }
        }
        let mut ex = self.ex + b.ex;
        if c.iter().any(|v| v.0 > BIG) {
            for v in &mut c {
                *v = (v.0 / BIG, v.1 / BIG);
            }
            ex += 256;
        }
        (c, ex)
    }
}

/// `P(D_n ≥ d)` from Durbin's matrix in double-double. Only the middle entry of
/// Hⁿ is needed, so with `e` the middle unit vector and `a = ⌊n/2⌋` it is
/// `(e·H^a)·(H^{n−a}·e)`. H is symmetric about its other diagonal, so the column
/// `H^j·e` is the row `e·H^j` reversed, and rows are enough. The row takes H^a
/// as vector times matrix, with H squared first (Marsaglia, Tsang & Wang 2003)
/// while the steps left outnumber twice the band's width. Then `n!/nⁿ` as
/// factors `i(n + 1 − i)/n²`, taken up by `2^{256}` as it shrinks, and
/// `1 − cdf` in double-double. `m = 2⌈n·d⌉ − 1`.
fn durbin_sf(n: usize, d: f64) -> f64 {
    let (k, m, h) = durbin_h(n, d);
    let mut base = Rows::banded(h, 0, m);
    let first = (n % 2 == 1).then(|| base.clone());
    let mut row = Rows {
        v: alloc::vec![(0.0, 0.0); m],
        ex: 0,
        above: 0,
        below: 0,
    };
    row.v[k - 1] = (1.0, 0.0);
    let mut left = n / 2;
    while left > 2 * m.min(base.above + base.below + 1) {
        if left & 1 == 1 {
            (row.v, row.ex) = row.times(&base, m);
        }
        left >>= 1;
        let (v, ex) = base.times(&base, m);
        base = Rows::banded(v, ex, m);
    }
    for _ in 0..left {
        (row.v, row.ex) = row.times(&base, m);
    }
    let (col, col_ex) = match &first {
        Some(h) => row.times(h, m),
        None => (row.v.clone(), row.ex),
    };
    let mut ex = row.ex + col_ex;
    let mut c = (0.0, 0.0);
    for (&x, &y) in row.v.iter().zip(col.iter().rev()) {
        c = dd_add(c, dd_mul(x, y));
    }
    const BIG: f64 = pow2(256);
    let nf = n as f64;
    for i in 1..=n.div_ceil(2) {
        let (i, j) = (i as f64, (n + 1 - i) as f64);
        // The middle factor of an odd n has no partner.
        let f = if i == j {
            dd_div((i, 0.0), (nf, 0.0))
        } else {
            dd_div(two_prod(i, j), two_prod(nf, nf))
        };
        c = dd_mul(c, f);
        if c.0 < 1.0 / BIG {
            c = (c.0 * BIG, c.1 * BIG);
            ex -= 256;
        }
    }
    // The cdf is at most 1, so `ex` is below 1024 here unless the cdf is 0.
    let ex = ex.clamp(-2200, 1100) as i32;
    let sf = dd_add(
        (1.0, 0.0),
        dd_neg((libm::scalbn(c.0, ex), libm::scalbn(c.1, ex))),
    );
    sf.0 + sf.1
}

/// The Pelz & Good (1976) series for `P(D_n < d)`: `K₀(z) + K₁(z)/√n +
/// K₂(z)/n + K₃(z)/n^{3/2}` at `z = √n·d`, each `K` in its theta-function form
/// (sums of `e^{−(k−½)²π²/(2z²)}` and `e^{−k²π²/(2z²)}`), as Simard &
/// L'Ecuyer (2011) give it. 0 where `z` is so small that every term
/// underflows.
fn pelz_good_cdf(n: f64, d: f64) -> f64 {
    use core::f64::consts::PI;
    let z = math::sqrt(n) * d;
    let (z2, pi2) = (z * z, PI * PI);
    if pi2 / (8.0 * z2) > 708.0 {
        return 0.0;
    }
    let (z4, z6) = (z2 * z2, z2 * z2 * z2);
    let pi4 = pi2 * pi2;
    let pi6 = pi4 * pi2;
    let kmax = math::ceil(16.0 * z / PI) as usize + 1;
    let mut k = [0.0f64; 4];
    for j in 1..=kmax {
        // m²π²/(8z²) with m = 2j − 1 is (j − ½)²π²/(2z²).
        let m2 = ((2 * j - 1) * (2 * j - 1)) as f64;
        let t = math::exp(-m2 * pi2 / (8.0 * z2));
        k[0] += t;
        k[1] += (pi2 / 4.0 * m2 - z2) * t;
        k[2] += (6.0 * z6
            + 2.0 * z4
            + (2.0 * z4 - 5.0 * z2) * pi2 / 4.0 * m2
            + pi4 * (1.0 - 2.0 * z2) / 16.0 * m2 * m2)
            * t;
        k[3] += (-30.0 * z6 - 90.0 * z4 * z4
            + pi2 * (135.0 * z4 - 96.0 * z6) / 4.0 * m2
            + pi4 * (212.0 * z4 - 60.0 * z2) / 16.0 * m2 * m2
            + pi6 * (5.0 - 30.0 * z2) / 64.0 * m2 * m2 * m2)
            * t;
    }
    let (mut e2, mut e3) = (0.0, 0.0);
    for j in 1..=kmax {
        let j2 = (j * j) as f64;
        let t = j2 * math::exp(-j2 * pi2 / (2.0 * z2));
        e2 += t;
        e3 += (3.0 * z2 - pi2 * j2) * t;
    }
    let s2pi = math::sqrt(2.0 * PI);
    let k0 = s2pi / z * k[0];
    let k1 = s2pi / (6.0 * z4) * k[1];
    let k2 = s2pi / (72.0 * z6 * z) * k[2] - pi2 * s2pi / (36.0 * z2 * z) * e2;
    let k3 = s2pi / (6480.0 * z4 * z6) * k[3] + pi2 * s2pi / (216.0 * z6) * e3;
    let sn = math::sqrt(n);
    k0 + k1 / sn + k2 / n + k3 / (n * sn)
}

#[cfg(test)]
mod tests {
    use super::*;

    // The values themselves are checked against the reference values
    // (`tests/accuracy.rs`).
    #[test]
    fn kolmogorov_limit_edges() {
        assert_eq!(kolmogorov_limit_sf(0.0), 1.0);
        assert!(kolmogorov_limit_sf(f64::NAN).is_nan());
    }

    // At d with all 53 bits set, `d + j/n` rounds, and the binomial mass
    // moves by about n·d·ε per unit of relative error in p (1.6e-14 at
    // n = 1e4, 5.2e-14 at n = 1e5 before the first-order term). Truth:
    // the Birnbaum–Tingey sum in mpmath at 40 digits.
    #[test]
    fn smirnov_keeps_digits_at_large_n() {
        for (n, d, want) in [
            (10_000, 0.024_494_897_427_831_78, 6.036_617_946_331_229e-6),
            (30_000, 0.014_142_135_623_730_95, 6.083_848_091_217_905e-6),
            (100_000, 0.007_745_966_692_414_834, 6.111_750_004_957_615e-6),
            (100_000, 0.004_123_105_625_617_66, 0.033_281_485_168_150_52),
        ] {
            let got = smirnov_sf(n, d);
            assert!(
                ((got - want) / want).abs() <= 1e-15,
                "n = {n}: {got:e} vs {want:e}"
            );
        }
    }
}
