//! Double-double arithmetic: a value as an unevaluated sum `hi + lo` of two f64 (Dekker 1971), with
//! the error-free sum and product it rests on.
#![cfg_attr(not(feature = "dist"), allow(dead_code))]

use crate::math::{self, MAX_EXACT_INT, count_f64, pow2};

/// A double-double `hi + lo`.
pub(crate) type Dd = (f64, f64);

/// Error-free sum `x + y = s + e` (Knuth's TwoSum).
pub(crate) fn two_sum(x: f64, y: f64) -> (f64, f64) {
    let s = x + y;
    let bb = s - x;
    (s, (x - (s - bb)) + (y - bb))
}

/// 2⁹⁹⁵: for factors below it the split in `two_prod` cannot overflow.
pub(crate) const TWO_PROD_MAX: f64 = pow2(995);

/// Error-free product `x·y = h + l` (Dekker 1971, Veltkamp split), valid while
/// `|x|, |y| < 2⁹⁹⁵` (no overflow in the split).
pub(crate) const fn two_prod(x: f64, y: f64) -> (f64, f64) {
    const fn split(v: f64) -> (f64, f64) {
        let c = 134_217_729.0 * v; // 2²⁷ + 1
        let hi = c - (c - v);
        (hi, v - hi)
    }
    let h = x * y;
    let ((xh, xl), (yh, yl)) = (split(x), split(y));
    (h, ((xh * yh - h) + xh * yl + xl * yh) + xl * yl)
}

/// `k ≥ 0` as an exact double-double; the low part is 0 up to 2⁵³.
pub(crate) fn dd_int(k: i64) -> Dd {
    let hi = k as f64;
    if k <= MAX_EXACT_INT {
        return (hi, 0.0);
    }
    // i128: `hi` can be 2⁶³, one above `i64::MAX`.
    (hi, (k as i128 - hi as i128) as f64)
}

/// `k` as a double-double, exact up to 2¹⁰⁶ and to 2⁻¹⁰⁶ relative above.
pub(crate) fn dd_i128(k: i128) -> Dd {
    let hi = k as f64;
    (hi, (k - hi as i128) as f64)
}

/// `x + y` as a double-double for `|x| ≥ |y|` (Dekker's Fast2Sum).
pub(crate) fn quick_two_sum(x: f64, y: f64) -> Dd {
    let s = x + y;
    (s, y - (s - x))
}

/// Double-double `a + b`, to ≈ ε² of the larger operand (the "sloppy"
/// addition of Hida, Li & Bailey's QD library).
pub(crate) fn dd_add(a: Dd, b: Dd) -> Dd {
    let (s, e) = two_sum(a.0, b.0);
    quick_two_sum(s, e + (a.1 + b.1))
}

/// Double-double `−a`.
pub(crate) fn dd_neg(a: Dd) -> Dd {
    (-a.0, -a.1)
}

/// Double-double `a·b`, to ≈ ε² relative.
pub(crate) fn dd_mul(a: Dd, b: Dd) -> Dd {
    let (p, e) = two_prod(a.0, b.0);
    quick_two_sum(p, e + (a.0 * b.1 + a.1 * b.0))
}

/// Double-double `a/b`, to ≈ ε² relative: one correction step on the f64
/// quotient `q`, whose residual `a − q·b` is exact in its leading part
/// (`q·b` is within a factor 2 of `a`, Sterbenz).
pub(crate) fn dd_div(a: Dd, b: Dd) -> Dd {
    let q = a.0 / b.0;
    let (p, e) = two_prod(q, b.0);
    let r = ((a.0 - p) - e) + (a.1 - q * b.1);
    quick_two_sum(q, r / b.0)
}

/// Double-double `√a` for `a.0 > 0`, to ≈ ε² relative: one Newton step on
/// the f64 root `s`, whose residual `a − s²` is exact in its leading part.
pub(crate) fn dd_sqrt(a: Dd) -> Dd {
    let s = math::sqrt(a.0);
    let (p, e) = two_prod(s, s);
    quick_two_sum(s, (((a.0 - p) - e) + a.1) / (2.0 * s))
}

/// `exp(hi + lo)` for a double-double, as `exp(hi)·(1 + lo)`, to ≈ ε²
/// relative when `exp(hi)` is normal. Written `e + e·lo`, not `e·(1 + lo)`:
/// past `|hi| = 2⁵³` `lo` can exceed 1 while `e` is 0 or ∞, and the form
/// keeps 0 positive (`e·(1 + lo)` would give −0). An infinite `e` is returned
/// as is (`e·lo` would add −∞).
pub(crate) fn exp_dd(v: Dd) -> f64 {
    let e = math::exp(v.0);
    if e.is_finite() { e + e * v.1 } else { e }
}

/// `ln 2 = LN2_HI + LN2_LO` to 1.2e-26, `LN2_HI` with 21 trailing zero bits (fdlibm, `e_log.c`).
pub(crate) const LN2_HI: f64 = f64::from_bits(0x3FE6_2E42_FEE0_0000);

/// See `LN2_HI`.
pub(crate) const LN2_LO: f64 = f64::from_bits(0x3DEA_39EF_3579_3C76);

/// `(f, k)` with `x = f·2^k` and `f` in [1/√2, √2) for a finite `x > 0`.
fn frexp_near_1(x: f64) -> (f64, i32) {
    let (f, k) = libm::frexp(x);
    if f < core::f64::consts::FRAC_1_SQRT_2 {
        (f * 2.0, k - 1)
    } else {
        (f, k)
    }
}

/// `ln q` for a double-double `q` whose `hi` is positive and finite, to
/// ≈ 1e-21 relative. `q = 2^k·f`, `f ∈ [√½, √2)` (fdlibm's split, with its
/// `ln 2 = LN2_HI + LN2_LO` to 1.2e-26 and `k·LN2_HI` exact), and `ln f =
/// 2·atanh(w) = 2w·Σ_{j≥0} w^{2j}/(2j+1)`, `w = (f − 1)/(f + 1)`, `|w| ≤
/// 0.172`: the first three terms in double-double, the rest (weight
/// `w⁶/7 ≤ 4e-6` of the sum) in f64.
pub(crate) fn ln_dd(q: Dd) -> Dd {
    // 1/3 and 1/5 as double-doubles (mpmath).
    const THIRD: Dd = (0.333_333_333_333_333_3, 1.850_371_707_708_594e-17);
    const FIFTH: Dd = (0.2, -1.110_223_024_625_156_6e-17);
    let (f, k) = frexp_near_1(q.0);
    let lo = libm::ldexp(q.1, -k);
    // f − 1 is exact (Sterbenz).
    let num = dd_add((f - 1.0, 0.0), (lo, 0.0));
    let den = dd_add(two_sum(f, 1.0), (lo, 0.0));
    let w = dd_div(num, den);
    let w2 = dd_mul(w, w);
    // Σ_{j≥3} w^{2j−6}/(2j+1) to j = 15: w2^13 < 1e-19.
    let mut t = 0.0;
    for j in (3..=15).rev() {
        t = t * w2.0 + 1.0 / (2 * j + 1) as f64;
    }
    let p = dd_add(FIFTH, dd_mul(w2, (t, 0.0)));
    let p = dd_add(THIRD, dd_mul(w2, p));
    let p = dd_add((1.0, 0.0), dd_mul(w2, p));
    let ln_f = dd_mul((2.0 * w.0, 2.0 * w.1), p);
    let k = k as f64;
    dd_add((k * LN2_HI, k * LN2_LO), ln_f)
}

/// `ln x − c` for a finite `x > 0`, to ≈ 1e-32 absolute, where `ln_dd` leaves 1e-22: the series of
/// `ln_dd` with every term in double-double, and `c` subtracted from the exact `k·LN2_HI`, so the
/// digits stay where `ln x` and `c` cancel. Several times the cost of `ln_dd`.
pub(crate) fn ln_minus_dd(x: f64, c: f64) -> Dd {
    // ln 2 − LN2_HI − LN2_LO (mpmath).
    const LN2_LO2: f64 = 1.161_222_722_936_253_2e-26;
    let (f, k) = frexp_near_1(x);
    let w = dd_div((f - 1.0, 0.0), two_sum(f, 1.0));
    let w2 = dd_mul(w, w);
    // w2^21 < 1e-32.
    let mut t = (0.0, 0.0);
    for j in (0..=20).rev() {
        let coef = dd_div((1.0, 0.0), ((2 * j + 1) as f64, 0.0));
        t = dd_add(coef, dd_mul(w2, t));
    }
    let ln_f = dd_mul((2.0 * w.0, 2.0 * w.1), t);
    let k = k as f64;
    let rest = dd_add(dd_mul((k, 0.0), (LN2_LO, LN2_LO2)), ln_f);
    dd_add(two_sum(k * LN2_HI, -c), rest)
}

/// Double-double `l·c` for `|l.0| ≤ 745` and finite `c > 0`. From `c = 1e290`
/// (a `NegBinomial` size) `two_prod`'s split of `c` would overflow, from ≈
/// 1.34e300, into NaN: there the factors are `c·2⁻⁶⁰⁰` and `l·2⁶⁰⁰`, both
/// exact, and a product past the f64 range is its f64 `−∞` (or `+∞`).
pub(crate) fn mul_large(l: Dd, c: f64) -> Dd {
    if c < 1e290 {
        return dd_mul(l, (c, 0.0));
    }
    const SCALE: f64 = pow2(600);
    let p = dd_mul((l.0 * SCALE, l.1 * SCALE), (c / SCALE, 0.0));
    if p.0.is_finite() && p.1.is_finite() {
        p
    } else {
        (l.0 * c, 0.0)
    }
}

/// `n·t` as a double-double for a probability `t` and any finite `n > 0`.
pub(crate) fn dd_scale(n: Dd, t: f64) -> Dd {
    dd_add(mul_large((t, 0.0), n.0), (n.1 * t, 0.0))
}

/// `(v, r)` with `(x + xl)^k = v·(1 + r)`, for `k ≤ top ≤ DIRECT_MAX`, `x ≥
/// 2⁻¹⁰⁰`, `|xl| ≤ ε·x` and a normal `x^top`, by squaring. An error in
/// `x^{2^j}` enters `⌊k/2^j⌋` times, so the largest ones, of `x`, `x²` and
/// `x⁴`, are carried in `r` to first order; `v` keeps at most `k/4 + 7`
/// roundings of ε/2. The loop runs to `top`, so a caller that passes the same
/// `top` for every `k` has no branch that depends on `k`.
#[inline(always)]
pub(crate) fn pow_carry(x: f64, xl: f64, k: usize, top: usize) -> (f64, f64) {
    let (x2, e2) = two_prod(x, x);
    let (_, e4) = two_prod(x2, x2);
    let i = 1.0 / x;
    let i2 = i * i;
    let f = |j: usize| count_f64((k >> j) as i64);
    let r = f(0) * (xl * i) + f(1) * (e2 * i2) + f(2) * (e4 * (i2 * i2));
    let mut v = [1.0, x, x2, x * x2][k & 3];
    let (mut b, mut j) = (x2, 2);
    while top >> j > 0 {
        b *= b;
        v *= [1.0, b][(k >> j) & 1];
        j += 1;
    }
    (v, r)
}

/// ln x = hi + lo for x > 0 (subnormals included), with hi = k·ln2_hi exact
/// (`LN2_HI` has 21 trailing zero bits, |k| ≤ 1075) and lo = k·ln2_lo + ln m,
/// x = m·2^k, m ∈ [√½, √2), so |lo| < 0.35 carries the only rounding.
pub(crate) fn ln_split(x: f64) -> (f64, f64) {
    let (m, k) = frexp_near_1(x);
    let k = k as f64;
    (k * LN2_HI, k * LN2_LO + math::log(m))
}

#[cfg(test)]
mod tests {
    use super::exp_dd;

    #[test]
    fn exp_dd_edges() {
        let underflow = exp_dd((-745.2, 1e-14));
        assert!(
            underflow == 0.0 && underflow.is_sign_positive(),
            "{underflow:e}"
        );
        assert_eq!(exp_dd((710.0, 1.0)), f64::INFINITY);
        assert_eq!(exp_dd((1.0, 0.0)), crate::math::exp(1.0));
    }
}
