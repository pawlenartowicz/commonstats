//! Elementary float functions behind every build. With feature `std` and
//! without `bit-parity` they call `std`'s `f64` methods (the host's math
//! library, faster). Otherwise they call `libm`, which gives the same bits on
//! every target. `log1p` is not here: `libm`'s is also the faster one, so call
//! sites use `libm::log1p` in every build.

use alloc::vec::Vec;

macro_rules! route {
    ($($name:ident($($arg:ident),*) => $method:ident;)*) => {$(
        #[inline]
        // Some (`sinh`, `cosh`) are only called from `dist`.
        #[cfg_attr(not(feature = "dist"), allow(dead_code))]
        pub(crate) fn $name(x: f64 $(, $arg: f64)*) -> f64 {
            #[cfg(all(feature = "std", not(feature = "bit-parity")))]
            {
                x.$method($($arg),*)
            }
            #[cfg(not(all(feature = "std", not(feature = "bit-parity"))))]
            {
                libm::$name(x $(, $arg)*)
            }
        }
    )*};
}

route! {
    log() => ln;
    log2() => log2;
    exp() => exp;
    expm1() => exp_m1;
    pow(y) => powf;
    sqrt() => sqrt;
    fabs() => abs;
    floor() => floor;
    round() => round;
    ceil() => ceil;
    trunc() => trunc;
    copysign(y) => copysign;
    fma(y, z) => mul_add;
    asin() => asin;
    atan() => atan;
    sinh() => sinh;
    cosh() => cosh;
    tanh() => tanh;
    atanh() => atanh;
}

/// `2^e` for a normal exponent `e`.
pub(crate) const fn pow2(e: i32) -> f64 {
    f64::from_bits(((1023 + e) as u64) << 52)
}

/// The `k` with `x · 2^-k` in [1, 2) for `x > 0`; 0 for 0 or a non-finite value.
pub(crate) fn pow2_exp(x: f64) -> i32 {
    if x == 0.0 || !x.is_finite() {
        0
    } else {
        libm::ilogb(x)
    }
}

/// `x · 2^-k` for every `x`; exact unless a result is subnormal.
pub(crate) fn scaled(xs: &[f64], k: i32) -> Vec<f64> {
    xs.iter().map(|&x| libm::scalbn(x, -k)).collect()
}

/// Whether `v` is finite and at least `f64::MIN_POSITIVE`: not NaN, 0, negative or subnormal.
/// The constructors of `dist` ask it of a scale, shape, rate or df, as the reciprocal of a
/// subnormal overflows.
#[expect(
    clippy::manual_range_contains,
    reason = "with `Range::contains` the compiler does not inline the constructors into other crates"
)]
#[inline]
pub(crate) fn positive_normal(v: f64) -> bool {
    v >= f64::MIN_POSITIVE && v < f64::INFINITY
}

/// 2⁶⁴, the factor that lifts a subnormal value into the normal range (2⁵² is the least that does).
pub(crate) const TWO_64: f64 = pow2(64);

/// 1.5·2⁵², which carries an integer below 2⁵¹ in size through the low mantissa bits: `v + ROUND_INT`
/// holds `v` rounded to one there, and an integer added to the bits of `ROUND_INT` comes out as an
/// f64 when `ROUND_INT` is subtracted. x86's `cvtsi2sd` would wait for the last value of its register.
pub(crate) const ROUND_INT: f64 = 6_755_399_441_055_744.0;

/// `ln(a/b)` for `a, b > 0`: one log where the quotient is a normal f64, else the difference of
/// two. There `|ln(a/b)| > 708`, and two logs of at most 745 each cancel to a few ε relative
/// (`Uniform(0, 1000).ln_cdf(5e-324)` ≈ −751.3).
pub(crate) fn ln_ratio(a: f64, b: f64) -> f64 {
    let r = a / b;
    if positive_normal(r) {
        log(r)
    } else {
        log(a) - log(b)
    }
}

/// `ln(a·b)` for `a, b > 0`, formed as `ln_ratio`.
#[cfg_attr(not(feature = "dist"), allow(dead_code))]
pub(crate) fn ln_product(a: f64, b: f64) -> f64 {
    let p = a * b;
    if positive_normal(p) {
        log(p)
    } else {
        log(a) + log(b)
    }
}

/// `(a/(a + b), b/(a + b))` for `a, b ≥ 0`. Where `a + b` overflows both are at least 2⁹⁷⁰, so
/// halving them is exact.
#[inline]
pub(crate) fn shares(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    if s.is_finite() {
        (a / s, b / s)
    } else {
        let (a, b) = (0.5 * a, 0.5 * b);
        (a / (a + b), b / (a + b))
    }
}

/// `loc + scale·z`, from halved terms where `scale·z` or the sum overflows.
#[cfg_attr(not(feature = "dist"), allow(dead_code))]
#[inline]
pub(crate) fn loc_scale(loc: f64, scale: f64, z: f64) -> f64 {
    let x = loc + scale * z;
    if x.is_finite() {
        x
    } else {
        2.0 * (0.5 * loc + 0.5 * scale * z)
    }
}

/// `(x − loc)/scale`; where `x − loc` overflows, `2·((x/2 − loc/2)/scale)`, which is exact up to
/// the same rounding.
#[cfg_attr(not(feature = "dist"), allow(dead_code))]
#[inline]
pub(crate) fn standardize(loc: f64, scale: f64, x: f64) -> f64 {
    let d = x - loc;
    if d.is_finite() || !x.is_finite() {
        d / scale
    } else {
        2.0 * ((0.5 * x - 0.5 * loc) / scale)
    }
}

/// `tan x` for `|x| ≤ π/4`, within 1.2 ulp, the same bits in every build:
/// `x + x³·N(x²)/D(x²)`, Lambert's continued fraction `x/(1 − x²/(3 − x²/(5 −
/// …)))` cut after 17 (off by at most 9e-19 relative), whose coefficients are
/// integers exact in f64. The library `sin`, `cos` and `tan` would link their
/// range reduction for large angles, about 8 KB on WASM.
pub(crate) fn tan_small(x: f64) -> f64 {
    let z = x * x;
    let n = 11486475.0 - z * (810810.0 - z * (12870.0 - z * 44.0));
    let d = 34459425.0 - z * (16216200.0 - z * (945945.0 - z * (13860.0 - z * 45.0)));
    x + x * z * n / d
}

/// `k as f64` for `k ≥ 0`, correctly rounded, from its two 32-bit halves. On
/// x86 `as` is `cvtsi2sd`, which also waits for the old value of its register:
/// in a loop over a mass or cdf that is the previous call's result, so no two
/// calls would overlap (10 to 25% of the time). Used where that was measured.
#[inline(always)]
pub(crate) fn count_f64(k: i64) -> f64 {
    const LO: f64 = pow2(52);
    const HI: f64 = pow2(84);
    let k = k as u64;
    let hi = f64::from_bits(HI.to_bits() | (k >> 32)) - (HI + LO);
    hi + f64::from_bits(LO.to_bits() | (k & 0xFFFF_FFFF))
}

/// 2⁵³, up to which every integer is an f64.
pub(crate) const MAX_EXACT_INT: i64 = 1 << 53;

/// The bits of an f64 as an integer in the order of `total_cmp`, and that integer back as the bits.
#[inline]
pub(crate) fn order_key(bits: i64) -> i64 {
    bits ^ ((bits >> 63) as u64 >> 1) as i64
}

/// `xs` in the order of `total_cmp`, sorted as integers, which takes about 2/3 of the time.
pub(crate) fn sorted_total(xs: impl Iterator<Item = f64>) -> Vec<f64> {
    let mut keys: Vec<i64> = xs.map(|x| order_key(x.to_bits() as i64)).collect();
    keys.sort_unstable();
    let back = |k| f64::from_bits(order_key(k) as u64);
    keys.into_iter().map(back).collect()
}

#[cfg(test)]
mod tests {
    use super::{count_f64, sorted_total, tan_small};

    #[test]
    fn sorted_total_is_the_order_of_total_cmp() {
        let mut v = alloc::vec![
            1.5,
            5e-324,
            0.0,
            f64::MAX,
            f64::INFINITY,
            f64::NAN,
            1e300,
            3.0
        ];
        v.extend(v.clone().iter().map(|x: &f64| -x));
        let got = sorted_total(v.iter().copied());
        v.sort_by(f64::total_cmp);
        assert!(got.iter().zip(&v).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert_eq!(got.len(), v.len());
    }

    #[test]
    fn tan_small_matches_libm() {
        for i in -1000..=1000 {
            let x = i as f64 / 1000.0 * core::f64::consts::FRAC_PI_4;
            let (got, want) = (tan_small(x), libm::tan(x));
            assert!(
                (got - want).abs() <= 2.0 * f64::EPSILON * want.abs(),
                "x = {x}: {got:e} vs {want:e}"
            );
        }
        // No rounding to x³/3 here, down to the subnormals and −0.
        for x in [1e-9, 1e-300, 5e-324, -0.0] {
            assert_eq!(tan_small(x).to_bits(), x.to_bits());
        }
    }

    #[test]
    fn count_f64_is_as_f64() {
        for k in [0, 1, 50, (1 << 32) - 1, 1 << 32, (1 << 53) + 1, i64::MAX] {
            assert_eq!(count_f64(k), k as f64, "{k}");
        }
    }
}
