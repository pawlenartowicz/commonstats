//! Regularized incomplete gamma.
use super::parts::{Expo, POW_SWITCH, ln_from_parts, pq_from_parts, value_of_parts};
use crate::dd::{Dd, dd_add, dd_int, dd_mul, dd_neg, ln_dd, pow_carry, two_prod, two_sum};
use crate::math::{self, MAX_EXACT_INT, ROUND_INT, count_f64, positive_normal, pow2};
use crate::special::elementary::{erfcx_poly, gam1, stirling_del};
use crate::special::saddle::{bd0, gamma_saddle_dev, rlog1};

/// Euler's constant γ, the limit of `gam1(a)/a` as a → 0.
const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;

/// Largest `2a` of an integer or half-integer shape whose incomplete gamma is
/// a finite sum (`gamma_half`).
const HALF_MAX: usize = 60;

/// Largest `n = 2a` at which `ln_gamma_q` takes the upper finite sum, for
/// `a ≤ HALF_LN_MAX/2` and `a ≤ x ≤ HALF_LN_X`; `x` stops there because the sum
/// is near `e^x`.
const HALF_LN_MAX: usize = 240;

const HALF_LN_X: f64 = 700.0;

/// Terms of `P(n/2, x)`'s series that leave a tail below 1e-16 of it for every
/// `x < n/2`.
const fn lower_terms(n: usize) -> usize {
    4 * (6 + (n + 4) / 6)
}

/// Entries of `RGAMMA_HALF`, more than `gamma_half` reads: every index that
/// `half_integer` can return, so no lookup needs a bounds check (see `WORK` in `beta_expansions`).
const HALF_TABLE: usize = 256;
const _: () = assert!(
    HALF_MAX + 2 + 2 * lower_terms(HALF_MAX) <= HALF_TABLE && HALF_LN_MAX + 2 <= HALF_TABLE
);

/// `1/Γ(n/2)` at `n ≥ 1`, by `1/Γ(z + 1) = (1/Γ(z))/z` in double-double.
static RGAMMA_HALF: [f64; HALF_TABLE] = {
    let mut t = [0.0; HALF_TABLE];
    // 1/Γ(1) and 1/Γ(½) = 1/√π (mpmath).
    let mut v = [
        (1.0, 0.0),
        (0.564_189_583_547_756_3, 7.667_729_806_582_94e-18),
    ];
    let mut n = 1;
    while n < HALF_TABLE {
        let (hi, lo) = v[n % 2];
        t[n] = hi;
        let z = 0.5 * n as f64;
        let q = hi / z;
        let (p, e) = two_prod(q, z);
        let r = (((hi - p) - e) + lo) / z;
        v[n % 2] = (q + r, r - ((q + r) - q));
        n += 1;
    }
    t
};

/// `2a` for an integer or half-integer `½ ≤ a ≤ HALF_LN_MAX/2`.
#[inline(always)]
pub(super) fn half_integer(a: f64) -> Option<usize> {
    // `2a` rounded to an integer in the low bits.
    let t = 2.0 * a + ROUND_INT;
    (t - ROUND_INT == 2.0 * a && (0.5..=0.5 * HALF_LN_MAX as f64).contains(&a))
        .then_some(t.to_bits() as usize & 0xFF)
}

/// `1/Γ(a)` for `0 < a < 16`, within 1e-15: a table at the integers and
/// half-integers, `a·(1 + gam1(a))` below 1, else
/// `(1 + gam1(f))/((f + 1)(f + 2)…(f + n − 1))`, `n = ⌊a⌋`, `f = a − n` (exact),
/// by `Γ(z + 1) = z·Γ(z)`. `exp(−ln_gamma(a))` would add the rounding of
/// `ln Γ(a)` (and of its exponential) to the result.
pub(crate) fn rgamma_small(a: f64) -> f64 {
    if let Some(n) = half_integer(a) {
        return RGAMMA_HALF[n];
    }
    if a < 1.0 {
        return a * (1.0 + gam1(a));
    }
    let n = math::floor(a);
    let f = a - n;
    let mut p = 1.0;
    let mut k = 1.0;
    while k < n {
        p *= f + k;
        k += 1.0;
    }
    (1.0 + gam1(f)) / p
}

/// `1/Γ(a + b)` for `a + b < 16`, at the exact sum: `s = a + b` rounds by up
/// to half an ulp `t` (recovered exactly by Knuth's TwoSum), which moves
/// `Γ(s)` by `ψ(s)·t`, 5e-15 relative near s = 16. `1/Γ(s + t) = (1 −
/// ψ(s)·t)/Γ(s)` to O(t²), with `ψ(s) ≈ ln(s + ½) − 1/s` (within 0.12 for
/// s > 0), ample for a correction of order ε.
pub(super) fn rgamma_sum(a: f64, b: f64) -> f64 {
    let (s, t) = two_sum(a, b);
    if t == 0.0 {
        // Also where `s` is subnormal (always exact there), whose `1/s`
        // overflows and would make the correction `−∞·0`.
        return rgamma_small(s);
    }
    let psi = math::log(s + 0.5) - 1.0 / s;
    rgamma_small(s) * (1.0 - psi * t)
}

/// Largest `|E|` at which the exponent `E = −δ(a) − bd0(a, x)` of the a ≥ 8
/// branch of `gamma_prefactor`, and Temme's `y = bd0(a, x)`, stay one f64.
/// That f64 carries up to 4ε·|E|, measured on the reference values against the
/// double-double `E`: the first row off by more than 5e-15 is at |E| = 9.7
/// (Temme) and 11.0 (`rcomp`). Past it, up to |E| = 1e3 (the range of
/// `bd0`'s double-double form; beyond it the value is far below the f64
/// range), `E` is a double-double (`bd0`).
const GAMMA_DD_FROM: f64 = 9.0;

/// Largest `|a·ln x − x|` at which the a < 8 branch of `gamma_prefactor`
/// keeps that exponent as one f64 where it does not move `x^a` to the scale.
/// That f64 carries about ε·|E| (mostly the rounding of `ln x`): the first
/// reference row off by more than 5e-15 is at |E| = 31.6. Past it the
/// exponent is `a·ln x − x` in double-double (`ln_dd`). `Gamma::cdf` uses the
/// same line for its series term at a subnormal `β·x`.
pub(crate) const GAMMA_SMALL_DD_FROM: f64 = 30.0;

/// `(scale, expo)` with `x^a·e^{−x}/Γ(a) = scale·e^{expo}`, the prefactor of
/// both NR §6.2 expansions. For a ≥ 8 it is `√(a/2π)·exp(−a·rlog1(x/a − 1) −
/// δ(a))` (DiDonato & Morris 1986, `rcomp`): `−x + a·ln x − ln Γ(a)` would
/// subtract terms of size `a·ln a` and keep their `a·ε` rounding, 1e-10
/// relative at a = 1e5. Its exponent is `gamma_dev(a, x) − δ(a)`, whose low
/// part goes into the scale as `1 + lo`. For a < 8 it is
/// `x^a/Γ(a)·e^{−x}`, `1/Γ(a)` by `rgamma_small`: `e^{a·ln x − x − ln Γ(a)}`
/// would keep the rounding of its exponent, `(|a·ln x| + x)·ε` relative
/// (6e-14 at x = 1e-237, 5e-14 at x = 500), and that of `ln Γ(a)`. Here the
/// exponent is an `Expo`, with `x^a` moved to the scale by `pow` past
/// `POW_SWITCH`; where `x^a` then leaves the normal range, so does the value
/// (`1/Γ(a) < 1.2`, `e^{−x} ≤ 1`), and the exponent `a·ln x − x` is one f64
/// up to `GAMMA_SMALL_DD_FROM`, a double-double past it. Without `use_pow` the
/// caller takes only the log, which needs neither. At an integer or
/// half-integer a ≤ 30 with `x` in `HALF_X` it is the product itself, from the
/// table and `half_pow`.
pub(crate) fn gamma_prefactor(a: f64, x: f64, use_pow: bool) -> (f64, f64) {
    if let (Some(n), true) = (
        half_integer(a).filter(|&n| n <= HALF_MAX),
        HALF_X.contains(&x),
    ) {
        return (RGAMMA_HALF[n] * half_pow(n, x), -x);
    }
    if a < 8.0 {
        let l = math::log(x);
        if a < f64::MIN_POSITIVE {
            // `1/Γ(a) = a·(1 + gam1(a))` would be subnormal, short of bits:
            // its factor `a` goes to the exponent instead, where `ln Q` keeps it.
            return (1.0 + gam1(a), math::log(a) + (a * l - x));
        }
        let r = rgamma_small(a);
        let mut e = Expo { hi: -x, lo: 0.0 };
        if (a * l).abs() <= POW_SWITCH {
            e.add_prod(a, l);
            return e.apply(r);
        }
        // Skips `pow` where `x^a` would underflow, and where `x` alone
        // pushes `e^{hi} = e^{−x}` below the normal range (x > 708): folding
        // `x^a` into the scale would still leave that `e^{−x}` to be formed
        // on its own at the caller's `m·e^{e}`, at a subnormal's degraded
        // precision (relative spacing ~3e-8 near x = 727) instead of
        // cancelling against `a·ln x` in one exponent.
        let w = if use_pow && a * l > -708.0 && e.hi >= -708.0 {
            math::pow(x, a)
        } else {
            0.0
        };
        if positive_normal(w) {
            return e.apply(r * w);
        }
        let e = a * l - x;
        // Up to 2048 `lo` (half an ulp of `hi`) is below 2.3e-13; a density
        // divides by `x` (`gamma_density`), so a value with an exponent near
        // −1417 is still normal. Past 2⁵³ `lo` could reach 1 and `1 + lo`
        // turn non-positive; there only the log is used.
        if !use_pow || !(GAMMA_SMALL_DD_FROM..=2048.0).contains(&e.abs()) {
            return (r, e);
        }
        let v = dd_add(dd_mul((a, 0.0), ln_dd((x, 0.0))), (-x, 0.0));
        return (r * (1.0 + v.1), v.0);
    }
    let scale = math::sqrt(a / (2.0 * core::f64::consts::PI));
    let v = gamma_dev(a, x);
    let e = two_sum(v.0, -stirling_del(a));
    // `lo` grows with `hi`; past 1e3 only the log is used, and `1 + lo` could
    // turn non-positive.
    if v.0 >= -1e3 {
        (scale * (1.0 + (e.1 + v.1)), e.0)
    } else {
        (scale, e.0)
    }
}

/// `−bd0(a, x)`, the `x`-dependent exponent of `x^a·e^{−x}/Γ(a) =
/// √(a/2π)·e^{this − δ(a)}`: one f64 (`gamma_saddle_dev`) up to size
/// `GAMMA_DD_FROM`, a double-double past it. `bd0(a, x) ≤ (x − a)²/(2·min(a, x))`.
pub(crate) fn gamma_dev(a: f64, x: f64) -> Dd {
    let d = x - a;
    if d * d <= 2.0 * GAMMA_DD_FROM * a.min(x) {
        return (gamma_saddle_dev(a, x), 0.0);
    }
    dd_neg(bd0((a, 0.0), (x, 0.0)))
}

/// P or Q for `a < 1`, `x < 1.1` (DiDonato & Morris 1986, `grat1`). With
/// `P = x^a/Γ(1 + a)·(1 − j)`, `j = a·Σ_{n≥1} (−1)^{n+1} x^n/(n!·(a + n))`
/// (DLMF 8.7.1 integrated termwise), `Q = 1 − P` is rearranged to
/// `(w·j − l)·g − h` with `w = x^a`, `l = w − 1`, `g = 1/Γ(1 + a)`, `h = g − 1`:
/// every term is O(a) as a → 0, so the small `Q ≈ a·E₁(x)` is never formed as
/// `1 −` a P that rounds to 1. P is taken directly on the published side where
/// it is the smaller tail (`x^a ≤ 0.8746` for `x < ¼`, `a ≥ x/2.59` above),
/// with `x^a` kept in the exponent.
pub(super) fn gamma_small_shape(a: f64, x: f64, use_pow: bool) -> (f64, f64, bool) {
    // j/a = x/(a+1) − x²/(2(a+2)) + …, a positive sum; x^n/n! < 1e-18 by n = 25.
    let mut c = x;
    let mut sum = x / (a + 1.0);
    for n in 2..30 {
        let n = n as f64;
        c *= -x / n;
        let t = c / (a + n);
        sum += t;
        if t.abs() <= 0.5 * f64::EPSILON * sum {
            break;
        }
    }
    let j = a * sum;
    let ln_x = math::log(x);
    let z = a * ln_x;
    let h = gam1(a);
    let g = 1.0 + h;
    let q_smaller = if x < 0.25 { z > -0.13394 } else { a < x / 2.59 };
    if q_smaller {
        if a < f64::MIN_POSITIVE {
            // Every term above is O(a), subnormal here: `Q/a` is their limit
            // `E₁(x) = Σ − ln x − γ` (DLMF 6.6.2; the O(a) remainder is below
            // resolution), with the factor `a` in the exponent.
            return (sum - ln_x - EULER_GAMMA, math::log(a), true);
        }
        let l = math::expm1(z);
        (((l + 1.0) * j - l) * g - h, 0.0, true)
    } else {
        // `x^a = e^{z}` as an `Expo`, by `pow` past `POW_SWITCH`: `e^{z}` of
        // the rounded `z` carried |z|·ε (6e-14 at x = 1e-237, a = 0.95).
        let v = g * (1.0 - j);
        if z < -POW_SWITCH {
            let w = if use_pow && z > -708.0 {
                math::pow(x, a)
            } else {
                0.0
            };
            if w >= f64::MIN_POSITIVE {
                return (v * w, 0.0, false);
            }
            return (v, z, false);
        }
        let mut e = Expo { hi: 0.0, lo: 0.0 };
        e.add_prod(a, ln_x);
        let (v, e) = e.apply(v);
        (v, e, false)
    }
}

/// P (`x < a`) or Q (`x ≥ a`) for `a ≥ 100`, `|x/a − 1| ≤ 0.4`, by Temme's
/// uniform expansion (N. M. Temme, "The asymptotic expansion of the incomplete
/// gamma functions", SIAM J. Math. Anal. 10(4), 1979; DLMF 8.12.3–8.12.10;
/// DiDonato & Morris 1986 use it on the same `x/a` range from a ≥ 20, where it
/// needs more terms in 1/a): with `φ = x/a − 1 − ln(x/a)`,
/// `η = sign(x − a)·√(2φ)` and `y = a·φ`,
/// `Q = ½·erfc(η·√(a/2)) + e^{−y}/√(2πa)·Σ_k c_k(η)/a^k` and
/// `P = ½·erfc(−η·√(a/2)) − (the same sum)`. Near x = a the series and the
/// continued fraction need O(√a) terms (1e6 at a = 1e10); here the cost is
/// fixed. The smaller tail takes erfc of `√y ≥ 0`; the sum adds to it for P
/// and subtracts at most ~12% of it for Q, so neither cancels. `erfc(√y)` is
/// `e^{−y}·erfcx(√y)`, with `e^{−y}` in the exponent. Past
/// `y = GAMMA_DD_FROM`, `e^{−y}` is taken from `y = bd0(a, x)` as a
/// double-double, its low part folded into the factor beside `e^{−hi}`. `d = x − a`, from the caller: exact, also where `a` is
/// an integer above 2⁵³ that `a` itself rounds.
#[expect(clippy::too_many_lines, reason = "mostly the coefficient table")]
fn gamma_temme(a: f64, x: f64, d: f64) -> (f64, f64, bool) {
    // Taylor coefficients in η of c_0 … c_7, computed exactly from the
    // recursion of DLMF 8.12.9–8.12.10. Row k is cut where its terms fall below
    // 1e-18·a^k for |η| ≤ 0.48 (x/a = 0.6) and a ≥ 100; c_8/a^8 < 1e-18.
    const TEMME: [&[f64]; 8] = [
        &[
            -0.333_333_333_333_333_3,
            0.083_333_333_333_333_33,
            -0.014_814_814_814_814_815,
            0.001_157_407_407_407_407_3,
            3.527_336_860_670_194e-4,
            -1.787_551_440_329_218e-4,
            3.919_263_178_522_438e-5,
            -2.185_448_510_679_992e-6,
            -1.854_062_210_715_16e-6,
            8.296_711_340_953_087e-7,
            -1.766_595_273_682_607_8e-7,
            6.707_853_543_401_498e-9,
            1.026_180_978_424_030_9e-8,
            -4.382_036_018_453_353e-9,
            9.147_699_582_236_79e-10,
            -2.551_419_399_494_624_8e-11,
            -5.830_772_132_550_426e-11,
            2.436_194_802_066_741_5e-11,
            -5.027_669_280_114_175_5e-12,
        ],
        &[
            -0.001_851_851_851_851_852,
            -0.003_472_222_222_222_222,
            0.002_645_502_645_502_645_4,
            -9.902_263_374_485_596e-4,
            2.057_613_168_724_279_8e-4,
            -4.018_775_720_164_609e-7,
            -1.809_855_033_448_997_7e-5,
            7.649_160_916_081_11e-6,
            -1.612_090_089_456_344_6e-6,
            4.647_127_802_807_434e-9,
            1.378_633_446_915_721e-7,
            -5.752_545_603_517_705e-8,
            1.195_162_859_977_814_8e-8,
            -1.754_324_171_974_764_7e-11,
            -1.009_154_371_060_041_3e-9,
            4.162_792_991_842_583e-10,
            -8.563_907_026_492_98e-11,
        ],
        &[
            0.004_133_597_883_597_883,
            -0.002_681_327_160_493_827_3,
            7.716_049_382_716_049e-4,
            2.009_387_860_082_304_7e-6,
            -1.073_665_322_636_516e-4,
            5.292_344_882_912_012_5e-5,
            -1.276_063_518_861_872_8e-5,
            3.423_578_734_096_138e-8,
            1.372_195_730_906_293_4e-6,
            -6.298_992_138_380_055e-7,
            1.428_061_420_606_424_2e-7,
            -2.047_709_842_199_086_6e-10,
            -1.409_252_991_086_752e-8,
            6.228_974_084_922_022e-9,
            -1.367_048_839_661_711_4e-9,
        ],
        &[
            6.494_341_563_786_008e-4,
            2.294_720_936_213_991_7e-4,
            -4.691_894_943_952_557e-4,
            2.677_206_320_628_388_5e-4,
            -7.561_801_671_883_977e-5,
            -2.396_505_113_867_297e-7,
            1.108_265_411_534_730_2e-5,
            -5.674_952_826_991_596_5e-6,
            1.423_090_073_243_588_3e-6,
            -2.786_108_029_152_814_3e-11,
            -1.695_840_409_193_027_8e-7,
            8.099_464_905_388_083e-8,
            -1.911_116_848_597_365_5e-8,
        ],
        &[
            -8.618_882_909_167_117e-4,
            7.840_392_217_200_666e-4,
            -2.990_724_803_031_902e-4,
            -1.463_845_257_884_341_8e-6,
            6.641_498_215_465_122e-5,
            -3.968_365_047_179_435e-5,
            1.137_572_697_067_841_9e-5,
            2.507_497_226_237_533e-10,
            -1.695_414_953_655_830_5e-6,
            8.907_507_532_205_309e-7,
            -2.292_934_834_000_805e-7,
        ],
        &[
            -3.367_985_533_663_581_3e-4,
            -6.972_813_758_365_857e-5,
            2.772_753_244_959_392e-4,
            -1.993_257_051_618_884_7e-4,
            6.797_780_477_937_208e-5,
            1.419_062_920_643_967e-7,
            -1.359_404_818_976_869_3e-5,
            8.018_470_256_334_202e-6,
        ],
        &[
            5.313_079_364_639_922e-4,
            -5.921_664_373_536_939e-4,
            2.708_782_096_718_045e-4,
            7.902_353_232_660_328e-7,
            -8.153_969_367_561_969e-5,
            5.611_682_753_106_25e-5,
        ],
        &[3.443_676_068_923_776_5e-4],
    ];
    let upper = d >= 0.0;
    let phi = rlog1(d / a);
    let y = a * phi;
    let eta = math::sqrt(2.0 * phi);
    let eta = if upper { eta } else { -eta };
    let inv = 1.0 / a;
    let mut sum = 0.0;
    for row in TEMME.iter().rev() {
        let mut c = 0.0;
        for &d in row.iter().rev() {
            c = c * eta + d;
        }
        sum = sum * inv + c;
    }
    let s = sum / math::sqrt(2.0 * core::f64::consts::PI * a);
    let s = if upper { s } else { -s };
    let (y_hi, y_lo) = if (GAMMA_DD_FROM..=1e3).contains(&y) {
        bd0((a, 0.0), (x, 0.0))
    } else {
        (y, 0.0)
    };
    (
        (0.5 * erfcx_poly(math::sqrt(y)) + s) * (1.0 - y_lo),
        -y_hi,
        upper,
    )
}

/// Arguments `gamma_half` takes: its powers `x^a` and `x^{a−1}`, `a ≤ 30`, stay
/// far inside the f64 range.
pub(super) const HALF_X: core::ops::Range<f64> = 1e-8..1e9;

/// `Σ_{k<terms} x^k/Γ(n/2 + k)`, by Horner's rule in `x⁴`.
#[inline(always)]
fn rgamma_poly(n: usize, terms: usize, x: f64) -> f64 {
    // `& 0xFF` and `min` change nothing; they rule out a panic (see `WORK` in `beta_expansions`).
    let t = &RGAMMA_HALF[n & 0xFF..];
    let quads = t[..(2 * terms).min(t.len())].chunks_exact(8);
    let x2 = x * x;
    let x4 = x2 * x2;
    let mut s = 0.0;
    for c in quads.remainder().chunks_exact(2).rev() {
        s = s * x + c[0];
    }
    for c in quads.rev() {
        s = s * x4 + ((c[0] + c[2] * x) + (c[4] + c[6] * x) * x2);
    }
    s
}

/// `x^{n/2}` for `1 ≤ n ≤ HALF_MAX`, `x` in `HALF_X`.
#[inline(always)]
fn half_pow(n: usize, x: f64) -> f64 {
    let (v, r) = pow_carry(x, 0.0, n / 2, n / 2);
    let v = v * (1.0 + r);
    if n % 2 == 1 { v * math::sqrt(x) } else { v }
}

/// `Q(n/2, x)·e^{x}` for `n ≤ HALF_LN_MAX` (DLMF 8.4.10, 8.4.14): `Σ_{k<a} x^k/Γ(k + 1)`
/// at an integer `a = n/2`, `erfcx(√x) + √x·Σ_{k<a−½} x^k/Γ(k + 3/2)` at a half-integer.
fn q_half(n: usize, x: f64) -> f64 {
    if n % 2 == 0 {
        rgamma_poly(2, n / 2, x)
    } else {
        let r = math::sqrt(x);
        erfcx_poly(r) + r * rgamma_poly(3, n / 2, x)
    }
}

/// `gamma_pq` for an integer or half-integer `a = n/2`: `q_half` for `x ≥ a`,
/// else `P = x^a·e^{−x}·Σ_k x^k/Γ(a + 1 + k)` to a fixed number of terms. Both
/// are sums of positive terms over one table, with no division. With `ln` (the
/// caller takes a log) `e^{−x}` goes into `m` while it is normal: `ln m − x` of the
/// two parts would cancel near `x = a`.
pub(super) fn gamma_half(n: usize, a: f64, x: f64, ln: bool) -> (f64, f64, bool) {
    let upper = x >= a;
    let m = if upper {
        q_half(n, x)
    } else {
        half_pow(n, x) * rgamma_poly(n + 2, lower_terms(n), x)
    };
    if ln && x <= 700.0 {
        (m * math::exp(-x), 0.0, upper)
    } else {
        (m, -x, upper)
    }
}

/// Kernel shared by [`gamma_p`], [`gamma_q`], [`ln_gamma_p`] and [`ln_gamma_q`]:
/// `(m, e, upper)` with `m·e^{e}` equal to `Q(a, x)` when `upper`, else
/// `P(a, x)`. Each branch yields the tail that is naturally small, so a caller
/// complements at most once and never forms `1 − (1 − small)`. For an integer
/// or half-integer a ≤ 30 with `x` in `HALF_X`, `gamma_half` (for `ln_gamma_q`
/// also at a ≤ 120 with a ≤ x ≤ 700); for a < 1 and
/// x < 1.1, `gamma_small_shape`; for a ≥ 100 within 0.4·a of the mean,
/// `gamma_temme`; elsewhere the NR §6.2 series (P, for `x < a+1`, from a = 8
/// for `x < a`), else Q by `gamma_upper_sum` (a ≥ 8) or the
/// continued fraction, which also takes a < 1, x ≥ 1.1 (Q ≤ e^{−1.1}
/// there, so `1 − Q` is well conditioned and Q needs no `1 − P`). `ln_of`:
/// `Some(upper)` when the caller takes only the log of that tail (`ln_gamma_q`:
/// `Some(true)`); where the branch evaluates it, the prefactor skips `pow`, as
/// `ln m + e` of the one-f64 exponent already keeps ~ε relative in the log.
fn gamma_pq(a: f64, x: f64, ln_of: Option<bool>) -> (f64, f64, bool) {
    gamma_pq_with(a, x, ln_of, &mut None)
}

/// `gamma_pq`, with `gamma_prefactor` left in `pre` where the branch forms it.
fn gamma_pq_with(
    a: f64,
    x: f64,
    ln_of: Option<bool>,
    pre: &mut Option<(f64, f64)>,
) -> (f64, f64, bool) {
    let half = half_integer(a)
        .filter(|&n| n <= HALF_MAX || (ln_of == Some(true) && a <= x && x <= HALF_LN_X));
    if let (Some(n), true) = (half, HALF_X.contains(&x)) {
        return gamma_half(n, a, x, ln_of.is_some());
    }
    // Near x ≈ a both expansions need O(√a) terms: the series terms fall off
    // like e^{−n²/(2a)}, and the series stop below needs them under ε·n/a,
    // ~8·√a terms. For a ≥ 100 that region is `gamma_temme`'s, and outside it
    // the series ends within about 75 terms and the continued fraction within
    // about 21.
    if a.is_nan() || x.is_nan() {
        return (f64::NAN, 0.0, false);
    }
    if x.is_infinite() {
        // Q(a, ∞) = 0; the prefactor `−x + a·ln x` would be `−∞ + ∞` = NaN.
        return (0.0, 0.0, true);
    }
    if a < 1.0 && x < 1.1 {
        return gamma_small_shape(a, x, ln_of != Some(false));
    }
    if a >= 100.0 && math::fabs(x - a) <= 0.4 * a {
        // x − a is exact on [0.6a, 1.4a] (Sterbenz).
        return gamma_temme(a, x, x - a);
    }
    let upper = x >= a + 1.0 || (a < 1.0 && x >= 1.1) || (a >= 8.0 && x >= a);
    let (scale, expo) = gamma_prefactor(a, x, ln_of != Some(upper));
    *pre = Some((scale, expo));
    if !upper {
        // Series: P(a, x) = e^{-x} x^a / Γ(a+1) · Σ_{n≥0} x^n / (a+1)_n.
        if a > 1e30 {
            // Every ratio x/(a + n) is x/a: a geometric sum.
            return (scale / (a - x), expo, false);
        }
        if x < 0.25 * f64::EPSILON * a {
            // The later terms are below resolution (and `x⁴` could be subnormal).
            return (scale / a, expo, false);
        }
        // Four terms per step over one common denominator.
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut term = sum;
        let x2 = x * x;
        let x4 = x2 * x2;
        for _ in 0..MAX_TERMS / 4 {
            let (d1, d2, d3, d4) = (ap + 1.0, ap + 2.0, ap + 3.0, ap + 4.0);
            let d34 = d3 * d4;
            let q = 1.0 / (d1 * d2 * d34);
            sum += term * (q * (x * (d2 * d34) + x2 * d34 + (x2 * x) * d4 + x4));
            term *= q * x4;
            ap = d4;
            // Later ratios x/(ap + k) are all below r = x/(ap + 1), so the
            // tail is under term·r/(1 − r); stopping on term < EPS·sum instead
            // leaves ~(a/n)·EPS behind, 1e-13 at a = 1e5.
            if term * x < sum * (0.5 * f64::EPSILON) * (ap + 1.0 - x) || sum.is_nan() {
                break;
            }
        }
        (sum * scale, expo, false)
    } else {
        let q = if a >= 8.0 {
            gamma_upper_sum(a, x)
        } else {
            gamma_cf(a, x)
        };
        (q * scale, expo, true)
    }
}

/// `Q(a, x)` over its prefactor `x^a·e^{−x}/Γ(a)` for `8 ≤ a ≤ x`:
/// `Q(a, x) = x^{a−1}·e^{−x}/Γ(a) + Q(a − 1, x)` (DLMF 8.8.6) down to a shape
/// below 4, whose own `Q` over prefactor is `gamma_cf`'s, or to where the
/// terms `(a − 1)…(a − j)/x^j` fall below resolution. Four terms per step,
/// with no division.
fn gamma_upper_sum(a: f64, x: f64) -> f64 {
    let u = 1.0 / x;
    let (mut b, mut c, mut sum) = (a, u, 0.0);
    while b >= 4.0 {
        let r1 = (b - 1.0) * u;
        let r2 = r1 * ((b - 2.0) * u);
        let r3 = r2 * ((b - 3.0) * u);
        sum += c * (1.0 + r1 + (r2 + r3));
        b -= 4.0;
        c *= r3 * (b * u);
        // Later ratios are below b/x, so the rest is under c/(1 − b/x).
        if c * x <= sum * (0.25 * f64::EPSILON) * (x - b) {
            return sum;
        }
    }
    sum + c * x * gamma_cf(b, x)
}

/// `Q(a, x)` (`upper`) or `P(a, x)`, and `x^a·e^{−x}/Γ(a)`, the size of its
/// derivative in `ln x`.
#[cfg_attr(not(feature = "dist"), allow(dead_code))]
pub(crate) fn gamma_tail_slope(a: f64, x: f64, upper: bool) -> (f64, f64) {
    let mut pre = None;
    let (m, e, flipped) = gamma_pq_with(a, x, None, &mut pre);
    let (scale, expo) = pre.unwrap_or_else(|| gamma_prefactor(a, x, true));
    let (p, q) = pq_from_parts(m, e, flipped);
    (if upper { q } else { p }, value_of_parts(scale, expo))
}

/// `(m, e, upper)` of `gamma_pq(k + 1, λ)`: the lower (`upper`) or upper tail of
/// a Poisson(λ) at `k ≥ 0`. From `k = 2⁵³` `k + 1` is kept exactly where it
/// counts, in `λ − (k + 1)`.
#[cfg_attr(not(feature = "dist"), allow(dead_code))]
pub(crate) fn poisson_tail_parts(k: i64, lambda: f64) -> (f64, f64, bool) {
    if k >= MAX_EXACT_INT {
        return poisson_tail_parts_above_exact(k, lambda);
    }
    gamma_pq(count_f64(k) + 1.0, lambda, None)
}

#[cold]
fn poisson_tail_parts_above_exact(k: i64, lambda: f64) -> (f64, f64, bool) {
    let (hi, lo) = dd_int(k);
    let d = (lambda - hi) - (lo + 1.0);
    if d.abs() <= 0.4 * hi {
        return gamma_temme(hi, lambda, d);
    }
    gamma_pq(hi, lambda, None)
}

/// Most terms that the series of `gamma_pq` and the fraction of `gamma_cf` run.
/// Both converge in fewer: the cap only ends a run that does not.
const MAX_TERMS: usize = 320;

/// `Q(a, x)` over its prefactor `x^a·e^{−x}/Γ(a)`, by the Legendre continued
/// fraction; for `x ≥ a + 1`, or `x ≥ 1.1` with
/// `a < 1` (DiDonato & Morris 1986 take it there too; `bgrat` also takes it at
/// `a = 1`).
pub(super) fn gamma_cf(a: f64, x: f64) -> f64 {
    // h = 1/(b₀ − c₁/(b₁ − c₂/(b₂ − …))),
    // b_n = x + 1 − a + 2n, c_n = n(n − a) (NR §6.2, DLMF 8.9.2), summed
    // as the series of its convergents' differences (Euler–Wallis):
    // δ_n = h_n − h_{n−1} = Π_{k≤n} c_k/(B_{n−1}·B_n). With B_n = b₀^{n+1}·β_n,
    // β_n = (b_n/b₀)·β_{n−1} − (c_n/b₀²)·β_{n−2} and δ_n = u·Π(c_k/b₀²)/(β_{n−1}·β_n),
    // u = 1/b₀: the only divisions feed the sum, so they overlap.
    // The modified Lentz product h·Π keeps every factor's
    // rounding, 1e-14 over the ~100 terms needed near x = 1.1; the sum,
    // compensated by TwoSum, holds the whole to ~1 ulp. The stop leaves a
    // tail under δ_n·r/(1 − r), r (the ratio of successive δ) < 0.8 for
    // x ≥ 1.1, so below ε/2. A NaN argument stops at once.
    const BIG: f64 = 1e60;
    const DOWN: f64 = pow2(-200);
    let u = 1.0 / (x + 1.0 - a);
    let (mut b1, mut b, mut num) = (1.0, 1.0, u);
    let (mut h, mut comp) = (u, 0.0);
    let mut n = 0.0;
    for _ in 0..MAX_TERMS / 8 {
        // β grows by at most (1 + 2n·u)⁸ < 1e23 between these tests. One in
        // every term would join the chain of β.
        if b > BIG {
            (b1, b, num) = (b1 * DOWN, b * DOWN, num * (DOWN * DOWN));
        }
        for _ in 0..8 {
            n += 1.0;
            let nu = n * u;
            let c = nu * ((n - a) * u);
            let next = (1.0 + 2.0 * nu) * b - c * b1;
            num *= c;
            let delta = num / (b * next);
            (b1, b) = (b, next);
            let (sum, err) = two_sum(h, delta);
            comp += err;
            h = sum;
            if delta.is_nan() || delta.abs() <= 0.125 * f64::EPSILON * h {
                return h + comp;
            }
        }
    }
    h + comp
}

/// Whether [`gamma_pq`] takes `(a, x)`; false for a NaN. `x = ∞` it does take.
#[inline(always)]
fn gamma_inside(a: f64, x: f64) -> bool {
    // `a < ∞` would compile to a longer test of a's bits.
    a > 0.0 && x > 0.0 && a <= f64::MAX
}

/// `P(a, x)` where [`gamma_inside`] is false: 0, 1 or NaN.
#[cold]
fn gamma_edge(a: f64, x: f64) -> f64 {
    if a.is_nan() || a < 0.0 || x.is_nan() || a == x {
        // `a == x` is 0 or ∞ here: the limit depends on the path.
        f64::NAN
    } else if x <= 0.0 || a == f64::INFINITY {
        0.0
    } else {
        1.0
    }
}

/// Regularized lower incomplete gamma P(a,x); range [0, 1].
///
/// `a`: shape, > 0; at a = 0 and a = ∞ the limit, 1 and 0 (NaN at (0, 0) and
/// (∞, ∞), where it depends on the path); NaN for a < 0. `x`: 0 for x ≤ 0, 1 at
/// x = ∞.
/// Accuracy: see the table in `special::incomplete`.
/// NaN for a NaN argument. The series and fraction run at most 320 terms.
/// Same convention as `scipy.special.gammainc`; checked against the reference
/// values (`tests/fixtures/accuracy_incomplete.json`).
pub fn gamma_p(a: f64, x: f64) -> f64 {
    if !gamma_inside(a, x) {
        return gamma_edge(a, x);
    }
    let (m, e, upper) = gamma_pq(a, x, None);
    pq_from_parts(m, e, upper).0
}

/// Regularized upper incomplete gamma Q(a,x) = 1 − P(a,x), on the domain and with
/// the limits of [`gamma_p`].
/// Evaluated directly wherever it is the smaller tail, so the deep upper tail
/// keeps [`gamma_p`]'s own accuracy rather than losing it to `1 − P` (χ² / Gamma
/// `sf` and `isf` rely on this), as does Q ≈ a·E₁(x) at tiny a.
/// NaN for a NaN argument. The series and fraction run at most 320 terms.
/// Same convention as `scipy.special.gammaincc`; checked against the reference
/// values (`tests/fixtures/accuracy_incomplete.json`).
pub fn gamma_q(a: f64, x: f64) -> f64 {
    if !gamma_inside(a, x) {
        return 1.0 - gamma_edge(a, x);
    }
    let (m, e, upper) = gamma_pq(a, x, None);
    pq_from_parts(m, e, upper).1
}

/// `ln P(a, x)`, the natural log of [`gamma_p`], to full relative precision in the
/// log also where `P` is subnormal or below the f64 range:
/// on the lower-tail side it is `ln m + e` from the kernel, never `ln` of an
/// exponentiated value; on the other side `log1p(−Q)`. `−∞` for x ≤ 0; at a shape of 0
/// or ∞, a negative shape and a NaN argument the log of what [`gamma_p`] gives.
pub fn ln_gamma_p(a: f64, x: f64) -> f64 {
    if !gamma_inside(a, x) {
        return math::log(gamma_edge(a, x));
    }
    let (m, e, upper) = gamma_pq(a, x, Some(false));
    ln_from_parts(m, e, !upper)
}

/// `ln Q(a, x)`, the natural log of [`gamma_q`], the mirror of [`ln_gamma_p`]:
/// `ln m + e` on the upper-tail side, `log1p(−P)` on the other. At a
/// subnormal `a` the factor `a` of `Q ≈ a·E₁(x)` is kept in `e`, so the log
/// stays finite where `Q` is below 2⁻¹⁰⁷⁴. At an integer or half-integer
/// a ≤ 120 with a ≤ x ≤ 700 it is a finite sum (`gamma_half`). `0` for x ≤ 0, `−∞` for x = ∞; at a shape of 0
/// or ∞, a negative shape and a NaN argument the log of what [`gamma_q`] gives.
pub fn ln_gamma_q(a: f64, x: f64) -> f64 {
    if !gamma_inside(a, x) {
        return math::log(1.0 - gamma_edge(a, x));
    }
    let (m, e, upper) = gamma_pq(a, x, Some(true));
    ln_from_parts(m, e, upper)
}

#[cfg(test)]
mod tests {
    use super::{gamma_p, gamma_q, ln_gamma_p, ln_gamma_q};
    use crate::special::incomplete::check;
    use std::format;

    #[test]
    fn gamma_pq_nan_and_cap() {
        for f in [gamma_p, gamma_q, ln_gamma_p, ln_gamma_q] {
            assert!(f(1e16, f64::NAN).is_nan());
            assert!(f(f64::NAN, 1.0).is_nan());
            assert!(!f(1e100, 1e100).is_nan());
        }
        let t = std::time::Instant::now();
        let _ = gamma_p(1e16, f64::NAN);
        assert!(t.elapsed().as_millis() < 50);
    }

    /// The finite sums of `gamma_half` against the general kernel one ulp of `a`
    /// away, which moves `P` and `Q` by less than 1e-14 relative here.
    #[test]
    fn half_integer_shapes_join_the_general_kernel() {
        for n in 1..=super::HALF_MAX {
            let a = 0.5 * n as f64;
            let above = f64::from_bits(a.to_bits() + 1);
            for t in [0.1, 0.5, 0.9, 1.0, 1.1, 2.0, 5.0] {
                let x = a * t;
                for f in [gamma_p, gamma_q, ln_gamma_p, ln_gamma_q] {
                    check(&format!("a = {a}, x = {x}"), f(a, x), f(above, x), 2e-14);
                }
            }
        }
    }

    /// `ln P` and `ln Q` where the value is below the smallest subnormal (the
    /// log under −745) and in the normal range. Truth, at the exact f64 inputs:
    /// mpmath `log(gammainc(a, 0, x, regularized=True))` (or `x, inf`) at 80
    /// dps; the Legendre continued fraction at 400 dps for Q(20, 800); for
    /// a ≥ 1e5 Temme's expansion (DLMF 8.12.3–8.12.10) to 14 terms in 1/a at 400
    /// dps, which agrees with the hypergeometric series to 1e-35 at a = 1e3…1e5.
    #[test]
    fn ln_gamma_tails_match_mpmath() {
        const TOL: f64 = 2e-15;
        for (a, x, want) in [
            (167.0, 0.75, -739.971_833_052_438_8),
            (3.0, 1e-300, -2_074.118_343_163_869),
            (0.5, 1e-300, -345.266_981_711_471_6),
            (1e7, 9.5e6, -12_938.926_167_595_113),
            (2.5, 1.5, -1.203_925_591_702_561),
        ] {
            check(&format!("ln P({a}, {x})"), ln_gamma_p(a, x), want, TOL);
        }
        for (a, x, want) in [
            (20.0, 800.0, -712.308_255_851_346_4),
            (1e5, 1.2e5, -1_772.910_584_581_419),
            (1e-300, 0.5, -691.355_750_770_258_5),
            (2.5, 1.5, -0.356_695_178_602_555_34),
            // Subnormal shape: Q ≈ a·E₁(x) is below 2⁻¹⁰⁷⁴, continued fraction.
            (5e-324, 1.1, -746.122_129_428_189_7),
            (5e-324, 708.0, -1_459.003_925_464_158_4),
        ] {
            check(&format!("ln Q({a}, {x})"), ln_gamma_q(a, x), want, TOL);
        }
    }

    /// `gamma_q`'s `a < 8` continued-fraction branch past `x = 708`, where
    /// `gamma_prefactor` skips `pow` and takes `a·ln x − x` in double-double
    /// rather than forming a subnormal `e^{−x}` on its own, short of bits.
    /// Truth: mpmath `gammainc(7.9, 727.5238762030003, inf, regularized=True)`
    /// at 60 dps, cross-checked against the Legendre continued fraction
    /// (DLMF 8.9.2) evaluated independently at 100 dps (agreement to 90
    /// digits): 1.500000000000150084744152700397…e-300.
    #[test]
    fn gamma_q_double_double_exponent_x_gt_708() {
        const TOL: f64 = 1e-14;
        check(
            "Q(7.9, 727.5238762030003)",
            gamma_q(7.9, 727.5238762030003),
            1.500_000_000_000_15e-300,
            TOL,
        );
    }

    /// `a < 1`, `1.1 ≤ x < a + 1`: Q comes from the continued fraction, not
    /// `1 − P` of the series, so it joins the small-shape branch (x < 1.1)
    /// with a step against the monotone direction of at most a few ε at
    /// x = 1.1 (4.5ε at a = 0.4600030617710667, checked between adjacent f64
    /// values either side of the seam). Truth: mpmath
    /// `gammainc(a, x, inf, regularized=True)` at 60 dps at the exact f64
    /// inputs: Q(0.4600030617710667, 1.3) = 0.09568592366288373398…,
    /// Q(0.999, 1.9) = 0.14933015391762217169…; P is `1 − Q` of the same.
    #[test]
    fn gamma_q_small_shape_seam_monotone() {
        const A: f64 = 0.460_003_061_771_066_7;
        let below = f64::from_bits(1.1f64.to_bits() - 1);
        let (q0, q1) = (gamma_q(A, below), gamma_q(A, 1.1));
        assert!(
            q1 - q0 <= 10.0 * f64::EPSILON * q1,
            "Q({A}, {below}) = {q0:e} steps up to {q1:e} at 1.1"
        );
        check(
            "Q(0.46, 1.3)",
            gamma_q(A, 1.3),
            0.095_685_923_662_883_73,
            4e-15,
        );
        check(
            "P(0.46, 1.3)",
            gamma_p(A, 1.3),
            0.904_314_076_337_116_3,
            4e-15,
        );
        check(
            "Q(0.999, 1.9)",
            gamma_q(0.999, 1.9),
            0.149_330_153_917_622_17,
            4e-15,
        );
    }

    /// Prefactor exponents past `GAMMA_DD_FROM` and `GAMMA_SMALL_DD_FROM`
    /// (reference rows, each off by 3e-14 to 1.5e-13 with one f64
    /// exponent). `Poisson(13).sf(310) = P(311, 13)` and
    /// `Poisson(1e8).cdf(99698096) = Q(99698097, 1e8)` (Temme).
    #[test]
    fn gamma_prefactor_large_exponent() {
        const TOL: f64 = 5e-15;
        for (a, x, want) in [
            (22.0, 2.091_651_809_252_147e-13, 1e-300),
            (30.0, 1.204_449_703_859_961_2e-9, 1.000_000_000_000_002e-300),
            (
                1.0,
                2.225_073_858_507_201_4e-308,
                2.225_073_858_507_201_4e-308,
            ),
            (311.0, 13.0, 9.562_060_174_973_896e-302),
        ] {
            check(&format!("P({a}, {x})"), gamma_p(a, x), want, TOL);
        }
        // Past |E| = 2048 the a < 8 exponent stays one f64: near 2⁵³ its
        // double-double low part reaches 1 and the log would be of `m ≤ 0`.
        for (a, x) in [
            (0.5, 2e16),
            (1.5, 1e17),
            (3.0, 1e18),
            (7.0, 5e16),
            (7.9, 1e18),
        ] {
            assert!(ln_gamma_q(a, x).is_finite(), "ln Q({a}, {x})");
        }
        check(
            "ln Q(7, 5e16)",
            ln_gamma_q(7.0, 5e16),
            -4.999_999_999_999_978e16,
            1e-15,
        );
        let q = gamma_q(99_698_097.0, 1e8);
        check("Q(99698097, 1e8)", q, 1.001_536_077_915_318_3e-200, TOL);
        #[cfg(feature = "dist")]
        {
            use crate::dist::continuous::ChiSquared;
            use crate::dist::{ContinuousCdf, ContinuousDensity};
            let c = ChiSquared::new(19.0).unwrap();
            let x = 2.287_605_949_981_957_5e-31;
            check("χ²(19).cdf", c.cdf(x), 1.000_000_000_000_000_4e-300, TOL);
            check(
                "χ²(19).pdf",
                c.density(x),
                4.152_813_118_918_024_6e-269,
                TOL,
            );
            // Subnormal `y = x/2`: the cdf's series term, and `x·e^{−x}` with
            // exponent −1417 below the rescale of `value_of_parts`.
            let c = ChiSquared::new(1.0).unwrap();
            check(
                "χ²(1).cdf",
                c.cdf(5e-324),
                1.773_504_888_603_627_4e-162,
                TOL,
            );
            let ln_sf = c.ln_sf(5e-324);
            check("χ²(1).ln_sf", ln_sf, -1.773_504_888_603_627_4e-162, TOL);
            let g = crate::dist::continuous::Gamma::new(2.0, 1.0).unwrap();
            let x = 2.225_073_858_507_201_4e-308;
            check(
                "Gamma(2).pdf",
                g.density(x),
                2.225_073_858_507_201_4e-308,
                TOL,
            );
            // Shape ≥ 1e4: the rounding of `β·x` alone would move these logs by
            // about 1e-12 (truth at scale 0.001 and 1000, whose 1/scale is
            // not the f64 rate: ~3e-13 of the error is that).
            let g = crate::dist::continuous::Gamma::new(106_818.605_733_862_98, 1000.0).unwrap();
            let l = g.ln_cdf(95.204_392_834_254_55);
            assert!((l + 685.743_818_236_369_2).abs() < 5e-13, "{l}");
            let g = crate::dist::continuous::Gamma::new(141_592.089_062_790_82, 0.001).unwrap();
            let l = g.ln_sf(155_735_943.456_726_2);
            assert!((l + 667.192_661_020_167).abs() < 5e-13, "{l}");
        }
        // Below the thresholds the f64 exponent stays: exact bits, each within
        // 3e-16 of the truth.
        #[cfg(feature = "bit-parity")]
        for (got, bits) in [
            (gamma_p(10.0, 8.0), 0x3fd2_22d4_014f_d2df_u64),
            (gamma_q(150.0, 160.0), 0x3fca_28eb_cad8_a20b),
            (gamma_q(20.0, 40.0), 0x3f27_1bbe_5c25_f826),
            (ln_gamma_p(2.5, 1e-4), 0xc038_3a15_da8a_8283),
        ] {
            assert_eq!(got.to_bits(), bits, "{got:e}");
        }
    }
}
