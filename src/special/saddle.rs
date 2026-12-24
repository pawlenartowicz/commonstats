//! Saddle-point forms of the densities and masses with large shapes.
//!
//! A density such as `x^{a−1}·e^{−x}/Γ(a)` taken as `exp` of a sum of logs
//! adds terms of size `a·|ln x|` whose total is `O(ln a)`, and keeps their
//! rounding, `ε·a·|ln x|` absolute. About the saddle point the exponent is a
//! deviance instead, `a·(e − ln(1 + e))` with `e` the relative distance from
//! the mode, formed without the large terms: DiDonato & Morris's `rlog1` in
//! the gamma and beta prefactors (`rcomp` of ACM TOMS 12(4), 1986, Algorithm
//! 654; `brcomp` of ACM TOMS 18(3), 1992, Algorithm 708), and Loader's `bd0`
//! in the discrete masses (C. Loader, "Fast and accurate computation of
//! binomial probabilities", 2000; R's `dbinom_raw`, `dpois_raw`). The
//! Stirling remainder `δ` supplies the rest of `ln Γ`.
//!
//! The discrete masses keep their exponent as a double-double (Dekker 1971),
//! so its size adds ≈ ε relative to `e^{exponent}` however large it is, where
//! one rounded f64 exponent carries `|exponent|·ε`. The error of the
//! exponent's own terms remains, a few ε: at a real `NegBinomial` size `r < 1`
//! the `−½·ln r` of `δ(r)` (354 at 1e-307) is cancelled against `f` before
//! rounding (`stirlerr_scaled`), where an f64 `δ(r)` kept 143ε relative at
//! 1e-307.
#![cfg_attr(not(feature = "dist"), allow(dead_code))]

use crate::dd::{
    Dd, LN2_HI, LN2_LO, dd_add, dd_mul, dd_neg, dd_scale, ln_dd, mul_large, quick_two_sum, two_sum,
};
use crate::math::{self, ROUND_INT};
use crate::special::elementary::{LN_SQRT_2PI, ln_gamma_1p, stirling_del};

/// `x − ln(1 + x)` for `x > −1`, at full relative precision near 0 where the
/// direct difference cancels. Range reduction as in DiDonato & Morris (1992)
/// `rlog1`: on `[−0.39, −0.18)` and `(0.18, 0.57]` the argument is shifted so
/// `1 + x = (3/4)·(1 + h)` or `(4/3)·(1 + h)` with `|h| < 0.19`, the constant
/// part going into `w1` (the scale is 3/4 rather than the published 0.7 so the
/// shift is exact in f64). The kernel `h − ln(1 + h) = 2r²/(1 − r) −
/// 2r³·Σ_{k≥0} r^{2k}/(2k + 3)`, `r = h/(h + 2)`, follows from
/// `ln(1 + h) = 2·atanh(r)`; `|r| < 0.11`, so ten terms reach f64 resolution.
pub(crate) fn rlog1(x: f64) -> f64 {
    if !(-0.39..=0.57).contains(&x) {
        return x - libm::log1p(x);
    }
    // −1/4 − ln(3/4) and 1/3 − ln(4/3).
    const W_LO: f64 = 0.037_682_072_451_780_93;
    const W_HI: f64 = 0.045_651_260_881_552_41;
    let (h, w1) = if x < -0.18 {
        let h = (x + 0.25) / 0.75;
        (h, W_LO - 0.25 * h)
    } else if x > 0.18 {
        let h = 0.75 * x - 0.25;
        (h, W_HI + h / 3.0)
    } else {
        (x, 0.0)
    };
    let r = h / (h + 2.0);
    let t = r * r;
    let mut s = 0.0;
    for k in (0..10).rev() {
        s = s * t + 1.0 / (2 * k + 3) as f64;
    }
    2.0 * t * (1.0 / (1.0 - r) - r * s) + w1
}

/// `e − ln(1 + e)` where `1 + e = p/q` and `e` is formed by the caller to full
/// relative precision: `rlog1(e)` for `|e| ≤ 0.6`, beyond it the direct
/// difference with `ln(p/q)` from `ln_ratio`, which no longer cancels.
fn rlog1_ratio(e: f64, p: f64, q: f64) -> f64 {
    if e.abs() > 0.6 {
        e - math::ln_ratio(p, q)
    } else {
        rlog1(e)
    }
}

/// `ln(1 + e) − e` for `e > −1`, where `1 + e = p/q` with `ln q = c ≤ 0`,
/// given `r = e/(2 + e)` and `inv_1mr = 1/(1 − r)` (formed by the caller).
/// For `e ∈ [−½, 1]` (`|r| ≤ ⅓`) by the series `−2r²/(1 − r) +
/// 2r³·Σ_{k≥0} r^{2k}/(2k + 3)` (from `ln(1 + e) = 2·atanh r`), which keeps
/// full relative precision as `e → 0`, where the direct difference cancels
/// (the difference loses at most ~2 bits outside it). Else `ln(1 + e)` is
/// `log1p(e)`, whose rounding of `1 + e` costs `~ε/(1 + e)`, or the caller's
/// `ln_1pe() = ln p − c`, which costs `~ε·(|ln p| + |c|)` and holds where
/// `1 + e` leaves the f64 range: the first while `(1 + e)·(1 − c) ≥ 2`.
pub(crate) fn log1pmx(r: f64, inv_1mr: f64, e: f64, c: f64, ln_1pe: impl FnOnce() -> f64) -> f64 {
    // NaN takes this branch.
    if !(-1.0 / 3.0..=1.0 / 3.0).contains(&r) {
        let ln_1pe = if (1.0 + e) * (1.0 - c) >= 2.0 {
            libm::log1p(e)
        } else {
            ln_1pe()
        };
        return ln_1pe - e;
    }
    // 1/(2k + 3), k = 0..17.
    const INV_ODD: [f64; 18] = [
        1.0 / 3.0,
        1.0 / 5.0,
        1.0 / 7.0,
        1.0 / 9.0,
        1.0 / 11.0,
        1.0 / 13.0,
        1.0 / 15.0,
        1.0 / 17.0,
        1.0 / 19.0,
        1.0 / 21.0,
        1.0 / 23.0,
        1.0 / 25.0,
        1.0 / 27.0,
        1.0 / 29.0,
        1.0 / 31.0,
        1.0 / 33.0,
        1.0 / 35.0,
        1.0 / 37.0,
    ];
    let t = r * r;
    // Terms kept: the least `n` with `t^n < 1e-17` over each band of `t`
    // (`t ≤ 1/9`).
    let n = if t < 1e-6 {
        3
    } else if t < 1.5e-3 {
        6
    } else if t < 0.0123 {
        9
    } else if t < 0.038 {
        12
    } else {
        18
    };
    let mut s = 0.0;
    for &c in INV_ODD[..n].iter().rev() {
        s = s * t + c;
    }
    2.0 * t * (r * s - inv_1mr)
}

/// `−a·(e − ln(1 + e))`, `1 + e = x/a`, for `a > 0`, `x > 0` normal: the
/// `x`-dependent exponent of `x^a·e^{−x}/Γ(a) = √(a/2π)·e^{this − δ(a)}`
/// (DiDonato & Morris 1986, `rcomp`), where `−x + a·ln x − ln Γ(a)` would
/// keep the `a·ε` rounding of its terms. `e = (x − a)/a` is exact to ε
/// relative (Sterbenz on `[a/2, 2a]`).
pub(crate) fn gamma_saddle_dev(a: f64, x: f64) -> f64 {
    let e = (x - a) / a;
    -a * rlog1_ratio(e, x, a)
}

/// `λ = a − (a+b)·x`, the distance of `x` below the beta mean `a/(a+b)` in
/// units of `1/(a+b)`, from the smaller of `x` and `y = 1 − x`, which is the
/// one held to relative precision (the other is `1 −` it, rounded to ε/2
/// absolute): `(a+b)·y − b` where `y < x`, else `a − (a+b)·x`. Choosing by
/// `a > b` instead would form λ from the rounded one on the side of ½
/// opposite the mean: at `a ≈ b ≥ 1e32` and `x` one ulp below ½, `1 − y`
/// rounds to ½ and λ to 0, and `Beta(1e35, 1e35).sf(0.49999999999999994)`
/// gives ½ for ≈ 1.
/// Where `a + b` overflows, `(a+b)·t` is formed as `2·((a/2 + b/2)·t)`
/// (`t ≤ ½`, so the product stays in range).
pub(crate) fn beta_lambda(a: f64, b: f64, x: f64, y: f64) -> f64 {
    let s = a + b;
    let times = |t: f64| {
        if s.is_finite() {
            s * t
        } else {
            2.0 * ((0.5 * a + 0.5 * b) * t)
        }
    };
    if y < x { times(y) - b } else { a - times(x) }
}

/// An argument of the incomplete beta as double-doubles: `x`, `y = 1 − x` and
/// `λ = a − (a + b)·x`. One f64 `λ` is off by up to `a·ε/2`, which moves a tail,
/// whose sd in `λ` is about `√a`, by about `√a·ε` relative: 1e-12 at
/// `a = b = 6e5`, 5e-10 at 5e9. All three are kept because each is small
/// somewhere the other two are not. Needs `a + b < 1e290` (`two_prod`).
#[derive(Clone, Copy)]
pub(crate) struct BetaPoint {
    pub(crate) x: Dd,
    pub(crate) y: Dd,
    pub(crate) lambda: Dd,
}

impl BetaPoint {
    /// From f64 `x` and `y`, the smaller one taken as exact, as `beta_lambda`.
    pub(crate) fn new(a: Dd, b: Dd, x: f64, y: f64) -> Self {
        let s = dd_add(a, b);
        if y < x {
            Self {
                x: two_sum(1.0, -y),
                y: (y, 0.0),
                lambda: dd_add(dd_scale(s, y), dd_neg(b)),
            }
        } else {
            Self {
                x: (x, 0.0),
                y: two_sum(1.0, -x),
                lambda: dd_add(a, dd_neg(dd_scale(s, x))),
            }
        }
    }
    /// The same point for `I_y(b, a)`.
    pub(crate) fn swap(self) -> Self {
        Self {
            x: self.y,
            y: self.x,
            lambda: dd_neg(self.lambda),
        }
    }
    /// `a·rlog1(−λ/a) + b·rlog1(λ/b)`, minus the exponent of
    /// `beta_saddle_dev`, as `bd0(a, (a + b)·x) + bd0(b, (a + b)·y)`.
    /// Where the smaller argument leaves the products subnormal it is the f64
    /// form, which takes `ln x` itself.
    pub(crate) fn deviance(self, a: f64, b: f64) -> Dd {
        if self.x.0.min(self.y.0) < 1e-290 {
            let e = beta_saddle_dev(a, b, self.x.0, self.y.0, self.lambda.0);
            return (-e, 0.0);
        }
        let s = two_sum(a, b);
        // Near the mean `(a + b)·t` is taken as `a − λ`: λ has the digits of a
        // count above 2⁵³, which the f64 `a` has not.
        let dev = |a: f64, t: Dd, lambda: Dd| {
            let m = if lambda.0.abs() < 0.5 * a {
                dd_add((a, 0.0), dd_neg(lambda))
            } else {
                dd_mul(s, t)
            };
            bd0((a, 0.0), m)
        };
        let (da, db) = (
            dev(a, self.x, self.lambda),
            dev(b, self.y, dd_neg(self.lambda)),
        );
        // Past 1e3 the value is 0 and only its log is read, to ε relative; a
        // low part could reach 1 there, and `dd_add` of an infinity is NaN.
        let f = da.0 + db.0;
        if f > 1e3 {
            return (f, 0.0);
        }
        dd_add(da, db)
    }
}

/// `−a·rlog1(−λ/a) − b·rlog1(λ/b)`, `λ = beta_lambda(a, b, x, y)`: the
/// `x`-dependent exponent of `x^a·y^b/B(a,b) = √(ab/((a+b)·2π))·e^{this −
/// bcorr(a,b)}` for `min(a, b) ≥ 8` (DiDonato & Morris 1992, `brcomp`):
/// `x/x₀ = 1 − λ/a` and `y/y₀ = 1 + λ/b` about the mean `x₀ = a/(a+b)`,
/// so no large logarithms are formed and cancel.
pub(crate) fn beta_saddle_dev(a: f64, b: f64, x: f64, y: f64, lambda: f64) -> f64 {
    let (x0, y0) = math::shares(a, b);
    let u = rlog1_ratio(-lambda / a, x, x0);
    let v = rlog1_ratio(lambda / b, y, y0);
    -(a * u + b * v)
}

/// Stirling error `δ(x) = lnΓ(x+1) − [(x+½)·ln x − x + ½·ln 2π]` for `x > 0`
/// (Loader's `stirlerr`; it is `stirling_del(x)`, since `lnΓ(x+1) = ln x +
/// lnΓ(x)`). `stirling_del` from 8, where its fit holds; integers 1–7 from a
/// table (mpmath); other `x < 8` (a real `NegBinomial` size) as the `ln_gamma`
/// difference itself, whose terms are ≤ 17 for `x ≥ 1e-7`, so ≈ 4e-15
/// absolute. Below, the result is ≈ `−½·ln x` (354 at `x = 1e-307`) and keeps
/// ε relative to that, ε·|ln x|/4 absolute; `binom_saddle` takes `x < 1`
/// through `stirlerr_scaled` instead.
pub(crate) fn stirlerr(x: f64) -> f64 {
    const SMALL: [f64; 8] = [
        0.0,
        0.081_061_466_795_327_26,
        0.041_340_695_955_409_3,
        0.027_677_925_684_998_34,
        0.020_790_672_103_765_093,
        0.016_644_691_189_821_193,
        0.013_876_128_823_070_748,
        0.011_896_709_945_891_77,
    ];
    if x >= 8.0 {
        return stirling_del(x);
    }
    let i = x as u32;
    if i >= 1 && f64::from(i) == x {
        SMALL[i as usize & 7]
    } else {
        crate::special::ln_gamma(x + 1.0) - (x + 0.5) * math::log(x) + x - LN_SQRT_2PI
    }
}

/// `δ(x) + ½·ln x = lnΓ(1+x) − x·ln x + x − ½·ln 2π` for `0 < x < 1`: the
/// Stirling error without its `−½·ln x`, which `binom_saddle` cancels against
/// the factor `x` of `f` instead. Every term is below 1, so ≈ 2ε absolute at
/// any `x`, where `stirlerr` keeps ε·|ln x|/4.
fn stirlerr_scaled(x: f64) -> f64 {
    ln_gamma_1p(x) - x * math::log(x) + x - LN_SQRT_2PI
}

/// `v = hi + lo`, `hi` the leading 26 bits (the low 27 cleared), so a product
/// of two such `hi`, or of one with a short constant, is exact.
#[inline(always)]
fn split(v: f64) -> (f64, f64) {
    let hi = f64::from_bits(v.to_bits() & !0x07FF_FFFF);
    (hi, v - hi)
}

/// `ln c` as `hi + lo`, `hi` a multiple of 2⁻²⁸, for the 32 numbers
/// `c ∈ [45/64, 45/32)` with 5 fraction bits, in order. Printed by
/// `scripts/gen_ln_table.py`.
const LN_C: [(f64, f64); 32] = [
    (-0.3522205948829651, 1.293612988778482e-09),
    (-0.33024168759584427, 7.252674125194204e-10),
    (-0.3087354823946953, 7.450820122999799e-10),
    (-0.28768207132816315, -1.1236177804665627e-09),
    (-0.26706278696656227, 1.7175170248254768e-09),
    (-0.2468600794672966, 1.535770802457155e-09),
    (-0.22705744951963425, -1.115711838032441e-09),
    (-0.20763936638832092, 1.6100764212361214e-09),
    (-0.18859117105603218, 1.2484821584272092e-09),
    (-0.16989903524518013, -1.550217342895542e-09),
    (-0.15154989808797836, -3.922257480358044e-11),
    (-0.133531391620636, -1.0038866368182186e-09),
    (-0.11583181470632553, -8.187961740932607e-10),
    (-0.09844007343053818, 6.172856575873458e-10),
    (-0.08134564012289047, 6.68938066524767e-10),
    (-0.06453851982951164, -1.3080595292168691e-09),
    (-0.04800922051072121, 1.3243605989130354e-09),
    (-0.0317486971616745, -1.1529058016452775e-09),
    (-0.01574835553765297, -1.430486199247198e-09),
    (0.0, 0.0),
    (0.030771657824516296, 8.422373919843094e-10),
    (0.0606246218085289, 7.905942434121756e-12),
    (0.08961215987801552, -1.188328385568525e-09),
    (0.11778303608298302, -4.2659956242897933e-10),
    (0.14518200978636742, 5.8130480900099126e-11),
    (0.17185025662183762, 3.0482160637330206e-10),
    (0.19782574474811554, -1.4181956591882091e-09),
    (0.2231435514986515, -1.8444174875030647e-10),
    (0.2478361651301384, -1.2255571404361942e-09),
    (0.2719337157905102, -3.068684187806352e-10),
    (0.295464213937521, -1.043685104448279e-09),
    (0.31845373287796974, -1.759435126011042e-09),
];

/// Deviance term `bd0(x, m) = x·ln(x/m) + m − x ≥ 0` (Loader 2000) as a
/// double-double, for double-doubles `x ≥ 0`, `m > 0`, so that neither is
/// rounded before the cancellation.
///
/// With `c` the quotient `x/m` rounded to 5 fraction bits (Tang's
/// table-driven logarithm, ACM TOMS 16(4), 1990), `ρ = x − m·c` and
/// `v = ρ/(x + m·c)`, `|v| ≤ 2⁻⁷`,
/// `bd0 = [x·ln c − (m·c − m)] + ρ·v + 2x·(v³/3 + v⁵/5 + …)`.
/// Near `x = m`, `c = 1` and the bracket is exactly 0: Loader's series. The
/// first two terms keep ≈ 2⁻⁶⁸ relative to themselves; the series is f64 and
/// at most `|v|/3` of `ρ·v`, so the error is below `ε·bd0/50`. No product
/// needs a full `two_prod`: `c`, the `hi` of `ln c` and `v_hi` are
/// short.
///
/// `hi` is the sum of the f64 terms, formed first, and `lo` (a few ε·`hi`, not
/// normalized) all that it left out, so a caller's `exp(hi)` need not wait for
/// `lo`.
///
/// Where `x/m` is near overflow (`m` near or below the smallest normal f64) the
/// logarithm is `ln x − ln m` from `ln_dd`. Where `x/m` is subnormal or `x + m ≥
/// 1e290`, it is the f64 `bd0_f64`.
pub(crate) fn bd0(x: Dd, m: Dd) -> Dd {
    // Bits of an f64 below its first 5 fraction bits.
    const REST: u32 = 52 - 5;
    if x.0 == 0.0 {
        return m;
    }
    let q = x.0 / m.0;
    let s = x.0 + m.0;
    if !(f64::MIN_POSITIVE..8e307).contains(&q) || s >= 1e290 {
        if q >= 8e307 && s < 1e290 && m.0 > 0.0 {
            let l = dd_add(ln_dd(x), dd_neg(ln_dd(m)));
            return dd_add(dd_mul(l, x), dd_add(m, dd_neg(x)));
        }
        return (bd0_f64(x.0, m.0, (x.0 - m.0) + (x.1 - m.1)), 0.0);
    }
    // c = 2^k·c', c' ∈ [45/64, 45/32) the entry of LN_C.
    let c_bits = (q.to_bits() + (1 << (REST - 1))) >> REST << REST;
    let c = f64::from_bits(c_bits);
    let i = c_bits as i64 - 0.703_125_f64.to_bits() as i64;
    let (tab_hi, tab_lo) = LN_C[(i >> REST) as usize & 31];
    // `(i >> 52) as f64`, without waiting for the previous call's result.
    let k = f64::from_bits((ROUND_INT.to_bits() as i64 + (i >> 52)) as u64) - ROUND_INT;
    // ln c = l_hi + l_lo, the first sum exact.
    let (l_hi, l) = split(k * LN2_HI + tab_hi);
    let l_lo = l + (k * LN2_LO + tab_lo);

    let (m_hi, m_lo) = split(m.0);
    let mc = m.0 * c;
    let mc_lo = ((m_hi * c - mc) + m_lo * c) + m.1 * c;
    // Exact (Sterbenz).
    let rho = x.0 - mc;
    let rho_lo = x.1 - mc_lo;
    let s = x.0 + mc;
    let inv = 1.0 / s;
    let rho_f = rho + rho_lo;
    let v = rho_f * inv;
    let v2 = v * v;
    let series =
        2.0 * x.0 * v * v2 * (1.0 / 3.0 + v2 * (1.0 / 5.0 + v2 * (1.0 / 7.0 + v2 * (1.0 / 9.0))));
    let r = rho_f * v + series;

    // The bracket; x.1·ln c is left out: x.1 ≠ 0 (x > 2⁵³) with c ≠ 1 is
    // bd0 > 1e11, where x.1 is below its rounding.
    let g = two_sum(mc, -m.0);
    let (x_hi, x_lo) = split(x.0);
    let a = two_sum(x_hi * l_hi, -g.0);
    let a_lo = a.1 + (x_lo * l_hi + x.0 * l_lo - (g.1 + (mc_lo - m.1)));
    let a = quick_two_sum(a.0, a_lo);
    let h = two_sum(a.0, r);

    // ρ·v + series − r, with v = v_hi + v_lo.
    let (v_hi, _) = split(v);
    let (s_h, s_l) = split(s);
    let s_lo = ((2.0 * x.0 - s) - rho) + (x.1 + mc_lo);
    let v_lo = ((rho - v_hi * s_h) + (rho_lo - v_hi * s_lo - v_hi * s_l)) * inv;
    let (rho_h, rho_l) = split(rho);
    let w_lo = (rho_l * v_hi + rho_lo * v_hi) + rho_f * v_lo;
    let r_lo = (rho_h * v_hi - r) + (w_lo + series);
    (h.0, (h.1 + a.1) + r_lo)
}

/// Loader's f64 `bd0(x, m)` with `d = x − m`: the series of `bd0` for
/// `|d| < 0.1·(x + m)` (≈ ε relative), else `x·ln(x/m) − d` (≈ 20ε), with
/// `ln(x/m)` from `ln_ratio`.
pub(crate) fn bd0_f64(x: f64, m: f64, d: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    // Halved sums: `x + m` and `2·x·v` overflow for x > MAX/2; halving is exact.
    let h = x / 2.0 + m / 2.0;
    if d.abs() < 2.0 * (0.1 * h) {
        let v = (d / 2.0) / h;
        let v2 = v * v;
        let mut s = d * v;
        let mut ej = x * (2.0 * v);
        let mut j = 3.0;
        // |v| < 0.1: each term is < 1% of the last, ≤ 8 terms to converge.
        for _ in 0..20 {
            ej *= v2;
            let s1 = s + ej / j;
            if s1 == s || s1.is_nan() {
                return s;
            }
            s = s1;
            j += 2.0;
        }
        return s;
    }
    x * math::ln_ratio(x, m) - d
}

/// `(δ(n) − δ(a) − δ(b), f)` of [`binom_saddle`] for `a, b > 0`, `n = a + b`,
/// with `x < 1` left out of both `δ` and `f` (`stirlerr_scaled`).
fn binom_saddle_base(a: f64, b: f64) -> (f64, f64) {
    let n = a + b;
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    let f = if hi >= 1.0 {
        // 2π·lo'·hi/n = 2π·lo'/(1 + lo/hi): no overflow for either order.
        core::f64::consts::TAU * lo.max(1.0) / (1.0 + lo / hi)
    } else {
        core::f64::consts::TAU / n.max(1.0)
    };
    let del = |x: f64| {
        if x < 1.0 {
            stirlerr_scaled(x)
        } else {
            stirlerr(x)
        }
    };
    (del(n) - del(a) - del(b), f)
}

/// `ln[Γ(a+b+1)/(Γ(a+1)·Γ(b+1)) · s^a·(1−s)^b]` for real `a, b ≥ 0` and `s ∈
/// (0, ½]`: the binomial log pmf of `a` successes in `n = a + b` trials, with
/// `1 − s` taken as exact, in Loader's saddle-point form (R's `dbinom_raw`),
/// as `(E, f)` with the log pmf `E − ½·ln f`:
/// `E = δ(n) − δ(a) − δ(b) − bd0(a, n·s) − bd0(b, n·(1−s))` (`δ` =
/// `stirlerr`) a double-double and `f = 2π·a·b/n`. No term is of size
/// `n·ln n`, where a sum of log-gammas keeps ≈ ε·n·ln n. `n·s` and `n·(1−s)`
/// are double-doubles (`binom_dev`), so near the mode `a − n·s`, only ≈ √n,
/// keeps its digits. `a = 0` / `b = 0` are `E = b·ln(1−s)` / `a·ln s`, `f =
/// 1`. For `n ≥ 1e290` `E` is f64. An
/// argument `x < 1` (a real `NegBinomial` size) is left out of both `δ(x) ≈
/// −½·ln x` and `f`, which cancel (`stirlerr_scaled`): `f = 2π·a'·b'/n'`, `x'
/// = max(x, 1)`, and `E − ½·ln f` is unchanged.
// Inlined, with `f` written through a pointer, so that `E` comes back in
// registers: the callers' 16-byte reload of a returned `E` from its two 8-byte
// stores blocks store forwarding.
#[inline(always)]
pub(crate) fn binom_saddle(a: f64, b: f64, s: f64) -> (Dd, f64) {
    let mut f = 1.0;
    let e = binom_saddle_ef(a, b, s, &mut f);
    (e, f)
}

/// `E` of [`binom_saddle`], with its `f` stored in `f`.
fn binom_saddle_ef(a: f64, b: f64, s: f64, f: &mut f64) -> Dd {
    if a == 0.0 {
        *f = 1.0;
        return mul_large(ln_dd(two_sum(1.0, -s)), b);
    }
    if b == 0.0 {
        *f = 1.0;
        return mul_large(ln_dd((s, 0.0)), a);
    }
    let n = a + b;
    let (delta, f0) = binom_saddle_base(a, b);
    *f = f0;
    if n >= 1e290 {
        let d = a - n * s;
        let e = delta - bd0_f64(a, n * s, d) - bd0_f64(b, n * (1.0 - s), -d);
        return (e, 0.0);
    }
    binom_dev(delta, (a, 0.0), (b, 0.0), s)
}

/// `delta − bd0(a, n·s) − bd0(b, n·(1 − s))`, `n = a + b`, with the
/// `lo` not normalized (as in [`bd0`]).
pub(super) fn binom_dev(delta: f64, a: Dd, b: Dd, s: f64) -> Dd {
    let n = two_sum(a.0, b.0);
    let n_lo = n.1 + (a.1 + b.1);
    // n·s, without the overflow of `two_prod`'s split: n can be any `NegBinomial` size.
    let ((n_h, n_l), (s_h, s_l)) = (split(n.0), split(s));
    let p = n.0 * s;
    let p_lo = ((n_h * s_h - p) + n_h * s_l + n_l * s_h) + n_l * s_l;
    let m1 = (p, p_lo + n_lo * s);
    let h = n.0 - m1.0;
    let m2 = (h, ((n.0 - h) - m1.0) + (n_lo - m1.1));
    let (da, db) = (bd0(a, m1), bd0(b, m2));
    let e = two_sum(delta, -da.0);
    let f = two_sum(e.0, -db.0);
    if f.0 == f64::NEG_INFINITY {
        return (f.0, 0.0);
    }
    (f.0, (e.1 + f.1) - (da.1 + db.1))
}

/// [`binom_saddle`] for counts above 2⁵³, given as double-doubles (`dd_int`):
/// `d = a − n·s` is formed from the exact counts, since there one unit of `k`
/// moves the mass by up to 1e-7 relative. Elsewhere the counts enter with their
/// own relative rounding, which costs at most `|E|·ε/4`.
pub(crate) fn binom_saddle_dd(a: Dd, b: Dd, s: f64) -> (Dd, f64) {
    if a.0 == 0.0 {
        return (dd_mul(ln_dd(two_sum(1.0, -s)), b), 1.0);
    }
    if b.0 == 0.0 {
        return (dd_mul(ln_dd((s, 0.0)), a), 1.0);
    }
    let (delta, f) = binom_saddle_base(a.0, b.0);
    (binom_dev(delta, a, b, s), f)
}

/// The binomial log pmf of `binom_saddle`, `E − ½·ln f`, as one f64: its
/// absolute error is ≈ ε·(1 + |result|).
pub(crate) fn ln_binom_saddle(a: f64, b: f64, s: f64) -> f64 {
    let (e, f) = binom_saddle(a, b, s);
    e.0 + (e.1 - 0.5 * math::log(f))
}

#[cfg(test)]
mod tests {
    use super::{bd0, bd0_f64};
    use crate::dd::{Dd, ln_dd, two_sum};

    #[test]
    fn bd0_no_hang_at_huge_x() {
        let t = std::time::Instant::now();
        let v = bd0_f64(f64::MAX, 1.0, f64::MAX - 1.0);
        assert!(t.elapsed().as_millis() < 50 && !v.is_nan(), "{v}");
        assert!(bd0_f64(f64::NAN, 1.0, 0.5).is_nan());
    }

    /// `ln_dd` and `bd0` against mpmath at 60 digits, `hi + lo` compared as
    /// the rounded difference to a double-double truth `(t_hi, t_lo)`. `bd0`
    /// with `c = 1` and `c ≠ 1`, at a hypergeometric far-tail term (21805,
    /// 17393) where the f64 form is 5e3·ε off.
    #[test]
    fn double_double_matches_mpmath() {
        let close = |got: Dd, want: Dd, tol: f64| {
            let err = (got.0 - want.0) + (got.1 - want.1);
            assert!(
                err.abs() <= tol * f64::EPSILON,
                "got {got:?}, want {want:?}, err {err:e}"
            );
        };
        for (q, want) in [
            (
                (0.1, 0.0),
                (-2.302_585_092_994_045_5, -1.715_024_362_805_798_5e-16),
            ),
            (
                two_sum(1.0, -1e-9),
                (-1.000_000_000_500_000_1e-9, 7.427_230_737_157_087e-26),
            ),
            (
                (1.253_665_267_636_405_5, 0.0),
                (0.226_071_474_868_713_6, -2.418_547_968_851_974_2e-18),
            ),
            (
                (1e300, 0.0),
                (690.775_527_898_213_7, 2.374_766_002_880_024_3e-14),
            ),
        ] {
            close(ln_dd(q), want, 1e-3 * want.0.abs());
        }
        for (x, m, want) in [
            (
                21_805.0,
                17_393.0,
                (517.488_509_512_298_8, 4.106_980_399_990_738e-15),
            ),
            (
                81_853.0,
                86_265.0,
                (114.799_494_162_370_32, -1.458_899_993_057_282_2e-15),
            ),
            (
                30_000.0,
                33_000.0,
                (140.694_605_870_254_2, -8.821_075_843_279_108e-15),
            ),
            (
                1.0,
                700.0,
                (692.448_919_664_956_6, -3.849_689_047_928_307_5e-14),
            ),
            (
                1.0,
                1e-300,
                (689.775_527_898_213_7, 2.367_009_617_670_983_2e-14),
            ),
            (
                1.0,
                5.592e-309,
                (708.777_456_730_228_6, 5.676_797_649_629_793e-14),
            ),
            (
                3.0,
                1e-320,
                (2_210.777_559_538_926, -1.504_745_716_958_625_7e-13),
            ),
            (
                3_930.374_601_443_792,
                2_237.110_122_637_024,
                (521.697462244456, 2.3536166736411954e-14),
            ),
            (
                1e6,
                1e6 + 10.0,
                (4.999_966_666_916_665e-5, -2.139_387_760_777_603_5e-21),
            ),
        ] {
            close(bd0((x, 0.0), (m, 0.0)), want, 0.05);
        }
        // The largest share of the f64 series in a value that still matters.
        let want = (748.137_424_233_596_8, 1.342_244_436_229_635_5e-14);
        close(bd0((2.4e7, 0.0), (2.419e7, 0.0)), want, 15.0);
    }
}
