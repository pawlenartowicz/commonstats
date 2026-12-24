//! The prefactor `x^a·y^b/B(a, b)` of the incomplete beta and its constants.
use super::gamma::{rgamma_small, rgamma_sum};
use super::parts::{Expo, POW_SWITCH, prod_err};
use crate::dd::{Dd, dd_add, dd_neg};
use crate::math::{self, TWO_64, positive_normal};
use crate::special::elementary::{LN_SERIES_CUTOFF, algdiv, bcorr, ln_beta, stirling_del};
use crate::special::saddle::{BetaPoint, beta_saddle_dev, binom_saddle, rlog1};

/// `Γ(a + b)/Γ(b)` for `0 < a ≤ 1`, `b > 0`.
pub(super) fn gamma_sum_ratio(a: f64, b: f64) -> f64 {
    if b < 8.0 {
        rgamma_small(b) / rgamma_sum(a, b)
    } else {
        math::exp(-algdiv(a, b))
    }
}

/// Largest `|E|` at which the exponent `E = −a·rlog1(−λ/a) − b·rlog1(λ/b) −
/// bcorr(a, b)` of `brcomp`'s `min(a, b) ≥ 8` branch stays one f64. That f64
/// carries up to 4ε·|E|, plus about ε·|λ| from the rounding of `λ`, measured on
/// the reference values against the double-double `E`: with `|λ| ≤ 20`, the first
/// row off by more than 5e-15 is at |E| = 11.6. Past it, up to |E| = 1e3 (the
/// range of `bd0`'s double-double form, where the low part stays below 1.2e-13
/// and `1 + lo` positive), `E` is a double-double, Loader's
/// binomial exponent `δ(a + b) − δ(a) − δ(b) − bd0(a, (a + b)·x) − bd0(b,
/// (a + b)·y)` (`binom_saddle`), with `(a + b)·x` and `λ` exact. With both
/// shapes ≥ `SHAPE_DD_FROM` it is a double-double at any size.
const BETA_DD_FROM: f64 = 11.0;

/// Smaller shape from which the kernel and the beta prefactor hold the
/// argument and the exponent as double-doubles; below it the rounding of an
/// f64 `λ` costs at most about 1e-13 relative.
const SHAPE_DD_FROM: f64 = 1e4;

/// Whether `beta_reg_kernel` and `brcomp` form a `BetaPoint`: both shapes from `SHAPE_DD_FROM` up,
/// and none past 1e290, where its double-double products overflow.
pub(crate) fn shapes_take_dd(a: f64, b: f64) -> bool {
    a.min(b) >= SHAPE_DD_FROM && a.max(b) < 1e290
}

/// What [`brcomp`] needs of the shapes alone, so that a distribution forms it once; see
/// [`beta_const`].
pub(crate) type BetaConst = (f64, f64);

/// `(scale, c)` of the prefactor `x^a·y^b/B(a, b)`, in the form of `brcomp`'s branch for the
/// shapes. Both ≥ 8: `√(ab/(a + b)/2π)` and `bcorr(a, b)`. Both < 8: `1/B(a, b)` and 0.
/// Otherwise `1/Γ(s)` and the `ρ` of `brcomp_small`, `s` the smaller shape. Symmetric in `a` and
/// `b` up to rounding.
pub(crate) fn beta_const(a: f64, b: f64) -> BetaConst {
    let (s, big) = (a.min(b), a.max(b));
    if s >= 8.0 {
        let scale = math::sqrt(b * math::shares(a, b).0 / (2.0 * core::f64::consts::PI));
        (scale, bcorr(a, b))
    } else if big < 8.0 {
        // The larger factor over the sum first: with both shapes tiny the
        // product `1/Γ(a)·1/Γ(b) ≈ ab` would go subnormal (or to 0, leaving
        // the log form's ~700ε) before the division by `1/Γ(a + b) ≈ a + b`
        // brings it back (1e-5 relative at `a = 1e-300`, `b = 1e-20`).
        let (ra, rb) = (rgamma_small(a), rgamma_small(b));
        (ra.min(rb) * (ra.max(rb) / rgamma_sum(a, b)), 0.0)
    } else {
        let h = s / big;
        let rho = (s - 0.5) * libm::log1p(h)
            - big * rlog1(h)
            - (stirling_del(big) - stirling_del(big + s));
        (rgamma_small(s), rho)
    }
}

/// Stands for a constant not formed yet: no scale is negative. Not an `Option`, which is read back
/// from memory right after it is written and costs a distribution built for one call about 90 cycles.
pub(crate) const NO_CONST: BetaConst = (-1.0, 0.0);

/// `k`, or `beta_const(a, b)` for `NO_CONST`.
pub(crate) fn const_or_new(k: BetaConst, a: f64, b: f64) -> BetaConst {
    if k.0 < 0.0 { beta_const(a, b) } else { k }
}

/// The log of `k`, or of `beta_const(a, b)` for `NO_CONST`, as one factor:
/// `ln √(ab/((a + b)·2π)) − bcorr(a, b)` for both shapes ≥ 8, `−ln B(a, b)` for
/// both < 8, else `−ln B(a, b) − s·ln S`, `s < 8 ≤ S` the shapes.
#[cfg_attr(not(feature = "dist"), allow(dead_code))]
pub(crate) fn ln_beta_const(k: BetaConst, a: f64, b: f64) -> f64 {
    let (scale, c) = const_or_new(k, a, b);
    math::log(scale) + if a.min(b) >= 8.0 { -c } else { c }
}

/// `brcomp` for `min(a, b) ≥ 8` with its exponent as one f64 at any size,
/// from the caller's `λ`. For a caller whose `λ` is more precise than one
/// formed from the smaller of `x`, `y` (`FisherF`'s density forms it from the
/// F variate, while its `y` and `z` are each rounded): the double-double
/// exponent of `brcomp` takes that argument as exact, so a rounded one moves
/// `λ` by `(a + b)·ε` times it (1.4e-12 relative at `F(9e5, 1e5).pdf(1.19)`).
#[cfg_attr(not(feature = "dist"), allow(dead_code))]
pub(crate) fn brcomp_saddle(a: f64, b: f64, x: f64, y: f64, lambda: f64) -> (f64, f64) {
    let (scale, corr) = beta_const(a, b);
    (scale, beta_saddle_dev(a, b, x, y, lambda) - corr)
}

/// [`brcomp`] for `min(a, b) ≥ 8` at a double-double point.
pub(super) fn brcomp_exact(a: f64, b: f64, point: BetaPoint) -> (f64, f64) {
    let (scale, corr) = beta_const(a, b);
    let v = dd_neg(dd_add(point.deviance(a, b), (corr, 0.0)));
    (scale * (1.0 + v.1), v.0)
}

/// `(scale, expo)` with `x^a·y^b/B(a,b) = scale·e^{expo}`, `y = 1 − x`
/// (DiDonato & Morris 1992, `brcomp`). For
/// `min(a, b) ≥ 8` it is `√(ab/(a+b))/√(2π)·exp(−a·rlog1(−λ/a) − b·rlog1(λ/b)
/// − bcorr(a, b))`: `x/x₀ = 1 − λ/a` and `y/y₀ = 1 + λ/b` about the mean
/// `x₀ = a/(a+b)`, so no large logarithms are formed and cancel. Past
/// `|E| = BETA_DD_FROM` that exponent is a double-double, whose low part goes
/// into the scale as `1 + lo`. Otherwise `brcomp_small`, which skips `pow`
/// without `use_pow` (the caller takes only its log, see `beta_reg_kernel`);
/// where its scale leaves the normal range (the value is then below `e^{40}`
/// times the smallest normal) or an argument
/// raised to the smaller shape is 0 (`ln 0 = −∞` gives 0),
/// `e^{a·ln x + b·ln y − ln B(a,b)}`, whose log keeps ~ε relative.
///
/// Of `x` and `y`, one ≤ 0.375 is taken as exact and the other as `1 −` it,
/// its log by `log1p`; that complement is also kept as `hi·(1 + c)`, `hi` its
/// rounded value and `c` the exact residual (Fast2Sum, as `1 >` the operand),
/// for `brcomp_small`'s `pow`: `(1 − x)^b` from `1 − x` rounded would carry
/// `b·ε`, 1e-11 at the t distribution's `b = df/2 = 1e5`.
/// `k` is `beta_const(a, b)` where the caller has it stored, else `NO_CONST`.
pub(crate) fn brcomp(
    k: BetaConst,
    a: f64,
    b: f64,
    x: f64,
    y: f64,
    lambda: f64,
    use_pow: bool,
) -> (f64, f64) {
    if a.min(b) >= 8.0 {
        if shapes_take_dd(a, b) {
            return brcomp_exact(a, b, BetaPoint::new((a, 0.0), (b, 0.0), x, y));
        }
        let (scale, corr) = const_or_new(k, a, b);
        let e = beta_saddle_dev(a, b, x, y, lambda) - corr;
        if !(BETA_DD_FROM..=1e3).contains(&e.abs()) || a.max(b) >= 1e290 {
            return (scale, e);
        }
        // Loader's binomial exponent at `s` = the smaller argument, taken as
        // exact (as `beta_lambda` does); the caller's `λ` is not read.
        let (v, _) = if x <= y {
            binom_saddle(a, b, x)
        } else {
            binom_saddle(b, a, y)
        };
        return (scale * (1.0 + v.1), v.0);
    }
    let (xs, ys) = if x <= 0.375 {
        let (hi, c) = complement_of(y, x);
        ((x, 0.0, math::log(x)), (hi, c, libm::log1p(-x)))
    } else if y <= 0.375 {
        let (hi, c) = complement_of(x, y);
        ((hi, c, libm::log1p(-y)), (y, 0.0, math::log(y)))
    } else {
        ((x, 0.0, math::log(x)), (y, 0.0, math::log(y)))
    };
    let k = const_or_new(k, a, b);
    brcomp_small(k, a, b, xs, ys, use_pow)
        .unwrap_or_else(|| (1.0, a * xs.2 + b * ys.2 - ln_beta(a, b)))
}

/// The factor `(hi·(1 + c))^power` of [`brcomp_small`] where `hi^power` leaves the normal range.
#[cold]
#[inline(never)]
fn pow_split(scale: f64, mut expo: Expo, (hi, c, power, ln): (f64, f64, f64, f64)) -> (f64, Expo) {
    let h = math::pow(hi, 0.5 * power);
    let f = h * TWO_64 * h;
    if positive_normal(f) && positive_normal(scale * f) {
        expo.add_prod(-64.0, core::f64::consts::LN_2);
        expo.add_prod(power, c);
        (scale * f, expo)
    } else {
        expo.add_prod(power, ln);
        (scale, expo)
    }
}

/// `x^a·y^b/B(a,b)` for `min(a, b) < 8` as `(scale, expo)`, each argument
/// given as `(hi, c, ln)` with value `hi·(1 + c)` and log `ln` (see
/// `brcomp`); `None` where the scale leaves the normal range or an argument
/// is 0.
/// `e^{a·ln x + b·ln y − ln B}` carries the rounding of its exponent, `|ln I|·ε`
/// relative in a far tail (1e-13 at `I_x(2.5, 3.5)` ≈ 1e-227), and where the
/// larger parameter `S` is big the `s·ln S` in `−ln B(s, S) ≈ s·ln S − ln Γ(s)`
/// cancels against the other argument's power. Here `1/B` is formed without
/// logs and `S`'s share rides with the power it cancels. Both < 8: `1/B =
/// Γ(a+b)/(Γ(a)·Γ(b))` by `rgamma_small`/`rgamma_sum`. Otherwise, `s < 8 ≤ S`
/// with `u`, `v` the arguments raised to `s` and `S`:
/// `u^s·v^S/B(s, S) = (S·u)^s·v^S·e^{ρ}/Γ(s)`,
/// `ρ = ln(Γ(s+S)/Γ(S)) − s·ln S = (s − ½)·ln(1 + h) − S·rlog1(h) − (δ(S) −
/// δ(s+S))`, `h = s/S` (the `algdiv` identity of DiDonato & Morris 1992,
/// through `S·ln(1 + h) − s = −S·rlog1(h)` so no term of size `s` cancels);
/// `S·u` is kept as `p·(1 + c)`, `p` rounded and `c` from the product's residual,
/// and where it is subnormal, as `2⁻⁶⁴·p·(1 + c)` with `2^{−64·s}` in the
/// exponent.
/// A power with `|power·ln| > POW_SWITCH` goes to the scale by `pow` of its
/// `hi`, and its `power·c` to the exponent. Where that `pow` leaves the normal
/// range while the product need not (`(S·u)^s` can bring a subnormal `v^S`
/// back: 2.7e-8 relative in `F(5.3e11, 6.9).cdf(0.0047)` ≈ 1e-310), or the scale
/// with it is below `2⁶⁴` times the smallest normal (the caller multiplies it by
/// a fraction as small as `1/S`), the power is `(hi^{power/2})²·2⁶⁴`, with `2⁻⁶⁴`
/// in the exponent, unless that leaves the range too;
/// the rest go to the exponent (an `Expo`) as `power·ln`, which there costs
/// `|power·ln|·ε/2` relative, half the value's own sensitivity to `power`.
/// Without `use_pow` (the caller takes only the log) every power goes to the
/// exponent, where its `|power·ln|·ε/2` is absolute in the log and small
/// against it: no term of `ln B` it would cancel against is formed. The
/// one-f64 `a·ln x + b·ln y − ln B` would keep that cancellation, 53ε
/// absolute in `ln I_{1.3e-11}(3.46, 2.7e11)` ≈ −ln 2, whose `a·ln x` and
/// `ln B` are ~90 each.
/// (`c` itself carries ε/2 relative, `|power·c|·ε/2` in the exponent, below
/// 2e-16 for `power < 1e16`.)
fn brcomp_small(
    (scale, rho): BetaConst,
    a: f64,
    b: f64,
    (xh, cx, ln_x): (f64, f64, f64),
    (yh, cy, ln_y): (f64, f64, f64),
    use_pow: bool,
) -> Option<(f64, f64)> {
    let mut scale = scale;
    let mut expo = Expo { hi: rho, lo: 0.0 };
    let powers = if a.max(b) < 8.0 {
        [(xh, cx, a, ln_x), (yh, cy, b, ln_y)]
    } else {
        let (s, big, (uh, cu), (vh, cv, ln_v)) = if a < b {
            (a, b, (xh, cx), (yh, cy, ln_y))
        } else {
            (b, a, (yh, cy), (xh, cx, ln_x))
        };
        // `S·u` is subnormal only where `u` is (`S ≥ 8`), and then `u` is the
        // exact argument (the other is ≥ 0.625): `2⁶⁴·u` is exact and normal,
        // and `(S·u)^s = (S·2⁶⁴·u)^s·e^{−64·s·ln 2}`, `64·s` exact. The rounding
        // of `ln 2` adds 1.5e-15·s to the exponent; the value is in range only
        // for `s ≲ 1` there (`s·ln(S·u) > −721`, `ln(S·u) < −708`). A zero `u`
        // is left to the log form, whose `ln 0 = −∞` gives the value 0.
        let (uh, shift) = if big * uh >= f64::MIN_POSITIVE {
            (uh, 0.0)
        } else if uh > 0.0 {
            (uh * TWO_64, 64.0)
        } else {
            return None;
        };
        let (p, e) = prod_err(big, uh);
        // Below 1e-290 the parts of `two_prod` are subnormal and round.
        let e = if p < 1e-290 {
            math::fma(big, uh, -p)
        } else {
            e
        };
        let c = e / p + cu;
        expo.add_prod(-shift * s, core::f64::consts::LN_2);
        [(p, c, s, math::log(p) + c), (vh, cv, big, ln_v)]
    };
    // `1/B ≤ 7e4 < e^{12}` for a, b < 8, `1/Γ(s) < 1.13`: a value whose log
    // is below that of the smallest normal is left to the log form without
    // a `pow` that would only underflow.
    if expo.hi + powers.iter().map(|&(_, _, p, l)| p * l).sum::<f64>() < -721.0 {
        return None;
    }
    for (hi, c, power, ln) in powers {
        // An `Option`: with 0 for "no power", LLVM forms the `pow` in every case.
        let f = if !use_pow || (power * ln).abs() <= POW_SWITCH {
            None
        } else {
            Some(math::pow(hi, power))
        };
        match f {
            Some(f) if positive_normal(f) && positive_normal(scale * f / TWO_64) => {
                scale *= f;
                expo.add_prod(power, c);
            }
            Some(_) => (scale, expo) = pow_split(scale, expo, (hi, c, power, ln)),
            None => expo.add_prod(power, ln),
        }
    }
    let (scale, expo) = expo.apply(scale);
    positive_normal(scale).then_some((scale, expo))
}

/// `x` as `hi·(1 + c)`: `1 − y` with its exact residual (Fast2Sum) where `y ≤ 0.375`, else `x`.
pub(super) fn complement_of(x: f64, y: f64) -> Dd {
    if y <= 0.375 {
        let hi = 1.0 - y;
        (hi, ((1.0 - hi) - y) / hi)
    } else {
        (x, 0.0)
    }
}

/// `ln I_z(a, b)` from the leading term of
/// `I_z(a, b) = z^a (1 − z)^b / (a·B(a, b)) · ₂F₁(a + b, 1; a + 1; z)`
/// (DLMF 8.17.7), when `z·(1 + a + b) < 1e-17`: the dropped factor is
/// `1 + O(z·(a + b))`, below f64 resolution. `None` otherwise. Takes `ln z`, so
/// it holds where `z` is subnormal or underflows, or its denominator
/// overflows, none of which `ln_beta_reg` (which takes `z`) can represent.
/// Used by the far upper tails of `StudentT` and `FisherF` and the far lower
/// tail of `FisherF`.
///
/// `z` is the caller's rounded `z` (or 0 where it cannot be trusted) and
/// `ln_z` its log, formed only when needed: a normal `z` with `z·(1 + a + b)`
/// clearly above the cutoff returns `None` without the logs. The margin
/// `1 + 1e-9` covers the rounding of `z` and of the product, far inside the
/// 6e-7 gap between the cutoff and 1e-17.
///
/// For `a < 1`, `ln(a·B(a, b))` is `O(a)` (≈ `−a·(γ + ψ(b))` as a → 0) and
/// `ln a + ln B(a, b)` would leave it `|ln a|·ε` absolute: at `a = 5e-21`
/// it rounds to 0 and the cdf to 1. There it is `ln Γ(1 + a) + ln(Γ(b)/Γ(a +
/// b))`, each term to relative precision (`ln_gamma_1p`, `ln_gamma_ratio`).
#[cfg_attr(not(feature = "dist"), allow(dead_code))]
pub(crate) fn ln_beta_reg_small_z(
    a: f64,
    b: f64,
    z: f64,
    ln_z: impl FnOnce() -> f64,
) -> Option<f64> {
    if z >= f64::MIN_POSITIVE && z * (1.0 + a + b) > 1.000_000_001e-17 {
        return None;
    }
    let ln_z = ln_z();
    if ln_z + math::log(1.0 + a + b) > LN_SERIES_CUTOFF {
        return None;
    }
    Some(a * ln_z - ln_a_beta(a, b))
}

/// `ln(a·B(a, b))`, the constant of `ln_beta_reg_small_z`.
pub(crate) fn ln_a_beta(a: f64, b: f64) -> f64 {
    if a < 1.0 {
        crate::special::elementary::ln_gamma_1p(a) + ln_gamma_ratio(a, b)
    } else {
        math::log(a) + crate::special::ln_beta(a, b)
    }
}

/// `ln(Γ(b)/Γ(a + b))` for `0 < a < 1`, `b > 0`, to relative precision also
/// where it is `O(a)`: below `b = 8` shifted up by `Γ(c + 1) = c·Γ(c)`,
/// `Σ_{k<n} ln(1 + a/(b + k)) + algdiv(a, b + n)`, `n` the least integer with
/// `b + n ≥ 8` (the recurrence DiDonato & Morris 1992 apply in `betaln` to
/// reach `algdiv`'s range). Each term keeps its own relative precision, and
/// the positive sum and the negative `algdiv` are each `O(a)` where the value
/// is. The ratio of `1/Γ` values (`rgamma_sum`/`rgamma_small`) is within `~a`
/// of 1 and known only to ε absolute, which its log would keep. Within 3e-16
/// relative against mpmath (a ∈ [5e-151, 0.9], b ∈ [1e-3, 8)), and ~3e-21
/// absolute at `a = 1e-5` near ψ's zero `b ≈ 1.4616`, where the value is
/// `O(a²)`.
fn ln_gamma_ratio(a: f64, b: f64) -> f64 {
    let mut sum = 0.0;
    let mut c = b;
    // At most 8 passes: `b > 0` and `c` grows by 1 (a NaN `b` exits at once).
    while c < 8.0 {
        sum += libm::log1p(a / c);
        c += 1.0;
    }
    sum + crate::special::elementary::algdiv(a, c)
}

/// `1/(x·B(a, b))` for `a < 0.5`, as `(a/x)·(1 + gam1(a))·Γ(a + b)/Γ(b)`
/// (`1/Γ(a) = a·(1 + gam1(a))`), with `Γ(a + b)/Γ(b)` from `rgamma_small(b)/
/// rgamma_sum(a, b)` for `b < 8`, else `e^{−algdiv(a, b)}`. Forming `a/x`
/// first keeps `ln a` and `−ln x` from entering a log density as two terms of
/// up to 745 each at a tiny `a`, whose sum keeps their rounding (`ln(α/x)` in
/// `gamma_log_density_with`). `None` for `a ≥ 0.5` and where a factor or the
/// product leaves the normal range.
#[cfg_attr(not(feature = "dist"), allow(dead_code))]
pub(crate) fn inv_x_beta(a: f64, b: f64, x: f64) -> Option<f64> {
    if a >= 0.5 {
        return None;
    }
    let ratio = gamma_sum_ratio(a, b);
    let (q, r) = (a / x, (1.0 + crate::special::elementary::gam1(a)) * ratio);
    (positive_normal(q) && positive_normal(r) && positive_normal(q * r)).then_some(q * r)
}
