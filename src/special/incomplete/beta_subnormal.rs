//! The incomplete beta at a subnormal shape or argument.
use super::beta::beta_reg_kernel;
use super::beta_prefactor::{NO_CONST, gamma_sum_ratio};
use super::parts::{Expo, value_of_parts};
use crate::math::{self, pow2};
use crate::special::elementary::gam1;

/// `beta_reg_kernel` with a subnormal shape, where `1/Γ(a) = a·(1 + gam1(a))`
/// is subnormal and `bfrac`'s `b/a` overflows. With `a` subnormal and `b`
/// normal, `B(b, a) = (a + b)/(ab)·Γ(1 + a)Γ(1 + b)/Γ(1 + a + b)` and
/// `(1 − t)^{a−1} = (1 − t)^{−1}·e^{a·ln(1 − t)}` give
/// `1 − I_x(a, b) = I_y(b, a) = ab/(a + b)·∫₀^y t^{b−1}/(1 − t) dt` to a
/// relative `O(a·(|ln x| + ψ(1 + b)))`, below 1e-300: so it is the kernel's
/// value at the normal `a' = 2⁹⁰⁰·a` (where that term is below 1e-34) times
/// `a(a' + b)/(a'(a + b))`. The `2⁻⁹⁰⁰` goes to the exponent as
/// `−900·ln 2` (with the rounding of `ln 2`), kept to twice f64 precision;
/// a value in the normal range (`b` within a few powers of ten of `a`) is
/// then formed, so `ln I` does not take the difference of the two ~620-sized
/// logs `ln m + e` (r 14).
/// That holds at any `x`, but the kernel itself fails at a subnormal argument
/// (`bgrat`'s `z = ν·x` subnormal, then `1 −` a `bfrac` value near 1), so
/// there the integral `K(b, y) = ∫₀^y t^{b−1}/(1 − t) dt` is formed instead:
/// for a subnormal `x` (`y` rounds to 1), `K(b, 1 − x₀)` from the stand-in
/// at the normal `x₀ = 2⁻¹⁰²²`, plus `∫_x^{x₀} (1 − u)^{b−1}/u du =
/// ln(x₀/x) − (Ein(c·x₀) − Ein(c·x))`, `c = b − 1` (`(1 − u)^c = e^{−c·u}` to
/// resolution there, `|c·x₀| < 4`); for a subnormal `y`, `K = y^b/b`, its
/// series' next term `b·y/(b + 1)` below resolution.
/// With both shapes subnormal, `I_x(a, b) = b/(a + b)` to a relative
/// `O(min(a, b)·|ln(x/y)|)`, the smaller side given directly (`a + b` is
/// exact there).
pub(super) fn subnormal_shape(a: f64, b: f64, x: f64, y: f64, ln_i: bool) -> (f64, f64, bool) {
    // 2^900 and `ln 2 − fl(ln 2)`.
    const UP: f64 = pow2(900);
    const LN_2_LO: f64 = 2.319_046_813_846_299_6e-17;
    if a.max(b) < f64::MIN_POSITIVE {
        let s = a + b;
        return if b <= a {
            (b / s, 0.0, false)
        } else {
            (a / s, 0.0, true)
        };
    }
    if b < f64::MIN_POSITIVE {
        let (m, e, complement) = subnormal_shape(b, a, y, x, ln_i);
        return (m, e, !complement);
    }
    let a1 = a * UP;
    // The tail times 2⁹⁰⁰, as `m·e^{expo}`.
    let stand_in = |x, y| {
        let (m, e, complement) = beta_reg_kernel(a1, b, x, y, None, ln_i, NO_CONST).0;
        let (m, e) = if complement {
            (m, e)
        } else {
            (1.0 - value_of_parts(m, e), 0.0)
        };
        (m * ((a1 + b) / (a + b)), e)
    };
    let (m, e) = if x < f64::MIN_POSITIVE {
        // 2^1022, and `x₀ = 2⁻¹⁰²²`: `ln(x₀/x) = −ln(x·2^1022)`, exact scaling.
        const UP_MIN: f64 = pow2(1022);
        let (m0, e0) = stand_in(f64::MIN_POSITIVE, 1.0);
        let c = b - 1.0;
        let tail = -math::log(x * UP_MIN) - (ein(c * f64::MIN_POSITIVE) - ein(c * x));
        (value_of_parts(m0, e0) + a1 * (b / (a + b)) * tail, 0.0)
    } else if y < f64::MIN_POSITIVE {
        (a1 / (a + b), b * math::log(y))
    } else {
        stand_in(x, y)
    };
    let mut expo = Expo { hi: e, lo: 0.0 };
    expo.add_prod(-900.0, core::f64::consts::LN_2);
    expo.add(-900.0 * LN_2_LO);
    let (m, e) = expo.apply(m);
    let v = value_of_parts(m, e);
    if v >= f64::MIN_POSITIVE {
        (v, 0.0, true)
    } else {
        (m, e, true)
    }
}

/// `1 − I_x(a, b)` for `a ≤ 1` (normal) and a subnormal `x`, as `(m, e)`,
/// where `small_shape_upper`'s `bgrat` gives up (`z = ν·x` subnormal) and
/// `bfrac`'s `I` near 1 would leave it as `1 − I`, ε absolute. It is its value
/// at `x₀ = 2^{−k} ≤ 2⁻⁶⁰` with `b·x₀ ≤ 2⁻⁶⁰`, where the kernel holds,
/// plus `I_{x₀} − I_x = (x₀^a − x^a)/(a·B(a, b))`: on `[x, x₀]` the factor
/// `(1 − t)^{b−1}` and `bpser`'s further terms are 1 to within `b·x₀`.
/// `x₀^a − x^a = x₀^a·(−expm1(a·ln(x/x₀)))`, and `1/(a·B(a, b)) =
/// Γ(a + b)/(Γ(1 + a)·Γ(b))` from `gam1`, `rgamma_small`/`rgamma_sum` or
/// `algdiv`, without `ln B`'s ~700 for a tiny `a`. `None` for `b > 2^962`
/// (no normal `x₀`). Callers take it only where it is the smaller side.
pub(super) fn subnormal_argument(a: f64, b: f64, x: f64, ln_i: bool) -> Option<(f64, f64)> {
    let k = 60.0 + math::ceil(math::log2(b)).max(0.0);
    if k > 1022.0 {
        return None;
    }
    let x0 = pow2(-(k as i32));
    let (m, e, complement) = beta_reg_kernel(a, b, x0, 1.0, None, ln_i, NO_CONST).0;
    let j0 = if complement {
        value_of_parts(m, e)
    } else {
        1.0 - value_of_parts(m, e)
    };
    let d = math::exp(a * math::log(x0))
        * -math::expm1(a * math::log(libm::scalbn(x, k as i32)))
        * (1.0 + gam1(a))
        * gamma_sum_ratio(a, b);
    Some((j0 + d, 0.0))
}

/// `Ein(t) = ∫₀ᵗ (1 − e^{−s})/s ds = Σ_{k≥1} (−1)^{k+1}·t^k/(k·k!)` (DLMF
/// 6.2.3), for `|t| ≤ 4`, where the largest term is under 3 and the sum keeps
/// all but a digit.
fn ein(t: f64) -> f64 {
    let mut p = t;
    let mut sum = t;
    // |t| ≤ 4 ends within 40 terms; a NaN `t` stops at once.
    for k in 2..=60 {
        let k = k as f64;
        if (p / (k - 1.0)).abs() <= 0.5 * f64::EPSILON * sum.abs() || t.is_nan() {
            break;
        }
        p *= -t / k;
        sum += p / k;
    }
    sum
}
