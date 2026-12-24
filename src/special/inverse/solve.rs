//! Root solvers: bisection on the bits and safeguarded Newton steps.
use crate::math;

/// Root of `f(x) = target` for `f` increasing on [0, 1], `f(0) = f0`,
/// `f(1) = f1`, to the nearest float. The bracket starts from 1 and 2^−1, 2^−2,
/// 2^−4, …, 2^−1024 (repeated squaring, exact), which finds the binade of a root
/// near 1 in one to three evaluations and of any root in at most eleven. It is
/// then halved on the bit patterns: for non-negative f64 the IEEE encoding is
/// monotone in the value, so the integer midpoint bisects geometrically across
/// binades and linearly within one, and ends on two adjacent floats after 52
/// to 62 more steps (about 75 evaluations in all). (Halving [0, 1] in x stalls at a width of 2^−80 ≈ 8e-25
/// and cannot resolve a smaller root.) Of the two, the one whose `f` is nearer
/// `target`; except between 0 and the smallest subnormal `h`, where `f0` is a
/// limit that says nothing of where in `(0, h)` the root lies (in the `ln`
/// mass forms it is reached only at `ln x = −∞`): there 0 for a root below
/// `h/2` (`f(h/2) > target`), `h` otherwise, with `f(h/2)` extrapolated from
/// `f(h)` and `f(2h)`, linear in `ln x` as the log masses are near 0 (and to
/// first order in the shape the linear ones: `Beta(2e-320, 0.5).isf(2e-311)`,
/// a root near `e^{−1e9}`, is 0, not `h`).
#[inline(never)]
pub(super) fn bisect_bits(f: &dyn Fn(f64) -> f64, target: f64, f0: f64, f1: f64) -> f64 {
    let (mut lo, mut hi, mut f_lo, mut f_hi) = (0.0_f64, 1.0_f64, f0, f1);
    let mut x = 0.5_f64;
    while x > 0.0 {
        let fx = f(x);
        if fx < target {
            (lo, f_lo) = (x, fx);
            break;
        }
        (hi, f_hi) = (x, fx);
        x *= x;
    }
    bisect_bracket(f, target, lo.to_bits(), hi.to_bits(), f_lo, f_hi)
}

/// `bisect_bits` from a guess `x` in [0, 1] instead of from (0, 1): the
/// bracket grows from `x` by 1, 2, 4, … ulp toward `target` until `f` crosses
/// it (`f0`, `f1` stand for `f` at 0 and 1, never evaluated), then is halved
/// on the bit patterns. Where `f` is monotone the result is the same float as
/// `bisect_bits`'s; from a guess `d` ulp off it costs about `2·log₂ d + 2`
/// evaluations.
#[inline(never)]
pub(super) fn bisect_bits_near(
    f: &dyn Fn(f64) -> f64,
    target: f64,
    f0: f64,
    f1: f64,
    x: f64,
) -> f64 {
    let top = 1.0_f64.to_bits();
    let eval = |b: u64| match b {
        0 => f0,
        _ if b == top => f1,
        _ => f(f64::from_bits(b)),
    };
    if x.is_nan() {
        return x;
    }
    // `+ 0.0` turns -0.0 into 0.0, whose bits would otherwise exceed `top`.
    let start = (x.clamp(0.0, 1.0) + 0.0).to_bits();
    let f_start = eval(start);
    let (mut near, mut f_near, mut step) = (start, f_start, 1_u64);
    // `f0 < target ≤ f1`, so the walk stops at 0 or 1 at the latest.
    loop {
        let far = if f_start < target {
            (near + step).min(top)
        } else {
            near.saturating_sub(step)
        };
        let f_far = eval(far);
        if (f_far < target) != (f_start < target) {
            return if f_start < target {
                bisect_bracket(f, target, near, far, f_near, f_far)
            } else {
                bisect_bracket(f, target, far, near, f_far, f_near)
            };
        }
        (near, f_near, step) = (far, f_far, 2 * step);
    }
}

/// The halving and end choice of `bisect_bits` on a bracket of bit patterns
/// `lo < hi` with `f(lo) = f_lo < target ≤ f(hi) = f_hi`.
#[inline(never)]
fn bisect_bracket(
    f: &dyn Fn(f64) -> f64,
    target: f64,
    mut lo: u64,
    mut hi: u64,
    mut f_lo: f64,
    mut f_hi: f64,
) -> f64 {
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        let fx = f(f64::from_bits(mid));
        if fx < target {
            (lo, f_lo) = (mid, fx);
        } else {
            (hi, f_hi) = (mid, fx);
        }
    }
    if lo == 0 && hi == 1 {
        let h = f64::from_bits(1);
        return if 2.0 * f_hi - f(2.0 * h) > target {
            0.0
        } else {
            h
        };
    }
    f64::from_bits(if target - f_lo < f_hi - target {
        lo
    } else {
        hi
    })
}

/// `ln_m`, or −∞ below half the smallest subnormal, for a `bracketed_newton`
/// whose log mass can reach −1e17 and more (F at large df, the inverse
/// Gaussian as `x → 0`): there `ln mass − ln pdf` keeps no digits, and a step
/// rounded to nothing would pass as convergence.
#[cfg_attr(not(feature = "dist"), allow(dead_code))]
pub(crate) fn cut_ln_mass(ln_m: f64) -> f64 {
    if ln_m < -1075.0 * core::f64::consts::LN_2 {
        f64::NEG_INFINITY
    } else {
        ln_m
    }
}

/// Root `x > 0` of `mass(x) = target`, the quantile solver of t, χ², F, Gamma,
/// Beta (`inv_beta_reg`), and the inverse Gaussian. `mass` is the cdf (`upper = false`) or the sf
/// (`upper = true`); callers pass the smaller tail, `target ≤ ½`, so the
/// residual is formed from a small mass and never from `1 −` a near-1 one.
///
/// Newton runs on `ln mass(x) − ln target`, `d ln mass/dx = ±pdf/mass`, in `x`
/// or (`in_ln_x`) in `ln x`. `ln mass` is asymptotically linear in `x` in an
/// exponential tail (χ², Gamma, and inverse Gaussian upper tails) and in `ln x`
/// in a power-law one (t and F upper tails, the χ², Gamma, and F lower tails
/// `∝ x^{shape}`), where a step on the raw mass moves `x` by at most about
/// `mass/pdf`, or grows it by a factor `~(1 + 1/exponent)`, and exhausts the
/// iterations short of a deep root. `mass/pdf` is formed in logs, as either can
/// underflow.
///
/// Newton alone diverges from a poor start: a step can land where the mass or
/// the pdf underflows, and where the pdf is tiny and `mass ≈ 1` the ratio
/// multiplies a step by `e^{100}` and more. So every evaluated `x` tightens a
/// bracket `lo < root < hi` (`lo = 0`, `hi = ∞` until found). A step that
/// leaves the bracket or is not finite is replaced by the geometric midpoint
/// `√lo·√hi`, bisection in `ln x` (the plain midpoint once `hi < 2·lo`, where
/// the two agree to `(hi/lo − 1)²` and the plain one stays inside the
/// bracket): ~62 halvings narrow the whole f64 range to adjacent floats. Once
/// both ends are found, so is a step longer than half the step before the last
/// one (Numerical Recipes §9.4, `rtsafe`), which stops Newton cycling where the
/// mass carries rounding noise, as `beta_reg` does at large shapes.
/// While one side is open, `x` jumps to 1 or squares away from it, doubling
/// `|ln x|`, which reaches either end of the range in ~12 steps.
///
/// Stops on a Newton step below 1e-14 relative to `x` (not to `1 + x`: roots
/// sit many decades below 1) from a residual below 1e-8, the result kept
/// inside the bracket. The residual test matters where the mass is so steep
/// that 1e-14 is many ulp of change in it: at `InverseGaussian(8.3e-34, 2.81)`
/// one ulp moves the cdf from 2e-33 to 2e-127, and a 26-ulp step from a
/// residual of 249 lands 24 ulp off. A converged step leaves a residual of at
/// most the slope `d ln mass/d ln x` times 1e-14, under 1e-8 for slopes to
/// 1e6. Above that no float may meet the residual test, so a step below 1e-14
/// from a larger residual reads the adjacent float on the root side and, where
/// the residual changes sign there, returns the upper of the two (one
/// evaluation, in place of bisecting down to adjacent floats). A Newton step
/// that rounds to no change goes to bisection. Where Newton keeps failing, the
/// solver stops once bisection has closed the bracket to adjacent floats. If
/// neither end meets the residual test it returns the upper end; otherwise the
/// mass is only noisy at the ulp level there, and it returns the end with the
/// smaller residual. Of two adjacent floats around the target the upper one has
/// `mass ≥ target` for the cdf (`≤` for the sf, `upper`), so where no float
/// meets the residual test the answer depends on the target alone, not on the
/// path, and is monotone in it wherever the mass is, as at a cdf that is a step
/// narrower than one ulp (`Gamma(1e300, 1e154)`). A float whose mass equals the
/// target exactly is returned as it is, which on a stretch where the mass is
/// flat at the target need not be the smallest such float. A fixed
/// stop for bisection too would leave the root up to that tolerance off where
/// the mass jumps across it, as for a distribution narrower than it
/// (`InverseGaussian(7.5e-47, 35204)`, spread 5e-26: 26 ulp). Returns ∞
/// when `f64::MAX` still lies below the root and 0 when the smallest subnormal
/// still lies above it, and NaN when, with a side still open, the mass is NaN
/// at the point the next jump would go to (so at every point it would try).
/// That test, like every residual, reads `ln_mass`, so callers form it in
/// logs where the mass or its argument leaves the normal range: the t, χ², F
/// and Gamma tails through `ln_beta_reg`,
/// `ln_gamma_p` and `ln_gamma_q`, and `InverseGaussian::ln_cdf` and `ln_sf`.
/// `ln` of a mass rounded to the subnormal grid keeps only its remaining bits
/// (~12 at 1e-320) and moves in steps, and a mass that underflows to 0 puts
/// its point below the root.
///
/// `&dyn Fn` and never inlined, like the other solvers here: one copy serves
/// every caller, where a generic one is compiled again for each (1.3 KB of
/// WASM a time). The mass costs far more than the indirect call.
#[inline(never)]
#[expect(clippy::too_many_lines, reason = "one loop over one bracket")]
pub(crate) fn bracketed_newton(
    seed: f64,
    target: f64,
    upper: bool,
    in_ln_x: bool,
    ln_mass: &dyn Fn(f64) -> f64,
    ln_pdf: &dyn Fn(f64) -> f64,
) -> f64 {
    const MIN_SUBNORMAL: f64 = 5e-324;
    const TOL: f64 = 1e-14;
    const RESID_TOL: f64 = 1e-8;
    let ln_target = math::log(target);
    let (mut lo, mut hi) = (0.0, f64::INFINITY);
    // Residuals at `lo` and `hi`, for the end returned from a bracket closed
    // to adjacent floats.
    let (mut resid_lo, mut resid_hi) = (f64::NAN, f64::NAN);
    // Relative sizes of the last two steps, for the `rtsafe` progress test.
    let (mut step_last, mut step_before) = (f64::INFINITY, f64::INFINITY);
    let mut x = if seed > 0.0 && seed < f64::INFINITY {
        seed
    } else {
        1.0
    };
    for _ in 0..200 {
        let ln_m = ln_mass(x);
        let resid = ln_m - ln_target;
        if resid == 0.0 {
            return x;
        }
        // The cdf rises with x and the sf falls. A NaN mass (`beta_reg` out of
        // range at huge shapes) says nothing about the side, so it leaves the
        // bracket alone.
        if !resid.is_nan() {
            if (resid < 0.0) != upper {
                (lo, resid_lo) = (x, resid);
            } else {
                (hi, resid_hi) = (x, resid);
            }
        }
        let ln_scale = ln_m - ln_pdf(x) - if in_ln_x { math::log(x) } else { 0.0 };
        let step = resid * math::exp(ln_scale);
        let step = if upper { step } else { -step };
        let newton = if in_ln_x {
            x * math::exp(step)
        } else {
            x + step
        };
        let newton_step = math::fabs(newton - x) / x;
        if newton_step <= TOL && math::fabs(resid) <= RESID_TOL {
            return if newton >= lo && newton <= hi {
                newton
            } else {
                x
            };
        }
        // A step that small from a larger residual: the mass is too steep for
        // any float to meet the residual test. If the residual changes sign
        // at the adjacent float on the root side, the root lies between the
        // two, and the upper of them is the answer.
        if newton_step <= TOL && resid.is_finite() {
            let below = (resid < 0.0) != upper;
            let nb = if below {
                f64::from_bits(x.to_bits() + 1)
            } else {
                f64::from_bits(x.to_bits() - 1)
            };
            if nb > 0.0 && nb < f64::INFINITY {
                let resid_nb = ln_mass(nb) - ln_target;
                if !resid_nb.is_nan() && (resid_nb < 0.0) != (resid < 0.0) {
                    return if below { nb } else { x };
                }
            }
        }
        let closed = lo > 0.0 && hi < f64::INFINITY;
        // False for a NaN step.
        let next = if newton > lo
            && newton < hi
            && newton != x
            && !(closed && newton_step > 0.5 * step_before)
        {
            newton
        } else if hi == f64::INFINITY {
            if lo == f64::MAX {
                return f64::INFINITY;
            }
            if lo < 1.0 {
                1.0
            } else {
                (lo * lo.max(2.0)).min(f64::MAX)
            }
        } else if lo == 0.0 {
            if hi == MIN_SUBNORMAL {
                return 0.0;
            }
            if hi > 1.0 {
                1.0
            } else {
                (hi * hi.min(0.5)).max(MIN_SUBNORMAL)
            }
        } else if hi < 2.0 * lo {
            lo + 0.5 * (hi - lo)
        } else {
            math::sqrt(lo) * math::sqrt(hi)
        };
        // A NaN residual leaves the bracket as it was, so with a side still
        // open the jump lands on this same `x` again: the mass is NaN wherever
        // the solver can go, and there is no root to report.
        if resid.is_nan() && next == x && !closed {
            return f64::NAN;
        }
        (step_before, step_last) = (step_last, math::fabs(next - x) / x);
        // The midpoint of two adjacent floats rounds onto one of them: the
        // bracket can narrow no further.
        if closed && (next <= lo || next >= hi) {
            // Where an end meets the residual test, the mass is only noisy at
            // the ulp level there, and the closer end is kept.
            let resid_min = math::fabs(resid_lo).min(math::fabs(resid_hi));
            return if resid_min > RESID_TOL {
                hi
            } else if math::fabs(resid_lo) <= math::fabs(resid_hi) {
                lo
            } else {
                hi
            };
        }
        x = next;
    }
    x
}

/// The solve's error, in ε, below which `polish_root` leaves `x` alone: a few
/// ulp is within the mass's own rounding, so a step cannot help.
#[cfg(feature = "dist")]
const POLISH_SKIP_EPS: f64 = 4.0;

/// One Newton step on `mass(x) − target` in `ln x` from the root `x` of
/// `bracketed_newton`, `mass` the cdf (sf for `upper`) and `ln_pdf` the log
/// density. That solver's residual `ln mass − ln target` carries `|ln
/// target|·ε/2` absolute, so it fixes the root only to `|ln target|·ε/(2·s)`
/// relative, `s = |d ln mass/d ln x|` (r 13 at `F(16, 1e-100).quantile(1e-100)`,
/// `s = 0.46`, up to ~70 there). The linear mass has no `|ln target|` in its
/// residual, so where it is more precise than that, one step on it moves `x`
/// within that band: `(mass − target)/mass` times `mass/(x·pdf) = 1/s`, the
/// latter from logs (the pdf underflows in a far tail:
/// `F(1e-300, 15.99).isf(1e-300)`) and needed only to a few digits.
///
/// The step is kept only where it lowers the linear residual, `|mass(x′) −
/// target| < |mass(x) − target|`, at one more evaluation of the mass: where
/// the mass's own error is the larger (the bulk at a small slope:
/// `F(0.072, 0.020).isf(0.065)`, 63ε kept from 161ε) or the mass jumps by more
/// than that between adjacent floats (an `InverseGaussian` of spread `√(μ/λ)`
/// below 1e-15: `IG(3.2e-22, 3.9e10).isf(0.54)` moved 4e4 ulp unchecked), the
/// step does not lower it. And only for a step below 1e-10 relative, the
/// band's width at most, which also leaves `x` where the log density is NaN
/// or infinite (`IG(1e300, 1e-300).quantile(1e-300)`,
/// `IG(1, 5e-324).isf(1e-100)`), and for a subnormal mass, which has no bits
/// to compare.
///
/// It returns `x` unchanged when the bound `|ln target|·ε/(2s)` is at most
/// `POLISH_SKIP_EPS`·ε, with `s` from the log density at `x` (no mass
/// evaluation). That covers the bulk; the steps above apply only beyond it.
#[cfg(feature = "dist")]
#[inline(never)]
pub(crate) fn polish_root(
    x: f64,
    target: f64,
    upper: bool,
    mass: &dyn Fn(f64) -> f64,
    ln_pdf: &dyn Fn(f64) -> f64,
) -> f64 {
    if !(x > 0.0 && x < f64::INFINITY) {
        return x;
    }
    let ln_pdf_x = ln_pdf(x);
    // s = d ln mass/d ln x; at the root mass = target. A NaN fails the test.
    let ln_s = ln_pdf_x + math::log(x) - math::log(target);
    if 0.5 * math::fabs(math::log(target)) <= POLISH_SKIP_EPS * math::exp(ln_s) {
        return x;
    }
    let m0 = mass(x);
    if m0.is_nan() || m0 < f64::MIN_POSITIVE {
        return x;
    }
    let d = (m0 - target) / m0 * math::exp(math::log(m0) - math::log(x) - ln_pdf_x);
    if d.is_nan() || math::fabs(d) > 1e-10 {
        return x;
    }
    let x1 = if upper { x + x * d } else { x - x * d };
    if !(x1 > 0.0 && x1 < f64::INFINITY) {
        return x;
    }
    // False for a NaN mass at `x1`.
    if math::fabs(mass(x1) - target) < math::fabs(m0 - target) {
        x1
    } else {
        x
    }
}

#[cfg(test)]
mod tests {
    use super::{bisect_bits, bisect_bits_near};
    use crate::math;

    /// On a monotone f the walk from any guess, the ends included, lands on
    /// the float a bisection over all of (0, 1) finds. The f here are monotone
    /// in f64, as rounding keeps the order of a product or a square root of
    /// ordered arguments. `beta_reg` is not: between neighbouring floats it can
    /// fall by an ulp or a few, and there the two searches may stop at
    /// different crossings.
    #[test]
    fn bisect_bits_near_matches_bisect_bits() {
        let fs: [fn(f64) -> f64; 3] = [|x| x * x, |x| x * x * x, math::sqrt];
        for (i, p) in (0..fs.len()).flat_map(|i| [0.3, 1e-9, 0.25, 1e-150].map(|p| (i, p))) {
            let f = fs[i];
            let full = bisect_bits(&f, p, 0.0, 1.0);
            for guess in [
                0.0,
                1e-300,
                full * (1.0 - 1e-12),
                full,
                full * (1.0 + 1e-15),
                0.9,
                1.0,
            ] {
                assert_eq!(
                    bisect_bits_near(&f, p, 0.0, 1.0, guess),
                    full,
                    "{i} {p} {guess}"
                );
            }
            assert_eq!(
                bisect_bits_near(&f, p, 0.0, 1.0, -0.0),
                bisect_bits_near(&f, p, 0.0, 1.0, 0.0)
            );
        }
    }
}
