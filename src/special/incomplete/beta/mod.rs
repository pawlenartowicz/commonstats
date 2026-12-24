//! Regularized incomplete beta: the public functions and the choice of method.
use super::beta_expansions::{basym, bfrac, int_shape, int_shape_sum, small_shape_upper};
use super::beta_prefactor::{
    BetaConst, NO_CONST, beta_const, brcomp, brcomp_exact, complement_of, shapes_take_dd,
};
use super::beta_subnormal::{subnormal_argument, subnormal_shape};
use super::parts::{ln_from_parts, pq_from_parts, value_of_parts};
use crate::dd::{Dd, two_sum};
use crate::math;
use crate::special::saddle::{BetaPoint, beta_lambda, rlog1};

/// Whether [`beta_reg_kernel`] takes the shapes and the argument, `y = 1 − x`;
/// false for a NaN.
#[inline(always)]
fn beta_inside(a: f64, b: f64, x: f64, y: f64) -> bool {
    // `<= MAX` as in `gamma_inside`.
    x > 0.0 && y > 0.0 && a > 0.0 && b > 0.0 && a <= f64::MAX && b <= f64::MAX
}

/// `I_x(a, b)` where [`beta_inside`] is false: 0, 1 or NaN.
#[cold]
fn beta_edge(a: f64, b: f64, x: f64, y: f64) -> f64 {
    if !(a >= 0.0 && b >= 0.0) || x.is_nan() || y.is_nan() {
        f64::NAN
    } else if x <= 0.0 {
        0.0
    } else if y <= 0.0 {
        1.0
    } else {
        1.0 - beta_step(a, b)
    }
}

/// Where the distribution function `I_x(a, b)` has its one step when a shape is 0
/// or ∞: 0 for `a = 0` or `b = ∞`, 1 for `b = 0` or `a = ∞`, NaN for (0, 0) and
/// (∞, ∞), where the limit depends on the path.
pub(crate) fn beta_step(a: f64, b: f64) -> f64 {
    if a == b {
        f64::NAN
    } else if a == 0.0 || b == f64::INFINITY {
        0.0
    } else {
        1.0
    }
}

/// Regularized incomplete beta I_x(a,b); range [0, 1].
///
/// `a`, `b`: shapes, > 0. At a shape of 0 or ∞ the limit: 1 for a = 0 or b = ∞,
/// 0 for b = 0 or a = ∞, NaN at (0, 0) and (∞, ∞), where it depends on the
/// path. NaN for a negative or NaN shape. `x`: 0 for x ≤ 0 and 1 for x ≥ 1, at
/// every shape that is not negative or NaN.
///
/// Method: DiDonato & Morris (1992).
/// Accuracy: see the table in `special::incomplete`; for `min(a, b) ≥ 8` the
/// error follows the conditioning of `I` in `x`, not `|ln I|`.
/// Same convention as `scipy.special.betainc`; checked against the reference
/// values (`tests/fixtures/accuracy_incomplete.json`).
pub fn beta_reg(a: f64, b: f64, x: f64) -> f64 {
    let y = 1.0 - x;
    if !beta_inside(a, b, x, y) {
        return beta_edge(a, b, x, y);
    }
    let (m, e, complement) = beta_reg_parts(a, b, x, y);
    pq_from_parts(m, e, complement).0
}

/// `ln I_x(a, b)`, the natural log of [`beta_reg`], to full relative precision in
/// the log also where `I` is subnormal or below the f64 range: on the side the
/// kernel evaluates directly it is `ln m + e`, never `ln` of an exponentiated
/// value; on the other side `log1p(−(1 − I))`. `y = 1 − x`, formed by the
/// caller where it is more accurate than `1 − x` (the upper tail `1 − I_x(a, b)
/// = I_y(b, a)` is `ln_beta_reg(b, a, y, x)`). `−∞` for x ≤ 0, `0` for y ≤ 0; at a
/// shape of 0 or ∞ and a negative or NaN shape the log of what [`beta_reg`] gives.
/// On the continued-fraction (`bfrac`) side the prefactor keeps its powers in
/// the exponent rather than taking `pow`, which the log does not need (see
/// `brcomp_small`).
/// `y` must be `1 − x`; it is not checked.
/// Accuracy: see the table in `special::incomplete`.
pub fn ln_beta_reg(a: f64, b: f64, x: f64, y: f64) -> f64 {
    if !beta_inside(a, b, x, y) {
        return math::log(beta_edge(a, b, x, y));
    }
    ln_beta_reg_with(NO_CONST, a, b, x, y)
}

/// [`ln_beta_reg`] for `x, y > 0`, with the stored [`beta_const`] of the shapes.
pub(crate) fn ln_beta_reg_with(k: BetaConst, a: f64, b: f64, x: f64, y: f64) -> f64 {
    let (m, e, complement) = beta_reg_kernel(a, b, x, y, None, true, k).0;
    ln_from_parts(m, e, !complement)
}

/// Kernel of the regularized incomplete beta function, for `x, y ∈ [0, 1]`,
/// `y = 1 − x`: `(m, e, complement)` with `m·e^{e}` equal to `I_x(a, b)`, or
/// with `complement` to `1 − I_x(a, b)`, whichever the
/// branch evaluates directly. It takes `y` as well as `x`, as TOMS 708
/// `bratio` does (DiDonato & Morris 1992): where `x` is near 1, `1 − x`
/// formed from the rounded `x` keeps only its absolute error, and a caller
/// that forms `y` by its own division (`x²/(df + x²)` beside `df/(df + x²)`)
/// keeps the small side's full relative precision.
pub(crate) fn beta_reg_parts(a: f64, b: f64, x: f64, y: f64) -> (f64, f64, bool) {
    beta_reg_kernel(a, b, x, y, None, false, NO_CONST).0
}

/// [`beta_reg_parts`] with the stored [`beta_const`] of the shapes.
#[cfg_attr(not(feature = "dist"), allow(dead_code))]
pub(crate) fn beta_reg_parts_with(
    k: BetaConst,
    a: f64,
    b: f64,
    x: f64,
    y: f64,
) -> (f64, f64, bool) {
    beta_reg_kernel(a, b, x, y, None, false, k).0
}

/// The tail the kernel evaluates at `(x, y)`, as a value, whether it is `1 − I_x(a, b)`, and
/// `x^a·y^b/B(a, b)`, which is `dI/dz` in `z = ln(x/y)`.
pub(crate) fn beta_mass_and_slope(
    k: BetaConst,
    a: f64,
    b: f64,
    x: f64,
    y: f64,
) -> (f64, bool, f64) {
    let ((m, e, complement), r) = beta_reg_kernel(a, b, x, y, None, false, k);
    let v = value_of_parts(m, e);
    let slope = if r > 0.0 {
        v / r
    } else {
        let (m, e) = brcomp(k, a, b, x, y, beta_lambda(a, b, x, y), true);
        value_of_parts(m, e)
    };
    (v, complement, slope)
}

/// [`beta_reg_parts`] for shapes with an integer above 2⁵³ among them, as
/// double-doubles (`dd_int`). Near the mean the tail depends on the shapes
/// through `λ = a − (a + b)·x`, which is formed here from the exact ones; in
/// `beta_reg_parts` it would be off by about a unit, 1e-9 relative in a tail.
/// Away from the mean the shapes are rounded to f64.
#[cfg_attr(not(feature = "dist"), allow(dead_code))]
pub(crate) fn beta_reg_parts_dd(a: Dd, b: Dd, x: f64, y: f64) -> (f64, f64, bool) {
    let (a, b) = (two_sum(a.0, a.1), two_sum(b.0, b.1));
    let exact = (a.0.max(b.0) < 1e290).then(|| BetaPoint::new(a, b, x, y));
    beta_reg_kernel(a.0, b.0, x, y, exact, false, NO_CONST).0
}

/// [`beta_reg_parts`] for a caller that holds the argument more precisely than the rounded `x` and `y`
/// (`FisherF`).
#[cfg_attr(not(feature = "dist"), allow(dead_code))]
pub(crate) fn beta_reg_parts_at(a: f64, b: f64, point: BetaPoint) -> (f64, f64, bool) {
    beta_reg_kernel(a, b, point.x.0, point.y.0, Some(point), false, NO_CONST).0
}

/// Both shapes above which the kernel takes `basym` near the mean. DiDonato & Morris take it from
/// 100; the undivided `bfrac` costs less than its coefficients up to about 2000 at equal shapes and
/// 900 at 1 to 5, at the same error.
const BASYM_FROM: f64 = 1000.0;

/// The branch of `beta_reg_kernel` for both shapes above `BASYM_FROM` and `λ` within
/// 0.03 of the smaller one; `None` elsewhere.
#[inline(always)]
fn beta_reg_near_mean(
    a: f64,
    b: f64,
    lambda: f64,
    exact: Option<BetaPoint>,
) -> Option<(f64, f64, bool)> {
    let min_ab = a.min(b);
    if min_ab > BASYM_FROM && lambda.abs() <= 0.03 * min_ab {
        let f = exact.map_or_else(
            || (a * rlog1(-lambda / a) + b * rlog1(lambda / b), 0.0),
            |p| p.deviance(a, b),
        );
        // λ ≥ 0 is the side x ≤ a/(a+b), whose mass is the smaller one.
        let ((m, e), complement) = if lambda >= 0.0 {
            (basym(a, b, f), false)
        } else {
            (basym(b, a, f), true)
        };
        return Some((m, e, complement));
    }
    None
}

/// `|λ|` within which `beta_reg_kernel` takes DiDonato & Morris's `bratio` route
/// for a shape ≤ 1 also where `bfrac` would evaluate the same side. Measured
/// against mpmath with each route forced, the small shape in [1e-3, 1] and the
/// large one in [20, 1e17], 36 points per `|λ|`: the fraction's worst relative
/// error is above `bgrat`'s through `|λ| = 6` (63ε against 12ε at 1, 22ε
/// against 6ε at 4, 7.8ε against 5.5ε at 6) and below it at 8 (5.4ε against
/// 7.5ε), where `bgrat` carries the rounding of its `z ≈ |λ|` into `e^{−z}`;
/// the same holds with the large shape up to 1e10 and beyond it. `bgrat` is
/// also the cheaper there (9% over `|λ|` in [3.5, 6]).
const SAME_SIDE_LAMBDA: f64 = 6.0;

/// [`beta_reg_parts`]; with `ln_i` the caller takes only `ln I` (`ln_beta_reg`),
/// so where `bfrac` evaluates `I` itself, `brcomp` skips `pow`.
/// `exact` is the point in double-double from the caller; without it the kernel forms
/// its own from `SHAPE_DD_FROM`. `k` is the stored `beta_const` of the shapes or
/// `NO_CONST`. Beside the parts it returns the ratio of the tail they
/// describe to `x^a·y^b/B(a, b)`, which the solver turns into the density, or 0
/// from a branch that does not form it.
///
/// Branches, in order: a subnormal shape, `subnormal_shape`; both shapes above
/// `BASYM_FROM` near the mean, `basym`; a shape ≤ 1, `subnormal_argument` at a
/// subnormal argument and `small_shape_upper` (`bpser`, `bup`, `bgrat`) where
/// `bfrac` would take the other side or `|λ| ≤ SAME_SIDE_LAMBDA`. The rest is
/// evaluated on the side below the reflection point `x = (a+1)/(a+b+2)`:
/// `int_shape_sum` where its second shape is an integer up to `INT_SHAPE_MAX`,
/// else `bfrac`.
pub(super) fn beta_reg_kernel(
    a: f64,
    b: f64,
    x: f64,
    y: f64,
    exact: Option<BetaPoint>,
    ln_i: bool,
    k: BetaConst,
) -> ((f64, f64, bool), f64) {
    if a.min(b) < f64::MIN_POSITIVE && a.min(b) > 0.0 {
        return (subnormal_shape(a, b, x, y, ln_i), 0.0);
    }
    let min_ab = a.min(b);
    let exact =
        exact.or_else(|| shapes_take_dd(a, b).then(|| BetaPoint::new((a, 0.0), (b, 0.0), x, y)));
    let lambda = exact.map_or_else(|| beta_lambda(a, b, x, y), |p| p.lambda.0);
    if let Some(parts) = beta_reg_near_mean(a, b, lambda, exact) {
        return (parts, 0.0);
    }
    // Below NR's reflection point `x < (a+1)/(a+b+2)`, that is `λ > 2x − 1`.
    // Tested on λ, formed above from whichever of `x`, `y` holds it to
    // relative precision: where `x` is within an ulp of 1 (`y` tiny, both
    // shapes huge) the ratio rounds onto `x`, and a test on `x` would send it
    // to the side whose fraction needs `λ > −1` with λ ≈ −500 and return `1 −`
    // garbage (1 + 6e-14 for 2.5e-14 at beta_reg(5e19, 5e3, 1 − 2⁻⁵³)). This way each
    // `bfrac` gets the `λ > −1` it needs from the same rounded λ.
    let lower = lambda > 2.0 * x - 1.0;
    // With a shape ≤ 1 DiDonato & Morris's `bratio` may evaluate `1 −
    // I_{x₀}(a₀, b₀)`, `x₀ = min(x, y)`, directly. Where `bfrac`'s side is
    // the other one, it would leave that value as `1 −` its complement, with
    // ε absolute (a small `I` at `b ≪ 1` above the reflection point, or the
    // `ln I` of an `I` near 1 at `a ≪ 1` below it); there `bratio`'s route is
    // taken instead. Where both take the same side, `bratio`'s route is
    // taken too within `SAME_SIDE_LAMBDA` of the reflection point: there the
    // fraction needs many terms with one shape large (x near 1) and keeps
    // their rounding, ~30ε at `|λ| ≈ 1` (`beta_reg(0.0058, 475025, 2.4e-6)`'s
    // complement), where `bgrat` stays under 12ε (see `SAME_SIDE_LAMBDA`).
    // Farther out the fraction holds ~5ε and `bgrat` would carry the rounding
    // of its `z ≈ |λ|` into `e^{−z}` (2e-14 relative at `z = 500`).
    if min_ab <= 1.0 {
        // The shape and argument on the side `small_shape_upper` takes.
        let (s, t, u) = if x <= 0.5 { (a, b, x) } else { (b, a, y) };
        if s <= 1.0 && u < f64::MIN_POSITIVE {
            if let Some((m, e)) = subnormal_argument(s, t, u, ln_i) {
                if value_of_parts(m, e) <= 0.5 {
                    return ((m, e, x <= 0.5), 0.0);
                }
            }
        }
    }
    if min_ab <= 1.0 && (lower != (x > 0.5) || lambda.abs() <= SAME_SIDE_LAMBDA) {
        let parts = if x <= 0.5 {
            small_shape_upper(a, b, x, y, k)
        } else {
            small_shape_upper(b, a, y, x, k)
        };
        if let Some((m, e)) = parts {
            return ((m, e, x <= 0.5), 0.0);
        }
    }
    // Taking the prefactor's `pow`s for `ln I` too would cost 27% more per
    // `ln_beta_reg` and 10% per t or F quantile (on whose every Newton step it
    // runs), for no gain in the log (see `brcomp_small`). The complement is
    // exponentiated by its caller (`log1p(−(1 − I))`), so it takes them.
    let (a, b, x, y, lambda, exact, use_pow) = if lower {
        (a, b, x, y, lambda, exact, !ln_i)
    } else {
        (b, a, y, x, -lambda, exact.map(BetaPoint::swap), true)
    };
    if int_shape(b) {
        if let Some((m, r)) = int_shape_sum(a, b, complement_of(x, y), (y, 0.0)) {
            return ((m, 0.0, !lower), r);
        }
    }
    let r = bfrac(a, b, x, y, lambda);
    let (scale, expo) = match exact {
        Some(p) if a.min(b) >= 8.0 => brcomp_exact(a, b, p),
        _ => brcomp(k, a, b, x, y, lambda, use_pow),
    };
    ((scale * r, expo, !lower), r)
}

/// [`beta_const`] for a distribution to store, where its cdf and sf would use it: `NO_CONST` for
/// shapes that mostly take `int_shape_sum` or `basym`.
#[cfg_attr(not(feature = "dist"), allow(dead_code))]
pub(crate) fn stored_beta_const(a: f64, b: f64) -> BetaConst {
    if a.min(b) > BASYM_FROM || int_shape(a) || int_shape(b) {
        NO_CONST
    } else {
        beta_const(a, b)
    }
}

#[cfg(test)]
mod tests;
