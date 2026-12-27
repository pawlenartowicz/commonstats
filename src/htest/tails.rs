//! p-values of t, F and normal statistics, each tail computed directly.
use crate::Sidedness;
use crate::math;
use crate::special::erfc;
use crate::special::incomplete::{beta_reg_parts, f_sf_sum, pq_from_parts};
use crate::special::student;

/// p-value of a t statistic with `df` degrees of freedom for `side`.
///
/// The tail beyond `|t|` is `student::tail`, the two-sided p-value twice it, and
/// the tail on the side of 0 one minus it. Where `student::tail` gives none (a
/// tail below 1e-305, a Welch `df` that is NaN) it is `½·I_x(df/2, ½)`, the
/// kernel given `x = df/(df + t²)` and `y = t²/(df + t²)`, each formed by its own
/// division: from `x` alone `1 − x` would keep no digits of a small `t²/df`.
pub(crate) fn t_p(t: f64, df: f64, side: Sidedness) -> f64 {
    if t.is_nan() {
        return f64::NAN;
    }
    let mut beyond = student::tail(df, student::density_at_0(df), t);
    if beyond.is_nan() {
        let t2 = t * t;
        // The limit, also where df is NaN (Welch df of two samples without spread).
        beyond = if t2 == f64::INFINITY {
            0.0
        } else {
            let (m, e, flipped) = beta_reg_parts(df / 2.0, 0.5, df / (df + t2), t2 / (df + t2));
            0.5 * pq_from_parts(m, e, flipped).0
        };
    }
    match (side, t > 0.0) {
        (Sidedness::TwoSided, _) => 2.0 * beyond,
        (Sidedness::Greater, true) | (Sidedness::Less, false) => beyond,
        _ => 1.0 - beyond,
    }
}

/// `(P(F ≤ f), P(F > f))` from one kernel call at `y = d1·f/(d2 + d1·f)` and `z = d2/(d2 + d1·f)`,
/// each by its own division: `1 −` the one near 1 would keep only its absolute error, which a df of
/// 1 carries into both tails at about the square root of its size.
fn f_tails(f: f64, d1: f64, d2: f64) -> (f64, f64) {
    let num = d1 * f;
    // Where d1·f is ∞ (f = ∞ or an overflowing product) the quotient would be ∞/∞.
    if num == f64::INFINITY {
        return (1.0, 0.0);
    }
    let (y, z) = (num / (d2 + num), d2 / (d2 + num));
    if y <= 0.0 {
        return (0.0, 1.0);
    }
    let (m, e, complement) = beta_reg_parts(d1 / 2.0, d2 / 2.0, y, z);
    pq_from_parts(m, e, complement)
}

/// Upper-tail p for an F statistic.
pub(crate) fn f_sf(f: f64, d1: f64, d2: f64) -> f64 {
    f_sf_sum(f, d1, d2).unwrap_or_else(|| f_tails(f, d1, d2).1)
}

/// Lower-tail probability for an F statistic, evaluated directly so a small cdf keeps its relative
/// accuracy (1 − sf would keep only ε absolute).
pub(crate) fn f_cdf(f: f64, d1: f64, d2: f64) -> f64 {
    f_tails(f, d1, d2).0
}

/// Twice the smaller tail of an F statistic, at most 1. NaN for NaN `f` (0/0
/// for two constant samples), as R.
pub(crate) fn f_two_sided(f: f64, d1: f64, d2: f64) -> f64 {
    if f.is_nan() {
        return f64::NAN;
    }
    let (lo, hi) = f_tails(f, d1, d2);
    (2.0 * lo.min(hi)).min(1.0)
}

/// Standard normal p-value of `z` for `side`, each tail from its own `erfc`.
pub(crate) fn normal_p(z: f64, side: Sidedness) -> f64 {
    let sf = |z: f64| 0.5 * erfc(z / core::f64::consts::SQRT_2);
    match side {
        Sidedness::Greater => sf(z),
        Sidedness::Less => sf(-z),
        Sidedness::TwoSided => 2.0 * sf(math::fabs(z)),
    }
}

/// p-value for `side` from the two tails of a discrete statistic, each with
/// its observed value, `upper` when that value lies above the centre of the
/// null. Two-sided it is twice the smaller tail, at most 1, and takes the
/// second tail only where the first is above ½.
pub(super) fn side_p(
    side: Sidedness,
    upper: bool,
    less: impl Fn() -> f64,
    greater: impl Fn() -> f64,
) -> f64 {
    match side {
        Sidedness::Less => less(),
        Sidedness::Greater => greater(),
        Sidedness::TwoSided => {
            let p = if upper { greater() } else { less() };
            // The two tails sum to at least 1, so one up to ½ is the smaller.
            if p <= 0.5 {
                2.0 * p
            } else {
                (2.0 * if upper { less() } else { greater() }).min(1.0)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{f_cdf, f_sf, t_p};
    use crate::Sidedness;

    /// A small `t²/df`: `1 − p` would be rounded away in `1 − df/(df + t²)`.
    /// mpmath at 60 digits.
    #[test]
    fn t_p_small_t() {
        for (t, df, p) in [
            (3.5e-7, 1e4, 0.999_999_720_747_385_1),
            (0.0035, 1e4, 0.997_207_479_553_183_2),
            (4.2e-8, 30.0, 0.999_999_966_766_896_5),
            (1e-9, 12.5, 0.999_999_999_217_898_1),
            (0.0025, 1e7, 0.998_005_290_725_683_2),
        ] {
            let got = t_p(t, df, Sidedness::TwoSided);
            assert!(((got - p) / p).abs() < 1e-15, "t {t} df {df}: {got} vs {p}");
        }
        assert_eq!(t_p(0.0, 52.0, Sidedness::TwoSided), 1.0);
    }

    /// Both F tails at both ends of their arguments, against mpmath (60 digits): with `1 − z` formed
    /// from a rounded `z`, the first sf here is off by 8e-11 and the cdf at (1e20; 3, 1) by 7e-11.
    /// `d1` even and odd, below and above the closed sum.
    #[test]
    fn f_tails_keep_the_small_argument() {
        for (f, d1, d2, cdf, sf) in [
            (
                1.1e-10,
                1.0,
                202.0,
                8.357933533268997e-6,
                0.9999916420664667,
            ),
            (1e-20, 1.0, 5.0, 7.592133796449888e-11, 0.9999999999240787),
            (1e12, 7.0, 1.0, 0.9999992300170983, 7.69982901664388e-7),
            (1e20, 3.0, 1.0, 0.9999999999264895, 7.351051938957227e-11),
            (3.5, 1.0, 30.0, 0.9288479807408653, 0.07115201925913466),
            (2.5, 4.0, 33.7, 0.9390862187549828, 0.06091378124501719),
            (1.2, 20.0, 20.0, 0.656285451224735, 0.343714548775265),
            (30.0, 2.0, 10.0, 0.9999405009817338, 5.949901826619861e-5),
            (1.4, 22.0, 60.0, 0.8475718040748285, 0.152_428_195_925_171_5),
        ] {
            assert!(
                (f_cdf(f, d1, d2) / cdf - 1.0).abs() < 4e-15,
                "cdf {f} {d1} {d2}"
            );
            assert!(
                (f_sf(f, d1, d2) / sf - 1.0).abs() < 4e-15,
                "sf {f} {d1} {d2}"
            );
        }
        for d1 in [1.0, 4.0] {
            assert_eq!((f_cdf(0.0, d1, 5.0), f_sf(0.0, d1, 5.0)), (0.0, 1.0));
            for f in [f64::INFINITY, f64::MAX] {
                assert_eq!((f_cdf(f, d1, 5.0), f_sf(f, d1, 5.0)), (1.0, 0.0));
            }
        }
    }
}
