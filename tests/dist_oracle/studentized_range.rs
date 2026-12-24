//! `StudentizedRange`.
use crate::common::rel_err;
use commonstats::dist::continuous::{FisherF, Normal, StudentT, StudentizedRange};
use commonstats::dist::{ContinuousCdf, ContinuousDensity, Distribution};

/// The f64 just below 2: still the integral, within ~1e-15 of the k = 2 law.
const K_BELOW_2: f64 = f64::from_bits(0x3FFF_FFFF_FFFF_FFFF);

/// The f64 just above 2: the table, within ~1e-15 of the k = 2 law.
const K_ABOVE_2: f64 = f64::from_bits(0x4000_0000_0000_0001);

#[test]
fn studentizedrange_basic() {
    for k in [
        1.0,
        0.5,
        1e6 * (1.0 + f64::EPSILON),
        f64::NAN,
        f64::INFINITY,
    ] {
        assert!(StudentizedRange::new(k, 10.0).is_err(), "k = {k}");
    }
    for df in [0.0, -1.0, f64::NAN] {
        assert!(StudentizedRange::new(3.0, df).is_err(), "df = {df}");
    }
    let sr = StudentizedRange::new(3.0, f64::INFINITY).unwrap();
    assert_eq!(sr.mean(), None);
    assert_eq!(sr.variance(), None);
}

/// k = 2: `W = √2·|T_ν|`, so `sf(q) = 2·t_ν.sf(q/√2)` and `density(q) =
/// √2·t_ν.density(q/√2)`; at ν = ∞, `erfc(q/2)` and `e^{−q²/4}/√π`. Covers
/// the small-ν and deep-tail regions the mpmath grid samples sparsely.
#[test]
fn studentizedrange_k2_closed_form() {
    use commonstats::special::erfc;
    let r2 = core::f64::consts::SQRT_2;
    let levels = [0.5, 1e-3, 1e-10, 1e-30, 1e-100, 1e-300];
    let nus = [
        0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8,
    ];
    let check = |what: &str, k: f64, nu: f64, q: f64, got: f64, want: f64| {
        let rel = rel_err(got, want);
        assert!(
            rel <= 1e-12,
            "k = {k}, ν = {nu:e}, q = {q:e}: {what} = {got:e}, want {want:e} (rel {rel:e})"
        );
    };
    for (k, nu) in [2.0, K_BELOW_2, K_ABOVE_2]
        .into_iter()
        .flat_map(|k| nus.map(|nu| (k, nu)))
    {
        let t = StudentT::new(nu).unwrap();
        let sr = StudentizedRange::new(k, nu).unwrap();
        let mut qs: Vec<f64> = levels
            .iter()
            .map(|&p| r2 * t.isf(p / 2.0).unwrap())
            .filter(|q| q.is_finite())
            .collect();
        qs.push(f64::MAX);
        for q in qs {
            check("sf", k, nu, q, sr.sf(q), 2.0 * t.sf(q / r2));
            check("density", k, nu, q, sr.density(q), r2 * t.density(q / r2));
        }
    }
    let n = Normal::new(0.0, 1.0).unwrap();
    for k in [2.0, K_BELOW_2, K_ABOVE_2] {
        let sr = StudentizedRange::new(k, f64::INFINITY).unwrap();
        for p in levels {
            let q = r2 * n.isf(p / 2.0).unwrap();
            check("sf", k, f64::INFINITY, q, sr.sf(q), erfc(q / 2.0));
            let pdf = (-q * q / 4.0).exp() / core::f64::consts::PI.sqrt();
            check("density", k, f64::INFINITY, q, sr.density(q), pdf);
        }
    }
}

/// k = 2 at df far outside the fixture grid, where the mixing integrand's
/// knee lies far from the Gamma mode (about 2·ln q away at a small ν) or the
/// Gamma weight is far narrower than the range part (a large ν at a huge q):
/// there the quadrature needs more halvings than the bulk does. Truth as in
/// `studentizedrange_k2_closed_form`, and `ln sf_W(q) = ln P(F(1, ν) > q²/2)`.
#[test]
fn studentizedrange_extreme_df_converges() {
    let r2 = core::f64::consts::SQRT_2;
    let check = |what: &str, k: f64, nu: f64, q: f64, got: f64, want: f64| {
        let rel = rel_err(got, want);
        assert!(
            rel <= 1e-12,
            "k = {k}, ν = {nu:e}, q = {q:e}: {what} = {got:e}, want {want:e} (rel {rel:e})"
        );
    };
    for k in [2.0, K_BELOW_2, K_ABOVE_2] {
        for (nu, q) in [(1e-4, 1e25), (1e-4, 1e30), (0.01, 1e28)] {
            let t = StudentT::new(nu).unwrap();
            let sr = StudentizedRange::new(k, nu).unwrap();
            check("cdf", k, nu, q, sr.cdf(q), 1.0 - 2.0 * t.sf(q / r2));
            check("sf", k, nu, q, sr.sf(q), 2.0 * t.sf(q / r2));
        }
        for (nu, q) in [(1e5, 1778.0), (1e6, 1e5), (1e7, 1e6)] {
            let t = StudentT::new(nu).unwrap();
            let f = FisherF::new(1.0, nu).unwrap();
            let sr = StudentizedRange::new(k, nu).unwrap();
            let want = r2.ln() + t.log_density(q / r2);
            check("log_density", k, nu, q, sr.log_density(q), want);
            check("ln_sf", k, nu, q, sr.ln_sf(q), f.ln_sf(q * q / 2.0));
        }
    }
}

/// ν and q at the bottom of the f64 range. As q → 0 the density at k = 3 is
/// `(√3/π)·q·E[S²]`, `E[S²] = 1` at every ν. Every quantile here is above
/// f64::MAX, so ∞.
#[test]
fn studentizedrange_smallest_df() {
    for nu in [1e-200, 1e-300, 2.3e-308] {
        let sr = StudentizedRange::new(3.0, nu).unwrap();
        for q in [1e-300_f64, 5e-324] {
            let want = (3f64.sqrt() / core::f64::consts::PI).ln() + q.ln();
            let got = sr.log_density(q);
            assert!(
                rel_err(got, want) <= 1e-15,
                "ν {nu:e}, q {q:e}: log_density {got:e}, want {want:e}"
            );
        }
        for p in [1e-10, 0.1, 0.5, 0.9] {
            assert_eq!(
                sr.quantile(p),
                Ok(f64::INFINITY),
                "ν {nu:e}, quantile({p:e})"
            );
            assert_eq!(sr.isf(p), Ok(f64::INFINITY), "ν {nu:e}, isf({p:e})");
        }
    }
}

/// Large ν: the Gamma weight's exponent `−a·(eˣ − 1 − x)` near its mode,
/// where `x ~ 1/√a`, loses `√a·ε` if `eˣ − 1` is recovered from a rounded
/// `a·eˣ` (1e-13 at ν = 3e7, found by the property suite).
#[test]
fn studentizedrange_large_df_closed_form() {
    let r2 = core::f64::consts::SQRT_2;
    for (k, nu) in [2.0, K_BELOW_2, K_ABOVE_2]
        .into_iter()
        .flat_map(|k| [3.06e7, 1e8, 1e12].map(|nu| (k, nu)))
    {
        let t = StudentT::new(nu).unwrap();
        let sr = StudentizedRange::new(k, nu).unwrap();
        for q in [0.5, 2.368, 5.0] {
            let (sf, want) = (sr.sf(q), 2.0 * t.sf(q / r2));
            let (cdf, want_c) = (sr.cdf(q), 1.0 - want);
            assert!(
                rel_err(sf, want) <= 1e-14,
                "k = {k}, ν = {nu:e}, q = {q}: sf {sf:e} vs {want:e}"
            );
            assert!(
                rel_err(cdf, want_c) <= 1e-14,
                "k = {k}, ν = {nu:e}, q = {q}: cdf {cdf:e} vs {want_c:e}"
            );
        }
    }
}

/// ν = 0.0625 at q = 1.8e31: the cdf integrand (≈ 1) has the Gamma mode near
/// `x = 0` and the knee where `F_R(q·e^{x/2})` turns ~144 away, which one
/// quadrature cannot resolve to f64 (found by the property suite at
/// `quantile(0.99)`, 1e-12 off); the cdf there is `1 − sf`.
#[test]
fn studentizedrange_small_df_far_knee() {
    let t = StudentT::new(0.0625).unwrap();
    let q = 1.811_762_877_867_347_4e31;
    let sf = 2.0 * t.sf(q / core::f64::consts::SQRT_2);
    for k in [2.0, K_BELOW_2, K_ABOVE_2] {
        let sr = StudentizedRange::new(k, 0.0625).unwrap();
        assert!(
            rel_err(sr.sf(q), sf) <= 1e-14,
            "k = {k}: sf {:e} vs {sf:e}",
            sr.sf(q)
        );
        assert!(
            rel_err(sr.cdf(q), 1.0 - sf) <= 1e-15,
            "k = {k}: cdf {:e} vs {:e}",
            sr.cdf(q),
            1.0 - sf
        );
    }
}

/// k = 2: small q, where `StudentT::halves` would square an underflowing `x`.
/// Truth: `cdf(q) = q·d0·(1 − (ν + 1)q²/(12ν))`, `d0 = density(0)`; the
/// dropped term is O(q⁴). `ln_cdf` is continuous across its switch at cdf = ½.
#[test]
fn studentizedrange_k2_small_q() {
    for nu in [0.5, 1.0, 12.0, 1e4, f64::INFINITY] {
        let sr = StudentizedRange::new(2.0, nu).unwrap();
        let (d0, c) = if nu.is_infinite() {
            (1.0 / core::f64::consts::PI.sqrt(), 1.0 / 12.0)
        } else {
            let d0 = core::f64::consts::SQRT_2 * StudentT::new(nu).unwrap().density(0.0);
            (d0, (nu + 1.0) / (12.0 * nu))
        };
        for q in [1e-6, 1e-10, 1e-100, 1e-150, 1e-200, 1e-300] {
            let want = q * d0 * (1.0 - c * q * q);
            let got = sr.cdf(q);
            assert!(
                rel_err(got, want) <= 1e-14,
                "ν = {nu:e}, q = {q:e}: cdf {got:e} vs {want:e}"
            );
            let got = sr.ln_cdf(q);
            assert!(
                rel_err(got, want.ln()) <= 1e-14,
                "ν = {nu:e}, q = {q:e}: ln_cdf {got:e} vs {:e}",
                want.ln()
            );
            let got = sr.ln_sf(q);
            assert!(
                rel_err(got, (-want).ln_1p()) <= 1e-14,
                "ν = {nu:e}, q = {q:e}: ln_sf {got:e} vs {:e}",
                (-want).ln_1p()
            );
        }
        // Subnormal q: the cdf is `q·d0` to the last bit of the subnormal, and
        // its log comes from `ln q`, not from the rounded value.
        for q in [5e-324, 1e-323] {
            let want = q * d0;
            assert_eq!(sr.cdf(q), want, "ν = {nu:e}, q = {q:e}");
            let got = sr.ln_cdf(q);
            let want = q.ln() + d0.ln();
            assert!(
                rel_err(got, want) <= 1e-15,
                "ν = {nu:e}, q = {q:e}: ln_cdf {got:e} vs {want:e}"
            );
        }
        let m = sr.quantile(0.5).unwrap();
        for q in [m * (1.0 - 1e-12), m * (1.0 + 1e-12)] {
            let d = (sr.ln_cdf(q) - sr.cdf(q).ln()).abs();
            assert!(d <= 4.0 * f64::EPSILON, "ν = {nu:e}, q = {q:e}: {d:e}");
        }
    }
}

/// k = 2 far-tail quantiles keep the closed form's precision: the root is
/// polished on the linear cdf or sf, not on `exp` of its log (which keeps only
/// `|ln α|·ε`, 8e-14 at α = 1e-300). Truth: the reference values.
#[test]
fn studentizedrange_k2_far_tail_quantile() {
    for (nu, alpha, upper, want) in [
        (22.0, 1e-300, false, 1.792_703_249_367_610_6e-300),
        (1e4, 1e-300, false, 1.772_498_162_805_611_3e-300),
        (1.0, 1e-200, false, 2.221_441_469_079_183_2e-200),
        (5.0, 1e-300, true, 2.547_861_229_111_451_6e60),
    ] {
        let sr = StudentizedRange::new(2.0, nu).unwrap();
        let got = if upper {
            sr.isf(alpha).unwrap()
        } else {
            sr.quantile(alpha).unwrap()
        };
        assert!(
            rel_err(got, want) <= 1e-14,
            "ν = {nu}, α = {alpha:e}, upper {upper}: {got:e} vs {want:e}"
        );
    }
}

/// k = 2 at tiny ν and large q, where `P(T > q/√2)` is close to ½ and the
/// cdf is what is left of it. mpmath at 900 digits, `1 − I_z(ν/2, ½)`,
/// `z = ν/(ν + q²/2)`: (ν, q, cdf, ln cdf, ln sf).
#[test]
fn studentizedrange_k2_tiny_df() {
    for (nu, q, cdf, ln_cdf, ln_sf) in [
        (
            f64::MIN_POSITIVE,
            10.0,
            7.94011749901324e-306,
            -702.519110382664,
            -7.94011749901324e-306,
        ),
        (
            f64::MIN_POSITIVE,
            1e30,
            9.425909849261973e-306,
            -702.3475761917724,
            -9.425909849261973e-306,
        ),
        (
            1e-300,
            1e30,
            4.148118903292082e-298,
            -684.747702757059,
            -4.148118903292082e-298,
        ),
        (
            1e-12,
            1e250,
            5.898083572228183e-10,
            -21.25122345006007,
            -5.898083573967553e-10,
        ),
        (
            1e-8,
            1e300,
            7.003299895344368e-06,
            -11.86912910636883,
            -7.003324418563576e-06,
        ),
    ] {
        let sr = StudentizedRange::new(2.0, nu).unwrap();
        for (what, got, want) in [
            ("cdf", sr.cdf(q), cdf),
            ("ln_cdf", sr.ln_cdf(q), ln_cdf),
            ("ln_sf", sr.ln_sf(q), ln_sf),
        ] {
            assert!(
                rel_err(got, want) <= 1e-13,
                "ν = {nu:e}, q = {q:e}: {what} {got:e} vs {want:e}"
            );
        }
    }
}

/// k = 2: `ln_sf` where the sf underflows or nearly does. `F(1, ν) = T²`, so
/// `ln sf(q) = ln P(F(1, ν) > q²/2)`; at ν = ∞ it is `ln 2 + ln Φ(−q/√2)`.
#[test]
fn studentizedrange_k2_far_tail_log() {
    for (nu, q) in [
        (0.5, 1e30),
        (1.0, 1e150),
        (12.0, 1e3),
        (12.0, 1e10),
        (1e4, 200.0),
    ] {
        let sr = StudentizedRange::new(2.0, nu).unwrap();
        let want = FisherF::new(1.0, nu).unwrap().ln_sf(q * q / 2.0);
        let got = sr.ln_sf(q);
        assert!(
            rel_err(got, want) <= 1e-14,
            "ν = {nu:e}, q = {q:e}: ln_sf {got:e} vs {want:e}"
        );
    }
    let sr = StudentizedRange::new(2.0, f64::INFINITY).unwrap();
    let n = Normal::new(0.0, 1.0).unwrap();
    for q in [10.0, 60.0, 100.0, 1e3] {
        let want = core::f64::consts::LN_2 + n.ln_sf(q / core::f64::consts::SQRT_2);
        let got = sr.ln_sf(q);
        assert!(
            rel_err(got, want) <= 1e-14,
            "q = {q:e}: ln_sf {got:e} vs {want:e}"
        );
    }
    assert_eq!(sr.sf(100.0), 0.0);
}

/// Far tails for 2 < k ≤ 1000 keep the bulk's relative error: the large part of
/// the log (`|ln p|` up to 691) is a closed form in double-double, not part of
/// the quadrature's f64 sum. Truth: the reference values; at df = ∞, `F_R(w) → √k·(w/√(2π))^{k−1}`.
#[test]
fn studentizedrange_far_tails() {
    let near = |what: &str, k: f64, df: f64, x: f64, got: f64, want: f64| {
        assert!(
            rel_err(got, want) <= 1e-14,
            "k = {k}, df = {df}: {what}({x:e}) {got:e} vs {want:e}"
        );
    };
    let sr = |k, df| StudentizedRange::new(k, df).unwrap();
    for (k, df, x, want) in [
        (5.0, 1.0, 1.5575369915376208e-75, 1.0e-300),
        (11.0, 5.0, 1.7027098287428673e-30, 1.0000000000000009e-300),
        (3.0, 2154.0, 1.9046256137279146e-150, 9.999999999999999e-301),
        (
            3.0,
            f64::INFINITY,
            1e-60,
            3f64.sqrt() * 1e-120 / core::f64::consts::TAU,
        ),
    ] {
        near("cdf", k, df, x, sr(k, df).cdf(x), want);
    }
    for (k, df, x, want) in [
        (11.0, 1.0, 2.5315861437676294e300, 1.0e-300),
        (7.0, 5.0, 3.946661836424657e60, 1.0000000000000004e-300),
    ] {
        near("sf", k, df, x, sr(k, df).sf(x), want);
    }
    for (k, df, x, want) in [
        (7.0, 2154.0, 62.19720551936411, 1.6393571064221376e-299),
        (18.0, 10000.0, 54.48563393066785, 2.3737661039718113e-299),
    ] {
        near("density", k, df, x, sr(k, df).density(x), want);
    }
    for (k, df, q, want) in [
        (3.0, 464.0, 1e-300, 1.9046256137279146e-150),
        (
            3.0,
            17270.0,
            4.0801571645189073e-280,
            3.8472292551861485e-140,
        ),
    ] {
        near("quantile", k, df, q, sr(k, df).quantile(q).unwrap(), want);
    }
    for (k, df, q, want) in [
        (3.0, 1.0, 1e-300, 1.350474474235659e300),
        (100.0, 1.0, 1e-200, 4.0015404945686666e200),
    ] {
        near("isf", k, df, q, sr(k, df).isf(q).unwrap(), want);
    }
}

/// The table's ends. At k = 1000 (the table) and the next f64 above (the
/// integral) `ln_cdf`, `ln_sf` and `log_density` agree to 1e-14 of
/// `max(1, |ln|)`, at finite df and at df = ∞. Where `w`
/// underflows (q below e^−745 at df = ∞), `ln F_R` comes from `ln w`:
/// `F_R(w) → k·w^{k−1}·(2π)^{−(k−1)/2}/√k`. Past `w = 52`, where `erfc(w/2)`
/// underflows, `ln S_R = ln(k(k−1)/2) + ln erfc(w/2)` (the rest is below
/// 1e-16 there).
#[test]
fn studentizedrange_table_edges() {
    let k_above = f64::from_bits(1000f64.to_bits() + 1);
    for df in [3.0, 40.0, f64::INFINITY] {
        let (tab, int) = (
            StudentizedRange::new(1000.0, df).unwrap(),
            StudentizedRange::new(k_above, df).unwrap(),
        );
        let med = int.quantile(0.5).unwrap();
        for q in [0.3 * med, 0.8 * med, med, 1.2 * med, 2.0 * med] {
            for (what, a, b) in [
                ("ln_cdf", tab.ln_cdf(q), int.ln_cdf(q)),
                ("ln_sf", tab.ln_sf(q), int.ln_sf(q)),
                ("log_density", tab.log_density(q), int.log_density(q)),
            ] {
                assert!(
                    (a - b).abs() <= 1e-14 * b.abs().max(1.0),
                    "df = {df}, q = {q}: {what} table {a:e}, integral {b:e}"
                );
            }
        }
    }
    let ln_2pi = (2.0 * core::f64::consts::PI).ln();
    for k in [3.0, 5.5, 37.0] {
        let sr = StudentizedRange::new(k, f64::INFINITY).unwrap();
        for q in [1e-200_f64, 1e-310, 5e-324] {
            let want = k.ln() + (k - 1.0) * q.ln() - 0.5 * (k - 1.0) * ln_2pi - 0.5 * k.ln();
            let got = sr.ln_cdf(q);
            assert!(
                rel_err(got, want) <= 1e-14,
                "k = {k}, q = {q:e}: ln_cdf {got:e} vs {want:e}"
            );
        }
        let n = Normal::new(0.0, 1.0).unwrap();
        for q in [60.0, 100.0, 1e3] {
            let want = (k * (k - 1.0) / 2.0).ln()
                + core::f64::consts::LN_2
                + n.ln_sf(q / core::f64::consts::SQRT_2);
            let got = sr.ln_sf(q);
            assert!(
                rel_err(got, want) <= 1e-14,
                "k = {k}, q = {q}: ln_sf {got:e} vs {want:e}"
            );
        }
    }
}

#[test]
fn studentizedrange_edges() {
    let inv_sqrt_pi = 1.0 / core::f64::consts::PI.sqrt();
    for df in [5.0, f64::INFINITY] {
        for k in [1.5, 2.0, 3.0] {
            let sr = StudentizedRange::new(k, df).unwrap();
            assert_eq!(sr.cdf(0.0), 0.0);
            assert_eq!(sr.sf(0.0), 1.0);
            assert_eq!(sr.cdf(-1.0), 0.0);
            assert_eq!(sr.sf(-1.0), 1.0);
            assert_eq!(sr.cdf(f64::INFINITY), 1.0);
            assert_eq!(sr.sf(f64::INFINITY), 0.0);
            assert!(sr.cdf(f64::NAN).is_nan());
            assert!(sr.sf(f64::NAN).is_nan());
            assert!(sr.density(f64::NAN).is_nan());
            assert_eq!(sr.density(-1.0), 0.0);
        }
        assert_eq!(
            StudentizedRange::new(1.5, df).unwrap().density(0.0),
            f64::INFINITY
        );
        assert_eq!(StudentizedRange::new(3.0, df).unwrap().density(0.0), 0.0);
        let want = if df == f64::INFINITY {
            inv_sqrt_pi
        } else {
            core::f64::consts::SQRT_2 * StudentT::new(df).unwrap().density(0.0)
        };
        let got = StudentizedRange::new(2.0, df).unwrap().density(0.0);
        assert!(
            rel_err(got, want) <= 1e-12,
            "k = 2, df = {df}: {got:e} vs {want:e}"
        );
    }
}

/// `F_R(w) ~ w^{k−1}` spreads the mass over many decades of q as k → 1⁺.
#[test]
fn studentizedrange_k_near_one_is_finite_and_monotone() {
    for df in [1.0, f64::INFINITY] {
        let sr = StudentizedRange::new(1.0 + 1e-6, df).unwrap();
        let mut prev = 0.0;
        for q in [1e-300, 1e-10, 1e-3, 1.0, 10.0] {
            let (c, s) = (sr.cdf(q), sr.sf(q));
            assert!(
                c.is_finite() && (0.0..=1.0).contains(&c) && c >= prev,
                "df = {df}, q = {q:e}: cdf {c:e} (previous {prev:e})"
            );
            assert!(
                (c + s - 1.0).abs() <= 1e-15,
                "df = {df}, q = {q:e}: cdf + sf − 1 = {:e}",
                c + s - 1.0
            );
            prev = c;
        }
    }
}

/// No finite-df switch to the df = ∞ formula: the gap to it must still shrink
/// as 1/df at df = 1e8 → 1e9 (a switch makes it 0), and tiny df must stay finite.
#[test]
fn studentizedrange_large_and_tiny_df() {
    // q at sf 1e-3 for df = ∞ (scipy `studentized_range(k, inf).isf(1e-3)`).
    for (k, q) in [
        (2.0, 4.653_507_531_026_965),
        (5.0, 5.483_753_686_172_636),
        (100.0, 7.314_093_840_195_487),
    ] {
        let inf = StudentizedRange::new(k, f64::INFINITY).unwrap();
        let rel = |df: f64| rel_err(StudentizedRange::new(k, df).unwrap().sf(q), inf.sf(q));
        let (r8, r9) = (rel(1e8), rel(1e9));
        assert!(
            r9 > 0.0 && (r8 / r9 - 10.0).abs() <= 0.1,
            "k = {k}: sf vs df = ∞, rel {r8:e} at df = 1e8, {r9:e} at 1e9"
        );
    }
    let sr = StudentizedRange::new(5.0, 1e-3).unwrap();
    for q in [1.0, 1e10, 1e300] {
        let s = sr.sf(q);
        assert!(s > 0.0 && s <= 1.0, "df = 1e-3, q = {q:e}: sf {s:e}");
    }
}

/// `sf(isf(p)) = p` and `cdf(quantile(p)) = p` to 1e-12 times the slope
/// `|d ln mass/d ln q|`, which sets how far a root accurate to ε moves the
/// mass. A root past the f64 range (`p = 1e-300` with a heavy tail) must come
/// back as 0 or ∞, with the mass at the last representable q still beyond p.
/// A lower-tail target has no Bonferroni seed, so Newton starts from 1
/// (k = 100, df = 5, p = 1e-300 is the far case).
#[test]
fn studentizedrange_round_trip() {
    for k in [1.5, 2.0, 5.0, 100.0] {
        for df in [0.5, 5.0, f64::INFINITY] {
            let sr = StudentizedRange::new(k, df).unwrap();
            for p in [1e-300, 1e-10, 0.05, 0.5] {
                for upper in [false, true] {
                    let (q, mass) = if upper {
                        let q = sr.isf(p).unwrap();
                        (q, sr.sf(q))
                    } else {
                        let q = sr.quantile(p).unwrap();
                        (q, sr.cdf(q))
                    };
                    let at = format!("k = {k}, df = {df}, p = {p:e}, upper = {upper}: q = {q:e}");
                    if q == 0.0 {
                        assert!(!upper && sr.cdf(5e-324) >= p, "{at}");
                        continue;
                    }
                    if q == f64::INFINITY {
                        assert!(upper && sr.sf(f64::MAX) >= p, "{at}");
                        continue;
                    }
                    let slope = q * sr.density(q) / p;
                    let rel = rel_err(mass, p);
                    assert!(
                        rel <= 1e-12 * slope.max(1.0),
                        "{at}: mass {mass:e} (rel {rel:e}, slope {slope:e})"
                    );
                }
            }
        }
    }
}
