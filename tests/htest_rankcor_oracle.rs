//! Spearman's and Kendall's correlation tests against integer counts of the
//! orders, exact rationals and mpmath, cross-checked with SciPy and R
//! (`scripts/gen_oracle.py htest_rankcor`).
use commonstats::htest::null;
use commonstats::resample::draw_permutation;
use commonstats::{
    Bivariate, BivariateH, CorMethod, EffectKind, Method, Sidedness, StatError, TestResult,
    kendall_tau, spearman,
};
use serde::Deserialize;

mod common;
use common::{Tol, assert_close, assert_perm_null, load};

const AN: Method = Method::Analytic;
const SIDES: [Sidedness; 3] = [Sidedness::Less, Sidedness::Greater, Sidedness::TwoSided];
const RANKED: [CorMethod; 2] = [CorMethod::Spearman, CorMethod::Kendall];

fn rel(rel: f64) -> Tol {
    Tol { rel, abs: 0.0 }
}

fn test(a: &[f64], b: &[f64], m: CorMethod, s: Sidedness, by: Method) -> TestResult {
    let f = Bivariate::fit(a, b, m).unwrap();
    f.test(BivariateH::Zero, s, by).unwrap()
}

#[derive(Deserialize)]
struct Null {
    /// `(n, counts)`: orders of n by Σ(i − π(i))²/2, up to the middle.
    spearman_counts: Vec<(usize, Vec<u64>)>,
    spearman_approx: Vec<(usize, f64, f64)>,
    kendall: Vec<(usize, f64, f64)>,
}

/// `P(Q ≤ q)` for every q of the lattice, from the counts up to its middle.
fn exact_cdf(n: usize, half: &[u64]) -> Vec<f64> {
    let top = (n * n * n - n) / 6;
    let total: u64 = (2..=n as u64).product();
    let mut sum = 0;
    (0..=top)
        .map(|q| {
            sum += half[q.min(top - q)];
            sum as f64 / total as f64
        })
        .collect()
}

#[test]
fn spearman_exact_null() {
    let mut points = 0;
    for (n, half) in load::<Null>("rankcor_null").spearman_counts {
        if n > 14 {
            continue;
        }
        for (q, want) in exact_cdf(n, &half).into_iter().enumerate() {
            let got = null::spearman_cdf(q as f64, n);
            assert_close(&format!("n {n} q {q}"), got, want, rel(3e-16));
            points += 1;
        }
    }
    assert_eq!(points, 1831);
}

#[test]
fn spearman_corrected_tail_matches_mpmath() {
    let rows = load::<Null>("rankcor_null").spearman_approx;
    for &(n, q, want) in &rows {
        let got = null::spearman_cdf(q, n);
        // One rounding of t moves the tail by t² ε, t² = (n − 2) r²/(1 − r²).
        let m = n as f64;
        let r = 1.0 - 12.0 * q / (m * m * m - m);
        let t2 = (m - 2.0) * r * r / (1.0 - r * r).max(1.0 / m);
        let tol = (1e-14 + f64::EPSILON * t2).min(1e-12);
        assert_close(&format!("n {n} q {q}"), got, want, rel(tol));
    }
    assert_eq!(rows.len(), 148);
}

/// The bounds of the table in `Bivariate::test`: the largest error of the
/// two-sided p, relative to the exact one, over the p at or above each level.
/// Below 1e-6 the p is never too large, and that of a perfect order is exact.
#[test]
fn spearman_corrected_tail_error_against_exact() {
    let counts = load::<Null>("rankcor_null").spearman_counts;
    for (n, bound) in [
        (15, [0.0039, 0.0072, 0.080, 0.44, 0.80, 0.99]),
        (16, [0.0041, 0.0082, 0.070, 0.38, 0.74, 0.96]),
        (17, [0.0041, 0.0075, 0.062, 0.34, 0.69, 0.92]),
        (18, [0.0040, 0.0067, 0.057, 0.31, 0.64, 0.88]),
        (19, [0.0039, 0.0057, 0.053, 0.28, 0.59, 0.84]),
        (20, [0.0037, 0.0046, 0.050, 0.26, 0.55, 0.80]),
    ] {
        let (_, half) = counts.iter().find(|c| c.0 == n).unwrap();
        let mut worst = [0.0f64; 6];
        for (q, p) in exact_cdf(n, half).into_iter().enumerate() {
            let ratio = null::spearman_cdf(q as f64, n) / p;
            let e = (ratio - 1.0).abs();
            if q == 0 {
                assert!(e < 1e-15, "n {n}: perfect order off by {e:e}");
            }
            if 2.0 * p < 1e-6 {
                assert!(ratio < 1.0 + 1e-15, "n {n} q {q}: p too large, {ratio}");
            }
            for (w, level) in worst.iter_mut().zip([1e-2, 1e-3, 1e-4, 1e-6, 1e-8, 1e-10]) {
                if (level..=0.5).contains(&(2.0 * p)) || p > 0.5 {
                    *w = w.max(e);
                }
            }
        }
        for (w, b) in worst.iter().zip(bound) {
            assert!(*w <= b, "n {n}: {worst:?}");
        }
    }
}

#[test]
fn kendall_exact_null() {
    let rows = load::<Null>("rankcor_null").kendall;
    for &(n, d, want) in &rows {
        assert_close(
            &format!("n {n} d {d}"),
            null::kendall_cdf(d, n),
            want,
            rel(4e-15),
        );
    }
    assert!(rows.len() > 1000, "{}", rows.len());
}

#[derive(Deserialize)]
struct Case {
    name: String,
    a: Vec<f64>,
    b: Vec<f64>,
    rho: f64,
    /// null for a perfect order, t = ±∞.
    t: Option<f64>,
    s: f64,
    tau: f64,
    /// Less, greater, two-sided.
    spearman_p: [f64; 3],
    kendall_p: [f64; 3],
    ci: Vec<(f64, f64, f64)>,
}

#[test]
fn samples_match_the_definitions() {
    let cases = load::<Vec<Case>>("htest_rankcor");
    for c in &cases {
        let l = &c.name;
        let (n, t) = (c.a.len() as f64, c.t.unwrap_or(f64::INFINITY * c.rho));
        let [sp, ke] = RANKED.map(|m| Bivariate::fit(&c.a, &c.b, m).unwrap());
        let value = |f: &Bivariate, k| f.effect_size(BivariateH::Zero, k).unwrap();
        assert_close(l, spearman(&c.a, &c.b).unwrap(), c.rho, rel(1e-15));
        assert_close(l, kendall_tau(&c.a, &c.b).unwrap(), c.tau, rel(1e-15));
        for (f, kind, v) in [
            (&sp, EffectKind::SpearmanRho, spearman(&c.a, &c.b)),
            (&ke, EffectKind::KendallTauB, kendall_tau(&c.a, &c.b)),
        ] {
            for k in [EffectKind::Default, kind] {
                let e = value(f, k);
                assert_eq!((e.kind, Ok(e.value)), (kind, v.clone()), "{l}");
            }
        }
        if c.t.is_none() {
            assert_eq!(
                [c.rho.abs(), value(&ke, EffectKind::Default).value],
                [1.0, c.tau]
            );
        }
        for (i, side) in SIDES.into_iter().enumerate() {
            let r = sp.test(BivariateH::Zero, side, AN).unwrap();
            assert_eq!((r.df, r.df2, r.side), (Some(n - 2.0), None, side), "{l}");
            // The documented way to SciPy's p, which R and SciPy give with ties.
            #[cfg(feature = "dist")]
            if l.starts_with("ties") && side == Sidedness::TwoSided {
                use commonstats::dist::{ContinuousCdf, StudentT};
                let t = StudentT::new(r.df.unwrap()).unwrap();
                assert_close(l, 2.0 * t.sf(r.statistic.abs()), r.p_value, rel(1e-14));
            }
            if t.is_infinite() {
                assert_eq!(r.statistic, t, "{l}");
            } else {
                assert_close(l, r.statistic, t, rel(2e-15));
            }
            let label = format!("{l}: spearman {side:?}");
            // One rounding of t moves the tail by t² ε.
            let tol = (1e-14 + f64::EPSILON * t * t).min(1e-12);
            assert_close(&label, r.p_value, c.spearman_p[i], rel(tol));
            let r = ke.test(BivariateH::Zero, side, AN).unwrap();
            assert_eq!((r.statistic, r.df2, r.side), (c.s, None, side), "{l}");
            assert!(r.df.is_none());
            let label = format!("{l}: kendall {side:?}");
            // At heavy ties z is 18, and a tail has the condition z².
            let tol = if l.starts_with("heavy") { 1e-13 } else { 1e-14 };
            assert_close(&label, r.p_value, c.kendall_p[i], rel(tol));
        }
        for &(level, lower, upper) in &c.ci {
            let ci = sp.ci(BivariateH::Zero, level).unwrap();
            // An end is a difference on the scale of atanh(r_s), so near 0 the
            // error is absolute.
            assert_close(
                &format!("{l}: ci {level}"),
                ci.lower,
                lower,
                Tol {
                    rel: 1e-14,
                    abs: 3e-16,
                },
            );
            assert_close(
                &format!("{l}: ci {level}"),
                ci.upper,
                upper,
                Tol {
                    rel: 1e-14,
                    abs: 3e-16,
                },
            );
        }
        assert_eq!(c.ci.is_empty(), n < 4.0);
    }
    assert!(cases.len() >= 30, "{}", cases.len());
}

/// S, and the pairs not tied in `a` and in `b`, over all pairs.
fn all_pairs(a: &[f64], b: &[f64]) -> (f64, f64, f64) {
    let sign = |x: f64, y: f64| f64::from(i8::from(x > y) - i8::from(x < y));
    let (mut s, mut pa, mut pb) = (0.0, 0.0, 0.0);
    for i in 0..a.len() {
        for k in 0..i {
            let (x, y) = (sign(a[i], a[k]), sign(b[i], b[k]));
            s += x * y;
            pa += x.abs();
            pb += y.abs();
        }
    }
    (s, pa, pb)
}

/// Samples of 2 to 80 values on few or many levels, some ±∞ and −0, and for
/// each three permutation draws, whose S counts the shuffled pairs.
#[test]
fn kendall_counts_match_all_pairs() {
    let mut idx = [0u32; 80];
    let mut draw = |n: usize, k: u64| -> Vec<u32> {
        draw_permutation(80, k, 7, &mut idx).unwrap();
        idx[..n].to_vec()
    };
    let mut k = 0;
    for n in 2..=80 {
        for levels in [2, 4, 9, 80] {
            let mut sample = || -> Vec<f64> {
                k += 1;
                let value = |v: u32| match v % levels {
                    0 => f64::NEG_INFINITY,
                    1 => -0.0,
                    2 if v % 2 == 0 => 0.0,
                    3 => f64::INFINITY,
                    v => f64::from(v) * 0.1,
                };
                draw(n, k).into_iter().map(value).collect()
            };
            let (a, b) = (sample(), sample());
            let label = format!("{a:?} {b:?}");
            let (s, pa, pb) = all_pairs(&a, &b);
            let tau = kendall_tau(&a, &b).unwrap();
            let want = s / (pa * pb).sqrt();
            assert_eq!(tau.to_bits() << 1, want.to_bits() << 1, "{label}");
            if n < 3 {
                continue;
            }
            let perm = Method::Permutation { n_perm: 4, seed: 5 };
            let r = test(&a, &b, CorMethod::Kendall, Sidedness::Greater, perm);
            assert_eq!(r.statistic, s, "{label}");
            for (d, got) in r.perm.unwrap().null.into_iter().enumerate() {
                let mut idx = vec![0; n];
                draw_permutation(n, d as u64, 5, &mut idx).unwrap();
                let b: Vec<f64> = idx.iter().map(|&i| b[i as usize]).collect();
                assert_eq!(got, all_pairs(&a, &b).0, "{label} draw {d}");
            }
        }
    }
}

/// 100,000 pairs: the pair counts pass 2³², the range of `usize` on wasm32,
/// in all pairs, in the discordant pairs (descending order) and in the ties.
#[test]
fn kendall_above_2_pow_32_pairs() {
    let n = 100_000u32;
    let a: Vec<f64> = (0..n).map(f64::from).collect();
    let all = 4_999_950_000.0;
    let descending: Vec<f64> = a.iter().map(|x| -x).collect();
    // The two halves of `a` swapped: every pair across them is discordant.
    let halves: Vec<f64> = (0..n).map(|i| f64::from((i + n / 2) % n)).collect();
    // One value above 99,999 equal ones, which leaves 99,999 untied pairs.
    let mut tied = vec![0.0; n as usize];
    tied[n as usize - 1] = 1.0;
    let free = 99_999.0f64;
    let s_tau_p = |b: &[f64]| {
        let r = test(&a, b, CorMethod::Kendall, Sidedness::TwoSided, AN);
        (r.statistic, kendall_tau(&a, b).unwrap(), r.p_value)
    };
    assert_eq!(s_tau_p(&a), (all, 1.0, 0.0));
    assert_eq!(s_tau_p(&descending), (-all, -1.0, 0.0));
    let (s, tau, p) = s_tau_p(&halves);
    assert_eq!((s, tau), (-50_000.0, -50_000.0 / all));
    // mpmath: erfc(|S|/√(2·n(n−1)(2n+5)/18)).
    assert_close("halves", p, 0.996_215_343_793_671_4, rel(1e-14));
    let (s, tau, p) = s_tau_p(&tied);
    assert_eq!((s, tau), (free, free / (all * free).sqrt()));
    // Var(S) = (n² − 1)/3: the untied value has a uniform rank.
    assert_close("tied", p, 0.083_267_600_300_982_54, rel(1e-14));
    // Draw 0 is the observed S.
    let one = Method::Permutation { n_perm: 1, seed: 1 };
    let r = test(&a, &halves, CorMethod::Kendall, Sidedness::Greater, one);
    assert_eq!(r.perm.unwrap().null, [-50_000.0]);
    // r_s = 1 − 6·n·(n/2)²/(n³ − n).
    let m = f64::from(n);
    let want = 1.0 - 1.5 * m * m / (m * m - 1.0);
    assert_close("r_s", spearman(&a, &halves).unwrap(), want, rel(1e-15));
}

#[test]
fn edge_cases() {
    let inf = f64::INFINITY;
    let up = [1.0, 2.0, 3.0, 4.0, 5.0];
    let few = |needed, got| StatError::TooFewObservations { needed, got };
    for m in RANKED {
        let fit = |a: &[f64], b: &[f64]| Bivariate::fit(a, b, m).map(drop);
        assert_eq!(fit(&[1.0, 2.0], &[2.0, 1.0]), Err(few(3, 2)));
        assert_eq!(fit(&[], &[]), Err(few(3, 0)));
        let e = StatError::MismatchedLengths { a: 5, b: 4 };
        assert_eq!(fit(&up, &up[..4]), Err(e));
        // The smallest sample: 3! orders.
        for (side, p) in SIDES.into_iter().zip([1.0, 1.0 / 6.0, 1.0 / 3.0]) {
            assert_eq!(test(&up[..3], &up[1..4], m, side, AN).p_value, p);
        }
        // ±∞ is the largest or smallest value.
        let (a, b) = ([3.0, -inf, 0.5, inf], [inf, 2.0, -inf, 7.0]);
        let (ra, rb) = ([3.0, 1.0, 2.0, 4.0], [4.0, 2.0, 1.0, 3.0]);
        let two = Sidedness::TwoSided;
        assert_eq!(
            format!("{:?}", test(&a, &b, m, two, AN)),
            format!("{:?}", test(&ra, &rb, m, two, AN))
        );

        let perm = Method::Permutation {
            n_perm: 50,
            seed: 1,
        };
        for (a, b) in [([1.0, f64::NAN, 3.0, 2.0, 5.0], up), (up, [f64::NAN; 5])] {
            let f = Bivariate::fit(&a, &b, m).unwrap();
            assert!(
                f.effect_size(BivariateH::Zero, EffectKind::Default)
                    .unwrap()
                    .value
                    .is_nan()
            );
            for side in SIDES {
                for by in [AN, perm] {
                    let r = f.test(BivariateH::Zero, side, by).unwrap();
                    assert!(r.statistic.is_nan() && r.p_value.is_nan(), "{m:?} {r:?}");
                }
            }
        }
        for (a, b) in [([2.0; 5], up), (up, [2.0; 5]), ([1.0; 5], [2.0; 5])] {
            let r = test(&a, &b, m, two, AN);
            assert!(r.p_value.is_nan());
            let shuffled = test(&a, &b, m, two, perm);
            if m == CorMethod::Kendall {
                assert_eq!((r.statistic, shuffled.p_value), (0.0, 1.0));
                assert!(kendall_tau(&a, &b).unwrap().is_nan());
            } else {
                assert!(r.statistic.is_nan() && shuffled.p_value.is_nan());
                assert!(spearman(&a, &b).unwrap().is_nan());
            }
        }
    }
    for f in [spearman, kendall_tau] {
        assert_eq!(f(&[1.0, 2.0], &[5.0, 3.0]), Ok(-1.0));
        assert_eq!(f(&[1.0], &[5.0]), Err(few(2, 1)));
        assert_eq!(f(&[], &[]), Err(few(2, 0)));
        assert_eq!(
            f(&[], &[1.0]),
            Err(StatError::MismatchedLengths { a: 0, b: 1 })
        );
    }
    let ci = |n: usize, m, level| {
        Bivariate::fit(&up[..n], &up[..n], m)
            .unwrap()
            .ci(BivariateH::Zero, level)
    };
    assert_eq!(ci(3, CorMethod::Spearman, 0.95), Err(few(4, 3)));
    let perfect = ci(4, CorMethod::Spearman, 0.95).unwrap();
    assert_eq!((perfect.lower, perfect.upper), (1.0, 1.0));
    assert_eq!(
        ci(4, CorMethod::Spearman, 1.0),
        Err(StatError::ProbabilityOutOfRange(1.0))
    );
    assert!(matches!(
        ci(5, CorMethod::Kendall, 0.95),
        Err(StatError::DomainError(_))
    ));
}

/// Each method answers only for its own effect kinds.
#[test]
fn effect_kinds_by_method() {
    use EffectKind::{KendallTauB, R, RSquared, SpearmanRho};
    let (a, b) = ([1.0, 2.0, 3.0, 4.0], [1.0, 3.0, 2.0, 4.0]);
    for (m, own) in [
        (CorMethod::Pearson, vec![R, RSquared]),
        (CorMethod::Spearman, vec![SpearmanRho]),
        (CorMethod::Kendall, vec![KendallTauB]),
    ] {
        let f = Bivariate::fit(&a, &b, m).unwrap();
        for k in [R, RSquared, SpearmanRho, KendallTauB, EffectKind::CohenD] {
            let e = f.effect_size(BivariateH::Zero, k);
            assert_eq!(e.is_ok(), own.contains(&k), "{m:?} {k:?}");
        }
    }
}

/// 13 pairs with ties: the permutation p agrees with the shuffles counted
/// from the definition of each statistic, and the null with its summary.
#[test]
fn permutation_null_is_consistent() {
    let a = [
        1.0, 1.0, 2.0, 3.0, 3.0, 3.0, 4.0, 5.0, 6.0, 6.0, 7.0, 8.0, 9.0,
    ];
    let b = [
        2.0, 1.0, 1.0, 4.0, 3.0, 5.0, 5.0, 4.0, 8.0, 6.0, 6.0, 9.0, 7.0,
    ];
    let perm = Method::Permutation {
        n_perm: 2000,
        seed: 3,
    };
    for m in RANKED {
        for side in SIDES {
            let r = test(&a, &b, m, side, perm);
            assert_perm_null(&r, &format!("{m:?} {side:?}"));
            let an = test(&a, &b, m, side, AN);
            assert_eq!(r.statistic, an.statistic);
        }
    }
}
