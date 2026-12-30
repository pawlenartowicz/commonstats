//! The Wilcoxon signed-rank test against whole-number counts and, for thousands of
//! values, a contour sum at 40 digits, cross-checked with R and scipy at generation
//! (`scripts/gen_oracle.py htest_signedrank`); and against all sign patterns.
use commonstats::error::StatError;
use commonstats::{EffectKind, Method, OneSample, OneSampleH, Sidedness, TestResult};
use serde::Deserialize;

mod common;
use common::{Tol, assert_close, load, side};

const AN: Method = Method::Analytic;
const SIDES: [Sidedness; 3] = [Sidedness::Less, Sidedness::Greater, Sidedness::TwoSided];
const H0: OneSampleH = OneSampleH::SignedRank { mu0: 0.0 };
const TOL: Tol = Tol {
    rel: 1e-14,
    abs: 0.0,
};

#[derive(Deserialize)]
struct Fixture {
    rows: Vec<Row>,
    /// `(n, s, P(2W⁺ ≤ s))` of the ranks 1..=n with ranks n/2 and n/2 + 1 tied.
    large: Vec<(usize, u64, f64)>,
}

#[derive(Deserialize)]
struct Row {
    d: Vec<f64>,
    side: String,
    w: f64,
    p: f64,
    rank_biserial: f64,
}

fn test(d: &[f64], side: Sidedness, method: Method) -> TestResult {
    let fit = OneSample::fit(d).unwrap();
    fit.test(H0, side, method).unwrap()
}

#[test]
fn signed_rank_matches_counts() {
    let rows = load::<Fixture>("htest_signedrank").rows;
    assert_eq!(rows.len(), 90);
    for r in rows {
        let label = format!("n {} W {} {}", r.d.len(), r.w, r.side);
        let t = test(&r.d, side(&r.side), AN);
        assert_eq!((t.statistic, t.df, t.df2), (r.w, None, None), "{label}");
        assert_close(&label, t.p_value, r.p, TOL);
        let f = OneSample::fit(&r.d).unwrap();
        for kind in [EffectKind::Default, EffectKind::RankBiserial] {
            let e = f.effect_size(H0, kind).unwrap();
            assert_eq!(e.kind, EffectKind::RankBiserial);
            assert_close(
                &label,
                e.value,
                r.rank_biserial,
                Tol {
                    rel: 1e-15,
                    abs: 0.0,
                },
            );
        }
    }
}

#[test]
fn signed_rank_large_with_a_tie() {
    for (n, s, want) in load::<Fixture>("htest_signedrank").large {
        // Positive from the largest down until their doubled ranks sum to `s`, one
        // of the tied pair, whose doubled rank is odd, first.
        let mut d: Vec<f64> = (1..=n).map(|i| -(i as f64)).collect();
        d[n / 2] = -((n / 2) as f64);
        assert!(s % 2 == 0 || n % 2 == 0);
        let mut left = s;
        if s % 2 == 1 {
            d[n / 2] *= -1.0;
            left -= n as u64 + 1;
        }
        for i in (0..n).rev().filter(|i| i + 1 != n / 2 && *i != n / 2) {
            let r = 2 * (i as u64 + 1);
            if r <= left {
                d[i] *= -1.0;
                left -= r;
            }
        }
        assert_eq!(left, 0);
        let t = test(&d, Sidedness::Less, AN);
        assert_eq!(t.statistic, s as f64 / 2.0);
        assert_close(&format!("n {n} s {s}"), t.p_value, want, TOL);
    }
}

/// Every sign of the nonzero differences, and an enumerated permutation p.
#[test]
fn signed_rank_matches_all_sign_patterns() {
    let mut checks = 0;
    for n in 2..=12_u64 {
        for (levels, shift) in [(1, 0), (2, 1), (4, 0), (60, 1)] {
            // Whole numbers in −levels..=levels, zeros only for shift 0.
            let d: Vec<f64> = (0..n)
                .map(|i| {
                    let u = (i * i * 7 + 3 * i + n + levels) % (2 * levels + 1 - shift);
                    let v = u as i64 - levels as i64;
                    (if shift == 1 && v >= 0 { v + 1 } else { v }) as f64
                })
                .collect();
            let rank = |x: &f64| {
                let below = d.iter().filter(|y| y.abs() < x.abs()).count();
                let same = d.iter().filter(|y| y.abs() == x.abs()).count();
                if *x == 0.0 { 0 } else { 2 * below + same + 1 }
            };
            let ranks: Vec<usize> = d.iter().map(rank).collect();
            if ranks.iter().all(|&r| r == 0) {
                continue;
            }
            let w: usize = ranks
                .iter()
                .zip(&d)
                .filter(|(_, d)| **d > 0.0)
                .map(|(r, _)| r)
                .sum();
            let sums: Vec<usize> = (0..1u32 << n)
                .map(|signs| {
                    (0..n as usize)
                        .filter(|i| signs >> i & 1 == 1)
                        .map(|i| ranks[i])
                        .sum()
                })
                .collect();
            let share = |f: &dyn Fn(usize) -> bool| {
                sums.iter().filter(|s| f(**s)).count() as f64 / sums.len() as f64
            };
            let (less, greater) = (share(&|s| s <= w), share(&|s| s >= w));
            for (side, want) in
                SIDES
                    .into_iter()
                    .zip([less, greater, (2.0 * less.min(greater)).min(1.0)])
            {
                assert_eq!(test(&d, side, AN).p_value, want, "{d:?} {side:?}");
                let perm = test(
                    &d,
                    side,
                    Method::Permutation {
                        n_perm: 1 << n,
                        seed: 1,
                    },
                );
                assert_eq!(perm.p_value, want, "{d:?} {side:?} permutation");
                assert_eq!(perm.statistic, w as f64 / 2.0);
                checks += 1;
            }
        }
    }
    assert_eq!(checks, 3 * 44);
}

/// Samples where 0 or one tied value holds nearly all. Few others: every one of
/// their sign patterns. More: whole-number counts in Python integers.
#[test]
fn signed_rank_mostly_zeros_or_one_tie() {
    let sample = |zeros: usize, tied: [usize; 2], others: &[i32]| {
        let mut d = vec![0.0; zeros];
        d.extend(vec![0.5; tied[0]]);
        d.extend(vec![-0.5; tied[1]]);
        d.extend(others.iter().map(|&x| f64::from(x)));
        d
    };
    for (zeros, m, up) in [(1_000_000, 8, 0b1001_0110_u32), (300_000, 12, 0b1100_1010)] {
        let sign = |i: u32| if up >> i & 1 == 1 { 1 } else { -1 };
        let others: Vec<i32> = (0..m).map(|i| (i as i32 + 1) * sign(i)).collect();
        let w = |signs: u32| -> u64 {
            let ranks = (0..m).filter(|i| signs >> i & 1 == 1);
            ranks.map(|i| zeros + u64::from(i) + 1).sum()
        };
        let below = (0..1 << m).filter(|&signs| w(signs) <= w(up)).count();
        let t = test(
            &sample(zeros as usize, [0, 0], &others),
            Sidedness::Less,
            AN,
        );
        assert_eq!(t.statistic, w(up) as f64);
        let want = below as f64 / f64::from(1 << m);
        assert_close(&format!("{zeros} zeros, {m} others"), t.p_value, want, TOL);
    }
    // Two of size 1, then 3, 4, …, the first two of every five positive.
    let others = |m: i32| -> Vec<i32> {
        let size = |i: i32| if i < 2 { 1 } else { i + 1 };
        (0..m)
            .map(|i| if i % 5 < 2 { size(i) } else { -size(i) })
            .collect()
    };
    for (zeros, tied, m, want) in [
        (3870, [0, 0], 130, 0.010_624_472_432_988_06),
        (0, [49_921, 50_079], 10, 0.303_422_313_029_659_1),
        (300_000, [0, 0], 300, 0.000_250_442_584_036_181_8),
    ] {
        let t = test(&sample(zeros, tied, &others(m)), Sidedness::Less, AN);
        assert_close(
            &format!("{zeros} zeros, {tied:?} tied, {m} others"),
            t.p_value,
            want,
            TOL,
        );
    }
}

/// 0.3 − 0.1 is not the f64 0.2, but the data are whole tenths.
#[test]
fn signed_rank_ties_of_decimal_differences() {
    let (a, b) = ([3, 5, 9, 2, 7, 6], [1, 7, 4, 3, 4, 6]);
    let tenths = |x: [i32; 6]| x.map(|k| f64::from(k) / 10.0);
    assert_ne!(0.3 - 0.1, 0.7 - 0.5);
    let whole = OneSample::fit_paired(&a.map(f64::from), &b.map(f64::from)).unwrap();
    let decimal = OneSample::fit_paired(&tenths(a), &tenths(b)).unwrap();
    for side in SIDES {
        let (t, u) = (
            whole.test(H0, side, AN).unwrap(),
            decimal.test(H0, side, AN).unwrap(),
        );
        assert_eq!(t, u);
    }
    // Against mu0: |d| = 1, 3, 4, 2, 2, 1 tenths from 0.1.
    let h = |mu0| OneSampleH::SignedRank { mu0 };
    let t = decimal.test(h(0.1), Sidedness::Greater, AN).unwrap();
    assert_eq!(t, whole.test(h(1.0), Sidedness::Greater, AN).unwrap());
}

#[test]
fn signed_rank_edges() {
    let nan = f64::NAN;
    let inf = f64::INFINITY;
    let p = |d: &[f64]| {
        let t = test(d, Sidedness::TwoSided, AN);
        (t.statistic, t.p_value)
    };
    // R wilcox.test(3.25, mu = 1, exact = TRUE): one value, whose sign is all it has.
    let one = OneSample::fit(&[3.25]).unwrap();
    let h = OneSampleH::SignedRank { mu0: 1.0 };
    let all = Method::Permutation { n_perm: 9, seed: 1 };
    for (side, want) in [
        (Sidedness::Less, 1.0),
        (Sidedness::Greater, 0.5),
        (Sidedness::TwoSided, 1.0),
    ] {
        for method in [AN, all] {
            let t = one.test(h, side, method).unwrap();
            assert_eq!((t.statistic, t.p_value), (1.0, want), "{side:?}");
        }
    }
    let mean = OneSampleH::Mean { mu0: 1.0 };
    let few = Some(StatError::TooFewObservations { needed: 2, got: 1 });
    assert_eq!(one.test(mean, Sidedness::Less, AN).err(), few);
    assert_eq!(one.ci(mean, 0.95).err(), few);
    assert_eq!(one.effect_size(mean, EffectKind::CohenD).err(), few);
    let diff = |f: &OneSample, mu0| {
        let e = f.effect_size(OneSampleH::Mean { mu0 }, EffectKind::Unstandardised);
        e.unwrap().value
    };
    assert_eq!(diff(&one, 1.0), 2.25);
    // a − b alone overflows.
    let far = OneSample::fit_paired(&[1.7e308], &[-1.7e308]).unwrap();
    assert_eq!(diff(&far, 1.7e308), 1.7e308);
    // One nonzero difference: rank 2 on either side.
    assert_eq!(p(&[0.0, 3.0]), (2.0, 1.0));
    // An infinite difference has the largest rank.
    assert_eq!(p(&[1.0, inf, -2.0]), (4.0, 0.75));
    // Differences whose squares leave the f64 range keep their order.
    assert_eq!(p(&[1e300, -1e-300, 2e-300]), (5.0, 0.5));
    // So does the smallest subnormal beside a value near the largest f64.
    assert_eq!(p(&[1e308, 5e-324, -2.0]), (4.0, 0.75));
    let far = OneSample::fit_paired(&[1e308, 1.5e308, 1.0], &[-1.5e308, 1.4e308, 2.0]).unwrap();
    assert_eq!(
        far.test(H0, Sidedness::TwoSided, AN).unwrap().statistic,
        5.0
    );
    // Below the f64 range.
    assert_eq!(test(&[-1.0; 2000], Sidedness::Less, AN).p_value, 0.0);

    let perm = Method::Permutation { n_perm: 9, seed: 1 };
    for method in [AN, perm] {
        for side in [Sidedness::Less, Sidedness::Greater, Sidedness::TwoSided] {
            let zero = test(&[0.0; 5], side, method);
            assert_eq!((zero.statistic, zero.p_value), (0.0, 1.0));
        }
        let t = test(&[1.0, nan, 3.0], Sidedness::Less, method);
        assert!(t.statistic.is_nan() && t.p_value.is_nan());
        let pair = OneSample::fit_paired(&[inf, 1.0, 2.0], &[inf, 0.0, 0.0]).unwrap();
        let t = pair.test(H0, Sidedness::Less, method).unwrap();
        assert!(t.statistic.is_nan() && t.p_value.is_nan());
    }

    let f = OneSample::fit(&[1.0, -2.0, 3.0]).unwrap();
    let domain = |r: Result<(), StatError>| assert!(matches!(r, Err(StatError::DomainError(_))));
    let h = OneSampleH::SignedRank { mu0: nan };
    domain(f.test(h, Sidedness::Less, AN).map(drop));
    domain(f.effect_size(h, EffectKind::Default).map(drop));
    let unsupported =
        |r: Result<(), StatError>| assert!(matches!(r, Err(StatError::Unsupported(_))));
    unsupported(f.ci(H0, 0.95).map(drop));
    unsupported(f.effect_size(H0, EffectKind::CohenD).map(drop));
    let zero = OneSample::fit(&[0.0; 3]).unwrap();
    assert!(
        zero.effect_size(H0, EffectKind::Default)
            .unwrap()
            .value
            .is_nan()
    );
}
