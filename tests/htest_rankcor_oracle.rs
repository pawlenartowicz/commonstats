//! Spearman's and Kendall's correlation tests against integer counts of the
//! orders, exact rationals and mpmath, cross-checked with SciPy and R
//! (`scripts/gen_oracle.py htest_rankcor`).
use commonstats::htest::null;
use commonstats::resample::draw_permutation;
use commonstats::{
    Bivariate, BivariateH, CorMethod, EffectKind, Method, RankMethod, Sidedness, StatError,
    TestResult, TwoSample, TwoSampleH, kendall_tau, spearman,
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
        for (q, want) in exact_cdf(n, &half).into_iter().enumerate() {
            let got = null::spearman_cdf(q as f64, n);
            assert_close(&format!("n {n} q {q}"), got, want, rel(3e-16));
            points += 1;
        }
    }
    assert_eq!(points, 7332);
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
    assert_eq!(rows.len(), 129);
}

/// Exact counts at n = 21 to 24 and simulated tails at n = 30 to 200, the
/// latter within 4 of their standard errors more. A perfect order is exact.
/// The counts come from a matrix permanent, the tails from importance sampling
/// with a fixed seed; no script here makes the file again.
#[test]
fn spearman_fitted_tail_error() {
    let rows = load::<Vec<(usize, f64, f64, f64)>>("spearman_tail");
    for &(n, q, want, se) in &rows {
        let off = (null::spearman_cdf(q, n) / want - 1.0).abs();
        let bounds = [
            (1e-3, 3e-4),
            (1e-4, 9e-4),
            (1e-6, 2e-3),
            (1e-8, 4e-3),
            (1e-10, 0.012),
            (1e-12, 0.25),
        ];
        let bound = match bounds.iter().find(|b| want >= b.0) {
            _ if q == 0.0 => 1e-15,
            Some(b) => b.1,
            None => 1.0,
        };
        assert!(off <= bound + 4.0 * se, "n {n} q {q} p {want:e}: {off:e}");
    }
    assert_eq!(rows.len(), 180);
}

/// p falls as the statistic moves outwards, over the whole lattice and in the
/// far tail of large samples.
#[test]
fn spearman_p_is_monotone() {
    for n in [
        20, 21, 22, 25, 30, 40, 60, 100, 170, 200, 1000, 30_000, 1_000_000,
    ] {
        let m = n as f64;
        let half = ((m * m * m - m) / 12.0).floor();
        let steps = half.min(20_000.0);
        let mut last = null::spearman_cdf(0.0, n);
        for i in 1..=steps as usize {
            let p = null::spearman_cdf((half * i as f64 / steps).round(), n);
            assert!(p >= last && p < 0.6, "n {n} step {i}: {last:e} {p:e}");
            last = p;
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
        let (s, pa, pb) = all_pairs(&c.a, &c.b);
        assert_eq!(s, c.s, "{l}");
        let tied = pa.min(pb) < n * (n - 1.0) / 2.0;
        // From the Pearson curve in mpmath, p down to 1e-40; the kurtosis, a
        // difference from 3, moves it by z⁴ times its error. Without ties one
        // rounding of t moves the tail by t² ε.
        let curve = l.starts_with("ties, n") && n >= 60.0;
        for (i, side) in SIDES.into_iter().enumerate() {
            let r = sp.test(BivariateH::Zero, side, AN).unwrap();
            assert_eq!((r.df, r.df2, r.side), (Some(n - 2.0), None, side), "{l}");
            if t.is_infinite() {
                assert_eq!(r.statistic, t, "{l}");
            } else {
                assert_close(l, r.statistic, t, rel(2e-15));
            }
            let label = format!("{l}: spearman {side:?}");
            let tol = match l.as_str() {
                // Too many arrangements to count: the approximation, against the
                // exact p.
                "ties, n 30, 4 levels" => 0.1,
                _ if curve => 1e-12,
                _ if !tied => (1e-14 + f64::EPSILON * t * t).min(1e-12),
                _ => 1e-14,
            };
            assert_close(&label, r.p_value, c.spearman_p[i], rel(tol));
            let r = ke.test(BivariateH::Zero, side, AN).unwrap();
            assert_eq!((r.statistic, r.df2, r.side), (c.s, None, side), "{l}");
            assert!(r.df.is_none());
            let label = format!("{l}: kendall {side:?}");
            let tol = if curve { 1e-12 } else { 1e-14 };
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

fn p(a: &[f64], b: &[f64], m: CorMethod, side: Sidedness) -> f64 {
    test(a, b, m, side, AN).p_value
}

/// The values 0, 1, … repeated by the group sizes.
fn grouped(sizes: &[usize]) -> Vec<f64> {
    let of = |(i, &t): (usize, &usize)| std::iter::repeat_n(i as f64, t);
    sizes.iter().enumerate().flat_map(of).collect()
}

fn negated(v: &[f64]) -> Vec<f64> {
    v.iter().map(|x| -x).collect()
}

/// `v` in the order of permutation draw `k`.
fn shuffled(v: &[f64], k: u64) -> Vec<f64> {
    let mut idx = vec![0u32; v.len()];
    draw_permutation(v.len(), k, 11, &mut idx).unwrap();
    idx.into_iter().map(|i| v[i as usize]).collect()
}

/// Shares of the orders, counted by hand.
#[test]
fn ties_hand_values() {
    let twelve = grouped(&[2; 6]);
    let (a, b) = (
        [1.0, 1.0, 2.0, 3.0, 3.0, 4.0],
        [2.0, 1.0, 4.0, 2.0, 3.0, 4.0],
    );
    let (c, d) = ([1.0, 1.0, 1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 3.0, 3.0]);
    let [sp, ke] = RANKED;
    let pairs = 1.336112447223558e-7;
    for (a, b, m, want) in [
        (&a[..], &b[..], sp, [14.0 / 15.0, 7.0 / 60.0, 7.0 / 30.0]),
        (&a, &b, ke, [14.0 / 15.0, 1.0 / 9.0, 2.0 / 9.0]),
        (&c, &d, sp, [1.0, 0.3, 0.6]),
        (&c, &d, ke, [1.0, 0.3, 0.6]),
        (&twelve, &twelve, sp, [1.0, pairs, 2.0 * pairs]),
        (&twelve, &twelve, ke, [1.0, pairs, 2.0 * pairs]),
    ] {
        for (side, want) in SIDES.into_iter().zip(want) {
            assert_close(
                &format!("{a:?} {m:?} {side:?}"),
                p(a, b, m, side),
                want,
                rel(1e-14),
            );
        }
    }
}

/// Valz (1990), example 2.1: 69/4200 for S ≥ 20 with tie groups 3 4 3 and
/// 2 3 3 2. van de Wiel and Di Bucchianico (2001): two upper tails of r_s, in
/// four digits (the first is 0.20476, cut off).
#[test]
fn published_values() {
    let greater = |a: &[f64], b: &[f64], m| p(a, b, m, Sidedness::Greater);
    let (a, b) = (grouped(&[3, 4, 3]), grouped(&[2, 3, 3, 2]));
    let mut found = false;
    for k in 0..2000 {
        let b = shuffled(&b, k);
        if all_pairs(&a, &b).0 == 20.0 {
            let got = greater(&a, &b, CorMethod::Kendall);
            assert_close("Valz", got, 69.0 / 4200.0, rel(1e-14));
            found = true;
            break;
        }
    }
    assert!(found);
    for (a, b, want) in [
        (
            [2.0, 2.0, 2.0, 6.0, 6.0, 6.0, 6.0, 6.0, 9.5, 9.5],
            [6.0, 2.0, 6.0, 2.0, 6.0, 2.0, 6.0, 9.5, 6.0, 9.5],
            0.20476,
        ),
        (
            [2.0, 2.0, 2.0, 5.0, 5.0, 5.0, 8.0, 8.0, 8.0, 10.0],
            [1.5, 5.5, 8.0, 1.5, 3.5, 5.5, 10.0, 8.0, 3.5, 8.0],
            0.1211,
        ),
    ] {
        let got = greater(&a, &b, CorMethod::Spearman);
        assert!((got - want).abs() < 5e-5, "{got} {want}");
    }
}

/// A sample with two distinct values makes both statistics the rank sum of the
/// other sample.
#[test]
fn two_levels_equal_rank_sum() {
    for n in [12, 60] {
        for levels in [4, n] {
            let a = shuffled(&grouped(&[n / 3, n - n / 3]), 1);
            let b = shuffled(&grouped(&vec![n / levels; levels]), 2);
            let of = |v: f64| -> Vec<f64> {
                a.iter()
                    .zip(&b)
                    .filter(|(x, _)| **x == v)
                    .map(|(_, y)| *y)
                    .collect()
            };
            let two = TwoSample::fit(&of(1.0), &of(0.0)).unwrap();
            for side in SIDES {
                let want = two
                    .test(
                        TwoSampleH::Rank {
                            method: RankMethod::MannWhitney,
                        },
                        side,
                        AN,
                    )
                    .unwrap()
                    .p_value;
                for m in RANKED {
                    assert_eq!(p(&a, &b, m, side), want, "{n} {levels} {side:?}");
                    assert_eq!(p(&b, &a, m, side), want, "{n} {levels} {side:?}");
                }
            }
        }
    }
}

/// Swapped samples have the same p; with one of them negated `Less` and
/// `Greater` change places.
#[test]
fn ties_symmetries() {
    for (a, b) in [
        (&[3, 2, 5][..], &[1, 4, 2, 3][..]),
        (&[12, 8, 4, 6], &[2, 9, 7, 5, 7]),
        // Counted in one order of the groups, too costly in the other.
        (&[27, 6, 2, 34], &[20, 18, 28, 3]),
        (&[40, 60, 70, 30], &[90, 20, 30, 25, 35]),
        (&[180, 5, 9, 6], &[4, 180, 1, 1, 1, 13]),
        (&[1500, 3, 3], &[4, 1495, 7]),
    ] {
        let a = grouped(a);
        for k in [1, 2, 3] {
            let b = shuffled(&grouped(b), k);
            for m in RANKED {
                let [less, greater, two] = SIDES.map(|s| p(&a, &b, m, s));
                let label = format!("{} values, {m:?}, draw {k}", a.len());
                assert!(less + greater >= 1.0 - 1e-12, "{label}");
                for (a, b, want) in [
                    (&b, &a, [less, greater, two]),
                    (&a, &negated(&b), [greater, less, two]),
                    (&negated(&a), &b, [greater, less, two]),
                    (&negated(&a), &negated(&b), [less, greater, two]),
                ] {
                    for (side, want) in SIDES.into_iter().zip(want) {
                        assert_close(&label, p(a, b, m, side), want, rel(1e-12));
                    }
                }
            }
        }
    }
}

#[test]
fn ties_nan_and_infinities() {
    let a = [1.0, 1.0, 2.0, 3.0, 3.0, 4.0, 4.0];
    let mut b = [2.0, 1.0, 1.0, 3.0, 2.0, 4.0, 3.0];
    let inf = |v: &[f64]| -> Vec<f64> {
        let end = |&x: &f64| match x {
            1.0 => f64::NEG_INFINITY,
            4.0 => f64::INFINITY,
            x => x,
        };
        v.iter().map(end).collect()
    };
    for m in RANKED {
        for side in SIDES {
            assert_eq!(p(&a, &b, m, side), p(&inf(&a), &inf(&b), m, side));
        }
    }
    b[6] = f64::NAN;
    for m in RANKED {
        for side in SIDES {
            assert!(p(&a, &b, m, side).is_nan() && p(&b, &a, m, side).is_nan());
        }
    }
}

#[test]
fn ties_large_samples() {
    let mut heavy = vec![5; 5];
    heavy.insert(2, 99_975);
    for sizes in [&[234, 233, 233][..], &[20_000; 5], &heavy] {
        let a = grouped(sizes);
        for b in [shuffled(&a, 1), a.clone(), negated(&a)] {
            for m in RANKED {
                for side in SIDES {
                    let p = p(&a, &b, m, side);
                    // The far tails of the balanced samples are below the f64 range.
                    let least = if sizes[0] == 5 {
                        f64::MIN_POSITIVE
                    } else {
                        0.0
                    };
                    assert!((least..=1.0).contains(&p), "{sizes:?} {m:?} {side:?} {p}");
                }
            }
        }
    }
}

/// From the ascending order one distinct value at a time moves in among the
/// equal ones, which lowers the statistic.
#[test]
fn ties_p_is_monotone() {
    for equal in [170, 970, 4975] {
        let odd = if equal == 4975 { 25 } else { 30 };
        let mut sizes = vec![1; odd + 1];
        sizes[0] = equal;
        let a = grouped(&sizes);
        let mut b = a.clone();
        for m in RANKED {
            b.clone_from(&a);
            let (mut last_p, mut last_s) = (0.0, f64::INFINITY);
            for i in 0..odd {
                let r = test(&a, &b, m, Sidedness::Greater, AN);
                assert!(r.statistic <= last_s, "{equal} {m:?} {i}");
                assert!(r.p_value > 0.0 && r.p_value >= last_p, "{equal} {m:?} {i}");
                (last_p, last_s) = (r.p_value, r.statistic);
                b.swap(equal + i, i);
            }
        }
    }
}

/// p is 1 at the smallest score there is, also where that score is likely.
#[test]
fn ties_ends() {
    for (a, b) in [
        ([4959, 41], [4948, 52]),
        ([20, 5], [18, 7]),
        ([300, 200], [310, 190]),
    ] {
        let one_large = |[equal, odd]: [usize; 2]| {
            let mut sizes = vec![1; odd + 1];
            sizes[0] = equal;
            grouped(&sizes)
        };
        let (a, mut b) = (one_large(a), one_large(b));
        b.reverse();
        for m in RANKED {
            assert_eq!(p(&a, &b, m, Sidedness::Greater), 1.0, "{m:?}");
            assert_eq!(p(&a, &negated(&b), m, Sidedness::Less), 1.0, "{m:?}");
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
    // mpmath: the Pearson type I curve with the variance and kurtosis of S.
    assert_close("halves", p, 0.996_215_429_704_475_2, rel(1e-14));
    let (s, tau, p) = s_tau_p(&tied);
    assert_eq!((s, tau), (free, free / (all * free).sqrt()));
    // The untied value has a uniform rank, here the largest of 100,000.
    assert_close("tied", p, 2e-5, rel(1e-14));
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
        // Spearman's t has n − 2 df; Kendall's S needs only a pair of pairs.
        let least = if m == CorMethod::Kendall { 2 } else { 3 };
        let (short, back) = (&up[..least - 1], &up[1..least]);
        assert_eq!(fit(short, back), Err(few(least, least - 1)));
        assert_eq!(fit(&[], &[]), Err(few(least, 0)));
        let e = StatError::MismatchedLengths { a: 5, b: 4 };
        assert_eq!(fit(&up, &up[..4]), Err(e));
        // The smallest sample: 3! orders.
        for (side, p) in SIDES.into_iter().zip([1.0, 1.0 / 6.0, 1.0 / 3.0]) {
            assert_eq!(test(&up[..3], &up[1..4], m, side, AN).p_value, p);
        }
        // R cor.test(1:2, 3:4, method = "kendall").
        if m == CorMethod::Kendall {
            for (side, p) in SIDES.into_iter().zip([1.0, 0.5, 1.0]) {
                let r = test(&up[..2], &up[2..4], m, side, AN);
                assert_eq!((r.statistic, r.p_value), (1.0, p));
            }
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
        Err(StatError::Unsupported(_))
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
