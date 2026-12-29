//! Permutation p-values on hard but realistic units against an exact count.
//! The data are whole numbers of steps (`k`), so the true p is a count in
//! `i64`; the crate gets `k / div`, where equal sums round differently.
use commonstats::accum::Accumulator;
use commonstats::resample::{NullDist, draw_permutation, draw_sign_flips, min_p_value, p_fwe};
use commonstats::{
    Bivariate, BivariateH, CorMethod, Groups, GroupsH, Method, Ols, OlsH, OneSample, OneSampleH,
    RankMethod, Sidedness, Table, TableH, TableMethod, TwoSample, TwoSampleH, VarAssumption,
};

/// Name, offset and half-range in steps, steps per unit.
const DATA: [(&str, i64, u64, f64); 11] = [
    ("questionnaire mean of 3 items", 9, 4, 3.0),
    ("reaction time, s", 450, 20, 1e3),
    ("body temperature, C", 368, 8, 10.0),
    ("air pressure, hPa", 10132, 60, 10.0),
    ("hormone, mol/L", 120, 25, 1e10),
    ("EEG, V", 60, 40, 1e7),
    ("MEG, T", 100, 20, 1e15),
    ("weight, kg", 1450, 160, 20.0),
    ("latitude, deg", 52_229_676, 40, 1e6),
    ("map northing, m", 58_123_456, 50, 10.0),
    ("time since start, s", 0, 50, 10.0),
];

/// A small LCG: the test needs varied data, not good randomness.
struct Lcg(u64);
impl Lcg {
    fn upto(&mut self, n: u64) -> i64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) % n) as i64
    }
}

fn sum(k: &[i64], idx: &[u32]) -> i64 {
    idx.iter().map(|&i| k[i as usize]).sum()
}

#[test]
fn p_equals_the_exact_count_in_any_unit() {
    const N: usize = 7;
    const B: u64 = 1500;
    let mut rng = Lcg(20261219);
    for (name, off, half, div) in DATA {
        for rep in 0..12u64 {
            let mut k: Vec<i64> = (0..2 * N)
                .map(|_| off + rng.upto(2 * half + 1) - half as i64)
                .collect();
            for v in &mut k[..N] {
                *v += (rep % 3) as i64 * half as i64 / 2;
            }
            let y: Vec<f64> = k.iter().map(|&v| v as f64 / div).collect();
            let label = format!("{name}, set {rep}");

            // Two groups: |t| orders the draws as |sum A − sum B| does.
            let mut idx = vec![0u32; 2 * N];
            let (mut diff, mut exact) = (Vec::new(), Vec::new());
            for d in 0..B {
                draw_permutation(2 * N, d, 5, &mut idx).unwrap();
                let (a, b) = idx.split_at(N);
                exact.push((sum(&k, a) - sum(&k, b)).abs());
                let mean = |s: &[u32]| s.iter().map(|&i| y[i as usize]).sum::<f64>() / N as f64;
                diff.push((mean(a) - mean(b)).abs());
            }
            let truth = exact.iter().filter(|&&s| s >= exact[0]).count() as f64 / B as f64;
            let method = Method::Permutation { n_perm: B, seed: 5 };
            let t = TwoSample::fit(&y[..N], &y[N..])
                .unwrap()
                .test(
                    TwoSampleH::Mean {
                        var: VarAssumption::Equal,
                    },
                    Sidedness::TwoSided,
                    method,
                )
                .unwrap();
            assert_eq!(t.p_value, truth, "{label}: t-test");
            let mut null = NullDist::new(diff[0], Sidedness::TwoSided);
            diff[1..].iter().for_each(|&x| null.update(x));
            assert_eq!(null.finalize(), truth, "{label}: NullDist");
            assert_eq!(
                p_fwe(&diff, &diff[..1], None).unwrap(),
                [truth],
                "{label}: p_fwe"
            );
            assert_eq!(
                min_p_value(&[&diff], None).unwrap(),
                truth,
                "{label}: min_p_value"
            );

            // Pairs: every sign pattern of the differences.
            let dk: Vec<i64> = (0..N).map(|i| k[i] - k[N + i]).collect();
            if dk.iter().all(|&d| d == dk[0]) {
                continue;
            }
            let s0 = dk.iter().sum::<i64>().abs();
            let hits = (0..1u32 << N)
                .filter(|m| {
                    let s: i64 = dk
                        .iter()
                        .enumerate()
                        .map(|(i, &d)| if m >> i & 1 == 1 { -d } else { d })
                        .sum();
                    s.abs() >= s0
                })
                .count();
            let r = OneSample::fit_paired(&y[..N], &y[N..])
                .unwrap()
                .test(OneSampleH::Mean { mu0: 0.0 }, Sidedness::TwoSided, method)
                .unwrap();
            assert!(r.perm.as_ref().unwrap().exact);
            assert_eq!(
                r.p_value,
                hits as f64 / f64::from(1u32 << N),
                "{label}: paired"
            );
        }
    }
}

/// One split that separates two tight clusters has an enormous t. It must not
/// widen the tie until smaller, different t values count.
#[test]
fn an_enormous_draw_does_not_merge_the_others() {
    let mut null = NullDist::new(1.5, Sidedness::TwoSided);
    for i in 0..200 {
        null.update(f64::from(i % 10) * 0.2);
    }
    null.update(1e9);
    // 1.6 and 1.8 of each ten, the huge draw and the observed one.
    assert_eq!(null.finalize(), 42.0 / 202.0);
}

/// `a·b` as (high, low) halves of 256 bits.
fn wide(a: u128, b: u128) -> (u128, u128) {
    let half = |v: u128| (v >> 64, v & u128::from(u64::MAX));
    let ((ah, al), (bh, bl)) = (half(a), half(b));
    let (mid, carry) = (ah * bl).overflowing_add(al * bh);
    let (lo, up) = (al * bl).overflowing_add(mid << 64);
    let hi = ah * bh + (mid >> 64) + (u128::from(carry) << 64) + u128::from(up);
    (hi, lo)
}

/// An exact statistic: `num / den` with the sign of `num`, `den > 0`, ordered
/// as the test's own statistic.
#[derive(Clone, Copy)]
struct Exact(i128, u128);
impl Exact {
    fn at_least(self, o: Exact, side: Sidedness) -> bool {
        let (a, b) = match side {
            Sidedness::Greater => (self.0, o.0),
            Sidedness::Less => (-self.0, -o.0),
            Sidedness::TwoSided => (self.0.abs(), o.0.abs()),
        };
        let l = wide(a.unsigned_abs(), o.1);
        let r = wide(b.unsigned_abs(), self.1);
        match (a >= 0, b >= 0) {
            (true, true) => l >= r,
            (true, false) => true,
            (false, true) => a == b,
            (false, false) => l <= r,
        }
    }
}

/// `Σx` and `n·Σx² − (Σx)²`.
fn spread(x: &[i128]) -> (i128, i128) {
    let s: i128 = x.iter().sum();
    let q: i128 = x.iter().map(|v| v * v).sum();
    (s, x.len() as i128 * q - s * s)
}

/// t² with the sign of t, up to a factor common to every draw.
fn exact_t(a: &[i128], b: &[i128], var: VarAssumption) -> Exact {
    let (na, nb) = (a.len() as i128, b.len() as i128);
    let ((sa, da), (sb, db)) = (spread(a), spread(b));
    let num = nb * sa - na * sb;
    let den = match var {
        VarAssumption::Equal => da * nb + db * na,
        _ => da * nb * nb * (nb - 1) + db * na * na * (na - 1),
    };
    Exact(num * num.abs(), den as u128)
}

const SIDES: [Sidedness; 3] = [Sidedness::TwoSided, Sidedness::Greater, Sidedness::Less];

/// Data sets of 15 whole numbers of steps, and the value of `k` steps.
type Kind = (&'static str, fn(&mut Lcg) -> Vec<i64>, fn(i64) -> f64);
fn some(rng: &mut Lcg, lo: i64, n: u64) -> Vec<i64> {
    (0..15).map(|_| lo + rng.upto(n)).collect()
}
fn far(rng: &mut Lcg, value: i64) -> Vec<i64> {
    let mut k = some(rng, 0, 20);
    k[2] = value;
    k
}
const KINDS: [Kind; 14] = [
    ("ratings", |r| some(r, 1, 7), |k| k as f64),
    ("one decimal", |r| some(r, 20, 60), |k| k as f64 / 10.0),
    ("thirds", |r| some(r, 3, 13), |k| k as f64 / 3.0),
    ("tiny unit", |r| some(r, 80, 50), |k| k as f64 / 1e15),
    (
        "mostly zeros",
        |r| some(r, -9, 14).iter().map(|&k| k.max(0)).collect(),
        |k| k as f64,
    ),
    (
        "1e6 sd from 0",
        |r| some(r, 100_000_000, 200),
        |k| k as f64 / 100.0,
    ),
    (
        "Unix time, ms",
        |r| some(r, 1_766_707_200_000, 5000),
        |k| k as f64,
    ),
    (
        "f32 decimals",
        |r| some(r, 200, 100),
        |k| f64::from((k as f64 / 100.0) as f32),
    ),
    ("one far value, 1e5", |r| far(r, 100_000), |k| k as f64),
    ("one far value, 1e8", |r| far(r, 100_000_000), |k| k as f64),
    (
        "one far value, 1e11",
        |r| far(r, 100_000_000_000),
        |k| k as f64,
    ),
    (
        "one far value, thirds",
        |r| far(r, 300_000_000),
        |k| k as f64 / 3.0,
    ),
    (
        "one far value, f32",
        |r| far(r, 1_000_000),
        |k| f64::from((k as f64 / 10.0) as f32),
    ),
    (
        "two clusters",
        |r| {
            let k = some(r, 0, 20);
            k.iter()
                .enumerate()
                .map(|(i, k)| k + (i as i64 % 2) * 100_000)
                .collect()
        },
        |k| k as f64,
    ),
];

/// The p of `r` is the share of the draws at least as extreme as draw 0.
fn assert_count(r: &commonstats::TestResult, exact: &[Exact], label: &str) {
    let hits = exact
        .iter()
        .filter(|e| e.at_least(exact[0], r.side))
        .count();
    assert_eq!(
        r.p_value,
        hits as f64 / exact.len() as f64,
        "{label}, {:?}",
        r.side
    );
    let info = r.perm.as_ref().unwrap();
    let p = min_p_value(&[&info.null], Some(&[&info.null_err])).unwrap();
    assert_eq!(p, r.p_value, "{label}: min_p_value");
}

#[test]
fn every_t_f_and_r_counts_exactly() {
    const B: u64 = 600;
    let method = Method::Permutation { n_perm: B, seed: 3 };
    let mut rng = Lcg(20261226);
    let mut checked = 0;
    for (name, draw, unit) in KINDS {
        for rep in 0..12 {
            let label = format!("{name}, set {rep}");
            let k = draw(&mut rng);
            let y: Vec<f64> = k.iter().map(|&k| unit(k)).collect();
            // Only differences enter the statistics.
            let z: Vec<i128> = k.iter().map(|&v| i128::from(v - k[0])).collect();
            let mut idx = vec![0u32; 15];
            let draws: Vec<Vec<i128>> = (0..B)
                .map(|d| {
                    draw_permutation(15, d, 3, &mut idx).unwrap();
                    idx.iter().map(|&i| z[i as usize]).collect()
                })
                .collect();

            let two = TwoSample::fit(&y[..6], &y[6..]).unwrap();
            for var in [VarAssumption::Equal, VarAssumption::Welch] {
                let exact: Vec<Exact> = draws
                    .iter()
                    .map(|x| exact_t(&x[..6], &x[6..], var))
                    .collect();
                for side in SIDES {
                    let r = two.test(TwoSampleH::Mean { var }, side, method).unwrap();
                    assert_count(&r, &exact, &format!("{label}: {var:?}"));
                    checked += 1;
                }
            }

            // F orders the draws as Σ (N·S_g − n_g·S)²/n_g; 60 = lcm(4, 5, 6).
            let total: i128 = z.iter().sum();
            let exact: Vec<Exact> = draws
                .iter()
                .map(|x| {
                    let term = |g: &[i128]| {
                        let n = g.len() as i128;
                        let d = 15 * g.iter().sum::<i128>() - n * total;
                        d * d * (60 / n)
                    };
                    Exact(term(&x[..4]) + term(&x[4..9]) + term(&x[9..]), 1)
                })
                .collect();
            let r = Groups::fit(&[&y[..4], &y[4..9], &y[9..]])
                .unwrap()
                .test(GroupsH::Omnibus, Sidedness::TwoSided, method)
                .unwrap();
            assert_count(&r, &exact, &format!("{label}: ANOVA"));

            // r orders the draws as n·Σxy − Σx·Σy, and so does OLS on x and an
            // intercept.
            let x: Vec<i128> = (0..15).map(|i| (i * i) % 7).collect();
            let xf: Vec<f64> = x.iter().map(|&v| v as f64 / 10.0).collect();
            let exact: Vec<Exact> = draws
                .iter()
                .map(|d| {
                    let xy: i128 = x.iter().zip(d).map(|(a, b)| a * b).sum();
                    Exact(15 * xy - x.iter().sum::<i128>() * total, 1)
                })
                .collect();
            for side in SIDES {
                let r = Bivariate::fit(&xf, &y, CorMethod::Pearson)
                    .unwrap()
                    .test(BivariateH::Zero, side, method)
                    .unwrap();
                assert_count(&r, &exact, &format!("{label}: Pearson"));
                checked += 1;
            }

            let one = [1.0; 15];
            let design = [&one[..], &xf].concat();
            let r = Ols::fit(&design, 15, 2, &y)
                .unwrap()
                .test(OlsH::Columns(&[1]), Sidedness::TwoSided, method)
                .unwrap();
            // Smith's method shuffles the rows of x and not those of y.
            let ols: Vec<Exact> = (0..B)
                .map(|d| {
                    draw_permutation(15, d, 3, &mut idx).unwrap();
                    let xy: i128 = idx.iter().zip(&z).map(|(&i, y)| x[i as usize] * y).sum();
                    Exact(15 * xy - x.iter().sum::<i128>() * total, 1)
                })
                .collect();
            assert_count(&r, &ols, &format!("{label}: OLS"));

            // Sign flips of x − mu0 and of a − b − mu0.
            let mut signs = vec![0.0; 15];
            let flips = |d: &[i128], signs: &mut Vec<f64>| -> Vec<Exact> {
                (0..B)
                    .map(|b| {
                        draw_sign_flips(d.len(), b, 3, false, signs).unwrap();
                        Exact(d.iter().zip(&*signs).map(|(d, &s)| d * s as i128).sum(), 1)
                    })
                    .collect()
            };
            let mu0 = OneSampleH::Mean { mu0: unit(k[4]) };
            let d: Vec<i128> = z.iter().map(|v| v - z[4]).collect();
            let exact = flips(&d, &mut signs);
            for side in SIDES {
                let r = OneSample::fit(&y).unwrap().test(mu0, side, method).unwrap();
                assert_count(&r, &exact, &format!("{label}: one sample"));
                checked += 1;
            }
            let other = draw(&mut rng);
            let b: Vec<f64> = other.iter().map(|&k| unit(k)).collect();
            let d: Vec<i128> = k
                .iter()
                .zip(&other)
                .map(|(a, b)| i128::from(a - b))
                .collect();
            let exact = flips(&d, &mut signs);
            for side in SIDES {
                let r = OneSample::fit_paired(&y, &b)
                    .unwrap()
                    .test(OneSampleH::Mean { mu0: 0.0 }, side, method)
                    .unwrap();
                assert_count(&r, &exact, &format!("{label}: pairs"));
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 14 * 12 * 15);
}

/// The rank tests on ratings, their statistics counted pair by pair.
#[test]
fn every_rank_test_counts_exactly() {
    const B: u64 = 600;
    let method = Method::Permutation { n_perm: B, seed: 4 };
    let mut rng = Lcg(20261227);
    let sign = |a: i64, b: i64| i128::from((a > b) as i8 - (a < b) as i8);
    for rep in 0..40 {
        let k = some(&mut rng, 1, [4, 7, 30, 1000][rep % 4]);
        let y: Vec<f64> = k.iter().map(|&v| v as f64 / 10.0).collect();
        let mut idx = vec![0u32; 15];
        let draws: Vec<Vec<i64>> = (0..B)
            .map(|d| {
                draw_permutation(15, d, 4, &mut idx).unwrap();
                idx.iter().map(|&i| k[i as usize]).collect()
            })
            .collect();
        let two = TwoSample::fit(&y[..6], &y[6..]).unwrap();
        // Twice the placement of each value of `a` in `b`, less |b|.
        let place = |a: &[i64], b: &[i64]| -> Vec<i128> {
            a.iter()
                .map(|&x| b.iter().map(|&y| sign(x, y)).sum())
                .collect()
        };
        let u: Vec<Exact> = draws
            .iter()
            .map(|x| Exact(place(&x[..6], &x[6..]).iter().sum(), 1))
            .collect();
        let bm: Vec<Exact> = draws
            .iter()
            .map(|x| {
                let (s, da) = spread(&place(&x[..6], &x[6..]));
                let (_, db) = spread(&place(&x[6..], &x[..6]));
                Exact(s * s.abs(), (da * 8 + db * 5) as u128)
            })
            .collect();
        let x: Vec<i64> = (0..15).map(|i| (i * i) % 11).collect();
        let xf: Vec<f64> = x.iter().map(|&v| v as f64).collect();
        let rank = |v: &[i64]| -> Vec<i128> {
            v.iter()
                .map(|&a| v.iter().map(|&b| sign(a, b)).sum())
                .collect()
        };
        let rx = rank(&x);
        let rho: Vec<Exact> = draws
            .iter()
            .map(|d| Exact(rx.iter().zip(rank(d)).map(|(a, b)| a * b).sum(), 1))
            .collect();
        let tau: Vec<Exact> = draws
            .iter()
            .map(|d| {
                let pair = |i: usize, j: usize| sign(x[i], x[j]) * sign(d[i], d[j]);
                Exact(
                    (0..15).flat_map(|i| (0..i).map(move |j| pair(i, j))).sum(),
                    1,
                )
            })
            .collect();
        for side in SIDES {
            let label = format!("set {rep}");
            let r = two
                .test(
                    TwoSampleH::Rank {
                        method: RankMethod::MannWhitney,
                    },
                    side,
                    method,
                )
                .unwrap();
            assert_count(&r, &u, &format!("{label}: rank sum"));
            let r = two
                .test(
                    TwoSampleH::Rank {
                        method: RankMethod::BrunnerMunzel,
                    },
                    side,
                    method,
                )
                .unwrap();
            if bm.iter().all(|e| e.1 > 0) {
                assert_count(&r, &bm, &format!("{label}: Brunner-Munzel"));
            }
            for (cor, exact) in [(CorMethod::Spearman, &rho), (CorMethod::Kendall, &tau)] {
                let r = Bivariate::fit(&xf, &y, cor)
                    .unwrap()
                    .test(BivariateH::Zero, side, method)
                    .unwrap();
                assert_count(&r, exact, &format!("{label}: {cor:?}"));
            }
        }
    }
}

/// 0/1 data of 600 001 values: the statistics of neighbouring counts, and of
/// counts on the two sides of the mean, differ by less than 1e-6.
#[test]
fn close_statistics_of_large_samples_are_not_ties() {
    const B: u64 = 50;
    const NA: usize = 380_413;
    const N: usize = 600_001;
    let y: Vec<f64> = (0..N)
        .map(|i| f64::from(i < 62 || (NA..NA + 35).contains(&i)))
        .collect();
    let label: Vec<f64> = (0..N).map(|i| f64::from(i < NA)).collect();
    let mut idx = vec![0u32; N];
    let exact: Vec<Exact> = (0..B)
        .map(|d| {
            draw_permutation(N, d, 11, &mut idx).unwrap();
            let ones = idx[..NA].iter().filter(|&&i| y[i as usize] == 1.0).count() as i128;
            Exact(N as i128 * ones - 97 * NA as i128, 1)
        })
        .collect();
    let method = Method::Permutation {
        n_perm: B,
        seed: 11,
    };
    let two = TwoSample::fit(&y[..NA], &y[NA..]).unwrap();
    let var = VarAssumption::Equal;
    for h in [
        TwoSampleH::Mean { var },
        TwoSampleH::Rank {
            method: RankMethod::MannWhitney,
        },
    ] {
        let r = two.test(h, Sidedness::TwoSided, method).unwrap();
        assert_count(&r, &exact, &format!("{h:?}"));
    }
    let r = Bivariate::fit(&label, &y, CorMethod::Pearson)
        .unwrap()
        .test(BivariateH::Zero, Sidedness::TwoSided, method)
        .unwrap();
    assert_count(&r, &exact, "Pearson");
    let squares: Vec<Exact> = exact.iter().map(|e| Exact(e.0 * e.0, 1)).collect();
    let r = Groups::fit(&[&y[..NA], &y[NA..]])
        .unwrap()
        .test(GroupsH::Omnibus, Sidedness::TwoSided, method)
        .unwrap();
    assert_count(&r, &squares, "ANOVA");
}

/// 2×2 tables against the hypergeometric p, the masses at least as far from
/// independence found in whole numbers.
#[test]
fn table_p_is_the_hypergeometric_p() {
    const B: u64 = 20_000;
    for [a, b, c, d] in [
        [1, 0, 3_999_999, 4_000_001],
        [708, 706, 1415, 1414],
        // Equal row totals: every table has a mirror image with the same χ².
        [12, 8, 5, 15],
        [31, 19, 26, 24],
        [2, 9, 6, 5],
    ] {
        let (r, s, n): (i64, i64, i64) = (a + b, a + c, a + b + c + d);
        let (lo, hi) = ((r + s - n).max(0), r.min(s));
        let mut mass = vec![1.0_f64];
        for x in lo..hi {
            let up =
                ((r - x) as f64 * (s - x) as f64) / ((x + 1) as f64 * (n - r - s + x + 1) as f64);
            mass.push(mass.last().unwrap() * up);
            // Relative to the running value, so that no product overflows.
            if mass.last().unwrap() > &1e200 {
                mass.iter_mut().for_each(|m| *m *= 1e-200);
            }
        }
        let off = |x: i64| (i128::from(x) * i128::from(n) - i128::from(r) * i128::from(s)).abs();
        let extreme = (lo..=hi).zip(&mass).filter(|(x, _)| off(*x) >= off(a));
        let p = extreme.map(|(_, m)| m).sum::<f64>() / mass.iter().sum::<f64>();
        let rows = [[a as f64, b as f64], [c as f64, d as f64]];
        let got = Table::fit(&[&rows[0], &rows[1]])
            .unwrap()
            .test(
                TableH::Independence {
                    method: TableMethod::ChiSq,
                },
                Sidedness::TwoSided,
                Method::Permutation { n_perm: B, seed: 7 },
            )
            .unwrap()
            .p_value;
        let se = (p * (1.0 - p) / B as f64).sqrt();
        assert!(
            (got - p).abs() < 4.0 * se,
            "[{a}, {b}, {c}, {d}]: {got}, exact {p}"
        );
    }
}

/// Data with no decimal step: the only ties are the draws that swap the two
/// groups or give them back, whose f64 differences agree to a few ulp of the
/// data; every other difference is far larger.
#[test]
fn data_without_a_step_ties_only_its_mirror_images() {
    const B: u64 = 3000;
    let method = Method::Permutation { n_perm: B, seed: 9 };
    let mut rng = Lcg(20261228);
    for (name, offset, single) in [
        ("near 0", 0.0, false),
        ("1e6 sd off", 1e6, false),
        ("f32", 0.0, true),
    ] {
        for rep in 0..10 {
            let y: Vec<f64> = (0..12)
                .map(|_| offset + (1.0 + rng.upto(1 << 30) as f64).ln() / 3.0)
                .map(|v| if single { f64::from(v as f32) } else { v })
                .collect();
            let mut idx = vec![0u32; 12];
            let diff: Vec<f64> = (0..B)
                .map(|d| {
                    draw_permutation(12, d, 9, &mut idx).unwrap();
                    let part = |s: &[u32]| s.iter().map(|&i| y[i as usize] - y[0]).sum::<f64>();
                    (part(&idx[..6]) - part(&idx[6..])).abs()
                })
                .collect();
            let near = 1e-12 * (offset + 1.0);
            let hits = diff.iter().filter(|&&d| d >= diff[0] - near).count();
            for var in [VarAssumption::Equal, VarAssumption::Welch] {
                let r = TwoSample::fit(&y[..6], &y[6..])
                    .unwrap()
                    .test(TwoSampleH::Mean { var }, Sidedness::TwoSided, method)
                    .unwrap();
                // With equal sizes the pooled and the Welch t are the same.
                assert_eq!(
                    r.p_value,
                    hits as f64 / B as f64,
                    "{name}, set {rep}, {var:?}"
                );
            }
        }
    }
}

/// Data without a step whose spread within groups or around the line is
/// rounding: the observed draw ties only with itself and, two-sided, its mirror
/// image.
#[test]
fn a_spread_of_pure_rounding_is_not_a_tie() {
    const B: u64 = 999;
    let method = Method::Permutation { n_perm: B, seed: 1 };
    let (two, up) = (Sidedness::TwoSided, Sidedness::Greater);
    let alone = 1.0 / B as f64;
    let a: Vec<f64> = (1..=20).map(|i| f64::from(i).ln() + 1.7).collect();
    for shift in [1e3, 1e9] {
        let b: Vec<f64> = a.iter().map(|v| v + shift).collect();
        let f = Bivariate::fit(&a, &b, CorMethod::Pearson).unwrap();
        let r = f.test(BivariateH::Zero, two, method).unwrap();
        assert_eq!(r.p_value, alone, "Pearson, {shift}");
        let x = [&[1.0; 20][..], &a].concat();
        let f = Ols::fit(&x, 20, 2, &b).unwrap();
        let r = f.test(OlsH::Columns(&[1]), two, method).unwrap();
        assert_eq!(r.p_value, alone, "OLS, {shift}");
    }
    let near = |v: f64| -> Vec<f64> {
        (0..8)
            .map(|i| f64::from_bits(v.to_bits() + i * 7 % 3))
            .collect()
    };
    let [g, h, k] = [2.0_f64, 3.0, 5.0].map(|v| near(v.ln()));
    for var in [VarAssumption::Equal, VarAssumption::Welch] {
        let f = TwoSample::fit(&h, &g).unwrap();
        let r = f.test(TwoSampleH::Mean { var }, up, method).unwrap();
        assert_eq!(r.p_value, alone, "{var:?}");
    }
    let f = Groups::fit(&[&g, &h, &k]).unwrap();
    let r = f.test(GroupsH::Omnibus, two, method).unwrap();
    assert_eq!(r.p_value, alone, "ANOVA");

    // All 2⁵ sign patterns.
    let plus = |d: f64| a[..5].iter().map(|v| v + d).collect::<Vec<_>>();
    let f = OneSample::fit_paired(&plus(0.2), &plus(0.1)).unwrap();
    for (side, p) in [(up, 1.0 / 32.0), (two, 2.0 / 32.0)] {
        let r = f.test(OneSampleH::Mean { mu0: 0.0 }, side, method).unwrap();
        assert_eq!(r.p_value, p, "pairs, {side:?}");
    }

    // x and the last bits of y are symmetric, so the reversed order is a tie.
    let ulp = 2.0_f64.powi(-43);
    let on = |k: f64| 1000.0 + (9_822_109_233.0 + k) * ulp;
    let x = [0.0, 1.0, 2.0, 3.0, 4.0].map(|i| on(i * 2.0_f64.powi(33)));
    let y = [0.0, 1.0, 2.0, 3.0, 4.0].map(|i| on(i * 2.0_f64.powi(36) + i % 2.0));
    let mut idx = [0u32; 5];
    let (mut same, mut mirror) = (0, 0);
    for d in 0..B {
        draw_permutation(5, d, 1, &mut idx).unwrap();
        same += u64::from(idx == [0, 1, 2, 3, 4]);
        mirror += u64::from(idx == [4, 3, 2, 1, 0]);
    }
    assert!(same > 1 && mirror > 1);
    let f = Bivariate::fit(&x, &y, CorMethod::Pearson).unwrap();
    for (side, hits) in [(up, same), (two, same + mirror)] {
        let r = f.test(BivariateH::Zero, side, method).unwrap();
        assert_eq!(r.p_value, hits as f64 / B as f64, "reversal, {side:?}");
        let info = r.perm.unwrap();
        let p = min_p_value(&[&info.null], Some(&[&info.null_err])).unwrap();
        assert_eq!(p, r.p_value);
    }
}
