//! Null calibration of every analytic test and side: under H0, the p-values
//! of a seeded batch of datasets are uniform within Monte Carlo noise.
//!
//! Band: for each α in `ALPHAS`, the share of p ≤ α lies within
//! 4·√(α(1 − α)/K) of α, K = `K` datasets (4 Monte Carlo standard errors of a
//! binomial proportion). The exact binomial test is discrete, so its p is
//! not uniform; there the share must not exceed α by more than the band (a
//! valid test is conservative).
use commonstats::{
    Bivariate, BivariateH, CorMethod, Counts, CountsH, Groups, GroupsH, Method, Ols, OlsH,
    OneSample, OneSampleH, Proportion, ProportionH, ProportionMethod, RankMethod, Sidedness, Table,
    TableH, TableMethod, TwoSample, TwoSampleH, VarAssumption,
};

const K: usize = 4000;
const ALPHAS: [f64; 7] = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9];
const SIDES: [Sidedness; 3] = [Sidedness::Less, Sidedness::Greater, Sidedness::TwoSided];
const AN: Method = Method::Analytic;

/// SplitMix64 (Steele, Lea & Flood 2014), seeded per test; enough for
/// calibration draws and needs no crate feature.
struct Rng(u64);
impl Rng {
    fn u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform on (0, 1).
    fn unif(&mut self) -> f64 {
        ((self.u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    /// Standard normal by Box–Muller (one of the pair).
    fn normal(&mut self) -> f64 {
        let (u, v) = (self.unif(), self.unif());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
    fn normals(&mut self, n: usize, mean: f64, sd: f64) -> Vec<f64> {
        (0..n).map(|_| mean + sd * self.normal()).collect()
    }
    /// Category counts of `n` draws with probabilities `probs`.
    fn multinomial(&mut self, n: usize, probs: &[f64]) -> Vec<f64> {
        let mut counts = vec![0.0; probs.len()];
        for _ in 0..n {
            let mut u = self.unif();
            let mut k = 0;
            while k + 1 < probs.len() && u >= probs[k] {
                u -= probs[k];
                k += 1;
            }
            counts[k] += 1.0;
        }
        counts
    }
}

/// A regression dataset under H0 for columns 2 and 3: `x` column-major
/// `[1, z, v, w]` with `v` correlated with the nuisance covariate `z`, and
/// `y = 1 + 0.5 z + e`.
fn ols_null(r: &mut Rng, n: usize) -> (Vec<f64>, Vec<f64>) {
    let z = r.normals(n, 0.0, 1.0);
    let v: Vec<f64> = z.iter().map(|z| 0.7 * z + r.normal()).collect();
    let w = r.normals(n, 0.0, 1.0);
    let y: Vec<f64> = z.iter().map(|z| 1.0 + 0.5 * z + r.normal()).collect();
    let mut x = vec![1.0; n];
    x.extend(z);
    x.extend(v);
    x.extend(w);
    (x, y)
}

/// Assert the share of `ps` at or below each α is within the band (above it
/// only, when `discrete`). Returns the number of checks made.
fn check(name: &str, ps: &[f64], discrete: bool) -> usize {
    assert_eq!(ps.len(), K, "{name}");
    for &a in &ALPHAS {
        let share = ps.iter().filter(|&&p| p <= a).count() as f64 / K as f64;
        let band = 4.0 * (a * (1.0 - a) / K as f64).sqrt();
        let ok = if discrete {
            share <= a + band
        } else {
            (share - a).abs() <= band
        };
        assert!(ok, "{name}: share {share} at α = {a}, band {band}");
    }
    ALPHAS.len()
}

/// p-values of `test` on `K` datasets from `draw`, one batch per side in `sides`.
fn batch<D>(
    seed: u64,
    sides: &[Sidedness],
    mut draw: impl FnMut(&mut Rng) -> D,
    test: impl Fn(&D, Sidedness) -> f64,
) -> Vec<Vec<f64>> {
    let mut rng = Rng(seed);
    let mut ps = vec![Vec::with_capacity(K); sides.len()];
    for _ in 0..K {
        let d = draw(&mut rng);
        for (out, &s) in ps.iter_mut().zip(sides) {
            out.push(test(&d, s));
        }
    }
    ps
}

const CHISQ: TableH = TableH::Independence {
    method: TableMethod::ChiSq,
};

#[test]
fn p_values_are_uniform_under_h0() {
    let mut checks = 0;
    let mut run = |name: &str, sides: &[Sidedness], ps: Vec<Vec<f64>>, discrete: bool| {
        for (s, p) in sides.iter().zip(&ps) {
            checks += check(&format!("{name} {s:?}"), p, discrete);
        }
    };

    let mu = OneSampleH::Mean { mu0: 1.0 };
    run(
        "one-sample",
        &SIDES,
        batch(
            1,
            &SIDES,
            |r| r.normals(12, 1.0, 2.0),
            |x, s| OneSample::fit(x).unwrap().test(mu, s, AN).unwrap().p_value,
        ),
        false,
    );
    run(
        "paired",
        &SIDES,
        batch(
            2,
            &SIDES,
            |r| {
                let a = r.normals(10, 0.0, 1.0);
                let b: Vec<f64> = a.iter().map(|x| x + 1.0 + r.normal()).collect();
                (a, b)
            },
            |(a, b), s| {
                let h = OneSampleH::Mean { mu0: -1.0 };
                OneSample::fit_paired(a, b)
                    .unwrap()
                    .test(h, s, AN)
                    .unwrap()
                    .p_value
            },
        ),
        false,
    );
    // Equal variances for Student; unequal variances and sizes for Welch.
    for (name, var, sd_b, nb) in [
        ("student", VarAssumption::Equal, 1.0, 9),
        ("welch", VarAssumption::Welch, 3.0, 15),
    ] {
        let h = TwoSampleH::Mean { var };
        run(
            name,
            &SIDES,
            batch(
                3,
                &SIDES,
                |r| (r.normals(7, 0.5, 1.0), r.normals(nb, 0.5, sd_b)),
                |(a, b), s| {
                    TwoSample::fit(a, b)
                        .unwrap()
                        .test(h, s, AN)
                        .unwrap()
                        .p_value
                },
            ),
            false,
        );
    }
    run(
        "var-ratio",
        &SIDES,
        batch(
            4,
            &SIDES,
            |r| (r.normals(8, 0.0, 2.0), r.normals(13, 5.0, 2.0)),
            |(a, b), s| {
                let f = TwoSample::fit(a, b).unwrap();
                f.test(TwoSampleH::Var, s, AN).unwrap().p_value
            },
        ),
        false,
    );
    run(
        "correlation",
        &SIDES,
        batch(
            5,
            &SIDES,
            |r| (r.normals(9, 0.0, 1.0), r.normals(9, 3.0, 2.0)),
            |(a, b), s| {
                let f = Bivariate::fit(a, b, CorMethod::Pearson).unwrap();
                f.test(BivariateH::Zero, s, AN).unwrap().p_value
            },
        ),
        false,
    );

    let omnibus = [Sidedness::TwoSided];
    run(
        "anova",
        &omnibus,
        batch(
            6,
            &omnibus,
            |r| {
                [
                    r.normals(5, 2.0, 1.0),
                    r.normals(7, 2.0, 1.0),
                    r.normals(6, 2.0, 1.0),
                ]
            },
            |g, s| {
                let g: Vec<&[f64]> = g.iter().map(|v| v.as_slice()).collect();
                Groups::fit(&g)
                    .unwrap()
                    .test(GroupsH::Omnibus, s, AN)
                    .unwrap()
                    .p_value
            },
        ),
        false,
    );
    // Independent margins (0.4, 0.6) × (0.2, 0.3, 0.5) with N = 400: every
    // expected cell ≥ 32, where the χ² reference is close.
    let cells = [0.08, 0.12, 0.2, 0.12, 0.18, 0.3];
    run(
        "independence",
        &omnibus,
        batch(
            7,
            &omnibus,
            |r| r.multinomial(400, &cells),
            |c, s| {
                let t: [&[f64]; 2] = [&c[..3], &c[3..]];
                Table::fit(&t).unwrap().test(CHISQ, s, AN).unwrap().p_value
            },
        ),
        false,
    );
    let probs = [0.1, 0.2, 0.3, 0.4];
    let expected: Vec<f64> = probs.iter().map(|p| p * 300.0).collect();
    run(
        "goodness of fit",
        &omnibus,
        batch(
            8,
            &omnibus,
            |r| r.multinomial(300, &probs),
            |o, s| {
                let h = CountsH::Expected(&expected);
                Counts::fit(o).unwrap().test(h, s, AN).unwrap().p_value
            },
        ),
        false,
    );
    run(
        "binomial",
        &SIDES,
        batch(
            9,
            &SIDES,
            |r| (0..200).filter(|_| r.unif() < 0.3).count(),
            |&x, s| {
                let h = ProportionH::Rate {
                    p0: 0.3,
                    method: ProportionMethod::Exact,
                };
                Proportion::fit(x, 200)
                    .unwrap()
                    .test(h, s, AN)
                    .unwrap()
                    .p_value
            },
        ),
        true,
    );

    run(
        "ols column",
        &SIDES,
        batch(
            8,
            &SIDES,
            |r| ols_null(r, 14),
            |(x, y), s| {
                let f = Ols::fit(x, 14, 4, y).unwrap();
                f.test(OlsH::Columns(&[2]), s, AN).unwrap().p_value
            },
        ),
        false,
    );
    run(
        "ols partial F",
        &omnibus,
        batch(
            9,
            &omnibus,
            |r| ols_null(r, 14),
            |(x, y), s| {
                let f = Ols::fit(x, 14, 4, y).unwrap();
                f.test(OlsH::Columns(&[2, 3]), s, AN).unwrap().p_value
            },
        ),
        false,
    );

    // 8 two- and one-sided tests × 3 sides + 4 omnibus tests × 1, 7 α each.
    assert_eq!(checks, (8 * 3 + 4) * ALPHAS.len());
}

/// Under `Method::Permutation` with B = `PERM_B` draws and a fresh seed per
/// dataset, the p of a continuous statistic is uniform on {1/B, …, 1} under
/// H0 (the observed draw and the random draws are exchangeable), so the
/// share at each α of `ALPHAS` (all multiples of 1/B) has expectation α and
/// the same band as above. Two samples come from one distribution, the null
/// a label shuffle tests. The table's χ² is discrete, so its share is held
/// only from above.
#[test]
fn permutation_p_values_are_uniform_under_h0() {
    const PERM_B: u64 = 100;
    let perm = |seed: u64| Method::Permutation {
        n_perm: PERM_B,
        seed,
    };
    let mut checks = 0;
    let mut run = |name: &str, sides: &[Sidedness], ps: Vec<Vec<f64>>, discrete: bool| {
        for (s, p) in sides.iter().zip(&ps) {
            checks += check(&format!("{name} {s:?} (permutation)"), p, discrete);
        }
    };

    let mu = OneSampleH::Mean { mu0: 1.0 };
    run(
        "one-sample",
        &SIDES,
        batch(
            11,
            &SIDES,
            |r| (r.normals(12, 1.0, 2.0), r.u64()),
            |(x, seed), s| {
                let f = OneSample::fit(x).unwrap();
                f.test(mu, s, perm(*seed)).unwrap().p_value
            },
        ),
        false,
    );
    // n = 6 enumerates all 64 sign patterns: p is uniform on {1/64, …, 1},
    // so only the α that are multiples of 1/64 have expectation α; the rest
    // are held from above.
    run(
        "paired (enumerated)",
        &SIDES,
        batch(
            12,
            &SIDES,
            |r| {
                let a = r.normals(6, 0.0, 1.0);
                let b: Vec<f64> = a.iter().map(|x| x - 1.0 + r.normal()).collect();
                (a, b)
            },
            |(a, b), s| {
                let h = OneSampleH::Mean { mu0: 1.0 };
                let r = OneSample::fit_paired(a, b)
                    .unwrap()
                    .test(h, s, perm(1))
                    .unwrap();
                assert!(r.perm.unwrap().exact);
                r.p_value
            },
        ),
        true,
    );
    for (name, var) in [
        ("student", VarAssumption::Equal),
        ("welch", VarAssumption::Welch),
    ] {
        let h = TwoSampleH::Mean { var };
        run(
            name,
            &SIDES,
            batch(
                13,
                &SIDES,
                |r| (r.normals(7, 0.5, 1.0), r.normals(11, 0.5, 1.0), r.u64()),
                |(a, b, seed), s| {
                    let f = TwoSample::fit(a, b).unwrap();
                    f.test(h, s, perm(*seed)).unwrap().p_value
                },
            ),
            false,
        );
    }
    run(
        "correlation",
        &SIDES,
        batch(
            14,
            &SIDES,
            |r| (r.normals(9, 0.0, 1.0), r.normals(9, 3.0, 2.0), r.u64()),
            |(a, b, seed), s| {
                let f = Bivariate::fit(a, b, CorMethod::Pearson).unwrap();
                f.test(BivariateH::Zero, s, perm(*seed)).unwrap().p_value
            },
        ),
        false,
    );
    let omnibus = [Sidedness::TwoSided];
    run(
        "anova",
        &omnibus,
        batch(
            15,
            &omnibus,
            |r| {
                let g = [
                    r.normals(5, 2.0, 1.0),
                    r.normals(7, 2.0, 1.0),
                    r.normals(6, 2.0, 1.0),
                ];
                (g, r.u64())
            },
            |(g, seed), s| {
                let g: Vec<&[f64]> = g.iter().map(|v| v.as_slice()).collect();
                let f = Groups::fit(&g).unwrap();
                f.test(GroupsH::Omnibus, s, perm(*seed)).unwrap().p_value
            },
        ),
        false,
    );
    let cells = [0.08, 0.12, 0.2, 0.12, 0.18, 0.3];
    run(
        "independence",
        &omnibus,
        batch(
            16,
            &omnibus,
            |r| (r.multinomial(60, &cells), r.u64()),
            |(c, seed), s| {
                let t: [&[f64]; 2] = [&c[..3], &c[3..]];
                let f = Table::fit(&t).unwrap();
                f.test(CHISQ, s, perm(*seed)).unwrap().p_value
            },
        ),
        true,
    );

    // Smith method: the null holds with the nuisance covariate z in the
    // model and correlated with the tested column.
    run(
        "ols column",
        &SIDES,
        batch(
            17,
            &SIDES,
            |r| (ols_null(r, 14), r.u64()),
            |((x, y), seed), s| {
                let f = Ols::fit(x, 14, 4, y).unwrap();
                f.test(OlsH::Columns(&[2]), s, perm(*seed)).unwrap().p_value
            },
        ),
        false,
    );
    run(
        "ols partial F",
        &omnibus,
        batch(
            18,
            &omnibus,
            |r| (ols_null(r, 14), r.u64()),
            |((x, y), seed), s| {
                let f = Ols::fit(x, 14, 4, y).unwrap();
                f.test(OlsH::Columns(&[2, 3]), s, perm(*seed))
                    .unwrap()
                    .p_value
            },
        ),
        false,
    );

    // 6 t-type tests × 3 sides + 3 omnibus tests × 1, 7 α each.
    assert_eq!(checks, (6 * 3 + 3) * ALPHAS.len());
}

#[test]
fn rank_sum_null_calibrated() {
    for (name, seed, na, nb) in [("exact", 21, 10, 12), ("contour", 22, 60, 70)] {
        let ps = batch(
            seed,
            &SIDES,
            |r| (r.normals(na, 0.0, 1.0), r.normals(nb, 0.0, 1.0)),
            |(a, b), s| {
                let f = TwoSample::fit(a, b).unwrap();
                f.test(
                    TwoSampleH::Rank {
                        method: RankMethod::MannWhitney,
                    },
                    s,
                    AN,
                )
                .unwrap()
                .p_value
            },
        );
        for (s, p) in SIDES.iter().zip(&ps) {
            check(&format!("rank-sum {name} {s:?}"), p, true);
        }
    }
}

#[test]
fn signed_rank_null_calibrated() {
    let h = OneSampleH::SignedRank { mu0: 1.0 };
    // The integers have ties and zeros.
    let whole = |x: Vec<f64>| x.into_iter().map(f64::round).collect();
    let as_is = |x: Vec<f64>| x;
    for (name, seed, n, round) in [
        ("small", 28, 10, as_is as fn(Vec<f64>) -> Vec<f64>),
        ("whole numbers", 29, 30, whole),
        ("series", 30, 300, as_is),
    ] {
        let ps = batch(
            seed,
            &SIDES,
            |r| round(r.normals(n, 1.0, 2.0)),
            |x, s| OneSample::fit(x).unwrap().test(h, s, AN).unwrap().p_value,
        );
        for (s, p) in SIDES.iter().zip(&ps) {
            check(&format!("signed-rank {name} {s:?}"), p, true);
        }
    }
}

#[test]
fn brunner_munzel_null_calibrated() {
    let ps = batch(
        23,
        &SIDES,
        |r| (r.normals(30, 0.0, 1.0), r.normals(40, 0.0, 3.0)),
        |(a, b), s| {
            let f = TwoSample::fit(a, b).unwrap();
            f.test(
                TwoSampleH::Rank {
                    method: RankMethod::BrunnerMunzel,
                },
                s,
                AN,
            )
            .unwrap()
            .p_value
        },
    );
    for (s, p) in SIDES.iter().zip(&ps) {
        check(&format!("brunner-munzel {s:?}"), p, false);
    }
}

/// `RankMethod::Auto` where it takes Mann–Whitney (discrete), where it takes
/// Brunner–Munzel (unequal spread), and under permutation at a size where many
/// draws separate the groups (discrete).
#[test]
fn rank_auto_null_calibrated() {
    let h = TwoSampleH::Rank {
        method: RankMethod::Auto,
    };
    for (name, seed, na, sd_a, nb, perm, discrete) in [
        ("small", 41, 9, 1.0, 40, false, true),
        ("large", 42, 10, 3.0, 40, false, false),
        ("permutation", 43, 4, 1.0, 5, true, true),
    ] {
        let ps = batch(
            seed,
            &SIDES,
            |r| (r.normals(na, 0.0, sd_a), r.normals(nb, 0.0, 1.0), r.u64()),
            |(a, b, seed), s| {
                let m = if perm {
                    Method::Permutation {
                        n_perm: 100,
                        seed: *seed,
                    }
                } else {
                    AN
                };
                let f = TwoSample::fit(a, b).unwrap();
                f.test(h, s, m).unwrap().p_value
            },
        );
        for (s, p) in SIDES.iter().zip(&ps) {
            check(&format!("rank auto {name} {s:?}"), p, discrete);
        }
    }
}

#[test]
fn ks2_null_calibrated() {
    for (name, seed, na, nb) in [("strip", 24, 10, 12), ("walk", 25, 1001, 1000)] {
        let ps = batch(
            seed,
            &SIDES,
            |r| (r.normals(na, 0.0, 1.0), r.normals(nb, 0.0, 1.0)),
            |(a, b), s| {
                let f = TwoSample::fit(a, b).unwrap();
                f.test(TwoSampleH::KolmogorovSmirnov, s, AN)
                    .unwrap()
                    .p_value
            },
        );
        for (s, p) in SIDES.iter().zip(&ps) {
            check(&format!("ks2 {name} {s:?}"), p, true);
        }
    }
}

#[test]
fn ad2_null_calibrated() {
    // The grid, the limit law at two sizes, and the normal form with ties.
    for (name, seed, na, nb, levels) in [
        ("10 v 12", 47, 10, 12, false),
        ("1001 v 1000", 48, 1001, 1000, false),
        ("200 v 220", 49, 200, 220, false),
        ("300 v 320, 5 levels", 50, 300, 320, true),
    ] {
        let sample = |r: &mut Rng, n| {
            let mut x = r.normals(n, 0.0, 1.0);
            if levels {
                x.iter_mut().for_each(|v| *v = v.round().clamp(-2.0, 2.0));
            }
            x
        };
        let ps = batch(
            seed,
            &[Sidedness::TwoSided],
            |r| (sample(r, na), sample(r, nb)),
            |(a, b), s| {
                let f = TwoSample::fit(a, b).unwrap();
                f.test(TwoSampleH::AndersonDarling, s, AN).unwrap().p_value
            },
        );
        check(&format!("ad2 {name}"), &ps[0], true);
    }
}

#[cfg(feature = "dist")]
#[test]
fn ks1_null_calibrated() {
    use commonstats::KsExact;
    use commonstats::OneSample;
    use commonstats::OneSampleH;
    use commonstats::dist::continuous::Normal;
    let d = Normal::new(0.0, 1.0).unwrap();
    for (n, seed) in [(20, 26), (200, 27)] {
        let ps = batch(
            seed,
            &SIDES,
            |r| r.normals(n, 0.0, 1.0),
            |x, s| {
                let f = OneSample::fit(x).unwrap();
                f.test(
                    OneSampleH::KolmogorovSmirnov {
                        dist: &d,
                        exact: KsExact::Auto,
                    },
                    s,
                    AN,
                )
                .unwrap()
                .p_value
            },
        );
        for (s, p) in SIDES.iter().zip(&ps) {
            check(&format!("ks1 n={n} {s:?}"), p, false);
        }
    }
}

#[cfg(feature = "dist")]
#[test]
fn ad_null_calibrated() {
    use commonstats::dist::continuous::Normal;
    let d = Normal::new(0.0, 1.0).unwrap();
    for (n, seed) in [(5, 40), (20, 41), (200, 42)] {
        let ps = batch(
            seed,
            &[Sidedness::TwoSided],
            |r| r.normals(n, 0.0, 1.0),
            |x, s| {
                let f = OneSample::fit(x).unwrap();
                f.test(OneSampleH::AndersonDarling { dist: &d }, s, AN)
                    .unwrap()
                    .p_value
            },
        );
        check(&format!("ad n={n}"), &ps[0], false);
    }
}

#[test]
fn normality_null_calibrated() {
    for (n, seed) in [(3, 43), (8, 44), (20, 45), (200, 46)] {
        let ps = batch(
            seed,
            &[Sidedness::TwoSided],
            |r| r.normals(n, 3.0, 2.0),
            |x, s| {
                let f = OneSample::fit(x).unwrap();
                f.test(OneSampleH::Normality, s, AN).unwrap().p_value
            },
        );
        check(&format!("normality n={n}"), &ps[0], false);
    }
}

#[test]
fn skewtest_null_calibrated() {
    let ps = batch(
        28,
        &SIDES,
        |r| r.normals(50, 0.0, 1.0),
        |x, s| {
            let f = commonstats::OneSample::fit(x).unwrap();
            f.test(commonstats::OneSampleH::Skewness, s, AN)
                .unwrap()
                .p_value
        },
    );
    for (s, p) in SIDES.iter().zip(&ps) {
        check(&format!("skewtest {s:?}"), p, false);
    }
}

/// `ChiSqCorr` holds two-sided only: its one-sided p above ½ is too small.
#[test]
fn table_2x2_null_calibrated() {
    for (method, sides) in [
        (TableMethod::Exact, &SIDES[..]),
        (TableMethod::ChiSqCorr, &[Sidedness::TwoSided]),
    ] {
        let ps = batch(
            29,
            sides,
            |r| {
                let mut succ = || (0..20).filter(|_| r.unif() < 0.4).count() as f64;
                let (a, b) = (succ(), succ());
                [a, 20.0 - a, b, 20.0 - b]
            },
            |c, s| {
                let t: [&[f64]; 2] = [&c[..2], &c[2..]];
                let f = Table::fit(&t).unwrap();
                // No event in either group, or only events: nothing to test.
                f.test(TableH::Independence { method }, s, AN)
                    .map_or(1.0, |r| r.p_value)
            },
        );
        for (s, p) in sides.iter().zip(&ps) {
            check(&format!("{method:?} {s:?}"), p, true);
        }
    }
}

/// The rank correlations under independence: exact, and above the exact limit
/// (n = 40 for Spearman's corrected t, n = 120 for Kendall's Pearson curve).
/// Discrete, so the share is held from above. Pairs on 3 and 4 levels take the
/// exact p and the permutation p.
#[test]
fn rank_correlation_null_calibrated() {
    for (m, exact, large, seed) in [
        (CorMethod::Spearman, 9, 40, 30),
        (CorMethod::Kendall, 12, 120, 34),
    ] {
        for (n, seed) in [(exact, seed), (large, seed + 1)] {
            let ps = batch(
                seed,
                &SIDES,
                |r| (r.normals(n, 0.0, 1.0), r.normals(n, 0.0, 1.0)),
                |(a, b), s| {
                    let f = Bivariate::fit(a, b, m).unwrap();
                    f.test(BivariateH::Zero, s, AN).unwrap().p_value
                },
            );
            for (s, p) in SIDES.iter().zip(&ps) {
                check(&format!("{m:?} n = {n} {s:?}"), p, true);
            }
        }
        for (seed, exact) in [(seed + 2, false), (seed + 3, true)] {
            let ps = batch(
                seed,
                &SIDES,
                |r| {
                    let mut levels =
                        |k: f64| -> Vec<f64> { (0..12).map(|_| (r.unif() * k).floor()).collect() };
                    (levels(3.0), levels(4.0), r.u64())
                },
                |(a, b, seed), s| {
                    let f = Bivariate::fit(a, b, m).unwrap();
                    let by = if exact {
                        AN
                    } else {
                        Method::Permutation {
                            n_perm: 100,
                            seed: *seed,
                        }
                    };
                    f.test(BivariateH::Zero, s, by).unwrap().p_value
                },
            );
            for (s, p) in SIDES.iter().zip(&ps) {
                check(&format!("{m:?} with ties, exact {exact}, {s:?}"), p, true);
            }
        }
    }
}
