//! Permutation p-values of the `htest` fits against an independent replay
//! (`scripts/gen_oracle.py htest_perm`): the generator re-implements the
//! published draw stream from its definition, takes every draw's statistic in
//! mpmath or exact rationals and counts `T_d ≥ T_0`. The enumerated sign-flip
//! cases are also cross-checked against `scipy.stats.permutation_test` at
//! generation. Also: the published draws themselves, one case against
//! recorded reference values, the `run_serial` numbering, and the error contract.
use commonstats::accum::Accumulator;
use commonstats::error::StatError;
use commonstats::resample::{NullDist, Scheme, draw_permutation, draw_sign_flips, run_serial};
use commonstats::{
    Bivariate, BivariateH, CorMethod, Counts, CountsH, Groups, GroupsH, Method, OneSample,
    OneSampleH, Proportion, ProportionH, ProportionMethod, RankMethod, Sidedness, Table, TableH,
    TableMethod, TestResult, TwoSample, TwoSampleH, VarAssumption,
};
use serde::Deserialize;

mod common;
use common::{Tol, assert_close, assert_perm_null, load, side};

#[derive(Deserialize)]
struct Fixture {
    streams: Streams,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Streams {
    perm: Vec<PermDraw>,
    signs: Vec<SignDraw>,
}

#[derive(Deserialize)]
struct PermDraw {
    n: usize,
    draw: u64,
    seed: u64,
    out: Vec<u32>,
}

#[derive(Deserialize)]
struct SignDraw {
    n: usize,
    draw: u64,
    seed: u64,
    exact: bool,
    out: Vec<f64>,
}

#[derive(Deserialize)]
struct Case {
    test: String,
    #[serde(default)]
    a: Vec<f64>,
    #[serde(default)]
    b: Vec<f64>,
    #[serde(default)]
    mu0: f64,
    #[serde(default)]
    var: String,
    #[serde(default)]
    groups: Vec<Vec<f64>>,
    #[serde(default)]
    table: Vec<Vec<f64>>,
    side: String,
    n_perm: u64,
    seed: u64,
    n_draws: u64,
    exact: bool,
    expected: f64,
    // None: a draw failed or is infinite, so the crate's null_max is +inf.
    null_max: Option<f64>,
    #[serde(default)]
    failed: u64,
}

fn fixture() -> Fixture {
    load("htest_perm")
}

/// The permutation result of `c` and the analytic result of the same test.
fn run(c: &Case) -> (TestResult, TestResult) {
    let s = side(&c.side);
    let perm = Method::Permutation {
        n_perm: c.n_perm,
        seed: c.seed,
    };
    let both = |f: &dyn Fn(Method) -> TestResult| (f(perm), f(Method::Analytic));
    match c.test.as_str() {
        "one" => {
            let f = OneSample::fit(&c.a).unwrap();
            both(&|m| f.test(OneSampleH::Mean { mu0: c.mu0 }, s, m).unwrap())
        }
        "paired" => {
            let f = OneSample::fit_paired(&c.a, &c.b).unwrap();
            both(&|m| f.test(OneSampleH::Mean { mu0: c.mu0 }, s, m).unwrap())
        }
        "two" => {
            let var = match c.var.as_str() {
                "equal" => VarAssumption::Equal,
                "welch" => VarAssumption::Welch,
                other => panic!("unknown var {other}"),
            };
            let f = TwoSample::fit(&c.a, &c.b).unwrap();
            both(&|m| f.test(TwoSampleH::Mean { var }, s, m).unwrap())
        }
        "ranksum" => {
            let f = TwoSample::fit(&c.a, &c.b).unwrap();
            both(&|m| {
                f.test(
                    TwoSampleH::Rank {
                        method: RankMethod::MannWhitney,
                    },
                    s,
                    m,
                )
                .unwrap()
            })
        }
        "bm" => {
            let f = TwoSample::fit(&c.a, &c.b).unwrap();
            both(&|m| {
                f.test(
                    TwoSampleH::Rank {
                        method: RankMethod::BrunnerMunzel,
                    },
                    s,
                    m,
                )
                .unwrap()
            })
        }
        "ks2" => {
            let f = TwoSample::fit(&c.a, &c.b).unwrap();
            both(&|m| f.test(TwoSampleH::Ks, s, m).unwrap())
        }
        "cor" | "spearman" | "kendall" => {
            let method = match c.test.as_str() {
                "cor" => CorMethod::Pearson,
                "spearman" => CorMethod::Spearman,
                _ => CorMethod::Kendall,
            };
            let f = Bivariate::fit(&c.a, &c.b, method).unwrap();
            both(&|m| f.test(BivariateH::Zero, s, m).unwrap())
        }
        "groups" => {
            let g: Vec<&[f64]> = c.groups.iter().map(Vec::as_slice).collect();
            let f = Groups::fit(&g).unwrap();
            both(&|m| f.test(GroupsH::Omnibus, s, m).unwrap())
        }
        "table" => {
            let t: Vec<&[f64]> = c.table.iter().map(Vec::as_slice).collect();
            let f = Table::fit(&t).unwrap();
            both(&|m| f.test(CHISQ, s, m).unwrap())
        }
        other => panic!("unknown test {other}"),
    }
}

const CHISQ: TableH = TableH::Independence {
    method: TableMethod::ChiSq,
};

#[test]
fn published_draws_match_the_replayed_stream() {
    let f = fixture();
    for d in &f.streams.perm {
        let mut out = vec![0u32; d.n];
        draw_permutation(d.n, d.draw, d.seed, &mut out).unwrap();
        assert_eq!(out, d.out, "draw_permutation n {} draw {}", d.n, d.draw);
    }
    for d in &f.streams.signs {
        let mut out = vec![0.0; d.n];
        draw_sign_flips(d.n, d.draw, d.seed, d.exact, &mut out).unwrap();
        assert_eq!(out, d.out, "draw_sign_flips n {} draw {}", d.n, d.draw);
    }
    assert_eq!(f.streams.perm.len() + f.streams.signs.len(), 13);
}

#[test]
fn permutation_p_matches_the_replay() {
    let f = fixture();
    for c in &f.cases {
        let label = format!("{} {} {} n_perm {}", c.test, c.var, c.side, c.n_perm);
        let (r, an) = run(c);
        // The rank-sum null is centred at nA·nB/2 (so |T| is a two-sided
        // distance); its statistic is the plain U.
        let mut centred = r.clone();
        if c.test == "ranksum" {
            centred.statistic -= (c.a.len() * c.b.len()) as f64 / 2.0;
        }
        // The KS null holds the side's own statistic, tested upward.
        if c.test == "ks2" {
            centred.side = Sidedness::Greater;
        }
        assert_perm_null(&centred, &label);
        let info = r.perm.expect("permutation result carries PermInfo");
        // p = count / B: the counts must agree exactly.
        assert_eq!(r.p_value, c.expected, "{label}: p");
        assert_eq!(info.n_draws, c.n_draws, "{label}: B");
        assert_eq!(info.exact, c.exact, "{label}: exact");
        assert_eq!(info.failed, c.failed, "{label}: failed");
        match c.null_max {
            Some(m) => assert_close(
                &format!("{label}: null_max"),
                info.null_max,
                m,
                Tol {
                    rel: 1e-13,
                    abs: 0.0,
                },
            ),
            None => assert_eq!(info.null_max, f64::INFINITY, "{label}: null_max"),
        }
        // Only the p-value comes from the draws.
        assert_eq!(r.statistic, an.statistic);
        assert_eq!(r.df.map(f64::to_bits), an.df.map(f64::to_bits)); // `None` for rank sum and Kendall
        assert_eq!(r.df2, an.df2);
        assert_eq!(r.side, an.side);
        assert!(an.perm.is_none());
    }
    // 4 sign-flip fits × 3 sides, 3 two-sample × 3, correlation × 3, 2 ANOVA
    // and 4 tables × TwoSided, 2 rank-sum samples × 3, 2 Brunner–Munzel × 3,
    // 1 KS × 3, 2 samples under Spearman and under Kendall × 3.
    assert_eq!(f.cases.len(), 57);
}

// One-sample sign flips (random draws, n = 70) and the regressor test (shuffles,
// n = 20), each against the p, largest null t and observed t of a separate
// implementation for the same data, seed and n_perm. The data are
// `x_i = sin(1.3·i + 0.4) + 0.15` and, for the regressor test,
// `a_i = cos(0.7·i)` against `b_i = sin(2.1·i) + 0.3·a_i`. The values
// are recorded from that implementation's output, not from this crate.
#[test]
fn same_draws_and_p_as_recorded_reference() {
    let x: Vec<f64> = (0..70)
        .map(|i| (1.3 * i as f64 + 0.4).sin() + 0.15)
        .collect();
    let a: Vec<f64> = (0..20).map(|i| (0.7 * i as f64).cos()).collect();
    let b: Vec<f64> = (0..20)
        .map(|i| (2.1 * i as f64).sin() + 0.3 * a[i])
        .collect();
    let perm = Method::Permutation {
        n_perm: 5000,
        seed: 2026,
    };
    let one = OneSample::fit(&x).unwrap();
    let cor = Bivariate::fit(&a, &b, CorMethod::Pearson).unwrap();
    // (result, (reference p, max over draws 1..B−1 of the oriented t, observed t))
    let cases = [
        (
            one.test(OneSampleH::Mean { mu0: 0.0 }, Sidedness::TwoSided, perm),
            REF_ONE_TWO_SIDED,
        ),
        (
            one.test(OneSampleH::Mean { mu0: 0.0 }, Sidedness::Greater, perm),
            REF_ONE_GREATER,
        ),
        (
            cor.test(BivariateH::Zero, Sidedness::TwoSided, perm),
            REF_COR_TWO_SIDED,
        ),
        (
            cor.test(BivariateH::Zero, Sidedness::Less, perm),
            REF_COR_LESS,
        ),
    ];
    for (i, (r, (p, null_max, t))) in cases.into_iter().enumerate() {
        let r = r.unwrap();
        let info = r.perm.unwrap();
        assert_eq!(r.p_value, p, "case {i}: p");
        assert_close(
            &format!("case {i}: t"),
            r.statistic,
            t,
            Tol {
                rel: 1e-12,
                abs: 0.0,
            },
        );
        assert_eq!(info.n_draws, 5000, "case {i}");
        assert_close(
            &format!("case {i}: null_max"),
            info.null_max,
            null_max,
            Tol {
                rel: 1e-12,
                abs: 0.0,
            },
        );
    }
}

const REF_ONE_TWO_SIDED: (f64, f64, f64) = (0.0502, 4.8716999525585365, 2.026106898586592);
const REF_ONE_GREATER: (f64, f64, f64) = (0.0268, 3.927786856801206, 2.026106898586592);
const REF_COR_TWO_SIDED: (f64, f64, f64) = (0.129, 4.9717717480736905, 1.567818217201777);
const REF_COR_LESS: (f64, f64, f64) = (0.936, 4.59894264466578, 1.567818217201777);

// `run_serial` with b draws numbers them 1..=b, so with NullDist's
// (count + 1)/(b + 1) it gives the p of a permutation test with n_perm = b + 1.
#[test]
fn run_serial_equals_a_test_with_one_more_draw() {
    let a = [0.3, -1.2, 0.8, 2.1, -0.4, 1.7, 0.2, -0.9, 1.1, 0.6];
    let b = [0.4, -0.7, 1.2, -0.3, 0.9, 0.8, -1.1, 0.5, 1.6, -0.2];
    let t = |base: &[&[f64]], idx: &[u32]| {
        let mut c = commonstats::accum::moments::CoMoment::empty();
        for (&x, &i) in base[0].iter().zip(idx) {
            c.update((x, base[1][i as usize]));
        }
        let (r, df) = (c.pearson(), c.count() as f64 - 2.0);
        r * (df / (1.0 - r * r)).sqrt()
    };
    let base: &[&[f64]] = &[&a, &b];
    let observed = t(base, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
    let (draws, seed) = (299u64, 17u64);
    let mut dist = NullDist::new(observed, Sidedness::TwoSided);
    run_serial(Scheme::Permutation, base, 10, draws, seed, t, &mut dist).unwrap();
    let fit = Bivariate::fit(&a, &b, CorMethod::Pearson).unwrap();
    let method = Method::Permutation {
        n_perm: draws + 1,
        seed,
    };
    let r = fit
        .test(BivariateH::Zero, Sidedness::TwoSided, method)
        .unwrap();
    assert_eq!(dist.finalize(), r.p_value);
    assert!(r.p_value > 1.0 / 300.0 && r.p_value < 1.0);
}

#[test]
fn permutation_errors() {
    let dom = |r: Result<TestResult, StatError>| matches!(r, Err(StatError::DomainError(_)));
    let unsupported =
        |r: Result<TestResult, StatError>| matches!(r, Err(StatError::Unsupported(_)));
    let x = [0.3, -1.2, 0.8, 2.1, -0.4];
    let one = OneSample::fit(&x).unwrap();
    let h = OneSampleH::Mean { mu0: 0.0 };
    let m = Method::Permutation { n_perm: 0, seed: 1 };
    assert!(dom(one.test(h, Sidedness::TwoSided, m)));
    let m = Method::Permutation {
        n_perm: u64::from(u32::MAX) + 1,
        seed: 1,
    };
    let r = one.test(h, Sidedness::TwoSided, m);
    assert!(matches!(r, Err(StatError::TooLarge(_))), "{r:?}");
    let m = Method::Permutation {
        n_perm: 100,
        seed: 1,
    };
    let two = TwoSample::fit(&x, &[1.0, 2.0, 0.5]).unwrap();
    assert!(unsupported(two.test(
        TwoSampleH::Var,
        Sidedness::TwoSided,
        m
    )));
    let counts = Counts::fit(&[3.0, 5.0, 2.0]).unwrap();
    let gof = CountsH::Gof {
        expected: &[4.0, 4.0, 2.0],
    };
    assert!(unsupported(counts.test(gof, Sidedness::Greater, m)));
    let prop = Proportion::fit(3, 10).unwrap();
    assert!(unsupported(prop.test(
        ProportionH::Rate {
            p0: 0.5,
            method: ProportionMethod::Exact
        },
        Sidedness::TwoSided,
        m
    )));
    for bad in [-1.0, 2.5, f64::NAN, f64::INFINITY] {
        let t: [&[f64]; 2] = [&[3.0, bad], &[1.0, 4.0]];
        // Negative and non-finite counts fail at `fit`, a fractional one at `test`.
        let r = Table::fit(&t).and_then(|table| table.test(CHISQ, Sidedness::TwoSided, m));
        assert!(dom(r), "count {bad}");
    }
}

// A shuffle that restores the exact anti-correlation has r = −1: t = −∞, not
// NaN, so it is a finite count and shows in `null_max`, never past it.
#[test]
fn perfect_correlation_draw_is_infinite() -> Result<(), StatError> {
    let a = [3.4, 3.9, 5.2, 5.6, 6.7, 6.9, 7.1];
    let mut b: Vec<f64> = a.iter().map(|v| -3.0 * v + 1.0).collect();
    b.swap(5, 6);
    let f = Bivariate::fit(&a, &b, CorMethod::Pearson)?;
    let m = Method::Permutation {
        n_perm: 2000,
        seed: 1,
    };
    let r = f.test(BivariateH::Zero, Sidedness::Less, m)?;
    let info = r.perm.unwrap();
    assert_eq!(info.failed, 0);
    assert!(
        info.null_max >= -r.statistic,
        "null_max {} below |t0| {}",
        info.null_max,
        -r.statistic
    );
    Ok(())
}

// The sign-flip draws of x − mu0 are not rescaled, so a huge mu0 puts their
// spread past the streaming variance range; their t must still be exact. Only
// the all-plus and all-minus patterns of the 256 reach |T_0|: p = 2/256.
#[test]
fn sign_flips_with_huge_mu0() -> Result<(), StatError> {
    let f = OneSample::fit(&[1.0, 2.0, 3.5, 0.25, 4.0, 2.5, 1.5, 3.0])?;
    let m = Method::Permutation {
        n_perm: 999,
        seed: 1,
    };
    for mu0 in [1e140, 1e300] {
        let r = f.test(OneSampleH::Mean { mu0 }, Sidedness::TwoSided, m)?;
        assert_eq!(r.p_value, 0.0078125, "mu0 = {mu0:e}");
    }
    Ok(())
}
