//! Rank tests against exact counts and mpmath truth, cross-checked with R and
//! scipy at generation (`scripts/gen_oracle.py htest_rank`): the Mann–Whitney
//! U, its exact p-values with and without ties, the rank effect sizes, D'Agostino's
//! skewness test, Fisher's exact test and its odds ratio, and the error
//! contract.
use commonstats::error::StatError;
use commonstats::resample::draw_permutation;
use commonstats::{
    EffectKind, Method, OneSample, OneSampleH, RankMethod, Sidedness, Table, TableH, TableMethod,
    TwoSample, TwoSampleH, VarAssumption,
};
use serde::Deserialize;

mod common;
use common::{Tol, assert_close, load, side};

const AN: Method = Method::Analytic;
const MW: TwoSampleH = TwoSampleH::Rank {
    method: RankMethod::MannWhitney,
};
const AUTO: TwoSampleH = TwoSampleH::Rank {
    method: RankMethod::Auto,
};
const BM: TwoSampleH = TwoSampleH::Rank {
    method: RankMethod::BrunnerMunzel,
};

#[derive(Deserialize)]
struct RankSumFixture {
    rows: Vec<Row>,
    effects: Vec<Effects>,
}

#[derive(Deserialize)]
struct Row {
    a: Vec<f64>,
    b: Vec<f64>,
    side: String,
    u: f64,
    p: f64,
}

#[derive(Deserialize)]
struct Effects {
    a: Vec<f64>,
    b: Vec<f64>,
    ps: f64,
    rb: f64,
}

#[test]
fn rank_sum_matches_r() {
    for r in load::<RankSumFixture>("htest_ranksum").rows {
        let f = TwoSample::fit(&r.a, &r.b).unwrap();
        let t = f.test(MW, side(&r.side), AN).unwrap();
        let label = format!("{}x{} {}", r.a.len(), r.b.len(), r.side);
        assert_eq!(t.statistic, r.u, "{label}"); // U is a half-integer, exact
        assert!(t.df.is_none());
        assert_close(
            &format!("ranksum p {label}"),
            t.p_value,
            r.p,
            Tol {
                rel: 1e-13,
                abs: 0.0,
            },
        );
    }
}

#[test]
fn rank_effects_match_effectsize() {
    let tol = || Tol {
        rel: 1e-15,
        abs: 0.0,
    };
    for e in load::<RankSumFixture>("htest_ranksum").effects {
        let f = TwoSample::fit(&e.a, &e.b).unwrap();
        let ps = f.effect_size(MW, EffectKind::Default).unwrap();
        assert_eq!(ps.kind, EffectKind::ProbSuperiority);
        assert_close("ps", ps.value, e.ps, tol());
        let rb = f.effect_size(MW, EffectKind::RankBiserial).unwrap();
        assert_close("rb", rb.value, e.rb, tol());
    }
}

#[test]
fn rank_sum_separated_exact_tail() {
    let a: Vec<f64> = (50..99).map(f64::from).collect();
    let b: Vec<f64> = (1..50).map(f64::from).collect();
    let f = TwoSample::fit(&a, &b).unwrap();
    let p = f.test(MW, Sidedness::TwoSided, AN).unwrap().p_value;
    // 2 / C(98, 49), mpmath
    assert_close(
        "sep",
        p,
        7.850_029_192_963_324e-29,
        Tol {
            rel: 1e-14,
            abs: 0.0,
        },
    );
}

// R wilcox.test(x, b, exact = TRUE) and ks.test(x, b, exact = TRUE): p for `less`,
// `greater` and two-sided, D for the side that R calls so. 7 is tied in the last row.
#[test]
fn one_value_against_a_sample() {
    let b = [1.5, 2.5, 4.0, 7.0, 7.5];
    let tied = [1.5, 2.5, 7.0, 7.0, 7.5];
    let (s, t) = (1.0 / 6.0, 1.0 / 3.0);
    let rows = [
        (
            3.25,
            &b[..],
            2.0,
            [0.5, 4.0 * s, 1.0],
            [0.4, 0.6, 0.6],
            [4.0 * s, 0.5, 1.0],
        ),
        (9.0, &b[..], 5.0, [1.0, s, t], [1.0, 0.0, 1.0], [s, 1.0, t]),
        (
            3.0,
            &[4.0][..],
            0.0,
            [0.5, 1.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 0.5, 1.0],
        ),
        (
            7.0,
            &tied[..],
            3.0,
            [5.0 * s, 4.0 * s, 1.0],
            [0.4, 0.2, 0.4],
            [4.0 * s, 5.0 * s, 1.0],
        ),
    ];
    let tol = || Tol {
        rel: 1e-14,
        abs: 0.0,
    };
    let two = Sidedness::TwoSided;
    let perm = Method::Permutation {
        n_perm: 20_000,
        seed: 5,
    };
    for (x, b, u, mw, d, ks) in rows {
        let f = TwoSample::fit(&[x], b).unwrap();
        for (i, side) in [Sidedness::Less, Sidedness::Greater, two]
            .into_iter()
            .enumerate()
        {
            for (h, stat, p) in [(MW, u, mw[i]), (TwoSampleH::KolmogorovSmirnov, d[i], ks[i])] {
                let label = format!("{x} {h:?} {side:?}");
                let r = f.test(h, side, AN).unwrap();
                assert_eq!(r.statistic, stat, "{label}");
                assert_close(&label, r.p_value, p, tol());
                // 5 standard deviations of a share of 20,000 draws.
                let drawn = f.test(h, side, perm).unwrap().p_value;
                assert!((drawn - p).abs() < 0.018, "{label}: {drawn} vs {p}");
            }
            // Brunner–Munzel has no variance here, so `Auto` never takes it.
            for m in [AN, perm] {
                assert_eq!(f.test(AUTO, side, m), f.test(MW, side, m));
            }
        }
        let few = StatError::TooFewObservations { needed: 2, got: 1 };
        for m in [AN, perm] {
            assert_eq!(f.test(BM, two, m).err(), Some(few.clone()));
        }
        assert_eq!(f.ci(BM, 0.95).err(), Some(few));
        assert!(matches!(f.ci(AUTO, 0.95), Err(StatError::Unsupported(_))));
        let ps = f.effect_size(AUTO, EffectKind::ProbSuperiority).unwrap();
        assert_eq!(ps.value, u / b.len() as f64);
    }
    assert_eq!(
        TwoSample::fit(&[], &[1.0]).err(),
        Some(StatError::EmptyInput)
    );
}

#[test]
fn rank_sum_all_tied() {
    let x = [1.0; 8];
    let f = TwoSample::fit(&x, &x).unwrap();
    for s in [Sidedness::Less, Sidedness::Greater, Sidedness::TwoSided] {
        let t = f.test(MW, s, AN).unwrap();
        assert_eq!((t.statistic, t.p_value), (32.0, 1.0), "{s:?}");
    }
}

#[test]
fn rank_sum_nan_in_data() {
    let f = TwoSample::fit(&[1.0, f64::NAN, 3.0], &[2.0, 4.0]).unwrap();
    let t = f.test(MW, Sidedness::TwoSided, AN).unwrap();
    assert!(t.statistic.is_nan() && t.p_value.is_nan());
}

#[test]
fn rank_sum_errors() {
    let f = TwoSample::fit(&[1.0, 2.0, 3.0], &[2.5, 4.0]).unwrap();
    assert!(matches!(f.ci(MW, 0.95), Err(StatError::Unsupported(_))));
    assert!(matches!(
        f.effect_size(MW, EffectKind::CohenD),
        Err(StatError::Unsupported(_))
    ));
}

// Ranks come from the raw values: scaling for range must not tie tiny values.
#[test]
fn rank_sum_ranks_ignore_the_scale() {
    let f = TwoSample::fit(&[1e300, 1e300, 2e-300], &[1e-300, 5e299]).unwrap();
    let t = f.test(MW, Sidedness::TwoSided, AN).unwrap();
    assert_eq!(t.statistic, 5.0);
    let f = TwoSample::fit(&[1e300, 2e300, 3e300], &[1e-300, 2e-300, 3e-300]).unwrap();
    let t = f.test(MW, Sidedness::TwoSided, AN).unwrap();
    assert_close(
        "p",
        t.p_value,
        0.1,
        Tol {
            rel: 1e-14,
            abs: 0.0,
        },
    );
    let ps = f.effect_size(MW, EffectKind::Default).unwrap();
    assert_eq!(ps.value, 1.0);
}

#[derive(Deserialize)]
struct BmRow {
    a: Vec<f64>,
    b: Vec<f64>,
    side: String,
    stat: Option<f64>,
    df: Option<f64>,
    p: Option<f64>,
    p_hat: f64,
    ci_lo: Option<f64>,
    ci_hi: Option<f64>,
    scipy_p: Option<f64>,
    r_p: Option<f64>,
    r_ci_lo: Option<f64>,
    r_ci_hi: Option<f64>,
}

#[derive(Deserialize)]
struct BmFixture {
    rows: Vec<BmRow>,
}

#[test]
fn brunner_munzel_matches_r() {
    let t13 = || Tol {
        rel: 1e-13,
        abs: 0.0,
    };
    let fx: BmFixture = load("htest_bm");
    let mut regular = 0;
    for r in fx.rows.iter().filter(|r| r.stat.is_some()) {
        regular += 1;
        let label = format!("{}x{} {}", r.a.len(), r.b.len(), r.side);
        let f = TwoSample::fit(&r.a, &r.b).unwrap();
        let h = BM;
        let t = f.test(h, side(&r.side), AN).unwrap();
        assert_close(
            &format!("{label} stat"),
            t.statistic,
            r.stat.unwrap(),
            t13(),
        );
        assert_close(&format!("{label} df"), t.df.unwrap(), r.df.unwrap(), t13());
        assert_close(&format!("{label} p"), t.p_value, r.p.unwrap(), t13());
        // scipy and R agree with the mpmath truth at generation.
        assert!(r.scipy_p.is_some() && r.r_p.is_some());
        let ci = f.ci(h, 0.95).unwrap();
        assert_close(&format!("{label} ci lo"), ci.lower, r.ci_lo.unwrap(), t13());
        assert_close(&format!("{label} ci hi"), ci.upper, r.ci_hi.unwrap(), t13());
        // R's interval is unclipped: only inside [0, 1] does it equal ours.
        for (ours, theirs) in [(ci.lower, r.r_ci_lo), (ci.upper, r.r_ci_hi)] {
            if ours > 0.0 && ours < 1.0 {
                assert_close(&format!("{label} r ci"), ours, theirs.unwrap(), t13());
            }
        }
        let ps = f.effect_size(h, EffectKind::ProbSuperiority).unwrap();
        assert_close(&format!("{label} p_hat"), ps.value, r.p_hat, t13());
        let rb = f.effect_size(h, EffectKind::RankBiserial).unwrap();
        assert_close(&format!("{label} rb"), rb.value, 2.0 * r.p_hat - 1.0, t13());
    }
    assert_eq!(regular, 12);
}

#[test]
fn brunner_munzel_separated() {
    let (lo, hi) = ([1., 2., 3., 4., 5.], [6., 7., 8., 9., 10.]);
    // The share of draws whose group A is one whole group of the data: the
    // observed split, and either one.
    let perm = Method::Permutation {
        n_perm: 2000,
        seed: 1,
    };
    let (mut same, mut either) = (0u32, 0u32);
    let mut idx = [0u32; 10];
    for d in 0..2000 {
        draw_permutation(10, d, 1, &mut idx).unwrap();
        let first = idx[..5].iter().filter(|&&i| i < 5).count();
        same += u32::from(first == 5);
        either += u32::from(first == 5 || first == 0);
    }
    for (a, b, stat, toward) in [
        (&hi, &lo, f64::INFINITY, Sidedness::Greater),
        (&lo, &hi, f64::NEG_INFINITY, Sidedness::Less),
    ] {
        let f = TwoSample::fit(a, b).unwrap();
        for s in SIDES {
            let r = f.test(BM, s, AN).unwrap();
            assert_eq!(r.statistic, stat);
            assert!(r.df.is_some_and(f64::is_nan) && r.p_value.is_nan(), "{s:?}");
            let r = f.test(BM, s, perm).unwrap();
            let count = match s {
                Sidedness::TwoSided => either,
                s if s == toward => same,
                _ => 2000,
            };
            assert_eq!(r.p_value, f64::from(count) / 2000.0, "{s:?}");
            assert_eq!(r.statistic, stat);
            assert_eq!(r.perm.unwrap().failed, 0);
        }
        let ci = f.ci(BM, 0.95).unwrap();
        assert!(ci.lower.is_nan() && ci.upper.is_nan());
        let ps = f.effect_size(BM, EffectKind::ProbSuperiority).unwrap();
        assert_eq!(ps.value, f64::from(stat > 0.0));
    }
}

/// `Auto` is the named test, field for field, and names it: Brunner–Munzel from
/// 10 values in both groups, Mann–Whitney below and for separated groups, and
/// Brunner–Munzel at every size under permutation. Where every value is tied it is
/// Mann–Whitney throughout.
#[test]
fn rank_auto_is_the_test_it_names() {
    let up = |n: u32, from: f64| -> Vec<f64> { (0..n).map(|i| f64::from(i) + from).collect() };
    let perm = Method::Permutation {
        n_perm: 200,
        seed: 3,
    };
    let is_mw = |f: &TwoSample, m| {
        let r = f.test(AUTO, Sidedness::TwoSided, m).unwrap();
        r.rank_method == Some(RankMethod::MannWhitney)
    };
    for (na, nb, h) in [(9, 9, MW), (9, 10, MW), (10, 9, MW), (10, 10, BM)] {
        let f = TwoSample::fit(&up(na, 0.0), &up(nb, 0.5)).unwrap();
        for s in SIDES {
            assert_eq!(f.test(AUTO, s, AN), f.test(h, s, AN), "{na}/{nb} {s:?}");
            assert_eq!(
                f.test(AUTO, s, perm),
                f.test(BM, s, perm),
                "{na}/{nb} {s:?}"
            );
        }
        assert_eq!(is_mw(&f, AN), h == MW, "{na}/{nb}");
        assert!(!is_mw(&f, perm), "{na}/{nb}");
        assert_eq!(f.ci(AUTO, 0.95), f.ci(h, 0.95), "{na}/{nb}");
        let default = EffectKind::Default;
        assert_eq!(f.effect_size(AUTO, default), f.effect_size(h, default));
    }
    // Separated either way: 2/C(24, 12).
    for (from_a, from_b) in [(0.0, 12.0), (12.0, 0.0)] {
        let f = TwoSample::fit(&up(12, from_a), &up(12, from_b)).unwrap();
        let r = f.test(AUTO, Sidedness::TwoSided, AN).unwrap();
        assert_eq!(r.p_value, 2.0 / 2_704_156.0);
        assert!(is_mw(&f, AN) && !is_mw(&f, perm));
        assert!(matches!(f.ci(AUTO, 0.95), Err(StatError::Unsupported(_))));
    }
    for n in [2, 10] {
        let f = TwoSample::fit(&vec![7.0; n], &vec![7.0; n]).unwrap();
        for m in [AN, perm] {
            assert!(is_mw(&f, m));
            assert!(
                SIDES
                    .iter()
                    .all(|&s| f.test(AUTO, s, m).unwrap().p_value == 1.0)
            );
        }
        assert!(matches!(f.ci(AUTO, 0.95), Err(StatError::Unsupported(_))));
    }
    // One shared value is not separation, and neither is a NaN.
    let f = TwoSample::fit(&up(12, 0.0), &up(12, 11.0)).unwrap();
    assert!(!is_mw(&f, AN));
    let mut a = up(12, 0.0);
    a[3] = f64::NAN;
    assert!(!is_mw(&TwoSample::fit(&a, &up(12, 12.0)).unwrap(), AN));
    let ks = f
        .test(TwoSampleH::KolmogorovSmirnov, Sidedness::TwoSided, AN)
        .unwrap();
    assert_eq!(ks.rank_method, None);
}

#[test]
fn two_sample_defaults() {
    assert_eq!(VarAssumption::default(), VarAssumption::Welch);
    assert_eq!(RankMethod::default(), RankMethod::Auto);
}

#[test]
fn brunner_munzel_all_tied() {
    let f = TwoSample::fit(&[2.0; 6], &[2.0; 6]).unwrap();
    let h = BM;
    for side in [Sidedness::Greater, Sidedness::Less, Sidedness::TwoSided] {
        let r = f.test(h, side, AN).unwrap();
        assert!(r.statistic.is_nan() && r.df.is_some_and(f64::is_nan) && r.p_value.is_nan());
    }
    let ci = f.ci(h, 0.95).unwrap();
    assert!(ci.lower.is_nan() && ci.upper.is_nan());
    assert_eq!(
        f.effect_size(h, EffectKind::ProbSuperiority).unwrap().value,
        0.5
    );
}

#[test]
fn brunner_munzel_nan_in_data_and_bad_level() {
    let f = TwoSample::fit(&[1.0, f64::NAN, 3.0], &[2.0, 4.0]).unwrap();
    let h = BM;
    let t = f.test(h, Sidedness::TwoSided, AN).unwrap();
    assert!(t.statistic.is_nan() && t.p_value.is_nan());
    assert!(f.ci(h, 1.5).is_err());
}

// Ranks come from the raw values: scaling for range must not tie tiny values.
#[test]
fn brunner_munzel_ranks_ignore_the_scale() {
    let f = TwoSample::fit(&[1e300, 2e300, 3e300], &[1e-300, 2e-300, 3e-300]).unwrap();
    let ps = f.effect_size(BM, EffectKind::Default).unwrap();
    assert_eq!(ps.value, 1.0);
}

#[derive(Deserialize)]
struct Ks2Row {
    a: Vec<f64>,
    b: Vec<f64>,
    side: String,
    d: f64,
    p: f64,
}

/// A row whose B is 0, 1, …, nb − 1.
#[derive(Deserialize)]
struct Ks2Grid {
    a: Vec<f64>,
    nb: u32,
    side: String,
    d: f64,
    p: f64,
}

/// A row of tied samples: the A and the B counts of the levels 0, 1, ….
#[derive(Deserialize)]
struct Ks2Tied {
    ca: Vec<usize>,
    cb: Vec<usize>,
    side: String,
    d: f64,
    p: f64,
    exact: bool,
}

/// A row of large samples without ties: `a = step_a·i`, `b = step_b·j + ½ + shift`.
#[derive(Deserialize)]
struct Ks2Large {
    m: u32,
    n: u32,
    step_a: f64,
    step_b: f64,
    shift: f64,
    side: String,
    d: f64,
    p: f64,
    exact: bool,
}

#[derive(Deserialize)]
struct Ks2Fixture {
    rows: Vec<Ks2Row>,
    grid: Vec<Ks2Grid>,
    tied: Vec<Ks2Tied>,
    large: Vec<Ks2Large>,
}

// The grid rows lie on both sides of the limits between the exact counts: products
// 1 000 000 to 1 000 040, a smaller sample of 2, 5, 20, 21 and 40, and
// nA·nB·N just below and above 6.25e10.
#[test]
fn ks2_matches_r() {
    let fx: Ks2Fixture = load("htest_ks2");
    assert_eq!((fx.rows.len(), fx.grid.len()), (30, 27));
    let grid = fx.grid.into_iter().map(|r| Ks2Row {
        a: r.a,
        b: (0..r.nb).map(f64::from).collect(),
        side: r.side,
        d: r.d,
        p: r.p,
    });
    for r in fx.rows.into_iter().chain(grid) {
        ks2_check(&r.a, &r.b, &r.side, (r.d, r.p), 1e-13);
    }
}

fn ks2_check(a: &[f64], b: &[f64], s: &str, (d, p): (f64, f64), rel: f64) {
    let label = format!("ks2 {}x{} {s}", a.len(), b.len());
    let f = TwoSample::fit(a, b).unwrap();
    let t = f.test(TwoSampleH::KolmogorovSmirnov, side(s), AN).unwrap();
    assert_eq!(t.statistic, d, "{label}"); // k/(m·n), rounded once
    assert!(t.df.is_none());
    assert_close(&label, t.p_value, p, Tol { rel, abs: 0.0 });
}

// R's exact p at sizes on both sides of the limit on the cost. The large-sample
// form past it is within 1% here.
#[test]
fn ks2_large_matches_r() {
    let fx: Ks2Fixture = load("htest_ks2");
    assert_eq!((fx.tied.len(), fx.large.len()), (19, 8));
    let values = |counts: &[usize]| -> Vec<f64> {
        let levels = counts.iter().enumerate();
        levels.flat_map(|(k, &c)| vec![k as f64; c]).collect()
    };
    let tol = |exact| if exact { 1e-13 } else { 0.01 };
    for r in fx.tied {
        let (a, b) = (values(&r.ca), values(&r.cb));
        ks2_check(&a, &b, &r.side, (r.d, r.p), tol(r.exact));
    }
    for r in fx.large {
        let a: Vec<f64> = (0..r.m).map(|i| r.step_a * f64::from(i)).collect();
        let b = (0..r.n).map(|j| r.step_b * f64::from(j) + 0.5 + r.shift);
        let b: Vec<f64> = b.collect();
        ks2_check(&a, &b, &r.side, (r.d, r.p), tol(r.exact));
    }
}

#[test]
fn ks2_errors() {
    let f = TwoSample::fit(&[1.0, 2.0, 3.0], &[2.5, 4.0]).unwrap();
    assert!(matches!(
        f.ci(TwoSampleH::KolmogorovSmirnov, 0.95),
        Err(StatError::Unsupported(_))
    ));
    for kind in [EffectKind::Default, EffectKind::ProbSuperiority] {
        assert!(matches!(
            f.effect_size(TwoSampleH::KolmogorovSmirnov, kind),
            Err(StatError::Unsupported(_))
        ));
    }
}

// Values compare raw: scaling for range must not tie values ~1e300 apart.
#[test]
fn ks2_compares_raw_values() {
    let f = TwoSample::fit(&[1e300, 2e300, 3e300], &[1e-300, 2e-300, 3e-300]).unwrap();
    let t = f
        .test(TwoSampleH::KolmogorovSmirnov, Sidedness::Less, AN)
        .unwrap();
    assert_eq!(t.statistic, 1.0);
    let f = TwoSample::fit(&[1.0, f64::NAN, 3.0], &[2.0, 4.0]).unwrap();
    let t = f
        .test(TwoSampleH::KolmogorovSmirnov, Sidedness::TwoSided, AN)
        .unwrap();
    assert!(t.statistic.is_nan() && t.p_value.is_nan());
}

#[derive(Deserialize)]
struct SkewRow {
    x: Vec<f64>,
    side: String,
    z: f64,
    p: f64,
    scipy_z: f64,
    scipy_p: f64,
    scipy_deviates: bool,
}

#[derive(Deserialize)]
struct SkewFixture {
    rows: Vec<SkewRow>,
}

#[test]
fn skewtest_matches_scipy() {
    let tol = || Tol {
        rel: 1e-13,
        abs: 0.0,
    };
    let fx: SkewFixture = load("htest_skew");
    assert_eq!(fx.rows.len(), 39);
    for r in &fx.rows {
        let label = format!("n={} {}", r.x.len(), r.side);
        let t = OneSample::fit(&r.x)
            .unwrap()
            .test(OneSampleH::Skewness, side(&r.side), AN)
            .unwrap();
        assert!(t.df.is_none());
        assert_close(&format!("{label} z"), t.statistic, r.z, tol());
        assert_close(&format!("{label} p"), t.p_value, r.p, tol());
        if !r.scipy_deviates {
            assert_close(&format!("{label} scipy z"), t.statistic, r.scipy_z, tol());
            assert_close(&format!("{label} scipy p"), t.p_value, r.scipy_p, tol());
        }
    }
}

#[test]
fn skewtest_symmetric_is_zero() {
    let x: Vec<f64> = (1..=8).map(f64::from).collect();
    let f = OneSample::fit(&x).unwrap();
    let t = f
        .test(OneSampleH::Skewness, Sidedness::TwoSided, AN)
        .unwrap();
    assert_eq!(t.statistic, 0.0);
    assert_eq!(t.p_value, 1.0);
}

#[test]
fn skewtest_needs_eight() {
    let f = OneSample::fit(&[1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]).unwrap();
    assert!(matches!(
        f.test(OneSampleH::Skewness, Sidedness::TwoSided, AN),
        Err(StatError::TooFewObservations { needed: 8, got: 7 })
    ));
}

#[test]
fn skewtest_errors() {
    assert!(matches!(OneSample::fit(&[]), Err(StatError::EmptyInput)));
    let f = OneSample::fit(&[1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 100.0]).unwrap();
    let h = OneSampleH::Skewness;
    let perm = Method::Permutation {
        n_perm: 99,
        seed: 1,
    };
    assert!(matches!(
        f.test(h, Sidedness::TwoSided, perm),
        Err(StatError::Unsupported(_))
    ));
}

#[test]
fn skewtest_propagates_nan() {
    let f = OneSample::fit(&[0.2, f64::NAN, 1.5]).unwrap();
    let t = f
        .test(OneSampleH::Skewness, Sidedness::TwoSided, AN)
        .unwrap();
    assert!(t.statistic.is_nan() && t.p_value.is_nan());
    // Omit: the cleaned data is the data without the NaN.
    let xs = [0.2, f64::NAN, 1.5];
    let a = OneSample::fit(&commonstats::nan::complete(&xs).unwrap()).unwrap();
    let b = OneSample::fit(&[0.2, 1.5]).unwrap();
    let h = OneSampleH::Skewness;
    let (ra, rb) = (
        a.test(h, Sidedness::TwoSided, AN),
        b.test(h, Sidedness::TwoSided, AN),
    );
    assert_eq!(ra, rb);
}

#[test]
fn skewtest_constant_infinite_and_extreme_scale() {
    let h = OneSampleH::Skewness;
    let nan = |x: &[f64]| {
        let t = OneSample::fit(x)
            .unwrap()
            .test(h, Sidedness::TwoSided, AN)
            .unwrap();
        t.statistic.is_nan() && t.p_value.is_nan()
    };
    assert!(nan(&[3.0; 10]));
    assert!(nan(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, f64::INFINITY]));
    // The statistic does not depend on the scale.
    let base = [1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 9.0, 20.0];
    let want = OneSample::fit(&base)
        .unwrap()
        .test(h, Sidedness::TwoSided, AN)
        .unwrap();
    for k in [1e300, 1e-300] {
        let x: Vec<f64> = base.iter().map(|v| v * k).collect();
        let t = OneSample::fit(&x)
            .unwrap()
            .test(h, Sidedness::TwoSided, AN)
            .unwrap();
        assert_close(
            "scaled z",
            t.statistic,
            want.statistic,
            Tol {
                rel: 1e-12,
                abs: 0.0,
            },
        );
    }
}

#[cfg(feature = "dist")]
#[derive(Deserialize)]
struct Ks1Row {
    n: usize,
    c: Option<f64>,
    side: String,
    d: f64,
    p: Option<f64>,
    scipy_p: f64,
    truth: bool,
    normal_x: Option<Vec<f64>>,
}

#[cfg(feature = "dist")]
#[derive(Deserialize)]
struct Ks1Fixture {
    rows: Vec<Ks1Row>,
}

/// The region of the two-sided p (or `smirnov` for one side) a row falls in
/// under `exact`, and the relative tolerance there: 1e-14 for the exact regions,
/// 1e-12 for the table of `Auto`, 0.2/n² for the approximation (`KsExact::Never` gives about 0.07/n² from n = 50). Rows
/// without mpmath truth (n = 1e5, w ≥ 0.5) are checked against SciPy, at
/// SciPy's own error (Pelz–Good and `2·smirnov`, up to 1.7e-7 at n = 1e5).
#[cfg(feature = "dist")]
fn ks1_region(
    n: usize,
    d: f64,
    side: &str,
    exact: commonstats::KsExact,
    truth: bool,
) -> (&'static str, f64) {
    use commonstats::KsExact;
    let (nf, w) = (n as f64, n as f64 * d * d);
    if side != "two_sided" {
        return ("smirnov", 1e-14);
    }
    if nf * d <= 1.0 || d >= 0.5 {
        return ("exact edge", 1e-14);
    }
    if w >= 6.0 {
        return ("2·smirnov", 1e-14);
    }
    if exact == KsExact::Auto && n >= 12 && w < 3.7 && truth {
        return ("table", 1e-12);
    }
    match (exact, truth) {
        (_, false) => ("scipy", 5e-7),
        (KsExact::Never, _) => ("approx", 0.2 / (nf * nf)),
        _ => ("exact", 1e-14),
    }
}

#[cfg(feature = "dist")]
#[test]
fn ks1_matches_mpmath() {
    use commonstats::KsExact;
    use commonstats::dist::{Normal, Uniform};
    use std::collections::BTreeMap;
    let fx: Ks1Fixture = load("htest_ks1");
    let (unif, norm) = (
        Uniform::new(0.0, 1.0).unwrap(),
        Normal::new(0.0, 1.0).unwrap(),
    );
    let mut worst: BTreeMap<(String, usize, &str, &str), f64> = BTreeMap::new();
    let mut bad = Vec::new();
    for r in &fx.rows {
        let x: Vec<f64> = match (&r.normal_x, r.c) {
            (Some(x), _) => x.clone(),
            (None, Some(c)) => (1..=r.n)
                .map(|i| c * (i as f64 - 0.5) / r.n as f64)
                .collect(),
            _ => panic!("row without data"),
        };
        let f = OneSample::fit(&x).unwrap();
        // Durbin's matrix at n = 1e5 and ⌈n·d⌉ near 200 takes seconds.
        let modes: &[KsExact] = if r.n <= 10_000 {
            &[KsExact::Auto, KsExact::Always, KsExact::Never]
        } else {
            &[KsExact::Auto, KsExact::Never]
        };
        for &exact in modes {
            let h = match &r.normal_x {
                Some(_) => OneSampleH::KolmogorovSmirnov { dist: &norm, exact },
                None => OneSampleH::KolmogorovSmirnov { dist: &unif, exact },
            };
            let t = f.test(h, side(&r.side), AN).unwrap();
            assert!(t.df.is_none());
            assert!(
                (t.statistic - r.d).abs() <= 1e-15 * r.d,
                "{} {} d",
                r.n,
                r.side
            );
            let want = if r.truth { r.p.unwrap() } else { r.scipy_p };
            let (region, tol) = ks1_region(r.n, r.d, &r.side, exact, r.truth);
            let err = if want == 0.0 {
                t.p_value
            } else {
                ((t.p_value - want) / want).abs()
            };
            let against = if r.truth { "mpmath" } else { "scipy" };
            let e = worst
                .entry((format!("{exact:?}"), r.n, region, against))
                .or_insert(0.0);
            *e = e.max(err);
            if err.is_nan() || err > tol {
                bad.push(format!(
                    "{exact:?} n={} c={:?} {} d={:e}: {:e} vs {:e} ({region}, truth {})",
                    r.n, r.c, r.side, r.d, t.p_value, want, r.truth
                ));
            }
        }
    }
    for ((exact, n, region, against), e) in &worst {
        println!("{exact:<6} n={n:>6} {region:<10} vs {against:<6} worst rel {e:.1e}");
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

// n = 1e5 at the 1e-3 and 1e-300 tails: finite, positive p, each test well
// under a second (one-sided and the Miller branch sum ≈ n binomial masses).
#[cfg(feature = "dist")]
#[test]
fn ks1_large_n_is_finite() {
    use commonstats::KsExact;
    use commonstats::dist::Uniform;
    let n = 100_000usize;
    let unif = Uniform::new(0.0, 1.0).unwrap();
    // n·d² = 3.45 and 345.4: P(D⁺ ≥ d) ≈ e^{−2n·d²} ≈ 1e-3 and 1e-300.
    for (w, lo, hi) in [(3.45, 1e-4, 1e-2), (345.4, 1e-302, 1e-298)] {
        let d: f64 = (w / n as f64).sqrt();
        let c = (1.0 - d) / (1.0 - 0.5 / n as f64);
        let x: Vec<f64> = (1..=n).map(|i| c * (i as f64 - 0.5) / n as f64).collect();
        let f = OneSample::fit(&x).unwrap();
        for s in [Sidedness::Greater, Sidedness::Less, Sidedness::TwoSided] {
            let t0 = std::time::Instant::now();
            let p = f
                .test(
                    OneSampleH::KolmogorovSmirnov {
                        dist: &unif,
                        exact: KsExact::Auto,
                    },
                    s,
                    AN,
                )
                .unwrap()
                .p_value;
            assert!(t0.elapsed().as_secs_f64() < 1.0, "{w} {s:?}");
            assert!(p.is_finite() && p > 0.0 && p <= 1.0, "{w} {s:?}: {p:e}");
            if s != Sidedness::Less {
                assert!(p > lo && p < hi, "{w} {s:?}: {p:e}");
            }
        }
    }
}

// `Always` refuses Durbin's matrix past k = ⌈n·d⌉ = 500 before building it;
// at n = 5e4, w = 5.03 gives k = 502. `Auto` and `Never` still answer.
#[cfg(feature = "dist")]
#[test]
fn ks1_always_caps_durbin_size() {
    use commonstats::KsExact;
    use commonstats::dist::Uniform;
    let (n, unif) = (50_000usize, Uniform::new(0.0, 1.0).unwrap());
    let d: f64 = (5.03 / n as f64).sqrt();
    let c = (1.0 - d) / (1.0 - 0.5 / n as f64);
    let x: Vec<f64> = (1..=n).map(|i| c * (i as f64 - 0.5) / n as f64).collect();
    let f = OneSample::fit(&x).unwrap();
    let t0 = std::time::Instant::now();
    let r = f.test(
        OneSampleH::KolmogorovSmirnov {
            dist: &unif,
            exact: KsExact::Always,
        },
        Sidedness::TwoSided,
        AN,
    );
    assert!(matches!(r, Err(StatError::TooLarge(_))), "{r:?}");
    assert!(t0.elapsed().as_secs_f64() < 1.0);
    for exact in [KsExact::Auto, KsExact::Never] {
        let p = f
            .test(
                OneSampleH::KolmogorovSmirnov { dist: &unif, exact },
                Sidedness::TwoSided,
                AN,
            )
            .unwrap()
            .p_value;
        assert!(p > 0.0 && p < 1e-3, "{exact:?}: {p:e}");
    }
    assert_eq!(KsExact::default(), KsExact::Auto);
}

#[cfg(feature = "dist")]
#[test]
fn ks1_nan_and_errors() {
    use commonstats::KsExact;
    use commonstats::dist::Normal;
    let norm = Normal::new(0.0, 1.0).unwrap();
    let h = OneSampleH::KolmogorovSmirnov {
        dist: &norm,
        exact: KsExact::Auto,
    };
    let t = OneSample::fit(&[0.1, f64::NAN])
        .unwrap()
        .test(h, Sidedness::TwoSided, AN)
        .unwrap();
    assert!(t.statistic.is_nan() && t.p_value.is_nan());
    // ±∞ is an ordinary value: F = 0 and 1.
    let t = OneSample::fit(&[f64::NEG_INFINITY, f64::INFINITY])
        .unwrap()
        .test(h, Sidedness::Greater, AN)
        .unwrap();
    assert_eq!(t.statistic, 0.5);
    let f = OneSample::fit(&[0.3]).unwrap();
    let perm = Method::Permutation {
        n_perm: 99,
        seed: 1,
    };
    assert!(matches!(
        f.test(h, Sidedness::TwoSided, perm),
        Err(StatError::Unsupported(_))
    ));
}

#[derive(Deserialize)]
struct FisherRow {
    table: [[f64; 2]; 2],
    side: String,
    p: f64,
    // null is +∞.
    or: Option<f64>,
    ci_lo: f64,
    ci_hi: Option<f64>,
}

#[derive(Deserialize)]
struct FisherFixture {
    rows: Vec<FisherRow>,
}

const FE: TableH = TableH::Independence {
    method: TableMethod::Exact,
};
const CHISQ: TableH = TableH::Independence {
    method: TableMethod::ChiSq,
};
const CORR: TableH = TableH::Independence {
    method: TableMethod::ChiSqCorr,
};

/// `got` against `want` at relative `rel`; 0 and +∞ exactly.
fn close_or_exact(label: &str, got: f64, want: f64, rel: f64) {
    if want == 0.0 || want.is_infinite() {
        assert_eq!(got, want, "{label}");
    } else {
        assert_close(label, got, want, Tol { rel, abs: 0.0 });
    }
}

/// p, statistic, odds ratio and CI of every fixture row whose total is
/// `small` (below 1e6) or not.
fn fisher_rows(small: bool) {
    let rows = load::<FisherFixture>("htest_fisher").rows;
    let rows: Vec<_> = rows
        .into_iter()
        .filter(|r| (r.table.iter().flatten().sum::<f64>() < 1e6) == small)
        .collect();
    assert!(!rows.is_empty());
    for r in rows {
        let t: [&[f64]; 2] = [&r.table[0], &r.table[1]];
        let f = Table::fit(&t).unwrap();
        let label = format!("{:?} {}", r.table, r.side);
        let res = f.test(FE, side(&r.side), AN).unwrap();
        assert_eq!(res.statistic, r.table[0][0], "{label}");
        assert!(res.df.is_none(), "{label}");
        close_or_exact(&format!("p {label}"), res.p_value, r.p, 1e-13);
        let or = f.effect_size(FE, EffectKind::Default).unwrap();
        assert_eq!(or.kind, EffectKind::OddsRatio);
        close_or_exact(
            &format!("or {label}"),
            or.value,
            r.or.unwrap_or(f64::INFINITY),
            1e-12,
        );
        let ci = f.ci(FE, 0.95).unwrap();
        close_or_exact(&format!("ci_lo {label}"), ci.lower, r.ci_lo, 1e-12);
        close_or_exact(
            &format!("ci_hi {label}"),
            ci.upper,
            r.ci_hi.unwrap_or(f64::INFINITY),
            1e-12,
        );
    }
}

#[test]
fn fisher_matches_r() {
    fisher_rows(true);
}

#[test]
fn fisher_degenerate_margin() {
    let f = Table::fit(&[&[0.0, 0.0], &[3.0, 4.0]]).unwrap();
    for s in [Sidedness::Less, Sidedness::Greater, Sidedness::TwoSided] {
        assert_eq!(f.test(FE, s, AN).unwrap().p_value, 1.0, "{s:?}");
    }
    assert_eq!(f.effect_size(FE, EffectKind::Default).unwrap().value, 0.0);
    let ci = f.ci(FE, 0.95).unwrap();
    assert_eq!((ci.lower, ci.upper), (0.0, f64::INFINITY));
    // The χ² test still needs two non-empty rows.
    assert!(matches!(
        f.test(CHISQ, Sidedness::TwoSided, AN),
        Err(StatError::DomainError(_))
    ));
}

#[test]
fn fisher_counts_of_a_million() {
    fisher_rows(false);
}

/// The two-sided p is below 1 − level exactly where the interval leaves out 1,
/// for each method.
#[test]
fn table_test_and_ci_agree() {
    for (rows, cols) in [([6, 6], 5), ([10, 20], 9), ([33, 400], 30), ([7, 90], 60)] {
        for a in 0..=rows[0].min(cols) {
            let t = [a, rows[0] - a, cols - a, rows[1] - (cols - a)].map(f64::from);
            let f = Table::fit(&[&t[..2], &t[2..]]).unwrap();
            for h in [FE, CHISQ, CORR] {
                let p = f.test(h, Sidedness::TwoSided, AN).unwrap().p_value;
                for level in [0.5, 0.9, 0.95, 0.99] {
                    let ci = f.ci(h, level).unwrap();
                    assert_eq!(
                        (ci.lower..=ci.upper).contains(&1.0),
                        p >= 1.0 - level,
                        "{t:?} {h:?} at {level}: p = {p}, {ci:?}"
                    );
                }
            }
        }
    }
}

/// Every table with the totals below against the sum of the products of binomials in `u128`, which holds them
/// exactly to a total of 120: each side's p, the two-sided one twice the smaller of the others, at most 1.
#[test]
fn fisher_p_is_the_exact_sum() {
    let mut c = vec![vec![0u128; 121]; 121];
    for n in 0..=120 {
        c[n][0] = 1;
        for k in 1..=n {
            c[n][k] = c[n - 1][k - 1] + c[n - 1][k];
        }
    }
    let check = |total: usize, step: usize| {
        for kk in (1..total).step_by(step) {
            for n in (1..total).step_by(step) {
                let (lo, hi) = ((n + kk).saturating_sub(total), n.min(kk));
                let w = |j: usize| c[kk][j] * c[total - kk][n - j];
                for x in lo..=hi {
                    let cells = [x, n - x, kk - x, total + x - n - kk].map(|v| v as f64);
                    let f = Table::fit(&[&cells[..2], &cells[2..]]).unwrap();
                    let less: u128 = (lo..=x).map(w).sum();
                    let greater: u128 = (x..=hi).map(w).sum();
                    for (s, sum) in [
                        (Sidedness::Less, less),
                        (Sidedness::Greater, greater),
                        (
                            Sidedness::TwoSided,
                            (2 * less.min(greater)).min(c[total][n]),
                        ),
                    ] {
                        let want = sum as f64 / c[total][n] as f64;
                        let got = f.test(FE, s, AN).unwrap().p_value;
                        close_or_exact(&format!("{cells:?} {s:?}"), got, want, 5e-15);
                    }
                }
            }
        }
    };
    for total in 2..=16 {
        check(total, 1);
    }
    for total in [60, 119, 120] {
        check(total, 11);
    }
}

/// CI ends where the noncentral peak sits at a support end, and the OR far
/// from the null's mode; truth from mpmath (exact binomials, 60 digits).
#[test]
fn fisher_peak_at_support_end() {
    let f = Table::fit(&[&[3.0, 507.0], &[1811.0, 2940.0]]).unwrap();
    let ci = f.ci(FE, 1.0 - 1e-12).unwrap();
    close_or_exact("lo", ci.lower, 4.593_434_736_966_930_5e-7, 1e-12);
    close_or_exact("hi", ci.upper, 0.126_082_458_987_974_02, 1e-12);
    let f = Table::fit(&[&[1e6, 1.0], &[1.0, 1e6]]).unwrap();
    let or = f.effect_size(FE, EffectKind::Default).unwrap().value;
    close_or_exact("or", or, 598_881_465_482.692_9, 1e-12);
}

/// OR and CI far from the null with a long noncentral walk; truth from
/// mpmath (exact pmf ratio, 40 digits).
#[test]
fn fisher_far_from_null_wide() {
    let f = Table::fit(&[&[1e8, 1e7], &[1e7, 1e8]]).unwrap();
    let or = f.effect_size(FE, EffectKind::Default).unwrap().value;
    close_or_exact("or", or, 99.999_995_500_000_1, 1e-14);
    let ci = f.ci(FE, 0.95).unwrap();
    close_or_exact("lo", ci.lower, 99.908_100_559_736_27, 1e-14);
    close_or_exact("hi", ci.upper, 100.091_983_501_099_48, 1e-14);
}

/// A p just above the smallest normal f64, its tail walk starting there;
/// truth from mpmath (exact pmf ratio, 50 digits).
#[test]
fn fisher_p_near_smallest_normal() {
    let f = Table::fit(&[
        &[5_626_405_475.0, 5_623_594_525.0],
        &[5_623_594_525.0, 5_626_405_475.0],
    ])
    .unwrap();
    let p = f.test(FE, Sidedness::Greater, AN).unwrap().p_value;
    close_or_exact("p", p, 1.000_464_036_632_400_4e-307, 1e-14);
}

#[derive(Deserialize)]
struct Table2Fixture {
    rows: Vec<Table2Row>,
}

#[derive(Deserialize)]
struct Table2Row {
    table: Vec<Vec<f64>>,
    corrected: bool,
    chi2: f64,
    two_sided: f64,
    less: f64,
    greater: f64,
    cis: Vec<[Option<f64>; 3]>,
}

/// The χ² methods of a 2×2 table: statistic, p of each side, sample odds ratio
/// and Cornfield's interval, against mpmath.
#[test]
fn chi2_methods_of_a_2x2_table_match_mpmath() {
    let rows = load::<Table2Fixture>("htest_table2").rows;
    assert_eq!(rows.len(), 20);
    for r in rows {
        let f = Table::fit(&[&r.table[0], &r.table[1]]).unwrap();
        let h = if r.corrected { CORR } else { CHISQ };
        let label = format!("{:?} {h:?}", r.table);
        for (s, want) in [
            (Sidedness::TwoSided, r.two_sided),
            (Sidedness::Less, r.less),
            (Sidedness::Greater, r.greater),
        ] {
            let got = f.test(h, s, AN).unwrap();
            close_or_exact(&format!("χ² {label}"), got.statistic, r.chi2, 1e-14);
            assert_eq!((got.df, got.side), (Some(1.0), s), "{label}");
            // An error of 1e-14 in χ² moves p by up to about χ²/2 times that.
            let rel = 1e-14 * r.chi2.max(1.0);
            close_or_exact(&format!("p {label} {s:?}"), got.p_value, want, rel);
        }
        let [a, b, c, d] = [r.table[0][0], r.table[0][1], r.table[1][0], r.table[1][1]];
        let or = f.effect_size(h, EffectKind::Default).unwrap();
        assert_eq!(or.kind, EffectKind::OddsRatio);
        close_or_exact(&format!("or {label}"), or.value, a / b * (d / c), 1e-15);
        for ci in r.cis {
            let level = ci[0].unwrap();
            let got = f.ci(h, level).unwrap();
            let label = format!("{label} at {level}");
            let want = |v: Option<f64>| v.unwrap_or(f64::INFINITY);
            close_or_exact(&format!("lower {label}"), got.lower, want(ci[1]), 1e-14);
            close_or_exact(&format!("upper {label}"), got.upper, want(ci[2]), 1e-14);
        }
    }
}

/// `Auto` is `Exact` for a 2×2 table and `ChiSq` for a larger one, also one
/// that has only two non-empty rows; under a permutation it is `ChiSq`.
#[test]
fn table_auto_goes_by_the_shape() {
    let auto = TableH::Independence {
        method: TableMethod::default(),
    };
    let small = Table::fit(&[&[8.0, 2.0], &[1.0, 5.0]]).unwrap();
    let large = Table::fit(&[&[8.0, 2.0], &[1.0, 5.0], &[0.0, 0.0]]).unwrap();
    let two = Sidedness::TwoSided;
    let perm = Method::Permutation {
        n_perm: 99,
        seed: 1,
    };
    assert_eq!(small.test(auto, two, AN), small.test(FE, two, AN));
    assert_eq!(small.ci(auto, 0.95), small.ci(FE, 0.95));
    assert_eq!(large.test(auto, two, AN), large.test(CHISQ, two, AN));
    for f in [&small, &large] {
        assert_eq!(f.test(auto, two, perm), f.test(CHISQ, two, perm));
    }
    let v = |f: &Table, h| f.effect_size(h, EffectKind::CramersV).unwrap().value;
    let want = v(&small, CHISQ);
    assert!([v(&small, FE), v(&small, CORR), v(&large, auto)] == [want; 3]);
    // Beyond 2×2 there is no odds ratio.
    let side = large.test(auto, Sidedness::Less, AN).map(drop);
    let ci = large.ci(auto, 0.95).map(drop);
    let or = large.effect_size(auto, EffectKind::OddsRatio).map(drop);
    for r in [side, ci, or] {
        assert!(matches!(r, Err(StatError::Unsupported(_))), "{r:?}");
    }
}

/// `a − E[a]` is −0.109 and rounds to 0 in f64.
#[test]
fn table_direction_at_large_counts() {
    let t = [
        [2560211010417019.0, 108611526424.0],
        [1063722021068251.0, 45126152465.0],
    ];
    let f = Table::fit(&[&t[0], &t[1]]).unwrap();
    let p = f.test(CHISQ, Sidedness::Greater, AN).unwrap().p_value;
    assert!((p - 0.500000243486).abs() < 1e-12, "{p}");
}

/// Ends at levels where t = z² leaves the normal range, or both ends round to
/// the sample odds ratio.
#[test]
fn table_interval_at_tiny_levels() {
    let ci = |t: [f64; 4], level| {
        let ci = Table::fit(&[&t[..2], &t[2..]]).unwrap().ci(CHISQ, level);
        let ci = ci.unwrap();
        assert!(ci.lower <= ci.upper, "{t:?} at {level}: {ci:?}");
        ci
    };
    // z = √(π/2)·level; the end is a·d/((b + c)·z²).
    let two_50 = f64::from(1u32 << 25).powi(2);
    let got = ci([1.0, 0.0, two_50, 1.0], 1e-155).lower;
    let want = 1.0 / two_50 / core::f64::consts::FRAC_PI_2 / 1e-155 / 1e-155;
    assert_close(
        "tiny",
        got,
        want,
        Tol {
            rel: 1e-14,
            abs: 0.0,
        },
    );
    for a in 1..=8 {
        for b in 1..=8 {
            for c in 1..=8 {
                for d in 1..=8 {
                    ci([a, b, c, d].map(f64::from), 1e-300);
                }
            }
        }
    }
}

#[test]
fn fisher_errors() {
    let wide = Table::fit(&[&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]]).unwrap();
    let frac = Table::fit(&[&[2.5, 1.0], &[3.0, 4.0]]).unwrap();
    // Null sd 1.6e7, above the cap of 1e7.
    let wide_sd = Table::fit(&[&[1e15, 1e15], &[1e15, 1e15]]).unwrap();
    assert!(matches!(
        wide_sd.test(FE, Sidedness::TwoSided, AN),
        Err(StatError::TooLarge(_))
    ));
    assert!(matches!(wide_sd.ci(FE, 0.95), Err(StatError::TooLarge(_))));
    assert!(matches!(
        wide_sd.effect_size(FE, EffectKind::Default),
        Err(StatError::TooLarge(_))
    ));
    for f in [&wide, &frac] {
        assert!(matches!(
            f.test(FE, Sidedness::TwoSided, AN),
            Err(StatError::DomainError(_))
        ));
        assert!(matches!(f.ci(FE, 0.95), Err(StatError::DomainError(_))));
        assert!(matches!(
            f.effect_size(FE, EffectKind::Default),
            Err(StatError::DomainError(_))
        ));
    }
    let f = Table::fit(&[&[3.0, 1.0], &[1.0, 3.0]]).unwrap();
    let perm = Method::Permutation {
        n_perm: 100,
        seed: 1,
    };
    assert!(matches!(
        f.test(FE, Sidedness::TwoSided, perm),
        Err(StatError::Unsupported(_))
    ));
    assert!(matches!(
        f.effect_size(FE, EffectKind::CohenW),
        Err(StatError::Unsupported(_))
    ));
    assert!(matches!(
        f.ci(FE, 1.0),
        Err(StatError::ProbabilityOutOfRange(_))
    ));
}

const SIDES: [Sidedness; 3] = [Sidedness::Less, Sidedness::Greater, Sidedness::TwoSided];
const RANK_TESTS: [TwoSampleH; 3] = [MW, BM, TwoSampleH::KolmogorovSmirnov];

#[test]
fn rank_tests_rank_infinity_as_largest() {
    let b = [0.5, 2.5, 3.5, 6.0, 7.5];
    let inf = TwoSample::fit(&[1.0, 2.0, 4.0, 5.0, f64::INFINITY], &b).unwrap();
    let big = TwoSample::fit(&[1.0, 2.0, 4.0, 5.0, 1e300], &b).unwrap();
    for h in RANK_TESTS {
        for s in SIDES {
            let (x, y) = (inf.test(h, s, AN).unwrap(), big.test(h, s, AN).unwrap());
            assert!(
                x.statistic.is_finite() && x.p_value.is_finite(),
                "{h:?} {s:?}"
            );
            assert_eq!(
                (x.statistic, x.p_value),
                (y.statistic, y.p_value),
                "{h:?} {s:?}"
            );
        }
    }
}

#[cfg(feature = "dist")]
#[test]
fn ks1_with_infinity() {
    use commonstats::KsExact;
    use commonstats::dist::Normal;
    let norm = Normal::new(0.0, 1.0).unwrap();
    let h = OneSampleH::KolmogorovSmirnov {
        dist: &norm,
        exact: KsExact::Auto,
    };
    let xs = [-1.0, 0.3, 0.8, 1.4];
    let (mut inf, mut big) = (xs.to_vec(), xs.to_vec());
    inf.push(f64::INFINITY);
    big.push(1e300);
    let (fi, fb) = (OneSample::fit(&inf).unwrap(), OneSample::fit(&big).unwrap());
    for s in SIDES {
        let r = fi.test(h, s, AN).unwrap();
        assert!(r.statistic.is_finite() && r.p_value.is_finite());
        let q = fb.test(h, s, AN).unwrap();
        assert_eq!((r.statistic, r.p_value), (q.statistic, q.p_value), "{s:?}");
    }
}

#[test]
fn skewtest_with_infinity() {
    let xs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, f64::INFINITY];
    let f = OneSample::fit(&xs).unwrap();
    let t = f
        .test(OneSampleH::Skewness, Sidedness::TwoSided, AN)
        .unwrap();
    assert!(t.statistic.is_nan() && t.p_value.is_nan());
    let mut ys = xs;
    ys[0] = f64::NEG_INFINITY;
    let t = OneSample::fit(&ys)
        .unwrap()
        .test(OneSampleH::Skewness, Sidedness::Less, AN)
        .unwrap();
    assert!(t.statistic.is_nan() && t.p_value.is_nan());
}

#[test]
fn skewtest_paired_is_that_of_the_differences() {
    let a = [1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 9.0, 20.0];
    let b = [0.5, 0.25, 1.0, 2.0, 1.5, 4.0, 3.0, 2.0];
    let d: Vec<f64> = a.iter().zip(&b).map(|(a, b)| a - b).collect();
    // `fit` scales the values for the t-test at the last two factors.
    for k in [1.0, 2f64.powi(-700), 2f64.powi(600)] {
        let by = |v: &[f64]| v.iter().map(|x| x * k).collect::<Vec<f64>>();
        let pairs = OneSample::fit_paired(&by(&a), &by(&b)).unwrap();
        let one = OneSample::fit(&by(&d)).unwrap();
        for s in SIDES {
            let h = OneSampleH::Skewness;
            assert_eq!(pairs.test(h, s, AN), one.test(h, s, AN), "{k:e} {s:?}");
        }
    }
}

#[cfg(feature = "dist")]
#[test]
fn ks1_reads_the_values_as_given() {
    use commonstats::dist::Normal;
    let unit = Normal::new(0.0, 1.0).unwrap();
    fn h(dist: &commonstats::dist::Normal) -> OneSampleH<'_> {
        let exact = commonstats::KsExact::Auto;
        OneSampleH::KolmogorovSmirnov { dist, exact }
    }
    let ks = |f: &OneSample, d: &Normal, s| {
        let r = f.test(h(d), s, AN).unwrap();
        (r.statistic, r.p_value)
    };
    let x = [-1.0, 0.25, 0.5, 1.5];
    for k in [2f64.powi(-700), 2f64.powi(600)] {
        let by = x.map(|v| v * k);
        let wide = Normal::new(0.0, k).unwrap();
        for s in SIDES {
            let want = ks(&OneSample::fit(&x).unwrap(), &unit, s);
            assert_eq!(ks(&OneSample::fit(&by).unwrap(), &wide, s), want);
            let pairs = OneSample::fit_paired(&by, &[0.0; 4]).unwrap();
            assert_eq!(ks(&pairs, &wide, s), want);
        }
    }
    // 1e308 − (−1e308) is beyond f64 and counts as +∞.
    let pairs = OneSample::fit_paired(&[1e308, 0.5, 1.0], &[-1e308, 0.0, 2.0]).unwrap();
    let one = OneSample::fit(&[f64::INFINITY, 0.5, -1.0]).unwrap();
    for s in SIDES {
        let r = ks(&pairs, &unit, s);
        assert!(r.0.is_finite() && r.1.is_finite());
        assert_eq!(r, ks(&one, &unit, s));
    }
    // ∞ − ∞
    let inf = f64::INFINITY;
    let r = ks(
        &OneSample::fit_paired(&[inf, 0.5], &[inf, 0.0]).unwrap(),
        &unit,
        Sidedness::Less,
    );
    assert!(r.0.is_nan() && r.1.is_nan());
}

#[cfg(feature = "dist")]
#[test]
fn shape_tests_have_only_a_test() {
    use commonstats::KsExact;
    use commonstats::dist::Uniform;
    let unif = Uniform::new(0.0, 1.0).unwrap();
    let f = OneSample::fit(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.9]).unwrap();
    let ks = OneSampleH::KolmogorovSmirnov {
        dist: &unif,
        exact: KsExact::Auto,
    };
    let perm = Method::Permutation {
        n_perm: 99,
        seed: 1,
    };
    for h in [OneSampleH::Skewness, ks] {
        assert!(
            matches!(f.ci(h, 2.0), Err(StatError::Unsupported(_))),
            "{h:?}"
        );
        for kind in [
            EffectKind::Default,
            EffectKind::CohenD,
            EffectKind::RankBiserial,
        ] {
            assert!(
                matches!(f.effect_size(h, kind), Err(StatError::Unsupported(_))),
                "{h:?}"
            );
        }
        let r = f.test(h, Sidedness::TwoSided, perm);
        assert!(matches!(r, Err(StatError::Unsupported(_))), "{h:?}");
    }
    assert_eq!(
        format!("{ks:?}"),
        "KolmogorovSmirnov { dist: .., exact: Auto }"
    );
    assert_eq!(
        format!("{:?}", OneSampleH::Mean { mu0: 0.5 }),
        "Mean { mu0: 0.5 }"
    );
    assert_eq!(
        format!("{:?}", OneSampleH::SignedRank { mu0: 0.5 }),
        "SignedRank { mu0: 0.5 }"
    );
    assert_eq!(format!("{:?}", OneSampleH::Skewness), "Skewness");
}

#[test]
fn rank_tests_propagate_nan() {
    let clean_a = [1.0, 2.0, 4.0, 5.0];
    let b = [0.5, 2.5, 3.5, 6.0];
    let nan_a = [1.0, f64::NAN, 4.0, 5.0];
    let nan_b = [0.5, 2.5, f64::NAN, 6.0];
    let perm = Method::Permutation {
        n_perm: 200,
        seed: 7,
    };
    for (a, b) in [(&nan_a[..], &b[..]), (&clean_a[..], &nan_b[..])] {
        let f = TwoSample::fit(a, b).unwrap();
        for h in RANK_TESTS {
            for s in SIDES {
                for m in [AN, perm] {
                    let t = f.test(h, s, m).unwrap();
                    assert!(
                        t.statistic.is_nan() && t.p_value.is_nan(),
                        "{h:?} {s:?} {m:?}"
                    );
                    assert_eq!(t.perm.is_some(), m == perm, "{h:?} {s:?} {m:?}");
                    if let Some(info) = t.perm {
                        assert_eq!(info.n_draws, 200);
                        assert!(info.null.len() == 200 && info.null.iter().all(|x| x.is_nan()));
                    }
                }
            }
        }
        for h in [MW, BM] {
            for kind in [EffectKind::ProbSuperiority, EffectKind::RankBiserial] {
                let e = f.effect_size(h, kind).unwrap().value;
                assert!(e.is_nan(), "{h:?} {kind:?} {e}");
            }
            assert!(matches!(
                f.effect_size(h, EffectKind::CohenD),
                Err(StatError::Unsupported(_))
            ));
        }
        let c = f.ci(BM, 0.95).unwrap();
        assert!(c.lower.is_nan() && c.upper.is_nan());
        // Omit: the cleaned samples give the result of the data without the NaN.
        let (ca, cb) = (
            commonstats::nan::complete(a).unwrap(),
            commonstats::nan::complete(b).unwrap(),
        );
        let g = TwoSample::fit(&ca, &cb).unwrap();
        for h in RANK_TESTS {
            let t = g.test(h, Sidedness::TwoSided, AN).unwrap();
            assert!(t.statistic.is_finite() && t.p_value.is_finite(), "{h:?}");
        }
        let c = g.ci(BM, 0.95).unwrap();
        assert!(c.lower.is_finite() && c.upper.is_finite());
    }
}

/// Large tables far from the null, where saddle exponents carry errors above
/// the step between neighbours: OR and CI stay finite, near the sample odds
/// ratio, and the column swap inverts them.
#[test]
fn fisher_far_from_null_huge() {
    let fit = |t: [[f64; 2]; 2]| Table::fit(&[&t[0], &t[1]]).unwrap();
    let or = |t: [[f64; 2]; 2]| fit(t).effect_size(FE, EffectKind::Default).unwrap().value;
    let (a, a_swap) = ([[1e12, 4e11], [4e11, 1e12]], [[4e11, 1e12], [1e12, 4e11]]);
    assert!((or(a) / 6.25 - 1.0).abs() < 1e-6, "{}", or(a));
    assert!((or(a) * or(a_swap) - 1.0).abs() < 1e-14);
    let (ci, ci_swap) = (
        fit(a).ci(FE, 0.95).unwrap(),
        fit(a_swap).ci(FE, 0.95).unwrap(),
    );
    assert!(
        6.2 < ci.lower && ci.lower < 6.25 && 6.25 < ci.upper && ci.upper < 6.3,
        "{ci:?}"
    );
    assert!((ci.lower * ci_swap.upper - 1.0).abs() < 1e-14);
    assert!((ci.upper * ci_swap.lower - 1.0).abs() < 1e-14);
}

/// 70,000 values in each sample: nA(nA + 1) and nA·nB pass 2³², the range of
/// `usize` on wasm32. A holds the even and B the odd numbers below 140,000, so
/// U = n(n − 1)/2. The p is the contour integral of the generating function in
/// mpmath at 45 digits.
#[test]
fn rank_tests_above_2_pow_32_pairs() {
    let n = 70_000u32;
    let a: Vec<f64> = (0..n).map(|i| f64::from(2 * i)).collect();
    let b: Vec<f64> = a.iter().map(|x| x + 1.0).collect();
    let f = TwoSample::fit(&a, &b).unwrap();
    let u = 2_449_965_000.0;
    let r = f.test(MW, Sidedness::TwoSided, AN).unwrap();
    assert_eq!(r.statistic, u);
    assert!(
        (r.p_value - 0.996_306_603_198_261).abs() < 1e-12,
        "{}",
        r.p_value
    );
    for h in [MW, BM] {
        let e = |kind| f.effect_size(h, kind).unwrap().value;
        assert_eq!(e(EffectKind::ProbSuperiority), u / 4.9e9);
        assert_eq!(e(EffectKind::RankBiserial), -1.0 / 70_000.0);
    }
    // Draw 0 is the observed U − nA·nB/2.
    let one = Method::Permutation { n_perm: 1, seed: 1 };
    let r = f.test(MW, Sidedness::Greater, one).unwrap();
    assert_eq!(r.perm.unwrap().null, [-35_000.0]);
    let r = f
        .test(TwoSampleH::KolmogorovSmirnov, Sidedness::TwoSided, AN)
        .unwrap();
    assert_eq!(r.statistic, 1.0 / 70_000.0);
}
