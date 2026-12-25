//! Rank tests against exact counts and mpmath truth, cross-checked with R and
//! scipy at generation (`scripts/gen_oracle.py htest_rank`): the Mann–Whitney
//! U, its exact p-values with and without ties, the rank effect sizes, D'Agostino's
//! skewness test, Fisher's exact test and its odds ratio, and the error
//! contract.
use commonstats::error::StatError;
use commonstats::{EffectKind, Gof, GofH, Method, Sidedness, Table, TableH, TwoSample, TwoSampleH};
use serde::Deserialize;

mod common;
use common::{Tol, assert_close, load, side};

const AN: Method = Method::Analytic;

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
    // The p is null where every value is tied.
    p: Option<f64>,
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
        let t = f.test(TwoSampleH::RankSum, side(&r.side), AN).unwrap();
        let label = format!("{}x{} {}", r.a.len(), r.b.len(), r.side);
        assert_eq!(t.statistic, r.u, "{label}"); // U is a half-integer, exact
        assert!(t.df.is_none());
        match r.p {
            Some(p) => assert_close(
                &format!("ranksum p {label}"),
                t.p_value,
                p,
                Tol {
                    rel: 1e-13,
                    abs: 0.0,
                },
            ),
            None => assert!(t.p_value.is_nan(), "{label}"),
        }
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
        let ps = f
            .effect_size(TwoSampleH::RankSum, EffectKind::Default)
            .unwrap();
        assert_eq!(ps.kind, EffectKind::ProbSuperiority);
        assert_close("ps", ps.value, e.ps, tol());
        let rb = f
            .effect_size(TwoSampleH::RankSum, EffectKind::RankBiserial)
            .unwrap();
        assert_close("rb", rb.value, e.rb, tol());
    }
}

#[test]
fn rank_sum_separated_exact_tail() {
    let a: Vec<f64> = (50..99).map(f64::from).collect();
    let b: Vec<f64> = (1..50).map(f64::from).collect();
    let f = TwoSample::fit(&a, &b).unwrap();
    let p = f
        .test(TwoSampleH::RankSum, Sidedness::TwoSided, AN)
        .unwrap()
        .p_value;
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

#[test]
fn rank_sum_all_tied() {
    let x = [1.0; 8];
    let f = TwoSample::fit(&x, &x).unwrap();
    for s in [Sidedness::Less, Sidedness::Greater, Sidedness::TwoSided] {
        let t = f.test(TwoSampleH::RankSum, s, AN).unwrap();
        assert_eq!(t.statistic, 32.0);
        assert!(t.p_value.is_nan(), "{s:?}");
    }
}

#[test]
fn rank_sum_nan_in_data() {
    let f = TwoSample::fit(&[1.0, f64::NAN, 3.0], &[2.0, 4.0]).unwrap();
    let t = f
        .test(TwoSampleH::RankSum, Sidedness::TwoSided, AN)
        .unwrap();
    assert!(t.statistic.is_nan() && t.p_value.is_nan());
}

#[test]
fn rank_sum_errors() {
    let f = TwoSample::fit(&[1.0, 2.0, 3.0], &[2.5, 4.0]).unwrap();
    assert!(matches!(
        f.ci(TwoSampleH::RankSum, 0.95),
        Err(StatError::DomainError(_))
    ));
    assert!(matches!(
        f.effect_size(TwoSampleH::RankSum, EffectKind::CohenD),
        Err(StatError::DomainError(_))
    ));
}

// Ranks come from the raw values: scaling for range must not tie tiny values.
#[test]
fn rank_sum_ranks_ignore_the_scale() {
    let f = TwoSample::fit(&[1e300, 1e300, 2e-300], &[1e-300, 5e299]).unwrap();
    let t = f
        .test(TwoSampleH::RankSum, Sidedness::TwoSided, AN)
        .unwrap();
    assert_eq!(t.statistic, 5.0);
    let f = TwoSample::fit(&[1e300, 2e300, 3e300], &[1e-300, 2e-300, 3e-300]).unwrap();
    let t = f
        .test(TwoSampleH::RankSum, Sidedness::TwoSided, AN)
        .unwrap();
    assert_close(
        "p",
        t.p_value,
        0.1,
        Tol {
            rel: 1e-14,
            abs: 0.0,
        },
    );
    let ps = f
        .effect_size(TwoSampleH::RankSum, EffectKind::Default)
        .unwrap();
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
        let h = TwoSampleH::BrunnerMunzel;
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
    let f = TwoSample::fit(&[6., 7., 8., 9., 10.], &[1., 2., 3., 4., 5.]).unwrap();
    let h = TwoSampleH::BrunnerMunzel;
    for side in [Sidedness::Greater, Sidedness::Less, Sidedness::TwoSided] {
        let r = f.test(h, side, Method::Analytic).unwrap();
        assert!(r.statistic.is_nan() && r.df.is_some_and(f64::is_nan) && r.p_value.is_nan());
    }
    let ci = f.ci(h, 0.95).unwrap();
    assert!(ci.lower.is_nan() && ci.upper.is_nan());
    assert_eq!(
        f.effect_size(h, EffectKind::ProbSuperiority).unwrap().value,
        1.0
    );
}

#[test]
fn brunner_munzel_all_tied() {
    let f = TwoSample::fit(&[2.0; 6], &[2.0; 6]).unwrap();
    let h = TwoSampleH::BrunnerMunzel;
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
    let h = TwoSampleH::BrunnerMunzel;
    let t = f.test(h, Sidedness::TwoSided, AN).unwrap();
    assert!(t.statistic.is_nan() && t.p_value.is_nan());
    assert!(f.ci(h, 1.5).is_err());
}

// Ranks come from the raw values: scaling for range must not tie tiny values.
#[test]
fn brunner_munzel_ranks_ignore_the_scale() {
    let f = TwoSample::fit(&[1e300, 2e300, 3e300], &[1e-300, 2e-300, 3e-300]).unwrap();
    let ps = f
        .effect_size(TwoSampleH::BrunnerMunzel, EffectKind::Default)
        .unwrap();
    assert_eq!(ps.value, 1.0);
}

#[test]
fn brunner_munzel_perm_degenerate_draws() {
    // a = [1, 1, 2], b = [1, 2, 2]: the splits {1, 1, 1} and {2, 2, 2} are separated, so those draws fail.
    let fx: serde_json::Value = load("htest_perm");
    let mut n = 0;
    for c in fx["cases"].as_array().unwrap() {
        if c["test"] != "bm" || c["n_perm"] != 20 {
            continue;
        }
        n += 1;
        let (a, b): (Vec<f64>, Vec<f64>) = (
            serde_json::from_value(c["a"].clone()).unwrap(),
            serde_json::from_value(c["b"].clone()).unwrap(),
        );
        let f = TwoSample::fit(&a, &b).unwrap();
        let m = Method::Permutation {
            n_perm: 20,
            seed: 3,
        };
        let r = f
            .test(
                TwoSampleH::BrunnerMunzel,
                side(c["side"].as_str().unwrap()),
                m,
            )
            .unwrap();
        let info = r.perm.unwrap();
        assert!(info.failed > 0);
        assert_eq!(info.failed, c["failed"].as_u64().unwrap());
        assert_eq!(r.p_value, c["expected"].as_f64().unwrap());
    }
    assert_eq!(n, 3);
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
    let t = f.test(TwoSampleH::Ks, side(s), AN).unwrap();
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
        f.ci(TwoSampleH::Ks, 0.95),
        Err(StatError::DomainError(_))
    ));
    for kind in [EffectKind::Default, EffectKind::ProbSuperiority] {
        assert!(matches!(
            f.effect_size(TwoSampleH::Ks, kind),
            Err(StatError::DomainError(_))
        ));
    }
}

// Values compare raw: scaling for range must not tie values ~1e300 apart.
#[test]
fn ks2_compares_raw_values() {
    let f = TwoSample::fit(&[1e300, 2e300, 3e300], &[1e-300, 2e-300, 3e-300]).unwrap();
    let t = f.test(TwoSampleH::Ks, Sidedness::Less, AN).unwrap();
    assert_eq!(t.statistic, 1.0);
    let f = TwoSample::fit(&[1.0, f64::NAN, 3.0], &[2.0, 4.0]).unwrap();
    let t = f.test(TwoSampleH::Ks, Sidedness::TwoSided, AN).unwrap();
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
        let t = Gof::fit(&r.x)
            .unwrap()
            .test(GofH::Skewness, side(&r.side), AN)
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
    let f = Gof::fit(&x).unwrap();
    let t = f.test(GofH::Skewness, Sidedness::TwoSided, AN).unwrap();
    assert_eq!(t.statistic, 0.0);
    assert_eq!(t.p_value, 1.0);
}

#[test]
fn skewtest_needs_eight() {
    let f = Gof::fit(&[1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]).unwrap();
    assert!(matches!(
        f.test(GofH::Skewness, Sidedness::TwoSided, AN),
        Err(StatError::TooFewObservations { needed: 8, got: 7 })
    ));
}

#[test]
fn gof_errors() {
    assert!(matches!(Gof::fit(&[]), Err(StatError::EmptyInput)));
    let f = Gof::fit(&[1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 100.0]).unwrap();
    let h = GofH::Skewness;
    let perm = Method::Permutation {
        n_perm: 99,
        seed: 1,
    };
    assert!(matches!(
        f.test(h, Sidedness::TwoSided, perm),
        Err(StatError::DomainError(_))
    ));
}

#[test]
fn gof_propagates_nan() {
    let f = Gof::fit(&[0.2, f64::NAN, 1.5]).unwrap();
    let t = f.test(GofH::Skewness, Sidedness::TwoSided, AN).unwrap();
    assert!(t.statistic.is_nan() && t.p_value.is_nan());
    // Omit: the cleaned data is the data without the NaN.
    let xs = [0.2, f64::NAN, 1.5];
    let a = Gof::fit(&commonstats::nan::complete(&xs).unwrap()).unwrap();
    let b = Gof::fit(&[0.2, 1.5]).unwrap();
    let h = GofH::Skewness;
    let (ra, rb) = (
        a.test(h, Sidedness::TwoSided, AN),
        b.test(h, Sidedness::TwoSided, AN),
    );
    assert_eq!(ra, rb);
}

#[test]
fn skewtest_constant_infinite_and_extreme_scale() {
    let h = GofH::Skewness;
    let nan = |x: &[f64]| {
        let t = Gof::fit(x)
            .unwrap()
            .test(h, Sidedness::TwoSided, AN)
            .unwrap();
        t.statistic.is_nan() && t.p_value.is_nan()
    };
    assert!(nan(&[3.0; 10]));
    assert!(nan(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, f64::INFINITY]));
    // The statistic does not depend on the scale.
    let base = [1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 9.0, 20.0];
    let want = Gof::fit(&base)
        .unwrap()
        .test(h, Sidedness::TwoSided, AN)
        .unwrap();
    for k in [1e300, 1e-300] {
        let x: Vec<f64> = base.iter().map(|v| v * k).collect();
        let t = Gof::fit(&x)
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
/// 0.2/n² for the approximation (`KsExact::Never` gives about 0.07/n² from n = 50). Rows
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
    let durbin = match exact {
        KsExact::Always => true,
        KsExact::Never => false,
        _ => (nf * d).ceil() <= 100.0,
    };
    match (durbin, truth) {
        (true, _) => ("durbin", 1e-14),
        (false, true) => ("approx", 0.2 / (nf * nf)),
        (false, false) => ("approx", 5e-7),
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
        let f = Gof::fit(&x).unwrap();
        // Durbin's matrix at n = 1e5 and ⌈n·d⌉ near 200 takes seconds.
        let modes: &[KsExact] = if r.n <= 10_000 {
            &[KsExact::Auto, KsExact::Always, KsExact::Never]
        } else {
            &[KsExact::Auto, KsExact::Never]
        };
        for &exact in modes {
            let h = match &r.normal_x {
                Some(_) => GofH::Ks { dist: &norm, exact },
                None => GofH::Ks { dist: &unif, exact },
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
        let f = Gof::fit(&x).unwrap();
        for s in [Sidedness::Greater, Sidedness::Less, Sidedness::TwoSided] {
            let t0 = std::time::Instant::now();
            let p = f
                .test(
                    GofH::Ks {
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

// `Auto` takes Durbin's matrix (`Always`) up to ⌈n·d⌉ = 100 and the
// approximation (`Never`) above; at n = 3000, n·d = 77.5 and 109.5.
#[cfg(feature = "dist")]
#[test]
fn ks1_auto_switches_at_k_100() {
    use commonstats::KsExact;
    use commonstats::dist::Uniform;
    let (n, unif) = (3000usize, Uniform::new(0.0, 1.0).unwrap());
    for (w, exact) in [(2.0, true), (4.0, false)] {
        let d: f64 = (w / n as f64).sqrt();
        let c = (1.0 - d) / (1.0 - 0.5 / n as f64);
        let x: Vec<f64> = (1..=n).map(|i| c * (i as f64 - 0.5) / n as f64).collect();
        let f = Gof::fit(&x).unwrap();
        let p = |exact| {
            f.test(GofH::Ks { dist: &unif, exact }, Sidedness::TwoSided, AN)
                .unwrap()
                .p_value
        };
        let (auto, always, never) = (p(KsExact::Auto), p(KsExact::Always), p(KsExact::Never));
        assert_ne!(always, never, "w = {w}");
        assert_eq!(auto, if exact { always } else { never }, "w = {w}");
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
    let f = Gof::fit(&x).unwrap();
    let t0 = std::time::Instant::now();
    let r = f.test(
        GofH::Ks {
            dist: &unif,
            exact: KsExact::Always,
        },
        Sidedness::TwoSided,
        AN,
    );
    assert!(matches!(r, Err(StatError::DomainError(_))), "{r:?}");
    assert!(t0.elapsed().as_secs_f64() < 1.0);
    for exact in [KsExact::Auto, KsExact::Never] {
        let p = f
            .test(GofH::Ks { dist: &unif, exact }, Sidedness::TwoSided, AN)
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
    let h = GofH::Ks {
        dist: &norm,
        exact: KsExact::Auto,
    };
    let t = Gof::fit(&[0.1, f64::NAN])
        .unwrap()
        .test(h, Sidedness::TwoSided, AN)
        .unwrap();
    assert!(t.statistic.is_nan() && t.p_value.is_nan());
    // ±∞ is an ordinary value: F = 0 and 1.
    let t = Gof::fit(&[f64::NEG_INFINITY, f64::INFINITY])
        .unwrap()
        .test(h, Sidedness::Greater, AN)
        .unwrap();
    assert_eq!(t.statistic, 0.5);
    let f = Gof::fit(&[0.3]).unwrap();
    let perm = Method::Permutation {
        n_perm: 99,
        seed: 1,
    };
    assert!(matches!(
        f.test(h, Sidedness::TwoSided, perm),
        Err(StatError::DomainError(_))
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

const FE: TableH = TableH::FisherExact;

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
        f.test(TableH::Independence, Sidedness::Greater, AN),
        Err(StatError::DomainError(_))
    ));
}

#[test]
fn fisher_counts_of_a_million() {
    fisher_rows(false);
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

#[test]
fn fisher_errors() {
    let wide = Table::fit(&[&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]]).unwrap();
    let frac = Table::fit(&[&[2.5, 1.0], &[3.0, 4.0]]).unwrap();
    // Null sd 1.6e7, above the cap of 1e7.
    let wide_sd = Table::fit(&[&[1e15, 1e15], &[1e15, 1e15]]).unwrap();
    for f in [&wide, &frac, &wide_sd] {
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
        Err(StatError::DomainError(_))
    ));
    assert!(matches!(
        f.effect_size(FE, EffectKind::CramersV),
        Err(StatError::DomainError(_))
    ));
    assert!(matches!(
        f.ci(FE, 1.0),
        Err(StatError::ProbabilityOutOfRange(_))
    ));
}

const SIDES: [Sidedness; 3] = [Sidedness::Less, Sidedness::Greater, Sidedness::TwoSided];
const RANK_TESTS: [TwoSampleH; 3] = [
    TwoSampleH::RankSum,
    TwoSampleH::BrunnerMunzel,
    TwoSampleH::Ks,
];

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
    let h = GofH::Ks {
        dist: &norm,
        exact: KsExact::Auto,
    };
    let xs = [-1.0, 0.3, 0.8, 1.4];
    let (mut inf, mut big) = (xs.to_vec(), xs.to_vec());
    inf.push(f64::INFINITY);
    big.push(1e300);
    let (fi, fb) = (Gof::fit(&inf).unwrap(), Gof::fit(&big).unwrap());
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
    let f = Gof::fit(&xs).unwrap();
    let t = f.test(GofH::Skewness, Sidedness::TwoSided, AN).unwrap();
    assert!(t.statistic.is_nan() && t.p_value.is_nan());
    let mut ys = xs;
    ys[0] = f64::NEG_INFINITY;
    let t = Gof::fit(&ys)
        .unwrap()
        .test(GofH::Skewness, Sidedness::Less, AN)
        .unwrap();
    assert!(t.statistic.is_nan() && t.p_value.is_nan());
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
        for h in [TwoSampleH::RankSum, TwoSampleH::BrunnerMunzel] {
            for kind in [EffectKind::ProbSuperiority, EffectKind::RankBiserial] {
                let e = f.effect_size(h, kind).unwrap().value;
                assert!(e.is_nan(), "{h:?} {kind:?} {e}");
            }
            assert!(matches!(
                f.effect_size(h, EffectKind::CohenD),
                Err(StatError::DomainError(_))
            ));
        }
        let c = f.ci(TwoSampleH::BrunnerMunzel, 0.95).unwrap();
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
        let c = g.ci(TwoSampleH::BrunnerMunzel, 0.95).unwrap();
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
    let r = f
        .test(TwoSampleH::RankSum, Sidedness::TwoSided, AN)
        .unwrap();
    assert_eq!(r.statistic, u);
    assert!(
        (r.p_value - 0.996_306_603_198_261).abs() < 1e-12,
        "{}",
        r.p_value
    );
    for h in [TwoSampleH::RankSum, TwoSampleH::BrunnerMunzel] {
        let e = |kind| f.effect_size(h, kind).unwrap().value;
        assert_eq!(e(EffectKind::ProbSuperiority), u / 4.9e9);
        assert_eq!(e(EffectKind::RankBiserial), -1.0 / 70_000.0);
    }
    // Draw 0 is the observed U − nA·nB/2.
    let one = Method::Permutation { n_perm: 1, seed: 1 };
    let r = f
        .test(TwoSampleH::RankSum, Sidedness::Greater, one)
        .unwrap();
    assert_eq!(r.perm.unwrap().null, [-35_000.0]);
    let r = f.test(TwoSampleH::Ks, Sidedness::TwoSided, AN).unwrap();
    assert_eq!(r.statistic, 1.0 / 70_000.0);
}
