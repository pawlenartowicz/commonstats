//! `Logistic` against R (`scripts/gen_oracle.py htest_logistic`): `glm` for
//! the coefficients and fitted probabilities, `statmod::glm.scoretest` for the
//! score z, `pnorm` for its p-values. Separated data, invariances, errors and
//! NaN by hand.
use commonstats::{Logistic, LogisticH, Method, Sidedness, StatError, TestResult, pearson};
use serde::Deserialize;

mod common;
use common::{Tol, assert_close, load};

#[derive(Deserialize)]
struct Fixture {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    n: usize,
    p: usize,
    x: Vec<f64>,
    y: Vec<f64>,
    v: Vec<f64>,
    coef: Vec<f64>,
    mu: Vec<f64>,
    z: f64,
    p_less: f64,
    p_greater: f64,
    p_two_sided: f64,
}

fn fixture() -> Fixture {
    load("htest_logistic")
}

// R's JSON output keeps 15 significant digits.
const TOL: Tol = Tol {
    rel: 1e-12,
    abs: 1e-14,
};

const Z_TOL: Tol = Tol {
    rel: 0.0,
    abs: 1e-12,
};

fn score(f: &Logistic, v: &[f64]) -> Result<TestResult, StatError> {
    f.test(LogisticH::Added(v), Sidedness::TwoSided, Method::Analytic)
}

fn z(f: &Logistic, v: &[f64]) -> f64 {
    score(f, v).unwrap().statistic
}

/// `f(i)` for `i` in `0..n`.
fn col(n: u32, f: impl Fn(u32) -> u32) -> Vec<f64> {
    (0..n).map(|i| f64::from(f(i))).collect()
}

/// An all-zero `y` with only an intercept, n = 200: needs more than 25 steps.
fn no_events() -> Logistic {
    Logistic::fit(&[1.0; 200], 200, 1, &[0.0; 200]).unwrap()
}

/// `y` split by a continuous column, 1 to 20, between 10 and 11.
fn split() -> Logistic {
    let x = col(40, |i| if i < 20 { 1 } else { i - 19 });
    let y = col(20, |i| u32::from(i >= 10));
    Logistic::fit(&x, 20, 2, &y).unwrap()
}

#[test]
fn fit_matches_r_glm() {
    let mut checked = 0;
    for c in &fixture().cases {
        let f = Logistic::fit(&c.x, c.n, c.p, &c.y).unwrap();
        assert!(!f.separated());
        assert_eq!((f.coef().len(), f.mu().len()), (c.p, c.n));
        for (j, (got, want)) in f.coef().iter().zip(&c.coef).enumerate() {
            assert_close(&format!("n {} coef[{j}]", c.n), *got, *want, TOL);
        }
        for (i, (got, want)) in f.mu().iter().zip(&c.mu).enumerate() {
            assert_close(&format!("n {} mu[{i}]", c.n), *got, *want, TOL);
        }
        checked += 1;
    }
    assert_eq!(checked, 6);
}

#[test]
fn score_test_matches_r() {
    let mut checked = 0;
    for c in &fixture().cases {
        let f = Logistic::fit(&c.x, c.n, c.p, &c.y).unwrap();
        for (side, want) in [
            (Sidedness::Less, c.p_less),
            (Sidedness::Greater, c.p_greater),
            (Sidedness::TwoSided, c.p_two_sided),
        ] {
            let r = f
                .test(LogisticH::Added(&c.v), side, Method::Analytic)
                .unwrap();
            assert_close(&format!("n {} z", c.n), r.statistic, c.z, Z_TOL);
            let tol = Tol {
                rel: 1e-12,
                abs: 0.0,
            };
            assert_close(&format!("n {} p {side:?}", c.n), r.p_value, want, tol);
            assert!(r.df.is_none() && r.df2.is_none() && r.perm.is_none());
            assert_eq!(r.side, side);
            checked += 1;
        }
    }
    assert_eq!(checked, 18);
}

/// Skewed columns: full Newton steps diverge on the first two sets, and the
/// linear predictor of the third is in the thousands. All have a finite maximum.
#[test]
fn skewed_columns_reach_the_maximum() {
    #[derive(Deserialize)]
    struct Skewed {
        n: usize,
        p: usize,
        x: Vec<f64>,
        y: Vec<f64>,
        v: Vec<f64>,
        coef: Vec<f64>,
        mu: Vec<f64>,
        z: f64,
    }
    let cases: Vec<Skewed> = load("htest_logistic_skewed");
    for (k, c) in cases.iter().enumerate() {
        let f = Logistic::fit(&c.x, c.n, c.p, &c.y).unwrap_or_else(|e| panic!("set {k}: {e:?}"));
        assert!(!f.separated(), "set {k}");
        // Entries of 1 to 20 beside 2e7: rounding an orthonormal basis costs
        // them 1e-16 of the column's norm.
        let rel = if k == 2 { 1e-9 } else { 1e-12 };
        let tol = || Tol { rel, abs: 1e-14 };
        for (got, want) in f.coef().iter().zip(&c.coef) {
            assert_close(&format!("set {k} coef"), *got, *want, tol());
        }
        for (got, want) in f.mu().iter().zip(&c.mu) {
            assert_close(&format!("set {k} mu"), *got, *want, tol());
        }
        assert_close(&format!("set {k} z"), z(&f, &c.v), c.z, tol());
    }
    assert_eq!(cases.len(), 3);
}

#[test]
fn no_confounds_is_pearson() {
    let v = col(60, |i| i * 7 % 11);
    let y = col(60, |i| u32::from(i * i % 7 < 3));
    let f = Logistic::fit(&[1.0; 60], 60, 1, &y).unwrap();
    let want = 60f64.sqrt() * pearson(&v, &y).unwrap();
    assert_close("z", z(&f, &v), want, Z_TOL);
}

#[test]
fn z_is_invariant() {
    let v = col(60, |i| i * 7 % 11);
    let y = col(60, |i| u32::from(i * i % 7 < 3));
    let (a, b) = (col(60, |i| i), col(60, |i| i * 13 % 17));
    let fit = |s: f64| {
        let a: Vec<f64> = a.iter().map(|t| t * s).collect();
        Logistic::fit(&[vec![1.0; 60], a, b.clone()].concat(), 60, 3, &y).unwrap()
    };
    let f = fit(1.0);
    let want = z(&f, &v);
    assert!(want.abs() > 0.01);
    for s in [1e300, 1e-300] {
        let vs: Vec<f64> = v.iter().map(|t| t * s).collect();
        assert_close(&format!("v times {s:e}"), z(&f, &vs), want, Z_TOL);
    }
    let shifted: Vec<f64> = (0..60)
        .map(|i| v[i] + 3.0 - 2.0 * a[i] + 0.5 * b[i])
        .collect();
    assert_close("v plus columns of x", z(&f, &shifted), want, Z_TOL);
    assert_close("x column times 1e200", z(&fit(1e200), &v), want, Z_TOL);
}

#[test]
fn separation_is_flagged() {
    assert!(no_events().separated());
    assert!(split().separated());
}

#[test]
fn separated_fits_keep_a_finite_z() {
    // Every event is in the first 30 rows: z is that of those rows alone.
    let v = col(60, |i| i * 7 % 11);
    let y = col(60, |i| u32::from(i < 30 && i % 5 < 2));
    let x = col(120, |i| u32::from(i < 90)); // 1, then (i < 30)
    let f = Logistic::fit(&x, 60, 2, &y).unwrap();
    let open = Logistic::fit(&x[..30], 30, 1, &y[..30]).unwrap();
    assert!(f.separated() && !open.separated());
    assert!((z(&f, &v) - z(&open, &v[..30])).abs() < 1e-5);
    // Every row split off: z near 0. The textbook U = e'r and
    // V = e'We − e'WQ (Q'WQ)⁻¹ Q'We give ∞ and NaN on the last two.
    assert!(z(&no_events(), &col(200, |i| i * 7 % 11)).abs() < 1e-4);
    for v in [col(20, |i| (i + 1) * (i + 1)), col(20, |i| (i + 1) % 3)] {
        assert!(z(&split(), &v).abs() < 1e-4);
    }
}

/// The classes have no order: with `1 − y` the coefficients and z change sign,
/// bit for bit, the flag stays, and a fit fails for both codings or neither.
/// Half of the 20,000 designs are separated, where rows sit at η of 40 to 80 on
/// both sides; no z is far out on them.
#[test]
fn swapping_the_classes_flips_the_signs() {
    let mut rng = commonstats::rng::CommonStatsRng::new(7, 0);
    let mut unit = move || {
        let k = core::num::NonZeroU32::new(1 << 20).unwrap();
        f64::from(rng.bounded(k)) / f64::from(k.get())
    };
    let (mut separated, mut failed) = (0, 0);
    for _ in 0..20_000 {
        let (n, p) = (12 + (unit() * 40.0) as usize, 2 + (unit() * 3.0) as usize);
        let mut x = vec![1.0; n];
        x.extend((n..n * p).map(|_| 2.0 * unit() - 1.0));
        let slope = 20.0 * unit();
        let y: Vec<f64> = (0..n)
            .map(|i| f64::from(u8::from(unit() < 1.0 / (1.0 + (-slope * x[n + i]).exp()))))
            .collect();
        let swapped: Vec<f64> = y.iter().map(|v| 1.0 - v).collect();
        let v: Vec<f64> = (0..n).map(|_| 2.0 * unit() - 1.0).collect();
        let run = |y: &[f64], sign: f64| {
            let f = Logistic::fit(&x, n, p, y)?;
            let z = score(&f, &v)?.statistic;
            assert!(z.abs() < 10.0, "z = {z:e}, n {n}, p {p}");
            let coef: Vec<f64> = f.coef().iter().map(|b| sign * b).collect();
            Ok::<_, StatError>((sign * z, coef, f.separated()))
        };
        let (a, b) = (run(&y, 1.0), run(&swapped, -1.0));
        assert_eq!(a, b);
        separated += usize::from(matches!(a, Ok((_, _, true))));
        failed += usize::from(a.is_err());
    }
    assert!(separated > 5_000 && failed < 20, "{separated} {failed}");
}

#[test]
fn fit_errors_and_nan() {
    let x = [vec![1.0; 12], col(12, |i| i * 5 % 7)].concat();
    let y = col(12, |i| i % 2);
    let with = |a: &[f64], i: usize, v: f64| {
        let mut a = a.to_vec();
        a[i] = v;
        a
    };
    let domain =
        |x: &[f64], y: &[f64]| matches!(Logistic::fit(x, 12, 2, y), Err(StatError::DomainError(_)));
    let non_finite =
        |x: &[f64], y: &[f64]| matches!(Logistic::fit(x, 12, 2, y), Err(StatError::NonFinite(_)));
    assert_eq!(
        Logistic::fit(&x, 12, 2, &y[..11]).unwrap_err(),
        StatError::MismatchedLengths { a: 12, b: 11 }
    );
    assert_eq!(
        Logistic::fit(&x[..23], 12, 2, &y).unwrap_err(),
        StatError::MismatchedLengths { a: 24, b: 23 }
    );
    assert_eq!(
        Logistic::fit(&[1.0, 1.0, 0.0, 1.0], 2, 2, &[0.0, 1.0]).unwrap_err(),
        StatError::TooFewObservations { needed: 3, got: 2 }
    );
    assert_eq!(
        Logistic::fit(&[1.0; 24], 12, 2, &y).unwrap_err(),
        StatError::RankDeficient { column: 1 }
    );
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    assert!(non_finite(&with(&x, 15, inf), &y));
    assert!(non_finite(&with(&x, 15, inf), &with(&y, 3, nan)));
    for bad in [0.5, inf] {
        assert!(domain(&x, &with(&y, 3, bad)));
        assert!(domain(&with(&x, 15, nan), &with(&y, 3, bad)));
    }
    for (x, y) in [
        (with(&x, 15, nan), y.clone()),
        (x.clone(), with(&y, 3, nan)),
    ] {
        let f = Logistic::fit(&x, 12, 2, &y).unwrap();
        assert_eq!((f.coef().len(), f.mu().len()), (2, 12));
        assert!(f.coef().iter().chain(f.mu()).all(|v| v.is_nan()));
        assert!(!f.separated());
    }
}

#[test]
fn test_errors_and_nan() {
    let x = [vec![1.0; 12], col(12, |i| i * 5 % 7)].concat();
    let mut y = col(12, |i| i % 2);
    let mut v = col(12, |i| i * i % 5);
    let f = Logistic::fit(&x, 12, 2, &y).unwrap();
    y[3] = f64::NAN;
    let nan_fit = Logistic::fit(&x, 12, 2, &y).unwrap();

    let perm = Method::Permutation { n_perm: 9, seed: 1 };
    assert!(matches!(
        f.test(LogisticH::Added(&v), Sidedness::TwoSided, perm),
        Err(StatError::Unsupported(_))
    ));
    for f in [&f, &nan_fit] {
        assert_eq!(
            score(f, &v[..11]).unwrap_err(),
            StatError::MismatchedLengths { a: 12, b: 11 }
        );
    }
    for bad in [&x[12..], &[3.0; 12], &[0.0; 12]] {
        assert_eq!(
            score(&f, bad).unwrap_err(),
            StatError::RankDeficient { column: 2 }
        );
    }
    let r = score(&nan_fit, &v).unwrap();
    assert!(r.statistic.is_nan() && r.p_value.is_nan());
    v[0] = f64::NAN;
    let r = score(&f, &v).unwrap();
    assert!(r.statistic.is_nan() && r.p_value.is_nan());
    v[5] = f64::NEG_INFINITY;
    assert!(matches!(score(&f, &v), Err(StatError::NonFinite(_))));
}
