//! `Ols` against outside references (`scripts/gen_oracle.py htest_ols`): R
//! `lm(y ~ 0 + x)` (coefficients, SEs, t, p, one-sided p, R², `confint`,
//! the partial F of `anova`), partial R² and Cohen's f² by closed form in
//! mpmath, and the Smith-method permutation p from a per-draw
//! `numpy.linalg.lstsq` refit on the published draw stream.
use commonstats::{EffectKind, Method, Ols, OlsH, Sidedness, StatError};
use serde::Deserialize;

mod common;
use common::{Tol, assert_close, assert_perm_null};

#[derive(Deserialize)]
struct Fixture {
    cases: Vec<Case>,
    trap: Trap,
}

#[derive(Deserialize)]
struct Case {
    kind: String,
    n: usize,
    p: usize,
    x: Vec<Option<f64>>,
    y: Vec<Option<f64>>,
    columns: Vec<Column>,
    r_squared: f64,
    tests: Vec<Test>,
}

#[derive(Deserialize)]
struct Column {
    coef: f64,
    se: f64,
    t: f64,
    p: f64,
    p_less: f64,
    p_greater: f64,
    ci90: [f64; 2],
}

#[derive(Deserialize)]
struct Test {
    tested: Vec<usize>,
    f: Option<f64>,
    f_p: Option<f64>,
    partial_r2: f64,
    cohen_f2: f64,
    perm: Perm,
}

#[derive(Deserialize)]
struct Perm {
    n_perm: u64,
    seed: u64,
    p: std::collections::BTreeMap<String, f64>,
}

#[derive(Deserialize)]
struct Trap {
    n: usize,
    p: usize,
    x: Vec<f64>,
    y: Vec<f64>,
    na_column: usize,
}

fn fixture() -> Fixture {
    let p = format!(
        "{}/tests/fixtures/htest_ols.json",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

fn nan(v: &[Option<f64>]) -> Vec<f64> {
    v.iter().map(|x| x.unwrap_or(f64::NAN)).collect()
}

fn fit(c: &Case) -> Ols {
    Ols::fit(&nan(&c.x), c.n, c.p, &nan(&c.y)).unwrap()
}

// R's JSON output keeps 15 significant digits; the fit itself agrees with
// R to about 1e-13 on these well-conditioned designs.
const TOL: Tol = Tol {
    rel: 1e-12,
    abs: 1e-14,
};

#[test]
fn fit_matches_r_lm() {
    let f = fixture();
    let mut checked = 0;
    for c in &f.cases {
        let o = fit(c);
        let label = |what: &str, j: usize| format!("{} {what}[{j}]", c.kind);
        for (j, col) in c.columns.iter().enumerate() {
            assert_close(&label("coef", j), o.coef[j], col.coef, TOL);
            assert_close(&label("se", j), o.se[j], col.se, TOL);
            assert_close(&label("t", j), o.t[j], col.t, TOL);
            assert_close(&label("p", j), o.p[j], col.p, TOL);
            let cols = [j];
            let h = OlsH::Columns(&cols);
            let two = o.test(h, Sidedness::TwoSided, Method::Analytic).unwrap();
            assert_eq!(two.p_value, o.p[j], "{}", label("p field", j));
            for (side, want) in [
                (Sidedness::Less, col.p_less),
                (Sidedness::Greater, col.p_greater),
            ] {
                let r = o.test(h, side, Method::Analytic).unwrap();
                assert_close(&label("p side", j), r.p_value, want, TOL);
            }
            let ci = o.ci(h, 0.9).unwrap();
            assert_close(&label("ci lo", j), ci.lower, col.ci90[0], TOL);
            assert_close(&label("ci hi", j), ci.upper, col.ci90[1], TOL);
            checked += 1;
        }
        assert_close(&format!("{} r2", c.kind), o.r_squared, c.r_squared, TOL);
    }
    assert_eq!(checked, 18);
}

#[test]
fn partial_f_and_effect_sizes() {
    let f = fixture();
    let mut checked = 0;
    for c in &f.cases {
        let o = fit(c);
        for t in &c.tests {
            let h = OlsH::Columns(&t.tested);
            let pr2 = o.effect_size(h, EffectKind::Default).unwrap();
            assert_eq!(pr2.kind, EffectKind::PartialR2);
            assert_close(&format!("{} pr2", c.kind), pr2.value, t.partial_r2, TOL);
            let f2 = o.effect_size(h, EffectKind::CohenF2).unwrap().value;
            assert_close(&format!("{} f2", c.kind), f2, t.cohen_f2, TOL);
            if t.tested.len() > 1 {
                let r = o.test(h, Sidedness::Greater, Method::Analytic).unwrap();
                let k = t.tested.len() as f64;
                assert_eq!((r.df, r.df2), (k, Some(o.df_resid)));
                // R cannot fit the empty model when every column is tested;
                // the F then follows from the partial R² (mpmath).
                let want_f =
                    t.f.unwrap_or((t.partial_r2 / k) / ((1.0 - t.partial_r2) / o.df_resid));
                assert_close(&format!("{} F", c.kind), r.statistic, want_f, TOL);
                if let Some(fp) = t.f_p {
                    assert_close(&format!("{} F p", c.kind), r.p_value, fp, TOL);
                }
                assert!(matches!(
                    o.test(h, Sidedness::TwoSided, Method::Analytic),
                    Err(StatError::DomainError(_))
                ));
                assert!(matches!(o.ci(h, 0.95), Err(StatError::DomainError(_))));
            }
            checked += 1;
        }
    }
    assert_eq!(checked, 10);
}

#[test]
fn errors_and_dummy_trap() {
    let f = fixture();
    let t = &f.trap;
    assert_eq!(
        Ols::fit(&t.x, t.n, t.p, &t.y).unwrap_err(),
        StatError::RankDeficient {
            column: t.na_column
        }
    );
    let x = [1.0, 1.0, 1.0, 0.0, 1.0, 2.0];
    let y = [1.0, 2.0, 4.0];
    assert_eq!(
        Ols::fit(&x, 3, 2, &y[..2]).unwrap_err(),
        StatError::MismatchedLengths { a: 3, b: 2 }
    );
    assert_eq!(
        Ols::fit(&x, 3, 2, &[1.0, f64::NAN, 4.0]).unwrap_err(),
        StatError::TooFewObservations { needed: 3, got: 2 }
    );
    let inf = [1.0, 1.0, 1.0, 0.0, f64::INFINITY, 2.0];
    assert!(matches!(
        Ols::fit(&inf, 3, 2, &y),
        Err(StatError::DomainError(_))
    ));
    let o = Ols::fit(&x, 3, 2, &y).unwrap();
    for bad in [&[][..], &[2][..], &[1, 1][..]] {
        let h = OlsH::Columns(bad);
        assert!(matches!(
            o.test(h, Sidedness::Greater, Method::Analytic),
            Err(StatError::DomainError(_))
        ));
    }
    assert!(matches!(
        o.effect_size(OlsH::Columns(&[1]), EffectKind::CohenD),
        Err(StatError::DomainError(_))
    ));
    assert_eq!(
        o.ci(OlsH::Columns(&[1]), 1.0).unwrap_err(),
        StatError::ProbabilityOutOfRange(1.0)
    );
}

#[test]
fn permutation_matches_a_direct_refit() {
    let f = fixture();
    let mut checked = 0;
    for c in &f.cases {
        let o = fit(c);
        for t in &c.tests {
            let method = Method::Permutation {
                n_perm: t.perm.n_perm,
                seed: t.perm.seed,
            };
            for (name, &want) in &t.perm.p {
                let side = match name.as_str() {
                    "greater" => Sidedness::Greater,
                    "less" => Sidedness::Less,
                    _ => Sidedness::TwoSided,
                };
                let r = o.test(OlsH::Columns(&t.tested), side, method).unwrap();
                let label = format!("{} {:?} {name}", c.kind, t.tested);
                assert_eq!(r.p_value, want, "{label}");
                assert_perm_null(&r, &label);
                assert_eq!(r.perm.unwrap().n_draws, t.perm.n_perm);
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 20);
    // The intercept (a constant column) has no row shuffle.
    let o = fit(&f.cases[0]);
    let perm = Method::Permutation {
        n_perm: 99,
        seed: 1,
    };
    assert!(matches!(
        o.test(OlsH::Columns(&[0, 1]), Sidedness::Greater, perm),
        Err(StatError::DomainError(_))
    ));
}

// An exact fit has no residual: the observed draw is t = ±∞, not a floor hit
// scored 0, so the permutation p sits at its 1/B floor like the analytic one.
#[test]
fn permutation_of_an_exact_fit_is_at_the_floor() -> Result<(), StatError> {
    let x: Vec<f64> = (0..10).map(|_| 1.0).chain((0..10).map(f64::from)).collect();
    let y: Vec<f64> = (0..10).map(|i| 1.0 + 2.0 * f64::from(i)).collect();
    let f = Ols::fit(&x, 10, 2, &y)?;
    let m = Method::Permutation {
        n_perm: 999,
        seed: 1,
    };
    let r = f.test(OlsH::Columns(&[1]), Sidedness::TwoSided, m)?;
    assert!(r.p_value < 0.01, "p = {}", r.p_value);
    assert_eq!(r.perm.unwrap().failed, 0);
    Ok(())
}
