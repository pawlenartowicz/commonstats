//! `Ols` against outside references (`scripts/gen_oracle.py htest_ols`): R
//! `lm(y ~ 0 + x)` (coefficients, SEs, t, p, one-sided p, R², `confint`,
//! the partial F of `anova`), partial R² and Cohen's f² by closed form in
//! mpmath, and the Smith-method permutation p from a per-draw
//! `numpy.linalg.lstsq` refit on the published draw stream.
use commonstats::{EffectKind, Method, Ols, OlsH, Sidedness, StatError};
use serde::Deserialize;

mod common;
use common::{Tol, assert_close, assert_perm_null, load, side};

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
    load("htest_ols")
}

fn nan(v: &[Option<f64>]) -> Vec<f64> {
    v.iter().map(|x| x.unwrap_or(f64::NAN)).collect()
}

fn fit(c: &Case) -> Ols {
    let (x, m, y) = commonstats::nan::complete_rows(&nan(&c.x), c.n, c.p, &nan(&c.y)).unwrap();
    Ols::fit(&x, m, c.p, &y).unwrap()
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
            assert_close(&label("coef", j), o.coef()[j], col.coef, TOL);
            assert_close(&label("se", j), o.se()[j], col.se, TOL);
            assert_close(&label("t", j), o.t()[j], col.t, TOL);
            assert_close(&label("p", j), o.p_values()[j], col.p, TOL);
            let cols = [j];
            let h = OlsH::Columns(&cols);
            let two = o.test(h, Sidedness::TwoSided, Method::Analytic).unwrap();
            assert_eq!(two.p_value, o.p_values()[j], "{}", label("p field", j));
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
        assert_close(&format!("{} r2", c.kind), o.r_squared(), c.r_squared, TOL);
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
                assert_eq!((r.df, r.df2), (Some(k), Some(o.df_resid())));
                // R cannot fit the empty model when every column is tested;
                // the F then follows from the partial R² (mpmath).
                let want_f =
                    t.f.unwrap_or((t.partial_r2 / k) / ((1.0 - t.partial_r2) / o.df_resid()));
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
        Ols::fit(&x[..4], 2, 2, &[1.0, 2.0]).unwrap_err(),
        StatError::TooFewObservations { needed: 3, got: 2 }
    );
    let inf = [1.0, 1.0, 1.0, 0.0, f64::INFINITY, 2.0];
    assert!(matches!(
        Ols::fit(&inf, 3, 2, &y),
        Err(StatError::DomainError(_))
    ));
    let inf_nan = [1.0, f64::NAN, 1.0, 0.0, f64::INFINITY, 2.0];
    assert!(matches!(
        Ols::fit(&inf_nan, 3, 2, &y),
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
                let r = o
                    .test(OlsH::Columns(&t.tested), side(name), method)
                    .unwrap();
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

/// Powers of two rescale columns and y exactly, so t, p and R² must not move
/// and coef and se move by the matching power of two.
#[test]
fn ols_scaled_columns() {
    let n = 8;
    let x: Vec<f64> = [
        [1.0; 8].to_vec(),
        vec![0.5, 1.5, 2.0, 3.5, 4.0, 5.5, 6.0, 7.5],
        vec![3.0, 1.0, 4.0, 1.5, 5.0, 9.0, 2.0, 6.0],
    ]
    .concat();
    let y = [1.2, 2.9, 3.1, 5.2, 6.8, 8.1, 8.7, 11.0];
    let base = Ols::fit(&x, n, 3, &y).unwrap();
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-14 * b.abs().max(f64::MIN_POSITIVE);

    let (cs, ys) = (2f64.powi(-530), 2f64.powi(-660));
    let mut xs = x.clone();
    xs[n..2 * n].iter_mut().for_each(|v| *v *= cs);
    let f = Ols::fit(&xs, n, 3, &y).unwrap();
    let ys_v: Vec<f64> = y.iter().map(|v| v * ys).collect();
    let g = Ols::fit(&x, n, 3, &ys_v).unwrap();
    for j in 0..3 {
        let (kc, ks) = if j == 1 { (cs, cs) } else { (1.0, 1.0) };
        assert!(close(f.coef()[j] * kc, base.coef()[j]), "coef {j}");
        assert!(close(f.se()[j] * ks, base.se()[j]), "se {j}");
        assert!(
            close(f.t()[j], base.t()[j]) && close(f.p_values()[j], base.p_values()[j]),
            "t/p {j}"
        );
        assert!(close(g.coef()[j] / ys, base.coef()[j]), "y coef {j}");
        assert!(close(g.se()[j] / ys, base.se()[j]), "y se {j}");
        assert!(
            close(g.t()[j], base.t()[j]) && close(g.p_values()[j], base.p_values()[j]),
            "y t/p {j}"
        );
    }
    assert!(close(f.r_squared(), base.r_squared()) && close(g.r_squared(), base.r_squared()));
}

/// The fit centres on whichever column is constant, whatever its value: with
/// the intercept moved and scaled by 2.5 it still matches R's fit (its
/// coefficient and SE divided by 2.5).
#[test]
fn centring_on_any_constant_column() {
    let f = fixture();
    let mut checked = 0;
    for c in f.cases.iter().filter(|c| c.kind != "noint") {
        let (x, n, y) = commonstats::nan::complete_rows(&nan(&c.x), c.n, c.p, &nan(&c.y)).unwrap();
        let p = c.p;
        for (pos, v) in [(p - 1, 1.0), (1, 2.5), (0, 2.5)] {
            // Column 0 (the intercept) moved to `pos` and scaled by v.
            let mut order: Vec<usize> = (1..p).collect();
            order.insert(pos, 0);
            let xs: Vec<f64> = order
                .iter()
                .flat_map(|&j| {
                    x[j * n..(j + 1) * n]
                        .iter()
                        .map(move |a| if j == 0 { a * v } else { *a })
                })
                .collect();
            let o = Ols::fit(&xs, n, p, &y).unwrap();
            for (k, &j) in order.iter().enumerate() {
                let (col, s) = (&c.columns[j], if j == 0 { v } else { 1.0 });
                let label = |what: &str| format!("{} intercept at {pos} ×{v} {what}[{j}]", c.kind);
                assert_close(&label("coef"), o.coef()[k], col.coef / s, TOL);
                assert_close(&label("se"), o.se()[k], col.se / s, TOL);
                assert_close(&label("t"), o.t()[k], col.t, TOL);
                assert_close(&label("p"), o.p_values()[k], col.p, TOL);
            }
            assert_close(&format!("{} r2", c.kind), o.r_squared(), c.r_squared, TOL);
            checked += 1;
        }
    }
    assert_eq!(checked, 12);
}

/// `y = 7 + 3x + e` with `x = 10⁸ + d`, all integers below 2⁵³ so every
/// input is exact, and `Σe = 0`, `Σ d·e = 0`: the least-squares answer is
/// exactly `(7, 3)` and RSS exactly `Σe² = 8`. Centring keeps the 10⁸
/// offset out of the QR. Relative error of intercept / slope / RSS:
/// 6.3e-9 / 1.5e-16 / 5.8e-15; without centring 3.8e-4 / 8.8e-12 / 2.1e-9.
/// The intercept cannot do better than the slope's rounding times the offset:
/// 10⁸ · ulp(3) / 7 ≈ 6.3e-9.
#[test]
fn ols_offset_column_exact() {
    let d = [
        -90.0, -70.0, -50.0, -30.0, -10.0, 10.0, 30.0, 50.0, 70.0, 90.0,
    ];
    let e = [1.0, -1.0, -1.0, 1.0, 0.0, 0.0, 1.0, -1.0, -1.0, 1.0];
    let x: Vec<f64> = [1.0; 10]
        .iter()
        .copied()
        .chain(d.iter().map(|v| 1e8 + v))
        .collect();
    let y: Vec<f64> = (0..10).map(|i| 7.0 + 3.0 * x[10 + i] + e[i]).collect();
    let f = Ols::fit(&x, 10, 2, &y).unwrap();
    let rss = f.sigma() * f.sigma() * f.df_resid();
    let ulp3 = 3.0 * f64::EPSILON / 2.0;
    assert!(
        (f.coef()[1] - 3.0).abs() <= 2.0 * ulp3,
        "slope {:e}",
        f.coef()[1]
    );
    assert!(
        (f.coef()[0] - 7.0).abs() <= 2.0 * 1e8 * ulp3,
        "intercept {:e}",
        f.coef()[0]
    );
    assert!(((rss - 8.0) / 8.0).abs() <= 1e-13, "rss {rss:e}");
}

/// With an intercept in the model, the partial F of two columns does not
/// depend on their offset. The data lie on a 2⁻²³ grid, so the shifted columns
/// are exact.
#[test]
fn partial_f_does_not_depend_on_the_offset() {
    let n = 60;
    let mut s = 12345u64;
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 40) as f64) / (1u64 << 23) as f64 - 1.0
    };
    // A covariate, the two tested columns and the noise of `y`.
    let cols: Vec<Vec<f64>> = (0..4).map(|_| (0..n).map(|_| next()).collect()).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 1.0 + 0.5 * cols[0][i] + 0.3 * cols[1][i] - 0.2 * cols[2][i] + cols[3][i])
        .collect();
    let f_at = |c: f64| {
        let x: Vec<f64> = core::iter::repeat_n(1.0, n)
            .chain(cols[0].iter().copied())
            .chain(cols[1].iter().map(|v| v + c))
            .chain(cols[2].iter().map(|v| v + c))
            .collect();
        let h = OlsH::Columns(&[2, 3]);
        let fit = Ols::fit(&x, n, 4, &y).unwrap();
        fit.test(h, Sidedness::Greater, Method::Analytic)
            .unwrap()
            .statistic
    };
    let f0 = f_at(0.0);
    for c in [1e4, 1e6] {
        let rel = (f_at(c) / f0 - 1.0).abs();
        assert!(rel < 1e-12, "offset {c:e}: F moves by {rel:e}");
    }
}

/// Centring needs every column norm and `‖y‖` below 2⁹⁹⁵: entries near
/// 5e306 fit uncentred, without NaN. A column or `y` with a norm of 2¹⁰²¹
/// (≈ 2.2e307) or more is a `DomainError`. A slope above 2⁹⁹⁵ (a column
/// scaled by 2⁻¹⁰⁰⁰) still gives the intercept of the unscaled fit.
#[test]
fn ols_centring_at_the_range_edges() {
    let y = [1.0, 2.0, 4.0, 3.0, 5.0, 4.5];
    let with = |col: &[f64]| -> Vec<f64> { [1.0; 6].iter().chain(col).copied().collect() };
    let big = Ols::fit(
        &with(&[5e306, -5e306, -5e306, 5e306, -4e306, 3e306]),
        6,
        2,
        &y,
    )
    .unwrap();
    for (x, y) in [
        (with(&[5e307, -5e307, -5e307, 5e307, -4e307, 3e307]), y),
        (
            with(&[1.7e308, -1.7e308, -1.7e308, 1.7e308, -1.7e308, 1.7e308]),
            y,
        ),
        (
            with(&[0.5, 1.5, 2.0, 3.5, 4.0, 5.5]),
            [1e307, -1e307, 1e307, 0.0, 1e307, 2e307],
        ),
    ] {
        assert!(matches!(
            Ols::fit(&x, 6, 2, &y),
            Err(StatError::DomainError(_))
        ));
    }
    let outputs = || {
        big.coef()
            .iter()
            .chain(big.se())
            .chain(big.t())
            .chain(big.p_values())
    };
    assert!(
        outputs()
            .chain([&big.sigma(), &big.r_squared()])
            .all(|v| !v.is_nan())
    );
    let col = [0.5, 1.5, 2.0, 3.5, 4.0, 5.5];
    let base = Ols::fit(&with(&col), 6, 2, &y).unwrap();
    let s = 2f64.powi(-1000);
    let tiny = Ols::fit(&with(&col.map(|v| v * s)), 6, 2, &y).unwrap();
    assert!(tiny.coef()[1] > 2f64.powi(995));
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-14 * b.abs();
    assert!(close(tiny.coef()[0], base.coef()[0]) && close(tiny.se()[0], base.se()[0]));
    assert!(close(tiny.coef()[1] * s, base.coef()[1]));
}

/// Partial R², Cohen f² and the partial F of columns 1 and 2, as one array.
fn partials(f: &Ols) -> [f64; 3] {
    let h = OlsH::Columns(&[1, 2]);
    let es = |k| f.effect_size(h, k).unwrap().value;
    let t = f.test(h, Sidedness::Greater, Method::Analytic).unwrap();
    [
        es(EffectKind::PartialR2),
        es(EffectKind::CohenF2),
        t.statistic,
    ]
}

#[test]
fn ols_huge_y() {
    let rel = |a: f64, b: f64| ((a - b) / b).abs() <= 1e-14;
    // 10 x 2 design, x * 1e300 and y * 1e160.
    let n = 10;
    let x: Vec<f64> = (0..n)
        .map(|_| 1.0)
        .chain((0..n).map(|i| i as f64))
        .collect();
    let y: Vec<f64> = [1.0, 3.5, 2.0, 6.0, 4.5, 8.5, 6.0, 11.0, 8.0, 12.5].to_vec();
    let h = OlsH::Columns(&[1]);
    let base = Ols::fit(&x, n, 2, &y).unwrap();
    let xs: Vec<f64> = x.iter().map(|v| v * 1e300).collect();
    let ys: Vec<f64> = y.iter().map(|v| v * 1e160).collect();
    let big = Ols::fit(&xs, n, 2, &ys).unwrap();
    for kind in [EffectKind::PartialR2, EffectKind::CohenF2] {
        let (a, b) = (
            big.effect_size(h, kind).unwrap().value,
            base.effect_size(h, kind).unwrap().value,
        );
        assert!(a.is_finite() && rel(a, b), "{kind:?}: {a} vs {b}");
    }
    // 20 x 3 design with y near 1e300: columns 1 and 2 tested together.
    let n = 20;
    let col = |s: f64| (0..n).map(move |i| ((i * i + 3 * i) % 7) as f64 * s + i as f64);
    let x: Vec<f64> = (0..n)
        .map(|_| 1.0)
        .chain(col(0.5))
        .chain(col(-1.5).map(|v| v + 0.3))
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 1.0 + 0.7 * x[n + i] + 0.2 * (((i * 5) % 9) as f64))
        .collect();
    let ys: Vec<f64> = y.iter().map(|v| v * 1e299).collect();
    let (a, b) = (
        partials(&Ols::fit(&x, n, 3, &ys).unwrap()),
        partials(&Ols::fit(&x, n, 3, &y).unwrap()),
    );
    for (u, v) in a.iter().zip(&b) {
        assert!(u.is_finite() && rel(*u, *v), "{a:?} vs {b:?}");
    }
}

#[test]
fn ols_nan_rows() {
    let f = fixture();
    let c = f.cases.iter().find(|c| c.kind == "nan").unwrap();
    let o = Ols::fit(&nan(&c.x), c.n, c.p, &nan(&c.y)).unwrap();
    let all_nan = |v: &[f64]| v.iter().all(|a| a.is_nan());
    assert!(all_nan(o.coef()) && all_nan(o.se()) && all_nan(o.t()) && all_nan(o.p_values()));
    assert!(o.sigma().is_nan() && o.r_squared().is_nan());
    for h in [OlsH::Columns(&[1]), OlsH::Columns(&[1, 2])] {
        for k in [EffectKind::PartialR2, EffectKind::CohenF2] {
            assert!(o.effect_size(h, k).unwrap().value.is_nan());
        }
        let r = o.test(h, Sidedness::Greater, Method::Analytic).unwrap();
        assert!(r.statistic.is_nan() && r.p_value.is_nan());
    }
    let perm = Method::Permutation {
        n_perm: 20,
        seed: 1,
    };
    let r = o
        .test(OlsH::Columns(&[1]), Sidedness::Greater, perm)
        .unwrap();
    assert!(r.p_value.is_nan());
    // The listwise drop is the caller's: nan::complete_rows then fit.
    let (x, m, y) = commonstats::nan::complete_rows(&nan(&c.x), c.n, c.p, &nan(&c.y)).unwrap();
    let d = Ols::fit(&x, m, c.p, &y).unwrap();
    assert!(
        d.coef()
            .iter()
            .zip(&c.columns)
            .all(|(a, b)| (a - b.coef).abs() < 1e-12)
    );
}

/// The permutation p does not depend on the scale of a tested column or of y,
/// down to the edges of the f64 range; a power of two keeps every draw's bits.
/// The √2 leaves no value a whole number of decimal steps: the draws would use
/// those numbers at scale 1, and the values themselves at 1e-200.
#[test]
fn permutation_at_extreme_scales() -> Result<(), StatError> {
    let n = 20;
    let root = std::f64::consts::SQRT_2;
    let col = |s: f64| (0..n).map(move |i| (((i * i + 3 * i) % 7) as f64 * s + i as f64) * root);
    let x: Vec<f64> = (0..n)
        .map(|_| 1.0)
        .chain(col(0.5))
        .chain(col(-1.5).map(|v| v + 0.3))
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 1.0 + 0.02 * x[n + i] + 0.4 * (((i * 5) % 9) as f64))
        .collect();
    let m = Method::Permutation {
        n_perm: 500,
        seed: 3,
    };
    let run = |tested: &[usize], s1: f64, s2: f64, sy: f64| {
        let mut xs = x.clone();
        xs[n..2 * n].iter_mut().for_each(|v| *v *= s1);
        xs[2 * n..].iter_mut().for_each(|v| *v *= s2);
        let ys: Vec<f64> = y.iter().map(|v| v * sy).collect();
        Ols::fit(&xs, n, 3, &ys)?.test(OlsH::Columns(tested), Sidedness::Greater, m)
    };
    let scales = [
        (1e-200, 1.0, 1.0),
        (1e200, 1.0, 1.0),
        (1.0, 1.0, 1e300),
        (1.0, 1.0, 1e-300),
        (1e-200, 1e200, 1e300),
        (1e300, 1e-300, 1e-300),
    ];
    let two = |s: f64| 2f64.powi((s.log10() * 3.3) as i32);
    for tested in [&[1][..], &[1, 2][..]] {
        let base = run(tested, 1.0, 1.0, 1.0)?;
        let null = &base.perm.as_ref().unwrap().null;
        assert!(base.p_value > 0.01 && base.p_value < 0.99);
        for (s1, s2, sy) in scales {
            let label = format!("{tested:?} x1*{s1:e} x2*{s2:e} y*{sy:e}");
            let r = run(tested, s1, s2, sy)?;
            assert_eq!(r.p_value, base.p_value, "{label}");
            assert_eq!(r.perm.unwrap().failed, 0, "{label}");
            // An untested column keeps its scale: its own QR is not bit-equal.
            let s2 = if tested.contains(&2) { two(s2) } else { 1.0 };
            let r = run(tested, two(s1), s2, two(sy))?;
            assert!(&r.perm.unwrap().null == null, "{label}, powers of two");
        }
    }
    Ok(())
}

/// Ties of the observed statistic count in full. Tested column 0,1,0,1,…
/// against a confound that splits the rows in halves: with integer y each
/// draw's t orders as the sign of `q` times `q²/v`, two integers, so the count
/// is exact. `slope` 20000 is a near-perfect fit, t of 1e4 and more.
#[test]
fn permutation_counts_every_tie() -> Result<(), StatError> {
    use commonstats::resample::draw_permutation;
    for (n, slope) in [(8usize, 0i64), (24, 0), (8, 20_000), (24, 20_000)] {
        let h = n as i64 / 2;
        let x: Vec<f64> = (0..3 * n)
            .map(|i| match i / n {
                0 => 1.0,
                1 => (i % 2) as f64,
                _ => f64::from(i % n < n / 2),
            })
            .collect();
        for seed in 0..40u64 {
            let y: Vec<i64> = (0..n as u64)
                .map(|i| {
                    let noise = (i + 3) * (i + 2 * seed + 7) * 7919 % 1009 % 11;
                    slope * (i % 2) as i64 + noise as i64
                })
                .collect();
            let yf: Vec<f64> = y.iter().map(|&v| v as f64).collect();
            let b = 400;
            let m = Method::Permutation { n_perm: b, seed };
            let mut idx = vec![0u32; n];
            // h times the draw's residualised ±1 column: its product with y
            // and its sum of squares.
            let draws: Vec<(i64, i64)> = (0..b)
                .map(|d| {
                    draw_permutation(n, d, seed, &mut idx).unwrap();
                    let e: Vec<i64> = idx.iter().map(|&i| 2 * i64::from(i % 2) - 1).collect();
                    let (mut q, mut v) = (0, 0);
                    for (e, y) in e.chunks(n / 2).zip(y.chunks(n / 2)) {
                        let s: i64 = e.iter().sum();
                        for (e, y) in e.iter().zip(y) {
                            q += (h * e - s) * y;
                            v += (h * e - s) * (h * e - s);
                        }
                    }
                    (q, v)
                })
                .collect();
            let f = Ols::fit(&x, n, 3, &yf)?;
            for side in [Sidedness::Greater, Sidedness::Less, Sidedness::TwoSided] {
                let sq = |q: i64| match side {
                    Sidedness::Greater => q * q.abs(),
                    Sidedness::Less => -q * q.abs(),
                    Sidedness::TwoSided => q * q,
                };
                let (q0, v0) = draws[0];
                // v = 0: the draw lies in the span of the confound and fails.
                let count = draws
                    .iter()
                    .filter(|&&(q, v)| v == 0 || sq(q) * v0 >= sq(q0) * v)
                    .count();
                let r = f.test(OlsH::Columns(&[1]), side, m)?;
                assert_eq!(
                    r.p_value,
                    count as f64 / b as f64,
                    "n {n} slope {slope} seed {seed} {side:?}"
                );
            }
        }
    }
    Ok(())
}

#[derive(Deserialize)]
struct Large {
    kind: String,
    n: usize,
    seed: u64,
    beta: [f64; 4],
    x1_shift: f64,
    shift: f64,
    f: f64,
    partial_r2: f64,
    r_squared: f64,
}

/// The design (intercept, x1..x4) and y of a row of `htest_ols_large.json`, as
/// `gen_htest_ols_large` in scripts/gen_oracle.py draws them (`_lcg_ints`);
/// change together. Every value is exact in f64.
fn columns(c: &Large) -> (Vec<f64>, Vec<f64>) {
    let mut s = c.seed;
    let mut draws: Vec<f64> = (0..5 * c.n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((s >> 44) as f64 - 524_288.0) / 131_072.0
        })
        .collect();
    let e = draws.split_off(4 * c.n);
    draws[..c.n].iter_mut().for_each(|v| *v += c.x1_shift);
    let y = (0..c.n)
        .map(|i| {
            let fit: f64 = (0..4).map(|j| c.beta[j] * draws[j * c.n + i]).sum();
            fit + c.shift + e[i]
        })
        .collect();
    ([vec![1.0; c.n], draws].concat(), y)
}

/// A small effect in a large sample: F, partial R², Cohen's f² and the R² of a
/// design without effect against exact rational values, n = 1e3 to 1e5.
#[test]
fn small_effects_keep_their_digits_at_large_n() {
    let rows: Vec<Large> = load("htest_ols_large");
    assert_eq!(rows.len(), 18);
    for c in &rows {
        let (x, y) = columns(c);
        let o = Ols::fit(&x, c.n, 5, &y).unwrap();
        let h = OlsH::Columns(&[3, 4]);
        let f = o.test(h, Sidedness::Greater, Method::Analytic).unwrap();
        let es = |k| o.effect_size(h, k).unwrap().value;
        for (what, got, want) in [
            ("F", f.statistic, c.f),
            ("partial R²", es(EffectKind::PartialR2), c.partial_r2),
            (
                "f²",
                es(EffectKind::CohenF2),
                c.partial_r2 / (1.0 - c.partial_r2),
            ),
            ("R²", o.r_squared(), c.r_squared),
        ] {
            let tol = Tol {
                rel: 1e-12,
                abs: 0.0,
            };
            assert_close(&format!("{} n = {} {what}", c.kind, c.n), got, want, tol);
        }
    }
}

/// F and the effect sizes do not depend on the scales of `y` and the columns,
/// also where a coefficient (1e600, 1e-600) has no f64.
#[test]
fn partial_f_when_a_coefficient_leaves_the_f64_range() {
    let n = 20;
    let col = |m: usize| (0..n).map(move |i| ((i * i + m * i) % 7) as f64 + 0.1 * i as f64);
    let y: Vec<f64> = (0..n).map(|i| ((i * 5) % 9) as f64).collect();
    let fit = |sx: f64, sy: f64| {
        let x: Vec<f64> = (0..n)
            .map(|_| 1.0)
            .chain(col(3).chain(col(4)).map(|v| v * sx))
            .collect();
        let y: Vec<f64> = y.iter().map(|v| v * sy).collect();
        partials(&Ols::fit(&x, n, 3, &y).unwrap())
    };
    let base = fit(1.0, 1.0);
    for (sx, sy) in [
        (2f64.powi(-990), 2f64.powi(990)),
        (2f64.powi(990), 2f64.powi(-990)),
    ] {
        for (u, v) in fit(sx, sy).iter().zip(&base) {
            assert!(((u - v) / v).abs() <= 1e-14, "{sx:e} {sy:e}: {u} vs {v}");
        }
    }
}
