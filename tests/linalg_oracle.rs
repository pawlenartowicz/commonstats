//! `linalg` against outside references (`scripts/gen_oracle.py linalg`):
//! QR least squares against `numpy.linalg.lstsq` and the NIST StRD certified
//! values; Cholesky against `numpy.linalg.cholesky` and
//! `scipy.linalg.cho_solve`; the Gram matrix against numpy `D @ D.T`. faer
//! (dev-dependency) is a second oracle on the same inputs.
use commonstats::StatError;
use commonstats::linalg::{cholesky, gram, qr, solve_lower, solve_lower_t};
use serde::Deserialize;

const EPS: f64 = f64::EPSILON;

#[derive(Deserialize)]
struct Fixture {
    lstsq: Vec<Lstsq>,
    cholesky: Vec<Chol>,
    gram: Vec<Gram>,
}

#[derive(Deserialize)]
struct Lstsq {
    n: usize,
    p: usize,
    x: Vec<f64>,
    y: Vec<f64>,
    coef: Vec<f64>,
}

#[derive(Deserialize)]
struct Chol {
    n: usize,
    l: Option<Vec<f64>>,
    diag: Vec<f64>,
    rhs: Vec<f64>,
    x: Vec<f64>,
}

#[derive(Deserialize)]
struct Gram {
    m: usize,
    vectors: Vec<f64>,
    g: Vec<f64>,
}

#[derive(Deserialize)]
struct Nist {
    name: String,
    n: usize,
    p: usize,
    x: Vec<f64>,
    y: Vec<f64>,
    coef: Vec<f64>,
    se: Vec<f64>,
    r_coef: Vec<Option<f64>>,
    r_se: Vec<Option<f64>>,
}

fn load<T: serde::de::DeserializeOwned>(name: &str) -> T {
    let p = format!("{}/tests/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// `A = B B' + n·I` with `B[i][j] = ((7i + 13j) mod 17) − 8`, exact in f64.
/// Mirrors `spd_pattern` in `scripts/gen_oracle.py` — change together.
fn spd(n: usize) -> Vec<f64> {
    let b = |i: usize, j: usize| (((7 * i + 13 * j) % 17) as f64) - 8.0;
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let s: f64 = (0..n).map(|k| b(i, k) * b(j, k)).sum();
            a[i + j * n] = s + if i == j { n as f64 } else { 0.0 };
        }
    }
    a
}

#[test]
fn least_squares_matches_numpy() {
    let f: Fixture = load("linalg");
    let (mut worst_coef, mut worst_orth) = (0.0f64, 0.0f64);
    for c in &f.lstsq {
        let q = qr(&c.x, c.n, c.p).unwrap();
        let b = q.solve_ls(&c.y).unwrap();
        for (got, want) in b.iter().zip(&c.coef) {
            worst_coef = worst_coef.max((got - want).abs() / want.abs().max(1.0));
        }
        let mut r = c.y.clone();
        q.project_out(&mut r).unwrap();
        // ‖X'r‖ / (n ε ‖X‖_F ‖y‖)
        let xtr: Vec<f64> =
            c.x.chunks_exact(c.n)
                .map(|col| col.iter().zip(&r).map(|(a, b)| a * b).sum())
                .collect();
        let bound = c.n as f64 * EPS * norm(&c.x) * norm(&c.y);
        worst_orth = worst_orth.max(norm(&xtr) / bound);
    }
    // Measured 2026-12-05: 9.1e-15 and 7.1e-3.
    assert!(worst_coef <= 1e-13, "coef rel {worst_coef:e}");
    assert!(worst_orth <= 0.1, "orthogonality ratio {worst_orth:e}");
    assert_eq!(f.lstsq.len(), 11);
}

#[test]
fn cholesky_matches_numpy() {
    let f: Fixture = load("linalg");
    let (mut worst_l, mut worst_rec, mut worst_x) = (0.0f64, 0.0f64, 0.0f64);
    for c in &f.cholesky {
        let n = c.n;
        let a = spd(n);
        let mut l = a.clone();
        cholesky(&mut l, n).unwrap();
        let want_l = c.l.clone().unwrap_or_default();
        for (j, &d) in c.diag.iter().enumerate() {
            worst_l = worst_l.max((l[j + j * n] - d).abs() / d);
        }
        for (got, want) in l.iter().zip(&want_l) {
            worst_l = worst_l.max((got - want).abs() / c.diag[0]);
        }
        // ‖LL' − A‖_F / (n ε ‖A‖_F)
        let mut diff = 0.0;
        for i in 0..n {
            for j in 0..n {
                let s: f64 = (0..n).map(|k| l[i + k * n] * l[j + k * n]).sum();
                diff += (s - a[i + j * n]).powi(2);
            }
        }
        worst_rec = worst_rec.max(diff.sqrt() / (n as f64 * EPS * norm(&a)));
        let mut x = c.rhs.clone();
        solve_lower(&l, n, &mut x).unwrap();
        solve_lower_t(&l, n, &mut x).unwrap();
        for (got, want) in x.iter().zip(&c.x) {
            worst_x = worst_x.max((got - want).abs() / want.abs().max(1.0));
        }
    }
    // Measured 2026-12-05: 7.6e-15, 0.98 and 1.7e-12.
    assert!(worst_l <= 1e-13, "L rel {worst_l:e}");
    assert!(worst_rec <= 2.0, "reconstruction ratio {worst_rec:e}");
    assert!(worst_x <= 1e-11, "solve rel {worst_x:e}");
    assert_eq!(f.cholesky.len(), 6);
}

#[test]
fn gram_matches_numpy() {
    let f: Fixture = load("linalg");
    let mut worst = 0.0f64;
    for c in &f.gram {
        let g = gram(&c.vectors, c.m).unwrap();
        let count = c.vectors.len() / c.m;
        let scale = count as f64 * EPS * c.vectors.iter().map(|v| v * v).sum::<f64>();
        for (got, want) in g.iter().zip(&c.g) {
            worst = worst.max((got - want).abs() / scale);
        }
    }
    // Measured 2026-12-05: 9.8e-3.
    assert!(worst <= 0.1, "gram ratio {worst:e}");
    assert_eq!(f.gram.len(), 2);
}

/// Log relative error, `−log10(|got − want| / |want|)`, capped at 15 (the
/// certified digits); absolute when `want` is 0.
fn lre(got: f64, want: f64) -> f64 {
    let e = if want == 0.0 {
        (got - want).abs()
    } else {
        ((got - want) / want).abs()
    };
    if e == 0.0 {
        15.0
    } else {
        (-e.log10()).min(15.0)
    }
}

/// Coefficients and SEs reach the certified values to within 1.5 digits
/// of R's `lm` on the same design, set by set (the weakest coefficient and
/// the weakest SE of each set). Measured 2026-12-05, ours vs R, coefficients:
/// Norris 12.5/12.3, Pontius 13.1/12.0, NoInt1 14.7/14.7, NoInt2 15/15,
/// Longley 13.0/12.9, Wampler1 8.9/9.3, Wampler2 12.5/13.8, Wampler3 9.4/9.5,
/// Wampler4 7.9/8.1, Wampler5 5.8/6.1. Filip is rank deficient at R's
/// `tol = 1e-7`: R reports its `x^10` coefficient as `NA`.
#[test]
fn nist_strd_certified_values() {
    let sets: Vec<Nist> = load("linalg_nist");
    let min_lre = |got: &[f64], want: &[f64]| {
        got.iter()
            .zip(want)
            .map(|(g, w)| lre(*g, *w))
            .fold(15.0, f64::min)
    };
    let mut checked = 0;
    for s in sets.iter().filter(|s| s.name != "Filip") {
        let q = qr(&s.x, s.n, s.p).unwrap();
        let b = q.solve_ls(&s.y).unwrap();
        let mut r = s.y.clone();
        q.project_out(&mut r).unwrap();
        let sigma = (r.iter().map(|v| v * v).sum::<f64>() / (s.n - s.p) as f64).sqrt();
        let inv = q.xtx_inv();
        let se: Vec<f64> = (0..s.p).map(|j| sigma * inv[j + j * s.p].sqrt()).collect();
        let r_coef: Vec<f64> = s.r_coef.iter().map(|v| v.unwrap()).collect();
        let r_se: Vec<f64> = s.r_se.iter().map(|v| v.unwrap()).collect();
        for (what, ours, theirs) in [
            ("coef", min_lre(&b, &s.coef), min_lre(&r_coef, &s.coef)),
            ("se", min_lre(&se, &s.se), min_lre(&r_se, &s.se)),
        ] {
            assert!(
                ours >= theirs - 1.5,
                "{} {what}: LRE {ours:.1} vs R {theirs:.1}",
                s.name
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 20);
    let filip = sets.iter().find(|s| s.name == "Filip").unwrap();
    assert!(filip.r_coef[10].is_none());
    assert_eq!(
        qr(&filip.x, filip.n, filip.p).unwrap_err(),
        StatError::RankDeficient { column: 10 }
    );
}

/// faer 0.24 as a second oracle: its Householder QR least squares, its
/// Cholesky (`llt`) and `D' D`, on the fixture's inputs, held to the
/// tolerances of the numpy checks above.
#[test]
fn faer_agrees() {
    use faer::linalg::solvers::SolveLstsq;
    use faer::{Mat, Side};
    let f: Fixture = load("linalg");
    let mut checked = 0;
    for c in &f.lstsq {
        let a = Mat::from_fn(c.n, c.p, |i, j| c.x[i + j * c.n]);
        let y = Mat::from_fn(c.n, 1, |i, _| c.y[i]);
        let want = a.qr().solve_lstsq(&y);
        let got = qr(&c.x, c.n, c.p).unwrap().solve_ls(&c.y).unwrap();
        for (j, g) in got.iter().enumerate() {
            let w = want[(j, 0)];
            assert!(
                (g - w).abs() <= 1e-13 * w.abs().max(1.0),
                "lstsq {}x{}",
                c.n,
                c.p
            );
        }
        checked += 1;
    }
    for c in &f.cholesky {
        let n = c.n;
        let a = spd(n);
        let fa = Mat::from_fn(n, n, |i, j| a[i + j * n]);
        let llt = fa.llt(Side::Lower).unwrap();
        let want = llt.L();
        let mut l = a.clone();
        cholesky(&mut l, n).unwrap();
        for j in 0..n {
            for i in j..n {
                let w = want[(i, j)];
                assert!(
                    (l[i + j * n] - w).abs() <= 1e-13 * c.diag[0],
                    "chol n={n} ({i}, {j})"
                );
            }
        }
        checked += 1;
    }
    for c in &f.gram {
        let count = c.vectors.len() / c.m;
        let d = Mat::from_fn(c.m, count, |i, j| c.vectors[i + j * c.m]);
        let want = &d * d.transpose();
        let g = gram(&c.vectors, c.m).unwrap();
        let scale = count as f64 * EPS * c.vectors.iter().map(|v| v * v).sum::<f64>();
        for i in 0..c.m {
            for j in 0..c.m {
                assert!(
                    (g[i + j * c.m] - want[(i, j)]).abs() <= 0.1 * scale,
                    "gram m={}",
                    c.m
                );
            }
        }
        checked += 1;
    }
    assert_eq!(checked, 19);
}
