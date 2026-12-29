//! `linalg`.
use super::*;

fn mat_mul_t(x: &[f64], n: usize, p: usize, v: &[f64]) -> Vec<f64> {
    (0..p)
        .map(|j| (0..n).map(|i| x[j * n + i] * v[i]).sum())
        .collect()
}
fn norm(v: &[f64]) -> f64 {
    let m = v.iter().fold(0.0f64, |m, a| m.max(a.abs()));
    if m == 0.0 || !m.is_finite() {
        return m;
    }
    m * v.iter().map(|a| (a / m) * (a / m)).sum::<f64>().sqrt()
}

pub(super) fn linalg_fam(c: &mut Ctx) {
    let mut ms: Vec<(String, Vec<f64>, usize, usize)> = vec![];
    let col = |n: usize, f: &dyn Fn(usize) -> f64| (0..n).map(f).collect::<Vec<f64>>();
    let a6: Vec<f64> = [
        col(6, &|_| 1.0),
        col(6, &|i| i as f64),
        col(6, &|i| ((i * 5) % 7) as f64),
    ]
    .concat();
    ms.push(("ordinary 6×3".into(), a6.clone(), 6, 3));
    ms.push((
        "rank-deficient 6×3".into(),
        [
            col(6, &|_| 1.0),
            col(6, &|i| i as f64),
            col(6, &|i| i as f64 + 1.0),
        ]
        .concat(),
        6,
        3,
    ));
    ms.push((
        "zero column 6×3".into(),
        [col(6, &|_| 1.0), vec![0.0; 6], col(6, &|i| i as f64)].concat(),
        6,
        3,
    ));
    ms.push((
        "Hilbert 12×12".into(),
        (0..144)
            .map(|k| 1.0 / ((k / 12) + (k % 12) + 1) as f64)
            .collect(),
        12,
        12,
    ));
    ms.push((
        "columns × 1e-160".into(),
        a6.iter()
            .enumerate()
            .map(|(k, v)| if k >= 6 { v * 1e-160 } else { *v })
            .collect(),
        6,
        3,
    ));
    ms.push((
        "columns × 1e-200".into(),
        a6.iter()
            .enumerate()
            .map(|(k, v)| if k >= 6 { v * 1e-200 } else { *v })
            .collect(),
        6,
        3,
    ));
    ms.push((
        "columns × 1e300".into(),
        a6.iter()
            .enumerate()
            .map(|(k, v)| if k >= 6 { v * 1e300 } else { *v })
            .collect(),
        6,
        3,
    ));
    ms.push((
        "column × 1e140".into(),
        a6.iter()
            .enumerate()
            .map(|(k, v)| if k >= 12 { v * 1e140 } else { *v })
            .collect(),
        6,
        3,
    ));
    let mut nanm = a6.clone();
    nanm[4] = NAN;
    ms.push(("NaN entry".into(), nanm, 6, 3));
    let mut infm = a6.clone();
    infm[7] = INF;
    ms.push(("inf entry".into(), infm, 6, 3));
    ms.push(("0×0".into(), vec![], 0, 0));
    ms.push(("3×0".into(), vec![], 3, 0));
    ms.push(("2×3 (n < p)".into(), vec![1.0; 6], 2, 3));
    ms.push(("1×1 zero".into(), vec![0.0], 1, 1));
    ms.push(("1×1".into(), vec![5.0], 1, 1));
    ms.push((
        "square 3×3".into(),
        vec![4.0, 1.0, 2.0, 1.0, 5.0, 3.0, 2.0, 3.0, 6.0],
        3,
        3,
    ));
    let big = 2000;
    ms.push((
        "2000×5 random".into(),
        (0..5).flat_map(|j| data(big, 40 + j as u64)).collect(),
        big,
        5,
    ));
    for (name, x, n, p) in &ms {
        let (n, p) = (*n, *p);
        let ql = format!("qr(&{} /* {name} */, {n}, {p})", lits(x));
        cl(
            c,
            ql.clone(),
            || qr(x, n, p).map(|f| (f.n(), f.p(), f.xtx_inv())),
            |r| match r {
                Err(StatError::DomainError(_)) => (n >= p).then(|| "DomainError for n >= p".into()),
                Err(StatError::NonFinite(_)) => (n < p || x.iter().all(|v| v.is_finite()))
                    .then(|| "NonFinite for finite x or n < p".into()),
                Err(StatError::RankDeficient { .. }) => None,
                Err(e) => Some(format!("{e:?}")),
                Ok(_) if n < p || x.iter().any(|v| !v.is_finite()) => {
                    Some("Ok, documented error".into())
                }
                Ok((fnn, fp, _)) if (*fnn, *fp) != (n, p) => Some("n()/p() not echoed".into()),
                Ok((_, _, inv)) => {
                    if inv.len() != p * p {
                        return Some(format!("xtx_inv length {}", inv.len()));
                    }
                    // At columns × 1e-160 and 1e-200 the true (XᵀX)⁻¹ is beyond f64: ±∞ is
                    // the right answer there, NaN never is.
                    let beyond = name.contains("1e-160") || name.contains("1e-200");
                    if let Some(v) = inv
                        .iter()
                        .find(|v| if beyond { v.is_nan() } else { !v.is_finite() })
                    {
                        return Some(format!("non-finite xtx_inv entry {}", lit(*v)));
                    }
                    (0..p)
                        .flat_map(|i| (0..p).map(move |j| (i, j)))
                        .find(|&(i, j)| rel(inv[i * p + j], inv[j * p + i]) > 1e-12)
                        .map(|(i, j)| format!("xtx_inv not symmetric at ({i}, {j})"))
                }
            },
        );
        let Ok(mut f) = qr(x, n, p) else { continue };
        let lab = format!("{ql}.unwrap()");
        let y: Vec<f64> = (0..n).map(|i| ((i * 37) % 11) as f64 - 4.5).collect();
        cl(
            c,
            format!("{{ let mut y = y; {lab}.apply_qt(&mut y); f.apply_q(&mut y); y }}"),
            || {
                let mut z = y.clone();
                let a = f.apply_qt(&mut z);
                let nq = norm(&z);
                let b = f.apply_q(&mut z);
                (a, b, nq, z)
            },
            |(a, b, nq, z)| {
                if a.is_err() || b.is_err() {
                    return Some(format!("{a:?} {b:?}"));
                }
                let ny = norm(&y);
                if (nq - ny).abs() > 1e-13 * ny {
                    return Some(format!("‖Qᵀy‖ = {} vs ‖y‖ = {}", lit(*nq), lit(ny)));
                }
                let d: Vec<f64> = z.iter().zip(&y).map(|(a, b)| a - b).collect();
                (norm(&d) > 1e-13 * ny).then(|| format!("‖Q(Qᵀy) − y‖ = {}", lit(norm(&d))))
            },
        );
        cl(
            c,
            format!("{{ let mut r = y; {lab}.project_out(&mut r); Xᵀr }}"),
            || {
                let mut r = y.clone();
                f.project_out(&mut r).map(|_| (mat_mul_t(x, n, p, &r), r))
            },
            |r| match r {
                Err(e) => Some(format!("{e:?}")),
                Ok((xtr, _)) => {
                    let ny = norm(&y);
                    (0..p)
                        .find(|&j| {
                            xtr[j].abs()
                                > 1e-12 * norm(&x[j * n..(j + 1) * n]) * ny * (n as f64).sqrt()
                        })
                        .map(|j| format!("x_{j}ᵀr = {}", lit(xtr[j])))
                }
            },
        );
        // y = X·b_true: solve_ls recovers b_true (well conditioned) and the residual is small
        let bt: Vec<f64> = (0..p).map(|j| 1.0 + j as f64 * 0.5).collect();
        let yx: Vec<f64> = (0..n)
            .map(|i| (0..p).map(|j| x[j * n + i] * bt[j]).sum())
            .collect();
        let well = name.starts_with("ordinary")
            || name.starts_with("square")
            || name.starts_with("2000")
            || name.starts_with("1×1");
        cl(
            c,
            format!("{lab}.solve_ls(&(X·{}))", lits(&bt)),
            || f.solve_ls(&yx),
            |r| match r {
                Err(e) => Some(format!("{e:?}")),
                Ok(b) if b.iter().any(|v| !v.is_finite()) => {
                    Some(format!("non-finite coefficients {b:?}"))
                }
                Ok(b) => {
                    let res: Vec<f64> = (0..n)
                        .map(|i| (0..p).map(|j| x[j * n + i] * b[j]).sum::<f64>() - yx[i])
                        .collect();
                    let scale = norm(x) * norm(b) * (n as f64);
                    if norm(&res) > 1e-12 * scale {
                        Some(format!(
                            "residual {} (scale {})",
                            lit(norm(&res)),
                            lit(scale)
                        ))
                    } else if well && b.iter().zip(&bt).any(|(u, v)| rel(*u, *v) > 1e-10) {
                        Some(format!("{b:?} vs {bt:?}"))
                    } else {
                        None
                    }
                }
            },
        );
        if well {
            cl(
                c,
                format!("XᵀX · {lab}.xtx_inv()"),
                || f.xtx_inv(),
                |inv| {
                    let g: Vec<f64> = (0..p)
                        .flat_map(|i| (0..p).map(move |j| (i, j)))
                        .map(|(i, j)| (0..n).map(|k| x[i * n + k] * x[j * n + k]).sum())
                        .collect();
                    (0..p)
                        .flat_map(|i| (0..p).map(move |j| (i, j)))
                        .find(|&(i, j)| {
                            let e: f64 = (0..p).map(|k| g[i * p + k] * inv[k * p + j]).sum();
                            (e - if i == j { 1.0 } else { 0.0 }).abs() > 1e-10
                        })
                        .map(|(i, j)| format!("(XᵀX·inv)[{i}][{j}] off identity"))
                },
            );
        }
        cl(
            c,
            format!("{{ let mut f = {lab}; f.refactor(x)?; f.solve_ls(&y) }} == first solve"),
            || {
                let s1 = f.solve_ls(&y);
                let r = f.refactor(x);
                (s1, r, f.solve_ls(&y))
            },
            |(s1, r, s2)| {
                (r.is_err() || format!("{s1:?}") != format!("{s2:?}"))
                    .then(|| format!("{r:?}: {s1:?} vs {s2:?}"))
            },
        );
        let mut bad = x.clone();
        if !bad.is_empty() {
            bad[0] = NAN;
            cl(
                c,
                format!("{lab}.refactor(&[NaN, ..])"),
                || f.refactor(&bad),
                |r| {
                    (!matches!(r, Err(e) if is_nonfinite(e)))
                        .then(|| format!("{r:?}, documented NonFinite"))
                },
            );
        }
        cl(
            c,
            format!("{lab}.refactor(&[1.0])"),
            || f.refactor(&[1.0]),
            |r| {
                (n * p != 1 && !matches!(r, Err(e) if is_mismatch(e)))
                    .then(|| format!("{r:?}, documented MismatchedLengths"))
            },
        );
        cl(
            c,
            format!("{lab}.apply_qt(&mut [0.0; {}])", n + 1),
            || f.apply_qt(&mut vec![0.0; n + 1]),
            |r| (!matches!(r, Err(e) if is_mismatch(e))).then(|| format!("{r:?}")),
        );
    }

    // cholesky + triangular solves
    let g6 = gram(
        &(0..3)
            .flat_map(|i| a6[i * 6..(i + 1) * 6].to_vec())
            .collect::<Vec<_>>(),
        6,
    );
    let _ = g6;
    let xtx: Vec<f64> = (0..3)
        .flat_map(|i| (0..3).map(move |j| (i, j)))
        .map(|(i, j)| (0..6).map(|k| a6[i * 6 + k] * a6[j * 6 + k]).sum())
        .collect();
    let hil: Vec<f64> = (0..144)
        .map(|k| 1.0 / ((k / 12) + (k % 12) + 1) as f64)
        .collect();
    let chs: Vec<(String, Vec<f64>, usize)> = vec![
        ("[4, 2, 2, 10]".into(), vec![4.0, 2.0, 2.0, 10.0], 2),
        ("XᵀX of ordinary 6×3".into(), xtx, 3),
        ("Hilbert 12".into(), hil, 12),
        ("1e-300·I".into(), vec![1e-300, 0.0, 0.0, 1e-300], 2),
        ("1e300·I".into(), vec![1e300, 0.0, 0.0, 1e300], 2),
        ("5e-324·I".into(), vec![5e-324, 0.0, 0.0, 5e-324], 2),
        ("indefinite".into(), vec![1.0, 2.0, 2.0, 1.0], 2),
        ("zero".into(), vec![0.0; 4], 2),
        ("NaN".into(), vec![NAN, 0.0, 0.0, 1.0], 2),
        ("inf".into(), vec![1.0, INF, INF, 1.0], 2),
        ("upper garbage".into(), vec![4.0, 2.0, NAN, 10.0], 2),
        ("0×0".into(), vec![], 0),
    ];
    for (name, a, n) in &chs {
        let n = *n;
        let lab = format!("cholesky(&mut {} /* {name} */, {n})", lits(a));
        let mut l = a.clone();
        cl(
            c,
            lab.clone(),
            || cholesky(&mut l, n).map(|_| l.clone()),
            |r| match r {
                Err(StatError::NotPositiveDefinite { column }) => {
                    (*column >= n.max(1)).then(|| format!("column {column} out of range"))
                }
                Err(e) => Some(format!("{e:?}")),
                Ok(l) => {
                    if (0..n).any(|j| !(l[j * n + j] > 0.0 && l[j * n + j].is_finite())) {
                        return Some("diagonal not finite > 0".into());
                    }
                    if (0..n)
                        .flat_map(|j| (0..j).map(move |i| (i, j)))
                        .any(|(i, j)| l[j * n + i] != 0.0)
                    {
                        return Some("upper triangle not zeroed".into());
                    }
                    let amax = a
                        .iter()
                        .filter(|v| v.is_finite())
                        .fold(0.0f64, |m, v| m.max(v.abs()));
                    (0..n)
                        .flat_map(|i| (0..=i).map(move |j| (i, j)))
                        .find(|&(i, j)| {
                            let s: f64 = (0..n).map(|k| l[k * n + i] * l[k * n + j]).sum();
                            (s - a[j * n + i]).abs() > 1e-13 * amax * n as f64
                        })
                        .map(|(i, j)| format!("(LLᵀ)[{i}][{j}] != a"))
                }
            },
        );
        let mut l2 = a.clone();
        if cholesky(&mut l2, n).is_ok() && n > 0 {
            let xt: Vec<f64> = (0..n).map(|i| 1.0 + i as f64).collect();
            let b: Vec<f64> = (0..n)
                .map(|i| {
                    (0..n)
                        .map(|j| {
                            let (r, cc) = if i >= j { (i, j) } else { (j, i) };
                            a[cc * n + r] * xt[j]
                        })
                        .sum()
                })
                .collect();
            cl(
                c,
                format!(
                    "{{ let l = {lab}; solve_lower(&l, {n}, &mut b); solve_lower_t(&l, {n}, &mut b) }}"
                ),
                || {
                    let mut z = b.clone();
                    let r1 = solve_lower(&l2, n, &mut z);
                    let r2 = solve_lower_t(&l2, n, &mut z);
                    (r1, r2, z)
                },
                |(r1, r2, z)| {
                    if r1.is_err() || r2.is_err() {
                        return Some(format!("{r1:?} {r2:?}"));
                    }
                    let res: Vec<f64> = (0..n)
                        .map(|i| {
                            (0..n)
                                .map(|j| {
                                    let (r, cc) = if i >= j { (i, j) } else { (j, i) };
                                    a[cc * n + r] * z[j]
                                })
                                .sum::<f64>()
                                - b[i]
                        })
                        .collect();
                    (norm(&res) > 1e-11 * norm(&b))
                        .then(|| format!("residual {} for solution {z:?}", lit(norm(&res))))
                },
            );
        }
    }
    cl(
        c,
        "solve_lower(&[0.0, 1.0, 0.0, 1.0], 2, &mut [1.0, 1.0])".into(),
        || {
            let mut x = [1.0, 1.0];
            solve_lower(&[0.0, 1.0, 0.0, 1.0], 2, &mut x).map(|_| x)
        },
        |r| {
            note(format!(
                "QUESTION linalg: solve_lower with a zero diagonal -> {r:?} (no error documented)"
            ));
            None
        },
    );
    cl(
        c,
        "solve_lower(&[1.0; 4], 2, &mut [1.0; 3])".into(),
        || solve_lower(&[1.0; 4], 2, &mut [1.0; 3]),
        |r| (!matches!(r, Err(e) if is_mismatch(e))).then(|| format!("{r:?}")),
    );
    cl(
        c,
        "solve_lower_t(&[1.0; 3], 2, &mut [1.0; 2])".into(),
        || solve_lower_t(&[1.0; 3], 2, &mut [1.0; 2]),
        |r| (!matches!(r, Err(e) if is_mismatch(e))).then(|| format!("{r:?}")),
    );
    cl(
        c,
        "cholesky(&mut [1.0; 3], 2)".into(),
        || cholesky(&mut [1.0; 3], 2),
        |r| (!matches!(r, Err(e) if is_mismatch(e))).then(|| format!("{r:?}")),
    );

    // gram: fixed summation order, so a plain loop in the same order matches bit for bit
    let gs: Vec<(Vec<f64>, usize)> = vec![
        (vec![1.0, 2.0, 3.0, 4.0], 2),
        (vec![], 0),
        (vec![1.0], 0),
        (vec![], 3),
        (vec![1.0, 2.0, 3.0], 2),
        (vec![1.0, NAN, INF, 2.0], 2),
        (vec![1e200, 1e200, 1e-200, 1.0], 2),
        (data(17 * 5, 50), 5),
        (data(9 * 3, 51), 3),
        (data(8 * 4, 52), 4),
    ];
    for (v, m) in &gs {
        let m = *m;
        cl(
            c,
            format!("gram(&{}, {m})", lits(v)),
            || gram(v, m),
            |r| {
                if m == 0 {
                    return match r {
                        Ok(g) => (!g.is_empty()).then(|| "m = 0 gave a non-empty matrix".into()),
                        Err(e) => (!v.is_empty() && is_domain(e))
                            .then_some(())
                            .is_none()
                            .then(|| format!("{e:?}")),
                    };
                }
                if v.len() % m != 0 {
                    return (!matches!(r, Err(e) if is_domain(e)))
                        .then(|| format!("{r:?}, documented DomainError"));
                }
                let g = match r {
                    Ok(g) => g,
                    Err(e) => return Some(format!("{e:?}")),
                };
                let k = v.len() / m;
                let want: Vec<f64> = (0..m * m)
                    .map(|ij| {
                        let (a, b) = (ij / m, ij % m);
                        let (a, b) = if a >= b { (a, b) } else { (b, a) };
                        let mut s = 0.0;
                        for t in 0..k {
                            s += v[t * m + a] * v[t * m + b];
                        }
                        s
                    })
                    .collect();
                if g.len() != m * m {
                    return Some(format!("length {}", g.len()));
                }
                g.iter()
                    .zip(&want)
                    .position(|(a, b)| a.to_bits() != b.to_bits() && !(a.is_nan() && b.is_nan()))
                    .map(|i| format!("entry {i}: {} vs in-order sum {}", lit(g[i]), lit(want[i])))
            },
        );
    }
}
