//! `transform`.
use super::*;

/// The outputs of a transform at the non-NaN inputs, when it gave one output
/// per input with NaN exactly at the NaN inputs.
fn kept_positions(x: &[f64], v: &[f64]) -> Result<Vec<f64>, String> {
    if v.len() != x.len() {
        return Err(format!("length {} != input length {}", v.len(), x.len()));
    }
    if let Some(i) = (0..x.len()).find(|&i| v[i].is_nan() != x[i].is_nan()) {
        return Err(format!(
            "element {i}: {} for input {}",
            lit(v[i]),
            lit(x[i])
        ));
    }
    Ok(v.iter().copied().filter(|r| !r.is_nan()).collect())
}

pub(super) fn transform_fam(c: &mut Ctx) {
    let mut ss = slices();
    ss.push(vec![0.0, -0.0, 0.0, 1.0]);
    ss.push(vec![3.0, 1.0, 3.0, 2.0, 1.0, 3.0]);
    ss.push(vec![-NAN, 1.0, INF, INF, f64::NEG_INFINITY]);
    for x in &ss {
        let fin: Vec<f64> = x.iter().copied().filter(|v| !v.is_nan()).collect();
        let m = fin.len();
        let mut all = vec![];
        for t in [
            Ties::Average,
            Ties::Min,
            Ties::Max,
            Ties::Dense,
            Ties::Ordinal,
        ] {
            all.push(rank(x, t));
            cl(
                c,
                format!("rank(&{}, Ties::{t:?})", lits(x)),
                || rank(x, t),
                |r| match r.as_ref().map(|full| kept_positions(x, full)) {
                    Err(StatError::EmptyInput) => (!x.is_empty()).then(|| "EmptyInput".into()),
                    Err(e) => Some(format!("{e:?}")),
                    Ok(Err(msg)) => Some(msg),
                    Ok(Ok(v)) if v.iter().any(|r| !(*r >= 1.0 && *r <= m as f64)) => {
                        Some("rank outside [1, m]".into())
                    }
                    Ok(Ok(v)) => {
                        // order: a smaller value never gets a larger rank
                        for i in 0..m {
                            for j in 0..m.min(200) {
                                if fin[i] < fin[j] && v[i] >= v[j] {
                                    return Some(format!(
                                        "{} < {} but rank {} >= {}",
                                        lit(fin[i]),
                                        lit(fin[j]),
                                        lit(v[i]),
                                        lit(v[j])
                                    ));
                                }
                            }
                        }
                        match t {
                            Ties::Average => {
                                (rel(v.iter().sum::<f64>(), m as f64 * (m + 1) as f64 / 2.0)
                                    > 1e-12)
                                    .then(|| "average ranks do not sum to m(m+1)/2".into())
                            }
                            Ties::Ordinal => {
                                let mut s = v.clone();
                                s.sort_by(f64::total_cmp);
                                s.iter()
                                    .enumerate()
                                    .any(|(i, r)| *r != (i + 1) as f64)
                                    .then(|| "ordinal ranks not a permutation of 1..m".into())
                            }
                            Ties::Dense => {
                                let mut d = fin.clone();
                                d.sort_by(f64::total_cmp);
                                d.dedup_by(|a, b| a == b);
                                (v.iter().cloned().fold(0.0, f64::max) != d.len() as f64).then(
                                    || format!("dense max rank != {} distinct values", d.len()),
                                )
                            }
                            _ => None,
                        }
                    }
                },
            );
        }
        if let (Ok(a), Ok(mn), Ok(mx)) = (&all[0], &all[1], &all[2]) {
            cl(
                c,
                format!("rank(&{}, Min) <= Average <= Max", lits(x)),
                || (a.clone(), mn.clone(), mx.clone()),
                |(a, mn, mx)| {
                    (0..a.len())
                        .find(|&i| !a[i].is_nan() && !(mn[i] <= a[i] && a[i] <= mx[i]))
                        .map(|i| {
                            format!("element {i}: {} {} {}", lit(mn[i]), lit(a[i]), lit(mx[i]))
                        })
                },
            );
        }
        cl(
            c,
            format!("normal_scores(&{})", lits(x)),
            || normal_scores(x),
            |r| match r.as_ref().map(|full| kept_positions(x, full)) {
                Ok(Err(msg)) => Some(msg),
                Ok(Ok(v)) if v.iter().any(|z| !z.is_finite()) => Some("non-finite score".into()),
                Ok(Ok(v)) => {
                    let mut s = v.clone();
                    s.sort_by(f64::total_cmp);
                    // antisymmetry of the sorted scores holds only without ties (tied values share an average rank)
                    let mut xs: Vec<f64> = x.iter().copied().filter(|v| !v.is_nan()).collect();
                    xs.sort_by(f64::total_cmp);
                    if xs.windows(2).any(|w| w[0] == w[1]) {
                        return None;
                    }
                    (0..m).find(|&i| s[i] != -s[m - 1 - i]).map(|i| {
                        format!("not antisymmetric: {} vs {}", lit(s[i]), lit(s[m - 1 - i]))
                    })
                }
                Err(_) => None,
            },
        );
    }

    // Box-Cox and Yeo-Johnson over λ
    let lams = [
        0.0,
        1e-300,
        -1e-300,
        1.0,
        -1.0,
        0.5,
        2.0,
        2.0 - 1e-16,
        2.0 + 1e-15,
        1e300,
        -1e300,
        NAN,
        INF,
        f64::NEG_INFINITY,
    ];
    let bc_sets: Vec<Vec<f64>> = vec![
        vec![1.0, 2.0, 3.0],
        vec![1e-300, 1.0, 1e300],
        vec![5e-324, f64::MAX],
        vec![1.0, INF],
        vec![0.0, 1.0],
        vec![-1.0, 2.0],
        vec![NAN, 2.0],
        vec![f64::NEG_INFINITY, 1.0],
        vec![1.0 + 1e-15, 1.0, 1.0 - 1e-15],
    ];
    for x in &bc_sets {
        let mut sorted: Vec<f64> = x.iter().copied().filter(|v| !v.is_nan()).collect();
        sorted.sort_by(f64::total_cmp);
        let bad_in = sorted.iter().any(|v| *v <= 0.0);
        for &l in &lams {
            let bad_in = bad_in || !l.is_finite();
            cl(
                c,
                format!("box_cox(&{}, {})", lits(&sorted), lit(l)),
                || box_cox(&sorted, l),
                |r| match r {
                    Err(e) if bad_in => (!is_domain(e)).then(|| format!("wrong error {e:?}")),
                    Err(e) => Some(format!("{e:?}")),
                    Ok(_) if bad_in => Some("Ok with x <= 0 or a non-finite lambda".into()),
                    Ok(v) if v.iter().any(|y| y.is_nan()) => Some(format!("NaN output {v:?}")),
                    Ok(v) => nondecr(v),
                },
            );
            cl(
                c,
                format!("yeo_johnson(&{}, {})", lits(&sorted), lit(l)),
                || yeo_johnson(&sorted, l),
                |r| match r {
                    Err(e) if !l.is_finite() => {
                        (!is_domain(e)).then(|| format!("wrong error {e:?}"))
                    }
                    Err(e) => Some(format!("{e:?}")),
                    Ok(_) if !l.is_finite() => Some("Ok with a non-finite lambda".into()),
                    Ok(v) if v.iter().any(|y| y.is_nan()) => Some(format!("NaN output {v:?}")),
                    Ok(v) => nondecr(v).or_else(|| {
                        v.iter()
                            .zip(&sorted)
                            .find(|(y, x)| (**y > 0.0) != (**x > 0.0) && **x != 0.0)
                            .map(|(y, x)| format!("sign of yj({}) = {}", lit(*x), lit(*y)))
                    }),
                },
            );
        }
        if !bad_in {
            // continuity at λ = 0: (x^λ − 1)/λ → ln x
            cl(
                c,
                format!("box_cox(&{}, 1e-300) vs ln x", lits(&sorted)),
                || box_cox(&sorted, 1e-300),
                |r| match r {
                    Ok(v) => v
                        .iter()
                        .zip(&sorted)
                        .find(|(y, x)| {
                            x.is_finite() && (**y - x.ln()).abs() > 1e-12 * x.ln().abs().max(1e-300)
                        })
                        .map(|(y, x)| {
                            format!("x = {}: {} vs ln x = {}", lit(*x), lit(*y), lit(x.ln()))
                        }),
                    Err(_) => None,
                },
            );
        }
        cl(
            c,
            format!("yeo_johnson(&{}, 2.0 - 1e-16) vs λ = 2", lits(&sorted)),
            || (yeo_johnson(&sorted, 2.0 - 1e-16), yeo_johnson(&sorted, 2.0)),
            |(a, b)| match (a, b) {
                (Ok(a), Ok(b)) => a
                    .iter()
                    .zip(b)
                    .zip(&sorted)
                    .find(|((u, v), x)| **x < 0.0 && x.is_finite() && rel(**u, **v) > 1e-10)
                    .map(|((u, v), x)| format!("x = {}: {} vs {}", lit(*x), lit(*u), lit(*v))),
                _ => None,
            },
        );
    }

    // quantile_normalize
    let mats: Vec<Vec<Vec<f64>>> = vec![
        vec![],
        vec![vec![]],
        vec![vec![], vec![]],
        vec![vec![1.0, 2.0], vec![1.0]],
        vec![vec![3.0, 1.0, 2.0]],
        vec![
            vec![5.0, 2.0, 3.0, 4.0],
            vec![4.0, 1.0, 4.0, 2.0],
            vec![3.0, 4.0, 6.0, 8.0],
        ],
        vec![vec![1.0, NAN, 3.0], vec![2.0, 5.0, NAN]],
        vec![vec![NAN, NAN, NAN], vec![2.0, 5.0, 1.0]],
        vec![vec![2.0, f64::NEG_INFINITY, 3.0], vec![0.0, 5.0, 7.0]],
        vec![vec![INF, f64::NEG_INFINITY, INF], vec![1.0, 2.0, 3.0]],
        vec![vec![INF, INF], vec![INF, f64::NEG_INFINITY]],
        vec![vec![f64::MAX, 1.0], vec![f64::MAX, 2.0]],
        vec![vec![-f64::MAX, f64::MAX, 0.0], vec![1.0, 2.0, 3.0]],
        vec![vec![1.0], vec![2.0]],
        vec![data(2000, 21), data(2000, 22), data(2000, 23)],
    ];
    for mtx in &mats {
        let cols: Vec<&[f64]> = mtx.iter().map(|v| v.as_slice()).collect();
        let has_inf = mtx.iter().flatten().any(|v| v.is_infinite());
        for inf in [Infinities::AsMissing, Infinities::AsExtremes] {
            let ql = format!(
                "quantile_normalize(&[{}], Infinities::{inf:?})",
                mtx.iter()
                    .map(|v| format!("&{}", lits(v)))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            cl(
                c,
                ql,
                || quantile_normalize(&cols, inf),
                |r| {
                    if mtx.is_empty() {
                        return (!matches!(r, Err(StatError::EmptyInput)))
                            .then(|| format!("{r:?}, documented EmptyInput"));
                    }
                    if mtx.iter().any(|v| v.len() != mtx[0].len()) {
                        return (!matches!(r, Err(e) if is_mismatch(e)))
                            .then(|| format!("{r:?}, documented MismatchedLengths"));
                    }
                    let out = match r {
                        Ok(o) => o,
                        Err(e) => return Some(format!("{e:?}")),
                    };
                    if out.len() != mtx.len()
                        || out.iter().zip(mtx).any(|(a, b)| a.len() != b.len())
                    {
                        return Some("shape changed".into());
                    }
                    // documented: AsExtremes with no finite target position gives NaN for the finite values
                    let no_target = inf == Infinities::AsExtremes
                        && mtx.iter().flatten().any(|v| v.is_infinite());
                    for (o, i) in out.iter().zip(mtx) {
                        for (a, b) in o.iter().zip(i) {
                            if b.is_nan() && !a.is_nan() {
                                return Some(format!("NaN input became {}", lit(*a)));
                            }
                            if b.is_infinite() && a != b {
                                return Some(format!("{} input became {}", lit(*b), lit(*a)));
                            }
                            if b.is_finite() && !a.is_finite() && !(no_target && a.is_nan()) {
                                return Some(format!(
                                    "finite input {} became {}",
                                    lit(*b),
                                    lit(*a)
                                ));
                            }
                        }
                        for p in 0..i.len() {
                            for q in 0..i.len().min(200) {
                                if i[p].is_finite()
                                    && i[q].is_finite()
                                    && i[p] < i[q]
                                    && o[p] > o[q]
                                {
                                    return Some(format!(
                                        "order broken: {} < {} but {} > {}",
                                        lit(i[p]),
                                        lit(i[q]),
                                        lit(o[p]),
                                        lit(o[q])
                                    ));
                                }
                            }
                        }
                    }
                    None
                },
            );
        }
        if !has_inf && !mtx.is_empty() && mtx.iter().all(|v| v.len() == mtx[0].len()) {
            cl(
                c,
                format!(
                    "quantile_normalize(&[..{} columns], AsMissing) == AsExtremes without infinities",
                    mtx.len()
                ),
                || {
                    (
                        quantile_normalize(&cols, Infinities::AsMissing),
                        quantile_normalize(&cols, Infinities::AsExtremes),
                    )
                },
                |(a, b)| {
                    (format!("{a:?}") != format!("{b:?}")).then(|| {
                        "conventions differ without infinities (documented bit-identical)".into()
                    })
                },
            );
        }
    }

    // quantile_map
    let n01 = Normal::new(0.0, 1.0).unwrap();
    let e1 = Exponential::new(1.0).unwrap();
    let b55 = Beta::new(0.5, 0.5).unwrap();
    let c01 = Cauchy::new(0.0, 1.0).unwrap();
    let xs = [
        f64::NEG_INFINITY,
        -1e300,
        -37.0,
        -1.0,
        0.0,
        1.0,
        37.0,
        1e300,
        INF,
        NAN,
    ];
    macro_rules! qmaps {
        ($d:expr, $dn:expr) => {
            for &x in &xs {
                cl(
                    c,
                    format!(
                        "quantile_map({}, &{}, &Normal::new(0.0, 1.0)?)",
                        lit(x),
                        $dn
                    ),
                    || quantile_map(x, &$d, &n01),
                    |r| match r {
                        Err(e) => (!x.is_nan()).then(|| format!("Err({e:?}) for x = {}", lit(x))),
                        Ok(v) => v.is_nan().then(|| "Ok(NaN)".into()),
                    },
                );
            }
        };
    }
    qmaps!(n01, "Normal::new(0.0, 1.0)?");
    qmaps!(e1, "Exponential::new(1.0)?");
    qmaps!(b55, "Beta::new(0.5, 0.5)?");
    qmaps!(c01, "Cauchy::new(0.0, 1.0)?");
    for x in [-37.0, -8.0, -1.0, 0.0, 1e-300, 1.0, 8.0] {
        cl(
            c,
            format!(
                "quantile_map({}, &Normal::new(0.0, 1.0)?, &Normal::new(0.0, 1.0)?)",
                lit(x)
            ),
            || quantile_map(x, &n01, &n01),
            move |r| match r {
                Ok(v) => (rel(*v, x) > 1e-14 && (*v - x).abs() > 1e-300)
                    .then(|| format!("{} vs {}", lit(*v), lit(x))),
                Err(e) => Some(format!("{e:?}")),
            },
        );
    }
}
