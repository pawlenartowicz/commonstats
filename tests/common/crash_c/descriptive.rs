//! `descriptive`.
use super::*;

pub(super) fn descriptive_fam(c: &mut Ctx) {
    let mut ss = slices();
    ss.push(vec![0.0, -0.0]);
    ss.push(vec![-0.0, 0.0]);
    ss.push(vec![1e16, 1.0, -1e16]);
    for x in &ss {
        let l = lits(x);
        let nn: Vec<f64> = x.iter().copied().filter(|v| !v.is_nan()).collect();
        // NaN in the data propagates: every statistic of it is NaN.
        let has_nan = nn.len() != x.len();
        let empty_chk = |r: &Result<f64, StatError>| -> Option<String> {
            match r {
                Err(StatError::EmptyInput) => {
                    (!x.is_empty()).then(|| "EmptyInput for non-empty".into())
                }
                Err(e) => Some(format!("{e:?}")),
                Ok(v) if has_nan => {
                    (!v.is_nan()).then(|| format!("{} with NaN in the data", lit(*v)))
                }
                Ok(_) => None,
            }
        };
        cl(
            c,
            format!("count(&{l})"),
            || count(x),
            |&n| (n != x.len()).then(|| format!("{n} vs {}", x.len())),
        );
        cl(
            c,
            format!("sum(&{l})"),
            || sum(x),
            |&s| {
                if has_nan {
                    return (!s.is_nan()).then(|| format!("{} with NaN in the data", lit(s)));
                }
                // finite inputs here are exactly summable in double-double
                if nn.iter().any(|v| v.is_infinite()) || nn.iter().any(|v| v.abs() > 1e299) {
                    return None;
                }
                let (mut hi, mut lo) = (0.0f64, 0.0f64);
                for &v in &nn {
                    let t = hi + v;
                    lo += if hi.abs() >= v.abs() {
                        (hi - t) + v
                    } else {
                        (v - t) + hi
                    };
                    hi = t;
                }
                (rel(s, hi + lo) > 2.0 * EPS).then(|| format!("{} vs {}", lit(s), lit(hi + lo)))
            },
        );
        cl(
            c,
            format!("min(&{l})"),
            || min(x),
            |r| {
                empty_chk(r).or_else(|| match r {
                    Ok(v) if !has_nan => (*v != nn.iter().cloned().fold(INF, f64::min))
                        .then(|| format!("{} not the minimum", lit(*v))),
                    _ => None,
                })
            },
        );
        cl(
            c,
            format!("max(&{l})"),
            || max(x),
            |r| {
                empty_chk(r).or_else(|| match r {
                    Ok(v) if !has_nan => (*v
                        != nn.iter().cloned().fold(f64::NEG_INFINITY, f64::max))
                    .then(|| format!("{} not the maximum", lit(*v))),
                    _ => None,
                })
            },
        );
        cl(
            c,
            format!("range(&{l})"),
            || range(x),
            |r| {
                empty_chk(r).or_else(|| match r {
                    Ok(v) if !has_nan && !(*v >= 0.0) && !(nn.iter().any(|v| v.is_infinite())) => {
                        Some(format!("range {}", lit(*v)))
                    }
                    _ => None,
                })
            },
        );
        cl(
            c,
            format!("nan::complete(&{l})"),
            || nan::complete(x),
            |r| match r {
                Ok(v) => (v.len() != nn.len()
                    || v.iter().zip(&nn).any(|(a, b)| a.to_bits() != b.to_bits()))
                .then(|| "not the non-NaN values in order".into()),
                Err(StatError::EmptyInput) => (!x.is_empty()).then(|| "EmptyInput".into()),
                Err(StatError::AllNaN) => (!nn.is_empty()).then(|| "AllNaN".into()),
                Err(e) => Some(format!("{e:?}")),
            },
        );
        cl(
            c,
            format!("(var(&{l}, Ddof::Population), var(&{l}, Ddof::Sample))"),
            || {
                (
                    var(x, Ddof::Population),
                    var(x, Ddof::Sample),
                    sd(x, Ddof::Population),
                )
            },
            |(p, s, sp)| match (p, s, sp) {
                (Ok(p), Ok(s), Ok(sp)) if has_nan => (!(p.is_nan() && s.is_nan() && sp.is_nan()))
                    .then(|| format!("{} {} {} with NaN in the data", lit(*p), lit(*s), lit(*sp))),
                (Ok(p), Ok(s), Ok(sp)) => {
                    let n = nn.len() as f64;
                    if !(*p >= 0.0) && !p.is_nan() {
                        Some(format!("negative variance {}", lit(*p)))
                    } else if p.is_finite() && s.is_finite() && rel(*p, s * (n - 1.0) / n) > 1e-14 {
                        Some(format!(
                            "population {} vs sample·(n−1)/n {}",
                            lit(*p),
                            lit(s * (n - 1.0) / n)
                        ))
                    } else if p.is_finite() && rel(sp * sp, *p) > 1e-14 && (sp * sp).is_normal() {
                        Some(format!("sd² {} vs var {}", lit(sp * sp), lit(*p)))
                    } else {
                        None
                    }
                }
                (Ok(p), Err(e), Ok(sp)) if x.len() == 1 && is_few(e) => {
                    (nn.len() == 1 && x[0].is_finite() && (*p, *sp) != (0.0, 0.0))
                        .then(|| format!("{} {} for one value", lit(*p), lit(*sp)))
                }
                (a, b, _) => {
                    (a.is_ok() != b.is_ok()).then(|| format!("Population {a:?} but Sample {b:?}"))
                }
            },
        );
        for ddof in [Ddof::Sample, Ddof::Population] {
            cl(
                c,
                format!("(cov(&{l}, &{l}, Ddof::{ddof:?}), var(&{l}, Ddof::{ddof:?}))"),
                || (cov(x, x, ddof), var(x, ddof)),
                |(a, b)| match (a, b) {
                    (Ok(a), Ok(b)) => (rel(*a, *b) > 1e-12)
                        .then(|| format!("cov(x, x) {} vs var {}", lit(*a), lit(*b))),
                    (a, b) => (a.is_ok() != b.is_ok()).then(|| format!("{a:?} vs {b:?}")),
                },
            );
            let y: Vec<f64> = x.iter().rev().copied().collect();
            cl(
                c,
                format!("(cov(&{l}, &rev, Ddof::{ddof:?}), cov(&rev, &{l}, ..))"),
                || (cov(x, &y, ddof), cov(&y, x, ddof)),
                |(a, b)| match (a, b) {
                    (Ok(a), Ok(b)) => {
                        (rel(*a, *b) > 1e-14).then(|| format!("{} vs {}", lit(*a), lit(*b)))
                    }
                    (a, b) => (a.is_ok() != b.is_ok()).then(|| format!("{a:?} vs {b:?}")),
                },
            );
        }
        cl(
            c,
            format!("cov(&{l}, &[1.0], Ddof::Sample)"),
            || cov(x, &[1.0], Ddof::Sample),
            |r| (x.len() != 1 && !matches!(r, Err(e) if is_mismatch(e))).then(|| format!("{r:?}")),
        );
        const QS: [f64; 7] = [0.0, 5e-324, 0.1, 0.5, 0.975, 1.0 - EPS / 2.0, 1.0];
        cl(
            c,
            format!("quantile(&{l}, q) for q in {QS:?}"),
            || QS.map(|q| quantile(x, q)),
            |rs| {
                if let Some(e) = rs.iter().find_map(empty_chk) {
                    return Some(e);
                }
                if x.is_empty() || has_nan {
                    return None;
                }
                let v: Vec<f64> = rs.iter().map(|r| *r.as_ref().unwrap()).collect();
                nondecr(&v).or_else(|| {
                    (v[0] != min(x).unwrap() || v[6] != max(x).unwrap())
                        .then(|| format!("ends {} and {}", lit(v[0]), lit(v[6])))
                })
            },
        );
        cl(
            c,
            format!("describe(&{l})"),
            || describe(x),
            |r| match r {
                Err(_) => (!x.is_empty()).then(|| format!("{r:?}")),
                Ok(d) => {
                    if d.n != x.len() {
                        return Some(format!("n {} vs {}", d.n, x.len()));
                    }
                    let fields = [
                        d.min,
                        d.q1,
                        d.median,
                        d.q3,
                        d.max,
                        d.mean,
                        d.sd_sample,
                        d.skewness,
                        d.kurtosis_excess,
                    ];
                    if has_nan {
                        return (!fields.iter().all(|v| v.is_nan()))
                            .then(|| format!("{d:?} with NaN in the data"));
                    }
                    let q = [d.min, d.q1, d.median, d.q3, d.max];
                    if let Some(e) = nondecr(&q) {
                        return Some(format!("min ≤ q1 ≤ median ≤ q3 ≤ max fails: {e}"));
                    }
                    if nn.iter().all(|v| v.is_finite()) && !(d.mean >= d.min && d.mean <= d.max) {
                        return Some(format!("mean {} outside [min, max]", lit(d.mean)));
                    }
                    if x.len() == 1 {
                        let none = [d.sd_sample, d.skewness, d.kurtosis_excess];
                        return (!none.iter().all(|v| v.is_nan()))
                            .then(|| format!("{d:?} for one value"));
                    }
                    if !(d.sd_sample >= 0.0) && nn.iter().all(|v| v.is_finite()) {
                        return Some(format!("sd {}", lit(d.sd_sample)));
                    }
                    match median(x) {
                        Ok(m) if m.to_bits() != d.median.to_bits() && rel(m, d.median) > 1e-15 => {
                            Some(format!("median {} vs describe {}", lit(m), lit(d.median)))
                        }
                        _ => None,
                    }
                }
            },
        );
    }
    for (a, b) in [
        (vec![1.0, 2.0, 3.0], vec![1.0, 2.0]),
        (vec![1.0, NAN, 3.0, 4.0], vec![2.0, 2.0, NAN, 8.0]),
        (vec![1.0], vec![2.0]),
    ] {
        cl(
            c,
            format!("cov(&{}, &{}, Ddof::Sample)", lits(&a), lits(&b)),
            || cov(&a, &b, Ddof::Sample),
            |r| {
                if a.len() != b.len() {
                    return (!matches!(r, Err(e) if is_mismatch(e))).then(|| format!("{r:?}"));
                }
                let pairs = a.len();
                let nan = a.iter().chain(&b).any(|v| v.is_nan());
                match r {
                    Ok(v) if pairs < 2 => Some(format!("Ok({}) with {pairs} pairs", lit(*v))),
                    Ok(v) => (v.is_nan() != nan).then(|| format!("Ok({})", lit(*v))),
                    Err(e) => (pairs >= 2).then(|| format!("{e:?}")),
                }
            },
        );
    }
}
