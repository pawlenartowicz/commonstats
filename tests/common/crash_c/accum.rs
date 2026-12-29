//! `accum`.
use super::*;

fn read_var(a: &Variance) -> Vec<f64> {
    vec![
        a.count() as f64,
        a.mean(),
        a.var(Ddof::Sample),
        a.var(Ddof::Population),
        a.sd(Ddof::Sample),
    ]
}
fn read_mom(a: &Moments) -> Vec<f64> {
    vec![
        a.count() as f64,
        a.mean(),
        a.var(Ddof::Sample),
        a.skewness(),
        a.kurtosis_excess(),
    ]
}

/// Single fold vs three chunks merged in order, merged in reverse order, and
/// with empty states on both sides.
fn merge_cmp<A: Accumulator<Item = f64>>(
    xs: &[f64],
    read: &dyn Fn(&A) -> Vec<f64>,
) -> [Vec<f64>; 4] {
    let fold = |s: &[f64]| {
        let mut a = A::empty();
        s.iter().for_each(|&x| a.update(x));
        a
    };
    let k = xs.len() / 3;
    let (p1, p2, p3) = (fold(&xs[..k]), fold(&xs[k..2 * k]), fold(&xs[2 * k..]));
    let mut m = A::empty();
    m.merge(&p1).unwrap();
    m.merge(&p2).unwrap();
    m.merge(&p3).unwrap();
    m.merge(&A::empty()).unwrap();
    let mut r = A::empty();
    r.merge(&p3).unwrap();
    r.merge(&p2).unwrap();
    r.merge(&p1).unwrap();
    let mut e = fold(xs);
    e.merge(&A::empty()).unwrap();
    [read(&fold(xs)), read(&m), read(&r), read(&e)]
}

fn merge_chk(v: &[Vec<f64>; 4], tol: f64) -> Option<String> {
    let names = ["in order", "in reverse order"];
    for (i, w) in v[1..3].iter().enumerate() {
        if let Some(j) = (0..v[0].len()).find(|&j| rel(v[0][j], w[j]) > tol) {
            return Some(format!(
                "merged {} field {j}: {} vs single {}",
                names[i],
                lit(w[j]),
                lit(v[0][j])
            ));
        }
    }
    (v[3]
        .iter()
        .zip(&v[0])
        .any(|(a, b)| a.to_bits() != b.to_bits() && !(a.is_nan() && b.is_nan())))
    .then(|| format!("merging empty changed the state: {:?} vs {:?}", v[3], v[0]))
}

pub(super) fn accum_fam(c: &mut Ctx) {
    let sets: Vec<Vec<f64>> = vec![
        vec![],
        vec![3.0],
        vec![2.0, 2.0, 2.0],
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        vec![1e16, 1.0, -1e16, 3.0, 2.0, 1.0],
        vec![
            1e10 + 1.0,
            1e10 + 2.0,
            1e10 + 3.0,
            1e10 + 4.0,
            1e10 + 5.0,
            1e10 + 6.0,
        ],
        vec![1e-300, 2e-300, 3e-300, 5e-300, 4e-300, 6e-300],
        vec![1e150, -1e150, 2e150, 3e150, -2e150, 1e150],
        data(10_000, 11),
    ];
    for x in &sets {
        let l = lits(x);
        cl(
            c,
            format!("Count merge over {l}"),
            || merge_cmp::<Count>(x, &|a| vec![a.finalize() as f64]),
            |v| merge_chk(v, 0.0),
        );
        cl(
            c,
            format!("Sum merge over {l}"),
            || merge_cmp::<Sum>(x, &|a| vec![a.finalize()]),
            |v| merge_chk(v, 2.0 * EPS),
        );
        cl(
            c,
            format!("MinMax merge over {l}"),
            || {
                merge_cmp::<MinMax>(x, &|a| {
                    a.finalize().map_or(vec![NAN, NAN], |(a, b)| vec![a, b])
                })
            },
            |v| merge_chk(v, 0.0),
        );
        // skip the merge/two-pass comparison where the mean is ill-conditioned
        // (max|x| / |mean| > 1e12): the orders then agree only to about n·ε·max|x| absolute
        let mx = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let mean = x.iter().sum::<f64>() / x.len() as f64;
        if !(mx > 1e12 * mean.abs()) || mx == 0.0 {
            cl(
                c,
                format!("Variance merge over {l}"),
                || merge_cmp::<Variance>(x, &read_var),
                |v| merge_chk(v, 1e-10),
            );
            cl(
                c,
                format!("Moments merge over {l}"),
                || merge_cmp::<Moments>(x, &read_mom),
                |v| merge_chk(v, 1e-8),
            );
            cl(
                c,
                format!("(Variance::from_slice_two_pass(&{l}), from_slice::<Variance>(..))"),
                || {
                    (
                        read_var(&Variance::from_slice_two_pass(x)),
                        read_var(&from_slice::<Variance>(x)),
                    )
                },
                |(a, b)| {
                    (0..a.len()).find(|&j| rel(a[j], b[j]) > 1e-8).map(|j| {
                        format!(
                            "field {j}: two-pass {} vs one-pass {}",
                            lit(a[j]),
                            lit(b[j])
                        )
                    })
                },
            );
        }
        cl(
            c,
            format!("Sum over {l} vs exact"),
            || from_slice::<Sum>(x).finalize(),
            |&s| {
                // the exact sum of these sets is representable: compare to a sorted-magnitude double-double reference
                let mut hi = 0.0f64;
                let mut lo = 0.0f64;
                for &v in x {
                    let t = hi + v;
                    let e = if hi.abs() >= v.abs() {
                        (hi - t) + v
                    } else {
                        (v - t) + hi
                    };
                    hi = t;
                    lo += e;
                }
                (rel(s, hi + lo) > 2.0 * EPS).then(|| format!("{} vs {}", lit(s), lit(hi + lo)))
            },
        );
        // CoMoment: (x, 2x + 1) and (x, reversed x)
        let y: Vec<f64> = x.iter().map(|v| 2.0 * v + 1.0).collect();
        let pairs: Vec<(f64, f64)> = x.iter().copied().zip(y.iter().copied()).collect();
        cl(
            c,
            format!("CoMoment merge over x = {l}, y = 2x + 1"),
            || {
                let fold = |s: &[(f64, f64)]| {
                    let mut a = CoMoment::empty();
                    s.iter().for_each(|&p| a.update(p));
                    a
                };
                let rd = |a: &CoMoment| {
                    vec![
                        a.count() as f64,
                        a.cov(Ddof::Sample),
                        a.cov(Ddof::Population),
                        a.pearson(),
                    ]
                };
                let k = pairs.len() / 2;
                let mut m = CoMoment::empty();
                m.merge(&fold(&pairs[k..])).unwrap();
                m.merge(&fold(&pairs[..k])).unwrap();
                m.merge(&CoMoment::empty()).unwrap();
                [rd(&fold(&pairs)), rd(&m.clone()), rd(&m), rd(&fold(&pairs))]
            },
            |v| merge_chk(v, 1e-10),
        );
        if x.len() >= 3 {
            cl(
                c,
                format!("CoMoment::pearson of x = {l}, y = 2x + 1"),
                || {
                    let mut a = CoMoment::empty();
                    pairs.iter().for_each(|&p| a.update(p));
                    a.pearson()
                },
                |&r| {
                    let distinct = x.iter().any(|v| *v != x[0]);
                    (distinct && (r - 1.0).abs() > 1e-10)
                        .then(|| format!("r = {} for an exact linear relation", lit(r)))
                },
            );
        }
    }
    // NaN and ±inf fed to update(): Propagate, and ±inf an ordinary value.
    // `[n, mean, rest…]` must be n = 3, the mean `mean`, every other reader NaN.
    let propagates = |v: &Vec<f64>, mean: f64| {
        let same = |a: f64, b: f64| a == b || a.is_nan() && b.is_nan();
        (v[0] != 3.0 || !same(v[1], mean) || !v[2..].iter().all(|x| x.is_nan()))
            .then(|| format!("{v:?}, want [3, {}, NaN…]", lit(mean)))
    };
    let feed = [1.0, NAN, 3.0];
    cl(
        c,
        "Count: update(1.0), update(NaN), update(3.0)".into(),
        || {
            let mut a = Count::empty();
            feed.iter().for_each(|&x| a.update(x));
            a.finalize()
        },
        |&v| (v != 3).then(|| format!("count {v}, want 3 (NaN counted)")),
    );
    cl(
        c,
        "Sum: update(1.0), update(NaN), update(3.0)".into(),
        || {
            let mut a = Sum::empty();
            feed.iter().for_each(|&x| a.update(x));
            a.finalize()
        },
        |&v| (!v.is_nan()).then(|| format!("{}, want NaN", lit(v))),
    );
    cl(
        c,
        "MinMax: update(1.0), update(NaN), update(3.0)".into(),
        || {
            let mut a = MinMax::empty();
            feed.iter().for_each(|&x| a.update(x));
            a.finalize()
        },
        |v| {
            (!matches!(v, Some((a, b)) if a.is_nan() && b.is_nan()))
                .then(|| format!("{v:?}, want Some((NaN, NaN))"))
        },
    );
    cl(
        c,
        "Variance: update(1.0), update(NaN), update(3.0)".into(),
        || {
            let mut a = Variance::empty();
            feed.iter().for_each(|&x| a.update(x));
            read_var(&a)
        },
        move |v| propagates(v, NAN),
    );
    cl(
        c,
        "Moments: update(1.0), update(NaN), update(3.0)".into(),
        || {
            let mut a = Moments::empty();
            feed.iter().for_each(|&x| a.update(x));
            read_mom(&a)
        },
        move |v| propagates(v, NAN),
    );
    cl(
        c,
        "CoMoment: update((1.0, 1.0)), update((NaN, 2.0)), update((3.0, 3.0))".into(),
        || {
            let mut a = CoMoment::empty();
            [(1.0, 1.0), (NAN, 2.0), (3.0, 3.0)]
                .iter()
                .for_each(|&p| a.update(p));
            vec![a.count() as f64, NAN, a.cov(Ddof::Sample), a.pearson()]
        },
        move |v| propagates(v, NAN),
    );
    cl(
        c,
        "TDigest: update(1.0), update(NaN), update(3.0)".into(),
        || {
            let mut a = TDigest::empty();
            feed.iter().for_each(|&x| a.update(x));
            (a.count(), a.nan_count(), a.min(), a.max(), a.cdf(2.0))
        },
        |&(n, k, lo, hi, p)| {
            (n != 2 || k != 1 || !(lo.is_nan() && hi.is_nan() && p.is_nan())).then(|| {
                format!("count {n}, nan {k}, min {lo}, max {hi}, cdf {p}; want 2, 1, NaN…")
            })
        },
    );
    for (inf_feed, mean) in [([1.0, INF, 3.0], INF), ([f64::NEG_INFINITY, INF, 0.0], NAN)] {
        cl(
            c,
            format!("Variance: update over {}", lits(&inf_feed)),
            || {
                let mut a = Variance::empty();
                inf_feed.iter().for_each(|&x| a.update(x));
                read_var(&a)
            },
            move |v| propagates(v, mean),
        );
        cl(
            c,
            format!("Moments: update over {}", lits(&inf_feed)),
            || {
                let mut a = Moments::empty();
                inf_feed.iter().for_each(|&x| a.update(x));
                read_mom(&a)
            },
            move |v| propagates(v, mean),
        );
    }

    // TDigest
    for delta in [0.5, 1.0, 1.5, 100.0, 1e6, 1e15, f64::MAX, INF, NAN, -1.0] {
        cl(
            c,
            format!("TDigest::new({})", lit(delta)),
            || TDigest::new(delta).map(|_| ()),
            move |r| {
                let valid = delta.is_finite() && delta >= 1.0;
                match r {
                    Ok(_) => (!valid).then(|| "Ok for invalid delta".into()),
                    Err(e) => (valid || !is_domain(e)).then(|| format!("{e:?}")),
                }
            },
        );
    }
    let tsets: Vec<Vec<f64>> = vec![
        vec![],
        vec![7.0],
        vec![2.0, 2.0],
        vec![1.0, INF, 3.0],
        vec![f64::NEG_INFINITY, 0.0, INF],
        vec![-f64::MAX, f64::MAX],
        (0..1000).map(|i| i as f64).collect(),
        data(30_000, 12),
    ];
    let qs = [
        0.0, 1e-300, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0, -0.1, 1.1, NAN,
    ];
    for delta in [1.0, 1.5, 100.0, 1e6] {
        for x in &tsets {
            let dl = format!(
                "{{ let mut d = TDigest::new({})?; for v in {} {{ d.update(v) }}; d }}",
                lit(delta),
                lits(x)
            );
            let mut d = TDigest::new(delta).unwrap();
            x.iter().for_each(|&v| d.update(v));
            let mut s = x.clone();
            s.sort_by(f64::total_cmp);
            for &q in &qs {
                cl(
                    c,
                    format!("{dl}.quantile({})", lit(q)),
                    || d.quantile(q),
                    |r| {
                        let valid = (0.0..=1.0).contains(&q);
                        match r {
                            Err(e) if !valid => (!is_prob(e)).then(|| format!("wrong error {e:?}")),
                            Ok(v) if !valid => {
                                Some(format!("Ok({}) for q outside [0, 1]", lit(*v)))
                            }
                            Err(e) if x.is_empty() => (!matches!(e, StatError::EmptyInput))
                                .then(|| format!("wrong error {e:?}")),
                            Err(e) => Some(format!("Err({e:?})")),
                            Ok(_) if x.is_empty() => Some("Ok on an empty digest".into()),
                            Ok(v) if q == 0.0 && *v != s[0] => {
                                Some(format!("quantile(0) {} != min {}", lit(*v), lit(s[0])))
                            }
                            Ok(v) if q == 1.0 && *v != s[s.len() - 1] => Some(format!(
                                "quantile(1) {} != max {}",
                                lit(*v),
                                lit(s[s.len() - 1])
                            )),
                            Ok(v) if !(*v >= s[0] && *v <= s[s.len() - 1]) => {
                                Some(format!("{} outside [min, max]", lit(*v)))
                            }
                            Ok(v) if delta >= 100.0 && s.len() >= 1000 && s[0].is_finite() => {
                                // No bound holds on every kind of data; on these evenly
                                // spread sets the rank error stays below 3/(4·delta).
                                let n = s.len() as f64;
                                let below = s.partition_point(|y| *y < *v) as f64 / n;
                                let upto = s.partition_point(|y| *y <= *v) as f64 / n;
                                let b = 0.75 / delta + 1.0 / n;
                                (q < below - b || q > upto + b).then(|| {
                                    format!(
                                        "{} has rank [{}, {}], want {} ± {}",
                                        lit(*v),
                                        lit(below),
                                        lit(upto),
                                        lit(q),
                                        lit(b)
                                    )
                                })
                            }
                            Ok(_) => None,
                        }
                    },
                );
            }
            cl(
                c,
                format!("{dl}.quantile(q) over the sorted q grid"),
                || {
                    qs[..8]
                        .iter()
                        .map(|&q| d.quantile(q).unwrap_or(NAN))
                        .collect::<Vec<_>>()
                },
                |v| if x.is_empty() { None } else { nondecr(v) },
            );
            for xv in [f64::NEG_INFINITY, -1e300, 0.5, 500.0, 1e300, INF, NAN] {
                cl(
                    c,
                    format!("{dl}.cdf({})", lit(xv)),
                    || d.cdf(xv),
                    |&p| {
                        if x.is_empty() {
                            return (!p.is_nan()).then(|| {
                                format!("{} on an empty digest (documented NaN)", lit(p))
                            });
                        }
                        if xv.is_nan() {
                            return (!p.is_nan())
                                .then(|| format!("{} at NaN (documented NaN)", lit(p)));
                        }
                        prob(&p)
                    },
                );
            }
            let r = d.finalize();
            cl(
                c,
                format!("{dl}.finalize() vs the digest"),
                || {
                    (
                        qs[..8]
                            .iter()
                            .map(|&q| (r.quantile(q).ok(), d.quantile(q).ok()))
                            .collect::<Vec<_>>(),
                        r.count(),
                        d.count(),
                        r.min(),
                        d.min(),
                        r.max(),
                        d.max(),
                    )
                },
                |(v, rc, dc, rmin, dmin, rmax, dmax)| {
                    (v.iter()
                        .any(|(a, b)| a.map(f64::to_bits) != b.map(f64::to_bits))
                        || rc != dc
                        || rmin.to_bits() != dmin.to_bits()
                        || rmax.to_bits() != dmax.to_bits())
                    .then(|| "snapshot differs from the digest".into())
                },
            );
            for k in [0usize, 1, 2, 7, 1000, 100_000] {
                cl(
                    c,
                    format!("quantile_edges(&{dl}, {k})"),
                    || quantile_edges(&d, k),
                    |r| match r {
                        Err(e) if k == 0 || x.is_empty() => {
                            (!is_domain(e)).then(|| format!("wrong error {e:?}"))
                        }
                        Err(e) => Some(format!("Err({e:?})")),
                        Ok(_) if k == 0 || x.is_empty() => {
                            Some("Ok, documented DomainError".into())
                        }
                        Ok(e) if e.is_empty() || e.len() > k + 1 => {
                            Some(format!("{} edges", e.len()))
                        }
                        Ok(e) if e[0] != d.min() || e[e.len() - 1] != d.max() => Some(format!(
                            "ends {} {} vs min {} max {}",
                            lit(e[0]),
                            lit(e[e.len() - 1]),
                            lit(d.min()),
                            lit(d.max())
                        )),
                        Ok(e) => (!e.windows(2).all(|w| w[0] < w[1]))
                            .then(|| "edges not strictly increasing".into()),
                    },
                );
            }
        }
    }
    // Merge order on evenly spread data: each order keeps the rank error below
    // 0.015 there (no bound holds on every kind of data).
    let x = data(30_000, 13);
    let mut s = x.clone();
    s.sort_by(f64::total_cmp);
    cl(
        c,
        "TDigest: 3 chunks of data(30000) merged in two orders vs one fold".into(),
        || {
            let fold = |v: &[f64]| {
                let mut d = TDigest::empty();
                v.iter().for_each(|&y| d.update(y));
                d
            };
            let parts = [
                fold(&x[..10_000]),
                fold(&x[10_000..20_000]),
                fold(&x[20_000..]),
            ];
            let mut a = TDigest::empty();
            parts.iter().for_each(|p| a.merge(p).unwrap());
            let mut b = TDigest::empty();
            parts.iter().rev().for_each(|p| b.merge(p).unwrap());
            let qs = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99];
            qs.iter()
                .map(|&q| {
                    (
                        q,
                        a.quantile(q).unwrap(),
                        b.quantile(q).unwrap(),
                        a.count(),
                        b.count(),
                    )
                })
                .collect::<Vec<_>>()
        },
        |v| {
            let n = s.len() as f64;
            for &(q, a, b, ca, cb) in v {
                if ca != 30_000 || cb != 30_000 {
                    return Some(format!("count {ca} / {cb}"));
                }
                for w in [a, b] {
                    let rk = s.partition_point(|y| *y <= w) as f64 / n;
                    if (rk - q).abs() > 0.015 {
                        return Some(format!("q {q}: value {} has rank {}", lit(w), lit(rk)));
                    }
                }
            }
            None
        },
    );

    // Histogram accumulator
    for (lo, hi, nb) in [
        (0.0, 1.0, 1usize),
        (0.0, 2.0, 4),
        (-1e300, 1e300, 10),
        (-f64::MAX, f64::MAX, 10),
        (0.0, 1e-300, 3),
        (1e15, 1e15 + 1.0, 7),
        (1.0, 1.0, 3),
        (2.0, 1.0, 3),
        (0.0, 1.0, 0),
        (NAN, 1.0, 2),
        (0.0, INF, 2),
        (f64::NEG_INFINITY, 0.0, 2),
    ] {
        let hl = format!("Histogram::new({}, {}, {nb})", lit(lo), lit(hi));
        cl(
            c,
            hl.clone(),
            || Histogram::new(lo, hi, nb).map(|h| h.edges()),
            move |r| {
                let valid = lo < hi && nb >= 1 && (hi - lo).is_finite();
                match r {
                    Err(e) => (valid
                        && (is_domain(e) || is_too_large(e))
                        && lo.is_finite()
                        && hi.is_finite())
                    .then(|| format!("Err({e:?}) for a valid range")),
                    Ok(_) if !valid => Some("Ok for an invalid range".into()),
                    Ok(e) if e.len() != nb + 1 || e[0] != lo || e[nb] != hi => {
                        Some(format!("edges {e:?}"))
                    }
                    Ok(e) => e
                        .windows(2)
                        .any(|w| !(w[0] < w[1]))
                        .then(|| format!("edges not strictly increasing: {e:?}")),
                }
            },
        );
        let Ok(mut h) = Histogram::new(lo, hi, nb) else {
            continue;
        };
        let feed = [
            lo,
            hi,
            NAN,
            INF,
            f64::NEG_INFINITY,
            (lo + hi) / 2.0,
            lo - 1.0,
            hi + 1.0,
            lo / 2.0 + hi / 2.0,
        ];
        cl(
            c,
            format!(
                "{{ let mut h = {hl}?; for x in {} {{ h.update(x) }}; h }}",
                lits(&feed)
            ),
            || {
                feed.iter().for_each(|&x| h.update(x));
                (
                    h.counts().to_vec(),
                    h.underflow(),
                    h.overflow(),
                    h.ecdf(),
                    h.finalize(),
                )
            },
            |(cnt, u, o, ecdf, fin)| {
                let total: u64 = cnt.iter().sum::<u64>() + u + o;
                let want = feed.iter().filter(|x| !x.is_nan()).count() as u64;
                if total != want {
                    Some(format!(
                        "counts + under + over = {total}, want {want} (non-NaN)"
                    ))
                } else if cnt[nb - 1] == 0 {
                    Some("x == hi not in the last bin".into())
                } else if fin.nan != 1 {
                    Some(format!("nan = {}, want 1", fin.nan))
                } else if !ecdf.iter().all(|v| v.is_nan()) {
                    Some(format!("ecdf {ecdf:?} with a NaN fed (want NaN)"))
                } else if fin.counts != *cnt || fin.underflow != *u || fin.overflow != *o {
                    Some("finalize differs from the accessors".into())
                } else {
                    None
                }
            },
        );
    }
    cl(
        c,
        "Histogram::empty().merge(&Histogram::new(0.0, 1.0, 4)?)".into(),
        || {
            let mut h = Histogram::new(0.0, 1.0, 4).unwrap();
            h.update(0.3);
            let mut e = Histogram::empty();
            e.merge(&h).unwrap();
            let mut f = h.clone();
            f.merge(&Histogram::empty()).unwrap();
            (e.finalize(), f.finalize(), h.finalize())
        },
        |(e, f, h)| {
            (e != h || f != h).then(|| "merging the empty identity changed the result".into())
        },
    );
    cl(
        c,
        "Histogram::new(0.0, 1.0, 4)?.merge(&Histogram::new(0.0, 2.0, 4)?)".into(),
        || {
            let mut a = Histogram::new(0.0, 1.0, 4).unwrap();
            a.merge(&Histogram::new(0.0, 2.0, 4).unwrap())
        },
        |r| {
            r.is_ok()
                .then(|| "merged different edges without an error".into())
        },
    );
    cl(
        c,
        "Histogram::new(0.0, 1.0, 4)?.merge(&Histogram::new(0.0, 1.0, 2)?)".into(),
        || {
            let mut a = Histogram::new(0.0, 1.0, 4).unwrap();
            a.merge(&Histogram::new(0.0, 1.0, 2).unwrap())
        },
        |r| {
            r.is_ok()
                .then(|| "merged different bin counts without an error".into())
        },
    );
    cl(
        c,
        "BootDist::new(0.9)?.merge(&BootDist::new(0.95)?)".into(),
        || {
            BootDist::new(0.9)
                .unwrap()
                .merge(&BootDist::new(0.95).unwrap())
        },
        |r| {
            r.is_ok()
                .then(|| "merged different levels without an error".into())
        },
    );
    cl(
        c,
        "NullDist::new(1.0, Greater).merge(&NullDist::new(2.0, Greater))".into(),
        || NullDist::new(1.0, Sidedness::Greater).merge(&NullDist::new(2.0, Sidedness::Greater)),
        |r| {
            r.is_ok()
                .then(|| "merged different observed values without an error".into())
        },
    );
    cl(
        c,
        "NullDist::new(1.0, Greater).merge(&NullDist::new(1.0, Less))".into(),
        || NullDist::new(1.0, Sidedness::Greater).merge(&NullDist::new(1.0, Sidedness::Less)),
        |r| {
            r.is_ok()
                .then(|| "merged different sides without an error".into())
        },
    );
}
