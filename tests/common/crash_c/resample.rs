//! `resample` and `rng`.
use super::*;

fn is_perm(v: &[u32]) -> bool {
    let mut s = v.to_vec();
    s.sort_unstable();
    s.iter().enumerate().all(|(i, &x)| x as usize == i)
}

pub(super) fn resample_fam(c: &mut Ctx) {
    let ns = [
        0usize, 1, 2, 31, 32, 33, 63, 64, 65, 1000, 2047, 2048, 2049, 100_000,
    ];
    for &n in &ns {
        for &(id, seed) in &[(0u64, 0u64), (1, 42), (u64::MAX, u64::MAX)] {
            for sch in [Scheme::Permutation, Scheme::Bootstrap] {
                let g = move || {
                    let mut o = vec![0u32; n];
                    gen_resample_indices(sch, n, id, seed, &mut o).map(|_| o)
                };
                cl(
                    c,
                    format!(
                        "gen_resample_indices(Scheme::{sch:?}, {n}, {id}, {seed}, &mut [0u32; {n}])"
                    ),
                    || (g(), g()),
                    move |(a, b)| match (a, b) {
                        (Ok(a), Ok(b)) if a != b => Some("not deterministic".into()),
                        (Ok(a), _) if sch == Scheme::Permutation && !is_perm(a) => {
                            Some("not a permutation".into())
                        }
                        (Ok(a), _) if a.iter().any(|&i| i as usize >= n) => {
                            Some("index >= n".into())
                        }
                        (Err(e), _) => Some(format!("Err({e:?})")),
                        _ => None,
                    },
                );
            }
            let gs = move || {
                let mut o = vec![0.0; n];
                gen_sign_flips(n, id, seed, &mut o).map(|_| o)
            };
            cl(
                c,
                format!("gen_sign_flips({n}, {id}, {seed}, &mut [0.0; {n}])"),
                || (gs(), gs()),
                move |(a, b)| match (a, b) {
                    (Ok(a), Ok(b)) if a != b => Some("not deterministic".into()),
                    (Ok(a), _) if a.iter().any(|v| *v != 1.0 && *v != -1.0) => {
                        Some("a sign not ±1".into())
                    }
                    (Ok(a), _) if n >= 64 && a[..32] == a[32..64] => {
                        Some("words 0 and 1 give the same 32 signs".into())
                    }
                    (Ok(a), _)
                        if n == 100_000
                            && (a.iter().filter(|v| **v < 0.0).count() as f64 - 50_000.0).abs()
                                > 800.0 =>
                    {
                        Some(format!(
                            "{} of 100000 flipped (5 sd from 50000 is 790)",
                            a.iter().filter(|v| **v < 0.0).count()
                        ))
                    }
                    (Err(e), _) => Some(format!("Err({e:?})")),
                    _ => None,
                },
            );
            // documented: draw 0 is the identity, draw d >= 1 equals gen_resample_indices(Permutation, n, d, seed)
            cl(
                c,
                format!("draw_permutation({n}, {id}, {seed}, &mut [0u32; {n}])"),
                || {
                    let mut o = vec![0u32; n];
                    let mut r = vec![0u32; n];
                    let a = draw_permutation(n, id, seed, &mut o);
                    let b = if id == 0 {
                        r.iter_mut().enumerate().for_each(|(i, v)| *v = i as u32);
                        Ok(())
                    } else {
                        gen_resample_indices(Scheme::Permutation, n, id, seed, &mut r)
                    };
                    (a, b, o, r)
                },
                |(a, b, o, r)| match (a, b) {
                    (Ok(()), Ok(())) => (o != r).then(|| "differs from the documented rule".into()),
                    (a, b) => Some(format!("{a:?} {b:?}")),
                },
            );
            cl(
                c,
                format!("draw_sign_flips({n}, {id}, {seed}, false, &mut [0.0; {n}])"),
                || {
                    let mut o = vec![0.0; n];
                    let mut r = vec![1.0; n];
                    let a = draw_sign_flips(n, id, seed, false, &mut o);
                    let b = if id == 0 {
                        Ok(())
                    } else {
                        gen_sign_flips(n, id, seed, &mut r)
                    };
                    (a, b, o, r)
                },
                |(a, b, o, r)| match (a, b) {
                    (Ok(()), Ok(())) => (o != r).then(|| "differs from the documented rule".into()),
                    (a, b) => Some(format!("{a:?} {b:?}")),
                },
            );
        }
        for draw in [0u64, 5, 1 << 20, u64::MAX] {
            cl(
                c,
                format!("draw_sign_flips({n}, {draw}, 0, true, &mut [0.0; {n}])"),
                || {
                    let mut o = vec![0.0; n];
                    (draw_sign_flips(n, draw, 0, true, &mut o), o)
                },
                move |(r, o)| {
                    let ok = n < 64 && (draw as u128) < (1u128 << n);
                    match r {
                        Err(e) if !ok => (!is_domain(e)).then(|| format!("wrong error {e:?}")),
                        Err(e) => Some(format!("Err({e:?})")),
                        Ok(()) if !ok => Some("Ok, documented DomainError".into()),
                        Ok(()) => o
                            .iter()
                            .enumerate()
                            .find(|(i, v)| **v != if (draw >> i) & 1 == 1 { -1.0 } else { 1.0 })
                            .map(|(i, v)| format!("sign {i} = {v}, want bit {i} of draw")),
                    }
                },
            );
        }
        for np in [0u64, 1, 7, 8, (1u64 << 63) - 1, u64::MAX] {
            cl(
                c,
                format!("sign_flip_draws({n}, {np})"),
                || sign_flip_draws(n, np),
                move |&(b, ex)| {
                    let want = if n < 64 && (1u128 << n) <= np as u128 {
                        (1u64 << n, true)
                    } else {
                        (np, false)
                    };
                    ((b, ex) != want).then(|| format!("({b}, {ex}) vs documented {want:?}"))
                },
            );
        }
    }
    cl(
        c,
        "sign_flip_draws(usize::MAX, 10)".into(),
        || sign_flip_draws(usize::MAX, 10),
        |&r| (r != (10, false)).then(|| format!("{r:?}")),
    );
    // Every n fits u32 where `usize` has 32 bits.
    #[cfg(target_pointer_width = "64")]
    {
        let too_big = u32::MAX as usize + 1;
        cl(
            c,
            format!("gen_resample_indices(Scheme::Permutation, {too_big}, 1, 1, &mut [0u32; 4])"),
            || gen_resample_indices(Scheme::Permutation, too_big, 1, 1, &mut [0u32; 4]),
            |r| {
                (!matches!(r, Err(e) if is_too_large(e)))
                    .then(|| format!("{r:?}, documented TooLarge"))
            },
        );
        cl(
            c,
            format!("draw_permutation({too_big}, 1, 1, &mut [0u32; 4])"),
            || draw_permutation(too_big, 1, 1, &mut [0u32; 4]),
            |r| {
                (!matches!(r, Err(e) if is_too_large(e)))
                    .then(|| format!("{r:?}, documented TooLarge"))
            },
        );
        cl(
            c,
            format!(
                "run_serial(Scheme::Permutation, &[], {too_big}, 5, 1, stat, &mut NullDist::new(0.0, Sidedness::Greater))"
            ),
            || {
                run_serial(
                    Scheme::Permutation,
                    &[],
                    too_big,
                    5,
                    1,
                    |_, _| 0.0,
                    &mut NullDist::new(0.0, Sidedness::Greater),
                )
            },
            |r| (!matches!(r, Err(e) if is_too_large(e))).then(|| format!("{r:?}")),
        );
    }
    cl(
        c,
        "gen_resample_indices(Scheme::Bootstrap, 5, 1, 1, &mut [0u32; 4])".into(),
        || gen_resample_indices(Scheme::Bootstrap, 5, 1, 1, &mut [0u32; 4]),
        |r| (!matches!(r, Err(e) if is_mismatch(e))).then(|| format!("{r:?}")),
    );
    cl(
        c,
        "gen_sign_flips(5, 1, 1, &mut [0.0; 4])".into(),
        || gen_sign_flips(5, 1, 1, &mut [0.0; 4]),
        |r| (!matches!(r, Err(e) if is_mismatch(e))).then(|| format!("{r:?}")),
    );
    cl(
        c,
        "draw_sign_flips(5, 1, 1, false, &mut [0.0; 4])".into(),
        || draw_sign_flips(5, 1, 1, false, &mut [0.0; 4]),
        |r| (!matches!(r, Err(e) if is_mismatch(e))).then(|| format!("{r:?}")),
    );

    // run_serial
    let col: Vec<f64> = (0..1000).map(|i| i as f64).collect();
    for &n in &[0usize, 1, 2, 63, 64, 65, 1000] {
        for sch in [Scheme::Permutation, Scheme::Bootstrap] {
            for b in [0u64, 1, 50] {
                let base: Vec<&[f64]> = vec![&col[..n]];
                let stat = move |bs: &[&[f64]], idx: &[u32]| {
                    assert!(idx.iter().all(|&i| (i as usize) < n), "index out of range");
                    idx.iter()
                        .map(|&i| bs[0][i as usize])
                        .take(n / 2)
                        .sum::<f64>()
                };
                let obs = col[..n / 2].iter().sum::<f64>();
                cl(
                    c,
                    format!(
                        "run_serial(Scheme::{sch:?}, &[&(0..{n})], {n}, {b}, 7, stat, &mut NullDist::new(obs, Sidedness::Greater))"
                    ),
                    || {
                        twice(|| {
                            let mut d = NullDist::new(obs, Sidedness::Greater);
                            run_serial(sch, &base, n, b, 7, stat, &mut d).map(|_| d.finalize())
                        })
                    },
                    move |(r1, r2)| match r1 {
                        Err(e) if b == 0 => (!is_domain(e)).then(|| format!("wrong error {e:?}")),
                        Err(e) => Some(format!("Err({e:?})")),
                        Ok(_) if b == 0 => Some("Ok for b = 0".into()),
                        Ok(p)
                            if !(*p > 0.0 && *p <= 1.0) || *p * (b as f64 + 1.0) < 1.0 - 1e-12 =>
                        {
                            Some(format!("p {}", lit(*p)))
                        }
                        Ok(p) => (r2.as_ref().ok() != Some(p)).then(|| "not deterministic".into()),
                    },
                );
                let mut bd = BootDist::new(0.9).unwrap();
                cl(
                    c,
                    format!(
                        "run_serial(Scheme::{sch:?}, &[&(0..{n})], {n}, {b}, 7, stat, &mut BootDist::new(0.9)?)"
                    ),
                    || run_serial(sch, &base, n, b, 7, stat, &mut bd).map(|_| bd.finalize()),
                    move |r| match r {
                        Ok(ci) if b > 0 && !(ci.lower <= ci.upper) => Some(format!("{ci:?}")),
                        _ => None,
                    },
                );
            }
        }
    }

    // NullDist
    let vals = [
        3.0,
        -5.0,
        1.0,
        NAN,
        -NAN,
        INF,
        f64::NEG_INFINITY,
        0.0,
        -0.0,
        2.0,
        -2.0,
        7.0,
    ];
    for obs in [2.0, -2.0, 0.0, NAN, INF] {
        for s in SIDES {
            cl(
                c,
                format!(
                    "NullDist::new({}, {}) over {}",
                    lit(obs),
                    side_lit(s),
                    lits(&vals)
                ),
                || {
                    let mut all = NullDist::new(obs, s);
                    vals.iter().for_each(|&v| all.update(v));
                    let mut a = NullDist::new(obs, s);
                    vals[..5].iter().for_each(|&v| a.update(v));
                    let mut b = NullDist::new(obs, s);
                    vals[5..].iter().for_each(|&v| b.update(v));
                    let mut m = NullDist::empty();
                    m.merge(&a).unwrap();
                    m.merge(&b).unwrap();
                    m.merge(&NullDist::empty()).unwrap();
                    // reference: (count + 1)/(B + 1), NaN on either side counting
                    let t = |x: f64| match s {
                        Sidedness::Less => -x,
                        Sidedness::Greater => x,
                        Sidedness::TwoSided => x.abs(),
                    };
                    let cnt = vals.iter().filter(|&&v| !(t(v) < t(obs))).count();
                    (
                        all.finalize(),
                        m.finalize(),
                        (cnt as f64 + 1.0) / (vals.len() as f64 + 1.0),
                        (all.nan_count(), m.nan_count()),
                    )
                },
                move |&(a, m, want, nans)| {
                    if !(a == m || a.is_nan() && m.is_nan()) {
                        Some(format!("merged {} vs single {}", lit(m), lit(a)))
                    } else if nans != (2, 2) {
                        Some(format!("NaN draws counted {nans:?}, want 2"))
                    } else if obs.is_nan() {
                        (!a.is_nan()).then(|| format!("NaN observed gives {} (want NaN)", lit(a)))
                    } else if a != want {
                        Some(format!("{} vs (count + 1)/(B + 1) = {}", lit(a), lit(want)))
                    } else {
                        None
                    }
                },
            );
        }
    }
    cl(
        c,
        "NullDist::empty().finalize()".into(),
        || NullDist::empty().finalize(),
        |&p| (p != 1.0).then(|| lit(p)),
    );
    cl(
        c,
        "NullDist::new(1.0, Sidedness::Greater).finalize()".into(),
        || NullDist::new(1.0, Sidedness::Greater).finalize(),
        |&p| (p != 1.0).then(|| lit(p)),
    );

    // BootDist
    for l in LEVELS {
        cl(
            c,
            format!("BootDist::new({})", lit(l)),
            || BootDist::new(l).map(|_| ()),
            move |r| {
                let valid = l > 0.0 && l < 1.0;
                match r {
                    Ok(_) => (!valid).then(|| "Ok for invalid level".into()),
                    Err(e) => (valid || !is_prob(e)).then(|| format!("{e:?}")),
                }
            },
        );
    }
    let sets: Vec<Vec<f64>> = vec![
        vec![],
        vec![1.0],
        (0..101).map(|i| i as f64).collect(),
        vec![1.0, NAN, 3.0],
        vec![1.0, -NAN, 3.0],
        vec![f64::NEG_INFINITY, 0.0, INF],
        vec![2.0; 5],
        data(10_000, 9),
    ];
    for v in &sets {
        for l in [0.5, 0.95, 1.0 - 1e-12] {
            cl(
                c,
                format!("BootDist::new({}) over {}", lit(l), lits(v)),
                || {
                    let mut all = BootDist::new(l).unwrap();
                    v.iter().for_each(|&x| all.update(x));
                    let k = v.len() / 2;
                    let mut a = BootDist::new(l).unwrap();
                    v[..k].iter().for_each(|&x| a.update(x));
                    let mut b = BootDist::new(l).unwrap();
                    v[k..].iter().for_each(|&x| b.update(x));
                    let mut m = BootDist::empty();
                    m.merge(&a).unwrap();
                    m.merge(&b).unwrap();
                    (all.finalize(), m.finalize())
                },
                move |(a, m)| {
                    if format!("{a:?}") != format!("{m:?}") {
                        Some(format!("merged {m:?} vs single {a:?}"))
                    } else if v.is_empty() {
                        (!(a.lower.is_nan() && a.upper.is_nan()))
                            .then(|| format!("empty: {a:?} (documented NaN)"))
                    } else if a.level != l {
                        Some(format!("level {} not echoed", lit(a.level)))
                    } else if v.iter().any(|x| x.is_nan()) {
                        (!(a.lower.is_nan() && a.upper.is_nan()))
                            .then(|| format!("NaN draw: {a:?} (want NaN bounds)"))
                    } else if !(a.lower <= a.upper) {
                        Some(format!("{a:?}"))
                    } else {
                        None
                    }
                },
            );
        }
    }

    // p_fwe, min_p_value, null_z against direct counts
    let nulls: Vec<Vec<f64>> = vec![
        vec![0.5, 2.0, 1.0, 3.0],
        vec![1.0],
        vec![1.0, 1.0, 1.0],
        vec![NAN, 1.0, 2.0],
        vec![-NAN, 1.0, 2.0],
        vec![INF, f64::NEG_INFINITY, 0.0],
        vec![2.0, NAN, -NAN, 0.0, 5.0],
        vec![0.1; 4],
        vec![1.0, 0.1, 0.1, 0.1],
        vec![3e200, 1e200, 2e200],
        vec![3e-200, 1e-200, 2e-200],
        data(1000, 3),
    ];
    let stats = [
        0.0,
        1.0,
        2.0,
        3.0,
        NAN,
        -NAN,
        INF,
        f64::NEG_INFINITY,
        -1e300,
    ];
    for nm in &nulls {
        cl(
            c,
            format!("p_fwe(&{}, &{}, None)", lits(nm), lits(&stats)),
            || p_fwe(nm, &stats, None),
            |r| match r {
                Err(e) => Some(format!("{e:?}")),
                Ok(p) => {
                    let bb = nm.len() as f64;
                    let want: Vec<f64> = stats
                        .iter()
                        .map(|&s| {
                            if s.is_nan() {
                                NAN
                            } else {
                                nm.iter().filter(|&&v| v.is_nan() || v >= s).count() as f64 / bb
                            }
                        })
                        .collect();
                    let differ = |a: &f64, b: &f64| a != b && !(a.is_nan() && b.is_nan());
                    (p.len() != stats.len() || p.iter().zip(&want).any(|(a, b)| differ(a, b)))
                        .then(|| format!("{p:?} vs direct count {want:?}"))
                }
            },
        );
        cl(
            c,
            format!("null_z(&{})", lits(nm)),
            || null_z(nm),
            |r| {
                if nm.len() < 2 {
                    return (!matches!(r, Err(e) if is_domain(e)))
                        .then(|| format!("{r:?}, documented DomainError"));
                }
                // From the pairwise differences, without a mean:
                // z = Σ(s₀ − sᵢ) / √(Σ_{i<j} (sᵢ − sⱼ)²), in units of the largest draw.
                let unit = nm[1..]
                    .iter()
                    .fold(0.0_f64, |m, v| m.max(v.abs()))
                    .clamp(f64::MIN_POSITIVE, f64::MAX);
                let s: Vec<f64> = nm.iter().map(|v| v / unit).collect();
                let past: f64 = s[1..].iter().map(|v| s[0] - v).sum();
                let squares: f64 = (1..s.len())
                    .flat_map(|i| (1..i).map(move |j| (i, j)))
                    .map(|(i, j)| (s[i] - s[j]) * (s[i] - s[j]))
                    .sum();
                let want = past / squares.sqrt();
                match r {
                    Ok(z) if want.is_nan() => {
                        (!z.is_nan()).then(|| format!("{} vs pairwise form NaN", lit(*z)))
                    }
                    Ok(z) => (*z != want && rel(*z, want) > 1e-12)
                        .then(|| format!("{} vs pairwise form {}", lit(*z), lit(want))),
                    Err(e) => Some(format!("{e:?}")),
                }
            },
        );
    }
    cl(
        c,
        "p_fwe(&[], &[1.0], None)".into(),
        || p_fwe(&[], &[1.0], None),
        |r| (!matches!(r, Err(e) if is_domain(e))).then(|| format!("{r:?}")),
    );
    let groups: Vec<Vec<Vec<f64>>> = vec![
        vec![vec![3.0, 1.0, 4.0, 2.0]],
        vec![vec![3.0, 1.0, 4.0, 2.0], vec![0.0, 5.0, 1.0, 2.0]],
        vec![vec![NAN, 1.0, 2.0], vec![1.0, NAN, 0.0]],
        vec![
            vec![2.0, -NAN, 1.0],
            vec![2.0, 2.0, 2.0],
            vec![INF, 1.0, INF],
        ],
        vec![data(500, 4), data(500, 5), data(500, 6)],
        vec![vec![1.0, 2.0], vec![1.0]],
        vec![vec![]],
        vec![],
    ];
    for g in &groups {
        let refs: Vec<&[f64]> = g.iter().map(|v| v.as_slice()).collect();
        cl(
            c,
            format!(
                "min_p_value(&[{}], None)",
                g.iter()
                    .map(|v| format!("&{}", lits(v)))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            || min_p_value(&refs, None),
            |r| {
                if g.is_empty() || g[0].is_empty() {
                    return (!matches!(r, Err(e) if is_domain(e)))
                        .then(|| format!("{r:?}, documented DomainError"));
                }
                if g.iter().any(|v| v.len() != g[0].len()) {
                    return (!matches!(r, Err(e) if is_mismatch(e)))
                        .then(|| format!("{r:?}, documented MismatchedLengths"));
                }
                // documented O(K·B²) count
                let bn = g[0].len();
                // A NaN observed draw in any null gives NaN.
                if g.iter().any(|s| s[0].is_nan()) {
                    return (!matches!(r, Ok(p) if p.is_nan()))
                        .then(|| format!("{r:?}, documented NaN"));
                }
                let pk = |k: usize, b: usize| -> f64 {
                    let s = &g[k];
                    if s[b].is_nan() {
                        return 0.0;
                    }
                    s.iter().filter(|v| v.is_nan() || **v >= s[b]).count() as f64 / bn as f64
                };
                let m: Vec<f64> = (0..bn)
                    .map(|b| (0..g.len()).map(|k| pk(k, b)).fold(INF, f64::min))
                    .collect();
                let want = m.iter().filter(|&&v| v <= m[0]).count() as f64 / bn as f64;
                match r {
                    Ok(p) => {
                        (*p != want).then(|| format!("{} vs direct count {}", lit(*p), lit(want)))
                    }
                    Err(e) => Some(format!("{e:?}")),
                }
            },
        );
    }
}

pub(super) fn rng_fam(c: &mut Ctx) {
    let seeds = [
        (0u64, 0u64),
        (1, 0),
        (0, 1),
        (u64::MAX, u64::MAX),
        (42, 1 << 40),
    ];
    for &(s, d) in &seeds {
        cl(
            c,
            format!("CommonStatsRng::new({s}, {d}) vs new_tagged(.., STREAM_TAG_RESAMPLE)"),
            || {
                let mut a = CommonStatsRng::new(s, d);
                let mut b = CommonStatsRng::new_tagged(s, d, STREAM_TAG_RESAMPLE);
                (
                    (0..8).map(|_| a.next_u32()).collect::<Vec<_>>(),
                    (0..8).map(|_| b.next_u32()).collect::<Vec<_>>(),
                )
            },
            |(a, b)| (a != b).then(|| "streams differ".into()),
        );
        cl(
            c,
            format!("CommonStatsRng::new_tagged({s}, {d}, STREAM_TAG_SIGNFLIP) vs new({s}, {d})"),
            || {
                let mut a = CommonStatsRng::new(s, d);
                let mut b = CommonStatsRng::new_tagged(s, d, STREAM_TAG_SIGNFLIP);
                (
                    (0..8).map(|_| a.next_u32()).collect::<Vec<_>>(),
                    (0..8).map(|_| b.next_u32()).collect::<Vec<_>>(),
                )
            },
            |(a, b)| (a == b).then(|| "different tags give the same stream".into()),
        );
        for len in [0usize, 1, 3, 4, 5, 63, 64, 65, 1000] {
            cl(
                c,
                format!("CommonStatsRng::new({s}, {d}).fill_u32(&mut [0u32; {len}])"),
                || {
                    let mut a = CommonStatsRng::new(s, d);
                    let mut buf = vec![0u32; len];
                    a.fill_u32(&mut buf);
                    let mut b = CommonStatsRng::new(s, d);
                    let one: Vec<u32> = (0..len).map(|_| b.next_u32()).collect();
                    (buf, one, a.next_u32(), b.next_u32())
                },
                |(f, o, na, nb)| {
                    (f != o || na != nb).then(|| {
                        "fill_u32 differs from repeated next_u32 (words or end state)".into()
                    })
                },
            );
        }
        for n in [1u32, 2, 3, 1 << 31, (1 << 31) + 1, u32::MAX] {
            let nz = std::num::NonZeroU32::new(n).unwrap();
            cl(
                c,
                format!(
                    "{{ let mut r = CommonStatsRng::new({s}, {d}); (0..1000).map(|_| r.bounded(NonZeroU32::new({n}).unwrap())).collect::<Vec<_>>() }}"
                ),
                || {
                    let mut r = CommonStatsRng::new(s, d);
                    (0..1000).map(|_| r.bounded(nz)).collect::<Vec<_>>()
                },
                move |v| v.iter().find(|&&x| x >= n).map(|x| format!("{x} >= n")),
            );
        }
        cl(
            c,
            format!(
                "{{ let mut r = CommonStatsRng::new({s}, {d}); (0..100_000).map(|_| r.uniform()) }}"
            ),
            || {
                let mut r = CommonStatsRng::new(s, d);
                (0..100_000).map(|_| r.uniform()).collect::<Vec<_>>()
            },
            |v| {
                if let Some(x) = v.iter().find(|x| !(**x > 0.0 && **x < 1.0)) {
                    return Some(format!("uniform {} not in (0, 1)", lit(*x)));
                }
                let m = v.iter().sum::<f64>() / v.len() as f64;
                ((m - 0.5).abs() > 0.0046)
                    .then(|| format!("mean {} more than 5 sd from 0.5", lit(m)))
            },
        );
        cl(
            c,
            format!(
                "{{ let mut r = CommonStatsRng::new({s}, {d}); (0..100_000).map(|_| r.uniform52()) }}"
            ),
            || {
                let mut r = CommonStatsRng::new(s, d);
                (0..100_000).map(|_| r.uniform52()).collect::<Vec<_>>()
            },
            |v| {
                let lo = 2f64.powi(-53);
                if let Some(x) = v.iter().find(|x| !(**x >= lo && **x <= 1.0 - lo)) {
                    return Some(format!("uniform52 {} not in [2^-53, 1 - 2^-53]", lit(*x)));
                }
                let m = v.iter().sum::<f64>() / v.len() as f64;
                ((m - 0.5).abs() > 0.0046)
                    .then(|| format!("mean {} more than 5 sd from 0.5", lit(m)))
            },
        );
    }
    cl(
        c,
        "CommonStatsRng::new(1, 1).bounded(NonZeroU32::MIN) x 100".into(),
        || {
            let mut r = CommonStatsRng::new(1, 1);
            (0..100)
                .map(|_| r.bounded(std::num::NonZeroU32::MIN))
                .collect::<Vec<_>>()
        },
        |v| {
            v.iter()
                .any(|&x| x != 0)
                .then(|| "bounded(NonZeroU32::MIN) != 0".into())
        },
    );
}
