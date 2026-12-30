//! `dist`.
use super::*;

// Parameter grids, moderate to extreme. `crash_b.rs` sweeps cdf, sf, density and
// quantile at parameters up to `f64::MAX`.
const NM: [f64; 6] = [0.0, -1e300, 1e300, 1e-300, f64::MIN, f64::MAX];
const SC: [f64; 7] = [f64::MIN_POSITIVE, 1e-300, 1e-10, 1.0, 1e10, 1e300, f64::MAX];
const TDF: [f64; 14] = [
    f64::MIN_POSITIVE,
    1e-300,
    1e-10,
    0.5,
    1.0,
    2.0,
    3.0,
    4.0,
    4.5,
    30.0,
    1e10,
    1e300,
    f64::MAX,
    INF,
];
const CHI: [f64; 11] = [
    f64::MIN_POSITIVE,
    1e-300,
    1e-10,
    0.5,
    1.0,
    2.0,
    10.0,
    1e10,
    1e30,
    1e300,
    f64::MAX,
];
const FDF: [f64; 12] = [
    f64::MIN_POSITIVE,
    1e-300,
    1e-10,
    0.5,
    1.0,
    2.0,
    4.0,
    8.5,
    1e10,
    1e100,
    1e300,
    f64::MAX,
];
const UNI: [(f64, f64); 7] = [
    (f64::MIN, f64::MAX),
    (0.0, 1.0),
    (-1e300, 1e300),
    (-1e-300, 1e-300),
    (1e15, 1e15 + 2.0),
    (-5.0, -4.0),
    (0.0, 1e-300),
];
const CL: [f64; 3] = [0.0, 1e300, f64::MAX];
const CS: [f64; 5] = [f64::MIN_POSITIVE, 1e-300, 1.0, 1e300, f64::MAX];
const WK: [f64; 12] = [
    f64::MIN_POSITIVE,
    1e-300,
    1e-3,
    0.01,
    0.1,
    0.5,
    1.0,
    2.0,
    10.0,
    1e3,
    1e300,
    f64::MAX,
];
const WS: [f64; 5] = [f64::MIN_POSITIVE, 1e-300, 1.0, 1e300, f64::MAX];
const LM: [f64; 6] = [f64::MIN, -1e3, 0.0, 1e3, 1e300, f64::MAX];
const LS: [f64; 8] = [
    f64::MIN_POSITIVE,
    1e-300,
    0.5,
    1.0,
    30.0,
    1e3,
    1e300,
    f64::MAX,
];
const GK: [f64; 10] = [
    f64::MIN_POSITIVE,
    1e-300,
    1e-10,
    0.5,
    1.0,
    10.0,
    1e10,
    1e30,
    1e300,
    f64::MAX,
];
const GR: [f64; 5] = [f64::MIN_POSITIVE, 1e-300, 1.0, 1e300, f64::MAX];
const BS: [f64; 9] = [
    f64::MIN_POSITIVE,
    1e-300,
    1e-10,
    0.5,
    1.0,
    2.0,
    1e10,
    1e300,
    f64::MAX,
];
const IGP: [f64; 9] = [
    f64::MIN_POSITIVE,
    1e-300,
    1e-100,
    1e-10,
    1.0,
    1e10,
    1e100,
    1e300,
    f64::MAX,
];
const BP: [f64; 7] = [0.0, 5e-324, 1e-300, 0.3, 0.5, 1.0 - 1e-16, 1.0];
const BN: [i64; 6] = [0, 1, 10, 1000, 1 << 31, 1 << 53];
const BNP: [f64; 8] = [0.0, 5e-324, 1e-300, 1e-10, 0.3, 0.5, 1.0 - 1e-10, 1.0];
const PL: [f64; 11] = [
    0.0,
    5e-324,
    1e-300,
    1e-10,
    0.5,
    10.0,
    1e6,
    1e15,
    1e19,
    1e300,
    f64::MAX,
];
const GP: [f64; 6] = [5e-324, 1e-300, 1e-10, 1e-4, 0.3, 1.0];
const NBR: [f64; 10] = [
    5e-324,
    1e-300,
    1e-10,
    0.5,
    1.0,
    10.0,
    1e10,
    1e100,
    1e300,
    f64::MAX,
];
const NBP: [f64; 6] = [f64::MIN_POSITIVE, 1e-300, 1e-10, 0.3, 1.0 - 1e-10, 1.0];
const HG: [(i64, i64, i64); 10] = [
    (10, 3, 4),
    (100, 50, 50),
    (100_000, 50_000, 50_000),
    (1000, 0, 10),
    (1000, 1000, 10),
    (1000, 10, 0),
    (1000, 10, 1000),
    (1 << 31, 5, 7),
    (1 << 53, 1 << 52, 1000),
    (1 << 53, (1 << 53) - 50, 1 << 52),
];

macro_rules! one {
    ($c:expr, $f:ident, $t:ident, $g:expr) => {
        for &a in $g.iter() {
            if let Ok(d) = $t::new(a) {
                $f(
                    $c,
                    &format!("{}::new({}).unwrap()", stringify!($t), lit(a)),
                    &d,
                );
            }
        }
    };
}
macro_rules! two {
    ($c:expr, $f:ident, $t:ident, $g1:expr, $g2:expr) => {
        for &a in $g1.iter() {
            for &b in $g2.iter() {
                if let Ok(d) = $t::new(a, b) {
                    $f(
                        $c,
                        &format!("{}::new({}, {}).unwrap()", stringify!($t), lit(a), lit(b)),
                        &d,
                    );
                }
            }
        }
    };
}
macro_rules! cont_sampled {
    ($c:expr, $f:ident) => {{
        two!($c, $f, Normal, NM, SC);
        one!($c, $f, StudentT, TDF);
        one!($c, $f, ChiSquared, CHI);
        two!($c, $f, FisherF, FDF, FDF);
        for &(a, b) in UNI.iter() {
            if let Ok(d) = Uniform::new(a, b) {
                $f(
                    $c,
                    &format!("Uniform::new({}, {}).unwrap()", lit(a), lit(b)),
                    &d,
                );
            }
        }
        one!($c, $f, Exponential, SC);
        two!($c, $f, Cauchy, CL, CS);
        two!($c, $f, Weibull, WK, WS);
        two!($c, $f, LogNormal, LM, LS);
        two!($c, $f, Gamma, GK, GR);
        two!($c, $f, Beta, BS, BS);
        two!($c, $f, InverseGaussian, IGP, IGP);
    }};
}
macro_rules! disc_all {
    ($c:expr, $f:ident) => {{
        one!($c, $f, Bernoulli, BP);
        for &n in BN.iter() {
            for &p in BNP.iter() {
                if let Ok(d) = Binomial::new(n, p) {
                    $f($c, &format!("Binomial::new({n}, {}).unwrap()", lit(p)), &d);
                }
            }
        }
        one!($c, $f, Poisson, PL);
        one!($c, $f, Geometric, GP);
        two!($c, $f, NegBinomial, NBR, NBP);
        for &(a, b, k) in HG.iter() {
            if let Ok(d) = Hypergeometric::new(a, b, k) {
                $f(
                    $c,
                    &format!("Hypergeometric::new({a}, {b}, {k}).unwrap()"),
                    &d,
                );
            }
        }
    }};
}
// StudentizedRange: about 13 ms per cdf call, so a tiny grid.
const SRP: [(f64, f64); 3] = [(2.0, 2.0), (10.0, 1e6), (3.0, 1e-300)];

fn d_moments<D: Distribution>(c: &mut Ctx, n: &str, d: &D) {
    let (lo, hi) = (d.support_min().as_f64(), d.support_max().as_f64());
    cl(
        c,
        format!("({n}.support_min(), {n}.support_max())"),
        || (lo, hi),
        |&(lo, hi)| (!(lo <= hi)).then(|| format!("{} > {}", lit(lo), lit(hi))),
    );
    cl(
        c,
        format!("{n}.mean()"),
        || d.mean(),
        |m| match m {
            Some(v) if v.is_nan() => Some("Some(NaN)".into()),
            Some(v) if *v < lo || *v > hi => Some(format!(
                "mean {} outside the support [{}, {}]",
                lit(*v),
                lit(lo),
                lit(hi)
            )),
            _ => None,
        },
    );
    cl(
        c,
        format!("{n}.variance()"),
        || d.variance(),
        |m| match m {
            Some(v) if !(*v >= 0.0) => Some(format!("Some({})", lit(*v))),
            _ => None,
        },
    );
    cl(
        c,
        format!("({n}.sd(), {n}.variance())"),
        || (d.sd(), d.variance()),
        |&(s, v)| match (s, v) {
            (Some(s), _) if !(s >= 0.0) => Some(format!("sd Some({})", lit(s))),
            // A variance past the f64 range still bounds the sd from one side.
            (Some(s), Some(v))
                if if v.is_normal() {
                    rel(s, v.sqrt()) > 4.0 * EPS
                } else if v > 1.0 {
                    s < 1.3e154
                } else {
                    s > 1.5e-154
                } =>
            {
                Some(format!("sd {} vs variance {}", lit(s), lit(v)))
            }
            (a, b) if a.is_some() != b.is_some() => Some(format!("sd {a:?} but variance {b:?}")),
            _ => None,
        },
    );
    cl(c, format!("{n}.skewness()"), || d.skewness(), some_nan);
    // Kurt >= 1 + skew², so excess kurtosis >= skew² − 2.
    cl(
        c,
        format!("({n}.skewness(), {n}.kurtosis_excess())"),
        || (d.skewness(), d.kurtosis_excess()),
        |&(s, k)| match (s, k) {
            (_, Some(k)) if k.is_nan() => Some("kurtosis Some(NaN)".into()),
            (Some(s), Some(k))
                if (s * s).is_finite() && k < s * s - 2.0 - 1e-9 * (s * s).max(1.0) =>
            {
                Some(format!(
                    "excess kurtosis {} < skew² − 2 = {}",
                    lit(k),
                    lit(s * s - 2.0)
                ))
            }
            _ => None,
        },
    );
    cl(c, format!("{n}.entropy()"), || d.entropy(), some_nan);
}

fn c_sample<D: Sampler>(c: &mut Ctx, n: &str, d: &D) {
    let (lo, hi) = (d.support_min().as_f64(), d.support_max().as_f64());
    // If these tail quantiles are finite, every draw should be finite too.
    let finite_tails = matches!((d.quantile(1e-12), d.isf(1e-12)), (Ok(a), Ok(b)) if a.is_finite() && b.is_finite());
    for &(seed, id) in &[(0u64, 0u64), (42, 7), (u64::MAX, u64::MAX)] {
        let g = move || {
            let mut r = CommonStatsRng::new(seed, id);
            (0..16).map(|_| d.sample(&mut r)).collect::<Vec<f64>>()
        };
        cl(
            c,
            format!(
                "{{ let d = {n}; let mut r = CommonStatsRng::new({seed}, {id}); (0..16).map(|_| d.sample(&mut r)).collect::<Vec<_>>() }}"
            ),
            || (g(), g()),
            |(a, b)| {
                if let Some(x) = a.iter().find(|x| !(**x >= lo && **x <= hi)) {
                    return Some(format!(
                        "draw {} outside the support [{}, {}]",
                        lit(*x),
                        lit(lo),
                        lit(hi)
                    ));
                }
                if finite_tails {
                    if let Some(x) = a.iter().find(|x| !x.is_finite()) {
                        return Some(format!(
                            "non-finite draw {} with finite 1e-12 tail quantiles",
                            lit(*x)
                        ));
                    }
                }
                a.iter()
                    .zip(b)
                    .any(|(x, y)| x.to_bits() != y.to_bits())
                    .then(|| "same seed, different draws".into())
            },
        );
    }
}

fn d_sample<D: DiscreteSampler>(c: &mut Ctx, n: &str, d: &D) {
    let (lo, hi) = (d.support_min().as_f64(), d.support_max().as_f64());
    for &(seed, id) in &[(0u64, 0u64), (42, 7), (u64::MAX, u64::MAX)] {
        let g = move || {
            let mut r = CommonStatsRng::new(seed, id);
            (0..16).map(|_| d.sample(&mut r)).collect::<Vec<i64>>()
        };
        cl(
            c,
            format!(
                "{{ let d = {n}; let mut r = CommonStatsRng::new({seed}, {id}); (0..16).map(|_| d.sample(&mut r)).collect::<Vec<_>>() }}"
            ),
            || (g(), g()),
            |(a, b)| {
                if let Some(k) = a
                    .iter()
                    .find(|k| !((**k as f64) >= lo && (**k as f64) <= hi))
                {
                    return Some(format!(
                        "draw {k} outside the support [{}, {}]",
                        lit(lo),
                        lit(hi)
                    ));
                }
                (a != b).then(|| "same seed, different draws".into())
            },
        );
    }
}

/// cdf(quantile(p)) ≈ p (sf(quantile(p)) ≈ 1 − p for p ≥ ½, where 1 − p is
/// exact), and sf(isf(q)) ≈ q. Tolerance 1e-10 relative, widened by the
/// conditioning |x|·f(x)/p and by one spacing of x times f(x).
fn c_roundtrip<D: ContinuousCdf + ContinuousDensity>(c: &mut Ctx, n: &str, d: &D) {
    let ps = [
        1e-300,
        1e-100,
        1e-10,
        0.1,
        0.5,
        0.9,
        1.0 - 1e-10,
        1.0 - EPS / 2.0,
    ];
    let tol = |q: f64, f: f64, target: f64| 1e-10 * target.max(q.abs() * f) + 4.0 * ulp(q) * f;
    for &p in &ps {
        // Or the best double: the target lies between the values at the neighbouring doubles.
        let lower = p < 0.5;
        let tail = move |x: f64| if lower { d.cdf(x) } else { d.sf(x) };
        cl(
            c,
            format!(
                "{{ let d = {n}; let q = d.quantile({})?; d.cdf(q) }}",
                lit(p)
            ),
            || {
                let q = d.quantile(p);
                q.map(|q| {
                    (
                        q,
                        tail(q),
                        d.density(q),
                        tail(q.next_down()),
                        tail(q.next_up()),
                    )
                })
            },
            |r| match r {
                Err(e) => Some(format!("Err({e:?}) for a valid p")),
                Ok((q, _, _, _, _)) if !q.is_finite() => None, // skip: the true quantile may overflow
                Ok((q, got, dens, below, above)) => {
                    let target = if lower { p } else { 1.0 - p };
                    let (lo_v, hi_v) = if lower {
                        (*below, *above)
                    } else {
                        (*above, *below)
                    };
                    let bracketed =
                        lo_v <= target * (1.0 + 1e-10) && hi_v >= target * (1.0 - 1e-10);
                    ((got - target).abs() > tol(*q, *dens, target) && !bracketed).then(|| {
                        format!(
                            "quantile {} gives {} {}, want {}",
                            lit(*q),
                            if lower { "cdf" } else { "sf" },
                            lit(*got),
                            lit(target)
                        )
                    })
                }
            },
        );
        if p < 0.5 {
            cl(
                c,
                format!("{{ let d = {n}; let q = d.isf({})?; d.sf(q) }}", lit(p)),
                || {
                    d.isf(p).map(|q| {
                        (
                            q,
                            d.sf(q),
                            d.density(q),
                            d.sf(q.next_down()),
                            d.sf(q.next_up()),
                        )
                    })
                },
                |r| match r {
                    Err(e) => Some(format!("Err({e:?}) for a valid q")),
                    Ok((q, _, _, _, _)) if !q.is_finite() => None,
                    Ok((q, s, dens, below, above)) => {
                        let bracketed = *above <= p * (1.0 + 1e-10) && *below >= p * (1.0 - 1e-10);
                        ((s - p).abs() > tol(*q, *dens, p) && !bracketed).then(|| {
                            format!("isf {} gives sf {}, want {}", lit(*q), lit(*s), lit(p))
                        })
                    }
                },
            );
        }
    }
    let (lo, hi) = (d.support_min().as_f64(), d.support_max().as_f64());
    if lo.is_finite() {
        cl(
            c,
            format!("{n}.cdf({})", lit(lo)),
            || d.cdf(lo),
            |&v| (v != 0.0).then(|| format!("cdf at the lower support edge = {}", lit(v))),
        );
    }
    if hi.is_finite() {
        cl(
            c,
            format!("{n}.sf({})", lit(hi)),
            || d.sf(hi),
            |&v| (v != 0.0).then(|| format!("sf at the upper support edge = {}", lit(v))),
        );
    }
}

/// Backward check of a discrete quantile: cdf(q) >= p and cdf(q − 1) < p.
fn d_quant<D: DiscreteCdf + Distribution>(c: &mut Ctx, n: &str, d: &D) {
    let ps = [
        0.0,
        5e-324,
        1e-300,
        1e-10,
        0.1,
        0.5,
        0.9,
        1.0 - 1e-10,
        1.0 - EPS / 2.0,
        1.0,
    ];
    let (lo, hi) = (d.support_min().as_f64(), d.support_max().as_f64());
    for &p in &ps {
        cl(
            c,
            format!(
                "{{ let d = {n}; let q = d.quantile({})?; (d.cdf(q), d.cdf(q - 1)) }}",
                lit(p)
            ),
            || {
                d.quantile(p)
                    .map(|q| (q, d.cdf(q), if q > i64::MIN { d.cdf(q - 1) } else { 0.0 }))
            },
            |r| match r {
                // documented: TooLarge when the quantile exceeds i64::MAX
                Err(e) => (!(is_too_large(e)
                    && ((p == 1.0 && hi.is_infinite()) || d.cdf(i64::MAX) < p)))
                    .then(|| format!("Err({e:?})")),
                Ok((q, f, fm)) => {
                    let delta = 1e-10 * p.min(1.0 - p) + 4e-16;
                    if (*q as f64) < lo || (*q as f64) > hi {
                        Some(format!("q = {q} outside the support"))
                    } else if *f < p - delta {
                        Some(format!("q = {q}: cdf(q) = {} < p", lit(*f)))
                    } else if (*q as f64) > lo && *fm >= p + delta && p < 1.0 {
                        Some(format!(
                            "q = {q}: cdf(q − 1) = {} >= p, q is not the smallest",
                            lit(*fm)
                        ))
                    } else {
                        None
                    }
                }
            },
        );
    }
}

pub(super) fn dist_moments(c: &mut Ctx) {
    cont_sampled!(c, d_moments);
    for &(k, df) in &SRP {
        if let Ok(d) = StudentizedRange::new(k, df) {
            d_moments(
                c,
                &format!("StudentizedRange::new({}, {}).unwrap()", lit(k), lit(df)),
                &d,
            );
        }
    }
    disc_all!(c, d_moments);
}

pub(super) fn dist_sample(c: &mut Ctx) {
    cont_sampled!(c, c_sample);
    disc_all!(c, d_sample);
}

/// `MultivariateNormal` on 2 × 2 factors from tiny to huge. A density, log
/// density or squared distance is NaN only at a NaN coordinate, and 0, −∞ and
/// +∞ at an infinite one; no draw is NaN.
pub(super) fn dist_mvn(c: &mut Ctx) {
    // `L`, column-major.
    let ls = [
        [1.0, 0.5, 0.0, 1.0],
        [1e-150, 1e-150, 0.0, 1e-150],
        [1e150, 1e150, 0.0, 1e150],
        [1.0, 1e8, 0.0, 1.0],
        [1.0, 1.0, 0.0, 1e-8],
        [f64::MIN_POSITIVE, 0.0, 0.0, f64::MAX],
        [1e-300, 1e300, 0.0, 1e-300],
    ];
    let xs = [
        [0.0, 0.0],
        [1.0, -2.0],
        [1e-300, 1e-300],
        [1e300, -1e300],
        [f64::MAX, f64::MAX],
        [INF, 0.0],
        [-INF, INF],
        [NAN, 1.0],
    ];
    for l in &ls {
        let n = format!(
            "MultivariateNormal::from_cholesky(&[0.0, 0.0], &{})?",
            lits(l)
        );
        let d = || MultivariateNormal::from_cholesky(&[0.0, 0.0], l).unwrap();
        for x in &xs {
            cl(
                c,
                format!(
                    "{{ let d = {n}; let x = {}; (d.log_density(&x)?, d.density(&x)?, d.mahalanobis_sq(&x)?) }}",
                    lits(x)
                ),
                || {
                    let d = d();
                    (
                        d.log_density(x).unwrap(),
                        d.density(x).unwrap(),
                        d.mahalanobis_sq(x).unwrap(),
                    )
                },
                |&(ln, f, m)| {
                    let ok = if x.iter().any(|v| v.is_nan()) {
                        ln.is_nan() && f.is_nan() && m.is_nan()
                    } else if nonfinite(x) {
                        ln == -INF && f == 0.0 && m == INF
                    } else {
                        !ln.is_nan() && f >= 0.0 && m >= 0.0
                    };
                    (!ok).then(|| format!("({}, {}, {})", lit(ln), lit(f), lit(m)))
                },
            );
        }
        cl(
            c,
            format!(
                "{{ let d = {n}; let mut r = CommonStatsRng::new(42, 7); let mut out = [0.0; 2]; (0..16).map(|_| d.sample(&mut r, &mut out).map(|()| out)).collect::<Vec<_>>() }}"
            ),
            || {
                let (d, mut r, mut out) = (d(), CommonStatsRng::new(42, 7), [0.0; 2]);
                (0..16)
                    .flat_map(|_| {
                        d.sample(&mut r, &mut out).unwrap();
                        out
                    })
                    .collect::<Vec<f64>>()
            },
            |v| {
                v.iter()
                    .any(|x| x.is_nan())
                    .then(|| format!("NaN draw: {}", lits(v)))
            },
        );
    }
}

pub(super) fn dist_roundtrip(c: &mut Ctx) {
    cont_sampled!(c, c_roundtrip);
    for &(k, df) in &SRP[..2] {
        if let Ok(d) = StudentizedRange::new(k, df) {
            let n = format!("StudentizedRange::new({}, {}).unwrap()", lit(k), lit(df));
            for p in [1e-10, 0.5, 0.95] {
                cl(
                    c,
                    format!(
                        "{{ let d = {n}; let q = d.quantile({})?; d.cdf(q) }}",
                        lit(p)
                    ),
                    || d.quantile(p).map(|q| (q, d.cdf(q), d.sf(q))),
                    move |r| match r {
                        Err(e) => Some(format!("Err({e:?})")),
                        Ok((q, f, s)) => {
                            let (got, target) = if p < 0.5 { (*f, p) } else { (*s, 1.0 - p) };
                            (rel(got, target) > 1e-8).then(|| {
                                format!(
                                    "quantile {} gives {}, want {}",
                                    lit(*q),
                                    lit(got),
                                    lit(target)
                                )
                            })
                        }
                    },
                );
            }
        }
    }
    disc_all!(c, d_quant);
}

fn ln_tail_chk(l: f64, v: f64, what: &str) -> Option<String> {
    if l.is_nan() || l > 0.0 {
        return Some(format!("{what} = {}", lit(l)));
    }
    (v >= 1e-300 && (l - v.ln()).abs() > 1e-9 + 1e-12 * l.abs())
        .then(|| format!("{what} {} vs ln of the value {}", lit(l), lit(v.ln())))
}

pub(super) fn dist_lntails(c: &mut Ctx) {
    let xs = [
        0.0, 1e-300, 1e-10, 0.1, 1.0, 3.0, 10.0, 1e3, 1e10, 1e100, INF, -1.0, NAN,
    ];
    for &a in &FDF {
        for &b in &FDF {
            let d = FisherF::new(a, b).unwrap();
            let n = format!("FisherF::new({}, {}).unwrap()", lit(a), lit(b));
            for &x in &xs {
                cl(
                    c,
                    format!("{n}.ln_cdf({})", lit(x)),
                    || (d.ln_cdf(x), d.cdf(x)),
                    |&(l, v)| {
                        if x.is_nan() {
                            None
                        } else {
                            ln_tail_chk(l, v, "ln_cdf")
                        }
                    },
                );
                cl(
                    c,
                    format!("{n}.ln_sf({})", lit(x)),
                    || (d.ln_sf(x), d.sf(x)),
                    |&(l, v)| {
                        if x.is_nan() {
                            None
                        } else {
                            ln_tail_chk(l, v, "ln_sf")
                        }
                    },
                );
            }
        }
    }
    for &a in &GK {
        for &b in &GR {
            let d = Gamma::new(a, b).unwrap();
            let n = format!("Gamma::new({}, {}).unwrap()", lit(a), lit(b));
            for &x in &xs {
                cl(
                    c,
                    format!("{n}.ln_cdf({})", lit(x)),
                    || (d.ln_cdf(x), d.cdf(x)),
                    |&(l, v)| {
                        if x.is_nan() {
                            None
                        } else {
                            ln_tail_chk(l, v, "ln_cdf")
                        }
                    },
                );
            }
        }
    }
    for &a in &IGP {
        for &b in &IGP {
            let d = InverseGaussian::new(a, b).unwrap();
            let n = format!("InverseGaussian::new({}, {}).unwrap()", lit(a), lit(b));
            for &x in &xs {
                cl(
                    c,
                    format!("{n}.ln_cdf({})", lit(x)),
                    || (d.ln_cdf(x), d.cdf(x)),
                    |&(l, v)| {
                        if x.is_nan() {
                            None
                        } else {
                            ln_tail_chk(l, v, "ln_cdf")
                        }
                    },
                );
                cl(
                    c,
                    format!("{n}.ln_sf({})", lit(x)),
                    || (d.ln_sf(x), d.sf(x)),
                    |&(l, v)| {
                        if x.is_nan() {
                            None
                        } else {
                            ln_tail_chk(l, v, "ln_sf")
                        }
                    },
                );
            }
        }
    }
    for &(k, df) in &SRP[..2] {
        let d = StudentizedRange::new(k, df).unwrap();
        let n = format!("StudentizedRange::new({}, {}).unwrap()", lit(k), lit(df));
        for x in [0.0, 1.0, 3.0, 30.0, INF] {
            cl(
                c,
                format!("{n}.ln_cdf({})", lit(x)),
                || (d.ln_cdf(x), d.cdf(x)),
                |&(l, v)| ln_tail_chk(l, v, "ln_cdf"),
            );
            cl(
                c,
                format!("{n}.ln_sf({})", lit(x)),
                || (d.ln_sf(x), d.sf(x)),
                |&(l, v)| ln_tail_chk(l, v, "ln_sf"),
            );
        }
    }
    // InverseGaussian far right tail: for μ < x ≪ μ²/λ, sf ≈ √(2λ/(πx)) (Lévy tail);
    // past μ²/λ it falls like e^{−λx/(2μ²)}.
    for (m, l, x) in [
        (1e100, 1e-100, 1e10),
        (1e100, 1e-100, 1e100),
        (1e100, 1e-100, 1e200),
        (1e100, 1e-100, 8.2e223),
        (1e100, 1e-100, 1e250),
        (1e10, 1e-10, 1e15),
    ] {
        cl(
            c,
            format!(
                "InverseGaussian::new({}, {}).unwrap().sf({})",
                lit(m),
                lit(l),
                lit(x)
            ),
            || InverseGaussian::new(m, l).unwrap().sf(x),
            move |&v| {
                let want = (2.0 * l / std::f64::consts::PI).sqrt() / x.sqrt();
                (rel(v, want) > 1e-6)
                    .then(|| format!("{} vs the Lévy tail √(2λ/(πx)) = {}", lit(v), lit(want)))
            },
        );
    }
    for (m, l, x) in [(1.0, 1e-100, 1e200), (1.0, 1e-100, 8e223), (1.0, 1.0, 1e10)] {
        cl(
            c,
            format!(
                "InverseGaussian::new({}, {}).unwrap().sf({})",
                lit(m),
                lit(l),
                lit(x)
            ),
            || InverseGaussian::new(m, l).unwrap().sf(x),
            move |&v| {
                // ln sf ≈ −λx/(2μ²) < −1e9: the sf underflows
                (v != 0.0)
                    .then(|| format!("{} past the cutoff μ²/λ (true value below 1e-300)", lit(v)))
            },
        );
    }
    // NegBinomial::from_mean_size: r = size, 1 - p = mu/(mu + size).
    let g = [
        5e-324,
        1e-300,
        1e-10,
        0.5,
        3.0,
        1e10,
        1e300,
        f64::MAX,
        INF,
        NAN,
        0.0,
        -1.0,
    ];
    for &mu in &g {
        for &size in &g {
            cl(
                c,
                format!("NegBinomial::from_mean_size({}, {})", lit(mu), lit(size)),
                || {
                    NegBinomial::from_mean_size(mu, size)
                        .map(|d| (d.mean(), d.variance(), d.mass(0)))
                },
                move |r| {
                    let valid = mu.is_finite() && size.is_finite() && mu >= 0.0 && size > 0.0;
                    // documented: ProbabilityOutOfRange when mu/(mu + size) is below
                    // MIN_POSITIVE at mu > 0 or rounds to 1
                    let pr = if (mu + size).is_finite() {
                        mu / (mu + size)
                    } else {
                        (0.5 * mu) / (0.5 * mu + 0.5 * size)
                    };
                    let subnormal = mu > 0.0 && pr < f64::MIN_POSITIVE;
                    match r {
                        Err(e) if valid && is_prob(e) && (subnormal || pr == 1.0) => None,
                        Ok(_) if subnormal => Some("Ok for a subnormal p".into()),
                        Err(e) if valid => Some(format!("Err({e:?}) for valid parameters")),
                        Err(e) => (!is_domain(e)).then(|| format!("wrong error {e:?}")),
                        Ok(_) if !valid => Some("Ok for invalid parameters".into()),
                        Ok((m, v, p0)) => {
                            let want_v = mu + mu * (mu / size);
                            if !(0.0..=1.0).contains(p0) {
                                Some(format!("mass(0) = {}", lit(*p0)))
                            } else if m.is_none_or(|m| rel(m, mu) > 1e-12) {
                                Some(format!("mean {m:?} vs mu {}", lit(mu)))
                            } else if want_v.is_finite() && v.is_none_or(|v| rel(v, want_v) > 1e-12)
                            {
                                Some(format!("variance {v:?} vs mu + mu²/size = {}", lit(want_v)))
                            } else {
                                None
                            }
                        }
                    }
                },
            );
        }
    }
}
