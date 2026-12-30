//! `special`.
use super::*;

pub(super) fn special_erf(c: &mut Ctx) {
    let xs = [
        f64::NEG_INFINITY,
        -f64::MAX,
        -1e300,
        -30.0,
        -6.0,
        -1.0,
        -1e-10,
        -1e-300,
        -5e-324,
        -0.0,
        0.0,
        5e-324,
        1e-300,
        1e-10,
        0.5,
        1.0,
        2.0,
        6.0,
        26.5,
        27.3,
        30.0,
        1e300,
        f64::MAX,
        INF,
    ];
    for &x in &xs {
        cl(
            c,
            format!("erf({})", lit(x)),
            || erf(x),
            |&v| (!(-1.0..=1.0).contains(&v)).then(|| format!("outside [-1, 1]: {}", lit(v))),
        );
        cl(
            c,
            format!("erfc({})", lit(x)),
            || erfc(x),
            |&v| (!(0.0..=2.0).contains(&v)).then(|| format!("outside [0, 2]: {}", lit(v))),
        );
        cl(
            c,
            format!("(erf(-{0}), -erf({0}))", lit(x)),
            || (erf(-x), -erf(x)),
            |&(a, b)| (rel(a, b) > 2.0 * EPS).then(|| format!("{} vs {}", lit(a), lit(b))),
        );
        cl(
            c,
            format!("erfc({0}) + erfc(-{0})", lit(x)),
            || erfc(x) + erfc(-x),
            |&s| ((s - 2.0).abs() > 1e-15).then(|| format!("sum {}", lit(s))),
        );
    }
    c.run(|| "erf(f64::NAN)".into(), || erf(NAN));
    c.run(|| "erfc(f64::NAN)".into(), || erfc(NAN));
    cl(
        c,
        "erf over the sorted grid".into(),
        || xs.iter().map(|&x| erf(x)).collect::<Vec<_>>(),
        |v| nondecr(v),
    );
    cl(
        c,
        "erfc over the sorted grid, negated".into(),
        || xs.iter().map(|&x| -erfc(x)).collect::<Vec<_>>(),
        |v| nondecr(v),
    );

    let ys = [
        -1.0,
        -1.0 + EPS / 2.0,
        -0.999999,
        -0.5,
        -1e-300,
        -5e-324,
        -0.0,
        0.0,
        5e-324,
        1e-300,
        1e-16,
        0.5,
        0.999999,
        1.0 - EPS / 2.0,
        1.0,
    ];
    for &y in &ys {
        let inside = y.abs() < 1.0;
        cl(
            c,
            format!("erf_inv({})", lit(y)),
            || erf_inv(y),
            move |&v| (inside && !v.is_finite()).then(|| format!("not finite: {}", lit(v))),
        );
        if inside {
            cl(
                c,
                format!("erf(erf_inv({}))", lit(y)),
                || erf(erf_inv(y)),
                move |&e| {
                    ((e - y).abs() > 1e-14 * y.abs() + 1e-323)
                        .then(|| format!("{} vs {}", lit(e), lit(y)))
                },
            );
            cl(
                c,
                format!("(erf_inv(-{0}), -erf_inv({0}))", lit(y)),
                || (erf_inv(-y), -erf_inv(y)),
                |&(a, b)| (rel(a, b) > 2.0 * EPS).then(|| format!("{} vs {}", lit(a), lit(b))),
            );
        }
    }
    cl(
        c,
        "erf_inv over the sorted grid".into(),
        || ys.iter().map(|&y| erf_inv(y)).collect::<Vec<_>>(),
        |v| nondecr(v),
    );
    for y in [-1.5, 1.5, NAN, INF, f64::NEG_INFINITY] {
        c.run(|| format!("erf_inv({})", lit(y)), || erf_inv(y));
    }
    let ps = [
        5e-324,
        1e-320,
        2.2e-308,
        1e-300,
        1e-100,
        1e-10,
        0.5,
        1.0,
        1.5,
        2.0 - 1e-10,
        2.0 - 2.0 * EPS,
    ];
    for &p in &ps {
        cl(
            c,
            format!("erfc_inv({})", lit(p)),
            || erfc_inv(p),
            |&v| (!v.is_finite()).then(|| format!("not finite: {}", lit(v))),
        );
        // erfc'(x)·x/erfc(x) ≈ 2x² is the conditioning of erfc at the root.
        cl(
            c,
            format!("erfc(erfc_inv({}))", lit(p)),
            || {
                let x = erfc_inv(p);
                (x, erfc(x))
            },
            move |&(x, e)| {
                let tol = 1e-13 * (2.0 * x * x).max(1.0) * p + 2e-323;
                ((e - p).abs() > tol).then(|| format!("{} vs {}", lit(e), lit(p)))
            },
        );
        if p >= 1.0 {
            cl(
                c,
                format!("(erfc_inv({0}), -erfc_inv(2.0 - {0}))", lit(p)),
                || (erfc_inv(p), -erfc_inv(2.0 - p)),
                |&(a, b)| (rel(a, b) > 1e-13).then(|| format!("{} vs {}", lit(a), lit(b))),
            );
        }
    }
    cl(
        c,
        "erfc_inv over the sorted grid, negated".into(),
        || ps.iter().map(|&p| -erfc_inv(p)).collect::<Vec<_>>(),
        |v| nondecr(v),
    );
    for p in [0.0, 2.0, -1.0, 3.0, NAN] {
        c.run(|| format!("erfc_inv({})", lit(p)), || erfc_inv(p));
    }
}

pub(super) fn special_gamma(c: &mut Ctx) {
    let pos = [
        5e-324,
        1e-300,
        1e-20,
        1e-5,
        0.5,
        1.0,
        1.5,
        2.0,
        2.5,
        3.0,
        10.0,
        100.0,
        171.0,
        171.6,
        172.0,
        1e3,
        1e6,
        1e15,
        1e100,
        1e300,
        f64::MAX,
        INF,
    ];
    let negs = [
        -0.5, -1.5, -2.5, -1e-300, -100.5, -170.5, -171.5, -200.5, -999_999.5,
    ];
    for &x in &pos {
        cl(
            c,
            format!("gamma({})", lit(x)),
            || gamma(x),
            |&v| (!(v > 0.0)).then(|| format!("not > 0: {}", lit(v))),
        );
        cl(c, format!("ln_gamma({})", lit(x)), || ln_gamma(x), not_nan);
        cl(
            c,
            format!("(ln_gamma({0}), gamma({0}).ln())", lit(x)),
            || (ln_gamma(x), gamma(x)),
            |&(l, g)| {
                if !(f64::MIN_POSITIVE..=f64::MAX).contains(&g) {
                    return None;
                }
                ((l - g.ln()).abs() > 1e-13 + 1e-14 * l.abs())
                    .then(|| format!("{} vs ln Γ = {}", lit(l), lit(g.ln())))
            },
        );
        if x <= 1e15 {
            cl(
                c,
                format!("ln_gamma({0} + 1.0) - ln_gamma({0})", lit(x)),
                || (ln_gamma(x + 1.0), ln_gamma(x)),
                move |&(a, b)| {
                    let tol = 4.0 * EPS * (a.abs() + b.abs()) + 1e-14 * x.ln().abs() + 1e-15;
                    ((a - b - x.ln()).abs() > tol)
                        .then(|| format!("difference {} vs ln x = {}", lit(a - b), lit(x.ln())))
                },
            );
        }
        cl(c, format!("digamma({})", lit(x)), || digamma(x), not_nan);
        if x <= 1e15 {
            cl(
                c,
                format!("digamma({0} + 1.0) - digamma({0})", lit(x)),
                || (digamma(x + 1.0), digamma(x)),
                move |&(a, b)| {
                    let tol = 1e-13 * (a.abs() + b.abs() + 1.0 / x);
                    ((a - b - 1.0 / x).abs() > tol)
                        .then(|| format!("difference {} vs 1/x = {}", lit(a - b), lit(1.0 / x)))
                },
            );
        }
    }
    // documented: relative error <= 1e-14 on [1e-6, 1e6] away from the root at 1.46
    cl(
        c,
        "digamma(1.0)".into(),
        || digamma(1.0),
        |&v| (rel(v, -0.577_215_664_901_532_9) > 1e-14).then(|| lit(v)),
    );
    cl(
        c,
        "digamma(0.5)".into(),
        || digamma(0.5),
        |&v| (rel(v, -1.963_510_026_021_423_5) > 1e-14).then(|| lit(v)),
    );
    for &x in &negs {
        cl(c, format!("gamma({})", lit(x)), || gamma(x), not_nan);
        // Documented: ln_gamma is ln|Γ(x)| off the poles.
        cl(
            c,
            format!("(ln_gamma({0}), gamma({0}))", lit(x)),
            || (ln_gamma(x), gamma(x)),
            move |&(l, g)| {
                if (f64::MIN_POSITIVE..=f64::MAX).contains(&g.abs()) {
                    ((l - g.abs().ln()).abs() > 1e-12 + 1e-13 * l.abs())
                        .then(|| format!("{} vs ln|Γ| = {}", lit(l), lit(g.abs().ln())))
                } else {
                    l.is_nan().then(|| "NaN off the poles".into())
                }
            },
        );
        cl(c, format!("digamma({})", lit(x)), || digamma(x), not_nan);
        // Reflection at half-integers: cot(π(n + ½)) = 0, so ψ(x) = ψ(1 − x).
        let n = -x - 0.5;
        if n.fract() == 0.0 {
            cl(
                c,
                format!("(digamma({0}), digamma(1.0 - {0}))", lit(x)),
                || (digamma(x), digamma(1.0 - x)),
                move |&(a, b)| {
                    ((a - b).abs() > 1e-15 * (n + 2.0) * a.abs().max(1.0))
                        .then(|| format!("{} vs {}", lit(a), lit(b)))
                },
            );
        }
    }
    for x in [-1.0, -2.0, -0.0, f64::NEG_INFINITY, NAN] {
        c.run(|| format!("gamma({})", lit(x)), || gamma(x));
        c.run(|| format!("ln_gamma({})", lit(x)), || ln_gamma(x));
    }
    for x in [
        -1.0,
        -2.0,
        -0.0,
        -9007199254740992.0, // -2^53
        -1e300,
        f64::MIN,
        f64::NEG_INFINITY,
        NAN,
    ] {
        c.run(|| format!("digamma({})", lit(x)), || digamma(x));
    }

    let ab = [
        5e-324,
        1e-300,
        1e-20,
        0.5,
        1.0,
        2.5,
        10.0,
        1e3,
        1e15,
        1e300,
        f64::MAX,
    ];
    for &a in &ab {
        for &b in &ab {
            cl(
                c,
                format!("beta({}, {})", lit(a), lit(b)),
                || beta(a, b),
                |&v| (!(v >= 0.0)).then(|| format!("not >= 0: {}", lit(v))),
            );
            cl(
                c,
                format!("ln_beta({}, {})", lit(a), lit(b)),
                || ln_beta(a, b),
                not_nan,
            );
            cl(
                c,
                format!("(ln_beta({0}, {1}), ln_beta({1}, {0}))", lit(a), lit(b)),
                || (ln_beta(a, b), ln_beta(b, a)),
                |&(u, v)| (rel(u, v) > EPS).then(|| format!("{} vs {}", lit(u), lit(v))),
            );
        }
        // B(a, 1) = 1/a.
        cl(
            c,
            format!("ln_beta({}, 1.0)", lit(a)),
            || ln_beta(a, 1.0),
            move |&v| {
                ((v + a.ln()).abs() > 4.0 * EPS * a.ln().abs().max(1.0))
                    .then(|| format!("{} vs -ln a = {}", lit(v), lit(-a.ln())))
            },
        );
    }
    for a in [0.0, -1.0, NAN, INF] {
        c.run(|| format!("beta({}, 1.0)", lit(a)), || beta(a, 1.0));
        c.run(|| format!("ln_beta({}, 1.0)", lit(a)), || ln_beta(a, 1.0));
    }

    let ls: Vec<Vec<f64>> = vec![
        vec![],
        vec![NAN],
        vec![1.0, NAN],
        vec![INF],
        vec![INF, INF],
        vec![f64::NEG_INFINITY],
        vec![f64::NEG_INFINITY, f64::NEG_INFINITY],
        vec![INF, f64::NEG_INFINITY],
        vec![f64::MAX, f64::MAX],
        vec![1e308, 1e308],
        vec![0.0, 0.0],
        vec![-1e308, 0.0],
        vec![1000.0, 1000.0],
        vec![-1000.0, -1000.0],
        vec![5e-324],
        vec![0.0; 100_000],
    ];
    for x in &ls {
        cl(
            c,
            format!("logsumexp(&{})", lits(x)),
            || logsumexp(x),
            |&v| {
                if x.is_empty() {
                    return (v != f64::NEG_INFINITY)
                        .then(|| format!("empty: {} (documented -inf)", lit(v)));
                }
                if x.iter().any(|y| y.is_nan()) {
                    return (!v.is_nan())
                        .then(|| format!("NaN input: {} (documented NaN)", lit(v)));
                }
                let m = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                if m.is_infinite() {
                    return (v != m).then(|| format!("{} vs max {}", lit(v), lit(m)));
                }
                let hi = m + (x.len() as f64).ln();
                (!(v >= m - ulp(m) && v <= hi + 2.0 * ulp(hi))).then(|| {
                    format!(
                        "{} outside [max, max + ln n] = [{}, {}]",
                        lit(v),
                        lit(m),
                        lit(hi)
                    )
                })
            },
        );
    }
    // The switch points of `logit` and the ends of both ranges.
    let ps = [
        0.0,
        5e-324,
        1e-300,
        0.25 - EPS / 8.0,
        0.25,
        0.5,
        0.75,
        0.75 + EPS / 2.0,
        1.0 - EPS / 2.0,
        1.0,
    ];
    cl(
        c,
        "logit over the sorted grid".into(),
        || ps.map(logit),
        |v| nondecr(v),
    );
    let xs = [
        f64::NEG_INFINITY,
        -f64::MAX,
        -746.0,
        -745.0,
        -710.0,
        -708.0,
        -1.0,
        -5e-324,
        0.0,
        5e-324,
        1.0,
        37.0,
        710.0,
        f64::MAX,
        INF,
    ];
    cl(
        c,
        "logistic over the sorted grid".into(),
        || xs.map(logistic),
        |v| nondecr(v),
    );
}

pub(super) fn special_incgamma(c: &mut Ctx) {
    let aa = [
        5e-324,
        1e-300,
        1e-20,
        1e-3,
        0.5,
        1.0,
        2.5,
        7.9,
        10.0,
        99.0,
        101.0,
        1e4,
        1e8,
        1e15,
        1e30,
        1e100,
        1e300,
        f64::MAX,
    ];
    let xx = [
        0.0, 5e-324, 1e-300, 1e-20, 1e-3, 0.5, 1.0, 1.1, 2.5, 10.0, 100.0, 1e4, 1e8, 1e15, 2e16,
        5e16, 1e18, 1e30, 1e300, INF,
    ];
    for &a in &aa {
        for &x in &xx {
            let (la, lx) = (lit(a), lit(x));
            cl(c, format!("gamma_p({la}, {lx})"), || gamma_p(a, x), prob);
            cl(c, format!("gamma_q({la}, {lx})"), || gamma_q(a, x), prob);
            cl(
                c,
                format!("gamma_p({la}, {lx}) + gamma_q({la}, {lx})"),
                || gamma_p(a, x) + gamma_q(a, x),
                |&s| ((s - 1.0).abs() > 1e-12).then(|| format!("sum {}", lit(s))),
            );
            cl(
                c,
                format!("(ln_gamma_p({la}, {lx}), gamma_p({la}, {lx}))"),
                || (ln_gamma_p(a, x), gamma_p(a, x)),
                |&(l, p)| {
                    if l.is_nan() || l > 0.0 {
                        return Some(format!("ln_gamma_p = {}", lit(l)));
                    }
                    (p >= 1e-300 && (l - p.ln()).abs() > 1e-11 + 1e-13 * l.abs())
                        .then(|| format!("{} vs ln P = {}", lit(l), lit(p.ln())))
                },
            );
            cl(
                c,
                format!("(ln_gamma_q({la}, {lx}), gamma_q({la}, {lx}))"),
                || (ln_gamma_q(a, x), gamma_q(a, x)),
                |&(l, q)| {
                    if l.is_nan() || l > 0.0 {
                        return Some(format!("ln_gamma_q = {}", lit(l)));
                    }
                    (q >= 1e-300 && (l - q.ln()).abs() > 1e-11 + 1e-13 * l.abs())
                        .then(|| format!("{} vs ln Q = {}", lit(l), lit(q.ln())))
                },
            );
        }
        cl(
            c,
            format!("gamma_p({}, x) over the sorted x grid", lit(a)),
            || xx.iter().map(|&x| gamma_p(a, x)).collect::<Vec<_>>(),
            |v| {
                v.windows(2)
                    .position(|w| w[1] < w[0] * (1.0 - 1e-14))
                    .map(|i| {
                        format!(
                            "decreases at x = {}: {} then {}",
                            lit(xx[i + 1]),
                            lit(v[i]),
                            lit(v[i + 1])
                        )
                    })
            },
        );
        let la = lit(a);
        c.call(
            || format!("ln_gamma_p({la}, -1.0)"),
            || ln_gamma_p(a, -1.0),
            |&v| {
                (v != f64::NEG_INFINITY).then(|| format!("{} (documented -inf for x <= 0)", lit(v)))
            },
        );
        c.call(
            || format!("ln_gamma_q({la}, -1.0)"),
            || ln_gamma_q(a, -1.0),
            |&v| (v != 0.0).then(|| format!("{} (documented 0 for x <= 0)", lit(v))),
        );
        c.call(
            || format!("ln_gamma_q({la}, f64::INFINITY)"),
            || ln_gamma_q(a, INF),
            |&v| (v != f64::NEG_INFINITY).then(|| format!("{} (documented -inf)", lit(v))),
        );
        c.run(|| format!("gamma_p({la}, -1.0)"), || gamma_p(a, -1.0));
        c.run(|| format!("gamma_p({la}, f64::NAN)"), || gamma_p(a, NAN));
        c.run(|| format!("gamma_q({la}, f64::NAN)"), || gamma_q(a, NAN));
    }
    for a in [0.0, -1.0, NAN, INF] {
        for x in [0.5, 10.0, INF] {
            c.run(
                || format!("gamma_p({}, {})", lit(a), lit(x)),
                || gamma_p(a, x),
            );
            c.run(
                || format!("gamma_q({}, {})", lit(a), lit(x)),
                || gamma_q(a, x),
            );
            c.run(
                || format!("ln_gamma_p({}, {})", lit(a), lit(x)),
                || ln_gamma_p(a, x),
            );
            c.run(
                || format!("ln_gamma_q({}, {})", lit(a), lit(x)),
                || ln_gamma_q(a, x),
            );
        }
    }
}

pub(super) fn special_incbeta(c: &mut Ctx) {
    let ab = [
        5e-324, 1e-300, 1e-10, 0.1, 0.5, 1.0, 2.0, 8.0, 10.0, 150.0, 1e3, 5e4, 1e6, 1e15, 1e100,
    ];
    let xs = [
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
    let ps = [5e-324, 1e-300, 1e-10, 0.1, 0.5, 0.9, 1.0 - 1e-10, 1.0];
    for &a in &ab {
        for &b in &ab {
            let (la, lb) = (lit(a), lit(b));
            // documented: for min(a, b) >= 8 the error follows the conditioning (5.6e-8 relative at 1e15).
            let tol = if a.min(b) >= 1e6 { 1e-7 } else { 1e-12 };
            for &x in &xs {
                let lx = lit(x);
                cl(
                    c,
                    format!("beta_reg({la}, {lb}, {lx})"),
                    || beta_reg(a, b, x),
                    prob,
                );
                if x >= 0.5 || x == 0.0 {
                    // 1 − x is exact here.
                    cl(
                        c,
                        format!("beta_reg({la}, {lb}, {lx}) + beta_reg({lb}, {la}, 1.0 - {lx})"),
                        || beta_reg(a, b, x) + beta_reg(b, a, 1.0 - x),
                        move |&s| ((s - 1.0).abs() > tol).then(|| format!("sum {}", lit(s))),
                    );
                }
                cl(
                    c,
                    format!(
                        "(ln_beta_reg({la}, {lb}, {lx}, 1.0 - {lx}), beta_reg({la}, {lb}, {lx}))"
                    ),
                    || (ln_beta_reg(a, b, x, 1.0 - x), beta_reg(a, b, x)),
                    move |&(l, i)| {
                        if l.is_nan() || l > 0.0 {
                            return Some(format!("ln_beta_reg = {}", lit(l)));
                        }
                        (i >= 1e-300 && (l - i.ln()).abs() > 10.0 * tol + 1e-13 * l.abs())
                            .then(|| format!("{} vs ln I = {}", lit(l), lit(i.ln())))
                    },
                );
            }
            cl(
                c,
                format!("beta_reg({la}, {lb}, x) over the sorted x grid"),
                || xs.iter().map(|&x| beta_reg(a, b, x)).collect::<Vec<_>>(),
                |v| {
                    v.windows(2)
                        .position(|w| w[1] < w[0] * (1.0 - 1e-12))
                        .map(|i| {
                            format!(
                                "decreases at x = {}: {} then {}",
                                lit(xs[i + 1]),
                                lit(v[i]),
                                lit(v[i + 1])
                            )
                        })
                },
            );
            for &p in &ps {
                let lp = lit(p);
                // Root error δ·x: docs give ~5e-15 for a, b >= 1, growing as 1/a below.
                let delta = 1e-13 * (1.0 / a.min(b)).max(1.0);
                cl(
                    c,
                    format!(
                        "{{ let x = inv_beta_reg({la}, {lb}, {lp}); beta_reg({la}, {lb}, x) }}"
                    ),
                    || {
                        let x = inv_beta_reg(a, b, p);
                        (x, beta_reg(a, b, x))
                    },
                    move |&(x, i)| {
                        if !(0.0..=1.0).contains(&x) {
                            return Some(format!("root {} outside [0, 1]", lit(x)));
                        }
                        // I'(x) = x^(a-1)(1-x)^(b-1)/B(a, b): the slope that turns a root error into an I error.
                        let dens =
                            ((a - 1.0) * x.ln() + (b - 1.0) * (-x).ln_1p() - ln_beta(a, b)).exp();
                        let t = tol * p + dens * (delta * x + 2.0 * ulp(x));
                        // Or the best double: p lies between I at the neighbouring doubles (mass between two doubles).
                        let bracketed = beta_reg(a, b, x.next_down()) <= p * (1.0 + tol)
                            && beta_reg(a, b, x.next_up().min(1.0)) >= p * (1.0 - tol);
                        ((i - p).abs() > t && !bracketed)
                            .then(|| format!("root {}: I = {} vs p {}", lit(x), lit(i), lit(p)))
                    },
                );
            }
        }
    }
    for (a, b) in [(0.0, 1.0), (-1.0, 1.0), (NAN, 1.0), (INF, 1.0), (1.0, INF)] {
        for x in [0.3, -0.1, 1.1, NAN] {
            c.run(
                || format!("beta_reg({}, {}, {})", lit(a), lit(b), lit(x)),
                || beta_reg(a, b, x),
            );
        }
        c.run(
            || format!("inv_beta_reg({}, {}, 0.5)", lit(a), lit(b)),
            || inv_beta_reg(a, b, 0.5),
        );
    }
    for p in [0.0, -0.1, 1.1, NAN] {
        c.call(
            || format!("inv_beta_reg(2.0, 3.0, {})", lit(p)),
            || inv_beta_reg(2.0, 3.0, p),
            move |&v| {
                if !(0.0..=1.0).contains(&p) {
                    (!v.is_nan()).then(|| format!("{} (documented NaN outside [0, 1])", lit(v)))
                } else if p == 0.0 || p == 1.0 {
                    (v != p).then(|| format!("{} (documented {p})", lit(v)))
                } else {
                    None
                }
            },
        );
    }
}
