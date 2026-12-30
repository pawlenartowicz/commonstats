//! Crash test B: one group of families per class of bug (huge parameters, NaN,
//! overflow, cost, sizes, sizes derived from the data, scale, tiny and huge
//! shapes, slice statistics), each swept over every public function that could
//! have it. A correct implementation passes every check.
use crate::crash_harness::*;
use commonstats::StatError;
use commonstats::accum::moments::{CoMoment, Moments, Variance};
use commonstats::accum::simple::{MinMax, Sum};
use commonstats::accum::{self, Accumulator, Histogram, Mergeable, TDigest, quantile_edges};
use commonstats::density::{self, Bandwidth, Bins, Kde, Kernel, Rule};
use commonstats::dist::*;
use commonstats::special as sp;
use commonstats::special::incomplete::{ln_beta_reg, ln_gamma_p, ln_gamma_q};
use commonstats::{
    Ddof, Method, Ols, Proportion, ProportionH, ProportionMethod, Sidedness, linalg, resample,
};
use std::cell::Cell;
use std::sync::OnceLock;

const MAX: f64 = f64::MAX;
const EPS: f64 = f64::EPSILON;
const MINP: f64 = f64::MIN_POSITIVE;
const P52: f64 = 4503599627370496.0;
const P53: f64 = 9007199254740992.0;
const G1: [f64; 11] = [
    P52,
    P53 - 1.0,
    P53,
    P53 + 2.0,
    1e16,
    1e17,
    1e20,
    1e30,
    1e100,
    1e300,
    MAX,
];
const G3: [f64; 5] = [1.0, 1e154, 1e300, MAX / 2.0, MAX];
const G7: [f64; 10] = [
    5e-324,
    1e-310,
    1e-300,
    1e-200,
    1e-150,
    1e150,
    1e200,
    1e300,
    MAX / 2.0,
    MAX,
];
const G8: [f64; 10] = [
    5e-324, 1e-300, 1e-20, 1e-15, 1e-8, 1e8, 1e15, 1e20, 1e300, MAX,
];
const PS: [f64; 6] = [1e-300, 1e-10, 0.1, 0.5, 0.9, 1.0 - 1e-10];
const POS: [f64; 9] = [5e-324, 1e-300, 1e-10, 0.5, 1.0, 2.0, 1e10, 1e300, MAX];
const REAL: [f64; 13] = [
    -MAX, -1e300, -1e10, -1.0, -1e-10, 0.0, 1e-300, 1e-10, 1.0, 2.0, 1e10, 1e300, MAX,
];
const UNIT: [f64; 8] = [
    5e-324,
    1e-300,
    1e-10,
    0.25,
    0.5,
    0.75,
    1.0 - 1e-10,
    1.0 - EPS / 2.0,
];

// ---------------------------------------------------------------- helpers

thread_local! {
    /// Mirror of the harness call index (every call goes through `call`).
    static IDX: Cell<u64> = const { Cell::new(0) };
    /// Index of the last call before the current parameter set (MAX: no set).
    static SET: Cell<u64> = const { Cell::new(u64::MAX) };
}

/// The call index this child was restarted at (0 on the first start).
fn restart_at() -> u64 {
    static S: OnceLock<u64> = OnceLock::new();
    *S.get_or_init(|| {
        let a: Vec<String> = std::env::args().collect();
        if a.get(1).map(String::as_str) == Some("child") {
            a.get(3).and_then(|x| x.parse().ok()).unwrap_or(0)
        } else {
            0
        }
    })
}

/// `Ctx::call`, except that after a call of the current parameter set died or
/// hung, the rest of that set is not run (one death or hang per set).
fn call<T>(
    c: &mut Ctx,
    l: impl FnOnce() -> String,
    f: impl FnOnce() -> T,
    chk: impl FnOnce(&T) -> Option<String>,
) {
    let i = IDX.with(|n| {
        n.set(n.get() + 1);
        n.get()
    });
    let (s, set) = (restart_at(), SET.with(|x| x.get()));
    if set < s && s < i {
        c.call(
            || {
                format!(
                    "{} /* not run: call {s} of this parameter set died or hung */",
                    l()
                )
            },
            || (),
            |_| None,
        );
    } else {
        c.call(l, f, chk);
    }
}
fn run<T>(c: &mut Ctx, l: impl FnOnce() -> String, f: impl FnOnce() -> T) {
    call(c, l, f, |_| None);
}
fn set_begin() {
    SET.with(|x| x.set(IDX.with(|n| n.get())));
}
fn set_end() {
    SET.with(|x| x.set(u64::MAX));
}

/// `c.call` that also hands back the value (None when skipped or panicked).
fn cap<T: Clone>(
    c: &mut Ctx,
    l: impl FnOnce() -> String,
    f: impl FnOnce() -> T,
    chk: impl FnOnce(&T) -> Option<String>,
) -> Option<T> {
    let mut out = None;
    call(c, l, f, |v| {
        out = Some(v.clone());
        chk(v)
    });
    out
}

/// A pure check on captured values; always one call, so call order stays fixed.
fn check(c: &mut Ctx, l: impl FnOnce() -> String, f: impl FnOnce() -> Option<String>) {
    call(c, l, || (), |_| f());
}

fn want_nan(v: &f64) -> Option<String> {
    (!v.is_nan()).then(|| format!("expected NaN, got {}", lit(*v)))
}
fn want_err<T: std::fmt::Debug>(r: &Result<T, StatError>) -> Option<String> {
    r.as_ref()
        .ok()
        .map(|v| format!("expected Err, got Ok({v:?})"))
}
fn normal_finite(x: f64) -> bool {
    x.is_finite() && x.abs() >= MINP
}
fn phi(z: f64) -> f64 {
    0.5 * sp::erfc(-z / std::f64::consts::SQRT_2)
}
/// Pass when `got` is within `tol` (absolute) of `exp`.
fn near(c: &mut Ctx, l: impl FnOnce() -> String, got: Option<f64>, exp: f64, tol: f64) {
    check(c, l, || {
        let g = got?;
        ((g - exp).abs() > tol || g.is_nan())
            .then(|| format!("got {}, expected {} ± {:e}", lit(g), lit(exp), tol))
    });
}
/// Pass when `got` is within relative `tol` of `exp` (skip unless exp is a normal float).
fn near_rel(c: &mut Ctx, l: impl FnOnce() -> String, got: Option<f64>, exp: f64, tol: f64) {
    check(c, l, || {
        let g = got?;
        if !normal_finite(exp) {
            return None;
        }
        (rel(g, exp) > tol || g.is_nan()).then(|| {
            format!(
                "got {}, expected {} (rel {:.2e})",
                lit(g),
                lit(exp),
                rel(g, exp)
            )
        })
    });
}

trait Cont: ContinuousCdf + ContinuousDensity {}
impl<T: ContinuousCdf + ContinuousDensity> Cont for T {}
trait Disc: DiscreteCdf + DiscreteMass {}
impl<T: DiscreteCdf + DiscreteMass> Disc for T {}
type LnF = Box<dyn Fn(f64) -> f64>;

struct CD {
    l: String,
    d: Box<dyn Cont>,
    lnc: Option<LnF>,
    lns: Option<LnF>,
}
struct DD {
    l: String,
    d: Box<dyn Disc>,
}

/// Constructors run outside `c.call`: a value from a skipped call (after a
/// restart) would be None and change which calls follow.
fn ctor<T: Clone>(_c: &mut Ctx, _l: &str, f: impl FnOnce() -> Result<T, StatError>) -> Option<T> {
    f().ok()
}
fn plain<T: Cont + Clone + 'static>(
    c: &mut Ctx,
    l: String,
    f: impl FnOnce() -> Result<T, StatError>,
) -> Option<CD> {
    let d = ctor(c, &l, f)?;
    Some(CD {
        l: l + "?",
        d: Box::new(d),
        lnc: None,
        lns: None,
    })
}
fn dplain<T: Disc + Clone + 'static>(
    c: &mut Ctx,
    l: String,
    f: impl FnOnce() -> Result<T, StatError>,
) -> Option<DD> {
    let d = ctor(c, &l, f)?;
    Some(DD {
        l: l + "?",
        d: Box::new(d),
    })
}
fn normal(c: &mut Ctx, m: f64, s: f64) -> Option<CD> {
    plain(c, format!("Normal::new({}, {})", lit(m), lit(s)), || {
        Normal::new(m, s)
    })
}
fn cauchy(c: &mut Ctx, m: f64, s: f64) -> Option<CD> {
    plain(c, format!("Cauchy::new({}, {})", lit(m), lit(s)), || {
        Cauchy::new(m, s)
    })
}
fn uniform(c: &mut Ctx, a: f64, b: f64) -> Option<CD> {
    plain(c, format!("Uniform::new({}, {})", lit(a), lit(b)), || {
        Uniform::new(a, b)
    })
}
fn expo(c: &mut Ctx, r: f64) -> Option<CD> {
    plain(c, format!("Exponential::new({})", lit(r)), || {
        Exponential::new(r)
    })
}
fn weibull(c: &mut Ctx, k: f64, s: f64) -> Option<CD> {
    plain(c, format!("Weibull::new({}, {})", lit(k), lit(s)), || {
        Weibull::new(k, s)
    })
}
fn lognormal(c: &mut Ctx, m: f64, s: f64) -> Option<CD> {
    plain(c, format!("LogNormal::new({}, {})", lit(m), lit(s)), || {
        LogNormal::new(m, s)
    })
}
fn student(c: &mut Ctx, df: f64) -> Option<CD> {
    plain(c, format!("StudentT::new({})", lit(df)), || {
        StudentT::new(df)
    })
}
fn chisq(c: &mut Ctx, k: f64) -> Option<CD> {
    plain(c, format!("ChiSquared::new({})", lit(k)), || {
        ChiSquared::new(k)
    })
}
fn beta(c: &mut Ctx, a: f64, b: f64) -> Option<CD> {
    plain(c, format!("Beta::new({}, {})", lit(a), lit(b)), || {
        Beta::new(a, b)
    })
}
fn gamma(c: &mut Ctx, a: f64, r: f64) -> Option<CD> {
    let l = format!("Gamma::new({}, {})", lit(a), lit(r));
    let d = ctor(c, &l, || Gamma::new(a, r))?;
    Some(CD {
        l: l + "?",
        d: Box::new(d),
        lnc: Some(Box::new(move |x| d.ln_cdf(x))),
        lns: None,
    })
}
fn fisher(c: &mut Ctx, a: f64, b: f64) -> Option<CD> {
    let l = format!("FisherF::new({}, {})", lit(a), lit(b));
    let d = ctor(c, &l, || FisherF::new(a, b))?;
    Some(CD {
        l: l + "?",
        d: Box::new(d),
        lnc: Some(Box::new(move |x| d.ln_cdf(x))),
        lns: Some(Box::new(move |x| d.ln_sf(x))),
    })
}
fn invgauss(c: &mut Ctx, m: f64, s: f64) -> Option<CD> {
    let l = format!("InverseGaussian::new({}, {})", lit(m), lit(s));
    let d = ctor(c, &l, || InverseGaussian::new(m, s))?;
    Some(CD {
        l: l + "?",
        d: Box::new(d),
        lnc: Some(Box::new(move |x| d.ln_cdf(x))),
        lns: Some(Box::new(move |x| d.ln_sf(x))),
    })
}
fn srange(c: &mut Ctx, k: f64, df: f64) -> Option<CD> {
    let l = format!("StudentizedRange::new({}, {})", lit(k), lit(df));
    let d = ctor(c, &l, || StudentizedRange::new(k, df))?;
    Some(CD {
        l: l + "?",
        d: Box::new(d),
        lnc: Some(Box::new(move |x| d.ln_cdf(x))),
        lns: Some(Box::new(move |x| d.ln_sf(x))),
    })
}
/// `d.loc_scale(loc, scale)` of a `d` named `l`.
fn rescaled<T: Cont + Copy + 'static>(
    c: &mut Ctx,
    l: &str,
    d: Result<T, StatError>,
    loc: f64,
    scale: f64,
) -> Option<CD> {
    let l = format!("{l}?.loc_scale({}, {})", lit(loc), lit(scale));
    let d = ctor(c, &l, || d?.loc_scale(loc, scale))?;
    Some(CD {
        l: l + "?",
        d: Box::new(d),
        lnc: Some(Box::new(move |x| d.ln_cdf(x))),
        lns: Some(Box::new(move |x| d.ln_sf(x))),
    })
}
fn poisson(c: &mut Ctx, l: f64) -> Option<DD> {
    dplain(c, format!("Poisson::new({})", lit(l)), || Poisson::new(l))
}
fn negbin(c: &mut Ctx, r: f64, p: f64) -> Option<DD> {
    dplain(
        c,
        format!("NegBinomial::new({}, {})", lit(r), lit(p)),
        || NegBinomial::new(r, p),
    )
}
fn binom(c: &mut Ctx, n: i64, p: f64) -> Option<DD> {
    dplain(c, format!("Binomial::new({n}, {})", lit(p)), || {
        Binomial::new(n, p)
    })
}
fn hyper(c: &mut Ctx, n: i64, k: i64, m: i64) -> Option<DD> {
    dplain(c, format!("Hypergeometric::new({n}, {k}, {m})"), || {
        Hypergeometric::new(n, k, m)
    })
}
fn geom(c: &mut Ctx, p: f64) -> Option<DD> {
    dplain(c, format!("Geometric::new({})", lit(p)), || {
        Geometric::new(p)
    })
}

/// Captured (cdf, sf, density) at one point.
type Pt = (Option<f64>, Option<f64>, Option<f64>);

/// Invariants at each x, then the quantile checks. Returns the captured values.
fn cont_suite(c: &mut Ctx, d: &CD, xs: &[f64], ps: &[f64]) -> (Vec<Pt>, Vec<Option<f64>>) {
    set_begin();
    let l = &d.l;
    let mut pts = Vec::new();
    for &x in xs {
        let pdf = cap(
            c,
            || format!("{l}.density({})", lit(x)),
            || d.d.density(x),
            |v| (v.is_nan() || *v < 0.0).then(|| format!("density {}", lit(*v))),
        );
        let lpdf = cap(
            c,
            || format!("{l}.log_density({})", lit(x)),
            || d.d.log_density(x),
            not_nan,
        );
        check(
            c,
            || format!("{l}.density({x}) vs {l}.log_density({x}).exp()", x = lit(x)),
            || {
                let (p, e) = (pdf?, lpdf?.exp());
                (normal_finite(e) && rel(p, e) > 1e-9)
                    .then(|| format!("density {} but exp(log_density) {}", lit(p), lit(e)))
            },
        );
        let cdf = cap(c, || format!("{l}.cdf({})", lit(x)), || d.d.cdf(x), prob);
        let sf = cap(c, || format!("{l}.sf({})", lit(x)), || d.d.sf(x), prob);
        for (name, f, base) in [("ln_cdf", &d.lnc, cdf), ("ln_sf", &d.lns, sf)] {
            if let Some(f) = f {
                let v = cap(
                    c,
                    || format!("{l}.{name}({})", lit(x)),
                    || f(x),
                    |v| (v.is_nan() || *v > 0.0).then(|| format!("got {}", lit(*v))),
                );
                check(
                    c,
                    || {
                        format!(
                            "{l}.{name}({x}) vs {l}.{}({x}).ln()",
                            &name[3..],
                            x = lit(x)
                        )
                    },
                    || {
                        let (v, b) = (v?, base?);
                        if !normal_finite(b) {
                            return None;
                        }
                        let e = b.ln();
                        ((v - e).abs() > 1e-9 * e.abs().max(1.0))
                            .then(|| format!("{} vs ln {}", lit(v), lit(e)))
                    },
                );
            }
        }
        check(
            c,
            || format!("{l}.cdf({x}) + {l}.sf({x})", x = lit(x)),
            || {
                let (a, b, p) = (cdf?, sf?, pdf?);
                let tol = 1e-12 + 16.0 * EPS * x.abs() * p;
                (tol.is_finite() && !((a + b - 1.0).abs() <= tol))
                    .then(|| format!("cdf {} + sf {} = {}", lit(a), lit(b), lit(a + b)))
            },
        );
        pts.push((cdf, sf, pdf));
    }
    let qs = quant_suite(c, d, ps);
    set_end();
    (pts, qs)
}

/// Quantile/isf inside the support, monotone in p, not constant unless the
/// distribution is degenerate in f64 there. `ps` must be sorted.
fn quant_suite(c: &mut Ctx, d: &CD, ps: &[f64]) -> Vec<Option<f64>> {
    let l = &d.l;
    let (lo, hi) = cap(
        c,
        || format!("({l}.support_min(), {l}.support_max())"),
        || (d.d.support_min().as_f64(), d.d.support_max().as_f64()),
        |_| None,
    )
    .unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
    let inside = |r: &Result<f64, StatError>| match r {
        Ok(v) if v.is_nan() || *v < lo || *v > hi => Some(format!(
            "Ok({}) outside [{}, {}]",
            lit(*v),
            lit(lo),
            lit(hi)
        )),
        _ => None,
    };
    let mut qs = Vec::new();
    let mut is = Vec::new();
    for &p in ps {
        qs.push(
            cap(
                c,
                || format!("{l}.quantile({})", lit(p)),
                || d.d.quantile(p),
                inside,
            )
            .and_then(|r| r.ok()),
        );
        is.push(
            cap(c, || format!("{l}.isf({})", lit(p)), || d.d.isf(p), inside).and_then(|r| r.ok()),
        );
    }
    for (name, v, up) in [("quantile", &qs, true), ("isf", &is, false)] {
        check(
            c,
            || format!("{l}.{name}(p) monotone over p in {}", lits(ps)),
            || {
                let pv: Vec<(f64, f64)> = ps
                    .iter()
                    .zip(v.iter())
                    .filter_map(|(p, q)| q.map(|q| (*p, q)))
                    .collect();
                pv.windows(2)
                    .find(|w| if up { w[1].1 < w[0].1 } else { w[1].1 > w[0].1 })
                    .map(|w| {
                        format!(
                            "p {} -> {}, p {} -> {}",
                            lit(w[0].0),
                            lit(w[0].1),
                            lit(w[1].0),
                            lit(w[1].1)
                        )
                    })
            },
        );
    }
    // Constant quantile across 1e-300 .. 1-1e-10 is right only if cdf jumps from
    // <= 1e-300 to >= 1-1e-10 within one ulp of q.
    let idx: Vec<usize> = [1e-300, 1e-10, 0.5, 1.0 - 1e-10]
        .iter()
        .filter_map(|p| ps.iter().position(|x| x == p))
        .collect();
    let vals: Option<Vec<f64>> = if idx.len() == 4 {
        idx.iter().map(|&i| qs[i]).collect()
    } else {
        None
    };
    let constq = vals.filter(|v| v.iter().all(|q| *q == v[0])).map(|v| v[0]);
    call(
        c,
        || {
            format!(
                "{l}.quantile(p) for p in [1e-300, 1e-10, 0.5, 1-1e-10] all equal (cdf at next_down/next_up)"
            )
        },
        || constq.map(|q| (q, d.d.cdf(q.next_down()), d.d.cdf(q.next_up()))),
        |v| {
            let (q, a, b) = (*v)?;
            (!(a <= 1e-300 && b >= 1.0 - 1e-10)).then(|| {
                format!(
                    "all = {}; cdf(next_down) {}, cdf(next_up) {}",
                    lit(q),
                    lit(a),
                    lit(b)
                )
            })
        },
    );
    qs
}

fn nan_suite(c: &mut Ctx, d: &CD) {
    set_begin();
    let l = &d.l;
    let n = f64::NAN;
    call(c, || format!("{l}.cdf(f64::NAN)"), || d.d.cdf(n), want_nan);
    call(c, || format!("{l}.sf(f64::NAN)"), || d.d.sf(n), want_nan);
    call(
        c,
        || format!("{l}.density(f64::NAN)"),
        || d.d.density(n),
        want_nan,
    );
    call(
        c,
        || format!("{l}.log_density(f64::NAN)"),
        || d.d.log_density(n),
        want_nan,
    );
    if let Some(f) = &d.lnc {
        call(c, || format!("{l}.ln_cdf(f64::NAN)"), || f(n), want_nan);
    }
    if let Some(f) = &d.lns {
        call(c, || format!("{l}.ln_sf(f64::NAN)"), || f(n), want_nan);
    }
    call(
        c,
        || format!("{l}.quantile(f64::NAN)"),
        || d.d.quantile(n),
        want_err,
    );
    call(c, || format!("{l}.isf(f64::NAN)"), || d.d.isf(n), want_err);
    set_end();
}

/// Discrete invariants; also quantile(NaN) must be Err. Returns (cdf, sf, mass) per k.
fn disc_suite(c: &mut Ctx, d: &DD, ks: &[i64], ps: &[f64]) -> Vec<Pt> {
    set_begin();
    let l = &d.l;
    let mut out = Vec::new();
    for k in uniq(ks) {
        let m = cap(c, || format!("{l}.mass({k})"), || d.d.mass(k), prob);
        let lm = cap(
            c,
            || format!("{l}.log_mass({k})"),
            || d.d.log_mass(k),
            |v| (v.is_nan() || *v > 1e-15).then(|| format!("got {}", lit(*v))),
        );
        check(
            c,
            || format!("{l}.mass({k}) vs {l}.log_mass({k}).exp()"),
            || {
                let (m, e) = (m?, lm?.exp());
                (normal_finite(e) && rel(m, e) > 1e-9)
                    .then(|| format!("mass {} but exp(log_mass) {}", lit(m), lit(e)))
            },
        );
        let a = cap(c, || format!("{l}.cdf({k})"), || d.d.cdf(k), prob);
        let b = cap(c, || format!("{l}.sf({k})"), || d.d.sf(k), prob);
        check(
            c,
            || format!("{l}.cdf({k}) + {l}.sf({k})"),
            || {
                let (a, b) = (a?, b?);
                (!((a + b - 1.0).abs() <= 1e-12))
                    .then(|| format!("cdf {} + sf {} = {}", lit(a), lit(b), lit(a + b)))
            },
        );
        out.push((a, b, m));
    }
    let (lo, hi) = cap(
        c,
        || format!("({l}.support_min(), {l}.support_max())"),
        || (d.d.support_min().as_f64(), d.d.support_max().as_f64()),
        |_| None,
    )
    .unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
    let mut qs = Vec::new();
    for &p in ps {
        let q = cap(
            c,
            || format!("{l}.quantile({})", lit(p)),
            || d.d.quantile(p),
            |r| match r {
                Ok(v) if (*v as f64) < lo || (*v as f64) > hi => {
                    Some(format!("Ok({v}) outside [{}, {}]", lit(lo), lit(hi)))
                }
                _ => None,
            },
        );
        qs.push(q.and_then(|r| r.ok()));
    }
    check(
        c,
        || format!("{l}.quantile(p) monotone over p in {}", lits(ps)),
        || {
            let v: Vec<(f64, i64)> = ps
                .iter()
                .zip(&qs)
                .filter_map(|(p, q)| q.map(|q| (*p, q)))
                .collect();
            v.windows(2).find(|w| w[1].1 < w[0].1).map(|w| {
                format!(
                    "p {} -> {}, p {} -> {}",
                    lit(w[0].0),
                    w[0].1,
                    lit(w[1].0),
                    w[1].1
                )
            })
        },
    );
    call(
        c,
        || format!("{l}.quantile(f64::NAN)"),
        || d.d.quantile(f64::NAN),
        want_err,
    );
    set_end();
    out
}

/// Drop repeats, keeping first-occurrence order (deterministic).
fn uniq<T: PartialEq + Copy>(v: &[T]) -> Vec<T> {
    let mut o: Vec<T> = Vec::new();
    for x in v {
        if !o.contains(x) {
            o.push(*x);
        }
    }
    o
}

fn clamp_i(x: f64) -> i64 {
    if x >= 9.2e18 { i64::MAX } else { x as i64 }
}

// ---------------------------------------------------------------- B1 special

fn stirling(x: f64) -> f64 {
    (x - 0.5) * x.ln() - x + 0.918_938_533_204_672_8 + 1.0 / (12.0 * x)
}

fn b1_special(c: &mut Ctx) {
    for &a in &G1 {
        call(
            c,
            || format!("special::digamma({})", lit(a)),
            || sp::digamma(a),
            |v| {
                let e = a.ln() - 0.5 / a;
                (rel(*v, e) > 1e-12).then(|| format!("got {}, expected {}", lit(*v), lit(e)))
            },
        );
        call(
            c,
            || format!("special::ln_gamma({})", lit(a)),
            || sp::ln_gamma(a),
            |v| {
                let e = stirling(a);
                (rel(*v, e) > 1e-12).then(|| format!("got {}, expected {}", lit(*v), lit(e)))
            },
        );
        call(
            c,
            || format!("special::gamma({})", lit(a)),
            || sp::gamma(a),
            |v| (*v != f64::INFINITY).then(|| format!("got {}, expected inf", lit(*v))),
        );
        call(
            c,
            || format!("special::ln_beta({}, 1.0)", lit(a)),
            || sp::ln_beta(a, 1.0),
            |v| {
                let e = -a.ln();
                (rel(*v, e) > 1e-12).then(|| format!("got {}, expected {}", lit(*v), lit(e)))
            },
        );
        call(
            c,
            || format!("special::ln_beta({a}, {a})", a = lit(a)),
            || sp::ln_beta(a, a),
            |v| {
                let e = 0.5 * (2.0 * std::f64::consts::PI).ln()
                    - a * (2.0 * std::f64::consts::LN_2)
                    + 0.5 * std::f64::consts::LN_2
                    - 0.5 * a.ln();
                (rel(*v, e) > 1e-12).then(|| format!("got {}, expected {}", lit(*v), lit(e)))
            },
        );
        call(
            c,
            || format!("special::beta({}, 1.0)", lit(a)),
            || sp::beta(a, 1.0),
            |v| {
                let e = 1.0 / a;
                (normal_finite(e) && rel(*v, e) > 1e-12 || v.is_nan())
                    .then(|| format!("got {}, expected {}", lit(*v), lit(e)))
            },
        );
        for (dl, delta) in [("(1-1e-8)", -1e-8), ("", 0.0), ("(1+1e-8)", 1e-8)] {
            let x = a * (1.0 + delta);
            let lab = |f: &str| {
                format!(
                    "special::{f}({a}, {a}*{dl}) /* x = {x} */",
                    a = lit(a),
                    x = lit(x)
                )
            };
            let pe = phi(delta * a.sqrt());
            let p = cap(c, || lab("gamma_p"), || sp::gamma_p(a, x), prob);
            let q = cap(c, || lab("gamma_q"), || sp::gamma_q(a, x), prob);
            near(c, || lab("gamma_p") + " ≈ Φ(δ√a)", p, pe, 0.01);
            check(
                c,
                || lab("gamma_p") + " + " + &lab("gamma_q"),
                || {
                    let (p, q) = (p?, q?);
                    ((p + q - 1.0).abs() > 1e-12)
                        .then(|| format!("{} + {} = {}", lit(p), lit(q), lit(p + q)))
                },
            );
            let lp = cap(
                c,
                || lab("ln_gamma_p"),
                || ln_gamma_p(a, x),
                |v| (v.is_nan() || *v > 0.0).then(|| format!("got {}", lit(*v))),
            );
            let lq = cap(
                c,
                || lab("ln_gamma_q"),
                || ln_gamma_q(a, x),
                |v| (v.is_nan() || *v > 0.0).then(|| format!("got {}", lit(*v))),
            );
            if pe > 0.01 {
                near(c, || lab("ln_gamma_p") + " ≈ ln Φ(δ√a)", lp, pe.ln(), 0.05);
            }
            if pe < 0.99 {
                near(
                    c,
                    || lab("ln_gamma_q") + " ≈ ln Φ(-δ√a)",
                    lq,
                    (1.0 - pe).ln(),
                    0.05,
                );
            }
            // beta_reg(a, a, ½(1+δ)) ≈ Φ(δ√(2a+1))
            let xb = 0.5 * (1.0 + delta);
            let be = phi(delta * (2.0 * a + 1.0).sqrt());
            let lb = |f: &str| format!("special::{f}({a}, {a}, {x})", a = lit(a), x = lit(xb));
            let ib = cap(c, || lb("beta_reg"), || sp::beta_reg(a, a, xb), prob);
            near(c, || lb("beta_reg") + " ≈ Φ(δ√(2a+1))", ib, be, 0.01);
            let lib = cap(
                c,
                || {
                    format!(
                        "special::ln_beta_reg({a}, {a}, {x}, {y})",
                        a = lit(a),
                        x = lit(xb),
                        y = lit(1.0 - xb)
                    )
                },
                || ln_beta_reg(a, a, xb, 1.0 - xb),
                |v| (v.is_nan() || *v > 0.0).then(|| format!("got {}", lit(*v))),
            );
            if be > 0.01 {
                near(c, || lb("ln_beta_reg") + " ≈ ln Φ", lib, be.ln(), 0.05);
            }
        }
        // I_x(a, 1) = x^a exactly.
        for x in [1.0 - 1.0 / a, 0.5] {
            let e = (a * x.ln()).exp();
            let v = cap(
                c,
                || format!("special::beta_reg({}, 1.0, {})", lit(a), lit(x)),
                || sp::beta_reg(a, 1.0, x),
                prob,
            );
            near_rel(
                c,
                || format!("special::beta_reg({}, 1.0, {}) == x^a", lit(a), lit(x)),
                v,
                e,
                1e-9,
            );
        }
        let v = cap(
            c,
            || format!("special::inv_beta_reg({a}, {a}, 0.5)", a = lit(a)),
            || sp::inv_beta_reg(a, a, 0.5),
            not_nan,
        );
        near(
            c,
            || format!("special::inv_beta_reg({a}, {a}, 0.5) == 0.5", a = lit(a)),
            v,
            0.5,
            1e-9,
        );
    }
    // Large negative arguments: poles (integers) give NaN or ±inf, never a hang.
    let pole = |v: &f64| {
        v.is_finite()
            .then(|| format!("finite at a pole: {}", lit(*v)))
    };
    for x in [
        -1e16,
        -1e20,
        f64::NEG_INFINITY,
        -P53,
        -(P53 + 0.5),
        -P52,
        -1e300,
        -MAX,
        -1e9,
    ] {
        call(
            c,
            || format!("special::digamma({})", lit(x)),
            || sp::digamma(x),
            pole,
        );
        call(
            c,
            || format!("special::ln_gamma({})", lit(x)),
            || sp::ln_gamma(x),
            |v| {
                (*v != f64::INFINITY && !v.is_nan())
                    .then(|| format!("expected inf, got {}", lit(*v)))
            },
        );
        call(
            c,
            || format!("special::gamma({})", lit(x)),
            || sp::gamma(x),
            pole,
        );
    }
    // Half-integer below -2^50: ψ(x) = ψ(1-x) (π·cot = 0), ln|Γ(x)| = ln π − ln Γ(1−x).
    let x = -(P52 / 2.0 + 0.5);
    call(
        c,
        || format!("special::digamma({})", lit(x)),
        || sp::digamma(x),
        |v| {
            let e = (1.0 - x).ln() - 0.5 / (1.0 - x);
            (rel(*v, e) > 1e-12).then(|| format!("got {}, expected {}", lit(*v), lit(e)))
        },
    );
    call(
        c,
        || format!("special::ln_gamma({})", lit(x)),
        || sp::ln_gamma(x),
        |v| {
            let e = std::f64::consts::PI.ln() - stirling(1.0 - x);
            (rel(*v, e) > 1e-12).then(|| format!("got {}, expected {}", lit(*v), lit(e)))
        },
    );
    call(
        c,
        || format!("special::gamma({})", lit(x)),
        || sp::gamma(x),
        |v| (*v != 0.0).then(|| format!("got {}, expected ±0", lit(*v))),
    );
    for xs in [
        vec![MAX, MAX],
        vec![1e300, 1e300, -1e300],
        vec![f64::NEG_INFINITY, 0.0],
        vec![-MAX, -MAX],
    ] {
        let lab = lits(&xs);
        call(
            c,
            || format!("special::logsumexp(&{lab})"),
            || sp::logsumexp(&xs),
            |v| {
                let m = xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let e = m + xs.iter().map(|x| (x - m).exp()).sum::<f64>().ln();
                (rel(*v, e) > 1e-12).then(|| format!("got {}, expected {}", lit(*v), lit(e)))
            },
        );
    }
}

// ---------------------------------------------------------------- B1 dists

fn b1_gamma(c: &mut Ctx) {
    for &a in &G1 {
        let Some(d) = gamma(c, a, 1.0) else { continue };
        let ds = [-1e-8, 0.0, 1e-8];
        let xs: Vec<f64> = ds.iter().map(|t| a * (1.0 + t)).collect();
        let (pts, qs) = cont_suite(c, &d, &xs, &PS);
        for (i, t) in ds.iter().enumerate() {
            near(
                c,
                || format!("{}.cdf({}) ≈ Φ(δ√a)", d.l, lit(xs[i])),
                pts[i].0,
                phi(t * a.sqrt()),
                0.01,
            );
        }
        near_rel(
            c,
            || format!("{}.quantile(0.5) ≈ shape", d.l),
            qs[3],
            a,
            1e-9,
        );
    }
}
fn b1_chisq(c: &mut Ctx) {
    for &k in &G1 {
        let Some(d) = chisq(c, k) else { continue };
        let ds = [-1e-8, 0.0, 1e-8];
        let xs: Vec<f64> = ds.iter().map(|t| k * (1.0 + t)).collect();
        let (pts, qs) = cont_suite(c, &d, &xs, &PS);
        for (i, t) in ds.iter().enumerate() {
            near(
                c,
                || format!("{}.cdf({}) ≈ Φ(δk/√(2k))", d.l, lit(xs[i])),
                pts[i].0,
                phi(t * (k / 2.0).sqrt()),
                0.01,
            );
        }
        near_rel(c, || format!("{}.quantile(0.5) ≈ k", d.l), qs[3], k, 1e-9);
    }
}
fn b1_t(c: &mut Ctx) {
    let Some(z) = normal(c, 0.0, 1.0) else { return };
    let xs = [-10.0, -1.0, 0.0, 1.0, 10.0, 1e10];
    for &df in &G1 {
        let Some(d) = student(c, df) else { continue };
        let (pts, qs) = cont_suite(c, &d, &xs, &PS);
        for (i, &x) in xs.iter().enumerate() {
            near_rel(
                c,
                || format!("{}.cdf({}) ≈ Normal cdf", d.l, lit(x)),
                pts[i].0,
                z.d.cdf(x),
                1e-9,
            );
            near_rel(
                c,
                || format!("{}.sf({}) ≈ Normal sf", d.l, lit(x)),
                pts[i].1,
                z.d.sf(x),
                1e-9,
            );
            near_rel(
                c,
                || format!("{}.density({}) ≈ Normal density", d.l, lit(x)),
                pts[i].2,
                z.d.density(x),
                1e-9,
            );
        }
        for (i, &p) in PS.iter().enumerate() {
            let e = z.d.quantile(p).unwrap_or(f64::NAN);
            near_rel(
                c,
                || format!("{}.quantile({}) ≈ Normal quantile", d.l, lit(p)),
                qs[i],
                e,
                1e-9,
            );
        }
    }
}
fn b1_f(c: &mut Ctx) {
    for &a in &G1 {
        for (x, y) in [(a, a), (a, 10.0), (10.0, a)] {
            let Some(d) = fisher(c, x, y) else { continue };
            let (pts, _) = cont_suite(c, &d, &[0.5, 1.0, 2.0], &PS);
            if x == y {
                near(
                    c,
                    || format!("{}.cdf(1.0) == 0.5", d.l),
                    pts[1].0,
                    0.5,
                    1e-9,
                );
            }
        }
    }
}
fn b1_beta(c: &mut Ctx) {
    for &a in &G1 {
        if let Some(d) = beta(c, a, a) {
            let ds = [-1e-8, 0.0, 1e-8];
            let xs: Vec<f64> = ds.iter().map(|t| 0.5 * (1.0 + t)).collect();
            let (pts, qs) = cont_suite(c, &d, &xs, &PS);
            for (i, t) in ds.iter().enumerate() {
                near(
                    c,
                    || format!("{}.cdf({}) ≈ Φ(δ√(2a+1))", d.l, lit(xs[i])),
                    pts[i].0,
                    phi(t * (2.0 * a + 1.0).sqrt()),
                    0.01,
                );
            }
            near(
                c,
                || format!("{}.quantile(0.5) == 0.5", d.l),
                qs[3],
                0.5,
                1e-9,
            );
        }
        if let Some(d) = beta(c, a, 1.0) {
            let xs = [1.0 - 1.0 / a, 0.5];
            let (pts, _) = cont_suite(c, &d, &xs, &PS);
            for (i, &x) in xs.iter().enumerate() {
                near_rel(
                    c,
                    || format!("{}.cdf({}) == x^a", d.l, lit(x)),
                    pts[i].0,
                    (a * x.ln()).exp(),
                    1e-9,
                );
            }
        }
    }
}
fn b1_srange(c: &mut Ctx) {
    let r = srange(c, 3.0, 1e12);
    let rc = r
        .as_ref()
        .and_then(|r| cap(c, || format!("{}.cdf(3.0)", r.l), || r.d.cdf(3.0), prob));
    for df in [P53, 1e20, 1e300, MAX] {
        let Some(d) = srange(c, 3.0, df) else {
            continue;
        };
        let (pts, _) = cont_suite(c, &d, &[3.0], &[0.5, 0.95]);
        near(
            c,
            || {
                format!(
                    "{}.cdf(3.0) ≈ StudentizedRange::new(3.0, 1e12)?.cdf(3.0)",
                    d.l
                )
            },
            pts[0].0,
            rc.unwrap_or(f64::NAN),
            1e-6,
        );
    }
    for k in [1e6, P53] {
        let Some(d) = srange(c, k, 10.0) else {
            continue;
        };
        cont_suite(c, &d, &[5.0], &[0.5]);
    }
}
fn b1_disc(c: &mut Ctx) {
    let ds = [-1e-8, 0.0, 1e-8];
    for &lam in &G1 {
        let Some(d) = poisson(c, lam) else { continue };
        let ks: Vec<i64> = uniq(
            &ds.iter()
                .map(|t| clamp_i(lam * (1.0 + t)))
                .collect::<Vec<_>>(),
        );
        let pts = disc_suite(c, &d, &ks, &PS);
        for (i, &k) in ks.iter().enumerate() {
            near(
                c,
                || format!("{}.cdf({k}) ≈ Φ((k+½−λ)/√λ)", d.l),
                pts[i].0,
                phi((k as f64 + 0.5 - lam) / lam.sqrt()),
                0.01,
            );
        }
    }
    for &r in &G1 {
        let Some(d) = negbin(c, r, 0.5) else { continue };
        let ks: Vec<i64> = uniq(
            &ds.iter()
                .map(|t| clamp_i(r * (1.0 + t)))
                .collect::<Vec<_>>(),
        );
        let pts = disc_suite(c, &d, &ks, &PS);
        for (i, &k) in ks.iter().enumerate() {
            near(
                c,
                || format!("{}.cdf({k}) ≈ Φ((k+½−r)/√(2r))", d.l),
                pts[i].0,
                // `√2·√r`: `2r` overflows at r = f64::MAX.
                phi((k as f64 + 0.5 - r) / (2.0f64.sqrt() * r.sqrt())),
                0.01,
            );
        }
    }
    for n in [
        P52 as i64,
        P53 as i64 - 1,
        P53 as i64,
        P53 as i64 + 2,
        10_000_000_000_000_000,
        100_000_000_000_000_000,
        i64::MAX,
    ] {
        let Some(d) = binom(c, n, 0.5) else { continue };
        let h = n as f64 / 2.0;
        let ks: Vec<i64> = uniq(
            &ds.iter()
                .map(|t| clamp_i(h * (1.0 + t)))
                .collect::<Vec<_>>(),
        );
        let pts = disc_suite(c, &d, &ks, &PS);
        for (i, &k) in ks.iter().enumerate() {
            near(
                c,
                || format!("{}.cdf({k}) ≈ Φ((k+½−n/2)/√(n/4))", d.l),
                pts[i].0,
                phi((k as f64 + 0.5 - h) / (h / 2.0).sqrt()),
                0.01,
            );
        }
    }
}

// ---------------------------------------------------------------- B2 NaN

fn b2_special(c: &mut Ctx) {
    let n = f64::NAN;
    for (name, f) in [
        ("erf", sp::erf as fn(f64) -> f64),
        ("erfc", sp::erfc),
        ("erf_inv", sp::erf_inv),
        ("erfc_inv", sp::erfc_inv),
        ("gamma", sp::gamma),
        ("ln_gamma", sp::ln_gamma),
        ("digamma", sp::digamma),
        ("logit", sp::logit),
        ("logistic", sp::logistic),
    ] {
        call(
            c,
            || format!("special::{name}(f64::NAN)"),
            || f(n),
            want_nan,
        );
    }
    let mut grid: Vec<f64> = vec![0.5, 1.0, 10.0, 1e6];
    grid.extend(G1);
    for &a in &grid {
        let la = lit(a);
        call(
            c,
            || format!("special::beta(f64::NAN, {la})"),
            || sp::beta(n, a),
            want_nan,
        );
        call(
            c,
            || format!("special::beta({la}, f64::NAN)"),
            || sp::beta(a, n),
            want_nan,
        );
        call(
            c,
            || format!("special::ln_beta(f64::NAN, {la})"),
            || sp::ln_beta(n, a),
            want_nan,
        );
        call(
            c,
            || format!("special::ln_beta({la}, f64::NAN)"),
            || sp::ln_beta(a, n),
            want_nan,
        );
        for (name, f) in [
            ("gamma_p", sp::gamma_p as fn(f64, f64) -> f64),
            ("gamma_q", sp::gamma_q),
            ("ln_gamma_p", ln_gamma_p),
            ("ln_gamma_q", ln_gamma_q),
        ] {
            call(
                c,
                || format!("special::{name}({la}, f64::NAN)"),
                || f(a, n),
                want_nan,
            );
            call(
                c,
                || format!("special::{name}(f64::NAN, {la})"),
                || f(n, a),
                want_nan,
            );
        }
        call(
            c,
            || format!("special::beta_reg(f64::NAN, {la}, 0.5)"),
            || sp::beta_reg(n, a, 0.5),
            want_nan,
        );
        call(
            c,
            || format!("special::beta_reg({la}, f64::NAN, 0.5)"),
            || sp::beta_reg(a, n, 0.5),
            want_nan,
        );
        call(
            c,
            || format!("special::beta_reg({la}, {la}, f64::NAN)"),
            || sp::beta_reg(a, a, n),
            want_nan,
        );
        call(
            c,
            || format!("special::ln_beta_reg({la}, {la}, f64::NAN, f64::NAN)"),
            || ln_beta_reg(a, a, n, n),
            want_nan,
        );
        call(
            c,
            || format!("special::ln_beta_reg(f64::NAN, {la}, 0.5, 0.5)"),
            || ln_beta_reg(n, a, 0.5, 0.5),
            want_nan,
        );
        call(
            c,
            || format!("special::inv_beta_reg({la}, {la}, f64::NAN)"),
            || sp::inv_beta_reg(a, a, n),
            want_nan,
        );
        call(
            c,
            || format!("special::inv_beta_reg(f64::NAN, {la}, 0.5)"),
            || sp::inv_beta_reg(n, a, 0.5),
            want_nan,
        );
        call(
            c,
            || format!("special::inv_beta_reg({la}, f64::NAN, 0.5)"),
            || sp::inv_beta_reg(a, n, 0.5),
            want_nan,
        );
    }
    run(
        c,
        || "special::logsumexp(&[f64::NAN, 1.0])".into(),
        || sp::logsumexp(&[n, 1.0]),
    );
}

fn ctor_nan(c: &mut Ctx) {
    let n = f64::NAN;
    macro_rules! e {
        ($($s:expr),*) => {$(call(c, || stringify!($s).replace("n,", "f64::NAN,").replace("(n)", "(f64::NAN)").replace(", n)", ", f64::NAN)"), || $s.map(|_| ()), want_err);)*};
    }
    e!(
        Normal::new(n, 1.0),
        Normal::new(0.0, n),
        StudentT::new(n),
        ChiSquared::new(n),
        FisherF::new(n, 1.0),
        FisherF::new(1.0, n)
    );
    e!(
        Uniform::new(n, 1.0),
        Uniform::new(0.0, n),
        Exponential::new(n),
        Cauchy::new(n, 1.0),
        Cauchy::new(0.0, n)
    );
    e!(
        Weibull::new(n, 1.0),
        Weibull::new(1.0, n),
        LogNormal::new(n, 1.0),
        LogNormal::new(0.0, n),
        Gamma::new(n, 1.0),
        Gamma::new(1.0, n)
    );
    e!(
        Beta::new(n, 1.0),
        Beta::new(1.0, n),
        InverseGaussian::new(n, 1.0),
        InverseGaussian::new(1.0, n),
        StudentizedRange::new(n, 10.0),
        StudentizedRange::new(3.0, n)
    );
    e!(
        Bernoulli::new(n),
        Binomial::new(5, n),
        Poisson::new(n),
        Geometric::new(n),
        NegBinomial::new(n, 0.5),
        NegBinomial::new(1.0, n)
    );
    e!(
        NegBinomial::from_mean_size(n, 1.0),
        NegBinomial::from_mean_size(1.0, n),
        TDigest::new(n),
        Histogram::new(n, 1.0, 10),
        Histogram::new(0.0, n, 10)
    );
    e!(commonstats::resample::BootDist::new(n));
    call(
        c,
        || "Kde::fit(&[1.0, 2.0, 3.0], Kernel::Gaussian, Bandwidth::Fixed(f64::NAN))".into(),
        || Kde::fit(&[1.0, 2.0, 3.0], Kernel::Gaussian, Bandwidth::Fixed(n)).map(|_| ()),
        want_err,
    );
    call(
        c,
        || {
            "Proportion::fit(3, 10)?.test(ProportionH::Rate { p0: f64::NAN, method: ProportionMethod::Exact }, Sidedness::TwoSided, Method::Analytic)".into()
        },
        || {
            Proportion::fit(3, 10)
                .unwrap()
                .test(
                    ProportionH::Rate {
                        p0: n,
                        method: ProportionMethod::Exact,
                    },
                    Sidedness::TwoSided,
                    Method::Analytic,
                )
                .map(|_| ())
        },
        want_err,
    );
    call(
        c,
        || {
            "Proportion::fit(3, 10)?.ci(ProportionH::Rate { p0: 0.5, method: ProportionMethod::Exact }, f64::NAN)".into()
        },
        || {
            Proportion::fit(3, 10)
                .unwrap()
                .ci(
                    ProportionH::Rate {
                        p0: 0.5,
                        method: ProportionMethod::Exact,
                    },
                    n,
                )
                .map(|_| ())
        },
        want_err,
    );
}

fn b2_gamma(c: &mut Ctx) {
    let mut ps: Vec<(f64, f64)> = G1.iter().chain(&G8).map(|&a| (a, 1.0)).collect();
    ps.extend(G3.iter().flat_map(|&a| G3.iter().map(move |&r| (a, r))));
    ps.extend(G7.iter().flat_map(|&s| [(2.5, 1.0 / s), (0.3, 1.0 / s)]));
    for (a, r) in uniq(&ps) {
        if let Some(d) = gamma(c, a, r) {
            nan_suite(c, &d);
        }
    }
}
fn b2_chisq(c: &mut Ctx) {
    for k in uniq(&[&G1[..], &G8[..]].concat()) {
        if let Some(d) = chisq(c, k) {
            nan_suite(c, &d);
        }
    }
}
fn b2_t(c: &mut Ctx) {
    for k in uniq(&[&G1[..], &G8[..]].concat()) {
        if let Some(d) = student(c, k) {
            nan_suite(c, &d);
        }
    }
}
fn pairs(g: &[f64]) -> Vec<(f64, f64)> {
    g.iter()
        .flat_map(|&a| g.iter().map(move |&b| (a, b)))
        .collect()
}
fn b2_f(c: &mut Ctx) {
    let mut ps: Vec<(f64, f64)> = G1
        .iter()
        .flat_map(|&a| [(a, a), (a, 10.0), (10.0, a)])
        .collect();
    ps.extend(pairs(&G3));
    ps.extend(pairs(&G8));
    for (a, b) in uniq(&ps) {
        if let Some(d) = fisher(c, a, b) {
            nan_suite(c, &d);
        }
    }
}
fn b2_beta(c: &mut Ctx) {
    let mut ps: Vec<(f64, f64)> = G1.iter().flat_map(|&a| [(a, a), (a, 1.0)]).collect();
    ps.extend(pairs(&G3));
    ps.extend(pairs(&G8));
    for (a, b) in uniq(&ps) {
        if let Some(d) = beta(c, a, b) {
            nan_suite(c, &d);
        }
    }
}
fn b2_other(c: &mut Ctx) {
    let mut ig = pairs(&G3);
    ig.extend(G7.iter().map(|&s| (s, s)));
    ig.extend(G8.iter().flat_map(|&v| [(1.0, v), (v, 1.0)]));
    for (m, s) in uniq(&ig) {
        if let Some(d) = invgauss(c, m, s) {
            nan_suite(c, &d);
        }
    }
    for &s in &G7 {
        for loc in [0.0, 1e300] {
            for d in [
                normal(c, loc, s),
                cauchy(c, loc, s),
                uniform(c, loc, loc + s),
            ]
            .into_iter()
            .flatten()
            {
                nan_suite(c, &d);
            }
        }
        for d in [
            expo(c, 1.0 / s),
            weibull(c, 1.5, s),
            weibull(c, 0.5, s),
            lognormal(c, s.ln(), 1.0),
        ]
        .into_iter()
        .flatten()
        {
            nan_suite(c, &d);
        }
    }
    for &v in &G8 {
        for d in [weibull(c, v, 1.0), lognormal(c, 0.0, v)]
            .into_iter()
            .flatten()
        {
            nan_suite(c, &d);
        }
    }
    for (k, df) in [
        (3.0, P53),
        (3.0, 1e20),
        (3.0, 1e300),
        (3.0, MAX),
        (1e6, 10.0),
        (P53, 10.0),
    ] {
        if let Some(d) = srange(c, k, df) {
            nan_suite(c, &d);
        }
    }
}

// ---------------------------------------------------------------- B3 overflow

fn b3_gamma(c: &mut Ctx) {
    for (a, r) in pairs(&G3) {
        let Some(d) = gamma(c, a, r) else { continue };
        let m = a / r;
        let xs: Vec<f64> = [
            m * (1.0 - 1e-8),
            m,
            m * (1.0 + 1e-8),
            1e-300,
            1e154,
            1e300,
            MAX,
        ]
        .into_iter()
        .filter(|x| x.is_finite() && *x > 0.0)
        .collect();
        let (pts, _) = cont_suite(c, &d, &xs, &PS);
        // Above a = 1e28 one ulp of the shape exceeds the sd, so the cdf is a step function.
        if (1e6..=1e28).contains(&a) && normal_finite(m) {
            near(
                c,
                || format!("{}.cdf({}) ≈ 0.5 (x = mean)", d.l, lit(m)),
                pts[1].0,
                0.5,
                0.01,
            );
        }
    }
}
fn b3_f(c: &mut Ctx) {
    for (a, b) in pairs(&G3) {
        let Some(d) = fisher(c, a, b) else { continue };
        let (pts, _) = cont_suite(c, &d, &[1e-300, 1e-10, 1.0, 1e10, 1e300], &PS);
        if a == b {
            near(
                c,
                || format!("{}.cdf(1.0) == 0.5", d.l),
                pts[2].0,
                0.5,
                1e-9,
            );
        }
    }
}
fn b3_beta(c: &mut Ctx) {
    for (a, b) in pairs(&G3) {
        let Some(d) = beta(c, a, b) else { continue };
        let (pts, _) = cont_suite(
            c,
            &d,
            &[0.5, 1.0 / (1.0 + b / a), 1e-300, 1e-10, 1.0 - EPS / 2.0],
            &PS,
        );
        if a == b {
            near(
                c,
                || format!("{}.cdf(0.5) == 0.5", d.l),
                pts[0].0,
                0.5,
                1e-9,
            );
        }
    }
}
fn b3_ig(c: &mut Ctx) {
    for (m, s) in pairs(&G3) {
        let Some(d) = invgauss(c, m, s) else { continue };
        let xs: Vec<f64> = [m * (1.0 - 1e-8), m, 1e-300, 1.0, 1e300]
            .into_iter()
            .filter(|x| x.is_finite())
            .collect();
        cont_suite(c, &d, &xs, &PS);
    }
}
fn b3_disc(c: &mut Ctx) {
    let pp = [1e-300, 1e-10, 0.5, 1.0 - 1e-10];
    for &r in &G3[1..] {
        for &p in &pp {
            let Some(d) = negbin(c, r, p) else { continue };
            disc_suite(
                c,
                &d,
                &[0, 1, 5, 1_000_000, clamp_i(r * (1.0 - p) / p), i64::MAX],
                &PS,
            );
        }
    }
    for (mu, size) in pairs(&G3) {
        let Some(d) = dplain(
            c,
            format!("NegBinomial::from_mean_size({}, {})", lit(mu), lit(size)),
            || NegBinomial::from_mean_size(mu, size),
        ) else {
            continue;
        };
        disc_suite(c, &d, &[0, 1, clamp_i(mu), i64::MAX], &PS);
    }
    for &lam in &G3[1..] {
        let Some(d) = poisson(c, lam) else { continue };
        disc_suite(c, &d, &[0, 1, i64::MAX], &PS);
    }
    for &p in &pp {
        let Some(d) = binom(c, i64::MAX, p) else {
            continue;
        };
        disc_suite(
            c,
            &d,
            &[0, 1, clamp_i(i64::MAX as f64 * p), i64::MAX - 1, i64::MAX],
            &PS,
        );
    }
}

// ---------------------------------------------------------------- B4 cost

const SIZES: [i64; 8] = [
    1_000,
    100_000,
    10_000_000,
    1_000_000_000,
    1_000_000_000_000,
    1_000_000_000_000_000,
    1_000_000_000_000_000_000,
    i64::MAX,
];
const P4: [f64; 3] = [1e-300, 1e-9, 0.5];

fn b4_disc(c: &mut Ctx) {
    for &n in &SIZES {
        for &p in &P4 {
            if let Some(d) = binom(c, n, p) {
                let ks = [clamp_i(n as f64 * p), n / 2];
                disc_suite(c, &d, &ks, &[0.5]);
            }
            if let Some(d) = negbin(c, n as f64, p) {
                disc_suite(c, &d, &[clamp_i(n as f64 * (1.0 - p) / p)], &[0.5]);
            }
        }
        if let Some(d) = poisson(c, n as f64) {
            disc_suite(c, &d, &[n], &[0.5]);
        }
    }
    for &p in &P4 {
        if let Some(d) = geom(c, p) {
            disc_suite(c, &d, &SIZES, &[0.5]);
        }
    }
}
fn hyper_combos(n: i64, all: bool) -> Vec<(i64, i64)> {
    let (h, t) = (n / 2, n / 1000);
    if all {
        vec![
            (h, h),
            (h, t),
            (h, 1),
            (t, h),
            (t, t),
            (t, 1),
            (1, h),
            (1, t),
            (1, 1),
        ]
    } else {
        vec![(h, h), (t, t), (h, 1), (1, h)]
    }
}
fn hyper_run(c: &mut Ctx, big: bool) {
    for &n in SIZES.iter().filter(|&&n| (n >= 1_000_000_000_000) == big) {
        for (k, m) in hyper_combos(n, !big) {
            let Some(d) = hyper(c, n, k, m) else { continue };
            let mode = clamp_i(m as f64 * k as f64 / n as f64);
            disc_suite(c, &d, &[mode], &[0.5]);
        }
    }
}
fn b4_hyper_small(c: &mut Ctx) {
    hyper_run(c, false)
}
fn b4_hyper_big(c: &mut Ctx) {
    hyper_run(c, true)
}
fn prop_run(c: &mut Ctx, big: bool) {
    for &n in SIZES.iter().filter(|&&n| (n >= 1_000_000_000_000) == big) {
        let n = n as usize;
        for &p0 in &P4 {
            let mut ss = vec![n / 2];
            if p0 != 0.5 {
                ss.push((n as f64 * p0) as usize);
            }
            for s in ss {
                for side in [Sidedness::Less, Sidedness::Greater, Sidedness::TwoSided] {
                    call(
                        c,
                        || {
                            format!(
                                "Proportion::fit({s}, {n})?.test(ProportionH::Rate {{ p0: {}, method: ProportionMethod::Exact }}, Sidedness::{side:?}, Method::Analytic)",
                                lit(p0)
                            )
                        },
                        || {
                            Proportion::fit(s, n).and_then(|f| {
                                f.test(
                                    ProportionH::Rate {
                                        p0,
                                        method: ProportionMethod::Exact,
                                    },
                                    side,
                                    Method::Analytic,
                                )
                            })
                        },
                        |r| match r {
                            Ok(t) => prob(&t.p_value),
                            // The exact test takes n up to 2⁵³.
                            Err(StatError::TooLarge(_)) if n as u64 > 1 << 53 => None,
                            Err(e) => Some(format!("Err({e:?})")),
                        },
                    );
                }
                call(
                    c,
                    || {
                        format!(
                            "Proportion::fit({s}, {n})?.ci(ProportionH::Rate {{ p0: {}, method: ProportionMethod::Exact }}, 0.95)",
                            lit(p0)
                        )
                    },
                    || {
                        Proportion::fit(s, n).and_then(|f| {
                            f.ci(
                                ProportionH::Rate {
                                    p0,
                                    method: ProportionMethod::Exact,
                                },
                                0.95,
                            )
                        })
                    },
                    |r| match r {
                        Ok(ci) => (!(ci.lower.is_finite()
                            && ci.lower <= ci.upper
                            && ci.upper.is_finite()))
                        .then(|| format!("ci [{}, {}]", lit(ci.lower), lit(ci.upper))),
                        Err(e) => Some(format!("Err({e:?})")),
                    },
                );
            }
        }
    }
}
fn b4_prop_small(c: &mut Ctx) {
    prop_run(c, false)
}
fn b4_prop_big(c: &mut Ctx) {
    prop_run(c, true)
}

// ---------------------------------------------------------------- B5 sizes

// 0 where `usize` has 32 bits.
const SIZE_P32: usize = (1u64 << 32) as usize;
const SIZE_P53: usize = (1u64 << 53) as usize;
const SZ: [usize; 7] = [
    0,
    1,
    1 << 31,
    SIZE_P32,
    SIZE_P53,
    usize::MAX / 2,
    usize::MAX,
];
fn mismatch(want: u128, got: usize) -> bool {
    want != got as u128
}
fn err_if(bad: bool) -> impl FnOnce(&Result<(), StatError>) -> Option<String> {
    move |r| (bad && r.is_ok()).then(|| "expected Err for mismatched sizes, got Ok".into())
}

fn b5_linalg(c: &mut Ctx) {
    let x4 = [1.0, 2.0, 3.0, 5.0];
    let mut np: Vec<(usize, usize)> = vec![
        (0, 0),
        (1, 1),
        (2, 2),
        (4, 1),
        (1 << 20, 1 << 20),
        (2, usize::MAX),
    ];
    np.extend(SZ[2..].iter().flat_map(|&n| [(n, 1), (n, 2), (n, n)]));
    for &(n, p) in &np {
        let bad = mismatch(n as u128 * p as u128, 4);
        call(
            c,
            || format!("linalg::qr(&[1.0, 2.0, 3.0, 5.0], {n}, {p})"),
            || linalg::qr(&x4, n, p).map(|_| ()),
            err_if(bad),
        );
        let bad = bad || n != 2;
        call(
            c,
            || format!("Ols::fit(&[1.0, 2.0, 3.0, 5.0], {n}, {p}, &[1.0, 2.0])"),
            || Ols::fit(&x4, n, p, &[1.0, 2.0]).map(|_| ()),
            err_if(bad),
        );
    }
    for &n in SZ.iter().chain(&[2, 4]) {
        let bad = mismatch(n as u128 * n as u128, 4);
        call(
            c,
            || format!("linalg::cholesky(&mut [4.0, 2.0, 2.0, 3.0], {n})"),
            || linalg::cholesky(&mut [4.0, 2.0, 2.0, 3.0], n),
            err_if(bad),
        );
        let bad = bad || n != 2;
        call(
            c,
            || format!("linalg::solve_lower(&[2.0, 0.0, 1.0, 1.0], {n}, &mut [1.0, 1.0, 1.0])"),
            || linalg::solve_lower(&[2.0, 0.0, 1.0, 1.0], n, &mut [1.0, 1.0, 1.0]),
            err_if(true),
        );
        call(
            c,
            || format!("linalg::solve_lower(&[2.0, 0.0, 1.0, 1.0], {n}, &mut [1.0, 1.0])"),
            || linalg::solve_lower(&[2.0, 0.0, 1.0, 1.0], n, &mut [1.0, 1.0]),
            err_if(bad),
        );
        call(
            c,
            || format!("linalg::solve_lower_t(&[2.0, 0.0, 1.0, 1.0], {n}, &mut [1.0, 1.0])"),
            || linalg::solve_lower_t(&[2.0, 0.0, 1.0, 1.0], n, &mut [1.0, 1.0]),
            err_if(bad),
        );
        let bad = n != 0 && 4 % n != 0;
        call(
            c,
            || format!("linalg::gram(&[1.0, 2.0, 3.0, 5.0], {n})"),
            || linalg::gram(&x4, n).map(|_| ()),
            err_if(bad),
        );
    }
    let x8 = [1.0, 2.0, 3.0, 5.0, 1.0, -1.0, 2.0, 7.0];
    let Ok(mut q) = linalg::qr(&x8, 4, 2) else {
        return;
    };
    let ql = "linalg::qr(&[1.0, 2.0, 3.0, 5.0, 1.0, -1.0, 2.0, 7.0], 4, 2)?";
    for len in [0usize, 3, 5] {
        let mut y = vec![1.0; len];
        call(
            c,
            || format!("{ql}.apply_qt(&mut vec![1.0; {len}])"),
            || q.apply_qt(&mut y.clone()),
            err_if(true),
        );
        call(
            c,
            || format!("{ql}.apply_q(&mut vec![1.0; {len}])"),
            || q.apply_q(&mut y.clone()),
            err_if(true),
        );
        call(
            c,
            || format!("{ql}.project_out(&mut vec![1.0; {len}])"),
            || q.project_out(&mut y),
            err_if(true),
        );
        call(
            c,
            || format!("{ql}.solve_ls(&vec![1.0; {len}])"),
            || q.solve_ls(&vec![1.0; len]).map(|_| ()),
            err_if(true),
        );
    }
    call(
        c,
        || format!("{ql}.xtx_inv()"),
        || q.xtx_inv(),
        |v| (v.len() != 4 || v.iter().any(|x| !x.is_finite())).then(|| format!("{v:?}")),
    );
    for len in [0usize, 7, 9] {
        call(
            c,
            || format!("{ql}.refactor(&vec![1.0; {len}])"),
            || q.refactor(&vec![1.0; len]),
            err_if(true),
        );
    }
}

fn b5_density(c: &mut Ctx) {
    let data: Vec<f64> = (1..=20).map(|i| i as f64).collect();
    for &n in &SZ {
        run(
            c,
            || format!("Histogram::new(0.0, 1.0, {n})"),
            || Histogram::new(0.0, 1.0, n).map(|h| h.counts().len()),
        );
        run(
            c,
            || {
                format!(
                    "density::histogram(&(1..=20).map(|i| i as f64).collect::<Vec<_>>(), Bins::Fixed({n}))"
                )
            },
            || density::histogram(&data, Bins::Fixed(n)).map(|h| h.counts.len()),
        );
    }
    let mut dig = TDigest::empty();
    for &x in &data {
        dig.update(x);
    }
    for k in [0usize, 1, SIZE_P53, usize::MAX / 2, usize::MAX] {
        run(
            c,
            || format!("accum::quantile_edges(&digest_of_1_to_20, {k})"),
            || quantile_edges(&dig, k).map(|v| v.len()),
        );
    }
    for delta in [0.5, 1.0, 1e9, 1e18, 1e300, MAX, f64::INFINITY] {
        call(
            c,
            || {
                format!(
                    "{{ let mut t = TDigest::new({})?; for i in 1..=100 {{ t.update(i as f64) }}; t.finalize().quantile(0.5) }}",
                    lit(delta)
                )
            },
            || {
                TDigest::new(delta).map(|mut t| {
                    for i in 1..=100 {
                        t.update(i as f64);
                    }
                    t.finalize().quantile(0.5)
                })
            },
            |r| match r {
                Ok(Ok(q)) if (q - 50.5).abs() > 1.0 => Some(format!("median {}", lit(*q))),
                Ok(Err(e)) => Some(format!("quantile Err({e:?})")),
                _ => None,
            },
        );
    }
}

fn b5_resample(c: &mut Ctx) {
    for &n in SZ.iter().chain(&[3, 4]) {
        let bad = n != 4;
        for sch in [resample::Scheme::Permutation, resample::Scheme::Bootstrap] {
            call(
                c,
                || {
                    format!(
                        "resample::gen_resample_indices(Scheme::{sch:?}, {n}, 0, 42, &mut [0u32; 4])"
                    )
                },
                || resample::gen_resample_indices(sch, n, 0, 42, &mut [0u32; 4]),
                err_if(bad),
            );
        }
        call(
            c,
            || format!("resample::gen_sign_flips({n}, 0, 42, &mut [0.0; 4])"),
            || resample::gen_sign_flips(n, 0, 42, &mut [0.0; 4]),
            err_if(bad),
        );
        for draw in [0u64, 1] {
            call(
                c,
                || format!("resample::draw_permutation({n}, {draw}, 42, &mut [0u32; 4])"),
                || resample::draw_permutation(n, draw, 42, &mut [0u32; 4]),
                err_if(bad),
            );
        }
        for draw in [0u64, 15, 16, u64::MAX] {
            for exact in [true, false] {
                let bad = bad || (exact && draw >= 16);
                call(
                    c,
                    || {
                        format!(
                            "resample::draw_sign_flips({n}, {draw}, 42, {exact}, &mut [0.0; 4])"
                        )
                    },
                    || {
                        let mut o = [0.0; 4];
                        resample::draw_sign_flips(n, draw, 42, exact, &mut o).map(|_| o)
                    },
                    |r| match r {
                        Ok(_) if bad => Some("expected Err, got Ok".into()),
                        Ok(o) if o.iter().any(|v| v.abs() != 1.0) => Some(format!("{o:?}")),
                        _ => None,
                    },
                );
            }
        }
    }
    for n in [0usize, 1, 63, 64, 65, usize::MAX] {
        for np in [0u64, 1, u64::MAX] {
            call(
                c,
                || format!("resample::sign_flip_draws({n}, {np})"),
                || resample::sign_flip_draws(n, np),
                |&(d, ex)| {
                    let ok = if ex {
                        n < 64 && d == 1u64 << n && d <= np
                    } else {
                        d == np && (n >= 64 || (1u64 << n) > np)
                    };
                    (!ok).then(|| format!("({d}, {ex})"))
                },
            );
        }
    }
}

fn b5_prop(c: &mut Ctx) {
    let us = [0usize, 1, usize::MAX / 2, usize::MAX];
    for &s in &us {
        for &n in &us {
            let bad = n == 0 || s > n;
            call(
                c,
                || format!("Proportion::fit({s}, {n})"),
                || Proportion::fit(s, n).map(|_| ()),
                err_if(bad),
            );
            if bad {
                continue;
            }
            for side in [Sidedness::Less, Sidedness::Greater, Sidedness::TwoSided] {
                call(
                    c,
                    || {
                        format!(
                            "Proportion::fit({s}, {n})?.test(ProportionH::Rate {{ p0: 0.5, method: ProportionMethod::Exact }}, Sidedness::{side:?}, Method::Analytic)"
                        )
                    },
                    || {
                        Proportion::fit(s, n).and_then(|f| {
                            f.test(
                                ProportionH::Rate {
                                    p0: 0.5,
                                    method: ProportionMethod::Exact,
                                },
                                side,
                                Method::Analytic,
                            )
                        })
                    },
                    |r| match r {
                        Ok(t) => prob(&t.p_value),
                        // The exact test takes n up to 2⁵³.
                        Err(StatError::TooLarge(_)) if n as u64 > 1 << 53 => None,
                        Err(e) => Some(format!("Err({e:?})")),
                    },
                );
            }
            call(
                c,
                || {
                    format!(
                        "Proportion::fit({s}, {n})?.ci(ProportionH::Rate {{ p0: 0.5, method: ProportionMethod::Exact }}, 0.95)"
                    )
                },
                || {
                    Proportion::fit(s, n).and_then(|f| {
                        f.ci(
                            ProportionH::Rate {
                                p0: 0.5,
                                method: ProportionMethod::Exact,
                            },
                            0.95,
                        )
                    })
                },
                |r| match r {
                    Ok(ci) => {
                        (!(ci.lower.is_finite() && ci.lower <= ci.upper && ci.upper.is_finite()))
                            .then(|| format!("ci [{}, {}]", lit(ci.lower), lit(ci.upper)))
                    }
                    Err(e) => Some(format!("Err({e:?})")),
                },
            );
        }
    }
}

fn b5_disc(c: &mut Ctx) {
    let ks = [i64::MIN, i64::MIN + 1, -1, 0, 1, i64::MAX - 1, i64::MAX];
    let ps = [0.0, 1e-300, 0.5, 1.0];
    let mut ds: Vec<DD> = Vec::new();
    for p in [0.5, 1e-300, 0.0, 1.0] {
        ds.extend(binom(c, i64::MAX, p));
    }
    ds.extend(binom(c, 0, 0.5));
    ds.extend(poisson(c, 1.0));
    ds.extend(poisson(c, 1e18));
    ds.extend(negbin(c, 1.0, 0.5));
    ds.extend(geom(c, 0.5));
    ds.extend(geom(c, 1e-300));
    ds.extend(dplain(c, "Bernoulli::new(0.5)".into(), || {
        Bernoulli::new(0.5)
    }));
    let m = i64::MAX;
    for (n, k, s) in [
        (m, m, m),
        (m, 1, m),
        (m, m, 1),
        (m, 0, m),
        (m, m - 1, m - 1),
        (m, 1, 1),
        (m, m, m - 1),
        (0, 0, 0),
    ] {
        ds.extend(hyper(c, n, k, s));
    }
    for d in &ds {
        let pts = disc_suite(c, d, &ks, &ps);
        check(
            c,
            || {
                format!(
                    "{}.cdf(i64::MIN) == 0, sf(i64::MIN) == 1, mass(i64::MIN) == 0",
                    d.l
                )
            },
            || {
                let (a, b, m) = pts[0];
                (a? != 0.0 || b? != 1.0 || m? != 0.0)
                    .then(|| format!("cdf {:?} sf {:?} mass {:?}", a, b, m))
            },
        );
    }
}

// ---------------------------------------------------------------- B6 data-derived sizes

fn b6_data() -> Vec<(String, Vec<f64>)> {
    let base: Vec<f64> = (1..=100).map(|i| i as f64).collect();
    let mut out = Vec::new();
    for o in [1e3, 1e6, 1e9, 1e12, 1e100, 1e300, MAX] {
        let mut v = base.clone();
        v.push(o);
        out.push((
            format!(
                "(1..=100).map(|i| i as f64).chain([{}]).collect::<Vec<_>>()",
                lit(o)
            ),
            v,
        ));
    }
    for (b, lab) in [
        (1.0, "1.0"),
        (0.0, "0.0"),
        (1e300, "1e300"),
        (-1e-300, "-1e-300"),
    ] {
        let mut v = vec![b; 99];
        v.push(f64::next_up(b));
        out.push((
            format!("[vec![{lab}; 99], vec![f64::next_up({lab})]].concat()"),
            v,
        ));
    }
    out.push((
        "vec![-f64::MAX, 0.0, f64::MAX]".into(),
        vec![-MAX, 0.0, MAX],
    ));
    out
}
fn hist_ok(h: &accum::HistResult, n: usize) -> Option<String> {
    let tot: u64 = h.counts.iter().sum::<u64>() + h.underflow + h.overflow;
    if tot != n as u64 {
        return Some(format!("{} values counted of {}", tot, n));
    }
    if h.edges.len() != h.counts.len() + 1 {
        return Some(format!(
            "{} edges for {} bins",
            h.edges.len(),
            h.counts.len()
        ));
    }
    if let Some(e) = h.edges.iter().find(|e| !e.is_finite()) {
        return Some(format!("non-finite edge {}", lit(*e)));
    }
    h.edges
        .windows(2)
        .find(|w| !(w[1] > w[0]))
        .map(|w| format!("edges not increasing: {} then {}", lit(w[0]), lit(w[1])))
}
fn ref_sd(y: &[f64]) -> f64 {
    let m = y.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    if m == 0.0 {
        return 0.0;
    }
    let k = exponent(m);
    let z: Vec<f64> = y.iter().map(|v| ldexp(*v, -k)).collect();
    let d: Vec<f64> = z.iter().map(|v| v - z[0]).collect();
    let md = d.iter().sum::<f64>() / d.len() as f64;
    let ss = d.iter().map(|v| (v - md) * (v - md)).sum::<f64>();
    ldexp((ss / (d.len() - 1) as f64).sqrt(), k)
}
fn b6(c: &mut Ctx) {
    let rules = [
        Rule::Sturges,
        Rule::Scott,
        Rule::FreedmanDiaconis,
        Rule::Rice,
        Rule::Sqrt,
    ];
    for (lab, xs) in b6_data() {
        let n = xs.len();
        for r in rules {
            call(
                c,
                || format!("density::histogram(&{lab}, Bins::Rule(Rule::{r:?}))"),
                || density::histogram(&xs, Bins::Rule(r)),
                |res| res.as_ref().ok().and_then(|h| hist_ok(h, n)),
            );
        }
        for w in [1.0, 1e-300] {
            call(
                c,
                || format!("density::histogram(&{lab}, Bins::Width({}))", lit(w)),
                || density::histogram(&xs, Bins::Width(w)),
                |res| res.as_ref().ok().and_then(|h| hist_ok(h, n)),
            );
        }
        let sd = ref_sd(&xs);
        let mut sorted = xs.clone();
        sorted.sort_by(f64::total_cmp);
        let grid = [sorted[n / 2], sorted[n - 1], sorted[0]];
        // Scott's h for the Epanechnikov kernel, the one rule bandwidth that can pass f64::MAX.
        let epan_scott = sd * (n as f64).powf(-0.2) * 2.2138043588613394;
        for (k, bw) in [
            (Kernel::Gaussian, Bandwidth::Silverman),
            (Kernel::Epanechnikov, Bandwidth::Scott),
            (Kernel::Gaussian, Bandwidth::Fixed(5e-324)),
            (Kernel::Gaussian, Bandwidth::Fixed(MAX)),
        ] {
            let kl = format!("Kde::fit(&{lab}, Kernel::{k:?}, Bandwidth::{bw:?})");
            let kde = cap(
                c,
                || kl.clone(),
                || Kde::fit(&xs, k, bw).ok(),
                |r| match r {
                    None if normal_finite(sd) && !matches!(bw, Bandwidth::Fixed(_)) => {
                        Some(format!("Err, but the data sd is {}", lit(sd)))
                    }
                    Some(kd)
                        if k == Kernel::Epanechnikov
                            && normal_finite(sd)
                            && epan_scott == f64::INFINITY
                            && kd.bandwidth() == f64::INFINITY =>
                    {
                        None
                    }
                    // A rule bandwidth whose sd is 0 in f64 or not finite is NaN.
                    Some(kd)
                        if !(kd.bandwidth() > 0.0 && kd.bandwidth().is_finite())
                            && !(kd.bandwidth().is_nan()
                                && !matches!(bw, Bandwidth::Fixed(_))
                                && !(sd > 0.0 && sd.is_finite())) =>
                    {
                        Some(format!("bandwidth {}", lit(kd.bandwidth())))
                    }
                    _ => None,
                },
            )
            .flatten();
            call(
                c,
                || format!("{kl}?.evaluate(&{})", lits(&grid)),
                || {
                    kde.as_ref()
                        .map(|kd| (kd.bandwidth().is_nan(), kd.evaluate(&grid)))
                },
                |v| {
                    v.as_ref().and_then(|(h_nan, v)| {
                        v.iter()
                            .find(|d| (d.is_nan() && !h_nan) || **d < 0.0)
                            .map(|d| format!("density {}", lit(*d)))
                    })
                },
            );
            call(
                c,
                || format!("{kl}?.density({})", lit(grid[0])),
                || {
                    kde.as_ref()
                        .map(|kd| (kd.bandwidth().is_nan(), kd.density(grid[0])))
                },
                |v| {
                    v.and_then(|(h_nan, d)| {
                        ((d.is_nan() && !h_nan) || d < 0.0).then(|| format!("density {}", lit(d)))
                    })
                },
            );
        }
    }
    for (lo, hi, b) in [
        (-MAX, MAX, 10usize),
        (-MAX, MAX, 1),
        (-MAX, MAX, 3),
        (0.0, 5e-324, 10),
        (1.0, 1.0 + EPS, 10),
        (1e300, MAX, 10),
        (-MAX, -MAX / 2.0, 7),
        (5e-324, 1e-323, 2),
    ] {
        let mid = lo / 2.0 + hi / 2.0;
        call(
            c,
            || {
                format!(
                    "{{ let mut h = Histogram::new({}, {}, {b})?; for x in [{lo}, {mid}, {hi}] {{ h.update(x) }}; h.finalize() }}",
                    lit(lo),
                    lit(hi),
                    lo = lit(lo),
                    mid = lit(mid),
                    hi = lit(hi)
                )
            },
            || {
                Histogram::new(lo, hi, b).map(|mut h| {
                    for x in [lo, mid, hi] {
                        h.update(x);
                    }
                    h.finalize()
                })
            },
            |r| {
                let h = r.as_ref().ok()?;
                if let Some(m) = hist_ok(h, 3) {
                    return Some(m);
                }
                (h.underflow != 0 || h.overflow != 0 || h.edges[0] != lo || h.edges[b] != hi).then(
                    || {
                        format!(
                            "under {} over {} edges {}..{}",
                            h.underflow,
                            h.overflow,
                            lit(h.edges[0]),
                            lit(h.edges[b])
                        )
                    },
                )
            },
        );
    }
}

// ---------------------------------------------------------------- B7 scale

fn exponent(x: f64) -> i32 {
    ((x.abs().to_bits() >> 52) & 0x7ff) as i32 - 1023
}
fn exp2i(e: i32) -> f64 {
    f64::from_bits(((e + 1023) as u64) << 52)
}
fn ldexp(x: f64, e: i32) -> f64 {
    let h = e / 2;
    x * exp2i(h) * exp2i(e - h)
}

struct LS {
    locs: &'static [f64],
    pts: &'static [f64],
    /// (distribution, effective scale) for (loc, s); s = 1, loc = 0 is the standard one.
    mk: fn(&mut Ctx, f64, f64) -> Option<(CD, f64)>,
}
const Z7: [f64; 12] = [
    0.0, 0.5, 1.0, -1.0, 10.0, -10.0, 38.0, -38.0, 40.0, -40.0, 50.0, -50.0,
];
const X7: [f64; 9] = [1e-3, 0.5, 1.0, 2.0, 10.0, 38.0, 50.0, 745.0, 1000.0];

fn b7_run(c: &mut Ctx, f: &LS) {
    let Some((std, _)) = (f.mk)(c, 0.0, 1.0) else {
        return;
    };
    for &loc in f.locs {
        for &s in &G7 {
            let Some((d, se)) = (f.mk)(c, loc, s) else {
                continue;
            };
            if !(se > 0.0 && se.is_finite()) {
                continue;
            }
            set_begin();
            for &z in f.pts {
                let x = loc + se * z;
                let ze = (x - loc) / se;
                if !x.is_finite() || !ze.is_finite() {
                    continue;
                }
                let ld = |m: &str| format!("{}.{m}({})", d.l, lit(x));
                // In logs: std density(z) itself can underflow where density(x) does not.
                let e = (std.d.log_density(ze) - se.ln()).exp();
                call(
                    c,
                    || ld("density"),
                    || d.d.density(x),
                    |v| {
                        (normal_finite(e) && !(rel(*v, e) <= 1e-9)).then(|| {
                            format!(
                                "got {}, expected {} = exp(std log_density({}) - ln scale)",
                                lit(*v),
                                lit(e),
                                lit(ze)
                            )
                        })
                    },
                );
                let e = std.d.log_density(ze) - se.ln();
                call(
                    c,
                    || ld("log_density"),
                    || d.d.log_density(x),
                    |v| {
                        (e.is_finite() && !((v - e).abs() <= 1e-9 * e.abs().max(1.0)))
                            .then(|| format!("got {}, expected {}", lit(*v), lit(e)))
                    },
                );
                for (m, e, g) in [
                    (
                        "cdf",
                        std.d.cdf(ze),
                        &(|x| d.d.cdf(x)) as &dyn Fn(f64) -> f64,
                    ),
                    ("sf", std.d.sf(ze), &|x| d.d.sf(x)),
                ] {
                    call(
                        c,
                        || ld(m),
                        || g(x),
                        |v| {
                            (normal_finite(e) && !(rel(*v, e) <= 1e-9)).then(|| {
                                format!(
                                    "got {}, expected {} = std {m}({})",
                                    lit(*v),
                                    lit(e),
                                    lit(ze)
                                )
                            })
                        },
                    );
                }
            }
            for &p in &PS {
                for (m, q, g) in [
                    (
                        "quantile",
                        std.d.quantile(p),
                        &(|p| d.d.quantile(p)) as &dyn Fn(f64) -> Result<f64, StatError>,
                    ),
                    ("isf", std.d.isf(p), &|p| d.d.isf(p)),
                ] {
                    let Ok(q) = q else { continue };
                    let sq = se * q;
                    let e = loc + sq;
                    if !e.is_finite() || (q != 0.0 && !normal_finite(sq)) {
                        continue;
                    }
                    let tol = 1e-9 * (loc.abs() + se * q.abs().max(1e-6));
                    call(
                        c,
                        || format!("{}.{m}({})", d.l, lit(p)),
                        || g(p),
                        |r| match r {
                            Ok(v) if (v - e).abs() <= tol => None,
                            Ok(v) => Some(format!(
                                "got {}, expected {} = loc + scale·std {m}",
                                lit(*v),
                                lit(e)
                            )),
                            Err(er) => Some(format!("Err({er:?}), expected {}", lit(e))),
                        },
                    );
                }
            }
            set_end();
        }
    }
}
const L2: [f64; 2] = [0.0, 1e300];
const L0: [f64; 1] = [0.0];
fn b7_normal(c: &mut Ctx) {
    b7_run(
        c,
        &LS {
            locs: &L2,
            pts: &Z7,
            mk: |c, l, s| normal(c, l, s).map(|d| (d, s)),
        },
    );
}
fn b7_cauchy(c: &mut Ctx) {
    b7_run(
        c,
        &LS {
            locs: &L2,
            pts: &Z7,
            mk: |c, l, s| cauchy(c, l, s).map(|d| (d, s)),
        },
    );
}
fn b7_uniform(c: &mut Ctx) {
    b7_run(
        c,
        &LS {
            locs: &L2,
            pts: &Z7,
            mk: |c, l, s| uniform(c, l, l + s).map(|d| (d, (l + s) - l)),
        },
    );
}
fn b7_scale(c: &mut Ctx) {
    let fams: [LS; 7] = [
        LS {
            locs: &L0,
            pts: &X7,
            mk: |c, _, s| expo(c, 1.0 / s).map(|d| (d, 1.0 / (1.0 / s))),
        },
        LS {
            locs: &L0,
            pts: &X7,
            mk: |c, _, s| gamma(c, 2.5, 1.0 / s).map(|d| (d, 1.0 / (1.0 / s))),
        },
        LS {
            locs: &L0,
            pts: &X7,
            mk: |c, _, s| gamma(c, 0.3, 1.0 / s).map(|d| (d, 1.0 / (1.0 / s))),
        },
        LS {
            locs: &L0,
            pts: &X7,
            mk: |c, _, s| weibull(c, 1.5, s).map(|d| (d, s)),
        },
        LS {
            locs: &L0,
            pts: &X7,
            mk: |c, _, s| weibull(c, 0.5, s).map(|d| (d, s)),
        },
        LS {
            locs: &L0,
            pts: &X7,
            mk: |c, _, s| lognormal(c, s.ln(), 1.0).map(|d| (d, s.ln().exp())),
        },
        LS {
            locs: &L0,
            pts: &X7,
            mk: |c, _, s| invgauss(c, s, s).map(|d| (d, s)),
        },
    ];
    for f in &fams {
        b7_run(c, f);
    }
}

// ---------------------------------------------------------------- B8 shapes

fn b8_beta(c: &mut Ctx) {
    for (a, b) in pairs(&G8) {
        if let Some(d) = beta(c, a, b) {
            cont_suite(c, &d, &UNIT, &PS);
        }
    }
}
fn b8_f(c: &mut Ctx) {
    for (a, b) in pairs(&G8) {
        if let Some(d) = fisher(c, a, b) {
            cont_suite(c, &d, &POS, &PS);
        }
    }
}
fn b8_other(c: &mut Ctx) {
    for &v in &G8 {
        for d in [
            gamma(c, v, 1.0),
            chisq(c, v),
            invgauss(c, 1.0, v),
            invgauss(c, v, 1.0),
            weibull(c, v, 1.0),
            lognormal(c, 0.0, v),
        ]
        .into_iter()
        .flatten()
        {
            cont_suite(c, &d, &POS, &PS);
        }
        if let Some(d) = student(c, v) {
            cont_suite(c, &d, &REAL, &PS);
        }
    }
}

fn b8_loc_scale(c: &mut Ctx) {
    for &s in &G7 {
        for loc in [0.0, -1.0, 1e300, -MAX] {
            let ds = [
                rescaled(c, "StudentT::new(1.5)", StudentT::new(1.5), loc, s),
                rescaled(c, "Gamma::new(2.5, 1.0)", Gamma::new(2.5, 1.0), loc, s),
                rescaled(c, "Beta::new(2.0, 3.0)", Beta::new(2.0, 3.0), loc, s),
            ];
            for d in ds.into_iter().flatten() {
                let near = [-2.0, 0.0, 0.3, 1.0 - 1e-6, 1.0, 40.0].map(|z| loc + s * z);
                cont_suite(c, &d, &REAL, &PS);
                cont_suite(c, &d, &near, &PS);
                nan_suite(c, &d);
            }
        }
    }
}

// ---------------------------------------------------------------- B9 slice statistics

const X0: [f64; 8] = [0.5, -1.0, 2.0, 3.5, -0.25, 4.0, 1.0, -2.5];
const W0: [f64; 8] = [1.0, 0.5, -1.5, 2.0, 3.0, -0.5, 2.5, 1.5];
const S9: [f64; 9] = [
    1e-300,
    1e-200,
    1e-160,
    1e-100,
    1e100,
    1e150,
    1e200,
    1e300,
    MAX / 4.0,
];
const T9: [f64; 3] = [0.0, 1e16, 1e300];
/// log2 ranges of the spread (largest |x − running mean|) documented on
/// `Variance`/`CoMoment` (variance, covariance, r) and `Moments` (variance,
/// skewness, kurtosis) for the b9 count n = 8 (bit length 4; both variance
/// ranges agree there); past them a reader is NaN or ±∞. Every b9 spread sits
/// at least half a bit from an end (closest: 2^334.5 at scale 1e100 against the
/// skewness end 2^335), and the estimate from max |x − mean| lands on the same
/// side of every end.
const VAR_R: (i32, i32) = (-508, 505);
const SKEW_R: (i32, i32) = (-337, 335);
const KURT_R: (i32, i32) = (-252, 250);

/// The log2 spread estimate of normed data `d` at exponent `k` (`None` when
/// constant) is within `r`.
fn in_r(d: &[f64], k: i32, r: (i32, i32)) -> bool {
    let m = d.iter().sum::<f64>() / d.len() as f64;
    let dev = d.iter().fold(0.0f64, |a, v| a.max((v - m).abs()));
    dev == 0.0 || (r.0..=r.1).contains(&(exponent(dev) + k))
}
/// Past a documented range: NaN or ±∞, never a finite value.
fn past(g: f64) -> Option<String> {
    g.is_finite()
        .then(|| format!("got {}, expected NaN or ±inf past the range", lit(g)))
}

/// Data rescaled by a power of two and shifted to its first value: (k, d).
fn normed(y: &[f64]) -> (i32, f64, Vec<f64>) {
    let m = y.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let k = exponent(m);
    let z: Vec<f64> = y.iter().map(|v| ldexp(*v, -k)).collect();
    (k, z[0], z.iter().map(|v| v - z[0]).collect())
}
fn okf(r: Result<f64, StatError>) -> Option<f64> {
    r.ok().filter(|v| !v.is_nan())
}
fn cmp_rel(got: f64, exp: Option<f64>, tol: f64) -> Option<String> {
    let e = exp?;
    if !normal_finite(e) && e != 0.0 {
        return None;
    }
    (!(rel(got, e) <= tol)).then(|| format!("got {}, expected {}", lit(got), lit(e)))
}
fn cmp_abs(got: f64, exp: Option<f64>, tol: f64) -> Option<String> {
    let e = exp?;
    (!(got == e || (got - e).abs() <= tol))
        .then(|| format!("got {}, expected {}", lit(got), lit(e)))
}
fn merged<A: Accumulator<Item = f64> + Clone + Default>(y: &[f64]) -> A {
    let mut a: A = accum::from_slice(&y[..3]);
    a.merge(&accum::from_slice(&y[3..5])).unwrap();
    a.merge(&accum::from_slice(&y[5..])).unwrap();
    a
}
fn co(y: &[f64], w: &[f64]) -> CoMoment {
    let mut a = CoMoment::empty();
    for (x, v) in y.iter().zip(w) {
        a.update((*x, *v));
    }
    a
}

fn b9(c: &mut Ctx) {
    let arr = |a: &[f64]| {
        format!(
            "[{}]",
            a.iter().map(|v| lit(*v)).collect::<Vec<_>>().join(", ")
        )
    };
    for &s in &S9 {
        for &t in &T9 {
            let y: Vec<f64> = X0.iter().map(|v| v * s + t).collect();
            let w: Vec<f64> = W0.iter().map(|v| v * s + t).collect();
            let yl = format!("{}.map(|v: f64| v * {} + {})", arr(&X0), lit(s), lit(t));
            let wl = format!("{}.map(|v: f64| v * {} + {})", arr(&W0), lit(s), lit(t));
            let (k, z0, d) = normed(&y);
            let (kw, _, dw) = normed(&w);
            let maxy = y.iter().fold(0.0f64, |a, v| a.max(v.abs()));
            let n = y.len() as f64;
            let md = d.iter().sum::<f64>() / n;
            let mean_ref = ldexp(z0 + md, k);
            let mtol = 1e-12 * maxy;
            let sd_ref = ldexp(
                (d.iter().map(|v| (v - md) * (v - md)).sum::<f64>() / (n - 1.0)).sqrt(),
                k,
            );
            let var_ref = sd_ref * sd_ref;
            let sum_ref = ldexp(n * z0 + d.iter().sum::<f64>(), k);
            let mut ys = y.clone();
            ys.sort_by(f64::total_cmp);
            let med_ref = ys[3] / 2.0 + ys[4] / 2.0;
            let skew_ref = okf(commonstats::skewness(&d));
            let kurt_ref = okf(commonstats::kurtosis_excess(&d));
            let r_ref = okf(commonstats::pearson(&d, &dw));
            let cov_ref =
                okf(commonstats::cov(&d, &dw, Ddof::Sample)).map(|v| ldexp(ldexp(v, k), kw));
            let spread = normal_finite(sd_ref) && md != 0.0 || d.iter().any(|v| *v != 0.0);
            let var_exp = if var_ref.is_infinite() {
                Some(f64::INFINITY)
            } else {
                Some(var_ref)
            };
            let sdx = Some(sd_ref);
            let res = |r: &Result<f64, StatError>, f: &dyn Fn(f64) -> Option<String>| match r {
                Ok(v) => f(*v),
                Err(e) => Some(format!("Err({e:?})")),
            };
            call(
                c,
                || format!("mean(&{yl})"),
                || commonstats::mean(&y),
                |r| res(r, &|v| cmp_abs(v, Some(mean_ref), mtol)),
            );
            call(
                c,
                || format!("var(&{yl}, Ddof::Sample)"),
                || commonstats::var(&y, Ddof::Sample),
                |r| res(r, &|v| cmp_rel(v, var_exp, 1e-9)),
            );
            call(
                c,
                || format!("sd(&{yl}, Ddof::Sample)"),
                || commonstats::sd(&y, Ddof::Sample),
                |r| res(r, &|v| cmp_rel(v, sdx, 1e-9)),
            );
            call(
                c,
                || format!("median(&{yl})"),
                || commonstats::median(&y),
                |r| res(r, &|v| cmp_rel(v, Some(med_ref), 1e-12)),
            );
            if spread {
                call(
                    c,
                    || format!("skewness(&{yl})"),
                    || commonstats::skewness(&y),
                    |r| res(r, &|v| cmp_abs(v, skew_ref, 1e-9)),
                );
                call(
                    c,
                    || format!("kurtosis_excess(&{yl})"),
                    || commonstats::kurtosis_excess(&y),
                    |r| res(r, &|v| cmp_abs(v, kurt_ref, 1e-9)),
                );
                call(
                    c,
                    || format!("pearson(&{yl}, &{wl})"),
                    || commonstats::pearson(&y, &w),
                    |r| res(r, &|v| cmp_abs(v, r_ref, 1e-9)),
                );
            } else {
                for _ in 0..3 {
                    check(
                        c,
                        || "skipped: no spread left after the shift".into(),
                        || None,
                    );
                }
            }
            call(
                c,
                || format!("cov(&{yl}, &{wl}, Ddof::Sample)"),
                || commonstats::cov(&y, &w, Ddof::Sample),
                |r| res(r, &|v| cmp_rel(v, cov_ref, 1e-9)),
            );
            call(
                c,
                || format!("describe(&{yl})"),
                || commonstats::describe(&y),
                |r| {
                    let ds = r.as_ref().map_err(|e| format!("Err({e:?})")).err();
                    if ds.is_some() {
                        return ds;
                    }
                    let ds = r.as_ref().unwrap();
                    cmp_abs(ds.mean, Some(mean_ref), mtol)
                        .map(|m| format!("mean: {m}"))
                        .or_else(|| {
                            cmp_rel(ds.sd_sample, sdx, 1e-9).map(|m| format!("sd_sample: {m}"))
                        })
                        .or_else(|| {
                            cmp_rel(ds.median, Some(med_ref), 1e-12).map(|m| format!("median: {m}"))
                        })
                        .or_else(|| {
                            (ds.min != ys[0] || ds.max != ys[7])
                                .then(|| format!("min/max {} {}", lit(ds.min), lit(ds.max)))
                        })
                        .or_else(|| {
                            if spread {
                                cmp_abs(ds.skewness, skew_ref, 1e-9)
                                    .map(|m| format!("skewness: {m}"))
                            } else {
                                None
                            }
                        })
                        .or_else(|| {
                            if spread {
                                cmp_abs(ds.kurtosis_excess, kurt_ref, 1e-9)
                                    .map(|m| format!("kurtosis: {m}"))
                            } else {
                                None
                            }
                        })
                },
            );
            // Accumulators, single pass and merged from 3 chunks.
            let (v_in, s_in, k_in) = (in_r(&d, k, VAR_R), in_r(&d, k, SKEW_R), in_r(&d, k, KURT_R));
            let c_in = v_in && in_r(&dw, kw, VAR_R);
            let vr: Variance = accum::from_slice(&d);
            let mr: Moments = accum::from_slice(&d);
            let cr = co(&d, &dw);
            for (how, v, m, s_, mm) in [
                (
                    "from_slice",
                    accum::from_slice::<Variance>(&y),
                    accum::from_slice::<Moments>(&y),
                    accum::from_slice::<Sum>(&y),
                    accum::from_slice::<MinMax>(&y),
                ),
                (
                    "merged",
                    merged::<Variance>(&y),
                    merged::<Moments>(&y),
                    merged::<Sum>(&y),
                    merged::<MinMax>(&y),
                ),
            ] {
                let al = |ty: &str, m: &str| format!("accum::{how}::<{ty}>(&{yl}).{m}");
                call(
                    c,
                    || al("Variance", "mean()"),
                    || v.mean(),
                    |g| cmp_abs(*g, Some(mean_ref), mtol),
                );
                call(
                    c,
                    || al("Variance", "sd(Ddof::Sample)"),
                    || v.sd(Ddof::Sample),
                    |g| {
                        if v_in {
                            cmp_rel(*g, sdx, 1e-9)
                        } else {
                            past(*g)
                        }
                    },
                );
                call(
                    c,
                    || al("Variance", "var(Ddof::Sample)"),
                    || v.var(Ddof::Sample),
                    |g| {
                        if v_in {
                            cmp_rel(*g, var_exp, 1e-9)
                        } else {
                            past(*g)
                        }
                    },
                );
                call(
                    c,
                    || al("Moments", "mean()"),
                    || m.mean(),
                    |g| cmp_abs(*g, Some(mean_ref), mtol),
                );
                call(
                    c,
                    || al("Moments", "var(Ddof::Sample)"),
                    || m.var(Ddof::Sample),
                    |g| {
                        if v_in {
                            cmp_rel(*g, var_exp, 1e-9)
                        } else {
                            past(*g)
                        }
                    },
                );
                let (sk, ku) = (mr.skewness(), mr.kurtosis_excess());
                call(
                    c,
                    || al("Moments", "skewness()"),
                    || m.skewness(),
                    |g| {
                        if !s_in {
                            past(*g)
                        } else if spread {
                            cmp_abs(*g, Some(sk).filter(|v| !v.is_nan()), 1e-9)
                        } else {
                            None
                        }
                    },
                );
                call(
                    c,
                    || al("Moments", "kurtosis_excess()"),
                    || m.kurtosis_excess(),
                    |g| {
                        if !k_in {
                            past(*g)
                        } else if spread {
                            cmp_abs(*g, Some(ku).filter(|v| !v.is_nan()), 1e-9)
                        } else {
                            None
                        }
                    },
                );
                call(
                    c,
                    || al("Sum", "finalize()"),
                    || s_.finalize(),
                    |g| cmp_abs(*g, Some(sum_ref), 1e-12 * n * maxy),
                );
                call(
                    c,
                    || al("MinMax", "finalize()"),
                    || mm.finalize(),
                    |g| (*g != Some((ys[0], ys[7]))).then(|| format!("{g:?}")),
                );
            }
            let _ = vr;
            let cy = co(&y, &w);
            let mut cm = co(&y[..3], &w[..3]);
            cm.merge(&co(&y[3..5], &w[3..5])).unwrap();
            cm.merge(&co(&y[5..], &w[5..])).unwrap();
            let (cv_ref, rr) = (
                Some(ldexp(ldexp(cr.cov(Ddof::Sample), k), kw)),
                Some(cr.pearson()).filter(|v| !v.is_nan()),
            );
            for (how, a) in [("single pass", &cy), ("merged", &cm)] {
                call(
                    c,
                    || format!("CoMoment ({how}) over ({yl}, {wl}).cov(Ddof::Sample)"),
                    || a.cov(Ddof::Sample),
                    |g| {
                        if c_in {
                            cmp_rel(*g, cv_ref, 1e-9)
                        } else {
                            past(*g)
                        }
                    },
                );
                call(
                    c,
                    || format!("CoMoment ({how}) over ({yl}, {wl}).pearson()"),
                    || a.pearson(),
                    |g| {
                        if !c_in {
                            past(*g)
                        } else if spread {
                            cmp_abs(*g, rr, 1e-9)
                        } else {
                            None
                        }
                    },
                );
            }
        }
    }
    // inf and near-MAX entries.
    let inf = f64::INFINITY;
    type Case = (&'static str, Vec<f64>, f64);
    let cases: Vec<Case> = vec![
        ("[1.0, f64::INFINITY, 2.0]", vec![1.0, inf, 2.0], inf),
        ("[1.0, f64::NEG_INFINITY, 2.0]", vec![1.0, -inf, 2.0], -inf),
        (
            "[f64::INFINITY, f64::NEG_INFINITY, 1.0]",
            vec![inf, -inf, 1.0],
            f64::NAN,
        ),
        (
            "[f64::MAX, f64::MAX, -f64::MAX, 1.0]",
            vec![MAX, MAX, -MAX, 1.0],
            MAX / 4.0 + 0.25,
        ),
        ("[f64::MAX, f64::MAX]", vec![MAX, MAX], MAX),
    ];
    for (l, xs, e) in &cases {
        let same = |g: f64| {
            (!(g == *e || (g.is_nan() && e.is_nan()) || rel(g, *e) < 1e-12))
                .then(|| format!("got {}, expected {}", lit(g), lit(*e)))
        };
        call(
            c,
            || format!("mean(&{l})"),
            || commonstats::mean(xs),
            |r| match r {
                Ok(v) => same(*v),
                Err(er) => Some(format!("Err({er:?})")),
            },
        );
        call(
            c,
            || format!("describe(&{l})?.mean"),
            || commonstats::describe(xs).map(|d| d.mean),
            |r| match r {
                Ok(v) => same(*v),
                Err(er) => Some(format!("Err({er:?})")),
            },
        );
        call(
            c,
            || format!("accum::from_slice::<Variance>(&{l}).mean()"),
            || accum::from_slice::<Variance>(xs).mean(),
            |v| same(*v),
        );
        call(
            c,
            || format!("accum::from_slice::<Moments>(&{l}).mean()"),
            || accum::from_slice::<Moments>(xs).mean(),
            |v| same(*v),
        );
        let es = *e * xs.len() as f64;
        // The accumulator is ±∞ once a partial sum of finite values passes MAX.
        let first_inf = xs
            .iter()
            .scan(0.0, |s, x| {
                *s += x;
                Some(*s)
            })
            .find(|s: &f64| s.is_infinite());
        let es_acc = match first_inf {
            Some(i) if xs.iter().all(|x| x.is_finite()) => i,
            _ => es,
        };
        call(
            c,
            || format!("sum(&{l})"),
            || commonstats::sum(xs),
            |v| {
                (!(*v == es || (v.is_nan() && es.is_nan()) || rel(*v, es) < 1e-12))
                    .then(|| format!("got {}, expected {}", lit(*v), lit(es)))
            },
        );
        call(
            c,
            || format!("accum::from_slice::<Sum>(&{l}).finalize()"),
            || accum::from_slice::<Sum>(xs).finalize(),
            |v| {
                (!(*v == es_acc || (v.is_nan() && es_acc.is_nan()) || rel(*v, es_acc) < 1e-12))
                    .then(|| format!("got {}, expected {}", lit(*v), lit(es_acc)))
            },
        );
    }
}

/// The families of this crash test, in run order.
pub const FAMILIES: &[Family] = &[
    ("b1_special", b1_special),
    ("b1_gamma", b1_gamma),
    ("b1_chisq", b1_chisq),
    ("b1_t", b1_t),
    ("b1_f", b1_f),
    ("b1_beta", b1_beta),
    ("b1_srange", b1_srange),
    ("b1_disc", b1_disc),
    ("b2_special", b2_special),
    ("b2_ctor", ctor_nan),
    ("b2_gamma", b2_gamma),
    ("b2_chisq", b2_chisq),
    ("b2_t", b2_t),
    ("b2_f", b2_f),
    ("b2_beta", b2_beta),
    ("b2_other", b2_other),
    ("b3_gamma", b3_gamma),
    ("b3_f", b3_f),
    ("b3_beta", b3_beta),
    ("b3_ig", b3_ig),
    ("b3_disc", b3_disc),
    ("b4_disc", b4_disc),
    ("b4_hyper_small", b4_hyper_small),
    ("b4_hyper_big", b4_hyper_big),
    ("b4_prop_small", b4_prop_small),
    ("b4_prop_big", b4_prop_big),
    ("b5_linalg", b5_linalg),
    ("b5_density", b5_density),
    ("b5_resample", b5_resample),
    ("b5_prop", b5_prop),
    ("b5_disc", b5_disc),
    ("b6", b6),
    ("b7_normal", b7_normal),
    ("b7_cauchy", b7_cauchy),
    ("b7_uniform", b7_uniform),
    ("b7_scale", b7_scale),
    ("b8_beta", b8_beta),
    ("b8_f", b8_f),
    ("b8_other", b8_other),
    ("b8_loc_scale", b8_loc_scale),
    ("b9", b9),
];
