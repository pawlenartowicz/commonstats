//! Replays the reference points in `tests/fixtures/accuracy_*.json`: a fixed
//! sample of reference values correct to about 1 ulp of f64, up to 2,000 per
//! function spread evenly over its input regimes, and in `accuracy_extra.json`
//! what the sample has no rows for (`logsumexp`, `logit`, `logistic`, the moments, `loc_scale` and the
//! log-normal at `μ ≠ 0`, from `scripts/gen_accuracy_extra.py`). Each truth is the answer at the exact input,
//! and `x` is that input rounded to f64; `k` covers the difference. A float
//! passes when its relative error `|got − truth| / max(|truth|, 2⁻¹⁰²²)` is at
//! most 1e-14, or at most 1e-12 with
//!
//! `r = |got − truth| / (ε · max(k, |truth|, 2⁻¹⁰²²)) ≤ 10`, ε = 2⁻⁵²,
//!
//! `k` being the sensitivity scale stored with the point. A point marked `cap`
//! (a log-valued output with `|truth| > 1` and exp(truth) a normal f64) must also
//! have `|got − truth| ≤ 1e-12`, with `r ≤ 10` when it exceeds 1e-14. The points in
//! `APPROVED` may have a larger `r`. The truth is stored
//! to 20 significant digits and parsed to the nearest f64, which moves the
//! relative error by at most 2⁻⁵³ and `r` by at most ½. A discrete
//! quantile must return the exact `k`.
//!
//! The points run by default only with `bit-parity`, which gives the same bits
//! on every host. The std build uses the host's math library, whose last digits
//! can put a point just past the rule. All points pass there on x86_64 Linux:
//! `cargo test --features dist --test accuracy -- --ignored`.
#[path = "common/accuracy_eval.rs"]
mod accuracy_eval;

use accuracy_eval::{Arg, Val, eval};
use serde::Deserialize;

const EPS: f64 = f64::EPSILON;
const REL_BULK: f64 = 1e-14;
const REL_WORST: f64 = 1e-12;
const R_WORST: f64 = 10.0;

/// Speed exceptions: points that may pass 1e-14 with `r > 10`, up to 1e-12, as
/// `(function, params, x)` in the words of the fixture. The accuracy table of
/// the function's module gives their region. Each point misses under at least
/// one of the two float-math builds.
const APPROVED: [(&str, &[&str], &str); 18] = [
    ("mannwhitney.cdf", &["22", "36"], "252"),
    ("mannwhitney.cdf", &["30", "43"], "415"),
    ("mannwhitney.cdf", &["32", "47"], "447"),
    ("mannwhitney.cdf", &["35", "45"], "521"),
    ("mannwhitney.cdf", &["39", "42"], "574"),
    ("mannwhitney.sf", &["22", "36"], "522"),
    ("mannwhitney.sf", &["23", "45"], "752"),
    ("mannwhitney.sf", &["29", "35"], "733"),
    ("mannwhitney.sf", &["29", "49"], "934"),
    ("mannwhitney.sf", &["38", "45"], "1189"),
    ("mannwhitney.sf", &["47", "50"], "1496"),
    ("kstwo.sf", &["17"], "0.4543981181772762"),
    ("kstwo.sf", &["17"], "0.4543981181772848"),
    ("kstwo.sf", &["23"], "0.39380012187115937"),
    ("kstwo.sf", &["31"], "0.34128956170997776"),
    ("kstwo.sf", &["43"], "0.29129645566642265"),
    ("kstwo.sf", &["43"], "0.2912964556664488"),
    ("kstwo.sf", &["80"], "0.21504062431643922"),
];

#[derive(Deserialize)]
struct Point {
    #[serde(rename = "fn")]
    name: String,
    params: Vec<String>,
    x: String,
    truth: String,
    #[serde(default)]
    k: Option<String>,
    #[serde(default)]
    cap: bool,
}

/// `r` of `got` against `truth` (an `inf` truth lies beyond the f64 range,
/// where `±f64::MAX` also counts as exact).
fn ratio(got: f64, truth: f64, k: f64) -> f64 {
    if truth.is_infinite() {
        let same = (got.is_infinite() || got.abs() == f64::MAX) && got.signum() == truth.signum();
        return if same { 0.0 } else { f64::INFINITY };
    }
    if got.is_nan() {
        return f64::INFINITY;
    }
    (got - truth).abs() / (EPS * k.max(truth.abs()).max(f64::MIN_POSITIVE))
}

/// Relative error of `got` against `truth`; an `inf` truth counts `±f64::MAX` as exact like `ratio`.
fn rel_err(got: f64, truth: f64) -> f64 {
    if truth.is_infinite() || got.is_nan() {
        return ratio(got, truth, 0.0);
    }
    (got - truth).abs() / truth.abs().max(f64::MIN_POSITIVE)
}

fn check(p: &Point) -> Result<(), String> {
    let args = |s: &str| Arg::parse(s);
    let params = p
        .params
        .iter()
        .map(|s| args(s))
        .collect::<Result<Vec<_>, _>>()?;
    let got = eval(&p.name, &params, args(&p.x)?)?;
    match got {
        Val::I(k) => {
            let want: i64 = p
                .truth
                .parse()
                .map_err(|e| format!("truth {}: {e}", p.truth))?;
            if k == want {
                Ok(())
            } else {
                Err(format!("got {k}, want {want}"))
            }
        }
        Val::F(v) => {
            let truth: f64 = p
                .truth
                .parse()
                .map_err(|e| format!("truth {}: {e}", p.truth))?;
            let k: f64 =
                p.k.as_deref()
                    .unwrap_or("0")
                    .parse()
                    .map_err(|e| format!("k: {e}"))?;
            let r = ratio(v, truth, k);
            let rel = rel_err(v, truth);
            let half_ulp = 2f64.powi(-53);
            let ab = (v - truth).abs();
            let cap_ok = !p.cap
                || ab <= REL_BULK + half_ulp * truth.abs()
                || (ab <= REL_WORST + half_ulp * truth.abs() && r <= R_WORST + 0.5);
            let approved = APPROVED
                .iter()
                .any(|(f, ps, x)| p.name == *f && p.params == *ps && p.x == *x);
            if cap_ok
                && (rel <= REL_BULK + half_ulp
                    || (rel <= REL_WORST + half_ulp && (r <= R_WORST + 0.5 || approved)))
            {
                Ok(())
            } else {
                Err(format!(
                    "got {v:e}, truth {truth:e}, rel = {rel:.3e}, r = {r:.3e}"
                ))
            }
        }
    }
}

fn replay(group: &str) {
    let path = format!(
        "{}/tests/fixtures/accuracy_{group}.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let txt = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("missing {path}: {e}"));
    let points: Vec<Point> = serde_json::from_str(&txt).expect("fixture parse");
    assert!(!points.is_empty(), "{path} has no points");
    let mut failures = Vec::new();
    for p in points.iter() {
        if let Err(e) = check(p) {
            failures.push(format!("{}({:?}; {}): {e}", p.name, p.params, p.x));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} points outside the pass rule:\n{}",
        failures.len(),
        points.len(),
        failures.join("\n")
    );
}

#[test]
#[cfg_attr(
    not(feature = "bit-parity"),
    ignore = "depends on the host's math library"
)]
fn incomplete_points() {
    replay("incomplete");
}

#[test]
#[cfg_attr(
    not(feature = "bit-parity"),
    ignore = "depends on the host's math library"
)]
fn special_points() {
    replay("special");
}

#[cfg(feature = "dist")]
#[test]
#[cfg_attr(
    not(feature = "bit-parity"),
    ignore = "depends on the host's math library"
)]
fn continuous_points() {
    replay("continuous");
}

#[cfg(feature = "dist")]
#[test]
#[cfg_attr(
    not(feature = "bit-parity"),
    ignore = "depends on the host's math library"
)]
fn discrete_points() {
    replay("discrete");
}

#[cfg(feature = "dist")]
#[test]
#[cfg_attr(
    not(feature = "bit-parity"),
    ignore = "depends on the host's math library"
)]
fn multivariate_points() {
    replay("multivariate");
}

#[cfg(feature = "dist")]
#[test]
#[cfg_attr(
    not(feature = "bit-parity"),
    ignore = "depends on the host's math library"
)]
fn htest_points() {
    replay("htest");
}

#[cfg(feature = "dist")]
#[test]
#[cfg_attr(
    not(feature = "bit-parity"),
    ignore = "depends on the host's math library"
)]
fn extra_points() {
    replay("extra");
}
