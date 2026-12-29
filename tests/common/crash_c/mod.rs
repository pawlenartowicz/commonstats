//! Crash test C: the public API that the bug-class families of `crash_b.rs` do
//! not cover.
mod accum;
mod density;
mod descriptive;
mod dist;
mod htest;
mod linalg;
mod resample;
mod special;
mod transform;

use crate::crash_harness::*;
use commonstats::accum::moments::{CoMoment, Moments, Variance};
use commonstats::accum::simple::{Count, MinMax, Sum};
use commonstats::accum::{Accumulator, Histogram, Mergeable, TDigest, from_slice, quantile_edges};
use commonstats::density::{Bandwidth, Bins, Kde, Kernel, Norm, Rule, histogram};
use commonstats::dist::*;
use commonstats::linalg::{cholesky, gram, qr, solve_lower, solve_lower_t};
use commonstats::resample::{
    BootDist, NullDist, Scheme, draw_permutation, draw_sign_flips, gen_resample_indices,
    gen_sign_flips, min_p_value, null_z, p_fwe, run_serial, sign_flip_draws,
};
use commonstats::rng::{CommonStatsRng, STREAM_TAG_RESAMPLE, STREAM_TAG_SIGNFLIP};
use commonstats::special::incomplete::{ln_beta_reg, ln_gamma_p, ln_gamma_q};
use commonstats::special::{
    beta, beta_reg, digamma, erf, erf_inv, erfc, erfc_inv, gamma, gamma_p, gamma_q, inv_beta_reg,
    ln_beta, ln_gamma, logistic, logit, logsumexp,
};
use commonstats::transform::{
    Infinities, Ties, box_cox, normal_scores, quantile_map, quantile_normalize, rank, yeo_johnson,
};
use commonstats::*;

use self::accum::accum_fam;
use self::density::density_fam;
use self::descriptive::descriptive_fam;
use self::dist::{dist_lntails, dist_moments, dist_mvn, dist_roundtrip, dist_sample};
use self::htest::{
    htest_bivariate, htest_counts, htest_groups, htest_ols, htest_onesample, htest_proportion,
    htest_rank, htest_table, htest_twosample,
};
use self::linalg::linalg_fam;
use self::resample::{resample_fam, rng_fam};
use self::special::{special_erf, special_gamma, special_incbeta, special_incgamma};
use self::transform::transform_fam;

const EPS: f64 = f64::EPSILON;
const NAN: f64 = f64::NAN;
const INF: f64 = f64::INFINITY;

// ---------------------------------------------------------------- helpers

/// `c.call` with an eager label.
fn cl<T>(
    c: &mut Ctx,
    label: String,
    f: impl FnOnce() -> T,
    chk: impl FnOnce(&T) -> Option<String>,
) {
    c.call(move || label, f, chk)
}

/// Append an observation that is a question, not a failure, to the file named
/// by `CRASH_NOTES` (nothing is written when it is unset).
fn note(s: String) {
    use std::io::Write;
    let Ok(p) = std::env::var("CRASH_NOTES") else {
        return;
    };
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(p)
    {
        let _ = writeln!(f, "{s}");
    }
}

fn data(n: usize, seed: u64) -> Vec<f64> {
    let mut r = CommonStatsRng::new(seed, 0);
    (0..n).map(|_| r.uniform() * 10.0 - 5.0).collect()
}

/// First index where `v` decreases (NaN counts as a break).
fn nondecr(v: &[f64]) -> Option<String> {
    v.windows(2).position(|w| !(w[0] <= w[1])).map(|i| {
        format!(
            "not non-decreasing at {i}: {} then {}",
            lit(v[i]),
            lit(v[i + 1])
        )
    })
}

fn ulp(x: f64) -> f64 {
    (x.abs() * EPS).max(5e-324)
}

fn some_nan(o: &Option<f64>) -> Option<String> {
    matches!(o, Some(v) if v.is_nan()).then(|| "Some(NaN)".into())
}

fn side_lit(s: Sidedness) -> String {
    format!("Sidedness::{s:?}")
}
fn meth_lit(m: Method) -> String {
    format!("Method::{m:?}")
}
fn kind_lit(k: EffectKind) -> String {
    match k {
        EffectKind::GlassDelta { control } => {
            format!("EffectKind::GlassDelta {{ control: Group::{control:?} }}")
        }
        k => format!("EffectKind::{k:?}"),
    }
}

const SIDES: [Sidedness; 3] = [Sidedness::Less, Sidedness::Greater, Sidedness::TwoSided];
const LEVELS: [f64; 8] = [0.5, 0.95, 1.0 - 1e-12, 0.0, 1.0, NAN, 1.5, -0.1];
const KINDS: [EffectKind; 17] = [
    EffectKind::Default,
    EffectKind::CohenD,
    EffectKind::HedgesG,
    EffectKind::GlassDelta { control: Group::A },
    EffectKind::GlassDelta { control: Group::B },
    EffectKind::Unstandardised,
    EffectKind::VarianceRatio,
    EffectKind::EtaSquared,
    EffectKind::OmegaSquared,
    EffectKind::R,
    EffectKind::RSquared,
    EffectKind::SpearmanRho,
    EffectKind::KendallTauB,
    EffectKind::CramersV,
    EffectKind::CohenW,
    EffectKind::PartialR2,
    EffectKind::CohenF2,
];
const PERM20: Method = Method::Permutation {
    n_perm: 20,
    seed: 1,
};

/// What a test call must return.
#[derive(Clone, Copy)]
enum Exp {
    Ok,
    /// Ok; statistic and p may be NaN (NaN or ±inf in the data, or 0/0), and
    /// df too where `df` (the Welch df, which depends on the data).
    OkNan {
        df: bool,
    },
    /// Ok; only df may be NaN (Welch df of two samples without spread).
    OkDfNan,
    Err(fn(&StatError) -> bool),
}
fn is_domain(e: &StatError) -> bool {
    matches!(e, StatError::DomainError(_))
}
fn is_unsupported(e: &StatError) -> bool {
    matches!(e, StatError::Unsupported(_))
}
fn is_nonfinite(e: &StatError) -> bool {
    matches!(e, StatError::NonFinite(_))
}
fn is_too_large(e: &StatError) -> bool {
    matches!(e, StatError::TooLarge(_))
}
fn is_prob(e: &StatError) -> bool {
    matches!(e, StatError::ProbabilityOutOfRange(_))
}
fn is_few(e: &StatError) -> bool {
    matches!(e, StatError::TooFewObservations { .. })
}
/// Where `few`, the call must give `TooFewObservations`; elsewhere `check` decides.
fn few_or<T: std::fmt::Debug>(
    few: bool,
    r: &Result<T, StatError>,
    check: impl FnOnce() -> Option<String>,
) -> Option<String> {
    if !few {
        return check();
    }
    (!matches!(r, Err(e) if is_few(e))).then(|| format!("{r:?}, documented TooFewObservations"))
}
fn is_mismatch(e: &StatError) -> bool {
    matches!(e, StatError::MismatchedLengths { .. })
}

/// Check a test result: p in [0,1], statistic not NaN, the permutation
/// contract (null.len() == n_draws, p >= 1/B, min_p_value(&[&null], Some(&[&null_err])) == p),
/// and that both runs (same data, same seed) agree.
fn tr_chk(
    pair: &(Result<TestResult, StatError>, Result<TestResult, StatError>),
    exp: Exp,
) -> Option<String> {
    let (r, r2) = pair;
    if format!("{r:?}") != format!("{r2:?}") {
        return Some(format!("two runs differ: {r:?} vs {r2:?}"));
    }
    match (r, exp) {
        (Err(e), Exp::Ok | Exp::OkNan { .. } | Exp::OkDfNan) => {
            return Some(format!("Err({e:?}), documented to succeed"));
        }
        (Err(e), Exp::Err(f)) if !f(e) => return Some(format!("wrong error {e:?}")),
        (Ok(t), Exp::Err(_)) => {
            return Some(format!("Ok(p = {}), documented to fail", lit(t.p_value)));
        }
        _ => {}
    }
    let t = match r {
        Ok(t) => t,
        Err(_) => return None,
    };
    let nan_ok = matches!(exp, Exp::OkNan { .. });
    // p is NaN only with a NaN statistic, under Permutation too.
    let nan_p = nan_ok && t.statistic.is_nan() && t.p_value.is_nan();
    if !(0.0..=1.0).contains(&t.p_value) && !nan_p {
        return Some(format!(
            "p not in [0,1]: {} (statistic {})",
            lit(t.p_value),
            lit(t.statistic)
        ));
    }
    if t.statistic.is_nan() && !nan_p {
        return Some(format!("statistic NaN (p {})", lit(t.p_value)));
    }
    if t.df.is_some_and(f64::is_nan) && !matches!(exp, Exp::OkNan { df: true } | Exp::OkDfNan) {
        return Some("df NaN".into());
    }
    if let Some(pi) = &t.perm {
        if pi.null.len() as u64 != pi.n_draws {
            return Some(format!(
                "null.len() {} != n_draws {}",
                pi.null.len(),
                pi.n_draws
            ));
        }
        if t.p_value * (pi.n_draws as f64) < 1.0 - 1e-12 {
            return Some(format!(
                "p {} below 1/B, B = {}",
                lit(t.p_value),
                pi.n_draws
            ));
        }
        match min_p_value(&[&pi.null], Some(&[&pi.null_err])) {
            Ok(m) if m.to_bits() != t.p_value.to_bits() && !(m.is_nan() && t.p_value.is_nan()) => {
                return Some(format!(
                    "min_p_value(&[&null], Some(&[&null_err])) = {} != p {}",
                    lit(m),
                    lit(t.p_value)
                ));
            }
            Err(e) => {
                return Some(format!(
                    "min_p_value(&[&null], Some(&[&null_err])) failed: {e:?}"
                ));
            }
            _ => {}
        }
    }
    None
}

/// CI check. `fails` is the error a valid level may still give (data-dependent).
fn ci_chk(
    level: f64,
    r: &Result<Ci, StatError>,
    valid_err: Option<fn(&StatError) -> bool>,
) -> Option<String> {
    let valid = level > 0.0 && level < 1.0;
    match r {
        Ok(ci) if !valid => Some(format!("Ok({ci:?}) for invalid level")),
        Ok(ci) if !(ci.lower <= ci.upper) => {
            Some(format!("lower {} upper {}", lit(ci.lower), lit(ci.upper)))
        }
        Ok(ci) if ci.level.to_bits() != level.to_bits() => {
            Some(format!("level {} not echoed", lit(ci.level)))
        }
        Ok(_) => None,
        Err(e) if !valid => (!is_prob(e)).then(|| format!("wrong error for invalid level: {e:?}")),
        Err(e) => match valid_err {
            Some(f) if f(e) => None,
            _ => Some(format!("Err({e:?}) for a valid level")),
        },
    }
}

/// [`ci_chk`], with both ends NaN accepted where `nan_ok` (NaN or ±inf in the
/// data, or 0/0).
fn ci_chk_nan(
    nan_ok: bool,
    level: f64,
    r: &Result<Ci, StatError>,
    valid_err: Option<fn(&StatError) -> bool>,
) -> Option<String> {
    match r {
        Ok(ci)
            if nan_ok && ci.lower.is_nan() && ci.upper.is_nan() && level > 0.0 && level < 1.0 =>
        {
            None
        }
        _ => ci_chk(level, r, valid_err),
    }
}

/// [`es_chk`], with a NaN value of an allowed kind accepted where `nan_ok`.
fn es_chk_nan(nan_ok: bool, allowed: bool, r: &Result<EffectSize, StatError>) -> Option<String> {
    match r {
        Ok(e) if nan_ok && allowed && e.value.is_nan() && e.kind != EffectKind::Default => None,
        _ => es_chk(allowed, r, None),
    }
}

/// Any NaN or ±inf.
fn nonfinite(x: &[f64]) -> bool {
    x.iter().any(|v| !v.is_finite())
}

/// Every value equal (no spread); false for a NaN.
fn constant(x: &[f64]) -> bool {
    x.windows(2).all(|w| w[0] == w[1])
}

/// Effect-size check: an allowed kind must be Ok and not NaN, any other kind Unsupported.
/// `data_err` lists data-dependent errors an allowed kind may still give.
fn es_chk(
    allowed: bool,
    r: &Result<EffectSize, StatError>,
    data_err: Option<fn(&StatError) -> bool>,
) -> Option<String> {
    match r {
        Ok(e) if !allowed => Some(format!(
            "Ok({}) for a kind the docs do not list",
            lit(e.value)
        )),
        Ok(e) if e.kind == EffectKind::Default => Some("kind left as Default".into()),
        Ok(e) if e.value.is_nan() => Some("Ok(NaN)".into()),
        Ok(_) => None,
        Err(e) if !allowed => (!is_unsupported(e)).then(|| format!("wrong error {e:?}")),
        Err(e) => match data_err {
            Some(f) if f(e) => None,
            _ => Some(format!("Err({e:?}) for a documented kind")),
        },
    }
}

fn slices() -> Vec<Vec<f64>> {
    vec![
        vec![],
        vec![3.0],
        vec![2.0, 2.0],
        vec![5.0; 10],
        vec![NAN; 4],
        vec![1.0, NAN, 2.0, 3.5, 5.0],
        vec![1.0, INF, 2.0, 3.0],
        vec![f64::NEG_INFINITY, 0.0, 1.0, 2.0],
        vec![1e300, -1e300, 2e300, 5e299],
        vec![1e-300, 2e-300, 3e-300, 4e-300],
        vec![5.1, 4.9, 6.2, 5.5, 5.8, 6.0, 4.7, 5.3],
        data(100_000, 1),
    ]
}

fn twice<T>(f: impl Fn() -> T) -> (T, T) {
    (f(), f())
}

/// The families of this crash test, in run order.
pub const FAMILIES: &[Family] = &[
    ("special_erf", special_erf),
    ("special_gamma", special_gamma),
    ("special_incgamma", special_incgamma),
    ("special_incbeta", special_incbeta),
    ("dist_moments", dist_moments),
    ("dist_sample", dist_sample),
    ("dist_mvn", dist_mvn),
    ("dist_roundtrip", dist_roundtrip),
    ("dist_lntails", dist_lntails),
    ("htest_onesample", htest_onesample),
    ("htest_twosample", htest_twosample),
    ("htest_rank", htest_rank),
    ("htest_groups", htest_groups),
    ("htest_bivariate", htest_bivariate),
    ("htest_table", htest_table),
    ("htest_counts", htest_counts),
    ("htest_proportion", htest_proportion),
    ("htest_ols", htest_ols),
    ("resample", resample_fam),
    ("rng", rng_fam),
    ("accum", accum_fam),
    ("transform", transform_fam),
    ("density", density_fam),
    ("linalg", linalg_fam),
    ("descriptive", descriptive_fam),
];
