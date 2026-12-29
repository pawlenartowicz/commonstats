#![cfg(feature = "dist")]
//! Distributions at hand-picked inputs (deep tails, extreme parameters, limits),
//! and the moments against `dist_moments*.json` (mpmath truth,
//! `scripts/gen_oracle.py`). The value grids are in `tests/accuracy.rs`.
#[path = "../common/mod.rs"]
mod common;
mod continuous;
mod discrete;
mod loc_scale;
mod samplers;
mod studentized_range;

use common::{load, rel_err};
use commonstats::dist::continuous::{
    Beta, Cauchy, ChiSquared, Exponential, FisherF, Gamma, InverseGaussian, LogNormal, Normal,
    StudentT, StudentizedRange, Uniform, Weibull,
};
use commonstats::dist::discrete::{
    Bernoulli, Binomial, Geometric, Hypergeometric, NegBinomial, Poisson,
};
use commonstats::dist::{ContinuousCdf, ContinuousDensity, DiscreteCdf, Distribution};

fn moment(name: &str, a: &[f64], moment: &str) -> Option<f64> {
    let i = |j: usize| a[j] as i64;
    let d: Box<dyn Distribution> = match name {
        "Normal" => Box::new(Normal::new(a[0], a[1]).unwrap()),
        "ChiSquared" => Box::new(ChiSquared::new(a[0]).unwrap()),
        "FisherF" => Box::new(FisherF::new(a[0], a[1]).unwrap()),
        "Uniform" => Box::new(Uniform::new(a[0], a[1]).unwrap()),
        "Exponential" => Box::new(Exponential::new(a[0]).unwrap()),
        "Cauchy" => Box::new(Cauchy::new(a[0], a[1]).unwrap()),
        "Weibull" => Box::new(Weibull::new(a[0], a[1]).unwrap()),
        "LogNormal" => Box::new(LogNormal::new(a[0], a[1]).unwrap()),
        "Gamma" => Box::new(Gamma::new(a[0], a[1]).unwrap()),
        "Beta" => Box::new(Beta::new(a[0], a[1]).unwrap()),
        "InverseGaussian" => Box::new(InverseGaussian::new(a[0], a[1]).unwrap()),
        "Geometric" => Box::new(Geometric::new(a[0]).unwrap()),
        "NegBinomial" => Box::new(NegBinomial::new(a[0], a[1]).unwrap()),
        "StudentT" => Box::new(StudentT::new(a[0]).unwrap()),
        "Bernoulli" => Box::new(Bernoulli::new(a[0]).unwrap()),
        "Binomial" => Box::new(Binomial::new(i(0), a[1]).unwrap()),
        "Poisson" => Box::new(Poisson::new(a[0]).unwrap()),
        "Hypergeometric" => Box::new(Hypergeometric::new(i(0), i(1), i(2)).unwrap()),
        _ => panic!("unknown distribution {name}"),
    };
    match moment {
        "mean" => d.mean(),
        "variance" => d.variance(),
        "sd" => d.sd(),
        "skewness" => d.skewness(),
        "kurtosis" => d.kurtosis_excess(),
        "entropy" => d.entropy(),
        _ => panic!("unknown moment {moment}"),
    }
}

/// Every moment the types provide against SciPy's formula; `None` where SciPy
/// has nan or ∞.
#[test]
fn moments_match_scipy() {
    let rows: Vec<(String, Vec<f64>, String, Option<f64>)> = load("dist_moments");
    let mut fails = Vec::new();
    for (name, a, m, want) in &rows {
        let got = moment(name, a, m);
        let ok = match (got, *want) {
            (Some(g), Some(w)) => g == w || rel_err(g, w) <= 1e-14,
            (g, w) => g == w,
        };
        if !ok {
            fails.push(format!("{name}{a:?}.{m} = {got:?}, want {want:?}"));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

#[test]
fn ln_tails_edges() {
    // Support ends and infinities are exact, and NaN stays NaN, for the ln
    // tails. FisherF's and InverseGaussian's take only a finite `x > 0`.
    type Pair = (
        &'static str,
        Box<dyn Fn(f64) -> f64>,
        Box<dyn Fn(f64) -> f64>,
        f64,
        f64,
    );
    macro_rules! pair {
        ($name:expr, $d:expr, $lo:expr, $hi:expr) => {{
            let (a, b) = ($d, $d);
            (
                $name,
                Box::new(move |x| a.ln_cdf(x)) as Box<dyn Fn(f64) -> f64>,
                Box::new(move |x| b.ln_sf(x)) as Box<dyn Fn(f64) -> f64>,
                $lo,
                $hi,
            )
        }};
    }
    let inf = f64::INFINITY;
    let dists: [Pair; 11] = [
        pair!("Normal", Normal::new(0.5, 2.0).unwrap(), -inf, inf),
        pair!("StudentT", StudentT::new(7.0).unwrap(), -inf, inf),
        pair!("ChiSquared", ChiSquared::new(5.0).unwrap(), 0.0, inf),
        pair!("Uniform", Uniform::new(-1.0, 2.0).unwrap(), -1.0, 2.0),
        pair!("Exponential", Exponential::new(2.0).unwrap(), 0.0, inf),
        pair!("Cauchy", Cauchy::new(0.0, 1.0).unwrap(), -inf, inf),
        pair!("Weibull", Weibull::new(1.5, 2.0).unwrap(), 0.0, inf),
        pair!("LogNormal", LogNormal::new(0.0, 1.0).unwrap(), 0.0, inf),
        pair!("Gamma", Gamma::new(3.5, 2.0).unwrap(), 0.0, inf),
        pair!("Beta", Beta::new(2.0, 3.0).unwrap(), 0.0, 1.0),
        pair!(
            "StudentizedRange",
            StudentizedRange::new(3.0, 10.0).unwrap(),
            0.0,
            inf
        ),
    ];
    let mut fails = Vec::new();
    for (name, ln_cdf, ln_sf, lo, hi) in &dists {
        // Below or at the lower end, and at or above the upper end.
        let below = if lo.is_finite() {
            [*lo, lo - 1.0]
        } else {
            [-inf, -inf]
        };
        let above = if hi.is_finite() {
            [*hi, hi + 1.0]
        } else {
            [inf, inf]
        };
        for x in below {
            if ln_cdf(x) != -inf || ln_sf(x) != 0.0 {
                fails.push(format!("{name} at {x}: ({}, {})", ln_cdf(x), ln_sf(x)));
            }
        }
        for x in above {
            if ln_cdf(x) != 0.0 || ln_sf(x) != -inf {
                fails.push(format!("{name} at {x}: ({}, {})", ln_cdf(x), ln_sf(x)));
            }
        }
        if !ln_cdf(f64::NAN).is_nan() || !ln_sf(f64::NAN).is_nan() {
            fails.push(format!("{name} at NaN"));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

#[test]
fn inverse_gaussian_log_tail_below_subnormal_and_lognormal_huge_sigma() {
    // Truth from mpmath (60 digits).
    let ig = InverseGaussian::new(3.6912417563156e-303, 1e-300).unwrap();
    let got = ig.ln_sf(1.118707184315428e-52);
    #[allow(clippy::excessive_precision)] // the mpmath digits, kept whole
    let want = -4.105_267_407_821_949_31e252;
    assert!(
        got.is_finite() && ((got - want) / want).abs() < 1e-14,
        "ln_sf = {got:e}"
    );
    // At these σ, z² is negligible, so the density is 1/(σ·x·√(2π)) to 1e-14 relative; the values
    // near 3.989e-309 and 3.989e-311 are subnormal (about 49 and 46 bits), `exp(log_density)` is not used as truth.
    for (sigma, x) in [(f64::MAX, 1e-10), (1e307, 10.0), (1e307, 1e3), (1e305, 1e5)] {
        let d = LogNormal::new(0.0, sigma).unwrap().density(x);
        let want = 0.398_942_280_401_432_7 / sigma / x;
        assert!(
            d > 0.0 && ((d - want) / want).abs() < 1e-14,
            "density({sigma:e}, {x:e}) = {d:e}, want {want:e}"
        );
    }
}

/// `FisherF` at large dfs, `StudentT` at both ends of the df range, and the
/// `NegBinomial` quantile at the exact tie `cdf(0) = 1 − q`. Truth: mpmath, 50
/// digits, on the same f64 inputs.
#[test]
fn extreme_parameters_keep_their_digits() {
    let close = |got: f64, want: f64| assert!((got / want - 1.0).abs() < 1e-14, "{got} {want}");
    let f = FisherF::new(1e6, 3e6).unwrap();
    close(f.cdf(0.996), 0.007_077_430_638_621_674);
    let f = FisherF::new(2e9, 2e9).unwrap();
    close(f.cdf(0.9999), 0.012_669_998_331_091_528);
    for (df, x, want) in [
        (1e305, 29.3, 1.521_160_996_338_588_9e-187),
        (1e12, 25.0, 7.653_930_481_479_738e-137),
        (1e-300, 2.5, 2e-301),
    ] {
        close(StudentT::new(df).unwrap().density(x), want);
    }
    let q = 9.992_007_221_626_409e-16;
    let d = NegBinomial::new(1.0, 1.0 - q).unwrap();
    assert_eq!((d.sf(0), d.quantile(1.0 - q).unwrap()), (q, 0));
}
