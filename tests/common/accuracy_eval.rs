//! Evaluates a crate function by the name the reference points give it, at
//! exact inputs. Shared by `tests/accuracy.rs` (the replay of the points) and
//! `benches/speed.rs`.
//!
//! Names: the special functions by their own name, except `gammp`, `gammq`,
//! `ln_gammp`, `ln_gammq`, `betai`, `ln_betai`, `lgamma` and `lbeta` for
//! `gamma_p`, `gamma_q`, `ln_gamma_p`, `ln_gamma_q`, `beta_reg`, `ln_beta_reg`,
//! `ln_gamma` and `ln_beta`; distribution methods as `<type>.<method>` with the type in
//! lower case (`gamma.cdf`, `negbinomial_ms.sf` for
//! `NegBinomial::from_mean_size`). `params` are the constructor's arguments
//! (the special functions' leading arguments), `x` the method's argument.
//! `mvnormal.pdf` / `mvnormal.log_density` (`MultivariateNormal::density` /
//! `log_density`) take the dimension `d` as `x` and as `params` the mean, the
//! covariance column-major and the point (`d + d² + d` values).
//! `logsumexp` takes its whole input as `params` (`x` is their count), and the
//! moments are `<type>.mean`, `.variance`, `.sd`, `.skewness`,
//! `.kurtosis_excess` and `.entropy` (`x` unused).
//! The test null distributions (`commonstats::htest::null`) are
//! `mannwhitney.cdf` / `.sf` (params `m`, `n`; `x` the U value),
//! `smirnov2.sf` (params `m`, `n`; `x` the integer `k = lcm(m, n)·D`),
//! `kolmogorov.sf` (no params; `x` = z), `ksone.sf` and `kstwo.sf` (param `n`;
//! `x` = d).
#![allow(dead_code)]

#[cfg(feature = "dist")]
use commonstats::dist::{
    Bernoulli, Beta, Binomial, Cauchy, ChiSquared, ContinuousCdf, ContinuousDensity, DiscreteCdf,
    DiscreteMass, Distribution, Exponential, FisherF, Gamma, Geometric, Hypergeometric,
    InverseGaussian, LogNormal, MultivariateNormal, NegBinomial, Normal, Poisson, StudentT,
    StudentizedRange, Uniform, Weibull,
};
#[cfg(feature = "dist")]
use commonstats::htest::null;
use commonstats::special;

/// One input, written as text: digits only is an exact `i64` (integer
/// parameters above 2⁵³ stay exact), anything else (a `.`, an exponent, `inf`,
/// `nan`) an `f64`, parsed with correct rounding.
#[derive(Clone, Copy, Debug)]
pub enum Arg {
    F(f64),
    I(i64),
}

impl Arg {
    pub fn parse(s: &str) -> Result<Arg, String> {
        if let Ok(i) = s.parse::<i64>() {
            return Ok(Arg::I(i));
        }
        s.parse::<f64>()
            .map(Arg::F)
            .map_err(|e| format!("bad number {s:?}: {e}"))
    }
    pub fn f(self) -> f64 {
        match self {
            Arg::F(v) => v,
            Arg::I(i) => i as f64,
        }
    }
    pub fn i(self) -> Result<i64, String> {
        match self {
            Arg::I(i) => Ok(i),
            Arg::F(v) => Err(format!("integer expected, got {v:?}")),
        }
    }
}

/// A result: an `f64`, or an `i64` for the discrete quantiles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Val {
    F(f64),
    I(i64),
}

fn param(params: &[Arg], i: usize) -> Result<Arg, String> {
    params
        .get(i)
        .copied()
        .ok_or_else(|| format!("missing parameter {i}"))
}

pub fn eval(name: &str, params: &[Arg], x: Arg) -> Result<Val, String> {
    let p = |i: usize| param(params, i).map(Arg::f);
    let v = match name {
        "gammp" => special::gamma_p(p(0)?, x.f()),
        "gammq" => special::gamma_q(p(0)?, x.f()),
        "ln_gammp" => special::incomplete::ln_gamma_p(p(0)?, x.f()),
        "ln_gammq" => special::incomplete::ln_gamma_q(p(0)?, x.f()),
        "betai" => special::beta_reg(p(0)?, p(1)?, x.f()),
        // `y = 1 − x` as `beta_reg` forms it.
        "ln_betai" => special::incomplete::ln_beta_reg(p(0)?, p(1)?, x.f(), 1.0 - x.f()),
        "lgamma" => special::ln_gamma(x.f()),
        "lbeta" => special::ln_beta(p(0)?, x.f()),
        "beta" => special::beta(p(0)?, x.f()),
        "inv_beta_reg" => special::inv_beta_reg(p(0)?, p(1)?, x.f()),
        "erf" => special::erf(x.f()),
        "logsumexp" => {
            let xs: Vec<f64> = params.iter().map(|a| a.f()).collect();
            special::logsumexp(&xs)
        }
        "erfc" => special::erfc(x.f()),
        "gamma" => special::gamma(x.f()),
        "digamma" => special::digamma(x.f()),
        "erf_inv" => special::erf_inv(x.f()),
        "erfc_inv" => special::erfc_inv(x.f()),
        "logit" => special::logit(x.f()),
        "logistic" => special::logistic(x.f()),
        _ => return eval_dist(name, params, x),
    };
    Ok(Val::F(v))
}

#[cfg(not(feature = "dist"))]
fn eval_dist(name: &str, _params: &[Arg], _x: Arg) -> Result<Val, String> {
    Err(format!("{name}: needs feature `dist`"))
}

#[cfg(feature = "dist")]
fn eval_dist(name: &str, params: &[Arg], x: Arg) -> Result<Val, String> {
    let (ty, method) = name
        .split_once('.')
        .ok_or_else(|| format!("unknown function {name}"))?;
    let p = |i: usize| param(params, i).map(Arg::f);
    let e = |e: commonstats::StatError| format!("{name}: {e}");
    let size =
        |i: usize| usize::try_from(param(params, i)?.i()?).map_err(|_| format!("{name}: bad size"));
    match name {
        "mannwhitney.cdf" => return Ok(Val::F(null::mann_whitney_cdf(x.f(), size(0)?, size(1)?))),
        "mannwhitney.sf" => return Ok(Val::F(null::mann_whitney_sf(x.f(), size(0)?, size(1)?))),
        "smirnov2.sf" => return Ok(Val::F(null::smirnov2_sf(x.i()?, size(0)?, size(1)?))),
        "kolmogorov.sf" => return Ok(Val::F(null::kolmogorov_limit_sf(x.f()))),
        "ksone.sf" => return Ok(Val::F(null::smirnov_sf(size(0)?, x.f()))),
        "kstwo.sf" => return Ok(Val::F(null::kolmogorov_sf(size(0)?, x.f()))),
        _ => {}
    }
    match ty {
        "normal" => cont(Normal::new(p(0)?, p(1)?).map_err(e)?, method, x),
        "studentt" => cont(StudentT::new(p(0)?).map_err(e)?, method, x),
        "chisquared" => cont(ChiSquared::new(p(0)?).map_err(e)?, method, x),
        "fisherf" => cont(FisherF::new(p(0)?, p(1)?).map_err(e)?, method, x),
        "uniform" => cont(Uniform::new(p(0)?, p(1)?).map_err(e)?, method, x),
        "exponential" => cont(Exponential::new(p(0)?).map_err(e)?, method, x),
        "cauchy" => cont(Cauchy::new(p(0)?, p(1)?).map_err(e)?, method, x),
        "weibull" => cont(Weibull::new(p(0)?, p(1)?).map_err(e)?, method, x),
        "lognormal" => cont(LogNormal::new(p(0)?, p(1)?).map_err(e)?, method, x),
        "gamma" => cont(Gamma::new(p(0)?, p(1)?).map_err(e)?, method, x),
        "beta" => cont(Beta::new(p(0)?, p(1)?).map_err(e)?, method, x),
        "inversegaussian" => cont(InverseGaussian::new(p(0)?, p(1)?).map_err(e)?, method, x),
        "studentizedrange" => cont(StudentizedRange::new(p(0)?, p(1)?).map_err(e)?, method, x),
        "studentt_ls" => cont(
            StudentT::new(p(0)?)
                .map_err(e)?
                .loc_scale(p(1)?, p(2)?)
                .map_err(e)?,
            method,
            x,
        ),
        "weibull_ls" => cont(
            Weibull::new(p(0)?, p(1)?)
                .map_err(e)?
                .loc_scale(p(2)?, p(3)?)
                .map_err(e)?,
            method,
            x,
        ),
        "gamma_ls" => cont(
            Gamma::new(p(0)?, p(1)?)
                .map_err(e)?
                .loc_scale(p(2)?, p(3)?)
                .map_err(e)?,
            method,
            x,
        ),
        "beta_ls" => cont(
            Beta::new(p(0)?, p(1)?)
                .map_err(e)?
                .loc_scale(p(2)?, p(3)?)
                .map_err(e)?,
            method,
            x,
        ),
        "bernoulli" => disc(Bernoulli::new(p(0)?).map_err(e)?, method, x),
        "binomial" => disc(
            Binomial::new(param(params, 0)?.i()?, p(1)?).map_err(e)?,
            method,
            x,
        ),
        "poisson" => disc(Poisson::new(p(0)?).map_err(e)?, method, x),
        "geometric" => disc(Geometric::new(p(0)?).map_err(e)?, method, x),
        "negbinomial" => disc(NegBinomial::new(p(0)?, p(1)?).map_err(e)?, method, x),
        "negbinomial_ms" => disc(
            NegBinomial::from_mean_size(p(0)?, p(1)?).map_err(e)?,
            method,
            x,
        ),
        "hypergeometric" => disc(
            Hypergeometric::new(
                param(params, 0)?.i()?,
                param(params, 1)?.i()?,
                param(params, 2)?.i()?,
            )
            .map_err(e)?,
            method,
            x,
        ),
        "mvnormal" => {
            let d = usize::try_from(x.i()?).map_err(|_| format!("{name}: bad dimension"))?;
            let v: Vec<f64> = params.iter().map(|a| a.f()).collect();
            if d.checked_mul(d + 2) != Some(v.len()) {
                return Err("mvnormal: expected d² + 2d parameters".into());
            }
            let (mean, rest) = v.split_at(d);
            let (cov, pt) = rest.split_at(d * d);
            let m = MultivariateNormal::new(mean, cov).map_err(e)?;
            match method {
                "pdf" => m.density(pt),
                "log_density" => m.log_density(pt),
                _ => return Err(format!("unknown method {method}")),
            }
            .map(Val::F)
            .map_err(e)
        }
        _ => Err(format!("unknown function {name}")),
    }
}

#[cfg(feature = "dist")]
fn cont<D: ContinuousCdf + ContinuousDensity + Distribution>(
    d: D,
    method: &str,
    x: Arg,
) -> Result<Val, String> {
    if let Some(v) = moment(&d, method) {
        return v;
    }
    let x = x.f();
    let e = |e: commonstats::StatError| format!("{method}: {e}");
    Ok(Val::F(match method {
        "cdf" => d.cdf(x),
        "sf" => d.sf(x),
        "pdf" => d.density(x),
        "log_density" => d.log_density(x),
        "ln_cdf" => d.ln_cdf(x),
        "ln_sf" => d.ln_sf(x),
        "quantile" => d.quantile(x).map_err(e)?,
        "isf" => d.isf(x).map_err(e)?,
        _ => return Err(format!("unknown method {method}")),
    }))
}

#[cfg(feature = "dist")]
fn disc<D: DiscreteCdf + DiscreteMass + Distribution>(
    d: D,
    method: &str,
    x: Arg,
) -> Result<Val, String> {
    if let Some(v) = moment(&d, method) {
        return v;
    }
    let e = |e: commonstats::StatError| format!("{method}: {e}");
    Ok(match method {
        "mass" => Val::F(d.mass(x.i()?)),
        "log_mass" => Val::F(d.log_mass(x.i()?)),
        "cdf" => Val::F(d.cdf(x.i()?)),
        "sf" => Val::F(d.sf(x.i()?)),
        "quantile" => Val::I(d.quantile(x.f()).map_err(e)?),
        _ => return Err(format!("unknown method {method}")),
    })
}

/// `Some` for a moment method (`mean`, `variance`, `sd`, `skewness`,
/// `kurtosis_excess`, `entropy`): its value, or `Err` where the type has none.
#[cfg(feature = "dist")]
fn moment(d: &impl Distribution, method: &str) -> Option<Result<Val, String>> {
    let v = match method {
        "mean" => d.mean(),
        "variance" => d.variance(),
        "sd" => d.sd(),
        "skewness" => d.skewness(),
        "kurtosis_excess" => d.kurtosis_excess(),
        "entropy" => d.entropy(),
        _ => return None,
    };
    Some(v.map(Val::F).ok_or_else(|| format!("{method}: undefined")))
}
