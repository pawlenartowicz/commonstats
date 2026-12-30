//! The 13 continuous distributions of the `dist` suite, and [`LocScale`], any of them moved and scaled.
//!
//! Quantile strategy for χ², F, Gamma, Beta, t, the inverse Gaussian and the
//! studentized range: one shared bracketed Newton solver, `bracketed_newton`,
//! on the log of the smaller tail mass: `ln cdf` below the median and `ln sf`
//! above it. Each residual is formed from its own small mass, never as `1 −` a
//! near-1 one. The inverse Gaussian starts it from a normal-term seed and the
//! studentized range, in the upper tail, from a Bonferroni one. For the others
//! it is the fallback:
//! - F and Beta share `beta_root`, and take this solver only where that gives no
//!   root, from an AS 109 seed (Cran, Martin & Thomas 1977), or for F with a df of
//!   2 or less from a Wilson–Hilferty one (Wilson & Hilferty 1931; Abramowitz &
//!   Stegun §26.7).
//! - Gamma and χ² take a closed form or `Gamma::solve_unit_rate`, and where that
//!   gives no root (a tail mass below 1e-290, a shape above 1e15, a root outside
//!   the normal f64 range) this solver from a Wilson–Hilferty seed.
//! - t has its own solver (`special::student::isf`: closed forms, or a close start
//!   and one step of fourth order) and takes this one, on its upper half, for
//!   `df < 1` and for a tail or a density near the end of the f64 range.
//!
//! After this solver F, the inverse Gaussian and the studentized range, and Gamma,
//! χ² and the t tail at a mass up to `POLISH_TAIL_FROM` = 1e-10, take one Newton
//! step on the linear tail mass (`polish_root`), since the log residual fixes the
//! root only to `|ln p|·ε/(2s)`, `s` the slope of `ln mass` in `ln x`.
//!
//! The Normal and Exponential draws use the ziggurat method: Marsaglia & Tsang
//! (2000), "The Ziggurat Method for Generating Random Variables", J. Stat.
//! Softw. 5(8); with the layer and the position taken from separate bits, as in
//! Doornik (2005), "An Improved Ziggurat Method to Generate Normal Random
//! Samples", University of Oxford working paper.
//!
//! <!-- accuracy:begin -->
//! ## Accuracy
//!
//! Worst relative error against the reference values (709278 rows). A cell shows the worst error in the bulk, then the worst over every row; "none" means no row of that function is in the bulk, and a dash means the function has no rows. The bulk is the regimes bulk, mean and mode, and quantile levels 0.01 to 0.99, with every shape parameter between 1e-3 and 1e6. `(n fail)` counts rows that miss the pass rule: relative error at most 1e-14, or at most 1e-12 with r at most 10, where r is the error in units of 2⁻⁵² times the condition scale of the row. A log-valued row whose exp(T) is a normal f64 with |T| above 1 must also have an absolute error at most 1e-12, with r at most 10 when it exceeds 1e-14.
//!
//! | Distribution | cdf | sf | pdf | log_density | quantile | isf | ln_cdf | ln_sf |
//! |---|---|---|---|---|---|---|---|---|
//! | Normal | 1.6e-15 / 2.8e-13 | 1.6e-15 / 3.5e-13 | 1.0e-15 / 2.7e-13 | 5.0e-16 / 2.5e-14 | 1.2e-15 / 1.2e-15 | 1.2e-15 / 1.2e-15 | 1.7e-15 / 2.6e-13 | 1.7e-15 / 2.3e-13 |
//! | StudentT | 2.7e-15 / 1.5e-14 | 2.0e-15 / 4.9e-15 | 2.2e-15 / 4.9e-15 | 5.5e-16 / 1.3e-14 | 3.4e-13 / 3.4e-13 | 3.4e-13 / 3.4e-13 | 2.1e-15 / 4.9e-15 | 2.8e-15 / 1.5e-14 |
//! | ChiSquared | 2.5e-15 / 4.8e-15 | 4.0e-15 / 4.0e-15 | 3.4e-15 / 3.9e-15 | 1.0e-15 / 2.4e-14 | 1.9e-13 / 4.5e-13 | 2.0e-13 / 4.7e-13 | 4.0e-15 / 4.0e-15 | 2.4e-15 / 4.8e-15 |
//! | FisherF | 8.3e-15 / 2.0e-13 (2 fail) | 1.2e-14 / 1.6e-13 (2 fail) | 5.1e-15 / 7.3e-13 | 1.0e-14 / 3.4e-14 | 3.6e-13 / 5.1e-13 (2 fail) | 3.0e-13 / 6.0e-13 (7 fail) | 1.2e-14 / 1.6e-13 (2 fail) | 8.4e-15 / 2.0e-13 (2 fail) |
//! | Uniform | 9.2e-17 / 1.1e-16 | 1.1e-16 / 1.2e-16 | 7.8e-17 / 7.8e-17 | 3.4e-17 / 5.1e-17 | 1.0e-16 / 1.1e-16 | 1.0e-16 / 1.1e-16 | 1.0e-16 / 1.8e-16 | 8.5e-17 / 1.9e-16 |
//! | Exponential | 1.1e-16 / 2.4e-16 | 3.6e-16 / 4.1e-15 | 3.0e-16 / 4.2e-15 | 1.3e-16 / 5.9e-16 | 2.1e-16 / 2.1e-16 | 2.3e-16 / 2.3e-16 | 3.8e-16 / 4.0e-15 | 1.1e-16 / 1.9e-16 |
//! | Cauchy | 1.2e-16 / 2.0e-16 | 1.2e-16 / 2.4e-16 | 3.9e-16 / 3.9e-16 | 2.3e-16 / 2.6e-16 | 3.8e-16 / 3.8e-16 | 3.8e-16 / 3.8e-16 | 1.3e-16 / 2.7e-16 | 1.3e-16 / 2.7e-16 |
//! | Weibull | 1.4e-16 / 5.9e-14 | 1.2e-15 / 1.9e-13 | 4.0e-15 / 2.1e-13 | 5.9e-14 / 1.4e-12 (1 fail) | 1.1e-13 / 1.1e-13 | 1.1e-13 / 1.9e-13 | 1.2e-15 / 1.9e-13 | 1.1e-16 / 5.9e-14 (1 fail) |
//! | LogNormal | 4.4e-15 / 6.5e-15 | 3.5e-15 / 7.2e-15 | 3.9e-15 / 2.7e-13 | 1.2e-13 / 1.2e-13 | 2.8e-13 / 2.8e-13 | 2.8e-13 / 2.8e-13 | 3.8e-15 / 7.3e-15 | 4.4e-15 / 6.4e-15 |
//! | Gamma | 3.0e-15 / 4.1e-15 | 3.1e-15 / 4.3e-15 | 3.1e-15 / 7.8e-14 | 6.7e-16 / 4.0e-08 (2 fail) | 6.6e-14 / 3.7e-13 | 6.6e-14 / 5.3e-13 | 3.1e-15 / 8.8e-15 | 3.0e-15 / 4.1e-15 |
//! | Beta | 3.5e-14 / 7.2e-14 | 2.6e-14 / 9.1e-14 | 3.2e-14 / 9.1e-14 | 1.3e-13 / 1.3e-13 | 1.6e-13 / 3.6e-13 | 2.4e-13 / 3.6e-13 | 2.7e-14 / 9.1e-14 | 3.5e-14 / 7.2e-14 |
//! | InverseGaussian | 2.3e-15 / 4.2e-13 | 4.1e-15 / 4.8e-13 | 4.5e-15 / 2.7e-13 | 2.6e-13 / 2.6e-13 | 1.6e-15 / 1.6e-15 | 1.6e-15 / 1.6e-15 | 4.1e-15 / 4.8e-13 | 2.3e-15 / 4.2e-13 |
//! | StudentizedRange | 8.3e-15 / 7.4e-14 | 1.1e-14 / 1.8e-13 | 8.3e-15 / 5.4e-14 (143 fail) | – | 1.2e-15 / 1.4e-15 | 2.0e-15 / 2.0e-15 | – | – |
//!
//! - Exception for `Gamma.log_density` when `a <= 1e-10 and 0.5 * a < x / scale < 2 * a`: the log density crosses 0 here (-2.3e-9) out of terms of size 23; absolute error 9e-17, and r is not known for these rows (worst relative error 4.0e-08 over 13 rows).
//! - Exception for `LogNormal.log_density` when `|ln f| < 1.2e-5`: the log density crosses 0 here; absolute error 1.5e-16 (worst relative error 3.3e-07 at ln f = -4e-16).
//! - Exception for `LogNormal.quantile` and `LogNormal.isf` when `|mu| > 1000`: a finite result needs `sigma * z` to cancel `mu`, and the rounding of `sigma * z` stays in the exponent; relative error up to about 5e-16 * |mu| (measured for |mu| from 1e3 to 2e12), r at most 1.5 (measured for |mu| to 5e4).
//! - Exception for `Weibull.log_density` when `c < 0.05 and scale <= 1e-290`: (x/scale)^c, about 520, cancels against -ln(scale) in f64; absolute error 5.6e-14 (worst relative error 1.4e-12 over 191 rows).
//! - Exception for `Weibull.ln_sf` when `x / scale > 1e307`: x/scale near the top of f64: its rounding enters (x/scale)^c; r is not known for these rows (worst relative error 3.6e-14 over 4 rows).
//! - Exception for `FisherF` when `max(dfn, dfd) >= 8e8 and min(dfn, dfd) < 16`: r is not known for these rows; the incomplete beta's argument is rounded once from x, which moves a far tail by about |ln tail|·ε (worst relative error 2.0e-13 over 10344 rows).
//! - Exception for `FisherF.quantile` when `q < 2.2250738585072014e-308`: at a subnormal tail mass the closing Newton step on the mass is skipped, and the log residual's rounding |ln q|·ε/2 is left in (worst relative error 5.1e-14 over 30 rows).
//! - Exception for `FisherF.isf` when `q < 2.2250738585072014e-308`: at a subnormal tail mass the closing Newton step on the mass is skipped, and the log residual's rounding |ln q|·ε/2 is left in (worst relative error 6.7e-14 over 33 rows).
//! - Exception for `Beta.quantile` when `b <= 2e-8`: the quantile is within 2^-53 of 1 and passes, but cdf at that f64 is far from q, so the round trip cannot hold in f64 (324 points).
//! - Exception for `Beta`: cdf or sf steps backwards between neighbouring points by at most 2.2e-15 relative (10 points).
//! - Exception for `ChiSquared`: cdf or sf steps backwards between neighbouring points by at most 1.7e-15 relative (15 points).
//! - Exception for `FisherF`: cdf or sf steps backwards between neighbouring points by at most 1.3e-15 relative (23 points).
//! - Exception for `Gamma`: cdf or sf steps backwards between neighbouring points by at most 1.7e-15 relative (9 points).
//! - Exception for `InverseGaussian`: cdf or sf steps backwards between neighbouring points by at most 1.1e-15 relative (6 points).
//! - Exception for `Weibull`: cdf or sf steps backwards between neighbouring points by at most 6.1e-15 (36 ulps, at a cdf of 5e-93 and 3.4e-12) relative (2 points).
//! - Exception for `Beta.quantile` when `a >= 6e6 and b <= 0.0024`: the exact root of Beta(6951927.96, 0.00233572) at p = 0.05 lies between 1 - 2^-54 and 1 (cdf there is 0.048 and 1), so the nearest f64 is 1.0 and the quantile is right; cdf(1.0) is 1, so the round trip cannot hold (70 points).
//! - Exception for `StudentizedRange.pdf` when `(k >= 22 and x / scale < 2) or x / scale >= 10`: speed exception, a tighter fit of the range table is too complicated for the gain; r is not known for the density, so every row is held to 1e-14; the range table is fitted to 1e-14·|ln f_R|, and the density there comes from w where f_R is below about e^-19 (up to 5.4e-14) (worst relative error 5.4e-14 over 1522 rows).
//! - Exception for `StudentizedRange`: cdf or sf steps backwards between neighbouring points near the median by at most 2 ulps (std build only).
//! <!-- accuracy:end -->

mod beta;
mod cauchy;
mod chi_squared;
mod exponential;
mod fisher_f;
mod gamma;
mod inverse_gaussian;
mod ln_quad;
mod loc_scale;
mod log_normal;
mod normal;
mod srange_fit;
mod srange_table;
mod student_t;
mod studentized_range;
mod uniform;
mod weibull;

pub use beta::Beta;
pub use cauchy::Cauchy;
pub use chi_squared::ChiSquared;
pub use exponential::Exponential;
pub use fisher_f::FisherF;
pub use gamma::Gamma;
pub use inverse_gaussian::InverseGaussian;
pub use loc_scale::LocScale;
pub use log_normal::LogNormal;
pub use normal::Normal;
pub use student_t::StudentT;
pub use studentized_range::StudentizedRange;
pub use uniform::Uniform;
pub use weibull::Weibull;

use crate::error::{StatError, check_prob};

/// Size of the f64 log-density terms above which the Weibull, inverse
/// Gaussian and log-normal densities take their log in double-double, one
/// threshold per family. It bounds the terms, not their sum, so a log near 0
/// from two large terms that cancel is covered too. Each is the size of the
/// smallest-term reference row that the f64 log fails (pass rule) and the
/// double-double one passes, rounded down: 46.05 for the Weibull
/// (`Weibull(1e10, 1).log_density(0.9999999976974149)`, two terms of 23 that
/// cancel), 346.3 for the inverse Gaussian and 867.9 for the log-normal
/// (864.5 without `ln σ`, the measure its direct form uses). Below them the
/// bulk stays on the f64 path.
const WEIBULL_DD_FROM: f64 = 45.0;
/// See `WEIBULL_DD_FROM`.
const INVGAUSS_DD_FROM: f64 = 340.0;
/// See `WEIBULL_DD_FROM`.
const LOGNORMAL_DD_FROM: f64 = 860.0;

/// Tail mass at or below which a bracketed Gamma (χ²) or t tail solve, and a
/// log-normal quantile with `σ|z| > 16`, take one `polish_root` step. Measured on
/// the reference values: the rows that step fixes are at a mass of 1e-30 or below
/// for χ², Gamma and t, and 1e-10 or below for the log-normal.
const POLISH_TAIL_FROM: f64 = 1e-10;

/// Whether a density whose f64 log is `l`, with terms of total size `s`, takes
/// its log in double-double, given its family's threshold `t`. Past
/// `|l| = 1e3` the density is 0 or ∞ and the f64 log is within a few ε
/// relative.
fn ln_terms_dd_region(l: f64, s: f64, t: f64) -> bool {
    s > t && l > -1e3 && l < 1e3
}

/// `quantile(p)` (`upper = false`) or `isf(q)` (`upper = true`) of a
/// distribution on `(0, ∞)`: range check, the endpoints (`0` and `∞`, swapped
/// for `isf`), and otherwise `solve(target, side)` on whichever tail mass is
/// ≤ 0.5. `1 − t` is exact in f64 for `t ∈ [0.5, 1]` (Sterbenz), so flipping
/// the tail costs nothing, while a Newton residual formed on the near-1 mass
/// would keep only ~8 digits. Serves `FisherF`, `Gamma` (and so `ChiSquared`),
/// `InverseGaussian` and `StudentizedRange`.
fn positive_quantile(
    t: f64,
    upper: bool,
    solve: impl Fn(f64, bool) -> f64,
) -> Result<f64, StatError> {
    check_prob(t)?;
    if t == 0.0 {
        return Ok(if upper { f64::INFINITY } else { 0.0 });
    }
    if t == 1.0 {
        return Ok(if upper { 0.0 } else { f64::INFINITY });
    }
    Ok(if t > 0.5 {
        solve(1.0 - t, !upper)
    } else {
        solve(t, upper)
    })
}

/// `ln Γ(1 + s)` for `s > 0`, at full relative precision next to its zero
/// `s = 0` (`ln_gamma_1p` up to 1.25, `ln_gamma(1 + s)` above).
fn ln_gamma_1p(s: f64) -> f64 {
    if s <= 1.25 {
        crate::special::elementary::ln_gamma_1p(s)
    } else {
        crate::special::ln_gamma(1.0 + s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dist::draws::std_normal_draw;
    use crate::dist::{ContinuousCdf, ContinuousDensity, Distribution, Sampler};
    use crate::error::StatError;
    use crate::rng::CommonStatsRng;

    #[test]
    fn t_at_infinite_df_is_the_normal() {
        let (t, n) = (
            StudentT::new(f64::INFINITY).unwrap(),
            Normal::new(0.0, 1.0).unwrap(),
        );
        let same = |a: f64, b: f64| assert_eq!(a.to_bits(), b.to_bits(), "{a:e} {b:e}");
        for x in [0.0, 1e-300, 0.3, 5.0, 38.0, 1e200, f64::INFINITY] {
            for x in [x, -x] {
                same(t.density(x), n.density(x));
                same(t.log_density(x), n.log_density(x));
                same(t.cdf(x), n.cdf(x));
                same(t.sf(x), n.sf(x));
                same(t.ln_cdf(x), n.ln_cdf(x));
                same(t.ln_sf(x), n.ln_sf(x));
            }
        }
        assert!(t.cdf(f64::NAN).is_nan());
        let range = StudentizedRange::new(2.0, f64::INFINITY).unwrap();
        for p in [0.0, 1e-320, 1e-10, 0.2, 0.5, 0.9, 1.0] {
            same(t.quantile(p).unwrap(), n.quantile(p).unwrap());
            same(t.isf(p).unwrap(), n.isf(p).unwrap());
            if p > 1e-300 && p < 0.25 {
                // `range` with k = 2 is √2·|T|; past ½ it is solved on the cdf.
                let want = core::f64::consts::SQRT_2 * n.isf(p).unwrap();
                same(range.isf(2.0 * p).unwrap(), want);
            }
        }
        let (mut a, mut b) = (CommonStatsRng::new(1, 1), CommonStatsRng::new(1, 1));
        for _ in 0..1000 {
            same(t.sample(&mut a), n.sample(&mut b));
        }
        assert_eq!((t.mean(), t.variance()), (Some(0.0), Some(1.0)));
        assert_eq!((t.skewness(), t.kurtosis_excess()), (Some(0.0), Some(0.0)));
        assert_eq!(t, t);
    }

    #[test]
    fn a_bad_location_is_named_in_the_error() {
        let nan = f64::NAN;
        let named = |r: Result<(), StatError>, name: &str| match r {
            Err(StatError::DomainError(m)) => assert!(m.contains(name), "{m}"),
            r => panic!("{name}: {r:?}"),
        };
        named(Normal::new(nan, 1.0).map(|_| ()), "mean");
        named(Cauchy::new(nan, 1.0).map(|_| ()), "loc");
        named(LogNormal::new(nan, 1.0).map(|_| ()), "mu");
    }

    #[test]
    fn draws_finite_where_only_the_offset_overflows() {
        // x = 1.7e308·(z − 1) for Normal, 1.7e308·(r − 1) for Cauchy: an f64
        // for |z − 1| < 1.05, where `scale·z` alone overflows past z = 1.06.
        let (mut a, mut b) = (CommonStatsRng::new(3, 0), CommonStatsRng::new(3, 0));
        let n = Normal::new(-1.7e308, 1.7e308).unwrap();
        let mut hit = 0;
        for _ in 0..20_000 {
            let z = std_normal_draw(&mut b);
            let x = n.sample(&mut a);
            if (z - 1.0).abs() < 1.05 {
                assert!(x.is_finite(), "z {z}: {x}");
                hit += usize::from(z > 1.06);
            }
        }
        assert!(hit > 100, "{hit}");
        let c = Cauchy::new(-1.7e308, 1.7e308).unwrap();
        let mut hit = 0;
        for _ in 0..20_000 {
            let r = std_normal_draw(&mut b) / std_normal_draw(&mut b);
            let x = c.sample(&mut a);
            if (r - 1.0).abs() < 1.05 {
                assert!(x.is_finite(), "r {r}: {x}");
                hit += usize::from(r > 1.06);
            }
        }
        assert!(hit > 100, "{hit}");
    }
}
