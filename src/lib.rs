//! CommonStats — WASM-first statistical core.
//!
//! Base (always compiled): special functions (`special`), the mergeable
//! accumulator core (`accum`), descriptives (`descriptive`), kernel density and
//! auto-histograms (`density`), distribution-free transforms (`transform`), and
//! hypothesis tests (`htest`, with `Method::Permutation`), dense linear
//! algebra (`linalg`: QR, Cholesky, the Gram matrix, top-k tridiagonal
//! eigenpairs), the fixed-bin histogram
//! and ECDF (`accum::histogram`), the counter-based Philox RNG with Lemire
//! bounded ints (`rng`), and resampling (`resample`: draw-addressable index
//! generation, sign-flip generation, the permutation-test draws, p-values
//! from stored nulls (`p_fwe`, `min_p_value`, `null_z`), the
//! `NullDist`/`BootDist` distribution accumulators, and a serial reference
//! driver), and the traits a continuous distribution implements
//! (`dist::ContinuousCdf`, `dist::Distribution`). Feature-gated: `dist`
//! (continuous + discrete distribution objects with CDF/SF/PDF/quantile, and
//! the multivariate normal).
//!
//! ## Float math
//!
//! By default (feature `std`) elementary functions such as `exp`, `ln` and
//! `powf` call `std`'s `f64` methods, the host's math library: faster, but
//! results may differ between hosts by about an ulp. Feature `bit-parity`
//! routes them through `libm` (pure Rust) even when `std` is on, so the same
//! commonstats and `libm` versions give the same bits on every target, native
//! or WASM. `bit-parity` wins over `std`, so no dependency can switch it off.
//! Without default features the crate is `no_std` + `alloc` and uses `libm`.
//!
//! ## Accuracy policy
//!
//! The functions in `special` and the `dist` types are checked against
//! reference values correct to about 1 ulp of f64; `tests/accuracy.rs` replays
//! a fixed sample of them with `bit-parity`. A row passes when its relative error, taken against at least 2⁻¹⁰²², is at
//! most 1e-14, or at most 1e-12 with r ≤ 10 or as a speed exception, where r is
//! the error in units of ε · max(K, |truth|, 2⁻¹⁰²²), ε = 2⁻⁵², and K is |truth|
//! times the summed relative sensitivities to the inputs, leaving out shape
//! parameters with an integer value. K·ε is the error of a backward-stable
//! algorithm, so r counts how many times worse than that this implementation is.
//! A speed exception is a region where a more accurate method exists but costs
//! too much time or is too complicated; the module tables list each one with its
//! inputs and the speed gained or what is too complicated.
//!
//! A log-valued output (`ln_cdf`, `ln_sf`, `log_density`, `log_mass`, `ln_gamma`,
//! `ln_beta`, the log incomplete gamma and beta) whose exp(truth) is a normal f64
//! and with |truth| > 1 must also have an absolute error at most 1e-12, with
//! r ≤ 10 or a speed exception when it is above 1e-14. An absolute error δ in
//! ln f is a relative error δ in f, so the cap makes each log row as strict as
//! its exp twin.
//!
//! A test whose p-value is an approximation has its measured error in its docs
//! instead; the limits above do not apply to it.
//!
//! A NaN, an error for a valid input, a hang, and a wrong discrete quantile
//! always fail. Symmetries must hold bit for bit and complements (`cdf` and
//! `sf`) within 5 ulps of the exact sum.
//!
//! Per-function results are in the accuracy tables at the top of
//! `special::incomplete`, `dist::continuous`, `dist::discrete`,
//! `dist::multivariate` and `special`.
//! They describe the `bit-parity` build.
//!
//! ```
//! use commonstats::htest::*;
//! let g1 = [89., 88., 97., 92.];
//! let g2 = [84., 79., 81., 83.];
//! let fit = TwoSample::fit(&g1, &g2).unwrap();
//! let h = TwoSampleH::Mean { var: VarAssumption::Welch };
//! let r = fit.test(h, Sidedness::TwoSided, Method::Analytic).unwrap();
//! assert!(r.p_value < 0.05);
//! ```
#![no_std]
#![forbid(unsafe_code)]
#![deny(non_ascii_idents)]
#![warn(missing_docs, clippy::too_many_lines)]

extern crate alloc;
// `#[cfg(test)] mod tests` blocks in `src/` compile inside this crate and need `std`
// (HashSet, println!); doctests and `tests/` are separate crates and get it for free.
#[cfg(any(test, feature = "std"))]
extern crate std;

/// The code blocks of `README.md`, run as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

pub mod accum;
mod dd;
pub mod density;
pub mod descriptive;
pub mod dist;
pub mod error;
pub mod htest;
pub mod linalg;
mod math;
pub mod nan;
pub mod resample;
pub mod rng;
mod sidedness;
pub mod special;
pub mod transform;

pub use error::StatError;
pub use sidedness::Sidedness;

pub use descriptive::{
    Ddof, Describe, count, cov, describe, kendall_tau, kurtosis_excess, max, mean, median, min,
    pearson, quantile, range, sd, skewness, spearman, sum, var,
};
pub use htest::{
    Bivariate, BivariateH, Ci, CorMethod, Counts, CountsH, EffectKind, EffectSize, Group, Groups,
    GroupsH, KsExact, Logistic, LogisticH, Method, Ols, OlsH, OneSample, OneSampleH, PermInfo,
    Proportion, ProportionH, ProportionMethod, RankMethod, Table, TableH, TableMethod, TestResult,
    TwoSample, TwoSampleH, VarAssumption, p_adjust_bh,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::density::{Bandwidth, Bins, Kernel, Norm, Rule};
    use crate::transform::{Infinities, Ties};

    /// The usual choice of every option type; changing one changes results.
    #[test]
    fn defaults() {
        assert_eq!(Sidedness::default(), Sidedness::TwoSided);
        assert_eq!(Method::default(), Method::Analytic);
        assert_eq!(EffectKind::default(), EffectKind::Default);
        assert_eq!(TableMethod::default(), TableMethod::Auto);
        assert_eq!(ProportionMethod::default(), ProportionMethod::Exact);
        assert_eq!(VarAssumption::default(), VarAssumption::Welch);
        assert_eq!(RankMethod::default(), RankMethod::Auto);
        assert_eq!(KsExact::default(), KsExact::Auto);
        assert_eq!(CorMethod::default(), CorMethod::Pearson);
        assert_eq!(Ddof::default(), Ddof::Sample);
        assert_eq!(Ties::default(), Ties::Average);
        assert_eq!(Infinities::default(), Infinities::AsExtremes);
        assert_eq!(Kernel::default(), Kernel::Gaussian);
        assert_eq!(Bandwidth::default(), Bandwidth::Scott);
        assert_eq!(Bins::default(), Bins::Rule(Rule::Sturges));
        assert_eq!(Norm::default(), Norm::Count);
    }
}
