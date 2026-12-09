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
//! driver). Feature-gated: `dist` (continuous + discrete distribution objects
//! with CDF/SF/PDF/quantile).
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
//! Every function in `special::incomplete`, `dist::continuous`, and
//! `dist::discrete` is checked against mpmath by `scripts/accuracy_sweep.py`
//! and scored by an error ratio r = observed relative error / (max(κ, 1) · ε),
//! where κ is the function's condition number over its real inputs and
//! ε = 2⁻⁵² ≈ 2.2e-16. κ·ε is the error of a backward-stable algorithm, so r
//! counts how many times worse than that this implementation is: r ≤ 10 is
//! `limit` (at the accuracy the problem allows), 10 to 1000 is `review` (fixed
//! when cheap), and above 1000 is `bug` (a structural error such as
//! cancellation, a subnormal intermediate, or a coarse grid).
//!
//! Also a bug regardless of r: a probability outside [0, 1]; a NaN or error
//! for a valid input (a discrete quantile past `i64::MAX` is an error by
//! contract, not a bug); a quantile outside its support; and `quantile(1)` on
//! a bounded support other than its largest point of positive mass. A cdf
//! that decreases (an sf that increases) between two points of one parameter
//! set is a bug once the drop exceeds 10 · max(κ, 1) · ε relative; smaller
//! drops are reported as seam steps, where two branches each accurate to
//! about ε meet, not as violations.
//!
//! Where κ is huge because the function is near a zero of its own (a
//! location-family quantile landing near 0), r hides errors; the harness
//! also reports the absolute error there. Per-function results are in the
//! accuracy tables at the top of `special::incomplete`, `dist::continuous`,
//! and `dist::discrete`. They describe the `bit-parity` build.
//!
//! ```
//! use commonstats::htest::*;
//! let g1 = [89., 88., 97., 92.];
//! let g2 = [84., 79., 81., 83.];
//! let fit = TwoSample::fit(&g1, &g2).unwrap();
//! let h = TwoSampleH::MeanDiff { var: VarAssumption::Welch };
//! let r = fit.test(h, Sidedness::TwoSided, Method::Analytic).unwrap();
//! assert!(r.p_value < 0.05);
//! ```
#![no_std]
#![forbid(unsafe_code)]
// Public statistical items must be documented per the convention standard.
// `warn` for now; promote to `deny` once the backlog is filled.
#![warn(missing_docs)]

extern crate alloc;
// `#[cfg(test)] mod tests` blocks in `src/` compile inside this crate and need `std`
// (HashSet, println!); doctests and `tests/` are separate crates and get it for free.
#[cfg(any(test, feature = "std"))]
extern crate std;

pub mod accum;
pub mod density;
pub mod descriptive;
#[cfg(feature = "dist")]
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
    Ddof, Describe, count, cov, describe, kurtosis_excess, max, mean, median, min, pearson, range,
    sd, skewness, sum, var,
};
pub use htest::{
    Bivariate, BivariateH, Ci, CorMethod, Counts, CountsH, EffectKind, EffectSize, Group, Groups,
    GroupsH, Method, Ols, OlsH, OneSample, OneSampleH, PermInfo, Proportion, ProportionH, Table,
    TableH, TestResult, TwoSample, TwoSampleH, VarAssumption, p_adjust_bh,
};
