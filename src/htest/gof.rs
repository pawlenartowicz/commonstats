//! Goodness-of-fit tests of one sample against a shape: [`Gof`].
use super::ks::{kolmogorov_sf, smirnov_sf};
use super::result::{Method, TestResult, analytic, no_scheme};
use super::tails::normal_p;
use crate::Sidedness;
use crate::dist::ContinuousCdf;
use crate::error::StatError;
use crate::math;
use alloc::vec::Vec;

/// The hypothesis of a [`Gof`] fit.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub enum GofH<'a> {
    /// The data are symmetric (skewness 0): D'Agostino's (1970) test of the
    /// sample skewness `g1`. Needs n ≥ 8.
    #[doc(alias("skewtest", "agostino.test"))]
    Skewness,
    /// The data come from `dist`: the one-sample Kolmogorov–Smirnov test with
    /// the finite-n null. Needs n ≥ 1.
    #[doc(alias("ks.test", "ks_1samp", "kstest"))]
    Ks {
        /// The hypothesised continuous distribution, fully specified: a type
        /// of [`crate::dist`] (feature `dist`) or your own `ContinuousCdf`.
        dist: &'a dyn ContinuousCdf,
        /// How the two-sided p-value is computed; the one-sided p-value is
        /// always exact.
        exact: KsExact,
    },
}

/// How the two-sided one-sample Kolmogorov–Smirnov p-value of [`GofH::Ks`]
/// is computed where no closed form applies: from a table, by Durbin's exact
/// matrix, or by the large-n approximation with or without a correction. With `k = ⌈n·d⌉` (`d` the statistic,
/// `w = n·d²`), Durbin's matrix is m × m with `m = 2k − 1`; it costs at most
/// O(m³·log n) double-double operations and `48·m²` bytes. The table holds the
/// matrix's eigenvalues as series in `1/(n·d)` and costs under 1 µs at any n.
/// The approximation costs about as much as the one-sided p-value.
/// [`Gof::test`] gives the regions and how each was measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum KsExact {
    /// The table for n ≥ 12 and `w < 3.7`, which is p above about 1e-3.
    /// Outside it Durbin's matrix for n < 40, and the corrected approximation
    /// from there. The relative error is at most 3.4e-13 with the table, and
    /// above 1e-14 only for p below 0.05; at most 1.5e-16 with the matrix and
    /// 2.0e-15 with the corrected approximation.
    #[default]
    Auto,
    /// Durbin's matrix up to `k = 500` (m = 999: 48 MB, about 0.4 s at n =
    /// 5e4); above it the test returns [`StatError::TooLarge`]. Within
    /// 1.5e-16 relative.
    Always,
    /// The approximation without the correction. Relative error up to about
    /// 0.07/n² from n = 50, more below: 3.5e-2 at n = 3, 1.9e-3 at n = 10.
    Never,
}

/// A one-sample goodness-of-fit fit: fit the data once, then ask for the `test`
/// of a [`GofH`]. No hypothesis here has a confidence interval or an effect
/// size.
///
/// ```
/// use commonstats::{Gof, GofH, Method, Sidedness};
/// let f = Gof::fit(&[1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 9.0, 20.0]).unwrap();
/// let r = f.test(GofH::Skewness, Sidedness::Greater, Method::Analytic).unwrap();
/// assert!(r.statistic > 0.0 && r.p_value < 0.05);
/// ```
#[derive(Clone)]
pub struct Gof {
    x: Vec<f64>,
    has_nan: bool,
}

impl Gof {
    /// Fit a sample. The values are kept as given; ±∞ is an ordinary value. NaN
    /// is kept and every test of the fit then has statistic and p NaN; apply
    /// [`crate::nan::complete`] first to omit it. Each hypothesis states its
    /// own minimum n, checked in `test`.
    ///
    /// # Errors
    /// [`StatError::EmptyInput`] if `x` is empty.
    pub fn fit(x: &[f64]) -> Result<Gof, StatError> {
        if x.is_empty() {
            return Err(StatError::EmptyInput);
        }
        Ok(Gof {
            x: x.to_vec(),
            has_nan: x.iter().any(|v| v.is_nan()),
        })
    }

    /// Test the hypothesis `h`; `side` names the tail of the p-value.
    ///
    /// `Skewness`: the statistic is D'Agostino's Z, standard normal under
    /// symmetry; `Greater` is positive skew. `df` is `None`. With `g1` the
    /// Fisher–Pearson skewness of the sample (no bias correction, as
    /// [`crate::skewness`]), `y = g1·√((n + 1)(n + 3)/(6(n − 2)))`,
    /// `β₂ = 3(n² + 27n − 70)(n + 1)(n + 3)/((n − 2)(n + 5)(n + 7)(n + 9))`,
    /// `W² = −1 + √(2(β₂ − 1))`, `δ = 1/√(½·ln W²)`, `α = √(2/(W² − 1))` and
    /// `Z = δ·asinh(y/α)`. Each p tail comes from its own `erfc`, never as
    /// `1 − p`. Statistic and p are NaN for constant data, ±∞, or NaN in the
    /// data, and for a spread outside the skewness range of
    /// [`crate::accum::moments::Moments`] without rescaling, which it applies for finite
    /// data (that range depends on n: about 1.1e-100 to 1.1e99 for n = 1000). Cost
    /// O(n). Matches `scipy.stats.skewtest` except at `y = 0`, where SciPy
    /// replaces `y` by 1 and returns Z ≈ 1.01 for symmetric data, and this
    /// returns Z = 0 (`tests/fixtures/htest_skew.json`).
    ///
    /// `Ks { dist, exact }`: with `F_i = dist.cdf(x_(i))` over the sorted
    /// data, `Greater` gives `D⁺ = max(i/n − F_i)` (the empirical CDF above
    /// `F`, as R and SciPy name it, the opposite of the crate's "A larger"
    /// rule), `Less` gives `D⁻ = max(F_i − (i − 1)/n)` and `TwoSided` `D =
    /// max(D⁺, D⁻)`; `df` is `None`. ±∞ in the data is an ordinary value (F = 0
    /// or 1); NaN in the data gives NaN statistic and p. The p-value is the
    /// finite-n tail, never `1 − cdf` of a small tail in f64. One-sided:
    /// `P(D⁺_n ≥ d)` by the Birnbaum–Tingey (1951) sum of positive binomial
    /// terms, exact under every `exact`. Two-sided: `P(D_n ≥ d)` with `w =
    /// n·d²`: the exact Ruben–Gambino forms for `n·d ≤ 1`; `2·P(D⁺ ≥ d)` for
    /// `d ≥ ½` (exact) and for `w ≥ 6` (the left-out `P(D⁺ ≥ d, D⁻ ≥ d)` is
    /// under 2.3e-16 relative). Elsewhere [`KsExact`] chooses the
    /// method. The table (`Auto` for n ≥ 12 and `w < 3.7`) holds the
    /// eigenvalues and weights of Durbin's matrix as series in `1/(n·d)`, so
    /// it is the exact null at every n. Durbin's matrix (`Always`, and `Auto`
    /// outside the table for n < 40) takes one row of its n-th power and then
    /// `1 − cdf`, both in double-double. The approximation (`Never`) is
    /// `2·P(D⁺ ≥ d)` plus the `l ≥ 2` terms of the Pelz–Good (1976) expansion
    /// through `n^{−3/2}` in its large-z form, and `1 −` the Pelz–Good series
    /// itself below `w = 0.55`. `Auto` for the rest adds terms in `n^{−2}` to
    /// `n^{−4}`, fitted to Durbin's matrix.
    ///
    /// Accuracy against Durbin's matrix in ball arithmetic and mpmath
    /// (`tests/fixtures/htest_ks1.json`), n = 1 to 1e5 (the approximation to
    /// 3e5), w = 0.1 to 18: one-sided within 2.3e-16 relative; two-sided by
    /// Durbin's matrix or a closed form within 1.5e-16. The table is within
    /// 3.4e-13 of the matrix on 1.3 million points with `⌈n·d⌉ ≤ 500`, and the
    /// corrected approximation within 2.0e-15 on 50,480 (n = 40 to 40,000). The
    /// approximation is worst near `w = 0.3` and within 1e-12 from `w = 4.5`
    /// at every n ≥ 50; [`KsExact`] gives its error by n. Matches
    /// `scipy.stats.kstest(method='exact')` within SciPy's own error (2e-5 at
    /// n = 141). Cost: O(n log n) for the sort; the one-sided sum at most
    /// n·(1 − d) binomial masses, and fewer than 256·max(1, 2/w) where `n·d >
    /// 40 + 2w`; the approximation that plus a few `exp`; the table
    /// and Durbin's matrix as [`KsExact`] gives.
    ///
    /// # Errors
    /// [`StatError::TooFewObservations`] for `Skewness` when n < 8 (checked
    /// after the NaN rule: data with a NaN gives NaN, not this error);
    /// [`StatError::Unsupported`] under `Method::Permutation`, which no
    /// hypothesis here has; [`StatError::TooLarge`] for two-sided `Ks` under
    /// `KsExact::Always`
    /// when Durbin's matrix would pass `k = ⌈n·d⌉ = 500`.
    pub fn test(&self, h: GofH, side: Sidedness, method: Method) -> Result<TestResult, StatError> {
        if matches!(method, Method::Permutation { .. }) {
            return Err(no_scheme());
        }
        if self.has_nan {
            return Ok(analytic(f64::NAN, None, None, f64::NAN, side));
        }
        let n = self.x.len();
        match h {
            GofH::Skewness => {
                if n < 8 {
                    return Err(StatError::TooFewObservations { needed: 8, got: n });
                }
                let z = skew_z(crate::skewness(&self.x)?, n as f64);
                Ok(analytic(z, None, None, normal_p(z, side), side))
            }
            GofH::Ks { dist, exact } => self.ks(dist, side, exact),
        }
    }

    /// The one-sample KS statistic for `side` and its exact p-value.
    fn ks(
        &self,
        dist: &dyn ContinuousCdf,
        side: Sidedness,
        exact: KsExact,
    ) -> Result<TestResult, StatError> {
        let (n, nf) = (self.x.len(), self.x.len() as f64);
        let (mut dp, mut dm) = (0.0f64, 0.0f64);
        for (i, x) in math::sorted_total(&self.x).into_iter().enumerate() {
            let f = dist.cdf(x);
            // f64::max would skip a NaN cdf.
            if f.is_nan() {
                return Ok(analytic(f64::NAN, None, None, f64::NAN, side));
            }
            dp = dp.max((i + 1) as f64 / nf - f);
            dm = dm.max(f - i as f64 / nf);
        }
        let (d, p) = match side {
            Sidedness::Greater => (dp, smirnov_sf(n, dp)),
            Sidedness::Less => (dm, smirnov_sf(n, dm)),
            Sidedness::TwoSided => (dp.max(dm), kolmogorov_sf(n, dp.max(dm), exact)?),
        };
        Ok(analytic(d, None, None, p, side))
    }
}

/// D'Agostino's Z of the skewness `g1` of `n ≥ 8` values; NaN for NaN `g1`.
fn skew_z(g1: f64, n: f64) -> f64 {
    let y = g1 * math::sqrt((n + 1.0) * (n + 3.0) / (6.0 * (n - 2.0)));
    let b2 = 3.0 * (n * n + 27.0 * n - 70.0) * (n + 1.0) * (n + 3.0)
        / ((n - 2.0) * (n + 5.0) * (n + 7.0) * (n + 9.0));
    let w2 = -1.0 + math::sqrt(2.0 * (b2 - 1.0));
    let delta = 1.0 / math::sqrt(0.5 * math::log(w2));
    let alpha = math::sqrt(2.0 / (w2 - 1.0));
    let u = y / alpha;
    let asinh = math::copysign(
        libm::log1p(math::fabs(u) + u * u / (1.0 + math::sqrt(1.0 + u * u))),
        u,
    );
    delta * asinh
}
