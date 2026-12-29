//! Kernel density estimates ([`Kde`]).
use crate::accum::Accumulator;
use crate::accum::simple::Sum;
use crate::descriptive;
use crate::error::StatError;
use crate::math;
use alloc::vec::Vec;

/// Kernel function for KDE.
///
/// Convention: each kernel integrates to 1 over ℝ; the bandwidth `h` scales
/// the kernel as written below (for Epanechnikov, the support half-width, not
/// its standard deviation h/√5).
/// Gaussian matches `scipy.stats.gaussian_kde`; Epanechnikov matches
/// `sklearn.neighbors.KernelDensity(kernel='epanechnikov', bandwidth=h)`
/// (scipy's `gaussian_kde` has no other kernel). Both are validated against
/// mpmath truth in `tests/fixtures/kde.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Kernel {
    /// Gaussian kernel: K(u) = exp(−u²/2) / √(2π).
    #[default]
    Gaussian,
    /// Epanechnikov kernel: K(u) = 0.75·(1−u²) for |u| ≤ 1, else 0.
    Epanechnikov,
}

/// Bandwidth selection method for KDE.
///
/// `sd` is always sample standard deviation (ddof=1). The two rules are derived
/// for the Gaussian kernel. For [`Kernel::Epanechnikov`] their h is multiplied by
/// (30√π)^(1/5) ≈ 2.214, the ratio of the two kernels' canonical bandwidths
/// (Marron & Nolan 1988), which gives the same amount of smoothing.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub enum Bandwidth {
    /// Silverman's rule: h = sd · (3n/4)^(−1/5).
    ///
    /// Matches scipy `'silverman'` covariance factor. Note: this is the
    /// sd-only variant; the robust min(sd, IQR/1.349) variant is not exposed.
    Silverman,
    /// Scott's rule: h = sd · n^(−1/5).
    ///
    /// Matches scipy `'scott'` covariance factor.
    #[default]
    Scott,
    /// Fixed bandwidth. Must be > 0 and finite.
    Fixed(f64),
}

/// (30√π)^(1/5) = (R/μ₂²)^(1/5) of the Epanechnikov kernel over that of the
/// Gaussian, R = ∫K², μ₂ = ∫u²K.
const EPANECHNIKOV_RULE: f64 = 2.213_804_358_861_339_4;

/// A fitted kernel density estimator.
///
/// Created by [`Kde::fit`]. Stores a copy of the input values and the
/// resolved bandwidth. Query via [`Kde::density`] or [`Kde::evaluate`].
#[derive(Debug, Clone)]
pub struct Kde {
    /// The observations, NaN and ±∞ included.
    data: Vec<f64>,
    /// Resolved bandwidth: h > 0, or NaN when a rule has no positive finite sd.
    h: f64,
    /// The kernel used.
    kernel: Kernel,
}

impl Kde {
    /// Fit a kernel density estimator to `xs`.
    ///
    /// Convention: density estimate is (1/(n·h)) · Σᵢ K((x − xᵢ)/h) where
    /// K is the chosen kernel and h is the resolved bandwidth.
    ///
    /// Every value counts in n. A ±∞ observation adds 0 density at every
    /// finite point. NaN in `xs` gives NaN densities (drop it first with
    /// [`crate::nan::complete`] to omit it). A rule bandwidth whose sd is 0
    /// (constant data) or not finite (NaN or ±∞ in `xs`) is NaN, and so are
    /// the densities. An Epanechnikov rule bandwidth above `f64::MAX` is ∞, and its
    /// densities, below 1e-308, are 0.
    ///
    /// The Gaussian kernel matches scipy.stats.gaussian_kde with `bw_method='silverman'` / `'scott'`;
    /// `Fixed(h)` matches a scalar `bw_method = h/sd` (a scalar sets scipy's
    /// covariance factor, and its kernel sd is that factor times sd, ddof=1).
    ///
    /// # Parameters
    /// - `xs`: input data.
    /// - `kernel`: kernel function (Gaussian or Epanechnikov).
    /// - `bandwidth`: bandwidth selection rule or fixed value.
    ///
    /// # Errors
    /// - `EmptyInput` — `xs` is empty.
    /// - `TooFewObservations{needed:2, got:1}` — one value under a rule, which
    ///   needs its sd.
    /// - `DomainError` — `Fixed(h)` where h ≤ 0 or h is not finite.
    ///
    /// # Example
    /// ```
    /// use commonstats::density::{Kde, Kernel, Bandwidth};
    /// let xs = &[1.0, 2.0, 3.0, 4.0, 5.0];
    /// let k = Kde::fit(xs, Kernel::Gaussian, Bandwidth::Silverman).unwrap();
    /// assert!(k.bandwidth() > 0.0);
    /// assert_eq!(k.n(), 5);
    /// let vals = k.evaluate(&[2.5, 3.0]);
    /// assert_eq!(vals.len(), 2);
    /// ```
    pub fn fit(xs: &[f64], kernel: Kernel, bandwidth: Bandwidth) -> Result<Kde, StatError> {
        descriptive::need_one(xs)?;
        let n = xs.len();
        let canonical = match kernel {
            Kernel::Gaussian => 1.0,
            Kernel::Epanechnikov => EPANECHNIKOV_RULE,
        };
        // A rule bandwidth: sd·factor·canonical, NaN where the sd is 0 or not finite.
        let rule = |factor: f64| -> Result<f64, StatError> {
            let sd = descriptive::sd(xs, descriptive::Ddof::Sample)?;
            Ok(if sd > 0.0 && sd.is_finite() {
                sd * factor * canonical
            } else {
                f64::NAN
            })
        };

        let h = match bandwidth {
            Bandwidth::Fixed(h) => {
                if !h.is_finite() || h <= 0.0 {
                    return Err(StatError::DomainError(
                        "Fixed bandwidth must be finite and > 0",
                    ));
                }
                h
            }
            // h = sd * (3n/4)^(-1/5), sd ddof = 1
            Bandwidth::Silverman => rule(math::pow(3.0 * n as f64 / 4.0, -0.2))?,
            // h = sd * n^(-1/5)
            Bandwidth::Scott => rule(math::pow(n as f64, -0.2))?,
        };

        Ok(Kde {
            data: xs.to_vec(),
            h,
            kernel,
        })
    }
    /// Evaluate the KDE density at a single point `x`.
    ///
    /// Formula: (1/(n·h)) · Σᵢ K((x − xᵢ)/h).
    /// NaN when `x`, the bandwidth or any observation is NaN; otherwise 0 at
    /// ±∞.
    ///
    /// Convention: identical to `scipy.stats.gaussian_kde.evaluate([x])[0]`
    /// at the same bandwidth (Gaussian kernel; Epanechnikov: see [`Kernel`]).
    ///
    /// Accuracy: the rounding of the sum does not grow with n. On 100 to
    /// 1,000,000 normal values with the Gaussian kernel it is at most about
    /// 2e-15 relative, besides the error of the kernel values themselves.
    pub fn density(&self, x: f64) -> f64 {
        self.scaled(self.sum(x))
    }

    /// The sum of the kernels at `x`.
    fn sum(&self, x: f64) -> f64 {
        if x.is_infinite() {
            // Every kernel vanishes at ±∞; a NaN bandwidth or observation still gives NaN.
            let nan = self.h.is_nan() || self.data.iter().any(|v| v.is_nan());
            return if nan { f64::NAN } else { 0.0 };
        }
        let h = self.h;
        // Plain over each block and compensated over the blocks, as `logsumexp`.
        let mut total = Sum::empty();
        for block in self.data.chunks(256) {
            total.update(
                block
                    .iter()
                    .map(|&xi| {
                        let d = x - xi;
                        // `x − xi` can overflow where the scaled distance fits.
                        let u = if d.is_infinite() && xi.is_finite() {
                            x / h - xi / h
                        } else {
                            d / h
                        };
                        kernel_eval(self.kernel, u)
                    })
                    .sum(),
            );
        }
        total.finalize()
    }

    /// The density from the sum of the kernels.
    fn scaled(&self, sum: f64) -> f64 {
        let n = self.data.len() as f64;
        let nh = n * self.h;
        if nh.is_infinite() {
            sum / n / self.h
        } else {
            sum / nh
        }
    }

    /// Evaluate the KDE density at every point in `grid`.
    ///
    /// Returns a `Vec<f64>` of length `grid.len()`, each entry as
    /// [`Kde::density`]. With the Gaussian kernel an entry can differ from it
    /// in the last digits, by about 1e-14 relative at most: where it is faster,
    /// for more than 100 observations and 10 points, the observations are first
    /// summed in cells half a bandwidth wide. The cost is then about n + m
    /// instead of the n·m kernel values of the direct sum.
    pub fn evaluate(&self, grid: &[f64]) -> Vec<f64> {
        let cells = Cells::new(self, grid.len());
        let near = |x| cells.as_ref().and_then(|c| c.sum(x));
        let sum = |x| near(x).unwrap_or_else(|| self.sum(x));
        grid.iter().map(|&x| self.scaled(sum(x))).collect()
    }

    /// The resolved bandwidth h.
    pub fn bandwidth(&self) -> f64 {
        self.h
    }

    /// Number of observations used to fit the KDE, NaN and ±∞ included.
    pub fn n(&self) -> usize {
        self.data.len()
    }
}

/// Taylor terms of a cell of [`Cells`].
const TERMS: usize = 24;

/// The observations in cells half a bandwidth wide (the fast Gauss transform of Greengard & Strain
/// 1991, in one dimension). With `δ` the place of an observation from the centre of its cell and `u`
/// that of the point, both in bandwidths, `e^(−(u − δ)²/2) = e^(−u²/2)·Σ_k u^k·(e^(−δ²/2)·δ^k/k!)`:
/// each cell keeps its centre and the sums over its observations. `|δ| ≤ ¼`, so 24 terms are enough
/// to rounding.
struct Cells {
    low: f64,
    h: f64,
    cells: Vec<(f64, [f64; TERMS])>,
}

impl Cells {
    /// `None` where the direct sum is as fast or the cells do not apply: another kernel, values that are
    /// not finite, too many cells, or a bandwidth at the rounding of the data or near the end of f64.
    fn new(kde: &Kde, points: usize) -> Option<Self> {
        let (data, h) = (&kde.data, kde.h);
        let (low, high) = (descriptive::min(data).ok()?, descriptive::max(data).ok()?);
        // NaN or ∞ for data that are not finite.
        let count = (high - low) / h * 2.0 + 1.0;
        let (n, points) = (data.len() as f64, points as f64);
        // In kernel evaluations, measured: 10 for an observation, 40 for a cell, 100 for a point.
        let faster = 10.0 * n + 40.0 * count + 100.0 * points < n * points;
        // At most 26 MB while the cells are built, 13 MB after. The centres round by up to h/32, and stay normal numbers.
        let fits = count <= 65_536.0 && h >= math::pow2(-48) * high.max(-low).max(1e-275);
        if kde.kernel != Kernel::Gaussian || !faster || !fits {
            return None;
        }
        let centre = |i| low + (0.5 * i as f64 + 0.25) * h;
        // Compensated: with plain sums a million values in one cell would cost about 1e-10.
        let mut cells: Vec<_> = (0..count as usize)
            .map(|i| (centre(i), <[Sum; TERMS]>::default()))
            .collect();
        for &x in data {
            let (centre, sums) = &mut cells[((x - low) / h * 2.0) as usize];
            let d = (x - *centre) / h;
            let mut t = kernel_eval(Kernel::Gaussian, d);
            for s in sums {
                s.update(t);
                t *= d;
            }
        }
        let over_factorial = |sums: [Sum; TERMS]| {
            let (mut k, mut f) = (0.0, 1.0);
            sums.map(|s| {
                let c = s.finalize() / f;
                k += 1.0;
                f *= k;
                c
            })
        };
        let cells = cells.into_iter().map(|(c, s)| (c, over_factorial(s)));
        Some(Cells {
            low,
            h,
            cells: cells.collect(),
        })
    }

    /// The sum of the kernels at `x`. `None` where it is below that of one observation 6 bandwidths
    /// away, as the terms cancel further out, and for a NaN or infinite `x`.
    fn sum(&self, x: f64) -> Option<f64> {
        let at = (x - self.low) / self.h * 2.0;
        // 12 bandwidths: a cell left out is e^(−54) of the nearest one counted.
        let (from, to) = ((at - 24.0) as usize, (at + 25.0) as usize);
        let cells = self.cells.iter().take(to).skip(from);
        let total: f64 = cells
            .filter(|(_, c)| c[0] > 0.0)
            .map(|(centre, c)| {
                let u = (x - centre) / self.h;
                math::exp(-0.5 * u * u) * c.iter().rev().fold(0.0, |s, a| s * u + a)
            })
            .sum();
        (total > 6e-9).then_some(total)
    }
}

/// The kernel at `u`; NaN for NaN `u`.
#[inline]
fn kernel_eval(k: Kernel, u: f64) -> f64 {
    match k {
        Kernel::Gaussian => {
            // K_G(u) = exp(-u²/2) / sqrt(2π), a constant because `libm`'s root is not folded
            const ROOT_2PI: f64 = 2.506_628_274_631_000_2;
            math::exp(-0.5 * u * u) / ROOT_2PI
        }
        Kernel::Epanechnikov => {
            if u.abs() <= 1.0 {
                0.75 * (1.0 - u * u)
            } else if u.is_nan() {
                f64::NAN
            } else {
                0.0
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::StatError;

    #[test]
    fn kde_infinite_observation_adds_nothing_at_a_tiny_bandwidth() {
        // `x / h` overflows, so scaling the infinite observation would be ∞ − ∞.
        for kernel in [Kernel::Gaussian, Kernel::Epanechnikov] {
            for (far, x) in [(f64::INFINITY, 1.5), (f64::NEG_INFINITY, -1.5)] {
                let k = Kde::fit(&[1.0, 2.0, far], kernel, Bandwidth::Fixed(1e-310)).unwrap();
                assert_eq!(k.density(x), 0.0);
            }
        }
    }

    #[test]
    fn kde_too_few_observations() {
        let xs = &[1.0_f64];
        assert_eq!(
            Kde::fit(xs, Kernel::Gaussian, Bandwidth::Silverman).unwrap_err(),
            StatError::TooFewObservations { needed: 2, got: 1 }
        );
        // R density(1, bw = 1): a fixed bandwidth needs no sd.
        let k = Kde::fit(xs, Kernel::Gaussian, Bandwidth::Fixed(1.0)).unwrap();
        assert!((k.density(2.0) - 0.24197072451914337).abs() < 1e-15);
    }

    #[test]
    fn kde_zero_variance_rule_bandwidth_is_nan() {
        for bw in [Bandwidth::Silverman, Bandwidth::Scott] {
            let k = Kde::fit(&[3.0, 3.0, 3.0], Kernel::Epanechnikov, bw).unwrap();
            assert!(k.bandwidth().is_nan());
            assert!(k.density(3.0).is_nan() && k.density(f64::INFINITY).is_nan());
        }
    }

    #[test]
    fn kde_rule_bandwidth_depends_on_the_kernel() {
        let xs = &[1.0, 2.0, 3.0, 4.0, 7.0];
        for bw in [Bandwidth::Silverman, Bandwidth::Scott] {
            let h = |kernel| Kde::fit(xs, kernel, bw).unwrap().bandwidth();
            // mpmath: (30·sqrt(pi))^(1/5)
            let ratio = h(Kernel::Epanechnikov) / h(Kernel::Gaussian);
            assert!((ratio - 2.213_804_358_861_339_4).abs() < 1e-14, "{ratio}");
        }
        let k = Kde::fit(xs, Kernel::Epanechnikov, Bandwidth::Fixed(0.7)).unwrap();
        assert_eq!(k.bandwidth(), 0.7);
    }

    #[test]
    fn kde_fixed_nonpositive() {
        let xs = &[1.0_f64, 2.0, 3.0];
        assert!(matches!(
            Kde::fit(xs, Kernel::Gaussian, Bandwidth::Fixed(0.0)).unwrap_err(),
            StatError::DomainError(_)
        ));
        assert!(matches!(
            Kde::fit(xs, Kernel::Gaussian, Bandwidth::Fixed(-1.0)).unwrap_err(),
            StatError::DomainError(_)
        ));
        assert!(matches!(
            Kde::fit(xs, Kernel::Gaussian, Bandwidth::Fixed(f64::NAN)).unwrap_err(),
            StatError::DomainError(_)
        ));
    }
}
