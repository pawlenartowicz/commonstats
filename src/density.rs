//! Kernel density estimation and auto-binned histograms.
//!
//! Two independent entry points:
//! - [`Kde::fit`] — direct-sum KDE with Gaussian or Epanechnikov kernel.
//! - [`histogram`] — bin-rule front-end over [`crate::accum::Histogram`].
//!
//! Both are base-feature (no gate) and WASM-clean.

use crate::accum;
use crate::accum::{Accumulator, HistResult, Histogram};
use crate::descriptive;
use crate::error::StatError;
use crate::math;
use crate::nan;
use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::PI;

// ---------------------------------------------------------------------------
// KDE
// ---------------------------------------------------------------------------

/// Kernel function for KDE.
///
/// Convention: each kernel integrates to 1 over ℝ; the bandwidth `h` scales
/// the kernel as written below (for Epanechnikov, the support half-width, not
/// its standard deviation h/√5).
/// Gaussian matches `scipy.stats.gaussian_kde`; Epanechnikov matches
/// `sklearn.neighbors.KernelDensity(kernel='epanechnikov', bandwidth=h)`
/// (scipy's `gaussian_kde` has no other kernel). Both are validated against
/// mpmath truth in `tests/fixtures/kde.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kernel {
    /// Gaussian kernel: K(u) = exp(−u²/2) / √(2π).
    Gaussian,
    /// Epanechnikov kernel: K(u) = 0.75·(1−u²) for |u| ≤ 1, else 0.
    Epanechnikov,
}

/// Bandwidth selection method for KDE.
///
/// Convention: bandwidth formulas match scipy.stats.gaussian_kde.
/// `sd` is always sample standard deviation (ddof=1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Bandwidth {
    /// Silverman's rule: h = sd · (3n/4)^(−1/5).
    ///
    /// Matches scipy `'silverman'` covariance factor. Note: this is the
    /// sd-only variant; the robust min(sd, IQR/1.349) variant is not exposed.
    Silverman,
    /// Scott's rule: h = sd · n^(−1/5).
    ///
    /// Matches scipy `'scott'` covariance factor.
    Scott,
    /// Fixed bandwidth. Must be > 0 and finite.
    Fixed(f64),
}

/// A fitted kernel density estimator.
///
/// Created by [`Kde::fit`]. Stores a sorted copy of the finite input values
/// and the resolved bandwidth. Query via [`Kde::density`] or [`Kde::evaluate`].
///
/// Matches scipy.stats.gaussian_kde evaluated on the same bandwidth (Gaussian
/// kernel; Epanechnikov: see [`Kernel`]).
#[derive(Debug, Clone)]
pub struct Kde {
    /// Finite observations (NaN already stripped by `fit`).
    data: Vec<f64>,
    /// Resolved bandwidth h > 0.
    h: f64,
    /// The kernel used.
    kernel: Kernel,
}

impl Kde {
    /// Fit a kernel density estimator to `xs`.
    ///
    /// Convention: density estimate is (1/(n·h)) · Σᵢ K((x − xᵢ)/h) where
    /// K is the chosen kernel and h is the resolved bandwidth. NaN policy: Omit.
    ///
    /// Matches scipy.stats.gaussian_kde with `bw_method='silverman'` / `'scott'`;
    /// `Fixed(h)` matches a scalar `bw_method = h/sd` (a scalar sets scipy's
    /// covariance factor, and its kernel sd is that factor times sd, ddof=1).
    ///
    /// # Parameters
    /// - `xs`: input data; NaN values are silently omitted.
    /// - `kernel`: kernel function (Gaussian or Epanechnikov).
    /// - `bandwidth`: bandwidth selection rule or fixed value.
    ///
    /// # Errors
    /// - `EmptyInput` — `xs` is empty.
    /// - `TooFewObservations{needed:2, got:n}` — fewer than 2 finite values.
    /// - `DomainError` — Silverman/Scott on zero-variance data (h would be 0) or on
    ///   data whose sd is not finite (±∞ values, or an sd that overflows).
    /// - `DomainError` — `Fixed(h)` where h ≤ 0 or h is NaN.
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
        let finite = nan::clean(xs)?; // EmptyInput / AllNaN
        let n = finite.len();
        if n < 2 {
            return Err(StatError::TooFewObservations { needed: 2, got: n });
        }

        let h = match bandwidth {
            Bandwidth::Fixed(h) => {
                if !h.is_finite() || h <= 0.0 {
                    return Err(StatError::DomainError(
                        "Fixed bandwidth must be finite and > 0",
                    ));
                }
                h
            }
            Bandwidth::Silverman => {
                // h = sd * (3n/4)^(-1/5); sd ddof=1 via descriptive::sd
                let sd = descriptive::sd(&finite, descriptive::Ddof::Sample)?;
                if sd == 0.0 || !sd.is_finite() {
                    return Err(StatError::DomainError(
                        "zero-variance or non-finite data: Silverman bandwidth undefined",
                    ));
                }
                sd * math::pow(3.0 * n as f64 / 4.0, -0.2)
            }
            Bandwidth::Scott => {
                let sd = descriptive::sd(&finite, descriptive::Ddof::Sample)?;
                if sd == 0.0 || !sd.is_finite() {
                    return Err(StatError::DomainError(
                        "zero-variance or non-finite data: Scott bandwidth undefined",
                    ));
                }
                sd * math::pow(n as f64, -0.2)
            }
        };

        Ok(Kde {
            data: finite,
            h,
            kernel,
        })
    }
    /// Evaluate the KDE density at a single point `x`.
    ///
    /// Formula: (1/(n·h)) · Σᵢ K((x − xᵢ)/h).
    /// NaN `x` → returns 0.0 (not meaningful; use `evaluate` for grids).
    ///
    /// Convention: identical to `scipy.stats.gaussian_kde.evaluate([x])[0]`
    /// at the same bandwidth (Gaussian kernel; Epanechnikov: see [`Kernel`]).
    pub fn density(&self, x: f64) -> f64 {
        if !x.is_finite() {
            return 0.0;
        }
        let n = self.data.len() as f64;
        let h = self.h;
        let sum: f64 = self
            .data
            .iter()
            .map(|&xi| kernel_eval(self.kernel, (x - xi) / h))
            .sum();
        sum / (n * h)
    }

    /// Evaluate the KDE density at every point in `grid`. O(n·m) direct sum.
    ///
    /// Returns a `Vec<f64>` of length `grid.len()`. Non-finite grid points
    /// produce 0.0. Matches scipy.stats.gaussian_kde.evaluate(grid) (Gaussian
    /// kernel; Epanechnikov: see [`Kernel`]).
    pub fn evaluate(&self, grid: &[f64]) -> Vec<f64> {
        grid.iter().map(|&x| self.density(x)).collect()
    }

    /// The resolved bandwidth h.
    pub fn bandwidth(&self) -> f64 {
        self.h
    }

    /// Number of finite observations used to fit the KDE.
    pub fn n(&self) -> usize {
        self.data.len()
    }
}

/// Evaluate kernel K at argument `u`.
///
/// Gaussian: K(u) = exp(−u²/2) / √(2π).
/// Epanechnikov: K(u) = 0.75·(1−u²) for |u| ≤ 1, else 0.
#[inline]
fn kernel_eval(k: Kernel, u: f64) -> f64 {
    match k {
        Kernel::Gaussian => {
            // K_G(u) = exp(-u²/2) / sqrt(2π)
            math::exp(-0.5 * u * u) / math::sqrt(2.0 * PI)
        }
        Kernel::Epanechnikov => {
            // K_E(u) = 0.75(1-u²) for |u|≤1, else 0
            if u.abs() <= 1.0 {
                0.75 * (1.0 - u * u)
            } else {
                0.0
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Auto-bin histograms
// ---------------------------------------------------------------------------

/// Bin specification for [`histogram`].
#[derive(Debug, Clone, PartialEq)]
pub enum Bins {
    /// Exactly `k` equal-width bins; must be ≥ 1.
    Fixed(usize),
    /// Bins of fixed width `w`; must be > 0 and finite. The first edge is the
    /// minimum and the last is the first edge at or past the maximum, so the
    /// last bin can extend beyond the data.
    Width(f64),
    /// Explicit bin edges (length ≥ 2, strictly increasing).
    ///
    /// This is the variable-width path — used by `quantile_edges` from
    /// the t-digest (area 2). Does NOT go through `Histogram::new`.
    Edges(Vec<f64>),
    /// Automatic rule-based bin count.
    Rule(Rule),
}

/// Automatic bin-count rule for [`histogram`].
///
/// All formulas match `numpy.histogram_bin_edges` with the same rule name.
/// n = finite observation count; sd = sample std dev (ddof=1);
/// IQR = type-7 interquartile range via `accum::quantile_sorted`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rule {
    /// Sturges (1926): k = ⌈log₂ n⌉ + 1. Good for near-Normal, small n.
    Sturges,
    /// Scott (1979): w = 3.49·sd·n^(−1/3), k = ⌈range/w⌉; 1 bin when sd = 0
    /// (possible with min ≠ max when the sd underflows).
    Scott,
    /// Freedman–Diaconis (1981): w = 2·IQR·n^(−1/3), k = ⌈range/w⌉;
    /// 1 bin when IQR = 0.
    FreedmanDiaconis,
    /// Rice rule: k = ⌈2·n^(1/3)⌉.
    Rice,
    /// Square-root rule: k = ⌈√n⌉.
    Sqrt,
}

/// Normalization applied to bin counts by [`HistResult::values`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Norm {
    /// Raw counts (integers stored as f64).
    Count,
    /// Probability density: count / (n_in · bin_width), `n_in` the count inside
    /// the bins. Matches numpy `density=True`.
    Density,
    /// Relative frequency: count / n_in. Matches numpy `density=False` divided
    /// by the in-range count.
    Probability,
}

/// Compute a histogram with automatic or explicit binning: the batch form of
/// the streaming [`Histogram`] accumulator.
///
/// Convention:
/// - Returns a [`HistResult`]: `edges.len() = n_bins + 1` and
///   `counts.len() = n_bins`. Normalise with [`HistResult::values`].
/// - `Fixed`/`Width`/`Rule` paths delegate to `accum::Histogram` (which uses
///   `[lo, hi)` half-open bins except the last bin which is closed on the right).
/// - `Edges` path: variable-width bins via `partition_point` binary search;
///   each observation falls into bin `i` where `edges[i] ≤ x < edges[i+1]`
///   (last bin closed on right). Values outside the edges are the result's
///   `underflow` and `overflow`; every other path puts all finite values in
///   the bins.
/// - NaN policy: Omit.
///
/// Matches `numpy.histogram(xs, bins=<rule/edges>)` counts and edges.
///
/// # Parameters
/// - `xs`: input data; NaN values omitted.
/// - `bins`: binning strategy.
///
/// # Errors
/// - `EmptyInput` — `xs` is empty.
/// - `DomainError` — min == max (single-point cloud, can't form bins), except on
///   the `Edges` path.
/// - `DomainError` — `Fixed(0)`.
/// - `DomainError` — the bin count reaches `isize::MAX / 8`, past which its `Vec`s
///   cannot be built (e.g. `Fixed(usize::MAX)`, a tiny `Width`, or a rule whose bin
///   width is vanishingly small).
/// - `DomainError` — `Width(w)` where w ≤ 0 or not finite.
/// - `DomainError` — `hi − lo` is not finite (`±∞` in `xs`, or a span past
///   `f64::MAX`), except on the `Edges` path.
/// - `DomainError` — `Width(w)` whose last edge `lo + n_bins·w` overflows f64.
/// - `DomainError` — `Edges` with fewer than 2 edges or not strictly increasing.
///
/// # Example
/// ```
/// use commonstats::density::{histogram, Bins, Rule, Norm};
/// let xs = &[1.0, 2.0, 2.5, 3.0, 4.0, 5.0];
/// let h = histogram(xs, Bins::Rule(Rule::Sturges)).unwrap();
/// assert_eq!(h.edges.len(), h.counts.len() + 1);
/// assert!(h.edges[0] <= 1.0 && *h.edges.last().unwrap() >= 5.0);
/// assert!((h.values(Norm::Probability).iter().sum::<f64>() - 1.0).abs() < 1e-12);
/// ```
pub fn histogram(xs: &[f64], bins: Bins) -> Result<HistResult, StatError> {
    let finite = nan::clean(xs)?;
    // Handle the Edges path (variable-width): does not go through Histogram::new
    // and needs no data range.
    if let Bins::Edges(ref edges) = bins {
        return histogram_edges(&finite, edges);
    }

    let n = finite.len();
    let n_f = n as f64;

    let lo = descriptive::min(&finite)?;
    let hi = descriptive::max(&finite)?;

    if lo == hi {
        return Err(StatError::DomainError(
            "min == max: cannot form histogram bins",
        ));
    }

    // ±∞ in the data (numpy raises too: "autodetected range ... is not
    // finite") or a span past f64::MAX leaves no finite bin width.
    if !(hi - lo).is_finite() {
        return Err(StatError::DomainError(
            "histogram: data range is not finite",
        ));
    }

    let n_bins = resolve_bin_count(&finite, &bins, lo, hi, n_f)?;

    // `.max(hi)` keeps the maximum inside the bins when `lo + k·w` rounds just
    // below it.
    let top = match bins {
        Bins::Width(w) => (lo + n_bins as f64 * w).max(hi),
        _ => hi,
    };
    if top == f64::INFINITY {
        return Err(StatError::DomainError("histogram: Width bins overflow f64"));
    }
    let mut hist = Histogram::new(lo, top, n_bins)?;
    for &x in &finite {
        hist.update(x);
    }
    Ok(hist.finalize())
}

/// Resolve bin count (and validate) for Fixed/Width/Rule variants.
fn resolve_bin_count(
    finite: &[f64],
    bins: &Bins,
    lo: f64,
    hi: f64,
    n_f: f64,
) -> Result<usize, StatError> {
    let range = hi - lo;
    match bins {
        Bins::Fixed(k) => {
            if *k == 0 {
                return Err(StatError::DomainError("Fixed(0): bin count must be ≥ 1"));
            }
            Ok(*k)
        }
        Bins::Width(w) => {
            if !w.is_finite() || *w <= 0.0 {
                return Err(StatError::DomainError("Width must be finite and > 0"));
            }
            Ok(math::ceil(range / w) as usize)
        }
        Bins::Rule(rule) => resolve_rule_bin_count(finite, *rule, lo, hi, n_f),
        Bins::Edges(_) => unreachable!("Edges handled before resolve_bin_count"),
    }
}

/// Compute number of bins for automatic rules.
fn resolve_rule_bin_count(
    finite: &[f64],
    rule: Rule,
    lo: f64,
    hi: f64,
    n_f: f64,
) -> Result<usize, StatError> {
    let range = hi - lo;
    match rule {
        Rule::Sturges => {
            // k = ⌈log₂ n⌉ + 1
            Ok(math::ceil(math::log2(n_f)) as usize + 1)
        }
        Rule::Scott => {
            // w = 3.49 * sd * n^(-1/3), k = ⌈range/w⌉
            // A zero width gives 1 bin, as numpy does.
            let sd = descriptive::sd(finite, descriptive::Ddof::Sample)?;
            if sd == 0.0 {
                return Ok(1);
            }
            let w = 3.49 * sd * math::pow(n_f, -1.0 / 3.0);
            Ok(math::ceil(range / w) as usize)
        }
        Rule::FreedmanDiaconis => {
            // w = 2 * IQR * n^(-1/3); a zero width gives 1 bin, as numpy does.
            let mut sorted = finite.to_vec();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let q1 = accum::quantile_sorted(&sorted, 0.25);
            let q3 = accum::quantile_sorted(&sorted, 0.75);
            let iqr = q3 - q1;
            if iqr == 0.0 {
                return Ok(1);
            }
            let w = 2.0 * iqr * math::pow(n_f, -1.0 / 3.0);
            Ok(math::ceil(range / w) as usize)
        }
        Rule::Rice => {
            // k = ⌈2 * n^(1/3)⌉
            Ok(math::ceil(2.0 * math::cbrt(n_f)) as usize)
        }
        Rule::Sqrt => {
            // k = ⌈√n⌉
            Ok(math::ceil(math::sqrt(n_f)) as usize)
        }
    }
}

/// Handle the variable-width `Bins::Edges` path via partition_point.
///
/// Does NOT use Histogram::new. Each observation falls into bin i where
/// edges[i] ≤ x < edges[i+1]; the last bin is closed on the right.
/// Values outside the edges are tallied as under- and overflow.
fn histogram_edges(finite: &[f64], edges: &[f64]) -> Result<HistResult, StatError> {
    if edges.len() < 2 {
        return Err(StatError::DomainError(
            "Edges must have at least 2 elements",
        ));
    }
    for w in edges.windows(2) {
        if w[0] >= w[1] {
            return Err(StatError::DomainError("Edges must be strictly increasing"));
        }
    }

    let n_bins = edges.len() - 1;
    let mut counts = vec![0u64; n_bins];
    let last_edge = *edges.last().unwrap();
    let (mut underflow, mut overflow) = (0u64, 0u64);

    for &x in finite {
        // partition_point finds first index i where edges[i] > x.
        // Bin index = i - 1. Values exactly at last edge go in last bin.
        let idx = if x == last_edge {
            n_bins
        } else {
            edges.partition_point(|&e| e <= x)
        };
        // idx is 0 below the first edge and n_bins+1 above the last.
        if idx == 0 {
            underflow += 1;
        } else if idx > n_bins {
            overflow += 1;
        } else {
            counts[idx - 1] += 1;
        }
    }

    Ok(HistResult {
        counts,
        edges: edges.to_vec(),
        underflow,
        overflow,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::StatError;

    // ---- KDE constructor error cases ----

    #[test]
    fn kde_too_few_observations() {
        let xs = &[1.0_f64];
        assert_eq!(
            Kde::fit(xs, Kernel::Gaussian, Bandwidth::Silverman).unwrap_err(),
            StatError::TooFewObservations { needed: 2, got: 1 }
        );
    }

    #[test]
    fn kde_zero_variance_silverman() {
        let xs = &[3.0_f64, 3.0, 3.0, 3.0];
        assert!(matches!(
            Kde::fit(xs, Kernel::Gaussian, Bandwidth::Silverman).unwrap_err(),
            StatError::DomainError(_)
        ));
    }

    #[test]
    fn kde_zero_variance_scott() {
        let xs = &[5.0_f64, 5.0, 5.0];
        assert!(matches!(
            Kde::fit(xs, Kernel::Gaussian, Bandwidth::Scott).unwrap_err(),
            StatError::DomainError(_)
        ));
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

    // ---- histogram error cases ----

    #[test]
    fn hist_min_eq_max() {
        let xs = &[3.0_f64, 3.0, 3.0];
        assert!(matches!(
            histogram(xs, Bins::Fixed(5)).unwrap_err(),
            StatError::DomainError(_)
        ));
    }

    #[test]
    fn hist_fixed_zero() {
        let xs = &[1.0_f64, 2.0, 3.0];
        assert!(matches!(
            histogram(xs, Bins::Fixed(0)).unwrap_err(),
            StatError::DomainError(_)
        ));
    }

    #[test]
    fn hist_width_nonpositive() {
        let xs = &[1.0_f64, 2.0, 3.0];
        assert!(matches!(
            histogram(xs, Bins::Width(0.0)).unwrap_err(),
            StatError::DomainError(_)
        ));
        assert!(matches!(
            histogram(xs, Bins::Width(-1.0)).unwrap_err(),
            StatError::DomainError(_)
        ));
    }

    #[test]
    fn hist_zero_width_rule_one_bin() {
        // numpy 2.3.5: `histogram_bin_edges([0]*10 + [1], 'fd')` → [0, 1] and
        // `histogram_bin_edges([0, 5e-324], 'scott')` → [0, 5e-324].
        let mut xs = [0.0_f64; 11];
        xs[10] = 1.0;
        let h = histogram(&xs, Bins::Rule(Rule::FreedmanDiaconis)).unwrap();
        assert_eq!(h.edges, vec![0.0, 1.0]);
        assert_eq!(h.counts, vec![11]);
        let h = histogram(&[0.0, 5e-324], Bins::Rule(Rule::Scott)).unwrap();
        assert_eq!(h.edges, vec![0.0, 5e-324]);
    }

    #[test]
    fn hist_bin_count_too_large() {
        assert!(matches!(
            histogram(&[0.0, 1.0], Bins::Width(1e-300)).unwrap_err(),
            StatError::DomainError(_)
        ));
        assert!(matches!(
            histogram(&[0.0, 1.0], Bins::Fixed(usize::MAX)).unwrap_err(),
            StatError::DomainError(_)
        ));
        let xs = &[0.0, 1.0, 1.0, 1.0 + 2.2e-16, 1.0, 1e300];
        assert!(matches!(
            histogram(xs, Bins::Rule(Rule::FreedmanDiaconis)).unwrap_err(),
            StatError::DomainError(_)
        ));
    }

    #[test]
    fn hist_non_finite_range() {
        for xs in [
            &[0.0, 1.0, f64::INFINITY][..],
            &[f64::NEG_INFINITY, 0.0, 1.0],
            &[-1.7e308, 1.7e308],
        ] {
            for bins in [
                Bins::Fixed(2),
                Bins::Width(1.0),
                Bins::Rule(Rule::Sturges),
                Bins::Rule(Rule::Scott),
            ] {
                assert!(matches!(
                    histogram(xs, bins).unwrap_err(),
                    StatError::DomainError(_)
                ));
            }
        }
        assert!(matches!(
            histogram(&[0.0, 1.7e308], Bins::Width(1.5e308)).unwrap_err(),
            StatError::DomainError(_)
        ));
        // Explicit finite edges drop ±∞, as numpy does.
        let xs = &[f64::NEG_INFINITY, 0.5, f64::INFINITY];
        let h = histogram(xs, Bins::Edges(vec![0.0, 1.0])).unwrap();
        assert_eq!(h.counts, vec![1]);
        assert_eq!((h.underflow, h.overflow), (1, 1));
    }

    #[test]
    fn hist_edges_too_few() {
        let xs = &[1.0_f64, 2.0, 3.0];
        assert!(matches!(
            histogram(xs, Bins::Edges(vec![1.0])).unwrap_err(),
            StatError::DomainError(_)
        ));
    }

    #[test]
    fn hist_edges_not_strictly_increasing() {
        let xs = &[1.0_f64, 2.0, 3.0];
        assert!(matches!(
            histogram(xs, Bins::Edges(vec![1.0, 2.0, 2.0, 3.0])).unwrap_err(),
            StatError::DomainError(_)
        ));
    }

    #[test]
    fn hist_edges_partition_point_assignment() {
        // edges = [0,1,2,3]; xs = [0.0,0.5,1.0,1.5,2.0,2.5,2.9,3.0]
        // bins: [0,1)→2, [1,2)→2, [2,3]→4
        let xs = &[0.0_f64, 0.5, 1.0, 1.5, 2.0, 2.5, 2.9, 3.0];
        let edges = vec![0.0, 1.0, 2.0, 3.0];
        let h = histogram(xs, Bins::Edges(edges.clone())).unwrap();
        assert_eq!(h.edges, edges);
        assert_eq!(h.counts, vec![2, 2, 4]);
    }

    #[test]
    fn hist_norm_probability() {
        // Asymmetric counts, so a mis-assigned or reordered bin shows.
        let xs = &[1.0_f64, 1.0, 1.0, 4.0];
        let h = histogram(xs, Bins::Fixed(2)).unwrap();
        assert_eq!(h.edges, vec![1.0, 2.5, 4.0]);
        assert_eq!(h.values(Norm::Probability), vec![0.75, 0.25]);
    }

    #[test]
    fn hist_norm_density_edges_variable_width() {
        // Edges: [0,1,3]; xs=[0.0,0.5,1.5,2.5]; counts=[2,2]
        // Density: [2/(4*1), 2/(4*2)] = [0.5, 0.25]
        let xs = &[0.0_f64, 0.5, 1.5, 2.5];
        let edges = vec![0.0, 1.0, 3.0];
        let vals = histogram(xs, Bins::Edges(edges))
            .unwrap()
            .values(Norm::Density);
        assert!((vals[0] - 0.5).abs() < 1e-14, "density bin0: {}", vals[0]);
        assert!((vals[1] - 0.25).abs() < 1e-14, "density bin1: {}", vals[1]);
    }

    // The pre-HistResult normalisation: one width (top − lo)/k on the uniform
    // paths, per-bin widths on `Edges`.
    #[test]
    fn values_match_the_old_normalisation() {
        let xs = [0.3, 1.1, 1.4, 2.0, 2.2, 2.9, 3.7, 4.1, 4.4, 5.0, 5.0, 7.3];
        let (lo, hi) = (0.3, 7.3);
        let cases = [
            Bins::Fixed(1),
            Bins::Fixed(3),
            Bins::Fixed(7),
            Bins::Width(0.9),
            Bins::Rule(Rule::Sturges),
            Bins::Rule(Rule::Scott),
            Bins::Rule(Rule::FreedmanDiaconis),
            Bins::Rule(Rule::Rice),
            Bins::Rule(Rule::Sqrt),
            Bins::Edges(vec![0.0, 1.0, 3.0, 3.5, 8.0]),
            Bins::Edges(vec![1.0, 2.0, 6.0]),
        ];
        for bins in cases {
            let edges_path = matches!(bins, Bins::Edges(_));
            let h = histogram(&xs, bins.clone()).unwrap();
            let k = h.counts.len();
            let n_in = h.counts.iter().sum::<u64>() as f64;
            let top = match bins {
                Bins::Width(w) => (lo + k as f64 * w).max(hi),
                _ => hi,
            };
            let uniform_width = (top - lo) / k as f64;
            let count = h.values(Norm::Count);
            let prob = h.values(Norm::Probability);
            let dens = h.values(Norm::Density);
            for i in 0..k {
                let c = h.counts[i] as f64;
                assert_eq!(count[i], c, "{bins:?} count[{i}]");
                assert_eq!(prob[i], c / n_in, "{bins:?} probability[{i}]");
                let width = if edges_path {
                    h.edges[i + 1] - h.edges[i]
                } else {
                    uniform_width
                };
                let want = c / (n_in * width);
                let ulps =
                    (dens[i] - want).abs() / (want.abs() * f64::EPSILON).max(f64::MIN_POSITIVE);
                assert!(ulps <= 4.0, "{bins:?} density[{i}]: {} vs {want}", dens[i]);
            }
        }
    }
}
