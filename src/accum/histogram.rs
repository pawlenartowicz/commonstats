//! Fixed-bin histogram with its fixed-grid ECDF, a mergeable accumulator.
use super::{Accumulator, Mergeable};
use crate::density::Norm;
use crate::error::StatError;
use alloc::vec;
use alloc::vec::Vec;

/// The most bins `Histogram::new` and `quantile_edges` accept.
pub const MAX_BINS: usize = 10_000_000;

/// Finalized histogram: per-bin counts, the `n_bins + 1` bin edges, the
/// out-of-range tallies and the NaN count.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct HistResult {
    /// In-range count per bin; `counts.len() == n_bins`.
    pub counts: Vec<u64>,
    /// Bin edges, ascending, length `n_bins + 1` (`edges[0] == lo`, last `== hi`).
    pub edges: Vec<f64>,
    /// Number of observations below `lo`.
    pub underflow: u64,
    /// Number of observations above `hi`.
    pub overflow: u64,
    /// Number of NaN observations. Above 0, every f64 view ([`HistResult::values`])
    /// is NaN (Propagate, see [`crate::nan`]); the integer counts stay.
    pub nan: u64,
}

impl HistResult {
    /// Per-bin values under the normalisation `norm`, as `numpy.histogram`.
    ///
    /// `n_in` is the in-range count (the sum of `counts`; under- and overflow
    /// are excluded). [`Norm::Count`]: `counts[i]`. [`Norm::Probability`]:
    /// `counts[i] / n_in`. [`Norm::Density`]: `counts[i] / (n_in · (edges[i+1] −
    /// edges[i]))`, each bin's own width. With `n_in = 0` the last two are NaN.
    /// Every value is NaN when [`nan`](HistResult::nan) is above 0. With fewer
    /// edges than `counts.len() + 1`, `Norm::Density` gives one value per pair of
    /// edges.
    pub fn values(&self, norm: Norm) -> Vec<f64> {
        if self.nan > 0 {
            return vec![f64::NAN; self.counts.len()];
        }
        let n_in = self.counts.iter().sum::<u64>() as f64;
        let counts = self.counts.iter().map(|&c| c as f64);
        match norm {
            Norm::Count => counts.collect(),
            Norm::Probability => counts.map(|c| c / n_in).collect(),
            Norm::Density => counts
                .zip(self.edges.windows(2))
                .map(|(c, e)| c / n_in / (e[1] - e[0]))
                .collect(),
        }
    }
}

/// Fixed-bin histogram accumulator over `n_bins` equal-width bins on `[lo, hi]`.
///
/// Convention: bins are half-open `[eᵢ, eᵢ₊₁)` except the last, `[e_{n-1}, hi]`,
/// which is closed — so `x == hi` lands in the final bin. Matches
/// `numpy.histogram(x, bins=n_bins, range=(lo, hi))` for in-range values. Values
/// `< lo` and `> hi` are tallied as under/overflow (numpy silently drops them);
/// `NaN` is counted apart, and makes [`Histogram::ecdf`] and the f64 views of
/// [`HistResult`] NaN (Propagate, see [`crate::nan`]).
///
/// Mergeable: `merge` adds per-bin counts (the accumulator monoid). `finalize`
/// returns a [`HistResult`]; [`Histogram::ecdf`] reads off the fixed-grid ECDF
/// from the same counts. The batch form, with automatic bin rules and
/// variable-width edges, is [`crate::density::histogram`].
///
/// ```
/// use commonstats::accum::Histogram;
/// use commonstats::accum::Accumulator; // brings `update` into scope
/// let mut h = Histogram::new(0.0, 2.0, 4).unwrap(); // edges 0,0.5,1,1.5,2
/// for x in [0.0, 0.5, 1.0, 1.0, 1.5, 2.0] { h.update(x); }
/// assert_eq!(h.counts(), &[1, 1, 2, 2]);   // x==hi lands in the closed last bin
/// assert_eq!(h.ecdf().last(), Some(&1.0)); // cumulative ECDF ends at 1.0
/// ```
// No `Default`: `empty()` has no bins, so `accum::from_slice` must not accept it.
#[derive(Debug, Clone)]
pub struct Histogram {
    lo: f64,
    hi: f64,
    n_bins: usize, // 0 marks the unconfigured monoid identity (empty())
    w: f64,        // bin width, (hi − lo)/n_bins
    counts: Vec<u64>,
    underflow: u64,
    overflow: u64,
    nan: u64,
}

impl Histogram {
    /// Build a histogram of `n_bins` equal-width bins spanning `[lo, hi]`.
    ///
    /// `lo`/`hi`: the (inclusive) range; both finite with `lo < hi` and `hi − lo`
    /// finite. `n_bins`: number of bins, `1 ..= MAX_BINS` (1e7 bins, 80 MB of
    /// counts). The edges `lo + i·w` must be strictly increasing and the last one
    /// before `hi` must be below `hi`, so a range only a few ulp wide needs few
    /// enough bins. Construction costs O(`n_bins`).
    ///
    /// # Errors
    /// [`StatError::DomainError`] if `lo` or `hi` is NaN or infinite, `lo >= hi`,
    /// `hi − lo` overflows, `n_bins == 0`, `n_bins > MAX_BINS`, or the edges are
    /// not strictly increasing.
    pub fn new(lo: f64, hi: f64, n_bins: usize) -> Result<Self, StatError> {
        if !lo.is_finite() || !hi.is_finite() || lo >= hi {
            return Err(StatError::DomainError("histogram: need finite lo < hi"));
        }
        if !(hi - lo).is_finite() {
            return Err(StatError::DomainError("histogram: hi - lo overflows"));
        }
        if n_bins == 0 {
            return Err(StatError::DomainError("histogram: need n_bins >= 1"));
        }
        if n_bins > MAX_BINS {
            return Err(StatError::DomainError("histogram: too many bins"));
        }
        let w = (hi - lo) / n_bins as f64;
        let h = Self {
            lo,
            hi,
            n_bins,
            w,
            counts: vec![0; n_bins],
            underflow: 0,
            overflow: 0,
            nan: 0,
        };
        let mut prev = lo;
        let mut edges = (1..n_bins).map(|i| lo + i as f64 * w).chain([hi]);
        if edges.any(|e| core::mem::replace(&mut prev, e) >= e) {
            return Err(StatError::DomainError(
                "histogram: range too narrow for distinct bin edges",
            ));
        }
        Ok(h)
    }

    /// The `n_bins + 1` bin edges, ascending (`edges[0] == lo`, last `== hi`).
    pub fn edges(&self) -> Vec<f64> {
        if self.n_bins == 0 {
            return Vec::new();
        }
        let mut e: Vec<f64> = (0..=self.n_bins)
            .map(|i| self.lo + i as f64 * self.w)
            .collect();
        e[self.n_bins] = self.hi;
        e
    }

    /// In-range per-bin counts (`len == n_bins`).
    pub fn counts(&self) -> &[u64] {
        &self.counts
    }

    /// Observations seen below `lo`.
    pub fn underflow(&self) -> u64 {
        self.underflow
    }

    /// Observations seen above `hi`.
    pub fn overflow(&self) -> u64 {
        self.overflow
    }

    /// Fixed-grid empirical CDF: the cumulative-normalized histogram. `ecdf()[i]`
    /// is the fraction of in-range observations `< edges[i+1]`; the last entry,
    /// which includes `x == hi`, is `1.0`. `len == n_bins`. Out-of-range
    /// observations are excluded.
    /// Empty in-range total, or any NaN observation → all `NaN`.
    pub fn ecdf(&self) -> Vec<f64> {
        let total: u64 = self.counts.iter().sum();
        if total == 0 || self.nan > 0 {
            return vec![f64::NAN; self.n_bins];
        }
        let total = total as f64;
        let mut acc = 0u64;
        self.counts
            .iter()
            .map(|&c| {
                acc += c;
                acc as f64 / total
            })
            .collect()
    }
}

impl Mergeable for Histogram {
    /// An unconfigured [`Histogram::empty`] on either side is absorbed.
    ///
    /// # Errors
    /// [`StatError::DomainError`] if both are configured with different `lo`,
    /// `hi` or bin count.
    fn merge(&mut self, o: &Self) -> Result<(), StatError> {
        // Absorb the configured operand when self is the empty identity —
        // mirrors `Variance::merge`'s n==0 absorb.
        if self.n_bins == 0 {
            let nan = self.nan;
            *self = o.clone();
            self.nan += nan;
            return Ok(());
        }
        // The empty identity on the right adds only the NaN it saw.
        if o.n_bins == 0 {
            self.nan += o.nan;
            return Ok(());
        }
        if (self.lo, self.hi, self.n_bins) != (o.lo, o.hi, o.n_bins) {
            return Err(StatError::DomainError(
                "merge: histograms with different edges",
            ));
        }
        for (c, &oc) in self.counts.iter_mut().zip(o.counts.iter()) {
            *c += oc;
        }
        self.underflow += o.underflow;
        self.overflow += o.overflow;
        self.nan += o.nan;
        Ok(())
    }
}

impl Accumulator for Histogram {
    type Item = f64;
    type Output = HistResult;
    /// The monoid identity: a histogram without bins. It ignores every value
    /// it is given and counts only NaN; merging a histogram with bins into it
    /// takes over those bins and does not bring the ignored values back. To
    /// count data start from [`Histogram::new`].
    fn empty() -> Self {
        Self {
            lo: 0.0,
            hi: 0.0,
            n_bins: 0,
            w: 0.0,
            counts: Vec::new(),
            underflow: 0,
            overflow: 0,
            nan: 0,
        }
    }
    fn update(&mut self, x: f64) {
        if x.is_nan() {
            self.nan += 1;
            return;
        }
        if self.n_bins == 0 {
            return; // the unconfigured identity has no bins
        }
        if x < self.lo {
            self.underflow += 1;
        } else if x > self.hi {
            self.overflow += 1;
        } else {
            // x in [lo, hi]; x == hi maps past the last edge, clamp into the
            // closed final bin (numpy.histogram's right-edge convention).
            let w = self.w;
            let mut b = (((x - self.lo) / w) as usize).min(self.n_bins - 1);
            // The division can round across an edge; settle on the edges that
            // `edges()` reports, as numpy.histogram does.
            if x < self.lo + b as f64 * w {
                b -= 1;
            } else if b + 1 < self.n_bins && x >= self.lo + (b + 1) as f64 * w {
                b += 1;
            }
            self.counts[b] += 1;
        }
    }
    fn finalize(&self) -> HistResult {
        HistResult {
            counts: self.counts.clone(),
            edges: self.edges(),
            underflow: self.underflow,
            overflow: self.overflow,
            nan: self.nan,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_rejects_bad_args() {
        assert!(Histogram::new(1.0, 1.0, 4).is_err());
        assert!(Histogram::new(2.0, 1.0, 4).is_err());
        assert!(Histogram::new(0.0, 1.0, 0).is_err());
        assert!(Histogram::new(0.0, 1.0, usize::MAX).is_err());
    }

    #[test]
    fn histogram_bin_limit() {
        assert!(Histogram::new(0.0, 1.0, MAX_BINS).is_ok());
        assert!(Histogram::new(0.0, 1.0, MAX_BINS + 1).is_err());
        assert!(Histogram::new(0.0, 1.0, 1 << 31).is_err());
    }

    #[test]
    fn density_values_without_edges() {
        let mut h = Histogram::new(0.0, 1.0, 2).unwrap();
        h.update(0.3);
        let mut r = h.finalize();
        assert_eq!(r.values(Norm::Density), [2.0, 0.0]);
        r.edges.clear();
        assert!(r.values(Norm::Density).is_empty());
    }

    #[test]
    fn histogram_range_checked() {
        assert!(Histogram::new(-f64::MAX, f64::MAX, 10).is_err());
        assert!(Histogram::new(0.0, f64::INFINITY, 2).is_err());
    }

    #[test]
    fn histogram_edges_strictly_increasing() {
        for (lo, hi) in [(0.0, 4.0 * 5e-324), (1.0, 1.0 + 4.0 * f64::EPSILON)] {
            let e = Histogram::new(lo, hi, 4).unwrap().edges();
            assert!(e.windows(2).all(|w| w[0] < w[1]));
            assert_eq!(*e.last().unwrap(), hi);
        }
        assert!(Histogram::new(1.0, 1.0 + f64::EPSILON, 4).is_err());
    }

    #[test]
    fn histogram_identity() {
        let mut h = Histogram::empty();
        h.update(0.0);
        assert!(h.finalize().counts.is_empty());
        let mut h = Histogram::empty();
        h.update(1.0);
        h.update(-1.0);
        let r = h.finalize();
        assert!(r.edges.is_empty() && r.counts.is_empty());
    }

    // Edges [0,0.5,1,1.5,2]. In-range binning matches
    // numpy.histogram([0,0.5,1,1,1.5,2], bins=4, range=(0,2)) == [1,1,2,2];
    // x==hi (2.0) falls in the closed last bin; -1 and 3 are out of range.
    #[test]
    fn matches_numpy_histogram() {
        let mut h = Histogram::new(0.0, 2.0, 4).unwrap();
        for x in [-1.0, 0.0, 0.5, 1.0, 1.0, 1.5, 2.0, 3.0] {
            h.update(x);
        }
        assert_eq!(h.counts(), &[1, 1, 2, 2]);
        assert_eq!(h.underflow(), 1);
        assert_eq!(h.overflow(), 1);
        let r = h.finalize();
        assert_eq!(r.edges, vec![0.0, 0.5, 1.0, 1.5, 2.0]);
        assert_eq!(r.counts, vec![1, 1, 2, 2]);
    }

    #[test]
    fn nan_is_counted_apart() {
        let mut h = Histogram::new(0.0, 1.0, 2).unwrap();
        h.update(f64::NAN);
        h.update(0.5);
        assert_eq!(h.counts(), &[0, 1]);
        assert_eq!(h.underflow() + h.overflow(), 0);
        assert_eq!(h.finalize().nan, 1);
    }

    // ECDF = cumsum(counts)/total over the in-range grid; last entry is 1.0.
    #[test]
    fn ecdf_is_cumulative_normalized() {
        let mut h = Histogram::new(0.0, 2.0, 4).unwrap();
        for x in [0.0, 0.5, 1.0, 1.0, 1.5, 2.0] {
            h.update(x); // counts [1,1,2,2], total 6
        }
        let e = h.ecdf();
        assert!((e[0] - 1.0 / 6.0).abs() < 1e-15);
        assert!((e[1] - 2.0 / 6.0).abs() < 1e-15);
        assert!((e[2] - 4.0 / 6.0).abs() < 1e-15);
        assert!((e[3] - 1.0).abs() < 1e-15);
    }

    #[test]
    fn ecdf_empty_is_nan() {
        let h = Histogram::new(0.0, 1.0, 3).unwrap();
        assert!(h.ecdf().iter().all(|x| x.is_nan()));
    }

    #[test]
    fn merge_adds_counts() {
        let mk = |xs: &[f64]| {
            let mut h = Histogram::new(0.0, 2.0, 4).unwrap();
            for &x in xs {
                h.update(x);
            }
            h
        };
        let whole = mk(&[0.0, 0.5, 1.0, 1.0, 1.5, 2.0, -1.0, 3.0]);
        let mut a = mk(&[0.0, 0.5, 1.0, -1.0]);
        let b = mk(&[1.0, 1.5, 2.0, 3.0]);
        a.merge(&b).unwrap();
        assert_eq!(a.counts(), whole.counts());
        assert_eq!(a.underflow(), whole.underflow());
        assert_eq!(a.overflow(), whole.overflow());
    }

    #[test]
    fn merge_mismatch_is_error() {
        let mut a = Histogram::new(0.0, 1.0, 4).unwrap();
        a.update(0.5);
        let before = a.clone().finalize();
        let mut b = Histogram::new(0.0, 2.0, 4).unwrap();
        b.update(1.5);
        assert!(matches!(a.merge(&b), Err(StatError::DomainError(_))));
        assert_eq!(a.clone().finalize().counts, before.counts);
        assert!(a.merge(&Histogram::new(0.0, 1.0, 2).unwrap()).is_err());
        assert!(a.merge(&Histogram::empty()).is_ok());
    }

    #[test]
    fn empty_merge_is_identity() {
        let mut acc = Histogram::empty();
        let mut h = Histogram::new(0.0, 1.0, 2).unwrap();
        h.update(0.25);
        h.update(0.75);
        acc.merge(&h).unwrap();
        assert_eq!(acc.counts(), h.counts());
    }
}
