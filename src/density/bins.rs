//! Histograms with a bin rule, a width or given edges ([`histogram`]).
use crate::accum::simple::MinMax;
use crate::accum::{Accumulator, HistResult, Histogram, from_slice};
use crate::descriptive;
use crate::error::StatError;
use crate::math;
use alloc::borrow::Cow;
use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::PI;

/// Bin specification for [`histogram`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Bins {
    /// Exactly `k` equal-width bins; must be ≥ 1.
    Fixed(usize),
    /// Bins of fixed width `w`; must be > 0 and finite. The first edge is the
    /// minimum and the last is the first edge at or past the maximum, so the
    /// last bin can extend beyond the data. A `w` wider than the data gives
    /// 1 bin.
    Width(f64),
    /// Explicit bin edges (length ≥ 2, strictly increasing), for bins of unequal
    /// width such as those of [`quantile_edges`](crate::accum::quantile_edges).
    Edges(Vec<f64>),
    /// Automatic rule-based bin count.
    Rule(Rule),
}

/// `Bins::Rule` with the default rule.
impl Default for Bins {
    fn default() -> Bins {
        Bins::Rule(Rule::default())
    }
}

/// Automatic bin-count rule for [`histogram`].
///
/// The formulas are those of `numpy.histogram_bin_edges` with the same rule
/// name, and so are the bin counts, except in two cases. Where the formula is a
/// whole number (Sturges with n a power of two, Sqrt with n a square) NumPy
/// returns one bin more on some samples. For values so large or small that their
/// squares leave f64, NumPy's Scott count does not follow the formula.
/// n = non-NaN observation count; sd = population std dev (ddof=0);
/// IQR = type-7 interquartile range.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Rule {
    /// Sturges (1926): k = ⌈log₂ n⌉ + 1. Good for near-Normal, small n.
    #[default]
    Sturges,
    /// Scott (1979): w = (24√π/n)^(1/3)·sd ≈ 3.49·sd·n^(−1/3), k = ⌈range/w⌉;
    /// 1 bin when sd = 0 (possible with min ≠ max when the sd underflows).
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Norm {
    /// Raw counts (integers stored as f64).
    #[default]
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
///   `underflow` and `overflow`; every other path puts all non-NaN values in
///   the bins.
/// - NaN is counted in the result's `nan` (its f64 views are then NaN, see
///   [`HistResult`]); the `Fixed`/`Width`/`Rule` paths take their range and
///   rule statistics from the non-NaN values.
///
/// Matches `numpy.histogram(xs, bins=<k, rule or edges>)` counts and edges,
/// except in the cases given at [`Rule`].
///
/// # Parameters
/// - `xs`: input data.
/// - `bins`: binning strategy.
///
/// # Errors
/// - `EmptyInput` — `xs` is empty.
/// - `DomainError` — min == max (single-point cloud, can't form bins), except on
///   the `Edges` path.
/// - `NonFinite` — every value is NaN, or `xs` holds ±∞ (no range), except on
///   the `Edges` path.
/// - `DomainError` — `Fixed(0)`.
/// - `TooLarge` — the bin count passes `MAX_BINS` (1e7; e.g. `Fixed(1 << 31)`, a
///   tiny `Width`, or a rule whose bin width is vanishingly small).
/// - `DomainError` — the range is too narrow for distinct bin edges (see
///   `Histogram::new`).
/// - `DomainError` — `Width(w)` where w ≤ 0 or not finite.
/// - `DomainError` — `hi − lo` of finite `xs` is past `f64::MAX`, except on the
///   `Edges` path.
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
    if xs.is_empty() {
        return Err(StatError::EmptyInput);
    }
    // Edges are used as given and need no data range.
    if let Bins::Edges(ref edges) = bins {
        return histogram_edges(xs, edges);
    }

    let finite: Cow<[f64]> = if xs.iter().any(|x| x.is_nan()) {
        xs.iter().copied().filter(|x| !x.is_nan()).collect()
    } else {
        xs.into()
    };
    if finite.is_empty() {
        return Err(StatError::NonFinite(
            "histogram: every value is NaN, no range for the bins",
        ));
    }

    let range = from_slice::<MinMax>(&finite).finalize();
    let (lo, hi) = range.ok_or(StatError::EmptyInput)?;

    if lo == hi {
        return Err(StatError::DomainError(
            "min == max: cannot form histogram bins",
        ));
    }

    // ±∞ in the data or a span past f64::MAX leaves no finite bin width.
    if lo.is_infinite() || hi.is_infinite() {
        return Err(StatError::NonFinite("histogram: data range is not finite"));
    }
    if !(hi - lo).is_finite() {
        return Err(StatError::DomainError(
            "histogram: data range is not finite",
        ));
    }

    let (n_bins, top) = match bins {
        Bins::Edges(edges) => return histogram_edges(xs, &edges),
        Bins::Fixed(0) => {
            return Err(StatError::DomainError("Fixed(0): bin count must be ≥ 1"));
        }
        Bins::Fixed(k) => (k, hi),
        Bins::Width(w) => {
            if !w.is_finite() || w <= 0.0 {
                return Err(StatError::DomainError("Width must be finite and > 0"));
            }
            let k = bins_of_width(hi - lo, w);
            // `.max(hi)` keeps the maximum inside the bins when `lo + k·w`
            // rounds just below it.
            (k, (lo + k as f64 * w).max(hi))
        }
        Bins::Rule(rule) => (rule_bin_count(&finite, rule, hi - lo)?, hi),
    };
    if top == f64::INFINITY {
        return Err(StatError::DomainError("histogram: Width bins overflow f64"));
    }
    let mut hist = Histogram::new(lo, top, n_bins)?;
    for &x in xs {
        hist.update(x);
    }
    Ok(hist.finalize())
}

/// ⌈range/w⌉, at least 1: the ratio underflows to 0 when `w` is far wider than
/// the range or beyond f64.
fn bins_of_width(range: f64, w: f64) -> usize {
    (math::ceil(range / w) as usize).max(1)
}

fn rule_bin_count(finite: &[f64], rule: Rule, range: f64) -> Result<usize, StatError> {
    let n_f = finite.len() as f64;
    match rule {
        Rule::Sturges => {
            // k = ⌈log₂ n⌉ + 1
            Ok(math::ceil(math::log2(n_f)) as usize + 1)
        }
        Rule::Scott => {
            // w = (24√π/n)^(1/3) * sd, k = ⌈range/w⌉
            // A zero width gives 1 bin, as numpy does.
            let sd = descriptive::sd(finite, descriptive::Ddof::Population)?;
            if sd == 0.0 {
                return Ok(1);
            }
            let w = math::pow(24.0 * math::sqrt(PI) / n_f, 1.0 / 3.0) * sd;
            Ok(bins_of_width(range, w))
        }
        Rule::FreedmanDiaconis => {
            // w = 2 * IQR * n^(-1/3); a zero width gives 1 bin, as numpy does.
            let q1 = descriptive::quantile(finite, 0.25)?;
            let q3 = descriptive::quantile(finite, 0.75)?;
            let iqr = q3 - q1;
            if iqr == 0.0 {
                return Ok(1);
            }
            // 2 * n^(-1/3) first, so that no intermediate overflows.
            let w = iqr * (2.0 * math::pow(n_f, -1.0 / 3.0));
            Ok(bins_of_width(range, w))
        }
        Rule::Rice => {
            // k = ⌈2 * n^(1/3)⌉. `libm::cbrt` on every build: it returns the
            // exact root of a perfect cube, which `f64::cbrt` need not.
            Ok(math::ceil(2.0 * libm::cbrt(n_f)) as usize)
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
/// Values outside the edges are tallied as under- and overflow, NaN apart.
fn histogram_edges(xs: &[f64], edges: &[f64]) -> Result<HistResult, StatError> {
    if edges.len() < 2 {
        return Err(StatError::DomainError(
            "Edges must have at least 2 elements",
        ));
    }
    for w in edges.windows(2) {
        if w[0].is_nan() || w[1].is_nan() || w[0] >= w[1] {
            return Err(StatError::DomainError("Edges must be strictly increasing"));
        }
    }

    let n_bins = edges.len() - 1;
    let mut counts = vec![0u64; n_bins];
    let last_edge = *edges.last().unwrap();
    let (mut underflow, mut overflow, mut nan) = (0u64, 0u64, 0u64);

    for &x in xs {
        if x.is_nan() {
            nan += 1;
            continue;
        }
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
        nan,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::StatError;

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
    fn hist_wide_bins_give_one_bin() {
        let h = histogram(&[0.0, 1e-300], Bins::Width(1e300)).unwrap();
        assert_eq!((h.edges, h.counts), (vec![0.0, 1e300], vec![2]));
        // n = 2: the Scott width is 1.39 ranges, here past f64::MAX.
        let h = histogram(&[0.0, 1.7e308], Bins::Rule(Rule::Scott)).unwrap();
        assert_eq!(h.edges, vec![0.0, 1.7e308]);
    }

    #[test]
    fn hist_rule_counts_do_not_depend_on_the_scale() {
        let bins = |rule: Rule, s: f64| {
            let xs = [0.0, 0.0, 0.0, 4.0, 5.0, 5.0, 4.5, 1.0].map(|x| x * s);
            histogram(&xs, Bins::Rule(rule)).unwrap().counts.len()
        };
        for rule in [Rule::Scott, Rule::FreedmanDiaconis] {
            for e in [-1040, -600, 600, 1021] {
                let s = libm::scalbn(1.0, e);
                assert_eq!(bins(rule, s), bins(rule, 1.0), "{rule:?} 2^{e}");
            }
        }
    }

    #[test]
    fn hist_bin_count_too_large() {
        assert!(matches!(
            histogram(&[0.0, 1.0], Bins::Width(1e-300)).unwrap_err(),
            StatError::TooLarge(_)
        ));
        assert!(matches!(
            histogram(&[0.0, 1.0], Bins::Fixed(usize::MAX)).unwrap_err(),
            StatError::TooLarge(_)
        ));
        let xs = &[0.0, 1.0, 1.0, 1.0 + 2.2e-16, 1.0, 1e300];
        assert!(matches!(
            histogram(xs, Bins::Rule(Rule::FreedmanDiaconis)).unwrap_err(),
            StatError::TooLarge(_)
        ));
    }

    #[test]
    fn hist_non_finite_range() {
        let inf = [
            &[0.0, 1.0, f64::INFINITY][..],
            &[f64::NEG_INFINITY, 0.0, 1.0],
            &[f64::NAN, f64::NAN],
        ];
        for xs in inf.into_iter().chain([&[-1.7e308, 1.7e308][..]]) {
            for bins in [
                Bins::Fixed(2),
                Bins::Width(1.0),
                Bins::Rule(Rule::Sturges),
                Bins::Rule(Rule::Scott),
            ] {
                let e = histogram(xs, bins).unwrap_err();
                match xs.iter().all(|x| x.is_finite()) {
                    true => assert!(matches!(e, StatError::DomainError(_))),
                    false => assert!(matches!(e, StatError::NonFinite(_))),
                }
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
    fn bin_limit_and_nan_edges() {
        assert!(
            histogram(
                &[0.0, 1e-300, 2e-300, 3e-300, 1e12],
                Bins::Rule(Rule::FreedmanDiaconis)
            )
            .is_err()
        );
        assert!(histogram(&[0.0, 1.0], Bins::Fixed(1 << 31)).is_err());
        assert!(histogram(&[1.0; 3], Bins::Edges(vec![0.0, f64::NAN, 1.0])).is_err());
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

    // 27 = 3³ and 216 = 6³: one bin more if the cube root rounds up.
    #[test]
    fn rice_bins_at_a_perfect_cube() {
        for (n, bins) in [(27, 6), (216, 12)] {
            let xs: Vec<f64> = (0..n).map(f64::from).collect();
            let h = histogram(&xs, Bins::Rule(Rule::Rice)).unwrap();
            assert_eq!(h.counts.len(), bins);
        }
    }

    // Expected values from one width (top − lo)/k on the uniform paths and from
    // each bin's own width on `Edges`.
    #[test]
    fn values_match_the_bin_widths() {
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
