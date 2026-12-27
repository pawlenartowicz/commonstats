//! Mergeable distribution accumulators over per-draw scalar statistics: the
//! p-value counter ([`NullDist`]) and the percentile-CI store ([`BootDist`]).
//! Both are `Accumulator<Item = f64>`, both monoidal with no downdate.
use crate::Sidedness;
use crate::accum::{Accumulator, Mergeable, quantile_sorted};
use crate::error::StatError;
use crate::htest::Ci;
use crate::htest::ci::check_level;
use crate::resample::tie::TieScale;
use alloc::vec::Vec;

/// Monte-Carlo permutation p-value accumulator.
///
/// Folds in per-draw statistic values and counts those as-or-more-extreme than
/// the observed statistic (per [`Sidedness`]). Convention: the **add-one**
/// estimator `p = (#extreme + 1) / (B + 1)` — never returns 0, so the smallest
/// p is `1/(B + 1)`. It is a valid Monte-Carlo permutation p
/// (`P(p ≤ α) ≤ α`), slightly conservative rather than unbiased (Davison &
/// Hinkley 1997; Phipson & Smyth 2010). The observed statistic is the same injected `statistic` evaluated on
/// the identity (unpermuted) index, computed once by the caller before the
/// loop.
///
/// Ties: a draw that ties the observed statistic counts. With a bound on the
/// rounding of the statistic ([`NullDist::with_error`]), a tie is a draw within
/// twice that bound. Without one the width of a tie is read from the spread of
/// the draws and can take distinct values for ties (see [`crate::resample`]).
/// Every draw is kept: 8 bytes each, and `O(B log B)` for `finalize`.
///
/// NaN: a NaN draw counts as at least as extreme as the observed statistic and
/// is counted apart ([`NullDist::nan_count`]); a NaN observed statistic gives
/// p = NaN (see [`crate::nan`]).
///
/// `finalize()` returns the p-value; an empty accumulator (`B = 0`) yields
/// `1/1 = 1.0`. [`NullDist::empty`] with draws folded in has no observed
/// statistic to compare them with and yields NaN.
// No `Default`: `empty()` has no observed statistic, so `accum::from_slice` must not accept it.
#[derive(Debug, Clone)]
pub struct NullDist {
    observed: f64,
    side: Sidedness,
    err: Option<f64>,
    set: bool, // false only for the unconfigured monoid identity (empty())
    draws: Vec<f64>,
}

impl NullDist {
    /// Build a p-value accumulator for `observed` (the statistic on the
    /// unpermuted data) against the alternative `side`.
    pub fn new(observed: f64, side: Sidedness) -> Self {
        Self {
            observed,
            side,
            err: None,
            set: true,
            draws: Vec::new(),
        }
    }

    /// Take `err` as the bound on how far rounding can move the observed
    /// statistic and each draw. 0 for a statistic that is exact, such as a
    /// count.
    ///
    /// # Errors
    /// [`StatError::DomainError`] for a negative or NaN `err`.
    ///
    /// ```
    /// use commonstats::Sidedness;
    /// use commonstats::accum::Accumulator;
    /// use commonstats::resample::NullDist;
    /// let mut null = NullDist::new(0.1 + 0.2, Sidedness::Greater).with_error(1e-15).unwrap();
    /// // 0.3 is an ulp below 0.1 + 0.2 and ties it; 0.3 − 1e-9 does not.
    /// for t in [0.3, 0.3 - 1e-9, 0.0] {
    ///     null.update(t);
    /// }
    /// assert_eq!(null.finalize(), 0.5);
    /// ```
    pub fn with_error(self, err: f64) -> Result<Self, StatError> {
        if err.is_nan() || err < 0.0 {
            return Err(StatError::DomainError(
                "NullDist: the rounding error must be 0 or more, not NaN",
            ));
        }
        Ok(Self {
            err: Some(err),
            ..self
        })
    }

    /// Number of NaN draws folded in (each counted as extreme).
    pub fn nan_count(&self) -> u64 {
        self.draws.iter().filter(|x| x.is_nan()).count() as u64
    }
}

impl Mergeable for NullDist {
    /// An unconfigured [`NullDist::empty`] on either side is absorbed.
    ///
    /// # Errors
    /// [`StatError::DomainError`] if both are configured with a different
    /// `observed` value (compared bitwise, so NaN matches NaN), `side` or
    /// rounding error.
    fn merge(&mut self, o: &Self) -> Result<(), StatError> {
        if !self.set {
            self.observed = o.observed;
            self.side = o.side;
            self.err = o.err;
            self.set = o.set;
        } else if o.set
            && (self.observed.to_bits() != o.observed.to_bits()
                || self.side != o.side
                || self.err != o.err)
        {
            return Err(StatError::DomainError(
                "merge: null distributions with different observed value, side or rounding error",
            ));
        }
        self.draws.extend_from_slice(&o.draws);
        Ok(())
    }
}

impl Accumulator for NullDist {
    type Item = f64;
    type Output = f64;
    /// The monoid identity. Carries no test configuration; the real constructor
    /// is [`NullDist::new`]. `merge` adopts the configured operand's `observed`/
    /// `side`, so `empty().merge(&configured)` is the configured accumulator.
    fn empty() -> Self {
        Self {
            observed: f64::NAN,
            side: Sidedness::TwoSided,
            err: None,
            set: false,
            draws: Vec::new(),
        }
    }
    fn update(&mut self, x: f64) {
        self.draws.push(x);
    }
    fn finalize(&self) -> f64 {
        // NaN too while unconfigured (`observed` is NaN then), except over no draws.
        if !self.set && self.draws.is_empty() {
            return 1.0;
        }
        if self.observed.is_nan() {
            return f64::NAN;
        }
        let orient = |x: f64| self.side.orient(x);
        let t0 = orient(self.observed);
        let cut = match self.err {
            Some(e) if t0.is_finite() => t0 - 2.0 * e,
            Some(_) => t0,
            None => {
                let mut all: Vec<f64> = self.draws.iter().map(|&x| orient(x)).collect();
                all.push(t0);
                // Sorted, so the p does not depend on how the draws were merged.
                all.sort_unstable_by(f64::total_cmp);
                TieScale::new(all).cut(t0)
            }
        };
        // A NaN draw is not below `cut` and counts.
        let b = self.draws.len();
        let below = self.draws.iter().filter(|&&x| orient(x) < cut).count();
        ((b - below) as f64 + 1.0) / (b as f64 + 1.0)
    }
}

/// Percentile-bootstrap CI accumulator.
///
/// Holds every per-draw statistic (`O(B)` scalars, not `O(B·n)` data copies):
/// `merge` concatenates, `finalize` sorts and reads off the exact percentiles.
///
/// Convention: percentile-bootstrap CI at confidence `level` (e.g. `0.95` →
/// the 2.5th/97.5th percentiles). Percentiles use linear interpolation between
/// order statistics. Matches `numpy.percentile(..., method="linear")` (its
/// default; Hyndman–Fan type 7).
///
/// `finalize()` returns a [`Ci`]; an empty accumulator, or one holding a NaN
/// draw, yields NaN bounds (Propagate, see [`crate::nan`]), and so does
/// [`BootDist::empty`] with draws folded in, which has no level.
// No `Default`: `empty()` has no level, so `accum::from_slice` must not accept it.
#[derive(Debug, Clone)]
pub struct BootDist {
    stats: Vec<f64>,
    level: f64, // NaN marks the unconfigured monoid identity (empty())
}

impl BootDist {
    /// Build a bootstrap-CI accumulator at confidence `level` (in `(0, 1)`, e.g.
    /// `0.95`).
    ///
    /// # Errors
    /// [`StatError::ProbabilityOutOfRange`] if `level` ∉ (0, 1).
    pub fn new(level: f64) -> Result<Self, StatError> {
        check_level(level)?;
        Ok(Self {
            stats: Vec::new(),
            level,
        })
    }
}

impl Mergeable for BootDist {
    /// An unconfigured [`BootDist::empty`] on either side is absorbed.
    ///
    /// # Errors
    /// [`StatError::DomainError`] if both are configured with different `level`.
    fn merge(&mut self, o: &Self) -> Result<(), StatError> {
        if self.level.is_nan() {
            self.level = o.level;
        } else if !o.level.is_nan() && self.level != o.level {
            return Err(StatError::DomainError(
                "merge: bootstrap distributions with different levels",
            ));
        }
        // `finalize` sorts, so the merge order does not matter.
        self.stats.extend_from_slice(&o.stats);
        Ok(())
    }
}

impl Accumulator for BootDist {
    type Item = f64;
    type Output = Ci;
    /// The monoid identity (empty store, unconfigured level). Real constructor is
    /// [`BootDist::new`]; `merge` adopts the configured operand's `level`.
    fn empty() -> Self {
        Self {
            stats: Vec::new(),
            level: f64::NAN,
        }
    }
    fn update(&mut self, x: f64) {
        self.stats.push(x);
    }
    fn finalize(&self) -> Ci {
        if self.level.is_nan() || self.stats.iter().any(|x| x.is_nan()) {
            return Ci {
                lower: f64::NAN,
                upper: f64::NAN,
                level: self.level,
            };
        }
        let mut sorted = self.stats.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let alpha = 1.0 - self.level;
        Ci {
            lower: quantile_sorted(&sorted, alpha / 2.0),
            upper: quantile_sorted(&sorted, 1.0 - alpha / 2.0),
            level: self.level,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(side: Sidedness, observed: f64, xs: &[f64]) -> f64 {
        let mut d = NullDist::new(observed, side);
        for &x in xs {
            d.update(x);
        }
        d.finalize()
    }

    // Add-one convention, all three sidednesses, hand-counted.
    #[test]
    fn nulldist_add_one_convention() {
        let xs = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]; // B = 6
        // observed = 2.0
        // Greater: {2,3} extreme → (2+1)/7
        assert!((feed(Sidedness::Greater, 2.0, &xs) - 3.0 / 7.0).abs() < 1e-15);
        // Less: {-2,-1,0,1,2} extreme → (5+1)/7
        assert!((feed(Sidedness::Less, 2.0, &xs) - 6.0 / 7.0).abs() < 1e-15);
        // TwoSided |x|>=2: {-2,2,3} extreme → (3+1)/7
        assert!((feed(Sidedness::TwoSided, 2.0, &xs) - 4.0 / 7.0).abs() < 1e-15);
        // No draw as extreme: p = 1/(B+1), never 0.
        assert!((feed(Sidedness::Greater, 100.0, &[1.0, 2.0, 3.0]) - 0.25).abs() < 1e-15);
    }

    // Exact two-sided permutation p by full enumeration of a tiny two-sample
    // mean-difference test, fed value-by-value into NullDist. Groups A={1,2},
    // B={3,4}: the 6 partitions of {1,2,3,4} into two pairs give mean differences
    // (meanA - meanB): {-2,-1,-1,1,1,2}. Observed = -2. |x|>=2 → {-2,2} extreme.
    // Add-one p = (2+1)/(6+1) = 3/7.
    #[test]
    fn nulldist_matches_full_enumeration() {
        let diffs = [-2.0, -1.0, -1.0, 1.0, 1.0, 2.0];
        assert!((feed(Sidedness::TwoSided, -2.0, &diffs) - 3.0 / 7.0).abs() < 1e-15);
    }

    // Ties up to rounding count, in any unit, and merging in another order
    // gives the same p.
    #[test]
    fn nulldist_counts_rounded_ties() {
        for s in [1e-13, 1.0, 1e9] {
            let t = (0.1 + 0.2) * s;
            let xs = [0.3 * s, -0.3 * s, 0.2999 * s, 0.1 * s, -0.2 * s];
            assert_eq!(feed(Sidedness::Greater, t, &xs), 2.0 / 6.0, "{s}");
            assert_eq!(feed(Sidedness::TwoSided, t, &xs), 3.0 / 6.0, "{s}");
            assert_eq!(feed(Sidedness::Less, -t, &xs), 2.0 / 6.0, "{s}");
            let rev: Vec<f64> = xs.iter().rev().copied().collect();
            assert_eq!(feed(Sidedness::Greater, t, &rev), 2.0 / 6.0, "{s}");
        }
    }

    // With an error, a draw within twice of it ties and the spread of the draws
    // plays no part; a bad error is refused, and so is a merge of two errors.
    #[test]
    fn nulldist_with_an_error() {
        let with = |e| NullDist::new(1.0, Sidedness::Greater).with_error(e);
        let mut d = with(1e-9).unwrap();
        for x in [1.0 - 1.9e-9, 1.0 - 2.1e-9, 0.0, 1e9] {
            d.update(x);
        }
        assert_eq!(d.finalize(), 3.0 / 5.0);
        for bad in [-1.0, f64::NAN] {
            assert!(matches!(with(bad), Err(StatError::DomainError(_))));
        }
        let plain = NullDist::new(1.0, Sidedness::Greater);
        for other in [with(1e-8).unwrap(), plain] {
            assert!(matches!(d.merge(&other), Err(StatError::DomainError(_))));
        }
        let mut all = NullDist::empty();
        all.merge(&d).unwrap();
        assert_eq!(all.finalize(), 3.0 / 5.0);
        let mut inf = NullDist::new(f64::INFINITY, Sidedness::Greater)
            .with_error(1.0)
            .unwrap();
        inf.update(1e300);
        assert_eq!(inf.finalize(), 0.5);
    }

    // A NaN observed gives p = NaN; a NaN draw counts as extreme.
    #[test]
    fn nulldist_nan() {
        assert!(feed(Sidedness::Greater, f64::NAN, &[0.0, 1.0, 2.0]).is_nan());
        assert_eq!(feed(Sidedness::Greater, 1.0, &[f64::NAN; 9]), 1.0);
        assert_eq!(feed(Sidedness::Less, 0.0, &[f64::NAN, 1.0, 2.0]), 0.5);
    }

    #[test]
    fn bootdist_rejects_a_level_outside_0_1() {
        for level in [95.0, -0.5, 0.0, 1.0, f64::NAN] {
            assert!(BootDist::new(level).is_err(), "level {level}");
        }
    }

    // Draws without a test or a level to read them against have no p and no CI.
    #[test]
    fn unconfigured_with_draws_is_nan() {
        let mut null = NullDist::empty();
        for x in [3.0, 1.0, 2.0] {
            null.update(x);
        }
        let p = null.finalize();
        assert!(p.is_nan(), "{p}");
        for xs in [&[3.0, 1.0, 2.0][..], &[2.0]] {
            let mut boot = BootDist::empty();
            for &x in xs {
                boot.update(x);
            }
            let ci = boot.finalize();
            assert!(ci.lower.is_nan() && ci.upper.is_nan(), "{ci:?}");
        }
        assert_eq!(NullDist::empty().finalize(), 1.0);
    }

    #[test]
    fn nulldist_merge_equals_single() {
        let xs = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0];
        let whole = feed(Sidedness::Greater, 1.5, &xs);
        let mut a = NullDist::new(1.5, Sidedness::Greater);
        for &x in &xs[..3] {
            a.update(x);
        }
        let mut b = NullDist::new(1.5, Sidedness::Greater);
        for &x in &xs[3..] {
            b.update(x);
        }
        a.merge(&b).unwrap();
        assert!((a.finalize() - whole).abs() < 1e-15);
    }

    #[test]
    fn merge_mismatch_is_error() {
        assert!(
            BootDist::new(0.9)
                .unwrap()
                .merge(&BootDist::new(0.95).unwrap())
                .is_err()
        );
        assert!(
            BootDist::empty()
                .merge(&BootDist::new(0.95).unwrap())
                .is_ok()
        );
        let g = |o| NullDist::new(o, Sidedness::Greater);
        assert!(g(1.0).merge(&g(2.0)).is_err());
        assert!(g(1.0).merge(&NullDist::new(1.0, Sidedness::Less)).is_err());
        assert!(g(f64::NAN).merge(&g(f64::NAN)).is_ok());
        assert!(g(1.0).merge(&NullDist::empty()).is_ok());
    }

    #[test]
    fn nulldist_empty_merge_is_identity() {
        let mut acc = NullDist::empty();
        let mut configured = NullDist::new(1.0, Sidedness::Greater);
        for x in [0.0, 1.0, 2.0] {
            configured.update(x);
        }
        acc.merge(&configured).unwrap();
        assert!((acc.finalize() - configured.finalize()).abs() < 1e-15);
        // Draws after the merge are counted against the adopted `observed` and
        // `side`: 3 is extreme, −3 is not (it would be under `TwoSided`).
        for x in [3.0, -3.0] {
            acc.update(x);
            configured.update(x);
        }
        assert!((acc.finalize() - configured.finalize()).abs() < 1e-15);
        assert!((acc.finalize() - 4.0 / 6.0).abs() < 1e-15);
    }

    // numpy.percentile(arange(101), [2.5, 97.5]) == [2.5, 97.5] exactly: pos =
    // 0.025*100 = 2.5 interpolates 2↔3 → 2.5; symmetric at the top.
    #[test]
    fn bootdist_matches_numpy_percentile_clean() {
        let mut d = BootDist::new(0.95).unwrap();
        for i in 0..=100 {
            d.update(i as f64);
        }
        let ci = d.finalize();
        assert!((ci.lower - 2.5).abs() < 1e-12, "lower {}", ci.lower);
        assert!((ci.upper - 97.5).abs() < 1e-12, "upper {}", ci.upper);
        assert_eq!(ci.level, 0.95);
    }

    // Hand-computed linear interpolation on a small unsorted set.
    // sorted = [1,2,4,8,16], m=5. 90% CI → alpha=0.10, q_lo=0.05, q_hi=0.95.
    // lo: pos=0.05*4=0.2 → 1 + (2-1)*0.2 = 1.2. hi: pos=0.95*4=3.8 → 8 + (16-8)*0.8 = 14.4.
    #[test]
    fn bootdist_linear_interpolation_small() {
        let mut d = BootDist::new(0.90).unwrap();
        for &x in &[8.0, 1.0, 16.0, 2.0, 4.0] {
            d.update(x);
        }
        let ci = d.finalize();
        assert!((ci.lower - 1.2).abs() < 1e-12, "lower {}", ci.lower);
        assert!((ci.upper - 14.4).abs() < 1e-12, "upper {}", ci.upper);
    }

    #[test]
    fn bootdist_merge_concatenates() {
        let mut whole = BootDist::new(0.95).unwrap();
        for i in 0..=100 {
            whole.update(i as f64);
        }
        let mut a = BootDist::new(0.95).unwrap();
        for i in 0..=50 {
            a.update(i as f64);
        }
        let mut b = BootDist::new(0.95).unwrap();
        for i in 51..=100 {
            b.update(i as f64);
        }
        a.merge(&b).unwrap();
        let (ca, cw) = (a.finalize(), whole.finalize());
        assert!((ca.lower - cw.lower).abs() < 1e-12);
        assert!((ca.upper - cw.upper).abs() < 1e-12);
    }
}
