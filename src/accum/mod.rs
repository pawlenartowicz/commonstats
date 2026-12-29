//! Mergeable accumulators: fold observations in, merge partial states, read a
//! result out. Observations cannot be removed again.
use crate::error::StatError;
use crate::math;
pub mod histogram;
pub mod moments;
pub mod simple;
pub mod tdigest;

pub use histogram::{HistResult, Histogram, MAX_BINS};
pub use tdigest::{TDigest, TDigestResult, quantile_edges};

/// Combine two partial states.
pub trait Mergeable {
    /// Fold `other`'s state into `self`. Chunked and streaming folds agree up to
    /// rounding ([`TDigest`]: up to its rank error).
    ///
    /// # Errors
    /// [`StatError::MergeMismatch`] if the two states are configured differently
    /// (accumulators with no configuration never fail). On `Err`, `self` is
    /// unchanged.
    fn merge(&mut self, other: &Self) -> Result<(), StatError>;
}

/// Fold observations in, read a result out. `empty` is the monoid identity.
pub trait Accumulator: Mergeable {
    /// One observation fed to [`update`](Accumulator::update).
    type Item;
    /// The value produced by [`finalize`](Accumulator::finalize).
    type Output;
    /// The identity state: merging it into another changes nothing.
    fn empty() -> Self;
    /// Fold one observation into the running state.
    fn update(&mut self, x: Self::Item);
    /// Read the current result out of the state.
    fn finalize(&self) -> Self::Output;
}

/// Fold every value of an f64 slice into any accumulator. NaN is counted
/// (Propagate, see [`crate::nan`]); for Omit call [`crate::nan::complete`] first.
///
/// The `Default` bound leaves out the accumulators that need a configuration:
/// start from [`Histogram::new`] (or use [`crate::density::histogram`]),
/// [`crate::resample::NullDist::new`] or [`crate::resample::BootDist::new`] and
/// call `update`.
pub fn from_slice<A: Accumulator<Item = f64> + Default>(xs: &[f64]) -> A {
    let mut a = A::default();
    for &x in xs {
        a.update(x);
    }
    a
}

/// Type-7 (R/NumPy default) quantile of an ascending slice by linear interpolation
/// of order statistics: position `q·(n−1)`, interpolate between the bracketing
/// values. Matches `numpy.percentile(method="linear")`. Empty slice → NaN.
pub(crate) fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    let h = (n as f64 - 1.0) * q;
    let lo = math::floor(h) as usize;
    let frac = h - lo as f64;
    // Not through `lerp`, which would turn a stored −0.0 into 0.0.
    if frac == 0.0 {
        return sorted[lo];
    }
    lerp(sorted[lo], sorted[lo + 1], frac)
}

/// `a + (b − a)·h` for `h` in `[0, 1]`. When that is not finite (the difference
/// overflows, or an end is infinite), `a` if `a == b` or `h == 0`, `b` if `h == 1`, else R's form
/// `(1 − h)·a + h·b`. The fallback runs only where the fast form is not finite.
pub(crate) fn lerp(a: f64, b: f64, h: f64) -> f64 {
    let r = a + (b - a) * h;
    if r.is_finite() {
        r
    } else if a == b || h == 0.0 {
        a
    } else if h == 1.0 {
        b
    } else {
        (1.0 - h) * a + h * b
    }
}

#[cfg(test)]
mod tests;
