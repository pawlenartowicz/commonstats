//! Blom (1958) normal scores using average ranks.

use crate::error::StatError;
use crate::special::erf_inv;
use crate::special::inverse::norm_quantile;
use crate::transform::rank::{Ties, rank};
use alloc::vec::Vec;
use core::f64::consts::SQRT_2;

/// Blom (1958) normal scores: Φ⁻¹((rᵢ − 3/8) / (n + 1/4)).
///
/// **Convention:** `rᵢ` is the average rank of the i-th observation among the
/// `n` non-NaN values (see [`rank`]);
/// `a = 3/8` (Blom only — van der Waerden `a=0` and Rankit `a=1/2` are not
/// provided). Denominator `n + 1/4 = n − 2·(3/8) + 1`. Φ⁻¹ is AS 241.
/// The probability is never rounded next to ½ or 1: scores near the median come
/// from its exact distance to ½, those of the top ranks from the upper tail mass
/// `(n + 5/8 − rᵢ) / (n + 1/4)`. So every score is within 2e-15 relative of
/// mpmath (`tests/fixtures/normal_scores_large.json`, n up to 1e6), and ranks `r`
/// and `n + 1 − r` get exact negatives.
/// One output per input: a NaN input gives NaN at its position; `±∞` rank as
/// the extremes.
///
/// **Matches** `scipy.stats.norm.ppf((rankdata(v,'average') − 3/8) / (n + 1/4))`.
///
/// # Parameters
/// - `v`: input slice; may contain NaN.
///
/// # Returns
/// Normal scores of length `v.len()`, in the order of `v`.
///
/// # Errors
/// - [`StatError::EmptyInput`] if `v` is empty.
///
/// # Examples
/// ```
/// use commonstats::transform::normal_scores;
/// let zs = normal_scores(&[1.0, 2.0, 3.0]).unwrap();
/// // Symmetric: first score is negative, last is positive
/// assert!(zs[0] < 0.0 && zs[2] > 0.0);
/// ```
pub fn normal_scores(v: &[f64]) -> Result<Vec<f64>, StatError> {
    // `rank` keeps NaN in place and gives the EmptyInput error.
    let ranks = rank(v, Ties::Average)?;
    let n = ranks.iter().filter(|r| !r.is_nan()).count() as f64;
    Ok(ranks
        .iter()
        .map(|&r| {
            // The rank from the other end; `r − mirrored` is exact.
            let mirrored = n + 1.0 - r;
            // 2p − 1. NaN takes the second branch and stays NaN.
            let d = (r - mirrored) / (n + 0.25);
            if d.abs() < 0.5 {
                return SQRT_2 * erf_inv(d);
            }
            let z = norm_quantile((r.min(mirrored) - 0.375) / (n + 0.25));
            if r > mirrored { -z } else { z }
        })
        .collect())
}
