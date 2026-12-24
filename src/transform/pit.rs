//! Quantile mapping through two distributions. Requires the `dist` feature.

use crate::dist::ContinuousCdf;
use crate::error::StatError;

/// Quantile mapping: transport `x` from one distribution's scale to another's.
///
/// **Convention:** `quantile_map(x, from, to) = to.quantile(from.cdf(x))`.
/// Converts `x` to a probability under `from`, then to the corresponding
/// quantile under `to`. Useful for data-space rescaling when the source and
/// target distributions are known.
///
/// Above the median of `from` the same map is computed from the upper tail, as
/// `to.isf(from.sf(x))`, so both tails keep their digits (`cdf` rounds to 1
/// there) while the tail probability is a normal f64. Past that (about 38
/// standard deviations of a normal `from`) digits are lost, and a tail
/// probability of 0 maps to the end of `to`'s support. The upper half costs
/// one `sf` more than the lower one.
///
/// # Errors
/// - [`StatError::ProbabilityOutOfRange`] if `x` is NaN (its probability is NaN).
///
/// # Examples
/// ```
/// use commonstats::dist::continuous::Normal;
/// use commonstats::transform::quantile_map;
/// let from = Normal::new(0.0, 1.0).unwrap();
/// let to   = Normal::new(1.0, 1.0).unwrap();
/// // N(0,1) median (x=0, p=0.5) maps to N(1,1) median (x=1)
/// assert!((quantile_map(0.0, &from, &to).unwrap() - 1.0).abs() < 1e-8);
/// ```
pub fn quantile_map<D1: ContinuousCdf, D2: ContinuousCdf>(
    x: f64,
    from: &D1,
    to: &D2,
) -> Result<f64, StatError> {
    let p = from.cdf(x);
    if p <= 0.5 {
        to.quantile(p)
    } else {
        to.isf(from.sf(x))
    }
}
