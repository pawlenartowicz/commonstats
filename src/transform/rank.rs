//! Competitive ranking of a slice, NaN kept in place, configurable tie-breaking.

use crate::error::StatError;
use alloc::{vec, vec::Vec};

/// Tie-breaking rule for [`rank`].
///
/// Maps directly to the five `method` values of `scipy.stats.rankdata`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Ties {
    /// Mean of the tied 1-based positions (may be fractional).
    #[default]
    Average,
    /// Lowest position in the tie group.
    Min,
    /// Highest position in the tie group.
    Max,
    /// Consecutive group counter (no gaps after ties).
    Dense,
    /// Appearance order within the tie group (stable sort order).
    Ordinal,
}

/// 1-based competitive ranks of the values in `v`, with configurable tie-breaking.
///
/// **Convention:** one output per input. A NaN input gives NaN at its
/// position; the other values are ranked among the non-NaN values. `±∞` rank as
/// the smallest and largest values.
///
/// **Matches** `scipy.stats.rankdata(v, method=<ties>)` on the non-NaN values
/// of `v`, and R `rank(v, na.last = "keep")`.
///
/// # Parameters
/// - `v`: input slice; may contain NaN.
/// - `ties`: tie-breaking rule (see [`Ties`]).
///
/// # Returns
/// `Vec<f64>` of length `v.len()`, in the order of `v`. `Average` yields
/// fractional values; all others are exact integers cast to `f64`.
///
/// # Errors
/// - [`StatError::EmptyInput`] if `v` is empty.
///
/// # Examples
/// ```
/// use commonstats::transform::{rank, Ties};
/// let r = rank(&[3.0, 1.0, 2.0], Ties::Average).unwrap();
/// assert_eq!(r, vec![3.0, 1.0, 2.0]);
/// let r = rank(&[3.0, f64::NAN, 1.0], Ties::Average).unwrap();
/// assert_eq!((r[0], r[2]), (2.0, 1.0));
/// assert!(r[1].is_nan());
/// ```
pub fn rank(v: &[f64], ties: Ties) -> Result<Vec<f64>, StatError> {
    if v.is_empty() {
        return Err(StatError::EmptyInput);
    }

    // Stable argsort of the non-NaN positions by value ascending (so Ordinal
    // reflects first-appearance order within ties; −0.0 and 0.0 tie).
    let mut idx: Vec<usize> = (0..v.len()).filter(|&i| !v[i].is_nan()).collect();
    idx.sort_by(|&a, &b| {
        v[a].partial_cmp(&v[b])
            .expect("NaN positions were filtered out")
    });
    let n = idx.len();

    let mut out = vec![f64::NAN; v.len()];

    let mut i = 0usize;
    let mut group_counter = 0usize; // Dense: increments once per distinct value group
    while i < n {
        let mut j = i + 1;
        while j < n && v[idx[j]] == v[idx[i]] {
            j += 1;
        }
        group_counter += 1;
        let lo = i + 1; // 1-based first position of this group
        let hi = j; // 1-based last position of this group

        let r = match ties {
            Ties::Average => (lo + hi) as f64 / 2.0,
            Ties::Min => lo as f64,
            Ties::Max => hi as f64,
            Ties::Dense => group_counter as f64,
            Ties::Ordinal => {
                // Appearance order: lo, lo+1, … (the sort is stable).
                for k in i..j {
                    out[idx[k]] = (k + 1) as f64;
                }
                i = j;
                continue;
            }
        };
        for &k in &idx[i..j] {
            out[k] = r;
        }
        i = j;
    }

    Ok(out)
}
