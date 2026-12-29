//! Bolstad et al. (2003) quantile normalization: average the per-column sorted
//! values into a reference row, then map each value to the reference at its
//! average rank. This is not the quantile transform that maps each column to a
//! fixed uniform or normal distribution.

use crate::accum::lerp;
use crate::error::StatError;
use crate::math;
use alloc::{vec, vec::Vec};

/// How [`quantile_normalize`] treats ±∞. NaN is missing under both.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Infinities {
    /// ±∞ is missing, like NaN: it takes no rank, adds nothing to the target,
    /// and is returned unchanged.
    AsMissing,
    /// ±∞ is an observation beyond every finite value: in each column −∞ takes
    /// the lowest ranks and +∞ the highest (equal infinities share their
    /// average rank, as any tie), and both count toward the column's `m`.
    /// Infinite entries are returned unchanged; see [`quantile_normalize`]
    /// for how they shape the target.
    #[default]
    AsExtremes,
}

/// Column-rank-averaging normalization (Bolstad et al. 2003), with a chosen
/// treatment of ±∞ (`infinities`). NaN is missing under both.
///
/// **Convention (`Infinities::AsMissing`):** with `n` rows, and `m` the count of
/// a column's non-missing values,
/// 1. Average-rank each column's non-missing values (ranks 1..m).
/// 2. Build an `n`-point target: each column's sorted non-missing values,
///    stretched onto `n` points by linear interpolation at 0-based position
///    `(m − 1)·i/(n − 1)` when `m < n`, averaged across the columns that have
///    any non-missing value.
/// 3. Replace each non-missing value by the target at 0-based position
///    `(n − 1)·(r − 1)/(m − 1)` for its average rank `r` (`r − 1` when
///    `m = n`; the middle, `(n − 1)/2`, when `m = 1`), interpolating linearly
///    between adjacent target entries. Without missing values this is the
///    target at the average rank.
///
/// **Missing values** are returned unchanged in place, take no rank and add
/// nothing to the target. Under `AsMissing` this includes ±∞, this function's
/// exception to the crate's rule that ±∞ is an ordinary value: ranked and
/// averaged in, an infinity would make its target entry infinite and reach the
/// finite values of every other column at that rank.
///
/// **Convention (`Infinities::AsExtremes`):** the steps above with NaN as the
/// only missing value, so ±∞ is an observation beyond every finite value: in
/// each column −∞ takes the lowest ranks and +∞ the highest (equal infinities
/// share their average rank, as any tie), and both count toward `m`. Infinite
/// entries are returned unchanged. It changes how the target is formed:
/// - A column adds to the target at a grid position only where its
///   interpolated value there is finite (an infinity, or an interpolation
///   that touches one, adds nothing); the target there is the mean of the
///   finite contributions it gets.
/// - Where those means would decrease from one position to the next (a
///   column's infinities leave its largest or smallest values out there),
///   adjacent positions are pooled to the mean of all their finite
///   contributions (pool-adjacent-violators), so the target is non-decreasing
///   and every column keeps its order.
/// - A position with no finite contribution takes the target interpolated
///   linearly between its nearest positions that have one, or the nearest
///   one's value past either end. If no position has one, the finite values
///   come back NaN: there is no finite target to map them to.
/// - Finite values map through the target at their rank among all non-NaN
///   entries; infinite entries come back unchanged.
///
/// Without infinities in `matrix` the two conventions are bit-identical.
///
/// **Matches** Bolstad et al. (2003), *Bioinformatics* 19(2):185–193
/// (`tests/fixtures/quantile_normalize.json`); with missing values, Bioconductor
/// `preprocessCore::normalize.quantiles` (NA for NaN), including its tie
/// handling (`tests/fixtures/quantile_normalize_missing.json`, mpmath truth),
/// except for a column with one value, mapped here to the middle of the target,
/// and an all-missing column, left out of the target here.
/// `AsExtremes` has no external implementation to match; it is checked against
/// hand-derived cases, such as A = [2, −∞, 3], B = [0, 5, 7]: sorted A =
/// [−∞, 2, 3] adds nothing at position 0, so the target is
/// [0, (2 + 5)/2, (3 + 7)/2] = [0, 3.5, 5], and A → [3.5, −∞, 5], B → [0, 3.5, 5].
///
/// # Parameters
/// - `matrix`: slice of column slices; all columns must have equal length.
/// - `infinities`: how ±∞ is treated.
///
/// # Returns
/// `Vec<Vec<f64>>` with the same shape as `matrix`; NaN and ±∞ positions
/// preserved.
///
/// # Errors
/// - [`StatError::EmptyInput`] if `matrix` is empty.
/// - [`StatError::MismatchedLengths`] if any two columns differ in length.
///
/// # Examples
/// ```
/// use commonstats::transform::{Infinities, quantile_normalize};
/// // Two columns, 2 rows
/// let c0 = [1.0f64, 3.0];
/// let c1 = [2.0f64, 4.0];
/// let out = quantile_normalize(&[&c0, &c1], Infinities::AsMissing).unwrap();
/// assert_eq!(out.len(), 2);
/// assert_eq!(out[0].len(), 2);
///
/// let a = [2.0, f64::NEG_INFINITY, 3.0];
/// let b = [0.0, 5.0, 7.0];
/// let out = quantile_normalize(&[&a, &b], Infinities::AsExtremes).unwrap();
/// assert_eq!(out[0], [3.5, f64::NEG_INFINITY, 5.0]);
/// assert_eq!(out[1], [0.0, 3.5, 5.0]);
/// ```
pub fn quantile_normalize(
    matrix: &[&[f64]],
    infinities: Infinities,
) -> Result<Vec<Vec<f64>>, StatError> {
    if matrix.is_empty() {
        return Err(StatError::EmptyInput);
    }
    let n = matrix[0].len();
    for col in matrix.iter().skip(1) {
        crate::linalg::check_len(n, 1, col.len())?;
    }
    let is_missing = |x: f64| match infinities {
        Infinities::AsMissing => !x.is_finite(),
        Infinities::AsExtremes => x.is_nan(),
    };

    // Per column, its non-missing values sorted, with their row indices.
    let observed: Vec<(Vec<usize>, Vec<f64>)> = matrix
        .iter()
        .map(|col| {
            let mut cells: Vec<(usize, f64)> = col
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, x)| !is_missing(x))
                .collect();
            cells.sort_by(|a, b| a.1.partial_cmp(&b.1).expect("NaN is missing"));
            cells.into_iter().unzip()
        })
        .collect();
    let sorted_cols = || {
        let cols = observed.iter().map(|(_, sorted)| sorted);
        cols.filter(|sorted| !sorted.is_empty())
    };
    // The value a column's sorted values, stretched onto n points, put at grid
    // position `i`.
    let at = |sorted: &[f64], i: usize| {
        let m = sorted.len();
        if m == n {
            sorted[i]
        } else {
            interpolate(sorted, (m - 1) as f64 * i as f64 / (n - 1) as f64)
        }
    };

    // Per grid position, the sum and count of the finite values the columns'
    // sorted values put there. Without infinities every column with a value
    // adds at every position, so a complete matrix gets the plain mean of the
    // k-th smallest values.
    let mut sum = vec![0.0; n];
    let mut count = vec![0usize; n];
    for sorted in sorted_cols() {
        for i in 0..n {
            let v = at(sorted, i);
            if v.is_finite() {
                sum[i] += v;
                count[i] += 1;
            }
        }
    }
    // A sum that overflowed is redone at that position alone, with its values
    // scaled by 2^-shift (so the sum is at most MAX/2); `shift[i]` says so.
    let mut shift = vec![0i32; n];
    let overflowed: Vec<usize> = (0..n).filter(|&i| sum[i].is_infinite()).collect();
    for i in overflowed {
        let k = usize::BITS - (count[i] - 1).leading_zeros() + 1;
        shift[i] = k as i32;
        sum[i] = sorted_cols()
            .map(|sorted| at(sorted, i))
            .filter(|v| v.is_finite())
            .map(|v| libm::scalbn(v, -shift[i]))
            .sum();
    }
    let target = monotone_target(&sum, &count, &shift);

    let mut output: Vec<Vec<f64>> = matrix.iter().map(|col| col.to_vec()).collect();
    for ((rows, sorted), out) in observed.iter().zip(output.iter_mut()) {
        let m = sorted.len();
        let mut end = 0;
        for tied in sorted.chunk_by(|a, b| a == b) {
            let start = end;
            end += tied.len();
            if !tied[0].is_finite() {
                continue; // an infinity under `AsExtremes`: left as is
            }
            // The mean 0-based rank of the tied values.
            let r = (start + end - 1) as f64 / 2.0;
            let pos = if m == n {
                r
            } else if m == 1 {
                (n - 1) as f64 / 2.0
            } else {
                (n - 1) as f64 * r / (m - 1) as f64
            };
            let v = interpolate(&target, pos);
            for &row in &rows[start..end] {
                out[row] = v;
            }
        }
    }

    Ok(output)
}

/// The target from each position's `sum` and `count` of finite contributions:
/// `sum/count`, made non-decreasing by pooling adjacent violators (a pooled
/// block takes the mean of all its contributions), and each position without
/// contributions filled linearly between its nearest positions with some (the
/// nearest one's value past either end; NaN everywhere if none has any).
/// Means that already rise are kept as computed, bit for bit: without
/// infinities they always do, since every column adds at every position.
/// A position's true sum is `sum[i]·2^shift[i]`; a pooled block keeps its sum
/// in the same scaled form, so no sum of finite values overflows.
fn monotone_target(sum: &[f64], count: &[usize], shift: &[i32]) -> Vec<f64> {
    let n = sum.len();
    // Pool-adjacent-violators over the positions with contributions: blocks of
    // (scaled sum, count, first position, shift).
    let mut blocks: Vec<(f64, usize, usize, i32)> = Vec::new();
    for i in (0..n).filter(|&i| count[i] > 0) {
        blocks.push((sum[i], count[i], i, shift[i]));
        while let [.., (s1, c1, first, e1), (s2, c2, _, e2)] = blocks[..] {
            let e = e1.max(e2);
            let mean = |s: f64, c: usize, f: i32| libm::scalbn(s / c as f64, f - e);
            if mean(s1, c1, e1) <= mean(s2, c2, e2) {
                break;
            }
            blocks.pop();
            let mut e = e;
            let mut pooled = libm::scalbn(s1, e1 - e) + libm::scalbn(s2, e2 - e);
            if pooled.is_infinite() {
                e += 1;
                pooled = libm::scalbn(s1, e1 - e) + libm::scalbn(s2, e2 - e);
            }
            *blocks.last_mut().unwrap() = (pooled, c1 + c2, first, e);
        }
    }
    let mut target = vec![f64::NAN; n];
    for (b, &(s, c, first, e)) in blocks.iter().enumerate() {
        let end = blocks.get(b + 1).map_or(n, |next| next.2);
        let v = libm::scalbn(s / c as f64, e);
        for (t, _) in target[first..end]
            .iter_mut()
            .zip(&count[first..end])
            .filter(|(_, c)| **c > 0)
        {
            *t = v;
        }
    }
    // Fill the positions without contributions.
    let mut prev: Option<usize> = None;
    for i in 0..n {
        if count[i] == 0 {
            continue;
        }
        let lo = prev.map_or(0, |p| p + 1);
        for k in lo..i {
            target[k] = match prev {
                None => target[i],
                Some(p) => {
                    let w = (k - p) as f64 / (i - p) as f64;
                    lerp(target[p], target[i], w)
                }
            };
        }
        prev = Some(i);
    }
    if let Some(p) = prev {
        for k in p + 1..n {
            target[k] = target[p];
        }
    }
    target
}

/// `s` at 0-based fractional position `pos` in `[0, s.len() − 1]`, linear
/// between adjacent entries; an entry itself where `pos` is whole. `s` is
/// nondecreasing, and so is the result in `pos`: `lo + (hi − lo)·frac` is
/// monotone in `frac` under rounding and capped at `hi`, where
/// `lo·(1 − frac) + hi·frac` can step back by an ulp over a nearly flat
/// stretch. [`lerp`] takes the second form only where `hi − lo` overflows, so
/// `lo` and `hi` have opposite signs and both of its terms are monotone. The
/// half position (the only fractional one a complete matrix produces, from tied
/// ranks) keeps the symmetric midpoint `lo·½ + hi·½`, which lies between the two.
fn interpolate(s: &[f64], pos: f64) -> f64 {
    let lo = math::floor(pos);
    let frac = pos - lo;
    let lo = lo as usize;
    if frac == 0.0 {
        s[lo]
    } else if frac == 0.5 {
        s[lo] * 0.5 + s[lo + 1] * 0.5
    } else {
        let (a, b) = (s[lo], s[lo + 1]);
        let v = lerp(a, b, frac);
        // The comparison form, unlike `min`, keeps NaN (a target without any
        // finite contribution, or −∞ next to +∞) as NaN.
        if v > b { b } else { v }
    }
}
