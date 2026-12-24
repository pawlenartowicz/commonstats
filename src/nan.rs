//! NaN in data: the helpers for the three policies.
//!
//! - **Propagate** (default): a NaN in the data gives a NaN result. Every
//!   accumulator counts the NaNs it sees, and batch functions are wrappers over
//!   the accumulators, so batch and streaming agree.
//! - **Omit:** drop NaN first with [`complete`] ([`complete_pairs`] for paired
//!   data, [`complete_rows`] for a design matrix), then compute on the
//!   effective count.
//! - **Raise:** check first with [`check`], which returns `Err` on a NaN.
//!
//! ±∞ is an ordinary value under every policy; none of these helpers drops it.
use crate::error::StatError;
use alloc::vec::Vec;

/// Raise: `Ok` when `xs` holds no NaN (an empty slice included).
///
/// # Errors
/// [`StatError::DomainError`]`("NaN in data")` when any value is NaN.
pub fn check(xs: &[f64]) -> Result<(), StatError> {
    if xs.iter().any(|x| x.is_nan()) {
        Err(StatError::DomainError("NaN in data"))
    } else {
        Ok(())
    }
}

/// Omit: the values of `xs` that are not NaN, in their order (±∞ kept).
///
/// # Errors
/// [`StatError::EmptyInput`] when `xs` is empty; [`StatError::AllNaN`] when
/// no value survives.
pub fn complete(xs: &[f64]) -> Result<Vec<f64>, StatError> {
    if xs.is_empty() {
        return Err(StatError::EmptyInput);
    }
    let kept: Vec<f64> = xs.iter().copied().filter(|x| !x.is_nan()).collect();
    if kept.is_empty() {
        Err(StatError::AllNaN)
    } else {
        Ok(kept)
    }
}

/// Omit for paired data: the pairs `(a[i], b[i])` with no NaN on either side,
/// returned as two slices of equal length (±∞ kept).
///
/// # Errors
/// [`StatError::MismatchedLengths`] when `a.len() != b.len()`;
/// [`StatError::EmptyInput`] when both are empty; [`StatError::AllNaN`] when
/// no pair survives.
pub fn complete_pairs(a: &[f64], b: &[f64]) -> Result<(Vec<f64>, Vec<f64>), StatError> {
    crate::linalg::check_len(a.len(), 1, b.len())?;
    if a.is_empty() {
        return Err(StatError::EmptyInput);
    }
    let kept: (Vec<f64>, Vec<f64>) = a
        .iter()
        .zip(b)
        .filter(|(x, y)| !x.is_nan() && !y.is_nan())
        .map(|(&x, &y)| (x, y))
        .unzip();
    if kept.0.is_empty() {
        Err(StatError::AllNaN)
    } else {
        Ok(kept)
    }
}

/// Omit for a regression design (listwise): drops every row `i` with a NaN in
/// `y[i]` or in any column of `x` at row `i`. `x` is `n × p` column-major.
/// Returns the kept `x` (column-major, `m × p`), the kept row count `m` and
/// the kept `y`, rows in their order (±∞ kept).
///
/// # Errors
/// [`StatError::MismatchedLengths`] when `x.len() != n·p` or `y.len() != n`;
/// [`StatError::DomainError`] when `n·p` overflows `usize`;
/// [`StatError::EmptyInput`] when `n` is 0; [`StatError::AllNaN`] when no row
/// survives.
pub fn complete_rows(
    x: &[f64],
    n: usize,
    p: usize,
    y: &[f64],
) -> Result<(Vec<f64>, usize, Vec<f64>), StatError> {
    crate::linalg::check_len(n, p, x.len())?;
    crate::linalg::check_len(n, 1, y.len())?;
    if n == 0 {
        return Err(StatError::EmptyInput);
    }
    let keep: Vec<usize> = (0..n)
        .filter(|&i| !y[i].is_nan() && (0..p).all(|j| !x[i + j * n].is_nan()))
        .collect();
    if keep.is_empty() {
        return Err(StatError::AllNaN);
    }
    let xc: Vec<f64> = (0..p)
        .flat_map(|j| keep.iter().map(move |&i| x[i + j * n]))
        .collect();
    let yc: Vec<f64> = keep.iter().map(|&i| y[i]).collect();
    Ok((xc, keep.len(), yc))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::StatError;
    use std::vec;
    const NAN: f64 = f64::NAN;
    const INF: f64 = f64::INFINITY;

    #[test]
    fn omit_drops_nan_and_reports_effective_n() {
        let v = complete(&[1.0, NAN, 3.0]).unwrap();
        assert_eq!(v, vec![1.0, 3.0]);
    }
    #[test]
    fn omit_all_nan_is_error() {
        assert_eq!(complete(&[NAN]), Err(StatError::AllNaN));
    }
    #[test]
    fn empty_is_error() {
        assert_eq!(complete(&[]), Err(StatError::EmptyInput));
    }
    #[test]
    fn nan_helpers() {
        assert_eq!(
            check(&[1.0, NAN]),
            Err(StatError::DomainError("NaN in data"))
        );
        assert_eq!(check(&[1.0, INF]), Ok(()));
        assert_eq!(check(&[]), Ok(()));
        assert_eq!(
            complete_pairs(&[1.0, NAN, INF], &[2.0, 3.0, INF]),
            Ok((vec![1.0, INF], vec![2.0, INF]))
        );
        assert_eq!(
            complete_pairs(&[1.0], &[]),
            Err(StatError::MismatchedLengths { a: 1, b: 0 })
        );
        assert_eq!(complete_pairs(&[], &[]), Err(StatError::EmptyInput));
        assert_eq!(complete_pairs(&[NAN], &[1.0]), Err(StatError::AllNaN));
        // 3 × 2, row 1 has a NaN in column 1, row 2 a NaN in y.
        let x = [1.0, 2.0, 3.0, 4.0, NAN, 6.0];
        assert_eq!(
            complete_rows(&x, 3, 2, &[7.0, 8.0, 9.0]),
            Ok((vec![1.0, 3.0, 4.0, 6.0], 2, vec![7.0, 9.0]))
        );
        assert_eq!(
            complete_rows(&x, 3, 2, &[7.0, 8.0, NAN]),
            Ok((vec![1.0, 4.0], 1, vec![7.0]))
        );
        assert_eq!(
            complete_rows(&x, 3, 2, &[7.0]),
            Err(StatError::MismatchedLengths { a: 3, b: 1 })
        );
        assert_eq!(complete_rows(&[], 0, 2, &[]), Err(StatError::EmptyInput));
        assert_eq!(complete_rows(&[NAN], 1, 1, &[1.0]), Err(StatError::AllNaN));
    }
}
