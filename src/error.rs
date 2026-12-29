//! The crate's single error type. One enum, returned by every fallible public
//! API, hand-rolled `Display`, without a derive dependency.
use core::fmt;

/// Crate-wide error. Every fallible public API returns `Result<_, StatError>`; no
/// panics cross the API boundary. `#[non_exhaustive]`: a new variant is not a
/// breaking change.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum StatError {
    /// Input slice was empty.
    EmptyInput,
    /// Fewer usable observations than required.
    TooFewObservations {
        /// Minimum count the computation needs: observations, pairs, groups or
        /// table rows.
        needed: usize,
        /// The count it was given.
        got: usize,
    },
    /// Paired inputs had differing lengths.
    MismatchedLengths {
        /// Length of the first input.
        a: usize,
        /// Length of the second input.
        b: usize,
    },
    /// No usable (non-NaN) observations remained after dropping NaN (Omit).
    AllNaN,
    /// A parameter or data value outside its domain, or input of the wrong
    /// shape; the message names it.
    DomainError(&'static str),
    /// The hypothesis has no such thing, whatever the data are: a confidence
    /// interval, an effect size of this kind, a permutation scheme or this
    /// side. The message names it.
    Unsupported(&'static str),
    /// The data or a matrix hold NaN or ±∞ where the function cannot take it;
    /// the message names where.
    NonFinite(&'static str),
    /// A valid request past a size, memory or cost limit of the crate, or an
    /// answer past the range of its integer type; the message names it.
    TooLarge(&'static str),
    /// `merge` of two accumulators with different settings; the message names
    /// the setting.
    MergeMismatch(&'static str),
    /// A probability or confidence-level argument fell outside its valid range.
    ProbabilityOutOfRange(f64),
    /// A matrix column is a linear combination of the columns before it
    /// (the QR rank rule of [`crate::linalg::qr`]).
    RankDeficient {
        /// Index of the first such column, from 0.
        column: usize,
    },
    /// A Cholesky pivot was not a finite number above 0: the matrix is not
    /// positive definite in floating point, or holds a non-finite value.
    NotPositiveDefinite {
        /// Index of the column whose pivot failed, from 0.
        column: usize,
    },
    /// An iterative method stopped without meeting its convergence test.
    NoConvergence {
        /// Iterations run before giving up.
        iterations: usize,
    },
}

impl fmt::Display for StatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StatError::EmptyInput => write!(f, "input slice is empty"),
            StatError::TooFewObservations { needed, got } => {
                write!(
                    f,
                    "too few observations, groups or table rows: need at least {needed}, got {got}"
                )
            }
            StatError::MismatchedLengths { a, b } => write!(f, "mismatched lengths: {a} vs {b}"),
            StatError::AllNaN => write!(f, "no usable (non-NaN) observations"),
            StatError::DomainError(m) => write!(f, "domain error: {m}"),
            StatError::Unsupported(m) => write!(f, "unsupported: {m}"),
            StatError::NonFinite(m) => write!(f, "non-finite value: {m}"),
            StatError::TooLarge(m) => write!(f, "too large: {m}"),
            StatError::MergeMismatch(m) => write!(f, "cannot merge: {m}"),
            // No interval: some callers also reject 0, 1 or both.
            StatError::ProbabilityOutOfRange(p) => write!(
                f,
                "probability or confidence level {p} outside its valid range"
            ),
            StatError::RankDeficient { column } => write!(
                f,
                "column {column} is a linear combination of the columns before it"
            ),
            StatError::NotPositiveDefinite { column } => write!(
                f,
                "matrix is not positive definite (pivot of column {column})"
            ),
            StatError::NoConvergence { iterations } => {
                write!(f, "no convergence after {iterations} iterations")
            }
        }
    }
}

impl core::error::Error for StatError {}

/// `Err(ProbabilityOutOfRange)` unless `p` is in `[0, 1]`; a NaN is not.
pub(crate) fn check_prob(p: f64) -> Result<(), StatError> {
    if (0.0..=1.0).contains(&p) {
        Ok(())
    } else {
        Err(StatError::ProbabilityOutOfRange(p))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::string::ToString;
    #[test]
    fn display_is_human_readable() {
        assert_eq!(StatError::EmptyInput.to_string(), "input slice is empty");
        for (e, text) in [
            (StatError::DomainError("m"), "domain error: m"),
            (StatError::Unsupported("m"), "unsupported: m"),
            (StatError::NonFinite("m"), "non-finite value: m"),
            (StatError::TooLarge("m"), "too large: m"),
            (StatError::MergeMismatch("m"), "cannot merge: m"),
        ] {
            assert_eq!(e.to_string(), text);
        }
        assert_eq!(
            StatError::TooFewObservations { needed: 2, got: 1 }.to_string(),
            "too few observations, groups or table rows: need at least 2, got 1",
        );
        // 1 is a valid probability but not a valid confidence level.
        assert_eq!(
            StatError::ProbabilityOutOfRange(1.0).to_string(),
            "probability or confidence level 1 outside its valid range",
        );
    }
}
