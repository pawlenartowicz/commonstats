//! Tail selection shared by every p-value in the crate.

/// The alternative hypothesis of a test: which tail counts as "more extreme
/// than the observed statistic". For the fits in `htest`, `Greater` means the
/// parameter is above its null value; each fit names its parameter. For a
/// permutation p-value (`resample::NullDist`) the
/// variants compare draws as below.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sidedness {
    /// Lower tail: a draw is extreme when `draw ≤ observed`.
    Less,
    /// Upper tail: a draw is extreme when `draw ≥ observed`.
    Greater,
    /// Both tails: a draw is extreme when `|draw| ≥ |observed|`. Assumes the
    /// statistic is centred at zero under the null (true for difference /
    /// contrast statistics, the usual permutation-test inputs).
    TwoSided,
}
