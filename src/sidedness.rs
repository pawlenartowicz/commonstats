//! Tail selection shared by every p-value in the crate.

/// The alternative hypothesis of a test: which tail counts as "more extreme
/// than the observed statistic". For the fits in `htest`, `Greater` means the
/// parameter is above its null value; each fit names its parameter. For a
/// permutation p-value (`resample::NullDist`) the variants compare draws as
/// below; a draw equal to the observed value up to rounding also counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Sidedness {
    /// Lower tail: a draw is extreme when `draw ≤ observed`.
    Less,
    /// Upper tail: a draw is extreme when `draw ≥ observed`.
    Greater,
    /// Both tails: a draw is extreme when `|draw| ≥ |observed|`. Assumes the
    /// statistic is centred at zero under the null (true for difference /
    /// contrast statistics, the usual permutation-test inputs).
    #[default]
    TwoSided,
}

impl Sidedness {
    /// The statistic as this side tests it, larger more extreme: itself, its
    /// negation or its absolute value.
    pub(crate) fn orient(self, t: f64) -> f64 {
        match self {
            Sidedness::Greater => t,
            Sidedness::Less => -t,
            Sidedness::TwoSided => crate::math::fabs(t),
        }
    }
}
