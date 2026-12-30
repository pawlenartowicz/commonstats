//! The types every fit shares: the reference method, the test result, the
//! confidence interval and the effect size.
use crate::Sidedness;
use crate::error::StatError;
use crate::htest::two_sample::RankMethod;
use alloc::vec::Vec;

/// How a test's p-value is computed.
///
/// ```
/// use commonstats::{Method, Sidedness, TwoSample, TwoSampleH, VarAssumption};
/// let f = TwoSample::fit(&[5.1, 4.9, 6.2, 5.5, 5.8], &[6.1, 5.9, 7.0, 6.5, 6.8]).unwrap();
/// let h = TwoSampleH::Mean { var: VarAssumption::Equal };
/// let perm = Method::Permutation { n_perm: 9999, seed: 42 };
/// let r = f.test(h, Sidedness::TwoSided, perm).unwrap();
/// let info = r.perm.unwrap();
/// assert_eq!(info.n_draws, 9999);
/// assert_eq!(info.null.len(), 9999);
/// assert!(r.p_value >= 1.0 / 9999.0);
/// // The statistic is the analytic test's; only the p-value is from the draws.
/// assert_eq!(r.statistic, f.test(h, Sidedness::TwoSided, Method::Analytic).unwrap().statistic);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Method {
    /// The analytic reference distribution of the statistic (t, F, χ², exact
    /// binomial, a rank statistic's exact counts or its approximation).
    #[default]
    Analytic,
    /// Permutation null with `n_perm` draws in total, the identity included:
    /// draw 0 is the observed data, draws `1..n_perm` are random, drawn from
    /// the published stream of `seed` ([`crate::resample::draw_permutation`],
    /// [`crate::resample::draw_sign_flips`]; `TableH::Independence` draws whole
    /// tables, see [`crate::Table::test`]). Sign flips enumerate all `2ⁿ` patterns
    /// instead when `n < 64` and `2ⁿ ≤ n_perm`. With `B` the draw count and
    /// `T` the statistic oriented by the side (itself for `Greater`, negated
    /// for `Less`, absolute for `TwoSided`; for `TwoSampleH::KolmogorovSmirnov`
    /// the side's own D, never negated), p = `#{d in 0..B : T_d ≥ T_0} / B`,
    /// so p ≥ 1/B; a NaN draw counts as at least as extreme, and a NaN
    /// observed statistic gives p = NaN. A draw equal to `T_0` on paper counts
    /// however its arithmetic rounds, and one that differs from `T_0` does not
    /// tie it (the tie rule in [`crate::resample`]). The same data, seed and
    /// `n_perm` give the same draws.
    /// `statistic` and `df` of the result stay the
    /// analytic test's; only `p_value` comes from the draws (the Mann–Whitney
    /// draw statistic is U − nA·nB/2, so `PermInfo::null` and `null_max` are on
    /// that centred scale while `statistic` is U). Each fit's `test`
    /// names its draw rule; a hypothesis without one returns
    /// [`StatError::Unsupported`], `n_perm = 0` a [`StatError::DomainError`],
    /// and `n_perm` above `u32::MAX` or more draws than memory can hold
    /// (16 bytes each, kept in [`PermInfo::null`] and [`PermInfo::null_err`]) a
    /// [`StatError::TooLarge`].
    Permutation {
        /// Total draw count `B`, the identity included; `1 ≤ n_perm ≤ u32::MAX`.
        n_perm: u64,
        /// Run seed: draw `d ≥ 1` is a pure function of `(seed, d)`.
        seed: u64,
    },
}

/// The outcome of a hypothesis test. `statistic`, `df` and `df2` are named on
/// each fit's `test`; `p_value` is the tail that `side` names.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct TestResult {
    /// Test statistic (t, F, χ², z of the skewness and logistic tests, U,
    /// Kendall's S, D of the Kolmogorov–Smirnov tests, A² of the Anderson–Darling
    /// tests, the success count of the binomial test, or the count `a` of Fisher's
    /// exact test).
    pub statistic: f64,
    /// Degrees of freedom of the reference distribution: the single df of t
    /// and χ², d1 of F, and the number of trials of the binomial test. `None` for
    /// a test without degrees of freedom; `Some(NaN)` only where a test that has
    /// one cannot compute it (NaN in the data, no spread).
    pub df: Option<f64>,
    /// d2 of an F: `N − k` of a one-way ANOVA, `n − p` of a regression's
    /// partial F, `nB − 1` of the variance ratio; `None` for every other test.
    pub df2: Option<f64>,
    /// p-value of the side in `side`.
    pub p_value: f64,
    /// The alternative the p-value is for.
    pub side: Sidedness,
    /// Permutation details; `None` under [`Method::Analytic`].
    pub perm: Option<PermInfo>,
    /// The two-group rank test that ran, never [`RankMethod::Auto`]; `None` for
    /// every other test.
    pub rank_method: Option<RankMethod>,
}

/// Details of a permutation p-value.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct PermInfo {
    /// Number of draws B, the identity draw included.
    pub n_draws: u64,
    /// Whether every sign pattern was enumerated (B = 2ⁿ).
    pub exact: bool,
    /// The largest statistic among draws 1..B−1, oriented by the side as the
    /// p-value compares it (negated for `Less`, absolute for `TwoSided`; for
    /// `TwoSampleH::KolmogorovSmirnov` the side's own D), to show the margin of the
    /// observed statistic past the 1/B floor of the p-value. `−∞` when B = 1; `+∞`
    /// when a draw failed (see `failed`) or is itself infinite.
    pub null_max: f64,
    /// Draws among 1..B−1 whose statistic is NaN: a draw with no spread
    /// (0/0), or an OLS draw whose design is degenerate. Each counts as at
    /// least as extreme as the observed statistic, so the p-value stays
    /// conservative.
    pub failed: u64,
    /// The statistic of every draw, in draw order, draw 0 the observed data;
    /// `len == n_draws`. Oriented as the p-value compares it: itself for
    /// `Greater`, negated for `Less`, absolute for `TwoSided`; for
    /// `TwoSampleH::KolmogorovSmirnov` the side's own D. NaN for a
    /// failed draw. A draw that ties the observed statistic is held as
    /// `null[0]`, and any other draw below it as a smaller number, so
    /// `p_value` is the share of `null` that is not below `null[0]`. Feeds
    /// [`crate::resample::null_z`] and, with `null_err`,
    /// [`crate::resample::min_p_value`].
    pub null: Vec<f64>,
    /// How far rounding can have moved each value of `null`, for comparing the
    /// draws with one another; `len == n_draws`. 0 for draw 0, for a draw that
    /// ties it, for a failed draw and for a statistic that is exact (the rank
    /// sum, Kendall's S, Kolmogorov–Smirnov).
    /// `min_p_value(&[&null], Some(&[&null_err]))` equals `p_value`.
    pub null_err: Vec<f64>,
}

/// A two-sided confidence interval.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Ci {
    /// Lower endpoint.
    pub lower: f64,
    /// Upper endpoint.
    pub upper: f64,
    /// Nominal coverage probability (e.g. 0.95).
    pub level: f64,
}

/// Which effect size to report. Each fit's `effect_size` lists the kinds its
/// hypotheses accept; any other kind is a [`StatError::Unsupported`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum EffectKind {
    /// The hypothesis's usual measure, named on each fit's `effect_size`.
    #[default]
    Default,
    /// Cohen's d: mean difference over a standard deviation (ddof 1).
    CohenD,
    /// Hedges' g: Cohen's d times the exact small-sample factor
    /// `J(df) = Γ(df/2) / (√(df/2)·Γ((df − 1)/2))` (Hedges 1981).
    HedgesG,
    /// Glass's Δ: mean difference over the sd (ddof 1) of the `control`
    /// group, no small-sample adjustment.
    GlassDelta {
        /// The group whose sd is the denominator.
        control: Group,
    },
    /// The raw difference, in the data's units.
    Unstandardised,
    /// The ratio of the sample variances (ddof 1), `var(a)/var(b)`.
    VarianceRatio,
    /// η² = SSB / SST.
    EtaSquared,
    /// ω² = (SSB − (k − 1)·MSW) / (SST + MSW), not truncated at 0.
    OmegaSquared,
    /// Pearson's r.
    R,
    /// r².
    RSquared,
    /// Spearman's rank correlation r_s, Pearson's r of the midranks.
    SpearmanRho,
    /// Kendall's τ_b: S over the root of (pairs not tied in one sample)·(pairs
    /// not tied in the other).
    KendallTauB,
    /// Cramér's V.
    CramersV,
    /// Cohen's w = √(χ²/N).
    CohenW,
    /// Partial R² of a set of regression columns.
    PartialR2,
    /// Cohen's f² = partial R² / (1 − partial R²).
    CohenF2,
    /// P(A > B) + ½·P(A = B) for a random value of A and one of B.
    ProbSuperiority,
    /// The rank-biserial correlation, 2·`ProbSuperiority` − 1.
    RankBiserial,
    /// The odds ratio of a 2×2 table: for `TableMethod::Exact` the conditional
    /// maximum-likelihood one (Fisher's noncentral hypergeometric), R
    /// `fisher.test`'s estimate; for the χ² methods the sample one, `ad/(bc)`.
    OddsRatio,
}

/// One of the two samples of a two-sample fit: `A` is the first argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Group {
    /// The first sample.
    A,
    /// The second sample.
    B,
}

/// An effect size and the kind it is. `kind` is never [`EffectKind::Default`]:
/// it names the measure `Default` resolved to.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct EffectSize {
    /// The measure.
    pub kind: EffectKind,
    /// Its value.
    pub value: f64,
}

/// `kind` with `Default` replaced by `default`, paired with the value `value`
/// gives for it; `Unsupported` when `value` returns `None` (the kind does not
/// apply to the hypothesis).
pub(crate) fn effect(
    kind: EffectKind,
    default: EffectKind,
    value: impl FnOnce(EffectKind) -> Option<f64>,
) -> Result<EffectSize, StatError> {
    let kind = if kind == EffectKind::Default {
        default
    } else {
        kind
    };
    value(kind)
        .map(|value| EffectSize { kind, value })
        .ok_or(StatError::Unsupported(
            "effect kind does not apply to this hypothesis",
        ))
}

/// The error of a hypothesis that has no permutation scheme.
pub(crate) fn no_scheme() -> StatError {
    StatError::Unsupported("this hypothesis has no permutation scheme")
}

/// `Ok` for [`Sidedness::TwoSided`], the only side of a test of any difference
/// such as F, χ² or Anderson–Darling (p is the upper tail of the statistic);
/// `Unsupported` otherwise.
pub(crate) fn two_sided_only(side: Sidedness) -> Result<(), StatError> {
    if side == Sidedness::TwoSided {
        Ok(())
    } else {
        Err(StatError::Unsupported(
            "a test of any difference has only the TwoSided side",
        ))
    }
}

/// `DomainError` for a NaN hypothesis value; ±inf is an ordinary value.
pub(crate) fn check_h(v: f64) -> Result<(), StatError> {
    if v.is_nan() {
        Err(StatError::DomainError("hypothesis value is NaN"))
    } else {
        Ok(())
    }
}

/// A [`TestResult`] of the analytic method.
pub(crate) fn analytic(
    statistic: f64,
    df: Option<f64>,
    df2: Option<f64>,
    p_value: f64,
    side: Sidedness,
) -> TestResult {
    TestResult {
        statistic,
        df,
        df2,
        p_value,
        side,
        perm: None,
        rank_method: None,
    }
}
