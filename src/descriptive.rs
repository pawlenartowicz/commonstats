//! Descriptive statistics of a slice.
//!
//! NaN in the data propagates: the result is NaN (see [`crate::nan`]; drop
//! NaN first with [`crate::nan::complete`] to omit it). ±∞ is an ordinary
//! value.
use crate::accum::moments::{CoMoment, Moments, Variance, comoment_pairs};
use crate::accum::simple::{Count, MinMax, Sum};
use crate::accum::{Accumulator, from_slice, lerp, quantile_sorted};
use crate::error::{StatError, check_prob};
use crate::htest::rankcor::{Kendall, midranks};
use crate::math::{self, pow2_exp, scaled};

/// `Err(EmptyInput)` for an empty slice.
pub(crate) fn need_one(xs: &[f64]) -> Result<(), StatError> {
    if xs.is_empty() {
        return Err(StatError::EmptyInput);
    }
    Ok(())
}

/// `Err(EmptyInput)` for an empty slice, else `Err(TooFewObservations)` below 2 values.
fn need_two(xs: &[f64]) -> Result<(), StatError> {
    need_one(xs)?;
    need_n(2, xs.len())
}

/// `Err(TooFewObservations)` for `got` values where a statistic needs `needed`.
pub(crate) fn need_n(needed: usize, got: usize) -> Result<(), StatError> {
    if got < needed {
        return Err(StatError::TooFewObservations { needed, got });
    }
    Ok(())
}

/// Largest |x| of `xs`; +∞ when any value is NaN, so no rescale is tried on
/// data whose result is NaN anyway.
fn max_abs(xs: &[f64]) -> f64 {
    xs.iter().fold(0.0, |m, x| {
        if x.is_nan() {
            f64::INFINITY
        } else {
            m.max(x.abs())
        }
    })
}

/// Two-pass moments of `v` (non-empty) and the `k` such that they are those
/// of `v · 2^-k`; `k` is 0 unless the spread left the accumulator's range with
/// every value finite (NaN or ±∞ make the variance NaN at any scale).
pub(crate) fn variance_scaled(v: &[f64]) -> (Variance, i32) {
    let s = Variance::two_pass(v);
    if s.in_range() {
        return (s, 0);
    }
    let k = pow2_exp(max_abs(v));
    if k == 0 {
        return (s, 0);
    }
    (Variance::two_pass(&scaled(v, k)), k)
}

/// Two-pass moments of `v` (non-empty) and the `k` such that they are those of
/// `v · 2^-k`; `k` is 0 unless the spread left the accumulator's range.
/// Skewness and kurtosis do not depend on the scale. Without `M4` the kurtosis
/// is not computed, see `Moments::two_pass`.
fn moments_scaled<const M4: bool>(v: &[f64]) -> (Moments, i32) {
    let m = Moments::two_pass::<M4>(v);
    let k = if m.in_range() {
        0
    } else {
        pow2_exp(max_abs(v))
    };
    if k == 0 {
        return (m, 0);
    }
    (Moments::two_pass::<M4>(&scaled(v, k)), k)
}

/// Compensated sum of `xs` and the `k` such that it is the sum of `xs · 2^-k`.
/// `k` is 0 unless the sum overflowed with every input finite.
fn sum_scaled(xs: &[f64]) -> (Sum, i32) {
    let s = Sum::of(xs);
    // A NaN input makes the sum NaN, never infinite.
    if s.finalize().is_infinite() && xs.iter().all(|x| x.is_finite()) {
        // n values of size ≤ MAX/2^k sum to at most MAX/2.
        let k = xs.len().next_power_of_two().trailing_zeros() as i32 + 1;
        return (Sum::of(&scaled(xs, k)), k);
    }
    (s, 0)
}

/// Number of values in `xs`, NaN and ±∞ included; the non-NaN count is
/// `nan::complete(xs)?.len()`.
pub fn count(xs: &[f64]) -> usize {
    let c: Count = from_slice(xs);
    c.finalize() as usize
}
/// Neumaier-compensated sum of `xs`, added in four interleaved lanes and merged, so
/// the last bits can differ from a left-to-right sum; 0 for an empty slice. NaN if any value
/// is NaN or `xs` holds both +∞ and −∞; ±∞ if it holds that infinity.
///
/// Finite data whose running sum passes `f64::MAX` is summed again scaled by a
/// power of two, so the result is infinite only when the true sum is.
pub fn sum(xs: &[f64]) -> f64 {
    let (s, k) = sum_scaled(xs);
    libm::scalbn(s.finalize(), k)
}
/// Minimum of `xs` (can be −∞); NaN if any value is NaN.
///
/// # Errors
/// [`StatError::EmptyInput`] if `xs` is empty.
pub fn min(xs: &[f64]) -> Result<f64, StatError> {
    let mm: MinMax = from_slice(xs);
    mm.finalize().map(|(lo, _)| lo).ok_or(StatError::EmptyInput)
}
/// Maximum of `xs` (can be +∞); NaN if any value is NaN.
///
/// # Errors
/// [`StatError::EmptyInput`] if `xs` is empty.
pub fn max(xs: &[f64]) -> Result<f64, StatError> {
    let mm: MinMax = from_slice(xs);
    mm.finalize().map(|(_, hi)| hi).ok_or(StatError::EmptyInput)
}
/// Sample median (type-7 linear interpolation of order statistics).
///
/// Convention: type-7 / linear-interpolation rule — position h = (n−1)·q,
/// interpolate between order statistics at ⌊h⌋ and ⌈h⌉. Matches
/// `numpy.percentile(xs, 50, method='linear')` and R's `median()`.
///
/// `xs`: observations. NaN if any value is NaN. ±∞ are ordinary values: the
/// median of `[2, 3, ∞, ∞]` is ∞, and one between −∞ and +∞ is NaN. Single
/// observation: returns it as-is. Two observations: returns their mean.
/// Other levels: [`quantile`].
///
/// # Errors
/// [`StatError::EmptyInput`] when `xs` is empty.
///
/// ```
/// assert!((commonstats::median(&[3., 1., 4., 1., 5., 9.]).unwrap() - 3.5).abs() < 1e-12);
/// ```
pub fn median(xs: &[f64]) -> Result<f64, StatError> {
    quantile(xs, 0.5)
}

/// Sample quantile of `xs` at the probability `q`, from 0 to 1 and not a
/// percentage (type-7 linear interpolation of order statistics).
///
/// Convention: position h = (n−1)·q, interpolate between the order statistics
/// at ⌊h⌋ and ⌈h⌉, counted from 0; `q = 0` is the minimum and `q = 1` the
/// maximum. Matches `numpy.quantile(xs, q, method="linear")` and R
/// `quantile(xs, q, type = 7)` (`tests/fixtures/descriptives.json`), and the
/// quartiles of [`describe`] bit for bit. O(n) on average; for several levels
/// of large data that need not be exact see [`crate::accum::TDigest`].
///
/// NaN if any value is NaN. ±∞ are ordinary values: a quantile between −∞ and
/// +∞ is NaN. A single observation is returned as it is, at every `q`.
///
/// # Errors
/// [`StatError::ProbabilityOutOfRange`] when `q` is outside [0, 1] or NaN, also
/// for empty `xs`; [`StatError::EmptyInput`] when `xs` is empty.
///
/// ```
/// let xs = [3., 1., 4., 1., 5., 9.];
/// assert_eq!(commonstats::quantile(&xs, 0.9).unwrap(), 7.0);
/// ```
pub fn quantile(xs: &[f64], q: f64) -> Result<f64, StatError> {
    check_prob(q)?;
    if xs.is_empty() {
        return Err(StatError::EmptyInput);
    }
    if xs.iter().any(|x| x.is_nan()) {
        return Ok(f64::NAN);
    }
    let mut v = xs.to_vec();
    // The position and the rule of `quantile_sorted`, with the two order
    // statistics from a selection (O(n)) instead of a full sort:
    // `select_nth_unstable_by` leaves every value of `right` at least `a`.
    let h = (v.len() as f64 - 1.0) * q;
    let lo = math::floor(h) as usize;
    let frac = h - lo as f64;
    let (_, &mut a, right) = v.select_nth_unstable_by(lo, f64::total_cmp);
    if frac == 0.0 {
        return Ok(a);
    }
    let b = right.iter().copied().fold(f64::INFINITY, f64::min);
    Ok(lerp(a, b, frac))
}

/// max − min of `xs`: NaN if any value is NaN or every value is the same
/// infinity, ∞ if an infinity is present otherwise.
///
/// # Errors
/// [`StatError::EmptyInput`] if `xs` is empty.
pub fn range(xs: &[f64]) -> Result<f64, StatError> {
    let mm: MinMax = from_slice(xs);
    mm.finalize()
        .map(|(lo, hi)| hi - lo)
        .ok_or(StatError::EmptyInput)
}
/// Arithmetic mean of `xs`: the compensated sum over n, rounded once. Finite
/// data of any magnitude gives a finite mean.
/// NaN if any value is NaN or `xs` holds both +∞ and −∞; ±∞ if it holds that
/// infinity.
///
/// # Errors
/// [`StatError::EmptyInput`] if `xs` is empty.
///
/// ```
/// let m = commonstats::mean(&[2.0, 4.0, 6.0]).unwrap();
/// assert!((m - 4.0).abs() < 1e-12);
/// ```
pub fn mean(xs: &[f64]) -> Result<f64, StatError> {
    if xs.is_empty() {
        return Err(StatError::EmptyInput);
    }
    // The compensated sum over n rounded once, as `Variance`'s two-pass path
    // and the t-tests take it; `describe` returns this value.
    let (s, k) = sum_scaled(xs);
    let (m, lo) = s.mean_parts(xs.len() as f64);
    Ok(libm::scalbn(m + lo, k))
}

/// Two-pass variance of `xs` and the `k` of [`variance_scaled`].
fn variance_of(xs: &[f64], ddof: Ddof) -> Result<(Variance, i32), StatError> {
    need_one(xs)?;
    need_n(ddof.min_n(), xs.len())?;
    Ok(variance_scaled(xs)) // two-pass override: whole vector in hand
}
/// Degrees-of-freedom convention for [`var`] / [`sd`]: the divisor is `n − ddof`.
///
/// The default is `Sample`, as in R `var` and `sd`; NumPy divides by n.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Ddof {
    /// Sample estimator: divisor `n − 1` (Bessel-corrected, ddof = 1). Matches `numpy.var(ddof=1)`.
    #[default]
    Sample,
    /// Population estimator: divisor `n` (ddof = 0). Matches `numpy.var(ddof=0)`.
    Population,
}
impl Ddof {
    /// Fewest values with a positive divisor.
    fn min_n(self) -> usize {
        match self {
            Ddof::Sample => 2,
            Ddof::Population => 1,
        }
    }
    /// `ss / (n − ddof)`; NaN when `n − ddof` is not positive.
    pub(crate) fn divide(self, ss: f64, n: u64) -> f64 {
        let d = match self {
            Ddof::Sample => n.saturating_sub(1),
            Ddof::Population => n,
        };
        if d == 0 { f64::NAN } else { ss / d as f64 }
    }
}

/// Variance of `xs` under the chosen degrees-of-freedom convention `ddof`
/// ([`Ddof::Sample`] = ddof 1, [`Ddof::Population`] = ddof 0). Matches
/// `numpy.var(xs, ddof=…)`.
///
/// Any finite data is covered: the result is 0 or infinite only when the true
/// variance underflows or overflows `f64`. NaN if any value is NaN or ±∞.
///
/// # Errors
/// [`StatError::EmptyInput`] if `xs` is empty;
/// [`StatError::TooFewObservations`] for one value under [`Ddof::Sample`].
///
/// ```
/// use commonstats::{var, Ddof};
/// let xs = [2., 4., 4., 4., 5., 5., 7., 9.];
/// assert!((var(&xs, Ddof::Sample).unwrap()     - 32.0 / 7.0).abs() < 1e-13);
/// assert!((var(&xs, Ddof::Population).unwrap() - 4.0).abs() < 1e-13);
/// ```
pub fn var(xs: &[f64], ddof: Ddof) -> Result<f64, StatError> {
    let (s, k) = variance_of(xs, ddof)?;
    Ok(libm::scalbn(s.var(ddof), 2 * k))
}
/// Standard deviation of `xs` under the chosen degrees-of-freedom convention
/// `ddof` — the square root of [`var`], with its NaN rule. Matches
/// `numpy.std(xs, ddof=…)`.
///
/// # Errors
/// [`StatError::EmptyInput`] if `xs` is empty;
/// [`StatError::TooFewObservations`] for one value under [`Ddof::Sample`].
///
/// ```
/// use commonstats::{sd, Ddof};
/// let s = sd(&[2., 4., 4., 4., 5., 5., 7., 9.], Ddof::Sample).unwrap();
/// assert!((s - (32.0_f64 / 7.0).sqrt()).abs() < 1e-13);
/// ```
pub fn sd(xs: &[f64], ddof: Ddof) -> Result<f64, StatError> {
    let (s, k) = variance_of(xs, ddof)?;
    Ok(libm::scalbn(s.sd(ddof), k))
}

/// Sample skewness (Fisher–Pearson g1, no bias correction) of `xs`. Matches
/// `scipy.stats.skew(xs, bias=True)`. Any finite data is covered; the result
/// does not depend on the scale of `xs`. NaN for constant data, and if any value
/// is NaN or ±∞.
///
/// Accuracy: two-pass central moments. Against exact rational moments of the
/// f64 inputs, on 1536 samples (uniform, normal and exponential, n from 3 to
/// 1000, mean from 0 to 1e6 times the spread), the worst error is 6.7e-16
/// (absolute; relative where |g1| > 1).
///
/// # Errors
/// [`StatError::EmptyInput`] if `xs` is empty;
/// [`StatError::TooFewObservations`] for one value.
///
/// ```
/// let g = commonstats::skewness(&[2., 4., 4., 4., 5., 5., 7., 9.]).unwrap();
/// // scipy.stats.skew([2,4,4,4,5,5,7,9], bias=True) = 0.65625
/// assert!((g - 0.65625).abs() < 1e-12);
/// ```
pub fn skewness(xs: &[f64]) -> Result<f64, StatError> {
    need_two(xs)?;
    Ok(moments_scaled::<false>(xs).0.skewness())
}
/// Excess kurtosis (Fisher, no bias correction) of `xs`. Matches
/// `scipy.stats.kurtosis(xs, bias=True, fisher=True)`. Any finite data is
/// covered; the result does not depend on the scale of `xs`. NaN for constant
/// data, and if any value is NaN or ±∞.
///
/// Accuracy: two-pass central moments. Against exact rational moments of the
/// f64 inputs, on 1536 samples (uniform, normal and exponential, n from 3 to
/// 1000, mean from 0 to 1e6 times the spread), the worst error is 2.3e-15
/// (absolute; relative where |g2| > 1).
///
/// # Errors
/// [`StatError::EmptyInput`] if `xs` is empty;
/// [`StatError::TooFewObservations`] for one value.
///
/// ```
/// let k = commonstats::kurtosis_excess(&[1., 2., 3., 4., 5.]).unwrap();
/// // scipy.stats.kurtosis([1,2,3,4,5], bias=True, fisher=True) = -1.3
/// assert!((k - (-1.3)).abs() < 1e-12);
/// ```
pub fn kurtosis_excess(xs: &[f64]) -> Result<f64, StatError> {
    need_two(xs)?;
    Ok(moments_scaled::<true>(xs).0.kurtosis_excess())
}

/// Errors for samples of different lengths or fewer than `needed` pairs.
fn check_pairs(a: &[f64], b: &[f64], needed: usize) -> Result<(), StatError> {
    crate::linalg::check_len(a.len(), 1, b.len())?;
    need_n(needed, a.len())
}

/// Returns the co-moment of `a · 2^-ka`, `b · 2^-kb` and `(ka, kb)`; both are 0
/// unless a spread left the accumulator's range with every value finite (NaN
/// or ±∞ make the result NaN at any scale).
fn comoment_of(a: &[f64], b: &[f64], needed: usize) -> Result<(CoMoment, i32, i32), StatError> {
    check_pairs(a, b, needed)?;
    let c = comoment_pairs(a, b)?;
    if c.in_range() {
        return Ok((c, 0, 0));
    }
    let (ma, mb) = (max_abs(a), max_abs(b));
    if !(ma.is_finite() && mb.is_finite()) {
        return Ok((c, 0, 0));
    }
    let (ka, kb) = (pow2_exp(ma), pow2_exp(mb));
    Ok((comoment_pairs(&scaled(a, ka), &scaled(b, kb))?, ka, kb))
}

/// Covariance of paired `a`, `b` under the degrees-of-freedom convention `ddof`
/// ([`Ddof::Sample`] = divisor n − 1, [`Ddof::Population`] = divisor n).
/// Matches `numpy.cov(a, b, ddof=…)[0,1]`. Any finite data is covered. The
/// error is a few ε·sd(a)·sd(b), so a covariance far below that (|r| near ε)
/// can come out as 0 or with the wrong sign, and at scales near `f64::MAX` as
/// ±∞ of either sign. NaN if any value is NaN or ±∞; drop NaN pairs first with
/// [`crate::nan::complete_pairs`] to omit them.
///
/// # Errors
/// [`StatError::MismatchedLengths`] if lengths differ;
/// [`StatError::TooFewObservations`] for no pairs, and for one pair under
/// [`Ddof::Sample`].
///
/// ```
/// use commonstats::{cov, Ddof};
/// let (a, b) = ([1., 2., 3.], [2., 4., 6.]);
/// assert!((cov(&a, &b, Ddof::Sample).unwrap() - 2.0).abs() < 1e-13);
/// assert!((cov(&a, &b, Ddof::Population).unwrap() - 4.0 / 3.0).abs() < 1e-13);
/// ```
pub fn cov(a: &[f64], b: &[f64], ddof: Ddof) -> Result<f64, StatError> {
    let (c, ka, kb) = comoment_of(a, b, ddof.min_n())?;
    Ok(libm::scalbn(c.cov(ddof), ka + kb))
}
/// Pearson correlation r of paired `a`, `b`. Matches
/// `scipy.stats.pearsonr(a, b).statistic`. Any finite data is covered; the
/// result does not depend on the scale of either axis. NaN if any value is NaN
/// or ±∞ (drop NaN pairs first with [`crate::nan::complete_pairs`] to omit
/// them), and for constant data on either axis.
///
/// # Errors
/// [`StatError::MismatchedLengths`] if lengths differ;
/// [`StatError::TooFewObservations`] for fewer than 2 pairs.
///
/// ```
/// let r = commonstats::pearson(&[1., 2., 3., 4., 5.], &[2., 1., 4., 3., 6.]).unwrap();
/// // scipy.stats.pearsonr([1..5], [2,1,4,3,6]).statistic = 0.8219949365267865
/// assert!((r - 0.8219949365267865).abs() < 1e-13);
/// ```
pub fn pearson(a: &[f64], b: &[f64]) -> Result<f64, StatError> {
    Ok(comoment_of(a, b, 2)?.0.pearson())
}

/// Spearman's rank correlation r_s of paired `a`, `b`: Pearson's r of the
/// midranks, so ties need no other formula. Matches
/// `scipy.stats.spearmanr(a, b).statistic` and R `cor(a, b, method =
/// "spearman")` (`tests/fixtures/htest_rankcor.json`). ±∞ is the largest or
/// smallest value. NaN if any value is NaN (drop those pairs first with
/// [`crate::nan::complete_pairs`] to omit them), and for constant data on
/// either axis. For the test and the CI use [`crate::Bivariate`] with
/// [`crate::CorMethod::Spearman`].
///
/// # Errors
/// [`StatError::MismatchedLengths`] if lengths differ;
/// [`StatError::TooFewObservations`] for fewer than 2 pairs.
///
/// ```
/// let r = commonstats::spearman(&[1., 2., 3., 4., 5.], &[2., 1., 4., 3., 60.]).unwrap();
/// assert!((r - 0.8).abs() < 1e-15);
/// ```
pub fn spearman(a: &[f64], b: &[f64]) -> Result<f64, StatError> {
    pearson(&midranks(a), &midranks(b))
}

/// Kendall's rank correlation τ_b of paired `a`, `b`: the concordant minus the
/// discordant pairs over `√((n₀ − n₁)(n₀ − n₂))`, with n₀ = n(n − 1)/2 pairs of
/// which n₁ are tied in `a` and n₂ in `b`. Without ties it is τ_a. Matches
/// `scipy.stats.kendalltau(a, b).statistic` and R `cor(a, b, method =
/// "kendall")` (`tests/fixtures/htest_rankcor.json`). Cost O(n log n). ±∞ is the
/// largest or smallest value. NaN if any value is NaN (drop those pairs first
/// with [`crate::nan::complete_pairs`] to omit them), and for constant data on
/// either axis. For the test use [`crate::Bivariate`] with
/// [`crate::CorMethod::Kendall`].
///
/// # Errors
/// [`StatError::MismatchedLengths`] if lengths differ;
/// [`StatError::TooFewObservations`] for fewer than 2 pairs.
///
/// ```
/// let t = commonstats::kendall_tau(&[1., 2., 3., 4., 5.], &[2., 1., 4., 3., 60.]).unwrap();
/// assert_eq!(t, 0.6); // 8 concordant and 2 discordant pairs of 10
/// ```
pub fn kendall_tau(a: &[f64], b: &[f64]) -> Result<f64, StatError> {
    check_pairs(a, b, 2)?;
    Ok(Kendall::new(&midranks(a), &midranks(b)).tau())
}

/// Five-number summary plus moments for a sample. Quantiles use the type-7
/// (R/NumPy default) rule; `sd_sample` is ddof = 1; `kurtosis_excess` is excess (Fisher).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Describe {
    /// Number of values summarized, NaN included.
    pub n: usize,
    /// Minimum.
    pub min: f64,
    /// First quartile (type-7).
    pub q1: f64,
    /// Median (type-7).
    pub median: f64,
    /// Third quartile (type-7).
    pub q3: f64,
    /// Maximum.
    pub max: f64,
    /// Arithmetic mean.
    pub mean: f64,
    /// Sample standard deviation (ddof = 1); NaN for one value.
    pub sd_sample: f64,
    /// Sample skewness (Fisher–Pearson g1).
    pub skewness: f64,
    /// Excess kurtosis (Fisher).
    pub kurtosis_excess: f64,
}

/// Five-number summary plus mean/sd/skewness/kurtosis of `xs` (type-7
/// quantiles; sd ddof = 1; excess kurtosis). Each field follows the rule of
/// its own function ([`min`], [`median`], [`mean`], [`sd`], [`skewness`], …):
/// every field but `n` is NaN if any value is NaN. The mean, sd, skewness and
/// kurtosis equal those of their own functions bit for bit, except that an sd
/// below about 1e-152 can differ in the last bit. For one value, where the
/// sample [`sd`], [`skewness`] and [`kurtosis_excess`] return an error, those three fields are
/// NaN and the others are that value.
///
/// # Errors
/// [`StatError::EmptyInput`] if `xs` is empty.
///
/// ```
/// let d = commonstats::describe(&[1., 2., 3., 4., 5., 6., 7., 8., 9.]).unwrap();
/// assert_eq!(d.n, 9);
/// assert_eq!(d.median, 5.0);
/// ```
pub fn describe(xs: &[f64]) -> Result<Describe, StatError> {
    need_one(xs)?;
    if xs.iter().any(|x| x.is_nan()) {
        let nan = f64::NAN;
        return Ok(Describe {
            n: xs.len(),
            min: nan,
            q1: nan,
            median: nan,
            q3: nan,
            max: nan,
            mean: nan,
            sd_sample: nan,
            skewness: nan,
            kurtosis_excess: nan,
        });
    }
    let v = math::sorted_total(xs.iter().copied());
    // On the unsorted data, so the mean, sd, skewness and kurtosis equal their
    // own functions bit for bit; the M2 of this pass is that of `sd`, which
    // rescales only at a smaller spread.
    let (m, k) = moments_scaled::<true>(xs);
    Ok(Describe {
        n: v.len(),
        min: v[0],
        q1: quantile_sorted(&v, 0.25),
        median: quantile_sorted(&v, 0.50),
        q3: quantile_sorted(&v, 0.75),
        max: v[v.len() - 1],
        mean: mean(xs)?,
        sd_sample: libm::scalbn(math::sqrt(m.var(Ddof::Sample)), k),
        skewness: m.skewness(),
        kurtosis_excess: m.kurtosis_excess(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::{vec, vec::Vec};
    // Mean 1e3 (n = 21) and 1e6 (n = 50) times the spread, uniform draws: the
    // rounding of a running mean reaches every deviation and costs 2e-13 and
    // 1.3e-10. Truth: exact rationals on these f64 inputs.
    #[test]
    fn skew_kurt_shifted_data() {
        let xs21: &[f64] = &[
            1000.6579267891251,
            1000.0174714947032,
            1000.9635825015306,
            1000.7840882355138,
            1000.2836831699781,
            1000.1380425366968,
            1000.9298559295353,
            1000.1609054744619,
            1000.3271612744442,
            1000.2014911695428,
            1000.8912999474796,
            1000.9418563329798,
            1000.6442631026731,
            1000.6766249339053,
            1000.4346061729063,
            1000.5451737374794,
            1000.2024865701804,
            1000.8821636967284,
            1000.8706781766654,
            1000.4748194697396,
            1000.5919854783951,
        ];
        let xs50: &[f64] = &[
            1000000.1134825057,
            1000000.1137588848,
            1000000.3448460143,
            1000000.7718593476,
            1000000.4004608815,
            1000000.5038189156,
            1000000.366725254,
            1000000.7703483048,
            1000000.3178370335,
            1000000.5217724649,
            1000000.5061832214,
            1000000.3060491366,
            1000000.5353321291,
            1000000.8179744696,
            1000000.3522403322,
            1000000.3413738378,
            1000000.9911616701,
            1000000.2709731187,
            1000000.2308678293,
            1000000.4089385164,
            1000000.9245494353,
            1000000.4096254504,
            1000000.0897820848,
            1000000.4004388128,
            1000000.9991985471,
            1000000.0819542686,
            1000000.5071614503,
            1000000.627604387,
            1000000.9668196236,
            1000000.1410415627,
            1000000.6943418016,
            1000000.8976130938,
            1000000.1426041179,
            1000000.7522520657,
            1000000.350917054,
            1000000.3322097012,
            1000000.4970786958,
            1000000.7372258033,
            1000000.4256435742,
            1000000.8638344536,
            1000000.1531980968,
            1000000.0341743089,
            1000000.2547156808,
            1000000.3106145449,
            1000000.8971003257,
            1000000.8334978285,
            1000000.5906835534,
            1000000.6923936114,
            1000000.2719398473,
            1000000.7693889526,
        ];
        for (xs, g1, g2) in [
            (xs21, -0.18295557803179942, -1.3095525785243907),
            (xs50, 0.2500079900386036, -1.0678053876550897),
        ] {
            let d = describe(xs).unwrap();
            for (got, want) in [
                (skewness(xs).unwrap(), g1),
                (kurtosis_excess(xs).unwrap(), g2),
                (d.skewness, g1),
                (d.kurtosis_excess, g2),
            ] {
                assert!(
                    (got - want).abs() <= 1e-14 * want.abs().max(1.0),
                    "{got:e} vs {want:e}"
                );
            }
        }
    }
    // [1e16, 1, −1e16] sums to 1: the compensated mean is 1/3, not 0.
    #[test]
    fn describe_mean_agrees_with_mean() {
        let xs = [1e16, 1.0, -1e16];
        assert_eq!(describe(&xs).unwrap().mean, mean(&xs).unwrap());
        assert!((mean(&xs).unwrap() - 1.0 / 3.0).abs() < 1e-15);
    }
    // Exact means (Fraction) of data whose mean is far below its spread: the
    // deviations' roundings must not reach the mean.
    #[test]
    fn mean_far_below_spread_exact() {
        for (xs, want) in [
            ([-1.0, 1.0, 1e-10], 3.3333333333333335e-11),
            ([-1.0, 1.0, 1e-308], 3.33333333333333e-309),
        ] {
            assert_eq!(mean(&xs).unwrap(), want);
            assert_eq!(describe(&xs).unwrap().mean, want);
            assert_eq!(Variance::from_slice_two_pass(&xs).mean(), want);
            assert_eq!(Moments::two_pass::<true>(&xs).mean(), want);
        }
    }
    // The sum overflows, the mean does not.
    #[test]
    fn two_pass_mean_survives_a_sum_overflow() {
        let xs = [1e308, 1.5e308];
        assert_eq!(Variance::from_slice_two_pass(&xs).mean(), 1.25e308);
    }
    // The first two of the four lanes overflow, the plain order does not.
    #[test]
    fn sum_survives_a_lane_overflow() {
        let m = f64::MAX;
        assert_eq!(sum(&[m, -m, 0., 0., m, -m, 0., 3.]), 3.0);
    }
    // The finite values overflow to +∞ before the −∞ is added.
    #[test]
    fn sum_and_mean_keep_an_infinity_after_an_overflow() {
        let (h, inf) = (1.7e308, f64::INFINITY);
        for xs in [
            vec![h, h, -inf],
            vec![-inf, h, h],
            // In four lanes, each of which overflows.
            [vec![h; 11], vec![-inf]].concat(),
        ] {
            let neg: Vec<f64> = xs.iter().map(|x| -x).collect();
            for (xs, want) in [(xs, -inf), (neg, inf)] {
                assert_eq!(sum(&xs), want, "{xs:?}");
                assert_eq!(mean(&xs).unwrap(), want, "{xs:?}");
                assert_eq!(describe(&xs).unwrap().mean, want, "{xs:?}");
                assert_eq!(Variance::from_slice_two_pass(&xs).mean(), want, "{xs:?}");
            }
        }
        for xs in [[h, h, -inf, inf], [h, h, -inf, f64::NAN]] {
            assert!(sum(&xs).is_nan() && mean(&xs).unwrap().is_nan(), "{xs:?}");
        }
    }
    // One repeated infinity is not constant data; one repeated finite value is,
    // also where its sum overflows.
    #[test]
    fn repeated_infinity_has_no_spread() {
        for x in [f64::INFINITY, f64::NEG_INFINITY] {
            for n in [2, 3, 9] {
                let xs = vec![x; n];
                assert!(var(&xs, Ddof::Sample).unwrap().is_nan());
                assert!(var(&xs, Ddof::Population).unwrap().is_nan());
                assert!(sd(&xs, Ddof::Sample).unwrap().is_nan());
                assert!(cov(&xs, &vec![1.0; n], Ddof::Sample).unwrap().is_nan());
                assert!(cov(&xs, &xs, Ddof::Sample).unwrap().is_nan());
                let d = describe(&xs).unwrap();
                assert_eq!(d.mean, x);
                assert!(d.sd_sample.is_nan() && d.skewness.is_nan());
            }
        }
        let d = describe(&[f64::MAX; 5]).unwrap();
        assert_eq!((d.mean, d.sd_sample), (f64::MAX, 0.0));
    }
    // The order of the data moves the last bits of the moments (the kurtosis is
    // near 0 here), so the moments of the sorted copy would differ.
    #[test]
    fn describe_moments_equal_their_functions() {
        let xs = [0.22, 1.02, 0.7, 0.13, -1.08, 0.45, 0.08, 0.72];
        let d = describe(&xs).unwrap();
        assert_eq!(d.sd_sample, sd(&xs, Ddof::Sample).unwrap());
        assert_eq!(d.skewness, skewness(&xs).unwrap());
        assert_eq!(d.kurtosis_excess, kurtosis_excess(&xs).unwrap());
    }
    // A compensated sum over sorted data can differ from `mean`'s in the last bit.
    #[test]
    fn describe_mean_equals_mean_on_random_data() {
        let mut r = crate::rng::CommonStatsRng::new(7, 0);
        let mut u = || (r.next_u32() as f64 + 0.5) / 4294967296.0;
        for n in [3, 4, 10, 21, 100, 1000] {
            for shift in [0.0, 1.0, 1e3, 1e9] {
                for _ in 0..5 {
                    let mut xs: Vec<f64> = (0..n)
                        .map(|_| shift + (0..12).map(|_| u()).sum::<f64>() - 6.0)
                        .collect();
                    for _ in 0..2 {
                        assert_eq!(describe(&xs).unwrap().mean, mean(&xs).unwrap(), "{xs:?}");
                        xs.sort_by(f64::total_cmp);
                    }
                }
            }
            // Centered (mean about 1e-17 of the spread), where the order of the
            // compensated sum shows in the last bit.
            for _ in 0..40 {
                let mut xs: Vec<f64> = (0..n).map(|_| u() - 0.5).collect();
                let m = xs.iter().sum::<f64>() / n as f64;
                xs.iter_mut().for_each(|x| *x -= m);
                assert_eq!(describe(&xs).unwrap().mean, mean(&xs).unwrap(), "{xs:?}");
            }
        }
        // The variance is out of range, so `describe`'s variance is taken on
        // rescaled data, where the small values lose bits.
        let xs = [-f64::MAX, f64::MAX, 0.237, -0.648, 0.0, -0.106];
        assert_eq!(describe(&xs).unwrap().mean, mean(&xs).unwrap());
    }
    #[test]
    fn var_needs_two() {
        assert_eq!(
            var(&[1.0], Ddof::Sample),
            Err(crate::StatError::TooFewObservations { needed: 2, got: 1 })
        );
    }
    #[test]
    fn population_spread_of_one_value_is_that_of_the_accumulators() {
        let p = Ddof::Population;
        assert_eq!(var(&[3.0], p), Ok(from_slice::<Variance>(&[3.0]).var(p)));
        assert_eq!((var(&[3.0], p), sd(&[3.0], p)), (Ok(0.0), Ok(0.0)));
        assert_eq!(cov(&[3.0], &[5.0], p), Ok(0.0));
        assert!(var(&[f64::INFINITY], p).unwrap().is_nan());
        assert!(cov(&[], &[], p).is_err() && cov(&[3.0], &[5.0], Ddof::Sample).is_err());
    }
    #[test]
    fn pearson_mismatch_errors() {
        assert_eq!(
            pearson(&[1., 2.], &[1., 2., 3.]),
            Err(crate::StatError::MismatchedLengths { a: 2, b: 3 })
        );
    }
    #[test]
    fn range_known() {
        assert!((range(&[1., 3., 2.]).unwrap() - 2.0).abs() < 1e-13);
    }
    #[test]
    fn describe_five_number() {
        // 1..=9, type-7 quartiles: q1=3, median=5, q3=7
        let d = describe(&[1., 2., 3., 4., 5., 6., 7., 8., 9.]).unwrap();
        assert_eq!(d.n, 9);
        assert_eq!(d.min, 1.0);
        assert_eq!(d.max, 9.0);
        assert!((d.q1 - 3.0).abs() < 1e-12);
        assert!((d.median - 5.0).abs() < 1e-12);
        assert!((d.q3 - 7.0).abs() < 1e-12);
        assert!((d.mean - 5.0).abs() < 1e-12);
        assert!(
            (d.sd_sample - 2.7386127875258306).abs() < 1e-12,
            "sd {}",
            d.sd_sample
        ); // √(60/8), ddof=1
        assert!(d.skewness.abs() < 1e-12, "skew {}", d.skewness); // symmetric → 0
        assert!(
            (d.kurtosis_excess - (-1.23)).abs() < 1e-9,
            "kurt {}",
            d.kurtosis_excess
        ); // scipy excess kurtosis
    }

    // On any order of the data: the rule of `quantile_sorted`, which `describe`
    // uses, bit for bit. Ties, both zeros, both infinities and values whose
    // difference overflows are among the samples.
    #[test]
    fn quantile_equals_the_sorted_rule() {
        let mut r = crate::rng::CommonStatsRng::new(24, 0);
        let mut u = || (r.next_u32() as f64 + 0.5) / 4294967296.0;
        let same = |a: f64, b: f64| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
        let inf = f64::INFINITY;
        for n in 1..=200 {
            for kind in 0..4 {
                let xs: Vec<f64> = (0..n)
                    .map(|_| match kind {
                        0 => 10.0 * u() - 5.0,
                        1 => math::floor(5.0 * u()),
                        2 => [f64::MAX, -f64::MAX, 1e308, 0.0, -0.0][(5.0 * u()) as usize],
                        _ => [inf, -inf, 1.0, 0.0, -0.0][(5.0 * u()) as usize],
                    })
                    .collect();
                let mut sorted = xs.clone();
                sorted.sort_by(f64::total_cmp);
                let mut last = f64::NEG_INFINITY;
                for i in 0..=40 {
                    let q = f64::from(i) / 40.0;
                    let got = quantile(&xs, q).unwrap();
                    assert!(same(got, quantile_sorted(&sorted, q)), "{xs:?} at {q}");
                    // NaN is the value between −∞ and +∞.
                    if !got.is_nan() {
                        assert!(got >= last && got <= sorted[n - 1], "{xs:?} at {q}");
                        last = got;
                    }
                }
                let d = describe(&xs).unwrap();
                let five = [d.min, d.q1, d.median, d.q3, d.max];
                for (q, want) in [0.0, 0.25, 0.5, 0.75, 1.0].into_iter().zip(five) {
                    assert!(same(quantile(&xs, q).unwrap(), want), "{xs:?} at {q}");
                }
            }
        }
    }
}
