//! p-values read off stored permutation nulls: the FWE p from a null of
//! per-draw maxima, the min-p combination of several nulls, and the z of the
//! observed statistic against its null.
use crate::Ddof;
use crate::descriptive::variance_scaled;
use crate::error::StatError;
use crate::resample::tie::TieScale;
use alloc::vec::Vec;

/// Single-step max-statistic FWE p-values (Westfall & Young 1993):
/// `p_j = #{b : null_max[b] ≥ stat[j]} / B`, `B = null_max.len()`.
///
/// Convention: both inputs are already oriented by the caller, larger more
/// extreme (a two-sided test passes `|t|`). With `null_max` holding the
/// observed draw, as a permutation run's draw 0 does, every p is at least
/// `1/B`. A NaN in `null_max` counts as extreme, whatever its sign bit; a NaN
/// `stat[j]` gives `p_j = NaN` (the NaN rule of [`crate::Method::Permutation`]).
/// Cost `O(B log B + V log B)`: a sorted copy of the numbers of `null_max`,
/// then one binary search per `stat[j]`.
///
/// `null_max`: per-draw maxima in any order, `B ≥ 1`. `stat`: the observed
/// statistics, any length `V`. `err`: how far rounding can have moved each
/// value of `null_max` and of `stat` (≥ 0); two values tie when they are no
/// further apart than the sum of their errors. `None` when it is not known: a
/// tie is then guessed from the spread of the null, which can take distinct
/// values for ties (see [`crate::resample`]). Returns `V` p-values in `[0, 1]`
/// or NaN.
///
/// # Errors
/// [`StatError::DomainError`] if `null_max` is empty or an error is negative or
/// NaN; [`StatError::MismatchedLengths`] if the errors do not match their
/// values in length.
///
/// ```
/// use commonstats::resample::p_fwe;
/// let p = p_fwe(&[0.5, 2.0, 1.0, 3.0], &[2.0, 3.0, 0.0], None).unwrap();
/// assert_eq!(p, [0.5, 0.25, 1.0]);
/// ```
pub fn p_fwe(
    null_max: &[f64],
    stat: &[f64],
    err: Option<(&[f64], &[f64])>,
) -> Result<Vec<f64>, StatError> {
    if null_max.is_empty() {
        return Err(StatError::DomainError("p_fwe: null_max is empty"));
    }
    if let Some((null_err, stat_err)) = err {
        check_err(null_max, null_err)?;
        check_err(stat, stat_err)?;
    }
    Ok(count_at_least(null_max, stat, err))
}

/// One error ≥ 0 for each of `values`.
fn check_err(values: &[f64], err: &[f64]) -> Result<(), StatError> {
    crate::linalg::check_len(values.len(), 1, err.len())?;
    if err.iter().all(|&e| e >= 0.0) {
        Ok(())
    } else {
        Err(StatError::DomainError(
            "a rounding error must be 0 or more, not NaN",
        ))
    }
}

/// `#{b : null[b] ≥ t} / B` for each `t` of `tested`, a value that ties `t`
/// counted as equal to it, and a NaN of `null` counted for every `t`; NaN for a
/// NaN `t`. Ties: `null[b] + err_b ≥ t − err_t` with the errors of `null` and
/// of `tested`, `TieScale` without. The NaNs are counted apart because a
/// run-time NaN (`0.0/0.0` on x86-64) has its sign bit set, which `total_cmp`
/// sorts before every number.
fn count_at_least(null: &[f64], tested: &[f64], err: Option<(&[f64], &[f64])>) -> Vec<f64> {
    // −∞ + ∞ is NaN: an infinite value has no use for an error.
    let shift = |t: f64, e: f64| if t.is_finite() { t + e } else { t };
    let mut top = null.to_vec();
    if let Some((null_err, _)) = err {
        top.iter_mut()
            .zip(null_err)
            .for_each(|(t, &e)| *t = shift(*t, e));
    }
    top.retain(|x| !x.is_nan());
    top.sort_unstable_by(f64::total_cmp);
    let nan = (null.len() - top.len()) as f64;
    let b = null.len() as f64;
    let at_least = |cut: f64| {
        if cut.is_nan() {
            return f64::NAN;
        }
        (nan + (top.len() - top.partition_point(|&m| m < cut)) as f64) / b
    };
    if let Some((_, stat_err)) = err {
        let tested = tested.iter().zip(stat_err);
        return tested.map(|(&t, &e)| at_least(shift(t, -e))).collect();
    }
    let scale = TieScale::new(top.clone());
    tested.iter().map(|&t| at_least(scale.cut(t))).collect()
}

/// Min-p combination of `K` permutation nulls drawn with the same draws
/// (same seed, draw count and units): one p for the strongest of the `K`
/// tests, the multiplicity over the `K` corrected exactly.
///
/// Convention: each null `s_k` holds one statistic per draw in draw order,
/// draw 0 the observed data, larger more extreme. Per null and draw,
/// `p_k(b) = #{b' : s_k(b') ≥ s_k(b)} / B`, ties and a NaN `s_k(b')` counted as in
/// [`p_fwe`]; a NaN shuffled draw (`b ≥ 1`) is extreme, `p_k(b) = 0`;
/// `m(b) = min_k p_k(b)`; the result is `#{b : m(b) ≤ m(0)} / B`, and NaN
/// when any null's observed draw is NaN. With
/// `K = 1` it is `p_1(0)`. The nulls must be aligned draw by draw. Cost
/// `O(K·B log B)`. Checked against a direct `O(K·B²)` count
/// (`tests/multi_oracle.rs`).
///
/// `nulls`: `K ≥ 1` slices, each of length `B ≥ 1`. `errs`: for each null, how
/// far rounding can have moved each of its values, as in [`p_fwe`]
/// ([`crate::PermInfo::null_err`] of a permutation test); `None` when it is not
/// known. Returns p in `[1/B, 1]`, or NaN.
///
/// # Errors
/// [`StatError::DomainError`] if `nulls` or its first null is empty, or if an
/// error is negative or NaN; [`StatError::MismatchedLengths`] if a null's length
/// differs from the first's, or the errors do not match the nulls in number or
/// length.
///
/// ```
/// use commonstats::resample::min_p_value;
/// // One null: the observed draw's own permutation p, 2 of 4 draws ≥ 3.0.
/// assert_eq!(min_p_value(&[&[3.0, 1.0, 4.0, 2.0]], None).unwrap(), 0.5);
/// ```
pub fn min_p_value(nulls: &[&[f64]], errs: Option<&[&[f64]]>) -> Result<f64, StatError> {
    let empty = StatError::DomainError("min_p_value: no nulls, or an empty null");
    let first = nulls.first().ok_or(empty.clone())?;
    let b = first.len();
    if b == 0 {
        return Err(empty);
    }
    if let Some(bad) = nulls.iter().find(|s| s.len() != b) {
        return Err(StatError::MismatchedLengths { a: b, b: bad.len() });
    }
    if let Some(errs) = errs {
        crate::linalg::check_len(nulls.len(), 1, errs.len())?;
        for (s, e) in nulls.iter().zip(errs) {
            check_err(s, e)?;
        }
    }
    if nulls.iter().any(|s| s[0].is_nan()) {
        return Ok(f64::NAN);
    }
    let mut m = alloc::vec![f64::INFINITY; b];
    for (k, s) in nulls.iter().enumerate() {
        let p = count_at_least(s, s, errs.map(|e| (e[k], e[k])));
        for (i, (mb, pb)) in m.iter_mut().zip(p).enumerate() {
            let pb = if i > 0 && s[i].is_nan() { 0.0 } else { pb };
            *mb = mb.min(pb);
        }
    }
    let m0 = m[0];
    Ok(m.iter().filter(|&&x| x <= m0).count() as f64 / b as f64)
}

/// The margin of the observed statistic past its permutation null:
/// `z = (s_0 − mean_{b≥1} s_b) / sd_{b≥1} s_b`, with `s_0 = null[0]` the
/// observed statistic.
///
/// Convention: the mean and the sd run over the `B − 1` shuffled draws
/// `null[1..]`; the sd is the population sd (divisor `B − 1`, the count of
/// shuffled draws). Matches numpy `(x[0] - x[1:].mean()) / x[1:].std()`
/// (`tests/fixtures/multi.json`). A NaN in `null` gives NaN; a zero
/// sd (the shuffled draws all equal) gives ±∞, or NaN when `s_0` equals the
/// mean. Any finite data is covered: the z does not depend on the unit.
///
/// `null`: draw 0 the observed statistic, then the shuffled draws; length
/// `≥ 2`.
///
/// # Errors
/// [`StatError::DomainError`] if `null.len() < 2`.
///
/// ```
/// use commonstats::resample::null_z;
/// // Shuffled draws 1, 2, 3: mean 2, population sd √(2/3).
/// let z = null_z(&[4.0, 1.0, 2.0, 3.0]).unwrap();
/// assert!((z - 2.0 / (2.0f64 / 3.0).sqrt()).abs() < 1e-15);
/// ```
pub fn null_z(null: &[f64]) -> Result<f64, StatError> {
    if null.len() < 2 {
        return Err(StatError::DomainError(
            "null_z: needs the observed draw and at least one shuffled draw",
        ));
    }
    let draws = &null[1..];
    let (v, k) = variance_scaled(draws);
    // `0 −` rather than negation, so that a zero z is +0.
    let past = 0.0 - v.mean_minus(libm::scalbn(null[0], -k), 0.0);
    Ok(past / v.sd(Ddof::Population))
}
