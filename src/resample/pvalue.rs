//! p-values read off stored permutation nulls: the FWE p from a null of
//! per-draw maxima, the min-p combination of several nulls, and the z of the
//! observed statistic against its null.
use crate::error::StatError;
use crate::math;
use alloc::vec::Vec;

/// Single-step max-statistic FWE p-values (Westfall & Young 1993):
/// `p_j = #{b : null_max[b] ≥ stat[j]} / B`, `B = null_max.len()`.
///
/// Convention: both inputs are already oriented by the caller, larger more
/// extreme (a two-sided test passes `|t|`). With `null_max` holding the
/// observed draw, as a permutation run's draw 0 does, every p is at least
/// `1/B`. A NaN in `null_max` counts as extreme, whatever its sign bit; a NaN
/// `stat[j]` gives `p_j = 1` (the NaN rule of [`crate::Method::Permutation`]).
/// Cost `O(B log B + V log B)`: a sorted copy of the numbers of `null_max`,
/// then one binary search per `stat[j]`. Without NaN, the same arithmetic as
/// neurostats's max-t and max-TFCE p.
///
/// `null_max`: per-draw maxima in any order, `B ≥ 1`. `stat`: the observed
/// statistics, any length `V`. Returns `V` p-values in `[1/B, 1]`.
///
/// # Errors
/// [`StatError::DomainError`] if `null_max` is empty.
///
/// ```
/// use commonstats::resample::p_fwe;
/// let p = p_fwe(&[0.5, 2.0, 1.0, 3.0], &[2.0, 3.0, 0.0]).unwrap();
/// assert_eq!(p, [0.5, 0.25, 1.0]);
/// ```
pub fn p_fwe(null_max: &[f64], stat: &[f64]) -> Result<Vec<f64>, StatError> {
    if null_max.is_empty() {
        return Err(StatError::DomainError("p_fwe: null_max is empty"));
    }
    Ok(count_at_least(null_max, stat.iter().copied()))
}

/// `#{b : null[b] ≥ t} / B` for each `t` of `tested`, a NaN of `null`
/// counted for every `t` and a NaN `t` counting all of `null`. The NaNs are
/// counted apart because a run-time NaN (`0.0/0.0` on x86-64) has its sign
/// bit set, which `total_cmp` sorts before every number.
fn count_at_least(null: &[f64], tested: impl Iterator<Item = f64>) -> Vec<f64> {
    let mut sorted: Vec<f64> = null.iter().copied().filter(|x| !x.is_nan()).collect();
    sorted.sort_unstable_by(f64::total_cmp);
    let nan = (null.len() - sorted.len()) as f64;
    let b = null.len() as f64;
    tested
        .map(|t| {
            if t.is_nan() {
                return 1.0;
            }
            (nan + (sorted.len() - sorted.partition_point(|&m| m < t)) as f64) / b
        })
        .collect()
}

/// Min-p combination of `K` permutation nulls drawn with the same draws
/// (same seed, draw count and units): one p for the strongest of the `K`
/// tests, the multiplicity over the `K` corrected exactly.
///
/// Convention: each null `s_k` holds one statistic per draw in draw order,
/// draw 0 the observed data, larger more extreme. Per null and draw,
/// `p_k(b) = #{b' : s_k(b') ≥ s_k(b)} / B`, a NaN `s_k(b')` counted as in
/// [`p_fwe`]; a NaN shuffled draw (`b ≥ 1`) is extreme, `p_k(b) = 0`, and a
/// NaN observed draw gives `p_k(0) = 1`; `m(b) = min_k p_k(b)`; the result is `#{b : m(b) ≤ m(0)} / B`. With
/// `K = 1` it is `p_1(0)`. The nulls must be aligned draw by draw. Cost
/// `O(K·B log B)`. Checked against a direct `O(K·B²)` count
/// (`tests/multi_oracle.rs`). neurostats's `min_p_value` with the same rule.
///
/// `nulls`: `K ≥ 1` slices, each of length `B ≥ 1`. Returns p in `[1/B, 1]`.
///
/// # Errors
/// [`StatError::DomainError`] if `nulls` or its first null is empty;
/// [`StatError::MismatchedLengths`] if a null's length differs from the
/// first's.
///
/// ```
/// use commonstats::resample::min_p_value;
/// // One null: the observed draw's own permutation p, 2 of 4 draws ≥ 3.0.
/// assert_eq!(min_p_value(&[&[3.0, 1.0, 4.0, 2.0]]).unwrap(), 0.5);
/// ```
pub fn min_p_value(nulls: &[&[f64]]) -> Result<f64, StatError> {
    let empty = StatError::DomainError("min_p_value: no nulls, or an empty null");
    let first = nulls.first().ok_or(empty.clone())?;
    let b = first.len();
    if b == 0 {
        return Err(empty);
    }
    if let Some(bad) = nulls.iter().find(|s| s.len() != b) {
        return Err(StatError::MismatchedLengths { a: b, b: bad.len() });
    }
    let mut m = alloc::vec![f64::INFINITY; b];
    for s in nulls {
        let p = count_at_least(s, s.iter().copied());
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
/// (`tests/fixtures/multi.json`). A NaN in `null` gives NaN, as numpy; a zero
/// sd gives ±∞, or NaN when `s_0` equals the mean.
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
    let n = draws.len() as f64;
    let mean = draws.iter().sum::<f64>() / n;
    let var = draws.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n;
    Ok((null[0] - mean) / math::sqrt(var))
}
