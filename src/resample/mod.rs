//! Resampling: draw-addressable, no-alloc index generation, the
//! [`NullDist`]/[`BootDist`] distribution accumulators, and a serial driver.
//! Worker pools, shared buffers and seed mixing are the caller's.
//!
//! **Ties.** Every permutation p-value counts the draws with `T ≥ T_0`, `T_0`
//! the observed statistic. Two draws that are equal on paper can differ in
//! their last bits, because each sums the data in its own order, and two that
//! are not can come out as the same f64.
//!
//! The tests of [`crate::htest`] bound the rounding of every draw. A draw
//! further from `T_0` than the two bounds together is on the side its f64 says.
//! For a closer one the data decide:
//!
//! - Values that are whole numbers of a decimal step (3.2 is 32 steps of 0.1;
//!   the step is `1/(m·10^d)`, `m` up to 12, `d` up to 15, with fewer than 2⁴³
//!   steps in any value) are taken as those whole numbers, so a typed 0.1 is
//!   exactly 0.1, from an f32 too. The two draws are then compared by exact
//!   sums, and a tie is a relative difference of at most 1e-28. [`crate::Ols`]
//!   has no exact comparison.
//! - Otherwise, and for `Ols`, a draw inside the bounds is a tie.
//!
//! [`NullDist`], [`p_fwe`] and [`min_p_value`] take a statistic they did not
//! compute. Given its rounding error, they tie two values no further apart than
//! the sum of their errors. Without it, a draw ties `T_0` when it is below it by
//! at most `max(1e-6·min(s, |T_0| + m), 100ε·|T_0|)`, with `s` the population sd
//! of the draws, `m` the 99th percentile of `|T|` (below 101 draws the second
//! largest), both over the finite draws with the observed one, and `ε = 2⁻⁵²`.
//! That is a guess. It takes distinct values closer than 1e-6 of the spread for
//! ties, which raises p. Where 99% of the draws or more tie, `s` and `m` are only
//! rounding, and draws that tie `T_0` on paper can count as distinct.
mod dist;
mod pvalue;
pub(crate) mod tie;

pub use dist::{BootDist, NullDist};
pub use pvalue::{min_p_value, null_z, p_fwe};

use crate::accum::Accumulator;
use crate::error::StatError;
use crate::linalg::check_len;
use crate::rng::{CommonStatsRng, STREAM_TAG_SIGNFLIP};
use alloc::vec::Vec;
use core::num::NonZeroU32;

/// Row-index resampling scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Scheme {
    /// Fisher–Yates shuffle of `0..n` — sampling without replacement.
    Permutation,
    /// `n` draws with replacement (case/pairs bootstrap).
    Bootstrap,
}

/// `n` as the `u32` the indices and the bounded draws use, or
/// [`StatError::TooLarge`] when it does not fit.
fn index_bound(n: usize) -> Result<u32, StatError> {
    u32::try_from(n).map_err(|_| StatError::TooLarge("resample: n must be <= u32::MAX"))
}

/// Fill `out` with the row indices for one resample draw, draw-addressable and
/// allocation-free.
///
/// Convention: **Permutation** is a Fisher–Yates shuffle of `0..n` (each of the
/// `n!` orderings equally likely); **Bootstrap** is `n` independent draws with
/// replacement from `0..n` (case/pairs bootstrap). Both source their randomness
/// from [`CommonStatsRng`] keyed by `(seed, draw_id)` via Lemire unbiased bounded
/// integers, so draw *k* is reproducible and 1-vs-N-thread invariant.
///
/// `scheme`: which resample. `n`: population/resample size. `draw_id`: the draw
/// index in `0..B`. `seed`: the run seed. `out`: caller-owned buffer that
/// receives the indices; **its length must equal `n`**.
///
/// Returns [`StatError::TooLarge`] when `n > u32::MAX` (the indices are
/// `u32`, and so is the bound the generator draws from), checked first;
/// [`StatError::MismatchedLengths`] when `out.len() != n`.
///
/// ```
/// use commonstats::resample::{gen_resample_indices, Scheme};
/// let mut idx = [0u32; 5];
/// gen_resample_indices(Scheme::Permutation, 5, 0, 42, &mut idx).unwrap();
/// let mut sorted = idx;
/// sorted.sort_unstable();
/// assert_eq!(sorted, [0, 1, 2, 3, 4]); // a permutation: every row exactly once
/// ```
pub fn gen_resample_indices(
    scheme: Scheme,
    n: usize,
    draw_id: u64,
    seed: u64,
    out: &mut [u32],
) -> Result<(), StatError> {
    let n32 = index_bound(n)?;
    check_len(n, 1, out.len())?;
    if n == 0 {
        return Ok(());
    }
    let mut rng = CommonStatsRng::new(seed, draw_id);
    match scheme {
        Scheme::Permutation => shuffle(n32, 1, &mut rng, out),
        Scheme::Bootstrap => {
            let bound = NonZeroU32::new(n32).expect("n >= 1 after the early return");
            for slot in out.iter_mut() {
                *slot = rng.bounded(bound);
            }
        }
    }
    Ok(())
}

/// Fill `out` with one sign-flip realization: `n` values in `{-1.0, +1.0}`,
/// draw-addressable and allocation-free.
///
/// Convention: subject `i` gets `-1.0` when bit `i & 31` of word `i / 32` of the
/// stream `CommonStatsRng::new_tagged(seed, draw_id, STREAM_TAG_SIGNFLIP)` is
/// set, `+1.0` otherwise — 32 independent fair signs per Philox word. The tag
/// keeps sign flips and row permutations of the same `draw_id` on disjoint
/// streams. Draw *k* is reproducible from `(seed, draw_id)` alone and is
/// 1-vs-N-thread invariant, like [`gen_resample_indices`]. `draw_id` is not
/// special-cased: a caller that wants the identity realization in its null
/// supplies it itself.
///
/// These are also Rademacher wild-bootstrap weights.
///
/// `n`: number of subjects/rows. `draw_id`: the draw index in `0..B`. `seed`:
/// the run seed. `out`: caller-owned buffer; **its length must equal `n`**.
///
/// Returns [`StatError::MismatchedLengths`] when `out.len() != n`.
///
/// ```
/// use commonstats::resample::gen_sign_flips;
/// let mut s = [0.0f64; 8];
/// gen_sign_flips(8, 0, 42, &mut s).unwrap();
/// assert!(s.iter().all(|&v| v == 1.0 || v == -1.0));
/// ```
pub fn gen_sign_flips(n: usize, draw_id: u64, seed: u64, out: &mut [f64]) -> Result<(), StatError> {
    check_len(n, 1, out.len())?;
    let mut rng = CommonStatsRng::new_tagged(seed, draw_id, STREAM_TAG_SIGNFLIP);
    // Words come from `fill_u32` one stack buffer at a time. 64 words are 16
    // Philox blocks, the widest step `fill_u32` generates at once; a shorter
    // request (n < 2048) is served block by block.
    let mut words = [0u32; 64];
    for block in out.chunks_mut(32 * words.len()) {
        let words = &mut words[..block.len().div_ceil(32)];
        rng.fill_u32(words);
        for (chunk, &word) in block.chunks_mut(32).zip(&*words) {
            for (i, slot) in chunk.iter_mut().enumerate() {
                // Without a branch: a random one is mispredicted half the time.
                *slot = f64::from_bits(1f64.to_bits() | u64::from((word >> i) & 1) << 63);
            }
        }
    }
    Ok(())
}

/// Row permutation of permutation-test draw `draw` into `out`: row `i` of the
/// shuffled data is row `out[i]` of the original (a gather,
/// `shuffled[i] = data[out[i]]`).
///
/// Convention: draw 0 is the identity, the observed data; draw `d ≥ 1` is
/// [`gen_resample_indices`]`(Scheme::Permutation, n, d, seed)`, a Fisher–Yates
/// shuffle on the published Philox stream keyed by `(seed, d)`. A test with
/// `n_perm` draws runs draws `0..n_perm`, so its p counts the observed
/// statistic once. `TableH::Independence` draws whole tables instead
/// ([`crate::Table::test`]).
///
/// `n`: number of rows. `draw`: the draw index. `seed`: the run seed. `out`:
/// caller-owned buffer, **its length must equal `n`**.
///
/// Returns [`StatError::TooLarge`] when `n > u32::MAX`, checked first;
/// [`StatError::MismatchedLengths`] when `out.len() != n`.
///
/// ```
/// use commonstats::resample::draw_permutation;
/// let mut idx = [0u32; 4];
/// draw_permutation(4, 0, 42, &mut idx).unwrap();
/// assert_eq!(idx, [0, 1, 2, 3]); // draw 0: the observed order
/// ```
pub fn draw_permutation(n: usize, draw: u64, seed: u64, out: &mut [u32]) -> Result<(), StatError> {
    draw_split(n, 1, draw, seed, out)
}

/// [`draw_permutation`] for a caller that reads only which rows are among the first `first` of `out`:
/// the shuffle settles the places from the end on, so it can stop there. `out[first..]` is that of the
/// full shuffle.
pub(crate) fn draw_split(
    n: usize,
    first: usize,
    draw: u64,
    seed: u64,
    out: &mut [u32],
) -> Result<(), StatError> {
    let n32 = index_bound(n)?;
    check_len(n, 1, out.len())?;
    if draw != 0 {
        shuffle(n32, first as u32, &mut CommonStatsRng::new(seed, draw), out);
        return Ok(());
    }
    for (i, slot) in (0..n32).zip(out.iter_mut()) {
        *slot = i;
    }
    Ok(())
}

/// `0..n` into `out`, then a Fisher–Yates shuffle from the last place down to place `first`.
fn shuffle(n: u32, first: u32, rng: &mut CommonStatsRng, out: &mut [u32]) {
    for (i, slot) in (0..n).zip(out.iter_mut()) {
        *slot = i;
    }
    for i in (first..n).rev() {
        let j = rng.bounded(NonZeroU32::MIN.saturating_add(i)) as usize;
        out.swap(i as usize, j);
    }
}

/// Draw count `B` and enumeration flag of a sign-flip run of `n` subjects
/// asked for `n_perm` draws: `(2ⁿ, true)` when `n < 64` and `2ⁿ ≤ n_perm`
/// (every sign pattern once, draws `0..2ⁿ` of [`draw_sign_flips`] with
/// `exact = true`), else `(n_perm, false)` (random draws). The rule of
/// [`crate::Method::Permutation`]'s sign flips.
///
/// ```
/// use commonstats::resample::sign_flip_draws;
/// assert_eq!(sign_flip_draws(3, 9999), (8, true));
/// assert_eq!(sign_flip_draws(20, 9999), (9999, false));
/// ```
pub fn sign_flip_draws(n: usize, n_perm: u64) -> (u64, bool) {
    if n < 64 && (1u64 << n) <= n_perm {
        (1u64 << n, true)
    } else {
        (n_perm, false)
    }
}

/// Signs of sign-flip draw `draw` into `out`: `out[i]` multiplies subject
/// `i` (`+1.0` kept, `-1.0` flipped).
///
/// Convention, `exact = false`: draw 0 is the identity (all `+1.0`); draw
/// `d ≥ 1` is [`gen_sign_flips`]`(n, d, seed)`, sampling with replacement from
/// the `2ⁿ` sign patterns (a repeated pattern is a valid draw). `exact = true`:
/// the draw id is the pattern, subject `i` flipped when bit `i` of `draw` is
/// set, so draws `0..2ⁿ` enumerate every pattern once and `seed` is not used.
/// [`sign_flip_draws`] gives the rule for when a test enumerates.
///
/// `n`: number of subjects. `draw`: the draw index (`< 2ⁿ` when `exact`).
/// `seed`: the run seed. `exact`: enumerate (see above). `out`: caller-owned
/// buffer, **its length must equal `n`**.
///
/// Returns [`StatError::MismatchedLengths`] when `out.len() != n`;
/// [`StatError::DomainError`] when `exact` and `n ≥ 64` or `draw ≥ 2ⁿ`.
///
/// ```
/// use commonstats::resample::draw_sign_flips;
/// let mut s = [0.0f64; 3];
/// draw_sign_flips(3, 5, 42, true, &mut s).unwrap();
/// assert_eq!(s, [-1.0, 1.0, -1.0]); // 5 = 0b101: subjects 0 and 2 flipped
/// ```
pub fn draw_sign_flips(
    n: usize,
    draw: u64,
    seed: u64,
    exact: bool,
    out: &mut [f64],
) -> Result<(), StatError> {
    check_len(n, 1, out.len())?;
    if exact {
        if n >= 64 || draw >> n != 0 {
            return Err(StatError::DomainError(
                "draw_sign_flips: exact needs n < 64 and draw < 2^n",
            ));
        }
        for (i, s) in out.iter_mut().enumerate() {
            *s = f64::from_bits(1f64.to_bits() | ((draw >> i) & 1) << 63);
        }
    } else if draw == 0 {
        out.fill(1.0);
    } else {
        gen_sign_flips(n, draw, seed, out)?;
    }
    Ok(())
}

/// Serial driver: run `b` resample draws, call `statistic` on each and fold the
/// scalar result into `dist`.
///
/// One index buffer is reused across draws, so index memory is flat in `b`. Each
/// draw is keyed by `(seed, draw_id)`, so a parallel driver over the same draw ids
/// gets the same set of values.
///
/// Draws are numbered `1..=b`, the random draws of a permutation test (whose
/// draw 0 is the identity, see [`draw_permutation`]); the identity itself is
/// not run. So with [`NullDist`]'s p rule `(count + 1)/(b + 1)`, `run_serial`
/// with `b` draws gives the p of a permutation test with `n_perm = b + 1` and
/// the same seed, except for `TableH::Independence`, which draws whole tables
/// ([`crate::Table::test`]). `Scheme::Bootstrap` uses the same numbering.
///
/// `statistic(base, idx)` is supplied by the caller: `base` is the
/// immutable column set, `idx` the current draw's row indices; it returns the
/// per-draw scalar.
///
/// `dist` is constructed and owned by the caller (e.g. `NullDist::new(observed,
/// side)` or `BootDist::new(level)`).
///
/// Returns [`StatError::DomainError`] when `b == 0`, and
/// [`StatError::TooLarge`] when `n > u32::MAX` or the `4·n` bytes of indices
/// cannot be allocated.
///
/// ```
/// use commonstats::Sidedness;
/// use commonstats::resample::{run_serial, NullDist, Scheme};
/// use commonstats::accum::Accumulator; // brings `finalize` into scope
/// // Permutation test that the mean of one column exceeds a fixed reference.
/// let data = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
/// let base: &[&[f64]] = &[&data];
/// let stat = |b: &[&[f64]], idx: &[u32]| {
///     let col = b[0];
///     idx.iter().map(|&i| col[i as usize]).sum::<f64>() / idx.len() as f64
/// };
/// let observed = stat(base, &[0, 1, 2, 3, 4, 5]); // mean on the identity index
/// let mut dist = NullDist::new(observed, Sidedness::Greater);
/// run_serial(Scheme::Permutation, base, data.len(), 200, 7, stat, &mut dist).unwrap();
/// let p = dist.finalize();
/// assert!(p > 0.0 && p <= 1.0);
/// ```
pub fn run_serial<D, F>(
    scheme: Scheme,
    base: &[&[f64]],
    n: usize,
    b: u64,
    seed: u64,
    statistic: F,
    dist: &mut D,
) -> Result<(), StatError>
where
    D: Accumulator<Item = f64>,
    F: Fn(&[&[f64]], &[u32]) -> f64,
{
    if b == 0 {
        return Err(StatError::DomainError("run_serial: B must be >= 1"));
    }
    // Before the allocation: an `n` past u32::MAX would ask for ≥ 16 GiB first.
    index_bound(n)?;
    let mut idx = Vec::new();
    idx.try_reserve_exact(n)
        .map_err(|_| StatError::TooLarge("run_serial: n indices do not fit in memory"))?;
    idx.resize(n, 0u32);
    for draw_id in 1..=b {
        gen_resample_indices(scheme, n, draw_id, seed, &mut idx)?;
        dist.update(statistic(base, &idx));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Sidedness;
    use alloc::vec;

    #[test]
    fn permutation_is_a_valid_permutation() {
        let n = 50;
        for draw_id in 0..20 {
            let mut idx = vec![0u32; n];
            gen_resample_indices(Scheme::Permutation, n, draw_id, 123, &mut idx).unwrap();
            let mut sorted = idx.clone();
            sorted.sort_unstable();
            assert_eq!(
                sorted,
                (0..n as u32).collect::<Vec<_>>(),
                "draw {draw_id} not a permutation"
            );
        }
    }

    #[test]
    fn split_holds_the_rows_of_the_permutation() {
        for n in [1, 2, 7, 300] {
            for first in [1, n / 2, n] {
                for draw in [0, 1, 50] {
                    let (mut all, mut part) = (vec![0u32; n], vec![0u32; n]);
                    draw_permutation(n, draw, 9, &mut all).unwrap();
                    draw_split(n, first, draw, 9, &mut part).unwrap();
                    all[..first].sort_unstable();
                    part[..first].sort_unstable();
                    assert_eq!(all, part, "{n} {first} {draw}");
                }
            }
        }
    }

    #[test]
    fn bootstrap_indices_in_range_and_has_replacement() {
        let n = 40;
        let mut idx = vec![0u32; n];
        gen_resample_indices(Scheme::Bootstrap, n, 0, 9, &mut idx).unwrap();
        assert!(idx.iter().all(|&i| (i as usize) < n));
        // With replacement: over n draws from n rows, collisions are near-certain.
        let distinct: std::collections::HashSet<u32> = idx.iter().copied().collect();
        assert!(
            distinct.len() < n,
            "bootstrap of n from n should repeat some rows"
        );
    }

    // Published streams, seed 77, draw 5: a change here changes every fixed-seed
    // p-value and CI.
    #[test]
    fn published_streams_known_answers() {
        let mut idx = [0u32; 10];
        gen_resample_indices(Scheme::Permutation, 10, 5, 77, &mut idx).unwrap();
        assert_eq!(idx, [2, 4, 5, 9, 3, 8, 7, 0, 1, 6]);
        gen_resample_indices(Scheme::Bootstrap, 10, 5, 77, &mut idx).unwrap();
        assert_eq!(idx, [6, 1, 1, 0, 1, 6, 2, 6, 3, 5]);
        let mut s = [0.0f64; 12];
        gen_sign_flips(12, 5, 77, &mut s).unwrap();
        assert_eq!(s, [1., -1., 1., 1., -1., -1., -1., 1., 1., 1., -1., -1.]);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn n_past_u32_range_errors() {
        // Indices are u32: n = 2³² cannot be indexed, and its u32 cast would be 0.
        assert!(matches!(
            gen_resample_indices(Scheme::Bootstrap, u32::MAX as usize + 1, 0, 1, &mut []),
            Err(StatError::TooLarge(_))
        ));
    }

    #[test]
    fn length_mismatch_errors() {
        let mut idx = vec![0u32; 4];
        assert_eq!(
            gen_resample_indices(Scheme::Bootstrap, 5, 0, 1, &mut idx),
            Err(StatError::MismatchedLengths { a: 5, b: 4 }),
        );
    }

    #[test]
    fn run_serial_b_zero_errors() {
        let data = [1.0, 2.0, 3.0];
        let base: &[&[f64]] = &[&data];
        let mut dist = NullDist::new(2.0, Sidedness::Greater);
        let stat = |b: &[&[f64]], idx: &[u32]| b[0][idx[0] as usize];
        assert!(matches!(
            run_serial(Scheme::Permutation, base, 3, 0, 1, stat, &mut dist),
            Err(StatError::DomainError(_)),
        ));
    }

    // run_serial is exactly the loop over draw ids 1..=B of gen_resample_indices
    // (the contract a parallel driver is checked against).
    #[test]
    fn run_serial_is_the_draw_loop() {
        let data = [3.0, 9.0, 1.0, 7.0, 4.0, 8.0];
        let base: &[&[f64]] = &[&data];
        let stat =
            |b: &[&[f64]], idx: &[u32]| (b[0][idx[0] as usize] + b[0][idx[1] as usize]) / 2.0;
        let observed = stat(base, &[0, 1, 2, 3, 4, 5]); // 6.0, not permutation-invariant
        let (b, seed) = (200u64, 3u64);
        let mut got = NullDist::new(observed, Sidedness::Greater);
        run_serial(
            Scheme::Permutation,
            base,
            data.len(),
            b,
            seed,
            stat,
            &mut got,
        )
        .unwrap();
        let mut want = NullDist::new(observed, Sidedness::Greater);
        let mut idx = [0u32; 6];
        for draw_id in 1..=b {
            gen_resample_indices(Scheme::Permutation, data.len(), draw_id, seed, &mut idx).unwrap();
            want.update(stat(base, &idx));
        }
        assert_eq!(got.finalize(), want.finalize());
        assert!(got.finalize() < 1.0);
    }

    #[test]
    fn sign_flips_length_mismatch_errors() {
        let mut out = vec![0.0f64; 4];
        assert_eq!(
            gen_sign_flips(5, 0, 1, &mut out),
            Err(StatError::MismatchedLengths { a: 5, b: 4 }),
        );
    }

    // Bit `i & 31` of word `i / 32` — pinned so the fixture layout never drifts.
    // n > 2048 crosses the 64-word `fill_u32` chunk.
    #[test]
    fn sign_flips_use_one_bit_per_subject() {
        let n = 4200;
        let mut out = vec![0.0f64; n];
        gen_sign_flips(n, 2, 5, &mut out).unwrap();
        let mut rng = CommonStatsRng::new_tagged(5, 2, crate::rng::STREAM_TAG_SIGNFLIP);
        let words: Vec<u32> = (0..n.div_ceil(32)).map(|_| rng.next_u32()).collect();
        for (i, &s) in out.iter().enumerate() {
            let bit = (words[i / 32] >> (i & 31)) & 1;
            assert_eq!(s, if bit == 1 { -1.0 } else { 1.0 }, "subject {i}");
        }
    }

    // Bootstrap CI of the mean brackets the data mean (the bootstrap distribution
    // of the sample mean is centred on it).
    #[test]
    fn run_serial_bootstrap_ci_brackets_mean() {
        let data = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        let base: &[&[f64]] = &[&data];
        let mean = data.iter().sum::<f64>() / data.len() as f64; // 5.0
        let stat = |b: &[&[f64]], idx: &[u32]| {
            idx.iter().map(|&i| b[0][i as usize]).sum::<f64>() / idx.len() as f64
        };
        let mut dist = BootDist::new(0.95).unwrap();
        run_serial(
            Scheme::Bootstrap,
            base,
            data.len(),
            2000,
            1,
            stat,
            &mut dist,
        )
        .unwrap();
        let ci = dist.finalize();
        assert!(
            ci.lower < mean && mean < ci.upper,
            "CI {:?} must bracket {mean}",
            ci
        );
    }
}
