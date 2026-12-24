//! Counter-based randomness source. Draw *k*'s words are a pure function of
//! `(seed, draw_id)` with no stored state, so results are the same for any
//! thread count.
//!
//! The Philox4x32-10 counter-based PRNG (Random123) comes from `rand_philox`;
//! [`CommonStatsRng`] is the draw-addressable adaptation (the within-draw
//! position and the draw id are encoded into the Philox counter, not a streaming
//! state); [`CommonStatsRng::bounded`] is the Lemire unbiased `[0, n)` integer the
//! resample index path needs.
//! Uniform floats in (0, 1) need the `dist` feature.
//!
//! The samplers of the `dist` feature draw from any [`RandomSource`]:
//! [`CommonStatsRng`], a user's own type, or any other generator through
//! [`from_fn`]. Only [`CommonStatsRng`] carries the `(seed, draw_id)`
//! reproducibility contract, and the resampling functions use it alone.

#[cfg(feature = "dist")]
use crate::math::{count_f64, pow2};
use core::num::NonZeroU32;
use rand_philox::Philox;

/// Domain-separation tag XOR'd into `draw_id` so the resample stream never
/// collides with the other tagged streams (sign flips, the RLRT null,
/// simulated responses).
/// The bytes spell `RESAMPLE`.
pub const STREAM_TAG_RESAMPLE: u64 = 0x5245_5341_4D50_4C45;

/// Domain-separation tag for the sign-flip stream ([`gen_sign_flips`]) so sign
/// flips and row permutations of the same `draw_id` never share random bits.
/// The bytes spell `SIGNFLIP`.
///
/// [`gen_sign_flips`]: crate::resample::gen_sign_flips
pub const STREAM_TAG_SIGNFLIP: u64 = 0x5349_474E_464C_4950;

/// Domain-separation tag for a caller that simulates the null distribution of
/// the exact restricted likelihood-ratio test, so its draws never share random
/// bits with the resample or sign-flip streams of the same `draw_id`. The bytes spell
/// `RLRTNULL`.
pub const STREAM_TAG_RLRT: u64 = 0x524C_5254_4E55_4C4C;

/// Domain-separation tag for simulated responses (draws from a fitted or
/// assumed model), so they never share random bits with the resampling indices
/// of the same `(seed, draw_id)`. The bytes spell `SIMULATE`.
pub const STREAM_TAG_SIMULATE: u64 = 0x5349_4D55_4C41_5445;

/// Draw-addressable Philox RNG: the crate's resampling randomness surface.
///
/// Unlike a streaming PRNG, every word is a pure function of `(seed, draw_id,
/// within-draw position)` with no carried entropy — re-running draw *k* with the
/// same `(seed, draw_id)` reproduces it exactly, independent of how many draws
/// ran before it or on which thread. The key is `splitmix64(seed)`, so
/// low-entropy standalone seeds (0, 1, 2, …) still give well-separated streams;
/// the counter carries `(position_block, draw_id ^ tag)`, tag
/// `STREAM_TAG_RESAMPLE` by default, so distinct draws are independent Philox
/// sub-streams. Yields `u32` words and Lemire unbiased bounded integers; with
/// the `dist` feature, also open-interval uniform floats in `(0, 1)`
/// (`uniform`, `uniform52`).
#[derive(Debug, Clone)]
pub struct CommonStatsRng {
    inner: Philox,
}

impl CommonStatsRng {
    /// Open the word stream for one resample draw, keyed by `(seed, draw_id)`.
    ///
    /// `seed`: the run seed, any `u64` (mixed internally). `draw_id`: the draw
    /// index in `0..B`; XOR'd with [`STREAM_TAG_RESAMPLE`] for domain separation.
    /// Equals `new_tagged(seed, draw_id, STREAM_TAG_RESAMPLE)`.
    pub fn new(seed: u64, draw_id: u64) -> Self {
        Self::new_tagged(seed, draw_id, STREAM_TAG_RESAMPLE)
    }

    /// [`new`](Self::new) with an explicit domain-separation `tag` XOR'd into
    /// `draw_id` — one of the `STREAM_TAG_*` constants. Streams with different
    /// tags and the same `(seed, draw_id)` are independent Philox sub-streams.
    pub fn new_tagged(seed: u64, draw_id: u64, tag: u64) -> Self {
        // Key = splitmix64(seed); the within-draw block index lands in counter
        // words 0–1 and `draw_id ^ tag` (the Philox stream) in words 2–3.
        Self {
            inner: Philox::from_u64_seed_stream(seed, draw_id ^ tag),
        }
    }

    /// Next pseudo-random 32-bit word in this draw's stream.
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        self.inner.next_u32()
    }

    /// Fill `dest` with the next `dest.len()` words of this draw's stream:
    /// exactly the words, and the end state, of `dest.len()` calls to
    /// [`next_u32`](Self::next_u32), generated several Philox blocks at a time.
    #[inline]
    pub fn fill_u32(&mut self, dest: &mut [u32]) {
        self.inner.fill_u32(dest);
    }

    /// Unbiased uniform integer in `[0, n)` via Lemire's method (no modulo bias,
    /// unlike `floor(uniform * n)`). Draws extra words only in the rare rejection
    /// zone, so it stays integer-only and reproducible. `n == 1` returns 0; the type
    /// rules out 0.
    ///
    /// Lemire (2019), "Fast Random Integer Generation in an Interval".
    #[inline]
    pub fn bounded(&mut self, n: NonZeroU32) -> u32 {
        self.inner.bounded(n)
    }
}

#[cfg(feature = "dist")]
impl CommonStatsRng {
    /// Open-interval uniform in `(0, 1)`.
    ///
    /// Returns `(word + 0.5) / 2^32` for a fresh 32-bit Philox word, so the
    /// result is centered in its bucket and never lands exactly on `0` or `1`.
    /// The open interval is required because `ContinuousCdf::quantile(0)` /
    /// `quantile(1)` may be `±∞`, and inverse-CDF sampling feeds this value
    /// straight into `quantile`.
    ///
    /// # Returns
    /// A `f64` strictly inside `(0, 1)`.
    #[inline]
    pub fn uniform(&mut self) -> f64 {
        uniform(self)
    }

    /// Open-interval uniform in `(0, 1)` with 52 random bits, for samplers
    /// whose output resolves finer than `uniform`'s 2⁻³² grid.
    ///
    /// Returns `(x + 0.5) / 2^52` for `x` the 32 bits of one fresh Philox word
    /// followed by the top 20 bits of the next: the odd multiples of 2⁻⁵³,
    /// each exact in f64, so the result lies in `[2⁻⁵³, 1 − 2⁻⁵³]`. Consumes
    /// two words.
    ///
    /// # Returns
    /// A `f64` strictly inside `(0, 1)`.
    #[inline]
    pub fn uniform52(&mut self) -> f64 {
        uniform52(self)
    }
}

/// A source of random words: what the samplers of the `dist` feature draw from.
///
/// Every bit of every word must be random and uniform. The samplers use
/// separate bits of one word for separate choices, so a weak bit skews the
/// draws, and a source stuck on one value can make a rejection sampler loop
/// forever.
///
/// A draw is a fixed function of the words it reads. Whether it can be
/// reproduced is then up to the source: only [`CommonStatsRng`] carries the
/// `(seed, draw_id)` contract.
///
/// Implement it on your own type, or wrap a generator with [`from_fn`].
pub trait RandomSource {
    /// Next 32 random bits.
    fn next_u32(&mut self) -> u32;

    /// Next 64 random bits. By default two [`next_u32`](Self::next_u32) words,
    /// the first in the low half.
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let lo = u64::from(self.next_u32());
        lo | (u64::from(self.next_u32()) << 32)
    }
}

impl RandomSource for CommonStatsRng {
    #[inline]
    fn next_u32(&mut self) -> u32 {
        self.inner.next_u32()
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.inner.next_u64()
    }
}

/// A [`RandomSource`] over a closure; made by [`from_fn`].
pub struct FromFn<F>(F);

/// A [`RandomSource`] from any generator of 64-bit words:
/// `from_fn(|| small_rng.next_u64())`.
///
/// `f`: returns 64 random bits per call, all of them random. `next_u64` is one
/// call, `next_u32` the low 32 bits of one call.
///
/// The bridge exists because Rust's orphan rule stops you from implementing
/// [`RandomSource`] on another crate's type. Do not cast a 32-bit generator to
/// `u64` here: the upper half would be 0 and the draws wrong. Wrap it in your
/// own type and implement [`RandomSource::next_u32`].
pub fn from_fn<F: FnMut() -> u64>(f: F) -> FromFn<F> {
    FromFn(f)
}

impl<F: FnMut() -> u64> RandomSource for FromFn<F> {
    #[inline]
    fn next_u32(&mut self) -> u32 {
        (self.0)() as u32
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        (self.0)()
    }
}

/// [`CommonStatsRng::uniform`] on any source.
#[cfg(feature = "dist")]
#[inline]
pub(crate) fn uniform<R: RandomSource + ?Sized>(rng: &mut R) -> f64 {
    plus_half(rng.next_u32().into()) * (1.0 / 4_294_967_296.0)
}

/// [`CommonStatsRng::uniform52`] on any source.
#[cfg(feature = "dist")]
#[inline]
pub(crate) fn uniform52<R: RandomSource + ?Sized>(rng: &mut R) -> f64 {
    let hi = rng.next_u32() as u64;
    let lo = rng.next_u32() as u64;
    plus_half((hi << 20) | (lo >> 12)) * TWO_M52
}

/// Tail-resolving uniform: one 64-bit word `W` mapped to `(upper, u)` with
/// `u = (m + ½)·2⁻⁶⁴` for a 63-bit `m`, so `u` lies in `[2⁻⁶⁵, ½]` and carries
/// 53 significant bits (`m` rounds to f64 above 2⁵³).
///
/// The top bit of `W` picks the half. The caller maps `u` through `quantile` when `upper` is
/// `false` and through `isf` when it is `true`, so both tails keep full relative precision and
/// the draw stays non-decreasing in `W`.
#[cfg(feature = "dist")]
#[inline]
pub(crate) fn tail_uniform<R: RandomSource + ?Sized>(rng: &mut R) -> (bool, f64) {
    tail_uniform_of(rng.next_u64())
}

/// `(false, u)`, or near 1 `(true, 1 − u)`, for inversion by summing a pmf: one word on
/// [`uniform`]'s grid, and within 2⁻¹⁰ of 0 or 1 (1 draw in 512) a second word
/// splits its cell, so both ends resolve to 2⁻⁶⁵. A cell keeps its probability, so the law is
/// exact; a probability `P` inside is off by at most 2⁻³²/`P`, 2.4e-7, relative.
#[cfg(feature = "dist")]
#[inline]
pub(crate) fn uniform_fine_ends<R: RandomSource + ?Sized>(rng: &mut R) -> (bool, f64) {
    let w = rng.next_u32();
    if w.wrapping_add(1 << 22) < 1 << 23 {
        split_cell(rng, w)
    } else {
        (false, plus_half(w.into()) * (1.0 / 4_294_967_296.0))
    }
}

#[cfg(feature = "dist")]
#[cold]
#[inline(never)]
fn split_cell<R: RandomSource + ?Sized>(rng: &mut R, w: u32) -> (bool, f64) {
    tail_uniform_of(u64::from(w) << 32 | u64::from(rng.next_u32()))
}

/// 2⁻⁵².
#[cfg(feature = "dist")]
pub(crate) const TWO_M52: f64 = f64::EPSILON;

/// 2⁻⁶⁴.
#[cfg(feature = "dist")]
const TWO_M64: f64 = pow2(-64);

/// `m + ½`, exact, for `m < 2⁵²`: the bits of `2⁵² + m`, less `2⁵² − ½`. Not `m as f64 + 0.5`: on
/// x86 that is `cvtsi2sd`, which also waits for the old value of its register, here the last draw.
#[cfg(feature = "dist")]
#[inline(always)]
pub(crate) fn plus_half(m: u64) -> f64 {
    const TWO52: f64 = pow2(52);
    f64::from_bits(TWO52.to_bits() | m) - (TWO52 - 0.5)
}

/// A uniform in `[2⁻⁶⁴, 1]` from one 64-bit word: `(w + 1)·2⁻⁶⁴`. Resolves 2⁻⁶⁴ near 0
/// and 2⁻⁵³ near 1 (`w + 1` rounds to f64 above 2⁵³), so `−ln u` is finite and reaches
/// `64·ln 2 ≈ 44.36`.
#[cfg(feature = "dist")]
#[inline]
pub(crate) fn uniform64_of(w: u64) -> f64 {
    // `w as f64 + 1.0` rounds at most twice (to nearest); `u64::MAX` gives exactly 2⁶⁴ and `u = 1`.
    (w as f64 + 1.0) * TWO_M64
}

/// The mapping behind [`tail_uniform`], on an explicit word.
#[cfg(feature = "dist")]
#[inline]
pub(crate) fn tail_uniform_of(w: u64) -> (bool, f64) {
    let upper = w >> 63 == 1;
    // The complement in the upper half keeps `isf(u)` rising as `w` rises.
    let m = if upper { !w } else { w } & (u64::MAX >> 1);
    (upper, (count_f64(m as i64) + 0.5) * TWO_M64)
}

#[cfg(test)]
mod tests {
    use super::*;

    // The CommonStats part of the stream contract: each tag is its documented
    // byte spelling, and `new_tagged` is Philox stream `draw_id ^ tag` of the seed
    // (layout, splitmix key and block function are rand_philox's, pinned there).
    #[test]
    fn stream_tags_spell_their_names_and_select_the_philox_stream() {
        let (seed, draw_id) = (42u64, 0x0123_4567_89ab_cdef_u64);
        for (tag, spelling) in [
            (STREAM_TAG_RESAMPLE, *b"RESAMPLE"),
            (STREAM_TAG_SIGNFLIP, *b"SIGNFLIP"),
            (STREAM_TAG_RLRT, *b"RLRTNULL"),
            (STREAM_TAG_SIMULATE, *b"SIMULATE"),
        ] {
            assert_eq!(tag.to_be_bytes(), spelling);
            let mut got = if tag == STREAM_TAG_RESAMPLE {
                CommonStatsRng::new(seed, draw_id) // `new` is the RESAMPLE stream
            } else {
                CommonStatsRng::new_tagged(seed, draw_id, tag)
            };
            let mut want = Philox::from_u64_seed_stream(seed, draw_id ^ tag);
            for _ in 0..8 {
                assert_eq!(got.next_u32(), want.next_u32());
            }
        }
    }

    // `uniform52` is `(x + 0.5)/2⁵²` for `x` = first word ‖ top 20 bits of the
    // second, and takes exactly two words.
    #[cfg(feature = "dist")]
    #[test]
    fn uniform52_bits_and_word_count() {
        let mut words = CommonStatsRng::new(9, 4);
        let mut rng = CommonStatsRng::new(9, 4);
        for _ in 0..10_000 {
            let (w0, w1) = (words.next_u32() as u64, words.next_u32() as u64);
            let x = (w0 << 20) | (w1 >> 12);
            let u = rng.uniform52();
            assert_eq!(u, (x as f64 + 0.5) / 4_503_599_627_370_496.0);
            assert!(u > 0.0 && u < 1.0, "uniform52 out of (0,1): {u}");
        }
        assert_eq!(rng.next_u32(), words.next_u32(), "word count differs");
    }

    // The tail uniform at its edges: halves, exact end values, and the first exact step.
    #[cfg(feature = "dist")]
    #[test]
    fn tail_uniform_edges() {
        let two_m65 = 2f64.powi(-65);
        assert_eq!(tail_uniform_of(0), (false, two_m65));
        assert_eq!(tail_uniform_of(u64::MAX), (true, two_m65));
        assert_eq!(tail_uniform_of((1 << 63) - 1), (false, 0.5));
        assert_eq!(tail_uniform_of(1 << 63), (true, 0.5));
        assert_eq!(tail_uniform_of(1), (false, 1.5 * 2f64.powi(-64)));
    }

    // `uniform_fine_ends` stays in the cell of its first word, and only near 0 and 1 takes a second.
    #[cfg(feature = "dist")]
    #[test]
    fn uniform_fine_ends_splits_the_outer_cells() {
        let (mut rng, mut words) = (CommonStatsRng::new(3, 0), CommonStatsRng::new(3, 0));
        let mut split = 0;
        for _ in 0..100_000 {
            let (end, u) = uniform_fine_ends(&mut rng);
            let x = if end { 1.0 - u } else { u };
            let mid = (f64::from(words.next_u32()) + 0.5) * 2f64.powi(-32);
            assert!((x - mid).abs() <= 2f64.powi(-33), "{x} {mid}");
            assert_eq!(end, mid > 1.0 - 2f64.powi(-10));
            if end || mid < 2f64.powi(-10) {
                words.next_u32();
                split += 1;
            }
        }
        assert!((130..260).contains(&split), "{split}");
        assert_eq!(rng.next_u32(), words.next_u32());
    }

    // `uniform64_of` at its edges; `next_u64` is `lo | hi << 32` of two `next_u32` words.
    #[cfg(feature = "dist")]
    #[test]
    fn uniform64_edges_and_next_u64_words() {
        let two_m64 = 2f64.powi(-64);
        assert_eq!(uniform64_of(0), two_m64);
        assert_eq!(uniform64_of(1), 2.0 * two_m64);
        assert_eq!(uniform64_of(u64::MAX), 1.0);
        let mut rng = CommonStatsRng::new(5, 2);
        let mut words = rng.clone();
        for _ in 0..10_000 {
            let (lo, hi) = (words.next_u32() as u64, words.next_u32() as u64);
            assert_eq!(rng.next_u64(), lo | (hi << 32));
        }
        assert_eq!(rng.next_u32(), words.next_u32(), "word count differs");
    }

    // Ordering key `(upper, ±u)` never decreases as `W` rises, so any increasing inverse CDF of it
    // is non-decreasing in `W`; and `tail_uniform` takes exactly two words.
    #[cfg(feature = "dist")]
    #[test]
    fn tail_uniform_monotone_and_word_count() {
        let mut ws = [0u64; 10_004];
        ws[..4].copy_from_slice(&[0, (1 << 63) - 1, 1 << 63, u64::MAX]);
        let mut rng = CommonStatsRng::new(3, 1);
        let mut words = rng.clone();
        for slot in &mut ws[4..] {
            let (lo, hi) = (words.next_u32() as u64, words.next_u32() as u64);
            let w = lo | (hi << 32);
            *slot = w;
            assert_eq!(tail_uniform(&mut rng), tail_uniform_of(w));
        }
        assert_eq!(rng.next_u32(), words.next_u32(), "word count differs");
        ws.sort_unstable();
        let key = |w| {
            let (upper, u) = tail_uniform_of(w);
            (upper, if upper { -u } else { u })
        };
        for p in ws.windows(2) {
            assert!(
                key(p[0]) <= key(p[1]),
                "not monotone at {:#x}, {:#x}",
                p[0],
                p[1]
            );
        }
    }
}
