//! Moment accumulators. Welford (update), Chan (Variance merge), Terriberry
//! (Moments M3/M4 merge), parallel co-moment (CoMoment merge).
use super::simple::Sum;
use super::{Accumulator, Mergeable};
use crate::descriptive::Ddof;
use crate::error::StatError;
use crate::math::{self, pow2};

/// A running mean `m.0 + m.1`: the f64 mean and the part of the mean the f64
/// field could not take (its roundings, or the whole drift when every step is
/// below half an ulp of it), so a mean far above the spread keeps the digits
/// the deviations need.
type CompMean = (f64, f64);

/// `x − m`. `x − m.0` rounds relative to itself, not to the mean, so this is
/// accurate to a few roundings of the deviation.
fn dev(x: f64, m: CompMean) -> f64 {
    (x - m.0) - m.1
}

/// The mean `m` moved by `a`, its rounding added to `m.1` (Fast2Sum: exact when
/// |m.0| ≥ |a|, and off by about ε·|a| otherwise, a few roundings of the
/// deviation either way); `None` when the move is not finite, for the caller's
/// `mean_step_slow`.
fn mean_add(m: CompMean, a: f64) -> Option<CompMean> {
    let h = m.0 + a;
    let lo = m.1 + (a - (h - m.0));
    h.is_finite()
        .then_some((h, if lo.is_finite() { lo } else { 0.0 }))
}

/// The running mean `a` moved a fraction `nb/n` of the way to `b`, for when the
/// plain form was not finite: an infinite end gives that infinity (NaN for
/// opposite infinities, or a NaN end); finite ends whose difference
/// overflowed are halved first.
fn mean_step_slow(a: f64, b: f64, nb: f64, n: f64) -> f64 {
    if a.is_infinite() || b.is_infinite() {
        a + b
    } else {
        2.0 * (a / 2.0 + (b / 2.0 - a / 2.0) / n * nb)
    }
}

// Ranges of the spread s (the largest |x − running mean|, see `Variance`) inside
// which a reader keeps the crate's accuracy target, as functions of the bit
// length L of the count n (n < 2^L), so they are read at read time. Every update
// and merge ran at a count ≤ n with |δ| ≤ s, so the final (n, s) bounds them all,
// and each deviation from the mean is at most D < (L + 1)·s: each observation
// differs from the mean it joined by at most s, and that mean then drifts by at
// most s·ln n over the merges and updates that follow (by s·(1 − c/c′) when its
// count grows from c to c′), so D ≤ s·(1 + ln n). The running mean carries what
// its f64 field could not take (`CompMean`, at most the mean's drift ≤ D), so δ
// is taken against the mean itself;
// forming δ and moving the mean add no products to the counts below.
//
// Upper ends keep every intermediate below 2^1021: the merge products
// δ²·nA·nB ≤ s²n²/4, δ³·nA·nB·|nA − nB| ≤ s³n³/10 and
// δ⁴·nA·nB·(nA² − nA·nB + nB²) ≤ s⁴n⁴/12, the M2 cross terms of the M3 and M4
// merges (up to 1.5·n³D²s²), the sums n·D^k and the readers' n·M4 ≤ n²D⁴. Over
// every L this gives s ≤ 2^(509.9 − L), 2^(339.7 − L) and 2^(254.6 − L) for the
// 2nd, 3rd and 4th moments.
//
// Lower ends keep subnormal rounding, 2^-1075 per product, below 2^-48 of the
// result, and the final division too. A merge adds 2^-1075 times
// nA·nB/n ≤ min(nA, nB), at most n·L/2 over all merges. `Variance` and
// `CoMoment` round one subnormal product per update: n·(1 + L/2)·2^-1075 against
// M2 ≥ s²/2 gives s ≥ 2^(L/2 − 510.5). `Moments` rounds δ²/n, δ³/n and δ⁴/n²
// before multiplying them by about n, n and n², so its sums carry up to
// 1.5·n²·2^-1075 (M2, M3) and 1.1·n³·2^-1075 (M4): against M2 ≥ s²/2, the
// skewness denominator M2^{3/2}/√n and M2²/n this gives s ≥ 2^(L − 512.7),
// 2^(5L/6 − 341.6) and 2^(L − 256.2).

/// Spread range of the variance, sd, covariance and r of `Variance` and
/// `CoMoment`, as (lower, upper) log2 ends for a count of bit length `l`.
fn var_range(l: i32) -> (i32, i32) {
    ((l + 1) / 2 - 510, 509 - l)
}
/// Spread range of `Moments::var`.
fn moments_var_range(l: i32) -> (i32, i32) {
    (l - 512, 509 - l)
}
/// Spread range of `Moments::skewness`.
fn skew_range(l: i32) -> (i32, i32) {
    ((5 * l + 5) / 6 - 341, 339 - l)
}
/// Spread range of `Moments::kurtosis_excess`.
fn kurt_range(l: i32) -> (i32, i32) {
    (l - 256, 254 - l)
}

/// Whether the spread `s` (≥ 0, never NaN) of `n` values is 0 or inside
/// `range` of n's bit length. The range test is one unsigned comparison on the
/// bits; 0 is tested only past it.
fn spread_ok(s: f64, n: u64, range: fn(i32) -> (i32, i32)) -> bool {
    let (lo, hi) = range((u64::BITS - n.leading_zeros()) as i32);
    let (lo, hi) = (pow2(lo), pow2(hi));
    s.to_bits().wrapping_sub(lo.to_bits()) <= hi.to_bits() - lo.to_bits() || s == 0.0
}

/// `Σ f(x − mean)` for each of the `K` terms of `f`, and the largest
/// `|x − mean|` (NaN skipped). Four running sums side by side, plain over each
/// block of 32 values and compensated over the blocks, so the rounding does not
/// grow with the length (a plain sum is off by 9.9e-14 at n = 10 000).
fn dev_sums<const K: usize>(xs: &[f64], mean: f64, f: impl Fn(f64) -> [f64; K]) -> ([f64; K], f64) {
    let mut sums = [const { Sum::ZERO }; K];
    let mut spread = [0.0_f64; 4];
    for block in xs.chunks(32) {
        let mut s = [[0.0; 4]; K];
        let mut step = |i: usize, x: f64| {
            let d = x - mean;
            let a = math::fabs(d);
            // `f64::max` would add a NaN test to every value.
            if a > spread[i] {
                spread[i] = a;
            }
            for (s, v) in s.iter_mut().zip(f(d)) {
                s[i] += v;
            }
        };
        let quads = block.chunks_exact(4);
        let rest = quads.remainder();
        for q in quads {
            for (i, &x) in q.iter().enumerate() {
                step(i, x);
            }
        }
        for (i, &x) in rest.iter().enumerate() {
            step(i, x);
        }
        for (t, s) in sums.iter_mut().zip(s) {
            t.update((s[0] + s[2]) + (s[1] + s[3]));
        }
    }
    let spread = spread.into_iter().fold(0.0, f64::max);
    (sums.map(|t| t.finalize()), spread)
}

/// `Σ (xᵢ − mx)(yᵢ − my)` over pairs, added up as in [`dev_sums`].
fn cross_sum(xs: &[f64], mx: f64, ys: &[f64], my: f64) -> f64 {
    let mut total = Sum::ZERO;
    for (xs, ys) in xs.chunks(32).zip(ys.chunks(32)) {
        let mut s = [0.0; 4];
        let (qx, qy) = (xs.chunks_exact(4), ys.chunks_exact(4));
        let rest = qx.remainder().iter().zip(qy.remainder());
        for (x, y) in qx.zip(qy) {
            for i in 0..4 {
                s[i] += (x[i] - mx) * (y[i] - my);
            }
        }
        for (s, (x, y)) in s.iter_mut().zip(rest) {
            *s += (x - mx) * (y - my);
        }
        total.update((s[0] + s[2]) + (s[1] + s[3]));
    }
    total.finalize()
}

/// Carries (n, mean, M2). M2 = Σ(xᵢ - mean)². Chan's parallel formula for merge.
/// `finalize` returns the sample variance (ddof 1), NaN below 2 values.
/// The running mean carries the part its f64 field could not take (its
/// roundings, or its whole drift when each step is below half an ulp of it)
/// as a second f64, which keeps the mean's rounding out of the deviations:
/// data far from 0 relative
/// to its spread keeps its digits. On the samples described in [`Moments`] the
/// worst error of the variance is 3.2e-15 relative.
///
/// NaN is counted (Propagate, see [`crate::nan`]): one NaN makes every reader
/// NaN. ±∞ is an ordinary value: the mean is that infinity (NaN for both
/// signs) and the variance is NaN.
///
/// Range: the accumulator also keeps the spread, the largest |x − running
/// mean| seen (0 for constant data; a merge counts the distance between the
/// two means too). The mean is accurate for every finite x. The variance and
/// sd are accurate while the spread is 0 or in [2^((L + 1)/2 − 510), 2^(509 − L)],
/// where L is the bit length of the count n (n < 2^L) and the division is an
/// integer one: for n = 1000 that is [2^-505, 2^499] (about 9.5e-153 to
/// 1.6e150), and it narrows to [2^-478, 2^445] (1.3e-144 to 9.1e133) at the
/// largest counts. Past it the squares lose digits to underflow or overflow and
/// they are NaN.
#[derive(Debug, Clone, Default)]
pub struct Variance {
    pub(crate) n: u64,
    pub(crate) mean: f64,
    /// The part of the running mean the f64 field could not take, see [`CompMean`].
    mean_lo: f64,
    pub(crate) m2: f64,
    spread_max: f64,
}
impl Variance {
    /// Number of observations folded in.
    pub fn count(&self) -> u64 {
        self.n
    }
    /// Running arithmetic mean; NaN before the first observation.
    pub fn mean(&self) -> f64 {
        if self.n == 0 {
            return f64::NAN;
        }
        self.mean + self.mean_lo
    }
    /// `mean − (m + m_lo)`, the difference taken before the low parts are added,
    /// so it keeps the digits that [`Variance::mean`] rounds away.
    pub(crate) fn mean_minus(&self, m: f64, m_lo: f64) -> f64 {
        (self.mean - m) + (self.mean_lo - m_lo)
    }
    /// `mean(self) − mean(o)`, as [`Variance::mean_minus`].
    pub(crate) fn mean_diff(&self, o: &Variance) -> f64 {
        self.mean_minus(o.mean, o.mean_lo)
    }
    /// Variance with divisor `n − ddof`: [`Ddof::Population`] needs n ≥ 1,
    /// [`Ddof::Sample`] needs n ≥ 2; NaN otherwise. NaN too when the spread is
    /// past its range (see [`Variance`]).
    pub fn var(&self, ddof: Ddof) -> f64 {
        if self.in_range() {
            self.var_unchecked(ddof)
        } else {
            f64::NAN
        }
    }
    /// [`Variance::var`] without the range test, for callers that rescale
    /// on their own or need an underflowed spread as a small number.
    pub(crate) fn var_unchecked(&self, ddof: Ddof) -> f64 {
        ddof.divide(self.m2, self.n)
    }
    /// Standard deviation: the square root of [`Variance::var`].
    pub fn sd(&self, ddof: Ddof) -> f64 {
        math::sqrt(self.var(ddof))
    }
    /// Two-pass batch override: more accurate than single-pass Welford when the
    /// whole vector is in hand. NaN is counted, as in [`from_slice`](super::from_slice).
    pub fn from_slice_two_pass(xs: &[f64]) -> Self {
        if xs.is_empty() {
            return Self::default();
        }
        let mut s = Self::two_pass(xs);
        // The sum of finite values can overflow where their mean does not.
        if s.mean.is_infinite() && xs.iter().all(|x| x.is_finite()) {
            s.mean = crate::descriptive::mean(xs).unwrap_or(s.mean);
        }
        s
    }

    /// The two-pass moments of `xs`, which is non-empty; no allocation. A NaN
    /// in `xs` makes the mean and the variance NaN. The one arithmetic behind
    /// [`Variance::from_slice_two_pass`] and the per-draw statistics of the
    /// permutation tests, so a draw that reproduces the observed data
    /// reproduces its statistic bit for bit.
    ///
    /// The mean μ from the compensated [`Sum`], held as x̄ = fl(sum/n) plus the
    /// rest lo = μ − x̄ (to about ε², see `Sum::mean_parts`), so `mean()` is μ
    /// rounded once. `M2 = Σ(xᵢ − x̄)² − n·lo²`, the sum of squares about μ;
    /// without the n·lo² term a mean 1e12 times the spread costs up to about
    /// 1e-6 in M2. The spread is the largest |xᵢ − x̄|. Constant data gives
    /// M2 = 0 and the mean equal to the value exactly.
    pub(crate) fn two_pass(xs: &[f64]) -> Self {
        let n = xs.len() as u64;
        let nf = n as f64;
        let (mean, mean_lo) = Sum::of(xs).mean_parts(nf);
        let ([mut m2], spread_max) = dev_sums(xs, mean, |d| [d * d]);
        // The value and not the mean: ±∞ must reach the NaN moments below, and
        // the sum of constant data near `f64::MAX` overflows.
        if xs[0].is_finite()
            && spread_max <= math::fabs(4.0 * f64::EPSILON * mean)
            && xs.iter().all(|&x| x == xs[0])
        {
            return Self {
                n,
                mean: xs[0],
                ..Self::default()
            };
        }
        if m2.is_finite() {
            m2 = (m2 - nf * mean_lo * mean_lo).max(0.0);
        }
        Self {
            n,
            mean,
            mean_lo,
            m2,
            spread_max,
        }
    }
    /// The skewness of the values `xs` that [`Variance::two_pass`] gave `self`
    /// for, without a second pass for the mean; the bits of `crate::skewness`.
    /// `None` where that function rescales the data.
    pub(crate) fn skewness_of(&self, xs: &[f64]) -> Option<f64> {
        let m = Moments::second_pass::<false>(xs, (self.mean, self.mean_lo));
        m.in_range().then(|| m.skewness())
    }
    /// Folds `x` in; returns its deviations from the mean before and after it.
    #[inline]
    fn step(&mut self, x: f64) -> (f64, f64) {
        self.n += 1;
        let n = self.n as f64;
        let delta = dev(x, (self.mean, self.mean_lo));
        if self.n > 1 {
            self.spread_max = self.spread_max.max(math::fabs(delta));
        }
        let rest = match mean_add((self.mean, self.mean_lo), delta / n) {
            Some(m) => {
                (self.mean, self.mean_lo) = m;
                // x − new mean is δ − δ/n.
                delta - delta / n
            }
            None => {
                self.mean = mean_step_slow(self.mean, x, 1.0, n);
                self.mean_lo = 0.0;
                x - self.mean
            }
        };
        self.m2 += delta * rest;
        (delta, rest)
    }
    /// Whether the spread is in the range where the variance is accurate.
    pub(crate) fn in_range(&self) -> bool {
        spread_ok(self.spread_max, self.n, var_range)
    }
}
impl Mergeable for Variance {
    fn merge(&mut self, o: &Self) -> Result<(), StatError> {
        if o.n == 0 {
            return Ok(());
        }
        if self.n == 0 {
            *self = o.clone();
            return Ok(());
        }
        let (na, nb) = (self.n as f64, o.n as f64);
        let n = na + nb;
        let delta = o.mean_diff(self);
        self.spread_max = self.spread_max.max(o.spread_max).max(math::fabs(delta));
        // Chan et al. 1979: M2_AB = M2_A + M2_B + δ²·nA·nB/(nA+nB), δ = meanB − meanA.
        self.m2 += o.m2 + delta * delta * na * nb / n;
        (self.mean, self.mean_lo) = mean_add((self.mean, self.mean_lo), delta * nb / n)
            .unwrap_or_else(|| (mean_step_slow(self.mean, o.mean, nb, n), 0.0));
        self.n += o.n;
        Ok(())
    }
}
impl Accumulator for Variance {
    type Item = f64;
    type Output = f64;
    fn empty() -> Self {
        Self::default()
    }
    #[inline]
    fn update(&mut self, x: f64) {
        self.step(x);
    }
    fn finalize(&self) -> f64 {
        self.var(Ddof::Sample)
    }
}

/// Pooled sample variance sp² = (M2_A + M2_B) / (nA+nB−2) of two groups, defined
/// from 3 values in both together: a group of one value adds no squares.
/// One source of truth for the equal-variance t-test, its CI, and Cohen's d.
pub(crate) fn pooled_var(sa: &Variance, sb: &Variance) -> f64 {
    let (na, nb) = (sa.count() as f64, sb.count() as f64);
    (sa.m2 + sb.m2) / (na + nb - 2.0)
}

/// Central moments to 4th order. Terriberry's parallel merge formulas.
/// `finalize` returns the excess kurtosis.
///
/// The running mean carries the part its f64 field could not take, as in
/// [`Variance`]. Against
/// exact rational moments of the f64 inputs (2916 samples: uniform, normal and
/// exponential, n from 3 to 1000, mean from 1 to 1e12 times the spread; folded
/// one by one, merged in three parts and merged as random binary trees) the
/// worst error is 3.2e-15 relative on the variance, 4.8e-15 on the skewness and
/// 1.2e-14 on the kurtosis (absolute, or relative where the value is above 1).
///
/// NaN and ±∞ as in [`Variance`]: a NaN makes every reader NaN; with ±∞ the
/// mean is that infinity and the variance, skewness and kurtosis are NaN.
///
/// Range: as in [`Variance`], each reader is accurate while the spread (the
/// largest |x − running mean|) is 0 or in its range, and NaN past it: the mean
/// for every finite x, the variance in [2^(L − 512), 2^(509 − L)], the skewness
/// in [2^((5L + 5)/6 − 341), 2^(339 − L)] and the kurtosis in
/// [2^(L − 256), 2^(254 − L)], with L the bit length of the count n (n < 2^L)
/// and integer division, where the cubes and fourth powers stay in range. For
/// n = 1000 that is about 7.6e-152 to 1.6e150 (variance), 1.1e-100 to 1.1e99
/// (skewness) and 8.8e-75 to 2.8e73 (kurtosis); at the largest counts 1.4e-135
/// to 9.1e133, 4.0e-87 to 6.1e82 and 1.6e-58 to 1.6e57.
#[derive(Clone, Default)]
pub struct Moments {
    pub(crate) n: u64,
    mean: f64,
    /// The part of the running mean the f64 field could not take, see [`CompMean`].
    mean_lo: f64,
    m2: f64,
    m3: f64,
    m4: f64,
    spread_max: f64,
}
impl Moments {
    /// Number of observations folded in.
    pub fn count(&self) -> u64 {
        self.n
    }
    /// Running arithmetic mean; NaN before the first observation.
    pub fn mean(&self) -> f64 {
        if self.n == 0 {
            return f64::NAN;
        }
        self.mean + self.mean_lo
    }
    /// Variance with divisor `n − ddof`: [`Ddof::Population`] needs n ≥ 1,
    /// [`Ddof::Sample`] needs n ≥ 2; NaN otherwise. NaN too when the spread is
    /// past its range (see [`Moments`]).
    pub fn var(&self, ddof: Ddof) -> f64 {
        if spread_ok(self.spread_max, self.n, moments_var_range) {
            ddof.divide(self.m2, self.n)
        } else {
            f64::NAN
        }
    }
    /// Sample skewness, Fisher–Pearson population form g1 = √n·M3 / M2^{3/2} (no
    /// bias correction). Matches `scipy.stats.skew` (default `bias=True`).
    /// NaN for constant data (0/0) and when the spread is past
    /// its range (see [`Moments`]).
    pub fn skewness(&self) -> f64 {
        if !spread_ok(self.spread_max, self.n, skew_range) {
            return f64::NAN;
        }
        let n = self.n as f64;
        math::sqrt(n) * self.m3 / (self.m2 * math::sqrt(self.m2))
    }
    /// Excess kurtosis, population form g2 = n·M4/M2² − 3 (no bias correction).
    /// Matches `scipy.stats.kurtosis` (default `bias=True`, Fisher).
    /// NaN for constant data (0/0) and when the spread is past
    /// its range (see [`Moments`]).
    pub fn kurtosis_excess(&self) -> f64 {
        if !self.in_range() {
            return f64::NAN;
        }
        let n = self.n as f64;
        n * self.m4 / (self.m2 * self.m2) - 3.0
    }
    /// Whether the spread is in the kurtosis range, the narrowest of the three.
    pub(crate) fn in_range(&self) -> bool {
        spread_ok(self.spread_max, self.n, kurt_range)
    }

    /// Two-pass central moments of `xs`, which is non-empty; NaN is counted,
    /// as in [`from_slice`](super::from_slice). The batch path of
    /// `descriptive::skewness`, `kurtosis_excess` and `describe`. Without `M4`
    /// the fourth power is not summed and `kurtosis_excess` is meaningless.
    ///
    /// The mean μ from the compensated [`Sum`] as x̄ = fl(sum/n) plus the rest
    /// c = μ − x̄ (to about ε², see `Sum::mean_parts`), then the sums Sₖ of dᵏ
    /// with d = x − x̄ (`dev_sums`). The rounding of x̄ is removed with
    /// M2 = S₂ − nc², M3 = S₃ − 3cS₂ + 2nc³ and M4 = S₄ − 4cS₃ + 6c²S₂ − 3nc⁴,
    /// the sums about μ, which is the mean returned, kept as (x̄, c) as the
    /// streaming update keeps its mean. So no rounding of the mean reaches the
    /// deviations. The spread is the largest |d|; constant data gives zero
    /// moments and the value as mean.
    pub(crate) fn two_pass<const M4: bool>(xs: &[f64]) -> Self {
        Self::second_pass::<M4>(xs, Sum::of(xs).mean_parts(xs.len() as f64))
    }

    /// [`Moments::two_pass`] once the mean x̄ + c is known.
    fn second_pass<const M4: bool>(xs: &[f64], (mean, c): (f64, f64)) -> Self {
        let n = xs.len() as u64;
        let nf = n as f64;
        let ([s2, s3, s4], spread_max) = dev_sums(xs, mean, |d| {
            let d2 = d * d;
            [d2, d2 * d, if M4 { d2 * d2 } else { 0.0 }]
        });
        // The value and not the mean, as in `Variance::two_pass`.
        if xs[0].is_finite()
            && spread_max <= math::fabs(4.0 * f64::EPSILON * mean)
            && xs.iter().all(|&x| x == xs[0])
        {
            return Self {
                n,
                mean: xs[0],
                ..Self::default()
            };
        }
        let mut m2 = s2 - nf * c * c;
        // Only rounding can make it negative; `max` would also turn NaN into 0.
        if m2 < 0.0 {
            m2 = 0.0;
        }
        // The moments are about the mean x̄ + c.
        Self {
            n,
            mean,
            mean_lo: c,
            m2,
            m3: s3 - 3.0 * c * s2 + 2.0 * nf * c * c * c,
            m4: s4 - 4.0 * c * s3 + 6.0 * c * c * s2 - 3.0 * nf * c * c * c * c,
            spread_max,
        }
    }
}
impl Mergeable for Moments {
    fn merge(&mut self, o: &Self) -> Result<(), StatError> {
        if o.n == 0 {
            return Ok(());
        }
        if self.n == 0 {
            *self = o.clone();
            return Ok(());
        }
        let (na, nb) = (self.n as f64, o.n as f64);
        let n = na + nb;
        let d = dev(o.mean, (self.mean, self.mean_lo - o.mean_lo));
        self.spread_max = self.spread_max.max(o.spread_max).max(math::fabs(d));
        // Terriberry's parallel extension of Chan to the 3rd/4th central moments;
        // δ = meanB − meanA, combining (n, mean, M2, M3, M4) pairwise.
        let d2 = d * d;
        let d3 = d2 * d;
        let d4 = d2 * d2;
        let m2 = self.m2 + o.m2 + d2 * na * nb / n;
        let m3 = self.m3
            + o.m3
            + d3 * na * nb * (na - nb) / (n * n)
            + 3.0 * d * (na * o.m2 - nb * self.m2) / n;
        let m4 = self.m4
            + o.m4
            + d4 * na * nb * (na * na - na * nb + nb * nb) / (n * n * n)
            + 6.0 * d2 * (na * na * o.m2 + nb * nb * self.m2) / (n * n)
            + 4.0 * d * (na * o.m3 - nb * self.m3) / n;
        (self.mean, self.mean_lo) = mean_add((self.mean, self.mean_lo), d * nb / n)
            .unwrap_or_else(|| (mean_step_slow(self.mean, o.mean, nb, n), 0.0));
        self.m2 = m2;
        self.m3 = m3;
        self.m4 = m4;
        self.n += o.n;
        Ok(())
    }
}
impl Accumulator for Moments {
    type Item = f64;
    type Output = f64;
    fn empty() -> Self {
        Self::default()
    }
    fn update(&mut self, x: f64) {
        if self.n == 0 {
            // Avoids x - 0 overflowing for |x| near f64::MAX.
            // mean is 0.0 here, so `+=` turns -0.0 into +0.0.
            self.mean += x;
            #[expect(clippy::eq_op, reason = "0 for finite x, NaN for NaN and ±∞")]
            {
                self.m2 = x - x;
            }
            self.n = 1;
            return;
        }
        let n1 = self.n as f64;
        self.n += 1;
        let n = self.n as f64;
        let delta = dev(x, (self.mean, self.mean_lo));
        self.spread_max = self.spread_max.max(math::fabs(delta));
        let delta_n = delta / n;
        let delta_n2 = delta_n * delta_n;
        let term1 = match mean_add((self.mean, self.mean_lo), delta_n) {
            Some(m) => {
                (self.mean, self.mean_lo) = m;
                delta * delta_n * n1
            }
            None => {
                self.mean = mean_step_slow(self.mean, x, 1.0, n);
                self.mean_lo = 0.0;
                // δ·(x − new mean), the same term: NaN once x or the mean is infinite.
                delta * (x - self.mean)
            }
        };
        self.m4 += term1 * delta_n2 * (n * n - 3.0 * n + 3.0) + 6.0 * delta_n2 * self.m2
            - 4.0 * delta_n * self.m3;
        self.m3 += term1 * delta_n * (n - 2.0) - 3.0 * delta_n * self.m2;
        self.m2 += term1;
    }
    fn finalize(&self) -> f64 {
        self.kurtosis_excess()
    }
}

/// Co-moment for covariance and Pearson r; `finalize` returns r. Carries
/// per-axis M2 plus the cross term.
/// Each running mean carries the part its f64 field could not take, as in
/// [`Variance`]. On the
/// samples described in [`Moments`], paired with a second axis correlated with
/// the first, the worst error is 1.9e-14 relative on the covariance and 1.7e-15
/// absolute on r.
///
/// NaN and ±∞ as in [`Variance`], per axis: a NaN in either coordinate makes
/// the covariance and r NaN, and so does ±∞.
///
/// Range: the covariance and r are accurate while the spread of each axis (as
/// in [`Variance`]) is 0 or in the variance range of [`Variance`], and NaN past it.
#[derive(Debug, Clone, Default)]
pub struct CoMoment {
    x: Variance,
    y: Variance,
    c2: f64,
}
impl CoMoment {
    /// Number of paired observations folded in.
    pub fn count(&self) -> u64 {
        self.x.n
    }
    /// The two-pass co-moment of the pairs of `a` and `b`, which have one
    /// non-zero length: each axis from [`Variance::two_pass`], the cross term
    /// from [`CoMoment::with_cross`].
    fn two_pass(a: &[f64], b: &[f64]) -> Self {
        Self {
            x: Variance::two_pass(a),
            y: Variance::two_pass(b),
            c2: 0.0,
        }
        .with_cross(a, b)
    }
    /// This co-moment with the cross term of the pairs of `a` and `b`, whose
    /// values are its axes in any order: `Σ(aᵢ − x̄)(bᵢ − ȳ) − n·lo_x·lo_y`, the
    /// sum about the unrounded means. A permutation test calls it per draw.
    pub(crate) fn with_cross(&self, a: &[f64], b: &[f64]) -> Self {
        let (x, y) = (&self.x, &self.y);
        let c2 = cross_sum(a, x.mean, b, y.mean) - x.n as f64 * x.mean_lo * y.mean_lo;
        Self { c2, ..self.clone() }
    }
    /// Covariance with divisor `n − ddof`: [`Ddof::Population`] needs n ≥ 1,
    /// [`Ddof::Sample`] needs n ≥ 2; NaN otherwise. NaN too when a spread is
    /// past its range (see [`CoMoment`]).
    pub fn cov(&self, ddof: Ddof) -> f64 {
        if self.in_range() {
            ddof.divide(self.c2, self.x.n)
        } else {
            f64::NAN
        }
    }
    /// Both axis spreads 0 or in the variance range.
    pub(crate) fn in_range(&self) -> bool {
        self.x.in_range() && self.y.in_range()
    }
    /// Sum of squared deviations of the x axis.
    pub(crate) fn m2x(&self) -> f64 {
        self.x.m2
    }
    /// Sum of squared deviations of the y axis.
    pub(crate) fn m2y(&self) -> f64 {
        self.y.m2
    }
    /// Sum of cross products of the deviations.
    pub(crate) fn c2(&self) -> f64 {
        self.c2
    }
    /// Pearson product-moment correlation r = C2 / √(M2x·M2y).
    ///
    /// The product M2x·M2y is only used while it is a normal float; otherwise the
    /// two roots are taken separately. The result is clamped to [−1, 1]. NaN
    /// when either axis is constant (0/0) or a spread is past its range (see
    /// [`CoMoment`]).
    pub fn pearson(&self) -> f64 {
        if !self.in_range() {
            return f64::NAN;
        }
        let p = self.x.m2 * self.y.m2;
        let d = if p.is_normal() {
            math::sqrt(p)
        } else {
            math::sqrt(self.x.m2) * math::sqrt(self.y.m2)
        };
        (self.c2 / d).clamp(-1.0, 1.0)
    }
}
impl Mergeable for CoMoment {
    fn merge(&mut self, o: &Self) -> Result<(), StatError> {
        if o.x.n == 0 {
            return Ok(());
        }
        if self.x.n == 0 {
            *self = o.clone();
            return Ok(());
        }
        let (na, nb) = (self.x.n as f64, o.x.n as f64);
        // Chan's parallel formula on the cross term: C2_AB = C2_A + C2_B +
        // δx·δy·nA·nB/(nA+nB).
        let (dx, dy) = (o.x.mean_diff(&self.x), o.y.mean_diff(&self.y));
        self.c2 += o.c2 + dx * dy * na * nb / (na + nb);
        self.x.merge(&o.x)?;
        self.y.merge(&o.y)
    }
}
impl Accumulator for CoMoment {
    type Item = (f64, f64);
    type Output = f64;
    fn empty() -> Self {
        Self::default()
    }
    #[inline]
    fn update(&mut self, (x, y): (f64, f64)) {
        let (dx, _) = self.x.step(x);
        let (_, ey) = self.y.step(y);
        self.c2 += dx * ey;
    }
    fn finalize(&self) -> f64 {
        self.pearson()
    }
}

/// The two-pass [`CoMoment`] of the pairs of `a`, `b` (a NaN is counted, as in
/// `update`). Errors on length mismatch. Callers apply their own
/// minimum-count requirement to the result.
pub(crate) fn comoment_pairs(a: &[f64], b: &[f64]) -> Result<CoMoment, StatError> {
    crate::linalg::check_len(a.len(), 1, b.len())?;
    if a.is_empty() {
        return Ok(CoMoment::empty());
    }
    Ok(CoMoment::two_pass(a, b))
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod more_tests;
