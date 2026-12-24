//! The two-sample statistic over the pooled sorted values and its null
//! distribution.
//!
//! - B. V. Gnedenko & V. S. Korolyuk (1951), "On the maximum discrepancy
//!   between two empirical distributions", Dokl. Akad. Nauk SSSR 80, 525–528.
//! - J. L. Hodges (1958), "The significance probability of the Smirnov
//!   two-sample test", Ark. Mat. 3(5), 469–486.
//! - G. Schröer & D. Trenkler (1995), "Exact and randomization distributions of
//!   Kolmogorov–Smirnov tests two or three samples", Comput. Stat. Data Anal.
//!   20(2), 185–202.
//! - R. J. Serfling (1974), "Probability inequalities for the sum in sampling
//!   without replacement", Ann. Statist. 2(1), 39–48.
use super::two_sample_limit::smirnov2_limit_sf;
use crate::Sidedness;
use crate::dd::{Dd, dd_div, two_prod, two_sum};
use crate::math;
use alloc::vec::Vec;

/// The pooled values of A then B in sorted order: for each sorted position the
/// index into the pooled sample, whether that value is in A, and whether it is
/// the last of its tie group.
#[derive(Clone)]
pub(in crate::htest) struct Pooled2 {
    pub order: Vec<u32>,
    pub in_a: Vec<bool>,
    pub end: Vec<bool>,
    pub m: u64,
    pub n: u64,
}

/// Sort the pooled sample (`total_cmp`) and mark the tie-group ends. A NaN is
/// its own group; the caller handles NaN data.
pub(in crate::htest) fn pooled2(a: &[f64], b: &[f64]) -> Pooled2 {
    let pooled: Vec<f64> = a.iter().chain(b).copied().collect();
    let mut order: Vec<u32> = (0..pooled.len() as u32).collect();
    order.sort_unstable_by(|&i, &j| pooled[i as usize].total_cmp(&pooled[j as usize]));
    let end = (0..order.len())
        .map(|s| s + 1 == order.len() || pooled[order[s] as usize] != pooled[order[s + 1] as usize])
        .collect();
    Pooled2 {
        in_a: order.iter().map(|&i| (i as usize) < a.len()).collect(),
        order,
        end,
        m: a.len() as u64,
        n: b.len() as u64,
    }
}

/// `m·n` times D⁺ (`Greater`), D⁻ (`Less`) or D (`TwoSided`): the largest
/// `i·n − j·m`, `j·m − i·n` or `|i·n − j·m|` over the tie-group ends, with
/// `i`, `j` the counts of A and B values up to that end.
pub(in crate::htest) fn ks2_stat(p: &Pooled2, side: Sidedness) -> u64 {
    let (m, n) = (i128::from(p.m), i128::from(p.n));
    let (mut i, mut j, mut best) = (0i128, 0i128, 0i128);
    for (&is_a, &end) in p.in_a.iter().zip(&p.end) {
        if is_a {
            i += 1;
        } else {
            j += 1;
        }
        if end {
            let diff = i * n - j * m;
            best = best.max(match side {
                Sidedness::Greater => diff,
                Sidedness::Less => -diff,
                Sidedness::TwoSided => diff.abs(),
            });
        }
    }
    best as u64
}

/// The values as `u64` keys in the order of `total_cmp`, sorted. −0.0 is
/// folded into 0.0 first, so two values are equal exactly when their keys are
/// (NaN aside). Sorting integers takes about half the time of sorting the same
/// values through `total_cmp`.
fn sorted_keys(x: &[f64]) -> Vec<u64> {
    let mut keys: Vec<u64> = x
        .iter()
        .map(|&v| {
            let bits = (v + 0.0).to_bits();
            // The sign bit of a non-negative value is flipped, every bit of a negative one.
            bits ^ (((bits as i64 >> 63) as u64) | 1 << 63)
        })
        .collect();
    keys.sort_unstable();
    keys
}

/// `m·n` times the statistic of `side`, as [`ks2_stat`] gives it, and the
/// tie-group ends, without the pooled order: each sample is sorted alone
/// ([`sorted_keys`]) and the two are merged, 1.7 to 2.5 times faster than
/// [`pooled2`] and [`ks2_stat`] for 60 to 500 000 pooled values. `order` and
/// `in_a` of the returned [`Pooled2`] are empty; the p-value reads neither.
/// Two NaN of the same bits count as tied; the caller handles NaN data.
pub(in crate::htest) fn ks2_merged(a: &[f64], b: &[f64], side: Sidedness) -> (u64, Pooled2) {
    let (ka, kb) = (sorted_keys(a), sorted_keys(b));
    let (m, n) = (ka.len(), kb.len());
    let (mf, nf) = (m as i128, n as i128);
    let (mut i, mut j, mut best) = (0, 0, 0i128);
    let mut end = alloc::vec![false; m + n];
    while i < m || j < n {
        // The smallest value not yet passed; step past its copies in both samples.
        let v = if j == n || (i < m && ka[i] < kb[j]) {
            ka[i]
        } else {
            kb[j]
        };
        while i < m && ka[i] == v {
            i += 1;
        }
        while j < n && kb[j] == v {
            j += 1;
        }
        end[i + j - 1] = true;
        let diff = i as i128 * nf - j as i128 * mf;
        best = best.max(match side {
            Sidedness::Greater => diff,
            Sidedness::Less => -diff,
            Sidedness::TwoSided => diff.abs(),
        });
    }
    let pooled = Pooled2 {
        order: Vec::new(),
        in_a: Vec::new(),
        end,
        m: m as u64,
        n: n as u64,
    };
    (best as u64, pooled)
}

/// `P(m·n·D ≥ dmn)` under the null, exact: [`smirnov2_walk_sf`] with ties or
/// an empty sample; otherwise [`smirnov2_equal_sf`] for two samples of the
/// same size and [`smirnov2_strip_sf`] for the rest. `Less` is `Greater` with
/// the samples swapped.
fn smirnov2_exact_sf(p: &Pooled2, dmn: u64, side: Sidedness) -> f64 {
    if p.m == 0 || p.n == 0 || p.end.contains(&false) {
        return smirnov2_walk_sf(p, dmn, side);
    }
    let (m, n) = (p.m as usize, p.n as usize);
    let two_sided = matches!(side, Sidedness::TwoSided);
    if m == n {
        // n·D is an integer here, so m·n·D ≥ dmn is n·D ≥ ⌈dmn/n⌉.
        return smirnov2_equal_sf(n, dmn.div_ceil(p.n), two_sided);
    }
    match side {
        Sidedness::Less => smirnov2_strip_sf(n, m, dmn, false),
        _ => smirnov2_strip_sf(m, n, dmn, two_sided),
    }
}

/// `P(n·D ≥ k)` for two samples of the same size `n` without ties, exact
/// (Gnedenko & Korolyuk 1951). By the reflection principle the paths that
/// touch the bound are counted by the paths to the end point reflected `j`
/// times, `(n − j·k, n + j·k)`: with `c(j) = C(2n, n − j·k)/C(2n, n)`,
/// one-sided `c(1)` and two-sided `2·Σ (−1)^(j−1)·c(j)` over `j ≥ 1`,
/// `j·k ≤ n`. `c` is the running product of `(n − i)/(n + 1 + i)` over
/// `i = 0 … j·k − 1`: at most `n` factors, and the terms fall like
/// `e^(−j²k²/n)`, so the sum ends after about `6·√n/k` of them. 1 for `k = 0`,
/// 0 for `k > n`.
fn smirnov2_equal_sf(n: usize, k: u64, two_sided: bool) -> f64 {
    if k == 0 {
        return 1.0;
    }
    if k > n as u64 {
        return 0.0;
    }
    let nf = n as f64;
    let (mut c, mut sum, mut sign) = (1.0, 0.0, 1.0);
    let mut i = 0u64;
    while i + k <= n as u64 {
        for _ in 0..k {
            c *= (nf - i as f64) / (nf + 1.0 + i as f64);
            i += 1;
        }
        if !two_sided {
            return c;
        }
        sum += sign * c;
        // The partial sums stay positive: c falls with j.
        if c <= 1e-17 * sum {
            break;
        }
        sign = -sign;
    }
    // The sum rounds to just above ½ where the tail is 1.
    (2.0 * sum).min(1.0)
}

/// `P(m·n·D ≥ dmn)` for samples without ties, `D` two-sided or D⁺: the
/// probability that a random path from (0, 0) to (m, n), a step right for an A
/// value and up for a B value, touches a point that violates the bound. For a
/// path to `(i, j)` it is `w(i, j)`, 1 at a violating point and otherwise
/// `w(i − 1, j)·i/(i + j) + w(i, j − 1)·j/(i + j)`: only positive terms, never
/// `1 − P(no touch)`. Only the points that do not violate it are visited,
/// `|i·n − j·m| < dmn` two-sided and `i·n − j·m < dmn` one-sided. Two-sided the points are a strip
/// of about `m·n·D·(2 − D)`, a fraction `2z·√((m + n)/(m·n))` of the rectangle
/// for small D; one-sided they are everything on one side of a diagonal line,
/// more than half of it. O(n) memory.
fn smirnov2_strip_sf(m: usize, n: usize, dmn: u64, two_sided: bool) -> f64 {
    let (mf, nf, d) = (m as i128, n as i128, i128::from(dmn));
    if d == 0 {
        return 1.0;
    }
    if d > mf * nf {
        return 0.0;
    }
    // row[j] holds w(i, j) of the current i for the j of its range, and 1 above the range.
    let mut row = alloc::vec![1.0; n + 1];
    for i in 0..=m {
        // The range of j: j·m > i·n − dmn and, two-sided, j·m < i·n + dmn. Both ends rise with
        // i, the range is never more than one short of touching the one before, and it ends at
        // (m, n).
        let lo = ((i as i128 * nf - d).div_euclid(mf) + 1).max(0) as usize;
        let hi = if two_sided {
            (i as i128 * nf + d - 1).div_euclid(mf).min(nf) as usize
        } else {
            n
        };
        // w(i, lo − 1): a violating point, or nothing at all to the left of j = 0.
        let mut left = if lo > 0 { 1.0 } else { 0.0 };
        // i and j as floats: their sums are exact, as integers far below 2⁵³.
        let (fi, mut fj) = (i as f64, lo as f64);
        for w in &mut row[lo..=hi] {
            let s = fi + fj;
            left = if s == 0.0 {
                0.0
            } else {
                *w * (fi / s) + left * (fj / s)
            };
            *w = left;
            fj += 1.0;
        }
    }
    row[n]
}

/// The first count `i` of one sample, `m` of the `size` pooled values, past its
/// bound `i·size ≥ t·m + d` after `t` values, and `reach`, `2⁵⁰⁰` times the
/// probability that a walk which counts each value with probability `p = 1 − q`
/// goes from `(i, t)` to `(m, size)`, over the same from `(0, 0)`:
/// `C(size − t, m − i)/(C(size, m)·pⁱ·q^(t − i))`. The formula also holds for
/// `i > t`, where no path is yet.
struct Edge {
    m: u64,
    size: u64,
    p: f64,
    q: f64,
    t: u64,
    i: u64,
    /// `(t·m + d − 1) mod size`; `i` is the quotient plus 1.
    rem: u64,
    reach: Dd,
}

impl Edge {
    /// The edge at `t = 0`.
    fn new(m: u64, size: u64, p: f64, q: f64, d: u64) -> Self {
        let mut edge = Edge {
            m,
            size,
            p,
            q,
            t: 0,
            i: 0,
            rem: (d - 1) % size,
            reach: (math::pow2(500), 0.0),
        };
        for i in 0..=(d - 1) / size {
            edge.scale(edge.ratio(i));
            edge.i += 1;
        }
        edge
    }

    /// `reach` at `(i + 1, t)` over `reach` at `(i, t)`; 0 from `i = m` on.
    fn ratio(&self, i: u64) -> Dd {
        let left = self.m.saturating_sub(i) as f64;
        let rest = (self.size - self.t) as f64 - left + 1.0;
        dd_div(two_prod(left, self.q), two_prod(rest, self.p))
    }

    /// Multiply `reach`, the rounding error of the product kept in its low part:
    /// `size` rounded factors would cost 3e-14 at 5000 values.
    fn scale(&mut self, by: Dd) {
        let (hi, lo) = self.reach;
        let (h, e) = two_prod(hi, by.0);
        self.reach = (h, lo * by.0 + (hi * by.1 + e));
    }

    /// Go on to `t` values, one factor of `reach` for each.
    fn advance(&mut self, t: u64) {
        while self.t < t {
            let all = (self.size - self.t) as f64;
            let left = self.m.saturating_sub(self.i) as f64;
            self.rem += self.m;
            let up = self.rem >= self.size;
            let (num, den) = if up {
                (left, self.p)
            } else {
                (all - left, self.q)
            };
            self.scale(dd_div((num, 0.0), two_prod(all, den)));
            if up {
                self.rem -= self.size;
                self.i += 1;
            }
            self.t += 1;
        }
    }
}

/// `2⁵⁰⁰` times the binomial probabilities of `g` values, from the first to the
/// last count at which that is at least `2⁻¹⁰⁰⁰`, into `out`; returns the first
/// count and how much the sum of `out` still differs from `2⁵⁰⁰`, relative. By
/// the ratio of neighbours outwards from the mode, over their sum.
fn binomial_steps(g: usize, p: f64, q: f64, out: &mut Vec<f64>) -> (usize, f64) {
    out.clear();
    out.resize(g + 1, 0.0);
    let (top, least) = (math::pow2(500), math::pow2(-1000));
    let gf = g as f64;
    let mode = (((gf + 1.0) * p) as usize).min(g);
    out[mode] = top;
    let (mut first, mut last, mut sum) = (mode, mode, top);
    let mut term = top;
    while last < g {
        let k = last as f64;
        term *= (gf - k) * p / ((k + 1.0) * q);
        if term < least {
            break;
        }
        last += 1;
        out[last] = term;
        sum += term;
    }
    term = top;
    while first > 0 {
        let k = first as f64;
        term *= k * q / ((gf - k + 1.0) * p);
        if term < least {
            break;
        }
        first -= 1;
        out[first] = term;
        sum += term;
    }
    // What rounding leaves of the sum minus 1 would add up over thousands of groups of the same
    // size (2e-13 at 3000). It goes to the mode, up to half an ulp of it.
    let (scale, mut total, mut low) = (top / sum, -top, 0.0);
    for x in &mut out[first..=last] {
        *x *= scale;
        let (s, e) = two_sum(total, *x);
        (total, low) = (s, low + e);
    }
    let (excess, peak) = (total + low, out[mode]);
    out[mode] = peak - excess;
    let left = (out[mode] - peak) + excess;
    out.truncate(last + 1);
    out.drain(..first);
    (first, left / top)
}

/// Values summed at once by `peaked_dot`.
const LANES: usize = 8;

/// `Σ x[k]·y[k]` of the same length, for products that are log-concave in `k`
/// (one peak, and the ratio of neighbours falls all the way), from `start`
/// outwards. Each direction ends where the products left, at most a geometric
/// series of the last ratio, are below 1e-17 of the sum.
fn peaked_dot(x: &[f64], y: &[f64], start: usize) -> f64 {
    let mut acc = [0.0; LANES];
    let ((xd, xu), (yd, yu)) = (x.split_at(start), y.split_at(start));
    let (xu, yu) = (xu.chunks_exact(LANES), yu.chunks_exact(LANES));
    let (xd, yd) = (xd.rchunks_exact(LANES), yd.rchunks_exact(LANES));
    let rest = (xu.remainder(), yu.remainder());
    add_blocks(&mut acc, xu.zip(yu), rest, LANES - 1, LANES - 2);
    let rest = (xd.remainder(), yd.remainder());
    add_blocks(&mut acc, xd.zip(yd), rest, 0, 1);
    acc.iter().sum()
}

/// One direction of `peaked_dot`: blocks of `LANES`, the outermost product of
/// each at `last` and the one before it at `before`, then the rest.
fn add_blocks<'a>(
    acc: &mut [f64; LANES],
    blocks: impl Iterator<Item = (&'a [f64], &'a [f64])>,
    rest: (&[f64], &[f64]),
    last: usize,
    before: usize,
) {
    for (a, b) in blocks {
        for l in 0..LANES {
            acc[l] += a[l] * b[l];
        }
        let sum = (acc[0] + acc[1] + acc[2] + acc[3]) + (acc[4] + acc[5] + acc[6] + acc[7]);
        if tail_done(a[last] * b[last], a[before] * b[before], 1e-17 * sum) {
            return;
        }
    }
    for (s, (a, b)) in acc.iter_mut().zip(rest.0.iter().zip(rest.1)) {
        *s += a * b;
    }
}

/// Whether the terms after `term` in a log-concave series, at most
/// `term·r/(1 − r)` with `r = term/before < 1`, are below `small`. After a term
/// that is 0 by underflow, once the sum is not 0, there are only smaller ones.
fn tail_done(term: f64, before: f64, small: f64) -> bool {
    term <= small * (1.0 - term / before) || term == 0.0 && small > 0.0
}

/// `P(m·n·D ≥ dmn)` under the null, exact (after Schröer & Trenkler 1995). The
/// p-value is the probability that a random path from (0, 0) to (m, n), a step
/// right for an A value and up for a B value, touches a checked point
/// `(i, t − i)` (one where `t` ends a tie group) that violates the bound. The
/// path is a walk that steps right with any fixed probability `pa`, given that
/// it ends at (m, n), so the p-value is the sum over the checked points past
/// the bound of `P(walk gets there, no touch before)·P(from there to
/// (m, n))/P(walk ends at (m, n))`. `v(i)`, the first factor, goes from one
/// tie-group end to the next by the binomial probabilities of the group. Only
/// positive terms, never `1 − P(no touch)`.
///
/// `v` starts as one point, and both the sum with a binomial count and leaving
/// out the counts past a bound keep a sequence log-concave. So every sum here
/// has one peak and can end on a geometric series (`tail_done`), however small
/// the p-value. One-sided, paths more than `5·√(m·n·(m + n))` on the other
/// side of the diagonal are left out: for one that goes there and also touches
/// the bound the reflection principle gives, in the limit, e⁻⁵⁰ of the p-value.
///
/// O(m) memory. Time: `walk_cost`.
#[expect(clippy::too_many_lines, reason = "one loop over one row")]
pub(super) fn smirnov2_walk_sf(p: &Pooled2, dmn: u64, side: Sidedness) -> f64 {
    if dmn == 0 {
        return 1.0;
    }
    if u128::from(dmn) > u128::from(p.m) * u128::from(p.n) {
        return 0.0;
    }
    let (m, n) = if matches!(side, Sidedness::Less) {
        (p.n, p.m)
    } else {
        (p.m, p.n)
    };
    let size = m + n;
    // m/N keeps the walk near the paths that count. Shares like 1/3 itself round the same way at
    // every step, 1.3e-13 over 87 000 values, so the smaller one is moved a little. One minus a
    // share of at least ½ is exact, so the two sum to 1 without rounding.
    let major = 1.0 - m.min(n) as f64 / size as f64 * (1.0 - 1e-7);
    let (pa, pb) = if m >= n {
        (major, 1.0 - major)
    } else {
        (1.0 - major, major)
    };
    // One-sided, the counts kept below the first one past the bound.
    let scale = math::sqrt(m as f64 * n as f64 * size as f64);
    let kept = ((dmn as f64 + 5.0 * scale) / size as f64) as u64 + 2;
    let mut up = Edge::new(m, size, pa, pb, dmn);
    // The bound below the diagonal is the same for the counts of B.
    let mut down = matches!(side, Sidedness::TwoSided).then(|| Edge::new(n, size, pb, pa, dmn));
    // Factors 2⁵⁰⁰ on v, the steps and `reach` keep all that matters to p out of the subnormals.
    let (big, unit) = (math::pow2(500), math::pow2(-500));
    // v(i) is v[PAD + i], for i in lo..=hi, with PAD zeros on either side.
    const PAD: usize = 3;
    let len = m as usize + 1 + 2 * PAD;
    let (mut v, mut new) = (alloc::vec![0.0; len], alloc::vec![0.0; len]);
    v[PAD] = big;
    let (mut lo, mut hi, mut t0, mut touched) = (0usize, 0usize, 0usize, 0.0);
    let mut lost = 0.0;
    // The steps of a group of `last_g` values: `fewest..=most` counts.
    let (mut steps, mut last_g, mut fewest, mut most) = (Vec::new(), 0, 0, 0);
    // The relative excess of the sum of the steps, for one group and for all up to t1: 5e-17 a
    // group adds up to 6e-13 over 13 000 of them.
    let (mut excess, mut drift) = (0.0, 0.0);
    // After the last group the path is at (m, n), within the bounds.
    for t1 in (1..p.end.len()).filter(|&t| p.end[t - 1]) {
        let g = t1 - t0;
        up.advance(t1 as u64);
        // The counts within the bounds.
        let hi1 = (up.i - 1).min(m) as usize;
        let lo1 = if let Some(down) = &mut down {
            down.advance(t1 as u64);
            (t1 as u64 + 1).saturating_sub(down.i) as usize
        } else {
            up.i.saturating_sub(kept) as usize
        };
        if lo1 > hi1 {
            return 1.0;
        }
        // Every step on the whole row, or for each count only the steps that matter: about 17
        // standard deviations of the group, at three times the time each.
        let whole = g as f64 <= 48.0 * (1.0 + math::sqrt(g as f64 * pa * pb));
        if g != last_g {
            (fewest, excess) = binomial_steps(g, pa, pb, &mut steps);
            most = fewest + steps.len() - 1;
            if whole {
                steps.iter_mut().for_each(|x| *x *= unit);
                steps.resize(steps.len().next_multiple_of(4), 0.0);
            } else {
                steps.reverse();
            }
            last_g = g;
        }
        drift += excess;
        let (bottom, top) = (lo + fewest, (hi + most).min(m as usize));
        let row = &mut new[PAD + bottom..=PAD + top];
        if g == 1 {
            // Half the time of the general pass, for data that are mostly untied.
            let (none, one) = (steps[0], steps[1]);
            let below = &v[PAD - 1 + lo..=PAD + hi + 1];
            for ((x, a), b) in row.iter_mut().zip(below).zip(&below[1..]) {
                *x = none * b + one * a;
            }
        } else if whole {
            row.fill(0.0);
            for (from, s) in (0..row.len()).step_by(4).zip(steps.chunks_exact(4)) {
                for (x, w) in row[from..].iter_mut().zip(v[lo..=hi + 2 * PAD].windows(4)) {
                    *x += (s[0] * w[3] + s[1] * w[2]) + (s[2] * w[1] + s[3] * w[0]);
                }
            }
        }
        let share = t0 as f64 / t1 as f64;
        let sum_at = |i1: usize| {
            // i0 over a..=b; the step i1 − i0 is steps[most − i1 + i0].
            let (a, b) = (lo.max(i1.saturating_sub(most)), hi.min(i1 - fewest));
            let start = ((i1 as f64 * share) as usize).clamp(a, b) - a;
            let from = most + a - i1;
            unit * peaked_dot(&v[PAD + a..=PAD + b], &steps[from..=from + b - a], start)
        };
        // The paths that land past a bound, outwards from it.
        for (edge, below) in [(Some(&up), false), (down.as_ref(), true)] {
            let Some(edge) = edge else { continue };
            // Added one by one, the terms below half an ulp of `touched` would all be lost: -1e-14
            // at 100 groups. So each group is summed first.
            let (mut i, mut before, mut part) = (edge.i, 0.0, 0.0);
            let mut reach = edge.reach.0 + (edge.reach.1 - edge.reach.0 * drift);
            loop {
                let i1 = if below {
                    (t1 as u64).checked_sub(i)
                } else {
                    Some(i)
                };
                let Some(i1) = i1.filter(|&i1| i1 >= bottom as u64 && i1 <= top as u64) else {
                    break;
                };
                let i1 = i1 as usize;
                let x = reach * if whole { new[PAD + i1] } else { sum_at(i1) };
                part += x;
                if tail_done(x, before, 1e-20 * (touched + part)) {
                    break;
                }
                before = x;
                reach *= edge.ratio(i).0;
                i += 1;
            }
            let (sum, low) = two_sum(touched, part);
            (touched, lost) = (sum, lost + low);
        }
        (lo, hi) = {
            let (mut l, mut h) = (lo1.max(bottom), hi1.min(top));
            if !whole {
                for i1 in l..=h {
                    new[PAD + i1] = sum_at(i1);
                }
            }
            // Counts below 2⁻¹²⁰⁰ add nothing to a p-value in f64.
            while l < h && new[PAD + l] < math::pow2(-700) {
                l += 1;
            }
            while l < h && new[PAD + h] < math::pow2(-700) {
                h -= 1;
            }
            (l, h)
        };
        if lo > hi {
            break;
        }
        new[lo..PAD + lo].fill(0.0);
        new[PAD + hi + 1..=2 * PAD + hi].fill(0.0);
        core::mem::swap(&mut v, &mut new);
        t0 = t1;
    }
    // The sum rounds to just above 1 where the p-value is 1.
    ((touched + lost) * unit * unit).min(1.0)
}

/// Largest `m·n` at which the p-value is exact whatever the data and the side.
const EXACT_MAX_POINTS: u128 = 1_000_000;

/// The p-value is also exact when the smaller sample is at most this: the
/// count then costs a few times the sort of the values, whatever the larger
/// size.
const EXACT_MIN_SIZE: u64 = 20;

/// Largest `m·n·(m + n)` at which the two-sided p-value of samples without
/// ties is counted over the lattice points. `smirnov2_strip_sf` visits about
/// `2z·√(m·n·(m + n))` of them there, `z = dmn/√(m·n·(m + n))`: at the bound
/// 0.7 million at `z = 1.36` (p = 0.05), fewer than `EXACT_MAX_POINTS`. Past it
/// `smirnov2_walk_sf` is several times faster.
const STRIP_MAX: u128 = 62_500_000_000;

/// Largest cost at which the p-value is always exact, in the unit of
/// `walk_cost`: about 50 ms at most on a 5 GHz core.
const WALK_MAX: f64 = 1.75e8;

/// The same where the large-sample form is expected to be off by more than 1%:
/// up to about 0.9 s.
const WALK_MAX_ROUGH: f64 = 5e9;

/// Size of the smaller sample from which the large-sample form is within 1% of
/// the exact p-value, for p above `ROUGH_P` and when it gave up no checks: at
/// most 0.9% off in 989 random cases. Below it the error reaches 2.3%.
const ROUGH_SIZE: u64 = 5000;

/// The p-value below which the relative error of the large-sample form grows
/// without a limit.
const ROUGH_P: f64 = 1e-8;

/// The cost of `smirnov2_walk_sf` in products of 0.1 to 0.25 ns: the counts
/// within the bounds (`2z·√(m·n/(m + n))` two-sided), and with a large group
/// some past them, times the steps of the group, summed over all groups but the
/// last; and 80 for each pooled value and bound before the last group.
fn walk_cost(p: &Pooled2, z: f64, side: Sidedness) -> f64 {
    let (m, n, size) = (p.m as f64, p.n as f64, (p.m + p.n) as f64);
    let (bounds, reach) = if matches!(side, Sidedness::TwoSided) {
        (2.0, 2.0 * z)
    } else {
        (1.0, z + 5.0)
    };
    let counts = (reach * math::sqrt(m * n / size)).min(m.min(n)) + 10.0;
    let (mut cost, mut t0) = (0.0, 0);
    for t in (1..p.end.len()).filter(|&t| p.end[t - 1]) {
        let g = (t - t0) as f64;
        // Of the count in the group, given the count at its end.
        let sd = math::sqrt(g * t0 as f64 / t as f64 * (m / size) * (n / size));
        cost += (g + 2.0).min(56.0 * (1.0 + sd)) * (counts + (2.0 * z + 8.0) * sd);
        t0 = t;
    }
    cost + 80.0 * bounds * t0 as f64
}

/// p-value of `TwoSampleH::Ks` for `m·n·D = dmn`. Exact (`smirnov2_exact_sf`)
/// when `m·n ≤ EXACT_MAX_POINTS` or `min(m, n) ≤ EXACT_MIN_SIZE`, without ties
/// also when `m = n`, or two-sided when `m·n·(m + n) ≤ STRIP_MAX`. For other
/// data exact by `smirnov2_walk_sf` up to the cost `WALK_MAX`, or
/// `WALK_MAX_ROUGH` where the large-sample form is rough, and otherwise that
/// form (`smirnov2_limit_sf`).
pub(in crate::htest) fn smirnov2_sf(p: &Pooled2, dmn: u64, side: Sidedness) -> f64 {
    // `_ks2_large_rows` in scripts/gen_oracle.py has samples on both sides of `WALK_MAX`;
    // change together.
    let (m, n) = (u128::from(p.m), u128::from(p.n));
    let two_sided = matches!(side, Sidedness::TwoSided);
    let z = dmn as f64 / math::sqrt((m * n) as f64 * (m + n) as f64);
    // At each of the at most m + n checked points the bound is passed with a probability of
    // at most e^(−2z²·M/(M + 1)), M the larger size (Serfling 1974, Corollary 1.1): 0 in f64.
    let large = m.max(n) as f64;
    if 2.0 * z * z * large / (large + 1.0) > 746.0 + math::log(2.0 * (m + n) as f64) {
        return 0.0;
    }
    if m * n <= EXACT_MAX_POINTS
        || p.m.min(p.n) <= EXACT_MIN_SIZE
        || (m == n || two_sided && m * n <= STRIP_MAX / (m + n)) && !p.end.contains(&false)
    {
        return smirnov2_exact_sf(p, dmn, side);
    }
    let cost = walk_cost(p, z, side);
    if cost > WALK_MAX {
        let (sf, merged) = smirnov2_limit_sf(p, dmn, side);
        let rough = merged || p.m.min(p.n) < ROUGH_SIZE || sf < ROUGH_P;
        if !rough || cost > WALK_MAX_ROUGH {
            return sf;
        }
    }
    smirnov2_walk_sf(p, dmn, side)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn untied(m: u64, n: u64) -> Pooled2 {
        Pooled2 {
            order: Vec::new(),
            in_a: Vec::new(),
            end: alloc::vec![true; (m + n) as usize],
            m,
            n,
        }
    }

    /// The recurrence of `smirnov2_strip_sf` over every lattice point, a point
    /// violating the bound only where `i + j` ends a tie group.
    fn full_count_sf(p: &Pooled2, dmn: u64, side: Sidedness) -> f64 {
        let (m, n) = (p.m as usize, p.n as usize);
        let (mf, nf, d) = (i128::from(p.m), i128::from(p.n), i128::from(dmn));
        let hit = |i: usize, j: usize| {
            if i + j == 0 || !p.end[i + j - 1] {
                return false;
            }
            let diff = i as i128 * nf - j as i128 * mf;
            match side {
                Sidedness::Greater => diff >= d,
                Sidedness::Less => -diff >= d,
                Sidedness::TwoSided => diff.abs() >= d,
            }
        };
        // row[j] holds w(i, j) for the current i.
        let mut row = alloc::vec![0.0; n + 1];
        for i in 0..=m {
            for j in 0..=n {
                row[j] = if hit(i, j) {
                    1.0
                } else if i + j == 0 {
                    0.0
                } else {
                    let s = (i + j) as f64;
                    let left = row[j] * (i as f64 / s);
                    let down = if j > 0 {
                        row[j - 1] * (j as f64 / s)
                    } else {
                        0.0
                    };
                    left + down
                };
            }
        }
        row[n]
    }

    // The strip count and the closed form against the count over every lattice
    // point, for statistics from below the smallest attainable one to above the
    // largest. The strip count is the same to the last bit; `Less` swaps the
    // samples, so it sums in another order.
    #[test]
    fn untied_routes_equal_the_full_count() {
        let (mut bitwise, mut close) = (0, 0);
        for (m, n) in [
            (1, 1),
            (1, 7),
            (5, 2),
            (6, 9),
            (13, 13),
            (20, 31),
            (64, 64),
            (40, 100),
        ] {
            let p = untied(m, n);
            let step = (m * n / 97).max(1);
            for dmn in (0..=m * n + step).step_by(step as usize) {
                for side in [Sidedness::TwoSided, Sidedness::Greater, Sidedness::Less] {
                    let (got, want) = (
                        smirnov2_exact_sf(&p, dmn, side),
                        full_count_sf(&p, dmn, side),
                    );
                    if m != n && !matches!(side, Sidedness::Less) {
                        assert_eq!(got.to_bits(), want.to_bits(), "{m} {n} {dmn} {side:?}");
                        bitwise += 1;
                    } else {
                        assert!(
                            (got - want).abs() <= 1e-13 * want,
                            "{m} {n} {dmn} {side:?}: {got:e} vs {want:e}"
                        );
                        close += 1;
                    }
                }
            }
        }
        assert_eq!((bitwise, close), (562, 1100));
    }

    // One hypergeometric step from each tie-group end to the next against the
    // count over every lattice point, on random tie patterns from almost
    // untied to a few groups, for statistics from 0 to above the largest.
    #[test]
    fn tied_steps_equal_the_full_count() {
        let mut state = 3u64;
        let mut draw = |n: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) % n
        };
        let (mut positive, mut zero) = (0, 0);
        for case in 0..600 {
            let top = if case % 20 == 0 { 300 } else { 40 };
            let (m, n) = (1 + draw(top), 1 + draw(top));
            let one_in = [1, 2, 5, 20, 50][case % 5];
            let mut p = untied(m, n);
            for end in &mut p.end {
                *end = draw(one_in) == 0;
            }
            p.end[(m + n) as usize - 1] = true;
            for side in [Sidedness::TwoSided, Sidedness::Greater, Sidedness::Less] {
                let dmn = draw(m * n + 2);
                let dmn = if case % 2 == 0 { dmn / 4 } else { dmn };
                let (got, want) = (
                    smirnov2_walk_sf(&p, dmn, side),
                    full_count_sf(&p, dmn, side),
                );
                assert!(
                    (got - want).abs() <= 1e-13 * want,
                    "{case}: {m} {n} {dmn} {side:?}: {got:e} vs {want:e}"
                );
                if want > 0.0 {
                    positive += 1;
                } else {
                    zero += 1;
                }
            }
        }
        assert_eq!((positive, zero), (1446, 354));
    }

    // Above `WALK_MAX` the exact p for a small sample, a far tail and groups that the
    // large-sample form merges; that form for data where it is good.
    #[test]
    fn large_route_follows_the_error() {
        let equal = |m: u64, n: u64, g: u64| {
            let mut p = untied(m, n);
            for (t, end) in (1..).zip(&mut p.end) {
                *end = t % g == 0 || t == m + n;
            }
            p
        };
        let mut merging = equal(150_000, 150_000, 400);
        for t in (0..300_000).step_by(2000) {
            merging.end[t + 100] = true;
        }
        for (name, p, z, exact) in [
            ("small sample", equal(3000, 1_200_000, 9000), 1.2, true),
            ("far tail", equal(100_000, 100_000, 2000), 3.5, true),
            ("merged groups", merging, 1.2, true),
            ("equal groups", equal(100_000, 100_000, 1000), 1.5, false),
            ("small sample, no ties", untied(3000, 700_000), 1.2, true),
            ("no ties", untied(60_000, 90_000), 1.4, false),
        ] {
            let dmn = (z * math::sqrt((p.m * p.n) as f64 * (p.m + p.n) as f64)) as u64;
            let cost = walk_cost(&p, z, Sidedness::TwoSided);
            assert!(cost > WALK_MAX && cost < WALK_MAX_ROUGH, "{name}: {cost:e}");
            let (form, _) = smirnov2_limit_sf(&p, dmn, Sidedness::TwoSided);
            let got = smirnov2_sf(&p, dmn, Sidedness::TwoSided);
            assert_eq!(got != form, exact, "{name}: {got:e}");
        }
    }

    // Two counts of the same paths. With a share of exactly 1/3 the walk is 6e-14 off here.
    #[test]
    fn walk_keeps_digits_at_a_simple_share() {
        let (m, n) = (13_743, 27_486);
        let dmn = 13_743 * 299;
        let walk = smirnov2_walk_sf(&untied(m, n), dmn, Sidedness::TwoSided);
        let strip = smirnov2_strip_sf(m as usize, n as usize, dmn, true);
        assert!((walk / strip - 1.0).abs() < 2e-14, "{walk:e} vs {strip:e}");
    }

    // Past the tail bound `smirnov2_sf` returns 0. The count itself ends a few
    // units of the smallest subnormal above it: means of such numbers round up.
    #[test]
    fn tail_bound_is_zero() {
        let mut p = untied(1500, 1500);
        p.end[700] = false;
        for side in [Sidedness::TwoSided, Sidedness::Greater, Sidedness::Less] {
            assert!(smirnov2_walk_sf(&p, 1500 * 1090, side) < 1e-321);
            assert_eq!(smirnov2_sf(&p, 1500 * 1090, side), 0.0);
            assert!(smirnov2_walk_sf(&p, 1500 * 1000, side) > 0.0);
        }
    }

    // Every pair of samples has n·D ≥ 1, so the tail there is 1, not above it.
    #[test]
    fn equal_sizes_tail_is_at_most_one() {
        for n in [1, 4, 100, 1000] {
            let p = smirnov2_equal_sf(n, 1, true);
            assert!(p <= 1.0 && p > 1.0 - 1e-14, "n {n}: {p:e}");
        }
    }

    // Each sample sorted alone and merged against the index sort of the pooled
    // values: the same statistic and tie groups, with ties, both signs, ±0, ±∞
    // and subnormals in the data.
    #[test]
    fn merged_matches_pooled() {
        let special = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            5e-324,
            -5e-324,
        ];
        let mut state = 7u64;
        let mut draw = |kind: usize| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = (state >> 11) as f64 / (1u64 << 53) as f64;
            match kind {
                0 => u,
                1 => (u * 20.0).floor(),
                2 => (u - 0.5) * 1e300,
                _ => special[(u * 8.0) as usize],
            }
        };
        let mut checked = 0;
        for (m, n) in [(1, 1), (2, 7), (30, 30), (57, 300), (300, 300), (500, 20)] {
            for kind in 0..4 {
                let a: Vec<f64> = (0..m).map(|_| draw(kind)).collect();
                let b: Vec<f64> = (0..n).map(|_| draw(kind)).collect();
                let pooled = pooled2(&a, &b);
                for side in [Sidedness::TwoSided, Sidedness::Greater, Sidedness::Less] {
                    let (dmn, merged) = ks2_merged(&a, &b, side);
                    assert_eq!(dmn, ks2_stat(&pooled, side), "{m} {n} {kind} {side:?}");
                    assert_eq!(merged.end, pooled.end, "{m} {n} {kind}");
                    assert_eq!((merged.m, merged.n), (pooled.m, pooled.n));
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 72);
    }
}
