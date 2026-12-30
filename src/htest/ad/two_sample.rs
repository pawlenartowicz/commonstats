//! The two-sample Anderson–Darling statistic and its null distribution given
//! the ties: under the null every split of the pooled values into the two
//! samples is equally likely.
//!
//! - F. W. Scholz & M. A. Stephens (1987), "K-sample Anderson–Darling tests",
//!   J. Am. Stat. Assoc. 82(399), 918–924.
//!
//! Below, `m ≤ n` are the sizes of the smaller sample A and the other one,
//! `N = m + n`, and `l` the sizes of the tie groups in the order of the values.
//! The first of these that applies gives p:
//!
//! 1. Every split: `m = 1`, or at most 64 tie groups and at most 500 000 splits or
//!    ways to divide the groups.
//! 2. The limit law scaled to the exact variance: no ties, `m·n ≥ 40 000`, `m ≥ 20`.
//! 3. A sum on a grid: `m ≤ 240`, or fewer than 100 values of A expected outside
//!    the largest tie group.
//! 4. A normal form for the counts of A. Where fewer than 100 of them are expected
//!    above the last group with 5% of all values, and at most 10% of all values are
//!    there, that count has its exact probabilities.
//!
//! Where 100 values are expected outside, p jumps by up to 8% between 3 and 4. In
//! 2 to 4, p is at least the probability of the observed split. At large sizes a p
//! below 1e-20 can be too large.

use super::limit_sf;
use crate::accum::Accumulator;
use crate::accum::simple::Sum;
use crate::htest::ks::Pooled2;
use crate::htest::rank_ties::{Complex, cis, mul};
use crate::math;
use crate::special::ln_gamma;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::f64::consts::PI;

/// Most tie groups, and most splits or ways to divide the tie groups between
/// the samples, for the count over all of them.
const MAX_GROUPS: usize = 64;
const MAX_SPLITS: f64 = 500_000.0;

/// Without ties the limit law serves from this `m·n` and this `m` on.
const LIMIT_MIN_PAIRS: u64 = 40_000;
const LIMIT_MIN_SIZE: u64 = 20;

/// With fewer values of A than this expected outside the largest tie group, or
/// above the last large one, their count is too far from normal.
const FEW: f64 = 100.0;

/// The most values of A the grid follows on one side of the largest tie group.
/// Where fewer than `FEW` are expected, more have a chance below 1e-29.
const WINDOW: u64 = 240;

/// Smaller probabilities are left out of the grid at large sizes.
const TINY: f64 = 1e-25;

/// Multiplications on the grid for which its steps are made finer.
const WORK: usize = 500_000_000;

/// The grid takes up to 8000 steps, not 1000, where the largest tie group holds
/// more than this share of the values: many splits can then have almost the same A².
const DOMINANT: f64 = 0.4;

/// `(1/(m·n))·Σ_j l_j·(N·M_j − m·B_j)²/(B_j·(N − B_j))` over the tie groups but
/// the last, with `B_j` the values and `M_j` those of A up to the end of group
/// `j`: equation 6 of Scholz & Stephens for two samples, not standardized.
pub(in crate::htest) fn ad2_stat(p: &Pooled2) -> f64 {
    let (mut taken, mut before, mut sum) = (0, 0, Sum::empty());
    for ((seen, &is_a), &end) in (1..).zip(&p.in_a).zip(&p.end) {
        taken += u64::from(is_a);
        if end {
            sum.update(term(taken, seen - before, seen, (p.m, p.n)));
            before = seen;
        }
    }
    sum.finalize() / (p.m * p.n) as f64
}

/// The term of a group of `l` values, times `m·n`, with `taken` values of A
/// among the `seen` ones up to its end. `N·M − m·B = M·n − (B − M)·m` is exact:
/// there are at most 2³² values, so both products are at most 2⁶².
fn term(taken: u64, l: u64, seen: u64, (m, n): (u64, u64)) -> f64 {
    let rest = m + n - seen;
    if rest == 0 {
        return 0.0;
    }
    let d = ((taken * n) as i64 - ((seen - taken) * m) as i64) as f64;
    d * d / (seen * rest) as f64 * l as f64
}

/// The share of the splits whose A² is at least `a`, the statistic of `p`.
pub(in crate::htest) fn ad2_sf(p: &Pooled2, a: f64) -> f64 {
    if a <= 0.0 {
        return 1.0;
    }
    let (m, n) = (p.m.min(p.n), p.m.max(p.n));
    // The logarithm of the splits that divide the tie groups as `p` does.
    let (mut l, mut ln_same) = (Vec::new(), 0.0);
    let (mut size, mut taken) = (0, 0);
    for (&is_a, &end) in p.in_a.iter().zip(&p.end) {
        size += 1;
        taken += u64::from(is_a);
        if end {
            l.push(size);
            ln_same += ln_choose(size, taken);
            (size, taken) = (0, 0);
        }
    }
    // The observed split has this A², and without ties its reverse too.
    let same = if l.len() as u64 == m + n { 2.0 } else { 1.0 };
    tail(&l, (m, n), a)
        .max(same * math::exp(ln_same - ln_choose(m + n, m)))
        .min(1.0)
}

/// `P(A² ≥ a)` for tie groups of the sizes `l`.
fn tail(l: &[u64], sizes: (u64, u64), a: f64) -> f64 {
    let (m, n) = sizes;
    // Splits that are equal on paper can differ by the rounding of the sum.
    let least = a * (1.0 - (l.len() + 8) as f64 * f64::EPSILON);
    let largest = l.iter().max().unwrap_or(&0);
    if m == 1 {
        one_value_sf(l, n, least)
    } else if few_splits(l, sizes) {
        let least = least * (m * n) as f64;
        Splits { l, sizes, least }.reach(0, 0, m, 0.0, &mut Vec::new())
    } else if l.len() as u64 == m + n && m * n >= LIMIT_MIN_PAIRS && m >= LIMIT_MIN_SIZE {
        limit_sf(1.0 + (a - 1.0) * math::sqrt(2.0 * (PI * PI - 9.0) / 3.0 / variance(m, n)))
    } else if m <= WINDOW || expected(m + n - largest, sizes) < FEW {
        let steps = if *largest as f64 > DOMINANT * (m + n) as f64 {
            8000
        } else {
            1000
        };
        grid_sf(&blocks(l, (20_000 / m).max(100)), sizes, least, steps)
    } else {
        normal_sf(&blocks(l, 1000), sizes, a)
    }
}

/// The mean count of A among `count` values.
fn expected(count: u64, (m, n): (u64, u64)) -> f64 {
    count as f64 * (m as f64 / (m + n) as f64)
}

/// `ln C(n, k)`, the same bits for `k` and `n − k`.
fn ln_choose(n: u64, k: u64) -> f64 {
    let k = k.min(n - k);
    if k == 0 {
        return 0.0;
    }
    let ln_factorial = |i: u64| ln_gamma(i as f64 + 1.0);
    ln_factorial(n) - ln_factorial(k) - ln_factorial(n - k)
}

/// The share of the `N` positions of a single value of A with A² at least
/// `least`. In group `g`, `n·A² = Σ_(j<g) l_j·B_j/(N − B_j) +
/// Σ_(g≤j) l_j·(N − B_j)/B_j` over the groups but the last. Each step takes one
/// term out of the second sum, the same f64 that went in.
fn one_value_sf(l: &[u64], n: u64, least: f64) -> f64 {
    let total = n + 1;
    // The parts of a group whose end is at `seen`, with the value above it and
    // up to it.
    let parts = |l: u64, seen: u64| {
        let (l, seen, rest) = (l as f64, seen as f64, (total - seen) as f64);
        (l * seen / rest, l * rest / seen)
    };
    let last = l.len() - 1;
    let (mut sum, mut seen) = (Sum::empty(), 0);
    for &l in &l[..last] {
        seen += l;
        sum.update(parts(l, seen).1);
    }
    let (mut reach, mut seen) = (0, 0);
    for (j, &l) in l.iter().enumerate() {
        if sum.finalize() >= least * n as f64 {
            reach += l;
        }
        if j < last {
            seen += l;
            let (above, up_to) = parts(l, seen);
            sum.update(-up_to);
            sum.update(above);
        }
    }
    reach as f64 / total as f64
}

/// Whether the count over all splits is short: at most `MAX_GROUPS` groups, and
/// at most `MAX_SPLITS` splits or ways to divide the groups between the samples.
fn few_splits(l: &[u64], (m, n): (u64, u64)) -> bool {
    // C(n, k), or some number above `MAX_SPLITS` where it is
    let choose = |n: u64, k: u64| {
        let mut c = 1.0;
        for i in 0..k.min(n - k) {
            c *= (n - i) as f64 / (i + 1) as f64;
            if c > MAX_SPLITS {
                break;
            }
        }
        c
    };
    // The counts of A in all groups but the largest fix the last one.
    let counts = |&l: &u64| l.min(m) as f64 + 1.0;
    let most = l.iter().map(counts).fold(1.0, f64::max);
    l.len() <= MAX_GROUPS
        && (choose(m + n, m) <= MAX_SPLITS
            || choose(m + l.len() as u64 - 1, m) <= MAX_SPLITS
            || l.iter().map(counts).product::<f64>() / most <= MAX_SPLITS)
}

/// Every split, tie group by tie group.
struct Splits<'a> {
    l: &'a [u64],
    sizes: (u64, u64),
    /// The least `m·n·A²` that counts.
    least: f64,
}

impl Splits<'_> {
    /// The share of the splits that reach `least`, of those with `left` values
    /// of A from group `g` on and the sum `sum` over the `seen` values before
    /// it. `rows` holds the probabilities of the calls in progress.
    fn reach(&self, g: usize, seen: u64, left: u64, sum: f64, rows: &mut Vec<f64>) -> f64 {
        if sum >= self.least {
            return 1.0;
        }
        if g + 1 == self.l.len() {
            return 0.0;
        }
        let (m, n) = self.sizes;
        let (l, start) = (self.l[g], rows.len());
        let fewest = chances(m + n - seen, l, left, 0.0, rows);
        let end = seen + l;
        let mut p = 0.0;
        for (x, i) in (fewest..).zip(start..rows.len()) {
            let sum = sum + term(m - left + x, l, end, self.sizes);
            p += rows[i] * self.reach(g + 1, end, left - x, sum, rows);
        }
        rows.truncate(start);
        p
    }
}

/// Appends to `out` the probabilities that a group of `l` of the `rest` values
/// has `x` of the `left` ones of A, for every possible `x` with at least `least`
/// times the largest probability, and returns the first `x`. By the ratio of
/// neighbours outwards from the mode, over their sum.
fn chances(rest: u64, l: u64, left: u64, least: f64, out: &mut Vec<f64>) -> u64 {
    let (first, last) = ((left + l).saturating_sub(rest), l.min(left));
    // At most (2³² + 1)·(2³¹ + 1): `left` is at most half of the values.
    let mode = ((l + 1) * (left + 1) / (rest + 2)).clamp(first, last);
    // P(x + 1)/P(x)
    let ratio = |x: u64| {
        let up = (l - x) as f64 * (left - x) as f64;
        up / ((x + 1) as f64 * (rest + x + 1 - l - left) as f64)
    };
    let start = out.len();
    let (mut x, mut p, mut sum) = (mode, 1.0, 0.0);
    while x > first {
        p /= ratio(x - 1);
        if p < least {
            break;
        }
        x -= 1;
        sum += p;
        out.push(p);
    }
    out[start..].reverse();
    let fewest = x;
    (x, p) = (mode, 1.0);
    loop {
        sum += p;
        out.push(p);
        if x == last {
            break;
        }
        p *= ratio(x);
        if p < least {
            break;
        }
        x += 1;
    }
    out[start..].iter_mut().for_each(|p| *p /= sum);
    fewest
}

/// Neighbouring tie groups joined to blocks, about `2·most` at worst.
/// A block of more than one group holds at most 1/`most` of the values outside
/// the largest group, and a quarter of the values before and of those after it.
/// The two bounds matter: with 1/`most` of all values, p at 0.02 is 5% too small
/// for 81 values above 1919 equal ones, and one large block next to a few last
/// values makes p at 1e-4 up to 30% too large.
fn blocks(l: &[u64], most: u64) -> Vec<u64> {
    let total: u64 = l.iter().sum();
    let cap = (total - l.iter().max().unwrap_or(&0)) / most;
    let mut out: Vec<u64> = Vec::new();
    let mut end = 0;
    for &l in l {
        end += l;
        if let Some(block) = out.last_mut() {
            let size = *block + l;
            if size <= cap && 4 * size <= (end - size).min(total - end) {
                *block = size;
                continue;
            }
        }
        out.push(l);
    }
    out
}

/// `P(A² ≥ a)` with the distribution of A² kept on 1000 steps from 0 to `a`, or up
/// to `steps` where the work allows, for each count of A outside the largest tie
/// group: those so far up to it, and those to come after it. A term that falls
/// between two cells is split between them, which keeps the mean. What passes `a`
/// is added to p, so only positive numbers are summed. The last cell is `a` itself.
///
/// The error is the width of a step: splits with an A² just below `a` can count
/// in part, and those at `a` count in part only.
fn grid_sf(l: &[u64], sizes: (u64, u64), a: f64, steps: usize) -> f64 {
    let (m, n) = sizes;
    let window = WINDOW.min(m);
    let large = m * n >= LIMIT_MIN_PAIRS && m >= LIMIT_MIN_SIZE;
    let tiny = if large { TINY } else { 0.0 };
    let largest = (0..l.len()).max_by_key(|&g| l[g]).unwrap_or(0);
    // The possible counts after `seen` values, up to or past the largest group.
    let counts = |past: bool, seen: u64| {
        let rest = m + n - seen;
        let (others, most) = if past { (seen, rest) } else { (rest, seen) };
        m.saturating_sub(others)..=most.min(window)
    };
    // The probabilities of the counts after group `g`, given `k` before it, and
    // the first of these counts.
    let step = |g: usize, seen: u64, k: u64, p: &mut Vec<f64>| {
        let rest = m + n - seen;
        p.clear();
        match g.cmp(&largest) {
            Ordering::Less => k + chances(rest, l[g], m - k, tiny, p),
            Ordering::Equal => chances(rest, rest - l[g], m - k, tiny, p),
            Ordering::Greater => chances(rest, rest - l[g], k, tiny, p),
        }
    };
    let (mut p, mut work, mut seen) = (Vec::new(), 0, 0);
    for (g, l) in l.iter().enumerate() {
        for k in counts(g > largest, seen) {
            step(g, seen, k, &mut p);
            // Moving a row on takes about as long as 2 multiplications a cell.
            work += p.len() + 2;
        }
        seen += l;
    }
    let cells = (WORK / work).clamp(1000, steps);
    let width = cells + 1;
    let row = |k: u64| k as usize * width..(k as usize + 1) * width;
    let per_cell = cells as f64 / (a * (m * n) as f64);
    let mut mass = alloc::vec![0.0; (window as usize + 1) * width];
    mass[0] = 1.0;
    let mut next = mass.clone();
    let (mut reach, mut seen) = (0.0, 0);
    for (g, &l) in l.iter().enumerate() {
        let end = seen + l;
        counts(g >= largest, end).for_each(|k| next[row(k)].fill(0.0));
        for k in counts(g > largest, seen) {
            let from = &mass[row(k)];
            let whole: f64 = from.iter().sum();
            if whole <= tiny {
                reach += whole;
                continue;
            }
            let first = step(g, seen, k, &mut p);
            for (k_end, &p) in (first..).zip(&p) {
                if k_end > window {
                    reach += p * whole;
                    continue;
                }
                for (to, from) in next[row(k_end)].iter_mut().zip(from) {
                    *to += p * from;
                }
            }
        }
        for k in counts(g >= largest, end) {
            let (from, to) = (&next[row(k)], &mut mass[row(k)]);
            let taken = if g < largest { k } else { m - k };
            let s = term(taken, l, end, sizes) * per_cell;
            // The cast saturates.
            let j = (s as usize).min(width);
            let f = s - j as f64;
            reach += from[width - j..].iter().sum::<f64>();
            to[..j].fill(0.0);
            if j < width {
                reach += f * from[cells - j];
                to[j] = (1.0 - f) * from[0];
                for (to, from) in to[j + 1..].iter_mut().zip(from.windows(2)) {
                    *to = f * from[0] + (1.0 - f) * from[1];
                }
            }
        }
        seen = end;
    }
    reach + mass[cells]
}

/// The variance of A² without ties (Scholz & Stephens).
fn variance(m: u64, n: u64) -> f64 {
    let total = m + n;
    // h = Σ_(i<N) 1/i and g = Σ_(i<j<N) 1/((N − i)·j)
    let (mut h, mut g) = (0.0, 0.0);
    for j in (2..total).rev() {
        h += 1.0 / j as f64;
        g += h / (total - j + 1) as f64;
    }
    h += 1.0;
    let sizes = 1.0 / m as f64 + 1.0 / n as f64;
    let a = 4.0 * g - 6.0 + (10.0 - 6.0 * g) * sizes;
    let b = 12.0 * g - 22.0 + 8.0 * h + (2.0 * g - 14.0 * h - 4.0) * sizes;
    let c = 36.0 * h + 4.0 + (2.0 * h - 6.0) * sizes;
    let t = total as f64;
    (((a * t + b) * t + c) * t + 24.0) / ((t - 1.0) * (t - 2.0) * (t - 3.0))
}

/// `P(A² ≥ a)` with the counts of A at the ends of the groups taken as normal,
/// with their exact covariance. Where few values of A are expected above the last
/// group with a twentieth of all values, the end of that group has a large weight
/// in A² and a count far from normal. Then p is the sum over that count, with its
/// exact probabilities and the normal form for the groups up to there. The groups
/// above, a small part of A², are at their mean given the count.
fn normal_sf(l: &[u64], sizes: (u64, u64), a: f64) -> f64 {
    let (m, n) = sizes;
    let total = m + n;
    let last = l.iter().rposition(|&l| 20 * l >= total).unwrap_or(0);
    let above: u64 = l[last + 1..].iter().sum();
    let (l, tail) = if 10 * above <= total && expected(above, sizes) < FEW {
        l.split_at(last + 1)
    } else {
        (l, &[][..])
    };
    let above: u64 = tail.iter().sum();
    // A² of the ends from `above` on, for r of A above: d²·even + r·(above − r)·spread,
    // with d = m·above − N·r
    let (mut even, mut spread, mut left) = (0.0, 0.0, above);
    for (&l, &next) in l[l.len() - 1..].iter().chain(tail).zip(tail) {
        let share = left as f64 / above as f64;
        let weight = l as f64 / (left as f64 * (total - left) as f64);
        even += weight * share * share;
        spread += weight * share * (1.0 - share) / (above.max(2) - 1) as f64;
        left -= next;
    }
    let (big_n, pairs) = (total as f64, (m * n) as f64);
    let spread = spread * big_n * big_n;
    // The rest is a Brownian bridge from 0 to d over `size` values.
    let size = (total - above) as f64;
    let mut p = Vec::new();
    let first = chances(total, above, m, TINY, &mut p);
    let one = |(r, p): (u64, &f64)| {
        let d = (m * above) as f64 - big_n * r as f64;
        let tail = d * d * even + (r * (above - r)) as f64 * spread;
        let in_l = (m - r) as f64;
        let variance = big_n * big_n * in_l * (size - in_l) / (size - 1.0);
        let mut seen = 0;
        let rows: Vec<[f64; 3]> = l
            .windows(2)
            .map(|w| {
                let (before, l) = (seen, w[0] as f64);
                seen += w[0];
                let (gap, next) = (l / size, w[1] as f64 / size);
                let beside = if before == 0 { 0.0 } else { 1.0 / (gap * gap) };
                [
                    l / (seen as f64 * (total - seen) as f64) * variance / pairs,
                    1.0 / gap + 1.0 / next,
                    beside,
                ]
            })
            .collect();
        let pull = d * size / l[l.len() - 1] as f64;
        p * bridge_sf(&rows, pull * pull / variance, a - tail / pairs)
    };
    (first..).zip(&p).map(one).sum()
}

/// `P(Q ≥ a)` for `Q = Σ_j w_j·X_j²` with X normal. Its inverse covariance has
/// three diagonals. Per row: `w_j`, the diagonal and the square of the element
/// beside it. The mean of X is the inverse covariance solved for `√pull` in the
/// last place and 0 elsewhere.
///
/// `E exp(−s·Q) = Π_j (q_j(s)/q_j(0))^(−½)·exp(½·pull·(1/q(s) − 1/q(0)))` with the
/// pivots `q_j` of `inverse + 2s·weights` and the last one `q`. p is the integral
/// of `exp(s·a)·E exp(−s·Q)/s` over a parabola around the singularities, which
/// are at real `s ≤ −s0`, by the trapezoidal rule (Weideman & Trefethen 2007,
/// Math. Comp. 76, 1341–1356).
fn bridge_sf(rows: &[[f64; 3]], pull: f64, a: f64) -> f64 {
    /// Points on one side of the parabola, the other is its mirror image.
    const POINTS: u32 = 32;
    if a <= 0.0 {
        return 1.0;
    }
    // ln(exp(s·a)·E exp(−s·Q)) for real s, ∞ up to −s0.
    let real = |s: f64| {
        let (mut q, mut q0, mut ln) = (1.0, 1.0, s * a);
        for [w, d, beside] in rows {
            q = d + 2.0 * s * w - beside / q;
            q0 = d - beside / q0;
            if q <= 0.0 {
                return f64::INFINITY;
            }
            ln -= 0.5 * math::log(q / q0);
        }
        ln + 0.5 * pull * (1.0 / q - 1.0 / q0)
    };
    let (mut low, mut high) = (0.0, 1.0);
    for _ in 0..64 {
        if real(-high) == f64::INFINITY {
            break;
        }
        (low, high) = (high, 2.0 * high);
    }
    for _ in 0..40 {
        let mid = 0.5 * (low + high);
        if real(-mid) == f64::INFINITY {
            high = mid;
        } else {
            low = mid;
        }
    }
    // The parabola crosses the real axis at c, where the integrand is least:
    // between −s0 and the pole at 0, where the integral is −p, or for `a` below
    // the mean right of the pole, where it is 1 − p.
    let left = real(1e-3 * low) > real(-1e-3 * low);
    let size = |s: f64| real(s) - math::log(s.abs());
    let (mut from, mut to) = (-low, 0.0);
    if !left {
        (from, to) = (0.0, 1.0 / a);
        for _ in 0..64 {
            to *= 2.0;
            if size(to) >= size(0.5 * to) {
                break;
            }
        }
    }
    for _ in 0..30 {
        let third = (to - from) / 3.0;
        if size(from + third) < size(to - third) {
            to -= third;
        } else {
            from += third;
        }
    }
    let c = 0.5 * (from + to);
    let mu = c + low;
    // s(u) = c − mu·u² + 2i·mu·u
    let at = |u: f64| {
        let s = (c - mu * u * u, 2.0 * mu * u);
        let (mut q, mut q0) = ((1.0, 0.0), 1.0);
        let (mut size, mut angle) = (s.0 * a, s.1 * a);
        for [w, d, beside] in rows {
            let r = over((*beside, 0.0), q);
            q = (d + 2.0 * s.0 * w - r.0, 2.0 * s.1 * w - r.1);
            q0 = d - beside / q0;
            let (re, im) = (q.0 / q0, q.1 / q0);
            size -= 0.25 * math::log(re * re + im * im);
            angle -= 0.5 * libm::atan2(im, re);
        }
        let last = over((0.5 * pull, 0.0), q);
        let (cos, sin) = cis(angle + last.1);
        let e = math::exp(size + last.0 - 0.5 * pull / q0);
        mul(over((e * cos, e * sin), s), (-2.0 * mu * u, 2.0 * mu)).1
    };
    // exp(s·a) is e⁻³⁸ of its largest value at the last point.
    let wide = math::sqrt(38.0 / (mu * a));
    let step = wide / f64::from(POINTS);
    let sum = at(0.0) + 2.0 * (1..=POINTS).map(|j| at(step * f64::from(j))).sum::<f64>();
    let integral = sum * step / (2.0 * PI);
    (if left { 0.0 - integral } else { 1.0 - integral }).clamp(0.0, 1.0)
}

fn over(a: Complex, b: Complex) -> Complex {
    let (re, im) = mul(a, (b.0, -b.1));
    let size = b.0 * b.0 + b.1 * b.1;
    (re / size, im / size)
}

#[cfg(test)]
mod tests {
    use super::{Splits, blocks, chances, few_splits, grid_sf, normal_sf, tail, variance};
    use crate::htest::ad::ad_sf;
    use alloc::vec;
    use alloc::vec::Vec;

    /// `P(A² ≥ a)` over every split.
    fn count(l: &[u64], sizes: (u64, u64), a: f64) -> f64 {
        let least = a * (1.0 - 1e-14) * (sizes.0 * sizes.1) as f64;
        let splits = Splits { l, sizes, least };
        splits.reach(0, 0, sizes.0, 0.0, &mut Vec::new())
    }

    /// `f` and `g` agree within `most` at each of `a`, where p of `g` goes from
    /// at least `from` to at most `to`.
    fn agree(
        name: &str,
        a: &[f64],
        (from, to): (f64, f64),
        most: f64,
        f: impl Fn(f64) -> f64,
        g: impl Fn(f64) -> f64,
    ) {
        let mut seen = (0.0f64, 1.0f64);
        for &a in a {
            let (p, q) = (f(a), g(a));
            let off = p / q - 1.0;
            std::println!("{name}, A² = {a}: {p:.3e}, {:+.2}%", 100.0 * off);
            assert!(off.abs() <= most, "{name}, A² = {a}: {p} for {q}");
            seen = (seen.0.max(q), seen.1.min(q));
        }
        assert!(seen.0 >= from && seen.1 <= to, "{name}: p in {seen:?}");
    }

    #[test]
    fn grid_against_count() {
        for (name, l, sizes, last) in [
            ("10 v 10", vec![1; 20], (10, 10), 5.2),
            ("4 levels, 40 v 40", vec![15, 25, 25, 15], (40, 40), 5.9),
        ] {
            assert!(few_splits(&l, sizes));
            let a = [0.5, 0.8, 1.2, 1.8, 2.5, 3.2, 4.5, last];
            let (grid, all) = (|a| grid_sf(&l, sizes, a, 1000), |a| count(&l, sizes, a));
            agree(name, &a, (0.5, 1e-3), 0.01, grid, all);
        }
    }

    // Few distinct values against very many, whose A² is that of the smaller
    // sample against a known distribution.
    #[test]
    fn lopsided_against_one_sample() {
        for m in [2, 5, 19] {
            let (l, sizes) = (vec![1; 1_000_000 + m as usize], (m, 1_000_000));
            let name = std::format!("{m} v 1e6");
            let two = |a| tail(&l, sizes, a);
            let one = |a| ad_sf(m as usize, a);
            agree(&name, &[2.5, 8.5], (0.05, 2e-4), 0.03, two, one);
        }
    }

    #[test]
    fn large_sample_forms_against_grid() {
        for (name, sizes) in [("200 v 200", (200, 200)), ("20 v 2000", (20, 2000))] {
            let l = vec![1; (sizes.0 + sizes.1) as usize];
            let (limit, grid) = (|a| tail(&l, sizes, a), |a| grid_sf(&l, sizes, a, 8000));
            agree(name, &[0.75, 3.9], (0.5, 0.01), 0.01, limit, grid);
        }
        let sizes = (200, 200);
        let half = [&[200][..], &[1; 200]].concat();
        for (name, l, a) in [
            ("one half equal", half, [0.6, 1.2, 3.0, 5.2]),
            ("5 levels", vec![40, 80, 160, 80, 40], [0.6, 1.2, 2.5, 4.0]),
        ] {
            let normal = |a| normal_sf(&l, sizes, a);
            agree(name, &a, (0.5, 0.01), 0.03, normal, |a| {
                grid_sf(&l, sizes, a, 8000)
            });
        }
    }

    // 18 values around 582 equal ones, 300 against 300: the largest group last,
    // in the middle and first.
    #[test]
    fn window_against_count() {
        let sizes = (300, 300);
        for (name, before, a) in [
            ("18 below", 18, [0.02, 0.06, 0.1, 0.16]),
            ("9 and 9", 9, [0.9, 1.5, 3.5, 6.0]),
            ("18 above", 0, [0.05, 2.5, 4.0, 8.5]),
        ] {
            let l = [vec![1; before], vec![582], vec![1; 18 - before]].concat();
            let (grid, all) = (|a| grid_sf(&l, sizes, a, 8000), |a| count(&l, sizes, a));
            agree(name, &a, (0.5, 0.005), 0.01, grid, all);
        }
    }

    // Few values above a large group and many below it.
    #[test]
    fn count_above_against_grid() {
        let sizes = (200, 200);
        for (name, above, a) in [
            ("6 above", vec![1; 6], [0.6, 4.5]),
            ("4 levels above", vec![9, 6, 3, 2], [0.6, 5.0]),
        ] {
            let big = 400 - 150 - above.iter().sum::<u64>();
            let l = [vec![1; 150], vec![big], above].concat();
            let (normal, grid) = (|a| normal_sf(&l, sizes, a), |a| grid_sf(&l, sizes, a, 8000));
            agree(name, &a, (0.5, 0.01), 0.03, normal, grid);
        }
    }

    // The 6 splits of 2 against 2 have A² = 5/3 twice and 2/3 four times.
    #[test]
    fn variance_of_all_splits() {
        assert!((variance(2, 2) - 2.0 / 9.0).abs() < 1e-14);
    }

    // Sizes whose binomial coefficients are far beyond f64, and groups that must
    // hold most of A.
    #[test]
    fn chances_of_large_groups() {
        for (rest, l, left, first, len) in [
            (4, 2, 2, 0, 3),
            (1 << 32, (1 << 32) - 3, 1 << 31, (1 << 31) - 3, 4),
            (1000, 999, 400, 399, 2),
            (100_000, 50_000, 50_000, 0, 50_001),
        ] {
            let mut p = vec![7.0];
            assert_eq!(chances(rest, l, left, 0.0, &mut p), first);
            assert_eq!(p.len(), len + 1);
            let mean: f64 = (0u32..).zip(&p[1..]).map(|(i, p)| f64::from(i) * p).sum();
            let want = l as f64 * (left as f64 / rest as f64) - first as f64;
            assert!((p[1..].iter().sum::<f64>() - 1.0).abs() < 1e-14);
            assert!((mean / want - 1.0).abs() < 1e-11, "{mean} for {want}");
        }
    }

    #[test]
    fn blocks_are_bounded() {
        for l in [
            vec![1; 5000],
            [vec![1; 2000], vec![1 << 31], vec![1; 2000]].concat(),
            [3, 1, 9, 1].repeat(700),
            vec![1; 1_000_000],
            vec![1, 1_000_000],
            vec![1_000_000, 1],
        ] {
            let out = blocks(&l, 1000);
            assert_eq!(out.iter().sum::<u64>(), l.iter().sum::<u64>());
            assert!((2..=2003).contains(&out.len()), "{}", out.len());
        }
    }
}
