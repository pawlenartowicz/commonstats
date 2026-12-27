//! Null distribution of the Mann–Whitney U with tied values: given the tie
//! groups of the pooled sample, every choice of the values of A is equally
//! likely.
//!
//! - B. Streitberg & J. Röhmel (1986), "Exact distributions for permutation and
//!   rank tests", Statist. Software Newsletter 12(1), 10–17.
//! - J. Robinson (1982), "Saddlepoint approximations for permutation tests and
//!   confidence intervals", J. R. Statist. Soc. B 44(1), 91–101.
//! - J. G. Booth & R. W. Butler (1990), "Randomization distributions and
//!   saddlepoint approximations in generalized linear models", Biometrika 77(4),
//!   787–796.
use crate::Sidedness;
use crate::dd::two_sum;
use crate::htest::rank_few::fourier_cdf;
use crate::htest::tails::normal_p;
use crate::math;
use crate::special::masses::binom_mass;
use alloc::vec::Vec;

/// Largest work of the exact p-value, by `Halves::cdf` or `inverted_cdf`, in units
/// of one addition of a row: 0.2 to 0.9 ns each, so about 50 ms.
pub(super) const EXACT_MAX_WORK: f64 = 1e8;

/// Largest work of `Halves::cdf` at which `inverted_cdf` is not tried first, 5 ms.
const QUICK_WORK: f64 = 1e7;

/// Largest number of f64 the exact p-value stores, 32 MB.
pub(super) const EXACT_MAX_CELLS: f64 = 4e6;

/// What one pass over a row costs beside its additions, in additions.
const PASS_WORK: f64 = 16.0;

/// What one product of the final sum costs, in additions.
const JOIN_WORK: f64 = 6.0;

/// What one stored number costs, in additions.
const CELL_WORK: f64 = 4.0;

/// What the number of ways to take `j` of a group costs, in additions.
const WAY_WORK: f64 = 200.0;

/// `inverted_cdf` leaves out factors below e^−40.
const NEGLIGIBLE: f64 = 40.0;

/// What one group costs in `inverted_cdf`, in additions: for an angle φ when it is
/// as far from the last group as that from the one before, and when it is not; for
/// an angle θ with up to 4 values, and with more.
const EVEN_WORK: f64 = 8.0;
const STEP_WORK: f64 = 50.0;
const POINT_WORK: f64 = 12.0;
const POWER_WORK: f64 = 50.0;

/// A tie group: twice its midrank, and its size.
pub(super) type Group = (u64, usize);

/// `P(U ≤ u)` of the Mann–Whitney U of a sample of `m` values, with `sizes` the
/// tie-group sizes of the pooled sample in the order of the values, at least two
/// groups. Exact within `EXACT_MAX_WORK`, by `Halves::cdf` or `inverted_cdf`,
/// else by `fourier_cdf` where that applies, else the saddlepoint approximation
/// (`saddle_cdf`). `P(U ≥ u)` is this for the
/// other sample.
pub(super) fn tied_cdf(u: f64, m: usize, sizes: &[u32]) -> f64 {
    let n = sizes.iter().map(|&t| t as usize).sum::<usize>();
    // The U of the smaller sample; the larger one's is the same with the order reversed.
    let flip = m > n - m;
    let m = m.min(n - m);
    let groups = if flip {
        tie_groups(sizes.iter().rev())
    } else {
        tie_groups(sizes.iter())
    };
    let mut sums = Vec::with_capacity(n + 1);
    sums.push(0);
    let mut sum = 0;
    for &(twice_rank, t) in &groups {
        for _ in 0..t {
            sum += twice_rank;
            sums.push(sum);
        }
    }
    let top = (2.0 * u) as u64 + m as u64 * (m as u64 + 1);
    // The largest U takes the last m values.
    if top >= sums[n] - sums[n - m] {
        return 1.0;
    }
    let (halves, work) = Halves::cheapest(&groups, m, top, &sums);
    if work > QUICK_WORK {
        // Up to half the time of the other exact way, if there is one.
        let most = if work > EXACT_MAX_WORK {
            EXACT_MAX_WORK
        } else {
            work / 2.0
        };
        if let Some(cdf) = inverted_cdf(top, m, &groups, &sums, most) {
            return cdf;
        }
    }
    if work > EXACT_MAX_WORK {
        return fourier_cdf(top, m, n, &groups).unwrap_or_else(|| saddle_cdf(u, m, n, &groups));
    }
    halves.cdf()
}

/// The tie groups of a sample from their sizes in ascending order of value; in
/// descending order those of the negated sample.
pub(super) fn tie_groups<'a>(sizes: impl Iterator<Item = &'a u32>) -> Vec<Group> {
    let mut below = 0;
    sizes
        .map(|&t| {
            let twice_rank = 2 * below + u64::from(t) + 1;
            below += u64::from(t);
            (twice_rank, t as usize)
        })
        .collect()
}

pub(super) fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// The common step of the doubled midranks of `groups`.
pub(super) fn step(groups: &[Group]) -> u64 {
    let steps = groups.iter().map(|g| g.0 - groups[0].0);
    steps.fold(0, gcd).max(1)
}

/// `C(t, 1), …, C(t, most)`, each from the one before.
pub(super) fn binomials(t: usize, most: usize) -> impl Iterator<Item = f64> {
    let mut ways = 1.0;
    (1..=most).map(move |j| {
        ways = ways * (t + 1 - j) as f64 / j as f64;
        ways
    })
}

/// The number of ways to take `j` of `t` values, up to `j = m`. With `tilt = p`
/// it carries the factor `p^j·(1 − p)^(t − j)`.
fn ways(t: usize, m: usize, tilt: Option<f64>) -> Vec<f64> {
    let most = t.min(m);
    if let Some(p) = tilt {
        let way = |j| binom_mass(j as f64, (t - j) as f64, p);
        return (0..=most).map(way).collect();
    }
    core::iter::once(1.0).chain(binomials(t, most)).collect()
}

/// Consecutive tie groups, the values `start..end` of the pooled sample, and the
/// number of ways to take `k` of them with a given sum of doubled midranks. Row
/// `k` starts at the smallest such sum, `low(k)`, and goes up by `step`.
struct Part<'a> {
    groups: &'a [Group],
    start: usize,
    end: usize,
    step: u64,
    /// The values taken from the whole pooled sample.
    m: usize,
    /// The largest sum of doubled midranks in the tail.
    top: u64,
    /// `sums[i]` is the sum of the `i` smallest doubled midranks of the pooled sample.
    sums: &'a [u64],
}

impl Part<'_> {
    fn low(&self, k: usize) -> u64 {
        self.sums[self.start + k] - self.sums[self.start]
    }

    /// The length of row `k` over the values before `at`.
    fn full(&self, at: usize, k: usize) -> u64 {
        (self.sums[at] - self.sums[at - k] - self.low(k)) / self.step + 1
    }

    /// The length of row `k` over the values before `at` without the sums that
    /// leave the tail even with the smallest values of the rest of the pooled
    /// sample. For a fixed `k` this end only falls as `at` grows.
    fn width(&self, at: usize, k: usize) -> u64 {
        let rest = self.m - k;
        let before = rest.min(self.start);
        let Some(&after) = self.sums.get(at + rest - before) else {
            return 0;
        };
        let least = self.low(k) + self.sums[before] + (after - self.sums[at]);
        match self.top.checked_sub(least) {
            None => 0,
            Some(room) => self.full(at, k).min(room / self.step + 1),
        }
    }

    /// The additions `rows` makes, with `PASS_WORK` and `WAY_WORK`; stops above
    /// `EXACT_MAX_WORK`.
    fn cost(&self) -> f64 {
        let (mut at, mut work) = (self.start, 0.0);
        for &(_, t) in self.groups {
            work += WAY_WORK * t.min(self.m) as f64;
            for k in 0..=self.m.min(at - self.start) {
                work += (self.width(at, k) as f64 + PASS_WORK) * t.min(self.m - k) as f64;
                if work > EXACT_MAX_WORK {
                    return work;
                }
            }
            at += t;
        }
        work
    }

    fn cells(&self) -> f64 {
        let k = 0..=self.m.min(self.end - self.start);
        k.map(|k| self.full(self.end, k) as f64).sum()
    }

    /// The rows over the whole part, valid up to `width`. With a `tilt` (`ways`)
    /// they also carry `2⁵⁰⁰`, to stay out of the subnormals.
    fn rows(&self, tilt: Option<f64>) -> Vec<Vec<f64>> {
        let most = self.m.min(self.end - self.start);
        let mut rows: Vec<Vec<f64>> = (0..=most)
            .map(|k| alloc::vec![0.0; self.full(self.end, k) as usize])
            .collect();
        rows[0][0] = if tilt.is_some() { math::pow2(500) } else { 1.0 };
        let mut at = self.start;
        for &(twice_rank, t) in self.groups {
            let ways = ways(t, self.m, tilt);
            let (old, new) = (at, at + t);
            // Downwards, so that the rows below k are still those before the group.
            for k in (0..=self.m.min(new - self.start)).rev() {
                let (below, row) = rows.split_at_mut(k);
                let row = &mut row[0][..self.width(new, k) as usize];
                if tilt.is_some() {
                    row.iter_mut().for_each(|x| *x *= ways[0]);
                }
                for j in (k + self.start).saturating_sub(old).max(1)..=t.min(k) {
                    let from = &below[k - j][..self.width(old, k - j) as usize];
                    let shift = (j as u64 * twice_rank + self.low(k - j) - self.low(k)) / self.step;
                    let w = ways[j];
                    for (x, y) in row.iter_mut().skip(shift as usize).zip(from) {
                        *x += w * y;
                    }
                }
            }
            at = new;
        }
        rows
    }
}

/// The pooled sample cut into the groups below one of them, that one, and those
/// above it, for the shift algorithm.
struct Halves<'a> {
    low: Part<'a>,
    middle: Group,
    high: Part<'a>,
}

impl<'a> Halves<'a> {
    fn new(groups: &'a [Group], middle: usize, m: usize, top: u64, sums: &'a [u64]) -> Self {
        let part = |groups: &'a [Group], start, end| Part {
            groups,
            start,
            end,
            step: step(groups),
            m,
            top,
            sums,
        };
        let start = groups[..middle].iter().map(|g| g.1).sum();
        let after = start + groups[middle].1;
        Halves {
            low: part(&groups[..middle], 0, start),
            middle: groups[middle],
            high: part(&groups[middle + 1..], after, sums.len() - 1),
        }
    }

    /// The cheaper of two cuts, and its work: at the middle of the values, best for
    /// many groups, and at the middle of the number of ways to choose from each
    /// group, for a few groups of unequal size.
    fn cheapest(groups: &'a [Group], m: usize, top: u64, sums: &'a [u64]) -> (Self, f64) {
        let cut = |size: fn(&Group) -> f64| {
            let half = 0.5 * groups.iter().map(size).sum::<f64>();
            let mut below = 0.0;
            let middle = groups.iter().position(|g| {
                below += size(g);
                below >= half
            });
            let halves = Self::new(groups, middle.unwrap_or(0), m, top, sums);
            let work = halves.work();
            (halves, work)
        };
        let values = cut(|g| g.1 as f64);
        let ways = cut(|g| math::log((g.1 + 1) as f64));
        if ways.1 < values.1 { ways } else { values }
    }

    /// With `k` values from the low part and `j` from the middle group, how far the
    /// least sum is below the top, and how many places of row `k` stay below it.
    fn room(&self, k: usize, j: usize) -> Option<(u64, u64)> {
        let (low, high) = (&self.low, &self.high);
        let rest = low.m - k - j;
        if rest > high.end - high.start {
            return None;
        }
        let least = low.low(k) + j as u64 * self.middle.0 + high.low(rest);
        let room = low.top.checked_sub(least)?;
        Some((room, low.full(low.end, k).min(room / low.step + 1)))
    }

    /// The work of `cdf`, above `EXACT_MAX_WORK` a part of it; infinite above
    /// `EXACT_MAX_CELLS`.
    fn work(&self) -> f64 {
        let (low, high, t) = (&self.low, &self.high, self.middle.1);
        let cells = low.cells() + high.cells();
        if cells > EXACT_MAX_CELLS {
            return f64::INFINITY;
        }
        // The share of the places of the low rows that occur, at most.
        let choices = low.groups.iter().map(|g| (g.1 + 1) as f64);
        let share = (choices.product::<f64>() / low.cells()).min(1.0);
        let mut work = low.cost() + high.cost() + CELL_WORK * cells;
        for k in 0..=low.m.min(low.end) {
            for j in 0..=t.min(low.m - k) {
                if work > EXACT_MAX_WORK {
                    return work;
                }
                let length = self.room(k, j).map_or(0.0, |r| r.1 as f64);
                work += PASS_WORK + JOIN_WORK * share * length;
            }
        }
        work
    }

    /// The probability of a sum of doubled midranks up to `top`, exact. The shift
    /// algorithm (Streitberg & Röhmel 1986) by tie group on each part alone; then
    /// the tail is the sum over the low rows and the ways to take from the middle
    /// group, times the cumulative high rows. Without ties this takes an eighth of
    /// the additions of one pass over all the values. Only positive terms, so the
    /// relative error does not grow in the far tail.
    fn cdf(&self) -> f64 {
        let (low, high) = (&self.low, &self.high);
        let (m, n) = (low.m, high.end);
        // Plain counts while C(n, m), the largest of them, is well inside f64.
        let (mut total, mut tilt) = (1.0, None);
        for ways in binomials(n, m) {
            total = ways;
            if total > math::pow2(1000) {
                let p = m as f64 / n as f64;
                total = binom_mass(m as f64, (n - m) as f64, p) * math::pow2(1000);
                tilt = Some(p);
                break;
            }
        }
        let mut high_rows = high.rows(tilt);
        for (k, row) in high_rows.iter_mut().enumerate() {
            row.truncate(high.width(n, k) as usize);
            let mut sum = 0.0;
            for x in row {
                sum += *x;
                *x = sum;
            }
        }
        let ways = ways(self.middle.1, m, tilt);
        // The sum of up to millions of products, with its rounding errors in `lost`.
        let (mut tail, mut lost) = (0.0, 0.0);
        for (k, row) in low.rows(tilt).iter().enumerate() {
            // The places that occur: few of the row when the part has few groups.
            let row = (0u64..).zip(row).filter(|(_, x)| **x != 0.0);
            let row: Vec<(u64, f64)> = row.map(|(i, x)| (i, *x)).collect();
            for (j, way) in ways.iter().enumerate().take(m - k + 1) {
                let Some((room, length)) = self.room(k, j) else {
                    continue;
                };
                let above = &high_rows[m - k - j];
                let mut sum = 0.0;
                for (i, x) in row.iter().take_while(|(i, _)| *i < length) {
                    let at = (room - i * low.step) / high.step;
                    sum += x * above[(at as usize).min(above.len() - 1)];
                }
                let (next, error) = two_sum(tail, way * sum);
                (tail, lost) = (next, lost + error);
            }
        }
        ((tail + lost) / total).min(1.0)
    }
}

/// The probability of a sum of doubled midranks up to `top`, for `m ≤ n/2`, by
/// numerical inversion of the generating function `Π (1 + z·y^r)^t` over the
/// groups, whose coefficient at `z^m·y^s` counts the choices of `m` values with
/// rank sum `s`; `None` above `max_work`. Up to rounding the same value as
/// `Halves::cdf`.
///
/// Both variables go round circles through the double saddle point, where the
/// terms do not cancel, so the error is relative to the tail however small it is.
/// Scaled there, the product is the characteristic function of independent draws,
/// each group with its probability `d`, at angles `θ` for their number and `φ` for
/// their rank sum. The mean over equally spaced angles is exact but for numbers
/// and sums a full round away, which the numbers of points put below rounding.
///
/// The product is at most `exp(R(φ) − W)` for every `θ`, with weights
/// `w = t·d·(1 − d)`, `W = Σ w` and `R(φ) = |Σ w·e^(iφr)|`. `R` changes no faster
/// than `Σ w·|r − mean|`, so where the bound is below rounding the sum steps over
/// all the angles it stays there.
fn inverted_cdf(top: u64, m: usize, groups: &[Group], sums: &[u64], max_work: f64) -> Option<f64> {
    use core::f64::consts::TAU;
    let n = sums.len() - 1;
    let (fm, fnn) = (m as f64, n as f64);
    let (p, q) = (fm / fnn, (n - m) as f64 / fnn);
    let unit = step(groups);
    // The rank sum less m of the first group, in steps.
    let first = m as u64 * groups[0].0;
    let top = (top.checked_sub(first)? / unit) as i64;
    let points = joined(groups, fnn, 0.0);
    let step = unit as f64 / (2.0 * fnn);
    // From integers: an error here is one of the exponent below.
    let centred = |sum: u64| (sum as i64 - m as i64 * (n as i64 + 1)) as f64 / (2.0 * fnn);
    let target = centred(top as u64 * unit + first);
    // The tilt for at least 1 sd from the mean, as the geometric sum has its pole at
    // b = 0, and for half a step inside the extreme sums, where it is finite.
    let sum = points.iter().map(|(x, t)| t * x * x).sum::<f64>();
    let away = target.abs().max(math::sqrt(p * q * sum));
    let least = centred(sums[m]) + step / 2.0;
    let most = centred(sums[n] - sums[n - m]) - step / 2.0;
    let place = math::copysign(away, target).max(least).min(most);
    let tilt = saddle_point(place, p, q, fm, &points);
    let exponent = tilt.exponent(target, p, q, fm, &points);
    let b = tilt.b * step;

    let mut draws = Draw::all(groups, unit, &points, &tilt, p, q);
    let all = draws.iter().map(|g| g.weight).sum::<f64>();
    let mean = draws.iter().map(|g| g.weight * g.place as f64).sum::<f64>() / all;
    // Places count from the mean, so that the angles that matter are small.
    let center = math::floor(mean) as i64;
    draws.iter_mut().for_each(|g| g.place -= center);
    let top = top - m as i64 * center;
    let spread = |g: &Draw| g.weight * math::fabs(g.place as f64);
    let spread = draws.iter().map(spread).sum::<f64>();
    // Sums a round away weigh e^(−|b|·rounds), against a tail near e^exponent.
    let round = math::ceil((NEGLIGIBLE + 5.0 - exponent) / b.abs()).max(3.0);
    // Bernstein's bound on numbers a round away; beyond n there are none.
    let third = NEGLIGIBLE / 3.0;
    let turns = third + math::sqrt(third * third + 2.0 * all * NEGLIGIBLE);
    let turns = math::ceil(turns).min(fnn + 1.0);
    // The angles φ = 2π·l/round are exact fractions, l times a place below 2⁶³.
    let last = draws[draws.len() - 1].place - draws[0].place;
    if round.is_nan() || round >= math::pow2(31) || last >= 1 << 31 {
        return None;
    }
    let half = round / 2.0;
    let stride = |slack: f64| slack / spread / TAU * round;
    // No fewer steps than at R = 0.
    let least = half.min(half / stride(all - NEGLIGIBLE).max(1.0));
    let step_work = |g: &Draw| if g.even { EVEN_WORK } else { STEP_WORK };
    let step_work = draws.iter().map(step_work).sum::<f64>();
    let ring_work = |g: &Draw| {
        if g.size <= 4.0 {
            POINT_WORK
        } else {
            POWER_WORK
        }
    };
    let ring_work = draws.iter().map(ring_work).sum::<f64>();
    let mut work = 0.0;
    if least * step_work > max_work {
        return None;
    }
    let round_int = round as i64;
    let angle = |l: i64, place: i64| TAU * ((l * place % round_int) as f64 / round);
    let mut turned = alloc::vec![(0.0, 0.0); draws.len()];
    let (mut l, mut total) = (0i64, 0.0);
    while 2 * l <= round_int {
        work += step_work;
        let sum = turn(&draws, &mut turned, |place| angle(l, place));
        let bound = math::sqrt(sum.0 * sum.0 + sum.1 * sum.1);
        let slack = all - bound - NEGLIGIBLE;
        if slack > 0.0 {
            l += (stride(slack) as i64).max(1);
            if work > max_work {
                return None;
            }
            continue;
        }
        let phase = -libm::atan2(sum.1, sum.0);
        let mut ring = (0.0, 0.0);
        // From where the draws are most in phase, both ways.
        let mut j = 0.0;
        while 2.0 * j <= turns {
            let off = TAU * j / turns;
            if all - bound * libm::cos(off) > NEGLIGIBLE {
                break;
            }
            let both = j > 0.0 && 2.0 * j < turns;
            for off in [off, -off].into_iter().take(1 + usize::from(both)) {
                work += ring_work;
                let value = product(&draws, &turned, phase + off, fm);
                ring = (ring.0 + value.0, ring.1 + value.1);
            }
            j += 1.0;
        }
        if work > max_work {
            return None;
        }
        // Over the sums up to the top: e^(−iφ·top)/(1 − e^(b + iφ)).
        let (re, im) = mul(ring, cis(-angle(l, top % round_int)));
        let below = one_minus(b, angle(l, 1));
        let term = (re * below.0 + im * below.1) / (below.0 * below.0 + below.1 * below.1);
        // The other half of the circle has the conjugate values.
        total += if l == 0 || 2 * l == round_int {
            term
        } else {
            2.0 * term
        };
        l += 1;
    }
    let number = binom_mass(fm, (n - m) as f64, p);
    let cdf = total / (round * turns) * math::exp(exponent) / number;
    // For b > 0 the sum over the circle is that over the sums above the top, negative.
    Some(if b > 0.0 { 1.0 + cdf } else { cdf }.clamp(0.0, 1.0))
}

/// The independent draws from one tie group in `inverted_cdf`.
struct Draw {
    /// The doubled midrank less that of one group, in steps.
    place: i64,
    size: f64,
    /// The probability of drawing a value, and of not drawing it.
    d: f64,
    not: f64,
    weight: f64,
    /// As far from the last group as that from the one before, at most 14 times in
    /// a row.
    even: bool,
}

impl Draw {
    /// The draws from `groups`, whose centred midranks and sizes are `points`.
    fn all(
        groups: &[Group],
        unit: u64,
        points: &[(f64, f64)],
        tilt: &Tilt,
        p: f64,
        q: f64,
    ) -> Vec<Self> {
        let apart = |i: usize| groups[i].0 - groups[i - 1].0;
        let draw = |(i, &(x, t)): (usize, &(f64, f64))| {
            let e = tilt.a + tilt.b * x;
            let (drawn, left) = (p * math::exp(e.min(0.0)), q * math::exp((-e).min(0.0)));
            let (d, not) = (drawn / (drawn + left), left / (drawn + left));
            Draw {
                place: ((groups[i].0 - groups[0].0) / unit) as i64,
                size: t,
                d,
                not,
                weight: t * d * not,
                even: i % 16 > 1 && apart(i) == apart(i - 1),
            }
        };
        points.iter().enumerate().map(draw).collect()
    }
}

/// Fills `turned` with `e^(i·angle)` at the place of each group, by the last
/// rotation where the places are evenly spaced, and gives their weighted sum.
fn turn(draws: &[Draw], turned: &mut [Complex], angle: impl Fn(i64) -> f64) -> Complex {
    let (mut sum, mut by) = ((0.0, 0.0), (1.0, 0.0));
    for (i, g) in draws.iter().enumerate() {
        turned[i] = if g.even {
            if !draws[i - 1].even {
                let (re, im) = turned[i - 2];
                by = mul(turned[i - 1], (re, -im));
            }
            mul(turned[i - 1], by)
        } else {
            cis(angle(g.place))
        };
        sum.0 += g.weight * turned[i].0;
        sum.1 += g.weight * turned[i].1;
    }
    sum
}

/// `e^(−iθm)·Π (1 − d + d·e^(iθ)·turned)^size` over the groups.
fn product(draws: &[Draw], turned: &[Complex], theta: f64, m: f64) -> Complex {
    let by = cis(theta);
    let mut value = (1.0, 0.0);
    // The logarithm of the large powers.
    let (mut size, mut angle) = (0.0, -theta * m);
    for (g, &c) in draws.iter().zip(turned) {
        let (cos, sin) = mul(c, by);
        let z = (1.0 - g.d * (1.0 - cos), g.d * sin);
        if g.size <= 4.0 {
            for _ in 0..g.size as usize {
                value = mul(value, z);
            }
        } else {
            size += 0.5 * g.size * libm::log1p(-2.0 * g.d * g.not * (1.0 - cos));
            angle += g.size * libm::atan2(z.1, z.0);
        }
    }
    let (re, im) = mul(value, cis(angle));
    let size = math::exp(size);
    (size * re, size * im)
}

pub(super) type Complex = (f64, f64);

pub(super) fn mul(a: Complex, b: Complex) -> Complex {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

/// `1 − e^(b + it)`, without cancellation at small `b` and `t`.
pub(super) fn one_minus(b: f64, t: f64) -> Complex {
    let (r, sin) = (math::exp(b), libm::sin(0.5 * t));
    (2.0 * r * sin * sin - math::expm1(b), -r * libm::sin(t))
}

/// `e^(it)`.
pub(super) fn cis(t: f64) -> Complex {
    let (sin, cos) = libm::sincos(t);
    (cos, sin)
}

/// `P(U ≤ u)` for `m ≤ n/2`, the double saddlepoint approximation of a
/// permutation distribution (Robinson 1982; Booth & Butler 1990) in the
/// Lugannani–Rice form: the sum of the ranks of independent draws of the `n`
/// values, each with probability `m/n`, given that `m` are drawn. `u` is moved up
/// by half the step of U.
fn saddle_cdf(u: f64, m: usize, n: usize, groups: &[Group]) -> f64 {
    let (fm, fr, fnn) = (m as f64, (n - m) as f64, n as f64);
    // In units of n: the step of U, and U from its mean.
    let step = step(groups) as f64 / 2.0 / fnn;
    let mean = fm * fr / 2.0;
    let target = (u - mean) / fnn + step / 2.0;
    // Neighbouring groups are joined up to 1/4000 of the values. That holds
    // while the draws hardly change over 1/4000 of the ranks, b far below 4000.
    let mut best = (f64::NAN, 0.0, f64::INFINITY);
    let mut points = Vec::new();
    for join in [fnn / 4000.0, 0.0] {
        points = joined(groups, fnn, join);
        best = lugannani_rice(target, step, fm / fnn, fr / fnn, fm, &points);
        if best.2.abs() < 100.0 {
            break;
        }
    }
    let (cdf, w, _) = best;
    if w.abs() >= 1e-3 {
        return cdf.clamp(0.0, 1.0);
    }
    // 0/0 at the mean, where the cdf is straight to 1e-6 over this distance.
    let sum = points.iter().map(|(x, t)| t * x * x).sum::<f64>();
    let shift = 0.01 * math::sqrt(fm / fnn * (fr / fnn) * sum);
    let at = |x: f64| lugannani_rice(x, step, fm / fnn, fr / fnn, fm, &points).0;
    0.5 * (at(target - shift) + at(target + shift))
}

/// The centred midrank of each group over `n` and its size, with neighbours
/// joined at their mean while they hold at most `join` values.
fn joined(groups: &[Group], n: f64, join: f64) -> Vec<(f64, f64)> {
    let mut points: Vec<(f64, f64)> = Vec::new();
    for &(twice_rank, t) in groups {
        let (x, t) = ((twice_rank as f64 - (n + 1.0)) / (2.0 * n), t as f64);
        match points.last_mut() {
            Some(last) if last.1 + t <= join => {
                last.1 += t;
                last.0 += (x - last.0) * (t / last.1);
            }
            _ => points.push((x, t)),
        }
    }
    points
}

/// Independent draws of the points `(x, t)`, each with odds `p/q·e^(a + b·x)`.
struct Tilt {
    a: f64,
    b: f64,
    /// The variance of the number drawn, and that of their sum for a fixed number times it.
    var_count: f64,
    var_sum: f64,
}

/// The tilt at which the number of points drawn has mean `m` and their sum has
/// mean `target`, the double saddle point. Both means rise with their own
/// parameter: a safeguarded Newton search for `b`, and one for the `a` of each
/// `b`.
fn saddle_point(target: f64, p: f64, q: f64, m: f64, points: &[(f64, f64)]) -> Tilt {
    let (mut a, mut b) = (0.0f64, 0.0f64);
    // The bracket of |b|, and the curvatures along a, and along b at a fixed count.
    let (mut lo, mut hi) = (0.0f64, f64::INFINITY);
    let (mut sum, mut square) = (0.0, 0.0);
    let mut last = false;
    for _ in 0..200 {
        let mut drawn_sum = 0.0;
        let mut mean = 0.0;
        // With |x| ≤ ½ every odds is above p/q for a > |b|/2, and below it for a < −|b|/2.
        let (mut alo, mut ahi) = (-0.5 * b.abs(), 0.5 * b.abs());
        for _ in 0..200 {
            let mut count = 0.0;
            (drawn_sum, sum, mean, square) = (0.0, 0.0, 0.0, 0.0);
            for &(x, t) in points {
                let e = a + b * x;
                // Surely drawn or left, up to e^−60: most points of a far tail.
                if e.abs() > 60.0 {
                    let share = if e > 0.0 { t } else { 0.0 };
                    count += share;
                    drawn_sum += share * x;
                    continue;
                }
                let (drawn, left) = (p * math::exp(e.min(0.0)), q * math::exp((-e).min(0.0)));
                let share = t * drawn / (drawn + left);
                let h = share * left / (drawn + left);
                count += share;
                drawn_sum += share * x;
                if h > 0.0 {
                    let (off, before) = (x - mean, sum);
                    sum += h;
                    mean += off * (h / sum);
                    square += h * off * off * (before / sum);
                }
            }
            if (count - m).abs() <= 1e-12 * m {
                break;
            }
            if count < m {
                alo = a;
            } else {
                ahi = a;
            }
            let mut next = a + math::log(m / count) * count / sum;
            if !(next > alo && next < ahi) {
                next = 0.5 * (alo + ahi);
            }
            // Below the rounding of a + b·x, which can hide the count's last digits.
            if (next - a).abs() <= 1e-15 * b.abs() {
                break;
            }
            a = next;
        }
        if last {
            break;
        }
        let miss = target - drawn_sum;
        // One more step squares this.
        last = miss * miss <= 1e-10 * square;
        if miss * target > 0.0 {
            lo = b.abs();
        } else {
            hi = b.abs();
        }
        let mut next = (b + miss / square) * target.signum();
        if !last && !(next > lo && next < hi) {
            next = if hi.is_finite() {
                0.5 * (lo + hi)
            } else {
                f64::INFINITY
            };
        }
        let next = next.min(8.0 * lo + 8.0) * target.signum();
        a -= mean * (next - b);
        b = next;
    }
    Tilt {
        a,
        b,
        var_count: sum,
        var_sum: square,
    }
}

impl Tilt {
    /// `ln E e^(a·count + b·sum) − a·m − b·target` over the draws with probability `p`.
    fn exponent(&self, target: f64, p: f64, q: f64, m: f64, points: &[(f64, f64)]) -> f64 {
        // The terms of both signs cancel: their rounding errors in `lost`.
        let (mut k, mut lost) = (0.0, 0.0);
        for &(x, t) in points {
            let e = self.a + self.b * x;
            // Written for the sign of e, so that neither form overflows.
            let term = if e > 0.0 {
                e + libm::log1p(q * math::expm1(-e))
            } else {
                libm::log1p(p * math::expm1(e))
            };
            let (sum, error) = two_sum(k, t * term);
            (k, lost) = (sum, lost + error);
        }
        k - self.a * m - self.b * target + lost
    }
}

/// The Lugannani–Rice cdf at `target` of the sum of the points drawn, a multiple
/// of `step`, given that `m` are; its signed root `w`; and `b` of the tilt.
fn lugannani_rice(
    target: f64,
    step: f64,
    p: f64,
    q: f64,
    m: f64,
    points: &[(f64, f64)],
) -> (f64, f64, f64) {
    let tilt = saddle_point(target, p, q, m, points);
    let b = tilt.b;
    let exponent = tilt.exponent(target, p, q, m, points);
    let w = math::copysign(math::sqrt((-2.0 * exponent).max(0.0)), b);
    let root = math::sqrt(tilt.var_count * tilt.var_sum / (m * q));
    let v = 2.0 / step * math::sinh(b * step / 2.0) * root;
    let density = math::exp(-0.5 * w * w) / math::sqrt(core::f64::consts::TAU);
    let cdf = normal_p(w, Sidedness::Less) + density * (1.0 / w - 1.0 / v);
    (cdf, w, b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    // Every choice of the values of A counted, for every tie pattern of up to 9 values.
    #[test]
    fn counts_every_choice() {
        for n in 2..=9usize {
            for cuts in 1..1u32 << (n - 1) {
                let mut sizes = vec![1];
                for i in 0..n - 1 {
                    if cuts >> i & 1 == 1 {
                        sizes.push(1);
                    } else if let Some(t) = sizes.last_mut() {
                        *t += 1;
                    }
                }
                let mut ranks: Vec<u32> = vec![];
                for &t in &sizes {
                    let twice_rank = 2 * ranks.len() as u32 + t + 1;
                    ranks.extend((0..t).map(|_| twice_rank));
                }
                for m in 1..n {
                    let least = (m * (m + 1)) as u32;
                    let twice_u: Vec<u32> = (0..1u32 << n)
                        .filter(|choice| choice.count_ones() as usize == m)
                        .map(|choice| {
                            let drawn = (0..n).filter(|i| choice >> i & 1 == 1);
                            drawn.map(|i| ranks[i]).sum::<u32>() - least
                        })
                        .collect();
                    for &u in &twice_u {
                        let below = twice_u.iter().filter(|&&v| v <= u).count();
                        let want = below as f64 / twice_u.len() as f64;
                        let got = tied_cdf(f64::from(u) / 2.0, m, &sizes);
                        assert!((got / want - 1.0).abs() < 1e-15, "{sizes:?} m={m} u={u}/2");
                    }
                }
            }
        }
    }

    // Counts of all choices in integer arithmetic, divided once. The last pattern
    // is beyond the shift algorithm and goes through the inversion.
    #[test]
    fn matches_integer_counts() {
        let levels = vec![14, 48, 77, 52, 9];
        let mixed = [1, 1, 2].repeat(30);
        let pairs = vec![2; 200];
        let cases = [
            (&levels, 100, 4000.0, 0.004919374690707267),
            (&levels, 100, 4600.5, 0.14973877870020866),
            (&levels, 100, 2500.0, 1.8128702289786507e-11),
            (&mixed, 40, 1200.0, 0.012806739402204958),
            (&mixed, 40, 1000.0, 0.00036061656966982983),
            (&mixed, 40, 300.0, 5.505042574397913e-16),
            (&pairs, 200, 17000.0, 0.004693070175672675),
            (&pairs, 200, 16000.0, 0.00025946828841060064),
            (&pairs, 200, 14000.0, 8.147304699207976e-08),
            (&pairs, 200, 19900.0, 0.46591838330193064),
        ];
        for (sizes, m, u, want) in cases {
            let got = tied_cdf(u, m, sizes);
            let error = (got / want - 1.0).abs();
            assert!(error < 1e-13, "m={m} u={u}: {error:e}");
        }
    }

    // A sample of 20, too large a pool for a transform of the whole sum, 90% of it one
    // tie group at the bottom: the chances of 0 and 1 values outside that group are
    // products, and the sums with 2 lie above all those with 1.
    #[test]
    fn few_values_outside_a_large_group() {
        let (m, tied, others) = (20, 360_000u32, 40_000);
        let sizes = [vec![tied], vec![1; others]].concat();
        let (fm, ft, fo) = (m as f64, f64::from(tied), others as f64);
        let none: f64 = (0..m)
            .map(|i| (ft - i as f64) / (ft + fo - i as f64))
            .product();
        let one = none * fm * fo / (ft - fm + 1.0);
        let u = fm * (ft - fm) / 2.0;
        // The value at place `i` above the group in place of one from the group.
        let with = |i: f64| u + ft + i - (ft + 1.0) / 2.0;
        for (u, want) in [
            (u, none),
            (with(fo / 2.0), none + one / 2.0),
            (with(fo), none + one),
        ] {
            let got = tied_cdf(u, m, &sizes);
            assert!((got / want - 1.0).abs() < 1e-12, "u={u}: {got:e}, {want:e}");
        }
    }

    // Both exact ways give the same value, and the approximation is near it.
    #[test]
    fn the_three_ways_agree() {
        let sizes = [1, 1, 1, 2, 1, 3].repeat(20);
        let (n, m) = (180, 90);
        let mut below = 0;
        let groups: Vec<Group> = sizes
            .iter()
            .map(|&t| {
                below += t;
                (2 * below - t + 1, t as usize)
            })
            .collect();
        let mut sums = vec![0];
        for &(twice_rank, t) in &groups {
            sums.extend(
                (1..=t as u64)
                    .map(|i| i * twice_rank + sums[sums.len() - 1])
                    .collect::<Vec<_>>(),
            );
        }
        for u in [4300.0, 4000.0, 3300.0, 2500.0, 1000.0] {
            let top = 2 * u as u64 + 90 * 91;
            let want = Halves::cheapest(&groups, m, top, &sums).0.cdf();
            let inverted = inverted_cdf(top, m, &groups, &sums, f64::INFINITY).unwrap();
            assert!((inverted / want - 1.0).abs() < 1e-12, "u={u}: {inverted:e}");
            let near = saddle_cdf(u, m, n, &groups);
            assert!((near / want - 1.0).abs() < 1e-3, "u={u}: {near:e}");
        }
    }
}
