//! Exact null distribution of the Mann–Whitney U with ties when few values of the
//! smaller sample are expected outside the largest tie group, by Fourier
//! inversion. Its cost hardly depends on the number of distinct values.
//!
//! Given how many of the `m` drawn values lie outside the largest group, the rank
//! sum is that of a draw without replacement from the other values. The
//! characteristic function of such a sum is an elementary symmetric polynomial of
//! the numbers `e^(−iωs)`. Newton's identities give it from their power sums, and
//! the `k`-th power sum at `ω` is the first one at `kω`, so a single transform of
//! the ranks serves them all.
//!
//! The transform must be longer than the range of the sums. Where that is too much,
//! the ranks go to a coarser grid, with an error that depends on the grid but not on
//! the direction: each value is shared by the two points next to it.
use super::rank_ties::{Complex, Group, cis, mul, step};
use crate::dd::two_sum;
use crate::math;
use alloc::vec;
use alloc::vec::Vec;

/// Largest expected number of drawn values outside the largest tie group. Above it
/// the saddlepoint approximation is close, below it a p of 0.12 can come out as 1.
const FEW: f64 = 20.0;

/// Largest transform, 16 MB with its table.
const MAX_LENGTH: u64 = 1 << 20;

/// Length of the transform where the places are rounded. Four times as many points
/// do not lower the largest errors.
const COARSE_LENGTH: u64 = 1 << 18;

/// A group with less than one in `LARGE` of the values left is not taken out. On a
/// coarser grid a sum of such groups equal to the top counts in part only.
const LARGE: usize = 100;

/// Most open parts after taking a group out. For three large groups the error was up
/// to 10% with 200, 0.6% with 2000 and 6e-6 with this.
const MAX_PARTS: usize = 6000;

/// Largest number of complex products, about 0.4 s.
const MAX_WORK: f64 = 3e8;

/// Terms below this do not change a sum of size 1.
const NEGLIGIBLE: f64 = 1e-17;

/// Frequencies computed together, for vector instructions.
const LANES: usize = 8;

/// Smallest p-value returned. The absolute error is below 1e-14 at any p without
/// rounding, so the relative one grows as p falls.
const LEAST: f64 = 1e-10;

/// `P(S ≤ top)` of the sum of doubled midranks of `m` values drawn from the `n` of
/// `groups`. `None` where the approximation is good, and for a result below `LEAST`.
///
/// Given how many values come from the largest group, its share of the sum is known,
/// and the transform only has to cover the sums of the others. While that is still
/// too long, the next large groups are taken out the same way; then the places of
/// the rest go to a coarser grid.
pub(super) fn fourier_cdf(top: u64, m: usize, n: usize, groups: &[Group]) -> Option<f64> {
    let mut rest = groups.to_vec();
    let mut others = n;
    let mut open: Vec<Part> = vec![(m, 0, 1.0)];
    let mut known = 0.0;
    let plan = loop {
        let plan = (others < n).then(|| Plan::new(top, &mut open, &mut known, &rest, others));
        let exact = plan.as_ref().is_some_and(|p| p.fits(p.exact_length()));
        let largest = (0..rest.len()).max_by_key(|&i| rest[i].1);
        let Some(at) = largest.filter(|_| !exact) else {
            break plan?;
        };
        let (rank, tied) = rest[at];
        match plan {
            None if m as f64 * (n - tied) as f64 > FEW * n as f64 => return None,
            Some(plan) if tied * LARGE < others => break plan,
            _ => {}
        }
        let split = split(&open, rank, tied, others - tied);
        if let Some(plan) = plan.filter(|_| split.len() > MAX_PARTS) {
            break plan;
        }
        (open, others) = (split, others - tied);
        rest.remove(at);
    };
    let cdf = known + plan.transformed(&rest, others)?;
    (cdf >= LEAST).then_some(cdf.min(1.0))
}

/// The point at or below `at`, and how far `at` is above it.
fn between(at: f64) -> (u64, f64) {
    (at as u64, at - math::floor(at))
}

/// The values still to draw, the sum of the doubled midranks drawn, and the chance.
type Part = (usize, u64, f64);

/// The parts by how many of their values come from a group of `tied` values, the
/// others from `others`.
fn split(parts: &[Part], rank: u64, tied: usize, others: usize) -> Vec<Part> {
    let mut split = vec![];
    for &(m, sum, weight) in parts {
        let (least, chances) = outside_chances(m, tied, others);
        for (i, chance) in (least..).zip(chances) {
            split.push((i, sum + (m - i) as u64 * rank, weight * chance));
        }
    }
    split.retain(|p| p.2 > NEGLIGIBLE);
    split
}

/// What is left of the tail for the transform.
struct Plan {
    /// The open parts: the values to draw, the top of their sum in steps above that
    /// many of the lowest value, and the chance.
    parts: Vec<(usize, u64, f64)>,
    /// The step of the doubled midranks.
    step: u64,
    /// The place of the first value above the widest gap, and by how much that gap
    /// is shortened. The number of values drawn from above it still decides which of
    /// two sums is larger.
    gap: (u64, u64),
    /// The most values to draw, and the highest place that fits below a top.
    most: usize,
    range: u64,
    factors: Vec<Vec<f64>>,
    scales: Vec<f64>,
}

impl Plan {
    /// Moves the chance of the parts that are sure to end in the tail, or out of it,
    /// from `open` to `known`.
    fn new(top: u64, open: &mut Vec<Part>, known: &mut f64, rest: &[Group], others: usize) -> Self {
        let mut parts = vec![];
        let (base, last) = match rest {
            [] => (0, 0),
            _ => (rest[0].0, rest[rest.len() - 1].0),
        };
        let step = if rest.is_empty() { 1 } else { step(rest) };
        open.retain(|&(m, sum, weight)| {
            let Some(room) = top.checked_sub(sum + m as u64 * base) else {
                return false;
            };
            if room >= m as u64 * (last - base) {
                *known += weight;
            } else if m == 1 {
                let below = rest.iter().take_while(|g| g.0 - base <= room);
                *known += weight * below.map(|g| g.1).sum::<usize>() as f64 / others as f64;
            } else {
                parts.push((m, room / step, weight));
                return true;
            }
            false
        });
        let most = parts.iter().map(|p| p.0).max().unwrap_or(0);
        // Sums with the same number from above the gap lie within `near`.
        let place = |i: usize| (rest[i].0 - base) / step;
        let above = (1..rest.len()).max_by_key(|&i| rest[i].0 - rest[i - 1].0);
        let gap = above.map_or((u64::MAX, 0), |i| {
            let widest = place(i - 1).max((last - rest[i].0) / step);
            let near = most as u64 * widest + 1;
            (place(i), place(i).saturating_sub(near))
        });
        if gap.1 > 0 {
            for (m, top, _) in &mut parts {
                let above = (*top / gap.0).min(*m as u64);
                let near = gap.0 - gap.1;
                *top = above * near + (*top - above * gap.0).min(near - 1);
            }
        }
        let highest = parts.iter().map(|p| p.1).max().unwrap_or(0);
        let (factors, scales) = newton_factors(most, others.max(1));
        Plan {
            parts,
            step,
            most,
            range: highest.min((last - base) / step - gap.1),
            gap,
            factors,
            scales,
        }
    }

    /// The length at which no two possible sums fall on the same point of the circle.
    fn exact_length(&self) -> u64 {
        (self.most as u64 * self.range + 1)
            .next_power_of_two()
            .max(2 * LANES as u64)
    }

    fn fits(&self, length: u64) -> bool {
        let products = self.factors.iter().map(Vec::len).sum::<usize>() + 2 * self.parts.len();
        length <= MAX_LENGTH && products as f64 * length as f64 / 2.0 <= MAX_WORK
    }

    /// The transform of the values of `rest` at one point for each `wide` places, and
    /// how many of them fit below a top. A value between two points is shared by them,
    /// which keeps its mean.
    fn circle(&self, rest: &[Group], others: usize, length: u64, wide: f64) -> (Circle, f64) {
        let base = rest[0].0;
        let places = rest.iter().map(|g| {
            let place = (g.0 - base) / self.step;
            (
                place - if place >= self.gap.0 { self.gap.1 } else { 0 },
                g.1,
            )
        });
        let kept = places.take_while(|g| g.0 <= self.range);
        let shares = kept.clone().flat_map(|(place, t)| {
            let share = t as f64 / others as f64;
            let (at, after) = between(place as f64 / wide);
            [(at, share * (1.0 - after)), (at + 1, share * after)]
        });
        let circle = Circle::new(length, shares);
        (circle, kept.map(|g| g.1).sum::<usize>() as f64)
    }

    /// The chance of a sum in the tail over `parts`.
    fn transformed(&self, rest: &[Group], others: usize) -> Option<f64> {
        if self.parts.is_empty() {
            return Some(0.0);
        }
        // The weights multiply the rounding errors of the polynomials.
        let weights = self.parts.iter().map(|p| p.2 * self.scales[p.0]);
        if weights.sum::<f64>() > 100.0 {
            return None;
        }
        let mut length = self.exact_length();
        // The places of one point of the grid.
        let mut wide = 1.0;
        if !self.fits(length) {
            length = COARSE_LENGTH;
            while !self.fits(length) {
                length /= 2;
            }
            let most = self.most as u64;
            wide = (most * self.range) as f64 / (length - most - 2) as f64;
        }
        let (circle, kept) = self.circle(rest, others, length, wide);

        // The number of points in the tail, whole for places that are not rounded.
        let mut ends = vec![];
        let mut whole = vec![0.0; self.most + 1];
        let mut total = 0.0;
        for &(m, top, weight) in &self.parts {
            let points = if wide == 1.0 {
                (top + 1) as f64
            } else {
                (top as f64 + 0.5) / wide + 0.5
            };
            let all = (0..m).map(|i| (kept - i as f64).max(0.0) / (others - i) as f64);
            total += weight * points * all.product::<f64>();
            let weight = weight * self.scales[m];
            whole[m] += weight;
            let (at, after) = between(points);
            for (end, share) in [(at, 1.0 - after), (at + 1, after)] {
                if share > 0.0 {
                    let turns: [Complex; LANES] =
                        core::array::from_fn(|l| circle.root(end * l as u64));
                    ends.push((m, end, weight * share, turns));
                }
            }
        }

        let mut means = vec![[[0.0; LANES]; 2]; self.factors[self.most].len()];
        let mut poly = vec![[[1.0; LANES], [0.0; LANES]]; self.most + 1];
        let mut arcs = vec![[[0.0; LANES]; 2]; self.most + 1];
        let mut lost = 0.0;
        for start in (1..=length / 2).step_by(LANES) {
            for (k, [re, im]) in (1..).zip(&mut means) {
                for (j, (re, im)) in (start..).zip(re.iter_mut().zip(im)) {
                    (*re, *im) = circle.mean(k * j);
                }
            }
            // The sums of 1 − e^(iω·end) over the parts, by the values to draw.
            for (arc, &whole) in arcs.iter_mut().zip(&whole) {
                *arc = [[whole; LANES], [0.0; LANES]];
            }
            for (m, end, weight, turns) in &ends {
                let at = circle.root(start.wrapping_mul(*end));
                for l in 0..LANES {
                    let (re, im) = mul(at, turns[l]);
                    arcs[*m][0][l] -= weight * re;
                    arcs[*m][1][l] += weight * im;
                }
            }
            let mut tail = [[0.0; LANES]; 2];
            for d in 1..=self.most {
                let mut sum = [[0.0; LANES]; 2];
                for (k, (factor, q)) in self.factors[d].iter().zip(&means).enumerate() {
                    let p = &poly[d - 1 - k];
                    for l in 0..LANES {
                        sum[0][l] += factor * (p[0][l] * q[0][l] - p[1][l] * q[1][l]);
                        sum[1][l] += factor * (p[0][l] * q[1][l] + p[1][l] * q[0][l]);
                    }
                }
                let arc = &arcs[d];
                for l in 0..LANES {
                    tail[0][l] += sum[0][l] * arc[0][l] - sum[1][l] * arc[1][l];
                    tail[1][l] += sum[0][l] * arc[1][l] + sum[1][l] * arc[0][l];
                }
                poly[d] = sum;
            }
            for (j, (re, im)) in (start..).zip(tail[0].iter().zip(&tail[1])) {
                // Twice the real part of the tail over 1 − e^(iω), for the mirror image.
                let term = re + im * circle.turn(j);
                let term = if j == length / 2 { term / 2.0 } else { term };
                let (sum, error) = two_sum(total, term);
                total = sum;
                lost += error;
            }
        }
        Some((total + lost) / length as f64)
    }
}

/// The hypergeometric chances that `i` of the `m` drawn values are among the
/// `others`, and the smallest such `i`, without the negligible ones at the end.
fn outside_chances(m: usize, tied: usize, others: usize) -> (usize, Vec<f64>) {
    let least = m.saturating_sub(tied);
    let mut chances = vec![1.0];
    let mut last = 1.0;
    let mut sum = 1.0;
    for i in least..m.min(others) {
        let up = (others - i) as f64 * (m - i) as f64;
        let chance = last * up / ((i + 1) as f64 * (tied + i + 1 - m) as f64);
        if chance < NEGLIGIBLE * sum && chance < last {
            break;
        }
        chances.push(chance);
        last = chance;
        sum += chance;
    }
    for chance in &mut chances {
        *chance /= sum;
    }
    (least, chances)
}

/// For the elementary symmetric polynomials of `n` numbers divided by `n^d/d!`,
/// which stay within 1 in size, up to degree `most`: the factors
/// `(−1)^(k−1)·(d−1)⋯(d−k+1)/n^(k−1)` of the terms of Newton's identities, and
/// what turns each polynomial into a mean over the choices of `d` numbers.
fn newton_factors(most: usize, n: usize) -> (Vec<Vec<f64>>, Vec<f64>) {
    let n = n as f64;
    let mut factors = vec![vec![]];
    let mut scales = vec![1.0];
    let mut scale = 1.0;
    for d in 1..=most {
        scale *= n / (n + 1.0 - d as f64);
        scales.push(scale);
        let mut factor = 1.0f64;
        let mut row = vec![];
        for k in 1..=d {
            if factor.abs() < NEGLIGIBLE {
                break;
            }
            row.push(factor);
            factor *= -((d - k) as f64) / n;
        }
        factors.push(row);
    }
    (factors, scales)
}

/// The transform of shares at places on a circle of `length` points, a power of two.
struct Circle {
    length: u64,
    /// `e^(−2πi·k/length)` over the first half.
    table: Vec<Complex>,
    /// The transform of the shares, those at even places taken as real parts and
    /// those at odd places as imaginary parts.
    packed: Vec<Complex>,
}

impl Circle {
    fn new(length: u64, shares: impl Iterator<Item = (u64, f64)>) -> Self {
        let half = (length / 2) as usize;
        let table: Vec<Complex> = (0..half)
            .map(|k| cis(-core::f64::consts::TAU * k as f64 / length as f64))
            .collect();
        let mut packed = vec![(0.0, 0.0); half];
        for (place, share) in shares {
            let at = (place & (length - 1)) as usize;
            if at % 2 == 0 {
                packed[at / 2].0 += share;
            } else {
                packed[at / 2].1 += share;
            }
        }
        transform(&mut packed, &table);
        Self {
            length,
            table,
            packed,
        }
    }

    /// `e^(−2πi·k/length)`.
    fn root(&self, k: u64) -> Complex {
        let k = (k & (self.length - 1)) as usize;
        let half = self.table.len();
        if k < half {
            self.table[k]
        } else {
            let (re, im) = self.table[k - half];
            (-re, -im)
        }
    }

    /// The sum of `share·e^(−2πi·k·place/length)`.
    fn mean(&self, k: u64) -> Complex {
        let k = (k & (self.length - 1)) as usize;
        let half = self.packed.len();
        let mirrored = k > half;
        let at = if mirrored { 2 * half - k } else { k };
        let (a, b) = (self.packed[at % half], self.packed[(half - at) % half]);
        let odd = ((a.1 + b.1) / 2.0, (b.0 - a.0) / 2.0);
        let odd = mul(odd, self.root(at as u64));
        let (re, im) = ((a.0 + b.0) / 2.0 + odd.0, (a.1 - b.1) / 2.0 + odd.1);
        if mirrored { (re, -im) } else { (re, im) }
    }

    /// `−cot(π·j/length)`: 1/(1 − e^(iω)) is half of 1 − i times this, ω = 2π·j/length.
    fn turn(&self, j: u64) -> f64 {
        let (cos, sin) = self.root(j);
        // 1 − cos without cancellation.
        let less = if cos > 0.0 {
            sin * sin / (1.0 + cos)
        } else {
            1.0 - cos
        };
        sin / less
    }
}

/// The discrete Fourier transform of `x`, whose length is a power of two, in
/// place, with `table[k] = e^(−πi·k/x.len())`.
fn transform(x: &mut [Complex], table: &[Complex]) {
    let n = x.len();
    let bits = n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if i < j {
            x.swap(i, j);
        }
    }
    let mut half = 1;
    while half < n {
        let stride = n / half;
        for block in x.chunks_exact_mut(2 * half) {
            let (left, right) = block.split_at_mut(half);
            for ((a, b), &w) in left.iter_mut().zip(right).zip(table.iter().step_by(stride)) {
                let t = mul(*b, w);
                *b = (a.0 - t.0, a.1 - t.1);
                *a = (a.0 + t.0, a.1 + t.1);
            }
        }
        half *= 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // 1400 equal values amid 600 others. The expected values are counts of all
    // choices, summed in long double.
    #[test]
    fn matches_counts() {
        let sizes = [[1, 2].repeat(100), vec![1400], [1, 2].repeat(100)].concat();
        let mut below = 0;
        let groups: Vec<Group> = sizes
            .iter()
            .map(|&t| {
                below += t;
                ((2 * below - t + 1) as u64, t)
            })
            .collect();
        for (m, u, want) in [
            (5, 5000.5, 0.591141555640865),
            (5, 1500.0, 6.193308267086985e-4),
            (12, 12250.0, 0.6016033912880426),
            (12, 8500.0, 0.01824278227255104),
            (12, 4500.5, 2.488450060309561e-6),
            (40, 25000.0, 6.984535822084031e-7),
            (40, 35000.5, 0.076751709039512),
        ] {
            let top = (2.0 * u) as u64 + (m * (m + 1)) as u64;
            let got = fourier_cdf(top, m, 2000, &groups).unwrap();
            assert!((got - want).abs() < 1e-14, "m={m} u={u}: {got:e}");
        }
    }

    // Pools too large for an exact transform: three large groups amid small ones, and
    // one amid two runs of 700 distinct values. The expected values are sums over
    // all choices, by a longer transform and by the numbers drawn from each side.
    #[test]
    fn rounded_places() {
        let three = [
            vec![100_000],
            [1, 2, 1].repeat(20_000),
            vec![50_000],
            [3, 1].repeat(10_000),
            vec![40_000],
        ]
        .concat();
        let middle = [vec![1; 700], vec![998_600], vec![1; 700]].concat();
        for (sizes, m, u, want) in [
            (&three, 12, 1_780_429.0, 0.4000001264916262),
            (&three, 12, 1_244_999.5, 0.020000092803687183),
            (&three, 12, 967_808.0, 0.0010000064813292101),
            (&middle, 5000, 2_484_501_985.0, 0.012259057570415661),
            (&middle, 5000, 2_487_499_487.0, 0.44654460359088644),
        ] {
            let mut below = 0;
            let groups: Vec<Group> = sizes
                .iter()
                .map(|&t| {
                    below += t;
                    ((2 * below - t + 1) as u64, t)
                })
                .collect();
            let top = (2.0 * u) as u64 + (m * (m + 1)) as u64;
            let got = fourier_cdf(top, m, below, &groups).unwrap();
            assert!((got / want - 1.0).abs() < 1e-5, "m={m} u={u}: {got:e}");
        }
    }
}
