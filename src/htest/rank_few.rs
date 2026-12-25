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
use super::rank_ties::{Complex, Group, cis, mul, step};
use crate::dd::two_sum;
use alloc::vec;
use alloc::vec::Vec;

/// Largest expected number of drawn values outside the largest tie group. Above it
/// the saddlepoint approximation is within about 5%, below it up to 70% off.
const FEW: f64 = 20.0;

/// Largest transform, 16 MB with its table.
const MAX_LENGTH: u64 = 1 << 20;

/// Largest number of complex products, about 0.4 s.
const MAX_WORK: f64 = 3e8;

/// Terms below this do not change a sum of size 1.
const NEGLIGIBLE: f64 = 1e-17;

/// Frequencies computed together, for vector instructions.
const LANES: usize = 8;

/// Smallest p-value returned. The absolute error is below 1e-14 at any p, so the
/// relative one grows as p falls.
const LEAST: f64 = 1e-10;

/// `P(S ≤ top)` of the sum of doubled midranks of `m` values drawn from the `n` of
/// `groups`. `None` where the approximation is good or this would be slow, and for
/// a result below `LEAST`.
pub(super) fn fourier_cdf(top: u64, m: usize, n: usize, groups: &[Group]) -> Option<f64> {
    let &(center, tied) = groups.iter().max_by_key(|g| g.1)?;
    let others = n - tied;
    if m as f64 * others as f64 > FEW * n as f64 {
        return None;
    }
    let (least, chances) = outside_chances(m, tied, others);
    let most = least + chances.len() - 1;

    // Sums as steps from m times the center, `low` to `high` with `most` others.
    let step = step(groups) as i64;
    let places = |g: &Group| ((g.0 as i64 - center as i64) / step, g.1);
    let low = extreme(most, groups.iter().map(places).take_while(|g| g.0 < 0));
    let high = extreme(
        most,
        groups.iter().rev().map(places).take_while(|g| g.0 > 0),
    );
    let end = (top as i64 - m as i64 * center as i64).div_euclid(step) + 1;
    if end <= low {
        return None;
    }
    if end > high {
        return Some(1.0);
    }
    // No two possible sums may fall on the same point of the circle.
    let length = ((high - low + 1) as u64)
        .next_power_of_two()
        .max(2 * LANES as u64);
    let (factors, scales) = newton_factors(most, others);
    let mut weights = vec![0.0; least];
    weights.extend(chances.iter().zip(&scales[least..]).map(|(c, s)| c * s));
    let work = factors.iter().map(Vec::len).sum::<usize>() as f64 * length as f64 / 2.0;
    // The weights multiply the rounding errors of the polynomials.
    if length > MAX_LENGTH || work > MAX_WORK || weights.iter().sum::<f64>() > 100.0 {
        return None;
    }

    let share = |(at, t): (i64, usize)| (at, t as f64 / others as f64);
    let circle = Circle::new(
        length,
        groups.iter().map(places).filter(|g| g.0 != 0).map(share),
    );
    let mut means = vec![[[0.0; LANES]; 2]; factors[most].len()];
    let mut poly = vec![[[1.0; LANES], [0.0; LANES]]; most + 1];
    let (mut total, mut lost) = (0.0, 0.0);
    for start in (1..=length / 2).step_by(LANES) {
        for (k, [re, im]) in (1..).zip(&mut means) {
            for (j, (re, im)) in (start..).zip(re.iter_mut().zip(im)) {
                (*re, *im) = circle.mean(k * j);
            }
        }
        let mut drawn = [[weights[0]; LANES], [0.0; LANES]];
        for d in 1..=most {
            let mut sum = [[0.0; LANES]; 2];
            for (k, (factor, q)) in factors[d].iter().zip(&means).enumerate() {
                let p = &poly[d - 1 - k];
                for l in 0..LANES {
                    sum[0][l] += factor * (p[0][l] * q[0][l] - p[1][l] * q[1][l]);
                    sum[1][l] += factor * (p[0][l] * q[1][l] + p[1][l] * q[0][l]);
                }
            }
            for l in 0..LANES {
                drawn[0][l] += weights[d] * sum[0][l];
                drawn[1][l] += weights[d] * sum[1][l];
            }
            poly[d] = sum;
        }
        for (j, (&re, &im)) in (start..).zip(drawn[0].iter().zip(&drawn[1])) {
            let kernel = circle.arc(j, low, end);
            let (sum, error) = two_sum(total, re * kernel.0 - im * kernel.1);
            total = sum;
            lost += error;
        }
    }
    let cdf = ((end - low) as f64 + 2.0 * (total + lost)) / length as f64;
    (cdf >= LEAST).then_some(cdf.min(1.0))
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

/// The sum of the places of the first `most` values of the groups `(place, size)`.
fn extreme(most: usize, groups: impl Iterator<Item = (i64, usize)>) -> i64 {
    let mut left = most;
    let mut sum = 0;
    for (place, t) in groups {
        let taken = left.min(t);
        sum += taken as i64 * place;
        left -= taken;
    }
    sum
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
    fn new(length: u64, shares: impl Iterator<Item = (i64, f64)>) -> Self {
        let half = (length / 2) as usize;
        let table: Vec<Complex> = (0..half)
            .map(|k| cis(-core::f64::consts::TAU * k as f64 / length as f64))
            .collect();
        let mut packed = vec![(0.0, 0.0); half];
        for (place, share) in shares {
            let at = (place as u64 & (length - 1)) as usize;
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

    /// The sum of `e^(2πi·j·x/length)` over `x` from `low` to `end − 1`, halved at
    /// `j = length/2`, which has no mirror image.
    fn arc(&self, j: u64, low: i64, end: i64) -> Complex {
        let a = self.root(j.wrapping_mul(low as u64));
        let b = self.root(j.wrapping_mul(end as u64));
        let (cos, sin) = self.root(j);
        let (re, im) = (a.0 - b.0, b.1 - a.1);
        // 1 − cos without cancellation; |1 − e^(−iω)|² is twice that.
        let less = if cos > 0.0 {
            sin * sin / (1.0 + cos)
        } else {
            1.0 - cos
        };
        let weight = if j == self.length / 2 { 0.25 } else { 0.5 };
        let turn = sin / less;
        (weight * (re + im * turn), weight * (im - re * turn))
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
}
