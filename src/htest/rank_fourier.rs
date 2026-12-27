//! The Mann–Whitney null distribution near its centre, by a short Fourier sum.
use crate::dd::{dd_add, dd_div, dd_neg};
use crate::math;
use core::f64::consts::{PI, TAU};

/// Largest number of points taken from the power series, and of its terms.
const NEAR: usize = 24;
const TERMS: usize = 44;

/// Room for the points of the characteristic function taken as a product: at most
/// 27 at its smaller peaks and 8 before them.
const FAR: usize = 36;

/// Farthest value of U, in standard deviations from the mean: p is ½ less a sum
/// with an error of some 1e-16, so its relative error grows as p falls.
const MAX_SD: f64 = 3.3;

/// ζ_R(2t)/t, `t` from 1, Riemann's zeta function.
#[rustfmt::skip]
const ZETA: [f64; TERMS] = [
    1.6449340668482264, 0.5411616168555691, 0.3391143539948164, 0.2510193390494861,
    0.2001989150255636, 0.166707681092218, 0.14286589259072266, 0.12500191028242608,
    0.11111153525480723, 0.10000009539620339, 0.09090911258640934, 0.08333333830068242,
    0.07692307806935036, 0.07142857169466671, 0.06666666672875517, 0.06250000001455194,
    0.05882352941518869, 0.055555555556363996, 0.0526315789475599, 0.05000000000004547,
    0.04761904761905845, 0.04545454545454804, 0.043478260869565834, 0.04166666666666682,
    0.040000000000000036, 0.03846153846153847, 0.03703703703703704, 0.03571428571428571,
    0.034482758620689655, 0.03333333333333333, 0.03225806451612903, 0.03125,
    0.030303030303030304, 0.029411764705882353, 0.02857142857142857, 0.027777777777777776,
    0.02702702702702703, 0.02631578947368421, 0.02564102564102564, 0.025,
    0.024390243902439025, 0.023809523809523808, 0.023255813953488372, 0.022727272727272728,
];

/// `P(U ≤ lo·k/2 − d)`, `d > 0`, of the Mann–Whitney U of samples of sizes
/// `lo ≤ k` without ties, whose standard deviation is `sd`. `None` past `MAX_SD`,
/// for `lo` below 22 and for fewer than 58 values: there the sum has more points
/// than it leaves out, or a relative error above 1e-12.
///
/// The characteristic function of `U − lo·k/2` is real,
/// `φ(θ) = Π_{i=1..lo} (i/(k + i))·sin((k + i)θ/2)/sin(iθ/2)`, and summed over the
/// `n` midpoints `θ = (j + ½)π/n` of (0, π)
///
/// `P(U ≤ lo·k/2 − d) = ½ − (1/n)·Σ_j φ(θ)·sin((d − ½)θ)/(2·sin(θ/2))`,
///
/// but for the probability of the values `2n` and more away, which `n` puts 8.6
/// standard deviations out (Abate & Whitt 1992, Queueing Systems 10, 5–87).
///
/// Near 0 `ln φ(θ) = −Σ_{t≥1} ζ_R(2t)/t·(Nθ/2π)^{2t}·c_t` with `N = lo + k` and
/// `c_t = Σ_i ((k + i)^{2t} − i^{2t})/N^{2t}`. The points past its reach, and those
/// at the smaller peaks of φ at other roots of unity, take the product.
pub(super) fn fourier_tail(d: f64, sd: f64, lo: usize, k: usize) -> Option<f64> {
    let (fl, fk) = (lo as f64, k as f64);
    if lo < 22 || lo + k < 58 || d > MAX_SD * sd {
        return None;
    }
    let (big, d) = (fl + fk, d - 0.5);
    // Even: with an odd number a point falls on π/2, where the product is 0/0.
    let n = 2.0 * math::ceil((d + 8.6 * sd) / 4.0);
    let step = PI / n;
    // φ is below e^{−8.6²/2} past `main` points, but for the smaller peaks.
    let main = math::ceil(8.6 / (step * sd)).min(n);
    // Nθ/2π from one point to the next, and at the last one of the series.
    let unit = big / TAU * step;
    let last = (unit * main).min(0.72);
    let near = (math::round(last / unit).min(main) as usize).min(NEAR);
    let terms = (math::ceil(-19.5 / math::log(last)) as usize).min(TERMS);
    let mut c = [0.0; TERMS];
    // Four sizes at a time, which the compiler turns into vector code.
    for first in (0..lo).step_by(4) {
        let of = |add: f64| {
            core::array::from_fn(|l| {
                let i = (first + l + 1) as f64;
                let x = (add + i) / big;
                if first + l < lo { x * x } else { 0.0 }
            })
        };
        let (x2, y2): ([f64; 4], [f64; 4]) = (of(fk), of(0.0));
        let (mut p, mut q) = (x2, y2);
        for c in &mut c[..terms] {
            let mut diff = [0.0; 4];
            for l in 0..4 {
                diff[l] = p[l] - q[l];
                p[l] *= x2[l];
                q[l] *= y2[l];
            }
            *c += (diff[0] + diff[1]) + (diff[2] + diff[3]);
        }
    }
    c.iter_mut().zip(ZETA).for_each(|(c, z)| *c *= z);
    c[0] = fl * fk * (big + 1.0) * (PI * PI / 6.0) / (big * big);
    let mut r2 = [0.0; NEAR];
    for (j, r2) in r2.iter_mut().enumerate() {
        *r2 = (unit * (j as f64 + 0.5)) * (unit * (j as f64 + 0.5));
    }
    let mut ln = [0.0; NEAR];
    for c in c[..terms].iter().rev() {
        for (ln, r2) in ln.iter_mut().zip(r2) {
            *ln = (*ln + c) * r2;
        }
    }
    let (mut above, mut below) = (Sines::new(step * d), Sines::new(step / 2.0));
    let mut sum = (0.0, 0.0);
    for ln in &ln[..near] {
        sum = dd_add(sum, (math::exp(-ln) * above.next() / below.next(), 0.0));
    }
    let mut far = [0.0; FAR];
    let mut len = 0;
    let mut add = |j: f64| {
        debug_assert!(j >= n || len < FAR, "a point is lost");
        if j < n && len < FAR {
            far[len] = (j + 0.5) * step;
            len += 1;
        }
    };
    let mut j = near as f64;
    while j < main {
        add(j);
        j += 1.0;
    }
    // Peaks at θ = π·at, `side` points on each side of the nearest, while the
    // number of samples is below `most`.
    let ways = (1..=lo).fold(1.0, |w, i| w * (fk + i as f64) / i as f64);
    for (at, side, most) in [
        (1.0, 6, 1e30),
        (2.0 / 3.0, 3, 1e22),
        (0.5, 2, 1e19),
        (0.4, 1, 1e18),
        (0.8, 1, 1e18),
        (1.0 / 3.0, 1, 1e16),
    ] {
        if ways < most {
            let centre = math::round(at * n - 0.5);
            for i in -side..=side {
                if centre + f64::from(i) >= j {
                    add(centre + f64::from(i));
                }
            }
        }
    }
    let far = far_sum(&far[..len], d, lo, k);
    let all = dd_add((0.5 * sum.0, 0.5 * sum.1), (far, 0.0));
    Some(dd_add((0.5, 0.0), dd_neg(dd_div(all, (n, 0.0)))).0)
}

/// `sin((j + ½)a)` for `j` = 0, 1, …, by the recurrence of Reinsch (Stoer &
/// Bulirsch, §1.3), which keeps its accuracy at small `a`.
struct Sines {
    value: f64,
    step: f64,
    bend: f64,
}

impl Sines {
    fn new(a: f64) -> Self {
        let sin = libm::sin(0.5 * a);
        Sines {
            value: sin,
            step: 2.0 * sin,
            bend: 4.0 * sin * sin,
        }
    }

    fn next(&mut self) -> f64 {
        let value = self.value;
        self.step -= self.bend * value;
        self.value += self.step;
        value
    }
}

/// `Σ φ(θ)·sin(dθ)/(2·sin(θ/2))` over the points `theta`, φ as a product. The
/// sines of `iθ/2` and `(k + i)θ/2` come from the recurrence of `Sines`, each
/// over its angle, so that neither product leaves the f64 range.
fn far_sum(theta: &[f64], d: f64, lo: usize, k: usize) -> f64 {
    let len = theta.len();
    let [mut inverse, mut bend, mut top, mut bottom] = [[1.0; FAR]; 4];
    let [mut sin, mut step, mut sin_k, mut step_k] = [[0.0; FAR]; 4];
    for (l, theta) in theta.iter().enumerate() {
        let (h, q) = (0.5 * theta, libm::sin(0.25 * theta));
        (inverse[l], bend[l]) = (1.0 / h, 4.0 * q * q);
        (sin[l], step[l]) = (libm::sin(h), libm::sin(h));
        sin_k[l] = libm::sin((k + 1) as f64 * h);
        step_k[l] = 2.0 * q * libm::cos((k as f64 + 0.5) * h);
    }
    for i in 1..=lo {
        let (r, r_k) = (1.0 / i as f64, 1.0 / (k + i) as f64);
        for l in 0..len {
            bottom[l] *= sin[l] * (inverse[l] * r);
            top[l] *= sin_k[l] * (inverse[l] * r_k);
            step[l] -= bend[l] * sin[l];
            sin[l] += step[l];
            step_k[l] -= bend[l] * sin_k[l];
            sin_k[l] += step_k[l];
        }
    }
    let term = |(l, theta): (usize, &f64)| {
        libm::sin(d * theta) / (2.0 * libm::sin(0.5 * theta)) * top[l] / bottom[l]
    };
    theta.iter().enumerate().map(term).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// (t + ½)·ζ(2t) = Σ_{j=1..t−1} ζ(2j)·ζ(2t − 2j), from ζ(2) = π²/6.
    #[test]
    fn zeta_values() {
        let mut zeta = [PI * PI / 6.0; TERMS + 1];
        for t in 1..=TERMS {
            if t > 1 {
                let sum: f64 = (1..t).map(|j| zeta[j] * zeta[t - j]).sum();
                zeta[t] = sum / (t as f64 + 0.5);
            }
            assert!(
                (ZETA[t - 1] * t as f64 / zeta[t] - 1.0).abs() < 1e-14,
                "{t}"
            );
        }
    }
}
