//! The Wilcoxon signed-rank statistic W⁺ and its null distribution: given the
//! ranks, every difference is above or below 0 with probability ½.
//!
//! - F. Wilcoxon (1945), "Individual comparisons by ranking methods", Biometrics
//!   Bulletin 1(6), 80–83.
//! - J. W. Pratt (1959), "Remarks on zeros and ties in the Wilcoxon signed rank
//!   procedures", J. Amer. Statist. Assoc. 54(287), 655–667.
//! - B. Streitberg & J. Röhmel (1986), "Exact distributions for permutation and
//!   rank tests", Statist. Software Newsletter 12(1), 10–17.
use crate::Sidedness;
use crate::dd::{dd_add, dd_div, dd_mul, dd_neg, exp_dd, ln_dd, two_prod, two_sum};
use crate::htest::rank::{radius, series_tail, tie_sizes};
use crate::htest::rank_ties::{Complex, Group, cis, gcd, mul, one_minus, tie_groups};
use crate::htest::signed_rank_table::SIGNED_RANK;
use crate::htest::tails::side_p;
use crate::linalg::dot;
use crate::math;
use crate::special::masses::binom_tails;
use crate::transform::{Ties, rank};
use alloc::vec::Vec;
use core::f64::consts::{PI, TAU};

/// Largest work of `count` up to `FAR_SD` and past it, in additions: 2 to 3 ms,
/// and 50 ms.
const COUNT_WORK: [f64; 2] = [1e7, 2e8];

/// Tails past this many standard deviations are never read off `series_tail`,
/// whose error passes 1e-14 at 25 for thousands of values. Out there more and
/// more angles of `circle_sum` count, so `count` takes more of them.
const FAR_SD: f64 = 20.0;

/// `circle_sum` leaves out terms below e^−40 of the largest.
const NEGLIGIBLE: f64 = 40.0;

/// Largest work of `circle_sum` between its two ends, in cosines: 0.1 s before
/// `count_sums`, else 1 to 2 s.
const CIRCLE_WORK: [f64; 2] = [1.5e7, 1.5e8];

/// `count_sums` is for at most this many values outside the largest group, this
/// many sums (up to 100 MB with the copy), and this many over all its steps: 0.3 s.
const MOST_OTHERS: usize = 300;
const MOST_SUMS: [usize; 2] = [1 << 21, 200_000_000];

/// The ranks of the absolute differences, doubled so that midranks are whole.
pub(super) struct SignedRanks {
    /// In the order of the data, with the sign of the difference: 0 for a zero
    /// difference, which keeps its place in the ranking.
    signed: Vec<f64>,
    /// The ranks of the nonzero differences; none where a difference is NaN or
    /// every one is zero.
    groups: Vec<Group>,
    /// 2W⁺ and 2(W⁺ + W⁻), NaN where a difference is NaN.
    twice_w: f64,
    total: f64,
}

impl SignedRanks {
    /// From at least one difference.
    pub(super) fn new(d: &[f64]) -> Self {
        let size: Vec<f64> = d.iter().map(|&d| math::fabs(d)).collect();
        let mut signed = rank(&size, Ties::Average).expect("a fitted sample is not empty");
        let nan = d.iter().any(|d| d.is_nan());
        if nan {
            signed.fill(f64::NAN);
            return SignedRanks {
                signed,
                groups: Vec::new(),
                twice_w: f64::NAN,
                total: f64::NAN,
            };
        }
        let sizes = tie_sizes(&signed);
        let mut groups = tie_groups(sizes.iter());
        if d.contains(&0.0) {
            groups.remove(0);
        }
        for (r, &d) in signed.iter_mut().zip(d) {
            let sign = if d == 0.0 {
                0.0
            } else {
                math::copysign(1.0, d)
            };
            *r *= 2.0 * sign;
        }
        let twice_w = signed.iter().fold(0.0, |sum, r| sum + r.max(0.0));
        let total = signed.iter().fold(0.0, |sum, r| sum + math::fabs(*r));
        SignedRanks {
            signed,
            groups,
            twice_w,
            total,
        }
    }

    /// W⁺ − (W⁺ + W⁻)/2 with the signs of the differences multiplied by `signs`,
    /// exact. NaN where a difference is NaN.
    pub(super) fn flipped(&self, signs: &[f64]) -> f64 {
        dot(signs, &self.signed) / 4.0
    }

    pub(super) fn w(&self) -> f64 {
        self.twice_w / 2.0
    }

    /// (W⁺ − W⁻)/(W⁺ + W⁻), 0/0 where every difference is zero.
    pub(super) fn rank_biserial(&self) -> f64 {
        (2.0 * self.twice_w - self.total) / self.total
    }

    /// NaN where a difference is NaN; 1 where every one is zero, as W⁺ is then 0
    /// for every choice of signs.
    pub(super) fn p(&self, side: Sidedness) -> f64 {
        if self.twice_w.is_nan() {
            return f64::NAN;
        }
        if self.groups.is_empty() {
            return 1.0;
        }
        let (w, total) = (self.twice_w as u64, self.total as u64);
        // Turning every sign round swaps W⁺ and W⁻.
        side_p(
            side,
            2 * w > total,
            || cdf(w, &self.groups),
            || cdf(total - w, &self.groups),
        )
    }
}

/// `P(S ≤ s)` of the sum `S` of doubled ranks, each in it with probability ½.
/// `S` is symmetric about half the sum of all, so only the shorter side is
/// computed.
fn cdf(s: u64, groups: &[Group]) -> f64 {
    let unit = groups.iter().fold(0, |a, g| gcd(a, g.0));
    let groups: Vec<Group> = groups.iter().map(|&(v, t)| (v / unit, t)).collect();
    let s = s / unit;
    let all: u64 = groups.iter().map(|&(v, t)| v * t as u64).sum();
    if s >= all {
        return 1.0;
    }
    let short = s.min(all - 1 - s);
    let p = lower_tail(short, all, &groups);
    if short == s { p } else { 1.0 - p }
}

/// `cdf` for `s` below the centre and ranks without a common factor.
fn lower_tail(s: u64, all: u64, groups: &[Group]) -> f64 {
    let n = groups.iter().map(|g| g.1).sum::<usize>();
    // Without ties or zeros the ranks are 1..=n and the variance is a product.
    let untied = groups.len() == n && groups[n - 1].0 == n as u64;
    if untied {
        if let Some(p) = SIGNED_RANK.cdf(n, s as usize, all as usize) {
            return p;
        }
    }
    let f = n as f64;
    let quarter = if untied {
        dd_div(two_prod(f * (f + 1.0), 2.0 * f + 1.0), (48.0, 0.0))
    } else {
        let square = |&(v, t): &Group| t as f64 * (v as f64 * v as f64);
        (groups.iter().map(square).sum::<f64>() / 8.0, 0.0)
    };
    let sd = math::sqrt(2.0 * quarter.0);
    let d = all as f64 / 2.0 - s as f64;
    let far = d > FAR_SD * sd;
    if untied && !far {
        if let Some(p) = series_tail(d, sd, quarter, n, |i| 2.0 * i) {
            return p;
        }
    }
    if (s + 1) as f64 * f <= COUNT_WORK[usize::from(far)] {
        return count(s as usize, groups);
    }
    let largest = groups.iter().map(|g| g.1).max().unwrap_or(0);
    if n - largest <= MOST_OTHERS {
        let (p, whole) = circle_sum(s, d, sd, groups, CIRCLE_WORK[0]);
        if whole {
            return p;
        }
        if let Some(p) = count_sums(s, groups) {
            return p;
        }
    }
    circle_sum(s, d, sd, groups, CIRCLE_WORK[1]).0
}

/// `P(S ≤ top)` by the shift algorithm (Streitberg & Röhmel 1986), halved at
/// each value. The probabilities carry 2⁹⁰⁰, to stay out of the subnormals.
fn count(top: usize, groups: &[Group]) -> f64 {
    let mut p = alloc::vec![0.0; top + 1];
    p[0] = math::pow2(900);
    let mut len = 1usize;
    for &(v, t) in groups {
        // `top` fits a `usize`; a rank above it only halves.
        let v = usize::try_from(v).unwrap_or(usize::MAX);
        for _ in 0..t {
            len = len.saturating_add(v).min(top + 1);
            for i in (v..len).rev() {
                p[i] = 0.5 * (p[i] + p[i - v]);
            }
            p[..v.min(len)].iter_mut().for_each(|p| *p *= 0.5);
        }
    }
    let sum = p.iter().fold((0.0, 0.0), |sum, &p| dd_add(sum, (p, 0.0)));
    sum.0 * math::pow2(-900)
}

/// `P(S ≤ s)` by the shift algorithm over the sums that occur, for samples where
/// 0 or one value holds nearly all: `m` other values have at most about `m³/3`
/// different sums there, however large the ranks. The largest group comes last, as
/// a binomial tail. `None` above `MOST_SUMS`. The probabilities carry 2⁹⁰⁰, as in
/// `count`.
fn count_sums(s: u64, groups: &[Group]) -> Option<f64> {
    let largest = (0..groups.len()).max_by_key(|&i| groups[i].1)?;
    let mut work = 0;
    let (mut sums, mut next) = (alloc::vec![(0, math::pow2(900))], Vec::new());
    for (i, &(v, t)) in groups.iter().enumerate() {
        for _ in 0..if i == largest { 0 } else { t } {
            // The sums without and with this value, both ascending, merged.
            next.clear();
            let mut with = sums.iter().map(|&(sum, p)| (sum + v, 0.5 * p)).peekable();
            for &(sum, p) in &sums {
                while let Some(w) = with.next_if(|w| w.0 < sum) {
                    next.push(w);
                }
                let same = with.next_if(|w| w.0 == sum).map_or(0.0, |w| w.1);
                next.push((sum, 0.5 * p + same));
            }
            next.extend(with.take_while(|w| w.0 <= s));
            work += next.len();
            if next.len() > MOST_SUMS[0] || work > MOST_SUMS[1] {
                return None;
            }
            core::mem::swap(&mut sums, &mut next);
        }
    }
    let (v, t) = groups[largest];
    // The tail of the largest group for the last number of its values that fit.
    let mut tail = (u64::MAX, 0.0);
    let total = sums.iter().fold((0.0, 0.0), |total, &(sum, p)| {
        let fit = (s - sum) / v;
        if fit != tail.0 {
            let rest = (t as u64).saturating_sub(fit) as f64;
            let p = if rest == 0.0 {
                1.0
            } else {
                binom_tails(fit as f64, rest, 0.5).0
            };
            tail = (fit, p);
        }
        dd_add(total, two_prod(p, tail.1))
    });
    Some(total.0 * math::pow2(-900))
}

/// `σ` of the circle `|z| = e^{−σ}` through the saddle point of `circle_sum`
/// for the sum `aim > 0`, by Newton's method from `start`.
fn saddle(aim: f64, start: f64, groups: &[Group]) -> f64 {
    let mut sigma = start;
    for _ in 0..50 {
        let e = math::expm1(sigma);
        let (mut mean, mut var) = (1.0 / e, (e + 1.0) / (e * e));
        for &(v, t) in groups {
            let (v, t) = (v as f64, t as f64);
            let p = 1.0 / (1.0 + math::exp(sigma * v));
            mean += t * v * p;
            var += t * v * v * p * (1.0 - p);
        }
        let step = (mean - aim) / var;
        sigma = (sigma + step).max(sigma / 4.0);
        if math::fabs(step) <= 0.01 * sigma {
            break;
        }
    }
    sigma
}

/// One group in `circle_sum`.
struct Draw {
    /// The doubled rank and the number of values.
    v: u64,
    t: usize,
    /// `tanh(σv/2)` and `1/cosh²(σv/2)`.
    tanh: f64,
    sech2: f64,
    /// `t/(4·cosh²(σv/2))`, the variance of a draw of 0 or 1 for each value.
    weight: f64,
}

impl Draw {
    fn new(&(v, t): &Group, sigma: f64) -> Self {
        let e = math::exp(-sigma * v as f64);
        // Rounded up past 1 the logarithm in `product` would be NaN.
        let sech2 = (4.0 * e / ((1.0 + e) * (1.0 + e))).min(1.0);
        Draw {
            v,
            t,
            tanh: -math::expm1(-sigma * v as f64) / (1.0 + e),
            sech2,
            weight: 0.25 * t as f64 * sech2,
        }
    }
}

/// `P(S ≤ s)` for `s = centre − d`, `d > 0`, from the generating function
/// `G(z) = E[z^S] = Π ((1 + z^v)/2)^t` over the groups.
///
/// `P(S ≤ s)` is the coefficient of `z^s` in `G(z)/(1 − z)`: the mean of
/// `G(z)·z^{−s}/(1 − z)` over `n` equally spaced points of a circle of radius
/// `e^{−σ} < 1` through the saddle point, with `n` so large that the
/// coefficients of `z^{s + n}, z^{s + 2n}, …` are below rounding.
///
/// At the angle φ the product is at most `e^{−fall}` of its value at 0,
/// `fall = Σ weight·(1 − cos φv)`, which changes no faster than `Σ weight·v`.
/// Some of the groups alone give a bound too. So the sum adds up groups from the
/// smallest rank on until the product is far below rounding, and steps over all
/// the angles where it must stay so.
///
/// The terms that count can still be too many (`most_work`) where 0 or one value
/// holds most of a large sample and tens to thousands of others are nearly all
/// different. Then the sum leaves out the angles far from both 0 and the half
/// period that it has not reached, and gives `false` beside the result.
fn circle_sum(s: u64, d: f64, sd: f64, groups: &[Group], most_work: f64) -> (f64, bool) {
    let fs = s as f64;
    let sigma = saddle(fs.max(0.5), radius(d, sd), groups);
    // ln(G(e^{−σ})·e^{σs}), with e^{−σv} in double-double by one Newton step.
    let ln_g = groups.iter().fold(two_prod(sigma, fs), |sum, &(v, t)| {
        let x = two_prod(-sigma, v as f64);
        let one = if x.0 < -60.0 {
            (1.0, 0.0)
        } else {
            let z = exp_dd(x);
            let off = dd_add(x, dd_neg(ln_dd((z, 0.0)))).0;
            dd_add((1.0, 0.0), two_sum(z, z * off))
        };
        let ln = ln_dd((0.5 * one.0, 0.5 * one.1));
        dd_add(sum, dd_mul(ln, (t as f64, 0.0)))
    });
    // P(S ≤ s) ≤ G(e^{−σ})·e^{σs}: here below the f64 range.
    if ln_g.0 < -746.0 {
        return (0.0, true);
    }
    let n = math::ceil((NEGLIGIBLE + 2.0 - ln_g.0) / sigma);
    let points = n as u64;
    let draws: Vec<Draw> = groups.iter().map(|g| Draw::new(g, sigma)).collect();
    // Terms up to `reach` are within 10 standard deviations of 0, and those from
    // `end` on of the half period.
    let reach = (10.0 / sd / TAU * n) as u64;
    let end = (points / 2).saturating_sub(reach);
    // The groups below and above the largest. Where that one or 0 holds nearly all
    // values, the ranks on each side are close together, and the sum can step over
    // far more angles by their differences alone (`turned`).
    let largest = (0..groups.len()).max_by_key(|&i| groups[i].1).unwrap_or(0);
    let sides = [&draws[..largest], &draws[largest + 1..]];
    let from_first = |side: &[Draw], g: &Draw| (g.v - side[0].v) as f64;
    let moment = |side: &[Draw]| {
        side.iter()
            .map(|g| g.weight * from_first(side, g))
            .sum::<f64>()
    };
    let spread = sides.map(moment).iter().sum::<f64>();
    let size = sides
        .iter()
        .flat_map(|side| side.iter())
        .map(|g| g.weight * g.v as f64);
    // The first angle at which to try that: after a failure none before `retry` can pass.
    let mut retry = if spread < size.sum::<f64>() / 8.0 {
        0
    } else {
        u64::MAX
    };
    let (mut l, mut work, mut whole) = (0, 0.0, true);
    let mut sum = (0.0, 0.0);
    while 2 * l <= points {
        if l <= reach {
            work = 0.0;
        } else if work > most_work {
            whole &= l >= end;
            l = l.max(end);
        }
        let turns = l as f64 / n;
        let phi = TAU * turns;
        let (mut fall, mut slope) = (0.0, 0.0);
        for g in &draws {
            // Whole turns out first: the cosine of an angle above 1.6e6 is slow.
            let at = turns * g.v as f64;
            fall += g.weight * (1.0 - libm::cos(TAU * (at - (at + 0.5) as i64 as f64)));
            slope += g.weight * g.v as f64;
            work += 1.0;
            if fall > 2.0 * NEGLIGIBLE {
                break;
            }
        }
        if fall > NEGLIGIBLE {
            if l >= retry {
                let slack = sides.iter().map(|side| turned(side, turns)).sum::<f64>() - NEGLIGIBLE;
                work += 2.0 * draws.len() as f64;
                let stride = ((math::fabs(slack) / spread / TAU * n) as u64).max(1);
                if slack > 0.0 {
                    l += stride;
                    continue;
                }
                // `stride` is u64::MAX where each side is one group.
                retry = l.saturating_add(stride);
            }
            l += (((fall - NEGLIGIBLE) / slope / TAU * n) as u64).max(1);
            continue;
        }
        work += 3.0 * draws.len() as f64;
        let z = product(&draws, l, points, (2.0 * d) as u64);
        let below = one_minus(-sigma, phi);
        let term = (z.0 * below.0 + z.1 * below.1) / (below.0 * below.0 + below.1 * below.1);
        // Points l and n − l are conjugate.
        let twice = if l == 0 || 2 * l == points { 1.0 } else { 2.0 };
        sum = dd_add(sum, (twice * term, 0.0));
        l += 1;
    }
    (exp_dd(ln_g) * sum.0 / n, whole)
}

/// `Σ weight − |Σ weight·e^{iφv}|` over `side` at the angle `φ` of `turns`: the least
/// `fall` of these groups for any common shift of their ranks. It changes no faster
/// than `Σ weight·(v − v₀)`, `v₀` the first rank.
fn turned(side: &[Draw], turns: f64) -> f64 {
    let (mut all, mut re, mut im) = (0.0, 0.0, 0.0);
    for g in side {
        let at = turns * (g.v - side[0].v) as f64;
        let (cos, sin) = cis(TAU * (at - (at + 0.5) as i64 as f64));
        all += g.weight;
        re += g.weight * cos;
        im += g.weight * sin;
    }
    all - math::sqrt(re * re + im * im)
}

/// `G(z)·z^{−s}` at the point `l` of `n` in `circle_sum`, over its value at the
/// point 0; `twice_d` is the sum of all the ranks less `2s`.
///
/// With `h = φv/2` a value contributes `e^{ih}·(cos h − i·tanh(σv/2)·sin h)`, and
/// the `e^{ih}` with `z^{−s}` leave `e^{iφ·twice_d/2}`. The angles are reduced in
/// integers. The product of thousands of factors near 1 is compensated: `z·(1 +
/// x)` as `z + z·x` with its rounding errors in `lost`. Large powers go through
/// logarithms.
fn product(draws: &[Draw], l: u64, n: u64, twice_d: u64) -> Complex {
    // π·l·k/n less the nearest whole multiple of π, and whether that is odd: then
    // the sine and the cosine change sign.
    let half_angle = |k: u64| {
        let at = u128::from(l) * u128::from(k);
        let (turns, at) = match u64::try_from(at) {
            Ok(at) => (at / n, at % n),
            Err(_) => ((at / u128::from(n)) as u64, (at % u128::from(n)) as u64),
        };
        if 2 * at > n {
            (turns % 2 == 0, -PI * ((n - at) as f64 / n as f64))
        } else {
            (turns % 2 == 1, PI * (at as f64 / n as f64))
        }
    };
    let (mut z, mut lost): (Complex, Complex) = ((1.0, 0.0), (0.0, 0.0));
    let (mut size, mut angle) = (0.0, 0.0);
    let (mut negative, h) = half_angle(twice_d);
    angle += h;
    for g in draws {
        let (odd, h) = half_angle(g.v);
        negative ^= odd && g.t % 2 == 1;
        if g.t <= 4 {
            let (sin, cos) = libm::sincos(0.5 * h);
            let x = (-2.0 * sin * sin, -2.0 * g.tanh * sin * cos);
            for _ in 0..g.t {
                let (more, more_lost) = (mul(z, x), mul(lost, x));
                let (re, im) = (two_sum(z.0, more.0), two_sum(z.1, more.1));
                z = (re.0, im.0);
                lost.0 += more_lost.0 + re.1;
                lost.1 += more_lost.1 + im.1;
            }
        } else {
            let (sin, cos) = libm::sincos(h);
            size += 0.5 * g.t as f64 * libm::log1p(-g.sech2 * sin * sin);
            angle -= g.t as f64 * libm::atan2(g.tanh * sin, cos);
        }
    }
    let (re, im) = mul((z.0 + lost.0, z.1 + lost.1), cis(angle));
    let size = if negative {
        -math::exp(size)
    } else {
        math::exp(size)
    };
    (size * re, size * im)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `n` ranks with groups of the sizes `size(0)`, `size(1)`, …, the first left
    /// out as zeros where `zeros`, and `(sum of all, sd)`.
    fn groups(n: u32, zeros: bool, size: impl Fn(u32) -> u32) -> (Vec<Group>, u64, f64) {
        let (mut left, mut sizes) = (n, Vec::new());
        while left > 0 {
            sizes.push(size(sizes.len() as u32).min(left));
            left -= sizes[sizes.len() - 1];
        }
        let mut groups = tie_groups(sizes.iter());
        if zeros {
            groups.remove(0);
        }
        let unit = groups.iter().fold(0, |a, g| gcd(a, g.0));
        groups.iter_mut().for_each(|g| g.0 /= unit);
        let all = groups.iter().map(|&(v, t)| v * t as u64).sum();
        let square: u64 = groups.iter().map(|&(v, t)| t as u64 * v * v).sum();
        (groups, all, math::sqrt(square as f64) / 2.0)
    }

    /// The circle sum against the count, for every shape of ties it can meet and
    /// tails down to p = 1e-250.
    #[test]
    fn circle_matches_count() {
        let mut checks = 0;
        for n in [200, 500] {
            for (name, (groups, all, sd)) in [
                ("no ties", groups(n, false, |_| 1)),
                ("one zero", groups(n, true, |_| 1)),
                (
                    "one tied pair",
                    groups(n, false, |i| 1 + u32::from(i == n / 2)),
                ),
                ("two ranks", groups(n, false, |_| 2 * n / 5)),
                ("two ranks, 9 to 1", groups(n, false, |_| 9 * n / 10)),
                ("tens", groups(n, true, |_| 10)),
                (
                    "mixed",
                    groups(n, false, |i| [1, 1, 2, 1, 6][i as usize % 5]),
                ),
                (
                    "most tied low",
                    groups(n, false, |i| if i == 0 { n - 40 } else { 1 }),
                ),
                (
                    "most tied high",
                    groups(n, false, |i| if i == 40 { n - 40 } else { 1 }),
                ),
            ] {
                for x in [0.0, 0.7, 2.0, 4.0, 7.0, 12.0, 20.0, 30.0] {
                    let centre = all as f64 / 2.0;
                    let s = (centre - x * sd).min(centre - 0.5) as u64;
                    let want = count(s as usize, &groups);
                    if centre < x * sd || want < 1e-250 {
                        break;
                    }
                    // With one tied pair only the angles near 0 and near the half
                    // period count, so the sum may leave out all the others.
                    let ends = name == "one tied pair" && x <= 4.0;
                    for most_work in [CIRCLE_WORK[1], 0.0]
                        .into_iter()
                        .take(1 + usize::from(ends))
                    {
                        let got = circle_sum(s, centre - s as f64, sd, &groups, most_work).0;
                        let off = math::fabs(got / want - 1.0);
                        assert!(
                            off < 1e-14,
                            "{name}, n {n}, {x} sd, {most_work}: {got:e} {want:e} {off:e}"
                        );
                        checks += 1;
                    }
                }
            }
        }
        assert_eq!(checks, 119);
    }

    /// `1/cosh²` of a tiny argument, where `4e/(1 + e)²` can round to above 1.
    #[test]
    fn draw_of_a_small_rank() {
        for i in 1..1000 {
            let sigma = f64::from(i) * 2e-11;
            assert!(Draw::new(&(1, 6), sigma).sech2 <= 1.0, "{sigma:e}");
        }
    }

    /// Every stored p against the count, on both sides of the centre, and the first
    /// size without one.
    #[test]
    fn stored_p_matches_count() {
        for n in 2..=40 {
            let (groups, all, _) = groups(n, false, |_| 1);
            let stored = |s: u64| SIGNED_RANK.cdf(n as usize, s as usize, all as usize);
            for s in 0..all {
                let (want, got) = (count(s as usize, &groups), stored(s).unwrap());
                assert!(math::fabs(got / want - 1.0) < 4e-16, "n {n} s {s}");
                assert_eq!(cdf(s, &groups), got);
            }
            assert_eq!((stored(all), stored(all + 1)), (Some(1.0), None));
        }
        for n in [0, 1, 41, usize::MAX - 1] {
            assert_eq!(SIGNED_RANK.cdf(n, 0, 10), None);
        }
    }

    /// `series_tail` against the count where it starts and stops.
    #[test]
    fn series_matches_count() {
        for (n, lo, hi) in [
            (124, 0.0, 0.2),
            (200, 0.0, 3.4),
            (300, 0.0, 4.6),
            (800, 5.0, 8.0),
        ] {
            let (groups, all, sd) = groups(n, false, |_| 1);
            let f = f64::from(n);
            let half = dd_div(two_prod(f * (f + 1.0), 2.0 * f + 1.0), (48.0, 0.0));
            let (mut hits, mut misses) = (0, 0);
            for i in 0..=20 {
                let x = lo + (hi - lo) * f64::from(i) / 20.0;
                let s = ((all as f64 / 2.0 - x * sd) as u64).min((all - 1) / 2);
                let d = all as f64 / 2.0 - s as f64;
                let Some(got) = series_tail(d, sd, half, n as usize, |i| 2.0 * i) else {
                    misses += 1;
                    continue;
                };
                let want = count(s as usize, &groups);
                let off = math::fabs(got / want - 1.0);
                assert!(off < 1e-14, "n {n}, {x} sd: {got:e} {want:e}");
                hits += 1;
            }
            assert!(hits > 0 && misses > 0, "n {n}: {hits} {misses}");
        }
    }
}
