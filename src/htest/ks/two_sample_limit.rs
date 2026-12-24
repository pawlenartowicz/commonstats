//! The large-sample null distribution of the two-sample statistic.
//!
//! - M. Broadie, P. Glasserman & S. Kou (1997), "A continuity correction for
//!   discrete barrier options", Math. Finance 7(4), 325–349.
//! - D. S. Dimitrova, Y. Jia & V. K. Kaishev (2026), "Efficient exact
//!   calculation of p-values of the two-sample Kolmogorov–Smirnov and Kuiper
//!   tests", J. Stat. Comput. Simul. 96(18), 5116–5134.
//! - J. L. Hodges (1958), "The significance probability of the Smirnov
//!   two-sample test", Ark. Mat. 3(5), 469–486.
//! - C. Loader (2000), "Fast and accurate computation of binomial
//!   probabilities".
use super::two_sample::Pooled2;
use crate::Sidedness;
use crate::math;
use alloc::vec::Vec;

/// Nodes and weights of the 8-point Gauss–Legendre rule on [−1, 1].
const GL8: [(f64, f64); 8] = [
    (-0.960_289_856_497_536_3, 0.101_228_536_290_376_26),
    (-0.796_666_477_413_626_7, 0.222_381_034_453_374_48),
    (-0.525_532_409_916_329, 0.313_706_645_877_887_3),
    (-0.183_434_642_495_649_8, 0.362_683_783_378_362),
    (0.183_434_642_495_649_8, 0.362_683_783_378_362),
    (0.525_532_409_916_329, 0.313_706_645_877_887_3),
    (0.796_666_477_413_626_7, 0.222_381_034_453_374_48),
    (0.960_289_856_497_536_3, 0.101_228_536_290_376_26),
];

/// Largest number of kernel values of one p-value, 25 to 30 ns each.
const MAX_COST: f64 = 3e6;

/// Probability that a Brownian bridge over a time `dt` touches a bound, from
/// the distances `a` and `b` of its two ends below the upper one. The lower
/// bound lies `width` under it, ∞ for none. By reflection: one bound gives
/// `e^(−2ab/dt)`, two the alternating sum over the images at distances
/// `k·width`. 1 when the bounds are so close that the bridge stays between
/// them with a probability below 1e-16.
fn bridge_hits(a: f64, b: f64, dt: f64, width: f64) -> f64 {
    if a <= 0.0 || b <= 0.0 || a >= width || b >= width || width * width < 0.125 * dt {
        return 1.0;
    }
    let e = |x: f64, y: f64| math::exp(-2.0 * x * y / dt);
    if width == f64::INFINITY {
        return e(a, b);
    }
    let gap = math::fabs(a - b);
    let mut sum = e(a, b) + e(width - a, width - b);
    // The images fall like e^(−2k(k − 1)·width²/dt): at most 14 rounds.
    let mut far = width;
    loop {
        let back = e(far, far - gap);
        sum += e(far + a, far + b) + e(far + width - a, far + width - b);
        sum -= back + e(far, far + gap);
        if back <= 1e-17 {
            return sum.clamp(0.0, 1.0);
        }
        far += width;
    }
}

/// The binomial mass of `a = c·pa + x` A values among `c`, `pb = 1 − pa`, as a
/// smooth function of `x`: Stirling's formula with its first correction, the
/// saddle-point form of Loader (2000), `√(c/(2π·a·b))·e^(−D)` with the deviance
/// `D = a·ln(a/(c·pa)) + b·ln(b/(c·pb))`, `b = c − a`. 0 for `a` or `b` ≤ 0.
fn binomial(c: f64, x: f64, pa: f64, pb: f64) -> f64 {
    let (a, b) = (c * pa + x, c * pb - x);
    if a <= 0.0 || b <= 0.0 {
        return 0.0;
    }
    let deviance = a * math::log(a / (c * pa)) + b * math::log(b / (c * pb));
    let stirling = (1.0 / c - 1.0 / a - 1.0 / b) / 12.0;
    math::exp(stirling - deviance) * math::sqrt(c / (2.0 * core::f64::consts::PI * a * b))
}

/// The checks as steps `(end, continuous)` from one tie-group end to the next.
/// A group with a share of at least `cut` of the values is a step of its own;
/// a run of smaller ones is one step, continuous. A run shorter than `cut` in
/// front of a larger group is joined to it. Also whether any was.
fn steps(p: &Pooled2, cut: f64) -> (Vec<(u64, bool)>, bool) {
    let least = cut * (p.m + p.n) as f64;
    let (mut steps, mut joined): (Vec<(u64, bool)>, bool) = (Vec::new(), false);
    // The ends before the last group and before the last step.
    let (mut t0, mut start) = (0, 0);
    for t in (1u64..).zip(&p.end).filter(|e| *e.1).map(|e| e.0) {
        let small = ((t - t0) as f64) < least;
        match steps.last_mut() {
            Some(last) if last.1 && small => last.0 = t,
            Some(last) if last.1 && ((last.0 - start) as f64) < least => {
                *last = (t, false);
                joined = true;
            }
            _ => {
                start = t0;
                steps.push((t, small));
            }
        }
        t0 = t;
    }
    (steps, joined)
}

/// The steps, and the number of panels of the integral over a range `width`:
/// panels of at most 5 standard deviations of the shortest step, at the
/// smallest `cut` of [`steps`], from `least` on, that keeps the cost within
/// [`MAX_COST`]. Last, whether checks were given up for it: a run joined to a
/// large group, or groups above `least` taken into a run.
fn plan(p: &Pooled2, least: f64, width: f64, reach: f64) -> (Vec<(u64, bool)>, usize, bool) {
    let mut cut = least;
    loop {
        let (steps, joined) = steps(p, cut);
        let (mut shortest, mut roots, mut t0) = (1.0_f64, 0.0, 0);
        for &(t, _) in &steps {
            let dt = (t - t0) as f64 / (p.m + p.n) as f64;
            // A last step below `cut` carries no mass worth resolving.
            if dt >= cut {
                shortest = shortest.min(dt);
            }
            roots += math::sqrt(dt);
            t0 = t;
        }
        let panels = math::ceil(width / (5.0 * math::sqrt(shortest))) + 1.0;
        let nodes = 8.0 * panels;
        let cost = nodes * nodes * (steps.len() as f64).min(2.0 * reach * roots / width);
        if cost <= MAX_COST || cut > 1.0 {
            return (steps, panels as usize, joined || cut > least);
        }
        cut *= 2.0;
    }
}

/// How far a count of variance at most `v` goes from its mean, but for a
/// probability of at most `e^(−reach²/2)` on each side: Bernstein's inequality.
fn farthest(reach: f64, v: f64) -> f64 {
    let third = reach * reach / 6.0;
    third + math::sqrt(third * third + reach * reach * v)
}

/// Fewest expected values of the rarer sample in a tie group that is a step of
/// its own. With 8 (4000 and 60 000 values in 500 equal groups) `binomial`
/// loses mass at 0 in each step, and p comes out up to 6% low.
const LEAST_COUNT: f64 = 10.0;

/// A tie group with at least this share of the values is a step of its own
/// whatever its counts: a few groups are no continuous run (300 and 5000 values
/// with 90% in one group and 2.5% in each of four others).
const LARGE_SHARE: f64 = 0.02;

/// The upper bound at the tie-group end `t`: the smallest count of the sample
/// of size `m` that violates it, less half a count and the mean `t·m/total`.
/// For the other sample it is the lower bound with the sign changed.
fn half_count(t: u64, m: u64, total: u64, dmn: u64) -> f64 {
    let (size, tm) = (i128::from(total), i128::from(t) * i128::from(m));
    let first = (tm + i128::from(dmn) + size - 1).div_euclid(size);
    (first * size - tm) as f64 / total as f64 - 0.5
}

/// How far the bound over the run of small groups from `from` to `t` moves
/// outwards, for a sample of size `m`: the mean over the values of the run of
/// - the mean overshoot of the walk past the bound, `(1 + min(pa, pb))/6` at an
///   untied value (Hodges 1958, eq. 5.3) and `0.5826·σ` at a tie group, `σ²`
///   the variance of its count (Broadie, Glasserman & Kou 1997), but no less
///   than at an untied value;
/// - the distance from the bound to [`half_count`] at the check.
fn run_shift(p: &Pooled2, from: u64, t: u64, m: u64, dmn: u64) -> f64 {
    let total = p.m + p.n;
    let nf = total as f64;
    let share = m as f64 / nf;
    let untied = (1.0 + share.min(1.0 - share)) / 6.0;
    let (mut sum, mut t0) = (0.0, from);
    for s in (from + 1..=t).filter(|&s| p.end[s as usize - 1]) {
        let g = (s - t0) as f64;
        let overshoot = if g == 1.0 {
            untied
        } else {
            untied.max(0.5826 * math::sqrt(share * (1.0 - share) * g))
        };
        sum += g * (overshoot + half_count(s, m, total, dmn) - dmn as f64 / nf);
        t0 = s;
    }
    sum / (t - from) as f64
}

/// `P(m·n·D ≥ dmn)` under the null for large samples. The integral
/// over the tie-group ends and its order are those of the limit distribution
/// of Dimitrova, Jia & Kaishev (2026, Theorem 2.3), a Brownian bridge. Here
/// the steps keep the skewness that the bridge drops, of order `(n −
/// m)/√(m·n·(m + n))`.
///
/// `x` is the A count at a tie-group end less its mean `t·pa`, `pa` the share
/// of A in all values. Under the null the counts of the groups are binomial
/// with probability `pa`, given that they add up to `m`. So the density of a
/// step is the binomial mass ([`binomial`]), and that of the way back to 0 too.
///
/// A large tie group is checked at its end only, with the usual continuity
/// correction: the bound lies half a count inside the first count that
/// violates it. Over a run of small ones ([`steps`]) it is checked all the
/// way, and the bridge between the two ends of the run is corrected twice:
/// - the bound moves outwards by [`run_shift`];
/// - with `a` and `b` the distances of the two ends below the bound, `v =
///   pa·pb·c` for a run of `c` values and `s = 1 + (pb − pa)·(a − b)/(3v)`, the
///   probability of a touch is `s·e^(−2ab/(v·s))`: the first order in the
///   skewness, both in the most likely path over the bound (the exponent) and
///   in the mean over the paths near it (the factor). It is derived for a
///   small share `pa` or `pb`; for other shares it rests on the comparison
///   with the exact count.
///
/// Also returns whether checks were given up to keep the cost down ([`plan`]).
///
/// The p-value is the sum of the masses that first leave the bounds at each
/// step, never `1 − P(inside)`. O(m + n + `MAX_COST`) time for `z =
/// dmn/√(m·n·(m + n))` below 20.
pub(super) fn smirnov2_limit_sf(p: &Pooled2, dmn: u64, side: Sidedness) -> (f64, bool) {
    if dmn == 0 {
        return (1.0, false);
    }
    let two_sided = matches!(side, Sidedness::TwoSided);
    let m = if matches!(side, Sidedness::Less) {
        p.n
    } else {
        p.m
    };
    let total = p.m + p.n;
    let nf = total as f64;
    let (pa, pb) = (m as f64 / nf, (total - m) as f64 / nf);
    let rare = pa.min(pb);
    let sd = math::sqrt(pa * pb * nf);
    let bound = dmn as f64 / nf;
    // One-sided, a count that has passed the bound falls below −4·sd with a probability under
    // 1e-13.
    let (bottom, gap) = if two_sided {
        (-bound, 2.0 * bound)
    } else {
        (-4.0 * sd, f64::INFINITY)
    };
    // The kernel is cut at 6 standard deviations around the drift of a path that goes to the
    // bound, in the normal scale.
    let reach = 6.0 + 2.0 * bound / sd;
    let least = (LEAST_COUNT / (rare * nf)).min(LARGE_SHARE);
    let (steps, panels, merged) = plan(p, least, (bound - bottom) / sd, reach);
    // The path at the last end, inside the bounds so far: (x, weight·density).
    let mut inside = alloc::vec![(0.0, 1.0 / binomial(nf, 0.0, pa, pb))];
    let (mut sf, mut from) = (0.0, 0);
    for (t, continuous) in steps {
        let c = (t - from) as f64;
        let v = pa * pb * c;
        let shift = run_shift(p, from, t, m, dmn);
        let hits = |x: f64, y: f64| {
            // More A values than the run holds, or fewer than none: its mass is 0. For any other
            // step s > 2/3.
            if y - x <= -c * pa || y - x >= c * pb {
                return 0.0;
            }
            // a − b = y − x.
            let s = 1.0 + (pb - pa) * (y - x) / (3.0 * v);
            let top = bound + shift;
            (s * bridge_hits(top - x, top - y, v * s, gap + 2.0 * shift)).min(1.0)
        };
        if t == total {
            if continuous {
                for &(x, u) in &inside {
                    sf += u * binomial(c, -x, pa, pb) * hits(x, 0.0);
                }
            }
            break;
        }
        let (lo, hi) = match (continuous, two_sided) {
            (true, _) => (bottom, bound),
            (false, true) => (
                -half_count(t, total - m, total, dmn),
                half_count(t, m, total, dmn),
            ),
            (false, false) => (bottom, half_count(t, m, total, dmn)),
        };
        // At a large group hi − lo is the number of counts within the bounds: none here.
        if hi - lo < 0.5 {
            return (1.0, merged);
        }
        let far = farthest(reach, v);
        let half = (hi - lo) / (2 * panels) as f64;
        let mut next = Vec::with_capacity(8 * panels);
        // Adds the mass of panel k that leaves the bounds at this step; true if it counts.
        let mut panel = |k: i64| {
            let outside = k < 0 || k >= panels as i64;
            let mid = lo + (2 * k + 1) as f64 * half;
            let mut left = 0.0;
            for (node, weight) in GL8 {
                let y = mid + half * node;
                let (mut kept, mut hit) = (0.0, 0.0);
                let first = inside.partition_point(|g| g.0 < y - far);
                for &(x, u) in inside[first..].iter().take_while(|g| g.0 <= y + far) {
                    let mass = u * binomial(c, y - x, pa, pb);
                    let q = match (outside, continuous) {
                        (true, _) => 1.0,
                        (false, true) => hits(x, y),
                        (false, false) => 0.0,
                    };
                    hit += mass * q;
                    kept += mass * (1.0 - q);
                }
                left += weight * half * hit * binomial((total - t) as f64, -y, pa, pb);
                if !outside {
                    next.push((y, weight * half * kept));
                }
            }
            sf += left;
            left > 1e-9 * sf
        };
        for k in 0..panels as i64 {
            panel(k);
        }
        let mut k = panels as i64;
        while panel(k) {
            k += 1;
        }
        k = -1;
        while two_sided && panel(k) {
            k -= 1;
        }
        (inside, from) = (next, t);
    }
    debug_assert!(sf >= 0.0);
    (sf.min(1.0), merged)
}

#[cfg(test)]
mod tests {
    use super::super::two_sample::smirnov2_walk_sf;
    use super::*;

    /// Tie groups of the given shares; a share of 0 stands for an untied run
    /// over what the others leave.
    fn groups(m: u64, n: u64, shares: &[f64]) -> Pooled2 {
        let total = (m + n) as usize;
        let rest = 1.0 - shares.iter().sum::<f64>();
        let mut end = alloc::vec![false; total];
        let (mut at, mut t0) = (0.0, 0);
        for &share in shares {
            at += if share == 0.0 { rest } else { share };
            let t = math::round(at * total as f64) as usize;
            if share == 0.0 {
                end[t0..t].fill(true);
            }
            end[t - 1] = true;
            t0 = t;
        }
        Pooled2 {
            order: Vec::new(),
            in_a: Vec::new(),
            end,
            m,
            n,
        }
    }

    // Every statistic is at least 0.
    #[test]
    fn zero_statistic_is_one() {
        let p = groups(200_000, 200_000, &[0.1; 10]);
        for side in [Sidedness::TwoSided, Sidedness::Greater, Sidedness::Less] {
            assert_eq!(smirnov2_limit_sf(&p, 0, side).0, 1.0);
        }
    }

    // Against the exact p at sizes where that is still quick. The tolerance is
    // the accuracy of the form there: 3% over runs of small groups, else 1%
    // or better.
    #[test]
    fn close_to_the_exact_p() {
        let equal = |k: usize| alloc::vec![1.0 / k as f64; k];
        let mut checked = 0;
        for (name, shares, z_max, tol) in [
            ("5 levels", equal(5), 1.2, 0.002),
            ("100 levels", equal(100), 1.2, 0.002),
            ("1000 levels", equal(1000), 1.2, 0.005),
            ("4000 levels", equal(4000), 1.2, 0.03),
            (
                "one level with 90%",
                alloc::vec![0.025, 0.025, 0.9, 0.025, 0.025],
                0.8,
                0.01,
            ),
            (
                "rare levels",
                alloc::vec![0.3, 0.0005, 0.4, 0.003, 0.2965],
                1.2,
                0.005,
            ),
            ("half zeros", alloc::vec![0.5, 0.0], 1.2, 0.005),
            (
                "a level in the middle",
                alloc::vec![0.0, 0.3, 0.2],
                1.2,
                0.005,
            ),
        ] {
            let p = groups(20_000, 20_000, &shares);
            let scale = math::sqrt(20_000.0 * 20_000.0 * 40_000.0);
            for z in [0.4 * z_max, 0.7 * z_max, z_max] {
                // An attainable value: a multiple of 20 000.
                let dmn = (z * scale / 20_000.0) as u64 * 20_000;
                for side in [Sidedness::TwoSided, Sidedness::Greater, Sidedness::Less] {
                    let (got, want) = (
                        smirnov2_limit_sf(&p, dmn, side).0,
                        smirnov2_walk_sf(&p, dmn, side),
                    );
                    assert!(
                        (got - want).abs() <= tol * want,
                        "{name} {z} {side:?}: {got:e} vs {want:e}"
                    );
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 72);
    }

    // One dominant tie group and very unequal sizes, where the steps are far
    // from normal: 5 levels, untied values above the group, and on both sides
    // of it. At (300, 5000) `Less` the last case has steps that no count can
    // make. p between 7e-4 and 0.06.
    #[test]
    fn dominant_group_at_unequal_sizes() {
        let mut checked = 0;
        for (m, n, tol) in [(4000, 60_000, 0.02), (300, 5000, 0.1)] {
            for shares in [
                &[0.025, 0.025, 0.9, 0.025, 0.025][..],
                &[0.9, 0.0],
                &[0.0, 0.9, 0.05],
            ] {
                let p = groups(m, n, shares);
                let dmn = (0.7 * math::sqrt((m * n) as f64 * (m + n) as f64)) as u64;
                for side in [Sidedness::TwoSided, Sidedness::Greater, Sidedness::Less] {
                    let (got, want) = (
                        smirnov2_limit_sf(&p, dmn, side).0,
                        smirnov2_walk_sf(&p, dmn, side),
                    );
                    assert!(
                        (got - want).abs() <= tol * want,
                        "{m} {n} {shares:?} {side:?}: {got:e} vs {want:e}"
                    );
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 18);
    }
}
