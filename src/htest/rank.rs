//! Rank tests: pooled midranks, the Mann–Whitney U with its exact and normal
//! p-values, and the Brunner–Munzel statistic.
use crate::Sidedness;
use crate::dd::dd_div;
use crate::htest::ks::Pooled2;
use crate::htest::tails::normal_p;
use crate::math;
use crate::transform::{Ties, rank};
use alloc::vec::Vec;
use core::ops::{Add, Sub};

/// Midranks of `a` then `b` in the pooled sample, and the tie term
/// `Σ (t³ − t)` over the groups of equal values (`t` their size). A NaN in
/// either sample gives NaN ranks at it and a NaN tie term.
pub(super) fn pooled_ranks(a: &[f64], b: &[f64]) -> (Vec<f64>, f64) {
    let pooled: Vec<f64> = a.iter().chain(b).copied().collect();
    let ranks = rank(&pooled, Ties::Average).expect("a fitted sample has at least 2 values");
    if pooled.iter().any(|x| x.is_nan()) {
        return (ranks, f64::NAN);
    }
    // Equal values share one midrank, a multiple of ½.
    let mut sizes = alloc::vec![0u32; 2 * ranks.len() + 1];
    for r in &ranks {
        sizes[(2.0 * r) as usize] += 1;
    }
    let tie = sizes.into_iter().map(f64::from).map(|t| t * t * t - t);
    (ranks, tie.sum())
}

/// The Mann–Whitney statistic of A: its rank sum minus `nA(nA + 1)/2`, the
/// product in f64 because it can pass a 32-bit `usize` (wasm32).
pub(super) fn u_a(ranks: &[f64], na: usize) -> f64 {
    let fa = na as f64;
    ranks[..na].iter().sum::<f64>() - fa * (fa + 1.0) / 2.0
}

/// The Brunner–Munzel statistic of two samples.
pub(super) struct Bm {
    pub stat: f64,
    pub df: f64,
    pub p_hat: f64,
    pub se: f64,
}

/// Brunner–Munzel (2000) of the pooled sample `p`, which has no NaN.
/// `p_hat = P(A > B) + ½·P(A = B)`. The rank variances come from the placements
/// (pooled midrank minus midrank within the group): for a value of A the number
/// of B values below it plus half of those equal to it, and the same for B.
/// They are half-integers, so their sums are exact, and that over A is the
/// Mann–Whitney U. `place` is a buffer of length nA + nB. NaN `stat`, `df` and
/// `se` when both variances are 0 (separated, or every value tied).
pub(super) fn brunner_munzel(p: &Pooled2, place: &mut [f64]) -> Bm {
    let (fa, fb) = (p.m as f64, p.n as f64);
    let (xa, xb) = place.split_at_mut(p.m as usize);
    // Values of A and B up to this position, and before its tie group.
    let (mut i, mut j) = (0, 0);
    let (mut i0, mut j0) = (0, 0);
    for (&is_a, &end) in p.in_a.iter().zip(&p.end) {
        if is_a {
            i += 1;
        } else {
            j += 1;
        }
        if end {
            xa[i0..i].fill((j0 + j) as f64 / 2.0);
            xb[j0..j].fill((i0 + i) as f64 / 2.0);
            (i0, j0) = (i, j);
        }
    }
    let u = xa.iter().sum::<f64>();
    let (ma, mb) = (u / fa, xb.iter().sum::<f64>() / fb);
    let p_hat = ma / fb;
    if xa.iter().all(|&v| v == xa[0]) && xb.iter().all(|&v| v == xb[0]) {
        return Bm {
            stat: f64::NAN,
            df: f64::NAN,
            p_hat,
            se: f64::NAN,
        };
    }
    let var =
        |x: &[f64], m: f64| x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (x.len() - 1) as f64;
    let (sa, sb) = (var(xa, ma), var(xb, mb));
    let (va, vb) = (fa * sa, fb * sb);
    Bm {
        // nA·nB·(R̄_A − R̄_B)/N = U − nA·nB/2, exact in this form.
        stat: (u - fa * fb / 2.0) / math::sqrt(va + vb),
        df: (va + vb) * (va + vb) / (va * va / (fa - 1.0) + vb * vb / (fb - 1.0)),
        p_hat,
        se: math::sqrt(sa / (fa * fb * fb) + sb / (fa * fa * fb)),
    }
}

/// Largest `m·n·min(m, n)`, twice the longest `count_up_to`, at which the p-value
/// is exact: 50³, so every pair of samples up to 50 each, and 5 against 5000. The
/// error of the normal approximation is set by the smaller sample and hardly
/// falls as the larger one grows, so the bound is on cost, not on either size.
/// Within it `C(m + n, m)` is at most about 2¹¹⁰ and fits `i128`.
const EXACT_MAX_WORK: f64 = 125_000.0;

/// Exact `P(U ≤ u)` (or `P(U ≥ u)` when `upper`) of the Mann–Whitney U of
/// samples of sizes `m` and `n` under the null, without ties. Needs sizes
/// within `EXACT_MAX_WORK` so that every count fits `i128`. The distribution is
/// symmetric about `mn/2`, so only the shorter side is counted
/// (`count_up_to`); the total is `C(m + n, m)`.
pub(super) fn wilcox_tail(u: f64, m: usize, n: usize, upper: bool) -> f64 {
    let (lo, k, mn) = (m.min(n), m.max(n), (m * n) as i64);
    // P(U ≥ u) = P(U ≤ mn − u); u is an integer without ties.
    let to = if upper {
        mn as f64 - math::ceil(u)
    } else {
        math::floor(u)
    };
    let to = to.clamp(-1.0, mn as f64) as i64;
    let total = (1..=lo as i128).fold(1, |t, i| t * (k as i128 + i) / i);
    let count = |to: i64| match usize::try_from(to) {
        Err(_) => 0,
        Ok(to) if i64::try_from(total).is_ok() => count_up_to::<i64>(to, lo, k),
        Ok(to) => count_up_to::<i128>(to, lo, k),
    };
    let tail = if 2 * to < mn {
        count(to)
    } else {
        total - count(mn - 1 - to)
    };
    // Rounded once, so P(U ≤ u) and P(U > u) sum to 1 within an ulp: each count
    // as hi + lo in f64 (to 2^-106 relative), then a double-double quotient.
    let split = |v: i128| {
        let hi = v as f64;
        (hi, (v - hi as i128) as f64)
    };
    dd_div(split(tail), split(total)).0
}

/// The number of samples with U ≤ `top`, for sizes `lo ≤ k`, in an integer
/// type `T` that holds `C(lo + k, lo)`.
///
/// The counts of each value of U are the coefficients of the Gaussian binomial
/// `[lo + k choose lo]_q` (Harding 1984), built by multiplying `1 − q^{k+i}` and
/// dividing by `1 − q^i` for `i = 1..=lo`. A coefficient depends on lower
/// degrees only, so those above `top` are left out. Cost O(lo·top).
fn count_up_to<T>(top: usize, lo: usize, k: usize) -> i128
where
    T: Copy + From<i8> + Into<i128> + Add<Output = T> + Sub<Output = T>,
{
    let mut old = alloc::vec![T::from(0); top + 1];
    old[0] = T::from(1);
    let mut new = old.clone();
    for i in 1..=lo {
        // `[k + i choose i]_q` has degree i·k.
        let len = top.min(i * k) + 1;
        let (c, d) = (&old[..len], &mut new[..len]);
        let (a, b) = (i.min(len), (k + i).min(len));
        d[..a].copy_from_slice(&c[..a]);
        for j in a..b {
            d[j] = c[j] + d[j - i];
        }
        for j in b..len {
            d[j] = c[j] - c[j - (k + i)] + d[j - i];
        }
        core::mem::swap(&mut old, &mut new);
    }
    old.into_iter().map(T::into).sum()
}

/// p-value of the Mann–Whitney statistic `u` of A for `side`.
///
/// Exact (`wilcox_tail`) when nothing is tied and the sizes are within
/// `EXACT_MAX_WORK`.
/// Otherwise the normal approximation: `z = u − nA·nB/2`,
/// `σ² = nA·nB/12·((N + 1) − tie_term/(N(N − 1)))`, a continuity correction of
/// 0.5 (subtracted from z for `Greater`, added for `Less`, towards zero for
/// `TwoSided`), and each tail from its own `erfc`. NaN when every value is tied
/// (σ = 0) or `u` is NaN.
pub(super) fn rank_sum_p(u: f64, na: usize, nb: usize, tie_term: f64, side: Sidedness) -> f64 {
    if u.is_nan() || tie_term.is_nan() {
        return f64::NAN;
    }
    let (fa, fb) = (na as f64, nb as f64);
    if tie_term == 0.0 && fa * fb * fa.min(fb) <= EXACT_MAX_WORK {
        return match side {
            Sidedness::Less => wilcox_tail(u, na, nb, false),
            Sidedness::Greater => wilcox_tail(u, na, nb, true),
            // The shorter tail is the smaller one.
            Sidedness::TwoSided => (2.0 * wilcox_tail(u, na, nb, u > fa * fb / 2.0)).min(1.0),
        };
    }
    let n = fa + fb;
    // The same expression as the tie term of one group holding every value.
    if tie_term >= n * n * n - n {
        return f64::NAN;
    }
    let z = u - fa * fb / 2.0;
    let sigma = math::sqrt(fa * fb / 12.0 * ((n + 1.0) - tie_term / (n * (n - 1.0))));
    let c = match side {
        Sidedness::TwoSided if z > 0.0 => 0.5,
        Sidedness::TwoSided if z < 0.0 => -0.5,
        Sidedness::TwoSided => 0.0,
        Sidedness::Greater => 0.5,
        Sidedness::Less => -0.5,
    };
    let zs = (z - c) / sigma;
    normal_p(zs, side)
}

#[cfg(test)]
mod tests {
    use super::*;

    // The exact tail is the correctly rounded count ratio (Python Fraction);
    // dividing the two counts as f64 gives 0.10391873060832772.
    #[test]
    fn rank_sum_exact_tail_rounded_once() {
        let p = rank_sum_p(364.0, 30, 30, 0.0, Sidedness::Less);
        assert_eq!(p, 0.103_918_730_608_327_74);
    }

    // Sizes at the edge of `EXACT_MAX_WORK`, (25, 200) with the largest counts
    // (C(225, 25) ≈ 2^110), against the count ratio in Python integers. One step
    // past the edge (50, 51) the p is the normal one, 0.6% above the exact.
    #[test]
    fn rank_sum_exact_up_to_max_work() {
        for (m, n, u, want) in [
            (100, 5, 17.0, 6.503684741297195e-06),
            (5, 5000, 1197.0, 6.754412855883734e-06),
            (1250, 10, 2238.0, 0.00010074095335629862),
            (25, 200, 1425.0, 0.00017553054832376868),
            (30, 138, 1224.0, 0.0001834577184277724),
            (40, 78, 944.0, 0.0001923715443787457),
            (50, 50, 742.0, 0.00019188322643130977),
        ] {
            assert_eq!(rank_sum_p(u, m, n, 0.0, Sidedness::Less), want, "{m}x{n}");
        }
        let (u, side) = (985.0, Sidedness::TwoSided);
        let exact = 2.0 * wilcox_tail(u, 50, 51, false);
        let ratio = rank_sum_p(u, 50, 51, 0.0, side) / exact;
        assert!((1.004..1.008).contains(&ratio), "{exact} {ratio}");
    }

    // For every size up to 7, enumerate all placements of A among the pooled
    // positions and compare each tail with the share counted directly.
    #[test]
    fn wilcox_tail_matches_enumeration() {
        for m in 1..=7usize {
            for n in 1..=7usize {
                let mut counts = alloc::vec![0u64; m * n + 1];
                let mut total = 0u64;
                for mask in 0u32..(1 << (m + n)) {
                    if mask.count_ones() as usize != m {
                        continue;
                    }
                    // U of A = number of (a, b) pairs with a above b.
                    let (mut u, mut b_seen) = (0, 0);
                    for pos in 0..m + n {
                        if mask >> pos & 1 == 1 {
                            u += b_seen;
                        } else {
                            b_seen += 1;
                        }
                    }
                    counts[u] += 1;
                    total += 1;
                }
                for u in 0..=m * n {
                    let lower: u64 = counts[..=u].iter().sum();
                    let upper: u64 = counts[u..].iter().sum();
                    assert_eq!(
                        wilcox_tail(u as f64, m, n, false),
                        lower as f64 / total as f64
                    );
                    assert_eq!(
                        wilcox_tail(u as f64, m, n, true),
                        upper as f64 / total as f64
                    );
                }
            }
        }
    }
}
