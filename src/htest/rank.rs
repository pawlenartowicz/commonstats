//! Rank tests: pooled midranks, the Mann–Whitney U with its p-values, and the Brunner–Munzel statistic.
use crate::Sidedness;
use crate::dd::{Dd, dd_add, dd_div, dd_i128, dd_mul, exp_dd, ln_dd, two_prod};
use crate::htest::ks::Pooled2;
use crate::htest::mann_whitney_table::MANN_WHITNEY;
use crate::htest::rank_fourier::fourier_tail;
use crate::htest::rank_ties::tied_cdf;
use crate::htest::tails::side_p;
use crate::math;
use crate::transform::{Ties, rank};
use alloc::vec::Vec;
use core::f64::consts::{PI, TAU};
use core::iter::once;
use core::ops::{Add, Sub};

/// Midranks of `a` then `b` in the pooled sample, and the sizes of the groups of
/// equal values in ascending order of value. A NaN in either sample gives NaN
/// ranks at it and no sizes.
pub(super) fn pooled_ranks(a: &[f64], b: &[f64]) -> (Vec<f64>, Vec<u32>) {
    let pooled: Vec<f64> = a.iter().chain(b).copied().collect();
    let ranks = rank(&pooled, Ties::Average).expect("a fitted sample has at least 2 values");
    if pooled.iter().any(|x| x.is_nan()) {
        return (ranks, Vec::new());
    }
    let sizes = tie_sizes(&ranks);
    (ranks, sizes)
}

/// The sizes of the groups of equal values in ascending order of value, from
/// the midranks of a sample without NaN.
pub(super) fn tie_sizes(ranks: &[f64]) -> Vec<u32> {
    // Equal values share one midrank, a multiple of ½.
    let mut sizes = alloc::vec![0u32; 2 * ranks.len() + 1];
    for r in ranks {
        sizes[(2.0 * r) as usize] += 1;
    }
    sizes.retain(|&t| t > 0);
    sizes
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
/// Mann–Whitney U. `place` is a buffer of length nA + nB. When both variances
/// are 0, `df` and `se` are NaN, and `stat` is ±∞ (separated) or NaN (every value tied).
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
            // ±∞ when separated, 0/0 when every value is tied.
            stat: (xa[0] - fb / 2.0) / 0.0,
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

/// Exact `P(U ≤ u)` (or `P(U ≥ u)` when `upper`) of the Mann–Whitney U of
/// samples of sizes `m` and `n` under the null, without ties. The distribution
/// is symmetric about `mn/2`, so only the shorter side is computed.
///
/// Samples of 2 to 9 and up to 20 values read a stored p. Other small cases, and
/// any with up to `FEW` values in a sample, count samples in integers
/// (`count_few`, `count_up_to`) and are correctly rounded. The others read the
/// same probability off the generating function (`series_tail`, `product_tail`),
/// with a relative error of about 1e-15 where p is not extremely small.
/// Near the centre `fourier_tail` replaces the longer counts and `product_tail`:
/// its error is about 1e-16 absolute, so up to 7e-13 relative.
pub(super) fn wilcox_tail(u: f64, m: usize, n: usize, upper: bool) -> f64 {
    let (lo, k, mn) = (m.min(n), m.max(n), m as i64 * n as i64);
    // P(U ≥ u) = P(U ≤ mn − u); u is an integer without ties.
    let to = if upper {
        mn as f64 - math::ceil(u)
    } else {
        math::floor(u)
    };
    let to = to.clamp(-1.0, mn as f64) as i64;
    let short = to.min(mn - 1 - to);
    let side = |p: f64| if short == to { p } else { 1.0 - p };
    if short < 0 {
        return side(0.0);
    }
    if (2..=9).contains(&lo) && k <= 20 {
        // Row of `gen_stored_p.py`, which has every pair of these sizes.
        if let Some(p) = MANN_WHITNEY.cdf(19 * (lo - 2) + k - 2, to as usize, lo * k) {
            return p;
        }
    }
    let (fl, fk) = (lo as f64, k as f64);
    let sd = math::sqrt(fl * fk * (fl + fk + 1.0) / 12.0);
    let d = mn as f64 / 2.0 - short as f64;
    // P(U ≤ mn/2 − d) ≤ e^{−(d/sd)²/2}: below the f64 range.
    if d / sd > 38.7 {
        return side(0.0);
    }
    // Up to these `short` the smaller peaks that the contour sums leave out can
    // matter (see `product_tail`), or up to 6 values the counts stay below 2¹²⁶.
    let limit = match lo {
        0..=4 => i64::MAX,
        5 => 250_000_000,
        FEW => 15_000_000,
        7 | 8 => 20_000,
        _ => 1200.max(62_500 / lo as i64),
    };
    let long = short > limit;
    let half = dd_div(two_prod(fl * fk, fk + fl + 1.0), (24.0, 0.0));
    let series = long
        .then(|| series_tail(d, sd, half, lo, |i| fk + i))
        .flatten();
    if let Some(p) = series.or_else(|| fourier_tail(d, sd, lo, k)) {
        return side(p);
    }
    if long {
        return side(product_tail(short as f64, d, sd, lo, k));
    }
    let total = (1..=lo as i128).try_fold(1i128, |t, i| Some(t.checked_mul(k as i128 + i)? / i));
    let count = match total {
        _ if lo <= FEW => count_few(short, lo, k as i64),
        Some(t) if i64::try_from(t).is_ok() => count_up_to::<i64>(short as usize, lo, k),
        _ => count_up_to::<i128>(short as usize, lo, k),
    };
    // Rounded once, so P(U ≤ u) and P(U > u) sum to 1 within an ulp: each count
    // as hi + lo in f64 (to 2^-106 relative), then a double-double quotient.
    match total {
        Some(t) => {
            let part = if short == to { count } else { t - count };
            dd_div(dd_i128(part), dd_i128(t)).0
        }
        // `C(k + lo, lo)` is past i128: divide by it factor by factor.
        None => side(
            (1..=lo)
                .fold(dd_i128(count), |p, i| {
                    dd_div(dd_mul(p, (i as f64, 0.0)), (fk + i as f64, 0.0))
                })
                .0,
        ),
    }
}

/// Largest smaller sample of `count_few`.
const FEW: usize = 6;

/// `count_up_to` for `lo ≤ FEW`, in a time that does not grow with `top` or `k`.
///
/// Without the bound `k` on the parts, the number `F(v)` of samples with U ≤ `v`
/// is the coefficient of `q^v` in `1/((1 − q)·Π_{i=1..lo} (1 − q^i))`: on each
/// residue of `v` modulo 60, a multiple of every `i ≤ FEW`, a polynomial of degree
/// `lo`. Newton's forward differences at its first `lo + 1` values give all the
/// others. The factors `1 − q^{k+i}` then add and subtract shifted `F`.
fn count_few(top: i64, lo: usize, k: i64) -> i128 {
    const PERIOD: usize = 60;
    let mut f = [0i64; PERIOD * (FEW + 1)];
    f[0] = 1;
    for i in once(1).chain(1..=lo) {
        for v in i..f.len() {
            f[v] += f[v - i];
        }
    }
    let unbounded = |v: i64| {
        let (x, r) = (v / PERIOD as i64, (v % PERIOD as i64) as usize);
        let mut d: [i64; FEW + 1] = core::array::from_fn(|j| f[r + PERIOD * j]);
        // `binom` is C(x, j).
        let (mut sum, mut binom) = (0, 1);
        for j in 0..=lo {
            sum += d[0] as i128 * binom;
            for l in 0..lo - j {
                d[l] = d[l + 1] - d[l];
            }
            binom = binom * (x as i128 - j as i128) / (j as i128 + 1);
        }
        sum
    };
    // One term for each set of factors that gives its power of q.
    (0..1u32 << lo)
        .map(|set| {
            let shift = (1..=lo as i64).filter(|i| set >> (i - 1) & 1 == 1);
            match top - shift.map(|i| k + i).sum::<i64>() {
                v if v < 0 => 0,
                v if set.count_ones() % 2 == 0 => unbounded(v),
                v => -unbounded(v),
            }
        })
        .sum()
}

/// `s` of the circle `|z| = e^{−s}` for a tail that ends `d` below the centre:
/// the saddle point of the normal limit. The pole factor 1/(1 − z) counts twice,
/// as farther from the pole fewer points do.
pub(super) fn radius(d: f64, sd: f64) -> f64 {
    let x = d / sd;
    (x + math::sqrt(x * x + 8.0)) / (2.0 * sd)
}

/// `P(U ≤ u)` for `u = lo·k/2 − d`, `d > 0`, from the generating function
/// `G(z) = E[z^U] = Π_{i=1..lo} (i/(k + i))·(1 − z^{k+i})/(1 − z^i)`.
///
/// `P(U ≤ u)` is the coefficient of `z^u` in `G(z)/(1 − z)`, so the mean of
/// `G(z)·z^{−u}/(1 − z)` over `n` equally spaced points of a circle of radius
/// `e^{−s} < 1` is `Σ_{h≥0} P(U ≤ u + h·n)·e^{−s·h·n}`, and `n` is set so that the
/// terms from `h = 1` on are below rounding. The circle passes near the saddle
/// point, where nothing cancels in the mean and the points vanish soon away from
/// the real axis: some 30 of them count.
///
/// `G` has smaller peaks at the other roots of unity, which the sum stops short
/// of. The largest, at −1, is below rounding past the limits of `wilcox_tail`:
/// against the main one it is about `Π_{odd i ≤ lo} (i·s/2)·s/2` with
/// `s ≈ (lo + 1)/u` for a small `lo`. Cost O(lo) a point, no buffer.
fn product_tail(u: f64, d: f64, sd: f64, lo: usize, k: usize) -> f64 {
    const BLOCK: usize = 16;
    let sizes = || (1..=lo).map(|i| (i as f64, k as f64 + i as f64));
    // The saddle point by Newton's method.
    let mut s = radius(d, sd);
    let mut var = 0.0;
    for _ in 0..50 {
        // First and second derivative of ln(1 − e^{−j·s}), the second negated.
        let slopes = |j: f64| {
            let a = -math::expm1(-j * s);
            (j * (1.0 - a) / a, j * j * (1.0 - a) / (a * a))
        };
        let (m, v) = slopes(1.0);
        let mut mean = 2.0 * m;
        var = 2.0 * v;
        for (i, j) in sizes() {
            let ((mi, vi), (mj, vj)) = (slopes(i), slopes(j));
            mean += mi - mj;
            var += vi - vj;
        }
        let step = (mean - u) / var;
        s = (s + step).max(s / 4.0);
        if math::fabs(step) <= 0.01 * s {
            break;
        }
    }
    let one_minus = |j: f64| -math::expm1(-j * s);
    // ln(G(e^{−s})·e^{s·u}).
    let ln_g = sizes().fold(two_prod(s, u), |t, (i, j)| {
        let q = dd_div(two_prod(i, one_minus(j)), two_prod(j, one_minus(i)));
        dd_add(t, ln_dd(q))
    });
    let ln_p = ln_g.0 - math::log(one_minus(1.0) * math::sqrt(TAU * var));
    let n = math::ceil((40.0 - ln_p) / s);

    // At z = e^{−s + iθ}, (1 − z^j)/(1 − e^{−j·s}) is e^{ijθ/2} times
    // cos(jθ/2) − i·coth(j·s/2)·sin(jθ/2). Those phases cancel most of z^{−u}:
    // e^{iθ(d − ½)} is left. Far out 1 − z^{k+i} is 1 to rounding and has no
    // phase to cancel.
    let half = PI / n;
    let coth = |j: f64| 2.0 / one_minus(j) - 1.0;
    let far_out = k as f64 * s > 40.0;
    let phase = if far_out {
        -(lo as f64 * (lo as f64 + 1.0) / 2.0 + 2.0 * u + 1.0)
    } else {
        2.0 * d - 1.0
    };
    // Double-double, as the points can be many for a small `lo`.
    let mut sum = (1.0, 0.0);
    let mut first = 1.0;
    while first <= n / 2.0 {
        // cos(wh) − i·c·sin(wh) at the points h = first, first + 1, …
        let points = |(w, c): (f64, f64)| {
            let (mut sin, mut cos) = libm::sincos(w * first);
            let (ds, dc) = libm::sincos(w);
            core::array::from_fn::<_, BLOCK, _>(|_| {
                let v = (cos, -c * sin);
                (sin, cos) = (sin * dc + cos * ds, cos * dc - sin * ds);
                v
            })
        };
        let mut t = points((half * phase, -1.0));
        let unit = (0.0, 0.0);
        let pole = once((unit, (half, coth(1.0))));
        let factors = sizes().map(|(i, j)| {
            let num = if far_out { unit } else { (half * j, coth(j)) };
            (num, (half * i, coth(i)))
        });
        for (num, den) in pole.chain(factors) {
            let (num, den) = (points(num), points(den));
            for ((t, a), b) in t.iter_mut().zip(num).zip(den) {
                let (re, im) = (t.0 * a.0 - t.1 * a.1, t.0 * a.1 + t.1 * a.0);
                let q = 1.0 / (b.0 * b.0 + b.1 * b.1);
                *t = ((re * b.0 + im * b.1) * q, (im * b.0 - re * b.1) * q);
            }
        }
        let mut largest = 0.0f64;
        for (h, (re, im)) in t.into_iter().enumerate() {
            // Points h and n − h are conjugate; the one at n/2 is its own.
            let at = first + h as f64;
            if at <= n / 2.0 {
                sum = dd_add(sum, (if at == n / 2.0 { re } else { 2.0 * re }, 0.0));
                largest = largest.max(math::fabs(re) + math::fabs(im));
            }
        }
        if largest < 1e-18 {
            break;
        }
        first += BLOCK as f64;
    }
    exp_dd(ln_g) * sum.0 / (one_minus(1.0) * n)
}

/// The mean of `product_tail` where the logarithm of the generating function
/// has a quickly converging power series, `None` elsewhere (a small `lo`, or far
/// out in the tail).
///
/// `ln E[e^{−ζ(U − lo·k/2)}] = Σ_{i=1..lo} (g((k + i)ζ/2) − g(iζ/2))` with
/// `g(y) = ln(sinh(y)/y) = Σ_{t≥1} (−1)^{t+1}·ζ_R(2t)/t·(y/π)^{2t}` (`ζ_R` is
/// Riemann's zeta function). With `N = k + lo` that is a power series in
/// `(Nζ/2π)²`, whose coefficients take one pass over the sizes, and a point of
/// the circle costs O(1). Cost O(lo).
///
/// `top(i)` stands for `k + i`: the function holds for any statistic with the
/// generating function `Π_{i=1..lo} (i/top(i))·(1 − z^{top(i)})/(1 − z^i)` and a
/// largest factor `top(lo)`. `half` is half its variance, `d` its distance below
/// the centre.
pub(super) fn series_tail(
    d: f64,
    sd: f64,
    half: Dd,
    lo: usize,
    top: impl Fn(f64) -> f64,
) -> Option<f64> {
    const TERMS: usize = 23;
    let (big, s) = (top(lo as f64), radius(d, sd));
    // `N|ζ|/2π` at the real point and at 8 standard deviations, where a point
    // weighs about e^{−32}. The terms left out are below 1e-18 at the first, and
    // with the weight of the point at the others. Past `near` = 0.3 the weights
    // fall off more slowly than those of the normal limit, which the radius and
    // the range of the sum rest on.
    let near = big / TAU * s;
    let far = big / TAU * math::sqrt(s * s + 64.0 / (sd * sd));
    if near > 0.3 || far > 0.8 {
        return None;
    }
    // At most TERMS, as the maximum is at most 0.4.
    let terms = math::ceil(-21.0 / math::log(near.max(far / 2.0))) as usize;
    let mut c = [0.0; TERMS];
    for i in 1..=lo {
        let (x, y) = (top(i as f64) / big, i as f64 / big);
        let (x2, y2) = (x * x, y * y);
        let (mut p, mut q) = (1.0, 1.0);
        for c in &mut c[..terms] {
            (p, q) = (p * x2, q * y2);
            *c += p - q;
        }
    }
    // ζ_R(2t) from (t + ½)·ζ_R(2t) = Σ_{j=1..t−1} ζ_R(2j)·ζ_R(2t − 2j).
    let mut zeta = [PI * PI / 6.0; TERMS];
    for t in 2..=terms {
        let sum: f64 = (1..t).map(|j| zeta[j - 1] * zeta[t - j - 1]).sum();
        zeta[t - 1] = sum / (t as f64 + 0.5);
    }
    let mut sign = 1.0;
    for (t, (c, zeta)) in c.iter_mut().zip(zeta).enumerate() {
        *c *= sign * zeta / (t + 1) as f64;
        sign = -sign;
    }
    // The terms from t = 2 on, at ζ = s + iy.
    let r2 = (big / TAU) * (big / TAU);
    let rest = |y: f64| {
        let (a, b) = (r2 * (s * s - y * y), r2 * 2.0 * s * y);
        let times = |(re, im): (f64, f64)| (re * a - im * b, re * b + im * a);
        let sum = c[1..terms].iter().rev().fold((0.0, 0.0), |sum, c| {
            let (re, im) = times(sum);
            (re + c, im)
        });
        times(times(sum))
    };
    // The term t = 1 is half·ζ² with half = sd²/2. It nearly cancels −ζ(d − ½),
    // so at ζ = s the two are added in double-double. (The ½ comes from
    // 1/(1 − e^{−ζ}) = e^{ζ/2}/(2·sinh(ζ/2)).)
    let slope = dd_add(dd_mul(half, (s, 0.0)), (0.5 - d, 0.0));
    let rest_s = rest(0.0).0;
    let peak = dd_add(dd_mul(slope, (s, 0.0)), (rest_s, 0.0));
    let slope = slope.0 + half.0 * s;
    let n = math::ceil((40.0 - peak.0 + math::log(3.0 * s * sd)) / s);
    let (sh, ch) = (math::sinh(s / 2.0), math::cosh(s / 2.0));
    let (mut sum, mut h) = (0.5 / sh, 1.0);
    // Past 10 standard deviations the points weigh less than e^{−40}.
    while h < (n / 2.0).min(10.0 * n / (TAU * sd)) {
        let y = TAU * h / n;
        let (re, im) = rest(y);
        let w = math::exp(re - rest_s - half.0 * y * y);
        let (sin, cos) = libm::sincos(im + y * slope);
        let (b, a) = libm::sincos(y / 2.0);
        let (a, b) = (sh * a, ch * b);
        // Twice the real part, for the conjugate point.
        sum += w * (cos * a + sin * b) / (a * a + b * b);
        h += 1.0;
    }
    Some(exp_dd(peak) * sum / n)
}

/// The number of samples with U ≤ `top`, for sizes `lo ≤ k`, in an integer
/// type `T` that holds the result.
///
/// The counts of each value of U are the coefficients of the Gaussian binomial
/// `[lo + k choose lo]_q` (Harding 1984), built by multiplying `1 − q^{k+i}` and
/// dividing by `1 − q^i` for `i = 1..=lo`. A coefficient depends on lower
/// degrees only, so those above `top` are left out. Cost O(min(lo, top)·top).
fn count_up_to<T>(top: usize, lo: usize, k: usize) -> i128
where
    T: Copy + From<i8> + Into<i128> + Add<Output = T> + Sub<Output = T>,
{
    let mut old = alloc::vec![T::from(0); top + 1];
    old[0] = T::from(1);
    let mut new = old.clone();
    // `1 − q^{k+i}` and `1 − q^i` do not touch the degrees below `i`.
    for i in 1..=lo.min(top) {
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

/// p-value of the Mann–Whitney statistic `u` of A for `side`, with `sizes` the
/// tie-group sizes of the pooled sample in ascending order of value; none means
/// no ties. `tied_cdf` with ties, `wilcox_tail` without. NaN when every value is
/// tied or `u` is NaN.
pub(super) fn rank_sum_p(u: f64, na: usize, nb: usize, sizes: &[u32], side: Sidedness) -> f64 {
    if u.is_nan() || sizes.len() == 1 {
        return f64::NAN;
    }
    let mn = na as f64 * nb as f64;
    let tied = sizes.iter().any(|&t| t > 1);
    let less = || {
        if tied {
            tied_cdf(u, na, sizes)
        } else {
            wilcox_tail(u, na, nb, false)
        }
    };
    let greater = || {
        if tied {
            // P(U_A ≥ u) is P(U_B ≤ nA·nB − u).
            tied_cdf(mn - u, nb, sizes)
        } else {
            wilcox_tail(u, na, nb, true)
        }
    };
    side_p(side, u > mn / 2.0, less, greater)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::htest::ks::pooled2;
    use crate::htest::perm::{Null, result};

    // The exact tail is the correctly rounded count ratio (Python Fraction);
    // dividing the two counts as f64 gives 0.060882718974494265.
    #[test]
    fn rank_sum_exact_tail_rounded_once() {
        let p = rank_sum_p(460.0, 20, 60, &[], Sidedness::Less);
        assert_eq!(p, 0.060_882_718_974_494_27);
    }

    // Counted cases, (25, 200) with the largest total (C(225, 25) ≈ 2^110),
    // against the count ratio in Python integers, correctly rounded; up to 6
    // values in a sample at any size.
    #[test]
    fn rank_sum_counts_rounded_once() {
        for (m, n, u, want) in [
            (100, 5, 17.0, 6.503684741297195e-06),
            (5, 5000, 1197.0, 6.754412855883734e-06),
            (1250, 10, 2238.0, 0.00010074095335629862),
            (25, 200, 1425.0, 0.00017553054832376868),
            (30, 138, 1224.0, 0.0001834577184277724),
            (40, 78, 944.0, 0.0001923715443787457),
            (50, 50, 742.0, 0.00019188322643130977),
            (5, 5100, 1197.0, 6.1180394388722845e-06),
            (2, 100_000, 70_000.0, 0.24500664995150012),
            (400_000, 3, 551_000.0, 0.4087391241270113),
            (6, 100_000, 170_000.0, 0.03254954399259785),
            // C(20070, 70) passes i128.
            (20_000, 70, 900.0, 2.5880966382196685e-171),
        ] {
            assert_eq!(rank_sum_p(u, m, n, &[], Sidedness::Less), want, "{m}x{n}");
        }
    }

    // The two contour sums against the count ratio in Python integers.
    #[test]
    fn rank_sum_contour_matches_counts() {
        for (m, n, u, want) in [
            (50, 51, 985.0, 0.02447743254345321),
            (7, 20_000, 45_000.0, 0.05133934714500056),
            (20, 400, 2400.0, 0.001070364496095055),
            (100, 100, 3700.0, 0.0007050375272030148),
            (200, 200, 11_000.0, 8.03559986938762e-16),
            (300, 300, 41_000.0, 0.02977757963937919),
            (1000, 60, 20_000.0, 5.34602050129432e-06),
        ] {
            let mn = (m * n) as f64;
            let less = rank_sum_p(u, m, n, &[], Sidedness::Less);
            assert!((less / want - 1.0).abs() < 1e-14, "{m}x{n} {less:e}");
            let greater = rank_sum_p(mn - u, m, n, &[], Sidedness::Greater);
            assert_eq!(greater, less, "{m}x{n}");
            let above = rank_sum_p(u + 1.0, m, n, &[], Sidedness::Greater);
            assert!((less + above - 1.0).abs() < 1e-15, "{m}x{n}");
        }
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
                    for (count, side) in [(lower, false), (upper, true)] {
                        let want = count as f64 / total as f64;
                        let off = (wilcox_tail(u as f64, m, n, side) - want).abs();
                        // One unit in the last place on the side read as 1 − p.
                        assert!(off <= if want > 0.5 { 1.2e-16 } else { 0.0 });
                    }
                }
            }
        }
    }

    /// All 252 ways to take 5 of 10 distinct values as A, the 5 largest first:
    /// one split gives +∞, one −∞, and none NaN.
    #[test]
    fn brunner_munzel_separated_over_all_splits() {
        let splits = (0..1u32 << 10).rev().filter(|m| m.count_ones() == 5);
        let stats: Vec<f64> = splits
            .map(|m| {
                let (a, b): (Vec<u32>, Vec<u32>) = (0..10).partition(|i| m >> i & 1 == 1);
                let f = |v: Vec<u32>| v.into_iter().map(f64::from).collect::<Vec<_>>();
                brunner_munzel(&pooled2(&f(a), &f(b)), &mut [0.0; 10]).stat
            })
            .collect();
        for (side, count) in [
            (Sidedness::Greater, 1.0),
            (Sidedness::Less, 252.0),
            (Sidedness::TwoSided, 2.0),
        ] {
            let stat = |d, null: &mut Null| null.push(stats[d as usize], 0.0, || None);
            let r = result(stats[0], None, None, side, 252, true, stat).unwrap();
            assert_eq!(r.p_value, count / 252.0, "{side:?}");
            assert_eq!(r.perm.unwrap().failed, 0);
        }
    }

    /// `P(U ≤ u)` from the counts.
    fn counted(u: usize, m: usize, n: usize) -> f64 {
        let ways = (1..=m as i128).fold(1, |t, i| t * (n as i128 + i) / i);
        count_up_to::<i128>(u, m, n) as f64 / ways as f64
    }

    #[test]
    fn stored_p_matches_counts() {
        let mut rows = 0;
        for m in 2..=9 {
            for n in m..=20 {
                for u in 0..m * n {
                    let p = wilcox_tail(u as f64, m, n, false);
                    let above = wilcox_tail(u as f64 + 1.0, n, m, true);
                    assert!((p / counted(u, m, n) - 1.0).abs() < 4e-16, "{m}x{n} {u}");
                    assert!((p + above - 1.0).abs() <= f64::EPSILON);
                    let stored = MANN_WHITNEY.cdf(19 * (m - 2) + n - 2, u, m * n);
                    assert_eq!(Some(p), stored);
                }
                rows += 1;
            }
        }
        assert_eq!(rows, 124);
    }

    /// Past the stored sizes, and across every change of method: p rises with u.
    #[test]
    fn p_rises_with_u() {
        for (m, n) in [
            (9, 20),
            (9, 21),
            (10, 20),
            (21, 37),
            (22, 36),
            (29, 29),
            (45, 60),
            (80, 80),
            (22, 900),
        ] {
            let mut last = 0.0;
            let step = (m * n / 2000).max(1);
            for u in (0..m * n).step_by(step) {
                let p = wilcox_tail(u as f64, m, n, false);
                assert!(p > last || last > 0.999, "{m}x{n} {u}: {last:e} {p:e}");
                last = p;
            }
        }
    }

    /// The Fourier sum against the counts and, for large samples, `product_tail`:
    /// its error is one of the difference from ½.
    #[test]
    fn fourier_tail_matches_other_methods() {
        let mut checks = 0;
        for (m, n) in [
            (22, 36),
            (23, 45),
            (28, 30),
            (29, 29),
            (30, 43),
            (38, 45),
            (56, 57),
            (60, 70),
            (22, 900),
            (22, 100_000),
            (40, 5000),
            (300, 20_000),
        ] {
            let (fm, fk) = (m as f64, n as f64);
            let (centre, sd) = (fm * fk / 2.0, math::sqrt(fm * fk * (fm + fk + 1.0) / 12.0));
            for i in 0..330 {
                let u = math::floor(centre - 0.5 - f64::from(i) * 0.01 * sd);
                let d = centre - u;
                let Some(p) = fourier_tail(d, sd, m, n) else {
                    continue;
                };
                let want = if m + n < 120 {
                    counted(u as usize, m, n)
                } else {
                    product_tail(u, d, sd, m, n)
                };
                let off = (p - want).abs();
                assert!(
                    off < 5e-15 && off < 1e-12 * want,
                    "{m}x{n} {u}: {p:e} {want:e}"
                );
                checks += 1;
            }
        }
        assert!(checks > 3500, "{checks}");
        for (d, m, n) in [(3.301, 30, 30), (1.0, 21, 80), (1.0, 28, 29)] {
            let sd = math::sqrt((m * n * (m + n + 1)) as f64 / 12.0);
            assert_eq!(fourier_tail(d * sd, sd, m, n), None);
        }
    }
}
