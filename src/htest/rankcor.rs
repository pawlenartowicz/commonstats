//! Rank correlation: Spearman's r_s and Kendall's S and τ_b of midranks, and
//! their null distributions, for [`Bivariate`](super::Bivariate).
//!
//! S is counted by Knight's method (1966, JASA 61:436). Without ties both nulls
//! are symmetric about 0, and exact here up to 20 and `KENDALL_EXACT_MAX`
//! pairs. Those with ties are in `rankcor_ties`.
use crate::Sidedness;
use crate::htest::rankcor_count::Score;
use crate::htest::rankcor_ties::grouped_p;
use crate::htest::spearman_fit_table::SPEARMAN_FIT;
use crate::htest::spearman_table::SPEARMAN;
use crate::htest::tails::{side_p, t_p};
use crate::math;
use crate::special::student;
use crate::transform::{Ties, rank};
use alloc::vec::Vec;
use core::ops::Range;

/// Most pairs with an exact Kendall p, for at most 2e6 instructions; f64 holds
/// the factorials up to 170!.
const KENDALL_EXACT_MAX: f64 = 100.0;

/// Midranks of `v`, NaN at a NaN; empty for an empty sample.
pub(crate) fn midranks(v: &[f64]) -> Vec<f64> {
    rank(v, Ties::Average).unwrap_or_default()
}

/// The pairs of equal values in a sample, `Σ t(t − 1)/2` over its groups of
/// `t` ties, from its midranks.
pub(super) fn tied_pairs(ranks: &[f64]) -> u64 {
    // Equal values share one midrank, a multiple of ½.
    let mut seen = alloc::vec![0u64; 2 * ranks.len() + 1];
    let earlier = |r: &f64| {
        let c = &mut seen[(2.0 * r) as usize];
        *c += 1;
        *c - 1
    };
    ranks.iter().map(earlier).sum()
}

/// [`tied_pairs`] of a sorted slice.
fn tied_pairs_sorted(v: &[f64]) -> u64 {
    let (mut run, mut sum) = (0, 0);
    for w in v.windows(2) {
        run = if w[0] == w[1] { run + 1 } else { 0 };
        sum += run;
    }
    sum
}

/// Sorts `v` and returns its inversions, the pairs `i < k` with `v[i] > v[k]`:
/// insertion sort in blocks of 8, then merges. `buf` is at least as long as `v`.
fn sort_inversions(v: &mut [f64], buf: &mut [f64]) -> u64 {
    const BLOCK: usize = 8;
    let buf = &mut buf[..v.len()];
    let mut inv = 0;
    for b in v.chunks_mut(BLOCK) {
        for i in 1..b.len() {
            let x = b[i];
            let mut k = i;
            while k > 0 && b[k - 1] > x {
                b[k] = b[k - 1];
                k -= 1;
            }
            b[k] = x;
            inv += (i - k) as u64;
        }
    }
    let mut width = BLOCK;
    while width < v.len() {
        for (src, dst) in v.chunks(2 * width).zip(buf.chunks_mut(2 * width)) {
            let (l, r) = src.split_at(width.min(src.len()));
            let (mut i, mut j) = (0, 0);
            for slot in dst {
                if j == r.len() || (i < l.len() && l[i] <= r[j]) {
                    *slot = l[i];
                    i += 1;
                } else {
                    *slot = r[j];
                    j += 1;
                    inv += (l.len() - i) as u64;
                }
            }
        }
        v.copy_from_slice(buf);
        width *= 2;
    }
    inv
}

/// Counts S for the midranks `a` against the midranks `b` in any order.
pub(super) struct Pairing<'a> {
    b: &'a [f64],
    /// The positions of `a` in ascending order.
    order: Vec<usize>,
    /// The runs of `order` where `a` is tied.
    groups: Vec<Range<usize>>,
    /// The pairs tied in neither sample, less those tied in both: no order of
    /// `b` changes it.
    fixed: i64,
    nan: bool,
    v: Vec<f64>,
    buf: Vec<f64>,
}

impl<'a> Pairing<'a> {
    pub(super) fn new(a: &[f64], b: &'a [f64]) -> Self {
        let n = a.len();
        // Counting sort on 2·midrank, a whole number in 2..=2n.
        let mut at = alloc::vec![0usize; 2 * n + 2];
        for r in a {
            at[(2.0 * r) as usize + 1] += 1;
        }
        let mut groups = Vec::new();
        let mut end = 0;
        for slot in &mut at {
            let start = end;
            end += *slot;
            if *slot > 1 {
                groups.push(start..end);
            }
            *slot = end;
        }
        let mut order = alloc::vec![0; n];
        for (i, r) in a.iter().enumerate() {
            let slot = &mut at[(2.0 * r) as usize];
            order[*slot] = i;
            *slot += 1;
        }
        Pairing {
            b,
            order,
            groups,
            fixed: all_pairs(n) as i64 - tied_pairs(a) as i64 - tied_pairs(b) as i64,
            nan: a.iter().chain(b).any(|r| r.is_nan()),
            v: alloc::vec![0.0; n],
            buf: alloc::vec![0.0; n],
        }
    }

    /// S of the pairs `(a[i], b[at(i)])`; NaN with a NaN in either sample.
    pub(super) fn s(&mut self, at: impl Fn(usize) -> usize) -> f64 {
        if self.nan {
            return f64::NAN;
        }
        for (v, &i) in self.v.iter_mut().zip(&self.order) {
            *v = self.b[at(i)];
        }
        // Sorted within the ties of `a`, whose pairs are then no inversions.
        let mut joint = 0;
        for g in &self.groups {
            let g = &mut self.v[g.clone()];
            sort_inversions(g, &mut self.buf);
            joint += tied_pairs_sorted(g);
        }
        let discordant = sort_inversions(&mut self.v, &mut self.buf) as i64;
        let concordant = self.fixed + joint as i64 - discordant;
        (concordant - discordant) as f64
    }
}

/// `n(n − 1)/2`, in u64 because it passes a 32-bit `usize` (wasm32).
fn all_pairs(n: usize) -> u64 {
    let n = n as u64;
    n * n.saturating_sub(1) / 2
}

/// Kendall's S of two ranked samples and what its τ_b and variance need.
#[derive(Debug, Clone)]
pub(crate) struct Kendall {
    /// Concordant minus discordant pairs.
    pub s: f64,
    /// The pairs not tied in `a`, and in `b`.
    free: [f64; 2],
}

impl Kendall {
    /// From the midranks of the two samples, of one length.
    pub(crate) fn new(a: &[f64], b: &[f64]) -> Self {
        let free = |r| (all_pairs(a.len()) - tied_pairs(r)) as f64;
        Kendall {
            s: Pairing::new(a, b).s(|i| i),
            free: [free(a), free(b)],
        }
    }

    /// τ_b; NaN for a constant sample. One root of the product, so a perfect
    /// order gives ±1 exactly.
    pub(crate) fn tau(&self) -> f64 {
        self.s / math::sqrt(self.free[0] * self.free[1])
    }

    /// p-value of S for `side`, from the midranks: exact without ties up to
    /// `KENDALL_EXACT_MAX` pairs, else [`grouped_p`]. NaN for a constant sample.
    pub(super) fn p(&self, a: &[f64], b: &[f64], side: Sidedness) -> f64 {
        let n = a.len();
        if n as f64 <= KENDALL_EXACT_MAX && self.free == [all_pairs(n) as f64; 2] {
            return kendall_exact_p(self.s, n, side);
        }
        grouped_p(self.s, a, b, Score::Kendall, side)
    }
}

/// p-value of `s` for `side`, each tail including `s`, under a null with mean 0
/// on a lattice of spacing `step`. For `d > 0`, `outer(d, true)` is `P(X ≥ d)`
/// and `outer(d, false)` is `P(X ≤ −d)`; the tail that holds the mean is 1
/// minus the other. `ends` are the largest X and the largest −X. NaN for a
/// NaN `s`.
pub(super) fn lattice_p(
    s: f64,
    step: f64,
    ends: [f64; 2],
    side: Sidedness,
    outer: impl Fn(f64, bool) -> f64,
) -> f64 {
    if s.is_nan() {
        return s;
    }
    let tail = |s: f64, up: bool| {
        if s > 0.0 {
            outer(s, up)
        } else if step - s > ends[usize::from(up)] {
            1.0
        } else {
            1.0 - outer(step - s, !up)
        }
    };
    side_p(side, s > 0.0, || tail(-s, false), || tail(s, true))
}

/// Exact p-value of Kendall's S of `n ≤ KENDALL_EXACT_MAX` untied pairs.
pub(super) fn kendall_exact_p(s: f64, n: usize, side: Sidedness) -> f64 {
    let max = all_pairs(n) as f64;
    lattice_p(s, 2.0, [max; 2], side, |s, _| {
        inversions_cdf(n, ((max - s) / 2.0) as usize)
    })
}

/// The share of the permutations of `n` values with at most `d` inversions.
///
/// The counts are the coefficients of `Π_{j=2..n} (1 + q + … + q^{j−1})`; each
/// factor is a sliding sum over the counts before it. The counts of `j`
/// values rise up to `j(j − 1)/4` inversions and fall after it. For `j < n`
/// `d` can run past that peak; there the differences are negative and the
/// entries keep an absolute error of the order of ε times the peak. Measured
/// error of the result: at most 2.5e-15 relative for `n ≤ 100`. Cost O(n·d).
fn inversions_cdf(n: usize, d: usize) -> f64 {
    let mut new = alloc::vec![0.0; d + 1];
    new[0] = 1.0;
    let mut old = new.clone();
    let mut total = 1.0;
    for j in 2..=n {
        core::mem::swap(&mut new, &mut old);
        let mut window = 0.0;
        let (head, rest) = new.split_at_mut(j.min(d + 1));
        for (c, o) in head.iter_mut().zip(&old) {
            window += o;
            *c = window;
        }
        for (c, (o, out)) in rest.iter_mut().zip(old[head.len()..].iter().zip(&old)) {
            window += o - out;
            *c = window;
        }
        total *= j as f64;
    }
    new.iter().sum::<f64>() / total
}

/// p-value of Spearman's r_s of `n` untied pairs. `s = Σ(Rᵢ − R̄)(Qᵢ − Q̄)` is
/// the cross term of the ranks, r_s = s/M with M = (n³ − n)/12; it moves in
/// steps of 1. Stored up to 20 pairs, else `spearman_upper`, but not below
/// `1/n!`, the tail of the one perfect order: far out the approximation falls
/// below it.
pub(super) fn spearman_p(s: f64, n: f64, side: Sidedness) -> f64 {
    let max = n * (n * n - 1.0) / 12.0;
    lattice_p(s, 1.0, [max; 2], side, |s, _| {
        let short = math::round(max - s) as usize;
        let stored = SPEARMAN.cdf(n as usize, short, (2.0 * max) as usize);
        stored.unwrap_or_else(|| {
            // 1/n!, which is 0 from n = 178 on.
            let (mut floor, mut k) = (1.0, 2.0);
            while k <= n && floor > 0.0 {
                floor /= k;
                k += 1.0;
            }
            spearman_upper(s, n, max).max(floor)
        })
    })
}

/// Approximate `P(S ≥ s)`, `s > 0`, for the `s` and M (`max`) of
/// [`spearman_p`].
///
/// Student's t with n − 2 df is the t of a symmetric beta density on (−1, 1)
/// that has the variance of r_s. Two further terms, in the orthogonal
/// polynomials of degree 4 and 6 of that density, give it the 4th and 6th
/// moments of r_s too:
///
/// ```text
/// P(r_s ≥ x) ≈ T·exp(c/T + g)
/// c = f(x)·x·(A·(x² − 3/(n+3)) + B·(x⁴ − 10x²/(n+7) + 15/((n+5)(n+7))))
/// f(x) = Γ((n−1)/2)/(√π·Γ((n−2)/2))·(1 − x²)^((n−2)/2)
/// g = n·y⁴·P₀(y) + y³·P₁(y) + y²·P₂(y)/n,  y = x²
/// ```
///
/// `T` is the t tail, `x` lies half a step below r_s, and `A` and `B` are the
/// moment differences over the norms of the polynomials, reduced to one
/// fraction each so that no two moments are subtracted. `1 − x²` is a product
/// of two sums without cancellation.
///
/// As an exponent the two moment terms keep the tail positive and right to
/// leading order at every n. `g` is fitted to exact and near-exact p
/// (`scripts/gen_spearman_fit.py`); for n ≥ 21 it changes p by less than 10%
/// above p = 1e-4.
fn spearman_upper(s: f64, n: f64, max: f64) -> f64 {
    let df = n - 2.0;
    let x = (s - 0.5) / max;
    let u = (((max - s).max(0.0) + 0.5) / max) * ((max + s - 0.5) / max);
    let nn = n * n * (n - 1.0) * (n - 1.0);
    let n5 = n + 5.0;
    let a = 3.0 * (n - 3.0) * (n + 3.0) * (n + 3.0) * n5 / (50.0 * nn);
    let poly = [-404.0, 648.0, 3377.0, -2017.0, -8799.0, -1755.0, 3150.0];
    let poly = poly.iter().fold(40.0, |p, c| p * n + c);
    let b = 2.0 * n5 * n5 * (n + 7.0) * (n + 9.0) * poly
        / (1225.0 * nn * nn * (n + 1.0) * (n + 1.0) * (n + 2.0));
    let x2 = x * x;
    let p4 = x2 - 3.0 / (n + 3.0);
    let p6 = x2 * (x2 - 10.0 / (n + 7.0)) + 15.0 / (n5 * (n + 7.0));
    let per_x = math::sqrt(df / u);
    let tail = t_p(x * per_x, df, Sidedness::Greater);
    if tail < f64::MIN_POSITIVE {
        return tail;
    }
    // The density of r_s at x, from that of t.
    let f = per_x * student::density_far(df, student::density_at_0(df), x * per_x);
    let [g0, g1, g2] = SPEARMAN_FIT.map(|c| c.iter().rev().fold(0.0, |s, c| s * x2 + c));
    let g = x2 * x2 * (n * x2 * x2 * g0 + x2 * g1 + g2 / n);
    tail * math::exp(f * x * (a * p4 + b * p6) / tail + g)
}
