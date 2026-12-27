//! Exact null distributions of Spearman's and Kendall's statistic given the
//! ties of both samples, by one count of the arrangements.
//!
//! The tie groups of one sample, `a`, take their values in ascending order from
//! the groups of the other, `b`. A state is how many values of each group of
//! `b` are used. For every state a table holds the number of ways to reach it,
//! by the distance below its best score. `a` is cut near the middle of the
//! values; each half has its own tables, and the halves are joined over the
//! states at the cut. Every term is positive, so nothing cancels.
//!
//! The recursion over tie groups is that of
//! Valz, P. D. (1990). Developments in rank correlation procedures for trend
//! detection in the analysis of water quality parameters. PhD thesis,
//! University of Western Ontario;
//! van de Wiel, M. A. and Di Bucchianico, A. (2001). Fast computation of the
//! exact null distribution of Spearman's rho and Page's L statistic for samples
//! with and without ties. J. Statist. Plann. Inference 92:133-145.
use crate::htest::rank_ties::{EXACT_MAX_CELLS, EXACT_MAX_WORK, Group, binomials, step};
use alloc::vec::Vec;

/// Most states of an exact count.
const MAX_STATES: f64 = 1e5;

/// Most arrangements of an exact count, 2^1000: every number formed on the way
/// is then finite.
const MAX_WAYS: f64 = f64::from_bits(0x7E70_0000_0000_0000);

/// Work of one move between two states beside its additions, in additions.
const MOVE_WORK: f64 = 10.0;

/// The statistic whose null distribution is meant.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Score {
    /// `Σ rᵢqᵢ`, r and q the doubled midranks less their mean: four times the
    /// cross term of the midranks.
    Spearman,
    /// Kendall's S.
    Kendall,
}

/// Score and size of a tie group. The scores are the doubled midranks less the
/// smallest one, over their common step.
type Scored = (i64, usize);

fn scored(groups: &[Group]) -> Vec<Scored> {
    let step = step(groups);
    let score = |&(r, t): &Group| (((r - groups[0].0) / step) as i64, t);
    groups.iter().map(score).collect()
}

/// `n!/Πt!` over the sizes t of `groups`, or some number above `MAX_WAYS`.
fn arrangements(groups: &[Group]) -> f64 {
    let (mut ways, mut placed) = (1.0, 0.0);
    for &(_, t) in groups {
        for j in 1..=t {
            placed += 1.0;
            ways = ways * placed / j as f64;
            if ways > MAX_WAYS {
                return ways;
            }
        }
    }
    ways
}

/// `(a, b)` with the sample that has fewer states second, and its states.
fn roles<'a>(a: &'a [Group], b: &'a [Group]) -> (&'a [Group], &'a [Group], f64) {
    let states = |g: &[Group]| g.iter().map(|g| g.1 as f64 + 1.0).product::<f64>();
    let (sa, sb) = (states(a), states(b));
    if sa < sb { (b, a, sa) } else { (a, b, sb) }
}

/// The states of `b`, numbered with the count of its first group moving fastest.
struct States {
    b: Vec<Scored>,
    score: Score,
    /// What one value of each group adds to the number of a state.
    place: Vec<usize>,
    /// For each state and group of `b`: its values in use, and those in use of
    /// the groups below it.
    used: Vec<(u32, u32)>,
    /// The states by the number of values in use.
    by_total: Vec<Vec<u32>>,
}

/// The least and the largest score of each state.
struct Ranges {
    low: Vec<i64>,
    high: Vec<i64>,
}

impl Ranges {
    /// Length of the table of state `v`, up to `most` below its best score.
    fn len(&self, v: usize, most: i64) -> usize {
        (self.high[v] - self.low[v]).min(most) as usize + 1
    }
}

/// The ways to reach each state, by the distance below its best score.
struct Tables {
    ranges: Ranges,
    most: i64,
    start: Vec<usize>,
    ways: Vec<f64>,
}

impl Tables {
    fn row(&self, v: usize) -> &[f64] {
        &self.ways[self.start[v]..][..self.ranges.len(v, self.most)]
    }
}

impl States {
    fn new(b: &[Group], score: Score) -> Self {
        let mut place = Vec::with_capacity(b.len());
        let (mut count, mut n) = (1, 0);
        for g in b {
            place.push(count);
            count *= g.1 + 1;
            n += g.1;
        }
        let mut used = Vec::with_capacity(count * b.len());
        let mut by_total = alloc::vec![Vec::new(); n + 1];
        let mut now = alloc::vec![0u32; b.len()];
        for v in 0..count {
            let mut below = 0;
            for &u in &now {
                used.push((u, below));
                below += u;
            }
            by_total[below as usize].push(v as u32);
            for (u, g) in now.iter_mut().zip(b) {
                if (*u as usize) < g.1 {
                    *u += 1;
                    break;
                }
                *u = 0;
            }
        }
        States {
            b: scored(b),
            score,
            place,
            used,
            by_total,
        }
    }

    fn used(&self, v: usize) -> &[(u32, u32)] {
        let groups = self.b.len();
        &self.used[v * groups..][..groups]
    }

    /// Calls `visit(to, from, ways, gain)` for every move that gives `k ≥ 1`
    /// values of one group of `b` to a group of `a`: the numbers of the two
    /// states, the ways to choose these values among those `to` has in use, and
    /// the score they add. A group of `a` takes from the groups of `b` in turn,
    /// and a move finds `from` as the groups of `b` before its own left it. Stops
    /// when `visit` returns false.
    fn moves(&self, a: &[Scored], mut visit: impl FnMut(usize, usize, f64, i64) -> bool) -> bool {
        let mut before = 0;
        for &(score_a, size) in a {
            for (j, &(score_b, _)) in self.b.iter().enumerate() {
                for total in (before + 1..=before + size).rev() {
                    for &to in &self.by_total[total] {
                        let to = to as usize;
                        let (used, below) = self.used(to)[j];
                        let (used, below) = (used as usize, below as usize);
                        // The groups of `b` above this one hold no value of this
                        // group of `a` yet, so the others hold all of them.
                        let least = (total - below).saturating_sub(before).max(1);
                        let most = used.min(total - before);
                        if least > most {
                            continue;
                        }
                        let mut ways = binomial(used, least);
                        for k in least..=most {
                            let gain = match self.score {
                                Score::Spearman => score_a * k as i64 * score_b,
                                // Earlier values below this group of `b`, less
                                // those above it.
                                Score::Kendall => {
                                    let sum = (2 * below + used + k + before) as i64;
                                    k as i64 * (sum - 2 * total as i64)
                                }
                            };
                            if !visit(to, to - k * self.place[j], ways, gain) {
                                return false;
                            }
                            ways = ways * (used - k) as f64 / (k + 1) as f64;
                        }
                    }
                }
            }
            before += size;
        }
        true
    }

    /// The ranges after the groups `a`, or `None` when `work` passes the limit.
    fn ranges(&self, a: &[Scored], work: &mut f64) -> Option<Ranges> {
        let count = self.used.len() / self.b.len();
        let mut low = alloc::vec![i64::MAX; count];
        let mut high = alloc::vec![i64::MIN; count];
        (low[0], high[0]) = (0, 0);
        let within = self.moves(a, |to, from, _, gain| {
            low[to] = low[to].min(low[from] + gain);
            high[to] = high[to].max(high[from] + gain);
            *work += MOVE_WORK;
            *work <= EXACT_MAX_WORK
        });
        within.then_some(Ranges { low, high })
    }

    fn tables(&self, a: &[Scored], most: i64) -> Tables {
        // No limit here: `count_fits` has applied it.
        let mut work = f64::NEG_INFINITY;
        let ranges = self
            .ranges(a, &mut work)
            .expect("the work stays below the limit");
        let values = a.iter().map(|g| g.1).sum::<usize>();
        let mut start = alloc::vec![0; ranges.low.len()];
        let mut cells = 0;
        // By the values in use, so every row lies after the rows it comes from.
        for &v in self.by_total[..=values].iter().flatten() {
            start[v as usize] = cells;
            cells += ranges.len(v as usize, most);
        }
        let mut ways = alloc::vec![0.0; cells];
        ways[0] = 1.0;
        self.moves(a, |to, from, factor, gain| {
            let shift = (ranges.high[to] - ranges.high[from] - gain) as usize;
            let (done, row) = ways.split_at_mut(start[to]);
            if let Some(row) = row[..ranges.len(to, most)].get_mut(shift..) {
                let from = &done[start[from]..][..ranges.len(from, most)];
                for (w, f) in row.iter_mut().zip(from) {
                    *w += factor * f;
                }
            }
            true
        });
        Tables {
            ranges,
            most,
            start,
            ways,
        }
    }
}

/// `C(n, k)`, by the shorter product.
fn binomial(n: usize, k: usize) -> f64 {
    binomials(n, k.min(n - k)).last().unwrap_or(1.0)
}

/// Where `a` is cut: the number of its groups in the lower half, and of their
/// values.
fn cut(a: &[Group]) -> (usize, usize) {
    let half = a.iter().map(|g| g.1).sum::<usize>() / 2;
    let (mut groups, mut values) = (1, a[0].1);
    while values + a[groups].1 <= half {
        values += a[groups].1;
        groups += 1;
    }
    (groups, values)
}

/// Whether the exact count is within its limits. They depend on the ties only,
/// not on the observed score: one data set has one method, so its p cannot rise
/// where the method changes.
pub(super) fn count_fits(a: &[Group], b: &[Group], score: Score) -> bool {
    let (a, b, count) = roles(a, b);
    if count > MAX_STATES || arrangements(a) > MAX_WAYS {
        return false;
    }
    let (groups, _) = cut(a);
    let states = States::new(b, score);
    let a = scored(a);
    let (mut work, mut cells) = (0.0, 0.0);
    [&a[..groups], &a[groups..]].into_iter().all(|half| {
        let Some(ranges) = states.ranges(half, &mut work) else {
            return false;
        };
        let len = |v: usize| (ranges.high[v] - ranges.low[v]) as f64 + 1.0;
        let values = half.iter().map(|g| g.1).sum::<usize>();
        let rows = states.by_total[..=values].iter().flatten();
        cells += rows.map(|&v| len(v as usize)).sum::<f64>();
        // The join reads the last rows of both halves.
        work += states.by_total[values]
            .iter()
            .map(|&v| 3.0 * len(v as usize))
            .sum::<f64>();
        cells <= EXACT_MAX_CELLS
            && states.moves(half, |_, from, _, _| {
                work += len(from);
                work <= EXACT_MAX_WORK
            })
    })
}

/// The share of the arrangements whose score is at most `short` below the best
/// one, for samples that [`count_fits`] accepts. The unit of `short` is 1 for
/// Kendall and the product of the two steps of the doubled midranks for Spearman.
pub(super) fn count_upper(a: &[Group], b: &[Group], score: Score, short: u64) -> f64 {
    let (a, b, _) = roles(a, b);
    let (groups, values) = cut(a);
    let states = States::new(b, score);
    let scores = scored(a);
    let short = short as i64;
    let lower = states.tables(&scores[..groups], short);
    let upper = states.tables(&scores[groups..], short);
    let full = states.used.len() / states.place.len() - 1;

    // For a state at the cut: the row of the values it leaves, the best score of
    // the two rows together, and the ways to choose the values of the state.
    let join = |v: usize| {
        let row = upper.row(full - v);
        let mut best = upper.ranges.high[full - v] + lower.ranges.high[v];
        let mut ways = 1.0;
        for (&(used, below), &(_, size)) in states.used(v).iter().zip(&states.b) {
            if score == Score::Kendall {
                // The pairs with one value in each half.
                let order = 2 * i64::from(below) + i64::from(used) - values as i64;
                best += (size as i64 - i64::from(used)) * order;
            }
            ways *= binomial(size, used as usize);
        }
        (row, best, ways)
    };
    let cuts = || states.by_total[values].iter().map(|&v| v as usize);
    let best = cuts().map(|v| join(v).1).max().unwrap_or(0);
    let (mut total, mut below) = (0.0, Vec::new());
    for v in cuts() {
        let (row, top, ways) = join(v);
        let left = short - (best - top);
        if left < 0 {
            continue;
        }
        let ends = lower.row(v).len() + row.len();
        let left = left.min(ends as i64) as usize;
        // below[d]: the ways of the upper half at most d below its best.
        below.clear();
        let mut sum = 0.0;
        below.extend(row.iter().take(left + 1).map(|w| {
            sum += w;
            sum
        }));
        let pairs = lower.row(v).iter().zip((0..=left).rev());
        let part = pairs.map(|(w, d)| w * below[d.min(below.len() - 1)]);
        total += ways * part.sum::<f64>();
    }
    total / arrangements(a)
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::htest::rank_ties::tie_groups;

    pub(crate) fn groups(sizes: &[u32]) -> Vec<Group> {
        tie_groups(sizes.iter())
    }

    /// The scores of all `n!` orders of `b` against `a`, from their definitions,
    /// Spearman's in the units of [`Score`]; ascending.
    pub(crate) fn all_scores(a: &[u32], b: &[u32], score: Score) -> Vec<i64> {
        let values = |sizes: &[u32]| -> Vec<i64> {
            let n = sizes.iter().sum::<u32>() as i64;
            let of = |g: Group| core::iter::repeat_n(g.0 as i64 - n - 1, g.1);
            groups(sizes).into_iter().flat_map(of).collect()
        };
        let (a, mut b) = (values(a), values(b));
        let n = a.len();
        let mut scores = Vec::new();
        // Heap's algorithm.
        let mut count = alloc::vec![0; n];
        let mut i = 0;
        loop {
            scores.push(match score {
                Score::Spearman => a.iter().zip(&b).map(|(x, y)| x * y).sum(),
                Score::Kendall => (0..n)
                    .flat_map(|i| (0..i).map(move |k| (i, k)))
                    .map(|(i, k)| (a[i] - a[k]).signum() * (b[i] - b[k]).signum())
                    .sum(),
            });
            while i < n && count[i] >= i {
                count[i] = 0;
                i += 1;
            }
            if i == n {
                break;
            }
            b.swap(if i % 2 == 0 { 0 } else { count[i] }, i);
            count[i] += 1;
            i = 0;
        }
        scores.sort_unstable();
        scores
    }

    /// The ways to write `n` as an ordered sum of two or more parts.
    pub(crate) fn patterns(n: u32) -> Vec<Vec<u32>> {
        (1u32..1 << (n - 1))
            .map(|cuts| {
                let mut sizes = alloc::vec![1];
                for i in 0..n - 1 {
                    if cuts >> i & 1 == 1 {
                        sizes.push(1);
                    } else {
                        *sizes.last_mut().unwrap() += 1;
                    }
                }
                sizes
            })
            .collect()
    }

    fn unit(a: &[Group], b: &[Group], score: Score) -> i64 {
        match score {
            Score::Spearman => (step(a) * step(b)) as i64,
            Score::Kendall => 1,
        }
    }

    #[test]
    fn count_matches_all_permutations() {
        for n in 3..=6 {
            for sa in &patterns(n) {
                for sb in &patterns(n) {
                    for score in [Score::Spearman, Score::Kendall] {
                        let (a, b) = (groups(sa), groups(sb));
                        assert!(count_fits(&a, &b, score));
                        let all = all_scores(sa, sb, score);
                        let best = all[all.len() - 1];
                        for (i, &s) in all.iter().enumerate() {
                            if i > 0 && all[i - 1] == s {
                                continue;
                            }
                            let short = (best - s) / unit(&a, &b, score);
                            let got = count_upper(&a, &b, score, short as u64);
                            let want = (all.len() - i) as f64 / all.len() as f64;
                            assert!((got / want - 1.0).abs() < 1e-15, "{sa:?} {sb:?} {s}");
                        }
                    }
                }
            }
        }
    }

    /// Integer counts in Python. The factors of the group of 1500 pass the f64
    /// range between the first and the last value a state can take.
    #[test]
    fn count_matches_hand_values() {
        for (a, b, score, short, want) in [
            (
                &[2, 2, 2, 2, 2, 2][..],
                &[2, 2, 2, 2, 2, 2][..],
                Score::Spearman,
                0,
                1.336112447223558e-7,
            ),
            (
                &[2, 2, 2, 2, 2, 2],
                &[2, 2, 2, 2, 2, 2],
                Score::Kendall,
                0,
                1.336112447223558e-7,
            ),
            (
                &[1500, 3, 3],
                &[1500, 3, 3],
                Score::Spearman,
                0,
                3.1166180905331004e-18,
            ),
            (
                &[1500, 3, 3],
                &[1500, 3, 3],
                Score::Kendall,
                0,
                3.1166180905331004e-18,
            ),
        ] {
            let (a, b) = (groups(a), groups(b));
            assert!(count_fits(&a, &b, score));
            let got = count_upper(&a, &b, score, short);
            assert!((got / want - 1.0).abs() < 1e-14, "{a:?} {b:?} {got:e}");
        }
    }

    #[test]
    fn count_fits_limits() {
        let fits = |a: &[u32], b: &[u32], s| count_fits(&groups(a), &groups(b), s);
        assert!(fits(&[1; 14], &[1; 14], Score::Spearman));
        for s in [Score::Spearman, Score::Kendall] {
            assert!(!fits(&[233, 233, 234], &[233, 233, 234], s));
            assert!(!fits(&[20_000; 5], &[20_000; 5], s));
            // More than 2^1000 arrangements, over few states.
            assert!(!fits(&[900, 600, 400], &[1, 1898, 1], s));
        }
    }
}
