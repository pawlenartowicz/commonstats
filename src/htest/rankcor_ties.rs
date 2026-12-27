//! p-values of Spearman's and Kendall's statistic given the ties of both
//! samples: the choice of the method, and the approximation used where the
//! exact count (`rankcor_count`) is out of reach.
//!
//! Neighbouring tie groups are joined to blocks. The table of the block counts
//! has a known probability, and given the table the mean and the variance of the
//! score are exact. The tail is the sum over the tables of their probability
//! times the tail of a Pearson type I curve. One large tie group makes the null
//! a mixture that no single curve follows; the tables carry that mixture.
//!
//! Moments of S: Valz, P. D., McLeod, A. I. and Thompson, M. E. (1995). Cumulant
//! generating function and tail probability approximations for Kendall's score
//! with tied rankings. Ann. Statist. 23:144-160.
use crate::Sidedness;
use crate::htest::rank::{rank_sum_p, tie_sizes, u_a};
use crate::htest::rank_ties::{Group, step, tie_groups};
use crate::htest::rankcor::lattice_p;
use crate::htest::rankcor_count::{Score, count_fits, count_upper};
use crate::htest::tails::normal_p;
use crate::math;
use crate::rng::hypergeometric::hyper_mode;
use crate::special::incomplete::{beta_reg_parts, pq_from_parts};
use crate::special::ln_gamma;
use crate::special::masses::hyper_inv_mass;
use alloc::vec::Vec;

/// Expected pairs outside the most common value of both samples, and outside the
/// two most common ones, from which one table is enough. Below the second, with
/// sizes such as 200, 1, 200, the score moves in jumps that no curve follows.
const ONE_TABLE_FROM: [f64; 2] = [40.0, 2.0];

/// Most tables. A tail costs one incomplete beta for each.
const MAX_TABLES: usize = 30_000;

/// Most blocks in one sample.
const MAX_BLOCKS: usize = 64;

/// Probability of a table below which it is left out.
const LEAST_TABLE: f64 = 1e-17;

/// Probability of a table below which the normal curve is enough.
const LEAST_CURVE: f64 = 1e-13;

/// `x(x − 1)…(x − k + 1)`.
fn falling(x: f64, k: u32) -> f64 {
    (0..k).map(|i| x - f64::from(i)).product()
}

/// `Σ t(t − 1)…(t − k + 1)` over the sizes t of the tie groups.
fn falling_sum(groups: &[Group], k: u32) -> f64 {
    groups.iter().map(|g| falling(g.1 as f64, k)).sum()
}

fn values(groups: &[Group]) -> f64 {
    groups.iter().map(|g| g.1 as f64).sum()
}

/// The doubled midranks of a sample of `n` less their mean, with the sizes.
fn centred(groups: &[Group], n: f64) -> impl Iterator<Item = (f64, f64)> {
    groups
        .iter()
        .map(move |&(r, t)| (r as f64 - n - 1.0, t as f64))
}

/// p-value of `s`, in the units of [`Score`], for `side`, from the midranks of
/// two samples. NaN for a NaN `s` and for a sample whose values are all equal.
///
/// A sample with two distinct values makes both statistics a rank sum of the
/// other one. Otherwise p is counted where [`count_fits`] allows it, and is
/// that of the [`Mixture`] elsewhere. All of this depends on the ties only.
pub(super) fn grouped_p(s: f64, a: &[f64], b: &[f64], score: Score, side: Sidedness) -> f64 {
    if s.is_nan() {
        return s;
    }
    let (sizes_a, sizes_b) = (tie_sizes(a), tie_sizes(b));
    if sizes_a.len() < 2 || sizes_b.len() < 2 {
        return f64::NAN;
    }
    for (levels, two, other, sizes) in [(a, &sizes_a, b, &sizes_b), (b, &sizes_b, a, &sizes_a)] {
        if two.len() == 2 {
            // The ranks beside the larger of the two values come first.
            let least = levels.iter().copied().fold(f64::INFINITY, f64::min);
            let of = |upper| {
                levels
                    .iter()
                    .zip(other)
                    .filter(move |(l, _)| (**l > least) == upper)
            };
            let ranks: Vec<f64> = of(true).chain(of(false)).map(|p| *p.1).collect();
            let (na, nb) = (two[1] as usize, two[0] as usize);
            return rank_sum_p(u_a(&ranks, na), na, nb, sizes, side);
        }
    }
    // One form for a pattern, its swap and its reversals, so that all of them
    // take the same way to p. A reversal changes the sign of the score.
    let form = |sizes: Vec<u32>| {
        let reversed: Vec<u32> = sizes.iter().rev().copied().collect();
        let flip = reversed < sizes;
        (if flip { reversed } else { sizes }, flip)
    };
    let ((a, flip_a), (b, flip_b)) = (form(sizes_a), form(sizes_b));
    let (a, b) = if (b.len(), &b) < (a.len(), &a) {
        (b, a)
    } else {
        (a, b)
    };
    let flip = flip_a != flip_b;
    let a = tie_groups(a.iter());
    // `b` for the upper tail and, negated, for the lower one.
    let b = [tie_groups(b.iter().rev()), tie_groups(b.iter())];
    let toward = |up: bool| &b[usize::from(up != flip)];
    let best = [false, true].map(|up| best(&a, toward(up), score));

    let step = lattice_step(&a, &b[1], score);
    let s = best[1] - math::round((best[1] - s) / step) * step;
    let ends = [best[1], best[0]];
    if b.iter().all(|b| count_fits(&a, b, score)) {
        let unit = if score == Score::Kendall { 1.0 } else { step };
        return lattice_p(s, step, ends, side, |d, up| {
            let short = math::round((best[usize::from(up)] - d) / unit);
            count_upper(&a, toward(up), score, short as u64)
        });
    }
    let mixture = Mixture::new(&a, &b[1], score);
    let ln_least = [false, true].map(|up| ln_least_p(&a, toward(up)));
    lattice_p(s, step, ends, side, |d, up| {
        let (best, ln_least) = (best[usize::from(up)], ln_least[usize::from(up)]);
        // The tables left out weigh less than 1e-15. Where the others sum to
        // less, p is held above the probability of the most extreme arrangement
        // to the power d/best: a rough floor that rises toward the centre.
        let far = math::exp(ln_least * d / best).min(1e-15);
        let tail = mixture.upper(d, up != flip);
        tail.max(far).max(math::exp(ln_least)).min(1.0)
    })
}

/// The spacing of the values of the score. S keeps the parity of the pairs tied
/// in neither sample when one sample has no ties.
fn lattice_step(a: &[Group], b: &[Group], score: Score) -> f64 {
    let untied = |g: &[Group]| g.iter().all(|g| g.1 == 1);
    match score {
        Score::Spearman => step(a) as f64 * step(b) as f64,
        Score::Kendall if untied(a) || untied(b) => 2.0,
        Score::Kendall => 1.0,
    }
}

/// The table of both samples in ascending order, the arrangement with the
/// largest score: `(group of a, group of b, count)` where the count is not 0.
fn ascending(a: &[Group], b: &[Group]) -> Vec<(usize, usize, usize)> {
    let mut cells = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    let (mut left_a, mut left_b) = (a[0].1, b[0].1);
    loop {
        let m = left_a.min(left_b);
        cells.push((i, j, m));
        left_a -= m;
        left_b -= m;
        if left_a == 0 {
            i += 1;
            left_a = a.get(i).map_or(0, |g| g.1);
        }
        if left_b == 0 {
            j += 1;
            left_b = b.get(j).map_or(0, |g| g.1);
        }
        if i == a.len() || j == b.len() {
            return cells;
        }
    }
}

/// The largest score.
fn best(a: &[Group], b: &[Group], score: Score) -> f64 {
    let n = values(a);
    // The values below group g: twice its midrank is 2·below + size + 1.
    let below = |g: Group| (g.0 - g.1 as u64 - 1) as f64 / 2.0;
    let gain = |(i, j, m): (usize, usize, usize)| {
        m as f64
            * match score {
                Score::Spearman => (a[i].0 as f64 - n - 1.0) * (b[j].0 as f64 - n - 1.0),
                Score::Kendall => below(a[i]).min(below(b[j])),
            }
    };
    ascending(a, b).into_iter().map(gain).sum()
}

/// ln of the probability of the arrangement with the largest score,
/// `Πu!·Πv!/(n!·Πm!)` over the group sizes u, v and the counts m of its table.
fn ln_least_p(a: &[Group], b: &[Group]) -> f64 {
    let ln_factorial = |t: usize| ln_gamma(t as f64 + 1.0);
    let groups = a.iter().chain(b).map(|g| ln_factorial(g.1)).sum::<f64>();
    let cells = ascending(a, b).into_iter().map(|c| ln_factorial(c.2));
    groups - cells.sum::<f64>() - ln_gamma(values(a) + 1.0)
}

/// The third and fourth moment of the null, whose mean is 0. Exact but for the
/// fourth moment of S, which leaves out terms that count when both samples have
/// one dominant value.
fn moments(a: &[Group], b: &[Group], score: Score) -> [f64; 2] {
    let n = values(a);
    match score {
        Score::Spearman => {
            let powers = |g: &[Group]| {
                centred(g, n).fold([0.0; 3], |[s2, s3, s4], (r, t)| {
                    let r2 = r * r;
                    [s2 + t * r2, s3 + t * r2 * r, s4 + t * r2 * r2]
                })
            };
            let ([a2, a3, a4], [b2, b3, b4]) = (powers(a), powers(b));
            let fourth = a4 * b4 / n
                + (4.0 * a4 * b4 + 3.0 * (a2 * a2 - a4) * (b2 * b2 - b4)) / falling(n, 2)
                + 6.0 * (2.0 * a4 - a2 * a2) * (2.0 * b4 - b2 * b2) / falling(n, 3)
                + 9.0 * (a2 * a2 - 2.0 * a4) * (b2 * b2 - 2.0 * b4) / falling(n, 4);
            [n * a3 * b3 / falling(n - 1.0, 2), fourth]
        }
        Score::Kendall => {
            let free = |g, k| falling(n, k) - falling_sum(g, k);
            let var = free(a, 3) * free(b, 3) / (9.0 * falling(n, 3))
                + free(a, 2) * free(b, 2) / (2.0 * falling(n, 2));
            // Σ over the groups i below h of tᵢ_(k)·tₕ − tᵢ·tₕ_(k).
            let skew = |g: &[Group], k| {
                let (mut sum, mut lower, mut lower_k) = (0.0, 0.0, 0.0);
                for g in g {
                    let (t, t_k) = (g.1 as f64, falling(g.1 as f64, k));
                    sum += lower_k * t - lower * t_k;
                    lower += t;
                    lower_k += t_k;
                }
                sum
            };
            let third = skew(a, 3) * skew(b, 3) / falling(n, 4)
                + 3.0 * skew(a, 2) * skew(b, 2) / falling(n, 3);
            // The fourth cumulant of S of m untied pairs.
            let untied = |m: f64| -m * (((6.0 * m + 15.0) * m + 10.0) * m * m - 31.0) / 225.0;
            let both = |k| falling_sum(a, k) * falling_sum(b, k) / falling(n, k);
            let ties = a.iter().chain(b).map(|g| untied(g.1 as f64)).sum::<f64>();
            let cross = 6.0 * both(5) + 75.0 * both(4) + 250.0 * both(3) + 225.0 * both(2);
            [third, untied(n) - ties - cross / 225.0 + 3.0 * var * var]
        }
    }
}

/// `P(Z ≥ z)` of the Pearson type I curve with mean 0, variance 1, the skewness
/// `g` and the excess kurtosis `k`: a beta distribution, moved and scaled. A
/// kurtosis outside the range of these curves is taken to its end.
fn pearson_upper(z: f64, g: f64, k: f64) -> f64 {
    let g2 = g * g;
    if g2 < 1e-18 && k > -1e-6 {
        return normal_p(z, Sidedness::Greater);
    }
    let k = k.max(g2 - 1.98).min(1.5 * g2 - 1e-7);
    let r = 6.0 * (k + 2.0 - g2) / (3.0 * g2 - 2.0 * k);
    let r2 = r + 2.0;
    let h = r2 * g / math::sqrt(r2 * r2 * g2 + 16.0 * (r + 1.0));
    // The shapes over their sum r.
    let (lower, upper) = (0.5 * (1.0 - h), 0.5 * (1.0 + h));
    let shift = z * math::sqrt(lower * upper / (r + 1.0));
    // The distances to the two ends, each by its own sum: 1 minus the other
    // would lose the digits of a small one.
    let (below, above) = (lower + shift, upper - shift);
    if above <= 0.0 {
        return 0.0;
    }
    if below <= 0.0 {
        return 1.0;
    }
    let (m, e, complement) = beta_reg_parts(upper * r, lower * r, above, below);
    pq_from_parts(m, e, complement).0
}

/// Neighbouring tie groups of one sample taken together.
#[derive(Clone)]
struct Block {
    /// The first of its groups and the one after its last.
    from: usize,
    to: usize,
    size: f64,
    /// Mean and sum of squares of the centred doubled midranks.
    mean: f64,
    squares: f64,
    /// The share of its pairs with two distinct values, and a third of the share
    /// of its triples whose values are not all equal.
    pairs: f64,
    triples: f64,
    /// Not to be split any further.
    done: bool,
}

impl Block {
    fn new(groups: &[Group], n: f64, from: usize, to: usize) -> Self {
        let own = &groups[from..to];
        let size = values(own);
        let mean = centred(own, n).map(|(r, t)| t * r).sum::<f64>() / size;
        let squares = centred(own, n)
            .map(|(r, t)| t * (r - mean) * (r - mean))
            .sum();
        let mixed = |k| match falling(size, k) {
            all if all > 0.0 => 1.0 - falling_sum(own, k) / all,
            _ => 0.0,
        };
        let single = to == from + 1;
        Block {
            from,
            to,
            size,
            mean,
            squares: if single { 0.0 } else { squares },
            pairs: mixed(2),
            triples: mixed(3) / 3.0,
            done: single,
        }
    }

    /// The groups below the one that holds the middle value, that group, and
    /// those above it; two halves where the middle falls between two groups.
    fn split(&self, groups: &[Group], n: f64) -> Vec<Block> {
        let mut below = 0.0;
        let mut middle = self.from;
        while 2.0 * (below + groups[middle].1 as f64) < self.size {
            below += groups[middle].1 as f64;
            middle += 1;
        }
        let between = 2.0 * (below + groups[middle].1 as f64) == self.size;
        let cuts = if between {
            [self.from, self.from, middle + 1, self.to]
        } else {
            [self.from, middle, middle + 1, self.to]
        };
        let parts = cuts.windows(2).filter(|c| c[0] < c[1]);
        parts.map(|c| Block::new(groups, n, c[0], c[1])).collect()
    }
}

/// One table of block counts: its probability, and the mean and variance of the
/// score given the table.
struct Part {
    p: f64,
    mean: f64,
    var: f64,
}

/// Lists the tables of block counts, cell by cell.
struct Walk<'a> {
    a: &'a [Block],
    b: &'a [Block],
    score: Score,
    most: usize,
    /// The tables found, and their parts if they are asked for.
    found: usize,
    parts: Option<Vec<Part>>,
    /// The table, row by row, and what each column can still take.
    cells: Vec<i64>,
    free: Vec<i64>,
}

impl<'a> Walk<'a> {
    /// All tables, `None` if there are more than `most`. Without `fill` they are
    /// only counted.
    fn run(
        a: &'a [Block],
        b: &'a [Block],
        score: Score,
        most: usize,
        fill: bool,
    ) -> Option<Vec<Part>> {
        if a.len().max(b.len()) > MAX_BLOCKS {
            return None;
        }
        let mut walk = Walk {
            a,
            b,
            score,
            most,
            found: 0,
            parts: fill.then(Vec::new),
            cells: alloc::vec![0; a.len() * b.len()],
            free: b.iter().map(|b| b.size as i64).collect(),
        };
        walk.row(0, 1.0).then(|| walk.parts.unwrap_or_default())
    }

    /// Fills the rows from `r` on, `p` being the probability of those above.
    /// False when there are too many tables.
    fn row(&mut self, r: usize, p: f64) -> bool {
        if r + 1 < self.a.len() {
            let places = self.free.iter().sum();
            return self.cell(r, 0, self.a[r].size as i64, places, p);
        }
        self.cells[r * self.b.len()..].copy_from_slice(&self.free);
        self.found += 1;
        let part = self.parts.is_some().then(|| self.part(p));
        if let (Some(parts), Some(part)) = (&mut self.parts, part) {
            parts.push(part);
        }
        self.found <= self.most
    }

    /// Fills the cells of row `r` from column `c` on with `left` values, for
    /// which these columns have `places`.
    fn cell(&mut self, r: usize, c: usize, left: i64, places: i64, p: f64) -> bool {
        let free = self.free[c];
        let (low, high) = ((left + free - places).max(0), left.min(free));
        let mut set = |x: i64, p: f64| {
            self.cells[r * self.b.len() + c] = x;
            self.free[c] = free - x;
            let more = if c + 1 == self.b.len() {
                self.row(r + 1, p)
            } else {
                self.cell(r, c + 1, left - x, places - free, p)
            };
            self.free[c] = free;
            more
        };
        if low == high {
            return set(low, p);
        }
        // Hypergeometric, from its mode outwards.
        let mode = hyper_mode(places, free, left);
        let off = mode as f64 - free as f64 * left as f64 / places as f64;
        let at_mode = p / hyper_inv_mass(places, free, left, mode, off);
        // P(x + 1)/P(x)
        let ratio = |x: i64| {
            let down = (x + 1) as f64 * (places - free - left + x + 1) as f64;
            (free - x) as f64 * (left - x) as f64 / down
        };
        let mut p = at_mode;
        for x in mode..=high {
            if x > mode && p < LEAST_TABLE {
                break;
            }
            if !set(x, p) {
                return false;
            }
            p *= ratio(x);
        }
        p = at_mode;
        for x in (low..mode).rev() {
            p /= ratio(x);
            if p < LEAST_TABLE {
                break;
            }
            if !set(x, p) {
                return false;
            }
        }
        true
    }

    fn part(&self, p: f64) -> Part {
        let count = |r: usize, c: usize| self.cells[r * self.b.len() + c] as f64;
        let rows = |c: usize| (0..self.a.len()).map(move |r| (r, count(r, c)));
        let cols = |r: usize| (0..self.b.len()).map(move |c| (c, count(r, c)));
        let (mut mean, mut var) = (0.0, 0.0);
        match self.score {
            Score::Spearman => {
                // One block against the block means of the other sample.
                let against =
                    |block: &Block,
                     others: &[Block],
                     counts: &mut dyn Iterator<Item = (usize, f64)>| {
                        let counts: Vec<_> = counts.map(|(i, m)| (m, others[i].mean)).collect();
                        let sum = counts.iter().map(|(m, x)| m * x).sum::<f64>();
                        let centre = sum / block.size;
                        let spread = counts.iter().map(|(m, x)| m * (x - centre) * (x - centre));
                        let var = if block.squares > 0.0 {
                            block.squares / (block.size - 1.0) * spread.sum::<f64>()
                        } else {
                            0.0
                        };
                        (block.mean * sum, var)
                    };
                for (r, a) in self.a.iter().enumerate() {
                    let (m, v) = against(a, self.b, &mut cols(r));
                    mean += m;
                    var += v;
                    for (b, (_, m)) in self.b.iter().zip(cols(r)) {
                        if a.squares > 0.0 && b.squares > 0.0 {
                            let pairs = m * (m - 1.0) / ((a.size - 1.0) * (b.size - 1.0));
                            var += a.squares * b.squares / (a.size * b.size) * (m + pairs);
                        }
                    }
                }
                for (c, b) in self.b.iter().enumerate() {
                    var += against(b, self.a, &mut rows(c)).1;
                }
            }
            Score::Kendall => {
                // One block against the labels of the blocks of the other sample.
                let against = |block: &Block, counts: &mut dyn Iterator<Item = (usize, f64)>| {
                    let (mut pairs, mut triples) = (falling(block.size, 2), falling(block.size, 3));
                    for (_, m) in counts {
                        pairs -= falling(m, 2);
                        triples -= falling(m, 3);
                    }
                    0.5 * block.pairs * pairs + block.triples * triples / 3.0
                };
                // The values of the rows above, by column.
                let mut above = [0.0; MAX_BLOCKS];
                for (r, a) in self.a.iter().enumerate() {
                    let all = above[..self.b.len()].iter().sum::<f64>();
                    let mut lower = 0.0;
                    for (b, (c, m)) in self.b.iter().zip(cols(r)) {
                        mean += m * (2.0 * lower + above[c] - all);
                        lower += above[c];
                        above[c] += m;
                        var += 0.5 * falling(m, 2) * a.pairs * b.pairs
                            + falling(m, 3) * a.triples * b.triples;
                    }
                    var += against(a, &mut cols(r));
                }
                for (c, b) in self.b.iter().enumerate() {
                    var += against(b, &mut rows(c));
                }
            }
        }
        Part { p, mean, var }
    }
}

/// The null of a score as a mixture over the tables of block counts, a Pearson
/// curve for each.
struct Mixture {
    parts: Vec<Part>,
    /// The third and fourth cumulant of a part over var^1.25 and var^1.5.
    third: f64,
    fourth: f64,
    /// Half a lattice step, the way from a score to the cut between it and the
    /// next; for scores of the parity of `parity`, and for the others.
    half: [f64; 2],
    parity: f64,
}

impl Mixture {
    fn new(a: &[Group], b: &[Group], score: Score) -> Self {
        let n = values(a);
        // Pairs outside the most common value, and outside the two most common.
        let others = |g: &[Group]| {
            let mut sizes: Vec<usize> = g.iter().map(|g| g.1).collect();
            sizes.sort_unstable_by(|x, y| y.cmp(x));
            let first = n - sizes[0] as f64;
            [first, first - sizes[1] as f64]
        };
        let (a2, b2) = (others(a), others(b));
        let one = [0, 1].map(|i| a2[i] * b2[i] / n >= ONE_TABLE_FROM[i]);
        let one = one[0] && one[1];
        Self::with(a, b, score, if one { 1 } else { MAX_TABLES })
    }

    /// With at most `most` tables.
    fn with(a: &[Group], b: &[Group], score: Score, most: usize) -> Self {
        let n = values(a);
        let mut blocks = [a, b].map(|g| alloc::vec![Block::new(g, n, 0, g.len())]);
        let all = [&blocks[0], &blocks[1]].map(|b| b[0].squares);
        // The block with the largest share of the spread of its sample is split
        // first; blocks with the same share are split together.
        loop {
            let share = |i: usize, b: &Block| if b.done { 0.0 } else { b.squares / all[i] };
            let shares = [0, 1].map(|i| blocks[i].iter().map(|b| share(i, b)).fold(0.0, f64::max));
            let largest = shares[0].max(shares[1]);
            if largest == 0.0 {
                break;
            }
            let next = |i: usize, b: &Block| share(i, b) >= largest * (1.0 - 1e-9);
            let split = [(0, a), (1, b)].map(|(i, groups)| {
                let parts = blocks[i].iter().flat_map(|b| {
                    if next(i, b) {
                        b.split(groups, n)
                    } else {
                        alloc::vec![b.clone()]
                    }
                });
                parts.collect::<Vec<_>>()
            });
            if Walk::run(&split[0], &split[1], score, most, false).is_some() {
                blocks = split;
            } else {
                for i in [0, 1] {
                    let last: Vec<bool> = blocks[i].iter().map(|b| next(i, b)).collect();
                    for (b, last) in blocks[i].iter_mut().zip(last) {
                        b.done |= last;
                    }
                }
            }
        }
        let mut parts = Walk::run(&blocks[0], &blocks[1], score, most, true).unwrap_or_default();
        let sum = parts.iter().map(|t| t.p).sum::<f64>();

        // The cumulants the parts need for the third and fourth moment of the null.
        let [mut third, mut fourth] = moments(a, b, score);
        let (mut scale3, mut scale4, mut lean) = (0.0, 0.0, 0.0);
        for t in &mut parts {
            t.p /= sum;
            let (m2, v) = (t.mean * t.mean, t.var);
            third -= t.p * t.mean * (m2 + 3.0 * v);
            fourth -= t.p * ((m2 + 6.0 * v) * m2 + 3.0 * v * v);
            let root = math::sqrt(v);
            let v3 = t.p * v * math::sqrt(root);
            scale3 += v3;
            lean += v3 * t.mean;
            scale4 += t.p * v * root;
        }
        let third = if scale3 > 0.0 { third / scale3 } else { 0.0 };
        let fourth = if scale4 > 0.0 {
            (fourth - 4.0 * third * lean) / scale4
        } else {
            0.0
        };

        // S keeps mostly to one parity when ties are few.
        let (half, parity) = match score {
            Score::Spearman => ([0.5 * lattice_step(a, b, score); 2], 0.0),
            Score::Kendall => {
                let tied = [a, b].map(|g| falling_sum(g, 2) / 2.0);
                let pairs = falling(n, 2) / 2.0;
                let kept = math::exp(-2.0 * tied[0] * tied[1] / pairs);
                (
                    [0.5 * (1.0 + kept), 0.5 * (1.0 - kept)],
                    pairs - tied[0] - tied[1],
                )
            }
        };
        Mixture {
            parts,
            third,
            fourth,
            half,
            parity,
        }
    }

    /// `P(X ≥ d)`, or `P(X ≤ −d)` when not `up`, for a score `d > 0`.
    fn upper(&self, d: f64, up: bool) -> f64 {
        let sign = if up { 1.0 } else { -1.0 };
        let odd = (d - self.parity) % 2.0 != 0.0;
        let cut = d - self.half[usize::from(odd)];
        let tail = |t: &Part| {
            let sd = math::sqrt(t.var);
            // ±∞ for a table with one score, which no cut falls on.
            let z = (cut - sign * t.mean) / sd;
            if z > 38.0 || z.is_nan() {
                0.0
            } else if z < -38.0 {
                1.0
            } else if t.p < LEAST_CURVE {
                normal_p(z, Sidedness::Greater)
            } else {
                let root = math::sqrt(sd);
                let g = (sign * self.third / root).clamp(-1.0, 1.0);
                pearson_upper(z, g, (self.fourth / sd).max(-0.6))
            }
        };
        self.parts.iter().map(|t| t.p * tail(t)).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::htest::rankcor::kendall_exact_p;
    use crate::htest::rankcor_count::tests::{all_scores, groups, patterns};

    const BOTH: [Score; 2] = [Score::Spearman, Score::Kendall];

    /// The scores that both the exact count and the mixture can be asked for,
    /// `d > 0`, with the exact tail upwards.
    fn exact_tails(a: &[Group], b: &[Group], score: Score) -> Vec<(f64, f64)> {
        assert!(count_fits(a, b, score));
        let (best, step) = (best(a, b, score), lattice_step(a, b, score));
        let unit = if score == Score::Kendall { 1.0 } else { step };
        // At most about 60 of them.
        let stride = (best / step / 60.0).ceil() as usize;
        let scores = (0..).step_by(stride).map(|i| best - i as f64 * step);
        scores
            .take_while(|&d| d > 0.0)
            .map(|d| (d, count_upper(a, b, score, ((best - d) / unit) as u64)))
            .collect()
    }

    #[test]
    fn moments_and_ends_match_all_permutations() {
        for n in 4..=6 {
            for sa in &patterns(n) {
                for sb in &patterns(n) {
                    for score in BOTH {
                        let (a, b) = (groups(sa), groups(sb));
                        let all = all_scores(sa, sb, score);
                        let count = all.len() as f64;
                        let moment =
                            |k| all.iter().map(|&s| (s as f64).powi(k)).sum::<f64>() / count;
                        let (var, [third, fourth]) = (moment(2), moments(&a, &b, score));
                        assert_eq!(moment(1), 0.0);
                        assert!(
                            (third - moment(3)).abs() < 1e-12 * var.powf(1.5),
                            "{sa:?} {sb:?}"
                        );
                        if score == Score::Spearman {
                            assert!(
                                (fourth - moment(4)).abs() < 1e-12 * var * var,
                                "{sa:?} {sb:?}"
                            );
                        }
                        let top = *all.last().unwrap();
                        assert_eq!(best(&a, &b, score), top as f64, "{sa:?} {sb:?}");
                        let least = all.iter().filter(|&&s| s == top).count() as f64 / count;
                        let got = ln_least_p(&a, &b).exp();
                        assert!((got / least - 1.0).abs() < 1e-13, "{sa:?} {sb:?} {got:e}");
                    }
                }
            }
        }
    }

    /// mpmath at 40 digits.
    #[test]
    fn pearson_upper_values() {
        for (z, g, k, want) in [
            (-2.0, 0.0, -0.02, 0.9773418751291536),
            (0.0, 0.0, -0.02, 0.5),
            (1.0, 0.0, -0.02, 0.15906226896723358),
            (3.0, 0.0, -0.02, 0.0012831180911850968),
            (6.0, 0.0, -0.02, 3.2340895924542397e-10),
            (-2.0, 0.1, -0.06, 0.9805237772382531),
            (0.0, 0.1, -0.06, 0.49320942880998603),
            (1.0, 0.1, -0.06, 0.16009400977073704),
            (3.0, 0.1, -0.06, 0.0017217828721514943),
            (6.0, 0.1, -0.06, 6.948152787995442e-10),
            (-2.0, -0.1, -0.06, 0.9748512599459486),
            (0.0, -0.1, -0.06, 0.506790571190014),
            (1.0, -0.1, -0.06, 0.16012858746281294),
            (3.0, -0.1, -0.06, 0.0006121279004637877),
            (6.0, -0.1, -0.06, 1.1824999597493408e-17),
            (-2.0, 0.4, 0.05, 0.9913212119176334),
            (0.0, 0.4, 0.05, 0.47194885970565814),
            (1.0, 0.4, 0.05, 0.16086776289430058),
            (3.0, 0.4, 0.05, 0.0037871054091653668),
            (6.0, 0.4, 0.05, 5.0033335675796204e-08),
        ] {
            let got = pearson_upper(z, g, k);
            assert!((got / want - 1.0).abs() < 1e-12, "{z} {g} {k}: {got:e}");
        }
    }

    /// With every block one tie group the tables are all the tables there are.
    #[test]
    fn mixture_of_all_tables_is_the_null() {
        let sizes: [&[u32]; 3] = [&[2, 2, 3], &[1, 3, 2, 1], &[4, 1, 1, 1]];
        for sa in sizes {
            for sb in sizes {
                for score in BOTH {
                    let a = groups(sa);
                    let mixture = Mixture::new(&a, &groups(sb), score);
                    for up in [false, true] {
                        let mut sb = sb.to_vec();
                        if !up {
                            sb.reverse();
                        }
                        for (d, want) in exact_tails(&a, &groups(&sb), score) {
                            let got = mixture.upper(d, up);
                            assert!((got / want - 1.0).abs() < 1e-12, "{sa:?} {sb:?} {d}");
                        }
                    }
                }
            }
        }
    }

    /// Whatever the blocks, the parts have the mean and the variance of the null.
    #[test]
    fn joined_blocks_keep_the_moments() {
        for (sa, sb) in [
            (&[34, 3, 1, 2][..], &[3, 25, 2, 6, 4][..]),
            (&[6, 11, 9, 14], &[13, 5, 12, 10]),
            (&[60, 1, 1, 1, 1, 1, 1, 1, 3], &[1, 2, 3, 4, 50, 10]),
        ] {
            let (a, b) = (groups(sa), groups(sb));
            for score in BOTH {
                let var = |most| {
                    let parts = Mixture::with(&a, &b, score, most).parts;
                    let mean = parts.iter().map(|t| t.p * t.mean).sum::<f64>();
                    let var = parts
                        .iter()
                        .map(|t| t.p * (t.var + t.mean * t.mean))
                        .sum::<f64>();
                    assert!(mean.abs() < 1e-10 * var.sqrt(), "{sa:?} {most}: {mean:e}");
                    (parts.len(), var)
                };
                let (one, want) = var(1);
                assert_eq!(one, 1);
                for most in [10, 100, 1000, 10_000] {
                    let (_, got) = var(most);
                    assert!((got / want - 1.0).abs() < 1e-10, "{sa:?} {most}: {got}");
                }
            }
        }
    }

    #[test]
    fn mixture_close_to_the_count() {
        for (sa, sb) in [
            (&[34, 3, 1, 2][..], &[3, 25, 2, 6, 4][..]),
            (&[34, 3, 1, 2], &[34, 3, 1, 2]),
            (&[3, 25, 2, 6, 4], &[3, 25, 2, 6, 4]),
            (&[6, 11, 9, 14], &[13, 5, 12, 10]),
        ] {
            for score in BOTH {
                let (a, b) = (groups(sa), groups(sb));
                let back = tie_groups(sb.iter().rev());
                if !count_fits(&a, &b, score) || !count_fits(&a, &back, score) {
                    assert!(score == Score::Spearman, "{sa:?} {sb:?}");
                    continue;
                }
                let mixture = Mixture::new(&a, &b, score);
                for (up, b) in [(true, b), (false, back)] {
                    for (d, want) in exact_tails(&a, &b, score) {
                        if (1e-3..0.5).contains(&want) {
                            let got = mixture.upper(d, up);
                            assert!(
                                (got / want - 1.0).abs() < 0.1,
                                "{sa:?} {sb:?} {d}: {got} {want}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The midranks of a sorted sample with these group sizes.
    fn midranks(sizes: &[u32]) -> Vec<f64> {
        let groups = groups(sizes).into_iter();
        let ranks = groups.flat_map(|g| core::iter::repeat_n(g.0 as f64 / 2.0, g.1));
        ranks.collect()
    }

    /// Two large groups in both samples. The p are integer sums over all tables.
    #[test]
    fn two_large_groups() {
        for (sa, sb, spearman, kendall, want) in [
            (
                [200, 1, 200],
                [200, 1, 200],
                2_464_461.0,
                6146.0,
                1.326_660_280_813_677_1e-3,
            ),
            (
                [200, 1, 200],
                [200, 1, 200],
                1_656_441.0,
                4131.0,
                2.266_934_448_925_875e-2,
            ),
            (
                [300, 40, 2],
                [2, 260, 80],
                974_688.0,
                2850.0,
                1.549_444_861_139_634_5e-3,
            ),
            (
                [300, 40, 2],
                [2, 260, 80],
                627_888.0,
                1836.0,
                2.666_887_412_034_489_6e-2,
            ),
        ] {
            let (a, b) = (midranks(&sa), midranks(&sb));
            for (s, score) in [(spearman, Score::Spearman), (kendall, Score::Kendall)] {
                let got = grouped_p(s, &a, &b, score, Sidedness::Greater);
                assert!((got / want - 1.0).abs() < 1e-12, "{sa:?} {s} {got:e}");
            }
        }
    }

    /// Where the tables left out carry the tail, p still falls outwards, down to
    /// the probability of the perfect order.
    #[test]
    fn floor_of_the_far_tail() {
        let mut sizes = [1; 26];
        sizes[0] = 4975;
        let (a, g) = (midranks(&sizes), groups(&sizes));
        let least = ln_least_p(&g, &g).exp();
        let mut last = 0.0;
        for s in [124_675.0, 110_000.0, 90_000.0, 60_000.0, 50_000.0] {
            let p = grouped_p(s, &a, &a, Score::Kendall, Sidedness::Greater);
            assert!(last < p && p < 1e-15, "{s} {p:e}");
            assert!(last > 0.0 || (p / least - 1.0).abs() < 1e-12, "{p:e}");
            last = p;
        }
    }

    #[test]
    fn pearson_close_without_ties() {
        let a = groups(&[1; 100]);
        let mixture = Mixture::new(&a, &a, Score::Kendall);
        assert_eq!(mixture.parts.len(), 1);
        for s in (2..1800).step_by(2) {
            let want = kendall_exact_p(f64::from(s), 100, Sidedness::Greater);
            let off = (mixture.upper(f64::from(s), true) / want - 1.0).abs();
            assert!(
                off < if want > 1e-3 { 1e-3 } else { 1e-2 } || want < 1e-6,
                "{s} {off}"
            );
        }
    }
}
