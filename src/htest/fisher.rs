//! Fisher's exact test of a 2×2 table and the conditional odds ratio: the
//! null of the top-left count given both margins is hypergeometric, and its
//! alternatives are Fisher's noncentral hypergeometric.
use crate::Sidedness;
use crate::accum::Accumulator;
use crate::accum::simple::Sum;
use crate::dd::Dd;
use crate::error::StatError;
use crate::htest::ci::z_crit;
use crate::math;
use crate::rng::hypergeometric::hyper_mode;
use crate::special::incomplete::{EXP_M700, value_of_parts};
use crate::special::masses::{hyper_mass_parts, hyper_saddle_base};
use alloc::vec::Vec;

/// The two-sided p counts a mass as no larger than the observed one up to this
/// factor, as SciPy, so masses equal on paper are not split by rounding: they
/// come out within 5e-16 of each other, for totals up to 8e15 and sds up to 1e7.
/// R's factor, `1 + 1e-7`, also counts larger masses that lie that close.
const REL_ERR: f64 = 1.0 + 1e-14;

/// A sum stops once its rest is at most this share of it: far below half an
/// ulp, so it is the sum over the whole support.
const REST: f64 = f64::EPSILON * f64::EPSILON;

/// Inside a walk each mass is the last one times the pmf ratio, and every
/// this many steps the exact mass instead, as in `Hypergeometric::tail_sum`.
const RESYNC: u32 = 256;

/// The null of `[[a, b], [c, d]]`: the top-left count `X` given the margins,
/// hypergeometric over `lo..=hi` (`kk` = a + c marked of `big_n`, `n` = a + b
/// drawn), observed at `x = a`. Masses are computed where a sum needs them,
/// never over the whole support.
pub(super) struct Fisher2 {
    big_n: i64,
    kk: i64,
    n: i64,
    lo: i64,
    hi: i64,
    x: i64,
    base: (f64, bool, Dd, f64),
}

/// What a root of the noncentral distribution solves for.
#[derive(Clone, Copy)]
enum Target {
    /// The noncentral mean is `x`.
    Mean,
    /// `P(X ≥ x) = α`.
    Upper(f64),
    /// `P(X ≤ x) = α`.
    Lower(f64),
}

/// The 2×2 table of the row-major `cells`.
///
/// # Errors
/// `DomainError` unless `cells` is a 2×2 table of whole numbers with a total
/// of at most 2⁵³, or when the null's standard deviation is above 1e7 (the
/// cap of `dist::discrete::Hypergeometric`).
pub(super) fn fisher2(cells: &[f64]) -> Result<Fisher2, StatError> {
    if cells.len() != 4 {
        return Err(StatError::DomainError(
            "Fisher's exact test needs a 2×2 table",
        ));
    }
    let total: f64 = cells.iter().sum();
    if cells.iter().any(|&c| math::trunc(c) != c) || total > 9_007_199_254_740_992.0 {
        return Err(StatError::DomainError(
            "Fisher's exact test needs whole counts with a total of at most 2^53",
        ));
    }
    let [a, b, c, d] = [0, 1, 2, 3].map(|i| cells[i] as i64);
    let (kk, n) = (a + c, a + b);
    let big_n = kk + b + d;
    // `Hypergeometric::new`'s variance and cap; change together.
    let (nn, kf, nf) = (big_n as f64, kk as f64, n as f64);
    if nn > 1.0 && nf * (kf / nn) * ((nn - kf) / nn) * ((nn - nf) / (nn - 1.0)) > 1e14 {
        return Err(StatError::DomainError(
            "Fisher's exact test: the null's sd is above 1e7",
        ));
    }
    let (lo, hi) = ((n - (b + d)).max(0), n.min(kk));
    let base = if lo < hi {
        hyper_saddle_base(big_n, n)
    } else {
        (0.0, false, (0.0, 0.0), 1.0)
    };
    Ok(Fisher2 {
        big_n,
        kk,
        n,
        lo,
        hi,
        x: a,
        base,
    })
}

impl Fisher2 {
    /// The mass at `j` as `(m, e)`, the mass `m·e^{e}`: kept apart so a mass
    /// below the f64 range still weighs in the noncentral sums.
    fn mass_part(&self, j: i64) -> (f64, f64) {
        if self.lo == self.hi {
            return (1.0, 0.0);
        }
        let (m, e) = hyper_mass_parts(self.base, self.big_n, self.kk, self.n, j);
        // `E_lo ≤ −1` only where the mass is 0.
        (m * (1.0 + e.1).max(0.0), e.0)
    }

    /// A mode, `⌊(n+1)(K+1)/(N+2)⌋` in the support.
    fn mode(&self) -> i64 {
        hyper_mode(self.big_n, self.kk, self.n).clamp(self.lo, self.hi)
    }

    /// `mass(j + step)/mass(j)`, `step = ±1`, from the pmf.
    fn ratio(&self, j: i64, step: i64) -> f64 {
        let (kk, n, x) = (self.kk as f64, self.n as f64, j as f64);
        let rest = (self.big_n - self.kk - self.n) as f64;
        if step > 0 {
            (kk - x) * (n - x) / ((x + 1.0) * (rest + x + 1.0))
        } else {
            x * (rest + x) / ((kk - x + 1.0) * (n - x + 1.0))
        }
    }

    /// Adds mass(j) from `from` towards `to` (`step = ±1`) to `s`, with
    /// `from` at or past a mode so the masses fall. Log-concave: with `r` the
    /// ratio to the next mass, the rest is at most `mass·r/(1 − r)`, and the
    /// walk stops once that is below `REST` of what it added. `first` is
    /// `mass_part(from)`; each mass is times e^{`shift`}.
    fn walk(&self, s: &mut Sum, (from, step, to): (i64, i64, i64), first: (f64, f64), shift: f64) {
        let mass = |(m, e): (f64, f64)| value_of_parts(m, e + shift);
        let mut plain = 0.0;
        let (mut j, mut t) = (from, mass(first));
        let mut count = 0u32;
        loop {
            s.update(t);
            plain += t;
            if j == to || t == 0.0 {
                break;
            }
            let r = self.ratio(j, step);
            if r < 1.0 && t * r / (1.0 - r) <= REST * plain {
                break;
            }
            j += step;
            count += 1;
            t = if count % RESYNC == 0 {
                mass(self.mass_part(j))
            } else {
                t * r
            };
        }
    }

    /// The compensated sum of the `walk`s `(from, step, to)`, as one sum.
    /// When every walk starts below 1e-270 the masses are summed times
    /// e^{700} and scaled back, as in `Hypergeometric::tail_sum`; that keeps
    /// `REST` of the sum normal for first masses down to about 1e-580, so the
    /// stop rule fires before the chain reaches subnormals. A sum whose bound
    /// `first/(1 − r)` (log-concave) rounds to 0 is 0 at once.
    fn walks(&self, ws: &[(i64, i64, i64)]) -> f64 {
        let parts: Vec<_> = ws
            .iter()
            .map(|&(from, _, _)| self.mass_part(from))
            .collect();
        let first = parts.iter().map(|&(m, e)| value_of_parts(m, e));
        let shift = if first.fold(0.0, f64::max) < 1e-270 {
            700.0
        } else {
            0.0
        };
        if shift > 0.0 {
            let bound: f64 = ws
                .iter()
                .zip(&parts)
                .map(|(&(from, step, to), &(m, e))| {
                    let r = self.ratio(from, step);
                    if from == to {
                        value_of_parts(m, e + shift)
                    } else if r < 1.0 {
                        value_of_parts(m, e + shift) / (1.0 - r)
                    } else {
                        f64::INFINITY
                    }
                })
                .sum();
            if bound * EXP_M700 == 0.0 {
                return 0.0;
            }
        }
        let mut s = Sum::empty();
        for (&w, &first) in ws.iter().zip(&parts) {
            self.walk(&mut s, w, first, shift);
        }
        if shift > 0.0 {
            s.finalize() * EXP_M700
        } else {
            s.finalize()
        }
    }

    /// The p-value of `side`, each tail summed from its own masses.
    pub(super) fn p(&self, side: Sidedness) -> f64 {
        let (lo, hi, x, mode) = (self.lo, self.hi, self.x, self.mode());
        // The tail is the whole support.
        if lo == hi
            || (side == Sidedness::Less && x == hi)
            || (side == Sidedness::Greater && x == lo)
        {
            return 1.0;
        }
        // The half above the mode, empty when the mode is the support maximum.
        let up = (mode + 1, 1, hi);
        let up: &[_] = if mode < hi { &[up] } else { &[] };
        let tail = match side {
            Sidedness::Less if x <= mode => self.walks(&[(x, -1, lo)]),
            Sidedness::Less => self.walks(&[(mode, -1, lo), (mode + 1, 1, x)]),
            Sidedness::Greater if x >= mode => self.walks(&[(x, 1, hi)]),
            Sidedness::Greater => self.walks(&[up, &[(mode, -1, x)]].concat()),
            Sidedness::TwoSided => {
                // Compared relative to the observed mass, which may underflow.
                let (mx, ex) = self.mass_part(x);
                let lim = mx * REL_ERR;
                let small = |j: i64| {
                    let (m, e) = self.mass_part(j);
                    m * math::exp(e - ex) <= lim
                };
                if small(mode) {
                    return 1.0;
                }
                // The masses rise to the mode, so each side's small masses
                // run from the support end to the last one found by bisection.
                let left = small(lo).then(|| {
                    let (mut l, mut h) = (lo, mode);
                    while h - l > 1 {
                        let mid = l + (h - l) / 2;
                        if small(mid) { l = mid } else { h = mid }
                    }
                    (l, -1, lo)
                });
                let right = small(hi).then(|| {
                    let (mut l, mut h) = (mode, hi);
                    while h - l > 1 {
                        let mid = l + (h - l) / 2;
                        if small(mid) { h = mid } else { l = mid }
                    }
                    (h, 1, hi)
                });
                self.walks(&[left, right].into_iter().flatten().collect::<Vec<_>>())
            }
        };
        // The masses are normalised; rounding can take a sum of nearly all past 1.
        tail.min(1.0)
    }

    /// The conditional maximum-likelihood odds ratio: 0 at `x = lo`, +∞ at
    /// `x = hi`.
    pub(super) fn mle(&self) -> Result<f64, StatError> {
        Ok(if self.x == self.lo {
            0.0
        } else if self.x == self.hi {
            f64::INFINITY
        } else {
            math::exp(self.root(Target::Mean, 0.0)?)
        })
    }

    /// The two-sided CI of the odds ratio at `level`, each end with tail
    /// `α = (1 − level)/2`: 0 at `x = lo` and +∞ at `x = hi`.
    pub(super) fn ci(&self, level: f64) -> Result<(f64, f64), StatError> {
        let alpha = (1.0 - level) / 2.0;
        let z = z_crit(level);
        let lower = if self.x == self.lo {
            0.0
        } else {
            math::exp(self.root(Target::Upper(alpha), -z)?)
        };
        let upper = if self.x == self.hi {
            f64::INFINITY
        } else {
            math::exp(self.root(Target::Lower(alpha), z)?)
        };
        Ok((lower, upper))
    }

    /// `(g, g′)` at `θ = ln ψ`, `g` increasing in θ and 0 at the root:
    /// `E[X] − x` with the variance, or a tail minus or from `α` with
    /// `±Cov(X, 1{tail})`. The weights `mass(j)·e^{θj}` are taken relative to the
    /// largest, so none overflows, and are summed outward from that peak until
    /// the rest is below `REST` of the sum (of the tail, on the tail's side).
    /// Along each side a weight is the last one times the pmf ratio and
    /// `e^{±θ}`, never resynced: an exact weight far from the null's mode
    /// carries an error of about ε·|ln mass|.
    fn at(&self, th: f64, target: Target) -> (f64, f64) {
        let x = self.x;
        // The log weight is concave in j (a log-concave mass times e^{θj}), so its
        // peak is where the step turns negative.
        let (mut l, mut h) = (self.lo, self.hi);
        while l < h {
            let mid = l + (h - l) / 2;
            if self.ratio(mid, 1) * math::exp(th) > 1.0 {
                l = mid + 1;
            } else {
                h = mid;
            }
        }
        let peak = l;
        let tail_step = match target {
            Target::Mean => 0,
            Target::Upper(_) => 1,
            Target::Lower(_) => -1,
        };
        // Outward from the peak until the rest is below `REST` of the sum (of
        // the tail, on the tail's side).
        let (mut z, mut t) = (Sum::empty(), Sum::empty());
        let (mut zp, mut tp) = (0.0, 0.0);
        let (mut a, mut b, mut ta) = (0.0, 0.0, 0.0);
        for (step, end) in [(-1, self.lo), (1, self.hi)] {
            // The downward side holds the peak itself, so only the upward one can be empty.
            if step > 0 && peak == end {
                continue;
            }
            let tilt = math::exp(th * step as f64);
            let (mut j, mut w) = if step < 0 {
                (peak, 1.0)
            } else {
                (peak + 1, self.ratio(peak, 1) * tilt)
            };
            loop {
                let d = (j - x) as f64;
                z.update(w);
                zp += w;
                a += w * d;
                b += w * d * d;
                let in_tail = tail_step != 0 && (j - x) * tail_step >= 0;
                if in_tail {
                    t.update(w);
                    tp += w;
                    ta += w * d;
                }
                if j == end {
                    break;
                }
                let r = self.ratio(j, step) * tilt;
                let floor = if step == tail_step && in_tail {
                    zp.min(tp)
                } else {
                    zp
                };
                if r < 1.0 && w * r / (1.0 - r) <= REST * floor {
                    break;
                }
                j += step;
                w *= r;
            }
        }
        let z = z.finalize();
        let mean = a / z;
        let p = t.finalize() / z;
        let cov = ta / z - mean * p;
        match target {
            Target::Mean => (mean, b / z - mean * mean),
            Target::Upper(alpha) => (p - alpha, cov),
            Target::Lower(alpha) => (alpha - p, -cov),
        }
    }

    /// The θ where `at` is 0: Newton with a bisection safeguard, the bracket
    /// grown by doubling about a start `c ± h`; stops at two adjacent floats,
    /// a Newton step within 4ε, or 200 steps. `x` strictly inside the support.
    /// With every count positive the start is Woolf's: `c` = ln(ad/bc) + `z`·`h`,
    /// `h` = √(1/a + 1/b + 1/c + 1/d), so on large tables the bracket starts
    /// near the root; otherwise `[−1, 1]`. `NoConvergence` when `at` gives a
    /// non-finite value or no bracket is found, never a wrong finite θ.
    fn root(&self, target: Target, z: f64) -> Result<f64, StatError> {
        let (a, b, c) = (self.x, self.n - self.x, self.kk - self.x);
        let d = self.big_n - self.kk - self.n + self.x;
        let (c, h) = if a > 0 && b > 0 && c > 0 && d > 0 {
            let [a, b, c, d] = [a, b, c, d].map(|v| v as f64);
            let h = math::sqrt(1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d);
            (math::log(a / b) - math::log(c / d) + z * h, h)
        } else {
            (0.0, 1.0)
        };
        let f = |th: f64| self.at(th, target);
        let fail = Err(StatError::NoConvergence { iterations: 64 });
        let (mut lo, mut hi) = (c - h, c + h);
        let mut v = f(lo).0;
        for _ in 0..64 {
            if v <= 0.0 {
                break;
            }
            (lo, hi) = (c + 2.0 * (lo - c), lo);
            v = f(lo).0;
        }
        if v.is_nan() || v > 0.0 {
            return fail;
        }
        let mut v = f(hi).0;
        for _ in 0..64 {
            if v >= 0.0 {
                break;
            }
            (lo, hi) = (hi, c + 2.0 * (hi - c));
            v = f(hi).0;
        }
        if v.is_nan() || v < 0.0 {
            return fail;
        }
        let mut th = lo + 0.5 * (hi - lo);
        for _ in 0..200 {
            let (v, dv) = f(th);
            if !v.is_finite() || !dv.is_finite() {
                return Err(StatError::NoConvergence { iterations: 200 });
            }
            if v == 0.0 {
                break;
            }
            if v < 0.0 {
                lo = th;
            } else {
                hi = th;
            }
            let mid = lo + 0.5 * (hi - lo);
            if mid <= lo || mid >= hi {
                break;
            }
            let newton = th - v / dv;
            let next = if newton > lo && newton < hi {
                newton
            } else {
                mid
            };
            let done = (next - th).abs() <= 4.0 * f64::EPSILON * th.abs().max(1.0);
            th = next;
            if done {
                break;
            }
        }
        Ok(th)
    }
}
