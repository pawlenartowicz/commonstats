//! Trivially-mergeable accumulators: Count, Sum (Neumaier), MinMax.
use super::{Accumulator, Mergeable};
use crate::error::StatError;
use crate::math;

/// Running count of observations folded in, NaN included; the non-NaN count is
/// `nan::complete(xs)?.len()` (see [`crate::nan`]).
#[derive(Clone, Default)]
pub struct Count {
    n: u64,
}
impl Mergeable for Count {
    fn merge(&mut self, o: &Self) -> Result<(), StatError> {
        self.n += o.n;
        Ok(())
    }
}
impl Accumulator for Count {
    type Item = f64;
    type Output = u64;
    fn empty() -> Self {
        Self::default()
    }
    fn update(&mut self, _x: f64) {
        self.n += 1;
    }
    fn finalize(&self) -> u64 {
        self.n
    }
}

/// Neumaier-compensated sum (Kahan variant robust to large-then-small ordering).
/// Each addition's rounding error is taken exactly by Knuth's TwoSum, the same
/// value Neumaier's `|sum| ≥ |x|` branch picks, without the branch, which
/// mispredicts while the running sum is no larger than the terms.
///
/// A NaN term makes the sum NaN (Propagate, see [`crate::nan`]); +∞ with −∞
/// is NaN.
///
/// Range: accurate while every partial sum stays within ±`f64::MAX`. Past
/// that the result is ±∞, even when the total would fit (`[MAX, MAX, −MAX]`
/// gives +∞), and NaN once the opposite infinity follows (`[MAX, MAX, −∞]`);
/// [`crate::sum`] gives the true total in both cases.
#[derive(Clone, Default)]
pub struct Sum {
    sum: f64,
    c: f64,
}
impl Mergeable for Sum {
    // Feed the other's running sum through the compensated add, then carry its
    // leftover correction across; true total stays sum + c on both sides.
    fn merge(&mut self, o: &Self) -> Result<(), StatError> {
        self.add(o.sum);
        self.c += o.c;
        Ok(())
    }
}
impl Sum {
    pub(super) const ZERO: Sum = Sum { sum: 0.0, c: 0.0 };
    /// The sum of a slice: every fourth value into one of four sums, so an
    /// addition does not wait for the one before it, then the four merged. The
    /// last bits can differ from those of the values folded one by one. Values
    /// near `f64::MAX` can overflow a lane and not the plain order (or the
    /// reverse), so a total that is not finite is summed again in order. A NaN
    /// or ±∞ among the values decides the total alone: an overflow of the
    /// finite ones to +∞ would make NaN with a −∞.
    pub(crate) fn of(xs: &[f64]) -> Sum {
        let mut lanes = [Sum::ZERO; 4];
        let quads = xs.chunks_exact(4);
        let rest = quads.remainder();
        for q in quads {
            for (l, &x) in lanes.iter_mut().zip(q) {
                l.add(x);
            }
        }
        let mut t = Sum::ZERO;
        for l in &lanes {
            t.add(l.sum);
        }
        t.c += (lanes[0].c + lanes[1].c) + (lanes[2].c + lanes[3].c);
        for &x in rest {
            t.add(x);
        }
        if t.sum.is_finite() {
            return t;
        }
        let sum: f64 = xs.iter().filter(|x| !x.is_finite()).sum();
        if sum == 0.0 {
            super::from_slice(xs)
        } else {
            Sum { sum, c: 0.0 }
        }
    }
    /// The mean over `n` values as (x̄, lo): x̄ = `finalize()/n` and lo the rest
    /// of (sum + c)/n, so x̄ + lo is that mean to about ε². x̄·n is taken
    /// exactly with an fma; lo is 0 where any step is not finite.
    pub(crate) fn mean_parts(&self, n: f64) -> (f64, f64) {
        let m = self.finalize() / n;
        let p = m * n;
        let lo = ((self.sum - p) - math::fma(m, n, -p) + self.c) / n;
        (m, if lo.is_finite() { lo } else { 0.0 })
    }
    fn add(&mut self, x: f64) {
        let (t, err) = crate::dd::two_sum(self.sum, x);
        self.c += err;
        self.sum = t;
    }
}
impl Accumulator for Sum {
    type Item = f64;
    type Output = f64;
    fn empty() -> Self {
        Self::default()
    }
    fn update(&mut self, x: f64) {
        self.add(x);
    }
    fn finalize(&self) -> f64 {
        // c is NaN once sum overflowed; the infinity is the answer.
        if self.sum.is_infinite() {
            return self.sum;
        }
        self.sum + self.c
    }
}

/// Running minimum and maximum; `finalize` is `None` until the first
/// observation, and `Some((NaN, NaN))` once a NaN is seen (Propagate, see
/// [`crate::nan`]).
#[derive(Clone)]
pub struct MinMax {
    lo: f64,
    hi: f64,
    seen: bool,
    nan: bool,
}
impl Default for MinMax {
    fn default() -> Self {
        Self {
            lo: f64::INFINITY,
            hi: f64::NEG_INFINITY,
            seen: false,
            nan: false,
        }
    }
}
impl Mergeable for MinMax {
    fn merge(&mut self, o: &Self) -> Result<(), StatError> {
        if o.seen {
            self.lo = self.lo.min(o.lo);
            self.hi = self.hi.max(o.hi);
            self.seen = true;
            self.nan |= o.nan;
        }
        Ok(())
    }
}
impl Accumulator for MinMax {
    type Item = f64;
    type Output = Option<(f64, f64)>;
    fn empty() -> Self {
        Self::default()
    }
    fn update(&mut self, x: f64) {
        self.lo = self.lo.min(x);
        self.hi = self.hi.max(x);
        self.seen = true;
        // `f64::min` skips NaN, so it is remembered apart.
        self.nan |= x.is_nan();
    }
    fn finalize(&self) -> Option<(f64, f64)> {
        if self.nan {
            Some((f64::NAN, f64::NAN))
        } else if self.seen {
            Some((self.lo, self.hi))
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accum::Accumulator;

    #[test]
    fn sum_finalize_inf() {
        let s: Sum = crate::accum::from_slice(&[f64::MAX, f64::MAX, -f64::MAX, 1.0]);
        assert_eq!(s.finalize(), f64::INFINITY);
        let s: Sum = crate::accum::from_slice(&[1.0, 2.0]);
        assert_eq!(s.finalize(), 3.0);
    }
    #[test]
    fn sum_is_compensated() {
        // 1e16 + 1 + -1e16 loses the 1 in naive f64; Neumaier keeps it.
        let s: Sum = crate::accum::from_slice(&[1e16, 1.0, -1e16]);
        assert_eq!(s.finalize(), 1.0);
    }
    #[test]
    fn merge_equals_fold() {
        // The 1 sits in b's compensation term, not in its running sum, so the
        // merged total is right only if merge carries that term across.
        let a: Sum = crate::accum::from_slice(&[-1e16]);
        let b: Sum = crate::accum::from_slice(&[1e16, 1.0]);
        let mut m = a;
        m.merge(&b).unwrap();
        assert_eq!(m.finalize(), 1.0);
    }
    #[test]
    fn minmax_empty_is_none() {
        assert_eq!(MinMax::empty().finalize(), None);
    }
    #[test]
    fn minmax_range() {
        let mm: MinMax = crate::accum::from_slice(&[3.0, 1.0, 2.0]);
        assert_eq!(mm.finalize(), Some((1.0, 3.0)));
    }
}
