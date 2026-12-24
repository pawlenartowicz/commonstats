//! When a draw ties the observed statistic: the one rule behind every
//! permutation p-value of the crate.
use crate::math;
use alloc::vec::Vec;

/// Share of the spread of the draws within which a draw ties. Rounding in a
/// statistic reaches 5e-13 of the spread on ordinary data, 4e-9 on data 1e6 sd
/// from 0 and 1e-6 at 1e9 sd; distinct values of a mean difference on data
/// rounded to 1/30 sd or coarser are 1e-2 apart.
const TIE_SPREAD: f64 = 1e-6;
/// Share of the observed statistic within which a draw ties whatever the
/// spread, for a statistic that is the same on every draw; the tie rule of
/// `scipy.stats.permutation_test`.
const TIE_REL: f64 = 100.0 * f64::EPSILON;

/// The scale of a null, from which [`TieScale::cut`] takes the width of a tie.
pub(crate) struct TieScale {
    sd: f64,
    /// The 99th percentile of `|T|`.
    high_abs: f64,
}

impl TieScale {
    /// From the draws, the observed one included; non-finite ones are left
    /// out. The sd depends on the order in its last bits.
    pub(crate) fn new(mut draws: Vec<f64>) -> Self {
        draws.retain(|t| t.is_finite());
        let max = draws.iter().fold(0.0_f64, |m, t| m.max(math::fabs(*t)));
        if max == 0.0 {
            return Self {
                sd: 0.0,
                high_abs: 0.0,
            };
        }
        // Relative to the largest value, so that no square leaves the f64 range.
        let n = draws.len() as f64;
        let mean = draws.iter().map(|t| t / max).sum::<f64>() / n;
        let ss: f64 = draws
            .iter()
            .map(|t| (t / max - mean) * (t / max - mean))
            .sum();
        for t in &mut draws {
            *t = math::fabs(*t);
        }
        // `⌊0.99·(n − 1)⌋`: below 101 draws, the second largest, so that one
        // enormous draw is left out at any n.
        let last = draws.len() - 1;
        let high = last - last.div_ceil(100);
        Self {
            sd: math::sqrt(ss / n) * max,
            high_abs: *draws.select_nth_unstable_by(high, f64::total_cmp).1,
        }
    }

    /// The smallest value that still counts as at least `t0`:
    /// `t0 − max(1e-6·max(min(sd, |t0| + p99|T|), unit), 100ε·|t0|)`; `t0`
    /// itself when it is not finite. The sd alone would not do: one draw of an
    /// enormous t (a split that separates two tight clusters) widens it without
    /// limit. The 99th percentile, not the median, so that draws most of which
    /// tie at 0 still give the unit of the rest. `unit` is the usual size of the
    /// statistic, 0 if unknown: where 99% of the draws or more tie, at 0 or
    /// elsewhere, the sd and the percentile are rounding.
    pub(crate) fn cut(&self, t0: f64, unit: f64) -> f64 {
        if !t0.is_finite() {
            return t0;
        }
        let a = math::fabs(t0);
        t0 - (TIE_SPREAD * self.sd.min(a + self.high_abs).max(unit)).max(TIE_REL * a)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn cut_follows_the_scale_of_the_draws() {
        for s in [1e-200, 1e-13, 1.0, 1e9, 1e300] {
            let t = TieScale::new([-2.0, -1.0, 0.0, 1.0, 2.0].map(|x| x * s).to_vec());
            assert!(t.cut(s, 0.0) <= s * (1.0 - 1e-7) && t.cut(s, 0.0) > s * (1.0 - 1e-5));
            assert!(t.cut(0.0, 0.0) < -1e-7 * s && t.cut(0.0, 0.0) > -1e-5 * s);
        }
        // A large constant does not widen it, an outlier does not either.
        let t = TieScale::new((0..100).map(|i| 1e6 + f64::from(i) * 1e-3).collect());
        assert!(t.cut(1e6, 0.0) > 1e6 - 1e-6);
        let mut x: Vec<f64> = (0..100).map(f64::from).collect();
        x.push(1e15);
        assert!(TieScale::new(x).cut(1.0, 0.0) > 0.999);
        // The same value on every draw, up to rounding.
        assert!(TieScale::new(vec![0.6, 0.6000000000000001]).cut(0.6000000000000001, 0.0) <= 0.6);
        let t = TieScale::new(vec![f64::NAN, f64::INFINITY, 1.0, 2.0]);
        assert_eq!(t.cut(f64::INFINITY, 0.0), f64::INFINITY);
        assert_eq!(t.cut(f64::NEG_INFINITY, 0.0), f64::NEG_INFINITY);
        assert!(t.cut(2.0, 0.0) > 1.99);
        assert_eq!(TieScale::new(vec![]).cut(0.0, 0.0), 0.0);
        // 90% of the draws tie at 0 up to rounding: the other 10% give the unit,
        // so a rounded 0 ties them all.
        let mut x: Vec<f64> = (0..900).map(|i| f64::from(i % 3 - 1) * 1e-17).collect();
        x.extend((1..=100).map(|i| f64::from(i) * 0.01));
        let cut = TieScale::new(x).cut(-1e-17, 0.0);
        assert!(cut < -1e-8 && cut > -1e-6, "{cut:e}");
    }
}
