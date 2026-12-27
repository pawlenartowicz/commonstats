//! Reader of the null distributions stored for small samples.

/// `P(T ≤ k)` of statistics that are symmetric on `0..=top`, one row per
/// sample size.
pub(super) struct StoredP {
    /// Row `r` is `p[start[r]..start[r + 1]]`, for `k = 0..=top/2`.
    pub(super) start: &'static [u16],
    pub(super) p: &'static [f64],
}

impl StoredP {
    /// `P(T ≤ k)`; above the centre it is `1 − P(T ≤ top − k − 1)`. `None` when
    /// there is no such row or `k > top`.
    pub(super) fn cdf(&self, row: usize, k: usize, top: usize) -> Option<f64> {
        let from = usize::from(*self.start.get(row)?);
        let to = usize::from(*self.start.get(row + 1)?);
        let p = self.p.get(from..to)?;
        if k <= top / 2 {
            return p.get(k).copied();
        }
        match top.checked_sub(k)? {
            0 => (!p.is_empty()).then_some(1.0),
            d => p.get(d - 1).map(|p| 1.0 - p),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::htest::rankcor_count::{Score, count_upper, tests::groups};
    use crate::htest::spearman_table::SPEARMAN;

    fn top(n: usize) -> usize {
        n * (n * n - 1) / 6
    }

    /// The count for samples with ties, given samples without any.
    #[test]
    fn spearman_matches_the_tied_count() {
        for n in 3..=14 {
            let ranks = groups(&[1; 14][..n]);
            for k in 0..=top(n) / 2 {
                let want = count_upper(&ranks, &ranks, Score::Spearman, k as u64);
                let got = SPEARMAN.cdf(n, k, top(n)).unwrap();
                assert!(
                    (got / want - 1.0).abs() < 3e-16,
                    "n {n} k {k}: {got} {want}"
                );
            }
        }
    }

    #[test]
    fn spearman_symmetry_and_ends() {
        for n in 3..=20 {
            let top = top(n);
            let cdf = |k| SPEARMAN.cdf(n, k, top);
            for k in 0..top {
                let sum = cdf(k).unwrap() + cdf(top - k - 1).unwrap();
                assert!((sum - 1.0).abs() <= f64::EPSILON, "n {n} k {k}: {sum}");
            }
            assert_eq!(
                (cdf(top), cdf(top + 1), cdf(usize::MAX)),
                (Some(1.0), None, None)
            );
        }
        for n in [0, 2, 21, 22, usize::MAX - 1] {
            assert_eq!(SPEARMAN.cdf(n, 0, 10), None);
            assert_eq!(SPEARMAN.cdf(n, 10, 10), None);
        }
    }
}
