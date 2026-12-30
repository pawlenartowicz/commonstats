//! The tests of [`TwoSample`] that compare the empirical distribution functions
//! of the samples: Kolmogorov–Smirnov and Anderson–Darling.
use super::{TwoSample, mark_a};
use crate::Sidedness;
use crate::error::StatError;
use crate::htest::ad::{ad2_sf, ad2_stat};
use crate::htest::ks::{ks2_merged, ks2_stat, pooled2, smirnov2_sf};
use crate::htest::perm::{self, Null};
use crate::htest::result::{Method, TestResult, analytic, two_sided_only};

impl TwoSample {
    pub(super) fn ks_test(&self, side: Sidedness, method: Method) -> Result<TestResult, StatError> {
        let (a, b) = (&self.a, &self.b);
        let nan = a.iter().chain(b).any(|x| x.is_nan());
        let (dmn, p) = ks2_merged(a, b, side);
        let mn = (p.m * p.n) as f64;
        let d = if nan { f64::NAN } else { dmn as f64 / mn };
        match method {
            Method::Analytic => {
                let pv = if nan {
                    f64::NAN
                } else {
                    smirnov2_sf(&p, dmn, side)
                };
                Ok(analytic(d, None, None, pv, side))
            }
            Method::Permutation { n_perm, seed } => {
                perm::check(n_perm, (a.len() + b.len()) as u64)?;
                let stat = self.ks_shuffle_stat(side, seed);
                // The side's own statistic is the one tested upward.
                let mut r = perm::result(d, None, None, Sidedness::Greater, n_perm, false, stat)?;
                r.side = side;
                Ok(r)
            }
        }
    }

    pub(super) fn ad_test(&self, side: Sidedness, method: Method) -> Result<TestResult, StatError> {
        two_sided_only(side)?;
        let (a, b) = (&self.a, &self.b);
        let nan = a.iter().chain(b).any(|x| x.is_nan());
        let p = pooled2(a, b);
        let a2 = if nan { f64::NAN } else { ad2_stat(&p) };
        match method {
            Method::Analytic => {
                let pv = if nan { f64::NAN } else { ad2_sf(&p, a2) };
                Ok(analytic(a2, None, None, pv, side))
            }
            Method::Permutation { n_perm, seed } => {
                perm::check(n_perm, (a.len() + b.len()) as u64)?;
                let stat = self.ad_shuffle_stat(seed);
                perm::result(a2, None, None, side, n_perm, false, stat)
            }
        }
    }

    /// D⁺, D⁻ or D (as `side`) of label-shuffle draw `d`: the pooled sorted
    /// values with the first nA shuffled positions labelled A. Equal D are equal
    /// bit for bit: each is a whole number over nA·nB. Draw 0 gives the analytic
    /// statistic bit for bit; NaN data gives NaN on every draw.
    pub(in crate::htest) fn ks_shuffle_stat(
        &self,
        side: Sidedness,
        seed: u64,
    ) -> impl FnMut(u64, &mut Null) + '_ {
        let (a, b) = (&self.a, &self.b);
        let nan = a.iter().chain(b).any(|x| x.is_nan());
        let mut p = pooled2(a, b);
        let na = a.len();
        let n = na + b.len();
        let mn = (p.m * p.n) as f64;
        let mut idx = alloc::vec![0u32; n];
        let mut in_a = alloc::vec![false; n];
        move |d, null| {
            if nan {
                return null.push(f64::NAN, 0.0, || None);
            }
            mark_a(na, d, seed, &mut idx, &mut in_a);
            for (lab, &k) in p.in_a.iter_mut().zip(&p.order) {
                *lab = in_a[k as usize];
            }
            null.push(ks2_stat(&p, side) as f64 / mn, 0.0, || None);
        }
    }

    /// A² of label-shuffle draw `d`: the pooled sorted values with the first nA
    /// shuffled positions labelled A. Draw 0 gives the analytic statistic bit for
    /// bit; NaN data gives NaN on every draw. Splits with the same A² on paper tie:
    /// the terms of the G tie groups and their sum round by at most
    /// `(G + 8)·ε·A²`.
    pub(in crate::htest) fn ad_shuffle_stat(&self, seed: u64) -> impl FnMut(u64, &mut Null) + '_ {
        let (a, b) = (&self.a, &self.b);
        let nan = a.iter().chain(b).any(|x| x.is_nan());
        let mut p = pooled2(a, b);
        let na = a.len();
        let n = na + b.len();
        let groups = p.end.iter().filter(|&&end| end).count();
        let share = (groups + 8) as f64 * f64::EPSILON;
        let mut idx = alloc::vec![0u32; n];
        let mut in_a = alloc::vec![false; n];
        move |d, null| {
            if nan {
                return null.push(f64::NAN, 0.0, || None);
            }
            mark_a(na, d, seed, &mut idx, &mut in_a);
            for (lab, &k) in p.in_a.iter_mut().zip(&p.order) {
                *lab = in_a[k as usize];
            }
            let a2 = ad2_stat(&p);
            null.push(a2, share * a2, || None);
        }
    }
}
