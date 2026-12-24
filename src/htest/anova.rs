//! One-way ANOVA ([`Groups`]) and the F tails it shares with the
//! variance-ratio test. Group stats from Variance; p via beta_reg.
use crate::Sidedness;
use crate::accum::moments::Variance;
use crate::descriptive::{Ddof, need_two};
use crate::error::StatError;
use crate::htest::result::{
    EffectKind, EffectSize, Method, TestResult, analytic, effect, upper_only,
};
use crate::htest::scale::{in_range, scale_down, scale_exp};
use crate::htest::tails::f_sf;
use crate::{htest::perm, resample::draw_permutation};
use alloc::vec::Vec;

/// `(SSB, SSW)` of groups with moments `vars`, summed in slice order:
/// SSB = Σ nᵢ(meanᵢ − grand mean)², SSW = Σ (nᵢ − 1)·varᵢ (var ddof 1).
fn sums_of_squares(vars: &[Variance]) -> (f64, f64) {
    let grand_n: f64 = vars.iter().map(|v| v.count() as f64).sum();
    // Means relative to the first group's, which cancels their common part.
    let dev = |v: &Variance| v.mean_diff(&vars[0]);
    let grand: f64 = vars.iter().map(|v| v.count() as f64 * dev(v)).sum::<f64>() / grand_n;
    let ssb: f64 = vars
        .iter()
        .map(|v| {
            let d = dev(v) - grand;
            v.count() as f64 * d * d
        })
        .sum();
    let ssw: f64 = vars
        .iter()
        .map(|v| (v.count() as f64 - 1.0) * v.var_unchecked(Ddof::Sample))
        .sum();
    (ssb, ssw)
}

/// The hypothesis of a [`Groups`] fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum GroupsH {
    /// All group means are equal (one-way ANOVA F).
    Omnibus,
}

/// k independent groups, fitted once for the one-way ANOVA F-test and its
/// effect sizes.
///
/// ```
/// use commonstats::{EffectKind, Groups, GroupsH, Method, Sidedness};
/// let g: [&[f64]; 3] = [&[89., 88., 97., 92.], &[84., 79., 81., 83.], &[91., 95., 94., 88.]];
/// let f = Groups::fit(&g).unwrap();
/// let r = f.test(GroupsH::Omnibus, Sidedness::Greater, Method::Analytic).unwrap();
/// assert!(r.p_value < 0.01);
/// let w2 = f.effect_size(GroupsH::Omnibus, EffectKind::OmegaSquared).unwrap();
/// assert!(w2.value > 0.0);
/// ```
#[derive(Debug, Clone)]
pub struct Groups {
    // The values of every group in argument order, and the group
    // sizes; kept for the label-shuffle permutation null.
    values: Vec<f64>,
    sizes: Vec<usize>,
    ssb: f64,
    ssw: f64,
}

impl Groups {
    /// Fit `groups`, one slice per group.
    ///
    /// SSB = Σ nᵢ(meanᵢ − grand mean)², SSW = Σ (nᵢ − 1)·varᵢ (var ddof 1).
    ///
    /// NaN in any group propagates: F, p and the effect sizes are NaN (omit
    /// with [`crate::nan::complete`] per group first); a ±inf value gives NaN
    /// too. Without spread in every group, F is NaN when all means are equal
    /// (0/0) and +inf with p = 0 otherwise.
    ///
    /// # Errors
    /// [`StatError::TooFewObservations`] for fewer than 2 groups or a group
    /// with fewer than 2 values; [`StatError::EmptyInput`] for an empty group.
    pub fn fit(groups: &[&[f64]]) -> Result<Groups, StatError> {
        if groups.len() < 2 {
            return Err(StatError::TooFewObservations {
                needed: 2,
                got: groups.len(),
            });
        }
        let mut values = Vec::with_capacity(groups.iter().map(|g| g.len()).sum());
        let mut sizes = Vec::with_capacity(groups.len());
        let mut vars = Vec::with_capacity(groups.len());
        for g in groups {
            need_two(g)?;
            sizes.push(g.len());
            vars.push(Variance::two_pass(g));
            values.extend_from_slice(g);
        }
        let (mut ssb, mut ssw) = sums_of_squares(&vars);
        let ok = vars.iter().all(|v| in_range(v.var(Ddof::Sample)))
            && in_range(ssw)
            && (ssb == 0.0 || in_range(ssb));
        if !ok {
            // One power of two for all groups; F and the effect sizes don't depend on it.
            let k = scale_exp(&[&values]);
            scale_down(&mut values, k);
            let mut rest = &values[..];
            for v in &mut vars {
                let (g, r) = rest.split_at(v.count() as usize);
                *v = Variance::two_pass(g);
                rest = r;
            }
            (ssb, ssw) = sums_of_squares(&vars);
        }
        Ok(Groups {
            values,
            sizes,
            ssb,
            ssw,
        })
    }

    fn dfs(&self) -> (f64, f64) {
        let k = self.sizes.len() as f64;
        (k - 1.0, self.values.len() as f64 - k)
    }

    /// One-way ANOVA F = (SSB/d1)/(SSW/d2): `df` = d1 = k − 1, `df2` =
    /// `Some(d2)`, d2 = N − k, p the upper F tail.
    ///
    /// Matches `scipy.stats.f_oneway` and R `oneway.test(var.equal = TRUE)`
    /// (`tests/fixtures/anova.json`).
    ///
    /// Under `Method::Permutation`: the values of all
    /// groups, in argument order, are pooled and shuffled, the groups refilled
    /// in argument order with their sizes, and each draw's F is that of the
    /// regrouped values. Checked against a per-draw replay of the published
    /// stream (`tests/fixtures/htest_perm.json`).
    ///
    /// # Errors
    /// [`StatError::DomainError`] for a `side` other than `Greater`, and under
    /// `Permutation` when `n_perm` is 0 or above `u32::MAX` or its draws do not fit in memory.
    pub fn test(
        &self,
        h: GroupsH,
        side: Sidedness,
        method: Method,
    ) -> Result<TestResult, StatError> {
        let GroupsH::Omnibus = h;
        upper_only(side)?;
        let (d1, d2) = self.dfs();
        let f = (self.ssb / d1) / (self.ssw / d2);
        match method {
            Method::Analytic => Ok(analytic(f, Some(d1), Some(d2), f_sf(f, d1, d2), side)),
            Method::Permutation { n_perm, seed } => {
                perm::check(n_perm, self.values.len() as u64)?;
                let stat = self.shuffle_stat(seed);
                perm::result(f, Some(d1), Some(d2), side, n_perm, false, stat)
            }
        }
    }

    /// The F of label-shuffle draw `d`: group `g` is the values at its slots
    /// of the shuffled pool. Each group is summed in pooled order, and the
    /// groups enter SSB and SSW in the order of their first value in the
    /// pool, not by label, so a draw that reproduces the observed partition,
    /// relabelled or not, gives the observed F bit for bit and the `≥` count
    /// includes it. That order is the argument order for draw 0, which gives
    /// the analytic F bit for bit.
    pub(super) fn shuffle_stat(&self, seed: u64) -> impl FnMut(u64) -> f64 + '_ {
        let n = self.values.len();
        let k = self.sizes.len();
        let (d1, d2) = self.dfs();
        let slot: Vec<usize> = (0..k)
            .flat_map(|g| core::iter::repeat_n(g, self.sizes[g]))
            .collect();
        let mut idx = alloc::vec![0u32; n];
        let mut label = alloc::vec![0usize; n];
        let mut rank = alloc::vec![0usize; k];
        let mut start = alloc::vec![0usize; k];
        let mut end = alloc::vec![0usize; k];
        let mut buf = alloc::vec![0.0; n];
        let mut vars = alloc::vec![Variance::default(); k];
        move |d| {
            draw_permutation(n, d, seed, &mut idx).expect("buffer of length n ≤ u32::MAX");
            for (&i, &g) in idx.iter().zip(&slot) {
                label[i as usize] = g;
            }
            rank.fill(usize::MAX);
            let (mut next, mut off) = (0, 0);
            for &g in &label {
                if rank[g] == usize::MAX {
                    rank[g] = next;
                    start[next] = off;
                    end[next] = off;
                    off += self.sizes[g];
                    next += 1;
                }
            }
            for (&g, &x) in label.iter().zip(&self.values) {
                let r = rank[g];
                buf[end[r]] = x;
                end[r] += 1;
            }
            for (v, (&s, &e)) in vars.iter_mut().zip(start.iter().zip(&end)) {
                *v = Variance::two_pass(&buf[s..e]);
            }
            let (ssb, ssw) = sums_of_squares(&vars);
            (ssb / d1) / (ssw / d2)
        }
    }

    /// Effect size: [`EffectKind::EtaSquared`] (the `Default`) = SSB/SST;
    /// [`EffectKind::OmegaSquared`] = (SSB − (k − 1)·MSW)/(SST + MSW), MSW =
    /// SSW/(N − k), SST = SSB + SSW, not truncated at 0.
    ///
    /// η² matches R `summary(aov(y ~ g))` sums of squares
    /// (`tests/fixtures/anova.json`); ω² matches R
    /// `effectsize::omega_squared(aov(y ~ g))` where it is ≥ 0
    /// (`tests/fixtures/htest_effects.json`).
    ///
    /// # Errors
    /// [`StatError::DomainError`] for any other kind.
    pub fn effect_size(&self, h: GroupsH, kind: EffectKind) -> Result<EffectSize, StatError> {
        let GroupsH::Omnibus = h;
        let (ssb, ssw) = (self.ssb, self.ssw);
        let (d1, d2) = self.dfs();
        effect(kind, EffectKind::EtaSquared, |k| match k {
            EffectKind::EtaSquared => Some(ssb / (ssb + ssw)),
            EffectKind::OmegaSquared => {
                let msw = ssw / d2;
                Some((ssb - d1 * msw) / (ssb + ssw + msw))
            }
            _ => None,
        })
    }
}
