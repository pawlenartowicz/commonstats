//! One-way ANOVA ([`Groups`]) and the F tails it shares with the
//! variance-ratio test. Group stats from Variance; p via beta_reg.
use crate::Sidedness;
use crate::accum::moments::{Variance, checked_variance};
use crate::descriptive::Ddof;
use crate::error::StatError;
use crate::htest::result::{
    Ci, EffectKind, EffectSize, Method, TestResult, analytic, effect, upper_only,
};
use crate::special::beta_reg;
use crate::{htest::perm, resample::draw_permutation};
use alloc::vec::Vec;

/// Upper-tail p for an F statistic: beta_reg(d2/2, d1/2, d2/(d2 + d1*F)).
pub(crate) fn f_sf(f: f64, d1: f64, d2: f64) -> f64 {
    let x = d2 / (d2 + d1 * f);
    beta_reg(d2 / 2.0, d1 / 2.0, x)
}

/// Lower-tail probability for an F statistic: beta_reg(d1/2, d2/2, d1*F/(d1*F + d2)),
/// evaluated directly so a small cdf keeps its relative accuracy (1 − sf would
/// keep only ε absolute). The argument is set to 1 where d1*F is ∞ (F = ∞ or
/// an overflowing product), where the quotient would be ∞/∞.
pub(crate) fn f_cdf(f: f64, d1: f64, d2: f64) -> f64 {
    let num = d1 * f;
    let x = if num == f64::INFINITY {
        1.0
    } else {
        num / (num + d2)
    };
    beta_reg(d1 / 2.0, d2 / 2.0, x)
}

/// `(N, SSB, SSW)` of groups with moments `vars`, summed in slice order:
/// SSB = Σ nᵢ(meanᵢ − grand mean)², SSW = Σ (nᵢ − 1)·varᵢ (var ddof 1).
fn sums_of_squares(vars: &[Variance]) -> (f64, f64, f64) {
    let grand_n: f64 = vars.iter().map(|v| v.count() as f64).sum();
    let grand_mean: f64 = vars
        .iter()
        .map(|v| v.count() as f64 * v.mean())
        .sum::<f64>()
        / grand_n;
    let ssb: f64 = vars
        .iter()
        .map(|v| {
            let d = v.mean() - grand_mean;
            v.count() as f64 * d * d
        })
        .sum();
    let ssw: f64 = vars
        .iter()
        .map(|v| (v.count() as f64 - 1.0) * v.var(Ddof::Sample))
        .sum();
    (grand_n, ssb, ssw)
}

/// The hypothesis of a [`Groups`] fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
    // The NaN-cleaned values of every group in argument order, and the group
    // sizes; kept for the label-shuffle permutation null.
    values: Vec<f64>,
    sizes: Vec<usize>,
    grand_n: f64,
    ssb: f64,
    ssw: f64,
}

impl Groups {
    /// Fit `groups`, one slice per group (NaN dropped in each).
    ///
    /// SSB = Σ nᵢ(meanᵢ − grand mean)², SSW = Σ (nᵢ − 1)·varᵢ (var ddof 1).
    ///
    /// # Errors
    /// [`StatError::TooFewObservations`] for fewer than 2 groups or a group
    /// with fewer than 2 finite values; [`StatError::EmptyInput`] /
    /// [`StatError::AllNaN`] for an empty or all-NaN group.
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
            let (v, s) = checked_variance(g)?;
            sizes.push(v.len());
            values.extend_from_slice(&v);
            vars.push(s);
        }
        let (grand_n, ssb, ssw) = sums_of_squares(&vars);
        Ok(Groups {
            values,
            sizes,
            grand_n,
            ssb,
            ssw,
        })
    }

    fn dfs(&self) -> (f64, f64) {
        let k = self.sizes.len() as f64;
        (k - 1.0, self.grand_n - k)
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
            Method::Analytic => Ok(analytic(f, d1, Some(d2), f_sf(f, d1, d2), side)),
            Method::Permutation { n_perm, seed } => {
                perm::check(n_perm, self.values.len() as u64)?;
                let stat = self.shuffle_stat(seed);
                perm::result(f, d1, Some(d2), side, n_perm, false, stat)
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
            let (_, ssb, ssw) = sums_of_squares(&vars);
            (ssb / d1) / (ssw / d2)
        }
    }

    /// No confidence interval exists for the omnibus test.
    ///
    /// # Errors
    /// Always [`StatError::DomainError`].
    pub fn ci(&self, h: GroupsH, level: f64) -> Result<Ci, StatError> {
        let _ = (h, level);
        Err(StatError::DomainError(
            "the omnibus test has no confidence interval",
        ))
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
