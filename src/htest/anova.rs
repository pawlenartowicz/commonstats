//! One-way ANOVA ([`Groups`]) and the F tails it shares with the
//! variance-ratio test. Group stats from Variance; p via beta_reg.
use crate::Sidedness;
use crate::accum::moments::Variance;
use crate::dd::{dd_add, dd_div, dd_i128, dd_mul};
use crate::descriptive::{Ddof, need_n, need_one};
use crate::error::StatError;
use crate::htest::perm::{Exact, Null};
use crate::htest::result::{
    EffectKind, EffectSize, Method, TestResult, analytic, effect, two_sided_only,
};
use crate::htest::scale::{in_range, scale_down, scale_exp};
use crate::htest::steps::{exact_sum, from_first, max_abs, sums_fit, whole_steps};
use crate::htest::tails::f_sf;
use crate::math;
use crate::{htest::perm, resample::draw_split};
use alloc::borrow::Cow;
use alloc::vec::Vec;

/// `(SSB, SSW)` of groups with moments `vars`, summed in slice order:
/// SSB = Σ nᵢ(meanᵢ − grand mean)², SSW = Σ of the squared deviations from the
/// group means, 0 for a group of one value.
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
    let ssw: f64 = vars.iter().map(|v| v.m2).sum();
    (ssb, ssw)
}

/// The hypothesis of a [`Groups`] fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum GroupsH {
    /// All group means are equal (one-way ANOVA F).
    #[doc(alias("aov", "oneway.test", "f_oneway"))]
    Omnibus,
}

/// k independent groups, fitted once for the one-way ANOVA F-test and its
/// effect sizes.
///
/// ```
/// use commonstats::{EffectKind, Groups, GroupsH, Method, Sidedness};
/// let g: [&[f64]; 3] = [&[89., 88., 97., 92.], &[84., 79., 81., 83.], &[91., 95., 94., 88.]];
/// let f = Groups::fit(&g).unwrap();
/// let r = f.test(GroupsH::Omnibus, Sidedness::TwoSided, Method::Analytic).unwrap();
/// assert!(r.p_value < 0.01);
/// let w2 = f.effect_size(GroupsH::Omnibus, EffectKind::OmegaSquared).unwrap();
/// assert!(w2.value > 0.0);
/// ```
#[derive(Debug, Clone)]
pub struct Groups {
    // The values of every group in argument order, scaled by 2^-scale_exp, and
    // the group sizes; kept for the label-shuffle permutation null.
    values: Vec<f64>,
    scale_exp: i32,
    sizes: Vec<usize>,
    ssb: f64,
    ssw: f64,
}

impl Groups {
    /// Fit `groups`, one slice per group.
    ///
    /// SSB = Σ nᵢ(meanᵢ − grand mean)², SSW = Σ (nᵢ − 1)·varᵢ (var ddof 1). A
    /// group of one value adds nothing to SSW.
    ///
    /// NaN in any group propagates: F, p and the effect sizes are NaN (omit
    /// with [`crate::nan::complete`] per group first); a ±inf value gives NaN
    /// too. Without spread in every group, F is NaN when all means are equal
    /// (0/0) and +inf with p = 0 otherwise.
    ///
    /// # Errors
    /// [`StatError::TooFewObservations`] for fewer than 2 groups, or when every
    /// group has one value; [`StatError::EmptyInput`] for an empty group.
    pub fn fit(groups: &[&[f64]]) -> Result<Groups, StatError> {
        need_n(2, groups.len())?;
        let mut values = Vec::with_capacity(groups.iter().map(|g| g.len()).sum());
        let mut sizes = Vec::with_capacity(groups.len());
        let mut vars = Vec::with_capacity(groups.len());
        for g in groups {
            need_one(g)?;
            sizes.push(g.len());
            vars.push(Variance::two_pass(g));
            values.extend_from_slice(g);
        }
        // SSW needs a df.
        need_n(groups.len() + 1, values.len())?;
        let (mut ssb, mut ssw) = sums_of_squares(&vars);
        // A group of one value has no variance to be out of range.
        let ok = (vars.iter()).all(|v| v.count() == 1 || in_range(v.var(Ddof::Sample)))
            && in_range(ssw)
            && (ssb == 0.0 || in_range(ssb));
        let mut k = 0;
        if !ok {
            // One power of two for all groups; F and the effect sizes don't depend on it.
            k = scale_exp(&[&values]);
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
            scale_exp: k,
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
    /// `Some(d2)`, d2 = N − k, p the upper F tail. `TwoSided` is the only side:
    /// any difference between the means.
    ///
    /// Matches `scipy.stats.f_oneway` and R `oneway.test(var.equal = TRUE)`
    /// (`tests/fixtures/anova.json`). `oneway.test` rejects a group of one value;
    /// SciPy and R `aov` take it.
    ///
    /// Under `Method::Permutation`: the values of all
    /// groups, in argument order, are pooled and shuffled, the groups refilled
    /// in argument order with their sizes, and each draw's F is that of the
    /// regrouped values. Checked against a per-draw replay of the published
    /// stream (`tests/fixtures/htest_perm.json`).
    ///
    /// # Errors
    /// [`StatError::Unsupported`] for a `side` other than `TwoSided`. Under
    /// `Permutation`: [`StatError::DomainError`] when `n_perm` is 0, and
    /// [`StatError::TooLarge`] when it is above `u32::MAX` or its draws do not
    /// fit in memory.
    pub fn test(
        &self,
        h: GroupsH,
        side: Sidedness,
        method: Method,
    ) -> Result<TestResult, StatError> {
        let GroupsH::Omnibus = h;
        two_sided_only(side)?;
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
    /// of the shuffled pool, in whole numbers of their step where they have one
    /// ([`whole_steps`]). Each group is summed in pooled order, and the groups
    /// enter SSB and SSW in the order of their first value in the pool, not by
    /// label. That is the argument order for draw 0, which gives the analytic F,
    /// bit for bit where the values have no step.
    ///
    /// Bound on the rounding:
    /// `4ε·(M/s·(2√(F·N/d1) + 2F) + N/d1·ε·(M/s)² + k·F)`, `M` the largest value
    /// and `s² = SSW/d2`: each mean is off by about ε·M, and s by as much; the k
    /// groups are summed one by one. No shuffle changes SSB + SSW, so F is an increasing
    /// function of `Σ (N·S_g − n_g·S)²/n_g`, `S` the sums.
    pub(super) fn shuffle_stat(&self, seed: u64) -> impl FnMut(u64, &mut Null) + '_ {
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
        let given: Cow<[f64]> = if self.scale_exp == 0 {
            Cow::Borrowed(&self.values)
        } else {
            let back = |&x: &f64| libm::scalbn(x, self.scale_exp);
            self.values.iter().map(back).collect()
        };
        let steps = whole_steps(given.iter()).map(|mut k| {
            from_first(&mut k);
            k
        });
        let whole = steps.is_some();
        let values = steps.map_or(Cow::Borrowed(&self.values[..]), Cow::Owned);
        let max = max_abs(&values);
        let whole = whole && sums_fit(n, max);
        let total = if whole { exact_sum(&values) } else { 0 };
        let share = n as f64 / d1;
        move |d, null| {
            // The order within the first group is not read.
            draw_split(n, self.sizes[0], d, seed, &mut idx).expect("buffer of length n ≤ u32::MAX");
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
            for (&g, &x) in label.iter().zip(values.iter()) {
                let r = rank[g];
                buf[end[r]] = x;
                end[r] += 1;
            }
            for (v, (&s, &e)) in vars.iter_mut().zip(start.iter().zip(&end)) {
                *v = Variance::two_pass(&buf[s..e]);
            }
            let (ssb, ssw) = sums_of_squares(&vars);
            let f = (ssb / d1) / (ssw / d2);
            let m = max / math::sqrt(ssw / d2);
            let part = 2.0 * m * math::sqrt(f * share) + share * f64::EPSILON * m * m;
            let abs = 4.0 * f64::EPSILON * part;
            let rel = 4.0 * f64::EPSILON * (2.0 * m + k as f64);
            null.push_ratio(f, (abs, rel), || {
                whole.then(|| {
                    let mut num = (0.0, 0.0);
                    for (&s, &e) in start.iter().zip(&end) {
                        let size = (e - s) as i128;
                        let dev = dd_i128(n as i128 * exact_sum(&buf[s..e]) - size * total);
                        num = dd_add(num, dd_div(dd_mul(dev, dev), dd_i128(size)));
                    }
                    Exact {
                        num,
                        den: (1.0, 0.0),
                    }
                })
            });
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
    /// [`StatError::Unsupported`] for any other kind.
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
