//! The permutation p-value shared by every fit: draw count checks and the
//! count of draws at least as extreme as the observed one.
use crate::Sidedness;
use crate::error::StatError;
use crate::htest::result::{PermInfo, TestResult};
use crate::math;
use alloc::vec::Vec;

/// `DomainError` unless `1 ≤ n_perm ≤ u32::MAX` and the `n` shuffled units fit
/// the `u32` indices of the draws.
pub(crate) fn check(n_perm: u64, n: u64) -> Result<(), StatError> {
    if n_perm == 0 || n_perm > u64::from(u32::MAX) {
        return Err(StatError::DomainError(
            "permutation: n_perm must be in 1..=u32::MAX",
        ));
    }
    if u32::try_from(n).is_err() {
        return Err(StatError::DomainError(
            "permutation: more than u32::MAX units to shuffle",
        ));
    }
    Ok(())
}

/// The statistic as the side tests it: itself, its negation or its absolute
/// value (neurostats's `Tail`).
fn oriented(t: f64, side: Sidedness) -> f64 {
    match side {
        Sidedness::Greater => t,
        Sidedness::Less => -t,
        Sidedness::TwoSided => math::fabs(t),
    }
}

/// The permutation result: `statistic`, `df` and `df2` are the analytic
/// test's; `stat(d)` is the statistic of draw `d`, for `d` in `0..b`, draw 0
/// the observed data. p = `#{d : T_d ≥ T_0} / b`.
///
/// The count takes every draw not below `T_0`: `T_d ≥ T_0` on numbers, and a
/// NaN draw (a failed draw: no spread, 0/0, or a degenerate OLS design) counts
/// as extreme, which keeps the p conservative; a NaN observed statistic gives
/// p = 1. Failed draws are counted in `PermInfo::failed` and enter `null_max`
/// as +∞. Every oriented `T_d` is kept in `PermInfo::null`.
///
/// `DomainError` when the `b` values of the null cannot be reserved: on
/// wasm32 above about 2²⁸ draws, and wherever the allocator refuses.
pub(crate) fn result(
    statistic: f64,
    df: f64,
    df2: Option<f64>,
    side: Sidedness,
    b: u64,
    exact: bool,
    mut stat: impl FnMut(u64) -> f64,
) -> Result<TestResult, StatError> {
    let mut null = Vec::new();
    null.try_reserve_exact(b as usize)
        .map_err(|_| StatError::DomainError("permutation: n_perm draws do not fit in memory"))?;
    let t0 = oriented(stat(0), side);
    null.push(t0);
    let mut count = 1u64;
    let mut failed = 0u64;
    let mut null_max = f64::NEG_INFINITY;
    for d in 1..b {
        let t = oriented(stat(d), side);
        null.push(t);
        if t.partial_cmp(&t0) != Some(core::cmp::Ordering::Less) {
            count += 1;
        }
        if t.is_nan() {
            failed += 1;
            null_max = f64::INFINITY;
        } else {
            null_max = null_max.max(t);
        }
    }
    Ok(TestResult {
        statistic,
        df,
        df2,
        p_value: count as f64 / b as f64,
        side,
        perm: Some(PermInfo {
            n_draws: b,
            exact,
            null_max,
            failed,
            null,
        }),
    })
}

#[cfg(test)]
mod tests {
    use crate::htest::{
        Bivariate, BivariateH, CorMethod, Groups, GroupsH, Method, OneSample, OneSampleH, Table,
        TableH, TwoSample, TwoSampleH, VarAssumption,
    };
    use crate::{Sidedness, StatError};
    use alloc::vec::Vec;

    // Draw 0 of every per-draw statistic is the analytic statistic, bit for
    // bit, so the observed draw counts itself and nothing else drifts in.
    #[test]
    fn draw_zero_is_the_analytic_statistic() -> Result<(), StatError> {
        let an = Method::Analytic;
        let up = Sidedness::Greater;
        let a = [0.31, -1.27, 0.84, 2.13, -0.46, 1.72, 0.25, -0.93];
        let b = [1.17, -0.71, 0.29, 1.94, 0.42, 0.83, -0.37, -1.45, 0.66];
        let mut checks = Vec::new();

        let one = OneSample::fit(&a)?;
        let h = OneSampleH::Mean { mu0: 0.0 };
        checks.push((one.flip_stat(0.0, 1, false)(0), one.test(h, up, an)?));
        let paired = OneSample::fit_paired(&a, &b[..8])?;
        checks.push((paired.flip_stat(0.0, 1, true)(0), paired.test(h, up, an)?));
        let two = TwoSample::fit(&a, &b)?;
        for var in [VarAssumption::Equal, VarAssumption::Welch] {
            let h = TwoSampleH::MeanDiff { var };
            checks.push((two.shuffle_stat(var, 1)(0), two.test(h, up, an)?));
        }
        let groups = Groups::fit(&[&a[..3], &b, &a[3..]])?;
        checks.push((
            groups.shuffle_stat(1)(0),
            groups.test(GroupsH::Omnibus, up, an)?,
        ));
        let cor = Bivariate::fit(&a, &b[..8], CorMethod::Pearson)?;
        checks.push((cor.shuffle_stat(1)(0), cor.test(BivariateH::Zero, up, an)?));
        let table = Table::fit(&[&[7.0, 2.0, 3.0], &[2.0, 9.0, 4.0]])?;
        checks.push((
            table.shuffle_stat(1)(0),
            table.test(TableH::Independence, up, an)?,
        ));

        for (i, (t0, r)) in checks.iter().enumerate() {
            assert_eq!(t0.to_bits(), r.statistic.to_bits(), "fit {i}");
        }
        assert_eq!(checks.len(), 7);
        Ok(())
    }

    // A failed draw counts as extreme in p, makes `null_max` +∞ and stays NaN
    // in the null; one draw leaves `null_max` at −∞. `min_p_value` of the null
    // gives the same p.
    #[test]
    fn null_keeps_every_draw() -> Result<(), StatError> {
        let draws = [2.0, f64::NAN, 1.0, 3.0];
        let r = super::result(2.0, 1.0, None, Sidedness::Less, 4, false, |d| {
            -draws[d as usize]
        })?;
        let info = r.perm.as_ref().unwrap();
        assert_eq!(r.p_value, 0.75);
        assert_eq!((info.failed, info.null_max), (1, f64::INFINITY));
        assert_eq!(info.null.len(), 4);
        assert!(info.null[1].is_nan());
        assert_eq!([info.null[0], info.null[2], info.null[3]], [2.0, 1.0, 3.0]);
        assert_eq!(crate::resample::min_p_value(&[&info.null])?, 0.75);

        let r = super::result(2.0, 1.0, None, Sidedness::TwoSided, 1, false, |_| -2.0)?;
        let info = r.perm.unwrap();
        assert_eq!((r.p_value, info.null_max), (1.0, f64::NEG_INFINITY));
        assert_eq!(info.null, [2.0]);
        Ok(())
    }
}
