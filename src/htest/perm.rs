//! The permutation p-value shared by every fit: draw count checks, the null
//! with its ties settled, and the count of draws at least as extreme as the
//! observed one.
use crate::Sidedness;
use crate::dd::{Dd, dd_add, dd_i128, dd_mul, dd_neg};
use crate::error::StatError;
use crate::htest::result::{PermInfo, TestResult};
use crate::math;
use alloc::vec::Vec;
use core::cmp::Ordering;

/// `DomainError` for `n_perm = 0`; `TooLarge` for `n_perm` above `u32::MAX` or
/// `n` shuffled units past the `u32` indices of the draws.
pub(crate) fn check(n_perm: u64, n: u64) -> Result<(), StatError> {
    const RANGE: &str = "permutation: n_perm must be in 1..=u32::MAX";
    if n_perm == 0 {
        return Err(StatError::DomainError(RANGE));
    }
    if n_perm > u64::from(u32::MAX) {
        return Err(StatError::TooLarge(RANGE));
    }
    if u32::try_from(n).is_err() {
        return Err(StatError::TooLarge(
            "permutation: more than u32::MAX units to shuffle",
        ));
    }
    Ok(())
}

/// A statistic in exact terms: `num / den` with `den ≥ 0`, an increasing
/// function of T with the sign of T that is the same on every draw, for t
/// often `t·|t|`.
#[derive(Clone, Copy)]
pub(crate) struct Exact {
    pub num: Dd,
    pub den: Dd,
}

impl Exact {
    /// The whole number `num`, over 1.
    pub(crate) fn whole(num: i128) -> Self {
        Exact {
            num: dd_i128(num),
            den: (1.0, 0.0),
        }
    }

    /// `num·|num| / den`: t² with the sign of t.
    pub(crate) fn signed_square(num: i128, den: Dd) -> Self {
        let n = dd_i128(num);
        let abs = if n.0 < 0.0 { dd_neg(n) } else { n };
        Exact {
            num: dd_mul(n, abs),
            den,
        }
    }

    /// As `side` tests it, larger more extreme.
    fn orient(self, side: Sidedness) -> Self {
        let negate = match side {
            Sidedness::Greater => false,
            Sidedness::Less => true,
            Sidedness::TwoSided => self.num.0 < 0.0,
        };
        Exact {
            num: if negate { dd_neg(self.num) } else { self.num },
            ..self
        }
    }

    /// `self` against `o`, by cross products in double-double. They carry
    /// about 1e-31 of rounding, so a relative difference of 1e-28 is a tie.
    fn compare(self, o: Self) -> Ordering {
        let (l, r) = (dd_mul(self.num, o.den), dd_mul(o.num, self.den));
        let d = dd_add(l, dd_neg(r)).0;
        if math::fabs(d) <= 1e-28 * math::fabs(r.0) {
            Ordering::Equal
        } else {
            d.total_cmp(&0.0)
        }
    }
}

/// The largest f64 below a finite `t`.
fn next_below(t: f64) -> f64 {
    if t == 0.0 {
        -f64::from_bits(1)
    } else if t > 0.0 {
        f64::from_bits(t.to_bits() - 1)
    } else {
        f64::from_bits(t.to_bits() + 1)
    }
}

/// The null as it is drawn: every statistic oriented by the side, and each
/// draw settled against draw 0, the observed data.
///
/// A computed `T_d` is off by at most its `err`. So `T_d` and `T_0` further
/// apart than `err_d + err_0` are in the right order. Closer ones are compared
/// by their exact values, or tie where the data have none.
pub(crate) struct Null {
    side: Sidedness,
    t: Vec<f64>,
    err: Vec<f64>,
    /// `err` and the exact value of draw 0.
    first: (f64, Option<Exact>),
}

impl Null {
    fn new(side: Sidedness, b: u64) -> Result<Self, StatError> {
        let reserved = || {
            let mut v = Vec::new();
            v.try_reserve_exact(b as usize).map_err(|_| {
                StatError::TooLarge("permutation: n_perm draws do not fit in memory")
            })?;
            Ok(v)
        };
        Ok(Null {
            side,
            t: reserved()?,
            err: reserved()?,
            first: (0.0, None),
        })
    }

    /// Store the next draw: `t` as computed, a bound `err` on its rounding, and
    /// its exact value, asked for only where the bound does not decide.
    ///
    /// A tie is stored as `T_0`, and a draw exactly below `T_0` strictly below
    /// it. Its stored error is what the exact comparison leaves: less than the
    /// distance to `T_0`, and 0 for a tie.
    pub(crate) fn push(&mut self, t: f64, err: f64, exact: impl FnOnce() -> Option<Exact>) {
        self.push_ratio(t, (err, 0.0), exact);
    }

    /// [`Null::push`] for a ratio: `abs` bounds the rounding of T that comes
    /// from its numerator, and `rel` that of its denominator, as a share of it.
    ///
    /// The two add up to `abs + rel·|T|` away from 0. Towards 0 a denominator
    /// larger by the share `rel` leaves `(|T| − abs)/(1 + rel)`, so T keeps its
    /// sign however large `rel` is: groups whose spread is all rounding still
    /// differ. Only a `T_0` too high or a `T_d` too low hides a tie, which gives
    /// the direction.
    pub(crate) fn push_ratio(
        &mut self,
        t: f64,
        (abs, rel): (f64, f64),
        exact: impl FnOnce() -> Option<Exact>,
    ) {
        let mut t = self.side.orient(t);
        let towards_0 = if self.t.is_empty() { t } else { -t };
        let mut err = if t.is_finite() {
            let share = if towards_0 > abs { 1.0 + rel } else { 1.0 };
            (abs + rel * math::fabs(t)) / share
        } else {
            0.0
        };
        let Some(&t0) = self.t.first() else {
            self.first = (err, exact().map(|e| e.orient(self.side)));
            self.t.push(t);
            self.err.push(0.0);
            return;
        };
        let (err0, exact0) = self.first;
        let decided = math::fabs(t - t0) > err + err0;
        if t.is_finite() && t0.is_finite() && !decided {
            let order = exact0.and_then(|e0| Some(exact()?.orient(self.side).compare(e0)));
            t = match order.unwrap_or(Ordering::Equal) {
                Ordering::Less => t.min(next_below(t0)),
                Ordering::Equal => t0,
                Ordering::Greater => t.max(t0),
            };
            err = err.min(0.25 * math::fabs(t - t0));
        }
        self.t.push(t);
        self.err.push(err);
    }
}

/// Bounds on the rounding of `t = b·√(df/(1 − b²))`, for [`Null::push_ratio`],
/// when `b`, a correlation, is off by at most `eta`. `1 − b²` is formed by
/// subtraction above `direct`, which passes on the whole error of b², and from
/// the residuals below it.
pub(crate) fn t_err(t: f64, df: f64, eta: f64, direct: f64) -> (f64, f64) {
    let u = 1.0 / (1.0 + t * t / df);
    let (b, root) = (math::sqrt(1.0 - u), math::sqrt(u));
    let rel = share_err(b, u, eta, direct) / (2.0 * u);
    (math::sqrt(df) * eta / root, rel)
}

/// Bounds on the rounding of `F = (b²/k)/((1 − b²)/df)`, for
/// [`Null::push_ratio`], when `b`, a multiple correlation, is off by at most
/// `eta` (`direct` as in [`t_err`]).
pub(crate) fn f_err(f: f64, k: f64, df: f64, eta: f64, direct: f64) -> (f64, f64) {
    let u = 1.0 / (1.0 + f * k / df);
    let b = math::sqrt(1.0 - u);
    let abs = df / k * (2.0 * b * eta + eta * eta) / u;
    (abs, share_err(b, u, eta, direct) / u)
}

/// Bound on the error of `1 − b²`, whose value is `u` (see [`t_err`]).
fn share_err(b: f64, u: f64, eta: f64, direct: f64) -> f64 {
    let factor = if u > direct { b } else { math::sqrt(u) };
    2.0 * factor * eta + eta * eta
}

/// The permutation result: `statistic`, `df` and `df2` are the analytic
/// test's; `stat(d, null)` pushes the statistic of draw `d`, for `d` in `0..b`,
/// draw 0 the observed data. p = `#{d : T_d ≥ T_0} / b`, ties as [`Null`]
/// settles them.
///
/// The count takes every draw not below `T_0`: `T_d ≥ T_0` on numbers, and a
/// NaN draw (a failed draw: no spread, 0/0, or a degenerate OLS design) counts
/// as extreme, which keeps the p conservative; a NaN observed statistic gives
/// p = NaN. Failed draws are counted in `PermInfo::failed` and enter `null_max`
/// as +∞.
///
/// `TooLarge` when the `b` values of the null and their errors cannot be
/// reserved: on wasm32 above about 2²⁷ draws, and wherever the allocator
/// refuses.
pub(crate) fn result(
    statistic: f64,
    df: Option<f64>,
    df2: Option<f64>,
    side: Sidedness,
    b: u64,
    exact: bool,
    mut stat: impl FnMut(u64, &mut Null),
) -> Result<TestResult, StatError> {
    let mut null = Null::new(side, b)?;
    (0..b).for_each(|d| stat(d, &mut null));
    let Null {
        t: null,
        err: null_err,
        ..
    } = null;
    let t0 = null[0];
    let mut count = 1u64;
    let mut failed = 0u64;
    let mut null_max = f64::NEG_INFINITY;
    for &t in &null[1..] {
        if t.partial_cmp(&t0) != Some(Ordering::Less) {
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
        p_value: if t0.is_nan() {
            f64::NAN
        } else {
            count as f64 / b as f64
        },
        side,
        perm: Some(PermInfo {
            n_draws: b,
            exact,
            null_max,
            failed,
            null,
            null_err,
        }),
        rank_method: None,
    })
}

#[cfg(test)]
mod tests {
    use super::{Exact, Null};
    use crate::htest::TestResult;
    use crate::htest::{
        Bivariate, BivariateH, CorMethod, Groups, GroupsH, Method, OneSample, OneSampleH,
        RankMethod, Table, TableH, TableMethod, TwoSample, TwoSampleH, VarAssumption,
    };
    use crate::resample::min_p_value;
    use crate::{Sidedness, StatError, math};
    use alloc::vec::Vec;

    /// Draw 0 as the statistic pushes it, tested upward.
    fn first(mut stat: impl FnMut(u64, &mut Null)) -> f64 {
        let mut null = Null::new(Sidedness::Greater, 1).unwrap();
        stat(0, &mut null);
        null.t[0]
    }

    // Draw 0 of every per-draw statistic is the analytic statistic, bit for
    // bit on data without a step (logs), so a permutation test and the analytic
    // one test the same number.
    #[test]
    fn draw_zero_is_the_analytic_statistic() -> Result<(), StatError> {
        let an = Method::Analytic;
        let up = Sidedness::Greater;
        let a = [1.36, 0.28, 2.32, 8.41, 0.63, 5.58, 1.28, 0.39].map(math::log);
        let b = [3.22, 0.49, 1.34, 6.96, 1.52, 2.29, 0.69, 0.23, 1.93].map(math::log);
        let mut checks = Vec::new();

        let one = OneSample::fit(&a)?;
        let h = OneSampleH::Mean { mu0: 0.0 };
        checks.push((first(one.flip_stat(0.0, 1, false)), one.test(h, up, an)?));
        let paired = OneSample::fit_paired(&a, &b[..8])?;
        checks.push((
            first(paired.flip_stat(0.0, 1, true)),
            paired.test(h, up, an)?,
        ));
        let two = TwoSample::fit(&a, &b)?;
        for var in [VarAssumption::Equal, VarAssumption::Welch] {
            let h = TwoSampleH::Mean { var };
            checks.push((first(two.shuffle_stat(var, 1)), two.test(h, up, an)?));
        }
        // The rank-sum draw statistic is the centred U − nA·nB/2.
        let mut rs = two.test(
            TwoSampleH::Rank {
                method: RankMethod::MannWhitney,
            },
            up,
            an,
        )?;
        rs.statistic -= (a.len() * b.len()) as f64 / 2.0;
        checks.push((first(two.rank_shuffle_stat(&two.pooled_ranks().0, 1)), rs));
        checks.push((
            first(two.bm_shuffle_stat(two.pooled_order(), 1)),
            two.test(
                TwoSampleH::Rank {
                    method: RankMethod::BrunnerMunzel,
                },
                up,
                an,
            )?,
        ));
        checks.push((
            first(two.ks_shuffle_stat(two.pooled_order(), Sidedness::TwoSided, 1)),
            two.test(TwoSampleH::KolmogorovSmirnov, Sidedness::TwoSided, an)?,
        ));
        checks.push((
            first(two.ad_shuffle_stat(two.pooled_order(), 1)),
            two.test(TwoSampleH::AndersonDarling, Sidedness::TwoSided, an)?,
        ));
        let groups = Groups::fit(&[&a[..3], &b, &a[3..]])?;
        checks.push((
            first(groups.shuffle_stat(1)),
            groups.test(GroupsH::Omnibus, Sidedness::TwoSided, an)?,
        ));
        for method in [CorMethod::Pearson, CorMethod::Spearman, CorMethod::Kendall] {
            let cor = Bivariate::fit(&a, &b[..8], method)?;
            checks.push((
                first(cor.shuffle_stat(1)),
                cor.test(BivariateH::Zero, up, an)?,
            ));
        }
        let table = Table::fit(&[&[7.0, 2.0, 3.0], &[2.0, 9.0, 4.0]])?;
        checks.push((
            first(table.shuffle_stat(1)),
            table.test(
                TableH::Independence {
                    method: TableMethod::ChiSq,
                },
                Sidedness::TwoSided,
                an,
            )?,
        ));

        for (i, (t0, r)) in checks.iter().enumerate() {
            assert_eq!(t0.to_bits(), r.statistic.to_bits(), "fit {i}");
        }
        assert_eq!(checks.len(), 13);
        Ok(())
    }

    /// The result of `draws` with the errors `err`, compared upward or as
    /// `side`, with the exact values `exact` (whole numbers).
    fn of(side: Sidedness, draws: &[f64], err: f64, exact: Option<&[i128]>) -> TestResult {
        super::result(
            draws[0],
            None,
            None,
            side,
            draws.len() as u64,
            false,
            |d, null| {
                let d = d as usize;
                null.push(draws[d], err, || exact.map(|k| Exact::whole(k[d])));
            },
        )
        .unwrap()
    }

    // A failed draw counts as extreme in p, makes `null_max` +∞ and stays NaN
    // in the null; one draw leaves `null_max` at −∞.
    #[test]
    fn null_keeps_every_draw() {
        let r = of(Sidedness::Less, &[-2.0, f64::NAN, -1.0, -3.0], 0.0, None);
        let info = r.perm.unwrap();
        assert_eq!(r.p_value, 0.75);
        assert_eq!((info.failed, info.null_max), (1, f64::INFINITY));
        assert_eq!(info.null.len(), 4);
        assert!(info.null[1].is_nan());
        assert_eq!([info.null[0], info.null[2], info.null[3]], [2.0, 1.0, 3.0]);

        let r = of(Sidedness::TwoSided, &[-2.0], 0.0, None);
        let info = r.perm.unwrap();
        assert_eq!((r.p_value, info.null_max), (1.0, f64::NEG_INFINITY));
        assert_eq!(info.null, [2.0]);
    }

    // Draws within the sum of the two errors tie, or are settled by their exact
    // values; the stored null and errors give the same p. An infinite T_0 ties
    // only with itself.
    #[test]
    fn ties_follow_the_errors_and_the_exact_values() -> Result<(), StatError> {
        let inf = f64::INFINITY;
        let p = |side, draws: &[f64], err, exact: Option<&[i128]>| -> Result<f64, StatError> {
            let r = of(side, draws, err, exact);
            let info = r.perm.unwrap();
            let q = min_p_value(&[&info.null], Some(&[&info.null_err]))?;
            assert_eq!(q, r.p_value);
            let plain = info.null.iter().filter(|&&t| t >= info.null[0]).count();
            assert_eq!(plain as f64 / draws.len() as f64, r.p_value);
            Ok(r.p_value)
        };
        // 0.75 − 1e-9 is inside the errors, 0.75 − 1e-4 is not.
        let t = [0.75, 0.75 - 1e-9, 0.75 - 1e-4, 0.0];
        assert_eq!(p(Sidedness::Greater, &t, 1e-9, None)?, 0.5);
        assert_eq!(p(Sidedness::Less, &t.map(|t| -t), 1e-9, None)?, 0.5);
        assert_eq!(
            p(Sidedness::TwoSided, &[t[0], -t[1], -t[2], 0.0], 1e-9, None)?,
            0.5
        );
        assert_eq!(p(Sidedness::Greater, &t, 1e-10, None)?, 0.25);
        // One f64 for four exact values: a tie, one below, one above.
        for (side, share) in [
            (Sidedness::Greater, 0.75),
            (Sidedness::Less, 0.75),
            (Sidedness::TwoSided, 0.75),
        ] {
            for s in [1, -1] {
                let k = [5, 5, 4, 6].map(|k| k * s);
                assert_eq!(p(side, &[s as f64; 4], 1e-9, Some(&k))?, share);
            }
        }
        assert_eq!(
            p(
                Sidedness::TwoSided,
                &[1.0, -1.0, -1.0],
                1e-9,
                Some(&[5, -5, -4])
            )?,
            2.0 / 3.0
        );
        assert_eq!(
            p(Sidedness::Greater, &[0.0; 3], 1e-9, Some(&[0, 0, -1]))?,
            2.0 / 3.0
        );
        assert_eq!(
            p(Sidedness::Greater, &[inf, 1e300, inf, -inf], 1.0, None)?,
            0.5
        );
        assert_eq!(
            p(Sidedness::Greater, &[-inf, -1e300, 0.0, -inf], 1.0, None)?,
            1.0
        );
        Ok(())
    }
}
