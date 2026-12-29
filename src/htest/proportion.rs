//! A single proportion ([`Proportion`]): the exact binomial test with the
//! Clopper–Pearson CI, or the score test with the Wilson CI.
use crate::Sidedness;
use crate::dd::two_prod;
use crate::error::{StatError, check_prob};
use crate::htest::ci::{check_level, z_crit};
use crate::htest::result::{
    Ci, EffectKind, EffectSize, Method, TestResult, analytic, check_h, effect, no_scheme,
};
use crate::htest::tails::{normal_p, side_p};
use crate::math::{self, MAX_EXACT_INT};
use crate::special::incomplete::NO_CONST;
use crate::special::inverse::{inv_beta_reg, inv_beta_reg_upper};
use crate::special::masses;

/// `(P(X ≤ k), P(X > k))` for X ~ Binomial(n, p), any integer `k`, the smaller
/// tail evaluated directly (`special::masses::binom_tails`).
fn binom_tails(k: f64, n: f64, p: f64) -> (f64, f64) {
    if k < 0.0 {
        return (0.0, 1.0);
    }
    if k >= n {
        return (1.0, 0.0);
    }
    masses::binom_tails(k, n - k, p)
}

/// The score statistic (x − n·p0)/√(n·p0·(1 − p0)), its numerator moved `shift`
/// towards 0 but not past it, as R `prop.test`. At p0 = 0 or 1 it is 0 or ±∞.
fn score(x: f64, n: f64, p0: f64, shift: f64) -> f64 {
    // The product in two parts: rounded, it costs digits of a small difference.
    let (mean, low) = two_prod(n, p0);
    let diff = (x - mean) - low;
    let size = math::fabs(diff) - shift;
    if size > 0.0 {
        size.copysign(diff) / math::sqrt(mean * (1.0 - p0))
    } else {
        0.0
    }
}

/// Ends of the Clopper–Pearson interval ([`Proportion::ci`]).
fn clopper_pearson(x: f64, misses: f64, level: f64) -> (f64, f64) {
    let tail = 0.5 * (1.0 - level);
    let lower = if x == 0.0 {
        0.0
    } else {
        inv_beta_reg(x, misses + 1.0, tail)
    };
    let upper = if misses == 0.0 {
        1.0
    } else {
        inv_beta_reg_upper(NO_CONST, x + 1.0, misses, tail)
    };
    // At a tiny level and huge counts the two are within an ulp, and rounding can swap them.
    (lower.min(upper), upper)
}

/// Ends of the Wilson interval ([`Proportion::ci`]), each from a count of its own:
/// `x − shift` and `x + shift`. They are the lower root of
/// (n + z²)·p² − (2x + z²)·p + x²/n for the first and the upper root for the second.
/// The lower one is taken from the product of the roots, so a small end is not a
/// difference of near-equal numbers.
fn wilson(x: f64, misses: f64, level: f64, shift: f64) -> (f64, f64) {
    let n = x + misses;
    let z = z_crit(level);
    let z2 = z * z;
    // (n + z²)·p for the upper root p.
    let q = |x: f64, misses: f64| x + 0.5 * z2 + z * math::sqrt(x * (misses / n) + 0.25 * z2);
    let lower = if x == 0.0 {
        0.0
    } else {
        let x = x - shift;
        x / n * (x / q(x, misses + shift))
    };
    let upper = if misses == 0.0 {
        1.0
    } else {
        q(x + shift, misses - shift) / (n + z2)
    };
    (lower, upper)
}

/// How [`Proportion::test`] and [`Proportion::ci`] are computed.
///
/// Given the same method they agree: the two-sided p is below 1 − level exactly
/// where the interval leaves out `p0`. Coverage below is the exact binomial
/// coverage of the 95% interval.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ProportionMethod {
    /// The exact binomial test, two-sided twice the smaller tail, and the
    /// Clopper–Pearson interval: coverage at least the level for every n and true
    /// proportion. The interval and the one-sided p match R `binom.test`, whose
    /// two-sided p sums the outcomes no more likely than x instead: it differs
    /// unless p0 = ½, and can disagree with its own interval.
    #[default]
    #[doc(alias = "ClopperPearson")]
    Exact,
    /// The score test and Wilson's interval, without continuity correction:
    /// coverage near the level on average, and an interval narrower than that of
    /// [`Self::Exact`] (by 14% at n = 10, 6% at n = 100). For fewer than about 10
    /// expected successes or failures the coverage can fall well below the level,
    /// to 84% at 0.2 expected, whatever n is, and a small p can be far too small.
    /// Matches R `prop.test(correct = FALSE)`.
    Wilson,
    /// The score test and Wilson's interval with continuity correction: `lower` is
    /// the Wilson end for x − ½ successes and `upper` the one for x + ½ (Newcombe
    /// 1998, method 4). About as wide as [`Self::Exact`] at a fraction of its cost.
    /// The lowest coverage measured for n from 1 to 2000 is 94.5%; at level 0.99 it
    /// is 96.6%, where about 0.03 successes or failures are expected. For few
    /// expected successes or failures a small p can be far too small: 2e-17 for
    /// 10 of 1000 at p0 = 0.001, where the exact one is 2e-7. Matches R
    /// `prop.test`, whose interval however weakens the correction where x is
    /// within ½ of n·p0.
    WilsonCorr,
}

/// The hypothesis of a [`Proportion`] fit.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum ProportionH {
    /// The success probability is `p0`. `Greater` is the alternative `p > p0`.
    #[doc(alias("binom.test", "binomtest"))]
    Rate {
        /// The success probability under the null hypothesis, in [0, 1].
        p0: f64,
        /// The method of the test and of the interval. The effect size does not
        /// use it.
        method: ProportionMethod,
    },
}

/// A count of successes in independent trials, fitted once for the test of a
/// rate, the CI and the difference `p̂ − p0`.
///
/// ```
/// use commonstats::{Method, Proportion, ProportionH, ProportionMethod, Sidedness};
/// let f = Proportion::fit(7, 20).unwrap();
/// let h = ProportionH::Rate { p0: 0.5, method: ProportionMethod::default() };
/// let r = f.test(h, Sidedness::TwoSided, Method::Analytic).unwrap();
/// // R: binom.test(7, 20, 0.5)$p.value
/// assert!((r.p_value - 0.263_175_964_355_468_75).abs() < 1e-14);
/// ```
#[derive(Debug, Clone)]
pub struct Proportion {
    successes: usize,
    n: usize,
}

impl Proportion {
    /// Fit `successes` of `n` trials.
    ///
    /// # Errors
    /// [`StatError::EmptyInput`] if `n == 0`; [`StatError::DomainError`] if
    /// `successes > n`.
    pub fn fit(successes: usize, n: usize) -> Result<Proportion, StatError> {
        if n == 0 {
            return Err(StatError::EmptyInput);
        }
        if successes > n {
            return Err(StatError::DomainError("Proportion: successes must be ≤ n"));
        }
        Ok(Proportion { successes, n })
    }

    /// Test of `p = p0` by the method `h` names ([`ProportionMethod`]).
    ///
    /// [`ProportionMethod::Exact`]: `statistic` = the success count x, `df` = n (the
    /// number of trials). `Greater`: P(X ≥ x); `Less`: P(X ≤ x); a small tail is
    /// computed directly, never as 1 minus the other. `TwoSided`: twice the smaller
    /// of the two, at most 1. At p0 = 0 or 1 the p of the degenerate distribution.
    ///
    /// [`ProportionMethod::Wilson`]: `statistic` = z = (x − n·p0)/√(n·p0·(1 − p0)),
    /// `df` = `None`, p from the normal distribution. R `prop.test` reports z².
    /// [`ProportionMethod::WilsonCorr`] first moves x by ½ towards n·p0, but not past
    /// it. At p0 = 0 or 1 z is 0 where x = n·p0 and ±∞ elsewhere.
    ///
    /// `n` is at most 2⁵³: above it neighbouring counts share one f64. Checked
    /// against R `binom.test` and `prop.test` (`tests/fixtures/htest_binom.json`).
    ///
    /// # Errors
    /// [`StatError::DomainError`] for a NaN `p0`;
    /// [`StatError::ProbabilityOutOfRange`] if `p0` ∉ [0, 1];
    /// [`StatError::TooLarge`] for `n` above 2⁵³; [`StatError::Unsupported`] for
    /// `Method::Permutation`: a single proportion has nothing to shuffle.
    pub fn test(
        &self,
        h: ProportionH,
        side: Sidedness,
        method: Method,
    ) -> Result<TestResult, StatError> {
        let ProportionH::Rate { p0, method: by } = h;
        check_h(p0)?;
        if method != Method::Analytic {
            return Err(no_scheme());
        }
        check_prob(p0)?;
        if self.n as u64 > MAX_EXACT_INT as u64 {
            return Err(StatError::TooLarge(
                "Proportion: the test needs n of at most 2^53",
            ));
        }
        let (x, n) = (self.successes as f64, self.n as f64);
        let shift = match by {
            ProportionMethod::Exact => {
                let less = || binom_tails(x, n, p0).0;
                let greater = || binom_tails(x - 1.0, n, p0).1;
                let p = side_p(side, x > n * p0, less, greater);
                return Ok(analytic(x, Some(n), None, p, side));
            }
            ProportionMethod::Wilson => 0.0,
            ProportionMethod::WilsonCorr => 0.5,
        };
        let z = score(x, n, p0, shift);
        Ok(analytic(z, None, None, normal_p(z, side), side))
    }

    /// Two-sided confidence interval of the proportion at coverage `level`,
    /// α = 1 − level, by the method `h` names ([`ProportionMethod`]). `lower` is 0 for
    /// no successes and `upper` is 1 when every trial succeeds. `p0` is not used,
    /// except that a NaN `p0` is refused. Counts above 2⁵³ are rounded to f64.
    ///
    /// [`ProportionMethod::Wilson`]: the `p` with (p̂ − p)² ≤ z²·p(1 − p)/n, z the
    /// normal 1 − α/2 quantile. [`ProportionMethod::WilsonCorr`] takes its `lower`
    /// at x − ½ successes and its `upper` at x + ½. The largest relative error
    /// measured is 1.3e-15, for `n` from 1 to 2⁶⁴ − 1 and levels from 1e-300 to
    /// 1 − 2⁻⁵³. Matches R
    /// `prop.test(x, n, conf.level = level, correct = FALSE)$conf.int`, with
    /// `correct = TRUE` for the corrected one.
    ///
    /// [`ProportionMethod::Exact`]: `lower` is the `p0` at which P(X ≥ x) = α/2,
    /// `upper` the one at which P(X ≤ x) = α/2, so the interval holds exactly the
    /// `p0` that neither one-sided [`Self::test`] rejects at α/2.
    /// The ends are Beta quantiles, `Beta(x, n − x + 1)` at α/2 and
    /// `Beta(x + 1, n − x)` at 1 − α/2, each a bounded search for any `n`. The
    /// largest relative error measured is 2.4e-15, over the same `n` and
    /// levels. Matches R
    /// `binom.test(x, n, conf.level = level)$conf.int`.
    ///
    /// All are checked against `tests/fixtures/htest_prop_ci.json`.
    ///
    /// # Errors
    /// [`StatError::DomainError`] for a NaN `p0`;
    /// [`StatError::ProbabilityOutOfRange`] if `level` ∉ (0, 1).
    pub fn ci(&self, h: ProportionH, level: f64) -> Result<Ci, StatError> {
        let ProportionH::Rate { p0, method } = h;
        check_h(p0)?;
        check_level(level)?;
        let x = self.successes as f64;
        let misses = (self.n - self.successes) as f64;
        let (lower, upper) = match method {
            ProportionMethod::WilsonCorr => wilson(x, misses, level, 0.5),
            ProportionMethod::Wilson => wilson(x, misses, level, 0.0),
            ProportionMethod::Exact => clopper_pearson(x, misses, level),
        };
        Ok(Ci {
            lower,
            upper,
            level,
        })
    }

    /// Effect size: [`EffectKind::Unstandardised`] (the `Default`) = p̂ − p0.
    ///
    /// # Errors
    /// [`StatError::DomainError`] for a NaN `p0`;
    /// [`StatError::Unsupported`] for any other kind;
    /// [`StatError::ProbabilityOutOfRange`] if `p0` ∉ [0, 1].
    pub fn effect_size(&self, h: ProportionH, kind: EffectKind) -> Result<EffectSize, StatError> {
        let ProportionH::Rate { p0, .. } = h;
        check_h(p0)?;
        check_prob(p0)?;
        let diff = self.successes as f64 / self.n as f64 - p0;
        effect(kind, EffectKind::Unstandardised, |k| {
            (k == EffectKind::Unstandardised).then_some(diff)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wilson_keeps_a_tiny_level() {
        // x = 0: upper = z²/(n + z²), z = √(π/2)·level for a tiny level.
        let (lower, upper) = wilson(0.0, 10.0, 1e-20, 0.0);
        let want = core::f64::consts::FRAC_PI_2 * 1e-40 / 10.0;
        assert!(lower == 0.0 && (upper / want - 1.0).abs() < 1e-14);
    }

    #[test]
    fn clopper_pearson_ends_stay_in_order() {
        let (lower, upper) =
            clopper_pearson(356_272_338_103_850_000.0, 471_084_838_316_939_140.0, 1e-9);
        assert!(lower <= upper);
    }

    #[test]
    fn test_and_ci_agree() {
        use ProportionMethod::{Exact, Wilson, WilsonCorr};
        for (n, level) in [(1, 0.95), (7, 0.9), (20, 0.95), (133, 0.99)] {
            for x in 0..=n {
                let f = Proportion::fit(x, n).unwrap();
                for method in [Exact, Wilson, WilsonCorr] {
                    for i in 0..=211 {
                        let p0 = f64::from(i) / 211.0;
                        let h = ProportionH::Rate { p0, method };
                        let ci = f.ci(h, level).unwrap();
                        let r = f.test(h, Sidedness::TwoSided, Method::Analytic).unwrap();
                        assert_eq!(
                            (ci.lower..=ci.upper).contains(&p0),
                            r.p_value >= 1.0 - level,
                            "{x} of {n}, {method:?}, p0 = {p0}: {ci:?} {}",
                            r.p_value
                        );
                    }
                }
            }
        }
    }
}
