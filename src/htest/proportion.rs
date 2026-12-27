//! A single proportion ([`Proportion`]): the exact binomial test and the Wald CI.
use crate::Sidedness;
use crate::error::{StatError, check_prob};
use crate::htest::ci::{check_level, z_crit};
use crate::htest::result::{
    Ci, EffectKind, EffectSize, Method, TestResult, analytic, check_h, effect, no_scheme,
};
use crate::math::{self, MAX_EXACT_INT};
use crate::special::masses;

/// The two-sided p counts a mass as no larger than the observed one up to this
/// factor, as R and SciPy, so masses equal on paper are not split by rounding.
const REL_ERR: f64 = 1.0 + 1e-7;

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

/// Binomial pmf b(k; n, p) for integer `0 ≤ k ≤ n`
/// (`special::masses::binom_mass`).
fn binom_mass(k: f64, n: f64, p: f64) -> f64 {
    masses::binom_mass(k, n - k, p)
}

/// The first integer `i` in `lo..=hi` with `pred(i)`, for a `pred` that is
/// false and then true over the range; `None` when it is never true.
/// Integer bounds, so the search ends for any range up to `u64::MAX`.
fn first_true(mut lo: u64, mut hi: u64, pred: impl Fn(u64) -> bool) -> Option<u64> {
    let mut found = None;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        if pred(mid) {
            found = Some(mid);
            if mid == 0 {
                break;
            }
            hi = mid - 1;
        } else if mid == hi {
            break;
        } else {
            lo = mid + 1;
        }
    }
    found
}

/// Two-sided exact binomial p as R `binom.test`: the probability of every
/// outcome whose pmf is at most the observed one's times `1 + 1e-7`.
///
/// R counts those outcomes on the far side of the mean `m = n·p` one by one.
/// The pmf is non-increasing on `[⌈m⌉, n]` and non-decreasing on `[0, ⌊m⌋]`
/// (the mode is ⌊m + p⌋), so the outcomes counted form one end of that range
/// and a binary search finds its edge in O(log n) pmf evaluations.
fn binom_two_sided(x: f64, n: f64, p: f64) -> f64 {
    if p == 0.0 {
        return if x == 0.0 { 1.0 } else { 0.0 };
    }
    if p == 1.0 {
        return if x == n { 1.0 } else { 0.0 };
    }
    let m = n * p;
    if x == m {
        return 1.0;
    }
    let bound = binom_mass(x, n, p) * REL_ERR;
    let total = if x < m {
        // R: y = #{i ≥ ⌈m⌉ : pmf(i) ≤ bound}; p = P(X ≤ x) + P(X > n − y).
        let first = first_true(math::ceil(m) as u64, n as u64, |i| {
            binom_mass(i as f64, n, p) <= bound
        });
        binom_tails(x, n, p).0 + first.map_or(0.0, |f| binom_tails(f as f64 - 1.0, n, p).1)
    } else {
        // R: y = #{i ≤ ⌊m⌋ : pmf(i) ≤ bound}; p = P(X ≤ y − 1) + P(X ≥ x).
        let fm = math::floor(m);
        let y = first_true(0, fm as u64, |i| binom_mass(i as f64, n, p) > bound)
            .map_or(fm + 1.0, |y| y as f64);
        binom_tails(y - 1.0, n, p).0 + binom_tails(x - 1.0, n, p).1
    };
    total.min(1.0)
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
    },
}

/// A count of successes in independent trials, fitted once for the exact
/// binomial test, the Wald CI and the difference `p̂ − p0`.
///
/// ```
/// use commonstats::{Method, Proportion, ProportionH, Sidedness};
/// let f = Proportion::fit(7, 20).unwrap();
/// let r = f.test(ProportionH::Rate { p0: 0.5 }, Sidedness::TwoSided, Method::Analytic).unwrap();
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

    /// Exact binomial test of `p = p0`: `statistic` = the success count x,
    /// `df` = n (the number of trials), `df2` = `None`.
    ///
    /// `Greater`: P(X ≥ x); `Less`: P(X ≤ x); a small tail is computed
    /// directly, never as 1 minus the other. `TwoSided`: as R
    /// `binom.test`, the sum of P(X = i) over every i with
    /// P(X = i) ≤ P(X = x)·(1 + 1e-7), capped at 1; 1 when x = n·p0 (the
    /// product in f64, as R). At p0 = 0 or 1 the p of the degenerate
    /// distribution, as R. The two-sided search costs O(log n) pmf
    /// evaluations. `n` is at most 2⁵³: above it neighbouring counts share one
    /// f64.
    ///
    /// Matches R `binom.test(x, n, p0, alternative = …)$p.value`
    /// (`tests/fixtures/htest_binom.json`).
    ///
    /// # Errors
    /// [`StatError::DomainError`] for a NaN `p0`;
    /// [`StatError::ProbabilityOutOfRange`] if `p0` ∉ [0, 1];
    /// [`StatError::DomainError`] for `n` above 2⁵³ and for
    /// `Method::Permutation`: a single proportion has nothing to shuffle.
    pub fn test(
        &self,
        h: ProportionH,
        side: Sidedness,
        method: Method,
    ) -> Result<TestResult, StatError> {
        let ProportionH::Rate { p0 } = h;
        check_h(p0)?;
        if method != Method::Analytic {
            return Err(no_scheme());
        }
        check_prob(p0)?;
        if self.n as u64 > MAX_EXACT_INT as u64 {
            return Err(StatError::DomainError(
                "Proportion: the exact binomial test needs n of at most 2^53",
            ));
        }
        let (x, n) = (self.successes as f64, self.n as f64);
        let p = match side {
            Sidedness::Less => binom_tails(x, n, p0).0,
            Sidedness::Greater => binom_tails(x - 1.0, n, p0).1,
            Sidedness::TwoSided => binom_two_sided(x, n, p0),
        };
        Ok(analytic(x, Some(n), None, p, side))
    }

    /// Two-sided Wald (normal-approximation) confidence interval of the
    /// proportion at coverage `level`: p̂ ∓ z_{1−α/2}·√(p̂(1 − p̂)/n), clipped to
    /// [0, 1], no continuity correction; `p0` is not used, except that a NaN
    /// `p0` is refused.
    ///
    /// Matches `statsmodels.stats.proportion.proportion_confint(successes, n,
    /// alpha=1-level, method='normal')` (`tests/fixtures/htest_prop_ci.json`).
    ///
    /// # Errors
    /// [`StatError::DomainError`] for a NaN `p0`;
    /// [`StatError::ProbabilityOutOfRange`] if `level` ∉ (0, 1).
    pub fn ci(&self, h: ProportionH, level: f64) -> Result<Ci, StatError> {
        let ProportionH::Rate { p0 } = h;
        check_h(p0)?;
        check_level(level)?;
        let n = self.n as f64;
        let p = self.successes as f64 / n;
        let se = math::sqrt(p * (1.0 - p) / n);
        let z = z_crit(level);
        Ok(Ci {
            lower: (p - z * se).max(0.0),
            upper: (p + z * se).min(1.0),
            level,
        })
    }

    /// Effect size: [`EffectKind::Unstandardised`] (the `Default`) = p̂ − p0.
    ///
    /// # Errors
    /// [`StatError::DomainError`] for a NaN `p0` and for any other kind;
    /// [`StatError::ProbabilityOutOfRange`] if `p0` ∉ [0, 1].
    pub fn effect_size(&self, h: ProportionH, kind: EffectKind) -> Result<EffectSize, StatError> {
        let ProportionH::Rate { p0 } = h;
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
    fn first_true_bounds() {
        assert_eq!(first_true(0, u64::MAX, |i| i >= 5), Some(5));
        assert_eq!(first_true(3, 2, |_| true), None);
        assert_eq!(first_true(0, 10, |_| false), None);
        assert_eq!(first_true(0, 10, |_| true), Some(0));
        assert_eq!(first_true(u64::MAX - 3, u64::MAX, |_| false), None);
    }

    #[test]
    fn huge_n_two_sided_returns() {
        let t = std::time::Instant::now();
        let n = usize::try_from(MAX_EXACT_INT).unwrap_or(usize::MAX);
        let f = Proportion::fit(0, n).unwrap();
        f.test(
            ProportionH::Rate { p0: 0.5 },
            Sidedness::TwoSided,
            Method::Analytic,
        )
        .unwrap();
        assert!(t.elapsed().as_secs() < 1);
    }
}
