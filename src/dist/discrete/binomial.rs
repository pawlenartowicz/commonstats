use super::{
    FINE_U_FROM, INVERT_BELOW, cornish_fisher_guess, discrete_quantile, floor_i64, invert_from_0,
    ln_fact_ratio_stirling, subnormal_margin,
};
use crate::dd::{Dd, dd_int};
use crate::dist::{Bound, DiscreteCdf, DiscreteMass, DiscreteSampler, Distribution};
use crate::error::{StatError, check_prob};
use crate::math::{self, MAX_EXACT_INT, count_f64};
use crate::rng::{RandomSource, uniform, uniform_fine_ends, uniform52};
use crate::special::elementary::stirling_del;
use crate::special::incomplete::{beta_reg_parts_dd, pq_from_parts, value_of_dd};
use crate::special::masses::{binom_mass, binom_tail_parts};
use crate::special::saddle::{binom_saddle_dd, ln_binom_saddle};
use crate::special::student::powi;

/// Binomial distribution `Binom(n, p)`.
///
/// Convention: `n ≥ 0` trials, success prob `p ∈ [0, 1]`, support `{0..n}`.
/// CDF `P(X ≤ k) = I_{1−p}(n−k, k+1)` (regularized incomplete beta), `sf` its
/// complement `I_p(k+1, n−k)`, each evaluated directly; for `n ≤ 255` the
/// smaller tail is the sum of the masses away from the mean. Matches
/// `scipy.stats.binom(n, p)`.
///
/// `log_mass` is the saddle-point form of C. Loader ("Fast and accurate computation
/// of binomial probabilities", 2000), never a sum of log-gammas, whose rounding
/// grows as ε·n·ln n. Accuracy: see the table in `dist::discrete`;
/// `tests/dist_oracle/discrete.rs::log_mass_large_parameters` adds `p` down to 1e-300.
/// `n` and `k` above 2⁵³ are taken exactly (see `dist::discrete`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Binomial {
    n: i64,
    p: f64,
}

impl Binomial {
    /// Construct with `n ≥ 0`, `p ∈ [0, 1]`. At `n = 0` all mass is at 0.
    ///
    /// # Errors
    /// `DomainError` if `n < 0`; `ProbabilityOutOfRange(p)` if `p ∉ [0, 1]`.
    ///
    /// ```
    /// use commonstats::dist::discrete::Binomial;
    /// use commonstats::dist::DiscreteMass;
    /// let b = Binomial::new(10, 0.3).unwrap();
    /// assert!((b.mass(3) - 0.26682793200000005).abs() < 1e-12);
    /// assert!(Binomial::new(-1, 0.3).is_err());
    /// assert!(Binomial::new(10, 1.5).is_err());
    /// ```
    pub fn new(n: i64, p: f64) -> Result<Self, StatError> {
        if n < 0 {
            return Err(StatError::DomainError("Binomial: n must be ≥ 0"));
        }
        check_prob(p)?;
        Ok(Binomial { n, p })
    }
}

impl Distribution for Binomial {
    fn support_min(&self) -> Bound {
        Bound::Finite(0.0)
    }
    fn support_max(&self) -> Bound {
        Bound::Finite(self.n as f64)
    }
    fn mean(&self) -> Option<f64> {
        Some(self.n as f64 * self.p)
    }
    fn variance(&self) -> Option<f64> {
        Some(self.n as f64 * self.p * (1.0 - self.p))
    }
}

impl DiscreteMass for Binomial {
    /// `P(X = k)`, 0 outside `0..=n`: `special::masses::binom_mass`, with `k`
    /// and `n − k` exact in i64. Its `s` and argument order mirror `log_mass` —
    /// change together.
    fn mass(&self, k: i64) -> f64 {
        if k < 0 || k > self.n {
            return 0.0;
        }
        if self.n > MAX_EXACT_INT {
            if let Some((e, f)) = self.saddle_above_exact(k) {
                return value_of_dd(1.0 / math::sqrt(f), e);
            }
        }
        binom_mass(count_f64(k), count_f64(self.n - k), self.p)
    }
    fn log_mass(&self, k: i64) -> f64 {
        if k < 0 || k > self.n {
            return f64::NEG_INFINITY;
        }
        // p=0 / p=1 edges: only k=0 / k=n have mass; ln of the rest is −∞.
        if self.p <= 0.0 || self.p >= 1.0 {
            let at = if self.p <= 0.0 { 0 } else { self.n };
            return if k == at { 0.0 } else { f64::NEG_INFINITY };
        }
        // Saddle-point form with the smaller of p, 1 − p as `s` (`1 − p` is
        // exact for p ≥ ½, Sterbenz); k and n − k exact in i64. Mirrors
        // `mass` — change together.
        if self.n > MAX_EXACT_INT {
            if let Some((e, f)) = self.saddle_above_exact(k) {
                return e.0 + (e.1 - 0.5 * math::log(f));
            }
        }
        let (kf, rest) = (count_f64(k), count_f64(self.n - k));
        if self.p <= 0.5 {
            ln_binom_saddle(kf, rest, self.p)
        } else {
            ln_binom_saddle(rest, kf, 1.0 - self.p)
        }
    }
}

impl Binomial {
    /// `binom_saddle_dd` where `k` or `n − k` is not an f64 (above 2⁵³), for
    /// `0 ≤ k ≤ n`; `None` elsewhere and at `p = 0`, `p = 1`.
    #[cold]
    fn saddle_above_exact(&self, k: i64) -> Option<(Dd, f64)> {
        if self.p <= 0.0 || self.p >= 1.0 {
            return None;
        }
        let (a, b) = (dd_int(k), dd_int(self.n - k));
        if a.1 == 0.0 && b.1 == 0.0 {
            return None;
        }
        Some(if self.p <= 0.5 {
            binom_saddle_dd(a, b, self.p)
        } else {
            binom_saddle_dd(b, a, 1.0 - self.p)
        })
    }
    /// The tail of `P(X ≤ k)`, `P(X > k)` the kernel evaluates, for
    /// `0 ≤ k < n`: `special::masses::binom_tail_parts`, with `k` and `n − k`
    /// exact in i64, and as double-doubles for `n` above 2⁵³.
    fn tail_parts(&self, k: i64) -> (f64, f64, bool) {
        if self.n > MAX_EXACT_INT && self.p > 0.0 && self.p < 1.0 {
            let (hi, lo) = dd_int(k);
            return beta_reg_parts_dd(dd_int(self.n - k), (hi, lo + 1.0), 1.0 - self.p, self.p);
        }
        binom_tail_parts(count_f64(k), count_f64(self.n - k), self.p)
    }
    /// `(P(X ≤ k), P(X > k))` for `0 ≤ k < n`.
    fn tails(&self, k: i64) -> (f64, f64) {
        let (m, e, complement) = self.tail_parts(k);
        pq_from_parts(m, e, complement)
    }
}

impl DiscreteCdf for Binomial {
    fn cdf(&self, k: i64) -> f64 {
        if k < 0 {
            return 0.0;
        }
        if k >= self.n {
            return 1.0;
        }
        self.tails(k).0
    }
    fn sf(&self, k: i64) -> f64 {
        if k < 0 {
            return 1.0;
        }
        if k >= self.n {
            return 0.0;
        }
        self.tails(k).1
    }
    /// `quantile(1)` is `n`, or 0 at `self.p = 0`.
    /// About 2 `cdf` calls when the Cornish–Fisher start is right, `O(log distance)` otherwise (at most about 126).
    fn quantile(&self, p: f64) -> Result<i64, StatError> {
        let (n, q) = (self.n as f64, 1.0 - self.p);
        let sd = math::sqrt(n * self.p * q);
        let guess = cornish_fisher_guess(n * self.p, sd, (q - self.p) / sd, p);
        let hi = if self.p > 0.0 { self.n } else { 0 };
        discrete_quantile(self, p, 0, Some(hi), guess, &|k| {
            if k >= self.n {
                1.0
            } else {
                subnormal_margin(self.tail_parts(k), p)
            }
        })
    }
}

/// With `q = min(p, 1 − p)`: inversion by sequential search from `k = 0` when
/// `n·q < 25` (`INVERT_BELOW`, one `uniform_fine_ends`), otherwise BTRS transformed rejection (Hörmann
/// 1993, "The generation of binomial random variates", J. Statist. Comput.
/// Simul. 46:101–110; two uniforms per attempt). `p > 0.5` draws `n − X` with
/// `X ~ Binom(n, 1 − p)`.
///
/// BTRS accepts on `ln f(k)/f(m)`, `m` the mode, in Stirling-difference form (see
/// `ln_fact_ratio_stirling`), accurate to ≈ ε·|k − m| absolute; the sum of four log-gammas
/// rounds to ≈ ε·n·ln n, O(1) by `n ≈ 10¹²`. `k` is
/// formed as an `i64` offset from `m`, so draws are exact integers above 2⁵³
/// too.
///
/// The proposal's position uniform `u` is `uniform()` (2³² grid) below
/// `n·p·q = 10⁶` and `uniform52()` (2⁵²) from there (`FINE_U_FROM`): each `k`
/// near the mode is hit by ≈ (grid size)/(2.8·√(n·p·q)) values of `u`, and a
/// single probability carries a lattice error up to that count's reciprocal,
/// ≤ 6.5e-7 below the switch and ≤ 1.9e-6 above it up to `n·p·q = 9.2·10¹⁸`.
///
/// Validated by `tests/dist_oracle/samplers.rs`: χ² fit and moments in
/// `sampler_moments_and_fit`, moments at `n` up to 10¹⁷ in
/// `sampler_huge_parameter_moments`, pinned draws in `sampler_known_answers`,
/// the `u` switch in `sampler_fine_uniform_above_threshold`.
impl DiscreteSampler for Binomial {
    fn sample<R: RandomSource + ?Sized>(&self, rng: &mut R) -> i64 {
        // `1 − p` is exact for `p ∈ [0.5, 1]` (Sterbenz).
        if self.p <= 0.5 {
            binomial_draw(self.n, self.p, rng)
        } else {
            self.n - binomial_draw(self.n, 1.0 - self.p, rng)
        }
    }
}

/// `h ≤ f(m + d)/f(m)` for the `Binom(n, p)` pmf `f` and its mode `m`, the tail test of BTRS:
/// `ln f(k)/f(m) = d·ln((n−m)·p/(m·q)) + R(m; k) + R(n−m; n−k)`, R = `ln_fact_ratio_stirling`: the
/// `d·ln m`, `−d·ln(n−m)` it adds cancel against `d·ln(p/q)` into one log of a number ≈ 1. Its own
/// function, since inside the loop LLVM computes the logs on every draw.
#[cold]
#[inline(never)]
fn binomial_accept(n: i64, p: f64, (m, d): (i64, f64), h: f64) -> bool {
    let k = m + d as i64;
    let (mf, nm) = (m as f64, (n - m) as f64);
    math::log(h)
        <= d * math::log(nm * p / (mf * (1.0 - p)))
            + ln_fact_ratio_stirling(mf, stirling_del(mf), k as f64, d)
            + ln_fact_ratio_stirling(nm, stirling_del(nm), (n - k) as f64, -d)
}

/// One `Binom(n, p)` draw for `p ∈ [0, 0.5]`; see the `Binomial` sampler doc.
fn binomial_draw<R: RandomSource + ?Sized>(n: i64, p: f64, rng: &mut R) -> i64 {
    let nf = count_f64(n);
    let q = 1.0 - p;
    if nf * p < INVERT_BELOW {
        // pmf recurrence f(k) = f(k−1)·(p/q)·(n−k+1)/k from f(0) = qⁿ, which is
        // > e^{−35} here: `n·ln q ≥ −2 ln 2·n·p` for `p ≤ ½`, and `n·p < 25`.
        let (end, u) = uniform_fine_ends(rng);
        let r = p / q;
        // Squaring carries the rounding of `1 − p`, about `n·ε` in `qⁿ`: below 2¹⁶, under 1e-11 in
        // any probability.
        let f0 = if n >= 1 << 16 {
            math::exp(nf * libm::log1p(-p))
        } else {
            powi(q, nf)
        };
        return invert_from_0(end, u / f0, (nf + 1.0) * r, r).min(n);
    }
    // BTRS constants (Hörmann 1993, Algorithm BTRS).
    let spq = math::sqrt(nf * p * q);
    let b = 1.15 + 2.53 * spq;
    let a = -0.0873 + 0.0248 * b + 0.01 * p;
    let c = nf * p + 0.5;
    let v_r = 0.92 - 4.2 / b;
    let alpha = (2.83 + 5.1 / b) * spq;
    // Mode `m ≥ 25` and `n − m ≥ 25` (from `n·p ≥ 25`, `p ≤ ½`), both in
    // `δ`'s range. `k = m + d` with integer `d`, so `k` is exact in `i64`.
    let m = math::floor((nf + 1.0) * p);
    let mi = m as i64;
    let c_off = c - m;
    let fine = spq * spq >= FINE_U_FROM;
    loop {
        let u = if fine { uniform52(rng) } else { uniform(rng) } - 0.5;
        let v = uniform(rng);
        // `uniform() ∈ (0, 1)` keeps `us > 0`.
        let us = 0.5 - u.abs();
        let (di, d) = floor_i64((2.0 * a / us + b) * u + c_off);
        let k = mi.saturating_add(di);
        if k < 0 || k > n {
            continue;
        }
        if us >= 0.07 && v <= v_r {
            return k;
        }
        if binomial_accept(n, p, (mi, d), v * alpha / (a / (us * us) + b)) {
            return k;
        }
    }
}
