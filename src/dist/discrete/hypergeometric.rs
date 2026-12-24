use super::{
    EXP_700, cornish_fisher_guess, count_from_end, discrete_quantile, floor_i64,
    ln_fact_ratio_stirling,
};
use crate::dd::{Dd, two_sum};
use crate::dist::{Bound, DiscreteCdf, DiscreteMass, DiscreteSampler, Distribution};
use crate::error::StatError;
use crate::math::{self, MAX_EXACT_INT, count_f64};
use crate::rng::{RandomSource, uniform, uniform_fine_ends};
use crate::special::elementary::stirling_del;
use crate::special::incomplete::EXP_M700;
use crate::special::masses::{hyper_inv_mass, hyper_mass, hyper_saddle, hyper_saddle_base};

/// Hypergeometric distribution: `n` draws without replacement from a population
/// of `N` with `K` successes.
///
/// Convention: parameters `(N, K, n)` with `K ≤ N`, `n ≤ N`; support
/// `[max(0, n+K−N), min(n, K)]`. `mass(k) = C(K,k)·C(N−K,n−k)/C(N,n)`. Oracle is
/// `scipy.stats.hypergeom(M=N, n=K, N=n)`. `cdf` and `sf` are sums over the
/// support (no closed form), each tail over its own terms (see its
/// `DiscreteCdf` impl).
///
/// Limit: `new` rejects a variance above 1e14 (sd above 1e7), because one
/// `cdf` or `sf` sums about 8·sd terms near the mean (about 0.4–0.9 s at
/// sd = 1e7); `mass` and `log_mass` are rejected with it. It also rejects a
/// population `N` above 2⁵³, where the counts are not all f64. `new` also forms the part of a mass
/// that depends only on `N` and `n`, so keep one object for repeated calls or draws.
///
/// `mass` and `log_mass` are three binomial pmfs in Loader's (2000) saddle-point
/// form, where a sum of log-gammas loses ≈ ε·N·ln N, with the
/// exponent kept as a double-double. Accuracy: see the table in `dist::discrete`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hypergeometric {
    big_n: i64,
    k: i64,
    n: i64,
    /// `hyper_saddle_base`; zeros at a one-point support, where nothing reads it.
    base: (f64, bool, Dd, f64),
}

/// `⌊(n + 1)(K + 1)/(N + 2)⌋`.
pub(super) fn hyper_mode(big_n: i64, k: i64, n: i64) -> i64 {
    if big_n < 1 << 31 {
        // `u32` tells the compiler that the divisor is not 0.
        ((n + 1) as u64 * (k + 1) as u64 / (u64::from(big_n as u32) + 2)) as i64
    } else {
        // Both products overflow i64 from about 3e9, and the division costs several times more.
        ((n as i128 + 1) * (k as i128 + 1) / (big_n as i128 + 2)) as i64
    }
}

impl Hypergeometric {
    /// Construct with `K ≤ N`, `n ≤ N`, all `≥ 0`.
    ///
    /// # Errors
    /// `DomainError` if any value is negative, `K > N`, or `n > N`, if `N` is
    /// above 2⁵³, or if the standard deviation is above 1e7.
    ///
    /// ```
    /// use commonstats::dist::discrete::Hypergeometric;
    /// use commonstats::dist::Distribution;
    /// let h = Hypergeometric::new(20, 7, 12).unwrap();
    /// assert_eq!(h.mean(), Some(12.0 * 7.0 / 20.0));
    /// assert!(Hypergeometric::new(20, 25, 12).is_err());
    /// assert!(Hypergeometric::new(20, 7, 25).is_err());
    /// assert!(Hypergeometric::new(4_000_000_000_000_000, 2_000_000_000_000_000, 2_000_000_000_000_000).is_err());
    /// ```
    pub fn new(big_n: i64, k: i64, n: i64) -> Result<Self, StatError> {
        if big_n < 0 || k < 0 || n < 0 || k > big_n || n > big_n {
            return Err(StatError::DomainError(
                "Hypergeometric: require 0 ≤ K ≤ N and 0 ≤ n ≤ N",
            ));
        }
        // From here every count, and every difference of two, is an exact f64.
        if big_n > MAX_EXACT_INT {
            return Err(StatError::DomainError("Hypergeometric: N above 2^53"));
        }
        let mut h = Hypergeometric {
            big_n,
            k,
            n,
            base: (0.0, false, (0.0, 0.0), 0.0),
        };
        if h.variance().is_some_and(|v| v > 1e14) {
            return Err(StatError::DomainError("Hypergeometric: sd above 1e7"));
        }
        if h.k_lo() < h.k_hi() {
            h.base = hyper_saddle_base(big_n, n);
        }
        Ok(h)
    }
    pub(super) fn k_lo(&self) -> i64 {
        // `N − K ≥ 0` and `n ≤ N`, so nothing overflows.
        (self.n - (self.big_n - self.k)).max(0)
    }
    /// The mode `⌊(n+1)(K+1)/(N+2)⌋`, clamped to the support.
    fn mode(&self) -> i64 {
        hyper_mode(self.big_n, self.k, self.n)
            .max(self.k_lo())
            .min(self.k_hi())
    }
    pub(super) fn k_hi(&self) -> i64 {
        self.n.min(self.k)
    }
}

impl Distribution for Hypergeometric {
    fn support_min(&self) -> Bound {
        Bound::Finite(self.k_lo() as f64)
    }
    fn support_max(&self) -> Bound {
        Bound::Finite(self.k_hi() as f64)
    }
    fn mean(&self) -> Option<f64> {
        if self.big_n == 0 {
            return Some(0.0);
        }
        Some(self.n as f64 * self.k as f64 / self.big_n as f64)
    }
    fn variance(&self) -> Option<f64> {
        let (nn, kk, n) = (self.big_n as f64, self.k as f64, self.n as f64);
        if nn <= 1.0 {
            return Some(0.0);
        }
        Some(n * (kk / nn) * ((nn - kk) / nn) * ((nn - n) / (nn - 1.0)))
    }
}

impl Hypergeometric {
    /// See `special::masses::hyper_saddle`.
    fn saddle(&self, k: i64) -> (Dd, f64) {
        hyper_saddle(self.base, self.big_n, self.k, self.n, k)
    }
    /// See `special::masses::hyper_mass`.
    fn mass_with(&self, k: i64, shift: f64) -> f64 {
        hyper_mass(self.base, self.big_n, self.k, self.n, k, shift)
    }
}

impl DiscreteMass for Hypergeometric {
    /// `P(X = k)`, 0 outside the support; see `mass_with`.
    fn mass(&self, k: i64) -> f64 {
        if k < self.k_lo() || k > self.k_hi() {
            return 0.0;
        }
        if self.k_lo() == self.k_hi() {
            return 1.0;
        }
        self.mass_with(k, 0.0)
    }
    /// Where the mass is above ½ (`ln` above −ln 2) it is `log1p` of minus the rest of the support, so it keeps its relative accuracy near 0; that costs two `tail_sum`s, short because the spread is small there. Elsewhere it is `ln` of `mass`'s saddle form.
    fn log_mass(&self, k: i64) -> f64 {
        if k < self.k_lo() || k > self.k_hi() {
            return f64::NEG_INFINITY;
        }
        if self.k_lo() == self.k_hi() {
            return 0.0;
        }
        let (e, f) = self.saddle(k);
        let v = e.0 + (e.1 + 0.5 * math::log(f));
        if v > -core::f64::consts::LN_2 {
            // Mass above ½ makes `k` the mode, and `ln f` of a value near 1
            // loses digits; `ln(1 − rest)` with the rest summed away from `k` keeps them.
            let lower = if k > self.k_lo() {
                self.tail_sum(k - 1, -1)
            } else {
                0.0
            };
            let upper = if k < self.k_hi() {
                self.tail_sum(k + 1, 1)
            } else {
                0.0
            };
            return libm::log1p(-(lower + upper));
        }
        v
    }
}

impl Hypergeometric {
    /// `Σ mass(j)` from `from` outward (`step = 1` up, `−1` down) to the
    /// support end, compensated (Neumaier: each
    /// addition's rounding error, exact from `two_sum`, is summed apart and
    /// added back). `from` must lie on the side of the mode where the terms
    /// fall (`from ≥ mode` going up, `from ≤ mode` going down), and strictly
    /// inside the support's span (`k_lo < k_hi`).
    ///
    /// Each term follows from the last by the pmf ratio, as in the sampler;
    /// every 256 terms it is replaced by an exact `mass_with`. The sum stops
    /// once the rest is below ε of it: the pmf is log-concave, so with `r` the
    /// ratio to the next term, `r < 1` away from the mode and later ratios are
    /// smaller, so the rest is at most `term·r/(1 − r)`. About 8·sd terms at
    /// the mean, fewer in the tails.
    ///
    /// Where the first term is below 1e-300 the terms are summed times e^{700}
    /// and the sum is scaled back once, so subnormal terms keep their bits
    /// (a tail of 5e-324 is not summed as 0). From a larger first term the sum is
    /// not scaled (its subnormal later terms add at most 1e-19 relative).
    fn tail_sum(&self, from: i64, step: i64) -> f64 {
        let first = self.mass_with(from, 0.0);
        if first < 1e-300 {
            self.tail_sum_shifted(from, step, 700.0) * EXP_M700
        } else {
            self.tail_sum_shifted_from(from, step, 0.0, first)
        }
    }
    /// `tail_sum` with every term times e^{`shift`}, not scaled back.
    fn tail_sum_shifted(&self, from: i64, step: i64, shift: f64) -> f64 {
        self.tail_sum_shifted_from(from, step, shift, self.mass_with(from, shift))
    }
    fn tail_sum_shifted_from(&self, from: i64, step: i64, shift: f64, first: f64) -> f64 {
        let end = if step > 0 { self.k_hi() } else { self.k_lo() };
        let (kk, n) = (self.k as f64, self.n as f64);
        let rest = (self.big_n - self.k - self.n) as f64;
        let (mut j, mut term) = (from, first);
        let (mut s, mut c) = (0.0, 0.0);
        let mut count = 0u32;
        loop {
            let (t, e) = two_sum(s, term);
            (s, c) = (t, c + e);
            if j == end || term == 0.0 {
                break;
            }
            let x = j as f64;
            let r = if step > 0 {
                (kk - x) * (n - x) / ((x + 1.0) * (rest + x + 1.0))
            } else {
                x * (rest + x) / ((kk - x + 1.0) * (n - x + 1.0))
            };
            if r < 1.0 && term * r / (1.0 - r) <= f64::EPSILON * s {
                break;
            }
            j += step;
            count += 1;
            term = if count % 256 == 0 {
                self.mass_with(j, shift)
            } else {
                term * r
            };
        }
        s + c
    }
}

/// Both tails are sums over the support (no closed form). `cdf(k)` is the
/// lower tail summed down from `k` when `k` is below the mode, else `1 −` the
/// upper tail summed up from `k + 1`; `sf` mirrors it. Each sum starts at the
/// point nearest `k` and runs away from the mode, so it stops early (see
/// `tail_sum`); the cost grows with the standard deviation, not with the
/// support, and `1 −` is taken only of a tail that is at most about ½.
impl DiscreteCdf for Hypergeometric {
    fn cdf(&self, k: i64) -> f64 {
        let (lo, hi) = (self.k_lo(), self.k_hi());
        if k < lo {
            return 0.0;
        }
        if k >= hi {
            return 1.0;
        }
        if k < self.mode() {
            self.tail_sum(k, -1).min(1.0)
        } else {
            (1.0 - self.tail_sum(k + 1, 1)).max(0.0)
        }
    }
    fn sf(&self, k: i64) -> f64 {
        let (lo, hi) = (self.k_lo(), self.k_hi());
        if k < lo {
            return 1.0;
        }
        if k >= hi {
            return 0.0;
        }
        if k < self.mode() {
            (1.0 - self.tail_sum(k, -1)).max(0.0)
        } else {
            self.tail_sum(k + 1, 1).min(1.0)
        }
    }
    /// `quantile(1)` is `min(n, K)`, the support maximum, as
    /// `scipy.stats.hypergeom.ppf(1)`; every point of the support has
    /// positive mass.
    /// Below `p = 1e-305` the comparison is on the unrounded lower tail (times e^{700}), so a subnormal `p` is not decided by a rounded `cdf`; `cdf(quantile(p) − 1)` can therefore round to `p` or more.
    /// About 2 `cdf` calls when the Cornish–Fisher start is right, `O(log distance)` otherwise (at most about 126).
    fn quantile(&self, p: f64) -> Result<i64, StatError> {
        let (nn, kk, n) = (self.big_n as f64, self.k as f64, self.n as f64);
        let mean = self.mean().unwrap_or(0.0);
        let sd = math::sqrt(self.variance().unwrap_or(0.0));
        let skew = if nn > 2.0 {
            (nn - 2.0 * kk) * math::sqrt(nn - 1.0) * (nn - 2.0 * n)
                / (math::sqrt(n * kk * (nn - kk) * (nn - n)) * (nn - 2.0))
        } else {
            0.0
        };
        let guess = cornish_fisher_guess(mean, sd, skew, p);
        discrete_quantile(self, p, self.k_lo(), Some(self.k_hi()), guess, &|k| {
            // At or above the mode the cdf is at least the mass there, far above such a `p`.
            if k >= self.mode() || k >= self.k_hi() {
                return 1.0;
            }
            self.tail_sum_shifted(k, -1, 700.0) - p * EXP_700
        })
    }
}

/// Two methods by standard deviation, switched at `HRUA_FROM_SD` = 15, both on
/// the minority colour and the smaller sample (`n` or `N − n`), the count
/// mapped back.
///
/// Below it, inversion in the order mode, mode+1, mode−1, mode+2, …, one
/// uniform per draw: the pmf is summed over its value at the mode, through the
/// ratio `f(j+1)/f(j) = (K−j)(n−j)/((j+1)(N−K−n+j+1))`, until it reaches
/// `u/f(mode)`, `mode = ⌊(n+1)(K+1)/(N+2)⌋`. The visiting order is not
/// monotone in `u`, so a draw is not `quantile(u)`. `1/f(mode)` is plain f64
/// (`hyper_inv_mass`, within 2e-15 relative). `u` is one `uniform_fine_ends`,
/// and near 1 the pmf is summed from the far end, so both tails of the
/// distribution are reached down to a probability of 2⁻⁶⁵.
///
/// From it, HRUA (Stadlober 1990, "The ratio of uniforms approach for
/// generating discrete random variates", J. Comput. Appl. Math. 31:181–189;
/// the form of numpy's `random_hypergeometric_hrua`): a ratio-of-uniforms
/// proposal with a squeeze, whose expected number of rejection rounds is
/// bounded, independent of sd (inversion's cost grows in proportion to sd). The
/// acceptance test `ln f(k) − ln f(mode)` is a sum of four
/// `ln_fact_ratio_stirling` terms, accurate to ≈ ε·|k − mode| absolute, whatever `N`. The proposal is truncated at 16 sd above the mean.
///
/// Validated by `tests/dist_oracle/samplers.rs`: χ² fit to `mass` and moments in
/// `hypergeometric_sampler_fit` (inversion, `N` from 20 to 10⁶, plus
/// degenerate supports) and `hypergeometric_hrua_fit` (HRUA, sd 15 to 10⁵),
/// and `sampler_moments_and_fit`; pinned draws in `sampler_known_answers`.
impl DiscreteSampler for Hypergeometric {
    fn sample<R: RandomSource + ?Sized>(&self, rng: &mut R) -> i64 {
        let (nn, kk, n) = (self.big_n, self.k, self.n);
        // The minority colour `g` and the smaller sample `m`: the support starts at 0, and the
        // draw stays far below 2⁵³ by inversion.
        let (g, m) = (kk.min(nn - kk), n.min(nn - n));
        let k = if g == 0 || m == 0 {
            0
        } else {
            let (nf, gf, mf) = (count_f64(nn), count_f64(g), count_f64(m));
            let p = gf / nf;
            let var = count_f64(nn - m) * mf * p * (1.0 - p) / (nf - 1.0);
            let mode = hyper_mode(nn, g, m);
            // The products may wrap; their difference, `N·(mode − mean)`, fits.
            let d = mode.wrapping_mul(nn).wrapping_sub(g.wrapping_mul(m)) as f64 / nf;
            if var >= HRUA_FROM_SD * HRUA_FROM_SD {
                hrua_draw(nn, g, m, mode, d, var, rng)
            } else {
                let (end, u) = uniform_fine_ends(rng);
                let t = u * hyper_inv_mass(nn, g, m, mode, d);
                hyper_invert(end, gf, mf, (nn - g - m) as f64, mode, t)
            }
        };
        let k = if kk > nn - kk { m - k } else { k };
        if n < nn - n { k } else { kk - k }
    }
}

/// Standard deviation from which `Hypergeometric` draws by HRUA instead of
/// inversion from the mode: the measured crossover.
const HRUA_FROM_SD: f64 = 15.0;

/// One draw by HRUA (Stadlober's ratio of uniforms with squeeze; see the
/// `Hypergeometric` sampler) for `g` of the minority colour and the sample `m ≤ N/2`, given
/// the mode, `d = mode − mean` and the variance. The acceptance test uses
/// `ln f(k) − ln f(mode)` as a sum of four `ln_fact_ratio_stirling` terms
/// (one per factorial pair), which stays accurate where log-factorials lose
/// ε·N·ln N. Needs sd ≥ about 3, so that all four factorial arguments at the
/// mode are ≥ 8; `sample` calls it from `HRUA_FROM_SD`.
fn hrua_draw<R: RandomSource + ?Sized>(
    big_n: i64,
    g: i64,
    m: i64,
    mode: i64,
    d: f64,
    var: f64,
    rng: &mut R,
) -> i64 {
    // 2·sqrt(2/e) and 3 − 2·sqrt(3/e).
    const D1: f64 = 1.7155277699214135;
    const D2: f64 = 0.8989161620588988;
    let b = big_n - g;
    let off_mean = 0.5 - d;
    let d7 = math::sqrt(var + 0.5);
    let d8 = D1 * d7 + D2;
    let cap = (m.min(g) + 1).min(mode.saturating_add((off_mean + 16.0 * d7) as i64));
    let (m1, m2, m3, m4) = (
        mode as f64,
        (g - mode) as f64,
        (m - mode) as f64,
        (b - m + mode) as f64,
    );
    let (del1, del2, del3, del4) = (
        stirling_del(m1),
        stirling_del(m2),
        stirling_del(m3),
        stirling_del(m4),
    );
    // The `d·ln m` terms each `ln_fact_ratio_stirling` adds do not cancel
    // by themselves; `ln_r` removes their sum, a log of a number ≈ 1.
    let ln_r = math::log(m2 * m3 / (m1 * m4));
    loop {
        let x = uniform(rng);
        let y = uniform(rng);
        let (d, df) = floor_i64(off_mean + d8 * (y - 0.5) / x);
        let k = mode.saturating_add(d);
        if k < 0 || k >= cap {
            continue;
        }
        let t = df * ln_r
            + ln_fact_ratio_stirling(m1, del1, k as f64, df)
            + ln_fact_ratio_stirling(m2, del2, (g - k) as f64, -df)
            + ln_fact_ratio_stirling(m3, del3, (m - k) as f64, -df)
            + ln_fact_ratio_stirling(m4, del4, (b - m + k) as f64, df);
        if x * (4.0 - x) - 3.0 <= t {
            return k;
        }
        if x * (x - t) >= 1.0 {
            continue;
        }
        if 2.0 * math::log(x) <= t {
            return k;
        }
    }
}

/// The `k` at which the pmf over its value at the mode, summed in the order mode, +1, −1, +2, …,
/// first reaches `t` (with `end`, `t` less than the whole sum), for `g` of the minority colour, a
/// sample `m` and `rest = N − g − m ≥ 0`. Sums whole blocks and counts, so a draw seldom ends in a
/// mispredicted branch; past an end of the support the terms are 0.
pub(super) fn hyper_invert(end: bool, g: f64, m: f64, rest: f64, mode: i64, t: f64) -> i64 {
    let (mut up, mut down) = (count_f64(mode), count_f64(mode));
    let (mut f_up, mut f_down) = (1.0, 1.0);
    let mut step = || {
        f_up *= (g - up) * (m - up) / ((up + 1.0) * (rest + up + 1.0));
        f_down *= down * (rest + down) / ((g - down + 1.0) * (m - down + 1.0));
        up += 1.0;
        down -= 1.0;
        (f_up, f_down)
    };
    // 160 steps each way: above 10 sd, and all of a shorter support.
    let c = if end {
        let mut f = (0.0, 0.0);
        count_from_end::<321>(t, |i| {
            if i & 1 == 1 {
                f = step();
                f.0
            } else {
                f.1
            }
        })
    } else {
        let (mut s, mut c) = (1.0, 0);
        for _ in 0..40 {
            for _ in 0..4 {
                let (f_up, f_down) = step();
                c += i64::from(t > s) + i64::from(t > s + f_up);
                s += f_up + f_down;
            }
            if t <= s {
                break;
            }
        }
        c
    };
    // An odd count is above the mode.
    let d = (c + 1) / 2;
    mode + if c & 1 == 1 { d } else { -d }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Both forms (factorials to N = 255, Stirling above) against the mass, with empty cells.
    #[test]
    fn hyper_inv_mass_is_one_over_mass() {
        for (nn, g, m) in [
            (2, 1, 1),
            (255, 100, 127),
            (256, 100, 128),
            (1_000, 1, 1),
            (1_000, 2, 500),
            (1 << 40, 1 << 20, 1 << 25),
            (1 << 53, 50, 1 << 52),
        ] {
            let k = hyper_mode(nn, g, m);
            let d = (k as i128 * nn as i128 - g as i128 * m as i128) as f64 / nn as f64;
            let mass = Hypergeometric::new(nn, g, m).unwrap().mass(k);
            let e = hyper_inv_mass(nn, g, m, k, d) * mass - 1.0;
            assert!(e.abs() < 4e-15, "{nn} {g} {m}: {e:e}");
        }
    }

    #[test]
    fn hypergeometric_subnormal_mass() {
        let h = Hypergeometric::new(1462600, 245320, 1358942).unwrap();
        // True mass 1.43e-324 rounds to 0, but the lower tail there is 5.29e-324, one ulp.
        assert_eq!(h.mass(223340), 0.0);
        assert_eq!(h.cdf(223340), 5e-324);
        assert_eq!(h.quantile(5e-324).unwrap(), 223340);
        let h = Hypergeometric::new(20, 7, 12).unwrap();
        assert_eq!(
            h.quantile(-0.5),
            Err(StatError::ProbabilityOutOfRange(-0.5))
        );
    }

    #[test]
    fn hypergeometric_log_mass_near_zero() {
        let h = Hypergeometric::new(624847, 624846, 1).unwrap();
        let want = -1.6003930565350264e-6;
        assert!((h.log_mass(1) / want - 1.0).abs() < 1e-14);
        let h = Hypergeometric::new(1000000, 1, 1).unwrap();
        let want = -1.0000005000003334e-6;
        assert!((h.log_mass(0) / want - 1.0).abs() < 1e-14);
    }
}
