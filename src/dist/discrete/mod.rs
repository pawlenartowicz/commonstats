//! The 6 discrete distributions of the `dist` suite.
//!
//! Quantile strategy: `Binomial`, `Poisson`, `NegBinomial`, and `Hypergeometric`
//! delegate to `discrete_quantile` (as `Bernoulli` does on its two points), which starts at a Cornish–Fisher guess,
//! gallops to bracket and bisects for the smallest `k` with `cdf(k) ≥ p`
//! (`sf(k) ≤ 1 − p` above ½). `Geometric` inverts its CDF in closed form, and uses
//! the search next to a tie.
//!
//! Above 2⁵³, where `k` is not always an f64, masses, `cdf` and `sf` take it
//! exactly, so neighbouring `k` stay apart (`Hypergeometric` rejects such a
//! population; `Geometric` rounds `k` to f64 in `cdf`, `sf` and `log_mass`, and
//! in `mass` while `|(k − 1)·ln(1 − p)| ≤ 30`): against mpmath, for parameters up to 9.2e18, masses are within
//! 4e-14 relative, log masses within 2e-16, and `cdf` and `sf` within 5e-13 from
//! 1e-300 up. A quantile there is the true integer, or
//! one off where the `cdf` error reaches a share of the mass of one `k`. Below `p = 1e-305`
//! the quantiles compare the `cdf` before it is rounded to the subnormal grid.
//!
//! Ties: a `p` that passes `cdf(k)` only by rounding counts as equal to it, so the
//! quantile is `k` (`TIE_REL`): `Bernoulli::new(0.1)?.quantile(0.9)` is 0, and
//! `quantile(cdf(k))` is `k` for a normal `cdf(k)` that differs from its neighbours in
//! f64 (`Geometric` with a success probability below about 1e-14 excepted). Limits: a `p` meant to be above `cdf(k)` by less than 1e-13 of the smaller
//! tail also gives `k`; and a success probability near 1 carries its own rounding, so
//! `Binomial::new(2, 0.9999)?.quantile(1e-8)` is 1, as it is for the f64 0.9999.
//!
//! <!-- accuracy:begin -->
//! ## Accuracy
//!
//! Worst relative error against the reference values (285160 rows). A cell shows the worst error in the bulk, then the worst over every row; "none" means no row of that function is in the bulk, and a dash means the function has no rows. The bulk is the regimes bulk, mean and mode, and quantile levels 0.01 to 0.99, with every shape parameter between 1e-3 and 1e6. `(n fail)` counts rows that miss the pass rule: relative error at most 1e-14, or at most 1e-12 with r at most 10, where r is the error in units of 2⁻⁵² times the condition scale of the row. A log-valued row whose exp(T) is a normal f64 with |T| above 1 must also have an absolute error at most 1e-12, with r at most 10 when it exceeds 1e-14.
//!
//! | Distribution | mass | log_mass | cdf | sf | quantile |
//! |---|---|---|---|---|---|
//! | Bernoulli | none / 7.9e-17 | none / 1.0e-16 | none / 7.9e-17 | none / 1.7e-25 | 0.0e+00 / 0.0e+00 |
//! | Binomial | 1.8e-15 / 3.2e-15 | 1.9e-16 / 2.2e-16 | 1.4e-14 / 1.4e-14 | 1.4e-14 / 3.8e-14 | 0.0e+00 / 0.0e+00 |
//! | Poisson | 2.2e-15 / 2.9e-15 | 1.9e-16 / 2.1e-16 | 3.0e-15 / 3.0e-15 | 2.6e-15 / 2.6e-15 | 0.0e+00 / 0.0e+00 |
//! | Geometric | 8.3e-16 / 4.5e-15 | 1.3e-16 / 2.8e-16 | 1.3e-16 / 2.2e-16 | 6.5e-16 / 1.1e-13 | 0.0e+00 / 0.0e+00 |
//! | NegBinomial | 3.7e-16 / 3.5e-15 | 1.8e-16 / 9.8e-16 | 7.9e-15 / 1.7e-14 | 2.1e-14 / 2.1e-14 | 0.0e+00 / 0.0e+00 |
//! | Hypergeometric | 4.3e-16 / 5.1e-16 | 2.2e-16 / 6.0e-16 | 6.4e-16 / 9.0e-16 | 6.5e-16 / 8.0e-16 | 0.0e+00 / 0.0e+00 |
//!
//! - Exception for `Geometric.cdf` when `p <= 1e-15`: quantile(cdf(k)) gives k + 1: the quantile is exact for its input, but the f64 cdf there is up to 1 ulp high while neighbouring cdf values are about 4.5 ulps apart (cdf(693147180559945) is 0.5000000000000001, true 0.50000000000000004551) (2 points).
//! <!-- accuracy:end -->

mod bernoulli;
mod binomial;
mod geometric;
mod hypergeometric;
mod neg_binomial;
mod poisson;

pub use bernoulli::Bernoulli;
pub use binomial::Binomial;
pub use geometric::Geometric;
pub use hypergeometric::Hypergeometric;
pub use neg_binomial::NegBinomial;
pub use poisson::Poisson;

use crate::dist::DiscreteCdf;
use crate::error::{StatError, check_prob};
use crate::math;
use crate::special::elementary::stirling_del;
use crate::special::incomplete::value_of_parts;

/// Cornish–Fisher guess for the `p`-quantile of a distribution with the given
/// mean, sd and skewness: `μ + σ·(z + γ(z² − 1)/6)`, `z = −√2·erfc_inv(2p)`.
/// The skewness term is dropped where it exceeds `|z|` (far tails) or is not
/// finite. Only a starting point for `discrete_quantile`; may be ±inf or NaN.
fn cornish_fisher_guess(mean: f64, sd: f64, skew: f64, p: f64) -> f64 {
    let z = -core::f64::consts::SQRT_2 * crate::special::erfc_inv(2.0 * p);
    let corr = skew * (z * z - 1.0) / 6.0;
    let corr = if corr.abs() > z.abs() || !corr.is_finite() {
        0.0
    } else {
        corr
    };
    mean + sd * (z + corr)
}

/// The smallest integer `k ≥ lo` (and `≤ hi` when bounded) with `cdf(k) ≥ p`
/// for `p ≤ ½`, and with `sf(k) ≤ 1 − p` for `p > ½`, up to the tie tolerance of
/// `discrete_search`.
/// `p ∉ [0,1]` → `ProbabilityOutOfRange`; `p = 0` → `lo`. The only quantile
/// search: a distribution passes its guess and bounds and has no loop of its own.
///
/// Starts at the rounded `guess` (clamped into the support), gallops with
/// steps 1, 2, 4, … until the answer is bracketed, then bisects, so it costs
/// about 2 `cdf` calls when the guess is right and `O(log distance)` otherwise.
/// Every comparison uses the direct `cdf` or `sf`, never a running sum of
/// masses. On unbounded support, if `i64::MAX` fails the comparison the quantile is not an `i64` and
/// the result is `DomainError`, never a clamped `k`; so it is at `p = 1`, which on bounded support is `hi`.
///
/// Below `p = 1e-305` a cdf rounds to the subnormal grid. There the comparison is on `margin_700(k)`:
/// `(cdf(k) − p)·e^{700}` from the unrounded lower tail, or any value of that sign where the cdf is far above `p`.
// Inlined because the separate call costs `Bernoulli::quantile` a third of its time on WASM.
#[inline]
fn discrete_quantile<D: DiscreteCdf + ?Sized>(
    d: &D,
    p: f64,
    lo: i64,
    hi: Option<i64>,
    guess: f64,
    margin_700: &dyn Fn(i64) -> f64,
) -> Result<i64, StatError> {
    check_prob(p)?;
    if p == 0.0 {
        return Ok(lo);
    }
    if p == 1.0 {
        return hi.ok_or(StatError::DomainError("quantile exceeds i64::MAX"));
    }
    if p < 1e-305 {
        return discrete_search(margin_700, (TIE_REL * (p * EXP_700), 0.0), lo, hi, guess);
    }
    // The cdf rounds to 1 for p near 1 and stops the search early; the sf keeps
    // its digits there, and `1 - p` is exact for p > ½.
    let q = 1.0 - p;
    if p <= 0.5 {
        discrete_search(&|k| d.cdf(k) - p, (TIE_REL * p, 0.0), lo, hi, guess)
    } else {
        discrete_search(&|k| q - d.sf(k), (TIE_REL * q, HALF_ULP_1), lo, hi, guess)
    }
}

/// Tie tolerance, relative to the tail compared. The worst `cdf` or `sf` error in the
/// accuracy table is 3.8e-14 (1.1e-13 for `Geometric` at a huge `k`).
const TIE_REL: f64 = 1e-13;
/// Half an ulp of a `p` in (½, 1): how far `1 − p` can be from the decimal or the
/// `cdf` that `p` is the rounding of.
const HALF_ULP_1: f64 = f64::EPSILON / 4.0;

/// The smallest integer `k ≥ lo` (and `≤ hi` when bounded) at which the
/// non-decreasing `margin` (how far step `k` is past `p`) is at least 0; the
/// search of `discrete_quantile`.
///
/// Returns `k − 1` instead where `p` is past that step by rounding only: by at
/// most `half_ulp + rel`, and by less than it is short of step `k`. `rel` is capped at
/// 1/64 of the distance to step `k`, so steps closer together than the
/// tolerance (a very wide distribution) stay apart.
///
/// One copy for every distribution (`&dyn Fn`, never inlined), as
/// `special::inverse::bracketed_newton`.
#[inline(never)]
fn discrete_search(
    margin: &dyn Fn(i64) -> f64,
    (rel, half_ulp): (f64, f64),
    lo: i64,
    hi: Option<i64>,
    guess: f64,
) -> Result<i64, StatError> {
    let top = hi.unwrap_or(i64::MAX);
    // `as` saturates and maps NaN to 0.
    let k0 = (math::floor(guess + 0.5) as i64).max(lo).min(top);
    let m0 = margin(k0);
    // `bad`: margin below 0; `good`: margin at least 0.
    let (mut bad, mut good);
    let mut step = 1i64;
    if m0 >= 0.0 {
        good = (k0, m0);
        loop {
            if good.0 == lo {
                return Ok(lo);
            }
            let t = good.0.saturating_sub(step).max(lo);
            let m = margin(t);
            if m >= 0.0 {
                good = (t, m);
                step = step.saturating_mul(2);
            } else {
                bad = (t, m);
                break;
            }
        }
    } else {
        bad = (k0, m0);
        loop {
            if bad.0 >= top {
                return match hi {
                    Some(h) => Ok(h),
                    None => Err(StatError::DomainError("quantile exceeds i64::MAX")),
                };
            }
            let t = bad.0.saturating_add(step).min(top);
            let m = margin(t);
            if m >= 0.0 {
                good = (t, m);
                break;
            }
            bad = (t, m);
            step = step.saturating_mul(2);
        }
    }
    while good.0 - bad.0 > 1 {
        let mid = bad.0 + (good.0 - bad.0) / 2;
        let m = margin(mid);
        if m >= 0.0 {
            good = (mid, m);
        } else {
            bad = (mid, m);
        }
    }
    let (gap, above) = (-bad.1, good.1);
    let tied = gap < above && gap <= half_ulp + rel.min(above / 64.0);
    Ok(if tied { bad.0 } else { good.0 })
}

/// `e^{700}`, the scale at which a `p` below 1e-305 is compared.
const EXP_700: f64 = 1.014_232_054_735_004_5e304;

/// `P(X ≤ k) ≥ p` for a `p` below 1e-305, both sides times e^{700}: a subnormal `cdf`
/// itself would be rounded to the few bits it has. `(m, e, upper)` is the tail
/// `m·e^{e}` a kernel evaluated, the upper one with `upper`.
fn subnormal_margin((m, e, upper): (f64, f64, bool), p: f64) -> f64 {
    if upper {
        1.0 - value_of_parts(m, e) - p
    } else {
        m * math::exp(e + 700.0) - p * EXP_700
    }
}

/// Variance from which BTRS and PTRS take their
/// position uniform `u` from `uniform52` (2⁵² grid) instead of `uniform`
/// (2³²). A grid of `G` values hits each `k` near the mode with only ≈
/// `G/(2.8·σ)` of them (the proposal's slope in `u` at the centre is
/// `4a + b ≈ 1.1·b ≈ 2.8·σ`), and each
/// single probability is off by up to one grid point, a relative ≈ 2.8·σ/G.
/// With `G = 2³²` that is 6.5e-7 at this threshold (1.54·10⁶ points per `k`,
/// counted at `λ = 10⁶`), 6.5e-4 at `σ² = 10¹²`, 20% at 10¹⁷; with `G = 2⁵²`
/// it stays ≤ 1.9e-6 up to `σ² = 9.2·10¹⁸` (`i64::MAX`). Below the threshold
/// the 32-bit `u` is fine enough. The acceptance
/// uniform `v` stays 32-bit: it is only compared against the acceptance ratio,
/// which its grid moves by ≤ 2⁻³² absolute whatever the variance.
const FINE_U_FROM: f64 = 1e6;

/// `lnΓ(m+1) − lnΓ(k+1) + d·ln m` for `m ≥ 8`, `k ≥ 0` an integer (as an
/// f64, so a caller's saturated `i64` draw never enters), and `d = k − m`
/// supplied without cancellation; `del_m = δ(m)`. With
/// Stirling's `lnΓ(x+1) = (x+½)·ln x − x + ½·ln 2π + δ(x)` (`δ` =
/// `stirling_del`) it equals `d − (k+½)·ln(k/m) + δ(m) − δ(k)`, which never
/// forms the two log-gammas of size `m·ln m`; absolute error ≈ ε·|d|. `ln(k/m)`
/// is `log1p(d/m)` near `k = m`; below `m/2` the quotient `k/m` is formed
/// directly, as it has no cancellation there and `1 + d/m` would round to 0
/// once `k/m < ε`. `k < 8` is outside `δ`'s range and takes the log-gammas
/// directly: there the value is ≈ −m, so their ε·m·ln m rounding is small
/// relative to it.
fn ln_fact_ratio_stirling(m: f64, del_m: f64, k: f64, d: f64) -> f64 {
    if k < 8.0 {
        crate::special::ln_gamma(m + 1.0) - crate::special::ln_gamma(k + 1.0) + d * math::log(m)
    } else {
        let ln_km = if d < -0.5 * m {
            math::log(k / m)
        } else {
            libm::log1p(d / m)
        };
        d - (k + 0.5) * ln_km + del_m - stirling_del(k)
    }
}

/// `⌊x⌋` as an `i64` (saturating) and as an f64. By casts: baseline x86-64 has no rounding
/// instruction, so `math::floor` is a call there.
#[inline(always)]
fn floor_i64(x: f64) -> (i64, f64) {
    let t = x as i64;
    let t = t.saturating_sub(i64::from(t as f64 > x));
    (t, t as f64)
}

/// Mean below which `Binomial` (of the rarer outcome) and `Poisson` draw by inversion: the measured
/// crossover with their rejection samplers.
const INVERT_BELOW: f64 = 25.0;

/// The `k` with `F(k − 1) < t ≤ F(k)`, `F(k) = Σ_{j≤k} f(j)`, `f(0) = 1`, `f(j) = f(j − 1)·(a/j − r)`:
/// the pmf of `Poisson(a)` (`r = 0`) or `Binom(a/r − 1, ·)` over its value at 0. Sums whole blocks and
/// counts, so a draw does not end in a mispredicted branch. With `end`, `t` is the distance from
/// `F(∞)` instead. Otherwise `t < (1 − 2⁻¹⁰)·F(∞)`, which 48 terms reach for a mean below 25.
fn invert_from_0(end: bool, t: f64, a: f64, r: f64) -> i64 {
    const INV: [f64; 48] = {
        let mut v = [0.0; 48];
        let mut i = 0;
        while i < 48 {
            v[i] = 1.0 / (i + 1) as f64;
            i += 1;
        }
        v
    };
    #[inline(always)]
    fn walk<const BLOCK: usize>(inv: &[f64], t: f64, a: f64, r: f64) -> i64 {
        let (mut f, mut s, mut k) = (1.0, 1.0, 0);
        for block in inv.chunks_exact(BLOCK) {
            for i in block {
                k += i64::from(t > s);
                f *= a * i - r;
                s += f;
            }
            if t <= s {
                break;
            }
        }
        k
    }
    if end {
        let mut f = 1.0;
        return count_from_end::<128>(t, |i| {
            f *= a / i as f64 - r;
            f
        });
    }
    if a < 5.0 {
        walk::<8>(&INV, t, a, r)
    } else {
        walk::<16>(&INV, t, a, r)
    }
}

/// The largest `i < N` with `Σ_{j≥i} f(j) ≥ t`, else 0; `f` is called with 1, 2, …. Summed from the
/// far end, as a sum from the front cannot resolve a tail below its own rounding.
#[cold]
#[inline(never)]
fn count_from_end<const N: usize>(t: f64, mut f: impl FnMut(usize) -> f64) -> i64 {
    let mut v = [0.0; N];
    for (i, x) in v.iter_mut().enumerate().skip(1) {
        *x = f(i);
    }
    let (mut s, mut i) = (0.0, N - 1);
    while i > 0 {
        s += v[i];
        if s >= t {
            break;
        }
        i -= 1;
    }
    i as i64
}

#[cfg(test)]
mod tests;
