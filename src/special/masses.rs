//! Binomial, Poisson and hypergeometric masses, and the binomial tails.
//!
//! At counts up to `DIRECT_MAX` the binomial and Poisson masses are the plain product of powers and
//! factorials and the hypergeometric one a quotient of factorials, for speed; above it they take the saddle-point
//! forms of `saddle`, the hypergeometric one only from `N` = 1024, with stored `ln n!` between.
#![cfg_attr(not(feature = "dist"), allow(dead_code))]

use crate::dd::{Dd, dd_add, dd_neg, pow_carry, quick_two_sum, two_prod, two_sum};
use crate::math;
use crate::special::incomplete::{beta_reg_parts, pq_from_parts, value_of_dd, value_of_parts};
use crate::special::ln_factorial_table::LN_FACT;
use crate::special::saddle::{bd0, bd0_f64, binom_dev, binom_saddle, stirlerr};

/// Largest `|E|` at which the binomial mass `e^{E}` at `k = 0` or `k = n`
/// keeps `E`, one product `n·ln(1 − p)` or `n·ln p`, as an f64; past it the
/// logarithm is `ln_dd`, at several times the cost.
const MASS_DD_FROM: f64 = 5.0;

/// Largest count of the direct products [`binom_direct`] and
/// [`poisson_direct`]: to it their rounding, `≈ (n/4 + 23)·ε/2`, is below 1e-14.
/// Also the largest `N` of [`hyper_direct`].
const DIRECT_MAX: usize = 255;

/// `i!/64^i`, correctly rounded but for ≈ 1e-30 relative: a double-double
/// product. The scale keeps `i!` in the f64 range past 170 and cancels in
/// `n!/(k!·(n − k)!)` and in [`hyper_direct`]. All are in (2⁻⁸⁹, 2¹⁴⁶).
static FACT: [f64; DIRECT_MAX + 1] = {
    let mut t = [1.0; DIRECT_MAX + 1];
    let (mut hi, mut lo) = (1.0, 0.0);
    let mut i = 1;
    while i <= DIRECT_MAX {
        let c = i as f64 / 64.0;
        let (h, l) = two_prod(hi, c);
        let e = l + lo * c;
        hi = h + e;
        lo = e - (hi - h);
        t[i] = hi;
        i += 1;
    }
    t
};

/// `⌊log₂ x⌋` of a normal `x > 0`.
#[inline(always)]
fn exponent2(x: f64) -> i32 {
    (x.to_bits() >> 52) as i32 - 1023
}

/// Whether `binom_direct(a, b, s)`, `a + b = n`, holds: `n ≤ DIRECT_MAX` and
/// `s^n` surely in the normal f64 range. Every factor and the mass are at least
/// `s^n`. The test is on `n` and `s` alone.
#[inline(always)]
fn binom_direct_holds(n: f64, s: f64) -> bool {
    let e = exponent2(s);
    n <= DIRECT_MAX as f64 && e >= -100 && n as i32 * e >= -1022
}

/// Binomial mass `n!/(a!·b!)·s^a·(1 − s)^b` of integers `a, b ≥ 0`, `n = a +
/// b`, `s` in (0, ½], as that product, where `binom_direct_holds`. Not inlined:
/// inside `binom_mass` it slows the saddle form by about 6 ns.
#[inline(never)]
fn binom_direct(a: f64, b: f64, s: f64) -> f64 {
    let (a, b) = (a as usize, b as usize);
    let n = a + b;
    let (va, ra) = pow_carry(s, 0.0, a, n);
    let (q, ql) = quick_two_sum(1.0, -s);
    let (vb, rb) = pow_carry(q, ql, b, n);
    let c = FACT[n & DIRECT_MAX] / (FACT[a & DIRECT_MAX] * FACT[b & DIRECT_MAX]);
    (c * (1.0 + (ra + rb))) * va * vb
}

/// Poisson mass `e^{−λ}·λ^k/k!` of an integer `k ≥ 1` as that product. `None`
/// past `DIRECT_MAX` and where a factor or the mass could be below the normal
/// f64 range: with `e = ⌊log₂(λ/64)⌋`, `(λ/64)^k ≥ 2^{k·e}`, `k!/64^k < 2¹⁴⁶`
/// and `e^{−λ} > 2^{−1.5·λ}`.
#[inline(always)]
pub(crate) fn poisson_direct(k: i64, lambda: f64) -> Option<f64> {
    let x = lambda / 64.0;
    let e = exponent2(x);
    if k > DIRECT_MAX as i64
        || e < -100
        || lambda > 700.0
        || (1.5 * lambda) as i32 - k as i32 * e > 875
    {
        return None;
    }
    let k = k as usize;
    let (v, r) = pow_carry(x, 0.0, k, k);
    // The quotient first: e^{−λ}·v alone could be subnormal under a normal mass.
    Some(math::exp(-lambda) * (v * (1.0 + r) / FACT[k & DIRECT_MAX]))
}

/// Binomial pmf b(k; n, p) of `k` successes and `rest = n − k` failures,
/// both integers ≥ 0, `p` in [0, 1]: `e^{E}/√f` in Loader's saddle-point form
/// (R's `dbinom_raw`), with the smaller of p, 1 − p as `s` (`1 − p` is exact
/// for p ≥ ½, Sterbenz) and `E` the double-double of [`binom_saddle`], so its
/// size adds no error. For `n ≤ DIRECT_MAX` it is the product of
/// `binom_direct`, at under half the time, where that is in range.
/// The one kernel of `dist::Binomial::mass` and the exact binomial test.
pub(crate) fn binom_mass(k: f64, rest: f64, p: f64) -> f64 {
    // p = 0 / p = 1: all mass on k = 0 / k = n.
    if p <= 0.0 || p >= 1.0 {
        let at = if p <= 0.0 { k == 0.0 } else { rest == 0.0 };
        return if at { 1.0 } else { 0.0 };
    }
    let (a, b, s) = if p <= 0.5 {
        (k, rest, p)
    } else {
        (rest, k, 1.0 - p)
    };
    let n = a + b;
    if a == 0.0 || b == 0.0 {
        let e = if a == 0.0 {
            b * libm::log1p(-s)
        } else {
            a * math::log(s)
        };
        if e.abs() <= MASS_DD_FROM {
            return value_of_parts(1.0, e);
        }
        if !binom_direct_holds(n, s) {
            return value_of_dd(1.0, binom_saddle(a, b, s).0);
        }
    }
    if binom_direct_holds(n, s) {
        return binom_direct(a, b, s);
    }
    let delta = stirlerr(n) - stirlerr(a) - stirlerr(b);
    let e = binom_dev(delta, (a, 0.0), (b, 0.0), s);
    value_of_dd(math::sqrt(n / (core::f64::consts::TAU * a * b)), e)
}

/// The Poisson log pmf's exponent `E = −δ(k) − bd0(k, λ)` (Loader's
/// `dpois_raw`, the log pmf `E − ½·ln(2πk)`) for an integer `k ≥ 1` and `λ >
/// 0`, as a double-double; `k` is one so that a count above 2⁵³ is exact. For a
/// real `k ≥ 8` it is also the exponent of the incomplete gamma prefactor
/// `x^k·e^{−x}/Γ(k) = √(k/2π)·e^{E}` at `λ = x` (`gamma_prefactor`).
pub(crate) fn poisson_exponent(k: Dd, lambda: f64) -> Dd {
    let b = bd0(k, (lambda, 0.0));
    let e = two_sum(-stirlerr(k.0), -b.0);
    (e.0, e.1 - b.1)
}

/// `(P(X ≤ k), P(X > k))` for X ~ Binomial(n, p), `k` and `rest = n − k ≥ 1`
/// integers ≥ 0: `I_{1−p}(n−k, k+1)` and its complement `I_p(k+1, n−k)`,
/// from one kernel call given the exact `p` beside `1 − p`
/// (`beta_reg_parts`), which evaluates the smaller tail directly. `p` is
/// never rebuilt from a rounded `1 − p`, which would put ε/(2p) relative on
/// it (all of it once `p < 2⁻⁵⁴`, where `1 − p` rounds to 1). The guards are
/// on `p` itself for the same reason. For `n ≤ DIRECT_MAX`, `binom_tail_sum`
/// instead, unless its tail is below 1e-290. The one kernel of
/// `dist::Binomial::cdf`/`sf` and the exact binomial test.
pub(crate) fn binom_tails(k: f64, rest: f64, p: f64) -> (f64, f64) {
    let (m, e, complement) = binom_tail_parts(k, rest, p);
    pq_from_parts(m, e, complement)
}

/// [`binom_tails`] before exponentiation: `(m, e, complement)`, `m·e^{e}` the
/// lower tail, or the upper one with `complement`.
pub(crate) fn binom_tail_parts(k: f64, rest: f64, p: f64) -> (f64, f64, bool) {
    if p == 0.0 {
        return (1.0, 0.0, false);
    }
    if p == 1.0 {
        return (0.0, 0.0, false);
    }
    if k + rest <= DIRECT_MAX as f64 {
        let (m, sum, upper) = binom_tail_sum(k, rest, p);
        let t = m * sum;
        if t >= 1e-290 {
            return (t, 0.0, upper);
        }
    }
    beta_reg_parts(rest, k + 1.0, 1.0 - p, p)
}

/// `(m, r, false)` with `P(X ≤ k) = m·r` or `(m, r, true)` with `P(X > k) = m·r`, for
/// X ~ Binomial(k + rest, p), `0 < p < 1`: `m` the mass next to the cut, `r` the sum of the mass
/// ratios away from it, all terms positive and falling.
/// The tail away from the mean `np`, except below `np = ½`, where `P(X > 0) ≈ np` must not be
/// left as `1 −` the other. The one not summed is then at least ¼.
/// Not inlined: inside `beta_root` its loop is slower, by 15% of an interval at n = 250.
#[inline(never)]
pub(crate) fn binom_tail_sum(k: f64, rest: f64, p: f64) -> (f64, f64, bool) {
    let np = (k + rest) * p;
    let upper = k >= np || np < 0.5;
    let q = 1.0 - p;
    // Successes and failures at the cut, swapped for the upper tail.
    let (m, mut i, mut j, odds) = if upper {
        (
            binom_mass(k + 1.0, rest - 1.0, p),
            rest - 1.0,
            k + 1.0,
            p / q,
        )
    } else {
        (binom_mass(k, rest, p), k, rest, q / p)
    };
    let (mut sum, mut t) = (1.0, 1.0);
    while i > 0.0 && t > 0.25 * f64::EPSILON * sum {
        j += 1.0;
        t *= odds * (i / j);
        sum += t;
        i -= 1.0;
    }
    (m, sum, upper)
}

/// The `k`-free part of [`hyper_saddle`] for the hypergeometric of `n` draws
/// from `N` (`big_n`): `(s, flip, E₃, f₃)`, with `s` the smaller of `n/N`,
/// `(N−n)/N`, `flip` set when it is `(N−n)/N`, and `(E₃, f₃)` the third
/// binomial `b(n; N, p)`, for the caller to keep. Zeros below `N` = 1024, where [`LN_FACT`] serves and nothing
/// reads them.
pub(crate) fn hyper_saddle_base(big_n: i64, n: i64) -> (f64, bool, Dd, f64) {
    if big_n < LN_FACT.len() as i64 {
        return (0.0, false, (0.0, 0.0), 0.0);
    }
    let flip = n > big_n - n;
    let (a3, b3, s) = if flip {
        (big_n - n, n, (big_n - n) as f64 / big_n as f64)
    } else {
        (n, big_n - n, n as f64 / big_n as f64)
    };
    let (e3, f3) = binom_saddle(a3 as f64, b3 as f64, s);
    (s, flip, e3, f3)
}

/// `(E, F)` with the hypergeometric mass `f(k) = √F·e^{E}` (`K` = `kk` marked
/// among `N` = `big_n`, `n` drawn), `E` a double-double, for `k` in the
/// support and `n` strictly between 0 and `N`, given [`hyper_saddle_base`].
/// R's `dhyper`: with any `p ∈ (0, 1)`, `f(k) = b(k; K, p)·b(n−k; N−K,
/// p) / b(n; N, p)` (`b` the binomial pmf; the powers of p and 1 − p
/// cancel). `p = n/N` puts all three near their modes; each `b` in
/// `binom_saddle` form with `s` attached to the drawn or undrawn counts.
/// The three `½·ln(2π·a·b/n)` terms combine into `F`, one product.
///
/// Below `N` = 1024 instead `F = 1` and `E` the sum of nine stored `ln n!`: the high parts are multiples of 2⁻³², so
/// their sum is exact, and the low parts give `E` within 1e-24.
pub(crate) fn hyper_saddle(
    (s, flip, e3, f3): (f64, bool, Dd, f64),
    big_n: i64,
    kk: i64,
    n: i64,
    k: i64,
) -> (Dd, f64) {
    let (a1, b1) = (k, kk - k);
    let (a2, b2) = (n - k, big_n - kk - n + k);
    if big_n < LN_FACT.len() as i64 {
        let sum = |is: &[i64]| {
            is.iter().fold((0.0, 0.0), |(h, l), &i| {
                let (hi, lo) = LN_FACT[i as usize & (LN_FACT.len() - 1)];
                (h + hi, l + lo)
            })
        };
        let num = sum(&[kk, big_n - kk, n, big_n - n]);
        let den = sum(&[big_n, a1, b1, a2, b2]);
        return ((num.0 - den.0, num.1 - den.1), 1.0);
    }
    let f = |a: i64, b: i64| {
        let (a, b) = if flip { (b, a) } else { (a, b) };
        binom_saddle(a as f64, b as f64, s)
    };
    let ((e1, f1), (e2, f2)) = (f(a1, b1), f(a2, b2));
    (dd_add(dd_add(e1, e2), dd_neg(e3)), f3 / (f1 * f2))
}

/// `(num, den)` with the hypergeometric mass `f(k) = num/den`, for `k` in the support and `N = big_n ≤ DIRECT_MAX`:
/// the factorials of the four margins of the 2×2 table over `N!` and those of its four cells, from [`FACT`]. Nine
/// rounded factors: the quotient is within 9.9e-16 relative and a normal f64 for every such table.
#[inline(always)]
fn hyper_direct(big_n: i64, kk: i64, n: i64, k: i64) -> (f64, f64) {
    let f = |i: i64| FACT[i as usize & DIRECT_MAX];
    let num = (f(kk) * f(big_n - kk)) * (f(n) * f(big_n - n));
    let den = f(big_n) * ((f(k) * f(kk - k)) * (f(n - k) * f(big_n - kk - n + k)));
    (num, den)
}

/// `1/f(k)` of the hypergeometric, `k` in the support and `d = k − K·n/N` at most 1 in size,
/// `0 < K, n < N`, in plain f64 (within 2e-15 relative) for the sampler. To `N = DIRECT_MAX` the quotient [`hyper_direct`].
/// Above, Stirling's formula for all nine: the powers combine into `Π (E/O)^O` over the four cells of the 2×2 table,
/// `O` the count and `E` its expectation, so the exponent is a sum of `bd0(O, E)` and `δ`.
pub(crate) fn hyper_inv_mass(big_n: i64, kk: i64, n: i64, k: i64, d: f64) -> f64 {
    const TAU: f64 = core::f64::consts::TAU;
    if big_n <= DIRECT_MAX as i64 {
        let (num, den) = hyper_direct(big_n, kk, n, k);
        return den / num;
    }
    let cells = [k, kk - k, n - k, big_n - kk - n + k];
    let margins = [kk, big_n - kk, n, big_n - n];
    let nf = big_n as f64;
    let (mut e, mut num, mut den) = (stirlerr(nf), TAU * nf, 1.0);
    // `O − E` is `d` for all four but for the sign.
    for (o, d) in cells.into_iter().zip([d, -d, -d, d]) {
        if o == 0 {
            // 0! = 1 has no √(2πO).
            e -= d;
            num /= TAU;
        } else {
            let o = o as f64;
            e += bd0_f64(o, o - d, d) + stirlerr(o);
            num *= o;
        }
    }
    for m in margins {
        e -= stirlerr(m as f64);
        den *= m as f64;
    }
    math::sqrt(num / den) * math::exp(e)
}

/// The hypergeometric mass at `k` in the support, support of two or more points, given [`hyper_saddle_base`]:
/// `m·e^{E}` of [`hyper_mass_parts`]. The exponent stays a double-double, so the mass keeps ≈ ε relative even where
/// `ln f(k)` nears −745 (as `exp` of an f64 log it would carry `|ln f|·ε`). `value_of_dd` rescales where `e^{E_hi}`
/// alone would be subnormal. `shift` is added to the exponent (0, or 700 so that a tail sum keeps subnormal terms
/// whole).
pub(crate) fn hyper_mass(
    base: (f64, bool, Dd, f64),
    big_n: i64,
    kk: i64,
    n: i64,
    k: i64,
    shift: f64,
) -> f64 {
    let (m, e) = hyper_mass_parts(base, big_n, kk, n, k);
    value_of_dd(m, (e.0 + shift, e.1))
}

/// `(m, E)` with the hypergeometric mass `f(k) = m·e^{E}`, arguments as for [`hyper_mass`]: the quotient
/// [`hyper_direct`] with `E = 0` to `N = DIRECT_MAX`, above it `m = √F` and `E` of [`hyper_saddle`]. The form depends
/// on `N` alone, so all masses of one distribution come from the same one.
#[inline]
pub(crate) fn hyper_mass_parts(
    base: (f64, bool, Dd, f64),
    big_n: i64,
    kk: i64,
    n: i64,
    k: i64,
) -> (f64, Dd) {
    if big_n <= DIRECT_MAX as i64 {
        let (num, den) = hyper_direct(big_n, kk, n, k);
        return (num / den, (0.0, 0.0));
    }
    let (e, f) = hyper_saddle(base, big_n, kk, n, k);
    (math::sqrt(f), e)
}

#[cfg(test)]
mod tests {
    use super::{binom_direct_holds, binom_mass, binom_tails, poisson_direct};

    /// Both tails against mpmath (60 digits) next to the mean, where the summed side changes (there
    /// and at `np = ½`), at the largest `n`, and at `p` near 0 and 1.
    #[test]
    fn binom_tails_match_mpmath() {
        for (n, k, p, cdf, sf) in [
            (20.0, 5.0, 0.3, 0.41637082944748143, 0.5836291705525186),
            (20.0, 6.0, 0.3, 0.608_009_812_200_924, 0.391_990_187_799_076),
            (
                255.0,
                100.0,
                0.4,
                0.425_608_811_034_177_3,
                0.5743911889658227,
            ),
            (
                255.0,
                101.0,
                0.4,
                0.476_221_059_666_635_1,
                0.5237789403333649,
            ),
            (
                10.0,
                0.0,
                0.049,
                0.605_069_371_210_073,
                0.394_930_628_789_927,
            ),
            (10.0, 0.0, 0.051, 0.5924642154142398, 0.40753578458576021),
            (5.0, 0.0, 1e-200, 1.0, 5e-200),
            (50.0, 2.0, 1e-12, 1.0, 1.95999999993091e-32),
            (50.0, 47.0, 0.9999999999990905, 1.4745401136242042e-32, 1.0),
            (200.0, 9.0, 0.5, 7.672437396526704e-46, 1.0),
        ] {
            let got = binom_tails(k, n - k, p);
            for (got, want) in [(got.0, cdf), (got.1, sf)] {
                assert!(
                    (got / want - 1.0).abs() < 4e-15,
                    "{n} {k} {p}: {got:e} vs {want:e}"
                );
            }
        }
    }

    /// The direct products against mpmath: at counts 255 and 256 (the saddle
    /// form), for `p` on both sides of ½, and where `s^n` is at the edge of the
    /// normal range.
    #[test]
    fn direct_mass_matches_mpmath() {
        let close = |got: f64, want: f64| {
            assert!(
                (got / want - 1.0).abs() <= 1e-14,
                "got {got:e}, want {want:e}"
            );
        };
        for (n, p, k, want) in [
            (50.0, 0.3, 15.0, 0.122_346_861_835_401_46),
            (
                255.0,
                0.351_010_156_167_193_55,
                0.0,
                1.320_275_688_706_019_3e-48,
            ),
            (
                255.0,
                0.081_449_969_912_191_21,
                200.0,
                4.714_397_882_536_175e-164,
            ),
            (256.0, 0.3, 77.0, 0.054_283_251_817_781_424),
            (
                120.0,
                0.994_337_797_681_220_7,
                40.0,
                1.582_011_588_492_100_7e-148,
            ),
            (255.0, 0.0625, 255.0, 8.900_295_434_028_806e-308),
            (10.0, 1e-30, 10.0, 1.000_000_000_000_000_9e-300),
        ] {
            close(binom_mass(k, n - k, p), want);
        }
        assert!(binom_direct_holds(255.0, 0.0625) && !binom_direct_holds(255.0, 0.0624));
        assert!(!binom_direct_holds(256.0, 0.3));
        for (lambda, k, want) in [
            (4.5, 4, 0.189_807_620_540_124_4),
            (76.231_857_657_633_73, 254, 6.870_395_588_554_843e-58),
            (207.0, 255, 1.407_100_967_286_705_6e-4),
            (690.0, 255, 5.226_013_759_038_338e-81),
        ] {
            close(poisson_direct(k, lambda).unwrap(), want);
        }
        assert!(poisson_direct(256, 207.0).is_none() && poisson_direct(170, 1.05).is_none());
    }
}
