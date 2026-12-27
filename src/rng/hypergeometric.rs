//! One hypergeometric draw, shared by `dist::Hypergeometric` and the
//! permutation null of a contingency table, which needs no feature.
use super::{RandomSource, uniform, uniform_fine_ends};
use crate::math::{self, count_f64};
use crate::special::elementary::stirling_del;
use crate::special::masses::hyper_inv_mass;

/// The successes among `n` draws without replacement from a population of `nn`
/// with `kk` successes, `0 ≤ kk, n ≤ nn ≤ 2⁵³`. The method is described at the
/// sampler of `dist::Hypergeometric`.
pub(crate) fn hypergeometric_draw<R: RandomSource + ?Sized>(
    nn: i64,
    kk: i64,
    n: i64,
    rng: &mut R,
) -> i64 {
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

/// `⌊(n + 1)(K + 1)/(N + 2)⌋`.
pub(crate) fn hyper_mode(big_n: i64, k: i64, n: i64) -> i64 {
    if big_n < 1 << 31 {
        // `u32` tells the compiler that the divisor is not 0.
        ((n + 1) as u64 * (k + 1) as u64 / (u64::from(big_n as u32) + 2)) as i64
    } else {
        // Both products overflow i64 from about 3e9, and the division costs several times more.
        ((n as i128 + 1) * (k as i128 + 1) / (big_n as i128 + 2)) as i64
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
/// mode are ≥ 8; `hypergeometric_draw` calls it from `HRUA_FROM_SD`.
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
pub(crate) fn hyper_invert(end: bool, g: f64, m: f64, rest: f64, mode: i64, t: f64) -> i64 {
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
pub(crate) fn ln_fact_ratio_stirling(m: f64, del_m: f64, k: f64, d: f64) -> f64 {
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
pub(crate) fn floor_i64(x: f64) -> (i64, f64) {
    let t = x as i64;
    let t = t.saturating_sub(i64::from(t as f64 > x));
    (t, t as f64)
}

/// The largest `i < N` with `Σ_{j≥i} f(j) ≥ t`, else 0; `f` is called with 1, 2, …. Summed from the
/// far end, as a sum from the front cannot resolve a tail below its own rounding.
#[cold]
#[inline(never)]
pub(crate) fn count_from_end<const N: usize>(t: f64, mut f: impl FnMut(usize) -> f64) -> i64 {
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
