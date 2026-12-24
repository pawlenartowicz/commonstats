//! Draws of the standard normal, the standard Exponential and the Gamma, for the
//! samplers of `continuous`, `discrete` and `multivariate`.
//!
//! The first two use the ziggurat method: Marsaglia & Tsang (2000), "The
//! Ziggurat Method for Generating Random Variables", J. Stat. Softw. 5(8); with
//! the layer and the position taken from separate bits, as in Doornik (2005),
//! "An Improved Ziggurat Method to Generate Normal Random Samples", University
//! of Oxford working paper.

use crate::dist::ziggurat_table;
use crate::math;
use crate::rng::{RandomSource, TWO_M52, plus_half, uniform, uniform64_of};

/// A uniform on the odd multiples of 2⁻⁵³ in `(0, 1)` from the top 52 bits of a word: never 0, so
/// neither is a ziggurat draw.
#[inline(always)]
fn unit52(w: u64) -> f64 {
    plus_half(w >> 12) * TWO_M52
}

/// One standard normal draw by the ziggurat, one 64-bit word on about 99% of
/// draws, more on a rejection or in the tail (beyond `r ≈ 3.654`, reached on
/// about 1 draw in 3,900). Reaches about ±13.
// Never inlined on wasm32: at `opt-level = "s"` every sampler would carry its own copy of the ziggurat.
#[cfg_attr(not(target_arch = "wasm32"), inline)]
#[cfg_attr(target_arch = "wasm32", inline(never))]
pub(super) fn std_normal_draw<R: RandomSource + ?Sized>(rng: &mut R) -> f64 {
    normal_ziggurat(|| rng.next_u64())
}

/// The normal ziggurat on 64-bit words from `word` (Marsaglia & Tsang 2000).
/// The right half of `exp(−x²/2)` is cut into 256 layers of equal area
/// (`ziggurat_table`, edges `X` decreasing, `F[i] = f(X[i])`): layer `i ≥ 1`
/// is the box `[0, X[i]] × [F[i], F[i+1]]`, and layer 0 the box `[0, r]` below
/// `f(r)` plus the tail beyond `r = X[1]`, with `X[0]` its width as one box.
/// One word picks a layer (low 8 bits), a sign (bit 8) and a position (top 52
/// bits), from separate bits (Doornik 2005: shared bits skew the draws). The
/// point `x = u·X[i]` is accepted at once inside `X[i+1]`, where the box lies
/// under the curve; past it, layer 0 goes to [`normal_tail`], and any other
/// layer draws a height in its box and keeps `x` if the height is under the
/// curve, else starts over.
// Native: always inlined, as `gamma_draw`.
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
#[cfg_attr(target_arch = "wasm32", inline)]
fn normal_ziggurat(mut word: impl FnMut() -> u64) -> f64 {
    let (x_edge, f_edge) = (&ziggurat_table::NORMAL_X, &ziggurat_table::NORMAL_F);
    loop {
        let w = word();
        let i = (w & 0xff) as usize;
        let x = unit52(w) * x_edge[i];
        let z = if x < x_edge[i + 1] {
            x
        } else if i == 0 {
            normal_tail(&mut word)
        } else {
            let h = unit52(word());
            if f_edge[i] + h * (f_edge[i + 1] - f_edge[i]) >= math::exp(-0.5 * x * x) {
                continue;
            }
            x
        };
        // Sign by xor of the sign bit: the half is a coin flip, so a branch mispredicts half the time.
        return f64::from_bits(z.to_bits() ^ (((w >> 8) & 1) << 63));
    }
}

/// The normal beyond `r = NORMAL_X[1]`, exactly (Marsaglia's tail method):
/// `r + a` with `a = −ln(u₁)/r`, accepted when `−2·ln(u₂) > a²`, the uniforms
/// from [`uniform64_of`] (two words per attempt). With `u₂ ≥ 2⁻⁶⁴` an accepted
/// `a` is below `√(128·ln 2) ≈ 9.42`, so the draw stays below about 13.07.
fn normal_tail(mut word: impl FnMut() -> u64) -> f64 {
    let r = ziggurat_table::NORMAL_X[1];
    loop {
        let a = -math::log(uniform64_of(word())) / r;
        let b = -math::log(uniform64_of(word()));
        if 2.0 * b > a * a {
            return r + a;
        }
    }
}

/// One standard Exponential draw: the sampler behind `Exponential` and
/// `Weibull`.
// wasm32: one copy, as `std_normal_draw`.
#[cfg_attr(not(target_arch = "wasm32"), inline)]
#[cfg_attr(target_arch = "wasm32", inline(never))]
pub(super) fn std_exp_draw<R: RandomSource + ?Sized>(rng: &mut R) -> f64 {
    exp_ziggurat(|| rng.next_u64())
}

/// The Exponential ziggurat on 64-bit words from `word`: the construction of
/// [`normal_ziggurat`] on `f(x) = exp(−x)` (`EXP_X`, `EXP_F`), without the sign
/// bit. The tail beyond `r = EXP_X[1] ≈ 7.697` is `r` plus a fresh standard
/// Exponential, `−ln u` with `u` from [`uniform64_of`]; it reaches `r + 64·ln 2
/// ≈ 52.1`.
// Native: always inlined, as `gamma_draw`.
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
#[cfg_attr(target_arch = "wasm32", inline)]
fn exp_ziggurat(mut word: impl FnMut() -> u64) -> f64 {
    let (x_edge, f_edge) = (&ziggurat_table::EXP_X, &ziggurat_table::EXP_F);
    loop {
        let w = word();
        let i = (w & 0xff) as usize;
        let x = unit52(w) * x_edge[i];
        if x < x_edge[i + 1] {
            return x;
        }
        if i == 0 {
            return x_edge[1] - math::log(uniform64_of(word()));
        }
        let h = unit52(word());
        if f_edge[i] + h * (f_edge[i + 1] - f_edge[i]) < math::exp(-x) {
            return x;
        }
    }
}

/// One `Gamma(α, 1)` draw, `α > 0`; see the `Gamma` sampler doc. Takes `α`
/// rather than a `Gamma` so the `NegBinomial` mixture can call it per draw.
/// The normal `z` is [`std_normal_draw`].
/// For `α ≥ 1`, `d·v` with `d = α − ⅓`, `v = (1 + c·z)³`, `c = 1/√(9d)`,
/// `z ~ N(0, 1)`, accepted by the squeeze `u < 1 − 0.0331·z⁴` or else by
/// `ln u < z²/2 + d·(1 − v + ln v)`. For `α < 1`, `Gamma(α + 1)·U^{1/α}` (same
/// paper), `−ln U` an Exponential draw taken first; the power
/// underflows to 0 for small `α` ([`ln_gamma_draw`] keeps it in log form).
/// `α = 1` is an Exponential draw and `α = ½` half the square of a normal.
// Always inlined on native targets, as are the two ziggurats and `gamma_draw_ge1`: in a program
// with several samplers the compiler otherwise keeps one shared copy of each, and every draw pays
// a call. Plain `inline` on wasm32, where the copies cost code size.
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
#[cfg_attr(target_arch = "wasm32", inline)]
pub(super) fn gamma_draw<R: RandomSource + ?Sized>(shape: f64, rng: &mut R) -> f64 {
    if shape < 1.0 {
        if shape == 0.5 {
            let z = std_normal_draw(rng);
            return 0.5 * z * z;
        }
        let boost = math::exp(-std_exp_draw(rng) / shape);
        return gamma_draw_ge1(shape + 1.0, rng) * boost;
    }
    if shape == 1.0 {
        return std_exp_draw(rng);
    }
    gamma_draw_ge1(shape, rng)
}

/// The `α ≥ 1` rejection loop of [`gamma_draw`], kept out of it so `gamma_draw` is not recursive and inlines.
// Native: always inlined, as `gamma_draw`; with a ziggurat inside, the compiler would keep it separate.
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
#[cfg_attr(target_arch = "wasm32", inline)]
fn gamma_draw_ge1<R: RandomSource + ?Sized>(shape: f64, rng: &mut R) -> f64 {
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / math::sqrt(9.0 * d);
    // Rejection loop: each pass accepts with probability above 0.95 for every
    // finite shape; `shape` is finite and positive (checked in `new`).
    loop {
        let z = std_normal_draw(rng);
        let t = 1.0 + c * z;
        if t <= 0.0 {
            continue;
        }
        let v = t * t * t;
        let u = uniform(rng);
        let z2 = z * z;
        if u < 1.0 - 0.0331 * z2 * z2 || math::log(u) < 0.5 * z2 + d * (1.0 - v + math::log(v)) {
            return d * v;
        }
    }
}

/// Shape from which the compositions take a [`gamma_draw`] as it is and not its log: an Exponential
/// draw is at most 52.1, so the boost `U^{1/α}` is at least `e⁻⁵²¹`, far above underflow.
pub(super) const DIRECT_FROM: f64 = 0.1;

/// `(ln G, ln U)` with `ln G + ln U/α` the log of a `Gamma(α, 1)` draw: below
/// `DIRECT_FROM`, `G ~ Gamma(α + 1)` and `U` the boost uniform; from there up, `ln U = 0`.
/// The same words in the same order as [`gamma_draw`].
fn ln_gamma_draw_parts<R: RandomSource + ?Sized>(shape: f64, rng: &mut R) -> (f64, f64) {
    if shape < DIRECT_FROM {
        let ln_u = -std_exp_draw(rng);
        (math::log(gamma_draw(shape + 1.0, rng)), ln_u)
    } else {
        (math::log(gamma_draw(shape, rng)), 0.0)
    }
}

/// The log of one `Gamma(α, 1)` draw, `α > 0`, from the same words in the same
/// order as [`gamma_draw`] (a variable number of words). It stays finite where
/// `gamma_draw` underflows to 0, until `ln U/α` itself overflows (`α` below
/// about 2.5e-307).
pub(super) fn ln_gamma_draw<R: RandomSource + ?Sized>(shape: f64, rng: &mut R) -> f64 {
    let (ln_g, ln_u) = ln_gamma_draw_parts(shape, rng);
    ln_g + ln_u / shape
}

/// `(ln G₁, ln G₂)` for `G₁ ~ Gamma(a)` drawn before `G₂ ~ Gamma(b)`. Where both
/// logs are `−∞` (`ln U/α` beyond f64), the side with the larger `|ln U|/α`,
/// compared as `ln U₁·b` against `ln U₂·a`, keeps `−∞` and the other becomes 0,
/// so their difference is `±∞` and not NaN.
pub(super) fn ln_gamma_pair_draw<R: RandomSource + ?Sized>(
    a: f64,
    b: f64,
    rng: &mut R,
) -> (f64, f64) {
    let (g1, u1) = ln_gamma_draw_parts(a, rng);
    let (g2, u2) = ln_gamma_draw_parts(b, rng);
    let (l1, l2) = (g1 + u1 / a, g2 + u2 / b);
    if l1 == f64::NEG_INFINITY && l2 == f64::NEG_INFINITY {
        return if u1 * b < u2 * a {
            (f64::NEG_INFINITY, 0.0)
        } else {
            (0.0, f64::NEG_INFINITY)
        };
    }
    (l1, l2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dist::{ContinuousCdf, Normal};
    use crate::rng::CommonStatsRng;

    // A word that picks layer 0 at its largest position: past `r`, so the draw enters the tail.
    const TAIL_WORD: u64 = (u64::MAX >> 12) << 12;

    // The tail's extreme inputs: `u₂ = 2⁻⁶⁴` (word 0) with `a` just under its bound `√(128·ln 2)`
    // gives the largest draws, in both signs; `u₁ = u₂ = 2⁻⁶⁴` is rejected and the next words finish.
    #[test]
    fn normal_ziggurat_tail_reach() {
        let r = ziggurat_table::NORMAL_X[1];
        let a = 0.999 * libm::sqrt(128.0 * core::f64::consts::LN_2);
        let w1 = (math::exp(-r * a) * 2f64.powi(64)) as u64;
        for sign in [0u64, 1] {
            let mut ws = [TAIL_WORD | (sign << 8), w1, 0].into_iter();
            let z = normal_ziggurat(|| ws.next().unwrap());
            assert!(z.is_finite() && z.abs() >= 12.3, "{z}");
            assert_eq!(z.is_sign_negative(), sign == 1);
        }
        let mut rng = CommonStatsRng::new(1, 0);
        let mut ws = [TAIL_WORD, 0, 0].into_iter();
        let z = normal_ziggurat(|| ws.next().unwrap_or_else(|| rng.next_u64()));
        assert!(z.is_finite() && z >= r, "{z}");
    }

    // Counts within 5 binomial SE of `n·p`.
    fn near_rate(count: usize, n: usize, p: f64, what: &str, t: f64) {
        let (nf, c) = (n as f64, count as f64);
        let se = libm::sqrt(nf * p * (1.0 - p));
        assert!(
            (c - nf * p).abs() <= 5.0 * se,
            "{what} {t}: {count} against {}",
            nf * p
        );
    }

    // The tail on its own (10⁷ draws): counts above 4, 5 and 6 at the conditional rates
    // `sf(t)/sf(r)`; and 10⁷ full draws: the count of `|z| > 4` at `2·sf(4)`.
    #[test]
    fn normal_ziggurat_tail_frequency() {
        const N: usize = 10_000_000;
        let n01 = Normal::new(0.0, 1.0).unwrap();
        let r = ziggurat_table::NORMAL_X[1];
        let mut rng = CommonStatsRng::new(3, 0);
        let mut above = [0usize; 3];
        for _ in 0..N {
            let x = normal_tail(|| rng.next_u64());
            for (c, t) in above.iter_mut().zip([4.0, 5.0, 6.0]) {
                *c += (x > t) as usize;
            }
        }
        for (c, t) in above.into_iter().zip([4.0, 5.0, 6.0]) {
            near_rate(c, N, n01.sf(t) / n01.sf(r), "tail above", t);
        }
        let mut rng = CommonStatsRng::new(3, 1);
        let big = (0..N)
            .filter(|_| std_normal_draw(&mut rng).abs() > 4.0)
            .count();
        near_rate(big, N, 2.0 * n01.sf(4.0), "|z| above", 4.0);
    }

    // The Exponential ziggurat's tail at `u = 2⁻⁶⁴` (word 0): `r + 64·ln 2`.
    #[test]
    fn exp_reach() {
        let top = 64.0 * core::f64::consts::LN_2;
        let mut ws = [TAIL_WORD, 0].into_iter();
        let e = exp_ziggurat(|| ws.next().unwrap());
        assert_eq!(e, ziggurat_table::EXP_X[1] + top);
        assert!(e.is_finite() && e >= 44.0);
    }

    // Same words in the same order: equal values and the same next word. The
    // tolerance grows with |ln G|, since both forms round an exponent of that size.
    #[test]
    fn ln_gamma_draw_matches_gamma_draw() {
        for (i, a) in [0.02, 0.09, 0.3, 0.5, 1.0, 3.5].into_iter().enumerate() {
            let mut r1 = CommonStatsRng::new(5, i as u64);
            let mut r2 = r1.clone();
            for _ in 0..1_000 {
                let ln_g = ln_gamma_draw(a, &mut r1);
                let g = gamma_draw(a, &mut r2);
                let tol = 4.0 * f64::EPSILON * g * ln_g.abs().max(1.0);
                assert!((math::exp(ln_g) - g).abs() <= tol, "{a}: {ln_g} {g}");
                assert_eq!(r1.next_u32(), r2.next_u32(), "{a}");
            }
        }
    }

    // Both logs −∞: the side with the smaller `ln U/α` keeps −∞. The shapes are
    // FisherF's halves at dfn = MIN_POSITIVE and dfd = 3·MIN_POSITIVE; the
    // reference divides by the shapes scaled by 2¹⁰⁰⁰, where the quotients are finite.
    #[test]
    fn ln_gamma_pair_draw_both_infinite() {
        let (a, b) = (0.5 * f64::MIN_POSITIVE, 1.5 * f64::MIN_POSITIVE);
        let scale = 2f64.powi(1000);
        let mut sides = [0; 2];
        for seed in 0..1_000_000 {
            let mut r = CommonStatsRng::new(seed, 0);
            let mut probe = r.clone();
            let (g1, u1) = ln_gamma_draw_parts(a, &mut probe);
            let (g2, u2) = ln_gamma_draw_parts(b, &mut probe);
            if g1 + u1 / a != f64::NEG_INFINITY || g2 + u2 / b != f64::NEG_INFINITY {
                continue;
            }
            let first_lower = u1 / (a * scale) < u2 / (b * scale);
            let want = if first_lower {
                (f64::NEG_INFINITY, 0.0)
            } else {
                (0.0, f64::NEG_INFINITY)
            };
            assert_eq!(ln_gamma_pair_draw(a, b, &mut r), want, "seed {seed}");
            sides[usize::from(first_lower)] += 1;
            if sides.iter().all(|&n| n >= 10) {
                return;
            }
        }
        panic!("too few both-infinite draws: {sides:?}");
    }
}
