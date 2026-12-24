//! Series, continued fractions and asymptotic expansions of the incomplete beta.
use super::beta_prefactor::{BetaConst, brcomp};
use super::gamma::{
    HALF_X, gamma_cf, gamma_half, gamma_prefactor, gamma_small_shape, half_integer,
};
use super::parts::pq_from_parts;
use crate::dd::{Dd, two_prod, two_sum};
use crate::math::{self, pow2};
use crate::special::elementary::{bcorr, erfcx, shifted_ln_1p, stirling_del_diff};
use crate::special::student;

/// Length of the work arrays of `basym` and `bgrat`, a power of two above what
/// they use, and the mask of their indices. A masked index needs no bounds
/// check: a single reachable panic links the formatting code and `std`'s
/// allocator, about 13 KB of WASM, into a program that calls only a cdf.
const WORK: usize = 32;

const MASK: usize = WORK - 1;

/// Largest integer second shape at which the kernel sums `I_x(a, b)` as a polynomial.
const INT_SHAPE_MAX: f64 = 10.0;

pub(crate) fn int_shape(b: f64) -> bool {
    b <= INT_SHAPE_MAX && b == f64::from(b as i32)
}

/// `I_x(a, b) = x^a·Σ_{j<b} (a)_j/j!·y^j` at an integer `b ≤ 60` (DLMF 8.17.21 from
/// `I_x(a, 1) = x^a`), every term positive, with its ratio to `x^a·y^b/B(a, b) = b·x^a·t_b`, `t_b` the
/// first term left out. `x` is given as `hi·(1 + c)`, and `(1 + c)^a` taken to second order in `a·c`.
/// `y` is given as `hi·(1 + cy)` too: term `j` gains `j·cy`, to first order and in the first value
/// only. `None` where that is not enough (`a` past 1e11) and where `x^a` is near the end of the f64
/// range.
pub(super) fn int_shape_sum(a: f64, b: f64, (x, c): Dd, (y, cy): Dd) -> Option<(f64, f64)> {
    let (p, ac) = (math::pow(x, a), a * c);
    if p.is_nan() || p < 1e-290 || math::fabs(ac) > 1e-5 {
        return None;
    }
    let (mut sum, mut dsum, mut t, mut j) = (0.0, 0.0, 1.0, 0.0);
    while j < b {
        sum += t;
        dsum += j * t;
        t *= y * ((a + j) / (j + 1.0));
        j += 1.0;
    }
    let first = p * (1.0 + ac * (1.0 + 0.5 * ac)) * (sum + cy * dsum);
    Some((first, sum / (b * t)))
}

/// `P(F > f)` for the F distribution with `d1 = 1` or an even `d1 ≤ 120`, and any `d2`. At
/// `d1 = 1`, `2·P(T > √f)` for `T` on `d2` df (`F(1, d) = T²`; `student::tail`). At an even `d1`,
/// `int_shape_sum` at `z = d2/(d2 + d1·f)` with the rounding of `z` carried, which its power
/// `z^{d2/2}` would multiply by `d2/2`, and that of `y = 1 − z`, which the sum multiplies by up to
/// `d1/2 − 1`. `None` for other `d1`, where `student::tail` gives none,
/// and near the ends of the f64 range.
pub(crate) fn f_sf_sum(f: f64, d1: f64, d2: f64) -> Option<f64> {
    if d1 == 1.0 {
        let p = 2.0 * student::tail(d2, student::density_at_0(d2), math::sqrt(f));
        return (!p.is_nan()).then_some(p);
    }
    let b = 0.5 * d1;
    if !(b <= 60.0 && b == f64::from(b as i32)) {
        return None;
    }
    let (h, l) = two_prod(d1, f);
    if !(1e-250..1e250).contains(&h) || d2 > 1e250 {
        return None;
    }
    let (d, e) = two_sum(d2, h);
    let z = d2 / d;
    let (p, r) = two_prod(z, d);
    let c = ((d2 - p) - r) / d2 - (e + l) / d;
    let y = h / d;
    let (p, r) = two_prod(y, d);
    let cy = (((h - p) - r) + l) / h - (e + l) / d;
    int_shape_sum(0.5 * d2, b, (z, c), (y, cy)).map(|v| v.0)
}

/// Steps after which `bfrac` and `bfrac_undivided` stop.
const MAXIT: usize = 10_000;

/// `I_x(a, b)` over its prefactor `x^a·y^b/B(a, b)`, by the continued fraction of
/// DiDonato & Morris (1992), `bfrac`
/// (the NR §6.4 fraction, DLMF 8.17.22, with each step's partial numerator and
/// denominator rescaled). The terms are written through `λ + 1 =
/// (a+1) − (a+b)·x`; forming that as `1 − (a+b)·x/(a+1)` loses `a·ε` to
/// cancellation near the mean at large `a`. Needs `λ > −1`, which holds below
/// the reflection point.
pub(super) fn bfrac(a: f64, b: f64, x: f64, y: f64, lambda: f64) -> f64 {
    const EPS: f64 = 1e-15;
    let c = lambda + 1.0;
    if a < 1e8 && b < 1e8 && a > 1e-3 {
        return bfrac_undivided(a, b, x, y, c);
    }
    let c0 = b / a;
    let c1 = 1.0 / a + 1.0;
    let yp1 = y + 1.0;

    let mut p = 1.0;
    let mut s = a + 1.0;
    // TOMS 708's start `(0, 1, 1, c/c1)` divided by `c/c1 ≈ a`, the
    // normalised state every step leaves; from the published one the first
    // step's `β·bnp1 ≈ a²` would overflow past a ≈ 1.3e154 (the fraction 0).
    let mut r = c1 / c;
    let (mut an, mut bn, mut anp1, mut bnp1) = (0.0, r, r, 1.0);
    for n in 1..=MAXIT {
        let n = n as f64;
        let t = n / a;
        let w = n * (b - n) * x;
        // `n·(b − n)` alone overflows at `b` near f64::MAX.
        let w = if w.is_finite() { w } else { n * ((b - n) * x) };
        let e = a / s;
        let alpha = p * (p + c0) * e * e * (w * x);
        // `p·(p + b/a)` overflows at `b` near f64::MAX where `α` does not;
        // `b/a` itself overflows there for `a < 1`.
        let alpha = if alpha.is_finite() {
            alpha
        } else {
            let wx = w * x;
            p * (p * wx + b * (wx / a)) * e * e
        };
        let e = (t + 1.0) / (c1 + t + t);
        let beta = n + w / s + e * (c + n * yp1);
        p = t + 1.0;
        s += 2.0;

        let t = alpha * an + beta * anp1;
        an = anp1;
        anp1 = t;
        let t = alpha * bn + beta * bnp1;
        bn = bnp1;
        bnp1 = t;

        let r0 = r;
        r = anp1 / bnp1;
        // A NaN argument stops at once rather than running MAXIT steps.
        if (r - r0).abs() <= EPS * r || r.is_nan() {
            break;
        }
        an /= bnp1;
        bn /= bnp1;
        anp1 = r;
        bnp1 = 1.0;
    }
    r
}

/// The fraction of [`bfrac`] with step `n` multiplied by `s_n·s_{n+1}`, `s_n = a + 2n − 1`, which
/// clears every denominator: the one division is the last line, so no step waits for another's.
/// The convergents grow by less than 2²⁰⁰ per step for shapes below 1e8 and are scaled down past it.
fn bfrac_undivided(a: f64, b: f64, x: f64, y: f64, c: f64) -> f64 {
    const EPS: f64 = 1e-15;
    const BIG: f64 = pow2(200);
    let (yp1, x2, apb) = (y + 1.0, x * x, a + b);
    let (mut sm, mut s) = (1.0, a + 1.0);
    let (mut a0, mut b0, mut a1, mut b1) = (0.0, 1.0, s, a * c);
    let mut n = 0.0;
    for _ in 0..MAXIT {
        let n1 = n;
        n += 1.0;
        let s1 = s + 2.0;
        let nb = n * (b - n);
        let alpha = (s1 * sm) * ((a + n1) * (apb + n1)) * (nb * x2);
        let beta = (n * s + nb * x) * s1 + ((a + n) * (c + n * yp1)) * s;
        (sm, s) = (s, s1);
        let a2 = alpha * a0 + beta * a1;
        let b2 = alpha * b0 + beta * b1;
        (a0, b0, a1, b1) = (a1, b1, a2, b2);
        // |a1/b1 − a0/b0| ≤ EPS·a1/b1, multiplied out. A NaN ends the loop.
        let (p, q) = (a1 * b0, a0 * b1);
        if (p - q).abs() <= EPS * p || p.is_nan() {
            break;
        }
        if b1 > BIG {
            [a0, b0, a1, b1] = scale_down([a0, b0, a1, b1]);
        }
    }
    a1 / b1
}

/// Out of line, so that the compiler keeps the branch: a select would join the chain of every step
/// of `bfrac_undivided`.
#[cold]
#[inline(never)]
fn scale_down(v: [f64; 4]) -> [f64; 4] {
    v.map(|t| t * const { pow2(-200) })
}

/// `I_x(a, b)` for large `a, b` near the mean, `λ = a − (a+b)·x ≥ 0`: the
/// asymptotic expansion of DiDonato & Morris (1992), `basym` (after Temme's
/// uniform expansion in `erfc(√f)`, `f = a·rlog1(−λ/a) + b·rlog1(λ/b)`). The
/// published form carries `e^{f}·erfc(√f)` and `e^{−f}` separately; here every
/// `J` term is pre-scaled by `t = e^{−f}`, so only `erfc(√f)` is needed and
/// neither factor overflows. Takes `f` as a double-double; its low part, which
/// matters at large shapes, enters to first order. Returns `(m, e)` with
/// `I = m·e^{e}`: where `f ≥ 16`, `e^{−f}` goes to `e` instead (`t = 1`, `erfc`
/// becomes `erfcx`), so the log of a tail below the f64 range stays available.
pub(super) fn basym(a: f64, b: f64, (f, f_lo): Dd) -> (f64, f64) {
    const EPS: f64 = 1e-15;
    const NUM: usize = 20;
    // 2/√π and 2^(−3/2).
    const E0: f64 = core::f64::consts::FRAC_2_SQRT_PI;
    const E1: f64 = 0.5 * core::f64::consts::FRAC_1_SQRT_2;

    let (t, expo) = if f < 16.0 {
        (math::exp(-f) * (1.0 - f_lo), 0.0)
    } else {
        (1.0 - f_lo, -f)
    };
    let z0 = math::sqrt(f);
    let z = 0.5 * z0 / E1;
    let z2 = f + f;
    let (h, r0, r1, w0) = if a < b {
        let h = a / b;
        (
            h,
            1.0 / (h + 1.0),
            (b - a) / b,
            1.0 / math::sqrt(a * (h + 1.0)),
        )
    } else {
        let h = b / a;
        (
            h,
            1.0 / (h + 1.0),
            (b - a) / a,
            1.0 / math::sqrt(b * (h + 1.0)),
        )
    };

    const { assert!(NUM < WORK) };
    let mut a0 = [0.0; WORK];
    let mut b0 = [0.0; WORK];
    let mut c = [0.0; WORK];
    let mut d = [0.0; WORK];
    a0[0] = r1 * (2.0 / 3.0);
    c[0] = -0.5 * a0[0];
    d[0] = -c[0];
    // t·J₀ and t·J₁ of the published recursion, each carrying the power of
    // `w0` its term is multiplied by (`w0^n` on the even chain, `w0^{n+1}` on
    // the odd one), and the powers of `z2` they add likewise. Kept apart as
    // published, `w0^n` underflows and `z·z2^k` overflows at huge shapes,
    // and their product is `0·∞` = NaN (`beta_reg(1e82, 1e82, 0.49)`), while
    // `w0²·z2 ≈ λ²/min(a, b)²` is at most about 1e-3 in the band.
    let mut j0 = 0.5 / E0 * if f < 16.0 { libm::erfc(z0) } else { erfcx(z0) };
    if f_lo != 0.0 && f > 0.0 {
        // `d erfc(√f)/df = −e^{−f}/√(πf)`, times `0.5/E0 = √π/4`.
        j0 -= 0.25 * f_lo * t / z0;
    }
    let mut j1 = w0 * E1 * t;
    let mut sum = j0 + d[0] * j1;

    let mut s = 1.0;
    let h2 = h * h;
    let mut hn = 1.0;
    let w02 = w0 * w0;
    let step = z2 * w02;
    let mut znm1 = z * t;
    let mut zn = w0 * z2 * t;
    for n in (2..=NUM).step_by(2) {
        hn *= h2;
        a0[(n - 1) & MASK] = 2.0 * r0 * (h * hn + 1.0) / (n as f64 + 2.0);
        let np1 = n + 1;
        s += hn;
        a0[(np1 - 1) & MASK] = 2.0 * r1 * s / (n as f64 + 3.0);

        for i in n..=np1 {
            let r = -0.5 * (i as f64 + 1.0);
            b0[0] = r * a0[0];
            for m in 2..=i {
                let mut bsum = 0.0;
                for j in 1..m {
                    let mmj = m - j;
                    bsum += (j as f64 * r - mmj as f64) * a0[(j - 1) & MASK] * b0[(mmj - 1) & MASK];
                }
                b0[(m - 1) & MASK] = r * a0[(m - 1) & MASK] + bsum / m as f64;
            }
            c[(i - 1) & MASK] = b0[(i - 1) & MASK] / (i as f64 + 1.0);
            let mut dsum = 0.0;
            for j in 1..i {
                dsum += d[(i - j - 1) & MASK] * c[(j - 1) & MASK];
            }
            d[(i - 1) & MASK] = -(dsum + c[(i - 1) & MASK]);
        }

        j0 = w02 * (E1 * znm1 + (n as f64 - 1.0) * j0);
        j1 = w02 * (E1 * zn + n as f64 * j1);
        znm1 *= step;
        zn *= step;
        let t0 = d[(n - 1) & MASK] * j0;
        let t1 = d[(np1 - 1) & MASK] * j1;
        sum += t0 + t1;
        if t0.abs() + t1.abs() <= EPS * sum {
            break;
        }
    }
    (E0 * math::exp(-bcorr(a, b)) * sum, expo)
}

/// For `min(a, b) ≤ 1` and `x ≤ ½`: `1 − I_x(a, b) = I_y(b, a)` as `(m, e)`,
/// `I_y(b, a) = m·e^{e}`, where DiDonato & Morris (1992) `bratio` evaluates
/// that side directly: by `bpser` of the swapped arguments, or `bgrat`,
/// after `bup` when `b ≤ 15`. `None` where `bratio` evaluates `I_x(a, b)`
/// itself (its `bpser` and `fpser`), which the caller leaves to `bfrac`.
/// `bratio`'s `apser`, for `a < 1e-15·min(1, b)`, is not taken: it needs
/// ψ(b) to full precision, and `bpser`/`bgrat` below hold there too while
/// `a` is normal (every O(a) factor is formed without cancellation); a
/// subnormal `a` never reaches here (`subnormal_shape`).
pub(super) fn small_shape_upper(
    a: f64,
    b: f64,
    x: f64,
    y: f64,
    k: BetaConst,
) -> Option<(f64, f64)> {
    // `bratio`'s tolerance max(ε, 1e-15) in its branch tests.
    const EPS: f64 = 1e-15;
    if b < EPS * a.min(1.0) {
        return None;
    }
    if a.max(b) > 1.0 {
        if b <= 1.0 || (x < 0.1 && math::pow(x * b, a) <= 0.7) {
            return None;
        }
        if x >= 0.29 {
            return Some(bpser(b, a, y, x, k));
        }
        if b > 15.0 {
            return bgrat(b, a, y, x, (0.0, 0.0));
        }
    } else {
        if a >= b.min(0.2) || math::pow(x, a) <= 0.9 {
            return None;
        }
        if x >= 0.3 {
            return Some(bpser(b, a, y, x, k));
        }
    }
    const N: usize = 20;
    let w = bup(b, a, y, x, N, k);
    bgrat(b + N as f64, a, y, x, w)
}

/// `I_x(a, b)` for `b ≤ 1`, `x ≤ 0.71`, as `(m, e)` with `I = m·e^{e}`, by the
/// power series of DiDonato & Morris (1992), `bpser`:
/// `I = x^a/(a·B(a,b))·(1 + a·Σ_{j≥1} (1−b)(2−b)…(j−b)/j!·x^j/(a+j))`.
/// With `b ≤ 1` every term is positive and each is at most `x` times the one
/// before, so the tail after a term `w` is under `2.5·w`. The prefactor is
/// `brcomp`'s `x^a·y^b/B(a,b)` over `a·y^b` (`y ≥ 0.29`, `b ≤ 1`: `y^b` by
/// `pow` to an ulp).
fn bpser(a: f64, b: f64, x: f64, y: f64, k: BetaConst) -> (f64, f64) {
    // λ is read by `brcomp` only for min(a, b) ≥ 8.
    let (scale, expo) = brcomp(k, a, b, x, y, 0.0, true);
    let mut sum = 0.0;
    let mut c = 1.0;
    // Terms fall at least like 0.71^n (x ≤ 0.71): under 120 terms, cap 400.
    for n in 1..=400 {
        let n = n as f64;
        c *= (1.0 - b / n) * x;
        let w = c / (a + n);
        sum += w;
        // A NaN argument stops at once.
        if a * w <= 0.125 * f64::EPSILON || w.is_nan() {
            break;
        }
    }
    (scale / (a * math::pow(y, b)) * (a * sum + 1.0), expo)
}

/// `I_x(a, b) − I_x(a + n, b)` for `b ≤ 1` as `(m, e)` (DiDonato & Morris
/// 1992, `bup`): `x^a·y^b/(a·B(a,b))·Σ_{i<n} d_i`, `d_0 = 1`,
/// `d_i = d_{i−1}·x·(a+b+i−1)/(a+i)`. With `b ≤ 1` the terms fall from the
/// first, so `bup`'s search for the largest term and its `e^{μ}` scaling
/// (the exponent carries the scale here) are not needed.
fn bup(a: f64, b: f64, x: f64, y: f64, n: usize, k: BetaConst) -> (f64, f64) {
    let (scale, expo) = brcomp(k, a, b, x, y, 0.0, true);
    let (apb, ap1) = (a + b, a + 1.0);
    let mut d = 1.0;
    let mut w = 1.0;
    for i in 1..n {
        let l = (i - 1) as f64;
        d *= (apb + l) / (ap1 + l) * x;
        w += d;
        if d <= 0.5 * f64::EPSILON * w {
            break;
        }
    }
    (scale * w / a, expo)
}

/// `I_x(a, b) + w` for `a ≥ 15`, `b ≤ 1` as `(m, e)`, with `w = m_w·e^{e_w}`,
/// by the asymptotic expansion of DiDonato & Morris (1992), `bgrat` (their
/// §9, after Temme): with `ν = a + (b − 1)/2` and `z = −ν·ln x`,
/// `I = M·Σ_n d_n·J_n`, `M = Γ(a+b)/(Γ(a)·ν^b)`, `J_0 = Q(b, z)` and each
/// `J_n` from the one before plus a multiple of `r = z^b·e^{−z}/Γ(b)`.
/// Everything is kept in units of `r`, whose `(scale, expo)` is the incomplete
/// gamma kernel's own prefactor (so `J_0/r` of its continued fraction is that
/// fraction exactly); `e^{expo}` stays in the exponent. TOMS 708 also gives
/// up where `b·z` underflows, which its `grat1` forms; here `J_0/r` and `r`
/// are formed apart and hold there (`F(1e-20, 5).sf(1.12e-287)`, `b·z` ≈
/// 2e-327). `w` is added as a multiple of `r`, unless that multiple (or its
/// `w/scale`) passes the f64 range (≈ 1e352 at
/// `beta_reg(4.2e-53, 1e-300, 0.75)`, `scale` ≈ 1e-300); then in the units of
/// whichever of the two exponents is larger. `None` where a partial sum is
/// ≤ 0, or `z` is subnormal: its few remaining bits reach `Q(b, z)` scaled
/// by `b·ln z` (1.2e-10 relative in `beta_reg(4.1e-4, 6.1e5, 5e-324)`); a
/// subnormal argument goes to `subnormal_argument` first.
fn bgrat(a: f64, b: f64, x: f64, y: f64, (mw, ew): (f64, f64)) -> Option<(f64, f64)> {
    const TERMS: usize = 30;
    let bm1 = b - 1.0;
    let nu = a + 0.5 * bm1;
    let lnx = if y > 0.375 {
        math::log(x)
    } else {
        libm::log1p(-y)
    };
    let z = -nu * lnx;
    if z < f64::MIN_POSITIVE {
        return None;
    }
    let (scale, expo) = gamma_prefactor(b, z, true);
    // `J_0/r` as `bgrat`'s `grat1` forms it: the continued fraction from
    // z = 1.1, below it `Q` of the small-shape series (or, at b = ½ and
    // b = 1, `gamma_half`, which gives `P` for z < b, so `1 − P` with
    // P ≤ 0.69).
    let q_r = if z >= 1.1 {
        gamma_cf(b, z)
    } else {
        // The two branches of `gamma_pq` that `b ≤ 1`, `z < 1.1` reaches.
        let (m, e, upper) = match half_integer(b) {
            Some(n) if HALF_X.contains(&z) => gamma_half(n, b, z, false),
            _ => gamma_small_shape(b, z, true),
        };
        pq_from_parts(m, e, upper).1 / scale * math::exp(-expo)
    };
    // ln M = ln(Γ(a+b)/Γ(a)) − b·ln ν. `algdiv(b, a) + b·ln ν` would cancel
    // `b·ln a` against `b·ln ν` (25 at a = 1e15, b = 0.7, ~20ε in M); with
    // `algdiv`'s own terms, `ln(Γ(a+b)/Γ(a)) = (a + b − ½)·ln(1 + b/a) −
    // b·(1 − ln a) − (δ(a) − δ(a+b))`, and `ln ν = ln a + ln(1 + (b − 1)/(2a))`,
    // the `b·ln a` drops out: what cancels is `(a + b − ½)·ln(1 + b/a) ≈ b`
    // against `b`, ε·b absolute. (A subnormal `b/a` as in `algdiv`.)
    let u = shifted_ln_1p(b, a);
    let ln_m = (u - b) - b * libm::log1p(0.5 * bm1 / a) - stirling_del_diff(b, a);
    // M·r = scale·e^{expo + ln M}; the caller's `w` in those units. Where
    // that overflows, it serves only the stopping test, formed in logs.
    let mut l = if mw > 0.0 {
        mw / scale * math::exp(ew - expo - ln_m)
    } else {
        0.0
    };
    let split = !l.is_finite();
    if split {
        l = math::exp(math::log(mw) - math::log(scale) + ew - expo - ln_m);
    }
    let v = 0.25 / (nu * nu);
    let t2 = 0.25 * lnx * lnx;
    const { assert!(TERMS <= WORK) };
    let mut c = [0.0; WORK];
    let mut d = [0.0; WORK];
    let mut j = q_r;
    let mut sum = j;
    let (mut t, mut cn, mut n2) = (1.0, 1.0, 0.0);
    for n in 1..=TERMS {
        let bp2n = b + n2;
        j = (bp2n * (bp2n + 1.0) * j + (z + bp2n + 1.0) * t) * v;
        n2 += 2.0;
        t *= t2;
        cn /= n2 * (n2 + 1.0);
        c[(n - 1) & MASK] = cn;
        let mut s = 0.0;
        let mut coef = b - n as f64;
        for i in 1..n {
            s += coef * c[(i - 1) & MASK] * d[(n - 1 - i) & MASK];
            coef += b;
        }
        let dn = bm1 * cn + s / n as f64;
        d[(n - 1) & MASK] = dn;
        let dj = dn * j;
        sum += dj;
        if sum <= 0.0 {
            return None;
        }
        if dj.abs() <= 0.5 * f64::EPSILON * (sum + l) {
            break;
        }
    }
    if !split {
        return Some((scale * math::exp(ln_m) * (sum + l), expo));
    }
    let part = scale * math::exp(ln_m) * sum;
    Some(if ew >= expo {
        (mw + part * math::exp(expo - ew), ew)
    } else {
        (part + mw * math::exp(ew - expo), expo)
    })
}
