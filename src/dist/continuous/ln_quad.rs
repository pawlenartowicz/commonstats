//! The quadrature behind `StudentizedRange`, whose integrals set its limits.

use crate::math;

/// Each side of `ln_quad` stops at the first node this far (in ln) below the
/// running maximum: `e^{−40} ≈ 4e-18`.
const QUAD_DROP: f64 = 40.0;
/// Relative agreement of two successive trapezoid sums at which `ln_quad`
/// stops halving `h`.
const QUAD_TOL: f64 = 1e-10;
/// Halvings of `h` after the first level (`h = ½ → 2⁻¹⁰`). The bulk stops after
/// 2–3. For k from 1.02 to 1e6 and any ν and q, 9 bring every integral to
/// about 1e-13 relative or better. At k < 1.02 with ν < 0.01 the integrand is a
/// plateau about `1/(k − 1)` wide with a knee, and some do not converge even
/// after 12, so a higher cap only adds cost there.
const QUAD_LEVELS: i64 = 9;
/// Parabola or bisection steps of `quad_mode` (17–27 at ν ≥ 1e5 with q ≥ 1e3).
const QUAD_MODE_ITERS: usize = 40;
/// Nodes per side at the first level: reached only by an `ℓ` that never falls
/// `QUAD_DROP` below its maximum.
const QUAD_MAX_NODES: i64 = 2000;

/// `ln ∫ e^{ℓ(x)} dx` over the real line, `ℓ` unimodal, by the trapezoidal
/// rule after the substitution `x = μ + s·sinh(t)`, summed as `Σ e^{ℓᵢ − M}`
/// with `M` the running maximum and returned as `ln(sum) + M`, so it stays
/// finite where the integral underflows.
///
/// `μ` and `s` are the mode and `1/√(−ℓ″)` there (`quad_mode`, from the
/// start point with the largest `ℓ` and scale `scale0`). On the real line the
/// trapezoidal rule converges exponentially in `1/h` for an integrand analytic
/// in a strip, and the substitution turns a tail that decays slowly in `x`
/// (`e^{ν·x/2}` at small ν) into one that decays double exponentially in `t`.
/// Each side stops at the first node with `ℓ + ln(s·cosh t) < M − QUAD_DROP`.
/// `h` starts at ½ and is halved, adding only the new midpoints, until two
/// successive sums agree to `QUAD_TOL` relative; the error then falls roughly
/// as its square per halving, and the result is the finer sum (at most
/// `QUAD_LEVELS` halvings). Non-finite start points are ignored; NaN for a NaN
/// `ℓ`.
pub(super) fn ln_quad(ell: impl Fn(f64) -> f64, starts: &[f64], scale0: f64) -> f64 {
    let (mut mu, mut l_mu) = (f64::NAN, f64::NEG_INFINITY);
    for &x in starts {
        if x.is_finite() {
            let l = ell(x);
            if l.is_nan() {
                return f64::NAN;
            }
            if l > l_mu || mu.is_nan() {
                (mu, l_mu) = (x, l);
            }
        }
    }
    if l_mu == f64::NEG_INFINITY || mu.is_nan() {
        return f64::NEG_INFINITY;
    }
    let Some((mu, l_mu, s)) = quad_mode(&ell, mu, l_mu, scale0) else {
        return f64::NAN;
    };
    let node = |t: f64| {
        let x = mu + s * math::sinh(t);
        if x.is_finite() {
            ell(x) + math::log(s * math::cosh(t))
        } else {
            f64::NEG_INFINITY
        }
    };
    let mut sum = LogSum {
        m: l_mu + math::log(s),
        sum: 0.0,
    };
    let mut h = 0.5;
    sum.add(node(0.0));
    // Outermost node index on each side at the first level.
    let mut ends = [0_i64; 2];
    for (side, dir) in [-1.0, 1.0].into_iter().enumerate() {
        let mut j = 1_i64;
        loop {
            let v = node(dir * h * j as f64);
            if v.is_nan() {
                return f64::NAN;
            }
            sum.add(v);
            if v < sum.m - QUAD_DROP || j >= QUAD_MAX_NODES {
                break;
            }
            j += 1;
        }
        ends[side] = j;
    }
    let mut prev = sum.m + math::log(h * sum.sum);
    for level in 1..=QUAD_LEVELS {
        h *= 0.5;
        let scale = 1_i64 << level;
        for (side, dir) in [-1.0, 1.0].into_iter().enumerate() {
            for j in (1..ends[side] * scale).step_by(2) {
                sum.add(node(dir * h * j as f64));
            }
        }
        let cur = sum.m + math::log(h * sum.sum);
        if cur.is_nan() {
            return f64::NAN;
        }
        if cur == f64::NEG_INFINITY || math::fabs(math::expm1(cur - prev)) <= QUAD_TOL {
            return cur;
        }
        prev = cur;
    }
    prev
}

/// Mode `μ`, `ℓ(μ)` and scale `s = 1/√(−ℓ″(μ))` of a unimodal `ℓ` for
/// `ln_quad`, from `x0` (with `ℓ(x0) = l0`) and a first scale `s0`; `None` for
/// a NaN `ℓ`. It walks uphill in steps that double until `ℓ` falls, which
/// brackets the mode, then fits parabolas through the bracket and its middle,
/// moving to the vertex, until both ends lie within `2s` of the middle. The
/// points stay at least about `s` apart, so the differences that give `ℓ″`
/// are `O(1)` and not rounding noise: Newton steps on central differences at
/// a fixed small spacing read that noise as curvature where `ℓ` is nearly
/// linear (the `e^{ν·x/2}` tail) and collapse `s`. Where one side of the
/// bracket is more than 10 times the other, it bisects the wider side instead
/// of moving to the vertex, as Brent's method falls back to bisection: a far
/// end whose `ℓ` lies far below sets the parabola's curvature, and the vertex
/// then creeps toward the mode by about `s` per step (the mixing integrand at
/// ν = 1e6, q = 1e5: 20 steps moved it 0.06 of the 2.5 to go, and `ln_quad`
/// needed 11 halvings around the wrong centre). Where no parabola is concave
/// (`ℓ` flat to rounding), `s` stays at its last value.
fn quad_mode(ell: &impl Fn(f64) -> f64, x0: f64, l0: f64, s0: f64) -> Option<(f64, f64, f64)> {
    let mut s = s0;
    let at = |x: f64| (x, ell(x));
    let (mut lo, mut mid, mut hi) = (at(x0 - s), (x0, l0), at(x0 + s));
    for _ in 0..200 {
        if lo.1.is_nan() || hi.1.is_nan() {
            return None;
        }
        if hi.1 > mid.1 && hi.0 < f64::MAX {
            let step = 2.0 * (hi.0 - mid.0);
            (lo, mid) = (mid, hi);
            hi = at(mid.0 + step);
        } else if lo.1 > mid.1 && lo.0 > -f64::MAX {
            let step = 2.0 * (mid.0 - lo.0);
            (hi, mid) = (mid, lo);
            lo = at(mid.0 - step);
        } else {
            break;
        }
    }
    for _ in 0..QUAD_MODE_ITERS {
        // A parabola needs finite values: pull an end where ℓ = −∞ halfway in.
        if lo.1 == f64::NEG_INFINITY || hi.1 == f64::NEG_INFINITY {
            if lo.1 == f64::NEG_INFINITY {
                lo = at(0.5 * (lo.0 + mid.0));
            }
            if hi.1 == f64::NEG_INFINITY {
                hi = at(0.5 * (hi.0 + mid.0));
            }
            if lo.1.is_nan() || hi.1.is_nan() {
                return None;
            }
            continue;
        }
        let (d1, d3) = (lo.0 - mid.0, hi.0 - mid.0);
        let (r1, r3) = ((lo.1 - mid.1) / d1, (hi.1 - mid.1) / d3);
        let c = 2.0 * (r1 - r3) / (d1 - d3);
        if !(c < 0.0 && c.is_finite()) {
            break;
        }
        s = 1.0 / math::sqrt(-c);
        if d3 <= 2.0 * s && -d1 <= 2.0 * s {
            break;
        }
        let vertex = (mid.0 - (r1 - 0.5 * c * d1) / c).max(lo.0).min(hi.0);
        // A lopsided bracket is bisected on its wider side. At the middle
        // already: probe `s` out on the wider side instead.
        let x = if d3 > 10.0 * -d1 {
            mid.0 + 0.5 * d3
        } else if -d1 > 10.0 * d3 {
            mid.0 + 0.5 * d1
        } else if math::fabs(vertex - mid.0) > 0.1 * s {
            vertex
        } else if d3 > -d1 {
            mid.0 + s
        } else {
            mid.0 - s
        };
        let p = at(x);
        if p.1.is_nan() {
            return None;
        }
        if x > mid.0 {
            if p.1 >= mid.1 {
                (lo, mid) = (mid, p);
            } else {
                hi = p;
            }
        } else if p.1 >= mid.1 {
            (hi, mid) = (mid, p);
        } else {
            lo = p;
        }
    }
    Some((mid.0, mid.1, s))
}

/// A sum `e^{m}·sum` of terms added as logs, rescaled as the largest log grows.
struct LogSum {
    m: f64,
    sum: f64,
}

impl LogSum {
    fn add(&mut self, l: f64) {
        if l > self.m {
            self.sum *= math::exp(self.m - l);
            self.m = l;
        }
        self.sum += math::exp(l - self.m);
    }
}
