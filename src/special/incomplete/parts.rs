//! A tail, density or mass kept as `m·e^{e}`, and the exponent of a prefactor.
use crate::dd::{Dd, exp_dd, two_prod, two_sum};
use crate::math;

/// A kernel's `(m, e, flipped)` as `(v, 1 − v)` in the caller's orientation:
/// with `t = m·e^{e}` the tail it evaluated, `(t, 1 − t)`, or `(1 − t, t)`
/// when `flipped`. `gamma_p`/`beta_reg` take the first, `gamma_q` the second.
pub(crate) fn pq_from_parts(m: f64, e: f64, flipped: bool) -> (f64, f64) {
    let t = value_of_parts(m, e);
    if flipped { (1.0 - t, t) } else { (t, 1.0 - t) }
}

/// `e^{−700}`, correctly rounded.
pub(crate) const EXP_M700: f64 = 9.859_676_543_759_77e-305;

/// `m·e^{e}` for a kernel's `(m, e)`. Where `e^{e}` alone is subnormal and
/// `m > 1`, that factor would keep only its remaining bits (4.6e-9 relative in
/// `F(5.3e11, 6.9).cdf(0.0047)` ≈ 1e-310); so below `e = −700` it is
/// `(m·e^{e + 700})·e^{−700}`, and below −1400 (a large `m`, as in
/// `Gamma(2, 1).pdf(2.2e-308)` = `(m/x)·e^{−1417}`) `(m·e^{e + 1400})·e^{−700}·e^{−700}`,
/// each shift exact (Sterbenz) down to −2800, with one rounding into the
/// subnormal range at the end.
pub(crate) fn value_of_parts(m: f64, e: f64) -> f64 {
    if e == 0.0 {
        m
    } else if e < -1400.0 {
        m * math::exp(e + 1400.0) * EXP_M700 * EXP_M700
    } else if e < -700.0 {
        m * math::exp(e + 700.0) * EXP_M700
    } else {
        m * math::exp(e)
    }
}

/// `ln` of the quantity a kernel's `(m, e)` describes, `ln m + e`, when
/// `direct`; else `ln` of its complement, `log1p(−m·e^{e})`.
pub(crate) fn ln_from_parts(m: f64, e: f64, direct: bool) -> f64 {
    if direct {
        math::log(m) + e
    } else {
        libm::log1p(-value_of_parts(m, e))
    }
}

/// An exponent `hi + lo` kept to twice f64 precision, for a prefactor
/// `scale·e^{hi + lo}`: each added `p·ln v` keeps its product's rounding (by
/// `two_prod`) and the sum's (by `two_sum`) in `lo`. `e^{hi}` of a single rounded
/// exponent would carry up to `|hi|·ε/2` relative, 8e-14 at 700; with `lo` folded
/// into the scale as `1 + lo`, only the `|p·ln v|·ε/2` of each `ln v` remains.
#[derive(Clone, Copy)]
pub(super) struct Expo {
    pub(super) hi: f64,
    pub(super) lo: f64,
}

/// `two_prod`, with error 0 for a factor past its range (2⁹⁹⁵). Not `fma`, a
/// software routine on WASM.
pub(super) fn prod_err(x: f64, y: f64) -> (f64, f64) {
    let (p, e) = two_prod(x, y);
    (p, if e.is_finite() { e } else { 0.0 })
}

impl Expo {
    pub(super) fn add(&mut self, t: f64) {
        let (hi, e) = two_sum(self.hi, t);
        self.hi = hi;
        self.lo += e;
    }
    /// Adds `p·l`.
    pub(super) fn add_prod(&mut self, p: f64, l: f64) {
        let (t, e) = prod_err(p, l);
        self.lo += e;
        self.add(t);
    }
    /// `(scale·(1 + lo), hi)`. For `|hi| < 1024`, `lo` is under 1e-13 (half an
    /// ulp of `hi` plus the product residuals), so its square is below
    /// resolution; past that the value is outside the f64 range, only its log
    /// is used, and `lo` (up to half an ulp of `hi`) is dropped.
    pub(super) fn apply(self, scale: f64) -> (f64, f64) {
        if self.hi.abs() < 1024.0 {
            (scale * (1.0 + self.lo), self.hi)
        } else {
            (scale, self.hi)
        }
    }
}

/// `|p·ln v|` above which a power `v^p` in a prefactor is taken by `pow` rather
/// than as `e^{p·ln v}` in an `Expo`: there the rounding of `ln v` leaves
/// `|p·ln v|·ε/2` relative (1.8e-15 at 16, a third of that typically), where
/// `pow` rounds `v^p` itself to ~1 ulp (libm's `e_pow` carries `log₂ v` in two
/// pieces) at about twice the cost of `exp` and `log`.
pub(super) const POW_SWITCH: f64 = 16.0;

/// `m·e^{hi + lo}` as `m·exp_dd`, rescaled as `value_of_parts` is where
/// `e^{hi}` alone would be subnormal: below `hi = −700` it is
/// `(m·exp_dd(hi + 700, lo))·e^{−700}`, below −1400 shifted by 1400 and
/// scaled by `e^{−700}` twice, each shift exact (Sterbenz) down to −2800.
pub(crate) fn value_of_dd(m: f64, v: Dd) -> f64 {
    if v.0 < -1400.0 {
        m * exp_dd((v.0 + 1400.0, v.1)) * EXP_M700 * EXP_M700
    } else if v.0 < -700.0 {
        m * exp_dd((v.0 + 700.0, v.1)) * EXP_M700
    } else {
        m * exp_dd(v)
    }
}
