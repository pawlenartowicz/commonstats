//! The range integrals of `StudentizedRange` from the table in `srange_table`.

use super::srange_table;
use crate::dd::two_prod;
use crate::math;
use crate::special::elementary::{LN_SQRT_2PI, erfcx, ln_1m_exp};

/// Which integral `StudentizedRange` evaluates: the cdf, the sf or the density.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum RangePart {
    Cdf,
    Sf,
    Pdf,
}

/// `½·ln π`.
pub(super) const LN_SQRT_PI: f64 = 0.572_364_942_924_700_1;

/// The range integrals `ln F_R`, `ln S_R` and `ln f_R` of `StudentizedRange`
/// for one `k ∈ (2, 1000]`, from the bivariate Chebyshev table in
/// `srange_table.rs` (written by `scripts/gen_srange_table.py`), in place of
/// the quadrature of `ln_range`. The table holds what is left after closed
/// forms are taken out:
/// - below Blom's `w* = −2Φ⁻¹(0.625/(k + 0.25))`, in `(w/w*)²`:
///   `ln F_R = ln k + (k−1)·ln erf(w/(2√2)) + R` and `ln f_R = ln(k(k−1)) −
///   ½ln(2π) − ln 2 + (k−2)·ln erf(w/(2√2)) − w²/8 + R_f`, `S_R` as
///   `ln(1 − F_R)`;
/// - above it, in `w − w*`: `ln S_R = ln(k(k−1)/2) + ln erfc(w/2) + v` and
///   `ln f_R = ln(k(k−1)/(2√π)) − w²/4 + v_f`, `F_R` as `ln(1 − S_R)`; past the
///   last piece `v` and `v_f` are below 7e-16 and taken as 0.
///
/// `new` sums each row's k-series once (the k-coordinate is `ln(k − 1)`), so
/// every later `ln` is one Clenshaw sum in w. `ln erf(x)` is `log1p(−erfc(x))`
/// from `x = ½`, and `ln(w/√(2π))` plus a series in `x²` below, from `ln w`
/// (kept where `w` underflows); `ln erfc(x)` is `−x² + ln erfcx(x)`. `w*`
/// comes from the complement `0.625/(k + 0.25)`, smooth in k to the last bit,
/// as the table was fitted.
pub(super) struct RangeFit {
    pub(super) w_star: f64,
    /// `k − 1` for the cdf, `k − 2` for the density: the power of `erf`.
    pow: f64,
    /// The terms in k alone below and above `w*`.
    c_low: f64,
    c_up: f64,
    part: &'static srange_table::Part,
    /// Each region's w-series, the lower region first.
    rows: [[f64; srange_table::MAX_ROWS]; srange_table::REGIONS],
}

/// `start + Σ c·t[degree]` over the coefficients `ends[0]..ends[1]` of `coef`,
/// for `RangeFit::new`; `None`, not a panic, for a span outside the table.
fn row_sum<T: Copy + Into<f64>>(
    start: f64,
    coef: &[T],
    kdeg: &[u8],
    ends: &[u16],
    t: &[f64; 32],
) -> Option<f64> {
    let span = usize::from(ends[0])..usize::from(ends[1]);
    let terms = coef.get(span.clone())?.iter().zip(kdeg.get(span)?);
    Some(terms.fold(start, |s, (&c, &d)| s + c.into() * t[usize::from(d) & 31]))
}

impl RangeFit {
    /// The tail (`dens = false`: `F_R` and `S_R`) or the density table at
    /// `k`, or `None` outside the table's k-ranges.
    pub(super) fn new(k: f64, dens: bool) -> Option<Self> {
        let ranges = &srange_table::RANGES;
        if k <= ranges[0].k0 {
            return None;
        }
        let r = ranges.iter().find(|r| k <= r.k1)?;
        let part = if dens { &r.dens } else { &r.tail };
        let tk = (2.0 * math::log(k - 1.0) - r.ka - r.kb) / (r.kb - r.ka);
        // `T_j(tk)`. 32 entries for the mask below, which rules out a panic (it
        // would link the formatting code into every user), `MAX_KDEG` of them read.
        let mut t = [1.0; 32];
        let (mut t1, mut t2) = (tk, 1.0);
        for v in t[..srange_table::MAX_KDEG].iter_mut().skip(1) {
            *v = t1;
            (t1, t2) = (2.0 * tk * t1 - t2, t1);
        }
        let mut rows = [[0.0; srange_table::MAX_ROWS]; srange_table::REGIONS];
        for (out, reg) in rows
            .iter_mut()
            .zip(core::iter::once(&part.low).chain(part.up))
        {
            let ends = reg.rows.windows(2).zip(reg.rows32.windows(2));
            for (o, (e, e32)) in out.iter_mut().zip(ends) {
                let big = row_sum(0.0, &srange_table::COEF, &srange_table::KDEG, e, &t)?;
                *o = row_sum(big, &srange_table::COEF32, &srange_table::KDEG32, e32, &t)?;
            }
        }
        let ln_k = math::log(k);
        let ln_half_kkm1 = ln_k + math::log(k - 1.0) - core::f64::consts::LN_2;
        // `w* = 2√2·u`, `erfc(u) = 1.25/(k + 0.25)`; one Newton step on the
        // exact `u` takes it from `erfc_inv`'s few ulps to under one. The
        // table's coordinates shift with `w*`, and an ulp of `w*` moves `ln S_R`
        // by about 3 ulps near the median.
        let two_p = 1.25 / (k + 0.25);
        let u = crate::special::erfc_inv(two_p);
        let u = u
            + (crate::special::erfc(u) - two_p) / core::f64::consts::FRAC_2_SQRT_PI
                * math::exp(u * u);
        Some(RangeFit {
            w_star: 2.0 * core::f64::consts::SQRT_2 * u,
            pow: if dens { k - 2.0 } else { k - 1.0 },
            c_low: if dens {
                ln_half_kkm1 - LN_SQRT_2PI
            } else {
                ln_k
            },
            c_up: if dens {
                ln_half_kkm1 - LN_SQRT_PI
            } else {
                ln_half_kkm1
            },
            part,
            rows,
        })
    }

    /// The Chebyshev series of region `i` at `s` in its coordinate.
    fn series(&self, i: usize, reg: &srange_table::Region, s: f64) -> f64 {
        let c = &self.rows[i % srange_table::REGIONS];
        let t = (2.0 * s - reg.s0 - reg.s1) / (reg.s1 - reg.s0);
        let (mut b1, mut b2) = (0.0, 0.0);
        for &cj in c.iter().take(reg.rows.len() - 1).skip(1).rev() {
            (b1, b2) = (cj + 2.0 * t * b1 - b2, b1);
        }
        c[0] + t * b1 - b2
    }

    /// `ln_range` from the table: `part` at `w ≥ 0`, `ln_w` its log.
    pub(super) fn ln(&self, part: RangePart, w: f64, ln_w: f64) -> f64 {
        if w == f64::INFINITY {
            return if part == RangePart::Cdf {
                0.0
            } else {
                f64::NEG_INFINITY
            };
        }
        if w > self.w_star {
            let l = self.up_rest(part, w) - 0.25 * w * w;
            return if part == RangePart::Cdf {
                ln_1m_exp(l)
            } else {
                l
            };
        }
        let l = if self.is_low(w) {
            // The large `pow·ln w` is kept exact (`two_prod`) and added last:
            // rounding the product would cost an ulp of `ln F` (1e-13 at k = 21,
            // w = 1e-14), where `F` itself needs half of one. Past 1e280 (nodes
            // at ν below 1e-280) `two_prod` would overflow to NaN.
            let (big, lo) = if ln_w > -1e280 {
                two_prod(self.pow, ln_w)
            } else {
                (self.pow * ln_w, 0.0)
            };
            big + (lo + (self.low_rest(part, w) - self.pow * LN_SQRT_2PI))
        } else {
            let x = w * (0.25 * core::f64::consts::SQRT_2);
            let big = self.pow * libm::log1p(-crate::special::erfc(x));
            big + self.low_terms(part, w)
        };
        if part == RangePart::Sf {
            ln_1m_exp(l)
        } else {
            l
        }
    }

    /// Whether `w` is in the lower region with `erf`'s argument below ½, where
    /// `low_rest` holds.
    pub(super) fn is_low(&self, w: f64) -> bool {
        w <= self.w_star && w < core::f64::consts::SQRT_2
    }

    /// Below `w*`: `ln F_R` or `ln f_R` less `pow·ln erf(w/(2√2))`.
    fn low_terms(&self, part: RangePart, w: f64) -> f64 {
        let r = (w / self.w_star) * (w / self.w_star);
        let l = self.c_low + self.series(0, &self.part.low, r);
        if part == RangePart::Pdf {
            l - 0.125 * w * w
        } else {
            l
        }
    }

    /// Where `is_low`: `ln F_R` or `ln f_R` less `pow·ln(w/√(2π))`. With `x =
    /// w/(2√2) < ½`, `erf(x) = w/√(2π)·(1 + Σ_{n≥1} (−x²)ⁿ/(n!·(2n + 1)))`,
    /// the 12th term below 1e-17.
    fn low_rest(&self, part: RangePart, w: f64) -> f64 {
        let x2 = 0.125 * w * w;
        let (mut t, mut sum) = (1.0, 0.0);
        for n in 1..=12 {
            t *= -x2 / f64::from(n);
            sum += t / f64::from(2 * n + 1);
        }
        self.low_terms(part, w) + self.pow * libm::log1p(sum)
    }

    /// Above `w*`: `ln S_R` or `ln f_R` plus `w²/4`; for the cdf that of `S_R`.
    fn up_rest(&self, part: RangePart, w: f64) -> f64 {
        let s = w - self.w_star;
        let v = match (1..).zip(self.part.up).find(|(_, r)| s <= r.s1) {
            Some((i, r)) => self.series(i, r, s),
            None => 0.0,
        };
        if part == RangePart::Pdf {
            self.c_up + v
        } else {
            self.c_up + math::log(erfcx(0.5 * w)) + v
        }
    }

    /// `ln part(w)` without its closed factor (see `ln_mix_split`): less
    /// `pow·ln(w/√(2π))` where `low`, plus `w²/4` otherwise.
    pub(super) fn rest(&self, part: RangePart, low: bool, w: f64, ln_w: f64) -> f64 {
        if w == f64::INFINITY {
            f64::NEG_INFINITY
        } else if low && self.is_low(w) {
            self.low_rest(part, w)
        } else if low {
            self.ln(part, w, ln_w) - self.pow * (ln_w - LN_SQRT_2PI)
        } else if w > self.w_star {
            self.up_rest(part, w)
        } else {
            self.ln(part, w, ln_w) + 0.25 * w * w
        }
    }
}
