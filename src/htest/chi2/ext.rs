//! A number with its own exponent ([`Ext`]), for counts beyond the f64 range.
use crate::dd::{Dd, dd_add, dd_div, dd_mul};
use crate::math::{self, pow2_exp};
use alloc::vec::Vec;

/// `(m + lo) · 2^e`, a double-double with `m` normalised to [1, 2) (or 0), so
/// products, quotients and sums of such numbers neither overflow nor underflow
/// however far apart the counts are, and a small difference of large products
/// keeps its digits. Used only when plain f64 arithmetic cannot carry the
/// cells.
#[derive(Debug, Clone, Copy)]
pub(super) struct Ext {
    pub(super) m: f64,
    pub(super) lo: f64,
    pub(super) e: i32,
}

impl Ext {
    pub(super) const ZERO: Ext = Ext::plain(0.0, 0);

    /// `m · 2^e` as given.
    pub(super) const fn plain(m: f64, e: i32) -> Ext {
        Ext { m, lo: 0.0, e }
    }

    /// `(m + lo) · 2^e`, normalised.
    pub(super) fn new((m, lo): Dd, e: i32) -> Ext {
        if m == 0.0 || !m.is_finite() {
            return Ext::plain(m, 0);
        }
        let j = pow2_exp(math::fabs(m));
        Ext {
            m: libm::scalbn(m, -j),
            lo: libm::scalbn(lo, -j),
            e: e + j,
        }
    }

    /// The f64 value, 0 or ∞ outside the f64 range.
    pub(super) fn value(self) -> f64 {
        // Counts that were not scaled, the common case.
        if self.e == 0 {
            return self.m;
        }
        libm::scalbn(self.m, self.e)
    }

    pub(super) fn mul(self, o: Ext) -> Ext {
        Ext::new(dd_mul((self.m, self.lo), (o.m, o.lo)), self.e + o.e)
    }

    pub(super) fn div(self, o: Ext) -> Ext {
        Ext::new(dd_div((self.m, self.lo), (o.m, o.lo)), self.e - o.e)
    }

    pub(super) fn neg(self) -> Ext {
        Ext {
            m: -self.m,
            lo: -self.lo,
            e: self.e,
        }
    }

    pub(super) fn add(self, o: Ext) -> Ext {
        if self.m == 0.0 {
            return o;
        }
        if o.m == 0.0 {
            return self;
        }
        let (a, b) = if self.e >= o.e { (self, o) } else { (o, self) };
        let k = -(a.e - b.e).min(2000);
        let b = (libm::scalbn(b.m, k), libm::scalbn(b.lo, k));
        Ext::new(dd_add((a.m, a.lo), b), a.e)
    }
}

pub(super) fn ext_sum(v: &[Ext]) -> Ext {
    v.iter().fold(Ext::ZERO, |s, &x| s.add(x))
}

/// For each `t`, the sum of every element but `v[t]`, without subtracting.
pub(super) fn excl_sums(v: &[Ext]) -> Vec<Ext> {
    let mut suf = alloc::vec![Ext::ZERO; v.len() + 1];
    for t in (0..v.len()).rev() {
        suf[t] = suf[t + 1].add(v[t]);
    }
    let mut pre = Ext::ZERO;
    (0..v.len())
        .map(|t| {
            let s = pre.add(suf[t + 1]);
            pre = pre.add(v[t]);
            s
        })
        .collect()
}

/// `sqrt(chi2 / (n · k))` for extended-range `chi2` and `n`.
pub(super) fn sqrt_ratio(chi2: Ext, n: Ext, k: f64) -> f64 {
    let mut v2 = chi2.m / (n.m * k);
    let mut d = chi2.e - n.e;
    if d % 2 != 0 {
        v2 *= 2.0;
        d -= 1;
    }
    libm::scalbn(math::sqrt(v2), d / 2)
}
