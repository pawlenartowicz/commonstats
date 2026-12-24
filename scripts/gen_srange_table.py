#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.3.5", "scipy==1.16.3", "mpmath==1.4.1"]
# ///
"""Write src/dist/continuous/srange_table.rs: the bivariate Chebyshev table of the StudentizedRange range integrals.

Usage: uv run scripts/gen_srange_table.py [--jobs N]

For each k-range in K_RANGES and each part (tail: F_R and S_R; dens: f_R), the table holds what is left after
the w-dependent closed forms that `RangeFit` in src/dist/continuous/srange_fit.rs divides out:
- lower side, w ≤ w*: `ln F_R − ln k − (k−1)·ln erf(w/(2√2))` and `ln f_R − ln(k(k−1)) − (k−2)·ln erf(w/(2√2))
  + w²/8 + ½ln(2π) + ln 2`, in x = (w/w*)² ∈ [0, 1];
- upper side, w > w*: `ln S_R − ln(k(k−1)/2) − ln erfc(w/2)` and `ln f_R − ln(k(k−1)/(2√π)) + w²/4`, in
  s = w − w* over the pieces UP; past the last one the remainder is below 7e-16 and taken as 0.
w* = −2Φ⁻¹(0.625/(k + 0.25)) is Blom's expected range, correctly rounded; the k-coordinate is ln(k − 1).
Each region is a tensor least-squares fit (3× oversampled per axis, weighted by 1/max(1, |ln truth|), refined
on its residual) to the range integrals computed here in f64 (`ln_range`: the crate's integrand, `ln_ncdf`
and `range_ln_d`, under a trapezoidal rule with step 1/64 on [−39, 39]). Coefficients below a threshold are
dropped, the threshold being the largest that moves no value on a dense grid by more than 3e-15 of a scale:
below w* max(1, |remainder|), as in the far lower tail |ln| is large and an error relative to it would be one
in the value; above w* max(1, |ln|), as there the error a far-tail value may carry grows with |ln| (its condition number
is about w²/2).
Layout: coefficients below SMALL in size are stored as f32 (off by at most 4e-17 each), the others as f64, in
two arrays with their own k-degrees and row offsets.
The output depends only on the pinned versions above.
"""
import argparse
import functools
import math
import os
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # one-thread BLAS: the least-squares bits do not vary
os.environ.setdefault("OMP_NUM_THREADS", "1")
import mpmath  # noqa: E402
import numpy as np  # noqa: E402
from numpy.polynomial import chebyshev as C  # noqa: E402
from scipy.special import erf, erfc, erfcx  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "src" / "dist" / "continuous" / "srange_table.rs"
# Per k-range: (k0, k1, w-terms, k-terms). A k on a shared end uses the lower range.
K_RANGES = [(2.0, 20.0, 30, 26), (20.0, 100.0, 30, 22), (100.0, 1000.0, 32, 22)]
UP = [0.0, 3.0, 8.0, 19.0]   # upper-side pieces in s = w − w*, every k-range
OVER = 3                     # fit points per coefficient, per axis
TRUNC = 3e-15                # largest change truncation may make; see `truncate`
SMALL = 1e-9                 # coefficients below this are stored as f32
H = 1.0 / 64                 # trapezoid step in z
Z = np.arange(-39.0, 39.0 + H / 2, H)
LN_SQRT_2PI = 0.5 * math.log(2 * math.pi)
SQ2 = math.sqrt(2)


def ln_1m_exp(l):
    with np.errstate(divide="ignore"):
        return np.where(l > -math.log(2), np.log(-np.expm1(np.minimum(l, 0))), np.log1p(-np.exp(l)))


def ln_ncdf(x):
    """ln Φ(x) as the crate's `ln_ncdf`: scipy's `log_ndtr` takes `log(ndtr(x))` for 0 < x < 6, which keeps
    only absolute accuracy there (8e-14 relative at x = 3)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(x < 0, np.log(0.5 * erfcx(-x / SQ2)) - 0.5 * x * x, np.log1p(-0.5 * erfc(x / SQ2)))


def range_ln_d(z, w, ln_w):
    """(ln Φ(z), ln D, ln r, ln(1 − r)), D = Φ(z) − Φ(z − w), r = Φ(z − w)/Φ(z); as `range_ln_d` in the crate."""
    ln_p = ln_ncdf(z)
    h, m = 0.5 * w, z - 0.5 * w
    he_prev, he, s, pw = np.ones_like(m), m, np.ones_like(m), 1.0
    for j in range(1, 11):
        j2 = 2.0 * j
        he_even = m * he - (j2 - 1) * he_prev
        pw *= h * h / (j2 * (j2 + 1))
        s = s + he_even * pw
        he_prev, he = he_even, m * he_even - j2 * he
    with np.errstate(invalid="ignore", divide="ignore"):
        ser_d = ln_w - 0.5 * m * m - LN_SQRT_2PI + np.log(s)

        def ln_r_low(y):
            return np.where(y <= 0, np.log(erfcx(-(y - w) / SQ2) / erfcx(-y / SQ2)) + w * (y - 0.5 * w),
                            ln_ncdf(y - w) - ln_ncdf(y))
        lo_r = ln_r_low(z)
        lo_1mr = ln_1m_exp(lo_r)
        y = w - z
        hi_d = ln_ncdf(y) + ln_1m_exp(ln_r_low(y))
        hi_r = ln_ncdf(z - w) - ln_p
        hi_1mr = np.where(hi_r < -math.log(2), np.log1p(-np.exp(hi_r)), hi_d - ln_p)
    ser = h * np.maximum(np.abs(m), 1.0) <= 0.25
    ln_d = np.where(ser, ser_d, np.where(m <= 0, ln_p + lo_1mr, hi_d))
    ln_1mr = np.where(ser, ser_d - ln_p, np.where(m <= 0, lo_1mr, hi_1mr))
    ln_r = np.where(ser, ln_1m_exp(ser_d - ln_p), np.where(m <= 0, lo_r, hi_r))
    return ln_p, ln_d, ln_r, ln_1mr


def ln_range(part, k, w):
    """ln F_R(w)/k, S_R(w)/k or f_R(w)/(k(k−1)) (part 0, 1, 2) at the w in array `w`, for one real k."""
    w = np.asarray(w, float)[:, None]
    z = Z[None, :]
    ln_p, ln_d, ln_r, ln_1mr = range_ln_d(z, w, np.log(w))
    lphi = -0.5 * z * z - LN_SQRT_2PI
    with np.errstate(divide="ignore", invalid="ignore"):
        if part == 0:
            ell = lphi + (k - 1) * ln_d
        elif part == 1:
            v = -np.expm1((k - 1) * ln_1mr)
            ell = lphi + (k - 1) * ln_p + np.where(v >= 2.2250738585072014e-308, np.log(v), math.log(k - 1) + ln_r)
        else:
            ell = lphi - 0.5 * (z - w) ** 2 - LN_SQRT_2PI + (k - 2) * ln_d
    mx = np.max(ell, axis=1, keepdims=True)
    return mx[:, 0] + np.log(H * np.sum(np.exp(ell - mx), axis=1))


@functools.lru_cache(maxsize=None)
def wstar(k):
    with mpmath.workdps(30):
        p = mpmath.mpf(0.625) / (mpmath.mpf(k) + mpmath.mpf(0.25))
        return float(-2 * mpmath.sqrt(2) * mpmath.erfinv(2 * p - 1))


def ln_erf(x):
    with np.errstate(divide="ignore"):
        return np.where(x < 0.5, np.log(erf(x)), np.log1p(-erfc(x)))


# form -> (closed form in w divided out, its term in k alone, part of ln_range). The term in k is added by
# `RangeFit` at run time; here it cancels against the factor ln_range leaves out in 40-digit arithmetic
# (`k_gap`), so rounding it per k node puts no noise in k into the fit.
BASE = {
    "RF": (lambda w, k: (k - 1) * ln_erf(w / (2 * SQ2)), lambda k: mpmath.log(k), 0),
    "vS": (lambda w, k: math.log(2) + ln_ncdf(-w / SQ2), lambda k: mpmath.log(k * (k - 1) / 2), 1),
    "Rf": (lambda w, k: (k - 2) * ln_erf(w / (2 * SQ2)) - w * w / 8,
           lambda k: mpmath.log(k * (k - 1)) - mpmath.log(2 * mpmath.pi) / 2 - mpmath.log(2), 2),
    "vf": (lambda w, k: -w * w / 4, lambda k: mpmath.log(k * (k - 1) / (2 * mpmath.sqrt(mpmath.pi))), 2),
}


def k_gap(form, k):
    """(factor ln_range leaves out) − (the base's term in k), as a double-double."""
    with mpmath.workdps(40):
        k = mpmath.mpf(k)
        v = mpmath.log(k) + (mpmath.log(k - 1) if BASE[form][2] == 2 else 0) - BASE[form][1](k)
        hi = float(v)
        return hi, float(v - hi)


def w_of(form, s, k):
    return np.sqrt(s) * wstar(k) if form in ("RF", "Rf") else wstar(k) + s


def chebpts(m):
    return np.cos(np.pi * (np.arange(m) + 0.5) / m)


def column(a):
    """Fit targets (truth − base) and weights at one k node, for every w node of one region."""
    form, s, k = a
    w = w_of(form, s, k)
    base, k_term, part = BASE[form]
    t = ln_range(part, k, w)
    hi, lo = k_gap(form, k)
    y = [math.fsum((ti, hi, lo, -bi)) for ti, bi in zip(t, base(w, k))]   # one rounding
    return np.array(y), 1 / np.maximum(1, np.abs(t + hi + float(k_term(mpmath.mpf(k)))))


def fit(pool, form, s0, s1, ka, kb, ns, nk):
    ts, tk = chebpts(OVER * ns), chebpts(OVER * nk)
    s = 0.5 * (s0 + s1) + 0.5 * (s1 - s0) * ts
    kap = 0.5 * (ka + kb) + 0.5 * (kb - ka) * tk
    cols = pool.map(column, [(form, s, 1 + math.exp(q)) for q in kap])
    Y = np.array([c[0] for c in cols]).T
    Wt = np.array([c[1] for c in cols]).T
    A = np.einsum("ia,jb->ijab", C.chebvander(ts, ns - 1), C.chebvander(tk, nk - 1)).reshape(-1, ns * nk)
    wv = Wt.reshape(-1)
    Aw, yw = A * wv[:, None], Y.reshape(-1) * wv
    # The weights span 1e-4..1, so one solve keeps only ~cond·ε·|Y| (1e-13 at |Y| = 14); refinement on the
    # f64 residual brings the coefficients down to the data's own noise.
    c = np.linalg.lstsq(Aw, yw, rcond=None)[0]
    for _ in range(3):
        c = c + np.linalg.lstsq(Aw, yw - Aw @ c, rcond=None)[0]
    Cf = c.reshape(ns, nk)
    return Cf, lambda Ct: np.max(np.abs(A @ Ct.reshape(-1) - Y.reshape(-1)) * wv)


def truncate(Cf, form, s0, s1, ka, kb, ns, nk):
    sg = np.linspace(s0 + 1e-6 * (s1 - s0), s1, 4 * ns)
    qg = np.linspace(ka, kb, 4 * nk)
    S_, Q_ = np.meshgrid(sg, qg, indexing="ij")
    ev = lambda c: C.chebval2d((2 * S_ - s0 - s1) / (s1 - s0), (2 * Q_ - ka - kb) / (kb - ka), c)
    full = ev(Cf)
    if form in ("RF", "Rf"):
        mag = np.maximum(1, np.abs(full))
    else:
        Kg = 1 + np.exp(Q_)
        W_ = np.vectorize(lambda s, k: float(w_of(form, s, k)))(S_, Kg)
        mag = np.maximum(1, np.abs(full + BASE[form][0](W_, Kg) + np.vectorize(lambda k: float(BASE[form][1](k)))(Kg)))
    lo, hi, thr = -18.0, -8.0, 0.0
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        if np.max(np.abs(ev(np.where(np.abs(Cf) >= 10 ** mid, Cf, 0.0)) - full) / mag) <= TRUNC:
            lo, thr = mid, 10 ** mid
        else:
            hi = mid
    return np.where(np.abs(Cf) >= thr, Cf, 0.0)


def rust(ranges):
    coef, kdeg, coef32, kdeg32 = [], [], [], []
    max_rows = max_kdeg = 0

    def region(Ct, s0, s1):
        nonlocal max_rows, max_kdeg
        rows, rows32 = [len(coef)], [len(coef32)]
        nrow = max(i + 1 for i in range(Ct.shape[0]) if Ct[i].any())
        for r in Ct[:nrow]:
            for j in np.nonzero(r)[0]:
                if abs(r[j]) < SMALL:
                    coef32.append(np.float32(r[j]))
                    kdeg32.append(int(j))
                else:
                    coef.append(float(r[j]))
                    kdeg.append(int(j))
            rows.append(len(coef))
            rows32.append(len(coef32))
        max_rows, max_kdeg = max(max_rows, nrow), max(max_kdeg, Ct.shape[1])
        offs = lambda xs: f"&[{', '.join(map(str, xs))}]"
        return f"Region {{ s0: {s0!r}, s1: {s1!r}, rows: {offs(rows)}, rows32: {offs(rows32)} }}"

    kr = []
    for k0, k1, ka, kb, parts in ranges:
        # `RangeFit` holds `REGIONS = len(UP)` series per part: the low one and len(UP) − 1 above w*.
        assert all(len(parts[p]) == len(UP) for p in ("tail", "dens"))

        def up(p):
            return "&[\n                " + ",\n                ".join(region(*r) for r in parts[p][1:]) + ",\n            ]"
        body = "".join(f"        {p}: Part {{\n            low: {region(*parts[p][0])},\n            up: {up(p)},\n        }},\n"
                       for p in ("tail", "dens"))
        kr.append(f"    KRange {{\n        k0: {k0!r},\n        k1: {k1!r},\n        ka: {ka!r},\n        kb: {kb!r},\n"
                  f"{body}    }},")
    assert max(len(coef), len(coef32)) < 65536
    flat = lambda xs, per: "\n".join("    " + " ".join(f"{x}," for x in xs[i:i + per]) for i in range(0, len(xs), per))
    return f"""//! Bivariate Chebyshev table of the `StudentizedRange` range integrals for
//! k ∈ ({ranges[0][0]:g}, {ranges[-1][1]:g}], read by `RangeFit` in `srange_fit.rs`.
//! Generated by `scripts/gen_srange_table.py`, which documents the layout;
//! do not edit by hand.

/// One region: `rows.len() − 1` coefficients of a Chebyshev series in the
/// w-coordinate on `[s0, s1]`; row `i` is itself a Chebyshev series in the
/// k-coordinate, with coefficients `COEF[rows[i]..rows[i + 1]]` at the degrees
/// `KDEG` of the same indices, and `COEF32[rows32[i]..rows32[i + 1]]` (those
/// below {SMALL:g} in size) at the degrees `KDEG32`.
pub(super) struct Region {{
    pub(super) s0: f64,
    pub(super) s1: f64,
    pub(super) rows: &'static [u16],
    pub(super) rows32: &'static [u16],
}}

/// One part (the tail or the density): the region below `w*`, in `(w/w*)²`
/// on `[0, 1]`, and the pieces above it, in `w − w*`, in increasing order.
pub(super) struct Part {{
    pub(super) low: Region,
    pub(super) up: &'static [Region],
}}

/// The table for `k ∈ [k0, k1]`, the k-coordinate `ln(k − 1)` mapped from
/// `[ka, kb]` onto `[−1, 1]`.
pub(super) struct KRange {{
    pub(super) k0: f64,
    pub(super) k1: f64,
    pub(super) ka: f64,
    pub(super) kb: f64,
    pub(super) tail: Part,
    pub(super) dens: Part,
}}

/// Regions in one part.
pub(super) const REGIONS: usize = {len(UP)};
/// Most rows in one region.
pub(super) const MAX_ROWS: usize = {max_rows};
/// Most k-coefficients in one row.
pub(super) const MAX_KDEG: usize = {max_kdeg};

#[rustfmt::skip]
pub(super) static RANGES: [KRange; {len(ranges)}] = [
{chr(10).join(kr)}
];

#[rustfmt::skip]
pub(super) static COEF: [f64; {len(coef)}] = [
{flat([repr(c) for c in coef], 4)}
];

#[rustfmt::skip]
pub(super) static KDEG: [u8; {len(kdeg)}] = [
{flat([str(d) for d in kdeg], 26)}
];

#[rustfmt::skip]
pub(super) static COEF32: [f32; {len(coef32)}] = [
{flat([str(c) for c in coef32], 6)}
];

#[rustfmt::skip]
pub(super) static KDEG32: [u8; {len(kdeg32)}] = [
{flat([str(d) for d in kdeg32], 26)}
];
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    ranges = []
    with Pool(a.jobs) as pool:
        for k0, k1, ns, nk in K_RANGES:
            ka, kb = math.log(k0 - 1), math.log(k1 - 1)
            parts = {}
            for part, low, up in (("tail", "RF", "vS"), ("dens", "Rf", "vf")):
                parts[part] = []
                for form, s0, s1 in [(low, 0.0, 1.0)] + [(up, x, y) for x, y in zip(UP[:-1], UP[1:])]:
                    Cf, resid = fit(pool, form, s0, s1, ka, kb, ns, nk)
                    Ct = truncate(Cf, form, s0, s1, ka, kb, ns, nk)
                    print(f"[{k0:g},{k1:g}] {part} {form} [{s0:g},{s1:g}]: {int((Ct != 0).sum())} coefficients, "
                          f"largest weighted residual at the fit points {resid(Ct):.1e}", flush=True)
                    parts[part].append((Ct, s0, s1))
            ranges.append((k0, k1, ka, kb, parts))
    OUT.write_text(rust(ranges))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
