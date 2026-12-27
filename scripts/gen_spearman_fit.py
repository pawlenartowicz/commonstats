#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.3.5", "scipy==1.16.3"]
# ///
"""Write src/htest/spearman_fit_table.rs: the series g of `spearman_upper` in src/htest/rankcor.rs.

Usage: uv run scripts/gen_spearman_fit.py

g(x, n) = n·y⁴·P₀(y) + y³·P₁(y) + y²·P₂(y)/n with y = x² is what is left of ln P(r_s ≥ x) after ln T + c/T (`base`).
It is a least-squares fit to the exact counts of n = 18 to 20 (tests/fixtures/rankcor_null.json) and to P at the
sizes SIZES from a saddlepoint approximation (`saddle`). Its error falls as 1/n at a fixed x, so the terms in 1/n and
1/n² taken from the counts of n = 15 to 20 remove it (`correction`).
The script checks the series against tests/fixtures/spearman_tail.json, which the fit does not use: exact counts at
n = 21 to 24 and simulated tails at n = 30 to 200. It prints the largest errors.
"""
import json
import math
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # one-thread BLAS: the least-squares bits do not vary
import numpy as np  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402
from scipy.special import log_ndtr  # noqa: E402
from scipy.stats import t as student  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"
OUT = ROOT / "src" / "htest" / "spearman_fit_table.rs"
COUNTS = dict(json.loads((FIXTURES / "rankcor_null.json").read_text())["spearman_counts"])
SIZES = (22, 26, 32, 40, 60, 100, 200, 400)
X = [0.02, 0.06] + [k / 20 for k in range(2, 19)] + [0.93, 0.95, 0.965]
DEGREES = (5, 4, 3)          # of P₀, P₁, P₂
# Relative error aimed at, by −log₁₀ p.
TOLERANCE = ([0.3, 3, 5, 8, 12, 20, 50, 300], [3e-4, 6e-4, 2e-3, 5e-3, 0.1, 2, 5, 10])


def cgf(n, th, f):
    """ln E exp(θS) = ln(per W/n!) for W = exp(θab), a and b the centred ranks, and the scaling f that starts the next
    call. exp(f)·W·exp(f) is doubly stochastic; its permanent is that of McCullagh (2014, An asymptotic approximation
    for the permanent of a doubly stochastic matrix)."""
    a = np.arange(n) - (n - 1) / 2
    w = th * np.outer(a, a)
    for _ in range(5000):
        g = w + f
        top = g.max(1)
        g = -top - np.log(np.exp(g - top[:, None]).sum(1))
        f, step = (f + g) / 2, np.abs(g - f).max()
        if step < 1e-13:
            break
    w = np.exp(w + f + f[:, None])
    t2 = n / (n - 1)
    return -2 * f.sum() - n * math.log(n) - np.linalg.slogdet(np.eye(n) + t2 / n - t2 * w @ w)[1] / 2, f


def saddle(n):
    """(x, ln P(S ≥ s)) at x = (s − ½)/M near X, down to 1e-300: the tail formula of Lugannani and Rice for a lattice."""
    top = (n ** 3 - n) / 12
    f, th, slope, var, out = np.full(n, -math.log(n) / 2), 0.0, 0.0, top * top / (n - 1), []
    for x in X:
        while slope < 0.99 * x * top:
            th = min(th + (x * top - slope) / var, 1.3 * th or 1)
            h = th * 2e-3
            (lo, _), (mid, f), (hi, _) = cgf(n, th - h, f), cgf(n, th, f), cgf(n, th + h, f)
            slope, var = (hi - lo) / (2 * h), (hi - 2 * mid + lo) / h ** 2
        w = math.sqrt(2 * (th * slope - mid))
        u = 2 * math.sinh(th / 2) * math.sqrt(var)
        mills = math.exp(-w * w / 2 - log_ndtr(-w)) / math.sqrt(2 * math.pi)
        ln_p = log_ndtr(-w) + math.log1p((1 / u - 1 / w) * mills)
        if ln_p < -690:
            break
        out.append((slope / top, ln_p))
    return np.array(out).T


def exact(n):
    """(x, ln P) at every score above 0, from the counts."""
    top = (n ** 3 - n) / 12
    p = np.cumsum([c / math.factorial(n) for c in COUNTS[n]])
    x = (top - np.arange(len(p)) - 0.5) / top
    return x[x > 0], np.log(p[x > 0])


def powers(x, n):
    y = np.stack([x ** (2 * i) for i in range(1, 10)], 1)
    return np.hstack([y / n, y / n ** 2])


def correction():
    rows, left = [], []
    for n in range(15, 21):
        x, ln_p = saddle(n)
        at, want = exact(n)
        rows.append(n * powers(x, n))
        left.append(n * (CubicSpline(at[::-1], want[::-1])(x) - ln_p))
    return np.linalg.lstsq(np.concatenate(rows), np.concatenate(left), rcond=None)[0]


def base(x, n):
    """ln T + c/T, as in `spearman_upper`."""
    n = float(n)
    y, df, n5 = x * x, n - 2, n + 5
    a = 3 * (n - 3) * (n + 3) ** 2 * n5 / (50 * (n * (n - 1)) ** 2)
    b = (2 * n5 ** 2 * (n + 7) * (n + 9) * np.polyval([40.0, -404, 648, 3377, -2017, -8799, -1755, 3150], n)
         / (1225 * (n * (n - 1)) ** 4 * (n + 1) ** 2 * (n + 2)))
    k = x * (a * (y - 3 / (n + 3)) + b * (y * (y - 10 / (n + 7)) + 15 / (n5 * (n + 7))))
    ln_t = student.logsf(x * np.sqrt(df / (1 - y)), df)
    ln_f = 0.5 * math.log(df) + student.logpdf(0, df) + 0.5 * df * np.log1p(-y)
    return ln_t + np.exp(ln_f - ln_t) * k


def series(c, x, n):
    y = x * x
    p = [np.polyval(c[j][::-1], y) for j in range(3)]
    return y * y * (n * y * y * p[0] + y * p[1] + p[2] / n)


def fit():
    fix = correction()
    points = [(n, *exact(n)) for n in (18, 19, 20)]
    for n in SIZES:
        x, ln_p = saddle(n)
        points.append((n, x, ln_p + powers(x, n) @ fix))
    rows, left = [], []
    for n, x, ln_p in points:
        y = x * x
        lead = (n * y ** 4, y ** 3, y * y / n)
        weight = 1 / np.interp(-ln_p / math.log(10), *TOLERANCE) / math.sqrt(len(x))
        # Chebyshev polynomials of 2y − 1, for the conditioning.
        cheb = [lead[j] * np.cos(i * np.arccos(2 * y - 1)) for j, d in enumerate(DEGREES) for i in range(d + 1)]
        rows.append((np.array(cheb) * weight).T)
        left.append((ln_p - base(x, n)) * weight)
    c = np.linalg.lstsq(np.concatenate(rows), np.concatenate(left), rcond=None)[0]
    out = []
    for d in DEGREES:
        own, c = c[:d + 1], c[d + 1:]
        poly = np.polynomial.Chebyshev(own, domain=[0, 1]).convert(kind=np.polynomial.Polynomial).coef
        out.append([float(f"{v:.8g}") for v in poly])
    return out


def main():
    c = fit()
    lines = "".join(f"    &[{', '.join(map(repr, p))}],\n" for p in c)
    OUT.write_text(f"""\
//! The series of `spearman_upper` in `rankcor.rs`: P₀, P₁ and P₂, lowest
//! power first. Generated by `scripts/gen_spearman_fit.py`, which documents the
//! fit; do not edit by hand.

#[rustfmt::skip]
pub(super) static SPEARMAN_FIT: [&[f64]; 3] = [
{lines}];
""")
    rows = np.array(json.loads((FIXTURES / "spearman_tail.json").read_text()))
    n, q, p = rows[:, 0], rows[:, 1], rows[:, 2]
    x = 1 - (12 * q + 6) / (n ** 3 - n)
    for name, sizes in (("counts, n 21 to 24", n < 25), ("simulated, n 30 to 200", n > 25)):
        for least in (1e-3, 1e-4, 1e-6, 1e-8, 1e-10):
            k = sizes & (p >= least)
            off = max(abs(math.exp(base(v, m) + series(c, v, m)) / w - 1) for v, m, w in zip(x[k], n[k], p[k]))
            print(f"{name}, p >= {least:g}: largest error {100 * off:.2f}%")


if __name__ == "__main__":
    main()
