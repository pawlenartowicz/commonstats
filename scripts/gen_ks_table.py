#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.4.1", "numpy==2.3.5"]
# ///
"""Write src/htest/ks/ks_table.rs: Durbin's matrix for the two-sided one-sample KS p as Chebyshev series.

Usage: uv run scripts/gen_ks_table.py [--check]   (30 s on one core; --check compares with the file, writes nothing)

Durbin (1968): P(D_n < d) = n!/n^n · (H^n)[k−1, k−1] with c = n·d, k = ⌈c⌉, h = k − c and a (2k − 1)-square matrix
H(c) that does not depend on n. So P = n!/n^n · Σ_j λ_j^n·r_j over the eigenvalues λ_j(c) of H, with weights r_j(c).
With M_j = c²·(1 − ln λ_j), R_j = c·r_j, w = n·d² = c²/n and Stirling's δ(n) = ln n! − ln(√(2πn)·(n/e)^n),
    P(D_n < d) = √(2π/w) · Σ_j R_j·exp(δ(n) − M_j/w),
which `table_sf` in src/htest/ks/one_sample.rs sums. As c grows, M_j goes to (j + 1)²·π²/8 and R_j to 1, 0, 1, 0, …

The table holds M_j and R_j as Chebyshev series in t = 1/c, one piece for each interval of EDGES and a last one from
c = LAST up. Pieces end at the half-integers below 5, where M_j and R_j have a kink (the corner of H holds
max(0, 2h − 1)^(2k−1)), and at 1.25, because ln λ_1 has a singularity at c = 1. The last piece interpolates
LAST_NODES values up to c = LAST_C and the limit at t = 0.
Layout: PIECES holds, by increasing c, (t at the upper end, t at the lower end, start in COEF, start in LEN, number
of terms j); LEN the lengths of the series M_0, R_0, M_1, R_1, … of each piece in turn; COEF their coefficients.
A series is cut where the rest moves P by less than CUT at the largest w of its piece.

An eigenpair comes from the secant method on the last row of (H − λ)·y = 0 at 60 digits, started at NumPy's f64
eigenvalues; the start does not reach the 17th digit. The printed error is that of P from the stored series, against
powers of H for c < 8 and fresh eigenpairs up to c = 500. About 1e-16 of it is the rounding of M_0 to f64.
"""
import argparse
import math
from pathlib import Path

import mpmath as mp
import numpy as np
from mpmath import mpf

OUT = Path(__file__).resolve().parents[1] / "src/htest/ks/ks_table.rs"
W_MAX = 3.7    # W_TABLE in one_sample.rs
N_MIN = 12     # N_TABLE in one_sample.rs
STOP = 41      # `table_sf` leaves out the terms with M_j/w above it
CUT = 1.5e-17
LAST = 18
EDGES = [1, 1.25] + [i / 2 for i in range(3, 10)] + list(range(5, LAST + 1))
NODES = 24     # per piece
LAST_TERMS, LAST_NODES, LAST_C = 12, 13, 200
BAND = 48      # 1/i! beyond it is below 2e-63
HALF = mpf(1) / 2

mp.mp.dps = 60
FACT = [1 / mp.factorial(i) for i in range(BAND + 1)]


def border(c):
    """(k, first column, last row) of H(c); elsewhere H[i, j] = 1/(i − j + 1)!."""
    c = mpf(c)
    k = int(mp.ceil(c))
    h, m = k - c, 2 * k - 1
    f = FACT + [mpf(0)] * m
    col = [(1 - h ** (i + 1)) * f[i + 1] for i in range(m)]
    corner = (1 - 2 * h**m + max(mpf(0), 2 * h - 1) ** m) * f[m]
    return k, col, [corner] + [(1 - h ** (m - i)) * f[m - i] for i in range(1, m)]


def durbin(c):
    """H(c) in full, for small c."""
    k, col, row = border(c)
    m = len(col)
    a = mp.matrix(m, m)
    for i in range(m):
        for j in range(min(i + 2, m)):
            a[i, j] = FACT[i - j + 1]
        a[i, 0] = col[i]
    for j in range(m):
        a[m - 1, j] = row[j]
    return k, a


def start(c):
    """The largest real positive eigenvalues, as M_j, in f64."""
    lam = np.linalg.eigvals(np.array(durbin(c)[1].tolist(), dtype=float))
    lam = sorted((x.real for x in lam if abs(x.imag) < 1e-9 * abs(x) and x.real > 1e-13), reverse=True)
    return [(1 - math.log(x)) * float(c) ** 2 for x in lam]


def eigenpairs(c, guess):
    """[(M_j, R_j)] at c, one per guess of M_j."""
    c = mpf(c)
    k, col, row = border(c)
    m = len(col)

    def last_row(lam):
        y = [mpf(1)]
        for i in range(m - 1):
            s = mp.fdot((FACT[i + 1 - j], y[j]) for j in range(max(1, i + 1 - BAND), i + 1))
            y.append(lam * y[i] - s - col[i])
        return mp.fdot(zip(row, y)) - lam * y[-1], y

    out = []
    for g in guess:
        a, b = (mp.exp(1 - g * s / c**2) for s in (1, 1 + mpf(10) ** -7))
        fa, fb = last_row(a)[0], last_row(b)[0]
        for _ in range(40):
            if fa == fb or abs(b - a) < mpf(10) ** -34 * abs(b):
                break
            a, b, fa = b, b - fb * (b - a) / (fb - fa), fb
            fb = last_row(b)[0]
        else:
            raise ArithmeticError(f"no eigenvalue near {g} at c = {c}")
        y = last_row(b)[1]
        # H is symmetric about its other diagonal, so the left eigenvector is y reversed.
        out.append(((1 - mp.log(b)) * c**2, c * y[k - 1] ** 2 / mp.fdot(zip(y, reversed(y)))))
    return out


def nodes(lo, hi, n):
    return [(lo + hi) / 2 + (hi - lo) / 2 * mp.cos(mp.pi * (i + HALF) / n) for i in range(n)]


def series(values, cut):
    """Chebyshev coefficients of the values at `nodes`, without the tail whose sum is below `cut`."""
    n = len(values)
    co = [2 * mp.fsum(v * mp.cos(mp.pi * k * (i + HALF) / n) for i, v in enumerate(values)) / n for k in range(n)]
    co[0] /= 2
    dropped = 0
    while n > 1 and dropped + abs(co[n - 1]) < cut:
        dropped += abs(co[n - 1])
        n -= 1
    return [float(x) for x in co[:n]]


def fit(values, w):
    """The series of every M_j and R_j from values[node][j] = (M_j, R_j), cut for tails at `w`."""
    out = []
    for j in range(min(map(len, values))):
        ms, rs = [v[j][0] for v in values], [v[j][1] for v in values]
        size = mp.sqrt(2 * mp.pi / w) * mp.exp(-min(ms) / w)
        out.append(series(ms, CUT / (size * max(map(abs, rs)) / w)))
        out.append(series(rs, CUT / size))
    return out


def piece(lo, hi):
    w = min(W_MAX, hi**2 / N_MIN)
    cs = [1 / t for t in nodes(1 / mpf(hi), 1 / mpf(lo), NODES)]
    starts = [start(c) for c in cs]
    terms = max(sum(m < STOP * w for m in s) for s in starts)
    return fit([eigenpairs(c, s[:terms]) for c, s in zip(cs, starts)], w)


def through(xs, ys, t):
    """The polynomial through (xs, ys) at t."""
    return mp.fsum(y * mp.fprod((t - x) / (a - x) for x in xs if x != a) for a, y in zip(xs, ys))


def last_piece():
    xs, ys = [mpf(0)], [[((j + 1) ** 2 * mp.pi**2 / 8, mpf(1 - j % 2)) for j in range(LAST_TERMS)]]

    def at(t):
        return [tuple(through(xs, [y[j][q] for y in ys], t) for q in (0, 1)) for j in range(LAST_TERMS)]

    for t in nodes(mpf(1) / LAST_C, mpf(1) / LAST, LAST_NODES):
        guess = [m for m, _ in at(t)] if len(xs) > 3 else start(1 / t)[:LAST_TERMS]
        pairs = eigenpairs(1 / t, guess)
        xs.append(t)
        ys.append(pairs)
    return fit([at(t) for t in nodes(mpf(0), mpf(1) / LAST, len(xs))], W_MAX)


def stored(table, c):
    """[(M_j, R_j)] of the stored series at c."""
    t = 1 / mpf(c)
    lo, hi, co = next(p for p in table if t >= p[0])
    x = (2 * t - lo - hi) / (hi - lo)
    v = [mp.fsum(a * mp.chebyt(i, x) for i, a in enumerate(s)) for s in co]
    return list(zip(v[::2], v[1::2]))


def cdf(pairs, n, c):
    w = mpf(c) ** 2 / n
    stirling = mp.factorial(n) / (mp.sqrt(2 * mp.pi * n) * (n / mp.e) ** n)
    return stirling * mp.sqrt(2 * mp.pi / w) * mp.fsum(r * mp.exp(-m / w) for m, r in pairs)


def worst(table):
    """The largest error of P(D_n < d) from the stored series, against powers of H for c < 8 and fresh eigenpairs above."""
    err = 0
    for c in (1.01, 1.3, 1.49, 1.7, 2.2, 2.6, 3.1, 3.8, 4.3, 4.49, 4.51, 4.8, 5.3, 6.7, 7.9):
        for n in sorted({max(N_MIN, int(2 * c) + 1), int(c * c / 3.6) + 15, 100}):
            k, h = durbin(c)
            true = (h**n)[k - 1, k - 1] * mp.factorial(n) / mpf(n) ** n
            err = max(err, abs(cdf(stored(table, c), n, c) - true))
    for c in (9.4, 12.6, 17.9, 18.1, 23.7, 37.3, 90.2, 250.6, 500.5):
        have = stored(table, c)
        fresh = eigenpairs(c, [m for m, _ in have])
        for w in (0.3, 1, 2, W_MAX):
            n = int(c * c / w) + 1
            err = max(err, abs(cdf(have, n, c) - cdf(fresh, n, c)))
    return float(err)


def rust(table):
    lens = [len(s) for *_, co in table for s in co]
    coef = [x for *_, co in table for s in co for x in s]
    rows, at, ln = [], 0, 0
    for lo, hi, co in table:
        rows.append(f"    ({float(lo)!r}, {float(hi)!r}, {at}, {ln}, {len(co) // 2}),\n")
        at += sum(map(len, co))
        ln += len(co)
    print(f"{len(table)} pieces, {len(lens)} series, {len(coef)} coefficients")
    return ("//! Durbin's matrix for the two-sided one-sample KS p as Chebyshev series, read by `table_sf` in\n"
            "//! `one_sample.rs`. Generated by `scripts/gen_ks_table.py`, which documents the layout; do not edit by hand.\n\n"
            f"pub(super) static PIECES: [(f64, f64, u16, u16, u8); {len(table)}] = [\n{''.join(rows)}];\n"
            f"#[rustfmt::skip]\npub(super) static LEN: [u8; {len(lens)}] = {lens};\n"
            f"pub(super) static COEF: [f64; {len(coef)}] = [\n" + "".join(f"    {x!r},\n" for x in coef) + "];\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    table = [(1 / mpf(b), 1 / mpf(a), piece(a, b)) for a, b in zip(EDGES, EDGES[1:])]
    table.append((mpf(0), 1 / mpf(LAST), last_piece()))
    text = rust(table)
    print(f"largest error of P(D_n < d) from the series: {worst(table):.1e}")
    if args.check:
        print("same as the file" if text == OUT.read_text() else "DIFFERS from the file")
    else:
        OUT.write_text(text)
