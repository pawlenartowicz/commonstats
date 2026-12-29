#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.4.1"]
# ///
"""Write the table GAP of src/htest/ks/one_sample.rs: what `kolmogorov_approx_sf` lacks for W_TABLE ≤ w < 6.

Usage: uv run scripts/gen_ks_gap.py [--check]   (--check compares with the file, writes nothing)

With w = n·d², P(D_n ≥ d) = approx + 2·exp(−8w)·Σ_{i<5} Σ_{j<4} GAP[i][j]·w^j·n^(−(4 + i)/2). The approximation has the
terms of the Pelz & Good (1976) expansion through n^(−3/2); the sum stands for the next five orders at l = 2. Its
coefficients are fitted by least squares on the relative error of P, at the sizes SIZES and 11 values of w each.
P is exact: a power of Durbin's (1968) matrix, H(c) in `gen_ks_table.py`, in fixed point with 256 bits. The approximation is
that of `kolmogorov_approx_sf` at 60 digits. The printed error is that of P from the stored table, between the fitted points.
"""
import argparse
import re
from pathlib import Path

import mpmath as mp
from mpmath import mpf

FILE = Path(__file__).resolve().parents[1] / "src/htest/ks/one_sample.rs"
SIZES = [40, 43, 47, 55, 65, 80, 100, 120, 160, 200, 300, 450, 700]
WS = [mpf(3705 + 210 * j) / 1000 for j in range(11)]
CHECK = [(n, mpf(w) / 100) for n in (41, 50, 72, 145, 250, 600) for w in (370, 379, 402, 455, 517, 599)]
BITS = 256
BAND = 48  # 1/i! beyond it is below 2e-63

mp.mp.dps = 60


def exact(n, w):
    """P(D_n ≥ d), with H/e in place of H so that its powers stay near 1."""
    c = mp.sqrt(n * w)
    k = int(mp.ceil(c))
    h, m = k - c, 2 * k - 1
    fixed = lambda x: int(mp.ldexp(x / mp.e, BITS))
    f = [1 / mp.factorial(i) for i in range(m + 1)]
    inner = [fixed(x) for x in f[: BAND + 1]]
    col = [fixed((1 - h ** (i + 1)) * f[i + 1]) for i in range(m)]
    row = [fixed((1 - h ** (m - j)) * f[m - j]) for j in range(m)]
    row[0] = fixed((1 - 2 * h**m + max(mpf(0), 2 * h - 1) ** m) * f[m])
    v = [int(i == k - 1) << BITS for i in range(m)]
    for _ in range(n):
        new = []
        for i in range(m - 1):
            lo = max(1, i + 1 - BAND)
            s = sum(a * b for a, b in zip(inner[i + 1 - lo :: -1], v[lo : i + 2]))
            new.append((col[i] * v[0] + s) >> BITS)
        new.append(sum(a * b for a, b in zip(row, v)) >> BITS)
        v = new
    return 1 - mp.factorial(n) * (mp.e / n) ** n * mp.ldexp(v[k - 1], -BITS)


def approx(n, w):
    """`kolmogorov_approx_sf`, from w = PG_BELOW up."""
    d, z, s = mp.sqrt(w / n), mp.sqrt(w), 1 / mp.sqrt(n)
    pair = 2 * mp.fsum(
        d / (d + mpf(j) / n) * mp.binomial(n, j) * (d + mpf(j) / n) ** j * (1 - d - mpf(j) / n) ** (n - j)
        for j in range(int(n * (1 - d)) + 1)
    )
    tail = 0
    for l in range(2, 9):
        q = mpf(l * l)
        a1 = -2 * q * z / 3
        a2 = -(16 * q**2 * w**2 - 8 * q**2 * w - 20 * q * w + 2 * q - 1) / 36
        a3 = q * z * (240 * q**2 * w**2 - 40 * q**2 * w - 476 * q * w + 30 * q + 87) / 810
        b2, b3 = (4 * q * w - 1) / 36, -q * z * (4 * q * w - 3) / 54
        sign = 2 if l % 2 else -2
        tail += mp.exp(-2 * q * w) * (sign * (1 + s * (a1 + s * (a2 + s * a3))) - 2 * s**2 * (b2 + s * b3))
    return pair + tail


def terms(n, w):
    return [2 * mp.exp(-8 * w) * w**j * mpf(n) ** (-mpf(4 + i) / 2) for i in range(5) for j in range(4)]


def fit():
    rows, rhs = [], []
    for n in SIZES:
        for w in WS:
            p = exact(n, w)
            rows.append([t / p for t in terms(n, w)])
            rhs.append((p - approx(n, w)) / p)
    return [float(f"{float(x):.7e}") for x in mp.qr_solve(mp.matrix(rows), mp.matrix(rhs))[0]]


def rust(co):
    num = lambda x: re.sub(r"\.?0*e\+0?", "e", f"{x:.7e}")
    rows = ["    [" + ", ".join(map(num, co[4 * i : 4 * i + 4])) + "],\n" for i in range(5)]
    return "const GAP: [[f64; 4]; 5] = [\n" + "".join(rows) + "];\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    co = fit()
    err = 0
    for n, w in CHECK:
        p = exact(n, w)
        err = max(err, abs((approx(n, w) + mp.fdot(co, terms(n, w))) / p - 1))
    print(f"largest relative error between the fitted points: {float(err):.1e}")
    old = FILE.read_text()
    text = re.sub(r"const GAP: .*?\n\];\n", lambda _: rust(co), old, count=1, flags=re.S)
    if args.check:
        print("same as the file" if text == old else "DIFFERS from the file")
    else:
        FILE.write_text(text)
