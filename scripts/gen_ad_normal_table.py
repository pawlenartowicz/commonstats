#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.3.5"]
# ///
"""Write src/htest/ad/ad_normal_table.rs: ln P(A² ≥ a) of the Anderson–Darling normality test, mean and sd estimated.

Usage: uv run scripts/gen_ad_normal_table.py [--check]   (about 1 s; --check compares with the file, writes nothing)

The reference values are tests/fixtures/ad_normal_values.csv; this script does not compute them. `n` is `inf` for the
limit law, `err` the absolute error of p. n = 3 to 5: integrals over the shapes of n ordered points. n = 6 and 7: the same
in more dimensions. n = 8 to 100: a chain of contour integrals, two of which fix the mean and the sd; up to n = 20 a
conditional quasi-random simulation takes its place where its error is smaller. Limit: the characteristic function.
`role` is `fit`, `check` or `both`; the fit does not use the `check` values, but for n = 3 to 9 they count in the choice
of the degrees. For n ≥ 10 every value with p ≥ 3e-8 and a ≤ 3.2 is also in the fit; refits with one n left out gave
errors at that n of at most 4.1e-5 for p > 0.01, 2.3e-4 to 0.001 and 4.2e-4 to 1e-5. The `fit` values of n = 3 to 7
carry a nominal error of 1e-7·p, those of n = 8 and 9 can lie above 1 by their error. n = 8, a = 0.6 was computed twice,
and both rows are in the fit.

With u = a/A, A = `largest(n)` the largest A² that n values can have, the table holds what a closed form leaves of ln p:
    n = 3 to 9:  ln p − (n − 2)·ln(1 − u)          one row of pieces in a per n
    n ≥ 10:      ln p − (n − 2)·(ln(1 − u) + u)    pieces in a, times a polynomial in 1/n
Both are Chebyshev series with f32 coefficients, fitted by least squares with the errors as weights. Neighbouring pieces
are fitted together, so that they meet. p = 1 below the first edge.
- n = 3 to 9: the pieces of `KINKS` end where p has a kink, the smallest A² with some of the values tied, and for n = 8
  and 9 also at 0.25 and 0.6. A piece takes the lowest degree within `LIMIT` of every value, in a or in √(a − lower end).
- n ≥ 10: `EDGES` and `DEGREES`. Above `join(n)`, where p is about 1e-7, p is `ln_tail`, scaled to meet the table there.
  The 24 constants of `TAIL` are only copied here. They are a fit to rare-event simulations at n = 10 to 1000, contour
  integrals at n = 20 to 100 and the limit law, for p below 4e-6 (below 5e-5 in the limit).
The script prints the largest error of the stored table by region, at the values of role `check` and `both`.
"""
import argparse
import csv
import math
import os
import re
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # the least-squares bits do not depend on the thread count
import numpy as np  # noqa: E402
from numpy.polynomial.chebyshev import chebval, chebvander  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VALUES = ROOT / "tests/fixtures/ad_normal_values.csv"
OUT = ROOT / "src/htest/ad/ad_normal_table.rs"
INF = math.inf

# Smallest A², the cuts between, largest A².
KINKS = {
    3: [0.1894880545375659, 0.4877667358939841],
    4: [0.15409738014614138, 0.28389137926903807, 0.3478995976619661, 0.5760244842385456, 0.8268376684454859],
    5: [0.13071244687299277, 0.21637876467987915, 0.27461527178612855, 0.36432, 0.43758, 0.4709, 0.59913,
        0.7995458667216626, 1.204711129320339],
    6: [0.11398831093382711, 0.2284385721620188, 0.3532, 0.4746, 0.9267475729317534, 1.5988134440347288],
    7: [0.1013716019473776, 0.196356543052274, 0.4394, 0.7255, 1.1391073745496865, 1.9995412373443866],
    8: [0.09147945079031672, 0.25, 0.6, 1.2821, 1.7788, 2.402500358340731],
    9: [0.08349393300095365, 0.25, 0.6, 1.4876, 2.1504, 2.80564571764838],
}
LIMIT = (1e-4, 5e-4)       # relative error beyond `err`, for p ≥ 0.01 and below
EDGES = [0.04, 0.2, 0.5, 1.2, 3.2]
DEGREES = (8, 5)           # in a and in 1/n
FLOOR = 1e-5               # the relative error below which a value gets no more weight
MEET = 1e8                 # weight of the rows that join two pieces
SLOPE = 5.07970107         # the limit law falls as exp(−SLOPE·a)
TAIL = [
    0.46303318, 0.16310493, 0.17153769, 0.11255699, -1.0578323, 1.7958838, 1.970643, -3.0113963,
    0.6710725, 4.1699599, 4.3584281, -14.190541, -3.2192435, -17.751742, 1.3754038, 0.7775126,
    -0.84321021, 0.98141816, 0.32711811, 0.05073178, 0.47364094, -0.93019103, 3.7610328, -19.921292,
]
BANDS = [(0.01, 2), (1e-3, 0.01), (1e-5, 1e-3), (1e-8, 1e-5), (0, 1e-8)]


def read():
    """{n: rows (a, p, err)} for the fit and for the check."""
    fit, check = {}, {}
    with VALUES.open() as f:
        for r in csv.DictReader(f):
            for role, rows in (("fit", fit), ("check", check)):
                if r["role"] in (role, "both"):
                    rows.setdefault(float(r["n"]), []).append([float(r[k]) for k in ("a", "p", "err")])
    return [{n: np.array(t) for n, t in rows.items()} for rows in (fit, check)]


def largest(n):
    """The largest A² of n values: one apart from the others, which are tied."""
    if n < 10:
        return KINKS[n][-1]

    def ln_phi(z):
        if z < -30:
            q = 1 / (z * z)
            return -z * z / 2 - math.log(-z) - math.log(2 * math.pi) / 2 + math.log1p(-q * (1 - 3 * q * (1 - 5 * q)))
        return math.log(math.erfc(-z / math.sqrt(2)) / 2)
    r = math.sqrt(n)
    top, rest = (n - 1) / r, -1 / r
    return -n - ((n - 1)**2 * ln_phi(rest) + (2 * n - 1) * ln_phi(top) + ln_phi(-top) + (n * n - 1) * ln_phi(-rest)) / n


def closed(a, n):
    """The part of ln p that the table does not hold."""
    if n == INF:
        return 0 * a
    u = a / largest(n)
    return (n - 2) * (np.log1p(-u) + (u if n >= 10 else 0))


def solve(widths, parts):
    """Least squares for all pieces of one row. A part is ({piece: matrix}, right-hand side)."""
    at = np.r_[0, np.cumsum(widths)]
    m, y = np.zeros((sum(len(y) for _, y in parts), at[-1])), np.concatenate([y for _, y in parts])
    row = 0
    for blocks, left in parts:
        for i, block in blocks.items():
            m[row:row + len(left), at[i]:at[i + 1]] = block
        row += len(left)
    size = np.linalg.norm(m, axis=0)
    return np.split(np.linalg.lstsq(m / size, y, rcond=1e-14)[0] / size, at[1:-1])


def place(a, lo, hi, root):
    x = (a - lo) / (hi - lo)
    return 2 * (np.sqrt(np.maximum(x, 0)) if root else x) - 1


def inside(t, lo, hi):
    return t[(t[:, 0] >= lo) & (t[:, 0] <= hi)].T


def small(n, fit, check):
    """The pieces (lo, hi, root, coefficients) of one n below 10."""
    def matrix(lo, hi, root, degree, floor):
        a, p, err = inside(fit, lo, hi)
        w = 1 / np.hypot(err / p / 2, floor)
        return chebvander(place(a, lo, hi, root), degree) * w[:, None], (np.log(p) - closed(a, n)) * w

    def good(c, lo, hi, root):
        for t in (fit, check):
            a, p, err = inside(t, lo, hi)
            off = abs(np.expm1(chebval(place(a, lo, hi, root), c) + closed(a, n) - np.log(p))) - err / p
            if (off > np.where(p >= 0.01, *LIMIT)).any():
                return False
        return True

    shapes = []
    for lo, hi in zip(KINKS[n], KINKS[n][1:]):
        points = inside(fit, lo, hi).shape[1]
        shapes.append(next((lo, hi, root, d) for d in range(2, points - 1) for root in (False, True)
                           if good(np.linalg.lstsq(*matrix(lo, hi, root, d, 1e-6), rcond=1e-13)[0], lo, hi, root)))
    parts = [({i: m}, y) for i, s in enumerate(shapes) for m, y in [matrix(*s, FLOOR)]]
    for i in range(1, len(shapes)):
        ends = {i - 1: chebvander([1.0], shapes[i - 1][3]), i: -chebvander([-1.0], shapes[i][3])}
        parts.append(({j: MEET * m for j, m in ends.items()}, np.zeros(1)))
    return [(*s[:3], c) for s, c in zip(shapes, solve([s[3] + 1 for s in shapes], parts))]


def big(fit):
    """The pieces for n ≥ 10: coefficients by piece, degree in a, degree in 1/n."""
    def matrix(a, t, i):
        x = chebvander(place(a, EDGES[i], EDGES[i + 1], False), DEGREES[0])
        return (x[:, :, None] * chebvander(20 * t - 1, DEGREES[1])[:, None, :]).reshape(len(a), -1)

    parts = []
    for n, rows in fit.items():
        for i in range(len(EDGES) - 1):
            a, p, err = inside(rows, EDGES[i] - 1e-9, EDGES[i + 1] + 1e-9)
            w = 1 / np.hypot(err / p / 2, FLOOR)
            parts.append(({i: matrix(a, 0 * a + 1 / n, i) * w[:, None]}, (np.log(p) - closed(a, n)) * w))
        if n <= 20:            # p = 1 between the first edge and the smallest A²
            a = np.arange(EDGES[0], rows[0, 0] - 0.0099, 0.01)
            parts.append(({0: matrix(a, 0 * a + 1 / n, 0) / FLOOR}, -closed(a, n) / FLOOR))
    t = np.linspace(0, 0.1, DEGREES[1] + 1)
    for i in range(1, len(EDGES) - 1):
        a = 0 * t + EDGES[i]
        parts.append(({i - 1: MEET * matrix(a, t, i - 1), i: -MEET * matrix(a, t, i)}, 0 * t))
    shape = [d + 1 for d in DEGREES]
    return np.array(solve([math.prod(shape)] * (len(EDGES) - 1), parts)).reshape(-1, *shape)


def join(n):
    """Where the formula takes over from the table."""
    return 3.165 - 5.7 / n - 16 / n**2


def ln_tail(a, n):
    """ln p for very small p: the sum of two terms, the second for shapes near one outlier."""
    c = TAIL
    ln_p = c[0] + c[1] / a + c[2] / a**2 - SLOPE * a - math.log(a) / 2
    if n == INF:
        return ln_p
    u = a / largest(n)
    if u >= 1:
        return -INF
    v, ln_v = 1 - u, math.log1p(-u)
    one = (ln_p + (n - 2) * (ln_v + u) + a * u * np.polyval(c[7:2:-1], u) + u * np.polyval(c[11:7:-1], u)
           + (c[12] + c[13] * u + c[14] / a) / n)
    if n > 300 and u < 0.3:    # the second term is negligible here, and its fit does not hold
        return one
    two = (n - 2) * ln_v + c[15] + c[16] * n + c[17] * math.log(n) + v * (n * np.polyval(c[20:17:-1], v)
                                                                          + np.polyval(c[23:20:-1], v))
    return np.logaddexp(one, two)


def ln_p(table, a, n):
    """ln P(A² ≥ a) from the stored numbers."""
    big, rows, pieces, coef = table
    if n < 10:
        first, count = rows[int(n) - 3]
        row = pieces[first:first + count]
        if a <= row[0][0]:
            return 0.0
        if a >= row[-1][1]:
            return -INF
        lo, hi, root, start, length = next(p for p in row if a < p[1])
        y = chebval(place(a, lo, hi, root), coef[start:start + length])
    elif a > join(n):
        return ln_tail(a, n) + ln_p(table, join(n), n) - ln_tail(join(n), n)
    elif a <= EDGES[0]:
        return 0.0
    else:
        i = max(i for i in range(len(EDGES) - 1) if a >= EDGES[i])
        y = chebval(place(a, EDGES[i], EDGES[i + 1], False), chebval(20 / n - 1, big[i].T))
    return min(y + closed(a, n), 0.0)


def rust(table):
    big, rows, pieces, coef = table
    f32 = lambda c: ", ".join(str(v) for v in c)
    lines = lambda v, k: "".join(f"    {', '.join(v[i:i + k])},\n" for i in range(0, len(v), k))
    blocks = "".join("    [\n" + "".join(f"        [{f32(r)}],\n" for r in piece) + "    ],\n" for piece in big)
    ends = "".join(f"    ({lo!r}, {hi!r}, {str(root).lower()}, {start}, {length}),\n"
                   for lo, hi, root, start, length in pieces)
    return f"""\
//! ln P(A² ≥ a) of the Anderson–Darling normality test as Chebyshev series, less a
//! closed form in a/A with A the largest A² of n values. Generated by
//! `scripts/gen_ad_normal_table.py`, which documents the layout and the fit;
//! do not edit by hand.

/// Ends of the pieces of `BIG` in a. p = 1 up to the first.
#[rustfmt::skip]
pub(super) static EDGES: [f64; {len(EDGES)}] = {EDGES};

/// n ≥ 10, by piece, degree in a and degree in 1/n. The variables are a from
/// the ends of the piece, and 1/n from 0 to 0.1, onto −1 to 1.
#[rustfmt::skip]
pub(super) static BIG: [[[f32; {big.shape[2]}]; {big.shape[1]}]; {big.shape[0]}] = [
{blocks}];

/// n = 3 to 9: the first piece in `PIECES` and the number of pieces.
#[rustfmt::skip]
pub(super) static SMALL: [(u8, u8); {len(rows)}] = {rows};

/// Lower and upper end in a, whether the variable is the root of the distance
/// from the lower end, start and length in `COEF`. The first end is the
/// smallest A² of n values, the last the largest.
#[rustfmt::skip]
pub(super) static PIECES: [(f64, f64, bool, u8, u8); {len(pieces)}] = [
{ends}];

/// Coefficients of `PIECES`, lowest degree first.
#[rustfmt::skip]
pub(super) static COEF: [f32; {len(coef)}] = [
{lines([str(c) for c in coef], 6)}];

/// Constants of the formula for very small p, n ≥ 10.
#[rustfmt::skip]
pub(super) static TAIL: [f64; {len(TAIL)}] = [
{lines([repr(c) for c in TAIL], 6)}];
"""


def same(old, new):
    """Equal, but for the last bit of the fitted f32 numbers, which another BLAS or CPU can move."""
    fitted = re.compile(r"static (?:BIG|COEF): .*?^\];", re.DOTALL | re.MULTILINE)
    number = re.compile(r"-?\d+\.\d+(?:e-?\d+)?|-?\d+e-?\d+")
    rest = lambda text: fitted.sub(lambda m: number.sub("", m[0]), text)
    numbers = lambda text: [float(v) for part in fitted.findall(text) for v in number.findall(part)]
    return rest(old) == rest(new) and all(
        math.isclose(a, b, rel_tol=1.3e-7, abs_tol=1e-10) for a, b in zip(numbers(old), numbers(new)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    fit, check = read()
    rows, pieces, coef = [], [], []
    for n in KINKS:
        new = small(n, fit[n], check[n])
        rows.append((len(pieces), len(new)))
        for lo, hi, root, c in new:
            pieces.append((lo, hi, root, len(coef), len(c)))
            coef += list(c.astype(np.float32))
    table = big({n: t for n, t in fit.items() if n >= 10}).astype(np.float32), rows, pieces, coef
    print(f"{table[0].size} coefficients for n >= 10, {len(coef)} in {len(pieces)} pieces for n = 3 to 9")
    for name, few in (("n = 3 to 9", True), ("n >= 10", False)):
        t = np.array([(p, abs(math.expm1(ln_p(table, a, n) - math.log(p))))
                      for n, rs in check.items() if (n < 10) == few for a, p, _ in rs])
        for lo, hi in BANDS:
            off = t[(t[:, 0] >= lo) & (t[:, 0] < hi), 1]
            print(f"{name}, p from {lo:g} to {min(hi, 1):g}: largest relative error {off.max():.1e} at {len(off)} values")
    old, text = OUT.read_text() if OUT.exists() else "", rust(table)
    if same(old, text):
        print("same as the file")
    elif args.check:
        raise SystemExit("DIFFERS from the file")
    else:
        OUT.write_text(text)


if __name__ == "__main__":
    main()
