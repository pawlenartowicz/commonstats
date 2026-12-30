#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.4.1", "numpy==2.3.5"]
# ///
"""Write src/htest/ad/ad_limit_table.rs and ad_table.rs: P(A²_n ≥ a) of the Anderson–Darling test, known distribution.

Usage: uv run scripts/gen_ad_table.py [--check]          fit the tables to the values (1 min on one core)
       uv run scripts/gen_ad_table.py --values           compute the values that are missing (hours of one core for all)
       uv run scripts/gen_ad_table.py --check-values     compute some of them again in other ways (4 hours of one core)
--check compares with the files and writes nothing. --workers N goes with the last two. They build
scripts/ad_reference.cpp with g++ and need 80-bit `long double`, as the fit does (x86-64). A value computed again can
differ by 2e-16 of itself, and a table fitted to it in the last digits: --check then prints `DIFFERS from the files`.

Values: tests/fixtures/ad_values.csv, `set,role,n,a,p` with p = P(A²_n ≥ a) and n = 0 for the limit law. `a` is the
number that p belongs to, not a rounding of it. Rows of role `fit` make the tables, rows of role `check` only test them.
A value of p that rounding puts above 1 is stored as 1. Sets:
    pieces  n = 2 to 8, between the kinks of p, which lie at the least A² of the ways to cut the sample into blocks
    least   n = 9 to 15, pieces that start at the least A²
    main    the limit law and 59 n from 16 to 700, on the pieces EDGES
    near    A² ≥ 18, A² ≤ 2.6·n, scattered over n up to 1000 and A²
    far     A² against n, for the pieces B_EDGES of A²/n
    limit   the limit law, A² ≥ 20
    random  random n up to 403 and A² from 8 to 700
The n of HELD take no part in the fit, to test the tables between the n that do.

Tables: every row is a Chebyshev series, lowest degree first, on the piece mapped to [−1, 1], of p in a scaled form:
    kind 0  p                                        in a
    kind 1  p·e^a·√a                                 in a
    kind 2  p·e^a                                    in √((a − lo)/(hi − lo))
    kind 3  p·e^a/C_n, C_n = 2·e^(−n)·n^n/n!         in a/n
- n < 28 has its own rows: SMALL[n] is (first piece in SEG, number of pieces), a piece (lo, hi, kind, row). Past the
  last piece of n ≤ 7, p = C_n·e^(−a).
- n ≥ 28, A² < 20: the limit law plus z·c(a, z), z = 1/n, scaled as the limit law is on that piece. Z holds the ranges
  of z (lo, hi), BLOCK[17·range + piece] is (first row, number of rows); row i is the factor of T_i in z.
- n ≥ 8, A² ≥ 20: p·e^a·√(πa/3) in 40/a − 1 with rows in 0.8·a/n − 1 (NEAR) while a/n ≤ 2.5, then p·e^a/C_n in a/n
  with rows in 16/n − 1 (FAR: lo, hi, first row, number of rows), and p = C_n·e^(−a) from a/n = 42 on.
- The limit law: PIECES is (hi, lo, whether kind 1 or 0, start, length), then TAIL, p·e^a·√(πa/3) in 40/a − 1.
A row keeps its leading coefficients as f64 and the rest, too small for the rounding to matter, as f32: ROW is (start in
HI, start in LO, number in HI, whole length). Coefficients below half a step are cut, and one goes to HI while its f32
rounding can pass half a step.

As n → ∞ with a/n = b fixed, p·e^a/C_n → 1/φ'(c) with φ(c) = c·coth(c/2) − 2 = b; this gives the edge 1/a = 0 of NEAR
and 1/n = 0 of FAR.
"""
import argparse
import bisect
import functools
import math
import os
import random
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from mpmath import coth, exp, factorial, findroot, log, mp, mpf, nstr, pi, quad, sin, sinh, sqrt
from numpy.polynomial import chebyshev

mp.dps = 30
LD = np.longdouble
ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "tests" / "fixtures" / "ad_values.csv"
OUT = ROOT / "src" / "htest" / "ad"

EDGES = [.03, .045, .06, .08, .11, .16, .23, .33, .5, .75, 1.1, 1.6, 2.4, 3.6, 5.4, 8., 12., 20.]   # in A²
OFFSETS = [0, .015, .04, .08, .13, .2, .3, .45, .65, .95, 1.4, 2.1, 3.2, 5, 8, 13, 20]             # from the least A²
B_EDGES = [.6, 1.25, 2.5, 4.5, 8., 14., 24., 42.]                                                  # in A²/n
Z_RANGES = [(28, 50, 10), (50, 115, 9), (115, None, 9)]                                            # n, n, degree in 1/n
MAIN_N = [*range(16, 41), 43, 45, 47, 50, 53, 57, 60, 64, 68, 72, 76, 80, 85, 90, 95, 100, 108, 115, 122, 130, 140,
          150, 165, 180, 190, 220, 250, 260, 300, 350, 420, 430, 500, 700]
FAR_N = [*range(2, 13), 14, 16, 18, 21, 24, 28, 33, 40, 52, 70]
HELD = {"main": {31, 37, 43, 57, 76, 100, 150, 220, 300, 700}, "near": {34, 47, 52, 75, 150, 210, 330, 700, 1000},
        "far": {10, 16, 24, 40, 100}}
NODES = {"pieces": 26, "least": 22, "main": 20, "far": 18, "limit": 16}   # fitted values per piece
BETWEEN = [.03, .13, .41, .77, .96]                                       # check points of a piece, as shares of it
NEAR_B, NEAR_X = 26, 14                                                   # degrees of NEAR in A²/n and 1/A²
FAR_Z = 9                                                                 # degree of FAR in 1/n
A_MAX = 700.0                                                           # check points stop where p leaves f64
STEP = {"small": 2.0**-47, "rest": 2.0**-43, "main": 2.0**-44}


# --- which values ---

def x_ln_x(x):
    return x * log(x)


@functools.cache
def least(n):
    """The least A² of n values."""
    m = [mpf(2 * i - 1) / (2 * n) for i in range(1, n + 1)]
    return -n - 2 * sum(x_ln_x(u) + x_ln_x(1 - u) for u in m)


def cheb_nodes(lo, hi, m):
    return (lo + hi) / 2 + (hi - lo) / 2 * np.cos(np.pi * (np.arange(m) + .5) / m)


@functools.cache
def kinks(n):
    """[(a, joins)]: the least A² for every way to cut the sample into blocks, one block at one place, where `joins`
    values share the place of the one before."""
    ways = []
    for joined in range(1 << (n - 1)):
        a, first = mpf(-n), 1
        for last in range(1, n + 1):
            if last == n or not joined >> (last - 1) & 1:
                u = mpf(first + last - 1) / (2 * n)
                a -= 2 * (last - first + 1) * (x_ln_x(u) + x_ln_x(1 - u))
                first = last + 1
        ways.append((a, joined.bit_count()))
    ways.sort()
    return [k for i, k in enumerate(ways) if not i or k[0] - ways[i - 1][0] > 1e-9]


@functools.cache
def pieces(n):
    """The ends of the pieces of n ≤ 8. At a kink p gains a term like t^((n + joins)/2), t the distance to it; the weak
    ones just above an end stay inside a piece, where they move the series by 1e-13 at most."""
    v = []
    for a, joins in kinks(n):
        if joins <= 2 or a > v[-1] + .005:
            v.append(a)
    return v + [v[-1] + 1, v[-1] + 3, mpf(".6") * n + 6]


def pieces_nodes(lo, hi):
    return [lo + (hi - lo) * mpf(float(t))**2 for t in [*cheb_nodes(.03, 1, NODES["pieces"]), .06, .35, .63, .93]]


def least_ends(n):
    return [least(n) + mpf(str(o)) for o in OFFSETS]


def least_nodes(lo, hi):
    return [lo + (hi - lo) * mpf(float(t)) for t in [*cheb_nodes(0, 1, NODES["least"]), *BETWEEN]]


def far_pieces(n):
    """The pieces of A²/n in use as rows of n itself: from the last of `pieces` on, for n = 8 up to A² = 20."""
    top = float(pieces(n)[-1])
    return [s for s in range(len(B_EDGES) - 1) if B_EDGES[s + 1] * n > top and (n < 8 or B_EDGES[s] * n < 20)]


def near_points():
    grid = [(a, b, 420) for a in (18., 18.7, 20., 22., 25., 30., 37., 50., 75.)
            for b in (2.6, 2.3, 2., 1.7, 1.45, 1.2, .95, .72, .5, .32, .18, .08)]
    grid += [(a, b, 420) for a in (18.35, 19.3, 21., 23.5, 27.5, 33., 43., 60.)
             for b in (2.5, 2.15, 1.85, 1.57, 1.32, 1.07, .83, .6, .4, .25, .12, .055)]
    grid += [(a, b, 410) for a in (50., 85., 115., 160., 240.) for b in (2.45, 1.9, 1.4, 1., .7, .45, .28)]
    grid += [(a, b, 400) for a in (105., 140., 190., 280., 450.) for b in (2.55, 2.35, 2.1, 1.85, 1.6, 1.35, 1.2)]
    pts = {(round(a / b), a) for a, b, top in grid if a / b <= top}
    pts |= {(n, a) for n in (700, 1000) for a in (22., 30., 40., 55., 75., 100., 125.)}
    pts |= {(700, 150.), (700, 170.), (700, 220.)} | {(1000, a) for a in (220., 290., 380., 500., 700.)}
    pts |= {(0, a) for a in (18., 18.7, 20., 22., 25., 30., 37., 50., 75.)}
    pts |= {(47, 26.5), (150, 38.), (75, 75.), (210, 70.), (330, 120.)}
    pts |= {(n, a) for n in range(8, 30) for a in (20.4, 24.1, 29.) if a / n <= 2.62}
    pts |= {(n, a) for n in range(8, 34) for a in (19.8, 20., 22.5, 26.5, 31.) if a / n <= 2.6}
    return sorted(pts)


def random_points():
    rng, e = random.Random(5), 2.718281828
    pts = [(int(round(e**rng.uniform(1.9, 6.0))), e**rng.uniform(2.08, 6.55)) for _ in range(260)]
    # Below A²/n = 0.04 the terms of the tail contour overflow.
    return sorted((n, a) for n, a in pts if a / n > .04)


def main_nodes(s):
    lo, hi = EDGES[s:s + 2]
    return [float(a) for a in cheb_nodes(lo, hi, NODES["main"])]


def limit_nodes():
    """The last node, near A² = 8000, is left out: its p is below 80-bit floats."""
    return [float(1 / x) for x in cheb_nodes(0, 1 / 20, NODES["limit"])[:-1]]


def plan():
    """Every value as (set, role, n, a), in the order of the file."""
    out = []
    for n in range(2, 9):
        ends = pieces(n)
        for lo, hi in zip(ends, ends[1:]):
            for i, a in enumerate(pieces_nodes(lo, hi)):
                out.append(("pieces", "fit" if i < NODES["pieces"] else "check", n, a))
    for n in range(9, 16):
        ends = least_ends(n)
        for s, (lo, hi) in enumerate(zip(ends, ends[1:])):
            for i, a in enumerate(least_nodes(lo, hi)):
                out.append(("least", "fit" if i < NODES["least"] else "check", n, float(a) if s >= 13 else a))
    for n in [0, *MAIN_N]:
        bottom = least(n) if n else 0
        for s, (lo, hi) in enumerate(zip(EDGES, EDGES[1:])):
            pts = [(a, "check" if n in HELD["main"] else "fit") for a in main_nodes(s)]
            pts += [(lo + (hi - lo) * f, "check") for f in BETWEEN]
            out += [("main", role, n, a) for a, role in pts if a > bottom]   # p = 1 below it
    for n, a in near_points():
        fitted = a >= 20 and (not n or a / n <= 2.625) and n not in HELD["near"]
        out.append(("near", "fit" if fitted else "check", n, a))
    for n in [*FAR_N, 100]:
        for s, (lo, hi) in enumerate(zip(B_EDGES, B_EDGES[1:])):
            fitted = (n <= 8 and s in far_pieces(n)) or (n >= 8 and s >= 2 and n not in HELD["far"])
            if fitted or n > 8:
                out += [("far", "fit" if fitted else "check", n, float(b) * n) for b in cheb_nodes(lo, hi, NODES["far"])
                        if (fitted or float(b) * n <= A_MAX) and (n < 100 or s == 2)]
    out += [("limit", "fit", 0, a) for a in limit_nodes()]
    out += [("limit", "check", 0, a) for a in (20.7, 23., 28.5, 41., 66., 120., 230., 460., 699.)]
    out += [("random", "check", n, a) for n, a in random_points()]
    return out


def whole_lines():
    """The file without a last line that was cut off, as its number would be read as a shorter one."""
    s = CSV.read_text()
    return s[:s.rfind("\n") + 1]


class Values:
    """The rows of the file, found by set, n and `a` to 1e-13, as the last digit of a node may differ between hosts."""

    def __init__(self):
        self.rows = defaultdict(list)
        if CSV.exists():
            for line in whole_lines().splitlines()[1:]:
                kind, _, n, a, p = line.split(",")
                self.add(kind, int(n), a, p)

    def add(self, kind, n, a, p):
        bisect.insort(self.rows[kind, n], (float(a), a, p))

    def find(self, kind, n, a):
        rows, x = self.rows[kind, n], float(a)
        i = bisect.bisect_left(rows, (x * (1 - 1e-13),))
        return rows[i][1:] if i < len(rows) and rows[i][0] <= x * (1 + 1e-13) else None

    def scaled(self, kind, n, a, scale):
        """p·scale(a) in 80 bits."""
        if n and a <= least(n):
            return LD(1)   # only on the pieces of `main` that are not scaled
        a, p = self.find(kind, n, a)
        return to_ld(mpf(p) * scale(mpf(a)))


# --- computing them ---

HEAD = "set,role,n,a,p\n"


def build(quad=False):
    exe = ROOT / "target" / ("ad_reference_quad" if quad else "ad_reference")
    exe.parent.mkdir(exist_ok=True)
    flags = ["-O2", "-DQUAD"] if quad else ["-O3", "-march=native", "-ffast-math", "-fno-finite-math-only"]
    source = str(ROOT / "scripts" / "ad_reference.cpp")
    subprocess.run(["g++", *flags, "-o", str(exe), source, "-lquadmath", "-lm"], check=True)
    return str(exe)


def run(exe, args, env=None):
    env = {**os.environ, **{k: str(v) for k, v in (env or {}).items()}}
    out = subprocess.run([exe, *map(str, args)], capture_output=True, text=True, check=True, env=env).stdout
    return [line.split() for line in out.splitlines()]


def text(a):
    return repr(a) if isinstance(a, float) else nstr(a, 22)


def tail(exe, n, a, x=2.5, phi=.55, h=.035, more=0):
    """p from a contour of its own around the pole at s = −1. For `a` below the highest kink, near 0.386·n, the terms
    grow again far out. The program stops at the smallest one; its share of the largest, `floor`, must be small."""
    # At a large n the terms cancel, most at a small a/n, and `floor` stays small: p is off by 1e-11 at n = 1000,
    # a = 75, by 1e-8 at n = 1200, a = 300, and by its whole size at n = 1500.
    assert n <= 420 or (n <= 1000 and a / n > .2), (n, a)
    pan = 30 + int(.8 * n) + more
    if .6 * x < a < 1.5 * x:
        x = float(a) / 2   # x near a would lead the contour into the pole at s = 0
    _, p, _, floor = run(exe, ["H", n, x / float(a) / (1 - math.sin(phi)), phi, h, 9, pan, text(a)])[0]
    if float(floor) > 1e-18:   # the sum ended at a dip of the integrand
        assert phi > .3, (n, a, p, floor)
        return tail(exe, n, a, x, phi - .08, h, more)
    return p


def line(exe, n, points, h, cc, pan, pc, end, m=30):
    """p at every point from one line Re s = −cc, less the images of the trapezoid sum, where p is 1. M_n comes from m
    values on each piece of the line; a small n needs more, as its kinks add waves to M_n that die out slowly."""
    rows = run(exe, ["R", n, h, pan, m, *map(text, points)], {"CC": cc, "PC": pc, "YM": end})
    images = 1 / (exp(2 * pi * mpf(str(cc)) / mpf(str(h))) - 1)
    return [mpf(r[1]) - images for r in rows]


def ways(exe, n, a, x=2.2, phi=.6, h=.055, pan=24):
    """p of a small n from the ways to cut the sample."""
    _, p, _, floor = run(exe, ["B", n, x, phi, h, pan, text(a)])[0]
    assert float(floor) < 1e-16, (n, a, p, floor)
    return p


def on_line(kind, n, a):
    """Whether one line gives p for many `a` of this n at a time."""
    if kind == "near":
        return n > 420 and a / n <= .2
    return (kind == "main" and n) or (kind in ("pieces", "least") and n >= 8 and not isinstance(a, float))


def compute(exe, kind, n, points):
    """p at the points, all in one call of the program for the lines."""
    if on_line(kind, n, points[0]):
        if kind == "near":   # close to the pole at s = −1, for a larger `a`: p loses exp((1 − cc)·a)
            return line(exe, n, points, .0085, .95, 45 + int(.8 * n), .25, 3500)
        if kind != "main":
            return line(exe, n, points, .07, .5, 45, .4, 250000, 120 if n == 8 else 60)
        if points[0] > 8 and n >= 28:
            return line(exe, n, points, .022, .85, 45 + int(.8 * n), .25, 3500)
        return line(exe, n, points, .07, .5, 45 + int(.8 * n), .4 if n < 20 else .25, 3500)
    [a] = points
    return [ways(exe, n, a) if kind == "pieces" and a <= kinks(n)[-1][0] + .5 else tail(exe, n, a)]


def stored(p):
    p = mpf(p)
    assert 0 < p < 1 + mpf("1e-14"), nstr(p, 20)
    return nstr(min(p, mpf(1)), 22, strip_zeros=False)


def fill(workers):
    """Compute the missing values, write each as it comes, and put the file in order at the end."""
    points, have, jobs = plan(), Values(), defaultdict(list)
    for kind, role, n, a in points:
        if have.find(kind, n, a) is None:
            jobs[kind, n, (n < 28 or a > 8) if on_line(kind, n, a) else a].append((role, a))
    print(f"{len(points)} values, {sum(map(len, jobs.values()))} to compute", flush=True)
    if jobs:
        exe = build()
        CSV.write_text(CSV.exists() and whole_lines() or HEAD)
        failed = []
        with CSV.open("a") as f, ThreadPoolExecutor(workers) as pool:
            todo = {pool.submit(compute, exe, kind, n, [a for _, a in pts]): (kind, n, pts)
                    for (kind, n, _), pts in sorted(jobs.items(), key=lambda j: -j[0][1])}
            for i, done in enumerate(as_completed(todo), 1):
                kind, n, pts = todo[done]
                try:
                    for (role, a), p in zip(pts, done.result(), strict=True):
                        p = stored(p)
                        have.add(kind, n, text(a), p)
                        f.write(f"{kind},{role},{n},{text(a)},{p}\n")
                except Exception as e:   # keep the values of the other jobs
                    failed.append(f"{kind} n = {n}: {e!r}")
                    print("FAILED", failed[-1], flush=True)
                f.flush()
                print(f"{i} of {len(todo)}: {kind} n = {n}, {len(pts)} values", flush=True)
        if failed:
            raise SystemExit(f"{len(failed)} of {len(todo)} jobs failed:\n" + "\n".join(failed))
    rows = [(kind, role, str(n), *have.find(kind, n, a)) for kind, role, n, a in points]
    CSV.write_text(HEAD + "".join(",".join(r) + "\n" for r in rows))


# --- the fit ---

def to_ld(v):
    return LD(nstr(v, 22))


def coefficients(y):
    """The Chebyshev series through values at `cheb_nodes`."""
    m = len(y)
    t = (np.arange(m).astype(LD) + LD(.5)) * LD("3.14159265358979323846") / m
    c = np.cos(np.outer(np.arange(m).astype(LD), t)) * 2 / m
    c[0] /= 2
    return c @ y


def least_squares(m, y):
    """By Gram–Schmidt, run twice, in 80 bits, which LAPACK does not have."""
    q, k = m.copy(), m.shape[1]
    r = np.zeros((k, k), LD)
    for j in range(k):
        for _ in range(2):
            c = q[:, :j].T @ q[:, j]
            q[:, j] -= q[:, :j] @ c
            r[:j, j] += c
        r[j, j] = np.sqrt(q[:, j] @ q[:, j])
        q[:, j] /= r[j, j]
    b = q.T @ y
    x = np.zeros_like(b)
    for j in range(k - 1, -1, -1):
        x[j] = (b[j] - r[j, j + 1:] @ x[j + 1:]) / r[j, j]
    return x


def c_n(n):
    return 2 * exp(-mpf(n)) * mpf(n)**n / factorial(n)


def ray(b):
    """The limit of p·e^a/C_n as n → ∞ with a/n = b."""
    c = findroot(lambda c: c * coth(c / 2) - 2 - b, sqrt(6 * b) if b < 4 else b + 2)
    return 1 / (coth(c / 2) - c / 2 / sinh(c / 2)**2)


class Table:
    def __init__(self, values):
        self.hi, self.lo, self.row, self.seg = [], [], [], []
        self.small, self.block, self.near, self.far = [(0, 0)] * 28, [], None, []
        self.pieces, self.coef = [], []
        self.v = values
        self.least = [0.0] + [float(least(n)) for n in range(1, 28)]
        self.z = [(1 / hi if hi else 0.0, 1 / lo) for lo, hi, _ in Z_RANGES]
        for n in range(2, 28):
            first = len(self.seg)
            self.small_n(n)
            self.small[n] = (first, len(self.seg) - first)
        self.limit_law()
        for (lo, hi, degree), (z_lo, z_hi) in zip(Z_RANGES, self.z):
            self.main(lo, hi, degree, z_lo, z_hi)
        self.near_rows()
        self.far_rows()

    def add_row(self, c, step):
        c = c.astype(float)
        keep = np.nonzero(abs(c) >= step / 2)[0]
        length = int(keep[-1]) + 1 if len(keep) else 0
        big = np.nonzero(abs(c[:length]) * 2.0**-24 > step / 2)[0]
        wide = int(big[-1]) + 1 if len(big) else 0
        self.row.append((len(self.hi), len(self.lo), wide, length))
        self.hi += c[:wide].tolist()
        self.lo += c[wide:length].astype(np.float32).tolist()

    def add_block(self, rows, step):
        """(first row, number of rows), without the empty rows at the end."""
        first = len(self.row)
        for c in rows:
            self.add_row(c, step)
        while self.row[-1][3] == 0:
            self.row.pop()
        # The sizes of the arrays in `block` of src/htest/ad/known.rs, which would drop the rest: change them together.
        assert len(self.row) - first <= 16 and max(r[3] for r in self.row[first:]) <= 24, "a block is too large"
        return first, len(self.row) - first

    def add_seg(self, lo, hi, kind, y, step):
        self.seg.append((float(lo), float(hi), kind, len(self.row)))
        self.add_row(coefficients(np.array(y)), step)

    def small_n(self, n):
        plain, tailed = (lambda a: mpf(1)), (lambda a: exp(a) * sqrt(a))
        if n <= 8:
            ends = pieces(n)
            for lo, hi in zip(ends, ends[1:]):
                nodes = pieces_nodes(lo, hi)[:NODES["pieces"]]
                # The nodes stop short of the kink, at 0.03, and the series covers the whole piece. The step to 0 raises
                # an error 3000 times, so the nodes are taken as they are, not as the cosines they come from.
                x = np.array([to_ld(2 * sqrt((a - lo) / (hi - lo)) - 1) for a in nodes])
                y = np.array([self.v.scaled("pieces", n, a, exp) for a in nodes])
                c = least_squares(chebyshev.chebvander(x, len(x) - 1), y)
                self.seg.append((float(lo), float(hi), 2, len(self.row)))
                self.add_row(c, STEP["small"])
            for s in far_pieces(n):
                self.add_seg(*B_EDGES[s:s + 2], 3, self.far_values(n, s), STEP["small"])
        elif n <= 15:
            ends = least_ends(n)
            for lo, hi in zip(ends, ends[1:]):
                nodes = least_nodes(lo, hi)[:NODES["least"]]
                scale = tailed if lo > 1 else plain
                self.add_seg(lo, hi, int(lo > 1), [self.v.scaled("least", n, a, scale) for a in nodes], STEP["rest"])
        else:
            for s in range(len(EDGES) - 1):
                self.add_seg(*EDGES[s:s + 2], int(EDGES[s] >= 1.1), self.main_values(n, s), STEP["rest"])

    def main_values(self, n, s):
        scale = (lambda a: exp(a) * sqrt(a)) if EDGES[s] >= 1.1 else (lambda a: mpf(1))
        return np.array([self.v.scaled("main", n, a, scale) for a in main_nodes(s)])

    def far_values(self, n, s):
        nodes = [float(b) for b in cheb_nodes(*B_EDGES[s:s + 2], NODES["far"])]
        if not n:
            return np.array([to_ld(ray(mpf(b))) for b in nodes])
        c = c_n(n)
        return np.array([self.v.scaled("far", n, b * n, lambda a: exp(a) / c) for b in nodes])

    def limit_law(self):
        def cut(c):
            return c[:np.nonzero(abs(c) >= STEP["main"] / 2)[0].max() + 1].astype(float).tolist()

        for s, (lo, hi) in enumerate(zip(EDGES, EDGES[1:])):
            c = cut(coefficients(self.main_values(0, s)))
            self.pieces.append((hi, lo, lo >= 1.1, len(self.coef), len(c)))
            self.coef += c
        a = limit_nodes()
        y = [self.v.scaled("limit", 0, x, lambda a: exp(a) * sqrt(pi * a / 3)) for x in a] + [LD(1)]   # 1 at 1/a = 0
        u = np.array([to_ld(40 / mpf(x) - 1) for x in a] + [LD(-1)])
        c = least_squares(chebyshev.chebvander(u, len(a)), np.array(y))
        self.tail = cut(c)

    def main(self, lo, hi, degree, z_lo, z_hi):
        ns = [n for n in MAIN_N if lo <= n <= (hi or n) and n not in HELD["main"]]
        z = np.array([1 / LD(n) for n in ns])
        zl, zh = (1 / LD(hi) if hi else LD(0)), 1 / LD(lo)
        basis = chebyshev.chebvander((2 * z - zl - zh) / (zh - zl), degree) * z[:, None]
        step = 2.0**math.ceil(math.log2(STEP["main"] / z_hi))
        for s in range(len(EDGES) - 1):
            limit = self.main_values(0, s)
            c = np.stack([coefficients(self.main_values(n, s) - limit) for n in ns])
            self.block.append(self.add_block(least_squares(basis, c), step))

    def near_rows(self):
        used = [("near", n, a) for n, a in near_points()
                if a >= 20 and (not n or a / n <= 2.625) and n not in HELD["near"]]
        used += [("limit", 0, a) for a in limit_nodes()]
        pts = [(mpf(a) / n if n else mpf(0), 1 / mpf(a), self.v.scaled(kind, n, a, lambda a: exp(a) * sqrt(pi * a / 3)))
               for kind, n, a in used]
        for b in (1 - np.cos(np.pi * np.arange(24) / 23)) / 2 * 2.5:
            b = mpf(float(b))
            pts.append((b, mpf(0), to_ld(sqrt(2 * b / 3) * ray(b)) if b else LD(1)))
        u = chebyshev.chebvander(np.array([to_ld(2 * b / mpf(2.5) - 1) for b, _, _ in pts]), NEAR_B)
        v = chebyshev.chebvander(np.array([to_ld(40 * x - 1) for _, x, _ in pts]), NEAR_X)
        terms = [(i, j) for i in range(NEAR_B + 1) for j in range(NEAR_X + 1) if i / NEAR_B + j / NEAR_X <= 1]
        assert len(terms) <= .75 * len(pts)
        c = least_squares(np.stack([u[:, i] * v[:, j] for i, j in terms], 1), np.array([y for _, _, y in pts]))
        rows = [np.array([x for (p, _), x in zip(terms, c) if p == i]) for i in range(NEAR_B + 1)]
        self.near = self.add_block(rows, STEP["rest"])

    def far_rows(self):
        ns = [0] + [n for n in FAR_N if n >= 8 and n not in HELD["far"]]
        z = np.array([1 / LD(n) if n else LD(0) for n in ns])
        basis = chebyshev.chebvander(16 * z - 1, FAR_Z)
        for s in range(2, len(B_EDGES) - 1):
            c = np.stack([coefficients(self.far_values(n, s)) for n in ns])
            self.far.append((*B_EDGES[s:s + 2], *self.add_block(least_squares(basis, c), STEP["rest"])))

    # --- the reader, in f64 as in the crate ---

    def series(self, x, r):
        at, at32, wide, length = self.row[r]
        return clenshaw(x, self.hi[at:at + wide] + self.lo[at32:at32 + length - wide])

    def rows(self, x, z, block):
        return clenshaw(z, [self.series(x, r) for r in range(block[0], block[0] + block[1])])

    def limit_sf(self, a):
        """(p, the piece) of the limit law."""
        if a >= 20:
            return clenshaw(40 / a - 1, self.tail) * math.sqrt(3 / (math.pi * a)) * math.exp(-a), None
        if a <= EDGES[0]:
            return 1.0, None
        s = next(i for i, piece in enumerate(self.pieces) if a <= piece[0])
        hi, lo, tailed, at, length = self.pieces[s]
        p = clenshaw(unit(a, lo, hi), self.coef[at:at + length])
        return p * math.exp(-a) / math.sqrt(a) if tailed else p, s

    def sf(self, n, a):
        """(p, region)"""
        if n == 0:
            return self.limit_sf(a)[0], "limit law, A² < 20" if a < 20 else "limit law, A² ≥ 20"
        cn = float(c_n(n))
        if n < 28 and (a < 20 or n < 8):
            region = "n = 2 to 8" if n <= 8 else "n = 9 to 15" if n <= 15 else "n = 16 to 27"
            if a <= self.least[n]:
                return 1.0, region
            first, count = self.small[n]
            for lo, hi, kind, row in self.seg[first:first + count]:
                v = a / n if kind == 3 else a
                if v <= hi:
                    if kind == 2:
                        t = math.sqrt(max(v - lo, 0.0) / (hi - lo))
                        return self.series(2 * t - 1, row) * math.exp(-a), region
                    p = self.series(unit(v, lo, hi), row)
                    return p * (1, math.exp(-a) / math.sqrt(a), None, cn * math.exp(-a))[kind], region
            return cn * math.exp(-a), region
        if a < 20:
            p, s = self.limit_sf(a)
            if s is None:
                return p, "n ≥ 28, A² < 20"
            z = 1 / n
            k = next(k for k, (lo, _) in enumerate(self.z) if z >= lo)
            hi, lo, tailed, _, _ = self.pieces[s]
            c = self.rows(unit(a, lo, hi), unit(z, *self.z[k]), self.block[k * len(self.pieces) + s]) * z
            return p + (c * math.exp(-a) / math.sqrt(a) if tailed else c), "n ≥ 28, A² < 20"
        b = a / n
        if b <= 2.5:
            f = self.rows(40 / a - 1, .8 * b - 1, self.near)
            return f * math.sqrt(3 / (math.pi * a)) * math.exp(-a), "n ≥ 8, A² ≥ 20, A² ≤ 2.5·n"
        f = next((self.rows(unit(b, lo, hi), 16 / n - 1, (r, k)) for lo, hi, r, k in self.far if b <= hi), 1.0)
        return f * cn * math.exp(-a), "n ≥ 8, A² ≥ 20, A² > 2.5·n"


def unit(v, lo, hi):
    return ((v - lo) - (hi - v)) / (hi - lo)


def clenshaw(x, c):
    a = b = 0.0
    for v in reversed(c):
        a, b = 2 * x * a - b + v, a
    return a - x * b


def errors(table, values):
    """Print the largest relative error of the table by region, at the fitted values and at the check points."""
    fitted, seen = defaultdict(set), []
    for kind, role, n, a in plan():
        if a > A_MAX:
            continue
        a, p = values.find(kind, n, a)
        d = float(a)
        got, region = table.sf(n, d)
        seen.append((region, role, n, d, abs(float(mpf(got) / (mpf(p) * exp(mpf(a) - mpf(d))) - 1))))
        if role == "fit":
            fitted[region].add(n)
    print("largest relative error, and where (n, A²)")
    for region in sorted(fitted):
        for what, test in (("fitted values", lambda role, n: role == "fit"),
                           ("check points, n in the fit", lambda role, n: role == "check" and n in fitted[region]),
                           ("check points, n left out", lambda role, n: role == "check" and n not in fitted[region])):
            e = [(e, n, a) for r, role, n, a, e in seen if r == region and test(role, n)]
            if e:
                print(f"  {region:28} {what:28} {len(e):6}  {max(e)[0]:.1e}  ({max(e)[1]}, {max(e)[2]:.4g})")


# --- the files ---

def array(items, per_line):
    items = list(items)
    lines = (items[i:i + per_line] for i in range(0, len(items), per_line))
    return "\n".join("    " + " ".join(f"{x}," for x in line) for line in lines)


def tuples(rows):
    rust = lambda x: str(x).lower() if isinstance(x, bool) else repr(x)
    return "\n".join("    (" + ", ".join(map(rust, r)) + ")," for r in rows)


def f32(x):
    return str(np.float32(x))


GENERATED = """//! Generated by `scripts/gen_ad_table.py`, which documents the layout;
//! do not edit by hand.
"""


def rust_limit(t):
    assert len(t.coef) < 256
    return f"""//! P(A² ≥ a) of the Anderson–Darling test against a known distribution, in the
//! limit of a large sample, as Chebyshev series, read by `limit_sf` in
//! `limit.rs`.
{GENERATED}
/// A² < 20: upper and lower end in A², whether the series is of `p·e^a·√a` or
/// of p, start and length in `COEF`. The series are in A², mapped onto
/// `[−1, 1]`, lowest degree first. Below the first piece p = 1.
#[rustfmt::skip]
pub(super) static PIECES: [(f64, f64, bool, u8, u8); {len(t.pieces)}] = [
{tuples(t.pieces)}
];

/// The coefficients of `PIECES`.
#[rustfmt::skip]
pub(super) static COEF: [f64; {len(t.coef)}] = [
{array(map(repr, t.coef), 4)}
];

/// A² ≥ 20: `p·e^a·√(πa/3)` as a series in `40/a − 1`.
#[rustfmt::skip]
pub(super) static TAIL: [f64; {len(t.tail)}] = [
{array(map(repr, t.tail), 4)}
];
"""


def rust_table(t):
    assert max(len(t.hi), len(t.lo), len(t.row)) < 65536
    return f"""//! P(A²_n ≥ a) of the Anderson–Darling test against a known distribution, for a
//! sample of n values, as Chebyshev series, read by `ad_sf` in `known.rs`.
{GENERATED}
/// A Chebyshev series on a piece mapped onto `[−1, 1]`, lowest degree first:
/// start in `HI`, start in `LO`, number of coefficients in `HI`, number in
/// both. Those in `HI` come first.
#[rustfmt::skip]
pub(super) static ROW: [(u16, u16, u8, u8); {len(t.row)}] = [
{array((f"({a}, {b}, {c}, {d})" for a, b, c, d in t.row), 6)}
];

/// n < 28: the first piece in `SEG` and the number of pieces, by n.
#[rustfmt::skip]
pub(super) static SMALL: [(u16, u8); {len(t.small)}] = [
{array(map(repr, t.small), 8)}
];

/// A piece of one n: lower and upper end, kind, row. Kinds 0 to 2 are in a:
/// p (0), `p·e^a·√a` (1), and `p·e^a` in `2·√((a − lo)/(hi − lo)) − 1` (2).
/// Kind 3 is `p·e^a/C_n` in a/n, `C_n = 2·e^(−n)·n^n/n!`.
#[rustfmt::skip]
pub(super) static SEG: [(f64, f64, u8, u16); {len(t.seg)}] = [
{tuples(t.seg)}
];

/// The least value of A²_n, by n; 0 for n = 0.
#[rustfmt::skip]
pub(super) static LEAST: [f64; {len(t.least)}] = [
{array(map(repr, t.least), 4)}
];

/// n ≥ 28, A² < 20: the ranges of 1/n, lower and upper end.
#[rustfmt::skip]
pub(super) static Z: [(f64, f64); {len(t.z)}] = [
{tuples(t.z)}
];

/// n ≥ 28, A² < 20: first row and number of rows, for each range of `Z` and in
/// it each piece of the limit law. n times the difference of p to the limit law,
/// scaled as the limit law is on that piece; row i goes with the i-th Chebyshev
/// polynomial in 1/n.
#[rustfmt::skip]
pub(super) static BLOCK: [(u16, u8); {len(t.block)}] = [
{array(map(repr, t.block), 8)}
];

/// A² ≥ 20, A²/n ≤ 2.5: first row and number of rows of `p·e^a·√(πa/3)`, the
/// rows in `40/a − 1`, their polynomials in `0.8·a/n − 1`.
pub(super) static NEAR: (u16, u8) = {t.near!r};

/// A² ≥ 20, A²/n > 2.5: lower and upper end in a/n, first row and number of
/// rows of `p·e^a/C_n`, the rows in a/n, their polynomials in `16/n − 1`.
#[rustfmt::skip]
pub(super) static FAR: [(f64, f64, u16, u8); {len(t.far)}] = [
{tuples(t.far)}
];

/// The leading coefficients of the rows.
#[rustfmt::skip]
pub(super) static HI: [f64; {len(t.hi)}] = [
{array(map(repr, t.hi), 4)}
];

/// The other coefficients, too small for the rounding to matter.
#[rustfmt::skip]
pub(super) static LO: [f32; {len(t.lo)}] = [
{array(map(f32, t.lo), 8)}
];
"""


# --- checking the values ---

def n2(a):
    """P(A²_2 > a) by integration: 1 − 2·(the area of u1 < u2 with A² ≤ a)."""
    a = mpf(a)
    g = lambda u: log(u) + 3 * log(1 - u)   # A² ≤ a is g(u1) + g(1 − u2) ≥ −2(a + 2)
    bound, top = -2 * (a + 2), g(mpf(1) / 4)

    def root(level, lo, hi):
        below = g(lo) < level
        while abs(hi - lo) > mpf(10)**-29 * hi:
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if (g(mid) < level) == below else (lo, mid)
        return (lo + hi) / 2

    def length(u1):
        level = bound - g(u1)
        if level >= top:
            return mpf(0)
        lo, hi = 1 - root(level, mpf(1) / 4, 1 - mpf(10)**-60), 1 - root(level, mpf(10)**-60, mpf(1) / 4)
        return max(mpf(0), hi - max(lo, u1))

    ends = [root(bound - top, mpf(10)**-60, mpf(1) / 4), root(bound - top, mpf(1) / 4, 1 - mpf(10)**-60)]
    product = exp(bound / 4)   # where u2 = u1 lies on the edge
    if product < mpf(1) / 4:
        r = sqrt(1 - 4 * product)
        ends += [x for x in ((1 - r) / 2, (1 + r) / 2) if ends[0] < x < ends[1]]
    ends.sort()
    area = sum(quad(lambda t: length(lo + (hi - lo) * sin(t)**2) * (hi - lo) * sin(2 * t), [0, pi / 2])
               for lo, hi in zip(ends, ends[1:]))
    return 1 - 2 * area


def simulated(n, limits, samples=10**7, chunk=10**5):
    """The share of samples with A² at or above each limit."""
    rng, hits = np.random.default_rng(1), np.zeros(len(limits))
    weight = 2 * np.arange(1, n + 1) - 1
    for _ in range(samples // chunk):
        u = np.sort(rng.random((chunk, n)), axis=1)
        a = -n - (np.log(u) + np.log1p(-u[:, ::-1])) @ weight / n
        hits += [(a >= x).sum() for x in limits]
    return hits / samples


def again(exe, kind, n, a):
    """p in 128-bit floats on another contour than `compute`."""
    if kind in ("pieces", "least") and n <= 9 and a <= kinks(n)[-1][0] + .5:
        return ways(exe, n, a, 1.9, .5, .045, 30)
    if (kind == "least" and not isinstance(a, float)) or (kind == "main" and n and a < 8):
        return line(exe, n, [a], .05, .7, 60 + int(.8 * n), .45, 60000, 45)[0]
    return tail(exe, n, a, 3.2, .45, .028, 20)


def check_values(workers):
    values, by_set = Values(), defaultdict(list)
    for kind, _, n, a in plan():
        if n <= 60 and a <= A_MAX:   # a larger n takes hours in 128 bits
            by_set[kind].append((n, a))
    rng, picked = random.Random(1), []
    for kind, pts in by_set.items():
        deep = [q for q in pts if 465 < q[1] <= A_MAX] if kind in ("far", "random") else []
        some = rng.sample(deep, 4) if deep else []
        picked += [(kind, *q) for q in some + rng.sample(pts, 10 - len(some))]
    exe = build(quad=True)
    worst = defaultdict(float)
    with ThreadPoolExecutor(workers) as pool:
        todo = {pool.submit(again, exe, *q): q for q in picked}
        for done in as_completed(todo):
            kind, n, a = todo[done]
            a_text, p = values.find(kind, n, a)
            gap = abs(float(mpf(done.result()) / mpf(p) - 1))
            worst[kind] = max(worst[kind], gap)
            print(f"  {kind:7} n = {n:3}, A² = {float(a_text):9.4f}, p = {float(mpf(p)):.2e}: {gap:.1e}", flush=True)
    deep = sum(mpf(values.find(*q)[1]) < mpf("1e-200") for q in picked)
    print(f"{len(picked)} values again in 128-bit floats, {deep} with p < 1e-200, largest relative gap by set: "
          + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()), flush=True)
    pts = [values.find("pieces", 2, a) for kind, _, n, a in plan() if kind == "pieces" and n == 2][::12]
    gaps = [(abs(float(n2(a) / mpf(p) - 1)), float(a)) for a, p in pts]
    print(f"n = 2 by integration, {len(gaps)} values, largest relative gap {max(gaps)[0]:.1e} "
          f"at A² = {max(gaps)[1]:.4f}", flush=True)
    for n, kind in ((10, "least"), (40, "main")):
        rows = [(float(a), float(p)) for _, a, p in values.rows[kind, n]]
        near = [min(rows, key=lambda r: abs(math.log(r[1] / q))) for q in (.5, .05, .005)]
        for (a, p), share in zip(near, simulated(n, [a for a, _ in near])):
            print(f"n = {n}, A² = {a:.4f}: p = {p:.6f}, simulated {share:.6f}, "
                  f"{(share - p) / math.sqrt(p * (1 - p) / 1e7):+.1f} standard errors", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--values", action="store_true")
    ap.add_argument("--check-values", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    if args.values:
        fill(args.workers)
    elif args.check_values:
        check_values(args.workers)
    else:
        values = Values()
        table = Table(values)
        print(f"limit law: {len(table.coef)} + {len(table.tail)} f64; finite n: {len(table.hi)} f64, "
              f"{len(table.lo)} f32, {len(table.row)} rows, {len(table.seg)} pieces")
        errors(table, values)
        files = {OUT / "ad_limit_table.rs": rust_limit(table), OUT / "ad_table.rs": rust_table(table)}
        if args.check:
            same = all(f.exists() and f.read_text() == s for f, s in files.items())
            print("same as the files" if same else "DIFFERS from the files")
        else:
            OUT.mkdir(exist_ok=True)
            for f, s in files.items():
                f.write_text(s)
