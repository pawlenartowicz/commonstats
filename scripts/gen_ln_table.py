#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.4.1"]
# ///
"""Print the logarithm table LN_C of `bd0` in src/special/saddle.rs.

Usage: uv run scripts/gen_ln_table.py

Each line is ln c as hi + lo, hi the multiple of 2⁻²⁸ nearest to ln c and lo the rest rounded to f64. LN_C holds
the 32 numbers c in [45/64, 45/32) with 5 fraction bits: 45/64 … 63/64 by 1/64, then 32/32 … 44/32 by 1/32.
"""
from mpmath import floor, log, mp, mpf

mp.prec = 200
G = 2**28


def split(v):
    hi = floor(v * G + mpf(1) / 2) / G
    return f"({float(hi)!r}, {float(v - hi)!r})"


for c in [mpf(j) / 64 for j in range(45, 64)] + [mpf(j) / 32 for j in range(32, 45)]:
    print(f"    {split(log(c))},")
