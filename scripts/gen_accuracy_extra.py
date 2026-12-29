#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath"]
# ///
"""Write tests/fixtures/accuracy_extra.json: reference points, in the format of the other accuracy_*.json files,
for what the sampled set has no rows for: `logsumexp`, `logit`, `logistic`, the moments of the distributions, `loc_scale`
and the log-normal at `mu` != 0.
Each truth is the closed form evaluated in mpmath at 400 digits (`loc_scale` and the log-normal at 60), written to 20 significant digits
(about 1 ulp of f64 or better). `k` = Σ|θ·∂f/∂θ| over the real-valued inputs (integer parameters are exact), the
condition scale the pass rule uses. Inputs are seeded and fixed.

    uv run scripts/gen_accuracy_extra.py
"""
import json
import math
import random
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from statistics import NormalDist

import mpmath as mp

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "accuracy_extra.json"
F64_MAX = Fraction(1.7976931348623157e308)
mp.mp.dps = 400


def digits20(v):
    """mpf v to 20 significant digits, or inf/-inf beyond the f64 range."""
    sign, man, exp, _ = v._mpf_
    T = (-1) ** sign * Fraction(int(man)) * Fraction(2) ** int(exp) if v != 0 else Fraction(0)
    if abs(T) > F64_MAX:
        return "inf" if T > 0 else "-inf"
    if T == 0:
        return "0.0"
    with localcontext() as c:
        c.prec = 20
        return f"{Decimal(T.numerator) / Decimal(T.denominator):.19e}"


def cond(f, xs, real):
    """Σ|x_i ∂f/∂x_i| over the real-valued inputs, as d/du f(x_i·e^u) at u = 0."""
    k = mp.mpf(0)
    for i in range(len(xs)):
        if real[i] and xs[i] != 0:
            k += abs(mp.diff(lambda u: f(*[x * mp.exp(u) if j == i else x for j, x in enumerate(xs)]), 0))
    return k


def arg(v):
    return str(v) if isinstance(v, int) else repr(float(v))


# Moment closed forms in the crate's parameterisation; None where the moment is undefined.
def _t(nu, m):
    lim = {"mean": 1, "variance": 2, "sd": 2, "skewness": 3, "kurtosis_excess": 4}[m]
    if nu <= lim:
        return None
    return {"mean": 0, "variance": nu / (nu - 2), "sd": mp.sqrt(nu / (nu - 2)), "skewness": 0,
            "kurtosis_excess": 6 / (nu - 4)}[m]


def _f(d1, d2, m):
    if m == "mean":
        return d2 / (d2 - 2) if d2 > 2 else None
    if d2 <= 4:
        return None
    v = 2 * d2**2 * (d1 + d2 - 2) / (d1 * (d2 - 2)**2 * (d2 - 4))
    return v if m == "variance" else mp.sqrt(v)


def _weibull(k, lam, m):
    g1, g2 = mp.gamma(1 + 1 / k), mp.gamma(1 + 2 / k)
    v = lam**2 * (g2 - g1**2)
    return {"mean": lam * g1, "variance": v, "sd": mp.sqrt(v)}[m]


def _lognormal(mu, s, m):
    v = mp.expm1(s**2) * mp.exp(2 * mu + s**2)
    return {"mean": mp.exp(mu + s**2 / 2), "variance": v, "sd": mp.sqrt(v)}[m]


def _mvsk(mean, var, skew=None, kurt=None, ent=None):
    return {"mean": mean, "variance": var, "sd": mp.sqrt(var), "skewness": skew, "kurtosis_excess": kurt,
            "entropy": ent}


MVSK = ["mean", "variance", "sd", "skewness", "kurtosis_excess"]
MV = ["mean", "variance", "sd"]
TYPES = {   # name: (moments provided, closed form, parameter is real, seeded parameter draw)
    "normal": (MVSK + ["entropy"], lambda mu, s, m: _mvsk(mu, s**2, 0, 0, mp.log(2 * mp.pi * mp.e * s**2) / 2)[m],
               (True, True), lambda r: [r.uniform(-1e3, 1e3), 10 ** r.uniform(-3, 3)]),
    "studentt": (MVSK, _t, (True,), lambda r: [10 ** r.uniform(-0.3, 4)]),
    "chisquared": (MVSK, lambda k, m: _mvsk(k, 2 * k, mp.sqrt(8 / k), 12 / k)[m], (True,),
                   lambda r: [10 ** r.uniform(-2, 6)]),
    "fisherf": (MV, _f, (True, True), lambda r: [10 ** r.uniform(-0.3, 6), 10 ** r.uniform(-0.3, 6)]),
    "uniform": (MVSK + ["entropy"], lambda a, b, m: _mvsk((a + b) / 2, (b - a)**2 / 12, 0, mp.mpf(-6) / 5,
                                                          mp.log(b - a))[m],
                (True, True), lambda r: sorted([r.uniform(-1e3, 1e3), r.uniform(-1e3, 1e3)])),
    "exponential": (MVSK + ["entropy"], lambda lam, m: _mvsk(1 / lam, lam**-2, 2, 6, 1 - mp.log(lam))[m], (True,),
                    lambda r: [10 ** r.uniform(-6, 6)]),
    "cauchy": (["entropy"], lambda x0, g, m: mp.log(4 * mp.pi * g), (True, True),
               lambda r: [r.uniform(-1e3, 1e3), 10 ** r.uniform(-3, 3)]),
    "weibull": (MV, _weibull, (True, True), lambda r: [10 ** r.uniform(-1, 1.7), 10 ** r.uniform(-3, 3)]),
    "lognormal": (MV, _lognormal, (True, True), lambda r: [r.uniform(-10, 10), 10 ** r.uniform(-2, 0.7)]),
    "gamma": (MVSK, lambda a, b, m: _mvsk(a / b, a / b**2, 2 / mp.sqrt(a), 6 / a)[m], (True, True),
              lambda r: [10 ** r.uniform(-3, 6), 10 ** r.uniform(-3, 3)]),
    "beta": (MV, lambda a, b, m: _mvsk(a / (a + b), a * b / ((a + b)**2 * (a + b + 1)))[m], (True, True),
             lambda r: [10 ** r.uniform(-3, 6), 10 ** r.uniform(-3, 6)]),
    "inversegaussian": (MVSK, lambda mu, lam, m: _mvsk(mu, mu**3 / lam, 3 * mp.sqrt(mu / lam), 15 * mu / lam)[m],
                        (True, True), lambda r: [10 ** r.uniform(-3, 3), 10 ** r.uniform(-3, 3)]),
    "bernoulli": (["mean", "variance"], lambda p, m: _mvsk(p, p * (1 - p))[m], (True,), lambda r: [r.random()]),
    "binomial": (["mean", "variance"], lambda n, p, m: _mvsk(n * p, n * p * (1 - p))[m], (False, True),
                 lambda r: [int(10 ** r.uniform(0, 9)), r.random()]),
    "poisson": (["mean", "variance", "skewness", "kurtosis_excess"],
                lambda lam, m: _mvsk(lam, lam, 1 / mp.sqrt(lam), 1 / lam)[m], (True,),
                lambda r: [10 ** r.uniform(-3, 9)]),
    "geometric": (MV, lambda p, m: _mvsk(1 / p, (1 - p) / p**2)[m], (True,), lambda r: [10 ** r.uniform(-9, 0)]),
    "negbinomial": (MV, lambda rr, p, m: _mvsk(rr * (1 - p) / p, rr * (1 - p) / p**2)[m], (True, True),
                    lambda r: [10 ** r.uniform(-3, 6), r.uniform(0.001, 0.999)]),
    "hypergeometric": (["mean", "variance"],
                       lambda N, K, n, m: _mvsk(mp.mpf(n) * K / N,
                                                mp.mpf(n) * K / N * (N - K) / N * (N - n) / (N - 1) if N > 1 else 0)[m],
                       (False, False, False),
                       lambda r: (lambda N: (lambda K: [N, K, r.randint(0, N)])(r.randint(0, N)))(
                           int(10 ** r.uniform(0, 9)))),
}
# Parameters where a textbook formula leaves the f64 range on the way, in the crate's names.
EDGES = [("normal", [0.0, 1e200]), ("normal", [0.0, 1e-170]), ("chisquared", [1.5e308]), ("chisquared", [2.3e-308]),
         ("fisherf", [5.0, 1e110]), ("fisherf", [1e100, 1e100]), ("fisherf", [1e-300, 1e10]),
         ("fisherf", [1e-305, 4.000000000000001]), ("uniform", [-1e308, 1.5e308]), ("uniform", [0.0, 1e-200]),
         ("exponential", [1e200]), ("exponential", [1e-200]), ("cauchy", [0.0, 1e308]), ("cauchy", [0.0, 0.08]),
         ("weibull", [0.005, 1e-300]), ("weibull", [0.008, 1e-200]), ("weibull", [0.02, 1e-158]),
         ("weibull", [30.0, 1e-170]), ("weibull", [1.5, 1e200]), ("lognormal", [-670.0, 24.5]),
         ("lognormal", [0.0, 1e-170]), ("lognormal", [600.0, 1.0]), ("lognormal", [-700.0, 30.0]),
         ("gamma", [1e200, 1e160]), ("gamma", [1e-100, 1e-165]), ("gamma", [1e10, 1e200]),
         ("beta", [1e308, 1.2e308]), ("beta", [1e-200, 1e200]), ("inversegaussian", [1e120, 1e120]),
         ("inversegaussian", [1e-120, 1e-100]), ("inversegaussian", [1e200, 1e300]),
         ("inversegaussian", [1e-160, 1e200]), ("inversegaussian", [1e308, 1e10]), ("geometric", [8e-155]),
         ("geometric", [1e-200]), ("negbinomial", [1e-320, 1.1102230246251565e-16]), ("negbinomial", [1e-200, 1e-200]),
         ("negbinomial", [1e300, 1e-10]), ("negbinomial", [1e-300, 0.9999999999999999]),
         ("negbinomial", [1e-300, 2.2250738585072014e-308])]
DRAWS = 20


def _t_tail(nu, z):
    p = mp.betainc(nu / 2, mp.mpf(1) / 2, 0, nu / (nu + z**2), regularized=True) / 2
    return (p, 1 - p) if z < 0 else (1 - p, p)


# name: (`(cdf, sf)` and log density of the wrapped type at z, seeded draw of its parameters, seeded draw of z)
RESCALED = {
    "studentt_ls": (_t_tail,
                    lambda nu, z: mp.loggamma((nu + 1) / 2) - mp.loggamma(nu / 2) - mp.log(nu * mp.pi) / 2
                    - (nu + 1) / 2 * mp.log1p(z**2 / nu),
                    lambda r: [10 ** r.uniform(-0.3, 3)], lambda r, a: r.choice([-1, 1]) * 10 ** r.uniform(-2, 1.5)),
    "weibull_ls": (lambda k, lam, z: (-mp.expm1(-(z / lam)**k), mp.exp(-(z / lam)**k)),
                   lambda k, lam, z: mp.log(k / lam) + (k - 1) * mp.log(z / lam) - (z / lam)**k,
                   lambda r: [10 ** r.uniform(-0.3, 1), 10 ** r.uniform(-2, 2)],
                   lambda r, a: a[1] * (10 ** r.uniform(-3, 2)) ** (1 / a[0])),
    "gamma_ls": (lambda a, b, z: (mp.gammainc(a, 0, b * z, regularized=True),
                                  mp.gammainc(a, b * z, mp.inf, regularized=True)),
                 lambda a, b, z: a * mp.log(b) + (a - 1) * mp.log(z) - b * z - mp.loggamma(a),
                 lambda r: [10 ** r.uniform(-0.3, 3), 10 ** r.uniform(-2, 2)],
                 lambda r, a: a[0] / a[1] * 10 ** (r.uniform(-1, 1) / (1 + a[0] ** 0.5 / 4))),
    "beta_ls": (lambda a, b, z: (mp.betainc(a, b, 0, z, regularized=True),
                                 mp.betainc(b, a, 0, 1 - z, regularized=True)),
                lambda a, b, z: (a - 1) * mp.log(z) + (b - 1) * mp.log1p(-z) - mp.log(mp.beta(a, b)),
                lambda r: [10 ** r.uniform(-0.3, 1.5), 10 ** r.uniform(-0.3, 1.5)],
                lambda r, a: 0.9 * 10 ** r.uniform(-3, 0)),
}


def rescaled():
    """`D.loc_scale(loc, scale)` as `<type>_ls`, parameters those of D, then loc and scale."""
    r = random.Random(20261229)
    out = []
    for ty, (tails, log_pdf, shapes, draw_z) in RESCALED.items():
        forms = {
            "cdf": lambda *v: tails(*v[:-3], (v[-1] - v[-3]) / v[-2])[0],
            "sf": lambda *v: tails(*v[:-3], (v[-1] - v[-3]) / v[-2])[1],
            "log_density": lambda *v: log_pdf(*v[:-3], (v[-1] - v[-3]) / v[-2]) - mp.log(v[-2]),
        }
        ln = lambda p, q: mp.log(p) if p < 0.5 else mp.log1p(-q)
        forms["ln_cdf"] = lambda *v: ln(forms["cdf"](*v), forms["sf"](*v))
        forms["ln_sf"] = lambda *v: ln(forms["sf"](*v), forms["cdf"](*v))
        forms["pdf"] = lambda *v: mp.exp(forms["log_density"](*v))
        for i in range(2 * DRAWS):
            a = shapes(r)
            loc, scale = r.uniform(-1e3, 1e3), 10 ** r.uniform(-3, 3)
            z = draw_z(r, a)
            # Every other Beta point is 1e-8 to 0.1 of the scale below the upper end, where the density is not checked.
            near_end = ty == "beta_ls" and i % 2 == 1
            if near_end:
                z = 1 - 10 ** r.uniform(-8, -1)
            x = loc + scale * z
            xs = [mp.mpf(v) for v in [*a, loc, scale, x]]
            for m in ["cdf", "sf", "ln_cdf", "ln_sf"] + ([] if near_end else ["pdf", "log_density"]):
                with mp.workdps(60):
                    v = forms[m](*xs)
                    k = cond(forms[m], xs, [True] * len(xs))
                cap = m.startswith("l") and abs(v) > 1 and v > -708
                out.append({"fn": f"{ty}.{m}", "params": [arg(v_) for v_ in [*a, loc, scale]], "x": arg(x),
                            "truth": digits20(v), "k": repr(float(k)), "cap": bool(cap), "regime": "loc_scale"})
    return out


def _norm_quantile(p):
    if p > 0.5:
        return -_norm_quantile(1 - p)
    return mp.findroot(lambda z: mp.log(mp.ncdf(z) / p), NormalDist().inv_cdf(float(p)))


def _ln_ncdf(z):
    return mp.log(mp.ncdf(z)) if z < 0 else mp.log1p(-mp.ncdf(-z))


LOGNORMAL = {   # name: closed form in (mu, sigma, x), or (mu, sigma, tail mass) for the last two
    "cdf": lambda mu, s, x: mp.ncdf((mp.log(x) - mu) / s),
    "sf": lambda mu, s, x: mp.ncdf((mu - mp.log(x)) / s),
    "ln_cdf": lambda mu, s, x: _ln_ncdf((mp.log(x) - mu) / s),
    "ln_sf": lambda mu, s, x: _ln_ncdf((mu - mp.log(x)) / s),
    "log_density": lambda mu, s, x: -((mp.log(x) - mu) / s)**2 / 2 - mp.log(x * s) - mp.log(2 * mp.pi) / 2,
    "pdf": lambda mu, s, x: mp.npdf((mp.log(x) - mu) / s) / (x * s),
    "quantile": lambda mu, s, p: mp.exp(mu + s * _norm_quantile(p)),
    "isf": lambda mu, s, q: mp.exp(mu - s * _norm_quantile(q)),
}


def lognormal_shifted():
    """The log-normal at 1 <= |mu| <= 690, where ln x and mu cancel: sigma 1e-5 to 10, every sixth point 1e-16 to 1e-5.
    Half of the points are within 4 sigma of mu, a quarter in each tail."""
    r = random.Random(20261228)
    out = []
    for i in range(48):
        mu = (-1) ** i * 10 ** r.uniform(0, 2.839)
        sigma = 10 ** (r.uniform(-16, -5) if i % 6 == 5 else r.uniform(-5, 1))
        z = r.uniform(-4, 4) if i % 4 < 2 else (-1) ** (i // 4) * r.uniform(4, 36)
        while abs(mu + sigma * z) > 700:
            z /= 2
        x, p = math.exp(mu + sigma * z), math.erfc(abs(z) / math.sqrt(2)) / 2
        for m, form in LOGNORMAL.items():
            a = p if m in ("quantile", "isf") else x
            xs = [mp.mpf(v) for v in (mu, sigma, a)]
            with mp.workdps(60):
                v = form(*xs)
                k = cond(form, xs, [True] * 3)
            cap = m.startswith("l") and abs(v) > 1 and v > -708
            out.append({"fn": f"lognormal.{m}", "params": [arg(mu), arg(sigma)], "x": arg(a), "truth": digits20(v),
                        "k": repr(float(k)), "cap": bool(cap), "regime": "shifted"})
    return out


def moments():
    r = random.Random(20261222)
    cases = [(ty, draw(r)) for ty, (_, _, _, draw) in TYPES.items() for _ in range(DRAWS)] + EDGES
    out = []
    for ty, a in cases:
        provided, form, real, _ = TYPES[ty]
        xs = [mp.mpf(v) for v in a]
        for m in provided:
            v = form(*xs, m)
            if v is None:
                continue
            v = mp.mpf(v)
            k = cond(lambda *ys: form(*ys, m), xs, real)
            out.append({"fn": f"{ty}.{m}", "params": [arg(v_) for v_ in a], "x": "0", "truth": digits20(v),
                        "k": repr(float(k)), "cap": False, "regime": "moments"})
    return out


def logsumexp():
    r = random.Random(20261223)
    cases = [[1.0, 2.0, 3.0], [1000.0, 1000.0, 1000.0], [-1.0, 0.0, 1.0], [-5.0, -4.0, -3.0], [1.0, 100.0, 50.0],
             [-745.0, -746.0], [709.0, 709.5], [0.0], [1e300, -1e300], [1e-300, -1e-300, 0.0]]
    for _ in range(100):
        n, s = r.randint(1, 50), 10 ** r.uniform(-3, 3)
        cases.append([r.gauss(0, s) for _ in range(n)])
    out = []
    for xs in cases:
        xm = [mp.mpf(v) for v in xs]
        v = mp.log(mp.fsum(mp.exp(x) for x in xm))
        # ∂f/∂x_i = softmax_i, so Σ|x_i ∂f/∂x_i| = Σ|x_i|·w_i
        k = mp.fsum(abs(x) * mp.exp(x - v) for x in xm)
        out.append({"fn": "logsumexp", "params": [repr(float(x)) for x in xs], "x": str(len(xs)), "truth": digits20(v),
                    "k": repr(float(k)), "cap": False, "regime": "logsumexp"})
    return out


def log_odds():
    r = random.Random(20261226)
    logit = [r.uniform(0.45, 0.55) for _ in range(50)]
    logit += [r.uniform(0.01, 0.99) for _ in range(50)]
    logit += [10 ** r.uniform(-307, -2) for _ in range(50)]
    logit += [1 - 10 ** r.uniform(-15.9, -2) for _ in range(50)]
    logistic = [r.uniform(-708, 40) for _ in range(100)] + [r.uniform(-745, -708.4) for _ in range(50)]
    out = []
    for fn, xs in [("logit", logit), ("logistic", logistic)]:
        for x in xs:
            t = mp.mpf(x)
            if fn == "logit":
                v, k = mp.log(t / (1 - t)), 1 / (1 - t)
            else:
                v = 1 / (1 + mp.exp(-t))
                k = abs(t) * v * (1 - v)
            out.append({"fn": fn, "params": [], "x": repr(x), "truth": digits20(v), "k": repr(float(k)),
                        "cap": False, "regime": "log_odds"})
    return out


def main():
    pts = logsumexp() + moments()
    pts += log_odds()
    pts += rescaled()
    pts += lognormal_shifted()
    OUT.write_text("[\n" + ",\n".join(json.dumps(p) for p in pts) + "\n]\n")
    print(f"{OUT.name}: {len(pts)} entries")


if __name__ == "__main__":
    main()
