#!/usr/bin/env python3
"""Generate CommonStats oracle fixtures. Run on a dev machine:

    python scripts/gen_oracle.py [area ...]        # default: all areas

Areas: special htest dist density transform descriptives dist_extreme htest_fits htest_perm htest_rank multi linalg
linalg_scales htest_ols htest_ols_weird htest_ols_large htest_cor_near htest_logistic htest_logistic_skewed
htest_rankcor htest_signedrank htest_ad.
mpmath/scipy/numpy/statsmodels/Rscript are *generation-time* tools only — never crate or CI dependencies (CI runs only
`cargo test` against the committed fixtures).

Two validation axes:
  Layer 1 — Truth: mpmath at high precision is the `expected` value.
  Layer 2 — Cross-validation (one-shot, at generation): scipy AND R recompute
            each quantity; `mpmath ≈ scipy ≈ R` is asserted (`rel 1e-9`) and
            their values + achieved precision are stamped into the fixture as
            permanent provenance (`xcheck`). Disagreement fails generation loudly
            — it means the *definition* (ddof, sidedness, parameterization) is
            wrong, not the precision.

The values of the distributions and special functions themselves are checked by
`tests/accuracy.rs`; `special` here covers only logsumexp, and `dist` /
`dist_extreme` only the moments. `dist_extreme` is mpmath only.
"""
import itertools, json, os, math, re, sys, subprocess, tempfile, warnings
from bisect import bisect_left, bisect_right
from fractions import Fraction
import numpy as np
from scipy import special as sp
from scipy import stats as st
import mpmath as mp

mp.mp.dps = 60  # 60 decimal digits — Layer-1 truth precision

OUT = os.path.join(os.path.dirname(__file__), "..", "tests", "fixtures")
os.makedirs(OUT, exist_ok=True)
RSCRIPT = os.path.join(os.path.dirname(__file__), "gen_oracle.R")


# ===========================================================================
# Three-source machinery (mpmath truth + scipy + R cross-check + gate)
# ===========================================================================
CONV_REL = 1e-9    # Layer-2 convention tolerance — trips on order-1 definition bugs
CONV_ABS = 1e-12   # abs floor so near-zero truths don't blow up the rel check

# --- mpmath truth helpers ---

def mp_invbetareg(a, b, p):
    """Inverse regularized incomplete beta by bisection (I_x is ↑ in x on (0,1));
    mpmath has no direct inverse, so root-find the defining equation at 60 dps."""
    lo, hi = mp.mpf(0), mp.mpf(1)
    for _ in range(200):  # 2⁻²⁰⁰ ≫ 60-dps target
        mid = (lo + hi) / 2
        if mp.betainc(a, b, 0, mid, regularized=True) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _f64(mpval):
    """mpf → f64, or None if non-finite (matches the harness null-skip convention)."""
    try:
        v = float(mpval)
    except (ValueError, OverflowError):
        return None
    return v if math.isfinite(v) else None


def _rel_err(approx, truth_mpf):
    """Achieved precision of `approx` vs the high-precision truth. abs error when
    truth≈0 (rel is meaningless there)."""
    if approx is None or not math.isfinite(approx):
        return None
    a = mp.mpf(approx)
    if truth_mpf == 0:
        return float(abs(a))
    return float(abs(a - truth_mpf) / abs(truth_mpf))


class Quantity:
    """One logical quantity declared with its three matched callables (the
    identity map)."""
    def __init__(self, name, args_list, mp_fn, sp_fn, r_func, r_argmap=None):
        self.name, self.args_list = name, args_list
        self.mp_fn, self.sp_fn = mp_fn, sp_fn
        # r_func=None → R cannot compute this quantity ("R: n/a"); it
        # cross-checks on mpmath+scipy only. r_argmap maps row args → the R call's
        # args when they differ (e.g. a dist row carries only [x] but R d/p/q needs
        # [x, *params]); default identity.
        self.r_func = r_func
        self.r_argmap = r_argmap or (lambda a: a)


def _run_r(jobs):
    """One batched Rscript invocation: manifest of {func,args} → list of values
    (None where R errored / non-finite). Order-aligned with `jobs`."""
    with tempfile.TemporaryDirectory() as d:
        man, out = os.path.join(d, "manifest.json"), os.path.join(d, "out.json")
        with open(man, "w") as f:
            json.dump(jobs, f)
        subprocess.run(["Rscript", RSCRIPT, man, out], check=True)
        with open(out) as f:
            return json.load(f)


def generate_three_source(quantities):
    """Compute mpmath truth + scipy + R for every quantity, run the cross-val gate
    on every row, and write fixtures with the xcheck provenance stamp. Exits
    non-zero (no fixtures written) if any row's definitions disagree."""
    # Pass 1: truth + scipy per row; accumulate one flat R manifest.
    built = []          # per quantity: list of row dicts (pre-R)
    r_jobs, r_index = [], []   # flat manifest + back-pointers (qi, ri)
    for qi, q in enumerate(quantities):
        rows = []
        for args in q.args_list:
            args = [float(a) for a in args]
            try:
                truth_mpf = q.mp_fn(*args)
            except Exception:
                truth_mpf = None
            expected = _f64(truth_mpf) if truth_mpf is not None else None
            try:
                sval = float(q.sp_fn(*args))
                if not math.isfinite(sval):
                    sval = None
            except Exception:
                sval = None
            rows.append({"args": args,
                         "truth_mpf": truth_mpf, "expected": expected, "scipy": sval, "r": None})
            if q.r_func is not None:
                r_index.append((qi, len(rows) - 1))
                r_jobs.append({"func": q.r_func, "args": q.r_argmap(args)})
        built.append(rows)

    r_vals = _run_r(r_jobs) if r_jobs else []
    for (qi, ri), rv in zip(r_index, r_vals):
        built[qi][ri]["r"] = rv

    # Pass 2: cross-validation gate (R skipped where R is n/a).
    failures = []
    for q, rows in zip(quantities, built):
        sources = ("scipy", "r") if q.r_func is not None else ("scipy",)
        for row in rows:
            if row["truth_mpf"] is None:
                continue
            t = row["truth_mpf"]
            floor = max(CONV_ABS, CONV_REL * abs(float(t)) if math.isfinite(float(t)) else CONV_ABS)
            for src in sources:
                v = row[src]
                if v is None:
                    failures.append((q.name, row["args"], src, "missing", float(t)))
                    continue
                if abs(mp.mpf(v) - t) > floor:
                    failures.append((q.name, row["args"], src, v, float(t)))
    if failures:
        print("\n*** CROSS-VALIDATION GATE FAILED — convention mismatch, no fixtures written ***")
        for name, args, src, got, truth in failures:
            print(f"  {name}{args}: {src}={got} vs mpmath={truth!r}")
        sys.exit(1)

    # Pass 3: write fixtures with the one-shot provenance stamp.
    for q, rows in zip(quantities, built):
        recs = []
        for row in rows:
            t = row["truth_mpf"]
            rec = {"args": row["args"], "expected": row["expected"],
                   "xcheck": {
                       "scipy": {"val": row["scipy"], "rel": _rel_err(row["scipy"], t) if t is not None else None},
                       "r":     {"val": row["r"],     "rel": _rel_err(row["r"], t) if t is not None else None}}}
            recs.append(rec)
        with open(os.path.join(OUT, f"{q.name}.json"), "w") as f:
            json.dump(recs, f, indent=0)
        print(f"wrote {q.name}.json ({len(recs)} rows)")


# ===========================================================================
# Area: special functions — three-source path
# ===========================================================================
def gen_special():
    # logsumexp: each row is a 3-element input vector; R uses the stable form
    # m + log(sum(exp(x - m))). Cases cover ordinary magnitudes, large values
    # (overflow in a naive sum), mixed signs, all-negative, and large spread.
    lse_cases = [
        (1.0, 2.0, 3.0),           # ordinary positive — all three sources agree
        (1000.0, 1000.0, 1000.0),  # naively exp() overflows; stable: 1000 + ln 3
        (-1.0, 0.0, 1.0),          # symmetric around 0
        (-5.0, -4.0, -3.0),        # all negative
        (1.0, 100.0, 50.0),        # large spread; dominated by the max term
    ]
    def mp_lse(*xs_):  return mp.log(sum(mp.exp(mp.mpf(x)) for x in xs_))
    def sp_lse(*xs_):  return float(sp.logsumexp(list(xs_)))

    generate_three_source([Quantity("logsumexp", lse_cases, mp_lse, sp_lse, "logsumexp")])


# ===========================================================================
# Area: hypothesis tests — three-source path (mpmath truth + scipy + R)
# ===========================================================================
def _gate(area, rows):
    """rows: (*label, truth_mpf, {src: value}). Asserts each present source matches
    mpmath truth within CONV_REL (abs floor CONV_ABS); None = n/a, skipped. Exits 1
    before any fixture is written."""
    failures = []
    for *label, truth, srcs in rows:
        if truth is None:
            continue
        ft = float(truth)
        floor = max(CONV_ABS, CONV_REL * abs(ft) if math.isfinite(ft) else CONV_ABS)
        failures += [(label, src, v, ft) for src, v in srcs.items()
                     if v is not None and abs(mp.mpf(v) - truth) > floor]
    if failures:
        print(f"\n*** {area} CROSS-VALIDATION GATE FAILED — no fixtures written ***")
        for label, src, got, ft in failures:
            print(f"  {label}: {src}={got} vs mpmath={ft!r}")
        sys.exit(1)


def _xc(truth_mpf, scipy_val, r_val):
    """One-shot provenance stamp: each cross-source value + its rel error vs truth."""
    return {"scipy": {"val": scipy_val, "rel": _rel_err(scipy_val, truth_mpf)},
            "r":     {"val": r_val,     "rel": _rel_err(r_val, truth_mpf)}}


# ---- htest mpmath-truth helpers: statistic by high-precision algebra, p via the incomplete beta and gamma ----
def _h_mean(xs): return mp.fsum([mp.mpf(x) for x in xs]) / len(xs)
def _h_var1(xs):                                    # sample variance, ddof=1
    m = _h_mean(xs)
    return mp.fsum([(mp.mpf(x) - m) ** 2 for x in xs]) / (len(xs) - 1)
def _h_t_p(t, df):                                  # two-sided t p = I_{df/(df+t²)}(df/2, ½)
    return mp.betainc(df / 2, mp.mpf(1) / 2, 0, df / (df + t * t), regularized=True)
def _h_f_sf(f, d1, d2):                             # upper-tail F p = I_{d2/(d2+d1F)}(d2/2, d1/2)
    return mp.betainc(d2 / 2, d1 / 2, 0, d2 / (d2 + d1 * f), regularized=True)
def _h_t_crit(level, df):                           # two-sided t critical value (for CI surfacing)
    x = mp_invbetareg(df / 2, mp.mpf(1) / 2, 1 - mp.mpf(level))
    return mp.sqrt(df * (1 / x - 1))


def gen_htest():
    a = [5.1, 4.9, 6.2, 5.5, 5.8, 6.0, 4.7, 5.3]
    b = [6.1, 5.9, 7.0, 6.5, 6.8, 7.2, 5.7, 6.3, 6.6]
    na, nb = len(a), len(b)
    ma, mb, va, vb = _h_mean(a), _h_mean(b), _h_var1(a), _h_var1(b)

    # --- t-tests: mpmath truth ---
    t_one = (ma - 5) / (mp.sqrt(va) / mp.sqrt(na)); df_one = mp.mpf(na - 1)
    sp2 = ((na - 1) * va + (nb - 1) * vb) / (na + nb - 2)
    t_stu = (ma - mb) / mp.sqrt(sp2 * (mp.mpf(1) / na + mp.mpf(1) / nb)); df_stu = mp.mpf(na + nb - 2)
    se_w = mp.sqrt(va / na + vb / nb)
    df_w = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    t_wel = (ma - mb) / se_w
    diff = [mp.mpf(x) - mp.mpf(y) for x, y in zip(a[:8], b[:8])]
    md = mp.fsum(diff) / 8; vd = mp.fsum([(d - md) ** 2 for d in diff]) / 7
    t_pai = md / (mp.sqrt(vd) / mp.sqrt(8)); df_pai = mp.mpf(7)
    truth = {  # [t, p, df]
        "one":    [t_one, _h_t_p(t_one, df_one), df_one],
        "student":[t_stu, _h_t_p(t_stu, df_stu), df_stu],
        "welch":  [t_wel, _h_t_p(t_wel, df_w), df_w],
        "paired": [t_pai, _h_t_p(t_pai, df_pai), df_pai],
    }
    # 95% CIs: estimate ∓ t_crit(0.95, df)·SE with each test's own SE and df (the
    # one-sample CI is for the mean, the others for the difference a − b).
    ci_parts = {
        "one":     (ma, mp.sqrt(va / na), df_one),
        "student": (ma - mb, mp.sqrt(sp2 * (mp.mpf(1) / na + mp.mpf(1) / nb)), df_stu),
        "welch":   (ma - mb, se_w, df_w),
        "paired":  (md, mp.sqrt(vd / 8), df_pai),
    }
    ci_truth = {}
    for key, (est, se, df) in ci_parts.items():
        tc = _h_t_crit(0.95, df)
        ci_truth[key] = [est - tc * se, est + tc * se]
    cohen_d = (ma - mb) / mp.sqrt(sp2)  # pooled-SD Cohen's d
    # scipy values
    sci = {
        "one":     (lambda r: [r.statistic, r.pvalue])(st.ttest_1samp(a, 5.0)),
        "student": (lambda r: [r.statistic, r.pvalue])(st.ttest_ind(a, b, equal_var=True)),
        "welch":   (lambda r: [r.statistic, r.pvalue, r.df])(st.ttest_ind(a, b, equal_var=False)),
        "paired":  (lambda r: [r.statistic, r.pvalue])(st.ttest_rel(a[:8], b[:8])),
    }
    sci_ci = {key: (lambda c: [c.low, c.high])(res.confidence_interval(0.95)) for key, res in [
        ("one", st.ttest_1samp(a, 5.0)),
        ("student", st.ttest_ind(a, b, equal_var=True)),
        ("welch", st.ttest_ind(a, b, equal_var=False)),
        ("paired", st.ttest_rel(a[:8], b[:8])),
    ]}
    # R jobs (length-tagged payloads; see gen_oracle.R). two-sample payload [na,nb,a…,b…].
    two = [na, nb] + a + b
    paired_pl = [8, 8] + a[:8] + b[:8]
    rj, ri = [], {}
    def addj(key, func, args):
        ri[key] = len(rj); rj.append({"func": func, "args": [float(x) for x in args]})
    addj("one_t", "ttest_one_t", [5.0] + a);        addj("one_p", "ttest_one_p", [5.0] + a)
    addj("one_cilo", "ttest_one_cilo", [5.0] + a);  addj("one_cihi", "ttest_one_cihi", [5.0] + a)
    addj("stu_t", "ttest_student_t", two);          addj("stu_p", "ttest_student_p", two)
    addj("stu_cilo", "ttest_student_cilo", two);    addj("stu_cihi", "ttest_student_cihi", two)
    addj("wel_t", "ttest_welch_t", two);            addj("wel_p", "ttest_welch_p", two)
    addj("wel_df", "ttest_welch_df", two)
    addj("wel_cilo", "ttest_welch_cilo", two);      addj("wel_cihi", "ttest_welch_cihi", two)
    addj("pai_t", "ttest_paired_t", paired_pl);     addj("pai_p", "ttest_paired_p", paired_pl)
    addj("pai_cilo", "ttest_paired_cilo", paired_pl); addj("pai_cihi", "ttest_paired_cihi", paired_pl)

    # --- ANOVA truth ---
    g1 = [89, 88, 97, 92]; g2 = [84, 79, 81, 83]; g3 = [91, 95, 94, 88]
    groups = [g1, g2, g3]; sizes = [len(g) for g in groups]; k = len(groups)
    gmeans = [_h_mean(g) for g in groups]; gvars = [_h_var1(g) for g in groups]
    grand_n = sum(sizes); grand_m = mp.fsum([s * m for s, m in zip(sizes, gmeans)]) / grand_n
    ssb = mp.fsum([s * (m - grand_m) ** 2 for s, m in zip(sizes, gmeans)])
    ssw = mp.fsum([(s - 1) * v for s, v in zip(sizes, gvars)])
    an_d1, an_d2 = mp.mpf(k - 1), mp.mpf(grand_n - k)
    an_F = (ssb / an_d1) / (ssw / an_d2); an_p = _h_f_sf(an_F, an_d1, an_d2)
    an_eta2 = ssb / (ssb + ssw)
    fo = st.f_oneway(g1, g2, g3)
    addj("anova_f", "anova_f", [k] + sizes + g1 + g2 + g3)
    addj("anova_p", "anova_p", [k] + sizes + g1 + g2 + g3)
    addj("anova_eta2", "anova_eta2", [k] + sizes + g1 + g2 + g3)

    # --- chi² truth (gof + independence) ---
    obs = [16, 18, 16, 14, 12, 12]; exp = [16, 16, 16, 16, 12, 12]  # Σobs==Σexp==88
    gof_chi2 = mp.fsum([(mp.mpf(o) - e) ** 2 / e for o, e in zip(obs, exp)])
    gof_df = mp.mpf(len(obs) - 1)
    gof_p = mp.gammainc(gof_df / 2, gof_chi2 / 2, mp.inf, regularized=True)  # gammq
    c1 = st.chisquare(obs, exp)
    table = [[10, 20, 30], [6, 9, 17]]
    rtot = [mp.fsum([mp.mpf(x) for x in row]) for row in table]
    ctot = [mp.fsum([mp.mpf(row[j]) for row in table]) for j in range(len(table[0]))]
    grand = mp.fsum(rtot)
    ind_chi2 = mp.fsum([(mp.mpf(table[i][j]) - rtot[i] * ctot[j] / grand) ** 2 / (rtot[i] * ctot[j] / grand)
                        for i in range(len(table)) for j in range(len(table[0]))])
    ind_df = mp.mpf((len(table) - 1) * (len(table[0]) - 1))
    ind_p = mp.gammainc(ind_df / 2, ind_chi2 / 2, mp.inf, regularized=True)
    chi2_ind = st.chi2_contingency(table, correction=False)
    addj("gof_chi2", "chisq_gof_chi2", [len(obs)] + obs + exp)
    addj("gof_p", "chisq_gof_p", [len(obs)] + obs + exp)
    flat = [x for row in table for x in row]
    addj("ind_chi2", "chisq_ind_chi2", [len(table), len(table[0])] + flat)
    addj("ind_p", "chisq_ind_p", [len(table), len(table[0])] + flat)

    # --- correlation truth ---
    xa = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
    ya = [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]
    mx, my = _h_mean(xa), _h_mean(ya); nc = len(xa)
    sxy = mp.fsum([(mp.mpf(x) - mx) * (mp.mpf(y) - my) for x, y in zip(xa, ya)])
    sxx = mp.fsum([(mp.mpf(x) - mx) ** 2 for x in xa]); syy = mp.fsum([(mp.mpf(y) - my) ** 2 for y in ya])
    cor_r = sxy / mp.sqrt(sxx * syy); cor_df = mp.mpf(nc - 2)
    cor_t = cor_r * mp.sqrt(cor_df / (1 - cor_r * cor_r))
    cor_p = _h_t_p(cor_t, cor_df)
    pr = st.pearsonr(xa, ya)
    addj("cor_r", "cor_r", [nc] + xa + ya); addj("cor_t", "cor_t", [nc] + xa + ya)
    addj("cor_p", "cor_p", [nc] + xa + ya)

    # --- F-test for equal variances truth ---
    ft_F = va / vb; ft_d1, ft_d2 = mp.mpf(na - 1), mp.mpf(nb - 1)
    ft_sf = _h_f_sf(ft_F, ft_d1, ft_d2); ft_p = 2 * min(ft_sf, 1 - ft_sf)
    f_sf_sp = float(st.f.sf(float(ft_F), na - 1, nb - 1)); f_p_sp = 2 * min(f_sf_sp, 1 - f_sf_sp)
    addj("ft_f", "vartest_f", two); addj("ft_p", "vartest_p", two)

    rv = _run_r(rj)
    R = {key: rv[idx] for key, idx in ri.items()}

    # --- cross-validation gate (mpmath ≈ scipy ≈ R) ---
    gate = [
        ("ttest/one", "t", truth["one"][0], {"scipy": sci["one"][0], "r": R["one_t"]}),
        ("ttest/one", "p", truth["one"][1], {"scipy": sci["one"][1], "r": R["one_p"]}),
        ("ttest/student", "t", truth["student"][0], {"scipy": sci["student"][0], "r": R["stu_t"]}),
        ("ttest/student", "p", truth["student"][1], {"scipy": sci["student"][1], "r": R["stu_p"]}),
        ("ttest/welch", "t", truth["welch"][0], {"scipy": sci["welch"][0], "r": R["wel_t"]}),
        ("ttest/welch", "p", truth["welch"][1], {"scipy": sci["welch"][1], "r": R["wel_p"]}),
        ("ttest/welch", "df", truth["welch"][2], {"scipy": sci["welch"][2], "r": R["wel_df"]}),
        ("ttest/paired", "t", truth["paired"][0], {"scipy": sci["paired"][0], "r": R["pai_t"]}),
        ("ttest/paired", "p", truth["paired"][1], {"scipy": sci["paired"][1], "r": R["pai_p"]}),
        ("anova", "F", an_F, {"scipy": fo.statistic, "r": R["anova_f"]}),
        ("anova", "p", an_p, {"scipy": fo.pvalue, "r": R["anova_p"]}),
        ("anova", "eta2", an_eta2, {"scipy": None, "r": R["anova_eta2"]}),
        ("chi2/gof", "chi2", gof_chi2, {"scipy": c1.statistic, "r": R["gof_chi2"]}),
        ("chi2/gof", "p", gof_p, {"scipy": c1.pvalue, "r": R["gof_p"]}),
        ("chi2/ind", "chi2", ind_chi2, {"scipy": chi2_ind.statistic, "r": R["ind_chi2"]}),
        ("chi2/ind", "p", ind_p, {"scipy": chi2_ind.pvalue, "r": R["ind_p"]}),
        ("cor", "r", cor_r, {"scipy": pr.statistic, "r": R["cor_r"]}),
        ("cor", "p", cor_p, {"scipy": pr.pvalue, "r": R["cor_p"]}),
        ("ftest", "F", ft_F, {"scipy": float(ft_F), "r": R["ft_f"]}),
        ("ftest", "p", ft_p, {"scipy": f_p_sp, "r": R["ft_p"]}),
    ]
    RKEY = {"one": "one", "student": "stu", "welch": "wel", "paired": "pai"}
    for key, rk in RKEY.items():
        for i, (side, suffix) in enumerate([("ci lower", "_cilo"), ("ci upper", "_cihi")]):
            gate.append((f"ttest/{key}", side, ci_truth[key][i],
                         {"scipy": sci_ci[key][i], "r": R[rk + suffix]}))
    _gate("HTEST", gate)

    # --- write fixtures (mpmath truth as expected; xcheck provenance) ---
    def fl(xs): return [float(x) for x in xs]
    rows = [
        {"args": [key], "expected": fl(truth[key]), "ci": fl(ci_truth[key]),
         "xcheck": _xc(truth[key][1], sci[key][1], R[rk + "_p"]),
         "xcheck_ci": [_xc(ci_truth[key][i], sci_ci[key][i], R[rk + sfx])
                       for i, sfx in enumerate(["_cilo", "_cihi"])]}
        for key, rk in RKEY.items()
    ]
    with open(os.path.join(OUT, "ttests.json"), "w") as f:
        json.dump({"a": a, "b": b, "cohen_d": float(cohen_d), "rows": rows}, f, indent=0)
    print("wrote ttests.json")

    anova_fix = {"groups": groups, "F": float(an_F), "p": float(an_p),
                 "df1": float(an_d1), "df2": float(an_d2), "eta2": float(an_eta2),
                 "xcheck": {"F": _xc(an_F, fo.statistic, R["anova_f"]),
                            "p": _xc(an_p, fo.pvalue, R["anova_p"]),
                            "eta2": _xc(an_eta2, None, R["anova_eta2"])}}
    with open(os.path.join(OUT, "anova.json"), "w") as f: json.dump(anova_fix, f, indent=0)

    chi2_fix = {"gof_obs": obs, "gof_exp": exp, "gof_chi2": float(gof_chi2), "gof_p": float(gof_p),
                "table": table, "ind_chi2": float(ind_chi2), "ind_p": float(ind_p), "ind_df": float(ind_df),
                "xcheck": {"gof_chi2": _xc(gof_chi2, c1.statistic, R["gof_chi2"]),
                           "gof_p": _xc(gof_p, c1.pvalue, R["gof_p"]),
                           "ind_chi2": _xc(ind_chi2, chi2_ind.statistic, R["ind_chi2"]),
                           "ind_p": _xc(ind_p, chi2_ind.pvalue, R["ind_p"])}}
    with open(os.path.join(OUT, "chi2.json"), "w") as f: json.dump(chi2_fix, f, indent=0)
    print("wrote anova.json, chi2.json")

    cor_fix = {"a": xa, "b": ya, "r": float(cor_r), "t": float(cor_t), "p": float(cor_p),
               "xcheck": {"r": _xc(cor_r, pr.statistic, R["cor_r"]),
                          "t": _xc(cor_t, None, R["cor_t"]), "p": _xc(cor_p, pr.pvalue, R["cor_p"])}}
    with open(os.path.join(OUT, "cor.json"), "w") as f: json.dump(cor_fix, f, indent=0)
    print("wrote cor.json")

    ftest_fix = {"a": a, "b": b, "F": float(ft_F), "df1": float(na - 1), "p": float(ft_p),
                 "xcheck": {"F": _xc(ft_F, float(ft_F), R["ft_f"]), "p": _xc(ft_p, f_p_sp, R["ft_p"])}}
    with open(os.path.join(OUT, "ftest.json"), "w") as f: json.dump(ftest_fix, f, indent=0)
    print("wrote ftest.json")


# ===========================================================================
# Area: density — three-source path (mpmath truth + scipy + R),
# bespoke fixture shapes (NOT the generic Quantity/check_grid grid).
# ===========================================================================
def gen_density():
    import scipy.stats as st_stats

    def mp_kde_pt(x, h, data, kernel="gaussian"):
        """KDE density at x: (1/(n·h))·Σ K((x−x_i)/h), K(z)=e^(−z²/2)/√(2π)
        (gaussian) or 0.75·(1−z²) on |z| ≤ 1 (epanechnikov).
        `h` is scipy's resolved bandwidth (passed in) so mpmath and scipy use a
        bit-identical h — any residual difference is the kernel sum, not the bw."""
        x, h = mp.mpf(x), mp.mpf(h)
        n = len(data)
        total = mp.mpf(0)
        for xi in data:
            z = (x - mp.mpf(xi)) / h
            if kernel == "gaussian":
                total += mp.e**(-z * z / 2) / mp.sqrt(2 * mp.pi)
            elif abs(z) <= 1:
                total += mp.mpf(3) / 4 * (1 - z * z)
        return total / (n * h)

    data_small = [1.0, 2.0, 3.0, 4.0, 5.0]
    data_large = [0.1, 0.5, 1.0, 2.0, 3.5, 5.0, 7.0, 8.5, 9.0, 10.0]

    grid_small = np.linspace(0.0, 6.0, 20).tolist()
    grid_large = np.linspace(-1.0, 12.0, 30).tolist()

    def kde_case(label, data, bw_method, fixed_h, grid, kernel="gaussian"):
        """Resolve scipy's bandwidth, then compute mpmath
        truth at `h=resolved_h` plus scipy & R cross-checks. Returns a record with
        an `_r_jobs` slice (one kde_manual job per grid point) batched by the caller.
        scipy's gaussian_kde has only the Gaussian kernel, and R's density() bins
        and FFTs, so `kernel="epanechnikov"` is cross-checked against sklearn's
        exact KernelDensity(kernel="epanechnikov", bandwidth=h) instead (same
        K(u) = 0.75·(1−u²) on |u| ≤ 1 scaled by h); no R jobs."""
        data_arr = np.array(data)
        if bw_method in ('silverman', 'scott'):
            k = st_stats.gaussian_kde(data_arr, bw_method=bw_method)
            resolved_h = float(k.factor * data_arr.std(ddof=1))
            if kernel == "epanechnikov":  # ratio of the canonical bandwidths (Marron & Nolan 1988)
                resolved_h *= float((30 * mp.sqrt(mp.pi)) ** mp.mpf("0.2"))
        else:
            # scipy: bw_method=scalar sets factor=scalar, h=factor*std(ddof=1); for
            # Fixed(h) pass fixed_h/std so factor*std == fixed_h exactly.
            sd = data_arr.std(ddof=1)
            k = st_stats.gaussian_kde(data_arr, bw_method=fixed_h / sd)
            resolved_h = fixed_h

        mp_density = [mp_kde_pt(x, resolved_h, data, kernel) for x in grid]
        if kernel == "gaussian":
            scipy_density = k.evaluate(np.array(grid)).tolist()
            r_jobs = [{"func": "kde_manual",
                       "args": [float(x), resolved_h] + [float(d) for d in data]}
                      for x in grid]
            xsrc = "scipy"
        else:
            from sklearn.neighbors import KernelDensity
            kd = KernelDensity(kernel="epanechnikov", bandwidth=resolved_h)
            kd.fit(data_arr.reshape(-1, 1))
            scipy_density = np.exp(kd.score_samples(np.array(grid).reshape(-1, 1))).tolist()
            r_jobs = []
            xsrc = "sklearn"
        return {"label": label, "data": data, "bw_method": bw_method, "fixed_h": fixed_h,
                "grid": grid, "bandwidth": resolved_h, "kernel": kernel, "_xsrc": xsrc,
                "_mp": mp_density, "_scipy": scipy_density, "_r_jobs": r_jobs}

    raw = [
        kde_case("small_silverman", data_small, "silverman", None, grid_small),
        kde_case("small_scott",     data_small, "scott",     None, grid_small),
        kde_case("small_fixed_0.5", data_small, None, 0.5, grid_small),
        kde_case("small_fixed_1.2", data_small, None, 1.2, grid_small),
        kde_case("large_silverman", data_large, "silverman", None, grid_large),
        kde_case("large_scott",     data_large, "scott",     None, grid_large),
        kde_case("small_silverman_epa", data_small, "silverman", None, grid_small, "epanechnikov"),
        kde_case("small_fixed_0.5_epa", data_small, None, 0.5, grid_small, "epanechnikov"),
        kde_case("small_fixed_1.2_epa", data_small, None, 1.2, grid_small, "epanechnikov"),
        kde_case("large_scott_epa",     data_large, "scott",     None, grid_large, "epanechnikov"),
    ]

    # One batched R invocation for all KDE grid points.
    all_r_jobs, r_starts = [], []
    for case in raw:
        r_starts.append(len(all_r_jobs))
        all_r_jobs.extend(case["_r_jobs"])
    r_all = _run_r(all_r_jobs) if all_r_jobs else []

    gate_rows, kde_records = [], []
    for case, r_start in zip(raw, r_starts):
        n_pts = len(case["grid"])
        mp_dens, sp_dens, xsrc = case["_mp"], case["_scipy"], case["_xsrc"]
        if case["_r_jobs"]:
            r_slice = r_all[r_start:r_start + n_pts]
        else:
            r_slice = [None] * n_pts
        for i, (t, sv, rv) in enumerate(zip(mp_dens, sp_dens, r_slice)):
            gate_rows.append((case["label"], i, t, {xsrc: sv, "r": rv}))
        xcheck = [{xsrc: {"val": sv, "rel": _rel_err(sv, t)},
                   "r":  {"val": rv, "rel": _rel_err(rv, t)}}
                  for sv, rv, t in zip(sp_dens, r_slice, mp_dens)]
        kde_records.append({
            "label": case["label"], "data": case["data"],
            "bw_method": case["bw_method"], "fixed_h": case["fixed_h"],
            "kernel": case["kernel"],
            "grid": case["grid"], "bandwidth": case["bandwidth"],
            "density": [_f64(t) for t in mp_dens],
            "xcheck_density": xcheck,
        })

    _gate("kde", gate_rows)
    with open(os.path.join(OUT, "kde.json"), "w") as f:
        json.dump(kde_records, f, indent=1)
    print(f"wrote kde.json ({len(kde_records)} cases)")

    # --- histogram_auto: edges/counts are EXACT (numpy), density = mpmath of
    # count/(n·binwidth). scipy/numpy cross-checks density; R n/a (nclass.* differs).
    data_hist = [1.2, 1.5, 2.0, 2.3, 2.8, 3.1, 3.5, 4.0, 4.2, 4.8,
                 5.0, 5.3, 5.7, 6.0, 6.5, 7.0, 7.3, 8.0, 8.5, 9.0]

    hist_records, hist_gate_rows = [], []

    def hist_record(rule_str, data):
        n = len(data)
        edges = np.histogram_bin_edges(data, bins=rule_str)
        counts_arr, _ = np.histogram(data, bins=edges)
        counts_list = counts_arr.tolist()
        edges_list = edges.tolist()

        mp_density, scipy_xcheck = [], []
        for i, c in enumerate(counts_list):
            bw = mp.mpf(edges_list[i + 1]) - mp.mpf(edges_list[i])
            d_mp = mp.mpf(c) / (mp.mpf(n) * bw)
            mp_density.append(d_mp)
            d_sp = float(c) / (float(n) * float(bw))
            scipy_xcheck.append(d_sp)
            hist_gate_rows.append((rule_str, i, d_mp, {"scipy": d_sp}))

        return {
            "rule": rule_str, "data": data,
            "edges": edges_list, "counts": counts_list,
            "density": [_f64(t) for t in mp_density],
            "xcheck_density": [{"scipy": {"val": sv, "rel": _rel_err(sv, t)}}
                               for sv, t in zip(scipy_xcheck, mp_density)],
        }

    for rule_str in ('sturges', 'scott', 'fd', 'rice', 'sqrt'):
        hist_records.append(hist_record(rule_str, data_hist))
    # Exact ceil boundaries of the bin-count rules on 0..n-1: Sturges at n = 16
    # (log2 n = 4, 5 bins), Rice at n = 8 (2·n^(1/3) = 4, 4 bins), Sqrt at n = 9
    # (sqrt n = 3, 3 bins).
    for rule_str, n in (("sturges", 16), ("rice", 8), ("sqrt", 9)):
        hist_records.append(hist_record(rule_str, [float(i) for i in range(n)]))
    # Scott and Freedman-Diaconis where the constant and the ddof of the sd
    # decide the count, and on random normal samples.
    rng = np.random.default_rng(20261222)
    for data in ([0.0, 0.0, 0.0, 4.0, 5.0], [0.0, 1.0, 1.0, 5.0], [0.0, 0.0, 1.0, 2.0, 2.0, 2.0]):
        for rule_str in ("scott", "fd"):
            hist_records.append(hist_record(rule_str, data))
    for n in (5, 10, 10, 10, 10, 20, 50, 200):
        data = np.round(rng.normal(size=n), 6).tolist()
        for rule_str in ("scott", "fd"):
            hist_records.append(hist_record(rule_str, data))

    _gate("histogram_auto", hist_gate_rows)
    with open(os.path.join(OUT, "histogram_auto.json"), "w") as f:
        json.dump(hist_records, f, indent=1)
    print(f"wrote histogram_auto.json ({len(hist_records)} cases)")


# ===========================================================================
# Area: transforms — three-source path (mpmath truth + scipy + R),
# bespoke per-quantity fixture shapes (NOT the generic Quantity/check_grid grid).
# ===========================================================================
def gen_transform():
    def write_rankdata():
        # Ranks are EXACT (integers / half-integers), so scipy `rankdata` stays the
        # `expected` truth — mpmath adds nothing. R cross-checks average/min/max only;
        # R base has no dense/ordinal (those rows carry r=null, "R n/a").
        from scipy.stats import rankdata
        methods = ["average", "min", "max", "dense", "ordinal"]
        # Three representative input vectors (chosen to hit ties, all-same, monotone).
        # NaN stored as null (None) so serde_json can parse the fixture.
        vectors = [
            [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0],   # ties in position 1&3
            [1.0, 2.0, 3.0, 4.0, 5.0],                    # strict monotone
            [2.0, 2.0, 2.0],                               # all tied
            [5.0, None, 3.0, None, 1.0],                   # NaN omit: ranks of [5,3,1]
        ]
        r_func_map = {"average": "rank_avg", "min": "rank_min", "max": "rank_max",
                      "dense": None, "ordinal": None}

        records = []
        r_jobs, r_index = [], []   # flat manifest + back-pointers (rec_i, elem_i)
        for v in vectors:
            finite = [x for x in v if x is not None]  # filter NaN (stored as None/null)
            for method in methods:
                result = rankdata(finite, method=method).tolist()
                rec = {"input": v, "method": method, "expected": result,
                       "xcheck": {"r": [None] * len(result)}}
                records.append(rec)
                r_func = r_func_map[method]
                if r_func is not None:
                    for idx in range(len(result)):
                        r_index.append((len(records) - 1, idx))
                        r_jobs.append({"func": r_func,
                                       "args": [float(x) for x in finite] + [float(idx)]})

        r_vals = _run_r(r_jobs) if r_jobs else []
        for (rec_i, elem_i), rv in zip(r_index, r_vals):
            records[rec_i]["xcheck"]["r"][elem_i] = rv

        # Gate: R must reproduce scipy's exact rank (treat scipy as truth here).
        gate_rows = []
        for rec in records:
            if rec["xcheck"]["r"][0] is None:
                continue  # R n/a (dense/ordinal)
            for i, (sp_val, r_val) in enumerate(zip(rec["expected"], rec["xcheck"]["r"])):
                gate_rows.append((f"rankdata/{rec['method']}", f"{rec['input']}#{i}",
                                  mp.mpf(sp_val), {"r": r_val}))
        _gate("TRANSFORM", gate_rows)

        # Finalize: replace bare R values with {val, rel} provenance.
        for rec in records:
            r_xcheck = []
            for sp_val, r_val in zip(rec["expected"], rec["xcheck"]["r"]):
                if r_val is None:
                    r_xcheck.append({"val": None, "rel": None})
                else:
                    r_xcheck.append({"val": r_val, "rel": _rel_err(r_val, mp.mpf(sp_val))})
            rec["xcheck"]["r"] = r_xcheck

        with open(os.path.join(OUT, "rankdata.json"), "w") as f:
            json.dump(records, f, indent=0)
        print(f"wrote rankdata.json ({len(records)} rows)")

    write_rankdata()

    def write_boxcox():
        from scipy.stats import boxcox as sp_boxcox
        lambdas = [-1.0, -0.5, 0.0, 0.5, 1.0, 2.0]
        # Strictly positive values only (box_cox requires x > 0)
        xs = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0]

        def mp_boxcox(lam, x):
            lam, x = mp.mpf(lam), mp.mpf(x)
            return mp.log(x) if lam == 0 else (x**lam - 1) / lam

        records, gate_rows = [], []
        for lam in lambdas:
            for x in xs:
                truth_mpf = mp_boxcox(lam, x)
                expected = _f64(truth_mpf)
                try:
                    sval = float(sp_boxcox([x], lmbda=lam)[0])
                    sval = sval if math.isfinite(sval) else None
                except Exception:
                    sval = None
                gate_rows.append(("boxcox", f"lam={lam},x={x}", truth_mpf, {"scipy": sval}))
                records.append({"lambda": lam, "x": x, "expected": expected,
                                "xcheck": {"scipy": {"val": sval,
                                                     "rel": _rel_err(sval, truth_mpf)}}})
        # λ next to 0 and 2, and results close to f64::MAX with x^λ past it, where
        # scipy returns ±inf (no cross-check there).
        for lam, x in [(1e-12, 2.0), (-1e-9, 100.0), (1e-17, 0.1), (2.0 + 2**-51, 3.0),
                       (1025.0, 2.0), (-1025.0, 0.5), (1033.0, 2.0), (3.5, 1e88), (-3.5, 1e-88)]:
            with mp.workdps(400):  # x^λ − 1 cancels for tiny λ
                truth_mpf = mp_boxcox(lam, x)
            sval = float(sp_boxcox([x], lmbda=lam)[0])
            sval = sval if math.isfinite(sval) else None
            gate_rows.append(("boxcox", f"lam={lam},x={x}", truth_mpf, {"scipy": sval}))
            records.append({"lambda": lam, "x": x, "expected": _f64(truth_mpf),
                            "xcheck": {"scipy": {"val": sval,
                                                 "rel": _rel_err(sval, truth_mpf)}}})
        # x<=0 rows: DomainError expected (expected=null); no truth, no gate.
        for x in [-1.0, 0.0]:
            records.append({"lambda": 1.0, "x": x, "expected": None,
                            "xcheck": {"scipy": {"val": None, "rel": None}}})

        _gate("TRANSFORM", gate_rows)
        with open(os.path.join(OUT, "boxcox.json"), "w") as f:
            json.dump(records, f, indent=0)
        print(f"wrote boxcox.json ({len(records)} rows)")

    def write_yeojohnson():
        from scipy.stats import yeojohnson as sp_yj
        lambdas = [-1.0, 0.0, 0.5, 1.0, 2.0, 3.0]
        xs = [-5.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 5.0, 10.0]

        def mp_yeojohnson(lam, x):
            lam, x = mp.mpf(lam), mp.mpf(x)
            if x >= 0:
                return ((x + 1)**lam - 1) / lam if lam != 0 else mp.log(x + 1)
            # x < 0
            return -((-x + 1)**(2 - lam) - 1) / (2 - lam) if lam != 2 else -mp.log(-x + 1)

        records, gate_rows = [], []
        for lam in lambdas:
            for x in xs:
                truth_mpf = mp_yeojohnson(lam, x)
                expected = _f64(truth_mpf)
                try:
                    sval = float(sp_yj([x], lmbda=lam)[0])
                    sval = sval if math.isfinite(sval) else None
                except Exception:
                    sval = None
                gate_rows.append(("yeojohnson", f"lam={lam},x={x}", truth_mpf, {"scipy": sval}))
                records.append({"lambda": lam, "x": x, "expected": expected,
                                "xcheck": {"scipy": {"val": sval,
                                                     "rel": _rel_err(sval, truth_mpf)}}})
        # As in write_boxcox: λ next to 0 and 2, and results close to f64::MAX.
        for lam, x in [(1e-12, 1.0), (2.0 - 1e-12, -3.0), (2.0 + 2**-51, -1.0), (2.0 - 2**-52, -1e10),
                       (1025.0, 1.0), (-1023.0, -1.0), (1e-300, 1e300), (3.5, 1e88), (-1.5, -1e88),
                       (0.0, -1e150), (-4.2e-7, -1e132)]:
            with mp.workdps(400):  # x^λ − 1 cancels for tiny λ
                truth_mpf = mp_yeojohnson(lam, x)
            sval = float(sp_yj([x], lmbda=lam)[0])
            sval = sval if math.isfinite(sval) else None
            gate_rows.append(("yeojohnson", f"lam={lam},x={x}", truth_mpf, {"scipy": sval}))
            records.append({"lambda": lam, "x": x, "expected": _f64(truth_mpf),
                            "xcheck": {"scipy": {"val": sval,
                                                 "rel": _rel_err(sval, truth_mpf)}}})
        _gate("TRANSFORM", gate_rows)
        with open(os.path.join(OUT, "yeojohnson.json"), "w") as f:
            json.dump(records, f, indent=0)
        print(f"wrote yeojohnson.json ({len(records)} rows)")

    write_boxcox()
    write_yeojohnson()

    def write_normal_scores():
        # Truth = mpmath qnorm of the Blom score p=(rank−3/8)/(n+1/4) (average ranks).
        # qnorm(p) = √2 · erfinv(2p−1). scipy norm.ppf and R qnorm both cross-check.
        from scipy.stats import rankdata, norm
        vectors = [
            [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0],
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [2.0, 2.0, 2.0],
            [5.0, None, 3.0, None, 1.0],  # NaN stored as null
        ]

        def mp_qnorm(p):
            p = mp.mpf(p)
            return mp.sqrt(2) * mp.erfinv(2 * p - 1)

        # Pass 1: truth + scipy per element; accumulate flat R manifest.
        built = []   # per vector: dict with ps, truth, scipy, r-slice metadata
        r_jobs, r_index = [], []
        for v in vectors:
            finite = [x for x in v if x is not None]
            n = len(finite)
            ranks = rankdata(finite, method='average')
            ps = [(r - 3/8) / (n + 1/4) for r in ranks]
            truth = [mp_qnorm(p) for p in ps]
            scipy_vals = [float(norm.ppf(p)) for p in ps]
            slot = {"input": v, "ps": ps, "truth": truth, "scipy": scipy_vals,
                    "r_start": len(r_jobs), "n_elems": len(ps)}
            for p in ps:
                r_index.append(len(r_jobs))
                r_jobs.append({"func": "qnorm", "args": [float(p)]})
            built.append(slot)

        r_vals = _run_r(r_jobs) if r_jobs else []

        gate_rows, records = [], []
        for slot in built:
            truth = slot["truth"]
            scipy_vals = slot["scipy"]
            r_slice = r_vals[slot["r_start"]:slot["r_start"] + slot["n_elems"]]
            for i, (t, sv, rv) in enumerate(zip(truth, scipy_vals, r_slice)):
                gate_rows.append(("normal_scores", f"{slot['input']}#{i}", t,
                                  {"scipy": sv, "r": rv}))
            records.append({
                "input": slot["input"],
                "expected": [_f64(t) for t in truth],
                "xcheck": {
                    "scipy": [{"val": sv, "rel": _rel_err(sv, t)}
                              for sv, t in zip(scipy_vals, truth)],
                    "r":     [{"val": rv, "rel": _rel_err(rv, t)}
                              for rv, t in zip(r_slice, truth)]},
            })

        _gate("TRANSFORM", gate_rows)
        with open(os.path.join(OUT, "normal_scores.json"), "w") as f:
            json.dump(records, f, indent=0)
        print(f"wrote normal_scores.json ({len(records)} rows)")

    write_normal_scores()

    def write_normal_scores_large():
        # Scores of single ranks in tie-free data of length n, from the exact
        # rational p = (r − 3/8)/(n + 1/4): the tail mass of the top ranks is far
        # below the spacing of f64 next to 1.
        records = []
        for n in (10**4, 10**6):
            for r in (1, 2, 40, n // 3, n // 2, n // 2 + 1, n - 1000, n - 39, n - 1, n):
                p = (mp.mpf(r) - mp.mpf(3) / 8) / (n + mp.mpf(1) / 4)
                records.append({"n": n, "rank": r,
                                "expected": _f64(mp.sqrt(2) * mp.erfinv(2 * p - 1))})
        with open(os.path.join(OUT, "normal_scores_large.json"), "w") as f:
            json.dump(records, f, indent=0)
        print(f"wrote normal_scores_large.json ({len(records)} rows)")

    write_normal_scores_large()

    def write_quantile_normalize():
        # Bolstad 2003 column-rank-averaging normalization (3 columns, 4 rows),
        # recomputed in mpmath. scipy/R have no matching built-in → single-source
        # (mpmath only); no xcheck block.
        # col0=[2,4,3,5] sorted=[2,3,4,5]; col1=[1,4,4,4] sorted=[1,4,4,4];
        # col2=[3,6,4,8] sorted=[3,4,6,8]
        #   ref[0]=(2+1+3)/3=2, ref[1]=(3+4+4)/3=11/3, ref[2]=(4+4+6)/3=14/3, ref[3]=(5+4+8)/3=17/3
        from scipy.stats import rankdata
        matrix = [[2.0, 4.0, 3.0, 5.0], [1.0, 4.0, 4.0, 4.0], [3.0, 6.0, 4.0, 8.0]]
        n = len(matrix[0])
        sorted_cols = [sorted(mp.mpf(x) for x in col) for col in matrix]
        ref_mp = [(sorted_cols[0][k] + sorted_cols[1][k] + sorted_cols[2][k]) / mp.mpf(len(matrix))
                  for k in range(n)]
        ref = [_f64(r) for r in ref_mp]
        result = []
        for col in matrix:
            ranks = rankdata([float(x) for x in col], method='average')  # 1-based avg, exact
            out_col = []
            for r in ranks:
                lo_idx = int(r) - 1
                hi_idx = min(int(r), n - 1)
                frac = mp.mpf(r) - int(r)
                val = ref_mp[lo_idx] * (1 - frac) + ref_mp[hi_idx] * frac
                out_col.append(_f64(val))
            result.append(out_col)
        fixture = {"matrix": matrix, "ref": ref, "expected": result}
        with open(os.path.join(OUT, "quantile_normalize.json"), "w") as f:
            json.dump(fixture, f, indent=0)
        print("wrote quantile_normalize.json")

    write_quantile_normalize()

    def write_quantile_normalize_missing():
        # Missing values (null here, NaN in the crate), recomputed in mpmath with
        # preprocessCore's missing-at-random scheme (normalize.quantiles,
        # qnorm.c): a column with m < n observed values is stretched onto the
        # n-point target by linear interpolation at 0-based position
        # (m − 1)·i/(n − 1); an observed value of average rank r (1..m) is mapped
        # back to the target at (n − 1)·(r − 1)/(m − 1). Cross-checked against
        # preprocessCore (gen_oracle.R `qn_ppc`, optional) except where the crate
        # departs from it on purpose: a column with one observed value maps to
        # the target's middle, (n − 1)/2 (preprocessCore divides 0/0 there and
        # lands on the maximum), and an all-missing column is left out of the
        # target (preprocessCore averages in a stale buffer).
        from scipy.stats import rankdata

        def at(s, pos):
            lo = int(mp.floor(pos))
            frac = pos - lo
            return s[lo] if frac == 0 else s[lo] * (1 - frac) + s[lo + 1] * frac

        def qn_mp(matrix):
            n = len(matrix[0])
            obs = [sorted(mp.mpf(x) for x in col if x is not None) for col in matrix]
            used = [s for s in obs if s]
            target = []
            for i in range(n):
                tot = mp.mpf(0)
                for s in used:
                    m = len(s)
                    tot += s[i] if m == n else at(s, mp.mpf(m - 1) * i / (n - 1))
                target.append(tot / len(used))
            out = []
            for col in matrix:
                vals = [x for x in col if x is not None]
                m = len(vals)
                ranks = iter(rankdata(vals, method='average')) if m else iter(())
                out_col = []
                for x in col:
                    if x is None:
                        out_col.append(None)
                        continue
                    r = mp.mpf(next(ranks))
                    if m == n:
                        pos = r - 1
                    elif m == 1:
                        pos = mp.mpf(n - 1) / 2
                    else:
                        pos = mp.mpf(n - 1) * (r - 1) / (m - 1)
                    out_col.append(at(target, pos))
                out.append(out_col)
            return out

        N = None
        cases = [  # (label, columns, cells (col, row) not cross-checked, reason)
            ("nan_order", [[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, N]], [], None),
            ("nan_ties", [[1.0, 2.0, 2.0, 4.0, 5.0], [3.0, 3.0, N, 1.0, 9.0],
                          [2.0, 8.0, 6.0, 4.0, 0.0]], [], None),
            ("nan_two_columns", [[4.1, 2.2, N, 8.0, 5.5, 1.0], [3.0, N, 7.5, N, 2.0, 9.0],
                                 [6.0, 1.5, 2.5, 4.0, 8.5, 3.5]], [], None),
            ("nan_ties_reduced", [[5.0, 5.0, N, 2.0, 2.0, 7.0, N],
                                  [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
                                  [9.0, N, 3.0, 3.0, 3.0, 1.0, 2.0]], [], None),
            ("single_observed", [[1.0, 2.0, 3.0, 4.0], [N, N, 10.0, N], [5.0, 6.0, 7.0, 8.0]],
             [(1, 2)], "one observed value: target middle, preprocessCore its maximum"),
            ("all_missing_column", [[1.0, 2.0, 3.0, 4.0], [N, N, N, N], [5.0, 6.0, 7.0, 8.0]],
             "all", "all-missing column left out of the target; preprocessCore averages a stale buffer"),
        ]

        jobs, slots = [], []
        for ci, (label, matrix, skip, _) in enumerate(cases):
            nr, nc = len(matrix[0]), len(matrix)
            flat = [x for col in matrix for x in col]
            mask = [1.0 if x is None else 0.0 for x in flat]
            vals = [0.0 if x is None else x for x in flat]
            for j, col in enumerate(matrix):
                for i, x in enumerate(col):
                    if x is None or skip == "all" or (j, i) in skip:
                        continue
                    slots.append((ci, j, i))
                    jobs.append({"func": "qn_ppc",
                                 "args": [nr, nc, i + 1, j + 1] + mask + vals})
        r_vals = _run_r(jobs)
        if all(v is None for v in r_vals):
            print("  note: preprocessCore unavailable to Rscript (set R_LIBS_USER); "
                  "quantile_normalize_missing written without its cross-check")
        ppc = {slot: v for slot, v in zip(slots, r_vals)}

        records, gate_rows = [], []
        for ci, (label, matrix, skip, reason) in enumerate(cases):
            truth = qn_mp(matrix)
            xcheck = []
            for j, col in enumerate(truth):
                xcol = []
                for i, t in enumerate(col):
                    v = ppc.get((ci, j, i))
                    if t is not None:
                        gate_rows.append(("quantile_normalize_missing", f"{label}[{j}][{i}]",
                                          t, {"preprocessCore": v}))
                    xcol.append(None if v is None else
                                {"preprocessCore": {"val": v, "rel": _rel_err(v, t)}})
                xcheck.append(xcol)
            records.append({"label": label, "matrix": matrix,
                            "expected": [[None if t is None else _f64(t) for t in col]
                                         for col in truth],
                            "xcheck": xcheck, "xcheck_skipped": reason})
        _gate("TRANSFORM", gate_rows)
        with open(os.path.join(OUT, "quantile_normalize_missing.json"), "w") as f:
            json.dump(records, f, indent=1)
        print(f"wrote quantile_normalize_missing.json ({len(records)} cases)")

        # Stretched columns whose neighbouring values differ by more than
        # f64::MAX, in the column and in the target; preprocessCore overflows
        # there, so mpmath only.
        huge = []
        for label, matrix in [
                ("wide_column", [[-1.7e308, 1.7e308, N, N, N], [-1.7e308, -1.0, 0.0, 1.0, 1.7e308]]),
                ("wide_target", [[-1.7e308, -1.6e308, 1.5e308, 1.7e308], [N, -1.0, 3.0, 5.0]])]:
            huge.append({"label": label, "matrix": matrix,
                         "expected": [[None if t is None else _f64(t) for t in col]
                                      for col in qn_mp(matrix)]})
        with open(os.path.join(OUT, "quantile_normalize_huge.json"), "w") as f:
            json.dump(huge, f, indent=1)
        print(f"wrote quantile_normalize_huge.json ({len(huge)} cases)")

    write_quantile_normalize_missing()


def gen_descriptives():
    """Three-source oracle fixtures for the exported descriptive statistics.

    Covers mean, var (both ddof), sd (both ddof), median, quantiles (type 7),
    skewness (g1), kurtosis (excess), cov, and pearson.  R is n/a for skewness and kurtosis
    (no base-R function); those are scipy-only in the gate.  `sum`, `count`,
    `min`, `max`, and `range` return exact integers / comparisons, so they get
    no floating-point oracle fixture: `range` is tested inline in
    `src/descriptive.rs`, the other four at the accumulator layer
    (`src/accum/simple.rs`).
    """
    def _xc1(truth_mpf, scipy_val):
        return {"scipy": {"val": scipy_val, "rel": _rel_err(scipy_val, truth_mpf)}}

    # --- mpmath truth helpers ---
    def mp_var_pop(xs_):
        m = _h_mean(xs_)
        return mp.fsum([(mp.mpf(x) - m)**2 for x in xs_]) / len(xs_)

    def mp_quantile(xs_, q):
        # type 7 at the exact f64 q
        s = sorted(mp.mpf(x) for x in xs_)
        n = len(s)
        h = (n - 1) * mp.mpf(q)
        lo, hi = int(mp.floor(h)), int(mp.ceil(h))
        return s[lo] + (h - lo) * (s[hi] - s[lo])

    def mp_skewness(xs_):
        # Fisher–Pearson g1: m3/m2^(3/2), biased (scipy skew default, bias=True)
        m = _h_mean(xs_)
        n = len(xs_)
        ds = [mp.mpf(x) - m for x in xs_]
        m2 = mp.fsum([d**2 for d in ds]) / n
        m3 = mp.fsum([d**3 for d in ds]) / n
        return m3 / m2**(mp.mpf(3) / 2)

    def mp_kurtosis(xs_):
        # Fisher excess: m4/m2^2 − 3, biased (scipy kurtosis default, bias=True)
        m = _h_mean(xs_)
        n = len(xs_)
        ds = [mp.mpf(x) - m for x in xs_]
        m2 = mp.fsum([d**2 for d in ds]) / n
        m4 = mp.fsum([d**4 for d in ds]) / n
        return m4 / m2**2 - 3

    def mp_cov(xs_, ys_):
        # sample covariance, ddof=1
        n = len(xs_)
        mx, my = _h_mean(xs_), _h_mean(ys_)
        dx = [mp.mpf(x) - mx for x in xs_]
        dy = [mp.mpf(y) - my for y in ys_]
        return mp.fsum([a * b for a, b in zip(dx, dy)]) / (n - 1)

    def mp_pearson(xs_, ys_):
        mx, my = _h_mean(xs_), _h_mean(ys_)
        dx = [mp.mpf(x) - mx for x in xs_]
        dy = [mp.mpf(y) - my for y in ys_]
        sxy = mp.fsum([a * b for a, b in zip(dx, dy)])
        sxx = mp.fsum([a**2 for a in dx])
        syy = mp.fsum([a**2 for a in dy])
        return sxy / mp.sqrt(sxx * syy)

    # Input vectors: three unary cases + one binary case.
    # v1: numpy-docs classic, non-trivial skewness and kurtosis.
    # v2: mixed signs, exercises negative-skewness path.
    v1 = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
    v2 = [1.0, 3.0, -2.0, 5.0, 0.0, 4.0]
    # v3: odd n, median is the middle order statistic (3.0)
    v3 = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0]
    xs_b = [1.0, 2.0, 3.0, 4.0, 5.0]
    ys_b = [2.0, 1.0, 4.0, 3.0, 6.0]

    QS = [0.0, 0.025, 0.1, 0.25, 1 / 3, 0.9, 0.975, 1.0]

    # R jobs (R n/a for var_pop / sd_pop / skewness / kurtosis)
    rj, ri = [], {}
    def addj(key, func, args):
        ri[key] = len(rj); rj.append({"func": func, "args": [float(x) for x in args]})
    for tag, v in [("v1", v1), ("v2", v2), ("v3", v3)]:
        addj(f"{tag}_mean",   "desc_mean",   v)
        addj(f"{tag}_var",    "desc_var",    v)
        addj(f"{tag}_sd",     "desc_sd",     v)
        addj(f"{tag}_median", "desc_median", v)
        for q in QS:
            addj(f"{tag}_q{q}", "desc_quantile", [q] + v)
    nb = len(xs_b)
    addj("bin_cov",     "desc_cov",     [nb] + xs_b + ys_b)
    addj("bin_pearson", "desc_pearson", [nb] + xs_b + ys_b)
    rv_all = _run_r(rj)
    R = {key: rv_all[idx] for key, idx in ri.items()}

    # Gate + fixture building (computed once, used in both)
    gate = []
    unary_records = []
    for tag, v in [("v1", v1), ("v2", v2), ("v3", v3)]:
        t_mean  = _h_mean(v)
        t_vs    = _h_var1(v)
        t_vp    = mp_var_pop(v)
        t_sds   = mp.sqrt(t_vs)
        t_sdp   = mp.sqrt(t_vp)
        t_med   = mp_quantile(v, 0.5)
        t_skew  = mp_skewness(v)
        t_kurt  = mp_kurtosis(v)
        t_q     = [mp_quantile(v, q) for q in QS]

        sp_mean  = float(np.mean(v))
        sp_vs    = float(np.var(v, ddof=1))
        sp_vp    = float(np.var(v, ddof=0))
        sp_sds   = float(np.std(v, ddof=1))
        sp_sdp   = float(np.std(v, ddof=0))
        sp_med   = float(np.median(v))
        sp_skew  = float(st.skew(v))     # bias=True (Fisher g1, biased)
        sp_kurt  = float(st.kurtosis(v)) # fisher=True, bias=True (excess, biased)
        sp_q     = [float(np.quantile(v, q, method="linear")) for q in QS]
        r_q      = [R[f"{tag}_q{q}"] for q in QS]

        gate += [
            (f"{tag}/mean",       t_mean, {"scipy": sp_mean, "r": R[f"{tag}_mean"]}),
            (f"{tag}/var_sample", t_vs,   {"scipy": sp_vs,   "r": R[f"{tag}_var"]}),
            (f"{tag}/var_pop",    t_vp,   {"scipy": sp_vp,   "r": None}),
            (f"{tag}/sd_sample",  t_sds,  {"scipy": sp_sds,  "r": R[f"{tag}_sd"]}),
            (f"{tag}/sd_pop",     t_sdp,  {"scipy": sp_sdp,  "r": None}),
            (f"{tag}/median",     t_med,  {"scipy": sp_med,  "r": R[f"{tag}_median"]}),
            (f"{tag}/skewness",   t_skew, {"scipy": sp_skew, "r": None}),
            (f"{tag}/kurtosis",   t_kurt, {"scipy": sp_kurt, "r": None}),
        ]
        gate += [(f"{tag}/quantile({q})", t, {"scipy": a, "r": b}) for q, t, a, b in zip(QS, t_q, sp_q, r_q)]
        unary_records.append({
            "xs":         v,
            "mean":       _f64(t_mean),
            "var_sample": _f64(t_vs),
            "var_pop":    _f64(t_vp),
            "sd_sample":  _f64(t_sds),
            "sd_pop":     _f64(t_sdp),
            "median":     _f64(t_med),
            "skewness":   _f64(t_skew),
            "kurtosis":   _f64(t_kurt),
            "xcheck": {
                "mean":       _xc(t_mean, sp_mean, R[f"{tag}_mean"]),
                "var_sample": _xc(t_vs,   sp_vs,   R[f"{tag}_var"]),
                "var_pop":    _xc1(t_vp,   sp_vp),
                "sd_sample":  _xc(t_sds,  sp_sds,  R[f"{tag}_sd"]),
                "sd_pop":     _xc1(t_sdp,  sp_sdp),
                "median":     _xc(t_med,  sp_med,  R[f"{tag}_median"]),
                "skewness":   _xc1(t_skew, sp_skew),
                "kurtosis":   _xc1(t_kurt, sp_kurt),
            },
            "quantiles": [{"q": q, "expected": _f64(t), "xcheck": _xc(t, a, b)}
                          for q, t, a, b in zip(QS, t_q, sp_q, r_q)],
        })

    t_cov = mp_cov(xs_b, ys_b)
    t_pea = mp_pearson(xs_b, ys_b)
    sp_cov = float(np.cov(xs_b, ys_b, ddof=1)[0, 1])
    sp_pea = float(st.pearsonr(xs_b, ys_b).statistic)
    gate += [
        ("binary/cov",     t_cov, {"scipy": sp_cov, "r": R["bin_cov"]}),
        ("binary/pearson", t_pea, {"scipy": sp_pea, "r": R["bin_pearson"]}),
    ]
    binary_record = {
        "xs": xs_b, "ys": ys_b,
        "cov":     _f64(t_cov),
        "pearson": _f64(t_pea),
        "xcheck": {
            "cov":     _xc(t_cov, sp_cov, R["bin_cov"]),
            "pearson": _xc(t_pea, sp_pea, R["bin_pearson"]),
        },
    }

    _gate("DESCRIPTIVES", gate)

    fixture = {"unary": unary_records, "binary": [binary_record]}
    with open(os.path.join(OUT, "descriptives.json"), "w") as f:
        json.dump(fixture, f, indent=0)
    print("wrote descriptives.json")


# ===========================================================================
# Area: htest fits — one-sided p-values, the exact binomial test, the new
# effect sizes of the fit types and the Clopper–Pearson interval. Writes only
# htest_sides.json, htest_binom.json, htest_effects.json and htest_prop_ci.json.
# ===========================================================================
SIDES = ["less", "greater", "two_sided"]   # list index = the R `ALT` code in gen_oracle.R


def _h_t_side(t, df, side):
    """t p-value of `side`. P(T ≥ t) is P(T ≤ −t), so neither tail is 1 − the other."""
    if side == "two_sided":
        return _h_t_p(t, df)
    def cdf(u):                                     # P(T ≤ u)
        half = _h_t_p(u, df) / 2
        return half if u < 0 else 1 - half
    return cdf(t) if side == "less" else cdf(-t)


def _h_f_side(f, d1, d2, side):
    less = mp.betainc(d1 / 2, d2 / 2, 0, d1 * f / (d1 * f + d2), regularized=True)
    greater = _h_f_sf(f, d1, d2)
    return {"less": less, "greater": greater, "two_sided": min(1, 2 * min(less, greater))}[side]


def _binom_truth(x, n, p0, side):
    """Exact binomial p: tails by summing pmf terms from their small end (pmf
    recurrence in mpmath); two-sided, twice the smaller tail, at most 1."""
    p = mp.mpf(p0); q = 1 - p
    def deg_tails(k):                               # (P(X ≤ k), P(X > k)) for p0 ∈ {0, 1}
        at = 0 if p0 == 0 else n
        return (mp.mpf(1), mp.mpf(0)) if k >= at else (mp.mpf(0), mp.mpf(1))
    def pmf(i):
        return mp.exp(mp.loggamma(n + 1) - mp.loggamma(i + 1) - mp.loggamma(n - i + 1)
                      + i * mp.log(p) + (n - i) * mp.log(q))
    def sum_from(k, step):                          # Σ pmf(i), i = k, k+step, … until negligible
        if k < 0 or k > n:
            return mp.mpf(0)
        t = pmf(k); tot = mp.mpf(0); i = k
        while 0 <= i <= n:
            tot += t
            if t < tot * mp.mpf(10) ** -45:
                break
            j = i + step
            if not (0 <= j <= n):
                break
            t = t * ((n - i) / mp.mpf(j)) * (p / q) if step > 0 else t * (i / mp.mpf(n - j)) * (q / p)
            i = j
        return tot
    def tails(k):                                   # (P(X ≤ k), P(X > k))
        if k < 0:
            return mp.mpf(0), mp.mpf(1)
        if k >= n:
            return mp.mpf(1), mp.mpf(0)
        if p0 in (0.0, 1.0):
            return deg_tails(k)
        if k < n * p0:
            lo = sum_from(k, -1); return lo, 1 - lo
        hi = sum_from(k + 1, 1); return 1 - hi, hi
    less, greater = tails(x)[0], tails(x - 1)[1]
    return {"less": less, "greater": greater, "two_sided": min(mp.mpf(1), 2 * min(less, greater))}[side]


def _score_truth(x, n, p0, side, shift):
    """Score test of a proportion, as R `prop.test`: |x − n·p0| less `shift`, at
    least 0, over √(n·p0·(1 − p0)), with the sign of x − n·p0."""
    p = mp.mpf(p0); d = x - n * p; size = max(abs(d) - shift, mp.mpf(0))
    sd = mp.sqrt(n * p * (1 - p))
    z = mp.mpf(0) if size == 0 else mp.sign(d) * (size / sd if sd else mp.inf)
    sf = lambda u: mp.erfc(u / mp.sqrt(2)) / 2
    return {"less": sf(-z), "greater": sf(z), "two_sided": 2 * sf(abs(z))}[side]


def gen_htest_fits():
    def fsp(v):
        try:
            v = float(v)
        except Exception:
            return None
        return v if math.isfinite(v) else None

    a = [5.1, 4.9, 6.2, 5.5, 5.8, 6.0, 4.7, 5.3]
    b = [6.1, 5.9, 7.0, 6.5, 6.8, 7.2, 5.7, 6.3, 6.6]
    # b shifted down by 2.5: mean(a) ≫ mean(b), so `greater` is a far tail
    # (≈1e-8) and `less` near 1.
    b_far = [round(x - 2.5, 10) for x in b]
    # var(b_wide) = 25·var(b): F ≈ 0.04, so `less` is the small tail.
    b_wide = [round(5 * x, 10) for x in b]
    xa = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
    ya = [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]
    ya_neg = [-y for y in ya]

    # ---- one-sided and two-sided p of every t / F / correlation test ----
    cases = []          # (test, a, b, mu0, truth_fn(side), scipy_fn(side), r_func, r_args_fn(alt))
    def t_one(x, mu0):
        n = len(x); m, v = _h_mean(x), _h_var1(x)
        return (m - mu0) / mp.sqrt(v / n), mp.mpf(n - 1)
    def t_two(x, y, equal):
        nx, ny = len(x), len(y); mx, my, vx, vy = _h_mean(x), _h_mean(y), _h_var1(x), _h_var1(y)
        if equal:
            sp2 = ((nx - 1) * vx + (ny - 1) * vy) / (nx + ny - 2)
            return (mx - my) / mp.sqrt(sp2 * (mp.mpf(1) / nx + mp.mpf(1) / ny)), mp.mpf(nx + ny - 2)
        se2 = vx / nx + vy / ny
        df = se2 ** 2 / ((vx / nx) ** 2 / (nx - 1) + (vy / ny) ** 2 / (ny - 1))
        return (mx - my) / mp.sqrt(se2), df
    def t_cor(x, y):
        mx, my = _h_mean(x), _h_mean(y)
        sxy = mp.fsum([(mp.mpf(u) - mx) * (mp.mpf(w) - my) for u, w in zip(x, y)])
        sxx = mp.fsum([(mp.mpf(u) - mx) ** 2 for u in x]); syy = mp.fsum([(mp.mpf(w) - my) ** 2 for w in y])
        r = sxy / mp.sqrt(sxx * syy); df = mp.mpf(len(x) - 2)
        return r * mp.sqrt(df / (1 - r * r)), df
    SP = {"less": "less", "greater": "greater", "two_sided": "two-sided"}
    for (x, mu0) in [(a, 5.0), (a, 4.0)]:
        t, df = t_one(x, mu0)
        cases.append(("one", x, [], mu0, lambda s, t=t, df=df: _h_t_side(t, df, s),
                      lambda s, x=x, mu0=mu0: st.ttest_1samp(x, mu0, alternative=SP[s]).pvalue,
                      "ttest_one_alt", lambda alt, x=x, mu0=mu0: [alt, mu0] + x))
    for y in [b, b_far]:
        x8, y8 = a[:8], y[:8]
        d = [mp.mpf(u) - mp.mpf(w) for u, w in zip(x8, y8)]
        md = mp.fsum(d) / 8; vd = mp.fsum([(e - md) ** 2 for e in d]) / 7
        t, df = md / mp.sqrt(vd / 8), mp.mpf(7)
        cases.append(("paired", x8, y8, 0.0, lambda s, t=t, df=df: _h_t_side(t, df, s),
                      lambda s, x8=x8, y8=y8: st.ttest_rel(x8, y8, alternative=SP[s]).pvalue,
                      "ttest_paired_alt", lambda alt, x8=x8, y8=y8: [alt, 8, 8] + x8 + y8))
        for name, equal in [("student", True), ("welch", False)]:
            t, df = t_two(a, y, equal)
            cases.append((name, a, y, 0.0, lambda s, t=t, df=df: _h_t_side(t, df, s),
                          lambda s, y=y, equal=equal: st.ttest_ind(a, y, equal_var=equal, alternative=SP[s]).pvalue,
                          "ttest_two_alt", lambda alt, y=y, equal=equal: [alt, 1 if equal else 0, len(a), len(y)] + a + y))
    for y in [b, b_wide]:
        f = _h_var1(a) / _h_var1(y); d1, d2 = mp.mpf(len(a) - 1), mp.mpf(len(y) - 1)
        def sp_f(s, f=float(f), d1=len(a) - 1, d2=len(y) - 1):
            lo, hi = st.f.cdf(f, d1, d2), st.f.sf(f, d1, d2)
            return {"less": lo, "greater": hi, "two_sided": min(1.0, 2 * min(lo, hi))}[s]
        cases.append(("var", a, y, 0.0, lambda s, f=f, d1=d1, d2=d2: _h_f_side(f, d1, d2, s), sp_f,
                      "vartest_alt", lambda alt, y=y: [alt, len(a), len(y)] + a + y))
    for y in [ya, ya_neg]:
        t, df = t_cor(xa, y)
        cases.append(("cor", xa, y, 0.0, lambda s, t=t, df=df: _h_t_side(t, df, s),
                      lambda s, y=y: st.pearsonr(xa, y, alternative=SP[s]).pvalue,
                      "cor_alt", lambda alt, y=y: [alt, len(xa)] + xa + y))

    rows, rj = [], []
    for (test, x, y, mu0, truth_fn, sp_fn, rfunc, rargs) in cases:
        for alt, side in enumerate(SIDES):
            rows.append({"test": test, "a": x, "b": y, "mu0": mu0, "side": side,
                         "truth": truth_fn(side), "scipy": fsp(sp_fn(side))})
            rj.append({"func": rfunc, "args": [float(v) for v in rargs(alt)]})

    # ---- exact binomial test ----
    BINOM = [(7, 20, 0.5), (3, 20, 0.3), (15, 20, 0.3), (14, 20, 0.7), (5, 10, 0.5),
             (0, 10, 0.2), (10, 10, 0.2), (0, 10, 0.0), (3, 10, 0.0), (10, 10, 1.0),
             (4, 10, 1.0), (0, 1, 0.5), (1, 1, 0.5), (900, 1000, 0.95),
             (495000, 10**6, 0.5), (505500, 10**6, 0.5), (1000, 10**6, 0.0005),
             (30, 10**6, 1e-4), (999990, 10**6, 0.99999), (10**6, 10**6, 0.999999)]
    brows = []
    for (x, n, p0) in BINOM:
        for alt, side in enumerate(SIDES):
            tails = [st.binom.cdf(x, n, p0), st.binom.sf(x - 1, n, p0)]
            row = {"x": x, "n": n, "p0": p0, "side": side, "truth": _binom_truth(x, n, p0, side),
                   "scipy": float((tails + [min(1.0, 2 * min(tails))])[alt])}
            scores = _run_r([{"func": "prop_alt", "args": [float(alt), float(x), float(n), float(p0), float(c)]}
                             for c in (0, 1)]) if 0 < p0 < 1 else (None, None)
            for key, shift, r in zip(("wilson", "wilson_corr"), (mp.mpf(0), mp.mpf(1) / 2), scores):
                t = _score_truth(x, n, p0, side, shift)
                if r is not None and abs(mp.mpf(r) - t) > max(CONV_ABS, CONV_REL * abs(t)):
                    sys.exit(f"HTEST_BINOM GATE FAILED — no fixture written: {key} {x}/{n} {p0} {side} {r} {t}")
                row[key], row[key + "_r"] = float(t), r
            brows.append(row)
            rj.append({"func": "binom_alt", "args": [float(alt), float(x), float(n), float(p0)]})

    # ---- effect sizes: R effectsize where it has the kind, closed forms otherwise ----
    def J(df):
        df = mp.mpf(df)
        return mp.gamma(df / 2) / (mp.sqrt(df / 2) * mp.gamma((df - 1) / 2))
    ma, mb, va, vb = _h_mean(a), _h_mean(b), _h_var1(a), _h_var1(b)
    na, nb = len(a), len(b)
    sp2 = ((na - 1) * va + (nb - 1) * vb) / (na + nb - 2)
    d8 = [mp.mpf(u) - mp.mpf(w) for u, w in zip(a[:8], b[:8])]
    md8 = mp.fsum(d8) / 8; sd8 = mp.sqrt(mp.fsum([(e - md8) ** 2 for e in d8]) / 7)
    g1 = [89, 88, 97, 92]; g2 = [84, 79, 81, 83]; g3 = [91, 95, 94, 88]
    groups = [g1, g2, g3]; sizes = [len(g) for g in groups]; k = len(groups)
    gm = [_h_mean(g) for g in groups]; N = sum(sizes)
    grand = mp.fsum([s * m for s, m in zip(sizes, gm)]) / N
    ssb = mp.fsum([s * (m - grand) ** 2 for s, m in zip(sizes, gm)])
    ssw = mp.fsum([(s - 1) * _h_var1(g) for s, g in zip(sizes, groups)])
    msw = ssw / (N - k)
    obs = [16, 18, 16, 14, 12, 12]; exp = [16, 16, 16, 16, 12, 12]
    gof = mp.fsum([(mp.mpf(o) - e) ** 2 / e for o, e in zip(obs, exp)])
    t_c, df_c = t_cor(xa, ya); r_c = t_c / mp.sqrt(df_c + t_c ** 2)
    EFF = [  # (fit, kind, data, truth, R func + args or None)
        ("one", "HedgesG", {"a": a, "mu0": 5.0}, (ma - 5) / mp.sqrt(va) * J(na - 1), ("es_hedges_one", [5.0] + a)),
        ("one", "Unstandardised", {"a": a, "mu0": 5.0}, ma - 5, None),
        ("paired", "HedgesG", {"a": a[:8], "b": b[:8]}, md8 / sd8 * J(7), ("es_hedges_paired", [8, 8] + a[:8] + b[:8])),
        ("two", "HedgesG", {"a": a, "b": b}, (ma - mb) / mp.sqrt(sp2) * J(na + nb - 2), ("es_hedges_two", [na, nb] + a + b)),
        ("two", "GlassDeltaB", {"a": a, "b": b}, (ma - mb) / mp.sqrt(vb), ("es_glass_two", [na, nb] + a + b)),
        # Δ with control A: −glass_delta(b, a), the sd of a in the denominator.
        ("two", "GlassDeltaA", {"a": a, "b": b}, (ma - mb) / mp.sqrt(va), ("es_glass_two", [nb, na] + b + a)),
        ("two", "Unstandardised", {"a": a, "b": b}, ma - mb, None),
        ("var", "VarianceRatio", {"a": a, "b": b}, va / vb, None),
        ("groups", "OmegaSquared", {"groups": groups}, (ssb - (k - 1) * msw) / (ssb + ssw + msw),
         ("es_omega", [k] + sizes + g1 + g2 + g3)),
        ("cor", "RSquared", {"a": xa, "b": ya}, r_c ** 2, None),
        ("counts", "CohenW", {"observed": obs, "gof_expected": exp}, mp.sqrt(gof / sum(obs)),
         ("es_cohens_w", [len(obs)] + obs + exp)),
    ]
    erows = []
    for fit, kind, data, truth, rspec in EFF:
        erows.append({"fit": fit, "kind": kind, **data, "truth": truth, "scipy": None,
                      "r_index": None if rspec is None else len(rj)})
        if rspec is not None:
            rj.append({"func": rspec[0], "args": [float(v) for v in rspec[1]]})

    rv = _run_r(rj)
    for i, row in enumerate(rows):
        row["r"] = rv[i]
    for i, row in enumerate(brows):
        row["r"] = rv[len(rows) + i]
    for row in erows:
        idx = row.pop("r_index")
        row["r"] = None if idx is None else rv[idx]
    # Glass's Δ with control A is −glass_delta(b, a).
    for row in erows:
        if row["kind"] == "GlassDeltaA" and row["r"] is not None:
            row["r"] = -row["r"]

    # ---- cross-validation gate: every source within CONV_REL of mpmath ----
    failures = []
    for label, rr in [("sides", rows), ("binom", brows), ("effects", erows)]:
        for row in rr:
            t = row["truth"]
            floor = max(CONV_ABS, CONV_REL * abs(float(t)))
            for src in ("scipy", "r"):
                v = row[src]
                if v is not None and abs(mp.mpf(v) - t) > floor:
                    failures.append((label, {k_: row[k_] for k_ in row if k_ in ("test", "side", "x", "n", "p0", "fit", "kind")}, src, v, float(t)))
            if label == "effects" and row["kind"] in ("HedgesG", "GlassDeltaA", "GlassDeltaB", "OmegaSquared", "CohenW") and row["r"] is None:
                failures.append((label, row["kind"], "r", "missing", float(t)))
            if label != "effects" and row["r"] is None:
                failures.append((label, row.get("test", row.get("x")), "r", "missing", float(t)))
    if failures:
        print("\n*** HTEST_FITS CROSS-VALIDATION GATE FAILED — no fixtures written ***")
        for f_ in failures:
            print("  ", f_)
        sys.exit(1)

    def finish(rr):
        out = []
        for row in rr:
            t = row.pop("truth")
            rec = {k_: v for k_, v in row.items() if k_ not in ("scipy", "r")}
            rec["expected"] = float(t)
            rec["xcheck"] = _xc(t, row["scipy"], row["r"])
            out.append(rec)
        return out
    for name, rr in [("htest_sides", rows), ("htest_binom", brows), ("htest_effects", erows)]:
        with open(os.path.join(OUT, f"{name}.json"), "w") as f:
            json.dump({"cases": finish(rr)}, f, indent=0)
        print(f"wrote {name}.json ({len(rr)} rows)")


def gen_htest_prop_ci():
    """Clopper–Pearson interval: the p with P(X ≥ x) = α/2 and the p with
    P(X ≤ x) = α/2, by bisection on the binomial sum in mpmath. R as the
    cross-check: SciPy's Beta quantile is off by 5e-9 relative at n = 1e9.
    Wilson interval: the p with (x/n − p)² = z²·p(1 − p)/n, by bisection on each
    side of x/n; with continuity correction, the lower end at x − ½ and the upper
    at x + ½. R `prop.test` subtracts to get the ends, so it is compared with an
    absolute allowance of 1e-15."""
    def wilson(x, n, level, shift):
        z2 = 2 * mp.erfinv(mp.mpf(level))**2
        def end(x, out):                            # out = 0 or 1, the far side
            ph = near = mp.mpf(x) / n
            far = mp.mpf(out)
            for _ in range(250):
                mid = (near + far) / 2
                near, far = (mid, far) if (ph - mid)**2 <= z2 * mid * (1 - mid) / n else (near, mid)
            return far
        return (mp.mpf(0) if x == 0 else end(x - shift, 0)), (mp.mpf(1) if x == n else end(x + shift, 1))
    def at_most(k, n, p):                           # P(X ≤ k), summed over the shorter side
        if 2 * k > n:
            return 1 - at_most(n - k - 1, n, 1 - p)
        total = term = (1 - p)**n
        for i in range(k):
            term *= (n - i) * p / ((i + 1) * (1 - p))
            total += term
        return total
    def upper(x, n, tail):
        if x == n:
            return mp.mpf(1)
        lo, hi = mp.mpf(0), mp.mpf(1)
        for _ in range(150):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if at_most(x, n, mid) > tail else (lo, mid)
        return (lo + hi) / 2
    grid = [(x, n, level)
            for x, n in [(0, 1), (1, 1), (0, 10), (10, 10), (1, 20), (19, 20), (7, 20), (40, 100),
                         (0, 10**6), (3, 10**6), (3, 10**9), (10**9 - 3, 10**9)]
            for level in (1e-6, 0.5, 0.95, 0.99, 0.999999)]
    rv = _run_r([{"func": "binom_ci", "args": [end, x, n, level]} for x, n, level in grid for end in (1, 2)])
    rw = [_run_r([{"func": "wilson_ci", "args": [end, x, n, level, correct]} for x, n, level in grid for end in (1, 2)])
          for correct in (0, 1)]
    cases = []
    for i, (x, n, level) in enumerate(grid):
        w, wr = zip(*((wilson(x, n, level, mp.mpf(c) / 2), rw[c][2 * i:2 * i + 2]) for c in (0, 1)))
        for t, v in zip(w[0] + w[1], wr[0] + wr[1]):
            if v is None or abs(mp.mpf(v) - t) > CONV_REL * abs(t) + 1e-15:
                sys.exit(f"HTEST_PROP_CI GATE FAILED — no fixture written: wilson {x}/{n} {level} {wr} {w}")
        tail = (1 - mp.mpf(level)) / 2
        lo, hi = 1 - upper(n - x, n, tail), upper(x, n, tail)
        r = rv[2 * i:2 * i + 2]
        for t, v in zip((lo, hi), r):
            if v is None or abs(mp.mpf(v) - t) > CONV_REL * abs(t):
                sys.exit(f"HTEST_PROP_CI GATE FAILED — no fixture written: {x}/{n} {level} {r} {lo} {hi}")
        cases.append({"x": x, "n": n, "level": level, "lower": float(lo), "upper": float(hi), "r": r,
                      "wilson_lower": float(w[0][0]), "wilson_upper": float(w[0][1]), "wilson_r": wr[0],
                      "corrected_lower": float(w[1][0]), "corrected_upper": float(w[1][1]), "corrected_r": wr[1]})
    with open(os.path.join(OUT, "htest_prop_ci.json"), "w") as f:
        json.dump({"cases": cases}, f, indent=0)
    print(f"wrote htest_prop_ci.json ({len(cases)} rows)")


# ===========================================================================
# Area: htest_perm — permutation p-values of the htest fits. Writes only
# htest_perm.json. The published draw stream (Philox4x32-10 keyed by
# splitmix64(seed), stream `draw ^ tag`, Lemire bounded integers, Fisher–Yates)
# is re-implemented here from its definition and checked against the
# Random123 known answers and the crate's published pins, so every draw, and
# the p counted over the draws, is recomputed independently of the crate.
# Per-draw statistics are taken in mpmath (60 digits) or exact rationals
# (χ²); a mathematical tie with the observed statistic counts as ≥.
# ===========================================================================
_M32, _M64, _M128 = (1 << 32) - 1, (1 << 64) - 1, (1 << 128) - 1
_TAG_RESAMPLE, _TAG_SIGNFLIP = 0x5245_5341_4D50_4C45, 0x5349_474E_464C_4950


def _splitmix64(z):
    z = ((z ^ (z >> 30)) * 0xBF58_476D_1CE4_E5B9) & _M64
    z = ((z ^ (z >> 27)) * 0x94D0_49BB_1331_11EB) & _M64
    return z ^ (z >> 31)


def _philox4x32_10(ctr, key):
    """Random123 Philox4x32-10 block: round 0 with the key, rounds 1–9 bump it first."""
    def rnd(c, k):
        p0, p1 = 0xD251_1F53 * c[0], 0xCD9E_8D57 * c[2]
        return [(p1 >> 32) ^ c[1] ^ k[0], p1 & _M32, (p0 >> 32) ^ c[3] ^ k[1], p0 & _M32]
    k = list(key)
    c = rnd(list(ctr), k)
    for _ in range(9):
        k = [(k[0] + 0x9E37_79B9) & _M32, (k[1] + 0xBB67_AE85) & _M32]
        c = rnd(c, k)
    return c


class _Stream:
    """Word stream `draw ^ tag` of `seed`: block counter in counter words 0–1, the stream in 2–3."""
    def __init__(self, seed, draw, tag):
        k = _splitmix64(seed)
        self.key, self.ctr, self.buf = [k & _M32, k >> 32], ((draw ^ tag) & _M64) << 64, []

    def u32(self):
        if not self.buf:
            c = self.ctr
            self.buf = _philox4x32_10([(c >> s) & _M32 for s in (0, 32, 64, 96)], self.key)
            self.ctr = (c + 1) & _M128
        return self.buf.pop(0)

    def bounded(self, n):                           # Lemire (2019), rejection below 2^32 mod n
        m = self.u32() * n
        if (m & _M32) < n:
            t = (1 << 32) % n
            while (m & _M32) < t:
                m = self.u32() * n
        return m >> 32


def _gen_permutation(n, draw, seed):
    rng, out = _Stream(seed, draw, _TAG_RESAMPLE), list(range(n))
    for i in range(n - 1, 0, -1):
        j = rng.bounded(i + 1)
        out[i], out[j] = out[j], out[i]
    return out


def _gen_bootstrap(n, draw, seed):
    rng = _Stream(seed, draw, _TAG_RESAMPLE)
    return [rng.bounded(n) for _ in range(n)]


def _gen_signs(n, draw, seed):
    rng = _Stream(seed, draw, _TAG_SIGNFLIP)
    words = [rng.u32() for _ in range((n + 31) // 32)]
    return [-1.0 if (words[i // 32] >> (i & 31)) & 1 else 1.0 for i in range(n)]


def _draw_permutation(n, draw, seed):
    return list(range(n)) if draw == 0 else _gen_permutation(n, draw, seed)


def _draw_signs(n, draw, seed, exact):
    if exact:
        return [-1.0 if (draw >> i) & 1 else 1.0 for i in range(n)]
    return [1.0] * n if draw == 0 else _gen_signs(n, draw, seed)


def _check_stream():
    kat = [(([0, 0, 0, 0], [0, 0]), [0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8]),
           (([_M32] * 4, [_M32, _M32]), [0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD]),
           (([0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344], [0xA4093822, 0x299F31D0]),
            [0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1])]
    for (ctr, key), want in kat:
        assert _philox4x32_10(ctr, key) == want, "Philox KAT"
    # The crate's published pins (src/resample unit test `published_streams_known_answers`).
    assert _gen_permutation(10, 5, 77) == [2, 4, 5, 9, 3, 8, 7, 0, 1, 6]
    assert _gen_bootstrap(10, 5, 77) == [6, 1, 1, 0, 1, 6, 2, 6, 3, 5]
    assert _gen_signs(12, 5, 77) == [1., -1., 1., 1., -1., -1., -1., 1., 1., 1., -1., -1.]


def _hypergeometric(nn, kk, n, rng):
    """One hypergeometric draw by the rule of the crate's sampler, exact or in mpmath: the
    minority colour and the smaller sample; below sd 15 inversion in the order mode, +1, −1, +2, …;
    from there Stadlober's HRUA, whose squeezes only shorten the test `2·ln x ≤ ln f(k)/f(mode)`."""
    g, m = min(kk, nn - kk), min(n, nn - n)
    k = 0
    if g and m:
        mode = (m + 1) * (g + 1) // (nn + 2)
        var = Fraction((nn - m) * m * g * (nn - g), nn * nn * (nn - 1))
        if var < 225:
            w, end = rng.u32(), False
            u = Fraction(2 * w + 1, 2 ** 33)
            if (w + 2 ** 22) % 2 ** 32 < 2 ** 23:    # within 2^-10 of 0 or 1: a second word
                w = w << 32 | rng.u32()
                end = w >> 63 == 1
                u = Fraction(2 * ((_M64 - w) if end else w) + 1, 2 ** 65)
            f = lambda j: Fraction(math.comb(g, j) * math.comb(nn - g, m - j), math.comb(nn, m)) \
                if 0 <= j <= min(g, m) else Fraction(0)
            order = [mode] + [j for i in range(1, min(g, m) + 1) for j in (mode + i, mode - i)]
            u, s = 1 - u if end else u, Fraction(0)
            for j in order:
                s += f(j)
                if f(j) and s >= u:
                    k = j
                    break
        else:
            lf = lambda j: -mp.fsum(mp.loggamma(i + 1) for i in (j, g - j, m - j, nn - g - m + j))
            sd = mp.sqrt(mp.mpf(var.numerator) / var.denominator + mp.mpf(1) / 2)
            off = mp.mpf(1) / 2 - (mode - mp.mpf(g * m) / nn)
            d1, d2 = 2 * mp.sqrt(2 / mp.e), 3 - 2 * mp.sqrt(3 / mp.e)
            cap = min(m + 1, g + 1, mode + int(off + 16 * sd))
            while True:
                x, y = (mp.mpf(2 * rng.u32() + 1) / 2 ** 33 for _ in range(2))
                k = mode + int(mp.floor(off + (d1 * sd + d2) * (y - mp.mpf(1) / 2) / x))
                if 0 <= k < cap and 2 * mp.log(x) <= lf(k) - lf(mode):
                    break
    k = m - k if kk > nn - kk else k
    return k if n < nn - n else kk - k


def _random_table(table, draw, seed):
    """Draw `draw` ≥ 1 of the independence null: the cells row-major, each hypergeometric given
    those before it, both margins fixed."""
    rng, left, out = _Stream(seed, draw, _TAG_RESAMPLE), [sum(c) for c in zip(*table)], []
    for row in table:
        need, pool = sum(row), sum(left)
        for j, c in enumerate(left):
            x = _hypergeometric(pool, c, need, rng) if pool else 0
            out.append(x)
            pool, left[j], need = pool - c, c - x, need - x
    return out


def _p_t_one(z):
    n = len(z); m = mp.fsum(z) / n
    v = mp.fsum([(x - m) ** 2 for x in z]) / (n - 1)
    return m / mp.sqrt(v / n)


def _p_t_two(a, b, equal):
    na, nb = len(a), len(b); ma, mb = mp.fsum(a) / na, mp.fsum(b) / nb
    va = mp.fsum([(x - ma) ** 2 for x in a]) / (na - 1)
    vb = mp.fsum([(x - mb) ** 2 for x in b]) / (nb - 1)
    if equal:
        sp2 = ((na - 1) * va + (nb - 1) * vb) / (na + nb - 2)
        return (ma - mb) / mp.sqrt(sp2 * (mp.mpf(1) / na + mp.mpf(1) / nb))
    return (ma - mb) / mp.sqrt(va / na + vb / nb)


def _p_f(groups):
    sizes = [len(g) for g in groups]; N, k = sum(sizes), len(groups)
    means = [mp.fsum(g) / len(g) for g in groups]
    grand = mp.fsum([s * m for s, m in zip(sizes, means)]) / N
    ssb = mp.fsum([s * (m - grand) ** 2 for s, m in zip(sizes, means)])
    ssw = mp.fsum([mp.fsum([(x - m) ** 2 for x in g]) for g, m in zip(groups, means)])
    return (ssb / (k - 1)) / (ssw / (N - k))


def _p_t_cor(x, y):
    n = len(x); mx, my = mp.fsum(x) / n, mp.fsum(y) / n
    sxy = mp.fsum([(u - mx) * (w - my) for u, w in zip(x, y)])
    sxx = mp.fsum([(u - mx) ** 2 for u in x]); syy = mp.fsum([(w - my) ** 2 for w in y])
    r = sxy / mp.sqrt(sxx * syy)
    return r * mp.sqrt((n - 2) / (1 - r * r))


def _p_chi2(cells, cols):
    from fractions import Fraction
    rows = len(cells) // cols
    rt = [sum(cells[i * cols:(i + 1) * cols]) for i in range(rows)]
    ct = [sum(cells[j::cols]) for j in range(cols)]
    N = sum(rt); chi2 = Fraction(0)
    for i in range(rows):
        for j in range(cols):
            e = Fraction(rt[i] * ct[j], N)
            if e > 0:
                chi2 += (cells[i * cols + j] - e) ** 2 / e
    return chi2


def _perm_p(stats, side):
    """p = #{d : T_d ≥ T_0}/B and the largest T among draws 1..B−1, T oriented by
    `side`; values within 1e-40·max(1, |T_0|) of T_0 are ties (they differ only by
    the 60-digit rounding of mathematically equal statistics). Exact rationals
    compare exactly."""
    o = {"greater": lambda t: t, "less": lambda t: -t, "two_sided": abs}[side]
    ts = [o(t) for t in stats]
    t0 = ts[0]
    tol = 0 if not isinstance(t0, mp.mpf) else mp.mpf("1e-40") * max(1, abs(t0))
    # A NaN draw (no spread) counts as extreme and makes the largest +inf.
    count = sum(1 for t in ts if t != t or t >= t0 - tol)
    rest = ts[1:]
    if any(t != t for t in rest):
        return count / len(ts), math.inf
    return count / len(ts), (float(max(rest)) if rest else -math.inf)


def gen_htest_perm():
    _check_stream()
    streams = {
        "perm": [{"n": n, "draw": d, "seed": s, "out": _draw_permutation(n, d, s)}
                 for (n, d, s) in [(10, 0, 77), (10, 1, 77), (10, 5, 77), (10, 999, 77),
                                   (33, 2, _M64), (1, 3, 4)]],
        "signs": [{"n": n, "draw": d, "seed": s, "exact": e, "out": _draw_signs(n, d, s, e)}
                  for (n, d, s, e) in [(12, 0, 77, False), (12, 5, 77, False), (70, 3, 123456789, False),
                                       (6, 0, 1, True), (6, 1, 1, True), (6, 37, 1, True), (6, 63, 1, True)]],
    }

    SP = {"less": "less", "greater": "greater", "two_sided": "two-sided"}
    cases = []

    def sign_flip_case(test, x, mu0, n_perm, seed, a=None, b=None):
        y = [mp.mpf(v) - mp.mpf(mu0) for v in x]
        n = len(y)
        exact = n < 64 and 2 ** n <= n_perm
        B = 2 ** n if exact else n_perm
        stats = [_p_t_one([s * v for s, v in zip(_draw_signs(n, d, seed, exact), y)]) for d in range(B)]
        if exact:
            assert len({abs(v) for v in y}) == n, "scipy agrees with |T| only without tied |x|"
        for side in SIDES:
            p, null_max = _perm_p(stats, side)
            row = {"test": test, "a": a if a is not None else x, "b": b or [], "mu0": mu0,
                   "side": side, "n_perm": n_perm, "seed": seed, "n_draws": B, "exact": exact,
                   "expected": p, "null_max": null_max, "scipy": None}
            if exact:
                xs = np.array([float(v) for v in y])
                def tstat(z, axis):
                    m = z.mean(axis=axis); sd = z.std(axis=axis, ddof=1)
                    return m / (sd / np.sqrt(z.shape[axis]))
                res = st.permutation_test((xs,), tstat, permutation_type="samples",
                                          alternative=SP[side], n_resamples=np.inf, vectorized=True)
                row["scipy"] = float(res.pvalue)
            cases.append(row)

    def shuffle_case(test, pooled_units, n_perm, seed, stat, data, extra=None):
        B = n_perm
        stats = [stat(_draw_permutation(pooled_units, d, seed)) for d in range(B)]
        sides = ["two_sided"] if test == "groups" else SIDES
        for side in sides:
            p, null_max = _perm_p(stats, side)
            cases.append({"test": test, **data, "side": side, "n_perm": n_perm, "seed": seed,
                          "n_draws": B, "exact": False, "expected": p,
                          "null_max": None if null_max == math.inf else null_max,
                          "failed": sum(1 for t in stats[1:] if t != t),
                          "scipy": None, **(extra or {})})

    # Data are full-precision normal draws: short decimals make distinct draws
    # tie in decimal arithmetic (1.46 + 0.62 = 2.08) but not in binary, which
    # leaves such near-ties to rounding. Only the ties the draw rules create
    # exactly (the identity, the full sign flip, a regrouping or relabelling of
    # the observed split) remain, and those both sides count.
    rng = np.random.default_rng(20261205)
    def normals(n, mean=0.0, sd=1.0):
        return [float(v) for v in rng.normal(mean, sd, n)]

    # ---- sign flips: one-sample and paired, enumerated and random ----
    x1 = normals(10, 0.4)
    sign_flip_case("one", x1, 0.0, 2000, 1)
    sign_flip_case("one", x1, 0.25, 2000, 1)
    pa = normals(9, 10.0); pb = [u - 0.3 + w for u, w in zip(pa, normals(9))]
    sign_flip_case("paired", [u - w for u, w in zip(pa, pb)], 0.0, 600, 2, a=pa, b=pb)
    sign_flip_case("one", normals(12, 0.5), 0.0, 999, 11)

    # ---- label shuffles ----
    def two_case(a, b, equal, n_perm, seed):
        A, Bv = [mp.mpf(v) for v in a], [mp.mpf(v) for v in b]
        pool, na = A + Bv, len(A)
        def stat(idx):
            s = [pool[i] for i in idx]
            return _p_t_two(s[:na], s[na:], equal)
        shuffle_case("two", len(pool), n_perm, seed, stat,
                     {"a": a, "b": b, "var": "equal" if equal else "welch"})
    a7, b9 = normals(7, 5.3, 0.6), normals(9, 6.0, 1.2)
    two_case(a7, b9, True, 2000, 3)
    two_case(a7, b9, False, 2000, 3)
    # Equal sizes: about 1 draw in 35 regroups the observed split or swaps it.
    two_case(normals(4, 4.0), normals(4, 5.5), True, 500, 8)

    xa = normals(11); ya = [0.6 * u + v for u, v in zip(xa, normals(11))]
    X, Y = [mp.mpf(v) for v in xa], [mp.mpf(v) for v in ya]
    shuffle_case("cor", len(Y), 2000, 5, lambda idx: _p_t_cor(X, [Y[i] for i in idx]),
                 {"a": xa, "b": ya})

    def groups_case(groups, n_perm, seed):
        pool = [mp.mpf(v) for g in groups for v in g]
        sizes = [len(g) for g in groups]
        def stat(idx):
            s, out, o = [pool[i] for i in idx], [], 0
            for z in sizes:
                out.append(s[o:o + z]); o += z
            return _p_f(out)
        shuffle_case("groups", len(pool), n_perm, seed, stat, {"groups": groups})
    # Equal sizes 3, 3, 3: about 1 draw in 280 relabels the observed partition.
    groups_case([normals(3, 1.0), normals(3, 1.8), normals(3, 1.3)], 2000, 6)
    groups_case([normals(5, 3.0, 0.6), normals(4, 3.8, 0.4), normals(6, 3.4, 0.5)], 2000, 7)

    def table_case(table, n_perm, seed):
        cols = len(table[0]); cells = [c for r in table for c in r]
        stats = [_p_chi2(cells, cols)] + [_p_chi2(_random_table(table, d, seed), cols) for d in range(1, n_perm)]
        p, null_max = _perm_p(stats, "two_sided")
        cases.append({"test": "table", "table": table, "side": "two_sided", "n_perm": n_perm, "seed": seed,
                      "n_draws": n_perm, "exact": False, "expected": p, "null_max": null_max,
                      "failed": 0, "scipy": None})
    table_case([[3, 1, 4], [1, 5, 2]], 2000, 9)
    table_case([[5, 1], [2, 6]], 2000, 10)
    # Cells drawn by rejection (sd above 15), and some by either method.
    table_case([[5100, 4900], [4950, 5150]], 2000, 12)
    table_case([[2000, 1500, 30], [1900, 1650, 25], [40, 35, 2]], 2000, 13)

    def ranksum_case(a, b, n_perm, seed):
        pool = a + b
        # Midranks as exact rationals; U_A − nA·nB/2 of each draw.
        ranks = [Fraction(sum(1 for y in pool if y < x) * 2 + sum(1 for y in pool if y == x) + 1, 2)
                 for x in pool]
        na, nb = len(a), len(b)
        shift = Fraction(na * (na + 1) + na * nb, 2)
        def stat(idx):
            return sum(ranks[i] for i in idx[:na]) - shift
        shuffle_case("ranksum", len(pool), n_perm, seed, stat, {"a": a, "b": b})
    ranksum_case(normals(5), normals(7, 0.8), 999, 7)
    ranksum_case([float(v) for v in rng.integers(0, 40, 300)],
                 [float(v) for v in rng.integers(2, 45, 400)], 999, 7)

    def bm_case(a, b, n_perm, seed):
        pool = a + b
        def stat(idx):
            s = [pool[i] for i in idx]
            t, _, p_hat, _ = _bm_truth(s[:len(a)], s[len(a):])
            if t is not None:
                return t
            # Both variances 0: ±∞ for a separated split, 0/0 for an all-tied one.
            return mp.inf if p_hat == 1 else -mp.inf if p_hat == 0 else mp.nan
        shuffle_case("bm", len(pool), n_perm, seed, stat, {"a": a, "b": b})
    bm_case(normals(8), normals(9, 0.4), 999, 11)
    # The splits {1, 1, 1} | {2, 2, 2} and the reverse are separated: those draws are ±∞.
    bm_case([1.0, 1.0, 2.0], [1.0, 2.0, 2.0], 20, 3)

    def ks2_case(a, b, n_perm, seed):
        # The null holds the side's own statistic (exact rationals), tested upward.
        pool, na = a + b, len(a)
        draws = [_draw_permutation(len(pool), d, seed) for d in range(n_perm)]
        for side in SIDES:
            stats = [Fraction(_ks2_dmn([pool[i] for i in idx[:na]], [pool[i] for i in idx[na:]], side),
                              na * len(b)) for idx in draws]
            p, null_max = _perm_p(stats, "greater")
            cases.append({"test": "ks2", "a": a, "b": b, "side": side, "n_perm": n_perm,
                          "seed": seed, "n_draws": n_perm, "exact": False, "expected": p,
                          "null_max": null_max, "failed": 0, "scipy": None})
    ks2_case([float(v) for v in rng.integers(0, 6, 10)], [float(v) for v in rng.integers(1, 8, 12)], 999, 5)

    def rank_cor_cases(a, b, n_perm, seed):
        # Doubled midranks; S over all pairs of the re-paired sample.
        ra, rb = ([2 * sum(y < x for y in v) + sum(y == x for y in v) for x in v] for v in (a, b))
        n = len(a)
        def s_stat(idx):
            y = [rb[i] for i in idx]
            return sum(((ra[i] > ra[k]) - (ra[i] < ra[k])) * ((y[i] > y[k]) - (y[i] < y[k]))
                       for i in range(n) for k in range(i))
        shuffle_case("spearman", n, n_perm, seed, lambda idx: _p_t_cor(ra, [rb[i] for i in idx]), {"a": a, "b": b})
        shuffle_case("kendall", n, n_perm, seed, s_stat, {"a": a, "b": b})
    xr = normals(11)
    rank_cor_cases(xr, [0.5 * u + v for u, v in zip(xr, normals(11))], 999, 13)
    # Ties within both samples and joint ones.
    xt = [float(v) for v in rng.integers(0, 6, 20)]
    rank_cor_cases(xt, [float(u + v) for u, v in zip(xt, rng.integers(0, 9, 20))], 999, 14)

    failures = [(c["test"], c["side"], c["expected"], c["scipy"]) for c in cases
                if c["scipy"] is not None and abs(c["scipy"] - c["expected"]) > 1e-12]
    if failures:
        print("\n*** HTEST_PERM SCIPY GATE FAILED — no fixture written ***")
        for f_ in failures:
            print("  ", f_)
        sys.exit(1)
    with open(os.path.join(OUT, "htest_perm.json"), "w") as f:
        json.dump({"streams": streams, "cases": cases}, f, indent=0)
    print(f"wrote htest_perm.json ({len(cases)} cases)")


# ===========================================================================
# Area: htest_rank — the rank tests. One section per test; each writes its own
# fixture. Truth is from the definition: exact counts in Python integers (the
# Gaussian binomial), the normal p at 50 digits in mpmath. R and scipy are
# cross-checks at CONV_REL.
# ===========================================================================
def _qbinom_counts(m, n):
    """Counts of each value of U for sizes m, n: coefficients of the Gaussian
    binomial [m+n choose m]_q, in exact integers."""
    k, lo = max(m, n), min(m, n)
    c = [1] + [0] * (m * n)
    for i in range(1, lo + 1):
        for j in range(m * n, k + i - 1, -1):
            c[j] -= c[j - k - i]
        for j in range(i, m * n + 1):
            c[j] += c[j - i]
    return c


def _u_pairs(a, b):
    """2·U of A from the definition: 2·#{a > b} + #{a = b}."""
    return sum(2 * (x > y) + (x == y) for x in a for y in b)


def _tied_u_cdf(sizes, m, u2):
    """P(2U <= u2) for A a random choice of m of the pooled values, whose tie
    groups in ascending order have these sizes: walks up the groups, where taking
    j of t values adds j*(2*(values of B below) + t - j) to 2U. Positive terms only,
    in numpy's long double."""
    n = sum(sizes) - m
    rows, seen = {0: np.ones(1, np.longdouble)}, 0
    for t in sizes:
        new, left = {}, m + n - seen - t
        for k, row in rows.items():
            below = seen - k
            for j in range(max(0, t - (n - below), m - k - left), min(t, m - k) + 1):
                shift = j * (2 * below + t - j)
                size = min(len(row) + shift, u2 + 1)
                if size <= shift:
                    continue
                old = new.get(k + j, np.zeros(0, np.longdouble))
                if len(old) < size:
                    old = np.concatenate([old, np.zeros(size - len(old), np.longdouble)])
                old[shift:size] += np.longdouble(math.comb(t, j)) * row[:size - shift]
                new[k + j] = old
        rows, seen = new, seen + t
    return mp.mpf(np.format_float_scientific(rows[m].sum())) / math.comb(m + n, m)


def _ranksum_truth(a, b, side):
    """2U of A, U, whether a value is tied, and the exact p."""
    na, nb = len(a), len(b)
    u2 = _u_pairs(a, b)
    pooled = a + b
    sizes = [pooled.count(v) for v in sorted(set(pooled))]
    tied = max(sizes) > 1
    if len(sizes) == 1:
        return u2, u2 / 2, tied, mp.mpf("nan")
    if tied:
        lo = _tied_u_cdf(sizes, na, u2)
        hi = _tied_u_cdf(sizes[::-1], na, 2 * na * nb - u2)
    else:
        c = _qbinom_counts(na, nb)
        tot = sum(c)
        lo, hi = mp.mpf(sum(c[:u2 // 2 + 1])) / tot, mp.mpf(sum(c[u2 // 2:])) / tot
    p = {"less": lo, "greater": hi, "two_sided": min(1, 2 * min(lo, hi))}[side]
    return u2, u2 / 2, tied, p


def gen_htest_rank():
    mp.mp.dps = 50
    rng = np.random.default_rng(20261214)
    def normals(n, mean=0.0):
        return [float(v) for v in rng.normal(mean, 1.0, n)]
    def ties(n, hi):
        return [float(v) for v in rng.integers(0, hi, n)]

    a49, b30 = normals(49), normals(30, 0.3)
    b30_tie = list(b30); b30_tie[0] = a49[0]
    cases = [
        (normals(5), normals(7, 0.8)),
        (a49, b30),
        (normals(50), normals(30, 0.3)),
        (a49, b30_tie),
        ([1.0] * 8, [1.0] * 8),
        ([float(v) for v in range(100, 120)], [float(v) for v in range(20)]),
        ([float(v) for v in range(50, 99)], [float(v) for v in range(1, 50)]),
        (ties(300, 40)[:60], [float(v) + 0.0 for v in rng.integers(2, 45, 400)][:80]),
        (normals(100), normals(5, 1.0)),
        (normals(60), normals(55, 0.5)),
    ]

    jobs, rows = [], []
    for a, b in cases:
        for side in SIDES:
            u2, u, tied, p = _ranksum_truth(a, b, side)
            alt = SIDES.index(side)
            jobs.append({"func": "wilcox_alt", "args": [alt, int(not mp.isnan(p)), len(a)] + a + b})
            alts = {"less": "less", "greater": "greater", "two_sided": "two-sided"}[side]
            # SciPy's exact p ignores ties.
            sp = None if tied else float(st.mannwhitneyu(a, b, alternative=alts, method="exact").pvalue)
            rows.append({"a": a, "b": b, "side": side, "u": u, "tied": tied,
                         "p": float(p), "scipy_p": sp, "_truth": p})
    # The R statistic is W = U of A.
    stat_jobs = [{"func": "wilcox_stat", "args": [len(a), *a, *b]} for a, b in cases]
    rv = _run_r(jobs + stat_jobs)
    for row, r in zip(rows, rv):
        row["r_p"] = r
    stat_r = rv[len(jobs):]

    effects, ejobs = [], []
    for idx in (0, 3, 7):
        a, b = cases[idx]
        u2 = _u_pairs(a, b)
        pairs = len(a) * len(b)
        effects.append({"a": a, "b": b, "ps": float(Fraction(u2, 2 * pairs)),
                        "rb": float(Fraction(u2 - pairs, pairs))})
        ejobs.append({"func": "p_superiority", "args": [len(a), *a, *b]})
        ejobs.append({"func": "rank_biserial", "args": [len(a), *a, *b]})
    ev = _run_r(ejobs)
    for i, e in enumerate(effects):
        e["r_ps"], e["r_rb"] = ev[2 * i], ev[2 * i + 1]

    failures = []
    for row in rows:
        t = row["_truth"]
        all_tied = math.isnan(float(t))
        for src in ("scipy_p", "r_p"):
            v = row[src]
            if all_tied:
                if row["side"] == "two_sided" and v is not None:
                    failures.append((row["side"], src, v, "expected NaN"))
                continue
            if src == "scipy_p" and row["tied"]:
                continue
            if v is None or abs(mp.mpf(v) - t) > CONV_REL * abs(t):
                failures.append((len(row["a"]), len(row["b"]), row["side"], src, v, float(t)))
    for (a, b), r in zip(cases, stat_r):
        if abs(r - _u_pairs(a, b) / 2) > 0:
            failures.append(("U", len(a), len(b), r))
    for e in effects:
        for k, rk in (("ps", "r_ps"), ("rb", "r_rb")):
            if e[rk] is None or abs(e[rk] - e[k]) > 1e-12 * max(1.0, abs(e[k])):
                failures.append(("effect", k, e[k], e[rk]))
    if failures:
        print("\n*** HTEST_RANK GATE FAILED — no fixture written ***")
        for f_ in failures:
            print("  ", f_)
        sys.exit(1)
    # Without ties the two-sided p is the exact null, checked in tests/accuracy.rs
    # (mannwhitney.sf); the one-sided rows stay, for the side mapping.
    rows = [row for row in rows if row["tied"] or row["side"] != "two_sided"]
    for row in rows:
        row.pop("_truth")
        if math.isnan(row["p"]):
            row["p"] = None
    with open(os.path.join(OUT, "htest_ranksum.json"), "w") as f:
        json.dump({"rows": rows, "effects": effects}, f, indent=0)
    print(f"wrote htest_ranksum.json ({len(rows)} rows, {len(effects)} effects)")


def _bm_truth(a, b):
    """Brunner–Munzel (2000) from the definition with exact midranks: (stat, df,
    p_hat, se) in mpmath, the first, second and fourth None where both rank
    variances are 0."""
    na, nb = len(a), len(b)
    def mid(x, pool):
        return Fraction(2 * sum(1 for y in pool if y < x) + sum(1 for y in pool if y == x) + 1, 2)
    pool = a + b
    xa = [mid(x, pool) - mid(x, a) for x in a]
    xb = [mid(x, pool) - mid(x, b) for x in b]
    ma, mb = sum(xa) / na, sum(xb) / nb
    p_hat = mp.mpf(ma.numerator) / ma.denominator / nb
    if len(set(xa)) == 1 and len(set(xb)) == 1:
        return None, None, p_hat, None
    sa = mp.mpf(sum((v - ma) ** 2 for v in xa).numerator) / sum((v - ma) ** 2 for v in xa).denominator / (na - 1)
    sb = mp.mpf(sum((v - mb) ** 2 for v in xb).numerator) / sum((v - mb) ** 2 for v in xb).denominator / (nb - 1)
    N = na + nb
    diff = (ma + Fraction(na + 1, 2)) - (mb + Fraction(nb + 1, 2))
    va, vb = na * sa, nb * sb
    stat = na * nb * mp.mpf(diff.numerator) / diff.denominator / (N * mp.sqrt(va + vb))
    df = (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1))
    se = mp.sqrt(sa / (na * nb ** 2) + sb / (na ** 2 * nb))
    return stat, df, p_hat, se


def gen_htest_bm():
    mp.mp.dps = 50
    rng = np.random.default_rng(20261215)
    def normals(n, mean=0.0):
        return [float(v) for v in rng.normal(mean, 1.0, n)]
    cases = [
        (normals(8), normals(9, 0.4)),
        ([float(v) for v in rng.integers(0, 12, 15)], [float(v) for v in rng.integers(2, 14, 12)]),
        (normals(30), normals(40, 0.3)),
        (normals(1000), normals(800, 0.1)),
        ([float(v) for v in range(6, 11)], [float(v) for v in range(1, 6)]),
        ([float(v) for v in range(1, 6)], [float(v) for v in range(6, 11)]),
        ([2.0] * 6, [2.0] * 6),
    ]
    # R's side codes: its less/greater are this crate's greater/less.
    r_side = {"less": "greater", "greater": "less", "two_sided": "two_sided"}
    jobs, rows = [], []
    for a, b in cases:
        stat, df, p_hat, se = _bm_truth(a, b)
        if stat is None:
            ci = (None, None)
        else:
            h = _h_t_crit(0.95, df) * se
            ci = (max(mp.mpf(0), p_hat - h), min(mp.mpf(1), p_hat + h))
        for side in SIDES:
            p = None if stat is None else _h_t_side(stat, df, side)
            jobs.append({"func": "bm_alt", "args": [SIDES.index(r_side[side]), len(a)] + a + b})
            sp = None
            if stat is not None:
                alts = {"less": "less", "greater": "greater", "two_sided": "two-sided"}[side]
                sp = float(st.brunnermunzel(a, b, alternative=alts).pvalue)
            rows.append({"a": a, "b": b, "side": side,
                         "stat": None if stat is None else float(stat),
                         "df": None if df is None else float(df),
                         "p": None if p is None else float(p), "p_hat": float(p_hat),
                         "ci_lo": None if ci[0] is None else float(ci[0]),
                         "ci_hi": None if ci[1] is None else float(ci[1]),
                         "scipy_p": None if sp is None or math.isnan(sp) else sp, "_p": p, "_ci": ci})
    ci_jobs = [{"func": f, "args": [len(a)] + a + b} for a, b in cases for f in ("bm_ci_lo", "bm_ci_hi")]
    rv = _run_r(jobs + ci_jobs)
    for row, r in zip(rows, rv):
        row["r_p"] = r
    rci = rv[len(jobs):]
    for i, row in enumerate(rows):
        row["r_ci_lo"], row["r_ci_hi"] = rci[2 * (i // 3)], rci[2 * (i // 3) + 1]
    failures = []
    def bad(v, t):
        return v is None or abs(mp.mpf(v) - t) > CONV_REL * abs(t)
    for row in rows:
        t = row["_p"]
        if t is None:
            continue
        for src in ("scipy_p", "r_p"):
            if bad(row[src], t):
                failures.append((len(row["a"]), len(row["b"]), row["side"], src, row[src], float(t)))
        # R's CI is unclipped: gated where the truth is strictly inside [0, 1].
        for src, k in (("r_ci_lo", 0), ("r_ci_hi", 1)):
            tc = row["_ci"][k]
            if 0 < tc < 1 and bad(row[src], tc):
                failures.append((len(row["a"]), len(row["b"]), src, row[src], float(tc)))
    if failures:
        print("\n*** HTEST_BM GATE FAILED — no fixture written ***")
        for f_ in failures:
            print("  ", f_)
        sys.exit(1)
    for row in rows:
        row.pop("_p"); row.pop("_ci")
        for k in ("r_p", "r_ci_lo", "r_ci_hi"):
            if row["stat"] is None:
                row[k] = None
    with open(os.path.join(OUT, "htest_bm.json"), "w") as f:
        json.dump({"rows": rows}, f, indent=0)
    print(f"wrote htest_bm.json ({len(rows)} rows)")


def _ks2_dmn(a, b, side):
    """m·n times D⁺, D⁻ or D from the ECDF definition, compared at every
    distinct pooled value (exact integers)."""
    m, n = len(a), len(b)
    sa, sb = sorted(a), sorted(b)
    diffs = [n * bisect_right(sa, v) - m * bisect_right(sb, v) for v in set(a + b)]
    return {"greater": max(diffs), "less": max(-d for d in diffs),
            "two_sided": max(abs(d) for d in diffs)}[side]


def _ks2_exact(a, b, side, dmn):
    """P(m·n·D ≥ dmn) exactly: the share of the C(m+n, m) lattice paths that touch
    a violating point at a tie-group end, counted in Python integers."""
    m, n = len(a), len(b)
    pool = sorted(a + b)
    ends = {k + 1 for k in range(len(pool)) if k + 1 == len(pool) or pool[k] != pool[k + 1]}
    def hit(i, j):
        d = i * n - j * m
        return (i + j) in ends and {"greater": d, "less": -d, "two_sided": abs(d)}[side] >= dmn
    c = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        for j in range(n + 1):
            if hit(i, j):
                c[i][j] = math.comb(i + j, i)
            elif i + j:
                c[i][j] = (c[i - 1][j] if i else 0) + (c[i][j - 1] if j else 0)
    return Fraction(c[m][n], math.comb(m + n, m))


def _ks2_large_rows():
    """Large samples without ties, a = step_a·i and b = step_b·j + ½ + shift, p from
    R's exact count: a smaller sample below `ROUGH_SIZE` of src/htest/ks/two_sample.rs,
    a cost below `WALK_MAX`, and one above it, where the crate takes its large-sample
    form."""
    rows, jobs = [], []
    for m, n, step_a, step_b, shift, side, exact in [
        (300, 40_000, 400, 3, 9000, "two_sided", True),
        (300, 40_000, 400, 3, 7500, "greater", True),
        (40_000, 300, 3, 400, -7500, "less", True),
        (3000, 200_000, 200, 3, 15_000, "two_sided", True),
        (3000, 200_000, 200, 3, 12_000, "greater", True),
        (20_000, 30_000, 3, 2, 800, "two_sided", True),
        (20_000, 30_000, 3, 2, -700, "less", True),
        (60_000, 90_000, 3, 2, 1300, "two_sided", False),
    ]:
        a = [float(step_a * i) for i in range(m)]
        b = [step_b * j + 0.5 + shift for j in range(n)]
        d = float(Fraction(_ks2_dmn(a, b, side), m * n))
        rows.append({"m": m, "n": n, "step_a": step_a, "step_b": step_b, "shift": shift,
                     "side": side, "d": d, "exact": exact})
        jobs += [{"func": "ks2_steps", "args": [SIDES.index(side), what, m, n, step_a, step_b, shift]} for what in (0, 1)]
    rv = _run_r(jobs)
    for row, r_d, p in zip(rows, rv[::2], rv[1::2]):
        if p is None or r_d is None or abs(r_d - row["d"]) > 1e-12:
            sys.exit(f"htest_ks2, large: R gives D = {r_d}, p = {p} for D = {row['d']}")
        row["p"] = p
    return rows


def _ks2_tied_rows():
    """Large samples with ties as counts per level, p from R's exact count: six
    pairs below `WALK_MAX` of src/htest/ks/two_sample.rs, where the crate is exact
    too, and one side each of two pairs above it, where it takes its large-sample
    form."""
    def pair(m, n, shares, c):
        # B's shares against A's go up, down and up again: D⁺ and D⁻ are both near c/(3π).
        k, total = len(shares), math.fsum(shares)
        at = [(math.fsum(shares[:i]) + shares[i] / 2) / total for i in range(k)]
        tilt = [s * (1 + c * math.cos(3 * math.pi * x)) for s, x in zip(shares, at)]
        def counts(size, w):
            ends = [round(size * math.fsum(w[:i + 1]) / math.fsum(w)) for i in range(k)]
            return [b - a for a, b in zip([0] + ends, ends)]
        return counts(m, shares), counts(n, tilt)
    lopsided = [1.0] * 100 + [1600.0] + [1.0] * 300
    pairs = [
        (SIDES, True, *pair(10_000, 8000, [1.0] * 5, 0.2)),
        (SIDES, True, *pair(3000, 5000, [1.0] * 100, 0.25)),
        (SIDES, True, *pair(300, 5000, [1.0, 1.0, 36.0, 1.0, 1.0], 0.5)),
        (SIDES, True, *pair(30_000, 30_000, [1.0] * 100, 0.1)),
        (SIDES, True, *pair(25_000, 40_000, [1.0] * 300, 0.1)),
        # D⁺ is 0 here and R's comes out just above it, so its p is that of the next value.
        (["less", "two_sided"], True, *pair(100_000, 20_000, lopsided, 0.11)),
        (["less"], False, *pair(90_000, 90_000, [1.0] * 300, 0.06)),
        (["two_sided"], False, *pair(1_000_000, 6000, [1.0] * 400, 0.17)),
    ]
    rows, jobs = [], []
    for sides, exact, ca, cb in pairs:
        a = [float(i) for i, c in enumerate(ca) for _ in range(c)]
        b = [float(i) for i, c in enumerate(cb) for _ in range(c)]
        for side in sides:
            d = float(Fraction(_ks2_dmn(a, b, side), len(a) * len(b)))
            rows.append({"ca": ca, "cb": cb, "side": side, "d": d, "exact": exact})
            jobs += [{"func": "ks2_counts", "args": [SIDES.index(side), what, len(ca)] + ca + cb} for what in (0, 1)]
    rv = _run_r(jobs)
    for row, r_d, p in zip(rows, rv[::2], rv[1::2]):
        if p is None or r_d is None or abs(r_d - row["d"]) > 1e-12:
            sys.exit(f"htest_ks2, tied: R gives D = {r_d}, p = {p} for D = {row['d']}")
        row["p"] = p
    return rows


def gen_htest_ks2():
    mp.mp.dps = 50
    rng = np.random.default_rng(20261217)
    def normals(n, mean=0.0):
        return [float(v) for v in rng.normal(mean, 1.0, n)]
    def ints(n, lo, hi):
        return [float(v) for v in rng.integers(lo, hi, n)]
    cases = [
        (normals(5), normals(6, 0.8)),
        (ints(10, 0, 6), ints(12, 1, 8)),
        (normals(99), normals(101, 0.3)),
        (ints(99, 0, 25), ints(101, 2, 28)),
        (normals(100), normals(100, 0.25)),
        (ints(100, 0, 30), ints(100, 1, 32)),
        (normals(500), normals(700, 0.1)),
        ([1.0] * 8, [1.0] * 8),
        # Ties with B shifted below A, so the exact `less` side has p well below 1.
        (ints(10, 1, 8), ints(12, 0, 6)),
        (ints(99, 2, 28), ints(101, 0, 25)),
    ]
    # B = 0, 1, …, nB − 1, stored as nB alone: a small or medium A on both sides
    # of the exact rule, half of them tied with B.
    def among(n, size, lo, hi, tied):
        v = rng.uniform(lo * n, hi * n, size)
        return [float(math.floor(x)) + (0.0 if tied else 0.5) for x in v]
    grids = [
        ([4801.5, 4900.5], 4999),
        ([4801.5, 4900.5], 5000),
        (among(2000, 5, 0.5, 1.0, False), 2000),
        (among(50001, 20, 0.0, 0.8, True), 50001),
        (among(25000, 40, 0.2, 1.0, False), 25000),
        (among(47620, 21, 0.3, 1.0, False), 47620),
        (among(25001, 40, 0.0, 0.85, True), 25001),
        # nA·nB·N just below and just above 6.25e10, without ties.
        (among(39508, 40, 0.2, 1.0, False), 39508),
        (among(39509, 40, 0.2, 1.0, False), 39509),
    ]
    cases = [(a, b, None) for a, b in cases]
    cases += [(a, [float(v) for v in range(nb)], nb) for a, nb in grids]
    jobs, rows = [], []
    for a, b, nb in cases:
        m, n = len(a), len(b)
        tied = len(set(a + b)) < m + n
        for side in SIDES:
            dmn = _ks2_dmn(a, b, side)
            alts = {"less": "less", "greater": "greater", "two_sided": "two-sided"}[side]
            fr = _ks2_exact(a, b, side, dmn)
            p = mp.mpf(fr.numerator) / fr.denominator
            alt = SIDES.index(side)
            jobs.append({"func": "ks2_alt", "args": [alt, 1, m] + a + b})
            jobs.append({"func": "ks2_stat", "args": [alt, m] + a + b})
            sp = None
            if not tied:
                # One-sided at 500 × 700 SciPy's path counts overflow and it warns
                # and returns the limit instead: no cross-check there.
                with warnings.catch_warnings():
                    warnings.simplefilter("error", RuntimeWarning)
                    try:
                        sp = float(st.ks_2samp(a, b, alternative=alts, method="exact").pvalue)
                    except RuntimeWarning:
                        pass
            row = {"a": a, "b": b} if nb is None else {"a": a, "nb": nb}
            rows.append({**row, "side": side, "d": float(Fraction(dmn, m * n)),
                         "p": float(p), "scipy_p": sp, "_p": p, "_n": n})
    rv = _run_r(jobs)
    failures = []
    for i, row in enumerate(rows):
        row["r_p"], r_d = rv[2 * i], rv[2 * i + 1]
        t = row.pop("_p")
        m, n = len(row["a"]), row.pop("_n")
        for src in ("r_p", "scipy_p"):
            v = row[src]
            if (src == "r_p" or v is not None) and (v is None or abs(mp.mpf(v) - t) > CONV_REL * abs(t)):
                failures.append((m, n, row["side"], src, v, float(t)))
        if r_d is None or abs(r_d - row["d"]) > 1e-12:
            failures.append((m, n, row["side"], "r_d", r_d, row["d"]))
    if failures:
        print("\n*** HTEST_KS2 GATE FAILED — no fixture written ***")
        for f_ in failures:
            print("  ", f_)
        sys.exit(1)
    tied_rows, large_rows = _ks2_tied_rows(), _ks2_large_rows()
    with open(os.path.join(OUT, "htest_ks2.json"), "w") as f:
        json.dump({"rows": [r for r in rows if "b" in r], "grid": [r for r in rows if "nb" in r],
                   "tied": tied_rows, "large": large_rows}, f, indent=0)
    print(f"wrote htest_ks2.json ({len(rows) + len(tied_rows) + len(large_rows)} rows)")


def _skew_truth(x):
    n = len(x)
    xs = [mp.mpf(v) for v in x]
    m = sum(xs) / n
    m2 = sum((v - m) ** 2 for v in xs) / n
    m3 = sum((v - m) ** 3 for v in xs) / n
    g1 = m3 / m2 ** mp.mpf(1.5)
    N = mp.mpf(n)
    y = g1 * mp.sqrt((N + 1) * (N + 3) / (6 * (N - 2)))
    b2 = 3 * (N * N + 27 * N - 70) * (N + 1) * (N + 3) / ((N - 2) * (N + 5) * (N + 7) * (N + 9))
    w2 = -1 + mp.sqrt(2 * (b2 - 1))
    delta = 1 / mp.sqrt(mp.log(w2) / 2)
    alpha = mp.sqrt(2 / (w2 - 1))
    return delta * mp.asinh(y / alpha)


def gen_htest_skew():
    mp.mp.dps = 50
    rng = np.random.default_rng(20261218)
    r10 = lambda a: [round(float(v), 10) for v in a]
    xs = []
    for n in (8, 20, 100, 10000):
        xs += [r10(rng.normal(0, 1, n)), r10(rng.exponential(1, n)), r10(-rng.exponential(1, n))]
    xs.append([float(v) for v in range(1, 9)])
    alts = {"less": "less", "greater": "greater", "two_sided": "two-sided"}
    rows, failures = [], []
    for x in xs:
        z = _skew_truth(x)
        sym = len(x) == 8 and x == [float(v) for v in range(1, 9)]
        for side, alt in alts.items():
            zs = z if not sym else mp.mpf(0)
            hi, lo = mp.erfc(zs / mp.sqrt(2)) / 2, mp.erfc(-zs / mp.sqrt(2)) / 2
            p = {"greater": hi, "less": lo, "two_sided": min(1, 2 * min(hi, lo))}[side]
            r = st.skewtest(x, alternative=alt)
            sz, spv = float(r.statistic), float(r.pvalue)
            dev = sym
            if not dev:
                for name, got, want in (("z", sz, zs), ("p", spv, p)):
                    if abs(got - float(want)) > 1e-9 * abs(float(want)):
                        failures.append((len(x), side, name, got, float(want)))
            rows.append({"x": x, "side": side, "z": float(zs), "p": float(p),
                         "scipy_z": sz, "scipy_p": spv, "scipy_deviates": dev})
    if failures:
        print("\n*** HTEST_SKEW GATE FAILED — no fixture written ***")
        for f_ in failures:
            print("  ", f_)
        sys.exit(1)
    with open(os.path.join(OUT, "htest_skew.json"), "w") as f:
        json.dump({"rows": rows}, f, indent=0)
    print(f"wrote htest_skew.json ({len(rows)} rows)")


def _smirnov_truth(n, d):
    """P(D⁺_n ≥ d) by the Birnbaum–Tingey sum, d·Σ_j C(n, j)(d + j/n)^(j−1)
    (1 − d − j/n)^(n−j) over d + j/n < 1, at the working precision."""
    d = mp.mpf(d)
    if d <= 0:
        return mp.mpf(1)
    if d >= 1:
        return mp.mpf(0)
    s, c = mp.mpf(0), mp.mpf(1)  # c = C(n, j)
    for j in range(n + 1):
        p = d + mp.mpf(j) / n
        if p >= 1:
            break
        s += c * p ** (j - 1) * (1 - p) ** (n - j)
        c = c * (n - j) / (j + 1)
    return d * s


def _durbin_cdf(n, d, bits=640):
    """P(D_n < d) by Durbin's matrix (Marsaglia, Tsang & Wang 2003):
    n!/n^n·(H^n)[k−1, k−1] with k = ⌈n·d⌉, h = k − n·d, m = 2k − 1. H is built
    in mpmath and powered in block floating point: a Python-int matrix with
    `bits` significant bits times one power of two (every entry is ≥ 0, so
    truncation cannot cancel)."""
    nd = Fraction(d) * n
    k = math.ceil(nd)
    m = 2 * k - 1
    with mp.workdps(bits // 3 + 20):
        hf = Fraction(k) - nd
        h = mp.mpf(hf.numerator) / hf.denominator
        fac = [1 / mp.factorial(j) for j in range(m + 1)]
        H = [[fac[i - j + 1] if i - j + 1 >= 0 else mp.mpf(0) for j in range(m)] for i in range(m)]
        for i in range(m):
            H[i][0] = (1 - h ** (i + 1)) * fac[i + 1]
            H[m - 1][i] = (1 - h ** (m - i)) * fac[m - i]
        H[m - 1][0] = (1 - 2 * h ** m + max(0, 2 * h - 1) ** m) * fac[m]
        M = np.empty((m, m), dtype=object)
        for i in range(m):
            for j in range(m):
                M[i, j] = int(mp.floor(mp.ldexp(H[i][j], bits)))

        def norm(A, e):
            s = max(int(x).bit_length() for x in A.flat) - bits
            return (A >> s, e + s) if s > 0 else (A, e)

        e, R, er, nn = -bits, None, 0, n
        while nn:
            if nn & 1:
                R, er = (M.copy(), e) if R is None else norm(R.dot(M), er + e)
            nn >>= 1
            if nn:
                M, e = norm(M.dot(M), 2 * e)
        x = mp.ldexp(mp.mpf(int(R[k - 1, k - 1])), er)
        return x * mp.factorial(n) / mp.mpf(n) ** n


def _kolmogorov_truth(n, d):
    """P(D_n ≥ d), or None where no exact method here applies: the exact edges
    (Ruben & Gambino 1982), 2·P(D⁺ ≥ d) for d ≥ ½ (D⁺ and D⁻ cannot both reach
    d), and Durbin's matrix up to order 2⌈n·d⌉ − 1 ≤ 399."""
    D = mp.mpf(d)
    if n * D <= mp.mpf(0.5):
        return mp.mpf(1)
    if D >= 1:
        return mp.mpf(0)
    if D >= mp.mpf(0.5):
        return 2 * _smirnov_truth(n, d)
    if n * D <= 1:
        return 1 - mp.factorial(n) / mp.mpf(n) ** n * (2 * n * D - 1) ** n
    k = math.ceil(Fraction(d) * n)
    if k > 200:
        return None
    c = _durbin_cdf(n, d)
    if k <= 51:
        c2 = _durbin_cdf(n, d, bits=512)
        assert abs(c - c2) <= mp.mpf("1e-45") * (1 - c), (n, d, c, c2)
    return 1 - c


def gen_htest_ks1():
    mp.mp.dps = 60
    alts = {"less": "less", "greater": "greater", "two_sided": "two-sided"}
    rows, failures = [], []

    def add(n, c, x, cdf, scipy_dist):
        F = [cdf(v) for v in x]
        dp = max((i + 1) / n - f for i, f in enumerate(F))
        dm = max(f - i / n for i, f in enumerate(F))
        for side, alt in alts.items():
            d = {"greater": dp, "less": dm, "two_sided": max(dp, dm)}[side]
            t = _kolmogorov_truth(n, d) if side == "two_sided" else _smirnov_truth(n, d)
            sp_p = float(st.kstest(x, scipy_dist, alternative=alt, method="exact").pvalue)
            rows.append({"n": n, "c": c, "side": side, "d": d,
                         "p": None if t is None else float(t), "scipy_p": sp_p,
                         "truth": t is not None, "_t": t})

    ws = (0.1, 0.3, 0.5, 0.754, 2, 2.6, 2.7, 4, 5.9, 10, 18)
    # n = 3000 and 1e4: one point each side of ⌈n·d⌉ = 100.
    plan = [(n, ws, True) for n in (1, 2, 5, 50, 140, 141, 1000, 100000)]
    plan += [(3000, (2, 4), False), (10000, (0.3, 1.5), False)]
    for n, ws_n, edges in plan:
        cs = []
        # x_i = c·(i − ½)/n against Uniform(0, 1): D⁺ = 1 − c·(1 − 1/(2n)).
        for w in ws_n:
            d = math.sqrt(w / n)
            c = (1 - d) / (1 - 1 / (2 * n))
            if 0 < c <= 1:
                cs.append(c)
        if edges:
            cs += [1.0, 1.0 / n]  # D⁺ = 1/(2n), the lower edge; D⁺ ≈ 1 − 1/n, the upper
        for c in dict.fromkeys(cs):
            x = [c * (i - 0.5) / n for i in range(1, n + 1)]
            add(n, c, x, lambda v: v, "uniform")
    # Normal(0, 1) against 20 normal scores (Blom), to check the dist call.
    z = [float(st.norm.ppf((i - 0.375) / 20.25)) for i in range(1, 21)]
    add(20, None, z, lambda v: float(mp.ncdf(v)), "norm")
    for r in rows:
        r["normal_x"] = z if r["c"] is None else None
    for r in rows:
        t = r.pop("_t")
        if t is None:
            continue
        # SciPy uses Pelz–Good or 2·smirnov in place of the exact value for
        # n > 140, d < ½: there it is a coarse cross-check.
        coarse = r["side"] == "two_sided" and r["n"] > 140 and r["d"] < 0.5
        tol = 1e-3 if coarse else 1e-11
        # Below the smallest subnormal both are 0.
        if float(t) == 0 and r["scipy_p"] == 0:
            continue
        if abs(mp.mpf(r["scipy_p"]) - t) > tol * abs(t):
            failures.append((r["n"], r["c"], r["side"], r["scipy_p"], float(t)))
    if failures:
        print("\n*** HTEST_KS1 GATE FAILED — no fixture written ***")
        for f_ in failures:
            print("  ", f_)
        sys.exit(1)
    with open(os.path.join(OUT, "htest_ks1.json"), "w") as f:
        json.dump({"rows": rows}, f, indent=0)
    print(f"wrote htest_ks1.json ({len(rows)} rows)")


# ===========================================================================
# Area: multi — p-values across many tests. Writes multi.json: BH-adjusted p
# from R `p.adjust(p, "BH")` (expected), gated against
# `scipy.stats.false_discovery_control` at rel 1e-12; and `null_z` from numpy.
# ===========================================================================
def _fisher_weights(a, b, c, d):
    """(lo, x, weights, exact): the central hypergeometric weights of the
    top-left count over its support, exact integers C(m, j)·C(n, k − j) for a
    small table; for a large one mpf masses from `loggamma` at the mode and the
    pmf ratio outward, cut where they fall below 1e-80 of the mode's."""
    m, n, k = a + c, b + d, a + b
    lo, hi = max(0, k - n), min(k, m)
    if m + n <= 10000:
        return lo, a, [math.comb(m, j) * math.comb(n, k - j) for j in range(lo, hi + 1)], True
    def lnc(p, q):
        return mp.loggamma(p + 1) - mp.loggamma(q + 1) - mp.loggamma(p - q + 1)
    mode = min(hi, max(lo, (k + 1) * (m + 1) // (m + n + 2)))
    w0 = mp.exp(lnc(m, mode) + lnc(n, k - mode) - lnc(m + n, k))
    cut = w0 * mp.mpf("1e-80")
    up, j, w = [], mode, w0
    while j < hi:
        w = w * (m - j) * (k - j) / ((j + 1) * (n - k + j + 1)); j += 1
        if w < cut: break
        up.append(w)
    down, j, w = [], mode, w0
    while j > lo:
        w = w * j * (n - k + j) / ((m - j + 1) * (k - j + 1)); j -= 1
        if w < cut: break
        down.append(w)
    return mode - len(down), a, down[::-1] + [w0] + up, False


def _fisher_truth(a, b, c, d, level, guess):
    """p for each side, the conditional MLE and the CI of the odds ratio from
    the definition: two-sided, twice the smaller tail, at most 1; the
    MLE where the noncentral mean is x, the CI ends where the upper / lower
    noncentral tail is α = (1 − level)/2; roots by `mp.findroot` on ln ψ from
    `guess` (SciPy's values). +∞ is returned as None."""
    lo, x, w, exact = _fisher_weights(a, b, c, d)
    hi = lo + len(w) - 1
    i = x - lo
    if exact:
        tot = sum(w)
        ps = {"less": Fraction(sum(w[:i + 1]), tot), "greater": Fraction(sum(w[i:]), tot)}
        ps = {s: mp.mpf(v.numerator) / v.denominator for s, v in ps.items()}
        w = [mp.mpf(v) for v in w]
    else:
        tot = mp.fsum(w)
        ps = {"less": mp.fsum(w[:i + 1]) / tot, "greater": mp.fsum(w[i:]) / tot}
    ps["two_sided"] = min(mp.mpf(1), 2 * min(ps.values()))
    def nc(t):
        e = [v * mp.exp(t * (j - i)) for j, v in enumerate(w)]
        z = mp.fsum(e)
        return (mp.fsum(v * (j - i) for j, v in enumerate(e)) / z,
                mp.fsum(e[i:]) / z, mp.fsum(e[:i + 1]) / z)
    def root(f, g):
        # f is monotone in t: grow a bracket about the guess, then Illinois.
        sgn = 1 if f(g + 1) > f(g - 1) else -1
        lo, hi, step = g - 1, g + 1, mp.mpf(1)
        while sgn * f(lo) > 0:
            lo, step = lo - step, 2 * step
        while sgn * f(hi) < 0:
            hi, step = hi + step, 2 * step
        t = mp.findroot(f, (lo, hi), solver="illinois", maxsteps=400)
        assert abs(f(t)) < mp.mpf("1e-40"), (a, b, c, d, f(t))
        return mp.exp(t)
    alpha = (1 - mp.mpf(level)) / 2
    lg = lambda v: mp.log(v) if v and math.isfinite(v) and v > 0 else mp.mpf(0)
    est = (mp.mpf(0) if x == lo else None if x == hi
           else root(lambda t: nc(t)[0], lg(guess[0])))
    ci_lo = mp.mpf(0) if x == lo else root(lambda t: nc(t)[1] - alpha, lg(guess[1]))
    ci_hi = None if x == hi else root(lambda t: nc(t)[2] - alpha, lg(guess[2]))
    return ps, est, ci_lo, ci_hi


def gen_htest_fisher():
    mp.mp.dps = 60
    tables = [(3, 1, 1, 3), (10, 2, 3, 15), (0, 5, 6, 2), (5, 0, 0, 4), (0, 0, 3, 4),
              (500, 0, 0, 500), (2, 31, 136, 15532), (1000000, 999000, 998000, 1001000)]
    def scipy_p(tab, side):
        if side != "two_sided":
            return float(st.fisher_exact(tab, alternative=side).pvalue)
        return min(1.0, 2 * min(scipy_p(tab, "less"), scipy_p(tab, "greater")))
    jobs, rows = [], []
    for a, b, c, d in tables:
        tab = [[a, b], [c, d]]
        o = st.contingency.odds_ratio(tab, kind="conditional")
        if a + b + c + d < 1e5:
            ci = o.confidence_interval(0.95)
            sci = (float(ci.low), float(ci.high))
            guess = (float(o.statistic),) + sci
        else:
            # SciPy's CI takes hours at counts of 1e6 (no SciPy CI leg there);
            # the roots start from Woolf's interval.
            sci = (None, None)
            h = 1.96 * math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
            guess = (float(o.statistic), float(o.statistic) * math.exp(-h), float(o.statistic) * math.exp(h))
        ps, est, ci_lo, ci_hi = _fisher_truth(a, b, c, d, 0.95, guess)
        for side in SIDES:
            jobs.append({"func": "fisher_alt", "args": [SIDES.index(side), a, b, c, d]})
            rows.append({"table": tab, "side": side, "p": float(ps[side]),
                         "or": None if est is None else float(est),
                         "ci_lo": float(ci_lo), "ci_hi": None if ci_hi is None else float(ci_hi),
                         "scipy_p": scipy_p(tab, side),
                         "scipy_or": guess[0], "scipy_ci_lo": sci[0], "scipy_ci_hi": sci[1],
                         "_t": (ps[side], est, ci_lo, ci_hi)})
    est_jobs = [{"func": f, "args": [a, b, c, d]} for a, b, c, d in tables
                for f in ("fisher_or", "fisher_ci_lo", "fisher_ci_hi")]
    rv = _run_r(jobs + est_jobs)
    for i, row in enumerate(rows):
        row["r_p"] = rv[i]
        row["r_or"], row["r_ci_lo"], row["r_ci_hi"] = rv[len(jobs) + 3 * (i // 3): len(jobs) + 3 * (i // 3) + 3]
    failures = []
    def bad(v, t, tol):
        # None stands for +∞ in the truth, and R and SciPy give null or inf there.
        if t is None:
            return not (v is None or v == math.inf)
        return v is None or math.isnan(v) or abs(mp.mpf(v) - t) > tol * abs(t)
    def r_bad(v, t):
        # R's uniroot searches ψ on [0, 1] or 1/ψ on [ε, 1] to an absolute tol of
        # about 1.2e-4, so a large ψ (1/ψ near that tol) is off by more than 1e-2.
        if t is None or v is None or t == 0 or v == 0:
            return bad(v, t, 1e-2)
        u = (lambda z: z) if t < 1 else (lambda z: 1 / z)
        return bad(v, t, 1e-2) and abs(u(mp.mpf(v)) - u(t)) > 2.5e-4
    for row in rows:
        tp, te, tlo, thi = row.pop("_t")
        lab = (row["table"], row["side"])
        for src in ("scipy_p", "r_p"):
            if bad(row[src], tp, CONV_REL):
                failures.append((lab, src, row[src], float(tp)))
        big = sum(map(sum, row["table"])) >= 1e5
        skip = {"scipy_ci_lo", "scipy_ci_hi"} if big else set()
        (a_, b_), (c_, d_) = row["table"]
        if 0 in (a_ + b_, c_ + d_, a_ + c_, b_ + d_):
            # Known SciPy deviation: its conditional odds ratio is NaN for a
            # zero margin, where R and the definition give 0 (x = lo = hi).
            skip.add("scipy_or")
        for pre, chk in (("scipy_", lambda v, t: bad(v, t, CONV_REL)), ("r_", r_bad)):
            for k, t in (("or", te), ("ci_lo", tlo), ("ci_hi", thi)):
                if pre + k not in skip and chk(row[pre + k], t):
                    failures.append((lab, pre + k, row[pre + k], None if t is None else float(t)))
    if failures:
        print("\n*** HTEST_FISHER GATE FAILED — no fixture written ***")
        for f_ in failures:
            print("  ", f_)
        sys.exit(1)
    for row in rows:
        for k in ("scipy_or", "scipy_ci_lo", "scipy_ci_hi"):
            if row[k] is not None and not math.isfinite(row[k]):
                row[k] = None
    with open(os.path.join(OUT, "htest_fisher.json"), "w") as f:
        json.dump({"rows": rows}, f, indent=0)
    print(f"wrote htest_fisher.json ({len(rows)} rows)")


def _cornfield_truth(a, b, c, d, level, half):
    """Ends of the interval from the definition: the ψ, by bisection on ln ψ, at
    which (|a − A| − half)·√S is the normal quantile, A the root in the support of
    A(n2 − m + A) = ψ(m − A)(n1 − A). 0 and None (+∞) at the support's ends.
    Needs about 130 digits: near the support's ends A cancels."""
    n1, n2, m = a + b, c + d, a + c
    z = mp.sqrt(2) * mp.erfinv(mp.mpf(level))
    def excess(lnpsi):
        psi = mp.exp(lnpsi)
        # The root of (1 − ψ)A² + (n2 − m + ψ(m + n1))A − ψ·m·n1 = 0.
        q, r = n2 - m + psi * (m + n1), psi * m * n1
        A = 2 * r / (q + mp.sqrt(q * q + 4 * (1 - psi) * r))
        S = 1 / A + 1 / (n1 - A) + 1 / (m - A) + 1 / (n2 - m + A)
        return a - A, (abs(a - A) - half) * mp.sqrt(S) - z
    def end(sign):
        # `sign` = 1: the lower end, where a − A falls as ψ rises.
        lo, hi = mp.mpf(-90), mp.mpf(90)
        for _ in range(140):
            mid = (lo + hi) / 2
            diff, ex = excess(mid)
            outside = sign * diff > 0 and ex > 0
            if outside == (sign > 0): lo = mid
            else: hi = mid
        return mp.exp((lo + hi) / 2)
    return (mp.mpf(0) if a == 0 or d == 0 else end(1),
            None if b == 0 or c == 0 else end(-1))


def gen_htest_table2():
    """The χ² methods of a 2×2 table, without and with Yates' correction. χ² and p
    against R `chisq.test` and `prop.test`; the uncorrected interval against
    statsmodels where no cell is 0 (it divides by the counts)."""
    from statsmodels.stats.proportion import confint_proportions_2indep
    mp.mp.dps = 130
    tables = [(3, 1, 1, 3), (10, 2, 3, 15), (0, 5, 6, 2), (5, 0, 0, 4), (500, 0, 0, 500),
              (2, 31, 136, 15532), (1000000, 999000, 998000, 1001000), (8, 2, 1, 5),
              (30, 70, 20, 180), (10 ** 12, 2 * 10 ** 12, 2 * 10 ** 12, 4 * 10 ** 12 + 3 * 10 ** 6)]
    levels = [1e-6, 0.5, 0.95, 0.99, 0.999999]
    rows, jobs, failures = [], [], []
    for a, b, c, d in tables:
        n1, n2, m1, m2 = a + b, c + d, a + c, b + d
        n, det = n1 + n2, a * d - b * c
        for corrected in (False, True):
            twice = max(2 * abs(det) - (n if corrected else 0), 0)
            chi2 = mp.mpf(n * twice ** 2) / (4 * n1 * n2 * m1 * m2)
            z = mp.sqrt(chi2) * (1 if det > 0 else -1)
            sf = lambda v: mp.erfc(v / mp.sqrt(2)) / 2
            row = {"table": [[a, b], [c, d]], "corrected": corrected, "chi2": float(chi2),
                   "two_sided": float(2 * sf(abs(z))), "less": float(sf(-z)), "greater": float(sf(z)), "cis": []}
            for level in levels:
                lo, hi = _cornfield_truth(a, b, c, d, level, mp.mpf(corrected) / 2)
                row["cis"].append([level, float(lo), None if hi is None else float(hi)])
                if not corrected and min(a, b, c, d) > 0 and 0.5 <= level <= 0.99 and n < 1e5:
                    sm = confint_proportions_2indep(a, n1, c, n2, method="score", compare="odds-ratio",
                                                    correction=False, alpha=1 - level)
                    failures += [(row["table"], level, float(u), float(t)) for u, t in zip(sm, (lo, hi))
                                 if abs(mp.mpf(float(u)) - t) > 1e-6 * t]
            rows.append(row)
            head = [int(corrected)]
            jobs += [{"func": "table2_chi2", "args": head + [0, a, b, c, d]}]
            jobs += [{"func": "table2_p", "args": head + [SIDES.index(s), a, b, c, d]} for s in SIDES]
    rv = _run_r(jobs)
    for i, row in enumerate(rows):
        for k, v in zip(["chi2"] + list(SIDES), rv[4 * i:4 * i + 4]):
            if v is None or abs(v - row[k]) > CONV_REL * max(1, row["chi2"]) * abs(row[k]) + 1e-300:
                failures.append((row["table"], row["corrected"], k, v, row[k]))
    if failures:
        print("\n*** HTEST_TABLE2 GATE FAILED — no fixture written ***")
        for f_ in failures:
            print("  ", f_)
        sys.exit(1)
    with open(os.path.join(OUT, "htest_table2.json"), "w") as f:
        json.dump({"rows": rows}, f, indent=0)
    print(f"wrote htest_table2.json ({len(rows)} rows)")


def gen_multi():
    rng = np.random.default_rng(20261205)
    pvecs = [
        [0.5],
        [0.0, 1.0, 0.03, 0.03, 0.2],
        [0.01, 0.04, 0.03, 0.5, 0.04, 1.0, 0.0, 0.002],
        list(rng.uniform(size=50)),
        list(np.concatenate([rng.uniform(0, 1e-3, 10), rng.uniform(size=90)])),
    ]
    jobs = [{"func": "p_adjust_bh", "args": [i + 1] + p} for p in pvecs for i in range(len(p))]
    r = iter(_run_r(jobs))
    bh = []
    for p in pvecs:
        q = [next(r) for _ in p]
        sq = st.false_discovery_control(np.array(p), method="bh")
        for a, b in zip(q, sq):
            assert abs(a - b) <= 1e-12 * max(abs(a), 1e-300), (p, a, b)
        bh.append({"p": p, "q": q})
    z = []
    for b, scale in [(3, 1.0), (100, 1.0), (1000, 1e-3), (9999, 1e5)]:
        x = rng.normal(size=b) * scale
        x[0] += 2.5 * scale
        z.append({"null": list(x), "z": float((x[0] - x[1:].mean()) / x[1:].std())})
    with open(os.path.join(OUT, "multi.json"), "w") as f:
        json.dump({"bh": bh, "null_z": z}, f)
    print(f"wrote multi.json ({len(bh)} BH cases, {len(z)} null_z cases)")


# ===========================================================================
# Area: linalg — QR least squares, Cholesky, Gram matrix. Writes linalg.json
# (random designs against `numpy.linalg.lstsq`, SPD matrices against
# `numpy.linalg.cholesky` and `scipy.linalg.cho_solve`, vectors against
# `D @ D.T`) and linalg_nist.json (the NIST StRD linear regression sets with
# their certified values). The NIST files are read from the folder in the
# environment variable NIST_STRD_DIR, downloaded beforehand from
# https://www.itl.nist.gov/div898/strd/lls/data/LINKS/DATA/<Name>.dat
# ===========================================================================
# Name -> design: polynomial degree in x (with intercept), "noint" (y = B1 x),
# or "columns" (intercept plus every x column).
NIST_SETS = {"Norris": 1, "Pontius": 2, "NoInt1": "noint", "NoInt2": "noint",
             "Filip": 10, "Longley": "columns", "Wampler1": 5, "Wampler2": 5,
             "Wampler3": 5, "Wampler4": 5, "Wampler5": 5}


def spd_pattern(n):
    """A = B B' + n·I with integer B[i][j] = ((7i + 13j) mod 17) − 8: exact
    in f64, so the Rust test rebuilds it bit for bit. Mirrors `spd` in
    tests/linalg_oracle.rs — change together."""
    b = np.array([[((7 * i + 13 * j) % 17) - 8 for j in range(n)] for i in range(n)], float)
    return b @ b.T + n * np.eye(n)


def _nist(name, kind):
    import re
    with open(os.path.join(os.environ["NIST_STRD_DIR"], f"{name}.dat")) as f:
        txt = f.read()
    lines = txt.splitlines()
    coef, se = [], []
    for ln in lines:
        m = re.match(r"\s*B\d+\s+(\S+)\s+(\S+)", ln)
        if m:
            coef.append(float(m.group(1))); se.append(float(m.group(2)))
    rsd = float(re.search(r"Residual\s+Standard Deviation\s+(\S+)", txt).group(1))
    r2 = float(re.search(r"R-Squared\s+(\S+)", txt).group(1))
    start = max(i for i, ln in enumerate(lines) if ln.startswith("Data:")) + 1
    rows = [[float(v) for v in ln.split()] for ln in lines[start:] if ln.strip()]
    data = np.array(rows)
    y = data[:, 0]
    if kind == "noint":
        cols = [data[:, 1]]
    elif kind == "columns":
        cols = [np.ones(len(y))] + [data[:, j] for j in range(1, data.shape[1])]
    else:
        cols = [data[:, 1] ** k for k in range(kind + 1)]
    return {"name": name, "n": len(y), "p": len(cols),
            "x": [float(v) for c in cols for v in c], "y": list(map(float, y)),
            "coef": coef, "se": se, "sigma": rsd, "r_squared": r2,
            "intercept": kind != "noint"}


def gen_linalg():
    from scipy import linalg as sla
    rng = np.random.default_rng(20261205)
    ls = []
    for n in (10, 100, 1000):
        for p in (1, 2, 5, 20):
            if p >= n:
                continue
            x = np.round(rng.normal(size=(n, p)) * 10, 6)
            x[:, 0] = 1.0
            y = np.round(x @ rng.normal(size=p) + rng.normal(size=n), 6)
            b = np.linalg.lstsq(x, y, rcond=None)[0]
            ls.append({"n": n, "p": p, "x": list(x.T.ravel()), "y": list(y), "coef": list(b)})
    chol = []
    for n in (1, 2, 3, 10, 100, 500):
        a = spd_pattern(n)
        l = np.linalg.cholesky(a)
        rhs = a @ np.ones(n) + np.arange(n)
        sol = sla.cho_solve((l, True), rhs)
        assert np.allclose(l, sla.cholesky(a, lower=True), rtol=1e-14, atol=0)
        # Full L for small n; its diagonal only at n = 500 (size).
        chol.append({"n": n, "l": list(l.T.ravel()) if n <= 100 else None,
                     "diag": list(np.diag(l)), "rhs": list(rhs), "x": list(sol)})
    gram = []
    for m, count in ((50, 21), (7, 16)):
        d = rng.normal(size=(count, m))
        gram.append({"m": m, "vectors": list(d.ravel()), "g": list((d.T @ d).T.ravel())})
    # Top-k tridiagonal eigenpairs: LAPACK dstebz (values) + dstein (vectors).
    tri = []
    def tri_case(d, e, k):
        m = len(d)
        w, v = sla.eigh_tridiagonal(d, e, select="i", select_range=(m - k, m - 1),
                                    lapack_driver="stebz")
        # Vectors only up to 50 000 entries (size); larger cases check values,
        # residual and orthogonality.
        tri.append({"m": m, "k": k, "d": list(d), "e": list(e), "values": list(w),
                    "vectors": list(v.T.ravel()) if m * k <= 50_000 else None})
    for m in (1, 2, 10, 100, 1000):
        d, e = rng.normal(size=m), rng.normal(size=m - 1)
        for k in sorted({1, 10, 50, m}):
            if k <= m:
                tri_case(d, e, k)
    tri_case(np.abs(10.0 - np.arange(21.0)), np.ones(20), 4)            # Wilkinson W21+
    b, c = rng.normal(size=5), rng.normal(size=4)
    tri_case(np.concatenate([b, b]), np.concatenate([c, [0.0], c]), 10)  # every value twice
    i = np.arange(50.0)
    tri_case(10.0 ** (-i / 5), 10.0 ** (-i[:-1] / 5) / 2, 50)           # graded
    with open(os.path.join(OUT, "linalg.json"), "w") as f:
        json.dump({"lstsq": ls, "cholesky": chol, "gram": gram, "tridiag": tri}, f)
    nist = [_nist(name, kind) for name, kind in NIST_SETS.items()]
    # R's lm on the same design matrices, for the LRE comparison.
    jobs = [{"func": f, "args": [s["n"], s["p"], j + 1] + s["y"] + s["x"]}
            for s in nist for j in range(s["p"]) for f in ("lm_coef", "lm_se")]
    r = iter(_run_r(jobs))
    for s in nist:
        vals = [next(r) for _ in range(2 * s["p"])]
        s["r_coef"], s["r_se"] = vals[0::2], vals[1::2]
    with open(os.path.join(OUT, "linalg_nist.json"), "w") as f:
        json.dump(nist, f)
    print(f"wrote linalg.json ({len(ls)} lstsq, {len(chol)} cholesky, {len(gram)} gram, "
          f"{len(tri)} tridiag), "
          f"linalg_nist.json ({len(nist)} sets)")


def gen_linalg_scales():
    """linalg_scales.json: least squares with columns from the smallest
    subnormals to 1e300. Coefficients, residuals and standard errors from exact
    rational arithmetic on the f64 inputs."""
    q = 5e-324
    base = [1.0, 2.0, 4.0, 3.0, 7.0, 5.0]
    wave = [0.5, -1.0, 2.0, 0.25, -0.75, 1.5]
    y = [1.0, 3.0, 2.5, 6.0, 4.0, 5.5]
    scaled = lambda v, s: [a * s for a in v]
    cases = [
        ("one_subnormal_column", [[1e-310, 1e-310]], [1e-310, 1e-310]),
        ("subnormal_x", [scaled(base, 1e-309)], scaled(y, 1e-3)),
        ("smallest_subnormals", [scaled(base, q)], scaled(y, 1e-300)),
        ("two_subnormal_columns", [scaled(base, 1e-312), scaled(wave, 1e-316)], scaled(y, 1e-10)),
        ("subnormal_slope", [[1.0] * 6, scaled(base, 1e-308)], scaled(y, 1e-3)),
        ("mixed_scales", [[1.0] * 6, scaled(base, 1e-308), scaled(wave, 1e300)], scaled(y, 1e-3)),
        ("scale_step", [scaled(base, 2.0**-901), scaled(wave, 2.0**-899)], y),
        ("huge_columns", [scaled(base, 1e306), scaled(wave, 1e306)], scaled(y, 1e306)),
    ]
    out = []
    for label, cols, yv in cases:
        X = [[Fraction(v) for v in c] for c in cols]
        Y = [Fraction(v) for v in yv]
        n, p = len(Y), len(X)
        # [X'X | X'y, I] by Gauss-Jordan.
        m = [[sum(a * b for a, b in zip(X[i], X[j])) for j in range(p)]
             + [sum(a * b for a, b in zip(X[i], Y))]
             + [Fraction(int(i == j)) for j in range(p)] for i in range(p)]
        for i in range(p):
            m[i] = [v / m[i][i] for v in m[i]]
            for k in range(p):
                if k != i:
                    m[k] = [a - m[k][i] * b for a, b in zip(m[k], m[i])]
        coef = [m[i][p] for i in range(p)]
        resid = [Y[r] - sum(coef[j] * X[j][r] for j in range(p)) for r in range(n)]
        rss = sum(v * v for v in resid)
        to_mp = lambda f: mp.mpf(f.numerator) / f.denominator
        out.append({"label": label, "n": n, "p": p, "x": [v for c in cols for v in c], "y": yv,
                    "coef": [float(c) for c in coef], "resid": [float(v) for v in resid],
                    "se": [_f64(mp.sqrt(to_mp(rss / (n - p) * m[i][p + 1 + i]))) for i in range(p)]})
    with open(os.path.join(OUT, "linalg_scales.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote linalg_scales.json ({len(out)} cases)")


# ===========================================================================
# Area: htest_ols — the Ols fit. Writes htest_ols.json: R `lm(y ~ 0 + x)`
# values (coefficients, SEs, t, p, one-sided p, R², confint, the partial F of
# `anova`) on the rows without NaN; partial R² and Cohen's f² by their closed
# forms from residual sums of squares in mpmath; and permutation p from a
# per-draw `numpy.linalg.lstsq` refit on [Z, (I − QQ')π_d(E)] (Smith method)
# with π_d from the published stream.
# ===========================================================================
def _mp_rss(cols, y):
    """Residual sum of squares of y on the columns `cols`, normal equations at
    60 digits."""
    if not cols:
        return mp.fsum(mp.mpf(v) ** 2 for v in y)
    X = mp.matrix([[mp.mpf(c[i]) for c in cols] for i in range(len(y))])
    Y = mp.matrix([mp.mpf(v) for v in y])
    b = mp.lu_solve(X.T * X, X.T * Y)
    r = Y - X * b
    return mp.fsum(v ** 2 for v in r)


def _smith_stats(x, y, tested, n_perm, seed):
    """T_d of every draw by a direct refit on [Z, (I − QQ')π_d(E)]."""
    n, p = x.shape
    k = len(tested)
    z = x[:, [j for j in range(p) if j not in tested]]
    q = np.linalg.qr(z)[0] if z.shape[1] else np.zeros((n, 0))
    proj = lambda m: m - q @ (q.T @ m)
    e = proj(x[:, tested])
    rss_z = float(np.sum(proj(y) ** 2))
    out = []
    for d in range(n_perm):
        ed = proj(e[_draw_permutation(n, d, seed)])
        if np.any(np.linalg.norm(ed, axis=0) <= 1e-10 * np.linalg.norm(e, axis=0)):
            out.append(0.0)
            continue
        a = np.hstack([z, ed])
        b = np.linalg.lstsq(a, y, rcond=None)[0]
        rss = float(np.sum((y - a @ b) ** 2))
        if rss <= 4 * np.finfo(float).eps * (n - p) * rss_z:
            out.append(0.0)
        elif k == 1:
            se = np.sqrt(rss / (n - p) * np.linalg.inv(a.T @ a)[-1, -1])
            out.append(float(b[-1] / se))
        else:
            out.append(float(((rss_z - rss) / k) / (rss / (n - p))))
    return out


def gen_htest_ols():
    rng = np.random.default_rng(20261206)
    cases = []

    def design(n, kind):
        one = np.ones(n)
        if kind == "cov":       # intercept + two correlated covariates + noise column
            a = rng.normal(size=n); b = 0.6 * a + rng.normal(size=n)
            return np.column_stack([one, a, b, rng.normal(size=n)])
        if kind == "dummy":     # intercept + 2 group dummies + covariate
            g = np.arange(n) % 3
            return np.column_stack([one, g == 1, g == 2, rng.normal(size=n)]).astype(float)
        if kind == "noint":     # through the origin
            return np.column_stack([rng.uniform(1, 5, n), rng.normal(size=n)])
        raise ValueError(kind)

    specs = [("cov", 12, [0.5, 1.0, 0.0, 0.3]), ("cov", 40, [1.0, 0.4, -0.2, 0.0]),
             ("dummy", 30, [2.0, 0.5, -0.5, 0.8]), ("noint", 15, [1.5, 0.2])]
    for kind, n, beta in specs:
        x = np.round(design(n, kind), 6)
        y = np.round(x @ np.array(beta) + rng.normal(size=n), 6)
        cases.append({"kind": kind, "x": x, "y": y})
    # NaN rows: dropped listwise before the fit.
    x = cases[1]["x"].copy(); y = cases[1]["y"].copy()
    x[3, 1] = np.nan; y[7] = np.nan; x[11, 3] = np.nan
    cases.append({"kind": "nan", "x": x, "y": y})

    out = []
    for c in cases:
        x, y = c["x"], c["y"]
        keep = ~(np.isnan(y) | np.isnan(x).any(axis=1))
        xk, yk = x[keep], y[keep]
        n, p = xk.shape
        base = [n, p]
        tail = list(map(float, yk)) + list(map(float, xk.T.ravel()))
        jobs = []
        for j in range(p):
            for f in ("lm_coef", "lm_se", "lm_t", "lm_p"):
                jobs.append({"func": f, "args": base + [j + 1] + tail})
            for alt in (1, 2):
                jobs.append({"func": "lm_p_alt", "args": base + [j + 1, alt] + tail})
            for w in (1, 2):
                jobs.append({"func": "lm_ci", "args": base + [j + 1, 0.9, w] + tail})
        jobs.append({"func": "lm_r2", "args": base + tail})
        sets = [[1], [1, 2]] if c["kind"] != "noint" else [[0], [0, 1]]
        for s in sets[1:]:
            mask = [1 if j in s else 0 for j in range(p)]
            for w in (1, 2):
                jobs.append({"func": "lm_partial_f", "args": base + mask + [w] + tail})
        r = iter(_run_r(jobs))
        per = []
        for j in range(p):
            v = [next(r) for _ in range(8)]
            per.append({"coef": v[0], "se": v[1], "t": v[2], "p": v[3], "p_less": v[4],
                        "p_greater": v[5], "ci90": [v[6], v[7]]})
        r2 = next(r)
        cols = [list(map(float, xk[:, j])) for j in range(p)]
        rss = _mp_rss(cols, yk)
        tests = []
        for s in sets:
            entry = {"tested": s}
            if len(s) > 1:
                entry["f"], entry["f_p"] = next(r), next(r)
            rss_z = _mp_rss([cols[j] for j in range(p) if j not in s], yk)
            pr2 = (rss_z - rss) / rss_z
            entry["partial_r2"] = float(pr2)
            entry["cohen_f2"] = float(pr2 / (1 - pr2))
            n_perm, seed = 500, 7 + len(s)
            stats = _smith_stats(xk, yk, s, n_perm, seed)
            sides = ["greater", "less", "two_sided"] if len(s) == 1 else ["two_sided"]
            entry["perm"] = {"n_perm": n_perm, "seed": seed,
                             "p": {sd: _perm_p(stats, sd)[0] for sd in sides}}
            tests.append(entry)
        nanl = lambda a: [None if math.isnan(v) else float(v) for v in a]
        out.append({"kind": c["kind"], "n": int(x.shape[0]), "p": p,
                    "x": nanl(x.T.ravel()), "y": nanl(y), "columns": per,
                    "r_squared": r2, "tests": tests})
    # Dummy-variable trap: intercept + all three group dummies; R reports the
    # last dummy as NA.
    n = 12
    g = np.arange(n) % 3
    xt = np.column_stack([np.ones(n), g == 0, g == 1, g == 2]).astype(float)
    yt = np.round(rng.normal(size=n), 6)
    na = [next(iter(_run_r([{"func": "lm_coef", "args": [n, 4, j + 1] + list(yt) + list(xt.T.ravel())}])))
          for j in range(4)]
    trap = {"n": n, "p": 4, "x": list(xt.T.ravel()), "y": list(yt),
            "na_column": [j for j, v in enumerate(na) if v is None][0]}
    with open(os.path.join(OUT, "htest_ols.json"), "w") as f:
        json.dump({"cases": out, "trap": trap}, f)
    print(f"wrote htest_ols.json ({len(out)} cases + dummy trap, NA column {trap['na_column']})")


def gen_htest_ols_weird():
    """Odd OLS designs (htest_ols_weird.json) with the exact least-squares answer of
    the same f64 inputs, in rational arithmetic: `coef`, `se` (σ² = RSS/(n − p)) and
    `r2` (centred when a column is constant). "singular" when XᵀX is singular,
    "nonfinite" for a NaN or ±∞ input. n = 20 rows unless named, an intercept and
    two N(0, 1) columns x1, x2, y = 2 + x1 − 0.5·x2 + e. Inputs are stored as f64
    bit patterns, column-major."""
    rng = np.random.default_rng(20261221)
    n = 20
    x1, x2, e = (rng.standard_normal(n) for _ in range(3))
    one = np.ones(n)
    y0 = 2.0 + x1 - 0.5 * x2 + e
    cs = [("plain", [one, x1, x2], y0)]
    for k in [4, 6, 8, 10, 12, 14]:
        cs.append((f"near-collinear 1e-{k}", [one, x1, x1 + 10.0 ** -k * rng.standard_normal(n)], y0))
    cs.append(("exact collinear x2=2x1", [one, x1, 2.0 * x1], y0))
    cs.append(("duplicate column", [one, x1, x1.copy()], y0))
    cs.append(("zero column", [one, x1, np.zeros(n)], y0))
    cs.append(("two constant columns", [one, x1, np.full(n, 2.5)], y0))
    for s in [1e10, 1e100, 1e160, 1e200, 1e300, 1e-10, 1e-100, 1e-160, 1e-200, 1e-300]:
        cs.append((f"column x{s:g}", [one, x1 * s, x2], y0))
    cs.append(("columns x1e10 and x1e-10", [one, x1 * 1e10, x2 * 1e-10], y0))
    for off in [1e6, 1e10, 1e14]:
        cs.append((f"offset {off:g}", [one, off + x1, x2], y0))
    cs.append(("near-constant 1+1e-9 x", [one, 1.0 + 1e-9 * x1, x2], y0))
    cs.append(("y x1e300", [one, x1, x2], y0 * 1e300))
    cs.append(("y x1e-300", [one, x1, x2], y0 * 1e-300))
    cs.append(("constant y", [one, x1, x2], np.full(n, 3.0)))
    xr = np.round(x1 * 2.0 ** 30) / 2.0 ** 30          # 2 + 4·xr is exact in f64
    cs.append(("perfect fit", [one, xr, x2], 2.0 + 4.0 * xr))
    cs.append(("n = p", [one[:3], x1[:3], x2[:3]], y0[:3]))
    cs.append(("n = p + 1", [one[:4], x1[:4], x2[:4]], y0[:4]))
    cs.append(("intercept last, value 2.5", [x1, x2, np.full(n, 2.5)], y0))
    cs.append(("no intercept", [x1, x2], y0))
    yn = y0.copy(); yn[3] = np.nan
    cs.append(("NaN in y", [one, x1, x2], yn))
    xi = x1.copy(); xi[5] = np.inf
    cs.append(("inf in x", [one, xi, x2], y0))
    yi = y0.copy(); yi[5] = -np.inf
    cs.append(("-inf in y", [one, x1, x2], yi))
    cs.append(("constant column of 0", [np.zeros(n), x1, x2], y0))
    part = x1 * 1e-120; part[::4] = x1[::4] * 1e-170   # squares of these underflow
    cs.append(("squares partly underflow", [one, part, x2], y0))
    cs.append(("intercept only", [one], y0))
    cs.append(("constant y 0.1, n = 3", [np.ones(3), x1[:3]], np.full(3, 0.1)))
    # T = Σy'² − n e_y² comes out 0 while the residuals do not: RSS ≈ 4e-95.
    xt = np.array([0.5, -0.295, 0.856, 0.055, -0.22, -0.6, 0.817, 0.124, 0.654, -0.493, 0.402])
    cs.append(("constant y 1.1, n = 11", [np.ones(11), xt], np.full(11, 1.1)))
    cs.append(("constant column 2^995", [np.full(n, 2.0 ** 995), x1, x2], y0))
    cs.append(("near-perfect fit, y near 1e-120", [one, x1, x2], 1e-120 * (2.0 + x1 - 0.5 * x2) + 1e-160 * e))
    # Centred norm 1.5e-7 of the full norm: inside the QR rank rule (1e-7), inside
    # the fast path's margin (2e-7).
    z = rng.standard_normal(n); z = (z - z.mean()) / z.std()
    cs.append(("rank-rule margin 1+1.5e-7 z", [one, x1, 1.0 + 1.5e-7 * z], y0))
    # Residuals only from rounding y, with correlated columns: RSS below (κ₁ε)²·T.
    x3 = x1 + 0.3 * x2
    cs.append(("near-perfect fit, correlated columns", [one, x1, x3], 2.0 + x1 + 3.0 * x3))
    bits = lambda v: [int(b) for b in np.asarray(v, dtype="<f8").view("<u8")]
    num = lambda q: float(mp.mpf(q.numerator) / q.denominator)

    def exact(cols, y):
        p, m = len(cols), len(y)
        if not all(math.isfinite(v) for c in cols for v in c) or not all(math.isfinite(v) for v in y):
            return "nonfinite"
        X = [[Fraction(float(v)) for v in c] for c in cols]; Y = [Fraction(float(v)) for v in y]
        A = [[sum(a * b for a, b in zip(X[i], X[j])) for j in range(p)] for i in range(p)]
        M = [row[:] + [Fraction(int(i == j)) for j in range(p)] for i, row in enumerate(A)]
        for c in range(p):                      # Gauss–Jordan inverse of XᵀX
            r = next((r for r in range(c, p) if M[r][c] != 0), None)
            if r is None:
                return "singular"
            M[c], M[r] = M[r], M[c]
            M[c] = [v / M[c][c] for v in M[c]]
            for r in range(p):
                if r != c and M[r][c] != 0:
                    M[r] = [a - M[r][c] * b for a, b in zip(M[r], M[c])]
        Ai = [row[p:] for row in M]
        xty = [sum(a * b for a, b in zip(X[i], Y)) for i in range(p)]
        beta = [sum(Ai[i][j] * xty[j] for j in range(p)) for i in range(p)]
        yty = sum(v * v for v in Y)
        rss = yty - sum(b * c for b, c in zip(beta, xty))   # yᵀy − βᵀXᵀy at the LS solution
        konst = any(all(v == c[0] for v in c) for c in X)
        tss = yty - sum(Y) ** 2 / m if konst else yty
        df = m - p
        se = None if df == 0 else [float(mp.sqrt(mp.mpf((rss / df * Ai[j][j]).numerator) / (rss / df * Ai[j][j]).denominator)) for j in range(p)]
        return {"coef": [num(b) for b in beta], "se": se, "r2": None if tss == 0 else num(1 - rss / tss)}

    with mp.workdps(60):
        out = [{"name": name, "n": len(y), "p": len(cols), "x": bits(np.concatenate(cols)), "y": bits(y), "exact": exact(cols, y)}
               for name, cols, y in cs]
    with open(os.path.join(OUT, "htest_ols_weird.json"), "w") as f:
        json.dump(out, f)
    print(f"wrote htest_ols_weird.json ({len(out)} designs)")


def _lcg_ints(seed, count):
    """`count` integers in [−2¹⁹, 2¹⁹), the top 20 bits of a 64-bit linear
    congruential generator. `columns` in tests/htest_ols_oracle.rs draws the same
    stream; change together."""
    out, s = [], seed
    for _ in range(count):
        s = (s * 6364136223846793005 + 1442695040888963407) % 2**64
        out.append((s >> 44) - 2**19)
    return out


def gen_htest_ols_large():
    """The partial F, partial R² and R² of Ols at n = 1e3, 1e4 and 1e5
    (htest_ols_large.json), exact from integer sums and rational elimination. The
    data are not stored: `columns` in tests/htest_ols_oracle.rs builds them from
    `seed`. Columns 1, x1..x4 and y = Σ beta_j x_j + shift + e, every x and e an
    `_lcg_ints` integer over 2¹⁷, x1 moved by `x1_shift`; `tested` is [3, 4]."""
    unit = 2**17

    def rss(gram, xty, yty, cols):
        m = [[Fraction(gram[i][j]) for j in cols] + [Fraction(xty[i])] for i in cols]
        k = len(cols)
        for c in range(k):                           # positive definite: no pivoting
            for r in range(k):
                if r != c:
                    q = m[r][c] / m[c][c]
                    m[r] = [a - q * b for a, b in zip(m[r], m[c])]
        return yty - sum(m[i][k] / m[i][i] * xty[j] for i, j in enumerate(cols))

    out = []
    for name, beta, x1_shift, shift in (("null", [0, 0, 0, 0], 0, 0),
                                        ("covariates", [5, 3, 0, 0], 0, 0),
                                        ("shifted", [5, 3, 0, 0], 2000, 1000000)):
        for n, seed in ((1000, 3), (1000, 4), (10000, 5), (10000, 6), (100000, 7), (100000, 8)):
            v = _lcg_ints(seed, 5 * n)
            x = [v[j * n:(j + 1) * n] for j in range(4)]
            x[0] = [a + x1_shift * unit for a in x[0]]
            y = [sum(b * c[i] for b, c in zip(beta, x)) + shift * unit + v[4 * n + i] for i in range(n)]
            cols = [[unit] * n] + x
            dot = lambda a, b: sum(map(int.__mul__, a, b))
            gram = [[dot(a, b) for b in cols] for a in cols]
            xty, yty = [dot(a, y) for a in cols], dot(y, y)
            full, z, tss = (rss(gram, xty, yty, c) for c in ([0, 1, 2, 3, 4], [0, 1, 2], [0]))
            out.append({"kind": name, "n": n, "seed": seed, "beta": beta, "x1_shift": x1_shift,
                        "shift": shift, "f": float((z - full) / 2 / (full / (n - 5))),
                        "partial_r2": float((z - full) / z), "r_squared": float((tss - full) / tss)})
    with open(os.path.join(OUT, "htest_ols_large.json"), "w") as f:
        json.dump(out, f, indent=0)
    print(f"wrote htest_ols_large.json ({len(out)} designs)")


def gen_htest_cor_near():
    """The correlation test and its Fisher-z CI for |r| from 0.7 up to 1
    (htest_cor_near.json): `u` = 1 − r² exact from the stored f64 pairs, then t,
    p and the CI ends at 60 digits; for n ≤ 8 also the permutation p and largest
    t of 2000 draws of the published stream, from the exact t of each draw. The
    draws take values typed with decimals as those decimals (2.001 is 2001/1000)
    where both samples are below 2**43 steps of a power of ten, and as stored
    elsewhere."""
    rng = np.random.default_rng(20261222)
    a4 = np.arange(1.0, 5.0)
    data = [(f"one point off by {d:g}", a4, a4 + [0, d, 0, 0]) for d in (0.5, 1e-1, 1e-3, 1e-5, 1e-7, 1e-8, 1e-10, 1e-13)]
    data.append(("first pair off", a4, a4 + [1e-8, 0, 0, 0]))
    data.append(("far first x", np.array([1e6, 1, 2, 3, 4, 5]), np.array([3e6, 3, 6.0001, 9, 12, 15])))
    for n in (6, 30, 200):
        for s in (0.7, 0.3, 1e-2, 1e-4, 1e-7, 1e-10):
            a = rng.normal(size=n)
            data.append((f"n {n}, noise {s:g}", a, -0.7 * a + s * rng.normal(size=n)))
    a = rng.normal(size=20)
    data.append(("far from 0", 1000 + a, 1e6 + 3 * a + 1e-3 * rng.normal(size=20)))
    out = []

    def typed(w):
        f = [Fraction(repr(float(v))) for v in w]
        step = math.lcm(*(v.denominator for v in f))
        return f if all(abs(v * step) < 2**43 for v in f) else None

    def t_of(fa, fb):
        n = len(fa)
        ma, mb = sum(fa) / n, sum(fb) / n
        da, db = [v - ma for v in fa], [v - mb for v in fb]
        saa, sbb = sum(v * v for v in da), sum(v * v for v in db)

        def u_t(db):
            sab = sum(v * w for v, w in zip(da, db))
            u = 1 - sab * sab / (saa * sbb)
            q = sab * sab / (saa * sbb) * (n - 2) / u if u else None
            t = mp.inf if q is None else mp.sqrt(mp.mpf(q.numerator) / q.denominator)
            return u, t if sab >= 0 else -t

        return u_t, db

    for name, a, b in data:
        n = len(a)
        u_t, db = t_of(*([Fraction(float(v)) for v in w] for w in (a, b)))
        u, t = u_t(db)
        um = mp.mpf(u.numerator) / u.denominator
        z = mp.sign(t) * mp.log((1 + mp.sqrt(1 - um)) / mp.sqrt(um))
        row = {"name": name, "a": list(map(float, a)), "b": list(map(float, b)), "u": float(um), "t": float(t),
               "p_greater": float(_h_t_side(t, n - 2, "greater")), "p_less": float(_h_t_side(t, n - 2, "less")),
               "p_two_sided": float(_h_t_p(t, n - 2)), "ci": []}
        for level in (0.95, 0.999999):
            half = mp.sqrt(2) * mp.erfinv(mp.mpf(level)) / mp.sqrt(n - 3)
            row["ci"].append([level, float(mp.tanh(z - half)), float(mp.tanh(z + half))])
        if n <= 8:
            ta, tb = typed(a), typed(b)
            if ta and tb:
                u_t, db = t_of(ta, tb)
            seen = {}
            stats = []
            for d in range(2000):
                perm = tuple(_draw_permutation(n, d, 11))
                if perm not in seen:
                    seen[perm] = u_t([db[i] for i in perm])[1]
                stats.append(seen[perm])
            row["perm"] = _perm_p(stats, "two_sided")
        out.append(row)
    with open(os.path.join(OUT, "htest_cor_near.json"), "w") as f:
        json.dump(out, f)
    print(f"wrote htest_cor_near.json ({len(out)} samples)")


# ===========================================================================
# Area: htest_logistic — logistic regression on 0/1 data and the score test of
# one added column. Writes htest_logistic.json. Coefficients and fitted
# probabilities from R glm, the signed score z from statmod::glm.scoretest,
# its normal p-values from R pnorm.
# ===========================================================================
def gen_htest_logistic():
    rng = np.random.default_rng(20261222)
    data = []
    for n, events in ((20, 10), (100, 50), (200, 10)):
        v = np.round(rng.normal(size=n), 6)
        data.append((np.ones((n, 1)), rng.permutation(np.arange(n) < events).astype(float), v))
    for n, beta in ((50, [0.1, 0.8, -0.5]), (120, [0.0, 0.6, -0.4, 0.3]), (200, [-2.5, 0.7, 0.4])):
        x = np.round(np.column_stack([np.ones(n), rng.normal(size=(n, len(beta) - 1))]), 6)
        v = np.round(0.6 * x[:, 1] + rng.normal(size=n), 6)
        eta = x @ np.array(beta) + 0.4 * v
        data.append((x, (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float), v))

    out = []
    for x, y, v in data:
        n, p = x.shape
        xl, yl, vl = (list(map(float, a)) for a in (x.T.ravel(), y, v))
        jobs = [{"func": "logit_coef", "args": [n, p, j + 1] + yl + xl} for j in range(p)]
        jobs += [{"func": "logit_mu", "args": [n, p, i + 1] + yl + xl} for i in range(n)]
        jobs.append({"func": "logit_z", "args": [n, p] + vl + yl + xl})
        r = _run_r(jobs)
        z = r[-1]
        pr = _run_r([{"func": "pnorm", "args": [q, 0, 1]} for q in (z, -z, -abs(z))])
        out.append({"n": n, "p": p, "x": xl, "y": yl, "v": vl, "coef": r[:p], "mu": r[p:-1],
                    "z": z, "p_less": pr[0], "p_greater": pr[1], "p_two_sided": 2 * pr[2]})
    with open(os.path.join(OUT, "htest_logistic.json"), "w") as f:
        json.dump({"cases": out}, f)
    print(f"wrote htest_logistic.json ({len(out)} cases)")


def gen_htest_logistic_skewed():
    """htest_logistic_skewed.json: skewed columns on which full Newton steps
    diverge (R's glm reports coefficients near 1e15 as converged on the first
    set), and one where rounding of a large linear predictor looks like
    separation. Damped Newton in mpmath, to a gradient below 1e-40."""
    data = [
        ([8, 2497, 2, 40, 5, 2048, 11026, 32, 1131, 4, 2, 10, 64, 9],
         [142, 8192, 142, 16, 6, 1, 191, 256, 53, 10, 14840, 29, 690, 464],
         [1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 1]),
        ([53, 15, 421, 8, 36, 8, 8, 5, 4, 27, 9, 1522, 116, 6721, 6, 48, 12, 1, 48],
         [32, 9045, 7420, 512, 22, 381, 4523, 2, 6, 690, 2497, 18090, 11026, 256, 32, 64, 2, 256, 191],
         [0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0]),
        ([4194304, 20, 1449, 5931642, 55109, 19484, 16777216, 11863284, 2965821, 27, 19484, 725, 431, 23726567],
         [3, 10, 3, 14, 7053951, 6, 1246975, 2493949, 27, 4, 2, 77936, 3, 8192],
         [0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0]),
    ]
    out = []
    for a, b, y in data:
        n, p = len(y), 3
        v = [i * 7 % 11 for i in range(n)]
        X = mp.matrix([[1, a[i], b[i]] for i in range(n)])
        fit = lambda c: X * c
        dev = lambda e: 2 * mp.fsum(mp.log1p(mp.exp(-t if yy else t)) for t, yy in zip(e, y))
        c = mp.matrix(p, 1)
        for _ in range(200):
            e = fit(c)
            mu = [1 / (1 + mp.exp(-t)) for t in e]
            w = [m / (1 + mp.exp(t)) for m, t in zip(mu, e)]
            r = mp.matrix([1 / (1 + mp.exp(t)) if yy else -m for t, m, yy in zip(e, mu, y)])
            g = X.T * r
            if mp.norm(g) < mp.mpf(10) ** -40:
                break
            H = X.T * mp.matrix([[w[i] * X[i, j] for j in range(p)] for i in range(n)])
            s = mp.lu_solve(H, g)
            while dev(fit(c + s)) > dev(e):
                s /= 2
            c += s
        else:
            raise AssertionError("no convergence")
        V = mp.matrix(v)
        H = X.T * mp.matrix([[w[i] * X[i, j] for j in range(p)] for i in range(n)])
        u = V - X * mp.lu_solve(H, X.T * mp.matrix([w[i] * V[i] for i in range(n)]))
        z = (u.T * r)[0] / mp.sqrt(mp.fsum(w[i] * u[i] ** 2 for i in range(n)))
        out.append({"n": n, "p": p, "x": [1.0] * n + [float(t) for t in a + b], "y": [float(t) for t in y],
                    "v": [float(t) for t in v], "coef": [float(t) for t in c],
                    "mu": [float(t) for t in mu], "z": float(z)})
    with open(os.path.join(OUT, "htest_logistic_skewed.json"), "w") as f:
        json.dump(out, f)
    print(f"wrote htest_logistic_skewed.json ({len(out)} cases)")


# ===========================================================================
# Area: htest_rankcor — Spearman's and Kendall's tests. Writes rankcor_null.json
# (the null distributions by size) and htest_rankcor.json (samples). Truth is
# from the definitions: orders counted in Python integers, with ties too,
# midranks and pairs in rationals, the corrected Spearman tail and the Pearson
# curve in mpmath. SciPy and R are cross-checks where they compute the same p:
# Kendall's without ties up to n = 100. They do not for an exact Spearman p (R's
# is 0 for a perfect order from n = 10, SciPy's is the t tail), for R's upper
# Kendall tail near 0 (a difference from 1), nor with ties (t and normal tails).
# ===========================================================================
def _spearman_counts(n):
    """Permutations of n by Σ(i − π(i))²/2 = 0, 1, …, as one polynomial in z held
    in one integer with 62 bits a coefficient (20! < 2^62). Rows are added one at a
    time over the sets of columns used, up to half of them, with z^d for the excess
    d over the ascending order of the same columns; the other half is the same with
    rows and columns reversed. Checked in gen_htest_rankcor: by enumeration, by
    the 4th and 6th moments, and against pspearman."""
    w, half, full = 62, n // 2, (1 << n) - 1
    keep, layer = {}, {0: 1}
    for row in range(n - half + 1):
        if row in (half, n - half):
            keep[row] = layer
        nxt = {}
        if row < n - half:
            for used, poly in layer.items():
                add = 0          # Σ (a − j) over the used columns a > j
                above = 0
                for j in range(n - 1, -1, -1):
                    add += above
                    if used >> j & 1:
                        above += 1
                    else:
                        k = used | 1 << j
                        nxt[k] = nxt.get(k, 0) + (poly << w * add)
        layer = nxt
    total = 0
    for used, poly in keep[half].items():
        rest = full & ~used
        cols = [j for j in range(n) if used >> j & 1] + [j for j in range(n) if rest >> j & 1]
        least = sum((i - j) ** 2 for i, j in enumerate(cols)) // 2
        total += (poly * keep[n - half][int(format(rest, f"0{n}b")[::-1], 2)]) << w * least
    return [(total >> w * e) & ((1 << w) - 1) for e in range((n ** 3 - n) // 6 + 1)]


def _spearman_upper(q, n):
    """The corrected t tail of Spearman's r_s, from its definition: the density of
    the beta on (−1, 1) with the variance 1/(n−1), times 1 plus the degree 4 and 6
    terms of its orthogonal polynomials (Gegenbauer, λ = (n−3)/2) that make the 4th
    and 6th moments those of r_s; integrated from x, half a step below
    r_s = 1 − 12q/(n³−n). The two terms are an exponent beside the series of
    src/htest/spearman_fit_table.rs. Not below 1/n!, the tail of the one perfect order."""
    x = 1 - mp.mpf(12 * q + 6) / (n ** 3 - n)
    m4, m6 = (mp.mpf(m.numerator) / m.denominator for m in _spearman_moments(n))
    d4 = m4 - mp.mpf(3) / ((n - 1) * (n + 1))
    d6 = m6 - mp.mpf(15) / ((n - 1) * (n + 1) * (n + 3))
    lam = mp.mpf(n - 3) / 2
    # E[P_k²] of the monic polynomial under the beta density.
    h = lambda k: mp.factorial(k) * mp.rf(2 * lam, k) / (4 ** k * mp.rf(lam, k) * mp.rf(lam + 1, k))
    # ∫_x f·P_k = f(x)(1 − x²)·P_k'(x)/(k(k + n − 3)), with E[P_4] = δ4 and
    # E[P_6] = δ6 − 15·δ4/(n + 7).
    e4 = d4 / (h(4) * 4 * (n + 1))
    e6 = (d6 - 15 * d4 / (n + 7)) / (h(6) * 6 * (n + 3))
    dp4 = 4 * x * (x * x - mp.mpf(3) / (n + 3))
    dp6 = 6 * x * (x ** 4 - 10 * x * x / (n + 7) + mp.mpf(15) / ((n + 5) * (n + 7)))
    f = mp.gamma(mp.mpf(n - 1) / 2) / (mp.sqrt(mp.pi) * mp.gamma(mp.mpf(n - 2) / 2)) * (1 - x * x) ** (mp.mpf(n - 2) / 2)
    tail = mp.betainc(mp.mpf(n - 2) / 2, 0.5, 0, 1 - x * x, regularized=True) / 2
    table = open(os.path.join(OUT, "..", "..", "src", "htest", "spearman_fit_table.rs")).read()
    fit = [[mp.mpf(v) for v in row.split(",")] for row in re.findall(r"&\[([-\d., e]+)\]", table)]
    g = sum(mp.mpf(n) ** (1 - j) * x ** (8 - 2 * j) * mp.polyval(p[::-1], x * x) for j, p in enumerate(fit))
    return max(tail * mp.exp(f * (e4 * dp4 + e6 * dp6) / tail + g), 1 / mp.factorial(n))


def _spearman_moments(n):
    """E r_s⁴ and E r_s⁶ without ties, as fractions."""
    m4 = Fraction(3 * (25 * n ** 3 - 38 * n ** 2 - 35 * n + 72), 25 * n * (n + 1) * (n - 1) ** 3)
    m6 = Fraction(3675 * n ** 8 - 13083 * n ** 7 - 534 * n ** 6 + 71454 * n ** 5 - 68349 * n ** 4
                  - 150243 * n ** 3 + 162840 * n ** 2 + 132480 * n - 86400,
                  245 * n ** 3 * (n + 1) ** 3 * (n - 1) ** 5)
    return m4, m6


def _kendall_counts(n):
    """Permutations of n by their number of inversions, in Python integers."""
    c = [1]
    for j in range(2, n + 1):
        c = [sum(c[max(0, i - j + 1):i + 1]) for i in range(len(c) + j - 1)]
    return c


def _tie_sizes(v):
    return [sum(1 for x in v if x == u) for u in sorted(set(v))]


def _tied_counts(ga, gb, kendall):
    """Arrangements of tie groups ga against gb by score, in Python integers:
    ({score: count}, count of all). Spearman's score is Σ r·q of the doubled
    centred midranks. Each group of `a` takes its values from all groups of `b` at
    once; the counts of a state are one integer, a fixed number of bits a score.
    Checked in gen_htest_rankcor by enumeration."""
    if math.prod(t + 1 for t in ga) < math.prod(t + 1 for t in gb):
        ga, gb = gb, ga
    n = sum(ga)
    total = math.factorial(n) // math.prod(map(math.factorial, ga))
    bits = total.bit_length() + 1
    def ranks(g):
        r = [2 * sum(g[:i]) + t - n for i, t in enumerate(g)]
        step = math.gcd(*(x - r[0] for x in r)) or 1
        return r[0], step, [(x - r[0]) // step for x in r]
    (a0, sa, ra), (b0, sb, rb) = ranks(ga), ranks(gb)
    def picks(free, left):
        """(counts, ways) of every way to take `left` values from `free`."""
        if len(free) == 1:
            return [((left,), math.comb(free[0], left))] if left <= free[0] else []
        return [((x,) + rest, math.comb(free[0], x) * w)
                for x in range(min(left, free[0]) + 1) for rest, w in picks(free[1:], left - x)]
    states, placed, offset = {(0,) * len(gb): 1}, 0, 0
    for t, a in zip(ga, ra):
        nxt = {}
        for used, poly in states.items():
            # The score of one value from each group of b, not below 0.
            gain = [sum(used[:j]) - sum(used[j + 1:]) + placed if kendall else a * b for j, b in enumerate(rb)]
            for take, ways in picks([c - u for c, u in zip(gb, used)], t):
                e = sum(x * g for x, g in zip(take, gain))
                to = tuple(map(sum, zip(used, take)))
                nxt[to] = nxt.get(to, 0) + (poly * ways << bits * e)
        states = nxt
        offset += t * placed
        placed += t
    (poly,), counts, e = states.values(), {}, 0
    while poly:
        if c := poly & ((1 << bits) - 1):
            # Σ(a0 + sa·i)(b0 + sb·j), where Σ r = Σ q = 0.
            counts[e - offset if kendall else sa * sb * e - n * a0 * b0] = c
        poly, e = poly >> bits, e + 1
    assert sum(counts.values()) == total
    return counts, total


def _pearson_p(s, ga, gb, kendall, side):
    """p from the Pearson type I curve with the variance, skewness and kurtosis of
    the null given the ties, half a step inwards. The fourth cumulant of S leaves
    out some terms of ties in both samples."""
    n = sum(ga)
    ff = lambda x, k: math.prod(x - i for i in range(k))
    if kendall:
        fs = lambda g, k: sum(ff(t, k) for t in g)
        d = lambda g, k: sum(ff(g[i], k) * t - g[i] * ff(t, k) for h, t in enumerate(g) for i in range(h))
        q = lambda m: Fraction(-m * (6 * m ** 4 + 15 * m ** 3 + 10 * m ** 2 - 31), 225)
        e = lambda k: Fraction(fs(ga, k) * fs(gb, k), ff(n, k))
        var = (Fraction((ff(n, 3) - fs(ga, 3)) * (ff(n, 3) - fs(gb, 3)), 9 * ff(n, 3))
               + Fraction((ff(n, 2) - fs(ga, 2)) * (ff(n, 2) - fs(gb, 2)), 2 * ff(n, 2)))
        m3 = Fraction(d(ga, 3) * d(gb, 3), ff(n, 4)) + Fraction(3 * d(ga, 2) * d(gb, 2), ff(n, 3))
        k4 = q(n) - sum(map(q, ga + gb)) - (6 * e(5) + 75 * e(4) + 250 * e(3) + 225 * e(2)) / 225
        x, y, pairs = fs(ga, 2) // 2, fs(gb, 2) // 2, ff(n, 2) // 2
        kept = mp.exp(-2 * mp.mpf(x * y) / pairs)
        half = lambda v: (1 + kept if (v - pairs + x + y) % 2 == 0 else 1 - kept) / 2
        step = 2 if x * y == 0 else 1
    else:
        r = lambda g: [2 * sum(g[:i]) + t - n for i, t in enumerate(g)]
        gcd = lambda g: math.gcd(*(v - r(g)[0] for v in r(g)))
        a2, a3, a4, b2, b3, b4 = (sum(t * v ** k for t, v in zip(g, r(g))) for g in (ga, gb) for k in (2, 3, 4))
        var, m3 = Fraction(a2 * b2, n - 1), Fraction(n * a3 * b3, (n - 1) * (n - 2))
        m4 = (Fraction(a4 * b4, n) + Fraction(4 * a4 * b4 + 3 * (a2 ** 2 - a4) * (b2 ** 2 - b4), ff(n, 2))
              + Fraction(6 * (2 * a4 - a2 ** 2) * (2 * b4 - b2 ** 2), ff(n, 3))
              + Fraction((3 * a2 ** 2 - 6 * a4) * (3 * b2 ** 2 - 6 * b4), ff(n, 4)))
        k4 = m4 - 3 * var ** 2
        step = gcd(ga) * gcd(gb)
        half = lambda v: mp.mpf(step) / 2
    f = lambda v: mp.mpf(v.numerator) / v.denominator
    sd = mp.sqrt(f(var))
    def outer(x, sign):
        """P(sign·X ≥ x) for x > 0."""
        z, g, k = (x - half(x)) / sd, sign * f(m3) / sd ** 3, f(k4) / sd ** 4
        r = 6 * (k + 2 - g * g) / (3 * g * g - 2 * k)
        h = (r + 2) * g / mp.sqrt((r + 2) ** 2 * g * g + 16 * (r + 1))
        lo, hi = r * (1 - h) / 2, r * (1 + h) / 2
        return mp.betainc(hi, lo, 0, hi / r - z * mp.sqrt(lo * hi / (r * r * (r + 1))), regularized=True)
    tail = lambda x, sign: outer(x, sign) if x > 0 else 1 - outer(step - x, -sign)
    greater, less = tail(s, 1), tail(-s, -1)
    return {"greater": greater, "less": less, "two_sided": min(1, 2 * min(greater, less))}[side]


def _lattice_p(q, le, top, side):
    """p from `le(q)` = P(Q ≤ q), Q symmetric on 0..top and small for a positive
    correlation."""
    p = {"greater": lambda: le(q), "less": lambda: le(top - q),
         "two_sided": lambda: min(1, 2 * le(min(q, top - q)))}[side]()
    return mp.mpf(p.numerator) / p.denominator if isinstance(p, Fraction) else mp.mpf(p)


def gen_htest_rankcor():
    mp.mp.dps = 60
    failures = []
    counts = {n: _spearman_counts(n) for n in range(3, 21)}
    r_jobs, r_want = [], []
    for n, c in counts.items():
        assert sum(c) == math.factorial(n) and c == c[::-1], n
        if n <= 7:
            brute = [0] * len(c)
            for p in itertools.permutations(range(n)):
                brute[sum((i - v) ** 2 for i, v in enumerate(p)) // 2] += 1
            assert brute == c, n
        if n >= 5:
            r = [1 - Fraction(12 * q, n ** 3 - n) for q in range(len(c))]
            m = tuple(sum(w * v ** k for w, v in zip(c, r)) / math.factorial(n) for k in (4, 6))
            assert m == _spearman_moments(n), n
        for q in (len(c) // 20, len(c) // 5, len(c) // 3):
            r_jobs.append({"func": "spearman_exact", "args": [2 * q, n]})
            r_want.append(sum(c[:q + 1]) / math.factorial(n))
    for j, r, w in zip(r_jobs, _run_r(r_jobs), r_want):
        if r is None or abs(r - w) > CONV_REL * w:
            failures.append((j, r, w))

    # Counts with ties, against all orders of up to 7 values.
    signs = lambda v: [(x > y) - (x < y) for i, x in enumerate(v) for y in v[:i]]
    for ga, gb in (([2, 1, 3], [1, 2, 2, 1]), ([3, 1, 1, 2], [2, 4, 1]), ([1] * 6, [1, 3, 2]), ([2, 5], [3, 1, 3])):
        va, vb = ([i for i, t in enumerate(g) for _ in range(t)] for g in (ga, gb))
        ra, rb = ([2 * sum(y < x for y in v) + v.count(x) - len(v) for x in v] for v in (va, vb))
        brute = [{}, {}]
        for p in itertools.permutations(range(len(vb))):
            sp = sum(x * rb[i] for x, i in zip(ra, p))
            ke = sum(x * y for x, y in zip(signs(va), signs([vb[i] for i in p])))
            for b, v in zip(brute, (sp, ke)):
                b[v] = b.get(v, 0) + 1
        for b, kendall in zip(brute, (False, True)):
            c, total = _tied_counts(ga, gb, kendall)
            f = math.factorial(len(vb))
            assert {k: Fraction(v, total) for k, v in c.items()} == {k: Fraction(v, f) for k, v in b.items()}, (ga, gb)

    # The Pearson curve of S without ties, against the count.
    c = _kendall_counts(101)
    cum, top = list(itertools.accumulate(c)), len(c) - 1
    for d in range(top // 2 - 1100, top // 2, 50):
        want = mp.mpf(cum[d]) / cum[-1]
        got = _pearson_p(top - 2 * d, [1] * 101, [1] * 101, True, "greater")
        if want >= 1e-3 and abs(got / want - 1) > 1e-3:
            failures.append(("pearson kendall 101", d, float(got), float(want)))

    # The corrected tail over the upper half, down to p about 1e-280.
    approx = []
    for n in (21, 22, 25, 33, 50, 100, 301, 1000, 10_000, 100_000, 1_000_000):
        top = (n ** 3 - n) // 6
        for z in (0, 0.01, 0.3, 1, 1.7, 2.5, 3.2, 4, 5, 7, 12, 25, 35):
            r = z / math.sqrt(n - 1)
            if r < 1:
                q = min(int(top / 2 * (1 - r)), (top - 1) // 2)
                approx.append([n, q, float(_spearman_upper(q, n))])
        if n <= 50:
            approx += [[n, q, float(_spearman_upper(q, n))] for q in (0, 1, top // 20)]

    kendall = []
    for n in range(3, 101):
        c = _kendall_counts(n)
        cum = list(itertools.accumulate(c))
        assert cum[-1] == math.factorial(n)
        top = len(c) - 1
        sd = math.sqrt(n * (n - 1) * (2 * n + 5) / 72)
        ds = {0, 1, 2, top // 2 - 1, top // 2, top // 2 + 1, top - 1, top}
        ds |= {int(top / 2 + z * sd) for z in (-9, -5, -3.3, -2.6, -2, -1, 1, 2.6)}
        for d in sorted(d for d in ds if 0 <= d <= top):
            kendall.append([n, d, cum[d] / cum[-1]])
        if n in (3, 10, 33, 60, 100):
            for d in (0, top // 3):
                a = list(range(n))
                sp = float(st.kendalltau(a, _with_inversions(n, d), method="exact", alternative="greater").pvalue)
                if abs(sp - cum[d] / cum[-1]) > CONV_REL * sp:
                    failures.append(("kendall exact", n, d, sp))

    rng = np.random.default_rng(20261223)
    def normals(n):
        return [float(v) for v in rng.normal(size=n)]
    def related(a, k):
        return [k * u + v for u, v in zip(a, normals(len(a)))]
    def levels(n, k):
        return [float(v) for v in rng.integers(0, k, n)]
    cases = []
    for n, k in ((3, 1), (4, 0), (7, 1), (12, 0.8), (14, -0.7), (15, 0.8), (20, 0.9), (30, -0.5), (49, 0.3), (100, 0.4),
                 (101, 0.4), (250, 0.3)):
        a = normals(n)
        cases.append((f"no ties, n {n}", a, related(a, k)))
    for n in (5, 14, 15, 40):
        a, b = list(map(float, range(n))), sorted(normals(n))
        cases += [(f"ascending, n {n}", a, b), (f"descending, n {n}", a, b[::-1])]
    for n, k in ((8, 3), (10, 3), (12, 5), (30, 4), (60, 10), (200, 5), (300, 40)):
        a = levels(n, k)
        cases.append((f"ties, n {n}, {k} levels", a, [v + w for v, w in zip(a, levels(n, k))]))
    a = normals(25)
    cases.append(("ties in b only", a, [float(round(v)) for v in a]))
    cases.append(("ties in a only", [float(round(v)) for v in a], related(a, 0.5)))
    cases.append(("one tie, n 14", [1.0] + [float(v) for v in range(1, 14)], normals(14)))
    cases.append(("ascending with ties", [1.0, 1, 2, 3, 3, 4], [2.0, 2, 5, 6, 6, 9]))
    cases.append(("two levels", levels(50, 2), levels(50, 2)))
    # All but one and all but three values equal, the odd ones in the same places.
    cases.append(("heavy ties, n 1000", [0.0] * 999 + [1.0], [0.0] * 997 + [1.0, 2.0, 3.0]))
    # The documented example of R statpsych::ci.spear: 0.5841, 0.9638.
    cases.append(("statpsych", [21.0, 4, 9, 12, 35, 18, 10, 22, 24, 1, 6, 8, 13, 16, 19],
                  [67.0, 28, 30, 28, 52, 40, 25, 37, 44, 10, 14, 20, 28, 40, 51]))

    rows, jobs, wants = [], [], []
    def gate(label, want, func_args=None, scipy=None):
        want = float(want)
        if func_args is not None:
            jobs.append({"func": "rankcor", "args": func_args}); wants.append((label, want))
        if scipy is not None and not abs(scipy - want) <= CONV_REL * abs(want) + 1e-15 * (abs(want) > 1e-3):
            failures.append((label, "scipy", scipy, want))
    alts = {"less": "less", "greater": "greater", "two_sided": "two-sided"}
    for name, a, b in cases:
        n = len(a)
        ra, rb = ([2 * sum(y < x for y in v) + sum(y == x for y in v) - n for x in v] for v in (a, b))  # 2·rank − n − 1
        sab, saa, sbb = (sum(x * y for x, y in zip(u, v)) for u, v in ((ra, rb), (ra, ra), (rb, rb)))
        r2 = Fraction(sab * sab, saa * sbb)
        sign = (sab > 0) - (sab < 0)
        rho = sign * mp.sqrt(mp.mpf(r2.numerator) / r2.denominator)
        t = sign * mp.inf if r2 == 1 else sign * mp.sqrt((n - 2) * mp.mpf(r2.numerator) / (r2.denominator - r2.numerator))
        s, pa, pb = 0, 0, 0
        for i in range(n):
            for k in range(i):
                u, v = (a[i] > a[k]) - (a[i] < a[k]), (b[i] > b[k]) - (b[i] < b[k])
                s, pa, pb = s + u * v, pa + abs(u), pb + abs(v)
        pairs = n * (n - 1) // 2
        untied = pa == pairs and pb == pairs
        tau = s / mp.sqrt(pa * pb)
        row = {"name": name, "a": a, "b": b, "rho": float(rho), "t": None if r2 == 1 else float(t),
               "s": s, "tau": float(tau), "spearman_p": [], "kendall_p": [], "ci": []}
        args = [float(v) for v in a + b]
        ga, gb = _tie_sizes(a), _tie_sizes(b)
        # One curve where the pairs outside the most common values are many.
        curve = not untied and n >= 60 and min(len(ga), len(gb)) > 2
        assert not curve or (n - max(ga)) * (n - max(gb)) >= 40 * n
        def tied_p(score, kendall, side):
            if curve or untied:
                return _pearson_p(score, ga, gb, kendall, side)
            c, total = counted[kendall]
            up = Fraction(sum(w for v, w in c.items() if v >= score), total)
            down = Fraction(sum(w for v, w in c.items() if v <= score), total)
            p = {"greater": up, "less": down, "two_sided": min(1, 2 * min(up, down))}[side]
            return mp.mpf(p.numerator) / p.denominator
        if not untied and not curve:
            counted = [_tied_counts(ga, gb, kendall) for kendall in (False, True)]
        gate(name + " rho", rho, [1, 0] + args, float(st.spearmanr(a, b).statistic))
        gate(name + " tau", tau, [2, 0] + args, float(st.kendalltau(a, b).statistic))
        for i, side in enumerate(SIDES):
            if untied and n <= 20:
                c, f = counts[n], math.factorial(n)
                p = _lattice_p((saa - sab) // 4, lambda q: Fraction(sum(c[:q + 1]), f), len(c) - 1, side)
            elif untied:
                top = (n ** 3 - n) // 6
                up = lambda q: (_spearman_upper(q, n) if 2 * q < top else
                                1 - _spearman_upper(top - 1 - q, n) if q < top else 1)
                p = _lattice_p((saa - sab) // 4, up, top, side)
            else:
                p = tied_p(sab, False, side)
            row["spearman_p"].append(float(p))
            if untied and n <= 100:
                c = _kendall_counts(n)
                f = math.factorial(n)
                p = _lattice_p((pairs - s) // 2, lambda q: Fraction(sum(c[:q + 1]), f), len(c) - 1, side)
                r_ok = n < 50 and p > 1e-6
                gate(f"{name} kendall {side}", p, [2, 1, i, 1] + args if r_ok else None,
                     float(st.kendalltau(a, b, method="exact", alternative=alts[side]).pvalue))
            else:
                p = tied_p(s, True, side)
            row["kendall_p"].append(float(p))
        if n >= 4:
            for level in (0.95, 0.999):
                half = mp.sqrt(2) * mp.erfinv(mp.mpf(level)) * mp.sqrt((1 + rho * rho / 2) / (n - 3))
                ends = [rho, rho] if r2 == 1 else [mp.tanh(mp.atanh(rho) + e * half) for e in (-1, 1)]
                row["ci"].append([level, *map(float, ends)])
        if name == "statpsych":
            assert [round(v, 4) for v in row["ci"][0][1:]] == [0.5841, 0.9638], row["ci"]
        rows.append(row)
    for (label, want), r in zip(wants, _run_r(jobs)):
        if r is None or abs(r - want) > CONV_REL * abs(want) + 1e-15 * (abs(want) > 1e-3):
            failures.append((label, "R", r, want))
    if failures:
        print("\n*** HTEST_RANKCOR GATE FAILED — no fixture written ***")
        for f_ in failures:
            print("  ", f_)
        sys.exit(1)
    with open(os.path.join(OUT, "rankcor_null.json"), "w") as f:
        half = [[n, c[:len(c) // 2 + 1]] for n, c in counts.items()]
        json.dump({"spearman_counts": half, "spearman_approx": approx, "kendall": kendall}, f)
    with open(os.path.join(OUT, "htest_rankcor.json"), "w") as f:
        json.dump(rows, f)
    print(f"wrote rankcor_null.json and htest_rankcor.json ({len(rows)} samples, {len(jobs)} R checks)")


def _with_inversions(n, d):
    """A permutation of 0..n−1 with d inversions."""
    out, left = [], list(range(n))
    while left:
        k = min(d, len(left) - 1)
        out.append(left.pop(k)); d -= k
    return out


# ===========================================================================
# Area: dist extreme — parameters at the ends of the f64 range, where scipy and
# R overflow or underflow in an intermediate: mpmath only, at the exact f64
# parameters.
# ===========================================================================
def _moment(name, a, m):
    """Moment `m` of distribution `name` at the mpf parameters `a` (the crate's
    parameterisation), from the textbook closed form."""
    var = lambda: _moment(name, a, "variance")
    if m == "sd":
        return mp.sqrt(var())
    if name == "FisherF":
        d, n = a
        return {"variance": lambda: 2 * n**2 * (d + n - 2) / (d * (n - 2)**2 * (n - 4))}[m]()
    if name == "Weibull":
        g = lambda i: mp.gamma(1 + i / a[0])
        return {"mean": lambda: a[1] * g(1), "variance": lambda: a[1]**2 * (g(2) - g(1)**2)}[m]()
    if name == "LogNormal":
        mu, s2 = a[0], a[1]**2
        return {"variance": lambda: mp.expm1(s2) * mp.exp(2 * mu + s2)}[m]()
    return {
        ("Normal", "variance"): lambda: a[1]**2,
        ("Uniform", "variance"): lambda: (a[1] - a[0])**2 / 12,
        ("Exponential", "variance"): lambda: a[0]**-2,
        ("ChiSquared", "variance"): lambda: 2 * a[0],
        ("ChiSquared", "skewness"): lambda: mp.sqrt(8 / a[0]),
        ("Cauchy", "entropy"): lambda: mp.log(4 * mp.pi * a[1]),
        ("Gamma", "variance"): lambda: a[0] / a[1]**2,
        ("Beta", "mean"): lambda: a[0] / (a[0] + a[1]),
        ("Beta", "variance"): lambda: a[0] * a[1] / ((a[0] + a[1])**2 * (a[0] + a[1] + 1)),
        ("InverseGaussian", "variance"): lambda: a[0]**3 / a[1],
        ("InverseGaussian", "skewness"): lambda: 3 * mp.sqrt(a[0] / a[1]),
        ("InverseGaussian", "kurtosis"): lambda: 15 * a[0] / a[1],
        ("Geometric", "variance"): lambda: (1 - a[0]) / a[0]**2,
        ("NegBinomial", "mean"): lambda: a[0] * (1 - a[1]) / a[1],
        ("NegBinomial", "variance"): lambda: a[0] * (1 - a[1]) / a[1]**2,
    }[name, m]()


def gen_dist_moments_extreme():
    """dist_moments_extreme.json: [distribution, parameters, moment, value]
    where the moment is a normal f64 but its textbook formula leaves the f64
    range on the way."""
    points = [
        ("Normal", [0.0, 1e200], "sd"), ("Normal", [0.0, 1e-170], "sd"),
        ("ChiSquared", [1.5e308], "sd"), ("ChiSquared", [2.3e-308], "skewness"),
        ("FisherF", [5.0, 1e110], "variance"), ("FisherF", [1e100, 1e100], "variance"),
        ("FisherF", [1e-300, 1e10], "variance"), ("FisherF", [1e-305, 4.000000000000001], "sd"),
        ("Uniform", [-1e308, 1.5e308], "sd"), ("Uniform", [0.0, 1e-200], "sd"),
        ("Exponential", [1e200], "sd"), ("Exponential", [1e-200], "sd"),
        ("Cauchy", [0.0, 1e308], "entropy"), ("Cauchy", [0.0, 0.08], "entropy"),
        ("Weibull", [0.005, 1e-300], "mean"), ("Weibull", [0.008, 1e-200], "sd"),
        ("Weibull", [0.02, 1e-158], "variance"), ("Weibull", [30.0, 1e-170], "sd"),
        ("Weibull", [1.5, 1e200], "sd"),
        ("LogNormal", [-670.0, 24.5], "variance"), ("LogNormal", [0.0, 1e-170], "sd"),
        ("LogNormal", [600.0, 1.0], "sd"), ("LogNormal", [-700.0, 30.0], "sd"),
        ("Gamma", [1e200, 1e160], "variance"), ("Gamma", [1e-100, 1e-165], "variance"),
        ("Gamma", [1e10, 1e200], "sd"),
        ("Beta", [1e308, 1.2e308], "mean"), ("Beta", [1e-200, 1e200], "sd"),
        ("Beta", [1e308, 1.2e308], "sd"),
        ("InverseGaussian", [1e120, 1e120], "variance"), ("InverseGaussian", [1e-120, 1e-100], "variance"),
        ("InverseGaussian", [1e200, 1e300], "sd"), ("InverseGaussian", [1e-160, 1e200], "skewness"),
        ("InverseGaussian", [1e308, 1e10], "kurtosis"),
        ("Geometric", [8e-155], "variance"), ("Geometric", [1e-200], "sd"),
        ("NegBinomial", [1e-320, 1.1102230246251565e-16], "mean"),
        ("NegBinomial", [1e-320, 1.1102230246251565e-16], "variance"),
        ("NegBinomial", [1e-300, 0.9999999999999999], "sd"), ("NegBinomial", [1e300, 1e-10], "sd"),
        ("NegBinomial", [1e-200, 1e-200], "variance"), ("NegBinomial", [1e-300, 2.2250738585072014e-308], "mean"),
    ]
    rows = []
    for name, a, m in points:
        # The Weibull differences and expm1 cancel by up to about 340 digits.
        with mp.workdps(400):
            v = _f64(_moment(name, [mp.mpf(x) for x in a], m))
        assert v is not None and abs(v) > 2.3e-308, (name, a, m, v)
        rows.append([name, a, m, v])
    with open(os.path.join(OUT, "dist_moments_extreme.json"), "w") as f:
        json.dump(rows, f, indent=0)
    print(f"wrote dist_moments_extreme.json ({len(rows)} rows)")


def gen_dist_moments():
    """dist_moments.json: [distribution, parameters (the crate's), moment, value]
    for every skewness, excess kurtosis, entropy, mean, variance and sd the crate
    provides, from SciPy's own formulas; null where SciPy has nan or ∞."""
    m2, m4 = ["mean", "variance", "sd"], ["mean", "variance", "sd", "skewness", "kurtosis"]
    types = [
        ("Normal", lambda m, s: st.norm(m, s), m4 + ["entropy"], [[1.5, 2.5], [-3.0, 0.2]]),
        ("StudentT", st.t, m4, [[0.8], [1.5], [2.5], [3.5], [5.0], [30.0]]),
        ("ChiSquared", st.chi2, m4, [[0.7], [3.0], [50.0]]),
        ("FisherF", st.f, m2, [[3.0, 1.5], [3.0, 3.5], [3.0, 7.0], [12.0, 30.0]]),
        ("Uniform", lambda a, b: st.uniform(a, b - a), m4 + ["entropy"], [[-1.0, 4.0], [0.0, 0.3]]),
        ("Exponential", lambda r: st.expon(scale=1 / r), m4 + ["entropy"], [[0.4], [7.0]]),
        ("Cauchy", st.cauchy, m4 + ["entropy"], [[1.0, 2.5]]),
        ("Weibull", lambda k, s: st.weibull_min(k, scale=s), m2, [[0.8, 2.0], [3.5, 0.6]]),
        ("LogNormal", lambda m, s: st.lognorm(s, scale=math.exp(m)), m2, [[0.5, 0.3], [-1.0, 1.4]]),
        ("Gamma", lambda a, r: st.gamma(a, scale=1 / r), m4, [[0.6, 3.0], [9.0, 0.5]]),
        ("Beta", st.beta, m2, [[0.5, 0.7], [2.0, 5.0], [40.0, 3.0]]),
        ("InverseGaussian", lambda m, l: st.invgauss(m / l, scale=l), m4, [[1.5, 4.0], [3.0, 0.8]]),
        ("Bernoulli", st.bernoulli, m2, [[0.25], [0.9]]),
        ("Binomial", st.binom, m2, [[12, 0.3], [400, 0.85]]),
        ("Poisson", st.poisson, m4, [[0.4], [30.0]]),
        ("Geometric", st.geom, m2, [[0.2], [0.75]]),
        ("NegBinomial", st.nbinom, m2, [[2.5, 0.4], [20.0, 0.75]]),
        ("Hypergeometric", st.hypergeom, m2, [[50, 12, 9], [1000, 400, 30]]),
    ]
    rows = []
    for name, make, moments, params in types:
        for a in params:
            d = make(*a)
            mvsk = [float(v) for v in d.stats(moments="mvsk")]
            val = {"mean": mvsk[0], "variance": mvsk[1], "sd": float(d.std()),
                   "skewness": mvsk[2], "kurtosis": mvsk[3], "entropy": float(d.entropy())}
            rows += [[name, a, m, val[m] if math.isfinite(val[m]) else None] for m in moments]
    with open(os.path.join(OUT, "dist_moments.json"), "w") as f:
        json.dump(rows, f, indent=0)
    print(f"wrote dist_moments.json ({len(rows)} rows)")


# ===========================================================================
# Area: htest_signedrank — the Wilcoxon signed-rank test. Truth: every sign of
# every nonzero difference equally likely, given the midranks of |d| with the
# zeros ranked, counted in Python integers. R (exact = TRUE) checks every row,
# scipy those without ties and zeros: with ties its method="exact" uses the
# counts of untied ranks.
# ===========================================================================
def _signed_ranks(d):
    """The doubled midranks of |d|, 0 for a zero difference."""
    size = sorted(abs(v) for v in d)
    return [0 if v == 0 else bisect_left(size, abs(v)) + bisect_right(size, abs(v)) + 1 for v in d]


def _subset_counts(ranks, top):
    """The number of subsets of `ranks` with each sum up to `top`: the digits of
    the generating function, held in one integer."""
    digit = len(ranks) + 1
    g = 1
    for r in ranks:
        g = (g + (g << (r * digit))) & ((1 << ((top + 1) * digit)) - 1)
    mask = (1 << digit) - 1
    raw = g.to_bytes((top + 1) * digit // 8 + 1, "little")
    return [int.from_bytes(raw[i * digit // 8:(i + 1) * digit // 8 + 1], "little") >> (i * digit % 8) & mask
            for i in range(top + 1)]


def _signs_for(ranks, twice_w):
    """+1 or -1 for each rank, so that the ranks with +1 sum to twice_w: from the
    largest down, an odd one first where the sum is odd."""
    signs = [-1] * len(ranks)
    order = sorted(range(len(ranks)), key=lambda i: -ranks[i])
    if twice_w % 2:
        order.sort(key=lambda i: ranks[i] % 2 == 0)
        signs[order[0]], twice_w = 1, twice_w - ranks[order[0]]
        order = sorted(order[1:], key=lambda i: -ranks[i])
    for i in order:
        if 0 < ranks[i] <= twice_w:
            signs[i], twice_w = 1, twice_w - ranks[i]
    assert twice_w == 0
    return signs


def _signed_rank_contour(ranks, s):
    """P(S <= s) by the mean of prod (1 + z^r)/2 * z^-s/(1 - z) over a circle, at 40
    digits, for ranks that are all even but one tied pair: only the angles near 0
    and near the half period count."""
    n, centre, sd = len(ranks), sum(ranks) / 2, math.sqrt(sum(r * r for r in ranks)) / 2
    x = (centre - s) / sd
    sigma = (x + math.sqrt(x * x + 8)) / (2 * sd)
    ln_g = sigma * s + sum(math.log1p(math.exp(-sigma * r)) for r in ranks) - n * math.log(2)
    points = 2 * math.ceil((70 - ln_g) / sigma / 2)
    reach = int(13 / sd / (2 * math.pi) * points) + 1
    tail = mp.mpf(0)
    for l in list(range(reach + 1)) + [points // 2 - k for k in range(reach + 1)]:
        z = mp.exp(mp.mpc(-sigma, 2 * mp.pi * l / points))
        g, power, last = mp.mpc(1), mp.mpc(1), 0
        steps = {}
        for r in ranks:
            if r - last not in steps:
                steps[r - last] = z ** (r - last)
            power, last = power * steps[r - last], r
            g *= (1 + power) / 2
        term = (g * z ** -s / (1 - z)).real
        tail += term if l in (0, points // 2) else 2 * term
    return tail / points


def gen_htest_signedrank():
    mp.mp.dps = 40
    rng = np.random.default_rng(20261226)
    def levels(n, k, share, zeros=0):
        d = [int(v) for v in rng.integers(1, k + 1, n - zeros)] + [0] * zeros
        return [v if rng.random() < share else -v for v in d]
    def untied(n, share):
        return [int(v) if rng.random() < share else -int(v) for v in rng.permutation(np.arange(1, n + 1))]
    def with_w(n, w):
        return [r * s for r, s in zip(range(1, n + 1), _signs_for([2 * r for r in range(1, n + 1)], 2 * w))]
    pair = untied(400, 0.55)
    pair[pair.index(200) if 200 in pair else pair.index(-200)] = 201
    cases = [
        [1, -2], [0, 3], [2, 2], [1, 1, -2, 3, 3], [0, 0, 1, -1, 2, 5, -7],
        untied(12, 0.7), levels(12, 4, 0.7), levels(13, 4, 0.7, 4),
        untied(30, 0.6), levels(30, 5, 0.3), untied(41, 0.7), levels(60, 3, 0.75, 20),
        untied(123, 0.5), untied(125, 0.5), untied(200, 0.45), levels(200, 40, 0.6),
        with_w(201, 6500), with_w(201, 3000), with_w(300, 13000), with_w(400, 38000),
        with_w(400, 26000), with_w(400, 9000), pair,
        levels(271, 200, 0.55), levels(272, 200, 0.55), levels(272, 200, 0.45, 1),
        levels(400, 2, 0.55), levels(400, 12, 0.6), levels(400, 300, 0.42, 30),
        [1] * 180 + [-1] * 180 + [v if v % 3 else -v for v in range(2, 42)],
    ]
    rows, jobs = [], []
    for d in cases:
        ranks = _signed_ranks(d)
        w = sum(r for r, v in zip(ranks, d) if v > 0)
        unit = math.gcd(*ranks)
        reduced = [r // unit for r in ranks if r > 0]
        c = _subset_counts(reduced, sum(reduced))
        all_ = sum(c)
        assert all_ == 2 ** len(reduced) and c == c[::-1]
        lo, hi = Fraction(sum(c[:w // unit + 1]), all_), Fraction(sum(c[w // unit:]), all_)
        tied = len(set(reduced)) < len(reduced) or 0 in d
        for side in SIDES:
            p = {"less": lo, "greater": hi, "two_sided": min(Fraction(1), 2 * min(lo, hi))}[side]
            sp = None
            if not tied:
                sp = float(st.wilcoxon(d, alternative=side.replace("_", "-"), method="exact").pvalue)
            jobs.append({"func": "signed_rank", "args": [SIDES.index(side)] + d})
            rows.append({"d": d, "side": side, "w": w / 2, "p": float(p), "scipy_p": sp,
                         "rank_biserial": float(Fraction(2 * w - sum(ranks), sum(ranks)))})
    failures = []
    for row, r in zip(rows, _run_r(jobs)):
        row["r_p"] = r
        for src in ("r_p", "scipy_p"):
            v = row[src]
            if v is None and src == "scipy_p":
                continue
            if v is None or abs(v - row["p"]) > CONV_REL * row["p"]:
                failures.append((len(row["d"]), row["side"], src, v, row["p"]))

    # Past the reach of the counts: the ranks 1..=n with one tied pair.
    def one_pair(n):
        return [2 * r for r in range(1, n // 2)] + [n + 1] * 2 + [2 * r for r in range(n // 2 + 2, n + 1)]
    ranks = one_pair(120)
    c = _subset_counts(ranks, sum(ranks) // 2)
    for s in (5000, 6001):
        got, want = _signed_rank_contour(ranks, s), Fraction(sum(c[:s + 1]), 2 ** 120)
        if abs(got * want.denominator / want.numerator - 1) > 1e-20:
            failures.append(("contour", s, float(got), float(want)))
    large = []
    for n, s in ((3000, 4_300_001), (3000, 3_600_000), (20_000, 196_743_891)):
        large.append([n, s, float(_signed_rank_contour(one_pair(n), s))])
    if failures:
        print("\n*** HTEST_SIGNEDRANK GATE FAILED — no fixture written ***")
        for f_ in failures:
            print("  ", f_)
        sys.exit(1)
    with open(os.path.join(OUT, "htest_signedrank.json"), "w") as f:
        json.dump({"rows": rows, "large": large}, f)
    print(f"wrote htest_signedrank.json ({len(rows)} rows, {len(large)} large)")


def _ad_truth(dist, x):
    """A² of `x` against `dist` by the textbook sum,
    −n − (1/n)·Σ (2i − 1)·[ln F(x_(i)) + ln S(x_(n+1−i))], at the working precision."""
    logs = {"normal": lambda v: (mp.log(mp.ncdf(v)), mp.log(mp.ncdf(-v))),
            "uniform": lambda v: (mp.log(v), mp.log(1 - v)),
            "exponential": lambda v: (mp.log(-mp.expm1(-v)), -v)}[dist]
    n = len(x)
    pairs = [logs(v) for v in sorted(mp.mpf(v) for v in x)]
    return -n - mp.fsum((2 * i + 1) * (pairs[i][0] + pairs[n - 1 - i][1]) for i in range(n)) / n


def _ad2_truth(a, b):
    """The two-sample A² = (1/(m·n))·Σ_j l_j·(N·M_j − m·B_j)²/(B_j·(N − B_j)) over the tie groups but the last,
    and the share of the C(N, m) splits of the pooled values with one at least as large, as fractions."""
    pooled = sorted(set(a + b))
    sizes = [(a + b).count(v) for v in pooled]
    m, big = len(a), len(a) + len(b)
    ends = list(itertools.accumulate(sizes))[:-1]
    unit = math.lcm(*(e * (big - e) for e in ends))
    weight = [t * unit // (e * (big - e)) for t, e in zip(sizes, ends)]
    # For each count of A so far: how many ways lead to each value of m·n·unit·A².
    ways, seen, stat = {0: {0: 1}}, 0, 0
    for v, t, e, w in zip(pooled, sizes, ends, weight):
        seen += a.count(v)
        stat += w * (big * seen - m * e) ** 2
        after = {}
        for k, by_stat in ways.items():
            for x in range(min(t, m - k) + 1):
                to, add = after.setdefault(k + x, {}), w * (big * (k + x) - m * e) ** 2
                for q, c in by_stat.items():
                    to[q + add] = to.get(q + add, 0) + c * math.comb(t, x)
        ways = after
    hit = total = 0
    for k, by_stat in ways.items():
        last = math.comb(sizes[-1], m - k)
        total += last * sum(by_stat.values())
        hit += last * sum(c for q, c in by_stat.items() if q >= stat)
    assert total == math.comb(big, m)
    return Fraction(stat, m * (big - m) * unit), Fraction(hit, total)


def _ad2_simulated(rng, runs, m, tail, draws=1_000_000):
    """A split of tie groups, given as runs of (how many groups, their size), with A² near its upper `tail`
    quantile: the counts of the first sample of `m` values in the groups, the share of `draws` other random
    splits with an A² at least as large, and its standard error."""
    sizes = [size for groups, size in runs for _ in range(groups)]
    big, batch = sum(sizes), 100_000

    def draw():
        seen, left, stat, counts = 0, np.full(batch, m), np.zeros(batch), []
        for size in sizes[:-1]:
            counts.append(rng.hypergeometric(size, big - seen - size, left))
            seen, left = seen + size, left - counts[-1]
            stat += size / (seen * (big - seen)) * (big * (m - left) - m * seen).astype(float) ** 2
        return stat, [*counts, left]

    stat, counts = draw()
    at = np.argsort(-stat)[int(tail * batch)]
    # Equal A² can differ by rounding.
    least = stat[at] * (1 - 1e-11)
    p = sum(int((draw()[0] >= least).sum()) for _ in range(draws // batch)) / draws
    return [int(c[at]) for c in counts], p, math.sqrt(p * (1 - p) / draws)


def _ad2_sd(m, n):
    """sd of the two-sample A², which SciPy divides by (Scholz & Stephens 1987, k = 2)."""
    big, h_n = m + n, Fraction(1, m) + Fraction(1, n)
    h = sum(Fraction(1, i) for i in range(1, big))
    g = sum(Fraction(1, (big - i) * j) for i in range(1, big - 1) for j in range(i + 1, big))
    a = (4 * g - 6) + (10 - 6 * g) * h_n
    b = (2 * g - 4) * 4 + 16 * h + (2 * g - 14 * h - 4) * h_n - 8 * h + 4 * g - 6
    c = (6 * h + 2 * g - 2) * 4 + (4 * h - 4 * g + 6) * 2 + (2 * h - 6) * h_n + 4 * h
    d = (2 * h + 6) * 4 - 8 * h
    return math.sqrt((a * big**3 + b * big**2 + c * big + d) / ((big - 1) * (big - 2) * (big - 3)))


def gen_htest_ad():
    mp.mp.dps = 60
    rng = np.random.default_rng(20261230)
    frozen = {"normal": st.norm, "uniform": st.uniform, "exponential": st.expon}
    rows, failures = [], []

    def add(dist, x, stored):
        a2 = _ad_truth(dist, x)
        fit = st.goodness_of_fit(frozen[dist], x, known_params={"loc": 0, "scale": 1},
                                 statistic="ad", n_mc_samples=1, rng=1)
        if abs(float(fit.statistic) - a2) > CONV_REL * max(a2, 1):
            failures.append((dist, len(x), float(fit.statistic), float(a2)))
        rows.append({"dist": dist, "n": len(x), **stored, "a2": float(a2)})

    for n in (1, 2, 5, 20, 300):
        for dist, draw in (("normal", rng.standard_normal), ("uniform", rng.random),
                           ("exponential", rng.standard_exponential)):
            x = [float(v) for v in draw(n)]
            add(dist, x, {"x": x})
    for n, far in ((5, (30.0,)), (5, (-40.0, 40.0)), (20, (7.0,)), (20, (8.0,)), (20, (-9.0,)),
                   (20, (30.0,)), (300, (-8.0, 9.0)), (300, (40.0,))):
        x = [float(v) for v in rng.standard_normal(n - len(far))] + list(far)
        add("normal", x, {"x": x})
    # A survival function below f64, and a cdf near 0.
    x = [1e-9, 0.25, 1.5, 3.0, 800.0]
    add("exponential", x, {"x": x})
    # x_i = quantile((i − ½)/n) + shift, which the test forms itself. A² is the
    # least one of its n at shift 0: up to n = 27 the crate stores it for each n.
    for n, dist, shift in ([(n, "uniform", 0.0) for n in (*range(1, 29), 300, 20_000)]
                           + [(20_000, "normal", 0.01), (20_000, "normal", -0.1), (20_000, "exponential", 0.02),
                              (200_000, "normal", 0.01), (200_000, "exponential", 0.02)]):
        level = (np.arange(1, n + 1) - 0.5) / n
        add(dist, [float(v) + shift for v in frozen[dist].ppf(level)], {"shift": shift})

    # Normality: A² of z = (x − mean)/sd, sd with n − 1. Long samples in few digits, to keep the file small.
    normality = []

    def add_normality(x):
        v = [mp.mpf(t) for t in x]
        mean = mp.fsum(v) / len(v)
        sd = mp.sqrt(mp.fsum((t - mean) ** 2 for t in v) / (len(v) - 1))
        z = [(t - mean) / sd for t in v]
        a2 = _ad_truth("normal", z)
        got = float(st.anderson(np.array(x), "norm").statistic)
        if abs(got - a2) > CONV_REL * max(a2, 1):
            failures.append(("normality", len(x), got, float(a2)))
        normality.append({"n": len(x), "x": x, "a2": float(a2)})
        return z

    for n in (3, 8, 12, 300, 2000):
        x = [float(v) for v in rng.standard_normal(n)]
        add_normality(x if n < 300 else [round(v, 3) for v in x])
    z = add_normality([round(float(v), 3) for v in rng.standard_normal(1999)] + [200.0])
    if mp.ncdf(-max(z)) > 5e-324:
        failures.append(("normality: the outlier is not below f64", float(max(z))))

    # Two samples, against every split.
    two = []

    def add_two(a, b):
        a, b = [float(v) for v in a], [float(v) for v in b]
        a2, p = _ad2_truth(a, b)
        if len(a) + len(b) > 3:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                got = float(st.anderson_ksamp([a, b], midrank=False).statistic)
            want = (float(a2) - 1) / _ad2_sd(len(a), len(b))
            if abs(got - want) > CONV_REL * max(abs(want), 1):
                failures.append(("two samples", a, b, got, want))
        two.append({"a": a, "b": b, "a2": float(a2), "p": float(p)})

    for m, n in ((1, 1), (1, 2), (1, 9), (2, 2), (2, 7), (3, 3), (3, 10), (4, 6), (5, 5), (6, 9), (8, 8), (10, 10)):
        for shift in (0, 1, 9):
            x = [float(v) for v in rng.standard_normal(m + n)]
            add_two(x[:m], [v + shift for v in x[m:]])
    for m, n in ((1, 6), (2, 2), (4, 7), (7, 8), (10, 10)):
        for levels in (2, 3, 6):
            x = [int(v) for v in rng.integers(0, levels, m + n)]
            if len(set(x)) > 1:
                add_two(x[:m], x[m:])
        # Half of the values equal, below or above the others.
        for sign in (1, -1):
            x = [sign * max(0.0, round(float(v), 1)) for v in rng.standard_normal(m + n)]
            if len(set(x)) > 1:
                add_two(x[:m], x[m:])

    # Two large samples, against random splits. The first row has few enough of them for every split.
    levels = [float(v) for v in range(20) for _ in range(250)]
    a = [0.0, 1.0]
    p = float(_ad2_truth(a, levels)[1])
    large = [{"name": "2 v 5000, 20 levels", "runs": [[2, 251], [18, 250]], "in_a": [1, 1] + [0] * 18, "p": p, "se": 0}]
    rng = np.random.default_rng(20261231)
    for name, m, tail, runs, *draws in (
        ("57 v 571, 603 equal", 57, 0.01, [[24, 1], [1, 603], [1, 1]]),
        ("20 v 1e6, 70 outside", 20, 0.0014, [[1, 1_000_020 - 70], [70, 1]]),
        ("300 v 300, ones and pairs", 300, 0.01, [[1, 1], [1, 2]] * 200),
        ("1000 v 1000, 81 above", 1000, 0.0201, [[1, 1919], [81, 1]], 4_000_000),
        ("1000 v 1000, 200 below, 100 above", 1000, 0.01, [[40, 5], [1, 1700], [20, 5]]),
        ("250 v 250, 200 below, 180 above", 250, 0.01, [[20, 10], [1, 120], [18, 10]]),
        ("250 000 v 250 000, 2000 outside", 250_000, 0.001, [[50, 20], [1, 498_000], [50, 20]]),
    ):
        in_a, p, se = _ad2_simulated(rng, runs, m, tail, *draws)
        large.append({"name": name, "runs": runs, "in_a": in_a, "p": p, "se": se})
    if failures:
        print("\n*** HTEST_AD GATE FAILED — no fixture written ***")
        for f_ in failures:
            print("  ", f_)
        sys.exit(1)
    with open(os.path.join(OUT, "htest_ad.json"), "w") as f:
        json.dump({"known": rows, "normality": normality, "two": two, "two_large": large}, f, indent=0)
    print(f"wrote htest_ad.json ({len(rows)} known, {len(normality)} normality, {len(two)} + {len(large)} two-sample)")


AREAS = {
    "special":      gen_special,
    "htest":        gen_htest,
    "dist":         gen_dist_moments,
    "density":      gen_density,
    "transform":    gen_transform,
    "descriptives": gen_descriptives,
    "dist_extreme": gen_dist_moments_extreme,
    "htest_fits":   lambda: (gen_htest_fits(), gen_htest_prop_ci()),
    "htest_perm":   gen_htest_perm,
    "htest_rank":   lambda: (gen_htest_rank(), gen_htest_bm(), gen_htest_ks2(), gen_htest_skew(), gen_htest_ks1(), gen_htest_fisher(), gen_htest_table2()),
    "multi":        gen_multi,
    "linalg":       gen_linalg,
    "linalg_scales": gen_linalg_scales,
    "htest_ols":    gen_htest_ols,
    "htest_ols_weird": gen_htest_ols_weird,
    "htest_ols_large": gen_htest_ols_large,
    "htest_cor_near": gen_htest_cor_near,
    "htest_logistic": gen_htest_logistic,
    "htest_logistic_skewed": gen_htest_logistic_skewed,
    "htest_rankcor": gen_htest_rankcor,
    "htest_signedrank": gen_htest_signedrank,
    "htest_ad":     gen_htest_ad,
}


def main():
    selected = sys.argv[1:] or list(AREAS)
    unknown = [s for s in selected if s not in AREAS]
    if unknown:
        sys.exit(f"unknown area(s): {unknown}; choose from {list(AREAS)}")
    for name in selected:
        print(f"=== {name} ===")
        AREAS[name]()


if __name__ == "__main__":
    main()
