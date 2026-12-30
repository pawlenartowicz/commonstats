//! `htest`.
use super::*;

fn fit_err_ok(x: &[f64], e: &StatError) -> Option<String> {
    let ok = match e {
        StatError::EmptyInput => x.is_empty(),
        StatError::MismatchedLengths { .. } => true,
        _ => false,
    };
    (!ok).then(|| format!("unexpected fit error {e:?}"))
}

/// `d`: the differences from 0, up to a common factor.
fn signed_rank_checks(c: &mut Ctx, lab: &str, f: &OneSample, d: &[f64]) {
    let h = OneSampleH::SignedRank { mu0: 0.0 };
    let hl = "OneSampleH::SignedRank { mu0: 0.0 }";
    let nan = d.iter().any(|v| v.is_nan());
    let zero = d.iter().all(|&v| v == 0.0);
    for s in SIDES {
        for m in [Method::Analytic, PERM20] {
            cl(
                c,
                format!("{lab}.test({hl}, {}, {})", side_lit(s), meth_lit(m)),
                || twice(|| f.test(h, s, m)),
                move |r| match r {
                    // No difference to rank: W⁺ is 0 and p is 0/0.
                    (Ok(t), Ok(_)) if zero => (t.statistic != 0.0 || !t.p_value.is_nan())
                        .then(|| format!("{t:?}, documented W⁺ = 0 and p NaN")),
                    _ if nan => tr_chk(r, Exp::OkNan { df: false }),
                    _ => tr_chk(r, Exp::Ok),
                },
            );
        }
    }
    cl(
        c,
        format!("{lab}.ci({hl}, 0.95)"),
        || f.ci(h, 0.95),
        |r| {
            (!matches!(r, Err(e) if is_unsupported(e)))
                .then(|| format!("{r:?}, documented Unsupported"))
        },
    );
    for k in KINDS.into_iter().chain([EffectKind::RankBiserial]) {
        let allowed = matches!(k, EffectKind::Default | EffectKind::RankBiserial);
        cl(
            c,
            format!("{lab}.effect_size({hl}, {k:?})"),
            || f.effect_size(h, k),
            move |r| es_chk_nan(nan || zero, allowed, r),
        );
    }
}

/// `x`: the fitted values. NaN is accepted where `x` has NaN or ±inf, or is
/// constant at `mu0` (0/0); a NaN `mu0` must be `DomainError`.
fn onesample_checks(c: &mut Ctx, lab: &str, f: &OneSample, x: &[f64]) {
    signed_rank_checks(c, lab, f, x);
    let norm = Normal::new(0.0, 1.0).unwrap();
    let h = OneSampleH::AndersonDarling { dist: &norm };
    let nan = x.iter().any(|v| v.is_nan());
    cl(
        c,
        format!(
            "{lab}.test(OneSampleH::AndersonDarling {{ dist: &Normal::new(0.0, 1.0).unwrap() }}, Sidedness::TwoSided, Method::Analytic)"
        ),
        || twice(|| f.test(h, Sidedness::TwoSided, Method::Analytic)),
        move |r| match r {
            (Ok(t), Ok(_)) if nan => (!t.statistic.is_nan() || !t.p_value.is_nan())
                .then(|| format!("{t:?}, documented NaN")),
            _ => tr_chk(r, Exp::Ok),
        },
    );
    let few = x.len() < 3 && !nan;
    let undefined = nonfinite(x) || constant(x);
    cl(
        c,
        format!("{lab}.test(OneSampleH::Normality, Sidedness::TwoSided, Method::Analytic)"),
        || twice(|| f.test(OneSampleH::Normality, Sidedness::TwoSided, Method::Analytic)),
        move |r| match r {
            _ if few => tr_chk(r, Exp::Err(is_few)),
            (Ok(t), Ok(_)) if undefined => (!t.statistic.is_nan() || !t.p_value.is_nan())
                .then(|| format!("{t:?}, documented NaN")),
            _ => tr_chk(r, Exp::Ok),
        },
    );
    for mu0 in [0.0, 1e308, NAN] {
        let h = OneSampleH::Mean { mu0 };
        let hl = format!("OneSampleH::Mean {{ mu0: {} }}", lit(mu0));
        let nan_ok = nonfinite(x) || (constant(x) && x[0] == mu0);
        // One value has no sd.
        let one = x.len() == 1;
        let exp = if mu0.is_nan() {
            Exp::Err(is_domain)
        } else if one {
            Exp::Err(is_few)
        } else if nan_ok {
            Exp::OkNan { df: false }
        } else {
            Exp::Ok
        };
        for s in SIDES {
            cl(
                c,
                format!("{lab}.test({hl}, {}, Method::Analytic)", side_lit(s)),
                || twice(|| f.test(h, s, Method::Analytic)),
                move |r| tr_chk(r, exp),
            );
        }
        if mu0.is_nan() {
            cl(
                c,
                format!("{lab}.ci({hl}, 0.95)"),
                || f.ci(h, 0.95),
                |r| {
                    (!matches!(r, Err(e) if is_domain(e)))
                        .then(|| format!("{r:?}, documented DomainError"))
                },
            );
            cl(
                c,
                format!("{lab}.effect_size({hl}, EffectKind::CohenD)"),
                || f.effect_size(h, EffectKind::CohenD),
                |r| {
                    (!matches!(r, Err(e) if is_domain(e)))
                        .then(|| format!("{r:?}, documented DomainError"))
                },
            );
        }
        if mu0 == 0.0 {
            for s in SIDES {
                for m in [
                    PERM20,
                    Method::Permutation {
                        n_perm: 300,
                        seed: u64::MAX,
                    },
                    Method::Permutation { n_perm: 1, seed: 0 },
                ] {
                    cl(
                        c,
                        format!("{lab}.test({hl}, {}, {})", side_lit(s), meth_lit(m)),
                        || twice(|| f.test(h, s, m)),
                        move |r| tr_chk(r, exp),
                    );
                }
            }
            for m in [
                Method::Permutation { n_perm: 0, seed: 1 },
                Method::Permutation {
                    n_perm: u32::MAX as u64 + 1,
                    seed: 1,
                },
            ] {
                cl(
                    c,
                    format!("{lab}.test({hl}, Sidedness::TwoSided, {})", meth_lit(m)),
                    || twice(|| f.test(h, Sidedness::TwoSided, m)),
                    move |r| {
                        let kind: fn(&StatError) -> bool = match m {
                            Method::Permutation { n_perm: 0, .. } => is_domain,
                            _ => is_too_large,
                        };
                        tr_chk(r, Exp::Err(if one { is_few } else { kind }))
                    },
                );
            }
            for l in LEVELS {
                cl(
                    c,
                    format!("{lab}.ci({hl}, {})", lit(l)),
                    || f.ci(h, l),
                    move |r| {
                        few_or(one && l > 0.0 && l < 1.0, r, || {
                            ci_chk_nan(nonfinite(x), l, r, None)
                        })
                    },
                );
            }
            for k in KINDS {
                let allowed = matches!(
                    k,
                    EffectKind::Default
                        | EffectKind::CohenD
                        | EffectKind::HedgesG
                        | EffectKind::Unstandardised
                );
                // mean − mu0 carries an inf of the data; NaN only from a NaN.
                let nan_ok = if k == EffectKind::Unstandardised {
                    x.iter().any(|v| v.is_nan())
                } else {
                    nan_ok
                };
                cl(
                    c,
                    format!("{lab}.effect_size({hl}, {})", kind_lit(k)),
                    || f.effect_size(h, k),
                    move |r| {
                        few_or(one && allowed && k != EffectKind::Unstandardised, r, || {
                            es_chk_nan(nan_ok, allowed, r)
                        })
                    },
                );
            }
        }
    }
}

pub(super) fn htest_onesample(c: &mut Ctx) {
    let ss = slices();
    for x in &ss {
        let lab = format!("OneSample::fit(&{}).unwrap()", lits(x));
        cl(
            c,
            format!("OneSample::fit(&{})", lits(x)),
            || OneSample::fit(x).map(|_| ()),
            |r| match r {
                Err(e) => fit_err_ok(x, e),
                Ok(_) => x.is_empty().then(|| "Ok without a value".into()),
            },
        );
        if let Ok(f) = OneSample::fit(x) {
            onesample_checks(c, &lab, &f, x);
        }
    }
    for a in &ss {
        for b in &ss {
            let lab = format!("OneSample::fit_paired(&{}, &{})", lits(a), lits(b));
            cl(
                c,
                lab.clone(),
                || OneSample::fit_paired(a, b).map(|_| ()),
                |r| match r {
                    Err(StatError::MismatchedLengths { .. }) if a.len() != b.len() => None,
                    Ok(_) if a.len() != b.len() => Some("Ok for mismatched lengths".into()),
                    Err(e) => fit_err_ok(a, e),
                    Ok(_) => None,
                },
            );
            if let Ok(f) = OneSample::fit_paired(a, b) {
                let h = OneSampleH::Mean { mu0: 0.0 };
                let l = format!("{lab}.unwrap()");
                // Halved, so a difference past f64::MAX of finite values stays finite.
                let half: Vec<f64> = a.iter().zip(b).map(|(x, y)| x * 0.5 - y * 0.5).collect();
                let nf = nonfinite(&half);
                signed_rank_checks(c, &l, &f, &half);
                // 0/0: every difference exactly 0 (halving could merge subnormal ones).
                let zero = a.iter().zip(b).all(|(x, y)| x - y == 0.0);
                let one = a.len() == 1;
                let exp = if one {
                    Exp::Err(is_few)
                } else if nf || zero {
                    Exp::OkNan { df: false }
                } else {
                    Exp::Ok
                };
                cl(
                    c,
                    format!(
                        "{l}.test(OneSampleH::Mean {{ mu0: 0.0 }}, Sidedness::TwoSided, Method::Analytic)"
                    ),
                    || twice(|| f.test(h, Sidedness::TwoSided, Method::Analytic)),
                    move |r| tr_chk(r, exp),
                );
                cl(
                    c,
                    format!(
                        "{l}.test(OneSampleH::Mean {{ mu0: 0.0 }}, Sidedness::Less, {})",
                        meth_lit(PERM20)
                    ),
                    || twice(|| f.test(h, Sidedness::Less, PERM20)),
                    move |r| tr_chk(r, exp),
                );
                cl(
                    c,
                    format!("{l}.ci(OneSampleH::Mean {{ mu0: 0.0 }}, 0.95)"),
                    || f.ci(h, 0.95),
                    move |r| few_or(one, r, || ci_chk_nan(nf, 0.95, r, None)),
                );
                cl(
                    c,
                    format!(
                        "{l}.effect_size(OneSampleH::Mean {{ mu0: 0.0 }}, EffectKind::HedgesG)"
                    ),
                    || f.effect_size(h, EffectKind::HedgesG),
                    move |r| few_or(one, r, || es_chk_nan(nf || zero, true, r)),
                );
            }
        }
    }
}

pub(super) fn htest_twosample(c: &mut Ctx) {
    let ss = slices();
    for a in &ss {
        for b in &ss {
            let fl = format!("TwoSample::fit(&{}, &{})", lits(a), lits(b));
            cl(
                c,
                fl.clone(),
                || TwoSample::fit(a, b).map(|_| ()),
                |r| match r {
                    Err(e) => fit_err_ok(if a.is_empty() { a } else { b }, e),
                    Ok(_) => None,
                },
            );
            let Ok(f) = TwoSample::fit(a, b) else {
                continue;
            };
            let lab = format!("{fl}.unwrap()");
            // NaN where the data has NaN or ±inf, or is 0/0: both samples
            // without spread, at equal means for the mean difference.
            let nf = nonfinite(a) || nonfinite(b);
            let both_const = constant(a) && constant(b);
            // Equal means of two constant samples (a sum could overflow).
            let same_mean = both_const && a[0] == b[0];
            for (h, hl) in [
                (
                    TwoSampleH::Mean {
                        var: VarAssumption::Equal,
                    },
                    "TwoSampleH::Mean { var: VarAssumption::Equal }",
                ),
                (
                    TwoSampleH::Mean {
                        var: VarAssumption::Welch,
                    },
                    "TwoSampleH::Mean { var: VarAssumption::Welch }",
                ),
                (TwoSampleH::Var, "TwoSampleH::Var"),
            ] {
                let vr = h == TwoSampleH::Var;
                let zero_zero = both_const && (vr || same_mean);
                let nan_in = a.iter().chain(b).any(|v| v.is_nan());
                let welch = h
                    == TwoSampleH::Mean {
                        var: VarAssumption::Welch,
                    };
                // The smaller group's own variance, or the pooled one.
                let one = a.len().min(b.len()) == 1;
                let no_pooled = a.len() + b.len() < 3;
                let few = if vr || welch { one } else { no_pooled };
                let exp = if few {
                    Exp::Err(is_few)
                } else if nf || zero_zero {
                    Exp::OkNan { df: welch }
                } else if both_const && welch {
                    Exp::OkDfNan
                } else {
                    Exp::Ok
                };
                for s in SIDES {
                    cl(
                        c,
                        format!("{lab}.test({hl}, {}, Method::Analytic)", side_lit(s)),
                        || twice(|| f.test(h, s, Method::Analytic)),
                        move |r| tr_chk(r, exp),
                    );
                    cl(
                        c,
                        format!("{lab}.test({hl}, {}, {})", side_lit(s), meth_lit(PERM20)),
                        || twice(|| f.test(h, s, PERM20)),
                        move |r| tr_chk(r, if vr { Exp::Err(is_unsupported) } else { exp }),
                    );
                }
                for l in LEVELS {
                    cl(
                        c,
                        format!("{lab}.ci({hl}, {})", lit(l)),
                        || f.ci(h, l),
                        move |r| {
                            if vr {
                                match r {
                                    Err(e)
                                        if is_unsupported(e)
                                            || (is_prob(e) && !(l > 0.0 && l < 1.0)) =>
                                    {
                                        None
                                    }
                                    r => Some(format!("{r:?}, documented Unsupported")),
                                }
                            } else {
                                few_or(few && l > 0.0 && l < 1.0, r, || ci_chk_nan(nf, l, r, None))
                            }
                        },
                    );
                }
                for k in KINDS {
                    let allowed = if vr {
                        matches!(k, EffectKind::Default | EffectKind::VarianceRatio)
                    } else {
                        matches!(
                            k,
                            EffectKind::Default
                                | EffectKind::CohenD
                                | EffectKind::HedgesG
                                | EffectKind::GlassDelta { .. }
                                | EffectKind::Unstandardised
                        )
                    };
                    let nan_ok = match k {
                        // The difference of the means carries an inf of the data.
                        // mean(a) − mean(b) is NaN for a NaN, a sample holding
                        // +inf and −inf, or two means of the same infinity.
                        EffectKind::Unstandardised => {
                            let inf_mean = |x: &[f64]| {
                                let up = x.contains(&INF);
                                let down = x.contains(&f64::NEG_INFINITY);
                                match (up, down) {
                                    (true, true) => Some(NAN),
                                    (true, false) => Some(INF),
                                    (false, true) => Some(f64::NEG_INFINITY),
                                    _ => None,
                                }
                            };
                            nan_in
                                || match (inf_mean(a), inf_mean(b)) {
                                    (Some(x), Some(y)) => x.is_nan() || y.is_nan() || x == y,
                                    (Some(x), None) | (None, Some(x)) => x.is_nan(),
                                    _ => false,
                                }
                        }
                        // Glass's Δ is 0/0 for a constant control at the other mean.
                        EffectKind::GlassDelta { control } => {
                            let (ctl, other) = if control == Group::A { (a, b) } else { (b, a) };
                            nf || constant(ctl) && constant(other) && ctl[0] == other[0]
                        }
                        _ => nf || zero_zero,
                    };
                    let few = match k {
                        _ if vr => one,
                        EffectKind::GlassDelta { control: Group::A } => a.len() == 1,
                        EffectKind::GlassDelta { control: Group::B } => b.len() == 1,
                        EffectKind::Unstandardised => false,
                        _ => no_pooled,
                    };
                    cl(
                        c,
                        format!("{lab}.effect_size({hl}, {})", kind_lit(k)),
                        || f.effect_size(h, k),
                        move |r| few_or(few && allowed, r, || es_chk_nan(nan_ok, allowed, r)),
                    );
                }
            }
        }
    }
}

/// [`TwoSampleH::Rank`] under its three methods, and [`TwoSampleH::AndersonDarling`].
pub(super) fn htest_rank(c: &mut Ctx) {
    let mut ss = slices();
    // The sample of 100,000 takes 25 s here; two of 12 reach the same branches.
    ss.pop();
    ss.push(data(12, 2));
    ss.push(data(12, 3).iter().map(|v| v + 1e3).collect());
    for a in &ss {
        for b in &ss {
            if let Ok(f) = TwoSample::fit(a, b) {
                let lab = format!("TwoSample::fit(&{}, &{}).unwrap()", lits(a), lits(b));
                rank_checks(c, &lab, &f, a, b);
            }
        }
    }
}

fn rank_checks(c: &mut Ctx, lab: &str, f: &TwoSample, a: &[f64], b: &[f64]) {
    let nan = a.iter().chain(b).any(|v| v.is_nan());
    let above = |x: &[f64], y: &[f64]| x.iter().all(|&u| y.iter().all(|&v| u > v));
    let apart = above(a, b) || above(b, a);
    let tied = constant(a) && constant(b) && a[0] == b[0];
    for m in [Method::Analytic, PERM20] {
        let h = TwoSampleH::AndersonDarling;
        cl(
            c,
            format!(
                "{lab}.test(TwoSampleH::AndersonDarling, Sidedness::TwoSided, {})",
                meth_lit(m)
            ),
            || twice(|| f.test(h, Sidedness::TwoSided, m)),
            move |r| match r {
                (Ok(t), Ok(_)) if nan => (!t.statistic.is_nan() || !t.p_value.is_nan())
                    .then(|| format!("{t:?}, documented NaN")),
                (Ok(t), Ok(_)) if tied => (t.statistic != 0.0 || t.p_value != 1.0)
                    .then(|| format!("{t:?}, documented A² = 0 and p = 1")),
                _ => tr_chk(r, Exp::Ok),
            },
        );
    }
    for method in [
        RankMethod::Auto,
        RankMethod::MannWhitney,
        RankMethod::BrunnerMunzel,
    ] {
        let h = TwoSampleH::Rank { method };
        let hl = format!("TwoSampleH::Rank {{ method: RankMethod::{method:?} }}");
        let small = a.len().min(b.len()) < 10;
        // No rank variance for Brunner–Munzel.
        let one = a.len().min(b.len()) == 1;
        let auto = method == RankMethod::Auto;
        for m in [Method::Analytic, PERM20] {
            let analytic = m == Method::Analytic;
            let mw =
                method == RankMethod::MannWhitney || auto && (one || analytic && (small || apart));
            let ran = if mw {
                RankMethod::MannWhitney
            } else {
                RankMethod::BrunnerMunzel
            };
            // Mann–Whitney has a statistic and no p for tied data; Brunner–Munzel is ±∞
            // without df for separated data, and then without an analytic p.
            let exp = match (nan, mw) {
                (_, false) if one => Exp::Err(is_few),
                (true, _) => Exp::OkNan { df: !mw },
                (_, true) => Exp::Ok,
                _ if tied => Exp::OkNan { df: true },
                _ if apart => Exp::OkDfNan,
                _ => Exp::Ok,
            };
            let no_p = analytic && !nan && if mw { tied } else { apart };
            for s in SIDES {
                cl(
                    c,
                    format!("{lab}.test({hl}, {}, {})", side_lit(s), meth_lit(m)),
                    || twice(|| f.test(h, s, m)),
                    move |r| match &r.0 {
                        Ok(t) if t.rank_method != Some(ran) => {
                            Some(format!("ran {:?}, documented {ran:?}", t.rank_method))
                        }
                        Ok(t) if no_p => (t.statistic.is_infinite() == mw || !t.p_value.is_nan())
                            .then(|| format!("{t:?}, documented without a p")),
                        _ => tr_chk(r, exp),
                    },
                );
            }
        }
        let no_ci = method == RankMethod::MannWhitney || auto && (small || apart);
        for l in LEVELS {
            cl(
                c,
                format!("{lab}.ci({hl}, {})", lit(l)),
                || f.ci(h, l),
                move |r| match r {
                    r if !no_ci => few_or(one && l > 0.0 && l < 1.0, r, || {
                        ci_chk_nan(nan || tied || apart, l, r, None)
                    }),
                    Err(e) if is_unsupported(e) => None,
                    r => Some(format!("{r:?}, documented Unsupported")),
                },
            );
        }
        for k in [
            EffectKind::Default,
            EffectKind::ProbSuperiority,
            EffectKind::RankBiserial,
            EffectKind::CohenD,
        ] {
            cl(
                c,
                format!("{lab}.effect_size({hl}, {})", kind_lit(k)),
                || f.effect_size(h, k),
                move |r| es_chk_nan(nan, k != EffectKind::CohenD, r),
            );
        }
    }
}

pub(super) fn htest_groups(c: &mut Ctx) {
    let ss = slices();
    let mut sets: Vec<Vec<&[f64]>> = vec![vec![], vec![&ss[10]]];
    for a in &ss {
        for b in &ss {
            sets.push(vec![a, b]);
        }
        sets.push(vec![a, &ss[10], &ss[3]]);
    }
    for g in &sets {
        let gl = format!(
            "Groups::fit(&[{}])",
            g.iter()
                .map(|x| format!("&{}", lits(x)))
                .collect::<Vec<_>>()
                .join(", ")
        );
        cl(
            c,
            gl.clone(),
            || Groups::fit(g).map(|_| ()),
            |r| match r {
                Err(StatError::EmptyInput) => {
                    (!g.iter().any(|x| x.is_empty())).then(|| "EmptyInput".into())
                }
                // A df for each mean square.
                r => {
                    let few = g.len() < 2 || g.iter().all(|x| x.len() == 1);
                    few_or(few, r, || r.as_ref().err().map(|e| format!("{e:?}")))
                }
            },
        );
        let Ok(f) = Groups::fit(g) else { continue };
        let lab = format!("{gl}.unwrap()");
        // NaN where the data has NaN or ±inf, or is 0/0: every group without
        // spread, all at one value.
        let nan_ok = g.iter().any(|x| nonfinite(x))
            || (g.iter().all(|x| constant(x)) && g.iter().all(|x| x[0] == g[0][0]));
        for s in SIDES {
            let e = if s == Sidedness::TwoSided {
                if nan_ok {
                    Exp::OkNan { df: false }
                } else {
                    Exp::Ok
                }
            } else {
                Exp::Err(is_unsupported)
            };
            cl(
                c,
                format!(
                    "{lab}.test(GroupsH::Omnibus, {}, Method::Analytic)",
                    side_lit(s)
                ),
                || twice(|| f.test(GroupsH::Omnibus, s, Method::Analytic)),
                move |r| tr_chk(r, e),
            );
            cl(
                c,
                format!(
                    "{lab}.test(GroupsH::Omnibus, {}, {})",
                    side_lit(s),
                    meth_lit(PERM20)
                ),
                || twice(|| f.test(GroupsH::Omnibus, s, PERM20)),
                move |r| tr_chk(r, e),
            );
        }
        for k in KINDS {
            let allowed = matches!(
                k,
                EffectKind::Default | EffectKind::EtaSquared | EffectKind::OmegaSquared
            );
            cl(
                c,
                format!("{lab}.effect_size(GroupsH::Omnibus, {})", kind_lit(k)),
                || f.effect_size(GroupsH::Omnibus, k),
                move |r| es_chk_nan(nan_ok, allowed, r),
            );
        }
    }
}

pub(super) fn htest_bivariate(c: &mut Ctx) {
    let ss = slices();
    let mut extra = vec![
        (vec![1.0, 2.0, 3.0, 4.0], vec![2.0, 4.0, 6.0, 8.0]),
        (vec![1.0, 2.0, 3.0, 4.0], vec![-1.0, -2.0, -3.0, -4.0]),
        (vec![1.0, 2.0, 3.0], vec![1.0, 3.0, 2.0]),
    ];
    for a in &ss {
        for b in &ss {
            extra.push((a.clone(), b.clone()));
        }
    }
    let big = data(100_000, 2);
    extra.push((ss[11].clone(), big));
    // The largest exact nulls, at their centre and at a perfect order.
    for n in [14, 15, 100, 101] {
        let up: Vec<f64> = (0..n).map(f64::from).collect();
        extra.push((up.clone(), data(n as usize, 3)));
        extra.push((up.clone(), up));
    }
    for m in [CorMethod::Pearson, CorMethod::Spearman, CorMethod::Kendall] {
        for (a, b) in &extra {
            bivariate_case(c, a, b, m);
        }
    }
}

fn bivariate_case(c: &mut Ctx, a: &[f64], b: &[f64], m: CorMethod) {
    let (pearson, kendall) = (m == CorMethod::Pearson, m == CorMethod::Kendall);
    let fl = format!(
        "Bivariate::fit(&{}, &{}, CorMethod::{m:?})",
        lits(a),
        lits(b)
    );
    cl(
        c,
        fl.clone(),
        || Bivariate::fit(a, b, m).map(|_| ()),
        |r| match r {
            Err(StatError::MismatchedLengths { .. }) => {
                (a.len() == b.len()).then(|| "MismatchedLengths for equal lengths".into())
            }
            Err(StatError::TooFewObservations { .. }) => None,
            Err(e) => Some(format!("unexpected {e:?}")),
            Ok(_) => (a.len() != b.len()).then(|| "Ok for mismatched lengths".into()),
        },
    );
    let Ok(f) = Bivariate::fit(a, b, m) else {
        return;
    };
    let lab = format!("{fl}.unwrap()");
    // NaN where the data has NaN, or ±inf under Pearson, or a sample has no
    // spread (0/0).
    let nan = |x: &[f64]| x.iter().any(|v| v.is_nan() || pearson && v.is_infinite());
    let (nan, flat) = (nan(a) || nan(b), constant(a) || constant(b));
    let nan_ok = nan || flat;
    // Kendall has no df, and S = 0 on a constant sample.
    let exp = match (nan_ok, kendall) {
        (false, false) => Exp::Ok,
        (true, false) => Exp::OkNan { df: false },
        (_, true) if nan => Exp::OkNan { df: false },
        (_, true) => Exp::Ok,
    };
    for s in SIDES {
        cl(
            c,
            format!(
                "{lab}.test(BivariateH::Zero, {}, Method::Analytic)",
                side_lit(s)
            ),
            || twice(|| f.test(BivariateH::Zero, s, Method::Analytic)),
            move |r| match r {
                (Ok(t), Ok(_)) if kendall && flat && !nan => (t.statistic != 0.0
                    || !t.p_value.is_nan())
                .then(|| format!("{t:?}, documented S = 0 and p NaN")),
                _ => tr_chk(r, exp),
            },
        );
        cl(
            c,
            format!(
                "{lab}.test(BivariateH::Zero, {}, {})",
                side_lit(s),
                meth_lit(PERM20)
            ),
            || twice(|| f.test(BivariateH::Zero, s, PERM20)),
            move |r| tr_chk(r, exp),
        );
    }
    let few = |e: &StatError| matches!(e, StatError::TooFewObservations { .. });
    for l in LEVELS {
        cl(
            c,
            format!("{lab}.ci(BivariateH::Zero, {})", lit(l)),
            || f.ci(BivariateH::Zero, l),
            move |r| {
                if kendall {
                    (!matches!(r, Err(e) if is_unsupported(e)))
                        .then(|| format!("{r:?}, documented Unsupported"))
                } else {
                    ci_chk_nan(nan_ok, l, r, Some(few))
                }
            },
        );
    }
    for k in KINDS {
        let allowed = match m {
            CorMethod::Spearman => k == EffectKind::SpearmanRho,
            CorMethod::Kendall => k == EffectKind::KendallTauB,
            _ => matches!(k, EffectKind::R | EffectKind::RSquared),
        } || k == EffectKind::Default;
        cl(
            c,
            format!("{lab}.effect_size(BivariateH::Zero, {})", kind_lit(k)),
            || f.effect_size(BivariateH::Zero, k),
            move |r| es_chk_nan(nan_ok, allowed, r),
        );
        // Every correlation is within [−1, 1].
        if allowed && k == EffectKind::Default {
            cl(
                c,
                format!(
                    "{lab}.effect_size(BivariateH::Zero, EffectKind::Default)?.value.abs() <= 1"
                ),
                || f.effect_size(BivariateH::Zero, k),
                |r| match r {
                    Ok(e) if e.value.abs() > 1.0 => {
                        Some(format!("|r| = {} > 1", lit(e.value.abs())))
                    }
                    _ => None,
                },
            );
        }
    }
}

pub(super) fn htest_table(c: &mut Ctx) {
    let tabs: Vec<Vec<Vec<f64>>> = vec![
        vec![vec![10.0, 20.0], vec![30.0, 40.0]],
        vec![vec![0.0, 0.0], vec![1.0, 2.0]],
        vec![vec![0.0, 5.0], vec![0.0, 7.0]],
        vec![vec![0.0, 0.0], vec![0.0, 0.0]],
        vec![vec![-1.0, 5.0], vec![3.0, 4.0]],
        vec![vec![NAN, 5.0], vec![3.0, 4.0]],
        vec![vec![INF, 5.0], vec![3.0, 4.0]],
        vec![vec![1e300, 1e300], vec![1e300, 2e300]],
        vec![vec![1e-300, 2e-300], vec![3e-300, 1e-300]],
        vec![vec![1.0, 2.0]],
        vec![vec![1.0], vec![2.0]],
        vec![vec![1.0, 2.0], vec![3.0]],
        vec![],
        vec![vec![], vec![]],
        vec![
            vec![1.0, 2.0, 3.0, 4.0],
            vec![5.0, 6.0, 7.0, 8.0],
            vec![9.0, 1.0, 2.0, 30.0],
        ],
        vec![vec![2.5, 1.5], vec![3.0, 4.0]],
        vec![vec![3e9, 2e9], vec![1e9, 4e9]],
        vec![vec![1.0, 0.0], vec![0.0, 1.0]],
    ];
    for t in &tabs {
        let rows: Vec<&[f64]> = t.iter().map(|r| r.as_slice()).collect();
        let tl = format!(
            "Table::fit(&[{}])",
            t.iter()
                .map(|r| format!("&{}", lits(r)))
                .collect::<Vec<_>>()
                .join(", ")
        );
        let invalid_count = t.iter().flatten().any(|v| !(v.is_finite() && *v >= 0.0));
        cl(
            c,
            tl.clone(),
            || Table::fit(&rows).map(|_| ()),
            |r| match r {
                Ok(_) if invalid_count => {
                    Some("Ok with a negative or non-finite count (documented DomainError)".into())
                }
                Ok(_) if t.len() < 2 => Some("Ok with fewer than 2 rows".into()),
                Err(StatError::TooFewObservations { .. }) => {
                    (t.len() >= 2).then(|| "TooFewObservations with >= 2 rows".into())
                }
                Err(StatError::DomainError(_)) => None,
                Err(e) => Some(format!("unexpected {e:?}")),
                Ok(_) => None,
            },
        );
        let Ok(f) = Table::fit(&rows) else { continue };
        let lab = format!("{tl}.unwrap()");
        // The χ² test needs 2 rows and 2 columns with a non-zero total.
        let kept = |n: usize, tot: &dyn Fn(usize) -> f64| (0..n).filter(|&i| tot(i) > 0.0).count();
        let empty_margin = kept(t.len(), &|i| t[i].iter().sum()) < 2
            || kept(t[0].len(), &|j| t.iter().map(|r| r[j]).sum()) < 2;
        // `Exact`, `ChiSqCorr` and every interval: whole counts, total ≤ 2^53.
        let cells: Vec<f64> = t.iter().flatten().copied().collect();
        let tot = cells.iter().sum::<f64>();
        let small = cells.len() == 4;
        let integral = cells.iter().all(|v| v.fract() == 0.0);
        let whole: Option<fn(&StatError) -> bool> = if !integral {
            Some(is_domain)
        } else if tot > 9_007_199_254_740_992.0 {
            Some(is_too_large)
        } else {
            None
        };
        let empty: Option<fn(&StatError) -> bool> = empty_margin.then_some(is_domain);
        for method in [
            TableMethod::Auto,
            TableMethod::Exact,
            TableMethod::ChiSq,
            TableMethod::ChiSqCorr,
        ] {
            let h = TableH::Independence { method };
            let hl = format!("TableH::Independence {{ method: TableMethod::{method:?} }}");
            let by = match method {
                TableMethod::Auto if small => TableMethod::Exact,
                TableMethod::Auto => TableMethod::ChiSq,
                m => m,
            };
            let exact = by == TableMethod::Exact;
            let chi = by == TableMethod::ChiSq;
            // The error of the method on this table, whatever is asked of it.
            let shape: Option<fn(&StatError) -> bool> = (!small && !chi).then_some(is_domain);
            let base = shape.or(match by {
                TableMethod::Exact => whole.or_else(|| {
                    let (n, kk) = (cells[0] + cells[1], cells[0] + cells[2]);
                    let var = n * (kk / tot) * ((tot - kk) / tot) * ((tot - n) / (tot - 1.0));
                    (tot > 1.0 && var > 1e14).then_some(is_too_large as fn(&StatError) -> bool)
                }),
                TableMethod::ChiSqCorr => empty.or(whole),
                _ => empty,
            });
            for s in SIDES {
                let e = match base {
                    Some(e) => Exp::Err(e),
                    None if s != Sidedness::TwoSided && !small => Exp::Err(is_unsupported),
                    None => Exp::Ok,
                };
                cl(
                    c,
                    format!("{lab}.test({hl}, {}, Method::Analytic)", side_lit(s)),
                    || twice(|| f.test(h, s, Method::Analytic)),
                    move |r| tr_chk(r, e),
                );
                let e = if shape.is_some() {
                    Exp::Err(is_domain)
                } else if !(chi || method == TableMethod::Auto) {
                    Exp::Err(is_unsupported)
                } else if empty_margin {
                    Exp::Err(is_domain)
                } else if s != Sidedness::TwoSided {
                    Exp::Err(is_unsupported)
                } else if !integral {
                    Exp::Err(is_domain)
                } else if tot > u32::MAX as f64 {
                    Exp::Err(is_too_large)
                } else {
                    Exp::Ok
                };
                cl(
                    c,
                    format!("{lab}.test({hl}, {}, {})", side_lit(s), meth_lit(PERM20)),
                    || twice(|| f.test(h, s, PERM20)),
                    move |r| tr_chk(r, e),
                );
            }
            let no_ci = if small {
                if exact { base } else { empty.or(whole) }
            } else {
                shape.or(Some(is_unsupported))
            };
            let levels: &[f64] = if no_ci.is_none() { &LEVELS } else { &[0.95] };
            for &l in levels {
                cl(
                    c,
                    format!("{lab}.ci({hl}, {})", lit(l)),
                    || f.ci(h, l),
                    move |r| ci_chk(l, r, no_ci),
                );
            }
            for k in KINDS.into_iter().chain([EffectKind::OddsRatio]) {
                let v = k == EffectKind::CramersV || (k == EffectKind::Default && !small);
                let allowed =
                    v || k == EffectKind::Default || (k == EffectKind::OddsRatio && small);
                let e = base.or(if v { empty } else { None });
                cl(
                    c,
                    format!("{lab}.effect_size({hl}, {})", kind_lit(k)),
                    || f.effect_size(h, k),
                    move |r| match (r, e) {
                        // The table is checked before the kind.
                        (r, Some(e)) => (!matches!(r, Err(x) if e(x)))
                            .then(|| format!("{r:?}, documented error")),
                        (r, None) => es_chk(allowed, r, None),
                    },
                );
            }
        }
    }
}

pub(super) fn htest_counts(c: &mut Ctx) {
    let obs: Vec<Vec<f64>> = vec![
        vec![10.0, 20.0, 30.0],
        vec![0.0, 0.0, 0.0],
        vec![5.0],
        vec![],
        vec![1e300, 1e300],
        vec![NAN, 1.0],
        vec![-1.0, 5.0],
        vec![1.5, 2.5],
        vec![INF, 1.0],
        vec![1e-300, 2e-300, 3e-300],
    ];
    for o in &obs {
        let fl = format!("Counts::fit(&{})", lits(o));
        cl(
            c,
            fl.clone(),
            || Counts::fit(o).map(|_| ()),
            |r| match r {
                Err(StatError::EmptyInput) => {
                    (!o.is_empty()).then(|| "EmptyInput for non-empty".into())
                }
                Err(e) if is_domain(e) => (!o.iter().any(|v| !(v.is_finite() && *v >= 0.0)))
                    .then(|| "DomainError for valid counts".into()),
                Err(e) => Some(format!("unexpected {e:?}")),
                Ok(_) => (o.is_empty() || o.iter().any(|v| !(v.is_finite() && *v >= 0.0)))
                    .then(|| "Ok for empty or invalid counts".into()),
            },
        );
        let Ok(f) = Counts::fit(o) else { continue };
        let lab = format!("{fl}.unwrap()");
        let k = o.len();
        let mut exps: Vec<Vec<f64>> = vec![
            vec![1.0; k],
            (1..=k).map(|i| i as f64).collect(),
            vec![1.0; k + 1],
        ];
        let mut z = vec![1.0; k];
        z[0] = 0.0;
        exps.push(z.clone());
        z[0] = -1.0;
        exps.push(z.clone());
        z[0] = 1e-300;
        exps.push(z.clone());
        z[0] = INF;
        exps.push(z);
        for e in &exps {
            let h = CountsH::Expected(e);
            let hl = format!("CountsH::Expected(&{})", lits(e));
            let mism = e.len() != k;
            // documented: a negative or non-finite expected entry is a DomainError
            let bad_e = !mism && e.iter().any(|v| !(v.is_finite() && *v >= 0.0));
            // documented: a category with observed 0 and expected 0 is dropped; fewer than 2 left is a DomainError
            let few = !mism
                && (o
                    .iter()
                    .zip(e)
                    .filter(|(o, e)| **o > 0.0 || **e > 0.0)
                    .count()
                    < 2
                    || o.iter().all(|v| *v == 0.0));
            for s in SIDES {
                let ex = if mism {
                    Exp::Err(is_mismatch)
                } else if bad_e || few {
                    Exp::Err(is_domain)
                } else if s == Sidedness::TwoSided {
                    Exp::Ok
                } else {
                    Exp::Err(is_unsupported)
                };
                cl(
                    c,
                    format!("{lab}.test({hl}, {}, Method::Analytic)", side_lit(s)),
                    || twice(|| f.test(h, s, Method::Analytic)),
                    move |r| tr_chk(r, ex),
                );
            }
            cl(
                c,
                format!(
                    "{lab}.test({hl}, Sidedness::TwoSided, {})",
                    meth_lit(PERM20)
                ),
                || twice(|| f.test(h, Sidedness::TwoSided, PERM20)),
                |r| tr_chk(r, Exp::Err(is_unsupported)),
            );
            for kd in KINDS {
                let allowed = matches!(kd, EffectKind::Default | EffectKind::CohenW);
                cl(
                    c,
                    format!("{lab}.effect_size({hl}, {})", kind_lit(kd)),
                    || f.effect_size(h, kd),
                    move |r| {
                        if mism {
                            return (!matches!(r, Err(e) if is_mismatch(e) || is_domain(e)))
                                .then(|| format!("{r:?} for mismatched expected"));
                        }
                        if bad_e || few {
                            return (!matches!(r, Err(e) if is_domain(e)))
                                .then(|| format!("{r:?} for an invalid or too-short expected"));
                        }
                        es_chk(allowed, r, None)
                    },
                );
            }
        }
    }
}

pub(super) fn htest_proportion(c: &mut Ctx) {
    let fits: [(usize, usize); 13] = [
        (0, 0),
        (1, 0),
        (5, 3),
        (0, 1),
        (1, 1),
        (7, 20),
        (0, 1000),
        (1000, 1000),
        (500, 1000),
        (3, 1_000_000),
        (usize::MAX, usize::MAX),
        // (1, 0) where `usize` has 32 bits.
        (((1u64 << 53) + 1) as usize, (1u64 << 54) as usize),
        (1, usize::MAX),
    ];
    let p0s = [0.0, 1e-300, 0.5, 1.0 - 1e-16, 1.0, -0.1, 1.1, NAN];
    for &(s, n) in &fits {
        let fl = format!("Proportion::fit({s}, {n})");
        cl(
            c,
            fl.clone(),
            || Proportion::fit(s, n).map(|_| ()),
            move |r| match r {
                Err(StatError::EmptyInput) => (n != 0).then(|| "EmptyInput for n > 0".into()),
                Err(StatError::DomainError(_)) => {
                    (s <= n).then(|| "DomainError for successes <= n".into())
                }
                Err(e) => Some(format!("unexpected {e:?}")),
                Ok(_) => (n == 0 || s > n).then(|| "Ok for invalid input".into()),
            },
        );
        let Ok(f) = Proportion::fit(s, n) else {
            continue;
        };
        let lab = format!("{fl}.unwrap()");
        for &p0 in &p0s {
            let h = ProportionH::Rate {
                p0,
                method: ProportionMethod::Exact,
            };
            let hl = format!(
                "ProportionH::Rate {{ p0: {}, method: ProportionMethod::Exact }}",
                lit(p0)
            );
            let valid = (0.0..=1.0).contains(&p0);
            for (method, sd) in [
                ProportionMethod::Exact,
                ProportionMethod::Wilson,
                ProportionMethod::WilsonCorr,
            ]
            .into_iter()
            .flat_map(|m| SIDES.into_iter().map(move |sd| (m, sd)))
            {
                let h = ProportionH::Rate { p0, method };
                let hl = format!(
                    "ProportionH::Rate {{ p0: {}, method: ProportionMethod::{method:?} }}",
                    lit(p0)
                );
                cl(
                    c,
                    format!("{lab}.test({hl}, {}, Method::Analytic)", side_lit(sd)),
                    || twice(|| f.test(h, sd, Method::Analytic)),
                    move |r| {
                        tr_chk(
                            r,
                            if p0.is_nan() {
                                Exp::Err(is_domain)
                            } else if !valid {
                                Exp::Err(is_prob)
                            } else if n as u64 > 1 << 53 {
                                Exp::Err(is_too_large)
                            } else {
                                Exp::Ok
                            },
                        )
                    },
                );
            }
            cl(
                c,
                format!("{lab}.test({hl}, Sidedness::Less, {})", meth_lit(PERM20)),
                || twice(|| f.test(h, Sidedness::Less, PERM20)),
                move |r| {
                    tr_chk(
                        r,
                        Exp::Err(if p0.is_nan() {
                            is_domain
                        } else {
                            is_unsupported
                        }),
                    )
                },
            );
            for kd in KINDS {
                let allowed = matches!(kd, EffectKind::Default | EffectKind::Unstandardised);
                cl(
                    c,
                    format!("{lab}.effect_size({hl}, {})", kind_lit(kd)),
                    || f.effect_size(h, kd),
                    move |r| {
                        if p0.is_nan() {
                            return (!matches!(r, Err(e) if is_domain(e)))
                                .then(|| format!("{r:?}, documented DomainError for a NaN p0"));
                        }
                        if !valid {
                            return (!matches!(r, Err(e) if is_prob(e) || (!allowed && is_unsupported(e)))).then(|| format!("{r:?} for p0 outside [0, 1]"));
                        }
                        es_chk(allowed, r, None)
                    },
                );
            }
        }
        for l in LEVELS {
            for method in [
                ProportionMethod::WilsonCorr,
                ProportionMethod::Exact,
                ProportionMethod::Wilson,
            ] {
                let h = ProportionH::Rate { p0: 0.5, method };
                cl(
                    c,
                    format!(
                        "{lab}.ci(ProportionH::Rate {{ p0: 0.5, method: ProportionMethod::{method:?} }}, {})",
                        lit(l)
                    ),
                    || f.ci(h, l),
                    |r| ci_chk(l, r, None),
                );
            }
        }
        cl(
            c,
            format!(
                "{lab}.ci(ProportionH::Rate {{ p0: f64::NAN, method: ProportionMethod::Exact }}, 0.95)"
            ),
            || {
                f.ci(
                    ProportionH::Rate {
                        p0: NAN,
                        method: ProportionMethod::Exact,
                    },
                    0.95,
                )
            },
            |r| {
                (!matches!(r, Err(e) if is_domain(e)))
                    .then(|| format!("{r:?}, documented DomainError"))
            },
        );
    }
}

struct Design {
    x: Vec<f64>,
    n: usize,
    p: usize,
    y: Vec<f64>,
}

fn designs() -> Vec<Design> {
    let col = |n: usize, f: &dyn Fn(usize) -> f64| (0..n).map(f).collect::<Vec<f64>>();
    let mk = |cols: Vec<Vec<f64>>, y: Vec<f64>| {
        let n = y.len();
        let p = cols.len();
        Design {
            x: cols.concat(),
            n,
            p,
            y,
        }
    };
    let n = 20;
    let one = col(n, &|_| 1.0);
    let x1 = col(n, &|i| i as f64);
    let x2 = col(n, &|i| ((i * 7) % 11) as f64);
    let y = col(n, &|i| {
        1.0 + 2.0 * i as f64 + 0.5 * ((i * 7) % 11) as f64 + ((i * 13) % 5) as f64 * 0.3
    });
    let yperfect = col(n, &|i| 1.0 + 2.0 * i as f64);
    let mut v = vec![
        mk(vec![one.clone(), x1.clone(), x2.clone()], y.clone()),
        mk(
            vec![
                one.clone(),
                x1.clone(),
                x1.iter().zip(&one).map(|(a, b)| a + b).collect(),
            ],
            y.clone(),
        ),
        mk(vec![one.clone(), x1.clone(), vec![0.0; n]], y.clone()),
        mk(vec![one.clone(), x1.clone(), vec![3.0; n]], y.clone()),
        mk(vec![one.clone(), x1.clone()], yperfect),
        mk(
            vec![
                one.clone(),
                x1.iter().map(|v| v * 1e-200).collect(),
                x2.clone(),
            ],
            y.clone(),
        ),
        mk(
            vec![
                one.clone(),
                x1.iter().map(|v| v * 1e200).collect(),
                x2.clone(),
            ],
            y.clone(),
        ),
        mk(
            vec![one.clone(), x1.clone(), x2.clone()],
            y.iter().map(|v| v * 1e300).collect(),
        ),
        mk(vec![x1.clone(), x2.clone()], y.clone()),
        mk(
            vec![one[..3].to_vec(), x1[..3].to_vec(), x2[..3].to_vec()],
            y[..3].to_vec(),
        ),
        mk(
            vec![one[..4].to_vec(), x1[..4].to_vec(), x2[..4].to_vec()],
            y[..4].to_vec(),
        ),
    ];
    let mut nanx = mk(vec![one.clone(), x1.clone(), x2.clone()], y.clone());
    nanx.x[n + 3] = NAN;
    nanx.y[5] = NAN;
    v.push(nanx);
    let mut allnan = mk(vec![one.clone(), x1.clone()], y.clone());
    allnan.y = vec![NAN; n];
    v.push(allnan);
    let mut infx = mk(vec![one.clone(), x1.clone(), x2.clone()], y.clone());
    infx.x[2 * n + 1] = INF;
    v.push(infx);
    // Hilbert 12 columns, 20 rows.
    let hil: Vec<Vec<f64>> = (0..12)
        .map(|j| col(n, &|i| 1.0 / (i + j + 1) as f64))
        .collect();
    v.push(mk(hil, y.clone()));
    let big = 20_000;
    let b1 = data(big, 5);
    let b2 = data(big, 6);
    let yb: Vec<f64> = b1
        .iter()
        .zip(&b2)
        .enumerate()
        .map(|(i, (a, b))| 1.0 + a - 2.0 * b + ((i * 31) % 17) as f64 * 0.01)
        .collect();
    v.push(mk(vec![vec![1.0; big], b1, b2], yb));
    v.push(Design {
        x: vec![],
        n: 0,
        p: 0,
        y: vec![],
    });
    v.push(Design {
        x: vec![],
        n: 5,
        p: 0,
        y: vec![1.0, 2.0, 3.0, 4.0, 5.0],
    });
    v
}

pub(super) fn htest_ols(c: &mut Ctx) {
    for d in designs() {
        let nan_in = d.x.iter().chain(&d.y).any(|v| v.is_nan());
        let fl = format!(
            "Ols::fit(&{}, {}, {}, &{})",
            lits(&d.x),
            d.n,
            d.p,
            lits(&d.y)
        );
        cl(
            c,
            fl.clone(),
            || Ols::fit(&d.x, d.n, d.p, &d.y),
            |r| match r {
                Err(StatError::NonFinite(_)) => (!d.x.iter().chain(&d.y).any(|v| v.is_infinite()))
                    .then(|| "NonFinite without ±inf".into()),
                Err(StatError::TooFewObservations { .. })
                | Err(StatError::RankDeficient { .. }) => None,
                Err(e) => Some(format!("unexpected {e:?}")),
                Ok(_) if d.x.iter().chain(&d.y).any(|v| v.is_infinite()) => {
                    Some("Ok with ±inf (documented NonFinite)".into())
                }
                Ok(f) => {
                    let all: Vec<f64> = f
                        .coef()
                        .iter()
                        .chain(f.se())
                        .chain(f.t())
                        .chain(f.p_values())
                        .copied()
                        .chain([f.df_resid(), f.sigma(), f.r_squared()])
                        .collect();
                    if f.coef().len() != d.p
                        || f.se().len() != d.p
                        || f.t().len() != d.p
                        || f.p_values().len() != d.p
                    {
                        Some("vector length != p".into())
                    } else if nan_in {
                        // NaN in the data: every output is NaN, df_resid is n − p.
                        let nans = all.iter().take(4 * d.p).chain(&all[4 * d.p + 1..]);
                        nans.clone()
                            .any(|v| !v.is_nan())
                            .then(|| "NaN in the data, a finite output".into())
                    } else if let Some(v) = all.iter().find(|v| v.is_nan()) {
                        Some(format!(
                            "NaN in the fit ({}): coef {:?} se {:?} t {:?} p {:?} sigma {} r² {}",
                            lit(*v),
                            f.coef(),
                            f.se(),
                            f.t(),
                            f.p_values(),
                            lit(f.sigma()),
                            lit(f.r_squared())
                        ))
                    } else if f.p_values().iter().any(|p| !(0.0..=1.0).contains(p)) {
                        Some(format!("p outside [0, 1]: {:?}", f.p_values()))
                    } else if !(f.sigma() >= 0.0) || f.se().iter().any(|s| !(*s >= 0.0)) {
                        Some("negative sigma or se".into())
                    } else if f.r_squared() > 1.0 + 1e-12 {
                        Some(format!("r² {} > 1", lit(f.r_squared())))
                    } else {
                        None
                    }
                }
            },
        );
        let Ok(f) = Ols::fit(&d.x, d.n, d.p, &d.y) else {
            continue;
        };
        let lab = format!("{fl}.unwrap()");
        let p = d.p;
        let mut hyps: Vec<Vec<usize>> = vec![vec![], vec![p], vec![0, 0]];
        for j in 0..p {
            hyps.push(vec![j]);
        }
        if p >= 3 {
            hyps.push(vec![1, 2]);
            hyps.push((1..p).collect());
        }
        for cols in &hyps {
            let h = OlsH::Columns(cols);
            let hl = format!("OlsH::Columns(&{cols:?})");
            let valid = !cols.is_empty() && cols.iter().all(|&j| j < p) && {
                let mut s = cols.clone();
                s.sort();
                s.dedup();
                s.len() == cols.len()
            };
            for s in SIDES {
                let ex = if !valid {
                    Exp::Err(is_domain)
                } else if cols.len() > 1 && s != Sidedness::TwoSided {
                    Exp::Err(is_unsupported)
                } else if nan_in {
                    Exp::OkNan { df: false }
                } else {
                    Exp::Ok
                };
                cl(
                    c,
                    format!("{lab}.test({hl}, {}, Method::Analytic)", side_lit(s)),
                    || twice(|| f.test(h, s, Method::Analytic)),
                    move |r| tr_chk(r, ex),
                );
                if valid && cols.len() == 1 && s == Sidedness::TwoSided && !nan_in {
                    let j = cols[0];
                    cl(
                        c,
                        format!(
                            "({lab}.test({hl}, Sidedness::TwoSided, Method::Analytic)?.p_value, fit.p[{j}])"
                        ),
                        || {
                            f.test(h, s, Method::Analytic)
                                .map(|t| (t.p_value, t.statistic))
                        },
                        |r| match r {
                            Ok((pv, st))
                                if rel(*pv, f.p_values()[j]) > 1e-14
                                    || st.to_bits() != f.t()[j].to_bits() =>
                            {
                                Some(format!(
                                    "p {} stat {} vs fit p {} t {}",
                                    lit(*pv),
                                    lit(*st),
                                    lit(f.p_values()[j]),
                                    lit(f.t()[j])
                                ))
                            }
                            _ => None,
                        },
                    );
                }
            }
            let tested_const = valid
                && cols.iter().any(|&j| {
                    let cj = &d.x[j * d.n..(j + 1) * d.n];
                    cj.iter().all(|v| *v == cj[0])
                });
            let ex = if !valid || tested_const {
                Exp::Err(is_domain)
            } else if nan_in {
                Exp::OkNan { df: false }
            } else {
                Exp::Ok
            };
            cl(
                c,
                format!(
                    "{lab}.test({hl}, Sidedness::TwoSided, {})",
                    meth_lit(PERM20)
                ),
                || twice(|| f.test(h, Sidedness::TwoSided, PERM20)),
                move |r| tr_chk(r, ex),
            );
            for l in LEVELS {
                let one_col = valid && cols.len() == 1;
                cl(
                    c,
                    format!("{lab}.ci({hl}, {})", lit(l)),
                    || f.ci(h, l),
                    move |r| {
                        if !one_col {
                            let kind: fn(&StatError) -> bool =
                                if valid { is_unsupported } else { is_domain };
                            return (!matches!(r, Err(e) if kind(e) || is_prob(e)))
                                .then(|| format!("{r:?}, documented error"));
                        }
                        ci_chk_nan(nan_in, l, r, None)
                    },
                );
            }
            for k in KINDS {
                let allowed = valid
                    && matches!(
                        k,
                        EffectKind::Default | EffectKind::PartialR2 | EffectKind::CohenF2
                    );
                cl(
                    c,
                    format!("{lab}.effect_size({hl}, {})", kind_lit(k)),
                    || f.effect_size(h, k),
                    |r| {
                        // The columns are checked before the kind.
                        if !valid {
                            return (!matches!(r, Err(e) if is_domain(e)))
                                .then(|| format!("{r:?}, documented DomainError"));
                        }
                        es_chk_nan(nan_in, allowed, r)
                    },
                );
            }
        }
    }
}
