//! One-sided p-values, the exact binomial test and the effect sizes of the
//! `htest` fits against mpmath truth, cross-checked with R and scipy at
//! generation (`scripts/gen_oracle.py htest_fits`). Also the error contract of
//! the fits: sides, CIs and effect kinds a hypothesis does not have, and the
//! minimum sizes.
use commonstats::error::StatError;
use commonstats::{
    Bivariate, BivariateH, CorMethod, Counts, CountsH, EffectKind, Group, Groups, GroupsH, Method,
    OneSample, OneSampleH, Proportion, ProportionH, ProportionMethod, Sidedness, Table, TableH,
    TableMethod, TwoSample, TwoSampleH, VarAssumption,
};
use serde::Deserialize;

mod common;
use common::{Tol, assert_close, load, side};

const AN: Method = Method::Analytic;

#[derive(Deserialize)]
struct Cases<T> {
    cases: Vec<T>,
}

#[derive(Deserialize)]
struct SideCase {
    test: String,
    a: Vec<f64>,
    b: Vec<f64>,
    mu0: f64,
    side: String,
    expected: f64,
}

const AUTO: TableH = TableH::Independence {
    method: TableMethod::Auto,
};

#[test]
fn one_sided_p_matches_r() {
    // Relative only, so the far tails (to 1e-10) are held to the same digits as
    // the bulk; the t and F tails are accurate to a few ε.
    let tol = || Tol {
        rel: 1e-12,
        abs: 0.0,
    };
    let f: Cases<SideCase> = load("htest_sides");
    for c in &f.cases {
        let s = side(&c.side);
        let r = match c.test.as_str() {
            "one" => OneSample::fit(&c.a)
                .unwrap()
                .test(OneSampleH::Mean { mu0: c.mu0 }, s, AN),
            "paired" => OneSample::fit_paired(&c.a, &c.b).unwrap().test(
                OneSampleH::Mean { mu0: 0.0 },
                s,
                AN,
            ),
            "student" | "welch" => {
                let var = if c.test == "student" {
                    VarAssumption::Equal
                } else {
                    VarAssumption::Welch
                };
                TwoSample::fit(&c.a, &c.b)
                    .unwrap()
                    .test(TwoSampleH::Mean { var }, s, AN)
            }
            "var" => TwoSample::fit(&c.a, &c.b)
                .unwrap()
                .test(TwoSampleH::Var, s, AN),
            "cor" => Bivariate::fit(&c.a, &c.b, CorMethod::Pearson)
                .unwrap()
                .test(BivariateH::Zero, s, AN),
            other => panic!("unknown test {other}"),
        }
        .unwrap();
        assert_eq!(r.side, s);
        assert_close(
            &format!("{} {}", c.test, c.side),
            r.p_value,
            c.expected,
            tol(),
        );
    }
    assert_eq!(f.cases.len(), 36);
}

#[derive(Deserialize)]
struct BinomCase {
    x: usize,
    n: usize,
    p0: f64,
    side: String,
    expected: f64,
    wilson: f64,
    wilson_corr: f64,
}

#[test]
fn proportion_test_matches_r() {
    // Relative only (an exact 0 or 1 must come out exact). n = 1e6 tails down
    // to 1e-86 come from the incomplete beta at shapes ≈ 1e6.
    let tol = || Tol {
        rel: 1e-12,
        abs: 0.0,
    };
    let f: Cases<BinomCase> = load("htest_binom");
    for c in &f.cases {
        let s = side(&c.side);
        for (method, want) in [
            (ProportionMethod::Exact, c.expected),
            (ProportionMethod::Wilson, c.wilson),
            (ProportionMethod::WilsonCorr, c.wilson_corr),
        ] {
            let r = Proportion::fit(c.x, c.n)
                .unwrap()
                .test(ProportionH::Rate { p0: c.p0, method }, s, AN)
                .unwrap();
            if method == ProportionMethod::Exact {
                assert_eq!((r.statistic, r.df), (c.x as f64, Some(c.n as f64)));
            }
            let label = format!("{method:?}({}, {}, {}) {}", c.x, c.n, c.p0, c.side);
            assert_close(&label, r.p_value, want, tol());
        }
    }
    assert_eq!(f.cases.len(), 60);
}

#[derive(Deserialize)]
struct PropCiCase {
    x: usize,
    n: usize,
    level: f64,
    lower: f64,
    upper: f64,
    wilson_lower: f64,
    wilson_upper: f64,
    corrected_lower: f64,
    corrected_upper: f64,
}

#[test]
fn proportion_ci_matches_r() {
    let f: Cases<PropCiCase> = load("htest_prop_ci");
    for c in &f.cases {
        for (method, lower, upper) in [
            (ProportionMethod::Exact, c.lower, c.upper),
            (ProportionMethod::Wilson, c.wilson_lower, c.wilson_upper),
            (
                ProportionMethod::WilsonCorr,
                c.corrected_lower,
                c.corrected_upper,
            ),
        ] {
            let ci = Proportion::fit(c.x, c.n)
                .unwrap()
                .ci(ProportionH::Rate { p0: 0.5, method }, c.level)
                .unwrap();
            for (end, got, want) in [("lower", ci.lower, lower), ("upper", ci.upper, upper)] {
                let label = format!("prop_ci({}, {}, {}) {method:?} {end}", c.x, c.n, c.level);
                let tol = Tol {
                    rel: 1e-14,
                    abs: 0.0,
                };
                assert_close(&label, got, want, tol);
            }
        }
    }
    assert_eq!(f.cases.len(), 60);
}

/// Up to n = 2⁵³ every count is an f64. Above it the exact test refuses, and the
/// interval and the effect size, which need the counts only to f64 precision, go on.
#[cfg(target_pointer_width = "64")]
#[test]
fn proportion_counts_above_2_pow_53() {
    let p0 = 1.0 - f64::EPSILON / 2.0;
    let h = ProportionH::Rate {
        p0,
        method: ProportionMethod::Exact,
    };
    // P(X ≥ n) = (1 − 2⁻⁵³)^(2⁵³) = e^(−1 − 2⁻⁵⁴ − …).
    let n = 1usize << 53;
    let r = Proportion::fit(n, n)
        .unwrap()
        .test(h, Sidedness::Greater, AN)
        .unwrap();
    assert!((r.p_value * std::f64::consts::E - 1.0).abs() < 1e-15);
    for n in [(1usize << 53) + 1, 1 << 60, usize::MAX] {
        let f = Proportion::fit(n, n).unwrap();
        for s in [Sidedness::Less, Sidedness::Greater, Sidedness::TwoSided] {
            assert!(
                matches!(f.test(h, s, AN), Err(StatError::TooLarge(_))),
                "{n} {s:?}"
            );
        }
        let e = f.effect_size(h, EffectKind::Default).unwrap();
        assert_eq!(e.value, f64::EPSILON / 2.0);
    }
    // The normal limit 1.959964·√(¼/2⁶⁰) = 1.959964·2⁻³¹, off by O(2⁻⁶⁰).
    let f = Proportion::fit(1 << 59, 1 << 60).unwrap();
    let ci = f.ci(h, 0.95).unwrap();
    let half = 1.959_963_984_540_054 / f64::from(1u32 << 31);
    assert!((ci.upper - 0.5 - half).abs() < 1e-15 && (0.5 - ci.lower - half).abs() < 1e-15);
}

#[derive(Deserialize)]
struct EffectCase {
    fit: String,
    kind: String,
    #[serde(default)]
    a: Vec<f64>,
    #[serde(default)]
    b: Vec<f64>,
    #[serde(default)]
    mu0: f64,
    #[serde(default)]
    groups: Vec<Vec<f64>>,
    #[serde(default)]
    observed: Vec<f64>,
    #[serde(default)]
    gof_expected: Vec<f64>,
    expected: f64,
}

#[test]
fn effect_sizes_match_r_effectsize() {
    let tol = || Tol {
        rel: 1e-12,
        abs: 1e-14,
    };
    let f: Cases<EffectCase> = load("htest_effects");
    for c in &f.cases {
        let kind = match c.kind.as_str() {
            "HedgesG" => EffectKind::HedgesG,
            "GlassDeltaA" => EffectKind::GlassDelta { control: Group::A },
            "GlassDeltaB" => EffectKind::GlassDelta { control: Group::B },
            "Unstandardised" => EffectKind::Unstandardised,
            "VarianceRatio" => EffectKind::VarianceRatio,
            "OmegaSquared" => EffectKind::OmegaSquared,
            "RSquared" => EffectKind::RSquared,
            "CohenW" => EffectKind::CohenW,
            other => panic!("unknown kind {other}"),
        };
        let mean_diff = TwoSampleH::Mean {
            var: VarAssumption::Welch,
        };
        let e = match c.fit.as_str() {
            "one" => OneSample::fit(&c.a)
                .unwrap()
                .effect_size(OneSampleH::Mean { mu0: c.mu0 }, kind),
            "paired" => OneSample::fit_paired(&c.a, &c.b)
                .unwrap()
                .effect_size(OneSampleH::Mean { mu0: 0.0 }, kind),
            "two" => TwoSample::fit(&c.a, &c.b)
                .unwrap()
                .effect_size(mean_diff, kind),
            "var" => TwoSample::fit(&c.a, &c.b)
                .unwrap()
                .effect_size(TwoSampleH::Var, kind),
            "groups" => {
                let g: Vec<&[f64]> = c.groups.iter().map(|g| g.as_slice()).collect();
                Groups::fit(&g).unwrap().effect_size(GroupsH::Omnibus, kind)
            }
            "cor" => Bivariate::fit(&c.a, &c.b, CorMethod::Pearson)
                .unwrap()
                .effect_size(BivariateH::Zero, kind),
            "counts" => Counts::fit(&c.observed).unwrap().effect_size(
                CountsH::Gof {
                    expected: &c.gof_expected,
                },
                kind,
            ),
            other => panic!("unknown fit {other}"),
        }
        .unwrap();
        assert_eq!(e.kind, kind);
        assert_close(&format!("{} {}", c.fit, c.kind), e.value, c.expected, tol());
    }
    assert_eq!(f.cases.len(), 11);
}

#[test]
fn errors_follow_the_hypothesis() {
    let unsupported = |r: Result<(), StatError>| matches!(r, Err(StatError::Unsupported(_)));
    let g: [&[f64]; 2] = [&[1., 2., 3.], &[2., 4., 5.]];
    let groups = Groups::fit(&g).unwrap();
    let table = Table::fit(&g).unwrap();
    let counts = Counts::fit(&[3., 5., 7.]).unwrap();
    let gof = CountsH::Gof {
        expected: &[5., 5., 5.],
    };
    let two = TwoSample::fit(&[1., 2., 3.], &[2., 4., 5.]).unwrap();
    let one = OneSample::fit(&[1., 2., 3.]).unwrap();
    let mu = OneSampleH::Mean { mu0: 0.0 };
    for s in [Sidedness::Less, Sidedness::Greater] {
        assert!(
            unsupported(groups.test(GroupsH::Omnibus, s, AN).map(drop)),
            "{s:?}"
        );
        assert!(unsupported(table.test(AUTO, s, AN).map(drop)));
        assert!(unsupported(counts.test(gof, s, AN).map(drop)));
    }
    assert!(unsupported(table.ci(AUTO, 0.95).map(drop)));
    assert!(unsupported(two.ci(TwoSampleH::Var, 0.95).map(drop)));
    assert!(unsupported(
        one.effect_size(mu, EffectKind::EtaSquared).map(drop)
    ));
    assert!(unsupported(
        one.effect_size(mu, EffectKind::GlassDelta { control: Group::A })
            .map(drop)
    ));
    assert!(unsupported(
        two.effect_size(TwoSampleH::Var, EffectKind::CohenD)
            .map(drop)
    ));
    assert!(unsupported(
        groups
            .effect_size(GroupsH::Omnibus, EffectKind::CramersV)
            .map(drop)
    ));
    assert!(unsupported(
        table.effect_size(AUTO, EffectKind::CohenW).map(drop)
    ));

    assert_eq!(
        OneSample::fit_paired(&[1., 2.], &[1., 2., 3.]).map(drop),
        Err(StatError::MismatchedLengths { a: 2, b: 3 })
    );
    assert_eq!(
        counts
            .test(
                CountsH::Gof {
                    expected: &[1., 2.]
                },
                Sidedness::TwoSided,
                AN
            )
            .map(drop),
        Err(StatError::MismatchedLengths { a: 3, b: 2 })
    );
    // 3 pairs fit but have no CI.
    let three = Bivariate::fit(&[1., 2., 4.], &[2., 1., 5.], CorMethod::Pearson);
    assert_eq!(
        three.unwrap().ci(BivariateH::Zero, 0.95).map(drop),
        Err(StatError::TooFewObservations { needed: 4, got: 3 })
    );
    assert_eq!(
        Bivariate::fit(&[1., 2.], &[2., 1.], CorMethod::Pearson).map(drop),
        Err(StatError::TooFewObservations { needed: 3, got: 2 })
    );
    let prop = Proportion::fit(3, 10).unwrap();
    assert_eq!(
        prop.test(
            ProportionH::Rate {
                p0: 1.5,
                method: ProportionMethod::Exact
            },
            Sidedness::Less,
            AN
        )
        .map(drop),
        Err(StatError::ProbabilityOutOfRange(1.5))
    );
}

// Proportions are rescaled to the observed total, as R's
// `chisq.test(c(10, 20, 30, 40), p = rep(0.25, 4))`: χ² = 20, w = √(20/100).
#[test]
fn gof_rescales_expected_proportions() -> Result<(), StatError> {
    let f = Counts::fit(&[10.0, 20.0, 30.0, 40.0])?;
    let h = CountsH::Gof {
        expected: &[0.25; 4],
    };
    let r = f.test(h, Sidedness::TwoSided, Method::Analytic)?;
    assert!((r.statistic - 20.0).abs() < 1e-12, "χ² {}", r.statistic);
    let w = f.effect_size(h, EffectKind::CohenW)?;
    assert!((w.value - 0.2f64.sqrt()).abs() < 1e-15);
    Ok(())
}

/// Everything the fits report on `x · 2^k`, as bits: statistic, df, p, effect
/// sizes, CI bounds divided by `2^k`, and the permutation p.
fn scaled_run(k: i32, up: impl Fn(f64) -> f64) -> Vec<u64> {
    let _ = k;
    let a: Vec<f64> = [1.5, -2.25, 0.75, 4.0, 3.125, -1.0, 2.5, 0.5]
        .iter()
        .map(|&v| up(v))
        .collect();
    let b: Vec<f64> = [0.25, 1.75, -0.5, 2.0, 1.0, 3.5, -2.75]
        .iter()
        .map(|&v| up(v))
        .collect();
    let c: Vec<f64> = [5.0, 4.5, 6.5, 7.25, 3.0, 5.5]
        .iter()
        .map(|&v| up(v))
        .collect();
    let down = |v: f64| libm::ldexp(v, -k);
    let perm = Method::Permutation {
        n_perm: 40,
        seed: 7,
    };
    let mut out = Vec::new();
    fn push_r(out: &mut Vec<u64>, r: &commonstats::TestResult) {
        out.extend([r.statistic, r.df.unwrap(), r.p_value].map(f64::to_bits));
    }
    let one = OneSample::fit(&a).unwrap();
    let paired = OneSample::fit_paired(
        &a,
        &b[..8.min(b.len())]
            .iter()
            .cloned()
            .chain([up(1.0)])
            .take(a.len())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let h0 = OneSampleH::Mean { mu0: 0.0 };
    for f in [&one, &paired] {
        for m in [AN, perm] {
            push_r(&mut out, &f.test(h0, Sidedness::TwoSided, m).unwrap());
        }
        let ci = f.ci(h0, 0.9).unwrap();
        out.extend([down(ci.lower), down(ci.upper)].map(f64::to_bits));
        for kind in [EffectKind::CohenD, EffectKind::HedgesG] {
            out.push(f.effect_size(h0, kind).unwrap().value.to_bits());
        }
        out.push(down(f.effect_size(h0, EffectKind::Unstandardised).unwrap().value).to_bits());
    }
    let two = TwoSample::fit(&a, &b).unwrap();
    for var in [VarAssumption::Welch, VarAssumption::Equal] {
        let h = TwoSampleH::Mean { var };
        for m in [AN, perm] {
            push_r(&mut out, &two.test(h, Sidedness::TwoSided, m).unwrap());
        }
        let ci = two.ci(h, 0.9).unwrap();
        out.extend([down(ci.lower), down(ci.upper)].map(f64::to_bits));
        out.push(
            two.effect_size(h, EffectKind::CohenD)
                .unwrap()
                .value
                .to_bits(),
        );
        out.push(
            down(
                two.effect_size(h, EffectKind::Unstandardised)
                    .unwrap()
                    .value,
            )
            .to_bits(),
        );
    }
    let groups = Groups::fit(&[&a, &b, &c]).unwrap();
    for m in [AN, perm] {
        push_r(
            &mut out,
            &groups
                .test(GroupsH::Omnibus, Sidedness::TwoSided, m)
                .unwrap(),
        );
    }
    out.push(
        groups
            .effect_size(GroupsH::Omnibus, EffectKind::OmegaSquared)
            .unwrap()
            .value
            .to_bits(),
    );
    let biv = Bivariate::fit(&a[..7], &b, CorMethod::Pearson).unwrap();
    for m in [AN, perm] {
        push_r(
            &mut out,
            &biv.test(BivariateH::Zero, Sidedness::TwoSided, m).unwrap(),
        );
    }
    out.push(
        biv.effect_size(BivariateH::Zero, EffectKind::R)
            .unwrap()
            .value
            .to_bits(),
    );
    out
}

#[test]
fn htest_scale_invariant() {
    let base = scaled_run(0, |v| v);
    for k in [-1000, -300, 260, 1000] {
        let got = scaled_run(k, |v| libm::ldexp(v, k));
        assert_eq!(got, base, "k = {k}");
    }
}

#[test]
fn htest_extreme_scales_are_finite() {
    let a: Vec<f64> = [1.0, 2.0, 4.0, 3.0, 5.0].iter().map(|v| v * 1e80).collect();
    let b: Vec<f64> = [2.0, 3.0, 1.0, 6.0, 7.0].iter().map(|v| v * 1e80).collect();
    let f = TwoSample::fit(&a, &b).unwrap();
    let h = TwoSampleH::Mean {
        var: VarAssumption::Welch,
    };
    let p = f.test(h, Sidedness::TwoSided, AN).unwrap().p_value;
    assert!(p.is_finite() && p > 0.0 && p < 1.0, "p = {p}");
    let biv = Bivariate::fit(
        &[1e300, -1e300, 2e300, 5e299],
        &[1.0, -1.0, 2.0, 0.5],
        CorMethod::Pearson,
    )
    .unwrap();
    let p = biv
        .test(BivariateH::Zero, Sidedness::TwoSided, AN)
        .unwrap()
        .p_value;
    assert!(p.is_finite(), "p = {p}");
}

#[test]
fn onesample_mu0_tiny_against_huge_data() {
    let x = [1.0e300, 1.1e300, 0.9e300, 1.2e300, 1.05e300];
    let f = OneSample::fit(&x).unwrap();
    let p = |mu0| {
        f.test(OneSampleH::Mean { mu0 }, Sidedness::TwoSided, AN)
            .unwrap()
            .p_value
    };
    assert_eq!(p(1e-10).to_bits(), p(0.0).to_bits());
}

#[test]
fn twosample_tiny_spread_against_constant() {
    // mpmath (60 digits). t = ∓|t|, df = 3, p = 0, the CI is the constant (the
    // 1e-300 half-width is below f64 resolution at it), F = ±inf or 0.
    let tiny = [1e-300, 2e-300, 3e-300, 4e-300];
    let h = TwoSampleH::Mean {
        var: VarAssumption::Welch,
    };
    let tol = || Tol {
        rel: 1e-12,
        abs: 0.0,
    };
    // True t of the last three is beyond f64 (mpmath: -1.5e310 and larger), df is 3.
    let cases: [(Vec<f64>, f64, f64); 6] = [
        (vec![2.0; 2], 3.0983866769659335e300, 2.0),
        (vec![9e7; 5], 1.39427400463467e+308, 9e7),
        (vec![1e10; 2], f64::INFINITY, 1e10),
        (vec![2f64.powi(280); 1000], f64::INFINITY, 2f64.powi(280)),
        (vec![2f64.powi(282); 1000], f64::INFINITY, 2f64.powi(282)),
        (vec![1e100; 2], f64::INFINITY, 1e100),
    ];
    for (c, t, mid) in cases {
        for (a, b, sign) in [(&tiny[..], &c[..], -1.0), (&c[..], &tiny[..], 1.0)] {
            let f = TwoSample::fit(a, b).unwrap();
            let r = f.test(h, Sidedness::TwoSided, AN).unwrap();
            if t.is_finite() {
                assert_close("t", r.statistic, sign * t, tol());
            } else {
                assert_eq!(r.statistic, sign * t);
            }
            assert_close("df", r.df.unwrap(), 3.0, tol());
            assert_eq!(r.p_value, 0.0);
            let ci = f.ci(h, 0.95).unwrap();
            assert_eq!((ci.lower, ci.upper), (sign * mid, sign * mid));
            let v = f
                .effect_size(TwoSampleH::Var, EffectKind::Default)
                .unwrap()
                .value;
            assert_eq!(v, if sign < 0.0 { f64::INFINITY } else { 0.0 });
        }
    }
}

#[test]
fn twosample_spread_far_below_other_sample() {
    // One sample's sd is 1.3e-600 (`tiny`) or 6.4e-632 (`sub`, the smallest f64
    // spread) of the other sample's largest value. mpmath (60 digits): true
    // F = 7e-1201 / 3e-1262 (or the inverse), so 0 or inf; true df = 2 + O(1e-1200).
    let tiny = [1e-300, 2e-300, 3e-300, 4e-300];
    let sub = [5e-324, 1e-323, 1.5e-323, 2e-323];
    let h = TwoSampleH::Mean {
        var: VarAssumption::Welch,
    };
    let tol = || Tol {
        rel: 1e-12,
        abs: 0.0,
    };
    let check = |a: &[f64], b: &[f64], t: f64, df: f64, p: f64, ci: (f64, f64), f: f64| {
        let fit = TwoSample::fit(a, b).unwrap();
        let r = fit.test(h, Sidedness::TwoSided, AN).unwrap();
        if t.is_finite() {
            assert_close("t", r.statistic, t, tol());
        } else {
            assert_eq!(r.statistic, t);
        }
        assert_close("df", r.df.unwrap(), df, tol());
        if p == 0.0 {
            assert_eq!(r.p_value, 0.0);
        } else {
            assert_close("p", r.p_value, p, tol());
        }
        let c = fit.ci(h, 0.95).unwrap();
        for (got, want) in [(c.lower, ci.0), (c.upper, ci.1)] {
            if want.is_finite() {
                assert_close("ci", got, want, tol());
            } else {
                assert_eq!(got, want);
            }
        }
        let fr = fit.test(TwoSampleH::Var, Sidedness::Greater, AN).unwrap();
        assert_eq!(fr.statistic, f);
        let v = fit
            .effect_size(TwoSampleH::Var, EffectKind::Default)
            .unwrap()
            .value;
        assert_eq!(v, f);
    };
    let inf = f64::INFINITY;
    // Against a constant sample: t is beyond f64 (about 1e600), df = n_tiny − 1,
    // the CI is the difference of the means.
    for (x, c) in [(&tiny, vec![1e300; 2]), (&sub, vec![1e308; 3])] {
        let m = c[0];
        check(x, &c, -inf, 3.0, 0.0, (-m, -m), inf);
        check(&c, x, inf, 3.0, 0.0, (m, m), 0.0);
    }
    // Against a non-constant sample: t, p and the CI are finite (the CI end
    // beyond f64 is inf), df = n_other − 1.
    let b1 = [1e300, 2e300, 4e300];
    let (t1, p1) = (2.6457513110645907, 0.11808289631180313);
    let ci1 = (-1.461249700263428e300, 6.127916366930095e300);
    check(&tiny, &b1, -t1, 2.0, p1, (-ci1.1, -ci1.0), 0.0);
    check(&b1, &tiny, t1, 2.0, p1, ci1, inf);
    let b2 = [1e308, 1.5e308, 1.7e308];
    let (t2, p2, lo2) = (6.72538245981366, 0.02140165382980754, 5.043314104970399e307);
    check(&sub, &b2, -t2, 2.0, p2, (-inf, -lo2), 0.0);
    check(&b2, &sub, t2, 2.0, p2, (lo2, inf), inf);
}

/// The NaN rule of the fits: NaN in the data propagates (Omit is
/// `nan::complete` first), ±inf makes a moment-based statistic NaN, zero
/// spread is NaN for 0/0 and the limit for a nonzero difference over it, and a
/// NaN hypothesis value is a `DomainError`.
#[test]
fn htest_nan_inf_zero_spread() -> Result<(), StatError> {
    use commonstats::nan;
    let (nan_, inf) = (f64::NAN, f64::INFINITY);
    let mu = |mu0| OneSampleH::Mean { mu0 };
    let sides = [Sidedness::TwoSided, Sidedness::Greater, Sidedness::Less];
    let all_nan = |f: &OneSample| -> Result<(), StatError> {
        for s in sides {
            let r = f.test(mu(0.0), s, AN)?;
            assert!(r.statistic.is_nan() && r.p_value.is_nan(), "{s:?}");
        }
        let ci = f.ci(mu(0.0), 0.95)?;
        assert!(ci.lower.is_nan() && ci.upper.is_nan());
        assert!(f.effect_size(mu(0.0), EffectKind::CohenD)?.value.is_nan());
        Ok(())
    };

    // NaN in the data propagates; `nan::complete` first gives the omit values.
    let xs = [1.0, nan_, 3.0];
    all_nan(&OneSample::fit(&xs)?)?;
    let r = OneSample::fit(&nan::complete(&xs)?)?.test(mu(0.0), Sidedness::TwoSided, AN)?;
    assert_eq!((r.statistic, r.df), (2.0, Some(1.0)));
    assert!((r.p_value / 0.2951672353008665 - 1.0).abs() <= 1e-14);
    let (a, b) = ([1.0, 2.0, 4.0, nan_], [0.5, 1.0, 2.5, 1.0]);
    all_nan(&OneSample::fit_paired(&a, &b)?)?;
    let (ca, cb) = nan::complete_pairs(&a, &b)?;
    let omit = OneSample::fit_paired(&ca, &cb)?.test(mu(0.0), Sidedness::TwoSided, AN)?;
    let want = OneSample::fit_paired(&a[..3], &b[..3])?.test(mu(0.0), Sidedness::TwoSided, AN)?;
    assert_eq!(omit, want);
    let c = Bivariate::fit(&a, &b, CorMethod::Pearson)?;
    let r = c.test(BivariateH::Zero, Sidedness::TwoSided, AN)?;
    assert!(r.statistic.is_nan() && r.p_value.is_nan());
    assert!(
        c.effect_size(BivariateH::Zero, EffectKind::R)?
            .value
            .is_nan()
    );
    let r = Bivariate::fit(&ca, &cb, CorMethod::Pearson)?.test(
        BivariateH::Zero,
        Sidedness::TwoSided,
        AN,
    )?;
    let want = Bivariate::fit(&a[..3], &b[..3], CorMethod::Pearson)?.test(
        BivariateH::Zero,
        Sidedness::TwoSided,
        AN,
    )?;
    assert_eq!(r, want);
    // inf − inf is a NaN difference: propagated, not dropped.
    all_nan(&OneSample::fit_paired(
        &[1.0, 2.0, inf, 4.0],
        &[0.5, 1.0, inf, 2.5],
    )?)?;

    // ±inf: every moment-based output is NaN, never Err.
    let x = [1.0, 2.0, 3.5, 5.0];
    for v in [inf, -inf] {
        let y = [1.0, v, 2.0, 3.0];
        all_nan(&OneSample::fit(&y)?)?;
        let two = TwoSample::fit(&y, &x)?;
        for h in [
            TwoSampleH::Mean {
                var: VarAssumption::Equal,
            },
            TwoSampleH::Mean {
                var: VarAssumption::Welch,
            },
            TwoSampleH::Var,
        ] {
            let r = two.test(h, Sidedness::TwoSided, AN)?;
            assert!(r.statistic.is_nan() && r.p_value.is_nan(), "{h:?}");
            assert!(two.effect_size(h, EffectKind::Default)?.value.is_nan());
            if h != TwoSampleH::Var {
                let ci = two.ci(h, 0.95)?;
                assert!(ci.lower.is_nan() && ci.upper.is_nan());
            }
        }
        let g = Groups::fit(&[&y, &x])?;
        let r = g.test(GroupsH::Omnibus, Sidedness::TwoSided, AN)?;
        assert!(r.statistic.is_nan() && r.p_value.is_nan());
        assert!(
            g.effect_size(GroupsH::Omnibus, EffectKind::Default)?
                .value
                .is_nan()
        );
        let c = Bivariate::fit(&y, &x, CorMethod::Pearson)?;
        let r = c.test(BivariateH::Zero, Sidedness::TwoSided, AN)?;
        assert!(r.statistic.is_nan() && r.p_value.is_nan());
        assert!(
            c.effect_size(BivariateH::Zero, EffectKind::R)?
                .value
                .is_nan()
        );
        let ci = c.ci(BivariateH::Zero, 0.95)?;
        assert!(ci.lower.is_nan() && ci.upper.is_nan());
    }

    // Zero spread, 0/0: NaN.
    let two_two = [2.0, 2.0];
    let one = OneSample::fit(&two_two)?;
    let r = one.test(mu(2.0), Sidedness::TwoSided, AN)?;
    assert!(r.statistic.is_nan() && r.p_value.is_nan());
    assert!(one.effect_size(mu(2.0), EffectKind::CohenD)?.value.is_nan());
    let two = TwoSample::fit(&two_two, &two_two)?;
    for h in [
        TwoSampleH::Mean {
            var: VarAssumption::Equal,
        },
        TwoSampleH::Mean {
            var: VarAssumption::Welch,
        },
        TwoSampleH::Var,
    ] {
        let r = two.test(h, Sidedness::TwoSided, AN)?;
        assert!(r.statistic.is_nan() && r.p_value.is_nan(), "{h:?}");
        assert!(two.effect_size(h, EffectKind::Default)?.value.is_nan());
    }
    let g = Groups::fit(&[&two_two, &two_two])?;
    let r = g.test(GroupsH::Omnibus, Sidedness::TwoSided, AN)?;
    assert!(r.statistic.is_nan() && r.p_value.is_nan());
    assert!(
        g.effect_size(GroupsH::Omnibus, EffectKind::Default)?
            .value
            .is_nan()
    );

    // Zero spread, c/0: ±inf with p from the limit.
    for (s, p) in [
        (Sidedness::TwoSided, 0.0),
        (Sidedness::Greater, 0.0),
        (Sidedness::Less, 1.0),
    ] {
        let r = one.test(mu(0.0), s, AN)?;
        assert_eq!((r.statistic, r.p_value), (inf, p), "{s:?}");
    }
    let five = [5.0; 10];
    let two = TwoSample::fit(&two_two, &five)?;
    for var in [VarAssumption::Equal, VarAssumption::Welch] {
        let h = TwoSampleH::Mean { var };
        let r = two.test(h, Sidedness::TwoSided, AN)?;
        assert_eq!((r.statistic, r.p_value), (-inf, 0.0), "{var:?}");
        if var == VarAssumption::Welch {
            assert!(r.df.is_some_and(f64::is_nan));
        }
        let r = two.test(h, Sidedness::Greater, AN)?;
        assert_eq!(r.p_value, 1.0, "{var:?}");
        let ci = two.ci(h, 0.95)?;
        assert_eq!((ci.lower, ci.upper), (-3.0, -3.0), "{var:?}");
        assert_eq!(two.effect_size(h, EffectKind::CohenD)?.value, -inf);
    }
    let r = TwoSample::fit(&[1.0, 3.0], &five)?.test(TwoSampleH::Var, Sidedness::TwoSided, AN)?;
    assert_eq!((r.statistic, r.p_value), (inf, 0.0));

    // A NaN hypothesis value is an invalid call.
    let dom = |r: Result<(), StatError>| matches!(r, Err(StatError::DomainError(_)));
    let f = OneSample::fit(&x)?;
    assert!(dom(f.test(mu(nan_), Sidedness::TwoSided, AN).map(drop)));
    assert!(dom(f.ci(mu(nan_), 0.95).map(drop)));
    assert!(dom(f.effect_size(mu(nan_), EffectKind::CohenD).map(drop)));
    let prop = Proportion::fit(3, 10)?;
    let rate = ProportionH::Rate {
        p0: nan_,
        method: ProportionMethod::Exact,
    };
    assert!(dom(prop.test(rate, Sidedness::TwoSided, AN).map(drop)));
    assert!(dom(prop.ci(rate, 0.95).map(drop)));
    assert!(dom(prop.effect_size(rate, EffectKind::Default).map(drop)));

    // Zero spread in the second sample far below the first's scale: Welch df
    // n_a − 1, t about −1.9e44.
    let f = TwoSample::fit(
        &[1e-300, 2e-300, 3e-300, 4e-300],
        &[1.2344999999999999e-256; 5],
    )?;
    let r = f.test(
        TwoSampleH::Mean {
            var: VarAssumption::Welch,
        },
        Sidedness::TwoSided,
        AN,
    )?;
    assert_close(
        "df",
        r.df.unwrap(),
        3.0,
        Tol {
            rel: 1e-12,
            abs: 0.0,
        },
    );
    assert!(
        r.statistic < -1.8e44 && r.statistic > -2.0e44,
        "t = {}",
        r.statistic
    );

    // Permutation with a NaN observed statistic: p NaN.
    let perm = Method::Permutation {
        n_perm: 50,
        seed: 3,
    };
    let r = OneSample::fit(&xs)?.test(mu(0.0), Sidedness::TwoSided, perm)?;
    assert!(r.p_value.is_nan());
    let r = TwoSample::fit(&two_two, &two_two)?.test(
        TwoSampleH::Mean {
            var: VarAssumption::Equal,
        },
        Sidedness::Greater,
        perm,
    )?;
    assert!(r.statistic.is_nan() && r.p_value.is_nan());
    Ok(())
}

/// A NaN or ±∞ in one sample next to a tiny spread in the other: F and p are
/// NaN, as for any other spread.
#[test]
fn var_ratio_stays_nan_next_to_a_tiny_spread() {
    let tiny = [1e-150, 2e-150, 3e-150];
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let with_bad = [bad, 1.0, 2.0];
        for (a, b) in [(&with_bad, &tiny), (&tiny, &with_bad)] {
            let r = TwoSample::fit(a, b)
                .unwrap()
                .test(TwoSampleH::Var, Sidedness::TwoSided, AN)
                .unwrap();
            assert!(r.statistic.is_nan(), "F = {} for {a:?}, {b:?}", r.statistic);
            assert!(r.p_value.is_nan(), "p = {} for {a:?}, {b:?}", r.p_value);
        }
    }
}

/// Glass's Δ with a control spread far below the other group's values:
/// (2s − 2)/s for the control `[s, 2s, 3s]`.
#[test]
fn glass_delta_with_a_tiny_control_spread() {
    let h = TwoSampleH::Mean {
        var: VarAssumption::Welch,
    };
    for (s, want) in [(1e-161, -2e161), (1e-200, -2e200)] {
        let f = TwoSample::fit(&[s, 2.0 * s, 3.0 * s], &[1.0, 2.0, 3.0]).unwrap();
        let d = f
            .effect_size(h, EffectKind::GlassDelta { control: Group::A })
            .unwrap()
            .value;
        assert!(
            (d / want - 1.0).abs() < 1e-14,
            "Glass delta {d:e}, want {want:e}"
        );
    }
}
