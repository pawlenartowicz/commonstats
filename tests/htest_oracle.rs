use commonstats::{
    Bivariate, BivariateH, CorMethod, Counts, CountsH, EffectKind, Group, Groups, GroupsH, Method,
    OneSample, OneSampleH, Sidedness, StatError, Table, TableH, TableMethod, TestResult, TwoSample,
    TwoSampleH, VarAssumption,
};

const TWO: Sidedness = Sidedness::TwoSided;
const AN: Method = Method::Analytic;

/// The two-sided variance-ratio F-test of `a` against `b`.
fn f_test_var(a: &[f64], b: &[f64]) -> TestResult {
    TwoSample::fit(a, b)
        .unwrap()
        .test(TwoSampleH::Var, TWO, AN)
        .unwrap()
}
use serde::Deserialize;

mod common;
use common::{Tol, assert_close, load};

// Fixtures carry mpmath truth (scripts/gen_oracle.py gen_htest). Statistic, df
// and CI 1e-12, p-value 1e-10: relative with an absolute floor.
const STAT: Tol = Tol {
    rel: 1e-12,
    abs: 1e-14,
}; // t / F / χ² / r
const DF: Tol = Tol {
    rel: 1e-12,
    abs: 1e-12,
};
const CI: Tol = Tol {
    rel: 1e-12,
    abs: 1e-9,
};
const PVAL: Tol = Tol {
    rel: 1e-10,
    abs: 1e-14,
};

#[derive(Deserialize)]
struct TtestFixture {
    a: Vec<f64>,
    b: Vec<f64>,
    // mpmath pooled-SD Cohen's d of a vs b.
    cohen_d: f64,
    rows: Vec<Row>,
}
#[derive(Deserialize)]
struct Row {
    args: Vec<String>,
    // [t, p, df]
    expected: Vec<f64>,
    // 95% CI [lower, upper], mpmath; cross-checked with R t.test()$conf.int.
    ci: Vec<f64>,
}

const CHISQ: TableH = TableH::Independence {
    method: TableMethod::ChiSq,
};

#[test]
fn ttests_match_scipy() {
    let f: TtestFixture = load("ttests");
    for row in &f.rows {
        let name = row.args[0].as_str();
        let (r, ci) = match name {
            "one" | "paired" => {
                let fit = if name == "one" {
                    OneSample::fit(&f.a)
                } else {
                    OneSample::fit_paired(&f.a[..8], &f.b[..8])
                }
                .unwrap();
                let mu0 = if name == "one" { 5.0 } else { 0.0 };
                let h = OneSampleH::Mean { mu0 };
                (fit.test(h, TWO, AN).unwrap(), fit.ci(h, 0.95).unwrap())
            }
            "student" | "welch" => {
                let var = if name == "student" {
                    VarAssumption::Equal
                } else {
                    VarAssumption::Welch
                };
                let fit = TwoSample::fit(&f.a, &f.b).unwrap();
                let h = TwoSampleH::Mean { var };
                (fit.test(h, TWO, AN).unwrap(), fit.ci(h, 0.95).unwrap())
            }
            other => panic!("unknown row {other}"),
        };
        assert_close(&format!("{name}: t"), r.statistic, row.expected[0], STAT);
        assert_close(&format!("{name}: p"), r.p_value, row.expected[1], PVAL);
        assert_close(&format!("{name}: df"), r.df.unwrap(), row.expected[2], DF);
        assert_close(&format!("{name}: ci lower"), ci.lower, row.ci[0], CI);
        assert_close(&format!("{name}: ci upper"), ci.upper, row.ci[1], CI);
    }

    // Cohen's d (pooled SD) paired with Student's t.
    let d = TwoSample::fit(&f.a, &f.b)
        .unwrap()
        .effect_size(
            TwoSampleH::Mean {
                var: VarAssumption::Equal,
            },
            EffectKind::Default,
        )
        .unwrap();
    assert_eq!(d.kind, EffectKind::CohenD);
    assert_close("cohen_d", d.value, f.cohen_d, STAT);
}

#[derive(Deserialize)]
struct AnovaFix {
    groups: Vec<Vec<f64>>,
    #[serde(rename = "F")]
    f: f64,
    p: f64,
    df1: f64,
    df2: f64,
    eta2: f64,
}
#[derive(Deserialize)]
struct Chi2Fix {
    gof_obs: Vec<f64>,
    gof_exp: Vec<f64>,
    gof_chi2: f64,
    gof_p: f64,
    table: Vec<Vec<f64>>,
    ind_chi2: f64,
    ind_p: f64,
    ind_df: f64,
}

#[test]
fn anova_matches_scipy() {
    let fx: AnovaFix = load("anova");
    let groups: Vec<&[f64]> = fx.groups.iter().map(|g| g.as_slice()).collect();
    let fit = Groups::fit(&groups).unwrap();
    let r = fit.test(GroupsH::Omnibus, Sidedness::TwoSided, AN).unwrap();
    assert_close("F", r.statistic, fx.f, STAT);
    assert_close("p", r.p_value, fx.p, PVAL);
    assert_eq!(r.df, Some(fx.df1));
    assert_eq!(r.df2, Some(fx.df2));
    let e = fit
        .effect_size(GroupsH::Omnibus, EffectKind::Default)
        .unwrap();
    assert_eq!(e.kind, EffectKind::EtaSquared);
    assert_close("eta2", e.value, fx.eta2, STAT);
}

// scipy.stats.f_oneway([1.5, 2.5, 4], [9.25], [5, 7.5]), with the sums of squares
// of R `aov`. The powers of two reach the rescaled fits.
#[test]
fn anova_with_a_group_of_one() {
    for scale in [1.0, pow2(900), pow2(-900)] {
        let g = [vec![1.5, 2.5, 4.0], vec![9.25], vec![5.0, 7.5]]
            .map(|g| g.iter().map(|x| x * scale).collect::<Vec<f64>>());
        let fit = Groups::fit(&g.each_ref().map(|g| &g[..])).unwrap();
        let r = fit.test(GroupsH::Omnibus, Sidedness::TwoSided, AN).unwrap();
        assert_close("F", r.statistic, 8.94288079470199, STAT);
        assert_close("p", r.p_value, 0.05443853228964916, PVAL);
        assert_eq!((r.df, r.df2), (Some(2.0), Some(3.0)));
        let e = fit.effect_size(GroupsH::Omnibus, EffectKind::EtaSquared);
        let (ssb, ssw) = (37.51041666666666, 6.291666666666668);
        assert_close("eta2", e.unwrap().value, ssb / (ssb + ssw), STAT);
    }
    let few = |needed, got| Some(StatError::TooFewObservations { needed, got });
    assert_eq!(Groups::fit(&[&[1.0], &[2.0], &[3.0]]).err(), few(4, 3));
    assert_eq!(Groups::fit(&[&[1.0, 2.0]]).err(), few(2, 1));
    assert_eq!(
        Groups::fit(&[&[1.0, 2.0], &[]]).err(),
        Some(StatError::EmptyInput)
    );
}

// R t.test(9, b, var.equal = TRUE), and d and Glass's Δ from the sd of b.
#[test]
fn pooled_t_with_a_group_of_one() {
    let equal = TwoSampleH::Mean {
        var: VarAssumption::Equal,
    };
    let few = |needed, got| Some(StatError::TooFewObservations { needed, got });
    for scale in [1.0, pow2(900), pow2(-900)] {
        let b = [1.5, 2.5, 4.0, 7.0, 7.5].map(|x| x * scale);
        let f = TwoSample::fit(&[9.0 * scale], &b).unwrap();
        let r = f.test(equal, Sidedness::TwoSided, AN).unwrap();
        assert_close("t", r.statistic, 1.538967528127731, STAT);
        assert_close("p", r.p_value, 0.1986443085894817, PVAL);
        assert_eq!(r.df, Some(4.0));
        let ci = f.ci(equal, 0.95).unwrap();
        assert_close("lower", ci.lower / scale, -3.618431835004315, STAT);
        assert_close("upper", ci.upper / scale, 12.618431835004314, STAT);
        let es = |kind| f.effect_size(equal, kind).map(|e| e.value);
        // The variance of b is 7.125.
        let d = 4.5 / 7.125_f64.sqrt();
        let glass = |control| es(EffectKind::GlassDelta { control });
        assert_close("d", es(EffectKind::CohenD).unwrap(), d, STAT);
        assert_close("glass", glass(Group::B).unwrap(), d, STAT);
        assert_eq!(glass(Group::A).err(), few(2, 1));

        // What needs a variance of its own in each group.
        let welch = TwoSampleH::Mean {
            var: VarAssumption::Welch,
        };
        for h in [welch, TwoSampleH::Var] {
            assert_eq!(f.test(h, Sidedness::Less, AN).err(), few(2, 1));
        }
        assert_eq!(f.ci(welch, 0.95).err(), few(2, 1));
        let ratio = f.effect_size(TwoSampleH::Var, EffectKind::Default);
        assert_eq!(ratio.err(), few(2, 1));
    }
    // Of the 6 splits, 9 and 1.5 alone tie for the largest |t|: p is 1/3.
    let f = TwoSample::fit(&[9.0], &[1.5, 2.5, 4.0, 7.0, 7.5]).unwrap();
    let perm = Method::Permutation {
        n_perm: 2000,
        seed: 2,
    };
    let p = f.test(equal, Sidedness::TwoSided, perm).unwrap().p_value;
    assert!((p - 1.0 / 3.0).abs() < 0.053, "{p}");
    // One value each: only the difference is left.
    let f = TwoSample::fit(&[3.0], &[4.0]).unwrap();
    assert_eq!(f.test(equal, Sidedness::Less, AN).err(), few(3, 2));
    assert_eq!(f.ci(equal, 0.95).err(), few(3, 2));
    assert_eq!(f.effect_size(equal, EffectKind::Default).err(), few(3, 2));
    let diff = f.effect_size(equal, EffectKind::Unstandardised).unwrap();
    assert_eq!(diff.value, -1.0);
    // J(1) = 0, also against an infinite d.
    let f = TwoSample::fit(&[1.0], &[2.0, 2.0]).unwrap();
    assert_eq!(
        f.effect_size(equal, EffectKind::HedgesG).unwrap().value,
        0.0
    );
}
#[test]
fn chi2_matches_scipy() {
    let fx: Chi2Fix = load("chi2");
    let g = Counts::fit(&fx.gof_obs)
        .unwrap()
        .test(
            CountsH::Gof {
                expected: &fx.gof_exp,
            },
            Sidedness::TwoSided,
            AN,
        )
        .unwrap();
    assert_close("gof χ²", g.statistic, fx.gof_chi2, STAT);
    assert_close("gof p", g.p_value, fx.gof_p, PVAL);
    let table: Vec<&[f64]> = fx.table.iter().map(|r| r.as_slice()).collect();
    let fit = Table::fit(&table).unwrap();
    let i = fit.test(CHISQ, Sidedness::TwoSided, AN).unwrap();
    assert_close("ind χ²", i.statistic, fx.ind_chi2, STAT);
    assert_close("ind p", i.p_value, fx.ind_p, PVAL);
    assert_close("ind df", i.df.unwrap(), fx.ind_df, DF);
    let v = fit.effect_size(CHISQ, EffectKind::Default).unwrap();
    assert_eq!(v.kind, EffectKind::CramersV);
    assert!(
        (v.value - 0.05433137570422292).abs() < 1e-9,
        "cramers_v {}",
        v.value
    );
}

#[derive(Deserialize)]
struct CorFix {
    a: Vec<f64>,
    b: Vec<f64>,
    r: f64,
    t: f64,
    p: f64,
}

#[test]
fn pearson_cor_matches_scipy() {
    let fx: CorFix = load("cor");
    let fit = Bivariate::fit(&fx.a, &fx.b, CorMethod::Pearson).unwrap();
    let res = fit.test(BivariateH::Zero, TWO, AN).unwrap();
    let r = fit
        .effect_size(BivariateH::Zero, EffectKind::Default)
        .unwrap();
    assert_eq!(r.kind, EffectKind::R);
    assert_close("r", r.value, fx.r, STAT);
    assert_close("p", res.p_value, fx.p, PVAL);
    assert_close("t", res.statistic, fx.t, STAT);
}

#[derive(Deserialize)]
struct CorNear {
    name: String,
    a: Vec<f64>,
    b: Vec<f64>,
    u: f64,
    t: f64,
    p_greater: f64,
    p_less: f64,
    p_two_sided: f64,
    /// (level, lower, upper)
    ci: Vec<(f64, f64, f64)>,
    /// (two-sided p, largest |t| past draw 0) of 2000 draws, seed 11
    perm: Option<(f64, f64)>,
}

/// 1 − r² from 0.5 down to 1e-27 against mpmath. t is a sum of rounded
/// residuals, so it keeps its digits however close |r| is to 1, and so do the
/// p of every side, the CI ends, and the permutation draws: the mirrored
/// arrangement of evenly spaced x ties the observed |t| exactly. The draws take
/// the typed decimals exactly (2.001 is 2001/1000), and so does their reference.
#[test]
fn correlation_near_one() {
    let rows: Vec<CorNear> = load("htest_cor_near");
    let rel = |what: &str, got: f64, want: f64, tol: f64| {
        let err = ((got - want) / want).abs();
        assert!(
            got == want || err <= tol,
            "{what}: {got:e} vs {want:e}, off by {err:e}"
        );
    };
    let mut perms = 0;
    for c in &rows {
        let f = Bivariate::fit(&c.a, &c.b, CorMethod::Pearson).unwrap();
        let test = |s| f.test(BivariateH::Zero, s, AN).unwrap();
        let what = |k: &str| format!("{}, 1 - r² = {:.1e}, {k}", c.name, c.u);
        rel(&what("t"), test(TWO).statistic, c.t, 1e-14);
        // p moves by df times the relative error of t.
        let p_tol = 1e-14 * c.a.len() as f64;
        rel(
            &what("p two-sided"),
            test(TWO).p_value,
            c.p_two_sided,
            p_tol,
        );
        rel(
            &what("p greater"),
            test(Sidedness::Greater).p_value,
            c.p_greater,
            p_tol,
        );
        rel(
            &what("p less"),
            test(Sidedness::Less).p_value,
            c.p_less,
            p_tol,
        );
        for &(level, lower, upper) in &c.ci {
            let ci = f.ci(BivariateH::Zero, level).unwrap();
            assert!(
                (ci.lower - lower).abs() <= 1e-15,
                "{} {}",
                what("lower"),
                ci.lower - lower
            );
            assert!(
                (ci.upper - upper).abs() <= 1e-15,
                "{} {}",
                what("upper"),
                ci.upper - upper
            );
        }
        if let Some((p, null_max)) = c.perm {
            let m = Method::Permutation {
                n_perm: 2000,
                seed: 11,
            };
            let r = f.test(BivariateH::Zero, TWO, m).unwrap();
            assert_eq!(r.p_value, p, "{}", what("permutation p"));
            let info = r.perm.unwrap();
            rel(&what("null_max"), info.null_max, null_max, 1e-14);
            perms += 1;
        }
    }
    assert_eq!((rows.len(), perms), (29, 16));
}

/// A line whose values are rounded to f64 is a perfect fit on both signs, and
/// its mirrored arrangement ties it.
#[test]
fn rounded_line_is_a_perfect_fit() {
    let a: Vec<f64> = (1..=5).map(f64::from).collect();
    for slope in [0.1, -0.1, 3.0, -0.7] {
        let b: Vec<f64> = a.iter().map(|v| slope * v + 0.3).collect();
        let f = Bivariate::fit(&a, &b, CorMethod::Pearson).unwrap();
        let r = f.test(BivariateH::Zero, TWO, AN).unwrap();
        assert_eq!(
            (r.statistic, r.p_value),
            (f64::INFINITY.copysign(slope), 0.0)
        );
        let ci = f.ci(BivariateH::Zero, 0.95).unwrap();
        assert_eq!((ci.lower, ci.upper), (slope.signum(), slope.signum()));
        let m = Method::Permutation {
            n_perm: 5000,
            seed: 1,
        };
        let null = f.test(BivariateH::Zero, TWO, m).unwrap().perm.unwrap().null;
        // 2 of the 120 arrangements, about 83 of 5000 draws.
        let ties = null.iter().filter(|t| t.is_infinite()).count();
        assert!(
            (50..120).contains(&ties),
            "slope {slope}: {ties} infinite draws"
        );
    }
}

#[derive(Deserialize)]
struct FtestFix {
    a: Vec<f64>,
    b: Vec<f64>,
    #[serde(rename = "F")]
    f: f64,
    df1: f64,
    p: f64,
}

#[test]
fn f_test_var_matches_scipy() {
    let fx: FtestFix = load("ftest");
    let r = f_test_var(&fx.a, &fx.b);
    assert_close("F", r.statistic, fx.f, STAT);
    assert_close("df1", r.df.unwrap(), fx.df1, DF);
    assert_eq!(r.df2, Some(fx.b.len() as f64 - 1.0));
    assert_close("p", r.p_value, fx.p, PVAL);
}

#[test]
fn f_test_var_lower_tail_keeps_relative_accuracy() {
    // var(a)/var(b) ≈ 2.1e-8 puts the two-sided p in the lower tail, where
    // 2·(1 − sf) would keep only ε absolute. Truth: mpmath (50 digits)
    // 2·I_x(2, 5/2) at the crate's F, x = 4F/(4F + 5); R `var.test(a, b)$p.value`
    // gives 2.5861855301152691e-15.
    let a = [1.0, 1.001, 1.002, 0.999, 1.0005];
    let b = [0.0, 10.0, 20.0, 5.0, 15.0, 3.0];
    let r = f_test_var(&a, &b);
    // Relative only: PVAL's absolute floor exceeds the value itself.
    let rel = Tol {
        rel: 1e-12,
        abs: 0.0,
    };
    assert_close("p", r.p_value, 2.586_185_530_115_264_8e-15, rel);
}

#[test]
fn f_test_var_constant_samples_give_nan() {
    // F = 0/0; R `var.test(c(5, 5, 5), c(5, 5, 5))$p.value` is NaN, not 1.
    let r = f_test_var(&[5.0, 5.0, 5.0], &[5.0, 5.0, 5.0]);
    assert!(r.p_value.is_nan(), "p = {}", r.p_value);
}

#[test]
fn f_test_var_zero_variance_denominator_gives_zero() {
    // F = ∞; R `var.test(c(1, 2, 3), c(5, 5, 5))$p.value` is 0, not NaN.
    let r = f_test_var(&[1.0, 2.0, 3.0], &[5.0, 5.0, 5.0]);
    assert_eq!(r.statistic, f64::INFINITY);
    assert_eq!(r.p_value, 0.0);
}

#[test]
fn ci_mean_extreme_level_df1() {
    // [-1, 1]: mean 0 and se = 1 exactly, so the upper bound is the t critical
    // value at df 1, cot(π(1 − level)/2) from the f64 level (mpmath, 50 dps).
    for (level, want) in [
        (0.999_999_999_999, 636_633_855_803.559_3),
        (0.999_999_999_999_999, 637_129_015_469_184.3),
    ] {
        let ci = OneSample::fit(&[-1.0, 1.0])
            .unwrap()
            .ci(OneSampleH::Mean { mu0: 0.0 }, level)
            .unwrap();
        assert!(
            ((ci.upper - want) / want).abs() < 3e-15,
            "{level}: {:e}",
            ci.upper
        );
    }
}

#[test]
fn counts_validated() {
    use commonstats::StatError;
    for bad in [f64::NAN, -1.0, f64::INFINITY] {
        assert!(matches!(
            Counts::fit(&[bad, 1.0]),
            Err(StatError::DomainError(_))
        ));
    }
    let c = Counts::fit(&[3.0, 4.0]).unwrap();
    for bad in [f64::NAN, -1.0, f64::INFINITY] {
        let h = CountsH::Gof {
            expected: &[bad, 1.0],
        };
        assert!(matches!(
            c.test(h, Sidedness::TwoSided, AN),
            Err(StatError::DomainError(_))
        ));
        assert!(matches!(
            c.effect_size(h, EffectKind::Default),
            Err(StatError::DomainError(_))
        ));
    }
}

#[test]
fn counts_zero_expected_is_infinite() {
    let c = Counts::fit(&[3.0, 4.0]).unwrap();
    let r = c
        .test(
            CountsH::Gof {
                expected: &[0.0, 1.0],
            },
            Sidedness::TwoSided,
            AN,
        )
        .unwrap();
    assert_eq!(r.statistic, f64::INFINITY);
    assert_eq!(r.p_value, 0.0);
}

#[test]
fn counts_zero_zero_category_is_dropped() {
    let full = Counts::fit(&[5.0, 0.0, 7.0]).unwrap();
    let red = Counts::fit(&[5.0, 7.0]).unwrap();
    let a = full
        .test(
            CountsH::Gof {
                expected: &[1.0, 0.0, 1.0],
            },
            Sidedness::TwoSided,
            AN,
        )
        .unwrap();
    let b = red
        .test(
            CountsH::Gof {
                expected: &[1.0, 1.0],
            },
            Sidedness::TwoSided,
            AN,
        )
        .unwrap();
    assert_eq!(a.df, Some(1.0));
    assert_eq!(a.statistic, b.statistic);
    assert_eq!(a.p_value, b.p_value);
    // SciPy chisquare([5, 7], [6, 6]): statistic 1/3
    assert!((a.statistic - 1.0 / 3.0).abs() < 1e-15);
    let ea = full
        .effect_size(
            CountsH::Gof {
                expected: &[1.0, 0.0, 1.0],
            },
            EffectKind::Default,
        )
        .unwrap();
    let eb = red
        .effect_size(
            CountsH::Gof {
                expected: &[1.0, 1.0],
            },
            EffectKind::Default,
        )
        .unwrap();
    assert_eq!(ea.value, eb.value);
    let one = Counts::fit(&[5.0, 0.0]).unwrap();
    let h = CountsH::Gof {
        expected: &[1.0, 0.0],
    };
    assert!(one.test(h, Sidedness::TwoSided, AN).is_err());
    assert!(one.effect_size(h, EffectKind::Default).is_err());
}

#[test]
fn table_empty_rows_and_columns_are_dropped() {
    let full = Table::fit(&[&[10.0, 20.0, 30.0], &[0.0, 0.0, 0.0], &[6.0, 9.0, 17.0]]).unwrap();
    let red = Table::fit(&[&[10.0, 20.0, 30.0], &[6.0, 9.0, 17.0]]).unwrap();
    let t = CHISQ;
    let perm = Method::Permutation {
        n_perm: 50,
        seed: 1,
    };
    for m in [AN, perm] {
        let a = full.test(t, Sidedness::TwoSided, m).unwrap();
        let b = red.test(t, Sidedness::TwoSided, m).unwrap();
        assert_eq!(a.df, Some(2.0));
        assert_eq!(a.statistic, b.statistic);
        assert_eq!(a.p_value, b.p_value);
    }
    let col = Table::fit(&[&[10.0, 0.0, 20.0], &[6.0, 0.0, 9.0], &[3.0, 0.0, 4.0]]).unwrap();
    let col_red = Table::fit(&[&[10.0, 20.0], &[6.0, 9.0], &[3.0, 4.0]]).unwrap();
    assert_eq!(col.test(t, Sidedness::TwoSided, AN).unwrap().df, Some(2.0));
    for (x, y) in [(&full, &red), (&col, &col_red)] {
        let a = x.effect_size(t, EffectKind::Default).unwrap().value;
        let b = y.effect_size(t, EffectKind::Default).unwrap().value;
        assert_eq!(a, b);
    }
    let empty: [[&[f64]; 2]; 2] = [[&[1.0, 2.0], &[0.0, 0.0]], [&[1.0, 0.0], &[2.0, 0.0]]];
    for rows in empty {
        let f = Table::fit(&rows).unwrap();
        assert!(f.test(t, Sidedness::TwoSided, AN).is_err());
        assert!(f.effect_size(t, EffectKind::Default).is_err());
    }
}

fn pow2(k: i32) -> f64 {
    2f64.powi(k)
}

/// (statistic, p, effect size) of a table, or of counts against `expected`.
fn table_out(t: &[Vec<f64>]) -> (f64, f64, f64) {
    let rows: Vec<&[f64]> = t.iter().map(|r| r.as_slice()).collect();
    let f = Table::fit(&rows).unwrap();
    let r = f.test(CHISQ, Sidedness::TwoSided, AN).unwrap();
    let v = f.effect_size(CHISQ, EffectKind::CramersV).unwrap();
    (r.statistic, r.p_value, v.value)
}

fn counts_out(o: &[f64], e: &[f64]) -> (f64, f64, f64) {
    let f = Counts::fit(o).unwrap();
    let h = CountsH::Gof { expected: e };
    let r = f.test(h, Sidedness::TwoSided, AN).unwrap();
    let w = f.effect_size(h, EffectKind::Default).unwrap();
    (r.statistic, r.p_value, w.value)
}

/// χ² of the counts times 2^k is the statistic of the scaled counts; the effect
/// sizes do not move.
fn check_scale(df: f64, base: (f64, f64, f64), at: impl Fn(i32) -> (f64, f64, f64)) {
    for k in [-1000, -500, 0, 500, 1000] {
        let (s, p, v) = at(k);
        let want = base.0 * pow2(k);
        assert_eq!(s, want, "statistic at k = {k}");
        assert_eq!(
            p,
            commonstats::special::gamma_q(df / 2., s / 2.),
            "p at k = {k}"
        );
        assert_eq!(v.to_bits(), base.2.to_bits(), "effect size at k = {k}");
    }
}

#[test]
fn chi2_count_scale() {
    let tables = [
        vec![vec![10., 20.], vec![30., 40.]],
        vec![vec![1., 1.], vec![1., 2.]],
        vec![
            vec![12., 5., 9., 20.],
            vec![7., 14., 3., 11.],
            vec![6., 8., 25., 4.],
        ],
    ];
    for (t, df) in tables.iter().zip([1., 1., 6.]) {
        check_scale(df, table_out(t), |k| {
            let s: Vec<Vec<f64>> = t
                .iter()
                .map(|r| r.iter().map(|&c| c * pow2(k)).collect())
                .collect();
            table_out(&s)
        });
    }
    check_scale(2., counts_out(&[1., 2., 3.], &[1., 1., 1.]), |k| {
        let o: Vec<f64> = [1., 2., 3.].iter().map(|&c| c * pow2(k)).collect();
        let e: Vec<f64> = [1., 1., 1.].iter().map(|&c| c * pow2(k)).collect();
        counts_out(&o, &e)
    });

    let f = Counts::fit(&[1e308, 1e308]).unwrap();
    let r = f
        .test(
            CountsH::Gof {
                expected: &[1., 1.],
            },
            Sidedness::TwoSided,
            AN,
        )
        .unwrap();
    assert_eq!(r.statistic, 0.0);

    // One cell far from the rest: the statistic is 2^k times that of the scaled table.
    let big = table_out(&[vec![1e308, 1e308], vec![1e308, 1.]]);
    let small = table_out(&[
        vec![1e308 * pow2(-1023), 1e308 * pow2(-1023)],
        vec![1e308 * pow2(-1023), pow2(-1023)],
    ]);
    assert!(big.0 > 0.0 && big.0.is_finite());
    assert_eq!(big.0, small.0 * pow2(1023));

    let (s, _, _) = table_out(&[vec![1e300, 1e300], vec![1e300, 2e300]]);
    assert!(s.is_finite() && s > 0.0);

    // Counts near 1e-300 (2^-1000 is about 9.3e-302): the expected 1e-300 entry makes (o - e)² underflow.
    let x = pow2(-1000);
    let (s, p, _) = counts_out(&[x, 2. * x, 3. * x], &[x, 1., 1.]);
    let (s2, _, _) = counts_out(&[1., 2., 3.], &[1., pow2(1000), pow2(1000)]);
    assert!(s.is_finite() && p.is_finite());
    assert_eq!(s, s2 * x, "tiny counts");
    let (s3, _, _) = counts_out(&[1e-300, 2e-300, 3e-300], &[1e-300, 1., 1.]);
    assert!(s3.is_finite());
}

/// A total or count far below the largest keeps its own scale; true values
/// from mpmath on the same f64 inputs.
#[test]
fn chi2_far_apart_counts() {
    let close = |got: (f64, f64, f64), want: (f64, f64)| {
        assert!(
            (got.0 / want.0 - 1.).abs() < 1e-14 && (got.2 / want.1 - 1.).abs() < 1e-14,
            "{got:?} against {want:?}"
        );
    };
    close(
        table_out(&[vec![1e-200, 2e-200], vec![1., 1.]]),
        (3.333_333_333_333_333_5e-201, 4.082_482_904_638_63e-101),
    );
    close(
        table_out(&[vec![1., 2.], vec![1e-300, 1e-300]]),
        (2.5e-301, 2.886_751_345_948_129e-151),
    );
    close(
        table_out(&[vec![1e300, 2e300], vec![1e-300, 1e-300]]),
        (2.5e-301, 2.886_751_345_948_128_7e-301),
    );
    close(
        counts_out(&[1e-200, 1., 2.], &[2e-200, 1., 2.]),
        (5e-201, 4.082_482_904_638_63e-101),
    );
}

/// A χ² far below the total, where the rounding of one large expected count
/// is as large as the statistic. Truth: exact fractions of the same inputs.
#[test]
fn chi2_small_next_to_the_total() {
    let close = |got: f64, want: f64| assert!((got / want - 1.).abs() < 1e-15, "{got} {want}");
    let o = [1.9185214514145628e32, 0.3956573734758422];
    let e = [1.669820098431334e32, 0.32615379604976624];
    close(counts_out(&o, &e).0, 0.001_168_627_268_766_782_6);
    let o = [1_000_000_001., 999_999_999., 1e9];
    close(counts_out(&o, &[1., 1., 1.]).0, 2e-9);
    let t = table_out(&[vec![3e28, 5.], vec![2e28, 1.]]);
    close(t.0, 1.361_111_111_111_111);
}

/// Adding a constant to every value (and to `mu0`) leaves t, p, the effect
/// sizes, the CI of a mean difference and F unchanged. The data are multiples
/// of 2⁻¹⁰ and the shift is 2³⁰, so the shifted values are exact; the group
/// sizes are not powers of two, so their means are rounded.
#[test]
fn mean_tests_ignore_a_common_shift() {
    let near = |what: &str, a: f64, b: f64| {
        assert!((a / b - 1.0).abs() <= 1e-14, "{what}: {a:e} vs {b:e}");
    };
    let grid = |v: &[i32], shift: f64| -> Vec<f64> {
        v.iter().map(|&i| f64::from(i) / 1024.0 + shift).collect()
    };
    let a = [103, 411, -205, 330, 87, 512, 240];
    let b = [-150, 98, -377, 20, 145, -61, 12, -290, 71];
    let c = [55, -120, 310, 7, 199, -43, 260, 91, 18, 133, -9];
    let at = |s: f64| {
        let (a, b, c) = (grid(&a, s), grid(&b, s), grid(&c, s));
        let one = OneSample::fit(&a).unwrap();
        let h1 = OneSampleH::Mean { mu0: s };
        let two = TwoSample::fit(&a, &b).unwrap();
        let k = Groups::fit(&[&a, &b, &c]).unwrap();
        let mut out = vec![];
        for r in [
            one.test(h1, TWO, AN).unwrap(),
            k.test(GroupsH::Omnibus, Sidedness::TwoSided, AN).unwrap(),
        ] {
            out.extend([r.statistic, r.p_value]);
        }
        out.push(one.effect_size(h1, EffectKind::CohenD).unwrap().value);
        for var in [VarAssumption::Equal, VarAssumption::Welch] {
            let h = TwoSampleH::Mean { var };
            let (r, ci) = (two.test(h, TWO, AN).unwrap(), two.ci(h, 0.95).unwrap());
            let d = two.effect_size(h, EffectKind::CohenD).unwrap();
            out.extend([r.statistic, r.p_value, ci.lower, ci.upper, d.value]);
        }
        out
    };
    for (i, (far, base)) in at(2f64.powi(30)).into_iter().zip(at(0.0)).enumerate() {
        near(&format!("value {i}"), far, base);
    }
}
