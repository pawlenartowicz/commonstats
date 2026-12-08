use commonstats::{
    Bivariate, BivariateH, CorMethod, Counts, CountsH, EffectKind, Groups, GroupsH, Method,
    OneSample, OneSampleH, Sidedness, Table, TableH, TestResult, TwoSample, TwoSampleH,
    VarAssumption,
};

const TWO: Sidedness = Sidedness::TwoSided;
const AN: Method = Method::Analytic;

/// The two-sided variance-ratio F-test of `a` against `b`.
fn f_test_var(a: &[f64], b: &[f64]) -> TestResult {
    TwoSample::fit(a, b)
        .unwrap()
        .test(TwoSampleH::VarRatio, TWO, AN)
        .unwrap()
}
use serde::Deserialize;

mod common;
use common::{Tol, assert_close};

fn read<T: serde::de::DeserializeOwned>(name: &str) -> T {
    let p = format!("{}/tests/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

// Fixtures now carry mpmath truth (see scripts/gen_oracle.py gen_htest). Spec §3
// Class-C ladder: statistic/df 1e-12, p-value 1e-10 — relative with an abs floor.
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

#[test]
fn ttests_match_scipy() {
    let f: TtestFixture = read("ttests");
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
                let h = TwoSampleH::MeanDiff { var };
                (fit.test(h, TWO, AN).unwrap(), fit.ci(h, 0.95).unwrap())
            }
            other => panic!("unknown row {other}"),
        };
        assert_close(&format!("{name}: t"), r.statistic, row.expected[0], STAT);
        assert_close(&format!("{name}: p"), r.p_value, row.expected[1], PVAL);
        assert_close(&format!("{name}: df"), r.df, row.expected[2], DF);
        assert_close(&format!("{name}: ci lower"), ci.lower, row.ci[0], CI);
        assert_close(&format!("{name}: ci upper"), ci.upper, row.ci[1], CI);
    }

    // Cohen's d (pooled SD) paired with Student's t.
    let d = TwoSample::fit(&f.a, &f.b)
        .unwrap()
        .effect_size(
            TwoSampleH::MeanDiff {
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
    let fx: AnovaFix = read("anova");
    let groups: Vec<&[f64]> = fx.groups.iter().map(|g| g.as_slice()).collect();
    let fit = Groups::fit(&groups).unwrap();
    let r = fit.test(GroupsH::Omnibus, Sidedness::Greater, AN).unwrap();
    assert_close("F", r.statistic, fx.f, STAT);
    assert_close("p", r.p_value, fx.p, PVAL);
    assert_eq!(r.df, fx.df1);
    assert_eq!(r.df2, Some(fx.df2));
    let e = fit
        .effect_size(GroupsH::Omnibus, EffectKind::Default)
        .unwrap();
    assert_eq!(e.kind, EffectKind::EtaSquared);
    assert_close("eta2", e.value, fx.eta2, STAT);
}
#[test]
fn chi2_matches_scipy() {
    let fx: Chi2Fix = read("chi2");
    let g = Counts::fit(&fx.gof_obs)
        .unwrap()
        .test(
            CountsH::Gof {
                expected: &fx.gof_exp,
            },
            Sidedness::Greater,
            AN,
        )
        .unwrap();
    assert_close("gof χ²", g.statistic, fx.gof_chi2, STAT);
    assert_close("gof p", g.p_value, fx.gof_p, PVAL);
    let table: Vec<&[f64]> = fx.table.iter().map(|r| r.as_slice()).collect();
    let fit = Table::fit(&table).unwrap();
    let i = fit
        .test(TableH::Independence, Sidedness::Greater, AN)
        .unwrap();
    assert_close("ind χ²", i.statistic, fx.ind_chi2, STAT);
    assert_close("ind p", i.p_value, fx.ind_p, PVAL);
    assert_close("ind df", i.df, fx.ind_df, DF);
    let v = fit
        .effect_size(TableH::Independence, EffectKind::Default)
        .unwrap();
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
    let fx: CorFix = read("cor");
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
    let fx: FtestFix = read("ftest");
    let r = f_test_var(&fx.a, &fx.b);
    assert_close("F", r.statistic, fx.f, STAT);
    assert_close("df1", r.df, fx.df1, DF);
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
