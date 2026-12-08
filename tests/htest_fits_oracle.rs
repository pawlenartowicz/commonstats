//! One-sided p-values, the exact binomial test and the effect sizes of the
//! `htest` fits against mpmath truth, cross-checked with R and scipy at
//! generation (`scripts/gen_oracle.py htest_fits`). Also the error contract of
//! the fits: sides, CIs and effect kinds a hypothesis does not have, and the
//! minimum sizes.
use commonstats::error::StatError;
use commonstats::{
    Bivariate, BivariateH, CorMethod, Counts, CountsH, EffectKind, Group, Groups, GroupsH, Method,
    OneSample, OneSampleH, Proportion, ProportionH, Sidedness, Table, TableH, TwoSample,
    TwoSampleH, VarAssumption,
};
use serde::Deserialize;

mod common;
use common::{Tol, assert_close};

const AN: Method = Method::Analytic;

fn read<T: serde::de::DeserializeOwned>(name: &str) -> T {
    let p = format!("{}/tests/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

fn side(s: &str) -> Sidedness {
    match s {
        "less" => Sidedness::Less,
        "greater" => Sidedness::Greater,
        "two_sided" => Sidedness::TwoSided,
        other => panic!("unknown side {other}"),
    }
}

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

#[test]
fn one_sided_p_matches_r() {
    // Relative only, so the far tails (to 1e-10) are held to the same digits as
    // the bulk; the t and F tails are accurate to a few ε.
    let tol = || Tol {
        rel: 1e-12,
        abs: 0.0,
    };
    let f: Cases<SideCase> = read("htest_sides");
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
                    .test(TwoSampleH::MeanDiff { var }, s, AN)
            }
            "var" => TwoSample::fit(&c.a, &c.b)
                .unwrap()
                .test(TwoSampleH::VarRatio, s, AN),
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
}

#[test]
fn binomial_test_matches_r() {
    // Relative only (an exact 0 or 1 must come out exact). n = 1e6 tails down
    // to 1e-86 come from the incomplete beta at shapes ≈ 1e6.
    let tol = || Tol {
        rel: 1e-12,
        abs: 0.0,
    };
    let f: Cases<BinomCase> = read("htest_binom");
    for c in &f.cases {
        let s = side(&c.side);
        let r = Proportion::fit(c.x, c.n)
            .unwrap()
            .test(ProportionH::Rate { p0: c.p0 }, s, AN)
            .unwrap();
        assert_eq!((r.statistic, r.df), (c.x as f64, c.n as f64));
        let label = format!("binom({}, {}, {}) {}", c.x, c.n, c.p0, c.side);
        assert_close(&label, r.p_value, c.expected, tol());
    }
    assert_eq!(f.cases.len(), 60);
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
    let f: Cases<EffectCase> = read("htest_effects");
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
        let mean_diff = TwoSampleH::MeanDiff {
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
                .effect_size(TwoSampleH::VarRatio, kind),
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
    let dom = |r: Result<(), StatError>| matches!(r, Err(StatError::DomainError(_)));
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
    for s in [Sidedness::Less, Sidedness::TwoSided] {
        assert!(dom(groups.test(GroupsH::Omnibus, s, AN).map(drop)), "{s:?}");
        assert!(dom(table.test(TableH::Independence, s, AN).map(drop)));
        assert!(dom(counts.test(gof, s, AN).map(drop)));
    }
    assert!(dom(groups.ci(GroupsH::Omnibus, 0.95).map(drop)));
    assert!(dom(table.ci(TableH::Independence, 0.95).map(drop)));
    assert!(dom(counts.ci(gof, 0.95).map(drop)));
    assert!(dom(two.ci(TwoSampleH::VarRatio, 0.95).map(drop)));
    assert!(dom(one.effect_size(mu, EffectKind::EtaSquared).map(drop)));
    assert!(dom(one
        .effect_size(mu, EffectKind::GlassDelta { control: Group::A })
        .map(drop)));
    assert!(dom(two
        .effect_size(TwoSampleH::VarRatio, EffectKind::CohenD)
        .map(drop)));
    assert!(dom(groups
        .effect_size(GroupsH::Omnibus, EffectKind::CramersV)
        .map(drop)));
    assert!(dom(table
        .effect_size(TableH::Independence, EffectKind::CohenW)
        .map(drop)));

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
                Sidedness::Greater,
                AN
            )
            .map(drop),
        Err(StatError::MismatchedLengths { a: 3, b: 2 })
    );
    // A NaN pair is dropped before the count: 3 pairs fit but have no CI.
    let three = Bivariate::fit(
        &[1., 2., 4., f64::NAN],
        &[2., 1., 5., 0.],
        CorMethod::Pearson,
    );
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
        prop.test(ProportionH::Rate { p0: 1.5 }, Sidedness::Less, AN)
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
    let r = f.test(h, Sidedness::Greater, Method::Analytic)?;
    assert!((r.statistic - 20.0).abs() < 1e-12, "χ² {}", r.statistic);
    let w = f.effect_size(h, EffectKind::CohenW)?;
    assert!((w.value - 0.2f64.sqrt()).abs() < 1e-15);
    Ok(())
}
