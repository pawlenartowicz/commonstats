//! The Anderson–Darling tests, against a known distribution and of normality:
//! A² against mpmath truth, cross-checked with scipy at generation
//! (`scripts/gen_oracle.py htest_ad`), the p-values against the reference values
//! behind the stored tables (`scripts/gen_ad_table.py --values`,
//! `tests/fixtures/ad_normal_values.csv`), and the error contract. The
//! two-sample test: A² and p of small samples against every split in exact
//! fractions, large samples against random relabelling.
use commonstats::dist::{Bound, ContinuousCdf, Distribution};
use commonstats::error::StatError;
use commonstats::htest::null;
use commonstats::{
    EffectKind, Method, OneSample, OneSampleH, Sidedness, TestResult, TwoSample, TwoSampleH,
};
use std::collections::BTreeMap;

mod common;
use common::{Tol, assert_close};

#[cfg(feature = "dist")]
use commonstats::dist::{Exponential, Normal, Uniform};

const AN: Method = Method::Analytic;

fn known(x: &[f64], dist: &dyn ContinuousCdf) -> TestResult {
    let h = OneSampleH::AndersonDarling { dist };
    let f = OneSample::fit(x).unwrap();
    f.test(h, Sidedness::TwoSided, AN).unwrap()
}

fn normality(x: &[f64]) -> TestResult {
    let f = OneSample::fit(x).unwrap();
    f.test(OneSampleH::Normality, Sidedness::TwoSided, AN)
        .unwrap()
}

fn two(a: &[f64], b: &[f64]) -> TestResult {
    let f = TwoSample::fit(a, b).unwrap();
    f.test(TwoSampleH::AndersonDarling, Sidedness::TwoSided, AN)
        .unwrap()
}

fn tol(rel: f64) -> Tol {
    Tol { rel, abs: 0.0 }
}

#[derive(serde::Deserialize)]
struct Fixture {
    #[cfg(feature = "dist")]
    known: Vec<KnownRow>,
    normality: Vec<NormalityRow>,
    two: Vec<TwoRow>,
    two_large: Vec<LargeRow>,
}

#[derive(serde::Deserialize)]
struct TwoRow {
    a: Vec<f64>,
    b: Vec<f64>,
    a2: f64,
    p: f64,
}

/// Tie groups as runs of (how many groups, their size), the counts of the first
/// sample in them, and p with its standard error: 0 where it is exact.
#[derive(serde::Deserialize)]
struct LargeRow {
    name: String,
    runs: Vec<(usize, usize)>,
    in_a: Vec<usize>,
    p: f64,
    se: f64,
}

#[derive(serde::Deserialize)]
struct NormalityRow {
    n: usize,
    x: Vec<f64>,
    a2: f64,
}

/// The sample `x`, or `quantile((i − ½)/n) + shift` for i = 1 to n.
#[cfg(feature = "dist")]
#[derive(serde::Deserialize)]
struct KnownRow {
    dist: String,
    n: usize,
    x: Option<Vec<f64>>,
    shift: Option<f64>,
    a2: f64,
}

#[cfg(feature = "dist")]
#[test]
fn known_statistic() {
    let (norm, unif, expo) = (
        Normal::new(0.0, 1.0).unwrap(),
        Uniform::new(0.0, 1.0).unwrap(),
        Exponential::new(1.0).unwrap(),
    );
    let (mut worst, mut bad) = ((0.0, String::new()), Vec::new());
    for r in common::load::<Fixture>("htest_ad").known {
        let d: &dyn ContinuousCdf = match r.dist.as_str() {
            "normal" => &norm,
            "uniform" => &unif,
            "exponential" => &expo,
            other => panic!("unknown distribution {other}"),
        };
        let x = r.x.unwrap_or_else(|| {
            let at = |i: usize| d.quantile((i as f64 - 0.5) / r.n as f64).unwrap();
            (1..=r.n).map(|i| at(i) + r.shift.unwrap()).collect()
        });
        let t = known(&x, d);
        assert!(t.df.is_none() && t.p_value > 0.0 && t.p_value <= 1.0);
        let err = common::rel_err(t.statistic, r.a2);
        let label = format!("{} n = {}, A² = {}: {err:.1e}", r.dist, r.n, r.a2);
        if err.is_nan() || err > 1e-14 {
            bad.push(label.clone());
        }
        if err > worst.0 {
            worst = (err, label);
        }
    }
    println!("worst: {}", worst.1);
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// The region of the p-value, as the docs of `OneSample::test` name them.
fn region(n: usize, a: f64) -> &'static str {
    match n {
        0 => "limit law",
        1..=8 if a < 20.0 => "n = 2 to 8, A² < 20",
        9..=27 if a < 20.0 => "n = 9 to 27, A² < 20",
        _ if a < 20.0 => "n >= 28, A² < 20",
        1..8 => "n = 2 to 7, A² >= 20",
        _ if a / n as f64 <= 2.5 => "n >= 8, 20 <= A² <= 2.5 n",
        _ => "n >= 8, A² >= 20, A² > 2.5 n",
    }
}

#[test]
fn known_p_values() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/ad_values.csv");
    let text = std::fs::read_to_string(path).unwrap();
    let mut worst: BTreeMap<&str, (usize, f64, usize, f64)> = BTreeMap::new();
    let mut bad = Vec::new();
    for line in text.lines().skip(1) {
        let v: Vec<&str> = line.split(',').collect();
        let [_, role, n, a, p] = v[..] else {
            panic!("bad row {line}")
        };
        let (n, a, p): (usize, f64, f64) =
            (n.parse().unwrap(), a.parse().unwrap(), p.parse().unwrap());
        if role != "check" || p < f64::MIN_POSITIVE {
            continue;
        }
        // n = 0 is the limit law.
        let got = if n == 0 {
            null::ad_limit_sf(a)
        } else {
            null::ad_sf(n, a)
        };
        let err = common::rel_err(got, p);
        let w = worst.entry(region(n, a)).or_insert((0, 0.0, n, a));
        w.0 += 1;
        if err > w.1 {
            (w.1, w.2, w.3) = (err, n, a);
        }
        if err.is_nan() || err > 1e-12 {
            bad.push(format!("n = {n}, A² = {a}: {got:e} for {p:e}"));
        }
    }
    for (region, (rows, err, n, a)) in &worst {
        println!("{region:<30} {rows:>5} rows, worst {err:.1e} at n = {n}, A² = {a}");
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    let rows: usize = worst.values().map(|w| w.0).sum();
    assert!(rows > 10_000, "{rows} rows");
}

#[test]
fn known_n1_is_the_closed_form() {
    // One value at u = 0.3: p = P(U ≤ 0.3 or U ≥ 0.7).
    let p = null::ad_sf(1, 0.560_647_748_264_668_3);
    assert!((p - 0.6).abs() < 1e-15, "{p}");
}

#[test]
fn known_p_never_rises() {
    for n in (1..=40).chain([57, 100, 1_000, 100_000]) {
        let (mut a, mut before) = (0.01, 1.0);
        while a < 720.0 {
            let p = null::ad_sf(n, a);
            assert!(
                (0.0..=1.0).contains(&p) && p <= before * (1.0 + 1e-12),
                "n = {n}, a = {a}: {p:e} after {before:e}"
            );
            (a, before) = (a * 1.002, p);
        }
    }
}

#[test]
fn known_large_n() {
    // The next term after the limit, taken from n = 700, at n = 1e5.
    for a in [0.5, 1.0, 2.5, 8.0] {
        let (lim, p700) = (null::ad_sf(usize::MAX, a), null::ad_sf(700, a));
        let want = lim + (p700 - lim) * 700.0 / 1e5;
        assert!(
            (null::ad_sf(100_000, a) / want - 1.0).abs() < 1e-7,
            "a = {a}"
        );
    }
}

#[cfg(feature = "dist")]
#[test]
fn known_edges() {
    let (norm, unif) = (
        Normal::new(0.0, 1.0).unwrap(),
        Uniform::new(0.0, 1.0).unwrap(),
    );
    // Φ(−40) is below f64.
    let r = known(&[-40.0, 0.125, 0.5], &norm);
    assert!((r.statistic / 267.605_934_495_595_7 - 1.0).abs() < 1e-14);
    assert!(r.p_value > 0.0 && r.p_value < 1e-110 && r.df.is_none());
    for x in [[0.2, 1.5], [0.2, 0.0], [0.2, f64::INFINITY]] {
        let r = known(&x, &unif);
        assert_eq!((r.statistic, r.p_value), (f64::INFINITY, 0.0));
    }
    for x in [[0.2, f64::NEG_INFINITY], [0.2, f64::INFINITY]] {
        let r = known(&x, &norm);
        assert_eq!((r.statistic, r.p_value), (f64::INFINITY, 0.0));
    }
    let r = known(&[0.2, f64::NAN], &unif);
    assert!(r.statistic.is_nan() && r.p_value.is_nan());
    // Equal values are ordinary data: A² = −4 + 8·ln 2, p from
    // `scripts/ad_reference.cpp`, mode B.
    let r = known(&[0.5; 4], &unif);
    let a = 1.545_177_444_479_562_5;
    assert!((r.statistic / a - 1.0).abs() < 1e-14, "{r:?}");
    assert!(
        (r.p_value / 0.167_173_029_131_649_83 - 1.0).abs() < 1e-12,
        "{r:?}"
    );
    // A paired fit is that of its differences.
    let pairs = OneSample::fit_paired(&[1.0, 0.5, 3.0], &[1.5, 0.25, 1.0]).unwrap();
    let h = OneSampleH::AndersonDarling { dist: &norm };
    assert_eq!(
        pairs.test(h, Sidedness::TwoSided, AN).unwrap(),
        known(&[-0.5, 0.25, 2.0], &norm)
    );
}

/// A distribution whose functions all give NaN.
struct NoCdf;

impl Distribution for NoCdf {
    fn support_min(&self) -> Bound {
        Bound::Finite(0.0)
    }
    fn support_max(&self) -> Bound {
        Bound::Finite(1.0)
    }
}
impl ContinuousCdf for NoCdf {
    fn cdf(&self, _: f64) -> f64 {
        f64::NAN
    }
    fn sf(&self, _: f64) -> f64 {
        f64::NAN
    }
    fn ln_cdf(&self, _: f64) -> f64 {
        f64::NAN
    }
    fn ln_sf(&self, _: f64) -> f64 {
        f64::NAN
    }
    fn quantile(&self, p: f64) -> Result<f64, StatError> {
        Err(StatError::ProbabilityOutOfRange(p))
    }
    fn isf(&self, q: f64) -> Result<f64, StatError> {
        Err(StatError::ProbabilityOutOfRange(q))
    }
}

#[test]
fn unsupported() {
    let ad = OneSampleH::AndersonDarling { dist: &NoCdf };
    let perm = Method::Permutation {
        n_perm: 99,
        seed: 1,
    };
    let normality = OneSampleH::Normality;
    let (x, nan) = ([0.2, 0.7], [0.2, f64::NAN]);
    for (h, x) in [(ad, x), (ad, nan), (normality, x), (normality, nan)] {
        let f = OneSample::fit(&x).unwrap();
        for (side, method) in [
            (Sidedness::Less, AN),
            (Sidedness::Greater, AN),
            (Sidedness::TwoSided, perm),
        ] {
            let r = f.test(h, side, method);
            assert!(matches!(r, Err(StatError::Unsupported(_))), "{r:?}");
        }
        assert!(matches!(f.ci(h, 0.95), Err(StatError::Unsupported(_))));
        for kind in [EffectKind::Default, EffectKind::CohenD] {
            let r = f.effect_size(h, kind);
            assert!(matches!(r, Err(StatError::Unsupported(_))), "{r:?}");
        }
    }
    let r = known(&[0.2, 0.7], &NoCdf);
    assert!(r.statistic.is_nan() && r.p_value.is_nan());
    assert_eq!(format!("{ad:?}"), "AndersonDarling { dist: .. }");
    assert_eq!(format!("{normality:?}"), "Normality");
}

#[test]
fn normality_statistic() {
    let mut worst = (0.0, 0);
    for r in common::load::<Fixture>("htest_ad").normality {
        let t = normality(&r.x);
        let err = common::rel_err(t.statistic, r.a2);
        assert!(err <= 1e-13, "n = {}, A² = {}: {err:.1e}", r.n, r.a2);
        assert!(t.df.is_none() && (0.0..=1.0).contains(&t.p_value), "{t:?}");
        if err > worst.0 {
            worst = (err, r.n);
        }
    }
    println!("worst: {:.1e} at n = {}", worst.0, worst.1);
}

#[test]
fn normality_p_values() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/ad_normal_values.csv"
    );
    let text = std::fs::read_to_string(path).unwrap();
    // Lower end of p, and the error allowed beyond that of the value.
    let bands = [
        (0.01, 1e-4),
        (1e-3, 3.2e-4),
        (1e-5, 1.6e-3),
        (1e-8, 2.5e-2),
        (0.0, 2.5e-2),
    ];
    let mut worst = [[(0, 0.0f64); 5]; 2];
    let mut bad = Vec::new();
    for line in text.lines().skip(1) {
        let v: Vec<&str> = line.split(',').collect();
        let [role, n, a, p, err] = v[..] else {
            panic!("bad row {line}")
        };
        if role == "fit" {
            continue;
        }
        // `inf` is the limit law.
        let n = n.parse().unwrap_or(usize::MAX);
        let [a, p, err]: [f64; 3] = [a, p, err].map(|v| v.parse().unwrap());
        let off = (null::ad_normal_sf(n, a) / p - 1.0).abs();
        let band = bands.iter().position(|b| p >= b.0).unwrap();
        let w = &mut worst[usize::from(n >= 10)][band];
        *w = (w.0 + 1, w.1.max(off));
        if off.is_nan() || off > err / p + bands[band].1 {
            bad.push(format!("{line}: {off:.1e}"));
        }
    }
    for (group, w) in ["n = 3 to 9", "n >= 10"].iter().zip(&worst) {
        for (&(from, _), (rows, off)) in bands.iter().zip(w) {
            println!("{group}, p from {from:e}: {rows} rows, worst {off:.1e}");
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    let rows: usize = worst.iter().flatten().map(|w| w.0).sum();
    assert!(rows > 2_500, "{rows} rows");
}

#[test]
fn normality_p_never_rises() {
    for n in (3..=30).chain([100, 1000, 1_000_000, usize::MAX]) {
        let mut low = 1.0;
        for k in 0..=11_980 {
            let a = 0.02 + f64::from(k) * 1e-3;
            let p = null::ad_normal_sf(n, a);
            // The series for n ≥ 10 rise by up to 4.8e-5 near p = 1.
            let most = if p > 0.999 {
                low + 6e-5
            } else {
                low * (1.0 + 1e-6)
            };
            assert!(
                (0.0..=1.0).contains(&p) && p <= most,
                "n = {n}, a = {a}: {p:e} after {low:e}"
            );
            low = p.min(low);
        }
    }
    assert!(null::ad_normal_sf(20, f64::NAN).is_nan());
    for n in 0..3 {
        assert!(null::ad_normal_sf(n, 0.5).is_nan(), "n = {n}");
    }
}

#[test]
fn normality_values() {
    for (x, a, p) in [
        (
            &[5.1, 4.9, 6.2, 5.5, 5.8, 6.0, 4.7, 5.3][..],
            0.159_591_098_415_268_56,
            0.955_492_9,
        ),
        (
            &[1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 9.0, 20.0],
            0.915_904_739_488_206_8,
            0.009_302_901,
        ),
    ] {
        let r = normality(x);
        assert!(
            (r.statistic / a - 1.0).abs() < 1e-13 && (r.p_value / p - 1.0).abs() < 1e-6,
            "{r:?}"
        );
    }
}

#[test]
fn normality_edges() {
    let x = [1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 9.0, 20.0];
    let want = normality(&x);
    // Far from zero, and at the ends of f64: the same shape.
    for (shift, k) in [
        (2f64.powi(40), 1.0),
        (0.0, 2f64.powi(-700)),
        (0.0, 2f64.powi(900)),
    ] {
        let r = normality(&x.map(|v| v * k + shift));
        assert!(
            (r.statistic / want.statistic - 1.0).abs() < 1e-12,
            "{shift} {k:e}"
        );
    }
    let pairs = OneSample::fit_paired(&x, &[0.0; 8]).unwrap();
    assert_eq!(
        pairs
            .test(OneSampleH::Normality, Sidedness::TwoSided, AN)
            .unwrap(),
        want
    );
    // The largest differences are beyond f64.
    let k = 2f64.powi(1019);
    let pairs = OneSample::fit_paired(&x.map(|v| v * k), &x.map(|v| -v * k)).unwrap();
    assert_eq!(
        pairs
            .test(OneSampleH::Normality, Sidedness::TwoSided, AN)
            .unwrap(),
        want
    );
    for bad in [
        [3.0; 5],
        [1.0, 2.0, 3.0, 4.0, f64::NAN],
        [1.0, 2.0, 3.0, 4.0, f64::INFINITY],
    ] {
        let r = normality(&bad);
        assert!(r.statistic.is_nan() && r.p_value.is_nan(), "{bad:?}");
    }
    let few = OneSample::fit(&[1.0, 2.0]).unwrap();
    let r = few.test(OneSampleH::Normality, Sidedness::TwoSided, AN);
    assert!(matches!(
        r,
        Err(StatError::TooFewObservations { needed: 3, got: 2 })
    ));
}

#[test]
fn two_exact() {
    let rows = common::load::<Fixture>("htest_ad").two;
    let (mut stat, mut p) = (0.0f64, 0.0f64);
    for r in &rows {
        for (a, b) in [(&r.a, &r.b), (&r.b, &r.a)] {
            let t = two(a, b);
            let label = format!("{a:?} against {b:?}");
            assert_close(&label, t.statistic, r.a2, tol(1e-14));
            assert_close(&label, t.p_value, r.p, tol(1e-13));
            assert!(t.df.is_none() && t.side == Sidedness::TwoSided, "{t:?}");
            stat = stat.max(common::rel_err(t.statistic, r.a2));
            p = p.max(common::rel_err(t.p_value, r.p));
        }
    }
    println!("{} rows, worst A² {stat:.1e}, p {p:.1e}", rows.len());
}

#[test]
fn two_values() {
    let (a, b) = ([5.1, 4.9, 6.2, 5.5, 5.8], [6.1, 5.9, 7.0, 6.5, 6.8]);
    let r = two(&a, &b);
    assert_close("A2", r.statistic, 4367.0 / 1575.0, tol(1e-15));
    assert_close("p", r.p_value, 2.0 / 63.0, tol(1e-14));
    let r = two(&[1.0, 2.0, 2.0, 3.0, 5.0], &[2.0, 3.0, 4.0, 4.0, 5.0, 5.0]);
    assert_close("A2, ties", r.statistic, 337.0 / 280.0, tol(1e-15));
    assert_close("p, ties", r.p_value, 7.0 / 33.0, tol(1e-14));
}

#[test]
fn two_separated_or_one_value() {
    let up = |n: usize, from: f64| (0..n).map(|i| from + i as f64).collect::<Vec<f64>>();
    // Two of the C(24, 12) splits leave the samples apart.
    let r = two(&up(12, 0.0), &up(12, 100.0));
    assert_close("12 v 12", r.p_value, 2.0 / 2_704_156.0, tol(1e-12));
    // Two of C(120, 60), far below the smallest probabilities kept at large sizes.
    let r = two(&up(60, 0.0), &up(60, 100.0));
    let least = 2.0 / 9.661_490_884_036_3e34;
    assert!((least * (1.0 - 1e-12)..1e-33).contains(&r.p_value), "{r:?}");
    for n in [1_000, 100_000] {
        let r = two(&[-1.0], &up(n, 0.0));
        assert_close("1 v n", r.p_value, 2.0 / (n as f64 + 1.0), tol(1e-12));
        assert_eq!(r.p_value, two(&up(n, 0.0), &[-1.0]).p_value);
    }
}

#[test]
fn two_edges() {
    let r = two(&[3.0; 4], &[3.0; 5]);
    assert_eq!((r.statistic, r.p_value), (0.0, 1.0));
    // ±∞ is the largest or smallest value.
    let inf = two(&[1.0, 2.0, f64::INFINITY], &[0.0, 4.0]);
    assert_eq!(inf, two(&[1.0, 2.0, 1e300], &[0.0, 4.0]));
    let r = two(&[1.0, f64::NAN], &[0.0, 4.0]);
    assert!(r.statistic.is_nan() && r.p_value.is_nan());
}

// One shape or two for each way p is computed, against 10⁶ random splits
// or more.
#[test]
fn two_large_against_simulation() {
    let mut bad = Vec::new();
    for r in common::load::<Fixture>("htest_ad").two_large {
        let sizes = r.runs.iter().flat_map(|&(k, size)| vec![size; k]);
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for (i, (size, &in_a)) in sizes.zip(&r.in_a).enumerate() {
            a.resize(a.len() + in_a, i as f64);
            b.resize(b.len() + size - in_a, i as f64);
        }
        let p = two(&a, &b).p_value;
        let off = 100.0 * (p / r.p - 1.0);
        let label = format!("{}: {p:e} for {:e}, {off:+.1}%", r.name, r.p);
        println!("{label}, s.e. {:.1}%", 100.0 * r.se / r.p);
        let exact = if r.se == 0.0 { 1e-13 } else { 0.02 };
        if (p - r.p).abs() > 4.0 * r.se + exact * r.p {
            bad.push(label);
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

// Mostly equal values, with few of the smaller sample expected outside them, or
// above them only: the p against 20 000 relabellings, and the samples swapped.
#[test]
fn two_mostly_equal_values() {
    // Zeros, with `below` and `above` distinct values around them. Of ten in a
    // row above, `share` are in the first sample, and every second one below.
    let build = |m: usize, n: usize, below: usize, above: usize, share: usize| {
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for i in 0..below {
            let sample = if i % 2 == 0 { &mut a } else { &mut b };
            sample.push(-1.0 - i as f64);
        }
        for i in 0..above {
            let sample = if i % 10 < share { &mut a } else { &mut b };
            sample.push(1.0 + i as f64);
        }
        a.resize(m, 0.0);
        b.resize(n, 0.0);
        (a, b)
    };
    let h = TwoSampleH::AndersonDarling;
    for (name, (a, b)) in [
        ("24 of 600 above", build(300, 300, 0, 24, 7)),
        ("24 of 600 below", {
            let (a, b) = build(300, 300, 0, 24, 7);
            let down = |v: Vec<f64>| v.iter().map(|x| -x).collect::<Vec<f64>>();
            (down(a), down(b))
        }),
        ("12 below, 12 above", build(300, 300, 12, 12, 9)),
        ("300 of 10 100 above", {
            let (mut a, mut b) = build(100, 10_000, 0, 300, 0);
            for i in 0..7 {
                a[i] = b[40 * i + 20];
                b[40 * i + 20] = 0.0;
            }
            (a, b)
        }),
        ("300 below, 10 above", build(500, 500, 300, 10, 9)),
    ] {
        let f = TwoSample::fit(&a, &b).unwrap();
        let r = f.test(h, Sidedness::TwoSided, AN).unwrap();
        assert_eq!(r, two(&b, &a), "{name}");
        let perm = Method::Permutation {
            n_perm: 20_000,
            seed: 2,
        };
        let (p, q) = (
            r.p_value,
            f.test(h, Sidedness::TwoSided, perm).unwrap().p_value,
        );
        let se = (q * (1.0 - q) / 20_000.0).sqrt();
        println!("{name}: {p} against {q}, s.e. {se:.1e}");
        assert!(
            (0.002..0.2).contains(&q) && (p - q).abs() < 4.0 * se + 0.02 * q,
            "{name}: {p} against {q}"
        );
    }
}

#[test]
fn two_unsupported() {
    let h = TwoSampleH::AndersonDarling;
    let perm = Method::Permutation {
        n_perm: 99,
        seed: 1,
    };
    // Refused before the data are looked at.
    for b in [[1.0, 2.0], [1.0, f64::NAN]] {
        let f = TwoSample::fit(&[0.5, 3.0, 4.0], &b).unwrap();
        for side in [Sidedness::Less, Sidedness::Greater] {
            for method in [AN, perm] {
                let r = f.test(h, side, method);
                assert!(matches!(r, Err(StatError::Unsupported(_))), "{r:?}");
            }
        }
        assert!(matches!(f.ci(h, 0.95), Err(StatError::Unsupported(_))));
        for kind in [EffectKind::Default, EffectKind::CohenD] {
            let r = f.effect_size(h, kind);
            assert!(matches!(r, Err(StatError::Unsupported(_))), "{r:?}");
        }
        let r = f.test(h, Sidedness::TwoSided, perm).unwrap();
        assert_eq!(r.p_value.is_nan(), b[1].is_nan());
    }
}

// One sample far larger than the other, one group of nearly all values, and the
// samples swapped: a finite p at a bounded cost.
#[test]
fn two_lopsided() {
    let up = |n: usize| (0..n).map(|i| i as f64).collect::<Vec<f64>>();
    let rare = |n: usize, outside: usize| {
        (0..n)
            .map(|i| if i < outside { 1.0 + i as f64 } else { 0.0 })
            .collect::<Vec<f64>>()
    };
    for (name, a, b) in [
        ("2 v 1e6", vec![3e5, 7.5e5], up(1_000_000)),
        ("19 v 1e6", vec![-1.0; 19], up(1_000_000)),
        (
            "19 v 1e6, 4000 outside",
            rare(19, 1),
            rare(1_000_000, 4_000),
        ),
        (
            "1e5 v 1e5, two levels",
            rare(100_000, 1),
            vec![0.0; 100_000],
        ),
        ("5e5 v 5e5, apart", vec![-1.0; 500_000], up(500_000)),
    ] {
        let r = two(&a, &b);
        println!("{name}: A² = {}, p = {:e}", r.statistic, r.p_value);
        assert!(
            r.statistic >= 0.0 && (0.0..=1.0).contains(&r.p_value),
            "{name}: {r:?}"
        );
        assert_eq!(r, two(&b, &a), "{name}");
    }
}

// Six of 19 values outside one large tie group, where 2.1 are expected, among
// so many distinct ones that the smaller tie groups are joined.
#[test]
fn two_few_outside_a_large_group() {
    let mut a = vec![0.0; 19];
    a[13..].copy_from_slice(&[150.5, 420.5, 800.5, 1100.5, 1500.5, 1900.5]);
    let b: Vec<f64> = (0..20_000)
        .map(|i| if i < 2_200 { 1.0 + i as f64 } else { 0.0 })
        .collect();
    for (sign, name) in [(1.0, "above"), (-1.0, "below")] {
        let turn = |x: &[f64]| x.iter().map(|v| sign * v).collect::<Vec<f64>>();
        let f = TwoSample::fit(&turn(&a), &turn(&b)).unwrap();
        let h = TwoSampleH::AndersonDarling;
        let p = f.test(h, Sidedness::TwoSided, AN).unwrap().p_value;
        let perm = Method::Permutation {
            n_perm: 4_000,
            seed: 3,
        };
        let q = f.test(h, Sidedness::TwoSided, perm).unwrap().p_value;
        let se = (q * (1.0 - q) / 4_000.0).sqrt();
        println!("{name}: {p} against {q}, s.e. {se:.1e}");
        assert!(
            (p - q).abs() < 4.0 * se + 0.05 * q,
            "{name}: {p} against {q}"
        );
    }
}
