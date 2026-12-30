//! `loc_scale` and `LocScale`.
use commonstats::dist::*;
use commonstats::rng::CommonStatsRng;
use commonstats::{KsExact, Method, OneSample, OneSampleH, Sidedness, StatError};

const INF: f64 = f64::INFINITY;

/// loc 0 and scale 1 give the bits of `d` (a zero may change its sign), and a rescaled draw is `loc + scale·` the draw of `d`.
fn same_as_wrapped<D: ContinuousDensity + ContinuousCdf + Copy>(d: D) {
    let w = d.loc_scale(0.0, 1.0).unwrap();
    let same = |a: f64, b: f64| a == b || (a.is_nan() && b.is_nan());
    for x in [
        -INF,
        -1e300,
        -7.5,
        -1.0,
        -0.3,
        -0.0,
        0.0,
        1e-300,
        1e-5,
        0.1,
        0.5,
        0.97,
        1.0,
        1.7,
        3.3,
        12.0,
        250.0,
        1e300,
        INF,
        f64::NAN,
    ] {
        for (i, (a, b)) in [
            (w.cdf(x), d.cdf(x)),
            (w.sf(x), d.sf(x)),
            (w.ln_cdf(x), d.ln_cdf(x)),
            (w.ln_sf(x), d.ln_sf(x)),
            (w.log_density(x), d.log_density(x)),
            (w.density(x), d.density(x)),
        ]
        .into_iter()
        .enumerate()
        {
            let subnormal = i == 5 && b > 0.0 && b < f64::MIN_POSITIVE;
            assert!(same(a, b) || subnormal, "{i} {x}: {a:e} {b:e}");
        }
    }
    for p in [0.0, 1e-300, 1e-9, 0.2, 0.5, 0.9, 1.0] {
        assert!(w.quantile(p).unwrap() == d.quantile(p).unwrap());
        assert!(w.isf(p).unwrap() == d.isf(p).unwrap());
    }
    assert_eq!(
        (w.support_min(), w.support_max()),
        (d.support_min(), d.support_max())
    );
    assert_eq!(w.mean(), d.mean());
    assert_eq!(w.sd(), d.sd());
    assert_eq!(
        (w.skewness(), w.kurtosis_excess()),
        (d.skewness(), d.kurtosis_excess())
    );
    assert_eq!(w.entropy(), d.entropy());
    match (w.variance(), d.variance()) {
        (Some(a), Some(b)) => assert!(a == b || (a / b - 1.0).abs() <= 1e-15, "{a:e} {b:e}"),
        (a, b) => assert_eq!(a, b),
    }
}
fn draws_move<D: ContinuousDensity + Sampler + Copy>(d: D) {
    let (loc, scale) = (10.0, 3.0);
    let w = d.loc_scale(loc, scale).unwrap();
    let (mut a, mut b) = (CommonStatsRng::new(5, 0), CommonStatsRng::new(5, 0));
    for _ in 0..100 {
        assert_eq!(w.sample(&mut a), loc + scale * d.sample(&mut b));
        assert_eq!(
            w.sample_inverse_cdf(&mut a),
            loc + scale * d.sample_inverse_cdf(&mut b)
        );
    }
}

fn same_values_and_draws<D: ContinuousDensity + Sampler + Copy>(d: D) {
    same_as_wrapped(d);
    draws_move(d);
}

#[test]
fn every_type_keeps_its_values_and_draws() {
    same_values_and_draws(Normal::new(0.5, 2.0).unwrap());
    same_values_and_draws(Cauchy::new(0.5, 2.0).unwrap());
    same_values_and_draws(Uniform::new(-1.0, 2.0).unwrap());
    same_values_and_draws(StudentT::new(2.5).unwrap());
    same_values_and_draws(ChiSquared::new(5.0).unwrap());
    same_values_and_draws(FisherF::new(5.0, 10.0).unwrap());
    same_values_and_draws(Exponential::new(2.0).unwrap());
    same_values_and_draws(Weibull::new(1.5, 2.0).unwrap());
    same_values_and_draws(LogNormal::new(0.0, 1.0).unwrap());
    same_values_and_draws(Gamma::new(3.5, 2.0).unwrap());
    same_values_and_draws(Beta::new(2.0, 3.0).unwrap());
    same_values_and_draws(InverseGaussian::new(1.5, 2.0).unwrap());
    same_as_wrapped(StudentizedRange::new(3.0, 10.0).unwrap());
}
fn close<A: ContinuousDensity + ContinuousCdf, B: ContinuousDensity + ContinuousCdf>(
    a: &A,
    b: &B,
    xs: &[f64],
    tol: impl Fn(f64) -> f64,
) {
    let ck = |g: f64, w: f64, t: f64, m: &str, x: f64| {
        let e = if g == w { 0.0 } else { ((g - w) / w).abs() };
        assert!(e <= t, "{m}({x}): {g:e} {w:e} {e:e}");
    };
    for &x in xs {
        let t = tol(x);
        ck(a.cdf(x), b.cdf(x), t, "cdf", x);
        ck(a.sf(x), b.sf(x), t, "sf", x);
        ck(a.ln_cdf(x), b.ln_cdf(x), t, "ln_cdf", x);
        ck(a.ln_sf(x), b.ln_sf(x), t, "ln_sf", x);
        ck(a.density(x), b.density(x), t, "density", x);
        let (g, w) = (a.log_density(x), b.log_density(x));
        assert!(
            g == w || (g - w).abs() <= t.max(4e-15),
            "log_density({x}): {g} {w}"
        );
    }
    for p in [0.0, 1e-20, 0.01, 0.3, 0.5, 0.8, 1.0] {
        for (g, w) in [(a.quantile(p), b.quantile(p)), (a.isf(p), b.isf(p))] {
            let (g, w) = (g.unwrap(), w.unwrap());
            assert!(
                g == w || (g - w).abs() <= 1e-14 * w.abs().max(1.0),
                "{p} {g} {w}"
            );
        }
    }
    for (g, w) in [
        (a.mean(), b.mean()),
        (a.sd(), b.sd()),
        (a.variance(), b.variance()),
        (a.entropy(), b.entropy()),
        (a.skewness(), b.skewness()),
        (a.kurtosis_excess(), b.kurtosis_excess()),
    ] {
        match (g, w) {
            (Some(g), Some(w)) => assert!((g - w).abs() <= 1e-14 * w.abs(), "{g} {w}"),
            (g, w) => assert_eq!(g, w),
        }
    }
}
#[test]
fn matches_the_types_with_their_own_location_and_scale() {
    for (m, s) in [(0.0, 3.0), (10.0, 0.7), (-1234.5, 1e-3), (1e-3, 1e6)] {
        let xs: Vec<f64> = (-24..=24).map(|i| m + s * i as f64 * 0.37).collect();
        let t = |x: f64| 8.0 * f64::EPSILON * (1.0 + ((x - m) / s).powi(2));
        close(
            &Normal::new(0.0, 1.0).unwrap().loc_scale(m, s).unwrap(),
            &Normal::new(m, s).unwrap(),
            &xs,
            t,
        );
        close(
            &Cauchy::new(0.0, 1.0).unwrap().loc_scale(m, s).unwrap(),
            &Cauchy::new(m, s).unwrap(),
            &xs,
            |_| 1e-14,
        );
    }
    for (a, w) in [(0.0, 3.0), (2.0, 0.5), (-8.0, 1024.0)] {
        let xs: Vec<f64> = (-2..=66).map(|i| a + w * i as f64 / 64.0).collect();
        close(
            &Uniform::new(0.0, 1.0).unwrap().loc_scale(a, w).unwrap(),
            &Uniform::new(a, a + w).unwrap(),
            &xs,
            |_| 1e-14,
        );
    }
}

fn ends<D: ContinuousDensity + Sampler + Copy>(d: D, positive: bool) {
    let mut r = CommonStatsRng::new(11, 0);
    for i in 0..10_000 {
        let loc = 1e3 * (2.0 * r.uniform() - 1.0);
        let scale = 10f64.powf(6.0 * r.uniform() - 3.0);
        let w = d.loc_scale(loc, scale).unwrap();
        let (lo, hi) = (w.support_min().as_f64(), w.support_max().as_f64());
        for x in [lo, lo.next_down(), -INF] {
            assert_eq!(
                (w.cdf(x), w.sf(x), w.ln_cdf(x), w.ln_sf(x)),
                (0.0, 1.0, -INF, 0.0)
            );
        }
        for x in [hi, hi.next_up(), INF] {
            assert_eq!(
                (w.cdf(x), w.sf(x), w.ln_cdf(x), w.ln_sf(x)),
                (1.0, 0.0, 0.0, -INF)
            );
        }
        assert_eq!(
            (w.quantile(0.0).unwrap(), w.quantile(1.0).unwrap()),
            (lo, hi)
        );
        assert_eq!((w.isf(1.0).unwrap(), w.isf(0.0).unwrap()), (lo, hi));
        assert_eq!(
            (w.density(lo.next_down()), w.density(hi.next_up())),
            (0.0, 0.0)
        );
        if positive {
            assert!(w.density(lo) > 0.0 && w.density(hi) > 0.0);
            assert!(w.density(lo.next_up()) > 0.0 && w.density(hi.next_down()) > 0.0);
        }
        if i < 100 {
            for (end, step) in [(hi, f64::next_down as fn(f64) -> f64), (lo, f64::next_up)] {
                let mut x = end;
                for _ in 0..1000 {
                    x = step(x);
                    let (s, l, c) = (w.sf(x), w.ln_sf(x), w.ln_cdf(x));
                    assert!(
                        (0.0..=1.0).contains(&s) && l <= 0.0 && c <= 0.0,
                        "{x}: {s} {l} {c}"
                    );
                }
            }
        }
    }
}
#[test]
fn support_ends_are_exact() {
    ends(Uniform::new(0.0, 1.0).unwrap(), true);
    ends(Uniform::new(2.0, 3.0).unwrap(), true);
    ends(Beta::new(2.0, 3.0).unwrap(), false);
    ends(Beta::new(0.5, 0.5).unwrap(), true);
}
#[test]
fn extremes() {
    let close =
        |g: f64, w: f64, t: f64| assert!((g / w - 1.0).abs() <= t, "{g:e} {w:e} {:e}", g / w - 1.0);
    let b = Beta::new(2.0, 3.0).unwrap().loc_scale(0.0, 2e300).unwrap();
    close(b.sf(1e300), 0.3125, 1e-15);
    close(b.ln_sf(1e300), 0.3125f64.ln(), 1e-15);
    // Student t with 1 df at 1e200 scales: 1/(π·1e200).
    let t = StudentT::new(1.0).unwrap().loc_scale(0.0, 1e-200).unwrap();
    close(t.density(1.0), 3.183_098_861_837_907e-201, 1e-12);
    // x − loc overflows
    let c = StudentT::new(1.0)
        .unwrap()
        .loc_scale(-1e308, 1e308)
        .unwrap();
    close(c.sf(1e308), 0.5f64.atan() / std::f64::consts::PI, 1e-15);
    let u = Uniform::new(0.0, 1.0)
        .unwrap()
        .loc_scale(-1e308, 1.7e308)
        .unwrap();
    close(u.sf(0.6e308), 0.1 / 1.7, 1e-14);
    // Next to a lower end that rounding moved, the correction of ln_sf has nothing to take from.
    let u = Uniform::new(0.37029274040833116, 0.8984829055750743)
        .unwrap()
        .loc_scale(-18.70912795717626, 44.93742703240341)
        .unwrap();
    assert!(u.ln_sf(-2.069124954448181) <= 0.0);
    let e = |r: Result<LocScale<Beta>, StatError>| {
        assert!(matches!(r, Err(StatError::DomainError(_))), "{r:?}")
    };
    let b = Beta::new(2.0, 3.0).unwrap();
    for (l, s) in [
        (f64::NAN, 1.0),
        (INF, 1.0),
        (0.0, f64::NAN),
        (0.0, INF),
        (0.0, 0.0),
        (0.0, -1.0),
        (0.0, 1e-310),
        (1e308, 1e308),
        (1.0, 1e-17),
    ] {
        e(b.loc_scale(l, s));
    }
    assert!(
        Uniform::new(-1e308, 0.0)
            .unwrap()
            .loc_scale(0.0, 2.0)
            .is_err()
    );
    assert!(Exponential::new(1.0).unwrap().loc_scale(1.0, 1e-17).is_ok());
    let v = |s| {
        StudentT::new(5.0)
            .unwrap()
            .loc_scale(0.0, s)
            .unwrap()
            .variance()
    };
    assert_eq!((v(1e-200), v(1e200)), (Some(0.0), Some(INF)));
    let t1 = StudentT::new(1.0).unwrap().loc_scale(3.0, 2.0).unwrap();
    assert_eq!(
        (t1.mean(), t1.sd(), t1.variance(), t1.entropy()),
        (None, None, None, None)
    );
}

/// Density 2x and cdf x² on [0, 1].
#[derive(Clone, Copy)]
struct Ramp;
impl Distribution for Ramp {
    fn support_min(&self) -> Bound {
        Bound::Finite(0.0)
    }
    fn support_max(&self) -> Bound {
        Bound::Finite(1.0)
    }
}
impl ContinuousDensity for Ramp {
    fn density(&self, x: f64) -> f64 {
        if (0.0..=1.0).contains(&x) {
            2.0 * x
        } else {
            0.0
        }
    }
    fn log_density(&self, x: f64) -> f64 {
        self.density(x).ln()
    }
}
impl ContinuousCdf for Ramp {
    fn cdf(&self, x: f64) -> f64 {
        let x = x.clamp(0.0, 1.0);
        x * x
    }
    fn sf(&self, x: f64) -> f64 {
        let x = x.clamp(0.0, 1.0);
        (1.0 - x) * (1.0 + x)
    }
    fn ln_cdf(&self, x: f64) -> f64 {
        self.cdf(x).ln()
    }
    fn ln_sf(&self, x: f64) -> f64 {
        self.sf(x).ln()
    }
    fn quantile(&self, p: f64) -> Result<f64, StatError> {
        Ok(p.sqrt())
    }
    fn isf(&self, q: f64) -> Result<f64, StatError> {
        Ok((1.0 - q).sqrt())
    }
}
#[test]
fn own_type_and_ks() {
    let w = Ramp.loc_scale(3.0, 4.0).unwrap();
    assert_eq!((w.cdf(5.0), w.sf(5.0), w.density(5.0)), (0.25, 0.75, 0.25));
    let dy: &dyn ContinuousDensity = &w;
    assert_eq!(dy.density(5.0), 0.25);
    let xs = [-2.125, -0.375, 0.25, 0.875, 1.75, 2.25, 5.0];
    let t = StudentT::new(5.0).unwrap();
    let tt = t.loc_scale(-8.0, 4.0).unwrap();
    let p = |xs: &[f64], dist: &dyn ContinuousCdf| {
        OneSample::fit(xs)
            .unwrap()
            .test(
                OneSampleH::KolmogorovSmirnov {
                    dist,
                    exact: KsExact::Auto,
                },
                Sidedness::TwoSided,
                Method::Analytic,
            )
            .unwrap()
            .p_value
    };
    let ys = xs.map(|x| 4.0 * x - 8.0);
    assert_eq!(p(&xs, &t), p(&ys, &tt));
    let q = commonstats::transform::quantile_map(-6.0, &tt, &t).unwrap();
    assert!((q - 0.5).abs() <= 1e-12, "{q}");
}
