//! The samplers: fits to the distribution, moments and pinned draws.
use commonstats::dist::continuous::{
    Beta, Cauchy, ChiSquared, Exponential, FisherF, Gamma, InverseGaussian, LogNormal, Normal,
    StudentT, Uniform, Weibull,
};
use commonstats::dist::discrete::{
    Bernoulli, Binomial, Geometric, Hypergeometric, NegBinomial, Poisson,
};
use commonstats::dist::{ContinuousCdf, DiscreteMass, Distribution};

/// 10⁵ `Uniform(0, 1)` draws from one stream have no exact ties (on the 2⁻⁵²
/// grid about 1e-6 tied pairs are expected).
#[test]
fn uniform_draws_have_no_ties() {
    use commonstats::dist::Sampler;
    let u = Uniform::new(0.0, 1.0).unwrap();
    let mut rng = commonstats::rng::CommonStatsRng::new(9, 0);
    let mut xs: Vec<f64> = (0..100_000).map(|_| u.sample(&mut rng)).collect();
    xs.sort_by(f64::total_cmp);
    assert!(xs.windows(2).all(|p| p[0] < p[1]));
}

/// Samplers at extreme valid parameters: a draw is 0 or NaN only where the
/// distribution puts it there.
#[test]
fn samplers_keep_draws_at_extreme_scales() {
    use commonstats::dist::Sampler;
    let mut rng = commonstats::rng::CommonStatsRng::new(11, 0);
    for (mean, shape) in [(1e308, 1e308), (1e308, 1e307), (1e300, 1e-10)] {
        let ig = InverseGaussian::new(mean, shape).unwrap();
        for _ in 0..10_000 {
            let x = ig.sample(&mut rng);
            assert!(x > 0.0, "IG({mean:e}, {shape:e}) draw {x:e}");
        }
    }
    // P(X < 5e-324) = 23.8% (mpmath); the boost `U^{1/α}` alone underflows
    // on 47% of draws.
    let g = Gamma::new(0.001, 1e-300).unwrap();
    let zeros = (0..20_000).filter(|_| g.sample(&mut rng) == 0.0).count();
    assert!((4_360..=5_160).contains(&zeros), "{zeros} zeros of 20000");
}

/// Draws lie in the support, and the sample mean and variance sit within 5
/// standard errors of the distribution's. SE of the mean is `σ/√n`; SE of the
/// sample variance is `√((m₄ − s⁴)/n)` with `m₄` the sample 4th central moment.
#[cfg(feature = "dist")]
fn check_draws(name: &str, d: &impl Distribution, draws: &[f64]) {
    let n = draws.len() as f64;
    let (lo, hi) = (d.support_min().as_f64(), d.support_max().as_f64());
    for &x in draws {
        assert!(x >= lo && x <= hi, "{name}: draw {x} outside [{lo}, {hi}]");
    }
    let m = draws.iter().sum::<f64>() / n;
    let (mut m2, mut m4) = (0.0, 0.0);
    for &x in draws {
        let c = (x - m) * (x - m);
        m2 += c;
        m4 += c * c;
    }
    let (s2, m4) = (m2 / (n - 1.0), m4 / n);
    let (mu, var) = (d.mean().unwrap(), d.variance().unwrap());
    let se_mean = (var / n).sqrt();
    assert!(
        (m - mu).abs() <= 5.0 * se_mean,
        "{name}: sample mean {m} vs {mu} (5·SE = {:e})",
        5.0 * se_mean
    );
    let se_var = ((m4 - s2 * s2) / n).sqrt();
    assert!(
        (s2 - var).abs() <= 5.0 * se_var,
        "{name}: sample variance {s2} vs {var} (5·SE = {:e})",
        5.0 * se_var
    );
}

/// One-sample Kolmogorov–Smirnov test of draws against `cdf`. p-value from the
/// asymptotic Kolmogorov distribution `Q(z) = 2 Σ_{k≥1} (−1)^{k−1} e^{−2k²z²}`
/// at `z = √n·D` (no finite-n correction; the series is 1 to double precision
/// below `z = 0.2`, where 100 terms would not converge). Asserts p > 0.001.
#[cfg(feature = "dist")]
fn check_ks_fit(name: &str, d: &impl ContinuousCdf, draws: &[f64]) {
    let mut xs = draws.to_vec();
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = xs.len() as f64;
    let mut dmax: f64 = 0.0;
    for (i, &x) in xs.iter().enumerate() {
        let f = d.cdf(x);
        dmax = dmax.max(f - i as f64 / n).max((i + 1) as f64 / n - f);
    }
    let z = n.sqrt() * dmax;
    let p = if z < 0.2 {
        1.0
    } else {
        let s: f64 = (1..=100)
            .map(|k: i32| {
                let t = (-2.0 * f64::from(k * k) * z * z).exp();
                if k % 2 == 1 { t } else { -t }
            })
            .sum();
        (2.0 * s).clamp(0.0, 1.0)
    };
    println!("{name}: KS D = {dmax:.5}, p = {p:.4}");
    assert!(p > 0.001, "{name}: KS D = {dmax}, p = {p:e}");
}

/// Every sampler at `n = 10⁵`, each row from its own stream: draws in support,
/// sample moments within 5 SE, and goodness of fit (χ² for discrete, KS for
/// continuous). Overridden samplers run on both sides of their switch and at
/// it: Poisson λ = 25, Binomial `n·min(p, 1−p)` = 25, Gamma shape 1. Normal
/// and Exponential sample by the ziggurat, Uniform by its closed-form inverse
/// CDF.
#[cfg(feature = "dist")]
#[test]
fn sampler_moments_and_fit() {
    use commonstats::dist::{DiscreteSampler, Sampler};
    use commonstats::rng::CommonStatsRng;
    const N: usize = 100_000;
    // One stream per row, so editing a row leaves the draws of the others unchanged.
    let mut row = 0;
    let mut next = || {
        row += 1;
        CommonStatsRng::new(2024, row)
    };
    fn disc(name: &str, d: &(impl DiscreteSampler + DiscreteMass), rng: &mut CommonStatsRng) {
        let draws: Vec<i64> = (0..N).map(|_| d.sample(rng)).collect();
        let xs: Vec<f64> = draws.iter().map(|&k| k as f64).collect();
        check_draws(name, d, &xs);
        check_chi2_fit(name, d, &draws);
    }
    fn cont(name: &str, d: &impl Sampler, rng: &mut CommonStatsRng) {
        let draws: Vec<f64> = (0..N).map(|_| d.sample(rng)).collect();
        check_draws(name, d, &draws);
        check_ks_fit(name, d, &draws);
    }
    disc("bernoulli(0.3)", &Bernoulli::new(0.3).unwrap(), &mut next());
    for (n, p) in [
        (20, 0.35),
        (999, 0.025),
        (100, 0.25),
        (1000, 0.3),
        (40, 0.8),
        (200, 0.7),
    ] {
        let bi = Binomial::new(n, p).unwrap();
        disc(&format!("binomial({n}, {p})"), &bi, &mut next());
    }
    for lam in [0.5, 4.5, 24.99, 25.0, 50.0] {
        disc(
            &format!("poisson({lam})"),
            &Poisson::new(lam).unwrap(),
            &mut next(),
        );
    }
    disc("geometric(0.4)", &Geometric::new(0.4).unwrap(), &mut next());
    for (r, p) in [(4.0, 0.7), (0.3, 0.2)] {
        let nb = NegBinomial::new(r, p).unwrap();
        disc(&format!("negbinomial({r}, {p})"), &nb, &mut next());
    }
    for (mu, size) in [(3.0, 0.5), (40.0, 2.0)] {
        let nb = NegBinomial::from_mean_size(mu, size).unwrap();
        disc(
            &format!("negbinomial(mu {mu}, size {size})"),
            &nb,
            &mut next(),
        );
    }
    let hy = Hypergeometric::new(30, 12, 10).unwrap();
    disc("hypergeometric(30, 12, 10)", &hy, &mut next());
    for (mu, lam) in [(1.5, 2.0), (2.0, 0.2), (1.0, 100.0)] {
        let ig = InverseGaussian::new(mu, lam).unwrap();
        cont(&format!("inversegaussian({mu}, {lam})"), &ig, &mut next());
    }
    for (shape, rate) in [(0.3, 2.0), (1.0, 0.5), (3.5, 2.0)] {
        let g = Gamma::new(shape, rate).unwrap();
        cont(&format!("gamma({shape}, {rate})"), &g, &mut next());
    }
    cont("normal(0, 1)", &Normal::new(0.0, 1.0).unwrap(), &mut next());
    cont(
        "exponential(1)",
        &Exponential::new(1.0).unwrap(),
        &mut next(),
    );
    cont(
        "uniform(-2, 5)",
        &Uniform::new(-2.0, 5.0).unwrap(),
        &mut next(),
    );
}

/// Draws per row of the sampler χ² checks.
const CHI2_N: usize = 1_000_000;

/// χ² of `draws` against `d`'s cdf, binned at the 2% quantiles (edges kept only
/// where floats are dense: `|edge| > 1e-300` and `edge < top`); the p-value.
fn chi2_binned(name: &str, d: &impl ContinuousCdf, draws: &[f64], top: f64) -> f64 {
    let edges: Vec<f64> = (1..50)
        .map(|k| d.quantile(0.02 * k as f64).unwrap())
        .filter(|e| e.is_finite() && e.abs() > 1e-300 && *e < top)
        .collect();
    let mut counts = vec![0.0; edges.len() + 1];
    for &x in draws {
        counts[edges.partition_point(|&e| e < x)] += 1.0;
    }
    let mut cuts = vec![0.0];
    cuts.extend(edges.iter().map(|&e| d.cdf(e)));
    cuts.push(1.0);
    let n = draws.len() as f64;
    let stat: f64 = counts
        .iter()
        .zip(cuts.windows(2))
        .map(|(&o, w)| {
            let e = n * (w[1] - w[0]);
            (o - e) * (o - e) / e
        })
        .sum();
    let df = edges.len() as f64;
    let p = ChiSquared::new(df).unwrap().sf(stat);
    println!("{name}: chi2 = {stat:.3}, df = {df}, p = {p:.4}");
    p
}

/// `CHI2_N` calls of `draw`, no NaN, χ²-checked against `d` by [`chi2_binned`] in two stages. A
/// right sampler has p ≤ 0.001 in 1 row of 1000 whatever its stream, so such a row is drawn again,
/// 4 times as many: a wrong sampler's misfit grows with the count, a chance one does not return.
fn fit_draws(
    name: &str,
    d: &impl ContinuousCdf,
    top: f64,
    mut draw: impl FnMut() -> f64,
) -> Vec<f64> {
    let mut take = |n: usize| -> Vec<f64> { (0..n).map(|_| draw()).collect() };
    let draws = take(CHI2_N);
    assert!(!draws.iter().any(|x| x.is_nan()), "{name}: NaN draw");
    if chi2_binned(name, d, &draws, top) <= 0.001 {
        let p = chi2_binned(name, d, &take(4 * CHI2_N), top);
        assert!(p > 0.001, "{name}: p = {p:e} on 4 times the draws");
    }
    draws
}

/// [`fit_draws`] on `d`'s own sampler.
fn fit(
    name: &str,
    d: &impl commonstats::dist::Sampler,
    top: f64,
    rng: &mut commonstats::rng::CommonStatsRng,
) -> Vec<f64> {
    fit_draws(name, d, top, || d.sample(rng))
}

/// Count `hits` against `CHI2_N·prob` within 5 binomial SE.
fn near(name: &str, hits: usize, prob: f64) {
    let n = CHI2_N as f64;
    let se = (n * prob * (1.0 - prob)).sqrt();
    println!("{name}: {hits} (expected {:.1})", n * prob);
    assert!(
        (hits as f64 - n * prob).abs() <= 5.0 * se.max(1.0),
        "{name}: {hits} against {}",
        n * prob
    );
}

/// The direct samplers and those built on the normal or Exponential draw,
/// against the crate's own cdf: `CHI2_N` draws per row, one stream per row,
/// binned as in [`chi2_binned`]. NegBinomial by its mass; MultivariateNormal
/// by the squared Mahalanobis distance of each draw against `ChiSquared(3)`.
#[test]
fn sampler_direct_chi2() {
    use commonstats::dist::{DiscreteSampler, MultivariateNormal};
    use commonstats::rng::CommonStatsRng;
    let mut row = 0;
    let mut next = || {
        row += 1;
        CommonStatsRng::new(2027, row)
    };
    let inf = f64::INFINITY;
    for (m, s) in [(0.0, 1.0), (1.0, 2.0)] {
        let d = Normal::new(m, s).unwrap();
        fit(&format!("Normal({m}, {s})"), &d, inf, &mut next());
    }
    let d = LogNormal::new(0.0, 1.0).unwrap();
    fit("LogNormal(0, 1)", &d, inf, &mut next());
    for rate in [1.0, 3.0] {
        let d = Exponential::new(rate).unwrap();
        fit(&format!("Exponential({rate})"), &d, inf, &mut next());
    }
    for (k, l) in [(2.0, 1.0), (1.0, 2.0), (0.5, 3.0)] {
        let d = Weibull::new(k, l).unwrap();
        fit(&format!("Weibull({k}, {l})"), &d, inf, &mut next());
    }
    for (a, b) in [(0.3, 2.0), (0.5, 0.5), (1.0, 0.5), (3.5, 2.0)] {
        let d = Gamma::new(a, b).unwrap();
        fit(&format!("Gamma({a}, {b})"), &d, inf, &mut next());
    }
    let d = Cauchy::new(1.0, 2.0).unwrap();
    fit("Cauchy(1, 2)", &d, inf, &mut next());
    let d = ChiSquared::new(4.0).unwrap();
    fit("ChiSquared(4)", &d, inf, &mut next());
    for (mu, lam) in [(1.5, 2.0), (2.0, 0.2), (1.0, 100.0)] {
        let d = InverseGaussian::new(mu, lam).unwrap();
        fit(
            &format!("InverseGaussian({mu}, {lam})"),
            &d,
            inf,
            &mut next(),
        );
    }
    for (r, p) in [(4.0, 0.7), (0.3, 0.2)] {
        let d = NegBinomial::new(r, p).unwrap();
        let mut rng = next();
        let draws: Vec<i64> = (0..CHI2_N).map(|_| d.sample(&mut rng)).collect();
        check_chi2_fit(&format!("NegBinomial({r}, {p})"), &d, &draws);
    }
    let mu = [1.0, -1.0, 0.5];
    let cov = [4.0, 2.0, 0.4, 2.0, 10.0, -1.0, 0.4, -1.0, 3.0];
    let m = MultivariateNormal::new(&mu, &cov).unwrap();
    let mut rng = next();
    let mut x = [0.0; 3];
    fit_draws(
        "MultivariateNormal Mahalanobis²",
        &ChiSquared::new(3.0).unwrap(),
        inf,
        || {
            m.sample(&mut rng, &mut x).unwrap();
            m.mahalanobis_sq(&x).unwrap()
        },
    );
}

/// The composition samplers (StudentT, FisherF, Beta) against the crate's own
/// cdf: 10⁶ draws per case from one stream, binned at the 2% quantiles (edges
/// kept only where floats are dense: `|edge| > 1e-300`, and for Beta
/// `edge < 1 − 1e-9`), χ² against the cdf. The exact-0 and ±∞ counts sit
/// where the true draw is below the smallest subnormal or beyond `f64::MAX`.
#[cfg(feature = "dist")]
#[test]
fn sampler_composition_chi2() {
    use commonstats::dist::Sampler;
    use commonstats::rng::CommonStatsRng;
    let mut row = 0;
    let mut next = || {
        row += 1;
        CommonStatsRng::new(2026, row)
    };
    for df in [0.02, 0.3, 1.0, 2.5, 5.0, 30.0, 1e6] {
        let t = StudentT::new(df).unwrap();
        let draws = fit(&format!("t({df})"), &t, f64::INFINITY, &mut next());
        if df == 0.02 {
            let inf = draws.iter().filter(|x| x.is_infinite()).count();
            near("t(0.02) ±inf", inf, 2.0 * t.sf(f64::MAX));
        }
    }
    for (a, b) in [
        (0.02, 0.02),
        (0.3, 0.3),
        (1.0, 1.0),
        (3.0, 20.0),
        (50.0, 0.5),
        (1e5, 7.0),
    ] {
        let f = FisherF::new(a, b).unwrap();
        let draws = fit(&format!("F({a}, {b})"), &f, f64::INFINITY, &mut next());
        if a == 0.02 {
            let inf = draws.iter().filter(|x| x.is_infinite()).count();
            near("F(0.02, 0.02) +inf", inf, f.sf(f64::MAX));
        }
    }
    for (a, b) in [
        (0.002, 0.002),
        (0.001, 0.5),
        (0.02, 0.02),
        (0.1, 0.1),
        (0.5, 0.5),
        (2.0, 5.0),
        (0.1, 50.0),
        (0.5, 0.02),
        (1000.0, 1000.0),
    ] {
        let be = Beta::new(a, b).unwrap();
        let draws = fit(&format!("Beta({a}, {b})"), &be, 1.0 - 1e-9, &mut next());
        if a == 0.002 {
            let zeros = draws.iter().filter(|&&x| x == 0.0).count();
            near("Beta(0.002, 0.002) zeros", zeros, be.cdf(5e-324));
        }
    }
    // Shapes near MIN_POSITIVE: every draw at an end, about half on each side, no NaN.
    let tiny = f64::MIN_POSITIVE;
    let halves = |name: &str, d: &dyn Fn(&mut CommonStatsRng) -> f64, rng: &mut CommonStatsRng| {
        let draws: Vec<f64> = (0..10_000).map(|_| d(rng)).collect();
        assert!(!draws.iter().any(|x| x.is_nan()), "{name}: NaN draw");
        let low = draws.iter().filter(|&&x| x < 0.5).count();
        println!("{name}: {low} of 10000 below ½");
        assert!(
            (low as f64 - 5_000.0).abs() < 250.0,
            "{name}: {low} below ½"
        );
    };
    let be = Beta::new(tiny, tiny).unwrap();
    halves(
        "Beta(MIN_POSITIVE, MIN_POSITIVE)",
        &|r| be.sample(r),
        &mut next(),
    );
    let f = FisherF::new(2.0 * tiny, 2.0 * tiny).unwrap();
    halves(
        "F(2·MIN_POSITIVE, 2·MIN_POSITIVE)",
        &|r| f.sample(r),
        &mut next(),
    );
    // α + β beyond f64::MAX: the gamma sum overflows; the sd is about 3.5e-155.
    let be = Beta::new(1e308, 1e308).unwrap();
    let mut rng = next();
    for _ in 0..10_000 {
        let x = be.sample(&mut rng);
        assert!((x - 0.5).abs() < 1e-150, "Beta(1e308, 1e308): {x}");
    }
}

/// Known-answer draws: the first eight draws of each overridden sampler from a
/// fresh `CommonStatsRng::new(1, 0)`. The floats compare bit-exact: under
/// `bit-parity` they are IEEE `+ − × ÷` plus `libm` (pure Rust, no platform
/// intrinsics) and the stored ziggurat tables, so the bits are the same on
/// every target. Under `std` the host's math library can move them, so the pins
/// run on the `bit-parity` build only.
#[cfg(all(feature = "dist", feature = "bit-parity"))]
#[test]
fn sampler_known_answers() {
    use commonstats::dist::{DiscreteSampler, Sampler};
    use commonstats::rng::CommonStatsRng;
    fn first8(d: &impl DiscreteSampler) -> [i64; 8] {
        let mut rng = CommonStatsRng::new(1, 0);
        core::array::from_fn(|_| d.sample(&mut rng))
    }
    assert_eq!(
        first8(&Bernoulli::new(0.3).unwrap()),
        [0, 1, 1, 0, 0, 1, 0, 0]
    );
    // λ = 4.5 by inversion, λ = 50 by PTRS.
    assert_eq!(
        first8(&Poisson::new(4.5).unwrap()),
        [5, 3, 3, 4, 7, 2, 3, 5]
    );
    assert_eq!(
        first8(&Poisson::new(50.0).unwrap()),
        [52, 45, 58, 46, 44, 53, 49, 56]
    );
    // n·p = 7 by inversion, n·p = 300 by BTRS.
    assert_eq!(
        first8(&Binomial::new(20, 0.35).unwrap()),
        [8, 5, 6, 7, 9, 4, 6, 8]
    );
    assert_eq!(
        first8(&Binomial::new(1000, 0.3).unwrap()),
        [305, 290, 316, 292, 288, 306, 298, 313]
    );
    assert_eq!(
        first8(&NegBinomial::new(4.0, 0.7).unwrap()),
        [2, 2, 2, 5, 1, 0, 3, 3]
    );
    // Variance ≥ 10⁶: the position uniform is `uniform52()`. The NegBinomial
    // mixture's `λ ≈ 10⁹` reaches PTRS through that path too.
    assert_eq!(
        first8(&Poisson::new(1e12).unwrap()),
        [
            1000000313490,
            999999961249,
            999999437009,
            999999727966,
            999999858652,
            1000000837469,
            999999187894,
            999999207949
        ]
    );
    assert_eq!(
        first8(&Binomial::new(1_000_000_000_000, 0.3).unwrap()),
        [
            300000143640,
            299999982244,
            299999742048,
            299999875355,
            299999935234,
            300000383694,
            299999627925,
            299999637112
        ]
    );
    assert_eq!(
        first8(&NegBinomial::from_mean_size(1e9, 100.0).unwrap()),
        [
            1037731533, 888665332, 1179238670, 938470597, 1108464115, 872413790, 1040759529,
            900641428
        ]
    );
    // Inversion from the mode, by factorials (N ≤ 255) and by Stirling's formula.
    assert_eq!(
        first8(&Hypergeometric::new(100, 30, 20).unwrap()),
        [8, 6, 7, 5, 9, 6, 7, 8]
    );
    assert_eq!(
        first8(&Hypergeometric::new(1000, 900, 50).unwrap()),
        [43, 45, 44, 46, 42, 45, 44, 47]
    );
    // HRUA (sd ≈ 3535); recorded from this crate's own output on x86_64.
    assert_eq!(
        first8(&Hypergeometric::new(100_000_000, 50_000_000, 50_000_000).unwrap()),
        [
            25002193, 25000212, 25001996, 24997816, 25001773, 24997893, 24995614, 24998521
        ]
    );
    // HRUA with K > N/2 and n < N/2 (the other back-mapping branch).
    assert_eq!(
        first8(&Hypergeometric::new(100_000_000, 70_000_000, 20_000_000).unwrap()),
        [
            14001608, 14000155, 14001463, 13998399, 14001300, 13998455, 13996784, 13998916
        ]
    );
    // Rare events: the exact rare Bernoulli outcome and the split end cells of Poisson
    // inversion, after a Geometric with a small `p`. Single Bernoulli and Poisson draws are
    // almost all 0, so their pins are `Σ i·xᵢ` over draws i = 1..10⁵, which
    // fixes where the nonzero draws fall.
    assert_eq!(
        first8(&Geometric::new(1e-6).unwrap()),
        [
            564245, 1419677, 350664, 1318497, 349306, 865498, 2102419, 1560352
        ]
    );
    let weighted = |d: &dyn Fn(&mut CommonStatsRng) -> i64| {
        let mut rng = CommonStatsRng::new(1, 0);
        (1..=100_000).map(|i| i * d(&mut rng)).sum::<i64>()
    };
    let (be, po) = (Bernoulli::new(1e-4).unwrap(), Poisson::new(1e-4).unwrap());
    assert_eq!(weighted(&|r| be.sample(r)), 270408);
    assert_eq!(weighted(&|r| po.sample(r)), 665442);
    let ig = InverseGaussian::new(1.5, 2.0).unwrap();
    let mut rng = CommonStatsRng::new(1, 0);
    let got: [f64; 8] = core::array::from_fn(|_| ig.sample(&mut rng));
    // Recorded from this crate's output (the normal draw `ν` by the ziggurat).
    let want = [
        1.0573816839603631,
        0.7055788683229595,
        0.5870743682676308,
        3.2707910990650997,
        0.37631881634867054,
        0.6772891293918208,
        0.9014168242574311,
        0.6187085274890783,
    ];
    assert_eq!(got.map(f64::to_bits), want.map(f64::to_bits), "{got:?}");
    // Shape 0.3 < 1 runs both Marsaglia–Tsang branches (the boost wraps the
    // shape-1.3 rejection loop).
    let g = Gamma::new(0.3, 2.0).unwrap();
    let mut rng = CommonStatsRng::new(1, 0);
    let got: [f64; 8] = core::array::from_fn(|_| g.sample(&mut rng));
    // Recorded from this crate's output (the normal draw `z` by the ziggurat).
    let want = [
        0.18132893085563323,
        0.02823106747946449,
        0.1075998193896618,
        0.0038574467706864357,
        1.198884806927313,
        0.04277653638160736,
        0.0055750277386998875,
        0.0021687249965797037,
    ];
    assert_eq!(got.map(f64::to_bits), want.map(f64::to_bits), "{got:?}");
    // t, F and Beta by composition of gamma draws; Normal by the ziggurat.
    fn pin(d: &impl Sampler, want: [f64; 8]) {
        let mut rng = CommonStatsRng::new(1, 0);
        let got: [f64; 8] = core::array::from_fn(|_| d.sample(&mut rng));
        assert_eq!(got.map(f64::to_bits), want.map(f64::to_bits), "{got:?}");
    }
    pin(
        &StudentT::new(0.3).unwrap(),
        [
            22.78405635948269,
            -5.211790379252134,
            2.7628808800605755,
            -3.2508569538679337,
            9.494853275209751,
            -1.8617972867074133,
            0.44375172641459587,
            -27.06759022398629,
        ],
    );
    pin(
        &StudentT::new(5.0).unwrap(),
        [
            0.31808021180188356,
            -0.7230070421706521,
            0.6267628193598168,
            1.0300613864807397,
            0.012018221373962521,
            0.945106278983602,
            1.4729228128821936,
            -1.0343358817884456,
        ],
    );
    pin(
        &Cauchy::new(0.0, 1.0).unwrap(),
        [
            0.3930514914694308,
            0.21936139476691005,
            -0.43705606607896447,
            1.3030089338733375,
            0.6785714175133482,
            -40.421565583617095,
            -0.910499824344762,
            -0.1838906254437652,
        ],
    );
    pin(
        &FisherF::new(3.0, 20.0).unwrap(),
        [
            0.8716902170501781,
            0.30673028805887254,
            2.1714660362894658,
            0.6282646668083188,
            1.4354051918952875,
            0.1722723240940864,
            2.6561187088132447,
            0.2161954795867689,
        ],
    );
    pin(
        &FisherF::new(0.5, 0.5).unwrap(),
        [
            7.110687651937105,
            42.02443185338534,
            47.51404606034515,
            1.8372114092782164,
            0.02842637203447235,
            17.792054654619168,
            2.1321853094994885,
            0.393373030645107,
        ],
    );
    pin(
        &Beta::new(2.0, 5.0).unwrap(),
        [
            0.2464938919842608,
            0.1685017195145816,
            0.418056645813769,
            0.2697894171689361,
            0.3334428093000777,
            0.09450464014103503,
            0.6339798616826036,
            0.09758696851618584,
        ],
    );
    pin(
        &Beta::new(0.3, 0.3).unwrap(),
        [
            0.8652840823451359,
            0.9653908004065261,
            0.9655489505152738,
            0.7199387595759279,
            0.064701719613539,
            0.939062757520971,
            0.700909785446861,
            0.2994423448204975,
        ],
    );
    pin(
        &Normal::new(0.0, 1.0).unwrap(),
        [
            0.40582353420898903,
            1.0324945789972955,
            -0.24641819870287315,
            -1.1233435079345353,
            -0.41840522684532955,
            0.9573262089668257,
            1.726986251977945,
            1.325383277952123,
        ],
    );
    let mvn = commonstats::dist::MultivariateNormal::new(
        &[1.0, -1.0, 0.5],
        &[4.0, 2.0, 0.4, 2.0, 10.0, -1.0, 0.4, -1.0, 3.0],
    )
    .unwrap();
    let mut rng = CommonStatsRng::new(1, 0);
    let mut got = [0.0; 6];
    for d in got.chunks_mut(3) {
        mvn.sample(&mut rng, d).unwrap();
    }
    // Recorded from this crate's output (z by the ziggurat, one normal draw per coordinate).
    let want = [
        1.8116470684179782,
        2.5033072712008755,
        -0.2441696380875702,
        -1.2466870158690706,
        -3.3785591884705237,
        2.044606531943126,
    ];
    assert_eq!(got.map(f64::to_bits), want.map(f64::to_bits), "{got:?}");
}

/// A draw depends only on the words of its source: a user's source with only
/// `next_u32`, `from_fn` over the same Philox stream and a trait object all
/// give the `CommonStatsRng` draws. Normal reads 64-bit words, Poisson(4.5)
/// 32-bit ones, Gamma(2.5) both.
#[cfg(feature = "dist")]
#[test]
fn any_source_gives_the_same_draws() {
    use commonstats::dist::{DiscreteSampler, MultivariateNormal, Sampler};
    use commonstats::rng::{CommonStatsRng, RandomSource, STREAM_TAG_RESAMPLE, from_fn};
    use rand_philox::Philox;

    struct Words(CommonStatsRng);
    impl RandomSource for Words {
        fn next_u32(&mut self) -> u32 {
            self.0.next_u32()
        }
    }
    fn same<T: PartialEq + core::fmt::Debug>(
        name: &str,
        ours: impl Fn(&mut CommonStatsRng) -> T,
        user: impl Fn(&mut Words) -> T,
    ) {
        let mut a = CommonStatsRng::new(1, 0);
        let mut b = Words(a.clone());
        for i in 0..1_000 {
            assert_eq!(ours(&mut a), user(&mut b), "{name}, draw {i}");
        }
        assert_eq!(a.next_u32(), b.next_u32(), "{name}: word count differs");
    }
    let n = Normal::new(1.0, 2.0).unwrap();
    same(
        "Normal",
        |r| n.sample(r).to_bits(),
        |r| n.sample(r).to_bits(),
    );
    let po = Poisson::new(4.5).unwrap();
    same("Poisson", |r| po.sample(r), |r| po.sample(r));
    let g = Gamma::new(2.5, 1.0).unwrap();
    same(
        "Gamma",
        |r| g.sample(r).to_bits(),
        |r| g.sample(r).to_bits(),
    );
    let cov = [2.0, 0.5, 0.3, 0.5, 1.0, 0.2, 0.3, 0.2, 1.5];
    let mvn = MultivariateNormal::new(&[1.0, -1.0, 0.0], &cov).unwrap();
    fn draw(d: &MultivariateNormal, r: &mut impl RandomSource) -> [u64; 3] {
        let mut out = [0.0; 3];
        d.sample(r, &mut out).unwrap();
        out.map(f64::to_bits)
    }
    same("MultivariateNormal", |r| draw(&mvn, r), |r| draw(&mvn, r));

    let mut rng = CommonStatsRng::new(1, 0);
    let mut philox = Philox::from_u64_seed_stream(1, STREAM_TAG_RESAMPLE);
    let mut bridge = from_fn(|| philox.next_u64());
    for _ in 0..1_000 {
        assert_eq!(n.sample(&mut rng), n.sample(&mut bridge));
        assert_eq!(
            n.sample_inverse_cdf(&mut rng),
            n.sample_inverse_cdf(&mut bridge)
        );
    }
    let mut direct = rng.clone();
    let object: &mut dyn RandomSource = &mut rng;
    assert_eq!(n.sample(object), n.sample(&mut direct));
    assert_eq!(from_fn(|| 0xAAAA_BBBB_CCCC_DDDD).next_u32(), 0xCCCC_DDDD);
}

/// RNG words one draw consumes, for 200 seeds: the RNG's next word located
/// in a fresh copy of the stream.
#[cfg(feature = "dist")]
fn words_per_draw(d: &impl commonstats::dist::DiscreteSampler) -> Vec<usize> {
    use commonstats::rng::CommonStatsRng;
    (0..200)
        .map(|seed| {
            let mut rng = CommonStatsRng::new(seed, 0);
            d.sample(&mut rng);
            let next = rng.next_u32();
            let mut fresh = CommonStatsRng::new(seed, 0);
            (0..).position(|_| fresh.next_u32() == next).unwrap()
        })
        .collect()
}

/// The position uniform switches from `uniform()` (one word) to
/// `uniform52()` (two words) at variance 10⁶ (`FINE_U_FROM`): a PTRS/BTRS
/// attempt then takes 3 words (`u` + `v`) instead of 2. Counted by locating the RNG's next word in a fresh
/// copy of the stream, over 200 seeds (most PTRS/BTRS draws accept on the
/// first attempt, so a 2- or 3-word draw must occur).
#[cfg(feature = "dist")]
#[test]
fn sampler_fine_uniform_above_threshold() {
    use commonstats::dist::DiscreteSampler;
    fn check(name: &str, d: &impl DiscreteSampler, per_attempt: usize) {
        let w = words_per_draw(d);
        assert!(w.iter().all(|&c| c % per_attempt == 0), "{name}: {w:?}");
        assert!(w.contains(&per_attempt), "{name}: {w:?}");
    }
    // λ and n·p·q = 10⁶ exactly at the switch, 999 999 just below it.
    check("poisson(1e6)", &Poisson::new(1e6).unwrap(), 3);
    check("poisson(999999)", &Poisson::new(999_999.0).unwrap(), 2);
    check("poisson(1e15)", &Poisson::new(1e15).unwrap(), 3);
    check(
        "binomial(4e6, .5)",
        &Binomial::new(4_000_000, 0.5).unwrap(),
        3,
    );
    check(
        "binomial(3999996, .5)",
        &Binomial::new(3_999_996, 0.5).unwrap(),
        2,
    );
    check(
        "binomial(1e15, .7)",
        &Binomial::new(1_000_000_000_000_000, 0.7).unwrap(),
        3,
    );
}

/// `Bernoulli` takes `uniform52()` (two words) instead of `uniform()` (one)
/// when its rarer outcome is below 10⁻³ (`FINE_U_BELOW_P`). `p ∈ {0, 1}`
/// keeps one word. Then 10⁶ `Bernoulli(5·10⁻⁴)` draws hit `p` within 5 SE,
/// and `Geometric(10⁻⁴)` matches its mean and variance.
#[cfg(feature = "dist")]
#[test]
fn sampler_fine_uniform_small_probability() {
    use commonstats::dist::DiscreteSampler;
    use commonstats::rng::CommonStatsRng;
    fn words(name: &str, d: &impl DiscreteSampler, want: usize) {
        let w = words_per_draw(d);
        assert!(w.iter().all(|&c| c == want), "{name}: {w:?}");
    }
    words("bernoulli(9.99e-4)", &Bernoulli::new(9.99e-4).unwrap(), 2);
    words("bernoulli(1e-3)", &Bernoulli::new(1e-3).unwrap(), 1);
    words("bernoulli(1-1e-4)", &Bernoulli::new(1.0 - 1e-4).unwrap(), 2);
    words("bernoulli(0)", &Bernoulli::new(0.0).unwrap(), 1);
    words("bernoulli(1)", &Bernoulli::new(1.0).unwrap(), 1);
    let mut rng = CommonStatsRng::new(12, 0);
    let (p, n) = (5e-4, 1_000_000);
    let b = Bernoulli::new(p).unwrap();
    let hits = (0..n).map(|_| b.sample(&mut rng)).sum::<i64>() as f64;
    let se = (n as f64 * p * (1.0 - p)).sqrt();
    assert!(
        (hits - n as f64 * p).abs() < 5.0 * se,
        "bernoulli({p}): {hits} hits"
    );
    let g = Geometric::new(1e-4).unwrap();
    let xs: Vec<f64> = (0..100_000).map(|_| g.sample(&mut rng) as f64).collect();
    check_draws("geometric(1e-4)", &g, &xs);
}

/// PTRS/BTRS past the point where a log-gamma-sum log pmf loses O(1) to
/// cancellation (≈ 10¹² in `λ` or `n`): 4·10⁵ draws, mean and variance within
/// 5 SE. An acceptance test on log-gamma sums gives `var/λ` = 1.039 at `λ = 10¹⁵`
/// (17 SE) and `var/(n·p·q)` = 0.917 at `Binom(10¹⁵, 0.3)` (37 SE). `Binom(10¹⁵, 10⁻¹⁴)`
/// has `n·p = 10` but the same `n·ln n` cancellation in its `n − k` term.
#[cfg(feature = "dist")]
#[test]
fn sampler_huge_parameter_moments() {
    use commonstats::dist::DiscreteSampler;
    use commonstats::rng::CommonStatsRng;
    const N: usize = 400_000;
    fn run(name: &str, d: &(impl DiscreteSampler + Distribution), rng: &mut CommonStatsRng) {
        let xs: Vec<f64> = (0..N).map(|_| d.sample(rng) as f64).collect();
        check_draws(name, d, &xs);
    }
    let mut rng = CommonStatsRng::new(2025, 0);
    for lam in [1e12, 1e15, 1e17] {
        run(
            &format!("poisson({lam:e})"),
            &Poisson::new(lam).unwrap(),
            &mut rng,
        );
    }
    for (n, p) in [
        (1_000_000_000_000_000, 0.3),
        (100_000_000_000_000_000, 0.4),
        (1_000_000_000_000_000, 1e-14),
    ] {
        let b = Binomial::new(n, p).unwrap();
        run(&format!("binomial({n:e}, {p})"), &b, &mut rng);
    }
}

/// Binomial inversion at `n` so large that `pow(1 − p, n)` would carry the
/// rounding of `1 − p` (≈ n·ε in `qⁿ`): every draw terminates, `Binom(10¹⁶,
/// 3·10⁻¹⁶)` has mean `n·p`, and `P(X = 0)` of `Binom(10¹⁷, 10⁻¹⁷)` is `e⁻¹`.
#[cfg(feature = "dist")]
#[test]
fn binomial_inversion_huge_n_tiny_p() {
    use commonstats::dist::DiscreteSampler;
    use commonstats::rng::CommonStatsRng;
    let b = Binomial::new(10_000_000_000_000_000, 3e-16).unwrap();
    let mut sum = 0.0;
    for seed in 0..40 {
        let mut rng = CommonStatsRng::new(seed, 0);
        sum += (0..250).map(|_| b.sample(&mut rng) as f64).sum::<f64>();
    }
    let (m, draws) = (3.0, 40.0 * 250.0);
    assert!(
        (sum / draws - m).abs() < 5.0 * (m / draws).sqrt(),
        "mean {}",
        sum / draws
    );
    let b = Binomial::new(100_000_000_000_000_000, 1e-17).unwrap();
    let mut rng = CommonStatsRng::new(1, 0);
    let n = 100_000;
    let zeros = (0..n).filter(|_| b.sample(&mut rng) == 0).count() as f64;
    let p0 = (-1.0f64).exp();
    let se = (n as f64 * p0 * (1.0 - p0)).sqrt();
    assert!((zeros - n as f64 * p0).abs() < 5.0 * se, "{zeros} zeros");
}

#[cfg(feature = "dist")]
#[test]
fn poisson_sampler_saturates_above_i64() {
    // Every draw at λ ≫ 2⁶³ lies above i64::MAX and saturates to it; an
    // offset added to a saturated ⌊λ⌋ would wrap below it (or to −1).
    use commonstats::dist::DiscreteSampler;
    use commonstats::rng::CommonStatsRng;
    let mut rng = CommonStatsRng::new(7, 0);
    for lam in [1e20, 1e40, 1e300] {
        let p = Poisson::new(lam).unwrap();
        assert!(
            (0..20_000).all(|_| p.sample(&mut rng) == i64::MAX),
            "poisson({lam:e}) draw below i64::MAX"
        );
    }
}

/// Pearson χ² goodness of fit of integer draws against `mass`, without
/// `cdf` (the hypergeometric `cdf` is an O(support) sum): expected
/// counts from `mass` over the observed range, the two tails beyond it summed
/// from `mass` outward until a term no longer changes the sum (the pmf is
/// unimodal, so the terms only shrink). Asserts p > 0.001.
#[cfg(feature = "dist")]
fn check_chi2_fit(name: &str, d: &impl DiscreteMass, draws: &[i64]) {
    let n = draws.len() as f64;
    let (s_lo, s_hi) = (
        d.support_min().as_f64() as i64,
        d.support_max().as_f64() as i64,
    );
    let lo = *draws.iter().min().unwrap();
    let hi = *draws.iter().max().unwrap();
    let mut counts = vec![0.0; (hi - lo + 1) as usize];
    for &k in draws {
        counts[(k - lo) as usize] += 1.0;
    }
    let tail = |mut k: i64, step: i64| {
        let mut acc = 0.0;
        while (s_lo..=s_hi).contains(&k) {
            let f = d.mass(k);
            if acc + f == acc {
                break;
            }
            acc += f;
            k += step;
        }
        acc
    };
    let mut cells: Vec<(f64, f64)> = Vec::new();
    let (mut o, mut e) = (0.0, n * tail(lo - 1, -1));
    for k in lo..=hi {
        o += counts[(k - lo) as usize];
        e += n * d.mass(k);
        if e >= 5.0 {
            cells.push((o, e));
            (o, e) = (0.0, 0.0);
        }
    }
    e += n * tail(hi + 1, 1);
    match cells.last_mut() {
        Some(last) if e < 5.0 => *last = (last.0 + o, last.1 + e),
        _ => cells.push((o, e)),
    }
    let stat: f64 = cells.iter().map(|&(o, e)| (o - e) * (o - e) / e).sum();
    let df = (cells.len() - 1) as f64;
    let p = ChiSquared::new(df).unwrap().sf(stat);
    println!("{name}: chi2 = {stat:.3}, df = {df}, p = {p:.4}");
    assert!(p > 0.001, "{name}: chi2 = {stat}, df = {df}, p = {p:e}");
}

/// Hypergeometric mode-outward inversion (sd below 15): χ² fit to `mass` from
/// small support up to `N = 10⁶`, plus moments within 5 SE, 10⁵ draws per
/// parameter set; the fit alone at `N = 2⁵³`, the largest population. Degenerate supports return their single point.
#[cfg(feature = "dist")]
#[test]
fn hypergeometric_sampler_fit() {
    use commonstats::dist::DiscreteSampler;
    use commonstats::rng::CommonStatsRng;
    const N: usize = 100_000;
    let mut rng = CommonStatsRng::new(31, 0);
    for (big_n, k, n) in [
        (20, 7, 12),
        (50, 3, 45),
        (1000, 900, 50),
        (255, 100, 120),
        (256, 100, 120),
        (3000, 1500, 1500),
        (1_000_000, 500_000, 450),
        (1_000_000, 1_000, 300_000),
    ] {
        let h = Hypergeometric::new(big_n, k, n).unwrap();
        let draws: Vec<i64> = (0..N).map(|_| h.sample(&mut rng)).collect();
        let name = format!("hypergeometric({big_n}, {k}, {n})");
        let xs: Vec<f64> = draws.iter().map(|&x| x as f64).collect();
        check_draws(&name, &h, &xs);
        check_chi2_fit(&name, &h, &draws);
    }
    let h = Hypergeometric::new(1 << 53, (1 << 53) - 50, 1 << 52).unwrap();
    let draws: Vec<i64> = (0..N).map(|_| h.sample(&mut rng)).collect();
    check_chi2_fit("hypergeometric(2^53, 2^53 - 50, 2^52)", &h, &draws);
    for (big_n, k, n, want) in [(5, 5, 3, 3), (10, 0, 4, 0), (7, 3, 7, 3), (0, 0, 0, 0)] {
        let h = Hypergeometric::new(big_n, k, n).unwrap();
        assert!((0..100).all(|_| h.sample(&mut rng) == want));
    }
}

/// Above `N = 2⁵³`, where the counts are not all f64, the constructor rejects.
#[test]
fn hypergeometric_largest_population() {
    for (big_n, k, n) in [
        ((1 << 53) + 1, 1, 1),
        (1 << 62, (1 << 62) - 50, 1 << 61),
        (i64::MAX, 0, 0),
    ] {
        assert!(Hypergeometric::new(big_n, k, n).is_err(), "N = {big_n}");
    }
}

/// Hypergeometric HRUA (sd from 15): χ² fit to `mass` and moments, 2·10⁵
/// draws per case, from just above the switch (sd ≈ 15.8) to sd ≈ 10⁵. The
/// cases cover every branch that maps the count back (`K` above and below
/// `N/2`, `n` above and below `N/2`).
#[cfg(feature = "dist")]
#[test]
fn hypergeometric_hrua_fit() {
    use commonstats::dist::DiscreteSampler;
    use commonstats::rng::CommonStatsRng;
    const N: usize = 200_000;
    let mut rng = CommonStatsRng::new(37, 0);
    for (big_n, k, n) in [
        (1_000_000, 500_000, 1_000),
        (10_000_000_000, 5_000_000_000, 1_600),
        (100_000_000, 30_000_000, 200_000),
        (1_000_000, 700_000, 600_000),
        (10_000_000_000, 8_000_000_000, 3_000_000_000),
        (1_000_000_000_000, 500_000_000_000, 40_000_000_000),
    ] {
        let h = Hypergeometric::new(big_n, k, n).unwrap();
        let draws: Vec<i64> = (0..N).map(|_| h.sample(&mut rng)).collect();
        let name = format!("hypergeometric({big_n}, {k}, {n})");
        let xs: Vec<f64> = draws.iter().map(|&x| x as f64).collect();
        check_draws(&name, &h, &xs);
        check_chi2_fit(&name, &h, &draws);
    }
}
