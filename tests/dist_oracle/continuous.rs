//! The continuous distributions, `StudentizedRange` apart.
use crate::common::{load, rel_err};
use crate::moment;
use commonstats::dist::continuous::{
    Beta, Cauchy, ChiSquared, Exponential, FisherF, Gamma, InverseGaussian, LogNormal, Normal,
    StudentT, Uniform, Weibull,
};
use commonstats::dist::{ContinuousCdf, ContinuousDensity, Distribution};

#[test]
fn small_shape_deep_lower_tail_quantile() {
    // Closed form for shape ½: P(½, y) = erf(√y), so χ²(1).quantile(p) =
    // 2·erf⁻¹(p)² = π p²/2 · (1 + O(p²)); the O(p²) term is below f64 resolution
    // for p ≤ 1e-8. χ²(1) runs Gamma(½, rate ½)'s solver (`as_gamma`), so this
    // also covers Gamma. Exercises the small-p seed of the Newton solvers, which
    // the fixtures (k=5, shape=3.5) never reach.
    let c = ChiSquared::new(1.0).unwrap();
    for p in [1e-8, 1e-12] {
        let truth = core::f64::consts::FRAC_PI_2 * p * p;
        let got = c.quantile(p).unwrap();
        let rel = ((got - truth) / truth).abs();
        assert!(
            rel < 1e-13,
            "chi2.quantile({p:e}) = {got:e}, want {truth:e} (rel {rel:e})"
        );
    }
    // Shape 0.1: no closed form; require cdf(quantile(p)) to round-trip.
    let c = ChiSquared::new(0.2).unwrap();
    for p in [1e-6, 1e-12] {
        let x = c.quantile(p).unwrap();
        let rel = ((c.cdf(x) - p) / p).abs();
        assert!(
            rel < 1e-13,
            "chi2(0.2): cdf(quantile({p:e})) = {:e} (rel {rel:e})",
            c.cdf(x)
        );
    }
    // F(1, ·): the WH seed goes negative, and a fixed floor would leave Newton
    // halving toward a root ~1e-200 and running out of iterations.
    let f = FisherF::new(1.0, 10.0).unwrap();
    for p in [1e-12, 1e-100] {
        let x = f.quantile(p).unwrap();
        let rel = ((f.cdf(x) - p) / p).abs();
        assert!(
            rel < 1e-13,
            "F(1, 10): cdf(quantile({p:e})) = {:e} (rel {rel:e})",
            f.cdf(x)
        );
    }
}

/// Quantiles scale with the distribution: a stopping rule relative to `1 + x`
/// would stop early once `x ≪ 1`.
#[test]
fn quantile_scale_invariance() {
    let (g, g_small) = (
        Gamma::new(3.5, 2.0).unwrap(),
        Gamma::new(3.5, 2e12).unwrap(),
    );
    let ig = InverseGaussian::new(1.5, 2.0).unwrap();
    for p in [1e-6, 0.5, 0.9] {
        let (want, got) = (g.quantile(p).unwrap() / 1e12, g_small.quantile(p).unwrap());
        let rel = rel_err(got, want);
        assert!(
            rel < 1e-13,
            "gamma at {p:e}: {got:e} vs {want:e} (rel {rel:e})"
        );
        // Scales out to 1e±250, where `λ·(x − μ)` and `μ²` over- and
        // underflow in a naive log density.
        for s in [1e-12, 1e250, 1e-250] {
            let ig_s = InverseGaussian::new(1.5 * s, 2.0 * s).unwrap();
            for (name, want, got) in [
                ("ig", ig.quantile(p).unwrap() * s, ig_s.quantile(p).unwrap()),
                ("ig isf", ig.isf(p).unwrap() * s, ig_s.isf(p).unwrap()),
            ] {
                let rel = rel_err(got, want);
                assert!(
                    rel < 1e-13,
                    "{name} at scale {s:e}, {p:e}: {got:e} vs {want:e} (rel {rel:e})"
                );
            }
            // f_s(s·x) = f(x)/s.
            let (x, want) = (0.3 * s, ig.log_density(0.3) - s.ln());
            let got = ig_s.log_density(x);
            assert!(
                (got - want).abs() < 1e-12 * want.abs().max(1.0),
                "IG log_density at scale {s:e}: {got:e} vs {want:e}"
            );
        }
    }
}

#[test]
fn beta_sf_small_shape_huge_other() {
    // sf = I_y(1e12, 0.9) with `y = 1 − x` exact, near the reflection point,
    // where `bgrat`'s `ln M` must not cancel `b·ln a`; and a small normal shape
    // at a subnormal `x`, where `bgrat`'s `z` is subnormal and `1 −` a `bfrac`
    // value near 1 would lose the sf. Truth: mpmath (80 and 120 dps) incomplete
    // beta at the exact inputs, the last five (420 dps) as `₂F₁` forms.
    for (a, b, x, want) in [
        (
            0.9,
            1e12,
            2.899_999_999_997_389_8e-12,
            4.506_971_639_117_824_3e-2,
        ),
        (1e-300, 1e-20, 5e-324, 1.000_000_000_000_000_1e-280),
        (
            1e-300,
            8.452_712_498_170_644e-40,
            5e-324,
            1.183_052_186_166_774_7e-261,
        ),
        (3e-308, 1e-300, 5e-324, 2.999_999_910_000_003e-8),
        (1e-10, 0.5, 1e-320, 7.382_135_080_039_688e-8),
        (1e-12, 3.0, 4e-310, 7.109_150_842_143_347e-10),
    ] {
        let got = Beta::new(a, b).unwrap().sf(x);
        let rel = rel_err(got, want);
        assert!(
            rel < 2e-15,
            "Beta({a:e}, {b:e}).sf({x:e}) = {got:e} (rel {rel:e})"
        );
    }
}

#[test]
fn gamma_pdf_at_subnormal_x() {
    // `β·x` subnormal, `α` near 1: the prefactor is formed at `2⁶⁴·β·x` and
    // scaled by `2^{−64α}`, which must not pass through the subnormal range
    // before the division by `x`. Truth: mpmath (50 digits).
    for (name, got, want) in [
        (
            "Gamma(0.99, 1).pdf(5e-324)",
            Gamma::new(0.99, 1.0).unwrap().density(5e-324),
            1_700.276_072_502_215_2,
        ),
        (
            "Gamma(1.013186788315267, 13.302949435284603).density(2.82334e-319)",
            Gamma::new(1.013_186_788_315_267, 13.302_949_435_284_603)
                .unwrap()
                .density(2.82334e-319),
            8.737_190_679_962_089e-4,
        ),
        (
            "ChiSquared(1.98).pdf(1e-320)",
            ChiSquared::new(1.98).unwrap().density(1e-320),
            793.300_343_564_606_3,
        ),
    ] {
        let rel = rel_err(got, want);
        assert!(
            rel <= 8.0 * f64::EPSILON,
            "{name} = {got:e}, want {want:e} (rel {rel:e})"
        );
    }
}

/// Closed-form `mean`/`variance`, `None` where undefined (never NaN; `dist`
/// module docs), at parameters where each convention shows: `sd ≠ 1` (Normal
/// takes the standard deviation), `rate ≠ 1` (Gamma takes a rate), `σ ≠ 1`
/// (LogNormal), Weibull `k ≠ 1`. Truth: the closed forms; the Weibull (Γ)
/// and LogNormal (exp) values from mpmath (40 dps).
#[test]
fn continuous_moments() {
    type Row = (
        &'static str,
        Box<dyn Distribution>,
        Option<f64>,
        Option<f64>,
    );
    #[rustfmt::skip]
    let rows: [Row; 16] = [
        ("Normal(0.5, 2)", Box::new(Normal::new(0.5, 2.0).unwrap()), Some(0.5), Some(4.0)),
        ("StudentT(5)", Box::new(StudentT::new(5.0).unwrap()), Some(0.0), Some(5.0 / 3.0)),
        ("StudentT(2)", Box::new(StudentT::new(2.0).unwrap()), Some(0.0), None),
        ("StudentT(1)", Box::new(StudentT::new(1.0).unwrap()), None, None),
        ("ChiSquared(4)", Box::new(ChiSquared::new(4.0).unwrap()), Some(4.0), Some(8.0)),
        ("FisherF(5, 10)", Box::new(FisherF::new(5.0, 10.0).unwrap()), Some(1.25), Some(1.354_166_666_666_666_7)),
        ("FisherF(5, 4)", Box::new(FisherF::new(5.0, 4.0).unwrap()), Some(2.0), None),
        ("FisherF(5, 2)", Box::new(FisherF::new(5.0, 2.0).unwrap()), None, None),
        ("Uniform(2, 6)", Box::new(Uniform::new(2.0, 6.0).unwrap()), Some(4.0), Some(16.0 / 12.0)),
        ("Exponential(2)", Box::new(Exponential::new(2.0).unwrap()), Some(0.5), Some(0.25)),
        ("Cauchy(0, 1)", Box::new(Cauchy::new(0.0, 1.0).unwrap()), None, None),
        ("Weibull(1.5, 2)", Box::new(Weibull::new(1.5, 2.0).unwrap()), Some(1.805_490_585_901_867_3), Some(1.502_761_139_255_728)),
        ("LogNormal(0.5, 0.75)", Box::new(LogNormal::new(0.5, 0.75).unwrap()), Some(2.184_200_810_815_618), Some(3.602_164_306_159_661_8)),
        ("Gamma(3.5, 2)", Box::new(Gamma::new(3.5, 2.0).unwrap()), Some(1.75), Some(0.875)),
        ("Beta(2, 3)", Box::new(Beta::new(2.0, 3.0).unwrap()), Some(0.4), Some(0.04)),
        ("InverseGaussian(1.5, 2)", Box::new(InverseGaussian::new(1.5, 2.0).unwrap()), Some(1.5), Some(1.6875)),
    ];
    let mut fails = Vec::new();
    for (name, d, mean, var) in &rows {
        for (what, got, want) in [("mean", d.mean(), *mean), ("variance", d.variance(), *var)] {
            let ok = match (got, want) {
                (Some(g), Some(w)) if w == 0.0 => g == w,
                (Some(g), Some(w)) => rel_err(g, w) <= 4.0 * f64::EPSILON,
                _ => got == want,
            };
            if !ok {
                fails.push(format!("{name}.{what}() = {got:?}, want {want:?}"));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Moments that are ordinary numbers while their textbook formula leaves the f64
/// range on the way (`rate²`, `μ³`, `Γ(1 + 1/k)`, a variance under an sd).
#[test]
fn moments_at_range_edges() {
    let rows: Vec<(String, Vec<f64>, String, f64)> = load("dist_moments_extreme");
    let mut fails = Vec::new();
    for (name, a, m, want) in &rows {
        let got = moment(name, a, m);
        // The logs of the Weibull and LogNormal fallbacks reach 1500.
        if !got.is_some_and(|g| rel_err(g, *want) <= 5e-13) {
            fails.push(format!("{name}{a:?}.{m} = {got:?}, want {want:e}"));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
    // `2μ + σ²` is −∞ here while `μ + σ²` overflows upwards.
    assert_eq!(
        LogNormal::new(-1e308, 1.3e154).unwrap().variance(),
        Some(f64::INFINITY)
    );
}

/// Normal and Cauchy quantiles where the offset from the centre is above
/// f64::MAX and the quantile is not; mpmath at the exact f64 arguments.
#[test]
fn quantile_offset_overflows() {
    let n = Normal::new(-1.7e308, 1e308).unwrap();
    let m = Normal::new(1.7e308, 1e308).unwrap();
    let c = Cauchy::new(-1.7e308, 1e308).unwrap();
    for (what, got, want) in [
        (
            "normal quantile(0.99)",
            n.quantile(0.99),
            6.263478740408408e+307,
        ),
        ("normal isf(0.01)", n.isf(0.01), 6.263478740408412e+307),
        (
            "normal quantile(0.01)",
            m.quantile(0.01),
            -6.263478740408412e+307,
        ),
        (
            "cauchy quantile(0.8)",
            c.quantile(0.8),
            -3.23618079528826e+307,
        ),
        ("cauchy isf(0.2)", c.isf(0.2), -3.236180795288265e+307),
    ] {
        let got = got.unwrap();
        assert!(
            rel_err(got, want) <= 1e-14,
            "{what} = {got:e}, want {want:e}"
        );
    }
    assert_eq!(m.quantile(0.99), Ok(f64::INFINITY));
    assert_eq!(n.quantile(1.0), Ok(f64::INFINITY));
    assert_eq!(n.isf(1.0), Ok(f64::NEG_INFINITY));
}

#[test]
fn cauchy_density_offset_overflows() {
    // `x − loc` overflows (2e308): mpmath `scale/(π(scale² + (x − loc)²))`.
    let wide = Cauchy::new(-1e308, 1e308).unwrap();
    let pdf = wide.density(1e308);
    assert!(((pdf - 6.366_197_723_675_83e-310) / 6.366_197_723_675_83e-310).abs() < 1e-12);
    assert!((wide.log_density(1e308) + 711.950_376_440_449_5).abs() < 1e-12);
}

#[test]
fn cauchy_quartiles_exact() {
    // loc ± scale·tan(π/4) is exact; the quartile at loc ∓ scale is exactly 0.
    let left = Cauchy::new(-1.0, 1.0).unwrap();
    let right = Cauchy::new(1.0, 1.0).unwrap();
    assert_eq!(left.isf(0.25).unwrap(), 0.0);
    assert_eq!(left.quantile(0.75).unwrap(), 0.0);
    assert_eq!(right.quantile(0.25).unwrap(), 0.0);
    assert_eq!(right.isf(0.75).unwrap(), 0.0);
    assert_eq!(left.quantile(0.25).unwrap(), -2.0);
}

#[test]
fn uniform_width_overflows() {
    // `b − a` overflows (2e308): mpmath (50 dps) `1/(b − a)` and its log at
    // the exact f64 inputs; cdf and sf at the midpoint 0 are ½.
    let wide = Uniform::new(-1e308, 1e308).unwrap();
    assert_eq!(wide.cdf(0.0), 0.5);
    assert_eq!(wide.sf(0.0), 0.5);
    assert!(rel_err(wide.density(0.0), 5e-309) <= 4.0 * f64::EPSILON);
    let ln_w = 709.889_355_822_726;
    assert!((wide.log_density(0.0) + ln_w).abs() <= 4.0 * f64::EPSILON * ln_w);
    assert!((wide.entropy().unwrap() - ln_w).abs() <= 4.0 * f64::EPSILON * ln_w);
    // `a + b` and `(b − a)²` overflow while the mean and variance do not:
    // mpmath `(a + b)/2` and `(b − a)²/12` at the exact f64 inputs.
    let far = Uniform::new(1e308, 1.5e308).unwrap();
    assert!(rel_err(far.mean().unwrap(), 1.25e308) <= 4.0 * f64::EPSILON);
    let broad = Uniform::new(0.0, 2e154).unwrap();
    assert!(rel_err(broad.variance().unwrap(), 3.333_333_333_333_333_6e307) <= 4.0 * f64::EPSILON);
    {
        use commonstats::dist::Sampler;
        let mut rng = commonstats::rng::CommonStatsRng::new(7, 0);
        for _ in 0..100 {
            let x = wide.sample(&mut rng);
            assert!((-1e308..=1e308).contains(&x), "draw {x:e}");
        }
    }
}

#[test]
fn weibull_range_edges() {
    // Range edges the points of `tests/accuracy.rs` do not reach, truth from mpmath at the exact
    // f64 inputs: `(−ln q)^{1/k}` overflows for k < 1 while `scale·` it does
    // not, and `x/scale` leaves the normal range while `(x/scale)^k` does not.
    let rel = |got: f64, want: f64| ((got - want) / want).abs();
    let w = Weibull::new(0.01, 1e-100).unwrap();
    assert!(rel(w.isf(1e-300).unwrap(), 8.584_091_572_646_376e183) < 1e-12);
    let w = Weibull::new(0.001, 1e-300).unwrap();
    assert!(rel(w.quantile(0.9).unwrap(), 1.643_193_466_516_863e62) < 1e-12);
    let w = Weibull::new(0.01, 1e10).unwrap();
    assert!(rel(w.cdf(1e-312), 6.023_780_835_041_652e-4) < 1e-13);
    let w = Weibull::new(0.005, 1e-10).unwrap();
    assert!(rel(w.sf(1e300), 3.896_281_218_624_703e-16) < 1e-13);
}

#[test]
fn weibull_large_shape() {
    // mpmath at the exact f64 inputs: the shape must not multiply the rounding of x/λ.
    let w = Weibull::new(8_476_917_999.789_382, 1e-300).unwrap();
    let got = w.sf(1.000_000_000_722_459_9e-300);
    assert!(((got - 4.138_575_454_870_761_4e-199) / 4.138_575_454_870_761_4e-199).abs() < 1e-14);
    // z^k overflows: the density is 0, not NaN.
    let w = Weibull::new(f64::MAX, 1.0).unwrap();
    assert_eq!(w.log_density(1e10), f64::NEG_INFINITY);
    assert_eq!(w.density(1e10), 0.0);
}

#[test]
fn weibull_variance_no_cancellation() {
    // Γ(1 + 2t) − Γ(1 + t)², t = 1/k, mpmath at 50 digits (variance at λ = 1):
    //   from mpmath import mp, mpf, gamma, nstr
    //   mp.dps = 50
    //   for k in [1.5, 2, 3, 5, 10, 30, 100, 300, 1e3, 1e4, 1e6, 1e8]:
    //       t = 1/mpf(k); print(k, nstr(gamma(1 + 2*t) - gamma(1 + t)**2, 20))
    let truth = [
        (1.5, 0.375690284813932),
        (2.0, 0.2146018366025517),
        (3.0, 0.10533288486847872),
        (5.0, 0.044229977983117334),
        (10.0, 0.01310045507346831),
        (30.0, 0.0016817805002180167),
        (100.0, 0.00016030491620026111),
        (300.0, 1.8119107825345363e-05),
        (1000.0, 1.640642681484991e-06),
        (10000.0, 1.6445038762822376e-08),
        (1000000.0, 1.6449297637827162e-12),
        (100000000.0, 1.6449340238174553e-16),
    ];
    for (k, want) in truth {
        for scale in [1.0, 1e-150] {
            // λ = 1e-150 scales the variance by 1e-300; skip where that is subnormal.
            let want = want * scale * scale;
            if want < f64::MIN_POSITIVE {
                continue;
            }
            let got = Weibull::new(k, scale).unwrap().variance().unwrap();
            assert!(
                rel_err(got, want) <= 1e-14,
                "k = {k:e}, λ = {scale:e}: {got:e} vs {want:e}"
            );
        }
    }
    // Shape 1e160: t² is subnormal while λ²·d is finite (mpmath, (λ/k)²·ζ(2), 17 digits).
    let got = Weibull::new(1e160, 1e150).unwrap().variance().unwrap();
    assert!(
        rel_err(got, 1.644_934_066_848_226_4e-20) <= 1e-14,
        "{got:e}"
    );
    // λ = f64::MAX with shape 1e300: (λ/k)²·ζ(2).
    let got = Weibull::new(1e300, f64::MAX).unwrap().variance().unwrap();
    assert!(rel_err(got, 5.315_934_422_524_042_3e16) <= 1e-14, "{got:e}");
}

#[test]
fn beta_huge_equal_shapes_half_ulp() {
    // One ulp below ½ at huge equal shapes: x = ½ − 2⁻⁵⁴ lies ~50 standard
    // deviations (1/(2√(2a + 1))) below the mean at a = 1e35, so the sf is 1
    // to f64 resolution and the cdf below the f64 range (normal limit).
    for a in [1e35, 1e90] {
        let d = Beta::new(a, a).unwrap();
        assert_eq!(d.sf(0.499_999_999_999_999_94), 1.0);
        assert_eq!(d.cdf(0.499_999_999_999_999_94), 0.0);
    }
}

#[test]
fn beta_and_fisherf_tiny_shape_log_density() {
    // At a tiny first shape `−ln B ≈ ln a` and `(a − 1)·ln x` are each ~700
    // and cancel to an O(1) log density; Beta's density falls back to `exp`
    // of it there. mpmath (50 dps) at the exact f64 inputs:
    // `(a−1)·ln x + (b−1)·ln(1−x) − ln B(a, b)` for Beta, and
    // `a·ln(m/n) + (a−1)·ln x − (a+b)·ln(1 + m·x/n) − ln B(a, b)`,
    // `a, b = m/2, n/2`, for F(m, n).
    let tol = 4.0 * f64::EPSILON;
    {
        let (a, b, x, pdf, ln_pdf) = (1e-300, 0.5, 3e-300, 1.0 / 3.0, -1.098_612_288_668_109_8);
        let d = Beta::new(a, b).unwrap();
        let (got, ln_got) = (d.density(x), d.log_density(x));
        assert!(
            rel_err(got, pdf) <= tol && (ln_got - ln_pdf).abs() <= tol * ln_pdf.abs().max(1.0),
            "Beta({a:e}, {b}) at {x:e}: density {got}, log {ln_got}; want {pdf}, {ln_pdf}"
        );
    }
    {
        let (m, n, x, ln_pdf) = (2e-300, 1.0, 3e-300, -1.098_612_288_668_109_8);
        let got = FisherF::new(m, n).unwrap().log_density(x);
        assert!(
            (got - ln_pdf).abs() <= tol * ln_pdf.abs().max(1.0),
            "F({m:e}, {n}).log_density({x:e}) = {got}, want {ln_pdf}"
        );
    }
}

#[test]
fn inversegaussian_large_shape_ratio() {
    // λ/μ ≥ 355: e^{2λ/μ} overflows and Φ(−b) underflows on their own, while
    // their product is O(1) near x = μ. mpmath (60 dps):
    // ncdf(a) + exp(2λ/μ)·ncdf(−b), a,b = √(λ/x)(x/μ ∓ 1).
    let cases = [
        (
            1.0,
            1e3,
            0.95,
            0.054_069_920_566_546_78,
            0.945_930_079_433_453_2,
        ),
        (
            1.0,
            1e3,
            1.0,
            0.506_306_255_528_466_6,
            0.493_693_744_471_533_3,
        ),
        (
            1.0,
            1e3,
            1.05,
            0.940_505_689_455_142_1,
            0.059_494_310_544_857_83,
        ),
        (
            1.0,
            1e5,
            1.0,
            0.500_630_781_553_559,
            0.499_369_218_446_440_94,
        ),
        (
            1.0,
            1e5,
            1.005,
            0.942_807_177_916_371_7,
            0.057_192_822_083_628_33,
        ),
    ];
    for (mu, lam, x, cdf, sf) in cases {
        let d = InverseGaussian::new(mu, lam).unwrap();
        let (c, s) = (d.cdf(x), d.sf(x));
        assert!(
            ((c - cdf) / cdf).abs() < 1e-13,
            "IG({mu},{lam}).cdf({x}) = {c:e}, want {cdf:e}"
        );
        assert!(
            ((s - sf) / sf).abs() < 1e-13,
            "IG({mu},{lam}).sf({x}) = {s:e}, want {sf:e}"
        );
        let q = d.quantile(cdf).unwrap();
        assert!(
            ((q - x) / x).abs() < 1e-13,
            "IG({mu},{lam}).quantile({cdf:e}) = {q:e}, want {x:e}"
        );
    }
}

#[test]
fn studentt_near_median() {
    // Quantiles within 1e-8..1e-15 of p = ½: solved on the central mass
    // `P(0 < X < x) = |p − ½|`, which a residual on the near-½ tail cannot
    // resolve. mpmath (80 dps): root x of
    // betainc(½, df/2, 0, x²/(df + x²), regularized=True)/2 = |p − ½|,
    // with p the f64 argument.
    for (df, p, want) in [
        (3.0, 0.5 + 1e-8, 2.720_699_060_022_185e-8),
        (3.0, 0.5 + 1e-12, 2.720_638_859_808_488_5e-12),
        (3.0, 0.5 - 1e-12, -2.720_638_859_808_488_5e-12),
        (1.0, 0.5 + 1e-12, 3.141_523_156_156_375e-12),
        (2.0, 0.5 - 1e-8, -2.828_427_123_257_431_5e-8),
        (7.0, 0.5 + 1e-15, 2.595_384_183_213_906e-15),
    ] {
        let t = StudentT::new(df).unwrap();
        let x = t.quantile(p).unwrap();
        let rel = rel_err(x, want);
        assert!(
            rel < 1e-14,
            "t({df}).quantile({p:e}) = {x:e}, want {want:e} (rel {rel:e})"
        );
    }
    // cdf(x) − ½ for tiny x keeps full relative precision: the central form
    // `½·I_{x²/(df+x²)}(½, df/2)` rather than `1 − ½·I_{df/(df+x²)}(df/2, ½)`.
    // mpmath (80 dps): betainc(½, df/2, 0, x²/(df + x²), regularized=True)/2.
    for (df, x, central) in [
        (7.0, 1e-5, 3.849_914_508_249_342e-6),
        (7.0, 1e-10, 3.849_914_508_322_673e-11),
        (3.0, 1e-10, 3.675_525_969_478_613_8e-11),
    ] {
        let t = StudentT::new(df).unwrap();
        // `cdf − ½` is exact in f64 (Sterbenz), so this is cdf's own error.
        let got = t.cdf(x) - 0.5;
        assert!(
            (got - central).abs() < 1.2e-16,
            "t({df}): cdf(x) − ½ = {got:e}, want {central:e} at x = {x:e}"
        );
    }
}

#[test]
fn studentt_deep_tail_isf() {
    // The tail is a power law, `sf ∝ x^{−df}`; Newton on the raw sf stalls
    // decades below these roots. mpmath (80 dps): root x of
    // betainc(df/2, ½, 0, df/(df + x²), regularized=True)/2 = q.
    for (df, q, want) in [
        (3.0, 1e-50, 4.795_275_720_469_223e16),
        (7.0, 1e-50, 2.791_391_448_336_578_6e7),
        (0.5, 1e-50, 1.028_491_156_316_34e99),
        // Subnormal q: the far-tail leading term keeps full precision.
        (2.0, 1e-320, 7.071_107_172_647_215e159),
        // True root 3.183e319 exceeds f64::MAX.
        (1.0, 1e-320, f64::INFINITY),
    ] {
        let t = StudentT::new(df).unwrap();
        let x = t.isf(q).unwrap();
        let rel = rel_err(x, want);
        assert!(
            rel < 1e-13,
            "t({df}).isf({q:e}) = {x:e}, want {want:e} (rel {rel:e})"
        );
    }
}

#[test]
fn fisherf_deep_upper_tail_isf() {
    // The upper tail is a power law, `sf ∝ x^{−dfd/2}`; Newton on the raw sf
    // grows x by ~(1 + 2/dfd) per step and stalls decades below these roots.
    // mpmath (80 dps): root x of
    // betainc(dfd/2, dfn/2, 0, dfd/(dfd + dfn·x), regularized=True) = q.
    for (dfn, dfd, q, want, tol) in [
        (1.0, 10.0, 1e-100, 7.554_750_338_964_087e20, 1e-13),
        (3.0, 10.0, 1e-100, 4.067_966_793_383_849e20, 1e-13),
        (1.0, 0.5, 1e-30, 1.692_470_493_793_475e119, 1e-13),
        (3.0, 1e6, 1e-200, 309.282_243_628_885_1, 1e-13),
        // Subnormal q: the far-tail leading term keeps full precision.
        (3.0, 7.0, 1e-320, 7.969_169_013_835_32e91, 1e-13),
        // True root 1.617e999 exceeds f64::MAX.
        (50.0, 0.2, 1e-100, f64::INFINITY, 0.0),
    ] {
        let f = FisherF::new(dfn, dfd).unwrap();
        let x = f.isf(q).unwrap();
        let rel = rel_err(x, want);
        assert!(
            rel <= tol,
            "F({dfn}, {dfd}).isf({q:e}) = {x:e}, want {want:e} (rel {rel:e})"
        );
    }
}

#[test]
fn gamma_family_deep_upper_tail_isf() {
    // In the exponential tail `sf/pdf → 1/β`, so Newton on the raw sf moves x
    // by ~1/β per step and exhausts its iterations short of these roots.
    // mpmath (80 dps): root x of gammainc(α, β·x, inf, regularized=True) = q,
    // with χ²(k) as α = k/2, β = ½.
    for (k, q, want, tol) in [
        (1.0, 1e-300, 1_373.872_631_222_394_1, 1e-13),
        (3.0, 1e-300, 1_388.336_773_854_685_8, 1e-13),
        (100.0, 1e-100, 752.877_564_727_371_8, 1e-13),
        (0.2, 1e-100, 446.269_581_339_238_4, 1e-13),
        (3.0, 1e-320, 1_480.504_386_712_137_2, 1e-13),
    ] {
        let c = ChiSquared::new(k).unwrap();
        let x = c.isf(q).unwrap();
        let rel = rel_err(x, want);
        assert!(
            rel < tol,
            "chi2({k}).isf({q:e}) = {x:e}, want {want:e} (rel {rel:e})"
        );
    }
    for (shape, rate, q, want, tol) in [
        (2.5, 1.5, 1e-300, 466.880_195_217_675_6, 1e-13),
        (0.1, 1.0, 1e-100, 223.134_790_669_619_2, 1e-13),
        (50.0, 2.0, 1e-100, 188.219_391_181_842_94, 1e-13),
        (2.5, 1.5, 1e-320, 497.645_063_414_246_1, 1e-13),
    ] {
        let g = Gamma::new(shape, rate).unwrap();
        let x = g.isf(q).unwrap();
        let rel = rel_err(x, want);
        assert!(
            rel < tol,
            "Gamma({shape},{rate}).isf({q:e}) = {x:e}, want {want:e} (rel {rel:e})"
        );
    }
}

#[test]
fn inversegaussian_sf_far_tail() {
    // Far above the mean (and anywhere when λ/x is tiny) the two terms of
    // `Φ(−a) − e^{2λ/μ}Φ(−b)` agree to many digits. mpmath (80 dps):
    // ncdf(−a) − exp(2λ/μ)·ncdf(−b), a,b = √(λ/x)(x/μ ∓ 1).
    for (mu, lam, x, want, tol) in [
        (3.0, 3e-8, 3e11, 1.792_258_963_843_412e-230, 1e-12),
        (3.0, 1e-8, 9.28e11, 1.001_540_245_188_323_8e-237, 1e-12),
        (1.0, 1e-8, 0.5, 1.128_279_177_437_988_4e-4, 1e-13),
        (1.0, 1e-4, 1e6, 1.495_061_549_524_409_7e-29, 1e-13),
        (1.0, 0.01, 5.623e4, 4.754_824_052_258_475e-129, 1e-12),
        (1.0, 1.333, 1000.0, 2.883_390_506_582_948e-294, 1e-12),
        (1.5, 2.0, 60.0, 2.536_655_534_835_458_4e-14, 1e-13),
    ] {
        let d = InverseGaussian::new(mu, lam).unwrap();
        let s = d.sf(x);
        let rel = rel_err(s, want);
        assert!(
            rel < tol,
            "IG({mu},{lam}).sf({x:e}) = {s:e}, want {want:e} (rel {rel:e})"
        );
    }
    // isf in the same regime, which needs the series form of the sf.
    // mpmath (80 dps): root of ln sf(x) = ln q.
    for (mu, lam, q, want) in [
        (3.0, 1e-8, 1e-237, 9.280_027_622_870_783e11),
        (1.5, 2.0, 1e-296, 1_512.342_174_990_797_7),
        (1.0, 1e-4, 1e-100, 4_234_853.455_948_873),
        // Newton on the raw sf exhausts its iterations far from the root.
        (1.5, 2.0, 1e-50, 243.985_082_797_044_84),
        (1.5, 2.0, 1e-100, 500.620_404_686_735_1),
        (1.5, 2.0, 1e-200, 1_016.322_095_252_721_8),
    ] {
        let d = InverseGaussian::new(mu, lam).unwrap();
        let x = d.isf(q).unwrap();
        let rel = rel_err(x, want);
        assert!(
            rel < 1e-13,
            "IG({mu},{lam}).isf({q:e}) = {x:e}, want {want:e} (rel {rel:e})"
        );
    }
}

#[test]
fn inversegaussian_isf_subnormal_target() {
    // Targets in the subnormal range, where `ln` of the subnormal sf keeps
    // only its remaining bits (11 at 1e-320, one at 5e-324) and moved the
    // root by up to 2e-4; the residual is `ln sf` in log form instead. Both
    // branches of the sf: the `erfcx_drop` series (far above the mean) and
    // the direct difference (IG(1, 1000), root at 3.1μ). mpmath (80 dps):
    // root x of ln(ncdf(−a) − exp(2λ/μ)·ncdf(−b)) = ln q,
    // a,b = √(λ/x)(x/μ ∓ 1), at the f64 target.
    for (mu, lam, q, want) in [
        (1.0, 1.0, 1e-320, 1_453.353_207_301_504_9),
        (1.0, 1.0, 5e-324, 1_468.547_717_408_359_4),
        (0.1, 10.0, 5e-324, 1.669_391_624_436_161_5),
        (0.1, 10.0, 1e-320, 1.654_138_361_698_073_4),
        (10.0, 0.5, 1e-320, 289_095.740_889_310_4),
        (1.0, 1000.0, 1e-320, 3.145_114_903_191_708_5),
        (1.0, 1e-4, 1e-322, 14_421_907.098_713_502),
        (1.5, 2.0, 1e-315, 1_610.565_707_871_03),
    ] {
        let x = InverseGaussian::new(mu, lam).unwrap().isf(q).unwrap();
        let rel = rel_err(x, want);
        assert!(
            rel < 1e-14,
            "IG({mu},{lam}).isf({q:e}) = {x:e}, want {want:e} (rel {rel:e})"
        );
    }
}

#[test]
fn studentt_far_tail_cdf() {
    // Far tail through `beta_reg`'s `pow` prefactor; the exponential of the
    // tail's log carries `|ln tail|·ε` ≈ 1e-13 here. mpmath (80 dps; 420 dps
    // for the last four): betainc(df/2, ½, 0, df/(df + x²), regularized=True)/2
    // at the exact f64 inputs.
    for (df, x, want) in [
        (
            6.364_579_744_547_293,
            -8.603_397_272_219_453e36,
            4.636_713_642_169_218e-234,
        ),
        (
            10.0,
            -1.409_189_240_017_328_3e19,
            3.984_532_781_319_698e-188,
        ),
        (0.5, -1e20, 3.207_009_754_142_229e-11),
        (3.0, -1e10, 1.102_657_790_843_584e-30),
        (20.0, -40.0, 7.287_348_277_155_382e-21),
    ] {
        let t = StudentT::new(df).unwrap();
        let (got, rel) = (t.cdf(x), rel_err(t.cdf(x), want));
        assert!(
            rel < 2e-15,
            "t({df}).cdf({x:e}) = {got:e}, want {want:e} (rel {rel:e})"
        );
    }
}

#[test]
fn quantile_from_a_far_seed() {
    // Seeds far from the root, where an unbracketed Newton step overshoots:
    // left to where `sf ≈ 1` and the pdf is tiny, so the next step is scaled
    // by e^{100} and more, or right from a Wilson–Hilferty seed on a convex
    // cdf, to where the pdf underflows. mpmath (80 dps), root of
    // ln cdf(x) = ln p (quantile) or ln sf(x) = ln q (isf), with
    // `ncdf(a) + exp(2λ/μ)·ncdf(−b)` for the inverse Gaussian,
    // `gammainc(α, 0, β·x, regularized=True)` for χ²(k) = Gamma(k/2, ½), and
    // `betainc(dfn/2, dfd/2, 0, dfn·x/(dfd + dfn·x), regularized=True)` for F.
    let ig = |mu, lam| InverseGaussian::new(mu, lam).unwrap();
    let chi2 = |k| ChiSquared::new(k).unwrap();
    let gamma = |shape, rate| Gamma::new(shape, rate).unwrap();
    for (name, got, want, tol) in [
        (
            "IG(1, 0.2141).quantile(0.5229)",
            ig(1.0, 0.214_116_385_443_299_56)
                .quantile(0.522_941_277_923_908_8)
                .unwrap(),
            0.342_529_463_394_331_7,
            1e-13,
        ),
        (
            "IG(1, 0.01).isf(0.4661)",
            ig(1.0, 0.01).isf(0.4661).unwrap(),
            0.025_185_302_605_733_32,
            1e-13,
        ),
        (
            "IG(5.05e9, 2.22e6).quantile(0.3306)",
            ig(5_047_896_608.750_66, 2_217_993.207_577_607_6)
                .quantile(0.330_639_472_100_096_5)
                .unwrap(),
            2_342_224.130_774_897,
            1e-13,
        ),
        (
            "chi2(10).quantile(1e-10)",
            chi2(10.0).quantile(1e-10).unwrap(),
            0.052_331_065_631_905_41,
            1e-13,
        ),
        (
            "chi2(8).quantile(1e-8)",
            chi2(8.0).quantile(1e-8).unwrap(),
            0.044_464_473_804_344_58,
            1e-13,
        ),
        (
            "Gamma(4, 1).quantile(1e-8)",
            gamma(4.0, 1.0).quantile(1e-8).unwrap(),
            0.022_232_236_902_172_29,
            1e-13,
        ),
        // Subnormal p: the residual is formed by `ln_gamma_p`, not `ln` of the
        // subnormal cdf.
        (
            "Gamma(167.13, 0.001698).quantile(8.48e-319)",
            gamma(167.131_937_810_957_23, 0.001_698_018_214_829_785)
                .quantile(8.47827e-319)
                .unwrap(),
            464.281_507_770_697_6,
            1e-13,
        ),
        (
            "F(4.658, 270.35).isf(0.99999321)",
            FisherF::new(4.657_910_808_899_677, 270.351_318_892_045_2)
                .unwrap()
                .isf(0.999_993_208_375_889_8)
                .unwrap(),
            0.004_005_016_983_706_388,
            1e-13,
        ),
        // Seed μ = 1 + ulp: the open-bracket jump to 1 is a 2e-16 step there,
        // which must not count as convergence.
        (
            "IG(1, 0.01).quantile(0.5)",
            ig(1.0, 0.01).quantile(0.5).unwrap(),
            0.021_480_463_915_113_43,
            1e-13,
        ),
        // Shape ~8500 near the median, where a fixed 200-term cap on the
        // `gamma_p` series makes the cdf jump at `x = a + 1`.
        (
            "Gamma(8547.98, 0.4366).quantile(0.4944)",
            gamma(8_547.975_048_175_393, 0.436_554_704_228_919_4)
                .quantile(0.494_375_134_658_852_86)
                .unwrap(),
            19_576.786_412_114_575,
            1e-14,
        ),
    ] {
        let rel = rel_err(got, want);
        assert!(rel < tol, "{name} = {got:e}, want {want:e} (rel {rel:e})");
    }
}

#[test]
fn fisherf_small_df_cdf_sf() {
    // `dfd/(dfd + dfn·x)` rounds to 1 when `dfn·x ≪ dfd` (and `dfn·x/(dfd +
    // dfn·x)` when `dfn·x ≫ dfd`), so only the side with the small `beta_reg`
    // argument keeps the mass. mpmath (80 dps): betainc(dfn/2, dfd/2, 0, y) with
    // y = dfn·x/(dfd + dfn·x), its complement from betainc(dfd/2, dfn/2, 0, 1 − y).
    let f = FisherF::new(0.01, 10.0).unwrap();
    let s = f.sf(4.780_051_509_317_061e-36);
    let rel = rel_err(s, 0.35);
    assert!(
        rel < 1e-13,
        "F(0.01, 10).sf(4.78e-36) = {s:e} (rel {rel:e})"
    );
    let c = FisherF::new(10.0, 0.01).unwrap().cdf(2.09e35);
    let rel = rel_err(c, 0.349_996_848_452_525_94);
    assert!(
        rel < 1e-13,
        "F(10, 0.01).cdf(2.09e35) = {c:e} (rel {rel:e})"
    );
    // Quantiles in that regime. The lower tail `cdf ∝ x^{dfn/2}` scales the
    // relative error of cdf by 2/dfn in x (~3e-14 measured at dfn = 0.028).
    for (dfn, dfd, p, want, tol) in [
        (0.01, 10.0, 0.65, 4.780_051_509_317_061e-36, 1e-11),
        (0.02, 10.0, 0.65, 1.226_308_950_480_960_7e-17, 1e-11),
        (
            0.027_707_343_446_009_405,
            1_457.136_944_921_265_5,
            0.568_001_459_034_916_2,
            7.606_098_723_684_63e-17,
            1e-13,
        ),
    ] {
        let x = FisherF::new(dfn, dfd).unwrap().quantile(p).unwrap();
        let rel = rel_err(x, want);
        assert!(
            rel < tol,
            "F({dfn}, {dfd}).quantile({p}) = {x:e}, want {want:e} (rel {rel:e})"
        );
    }
}

#[test]
fn fisherf_isf_small_numerator_df() {
    // At the root `dfn·x ≪ dfd`, where `dfd/(dfd + dfn·x)` sits within 1e-4 of
    // 1; the cdf side keeps the mass. mpmath (80 dps): root x of
    // betainc(dfd/2, dfn/2, 0, dfd/(dfd + dfn·x), regularized=True) = q.
    let f = FisherF::new(0.1, 10.0).unwrap();
    let want = 0.010_290_585_698_260_792;
    for (name, got) in [
        ("isf(0.3)", f.isf(0.3).unwrap()),
        ("quantile(0.7)", f.quantile(0.7).unwrap()),
    ] {
        let rel = rel_err(got, want);
        assert!(
            rel < 1e-13,
            "F(0.1, 10).{name} = {got:e}, want {want:e} (rel {rel:e})"
        );
    }
}

#[test]
fn fisherf_tiny_df_far_tail() {
    // The leading-term tail `ln I = a·ln y − ln(a·B(a, b))` at `a = df/2 ≪ 1`,
    // where `ln I` is `O(a)` and the mass on the other side is `−expm1(ln I)`.
    // `ln(a·B)` formed as `ln a + ln B` rounds to 0 there (sf −0, ln sf −∞).
    // b = 2.5 takes the shift to 8 before `algdiv`, b = 50 `algdiv` directly;
    // F(5, 1e-20) is the mirror through `ln_sf`; at b = 5e299 `algdiv`'s
    // `a/b` is subnormal. The tolerance covers the rounding of the three logs
    // forming `ln y` (~700·ε absolute each, a few ε relative in `a·ln y`).
    // mpmath (800 dps, unchanged at 1400): betainc(dfn/2, dfd/2, 0, y) at the
    // exact f64 inputs, y = dfn·x/(dfd + dfn·x), and its complement.
    let f = |dfn, dfd| FisherF::new(dfn, dfd).unwrap();
    for (name, got, want) in [
        (
            "F(1e-20, 5).sf(1e-300)",
            f(1e-20, 5.0).sf(1e-300),
            3.685_781_476_824_91e-18,
        ),
        (
            "F(1e-20, 5).ln_sf(1e-300)",
            f(1e-20, 5.0).ln_sf(1e-300),
            -40.142_049_101_040_435,
        ),
        (
            "F(1e-300, 5).sf(1e-300)",
            f(1e-300, 5.0).sf(1e-300),
            6.909_400_607_016_574e-298,
        ),
        (
            "F(1e-20, 100).sf(1e-300)",
            f(1e-20, 100.0).sf(1e-300),
            3.684_765_973_028_766_6e-18,
        ),
        (
            "F(5, 1e-20).cdf(1e300)",
            f(5.0, 1e-20).cdf(1e300),
            3.685_781_476_824_91e-18,
        ),
        (
            "F(1e-20, 1e300).sf(1)",
            f(1e-20, 1e300).sf(1.0),
            2.308_381_668_776_966_3e-19,
        ),
        // `dfn·x/dfd` just above the smallest normal, where `shape·z` underflows
        // in the kernel's `bgrat` and `1 − I` would give 2.2e-16 or 1.1e-16.
        (
            "F(1e-20, 5).sf(1.12e-287)",
            f(1e-20, 5.0).sf(1.12e-287),
            3.535_546_802_353_762e-18,
        ),
        (
            "F(1e-20, 5).ln_sf(1.12e-287)",
            f(1e-20, 5.0).ln_sf(1.12e-287),
            -40.183_663_704_086_64,
        ),
        (
            "F(1e-300, 15.99).sf(3.56e-7)",
            f(1e-300, 15.99).sf(3.56e-7),
            3.529_018_176_473_564_3e-298,
        ),
        (
            "F(1e-100, 16).ln_sf(3.56e-207)",
            f(1e-100, 16.0).ln_sf(3.56e-207),
            -224.392_319_475_815_24,
        ),
        // `y = dfn·x/(dfd + dfn·x)` subnormal (2.2e-308): from `exp(log_density)`
        // the density kept only `|ln f|·ε` (r 130 to 230). Truth from mpmath
        // (60 digits).
        (
            "F(1e-20, 5).pdf(1.1014115599610647e-287)",
            f(1e-20, 5.0).density(1.101_411_559_961_064_7e-287),
            4.539_629_128_440_191_4e266,
        ),
    ] {
        let rel = rel_err(got, want);
        assert!(rel < 1e-14, "{name} = {got:e}, want {want:e} (rel {rel:e})");
    }
}

#[test]
fn ln_tails_far() {
    // ln cdf / ln sf where the small tail is near or below the f64 range
    // (a log near −690 is a tail near 1e-300; below −745 the tail
    // underflows), and the complement side, a log near −1e-300, from
    // `log1p(−tail)`. Truth: the reference values (loc 0 and scale 1 except
    // where the constructor takes them). Tolerance
    // 1e-14 relative, or 1e-12 where the small tail's sensitivity to `x`
    // is large: `|d ln Φ(−z)/d ln x| ≈ z² ≈ 1372` at z = 37, and more for the
    // log-normal and Weibull rows, so the rounding of the argument alone
    // moves the value past 1e-14.
    let rows: [(&str, f64, f64, f64); 33] = [
        (
            "N(0,1).ln_cdf(-37.05)",
            Normal::new(0.0, 1.0).unwrap().ln_cdf(-37.047_096_299_361_2),
            -690.775_527_898_213_8,
            1e-14,
        ),
        (
            "N(0,1).ln_sf(-37.05)",
            Normal::new(0.0, 1.0).unwrap().ln_sf(-37.047_096_299_361_2),
            -9.999_999_999_999_524e-301,
            1e-12,
        ),
        (
            "t(711.2).ln_cdf(-79.2)",
            StudentT::new(711.191_945_073_987_3)
                .unwrap()
                .ln_cdf(-79.246_888_127_359_85),
            -816.854_591_706_527,
            1e-14,
        ),
        (
            "t(529.6).ln_sf(98.8)",
            StudentT::new(529.608_099_088_378_7)
                .unwrap()
                .ln_sf(98.799_719_158_174_64),
            -789.672_853_341_534_5,
            1e-14,
        ),
        (
            "chi2(230).ln_cdf(5e-324)",
            ChiSquared::new(230.043_011_977_292_17)
                .unwrap()
                .ln_cdf(5e-324),
            -86_140.406_487_095_4,
            1e-14,
        ),
        (
            "chi2(11.3).ln_sf(1504.9)",
            ChiSquared::new(11.276_007_589_893_272)
                .unwrap()
                .ln_sf(1504.9),
            -725.906_806_613_474_4,
            1e-14,
        ),
        (
            "Beta(1e10,1e-10).ln_cdf(5e-324)",
            Beta::new(1e10, 1e-10).unwrap().ln_cdf(5e-324),
            -7_444_400_719_259.864,
            1e-14,
        ),
        (
            "Beta(1e-10,1e10).ln_sf(1-ε/2)",
            Beta::new(1e-10, 1e10)
                .unwrap()
                .ln_sf(0.999_999_999_999_999_9),
            -367_368_005_742.822_7,
            1e-14,
        ),
        (
            "LN(0,2.27).ln_cdf(5e-324)",
            LogNormal::new(0.0, 2.269_510_536_694_668_6)
                .unwrap()
                .ln_cdf(5e-324),
            -53_804.582_168_910_29,
            1e-14,
        ),
        (
            "LN(0,2.8e-10).ln_sf(1+1e-8)",
            LogNormal::new(0.0, 2.758_531_617_629_187e-10)
                .unwrap()
                .ln_sf(1.000_000_010_219_558_8),
            -690.775_535_191_225_9,
            1e-14,
        ),
        (
            "LN(0,2.8e-10).ln_cdf(1+1e-8)",
            LogNormal::new(0.0, 2.758_531_617_629_187e-10)
                .unwrap()
                .ln_cdf(1.000_000_010_219_558_8),
            -9.999_927_070_143_768e-301,
            1e-12,
        ),
        (
            "Weibull(131.4,1).ln_cdf(5e-324)",
            Weibull::new(131.414_736_261_175_28, 1.0)
                .unwrap()
                .ln_cdf(5e-324),
            -97_830.395_713_798_67,
            1e-14,
        ),
        (
            "Weibull(2.1e9,1).ln_sf(1+3e-9)",
            Weibull::new(2_099_103_720.108_546, 1.0)
                .unwrap()
                .ln_sf(1.000_000_003_114_574_6),
            -690.775_663_022_106_8,
            1e-14,
        ),
        (
            "Weibull(2.1e9,1).ln_cdf(1+3e-9)",
            Weibull::new(2_099_103_720.108_546, 1.0)
                .unwrap()
                .ln_cdf(1.000_000_003_114_574_6),
            -9.998_648_852_358_134e-301,
            1e-12,
        ),
        (
            "Exp(1).ln_cdf(5e-324)",
            Exponential::new(1.0).unwrap().ln_cdf(5e-324),
            -744.440_071_921_381_2,
            1e-14,
        ),
        (
            "Exp(1).ln_sf(690.8)",
            Exponential::new(1.0).unwrap().ln_sf(690.775_527_898_213_7),
            -690.775_527_898_213_7,
            1e-14,
        ),
        (
            "Exp(1).ln_cdf(690.8)",
            Exponential::new(1.0).unwrap().ln_cdf(690.775_527_898_213_7),
            -1.000_000_000_000_023_7e-300,
            1e-14,
        ),
        (
            "Cauchy(0,1).ln_cdf(-3.2e299)",
            Cauchy::new(0.0, 1.0)
                .unwrap()
                .ln_cdf(-3.183_098_861_837_906_6e299),
            -690.775_527_898_213_7,
            1e-14,
        ),
        (
            "Cauchy(0,1).ln_sf(-3.2e299)",
            Cauchy::new(0.0, 1.0)
                .unwrap()
                .ln_sf(-3.183_098_861_837_906_6e299),
            -1e-300,
            1e-14,
        ),
        (
            "Cauchy(-1.9e8,5.1e-26).ln_cdf(-1.6e274)",
            Cauchy::new(-185_789_175.539_806_04, 5.117_235_632_642_554e-26)
                .unwrap()
                .ln_cdf(-1.628_866_691_802_089_6e274),
            -690.775_527_898_213_7,
            1e-14,
        ),
        (
            "Cauchy(-1.9e8,5.1e-26).ln_sf(-1.6e274)",
            Cauchy::new(-185_789_175.539_806_04, 5.117_235_632_642_554e-26)
                .unwrap()
                .ln_sf(-1.628_866_691_802_089_6e274),
            -9.999_999_999_999_999e-301,
            1e-14,
        ),
        // `w = scale/|x − loc|` subnormal, and in the second row `x − loc`
        // overflows. mpmath (60 dps): ln(atan(scale/|x − loc|)/π) at the
        // exact f64 inputs.
        (
            "Cauchy(0,1e-300).ln_sf(1e10)",
            Cauchy::new(0.0, 1e-300).unwrap().ln_sf(1e10),
            -714.946_108_714_003_6,
            1e-14,
        ),
        (
            "Cauchy(1e308,1e-300).ln_cdf(-1e308)",
            Cauchy::new(1e308, 1e-300).unwrap().ln_cdf(-1e308),
            -1_401.809_613_606_789,
            1e-14,
        ),
        (
            "U(0,1).ln_cdf(5e-324)",
            Uniform::new(0.0, 1.0).unwrap().ln_cdf(5e-324),
            -744.440_071_921_381_2,
            1e-14,
        ),
        (
            "U(0,1000).ln_cdf(5e-324)",
            Uniform::new(0.0, 1000.0).unwrap().ln_cdf(5e-324),
            -751.347_827_200_363_4,
            1e-14,
        ),
        (
            "U(0,1).ln_sf(1-ε/2)",
            Uniform::new(0.0, 1.0)
                .unwrap()
                .ln_sf(0.999_999_999_999_999_9),
            -36.736_800_569_677_1,
            1e-14,
        ),
        (
            "U(0,1).ln_cdf(1-ε/2)",
            Uniform::new(0.0, 1.0)
                .unwrap()
                .ln_cdf(0.999_999_999_999_999_9),
            -1.110_223_024_625_156_5e-16,
            1e-14,
        ),
        (
            "Gamma(114.9,1).ln_cdf(5e-324)",
            Gamma::new(114.895_100_018_730_62, 1.0)
                .unwrap()
                .ln_cdf(5e-324),
            -85_965.977_694_286_37,
            1e-14,
        ),
        (
            "Gamma(7.9,1).ln_sf(752.45)",
            Gamma::new(7.9, 1.0).unwrap().ln_sf(752.45),
            -715.064_057_510_095_6,
            1e-14,
        ),
        // Subnormal `β·x`: `ln(1 − e^{ln cdf})` with the cdf's series.
        (
            "Gamma(114.9,1).ln_sf(5e-324)",
            Gamma::new(114.895_100_018_730_62, 1.0)
                .unwrap()
                .ln_sf(5e-324),
            0.0,
            1e-14,
        ),
        (
            "Exp(1).ln_sf(5e-324)",
            Exponential::new(1.0).unwrap().ln_sf(5e-324),
            -5e-324,
            1e-14,
        ),
        (
            "U(0,1).ln_sf(5e-324)",
            Uniform::new(0.0, 1.0).unwrap().ln_sf(5e-324),
            -5e-324,
            1e-14,
        ),
        (
            "t(529.6).ln_cdf(98.8)",
            StudentT::new(529.608_099_088_378_7)
                .unwrap()
                .ln_cdf(98.799_719_158_174_64),
            0.0,
            1e-14,
        ),
    ];
    for (name, got, want, tol) in rows {
        let ok = if want == 0.0 || want.abs() < f64::MIN_POSITIVE {
            got == want
        } else {
            rel_err(got, want) < tol
        };
        assert!(ok, "{name} = {got:e}, want {want:e}");
    }
}

#[test]
fn quantile_polish_only_where_it_lowers_the_residual() {
    // Relative error of the root, in ε (the error ratio r stays below 1 either
    // way, the parameters' own conditioning being far larger). The final
    // Newton step on the linear mass is kept only where it lowers
    // `|mass − p|`: taken regardless, it moved these roots by the mass's own
    // error over the slope. Truth from mpmath (60 digits);
    // the error the unchecked step left in each comment.
    //
    // Limit `2 + 4·A` ε, with `A = |p / (x·f(x))|` the relative error of the
    // root per relative error of the mass: the root is as accurate as a mass
    // good to 4 ulp allows, so the limit holds on any host math library
    // accurate to about an ulp; 2ε covers rounding the root and the truth.
    fn check(name: &str, got: f64, want: f64, p: f64, density: f64) {
        let tol = 2.0 + 4.0 * (p / (want * density)).abs();
        let rel = ((got - want) / want).abs() / f64::EPSILON;
        assert!(
            rel <= tol,
            "{name} = {got:e}, want {want:e} ({rel:.1}ε > {tol:.1}ε)"
        );
    }
    let f = |m, n| FisherF::new(m, n).unwrap();
    let ig = |m, l| InverseGaussian::new(m, l).unwrap();
    let beta = |a, b| Beta::new(a, b).unwrap();
    // Bulk, A = 102: 161ε, inside this row's limit, so the row checks
    // accuracy only; the rows below separate the two.
    let d = f(0.072_462_934_757_742_13, 0.019_634_664_094_859_61);
    let (q, want) = (0.064_649_105_052_420_48, 1.018_247_778_116_97e110);
    check(
        "F(0.0725, 0.0196).isf(0.0646)",
        d.isf(q).unwrap(),
        want,
        q,
        d.density(want),
    );
    // Spread √(μ/λ) = 9e-16, where the mass jumps between floats: 4e4 ulp.
    let d = ig(3.247_463_541_655_184_6e-22, 39_275_152_805.719_24);
    let (q, want) = (0.539_035_530_318_648_9, 3.247_463_541_655_184_6e-22);
    check(
        "IG(3.2e-22, 3.9e10).isf(0.539)",
        d.isf(q).unwrap(),
        want,
        q,
        d.density(want),
    );
    // F(16, 1e-100) at the cdf 1e-100, A = 2.2: a point the polish was
    // written for; the final step must keep it.
    let d = f(16.0, 1e-100);
    let (p, want) = (1e-100, 5.664_002_515_041_799e-100);
    check(
        "F(16, 1e-100).quantile(1e-100)",
        d.quantile(p).unwrap(),
        want,
        p,
        d.density(want),
    );
    // F(1e-300, 15.99) at the sf 1e-300, A = 2.2, likewise. The density there is
    // 2.5938479296424188e-600, below f64, so `p` and the density are both
    // scaled by 1e300 (only their ratio enters the limit).
    let d = f(1e-300, 15.99);
    let (q, want) = (1e-300, 1.765_614_139_177_161_2e299);
    check(
        "F(1e-300, 15.99).isf(1e-300)",
        d.isf(q).unwrap(),
        want,
        1.0,
        2.593_847_929_642_419e-300,
    );
    // Beta for a subnormal p, after `tail_newton`, whose residual is the
    // more precise here (the kernel's step: 184ε, 199ε, 19ε, 61ε).
    let p = 1.593_498_434e-314;
    for (a, b, want) in [
        (2.0, 0.5, 2.061_390_103_195_836_6e-157),
        (1.517, 0.5, 2.469_632_046_748_456_8e-207),
        (2.0, 0.0087, 1.905_680_901_832_207_4e-156),
        (5.24, 6.6e-18, 3.395_803_532_848_337e-57),
    ] {
        let d = beta(a, b);
        check(
            &format!("Beta({a}, {b}).quantile(1.59e-314)"),
            d.quantile(p).unwrap(),
            want,
            p,
            d.density(want),
        );
    }
    // Where the log density at the root is NaN or infinite the step is not
    // taken; unchecked it made these NaN, ±∞ or negative.
    for (name, got) in [
        (
            "IG(1e300, 1e-300).quantile(1e-300)",
            ig(1e300, 1e-300).quantile(1e-300),
        ),
        (
            "IG(1e300, 1e-300).quantile(1e-100)",
            ig(1e300, 1e-300).quantile(1e-100),
        ),
        (
            "IG(1e300, 1e-300).isf(1e-100)",
            ig(1e300, 1e-300).isf(1e-100),
        ),
        (
            "IG(f64::MAX, 1).quantile(1e-300)",
            ig(f64::MAX, 1.0).quantile(1e-300),
        ),
    ] {
        let x = got.unwrap();
        assert!(x.is_finite() && x > 0.0, "{name} = {x:e}");
    }
}

#[test]
fn steep_mass_roots() {
    // Truth and K from mpmath (60 digits).
    //
    // Inverse Gaussians of spread `√(μ/λ)` 1.7e-17 and 1.9e-16: neighbouring
    // floats at the root are 12 standard deviations apart (the cdf goes from
    // 2e-33 to 2e-127 in one ulp), so a Newton step of 1e-14 relative is ~20
    // ulp and far from converged; the solver stopped on that step size, 22ε
    // and 12ε off. The root is one of the two floats around it: within 2ε.
    let ig = |m, l| InverseGaussian::new(m, l).unwrap();
    for (name, got, want) in [
        (
            "IG(8.3e-34, 2.81).quantile(3.58e-109)",
            ig(8.298_021_952_687_533e-34, 2.807_395_033_125_542_4)
                .quantile(3.581_506_378_510_237_3e-109)
                .unwrap(),
            8.298_021_952_687_529e-34,
        ),
        (
            "IG(6.5e-34, 0.0179).quantile(2.07e-306)",
            ig(6.491_021_288_153_795e-34, 0.017_912_225_037_463_79)
                .quantile(2.066_980_244_294_14e-306)
                .unwrap(),
            6.491_021_288_153_748_5e-34,
        ),
    ] {
        let rel = ((got - want) / want).abs() / f64::EPSILON;
        assert!(rel <= 2.0, "{name} = {got:e}, want {want:e} ({rel:.1}ε)");
    }
}

#[test]
fn narrow_distribution_roots() {
    // Inverse Gaussian whose relative spread `√(μ/λ)` is 5e-26: every
    // quantile is the mean to within an ulp. The solver's
    // bisection stopped at a bracket 1e-14 wide, 26 to 32 ulp from the root.
    // Scored as `tests/accuracy.rs` scores its points (error within 10·ε·K);
    // truth and K from mpmath (60 digits).
    let ig = |m, l| InverseGaussian::new(m, l).unwrap();
    let narrow = ig(7.548_406_235_343_999e-47, 35_204.146_412_994_28);
    for (name, got, want, k) in [
        (
            "IG(7.5e-47, 35204).quantile(1e-200)",
            narrow.quantile(1e-200).unwrap(),
            7.548_406_235_343_999e-47,
            7.55e-47,
        ),
        (
            "IG(7.5e-47, 35204).isf(0.9)",
            narrow.isf(0.9).unwrap(),
            7.548_406_235_343_999e-47,
            7.55e-47,
        ),
    ] {
        let r = (got - want).abs() / (f64::EPSILON * k);
        assert!(r <= 10.0, "{name} = {got:e}, want {want:e} (r {r:.1})");
    }
}

#[test]
fn fisherf_subnormal_beta_argument() {
    // `y = dfn·x/(dfd + dfn·x)` (or `z = dfd/(dfd + dfn·x)`) subnormal or
    // underflowed, where the kernel's `y^{dfn/2}` would carry the lost bits
    // (6e-5 at F(0.01, 10).cdf(1e-320), 0 for a cdf of 1.7e-162 at
    // F(1, 10).cdf(5e-324)). F(0.01, 1e-20) at 1e-320 has a subnormal `dfn·x`
    // but a normal `y`; F(2, 1e20) at 1e-300 a normal `dfn·x` but a subnormal
    // `y`. mpmath (80 dps): betainc(dfn/2, dfd/2, 0, y) and
    // betainc(dfd/2, dfn/2, 0, z), regularized, with y and z formed exactly
    // from the f64 inputs; the other side as 1 minus it.
    let f = |dfn, dfd| FisherF::new(dfn, dfd).unwrap();
    for (name, got, want, tol) in [
        (
            "F(0.01, 10).cdf(1e-320)",
            f(0.01, 10.0).cdf(1e-320),
            0.024_519_757_436_939_554,
            1e-14,
        ),
        (
            "F(0.01, 10).cdf(5e-324)",
            f(0.01, 10.0).cdf(5e-324),
            0.023_603_973_426_974_418,
            1e-14,
        ),
        (
            "F(1, 10).cdf(5e-324)",
            f(1.0, 10.0).cdf(5e-324),
            1.729_788_129_916_989e-162,
            1e-13,
        ),
        (
            "F(0.5, 3).cdf(1e-320)",
            f(0.5, 3.0).cdf(1e-320),
            7.310_381_019_864_344e-81,
            1e-13,
        ),
        (
            "F(0.01, 1e-20).cdf(1e-320)",
            f(0.01, 1e-20).cdf(1e-320),
            3.090_295_260_494_165e-20,
            1e-14,
        ),
        (
            "F(2, 1e20).cdf(1e-300)",
            f(2.0, 1e20).cdf(1e-300),
            1e-300,
            1e-13,
        ),
        (
            "F(0.001, 0.001).sf(1e-320)",
            f(0.001, 0.001).sf(1e-320),
            0.654_084_374_317_850_2,
            1e-14,
        ),
        (
            "F(1e10, 0.02).sf(1.7e308)",
            f(1e10, 0.02).sf(1.7e308),
            7.946_333_355_492_124e-4,
            1e-13,
        ),
        (
            "F(1e20, 1).sf(1e303)",
            f(1e20, 1.0).sf(1e303),
            2.523_132_522_020_16e-152,
            1e-13,
        ),
        (
            "F(10, 0.001).sf(1e308)",
            f(10.0, 0.001).sf(1e308),
            0.698_959_984_098_350_5,
            1e-14,
        ),
        // The χ² limit at a huge dfd, where `y` is subnormal and the leading
        // term of its series is not enough: mpmath, `P(dfn/2, dfn·x/2)`.
        (
            "F(4, 1.7e308).cdf(1e-16)",
            f(4.0, 1.7e308).cdf(1e-16),
            1.999_999_999_999_999_6e-32,
            1e-14,
        ),
        (
            "F(0.1, 1e300).ln_cdf(1e-14)",
            f(0.1, 1e300).ln_cdf(1e-14),
            -1.734_743_106_271_271_4,
            1e-14,
        ),
        // Both dfs huge, where that limit does not hold (mpmath).
        (
            "F(1e300, 1e300).ln_cdf(1e-310)",
            f(1e300, 1e300).ln_cdf(1e-310),
            -3.562_075_422_335_172e302,
            1e-14,
        ),
        (
            "F(1e305, 1e300).ln_cdf(1e-315)",
            f(1e305, 1e300).ln_cdf(1e-315),
            -3.569_006_268_501_839e307,
            1e-14,
        ),
        (
            "F(1e303, 1e300).ln_sf(1e306)",
            f(1e303, 1e300).ln_sf(1e306),
            -3.517_952_693_113_807e302,
            1e-14,
        ),
    ] {
        let rel = rel_err(got, want);
        assert!(rel < tol, "{name} = {got:e}, want {want:e} (rel {rel:e})");
    }
    // The quantile inverts the same log form: at the f64 cdf of a subnormal
    // `x` it returns `x` to within one subnormal step (the root moves by
    // 2/dfn times the relative error of p, far below that step).
    for (dfn, dfd, x) in [
        (0.01, 10.0, 1e-320),
        (0.01, 10.0, 5e-324),
        (0.5, 3.0, 1e-320),
        (1.0, 10.0, 1e-322),
    ] {
        let d = f(dfn, dfd);
        let got = d.quantile(d.cdf(x)).unwrap();
        assert!(
            (got - x).abs() <= 5e-324,
            "F({dfn}, {dfd}).quantile(cdf({x:e})) = {got:e}"
        );
    }
}

#[test]
fn ln_tails_huge_df() {
    // A shape past 1.3e154 (`bfrac`'s first step squares it) and, for the t,
    // `x²` past f64::MAX. Reference: mpmath at 60 digits,
    // `ln I_z(a, b) = a·ln z + b·ln(1 − z) − ln(a·B(a, b)) + ln ₂F₁(a + b, 1; a + 1; z)`
    // on the exact f64 inputs, with `z = df/(df + x²)` for the t and
    // `dfd/(dfd + dfn·x)` for F.
    for (name, got, want) in [
        (
            "t(1e200).ln_sf(1e141)",
            StudentT::new(1e200).unwrap().ln_sf(1e141),
            -9.440_598_881_275_587e201,
        ),
        (
            "t(1e200).ln_cdf(-1e141)",
            StudentT::new(1e200).unwrap().ln_cdf(-1e141),
            -9.440_598_881_275_587e201,
        ),
        (
            "t(1e300).ln_sf(1e191)",
            StudentT::new(1e300).unwrap().ln_sf(1e191),
            -9.440_598_881_275_588e301,
        ),
        (
            "F(1, 1e300).ln_sf(1e300)",
            FisherF::new(1.0, 1e300).unwrap().ln_sf(1e300),
            -3.465_735_902_799_727e299,
        ),
    ] {
        let rel = rel_err(got, want);
        assert!(rel < 1e-14, "{name} = {got:e}, want {want:e} (rel {rel:e})");
    }
}

#[test]
fn fisherf_large_df() {
    // log density at large df, where `a·ln(dfn/dfd) + (a − 1)·ln x −
    // (a + b)·ln(1 + dfn·x/dfd) − ln B` cancels terms of size `dfn·ln` (2e5
    // absolute at dfn = 1e20, 1e-5 at 1e10). mpmath (120 dps): that sum with
    // betaln, from the f64 inputs.
    for (dfn, dfd, x, want) in [
        (1e20, 1.0, 0.5, -0.879_217_762_364_754_8),
        (1e20, 15.0, 1.0, 0.077_408_417_308_252_72),
        (1e20, 1e20, 1.0, 21.413_765_216_175_84),
        (1e10, 100.0, 0.99999, 1.035_416_317_612_383_8),
        (1e4, 1e4, 1.1, -8.452_993_380_276_56),
        (15.0, 1e20, 1.1, -0.053_075_413_963_635_83),
        (17.0, 1e20, 0.1, -9.478_093_065_038_038),
        (1e10, 1e20, 0.1, -7_012_925_452.217_73),
        (1e4, 3.0, 1.00001, -0.771_180_082_730_484_6),
        (1e20, 0.001, 1.1, -7.700_226_888_854_865),
    ] {
        let got = FisherF::new(dfn, dfd).unwrap().log_density(x);
        let err = (got - want).abs() / want.abs().max(1.0);
        assert!(
            err < 2e-14,
            "F({dfn}, {dfd}).log_density({x}) = {got}, want {want} (err {err:e})"
        );
    }
    // Tails at large df. `F(1e4, 1e20).sf(1.1)`: the kernel reads its side
    // from the argument near 1 unless handed the small one. mpmath (120
    // dps): Σ_{j<a} C(a+b−1, j)·y^j·z^{a+b−1−j} (integer a, b). The root of
    // `F(1e20, 1).sf(x) = 8e-151` from betainc(½, 5e19, 0, z) by bisection.
    let f = |dfn, dfd| FisherF::new(dfn, dfd).unwrap();
    for (name, got, want, tol) in [
        (
            "F(1e4, 1e20).sf(1.1)",
            f(1e4, 1e20).sf(1.1),
            3.618_329_558_096_339_4e-12,
            1e-12,
        ),
        (
            "F(1e20, 1).isf(8e-151)",
            f(1e20, 1.0).isf(8e-151).unwrap(),
            9.947_183_943_243_46e299,
            // `ln z = ln dfd − ln dfn − ln x` carries ε·|ln x| (~8e-14),
            // doubled in x by the tail exponent dfd/2 = ½.
            5e-13,
        ),
    ] {
        let rel = rel_err(got, want);
        assert!(rel < tol, "{name} = {got:e}, want {want:e} (rel {rel:e})");
    }
    // Both masses stay in [0, 1] where the near-1 side is evaluated (the true
    // F(1e20, 1).sf(0.001) is 1 − ~1e-217).
    let s = f(1e20, 1.0).sf(0.001);
    assert!(
        (0.0..=1.0).contains(&s) && s > 0.999,
        "F(1e20, 1).sf(0.001) = {s:e}"
    );
    // Round trips through the Newton solver, which needs the density and
    // both log tails: quantile(cdf(x)) and isf(sf(x)) return x.
    for (dfn, dfd, x) in [
        (1e20, 1.0, 1e300),
        (1e20, 1.0, 6.75),
        (1e20, 1e20, 1.000_000_000_1),
        (1e4, 1e20, 1.2),
        (1e20, 15.0, 3.0),
        (15.0, 1e20, 2.0),
        (1e10, 3.0, 30.0),
    ] {
        let d = f(dfn, dfd);
        let (c, s) = (d.cdf(x), d.sf(x));
        let got = if s <= c {
            d.isf(s).unwrap()
        } else {
            d.quantile(c).unwrap()
        };
        let rel = rel_err(got, x);
        assert!(
            rel < 1e-12,
            "F({dfn}, {dfd}) round trip at {x:e}: {got:e} (rel {rel:e})"
        );
    }
}

#[test]
fn lower_tail_quantile_below_representable() {
    // True roots below the smallest subnormal are 0 in f64. F(0.1, 10) at
    // 1e-30: `cdf ≈ y^{dfn/2}/((dfn/2)·B)` gives 1.29e-599. Gamma(0.1, ·) at
    // 1e-100: `P(α, y) ≈ y^α/Γ(α + 1)` gives `β·x` ≈ 1e-1000. χ²(0.01) at
    // 1e-50: `x/2` ≈ 1e-10000.
    for (name, got) in [
        (
            "F(0.1, 10).quantile(1e-30)",
            FisherF::new(0.1, 10.0).unwrap().quantile(1e-30).unwrap(),
        ),
        (
            "F(1, 10).quantile(1e-320)",
            FisherF::new(1.0, 10.0).unwrap().quantile(1e-320).unwrap(),
        ),
        (
            "Gamma(0.1, 5e-226).quantile(1e-100)",
            Gamma::new(0.1, 5e-226).unwrap().quantile(1e-100).unwrap(),
        ),
        (
            "chi2(0.01).quantile(1e-50)",
            ChiSquared::new(0.01).unwrap().quantile(1e-50).unwrap(),
        ),
    ] {
        assert_eq!(got, 0.0, "{name}");
    }
    // Roots that are representable although the cdf (inverse Gaussian) or
    // `β·x` (Gamma) is subnormal there. mpmath (80 dps): root x of
    // ln(ncdf(a) + exp(2λ/μ)·ncdf(−b)) = ln p, and for shape ½ the closed form
    // `P(½, y) = erf(√y)`, so `x = erfinv(p)²/β`.
    let ig = InverseGaussian::new(1.5, 2.0).unwrap();
    for (name, got, want) in [
        (
            "IG(1.5, 2).quantile(1e-320)",
            ig.quantile(1e-320).unwrap(),
            0.001_361_864_439_184_727_3,
        ),
        (
            "IG(1.5, 2).quantile(1e-310)",
            ig.quantile(1e-310).unwrap(),
            0.001_405_921_055_829_320_2,
        ),
        (
            "Gamma(0.5, 5e-226).quantile(1e-160)",
            Gamma::new(0.5, 5e-226).unwrap().quantile(1e-160).unwrap(),
            1.570_796_326_794_896_6e-95,
        ),
    ] {
        let rel = rel_err(got, want);
        assert!(rel < 1e-13, "{name} = {got:e}, want {want:e} (rel {rel:e})");
    }
}

#[test]
fn subnormal_target_quantile() {
    // Target masses at and below the smallest normal f64, down to the smallest
    // subnormal (`5e-324`). The Newton residual is `ln mass(x) − ln target`,
    // with `ln mass` from `ln_beta_reg`/`ln_gamma_p`/`ln_gamma_q`, never `ln` of a
    // subnormal mass, which keeps ~12 significant bits at 1e-320. The rest is
    // `|ln target|·ε` (~8e-14 absolute) divided by the tail's exponent in
    // `ln x` (25 for the F(50, 50) lower tail). mpmath (60 dps): root x of
    // `betainc(df/2, ½, 0, df/(df + x²), regularized=True)/2 = q` (t),
    // `betainc(dfd/2, dfn/2, 0, dfd/(dfd + dfn·x))` = q or
    // `betainc(dfn/2, dfd/2, 0, dfn·x/(dfd + dfn·x))` = p (F), and
    // `gammainc(α, β·x, inf)` = q or `gammainc(α, 0, β·x)` = p (Gamma, χ²(k) as
    // α = k/2, β = ½), all regularized, at the f64 target.
    let t = |df| StudentT::new(df).unwrap();
    let f = |dfn, dfd| FisherF::new(dfn, dfd).unwrap();
    let chi2 = ChiSquared::new(300.0).unwrap();
    let gamma = Gamma::new(167.0, 2.0).unwrap();
    #[rustfmt::skip]
    let cases: &[(&str, f64, f64, f64)] = &[
        // (name, target, got, want)
        ("t(1000).isf", 1e-300, t(1000.0).isf(1e-300).unwrap(), 54.291_388_553_051_746),
        ("t(1000).isf", 1e-310, t(1000.0).isf(1e-310).unwrap(), 55.977_986_263_897_1),
        ("t(1000).isf", 1e-320, t(1000.0).isf(1e-320).unwrap(), 57.691_255_805_989_65),
        ("t(1000).isf", 5e-324, t(1000.0).isf(5e-324).unwrap(), 58.263_765_237_171_185),
        ("t(1e5).isf", 1e-300, t(1e5).isf(1e-300).unwrap(), 37.174_670_665_466_216),
        ("t(1e5).isf", 1e-310, t(1e5).isf(1e-310).unwrap(), 37.797_114_137_188_636),
        ("t(1e5).isf", 1e-320, t(1e5).isf(1e-320).unwrap(), 38.409_765_718_346_24),
        ("t(1e5).isf", 5e-324, t(1e5).isf(5e-324).unwrap(), 38.610_246_931_049_6),
        ("F(3, 1e6).isf", 1e-300, f(3.0, 1e6).isf(1e-300).unwrap(), 463.100_088_151_646_7),
        ("F(3, 1e6).isf", 1e-310, f(3.0, 1e6).isf(1e-310).unwrap(), 478.483_213_418_893_6),
        ("F(3, 1e6).isf", 1e-320, f(3.0, 1e6).isf(1e-320).unwrap(), 493.866_711_042_122_7),
        ("F(3, 1e6).isf", 5e-324, f(3.0, 1e6).isf(5e-324).unwrap(), 498.952_900_658_804_5),
        ("F(50, 50).quantile", 1e-300, f(50.0, 50.0).quantile(1e-300).unwrap(), 2.805_238_942_909_166e-13),
        ("F(50, 50).quantile", 1e-310, f(50.0, 50.0).quantile(1e-310).unwrap(), 1.116_785_738_287_689e-13),
        ("F(50, 50).quantile", 1e-320, f(50.0, 50.0).quantile(1e-320).unwrap(), 4.446_002_123_968_89e-14),
        ("F(50, 50).quantile", 5e-324, f(50.0, 50.0).quantile(5e-324).unwrap(), 3.278_847_707_721_965e-14),
        ("F(50, 50).isf", 1e-300, f(50.0, 50.0).isf(1e-300).unwrap(), 3_564_758_725_910.715),
        ("F(50, 50).isf", 1e-310, f(50.0, 50.0).isf(1e-310).unwrap(), 8_954_269_075_223.412),
        ("F(50, 50).isf", 1e-320, f(50.0, 50.0).isf(1e-320).unwrap(), 22_492_117_010_221.14),
        ("F(50, 50).isf", 5e-324, f(50.0, 50.0).isf(5e-324).unwrap(), 30_498_519_270_807.086),
        ("chi2(300).quantile", 1e-300, chi2.quantile(1e-300).unwrap(), 1.133_371_940_679_761_5),
        ("chi2(300).quantile", 1e-310, chi2.quantile(1e-310).unwrap(), 0.971_567_795_567_615_9),
        ("chi2(300).quantile", 1e-320, chi2.quantile(1e-320).unwrap(), 0.832_927_195_457_165_6),
        ("chi2(300).quantile", 5e-324, chi2.quantile(5e-324).unwrap(), 0.791_600_773_638_386_2),
        ("chi2(300).isf", 1e-300, chi2.isf(1e-300).unwrap(), 2_279.274_731_893_038_3),
        ("chi2(300).isf", 1e-310, chi2.isf(1e-310).unwrap(), 2_332.154_313_710_249_4),
        ("chi2(300).isf", 1e-320, chi2.isf(1e-320).unwrap(), 2_384.859_184_773_119_5),
        ("chi2(300).isf", 5e-324, chi2.isf(5e-324).unwrap(), 2_402.247_681_333_656),
        ("Gamma(167, 2).quantile", 1e-300, gamma.quantile(1e-300).unwrap(), 0.504_240_435_209_895_7),
        ("Gamma(167, 2).quantile", 1e-310, gamma.quantile(1e-310).unwrap(), 0.438_954_901_904_506_37),
        ("Gamma(167, 2).quantile", 1e-320, gamma.quantile(1e-320).unwrap(), 0.382_160_685_612_86),
        ("Gamma(167, 2).quantile", 5e-324, gamma.quantile(5e-324).unwrap(), 0.365_056_352_084_206_95),
        ("Gamma(167, 2).isf", 1e-300, gamma.isf(1e-300).unwrap(), 589.432_357_504_195_4),
        ("Gamma(167, 2).isf", 1e-310, gamma.isf(1e-310).unwrap(), 602.805_553_465_139_3),
        ("Gamma(167, 2).isf", 1e-320, gamma.isf(1e-320).unwrap(), 616.131_639_260_629_5),
        ("Gamma(167, 2).isf", 5e-324, gamma.isf(5e-324).unwrap(), 620.527_586_833_255_4),
    ];
    for &(name, target, got, want) in cases {
        let rel = rel_err(got, want);
        assert!(
            rel < 1e-14,
            "{name}({target:e}) = {got:e}, want {want:e} (rel {rel:e})"
        );
    }
}

#[test]
fn gamma_quantile_tiny_rate() {
    // `β·x` far from 1 on both sides of the rate: the upper tail is solved on
    // `Gamma(α, 1)` and scaled back. mpmath (80 dps): root x of
    // gammainc(α, β·x, inf, regularized=True) = q.
    let g = Gamma::new(0.031_480_414_179_677_82, 3.261_475_293_744_904_7e-279).unwrap();
    let (got, want) = (
        g.isf(1.909_807_671_449_669_9e-115).unwrap(),
        7.828_892_278_890_288e280,
    );
    let rel = rel_err(got, want);
    assert!(rel < 1e-13, "isf = {got:e}, want {want:e} (rel {rel:e})");
}

#[test]
fn log_density_far_tail() {
    // `x²/df` (t) and `dfn·x/dfd` (F) overflow here, while the log density is
    // finite. mpmath (80 dps): the log density with log1p of the kernel.
    for (name, got, want) in [
        (
            "t(10).log_density(1e160)",
            StudentT::new(10.0).unwrap().log_density(1e160),
            -4_040.829_443_010_204,
        ),
        (
            "t(10).log_density(−1e200)",
            StudentT::new(10.0).unwrap().log_density(-1e200),
            -5_053.966_883_927_584,
        ),
        (
            "t(3).log_density(1e300)",
            StudentT::new(3.0).unwrap().log_density(1e300),
            -2_761.905_775_865_142,
        ),
        (
            "F(0.5, 1e-3).log_density(1e307)",
            FisherF::new(0.5, 1e-3).unwrap().log_density(1e307),
            -714.852_903_302_063,
        ),
    ] {
        let rel = rel_err(got, want);
        assert!(rel < 1e-14, "{name} = {got:e}, want {want:e} (rel {rel:e})");
    }
}

#[test]
fn continuous_edges() {
    // Every density is 0 at ±∞ and its log −∞, including where the log
    // density's terms would meet as ∞ − ∞ (χ², Gamma, F, Weibull); likewise
    // one finite point past each finite support end (the `ContinuousDensity`
    // contract). cdf/sf are 0/1 at ±∞, `isf(0)`/`isf(1)` the support ends.
    // A NaN `x` must come out NaN, not get read by a range check as "out of
    // support" (`(0..=1).contains(&NaN)` and `x < a || x > b` are both false
    // for NaN) and returned as a fixed in-support or out-of-support constant.
    trait Cont: ContinuousDensity + ContinuousCdf {}
    impl<T: ContinuousDensity + ContinuousCdf> Cont for T {}
    let dists: [(&str, Box<dyn Cont>); 14] = [
        ("Normal", Box::new(Normal::new(0.5, 2.0).unwrap())),
        ("StudentT", Box::new(StudentT::new(7.0).unwrap())),
        ("ChiSquared", Box::new(ChiSquared::new(5.0).unwrap())),
        ("ChiSquared(2)", Box::new(ChiSquared::new(2.0).unwrap())),
        ("FisherF", Box::new(FisherF::new(5.0, 10.0).unwrap())),
        ("Uniform", Box::new(Uniform::new(-1.0, 2.0).unwrap())),
        ("Exponential", Box::new(Exponential::new(2.0).unwrap())),
        ("Cauchy", Box::new(Cauchy::new(0.0, 1.0).unwrap())),
        ("Weibull", Box::new(Weibull::new(1.5, 2.0).unwrap())),
        ("LogNormal", Box::new(LogNormal::new(0.0, 1.0).unwrap())),
        ("Gamma", Box::new(Gamma::new(3.5, 2.0).unwrap())),
        ("Gamma(1)", Box::new(Gamma::new(1.0, 2.0).unwrap())),
        ("Beta", Box::new(Beta::new(2.0, 3.0).unwrap())),
        (
            "InverseGaussian",
            Box::new(InverseGaussian::new(1.5, 2.0).unwrap()),
        ),
    ];
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    let mut fails = Vec::new();
    let mut check = |ok: bool, what: String| {
        if !ok {
            fails.push(what);
        }
    };
    for (name, d) in &dists {
        for x in [inf, -inf] {
            check(d.density(x) == 0.0, format!("{name}.density({x})"));
            check(d.log_density(x) == -inf, format!("{name}.log_density({x})"));
        }
        let (lo, hi) = (d.support_min().as_f64(), d.support_max().as_f64());
        for x in [lo - 1.0, hi + 1.0].into_iter().filter(|x| x.is_finite()) {
            check(d.density(x) == 0.0, format!("{name}.density({x})"));
            check(d.log_density(x) == -inf, format!("{name}.log_density({x})"));
        }
        check(d.density(nan).is_nan(), format!("{name}.density(NaN)"));
        check(
            d.log_density(nan).is_nan(),
            format!("{name}.log_density(NaN)"),
        );
        check(
            d.cdf(-inf) == 0.0 && d.cdf(inf) == 1.0,
            format!("{name}.cdf(±∞)"),
        );
        check(
            d.sf(-inf) == 1.0 && d.sf(inf) == 0.0,
            format!("{name}.sf(±∞)"),
        );
        check(
            d.cdf(nan).is_nan() && d.sf(nan).is_nan(),
            format!("{name}.cdf/sf(NaN)"),
        );
        check(d.isf(0.0).unwrap() == hi, format!("{name}.isf(0)"));
        check(d.isf(1.0).unwrap() == lo, format!("{name}.isf(1)"));
    }
    // Limits at a support end, as scipy (`chi2(k).pdf(0)`, `gamma(a, scale=1/β)`,
    // `weibull_min(k, scale=λ).logpdf(0)`, `beta(α, β).pdf`), and as the
    // ChiSquared rustdoc states; within 4ε where finite.
    use core::f64::consts::LN_2;
    #[rustfmt::skip]
    let ends: [(&str, f64, f64); 20] = [
        ("ChiSquared(1).density(0)", ChiSquared::new(1.0).unwrap().density(0.0), inf),
        ("ChiSquared(1).log_density(0)", ChiSquared::new(1.0).unwrap().log_density(0.0), inf),
        ("ChiSquared(2).density(0)", ChiSquared::new(2.0).unwrap().density(0.0), 0.5),
        ("ChiSquared(4).density(0)", ChiSquared::new(4.0).unwrap().density(0.0), 0.0),
        ("ChiSquared(4).log_density(0)", ChiSquared::new(4.0).unwrap().log_density(0.0), -inf),
        ("Gamma(1, 2).density(0)", Gamma::new(1.0, 2.0).unwrap().density(0.0), 2.0),
        ("Gamma(1, 2).log_density(0)", Gamma::new(1.0, 2.0).unwrap().log_density(0.0), LN_2),
        ("Gamma(0.5, 2).density(0)", Gamma::new(0.5, 2.0).unwrap().density(0.0), inf),
        ("Weibull(1, 2).log_density(0)", Weibull::new(1.0, 2.0).unwrap().log_density(0.0), -LN_2),
        ("Weibull(0.5, 1).log_density(0)", Weibull::new(0.5, 1.0).unwrap().log_density(0.0), inf),
        ("Weibull(2, 1).log_density(0)", Weibull::new(2.0, 1.0).unwrap().log_density(0.0), -inf),
        ("LogNormal(0, 1).density(0)", LogNormal::new(0.0, 1.0).unwrap().density(0.0), 0.0),
        ("InverseGaussian(1.5, 2).density(0)", InverseGaussian::new(1.5, 2.0).unwrap().density(0.0), 0.0),
        ("Beta(1, 1).density(0)", Beta::new(1.0, 1.0).unwrap().density(0.0), 1.0),
        ("Beta(1, 1).density(1)", Beta::new(1.0, 1.0).unwrap().density(1.0), 1.0),
        ("Beta(1, 3).density(0)", Beta::new(1.0, 3.0).unwrap().density(0.0), 3.0),
        ("Beta(3, 1).density(1)", Beta::new(3.0, 1.0).unwrap().density(1.0), 3.0),
        ("Beta(3, 1).log_density(0)", Beta::new(3.0, 1.0).unwrap().log_density(0.0), -inf),
        // b − a overflows: the endpoints must not come from `0 · ∞`.
        ("Uniform(-1e308, 1e308).quantile(0)", Uniform::new(-1e308, 1e308).unwrap().quantile(0.0).unwrap(), -1e308),
        ("Uniform(-1e308, 1e308).isf(0)", Uniform::new(-1e308, 1e308).unwrap().isf(0.0).unwrap(), 1e308),
    ];
    for (name, got, want) in ends {
        // Zero and infinite limits are exact: `rel_err` against 0 is `|got|`.
        let ok = if want == 0.0 || want.is_infinite() {
            got == want
        } else {
            rel_err(got, want) <= 4.0 * f64::EPSILON
        };
        check(ok, format!("{name} = {got:e}, want {want:e}"));
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

#[test]
fn studentt_large_df_quantile() {
    // Where the first omitted Cornish–Fisher term is above f64 resolution
    // (df = 1.5e5, q = 1e-300: the seed alone is 6e-9 off) Newton refines the
    // seed; where it is below (df = 1e10) the seed is returned. mpmath
    // (80 dps): root x of betainc(df/2, ½, 0, df/(df + x²), regularized=True)/2 = q.
    for (df, q, want, tol) in [
        (1.5e5, 1e-300, 37.132_064_638_150_547, 1e-14),
        (1e10, 0.3, 0.524_400_512_724_756, 1e-15),
        (1e10, 1e-5, 4.264_890_795_968_831, 1e-15),
    ] {
        let t = StudentT::new(df).unwrap();
        let x = t.isf(q).unwrap();
        let rel = rel_err(x, want);
        assert!(
            rel < tol,
            "t({df:e}).isf({q:e}) = {x:e}, want {want:e} (rel {rel:e})"
        );
    }
}

#[test]
fn studentt_cdf_sf_large_df_grid() {
    // `halves` passes both `y = x²/(df + x²)` and `z = df/(df + x²)`, each
    // formed by its own division, to the incomplete-beta kernel, so at large
    // df, where `z` is within `x²/df` of 1, the tail is never recovered from
    // `1 − z`. At |x| = 30 and df ≥ 1e3 the tail's condition number in `y` is
    // `≈ (df/2)·y`, 240–450, so the rounding of `y` alone accounts for up to
    // ~5e-14. mpmath (80 dps) at the f64 `x`: `sf(x) = ½·I_z(df/2, ½)`, and
    // `cdf(x) = 1 − sf(x)`. Negative `x` takes the same `halves(|x|)` with the
    // sides swapped; the t(7) grid covers that branch.
    #[rustfmt::skip]
    let cases: &[(f64, f64, f64, f64, f64)] = &[
        (1.0, 0.01, 0.503_182_992_764_908_3, 0.496_817_007_235_091_76, 1e-14),
        (1.0, 0.5, 0.647_583_617_650_433_3, 0.352_416_382_349_566_74, 1e-14),
        (1.0, 2.0, 0.852_416_382_349_566_7, 0.147_583_617_650_433_26, 1e-14),
        (1.0, 3.0, 0.897_583_617_650_433_3, 0.102_416_382_349_566_72, 1e-14),
        (1.0, 30.0, 0.989_393_597_594_464_5, 0.010_606_402_405_535_424, 1e-14),
        (2.5, 0.01, 0.503_618_002_821_045_9, 0.496_381_997_178_954_15, 1e-14),
        (2.5, 0.5, 0.671_151_040_065_142_7, 0.328_848_959_934_857_35, 1e-14),
        (2.5, 2.0, 0.921_304_252_121_017, 0.078_695_747_878_983, 1e-14),
        (2.5, 3.0, 0.963_711_952_225_484_1, 0.036_288_047_774_515_92, 1e-14),
        (2.5, 30.0, 0.999_854_467_645_421_3, 0.000_145_532_354_578_697_7, 1e-14),
        (30.0, 0.01, 0.503_956_253_713_411_1, 0.496_043_746_286_588_87, 1e-14),
        (30.0, 0.5, 0.689_638_497_557_436_3, 0.310_361_502_442_563_66, 1e-14),
        (30.0, 2.0, 0.972_687_477_518_508_5, 0.027_312_522_481_491_55, 1e-14),
        (30.0, 3.0, 0.997_305_017_967_174_1, 0.002_694_982_032_825_973, 1e-14),
        (30.0, 30.0, 1.0, 3.125_895_815_304_444e-24, 1e-14),
        (1e3, 0.01, 0.503_988_359_033_906_4, 0.496_011_640_966_093_6, 1e-14),
        (1e3, 0.5, 0.691_407_459_583_062_6, 0.308_592_540_416_937_4, 1e-14),
        (1e3, 2.0, 0.977_114_826_753_374_1, 0.022_885_173_246_625_82, 1e-14),
        (1e3, 3.0, 0.998_616_645_477_880_9, 0.001_383_354_522_119_096_3, 1e-14),
        (1e3, 30.0, 1.0, 7.687_343_722_021_741e-142, 1e-13),
        (1e5, 0.01, 0.503_989_346_340_588_5, 0.496_010_653_659_411_6, 1e-14),
        (1e5, 0.5, 0.691_461_911_172_791, 0.308_538_088_827_209, 1e-14),
        (1e5, 2.0, 0.977_248_518_271_246_8, 0.022_751_481_728_753_232, 1e-14),
        (1e5, 3.0, 0.998_649_769_557_967_7, 0.001_350_230_442_032_359_5, 1e-14),
        (1e5, 30.0, 1.0, 3.689_268_436_111_116_6e-197, 1e-13),
        (1e8, 0.01, 0.503_989_356_304_657_6, 0.496_010_643_695_342_5, 1e-14),
        (1e8, 0.5, 0.691_462_460_723_911, 0.308_537_539_276_088_96, 1e-14),
        (1e8, 2.0, 0.977_249_866_702_046_6, 0.022_750_133_297_953_376, 1e-14),
        (1e8, 3.0, 0.998_650_101_635_981_2, 0.001_349_898_364_018_747_2, 1e-14),
        (1e8, 30.0, 1.0, 4.916_682_142_941_633e-198, 1e-13),
    ];
    for &(df, x, cdf_want, sf_want, tol) in cases {
        let t = StudentT::new(df).unwrap();
        let (cdf, sf) = (t.cdf(x), t.sf(x));
        let cdf_rel = rel_err(cdf, cdf_want);
        let sf_rel = rel_err(sf, sf_want);
        assert!(
            cdf_rel < tol,
            "t({df:e}).cdf({x}) = {cdf:e}, want {cdf_want:e} (rel {cdf_rel:e})"
        );
        assert!(
            sf_rel < tol,
            "t({df:e}).sf({x}) = {sf:e}, want {sf_want:e} (rel {sf_rel:e})"
        );
    }
}

#[test]
fn studentt_log_density_huge_df() {
    // `ln_gamma((df+1)/2) − ln_gamma(df/2)` cancels near the ε of each term at
    // huge df (about 1e-5 absolute error at df = 1e10); `ln_beta` keeps the
    // difference to double precision instead of forming the two large
    // `ln_gamma`s. mpmath (50 dps): `−ln√df − ln B(½, df/2) −
    // (df+1)/2·ln(1+x²/df)`.
    let cases: &[(f64, f64, f64)] = &[
        (1e10, 0.5, -1.043_938_533_240_610_1),
        (1e10, 2.0, -2.918_938_533_029_672_7),
        (1e10, -3.0, -5.418_938_531_654_673),
        (1e15, 0.5, -1.043_938_533_204_673_1),
        (1e15, 2.0, -2.918_938_533_204_671),
        (1e15, -3.0, -5.418_938_533_204_657),
    ];
    for &(df, x, want) in cases {
        let got = StudentT::new(df).unwrap().log_density(x);
        let rel = rel_err(got, want);
        assert!(
            rel < 1e-13,
            "t({df:e}).log_density({x}) = {got:e}, want {want:e} (rel {rel:e})"
        );
    }
    // `density` still agrees (mpmath, 50 dps: exp of the log density above).
    let got = StudentT::new(1e10).unwrap().density(0.5);
    let want = 0.352_065_326_751_647_1;
    let rel = rel_err(got, want);
    assert!(
        rel < 1e-13,
        "t(1e10).density(0.5) = {got:e}, want {want:e} (rel {rel:e})"
    );
}

#[test]
fn studentt_density_large_log() {
    // `exp` of the f64 log density carries `|ln f|·ε` relative error, up to
    // 1.4e-13 at |ln f| ≈ 650. mpmath (80 dps): exp of `−ln√df − ln B(½, df/2)
    // − (df+1)/2·ln(1+x²/df)` at the exact f64 inputs.
    for (df, x, want) in [
        (
            0.001_084_365_968_689_610_8,
            6.698_475_523_466_463e275,
            4.047_062_517_772_892e-280,
        ),
        (0.004_049_655_978_161_06, 1e100, 7.858_901_096_200_29e-104),
        (
            0.003_448_962_260_405_759_8,
            -2.574_625_331_145_317_4e288,
            6.697_988_671_756_553e-293,
        ),
        (
            6_110_344.256_240_707,
            36.645_887_905_102,
            1.050_245_501_442_632_2e-292,
        ),
    ] {
        let t = StudentT::new(df).unwrap();
        let got = t.density(x);
        let rel = rel_err(got, want);
        assert!(
            rel < 2e-15,
            "t({df:e}).density({x:e}) = {got:e}, want {want:e} (rel {rel:e})"
        );
    }
    // Past df = 2⁹⁹⁵ the kernel term is x²/2; the ratio to the density at 0
    // leaves out `ln_c`. mpmath: e^{−x²/2} at x = 29.3.
    let t = StudentT::new(1e305).unwrap();
    let ratio = t.density(29.3) / t.density(0.0);
    let rel = rel_err(ratio, 3.812_985_163_688_171e-187);
    assert!(rel < 1e-15, "t(1e305) density ratio rel {rel:e}");
}

#[test]
fn fisherf_sf_even_dfn_near_120() {
    // The finite sum of the upper tail multiplies the rounding of
    // `y = dfn·x/(dfd + dfn·x)` by up to dfn/2 − 1. mpmath (60 dps) at the
    // exact f64 inputs.
    for (dfn, dfd, x, want) in [
        (
            120.0,
            1413.0,
            0.826_806_900_922_521_2,
            0.909_628_264_320_718_6,
        ),
        (
            118.0,
            245.083,
            1.352_352_605_050_199_3,
            0.025_511_187_395_188_027,
        ),
        (
            110.0,
            293.0,
            2.469_559_198_058_796_8,
            7.016_713_728_852_38e-10,
        ),
        (
            110.0,
            2225.21,
            0.889_805_627_392_463_5,
            0.784_732_608_684_342_3,
        ),
        (
            120.0,
            4183.55,
            1.346_734_013_029_602_2,
            0.007_663_926_406_268_8,
        ),
    ] {
        let rel = rel_err(FisherF::new(dfn, dfd).unwrap().sf(x), want);
        assert!(rel < 5e-15, "F({dfn}, {dfd}).sf({x}) rel {rel:e}");
    }
}

#[test]
fn fisherf_huge_dfd_tiny_x() {
    // `y = dfn·x/(dfd + dfn·x)` is far below the f64 range. mpmath (400 dps),
    // the series of I_y(dfn/2, dfd/2), whose terms after the first are below
    // 1e-240.
    let f = FisherF::new(1e5, 1e100).unwrap();
    for (x, want) in [
        (1e-250, -28_732_319.991_254_913),
        (1e-240, -27_581_027.444_757_89),
        (1e-229, -26_314_605.643_611_165),
    ] {
        let rel = rel_err(f.ln_cdf(x), want);
        assert!(rel < 1e-15, "F(1e5, 1e100).ln_cdf({x:e}) rel {rel:e}");
        assert_eq!(f.cdf(x), 0.0);
        assert_eq!(f.sf(x), 1.0);
        assert_eq!(f.ln_sf(x), 0.0);
    }
}

#[test]
fn student_t_density_tiny_df_far_tail() {
    // `df/(df + t²)` underflows where the density is a normal f64: it is
    // df/(2t) to 1e-97 relative at this df.
    let t = StudentT::new(1e-100).unwrap();
    for x in [1e104, 1e111, 1e120, 1e139, 1.1e140] {
        let rel = rel_err(t.density(x), 0.5e-100 / x);
        assert!(rel < 1e-14, "t(1e-100).density({x:e}) rel {rel:e}");
    }
}

#[test]
fn chisquared_log_density_large_exponent() {
    // At shape ≥ 8 the exponent `−bd0(α, y)` (−623 here) carried as one f64
    // left about 4ε·|E| absolute. mpmath (60 dps) at the exact f64 inputs.
    let got = ChiSquared::new(73_264.057_421_103_32)
        .unwrap()
        .log_density(87_419.491_633_689_35);
    let want = -613.780_645_755_409_7;
    assert!(
        (got - want).abs() < 2e-13,
        "log_density = {got}, want {want}"
    );
}

#[test]
fn densities_and_lognormal_tails_large_log() {
    // `exp` of an f64 log whose terms are large (`ln x`, `ln λ`, `z²/2` of
    // several hundred) carries their rounding, up to 2.5e-13 relative here.
    // Reference values at the exact f64 inputs.
    let ig = |m: f64, l: f64| InverseGaussian::new(m, l).unwrap();
    let wb = |k: f64, l: f64| Weibull::new(k, l).unwrap();
    let ln30 = LogNormal::new(0.0, 30.0).unwrap();
    let cases: [(&str, f64, f64); 9] = [
        (
            "ig pdf",
            ig(1.398_406_892_797_900_6e-295, 1e-300).density(1.923_080_324_605_808_3e-301),
            3.513_608_579_995_905e299,
        ),
        (
            "ig pdf",
            ig(1e-100, 1.0).density(1e-100),
            3.989_422_804_014_326_7e149,
        ),
        (
            "weibull pdf",
            wb(0.000_676_875_000_945_854_1, 1.0).density(6.903_880_816_236_993e-236),
            3.397_900_477_900_019e231,
        ),
        (
            "weibull pdf",
            wb(0.000_407_539_296_587_177_8, 1e-300).density(1.196_696_119_897_245_8e48),
            1.180_269_199_924_543_7e-52,
        ),
        (
            "weibull log_density",
            wb(1e10, 1.0).log_density(0.999_999_997_697_414_9),
            -3.200_773_297_753_015e-7,
        ),
        (
            "lognormal pdf",
            ln30.density(2.929_330_929_275_8e-310),
            1.243_030_914_873_467_4e185,
        ),
        (
            "lognormal cdf",
            ln30.cdf(2.988_509_331_887_4e-310),
            4.663_313_658_784_676_6e-125,
        ),
        (
            "lognormal sf",
            ln30.sf(3.664_229_212_345_896_5e194),
            9.999_999_999_999_62e-51,
        ),
        (
            "lognormal ln_sf",
            ln30.ln_sf(2.929_330_929_275_8e-310),
            -4.589_906_448_472_336e-125,
        ),
    ];
    for (what, got, want) in cases {
        let rel = rel_err(got, want);
        assert!(rel < 5e-15, "{what} = {got:e}, want {want:e} (rel {rel:e})");
    }
}

#[test]
fn inversegaussian_density_extreme_scales_not_nan() {
    // `½·(λ/μ)·(d/μ)·(d/x)` is 0·∞ at these points. mpmath (50 dps).
    let ig = InverseGaussian::new(1e300, 1e-300).unwrap();
    let rel = rel_err(ig.density(1e-300), 2.419_707_245_191_433_4e299);
    assert!(rel < 5e-15, "IG(1e300, 1e-300).density(1e-300) rel {rel:e}");
    let ig = InverseGaussian::new(1e-300, 1e300).unwrap();
    assert_eq!(ig.density(1e-300), f64::INFINITY);
    let rel = rel_err(ig.log_density(1e-300), 1_380.632_117_263_222_7);
    assert!(
        rel < 5e-15,
        "IG(1e-300, 1e300).log_density(1e-300) rel {rel:e}"
    );
    // `d/x` overflows while the term is an f64.
    let ig = InverseGaussian::new(1e10, 1.0).unwrap();
    let rel = rel_err(ig.log_density(1e-300), -5e299);
    assert!(rel < 5e-15, "IG(1e10, 1).log_density(1e-300) rel {rel:e}");
    let ig = InverseGaussian::new(1e300, 1e-10).unwrap();
    let rel = rel_err(ig.log_density(1e-10), 21.606_912_396_735_784);
    assert!(
        rel < 5e-15,
        "IG(1e300, 1e-10).log_density(1e-10) rel {rel:e}"
    );
    let rel = rel_err(ig.density(1e-10), 2.419_707_245_191_433_4e9);
    assert!(rel < 5e-15, "IG(1e300, 1e-10).density(1e-10) rel {rel:e}");
}

#[test]
fn far_tail_quantiles_polished() {
    // The log-mass solve fixes the root only to |ln p|·ε/(2s); one step on the
    // linear mass recovers it. Reference values (the root rounded to f64).
    let ln30 = LogNormal::new(0.0, 30.0).unwrap();
    let cases: [(&str, f64, f64); 6] = [
        (
            "chi2(3).quantile(1e-300)",
            ChiSquared::new(3.0).unwrap().quantile(1e-300).unwrap(),
            2.417_987_931_024_704_6e-200,
        ),
        (
            "gamma(1, 1).quantile(1e-300)",
            Gamma::new(1.0, 1.0).unwrap().quantile(1e-300).unwrap(),
            1e-300,
        ),
        (
            "t(1).isf(1e-300)",
            StudentT::new(1.0).unwrap().isf(1e-300).unwrap(),
            3.183_098_861_837_906_6e299,
        ),
        (
            "t(3).quantile(1e-300)",
            StudentT::new(3.0).unwrap().quantile(1e-300).unwrap(),
            -1.033_110_836_044_653e100,
        ),
        (
            "lognormal(0, 30).quantile(1e-20)",
            ln30.quantile(1e-20).unwrap(),
            2.101_378_500_801_657e-121,
        ),
        (
            "lognormal(0, 30).isf(1e-20)",
            ln30.isf(1e-20).unwrap(),
            4.758_780_960_300_627e120,
        ),
    ];
    for (what, got, want) in cases {
        let rel = rel_err(got, want);
        assert!(rel < 2e-15, "{what} = {got:e}, want {want:e} (rel {rel:e})");
    }
}

#[test]
fn fisherf_quantile_seed_large_shapes() {
    // The Wilson–Hilferty seed goes negative at deep enough `p`, falling back
    // to the leading series term `y^a/(a·B(a,b)) → p`, whose `ln B(a, b)` is
    // `ln_beta(a, b)` rather than `ln_gamma(a) + ln_gamma(b) − ln_gamma(a + b)` (the
    // three-`ln_gamma` form need not cancel exactly at the shapes where this
    // fallback is reached). Round-trip through `cdf`, as in
    // `lower_tail_quantile_below_representable`.
    for (dfn, dfd, p) in [(10_000.0, 10_000.0, 1e-300), (300.0, 300.0, 1e-200)] {
        let f = FisherF::new(dfn, dfd).unwrap();
        let x = f.quantile(p).unwrap();
        let back = f.cdf(x);
        let rel = ((back - p) / p).abs();
        assert!(
            rel < 1e-12,
            "F({dfn}, {dfd}).quantile({p:e}) = {x:e}, cdf back = {back:e} (rel {rel:e})"
        );
    }
}

/// `StudentT::isf` at tiny df in the far tail, where the central mass `½ − t`
/// is all that is left: the solve reads `ln(central)` from `halves`. mpmath at
/// 900 digits, the root of `½(1 − I_z(ν/2, ½)) = ½ − t`, `z = ν/(ν + x²)`.
/// `x` moves by about `2·ln x` times the relative change of the central mass,
/// so the bound is 1e-12.
#[test]
fn studentt_isf_tiny_df_far_tail() {
    for (nu, t, x) in [
        (1e-12, 0.49999999976248716, 1.0000092290794189e+200),
        (1e-8, 0.49999661174565774, 9.999999996796036e+289),
        (1e-4, 0.46637998392741076, 9.999999999998246e+299),
    ] {
        let got = StudentT::new(nu).unwrap().isf(t).unwrap();
        assert!(
            rel_err(got, x) <= 1e-12,
            "ν = {nu:e}, t = {t}: isf {got:e} vs {x:e}"
        );
    }
}
