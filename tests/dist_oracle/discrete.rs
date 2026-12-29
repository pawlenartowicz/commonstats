//! The discrete distributions, their samplers apart.
use crate::common::rel_err;
use commonstats::dist::discrete::{
    Bernoulli, Binomial, Geometric, Hypergeometric, NegBinomial, Poisson,
};
use commonstats::dist::{DiscreteCdf, DiscreteMass, Distribution};

#[test]
fn negbinomial_tiny_size_upper_tail() {
    // `sf = I_{1−p}(k + 1, r)` with `r ≪ 1 ≪ k`, taken by TOMS 708 `bgrat`;
    // the continued fraction there kept ~30ε. Truth: mpmath (420 dps)
    // betainc(k + 1, r, 0, mu/(r + mu), regularized=True) at the exact inputs.
    let nb =
        NegBinomial::from_mean_size(2_392.685_576_414_455_7, 0.005_794_104_492_098_789).unwrap();
    let got = nb.sf(475_024);
    let rel = rel_err(got, 1.000_003_105_188_228e-3);
    assert!(rel < 2e-15, "sf = {got:e} (rel {rel:e})");
}

/// Upper tails and quantile edges at the points where `sf = 1 − cdf`, a
/// rebuilt `p = 1 − (1 − p)`, or a saturating quantile loses precision. Tail
/// truth from mpmath (60 digits), `quantile(1)`
/// from `scipy.stats.<dist>.ppf(1)`.
#[test]
fn discrete_tails_and_quantile_edges() {
    let rel = |got: f64, want: f64| ((got - want) / want).abs();
    let h = Hypergeometric::new(10_000_000, 5_000_000, 100_000).unwrap();
    assert!(rel(h.sf(55_000), 2.239_882_270_665_583_6e-222) < 1e-14);
    let h = Hypergeometric::new(52_053, 11_609, 43_033).unwrap();
    assert!(rel(h.sf(9_880), 6.841_082_558_375_914e-16) < 1e-14);
    assert_eq!(h.quantile(1.0).unwrap(), 11_609);
    let b = Binomial::new(1_000_000_000_000_000, 1e-20).unwrap();
    assert!(rel(b.cdf(0), 0.999_990_000_049_999_8) < 1e-15);
    let nb = NegBinomial::from_mean_size(0.37, 2.5e13).unwrap();
    assert!(rel(nb.cdf(0), 0.690_734_330_637_356_6) < 1e-15);
    let be = Bernoulli::new(4.261_453_073_179_319_4e-62).unwrap();
    assert_eq!(be.log_mass(0), -4.261_453_073_179_319_4e-62);
    assert_eq!(be.sf(0), 4.261_453_073_179_319_4e-62);
    assert_eq!(Bernoulli::new(6.1e-52).unwrap().quantile(1.0).unwrap(), 1);
    let b = Binomial::new(35, 0.126_363_570_472_715_68).unwrap();
    assert_eq!(b.quantile(1.0).unwrap(), 35);
    let h = Hypergeometric::new(3_543, 2_298, 2_770).unwrap();
    assert_eq!(h.quantile(1.0).unwrap(), 2_298);
    // Quantiles past `i64::MAX` are errors, not a clamped `k`.
    assert!(Geometric::new(1e-18).unwrap().quantile(0.999_999).is_err());
    let nb = NegBinomial::new(7_565_433.3, 6.277_200_981_230_635e-13).unwrap();
    assert!(nb.quantile(0.5).is_err());
    assert!(Poisson::new(1e19).unwrap().quantile(0.5).is_err());
    // A heavy tail past the moment-based starting bracket (418, where
    // P(X > 418) ≈ 3.6e-4): the search must grow it for p above ~0.9996.
    // scipy: nbinom(0.1, 0.01).ppf(1 − 1e-6) = 941.
    let heavy = NegBinomial::new(0.1, 0.01).unwrap();
    assert_eq!(heavy.quantile(1.0 - 1e-6).unwrap(), 941);
    // `quantile(1)` on an unbounded support is +∞, so an error.
    assert!(Poisson::new(3.0).unwrap().quantile(1.0).is_err());
    assert!(NegBinomial::new(3.0, 0.4).unwrap().quantile(1.0).is_err());
    assert!(Geometric::new(0.3).unwrap().quantile(1.0).is_err());
    assert_eq!(Geometric::new(1.0).unwrap().quantile(1.0).unwrap(), 1);
    // All mass at 0: `cdf(0) = 1`, so the smallest `k` with `cdf(k) ≥ 1` is 0.
    assert_eq!(Binomial::new(10, 0.0).unwrap().quantile(1.0).unwrap(), 0);
}

/// `log_mass` at large parameters, where a log-gamma sum loses ≈ ε·n·ln n
/// (≈ 4e-9 at `Hypergeometric(10⁶, 5·10⁵, 1000)`, 5e-3 at `N = 10¹²`, 2 at
/// `λ = 10¹⁵`), plus tails, `p` near 0 and 1, and small cases. Truth from
/// mpmath (60 digits); asserts 1e-13·max(1, |truth|), measured ≤ 3e-15.
#[test]
fn log_mass_large_parameters() {
    let check = |name: &str, got: f64, want: f64| {
        let err = (got - want).abs() / want.abs().max(1.0);
        assert!(
            err < 1e-13,
            "{name}: got {got:e}, want {want:e}, err {err:e}"
        );
    };
    let bi = |n: i64, p: f64, k: i64| Binomial::new(n, p).unwrap().log_mass(k);
    check(
        "binom(1e12, .5, 5e11)",
        bi(1_000_000_000_000, 0.5, 500_000_000_000),
        -14.041301910609251,
    );
    check(
        "binom(1e15, .3, mode+460)",
        bi(1_000_000_000_000_000, 0.3, 300_000_000_000_460),
        -17.408002857031953,
    );
    check(
        "binom(1e12, .3, 2.9e11)",
        bi(1_000_000_000_000, 0.3, 290_000_000_000),
        -239640872.2857421,
    );
    check(
        "binom(1e6, .999, 999000)",
        bi(1_000_000, 0.999, 999_000),
        -4.372399255942922,
    );
    check(
        "binom(20, .999, 17)",
        bi(20, 0.999, 17),
        -13.701490801228788,
    );
    check("binom(60, 1e-10, 3)", bi(60, 1e-10, 3), -58.63698724807519);
    check(
        "binom(1e12, 1-1e-10, n-100)",
        bi(1_000_000_000_000, 0.9999999999, 999_999_999_900),
        -3.2223569567046955,
    );
    let po = |lam: f64, k: i64| Poisson::new(lam).unwrap().log_mass(k);
    check(
        "pois(1e9, 1e9)",
        po(1e9, 1_000_000_000),
        -11.280571451761212,
    );
    check(
        "pois(1e12, 1e12)",
        po(1e12, 1_000_000_000_000),
        -14.73444909116903,
    );
    check(
        "pois(1e15, λ+√λ)",
        po(1e15, 1_000_000_031_622_777),
        -18.688326753796805,
    );
    check("pois(1e-3, 7)", po(1e-3, 7), -56.88044831394037);
    check("pois(4.5, 0)", po(4.5, 0), -4.5);
    check("pois(1e6, 3e4)", po(1e6, 30_000), -864809.3364980419);
    let hy = |nn: i64, kk: i64, n: i64, k: i64| Hypergeometric::new(nn, kk, n).unwrap().log_mass(k);
    check(
        "hyper(1e6, 5e5, 1000, 500)",
        hy(1_000_000, 500_000, 1000, 500),
        -3.679418742177588,
    );
    check(
        "hyper(1e12, 5e11, 1e6, 5e5)",
        hy(1_000_000_000_000, 500_000_000_000, 1_000_000, 500_000),
        -7.133546381626615,
    );
    check(
        "hyper(1e15, 1e12, 1e9, 1002998)",
        hy(
            1_000_000_000_000_000,
            1_000_000_000_000,
            1_000_000_000,
            1_002_998,
        ),
        -12.321709118023213,
    );
    check(
        "hyper(1e12, 1e6, 5e11, 500010)",
        hy(1_000_000_000_000, 1_000_000, 500_000_000_000, 500_010),
        -7.133746381626628,
    );
    check(
        "hyper(30, 12, 10, 7)",
        hy(30, 12, 10, 7),
        -3.839231568222631,
    );
    let nb = |r: f64, p: f64, k: i64| NegBinomial::new(r, p).unwrap().log_mass(k);
    check(
        "nbinom(1e12, .5, 1e12)",
        nb(1e12, 0.5, 1_000_000_000_000),
        -15.081022681449044,
    );
    check(
        "nbinom(0.1, .01, 5000)",
        nb(0.1, 0.01, 5000),
        -60.63039181035483,
    );
    check("nbinom(4, .7, 2)", nb(4.0, 0.7, 2), -1.532060291412756);
    let nbm =
        |mu: f64, size: f64, k: i64| NegBinomial::from_mean_size(mu, size).unwrap().log_mass(k);
    check(
        "nbinom(mu 10, size 1e15, 11)",
        nbm(10.0, 1e15, 11),
        -2.1738718229393883,
    );
    check(
        "nbinom(mu 1e12, size 1e3, ·)",
        nbm(1e12, 1e3, 968_377_223_382),
        -25.574829190867625,
    );
    let g = Geometric::new(1e-12).unwrap();
    check(
        "geom(1e-12, 1e14)",
        g.log_mass(100_000_000_000_000),
        -127.63102111597755,
    );
}

/// `mass` where `|log_mass|` is large but the mass is well conditioned in the
/// parameters, so `exp(log_mass)` would carry `|log_mass|·ε` (58–110ε here).
/// Truth from mpmath (60 digits) at the exact f64 parameters: the pmfs
/// `C(n,k)·pᵏ(1−p)ⁿ⁻ᵏ`, `Γ(r+k)/(Γ(r)·k!)·pʳ(1−p)ᵏ`, `e^{−λ}λᵏ/k!`,
/// `(1−p)ᵏ⁻¹p`.
#[test]
fn mass_large_log_mass() {
    // Binomial and Poisson form the mass from an f64 exponent E = ln(mass),
    // as R's `dbinom_raw`/`dpois_raw` do, so their error grows as |E|·ε (see
    // `Poisson::mass`); NegBinomial and Geometric keep 4ε.
    let f64_exponent = |want: f64| 2.0 * want.ln().abs() * f64::EPSILON;
    for (name, got, want, tol) in [
        (
            "Binomial(3526, 3.4e-60).mass(1)",
            Binomial::new(3526, 3.403_052_273_500_439_5e-60)
                .unwrap()
                .mass(1),
            1.199_916_231_636_255e-56,
            f64_exponent(1.199_916_231_636_255e-56),
        ),
        (
            "NegBinomial(mu 2.2e-56, size 1).mass(1)",
            NegBinomial::from_mean_size(2.231_283_980_989_190_8e-56, 1.0)
                .unwrap()
                .mass(1),
            2.231_283_980_989_190_8e-56,
            4.0 * f64::EPSILON,
        ),
        (
            "Geometric(1e-300).mass(1)",
            Geometric::new(1e-300).unwrap().mass(1),
            1e-300,
            4.0 * f64::EPSILON,
        ),
        (
            "Poisson(1e-300).mass(1)",
            Poisson::new(1e-300).unwrap().mass(1),
            1e-300,
            f64_exponent(1e-300),
        ),
    ] {
        let rel = rel_err(got, want);
        assert!(
            rel <= tol,
            "{name} = {got:e}, want {want:e} (rel {rel:e}, tol {tol:e})"
        );
    }
    // Masses far below the f64 range are +0: at `|E| ≈ 7e17` the exponent's
    // low part can pass −1 (−0 unclamped), and at `r = 1e300`, `k = 0` it is
    // ≈ 1e283, which `r·(1 + E_lo)` would overflow into ∞·0 = NaN.
    for (name, got) in [
        (
            "NegBinomial(1e300, 0.5).mass(0)",
            NegBinomial::new(1e300, 0.5).unwrap().mass(0),
        ),
        (
            "NegBinomial(3e200, 0.7).mass(0)",
            NegBinomial::new(3e200, 0.7).unwrap().mass(0),
        ),
        (
            // exact value ≈ 10^-301030, below f64's range
            "Hypergeometric(9e15, 4.5e15, 1e6).mass(0)",
            Hypergeometric::new(9_000_000_000_000_000, 4_500_000_000_000_000, 1_000_000)
                .unwrap()
                .mass(0),
        ),
        (
            "NegBinomial(1e-10, 0.5).mass(1e18)",
            NegBinomial::new(1e-10, 0.5)
                .unwrap()
                .mass(1_000_000_000_000_000_000),
        ),
    ] {
        assert!(
            got == 0.0 && got.is_sign_positive(),
            "{name} = {got:?}, want +0"
        );
    }
    // sd above 1e7 is rejected
    assert!(
        Hypergeometric::new(
            9_000_000_000_000_000,
            4_500_000_000_000_000,
            900_000_000_000_000
        )
        .is_err()
    );
}

/// `NegBinomial` at a size far from 1. Below 1 the Stirling error `δ(r) ≈
/// −½·ln r` (354 at `r = 1e-307`) cancels against the `½·ln r` of the
/// saddle form's `f`; kept as an f64 its rounding gave 51ε at `r = 1e-100`.
/// At `k = 0` and `r` beyond ≈ 1.34e300, `r·ln p` overflowed the split of
/// the exact product into NaN. Truth from mpmath (80 digits) at the exact
/// f64 parameters, `Γ(r+k)/(Γ(r)·k!)·pʳ(1−p)ᵏ`.
#[test]
fn negbinomial_tiny_and_huge_size() {
    let nb = |r: f64, p: f64| NegBinomial::new(r, p).unwrap();
    let ms = |mu: f64, size: f64| NegBinomial::from_mean_size(mu, size).unwrap();
    for (name, got, want) in [
        (
            "NegBinomial(1e-300, 0.5).mass(3)",
            nb(1e-300, 0.5).mass(3),
            4.166_666_666_666_667e-302,
        ),
        (
            "NegBinomial(1e-300, 0.1).mass(7)",
            nb(1e-300, 0.1).mass(7),
            6.832_812_857_142_857e-302,
        ),
        (
            "NegBinomial(1e-100, 0.7).mass(1)",
            nb(1e-100, 0.7).mass(1),
            3e-101,
        ),
        (
            "NegBinomial(mu 0.1, size 1e305).mass(0)",
            ms(0.1, 1e305).mass(0),
            0.904_837_418_035_959_6,
        ),
    ] {
        let rel = rel_err(got, want);
        assert!(
            rel <= 4.0 * f64::EPSILON,
            "{name} = {got:e}, want {want:e} (rel {rel:e})"
        );
    }
    for (name, got, want) in [
        (
            "NegBinomial(mu 0.1, size 1e305).log_mass(0)",
            ms(0.1, 1e305).log_mass(0),
            -0.1,
        ),
        (
            "NegBinomial(1e305, 0.5).log_mass(0)",
            nb(1e305, 0.5).log_mass(0),
            -6.931_471_805_599_452e304,
        ),
        (
            "NegBinomial(1.7e308, 0.5).log_mass(0)",
            nb(1.7e308, 0.5).log_mass(0),
            -1.178_350_206_951_907e308,
        ),
    ] {
        let rel = rel_err(got, want);
        assert!(
            rel <= 2.0 * f64::EPSILON,
            "{name} = {got:e}, want {want:e} (rel {rel:e})"
        );
    }
    assert_eq!(nb(1.7e308, 0.1).log_mass(0), f64::NEG_INFINITY);
    for r in [1e305, 1.7e308] {
        let got = nb(r, 0.5).mass(0);
        assert!(
            got == 0.0 && got.is_sign_positive(),
            "mass(0) at r = {r:e}: {got:?}"
        );
    }
}

#[test]
fn geometric_quantile_tiny_p() {
    // Answers near 1e15 below 2⁵³, where the f64 ratio of logs is a few units
    // off. mpmath (60 dps): ⌈ln(1 − q)/ln(1 − p)⌉ at the exact f64 inputs.
    let g = Geometric::new(1e-15).unwrap();
    for (q, want) in [
        (0.1, 105_360_515_657_827),
        (0.5, 693_147_180_559_945),
        (0.95, 2_995_732_273_553_989),
        (0.99, 4_605_170_185_988_088),
        (0.999, 6_907_755_278_982_133),
    ] {
        assert_eq!(g.quantile(q).unwrap(), want, "q = {q}");
    }
    // A subnormal success probability: `q/p` is exactly 1e15.
    for p in [5e-324, 1.5e-323] {
        let g = Geometric::new(p).unwrap();
        assert_eq!(g.quantile(p * 1e15).unwrap(), 1_000_000_000_000_000);
    }
    // At size 1 the cdf at 0 is the mass there, `size/(size + mean)`.
    for (mean, want) in [(1e6, 9.999_990_000_01e-7), (1e10, 9.999_999_999e-11)] {
        let nb = NegBinomial::from_mean_size(mean, 1.0).unwrap();
        assert!(rel_err(nb.cdf(0), want) < 1e-15, "cdf(0) at mean {mean:e}");
    }
}

#[test]
fn bernoulli_degenerate_p_and_quantile_domain() {
    // p ∈ {0,1}: 0·ln0 := 0, mass finite, no NaN.
    let b0 = Bernoulli::new(0.0).unwrap();
    assert_eq!(b0.mass(0), 1.0);
    assert_eq!(b0.log_mass(0), 0.0);
    assert!(Bernoulli::new(0.3).unwrap().quantile(1.5).is_err());
}

#[test]
fn negbinomial_mean_size_extremes() {
    // μ ≫ θ puts 1 − p next to 1; the mean must not go through a p rebuilt from it.
    let nb = NegBinomial::from_mean_size(1e9, 0.01).unwrap();
    assert!((nb.mean().unwrap() / 1e9 - 1.0).abs() < 1e-15);
    assert!((nb.variance().unwrap() / (1e9 + 1e20) - 1.0).abs() < 1e-15);
    // μ + θ overflows while p = θ/(μ + θ) = ½ does not.
    let nb = NegBinomial::from_mean_size(1e308, 1e308).unwrap();
    assert!((nb.mean().unwrap() / 1e308 - 1.0).abs() < 1e-15);
}

/// At the largest and smallest `N` of each form of the mass, against exact binomials.
#[test]
fn hypergeometric_mass_across_its_forms() {
    #[rustfmt::skip]
    let rows = [
        (255, 100, 127, 50, 0.10189201749521404, -2.283841678473415, 0.5708467934146411, 0.429153206585359),
        (255, 127, 127, 0, 4.4377732820560884e-74, -168.9011441439654, 4.4377732820560884e-74, 1.0),
        (255, 127, 128, 127, 4.4377732820560884e-74, -168.9011441439654, 1.0, 0.0),
        (256, 100, 128, 50, 0.10189201749521404, -2.283841678473415, 0.550946008747607, 0.449053991252393),
        (256, 127, 128, 1, 1.8176009919981224e-70, -160.58343901426502, 1.8178246141674138e-70, 1.0),
        (1023, 300, 200, 58, 0.0687018054721697, -2.6779797995726726, 0.49247780599469293, 0.5075221940053071),
        (1023, 511, 512, 0, 4.463035912707128e-307, -705.3977943167934, 4.463035912707128e-307, 1.0),
        (1023, 300, 200, 120, 1.744974543838763e-24, -54.70530226436713, 1.0, 3.9259533079606195e-25),
        (1024, 300, 200, 58, 0.06877189429862864, -2.6769601306083755, 0.496439208021724, 0.5035607919782761),
        (1024, 512, 512, 0, 2.231517956353564e-307, -706.0909414973534, 2.231517956353564e-307, 1.0),
    ];
    for (nn, kk, n, k, mass, ln_mass, cdf, sf) in rows {
        let h = Hypergeometric::new(nn, kk, n).unwrap();
        for (what, got, want) in [
            ("mass", h.mass(k), mass),
            ("log_mass", h.log_mass(k), ln_mass),
            ("cdf", h.cdf(k), cdf),
            ("sf", h.sf(k), sf),
        ] {
            assert!(
                got == want || rel_err(got, want) < 2e-15,
                "{what} {nn} {kk} {n} {k}: {got:e}, want {want:e}"
            );
        }
    }
    for nn in [255, 256, 1023, 1024] {
        for (kk, n) in [(nn / 3, nn / 4), (nn / 2, nn / 2), (nn - 2, 5)] {
            let h = Hypergeometric::new(nn, kk, n).unwrap();
            let sum: f64 = (0..=n).map(|k| h.mass(k)).sum();
            assert!((sum - 1.0).abs() < 1e-14, "{nn} {kk} {n}: {sum}");
            for k in [n * kk / nn, (n * kk / nn + 3).min(n)] {
                assert_eq!(h.quantile(h.cdf(k)).unwrap(), k, "{nn} {kk} {n} {k}");
            }
        }
    }
    let h = Hypergeometric::new(255, 127, 127).unwrap();
    assert_eq!(h.quantile(1e-310).unwrap(), 0);
    let h = Hypergeometric::new(1023, 511, 512).unwrap();
    assert_eq!(
        (h.quantile(4e-307).unwrap(), h.quantile(1e-306).unwrap()),
        (0, 1)
    );
}
