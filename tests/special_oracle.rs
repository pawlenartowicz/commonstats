//! Special functions at hand-picked inputs (extreme shapes, limits, known
//! values), and logsumexp against `logsumexp.json` (mpmath truth). The value
//! grids are in `tests/accuracy.rs`.
mod common;
use common::{Tol, assert_close, check_grid};

use commonstats::special;

const VAL: Tol = Tol {
    rel: 1e-12,
    abs: 1e-14,
};

#[test]
fn gamma_incomplete_small_shape_full_precision() {
    // For a → 0, Q(a, x) ≈ a·E₁(x) while P rounds to 1, so Q must be formed
    // without `1 − P`. mpmath (60 dps) gammainc(a, 0, x) / gammainc(a, x, inf),
    // regularized, at the exact f64 inputs: (a, x, P, Q).
    const TOL: Tol = Tol {
        rel: 2e-15,
        abs: 0.0,
    };
    let cases = [
        (1e-300, 0.5, 1.0, 5.597_735_947_761_608e-301),
        (1e-100, 1e-5, 1.0, 1.093_571_980_004_369_6e-99),
        (
            1e-10,
            1.05,
            0.999_999_999_979_812_7,
            2.018_728_132_415_909_7e-11,
        ),
        (1e-5, 0.3, 0.999_990_943_217_282_8, 9.056_782_717_213_817e-6),
        (0.01, 0.2, 0.987_784_409_456_754_2, 0.012_215_590_543_245_81),
        (0.3, 0.9, 0.902_252_648_029_669_5, 0.097_747_351_970_330_45),
        (0.9, 0.1, 0.124_895_072_728_741_92, 0.875_104_927_271_258_1),
        (
            0.5,
            1e-20,
            1.128_379_167_095_512_5e-10,
            0.999_999_999_887_162,
        ),
    ];
    for (a, x, p, q) in cases {
        assert_close(&format!("P({a}, {x})"), special::gamma_p(a, x), p, TOL);
        assert_close(&format!("Q({a}, {x})"), special::gamma_q(a, x), q, TOL);
    }
}
#[test]
fn gamma_incomplete_small_shape_far_tails() {
    // a < 8. The prefactor `x^a·e^{−x}/Γ(a)` where P or Q is far below 1: one
    // rounded exponent `a·ln x − x − ln Γ(a)` kept |ln P|·ε (1e-13 at P ≈
    // 1e-241). Q near x = 1.1..2, where the continued fraction needs ~100
    // terms and the Lentz product kept 1e-14. The a ≈ 1e-10, 3e-97, 1.6e-10,
    // 0.98, 2.86, 4.59 rows are the worst points of a random sweep (a from
    // 1e-300 to 8, x from 1e-300 to 1e3) against that kernel. Truth: mpmath
    // (420 dps) power series for P and Legendre continued fraction for Q
    // (DLMF 8.7.1, 8.9.2), at the exact f64 inputs.
    const TOL: Tol = Tol {
        rel: 1e-15,
        abs: 0.0,
    };
    for (a, x, q) in [
        (1e-300, 1.1, 1.859_909_045_360_401_3e-301),
        (1e-300, 1.5, 1.000_195_824_066_326_5e-301),
        (1.06, 2.11, 0.133_653_511_292_119_25),
        (50.0, 51.0, 0.425_605_140_483_140_35),
        (4.0, 300.0, 2.340_011_961_912_955e-124),
        (
            2.898_396_167_120_894e-97,
            1.171_870_264_932_034_7,
            4.801_331_579_697_667e-98,
        ),
        (
            1.553_515_879_194_338_5e-10,
            524.098_738_953_190_7,
            7.209_182_025_076_363e-241,
        ),
        (
            4.593_663_886_255_388_5,
            475.946_124_912_283_66,
            6.340_757_162_371_153e-199,
        ),
    ] {
        assert_close(&format!("Q({a}, {x})"), special::gamma_q(a, x), q, TOL);
    }
    for (a, x, p) in [
        (0.95, 1e-237, 7.224_816_445_398_11e-226),
        (7.5, 1e-30, 7.125_345_439_164_574e-230),
        (
            0.984_769_977_767_129,
            1.009_204_013_398_202_2e-298,
            3.509_367_382_538_39e-294,
        ),
        (
            2.858_548_434_380_435_5,
            9.915_766_788_323_947e-85,
            1.476_366_903_908_707_6e-241,
        ),
    ] {
        assert_close(&format!("P({a}, {x})"), special::gamma_p(a, x), p, TOL);
    }
}
#[test]
fn gamma_incomplete_huge_shape_near_mean() {
    // Temme's uniform expansion at a up to 1e15, where the series would need
    // ~8·√a terms. Truth: mpmath (50 dps) evaluation of the same expansion
    // (DLMF 8.12.3–8.12.10) to 14 terms in 1/a and 38 in η, which agrees with
    // the hypergeometric series `x^a e^{−x}/Γ(a+1)·₁F₁(1; a+1; x)` to 1e-35 at
    // a = 1e3…1e5: (a, x, P, Q).
    const TOL: Tol = Tol {
        rel: 1e-14,
        abs: 0.0,
    };
    let cases = [
        (1e10, 1e10, 0.500_001_329_807_601_4, 0.499_998_670_192_398_7),
        (
            1e10,
            9_999_700_000.0,
            0.001_349_779_851_443_315_8,
            0.998_650_220_148_556_6,
        ),
        (
            1e10,
            10_000_100_000.0,
            0.841_344_746_072_575_8,
            0.158_655_253_927_424_22,
        ),
        (
            1e10,
            10_000_600_000.0,
            0.999_999_999_012_703_3,
            9.872_967_207_575_07e-10,
        ),
        (
            1e15,
            999_999_970_000_000.0,
            0.171_390_855_842_092_38,
            0.828_609_144_157_907_7,
        ),
        (
            1e15,
            1_000_000_050_000_000.0,
            0.943_076_849_189_447_1,
            0.056_923_150_810_552_894,
        ),
        (1e3, 1030.0, 0.828_911_903_882_394, 0.171_088_096_117_606_03),
        (
            1e5,
            99_000.0,
            7.574_199_211_747_679e-4,
            0.999_242_580_078_825_3,
        ),
        // Just below x = a + 1, where a series capped at a fixed 200 terms makes
        // the cdf jump, and where the prefactor exp(−x + a·ln x − ln Γ(a)) formed
        // in f64 loses ~a·ε. mpmath (60 dps) gammainc(a, 0, x) and
        // gammainc(a, x, inf), regularized, at the exact f64 inputs.
        (
            8_547.975,
            8_548.974,
            0.505_748_610_320_786_8,
            0.494_251_389_679_213_3,
        ),
        (1e5, 1e5, 0.500_420_522_110_365_1, 0.499_579_477_889_634_8),
        (
            1e5,
            100_200.0,
            0.736_662_010_005_198_7,
            0.263_337_989_994_801_3,
        ),
        (
            1e5,
            99_800.0,
            0.263_751_142_923_979_1,
            0.736_248_857_076_021,
        ),
        (
            8_500.0,
            8_500.0,
            0.501_442_379_801_328_8,
            0.498_557_620_198_671_3,
        ),
    ];
    for (a, x, p, q) in cases {
        assert_close(&format!("P({a}, {x})"), special::gamma_p(a, x), p, TOL);
        assert_close(&format!("Q({a}, {x})"), special::gamma_q(a, x), q, TOL);
    }
}
#[test]
fn ln_beta_no_cancellation_at_unequal_or_large_arguments() {
    // ln Γ(a) + ln Γ(b) − ln Γ(a+b) keeps the ~|ln Γ(b)|·ε rounding of the two
    // large terms. mpmath (50 dps) log(beta(a, b)).
    const TOL: Tol = Tol {
        rel: 1e-15,
        abs: 1e-15,
    };
    assert_close(
        "ln_beta(0.01385, 728.57)",
        special::ln_beta(0.01385, 728.57),
        4.180_355_188_400_338_7,
        TOL,
    );
    assert_close(
        "ln_beta(0.5, 5e9)",
        special::ln_beta(0.5, 5e9),
        -10.593_986_931_740_556,
        TOL,
    );
    assert_close(
        "ln_beta(20, 3e4)",
        special::ln_beta(20.0, 3e4),
        -166.845_500_987_242_97,
        TOL,
    );
    assert_close(
        "ln_beta(5e9, 5e9)",
        special::ln_beta(5e9, 5e9),
        -6_931_471_815.500_293,
        TOL,
    );
}
#[test]
fn beta_reg_large_parameters() {
    // The Student-t and F cdfs at large df reach beta_reg with one huge parameter
    // (t, F with large dfd) or two (F with both df large). mpmath (50 dps)
    // betainc(a, b, 0, x, regularized=True) at the exact f64 inputs.
    const TOL: Tol = Tol {
        rel: 1e-14,
        abs: 0.0,
    };
    let cases = [
        (0.5, 5e9, 1e-10, 0.682_689_492_137_085_9),
        (5e4, 0.5, 0.999_96, 0.045_498_644_147_683_22),
        (1.5, 5e5, 9e-7, 0.174_572_397_289_605_1),
        (0.05, 5e5, 1e-7, 0.882_243_526_031_948_2),
        (300.0, 250.0, 0.54, 0.397_732_805_885_375),
        (5e9, 5e9, 0.5, 0.5),
    ];
    for (a, b, x, want) in cases {
        assert_close(
            &format!("beta_reg({a}, {b}, {x})"),
            special::beta_reg(a, b, x),
            want,
            TOL,
        );
    }
    // Near the mean at a, b ~ 1e10, λ = a − (a+b)·x carries (a+b)·x·ε of
    // rounding, which moves I by ~|λ|/(ab/(a+b))·(a+b)·x·ε: ~5e-12 here.
    const LOOSE: Tol = Tol {
        rel: 1e-11,
        abs: 0.0,
    };
    assert_close(
        "beta_reg(5e9, 5e9, 0.49999)",
        special::beta_reg(5e9, 5e9, 0.499_99),
        0.022_750_131_939_972_57,
        LOOSE,
    );
    // x = 1 − 2⁻⁵³, within an ulp of the reflection point: the side test on
    // the rounded x sent it to the fraction that needs λ > −1 at λ = −551, and
    // `1 −` its output was 1 + 6e-14. The ~4e-14 left is λ's rounding, as above.
    assert_close(
        "beta_reg(5e19, 5e3, 1 − 2⁻⁵³)",
        special::beta_reg(5e19, 5e3, 0.999_999_999_999_999_9),
        2.549_303_117_404_974e-14,
        LOOSE,
    );
    assert_close(
        "beta_reg(5e9, 5e9, 0.500004)",
        special::beta_reg(5e9, 5e9, 0.500_004),
        0.788_144_601_414_749_3,
        LOOSE,
    );
}
#[test]
fn beta_reg_small_shape_far_tails() {
    // min(a, b) < 8. `x^a·y^b/B(a, b)` from one rounded exponent kept
    // |ln I|·ε (1e-13 at I ≈ 1e-227), and with one parameter large its
    // `s·ln S` cancelled against the other argument's power. (2.5, 1.5) is
    // FisherF(3, 5).sf(1e40) = I_z(5/2, 3/2), z = 5/(5 + 3e40); the
    // (2.99, 7.82) and (6.3, 6.99) rows are far tails with a, b in [1, 8). Truth:
    // mpmath (420 dps) continued fraction DLMF 8.17.22 at the exact f64
    // inputs, `y = 1 − x` exact.
    const TOL: Tol = Tol {
        rel: 2e-15,
        abs: 0.0,
    };
    for (a, b, x, want) in [
        (2.5, 3.5, 1e-91, 3.435_807_546_332_981_7e-227),
        (2.5, 3.5, 1e-89, 3.435_807_546_332_982e-222),
        (
            2.5,
            1.5,
            1.666_666_666_666_666_5e-40,
            7.305_534_151_839_996e-100,
        ),
        (1.5, 2.5, 1e-30, 3.395_305_452_627_101e-45),
        (
            2.992_362_828_056_711_6,
            7.817_297_103_149_21,
            3.765_784_844_037_035e-80,
            2.414_331_821_526_522_4e-236,
        ),
        (
            6.295_197_460_069_474,
            6.990_920_786_807_82,
            7.712_148_992_920_3e-8,
            1.856_733_095_010_856_5e-42,
        ),
        (50.0, 0.5, 0.1, 8.380_332_558_688_315e-52),
        (5.0, 2e4, 1e-5, 2.259_336_982_320_672e-6),
        (7.75, 0.25, 0.001, 3.300_837_078_051_684e-25),
        (1e5, 3.0, 0.9995, 2.478_145_963_245_618e-19),
    ] {
        assert_close(
            &format!("beta_reg({a}, {b}, {x})"),
            special::beta_reg(a, b, x),
            want,
            TOL,
        );
    }
}
#[test]
fn beta_reg_subnormal_shape() {
    // A subnormal shape, where `1/Γ(a)` and `b/a` leave the f64 range and the
    // kernels returned NaN. The tail on the subnormal shape's side is
    // `ab/(a + b)·∫₀^y t^{b−1}/(1 − t) dt` to O(a) (subnormal); with both
    // shapes subnormal, `I = b/(a + b)`. Truth: mpmath (420 dps)
    // betainc(a, b, 0, x, regularized=True) at the exact f64 inputs, or 1
    // minus the mirror. A subnormal value is held to two of its ulps.
    const TOL: Tol = Tol {
        rel: 2e-15,
        abs: 1e-323,
    };
    for (a, b, x, want) in [
        (0.5, 1e-310, 0.75, 2.633_915_793_849_64e-310),
        (0.5, 5e-324, 0.996_093_75, 3.4e-323),
        (3.0, 1e-310, 0.5, 6.814_718_055_994_51e-312),
        (200.0, 1e-310, 0.999, 1.224_289_697_485_35e-310),
        (1e-307, 1e-310, 0.5, 9.990_009_990_009_96e-4),
        (1e-310, 2e-310, 0.75, 2.0 / 3.0),
        (2e-310, 1e-310, 0.75, 1.0 / 3.0),
        (1e-310, 0.5, 0.01, 1.0),
        // A subnormal argument as well, where the kernel at the stand-in
        // shape gave inf (`bgrat`'s `z` subnormal, `1 −` an `I` above 1).
        (1e-300, 1e-310, 5e-324, 9.999_999_998_999_969e-11),
        (2.3e-308, 5e-324, 1e-315, 2.148_111_503_657_593_3e-16),
    ] {
        assert_close(
            &format!("beta_reg({a:e}, {b:e}, {x:e})"),
            special::beta_reg(a, b, x),
            want,
            TOL,
        );
    }
    // Logs, where the value is subnormal; the last five at a subnormal `y`,
    // the tail `ab/(a + b)·(−ln y − ψ(a) − γ + ∫₀^y (1 − (1 − u)^{a−1})/u du)`
    // (the integral matters at a = 1e307). Truth: mpmath (60 and 100 dps)
    // `₂F₁` forms of the incomplete beta, or that formula where they do not
    // converge (it agrees with them to 20 digits at a = 0.5 and 1e4).
    for (a, b, x, y, want) in [
        (0.5, 1e-310, 0.75, 0.25, -712.832_907_194_269_8),
        (0.5, 1e-310, 1.0, 5e-324, -707.186_886_008_014_1),
        (1e4, 1e-310, 1.0, 5e-324, -707.201_981_140_174_7),
        (1e307, 1e-310, 1.0, 5e-324, -710.191_292_809_889_3),
        (1e307, 1e-310, 1.0, 1e-310, -711.955_835_436_075_3),
        (1e-40, 5e-324, 1.0, 5e-324, -652.336_668_201_619_4),
    ] {
        assert_close(
            &format!("ln_beta_reg({a:e}, {b:e}, {x}, {y:e})"),
            special::incomplete::ln_beta_reg(a, b, x, y),
            want,
            Tol {
                rel: 2e-16,
                abs: 0.0,
            },
        );
    }
}
#[test]
fn beta_reg_both_shapes_tiny() {
    // Both shapes far below 1, through `bup` + `bgrat`, where `w` over the
    // gamma prefactor `r` passed the f64 range (inf, and −inf for the
    // mirror). Truth: mpmath (600 dps) betainc(a, b, 0, x, regularized=True).
    assert_close(
        "beta_reg(4.2e-53, 1e-300, 0.75)",
        special::beta_reg(4.2e-53, 1e-300, 0.75),
        2.380_952_380_952_381e-248,
        Tol {
            rel: 2e-15,
            abs: 0.0,
        },
    );
    assert_eq!(special::beta_reg(1e-300, 4.2e-53, 0.25), 1.0);
    // `1/B(a, b)` from `1/Γ(a)·1/Γ(b)`, which went subnormal before its
    // division by `1/Γ(a + b)` (1e-5 and 587ε). Truth: mpmath (60 and 100
    // dps) `₂F₁` forms, `1 − I_{0.25}(1e-300, 1e-20)` and
    // `1 − I_{0.25}(3e-308, 1e-300)`.
    for (a, b, want) in [
        (1e-20, 1e-300, 1.000_000_000_000_000_1e-280),
        (1e-300, 3e-308, 2.999_999_910_000_003e-8),
    ] {
        assert_close(
            &format!("beta_reg({a:e}, {b:e}, 0.75)"),
            special::beta_reg(a, b, 0.75),
            want,
            Tol {
                rel: 2e-15,
                abs: 0.0,
            },
        );
    }
}
#[test]
fn beta_reg_small_shape_huge_other() {
    // One shape ≤ 1, the other 1e12 to 1e15, near the reflection point,
    // through `bgrat`: its `ln M = ln(Γ(a + b)/(Γ(a)·ν^b))` cancelled
    // `b·ln a` (~25 at a = 1e15) and kept ~20ε. Truth: mpmath (80 and 120
    // dps) incomplete beta at the exact inputs, `y = 1 − x` exact.
    assert_close(
        "beta_reg(1e15, 0.7, 0.9999999999999963)",
        special::beta_reg(1e15, 0.7, 0.999_999_999_999_996_3),
        1.253_479_855_897_603_3e-2,
        Tol {
            rel: 2e-15,
            abs: 0.0,
        },
    );
}
#[test]
fn ln_beta_reg_tiny_shape_near_one() {
    // `ln I` at `I` near 1 with `a ≪ 1 ≪ b`, from its complement `1 − I`
    // (TOMS 708 `bgrat`); the continued fraction kept ~50ε relative in it.
    // Truth: mpmath (420 dps) log(betainc(a, b, 0, x, regularized=True)).
    assert_close(
        "ln_beta_reg(0.001, 1e10, 1.01e-10)",
        special::incomplete::ln_beta_reg(0.001, 1e10, 1.01e-10, 1.0 - 1.01e-10),
        -2.159_872_524_406_481_8e-4,
        Tol {
            rel: 2e-15,
            abs: 0.0,
        },
    );
}

#[test]
fn logsumexp_grid() {
    // Three-source grid (mpmath truth + scipy + R stable logsumexp). Each row's
    // args is the full input slice: logsumexp(&[a0, a1, a2]).
    check_grid("logsumexp", VAL, special::logsumexp);
    assert_eq!(special::logsumexp(&[]), f64::NEG_INFINITY);
}
#[test]
fn beta_known_values() {
    // Closed-form: B(½,½)=π, B(1,1)=1, B(2,3)=1/12. Guards the exp(ln_beta) round-trip,
    // which costs ~2 ulp (B(1,1) lands at 0.999…982) — 1e-13 is the realistic bar.
    assert!(
        (special::beta(0.5, 0.5) - core::f64::consts::PI).abs() < 1e-13,
        "B(.5,.5) {}",
        special::beta(0.5, 0.5)
    );
    assert!(
        (special::beta(1.0, 1.0) - 1.0).abs() < 1e-13,
        "B(1,1) {}",
        special::beta(1.0, 1.0)
    );
    assert!(
        (special::beta(2.0, 3.0) - 1.0 / 12.0).abs() < 1e-13,
        "B(2,3) {}",
        special::beta(2.0, 3.0)
    );
}

/// Shapes where `a + b`, `n·(b − n)`, `b/a` or `p·(p + b/a)` overflow. Values: the
/// limit forms (Gamma, Poisson and χ² laws) at these shapes, `erf(√0.1)`,
/// `1 − 5/e⁴`, `9/e⁸`, `Q(5, 5)`.
#[test]
fn beta_huge_shapes() {
    let m = f64::MAX;
    assert!((special::beta_reg(0.5, 1e307, 1e-308) - 0.345_279_153_981_423).abs() < 1e-12);
    assert_eq!(special::beta_reg(m, m, 0.5), 0.5);
    assert_eq!(special::inv_beta_reg(m, m, 0.5), 0.5);
    #[cfg(feature = "dist")]
    {
        use commonstats::dist::{Beta, ContinuousCdf, DiscreteCdf, FisherF, NegBinomial, StudentT};
        assert!(!Beta::new(1e300, m).unwrap().cdf(0.5).is_nan());
        let nb = NegBinomial::from_mean_size(4.0, m / 2.0).unwrap().sf(1);
        assert!((nb - 0.908_421_805_556_329_1).abs() < 1e-12);
        let nb = NegBinomial::from_mean_size(8.0, m).unwrap().cdf(1);
        assert!((nb - 0.003_019_163_651_122_607).abs() < 1e-12);
        let f = FisherF::new(m, 10.0).unwrap().cdf(1.0);
        assert!((f - 0.440_493_285_065_212_6).abs() < 1e-12);
        assert!(StudentT::new(4e307).unwrap().cdf(1.0).is_finite());
        // `b/a` overflows: the Gamma(½) limit, `x = erfinv(p)²/b` (mpmath).
        let d = Beta::new(0.5, m).unwrap();
        let q = d.quantile(0.5).unwrap();
        assert!((q - 1.265_333_927_957_666e-309).abs() < 1e-12 * q);
        let q = d.isf(0.1).unwrap();
        assert!((q - 7.525_042_515_953_73e-309).abs() < 1e-12 * q);
        // Subnormal: within two steps of the subnormal grid.
        let q = d.quantile(0.1).unwrap();
        assert!((q - 4.391_954_830_110_8e-311).abs() < 1e-323);
    }
    let i = special::beta_reg(0.5, m, 1e-310);
    assert!((i - 0.150_389_197_751_159_2).abs() < 1e-12 * i);
}

/// A tail of the incomplete beta at shapes of 6e5 to 5e9, where an f64
/// `a − (a + b)·x` costs `√a·ε`, and ψ next to a root, where its two parts
/// cancel 400-fold. Truth: mpmath, 50 digits, on the same f64 inputs.
#[test]
fn large_arguments_keep_their_digits() {
    for (a, b, x, want) in [
        (6e5, 8e5, 0.4275, 0.005_200_677_990_506_775),
        (8e7, 8e7, 0.49985, 7.390_113_150_293_381e-5),
        (5e9, 3e9, 0.62498, 1.099_358_763_816_061_2e-4),
    ] {
        let got = special::beta_reg(a, b, x);
        assert!((got / want - 1.0).abs() < 1e-14, "I_{x}({a}, {b}) = {got}");
    }
    let got = special::digamma(-11_644_948_764_490.967);
    assert!(
        (got / 0.077_559_781_960_849_84 - 1.0).abs() < 1e-15,
        "{got}"
    );
}

const INF: f64 = f64::INFINITY;
const NINF: f64 = f64::NEG_INFINITY;
const NAN: f64 = f64::NAN;

/// Equal, or both NaN.
fn assert_value(label: &str, got: f64, want: f64) {
    assert!(
        got == want || (got.is_nan() && want.is_nan()),
        "{label} = {got}, want {want}"
    );
}

/// Shapes at and past the ends of the domain: the limit at 0 and ∞ (NaN where
/// it depends on the path), NaN for a negative or NaN shape. P agrees with
/// `scipy.special.gammainc` at every row with `x ≥ 0`.
#[test]
fn incomplete_gamma_shape_limits() {
    use special::incomplete::{ln_gamma_p, ln_gamma_q};
    for (a, x, p) in [
        (0.0, 1.0, 1.0),
        (0.0, 1e-300, 1.0),
        (0.0, INF, 1.0),
        (0.0, 0.0, NAN),
        (0.0, -1.0, 0.0),
        (5.0, 0.0, 0.0),
        (5.0, -1.0, 0.0),
        (5.0, INF, 1.0),
        (INF, 5.0, 0.0),
        (INF, 0.0, 0.0),
        (INF, INF, NAN),
        (-1.0, 2.0, NAN),
        (-0.5, 2.0, NAN),
        (-1.0, 0.0, NAN),
        (NINF, 2.0, NAN),
        (NAN, 2.0, NAN),
        (NAN, 0.0, NAN),
        (2.0, NAN, NAN),
        (0.0, NAN, NAN),
    ] {
        assert_value(&format!("P({a}, {x})"), special::gamma_p(a, x), p);
        assert_value(&format!("Q({a}, {x})"), special::gamma_q(a, x), 1.0 - p);
        assert_value(&format!("ln P({a}, {x})"), ln_gamma_p(a, x), p.ln());
        assert_value(&format!("ln Q({a}, {x})"), ln_gamma_q(a, x), (1.0 - p).ln());
    }
}

/// As above for the incomplete beta, its log and its inverse. I agrees with
/// `scipy.special.betainc` at every row.
#[test]
fn incomplete_beta_shape_limits() {
    use special::incomplete::ln_beta_reg;
    // `(a, b, I inside (0, 1))`; the inverse of a step is the place of the step.
    for (a, b, i) in [
        (0.0, 3.0, 1.0),
        (0.0, INF, 1.0),
        (2.0, INF, 1.0),
        (3.0, 0.0, 0.0),
        (INF, 0.0, 0.0),
        (INF, 2.0, 0.0),
        (0.0, 0.0, NAN),
        (INF, INF, NAN),
        (-1.0, 3.0, NAN),
        (2.0, -3.0, NAN),
        (-0.5, 0.5, NAN),
        (NAN, 3.0, NAN),
        (3.0, NAN, NAN),
        (0.0, -1.0, NAN),
        (INF, NINF, NAN),
    ] {
        let bad = !(a >= 0.0 && b >= 0.0);
        for (x, want) in [
            (0.3, i),
            (0.7, i),
            (0.0, if bad { NAN } else { 0.0 }),
            (-0.1, if bad { NAN } else { 0.0 }),
            (1.0, if bad { NAN } else { 1.0 }),
            (1.1, if bad { NAN } else { 1.0 }),
            (NAN, NAN),
        ] {
            let label = format!("I_{x}({a}, {b})");
            assert_value(&label, special::beta_reg(a, b, x), want);
            assert_value(
                &format!("ln {label}"),
                ln_beta_reg(a, b, x, 1.0 - x),
                want.ln(),
            );
        }
        for (p, want) in [
            (0.3, 1.0 - i),
            (0.7, 1.0 - i),
            (0.0, if bad { NAN } else { 0.0 }),
            (1.0, if bad { NAN } else { 1.0 }),
            (NAN, NAN),
        ] {
            let label = format!("inverse I({a}, {b}) at {p}");
            assert_value(&label, special::inv_beta_reg(a, b, p), want);
        }
    }
}

/// B and ln|B| at arguments of 0, ∞ and the negative integers.
#[test]
fn beta_limits() {
    for (a, b, value, ln) in [
        (0.0, 2.0, INF, INF),
        (0.0, 0.0, INF, INF),
        (0.0, 1e300, INF, INF),
        (0.0, -0.5, INF, INF),
        (0.0, INF, NAN, NAN),
        (3.0, INF, 0.0, NINF),
        (7.0, INF, 0.0, NINF),
        (8.0, INF, 0.0, NINF),
        (INF, INF, 0.0, NINF),
        (-0.5, INF, NINF, INF),
        (-1.5, INF, INF, INF),
        // Γ(a + b) at a pole: a zero of B.
        (-0.5, -0.5, 0.0, NINF),
        (-1000.5, 12.5, 0.0, NINF),
        // Poles, whose sign depends on the side, and poles over poles.
        (-1.0, 2.5, NAN, INF),
        (-1.0, -0.5, NAN, INF),
        (-1.0, INF, NAN, INF),
        (-2.0, 1.0, NAN, NAN),
        (-1.0, 0.0, NAN, NAN),
        (-1.0, -1.0, NAN, NAN),
        (NINF, 2.0, NAN, NAN),
        (NINF, INF, NAN, NAN),
        (NAN, 2.0, NAN, NAN),
        (NAN, INF, NAN, NAN),
        (NAN, -0.5, NAN, NAN),
    ] {
        for (a, b) in [(a, b), (b, a)] {
            assert_value(&format!("B({a}, {b})"), special::beta(a, b), value);
            assert_value(&format!("ln|B({a}, {b})|"), special::ln_beta(a, b), ln);
        }
    }
}

/// B at negative non-integer arguments, where it is real with either sign.
/// Truth: mpmath (80 dps) `gamma(a)*gamma(b)*rgamma(a + b)` and the log of its
/// absolute value at the exact f64 inputs; NaN marks a B past the f64 range.
#[test]
fn beta_negative_arguments() {
    for (a, b, value, ln) in [
        (-0.5, 2.0, -4.0, 1.386_294_361_119_890_6),
        (-0.5, 10.0, -10.783_381_324_557_794, 2.378_006_182_768_846_3),
        (-0.5, 1e6, -3_544.906_372_470_45, 8.173_267_027_466_657),
        (
            -2.5,
            0.75,
            -0.419_349_082_157_457_25,
            -0.869_051_574_280_814_4,
        ),
        (-7.25, 3.5, 0.006_580_517_438_398_01, -5.023_641_898_682_312),
        (
            -30.5,
            4.25,
            3.648_711_957_579_697e-6,
            -12.521_136_340_983_944,
        ),
        (-0.3, -0.4, -3.769_309_024_532_314, 1.326_891_702_044_184_6),
        (-1.7, -2.6, 21.906_948_784_841_727, 3.086_803_882_606_184),
        (
            -20.5,
            -33.25,
            -1_152_423_775_538_012.8,
            34.680_643_750_250_304,
        ),
        (-1e-200, 1e-150, -1e200, 460.517_018_598_809_16),
        (-1e-10, 3.0, -10_000_000_001.5, 23.025_850_930_090_456),
        // a + b rounds onto a, 10% off in its distance from −1.
        (
            -0.999_999_999_999_999_9,
            -1e-17,
            -9.099_280_074_525_9e16,
            39.049_556_785_608_5,
        ),
        (
            -1.000_000_1,
            5.5,
            45_000_004.321_116_39,
            17.622_173_143_759_397,
        ),
        (
            -100.5,
            250.0,
            -1.390_992_317_940_083e72,
            166.116_144_085_808_68,
        ),
        (-3.5, 3.25, -0.140_467_368_979_935, -1.962_780_066_435_502_6),
        (
            -0.5,
            0.499_999_9,
            6.283_186_178_394_864e-7,
            -14.280_218_445_890_766,
        ),
        (-1000.5, 2e5, NAN, 6_295.228_789_193_056),
        (-100_000.5, 2e5, NAN, 138_623.558_858_268_95),
    ] {
        for (a, b) in [(a, b), (b, a)] {
            const LN: Tol = Tol {
                rel: 1e-14,
                abs: 1e-14,
            };
            assert_close(&format!("ln|B({a}, {b})|"), special::ln_beta(a, b), ln, LN);
            if !value.is_nan() {
                const REL: Tol = Tol {
                    rel: 1e-13,
                    abs: 0.0,
                };
                assert_close(&format!("B({a}, {b})"), special::beta(a, b), value, REL);
            }
        }
    }
}

/// 1e5 and 1e6 terms, whose plain sum is off by more than 1e-12. Truth: mpmath
/// (80 dps) `log(1 + (n − 1)·exp(−0.1))` at the f64 −0.1.
#[test]
fn logsumexp_of_long_input() {
    for (n, want) in [
        (100_000, 11.412_926_516_678_857),
        (1_000_000, 13.715_510_663_135_186),
    ] {
        let mut xs = vec![-0.1; n];
        xs[0] = 0.0;
        let got = special::logsumexp(&xs);
        assert!((got - want).abs() <= 1e-14, "n = {n}: {got} vs {want}");
    }
}

/// Truth: mpmath (60 dps) `log(p/(1 − p))` at the f64 `p`. ½ is the root, 0.25
/// and 0.75 are where the formula changes.
#[test]
fn logit_next_to_its_switch_points() {
    const TOL: Tol = Tol {
        rel: 1e-14,
        abs: 0.0,
    };
    for (p, want) in [
        (0.5_f64.next_down(), -2.220_446_049_250_313e-16),
        (0.5_f64.next_up(), 4.440_892_098_500_626e-16),
        (0.5 - 1e-8, -3.999_999_997_894_577e-8),
        (0.5 + 1e-8, 4.000_000_020_099_038e-8),
        (0.25_f64.next_down(), -1.098_612_288_668_109_8),
        (0.25, -1.098_612_288_668_109_8),
        (0.25_f64.next_up(), -1.098_612_288_668_109_3),
        (0.75_f64.next_down(), 1.098_612_288_668_109_1),
        (0.75, 1.098_612_288_668_109_8),
        (0.75_f64.next_up(), 1.098_612_288_668_110_2),
    ] {
        assert_close(&format!("logit({p})"), special::logit(p), want, TOL);
    }
}

#[test]
fn logit_and_logistic_edges() {
    for (p, want) in [(0.0, NINF), (-0.0, NINF), (1.0, INF), (0.5, 0.0)] {
        assert_eq!(special::logit(p), want, "logit({p})");
    }
    for p in [1.0_f64.next_up(), -5e-324, 2.0, -1.0, INF, NINF, NAN] {
        assert!(special::logit(p).is_nan(), "logit({p})");
    }
    for (x, want) in [(NINF, 0.0), (INF, 1.0), (0.0, 0.5), (-0.0, 0.5)] {
        assert_eq!(special::logistic(x), want, "logistic({x})");
    }
    assert!(special::logistic(NAN).is_nan());
}

/// `σ(x) + σ(−x) = 1` and `σ(logit(p)) = p`. Rounding the log-odds `l` to f64
/// moves `p` by up to `ε·|l|/2` relative, so the band of the second grows with `l`.
#[test]
fn logit_and_logistic_identities() {
    let eps = f64::EPSILON;
    for i in 0..=2000 {
        let x = f64::from(i) * 0.4;
        let sum = special::logistic(x) + special::logistic(-x);
        assert!((sum - 1.0).abs() <= eps, "{x}: {sum}");
    }
    let small = (0..=299).map(|e| 10f64.powi(-300 + e));
    for p in small.chain((1..=99).map(|i| f64::from(i) / 100.0)) {
        let l = special::logit(p);
        let rel = (special::logistic(l) / p - 1.0).abs();
        assert!(rel <= 4.0 * eps * l.abs().max(1.0), "{p}: {rel:e}");
    }
}
