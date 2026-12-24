use super::{beta_reg, beta_reg_parts, ln_beta_reg};
use crate::special::incomplete::{check, pq_from_parts};
use std::format;

/// `ln I_x(a, b)` below the f64 range and in the normal range, with `x` and
/// `y = 1 − x` formed as the t and F distributions form them. Truth: the
/// continued fraction DLMF 8.17.22 in mpmath at 60 dps, at the exact
/// complement of whichever of `x`, `y` is smaller (for F(5.3e11, 6.9),
/// mpmath `betainc(regularized=True)` at 50 and 80 dps, which agree).
#[test]
fn ln_beta_reg_tails_match_mpmath() {
    // In the normal range `ln I` carries beta_reg's own ~2e-15 relative error
    // divided by |ln I| < 1.
    const TOL: f64 = 3e-15;
    const TOL_NORMAL: f64 = 1e-14;
    // t(1000) upper tail at t = 200: ½·I_z(500, ½), z = df/(df + t²).
    let (df, t2) = (1000.0, 200.0 * 200.0);
    // F(3, 1e6) upper tail at x = 500: I_z(5e5, 1.5), z = dfd/(dfd + dfn·x).
    let (dfd, nx) = (1e6, 3.0 * 500.0);
    // F(5.3e11, 6.9) upper tail ≈ ½ at x = 1.104487764640769:
    // I_z(dfd/2, dfn/2) on `bfrac`'s side, where `a·ln z` and `ln B(a, b)`
    // (~90 each) cancel to an O(1) log.
    let (dfd2, nx2) = (
        6.913_288_301_642_686,
        534_536_453_686.363_83 * 1.104_487_764_640_769,
    );
    for (a, b, x, y, want, tol) in [
        (
            500.0,
            0.5,
            df / (df + t2),
            t2 / (df + t2),
            -1_860.453_630_986_500_2,
            TOL,
        ),
        (
            5e5,
            1.5,
            dfd / (dfd + nx),
            nx / (dfd + nx),
            -746.007_325_715_157_5,
            TOL,
        ),
        (1e7, 1e7, 0.49, 0.51, -4_006.212_875_264_377, TOL),
        (
            50.0,
            80.0,
            1e-10,
            1.0 - 1e-10,
            -1_067.796_120_215_981_5,
            TOL,
        ),
        (
            0.5 * dfd2,
            0.5 * 534_536_453_686.363_83,
            dfd2 / (dfd2 + nx2),
            nx2 / (dfd2 + nx2),
            -0.693_147_180_559_956_9,
            TOL,
        ),
        (2.0, 3.0, 0.4, 0.6, -0.644_738_041_352_257_7, TOL_NORMAL),
        // ln(1 − I_{0.4}(2, 3)) through the swapped arguments.
        (3.0, 2.0, 0.6, 0.4, -0.744_019_510_933_702, TOL_NORMAL),
    ] {
        check(
            &format!("ln I_{x}({a}, {b})"),
            ln_beta_reg(a, b, x, y),
            want,
            tol,
        );
    }
}

/// A shape ≤ 1 where `bfrac` would take the other side: `b ≪ 1` above the
/// reflection point, where `I` comes out as `1 −` a near-1 complement
/// (8.5e-13 relative at the first row), and `ln I` of an `I` near 1 at
/// `a ≪ 1` below it (1.4e-11 relative). Truth: mpmath `betainc` at 50
/// dps at the exact f64 inputs.
#[test]
fn beta_reg_small_shape_other_side() {
    const TOL: f64 = 3e-15;
    for (a, b, x, want) in [
        (
            5.0,
            0.001,
            0.857_020_425_653_478_1,
            3.763_324_483_507_106e-4,
        ),
        (
            100.0,
            0.001,
            0.990_186_370_721_855_8,
            2.266_253_801_168_230_7e-4,
        ),
        (
            1e10,
            0.001,
            0.999_999_999_899_900_2,
            2.192_413_047_150_169_8e-4,
        ),
    ] {
        check(&format!("I_{x}({a}, {b})"), beta_reg(a, b, x), want, TOL);
    }
    let (a, b, x) = (
        0.000_230_291_559_577_907_05,
        2.951_345_304_875_987_5,
        0.202_002_427_728_176_5,
    );
    check(
        &format!("ln I_{x}({a}, {b})"),
        ln_beta_reg(a, b, x, 1.0 - x),
        -1.137_967_539_593_608_5e-4,
        1e-15,
    );
}

/// `ln I` of an `I` near 1 on `bfrac`'s side at `a < 1`, where the log form
/// of the prefactor keeps `|ln a|·ε` absolute (1.2e-14 relative at the last
/// row); the first two at `x = 5e-324`, through `subnormal_argument`. Truth:
/// mpmath `log(betainc(a, b, 0, x, regularized=True))` at 80 dps at the exact
/// f64 inputs (the second unchanged at 150 dps).
#[test]
fn ln_beta_reg_small_first_shape() {
    const TOL: f64 = 3e-15;
    for (a, b, x, want) in [
        (
            2.302_915_595_779_070_5e-4,
            2.951_345_304_875_987_5,
            5e-324,
            -0.171_097_328_460_452_03,
        ),
        (
            4.057_556_713_422_705_6e-4,
            605_669.684_894_642_4,
            5e-324,
            -0.296_424_440_800_739_26,
        ),
        (
            0.014_104_013_848_231_607,
            0.901_393_322_112_543_3,
            0.000_569_785_581_813_264,
            -0.107_801_632_795_837_83,
        ),
    ] {
        check(
            &format!("ln I_{x}({a}, {b})"),
            ln_beta_reg(a, b, x, 1.0 - x),
            want,
            TOL,
        );
    }
}

/// `x^a` below the normal range, where `a·ln x` as one f64 is up to 5.7e-14
/// off. Truth: mpmath at 50 digits, the power series in `x`.
#[test]
fn beta_reg_subnormal_power() {
    for (a, b, x, want) in [
        (1.0, 1.0, 5.592e-309, 5.592e-309),
        (1.0, 3.0, 5.592e-309, 1.677_6e-308),
        (1.5, 2.5, 1e-206, 3.395_305_452_627_1e-309),
        (1.2, 50.0, 1e-258, 2.498_605_632_952_388e-308),
        (2.0, 3.0, 1.1e-154, 7.26e-308),
        // `x^a` normal, but not times `1/Γ(b)`, or not times that and `1/a`.
        (
            32.68439547453486,
            3.8827092966625822,
            3.9357676204263147e-10,
            2.120_907_070_170_958e-304,
        ),
        (
            2285.9727399291037,
            1.7435286207644665,
            0.7336168651333675,
            3.756_393_383_891_962e-306,
        ),
    ] {
        let got = beta_reg(a, b, x);
        assert!(
            (got / want - 1.0).abs() <= 5e-15,
            "I_{x:e}({a}, {b}) = {got:e}, want {want:e}"
        );
    }
}

/// A subnormal `x` with a small first shape, through `subnormal_argument`.
/// Truth: mpmath `betainc(a, b, 0, x, regularized=True)` at 80 dps at the
/// exact f64 inputs. At `u = 0` (`StudentT::cdf(0)`, which asks for
/// `I_1(df/2, ½)` with `y = 0`) the log form gives the value, not NaN.
#[test]
fn beta_reg_subnormal_scaled_arg() {
    check(
        "I_5e-324(4.06e-4, 605669.7)",
        beta_reg(4.057_556_713_422_705_6e-4, 605_669.684_894_642_4, 5e-324),
        0.743_471_801_275_823_4,
        7e-16,
    );
    let (m, e, complement) = beta_reg_parts(0.5 * 6_457.288_040_284_936, 0.5, 1.0, 0.0);
    assert_eq!(pq_from_parts(m, e, complement), (1.0, 0.0));
}

/// `x` within an ulp of 1 with both shapes huge, `(x, y)` as
/// `FisherF::beta_args` forms them for F(1e4, 1e20) at 1.1 (the sf) and
/// F(1e20, 1) at 0.001 (the cdf). The reflection point `(a+1)/(a+b+2)`
/// rounds onto `x`; a test of `x` against it would pick the side whose
/// fraction needs `λ > −1` at λ ≈ −500, giving an sf of −2e-202 for 1 and
/// a log of +4e-12 for −26.3. Truth: the continued fraction DLMF 8.17.22 in
/// mpmath at 400 dps, at `x = 1 − y` with `y` exact. The first row keeps
/// the `|ln I|·ε` of `min(a, b) ≥ 8` (4e-15 measured).
#[test]
fn beta_reg_reflection_side_near_one() {
    for (a, b, x, y, want, ln_want, tol) in [
        (
            5e19,
            5e3,
            0.999_999_999_999_999_9,
            1.099_999_999_999_999_9e-16,
            3.618_329_558_096_489_5e-12,
            -26.345_008_644_630_42,
            1e-14,
        ),
        (
            5e19,
            0.5,
            1.0,
            1e-17,
            1.795_832_784_800_657_4e-219,
            -503.680_666_504_381_75,
            5e-15,
        ),
    ] {
        let (m, e, complement) = beta_reg_parts(a, b, x, y);
        let (i, _) = pq_from_parts(m, e, complement);
        check(&format!("I_{x}({a}, {b})"), i, want, tol);
        check(
            &format!("ln I_{x}({a}, {b})"),
            ln_beta_reg(a, b, x, y),
            ln_want,
            tol,
        );
        // The complement through the swapped arguments.
        let (m, e, complement) = beta_reg_parts(b, a, y, x);
        let (_, j) = pq_from_parts(m, e, complement);
        check(&format!("1 − I_{y}({b}, {a})"), j, want, tol);
    }
}

/// Prefactor exponents past `BETA_DD_FROM` in `brcomp`'s saddle branch,
/// and the t distribution's far tail at `x²` beyond the f64 range. Truth:
/// the reference values.
#[test]
fn beta_prefactor_large_exponent() {
    use crate::special::masses::binom_tails;
    const TOL: f64 = 5e-15;
    check(
        "I(10, 1e5, 4.5e-35)",
        beta_reg(10.0, 100_000.0, 4.528_524_906_363_915e-35),
        1.000_000_000_000_009_7e-300,
        TOL,
    );
    check(
        "I(8, 8, 1.06e-38)",
        beta_reg(8.0, 8.0, 1.056_650_665_972_068_4e-38),
        1.000_000_000_000_000_6e-300,
        TOL,
    );
    // Binomial(n, p).sf(k) = binom_tails(k, n − k, p).1.
    for (n, p, k, want) in [
        (
            18_330.0,
            5.456_283_605_336_997e-11,
            41.0,
            6.829_690_559_306_708e-304,
        ),
        (
            51.0,
            1.000_597_067_609_571_5e-9,
            32.0,
            2.845_593_006_100_479_4e-284,
        ),
    ] {
        let got = binom_tails(k, n - k, p).1;
        check(&format!("Binomial({n}, {p}).sf({k})"), got, want, TOL);
    }
    #[cfg(feature = "dist")]
    {
        use crate::dist::ContinuousCdf;
        let t = crate::dist::continuous::StudentT::new(1.0).unwrap();
        let x = -3.183_098_861_838_268_7e299;
        check("t(1).cdf", t.cdf(x), 9.999_999_999_998_863e-301, TOL);
        check("t(1).sf", t.sf(-x), 9.999_999_999_998_863e-301, TOL);
        check(
            "t(1).ln_cdf",
            t.ln_cdf(-x),
            -9.999_999_999_998_863e-301,
            TOL,
        );
        // `dfn/(2x)` overflows at this subnormal `x` (truth: mpmath).
        use crate::dist::ContinuousDensity;
        let f = crate::dist::continuous::FisherF::new(
            0.032_230_721_609_043_195,
            4.676_321_629_806_811e-6,
        )
        .unwrap();
        let pdf = f.density(1.140_408_255_8e-313);
        check("F.pdf", pdf, 2.140_027_276_845_550_6e302, TOL);
    }
    // Below the threshold the exponent is one f64: pinned bits.
    #[cfg(feature = "bit-parity")]
    for (got, bits) in [
        (beta_reg(10.0, 12.0, 0.3), 0x3fb1_4c72_e858_09c2_u64),
        (beta_reg(50.0, 40.0, 0.7), 0x3fef_ef39_f953_eea0),
        (ln_beta_reg(30.0, 20.0, 0.4, 0.6), 0xc018_88f8_addb_689e),
        (ln_beta_reg(9.0, 13.0, 0.2, 0.8), 0xc010_f54e_b000_5e4a),
    ] {
        assert_eq!(got.to_bits(), bits, "{got:e}");
    }
}
