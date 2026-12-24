//! Inverse error functions and the normal quantile.
use crate::math;

/// Inverse complementary error function, for p ∈ (0, 2):
/// erfc_inv(p) = −norm_ppf(p/2) / √2.
/// +∞ at 0, −∞ at 2, NaN outside [0, 2].
/// Matches `scipy.special.erfcinv` for p ≥ 2·`f64::MIN_POSITIVE`; checked
/// against the reference values (`tests/fixtures/accuracy_special.json`).
/// Below that, where `p/2` is subnormal, the value comes from `ln(p/2)` and
/// matches mpmath.
pub fn erfc_inv(p: f64) -> f64 {
    if !(0.0..=2.0).contains(&p) {
        return f64::NAN;
    }
    // Below 2·MIN_POSITIVE, p/2 is subnormal: halving it can round, and it
    // keeps few significant bits, so work from ln(p/2).
    if p > 0.0 && p < 2.0 * f64::MIN_POSITIVE {
        return -norm_ppf_log_tail(math::log(p) - core::f64::consts::LN_2)
            / core::f64::consts::SQRT_2;
    }
    -norm_ppf(0.5 * p) / core::f64::consts::SQRT_2
}

/// Inverse error function, for x ∈ (−1, 1): erf_inv(x) = Φ⁻¹((1 + x)/2)/√2, odd
/// in x. ±∞ at ±1, NaN outside [−1, 1]. Same convention as `scipy.special.erfinv`; checked against the
/// reference values (`tests/fixtures/accuracy_special.json`).
pub fn erf_inv(x: f64) -> f64 {
    // Work from |x|: forming 1 − x would round away the low bits of a small x, and
    // of 1 + x as x → −1. The centre takes q = |x|/2 exactly; in the tail 1 − |x|
    // is exact (Sterbenz).
    let a = x.abs();
    let z = if 0.5 * a <= CENTRAL {
        norm_ppf_central(0.5 * a) / core::f64::consts::SQRT_2
    } else {
        erfc_inv(1.0 - a)
    };
    z.copysign(x)
}

/// AS 241's central/tail switch: the central rational covers |p − ½| ≤ 0.425.
const CENTRAL: f64 = 0.425;

/// `c[0] + c[1]·x + … + c[n]·xⁿ` by Horner's rule.
fn poly(c: &[f64], x: f64) -> f64 {
    c.iter().rev().fold(0.0, |acc, &ci| acc * x + ci)
}

/// Normal quantile Φ⁻¹(p), AS 241.
pub(super) fn norm_ppf(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    let q = p - 0.5;
    if q.abs() <= CENTRAL {
        norm_ppf_central(q)
    } else if q < 0.0 {
        -norm_ppf_tail(math::sqrt(-math::log(p)))
    } else {
        // 1 − p is exact (Sterbenz), so the upper tail keeps p's precision.
        norm_ppf_tail(math::sqrt(-math::log(1.0 - p)))
    }
}

/// Φ⁻¹(½ + q) for |q| ≤ 0.425: AS 241's `q·A(r)/B(r)`, `r = 0.425² − q²`.
/// Relative to q, so it keeps full precision as q → 0 (`erf_inv` of a tiny x).
fn norm_ppf_central(q: f64) -> f64 {
    const A: [f64; 8] = [
        3.387_132_872_796_366_5,
        133.141_667_891_784_38,
        1_971.590_950_306_551_3,
        13_731.693_765_509_46,
        45_921.953_931_549_87,
        67_265.770_927_008_7,
        33_430.575_583_588_13,
        2_509.080_928_730_122_7,
    ];
    const B: [f64; 8] = [
        1.0,
        42.313_330_701_600_91,
        687.187_007_492_057_9,
        5_394.196_021_424_751,
        21_213.794_301_586_597,
        39_307.895_800_092_71,
        28_729.085_735_721_943,
        5_226.495_278_852_854,
    ];
    let r = CENTRAL * CENTRAL - q * q;
    q * poly(&A, r) / poly(&B, r)
}

/// |Φ⁻¹(p)| for the tail mass p = e^{−r²} < 0.075, from `r = √(−ln p)`: AS 241's
/// rational in `r − 1.6` for r ≤ 5 (p ≥ 1.4e-11) and in `r − 5` for 5 < r ≤ 27
/// (p ≥ 2.5e-317, past the normal f64 range).
fn norm_ppf_tail(r: f64) -> f64 {
    const C: [f64; 8] = [
        1.423_437_110_749_683_5,
        4.630_337_846_156_546,
        5.769_497_221_460_691,
        3.647_848_324_763_204_5,
        1.270_458_252_452_368_4,
        0.241_780_725_177_450_6,
        0.022_723_844_989_269_184,
        0.000_774_545_014_278_341_4,
    ];
    const D: [f64; 8] = [
        1.0,
        2.053_191_626_637_759,
        1.676_384_830_183_803_8,
        0.689_767_334_985_1,
        0.148_103_976_427_480_08,
        0.015_198_666_563_616_457,
        0.000_547_593_808_499_534_5,
        1.050_750_071_644_416_9e-9,
    ];
    const E: [f64; 8] = [
        6.657_904_643_501_103,
        5.463_784_911_164_114,
        1.784_826_539_917_291_3,
        0.296_560_571_828_504_87,
        0.026_532_189_526_576_124,
        0.001_242_660_947_388_078_4,
        2.711_555_568_743_487_6e-5,
        2.010_334_399_292_288_1e-7,
    ];
    const F: [f64; 8] = [
        1.0,
        0.599_832_206_555_888,
        0.136_929_880_922_735_8,
        0.014_875_361_290_850_615,
        0.000_786_869_131_145_613_3,
        1.846_318_317_510_054_8e-5,
        1.421_511_758_316_446e-7,
        2.044_263_103_389_939_7e-15,
    ];
    if r <= 5.0 {
        let t = r - 1.6;
        poly(&C, t) / poly(&D, t)
    } else {
        let t = r - 5.0;
        poly(&E, t) / poly(&F, t)
    }
}

/// Φ⁻¹(p) from ln p, for subnormal p (x < −37.5). Newton on ln Φ(x) = ln p with
/// ln Φ(x) = −x²/2 − ln(−x) − ½ ln 2π + ln S(x), where
/// S(x) = Σ (−1)ᵏ (2k−1)!!/x²ᵏ is the asymptotic series of Mills' ratio
/// (Abramowitz & Stegun 1964, 26.2.12); eight terms truncate below 1e-18 at
/// |x| ≥ 37. The slope is d ln Φ/dx = φ/Φ = −x/S. The seed is AS 241's tail
/// rational at `r = √(−ln p)`, a little past its fitted r ≤ 27 for p below
/// 2.5e-317; one Newton step takes it to f64 resolution.
fn norm_ppf_log_tail(ln_p: f64) -> f64 {
    let mut x = -norm_ppf_tail(math::sqrt(-ln_p));
    let t = 1.0 / (x * x);
    let mut s = 0.0; // Horner in −t over (2k−1)!!, k = 7..0
    for c in [135135.0, 10395.0, 945.0, 105.0, 15.0, 3.0, 1.0, 1.0] {
        s = s * -t + c;
    }
    let ln_phi =
        -0.5 * x * x - math::log(-x) - crate::special::elementary::LN_SQRT_2PI + math::log(s);
    x += (ln_phi - ln_p) * s / x;
    x
}

/// Φ⁻¹(p) — the standard normal quantile function.
///
/// From `p = f64::MIN_POSITIVE` up it is `norm_ppf` (AS 241). Below that,
/// `erfc_inv` works from `ln(p/2)` and stays accurate for subnormal `p`:
/// `Φ⁻¹(p) = −√2·erfc_inv(2p)`. NaN takes the second branch and stays NaN.
#[inline]
pub(crate) fn norm_quantile(p: f64) -> f64 {
    if p >= f64::MIN_POSITIVE {
        norm_ppf(p)
    } else {
        -core::f64::consts::SQRT_2 * erfc_inv(2.0 * p)
    }
}

#[cfg(test)]
mod tests {
    use super::{erf_inv, erfc_inv, norm_quantile};

    /// erf_inv near 0 and near −1 works from |x|, never from 1 − x. Truth is
    /// mpmath `erfinv` at 60 dps.
    #[test]
    fn erf_inv_relative_precision_matches_mpmath() {
        for (x, want) in [
            (1e-20, 8.862_269_254_527_58e-21),
            (-2e-12, -1.772_453_850_905_516e-12),
            (0.3, 0.272_462_714_726_754_4),
            (-0.999_999_999_999_999_9, -5.863_584_748_755_168),
        ] {
            let got = erf_inv(x);
            assert!(
                ((got - want) / want).abs() < 1e-15,
                "erf_inv({x:e}) = {got:e}, want {want:e}"
            );
        }
    }

    /// Subnormal arguments take the ln-space tail; truth is mpmath at 60 dps
    /// (root of ln Φ(x) = ln(p/2), erfc_inv(p) = −x/√2). 5e-324 and 1.5e-323 are
    /// odd multiples of the smallest subnormal, where halving p would round.
    #[test]
    fn erfc_inv_subnormal_matches_mpmath() {
        for (p, want) in [
            (5e-324, 27.213_293_210_812_95),
            (1.5e-323, 27.193_114_126_203_97),
            (1e-320, 27.073_153_719_853_041),
            (1e-315, 26.859_832_753_310_736),
        ] {
            let got = erfc_inv(p);
            assert!(
                ((got - want) / want).abs() < 1e-14,
                "erfc_inv({p:e}) = {got}, want {want}"
            );
        }
        // Φ⁻¹(5e-324) = −√2·erfc_inv(1e-323), the form `norm_quantile` uses below `f64::MIN_POSITIVE`.
        let z = -core::f64::consts::SQRT_2 * erfc_inv(1e-323);
        assert!(
            (z + 38.467_405_617_144_346).abs() < 1e-13,
            "Φ⁻¹(5e-324) = {z}"
        );
    }

    /// `norm_quantile(p)` keeps full relative precision near ½ and in both tails.
    /// Truth is mpmath at 60 dps for the exact f64 p.
    #[test]
    fn norm_quantile_relative_precision_matches_mpmath() {
        for (p, want) in [
            (0.5 + 1e-12, 2.506_572_823_701_860_5e-12),
            (0.5 - 1e-12, -2.506_572_823_701_860_5e-12),
            (0.5 + 1e-15, 2.504_624_782_204_59e-15),
            (0.5 - 1e-15, -2.504_624_782_204_59e-15),
            (0.5 + 1e-6, 2.506_628_274_705_705_2e-6),
            (0.5 - 1e-6, -2.506_628_274_566_559_4e-6),
            (0.51, 0.025_068_908_258_711_058),
            (0.49, -0.025_068_908_258_711_058),
            (1e-10, -6.361_340_902_404_056),
            (0.001, -3.090_232_306_167_813_5),
            (0.0242, -1.973_839_463_313_199_3),
            (0.99, 2.326_347_874_040_840_8),
            (0.999_999_999_9, 6.361_340_889_697_422),
        ] {
            let got = norm_quantile(p);
            assert!(
                ((got - want) / want).abs() < 2e-15,
                "Φ⁻¹({p:e}) = {got:e}, want {want:e}"
            );
        }
    }

    /// The subnormal path: Φ⁻¹(5e-324), mpmath.
    #[test]
    fn norm_quantile_subnormal() {
        let z = norm_quantile(5e-324);
        assert!(
            (z + 38.467_405_617_144_346).abs() < 1e-13,
            "Φ⁻¹(5e-324) = {z}"
        );
        assert!(norm_quantile(f64::NAN).is_nan());
    }
}
