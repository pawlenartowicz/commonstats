use super::*;
use crate::dist::continuous::Normal;
use crate::dist::{ContinuousDensity, Distribution, Sampler};
use crate::rng::CommonStatsRng;
use core::f64::consts::PI;

const I2: [f64; 4] = [1.0, 0.0, 0.0, 1.0];
const EPS: f64 = f64::EPSILON;

fn close(got: f64, want: f64, ulps: f64) -> bool {
    (got - want).abs() <= ulps * EPS * want.abs()
}

fn hand() -> MultivariateNormal {
    MultivariateNormal::new(&[1.0, -1.0], &[4.0, 2.0, 2.0, 10.0]).unwrap()
}

#[test]
fn new_errors() {
    assert_eq!(
        MultivariateNormal::new(&[], &[]),
        Err(StatError::EmptyInput)
    );
    assert_eq!(
        MultivariateNormal::new(&[0.0, 0.0], &[1.0, 0.0, 0.0]),
        Err(StatError::MismatchedLengths { a: 4, b: 3 })
    );
    assert!(matches!(
        MultivariateNormal::new(&[f64::NAN, 0.0], &I2),
        Err(StatError::DomainError(_))
    ));
    assert!(matches!(
        MultivariateNormal::new(&[f64::INFINITY, 0.0], &I2),
        Err(StatError::DomainError(_))
    ));
    assert_eq!(
        MultivariateNormal::new(&[0.0, 0.0], &[1.0, 2.0, 2.0, 1.0]),
        Err(StatError::NotPositiveDefinite { column: 1 })
    );
    assert!(matches!(
        MultivariateNormal::new(&[0.0, 0.0], &[5e-324, 0.0, 0.0, 1.0]),
        Err(StatError::DomainError(_))
    ));
}

#[test]
fn new_rejects_non_finite_cov() {
    for cov in [
        [f64::NAN, 0.0, 0.0, 1.0],
        [1.0, f64::INFINITY, 0.0, 1.0],
        [1.0, 0.0, 0.0, f64::NEG_INFINITY],
    ] {
        assert!(matches!(
            MultivariateNormal::new(&[0.0, 0.0], &cov),
            Err(StatError::NonFinite(_))
        ));
    }
    assert!(matches!(
        MultivariateNormal::from_cholesky(&[f64::NAN, 0.0], &I2),
        Err(StatError::DomainError(_))
    ));
}

#[test]
fn new_checks_symmetry() {
    let new = |cov: &[f64]| MultivariateNormal::new(&[0.0, 0.0], cov);
    assert!(matches!(
        new(&[4.0, 2.0, f64::NAN, 10.0]),
        Err(StatError::NonFinite(_))
    ));
    // The same matrix in other units of each coordinate.
    for (a, b) in [(1.0, 1.0), (1e150, 1e-150), (1e150, 1e150)] {
        let cov = |upper: f64| [a * a, 0.5 * a * b, upper * a * b, b * b];
        assert!(new(&cov(0.5 + 1e-12)).is_ok(), "{a} {b}");
        for upper in [0.2, 0.0, 0.5 + 1e-6] {
            assert!(
                matches!(new(&cov(upper)), Err(StatError::DomainError(_))),
                "{a} {b}"
            );
        }
    }
    let m = new(&[4.0, 2.0, 2.0 + 1e-12, 10.0]).unwrap();
    assert_eq!(m.cov(), &[4.0, 2.0, 2.0, 10.0]);
    assert_eq!(m.cholesky(), &[2.0, 1.0, 0.0, 3.0]);
    assert_eq!(m.dim(), 2);
    assert_eq!(m.mean(), &[0.0, 0.0]);
}

#[test]
fn from_cholesky_errors() {
    let mu = [0.0, 0.0];
    for l in [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, f64::NAN]] {
        assert_eq!(
            MultivariateNormal::from_cholesky(&mu, &l),
            Err(StatError::NotPositiveDefinite { column: 1 })
        );
    }
    assert!(matches!(
        MultivariateNormal::from_cholesky(&mu, &[1.0, f64::INFINITY, 0.0, 1.0]),
        Err(StatError::NonFinite(_))
    ));
    assert_eq!(
        MultivariateNormal::from_cholesky(&mu, &[1.0, 0.0, 0.0]),
        Err(StatError::MismatchedLengths { a: 4, b: 3 })
    );
}

#[test]
fn from_cholesky_matches_new() {
    let m = MultivariateNormal::from_cholesky(&[1.0, -1.0], &[2.0, 1.0, 7.0, 3.0]).unwrap();
    assert_eq!(m.cov(), &[4.0, 2.0, 2.0, 10.0]);
    assert_eq!(m.cholesky(), &[2.0, 1.0, 0.0, 3.0]);
    assert_eq!(m, hand());
}

#[test]
fn from_cholesky_cov_past_f64_range() {
    // The products overflow with both signs: the entry is their sum (0, then −h²), never NaN.
    let c = |l: [f64; 9]| {
        let m = MultivariateNormal::from_cholesky(&[0.0; 3], &l).unwrap();
        [m.cov()[4], m.cov()[5], m.cov()[7], m.cov()[8]]
    };
    let (inf, h) = (f64::INFINITY, 1e200);
    let got = c([h, h, h, 0.0, h, -h, 0.0, 0.0, h]);
    assert_eq!(got, [inf, 0.0, 0.0, inf]);
    let got = c([h, h, h, 0.0, h, -2.0 * h, 0.0, 0.0, h]);
    assert_eq!(got, [inf, -inf, -inf, inf]);
}

#[test]
fn hand_example() {
    let m = hand();
    let x = [3.0, 2.0];
    assert!(close(m.mahalanobis_sq(&x).unwrap(), 13.0 / 9.0, 2.0));
    let ld = m.log_density(&x).unwrap();
    assert!(close(ld, -(12.0 * PI).ln() - 13.0 / 18.0, 4.0));
    assert!(close(
        m.density(&x).unwrap(),
        (-13.0f64 / 18.0).exp() / (12.0 * PI),
        4.0
    ));
    assert!(close(m.entropy(), 1.0 + (12.0 * PI).ln(), 4.0));
}

#[test]
fn p1_matches_normal() {
    for (mu, var) in [(0.0f64, 1.0f64), (3.0, 0.25), (-2.0, 1e4)] {
        let m = MultivariateNormal::new(&[mu], &[var]).unwrap();
        let n = Normal::new(mu, var.sqrt()).unwrap();
        for k in [-5.0, 0.0, 0.3, 7.0, 40.0] {
            let x = mu + k * var.sqrt();
            let (got, want) = (m.log_density(&[x]).unwrap(), n.log_density(x));
            assert!(
                (got - want).abs() <= 4.0 * EPS * want.abs().max(1.0),
                "log_density {mu} {var} {k}: {got} {want}"
            );
            let (got, want) = (m.density(&[x]).unwrap(), n.density(x));
            assert!(
                (got - want).abs() <= 4.0 * EPS * want.abs(),
                "density {mu} {var} {k}: {got} {want}"
            );
        }
        assert!(close(m.entropy(), n.entropy().unwrap(), 4.0));
    }
}

#[test]
fn density_tiny_variance_far_point() {
    let m = MultivariateNormal::new(&[0.0, 0.0], &[1e-300, 0.0, 0.0, 1e-300]).unwrap();
    let got = m.density(&[4e-149, 0.0]).unwrap();
    let truth = 5.837603707130402e-49;
    // Condition scale Σ|θ·∂ln f/∂θ|: 1600 (x₁) + 799.5 (cov₁₁) + 0.5 (cov₂₂).
    let k = 2400.0 * truth;
    let rel = (got - truth).abs() / truth;
    let r = (got - truth).abs() / (EPS * k);
    assert!(got.is_finite() && got > 0.0);
    assert!(
        rel <= 1e-14 || (rel <= 1e-12 && r <= 10.0),
        "{got} rel {rel} r {r}"
    );
}

#[test]
fn log_density_difference_overflow() {
    let m = MultivariateNormal::new(&[-1e308], &[1.5e308]).unwrap();
    let w = 1e308 / 1.5e308f64.sqrt();
    let want = -(0.5 * (2.0 * PI).ln() + 0.5 * 1.5e308f64.ln()) - 2.0 * w * w;
    let got = m.log_density(&[1e308]).unwrap();
    assert!(got.is_finite() && close(got, want, 4.0), "{got} {want}");
    assert_eq!(m.mahalanobis_sq(&[1e308]).unwrap(), f64::INFINITY);
}

#[test]
fn far_density_is_positive_zero() {
    let m = MultivariateNormal::new(&[0.0, 0.0], &I2).unwrap();
    for x0 in [1e9, 1e10, 1e100] {
        let d = m.density(&[x0, 0.0]).unwrap();
        assert!(d == 0.0 && d.is_sign_positive(), "{x0}: {d}");
    }
    let m = MultivariateNormal::new(&[-1e308], &[1.5e308]).unwrap();
    let d = m.density(&[1e308]).unwrap();
    assert!(d == 0.0 && d.is_sign_positive(), "{d}");
}

#[test]
fn infinite_x_exact_limits() {
    let m = hand();
    let inf = f64::INFINITY;
    for x in [[inf, 0.0], [0.0, -inf], [inf, -inf]] {
        assert_eq!(m.log_density(&x).unwrap(), -inf);
        assert_eq!(m.density(&x).unwrap(), 0.0);
        assert_eq!(m.mahalanobis_sq(&x).unwrap(), inf);
    }
}

// A product of the forward substitution overflows: `‖z‖` is past f64 at
// the first two points, and `z = (1e150, −1e150)` at the third.
#[test]
fn solve_overflow_on_the_way() {
    let inf = f64::INFINITY;
    let cov3 = [1., 2., 2., 2., 5., 5., 2., 5., 6.];
    for (m, x) in [
        (
            MultivariateNormal::new(&[0.0, 0.0], &[1e-4, 0.0, 0.0, 1.0]).unwrap(),
            &[1e307, 0.0][..],
        ),
        (
            MultivariateNormal::new(&[0.0; 3], &cov3).unwrap(),
            &[1.5e308, 0.0, 0.0][..],
        ),
    ] {
        assert_eq!(m.mahalanobis_sq(x).unwrap(), inf);
        assert_eq!(m.log_density(x).unwrap(), -inf);
        assert_eq!(m.density(x).unwrap(), 0.0);
    }
    let l = [1.0, 1e200, 0.0, 1e200];
    let m = MultivariateNormal::from_cholesky(&[0.0, 0.0], &l).unwrap();
    let d2 = m.mahalanobis_sq(&[1e150, 0.0]).unwrap();
    assert!(close(d2, 2e300, 4.0), "{d2}");
    assert!(m.log_density(&[1e150, 0.0]).unwrap().is_finite());
}

#[test]
fn x_errors() {
    let m = hand();
    assert_eq!(
        m.log_density(&[0.0]),
        Err(StatError::MismatchedLengths { a: 2, b: 1 })
    );
    assert_eq!(
        m.density(&[0.0]),
        Err(StatError::MismatchedLengths { a: 2, b: 1 })
    );
    assert_eq!(
        m.mahalanobis_sq(&[0.0; 3]),
        Err(StatError::MismatchedLengths { a: 2, b: 3 })
    );
    let nan = [f64::NAN, 0.0];
    assert!(m.log_density(&nan).unwrap().is_nan());
    assert!(m.density(&nan).unwrap().is_nan());
    assert!(m.mahalanobis_sq(&nan).unwrap().is_nan());
}

/// `(μ, Σ, x, [ln f, f, q, entropy])`.
type IllCase = (Vec<f64>, Vec<f64>, Vec<f64>, [f64; 4]);

/// Covariances with condition number near 1e8, truth from mpmath at 60
/// digits on the exact f64 inputs: `[[1, ρ], [ρ, 1]]`, `ρ = 1 − 2⁻²⁷`,
/// whose small eigenvector is orthogonal to `(1, 1)`, and `I₅ + 2e7·11ᵀ`.
fn ill_cases() -> [IllCase; 4] {
    let rho = 1.0 - 2f64.powi(-27);
    let s2 = alloc::vec![1.0, rho, rho, 1.0];
    let mut s5 = alloc::vec![2e7; 25];
    for j in 0..5 {
        s5[j * 5 + j] += 1.0;
    }
    let (mu2, mu5) = (alloc::vec![0.5, -0.25], alloc::vec![0.0; 5]);
    let t = 2f64.powi(-13);
    // [ln f, f, q, entropy]
    [
        (
            mu2.clone(),
            s2.clone(),
            alloc::vec![0.5 + t, -0.25 - t],
            [
                5.173_036_282_732_589,
                176.449_776_369_407_3,
                4.0,
                -6.173_036_282_732_589,
            ],
        ),
        (
            mu2,
            s2,
            alloc::vec![0.625, -0.125],
            [
                7.165_223_782_703_485,
                1_293.651_065_144_221_7,
                0.015_625_000_058_207_66,
                -6.173_036_282_732_589,
            ],
        ),
        (
            mu5.clone(),
            s5.clone(),
            alloc::vec![1.0, 2.0, 3.0, 4.0, 5.0],
            [
                -18.805_033_267_999_544,
                6.808_913_542_903_966e-9,
                10.000_000_45,
                16.305_033_042_999_546,
            ],
        ),
        (
            mu5,
            s5,
            alloc::vec![0.5, -0.5, 0.25, 0.0, -0.25],
            [
                -14.117_533_042_999_546,
                7.393_214_410_339_593e-7,
                0.625,
                16.305_033_042_999_546,
            ],
        ),
    ]
}

#[test]
fn ill_conditioned_matches_mpmath() {
    for (mu, cov, x, [ld, f, q, h]) in ill_cases() {
        let p = mu.len();
        let m = MultivariateNormal::new(&mu, &cov).unwrap();
        assert!(
            close(m.mahalanobis_sq(&x).unwrap(), q, 4.0),
            "p = {p}, x = {x:?}"
        );
        assert!(close(m.density(&x).unwrap(), f, 4.0), "p = {p}, x = {x:?}");
        assert!(
            close(m.log_density(&x).unwrap(), ld, 4.0),
            "p = {p}, x = {x:?}"
        );
        assert!(close(m.entropy(), h, 4.0), "p = {p}");
    }
}

#[test]
fn ill_conditioned_factor_matches_mpmath() {
    // Exact factors, cond₁(L·Lᵀ) 1.1e9 (p = 2) and 2.0e11 (p = 5); truth
    // from mpmath at 50 digits. The f64 solve is 1.7e-12 and 5.8e-12 off
    // `ln f` here.
    let l2 = [1.0, 1.0, 0.0, 2f64.powi(-13)];
    let d = [1.0, 0.5, 0.25, 0.125, 2f64.powi(-13)];
    let mut l5 = [0.0; 25];
    for j in 0..5 {
        for i in j..5 {
            l5[j * 5 + i] = if i == j { d[i] } else { 0.5 };
        }
    }
    // (L, μ, x, [ln f, f, q])
    let cases = [
        (
            &l2[..],
            &[-0.43, -0.873][..],
            &[0.631_827, 0.189_007][..],
            [
                5.522_134_395_105_616,
                250.168_426_020_022_1,
                3.301_803_771_528_655_2,
            ],
        ),
        (
            &l5[..],
            &[-0.794, 0.176, -0.99, -0.713, 0.549][..],
            &[-2.161_061, -1.119_832, -2.586_358, -2.467_208, -0.777_299][..],
            [
                5.041_752_185_745_007,
                154.740_912_446_241_24,
                7.066_703_157_741_181,
            ],
        ),
    ];
    for (l, mu, x, [ld, f, q]) in cases {
        let m = MultivariateNormal::from_cholesky(mu, l).unwrap();
        assert!(close(m.mahalanobis_sq(x).unwrap(), q, 4.0), "{x:?}");
        assert!(close(m.density(x).unwrap(), f, 4.0), "{x:?}");
        assert!(close(m.log_density(x).unwrap(), ld, 4.0), "{x:?}");
    }
}

#[test]
fn wide_variance_range() {
    // Correlation ρ = 1 − 2⁻²⁷ (cond ≈ 2.7e8 after scaling) with
    // variances 1e300 and 1e-300, from the covariance and from an exact
    // factor; truth from mpmath at 80 digits on the f64 inputs.
    let rho = 1.0 - 2f64.powi(-27);
    let t = 2f64.powi(-13);
    let x = [1e150 * t, -1e-150 * t];
    let m = MultivariateNormal::new(&[0.0, 0.0], &[1e300, rho, rho, 1e-300]).unwrap();
    assert!(close(
        m.mahalanobis_sq(&x).unwrap(),
        3.999_999_979_179_112,
        4.0
    ));
    assert!(close(
        m.log_density(&x).unwrap(),
        5.173_036_290_540_422,
        4.0
    ));
    assert!(close(m.density(&x).unwrap(), 176.449_777_747_097_7, 4.0));
    assert!(close(m.entropy(), -6.173_036_280_129_978, 4.0));
    let l = [1e150, 9.999_999_925_494_194e-151, 0.0, 1.220_703_125e-154];
    let m = MultivariateNormal::from_cholesky(&[0.0, 0.0], &l).unwrap();
    assert!(close(
        m.mahalanobis_sq(&x).unwrap(),
        3.999_999_985_098_839,
        4.0
    ));
    assert!(close(
        m.log_density(&x).unwrap(),
        5.173_036_288_320_524,
        4.0
    ));
    assert!(close(m.density(&x).unwrap(), 176.449_777_355_397_24, 4.0));
    // Uncorrelated: the scaled matrix is I, so the f64 path, which is
    // exact here (q = 1), whatever the spread of the variances.
    for (a, b) in [(1e6, 1e-6), (1e200, 1e-120), (1e300, 1e-300)] {
        let (mu, cov) = ([0.0, 0.0], [a, 0.0, 0.0, b]);
        let m = MultivariateNormal::new(&mu, &cov).unwrap();
        assert_eq!(
            m,
            MultivariateNormal::new_with(&mu, &cov, MvnPrecision::F64).unwrap()
        );
        assert_eq!(m.mahalanobis_sq(&[0.0, b.sqrt()]).unwrap(), 1.0);
    }
    for (a, b) in [(1e250, 1e-100), (1e300, 1e-300)] {
        let m = MultivariateNormal::from_cholesky(&[0.0, 0.0], &[a, 0.0, 0.0, b]).unwrap();
        assert_eq!(m.mahalanobis_sq(&[0.0, b]).unwrap(), 1.0);
        let want = -(2.0 * PI).ln() - (a * b).ln() - 0.5;
        assert!(close(m.log_density(&[0.0, b]).unwrap(), want, 4.0));
    }
}

#[test]
fn from_cholesky_row_wider_than_normal_range() {
    // L = [[1, 0], [a, b]] with a/b past 2^1022: scaling row 1 to unit
    // size makes b subnormal or 0, so Auto keeps the exact f64 path.
    // q = ((x₁ − a·x₀)/b)², ln f = −ln 2π − ln b − q/2.
    for (a, b, x, q) in [
        (1e200, 1e-120, [0.0, 1e-100], 1e40),
        (1e160, 1e-150, [0.0, 1e-100], 1e100),
        (1e300, 1e-300, [1.0, 1e300], 1.0),
    ] {
        let (mu, l) = ([0.0, 0.0], [1.0, a, 0.0, b]);
        let m = MultivariateNormal::from_cholesky(&mu, &l).unwrap();
        assert_eq!(
            m,
            MultivariateNormal::from_cholesky_with(&mu, &l, MvnPrecision::F64).unwrap()
        );
        assert!(close(m.mahalanobis_sq(&x).unwrap(), q, 4.0));
        let want = -(2.0 * PI).ln() - b.ln() - 0.5 * q;
        assert!(close(m.log_density(&x).unwrap(), want, 4.0));
    }
}

#[test]
fn near_null_direction_one_hager_step_misses() {
    // Σ = I − ½e₀e₀ᵀ − (1 − 1e-8)·vvᵀ, v = (0, −11, 2, 9)/√206: v is
    // orthogonal to 1 and to the alternating vector and v₀ = 0, so the
    // Hager step alone estimates cond ≈ 2 at cond₂ = 1e8. Truth: mpmath.
    let v = [0.0, -11.0, 2.0, 9.0];
    let mut cov = [0.0; 16];
    for j in 0..4 {
        for i in 0..4 {
            let id = if i == j { 1.0 } else { 0.0 };
            let e0 = if i == 0 && j == 0 { 0.5 } else { 0.0 };
            cov[j * 4 + i] = id - e0 - (1.0 - 1e-8) * v[i] * v[j] / 206.0;
        }
    }
    let m = MultivariateNormal::new(&[0.0; 4], &cov).unwrap();
    let x = [0.3, -0.7, 0.2, 0.9];
    assert!(close(
        m.mahalanobis_sq(&x).unwrap(),
        127_398_057.113_337_58,
        4.0
    ));
    assert!(close(
        m.log_density(&x).unwrap(),
        -63_699_022.675_508_96,
        4.0
    ));
    assert!(close(m.entropy(), -3.881_159_824_001_318, 4.0));
}

#[test]
fn f64_precision_keeps_the_f64_path() {
    // Values of the f64 path on the first case, 9e-10 off its ln f.
    let want = [
        5.173_036_288_320_524_5,
        176.449_777_355_397_26,
        3.999_999_985_098_839,
        -6.173_036_280_869_944,
    ];
    let (mu, cov, x, _) = ill_cases()[0].clone();
    let m = MultivariateNormal::new_with(&mu, &cov, MvnPrecision::F64).unwrap();
    let got = [
        m.log_density(&x).unwrap(),
        m.density(&x).unwrap(),
        m.mahalanobis_sq(&x).unwrap(),
        m.entropy(),
    ];
    for (g, w) in got.into_iter().zip(want) {
        assert!(close(g, w, 4.0), "{g} {w}");
    }
    // Well conditioned, Auto takes the same path.
    let auto = hand();
    let f64_only =
        MultivariateNormal::new_with(&[1.0, -1.0], &[4.0, 2.0, 2.0, 10.0], MvnPrecision::F64)
            .unwrap();
    assert_eq!(auto, f64_only);
}

#[test]
fn dd_path_far_and_huge_points() {
    let (mu, cov, _, _) = ill_cases()[0].clone();
    let m = MultivariateNormal::new(&mu, &cov).unwrap();
    // Along the small eigenvector `(1, −1)` q passes f64::MAX; along
    // `(1, 1)` it is `2·x²/(1 + ρ)`.
    for x in [[1e300, -1e300], [f64::MAX, -f64::MAX]] {
        assert_eq!(m.mahalanobis_sq(&x).unwrap(), f64::INFINITY);
        assert_eq!(m.log_density(&x).unwrap(), f64::NEG_INFINITY);
        assert_eq!(m.density(&x).unwrap(), 0.0);
    }
    let d2 = m.mahalanobis_sq(&[1e100, 1e100]).unwrap();
    assert!(
        close(d2, 1e200 * 2.0 / (1.0 + (1.0 - 2f64.powi(-27))), 4.0),
        "{d2}"
    );
}

#[test]
fn sample_errors() {
    let mut rng = CommonStatsRng::new(1, 0);
    assert_eq!(
        hand().sample(&mut rng, &mut [0.0; 3]),
        Err(StatError::MismatchedLengths { a: 2, b: 3 })
    );
}

#[test]
fn draws_finite_where_only_a_partial_sum_overflows() {
    const S: f64 = 1.7e308;
    let m = MultivariateNormal::from_cholesky(&[-S, -S], &[S, S, 0.0, S]).unwrap();
    let n = Normal::new(-S, S).unwrap();
    let (mut a, mut b) = (CommonStatsRng::new(3, 0), CommonStatsRng::new(3, 0));
    let mut out = [0.0; 2];
    let mut hit = 0;
    for _ in 0..20_000 {
        m.sample(&mut a, &mut out).unwrap();
        let first = n.sample(&mut b.clone());
        let (z0, z1) = (std_normal_draw(&mut b), std_normal_draw(&mut b));
        assert_eq!(out[0].to_bits(), first.to_bits(), "z0 {z0}");
        // out[1] = S·(z0 + z1 − 1), an f64 up to |z0 + z1 − 1| = 1.057.
        let r = z0 + z1 - 1.0;
        if r.abs() < 1.05 {
            assert!((out[1] / S - r).abs() < 1e-14, "{z0} {z1}: {}", out[1]);
            hit += usize::from(!(-S + (S * z0 + S * z1)).is_finite());
        }
    }
    assert!(hit > 100, "{hit}");
}
