//! p-values across many tests: `p_adjust_bh` against R `p.adjust(p, "BH")`
//! (gated against scipy at generation, `scripts/gen_oracle.py multi`);
//! `null_z` against numpy; `p_fwe` and `min_p_value` against direct counts by
//! their definitions; `sign_flip_draws` at its edges.
use commonstats::StatError;
use commonstats::p_adjust_bh;
use serde::Deserialize;

mod common;
use common::{Tol, assert_close, load};

#[derive(Deserialize)]
struct Fixture {
    bh: Vec<Bh>,
    null_z: Vec<NullZ>,
}

#[derive(Deserialize)]
struct Bh {
    p: Vec<f64>,
    q: Vec<f64>,
}

#[derive(Deserialize)]
struct NullZ {
    null: Vec<f64>,
    z: f64,
}

fn fixture() -> Fixture {
    load("multi")
}

#[test]
fn p_adjust_bh_matches_r() {
    let f = fixture();
    let mut checked = 0;
    for case in &f.bh {
        let q = p_adjust_bh(&case.p).unwrap();
        for (i, (&got, &want)) in q.iter().zip(&case.q).enumerate() {
            assert_close(
                &format!("bh m={} i={i}", case.p.len()),
                got,
                want,
                // R's JSON output keeps 15 significant digits.
                Tol {
                    rel: 1e-14,
                    abs: 0.0,
                },
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 164);
    assert_eq!(p_adjust_bh(&[]).unwrap(), Vec::<f64>::new());
    for bad in [f64::NAN, -0.1, 1.5] {
        assert!(matches!(
            p_adjust_bh(&[0.2, bad]),
            Err(StatError::DomainError(_))
        ));
    }
}

mod resample {
    use super::*;
    use commonstats::resample::{min_p_value, null_z, p_fwe, sign_flip_draws};

    /// The z of a null does not depend on its unit, and constant draws have sd 0
    /// whatever their mean rounds to.
    #[test]
    fn null_z_at_any_scale_and_on_constant_draws() {
        // Shuffled draws MAX, 0 and 1: z = −(4/3)/(√2/3) = −2√2, the 1 far below an ulp.
        let z = null_z(&[-f64::MAX, f64::MAX, 0.0, 1.0]).unwrap();
        assert!((z + 8f64.sqrt()).abs() <= 1e-14, "MAX: {z}");
        for s in [1.0, 1e200, -1e200, 1e-200, 5e307, 4e-320] {
            // Shuffled draws s and 2s: mean 1.5·s, sd s/2.
            let z = null_z(&[3.0 * s, s, 2.0 * s]).unwrap();
            let want = 3.0 * s.signum();
            assert!((z - want).abs() <= 1e-15 * 3.0, "scale {s:e}: {z}");
        }
        assert!(null_z(&[0.1; 4]).unwrap().is_nan());
        assert_eq!(null_z(&[1.0, 0.1, 0.1, 0.1]).unwrap(), f64::INFINITY);
        assert_eq!(null_z(&[-1.0, 0.1, 0.1, 0.1]).unwrap(), f64::NEG_INFINITY);
        assert!(null_z(&[1.0, f64::NAN, 0.1]).unwrap().is_nan());
        assert!(null_z(&[1.0, f64::INFINITY, 0.1]).unwrap().is_nan());
    }

    #[test]
    fn null_z_matches_numpy() {
        let f = fixture();
        for case in &f.null_z {
            let got = null_z(&case.null).unwrap();
            let label = format!("null_z B={}", case.null.len());
            assert_close(
                &label,
                got,
                case.z,
                Tol {
                    rel: 1e-12,
                    abs: 0.0,
                },
            );
        }
        assert_eq!(f.null_z.len(), 4);
        // One shuffled draw: zero sd, z = ±∞, or NaN when s_0 equals the mean.
        assert_eq!(null_z(&[2.0, 1.0]).unwrap(), f64::INFINITY);
        assert_eq!(null_z(&[0.0, 1.0]).unwrap(), f64::NEG_INFINITY);
        assert!(null_z(&[1.0, 1.0]).unwrap().is_nan());
        assert!(null_z(&[1.0, 2.0, f64::NAN]).unwrap().is_nan());
        for short in [&[][..], &[1.0][..]] {
            assert!(matches!(null_z(short), Err(StatError::DomainError(_))));
        }
    }

    /// A NaN made at run time, which on x86-64 has its sign bit set.
    fn runtime_nan() -> f64 {
        std::hint::black_box(0.0f64) / std::hint::black_box(0.0f64)
    }

    #[test]
    fn p_fwe_counts_the_max_null() {
        let null = [0.5, 2.0, 1.0, 3.0, 2.0];
        let stat = [2.0, 3.0, 0.0, 3.5, f64::NAN];
        let p = p_fwe(&null, &stat, None).unwrap();
        assert_eq!(p[..4], [3.0 / 5.0, 1.0 / 5.0, 1.0, 0.0]);
        assert!(p[4].is_nan());
        assert_eq!(p_fwe(&null, &[], None).unwrap(), Vec::<f64>::new());
        // A NaN draw counts as extreme for every stat, whatever its sign bit.
        for nan in [f64::NAN, -f64::NAN, runtime_nan()] {
            let null = [1.0, 2.0, nan, 3.0];
            assert_eq!(
                p_fwe(&null, &[2.5, 0.0, 9.0], None).unwrap(),
                [0.5, 1.0, 0.25]
            );
        }
        assert!(matches!(
            p_fwe(&[], &stat, None),
            Err(StatError::DomainError(_))
        ));
    }

    /// `min_p_value` by its definition, `O(K·B²)`, NaN draws counted as
    /// extreme, NaN for a NaN observed draw.
    fn direct_min_p(nulls: &[&[f64]]) -> f64 {
        let b = nulls[0].len();
        if nulls.iter().any(|s| s[0].is_nan()) {
            return f64::NAN;
        }
        let m: Vec<f64> = (0..b)
            .map(|draw| {
                nulls
                    .iter()
                    .map(|s| {
                        let n = s.iter().filter(|&&x| x.is_nan() || x >= s[draw]);
                        if s[draw].is_nan() {
                            0.0
                        } else {
                            n.count() as f64 / b as f64
                        }
                    })
                    .fold(f64::INFINITY, f64::min)
            })
            .collect();
        m.iter().filter(|&&x| x <= m[0]).count() as f64 / b as f64
    }

    /// Three nulls of seven draws with ties inside each null and across
    /// draws; `K = 1` is the null's own p of draw 0, a run-time NaN draw included;
    /// empty and unequal inputs are refused.
    #[test]
    fn min_p_value_matches_a_direct_count() {
        let a = [2.0, 1.0, 3.0, 2.0, 0.5, 2.0, 4.0];
        let b = [1.5, 1.5, 0.2, 2.5, 1.5, 0.1, 0.3];
        let c = [0.7, 0.9, 0.7, 0.1, 0.7, 2.0, 0.7];
        let d = [0.7, runtime_nan(), 0.7, 0.1, 0.9, 2.0, 0.7];
        let mut checked = 0usize;
        for nulls in [
            vec![&a[..], &b[..], &c[..]],
            vec![&c[..], &a[..]],
            vec![&b[..], &c[..]],
            vec![&d[..], &b[..]],
        ] {
            let got = min_p_value(&nulls, None).unwrap();
            assert_eq!(got, direct_min_p(&nulls), "K = {}", nulls.len());
            checked += 1;
        }
        // `d`: the NaN draw counts as extreme, 5 numbers ≥ 0.7 plus the NaN.
        for (s, own) in [
            (&a, 5.0 / 7.0),
            (&b, 4.0 / 7.0),
            (&c, 6.0 / 7.0),
            (&d, 6.0 / 7.0),
        ] {
            assert_eq!(min_p_value(&[&s[..]], None).unwrap(), own);
            assert_eq!(own, direct_min_p(&[&s[..]]));
            checked += 1;
        }
        assert_eq!(checked, 8);
        // A NaN observed draw in any null gives NaN.
        let e = [runtime_nan(), 1.0, 2.0, 0.5, 0.9, 2.0, 0.7];
        assert!(min_p_value(&[&a[..], &e[..]], None).unwrap().is_nan());
        assert!(min_p_value(&[&e[..]], None).unwrap().is_nan());
        assert!(matches!(
            min_p_value(&[], None),
            Err(StatError::DomainError(_))
        ));
        assert!(matches!(
            min_p_value(&[&[][..]], None),
            Err(StatError::DomainError(_))
        ));
        assert_eq!(
            min_p_value(&[&a[..], &b[..6]], None),
            Err(StatError::MismatchedLengths { a: 7, b: 6 })
        );
    }

    #[test]
    fn sign_flip_draws_edges() {
        assert_eq!(sign_flip_draws(63, u64::MAX), (1u64 << 63, true));
        assert_eq!(sign_flip_draws(64, u64::MAX), (u64::MAX, false));
        assert_eq!(sign_flip_draws(10, 1024), (1024, true));
        assert_eq!(sign_flip_draws(10, 1023), (1023, false));
        assert_eq!(sign_flip_draws(0, 1), (1, true));
    }

    /// With errors, values no further apart than the sum of theirs tie, and
    /// nothing else does; a bad error is refused.
    #[test]
    fn errors_set_the_ties() {
        let null = [1.0, 1.0 - 2.5e-9, 1.0 - 1e-7, 0.0, runtime_nan()];
        let err = [1e-9, 2e-9, 2e-9, 0.0, 0.0];
        // 1 − 2.5e-9 ties 1 with an error of 1e-9 and not without one.
        let p = p_fwe(&null, &[1.0, 1.0], Some((&err, &[1e-9, 0.0]))).unwrap();
        assert_eq!(p, [3.0 / 5.0, 2.0 / 5.0]);
        // Per draw 3/5, 3/5, 4/5, 1 and 0 (NaN): three are at most the first.
        assert_eq!(min_p_value(&[&null], Some(&[&err])).unwrap(), 3.0 / 5.0);
        // An infinite value ties only with itself.
        let inf = [f64::INFINITY, 1e300, f64::NEG_INFINITY];
        let e = [f64::INFINITY, 1.0, f64::INFINITY];
        assert_eq!(
            p_fwe(&inf, &inf, Some((&[1.0; 3], &e))).unwrap(),
            [1.0 / 3.0, 2.0 / 3.0, 1.0]
        );

        let ok: &[f64] = &[0.0; 5];
        for bad in [-1e-9, f64::NAN] {
            let bad: &[f64] = &[0.0, 0.0, bad, 0.0, 0.0];
            for err in [(bad, ok), (ok, bad)] {
                assert!(matches!(
                    p_fwe(&null, &null, Some(err)),
                    Err(StatError::DomainError(_))
                ));
            }
            assert!(matches!(
                min_p_value(&[&null], Some(&[bad])),
                Err(StatError::DomainError(_))
            ));
        }
        let short: &[f64] = &[0.0; 4];
        for err in [(short, ok), (ok, short)] {
            assert!(matches!(
                p_fwe(&null, &null, Some(err)),
                Err(StatError::MismatchedLengths { .. })
            ));
        }
        for errs in [&[short][..], &[ok, ok]] {
            assert!(matches!(
                min_p_value(&[&null], Some(errs)),
                Err(StatError::MismatchedLengths { .. })
            ));
        }
    }
}
