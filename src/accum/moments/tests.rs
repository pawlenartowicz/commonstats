use super::*;
use crate::accum::from_slice;
use alloc::format;
use alloc::vec::Vec;

#[test]
fn moments_constant_huge() {
    let m: Moments = from_slice(&[1e300; 5]);
    assert_eq!(m.var(Ddof::Sample), 0.0);
    assert!(
        from_slice::<Moments>(&[f64::INFINITY])
            .var(Ddof::Population)
            .is_nan()
    );
    assert!(
        from_slice::<Moments>(&[f64::NAN])
            .var(Ddof::Population)
            .is_nan()
    );
    assert!(from_slice::<Moments>(&[-0.0]).mean().is_sign_positive());
}
// `CommonStatsRng::uniform` exists only with the `dist` feature.
#[cfg(feature = "dist")]
#[test]
fn pearson_in_range() {
    // 2^400 ~ 2.6e120: exact scaling inside the documented range, where M2x·M2y
    // overflows, so r takes the two roots separately.
    let scale = 2f64.powi(400);
    let mut rng = crate::rng::CommonStatsRng::new(1, 0);
    for _ in 0..1000 {
        let len = 3 + rng.bounded(core::num::NonZeroU32::new(48).unwrap()) as usize;
        let x: Vec<f64> = (0..len).map(|_| rng.uniform() * 10.0 - 5.0).collect();
        let r = comoment_pairs(&x, &x).unwrap().pearson();
        assert!(r <= 1.0, "r = {r}");
        let y: Vec<f64> = (0..len).map(|_| rng.uniform()).collect();
        let r1 = comoment_pairs(&x, &y).unwrap().pearson();
        let xb: Vec<f64> = x.iter().map(|v| v * scale).collect();
        let yb: Vec<f64> = y.iter().map(|v| v * scale).collect();
        let big = comoment_pairs(&xb, &yb).unwrap().pearson();
        assert!((r1 - big).abs() < 1e-15, "{r1} vs {big}");
    }
}
#[test]
fn mean_of_nothing_is_nan() {
    let (mut v, mut m) = (Variance::empty(), Moments::empty());
    v.merge(&Variance::empty()).unwrap();
    m.merge(&Moments::empty()).unwrap();
    assert!(v.mean().is_nan() && m.mean().is_nan());
    assert!(Variance::from_slice_two_pass(&[]).mean().is_nan());
}
#[test]
fn variance_sample_matches_known() {
    // var([2,4,4,4,5,5,7,9]) sample = 32/7, pop = 4.0
    let v: Variance = from_slice(&[2., 4., 4., 4., 5., 5., 7., 9.]);
    assert!((v.var(Ddof::Population) - 4.0).abs() < 1e-13);
    assert!((v.var(Ddof::Sample) - 32.0 / 7.0).abs() < 1e-13);
}
#[test]
fn variance_merge_equals_single() {
    let xs = [2., 4., 4., 4., 5., 5., 7., 9.];
    let whole: Variance = from_slice(&xs);
    // Unequal 3/5 split: with equal halves a swapped mean weight cancels.
    let mut a: Variance = from_slice(&xs[..3]);
    a.merge(&from_slice::<Variance>(&xs[3..])).unwrap();
    assert!((a.var(Ddof::Sample) - whole.var(Ddof::Sample)).abs() < 1e-12);
    assert!((a.mean() - whole.mean()).abs() < 1e-14);
    assert_eq!(a.count(), 8);
}
/// Each reader against the rescaling slice function: within 1e-14 while
/// the spread is in the reader's range, NaN past it. Relative for the
/// scale-carrying readers; skewness and kurtosis are scale-free and near 0
/// here, so their error is taken against max(1, |value|).
#[test]
fn streaming_ranges() {
    const X0: [f64; 8] = [0.5, -1.0, 2.0, 3.5, -0.25, 4.0, 1.0, -2.5];
    const W0: [f64; 8] = [1.0, 0.5, -1.5, 2.0, 3.0, -0.5, 2.5, 1.5];
    use crate::descriptive as d;
    let check = |what: &str, got: f64, want: f64, ok: bool| {
        if ok {
            let unit = if what.ends_with("skew") || what.ends_with("kurt") {
                want.abs().max(1.0)
            } else {
                want.abs()
            };
            let r = (got - want).abs() / unit;
            assert!(r <= 1e-14, "{what}: {got:e} vs {want:e}");
        } else {
            assert!(got.is_nan(), "{what}: {got:e}, past the range");
        }
    };
    let scales = [
        1e-300,
        1e-200,
        1e-160,
        1e-100,
        1e-77,
        1.0,
        1e77,
        1e100,
        1e150,
        1e200,
        1e300,
        f64::MAX / 4.0,
    ];
    let mut inside = [0; 3];
    for s in scales {
        let x: Vec<f64> = X0.iter().map(|v| v * s).collect();
        let w: Vec<f64> = W0.iter().map(|v| v * s).collect();
        let merged = |f: fn(&[f64]) -> Moments| {
            let mut a = f(&x[..3]);
            a.merge(&f(&x[3..5])).unwrap();
            a.merge(&f(&x[5..])).unwrap();
            a
        };
        let mv = |xs: &[f64]| -> Variance { from_slice(xs) };
        let mut v3 = mv(&x[..3]);
        v3.merge(&mv(&x[3..5])).unwrap();
        v3.merge(&mv(&x[5..])).unwrap();
        let pairs: Vec<(f64, f64)> = x.iter().copied().zip(w.iter().copied()).collect();
        let co = |ps: &[(f64, f64)]| {
            let mut c = CoMoment::empty();
            for &p in ps {
                c.update(p);
            }
            c
        };
        let mut c3 = co(&pairs[..3]);
        c3.merge(&co(&pairs[3..5])).unwrap();
        c3.merge(&co(&pairs[5..])).unwrap();
        let (var, sd) = (
            d::var(&x, Ddof::Sample).unwrap(),
            d::sd(&x, Ddof::Sample).unwrap(),
        );
        let (sk, ku) = (d::skewness(&x).unwrap(), d::kurtosis_excess(&x).unwrap());
        let (cv, r) = (
            d::cov(&x, &w, Ddof::Sample).unwrap(),
            d::pearson(&x, &w).unwrap(),
        );
        for v in [from_slice::<Variance>(&x), v3] {
            let ok = spread_ok(v.spread_max, v.n, var_range);
            check(&format!("{s:e} var"), v.var(Ddof::Sample), var, ok);
            check(&format!("{s:e} sd"), v.sd(Ddof::Sample), sd, ok);
        }
        for m in [from_slice::<Moments>(&x), merged(from_slice)] {
            let sp = m.spread_max;
            let oks = [
                spread_ok(sp, m.n, moments_var_range),
                spread_ok(sp, m.n, skew_range),
                spread_ok(sp, m.n, kurt_range),
            ];
            for (k, ok) in oks.iter().enumerate() {
                inside[k] += *ok as usize;
            }
            check(&format!("{s:e} M var"), m.var(Ddof::Sample), var, oks[0]);
            check(&format!("{s:e} skew"), m.skewness(), sk, oks[1]);
            check(&format!("{s:e} kurt"), m.kurtosis_excess(), ku, oks[2]);
        }
        for c in [co(&pairs), c3] {
            let ok = c.in_range();
            check(&format!("{s:e} cov"), c.cov(Ddof::Sample), cv, ok);
            check(&format!("{s:e} r"), c.pearson(), r, ok);
        }
    }
    // n = 8: scales 1, 1e±77, 1e±100, 1e150 (var); 1, 1e±77, 1e±100 (skewness);
    // 1 (kurtosis), both paths.
    assert_eq!(inside, [12, 10, 2]);
    for xs in [&[1e300; 5][..], &[1e-300; 5], &[2.0; 3]] {
        let m: Moments = from_slice(xs);
        let v: Variance = from_slice(xs);
        assert_eq!(v.var(Ddof::Sample), 0.0);
        assert_eq!(v.sd(Ddof::Sample), 0.0);
        assert_eq!(m.var(Ddof::Sample), 0.0);
        assert!(m.skewness().is_nan() && m.kurtosis_excess().is_nan());
    }
}
/// n = 4096, scaled to sit one bit inside each end of each reader's range,
/// against the unscaled run to 1e-14. One value 1 first among zeros
/// (spread 1, the most rounding in the sums) tests the lower ends; zeros then
/// ones, merged as two halves (δ = 1, the largest merge products) the upper
/// ends. A range taken for a smaller count, or growing too slowly with it,
/// fails here.
#[test]
fn range_ends_at_n_4096() {
    let lower: Vec<f64> = (0..4096).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();
    let upper: Vec<f64> = (0..4096)
        .map(|i| if i < 2048 { 0.0 } else { 1.0 })
        .collect();
    let runs = |xs: &[f64]| {
        let mut m: Moments = from_slice(&xs[..2048]);
        m.merge(&from_slice(&xs[2048..])).unwrap();
        let mut v: Variance = from_slice(&xs[..2048]);
        v.merge(&from_slice(&xs[2048..])).unwrap();
        [
            (from_slice::<Moments>(xs), from_slice::<Variance>(xs)),
            (m, v),
        ]
    };
    let ranges = [
        var_range(13),
        moments_var_range(13),
        skew_range(13),
        kurt_range(13),
    ];
    for (r, (lo, hi)) in ranges.into_iter().enumerate() {
        for (base, k) in [(&lower, lo + 1), (&upper, hi - 1)] {
            let x: Vec<f64> = base.iter().map(|v| v * pow2(k)).collect();
            for ((m, v), (mu, vu)) in runs(&x).iter().zip(&runs(base)) {
                let (got, want) = match r {
                    0 => (
                        v.var(Ddof::Population),
                        vu.var(Ddof::Population) * pow2(2 * k),
                    ),
                    1 => (
                        m.var(Ddof::Population),
                        mu.var(Ddof::Population) * pow2(2 * k),
                    ),
                    2 => (m.skewness(), mu.skewness()),
                    _ => (m.kurtosis_excess(), mu.kurtosis_excess()),
                };
                let unit = if r < 2 {
                    want.abs()
                } else {
                    want.abs().max(1.0)
                };
                let err = (got - want).abs() / unit;
                assert!(err <= 1e-14, "range {r} at 2^{k}: {got:e} vs {want:e}");
            }
        }
    }
}
#[test]
fn two_pass_constant() {
    for x in [1.2344999999999999e-256, 1.8536059050318803] {
        let v = Variance::two_pass(&[x; 5]);
        assert_eq!(v.m2, 0.0);
        assert_eq!(v.mean(), x);
    }
}
#[test]
fn two_pass_constant_huge() {
    for x in [1e300, 1.1e300, f64::MAX / 8.0] {
        for n in [3_usize, 5, 7] {
            let v = Variance::two_pass(&[x; 7][..n]);
            assert_eq!((v.m2, v.mean()), (0.0, x), "x = {x:e}, n = {n}");
        }
    }
}
// The mean overflows for `f64::MAX`; the value decides, not the mean.
#[test]
fn repeated_value_is_constant_only_when_finite() {
    for n in [1_u8, 2, 3, 9] {
        let n = usize::from(n);
        for x in [1.5, f64::MAX, -f64::MAX, f64::INFINITY, f64::NEG_INFINITY] {
            let xs = &[x; 9][..n];
            let want = if x.is_finite() { 0.0 } else { f64::NAN };
            // Batch, streaming, and the two merged.
            let v = Variance::two_pass(xs);
            let m = Moments::two_pass::<true>(xs);
            let c = comoment_pairs(xs, xs).unwrap();
            let (sv, sm): (Variance, Moments) = (from_slice(xs), from_slice(xs));
            let mut sc = CoMoment::empty();
            xs.iter().for_each(|&x| sc.update((x, x)));
            let (mut mv, mut mm, mut mc) = (v.clone(), m.clone(), c.clone());
            mv.merge(&sv).unwrap();
            mm.merge(&sm).unwrap();
            mc.merge(&sc).unwrap();
            let p = Ddof::Population;
            for (route, (mean, var)) in [
                ("Variance batch", (v.mean(), v.var(p))),
                ("Variance streaming", (sv.mean(), sv.var(p))),
                ("Variance merged", (mv.mean(), mv.var(p))),
                ("Moments batch", (m.mean(), m.var(p))),
                ("Moments streaming", (sm.mean(), sm.var(p))),
                ("Moments merged", (mm.mean(), mm.var(p))),
                ("CoMoment batch", (c.x.mean(), c.cov(p))),
                ("CoMoment streaming", (sc.x.mean(), sc.cov(p))),
                ("CoMoment merged", (mc.x.mean(), mc.cov(p))),
            ] {
                assert_eq!(mean, x, "{route}: mean of {n} times {x}");
                assert!(
                    var == want || (var.is_nan() && want.is_nan()),
                    "{route}: variance {var} of {n} times {x}"
                );
            }
        }
    }
}
#[test]
fn two_pass_spread_near_one_ulp() {
    // Exact M2 (Fraction arithmetic) of 1 + {0, 2, 3}·2⁻⁵²; Sum/n alone is off by 29 %.
    let u = f64::EPSILON;
    let v = Variance::two_pass(&[1.0, 1.0 + 2.0 * u, 1.0 + 3.0 * u]);
    let exact = 2.300844306894618e-31;
    assert!((v.m2 - exact).abs() <= 1e-14 * exact, "{}", v.m2);
}
#[test]
fn two_pass_large_values_unchanged() {
    let v = Variance::two_pass(&[1e150, 1.5e150, 0.7e150, 1.2e150]);
    assert_eq!(
        (v.mean.to_bits(), v.m2.to_bits()),
        (6851525046121204775, 9088333362111058569)
    );
}
#[test]
fn two_pass_agrees_with_streaming() {
    let xs = [1e8, 1e8 + 1.0, 1e8 + 2.0];
    let tp = Variance::from_slice_two_pass(&xs);
    let st: Variance = from_slice(&xs);
    assert!((tp.var(Ddof::Sample) - st.var(Ddof::Sample)).abs() < 1e-6);
    assert!((tp.var(Ddof::Sample) - 1.0).abs() < 1e-6);
}
