use super::*;
use crate::accum::from_slice;

#[test]
fn moments_merge_equals_single() {
    let xs = [1., 2., 4., 8., 16., 3., 9.]; // skewed: g1 ≈ 0.908, g2 ≈ −0.327
    let whole: Moments = from_slice(&xs);
    let mut a: Moments = from_slice(&xs[..3]);
    a.merge(&from_slice::<Moments>(&xs[3..])).unwrap();
    assert!((a.skewness() - whole.skewness()).abs() < 1e-12);
    assert!((a.kurtosis_excess() - whole.kurtosis_excess()).abs() < 1e-12);
    assert!((a.var(Ddof::Sample) - whole.var(Ddof::Sample)).abs() < 1e-12);
    assert!((a.mean() - whole.mean()).abs() < 1e-13);
}
// The moments are about x̄ + c, so the mean must be that one: Sum/n rounds
// to 1000000.2009767722 here; the exact mean (Fraction) rounds to ...721.
#[test]
fn moments_two_pass_mean_corrected() {
    let xs = [1000000.0579989247, 1000000.5074357332, 1000000.0374956585];
    assert_eq!(Moments::two_pass::<true>(&xs).mean(), 1000000.2009767721);
}
/// 21 values 1e6 above a spread of about 1, with a paired axis; exact
/// moments from rational arithmetic on the f64 inputs.
const SHIFTED: [f64; 21] = [
    1000000.11912,
    1000000.502516,
    1000000.511823,
    1000000.860001,
    1000000.102637,
    1000000.223285,
    1000000.601031,
    1000000.556559,
    1000000.783373,
    1000000.547811,
    1000000.730539,
    1000000.768115,
    1000000.751026,
    1000000.586521,
    1000000.239934,
    1000000.614204,
    1000000.110737,
    1000000.816761,
    1000000.449655,
    1000000.814763,
    1000000.685178,
];
const SHIFTED_Y: [f64; 21] = [
    -500000.017001,
    -499999.884646,
    -499999.700879,
    -499998.645362,
    -499999.448482,
    -500000.099148,
    -499999.279208,
    -499999.666843,
    -499999.287165,
    -499999.545048,
    -499999.794979,
    -499999.627206,
    -500000.141129,
    -499999.485996,
    -499999.968328,
    -500000.008891,
    -499999.466653,
    -499999.436777,
    -499999.935843,
    -499999.273541,
    -499999.909285,
];
// The rounding of a mean 1e6 times the spread must not reach the deviations,
// whether the values are folded one by one or the parts are merged.
#[test]
fn shifted_data_streaming_and_merged() {
    let close = |what: &str, got: f64, want: f64| {
        assert!(
            (got - want).abs() <= 1e-14 * want.abs(),
            "{what}: {got:e} vs {want:e}"
        );
    };
    let (xs, k) = (&SHIFTED[..], 8);
    let merged = |f: fn(&[f64]) -> Moments| {
        let mut a = f(&xs[..k]);
        a.merge(&f(&xs[k..])).unwrap();
        a
    };
    for m in [
        from_slice::<Moments>(xs),
        merged(from_slice),
        merged(Moments::two_pass::<true>),
    ] {
        close("mean", m.mean(), 1000000.5416947143);
        close("var", m.var(Ddof::Population), 0.05870214385948968);
        close("skewness", m.skewness(), -0.6095902121796188);
        close("kurtosis", m.kurtosis_excess(), -0.8796706892557585);
    }
    let merged = |f: fn(&[f64]) -> Variance| {
        let mut a = f(&xs[..k]);
        a.merge(&f(&xs[k..])).unwrap();
        a
    };
    for v in [
        from_slice::<Variance>(xs),
        merged(from_slice),
        merged(Variance::from_slice_two_pass),
    ] {
        close("Variance var", v.var(Ddof::Population), 0.05870214385948968);
    }
    let co = |ps: &[(f64, f64)]| {
        let mut c = CoMoment::empty();
        for &p in ps {
            c.update(p);
        }
        c
    };
    let ps: alloc::vec::Vec<(f64, f64)> = xs.iter().copied().zip(SHIFTED_Y).collect();
    let mut c = co(&ps[..k]);
    c.merge(&co(&ps[k..])).unwrap();
    for c in [co(&ps), c] {
        close("cov", c.cov(Ddof::Population), 0.03210001605985007);
        close("r", c.pearson(), 0.37552954437248426);
    }
}
#[test]
fn comoment_merge_equals_single() {
    let pairs = [
        (1., 2.),
        (2., 1.),
        (3., 5.),
        (4., 4.),
        (5., 9.),
        (6., 7.),
        (7., 12.),
    ];
    let fold = |ps: &[(f64, f64)]| {
        let mut c = CoMoment::empty();
        for &p in ps {
            c.update(p);
        }
        c
    };
    let whole = fold(&pairs);
    // Three chunks: a merged mean only feeds a later merge, so two chunks
    // cannot see a wrong mean weight.
    let mut a = fold(&pairs[..2]);
    a.merge(&fold(&pairs[2..5])).unwrap();
    a.merge(&fold(&pairs[5..])).unwrap();
    assert_eq!(a.count(), 7);
    assert!((a.pearson() - whole.pearson()).abs() < 1e-12);
    assert!((a.cov(Ddof::Sample) - whole.cov(Ddof::Sample)).abs() < 1e-12);
}
