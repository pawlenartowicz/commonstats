use super::moments::{CoMoment, Moments, Variance};
use super::simple::{Count, MinMax, Sum};
use super::*;
use crate::descriptive::Ddof;
use crate::resample::BootDist;
use alloc::format;
use alloc::vec::Vec;

const NAN: f64 = f64::NAN;
const INF: f64 = f64::INFINITY;

/// Three contiguous chunks of `xs`, each folded by `fold`, merged left to right.
fn merged3<T: Copy, A: Mergeable>(xs: &[T], fold: impl Fn(&[T]) -> A) -> A {
    let (a, b) = (xs.len() / 3, 2 * xs.len() / 3);
    let mut acc = fold(&xs[..a]);
    acc.merge(&fold(&xs[a..b])).unwrap();
    acc.merge(&fold(&xs[b..])).unwrap();
    acc
}

fn co(ps: &[(f64, f64)]) -> CoMoment {
    let mut c = CoMoment::empty();
    for &p in ps {
        c.update(p);
    }
    c
}

/// `f` of every way a NaN can reach the state: at the first, a middle and
/// the last value of a single pass, in either `merge` operand, and merged
/// with `empty()` on either side.
fn states<A: Accumulator<Item = f64> + Clone>(fresh: impl Fn() -> A, mut f: impl FnMut(&str, A)) {
    let fold = |xs: &[f64]| {
        let mut a = fresh();
        for &x in xs {
            a.update(x);
        }
        a
    };
    for (i, xs) in [
        [NAN, 1.0, 2.0, 3.0],
        [1.0, 2.0, NAN, 3.0],
        [1.0, 2.0, 3.0, NAN],
    ]
    .iter()
    .enumerate()
    {
        f(&format!("pass {i}"), fold(xs));
    }
    let (clean, dirty) = (fold(&[1.0, 2.0, 3.0]), fold(&[4.0, NAN]));
    let mut a = clean.clone();
    a.merge(&dirty).unwrap();
    f("merge right", a);
    let mut a = dirty.clone();
    a.merge(&clean).unwrap();
    f("merge left", a);
    let mut a = A::empty();
    a.merge(&dirty).unwrap();
    f("empty left", a);
    let mut a = dirty.clone();
    a.merge(&A::empty()).unwrap();
    f("empty right", a);
}

#[test]
fn nan_reaches_every_reader() {
    states(Count::empty, |w, a| assert!(a.finalize() >= 2, "{w}"));
    assert_eq!(from_slice::<Count>(&[1.0, NAN, 3.0]).finalize(), 3);
    states(Sum::empty, |w, a| assert!(a.finalize().is_nan(), "{w}"));
    states(MinMax::empty, |w, a| {
        let (lo, hi) = a.finalize().unwrap();
        assert!(lo.is_nan() && hi.is_nan(), "{w}");
    });
    states(Variance::empty, |w, a| {
        for v in [a.mean(), a.var(Ddof::Sample), a.var(Ddof::Population)] {
            assert!(v.is_nan(), "{w}");
        }
    });
    states(Moments::empty, |w, a| {
        for v in [
            a.mean(),
            a.var(Ddof::Sample),
            a.skewness(),
            a.kurtosis_excess(),
        ] {
            assert!(v.is_nan(), "{w}");
        }
    });
    let hist = || Histogram::new(0.0, 4.0, 4).unwrap();
    states(hist, |w, a| {
        let r = a.finalize();
        assert_eq!(r.nan, 1, "{w}");
        assert!(a.ecdf().iter().all(|v| v.is_nan()), "{w}");
        for norm in [
            crate::density::Norm::Count,
            crate::density::Norm::Probability,
            crate::density::Norm::Density,
        ] {
            assert!(r.values(norm).iter().all(|v| v.is_nan()), "{w}");
        }
    });
    states(TDigest::empty, |w, a| {
        assert_eq!(a.nan_count(), 1, "{w}");
        let r = a.finalize();
        assert_eq!(r.nan_count(), 1, "{w}");
        for v in [
            a.min(),
            a.max(),
            a.cdf(1.5),
            a.quantile(0.5).unwrap(),
            a.quantile(0.0).unwrap(),
        ] {
            assert!(v.is_nan(), "{w}");
        }
        for v in [r.min(), r.max(), r.cdf(1.5), r.quantile(0.5).unwrap()] {
            assert!(v.is_nan(), "{w}");
        }
        assert!(
            quantile_edges(&a, 2).unwrap().iter().all(|v| v.is_nan()),
            "{w}"
        );
    });
    states(
        || BootDist::new(0.9).unwrap(),
        |w, a| {
            let ci = a.finalize();
            assert!(ci.lower.is_nan() && ci.upper.is_nan(), "{w}");
        },
    );
    // Pairs: a NaN in x, then in y.
    for k in 0..2 {
        let mut ps = [
            (1.0, 2.0),
            (2.0, 1.0),
            (3.0, 5.0),
            (4.0, 4.0),
            (5.0, 9.0),
            (6.0, 7.0),
        ];
        for i in [0, 2, 5] {
            let mut q = ps;
            if k == 0 {
                q[i].0 = NAN;
            } else {
                q[i].1 = NAN;
            }
            for c in [co(&q), merged3(&q, co)] {
                assert!(
                    c.cov(Ddof::Sample).is_nan() && c.pearson().is_nan(),
                    "{k} {i}"
                );
            }
        }
        ps[1] = if k == 0 { (NAN, 1.0) } else { (2.0, NAN) };
        for (l, r) in [
            (co(&ps[..3]), CoMoment::empty()),
            (CoMoment::empty(), co(&ps[..3])),
        ] {
            let mut c = l;
            c.merge(&r).unwrap();
            assert!(c.cov(Ddof::Sample).is_nan() && c.pearson().is_nan(), "{k}");
        }
    }
}

#[test]
fn stream_mean_carries_inf() {
    for (xs, want) in [
        ([1.0, INF, 2.0], INF),
        ([1.0, -INF, 2.0], -INF),
        ([1.0, INF, -INF], NAN),
    ] {
        let v: Variance = from_slice(&xs);
        let m: Moments = from_slice(&xs);
        for got in [v.mean(), m.mean()] {
            assert!(
                got == want || (got.is_nan() && want.is_nan()),
                "{xs:?}: {got}"
            );
        }
        assert!(
            v.var(Ddof::Sample).is_nan() && m.var(Ddof::Sample).is_nan(),
            "{xs:?}"
        );
        let c = co(&[(xs[0], 1.0), (xs[1], 2.0), (xs[2], 4.0)]);
        assert!(
            c.cov(Ddof::Sample).is_nan() && c.pearson().is_nan(),
            "{xs:?}"
        );
    }
    // The ±inf merge path: one value per chunk.
    for (xs, want) in [([1.0, INF, 2.0], INF), ([-1.0, -INF, -2.0], -INF)] {
        let v = merged3(&xs, from_slice::<Variance>);
        let m = merged3(&xs, from_slice::<Moments>);
        assert!(v.mean() == want && m.mean() == want, "{xs:?}");
        assert!(
            v.var(Ddof::Sample).is_nan() && m.var(Ddof::Sample).is_nan(),
            "{xs:?}"
        );
    }
    let big: Vec<f64> = [0.5, -1.0, 2.0, 3.5, -0.25, 4.0, 1.0, -2.5]
        .iter()
        .map(|v| v * 4.4942328371557893e307)
        .collect();
    // The mean rounded once; Welford's running mean may sit an ulp or two off.
    let want = 4.072898508672434e307;
    for got in [
        from_slice::<Variance>(&big).mean(),
        from_slice::<Moments>(&big).mean(),
        merged3(&big, from_slice::<Variance>).mean(),
        merged3(&big, from_slice::<Moments>).mean(),
    ] {
        assert!((got - want).abs() <= 4.0 * f64::EPSILON * want, "{got:e}");
    }
    let near_max = [f64::MAX, f64::MAX, -f64::MAX, 1.0];
    assert!(from_slice::<Variance>(&near_max).mean().is_finite());
    assert!(from_slice::<Moments>(&near_max).mean().is_finite());
}

// Bits of the moment readers on finite data, so any change to them is seen:
// per sample and path, Variance mean, var; Moments mean,
// var, skewness, kurtosis; CoMoment cov, pearson; Sum. Kurtosis of samples
// 2, 6 and 8 is NaN: its spread is past the documented range for its count.
const FINITE_BITS: &str = "
0 slice be0422737aabdc34 3c655b2522daf78e be0422737aabdc34 3c655b2522daf78e 0000000000000000 c000000000000000 3c608ce2ffac35de 3ff0000000000000 be1422737aabdc33
0 merge3 be0422737aabdc34 3c655b2522daf78e be0422737aabdc34 3c655b2522daf78e 0000000000000000 c000000000000000 3c608ce2ffac35de 3ff0000000000000 be1422737aabdc33
1 slice 446fcf8cebe0fe54 48d4b6ee0f7d6475 446fcf8cebe0fe54 48d4b6ee0f7d6475 3fc2ca805d98dc41 bff346fc85cbcc49 4888189b9399d8a4 3f8e7c6ffee5b5a1 44cad71ee705d697
1 merge3 446fcf8cebe0fe54 48d4b6ee0f7d6473 446fcf8cebe0fe54 48d4b6ee0f7d6473 3fc2ca805d98dc41 bff346fc85cbcc41 4888189b9399d8a1 3f8e7c6ffee5b59e 44cad71ee705d697
2 slice 2c8707fd2513c143 198052d08c11d290 2c8707fd2513c143 198052d08c11d290 3fa7b4fcdffca178 7ff8000000000000 1970c3b0ad3134d5 3fe096aad309ca61 2cf340ad9cfe838d
2 merge3 2c8707fd2513c142 198052d08c11d293 2c8707fd2513c142 198052d08c11d293 3fa7b4fcdffca16c 7ff8000000000000 1970c3b0ad3134d6 3fe096aad309ca61 2cf340ad9cfe838d
3 slice 494905f53bf09e39 5289a266b2a0f55c 494905f53bf09e39 5289a266b2a0f55d bfbcfa7fa29bf019 bff33e449bd61106 5278ca2e15039729 3fc72f05624e7136 49bf1566a074e48b
3 merge3 494905f53bf09e39 5289a266b2a0f55f 494905f53bf09e39 5289a266b2a0f560 bfbcfa7fa29bf008 bff33e449bd6110b 5278ca2e15039729 3fc72f05624e7135 49bf1566a074e48b
4 slice c103b894146c51b7 42785edd2ff23b11 c103b894146c51b7 42785edd2ff23b11 3fc1fec4f98aedb9 bfb40d6d52adbd20 426e4878c110e36b 3fe3673c12f30539 c18054daa0e9b3ab
4 merge3 c103b894146c51b7 42785edd2ff23b10 c103b894146c51b7 42785edd2ff23b0f 3fc1fec4f98aedb7 bfb40d6d52adbd60 426e4878c110e36a 3fe3673c12f3053a c18054daa0e9b3ab
5 slice 473b313c4e1b2148 4e6ce4591670422e 473b313c4e1b2148 4e6ce4591670422e bf70d877263b7c0d bff3f4df1515b915 4e55146546cc67d4 3fbf382f31b307bb 47bc0ac6308bfa52
5 merge3 473b313c4e1b2148 4e6ce45916704230 473b313c4e1b2148 4e6ce45916704230 bf70d877263b7b6a bff3f4df1515b918 4e55146546cc67d0 3fbf382f31b307b5 47bc0ac6308bfa52
6 slice 52c794ac358ef28c 661dbc1799bb3c25 52c794ac358ef28c 661dbc1799bb3c25 3f82d777e1b9397e 7ff8000000000000 660ef3568fa43df8 3fe15d3eb7a16a8d 534d33193e520259
6 merge3 52c794ac358ef28d 661dbc1799bb3c29 52c794ac358ef28d 661dbc1799bb3c27 3f82d777e1b9398d 7ff8000000000000 660ef3568fa43df3 3fe15d3eb7a16a89 534d33193e520259
7 slice 3bad448681e094fd 375140491698a0d1 3bad448681e094fd 375140491698a0d1 bfb0e76c50003e64 bff3ba0ce5b11d9f 3742b790e9b934a6 3fc9b986f71eb433 3c3517e2f09a5b61
7 merge3 3bad448681e094fd 375140491698a0cf 3bad448681e094fd 375140491698a0ce bfb0e76c50003e68 bff3ba0ce5b11d9a 3742b790e9b934a8 3fc9b986f71eb438 3c3517e2f09a5b61
8 slice 2f80a2dc021fd3ff 1fa55333152d2874 2f80a2dc021fd3ff 1fa55333152d2874 3fa76346456902b8 7ff8000000000000 1f987b7afecebd42 3fe3b886f6536c2b 300b6c76ab80777c
8 merge3 2f80a2dc021fd400 1fa55333152d2877 2f80a2dc021fd400 1fa55333152d2877 3fa76346456902bb 7ff8000000000000 1f987b7afecebd41 3fe3b886f6536c27 300b6c76ab80777c
9 slice 34af225358e70e85 2954bb8343ef16f1 34af225358e70e85 2954bb8343ef16f1 3fb993d8fbd9654f bff27a74d8820144 2946763d7f0f6471 3fc89c4dac4a1846 353cd2c7294de871
9 merge3 34af225358e70e85 2954bb8343ef16f0 34af225358e70e85 2954bb8343ef16ef 3fb993d8fbd9654c bff27a74d882013b 2946763d7f0f646e 3fc89c4dac4a1845 353cd2c7294de871
10 slice 435de0b0d8b85760 4781ff0f28400213 435de0b0d8b85760 4781ff0f28400213 bf9c2a5b672576b4 bfde8614ba15fec0 47733a625c2809cf 3fe16e9a9c5fab6e 43eec0c60711bdfa
10 merge3 435de0b0d8b85764 4781ff0f28400216 435de0b0d8b85764 4781ff0f28400216 bf9c2a5b672576a0 bfde8614ba15fef0 47733a625c2809d1 3fe16e9a9c5fab6e 43eec0c60711bdfa
11 slice 4d311a8c4990ed5e 5a58ed237d714b23 4d311a8c4990ed5e 5a58ed237d714b24 3fa56e509582363d bff34fc170085794 5a53cc44266939af 3fd171b3c966588a 4dc35785a531646e
11 merge3 4d311a8c4990ed5e 5a58ed237d714b28 4d311a8c4990ed5e 5a58ed237d714b29 3fa56e5095823638 bff34fc1700857a2 5a53cc44266939ad 3fd171b3c9665888 4dc35785a531646e
12 slice 49542b24b320d54d 535035e16681a0f7 49542b24b320d54d 535035e16681a0f7 3f9a442f67d5e62d bfcc204861048f20 5343b2fa494749b5 3fe2f0100c0b297d 49e8e5414d1c874f
12 merge3 49542b24b320d551 535035e16681a0f6 49542b24b320d551 535035e16681a0f6 3f9a442f67d5e68c bfcc204861048ed0 5343b2fa494749b5 3fe2f0100c0b297b 49e8e5414d1c874f
13 slice 392d0b9670d8e1db 3250f891d23b26be 392d0b9670d8e1db 3250f891d23b26be bfa96ff24198bb08 bff35421109cb2fd 3244c1508eaf499e 3fcb3e01f1d66704 39c366bd7d60dedd
13 merge3 392d0b9670d8e1db 3250f891d23b26be 392d0b9670d8e1db 3250f891d23b26be bfa96ff24198bb09 bff35421109cb2f7 3244c1508eaf4996 3fcb3e01f1d666fb 39c366bd7d60dedd
14 slice 4334daac568ccf91 474a2c92cb2acadf 4334daac568ccf91 474a2c92cb2acadf bfa0a6a178f7c233 bfc534c7799e5610 4740d69e067af8d7 3fe488371a806344 43ce04c51295b0c2
14 merge3 4334daac568ccf8a 474a2c92cb2acada 4334daac568ccf8a 474a2c92cb2acada bfa0a6a178f7c23c bfc534c7799e5590 4740d69e067af8d9 3fe488371a806348 43ce04c51295b0c2
15 slice 37f34c8f2959edd6 2fdb66d9e833f77f 37f34c8f2959edd6 2fdb66d9e833f77f bf81cd1f67eb0eff bff186a719a7d465 2fcdcdd06da726e1 3fc72e43bbbe3ba6 388dbd7a9d391502
15 merge3 37f34c8f2959edd6 2fdb66d9e833f77e 37f34c8f2959edd6 2fdb66d9e833f77e bf81cd1f67eb0ef3 bff186a719a7d46a 2fcdcdd06da726ea 3fc72e43bbbe3bae 388dbd7a9d391502
16 slice 38894c57a4882c1b 31b27f7f7feb35bd 38894c57a4882c1b 31b27f7f7feb35bd bfab662562111795 3fb6ceedcc938ac0 31a4fd933559c657 3fe337b28f6578fb 3924cd4610c9f843
16 merge3 38894c57a4882c1a 31b27f7f7feb35bb 38894c57a4882c1a 31b27f7f7feb35ba bfab6625621117a1 3fb6ceedcc938ae0 31a4fd933559c656 3fe337b28f6578ff 3924cd4610c9f843
17 slice 4cca815dccefe30b 598da7ad5826f9a1 4cca815dccefe30b 598da7ad5826f9a1 bf9add060d0ca1a8 bff412e493268fce 597a3df8a0385309 3fc3e076e1c9e39e 4d6723f1646b6eb8
17 merge3 4cca815dccefe30b 598da7ad5826f9a1 4cca815dccefe30b 598da7ad5826f9a1 bf9add060d0ca193 bff412e493268fca 597a3df8a038530c 3fc3e076e1c9e3a3 4d6723f1646b6eb8
18 slice be882924aaa56c66 3dd099b07042c1c1 be882924aaa56c66 3dd099b07042c1c0 bfb8b95db1200c6a bfce1754b6c948d0 3dc33f5432568f03 3fe2c39ad35e194f bf26580ca8d07bff
18 merge3 be882924aaa56c68 3dd099b07042c1ca be882924aaa56c68 3dd099b07042c1ca bfb8b95db1200c6d bfce1754b6c94b00 3dc33f5432568f05 3fe2c39ad35e194b bf26580ca8d07bff
19 slice 31ddec31701e8971 23b392e4e0441648 31ddec31701e8971 23b392e4e0441648 3f9d8c3a81a88578 bff4566e4a63e5a7 23a67f0d2510dc26 3fca51dcad5c1ca1 327d38a8477dd238
19 merge3 31ddec31701e8971 23b392e4e0441645 31ddec31701e8971 23b392e4e0441646 3f9d8c3a81a88593 bff4566e4a63e599 23a67f0d2510dc1f 3fca51dcad5c1c9b 327d38a8477dd238
";

fn finite_lines() -> Vec<alloc::string::String> {
    let u = |r: &mut crate::rng::CommonStatsRng| (r.next_u32() as f64 + 0.5) / 4294967296.0;
    let normalish = |r: &mut crate::rng::CommonStatsRng| (0..12).map(|_| u(r)).sum::<f64>() - 6.0;
    let hex = |v: f64| format!("{:016x}", v.to_bits());
    let mut out = Vec::new();
    for s in 0..20usize {
        let mut r = crate::rng::CommonStatsRng::new(s as u64, 0);
        let n = 2 + (s * 998) / 19;
        let scale = libm::pow(10.0, -100.0 + 200.0 * u(&mut r));
        let x: Vec<f64> = (0..n)
            .map(|_| {
                scale
                    * if s % 2 == 1 {
                        u(&mut r)
                    } else {
                        normalish(&mut r)
                    }
            })
            .collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| 0.6 * xi + 0.8 * scale * normalish(&mut r))
            .collect();
        let pairs: Vec<(f64, f64)> = x.iter().copied().zip(y.iter().copied()).collect();
        for path in ["slice", "merge3"] {
            let (v, m, c, sm): (Variance, Moments, CoMoment, Sum) = if path == "slice" {
                (from_slice(&x), from_slice(&x), co(&pairs), from_slice(&x))
            } else {
                (
                    merged3(&x, from_slice),
                    merged3(&x, from_slice),
                    merged3(&pairs, co),
                    merged3(&x, from_slice),
                )
            };
            let vals = [
                v.mean(),
                v.var(Ddof::Sample),
                m.mean(),
                m.var(Ddof::Sample),
                m.skewness(),
                m.kurtosis_excess(),
                c.cov(Ddof::Sample),
                c.pearson(),
                sm.finalize(),
            ];
            let mut line = format!("{s} {path}");
            for v in vals {
                line += " ";
                line += &hex(v);
            }
            out.push(line);
        }
    }
    out
}

#[test]
fn finite_streams_unchanged() {
    let want: Vec<&str> = FINITE_BITS.trim().lines().collect();
    let got = finite_lines();
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert_eq!(g, w);
    }
}
