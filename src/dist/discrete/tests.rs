use super::*;
use crate::dist::{Bound, DiscreteMass, DiscreteSampler, Distribution};
use crate::rng::CommonStatsRng;
use crate::rng::hypergeometric::{hyper_invert, hyper_mode};
use crate::special::masses::hyper_inv_mass;
use crate::special::student::powi;
use core::cell::Cell;

// Inversion at both ends of `u`, down to 2⁻⁶⁵, against the accurate tails: the draw is the `k`
// whose step of the summed mass holds `u`.
#[test]
fn inversion_ends_match_the_tails() {
    let holds = |name: &str, e: i32, beyond: f64, at: f64| {
        let u = 2f64.powi(-e);
        let (lo, hi) = (beyond * (1.0 - 1e-12), (beyond + at) * (1.0 + 1e-12));
        assert!(lo < u && u <= hi, "{name}, 2^-{e}: {lo:e} {hi:e}");
    };
    for e in 10..=65 {
        let u = 2f64.powi(-e);
        for lambda in [1e-9, 1e-4, 0.5, 4.5, 12.0, 24.99] {
            let (d, t) = (Poisson::new(lambda).unwrap(), u * math::exp(lambda));
            let k = invert_from_0(true, t, lambda, 0.0);
            holds("Poisson, top", e, d.sf(k), d.mass(k));
            let k = invert_from_0(false, t, lambda, 0.0);
            holds("Poisson, bottom", e, d.cdf(k - 1), d.mass(k));
        }
        for (n, p) in [(10, 0.3), (49, 0.5), (50, 0.3), (60_000, 4e-4)] {
            let d = Binomial::new(n, p).unwrap();
            let (t, r) = (u / powi(1.0 - p, n as f64), p / (1.0 - p));
            let k = invert_from_0(true, t, (n + 1) as f64 * r, r).min(n);
            holds("Binomial, top", e, d.sf(k), d.mass(k));
            let k = invert_from_0(false, t, (n + 1) as f64 * r, r);
            holds("Binomial, bottom", e, d.cdf(k - 1), d.mass(k));
        }
        for (nn, g, m) in [
            (100, 30, 20),
            (1_000, 2, 500),
            (1 << 40, 1 << 20, 220 << 20),
        ] {
            let d = Hypergeometric::new(nn, g, m).unwrap();
            let mode = hyper_mode(nn, g, m);
            let off = (mode as i128 * nn as i128 - g as i128 * m as i128) as f64 / nn as f64;
            let t = u * hyper_inv_mass(nn, g, m, mode, off);
            let rest = (nn - g - m) as f64;
            let k = hyper_invert(true, g as f64, m as f64, rest, mode, t);
            // Visited after `k`, in the order mode, +1, −1, +2, ….
            let beyond = if k > mode {
                d.sf(k) + d.cdf(2 * mode - k)
            } else {
                d.sf(2 * mode - k) + d.cdf(k - 1)
            };
            holds("Hypergeometric", e, beyond, d.mass(k));
        }
    }
}

// Every `x`, also where the cast saturates, against `math::floor`.
#[test]
fn floor_i64_is_floor() {
    for x in [-0.0, 0.5, -0.5, 3.0, -3.0, -3.5, 4e15, -1e17, 9e18] {
        assert_eq!(floor_i64(x), (math::floor(x) as i64, math::floor(x)), "{x}");
    }
    assert_eq!(floor_i64(-1e300).0, i64::MIN);
    assert_eq!(floor_i64(1e300).0, i64::MAX);
}

/// Masses with a large log exponent take it as a double-double; the
/// references are mpmath (Binomial) and the reference values (Poisson). In the
/// `bit-parity` build a few ordinary values are pinned to their bits.
#[test]
fn discrete_mass_large_log() {
    let close = |got: f64, want: f64| {
        assert!(
            (got / want - 1.0).abs() <= 1e-14,
            "got {got:e}, want {want:e}"
        );
    };
    let b = Binomial::new(112883789, 0.000_112_904_299_516_030_28).unwrap();
    close(b.mass(16304), 2.233_768_443_980_519_8e-201);
    let p = Poisson::new(25443.218712376398).unwrap();
    close(p.mass(31387), 8.085_644_306_068_673e-284);
    let p = Poisson::new(1.846_424_942_895_546_4e-9).unwrap();
    close(p.mass(30), 3.683_745_963_841_237e-295);
    // `λ·e^{−λ}` rounds to `λ`; within one step of the subnormal grid.
    for lambda in [5e-324, 5.592e-309, 1.2e-308, 2e-308, 3e-308] {
        let got = Poisson::new(lambda).unwrap().mass(1);
        assert!(got.to_bits().abs_diff(lambda.to_bits()) <= 1, "{got:e}");
    }
    #[cfg(feature = "bit-parity")]
    for (got, bits) in [
        (
            Poisson::new(3.0).unwrap().mass(2),
            0x3fcc_ad66_e668_86c5_u64,
        ),
        (
            Poisson::new(46.59525668664687).unwrap().mass(45),
            0x3fad_908a_2362_dd76,
        ),
        (
            Poisson::new(1000.0).unwrap().log_mass(1010),
            0xc011_b5f9_168b_9876,
        ),
        (
            Binomial::new(234, 0.13973994423532837).unwrap().mass(33),
            0x3fb3_1a2b_790f_065e,
        ),
        (
            Binomial::new(20, 0.7).unwrap().mass(14),
            0x3fc8_87a0_4dc8_4986,
        ),
        (Geometric::new(0.3).unwrap().mass(2), 0x3fca_e147_ae14_7ae1),
    ] {
        assert_eq!(got.to_bits(), bits, "{got:e}");
    }
}

/// Counts above 2⁵³ that are no f64; references from mpmath.
#[test]
fn counts_above_two_53() {
    let close = |got: f64, want: f64, tol: f64| {
        assert!(
            (got / want - 1.0).abs() <= tol,
            "got {got:e}, want {want:e}"
        );
    };
    let d = Poisson::new(1e16).unwrap();
    let k = 9_999_999_900_000_001;
    close(d.mass(k), 2.419707277454197e-09, 1e-13);
    close(d.log_mass(k), -19.839619263823703, 1e-15);
    close(d.cdf(k), 0.15865525756101795, 1e-12);
    let d = Binomial::new(20_000_000_000_000_000, 0.5).unwrap();
    let k = 10_000_000_999_999_999;
    close(d.mass(k), 2.098828535442534e-52, 1e-13);
    close(d.log_mass(k), -118.99304548687722, 1e-15);
    close(d.sf(k), 1.0442438968226201e-45, 1e-12);
    let d = NegBinomial::new(1e17, 0.5).unwrap();
    let k = 99_999_999_000_000_001;
    close(d.mass(k), 7.322491280963244e-11, 1e-13);
    close(d.log_mass(k), -23.337485413934033, 1e-15);
    close(d.cdf(k), 0.012673659302121675, 1e-12);
    assert_eq!(
        Poisson::new(5e18).unwrap().quantile(0.1),
        Ok(4_999_999_997_134_363_583)
    );
    let b = Binomial::new(i64::MAX, 0.7).unwrap();
    assert_eq!(b.quantile(0.9), Ok(6_456_360_427_581_914_452));
    let nb = NegBinomial::new(746085263689.7709, 2.1320490611875798e-6).unwrap();
    assert_eq!(nb.quantile(1e-300), Ok(349_922_376_172_245_185));
    let g = Geometric::new(1e-15).unwrap();
    assert_eq!(g.quantile(0.999999), Ok(13_815_510_557_935_511));
    assert_eq!(g.quantile(0.999999999999999), Ok(34_539_575_992_340_863));
    // Subnormal pair: the root is `p/self.p`.
    let g = Geometric::new(5e-324).unwrap();
    assert_eq!(
        g.quantile(5e-324 * 18_014_398_509_481_984.0),
        Ok(18_014_398_509_481_984)
    );
}

/// At a subnormal `p` the `cdf` is compared unrounded; references from
/// exact sums (mpmath) and the reference values.
#[test]
fn discrete_quantile_subnormal_p() {
    let p = 5e-324;
    let b = Binomial::new(91, 0.9998768534740049).unwrap();
    assert_eq!(b.quantile(p), Ok(7));
    assert_eq!(Poisson::new(4.5e4).unwrap().quantile(p), Ok(37090));
    let nb = NegBinomial::new(103645.71384252222, 0.002577945676581317).unwrap();
    assert_eq!(nb.quantile(p), Ok(35492445));
    // The mass at 0 is 1e-307 itself.
    assert_eq!(
        NegBinomial::new(1.0, 1e-307).unwrap().quantile(5e-308),
        Ok(0)
    );
    assert_eq!(Binomial::new(5, 0.0).unwrap().quantile(p), Ok(0));
    assert_eq!(Binomial::new(5, 1.0).unwrap().quantile(p), Ok(5));
}

/// Reference search: bisection from a moment-based upper bracket.
fn bsearch_reference<D: DiscreteCdf + ?Sized>(
    d: &D,
    p: f64,
    lo: i64,
    hi: i64,
) -> Result<i64, StatError> {
    if !(0.0..=1.0).contains(&p) {
        return Err(StatError::ProbabilityOutOfRange(p));
    }
    if p == 0.0 {
        return Ok(lo);
    }
    let (mut a, mut b) = (lo, hi.max(lo));
    let ok = |k: i64| {
        if p <= 0.5 {
            d.cdf(k) >= p
        } else {
            d.sf(k) <= 1.0 - p
        }
    };
    while !ok(b) {
        if b == i64::MAX {
            return Err(StatError::TooLarge("quantile exceeds i64::MAX"));
        }
        a = b + 1;
        b = b.max(1).saturating_mul(2);
    }
    while a < b {
        let mid = a + (b - a) / 2;
        if ok(mid) {
            b = mid;
        } else {
            a = mid + 1;
        }
    }
    Ok(a)
}

struct Counting<'a, D>(&'a D, Cell<u32>);
impl<D: DiscreteCdf> Distribution for Counting<'_, D> {
    fn support_min(&self) -> Bound {
        self.0.support_min()
    }
    fn support_max(&self) -> Bound {
        self.0.support_max()
    }
    fn mean(&self) -> Option<f64> {
        self.0.mean()
    }
    fn variance(&self) -> Option<f64> {
        self.0.variance()
    }
}
impl<D: DiscreteCdf> DiscreteCdf for Counting<'_, D> {
    fn cdf(&self, k: i64) -> f64 {
        self.1.set(self.1.get() + 1);
        self.0.cdf(k)
    }
    fn sf(&self, k: i64) -> f64 {
        self.0.sf(k)
    }
    fn quantile(&self, p: f64) -> Result<i64, StatError> {
        self.0.quantile(p)
    }
}

#[test]
fn discrete_quantile_matches_bisection() {
    let pois = Poisson::new(1000.0).unwrap();
    for k in 900..=1100 {
        assert_eq!(pois.quantile(pois.cdf(k)).unwrap(), k);
    }
    let bin = Binomial::new(1000, 0.001).unwrap();
    let nb = NegBinomial::new(0.001, 1e-6).unwrap();
    for p in [1e-300, 1e-10, 0.5, 1.0 - 1e-10] {
        assert_eq!(
            bin.quantile(p).unwrap(),
            bsearch_reference(&bin, p, 0, 1000).unwrap()
        );
        // At 1 − 1e-10 the cdf one step below rounds to `p`.
        let tie = i64::from(p > 0.9);
        let k = bsearch_reference(&nb, p, 0, 1 << 40).unwrap() - tie;
        assert_eq!(nb.quantile(p).unwrap(), k);
        assert!(tie == 0 || nb.cdf(k) == p);
    }
    let mut rng = CommonStatsRng::new(7, 0);
    for _ in 0..2000 {
        let p = rng.uniform();
        let u = rng.uniform();
        match (u * 4.0) as u32 {
            0 => {
                let n = 1 + (rng.uniform() * 5000.0) as i64;
                let d = Binomial::new(n, rng.uniform()).unwrap();
                assert_eq!(d.quantile(p), bsearch_reference(&d, p, 0, n));
            }
            1 => {
                let d = Poisson::new(math::exp(rng.uniform() * 14.0 - 4.0)).unwrap();
                assert_eq!(d.quantile(p), bsearch_reference(&d, p, 0, 1 << 40));
            }
            2 => {
                let d = NegBinomial::new(
                    math::exp(rng.uniform() * 8.0 - 3.0),
                    0.01 + 0.98 * rng.uniform(),
                )
                .unwrap();
                assert_eq!(d.quantile(p), bsearch_reference(&d, p, 0, 1 << 40));
            }
            _ => {
                let nn = 5 + (rng.uniform() * 5000.0) as i64;
                let d = Hypergeometric::new(
                    nn,
                    (rng.uniform() * nn as f64) as i64,
                    (rng.uniform() * nn as f64) as i64,
                )
                .unwrap();
                assert_eq!(d.quantile(p), bsearch_reference(&d, p, d.k_lo(), d.k_hi()));
            }
        }
    }
}

/// `p` exactly on a step of the cdf, with the parameters read as the decimals
/// typed (truth: exact fractions), and just above one.
#[test]
fn discrete_quantile_ties() {
    let hy = |nn, kk, n, p| Hypergeometric::new(nn, kk, n).unwrap().quantile(p).unwrap();
    assert_eq!(hy(2, 1, 1, 0.5), 0);
    assert_eq!(hy(5, 1, 3, 0.4), 0);
    assert_eq!(hy(5, 2, 2, 0.9), 1);
    assert_eq!(hy(6, 3, 3, 0.05), 0);
    assert_eq!(hy(100, 1, 99, 0.01), 0);
    assert_eq!(hy(132, 66, 1, 0.5), 0);
    assert_eq!(hy(2, 1, 1, 0.5 + 1e-12), 1);
    for (p, q) in [(0.1, 0.9), (0.3, 0.7), (0.9, 0.1)] {
        assert_eq!(Bernoulli::new(p).unwrap().quantile(q).unwrap(), 0);
        assert_eq!(Bernoulli::new(p).unwrap().quantile(q + 1e-12).unwrap(), 1);
        assert_eq!(Binomial::new(1, p).unwrap().quantile(q).unwrap(), 0);
        assert_eq!(NegBinomial::new(1.0, q).unwrap().quantile(q).unwrap(), 0);
    }
    let g = Geometric::new(0.3).unwrap();
    assert_eq!(g.quantile(0.51).unwrap(), 2);
    assert_eq!(g.quantile(0.51 + 1e-12).unwrap(), 3);
    let b = Binomial::new(10, 0.5).unwrap();
    assert_eq!(b.quantile(0.376953125).unwrap(), 4);
    assert_eq!(b.quantile(0.376953125 + 1e-12).unwrap(), 5);
}

/// `quantile(cdf(k)) = k` in both halves where the f64 cdf differs from its
/// neighbours, and the quantile never falls from one f64 `p` to the next.
#[test]
fn discrete_quantile_round_trip() {
    fn check<D: DiscreteCdf>(d: &D, ks: core::ops::Range<i64>) {
        for k in ks {
            let p = d.cdf(k);
            if p < 1e-300 || d.cdf(k - 1) >= p || d.cdf(k + 1) <= p || p == 1.0 {
                continue;
            }
            assert_eq!(d.quantile(p).unwrap(), k, "p = {p}");
            let mut x = f64::from_bits(p.to_bits() - 20);
            let mut last = d.quantile(x).unwrap();
            for _ in 0..40.min((1.0f64.to_bits() - 1).saturating_sub(x.to_bits())) {
                x = f64::from_bits(x.to_bits() + 1);
                let q = d.quantile(x).unwrap();
                assert!(q >= last, "p = {x}");
                last = q;
            }
        }
    }
    for p in [0.05, 0.1, 0.3, 0.5, 0.9] {
        check(&Binomial::new(30, p).unwrap(), 0..31);
        check(&NegBinomial::new(3.0, p).unwrap(), 0..60);
        check(&Geometric::new(p).unwrap(), 1..60);
        check(&Bernoulli::new(p).unwrap(), 0..1);
        check(&Poisson::new(40.0 * p).unwrap(), 0..90);
    }
    check(&Hypergeometric::new(60, 30, 20).unwrap(), 0..21);
    check(&Hypergeometric::new(2000, 600, 500).unwrap(), 90..220);
    check(&Binomial::new(1_000_000, 0.3).unwrap(), 299_900..300_100);
}

#[test]
fn discrete_quantile_upper_tail() {
    // The true cdf(k − 1) and cdf(k) both round to `q`, so either is right.
    let at = |d: &dyn DiscreteCdf, k: i64| {
        let got = d.quantile(0.999999999999999).unwrap();
        assert!(got == k || got == k - 1, "{got}, {k}");
    };
    at(
        &Binomial::new(4281332, 0.004264510115454365).unwrap(),
        19339,
    );
    at(&Poisson::new(1e8).unwrap(), 100079425);
    at(
        &NegBinomial::new(103645.71384252222, 0.002577945676581317).unwrap(),
        41099623,
    );
    at(
        &Geometric::new(6.862300502509003e-14).unwrap(),
        503323571733872,
    );

    // smallest k with sf(k) <= 1 - p above 1/2, cdf(k) >= p at or below; or the
    // one before it, where 1 - sf rounds to p
    fn check<D: DiscreteCdf>(d: &D, p: f64, k: i64) {
        let ok = |j: i64| {
            if p <= 0.5 {
                d.cdf(j) >= p
            } else {
                d.sf(j) <= 1.0 - p
            }
        };
        assert!(ok(k) || p > 0.5 && 1.0 - d.sf(k) == p, "p = {p}, k = {k}");
        assert!(k == 0 || !ok(k - 1), "p = {p}, k = {k}");
    }
    let mut rng = CommonStatsRng::new(11, 0);
    for _ in 0..2000 {
        let p = if rng.uniform() < 0.5 {
            rng.uniform()
        } else {
            1.0 - math::exp(-rng.uniform() * 30.0)
        };
        let bi = Binomial::new(1 + (rng.uniform() * 5000.0) as i64, rng.uniform()).unwrap();
        check(&bi, p, bi.quantile(p).unwrap());
        let po = Poisson::new(math::exp(rng.uniform() * 14.0 - 4.0)).unwrap();
        check(&po, p, po.quantile(p).unwrap());
        let nb = NegBinomial::new(
            math::exp(rng.uniform() * 8.0 - 3.0),
            0.01 + 0.98 * rng.uniform(),
        )
        .unwrap();
        check(&nb, p, nb.quantile(p).unwrap());
        let ge = Geometric::new(math::exp(-rng.uniform() * 10.0)).unwrap();
        if p > 0.0 && ge.quantile(p).is_ok() {
            check(&ge, p, ge.quantile(p).unwrap().max(1));
        }
    }
}

#[test]
fn discrete_quantile_few_cdf_calls() {
    let b = Binomial::new(50, 0.3).unwrap();
    let c = Counting(&b, Cell::new(0));
    let sd = math::sqrt(50.0 * 0.3 * 0.7);
    let guess = cornish_fisher_guess(15.0, sd, 0.4 / sd, 0.5);
    assert_eq!(
        discrete_quantile(&c, 0.5, 0, Some(50), guess, &|_| 0.0).unwrap(),
        15
    );
    assert!(c.1.get() <= 4, "{} cdf calls", c.1.get());
}

/// The limits with all mass at 0.
#[test]
fn point_mass_at_zero() {
    fn check<D: DiscreteMass + DiscreteCdf + DiscreteSampler>(d: D) {
        assert_eq!(
            (d.mass(0), d.log_mass(0).to_bits()),
            (1.0, 0.0f64.to_bits())
        );
        assert_eq!((d.cdf(-1), d.sf(-1)), (0.0, 1.0));
        for k in [1, 2, 300, i64::MAX] {
            assert_eq!((d.mass(k), d.log_mass(k)), (0.0, f64::NEG_INFINITY), "{k}");
        }
        for k in [0, 1, 300, i64::MAX] {
            assert_eq!((d.cdf(k), d.sf(k)), (1.0, 0.0), "{k}");
        }
        for p in [0.0, 1e-310, 0.3, 0.7, 1.0] {
            assert_eq!(d.quantile(p), Ok(0), "{p}");
        }
        let zero = Some(0.0);
        assert_eq!((d.mean(), d.variance(), d.sd()), (zero, zero, zero));
        assert_eq!((d.skewness(), d.kurtosis_excess()), (None, None));
        let mut rng = CommonStatsRng::new(1, 1);
        assert!((0..20).all(|_| d.sample(&mut rng) == 0));
    }
    check(Binomial::new(0, 0.3).unwrap());
    check(Poisson::new(0.0).unwrap());
    check(NegBinomial::new(5.0, 1.0).unwrap());
    check(NegBinomial::new(1.0, 1.0).unwrap());
    check(NegBinomial::from_mean_size(0.0, 2.5).unwrap());
}
