#![cfg(feature = "dist")]
//! `dist::MultivariateNormal`: the sampler against the scalar `Normal` and
//! Monte Carlo moments. The densities are checked in `tests/accuracy.rs`.

use commonstats::dist::continuous::Normal;
use commonstats::dist::{ContinuousCdf, MultivariateNormal, Sampler};
use commonstats::rng::CommonStatsRng;

const MU3: [f64; 3] = [1.0, -1.0, 0.5];
const C3: [f64; 9] = [4.0, 2.0, 0.4, 2.0, 10.0, -1.0, 0.4, -1.0, 3.0];

#[test]
fn sampler_first_coordinate_is_normal() {
    let m = MultivariateNormal::new(&MU3, &C3).unwrap();
    let n = Normal::new(1.0, 2.0).unwrap();
    let std = Normal::new(0.0, 1.0).unwrap();
    let (mut rng, mut rng2) = (CommonStatsRng::new(7, 0), CommonStatsRng::new(7, 0));
    let mut out = [0.0; 3];
    for _ in 0..100 {
        m.sample(&mut rng, &mut out).unwrap();
        let want = n.sample(&mut rng2);
        // Skip coordinates 1 and 2: one normal draw each (a variable number of words).
        for _ in 0..2 {
            std.sample(&mut rng2);
        }
        assert_eq!(out[0].to_bits(), want.to_bits());
    }
}

#[test]
fn sampler_moments() {
    let m = MultivariateNormal::new(&MU3, &C3).unwrap();
    let n = 100_000;
    let mut rng = CommonStatsRng::new(1, 0);
    let mut draws = vec![[0.0; 3]; n];
    for d in draws.iter_mut() {
        m.sample(&mut rng, d).unwrap();
    }
    let nf = n as f64;
    let mean: Vec<f64> = (0..3)
        .map(|i| draws.iter().map(|d| d[i]).sum::<f64>() / nf)
        .collect();
    let s = |i: usize, j: usize| C3[j * 3 + i];
    for i in 0..3 {
        let tol = 4.0 * (s(i, i) / nf).sqrt();
        assert!((mean[i] - MU3[i]).abs() <= tol, "mean {i}: {}", mean[i]);
        for j in 0..=i {
            let c = draws
                .iter()
                .map(|d| (d[i] - mean[i]) * (d[j] - mean[j]))
                .sum::<f64>()
                / (nf - 1.0);
            let tol = 4.0 * ((s(i, i) * s(j, j) + s(i, j) * s(i, j)) / nf).sqrt();
            assert!((c - s(i, j)).abs() <= tol, "cov {i} {j}: {c}");
        }
        let marg = Normal::new(MU3[i], s(i, i).sqrt()).unwrap();
        for q in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9] {
            let cut = marg.quantile(q).unwrap();
            let share = draws.iter().filter(|d| d[i] < cut).count() as f64 / nf;
            let tol = 4.0 * (q * (1.0 - q) / nf).sqrt();
            assert!((share - q).abs() <= tol, "decile {i} {q}: {share}");
        }
    }
}
