//! Permutation p-values on hard but realistic units against an exact count.
//! The data are whole numbers of steps (`k`), so the true p is a count in
//! `i64`; the crate gets `k / div`, where equal sums round differently.
use commonstats::accum::Accumulator;
use commonstats::resample::{NullDist, draw_permutation, min_p_value, p_fwe};
use commonstats::{Method, OneSample, OneSampleH, Sidedness, TwoSample, TwoSampleH, VarAssumption};

/// Name, offset and half-range in steps, steps per unit.
const DATA: [(&str, i64, u64, f64); 11] = [
    ("questionnaire mean of 3 items", 9, 4, 3.0),
    ("reaction time, s", 450, 20, 1e3),
    ("body temperature, C", 368, 8, 10.0),
    ("air pressure, hPa", 10132, 60, 10.0),
    ("hormone, mol/L", 120, 25, 1e10),
    ("EEG, V", 60, 40, 1e7),
    ("MEG, T", 100, 20, 1e15),
    ("weight, kg", 1450, 160, 20.0),
    ("latitude, deg", 52_229_676, 40, 1e6),
    ("map northing, m", 58_123_456, 50, 10.0),
    ("time since start, s", 0, 50, 10.0),
];

/// A small LCG: the test needs varied data, not good randomness.
struct Lcg(u64);
impl Lcg {
    fn upto(&mut self, n: u64) -> i64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) % n) as i64
    }
}

fn sum(k: &[i64], idx: &[u32]) -> i64 {
    idx.iter().map(|&i| k[i as usize]).sum()
}

#[test]
fn p_equals_the_exact_count_in_any_unit() {
    const N: usize = 7;
    const B: u64 = 1500;
    let mut rng = Lcg(20261219);
    for (name, off, half, div) in DATA {
        for rep in 0..12u64 {
            let mut k: Vec<i64> = (0..2 * N)
                .map(|_| off + rng.upto(2 * half + 1) - half as i64)
                .collect();
            for v in &mut k[..N] {
                *v += (rep % 3) as i64 * half as i64 / 2;
            }
            let y: Vec<f64> = k.iter().map(|&v| v as f64 / div).collect();
            let label = format!("{name}, set {rep}");

            // Two groups: |t| orders the draws as |sum A − sum B| does.
            let mut idx = vec![0u32; 2 * N];
            let (mut diff, mut exact) = (Vec::new(), Vec::new());
            for d in 0..B {
                draw_permutation(2 * N, d, 5, &mut idx).unwrap();
                let (a, b) = idx.split_at(N);
                exact.push((sum(&k, a) - sum(&k, b)).abs());
                let mean = |s: &[u32]| s.iter().map(|&i| y[i as usize]).sum::<f64>() / N as f64;
                diff.push((mean(a) - mean(b)).abs());
            }
            let truth = exact.iter().filter(|&&s| s >= exact[0]).count() as f64 / B as f64;
            let method = Method::Permutation { n_perm: B, seed: 5 };
            let t = TwoSample::fit(&y[..N], &y[N..])
                .unwrap()
                .test(
                    TwoSampleH::MeanDiff {
                        var: VarAssumption::Equal,
                    },
                    Sidedness::TwoSided,
                    method,
                )
                .unwrap();
            assert_eq!(t.p_value, truth, "{label}: t-test");
            let mut null = NullDist::new(diff[0], Sidedness::TwoSided);
            diff[1..].iter().for_each(|&x| null.update(x));
            assert_eq!(null.finalize(), truth, "{label}: NullDist");
            assert_eq!(p_fwe(&diff, &diff[..1]).unwrap(), [truth], "{label}: p_fwe");
            assert_eq!(
                min_p_value(&[&diff]).unwrap(),
                truth,
                "{label}: min_p_value"
            );

            // Pairs: every sign pattern of the differences.
            let dk: Vec<i64> = (0..N).map(|i| k[i] - k[N + i]).collect();
            if dk.iter().all(|&d| d == dk[0]) {
                continue;
            }
            let s0 = dk.iter().sum::<i64>().abs();
            let hits = (0..1u32 << N)
                .filter(|m| {
                    let s: i64 = dk
                        .iter()
                        .enumerate()
                        .map(|(i, &d)| if m >> i & 1 == 1 { -d } else { d })
                        .sum();
                    s.abs() >= s0
                })
                .count();
            let r = OneSample::fit_paired(&y[..N], &y[N..])
                .unwrap()
                .test(OneSampleH::Mean { mu0: 0.0 }, Sidedness::TwoSided, method)
                .unwrap();
            assert!(r.perm.as_ref().unwrap().exact);
            assert_eq!(
                r.p_value,
                hits as f64 / f64::from(1u32 << N),
                "{label}: paired"
            );
        }
    }
}

/// One split that separates two tight clusters has an enormous t. It must not
/// widen the tie until smaller, different t values count.
#[test]
fn an_enormous_draw_does_not_merge_the_others() {
    let mut null = NullDist::new(1.5, Sidedness::TwoSided);
    for i in 0..200 {
        null.update(f64::from(i % 10) * 0.2);
    }
    null.update(1e9);
    // 1.6 and 1.8 of each ten, the huge draw and the observed one.
    assert_eq!(null.finalize(), 42.0 / 202.0);
}
