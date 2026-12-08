//! Native `linalg` against faer 0.24, sequential: QR least squares with one
//! `y`, Cholesky (including n = 926), and the Gram matrix of 8681 vectors of
//! length 924. Prints the best of `REPS` runs of each and the native ÷ faer
//! ratio (below 1: native faster). Timings need a quiet machine with the
//! clock locked.
use commonstats::linalg::{cholesky, gram, qr};
use faer::linalg::solvers::SolveLstsq;
use faer::{Mat, Side};
use std::hint::black_box;
use std::time::{Duration, Instant};

const REPS: usize = 7;

/// Best wall time of `REPS` runs of `f`.
fn best(mut f: impl FnMut()) -> Duration {
    (0..REPS)
        .map(|_| {
            let t = Instant::now();
            f();
            t.elapsed()
        })
        .min()
        .unwrap()
}

/// Deterministic values in (−1, 1) (SplitMix64).
fn values(len: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        })
        .collect()
}

fn report(what: &str, native: Duration, faer: Duration) {
    let ratio = native.as_secs_f64() / faer.as_secs_f64();
    println!("{what:<28} native {native:>12.3?}  faer {faer:>12.3?}  native/faer {ratio:.2}");
}

fn main() {
    for (n, p) in [
        (250, 5),
        (1000, 5),
        (1000, 50),
        (10000, 20),
        (1000, 100),
        (10000, 100),
    ] {
        let x = values(n * p, 1);
        let y = values(n, 2);
        let a = Mat::from_fn(n, p, |i, j| x[i + j * n]);
        let ym = Mat::from_fn(n, 1, |i, _| y[i]);
        let native = best(|| {
            black_box(qr(&x, n, p).unwrap().solve_ls(&y).unwrap());
        });
        let faer = best(|| {
            black_box(a.qr().solve_lstsq(&ym));
        });
        report(&format!("QR least squares {n}x{p}"), native, faer);
    }
    for n in [3, 10, 20, 50, 926] {
        // B B' + n·I: positive definite.
        let b = values(n * n, 3);
        let mut spd = gram(&b, n).unwrap();
        for j in 0..n {
            spd[j + j * n] += n as f64;
        }
        let fa = Mat::from_fn(n, n, |i, j| spd[i + j * n]);
        let native = best(|| {
            let mut l = spd.clone();
            cholesky(&mut l, n).unwrap();
            black_box(l);
        });
        let faer = best(|| {
            black_box(fa.llt(Side::Lower).unwrap());
        });
        report(&format!("Cholesky n = {n}"), native, faer);
    }
    let (m, count) = (924, 8681);
    let v = values(m * count, 4);
    let d = Mat::from_fn(m, count, |i, j| v[i + j * m]);
    let native = best(|| {
        black_box(gram(&v, m).unwrap());
    });
    let faer = best(|| {
        black_box(&d * d.transpose());
    });
    report(&format!("Gram m = {m}, {count} vectors"), native, faer);
}
