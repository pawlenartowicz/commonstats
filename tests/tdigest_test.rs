//! t-digest statistical-tolerance suite. No oracle fixture: the digest is an
//! approximation, so references come from exact (sort-based) computation on
//! deterministic, rng-free data. No worst-case rank error holds:
//! the tolerances are the measured errors listed at `TDigest`, 0.75% being
//! enough for the uniform samples here at δ = 100.

use commonstats::accum::{Mergeable, TDigest, quantile_edges};
use commonstats::density::{Bins, histogram};

/// Deterministic data: an in-test LCG over [0, 1)·scale.
/// (Glibc-style constants; purely to get spread-out, reproducible values.)
fn lcg_sample(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) * 1000.0
        })
        .collect()
}

/// Exact type-7 quantile on a sorted slice — mirrors `accum::quantile_sorted`
/// (which is `pub(crate)` and not reachable from an integration test): linear
/// interpolation at `q·(n−1)`.
fn exact_quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let h = q * (n as f64 - 1.0);
    let lo = h.floor() as usize;
    let hi = h.ceil() as usize;
    sorted[lo] + (h - lo as f64) * (sorted[hi] - sorted[lo])
}

/// Fraction of the sorted sample ≤ `v`: the exact empirical CDF.
fn exact_rank(sorted: &[f64], v: f64) -> f64 {
    sorted.partition_point(|&x| x <= v) as f64 / sorted.len() as f64
}

fn digest_of(xs: &[f64]) -> TDigest {
    let mut d = TDigest::new(TDigest::default_delta()).unwrap();
    for &x in xs {
        d.update(x);
    }
    d
}

// (1) accuracy: |cdf(exact_q_value) − q| ≤ 0.0075 over a q grid.
#[test]
fn accuracy_rank_error_uniform() {
    let xs = lcg_sample(20_000, 0xDEADBEEF);
    let mut sorted = xs.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let d = digest_of(&xs);
    for &q in &[0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99] {
        let value = exact_quantile_sorted(&sorted, q);
        let est_rank = d.cdf(value); // estimated cumulative prob at the true q-value
        assert!(
            (est_rank - q).abs() <= 0.0075,
            "q={q}: cdf={est_rank}, |err|={} > 0.0075",
            (est_rank - q).abs()
        );
        let rank = exact_rank(&sorted, d.quantile(q).unwrap());
        assert!(
            (rank - q).abs() <= 0.0075,
            "q={q}: exact rank of quantile = {rank}"
        );
    }
}

// Heavy tails and many decades: the documented errors, streamed and merged.
#[test]
fn accuracy_rank_error_heavy_tails() {
    let u = lcg_sample(20_000, 0xDEADBEEF);
    let cauchy = |u: &f64| (std::f64::consts::PI * (u / 1000.0 - 0.5)).tan();
    let decades = |u: &f64| 10f64.powf(u / 50.0);
    for (xs, tol) in [
        (u.iter().map(cauchy).collect::<Vec<_>>(), 0.01),
        (u.iter().map(decades).collect(), 0.02),
    ] {
        let mut sorted = xs.clone();
        sorted.sort_by(f64::total_cmp);
        let mut merged = TDigest::empty();
        for chunk in xs.chunks(1000) {
            merged.merge(&digest_of(chunk)).unwrap();
        }
        for d in [digest_of(&xs), merged] {
            for i in 1..100 {
                let q = i as f64 / 100.0;
                let rank = exact_rank(&sorted, d.quantile(q).unwrap());
                assert!((rank - q).abs() <= tol, "q={q}: rank {rank}");
                let p = d.cdf(exact_quantile_sorted(&sorted, q));
                assert!((p - q).abs() <= tol, "q={q}: cdf {p}");
            }
        }
    }
}

// (2) merge associativity (split A|B|C, left vs right fold).
#[test]
fn merge_associativity() {
    let xs = lcg_sample(9000, 7);
    let mut sorted = xs.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let (a, b, c) = (&xs[0..3000], &xs[3000..6000], &xs[6000..9000]);
    let (da, db, dc) = (digest_of(a), digest_of(b), digest_of(c));
    let mut left = da.clone();
    left.merge(&db).unwrap();
    left.merge(&dc).unwrap();
    let mut bc = db.clone();
    bc.merge(&dc).unwrap();
    let mut right = da.clone();
    right.merge(&bc).unwrap();
    for &q in &[0.05, 0.25, 0.5, 0.75, 0.95] {
        for d in [&left, &right] {
            let rank = exact_rank(&sorted, d.quantile(q).unwrap());
            assert!((rank - q).abs() <= 0.0075, "q={q}: rank {rank}");
        }
        let cross = right.cdf(left.quantile(q).unwrap());
        assert!(
            (cross - q).abs() <= 0.0075,
            "q={q}: right.cdf(left.quantile) = {cross}"
        );
    }
    assert_eq!(left.count(), right.count());
}

// (3) chunked == streaming.
#[test]
fn chunked_equals_streaming() {
    let xs = lcg_sample(8000, 99);
    let streamed = digest_of(&xs);
    let mut chunked = TDigest::empty();
    for chunk in xs.chunks(1000) {
        chunked.merge(&digest_of(chunk)).unwrap();
    }
    assert_eq!(chunked.count(), streamed.count());
    assert_eq!(chunked.min(), streamed.min());
    assert_eq!(chunked.max(), streamed.max());
    for &q in &[0.05, 0.25, 0.5, 0.75, 0.95] {
        let target = streamed.quantile(q).unwrap();
        assert!((chunked.cdf(target) - q).abs() <= 0.0075, "q={q}");
    }
}

// (4) empty / identity.
#[test]
fn empty_identity() {
    let d = TDigest::empty();
    assert_eq!(d.count(), 0);
    assert_eq!(d.min(), f64::INFINITY);
    assert_eq!(d.max(), f64::NEG_INFINITY);
    assert!(d.cdf(0.0).is_nan());
    // An empty right side changes nothing, the compression included.
    let xs = lcg_sample(20_000, 3);
    let fold = |mut d: TDigest| {
        xs.iter().for_each(|&x| d.update(x));
        d.quantile(0.3).unwrap()
    };
    let fine = TDigest::new(500.0).unwrap();
    let mut merged = fine.clone();
    merged.merge(&TDigest::empty()).unwrap();
    assert_ne!(fold(fine.clone()), fold(TDigest::empty()));
    assert_eq!(fold(merged), fold(fine));
    assert_eq!(d.quantile(0.5), Err(commonstats::StatError::EmptyInput));
    // empty is the merge identity on both sides
    let full = digest_of(&lcg_sample(2000, 3));
    let mut left = TDigest::empty();
    left.merge(&full).unwrap();
    let mut right = full.clone();
    right.merge(&TDigest::empty()).unwrap();
    for q in [0.1, 0.5, 0.9] {
        assert_eq!(left.quantile(q).unwrap(), full.quantile(q).unwrap());
        assert_eq!(right.quantile(q).unwrap(), full.quantile(q).unwrap());
    }
    assert_eq!(left.count(), full.count());
    assert_eq!(right.count(), full.count());
}

// (5) single value.
#[test]
fn single_value() {
    let d = digest_of(&[42.0]);
    assert_eq!(d.count(), 1);
    assert_eq!(d.min(), 42.0);
    assert_eq!(d.max(), 42.0);
    assert_eq!(d.quantile(0.0).unwrap(), 42.0);
    assert_eq!(d.quantile(0.5).unwrap(), 42.0);
    assert_eq!(d.quantile(1.0).unwrap(), 42.0);
    assert_eq!(d.cdf(42.0), 1.0);
    assert_eq!(d.cdf(10.0), 0.0);
}

// (6) duplicates.
#[test]
fn duplicates() {
    // Constant sample through two flushes: equal-mean centroids.
    let d = digest_of(&vec![5.0; 2000]);
    assert_eq!(d.count(), 2000);
    assert_eq!((d.min(), d.max()), (5.0, 5.0));
    assert_eq!(d.quantile(0.5).unwrap(), 5.0);
    assert_eq!(d.cdf(5.0), 1.0); // value-space span 0 at the end: t = 1
    assert_eq!(d.cdf(4.999), 0.0);
    // Two atoms: quantiles land on the atoms, cdf between them is the mass below.
    // (At an atom the cdf may sit anywhere in its jump, so it is not asserted there.)
    let mut xs = vec![5.0; 1000];
    xs.extend(vec![7.0; 1000]);
    let d = digest_of(&xs);
    assert_eq!(d.quantile(0.25).unwrap(), 5.0);
    assert_eq!(d.quantile(0.75).unwrap(), 7.0);
    assert!((d.cdf(6.0) - 0.5).abs() <= 0.0075);
    assert_eq!(d.cdf(7.0), 1.0);
}

// (7) NaN counted apart; the readers return NaN.
#[test]
fn nan_counted() {
    let mut d = TDigest::new(100.0).unwrap();
    d.update(1.0);
    d.update(f64::NAN);
    d.update(3.0);
    d.update(f64::NAN);
    assert_eq!(d.count(), 2);
    assert_eq!(d.nan_count(), 2);
    assert!(d.min().is_nan() && d.max().is_nan());
}

#[test]
fn cdf_of_nan_is_nan() {
    use commonstats::accum::Accumulator;
    for xs in [&[42.0][..], &[1.0, 2.0, 3.0]] {
        let d = digest_of(xs);
        assert!(d.cdf(f64::NAN).is_nan());
        assert!(d.finalize().cdf(f64::NAN).is_nan());
    }
}

// (8) cdf monotone in [0,1].
#[test]
fn cdf_monotone() {
    let d = digest_of(&lcg_sample(5000, 123));
    let mut prev = f64::NEG_INFINITY;
    for i in 0..=400 {
        let x = i as f64 / 400.0 * 1000.0;
        let c = d.cdf(x);
        assert!(c >= prev - 1e-12, "cdf decreased at x={x}: {c} < {prev}");
        assert!((0.0..=1.0).contains(&c), "cdf out of [0,1] at x={x}: {c}");
        prev = c;
    }
}

// quantile_edges: k + 1 ascending edges spanning the exact sample min and max
// (fewer on tied data, which `quantile_edges_of_tied_data_bin_it` covers).
#[test]
fn quantile_edges_span_sample_and_ascend() {
    let xs = lcg_sample(5000, 55);
    let mut sorted = xs.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let d = digest_of(&xs);
    for k in [1usize, 10] {
        let edges = quantile_edges(&d, k).unwrap();
        assert_eq!(edges.len(), k + 1);
        assert_eq!(edges[0], sorted[0]); // exact sample min
        assert_eq!(edges[k], sorted[sorted.len() - 1]); // exact sample max
        assert!(edges.windows(2).all(|w| w[1] > w[0]));
    }
}

#[test]
fn quantile_edges_of_tied_data_bin_it() {
    let xs: Vec<f64> = (0..1000).map(|i| (i - 499).max(0) as f64).collect();
    let edges = quantile_edges(&digest_of(&xs), 10).unwrap();
    assert_eq!((edges[0], edges[edges.len() - 1]), (0.0, 500.0));
    let h = histogram(&xs, Bins::Edges(edges)).unwrap();
    assert_eq!(h.counts.iter().sum::<u64>(), 1000);
    assert_eq!(quantile_edges(&digest_of(&[3.0; 50]), 4).unwrap(), [3.0]);
}

#[test]
fn interpolation_next_to_extremes() {
    let d = digest_of(&[-f64::MAX, f64::MAX]);
    assert_eq!(d.cdf(0.0), 0.5);
    let d = digest_of(&vec![1e308; 5000]);
    assert_eq!(d.quantile(0.5).unwrap(), 1e308);
}

#[test]
fn infinite_ends_keep_finite_middle() {
    let d = digest_of(&[f64::NEG_INFINITY, 0.0, f64::INFINITY]);
    assert_eq!(d.quantile(0.25).unwrap(), f64::NEG_INFINITY);
    assert_eq!(d.quantile(0.5).unwrap(), 0.0);
    assert_eq!(d.quantile(0.75).unwrap(), f64::INFINITY);
}

/// A centroid of tied values keeps that value, so no quantile passes the exact
/// maximum and the quantile function never decreases.
#[test]
fn ties_keep_their_value_and_the_order() {
    let mut d = TDigest::empty();
    for _ in 0..1000 {
        d.update(0.1);
    }
    for q in [0.25, 0.5, 0.75] {
        assert_eq!(d.quantile(q).unwrap(), 0.1);
    }
    let mut d = TDigest::empty();
    for x in lcg_sample(20_000, 7) {
        d.update((x / 1000.0).min(0.7));
    }
    let mut prev = d.min();
    for i in 0..=10_000 {
        let q = d.quantile(i as f64 / 1e4).unwrap();
        assert!(
            prev <= q && q <= 0.7,
            "quantile({}) = {q} after {prev}",
            i as f64 / 1e4
        );
        prev = q;
    }
}

/// `cdf` at an infinite value of the data stays inside the jump there.
#[test]
fn cdf_at_an_infinite_value_is_inside_its_jump() {
    let mut d = TDigest::empty();
    for x in [f64::NEG_INFINITY, 0.0, 1.0, 2.0] {
        d.update(x);
    }
    let p = d.cdf(f64::NEG_INFINITY);
    assert!((0.0..=0.25).contains(&p), "{p}");
    assert_eq!(d.cdf(f64::INFINITY), 1.0);
}
