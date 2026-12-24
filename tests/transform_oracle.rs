//! Oracle-based integration tests for src/transform/*.
//! Run: cargo test (base transforms); cargo test --features dist (`quantile_map`).

mod common;
use common::{Tol, assert_close, load};

use commonstats::nan::complete;
use commonstats::transform::{Ties, rank};

// ── rank ─────────────────────────────────────────────────────────────────────

#[derive(serde::Deserialize)]
struct RankRecord {
    // NaN stored as null in fixture so serde_json can parse it; None → f64::NAN on use.
    input: Vec<Option<f64>>,
    method: String,
    expected: Vec<f64>,
}

fn opt_vec_to_f64(v: &[Option<f64>]) -> Vec<f64> {
    v.iter().map(|&x| x.unwrap_or(f64::NAN)).collect()
}

fn method_to_ties(m: &str) -> Ties {
    match m {
        "average" => Ties::Average,
        "min" => Ties::Min,
        "max" => Ties::Max,
        "dense" => Ties::Dense,
        "ordinal" => Ties::Ordinal,
        other => panic!("unknown ties method: {other}"),
    }
}

#[test]
fn rank_oracle() {
    let records: Vec<RankRecord> = load("rankdata");
    for r in &records {
        let ties = method_to_ties(&r.method);
        // The fixture drops NaN before ranking (scipy on the non-NaN values).
        let input_f64 = complete(&opt_vec_to_f64(&r.input)).unwrap();
        let got = rank(&input_f64, ties)
            .unwrap_or_else(|e| panic!("rank({:?}, {:?}): {:?}", r.input, r.method, e));
        assert_eq!(
            got.len(),
            r.expected.len(),
            "rank output length mismatch for input {:?} method {}",
            r.input,
            r.method
        );
        for (i, (&g, &w)) in got.iter().zip(r.expected.iter()).enumerate() {
            assert_close(
                &format!("rank[{}] input={:?} method={}", i, r.input, r.method),
                g,
                w,
                Tol {
                    rel: 1e-14,
                    abs: 1e-14,
                },
            );
        }
    }
}

// ── box_cox ──────────────────────────────────────────────────────────────────

use commonstats::transform::box_cox;

#[derive(serde::Deserialize)]
struct PowerRecord {
    lambda: f64,
    x: f64,
    expected: Option<f64>,
}

#[test]
fn boxcox_oracle() {
    let records: Vec<PowerRecord> = load("boxcox");
    for r in &records {
        let result = box_cox(&[r.x], r.lambda);
        match r.expected {
            None => {
                // x<=0 rows: expect DomainError
                assert!(
                    matches!(result, Err(commonstats::error::StatError::DomainError(_))),
                    "box_cox([{}], lambda={}) should be DomainError, got {:?}",
                    r.x,
                    r.lambda,
                    result
                );
            }
            Some(w) => {
                let got = result
                    .unwrap_or_else(|e| panic!("box_cox([{}], lambda={}): {:?}", r.x, r.lambda, e));
                assert_close(
                    &format!("box_cox x={} lambda={}", r.x, r.lambda),
                    got[0],
                    w,
                    Tol {
                        rel: 1e-14 + 1e-16 * r.lambda.abs(),
                        abs: 1e-14,
                    },
                );
            }
        }
    }
}

#[test]
fn boxcox_domain_error_on_nonpositive() {
    use commonstats::error::StatError;
    // First non-positive x triggers DomainError — no partial output
    let r = box_cox(&[1.0, 0.0, 2.0], 1.0);
    assert!(matches!(r, Err(StatError::DomainError(_))));
}

/// λ must be finite, whatever the data.
#[test]
fn power_transforms_reject_a_non_finite_lambda() {
    use commonstats::error::StatError;
    for l in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for r in [box_cox(&[1.0, 2.0], l), yeo_johnson(&[-1.0, 2.0], l)] {
            assert!(matches!(r, Err(StatError::DomainError(_))), "{l}: {r:?}");
        }
    }
}

// ── yeo_johnson ──────────────────────────────────────────────────────────────

use commonstats::transform::yeo_johnson;

#[derive(serde::Deserialize)]
struct YjRecord {
    lambda: f64,
    x: f64,
    expected: f64,
}

#[test]
fn yeojohnson_oracle() {
    let records: Vec<YjRecord> = load("yeojohnson");
    for r in &records {
        let got = yeo_johnson(&[r.x], r.lambda)
            .unwrap_or_else(|e| panic!("yeo_johnson([{}], lambda={}): {:?}", r.x, r.lambda, e));
        assert_close(
            &format!("yeo_johnson x={} lambda={}", r.x, r.lambda),
            got[0],
            r.expected,
            Tol {
                rel: 1e-14 + 1e-16 * r.lambda.abs(),
                abs: 1e-14,
            },
        );
    }
}

// The exponent 2 − λ rounds by 2 at the first λ; the overflow keeps its sign.
#[test]
fn yeo_johnson_overflow_keeps_its_sign() {
    for lambda in [-18014398509481988.0, -18014398509481984.0] {
        assert_eq!(yeo_johnson(&[-1.0], lambda).unwrap(), [f64::NEG_INFINITY]);
    }
}

// ── normal_scores ─────────────────────────────────────────────────────────────

use commonstats::transform::normal_scores;

#[derive(serde::Deserialize)]
struct NsRecord {
    // NaN stored as null in fixture; None → f64::NAN on use.
    input: Vec<Option<f64>>,
    expected: Vec<f64>,
}

#[test]
fn normal_scores_oracle() {
    let records: Vec<NsRecord> = load("normal_scores");
    for r in &records {
        // The fixture drops NaN before scoring.
        let input_f64 = complete(&opt_vec_to_f64(&r.input)).unwrap();
        let got = normal_scores(&input_f64)
            .unwrap_or_else(|e| panic!("normal_scores({:?}): {:?}", r.input, e));
        assert_eq!(
            got.len(),
            r.expected.len(),
            "length mismatch for {:?}",
            r.input
        );
        for (i, (&g, &w)) in got.iter().zip(r.expected.iter()).enumerate() {
            assert_close(
                &format!("normal_scores[{}] input={:?}", i, input_f64),
                g,
                w,
                Tol {
                    rel: 1e-12,
                    abs: 1e-14,
                },
            );
        }
    }
}

#[derive(serde::Deserialize)]
struct NsLargeRecord {
    n: usize,
    rank: usize,
    expected: f64,
}

/// Both ends of long tie-free data at full relative precision, the score of
/// rank `r` the exact negative of that of rank `n + 1 − r`.
#[test]
fn normal_scores_large_n() {
    let records: Vec<NsLargeRecord> = load("normal_scores_large");
    for n in [10_000, 1_000_000] {
        let v: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let z = normal_scores(&v).unwrap();
        assert!((0..n).all(|i| z[i] == -z[n - 1 - i]), "n = {n}");
        for r in records.iter().filter(|r| r.n == n) {
            let tol = Tol {
                rel: 2e-15,
                abs: 0.0,
            };
            let label = format!("normal_scores n={n} rank={}", r.rank);
            assert_close(&label, z[r.rank - 1], r.expected, tol);
        }
    }
}

// ── empty / NaN input ────────────────────────────────────────────────────────

/// Every slice entry point rejects empty input with `EmptyInput`. The batch
/// statistics propagate NaN (the result is NaN, all-NaN included), and
/// `nan::complete` first gives the run on the NaN-free values.
#[test]
fn slice_entry_points_propagate_nan() {
    use commonstats::density::{Bandwidth, Kde, Kernel};
    use commonstats::error::StatError;
    use commonstats::{Ddof, describe, kurtosis_excess, mean, median, sd, skewness, var};
    type Entry = fn(&[f64]) -> Result<Vec<f64>, StatError>;
    let entries: [(&str, Entry); 8] = [
        ("mean", |xs| mean(xs).map(|v| vec![v])),
        ("median", |xs| median(xs).map(|v| vec![v])),
        ("var", |xs| var(xs, Ddof::Sample).map(|v| vec![v])),
        ("sd", |xs| sd(xs, Ddof::Population).map(|v| vec![v])),
        ("skewness", |xs| skewness(xs).map(|v| vec![v])),
        ("kurtosis_excess", |xs| kurtosis_excess(xs).map(|v| vec![v])),
        ("describe", |xs| {
            describe(xs).map(|d| {
                vec![
                    d.min,
                    d.q1,
                    d.median,
                    d.q3,
                    d.max,
                    d.mean,
                    d.sd_sample,
                    d.skewness,
                    d.kurtosis_excess,
                ]
            })
        }),
        ("kde", |xs| {
            Kde::fit(xs, Kernel::Gaussian, Bandwidth::Silverman).map(|k| {
                let mut v = k.evaluate(&[2.5]);
                v.push(k.bandwidth());
                v
            })
        }),
    ];
    let finite = [1.0, 2.5, 4.0, 7.0];
    let with_nan = [f64::NAN, 1.0, 2.5, f64::NAN, 4.0, 7.0, f64::NAN];
    for (name, f) in entries {
        assert_eq!(f(&[]), Err(StatError::EmptyInput), "{name}");
        let all_nan = f(&[f64::NAN, f64::NAN]).unwrap();
        let got = f(&with_nan).unwrap();
        assert!(all_nan.iter().all(|v| v.is_nan()), "{name}: {all_nan:?}");
        assert!(got.iter().all(|v| v.is_nan()), "{name}: {got:?}");
        assert_eq!(f(&complete(&with_nan).unwrap()), f(&finite), "{name}");
    }
}

/// One output per input; NaN at the NaN positions, the rest computed among
/// the non-NaN values.
#[test]
fn transforms_keep_positions() {
    use commonstats::error::StatError;
    let r = rank(&[3.0, f64::NAN, 1.0], Ties::Average).unwrap();
    assert_eq!((r.len(), r[0], r[2]), (3, 2.0, 1.0));
    assert!(r[1].is_nan());
    // −0.0 and 0.0 tie: Ordinal keeps their order of appearance, as scipy.
    assert_eq!(
        rank(&[0.0, -0.0, 0.0], Ties::Ordinal).unwrap(),
        [1.0, 2.0, 3.0]
    );
    type Entry = fn(&[f64]) -> Result<Vec<f64>, StatError>;
    let entries: [(&str, Entry); 5] = [
        ("rank", |xs| rank(xs, Ties::Ordinal)),
        ("box_cox", |xs| box_cox(xs, 0.5)),
        ("yeo_johnson", |xs| yeo_johnson(xs, 0.5)),
        ("normal_scores", normal_scores),
        ("yeo_johnson lambda 2", |xs| yeo_johnson(xs, 2.0)),
    ];
    let with_nan = [f64::NAN, 1.0, 2.5, f64::NAN, 4.0, 7.0, f64::NAN];
    let finite = [1.0, 2.5, 4.0, 7.0];
    for (name, f) in entries {
        assert_eq!(f(&[]), Err(StatError::EmptyInput), "{name}");
        let all = f(&[f64::NAN, f64::NAN]).unwrap();
        assert!(all.len() == 2 && all.iter().all(|v| v.is_nan()), "{name}");
        let got = f(&with_nan).unwrap();
        assert_eq!(got.len(), with_nan.len(), "{name}");
        let kept: Vec<f64> = got.iter().copied().filter(|v| !v.is_nan()).collect();
        assert!(
            [0, 3, 6].iter().all(|&i| got[i].is_nan()),
            "{name}: {got:?}"
        );
        assert_eq!(kept, f(&finite).unwrap(), "{name}");
    }
}

// ── quantile_normalize ────────────────────────────────────────────────────────

use commonstats::transform::{Infinities, quantile_normalize};

#[derive(serde::Deserialize)]
struct QnFixture {
    matrix: Vec<Vec<f64>>,
    expected: Vec<Vec<f64>>,
}

#[test]
fn quantile_normalize_bolstad_example() {
    let fixture: QnFixture = load("quantile_normalize");
    let cols: Vec<&[f64]> = fixture.matrix.iter().map(|c| c.as_slice()).collect();
    let got = quantile_normalize(&cols, Infinities::AsMissing).unwrap();
    assert_eq!(got.len(), fixture.expected.len(), "column count mismatch");
    for (j, (gc, ec)) in got.iter().zip(fixture.expected.iter()).enumerate() {
        assert_eq!(gc.len(), ec.len(), "row count mismatch col {j}");
        for (i, (&g, &w)) in gc.iter().zip(ec.iter()).enumerate() {
            assert_close(
                &format!("qn[col={j}][row={i}]"),
                g,
                w,
                Tol {
                    rel: 1e-12,
                    abs: 1e-14,
                },
            );
        }
    }
}

#[derive(serde::Deserialize)]
struct QnMissingCase {
    label: String,
    // Columns; `null` is a missing (NaN) entry, in `matrix` and in `expected`.
    matrix: Vec<Vec<Option<f64>>>,
    expected: Vec<Vec<Option<f64>>>,
}

#[test]
fn quantile_normalize_missing_values_oracle() {
    let mut cases: Vec<QnMissingCase> = Vec::new();
    for name in ["quantile_normalize_missing", "quantile_normalize_huge"] {
        let more: Vec<QnMissingCase> = load(name);
        cases.extend(more);
    }
    for case in &cases {
        let cols: Vec<Vec<f64>> = case
            .matrix
            .iter()
            .map(|c| c.iter().map(|v| v.unwrap_or(f64::NAN)).collect())
            .collect();
        let refs: Vec<&[f64]> = cols.iter().map(|c| c.as_slice()).collect();
        let got = quantile_normalize(&refs, Infinities::AsMissing).unwrap();
        for (j, (gc, ec)) in got.iter().zip(case.expected.iter()).enumerate() {
            for (i, (&g, e)) in gc.iter().zip(ec.iter()).enumerate() {
                let label = format!("{}[col={j}][row={i}]", case.label);
                match e {
                    Some(w) => assert_close(
                        &label,
                        g,
                        *w,
                        Tol {
                            rel: 1e-12,
                            abs: 1e-14,
                        },
                    ),
                    None => assert!(g.is_nan(), "{label}: got {g}, want NaN"),
                }
            }
        }
    }
}

fn assert_cols_close(got: &[Vec<f64>], want: &[&[f64]]) {
    for (j, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        for (i, (&g, &w)) in g.iter().zip(w.iter()).enumerate() {
            if w.is_finite() {
                let tol = Tol {
                    rel: 1e-15,
                    abs: 0.0,
                };
                assert_close(&format!("col {j} row {i}"), g, w, tol);
            } else {
                assert_eq!(g, w, "col {j} row {i}");
            }
        }
    }
}

#[test]
fn quantile_normalize_as_extremes_pools_a_decreasing_target() {
    // B's +∞ adds nothing at position 2, so the plain means [50.5, 101, 3]
    // decrease; pooling positions 1 and 2 gives (2 + 200 + 3)/3 = 205/3 for
    // both, and A keeps its order.
    let a = [1.0, 2.0, 3.0];
    let b = [100.0, 200.0, f64::INFINITY];
    let got = quantile_normalize(&[&a, &b], Infinities::AsExtremes).unwrap();
    let p = 205.0 / 3.0;
    assert_cols_close(&got, &[&[50.5, p, p], &[50.5, p, f64::INFINITY]]);
}

/// Grid positions 1 and 2 of the target get no finite contribution, and the
/// values 0 and 3 next to them differ by more than `f64::MAX`. The target is
/// a, (2a + b)/3, (a + 2b)/3, b, and the finite value of `c` maps to its
/// middle, (a + b)/2.
#[test]
fn quantile_normalize_as_extremes_fills_a_wide_gap() {
    const INF: f64 = f64::INFINITY;
    let (lo, hi) = (-1.7e308, 1e308);
    let a = [lo, INF, INF, INF];
    let b = [-INF, -INF, -INF, hi];
    let c = [-INF, 0.0, INF, f64::NAN];
    let got = quantile_normalize(&[&a, &b, &c], Infinities::AsExtremes).unwrap();
    let mid = 0.5 * lo + 0.5 * hi;
    assert!((got[2][1] / mid - 1.0).abs() < 1e-14, "{:e}", got[2][1]);
    assert_eq!((got[0][0], got[1][3]), (lo, hi));
}

#[test]
fn quantile_normalize_as_extremes_without_finite_target_gives_nan() {
    // One column [−∞, 5, +∞] with a NaN: stretched onto 4 points every grid
    // value touches an infinity, so no position has a finite target.
    let a = [f64::NEG_INFINITY, 5.0, f64::INFINITY, f64::NAN];
    let got = quantile_normalize(&[&a], Infinities::AsExtremes).unwrap();
    assert_eq!(got[0][0], f64::NEG_INFINITY);
    assert!(got[0][1].is_nan());
    assert_eq!(got[0][2], f64::INFINITY);
    assert!(got[0][3].is_nan());
}

/// Deterministic matrices with ties, NaN and (when `infinities`) ±∞.
fn qn_test_matrices(infinities: bool) -> Vec<Vec<Vec<f64>>> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as u32
    };
    let mut out = Vec::new();
    for _ in 0..300 {
        let n = 1 + (next() % 9) as usize;
        let ncols = 1 + (next() % 4) as usize;
        let m = (0..ncols)
            .map(|_| {
                (0..n)
                    .map(|_| match next() % 10 {
                        0 => f64::NAN,
                        1 if infinities => f64::INFINITY,
                        2 if infinities => f64::NEG_INFINITY,
                        // Few distinct values, so ties are common.
                        _ => f64::from(next() % 6) * 1.5 - 2.0,
                    })
                    .collect()
            })
            .collect();
        out.push(m);
    }
    out
}

#[test]
fn quantile_normalize_order_holds_at_ulp_spacing() {
    // Values a few ulps apart, one column NaN-reduced, so the second column's
    // ranks are stretched onto fractional target positions over a nearly flat
    // target: `a·(1 − f) + b·f` is not monotone in `f` at that spacing and
    // mapped 3.700000000000001 above 3.7000000000000015.
    let a = [
        3.700000000000002,
        3.700000000000002,
        3.700000000000002,
        3.700000000000002,
        3.7000000000000015,
    ];
    let b = [
        3.7000000000000015,
        3.700000000000002,
        3.7,
        3.700000000000001,
        f64::NAN,
    ];
    for inf in [Infinities::AsMissing, Infinities::AsExtremes] {
        let out = quantile_normalize(&[&a, &b], inf).unwrap();
        for (col, o) in [(&a[..], &out[0]), (&b[..], &out[1])] {
            for (i, (&x, &ox)) in col.iter().zip(o.iter()).enumerate() {
                for (j, (&y, &oy)) in col.iter().zip(o.iter()).enumerate() {
                    if x < y {
                        assert!(ox <= oy, "{inf:?} rows {i}, {j}: {x} < {y} but {ox} > {oy}");
                    }
                }
            }
        }
    }
}

#[test]
fn quantile_normalize_preserves_column_order() {
    for inf in [Infinities::AsMissing, Infinities::AsExtremes] {
        for m in qn_test_matrices(true) {
            let refs: Vec<&[f64]> = m.iter().map(|c| c.as_slice()).collect();
            let got = quantile_normalize(&refs, inf).unwrap();
            // Finite values map to NaN only where no grid position has a
            // finite target (documented), and then all of them do.
            let finite_out = || {
                m.iter()
                    .flatten()
                    .zip(got.iter().flatten())
                    .filter(|(x, _)| x.is_finite())
                    .map(|(_, &o)| o)
            };
            let no_target = finite_out().any(f64::is_nan);
            assert!(!no_target || finite_out().all(f64::is_nan), "{inf:?} {m:?}");
            assert!(!no_target || inf == Infinities::AsExtremes, "{m:?}");
            for (col, out) in m.iter().zip(got.iter()) {
                for (i, (&x, &ox)) in col.iter().zip(out.iter()).enumerate() {
                    // NaN and ±∞ come back unchanged under both conventions.
                    if !x.is_finite() {
                        assert_eq!(ox.to_bits(), x.to_bits(), "{inf:?} {m:?}: row {i}");
                        continue;
                    }
                    if no_target {
                        continue;
                    }
                    for (&y, &oy) in col.iter().zip(out.iter()) {
                        if y.is_nan() || (inf == Infinities::AsMissing && y.is_infinite()) {
                            continue;
                        }
                        if x < y {
                            assert!(ox <= oy, "{inf:?} {m:?}: {x} < {y} but {ox} > {oy}");
                        } else if x == y {
                            assert_eq!(ox, oy, "{inf:?} {m:?}: tie {x}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn quantile_normalize_as_extremes_without_infinities_is_as_missing() {
    for m in qn_test_matrices(false) {
        let refs: Vec<&[f64]> = m.iter().map(|c| c.as_slice()).collect();
        let a = quantile_normalize(&refs, Infinities::AsMissing).unwrap();
        let b = quantile_normalize(&refs, Infinities::AsExtremes).unwrap();
        let bits = |v: &[Vec<f64>]| -> Vec<Vec<u64>> {
            v.iter()
                .map(|c| c.iter().map(|x| x.to_bits()).collect())
                .collect()
        };
        assert_eq!(bits(&a), bits(&b), "{m:?}");
    }
}

#[test]
fn quantile_normalize_infinities_are_kept_out_like_nan() {
    // ±∞ stays in place and, like NaN, is left out of the ranks and the
    // reference row: the finite outputs equal those with NaN in its place.
    let c0 = [2.0, f64::INFINITY, 3.0, 5.0];
    let c1 = [1.0, 4.0, f64::NEG_INFINITY, 4.0];
    let c2 = [3.0, 6.0, 4.0, f64::NAN];
    let got = quantile_normalize(&[&c0, &c1, &c2], Infinities::AsMissing).unwrap();
    let n0 = [2.0, f64::NAN, 3.0, 5.0];
    let n1 = [1.0, 4.0, f64::NAN, 4.0];
    let want = quantile_normalize(&[&n0, &n1, &c2], Infinities::AsMissing).unwrap();
    assert_eq!(got[0][1], f64::INFINITY);
    assert_eq!(got[1][2], f64::NEG_INFINITY);
    assert!(got[2][3].is_nan());
    for (j, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        for (i, (&g, &w)) in g.iter().zip(w.iter()).enumerate() {
            assert!(
                !g.is_finite() || g == w,
                "col {j} row {i}: {g} vs NaN-substituted {w}"
            );
            assert!(g.is_finite() || !w.is_finite(), "col {j} row {i} not kept");
        }
    }
}

#[test]
fn quantile_normalize_empty_is_err() {
    use commonstats::error::StatError;
    assert_eq!(
        quantile_normalize(&[], Infinities::AsMissing),
        Err(StatError::EmptyInput)
    );
}

#[test]
fn quantile_normalize_unequal_columns_is_err() {
    use commonstats::error::StatError;
    let col0 = [1.0f64, 2.0];
    let col1 = [1.0f64, 2.0, 3.0];
    let r = quantile_normalize(&[&col0, &col1], Infinities::AsMissing);
    assert!(matches!(r, Err(StatError::MismatchedLengths { .. })));
}

// ── Quantile mapping (requires --features dist) ──────────────────────────────

#[cfg(feature = "dist")]
mod quantile_map_tests {
    use commonstats::StatError;
    use commonstats::dist::continuous::Normal;

    fn normal() -> Normal {
        Normal::new(0.0, 1.0).unwrap()
    }

    #[test]
    fn quantile_map_asymmetric_point() {
        // Off the median: at x = 0 cdf/sf and quantile/isf agree.
        let to = Normal::new(1.0, 2.0).unwrap();
        let mapped = commonstats::transform::quantile_map(1.5, &normal(), &to).unwrap();
        assert!((mapped - 4.0).abs() < 1e-12, "got {mapped:e}");
    }

    /// Both tails keep their digits, where the cdf rounds to 1 too; the median
    /// and ±∞ map exactly.
    #[test]
    fn quantile_map_keeps_both_tails() {
        use commonstats::transform::quantile_map;
        const INF: f64 = f64::INFINITY;
        let to = Normal::new(1.0, 1.0).unwrap();
        for x in [-37.0, -9.0, -6.0, -0.5, 0.5, 2.0, 6.0, 8.0, 9.0, 37.0] {
            let got = quantile_map(x, &normal(), &to).unwrap();
            assert!((got - (x + 1.0)).abs() <= 1e-14 * x.abs(), "{x}: {got:e}");
        }
        for (x, want) in [(0.0, 1.0), (INF, INF), (-INF, -INF)] {
            assert_eq!(quantile_map(x, &normal(), &to).unwrap(), want);
        }
        assert!(matches!(
            quantile_map(f64::NAN, &normal(), &to),
            Err(StatError::ProbabilityOutOfRange(_))
        ));
    }
}

#[test]
fn quantile_normalize_huge() {
    let (a, b) = ([f64::MAX, 1.0], [f64::MAX, 2.0]);
    let out = quantile_normalize(&[&a, &b], Infinities::AsMissing).unwrap();
    assert_eq!(out[0], [f64::MAX, 1.5]);
    assert_eq!(out[1], [f64::MAX, 1.5]);
    // Tiny values keep their plain mean, bit for bit.
    let (c, d) = ([3e-300, 1e-300, 2e-300], [1e-300, 5e-300, 4e-300]);
    let out = quantile_normalize(&[&c, &d], Infinities::AsMissing).unwrap();
    let t = [
        (1e-300 + 1e-300) / 2.0,
        (2e-300 + 4e-300) / 2.0,
        (3e-300 + 5e-300) / 2.0,
    ];
    assert_eq!(out[0], [t[2], t[0], t[1]]);
    assert_eq!(out[1], [t[0], t[2], t[1]]);
}

#[test]
fn power_tiny_t() {
    use commonstats::transform::{box_cox, yeo_johnson};
    assert_eq!(
        yeo_johnson(&[1e-300, 1.0, 1e300], 1e-300).unwrap()[0],
        1e-300
    );
    assert_eq!(box_cox(&[2.0], 1e-320).unwrap()[0], 2f64.ln());
}
