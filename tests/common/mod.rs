//! Shared oracle harness: fixture load and close-checks for the `*_oracle.rs`
//! test files. `expected` is the committed mpmath-truth value; the `xcheck`
//! provenance block in the fixture is not modeled here — serde ignores it (it is
//! the audit trail, not part of the recurring test).
//!
//! `allow(dead_code)`: each `*_oracle.rs` is a separate test binary that pulls in
//! the whole harness but uses only its slice. Every item is live in some binary,
//! dead in others.
#![allow(dead_code)]

use serde::Deserialize;

#[derive(Deserialize)]
pub struct Row {
    pub args: Vec<f64>,
    /// mpmath truth; `null` where the quantity is undefined/±∞ (row is skipped).
    pub expected: Option<f64>,
}

/// Relative/absolute tolerance.
pub struct Tol {
    pub rel: f64,
    pub abs: f64,
}

/// Point-wise accuracy check for bespoke-shape fixtures (quantities that do not
/// use the generic check_grid grid). Mirrors the grid check's bulk-row assertion.
pub fn assert_close(label: &str, got: f64, want: f64, tol: Tol) {
    let diff = (got - want).abs();
    let t = tol.abs.max(tol.rel * want.abs());
    assert!(
        diff <= t,
        "{label}: got {got:e}, want {want:e}, diff {diff:e} > tol {t:e}"
    );
}

/// Below this magnitude a truth value is effectively zero, so its sign carries no
/// information; the graceful sign check is skipped there to avoid false failures
/// on near-zero numerical noise (underflowed incomplete-gamma/beta rows).
const SIGN_FLOOR: f64 = 1e-12;

/// `tests/fixtures/{name}.json`.
pub fn load<T: serde::de::DeserializeOwned>(name: &str) -> T {
    let path = format!("{}/tests/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
    let txt = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("missing fixture {path}: {e} — run scripts/gen_oracle.py"));
    serde_json::from_str(&txt).expect("fixture parse")
}

/// The `Sidedness` a fixture names.
pub fn side(s: &str) -> commonstats::Sidedness {
    match s {
        "less" => commonstats::Sidedness::Less,
        "greater" => commonstats::Sidedness::Greater,
        "two_sided" => commonstats::Sidedness::TwoSided,
        other => panic!("unknown side {other}"),
    }
}

/// Always-on check: result is finite, and non-zero with the sign of
/// truth where truth is meaningfully non-zero. Catches NaN/Inf, an underflow to
/// ±0 and a wrong branch even where the numeric tolerance is loose.
fn graceful(name: &str, args: &[f64], got: f64, want: f64) {
    assert!(got.is_finite(), "{name}{args:?}: non-finite result {got:e}");
    if want.abs() > SIGN_FLOOR {
        assert!(
            got != 0.0 && got.signum() == want.signum(),
            "{name}{args:?}: zero or sign mismatch: got {got:e}, want {want:e}"
        );
    }
}

/// Relative error `|got − want|/|want|`: 0 where `got == want` (including
/// ±∞), `|got|` where `want` is 0.
pub fn rel_err(got: f64, want: f64) -> f64 {
    if got == want {
        0.0
    } else if want == 0.0 {
        got.abs()
    } else {
        ((got - want) / want).abs()
    }
}

/// Per fixture: null-skip → graceful check → every row within `tol`.
pub fn check_grid(name: &str, tol: Tol, eval: impl Fn(&[f64]) -> f64) {
    for r in load::<Vec<Row>>(name) {
        let Some(want) = r.expected else { continue }; // expected==null → skip
        let got = eval(&r.args);
        graceful(name, &r.args, got, want);
        let t = tol.abs.max(tol.rel * want.abs());
        let diff = (got - want).abs();
        assert!(
            diff <= t,
            "{name}{:?}: got {got:e}, want {want:e}, diff {diff:e} > tol {t:e}",
            r.args
        );
    }
}

/// The null of a permutation result agrees with its summary: one value per
/// draw, draw 0 the analytic statistic oriented by the side (to 1e-13: OLS
/// recomputes it through the Smith residualisation; the other fits match bit
/// for bit, pinned in `htest::perm`'s unit tests),
/// `p_value` its min-p over one null, `failed` its NaN shuffled draws and
/// `null_max` their largest number (+∞ with a failed draw, −∞ with B = 1).
pub fn assert_perm_null(r: &commonstats::TestResult, label: &str) {
    use commonstats::Sidedness;
    let info = r
        .perm
        .as_ref()
        .expect("permutation result carries PermInfo");
    let null = &info.null;
    assert_eq!(null.len() as u64, info.n_draws, "{label}: null length");
    let t0 = match r.side {
        Sidedness::Greater => r.statistic,
        Sidedness::Less => -r.statistic,
        Sidedness::TwoSided => r.statistic.abs(),
    };
    let tol = Tol {
        rel: 1e-13,
        abs: 0.0,
    };
    assert_close(&format!("{label}: null[0]"), null[0], t0, tol);
    let p = commonstats::resample::min_p_value(&[null], Some(&[&info.null_err])).unwrap();
    assert_eq!(p, r.p_value, "{label}: min_p_value of the null");
    let failed = null[1..].iter().filter(|x| x.is_nan()).count() as u64;
    assert_eq!(failed, info.failed, "{label}: failed");
    let max = if failed > 0 {
        f64::INFINITY
    } else {
        null[1..].iter().copied().fold(f64::NEG_INFINITY, f64::max)
    };
    assert_eq!(max, info.null_max, "{label}: null_max");
}
