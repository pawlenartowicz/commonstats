//! Adjusted p-values across many tests.
use crate::error::StatError;
use alloc::vec::Vec;

/// Benjamini–Hochberg adjusted p-values (q-values; Benjamini & Hochberg 1995,
/// JRSS B 57:289), controlling the false discovery rate of `m = p.len()`
/// independent or positively dependent tests.
///
/// Convention: with `p_(1) ≤ … ≤ p_(m)` the p-values sorted ascending,
/// `q_(k) = min(1, min_{k' ≥ k} p_(k') · m / k')`, mapped back to input order;
/// equal p give equal q. Matches R `p.adjust(p, "BH")` and
/// `scipy.stats.false_discovery_control(p, method="bh")`
/// (`tests/fixtures/multi.json`). The same arithmetic as the BH step of
/// neurostats's `q_fdr_bh`.
///
/// `p`: p-values in `[0, 1]`, any length (empty gives an empty result).
/// Returns `m` adjusted p-values in `[0, 1]`, each at least its own p.
///
/// # Errors
/// [`StatError::DomainError`] if a value is NaN or outside `[0, 1]`.
///
/// ```
/// use commonstats::p_adjust_bh;
/// let q = p_adjust_bh(&[0.01, 0.04, 0.03, 0.5]).unwrap();
/// assert_eq!(q, [0.04, 0.04 * (4.0 / 3.0), 0.04 * (4.0 / 3.0), 0.5]);
/// ```
pub fn p_adjust_bh(p: &[f64]) -> Result<Vec<f64>, StatError> {
    if p.iter().any(|x| !(0.0..=1.0).contains(x)) {
        return Err(StatError::DomainError(
            "p_adjust_bh: every p must be in [0, 1]",
        ));
    }
    let m = p.len();
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| p[a].total_cmp(&p[b]));
    // Step-up from the largest p: q_(k) = min(q_(k+1), p_(k) · m / k), the
    // running minimum starting at 1 for the cap.
    let mut q = alloc::vec![0.0f64; m];
    let mut running = 1.0f64;
    for (rank, &i) in order.iter().enumerate().rev() {
        running = running.min(p[i] * (m as f64 / (rank + 1) as f64));
        q[i] = running;
    }
    Ok(q)
}
