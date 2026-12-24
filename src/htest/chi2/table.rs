//! Independence in a table and Fisher's exact test ([`Table`]).
use super::ext::{Ext, excl_sums, ext_sum, sqrt_ratio};
use super::{EXACT_BELOW, chi2_sf, scale_down, term_inexact, total_out_of_range};
use crate::Sidedness;
use crate::error::StatError;
use crate::htest::ci::check_level;
use crate::htest::fisher::fisher2;
use crate::htest::result::{
    Ci, EffectKind, EffectSize, Method, TestResult, analytic, effect, no_scheme, upper_only,
};
use crate::htest::scale::scale_exp;
use crate::math;
use crate::{htest::perm, resample::draw_permutation};
use alloc::vec::Vec;

/// `(rows, cols)` of a contingency `table`: `TooFewObservations` for fewer than 2
/// rows, `DomainError` unless it is rectangular with ≥ 2 columns.
fn table_shape(table: &[&[f64]]) -> Result<(usize, usize), StatError> {
    let rows = table.len();
    if rows < 2 {
        return Err(StatError::TooFewObservations {
            needed: 2,
            got: rows,
        });
    }
    let cols = table[0].len();
    if cols < 2 || table.iter().any(|r| r.len() != cols) {
        return Err(StatError::DomainError(
            "contingency table must be rectangular, ≥2×2",
        ));
    }
    Ok((rows, cols))
}

/// Row totals, column totals and grand total of the row-major `cells` of a
/// table with `cols` columns.
fn margins(cells: &[f64], cols: usize) -> (Vec<f64>, Vec<f64>, f64) {
    let row_tot: Vec<f64> = cells.chunks_exact(cols).map(|r| r.iter().sum()).collect();
    let col_tot: Vec<f64> = (0..cols)
        .map(|j| cells.iter().skip(j).step_by(cols).sum())
        .collect();
    let grand: f64 = row_tot.iter().sum();
    (row_tot, col_tot, grand)
}

/// Pearson χ² of the row-major `cells` with margins `row_tot`, `col_tot`,
/// `grand`: expected cell e = rowᵢ·colⱼ/grand, cells with e ≤ 0 skipped. The
/// flag is set when a cell's arithmetic left the normal float range.
fn chi2_cells(cells: &[f64], row_tot: &[f64], col_tot: &[f64], grand: f64) -> (f64, bool) {
    let mut chi2 = 0.0;
    let mut inexact = false;
    for (row, &ri) in cells.chunks_exact(col_tot.len()).zip(row_tot) {
        for (&o, &cj) in row.iter().zip(col_tot) {
            let e = ri * cj / grand;
            if e > 0.0 {
                let d = o - e;
                inexact |= term_inexact(d, e);
                chi2 += d * d / e;
            } else if ri > 0.0 && cj > 0.0 {
                inexact = true;
            }
        }
    }
    (chi2, inexact)
}

/// Pearson χ² and the grand total of the row-major `cells`, in extended
/// range. With o a cell, Rx and Cx the rest of its row and column and Rest
/// everything outside both, o·N − r·c = o·Rest − Rx·Cx, so a cell's term
/// (oN − rc)²/(N·r·c) has no cancellation between large sums, and each
/// product keeps its own exponent.
fn chi2_table_ext(cells: &[f64], cols: usize) -> (Ext, Ext) {
    let rows = cells.len() / cols;
    let at = |i: usize, j: usize| i * cols + j;
    let o: Vec<Ext> = cells.iter().map(|&c| Ext::new((c, 0.0), 0)).collect();
    let mut rx = alloc::vec![Ext::ZERO; o.len()];
    let mut r_tot = Vec::with_capacity(rows);
    for (i, row) in o.chunks_exact(cols).enumerate() {
        rx[at(i, 0)..at(i + 1, 0)].copy_from_slice(&excl_sums(row));
        r_tot.push(ext_sum(row));
    }
    let mut cx = alloc::vec![Ext::ZERO; o.len()];
    let mut rest = alloc::vec![Ext::ZERO; o.len()];
    let mut c_tot = Vec::with_capacity(cols);
    for j in 0..cols {
        let col: Vec<Ext> = (0..rows).map(|i| o[at(i, j)]).collect();
        let rx_col: Vec<Ext> = (0..rows).map(|i| rx[at(i, j)]).collect();
        for (i, (c, r)) in excl_sums(&col)
            .into_iter()
            .zip(excl_sums(&rx_col))
            .enumerate()
        {
            cx[at(i, j)] = c;
            rest[at(i, j)] = r;
        }
        c_tot.push(ext_sum(&col));
    }
    let n = ext_sum(&r_tot);
    let mut chi2 = Ext::ZERO;
    for (i, &r) in r_tot.iter().enumerate() {
        for (j, &c) in c_tot.iter().enumerate() {
            if r.m == 0.0 || c.m == 0.0 {
                continue;
            }
            let k = at(i, j);
            let d = o[k].mul(rest[k]).add(rx[k].mul(cx[k]).neg());
            chi2 = chi2.add(d.mul(d).div(n.mul(r).mul(c)));
        }
    }
    (chi2, n)
}

/// `(χ², grand total)` of a table. The cells are used as they are unless the
/// grand total or a cell's arithmetic leaves the normal float range or the χ²
/// overflows; then the counts are multiplied by 2^-k (k from the largest
/// count) and the results carry 2^k in their exponent, as χ²(c·O) = c·χ²(O).
/// If the scaled table still leaves the normal range (a count far below the
/// largest), or χ² is small next to the total (`EXACT_BELOW`), the whole sum is done in
/// extended range.
fn chi2_table(
    cells: &[f64],
    cols: usize,
    row_tot: &[f64],
    col_tot: &[f64],
    grand: f64,
) -> (Ext, Ext) {
    let (chi2, inexact) = chi2_cells(cells, row_tot, col_tot, grand);
    if !(inexact || chi2 < EXACT_BELOW * grand || total_out_of_range(grand) || !chi2.is_finite()) {
        return (Ext::plain(chi2, 0), Ext::plain(grand, 0));
    }
    let k = scale_exp(&[cells]);
    let (scaled, lost) = scale_down(cells, k);
    let (row_tot, col_tot, grand) = margins(&scaled, cols);
    let (chi2, inexact) = chi2_cells(&scaled, &row_tot, &col_tot, grand);
    if lost || chi2 < EXACT_BELOW * grand || inexact || !chi2.is_finite() {
        return chi2_table_ext(cells, cols);
    }
    (Ext::plain(chi2, k), Ext::plain(grand, k))
}

/// The hypothesis of a [`Table`] fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum TableH {
    /// Rows and columns are independent (Pearson χ², no Yates correction).
    Independence,
    /// Fisher's exact test of a 2×2 table: the odds ratio is 1, given both
    /// margins.
    FisherExact,
}

/// A contingency table of counts, fitted once for the χ² test of
/// independence and Cramér's V, and for Fisher's exact test of a 2×2 table
/// and its odds ratio.
///
/// ```
/// use commonstats::{EffectKind, Method, Sidedness, Table, TableH};
/// let t: [&[f64]; 2] = [&[10., 20., 30.], &[6., 9., 17.]];
/// let f = Table::fit(&t).unwrap();
/// let r = f.test(TableH::Independence, Sidedness::Greater, Method::Analytic).unwrap();
/// assert!(r.p_value > 0.05);
/// let v = f.effect_size(TableH::Independence, EffectKind::Default).unwrap();
/// assert_eq!(v.kind, EffectKind::CramersV);
/// ```
#[derive(Debug, Clone)]
pub struct Table {
    // Row-major cells; kept for the column-label permutation null.
    cells: Vec<f64>,
    cols: usize,
    // Rows and columns with a non-zero total; they set the df and Cramér's V.
    rows_kept: usize,
    cols_kept: usize,
    grand: f64,
    // χ² and the grand total, each with the power of two that lifts it back
    // from the scaled table (exponent 0 unless the counts are huge or tiny).
    chi2: Ext,
    grand_ext: Ext,
}

impl Table {
    /// Fit `table`, one slice per row, of non-negative counts.
    ///
    /// # Errors
    /// [`StatError::TooFewObservations`] for fewer than 2 rows;
    /// [`StatError::DomainError`] for a ragged table, fewer than 2 columns, or
    /// a negative or non-finite count.
    pub fn fit(table: &[&[f64]]) -> Result<Table, StatError> {
        let (_, cols) = table_shape(table)?;
        let cells = table.concat();
        if cells.iter().any(|&c| !(c.is_finite() && c >= 0.0)) {
            return Err(StatError::DomainError(
                "table: counts must be finite and non-negative",
            ));
        }
        let (row_tot, col_tot, grand) = margins(&cells, cols);
        let rows_kept = row_tot.iter().filter(|&&t| t > 0.0).count();
        let cols_kept = col_tot.iter().filter(|&&t| t > 0.0).count();
        let (chi2, grand_ext) = chi2_table(&cells, cols, &row_tot, &col_tot, grand);
        Ok(Table {
            cells,
            cols,
            rows_kept,
            cols_kept,
            grand,
            chi2,
            grand_ext,
        })
    }

    /// `TableH::Independence`: the Pearson χ² test, `statistic` = Σ (o − e)²/e with e =
    /// rowᵢ·colⱼ/N (cells with e ≤ 0 skipped), `df` = (r − 1)(c − 1) over the rows and columns
    /// with a non-zero total (empty ones are dropped), `df2` =
    /// `None`, p the upper χ² tail. No Yates correction.
    ///
    /// Counts of huge or tiny scale work: when a total or a term leaves the
    /// normal float range, the statistic is computed on the counts scaled by a
    /// power of two, or, when counts are too far apart for that, with every
    /// term carrying its own exponent. `statistic` is +∞ only where the true
    /// value exceeds `f64::MAX` and 0 only where it is below the f64 range.
    ///
    /// Matches `scipy.stats.chi2_contingency(correction=False)` and R
    /// `chisq.test(m, correct = FALSE)` (`tests/fixtures/chi2.json`).
    ///
    /// Under `Method::Permutation`: the table is
    /// expanded row-major into one (row, column) pair per counted unit (cell
    /// (0, 0) first, each cell repeated by its count), the column labels are
    /// shuffled over the units, and each draw's χ² is that of the rebuilt
    /// table (both margins stay fixed). Checked against a per-draw replay of
    /// the published stream (`tests/fixtures/htest_perm.json`).
    ///
    /// `TableH::FisherExact`: with the table `[[a, b], [c, d]]`, `statistic`
    /// = a, `df` = `None`, `df2` = `None`, p from the hypergeometric of a given
    /// both margins, over `max(0, a − d) ..= min(a + b, a + c)`.
    /// `Greater` is the upper tail (odds ratio above 1), `Less` the lower, and
    /// `TwoSided` sums every mass at most the observed one times `1 + 1e-7`
    /// (R's rule, so masses tied in exact arithmetic are not split by
    /// rounding). Each tail is summed from its own masses, never as 1 minus
    /// the other, and each mass is in Loader's saddle-point form with its
    /// exponent as a double-double, ε-relative; a p below the f64 range
    /// is 0. Cost: each sum runs from the mode or from a outward (the mass is
    /// log-concave) until its rest is below ε² of it, about 25 support points
    /// per unit of the null's sd, each the last mass times the pmf ratio (an
    /// exact saddle-point mass every 256 points); it does not grow with the
    /// support. A two-sided p takes about 0.3 µs per unit of sd (about 3 s at
    /// sd 1e7, measured roughly). A null sd above 1e7 is a `DomainError`, as in
    /// `dist::discrete::Hypergeometric`. Matches R `fisher.test` and
    /// `scipy.stats.fisher_exact` (`tests/fixtures/htest_fisher.json`; p within
    /// 9.2e-16 relative of mpmath there, down to p = 3.7e-300). No permutation
    /// scheme.
    ///
    /// # Errors
    /// [`StatError::DomainError`] for `Independence` with a `side` other than
    /// `Greater` or with fewer than 2 rows or 2 columns with a non-zero total;
    /// for `FisherExact` with a table that is not 2×2, a count that is not a
    /// whole number, a total above 2⁵³, a null sd above 1e7, or
    /// `Permutation`; under `Permutation` (`Independence`) also for a count
    /// that is not an integer, a total above `u32::MAX`, and `n_perm` of 0 or
    /// above `u32::MAX` or with more draws than fit in memory.
    ///
    /// ```
    /// use commonstats::{Method, Sidedness, Table, TableH};
    /// let t: [&[f64]; 2] = [&[3., 1.], &[1., 3.]];
    /// let f = Table::fit(&t).unwrap();
    /// let r = f.test(TableH::FisherExact, Sidedness::TwoSided, Method::Analytic).unwrap();
    /// assert!((r.p_value - 34.0 / 70.0).abs() < 1e-15);
    /// ```
    pub fn test(
        &self,
        h: TableH,
        side: Sidedness,
        method: Method,
    ) -> Result<TestResult, StatError> {
        match h {
            TableH::FisherExact => {
                if let Method::Permutation { .. } = method {
                    return Err(no_scheme());
                }
                let f = fisher2(&self.cells)?;
                return Ok(analytic(self.cells[0], None, None, f.p(side), side));
            }
            TableH::Independence => self.independence_kept()?,
        }
        upper_only(side)?;
        let df = ((self.rows_kept - 1) * (self.cols_kept - 1)) as f64;
        let chi2 = self.chi2.value();
        match method {
            Method::Analytic => Ok(analytic(chi2, Some(df), None, chi2_sf(chi2, df), side)),
            Method::Permutation { n_perm, seed } => {
                if self
                    .cells
                    .iter()
                    .any(|&c| !(c >= 0.0 && math::trunc(c) == c))
                {
                    return Err(StatError::DomainError(
                        "permutation needs non-negative integer counts",
                    ));
                }
                // Saturating: a total past u64 still fails the u32 check.
                perm::check(n_perm, self.grand as u64)?;
                let stat = self.shuffle_stat(seed);
                perm::result(chi2, Some(df), None, side, n_perm, false, stat)
            }
        }
    }

    /// The χ² test and Cramér's V need 2 rows and 2 columns with a non-zero
    /// total.
    fn independence_kept(&self) -> Result<(), StatError> {
        if self.rows_kept < 2 || self.cols_kept < 2 {
            return Err(StatError::DomainError(
                "table: needs at least 2 rows and 2 columns with a non-zero total",
            ));
        }
        Ok(())
    }

    /// The χ² of draw `d`: unit `u` keeps its row and takes the column of
    /// unit `π_d[u]`. Rebuilt counts are exact integers, so draw 0 gives the
    /// fitted table and the analytic χ² bit for bit. Needs integer counts
    /// with a total ≤ `u32::MAX`.
    pub(in crate::htest) fn shuffle_stat(&self, seed: u64) -> impl FnMut(u64) -> f64 + '_ {
        let cols = self.cols;
        let n = self.grand as usize;
        let col_of: Vec<u32> = self
            .cells
            .iter()
            .enumerate()
            .flat_map(|(c, &k)| core::iter::repeat_n((c % cols) as u32, k as usize))
            .collect();
        let (row_tot, col_tot, grand) = margins(&self.cells, cols);
        let mut idx = alloc::vec![0u32; n];
        let mut table = alloc::vec![0.0; self.cells.len()];
        move |d| {
            draw_permutation(n, d, seed, &mut idx).expect("buffer of length n ≤ u32::MAX");
            table.fill(0.0);
            let mut u = 0;
            for (c, &k) in self.cells.iter().enumerate() {
                let row = c - c % cols;
                let k = k as usize;
                for &i in &idx[u..u + k] {
                    table[row + col_of[i as usize] as usize] += 1.0;
                }
                u += k;
            }
            chi2_cells(&table, &row_tot, &col_tot, grand).0
        }
    }

    /// `TableH::FisherExact`: the conditional CI of the odds ratio ψ (R
    /// `fisher.test`'s two-sided interval), from Fisher's noncentral
    /// hypergeometric of a: the lower end solves `P(X ≥ a; ψ) = α` and the
    /// upper `P(X ≤ a; ψ) = α`, `α = (1 − level)/2`, each tail summed from its
    /// own terms; the lower end is 0 when a is the support minimum and the
    /// upper +∞ when it is the maximum. Each end is a Newton root in ln ψ with
    /// a bisection safeguard. Matches
    /// `scipy.stats.contingency.odds_ratio(kind='conditional')`
    /// (`tests/fixtures/htest_fisher.json`; each end within 8.9e-15 relative of
    /// mpmath there). R `fisher.test` finds ψ or 1/ψ, whichever is below 1, to
    /// about 1.2e-4 absolute, so its ends agree within 1e-2 relative unless that
    /// number is close to 1.2e-4 or below. Cost:
    /// a few dozen passes, each over the noncentral masses from their peak
    /// outward until the rest is below ε² of the sum, about 25 support points
    /// per unit of the noncentral sd, each the last weight times the pmf ratio
    /// and `ψ^{±1}`, from one exact saddle-point mass at the peak. Both ends
    /// take about 1.2 µs per unit of the null's sd near ψ = 1 (about 12 s at
    /// sd 1e7, measured roughly).
    /// The omnibus `Independence` has no interval.
    ///
    /// # Errors
    /// [`StatError::DomainError`] for `Independence`, and for `FisherExact`
    /// with a table `test` rejects (the null sd cap included);
    /// [`StatError::ProbabilityOutOfRange`] for a
    /// `level` outside (0, 1); [`StatError::NoConvergence`] if a noncentral
    /// sum is not finite (a guard; no table is known to reach it).
    pub fn ci(&self, h: TableH, level: f64) -> Result<Ci, StatError> {
        match h {
            TableH::Independence => {
                return Err(StatError::DomainError(
                    "the omnibus test has no confidence interval",
                ));
            }
            TableH::FisherExact => {}
        }
        let f = fisher2(&self.cells)?;
        check_level(level)?;
        let (lower, upper) = f.ci(level)?;
        Ok(Ci {
            lower,
            upper,
            level,
        })
    }

    /// Effect size. `Independence`: [`EffectKind::CramersV`] (the `Default`)
    /// = √(χ²/(N·min(r − 1, c − 1))), uncorrected (Cramér 1946), r and c
    /// counting only rows and columns with a non-zero total; matches
    /// `scipy.stats.contingency.association(table, method='cramer')`.
    /// `FisherExact`: [`EffectKind::OddsRatio`] (the `Default`), the
    /// conditional maximum-likelihood odds ratio, where the noncentral mean
    /// of a equals a (0 when a is the support minimum, +∞ at the maximum), not
    /// the sample `ad/bc`, found as `ci`'s ends are; matches R
    /// `fisher.test`'s estimate and
    /// `scipy.stats.contingency.odds_ratio(kind='conditional')`
    /// (`tests/fixtures/htest_fisher.json`; within 2.3e-15 relative of mpmath
    /// there). Cost: as one end of `ci`, about 0.4 µs per unit of the null's sd
    /// near ψ = 1 (about 4 s at sd 1e7, measured roughly).
    ///
    /// # Errors
    /// [`StatError::DomainError`] for any other kind, for `Independence` with
    /// fewer than 2 rows or 2 columns with a non-zero total, and for
    /// `FisherExact` with a table `test` rejects; [`StatError::NoConvergence`]
    /// as in `ci`.
    pub fn effect_size(&self, h: TableH, kind: EffectKind) -> Result<EffectSize, StatError> {
        match h {
            TableH::FisherExact => {
                if !matches!(kind, EffectKind::Default | EffectKind::OddsRatio) {
                    return effect(kind, EffectKind::OddsRatio, |_| None);
                }
                let or = fisher2(&self.cells)?.mle()?;
                return effect(kind, EffectKind::OddsRatio, |_| Some(or));
            }
            TableH::Independence => self.independence_kept()?,
        }
        let k = ((self.rows_kept - 1).min(self.cols_kept - 1)) as f64;
        effect(kind, EffectKind::CramersV, |e| {
            (e == EffectKind::CramersV).then(|| sqrt_ratio(self.chi2, self.grand_ext, k))
        })
    }
}
