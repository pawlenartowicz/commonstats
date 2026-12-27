//! Independence in a table and Fisher's exact test ([`Table`]).
use super::ext::{Ext, excl_sums, ext_sum, sqrt_ratio};
use super::{EXACT_BELOW, chi2_sf, scale_down, term_inexact, total_out_of_range};
use crate::Sidedness;
use crate::dd::{dd_add, dd_div, dd_i128, dd_mul};
use crate::error::StatError;
use crate::htest::ci::check_level;
use crate::htest::fisher::fisher2;
use crate::htest::perm::{self, Exact, Null};
use crate::htest::result::{
    Ci, EffectKind, EffectSize, Method, TestResult, analytic, effect, no_scheme, upper_only,
};
use crate::htest::scale::scale_exp;
use crate::math;
use crate::rng::{CommonStatsRng, hypergeometric::hypergeometric_draw};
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

/// The χ² of a table of whole counts over its total: `Σ (o·N − r·c)²/(r·c)`,
/// up to a factor common to every table with its margins.
fn exact_chi2(cells: &[f64], row_tot: &[f64], col_tot: &[f64], grand: f64) -> Exact {
    let whole = |x: f64| i128::from(x as i64);
    let mut num = (0.0, 0.0);
    for (row, &ri) in cells.chunks_exact(col_tot.len()).zip(row_tot) {
        for (&o, &cj) in row.iter().zip(col_tot) {
            let rc = whole(ri) * whole(cj);
            if rc > 0 {
                let d = dd_i128(whole(o) * whole(grand) - rc);
                num = dd_add(num, dd_div(dd_mul(d, d), dd_i128(rc)));
            }
        }
    }
    Exact {
        num,
        den: (1.0, 0.0),
    }
}

/// Fill the row-major `table` with a random table of whole counts that has the
/// row totals `row_tot` and the column totals `left`, each with the probability
/// that shuffling the column labels of the units gives it. `left` ends at 0.
fn random_table(table: &mut [f64], row_tot: &[f64], left: &mut [i64], rng: &mut CommonStatsRng) {
    // The units not yet placed: those of this row and the rows below.
    let mut units: i64 = left.iter().sum();
    for (row, &r) in table.chunks_exact_mut(left.len()).zip(row_tot) {
        // This row's units not yet placed, and the units of the columns from j on.
        let (mut need, mut pool) = (r as i64, units);
        units -= need;
        for (cell, l) in row.iter_mut().zip(left.iter_mut()) {
            // The last column and the last row have one outcome, which takes no word.
            let x = hypergeometric_draw(pool, *l, need, rng);
            *cell = x as f64;
            pool -= *l;
            *l -= x;
            need -= x;
        }
    }
}

/// The hypothesis of a [`Table`] fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum TableH {
    /// Rows and columns are independent (Pearson χ², no Yates correction).
    #[doc(alias("chisq.test", "chi2_contingency"))]
    Independence,
    /// Fisher's exact test of a 2×2 table: the odds ratio is 1, given both
    /// margins.
    #[doc(alias("fisher.test", "fisher_exact"))]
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
    /// Under `Method::Permutation`: each draw's χ² is that of a table with the
    /// law that shuffling the column labels of the counted units gives, both
    /// margins fixed. The table is drawn cell by cell and not unit by unit, so
    /// a draw costs O(r·c) whatever the counts: row by row, and within a row
    /// column by column, cell (i, j) is hypergeometric given the cells before
    /// it (the law of Patefield 1981, AS 159, and of R `r2dtable`), and the
    /// last cell of a row and the last row are what the margins leave. Draw `d`
    /// takes its words from [`CommonStatsRng::new`]`(seed, d)`. Checked against
    /// a per-draw replay (`tests/fixtures/htest_perm.json`).
    ///
    /// `TableH::FisherExact`: with the table `[[a, b], [c, d]]`, `statistic`
    /// = a, `df` = `None`, `df2` = `None`, p from the hypergeometric of a given
    /// both margins, over `max(0, a − d) ..= min(a + b, a + c)`.
    /// `Greater` is the upper tail (odds ratio above 1), `Less` the lower, and
    /// `TwoSided` sums every mass at most the observed one times `1 + 1e-14`
    /// (SciPy's rule, so masses tied in exact arithmetic are not split by
    /// rounding; R's factor `1 + 1e-7` also counts a larger mass that lies that
    /// close, and gives p = 1 for `[[1, 0], [19999998, 20000000]]`, exact 0.5). Each tail is summed from its own masses, never as 1 minus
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

    /// The χ² of draw `d`: draw 0 is the fitted table, and any other a random
    /// table with its margins (see [`Table::test`]). Draw 0 gives the analytic
    /// χ² bit for bit, or up to rounding where `chi2_table` leaves the plain
    /// sum. Needs integer counts with a total ≤ `u32::MAX`.
    ///
    /// Bound on the rounding: `4ε·(cells·χ² + √(χ²·N))`. The terms are summed
    /// one by one; an expected count is off by about ε·e, which moves its term by
    /// 2ε·|o − e|, and `Σ|o − e| ≤ √(χ²·N)`.
    pub(in crate::htest) fn shuffle_stat(&self, seed: u64) -> impl FnMut(u64, &mut Null) + '_ {
        let cols = self.cols;
        let (row_tot, col_tot, grand) = margins(&self.cells, cols);
        let mut table = self.cells.clone();
        let mut left = alloc::vec![0i64; cols];
        move |d, null| {
            if d == 0 {
                table.copy_from_slice(&self.cells);
            } else {
                let mut rng = CommonStatsRng::new(seed, d);
                for (l, &c) in left.iter_mut().zip(&col_tot) {
                    *l = c as i64;
                }
                random_table(&mut table, &row_tot, &mut left, &mut rng);
            }
            let chi2 = chi2_cells(&table, &row_tot, &col_tot, grand).0;
            let err = 4.0 * f64::EPSILON * (table.len() as f64 * chi2 + math::sqrt(chi2 * grand));
            null.push(chi2, err, || {
                Some(exact_chi2(&table, &row_tot, &col_tot, grand))
            });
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

#[cfg(test)]
mod tests {
    use super::*;

    fn draws(cells: &[f64], cols: usize, n: u64, mut each: impl FnMut(&[f64])) {
        let (rows, columns, _) = margins(cells, cols);
        let mut t = alloc::vec![0.0; cells.len()];
        for d in 1..=n {
            let mut left: Vec<i64> = columns.iter().map(|&c| c as i64).collect();
            random_table(&mut t, &rows, &mut left, &mut CommonStatsRng::new(5, d));
            let (r, c, _) = margins(&t, cols);
            assert!(
                r == rows && c == columns && t.iter().all(|&x| x >= 0.0),
                "{t:?}"
            );
            each(&t);
        }
    }

    /// Every table with the margins of [[2, 1, 2], [1, 3, 0], [1, 0, 2]] at its
    /// probability, `Π rᵢ!·Π cⱼ! / (N!·Π cells!)`.
    #[test]
    fn random_tables_have_the_shuffle_law() {
        const N: u64 = 200_000;
        let cells = [2.0, 1.0, 2.0, 1.0, 3.0, 0.0, 1.0, 0.0, 2.0];
        let mut seen = std::collections::BTreeMap::new();
        draws(&cells, 3, N, |t| {
            let key: Vec<u8> = t.iter().map(|&x| x as u8).collect();
            *seen.entry(key).or_insert(0u32) += 1;
        });
        let fact = |x: f64| (1..=x as u32).map(f64::from).product::<f64>();
        let (rows, columns, grand) = margins(&cells, 3);
        let base = rows
            .iter()
            .chain(&columns)
            .map(|&x| fact(x))
            .product::<f64>()
            / fact(grand);
        let (mut total, mut chi2) = (0.0, 0.0);
        for (t, &count) in &seen {
            let p = base / t.iter().map(|&x| fact(f64::from(x))).product::<f64>();
            let e = p * N as f64;
            total += p;
            chi2 += (f64::from(count) - e) * (f64::from(count) - e) / e;
        }
        // All of them are seen, and χ² is within 5 sd of its df.
        assert!((total - 1.0).abs() < 1e-12, "{total}");
        let df = seen.len() as f64 - 1.0;
        assert!(
            (chi2 - df).abs() < 5.0 * math::sqrt(2.0 * df),
            "{chi2} on {df}"
        );
    }

    /// Counts in the hundreds of millions: margins kept, and the mean χ² of the
    /// null, `df·N/(N − 1)`.
    #[test]
    fn huge_counts_keep_margins_and_mean() {
        let cells = [3e8, 2e8, 1e8, 4e8, 1e8, 9e8];
        let (rows, columns, grand) = margins(&cells, 3);
        let (mut sum, n) = (0.0, 20_000);
        draws(&cells, 3, n, |t| {
            sum += chi2_cells(t, &rows, &columns, grand).0
        });
        // The χ² of 2 df has sd 2.
        assert!(
            (sum / n as f64 - 2.0).abs() < 5.0 * 2.0 / math::sqrt(n as f64),
            "{sum}"
        );
    }

    #[test]
    fn empty_rows_and_columns_stay_empty() {
        let cells = [0.0, 0.0, 0.0, 3.0, 0.0, 4.0, 2.0, 0.0, 5.0];
        draws(&cells, 3, 200, |t| {
            assert!(t[..3].iter().chain([&t[4], &t[7]]).all(|&x| x == 0.0));
        });
    }
}
