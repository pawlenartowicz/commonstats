//! Independence of the rows and columns of a table ([`Table`]).
use super::ext::{Ext, excl_sums, ext_sum, sqrt_ratio};
use super::odds::{cornfield, sample_or, signed_root, yates};
use super::{EXACT_BELOW, chi2_sf, scale_down, term_inexact, total_out_of_range};
use crate::Sidedness;
use crate::dd::{dd_add, dd_div, dd_i128, dd_mul};
use crate::error::StatError;
use crate::htest::ci::check_level;
use crate::htest::fisher::{fisher2, whole_cells};
use crate::htest::perm::{self, Exact, Null};
use crate::htest::result::{
    Ci, EffectKind, EffectSize, Method, TestResult, analytic, effect, no_scheme, two_sided_only,
};
use crate::htest::scale::scale_exp;
use crate::htest::tails::normal_p;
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

/// How [`Table::test`] and [`Table::ci`] are computed.
///
/// For a 2×2 table the method sets both, and they agree: the two-sided p is
/// below 1 − level exactly where the interval leaves out an odds ratio of 1.
/// Coverage below is that of the 95% interval for two independent binomial
/// samples, computed for five pairs of group sizes from 10 and 20 to 33 and 3000,
/// odds ratios from 1 to 10 and rates from 0.0005 to 0.5.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum TableMethod {
    /// [`Self::Exact`] for a table of two rows and two columns, [`Self::ChiSq`]
    /// for a larger one, whatever the counts. Under `Method::Permutation`
    /// [`Self::ChiSq`] at every size.
    #[default]
    Auto,
    /// Fisher's exact test of a 2×2 table, two-sided twice the smaller tail, and
    /// the conditional exact interval: coverage at least the level.
    #[doc(alias("fisher.test", "fisher_exact"))]
    Exact,
    /// Pearson's χ² test without correction, for a table of any size, and for a
    /// 2×2 table Cornfield's interval: coverage near the level on average (at
    /// least 94.1% where each group expects 5 events) and as low as 90.6% where
    /// fewer than about 1 is expected. There a small p can be far too small:
    /// 0.0014 for `[[2, 31], [136, 15532]]`, where the exact one is 0.068. R
    /// `chisq.test` and SciPy `chi2_contingency` apply Yates' correction to a
    /// 2×2 table unless told otherwise.
    #[doc(alias("chisq.test", "chi2_contingency", "Cornfield"))]
    ChiSq,
    /// The χ² test of a 2×2 table with Yates' continuity correction, and
    /// Cornfield's interval with it: coverage at least 96.0%, close to that of
    /// [`Self::Exact`], at a cost that does not grow with the counts. For few
    /// expected events a small p can still be too small: 0.024 for the table
    /// above. A one-sided p above ½ is too small, as in R `prop.test`: the
    /// correction moves z towards 0.
    #[doc(alias = "Yates")]
    ChiSqCorr,
}

/// The hypothesis of a [`Table`] fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum TableH {
    /// Rows and columns are independent; for a 2×2 table `[[a, b], [c, d]]`, the
    /// odds ratio is 1. `TwoSided` is any association. `Greater`, for a 2×2
    /// table only, is an odds ratio above 1.
    Independence {
        /// The method of the test, the interval and the odds ratio.
        method: TableMethod,
    },
}

/// A contingency table of counts, fitted once for the test of independence,
/// the interval of the odds ratio of a 2×2 table, and the effect size.
///
/// ```
/// use commonstats::{EffectKind, Method, Sidedness, Table, TableH, TableMethod};
/// let h = TableH::Independence { method: TableMethod::default() };
/// // 2×2: Fisher's exact test and the odds ratio.
/// let f = Table::fit(&[&[8., 2.], &[1., 5.]]).unwrap();
/// let r = f.test(h, Sidedness::TwoSided, Method::Analytic).unwrap();
/// let ci = f.ci(h, 0.95).unwrap();
/// assert!(r.p_value < 0.05 && ci.lower > 1.0);
/// // Larger: χ² and Cramér's V.
/// let f = Table::fit(&[&[10., 20., 30.], &[6., 9., 17.]]).unwrap();
/// let r = f.test(h, Sidedness::TwoSided, Method::Analytic).unwrap();
/// assert!(r.p_value > 0.05);
/// let v = f.effect_size(h, EffectKind::Default).unwrap();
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

    /// Test of independence by the method `h` names ([`TableMethod`]).
    ///
    /// [`TableMethod::ChiSq`]: the Pearson χ² test, `statistic` = Σ (o − e)²/e with e =
    /// rowᵢ·colⱼ/N (cells with e ≤ 0 skipped), `df` = (r − 1)(c − 1) over the rows and columns
    /// with a non-zero total (empty ones are dropped), `df2` =
    /// `None`, p the upper χ² tail. No Yates correction. `Less` and `Greater`, for a
    /// 2×2 table, are the normal tails of √χ² with the sign of `ad − bc`.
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
    /// [`TableMethod::ChiSqCorr`]: `statistic` = N·max(|ad − bc| − N/2, 0)²/(n1·n2·m1·m2),
    /// n1, n2 the row and m1, m2 the column totals, `df` = 1, p as for `ChiSq`.
    /// Matches R `chisq.test(m)` and, one-sided, `prop.test`
    /// (`tests/fixtures/htest_table2.json`).
    ///
    /// [`TableMethod::Exact`]: with the table `[[a, b], [c, d]]`, `statistic`
    /// = a, `df` = `None`, `df2` = `None`, p from the hypergeometric of a given
    /// both margins, over `max(0, a − d) ..= min(a + b, a + c)`.
    /// `Greater` is the upper tail (odds ratio above 1), `Less` the lower, and
    /// `TwoSided` is twice the smaller of the two, at most 1, so it is below
    /// 1 − level exactly where [`Self::ci`] leaves out an odds ratio of 1. R
    /// `fisher.test` and SciPy sum the outcomes no more likely than a instead:
    /// the same with two equal row or column totals, otherwise it differs and
    /// can disagree with the interval. Each tail is summed from its own masses,
    /// never as 1 minus the other, and each mass is in Loader's saddle-point
    /// form with its exponent as a double-double, ε-relative; a p below the f64
    /// range is 0. Cost: each sum runs from the mode or from a outward (the mass is
    /// log-concave) until its rest is below ε² of it, about 25 support points
    /// per unit of the null's sd, each the last mass times the pmf ratio (an
    /// exact saddle-point mass every 256 points); it does not grow with the
    /// support. A two-sided p takes at most about 0.2 µs per unit of sd
    /// (about 1.5 s at sd 1e7, measured roughly). A null sd above 1e7 is `TooLarge`, as in
    /// `dist::discrete::Hypergeometric`. The one-sided p-values match R
    /// `fisher.test` and `scipy.stats.fisher_exact`
    /// (`tests/fixtures/htest_fisher.json`; every p within
    /// 9.2e-16 relative of mpmath there, down to p = 3.7e-300). No permutation
    /// scheme.
    ///
    /// # Errors
    /// [`StatError::DomainError`] for `Exact` and `ChiSqCorr` with a table that is
    /// not 2×2 or a count that is not a whole number, for `ChiSq` and `ChiSqCorr`
    /// with fewer than 2 rows or 2 columns with a non-zero total, and under
    /// `Permutation` for a count that is not an integer or `n_perm = 0`.
    /// [`StatError::Unsupported`] for `Exact` and `ChiSqCorr` under `Permutation`,
    /// and for `Less` or `Greater` with a table that is not 2×2 or under
    /// `Permutation`.
    /// [`StatError::TooLarge`] for `Exact` and `ChiSqCorr` with a total above 2⁵³,
    /// for `Exact` with a null sd above 1e7, and under `Permutation` for a total
    /// above `u32::MAX`, `n_perm` above `u32::MAX` or more draws than fit in memory.
    ///
    /// ```
    /// use commonstats::{Method, Sidedness, Table, TableH, TableMethod};
    /// let f = Table::fit(&[&[3., 1.], &[1., 3.]]).unwrap();
    /// let h = TableH::Independence { method: TableMethod::Exact };
    /// let r = f.test(h, Sidedness::TwoSided, Method::Analytic).unwrap();
    /// assert!((r.p_value - 34.0 / 70.0).abs() < 1e-15);
    /// ```
    pub fn test(
        &self,
        h: TableH,
        side: Sidedness,
        method: Method,
    ) -> Result<TestResult, StatError> {
        let TableH::Independence { method: by } = h;
        let by = if by == TableMethod::Auto && method != Method::Analytic {
            TableMethod::ChiSq
        } else {
            self.pick(by)?
        };
        if by != TableMethod::ChiSq && method != Method::Analytic {
            return Err(no_scheme());
        }
        if by == TableMethod::Exact {
            let f = fisher2(&self.cells)?;
            return Ok(analytic(self.cells[0], None, None, f.p(side), side));
        }
        self.independence_kept()?;
        let chi2 = if by == TableMethod::ChiSqCorr {
            yates(whole_cells(&self.cells)?)
        } else {
            self.chi2.value()
        };
        let df = ((self.rows_kept - 1) * (self.cols_kept - 1)) as f64;
        if side != Sidedness::TwoSided && self.is_2x2() && method == Method::Analytic {
            let p = normal_p(signed_root(&self.cells, chi2), side);
            return Ok(analytic(chi2, Some(df), None, p, side));
        }
        two_sided_only(side)?;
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

    fn is_2x2(&self) -> bool {
        self.cells.len() == 4
    }

    /// The method `by` stands for, never `Auto`; `DomainError` where it needs a
    /// 2×2 table and this is none.
    fn pick(&self, by: TableMethod) -> Result<TableMethod, StatError> {
        match by {
            TableMethod::Auto if self.is_2x2() => Ok(TableMethod::Exact),
            TableMethod::Auto => Ok(TableMethod::ChiSq),
            TableMethod::Exact | TableMethod::ChiSqCorr if !self.is_2x2() => Err(
                StatError::DomainError("TableMethod::Exact and ChiSqCorr need a 2×2 table"),
            ),
            by => Ok(by),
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

    /// Two-sided confidence interval of the odds ratio ψ of a 2×2 table, by the
    /// method `h` names ([`TableMethod`]). `lower` is 0 where a is the smallest count
    /// the margins allow, `upper` +∞ where it is the largest.
    ///
    /// [`TableMethod::ChiSq`]: Cornfield's interval, the ψ with (a − A)²·S ≤ z², z the
    /// normal 1 − α/2 quantile, A the count that has the odds ratio ψ given the
    /// margins and S the sum of the reciprocals of the four counts at A.
    /// [`TableMethod::ChiSqCorr`] takes |a − A| − ½ instead. Checked against mpmath
    /// (`tests/fixtures/htest_table2.json`); the largest relative error measured is
    /// 1.2e-14, for totals up to 2⁵³ and levels from 1e-300 to 1 − 2⁻⁵³. The cost
    /// does not depend on the counts.
    ///
    /// [`TableMethod::Exact`]: the conditional interval (R `fisher.test`'s
    /// two-sided interval), from Fisher's noncentral
    /// hypergeometric of a: the lower end solves `P(X ≥ a; ψ) = α` and the
    /// upper `P(X ≤ a; ψ) = α`, `α = (1 − level)/2`, each tail summed from its
    /// own terms. Each end is a Newton root in ln ψ with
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
    ///
    /// # Errors
    /// [`StatError::DomainError`] for `Exact` and `ChiSqCorr` with a table that is not
    /// 2×2; [`StatError::Unsupported`] for `ChiSq` with one, which has no single
    /// odds ratio. For a 2×2 table [`StatError::DomainError`] for a count that is
    /// not a whole number and, except for `Exact`, for an empty row or column;
    /// [`StatError::TooLarge`] for a total above 2⁵³ and, for `Exact`, a null sd
    /// above 1e7; [`StatError::ProbabilityOutOfRange`] for a `level` outside
    /// (0, 1); [`StatError::NoConvergence`] for `Exact` if a noncentral sum is not
    /// finite (a guard; no table is known to reach it).
    pub fn ci(&self, h: TableH, level: f64) -> Result<Ci, StatError> {
        let TableH::Independence { method } = h;
        let by = self.pick(method)?;
        if !self.is_2x2() {
            return Err(StatError::Unsupported(
                "only a 2×2 table has a confidence interval",
            ));
        }
        let (lower, upper) = if by == TableMethod::Exact {
            let f = fisher2(&self.cells)?;
            check_level(level)?;
            f.ci(level)?
        } else {
            self.independence_kept()?;
            let cells = whole_cells(&self.cells)?.map(|c| c as f64);
            check_level(level)?;
            let shift = if by == TableMethod::ChiSqCorr {
                0.5
            } else {
                0.0
            };
            cornfield(cells, level, shift)
        };
        Ok(Ci {
            lower,
            upper,
            level,
        })
    }

    /// Effect size, the `Default` [`EffectKind::OddsRatio`] for a 2×2 table and
    /// [`EffectKind::CramersV`] for a larger one.
    ///
    /// [`EffectKind::CramersV`] = √(χ²/(N·min(r − 1, c − 1))), uncorrected (Cramér
    /// 1946) and from the χ² without continuity correction under every method, r
    /// and c counting only rows and columns with a non-zero total; matches
    /// `scipy.stats.contingency.association(table, method='cramer')`.
    ///
    /// [`EffectKind::OddsRatio`]: for `ChiSq` and `ChiSqCorr` the sample `ad/(bc)`. For
    /// `Exact` the conditional maximum-likelihood odds ratio, where the noncentral mean
    /// of a equals a (0 when a is the support minimum, +∞ at the maximum), found as
    /// `ci`'s ends are; matches R `fisher.test`'s estimate and
    /// `scipy.stats.contingency.odds_ratio(kind='conditional')`
    /// (`tests/fixtures/htest_fisher.json`; within 2.3e-15 relative of mpmath
    /// there). Cost: as one end of `ci`, about 0.4 µs per unit of the null's sd
    /// near ψ = 1 (about 4 s at sd 1e7, measured roughly).
    ///
    /// # Errors
    /// [`StatError::Unsupported`] for any other kind, and for `OddsRatio` with a
    /// table that is not 2×2;
    /// [`StatError::DomainError`] for a table `h`'s method rejects in `test`, and
    /// for `CramersV` with fewer than 2 rows or 2 columns with a non-zero total;
    /// [`StatError::TooLarge`] as in `test`; [`StatError::NoConvergence`] as in `ci`.
    pub fn effect_size(&self, h: TableH, kind: EffectKind) -> Result<EffectSize, StatError> {
        let TableH::Independence { method } = h;
        let by = self.pick(method)?;
        let default = if self.is_2x2() {
            EffectKind::OddsRatio
        } else {
            EffectKind::CramersV
        };
        if by == TableMethod::Exact {
            let f = fisher2(&self.cells)?;
            if matches!(kind, EffectKind::Default | EffectKind::OddsRatio) {
                let or = f.mle()?;
                return effect(kind, default, |_| Some(or));
            }
        } else if by == TableMethod::ChiSqCorr {
            whole_cells(&self.cells)?;
        }
        if by != TableMethod::Exact || kind == EffectKind::CramersV {
            self.independence_kept()?;
        }
        effect(kind, default, |e| match e {
            EffectKind::OddsRatio if self.is_2x2() => Some(sample_or(&self.cells)),
            EffectKind::CramersV => {
                let k = ((self.rows_kept - 1).min(self.cols_kept - 1)) as f64;
                Some(sqrt_ratio(self.chi2, self.grand_ext, k))
            }
            _ => None,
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
