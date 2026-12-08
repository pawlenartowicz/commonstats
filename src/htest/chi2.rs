//! χ² tests: independence ([`Table`]) and goodness of fit ([`Counts`]).
//! p-values via the upper incomplete gamma gamma_q.
use crate::Sidedness;
use crate::error::StatError;
use crate::htest::result::{
    Ci, EffectKind, EffectSize, Method, TestResult, analytic, effect, no_scheme, upper_only,
};
use crate::math;
use crate::special::gamma_q;
use crate::{htest::perm, resample::draw_permutation};
use alloc::vec::Vec;

/// χ² upper-tail p-value: Q(df/2, χ²/2).
fn chi2_sf(chi2: f64, df: f64) -> f64 {
    gamma_q(df / 2.0, chi2 / 2.0)
}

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
/// `grand`: expected cell e = rowᵢ·colⱼ/grand, cells with e ≤ 0 skipped.
fn chi2_cells(cells: &[f64], row_tot: &[f64], col_tot: &[f64], grand: f64) -> f64 {
    let mut chi2 = 0.0;
    for (row, &ri) in cells.chunks_exact(col_tot.len()).zip(row_tot) {
        for (&o, &cj) in row.iter().zip(col_tot) {
            let e = ri * cj / grand;
            if e > 0.0 {
                let d = o - e;
                chi2 += d * d / e;
            }
        }
    }
    chi2
}

/// The hypothesis of a [`Table`] fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TableH {
    /// Rows and columns are independent (Pearson χ², no Yates correction).
    Independence,
}

/// A contingency table of counts, fitted once for the χ² test of
/// independence and Cramér's V.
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
    rows: usize,
    cols: usize,
    chi2: f64,
    grand: f64,
}

impl Table {
    /// Fit `table`, one slice per row, of non-negative counts.
    ///
    /// # Errors
    /// [`StatError::TooFewObservations`] for fewer than 2 rows;
    /// [`StatError::DomainError`] for a ragged table, fewer than 2 columns, or
    /// a negative or non-finite count.
    pub fn fit(table: &[&[f64]]) -> Result<Table, StatError> {
        let (rows, cols) = table_shape(table)?;
        let cells = table.concat();
        if cells.iter().any(|&c| !(c.is_finite() && c >= 0.0)) {
            return Err(StatError::DomainError(
                "table: counts must be finite and non-negative",
            ));
        }
        let (row_tot, col_tot, grand) = margins(&cells, cols);
        let chi2 = chi2_cells(&cells, &row_tot, &col_tot, grand);
        Ok(Table {
            cells,
            rows,
            cols,
            chi2,
            grand,
        })
    }

    /// Pearson χ² test of independence: `statistic` = Σ (o − e)²/e with e =
    /// rowᵢ·colⱼ/N (cells with e ≤ 0 skipped), `df` = (r − 1)(c − 1), `df2` =
    /// `None`, p the upper χ² tail. No Yates correction.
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
    /// # Errors
    /// [`StatError::DomainError`] for a `side` other than `Greater`; under
    /// `Permutation` also for a count that is negative, not an integer or not
    /// finite, a total above `u32::MAX`, and `n_perm` of 0 or above
    /// `u32::MAX` or with more draws than fit in memory.
    pub fn test(
        &self,
        h: TableH,
        side: Sidedness,
        method: Method,
    ) -> Result<TestResult, StatError> {
        let TableH::Independence = h;
        upper_only(side)?;
        let df = ((self.rows - 1) * (self.cols - 1)) as f64;
        match method {
            Method::Analytic => Ok(analytic(self.chi2, df, None, chi2_sf(self.chi2, df), side)),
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
                perm::result(self.chi2, df, None, side, n_perm, false, stat)
            }
        }
    }

    /// The χ² of draw `d`: unit `u` keeps its row and takes the column of
    /// unit `π_d[u]`. Rebuilt counts are exact integers, so draw 0 gives the
    /// fitted table and the analytic χ² bit for bit. Needs integer counts
    /// with a total ≤ `u32::MAX`.
    pub(super) fn shuffle_stat(&self, seed: u64) -> impl FnMut(u64) -> f64 + '_ {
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
            chi2_cells(&table, &row_tot, &col_tot, grand)
        }
    }

    /// No confidence interval exists for the omnibus test.
    ///
    /// # Errors
    /// Always [`StatError::DomainError`].
    pub fn ci(&self, h: TableH, level: f64) -> Result<Ci, StatError> {
        let _ = (h, level);
        Err(StatError::DomainError(
            "the omnibus test has no confidence interval",
        ))
    }

    /// Effect size: [`EffectKind::CramersV`] (the `Default`) =
    /// √(χ²/(N·min(r − 1, c − 1))), uncorrected (Cramér 1946).
    ///
    /// Matches `scipy.stats.contingency.association(table, method='cramer')`.
    ///
    /// # Errors
    /// [`StatError::DomainError`] for any other kind.
    pub fn effect_size(&self, h: TableH, kind: EffectKind) -> Result<EffectSize, StatError> {
        let TableH::Independence = h;
        let k = ((self.rows - 1).min(self.cols - 1)) as f64;
        effect(kind, EffectKind::CramersV, |e| {
            (e == EffectKind::CramersV).then(|| math::sqrt(self.chi2 / (self.grand * k)))
        })
    }
}

/// The hypothesis of a [`Counts`] fit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CountsH<'a> {
    /// The observed counts follow `expected` (Pearson χ² goodness of fit).
    Gof {
        /// Expected count or proportion of each category, the same length as
        /// the observed counts, rescaled to the observed total (as R's
        /// `p = exp/sum(exp)`); each must be > 0 (a non-positive one gives a
        /// NaN χ²).
        expected: &'a [f64],
    },
}

/// Observed category counts, fitted once for the χ² goodness-of-fit test and
/// Cohen's w.
///
/// ```
/// use commonstats::{Counts, CountsH, EffectKind, Method, Sidedness};
/// let f = Counts::fit(&[16., 18., 16., 14., 12., 12.]).unwrap();
/// let h = CountsH::Gof { expected: &[16., 16., 16., 16., 12., 12.] };
/// let r = f.test(h, Sidedness::Greater, Method::Analytic).unwrap();
/// assert!(r.p_value > 0.05);
/// let w = f.effect_size(h, EffectKind::Default).unwrap();
/// assert_eq!(w.kind, EffectKind::CohenW);
/// ```
#[derive(Debug, Clone)]
pub struct Counts {
    observed: Vec<f64>,
}

impl Counts {
    /// Fit the `observed` category counts.
    ///
    /// # Errors
    /// [`StatError::EmptyInput`] for no categories.
    pub fn fit(observed: &[f64]) -> Result<Counts, StatError> {
        if observed.is_empty() {
            return Err(StatError::EmptyInput);
        }
        Ok(Counts {
            observed: observed.to_vec(),
        })
    }

    /// Pearson χ² = Σ (o − e)²/e of the observed against `expected` rescaled
    /// to the observed total, `e = expected · Σo / Σexpected`.
    fn chi2(&self, expected: &[f64]) -> Result<f64, StatError> {
        if self.observed.len() != expected.len() {
            return Err(StatError::MismatchedLengths {
                a: self.observed.len(),
                b: expected.len(),
            });
        }
        let scale = self.observed.iter().sum::<f64>() / expected.iter().sum::<f64>();
        Ok(self
            .observed
            .iter()
            .zip(expected)
            .map(|(&o, &e)| {
                if e <= 0.0 {
                    return f64::NAN;
                }
                let e = e * scale;
                (o - e) * (o - e) / e
            })
            .sum())
    }

    /// Pearson χ² goodness-of-fit test: `statistic` = Σ (o − e)²/e, `df` =
    /// k − 1, `df2` = `None`, p the upper χ² tail.
    ///
    /// Matches R `chisq.test(obs, p = exp/sum(exp))`, and
    /// `scipy.stats.chisquare` when `expected` sums to the observed total
    /// (`tests/fixtures/chi2.json`).
    ///
    /// # Errors
    /// [`StatError::MismatchedLengths`] when `expected` and the observed
    /// counts differ in length; [`StatError::DomainError`] for a `side` other
    /// than `Greater` and for `Method::Permutation`: a
    /// goodness-of-fit test has nothing to shuffle.
    pub fn test(
        &self,
        h: CountsH<'_>,
        side: Sidedness,
        method: Method,
    ) -> Result<TestResult, StatError> {
        if method != Method::Analytic {
            return Err(no_scheme());
        }
        let CountsH::Gof { expected } = h;
        let chi2 = self.chi2(expected)?;
        upper_only(side)?;
        let df = (self.observed.len() - 1) as f64;
        Ok(analytic(chi2, df, None, chi2_sf(chi2, df), side))
    }

    /// No confidence interval exists for the goodness-of-fit test.
    ///
    /// # Errors
    /// Always [`StatError::DomainError`].
    pub fn ci(&self, h: CountsH<'_>, level: f64) -> Result<Ci, StatError> {
        let _ = (h, level);
        Err(StatError::DomainError(
            "the goodness-of-fit test has no confidence interval",
        ))
    }

    /// Effect size: [`EffectKind::CohenW`] (the `Default`) = √(χ²/N), N the
    /// sum of the observed counts.
    ///
    /// Matches R `effectsize::cohens_w(obs, p = exp/sum(exp))`
    /// (`tests/fixtures/htest_effects.json`).
    ///
    /// # Errors
    /// [`StatError::MismatchedLengths`] as [`Counts::test`];
    /// [`StatError::DomainError`] for any other kind.
    pub fn effect_size(&self, h: CountsH<'_>, kind: EffectKind) -> Result<EffectSize, StatError> {
        let CountsH::Gof { expected } = h;
        let chi2 = self.chi2(expected)?;
        let n: f64 = self.observed.iter().sum();
        effect(kind, EffectKind::CohenW, |k| {
            (k == EffectKind::CohenW).then(|| math::sqrt(chi2 / n))
        })
    }
}
