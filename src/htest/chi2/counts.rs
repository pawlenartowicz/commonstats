//! Goodness of fit of counts ([`Counts`]).
use super::ext::{Ext, excl_sums, ext_sum, sqrt_ratio};
use super::{EXACT_BELOW, chi2_sf, scale_down, term_inexact, total_out_of_range};
use crate::Sidedness;
use crate::error::StatError;
use crate::htest::result::{
    EffectKind, EffectSize, Method, TestResult, analytic, effect, no_scheme, two_sided_only,
};
use crate::htest::scale::scale_exp;
use alloc::vec::Vec;

/// Σ (o − e)²/e with e = expected · Σo / Σexpected, Σo, and whether a total or
/// a term left the normal float range.
fn gof_terms(observed: &[f64], expected: &[f64]) -> (f64, f64, bool) {
    let n: f64 = observed.iter().sum();
    let total: f64 = expected.iter().sum();
    let scale = n / total;
    let mut inexact = total_out_of_range(n) || total_out_of_range(total);
    let mut chi2 = 0.0;
    for (&o, &e) in observed.iter().zip(expected) {
        if e == 0.0 {
            chi2 += if o > 0.0 { f64::INFINITY } else { 0.0 };
            continue;
        }
        let e = e * scale;
        let d = o - e;
        inexact |= term_inexact(d, e);
        chi2 += d * d / e;
    }
    (chi2, n, inexact)
}

/// A goodness-of-fit χ², the observed total and the categories kept.
struct Chi2Gof {
    chi2: Ext,
    n: Ext,
    kept: usize,
}

/// Pearson χ² and the observed total of `observed` against `expected`, in
/// extended range. With o and E a category's counts and Eo, Oo the totals of
/// the other categories, o·ΣE − E·Σo = o·Eo − E·Oo, so a term
/// (oΣE − EΣo)²/(ΣE·E·Σo) has no cancellation between large sums. Needs no
/// category with expected 0 and observed > 0.
fn gof_ext(observed: &[f64], expected: &[f64]) -> (Ext, Ext) {
    let o: Vec<Ext> = observed.iter().map(|&x| Ext::new((x, 0.0), 0)).collect();
    let e: Vec<Ext> = expected.iter().map(|&x| Ext::new((x, 0.0), 0)).collect();
    let (n, total) = (ext_sum(&o), ext_sum(&e));
    let (eo, oo) = (excl_sums(&e), excl_sums(&o));
    let mut chi2 = Ext::ZERO;
    for (t, &et) in e.iter().enumerate() {
        if et.m == 0.0 {
            continue;
        }
        let d = o[t].mul(eo[t]).add(et.mul(oo[t]).neg());
        chi2 = chi2.add(d.mul(d).div(total.mul(et).mul(n)));
    }
    (chi2, n)
}

/// The hypothesis of a [`Counts`] fit.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum CountsH<'a> {
    /// The observed counts follow `expected` (Pearson χ² goodness of fit).
    #[doc(alias("chisq.test", "chisquare"))]
    Gof {
        /// Expected count or proportion of each category, the same length as
        /// the observed counts, rescaled to the observed total (as R's
        /// `p = exp/sum(exp)`). A category with expected 0 and observed 0 is
        /// dropped; with observed > 0 it gives χ² = +∞.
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
/// let r = f.test(h, Sidedness::TwoSided, Method::Analytic).unwrap();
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
    /// [`StatError::EmptyInput`] for no categories;
    /// [`StatError::DomainError`] for a negative or non-finite count.
    pub fn fit(observed: &[f64]) -> Result<Counts, StatError> {
        if observed.is_empty() {
            return Err(StatError::EmptyInput);
        }
        if observed.iter().any(|&c| !(c.is_finite() && c >= 0.0)) {
            return Err(StatError::DomainError(
                "counts must be finite and non-negative",
            ));
        }
        Ok(Counts {
            observed: observed.to_vec(),
        })
    }

    /// Pearson χ² = Σ (o − e)²/e of the observed against `expected` rescaled
    /// to the observed total, `e = expected · Σo / Σexpected`, and the number
    /// of categories kept (those with observed and expected both 0 are dropped).
    fn chi2(&self, expected: &[f64]) -> Result<Chi2Gof, StatError> {
        crate::linalg::check_len(self.observed.len(), 1, expected.len())?;
        if expected.iter().any(|&e| !(e.is_finite() && e >= 0.0)) {
            return Err(StatError::DomainError(
                "expected: counts must be finite and non-negative",
            ));
        }
        let kept = self
            .observed
            .iter()
            .zip(expected)
            .filter(|&(&o, &e)| o > 0.0 || e > 0.0)
            .count();
        // All-zero observed makes every scaled expected 0, so every category is 0/0.
        if kept < 2 || self.observed.iter().all(|&o| o == 0.0) {
            return Err(StatError::DomainError(
                "goodness of fit needs at least 2 categories with observed or expected > 0",
            ));
        }
        let (chi2, n, inexact) = gof_terms(&self.observed, expected);
        if !(inexact || chi2 < EXACT_BELOW * n || !chi2.is_finite()) {
            return Ok(Chi2Gof {
                chi2: Ext::plain(chi2, 0),
                n: Ext::plain(n, 0),
                kept,
            });
        }
        // χ²(c·O, E) = c·χ²(O, E): scale observed by 2^-k, expected by its own
        // 2^-j (it is rescaled to the observed total anyway).
        let ko = scale_exp(&[&self.observed]);
        let ke = scale_exp(&[expected]);
        let (o, lost_o) = scale_down(&self.observed, ko);
        let (e, lost_e) = scale_down(expected, ke);
        let (chi2, n, inexact) = gof_terms(&o, &e);
        let zero_expected = self
            .observed
            .iter()
            .zip(expected)
            .any(|(&o, &e)| e == 0.0 && o > 0.0);
        let (chi2, n) = if zero_expected
            || !(lost_o || lost_e || inexact || chi2 < EXACT_BELOW * n || !chi2.is_finite())
        {
            (Ext::plain(chi2, ko), Ext::plain(n, ko))
        } else {
            gof_ext(&self.observed, expected)
        };
        Ok(Chi2Gof { chi2, n, kept })
    }

    /// Pearson χ² goodness-of-fit test: `statistic` = Σ (o − e)²/e, `df` =
    /// k − 1, `df2` = `None`, p the upper χ² tail. `TwoSided` is the only side: any
    /// departure from `expected`. A category with observed 0
    /// and expected 0 is dropped: it adds 0 to the statistic and k counts only
    /// the other categories.
    ///
    /// A category with expected 0 and observed > 0 gives `statistic` = +∞ and
    /// p = 0, as R and SciPy do.
    ///
    /// Huge and tiny counts work as for [`Table::test`](crate::htest::Table::test).
    ///
    /// Matches R `chisq.test(obs, p = exp/sum(exp))`, and
    /// `scipy.stats.chisquare` when `expected` sums to the observed total
    /// (`tests/fixtures/chi2.json`).
    ///
    /// # Errors
    /// [`StatError::MismatchedLengths`] when `expected` and the observed
    /// counts differ in length; [`StatError::DomainError`] for a negative or
    /// non-finite `expected` entry, for fewer than 2 categories left after the
    /// drop or all-zero observed counts; [`StatError::Unsupported`] for a
    /// `side` other than `TwoSided` and for `Method::Permutation`: a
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
        let g = self.chi2(expected)?;
        two_sided_only(side)?;
        let df = (g.kept - 1) as f64;
        let chi2 = g.chi2.value();
        Ok(analytic(chi2, Some(df), None, chi2_sf(chi2, df), side))
    }

    /// Effect size: [`EffectKind::CohenW`] (the `Default`) = √(χ²/N), N the
    /// sum of the observed counts.
    ///
    /// Matches R `effectsize::cohens_w(obs, p = exp/sum(exp))`
    /// (`tests/fixtures/htest_effects.json`).
    ///
    /// # Errors
    /// [`StatError::MismatchedLengths`] and [`StatError::DomainError`] for
    /// `expected` and the category counts, as [`Counts::test`];
    /// [`StatError::Unsupported`] for any other kind.
    pub fn effect_size(&self, h: CountsH<'_>, kind: EffectKind) -> Result<EffectSize, StatError> {
        let CountsH::Gof { expected } = h;
        let g = self.chi2(expected)?;
        effect(kind, EffectKind::CohenW, |k| {
            (k == EffectKind::CohenW).then(|| sqrt_ratio(g.chi2, g.n, 1.0))
        })
    }
}
