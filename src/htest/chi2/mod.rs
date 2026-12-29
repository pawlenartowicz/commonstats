//! Tests of counts: independence in a [`Table`], by χ² or for a 2×2 table by
//! Fisher's exact test, and goodness of fit ([`Counts`]). χ² p-values come from
//! the upper incomplete gamma gamma_q.
use crate::htest::scale::square_inexact;
use crate::math::{pow2, scaled};
use crate::special::gamma_q;
use alloc::vec::Vec;

mod counts;
mod ext;
mod odds;
mod table;

pub use counts::{Counts, CountsH};
pub use table::{Table, TableH, TableMethod};

/// χ² upper-tail p-value: Q(df/2, χ²/2).
fn chi2_sf(chi2: f64, df: f64) -> f64 {
    gamma_q(df / 2.0, chi2 / 2.0)
}

/// A total outside [2^-500, 2^500] (0 is exact and fine).
fn total_out_of_range(t: f64) -> bool {
    t != 0.0 && !(pow2(-500)..=pow2(500)).contains(&t)
}

/// A term `d²/e` whose pieces are not normal floats loses or invents digits.
fn term_inexact(d: f64, e: f64) -> bool {
    !e.is_normal() || square_inexact(d)
}

/// `χ²/n` below which the sum is taken in [`Ext`]. Each expected count is
/// rounded, which moves χ² by up to about `2ε·√(n/χ²)` relative (1.4e-12
/// here), and by about n·ε² absolute once χ² is smaller than that. The ratio
/// does not change when every count is multiplied by the same factor.
const EXACT_BELOW: f64 = 1e-7;

/// `cells` scaled by 2^-k, and whether a nonzero count lost bits doing so.
fn scale_down(cells: &[f64], k: i32) -> (Vec<f64>, bool) {
    let s = scaled(cells, k);
    let lost = cells.iter().zip(&s).any(|(&c, &s)| libm::scalbn(s, k) != c);
    (s, lost)
}
