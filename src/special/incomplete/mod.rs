//! Regularized incomplete gamma/beta. `gamma_p`/`gamma_q` follow DiDonato &
//! Morris, "Computation of the incomplete gamma function ratios and their
//! inverse", ACM TOMS 12(4), 1986 (Algorithm 654): the NR §6.2 series and
//! continued fraction with its prefactor (`rcomp`), its small-shape series
//! (`grat1`) for a < 1, and Temme's uniform expansion near x = a for large a;
//! at an integer or half-integer a ≤ 30 they are finite sums (`gamma_half`), and
//! so is `ln_gamma_q` at a ≤ 120 with a ≤ x ≤ 700.
//! `beta_reg` follows DiDonato & Morris, "Significant digit computation of the
//! incomplete beta function ratios", ACM TOMS 18(3), 1992 (Algorithm 708): its
//! prefactor (`brcomp`), continued fraction (`bfrac`), large-parameter
//! expansion (`basym`), and for a shape ≤ 1 its power series (`bpser`),
//! recurrence (`bup`) and asymptotic expansion (`bgrat`). All log-gamma
//! routes through the crate's `ln_gamma`/`ln_beta` and their Stirling corrections. Every kernel returns its
//! tail as `m·e^{e}`, so the `ln_*` functions keep the log of a tail that
//! underflows.
//!
//! <!-- accuracy:begin -->
//! ## Accuracy
//!
//! Worst relative error against the reference values (138587 rows). A cell shows the worst error in the bulk, then the worst over every row; "none" means no row of that function is in the bulk, and a dash means the function has no rows. The bulk is the regimes bulk, mean and mode, and quantile levels 0.01 to 0.99, with every shape parameter between 1e-3 and 1e6. `(n fail)` counts rows that miss the pass rule: relative error at most 1e-14, or at most 1e-12 with r at most 10, where r is the error in units of 2⁻⁵² times the condition scale of the row. A log-valued row whose exp(T) is a normal f64 with |T| above 1 must also have an absolute error at most 1e-12, with r at most 10 when it exceeds 1e-14.
//!
//! | Function | bulk / all |
//! |---|---|
//! | `gamma_p` | 3.0e-15 / 3.7e-15 |
//! | `gamma_q` | 3.1e-15 / 4.5e-15 |
//! | `ln_gamma_p` | 3.4e-15 / 8.8e-15 |
//! | `ln_gamma_q` | 3.2e-15 / 4.1e-15 |
//! | `beta_reg` | 3.5e-14 / 5.5e-14 |
//! | `ln_beta_reg` | 2.9e-14 / 9.5e-14 |
//! <!-- accuracy:end -->
mod beta;
mod beta_expansions;
mod beta_prefactor;
mod beta_subnormal;
mod gamma;
mod parts;

pub use beta::{beta_reg, ln_beta_reg};
pub use gamma::{gamma_p, gamma_q, ln_gamma_p, ln_gamma_q};

pub(crate) use beta::{beta_mass_and_slope, beta_reg_parts, beta_step};
pub(crate) use beta_expansions::{f_sf_sum, int_shape};
pub(crate) use beta_prefactor::{BetaConst, NO_CONST, beta_const};
pub(crate) use parts::{EXP_M700, pq_from_parts, value_of_dd, value_of_parts};
#[cfg(feature = "dist")]
pub(crate) use {
    beta::{
        beta_reg_parts_at, beta_reg_parts_dd, beta_reg_parts_with, ln_beta_reg_with,
        stored_beta_const,
    },
    beta_prefactor::{
        brcomp, brcomp_saddle, const_or_new, inv_x_beta, ln_a_beta, ln_beta_const,
        ln_beta_reg_small_z, shapes_take_dd,
    },
    gamma::{
        GAMMA_SMALL_DD_FROM, gamma_dev, gamma_prefactor, gamma_tail_slope, poisson_tail_parts,
        rgamma_small,
    },
    parts::ln_from_parts,
};

/// Asserts that `got` is within `rel` of `want`, relative.
#[cfg(test)]
fn check(label: &str, got: f64, want: f64, rel: f64) {
    assert!(
        ((got - want) / want).abs() < rel,
        "{label} = {got:e}, want {want:e}"
    );
}
