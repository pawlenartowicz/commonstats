//! Inverse special functions for closed-form critical values.
//!
//! `norm_ppf` is Wichura's AS 241 (`PPND16`): M. J. Wichura, "Algorithm AS 241:
//! The percentage points of the normal distribution", Applied Statistics 37(3),
//! 477–484, 1988. Three minimax rational functions, about 1e-16 relative, no
//! refinement step.
mod beta;
mod normal;
mod solve;

pub use beta::inv_beta_reg;
pub use normal::{erf_inv, erfc_inv};

pub(crate) use beta::inv_beta_reg_upper;
pub(crate) use normal::norm_quantile;
pub(crate) use solve::bracketed_newton;
#[cfg(feature = "dist")]
pub(crate) use {
    beta::{as109_seed, beta_root, inv_beta_reg_with},
    solve::{cut_ln_mass, polish_root},
};
