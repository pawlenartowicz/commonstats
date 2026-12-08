//! Centralized special-function surface: all transcendental math the crate needs
//! has one home so accuracy and cross-host behavior have a single choke point.
pub mod elementary;
pub mod incomplete;
pub mod inverse;
pub mod misc;
pub(crate) mod saddle;

pub use elementary::{beta, erf, erfc, gamma, ln_beta, ln_gamma};
pub use incomplete::{beta_reg, gamma_p, gamma_q};
pub use inverse::{erf_inv, erfc_inv, inv_beta_reg};
pub use misc::{digamma, logsumexp};
