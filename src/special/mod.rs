//! Special functions: gamma, beta, error functions, their incomplete and inverse
//! forms, digamma, log-sum-exp, and the log-odds `logit` with its inverse
//! `logistic`.
//!
//! <!-- accuracy:begin -->
//! ## Accuracy
//!
//! Worst relative error against the reference values (217247 rows). A cell shows the worst error in the bulk, then the worst over every row; "none" means no row of that function is in the bulk, and a dash means the function has no rows. The bulk is the regimes bulk, mean and mode, and quantile levels 0.01 to 0.99, with every shape parameter between 1e-3 and 1e6. `(n fail)` counts rows that miss the pass rule: relative error at most 1e-14, or at most 1e-12 with r at most 10, where r is the error in units of 2⁻⁵² times the condition scale of the row. A log-valued row whose exp(T) is a normal f64 with |T| above 1 must also have an absolute error at most 1e-12, with r at most 10 when it exceeds 1e-14.
//!
//! | Function | bulk / all |
//! |---|---|
//! | `ln_gamma` | 4.3e-16 / 5.8e-15 |
//! | `ln_beta` | 1.8e-14 / 1.8e-14 |
//! | `gamma` | 6.9e-16 / 7.2e-16 |
//! | `digamma` | 1.0e-14 / 2.6e-14 |
//! | `erf` | 1.4e-16 / 1.4e-16 |
//! | `erfc` | 2.9e-16 / 2.9e-16 |
//! | `erf_inv` | 6.3e-16 / 6.3e-16 |
//! | `erfc_inv` | 6.4e-16 / 8.0e-16 |
//! | `inv_beta_reg` | 3.2e-13 / 6.7e-13 |
//! <!-- accuracy:end -->
pub mod elementary;
pub mod incomplete;
pub mod inverse;
mod ln_factorial_table;
pub(crate) mod masses;
pub mod misc;
pub(crate) mod saddle;
pub(crate) mod student;

pub use elementary::{beta, erf, erfc, gamma, ln_beta, ln_gamma};
pub use incomplete::{beta_reg, gamma_p, gamma_q};
pub use inverse::{erf_inv, erfc_inv, inv_beta_reg};
pub use misc::{digamma, logistic, logit, logsumexp};
