//! Kernel density estimation and auto-binned histograms.
//!
//! Two independent entry points:
//! - [`Kde::fit`] — direct-sum KDE with Gaussian or Epanechnikov kernel.
//! - [`histogram`] — bin-rule front-end over [`crate::accum::Histogram`].

mod bins;
mod kde;

pub use bins::{Bins, Norm, Rule, histogram};
pub use kde::{Bandwidth, Kde, Kernel};
