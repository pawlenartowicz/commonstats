//! The Kolmogorov–Smirnov null distributions: the two-sample statistic over
//! the pooled sorted values, its exact null by lattice paths and its
//! large-sample form, the Kolmogorov limit, and the one-sample finite-n Smirnov
//! (one-sided) and Kolmogorov (two-sided) distributions.

mod ks_table;
mod one_sample;
mod two_sample;
mod two_sample_limit;

pub use one_sample::KsExact;
pub(super) use one_sample::{kolmogorov_limit_sf, kolmogorov_sf, smirnov_sf};
pub(super) use two_sample::{Pooled2, ks2_merged, ks2_stat, pooled2, smirnov2_sf};
