//! Hypothesis tests (named `htest` to avoid Cargo's `tests/` integration dir).
//!
//! Each test is a fit type: fit the data once, then ask the fit for the
//! `test`, `ci` or `effect_size` of a hypothesis. Test statistics come off the
//! accumulators; p-values come straight from the `special` functions (no
//! `dist` feature needed).
mod anova;
mod chi2;
pub(crate) mod ci;
mod cor;
mod effect;
mod ols;
mod padjust;
mod perm;
mod proportion;
mod result;
mod ttest;

pub use crate::Sidedness;
pub use anova::{Groups, GroupsH};
pub use chi2::{Counts, CountsH, Table, TableH};
pub use cor::{Bivariate, BivariateH, CorMethod};
pub use ols::{Ols, OlsH};
pub use padjust::p_adjust_bh;
pub use proportion::{Proportion, ProportionH};
pub use result::{Ci, EffectKind, EffectSize, Group, Method, PermInfo, TestResult};
pub use ttest::{OneSample, OneSampleH, TwoSample, TwoSampleH, VarAssumption};
