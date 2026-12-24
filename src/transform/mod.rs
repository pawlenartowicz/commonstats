//! Data transformations: ranking, normal scores, power transforms, quantile
//! mapping.

mod normal_scores;
#[cfg(feature = "dist")]
mod pit;
mod power;
mod quantile_normalize;
mod rank;

pub use normal_scores::normal_scores;
#[cfg(feature = "dist")]
pub use pit::quantile_map;
pub use power::{box_cox, yeo_johnson};
pub use quantile_normalize::{Infinities, quantile_normalize};
pub use rank::{Ties, rank};
