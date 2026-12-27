//! The desktop trainer (`posplats` policy v8), driven one step at a time.
pub mod plan;
pub mod session;
pub mod state;
pub mod step;
pub use holdout::score_views;
pub use plan::{Plan, TrainSettings};
pub use session::{CloudStats, Options, Phase, Session, StepReport};
pub use state::Trainer;
pub mod growth;
pub mod saturation;
mod cloud_stats;
pub(crate) mod exposure;
mod exposure_gpu;
mod exposure_init;
pub(crate) mod grid_balance;
mod grid_gpu;
pub(crate) mod holdout;
pub(crate) mod patch;
mod photos;
pub(crate) mod pose;
pub(crate) mod sampler;
pub(crate) mod schedule;
#[cfg(test)]
mod speculative_tests;
