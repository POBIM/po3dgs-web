//! Cross-platform WebGPU & native 3D Gaussian Splatting training core.
#![recursion_limit = "256"]

pub mod dataset;
pub mod gpu;
pub mod model;
pub mod objective;
pub mod optimization;
pub mod rendering;
pub mod storage;
pub(crate) mod telemetry;
pub mod trainer;

pub use gpu::capabilities::smoke;
pub use gpu::context::{AdapterSummary, Context, initialize};
pub use trainer::{StepStats, TrainConfig, WebTrainerCore};
