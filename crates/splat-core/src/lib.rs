//! Cross-platform WebGPU & native 3D Gaussian Splatting training core.
#![recursion_limit = "256"]

pub mod config;
pub mod dataset;
pub mod gpu;
pub mod model;
pub mod objective;
pub mod optimization;
mod refinement;
pub mod rendering;
pub mod storage;
pub(crate) mod telemetry;
pub mod trainer;
pub mod training;

pub use gpu::capabilities::smoke;
pub use gpu::context::{AdapterSummary, Context, initialize, reclaim_gpu_memory_at};
pub use trainer::WebTrainerCore;
pub use training::{Options as TrainConfig, StepReport as StepStats};
