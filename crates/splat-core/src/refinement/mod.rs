mod apply;
pub(crate) mod fused_stats;
pub(crate) mod merge;
mod constraints;
pub(crate) mod importance;
mod min_scale;
pub(crate) mod morton;
pub(crate) mod neighbors;
pub(crate) mod near;
pub(crate) mod seed_guard;
mod policy;
pub(crate) mod settle;
pub mod statistics;
mod surface;
pub(crate) mod weak_views;
use serde::Serialize;
#[derive(Debug, Serialize)]
pub struct RefineStats {
    pub num_added: u32,
    pub num_split_high_grad: u32,
    pub num_pruned: u32,
    pub num_pruned_non_finite: u32,
    pub num_pruned_weak_views: u32,
    pub num_pruned_low_weight: u32,
    pub num_pruned_hidden: u32,
    pub num_buried: u32,
    pub num_pruned_near: u32,
    pub num_capped: u32,
    pub num_shrunk_bloat: u32,
    pub num_merged: u32,
    pub total_splats: u32,
    /// Splats before this refinement, and the split budget it had (saturation input).
    pub before: u32,
    pub split_budget: u32,
}
