// SPDX-License-Identifier: Apache-2.0
// Modified by POSplats; see NOTICE.
//! Backward (differentiable) render path.
//!
//! Lives in the same package as the forward path because the
//! `#[backend_extension]`-generated `Dispatch` impl calls the `Autodiff` arm,
//! so `impl SplatOps for Autodiff<..>` must be visible from the crate that
//! defines `SplatOps`.
pub mod burn_glue;
use crate::gpu::kernels::backward as kernels;
mod render_bwd;

pub use burn_glue::{SplatOutputDiff, render_splats, render_splats_with_pass};
