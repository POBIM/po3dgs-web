// SPDX-License-Identifier: Apache-2.0
// Modified by POSplats; see NOTICE.

use burn::backend::Backend;
use burn::backend::tensor::{FloatTensor, IntTensor};
use camera::Camera;
use glam::Vec3;

use crate::model::splats::SplatRenderMode;
pub use crate::model::splats::{Splats, TextureMode, render_splats};
pub use crate::rendering::render_aux::{RenderAux, RenderAuxInner, RenderOutput};

pub mod backward;
pub mod burn_glue;
#[doc(hidden)]
pub mod dim_check;
pub mod depth_key;
mod fusion;
#[doc(hidden)]
pub use crate::gpu::kernels::render as kernels;
pub mod projection;
pub mod render_aux;
pub mod shaders;
pub mod speculative;

pub mod sh;

#[cfg(test)]
mod eval3d_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod ut_tests;

pub use crate::dataset::camera;
pub use crate::model::bounds as bounding_box;
pub use crate::model::splats as gaussian_splats;
pub mod forward;
#[doc(hidden)]
pub mod get_tile_offset;
pub mod validation;

macro_rules! backend_kind {
    ($($t:tt)*) => { ::burn::backend::DispatchTensorKind::Cube($($t)*) };
}
pub(crate) use backend_kind;

/// Trait for the gaussian splatting rendering pipeline.
///
/// A single call performs: cull → readback → rasterize.
///
/// `#[backend_extension(Wgpu)]` generates `impl SplatOps for Dispatch`, which
/// unwraps the type-erased `Tensor<D>` dispatch primitives to the concrete
/// Wgpu backend, calls the hand-written `impl SplatOps for Wgpu`, and re-wraps
/// the `RenderOutput` via its `ExtensionType` derive. Only the non-autodiff
/// arm is generated: the differentiable path is a hand-rolled `Backward` in
/// `rendering::backward` and never dispatches `render` through `Autodiff`.
#[burn::backend::backend_extension(Cube, Autodiff)]
pub trait SplatOps: Backend {
    /// Render gaussian splats to an image.
    ///
    /// Full forward pipeline: cull, depth sort, readback, project, rasterize.
    ///
    /// `refine_weight` is a zero-filled accumulator that catches the per-splat
    /// refinement weight gradient. Only the `Autodiff` impl reads it; the
    /// concrete backends ignore it.
    /// `pass` picks forward-only vs. forward+backward-bookkeeping, and (only
    /// for tests) toggles the C^1 smoothstep around the alpha cutoff.
    #[allow(clippy::too_many_arguments)]
    fn render(
        camera: &Camera,
        img_size: glam::UVec2,
        transforms: FloatTensor<Self>,
        sh_coeffs: FloatTensor<Self>,
        raw_opacities: FloatTensor<Self>,
        min_scale: FloatTensor<Self>,
        has_min_scale: bool,
        active_tiles: IntTensor<Self>,
        tile_mask: bool,
        refine_weight: FloatTensor<Self>,
        render_mode: SplatRenderMode,
        background: Vec3,
        pass: gaussian_splats::RasterPass,
        track_entropy: bool,
    ) -> impl Future<Output = RenderOutput<Self>>;
}

#[derive(
    Default, Clone, Copy, Eq, PartialEq, Debug, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "kebab-case")]
pub enum AlphaMode {
    #[default]
    Masked,
    Transparent,
}
