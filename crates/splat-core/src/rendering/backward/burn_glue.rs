// SPDX-License-Identifier: Apache-2.0
// Modified by POSplats; see NOTICE.
#![allow(clippy::match_wildcard_for_single_variants)]

use crate::rendering::{
    SplatOps,
    camera::Camera,
    gaussian_splats::{SplatRenderMode, Splats},
    sh::sh_coeffs_for_degree,
    shaders::helpers::ProjectUniforms,
};
use burn::backend::autodiff::checkpoint::strategy::CheckpointStrategy;
use burn::backend::{Autodiff, ExtensionType, fusion::custom::TensorSpec};
use burn::{
    backend::{
        AutodiffBackend, Backend,
        autodiff::{
            checkpoint::{base::Checkpointer, strategy::NoCheckpointing},
            grads::Gradients,
            ops::{Backward, Ops, OpsKind},
        },
        tensor::{FloatTensor, IntTensor},
    },
    tensor::{DType, Shape, Tensor},
};
use glam::Vec3;

/// Final gradients w.r.t. splat inputs from the project backward pass.
#[derive(Debug, Clone, ExtensionType)]
#[extension_type(fusion)]
pub(crate) struct SplatGrads<B: Backend> {
    pub v_transforms: FloatTensor<B>,
    pub v_coeffs: FloatTensor<B>,
    pub v_raw_opac: FloatTensor<B>,
    pub v_refine_weight: FloatTensor<B>,
    pub v_pose: FloatTensor<B>,
}

/// Concrete backward kernels behind [`SplatOps::render`]. Deliberately not
/// `: SplatOps`: fewer backends have backward kernels than can render, and
/// these run on concrete tensors from the inner backend's `Backward` impl.
/// Wrapped so the allow reaches the generated Fusion impl, which binds every
/// ordinary argument whether its metadata expression reads it or not.
mod bwd_ops {
    #![allow(unused_variables)]
    use super::{ProjectUniforms, SplatGrads, SplatRenderMode, project_bwd_metadata};
    use burn::backend::{
        Backend,
        tensor::{FloatTensor, IntTensor},
    };
    use burn::tensor::Shape;
    use glam::Vec3;

    #[burn::backend::backend_extension(Fusion)]
    pub(crate) trait SplatBwdOps: Backend {
        /// Returns sparse `v_combined` `[num_visible, 10]` indexed by
        /// `compact_gid`: eight projected-splat gradients, then the raw opacity
        /// gradient and the refinement weight. With `error_growth` the weight
        /// is the blend weight times `error_map` (`[H, W]`) instead of the
        /// screen-space gradient norm; otherwise `error_map` is not read.
        #[allow(clippy::too_many_arguments)]
        #[fusion(dtype = v_output, shape = Shape::new([projected_splats[0], projected_splats[1] + 1]))]
        fn rasterize_bwd(
            out_img: FloatTensor<Self>,
            projected_splats: FloatTensor<Self>,
            compact_gid_from_isect: IntTensor<Self>,
            tile_offsets: IntTensor<Self>,
            background: Vec3,
            img_size: glam::UVec2,
            v_output: FloatTensor<Self>,
            error_map: FloatTensor<Self>,
            ray_entropy: FloatTensor<Self>,
            entropy_weights: FloatTensor<Self>,
            smooth_cutoff: bool,
            error_growth: bool,
            entropy_reg: bool,
            sub_stride: u32,
            sub_phase: u32,
            project_uniforms: ProjectUniforms,
        ) -> FloatTensor<Self>;

        /// Writes a zero row, then one row per visible splat in `compact_gid`
        /// order; the caller gathers those per global splat through
        /// `compact_from_global`. `sh_coeffs` is the forward's input, so the
        /// kernel can backprop `v_color` through the SH basis to the mean.
        /// With `color_grads` the coefficient rows are `v_color` alone
        /// (`[rows, 1, 3]`), for an optimizer that rebuilds them.
        #[allow(clippy::too_many_arguments)]
        #[fusion(meta = project_bwd_metadata)]
        fn project_bwd(
            transforms: FloatTensor<Self>,
            sh_coeffs: FloatTensor<Self>,
            raw_opac: FloatTensor<Self>,
            min_scale: FloatTensor<Self>,
            has_min_scale: bool,
            global_from_compact_gid: IntTensor<Self>,
            project_uniforms: ProjectUniforms,
            render_mode: SplatRenderMode,
            v_combined: FloatTensor<Self>,
            color_grads: bool,
            track_pose: bool,
        ) -> SplatGrads<Self>;
    }
}
pub(crate) use bwd_ops::SplatBwdOps;

/// Output shapes, which Fusion needs before the kernel runs. The visible count
/// and SH degree are already host values, so none of this waits on a readback.
fn project_bwd_metadata(
    _transforms: &TensorSpec,
    _sh_coeffs: &TensorSpec,
    _raw_opac: &TensorSpec,
    _min_scale: &TensorSpec,
    _has_min_scale: &bool,
    _global_from_compact_gid: &TensorSpec,
    project_uniforms: &ProjectUniforms,
    _render_mode: &SplatRenderMode,
    _v_combined: &TensorSpec,
    color_grads: &bool,
    track_pose: &bool,
) -> SplatGradsMetadata {
    let rows = project_uniforms.num_visible as usize + 1;
    let coeffs = if *color_grads { 1 } else { sh_coeffs_for_degree(project_uniforms.sh_degree) as usize };
    let pose_blocks = if *track_pose {
        rows.div_ceil(crate::gpu::kernels::backward::project_backwards::WG_SIZE as usize).max(1)
    } else {
        1
    };
    let f32_spec = |shape: Shape| TensorSpec::new(shape, DType::F32);
    SplatGradsMetadata {
        v_transforms: f32_spec(Shape::new([rows, 10])),
        v_coeffs: f32_spec(Shape::new([rows, coeffs, 3])),
        v_raw_opac: f32_spec(Shape::new([rows])),
        v_refine_weight: f32_spec(Shape::new([rows])),
        v_pose: f32_spec(Shape::new([pose_blocks, 6])),
    }
}

/// State saved during forward pass for backward computation.
#[derive(Debug, Clone)]
struct GaussianBackwardState<B: Backend> {
    transforms: FloatTensor<B>,
    sh_coeffs: FloatTensor<B>,
    raw_opacity: FloatTensor<B>,
    min_scale: FloatTensor<B>,
    has_min_scale: bool,

    projected_splats: FloatTensor<B>,
    project_uniforms: ProjectUniforms,
    global_from_compact_gid: IntTensor<B>,
    compact_from_global: IntTensor<B>,

    out_img: FloatTensor<B>,
    ray_entropy: FloatTensor<B>,
    track_entropy: bool,
    compact_gid_from_isect: IntTensor<B>,
    tile_offsets: IntTensor<B>,

    render_mode: SplatRenderMode,
    pass: crate::model::splats::RasterPass,
    background: Vec3,
    img_size: glam::UVec2,
}

#[derive(Debug)]
struct RenderBackwards;

thread_local! {
    static COMPACT_PARAM_GRADS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While alive, the render backward on this thread registers the parameter
/// gradients in their compact `[visible + 1, ...]` layout instead of
/// expanding them per splat. Only for callers that consume them through
/// [`SplatOutputDiff::compact_from_global`] (the trainer's fused Adam).
pub(crate) struct CompactParamGrads(bool);

impl CompactParamGrads {
    pub(crate) fn enable(on: bool) -> Self {
        Self(COMPACT_PARAM_GRADS.with(|c| c.replace(on)))
    }
}

impl Drop for CompactParamGrads {
    fn drop(&mut self) {
        COMPACT_PARAM_GRADS.with(|c| c.set(self.0));
    }
}

thread_local! {
    static SH_COLOR_GRADS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While alive (and with [`CompactParamGrads`]), the SH coefficient gradient
/// is registered as the compact `v_color` `[visible + 1, 1, 3]`; the
/// optimizer rebuilds the coefficients' gradient from it and the view
/// direction, which saves 45 floats per visible splat.
pub(crate) struct ShColorGrads(bool);

impl ShColorGrads {
    pub(crate) fn enable(on: bool) -> Self {
        Self(SH_COLOR_GRADS.with(|c| c.replace(on)))
    }
}

impl Drop for ShColorGrads {
    fn drop(&mut self) {
        SH_COLOR_GRADS.with(|c| c.set(self.0));
    }
}

thread_local! {
    static GROWTH_ERROR_MAP: std::cell::RefCell<Option<Box<dyn std::any::Any>>> =
        const { std::cell::RefCell::new(None) };
}

/// While alive, the render backward on this thread scores densification by
/// `map` (an `[H, W]` [`crate::objective::loss::growth_error_map`] of the
/// rendered view) instead of the screen-space gradient. Set it around
/// `loss.backward()`; the backward runs on the calling thread.
pub(crate) struct GrowthErrorMap(Option<Box<dyn std::any::Any>>);

impl GrowthErrorMap {
    pub(crate) fn set(map: Option<Tensor<2>>) -> Self {
        let map = map.map(|m| {
            Box::new(crate::rendering::burn_glue::unwrap_wgpu_float(m.without_autodiff()))
                as Box<dyn std::any::Any>
        });
        Self(GROWTH_ERROR_MAP.with(|c| c.replace(map)))
    }

    /// The active map, if one is set. Panics if it lives on another backend
    /// than `B`: falling back would mix the two scores' units.
    fn get<B: Backend>() -> Option<FloatTensor<B>> {
        GROWTH_ERROR_MAP.with(|c| {
            c.borrow().as_ref().map(|m| {
                m.downcast_ref::<FloatTensor<B>>()
                    .cloned()
                    .expect("growth error map must be on the render backend")
            })
        })
    }
}

impl Drop for GrowthErrorMap {
    fn drop(&mut self) {
        GROWTH_ERROR_MAP.with(|c| *c.borrow_mut() = self.0.take());
    }
}

thread_local! {
    static RAY_ENTROPY_TRACK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While alive, forward differentiable renders on this thread record per-pixel
/// ray alpha-blending entropy `[H, W]` for ShorterSplatting entropy
/// regularization.
pub struct RayEntropyTrack(bool);

impl RayEntropyTrack {
    pub fn enable(on: bool) -> Self {
        Self(RAY_ENTROPY_TRACK.with(|c| c.replace(on)))
    }

    fn active() -> bool {
        RAY_ENTROPY_TRACK.with(std::cell::Cell::get)
    }
}

impl Drop for RayEntropyTrack {
    fn drop(&mut self) {
        RAY_ENTROPY_TRACK.with(|c| c.set(self.0));
    }
}

thread_local! {
    static ENTROPY_WEIGHTS: std::cell::RefCell<Option<Box<dyn std::any::Any>>> =
        const { std::cell::RefCell::new(None) };
}

/// While alive, the render backward on this thread adds the exact gradient of
/// `sum_p entropy_weights[p] * H(p)` w.r.t. each splat's effective alpha.
/// Masked pixels (ignore `0` and sky `64`) hold `0.0`. Set around
/// `loss.backward()` on a render created while [`RayEntropyTrack`] was active.
pub struct EntropyWeights(Option<Box<dyn std::any::Any>>);

impl EntropyWeights {
    pub fn set(map: Option<Tensor<2>>) -> Self {
        let map = map.map(|m| {
            Box::new(crate::rendering::burn_glue::unwrap_wgpu_float(m.without_autodiff()))
                as Box<dyn std::any::Any>
        });
        Self(ENTROPY_WEIGHTS.with(|c| c.replace(map)))
    }

    fn get<B: Backend>() -> Option<FloatTensor<B>> {
        ENTROPY_WEIGHTS.with(|c| {
            c.borrow().as_ref().map(|m| {
                m.downcast_ref::<FloatTensor<B>>()
                    .cloned()
                    .expect("entropy weight map must be on the render backend")
            })
        })
    }
}

impl Drop for EntropyWeights {
    fn drop(&mut self) {
        ENTROPY_WEIGHTS.with(|c| *c.borrow_mut() = self.0.take());
    }
}

thread_local! {
    static BWD_PIXEL_SUBSAMPLE: std::cell::Cell<(u32, u32)> = const { std::cell::Cell::new((1, 0)) };
}

/// While alive, the rasterizer backward subsamples pixels inside each tile with
/// `stride` (`1` = full 256 px/tile, `2` = 64 spatiotemporal rotated px/tile with
/// 4× unbiased gradient scaling).
pub struct BwdPixelSubsample((u32, u32));

impl BwdPixelSubsample {
    pub fn set(stride: u32, phase: u32) -> Self {
        let stride = if stride >= 2 { 2 } else { 1 };
        Self(BWD_PIXEL_SUBSAMPLE.with(|c| c.replace((stride, phase))))
    }

    fn current() -> (u32, u32) {
        BWD_PIXEL_SUBSAMPLE.with(std::cell::Cell::get)
    }
}

impl Drop for BwdPixelSubsample {
    fn drop(&mut self) {
        BWD_PIXEL_SUBSAMPLE.with(|c| c.set(self.0));
    }
}

thread_local! {
    static CAMERA_POSE_GRAD_ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static CAMERA_POSE_GRAD_OUT: std::cell::RefCell<Option<Box<dyn std::any::Any>>> =
        const { std::cell::RefCell::new(None) };
}

/// While alive, `project_bwd` reduces the exact 6-DOF world-space camera pose
/// gradient `[dL/dp_x, dL/dp_y, dL/dp_z, dL/dw_x, dL/dw_y, dL/dw_z]` into a
/// `[1, 6]` tensor captured via [`Self::take`].
pub struct CameraPoseGradCapture(bool);

impl CameraPoseGradCapture {
    pub fn enable(on: bool) -> Self {
        CAMERA_POSE_GRAD_OUT.with(|c| *c.borrow_mut() = None);
        Self(CAMERA_POSE_GRAD_ACTIVE.with(|c| c.replace(on)))
    }

    fn active() -> bool {
        CAMERA_POSE_GRAD_ACTIVE.with(std::cell::Cell::get)
    }

    fn store<B: Backend>(grad: FloatTensor<B>) {
        CAMERA_POSE_GRAD_OUT.with(|c| *c.borrow_mut() = Some(Box::new(grad)));
    }

    /// Read back the captured 6-DOF world-space camera pose gradient
    /// `[dL/dp_x, dL/dp_y, dL/dp_z, dL/dw_x, dL/dw_y, dL/dw_z]`.
    pub async fn take_vec() -> Option<[f32; 6]> {
        let boxed = CAMERA_POSE_GRAD_OUT.with(|c| c.borrow_mut().take())?;
        let raw = *boxed
            .downcast::<FloatTensor<crate::gpu::MainBackend>>()
            .expect("camera pose grad must be on MainBackend");
        let data = <crate::gpu::MainBackend as burn::backend::ops::FloatTensorOps<
            crate::gpu::MainBackend,
        >>::float_into_data(raw)
        .await
        .ok()?;
        let v = data.try_into_vec::<f32>().ok()?;
        (v.len() == 6).then(|| [v[0], v[1], v[2], v[3], v[4], v[5]])
    }

    pub fn clear() {
        CAMERA_POSE_GRAD_OUT.with(|c| *c.borrow_mut() = None);
    }
}

impl Drop for CameraPoseGradCapture {
    fn drop(&mut self) {
        CAMERA_POSE_GRAD_ACTIVE.with(|c| c.set(self.0));
    }
}

const NUM_BWD_ARGS: usize = 4;

// Implement gradient registration when rendering backwards.
impl<B: Backend + SplatBwdOps> Backward<B, NUM_BWD_ARGS> for RenderBackwards {
    type State = GaussianBackwardState<B>;

    fn backward(
        self,
        ops: Ops<Self::State, NUM_BWD_ARGS>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let _span = tracing::trace_span!("render_gaussians backwards").entered();

        let state = ops.state;
        let v_output = grads.consume::<B>(&ops.node);

        // Register gradients for parent nodes (This code is already skipped entirely
        // if no parent nodes require gradients).
        let [
            transforms_parent,
            refine_weight,
            coeffs_parent,
            raw_opacity_parent,
        ] = ops.parents;

        let kt = web_time::Instant::now();
        // Without a map the kernel never reads it; any f32 tensor will do.
        let error_map = GrowthErrorMap::get::<B>();
        let error_growth = error_map.is_some();
        let error_map = error_map.unwrap_or_else(|| {
            B::float_zeros(
                Shape::new([1]),
                &burn::backend::TensorMetadata::device(&v_output),
                burn::tensor::FloatDType::F32,
            )
        });
        let entropy_weights = EntropyWeights::get::<B>();
        let entropy_reg = entropy_weights.is_some();
        assert!(
            !entropy_reg || state.track_entropy,
            "EntropyWeights set on backward without RayEntropyTrack::enable(true) during forward"
        );
        let entropy_weights = entropy_weights.unwrap_or_else(|| {
            B::float_zeros(
                Shape::new([1, 1]),
                &burn::backend::TensorMetadata::device(&v_output),
                burn::tensor::FloatDType::F32,
            )
        });
        let (sub_stride, sub_phase) = BwdPixelSubsample::current();
        let v_combined = B::rasterize_bwd(
            state.out_img,
            state.projected_splats,
            state.compact_gid_from_isect,
            state.tile_offsets,
            state.background,
            state.img_size,
            v_output,
            error_map,
            state.ray_entropy,
            entropy_weights,
            state.pass.smooth_cutoff(),
            error_growth,
            entropy_reg,
            sub_stride,
            sub_phase,
            state.project_uniforms,
        );

        let device = burn::backend::TensorMetadata::device(&v_combined);
        let kt = crate::telemetry::timing::host::kernel_mark::<B>(&device, "k.rasterize_bwd", kt);
        let compact = COMPACT_PARAM_GRADS.with(std::cell::Cell::get);
        let color_grads = compact && SH_COLOR_GRADS.with(std::cell::Cell::get);
        let track_pose = CameraPoseGradCapture::active();
        let splat_grads = B::project_bwd(
            state.transforms,
            state.sh_coeffs,
            state.raw_opacity,
            state.min_scale,
            state.has_min_scale,
            state.global_from_compact_gid,
            state.project_uniforms,
            state.render_mode,
            v_combined,
            color_grads,
            track_pose,
        );
        if track_pose {
            CameraPoseGradCapture::store::<B>(B::float_sum_dim(splat_grads.v_pose, 0));
        }

        // The kernels write compact gradients with a zero row in front, and
        // `compact_from_global` points culled splats at that row, so one
        // gather expands each to the dense param shape. burn runs each as its
        // own fused kernel rather than folding it into the optimizer's, so the
        // dense gradient is still written, but only once and with no
        // zero-fill. `tests/fusion.rs` holds that shape in place.
        let kt = crate::telemetry::timing::host::kernel_mark::<B>(&device, "k.project_bwd", kt);
        let inv = state.compact_from_global;
        let dense = |compact: FloatTensor<B>| B::float_select(compact, 0, inv.clone());
        let param = |grad: FloatTensor<B>| if compact { grad } else { dense(grad) };

        if let Some(node) = transforms_parent {
            grads.register::<B>(node.id, param(splat_grads.v_transforms));
        }

        if let Some(node) = refine_weight {
            grads.register::<B>(node.id, dense(splat_grads.v_refine_weight));
        }

        if let Some(node) = coeffs_parent {
            grads.register::<B>(node.id, param(splat_grads.v_coeffs));
        }

        if let Some(node) = raw_opacity_parent {
            grads.register::<B>(node.id, param(splat_grads.v_raw_opac));
        }
        crate::telemetry::timing::host::kernel_mark::<B>(&device, "k.grad_gather", kt);
    }
}

pub struct SplatOutputDiff {
    /// Rendered image, on the autodiff graph (this is what the loss backprops through).
    pub img: Tensor<3>,
    pub num_visible: u32,
    pub num_intersections: u32,
    /// Per-splat visibility aux — on the **inner** backend (no gradients).
    pub visible: Tensor<1>,
    /// Per-splat peak per-pixel blend weight `max(alpha_eff * t_acc)` — on the **inner** backend.
    pub peak_weight: Tensor<1>,
    /// Per-splat max screen radius aux — on the **inner** backend (no gradients).
    pub max_radius: Tensor<1>,
    /// Per-splat opacity with the scale floor folded in — on the **inner**
    /// backend (no gradients). Zero for culled splats.
    pub opacities: Tensor<1>,
    pub refine_weight_holder: Tensor<1>,
    /// Per-splat row in the compact gradients (0 = culled), on the **inner**
    /// backend. See [`CompactParamGrads`].
    pub compact_from_global: Tensor<1, burn::tensor::Int>,
    /// Per-pixel ray alpha-blending entropy `[H, W]` on the **inner** backend
    /// when [`RayEntropyTrack`] was active during forward, else `[1, 1]`.
    pub ray_entropy: Tensor<2>,
}

/// Render splats on a differentiable device.
///
/// Panics if the device is not autodiff-enabled.
pub async fn render_splats(
    splats: Splats,
    camera: &Camera,
    img_size: glam::UVec2,
    background: Vec3,
) -> SplatOutputDiff {
    render_splats_with_pass(
        splats,
        camera,
        img_size,
        background,
        crate::model::splats::RasterPass::Backward,
    )
    .await
}

/// Like [`render_splats`] but picks the
/// [`crate::rendering::gaussian_splats::RasterPass`]. Only the finite-diff tests need
/// this, for the C^1 smooth-cutoff surrogate.
pub async fn render_splats_with_pass(
    splats: Splats,
    camera: &Camera,
    img_size: glam::UVec2,
    background: Vec3,
    pass: crate::model::splats::RasterPass,
) -> SplatOutputDiff {
    render_splats_with_tiles(splats, camera, img_size, background, pass, None).await
}

/// Training-only mask optimization. Bitmap uses raster tiles and includes the loss halo.
pub async fn render_splats_with_tiles(
    splats: Splats,
    camera: &Camera,
    img_size: glam::UVec2,
    background: Vec3,
    pass: crate::model::splats::RasterPass,
    active_tiles: Option<Tensor<1, burn::tensor::Int>>,
) -> SplatOutputDiff {
    let tile_mask = active_tiles.is_some();
    if let Some(tiles) = &active_tiles {
        let bounds = crate::rendering::forward::calc_tile_bounds(img_size);
        assert_eq!(tiles.dims(), [(bounds.x * bounds.y) as usize]);
    }
    splats.clone().validate_values().await;

    let device = splats.device();
    assert!(
        device.is_autodiff(),
        "crate::rendering::backward::render_splats requires an autodiff-enabled device"
    );

    let refine_weight_holder = Tensor::<1>::zeros([1], &device).require_grad();

    // The 3D-filter floor is applied inside the projection kernels. It lives
    // on the inner backend and carries no gradient, so lifting it onto the
    // autodiff device is just a wrap.
    let (min_scale, has_min_scale) = splats.min_scale_arg();

    let render_mode = if splats.render_mip {
        SplatRenderMode::Mip
    } else {
        SplatRenderMode::Default
    };

    assert!(
        pass.bwd_info(),
        "render_splats_with_pass requires a Backward variant"
    );

    let track_entropy = RayEntropyTrack::active();
    let output = <burn::backend::Dispatch as SplatOps>::render(
        camera,
        img_size,
        splats.transforms.val().into_dispatch(),
        splats.sh_coeffs.val().into_dispatch(),
        splats.raw_opacities.val().into_dispatch(),
        min_scale.autodiff().into_dispatch(),
        has_min_scale,
        active_tiles
            .unwrap_or_else(|| Tensor::<1, burn::tensor::Int>::zeros([1], &device))
            .autodiff()
            .into_dispatch(),
        tile_mask,
        refine_weight_holder.clone().into_dispatch(),
        render_mode,
        background,
        pass,
        track_entropy,
    )
    .await;

    SplatOutputDiff {
        img: Tensor::from_dispatch(output.out_img),
        num_visible: output.aux.num_visible,
        num_intersections: output.aux.num_intersections,
        visible: Tensor::from_dispatch(output.aux.visible).without_autodiff(),
        peak_weight: Tensor::from_dispatch(output.aux.peak_weight).without_autodiff(),
        max_radius: Tensor::from_dispatch(output.aux.max_radius).without_autodiff(),
        opacities: Tensor::from_dispatch(output.aux.opacities).without_autodiff(),
        refine_weight_holder,
        compact_from_global: Tensor::<1, burn::tensor::Int>::from_dispatch(output.compact_from_global)
            .without_autodiff(),
        ray_entropy: Tensor::from_dispatch(output.ray_entropy).without_autodiff(),
    }
}

impl<B: Backend + SplatOps + SplatBwdOps, C: CheckpointStrategy> SplatOps for Autodiff<B, C> {
    #[allow(clippy::too_many_arguments)]
    async fn render(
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
        pass: crate::model::splats::RasterPass,
        track_entropy: bool,
    ) -> crate::rendering::RenderOutput<Self> {
        let prep_nodes = RenderBackwards
            .prepare::<NoCheckpointing>([
                transforms.node(),
                refine_weight.node(),
                sh_coeffs.node(),
                raw_opacities.node(),
            ])
            .compute_bound()
            .stateful();

        let transforms_inner: FloatTensor<B> = transforms.primitive().clone();
        let sh_inner: FloatTensor<B> = sh_coeffs.into_primitive();
        let raw_opac_inner: FloatTensor<B> = raw_opacities.primitive().clone();
        let min_scale_inner: FloatTensor<B> = min_scale.into_primitive();

        let output = <B as SplatOps>::render(
            camera,
            img_size,
            transforms_inner.clone(),
            sh_inner.clone(),
            raw_opac_inner.clone(),
            min_scale_inner.clone(),
            has_min_scale,
            active_tiles,
            tile_mask,
            refine_weight.into_primitive(),
            render_mode,
            background,
            pass,
            track_entropy,
        )
        .await;

        output.clone().validate().await;

        let img_ad: FloatTensor<Self> = match prep_nodes {
            OpsKind::Tracked(prep) => {
                let state = GaussianBackwardState {
                    transforms: transforms_inner,
                    sh_coeffs: sh_inner,
                    raw_opacity: raw_opac_inner,
                    min_scale: min_scale_inner,
                    has_min_scale,
                    out_img: output.out_img.clone(),
                    ray_entropy: output.ray_entropy.clone(),
                    track_entropy: pass.bwd_info() && track_entropy,
                    projected_splats: output.projected_splats.clone(),
                    project_uniforms: output.project_uniforms,
                    tile_offsets: output.aux.tile_offsets.clone(),
                    compact_gid_from_isect: output.compact_gid_from_isect.clone(),
                    render_mode,
                    pass,
                    global_from_compact_gid: output.global_from_compact_gid.clone(),
                    compact_from_global: output.compact_from_global.clone(),
                    background,
                    img_size,
                };
                prep.finish(state, output.out_img)
            }
            OpsKind::UnTracked(prep) => prep.finish(output.out_img),
        };

        // Lift the remaining float aux onto the autodiff graph. None of these
        // carry a backward — they only feed refine bookkeeping — but the
        // extension trait's output is uniformly `RenderOutput<Self>`, so they
        // ride along as untracked autodiff tensors. Int tensors share the
        // inner backend's primitive and pass through unchanged.
        let lift = <Self as AutodiffBackend>::from_inner;

        crate::rendering::RenderOutput {
            out_img: img_ad,
            aux: crate::rendering::RenderAuxInner {
                num_visible: output.aux.num_visible,
                num_intersections: output.aux.num_intersections,
                visible: lift(output.aux.visible),
                peak_weight: lift(output.aux.peak_weight),
                max_radius: lift(output.aux.max_radius),
                opacities: lift(output.aux.opacities),
                tile_offsets: output.aux.tile_offsets,
                img_size: output.aux.img_size,
            },
            projected_splats: lift(output.projected_splats),
            compact_gid_from_isect: output.compact_gid_from_isect,
            project_uniforms: output.project_uniforms,
            global_from_compact_gid: output.global_from_compact_gid,
            compact_from_global: output.compact_from_global,
            ray_entropy: lift(output.ray_entropy),
        }
    }
}
