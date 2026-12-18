// SPDX-License-Identifier: Apache-2.0
// Modified by POSplats; see NOTICE.
//! Image-loss kernels for Brush.
//!
//! GT lives on the GPU as a `Tensor<u32>` of shape `[H, W]`, where each u32
//! packs `[r8, g8, b8, a8]` (LSB → MSB). Conversion to f32 happens inside
//! the kernels via shift-and-divide-by-255. No f32 GT image is ever
//! materialised on the autograd tape.
//!
//! Public surface:
//! - [`image_loss`]: mean of `l1_w * |pred - gt_eff| + ssim_w * ssim(pred,
//!   gt_eff)` over the RGB pixels, plus an optional weighted alpha-match
//!   term, with optional background-compositing of GT (`gt_eff = gt + (1 -
//!   gt.a) * bg`) and optional mask multiplication (`out = out * gt.a`)
//!   folded into the kernel. The differentiable entry; the kernel reduces
//!   its own 16×16 tiles so the per-pixel map never touches memory.
//! - [`image_loss_eval`]: forward-only per-pixel loss map, for eval.
//! - [`psnr_from_mse`] / [`psnr`]: PSNR in dB, with MSE floored so identical
//!   images report 100 dB rather than infinity.
//!
//! By default the forward stashes the SSIM partials (36 bytes per pixel) so
//! the backward only blurs them once more; `POSPLATS_FUSED_SSIM=0` keeps no
//! per-pixel state and recomputes the SSIM statistics in the backward.

use crate::gpu::create_tensor;
use burn::backend::autodiff::checkpoint::strategy::CheckpointStrategy;
use burn::backend::{Autodiff, AutodiffBackend};
use burn::{
    backend::{
        Backend, TensorMetadata,
        autodiff::{
            checkpoint::{base::Checkpointer, strategy::NoCheckpointing},
            grads::Gradients,
            ops::{Backward, Ops, OpsKind},
        },
        tensor::{FloatTensor, IntTensor},
    },
    tensor::{DType, Int, Shape, Tensor},
};
use burn_cubecl::{CubeBackend, kernel::into_contiguous, tensor::CubeTensor};
use glam::Vec3;

use crate::gpu::kernels::loss as kernels;

/// Image-loss configuration.
///
/// `composite_bg = Some(bg)` folds `gt + (1 - gt.a) * bg` into the kernel
/// before comparing against `pred`. `None` skips the math entirely — set it
/// when GT has no real alpha (synthesised `a = 1` makes the term zero) or
/// when `bg == 0`, since the kernel pays for the always-on math otherwise.
#[derive(Debug, Clone, Copy)]
pub struct ImageLossConfig {
    /// POSplats packed mask: 0=ignore, 64=sky (empty space: zero RGB loss, alpha->0 penalty),
    /// 128=keep L1-only border, 255=keep L1 and valid SSIM window.
    pub window_mask: bool,
    pub l1_weight: f32,
    pub ssim_weight: f32,
    pub composite_bg: Option<Vec3>,
    /// If true, multiply each loss-map pixel by `gt.a` (or apply the `window_mask` classes).
    pub mask: bool,
    /// Weight of the alpha term added to the RGB mean when `pred` has 4 channels:
    /// `mean |pred.a - gt.a|` normally, or `mean |pred.a|` restricted to sky pixels (`a == 64`)
    /// when `window_mask` is true. Zero disables it: the alpha channel gets a zero gradient.
    pub alpha_weight: f32,
}

/// Side of the square tiles the loss kernel reduces; partial sums come back
/// one per tile.
pub const TILE_SIZE: usize = kernels::BLOCK_X as usize;

/// Number of tiles the loss kernel splits an `h × w` image into.
fn loss_tiles(h: usize, w: usize) -> usize {
    w.div_ceil(TILE_SIZE) * h.div_ceil(TILE_SIZE)
}

/// Whether the alpha-match term runs: it needs a weight and a 4-channel pred.
fn alpha_match(cfg: &ImageLossConfig, cn: u32) -> bool {
    cfg.alpha_weight > 0.0 && cn == 4
}

/// Channel planes the kernels launch: rgb, plus alpha when matching.
fn planes(cfg: &ImageLossConfig, cn: u32) -> u32 {
    if alpha_match(cfg, cn) { 4 } else { 3 }
}

/// Weights that turn the per-tile channel sums into the loss: rgb averaged
/// over `3·H·W`, alpha over `H·W` times its weight.
fn channel_weights(cfg: &ImageLossConfig, h: u32, w: u32) -> (f32, f32) {
    let pixels = (h * w) as f32;
    (1.0 / (3.0 * pixels), cfg.alpha_weight / pixels)
}

/// Backend hooks for the loss kernels. `pred` is `[H, W, C]` with 3 or 4
/// channels, the rasterizer's native layout. When alpha matching, the
/// `c == 3` workgroup runs the alpha-match path (`|pred.a - gt.a|`) instead
/// of SSIM + L1, folded into the same launch.
#[burn::backend::backend_extension(Cube, Autodiff, Fusion)]
pub trait LossOps: Backend {
    /// Forward loss. `reduce` picks the output: `false` writes the per-pixel
    /// map `[H, W, C]` (eval only), `true` the weighted per-tile partial sums
    /// `[planes, tiles]` (rows r, g, b, and alpha when matching) that add up
    /// to the loss, so the per-pixel map never touches memory. Only the
    /// reduced form carries a gradient.
    #[fusion(dtype = pred, shape = {
        if *reduce {
            Shape::new([
                planes(cfg, pred[2] as u32) as usize,
                loss_tiles(pred[0], pred[1]),
            ])
        } else {
            pred.clone()
        }
    })]
    fn image_loss_forward(
        pred: FloatTensor<Self>,
        gt_packed: IntTensor<Self>,
        cfg: ImageLossConfig,
        reduce: bool,
    ) -> FloatTensor<Self>;

    /// Gradient of the loss w.r.t. `pred` given the gradient w.r.t. the
    /// partial sums `[planes, tiles]`.
    #[fusion(dtype = pred, shape = pred)]
    fn image_loss_backward(
        pred: FloatTensor<Self>,
        gt_packed: IntTensor<Self>,
        dl_dpartials: FloatTensor<Self>,
        cfg: ImageLossConfig,
    ) -> FloatTensor<Self>;

    /// Reduced forward that also stashes the SSIM partials for the fused
    /// backward: one flat buffer, `[planes * tiles]` partial sums followed by
    /// `[3 channels][3 partials][H * W]`.
    #[fusion(dtype = pred, shape = Shape::new([
        planes(cfg, pred[2] as u32) as usize * loss_tiles(pred[0], pred[1])
            + 9 * pred[0] * pred[1]
    ]))]
    fn image_loss_forward_stash(
        pred: FloatTensor<Self>,
        gt_packed: IntTensor<Self>,
        cfg: ImageLossConfig,
    ) -> FloatTensor<Self>;

    /// Backward from the stash written by [`LossOps::image_loss_forward_stash`].
    #[fusion(dtype = pred, shape = pred)]
    fn image_loss_backward_stash(
        pred: FloatTensor<Self>,
        gt_packed: IntTensor<Self>,
        stash: FloatTensor<Self>,
        dl_dpartials: FloatTensor<Self>,
        cfg: ImageLossConfig,
    ) -> FloatTensor<Self>;

    #[fusion(dtype = DType::F32, shape = Shape::new([gt_packed[0], gt_packed[1], 3]))]
    fn unpack_gt_rgb(gt_packed: IntTensor<Self>, composite_bg: Option<Vec3>) -> FloatTensor<Self>;

    /// Forward-only growth error map `[H, W]`; see [`growth_error_map`].
    #[fusion(dtype = pred, shape = Shape::new([pred[0], pred[1]]))]
    fn growth_error_map(
        pred: FloatTensor<Self>,
        gt_packed: IntTensor<Self>,
        cfg: ImageLossConfig,
        edge_weight: f32,
    ) -> FloatTensor<Self>;
}

/// `[H, W, C]` dims of a pred tensor, checked against `gt_packed`.
fn image_dims(pred: &CubeTensor, gt_packed: &CubeTensor) -> (u32, u32, u32) {
    let dims = pred.shape().as_slice().to_vec();
    assert_eq!(dims.len(), 3, "image loss expects [H, W, C] pred");
    let (h, w, c) = (dims[0] as u32, dims[1] as u32, dims[2] as u32);
    assert!(
        c == 3 || c == 4,
        "image loss expects 3 or 4 channels, got {c}"
    );
    let gt_dims = gt_packed.shape().as_slice().to_vec();
    assert_eq!(gt_dims.len(), 2, "image loss expects [H, W] gt_packed");
    assert_eq!(gt_dims[0] as u32, h, "gt_packed height must match pred");
    assert_eq!(gt_dims[1] as u32, w, "gt_packed width must match pred");
    (h, w, c)
}

fn cube_count_3d(c: u32, h: u32, w: u32) -> burn::cubecl::prelude::CubeCount {
    use burn::cubecl::prelude::CubeCount;
    CubeCount::Static(
        w.div_ceil(kernels::BLOCK_X),
        h.div_ceil(kernels::BLOCK_Y),
        c,
    )
}

fn cube_count_3d_bwd(c: u32, h: u32, w: u32) -> burn::cubecl::prelude::CubeCount {
    use burn::cubecl::prelude::CubeCount;
    CubeCount::Static(
        w.div_ceil(kernels::BLOCK_X_BWD),
        h.div_ceil(kernels::BLOCK_Y_BWD),
        c,
    )
}

/// Runs the forward kernel. `reduce = false` writes the `[H, W, C]` loss map
/// (alpha channel only when matching); `reduce = true` writes weighted
/// per-tile partial sums `[planes, tiles]` instead and leaves the map
/// untouched.
fn launch_image_forward(
    pred: CubeTensor,
    gt_packed: CubeTensor,
    cfg: ImageLossConfig,
    reduce: bool,
    write_stash: bool,
) -> CubeTensor {
    use burn::cubecl::prelude::CubeDim;

    let pred = into_contiguous(pred);
    let gt_packed = into_contiguous(gt_packed);
    let (h, w, cn) = image_dims(&pred, &gt_packed);
    let planes = planes(&cfg, cn);
    let (rgb_weight, alpha_weight) = channel_weights(&cfg, h, w);

    let composite = cfg.composite_bg.is_some();
    let bg = cfg.composite_bg.unwrap_or(Vec3::ZERO);
    let client = pred.client.clone();
    let device = pred.device.clone();
    // The kernel only touches the output its mode selects; the other is a
    // placeholder. Every partial is written by its own cube, so no fill.
    let tiles = loss_tiles(h as usize, w as usize);
    // With a stash, the partial sums `[planes * tiles]` are followed in the
    // same buffer by the SSIM partials `[3][3][H * W]`.
    let stash_offset = planes as usize * tiles;
    let (map, partials) = if write_stash {
        (
            create_tensor([1], &device, DType::F32),
            create_tensor([stash_offset + 9 * (h * w) as usize], &device, DType::F32),
        )
    } else if reduce {
        (
            create_tensor([1], &device, DType::F32),
            create_tensor([planes as usize, tiles], &device, DType::F32),
        )
    } else {
        (
            burn_cubecl::ops::numeric::zeros_client(
                client.clone(),
                device.clone(),
                Shape::new([h as usize, w as usize, cn as usize]),
                DType::F32,
            ),
            create_tensor([1], &device, DType::F32),
        )
    };
    kernels::image_loss_forward_kernel::launch::<f32>(
        &client,
        cube_count_3d(planes, h, w),
        CubeDim::new_2d(kernels::BLOCK_X, kernels::BLOCK_Y),
        pred.into_tensor_arg(),
        gt_packed.into_tensor_arg(),
        map.clone().into_tensor_arg(),
        partials.clone().into_tensor_arg(),
        h,
        w,
        cn,
        cfg.l1_weight,
        cfg.ssim_weight,
        rgb_weight,
        alpha_weight,
        bg.x,
        bg.y,
        bg.z,
        composite,
        cfg.mask,
        cfg.window_mask,
        reduce || write_stash,
        write_stash,
        stash_offset as u32,
    );
    if reduce || write_stash { partials } else { map }
}

fn launch_image_backward(
    pred: CubeTensor,
    gt_packed: CubeTensor,
    dl_dpartials: CubeTensor,
    cfg: ImageLossConfig,
) -> CubeTensor {
    use burn::cubecl::prelude::CubeDim;

    let pred = into_contiguous(pred);
    let gt_packed = into_contiguous(gt_packed);
    let dl_dpartials = into_contiguous(dl_dpartials);
    let (h, w, cn) = image_dims(&pred, &gt_packed);
    let alpha_match = alpha_match(&cfg, cn);
    let (rgb_weight, alpha_weight) = channel_weights(&cfg, h, w);
    assert_eq!(
        dl_dpartials.shape().as_slice(),
        &[
            planes(&cfg, cn) as usize,
            loss_tiles(h as usize, w as usize)
        ],
        "dl_dpartials must be [planes, tiles]"
    );

    let composite = cfg.composite_bg.is_some();
    let bg = cfg.composite_bg.unwrap_or(Vec3::ZERO);
    // Every pixel of every channel is written (the alpha channel with zeros
    // when not matching), so the output needs no fill.
    let dl_dpred = create_tensor(
        [h as usize, w as usize, cn as usize],
        &pred.device,
        DType::F32,
    );
    let client = pred.client.clone();

    kernels::image_loss_backward_kernel::launch::<f32>(
        &client,
        cube_count_3d_bwd(cn, h, w),
        CubeDim::new_2d(kernels::BLOCK_X_BWD, kernels::BLOCK_Y_BWD),
        pred.into_tensor_arg(),
        gt_packed.into_tensor_arg(),
        dl_dpartials.into_tensor_arg(),
        dl_dpred.clone().into_tensor_arg(),
        h,
        w,
        cn,
        cfg.l1_weight,
        cfg.ssim_weight,
        rgb_weight,
        alpha_weight,
        bg.x,
        bg.y,
        bg.z,
        composite,
        cfg.mask,
        cfg.window_mask,
        alpha_match,
    );
    dl_dpred
}

fn launch_image_backward_stash(
    pred: CubeTensor,
    gt_packed: CubeTensor,
    stash: CubeTensor,
    dl_dpartials: CubeTensor,
    cfg: ImageLossConfig,
) -> CubeTensor {
    use burn::cubecl::prelude::CubeDim;

    let pred = into_contiguous(pred);
    let gt_packed = into_contiguous(gt_packed);
    let stash = into_contiguous(stash);
    let dl_dpartials = into_contiguous(dl_dpartials);
    let (h, w, cn) = image_dims(&pred, &gt_packed);
    let alpha_match = alpha_match(&cfg, cn);
    let (rgb_weight, alpha_weight) = channel_weights(&cfg, h, w);
    let stash_offset = planes(&cfg, cn) as usize * loss_tiles(h as usize, w as usize);
    assert_eq!(
        stash.shape().as_slice(),
        &[stash_offset + 9 * (h * w) as usize],
        "stash must be [planes * tiles + 9 * H * W]"
    );
    let composite = cfg.composite_bg.is_some();
    let bg = cfg.composite_bg.unwrap_or(Vec3::ZERO);
    let dl_dpred = create_tensor(
        [h as usize, w as usize, cn as usize],
        &pred.device,
        DType::F32,
    );
    let client = pred.client.clone();
    kernels::image_loss_backward_stash_kernel::launch::<f32>(
        &client,
        cube_count_3d(cn, h, w),
        CubeDim::new_2d(kernels::BLOCK_X, kernels::BLOCK_Y),
        pred.into_tensor_arg(),
        gt_packed.into_tensor_arg(),
        stash.into_tensor_arg(),
        dl_dpartials.into_tensor_arg(),
        dl_dpred.clone().into_tensor_arg(),
        h,
        w,
        cn,
        cfg.l1_weight,
        cfg.ssim_weight,
        rgb_weight,
        alpha_weight,
        bg.x,
        bg.y,
        bg.z,
        composite,
        cfg.mask,
        cfg.window_mask,
        alpha_match,
        stash_offset as u32,
    );
    dl_dpred
}

/// Fused SSIM keeps 36 bytes per pixel alive from forward to backward
/// (133 MB at 1920²) instead of recomputing the SSIM statistics.
/// `POSPLATS_FUSED_SSIM=0` selects the recomputing backward.
fn fused_ssim() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("POSPLATS_FUSED_SSIM").map_or(true, |v| v != "0"))
}

fn launch_unpack_gt_rgb(gt_packed: CubeTensor, composite_bg: Option<Vec3>) -> CubeTensor {
    use burn::cubecl::prelude::{CubeCount, CubeDim};

    let gt_packed = into_contiguous(gt_packed);
    let dims = gt_packed.shape().as_slice().to_vec();
    assert_eq!(dims.len(), 2, "unpack_gt_rgb expects [H, W] gt_packed");
    let (h, w) = (dims[0] as u32, dims[1] as u32);
    let composite = composite_bg.is_some();
    let bg = composite_bg.unwrap_or(Vec3::ZERO);

    let client = gt_packed.client.clone();
    let out = burn_cubecl::ops::numeric::zeros_client(
        client.clone(),
        gt_packed.device.clone(),
        Shape::new([h as usize, w as usize, 3]),
        DType::F32,
    );
    let cube_count = CubeCount::Static(
        w.div_ceil(kernels::BLOCK_X),
        h.div_ceil(kernels::BLOCK_Y),
        1,
    );
    kernels::unpack_gt_rgb_kernel::launch::<f32>(
        &client,
        cube_count,
        CubeDim::new_2d(kernels::BLOCK_X, kernels::BLOCK_Y),
        gt_packed.into_tensor_arg(),
        out.clone().into_tensor_arg(),
        h,
        w,
        bg.x,
        bg.y,
        bg.z,
        composite,
    );
    out
}

fn launch_growth_error_map(pred: CubeTensor, gt_packed: CubeTensor, cfg: ImageLossConfig, edge_weight: f32) -> CubeTensor {
    use burn::cubecl::prelude::CubeDim;

    let pred = into_contiguous(pred);
    let gt_packed = into_contiguous(gt_packed);
    let (h, w, cn) = image_dims(&pred, &gt_packed);
    let composite = cfg.composite_bg.is_some();
    let bg = cfg.composite_bg.unwrap_or(Vec3::ZERO);
    // Every in-image pixel is written, so the map needs no fill.
    let map = create_tensor([h as usize, w as usize], &pred.device, DType::F32);
    let client = pred.client.clone();
    kernels::growth_error_map_kernel::launch::<f32>(
        &client,
        cube_count_3d(1, h, w),
        CubeDim::new_2d(kernels::BLOCK_X, kernels::BLOCK_Y),
        pred.into_tensor_arg(),
        gt_packed.into_tensor_arg(),
        map.clone().into_tensor_arg(),
        h,
        w,
        cn,
        bg.x,
        bg.y,
        bg.z,
        edge_weight,
        composite,
        cfg.mask,
        cfg.window_mask,
    );
    map
}

impl LossOps for CubeBackend {
    fn image_loss_forward(
        pred: FloatTensor<Self>,
        gt_packed: IntTensor<Self>,
        cfg: ImageLossConfig,
        reduce: bool,
    ) -> FloatTensor<Self> {
        launch_image_forward(pred, gt_packed, cfg, reduce, false)
    }

    fn image_loss_backward(
        pred: FloatTensor<Self>,
        gt_packed: IntTensor<Self>,
        dl_dpartials: FloatTensor<Self>,
        cfg: ImageLossConfig,
    ) -> FloatTensor<Self> {
        launch_image_backward(pred, gt_packed, dl_dpartials, cfg)
    }

    fn image_loss_forward_stash(
        pred: FloatTensor<Self>,
        gt_packed: IntTensor<Self>,
        cfg: ImageLossConfig,
    ) -> FloatTensor<Self> {
        launch_image_forward(pred, gt_packed, cfg, true, true)
    }

    fn image_loss_backward_stash(
        pred: FloatTensor<Self>,
        gt_packed: IntTensor<Self>,
        stash: FloatTensor<Self>,
        dl_dpartials: FloatTensor<Self>,
        cfg: ImageLossConfig,
    ) -> FloatTensor<Self> {
        launch_image_backward_stash(pred, gt_packed, stash, dl_dpartials, cfg)
    }

    fn unpack_gt_rgb(gt_packed: IntTensor<Self>, composite_bg: Option<Vec3>) -> FloatTensor<Self> {
        launch_unpack_gt_rgb(gt_packed, composite_bg)
    }

    fn growth_error_map(
        pred: FloatTensor<Self>,
        gt_packed: IntTensor<Self>,
        cfg: ImageLossConfig,
        edge_weight: f32,
    ) -> FloatTensor<Self> {
        launch_growth_error_map(pred, gt_packed, cfg, edge_weight)
    }
}

#[derive(Debug)]
struct ImageLossBackward;

#[derive(Debug, Clone)]
struct ImageLossState<B: Backend> {
    pred: FloatTensor<B>,
    gt_packed: IntTensor<B>,
    cfg: ImageLossConfig,
    stash: Option<FloatTensor<B>>,
}

impl<B: Backend + LossOps> Backward<B, 1> for ImageLossBackward {
    type State = ImageLossState<B>;

    fn backward(
        self,
        ops: Ops<Self::State, 1>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let state = ops.state;
        let dl_dpartials = grads.consume::<B>(&ops.node);
        let [pred_parent] = ops.parents;
        let dl_dpred = match state.stash {
            Some(stash) => B::image_loss_backward_stash(
                state.pred,
                state.gt_packed,
                stash,
                dl_dpartials,
                state.cfg,
            ),
            None => B::image_loss_backward(state.pred, state.gt_packed, dl_dpartials, state.cfg),
        };
        if let Some(node) = pred_parent {
            grads.register::<B>(node.id, dl_dpred);
        }
    }
}

/// L1 + SSIM image loss with optional bg-compositing, masking and alpha
/// matching, folded into a single kernel that also reduces each tile. `pred`
/// is `[H, W, C]` with 3 or 4 channels, on an autodiff-enabled device.
pub fn image_loss(pred: Tensor<3>, gt_packed: Tensor<2, Int>, cfg: ImageLossConfig) -> Tensor<1> {
    image_loss_partials(pred, gt_packed, cfg).sum()
}

/// The pieces of [`image_loss`] before the final sum: weighted per-tile
/// sums `[planes, tiles]` (rows r, g, b, and alpha when matching), tiles in
/// row-major order with [`TILE_SIZE`] pixels a side. For tests that want to
/// probe part of the image.
pub fn image_loss_partials(
    pred: Tensor<3>,
    gt_packed: Tensor<2, Int>,
    cfg: ImageLossConfig,
) -> Tensor<2> {
    let partials = <burn::backend::Dispatch as LossOps>::image_loss_forward(
        pred.into_dispatch(),
        gt_packed.into_dispatch(),
        cfg,
        true,
    );
    Tensor::<2>::from_dispatch(partials)
}

impl<B: Backend + LossOps, C: CheckpointStrategy> LossOps for Autodiff<B, C> {
    fn image_loss_forward(
        pred: FloatTensor<Self>,
        gt_packed: IntTensor<Self>,
        cfg: ImageLossConfig,
        reduce: bool,
    ) -> FloatTensor<Self> {
        if !reduce {
            // The per-pixel map is eval-only; gradients go through the
            // reduced form.
            return <Self as AutodiffBackend>::from_inner(<B as LossOps>::image_loss_forward(
                pred.into_primitive(),
                gt_packed,
                cfg,
                false,
            ));
        }

        let prep = ImageLossBackward
            .prepare::<NoCheckpointing>([pred.node()])
            .compute_bound()
            .stateful();

        let pred_p = pred.into_primitive();
        match prep {
            OpsKind::Tracked(prep) if fused_ssim() => {
                let [h, w, cn] = pred_p.shape().dims();
                let shape = Shape::new([planes(&cfg, cn as u32) as usize, loss_tiles(h, w)]);
                let flat = <B as LossOps>::image_loss_forward_stash(
                    pred_p.clone(),
                    gt_packed.clone(),
                    cfg,
                );
                let partials = B::float_reshape(
                    B::float_slice(flat.clone(), &[(0..shape.num_elements()).into()]),
                    shape,
                );
                prep.finish(
                    ImageLossState {
                        pred: pred_p,
                        gt_packed,
                        cfg,
                        stash: Some(flat),
                    },
                    partials,
                )
            }
            OpsKind::Tracked(prep) => {
                let partials =
                    <B as LossOps>::image_loss_forward(pred_p.clone(), gt_packed.clone(), cfg, true);
                prep.finish(
                    ImageLossState {
                        pred: pred_p,
                        gt_packed,
                        cfg,
                        stash: None,
                    },
                    partials,
                )
            }
            OpsKind::UnTracked(prep) => prep.finish(
                <B as LossOps>::image_loss_forward(pred_p, gt_packed, cfg, true),
            ),
        }
    }

    fn image_loss_backward(
        pred: FloatTensor<Self>,
        gt_packed: IntTensor<Self>,
        dl_dpartials: FloatTensor<Self>,
        cfg: ImageLossConfig,
    ) -> FloatTensor<Self> {
        <Self as AutodiffBackend>::from_inner(<B as LossOps>::image_loss_backward(
            pred.into_primitive(),
            gt_packed,
            dl_dpartials.into_primitive(),
            cfg,
        ))
    }

    fn image_loss_forward_stash(
        pred: FloatTensor<Self>,
        gt_packed: IntTensor<Self>,
        cfg: ImageLossConfig,
    ) -> FloatTensor<Self> {
        <Self as AutodiffBackend>::from_inner(<B as LossOps>::image_loss_forward_stash(
            pred.into_primitive(),
            gt_packed,
            cfg,
        ))
    }

    fn image_loss_backward_stash(
        pred: FloatTensor<Self>,
        gt_packed: IntTensor<Self>,
        stash: FloatTensor<Self>,
        dl_dpartials: FloatTensor<Self>,
        cfg: ImageLossConfig,
    ) -> FloatTensor<Self> {
        <Self as AutodiffBackend>::from_inner(<B as LossOps>::image_loss_backward_stash(
            pred.into_primitive(),
            gt_packed,
            stash.into_primitive(),
            dl_dpartials.into_primitive(),
            cfg,
        ))
    }

    fn unpack_gt_rgb(gt_packed: IntTensor<Self>, composite_bg: Option<Vec3>) -> FloatTensor<Self> {
        <Self as AutodiffBackend>::from_inner(<B as LossOps>::unpack_gt_rgb(
            gt_packed,
            composite_bg,
        ))
    }

    fn growth_error_map(
        pred: FloatTensor<Self>,
        gt_packed: IntTensor<Self>,
        cfg: ImageLossConfig,
        edge_weight: f32,
    ) -> FloatTensor<Self> {
        <Self as AutodiffBackend>::from_inner(<B as LossOps>::growth_error_map(
            pred.into_primitive(),
            gt_packed,
            cfg,
            edge_weight,
        ))
    }
}

/// Forward-only loss map for non-differentiable backends. Same kernel as
/// the training forward; eval picks `cfg` to compute SSIM, L1, or whatever
/// combination it needs (e.g. MSE = `l1_eval(...).powi(2).mean()`).
pub fn image_loss_eval(
    pred: Tensor<3>,
    gt_packed: Tensor<2, Int>,
    cfg: ImageLossConfig,
) -> Tensor<3> {
    let map = <burn::backend::Dispatch as LossOps>::image_loss_forward(
        pred.into_dispatch(),
        gt_packed.into_dispatch(),
        cfg,
        false,
    );
    Tensor::<3>::from_dispatch(map)
}

/// Per-pixel growth error `[H, W]`: the RGB mean of `max(0, 1 - cs)`, with
/// `cs` SSIM's contrast-structure term (no luminance). Pixels the SSIM term
/// ignores under `cfg`'s mask hold -1. `pred` is `[H, W, C]`, 3 or 4
/// channels; carries no gradient. Densification weights each splat's blend
/// weight by this map in the rasterize backward.
pub fn growth_error_map(pred: Tensor<3>, gt_packed: Tensor<2, Int>, cfg: ImageLossConfig) -> Tensor<2> {
    growth_error_map_with_edges(pred, gt_packed, cfg, 0.)
}

pub fn growth_error_map_with_edges(pred: Tensor<3>, gt_packed: Tensor<2, Int>, cfg: ImageLossConfig, edge_weight: f32) -> Tensor<2> {
    let map = <burn::backend::Dispatch as LossOps>::growth_error_map(
        pred.into_dispatch(),
        gt_packed.into_dispatch(),
        cfg,
        edge_weight,
    );
    Tensor::<2>::from_dispatch(map)
}

/// Smallest MSE PSNR distinguishes: identical images report 100 dB instead
/// of infinity, which would poison any average or plot it feeds.
const PSNR_MIN_MSE: f32 = 1e-10;

/// PSNR in dB from a mean squared error between images in `[0, 1]`.
pub fn psnr_from_mse(mse: Tensor<1>) -> Tensor<1> {
    mse.clamp_min(PSNR_MIN_MSE).recip().log() * (10.0 / std::f32::consts::LN_10)
}

/// PSNR in dB between two `[H, W, 3]` images in `[0, 1]`.
pub fn psnr(a: Tensor<3>, b: Tensor<3>) -> Tensor<1> {
    psnr_from_mse((a - b).powi_scalar(2).mean())
}

/// Decode `gt_packed` back to a `[H, W, 3]` f32 RGB tensor. `composite_bg =
/// Some(bg)` folds in `gt + (1 - gt.a) * bg`; `None` skips that math.
/// Materialising f32 GT defeats the whole point of the packed format, so
/// this is reserved for the LPIPS path which feeds f32 RGB into a VGG
/// forward and has no kernel-fused alternative today.
pub fn unpack_gt_rgb(gt_packed: Tensor<2, Int>, composite_bg: Option<Vec3>) -> Tensor<3> {
    let out = <burn::backend::Dispatch as LossOps>::unpack_gt_rgb(
        gt_packed.into_dispatch(),
        composite_bg,
    );
    Tensor::from_dispatch(out)
}

#[cfg(test)]
#[path = "tests/reference.rs"]
mod reference_tests;

#[cfg(test)]
#[path = "tests/growth_error.rs"]
mod growth_error_tests;
