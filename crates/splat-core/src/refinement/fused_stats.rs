//! Fused in-place GPU kernels for per-step refinement statistics (`observe_growth`,
//! `weak_views::observe`, `gather_stats`, `observe_peak_weight`, `global_peak_weight`).
//!
//! Replaces ~60 unfused `[N]` / `[N, 8]` Burn tensor ops (~5.5 GB/step of reads, writes
//! and temporary allocations at 9M splats) with two zero-allocation in-place CubeCL
//! kernels that exit on the first scalar read for invisible / non-voting splats.
use burn::backend::{
    Backend, TensorMetadata,
    fusion::custom::TensorSpec,
    tensor::{FloatTensor, IntTensor},
};
use burn::tensor::{Int, Tensor};
use burn_cubecl::{CubeBackend, kernel::into_contiguous, tensor::CubeTensor};

use super::weak_views::OPACITY;

const GRAD_EPS: f32 = 1e-10;
const COS_ANGLE: f32 = 0.9961947; // Five degrees between rays to the splat.

/// Mode for [`FusedRefineStatsOps::observe_votes_fused`]:
/// - `0`: growth vote (`visible > 0 && opacity >= OPACITY && signal > threshold`)
/// - `1`: weak-view vote with dense `[N]` gradient (`visible > 0 && opacity < OPACITY && grad > GRAD_EPS`)
/// - `2`: weak-view vote with compact `[V+1]` gradient indexed via `inv`
pub const MODE_GROWTH: u32 = 0;
pub const MODE_WEAK_DENSE: u32 = 1;
pub const MODE_WEAK_COMPACT: u32 = 2;

#[burn::backend::backend_extension(Cube, Fusion)]
pub trait FusedRefineStatsOps: Backend {
    /// Updates `[N, 8]` vote state in place for voting splats only.
    #[allow(clippy::too_many_arguments)]
    #[fusion(meta = observe_votes_meta)]
    fn observe_votes_fused(
        state: FloatTensor<Self>,
        transforms: FloatTensor<Self>,
        signal: FloatTensor<Self>,
        inv: IntTensor<Self>,
        visible: FloatTensor<Self>,
        opacity: FloatTensor<Self>,
        camera: [f32; 3],
        threshold: f32,
        mode: u32,
    ) -> FloatTensor<Self>;

    /// Updates all 7 `[N]` per-splat refinement stat accumulators in place in one pass.
    #[allow(clippy::too_many_arguments)]
    #[fusion(meta = gather_stats_meta)]
    fn gather_stats_fused(
        refine_weight_norm: FloatTensor<Self>,
        refine_weight_sum: FloatTensor<Self>,
        visible_views: FloatTensor<Self>,
        vis_weight: FloatTensor<Self>,
        max_screen_size: FloatTensor<Self>,
        max_vis_weight: FloatTensor<Self>,
        global_peak_weight: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        visible: FloatTensor<Self>,
        max_radius: FloatTensor<Self>,
        peak_weight: FloatTensor<Self>,
        new_view: bool,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    );
}

#[allow(clippy::too_many_arguments)]
fn observe_votes_meta(
    state: &TensorSpec,
    _transforms: &TensorSpec,
    _signal: &TensorSpec,
    _inv: &TensorSpec,
    _visible: &TensorSpec,
    _opacity: &TensorSpec,
    _camera: &[f32; 3],
    _threshold: &f32,
    _mode: &u32,
) -> TensorSpec {
    state.clone()
}

#[allow(clippy::too_many_arguments)]
fn gather_stats_meta(
    refine_weight_norm: &TensorSpec,
    refine_weight_sum: &TensorSpec,
    visible_views: &TensorSpec,
    vis_weight: &TensorSpec,
    max_screen_size: &TensorSpec,
    max_vis_weight: &TensorSpec,
    global_peak_weight: &TensorSpec,
    _weight: &TensorSpec,
    _visible: &TensorSpec,
    _max_radius: &TensorSpec,
    _peak_weight: &TensorSpec,
    _new_view: &bool,
) -> (
    TensorSpec,
    TensorSpec,
    TensorSpec,
    TensorSpec,
    TensorSpec,
    TensorSpec,
    TensorSpec,
) {
    (
        refine_weight_norm.clone(),
        refine_weight_sum.clone(),
        visible_views.clone(),
        vis_weight.clone(),
        max_screen_size.clone(),
        max_vis_weight.clone(),
        global_peak_weight.clone(),
    )
}

fn writable(t: CubeTensor) -> CubeTensor {
    let t = into_contiguous(t);
    if t.can_mut() { t } else { t.copy() }
}

mod kernels {
    use super::{COS_ANGLE, GRAD_EPS, MODE_GROWTH, MODE_WEAK_COMPACT, OPACITY};
    use crate::gpu::is_finite_f32;
    use burn::cubecl;
    use burn::cubecl::{cube, prelude::*};

    #[cube(launch, launch_unchecked)]
    #[allow(clippy::too_many_arguments)]
    pub fn observe_votes_kernel(
        state: &mut Tensor<f32>,
        transforms: &Tensor<f32>,
        signal: &Tensor<f32>,
        inv: &Tensor<u32>,
        visible: &Tensor<f32>,
        opacity: &Tensor<f32>,
        cam_x: f32,
        cam_y: f32,
        cam_z: f32,
        threshold: f32,
        n: u32,
        #[comptime] mean_stride: u32,
        #[comptime] mode: u32,
    ) {
        let i = ABSOLUTE_POS as u32;
        if i >= n {
            terminate!();
        }
        let vis = visible[i as usize];
        if !(vis > 0.0f32) {
            terminate!();
        }
        let op = opacity[i as usize];
        if !is_finite_f32(op) {
            terminate!();
        }
        if comptime![mode == MODE_GROWTH] {
            if op < OPACITY {
                terminate!();
            }
            let s = signal[i as usize];
            if !(is_finite_f32(s) && s > threshold) {
                terminate!();
            }
        } else {
            if op >= OPACITY {
                terminate!();
            }
            let g = if comptime![mode == MODE_WEAK_COMPACT] {
                signal[inv[i as usize] as usize]
            } else {
                signal[i as usize]
            };
            if !(is_finite_f32(g) && g > GRAD_EPS) {
                terminate!();
            }
        }

        // Only voting splats (<1% of N) touch transforms and the [N, 8] state buffer.
        let mb = (i * mean_stride) as usize;
        let mx = transforms[mb];
        let my = transforms[mb + 1];
        let mz = transforms[mb + 2];
        let rx = mx - cam_x;
        let ry = my - cam_y;
        let rz = mz - cam_z;
        let dist = f32::sqrt(rx * rx + ry * ry + rz * rz);
        if !(dist > 1.0e-6f32) {
            terminate!();
        }
        let inv_d = 1.0f32 / dist;
        let dx = rx * inv_d;
        let dy = ry * inv_d;
        let dz = rz * inv_d;

        let sb = (i * 8u32) as usize;
        let count = state[sb];
        state[sb + 1] = state[sb + 1] + 1.0f32;
        if count >= 3.0f32 {
            terminate!();
        }

        let mut sep = true;
        if count >= 1.0f32 {
            let fx = mx - state[sb + 2];
            let fy = my - state[sb + 3];
            let fz = mz - state[sb + 4];
            let fd = f32::sqrt(fx * fx + fy * fy + fz * fz);
            let fdot = (fx * dx + fy * dy + fz * dz) / max(fd, 1.0e-6f32);
            sep = fd > 1.0e-6f32 && fdot < COS_ANGLE;
        }
        if sep && count >= 2.0f32 {
            let sx = mx - state[sb + 5];
            let sy = my - state[sb + 6];
            let sz = mz - state[sb + 7];
            let sd = f32::sqrt(sx * sx + sy * sy + sz * sz);
            let sdot = (sx * dx + sy * dy + sz * dz) / max(sd, 1.0e-6f32);
            sep = sd > 1.0e-6f32 && sdot < COS_ANGLE;
        }
        if sep {
            if count == 0.0f32 {
                state[sb + 2] = cam_x;
                state[sb + 3] = cam_y;
                state[sb + 4] = cam_z;
            } else if count == 1.0f32 {
                state[sb + 5] = cam_x;
                state[sb + 6] = cam_y;
                state[sb + 7] = cam_z;
            }
            state[sb] = count + 1.0f32;
        }
    }

    // One kernel on the desktop; two here, because WebGPU guarantees browsers only
    // 10 storage buffers per kernel.
    #[cube(launch, launch_unchecked)]
    #[allow(clippy::too_many_arguments)]
    pub fn gather_refine_weight_kernel(
        refine_weight_norm: &mut Tensor<f32>,
        refine_weight_sum: &mut Tensor<f32>,
        visible_views: &mut Tensor<f32>,
        weight: &Tensor<f32>,
        visible: &Tensor<f32>,
        n: u32,
    ) {
        let i = ABSOLUTE_POS as u32;
        if i >= n {
            terminate!();
        }
        let idx = i as usize;
        let v = visible[idx];
        if !(is_finite_f32(v) && v > 0.0f32) {
            terminate!();
        }
        let w = weight[idx];
        if is_finite_f32(w) && w >= 0.0f32 {
            visible_views[idx] = visible_views[idx] + 1.0f32;
            refine_weight_sum[idx] = refine_weight_sum[idx] + w;
            let prev_n = refine_weight_norm[idx];
            if w > prev_n {
                refine_weight_norm[idx] = w;
            }
        }
    }

    #[cube(launch, launch_unchecked)]
    #[allow(clippy::too_many_arguments)]
    pub fn gather_stats_kernel(
        vis_weight: &mut Tensor<f32>,
        max_screen_size: &mut Tensor<f32>,
        max_vis_weight: &mut Tensor<f32>,
        global_peak_weight: &mut Tensor<f32>,
        visible: &Tensor<f32>,
        max_radius: &Tensor<f32>,
        peak_weight: &Tensor<f32>,
        n: u32,
    ) {
        let i = ABSOLUTE_POS as u32;
        if i >= n {
            terminate!();
        }
        let idx = i as usize;
        let v = visible[idx];
        let r = max_radius[idx];
        let p = peak_weight[idx];
        let v_pos = is_finite_f32(v) && v > 0.0f32;
        let r_pos = r > 0.0f32;
        let p_pos = is_finite_f32(p) && p > 0.0f32;
        if !v_pos && !r_pos && !p_pos {
            terminate!();
        }
        if v_pos {
            vis_weight[idx] = vis_weight[idx] + v;
        }
        if r_pos {
            let prev_r = max_screen_size[idx];
            if r > prev_r {
                max_screen_size[idx] = r;
            }
        }
        if p_pos {
            let cp = min(p, 1.0f32);
            let prev_m = max_vis_weight[idx];
            if cp > prev_m {
                max_vis_weight[idx] = cp;
            }
            let prev_g = global_peak_weight[idx];
            if cp > prev_g {
                global_peak_weight[idx] = cp;
            }
        }
    }
}

impl FusedRefineStatsOps for CubeBackend {
    fn observe_votes_fused(
        state: FloatTensor<Self>,
        transforms: FloatTensor<Self>,
        signal: FloatTensor<Self>,
        inv: IntTensor<Self>,
        visible: FloatTensor<Self>,
        opacity: FloatTensor<Self>,
        camera: [f32; 3],
        threshold: f32,
        mode: u32,
    ) -> FloatTensor<Self> {
        use burn::cubecl::{CubeDim, calculate_cube_count_elemwise};
        let n = state.shape().as_slice()[0];
        let mean_stride = transforms.shape().as_slice()[1] as u32;
        assert!(mean_stride == 3 || mean_stride == 10);
        assert_eq!(state.shape().as_slice(), &[n, 8]);
        assert_eq!(visible.shape().num_elements(), n);
        assert_eq!(opacity.shape().num_elements(), n);
        let state = writable(state);
        let transforms = into_contiguous(transforms);
        let signal = into_contiguous(signal);
        let inv = into_contiguous(inv);
        let visible = into_contiguous(visible);
        let opacity = into_contiguous(opacity);
        if n > 0 {
            let client = &state.client;
            let dim = CubeDim::new_1d(256);
            let count = calculate_cube_count_elemwise(client, n, dim);
            macro_rules! launch_obs {
                ($stride:expr, $mode:expr) => {
                    crate::gpu::launch_kernel!(kernels::observe_votes_kernel, [],
                        client,
                        count,
                        dim,
                        state.clone().into_tensor_arg(),
                        transforms.into_tensor_arg(),
                        signal.into_tensor_arg(),
                        inv.into_tensor_arg(),
                        visible.into_tensor_arg(),
                        opacity.into_tensor_arg(),
                        camera[0],
                        camera[1],
                        camera[2],
                        threshold,
                        n as u32,
                        $stride,
                        $mode,
                    )
                };
            }
            match (mean_stride, mode) {
                (10, MODE_GROWTH) => launch_obs!(10u32, MODE_GROWTH),
                (10, MODE_WEAK_COMPACT) => launch_obs!(10u32, MODE_WEAK_COMPACT),
                (10, _) => launch_obs!(10u32, MODE_WEAK_DENSE),
                (_, MODE_GROWTH) => launch_obs!(3u32, MODE_GROWTH),
                (_, MODE_WEAK_COMPACT) => launch_obs!(3u32, MODE_WEAK_COMPACT),
                (_, _) => launch_obs!(3u32, MODE_WEAK_DENSE),
            }
        }
        state
    }

    #[allow(clippy::too_many_arguments)]
    fn gather_stats_fused(
        refine_weight_norm: FloatTensor<Self>,
        refine_weight_sum: FloatTensor<Self>,
        visible_views: FloatTensor<Self>,
        vis_weight: FloatTensor<Self>,
        max_screen_size: FloatTensor<Self>,
        max_vis_weight: FloatTensor<Self>,
        global_peak_weight: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        visible: FloatTensor<Self>,
        max_radius: FloatTensor<Self>,
        peak_weight: FloatTensor<Self>,
        new_view: bool,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    ) {
        use burn::cubecl::{CubeDim, calculate_cube_count_elemwise};
        let n = refine_weight_norm.shape().num_elements();
        let refine_weight_norm = writable(refine_weight_norm);
        let refine_weight_sum = writable(refine_weight_sum);
        let visible_views = writable(visible_views);
        let vis_weight = writable(vis_weight);
        let max_screen_size = writable(max_screen_size);
        let max_vis_weight = writable(max_vis_weight);
        let global_peak_weight = writable(global_peak_weight);
        let weight = into_contiguous(weight);
        let visible = into_contiguous(visible);
        let max_radius = into_contiguous(max_radius);
        let peak_weight = into_contiguous(peak_weight);
        if n > 0 {
            let client = &refine_weight_norm.client;
            let dim = CubeDim::new_1d(256);
            let count = calculate_cube_count_elemwise(client, n, dim);
            if new_view {
                crate::gpu::launch_kernel!(kernels::gather_refine_weight_kernel, [],
                    client,
                    count.clone(),
                    dim,
                    refine_weight_norm.clone().into_tensor_arg(),
                    refine_weight_sum.clone().into_tensor_arg(),
                    visible_views.clone().into_tensor_arg(),
                    weight.into_tensor_arg(),
                    visible.clone().into_tensor_arg(),
                    n as u32,
                );
            }
            crate::gpu::launch_kernel!(kernels::gather_stats_kernel, [],
                client,
                count,
                dim,
                vis_weight.clone().into_tensor_arg(),
                max_screen_size.clone().into_tensor_arg(),
                max_vis_weight.clone().into_tensor_arg(),
                global_peak_weight.clone().into_tensor_arg(),
                visible.into_tensor_arg(),
                max_radius.into_tensor_arg(),
                peak_weight.into_tensor_arg(),
                n as u32,
            );
        }
        (
            refine_weight_norm,
            refine_weight_sum,
            visible_views,
            vis_weight,
            max_screen_size,
            max_vis_weight,
            global_peak_weight,
        )
    }
}

/// Fused in-place growth vote observation (`[N, 8]` state).
pub(crate) fn observe_growth_fused(
    state: Option<Tensor<2>>,
    transforms: Tensor<2>,
    camera: glam::Vec3,
    score: Tensor<1>,
    visible: Tensor<1>,
    opacity: Tensor<1>,
    threshold: f32,
) -> Tensor<2> {
    let n = transforms.dims()[0];
    let device = transforms.device();
    let state = state.unwrap_or_else(|| Tensor::zeros([n, 8], &device));
    let dummy_inv = Tensor::<1, Int>::zeros([1], &device);
    Tensor::from_dispatch(
        <burn::backend::Dispatch as FusedRefineStatsOps>::observe_votes_fused(
            state.into_dispatch(),
            transforms.into_dispatch(),
            score.into_dispatch(),
            dummy_inv.into_dispatch(),
            visible.into_dispatch(),
            opacity.into_dispatch(),
            camera.to_array(),
            threshold,
            MODE_GROWTH,
        ),
    )
}

/// Fused in-place weak-view observation (`[N, 8]` state), supporting both dense and compact gradients.
#[allow(clippy::too_many_arguments)]
pub(crate) fn observe_weak_fused(
    state: Option<Tensor<2>>,
    transforms: Tensor<2>,
    camera: glam::Vec3,
    opacity: Tensor<1>,
    visible: Tensor<1>,
    gradient: Tensor<1>,
    compact_from_global: Option<Tensor<1, Int>>,
) -> Tensor<2> {
    let n = transforms.dims()[0];
    let device = transforms.device();
    let state = state.unwrap_or_else(|| Tensor::zeros([n, 8], &device));
    let (inv, mode) = match compact_from_global {
        Some(inv) => (inv, MODE_WEAK_COMPACT),
        None => (Tensor::<1, Int>::zeros([1], &device), MODE_WEAK_DENSE),
    };
    Tensor::from_dispatch(
        <burn::backend::Dispatch as FusedRefineStatsOps>::observe_votes_fused(
            state.into_dispatch(),
            transforms.into_dispatch(),
            gradient.into_dispatch(),
            inv.into_dispatch(),
            visible.into_dispatch(),
            opacity.into_dispatch(),
            camera.to_array(),
            0.0,
            mode,
        ),
    )
}

/// Fused in-place update of all 7 `[N]` per-splat refinement stat accumulators.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn gather_stats_fused(
    refine_weight_norm: Tensor<1>,
    refine_weight_sum: Tensor<1>,
    visible_views: Tensor<1>,
    vis_weight: Tensor<1>,
    max_screen_size: Tensor<1>,
    max_vis_weight: Tensor<1>,
    global_peak_weight: Tensor<1>,
    weight: Tensor<1>,
    visible: Tensor<1>,
    max_radius: Tensor<1>,
    peak_weight: Tensor<1>,
    new_view: bool,
) -> (
    Tensor<1>,
    Tensor<1>,
    Tensor<1>,
    Tensor<1>,
    Tensor<1>,
    Tensor<1>,
    Tensor<1>,
) {
    let (rwn, rws, vv, vw, mss, mvw, gpw) =
        <burn::backend::Dispatch as FusedRefineStatsOps>::gather_stats_fused(
            refine_weight_norm.into_dispatch(),
            refine_weight_sum.into_dispatch(),
            visible_views.into_dispatch(),
            vis_weight.into_dispatch(),
            max_screen_size.into_dispatch(),
            max_vis_weight.into_dispatch(),
            global_peak_weight.into_dispatch(),
            weight.into_dispatch(),
            visible.into_dispatch(),
            max_radius.into_dispatch(),
            peak_weight.into_dispatch(),
            new_view,
        );
    (
        Tensor::from_dispatch(rwn),
        Tensor::from_dispatch(rws),
        Tensor::from_dispatch(vv),
        Tensor::from_dispatch(vw),
        Tensor::from_dispatch(mss),
        Tensor::from_dispatch(mvw),
        Tensor::from_dispatch(gpw),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::refinement::{statistics::RefineRecord, weak_views};
    use burn::tensor::{Device, TensorData};

    async fn read<const D: usize>(t: Tensor<D>) -> Vec<f32> {
        t.into_data_async()
            .await
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap()
    }

    #[tokio::test]
    async fn fused_stats_match_reference_ops() {
        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        let n = 8usize;
        let means_raw: Vec<f32> = (0..n)
            .flat_map(|i| [i as f32 * 0.25 - 0.5, (i as f32) * 0.1, 2.0])
            .collect();
        let transforms_raw: Vec<f32> = (0..n)
            .flat_map(|i| {
                let m = &means_raw[i * 3..i * 3 + 3];
                [m[0], m[1], m[2], 1.0, 0.0, 0.0, 0.0, -2.0, -2.0, -2.0]
            })
            .collect();
        let means = Tensor::<2>::from_data(TensorData::new(means_raw, [n, 3]), &d);
        let transforms = Tensor::<2>::from_data(TensorData::new(transforms_raw, [n, 10]), &d);
        let opacity = Tensor::<1>::from_floats(
            [0.04, 0.05, 0.5, 0.03, 0.02, 0.8, f32::NAN, 0.04].as_slice(),
            &d,
        );
        let visible = Tensor::<1>::from_floats(
            [1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0].as_slice(),
            &d,
        );
        let score = Tensor::<1>::from_floats(
            [2.0, 2.0, 1.5, 5.0, 0.5, f32::NAN, 3.0, 2.0].as_slice(),
            &d,
        );
        let grad_dense = Tensor::<1>::from_floats(
            [1e-4, 1e-4, 1e-4, 1e-4, 0.0, 1e-4, 1e-4, f32::NAN].as_slice(),
            &d,
        );
        // Compact layout: row 0 = 0.0, rows 1..=n mirror grad_dense for visible rows.
        let mut grad_compact_v = vec![0.0f32];
        let mut inv_v = vec![0u32; n];
        let gd = read(grad_dense.clone()).await;
        for i in 0..n {
            if i != 3 {
                inv_v[i] = grad_compact_v.len() as u32;
                grad_compact_v.push(gd[i]);
            }
        }
        let grad_compact = Tensor::<1>::from_floats(grad_compact_v.as_slice(), &d);
        let inv = Tensor::<1, Int>::from_data(TensorData::new(inv_v, [n]), &d);

        // Compare growth_views and weak_views across 4 cameras (including near-duplicate angle).
        let cameras = [
            glam::vec3(0.0, 0.0, 0.0),
            glam::vec3(0.01, 0.0, 0.0),
            glam::vec3(0.6, 0.0, 0.0),
            glam::vec3(-0.6, 0.2, 0.0),
        ];
        let mut ref_rec = RefineRecord::new(n as u32, &d);
        let mut ref_weak = None;
        let mut fused_growth = None;
        let mut fused_weak = None;
        for cam in cameras {
            ref_rec.observe_growth(means.clone(), cam, score.clone(), visible.clone(), opacity.clone(), 1.0);
            ref_weak = Some(weak_views::observe(
                ref_weak,
                means.clone(),
                cam,
                opacity.clone(),
                visible.clone(),
                grad_dense.clone(),
            ));
            fused_growth = Some(observe_growth_fused(
                fused_growth,
                transforms.clone(),
                cam,
                score.clone(),
                visible.clone(),
                opacity.clone(),
                1.0,
            ));
            fused_weak = Some(observe_weak_fused(
                fused_weak,
                transforms.clone(),
                cam,
                opacity.clone(),
                visible.clone(),
                grad_compact.clone(),
                Some(inv.clone()),
            ));
        }
        assert_eq!(
            read(ref_rec.growth_views.unwrap()).await,
            read(fused_growth.unwrap()).await,
            "growth_views mismatch"
        );
        assert_eq!(
            read(ref_weak.unwrap()).await,
            read(fused_weak.unwrap()).await,
            "weak_views mismatch"
        );

        // Compare gather_stats + peak_weight + global_peak_weight (new view + repeat view).
        let mut r_ref = RefineRecord::new(n as u32, &d);
        let mut gpw_ref: Option<Tensor<1>> = None;
        let mut rwn = Tensor::<1>::zeros([n], &d);
        let mut rws = Tensor::<1>::zeros([n], &d);
        let mut vv = Tensor::<1>::zeros([n], &d);
        let mut vw = Tensor::<1>::zeros([n], &d);
        let mut mss = Tensor::<1>::zeros([n], &d);
        let mut mvw = Tensor::<1>::zeros([n], &d);
        let mut gpw = Tensor::<1>::zeros([n], &d);
        let rad = Tensor::<1>::from_floats([0.1, 0.2, 0.0, 0.3, 0.0, 0.4, 0.0, 0.05].as_slice(), &d);
        let peak = Tensor::<1>::from_floats([0.5, 1.5, 0.0, f32::NAN, 0.2, 0.8, 0.0, 0.1].as_slice(), &d);
        for (view_name, new_view) in [("v0", true), ("v0", false), ("v1", true)] {
            r_ref.gather_stats(score.clone(), visible.clone(), rad.clone(), view_name);
            r_ref.observe_peak_weight(peak.clone());
            let clean = peak.clone().mask_fill(peak.clone().is_finite().bool_not(), 0.0).clamp(0.0, 1.0);
            gpw_ref = Some(match gpw_ref.take() {
                Some(prev) => clean.max_pair(prev),
                None => clean,
            });
            (rwn, rws, vv, vw, mss, mvw, gpw) = gather_stats_fused(
                rwn,
                rws,
                vv,
                vw,
                mss,
                mvw,
                gpw,
                score.clone(),
                visible.clone(),
                rad.clone(),
                peak.clone(),
                new_view,
            );
        }
        assert_eq!(read(r_ref.refine_weight_norm).await, read(rwn).await);
        assert_eq!(read(r_ref.refine_weight_sum).await, read(rws).await);
        assert_eq!(read(r_ref.visible_views.unwrap()).await, read(vv).await);
        assert_eq!(read(r_ref.vis_weight).await, read(vw).await);
        assert_eq!(read(r_ref.max_screen_size).await, read(mss).await);
        assert_eq!(read(r_ref.max_vis_weight.unwrap()).await, read(mvw).await);
        assert_eq!(read(gpw_ref.unwrap()).await, read(gpw).await);
    }
}
