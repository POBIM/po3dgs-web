// SPDX-License-Identifier: Apache-2.0
// Modified by POSplats; see NOTICE.
//! Project & cull pass.
//!
//! `project_forward` is the sole visibility gate. Guards are positive-
//! phrased so NaN reliably fails them (NaN comparisons are unordered).
//! Finite out-of-distribution values pass; calc_cov2d clamps overflow
//! internally.

use super::helpers::{
    apply_scale_floor, compensate_cov2d, compute_bbox_extent, count_contributing_tiles,
    get_tile_bbox, is_finite_f32, read_mean_viewspace, read_quat_unorm, read_scale, sigmoid,
};
use super::types::ProjectUniforms;
use super::unscented::{Projection, project_gaussian};
use crate::rendering::kernels::camera_model::CameraModel;
use burn::cubecl;
use burn::cubecl::cube;
use burn::cubecl::prelude::*;

pub const WG_SIZE: u32 = 256;

#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn project_forward_kernel(
    active_tiles: &Tensor<u32>,
    transforms: &Tensor<f32>,
    raw_opacities: &Tensor<f32>,
    min_scale: &Tensor<f32>,
    global_from_compact_gid: &mut Tensor<u32>,
    compact_from_global: &mut Tensor<u32>,
    opacities: &mut Tensor<f32>,
    depths: &mut Tensor<f32>,
    num_visible: &mut Tensor<Atomic<u32>>,
    intersect_counts: &mut Tensor<u32>,
    num_intersections: &mut Tensor<Atomic<u32>>,
    max_radius: &mut Tensor<f32>,
    u: ProjectUniforms,
    #[comptime] tile_mask: bool,
    #[comptime] mip_splatting: bool,
    #[comptime] has_min_scale: bool,
    #[comptime] camera_model: CameraModel,
    #[comptime] distance_depth: bool,
    #[comptime] projection: Projection,
    #[comptime] normalized: bool,
) {
    let global_gid = ABSOLUTE_POS as u32;
    if global_gid >= u.total_splats {
        terminate!();
    }

    // Defaults for culled splats: the backward's zero gradient row and a
    // zero opacity. Visible splats overwrite both further down.
    compact_from_global[global_gid as usize] = 0u32;
    opacities[global_gid as usize] = 0.0f32;

    // means(3) + quats(4) + log_scales(3)
    let base = (global_gid * 10u32) as usize;

    let mean_c = read_mean_viewspace(transforms, base, u);
    if !(mean_c.is_finite() && mean_c.z() <= 1.0e10f32) {
        terminate!();
    }
    match camera_model {
        CameraModel::Pinhole => {
            if mean_c.z() < 0.01f32 {
                terminate!();
            }
        }
        CameraModel::KannalaBrandt4(_)
        | CameraModel::RadialTangential8(_)
        | CameraModel::ThinPrismFisheye(_) => {
            let r = f32::sqrt(mean_c.x() * mean_c.x() + mean_c.y() * mean_c.y());
            let theta = r.atan2(mean_c.z());
            if theta > u.half_max_render_fov {
                terminate!();
            }
        }
    }

    let scale = read_scale(transforms, base);
    if !scale.is_finite() {
        terminate!();
    }

    let quat_unorm = read_quat_unorm(transforms, base);
    let qnorm_sq = quat_unorm.dot(quat_unorm);
    if !(qnorm_sq >= 1.0e-6f32 && is_finite_f32(qnorm_sq)) {
        terminate!();
    }

    let raw_opac = raw_opacities[global_gid as usize];
    if !is_finite_f32(raw_opac) {
        terminate!();
    }

    let quat = quat_unorm.normalize();

    // Mip-Splatting 3D filter, folded in here rather than on the host so
    // the raw params stay the kernel inputs.
    let floor = apply_scale_floor(
        scale,
        sigmoid(raw_opac),
        min_scale,
        global_gid,
        has_min_scale,
    );
    // Per-splat opacity with the floor folded in, for the trainer's noise gate.
    opacities[global_gid as usize] = floor.opac;

    let gauss2d = project_gaussian(floor.scale, quat, mean_c, u, camera_model, projection);
    // UT only: a sigma point outside the model's valid angles is culled like
    // the mean would be.
    if !gauss2d.valid {
        terminate!();
    }
    let (cov, filter_comp) = if comptime![projection.eval3d()] {
        let (bounds, _) = compensate_cov2d(gauss2d.cov.scale(2.0f32), false);
        (bounds, 1.0f32)
    } else { compensate_cov2d(gauss2d.cov, mip_splatting) };
    let opac = floor.opac * filter_comp;

    if !cov.is_finite() {
        terminate!();
    }

    let mean2d_x = gauss2d.xy.x();
    let mean2d_y = gauss2d.xy.y();

    let opacity_visible = if comptime![normalized] { opac > 0.0f32 } else { opac >= 1.0f32 / 255.0f32 };
    if !opacity_visible {
        terminate!();
    }

    let power_threshold = if comptime![normalized] { f32::cast_from(4.0f32) } else { f32::ln(opac * 255.0f32) };
    let conic = cov.inverse();
    let (ex, ey) = compute_bbox_extent(conic, power_threshold);
    if !(ex >= 0.0f32 && ey >= 0.0f32) {
        terminate!();
    }

    let img_w_f = u.img_w as f32;
    let img_h_f = u.img_h as f32;
    let on_screen = mean2d_x + ex > 0.0f32
        && mean2d_x - ex < img_w_f
        && mean2d_y + ey > 0.0f32
        && mean2d_y - ey < img_h_f;
    if !on_screen {
        terminate!();
    }
    // Display only: a pinhole splat centred off screen whose footprint spans more
    // than half the frame. The EWA Jacobian is extrapolated there (clamped at the
    // guard band); in a wide view (a fisheye's focal length, ~120 degrees) such
    // splats just past the edge, the ceiling over the camera, swelled into a
    // haze over the whole frame. Training never takes this branch.
    if comptime![normalized] {
        if let CameraModel::Pinhole = camera_model {
            let off_screen = mean2d_x < 0.0f32 || mean2d_x > img_w_f || mean2d_y < 0.0f32 || mean2d_y > img_h_f;
            if off_screen && (ex > 0.5f32 * img_w_f || ey > 0.5f32 * img_h_f) {
                terminate!();
            }
        }
    }

    let bb = get_tile_bbox(mean2d_x, mean2d_y, ex, ey, u.tile_bw, u.tile_bh);
    let num_tiles_hit = count_contributing_tiles(
        bb,
        mean2d_x,
        mean2d_y,
        conic,
        power_threshold,
        active_tiles,
        u.tile_bw,
        tile_mask,
    );
    if num_tiles_hit == 0u32 {
        terminate!();
    }

    intersect_counts[global_gid as usize] = num_tiles_hit;
    Atomic::fetch_add(&num_intersections[0], num_tiles_hit);

    // Screen-space radius (pixels) for the small-splat prior.
    max_radius[global_gid as usize] = f32::max(ex / img_w_f, ey / img_h_f);

    let write_id = Atomic::fetch_add(&num_visible[0], 1u32);
    global_from_compact_gid[write_id as usize] = global_gid;
    // Sort key; see `rendering::depth_key` for why fisheye lenses use distance.
    depths[write_id as usize] = if comptime![distance_depth] { mean_c.length() } else { mean_c.z() };
}

/// WebGPU-portable project & cull kernel using 7 tensor bindings (+1 CubeCL info = 8 storage buffers).
/// `raw_counts[0]` accumulates `num_visible`; `raw_counts[1]` accumulates `num_intersections`.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn project_forward_web_kernel(
    transforms: &Tensor<f32>,
    raw_opacities: &Tensor<f32>,
    global_from_compact_gid: &mut Tensor<u32>,
    compact_from_global: &mut Tensor<u32>,
    depths: &mut Tensor<f32>,
    intersect_counts: &mut Tensor<u32>,
    raw_counts: &mut Tensor<Atomic<u32>>,
    u: ProjectUniforms,
    #[comptime] mip_splatting: bool,
    #[comptime] camera_model: CameraModel,
    #[comptime] distance_depth: bool,
    #[comptime] projection: Projection,
    #[comptime] normalized: bool,
) {
    let global_gid = ABSOLUTE_POS as u32;
    if global_gid >= u.total_splats {
        terminate!();
    }

    compact_from_global[global_gid as usize] = 0u32;

    let base = (global_gid * 10u32) as usize;
    let mean_c = read_mean_viewspace(transforms, base, u);
    if !(mean_c.is_finite() && mean_c.z() <= 1.0e10f32) {
        terminate!();
    }
    match camera_model {
        CameraModel::Pinhole => {
            if mean_c.z() < 0.01f32 {
                terminate!();
            }
        }
        CameraModel::KannalaBrandt4(_)
        | CameraModel::RadialTangential8(_)
        | CameraModel::ThinPrismFisheye(_) => {
            let r = f32::sqrt(mean_c.x() * mean_c.x() + mean_c.y() * mean_c.y());
            let theta = r.atan2(mean_c.z());
            if theta > u.half_max_render_fov {
                terminate!();
            }
        }
    }

    let scale = read_scale(transforms, base);
    if !scale.is_finite() {
        terminate!();
    }

    let quat_unorm = read_quat_unorm(transforms, base);
    let qnorm_sq = quat_unorm.dot(quat_unorm);
    if !(qnorm_sq >= 1.0e-6f32 && is_finite_f32(qnorm_sq)) {
        terminate!();
    }

    let raw_opac = raw_opacities[global_gid as usize];
    if !is_finite_f32(raw_opac) {
        terminate!();
    }

    let quat = quat_unorm.normalize();
    let opac_sig = sigmoid(raw_opac);

    let gauss2d = project_gaussian(scale, quat, mean_c, u, camera_model, projection);
    if !gauss2d.valid {
        terminate!();
    }
    let (cov, filter_comp) = if comptime![projection.eval3d()] {
        let (bounds, _) = compensate_cov2d(gauss2d.cov.scale(2.0f32), false);
        (bounds, 1.0f32)
    } else {
        compensate_cov2d(gauss2d.cov, mip_splatting)
    };
    let opac = opac_sig * filter_comp;
    if !cov.is_finite() {
        terminate!();
    }

    let mean2d_x = gauss2d.xy.x();
    let mean2d_y = gauss2d.xy.y();
    let opacity_visible = if comptime![normalized] {
        opac > 0.0f32
    } else {
        opac >= 1.0f32 / 255.0f32
    };
    if !opacity_visible {
        terminate!();
    }

    let power_threshold = if comptime![normalized] {
        f32::cast_from(4.0f32)
    } else {
        f32::ln(opac * 255.0f32)
    };
    let conic = cov.inverse();
    let (ex, ey) = compute_bbox_extent(conic, power_threshold);
    if !(ex >= 0.0f32 && ey >= 0.0f32) {
        terminate!();
    }

    let img_w_f = u.img_w as f32;
    let img_h_f = u.img_h as f32;
    let on_screen = mean2d_x + ex > 0.0f32
        && mean2d_x - ex < img_w_f
        && mean2d_y + ey > 0.0f32
        && mean2d_y - ey < img_h_f;
    if !on_screen {
        terminate!();
    }

    let bb = get_tile_bbox(mean2d_x, mean2d_y, ex, ey, u.tile_bw, u.tile_bh);
    let num_tiles_hit = crate::gpu::kernels::render::helpers::count_contributing_tiles_unmasked(
        bb,
        mean2d_x,
        mean2d_y,
        conic,
        power_threshold,
    );
    if num_tiles_hit == 0u32 {
        terminate!();
    }

    intersect_counts[global_gid as usize] = num_tiles_hit;
    Atomic::fetch_add(&raw_counts[1usize], num_tiles_hit);

    let write_id = Atomic::fetch_add(&raw_counts[0usize], 1u32);
    global_from_compact_gid[write_id as usize] = global_gid;
    depths[write_id as usize] = if comptime![distance_depth] {
        mean_c.length()
    } else {
        mean_c.z()
    };
}
