// SPDX-License-Identifier: Apache-2.0
// Modified by POSplats; see NOTICE.
//! Compute projected splat data for visible gaussians. PF already
//! culled non-finite-cov2d splats so this kernel trusts `calc_cov2d`.

use super::helpers::{
    apply_scale_floor, compensate_cov2d, is_finite_f32, read_quat_unorm, read_scale, sigmoid,
    world_to_cam, write_projected_splat,
};
use super::sh::{num_sh_coeffs, sh_coeffs_to_color};
use super::types::{ProjectUniforms, Splat, Vec3A};
use super::unscented::{Projection, project_gaussian};
use crate::rendering::kernels::camera_model::CameraModel;
use burn::cubecl;
use burn::cubecl::cube;
use burn::cubecl::prelude::*;

pub const WG_SIZE: u32 = 256;

// The `#[cube]` macro's terminal `write_projected_splat(...)` call expands to
// `expr();` plus a trailing `()` placeholder, which trips
// `semicolon_if_nothing_returned`. False positive — the macro already provides
// the semicolon. Silence here rather than in the kernel body.
#[allow(clippy::semicolon_if_nothing_returned)]
#[cube(launch)]
pub fn project_visible_kernel(
    transforms: &Tensor<f32>,
    coeffs: &Tensor<f32>,
    raw_opacities: &Tensor<f32>,
    min_scale: &Tensor<f32>,
    counts: &Tensor<u32>,
    global_from_compact_gid: &Tensor<u32>,
    compact_from_global: &mut Tensor<u32>,
    projected: &mut Tensor<f32>,
    u: ProjectUniforms,
    #[comptime] mip_splatting: bool,
    #[comptime] has_min_scale: bool,
    #[comptime] sh_degree: u32,
    #[comptime] sh_eval_degree: u32,
    #[comptime] camera_model: CameraModel,
    #[comptime] projection: Projection,
) {
    let compact_gid = ABSOLUTE_POS as u32;
    if compact_gid >= counts[0usize] {
        terminate!();
    }

    let global_gid = global_from_compact_gid[compact_gid as usize];
    // Inverse map so the backward's compact gradients can be gathered per
    // global splat. Offset by one: row 0 of those buffers is the zero row
    // that culled splats point at.
    compact_from_global[global_gid as usize] = compact_gid + 1u32;

    // means(3) + quats(4) + log_scales(3)
    let base = (global_gid * 10u32) as usize;
    let mean = Vec3A::new(transforms[base], transforms[base + 1], transforms[base + 2]);
    let scale = read_scale(transforms, base);
    let quat_unorm = read_quat_unorm(transforms, base);
    let quat = quat_unorm.normalize();

    let opac_sig = sigmoid(raw_opacities[global_gid as usize]);
    let floor = apply_scale_floor(scale, opac_sig, min_scale, global_gid, has_min_scale);

    let mean_c = world_to_cam(mean, u);
    let gauss2d = project_gaussian(floor.scale, quat, mean_c, u, camera_model, projection);
    let (cov, filter_comp) = if comptime![projection.eval3d()] {
        let (bounds, _) = compensate_cov2d(gauss2d.cov.scale(2.0f32), false);
        (bounds, 1.0f32)
    } else { compensate_cov2d(gauss2d.cov, mip_splatting) };
    let opac = floor.opac * filter_comp;
    let conic = cov.inverse();

    let mean2d_x = gauss2d.xy.x();
    let mean2d_y = gauss2d.xy.y();

    // Viewdir. Safe to normalize: splats with length(mean - cam) == 0
    // would already be culled in PF.
    let v = mean.sub(u.camera_pos()).normalize();

    let coeff_base = global_gid * comptime![num_sh_coeffs(sh_degree) * 3u32];
    let raw = sh_coeffs_to_color(coeffs, coeff_base, sh_eval_degree, v);
    // SH-to-color offset.
    let cr = raw.x() + 0.5f32;
    let cg = raw.y() + 0.5f32;
    let cb = raw.z() + 0.5f32;

    // Scrub NaN / Inf and clamp so the rasterize backward's gradient
    // term can't amplify past f32 range.
    let cr_c = clamp(select(is_finite_f32(cr), cr, 0.0f32), -100.0f32, 100.0f32);
    let cg_c = clamp(select(is_finite_f32(cg), cg, 0.0f32), -100.0f32, 100.0f32);
    let cb_c = clamp(select(is_finite_f32(cb), cb, 0.0f32), -100.0f32, 100.0f32);

    if comptime![projection.eval3d()] {
        let inv_scale = Vec3A::new(1.0f32/floor.scale.x(), 1.0f32/floor.scale.y(), 1.0f32/floor.scale.z());
        let precision = u.view_rotation().mul_mat3(quat.to_mat3()).mul_diag(inv_scale).outer_product_self();
        let b = compact_gid as usize * projected.shape(1) + 9usize;
        projected[b] = mean_c.x(); projected[b+1] = mean_c.y(); projected[b+2] = mean_c.z();
        projected[b+3] = precision.c00; projected[b+4] = precision.c01; projected[b+5] = precision.c02;
        projected[b+6] = precision.c11; projected[b+7] = precision.c12; projected[b+8] = precision.c22;
    }
    write_projected_splat(
        projected,
        compact_gid,
        Splat {
            xy_x: mean2d_x,
            xy_y: mean2d_y,
            conic_x: conic.c00,
            conic_y: conic.c01,
            conic_z: conic.c11,
            color_a: opac,
            color_r: cr_c,
            color_g: cg_c,
            color_b: cb_c,
        },
    );
}

/// WebGPU-portable visible projection kernel using 7 tensor bindings (+1 info = 8 storage buffers).
#[allow(clippy::semicolon_if_nothing_returned)]
#[cube(launch)]
pub fn project_visible_web_kernel(
    transforms: &Tensor<f32>,
    coeffs: &Tensor<f32>,
    raw_opacities: &Tensor<f32>,
    counts: &Tensor<u32>,
    global_from_compact_gid: &Tensor<u32>,
    compact_from_global: &mut Tensor<u32>,
    projected: &mut Tensor<f32>,
    u: ProjectUniforms,
    #[comptime] mip_splatting: bool,
    #[comptime] sh_degree: u32,
    #[comptime] sh_eval_degree: u32,
    #[comptime] camera_model: CameraModel,
    #[comptime] projection: Projection,
) {
    let compact_gid = ABSOLUTE_POS as u32;
    if compact_gid >= counts[0usize] {
        terminate!();
    }

    let global_gid = global_from_compact_gid[compact_gid as usize];
    compact_from_global[global_gid as usize] = compact_gid + 1u32;

    let base = (global_gid * 10u32) as usize;
    let mean = Vec3A::new(transforms[base], transforms[base + 1], transforms[base + 2]);
    let scale = read_scale(transforms, base);
    let quat = read_quat_unorm(transforms, base).normalize();
    let opac_sig = sigmoid(raw_opacities[global_gid as usize]);

    let mean_c = world_to_cam(mean, u);
    let gauss2d = project_gaussian(scale, quat, mean_c, u, camera_model, projection);
    let (cov, filter_comp) = if comptime![projection.eval3d()] {
        let (bounds, _) = compensate_cov2d(gauss2d.cov.scale(2.0f32), false);
        (bounds, 1.0f32)
    } else {
        compensate_cov2d(gauss2d.cov, mip_splatting)
    };
    let opac = opac_sig * filter_comp;
    let conic = cov.inverse();

    let v = mean.sub(u.camera_pos()).normalize();
    let coeff_base = global_gid * comptime![num_sh_coeffs(sh_degree) * 3u32];
    let raw = sh_coeffs_to_color(coeffs, coeff_base, sh_eval_degree, v);
    let cr = raw.x() + 0.5f32;
    let cg = raw.y() + 0.5f32;
    let cb = raw.z() + 0.5f32;

    let cr_c = clamp(select(is_finite_f32(cr), cr, 0.0f32), -100.0f32, 100.0f32);
    let cg_c = clamp(select(is_finite_f32(cg), cg, 0.0f32), -100.0f32, 100.0f32);
    let cb_c = clamp(select(is_finite_f32(cb), cb, 0.0f32), -100.0f32, 100.0f32);

    if comptime![projection.eval3d()] {
        let inv_scale = Vec3A::new(1.0f32 / scale.x(), 1.0f32 / scale.y(), 1.0f32 / scale.z());
        let precision = u
            .view_rotation()
            .mul_mat3(quat.to_mat3())
            .mul_diag(inv_scale)
            .outer_product_self();
        let b = compact_gid as usize * projected.shape(1) + 9usize;
        projected[b] = mean_c.x();
        projected[b + 1] = mean_c.y();
        projected[b + 2] = mean_c.z();
        projected[b + 3] = precision.c00;
        projected[b + 4] = precision.c01;
        projected[b + 5] = precision.c02;
        projected[b + 6] = precision.c11;
        projected[b + 7] = precision.c12;
        projected[b + 8] = precision.c22;
    }
    write_projected_splat(
        projected,
        compact_gid,
        Splat {
            xy_x: gauss2d.xy.x(),
            xy_y: gauss2d.xy.y(),
            conic_x: conic.c00,
            conic_y: conic.c01,
            conic_z: conic.c11,
            color_a: opac,
            color_r: cr_c,
            color_g: cg_c,
            color_b: cb_c,
        },
    );
}
