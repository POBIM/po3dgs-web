// SPDX-License-Identifier: Apache-2.0
// Modified by POSplats; see NOTICE.
//! Backward projection.

use crate::gpu::{Vec2, Sym3, is_finite_f32, sigmoid};
use crate::rendering::kernels::camera_model::CameraModel;
use crate::rendering::kernels::camera_model::{
    calculate_project_jacobian, calculate_projection_vjp,
};
use crate::rendering::kernels::helpers::{
    apply_scale_floor, compensate_cov2d, read_quat_unorm, read_scale, world_to_cam,
};
use crate::rendering::kernels::sh::{num_sh_coeffs, sh_coeffs_to_color_vjp, sh_color_viewdir_vjp};
use crate::rendering::kernels::types::{Mat3, ProjectUniforms, Quat, Sym2, Vec3A};
use crate::rendering::kernels::unscented::{Projection, project_gaussian, ut_cov2d_vjp};
use burn::cubecl;
use burn::cubecl::cube;
use burn::cubecl::prelude::*;

pub const WG_SIZE: u32 = 256;

#[cube]
fn vec3_cross(a: Vec3A, b: Vec3A) -> Vec3A {
    Vec3A::new(
        a.y() * b.z() - a.z() * b.y(),
        a.z() * b.x() - a.x() * b.z(),
        a.x() * b.y() - a.y() * b.x(),
    )
}

/// Apply the VJP of `q -> q / |q|` to a downstream quaternion gradient.
#[cube]
fn apply_normalize_vjp(q: Quat, g: Quat) -> Quat {
    let lsq = q.dot(q);
    let l = f32::sqrt(lsq);
    let inv = 1.0f32 / (l * lsq);
    let qw = q.w();
    let qx = q.x();
    let qy = q.y();
    let qz = q.z();
    let gw = g.w();
    let gx = g.x();
    let gy = g.y();
    let gz = g.z();
    // Quat stored as `(w, x, y, z)`:
    //   cross_complex = -((w,x,y) * (x,y,w)) = (-w*x, -x*y, -y*w)
    //   cross_scalar  = -((w,x,y) * z)       = (-w*z, -x*z, -y*z)
    let cc0 = -qw * qx;
    let cc1 = -qx * qy;
    let cc2 = -qy * qw;
    let cs0 = -qw * qz;
    let cs1 = -qx * qz;
    let cs2 = -qy * qz;
    let q_sqr_w = qw * qw;
    let q_sqr_x = qx * qx;
    let q_sqr_y = qy * qy;
    let q_sqr_z = qz * qz;
    Quat::new(
        ((lsq - q_sqr_w) * gw + cc0 * gx + cc2 * gy + cs0 * gz) * inv,
        (cc0 * gw + (lsq - q_sqr_x) * gx + cc1 * gy + cs1 * gz) * inv,
        (cc2 * gw + cc1 * gx + (lsq - q_sqr_y) * gy + cs2 * gz) * inv,
        (cs0 * gw + cs1 * gx + cs2 * gy + (lsq - q_sqr_z) * gz) * inv,
    )
}

/// VJP of `quat_to_mat`. `v_r` is column-major like `quat_to_mat`'s output.
#[cube]
fn quat_to_mat_vjp(q: Quat, v_r: Mat3) -> Quat {
    let qw = q.w();
    let qx = q.x();
    let qy = q.y();
    let qz = q.z();
    let w_grad =
        qx * (v_r.c1_z - v_r.c2_y) + qy * (v_r.c2_x - v_r.c0_z) + qz * (v_r.c0_y - v_r.c1_x);
    let x_grad = -2.0f32 * qx * (v_r.c1_y + v_r.c2_z)
        + qy * (v_r.c0_y + v_r.c1_x)
        + qz * (v_r.c0_z + v_r.c2_x)
        + qw * (v_r.c1_z - v_r.c2_y);
    let y_grad = qx * (v_r.c0_y + v_r.c1_x) - 2.0f32 * qy * (v_r.c0_x + v_r.c2_z)
        + qz * (v_r.c1_z + v_r.c2_y)
        + qw * (v_r.c2_x - v_r.c0_z);
    let z_grad = qx * (v_r.c0_z + v_r.c2_x) + qy * (v_r.c1_z + v_r.c2_y)
        - 2.0f32 * qz * (v_r.c0_x + v_r.c1_y)
        + qw * (v_r.c0_y - v_r.c1_x);
    Quat::new(
        2.0f32 * w_grad,
        2.0f32 * x_grad,
        2.0f32 * y_grad,
        2.0f32 * z_grad,
    )
}

/// VJP of `Minv = inverse(M)` for symmetric 2x2 matrices.
///
/// Returns the gradient w.r.t. `M` as a `Sym2` (the upstream grad is
/// also symmetric since the rasterize backward writes the conic grad
/// in symmetric form).
#[cube]
fn inverse2x2_vjp(minv: Sym2, v_minv: Sym2) -> Sym2 {
    // -P * dP/dP * P. Writing both as symmetric Sym2 keeps the math at
    // 5 muladd-pairs instead of expanding to 4x4 dense.
    let tmp00 = -minv.c00 * v_minv.c00 + -minv.c01 * v_minv.c01;
    let tmp01 = -minv.c01 * v_minv.c00 + -minv.c11 * v_minv.c01;
    let tmp10 = -minv.c00 * v_minv.c01 + -minv.c01 * v_minv.c11;
    let tmp11 = -minv.c01 * v_minv.c01 + -minv.c11 * v_minv.c11;
    Sym2 {
        c00: tmp00 * minv.c00 + tmp10 * minv.c01,
        c01: tmp01 * minv.c00 + tmp11 * minv.c01,
        c11: tmp01 * minv.c01 + tmp11 * minv.c11,
    }
}

/// Gradients of the 2D projection w.r.t. the camera-space mean and the
/// world-space `M = R diag(s)`.
#[derive(CubeType, Copy, Clone)]
#[expand(derive(Clone, Copy))]
struct ProjectionGrads {
    v_mean_c: Vec3A,
    v_m: Mat3,
}

/// EWA: `cov2d = J (R_cam M Mᵀ R_camᵀ) Jᵀ` with `J` at the mean.
#[allow(clippy::too_many_arguments)]
#[cube]
fn ewa_projection_vjp(
    m: Mat3,
    mean_c: Vec3A,
    view_rot: Mat3,
    u: ProjectUniforms,
    v_cov2d: Sym2,
    v_mean2d: Vec2,
    #[comptime] camera_model: CameraModel,
) -> ProjectionGrads {
    // covar = M * M^T (symmetric).
    let covar = m.outer_product_self();

    // covar_c = R_cam * covar * R_cam^T (symmetric).
    let cov_c = covar.congruence(view_rot);

    let cam_jac = calculate_project_jacobian(
        mean_c,
        u.jacobian_clamp_limits,
        u.pinhole_params,
        camera_model,
    );
    let v_mean_c =
        calculate_projection_vjp(cam_jac, mean_c, cov_c, u, v_cov2d, v_mean2d, camera_model);

    // v_covar_c = J^T * v_cov2d * J (2x2 sym → 3x3 sym).
    let vcc = cam_jac.transpose_congruence_sym2(v_cov2d);

    // v_covar = R^T * v_covar_c * R (symmetric).
    // v_M = (v_covar + v_covar^T) * M = 2 * v_covar * M.
    let v_m = vcc.transpose_congruence(view_rot).scale(2.0f32).mul_mat3(m);
    ProjectionGrads { v_mean_c, v_m }
}

/// UT: the camera-space axes are `R_cam M`, so `v_M = R_camᵀ v_axes`.
#[allow(clippy::too_many_arguments)]
#[cube]
fn ut_projection_vjp(
    scale: Vec3A,
    quat: Quat,
    mean_c: Vec3A,
    view_rot: Mat3,
    u: ProjectUniforms,
    v_cov2d: Sym2,
    v_mean2d: Vec2,
    #[comptime] camera_model: CameraModel,
    #[comptime] moves_centre: bool,
) -> ProjectionGrads {
    let g = ut_cov2d_vjp(
        scale,
        quat,
        mean_c,
        u,
        v_cov2d,
        v_mean2d,
        camera_model,
        moves_centre,
    );
    ProjectionGrads {
        v_mean_c: g.v_mean_c,
        v_m: Mat3::from_cols(
            view_rot.transpose_mul_vec3(g.v_axes.col0()),
            view_rot.transpose_mul_vec3(g.v_axes.col1()),
            view_rot.transpose_mul_vec3(g.v_axes.col2()),
        ),
    }
}

/// Zero one row of the compact gradient outputs.
#[cube]
fn write_zero_row(
    v_transforms: &mut Tensor<f32>,
    v_coeffs: &mut Tensor<f32>,
    v_raw_opac: &mut Tensor<f32>,
    v_refine_weight: &mut Tensor<f32>,
    row: u32,
    #[comptime] sh_degree: u32,
    #[comptime] color_grads: bool,
) {
    let vbase = (row * 10u32) as usize;
    let width = comptime![if color_grads { 3u32 } else { num_sh_coeffs(sh_degree) * 3u32 }];
    let coeff_base = row * width;
    for k in 0u32..10u32 {
        v_transforms[vbase + k as usize] = 0.0f32;
    }
    for k in 0u32..width {
        v_coeffs[(coeff_base + k) as usize] = 0.0f32;
    }
    v_raw_opac[row as usize] = 0.0f32;
    v_refine_weight[row as usize] = 0.0f32;
}

/// Outputs are compact with a zero row in front: row 0 is what culled splats
/// gather through `compact_from_global`, visible splat `compact_gid` owns row
/// `compact_gid + 1`. Every row is written, so the buffers need no fill.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn project_backwards_kernel(
    transforms: &Tensor<f32>,
    sh_coeffs: &Tensor<f32>,
    raw_opac: &Tensor<f32>,
    min_scale: &Tensor<f32>,
    global_from_compact_gid: &Tensor<u32>,
    v_rasterize_grads: &Tensor<f32>,
    v_transforms: &mut Tensor<f32>,
    v_coeffs: &mut Tensor<f32>,
    v_raw_opac: &mut Tensor<f32>,
    v_refine_weight: &mut Tensor<f32>,
    v_pose_blocks: &mut Tensor<f32>,
    u: ProjectUniforms,
    num_blocks: u32,
    #[comptime] mip_splatting: bool,
    #[comptime] has_min_scale: bool,
    #[comptime] sh_degree: u32,
    #[comptime] sh_eval_degree: u32,
    #[comptime] camera_model: CameraModel,
    #[comptime] projection: Projection,
    #[comptime] color_grads: bool,
    #[comptime] track_pose: bool,
) {
    let row = ABSOLUTE_POS as u32;
    let mut dp_x = 0.0f32;
    let mut dp_y = 0.0f32;
    let mut dp_z = 0.0f32;
    let mut dw_x = 0.0f32;
    let mut dw_y = 0.0f32;
    let mut dw_z = 0.0f32;

    if !comptime![track_pose] && row > u.num_visible {
        terminate!();
    }
    if row == 0u32 {
        write_zero_row(
            v_transforms,
            v_coeffs,
            v_raw_opac,
            v_refine_weight,
            row,
            sh_degree,
            color_grads,
        );
    } else if row <= u.num_visible {
        let compact_gid = row - 1u32;
        let global_gid = global_from_compact_gid[compact_gid as usize];

        // Read upstream rasterize grads first. rasterize_bwd only writes for
        // splats that contributed to a pixel; the rest write their zero row.
        let rg_base = compact_gid as usize * comptime![if projection.eval3d() {19usize} else {10usize}];
        let v_mean2d_x = v_rasterize_grads[rg_base];
        let v_mean2d_y = v_rasterize_grads[rg_base + 1];
        let v_conics_x = v_rasterize_grads[rg_base + 2];
        let v_conics_y = v_rasterize_grads[rg_base + 3];
        let v_conics_z = v_rasterize_grads[rg_base + 4];
        let v_color_r = v_rasterize_grads[rg_base + 5];
        let v_color_g = v_rasterize_grads[rg_base + 6];
        let v_color_b = v_rasterize_grads[rg_base + 7];
        let v_alpha_in = v_rasterize_grads[rg_base + 8];
        let v_refine_in = v_rasterize_grads[rg_base + 9];

        let any_grad = v_mean2d_x != 0.0f32
            || v_mean2d_y != 0.0f32
            || v_conics_x != 0.0f32
            || v_conics_y != 0.0f32
            || v_conics_z != 0.0f32
            || v_color_r != 0.0f32
            || v_color_g != 0.0f32
            || v_color_b != 0.0f32
            || v_alpha_in != 0.0f32
            || v_refine_in != 0.0f32;

        if !any_grad && !comptime![projection.eval3d()] {
            write_zero_row(
                v_transforms,
                v_coeffs,
                v_raw_opac,
                v_refine_weight,
                row,
                sh_degree,
                color_grads,
            );
        } else {
            let vbase = (row * 10u32) as usize;
            let coeff_out_base = row * comptime![if color_grads { 3u32 } else { num_sh_coeffs(sh_degree) * 3u32 }];

            let tbase = (global_gid * 10u32) as usize;
            let mean = Vec3A::new(
                transforms[tbase],
                transforms[tbase + 1],
                transforms[tbase + 2],
            );
            let scale_raw = read_scale(transforms, tbase);
            let quat_unorm = read_quat_unorm(transforms, tbase);
            let quat = quat_unorm.normalize();

            // Mip-Splatting floor, matching the forward.
            let opac_sig = sigmoid(raw_opac[global_gid as usize]);
            let floor = apply_scale_floor(scale_raw, opac_sig, min_scale, global_gid, has_min_scale);
            let scale = floor.scale;
            let ratio_sq = floor.ratio_sq;

            // viewdir + SH VJP. d(normalize(u))/du = (I - vv^T)/|u|, so
            // v_u = (v_v - v * (v · v_v)) / |u|.
            let u_world = mean.sub(u.camera_pos());
            let u_len = u_world.length();
            let v = u_world.scale(1.0f32 / u_len);
            let coeff_base = global_gid * comptime![num_sh_coeffs(sh_degree) * 3u32];
            let v_color = Vec3A::new(v_color_r, v_color_g, v_color_b);
            if comptime![color_grads] {
                // The optimizer rebuilds the coefficient gradient from `v_color`
                // (see `sh_basis`), so the 48-float row is never stored.
                v_coeffs[coeff_out_base as usize] = v_color_r;
                v_coeffs[(coeff_out_base + 1u32) as usize] = v_color_g;
                v_coeffs[(coeff_out_base + 2u32) as usize] = v_color_b;
            } else {
                sh_coeffs_to_color_vjp(v_coeffs, coeff_out_base, sh_eval_degree, v, v_color);
                // Bands the forward did not evaluate get zero gradient.
                for k in comptime![num_sh_coeffs(sh_eval_degree) * 3u32]..comptime![num_sh_coeffs(sh_degree) * 3u32] {
                    v_coeffs[(coeff_out_base + k) as usize] = 0.0f32;
                }
            }
            let v_v_sh = sh_color_viewdir_vjp(sh_coeffs, coeff_base, sh_eval_degree, v, v_color);
            let v_dot_vv = v.dot(v_v_sh);
            let v_mean_from_sh = v_v_sh.sub(v.scale(v_dot_vv)).scale(1.0f32 / u_len);

            let mean_c = world_to_cam(mean, u);

            let r = quat.to_mat3();
            let m = r.mul_diag(scale);

            let gauss2d = project_gaussian(scale, quat, mean_c, u, camera_model, projection);
            let (cov, filter_comp) = if comptime![projection.eval3d()] { (gauss2d.cov, 1.0f32) }
                else { compensate_cov2d(gauss2d.cov, mip_splatting) };
            // Gradient w.r.t. the (compensated, clamped) opacity, zero if clamped.
            let v_opac_base = select(floor.opac_open, filter_comp * v_alpha_in, 0.0f32);
            v_raw_opac[row as usize] = v_opac_base * floor.coef * opac_sig * (1.0f32 - opac_sig);

            // Make sure to keep refine weight >= 0 and finite. Helps with super large degenerate splats
            // that sum up their refine weight to some massive value.
            let refine_clean = select(is_finite_f32(v_refine_in), v_refine_in, 0.0f32);
            v_refine_weight[row as usize] = clamp(refine_clean, 0.0f32, 1.0e32f32);

            let conic_inv = cov.inverse();
            let v_inv = Sym2 {
                c00: v_conics_x,
                c01: v_conics_y * 0.5f32,
                c11: v_conics_z,
            };
            let v_cov2d = inverse2x2_vjp(conic_inv, v_inv);

            let view_rot = u.view_rotation();
            let v_mean2d = Vec2::new(v_mean2d_x, v_mean2d_y);
            let grads = if comptime![projection.eval3d()] {
                let vp = Sym3 {
                    c00: v_rasterize_grads[rg_base+13], c01: v_rasterize_grads[rg_base+14]*0.5f32,
                    c02: v_rasterize_grads[rg_base+15]*0.5f32, c11: v_rasterize_grads[rg_base+16],
                    c12: v_rasterize_grads[rg_base+17]*0.5f32, c22: v_rasterize_grads[rg_base+18],
                }.transpose_congruence(view_rot);
                let inv_scale = Vec3A::new(1.0f32/scale.x(),1.0f32/scale.y(),1.0f32/scale.z());
                let precision = r.mul_diag(inv_scale).outer_product_self();
                ProjectionGrads {
                    v_mean_c: Vec3A::new(v_rasterize_grads[rg_base+10],v_rasterize_grads[rg_base+11],v_rasterize_grads[rg_base+12]),
                    v_m: precision.scale(-2.0f32).mul_mat3(vp.mul_mat3(precision.mul_mat3(m))),
                }
            } else if comptime![projection.sigma_points()] {
                ut_projection_vjp(
                    scale,
                    quat,
                    mean_c,
                    view_rot,
                    u,
                    v_cov2d,
                    v_mean2d,
                    camera_model,
                    comptime![projection.moves_centre()],
                )
            } else {
                ewa_projection_vjp(m, mean_c, view_rot, u, v_cov2d, v_mean2d, camera_model)
            };

            let v_mean_pos = view_rot.transpose_mul_vec3(grads.v_mean_c);
            let v_mean = v_mean_pos.add(v_mean_from_sh);
            let v_m = grads.v_m;

            if comptime![track_pose] {
                // Exact SE(3) VJP w.r.t. world-space camera position and camera rotation around p_cam:
                //   dL/dp_cam = -v_mean
                //   dL/dw_cam = -(u_world x v_mean_pos + sum_k M_k x v_M_k)
                let cross_pos = vec3_cross(u_world, v_mean_pos);
                let cross_m = vec3_cross(m.col0(), v_m.col0())
                    .add(vec3_cross(m.col1(), v_m.col1()))
                    .add(vec3_cross(m.col2(), v_m.col2()));
                let w = cross_pos.add(cross_m);
                dp_x = -v_mean.x();
                dp_y = -v_mean.y();
                dp_z = -v_mean.z();
                dw_x = -w.x();
                dw_y = -w.y();
                dw_z = -w.z();
            }

            // v_scale = (R[i] dot v_M[i]) * exp(log_scale), i.e. the gradient w.r.t.
            // the log of the (floored) scale. Chain through the floor with
            // `ratio_sq`, and add the opacity compensation's dependence on the raw
            // scales: d(opac_base)/d(log s_i) = opac_base * (1 - ratio_sq_i).
            let v_log_floored = Vec3A::new(
                r.col0().dot(v_m.col0()) * scale.x(),
                r.col1().dot(v_m.col1()) * scale.y(),
                r.col2().dot(v_m.col2()) * scale.z(),
            );
            let v_scale_exp = Vec3A::new(
                v_log_floored.x() * ratio_sq.x() + v_opac_base * floor.opac * (1.0f32 - ratio_sq.x()),
                v_log_floored.y() * ratio_sq.y() + v_opac_base * floor.opac * (1.0f32 - ratio_sq.y()),
                v_log_floored.z() * ratio_sq.z() + v_opac_base * floor.opac * (1.0f32 - ratio_sq.z()),
            );

            // grad for quat from covar: v_quat = normalize_vjp(quat) *
            // quat_to_mat_vjp(quat, v_M * diag(scale)).
            let q_grad = quat_to_mat_vjp(quat, v_m.mul_diag(scale));
            let v_q = apply_normalize_vjp(quat_unorm, q_grad);

            // Write gradients to the compact row.
            v_transforms[vbase] = v_mean.x();
            v_transforms[vbase + 1] = v_mean.y();
            v_transforms[vbase + 2] = v_mean.z();
            v_transforms[vbase + 3] = v_q.w();
            v_transforms[vbase + 4] = v_q.x();
            v_transforms[vbase + 5] = v_q.y();
            v_transforms[vbase + 6] = v_q.z();
            v_transforms[vbase + 7] = v_scale_exp.x();
            v_transforms[vbase + 8] = v_scale_exp.y();
            v_transforms[vbase + 9] = v_scale_exp.z();
        }
    }

    if comptime![track_pose] {
        // Uniform workgroup reduction: 0 atomics, 100% deterministic.
        if !(is_finite_f32(dp_x)
            && is_finite_f32(dp_y)
            && is_finite_f32(dp_z)
            && is_finite_f32(dw_x)
            && is_finite_f32(dw_y)
            && is_finite_f32(dw_z))
        {
            dp_x = 0.0f32;
            dp_y = 0.0f32;
            dp_z = 0.0f32;
            dw_x = 0.0f32;
            dw_y = 0.0f32;
            dw_z = 0.0f32;
        }
        let s_px = plane_sum(dp_x);
        let s_py = plane_sum(dp_y);
        let s_pz = plane_sum(dp_z);
        let s_wx = plane_sum(dw_x);
        let s_wy = plane_sum(dw_y);
        let s_wz = plane_sum(dw_z);
        let mut sh = Shared::new_slice(96usize); // up to 16 planes * 6 floats (WG_SIZE = 256)
        let plane_id = UNIT_POS / PLANE_DIM;
        let num_planes = WG_SIZE / PLANE_DIM;
        if UNIT_POS_PLANE == 0u32 {
            let sb = (plane_id * 6u32) as usize;
            sh[sb] = s_px;
            sh[sb + 1] = s_py;
            sh[sb + 2] = s_pz;
            sh[sb + 3] = s_wx;
            sh[sb + 4] = s_wy;
            sh[sb + 5] = s_wz;
        }
        sync_cube();
        if UNIT_POS == 0u32 {
            let block = CUBE_POS as u32;
            if block < num_blocks {
                let mut t0 = 0.0f32;
                let mut t1 = 0.0f32;
                let mut t2 = 0.0f32;
                let mut t3 = 0.0f32;
                let mut t4 = 0.0f32;
                let mut t5 = 0.0f32;
                for p in 0u32..num_planes {
                    let sb = (p * 6u32) as usize;
                    t0 += sh[sb];
                    t1 += sh[sb + 1];
                    t2 += sh[sb + 2];
                    t3 += sh[sb + 3];
                    t4 += sh[sb + 4];
                    t5 += sh[sb + 5];
                }
                let ob = (block * 6u32) as usize;
                v_pose_blocks[ob] = t0;
                v_pose_blocks[ob + 1] = t1;
                v_pose_blocks[ob + 2] = t2;
                v_pose_blocks[ob + 3] = t3;
                v_pose_blocks[ob + 4] = t4;
                v_pose_blocks[ob + 5] = t5;
            }
        }
    }
}

/// WebGPU-portable backward projection using 7 tensor bindings (+1 info = 8 storage buffers).
/// `v_packed` has shape `[rows, 12]`: cols `0..10` = `v_transforms`, col `10` = `v_raw_opac`,
/// col `11` = `v_refine_weight`. Zero subgroup ops.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn project_backwards_web_kernel(
    transforms: &Tensor<f32>,
    sh_coeffs: &Tensor<f32>,
    raw_opac: &Tensor<f32>,
    global_from_compact_gid: &Tensor<u32>,
    v_rasterize_grads: &Tensor<f32>,
    v_packed: &mut Tensor<f32>,
    v_coeffs: &mut Tensor<f32>,
    u: ProjectUniforms,
    #[comptime] mip_splatting: bool,
    #[comptime] sh_degree: u32,
    #[comptime] sh_eval_degree: u32,
    #[comptime] camera_model: CameraModel,
    #[comptime] projection: Projection,
    #[comptime] color_grads: bool,
) {
    let row = ABSOLUTE_POS as u32;
    if row > u.num_visible {
        terminate!();
    }

    let pbase = (row * 12u32) as usize;
    let coeff_width = comptime![if color_grads { 3u32 } else { num_sh_coeffs(sh_degree) * 3u32 }];
    let coeff_out_base = row * coeff_width;

    if row == 0u32 {
        for k in 0u32..12u32 {
            v_packed[pbase + k as usize] = 0.0f32;
        }
        for k in 0u32..coeff_width {
            v_coeffs[(coeff_out_base + k) as usize] = 0.0f32;
        }
        terminate!();
    }

    let compact_gid = row - 1u32;
    let global_gid = global_from_compact_gid[compact_gid as usize];

    let rg_base =
        compact_gid as usize * comptime![if projection.eval3d() { 19usize } else { 10usize }];
    let v_mean2d_x = v_rasterize_grads[rg_base];
    let v_mean2d_y = v_rasterize_grads[rg_base + 1];
    let v_conics_x = v_rasterize_grads[rg_base + 2];
    let v_conics_y = v_rasterize_grads[rg_base + 3];
    let v_conics_z = v_rasterize_grads[rg_base + 4];
    let v_color_r = v_rasterize_grads[rg_base + 5];
    let v_color_g = v_rasterize_grads[rg_base + 6];
    let v_color_b = v_rasterize_grads[rg_base + 7];
    let v_alpha_in = v_rasterize_grads[rg_base + 8];
    let v_refine_in = v_rasterize_grads[rg_base + 9];

    let any_grad = v_mean2d_x != 0.0f32
        || v_mean2d_y != 0.0f32
        || v_conics_x != 0.0f32
        || v_conics_y != 0.0f32
        || v_conics_z != 0.0f32
        || v_color_r != 0.0f32
        || v_color_g != 0.0f32
        || v_color_b != 0.0f32
        || v_alpha_in != 0.0f32
        || v_refine_in != 0.0f32;

    if !any_grad && !comptime![projection.eval3d()] {
        for k in 0u32..12u32 {
            v_packed[pbase + k as usize] = 0.0f32;
        }
        for k in 0u32..coeff_width {
            v_coeffs[(coeff_out_base + k) as usize] = 0.0f32;
        }
        terminate!();
    }

    let tbase = (global_gid * 10u32) as usize;
    let mean = Vec3A::new(
        transforms[tbase],
        transforms[tbase + 1],
        transforms[tbase + 2],
    );
    let scale = read_scale(transforms, tbase);
    let quat_unorm = read_quat_unorm(transforms, tbase);
    let quat = quat_unorm.normalize();
    let opac_sig = sigmoid(raw_opac[global_gid as usize]);

    let u_world = mean.sub(u.camera_pos());
    let u_len = u_world.length();
    let v = u_world.scale(1.0f32 / u_len);
    let coeff_base = global_gid * comptime![num_sh_coeffs(sh_degree) * 3u32];
    let v_color = Vec3A::new(v_color_r, v_color_g, v_color_b);
    if comptime![color_grads] {
        v_coeffs[coeff_out_base as usize] = v_color_r;
        v_coeffs[(coeff_out_base + 1u32) as usize] = v_color_g;
        v_coeffs[(coeff_out_base + 2u32) as usize] = v_color_b;
    } else {
        sh_coeffs_to_color_vjp(v_coeffs, coeff_out_base, sh_eval_degree, v, v_color);
        for k in comptime![num_sh_coeffs(sh_eval_degree) * 3u32]
            ..comptime![num_sh_coeffs(sh_degree) * 3u32]
        {
            v_coeffs[(coeff_out_base + k) as usize] = 0.0f32;
        }
    }
    let v_v_sh = sh_color_viewdir_vjp(sh_coeffs, coeff_base, sh_eval_degree, v, v_color);
    let v_dot_vv = v.dot(v_v_sh);
    let v_mean_from_sh = v_v_sh.sub(v.scale(v_dot_vv)).scale(1.0f32 / u_len);

    let mean_c = world_to_cam(mean, u);
    let r = quat.to_mat3();
    let m = r.mul_diag(scale);

    let gauss2d = project_gaussian(scale, quat, mean_c, u, camera_model, projection);
    let (cov, filter_comp) = if comptime![projection.eval3d()] {
        (gauss2d.cov, 1.0f32)
    } else {
        compensate_cov2d(gauss2d.cov, mip_splatting)
    };
    let v_opac_base = filter_comp * v_alpha_in;
    v_packed[pbase + 10] = v_opac_base * opac_sig * (1.0f32 - opac_sig);

    let refine_clean = select(is_finite_f32(v_refine_in), v_refine_in, 0.0f32);
    v_packed[pbase + 11] = clamp(refine_clean, 0.0f32, 1.0e32f32);

    let conic_inv = cov.inverse();
    let v_inv = Sym2 {
        c00: v_conics_x,
        c01: v_conics_y * 0.5f32,
        c11: v_conics_z,
    };
    let v_cov2d = inverse2x2_vjp(conic_inv, v_inv);

    let view_rot = u.view_rotation();
    let v_mean2d = Vec2::new(v_mean2d_x, v_mean2d_y);
    let grads = if comptime![projection.eval3d()] {
        let vp = Sym3 {
            c00: v_rasterize_grads[rg_base + 13],
            c01: v_rasterize_grads[rg_base + 14] * 0.5f32,
            c02: v_rasterize_grads[rg_base + 15] * 0.5f32,
            c11: v_rasterize_grads[rg_base + 16],
            c12: v_rasterize_grads[rg_base + 17] * 0.5f32,
            c22: v_rasterize_grads[rg_base + 18],
        }
        .transpose_congruence(view_rot);
        let inv_scale = Vec3A::new(1.0f32 / scale.x(), 1.0f32 / scale.y(), 1.0f32 / scale.z());
        let precision = r.mul_diag(inv_scale).outer_product_self();
        ProjectionGrads {
            v_mean_c: Vec3A::new(
                v_rasterize_grads[rg_base + 10],
                v_rasterize_grads[rg_base + 11],
                v_rasterize_grads[rg_base + 12],
            ),
            v_m: precision
                .scale(-2.0f32)
                .mul_mat3(vp.mul_mat3(precision.mul_mat3(m))),
        }
    } else if comptime![projection.sigma_points()] {
        ut_projection_vjp(
            scale,
            quat,
            mean_c,
            view_rot,
            u,
            v_cov2d,
            v_mean2d,
            camera_model,
            comptime![projection.moves_centre()],
        )
    } else {
        ewa_projection_vjp(m, mean_c, view_rot, u, v_cov2d, v_mean2d, camera_model)
    };

    let v_mean = view_rot
        .transpose_mul_vec3(grads.v_mean_c)
        .add(v_mean_from_sh);
    let v_m = grads.v_m;
    let v_scale_exp = Vec3A::new(
        r.col0().dot(v_m.col0()) * scale.x(),
        r.col1().dot(v_m.col1()) * scale.y(),
        r.col2().dot(v_m.col2()) * scale.z(),
    );
    let q_grad = quat_to_mat_vjp(quat, v_m.mul_diag(scale));
    let v_q = apply_normalize_vjp(quat_unorm, q_grad);

    v_packed[pbase] = v_mean.x();
    v_packed[pbase + 1] = v_mean.y();
    v_packed[pbase + 2] = v_mean.z();
    v_packed[pbase + 3] = v_q.w();
    v_packed[pbase + 4] = v_q.x();
    v_packed[pbase + 5] = v_q.y();
    v_packed[pbase + 6] = v_q.z();
    v_packed[pbase + 7] = v_scale_exp.x();
    v_packed[pbase + 8] = v_scale_exp.y();
    v_packed[pbase + 9] = v_scale_exp.z();
}
