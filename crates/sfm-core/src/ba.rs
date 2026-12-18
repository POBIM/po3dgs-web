// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap (Schur-complement LM bundle adjustment); see NOTICE.
//! Pure-Rust Schur-complement Levenberg-Marquardt Bundle Adjustment (f64, Huber robust).
//! Works identically on native and `wasm32-unknown-unknown`.

use crate::geometry::{Intrinsics, Pose, skew};
use nalgebra::{DMatrix, DVector, Matrix3, SMatrix, UnitQuaternion, Vector2, Vector3};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct Observation {
    pub view_id: usize,
    pub feature_idx: usize,
    pub pixel: [f64; 2],
}

#[derive(Debug, Clone)]
pub struct TrackPoint {
    pub xyz: Vector3<f64>,
    pub rgb: [u8; 3],
    pub observations: Vec<Observation>,
}

pub struct BaSummary {
    pub initial_rmse_px: f64,
    pub final_rmse_px: f64,
    pub iterations: usize,
}

/// Run Schur-complement LM Bundle Adjustment optimizing all free camera poses and 3D points.
/// Camera `locked_view` is held fixed to remove 6-DOF gauge ambiguity.
pub fn run_bundle_adjustment(
    poses: &mut HashMap<usize, Pose>,
    intrinsics: &HashMap<usize, Intrinsics>,
    points: &mut [TrackPoint],
    locked_view: usize,
    max_iters: usize,
) -> BaSummary {
    let mut free_views: Vec<usize> = poses
        .keys()
        .copied()
        .filter(|&v| v != locked_view)
        .collect();
    free_views.sort_unstable();

    let view_to_slot: HashMap<usize, usize> = free_views
        .iter()
        .enumerate()
        .map(|(slot, &v)| (v, slot))
        .collect();
    let n_free = free_views.len();
    let c_dim = n_free * 6;
    let huber = 3.0;

    let eval_cost_and_rmse = |poses_map: &HashMap<usize, Pose>, pts: &[TrackPoint]| -> (f64, f64) {
        let mut cost = 0.0;
        let mut sq_sum = 0.0;
        let mut count = 0usize;
        for pt in pts {
            if pt.observations.len() < 2 {
                continue;
            }
            for obs in &pt.observations {
                let (Some(pose), Some(intr)) =
                    (poses_map.get(&obs.view_id), intrinsics.get(&obs.view_id))
                else {
                    continue;
                };
                if let Some(proj) = intr.project(pose, &pt.xyz) {
                    let dx = proj.x - obs.pixel[0];
                    let dy = proj.y - obs.pixel[1];
                    let r2 = dx * dx + dy * dy;
                    let r = r2.sqrt();
                    cost += if r <= huber {
                        0.5 * r2
                    } else {
                        huber * (r - 0.5 * huber)
                    };
                    sq_sum += r2;
                    count += 1;
                } else {
                    cost += 1e4;
                }
            }
        }
        let rmse = if count > 0 {
            (sq_sum / count as f64).sqrt()
        } else {
            0.0
        };
        (cost, rmse)
    };

    let (mut current_cost, initial_rmse_px) = eval_cost_and_rmse(poses, points);
    let mut final_rmse_px = initial_rmse_px;
    if c_dim == 0 || points.is_empty() {
        return BaSummary {
            initial_rmse_px,
            final_rmse_px,
            iterations: 0,
        };
    }

    let mut lambda = 1e-3;
    let mut accepted_iters = 0;

    // Temporary per-point Schur data cached so we can back-substitute delta_p cleanly.
    struct PointSystem {
        h_pp_inv: Matrix3<f64>,
        g_p: Vector3<f64>,
        /// `(camera_slot, H_cp_block (6x3))`
        h_cp_blocks: Vec<(usize, SMatrix<f64, 6, 3>)>,
    }

    for _iter in 0..max_iters {
        let mut s_mat = DMatrix::<f64>::zeros(c_dim, c_dim);
        let mut s_rhs = DVector::<f64>::zeros(c_dim);
        let mut point_systems: Vec<Option<PointSystem>> = Vec::with_capacity(points.len());

        for pt in points.iter() {
            if pt.observations.len() < 2 {
                point_systems.push(None);
                continue;
            }
            let mut h_pp = Matrix3::<f64>::zeros();
            let mut g_p = Vector3::<f64>::zeros();
            let mut h_cp_blocks: Vec<(usize, SMatrix<f64, 6, 3>)> =
                Vec::with_capacity(pt.observations.len());

            for obs in &pt.observations {
                let (Some(pose), Some(intr)) =
                    (poses.get(&obs.view_id), intrinsics.get(&obs.view_id))
                else {
                    continue;
                };
                let rot_p = pose.rotation * pt.xyz;
                let c = rot_p + pose.translation;
                if !c.iter().all(|v| v.is_finite()) || c.z <= 1e-6 {
                    continue;
                }
                let inv_z = 1.0 / c.z;
                let inv_z2 = inv_z * inv_z;
                let u = intr.fx * c.x * inv_z + intr.cx;
                let v = intr.fy * c.y * inv_z + intr.cy;
                let res = Vector2::new(u - obs.pixel[0], v - obs.pixel[1]);
                let r_norm = res.norm();
                let w = if r_norm > huber { huber / r_norm } else { 1.0 };

                let j_proj = SMatrix::<f64, 2, 3>::new(
                    intr.fx * inv_z,
                    0.0,
                    -intr.fx * c.x * inv_z2,
                    0.0,
                    intr.fy * inv_z,
                    -intr.fy * c.y * inv_z2,
                );
                let r_mat = pose.rotation.to_rotation_matrix();
                let j_p = j_proj * r_mat.matrix();

                h_pp += (j_p.transpose() * j_p) * w;
                g_p += (j_p.transpose() * res) * w;

                if let Some(&slot) = view_to_slot.get(&obs.view_id) {
                    let mut j_c = SMatrix::<f64, 2, 6>::zeros();
                    j_c.fixed_view_mut::<2, 3>(0, 0)
                        .copy_from(&(j_proj * (-skew(&rot_p))));
                    j_c.fixed_view_mut::<2, 3>(0, 3).copy_from(&j_proj);

                    let h_cc = (j_c.transpose() * j_c) * w;
                    let g_c = (j_c.transpose() * res) * w;
                    let base = slot * 6;
                    for r in 0..6 {
                        s_rhs[base + r] -= g_c[r];
                        for col in 0..6 {
                            s_mat[(base + r, base + col)] += h_cc[(r, col)];
                        }
                    }

                    let h_cp = (j_c.transpose() * j_p) * w;
                    if let Some((_, existing)) = h_cp_blocks.iter_mut().find(|(s, _)| *s == slot) {
                        *existing += h_cp;
                    } else {
                        h_cp_blocks.push((slot, h_cp));
                    }
                }
            }

            // Damp 3x3 point Hessian and invert.
            for k in 0..3 {
                h_pp[(k, k)] += lambda * h_pp[(k, k)].max(1e-6);
            }
            let Some(h_pp_inv) = h_pp.try_inverse() else {
                point_systems.push(None);
                continue;
            };

            // Schur complement update: S -= H_cp * H_pp^-1 * H_cp^T, rhs += H_cp * H_pp^-1 * g_p
            let h_inv_gp = h_pp_inv * g_p;
            for (i_idx, (slot_i, h_cpi)) in h_cp_blocks.iter().enumerate() {
                let bi = slot_i * 6;
                let rhs_contrib = h_cpi * h_inv_gp;
                for r in 0..6 {
                    s_rhs[bi + r] += rhs_contrib[r];
                }
                let h_cpi_inv = h_cpi * h_pp_inv;
                for (slot_j, h_cpj) in &h_cp_blocks[i_idx..] {
                    let bj = slot_j * 6;
                    let block = h_cpi_inv * h_cpj.transpose();
                    for r in 0..6 {
                        for col in 0..6 {
                            s_mat[(bi + r, bj + col)] -= block[(r, col)];
                            if slot_i != slot_j {
                                s_mat[(bj + col, bi + r)] -= block[(r, col)];
                            }
                        }
                    }
                }
            }

            point_systems.push(Some(PointSystem {
                h_pp_inv,
                g_p,
                h_cp_blocks,
            }));
        }

        // Damp camera diagonal before Cholesky / LU solve.
        for k in 0..c_dim {
            s_mat[(k, k)] += lambda * s_mat[(k, k)].abs().max(1e-6);
        }
        let dx_c = match s_mat.clone().cholesky() {
            Some(chol) => chol.solve(&s_rhs),
            None => match s_mat.lu().solve(&s_rhs) {
                Some(v) => v,
                None => {
                    lambda = (lambda * 10.0).min(1e7);
                    continue;
                }
            },
        };
        if !dx_c.iter().all(|v| v.is_finite()) {
            lambda = (lambda * 10.0).min(1e7);
            continue;
        }

        // Build candidate poses and back-substituted points.
        let mut cand_poses = poses.clone();
        for (slot, &view_id) in free_views.iter().enumerate() {
            let b = slot * 6;
            let p = cand_poses.get_mut(&view_id).unwrap();
            let d_rot =
                UnitQuaternion::from_scaled_axis(Vector3::new(dx_c[b], dx_c[b + 1], dx_c[b + 2]));
            p.rotation = d_rot * p.rotation;
            p.translation += Vector3::new(dx_c[b + 3], dx_c[b + 4], dx_c[b + 5]);
        }

        let mut cand_points = points.to_vec();
        for (pt, sys_opt) in cand_points.iter_mut().zip(point_systems.iter()) {
            let Some(sys) = sys_opt else { continue };
            let mut rhs_p = -sys.g_p;
            for (slot, h_cp) in &sys.h_cp_blocks {
                let b = slot * 6;
                let dc = nalgebra::Vector6::new(
                    dx_c[b],
                    dx_c[b + 1],
                    dx_c[b + 2],
                    dx_c[b + 3],
                    dx_c[b + 4],
                    dx_c[b + 5],
                );
                rhs_p -= h_cp.transpose() * dc;
            }
            let dp = sys.h_pp_inv * rhs_p;
            if dp.iter().all(|v| v.is_finite()) {
                pt.xyz += dp;
            }
        }

        let (next_cost, next_rmse) = eval_cost_and_rmse(&cand_poses, &cand_points);
        if next_cost < current_cost {
            *poses = cand_poses;
            points.clone_from_slice(&cand_points);
            let improvement = (current_cost - next_cost) / current_cost.max(1e-9);
            current_cost = next_cost;
            final_rmse_px = next_rmse;
            accepted_iters += 1;
            lambda = (lambda * 0.3).max(1e-7);
            if improvement < 1e-5 {
                break;
            }
        } else {
            lambda = (lambda * 5.0).min(1e7);
        }
    }

    BaSummary {
        initial_rmse_px,
        final_rmse_px,
        iterations: accepted_iters,
    }
}
