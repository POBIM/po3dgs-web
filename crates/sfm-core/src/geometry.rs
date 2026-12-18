// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap (geometry primitives); see NOTICE.
//! Camera geometry: poses, pinhole projection, 5-point Essential RANSAC,
//! triangulation, Lambda-Twist P3P RANSAC, and pixel-space LM pose refinement.

use crate::five_point;
use cv_core::Pose as _;
use cv_core::nalgebra as cv;
use cv_core::sample_consensus::Estimator;
use nalgebra::{Matrix3, Matrix6, SMatrix, UnitQuaternion, Vector2, Vector3, Vector6};
use rand::{RngExt, SeedableRng};
use serde::{Deserialize, Serialize};

/// World-to-camera rigid pose (`x_cam = rotation * x_world + translation`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Pose {
    pub rotation: UnitQuaternion<f64>,
    pub translation: Vector3<f64>,
}

impl Pose {
    pub fn identity() -> Self {
        Self {
            rotation: UnitQuaternion::identity(),
            translation: Vector3::zeros(),
        }
    }

    pub fn transform(&self, p: &Vector3<f64>) -> Vector3<f64> {
        self.rotation * p + self.translation
    }

    /// Camera center in world coordinates (`-R^T t`).
    pub fn center(&self) -> Vector3<f64> {
        -(self.rotation.inverse() * self.translation)
    }

    /// Compose `self * other` (apply `other` then `self`).
    pub fn compose(&self, other: &Pose) -> Pose {
        Pose {
            rotation: self.rotation * other.rotation,
            translation: self.rotation * other.translation + self.translation,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Intrinsics {
    pub width: u32,
    pub height: u32,
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
}

impl Intrinsics {
    pub fn from_focal(width: u32, height: u32, focal: f64) -> Self {
        Self {
            width,
            height,
            fx: focal,
            fy: focal,
            cx: width as f64 * 0.5,
            cy: height as f64 * 0.5,
        }
    }

    /// Convert pixel `(u, v)` into a unit bearing ray in camera space.
    pub fn pixel_to_ray(&self, px: [f64; 2]) -> Vector3<f64> {
        Vector3::new((px[0] - self.cx) / self.fx, (px[1] - self.cy) / self.fy, 1.0).normalize()
    }

    /// Project a world point to pixel coordinates if in front of the camera.
    pub fn project(&self, pose: &Pose, point: &Vector3<f64>) -> Option<Vector2<f64>> {
        let c = pose.transform(point);
        if !c.iter().all(|v| v.is_finite()) || c.z <= 1e-6 {
            return None;
        }
        Some(Vector2::new(
            self.fx * (c.x / c.z) + self.cx,
            self.fy * (c.y / c.z) + self.cy,
        ))
    }

    pub fn reprojection_error_px(
        &self,
        pose: &Pose,
        point: &Vector3<f64>,
        px: [f64; 2],
    ) -> Option<f64> {
        let p = self.project(pose, point)?;
        Some(((p.x - px[0]).powi(2) + (p.y - px[1]).powi(2)).sqrt())
    }
}

pub fn skew(v: &Vector3<f64>) -> Matrix3<f64> {
    Matrix3::new(0.0, -v.z, v.y, v.z, 0.0, -v.x, -v.y, v.x, 0.0)
}

/// Linear midpoint triangulation from two poses and two unit rays.
pub fn triangulate_two_view(
    pose_a: &Pose,
    ray_a: &Vector3<f64>,
    pose_b: &Pose,
    ray_b: &Vector3<f64>,
) -> Option<(Vector3<f64>, f64)> {
    let ca = pose_a.center();
    let cb = pose_b.center();
    let da = (pose_a.rotation.inverse() * ray_a).normalize();
    let db = (pose_b.rotation.inverse() * ray_b).normalize();

    let w0 = ca - cb;
    let b = da.dot(&db);
    let denom = 1.0 - b * b;
    if denom < 1e-10 {
        return None;
    }
    let d_w = da.dot(&w0);
    let e_w = db.dot(&w0);
    let sa = (b * e_w - d_w) / denom;
    let sb = (e_w - b * d_w) / denom;
    if sa <= 1e-5 || sb <= 1e-5 || !sa.is_finite() || !sb.is_finite() {
        return None;
    }

    let pa = ca + da * sa;
    let pb = cb + db * sb;
    let mid = (pa + pb) * 0.5;
    if !mid.iter().all(|v| v.is_finite()) {
        return None;
    }
    let va = (mid - ca).normalize();
    let vb = (mid - cb).normalize();
    let cos_angle = va.dot(&vb).clamp(-1.0, 1.0);
    let angle_deg = cos_angle.acos().to_degrees();
    Some((mid, angle_deg))
}

/// Decompose Essential matrix `E` into the 4 valid `(R, t)` relative poses (`x_b = R x_a + t`).
pub fn decompose_essential(e: &Matrix3<f64>) -> [Pose; 4] {
    let svd = e.svd(true, true);
    let mut u = svd.u.unwrap_or_else(Matrix3::identity);
    let mut vt = svd.v_t.unwrap_or_else(Matrix3::identity);
    if u.determinant() < 0.0 {
        u.column_mut(2).neg_mut();
    }
    if vt.determinant() < 0.0 {
        vt.row_mut(2).neg_mut();
    }
    let w = Matrix3::new(0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0);
    let mut r1 = u * w * vt;
    let mut r2 = u * w.transpose() * vt;
    if r1.determinant() < 0.0 {
        r1 = -r1;
    }
    if r2.determinant() < 0.0 {
        r2 = -r2;
    }
    let t = u.column(2).normalize();
    let q1 = UnitQuaternion::from_matrix(&r1);
    let q2 = UnitQuaternion::from_matrix(&r2);
    [
        Pose { rotation: q1, translation: t },
        Pose { rotation: q1, translation: -t },
        Pose { rotation: q2, translation: t },
        Pose { rotation: q2, translation: -t },
    ]
}

#[derive(Debug, Clone)]
pub struct VerifiedPair {
    pub relative: Pose,
    pub inliers: Vec<usize>,
    pub median_parallax_deg: f64,
}

/// Sampson angular epipolar error squared for unit rays `a` and `b`:
/// `(b^T E a)^2 / (||E a||^2 + ||E^T b||^2)` (exact first-order angular residual).
#[inline]
fn epipolar_err2(e: &Matrix3<f64>, a: &Vector3<f64>, b: &Vector3<f64>) -> f64 {
    let ea = e * a;
    let etb = e.transpose() * b;
    let num = b.dot(&ea);
    let denom = (ea.x * ea.x + ea.y * ea.y) + (etb.x * etb.x + etb.y * etb.y);
    if denom <= 1e-18 {
        return f64::INFINITY;
    }
    (num * num) / denom
}

/// Verify a matched pair using calibrated 5-point RANSAC + cheirality decomposition.
pub fn verify_pair_five_point(
    rays: &[(Vector3<f64>, Vector3<f64>)],
    angular_thresh_rad: f64,
    max_trials: usize,
    seed: u64,
) -> Option<VerifiedPair> {
    let n = rays.len();
    if n < 12 {
        return None;
    }
    let thresh2 = angular_thresh_rad * angular_thresh_rad;
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut best_e: Option<Matrix3<f64>> = None;
    let mut best_inliers: Vec<usize> = Vec::new();
    let mut best_score = f64::INFINITY;
    let mut sample = [0usize; 5];

    let mut adaptive_trials = max_trials;
    let mut trial = 0usize;
    while trial < adaptive_trials {
        trial += 1;
        // Sample 5 distinct indices
        for s in 0..5 {
            loop {
                let idx = rng.random_range(0..n);
                if !sample[..s].contains(&idx) {
                    sample[s] = idx;
                    break;
                }
            }
        }
        let pts = [
            rays[sample[0]],
            rays[sample[1]],
            rays[sample[2]],
            rays[sample[3]],
            rays[sample[4]],
        ];
        let candidates = five_point::solve(&pts);
        for e in candidates {
            let mut inliers = Vec::new();
            let mut msac_score = 0.0;
            for (i, (a, b)) in rays.iter().enumerate() {
                let err2 = epipolar_err2(&e, a, b);
                if err2 < thresh2 {
                    inliers.push(i);
                    msac_score += err2;
                } else {
                    msac_score += thresh2;
                }
            }
            if inliers.len() > best_inliers.len()
                || (inliers.len() == best_inliers.len() && msac_score < best_score)
            {
                best_score = msac_score;
                best_inliers = inliers;
                best_e = Some(e);

                let ratio = (best_inliers.len() as f64 / n as f64).clamp(0.05, 0.999);
                let p_all_in = ratio.powi(5);
                if p_all_in > 1e-6 {
                    let needed = ((1.0 - 0.999f64).ln() / (1.0 - p_all_in).ln()).ceil() as usize;
                    adaptive_trials = adaptive_trials.min(needed.max(64));
                }
            }
        }
    }

    let e = best_e?;
    if best_inliers.len() < 12 {
        return None;
    }

    // Disambiguate the 4 (R, t) candidates via cheirality and parallax.
    let id = Pose::identity();
    let mut best_pose: Option<Pose> = None;
    let mut best_cheiral: Vec<usize> = Vec::new();
    let mut best_angles: Vec<f64> = Vec::new();

    for cand in decompose_essential(&e) {
        let mut good = Vec::new();
        let mut angles = Vec::new();
        for &idx in &best_inliers {
            let (ra, rb) = rays[idx];
            if let Some((pt, ang)) = triangulate_two_view(&id, &ra, &cand, &rb) {
                let pa = id.transform(&pt);
                let pb = cand.transform(&pt);
                if pa.z > 1e-4 && pb.z > 1e-4 {
                    good.push(idx);
                    angles.push(ang);
                }
            }
        }
        if good.len() > best_cheiral.len() {
            best_cheiral = good;
            best_angles = angles;
            best_pose = Some(cand);
        }
    }

    if best_cheiral.len() < 12 {
        return None;
    }
    best_angles.sort_by(f64::total_cmp);
    let median_parallax_deg = best_angles[best_angles.len() / 2];

    Some(VerifiedPair {
        relative: best_pose?,
        inliers: best_cheiral,
        median_parallax_deg,
    })
}

/// Absolute pose estimation via Lambda-Twist P3P RANSAC + LM refinement in pixel space.
pub fn estimate_pnp_ransac(
    intrinsics: &Intrinsics,
    correspondences: &[([f64; 2], Vector3<f64>)],
    reproj_thresh_px: f64,
    max_trials: usize,
    seed: u64,
) -> Option<(Pose, Vec<usize>)> {
    let n = correspondences.len();
    if n < 6 {
        return None;
    }
    let rays: Vec<Vector3<f64>> = correspondences
        .iter()
        .map(|(px, _)| intrinsics.pixel_to_ray(*px))
        .collect();

    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut best_pose: Option<Pose> = None;
    let mut best_inliers: Vec<usize> = Vec::new();
    let mut best_score = f64::INFINITY;
    let mut sample = [0usize; 3];
    let thresh2 = reproj_thresh_px * reproj_thresh_px;

    let mut adaptive_trials = max_trials;
    let mut trial = 0usize;
    while trial < adaptive_trials {
        trial += 1;
        for s in 0..3 {
            loop {
                let idx = rng.random_range(0..n);
                if !sample[..s].contains(&idx) {
                    sample[s] = idx;
                    break;
                }
            }
        }
        let u = correspondences[sample[1]].1 - correspondences[sample[0]].1;
        let v = correspondences[sample[2]].1 - correspondences[sample[0]].1;
        if u.norm_squared() * v.norm_squared() < 1e-18
            || u.cross(&v).norm_squared() < 1e-10 * u.norm_squared() * v.norm_squared()
        {
            continue;
        }
        let data = sample.iter().map(|&i| {
            let b = rays[i];
            let x = correspondences[i].1;
            cv_core::FeatureWorldMatch(
                cv::Unit::new_normalize(cv::Vector3::new(b.x, b.y, b.z)),
                cv_core::WorldPoint(cv::Vector4::new(x.x, x.y, x.z, 1.0)),
            )
        });
        for sol in lambda_twist::LambdaTwist::default().estimate(data) {
            let iso = sol.isometry();
            let r = Matrix3::from_fn(|i, j| iso.rotation.matrix()[(i, j)]);
            let t = Vector3::new(
                iso.translation.vector.x,
                iso.translation.vector.y,
                iso.translation.vector.z,
            );
            if !r.iter().chain(t.iter()).all(|v| v.is_finite())
                || (r.determinant() - 1.0).abs() > 1e-5
            {
                continue;
            }
            let cand = Pose {
                rotation: UnitQuaternion::from_matrix(&r),
                translation: t,
            };
            let mut inliers = Vec::new();
            let mut score = 0.0;
            for (i, (px, pt)) in correspondences.iter().enumerate() {
                if let Some(err) = intrinsics.reprojection_error_px(&cand, pt, *px) {
                    let e2 = err * err;
                    if e2 < thresh2 {
                        inliers.push(i);
                        score += e2;
                    } else {
                        score += thresh2;
                    }
                } else {
                    score += thresh2;
                }
            }
            if inliers.len() > best_inliers.len()
                || (inliers.len() == best_inliers.len() && score < best_score)
            {
                best_score = score;
                best_inliers = inliers;
                best_pose = Some(cand);

                let ratio = (best_inliers.len() as f64 / n as f64).clamp(0.05, 0.999);
                let p_all = ratio.powi(3);
                if p_all > 1e-6 {
                    let needed = ((1.0 - 0.999f64).ln() / (1.0 - p_all).ln()).ceil() as usize;
                    adaptive_trials = adaptive_trials.min(needed.max(64));
                }
            }
        }
    }

    let mut pose = best_pose?;
    if best_inliers.len() < 6 {
        return None;
    }
    pose = refine_pose_lm(intrinsics, pose, correspondences, &best_inliers, 15);

    // Recompute inliers after nonlinear refinement.
    let refined_inliers: Vec<usize> = correspondences
        .iter()
        .enumerate()
        .filter_map(|(i, (px, pt))| {
            let e = intrinsics.reprojection_error_px(&pose, pt, *px)?;
            (e < reproj_thresh_px).then_some(i)
        })
        .collect();
    if refined_inliers.len() < 6 {
        return None;
    }
    Some((pose, refined_inliers))
}

/// Levenberg-Marquardt nonlinear pose refinement on inlier 2D-3D correspondences (Huber loss).
pub fn refine_pose_lm(
    intrinsics: &Intrinsics,
    mut pose: Pose,
    correspondences: &[([f64; 2], Vector3<f64>)],
    inliers: &[usize],
    iters: usize,
) -> Pose {
    let huber = 3.0;
    let mut lambda = 1e-3;

    let eval_cost = |p: &Pose| -> f64 {
        let mut total = 0.0;
        for &idx in inliers {
            let (px, pt) = correspondences[idx];
            if let Some(proj) = intrinsics.project(p, &pt) {
                let r = ((proj.x - px[0]).powi(2) + (proj.y - px[1]).powi(2)).sqrt();
                total += if r <= huber {
                    0.5 * r * r
                } else {
                    huber * (r - 0.5 * huber)
                };
            } else {
                total += 1e6;
            }
        }
        total
    };

    let mut current_cost = eval_cost(&pose);
    for _ in 0..iters {
        let mut h = Matrix6::<f64>::zeros();
        let mut g = Vector6::<f64>::zeros();

        for &idx in inliers {
            let (px, pt) = correspondences[idx];
            let rot_p = pose.rotation * pt;
            let c = rot_p + pose.translation;
            if c.z <= 1e-6 {
                continue;
            }
            let inv_z = 1.0 / c.z;
            let inv_z2 = inv_z * inv_z;
            let u = intrinsics.fx * c.x * inv_z + intrinsics.cx;
            let v = intrinsics.fy * c.y * inv_z + intrinsics.cy;
            let res = Vector2::new(u - px[0], v - px[1]);
            let r_norm = res.norm();
            let w = if r_norm > huber { huber / r_norm } else { 1.0 };

            let j_proj = SMatrix::<f64, 2, 3>::new(
                intrinsics.fx * inv_z,
                0.0,
                -intrinsics.fx * c.x * inv_z2,
                0.0,
                intrinsics.fy * inv_z,
                -intrinsics.fy * c.y * inv_z2,
            );
            let j_rot = j_proj * (-skew(&rot_p));
            let mut j = SMatrix::<f64, 2, 6>::zeros();
            j.fixed_view_mut::<2, 3>(0, 0).copy_from(&j_rot);
            j.fixed_view_mut::<2, 3>(0, 3).copy_from(&j_proj);

            h += (j.transpose() * j) * w;
            g += (j.transpose() * res) * w;
        }

        let mut damped = h;
        for k in 0..6 {
            damped[(k, k)] += lambda * (damped[(k, k)].max(1e-6));
        }
        let Some(dx) = damped.lu().solve(&(-g)) else {
            lambda *= 10.0;
            continue;
        };
        if !dx.iter().all(|v| v.is_finite()) {
            break;
        }
        let d_rot = UnitQuaternion::from_scaled_axis(Vector3::new(dx[0], dx[1], dx[2]));
        let cand = Pose {
            rotation: d_rot * pose.rotation,
            translation: pose.translation + Vector3::new(dx[3], dx[4], dx[5]),
        };
        let next_cost = eval_cost(&cand);
        if next_cost < current_cost {
            pose = cand;
            current_cost = next_cost;
            lambda = (lambda * 0.3).max(1e-7);
            if dx.norm() < 1e-7 {
                break;
            }
        } else {
            lambda = (lambda * 5.0).min(1e7);
        }
    }
    pose
}
