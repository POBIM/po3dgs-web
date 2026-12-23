// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap src/dual_fisheye.rs (f4d9086); see NOTICE.
//! Phase-1 rigid-rig coupling for synchronized dual-fisheye (OSV) scenes.
//!
//! An OSV scene models front and back fisheye lenses as paired pinhole bodies
//! sharing capture timestamps (`front_NNNNNN.jpg` / `back_NNNNNN.jpg` or matching
//! `order` / `order + 10000` across two `OPENCV_FISHEYE` sensors). Because the two
//! lenses are rigidly mounted on one camera body, their relative rotation and local
//! baseline remain constant across the capture.

use crate::{
    ba::skew,
    geometry::Pose,
    model::Model,
    scene::Scene,
};
use nalgebra::{Matrix3, SMatrix, UnitQuaternion, Vector3};
use std::collections::BTreeMap;

/// Minimum registered lens pairs needed before estimating a shared rig transform.
pub const MIN_RIG_PAIRS: usize = 6;
/// Maximum angle between front +Z and back -Z during incremental registration (degrees).
pub const REGISTRATION_AXIS_LIMIT_DEG: f64 = 15.0;
/// Maximum angle between front +Z and back -Z for post-mapping audit (matches `osv_poses.rs`).
pub const AUDIT_AXIS_LIMIT_DEG: f64 = 8.0;
/// Maximum rotation deviation from the estimated rig rotation during registration (degrees).
const REGISTRATION_ROT_LIMIT_DEG: f64 = 12.0;
/// Fallback order offset used by `osv_scene` when view names are synthetic.
const OSV_BACK_ORDER: u32 = 10000;

/// Synchronized front/back lens pairing inferred from a dual-fisheye `Scene`.
#[derive(Clone, Debug)]
pub struct DualFisheyeRig {
    /// `(front_body, back_body)` sorted by capture order.
    pub pairs: Vec<(u32, u32)>,
    /// Maps each paired body to its partner at the same timestamp.
    pub partner: BTreeMap<u32, u32>,
    /// `true` for front-lens bodies, `false` for back-lens bodies.
    pub is_front: BTreeMap<u32, bool>,
    /// Sequential instant index `0..pairs.len()` shared by each `(front, back)` pair.
    pub instant: BTreeMap<u32, usize>,
}

/// Robust estimate of the shared rigid transform between front and back lenses.
///
/// Convention:
/// - `back_from_front`: `R_back ≈ back_from_front * R_front`
/// - `baseline_in_front`: `R_front * (center_back - center_front) ≈ baseline_in_front`
#[derive(Clone, Debug)]
pub struct RigEstimate {
    pub back_from_front: UnitQuaternion<f64>,
    pub baseline_in_front: Vector3<f64>,
    pub median_step: Option<f64>,
    pub median_position_error: f64,
    pub mad_position_error: f64,
    pub position_limit: f64,
    pub paired: usize,
}

/// Post-mapping rig consistency audit (mirrors `PO3DGS`'s `osv_poses.rs` checks).
#[derive(Clone, Debug, serde::Serialize)]
pub struct RigAudit {
    pub paired: usize,
    pub broken_pairs: usize,
    pub broken_intervals: usize,
    pub max_position_error: f64,
    pub position_limit: Option<f64>,
    pub max_axis_error_deg: f64,
    pub median_step: Option<f64>,
}

fn median(mut values: Vec<f64>) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_unstable_by(f64::total_cmp);
    let mid = values.len() / 2;
    Some(0.5 * (values[mid] + values[(values.len() - 1) / 2]))
}

/// Angle in degrees between front optical axis (+Z) and opposite of back optical axis (-Z).
pub fn axis_error_deg(front: &Pose, back: &Pose) -> f64 {
    let front_axis = front.rotation.inverse() * Vector3::z();
    let back_axis = back.rotation.inverse() * Vector3::z();
    front_axis.dot(&-back_axis).clamp(-1., 1.).acos().to_degrees()
}

/// Local baseline of `back` relative to `front`, expressed in the front camera frame.
pub fn local_baseline(front: &Pose, back: &Pose) -> Vector3<f64> {
    front.rotation * (back.center() - front.center())
}

/// Robust medoid of unit quaternions (minimizes median geodesic angle to all others).
fn medoid_rotation(rotations: &[UnitQuaternion<f64>]) -> UnitQuaternion<f64> {
    assert!(!rotations.is_empty());
    if rotations.len() <= 2 {
        return rotations[0];
    }
    // Bound quadratic work on very large captures by striding up to 128 candidates.
    let stride = rotations.len().div_ceil(128).max(1);
    let sample: Vec<_> = rotations.iter().step_by(stride).copied().collect();
    let mut best_q = sample[0];
    let mut best_score = f64::INFINITY;
    for &q in &sample {
        let mut angles: Vec<f64> = sample.iter().map(|r| q.angle_to(r)).collect();
        angles.sort_unstable_by(f64::total_cmp);
        let score = angles[angles.len() / 2];
        if score < best_score {
            best_score = score;
            best_q = q;
        }
    }
    best_q
}

impl DualFisheyeRig {
    /// Detects a synchronized dual-fisheye scene (`pinhole` with two `OPENCV_FISHEYE` sensors).
    pub fn from_scene(scene: &Scene) -> Option<Self> {
        if scene.kind != "pinhole" || scene.sensors.len() != 2 {
            return None;
        }
        if !scene.sensors.iter().all(|s| s.model == "OPENCV_FISHEYE") {
            return None;
        }
        if !scene.frames.iter().all(|f| f.views.len() == 1) {
            return None;
        }
        let s0 = scene.sensors[0].id;
        let s1 = scene.sensors[1].id;

        // Prefer explicit `front_<suffix>` / `back_<suffix>` view name pairing.
        let mut by_front_key: BTreeMap<String, (u32, u32, u32)> = BTreeMap::new();
        let mut by_back_key: BTreeMap<String, (u32, u32, u32)> = BTreeMap::new();
        for f in &scene.frames {
            let v = &f.views[0];
            if let Some(rest) = v.name.strip_prefix("front_") {
                by_front_key.insert(rest.to_string(), (f.id, f.order, v.sensor_id));
            } else if let Some(rest) = v.name.strip_prefix("back_") {
                by_back_key.insert(rest.to_string(), (f.id, f.order, v.sensor_id));
            }
        }
        let mut pairs: Vec<(u32, u32, u32)> = Vec::new();
        if !by_front_key.is_empty() && !by_back_key.is_empty() {
            for (key, &(fid, forder, fsensor)) in &by_front_key {
                if let Some(&(bid, _border, bsensor)) = by_back_key.get(key) {
                    if fsensor != bsensor {
                        pairs.push((forder, fid, bid));
                    }
                }
            }
        }
        // Fallback for synthetic tests without `front_`/`back_` file names: match `order` + `OSV_BACK_ORDER`.
        if pairs.len() < 3 {
            pairs.clear();
            let mut first_stream: BTreeMap<u32, u32> = BTreeMap::new();
            let mut second_stream: BTreeMap<u32, u32> = BTreeMap::new();
            for f in &scene.frames {
                let sensor = f.views[0].sensor_id;
                if sensor == s0 {
                    first_stream.insert(f.order, f.id);
                } else if sensor == s1 {
                    second_stream.insert(f.order, f.id);
                }
            }
            for (&order, &fid) in &first_stream {
                if let Some(&bid) = second_stream.get(&(order + OSV_BACK_ORDER)) {
                    pairs.push((order, fid, bid));
                }
            }
        }
        if pairs.len() < 3 {
            return None;
        }
        pairs.sort_by_key(|&(order, fid, bid)| (order, fid, bid));
        let mut partner = BTreeMap::new();
        let mut is_front = BTreeMap::new();
        let mut instant = BTreeMap::new();
        let mut clean_pairs = Vec::with_capacity(pairs.len());
        for (idx, (_, fid, bid)) in pairs.into_iter().enumerate() {
            partner.insert(fid, bid);
            partner.insert(bid, fid);
            is_front.insert(fid, true);
            is_front.insert(bid, false);
            instant.insert(fid, idx);
            instant.insert(bid, idx);
            clean_pairs.push((fid, bid));
        }
        Some(Self {
            pairs: clean_pairs,
            partner,
            is_front,
            instant,
        })
    }

    pub fn partner_of(&self, body: u32) -> Option<u32> {
        self.partner.get(&body).copied()
    }

    pub fn body_is_front(&self, body: u32) -> Option<bool> {
        self.is_front.get(&body).copied()
    }

    /// Median consecutive camera step along either lens stream from currently registered poses.
    pub fn median_stream_step(&self, poses: &BTreeMap<u32, Pose>) -> Option<f64> {
        let mut steps = Vec::new();
        for w in self.pairs.windows(2) {
            for (a, b) in [(w[0].0, w[1].0), (w[0].1, w[1].1)] {
                if let (Some(pa), Some(pb)) = (poses.get(&a), poses.get(&b)) {
                    let d = (pb.center() - pa.center()).norm();
                    if d.is_finite() && d > 1e-8 {
                        steps.push(d);
                    }
                }
            }
        }
        median(steps)
    }

    /// Robustly estimates the shared rig transform from currently registered `(front, back)` pairs.
    pub fn estimate(&self, poses: &BTreeMap<u32, Pose>) -> Option<RigEstimate> {
        let mut valid_samples = Vec::new();
        let mut midpoints: Vec<(usize, Vector3<f64>)> = Vec::new();
        for (idx, &(f, b)) in self.pairs.iter().enumerate() {
            let (Some(pf), Some(pb)) = (poses.get(&f), poses.get(&b)) else {
                continue;
            };
            let cf = pf.center();
            let cb = pb.center();
            midpoints.push((idx, 0.5 * (cf + cb)));
            // Keep only physically plausible opposite-facing pairs when estimating the consensus rig.
            if axis_error_deg(pf, pb) <= REGISTRATION_AXIS_LIMIT_DEG {
                valid_samples.push((pb.rotation * pf.rotation.inverse(), local_baseline(pf, pb)));
            }
        }
        if valid_samples.len() < MIN_RIG_PAIRS {
            return None;
        }
        let rotations: Vec<_> = valid_samples.iter().map(|(r, _)| *r).collect();
        let back_from_front = medoid_rotation(&rotations);
        let bx = median(valid_samples.iter().map(|(_, v)| v.x).collect())?;
        let by = median(valid_samples.iter().map(|(_, v)| v.y).collect())?;
        let bz = median(valid_samples.iter().map(|(_, v)| v.z).collect())?;
        let baseline_in_front = Vector3::new(bx, by, bz);

        let errors: Vec<f64> = valid_samples
            .iter()
            .map(|(_, v)| (v - baseline_in_front).norm())
            .collect();
        let median_position_error = median(errors.clone())?;
        let mad_position_error = median(
            errors
                .iter()
                .map(|&e| (e - median_position_error).abs())
                .collect(),
        )?;

        let mut pair_steps = Vec::new();
        for w in midpoints.windows(2) {
            if w[1].0 == w[0].0 + 1 {
                let d = (w[1].1 - w[0].1).norm();
                if d.is_finite() {
                    pair_steps.push(d);
                }
            }
        }
        let median_step = median(pair_steps).or_else(|| self.median_stream_step(poses));
        // Matches `osv_poses.rs` scale-free adaptive limit.
        let position_limit = (0.12 * median_step.unwrap_or(0.0))
            .max(0.75 * baseline_in_front.norm())
            .max(median_position_error + 6.0 * mad_position_error);

        Some(RigEstimate {
            back_from_front,
            baseline_in_front,
            median_step,
            median_position_error,
            mad_position_error,
            position_limit,
            paired: valid_samples.len(),
        })
    }

    /// Predicts `body`'s pose from its registered partner using the shared rig estimate.
    pub fn predict_pose(
        &self,
        body: u32,
        poses: &BTreeMap<u32, Pose>,
        est: &RigEstimate,
    ) -> Option<Pose> {
        let partner = self.partner_of(body)?;
        let partner_pose = poses.get(&partner)?;
        let is_front = self.body_is_front(body)?;
        if is_front {
            // R_front = R_rig^{-1} * R_back
            // c_front = c_back - R_front^{-1} * baseline_in_front
            let rotation = est.back_from_front.inverse() * partner_pose.rotation;
            let center = partner_pose.center() - rotation.inverse() * est.baseline_in_front;
            Some(Pose {
                rotation,
                translation: -(rotation * center),
            })
        } else {
            // R_back = R_rig * R_front
            // c_back = c_front + R_front^{-1} * baseline_in_front
            let rotation = est.back_from_front * partner_pose.rotation;
            let center = partner_pose.center() + partner_pose.rotation.inverse() * est.baseline_in_front;
            Some(Pose {
                rotation,
                translation: -(rotation * center),
            })
        }
    }

    /// Checks whether candidate `pose` for `body` is physically consistent with its already-registered partner.
    /// Returns `true` if `body` has no registered partner yet.
    pub fn registration_pose_ok(
        &self,
        body: u32,
        pose: &Pose,
        poses: &BTreeMap<u32, Pose>,
    ) -> bool {
        let (Some(partner), Some(is_front)) = (self.partner_of(body), self.body_is_front(body)) else {
            return true;
        };
        let Some(partner_pose) = poses.get(&partner) else {
            return true;
        };
        let (front, back) = if is_front {
            (pose, partner_pose)
        } else {
            (partner_pose, pose)
        };
        // Scale-free physical invariant: dual-fisheye optical axes always point ~180 deg apart.
        if axis_error_deg(front, back) > REGISTRATION_AXIS_LIMIT_DEG {
            return false;
        }
        if let Some(est) = self.estimate(poses) {
            let rel_rot = back.rotation * front.rotation.inverse();
            if rel_rot.angle_to(&est.back_from_front).to_degrees() > REGISTRATION_ROT_LIMIT_DEG {
                return false;
            }
            let pos_err = (local_baseline(front, back) - est.baseline_in_front).norm();
            // Slightly looser than post-BA check so unoptimized PnP poses in the right basin pass.
            let reg_limit = (est.position_limit * 2.5)
                .max(0.5 * est.median_step.unwrap_or(0.0))
                .max(2.0 * est.baseline_in_front.norm())
                .max(1e-4);
            return pos_err <= reg_limit;
        }
        // Before MIN_RIG_PAIRS exist, still reject wild teleports far larger than typical camera motion.
        if let Some(step) = self.median_stream_step(poses) {
            let dist = (back.center() - front.center()).norm();
            if dist > (5.0 * step).max(1e-3) {
                return false;
            }
        }
        true
    }

    /// Audits all registered `(front, back)` pairs in `model` using `osv_poses.rs`-equivalent gates.
    pub fn audit(&self, model: &Model) -> RigAudit {
        let est = self.estimate(&model.poses);
        let mut paired = 0usize;
        let mut broken_pairs = 0usize;
        let mut max_pos = 0.0f64;
        let mut max_axis = 0.0f64;
        let mut outside: Vec<(usize, bool, f64, f64)> = Vec::new();
        for (idx, &(f, b)) in self.pairs.iter().enumerate() {
            let (Some(pf), Some(pb)) = (model.poses.get(&f), model.poses.get(&b)) else {
                continue;
            };
            paired += 1;
            let axis = axis_error_deg(pf, pb);
            max_axis = max_axis.max(axis);
            let pos = est
                .as_ref()
                .map(|e| (local_baseline(pf, pb) - e.baseline_in_front).norm())
                .unwrap_or(0.0);
            max_pos = max_pos.max(pos);
            let bad = axis > AUDIT_AXIS_LIMIT_DEG
                || est.as_ref().is_some_and(|e| pos > e.position_limit);
            if bad {
                broken_pairs += 1;
            }
            outside.push((idx, bad, pos, axis));
        }
        let pos_limit = est.as_ref().map(|e| e.position_limit);
        let mut broken_intervals = 0usize;
        for run in outside.chunk_by(|a, b| a.1 && b.1 && b.0 == a.0 + 1) {
            if !run[0].1 {
                continue;
            }
            let severe = run.len() >= 3
                || run.iter().any(|&(_, _, pos, axis)| {
                    pos_limit.is_some_and(|l| pos > 3.0 * l) || axis > 2.0 * AUDIT_AXIS_LIMIT_DEG
                });
            if severe {
                broken_intervals += 1;
            }
        }
        RigAudit {
            paired,
            broken_pairs,
            broken_intervals,
            max_position_error: max_pos,
            position_limit: pos_limit,
            max_axis_error_deg: max_axis,
            median_step: est.and_then(|e| e.median_step),
        }
    }
}

/// Inverse left Jacobian of SO(3): `log(exp(dphi) * exp(r)) ≈ r + J_l^{-1}(r) * dphi`.
fn so3_left_jacobian_inv(r: Vector3<f64>) -> Matrix3<f64> {
    let theta = r.norm();
    let k = skew(r);
    let coeff = if theta < 1e-5 {
        1.0 / 12.0 + theta * theta / 720.0
    } else {
        1.0 / (theta * theta) - (1.0 + theta.cos()) / (2.0 * theta * theta.sin())
    };
    Matrix3::identity() - 0.5 * k + coeff * (k * k)
}

/// 6-vector rig residual `[r_rot (rad), r_pos (scene units)]` and exact analytic Jacobians
/// w.r.t. front pose `[dw_f, dt_f]`, back pose `[dw_b, dt_b]`, and shared rig `[dw_r, db_r]`.
///
/// Matches `pinhole_ba.rs` update convention:
/// - `R' = exp(dw) * R`, `t' = t + dt`
/// - `R_rig' = exp(dw_r) * R_rig`, `b_rig' = b_rig + db_r`
pub fn rig_residual_and_jacobians(
    front: &Pose,
    back: &Pose,
    back_from_front: &UnitQuaternion<f64>,
    baseline_in_front: Vector3<f64>,
) -> (
    nalgebra::SVector<f64, 6>,
    SMatrix<f64, 6, 6>,
    SMatrix<f64, 6, 6>,
    SMatrix<f64, 6, 6>,
) {
    let r_f = front.rotation.to_rotation_matrix();
    let r_b = back.rotation.to_rotation_matrix();
    let r_bf = back.rotation * front.rotation.inverse();
    let r_bf_mat = *r_bf.to_rotation_matrix().matrix();
    let r_err = r_bf * back_from_front.inverse();
    let r_err_mat = *r_err.to_rotation_matrix().matrix();
    let r_rot = r_err.scaled_axis();
    let jl_inv = so3_left_jacobian_inv(r_rot);

    // r_pos = R_f * (c_b - c_f) - b_rig = t_f + q - b_rig, where q = -R_f * R_b^T * t_b.
    let r_fb_mat = r_f.matrix() * r_b.matrix().transpose();
    let q = -(r_fb_mat * back.translation);
    let r_pos = front.translation + q - baseline_in_front;

    let mut res = nalgebra::SVector::<f64, 6>::zeros();
    res.fixed_rows_mut::<3>(0).copy_from(&r_rot);
    res.fixed_rows_mut::<3>(3).copy_from(&r_pos);

    let mut j_front = SMatrix::<f64, 6, 6>::zeros();
    j_front
        .fixed_view_mut::<3, 3>(0, 0)
        .copy_from(&(-jl_inv * r_bf_mat));
    j_front.fixed_view_mut::<3, 3>(3, 0).copy_from(&(-skew(q)));
    j_front
        .fixed_view_mut::<3, 3>(3, 3)
        .copy_from(&Matrix3::identity());

    let mut j_back = SMatrix::<f64, 6, 6>::zeros();
    j_back.fixed_view_mut::<3, 3>(0, 0).copy_from(&jl_inv);
    j_back
        .fixed_view_mut::<3, 3>(3, 0)
        .copy_from(&(-r_fb_mat * skew(back.translation)));
    j_back.fixed_view_mut::<3, 3>(3, 3).copy_from(&(-r_fb_mat));

    let mut j_rig = SMatrix::<f64, 6, 6>::zeros();
    j_rig
        .fixed_view_mut::<3, 3>(0, 0)
        .copy_from(&(-jl_inv * r_err_mat));
    j_rig
        .fixed_view_mut::<3, 3>(3, 3)
        .copy_from(&(-Matrix3::identity()));

    (res, j_front, j_back, j_rig)
}

/// Summary of collapsing a 2N-body OSV scene + cached features/pairs into an N-body `fisheye_rig`.
#[derive(Clone, Debug, serde::Serialize)]
pub struct RigCollapseStats {
    pub instants: usize,
    pub input_pairs: usize,
    pub output_pairs: usize,
    pub hand_eye_pairs: usize,
    pub hand_eye_median_deg: f64,
    pub cross_lens_conflicts: usize,
    pub initial_body_from_back_qwxyz: [f64; 4],
}

/// Estimates `R_2 = body_from_back_sensor` from co-verified `(front_i, front_j)` and `(back_i, back_j)`
/// relative rotations via Hand-Eye equation `R_ff * R_2 = R_2 * R_bb`.
fn estimate_hand_eye_rotation(
    rot_pairs: &[(UnitQuaternion<f64>, UnitQuaternion<f64>)],
) -> (UnitQuaternion<f64>, f64) {
    // Default Osmo 360 physical mounting: back lens rotated ~180 deg around Y relative to front.
    let candidates = [
        UnitQuaternion::from_axis_angle(&Vector3::y_axis(), std::f64::consts::PI),
        UnitQuaternion::from_axis_angle(&Vector3::x_axis(), std::f64::consts::PI),
        UnitQuaternion::from_axis_angle(&Vector3::z_axis(), std::f64::consts::PI),
        UnitQuaternion::identity(),
    ];
    let eval_median = |r2: &UnitQuaternion<f64>| -> f64 {
        let mut errs: Vec<f64> = rot_pairs
            .iter()
            .map(|(r_ff, r_bb)| (r_ff * *r2 * r_bb.inverse() * r2.inverse()).angle())
            .collect();
        if errs.is_empty() {
            return 0.0;
        }
        errs.sort_unstable_by(f64::total_cmp);
        errs[errs.len() / 2]
    };
    let mut r2 = candidates[0];
    if rot_pairs.is_empty() {
        return (r2, 0.0);
    }
    let mut best_med = f64::INFINITY;
    for c in &candidates {
        let m = eval_median(c);
        if m < best_med {
            best_med = m;
            r2 = *c;
        }
    }
    // Refine R_2 on SO(3) using robust Huber Gauss-Newton over pairs with meaningful rotation.
    // Residual: e(R_2) = log(R_ff * R_2 * R_bb^{-1} * R_2^{-1}), with R_2' = exp(dw) * R_2.
    let huber = 1.0f64.to_radians();
    for _ in 0..25 {
        let mut h = Matrix3::zeros();
        let mut g = Vector3::zeros();
        let mut count = 0usize;
        for &(r_ff, r_bb) in rot_pairs {
            // Skip near-identity motion pairs (they carry no rotation-axis constraint).
            if r_ff.angle() < 1.0f64.to_radians() {
                continue;
            }
            let r_err = r_ff * r2 * r_bb.inverse() * r2.inverse();
            let err = r_err.scaled_axis();
            let norm = err.norm();
            if norm > 10.0f64.to_radians() {
                continue;
            }
            count += 1;
            let w = if norm <= huber { 1.0 } else { huber / norm };
            // d/dw [exp(dw) R_2 R_bb^{-1} R_2^{-1} exp(-dw)] -> R_ff * (I - R_2 R_bb^{-1} R_2^{-1})
            let r_bb_in_front = (r2 * r_bb.inverse() * r2.inverse()).to_rotation_matrix();
            let j = *r_ff.to_rotation_matrix().matrix()
                * (Matrix3::identity() - *r_bb_in_front.matrix());
            h += w * j.transpose() * j;
            g += w * j.transpose() * err;
        }
        if count < 3 {
            break;
        }
        for i in 0..3 {
            h[(i, i)] += 1e-6;
        }
        let Some(step) = h.cholesky().map(|c| c.solve(&-g)) else {
            break;
        };
        if !step.iter().all(|v| v.is_finite()) {
            break;
        }
        let trial = UnitQuaternion::from_scaled_axis(step) * r2;
        if eval_median(&trial) <= eval_median(&r2) + 1e-9 {
            r2 = trial;
            if step.norm() < 1e-8 {
                break;
            }
        } else {
            break;
        }
    }
    (r2, eval_median(&r2).to_degrees())
}

/// Collapses a legacy 2N-body OSV `Scene` + LoMa `data` and `pairs` into a native N-body
/// `kind: "fisheye_rig"` scene with merged 360-degree body-pairs and Hand-Eye initialized
/// `body_from_sensor_qwxyz` for the back lens.
pub fn collapse_to_fisheye_rig_into<F>(
    scene: &Scene,
    data: BTreeMap<u32, Vec<F>>,
    pairs: Vec<crate::matching::Pair>,
) -> anyhow::Result<(
    Scene,
    BTreeMap<u32, Vec<F>>,
    Vec<crate::matching::Pair>,
    RigCollapseStats,
)> {
    collapse_to_fisheye_rig_into_with_sensors(scene, data, pairs, None)
}

/// Same as [`collapse_to_fisheye_rig_into`], but reuses already-calibrated `fisheye_rig` sensors
/// (e.g. from the coarse pass into the fine pass) instead of re-estimating Hand-Eye rotation.
pub fn collapse_to_fisheye_rig_into_with_sensors<F>(
    scene: &Scene,
    mut data: BTreeMap<u32, Vec<F>>,
    pairs: Vec<crate::matching::Pair>,
    calibrated_sensors: Option<&[crate::scene::Sensor]>,
) -> anyhow::Result<(
    Scene,
    BTreeMap<u32, Vec<F>>,
    Vec<crate::matching::Pair>,
    RigCollapseStats,
)> {
    use crate::matching::{Match, Pair};
    use crate::scene::Frame;
    use anyhow::{Context, ensure};

    let rig = DualFisheyeRig::from_scene(scene).context("scene is not a dual-fisheye OSV capture")?;
    let frames_by_id: BTreeMap<u32, &Frame> = scene.frames.iter().map(|f| (f.id, f)).collect();
    let front_sensor_id = frames_by_id[&rig.pairs[0].0].views[0].sensor_id;
    let back_sensor_id = frames_by_id[&rig.pairs[0].1].views[0].sensor_id;
    ensure!(front_sensor_id != back_sensor_id, "front and back must use distinct sensors");

    // Map legacy body ID -> (rig_body_id, is_front)
    let mut old_to_rig: BTreeMap<u32, (u32, bool)> = BTreeMap::new();
    for (idx, &(fid, bid)) in rig.pairs.iter().enumerate() {
        let rig_id = idx as u32 + 1;
        old_to_rig.insert(fid, (rig_id, true));
        old_to_rig.insert(bid, (rig_id, false));
    }

    let (front_sensor, back_sensor, r_body_from_back, hand_eye_pairs, hand_eye_median_deg) =
        if let Some(sensors) = calibrated_sensors {
            let fs = sensors
                .iter()
                .find(|s| s.id == front_sensor_id)
                .context("calibrated front rig sensor missing")?
                .clone();
            let bs = sensors
                .iter()
                .find(|s| s.id == back_sensor_id)
                .context("calibrated back rig sensor missing")?
                .clone();
            let r2 = bs.rotation()?;
            (fs, bs, r2, 0usize, 0.0)
        } else {
            // Collect verified front-front and back-back rotations for Hand-Eye calibration.
            let mut ff_rot: BTreeMap<(u32, u32), UnitQuaternion<f64>> = BTreeMap::new();
            let mut bb_rot: BTreeMap<(u32, u32), UnitQuaternion<f64>> = BTreeMap::new();
            for p in &pairs {
                if p.verification.label != "valid_translation" {
                    continue;
                }
                let Some(pose) = &p.verification.pose else { continue };
                let (Some(&(ra, fa)), Some(&(rb, fb))) = (old_to_rig.get(&p.a), old_to_rig.get(&p.b)) else {
                    continue;
                };
                if ra == rb || fa != fb {
                    continue;
                }
                let (key, rot) = if ra < rb {
                    ((ra, rb), pose.rotation)
                } else {
                    ((rb, ra), pose.rotation.inverse())
                };
                if fa {
                    ff_rot.insert(key, rot);
                } else {
                    bb_rot.insert(key, rot);
                }
            }
            let co_rots: Vec<_> = ff_rot
                .iter()
                .filter_map(|(k, &r_ff)| bb_rot.get(k).map(|&r_bb| (r_ff, r_bb)))
                .collect();
            let (r2, med_deg) = estimate_hand_eye_rotation(&co_rots);
            let q2 = r2.quaternion();

            // Build native `fisheye_rig` sensors: sensor[0] = front (reference), sensor[1] = back.
            let mut fs = scene.sensor(front_sensor_id)?.clone();
            fs.body_from_sensor_qwxyz = [1.0, 0.0, 0.0, 0.0];
            fs.body_from_sensor_xyz = [0.0, 0.0, 0.0];
            let mut bs = scene.sensor(back_sensor_id)?.clone();
            bs.body_from_sensor_qwxyz = [q2.w, q2.i, q2.j, q2.k];
            bs.body_from_sensor_xyz = [0.0, 0.0, 0.0];
            (fs, bs, r2, co_rots.len(), med_deg)
        };
    let q2 = r_body_from_back.quaternion();

    let mut rig_frames = Vec::with_capacity(rig.pairs.len());
    let mut rig_data: BTreeMap<u32, Vec<F>> = BTreeMap::new();
    let mut back_feature_offset: BTreeMap<u32, usize> = BTreeMap::new();
    for (idx, &(fid, bid)) in rig.pairs.iter().enumerate() {
        let rig_id = idx as u32 + 1;
        let ff = frames_by_id[&fid];
        let bf = frames_by_id[&bid];
        rig_frames.push(Frame {
            id: rig_id,
            order: idx as u32,
            views: vec![ff.views[0].clone(), bf.views[0].clone()],
        });
        let mut combined = data.remove(&fid).unwrap_or_default();
        let offset = combined.len();
        back_feature_offset.insert(rig_id, offset);
        if let Some(mut b_feats) = data.remove(&bid) {
            combined.reserve_exact(b_feats.len());
            combined.append(&mut b_feats);
        }
        rig_data.insert(rig_id, combined);
    }
    drop(data);

    let rig_scene = Scene {
        schema_version: scene.schema_version,
        kind: "fisheye_rig".into(),
        image_root: scene.image_root.clone(),
        mask_root: scene.mask_root.clone(),
        sensors: vec![front_sensor, back_sensor],
        frames: rig_frames,
        ring_layout: None,
        ring_pitch_deg: None,
    };
    rig_scene.validate()?;

    let sensor_rot = |is_front: bool| -> UnitQuaternion<f64> {
        if is_front {
            UnitQuaternion::identity()
        } else {
            r_body_from_back
        }
    };

    // Remap every view-pair to body-pair `(ra, rb)` with `ra < rb` and body-frame relative pose.
    let input_pairs = pairs.len();
    let mut grouped: BTreeMap<(u32, u32), Vec<Pair>> = BTreeMap::new();
    for mut p in pairs {
        let (Some(&(ra, fa)), Some(&(rb, fb))) = (old_to_rig.get(&p.a), old_to_rig.get(&p.b)) else {
            continue;
        };
        if ra == rb {
            continue;
        }
        let swap = ra > rb;
        let (a, b, sa_front, sb_front) = if swap {
            (rb, ra, fb, fa)
        } else {
            (ra, rb, fa, fb)
        };
        let off_a = if sa_front { 0 } else { back_feature_offset[&a] };
        let off_b = if sb_front { 0 } else { back_feature_offset[&b] };
        let remap_match = |m: &mut Match| {
            let (ia, ib) = if swap { (m.b, m.a) } else { (m.a, m.b) };
            m.a = ia + off_a;
            m.b = ib + off_b;
        };
        for m in &mut p.matches {
            remap_match(m);
        }
        if let Some(v) = &mut p.seed_matches {
            for m in v {
                remap_match(m);
            }
        }
        if let Some(pose) = &p.verification.pose {
            // Convert raw pair pose (possibly inverted if swapped) from sensor frames to body frames:
            // R_cam_b * R_cam_a^{-1} = R_sb^{-1} R_body_rel R_sa => R_body_rel = R_sb * R_pair * R_sa^{-1}
            let raw = if swap {
                let r_inv = pose.rotation.inverse();
                Pose {
                    rotation: r_inv,
                    translation: -(r_inv * pose.translation),
                }
            } else {
                pose.clone()
            };
            let r_sa = sensor_rot(sa_front);
            let r_sb = sensor_rot(sb_front);
            let t_body = r_sb * raw.translation;
            p.verification.pose = Some(Pose {
                rotation: r_sb * raw.rotation * r_sa.inverse(),
                translation: if t_body.norm() > 1e-12 {
                    t_body.normalize()
                } else {
                    t_body
                },
            });
        }
        p.a = a;
        p.b = b;
        grouped.entry((a, b)).or_default().push(p);
    }

    // Merge co-located view-pairs of the same `(a, b)` into one unified 360-degree body pair.
    let mut merged_pairs = Vec::with_capacity(grouped.len());
    let mut cross_lens_conflicts = 0usize;
    for ((a, b), mut group) in grouped {
        group.sort_by_key(|p| {
            (
                p.verification.label != "valid_translation",
                std::cmp::Reverse(p.verification.inliers.len()),
                std::cmp::Reverse(p.matches.len()),
            )
        });
        let mut primary = group.remove(0);
        let primary_valid = primary.verification.label == "valid_translation";
        let primary_rot = primary.verification.pose.as_ref().map(|p| p.rotation);
        for other in group {
            if other.proposal == "loma-temporal-or-frozen" {
                primary.proposal = other.proposal.clone();
            }
            if primary_valid && other.verification.label == "valid_translation" {
                let agrees = primary_rot
                    .zip(other.verification.pose.as_ref().map(|p| p.rotation))
                    .is_some_and(|(r1, r2)| r1.angle_to(&r2).to_degrees() <= 8.0);
                if !agrees {
                    cross_lens_conflicts += 1;
                    continue;
                }
                let base = primary.matches.len();
                primary.matches.extend(other.matches);
                primary
                    .verification
                    .inliers
                    .extend(other.verification.inliers.into_iter().map(|i| base + i));
                if let (Some(ps), Some(os)) = (&mut primary.seed_matches, other.seed_matches) {
                    ps.extend(os);
                }
            } else if !primary_valid {
                primary.matches.extend(other.matches);
            }
        }
        merged_pairs.push(Pair { a, b, ..primary });
    }

    let stats = RigCollapseStats {
        instants: rig.pairs.len(),
        input_pairs,
        output_pairs: merged_pairs.len(),
        hand_eye_pairs,
        hand_eye_median_deg,
        cross_lens_conflicts,
        initial_body_from_back_qwxyz: [q2.w, q2.i, q2.j, q2.k],
    };
    Ok((rig_scene, rig_data, merged_pairs, stats))
}

/// Expands a solved N-body `fisheye_rig` model back into exact per-lens poses in the legacy
/// 2N-body `pinhole` scene (preserving exact non-central sensor extrinsics, calibrated intrinsics,
/// gauge identity, and zero front-back drift) for per-image stages (`coarse_to_fine::plan`,
/// fixed-pose LoMa completion, COLMAP export, and camera repair).
pub fn expand_rig_to_views(
    legacy_scene: &Scene,
    rig_model: &Model,
    rig_scene: &Scene,
) -> anyhow::Result<(Model, Scene)> {
    use crate::model::{Observation, Point};
    use anyhow::{Context, ensure};

    ensure!(rig_scene.is_rig(), "expected a fisheye_rig scene to expand");
    let rig = DualFisheyeRig::from_scene(legacy_scene)
        .context("legacy scene is not a dual-fisheye OSV capture")?;
    ensure!(
        rig.pairs.len() == rig_scene.frames.len(),
        "rig instant count mismatch: {} vs {}",
        rig.pairs.len(),
        rig_scene.frames.len()
    );
    let front_sensor_id = rig_scene.sensors[0].id;
    let back_sensor_id = rig_scene.sensors[1].id;
    let rig_front = rig_scene.sensor(front_sensor_id)?;
    let rig_back = rig_scene.sensor(back_sensor_id)?;

    let mut expanded_scene = legacy_scene.clone();
    for s in &mut expanded_scene.sensors {
        let cal = rig_scene.sensor(s.id)?;
        s.params = cal.params.clone();
        s.body_from_sensor_qwxyz = [1.0, 0.0, 0.0, 0.0];
        s.body_from_sensor_xyz = [0.0, 0.0, 0.0];
    }
    expanded_scene.validate()?;

    let mut poses = BTreeMap::new();
    for (idx, &(fid, bid)) in rig.pairs.iter().enumerate() {
        let rig_id = idx as u32 + 1;
        let Some(body_pose) = rig_model.poses.get(&rig_id) else {
            continue;
        };
        poses.insert(fid, rig_front.sensor_pose(body_pose)?);
        poses.insert(bid, rig_back.sensor_pose(body_pose)?);
    }
    let first_idx = rig_model.first.checked_sub(1).context("invalid rig first id")? as usize;
    let second_idx = rig_model.second.checked_sub(1).context("invalid rig second id")? as usize;
    let first = rig.pairs.get(first_idx).context("rig first out of range")?.0;
    let second = rig.pairs.get(second_idx).context("rig second out of range")?.0;
    ensure!(
        poses.contains_key(&first) && poses.contains_key(&second),
        "expanded rig missing gauge poses"
    );

    let mut points = Vec::with_capacity(rig_model.points.len());
    for p in &rig_model.points {
        let mut observations = Vec::with_capacity(p.observations.len());
        for o in &p.observations {
            let idx = o.body.checked_sub(1).context("invalid observation body id")? as usize;
            let &(fid, bid) = rig.pairs.get(idx).context("observation body out of range")?;
            let new_body = if o.sensor == front_sensor_id { fid } else { bid };
            let ray = expanded_scene.sensor(o.sensor)?.bearing(o.pixel[0], o.pixel[1])?;
            observations.push(Observation {
                body: new_body,
                sensor: o.sensor,
                feature: o.feature,
                ray,
                pixel: o.pixel,
            });
        }
        points.push(Point {
            id: p.id,
            xyz: p.xyz,
            rgb: p.rgb,
            observations,
        });
    }

    Ok((
        Model {
            poses,
            points,
            first,
            second,
        },
        expanded_scene,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{Frame, Sensor, View};

    fn fisheye_scene(n: u32) -> Scene {
        let sensor = |id| Sensor {
            id,
            model: "OPENCV_FISHEYE".into(),
            width: 1920,
            height: 1920,
            params: vec![523.16, 523.16, 960., 960., 0.06, 0.002, -0.004, -0.0006],
            body_from_sensor_qwxyz: [1., 0., 0., 0.], body_from_sensor_xyz: [0.; 3], known: None,
        };
        let mut frames = Vec::new();
        for i in 0..n {
            frames.push(Frame {
                id: i + 1,
                order: i,
                views: vec![View {
                    sensor_id: 1,
                    name: format!("front_{:06}.jpg", i + 1),
                    mask: None,
                }],
            });
        }
        for i in 0..n {
            frames.push(Frame {
                id: n + i + 1,
                order: OSV_BACK_ORDER + i,
                views: vec![View {
                    sensor_id: 2,
                    name: format!("back_{:06}.jpg", i + 1),
                    mask: None,
                }],
            });
        }
        Scene {
            schema_version: 1,
            kind: "pinhole".into(),
            image_root: ".".into(),
            mask_root: None,
            sensors: vec![sensor(1), sensor(2)],
            frames,
            ring_layout: None,
            ring_pitch_deg: None,
        }
    }

    #[test]
    fn rig_jacobians_match_finite_differences() {
        let front = Pose {
            rotation: UnitQuaternion::from_euler_angles(0.25, -0.6, 0.15),
            translation: Vector3::new(1.4, -2.1, 0.8),
        };
        let r_rig = UnitQuaternion::from_euler_angles(0.03, std::f64::consts::PI - 0.04, -0.02);
        let b_rig = Vector3::new(0.01, -0.02, -0.05);
        // Intentionally perturb `back` off the exact rig so r_rot != 0 and J_l^{-1} is exercised.
        let back = Pose {
            rotation: UnitQuaternion::from_euler_angles(0.18, -0.12, 0.09) * r_rig * front.rotation,
            translation: -(r_rig * front.rotation * (front.center() + front.rotation.inverse() * (b_rig + Vector3::new(0.3, -0.2, 0.4)))),
        };

        let (r0, jf, jb, jr) = rig_residual_and_jacobians(&front, &back, &r_rig, b_rig);
        let eps = 1e-6;
        let eval = |f: &Pose, b: &Pose, rr: &UnitQuaternion<f64>, br: Vector3<f64>| {
            rig_residual_and_jacobians(f, b, rr, br).0
        };
        for col in 0..6 {
            let mut d = Vector3::zeros();
            d[col % 3] = eps;
            // Front perturbation
            let (fp, fm) = if col < 3 {
                (
                    Pose { rotation: UnitQuaternion::from_scaled_axis(d) * front.rotation, translation: front.translation },
                    Pose { rotation: UnitQuaternion::from_scaled_axis(-d) * front.rotation, translation: front.translation },
                )
            } else {
                (
                    Pose { rotation: front.rotation, translation: front.translation + d },
                    Pose { rotation: front.rotation, translation: front.translation - d },
                )
            };
            let num_f = (eval(&fp, &back, &r_rig, b_rig) - eval(&fm, &back, &r_rig, b_rig)) / (2. * eps);
            assert!((num_f - jf.column(col)).norm() < 1e-6, "front col {col}: {num_f:?} vs {:?}", jf.column(col));

            // Back perturbation
            let (bp, bm) = if col < 3 {
                (
                    Pose { rotation: UnitQuaternion::from_scaled_axis(d) * back.rotation, translation: back.translation },
                    Pose { rotation: UnitQuaternion::from_scaled_axis(-d) * back.rotation, translation: back.translation },
                )
            } else {
                (
                    Pose { rotation: back.rotation, translation: back.translation + d },
                    Pose { rotation: back.rotation, translation: back.translation - d },
                )
            };
            let num_b = (eval(&front, &bp, &r_rig, b_rig) - eval(&front, &bm, &r_rig, b_rig)) / (2. * eps);
            assert!((num_b - jb.column(col)).norm() < 1e-6, "back col {col}: {num_b:?} vs {:?}", jb.column(col));

            // Rig perturbation
            let (rp, rm, brp, brm) = if col < 3 {
                (
                    UnitQuaternion::from_scaled_axis(d) * r_rig,
                    UnitQuaternion::from_scaled_axis(-d) * r_rig,
                    b_rig,
                    b_rig,
                )
            } else {
                (r_rig, r_rig, b_rig + d, b_rig - d)
            };
            let num_r = (eval(&front, &back, &rp, brp) - eval(&front, &back, &rm, brm)) / (2. * eps);
            assert!((num_r - jr.column(col)).norm() < 1e-6, "rig col {col}: {num_r:?} vs {:?}", jr.column(col));
        }
        assert!(r0.norm() > 0.1);
    }

    #[test]
    fn rig_detects_outliers_and_predicts_partner_pose() {
        let scene = fisheye_scene(10);
        let rig = DualFisheyeRig::from_scene(&scene).unwrap();
        assert_eq!(rig.pairs.len(), 10);
        let r_rig = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), std::f64::consts::PI);
        let baseline = Vector3::new(0.0, 0.0, -0.05);
        let mut poses = BTreeMap::new();
        for i in 0..9u32 {
            let rf = UnitQuaternion::from_euler_angles(0.02 * i as f64, 0.1 * i as f64, 0.0);
            let cf = Vector3::new(i as f64, 0.0, 0.0);
            let pf = Pose { rotation: rf, translation: -(rf * cf) };
            let rb = r_rig * rf;
            let cb = cf + rf.inverse() * baseline;
            let pb = Pose { rotation: rb, translation: -(rb * cb) };
            poses.insert(i + 1, pf);
            poses.insert(10 + i + 1, pb);
        }
        // Register only front_000010, then predict back_000010.
        let rf10 = UnitQuaternion::from_euler_angles(0.18, 0.9, 0.0);
        let cf10 = Vector3::new(9.0, 0.0, 0.0);
        let pf10 = Pose { rotation: rf10, translation: -(rf10 * cf10) };
        poses.insert(10, pf10.clone());

        let est = rig.estimate(&poses).unwrap();
        assert!((est.baseline_in_front - baseline).norm() < 1e-12);
        assert!(est.back_from_front.angle_to(&r_rig) < 1e-12);

        let pred = rig.predict_pose(20, &poses, &est).unwrap();
        let expected_cb = cf10 + rf10.inverse() * baseline;
        assert!((pred.center() - expected_cb).norm() < 1e-12);
        assert!(pred.rotation.angle_to(&(r_rig * rf10)) < 1e-12);
        assert!(rig.registration_pose_ok(20, &pred, &poses));

        // A teleported pose 25 units away is rejected.
        let jumped = Pose {
            rotation: pred.rotation,
            translation: -(pred.rotation * (expected_cb + Vector3::new(25.0, 0.0, 0.0))),
        };
        assert!(!rig.registration_pose_ok(20, &jumped, &poses));

        // A flipped pose looking in the same direction as front is rejected.
        let flipped = Pose {
            rotation: pf10.rotation,
            translation: -(pf10.rotation * expected_cb),
        };
        assert!(!rig.registration_pose_ok(20, &flipped, &poses));
    }

    #[test]
    fn expand_rig_to_views_preserves_gauge_extrinsics_and_zero_drift() {
        let legacy = fisheye_scene(4);
        let rig = DualFisheyeRig::from_scene(&legacy).unwrap();
        let r_back = UnitQuaternion::from_euler_angles(0.02, std::f64::consts::PI - 0.03, -0.01);
        let q = r_back.quaternion();
        let p_back = Vector3::new(0.005, -0.012, -0.055);
        let mut s_front = legacy.sensors[0].clone();
        s_front.params[0] = 528.4;
        let mut s_back = legacy.sensors[1].clone();
        s_back.params[0] = 526.1;
        s_back.body_from_sensor_qwxyz = [q.w, q.i, q.j, q.k];
        s_back.body_from_sensor_xyz = [p_back.x, p_back.y, p_back.z];
        let rig_frames = (0..4u32)
            .map(|i| Frame {
                id: i + 1,
                order: i,
                views: vec![
                    legacy.frames[i as usize].views[0].clone(),
                    legacy.frames[4 + i as usize].views[0].clone(),
                ],
            })
            .collect();
        let rig_scene = Scene {
            schema_version: 1,
            kind: "fisheye_rig".into(),
            image_root: ".".into(),
            mask_root: None,
            sensors: vec![s_front.clone(), s_back.clone()],
            frames: rig_frames,
            ring_layout: None,
            ring_pitch_deg: None,
        };
        rig_scene.validate().unwrap();

        let mut poses = BTreeMap::new();
        for i in 0..4u32 {
            let r = if i == 0 {
                UnitQuaternion::identity()
            } else {
                UnitQuaternion::from_euler_angles(0.03 * i as f64, 0.2 * i as f64, -0.02 * i as f64)
            };
            let c = Vector3::new(i as f64, 0.0, 0.0);
            poses.insert(i + 1, Pose { rotation: r, translation: -(r * c) });
        }
        let xyz = Vector3::new(1.5, 0.4, 3.2);
        let pf = poses[&1].transform(xyz);
        let pb = s_back.sensor_pose(&poses[&2]).unwrap().transform(xyz);
        let rig_model = Model {
            poses,
            points: vec![crate::model::Point {
                id: 1,
                xyz,
                rgb: [10, 20, 30],
                observations: vec![
                    crate::model::Observation {
                        body: 1,
                        sensor: 1,
                        feature: 11,
                        ray: pf.normalize(),
                        pixel: s_front.project(pf).unwrap(),
                    },
                    crate::model::Observation {
                        body: 2,
                        sensor: 2,
                        feature: 27,
                        ray: (s_back.rotation().unwrap() * pb).normalize(),
                        pixel: s_back.project(pb).unwrap(),
                    },
                ],
            }],
            first: 1,
            second: 2,
        };

        let (expanded, expanded_scene) = expand_rig_to_views(&legacy, &rig_model, &rig_scene).unwrap();
        assert_eq!(expanded_scene.kind, "pinhole");
        assert_eq!(expanded.poses.len(), 8);
        assert_eq!((expanded.first, expanded.second), (1, 2));
        assert!(expanded.poses[&1].translation.norm() < 1e-12);
        assert!((expanded.poses[&2].translation.norm() - 1.0).abs() < 1e-12);
        assert_eq!(expanded_scene.sensors[0].params[0], 528.4);
        assert_eq!(expanded_scene.sensors[1].params[0], 526.1);
        assert_eq!(expanded_scene.sensors[1].body_from_sensor_xyz, [0.0; 3]);
        assert_eq!(expanded_scene.sensors[1].body_from_sensor_qwxyz, [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(expanded.points[0].observations[0].body, 1);
        assert_eq!(expanded.points[0].observations[0].feature, 11);
        assert_eq!(expanded.points[0].observations[1].body, 6);
        assert_eq!(expanded.points[0].observations[1].feature, 27);

        let audit = rig.audit(&expanded);
        assert!(audit.max_position_error < 1e-12, "pos err {}", audit.max_position_error);
        assert_eq!(audit.broken_pairs, 0);

        // Reprojection error must be identical to the non-central rig model (exact 0 px).
        let q_rig = crate::ba::pinhole::quality(&rig_model, &rig_scene);
        let q_exp = crate::ba::pinhole::quality(&expanded, &expanded_scene);
        assert!(q_rig["median_px"].as_f64().unwrap() < 1e-9 && q_exp["median_px"].as_f64().unwrap() < 1e-9);
    }
}
