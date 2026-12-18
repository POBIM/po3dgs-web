//! Rig-aware SE(3) camera pose refinement during 3DGS training.
//!
//! Paired dual-fisheye frames (`front_NNNNNN` + `back_NNNNNN`) and panorama faces
//! (`body_NNNNNN_face_K`) share a single 6-DOF rigid body correction keyed by
//! [`super::exposure::frame_key`], rotating around the rig midpoint so the stereo
//! baseline and relative lens angle stay rigidly locked.
use std::collections::BTreeMap;

use crate::dataset::{View, camera::Camera};

const BETA1: f64 = 0.9;
const BETA2: f64 = 0.999;
const EPS: f64 = 1e-8;
/// Gentle L2 anchor pulling refined poses toward the SfM prior (prevents drift
/// on sky-dominated or poorly constrained frames).
const REG_ROT: f64 = 1e-4;
const REG_TRANS: f64 = 1e-4;
/// Hard safety bounds from SfM prior: ~2.86° rotation and bounded translation.
const MAX_ROT_RAD: f64 = 0.05;
const MAX_STEP_ROT_RAD: f64 = 0.002;

#[derive(Clone, Debug)]
struct RigState {
    q_delta: glam::DQuat,
    trans: glam::DVec3,
    m: [f64; 6],
    v: [f64; 6],
    t: u32,
}

impl Default for RigState {
    fn default() -> Self {
        Self {
            q_delta: glam::DQuat::IDENTITY,
            trans: glam::DVec3::ZERO,
            m: [0.0; 6],
            v: [0.0; 6],
            t: 0,
        }
    }
}

pub(crate) struct PoseRefiner {
    pivots: BTreeMap<String, glam::DVec3>,
    states: BTreeMap<String, RigState>,
    max_trans: f64,
    pub(crate) updates: u64,
}

impl PoseRefiner {
    pub(crate) fn from_views(views: &[View], scene_scale: f32) -> Self {
        let mut sums: BTreeMap<String, (glam::DVec3, u32)> = BTreeMap::new();
        for view in views {
            let key = super::exposure::frame_key(&view.name);
            let entry = sums.entry(key).or_insert((glam::DVec3::ZERO, 0));
            entry.0 += view.camera.position.as_dvec3();
            entry.1 += 1;
        }
        let pivots = sums
            .into_iter()
            .map(|(k, (sum, n))| (k, sum / f64::from(n.max(1))))
            .collect();
        let scale = f64::from(scene_scale.max(1e-3));
        let max_trans = (0.02 * scale).clamp(0.02, 1.0);
        Self {
            pivots,
            states: BTreeMap::new(),
            max_trans,
            updates: 0,
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.states.is_empty()
    }

    pub(crate) fn camera_for(&self, view_name: &str, base: &Camera) -> Camera {
        let key = super::exposure::frame_key(view_name);
        let Some(state) = self.states.get(&key) else {
            return *base;
        };
        let pivot = self
            .pivots
            .get(&key)
            .copied()
            .unwrap_or_else(|| base.position.as_dvec3());
        apply_rig_delta(base, pivot, state.q_delta, state.trans)
    }

    /// Update the rig pose for `view_name` using world-space camera gradients
    /// `grad_cam = [dL/dp_x, dL/dp_y, dL/dp_z, dL/dw_x, dL/dw_y, dL/dw_z]`
    /// evaluated at the current camera pose.
    pub(crate) fn update(
        &mut self,
        view_name: &str,
        base: &Camera,
        grad_cam: [f32; 6],
        lr_rot: f64,
        lr_trans: f64,
    ) {
        if lr_rot <= 0.0 && lr_trans <= 0.0 {
            return;
        }
        if !grad_cam.iter().all(|v| v.is_finite()) {
            return;
        }
        let key = super::exposure::frame_key(view_name);
        let pivot = *self
            .pivots
            .entry(key.clone())
            .or_insert_with(|| base.position.as_dvec3());
        let state = self.states.entry(key).or_default();

        let dp = glam::DVec3::new(grad_cam[0] as f64, grad_cam[1] as f64, grad_cam[2] as f64);
        let dw = glam::DVec3::new(grad_cam[3] as f64, grad_cam[4] as f64, grad_cam[5] as f64);

        // Chain rule from camera twist (at p_cam) to rig twist (at pivot + trans):
        //   p_cam = pivot + trans + q_delta * (p_0 - pivot)
        //   delta p_cam = eta_p + eta_w x (q_delta * (p_0 - pivot))
        //   => g_trans = dp, g_rot = dw + lever x dp
        let lever = state.q_delta * (base.position.as_dvec3() - pivot);
        let w_cur = state.q_delta.to_scaled_axis();
        let g_trans = dp + state.trans * REG_TRANS;
        let g_rot = dw + lever.cross(dp) + w_cur * REG_ROT;
        let g = [
            g_trans.x, g_trans.y, g_trans.z, g_rot.x, g_rot.y, g_rot.z,
        ];

        state.t += 1;
        let b1_corr = 1.0 - BETA1.powi(state.t as i32);
        let b2_corr = 1.0 - BETA2.powi(state.t as i32);
        let mut step = [0.0f64; 6];
        for i in 0..6 {
            state.m[i] = BETA1 * state.m[i] + (1.0 - BETA1) * g[i];
            state.v[i] = BETA2 * state.v[i] + (1.0 - BETA2) * g[i] * g[i];
            let m_hat = state.m[i] / b1_corr;
            let v_hat = state.v[i] / b2_corr;
            let lr = if i < 3 { lr_trans } else { lr_rot };
            step[i] = lr * m_hat / (v_hat.sqrt() + EPS);
        }

        // Per-step trust-region clip so no noisy outlier frame jumps abruptly.
        let mut d_trans = glam::DVec3::new(step[0], step[1], step[2]);
        let max_step_trans = self.max_trans * 0.05;
        let dt_len = d_trans.length();
        if dt_len > max_step_trans {
            d_trans *= max_step_trans / dt_len;
        }
        let mut d_rot = glam::DVec3::new(step[3], step[4], step[5]);
        let dr_len = d_rot.length();
        if dr_len > MAX_STEP_ROT_RAD {
            d_rot *= MAX_STEP_ROT_RAD / dr_len;
        }

        // Manifold update + hard safety clamp around SfM prior.
        state.trans -= d_trans;
        let t_len = state.trans.length();
        if t_len > self.max_trans {
            state.trans *= self.max_trans / t_len;
        }
        state.q_delta = (glam::DQuat::from_scaled_axis(-d_rot) * state.q_delta).normalize();
        let w_new = state.q_delta.to_scaled_axis();
        let w_len = w_new.length();
        if w_len > MAX_ROT_RAD {
            state.q_delta = glam::DQuat::from_scaled_axis(w_new * (MAX_ROT_RAD / w_len)).normalize();
        }
        self.updates += 1;
    }

    /// Export `[tx, ty, tz, wx, wy, wz]` per rig for checkpoint serialization.
    pub(crate) fn export_deltas(&self) -> BTreeMap<String, [f32; 6]> {
        self.states
            .iter()
            .map(|(k, s)| {
                let w = s.q_delta.to_scaled_axis();
                (
                    k.clone(),
                    [
                        s.trans.x as f32,
                        s.trans.y as f32,
                        s.trans.z as f32,
                        w.x as f32,
                        w.y as f32,
                        w.z as f32,
                    ],
                )
            })
            .collect()
    }

    pub(crate) fn restore_deltas(&mut self, deltas: &BTreeMap<String, [f32; 6]>) {
        self.states.clear();
        for (k, d) in deltas {
            if !d.iter().all(|v| v.is_finite()) {
                continue;
            }
            let trans = glam::DVec3::new(d[0] as f64, d[1] as f64, d[2] as f64);
            let w = glam::DVec3::new(d[3] as f64, d[4] as f64, d[5] as f64);
            self.states.insert(
                k.clone(),
                RigState {
                    q_delta: glam::DQuat::from_scaled_axis(w).normalize(),
                    trans,
                    ..Default::default()
                },
            );
        }
    }

    /// Summary statistics `(rigs, mean_rot_deg, max_rot_deg, mean_trans, max_trans)`.
    pub(crate) fn stats(&self) -> (usize, f64, f64, f64, f64) {
        if self.states.is_empty() {
            return (0, 0.0, 0.0, 0.0, 0.0);
        }
        let mut sum_r = 0.0;
        let mut max_r = 0.0f64;
        let mut sum_t = 0.0;
        let mut max_t = 0.0f64;
        for s in self.states.values() {
            let r_deg = s.q_delta.to_scaled_axis().length().to_degrees();
            let t_len = s.trans.length();
            sum_r += r_deg;
            max_r = max_r.max(r_deg);
            sum_t += t_len;
            max_t = max_t.max(t_len);
        }
        let n = self.states.len() as f64;
        (self.states.len(), sum_r / n, max_r, sum_t / n, max_t)
    }
}

/// Apply saved rig pose deltas during offline `posplats render`.
pub(crate) fn apply_saved_pose(
    deltas: &BTreeMap<String, [f32; 6]>,
    pivots: &BTreeMap<String, glam::DVec3>,
    view_name: &str,
    base: &Camera,
) -> Camera {
    let key = super::exposure::frame_key(view_name);
    let Some(d) = deltas.get(&key) else {
        return *base;
    };
    let trans = glam::DVec3::new(d[0] as f64, d[1] as f64, d[2] as f64);
    let q_delta = glam::DQuat::from_scaled_axis(glam::DVec3::new(
        d[3] as f64,
        d[4] as f64,
        d[5] as f64,
    ))
    .normalize();
    let pivot = pivots
        .get(&key)
        .copied()
        .unwrap_or_else(|| base.position.as_dvec3());
    apply_rig_delta(base, pivot, q_delta, trans)
}

pub(crate) fn compute_rig_pivots(views: &[View]) -> BTreeMap<String, glam::DVec3> {
    let mut sums: BTreeMap<String, (glam::DVec3, u32)> = BTreeMap::new();
    for view in views {
        let key = super::exposure::frame_key(&view.name);
        let entry = sums.entry(key).or_insert((glam::DVec3::ZERO, 0));
        entry.0 += view.camera.position.as_dvec3();
        entry.1 += 1;
    }
    sums.into_iter()
        .map(|(k, (sum, n))| (k, sum / f64::from(n.max(1))))
        .collect()
}

fn apply_rig_delta(
    base: &Camera,
    pivot: glam::DVec3,
    q_delta: glam::DQuat,
    trans: glam::DVec3,
) -> Camera {
    let rot = (q_delta * base.rotation.as_dquat()).normalize().as_quat();
    let pos = (pivot + q_delta * (base.position.as_dvec3() - pivot) + trans).as_vec3();
    Camera {
        position: pos,
        rotation: rot,
        ..*base
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rendering::kernels::camera_model::CameraModel;

    #[test]
    fn dual_fisheye_rig_stays_rigidly_locked_under_pose_updates() {
        let front_cam = Camera::new(
            glam::vec3(1.0, 0.0, 0.02),
            glam::Quat::IDENTITY,
            2.4,
            2.4,
            glam::vec2(0.5, 0.5),
            CameraModel::Pinhole,
        );
        let back_cam = Camera::new(
            glam::vec3(1.0, 0.0, -0.02),
            glam::Quat::from_rotation_y(std::f32::consts::PI),
            2.4,
            2.4,
            glam::vec2(0.5, 0.5),
            CameraModel::Pinhole,
        );
        let mut refiner = PoseRefiner::from_views(&[], 10.0);
        refiner
            .pivots
            .insert("frame_000042".into(), glam::DVec3::new(1.0, 0.0, 0.0));
        let baseline_before = (front_cam.position - back_cam.position).length();
        for _ in 0..20 {
            refiner.update(
                "front_000042.jpg",
                &front_cam,
                [0.2, -0.1, 0.05, 0.3, -0.2, 0.15],
                5e-4,
                5e-4,
            );
        }
        let f_after = refiner.camera_for("front_000042.jpg", &front_cam);
        let b_after = refiner.camera_for("back_000042.jpg", &back_cam);
        let baseline_after = (f_after.position - b_after.position).length();
        assert!(
            (baseline_after - baseline_before).abs() < 1e-5,
            "rig baseline drifted: {baseline_before} vs {baseline_after}"
        );
        // Relative rotation between front and back must remain 180 degrees.
        let rel_before = front_cam.rotation.inverse() * back_cam.rotation;
        let rel_after = f_after.rotation.inverse() * b_after.rotation;
        assert!(rel_before.angle_between(rel_after) < 1e-5);
        // Export + restore roundtrip preserves exact camera.
        let exported = refiner.export_deltas();
        let mut restored = PoseRefiner::from_views(&[], 10.0);
        restored.pivots = refiner.pivots.clone();
        restored.restore_deltas(&exported);
        let f_restored = restored.camera_for("front_000042.jpg", &front_cam);
        assert!((f_restored.position - f_after.position).length() < 1e-6);
        assert!(f_restored.rotation.angle_between(f_after.rotation) < 1e-6);
    }
}
