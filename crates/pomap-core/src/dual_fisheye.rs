// SPDX-License-Identifier: Apache-2.0
// Stands in for POMap src/dual_fisheye.rs (f4d9086); see NOTICE.
//! Dual-fisheye rigs are not supported here: [`DualFisheyeRig::from_scene`] finds none.
//!
//! The mapper, pixel bundle adjustment and consistency repair ask for a rig in a few places. This
//! file keeps those calls compiling unchanged. The types hold an [`Infallible`], so no value can
//! exist and the compiler drops the rig branches.
use crate::{geometry::Pose, model::Model, scene::Scene};
use nalgebra::{SMatrix, SVector, UnitQuaternion, Vector3};
use std::{collections::BTreeMap, convert::Infallible};

#[derive(Clone, Debug)]
pub struct DualFisheyeRig {
    pub pairs: Vec<(u32, u32)>,
    never: Infallible,
}

#[derive(Clone, Debug)]
pub struct RigEstimate {
    pub back_from_front: UnitQuaternion<f64>,
    pub baseline_in_front: Vector3<f64>,
    pub median_step: Option<f64>,
    #[allow(dead_code)]
    never: Infallible,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct RigAudit {
    pub broken_pairs: usize,
    pub broken_intervals: usize,
    #[serde(skip)]
    #[allow(dead_code)]
    never: Infallible,
}

impl DualFisheyeRig {
    pub fn from_scene(_scene: &Scene) -> Option<Self> {
        None
    }
    pub fn partner_of(&self, _body: u32) -> Option<u32> {
        match self.never {}
    }
    pub fn estimate(&self, _poses: &BTreeMap<u32, Pose>) -> Option<RigEstimate> {
        match self.never {}
    }
    pub fn predict_pose(&self, _body: u32, _poses: &BTreeMap<u32, Pose>, _est: &RigEstimate) -> Option<Pose> {
        match self.never {}
    }
    pub fn registration_pose_ok(&self, _body: u32, _pose: &Pose, _poses: &BTreeMap<u32, Pose>) -> bool {
        match self.never {}
    }
    pub fn audit(&self, _model: &Model) -> RigAudit {
        match self.never {}
    }
}

type Jacobian = SMatrix<f64, 6, 6>;

/// Only reachable with a [`DualFisheyeRig`], which cannot exist.
pub fn rig_residual_and_jacobians(
    _front: &Pose,
    _back: &Pose,
    _back_from_front: &UnitQuaternion<f64>,
    _baseline_in_front: Vector3<f64>,
) -> (SVector<f64, 6>, Jacobian, Jacobian, Jacobian) {
    unreachable!("no dual-fisheye rig in this build")
}
