// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap src/model.rs (f4d9086); see NOTICE.
use crate::geometry::Pose;
use nalgebra::Vector3;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Observation {
    pub body: u32,
    pub sensor: u32,
    pub feature: u32,
    pub ray: Vector3<f64>,
    pub pixel: [f64; 2],
}
#[derive(Clone, Debug)]
pub struct Point {
    pub id: u64,
    pub xyz: Vector3<f64>,
    pub rgb: [u8; 3],
    pub observations: Vec<Observation>,
}
#[derive(Clone, Debug)]
pub struct Model {
    pub poses: BTreeMap<u32, Pose>,
    pub points: Vec<Point>,
    pub first: u32,
    pub second: u32,
}
