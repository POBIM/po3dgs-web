// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap src/scene.rs (f4d9086); see NOTICE.
use anyhow::{Context, Result, bail, ensure};
use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::{collections::HashSet, path::PathBuf};
/// Shared bounded scene capacity; dense BA and retrieval must use this same limit.
pub const MAX_BODIES: usize = 4000;
fn is_zero_xyz(v: &[f64; 3]) -> bool {
    *v == [0.0, 0.0, 0.0]
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sensor {
    pub id: u32,
    pub model: String,
    pub width: u32,
    pub height: u32,
    pub params: Vec<f64>,
    pub body_from_sensor_qwxyz: [f64; 4],
    /// Position of the sensor optical centre in the body frame (zero for central / single-lens sensors).
    #[serde(default, skip_serializing_if = "is_zero_xyz")]
    pub body_from_sensor_xyz: [f64; 3],
    /// Of a fisheye lens that its maker has measured: focal length in pixels and k1. An adjustment
    /// stays close to them, whatever a scene that says little about the lens would have it be.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub known: Option<[f64; 2]>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct View {
    pub sensor_id: u32,
    pub name: String,
    pub mask: Option<String>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Frame {
    pub id: u32,
    pub order: u32,
    pub views: Vec<View>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scene {
    pub schema_version: u32,
    pub kind: String,
    pub image_root: PathBuf,
    pub mask_root: Option<PathBuf>,
    pub sensors: Vec<Sensor>,
    pub frames: Vec<Frame>,
    #[serde(default)]
    pub ring_layout: Option<String>,
    #[serde(default)]
    pub ring_pitch_deg: Option<f64>,
}
pub fn quaternion(q: [f64; 4]) -> Result<UnitQuaternion<f64>> {
    ensure!(q.iter().all(|v| v.is_finite()), "invalid quaternion");
    let q = Quaternion::new(q[0], q[1], q[2], q[3]);
    ensure!(
        q.norm() > 1e-12 && q.norm().is_finite(),
        "zero/overflow quaternion"
    );
    Ok(UnitQuaternion::new_normalize(q))
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RingLayout {
    Interior,
    Exterior,
    TripleRing,
}

pub fn ring_face_count(horizontal: usize, layout: RingLayout) -> usize {
    match layout {
        RingLayout::Interior => horizontal + 2,
        RingLayout::Exterior => horizontal + 1,
        RingLayout::TripleRing => horizontal * 3,
    }
}

pub fn cube_layout_from_sensor_count(count: usize) -> Result<(usize, RingLayout)> {
    Ok(match count {
        6 => (4, RingLayout::Interior),
        8 => (6, RingLayout::Interior),
        10 => (8, RingLayout::Interior),
        12 => (10, RingLayout::Interior),
        5 => (4, RingLayout::Exterior),
        7 => (6, RingLayout::Exterior),
        9 => (8, RingLayout::Exterior),
        11 => (10, RingLayout::Exterior),
        18 => (6, RingLayout::TripleRing),
        24 => (8, RingLayout::TripleRing),
        30 => (10, RingLayout::TripleRing),
        _ => bail!("invalid cube sensor count {count}"),
    })
}

/// Resolve layouts with scene metadata because 12 sensors can mean either the
/// legacy 10+2 interior rig or a 4x3 triple ring.
pub fn cube_layout(scene: &Scene) -> Result<(usize, RingLayout)> {
    match scene.ring_layout.as_deref() {
        Some("triple-ring") => {
            ensure!(scene.sensors.len() % 3 == 0, "invalid triple-ring sensor count");
            let horizontal = scene.sensors.len() / 3;
            ensure!(matches!(horizontal, 4 | 6 | 8 | 10), "invalid triple-ring sensor count");
            Ok((horizontal, RingLayout::TripleRing))
        }
        Some("interior") => {
            let (horizontal, layout) = cube_layout_from_sensor_count(scene.sensors.len())?;
            ensure!(layout == RingLayout::Interior, "interior sensor count mismatch");
            Ok((horizontal, layout))
        }
        Some("exterior") => {
            let (horizontal, layout) = cube_layout_from_sensor_count(scene.sensors.len())?;
            ensure!(layout == RingLayout::Exterior, "exterior sensor count mismatch");
            Ok((horizontal, layout))
        }
        Some(other) => bail!("unsupported ring layout {other}"),
        None => cube_layout_from_sensor_count(scene.sensors.len()),
    }
}

pub fn scene_ring_pitch(scene: &Scene, layout: RingLayout) -> f64 {
    if layout == RingLayout::Interior {
        return 0.;
    }
    scene.ring_pitch_deg.unwrap_or(30.).clamp(0., 89.)
}

pub fn ring_rotation(
    face: usize,
    horizontal: usize,
    layout: RingLayout,
    ring_pitch_deg: f64,
) -> UnitQuaternion<f64> {
    if layout == RingLayout::Interior && horizontal == 4 {
        return cube_rotation(face);
    }
    let (yaw, pitch) = match layout {
        RingLayout::Interior => {
            if face < horizontal {
                (face as f64 * 360. / horizontal as f64, 0.)
            } else {
                (0., if face == horizontal { 90. } else { -90. })
            }
        }
        RingLayout::Exterior => {
            if face < horizontal {
                (
                    face as f64 * 360. / horizontal as f64,
                    -ring_pitch_deg.clamp(0., 89.),
                )
            } else {
                (0., -90.)
            }
        }
        RingLayout::TripleRing => {
            let ring = face / horizontal;
            let yaw_index = face % horizontal;
            let pitch = [ring_pitch_deg, 0., -ring_pitch_deg][ring];
            (yaw_index as f64 * 360. / horizontal as f64, pitch)
        }
    };
    UnitQuaternion::from_axis_angle(&Vector3::y_axis(), yaw * PI / 180.)
        * UnitQuaternion::from_axis_angle(&Vector3::x_axis(), pitch * PI / 180.)
}
pub fn cube_rotation(face: usize) -> UnitQuaternion<f64> {
    let (yaw, pitch) = [
        (0., 0.),
        (90., 0.),
        (180., 0.),
        (-90., 0.),
        (0., 90.),
        (0., -90.),
    ][face];
    UnitQuaternion::from_axis_angle(&Vector3::y_axis(), yaw * PI / 180.)
        * UnitQuaternion::from_axis_angle(&Vector3::x_axis(), pitch * PI / 180.)
}
impl Sensor {
    pub fn rotation(&self) -> Result<UnitQuaternion<f64>> {
        quaternion(self.body_from_sensor_qwxyz)
    }
    pub fn translation(&self) -> Result<Vector3<f64>> {
        ensure!(
            self.body_from_sensor_xyz.iter().all(|v| v.is_finite()),
            "non-finite sensor translation"
        );
        Ok(Vector3::from(self.body_from_sensor_xyz))
    }
    /// World-to-camera pose of this sensor given the body's world-to-body pose:
    /// `x_cam = R_s^{-1} (R_body X + t_body - p_s)`.
    pub fn sensor_pose(&self, body: &crate::geometry::Pose) -> Result<crate::geometry::Pose> {
        let face = self.rotation()?.inverse();
        let p_s = self.translation()?;
        Ok(crate::geometry::Pose {
            rotation: face * body.rotation,
            translation: face * (body.translation - p_s),
        })
    }
    /// Optical centre of this sensor in world coordinates.
    pub fn world_center(&self, body: &crate::geometry::Pose) -> Result<Vector3<f64>> {
        let p_s = self.translation()?;
        Ok(body.rotation.inverse() * (p_s - body.translation))
    }
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.id > 0
                && self.id <= i32::MAX as u32
                && self.width > 0
                && self.height > 0
                && self.width <= 16384
                && self.height <= 16384,
            "invalid sensor ID/dimensions"
        );
        ensure!(
            self.params.iter().all(|v| v.is_finite()),
            "non-finite calibration"
        );
        self.rotation()?;
        self.translation()?;
        match self.model.as_str() {
            "EQUIRECTANGULAR" => ensure!(
                self.params.is_empty() && self.width == 2 * self.height,
                "ERP must be 2:1 with no focal params"
            ),
            "PINHOLE" => ensure!(
                self.params.len() == 4 && self.params[0] > 0. && self.params[1] > 0.,
                "invalid PINHOLE"
            ),
            "SIMPLE_PINHOLE" => ensure!(
                self.params.len() == 3 && self.params[0] > 0.,
                "invalid SIMPLE_PINHOLE"
            ),
            "SIMPLE_RADIAL" => {
                ensure!(self.params.len() == 4 && self.params[0] > 0., "invalid SIMPLE_RADIAL");
                let [f,cx,cy,k]: [f64;4] = self.params[..].try_into().unwrap();
                if k < 0. {
                    let corner = cx.abs().max((self.width as f64-cx).abs())
                        .hypot(cy.abs().max((self.height as f64-cy).abs()))/f;
                    // Stay on the invertible radial branch for the whole source image.
                    ensure!(corner < (-1./(3.*k)).sqrt()*2./3., "radial distortion folds inside image");
                }
            },
            "OPENCV_FISHEYE" => {
                ensure!(self.params.len() == 8 && self.params[0] > 0. && self.params[1] > 0., "invalid OPENCV_FISHEYE");
                // The lens polynomial must stay increasing over the inscribed image circle;
                // circular-fisheye corners lie outside the lens and fail per pixel instead.
                let [fx,fy,cx,cy]: [f64;4] = self.params[..4].try_into().unwrap();
                let inscribed = (cx.min(self.width as f64-cx)/fx).min(cy.min(self.height as f64-cy)/fy);
                // bearing() validates on every call; memoize this pure check per lens and radius.
                thread_local! { static FOLDS: std::cell::RefCell<Vec<([u64; 5], bool)>> = const { std::cell::RefCell::new(Vec::new()) }; }
                let key: [u64; 5] = std::array::from_fn(|i| if i < 4 { self.params[4 + i].to_bits() } else { inscribed.to_bits() });
                let unfolded = FOLDS.with(|cache| {
                    let mut cache = cache.borrow_mut();
                    if let Some(&(_, ok)) = cache.iter().find(|(k, _)| *k == key) { return ok; }
                    let ok = inscribed > 0. && kb4_theta(&self.params[4..8], inscribed).is_some();
                    if cache.len() >= 16 { cache.remove(0); }
                    cache.push((key, ok));
                    ok
                });
                ensure!(unfolded, "fisheye distortion folds inside image");
            },
            _ => bail!(
                "unsupported camera {}; supply calibrated PINHOLE, OPENCV_FISHEYE or ERP",
                self.model
            ),
        };
        Ok(())
    }
    pub(crate) fn intrinsics(&self) -> [f64; 4] {
        if self.model == "SIMPLE_PINHOLE" || self.model == "SIMPLE_RADIAL" {
            [
                self.params[0],
                self.params[0],
                self.params[1],
                self.params[2],
            ]
        } else {
            [
                self.params[0],
                self.params[1],
                self.params[2],
                self.params[3],
            ]
        }
    }
    /// Training uses an ideal pinhole image, after resampling the radial source.
    pub fn without_distortion(&self) -> Self {
        let mut s = self.clone();
        if s.model == "SIMPLE_RADIAL" {
            s.model = "SIMPLE_PINHOLE".into(); s.params.truncate(3);
        }
        s
    }
    pub fn bearing(&self, u: f64, v: f64) -> Result<Vector3<f64>> {
        self.validate()?;
        ensure!(
            u.is_finite() && v.is_finite() && v >= 0. && v <= self.height as f64,
            "invalid pixel"
        );
        let b = if self.model == "EQUIRECTANGULAR" {
            let lon = 2. * PI * (u / self.width as f64 - 0.5);
            let lat = PI * (v / self.height as f64 - 0.5);
            Vector3::new(lon.sin() * lat.cos(), lat.sin(), lon.cos() * lat.cos())
        } else {
            let [fx, fy, cx, cy] = self.intrinsics();
            let mut x = (u-cx)/fx;
            let mut y = (v-cy)/fy;
            if self.model == "OPENCV_FISHEYE" {
                let rd = x.hypot(y);
                let theta = kb4_theta(&self.params[4..8], rd).context("fisheye inversion failed")?;
                let b = if rd > 1e-12 {
                    Vector3::new(theta.sin()*x/rd, theta.sin()*y/rd, theta.cos())
                } else { Vector3::new(x, y, 1.).normalize() };
                return Ok(self.rotation()? * b);
            }
            if self.model == "SIMPLE_RADIAL" && self.params[3] != 0. {
                let rd = x.hypot(y);
                if rd > 1e-12 {
                    let k = self.params[3];
                    let mut low = 0.;
                    let mut high = if k > 0. { rd } else { (-1./(3.*k)).sqrt() };
                    let mut r = rd.min(high*0.99);
                    for _ in 0..40 {
                        let value = r*(1.+k*r*r)-rd;
                        if value.abs() < 1e-12 { break; }
                        if value > 0. { high=r; } else { low=r; }
                        let next = r-value/(1.+3.*k*r*r);
                        r = if next > low && next < high {next} else {(low+high)*0.5};
                    }
                    ensure!((r*(1.+k*r*r)-rd).abs()<1e-9,"radial inversion failed");
                    x *= r/rd; y *= r/rd;
                }
            }
            Vector3::new(x, y, 1.).normalize()
        };
        Ok(self.rotation()? * b)
    }
    pub fn project(&self, body: Vector3<f64>) -> Result<[f64; 2]> {
        self.validate()?;
        ensure!(
            body.iter().all(|x| x.is_finite()) && body.norm() > 1e-12 && body.norm().is_finite(),
            "invalid ray"
        );
        let b = self.rotation()?.inverse() * body.normalize();
        if self.model == "EQUIRECTANGULAR" {
            Ok([
                ((b.x.atan2(b.z) / (2. * PI) + 0.5) * self.width as f64)
                    .rem_euclid(self.width as f64),
                (b.y.atan2(b.x.hypot(b.z)) / PI + 0.5) * self.height as f64,
            ])
        } else if self.model == "OPENCV_FISHEYE" {
            let [fx, fy, cx, cy] = self.intrinsics();
            let r = b.x.hypot(b.y);
            if r < 1e-12 { return Ok([cx, cy]); }
            let d = kb4_d(&self.params[4..8], r.atan2(b.z));
            Ok([fx * d * b.x / r + cx, fy * d * b.y / r + cy])
        } else {
            ensure!(b.z > 0., "ray behind this pinhole sensor");
            let [fx, fy, cx, cy] = self.intrinsics();
            let scale = if self.model == "SIMPLE_RADIAL" {
                1.+self.params[3]*(b.x*b.x+b.y*b.y)/(b.z*b.z)
            } else {1.};
            Ok([fx * scale * b.x / b.z + cx, fy * scale * b.y / b.z + cy])
        }
    }
}
/// OpenCV/COLMAP fisheye: theta_d = theta (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8).
fn kb4_d(k: &[f64], t: f64) -> f64 {
    let t2 = t*t;
    t*(1.+t2*(k[0]+t2*(k[1]+t2*(k[2]+t2*k[3]))))
}
/// Polar angle whose distorted radius is `rd`, on the increasing branch; None if that
/// branch folds (d' <= 0) or ends (theta = pi) before reaching `rd`.
fn kb4_theta(k: &[f64], rd: f64) -> Option<f64> {
    if !(rd.is_finite() && rd >= 0.) { return None; }
    const STEPS: usize = 512;
    // The grid depends only on the lens coefficients; bearing() runs millions of times per job.
    // Same scan order, same comparisons and same bisection as the uncached loop.
    thread_local! {
        static GRIDS: std::cell::RefCell<Vec<([u64; 4], Vec<(f64, bool, f64)>)>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let key: [u64; 4] = std::array::from_fn(|i| k[i].to_bits());
    GRIDS.with(|grids| {
        let mut grids = grids.borrow_mut();
        let index = match grids.iter().position(|(cached, _)| *cached == key) {
            Some(index) => index,
            None => {
                // One grid per lens; calibration refits add a few more, so keep it bounded.
                if grids.len() >= 16 { grids.remove(0); }
                let slope = |t: f64| { let t2=t*t; 1.+t2*(3.*k[0]+t2*(5.*k[1]+t2*(7.*k[2]+t2*9.*k[3]))) };
                grids.push((key, (1..=STEPS).map(|i| { let high = PI*i as f64/STEPS as f64; (high, slope(high) <= 0., kb4_d(k, high)) }).collect()));
                grids.len() - 1
            }
        };
        let mut low = 0.;
        for &(high, folds, d) in &grids[index].1 {
            if folds { return None; }
            if d >= rd {
                let (mut a, mut b) = (low, high);
                for _ in 0..60 { let m=0.5*(a+b); if kb4_d(k, m) < rd { a=m; } else { b=m; } }
                return Some(0.5*(a+b));
            }
            low = high;
        }
        None
    })
}
impl Scene {
    pub fn is_rig(&self) -> bool {
        self.kind == "fisheye_rig"
    }
    pub fn uses_pixel_ba(&self) -> bool {
        self.kind == "pinhole" || self.kind == "fisheye_rig"
    }
    pub fn sensor(&self, id: u32) -> Result<&Sensor> {
        self.sensors
            .iter()
            .find(|s| s.id == id)
            .context("unknown sensor")
    }
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.schema_version == 1 && !self.frames.is_empty() && self.frames.len() <= MAX_BODIES,
            "schema/frame count unsupported (1..{MAX_BODIES} bodies)"
        );
        let cube = self.kind == "central_cube6";
        let rig = self.is_rig();
        ensure!(
            cube || rig || self.kind == "pinhole" || self.kind == "equirectangular",
            "unsupported scene kind"
        );
        ensure!(
            !self.sensors.is_empty()
                && self.sensors.len() <= if cube { 30 } else if rig { 8 } else { MAX_BODIES }
                && (!cube || (5..=12).contains(&self.sensors.len()) || matches!(self.sensors.len(), 18 | 24 | 30))
                && (!rig || self.sensors.len() >= 2),
            "sensor count"
        );
        let mut sensors = HashSet::new();
        let mut faces = HashSet::new();
        for (idx, s) in self.sensors.iter().enumerate() {
            s.validate()?;
            ensure!(sensors.insert(s.id), "duplicate sensor");
            if cube {
                ensure!(
                    s.model == "PINHOLE" || s.model == "SIMPLE_PINHOLE",
                    "cube needs pinhole"
                );
                ensure!(s.translation()?.norm() < 1e-10, "cube sensor must be central");
                let r = s.rotation()?;
                let (horizontal, layout) = cube_layout(self)?;
                let pitch = scene_ring_pitch(self, layout);
                let face = (0..self.sensors.len())
                    .find(|&i| {
                        r.angle_to(&ring_rotation(i, horizontal, layout, pitch)) < 1e-10
                    })
                    .context("invalid Cube6 rotation")?;
                ensure!(faces.insert(face), "duplicate cube face");
            } else if rig {
                ensure!(s.model == "OPENCV_FISHEYE", "fisheye_rig needs OPENCV_FISHEYE sensors");
                if idx == 0 {
                    ensure!(
                        s.rotation()?.angle() < 1e-10 && s.translation()?.norm() < 1e-10,
                        "reference rig sensor must be identity at origin"
                    );
                }
            } else {
                ensure!(
                    s.rotation()?.angle() < 1e-10 && s.translation()?.norm() < 1e-10,
                    "non-rig sensor must be identity"
                );
                ensure!(
                    (s.model == "EQUIRECTANGULAR") == (self.kind == "equirectangular"),
                    "kind/model mismatch"
                );
            }
        }
        let mut ids = HashSet::new();
        let mut order = HashSet::new();
        let mut names = HashSet::new();
        let mut masks = HashSet::new();
        for f in &self.frames {
            ensure!(
                f.id > 0 && f.id <= i32::MAX as u32 && ids.insert(f.id) && order.insert(f.order),
                "duplicate/invalid frame ID/order"
            );
            ensure!(
                if cube {
                    f.views.len() == self.sensors.len()
                } else if rig {
                    !f.views.is_empty() && f.views.len() <= self.sensors.len()
                } else {
                    f.views.len() == 1
                },
                "incorrect views per physical body"
            );
            let mut seen = HashSet::new();
            for v in &f.views {
                self.sensor(v.sensor_id)?;
                ensure!(
                    seen.insert(v.sensor_id) && names.insert(&v.name),
                    "duplicate view"
                );
                ensure!(
                    v.mask.is_some() == self.mask_root.is_some(),
                    "masks must cover every view"
                );
                if let Some(m) = &v.mask {
                    ensure!(masks.insert(m), "duplicate mask");
                }
            }
        }
        Ok(())
    }
}
