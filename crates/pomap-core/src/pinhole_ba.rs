// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap src/pinhole_ba.rs (f4d9086); see NOTICE.
//! Joint shared-focal, pose and point LM in source-image pixels.
//! The aspect ratio stays fixed, and so does the principal point but in [`refine`], which has all
//! photos and moves it if they are clear about it. No ERP/Cube6 state enters here.
use super::*;
use crate::scene::{Scene, Sensor};

fn intrinsics(s: &Sensor) -> [f64; 4] {
    if s.model == "SIMPLE_PINHOLE" || s.model == "SIMPLE_RADIAL" {
        [s.params[0], s.params[0], s.params[1], s.params[2]]
    } else {
        [s.params[0], s.params[1], s.params[2], s.params[3]]
    }
}

type Matrix2x4 = nalgebra::SMatrix<f64, 2, 4>;
type Matrix2x6 = nalgebra::SMatrix<f64, 2, 6>;

pub fn jacobians_pixel(
    pose: &Pose,
    point: Vector3<f64>,
    s: &Sensor,
    pixel: [f64; 2],
) -> Option<(Vector2<f64>, DMatrix<f64>, Matrix2x3<f64>, DMatrix<f64>)> {
    let (residual, camera, jp, calibration, columns, _) = jacobians_fixed(pose, point, s, pixel)?;
    Some((
        residual,
        DMatrix::from_column_slice(2, 6, camera.as_slice()),
        jp,
        DMatrix::from_column_slice(2, columns, &calibration.as_slice()[..2 * columns]),
    ))
}

/// Pixel residual and analytic Jacobians including the 2x6 shared rig-extrinsics block `[dw_s, dp_s]`.
pub fn jacobians_pixel_rig(
    pose: &Pose,
    point: Vector3<f64>,
    s: &Sensor,
    pixel: [f64; 2],
) -> Option<(Vector2<f64>, DMatrix<f64>, Matrix2x3<f64>, DMatrix<f64>, DMatrix<f64>)> {
    let (residual, camera, jp, calibration, columns, rig) = jacobians_fixed(pose, point, s, pixel)?;
    Some((
        residual,
        DMatrix::from_column_slice(2, 6, camera.as_slice()),
        jp,
        DMatrix::from_column_slice(2, columns, &calibration.as_slice()[..2 * columns]),
        DMatrix::from_column_slice(2, 6, rig.as_slice()),
    ))
}

/// `jacobians_pixel` on the stack: the camera block (2x6), the point block, the first
/// `columns` columns of the calibration block (focal, then k), and the 2x6 sensor-rig block.
fn jacobians_fixed(
    pose: &Pose,
    point: Vector3<f64>,
    s: &Sensor,
    pixel: [f64; 2],
) -> Option<(Vector2<f64>, Matrix2x6, Matrix2x3<f64>, nalgebra::Matrix2<f64>, usize, Matrix2x6)> {
    let rotated = pose.rotation * point;
    let sensor_offset = s.translation().ok()?;
    let y = rotated + pose.translation - sensor_offset;
    let sensor_rotation = s.rotation().ok()?.inverse().to_rotation_matrix();
    let x = sensor_rotation * y;
    if s.model == "OPENCV_FISHEYE" {
        let (residual, j_x, calibration) = fisheye_pixel(x, s, pixel)?;
        let j = j_x * sensor_rotation.matrix();
        let mut camera = Matrix2x6::zeros();
        camera.fixed_view_mut::<2, 3>(0, 0).copy_from(&(j * -skew(rotated)));
        camera.fixed_view_mut::<2, 3>(0, 3).copy_from(&j);
        // R_s' = exp(dw_s) * R_s, p_s' = p_s + dp_s  =>  dx/dw_s = R_s^T [y]_x, dx/dp_s = -R_s^T.
        let mut rig = Matrix2x6::zeros();
        rig.fixed_view_mut::<2, 3>(0, 0).copy_from(&(j * skew(y)));
        rig.fixed_view_mut::<2, 3>(0, 3).copy_from(&(-j));
        return Some((residual, camera, j * pose.rotation.to_rotation_matrix().matrix(), calibration, 2, rig));
    }
    if !x.iter().all(|v| v.is_finite()) || x.z <= 1e-10 {
        return None;
    }
    let [fx, fy, cx, cy] = intrinsics(s);
    let nx = x.x / x.z;
    let ny = x.y / x.z;
    let r2 = nx * nx + ny * ny;
    let k = if s.model == "SIMPLE_RADIAL" {
        s.params[3]
    } else {
        0.
    };
    let scale = 1. + k * r2;
    let focal = Vector2::new(fx * scale * nx, fy * scale * ny);
    let residual = focal + Vector2::new(cx - pixel[0], cy - pixel[1]);
    let distortion = nalgebra::Matrix2::new(
        fx * (scale + 2. * k * nx * nx),
        fx * 2. * k * nx * ny,
        fy * 2. * k * nx * ny,
        fy * (scale + 2. * k * ny * ny),
    );
    let j = distortion
        * Matrix2x3::new(1. / x.z, 0., -nx / x.z, 0., 1. / x.z, -ny / x.z)
        * sensor_rotation.matrix();
    let columns = if s.model == "SIMPLE_RADIAL" { 2 } else { 1 };
    let mut calibration = nalgebra::Matrix2::zeros();
    calibration.column_mut(0).copy_from(&focal);
    if columns == 2 {
        calibration
            .column_mut(1)
            .copy_from(&Vector2::new(fx * r2 * nx, fy * r2 * ny));
    }
    let mut camera = Matrix2x6::zeros();
    camera
        .fixed_view_mut::<2, 3>(0, 0)
        .copy_from(&(j * -skew(rotated)));
    camera.fixed_view_mut::<2, 3>(0, 3).copy_from(&j);
    let mut rig = Matrix2x6::zeros();
    rig.fixed_view_mut::<2, 3>(0, 0).copy_from(&(j * skew(y)));
    rig.fixed_view_mut::<2, 3>(0, 3).copy_from(&(-j));
    Some((
        residual,
        camera,
        j * pose.rotation.to_rotation_matrix().matrix(),
        calibration,
        columns,
        rig,
    ))
}

/// Kannala-Brandt pixel residual for a camera-frame point, valid past 90 degrees (z <= 0).
/// Returns (residual, d pixel / d camera point, d pixel / d [log f, k1]).
fn fisheye_pixel(x: Vector3<f64>, s: &Sensor, pixel: [f64; 2]) -> Option<(Vector2<f64>, Matrix2x3<f64>, nalgebra::Matrix2<f64>)> {
    let rho2 = x.norm_squared();
    if !x.iter().all(|v| v.is_finite()) || rho2 <= 1e-20 {
        return None;
    }
    let [fx, fy, cx, cy] = intrinsics(s);
    let k = &s.params[4..8];
    let r = x.x.hypot(x.y);
    let theta = r.atan2(x.z);
    let t2 = theta * theta;
    let d = theta * (1. + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))));
    let slope = 1. + t2 * (3. * k[0] + t2 * (5. * k[1] + t2 * (7. * k[2] + t2 * 9. * k[3])));
    // Past the polynomial fold the projection is not injective; treat like a pinhole z <= 0.
    if slope <= 0. {
        return None;
    }
    let on_axis = r < 1e-9 * rho2.sqrt();
    if on_axis && x.z <= 0. {
        return None;
    }
    let (m, j_m) = if on_axis {
        // On axis, d/r -> 1/z and the projection is locally pinhole.
        (Vector2::new(x.x / x.z, x.y / x.z), Matrix2x3::new(1. / x.z, 0., 0., 0., 1. / x.z, 0.))
    } else {
        // m = (d/r) (X, Y); differentiate s = d/r through theta and r.
        let sr = d / r;
        let dtheta = Vector3::new(x.x * x.z / (r * rho2), x.y * x.z / (r * rho2), -r / rho2);
        let dr = Vector3::new(x.x / r, x.y / r, 0.);
        let ds = dtheta * (slope / r) - dr * (d / (r * r));
        let j = Matrix2x3::new(sr, 0., 0., 0., sr, 0.)
            + Matrix2x3::from_rows(&[ds.transpose() * x.x, ds.transpose() * x.y]);
        (Vector2::new(sr * x.x, sr * x.y), j)
    };
    let focal = Vector2::new(fx * m.x, fy * m.y);
    let residual = focal + Vector2::new(cx - pixel[0], cy - pixel[1]);
    let j = nalgebra::Matrix2::new(fx, 0., 0., fy) * j_m;
    let mut calibration = nalgebra::Matrix2::zeros();
    calibration.column_mut(0).copy_from(&focal);
    // d theta_d / d k1 = theta^3, scaled by the in-plane direction.
    let along = if on_axis { Vector2::zeros() } else { Vector2::new(x.x / r, x.y / r) };
    calibration.column_mut(1).copy_from(&Vector2::new(fx * theta * t2 * along.x, fy * theta * t2 * along.y));
    Some((residual, j, calibration))
}

fn pixel_cost(r: f64) -> f64 {
    if r <= 2. { 0.5 * r * r } else { 2. * (r - 1.) }
}

/// How far a lens may turn out to be from what its maker says: guards in front of the lenses change
/// the scale by 2 to 3 %, and units differ by a little.
const KNOWN_FOCAL: f64 = 0.05;
const KNOWN_K1: f64 = 0.02;

/// How far the centre of a lens usually is from where it is said to be, as a share of the photo's
/// long side: from the middle of the photo, or from where the maker measured it. And the farthest.
const CENTRE_SIGMA: f64 = 0.01;
const KNOWN_CENTRE_SIGMA: f64 = 0.003;
const CENTRE_SIGMAS: f64 = 3.;
/// Fewer photos than this do not tell the centre of their lens from their own turns.
const CENTRE_PHOTOS: usize = 8;
/// By how much a moved centre has to explain the photos better, in variances of an observation.
/// By chance it does so by 2 for each lens.
const CENTRE_GAIN: f64 = 50.;

/// Whether an adjustment may move the centres of the lenses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Centre {
    Fixed,
    Free,
}

/// Holds the centre of a lens where it is said to be, as far as the photos do not know better.
struct CentrePrior {
    sensor: u32,
    /// Of its two values in the system: how far the centre moves, in focal lengths.
    slot: usize,
    expected: [f64; 2],
    sigma: f64,
}

impl CentrePrior {
    fn new(s: &Sensor, slot: usize) -> Self {
        let [_, _, cx, cy] = intrinsics(s);
        let expected = if s.known.is_some() { [cx, cy] } else { [f64::from(s.width) / 2., f64::from(s.height) / 2.] };
        let share = if s.known.is_some() { KNOWN_CENTRE_SIGMA } else { CENTRE_SIGMA };
        Self { sensor: s.id, slot, expected, sigma: share * f64::from(s.width.max(s.height)) }
    }

    fn cost(&self, scene: &Scene) -> f64 {
        let Ok(s) = scene.sensor(self.sensor) else { return f64::INFINITY };
        let [_, _, cx, cy] = intrinsics(s);
        0.5 * ((cx - self.expected[0]).powi(2) + (cy - self.expected[1]).powi(2)) / self.sigma.powi(2)
    }

    fn add_to_normal(&self, scene: &Scene, a: &mut DMatrix<f64>, rhs: &mut DVector<f64>) -> Result<()> {
        let [fx, fy, cx, cy] = intrinsics(scene.sensor(self.sensor)?);
        for (i, (f, off)) in [(fx, cx - self.expected[0]), (fy, cy - self.expected[1])].into_iter().enumerate() {
            let j = f / self.sigma;
            a[(self.slot + i, self.slot + i)] += j * j;
            rhs[self.slot + i] -= j * off / self.sigma;
        }
        Ok(())
    }

    fn moved(&self, s: &mut Sensor, step: &DVector<f64>) {
        let [fx, fy, ..] = intrinsics(s);
        let first = if s.model == "SIMPLE_RADIAL" || s.model == "SIMPLE_PINHOLE" { 1 } else { 2 };
        for (i, f) in [fx, fy].into_iter().enumerate() {
            let reach = CENTRE_SIGMAS * self.sigma;
            let c = &mut s.params[first + i];
            *c = (*c + f * step[self.slot + i]).clamp(self.expected[i] - reach, self.expected[i] + reach);
        }
    }
}

const RIG_HUBER: f64 = 12.0;
const RIG_ROT_SIGMA_DEG: f64 = 0.25;

struct RigPrior {
    pairs: Vec<(u32, u32)>,
    back_from_front: UnitQuaternion<f64>,
    baseline_in_front: Vector3<f64>,
    rot_scale: f64,
    pos_scale: f64,
    slot: Option<usize>,
}

fn rig_huber_cost(s: f64) -> f64 {
    if s <= RIG_HUBER {
        0.5 * s * s
    } else {
        RIG_HUBER * (s - 0.5 * RIG_HUBER)
    }
}

fn rig_huber_weight(s: f64) -> f64 {
    if s <= RIG_HUBER {
        1.0
    } else {
        RIG_HUBER / s
    }
}

impl RigPrior {
    fn build(
        model: &Model,
        scene: &Scene,
        layout: &BTreeMap<u32, (usize, usize)>,
        optimize_rig: bool,
        dimension: &mut usize,
    ) -> Option<Self> {
        let rig = crate::dual_fisheye::DualFisheyeRig::from_scene(scene)?;
        let est = rig.estimate(&model.poses)?;
        let pairs: Vec<(u32, u32)> = rig
            .pairs
            .iter()
            .copied()
            .filter(|&(f, b)| {
                model.poses.contains_key(&f)
                    && model.poses.contains_key(&b)
                    && (optimize_rig || layout.contains_key(&f) || layout.contains_key(&b))
            })
            .collect();
        if pairs.is_empty() {
            return None;
        }
        let pos_sigma = (0.02 * est.median_step.unwrap_or(0.0))
            .max(0.05 * est.baseline_in_front.norm())
            .max(1e-4);
        // Pixel residuals grow linearly with image resolution; scale the rig prior to match.
        let res_scale = scene
            .sensors
            .iter()
            .map(|s| f64::from(s.width.max(s.height)) / 1600.0)
            .fold(1.0f64, f64::max);
        let slot = if optimize_rig {
            let s = *dimension;
            *dimension += 6;
            Some(s)
        } else {
            None
        };
        Some(Self {
            pairs,
            back_from_front: est.back_from_front,
            baseline_in_front: est.baseline_in_front,
            rot_scale: 4.0 * res_scale / RIG_ROT_SIGMA_DEG.to_radians(),
            pos_scale: 4.0 * res_scale / pos_sigma,
            slot,
        })
    }

    fn cost(
        &self,
        model: &Model,
        back_from_front: &UnitQuaternion<f64>,
        baseline_in_front: Vector3<f64>,
    ) -> f64 {
        self.pairs
            .iter()
            .map(|&(f, b)| {
                let (res, _, _, _) = crate::dual_fisheye::rig_residual_and_jacobians(
                    &model.poses[&f],
                    &model.poses[&b],
                    back_from_front,
                    baseline_in_front,
                );
                let rot_n = (res.fixed_rows::<3>(0) * self.rot_scale).norm();
                let pos_n = (res.fixed_rows::<3>(3) * self.pos_scale).norm();
                rig_huber_cost(rot_n) + rig_huber_cost(pos_n)
            })
            .sum()
    }

    fn add_to_normal(
        &self,
        model: &Model,
        layout: &BTreeMap<u32, (usize, usize)>,
        basis: nalgebra::Matrix3x2<f64>,
        a: &mut DMatrix<f64>,
        rhs: &mut DVector<f64>,
    ) {
        let project_cols = |j: &nalgebra::SMatrix<f64, 3, 6>, n: usize| -> nalgebra::SMatrix<f64, 3, 6> {
            let mut out = nalgebra::SMatrix::<f64, 3, 6>::zeros();
            out.fixed_view_mut::<3, 3>(0, 0)
                .copy_from(&j.fixed_view::<3, 3>(0, 0));
            if n == 5 {
                out.fixed_view_mut::<3, 2>(0, 3)
                    .copy_from(&(j.fixed_view::<3, 3>(0, 3) * basis));
            } else {
                out.fixed_view_mut::<3, 3>(0, 3)
                    .copy_from(&j.fixed_view::<3, 3>(0, 3));
            }
            out
        };
        for &(f, b) in &self.pairs {
            let (res, jf, jb, jr) = crate::dual_fisheye::rig_residual_and_jacobians(
                &model.poses[&f],
                &model.poses[&b],
                &self.back_from_front,
                self.baseline_in_front,
            );
            for (row_offset, scale) in [(0usize, self.rot_scale), (3usize, self.pos_scale)] {
                let r = res.fixed_rows::<3>(row_offset) * scale;
                let w = rig_huber_weight(r.norm());
                let mut blocks: Vec<(usize, usize, nalgebra::SMatrix<f64, 3, 6>)> = Vec::with_capacity(3);
                if let Some(&(off, n)) = layout.get(&f) {
                    let j = jf.fixed_rows::<3>(row_offset).into_owned() * scale;
                    blocks.push((off, n, project_cols(&j, n)));
                }
                if let Some(&(off, n)) = layout.get(&b) {
                    let j = jb.fixed_rows::<3>(row_offset).into_owned() * scale;
                    blocks.push((off, n, project_cols(&j, n)));
                }
                if let Some(off) = self.slot {
                    let j = jr.fixed_rows::<3>(row_offset).into_owned() * scale;
                    blocks.push((off, 6, j));
                }
                for &(oa, na, ref ja) in &blocks {
                    for r_idx in 0..na {
                        rhs[oa + r_idx] -= w * (ja[(0, r_idx)] * r[0] + ja[(1, r_idx)] * r[1] + ja[(2, r_idx)] * r[2]);
                    }
                    for &(ob, nb, ref jb_blk) in &blocks {
                        for c_idx in 0..nb {
                            for r_idx in 0..na {
                                a[(oa + r_idx, ob + c_idx)] += w
                                    * (ja[(0, r_idx)] * jb_blk[(0, c_idx)]
                                        + ja[(1, r_idx)] * jb_blk[(1, c_idx)]
                                        + ja[(2, r_idx)] * jb_blk[(2, c_idx)]);
                            }
                        }
                    }
                }
            }
        }
    }
}
pub fn objective(model: &Model, scene: &Scene) -> f64 {
    model
        .points
        .par_iter()
        .map(|p| {
            p.observations
                .iter()
                .map(|o| {
                    scene
                        .sensor(o.sensor)
                        .ok()
                        .and_then(|s| jacobians_fixed(&model.poses[&o.body], p.xyz, s, o.pixel))
                        .map_or(f64::INFINITY, |(r, ..)| pixel_cost(r.norm()))
                })
                .sum::<f64>()
        })
        .collect::<Vec<_>>()
        .into_iter()
        .sum()
}

pub fn quality(model: &Model, scene: &Scene) -> serde_json::Value {
    quality_at(model, scene, None)
}

/// [`quality`] judged in the pixels features were located in: LoMa finds keypoints on images
/// scaled to `measured_long_side` (its `max_image_size`), so a 3840-pixel source sees each
/// localization error 2.4x larger and was held to a 2.4x stricter bar than a 1600-pixel one.
/// Residuals are divided by each sensor's long side over `measured_long_side` (never below 1);
/// the limits stay 2 px median / 6 px p95. `None` keeps source pixels.
pub fn quality_at(model: &Model, scene: &Scene, measured_long_side: Option<u32>) -> serde_json::Value {
    let scale = |s: &crate::scene::Sensor| {
        measured_long_side.map_or(1.0, |m| (f64::from(s.width.max(s.height)) / f64::from(m.max(1))).max(1.0))
    };
    // Every observation, twice per incremental calibration: in parallel, without allocation.
    let residuals: Vec<Option<f64>> = model
        .points
        .par_iter()
        .flat_map_iter(|p| {
            p.observations.iter().map(move |o| {
                scene
                    .sensor(o.sensor)
                    .ok()
                    .and_then(|s| jacobians_fixed(&model.poses[&o.body], p.xyz, s, o.pixel).map(|(r, ..)| r.norm() / scale(s)))
                    .filter(|e| e.is_finite())
            })
        })
        .collect();
    let invalid = residuals.iter().filter(|e| e.is_none()).count();
    let mut errors: Vec<f64> = residuals.into_iter().flatten().collect();
    errors.sort_by(f64::total_cmp);
    let percentile = |q: f64| {
        errors
            .get(((errors.len().saturating_sub(1)) as f64 * q) as usize)
            .copied()
    };
    // A diagnostic gate, not a ground-truth trajectory guarantee.
    let passed = invalid == 0
        && errors.len() >= 30
        && percentile(0.5).is_some_and(|e| e <= 2.)
        && percentile(0.95).is_some_and(|e| e <= 6.);
    let mut report = serde_json::json!({"passed":passed,"observations":errors.len(),"invalid_depth":invalid,
        "median_px":percentile(0.5),"p95_px":percentile(0.95),
        "limits":{"median_px":2.,"p95_px":6.},"units":"source_image_pixels"});
    if let Some(m) = measured_long_side {
        report["units"] = "feature_pixels".into();
        report["feature_long_side"] = m.into();
    }
    report
}

/// Calibrate first, then remove inconsistent observations with explicit support guards.
/// Pixel-error improvements on the unchanged observation set are reported separately.
/// Joint pixel BA before live publication; keep observations for subsequent registration.
pub fn incremental(model: &mut Model, scene: &mut Scene, iterations: usize) -> Result<()> {
    if !scene.uses_pixel_ba() || model.poses.len() < 3 { return Ok(()); }
    let start=web_time::Instant::now();
    let before=quality(model,scene);
    let history=optimize(model,scene,iterations)?;
    eprintln!("{}",serde_json::json!({"stage":"incremental_calibration",
        "registered":model.poses.len(),"seconds":start.elapsed().as_secs_f64(),
        "iterations":history.len(),"before":before,"after":quality(model,scene),"sensors":scene.sensors}));
    Ok(())
}

pub fn refine(model: &mut Model, scene: &mut Scene) -> Result<serde_json::Value> {
    if !scene.uses_pixel_ba() {
        return Ok(serde_json::Value::Null);
    }
    let before = quality(model, scene);
    let initial_sensors = scene.sensors.clone();
    let initial_points = model.points.len();
    let support = |m: &Model| {
        let mut counts = BTreeMap::<u32, usize>::new();
        for p in &m.points {
            for o in &p.observations {
                *counts.entry(o.body).or_default() += 1;
            }
        }
        counts
    };
    let initial_support = support(model);
    // Silent for minutes on large jobs otherwise: one dense solve per camera block per iteration.
    let started = web_time::Instant::now();
    eprintln!("{}", serde_json::json!({"stage":"calibration_refine","state":"started","cameras":model.poses.len(),"points":initial_points}));
    let iterations = optimize(model, scene, 120)?;
    eprintln!("{}", serde_json::json!({"stage":"calibration_refine","state":"refined","iterations":iterations.len(),"seconds":started.elapsed().as_secs_f64()}));
    let (centre, centring) = find_centres(model, scene)?;
    eprintln!("{}", serde_json::json!({"stage":"calibration_refine","state":"centred","detail":centring,"seconds":started.elapsed().as_secs_f64()}));
    crate::memory::log("after_calibration_refine");
    let unfiltered = quality(model, scene);
    let mut candidate = model.clone();
    let poses = &candidate.poses;
    candidate.points.par_iter_mut().for_each(|p| {
        p.observations.retain(|o| {
            scene
                .sensor(o.sensor)
                .ok()
                .and_then(|s| jacobians_pixel(&poses[&o.body], p.xyz, s, o.pixel))
                .is_some_and(|(r, _, _, _)| r.norm() <= 6.)
        });
        if p.observations.len() >= 2 {
            // Recheck parallax and positive ray depth with the updated calibration.
            if crate::mapper::triangulate_observations_scene(scene, poses, &p.observations).is_none() {
                p.observations.clear();
            }
        }
    });
    candidate.points.retain(|p| p.observations.len() >= 2);
    let retained_support = support(&candidate);
    let initial_observations: usize = initial_support.values().sum();
    let retained_observations: usize = retained_support.values().sum();
    let filter_accepted = candidate.points.len() * 100 >= initial_points * 80
        && retained_observations * 100 >= initial_observations * 80
        && model.poses.keys().all(|id| {
            retained_support.get(id).copied().unwrap_or(0)
                >= 30.max(initial_support.get(id).copied().unwrap_or(0) / 2)
        });
    let mut polish = Vec::new();
    if filter_accepted {
        let mut calibration = scene.clone();
        polish = optimize_selected(&mut candidate, &mut calibration, 30, None, centre)?;
        *model = candidate;
        *scene = calibration;
    }
    eprintln!("{}", serde_json::json!({"stage":"calibration_refine","state":"done","polish_iterations":polish.len(),"seconds":started.elapsed().as_secs_f64()}));
    crate::memory::log("after_calibration_polish");
    Ok(
        serde_json::json!({"stage":"pinhole_calibration","before":before,"unfiltered":unfiltered,
        "after":quality(model,scene),"initial_sensors":initial_sensors,"calibrated_sensors":scene.sensors,
        "initial_points":initial_points,"retained_points":model.points.len(),
        "filter_accepted":filter_accepted,"candidate_retained_observations":retained_observations,
        "candidate_retained_support":retained_support,"initial_support":initial_support,
        "iterations":iterations,"centre":centring,"polish":polish,"distortion":"shared SIMPLE_RADIAL k or OPENCV_FISHEYE k1 where configured"}),
    )
}

/// Adjusts everything once more with the centres of the lenses free. A lens rarely looks through the
/// very middle of its sensor, and what that is off turns every camera a little. The result is kept
/// if the photos fit it clearly better; else nothing changes. `model` has to be adjusted already.
fn find_centres(model: &mut Model, scene: &mut Scene) -> Result<(Centre, serde_json::Value)> {
    if model.poses.len() < CENTRE_PHOTOS {
        return Ok((Centre::Fixed, serde_json::json!({"accepted":false,"reason":"too few photos"})));
    }
    let (mut moved, mut lenses) = (model.clone(), scene.clone());
    let iterations = optimize_selected(&mut moved, &mut lenses, 60, None, Centre::Free)?.len();
    let (before, after) = (objective(model, scene), objective(&moved, &lenses));
    // An observation that fits by chance costs its variance.
    let observations: usize = model.points.iter().map(|p| p.observations.len()).sum();
    let gain = 2. * (before - after) / (before / observations.max(1) as f64).max(1e-12);
    let accepted = after.is_finite() && gain >= CENTRE_GAIN * scene.sensors.len() as f64;
    let centres: Vec<[f64; 2]> = lenses.sensors.iter().map(|s| { let [_, _, cx, cy] = intrinsics(s); [cx, cy] }).collect();
    if accepted {
        (*model, *scene) = (moved, lenses);
    }
    let centre = if accepted { Centre::Free } else { Centre::Fixed };
    Ok((centre, serde_json::json!({"accepted":accepted,"gain":gain,"iterations":iterations,"centres":centres})))
}

/// Refine neighboring poses and their points in pixels, retaining all boundary observations.
/// Shared intrinsics and all poses outside the local set stay fixed.
pub fn local(model: &mut Model, scene: &Scene, active: &BTreeSet<u32>, iterations: usize) -> Result<Vec<Iteration>> {
    if !scene.uses_pixel_ba() || model.poses.len() < 3 || active.is_empty() { return Ok(vec![]); }
    let indices: Vec<_> = (0..model.points.len()).into_par_iter()
        .filter(|&i| model.points[i].observations.iter().any(|o| active.contains(&o.body))).collect();
    if indices.is_empty() { return Ok(vec![]); }
    // The points move into the window and back, observations and all: copying them took longer.
    let nothing = || crate::model::Point { id: 0, xyz: Vector3::zeros(), rgb: [0; 3], observations: Vec::new() };
    let points = indices.iter().map(|&i| std::mem::replace(&mut model.points[i], nothing())).collect();
    let mut window = Model { poses: model.poses.clone(), points, first: model.first, second: model.second };
    let history = optimize_selected(&mut window, &mut scene.clone(), iterations, Some(active), Centre::Fixed);
    for (i, point) in indices.into_iter().zip(window.points) { model.points[i] = point; }
    model.poses = window.poses;
    history
}

/// One observation's weighted residual and Jacobian blocks for the reduced camera system.
#[derive(Clone, Copy, Default)]
struct Linearized {
    /// Camera block (offset, columns) and its first `columns` columns.
    camera: Option<(usize, usize)>,
    jc: Matrix2x6,
    /// Shared calibration block (offset, columns) and its first `columns` columns: the focal length,
    /// the distortion if the lens has one, then both directions of the centre if it is free.
    focal: Option<(usize, usize)>,
    jf: Matrix2x4,
    /// Shared 6-DOF sensor rig extrinsics block (offset) for non-reference rig sensors.
    rig: Option<usize>,
    jr: Matrix2x6,
    r: Vector2<f64>,
}

/// What the iterations of an adjustment hand on: the observations stay the same.
#[derive(Default)]
struct Work {
    /// One for each observation, in the order of the points.
    linearized: Vec<Linearized>,
    blocks: Vec<PointBlock>,
    /// The offset of every camera's block and its observations.
    cameras: Vec<(usize, Vec<u32>)>,
}

/// `a += J^T K`, `a` at (row, col), over the leading `n` x `m` columns; the two-row sum runs in
/// the order nalgebra's dynamic product used, so the system is bit-identical.
#[inline]
fn add_normal<const N: usize, const M: usize>(
    a: &mut DMatrix<f64>, row: usize, col: usize,
    j: &nalgebra::SMatrix<f64, 2, N>, n: usize, k: &nalgebra::SMatrix<f64, 2, M>, m: usize,
) {
    for c in 0..m {
        for r in 0..n {
            a[(row + r, col + c)] += j[(0, r)] * k[(0, c)] + j[(1, r)] * k[(1, c)];
        }
    }
}

/// Normal equations of the pixel BA with the points eliminated later: point blocks (in point
/// order) are returned; `a` and `rhs` receive the camera and calibration blocks.
///
/// `work` keeps its memory, and what depends on the observations alone, from one iteration of an
/// adjustment to the next.
///
/// Every element of `a` and `rhs` receives its terms in global observation order, as the serial
/// accumulation did; cameras write disjoint blocks, so they are summed in parallel and the
/// shared calibration blocks serially.
#[allow(clippy::too_many_arguments)]
fn assemble(
    model: &Model, scene: &Scene, layout: &BTreeMap<u32, (usize, usize)>, focal_layout: &BTreeMap<u32, (usize, usize)>,
    rig_layout: &BTreeMap<u32, usize>, basis: nalgebra::Matrix3x2<f64>, lambda: f64, a: &mut DMatrix<f64>, rhs: &mut DVector<f64>,
    Work { linearized, blocks, cameras }: &mut Work,
) -> Result<()> {
    linearized.resize(model.points.iter().map(|p| p.observations.len()).sum(), Linearized::default());
    blocks.resize_with(model.points.len(), PointBlock::default);
    let slices = for_points(&model.points, linearized);
    model.points.par_iter().zip(slices).zip(blocks).try_for_each(|((p, out), PointBlock { inverse, gradient, cross })| -> Result<()> {
        let mut c = Matrix3::zeros();
        *gradient = Vector3::zeros();
        // J^T Jp in first-seen order; sorted by offset below like the map was. Rows past the
        // columns of a block are zero.
        cross.clear();
        cross.reserve_exact(p.observations.len() + 2);
        let mut add_cross = |offset: usize, rows: usize, m: nalgebra::SMatrix<f64, 6, 3>| {
            match cross.iter_mut().find(|e| e.0 == offset) {
                Some((_, block)) => block.m += m,
                None => cross.push((offset, CrossBlock { rows, m })),
            }
        };
        for (o, slot) in p.observations.iter().zip(out.iter_mut()) {
            let (r, jc, jp, jf, columns, jr) = jacobians_fixed(&model.poses[&o.body], p.xyz, scene.sensor(o.sensor)?, o.pixel)
                .context("invalid pixel BA observation")?;
            let weight = (2. / r.norm().max(2.)).sqrt();
            let r = r * weight;
            let jp = jp * weight;
            c += jp.transpose() * jp;
            *gradient += jp.transpose() * r;
            *slot = Linearized { r, ..Default::default() };
            if let Some(&(offset, n)) = layout.get(&o.body) {
                let mut j = Matrix2x6::zeros();
                j.fixed_view_mut::<2, 3>(0, 0).copy_from(&jc.fixed_view::<2, 3>(0, 0));
                if n == 5 {
                    j.fixed_view_mut::<2, 2>(0, 3).copy_from(&(jc.fixed_view::<2, 3>(0, 3) * basis));
                } else {
                    j.fixed_view_mut::<2, 3>(0, 3).copy_from(&jc.fixed_view::<2, 3>(0, 3));
                }
                let j = j * weight;
                slot.camera = Some((offset, n));
                slot.jc = j;
                add_cross(offset, n, j.transpose() * jp);
            }
            if let Some(&(offset, n)) = focal_layout.get(&o.sensor) {
                debug_assert!(n == columns || n == columns + 2);
                let mut j = Matrix2x4::zeros();
                j.columns_mut(0, columns).copy_from(&(jf * weight).columns(0, columns));
                if n > columns {
                    let [fx, fy, ..] = intrinsics(scene.sensor(o.sensor)?);
                    j[(0, columns)] = fx * weight;
                    j[(1, columns + 1)] = fy * weight;
                }
                slot.focal = Some((offset, n));
                slot.jf = j;
                let mut v = nalgebra::SMatrix::<f64, 6, 3>::zeros();
                v.fixed_view_mut::<4, 3>(0, 0).copy_from(&(j.transpose() * jp));
                add_cross(offset, n, v);
            }
            if let Some(&offset) = rig_layout.get(&o.sensor) {
                let j = jr * weight;
                slot.rig = Some(offset);
                slot.jr = j;
                add_cross(offset, 6, j.transpose() * jp);
            }
        }
        for i in 0..3 {
            c[(i, i)] += lambda * c[(i, i)].max(1e-8);
        }
        cross.sort_unstable_by_key(|e| e.0);
        *inverse = c.cholesky().context("singular pixel point block")?.inverse();
        Ok(())
    })?;

    // Camera blocks: J^T J, the camera/calibration/rig blocks both ways, and J^T r, per camera.
    if cameras.is_empty() {
        let mut members: BTreeMap<u32, Vec<u32>> = layout.keys().map(|&id| (id, Vec::new())).collect();
        for (i, o) in model.points.iter().flat_map(|p| &p.observations).enumerate() {
            if let Some(list) = members.get_mut(&o.body) { list.push(i as u32); }
        }
        cameras.extend(members.into_iter().filter(|(_, list)| !list.is_empty()).map(|(id, list)| (layout[&id].0, list)));
    }
    let linearized = &*linearized;
    // Per camera only its own block, its calibration/rig columns (both ways) and J^T r are nonzero.
    type CameraUpdate = (usize, usize, DMatrix<f64>, DVector<f64>, Vec<(usize, usize, DMatrix<f64>, DMatrix<f64>)>);
    let updates: Vec<CameraUpdate> = cameras.par_iter().map(|(offset, members)| {
        let n = linearized[members[0] as usize].camera.unwrap().1;
        let mut own = DMatrix::<f64>::zeros(n, n);
        let mut right = DVector::<f64>::zeros(n);
        // (shared offset, columns, camera x shared, shared x camera).
        let mut calibration: Vec<(usize, usize, DMatrix<f64>, DMatrix<f64>)> = Vec::new();
        for &i in members {
            let l = &linearized[i as usize];
            for c in 0..n {
                for r in 0..n {
                    own[(r, c)] += l.jc[(0, r)] * l.jc[(0, c)] + l.jc[(1, r)] * l.jc[(1, c)];
                }
            }
            if let Some((focal, m)) = l.focal {
                let k = match calibration.iter().position(|e| e.0 == focal) {
                    Some(k) => k,
                    None => {
                        calibration.push((focal, m, DMatrix::zeros(n, m), DMatrix::zeros(m, n)));
                        calibration.len() - 1
                    }
                };
                let (_, _, rows, columns) = &mut calibration[k];
                for c in 0..m {
                    for r in 0..n {
                        rows[(r, c)] += l.jc[(0, r)] * l.jf[(0, c)] + l.jc[(1, r)] * l.jf[(1, c)];
                    }
                }
                for c in 0..n {
                    for r in 0..m {
                        columns[(r, c)] += l.jf[(0, r)] * l.jc[(0, c)] + l.jf[(1, r)] * l.jc[(1, c)];
                    }
                }
            }
            if let Some(rig_off) = l.rig {
                let m = 6usize;
                let k = match calibration.iter().position(|e| e.0 == rig_off) {
                    Some(k) => k,
                    None => {
                        calibration.push((rig_off, m, DMatrix::zeros(n, m), DMatrix::zeros(m, n)));
                        calibration.len() - 1
                    }
                };
                let (_, _, rows, columns) = &mut calibration[k];
                for c in 0..m {
                    for r in 0..n {
                        rows[(r, c)] += l.jc[(0, r)] * l.jr[(0, c)] + l.jc[(1, r)] * l.jr[(1, c)];
                    }
                }
                for c in 0..n {
                    for r in 0..m {
                        columns[(r, c)] += l.jr[(0, r)] * l.jc[(0, c)] + l.jr[(1, r)] * l.jc[(1, c)];
                    }
                }
            }
            for r in 0..n {
                right[r] -= l.jc[(0, r)] * l.r[0] + l.jc[(1, r)] * l.r[1];
            }
        }
        (*offset, n, own, right, calibration)
    }).collect();
    // Each element below was written by one camera only, so adding to the zero system is exact.
    for (offset, n, own, right, calibration) in updates {
        for r in 0..n {
            for c in 0..n {
                a[(offset + r, offset + c)] += own[(r, c)];
            }
            rhs[offset + r] += right[r];
        }
        for (focal, m, rows, columns) in calibration {
            for r in 0..n {
                for c in 0..m {
                    a[(offset + r, focal + c)] += rows[(r, c)];
                }
            }
            for r in 0..m {
                for c in 0..n {
                    a[(focal + r, offset + c)] += columns[(r, c)];
                }
            }
        }
    }
    // Shared calibration and rig blocks: J^T J, cross terms, and J^T r over every observation, in order.
    for l in linearized {
        if let Some((focal, m)) = l.focal {
            add_normal(a, focal, focal, &l.jf, m, &l.jf, m);
            for r in 0..m {
                rhs[focal + r] -= l.jf[(0, r)] * l.r[0] + l.jf[(1, r)] * l.r[1];
            }
            if let Some(rig_off) = l.rig {
                add_normal(a, focal, rig_off, &l.jf, m, &l.jr, 6);
                add_normal(a, rig_off, focal, &l.jr, 6, &l.jf, m);
            }
        }
        if let Some(rig_off) = l.rig {
            add_normal(a, rig_off, rig_off, &l.jr, 6, &l.jr, 6);
            for r in 0..6 {
                rhs[rig_off + r] -= l.jr[(0, r)] * l.r[0] + l.jr[(1, r)] * l.r[1];
            }
        }
    }
    Ok(())
}

pub fn optimize(model: &mut Model, scene: &mut Scene, iterations: usize) -> Result<Vec<Iteration>> {
    optimize_selected(model, scene, iterations, None, Centre::Fixed)
}

fn optimize_selected(model: &mut Model, scene: &mut Scene, iterations: usize, active: Option<&BTreeSet<u32>>, centre: Centre) -> Result<Vec<Iteration>> {
    if !scene.uses_pixel_ba() {
        return Ok(vec![]);
    }
    scene.validate()?;
    // Reuse the existing track/gauge validation without running angular BA.
    super::optimize_scene(model, scene, &model.poses.keys().copied().collect(), 0)?;
    ensure!(
        model.poses.len() >= 3,
        "pinhole calibration needs at least three registered views"
    );
    let mut layout = BTreeMap::new();
    let mut dimension = 0;
    for &id in model.poses.keys() {
        if id == model.first || active.is_some_and(|ids| !ids.contains(&id)) {
            continue;
        }
        let n = if id == model.second { 5 } else { 6 };
        layout.insert(id, (dimension, n));
        dimension += n;
    }
    let mut focal_layout = BTreeMap::new();
    let mut centre_priors = Vec::new();
    let mut rig_layout = BTreeMap::new();
    let ref_sensor = scene.sensors.first().map(|s| s.id);
    let seen_by_three = |sensor: u32| {
        let mut bodies = model.points.iter().flat_map(|p| &p.observations).filter(|o| o.sensor == sensor).map(|o| o.body);
        let first = bodies.next();
        let second = bodies.find(|&b| Some(b) != first);
        bodies.any(|b| Some(b) != first && Some(b) != second)
    };
    for s in &scene.sensors {
        if active.is_none() && seen_by_three(s.id) {
            let mut n = if s.model == "SIMPLE_RADIAL" || s.model == "OPENCV_FISHEYE" { 2 } else { 1 };
            if centre == Centre::Free {
                centre_priors.push(CentrePrior::new(s, dimension + n));
                n += 2;
            }
            focal_layout.insert(s.id, (dimension, n));
            dimension += n;
            if scene.is_rig() && Some(s.id) != ref_sensor {
                rig_layout.insert(s.id, dimension);
                dimension += 6;
            }
        }
    }
    let mut rig_prior = RigPrior::build(model, scene, &layout, active.is_none(), &mut dimension);
    let mut current = objective(model, scene)
        + centre_priors.iter().map(|c| c.cost(scene)).sum::<f64>()
        + rig_prior
            .as_ref()
            .map_or(0.0, |rp| rp.cost(model, &rp.back_from_front, rp.baseline_in_front));
    ensure!(current.is_finite(), "invalid pinhole BA initial state");
    let mut lambda = 1e-3;
    let mut history = Vec::new();
    let (mut work, mut rows) = (Work::default(), None);
    for iteration in 0..iterations {
        // Added to POMap: a sign of life, and the moment a caller can ask to stop.
        eprintln!("{}", serde_json::json!({"stage":"ba_iteration","iteration":iteration,"of":iterations}));
        // With `active` the model is only a window of the whole.
        if active.is_none() {
            crate::events::show(model, scene);
        }
        ensure!(
            !crate::features::STOP.load(std::sync::atomic::Ordering::Relaxed),
            "interrupted"
        );
        let mut a = DMatrix::<f64>::zeros(dimension, dimension);
        let mut rhs = DVector::<f64>::zeros(dimension);
        let basis = tangent(model.poses[&model.second].translation).transpose();
        assemble(model, scene, &layout, &focal_layout, &rig_layout, basis, lambda, &mut a, &mut rhs, &mut work)?;
        if let Some(rp) = &rig_prior {
            rp.add_to_normal(model, &layout, basis, &mut a, &mut rhs);
        }
        for c in &centre_priors {
            c.add_to_normal(scene, &mut a, &mut rhs)?;
        }
        for i in 0..dimension {
            a[(i, i)] += lambda * a[(i, i)].max(1e-8);
        }
        eliminate_parallel(&mut a, &mut rhs, &work.blocks, rows.get_or_insert_with(|| RowBlocks::of(&work.blocks, dimension)));
        let Some(step) = crate::ba::spd_solve(a, &rhs) else {
            lambda *= 10.;
            if lambda > 1e12 {
                break;
            }
            continue;
        };
        let before = (Moved::of(model), scene.sensors.clone());
        let mut valid = step.iter().all(|x| x.is_finite());
        for (&id, &(offset, n)) in &layout {
            let pose = model.poses.get_mut(&id).unwrap();
            pose.rotation = UnitQuaternion::from_scaled_axis(Vector3::new(
                step[offset],
                step[offset + 1],
                step[offset + 2],
            )) * pose.rotation;
            if n == 5 {
                pose.translation = (pose.translation
                    + basis * Vector2::new(step[offset + 3], step[offset + 4]))
                .normalize();
            } else {
                pose.translation +=
                    Vector3::new(step[offset + 3], step[offset + 4], step[offset + 5]);
            }
        }
        for s in &mut scene.sensors {
            if let Some(&(offset, _)) = focal_layout.get(&s.id) {
                if let Some(c) = centre_priors.iter().find(|c| c.sensor == s.id) {
                    c.moved(s, &step);
                }
                let scale = step[offset].exp();
                s.params[0] *= scale;
                if s.model == "PINHOLE" || s.model == "OPENCV_FISHEYE" {
                    s.params[1] *= scale;
                }
                if s.model == "SIMPLE_RADIAL" || s.model == "OPENCV_FISHEYE" {
                    // SIMPLE_RADIAL k sits after f,cx,cy; fisheye k1 after fx,fy,cx,cy.
                    s.params[if s.model == "OPENCV_FISHEYE" { 4 } else { 3 }] += step[offset + 1];
                }
                if let Some([focal, k1]) = s.known {
                    s.params[0] = s.params[0].clamp(focal * (1. - KNOWN_FOCAL), focal * (1. + KNOWN_FOCAL));
                    s.params[1] = s.params[0];
                    s.params[4] = s.params[4].clamp(k1 - KNOWN_K1, k1 + KNOWN_K1);
                }
                valid &= s.validate().is_ok();
                let [fx, fy, _, _] = intrinsics(s);
                let long_side = s.width.max(s.height) as f64;
                valid &= fx.is_finite()
                    && fy.is_finite()
                    // Circular fisheye lenses (~190 deg) put f near long_side/3.7;
                    // use long_side so portrait and landscape cameras share the same focal bounds.
                    && fx >= long_side * if s.model == "OPENCV_FISHEYE" { 0.1 } else { 0.15 }
                    && fx <= long_side * 6.;
            }
            if let Some(&offset) = rig_layout.get(&s.id) {
                if let (Ok(r_old), Ok(p_old)) = (s.rotation(), s.translation()) {
                    let r_new = UnitQuaternion::from_scaled_axis(Vector3::new(
                        step[offset],
                        step[offset + 1],
                        step[offset + 2],
                    )) * r_old;
                    let q = r_new.quaternion();
                    s.body_from_sensor_qwxyz = [q.w, q.i, q.j, q.k];
                    let p_new = p_old
                        + Vector3::new(step[offset + 3], step[offset + 4], step[offset + 5]);
                    s.body_from_sensor_xyz = [p_new.x, p_new.y, p_new.z];
                    valid &= s.validate().is_ok();
                } else {
                    valid = false;
                }
            }
        }
        let trial_rig = rig_prior.as_ref().map(|rp| {
            if let Some(offset) = rp.slot {
                let r = UnitQuaternion::from_scaled_axis(Vector3::new(
                    step[offset],
                    step[offset + 1],
                    step[offset + 2],
                )) * rp.back_from_front;
                let b = rp.baseline_in_front
                    + Vector3::new(step[offset + 3], step[offset + 4], step[offset + 5]);
                valid &= b.iter().all(|v| v.is_finite());
                (r, b)
            } else {
                (rp.back_from_front, rp.baseline_in_front)
            }
        });
        move_points(model, &work.blocks, &step);
        let trial = if valid {
            objective(model, scene)
                + centre_priors.iter().map(|c| c.cost(scene)).sum::<f64>()
                + rig_prior
                    .as_ref()
                    .zip(trial_rig.as_ref())
                    .map_or(0.0, |(rp, &(r, b))| rp.cost(model, &r, b))
        } else {
            f64::INFINITY
        };
        let accepted = trial.is_finite() && trial < current;
        history.push(Iteration {
            iteration,
            before: current,
            trial: if trial.is_finite() { trial } else { f64::MAX },
            damping: lambda,
            accepted,
        });
        if accepted {
            let improvement = current - trial;
            if let (Some(rp), Some((r, b))) = (&mut rig_prior, trial_rig) {
                rp.back_from_front = r;
                rp.baseline_in_front = b;
            }
            current = trial;
            lambda = (lambda / 3.).max(1e-12);
            if improvement < 1e-8f64.max(SETTLED * current) || step.norm() < 1e-9 {
                break;
            }
        } else {
            before.0.restore(model);
            scene.sensors = before.1;
            lambda *= 10.;
            if lambda > 1e12 {
                break;
            }
        }
    }
    // Serialized bearings must agree with the calibrated sensor, including on resume.
    let scene = &*scene;
    model.points.par_iter_mut().try_for_each(|p| -> Result<()> {
        for o in &mut p.observations {
            o.ray = scene.sensor(o.sensor)?.bearing(o.pixel[0], o.pixel[1])?;
        }
        Ok(())
    })?;
    Ok(history)
}
