// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap src/export.rs (f4d9086); see NOTICE.
//! COLMAP `cameras.bin`, `images.bin` and `points3D.bin` of a model, in memory.
use crate::{
    model::{Model, Observation},
    scene::{Frame, Scene, Sensor, View},
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};

/// Which photos the exported cameras describe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lens {
    /// The photos as they are: SIMPLE_RADIAL cameras with the estimated distortion.
    Original,
    /// Photos resampled with [`crate::undistort::rgba`]: SIMPLE_PINHOLE cameras, as the desktop
    /// writes for training.
    Undistorted,
}

pub struct Binaries {
    pub cameras: Vec<u8>,
    pub images: Vec<u8>,
    pub points3d: Vec<u8>,
}

/// One view of a registered photo (an ordinary photo is its own only view) with its exported camera (world-to-camera rotation and translation).
#[derive(Clone, Debug, Serialize)]
pub struct CameraPose {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    /// COLMAP SIMPLE_RADIAL `k`; 0 for undistorted photos.
    pub k: f64,
    pub center: [f64; 3],
    pub qwxyz: [f64; 4],
    pub txyz: [f64; 3],
}

impl Lens {
    fn sensor(self, source: &Sensor) -> Sensor {
        match self {
            Self::Original => source.clone(),
            Self::Undistorted => source.without_distortion(),
        }
    }
    fn pixel(self, source: &Sensor, target: &Sensor, o: &Observation) -> Result<[f64; 2]> {
        match self {
            Self::Original => Ok(o.pixel),
            Self::Undistorted => target.project(source.bearing(o.pixel[0], o.pixel[1])?),
        }
    }
}

/// The views of the registered photos in capture order.
fn views<'a>(model: &Model, scene: &'a Scene) -> Vec<(&'a Frame, &'a View)> {
    let mut frames: Vec<_> = scene.frames.iter().filter(|f| model.poses.contains_key(&f.id)).collect();
    frames.sort_by_key(|f| f.order);
    frames.into_iter().flat_map(|f| f.views.iter().map(move |v| (f, v))).collect()
}

/// Registered photos in capture order, as `images.bin` lists them.
pub fn cameras(model: &Model, scene: &Scene, lens: Lens) -> Result<Vec<CameraPose>> {
    views(model, scene)
        .into_iter()
        .map(|(frame, view)| {
            let sensor = lens.sensor(scene.sensor(view.sensor_id)?);
            let pose = sensor.sensor_pose(&model.poses[&frame.id])?;
            let [fx, fy, cx, cy] = sensor.intrinsics();
            let (q, t, center) = (pose.rotation.quaternion(), pose.translation, pose.center());
            Ok(CameraPose {
                name: view.name.clone(),
                width: sensor.width,
                height: sensor.height,
                fx,
                fy,
                cx,
                cy,
                k: if sensor.model == "SIMPLE_RADIAL" { sensor.params[3] } else { 0. },
                center: center.into(),
                qwxyz: [q.w, q.i, q.j, q.k],
                txyz: t.into(),
            })
        })
        .collect()
}

/// Pixel error of every observation in the exported photos, point by point.
fn point_errors(model: &Model, scene: &Scene, lens: Lens) -> Result<Vec<Vec<f64>>> {
    model
        .points
        .iter()
        .map(|p| {
            p.observations
                .iter()
                .map(|o| {
                    let source = scene.sensor(o.sensor)?;
                    let seen = model.poses[&o.body].transform(p.xyz) - source.translation()?;
                    if source.model == "EQUIRECTANGULAR" {
                        // Left and right edge are one place, and near the poles a step sideways is
                        // a small one: the angle, in pixels along the horizon.
                        return Ok(seen.angle(&o.ray) / std::f64::consts::TAU * f64::from(source.width));
                    }
                    let target = lens.sensor(source);
                    let projected = target.project(seen)?;
                    let pixel = lens.pixel(source, &target, o)?;
                    Ok((projected[0] - pixel[0]).hypot(projected[1] - pixel[1]))
                })
                .collect()
        })
        .collect()
}

/// Mean reprojection error over all observations, in pixels of the original photos.
pub fn mean_error_px(model: &Model, scene: &Scene) -> Result<f64> {
    let errors = point_errors(model, scene, Lens::Original)?;
    let count = errors.iter().map(Vec::len).sum::<usize>().max(1);
    Ok(errors.iter().flatten().sum::<f64>() / count as f64)
}

pub fn export(model: &Model, scene: &Scene, lens: Lens) -> Result<Binaries> {
    ensure!(scene.kind == "pinhole" || scene.kind == "central_cube6", "a panorama is exported as its views");
    ensure!(model.points.len() >= 3, "consumer requires at least three triangulated points");

    let mut cameras = Vec::new();
    cameras.extend((scene.sensors.len() as u64).to_le_bytes());
    for source in &scene.sensors {
        let sensor = lens.sensor(source);
        let model_id = match sensor.model.as_str() {
            "SIMPLE_PINHOLE" => 0i32,
            "PINHOLE" => 1,
            "SIMPLE_RADIAL" => 2,
            "OPENCV_FISHEYE" => 5,
            other => anyhow::bail!("unsupported output camera {other}"),
        };
        cameras.extend((sensor.id as i32).to_le_bytes());
        cameras.extend(model_id.to_le_bytes());
        cameras.extend(u64::from(sensor.width).to_le_bytes());
        cameras.extend(u64::from(sensor.height).to_le_bytes());
        for p in &sensor.params {
            cameras.extend(p.to_le_bytes());
        }
    }

    let mut observed: HashMap<(u32, u32), Vec<(u64, &Observation)>> = HashMap::new();
    for p in &model.points {
        for o in &p.observations {
            observed.entry((o.body, o.sensor)).or_default().push((p.id, o));
        }
    }
    let views = views(model, scene);
    let mut images = Vec::new();
    images.extend((views.len() as u64).to_le_bytes());
    let mut tracks: BTreeMap<u64, Vec<(i32, u32)>> = BTreeMap::new();
    for (index, (frame, view)) in views.into_iter().enumerate() {
        let image_id = i32::try_from(index + 1)?;
        let source = scene.sensor(view.sensor_id)?;
        let target = lens.sensor(source);
        let pose = source.sensor_pose(&model.poses[&frame.id])?;
        let (q, t) = (pose.rotation.quaternion(), pose.translation);
        images.extend(image_id.to_le_bytes());
        for x in [q.w, q.i, q.j, q.k, t.x, t.y, t.z] {
            images.extend(x.to_le_bytes());
        }
        images.extend((source.id as i32).to_le_bytes());
        images.extend(view.name.as_bytes());
        images.push(0);
        let mut observations = observed.remove(&(frame.id, view.sensor_id)).unwrap_or_default();
        observations.sort_by_key(|(id, _)| *id);
        images.extend((observations.len() as u64).to_le_bytes());
        for (slot, (point, o)) in observations.into_iter().enumerate() {
            let pixel = lens.pixel(source, &target, o)?;
            images.extend(pixel[0].to_le_bytes());
            images.extend(pixel[1].to_le_bytes());
            images.extend(point.to_le_bytes());
            tracks.entry(point).or_default().push((image_id, slot as u32));
        }
    }

    let errors = point_errors(model, scene, lens)?;
    let mut points3d = Vec::new();
    points3d.extend((model.points.len() as u64).to_le_bytes());
    for (p, errors) in model.points.iter().zip(errors) {
        ensure!(p.xyz.iter().all(|x| x.is_finite()), "nonfinite output point");
        points3d.extend(p.id.to_le_bytes());
        for x in p.xyz.iter() {
            points3d.extend(x.to_le_bytes());
        }
        points3d.extend(p.rgb);
        points3d.extend((errors.iter().sum::<f64>() / errors.len().max(1) as f64).to_le_bytes());
        let track = tracks.get(&p.id).context("point missing exported track")?;
        points3d.extend((track.len() as u64).to_le_bytes());
        for &(image, index) in track {
            points3d.extend(image.to_le_bytes());
            points3d.extend(index.to_le_bytes());
        }
    }
    Ok(Binaries { cameras, images, points3d })
}
