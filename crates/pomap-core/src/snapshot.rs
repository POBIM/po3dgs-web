// SPDX-License-Identifier: Apache-2.0
//! What a live view needs of a model that is still growing, and how often it gets it.
use crate::{model::Model, orientation, scene::Scene};
use std::time::Duration;
use web_time::Instant;

/// Most points of one snapshot; of a larger model every second, third, … point is shown.
const MAX_POINTS: usize = 100_000;
/// Rest between two snapshots of a running pass.
const EVERY: Duration = Duration::from_secs(1);
/// The up direction costs far more than the rest of a snapshot. Both numbers are the desktop's, see
/// `orientation::LiveReporter`.
const LEVEL_EVERY: Duration = Duration::from_secs(10);
const LEVEL_CAMERAS: usize = 5;

/// The cameras and points placed so far, flat and in single precision for drawing.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Snapshot {
    /// Index of every placed photo, in capture order.
    pub photos: Vec<u32>,
    /// Seven numbers per photo: the camera's centre, then its camera-to-world rotation x, y, z, w.
    pub poses: Vec<f32>,
    /// Two numbers per photo: tangent of half the horizontal and of half the vertical field of view.
    /// A panorama, which sees everything, is shown as 90 by 90 degrees.
    pub fov: Vec<f32>,
    /// One number per photo: the radial distortion of its lens as it was taken, COLMAP's `k` of
    /// SIMPLE_RADIAL. 0 for a lens without it, and for panoramas and fisheye lenses, which a single
    /// number cannot describe.
    pub k: Vec<f32>,
    /// Three numbers per point.
    pub points: Vec<f32>,
    /// Three bytes per point.
    pub colors: Vec<u8>,
    /// Up in the scene, once enough cameras tell it.
    pub up: Option<[f64; 3]>,
}

impl Snapshot {
    fn new(model: &Model, scene: &Scene, up: Option<[f64; 3]>, max_points: usize) -> Self {
        let mut snapshot = Self { up, ..Self::default() };
        for (index, frame) in scene.frames.iter().enumerate() {
            let (Some(body), [view]) = (model.poses.get(&frame.id), frame.views.as_slice()) else { continue };
            let Ok(sensor) = scene.sensor(view.sensor_id) else { continue };
            let Ok(pose) = sensor.sensor_pose(body) else { continue };
            let (center, turn) = (pose.center(), pose.rotation.inverse());
            let fov = if sensor.model == "EQUIRECTANGULAR" {
                [1.; 2]
            } else {
                let [fx, fy, ..] = sensor.intrinsics();
                [f64::from(sensor.width) / (2. * fx), f64::from(sensor.height) / (2. * fy)]
            };
            let k = if sensor.model == "SIMPLE_RADIAL" { sensor.params[3] } else { 0. };
            snapshot.photos.push(index as u32);
            snapshot.k.push(k as f32);
            snapshot.poses.extend([center.x, center.y, center.z, turn.i, turn.j, turn.k, turn.w].map(|v| v as f32));
            snapshot.fov.extend(fov.map(|v| v as f32));
        }
        let step = model.points.len().div_ceil(max_points).max(1);
        snapshot.points.reserve_exact(3 * model.points.len().div_ceil(step));
        snapshot.colors.reserve_exact(3 * model.points.len().div_ceil(step));
        for point in model.points.iter().step_by(step) {
            snapshot.points.extend([point.xyz.x, point.xyz.y, point.xyz.z].map(|v| v as f32));
            snapshot.colors.extend(point.rgb);
        }
        snapshot
    }
}

/// Hands snapshots to one listener, with a rest between them.
pub(crate) struct Live {
    listener: Box<dyn FnMut(Snapshot)>,
    every: Duration,
    shown: Option<Instant>,
    up: Option<[f64; 3]>,
    leveled: Option<Instant>,
}

impl Live {
    pub fn new(listener: impl FnMut(Snapshot) + 'static) -> Self {
        Self { listener: Box::new(listener), every: EVERY, shown: None, up: None, leveled: None }
    }

    /// Whether the last snapshot is old enough for another one.
    pub fn due(&self) -> bool {
        self.shown.is_none_or(|at| at.elapsed() >= self.every)
    }

    /// A model between two steps of a pass. Nothing is copied when the last one is still fresh.
    pub fn offer(&mut self, model: &Model, scene: &Scene) {
        if self.due() {
            if self.leveled.is_none_or(|at| at.elapsed() >= LEVEL_EVERY) {
                self.level(model, scene);
            }
            self.send(model, scene);
        }
    }

    /// The model at the end of a pass: always shown.
    pub fn show(&mut self, model: &Model, scene: &Scene) {
        self.level(model, scene);
        self.send(model, scene);
    }

    fn level(&mut self, model: &Model, scene: &Scene) {
        if model.poses.len() >= LEVEL_CAMERAS
            && let Ok(found) = orientation::estimate(model, scene)
        {
            self.up = found.up;
            self.leveled = Some(Instant::now());
        }
    }

    fn send(&mut self, model: &Model, scene: &Scene) {
        (self.listener)(Snapshot::new(model, scene, self.up, MAX_POINTS));
        self.shown = Some(Instant::now());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        geometry::Pose,
        model::Point,
        scene::{Frame, Sensor, View},
    };
    use nalgebra::{UnitQuaternion, Vector3};
    use std::{cell::RefCell, collections::BTreeMap, rc::Rc};

    fn scene(photos: u32) -> Scene {
        let sensor = Sensor {
            id: 1,
            model: "SIMPLE_RADIAL".into(),
            width: 1080,
            height: 1920,
            params: vec![900., 540., 960., 0.],
            body_from_sensor_qwxyz: [1., 0., 0., 0.],
            body_from_sensor_xyz: [0.; 3], known: None,
        };
        let frame = |i: u32| Frame { id: i + 1, order: i, views: vec![View { sensor_id: 1, name: format!("{i}.jpg"), mask: None }] };
        Scene {
            schema_version: 1,
            kind: "pinhole".into(),
            image_root: ".".into(),
            mask_root: None,
            sensors: vec![sensor],
            frames: (0..photos).map(frame).collect(),
            ring_layout: None,
            ring_pitch_deg: None,
        }
    }

    /// Level cameras at (id, 0, 0), each turned a little further to the side.
    fn model(placed: &[u32], points: usize) -> Model {
        let pose = |id: u32| {
            let rotation = UnitQuaternion::from_euler_angles(0., 0.3 * f64::from(id), 0.);
            Pose { rotation, translation: -(rotation * Vector3::new(f64::from(id), 0., 0.)) }
        };
        let point = |i: usize| Point { id: i as u64, xyz: Vector3::new(i as f64, 2., 3.), rgb: [i as u8, 7, 9], observations: vec![] };
        Model {
            poses: placed.iter().map(|&id| (id, pose(id))).collect::<BTreeMap<_, _>>(),
            points: (0..points).map(point).collect(),
            first: placed[0],
            second: placed[1],
        }
    }

    #[test]
    fn a_snapshot_has_centres_and_camera_to_world_turns_of_the_placed_photos() {
        let (model, scene) = (model(&[2, 4], 3), scene(5));
        let s = Snapshot::new(&model, &scene, Some([0., -1., 0.]), MAX_POINTS);
        assert_eq!(s.photos, [1, 3], "photos count from 0");
        for (k, id) in [2f32, 4.].into_iter().enumerate() {
            let [x, y, z, i, j, l, w] = s.poses[7 * k..][..7] else { unreachable!() };
            assert!((x - id).abs() < 1e-6 && y.abs() + z.abs() < 1e-6, "centre {x} {y} {z}");
            // The way the camera looks, turned into the world, must be seen straight ahead.
            let turn = UnitQuaternion::new_normalize(nalgebra::Quaternion::new(w, i, j, l)).cast::<f64>();
            let ahead = turn * Vector3::z() + Vector3::new(f64::from(x), f64::from(y), f64::from(z));
            let seen = model.poses[&(id as u32)].transform(ahead);
            assert!((seen - Vector3::z()).norm() < 1e-6, "{seen}");
        }
        assert_eq!(s.fov, [0.6, 1920. / 1800., 0.6, 1920. / 1800.].map(|v: f64| v as f32));
        assert_eq!(s.k, [0., 0.]);
        assert_eq!(s.points, [0., 2., 3., 1., 2., 3., 2., 2., 3.]);
        assert_eq!(s.colors, [0, 7, 9, 1, 7, 9, 2, 7, 9]);
        assert_eq!(s.up, Some([0., -1., 0.]));
    }

    #[test]
    fn a_snapshot_tells_the_distortion_of_ordinary_lenses_only() {
        let mut scene = scene(3);
        scene.sensors[0].params[3] = -0.0625;
        let fisheye = Sensor { id: 2, model: "OPENCV_FISHEYE".into(), params: vec![300., 300., 540., 960., 0.06, 0., 0., 0.], ..scene.sensors[0].clone() };
        scene.sensors.push(fisheye);
        scene.frames[1].views[0].sensor_id = 2;
        let s = Snapshot::new(&model(&[1, 2, 3], 1), &scene, None, MAX_POINTS);
        assert_eq!(s.photos, [0, 1, 2]);
        assert_eq!(s.k, [-0.0625, 0., -0.0625], "one value per photo, in their order");
    }

    #[test]
    fn a_large_model_is_thinned_out_evenly() {
        let scene = scene(2);
        for (points, most, expected) in [(10, 10, 10), (11, 10, 6), (100, 10, 10), (101, 10, 10), (0, 10, 0)] {
            let s = Snapshot::new(&model(&[1, 2], points), &scene, None, most);
            assert_eq!((s.points.len(), s.colors.len()), (3 * expected, 3 * expected), "{points} points, at most {most}");
            let gaps: Vec<f32> = s.points.chunks(3).map(|p| p[0]).collect();
            assert!(gaps.windows(2).all(|w| w[1] - w[0] == gaps[1] - gaps[0]), "{gaps:?}");
        }
    }

    #[test]
    fn models_in_quick_succession_are_not_copied_but_the_last_one_is_shown() {
        let seen = Rc::new(RefCell::new(Vec::new()));
        let sink = seen.clone();
        let mut live = Live::new(move |s| sink.borrow_mut().push((s.photos.len(), s.up.is_some())));
        let scene = scene(8);
        live.offer(&model(&[1, 2], 1), &scene);
        live.offer(&model(&[1, 2, 3], 1), &scene);
        assert_eq!(*seen.borrow(), [(2, false)], "the second came too soon");
        live.every = Duration::ZERO;
        live.offer(&model(&[1, 2, 3, 4, 5], 1), &scene);
        live.every = EVERY;
        live.offer(&model(&[1, 2, 3, 4, 5, 6], 1), &scene);
        live.show(&model(&[1, 2, 3, 4, 5, 6, 7], 1), &scene);
        assert_eq!(*seen.borrow(), [(2, false), (5, true), (7, true)], "five cameras tell where up is");
    }
}
