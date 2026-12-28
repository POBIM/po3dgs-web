// SPDX-License-Identifier: Apache-2.0
// The first four tests are adapted from POMap tests/projection.rs (f4d9086); see NOTICE.
//! Panoramas with their flat views, and the two lenses of a 360 degree camera: whole sessions from
//! features to COLMAP files.
use nalgebra::{UnitQuaternion, Vector3};
use pomap_core::{
    Capture, ImageInput, LensModel, Options, Session,
    colmap::{self, Lens},
    geometry::Pose,
    model::{Model, Observation, Point},
    projection::{Views, ring_sensors_aspect, view_observations},
    scene::{Frame, RingLayout, Scene, Sensor, View, cube_rotation, ring_rotation},
};

fn views(layout: &str, horizontal: usize) -> Views {
    let pitch = match layout {
        "exterior" => 30.,
        "triple-ring" => 45.,
        _ => 0.,
    };
    Views { size: 1280, fov: 110., horizontal, layout: layout.into(), pitch, aspect: "1:1".into() }
}

fn panorama(width: u32) -> Sensor {
    Sensor {
        id: 1,
        model: "EQUIRECTANGULAR".into(),
        width,
        height: width / 2,
        params: vec![],
        body_from_sensor_qwxyz: [1., 0., 0., 0.],
        body_from_sensor_xyz: [0.; 3], known: None,
    }
}

fn scene(frames: u32) -> Scene {
    let view = |id: u32| vec![View { sensor_id: 1, name: format!("{id}.jpg"), mask: None }];
    Scene {
        schema_version: 1,
        kind: "equirectangular".into(),
        image_root: ".".into(),
        mask_root: None,
        sensors: vec![panorama(1600)],
        frames: (1..=frames).map(|id| Frame { id, order: id - 1, views: view(id) }).collect(),
        ring_layout: None,
        ring_pitch_deg: None,
    }
}

#[test]
fn every_layout_looks_where_the_desktop_looks() {
    let cube = views("interior", 4).sensors().unwrap();
    assert_eq!(cube.len(), 6);
    for (i, s) in cube.iter().enumerate() {
        assert!((s.bearing(640., 640.).unwrap() - cube_rotation(i) * Vector3::z()).norm() < 1e-12);
    }
    for (layout, ring, horizontal, count, pitch) in
        [("interior", RingLayout::Interior, 8, 10, 0.), ("exterior", RingLayout::Exterior, 4, 5, 30.), ("triple-ring", RingLayout::TripleRing, 8, 24, 45.)]
    {
        let sensors = views(layout, horizontal).sensors().unwrap();
        assert_eq!(sensors.len(), count);
        for (i, s) in sensors.iter().enumerate() {
            assert!(s.rotation().unwrap().angle_to(&ring_rotation(i, horizontal, ring, pitch)) < 1e-12);
        }
        views(layout, horizontal).scene(&scene(3)).unwrap();
    }
}

#[test]
fn portrait_full_sphere_has_no_projection_holes() {
    for aspect in ["3:4", "9:16"] {
        for horizontal in [6, 8, 10] {
            for fov in [90., 100., 110., 120.] {
                let Ok(sensors) = ring_sensors_aspect(1920, fov, horizontal, RingLayout::Interior, 0., aspect) else { continue };
                for (latitude, longitude) in (-90..=90).step_by(2).flat_map(|a| (0..360).step_by(4).map(move |b| (a, b))) {
                    let (lat, lon) = (f64::from(latitude).to_radians(), f64::from(longitude).to_radians());
                    let ray = Vector3::new(lat.cos() * lon.sin(), lat.sin(), lat.cos() * lon.cos());
                    let seen = |s: &Sensor| {
                        s.project(ray).is_ok_and(|[x, y]| {
                            x >= -1e-8 && x <= f64::from(s.width) + 1e-8 && y >= -1e-8 && y <= f64::from(s.height) + 1e-8
                        })
                    };
                    assert!(sensors.iter().any(seen), "hole: {aspect}, {horizontal} sides, FOV {fov}, {latitude}, {longitude}");
                }
            }
        }
    }
}

#[test]
fn changing_resolution_preserves_rays() {
    let sensors = |size| ring_sensors_aspect(size, 110., 4, RingLayout::Interior, 0., "1:1");
    for (a, b) in sensors(1920).unwrap().iter().zip(&sensors(2880).unwrap()) {
        for (x, y) in [(0.5, 0.5), (960., 960.), (1919.5, 1919.5)] {
            let ray = a.bearing(x, y).unwrap();
            let [u, v] = b.project(ray).unwrap();
            assert!((u - x * 1.5).abs() < 1e-8 && (v - y * 1.5).abs() < 1e-8);
        }
    }
    assert!(sensors(0).is_err() && sensors(4097).is_err());
}

#[test]
fn only_an_exterior_layout_shortens_tracks() {
    let around = (-1..=1).flat_map(|x| (-1..=1).flat_map(move |y| (-1..=1).map(move |z| Vector3::new(f64::from(x), f64::from(y), f64::from(z)))));
    let point = |(i, xyz): (usize, Vector3<f64>)| Point {
        id: i as u64 + 1,
        xyz,
        rgb: [45, 80, 130],
        observations: vec![Observation { body: 1, sensor: 1, feature: i as u32, ray: xyz.normalize(), pixel: panorama(1600).project(xyz).unwrap() }],
    };
    let model = Model {
        poses: [(1, Pose { rotation: UnitQuaternion::identity(), translation: Vector3::zeros() })].into(),
        points: around.filter(|v| v.norm_squared() > 0.).enumerate().map(point).collect(),
        first: 1,
        second: 1,
    };
    // An exterior layout sees no more than 25 degrees above the horizon.
    for (layout, kept) in [("interior", 26), ("triple-ring", 26), ("exterior", 17)] {
        let rig = views(layout, 4).scene(&scene(1)).unwrap();
        let seen = view_observations(&model, &rig).unwrap();
        assert_eq!(seen.points.len(), kept, "{layout}");
        for o in seen.points.iter().flat_map(|p| &p.observations) {
            let ray = rig.sensor(o.sensor).unwrap().bearing(o.pixel[0], o.pixel[1]).unwrap();
            assert!(ray.angle(&o.ray) < 1e-9);
        }
        let files = colmap::export(&seen, &rig, Lens::Original).unwrap();
        let count = |bytes: &[u8]| u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        assert_eq!([count(&files.cameras), count(&files.images), count(&files.points3d)], [rig.sensors.len(), rig.sensors.len(), kept]);
    }
}

/// Fixed pseudo-random stream in -1..1.
struct Noise(u64);
impl Noise {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.
    }
}

const CAMERAS: usize = 14;
const POINTS: usize = 700;

/// A walk with a 360 degree camera through a room, its points all around.
fn walk(points: usize) -> (Vec<Pose>, Vec<Vector3<f64>>) {
    let mut noise = Noise(4242);
    let points = (0..points)
        .map(|i| {
            let mut p = [4. * noise.next(), 2. * noise.next(), 4. * noise.next()];
            // On a wall, the floor or the ceiling.
            let axis = i % 3;
            p[axis] = p[axis].signum() * [5., 2., 5.][axis];
            Vector3::from(p)
        })
        .collect();
    let poses = (0..CAMERAS)
        .map(|i| {
            let t = i as f64;
            let rotation = UnitQuaternion::from_euler_angles(0.05 * (t * 0.9).sin(), 0.22 * t, 0.05 * t.cos());
            let center = Vector3::new(0.25 * (t - 6.5), 0.1 * (t * 0.7).sin(), 0.9 * (t * 0.35).sin());
            Pose { rotation, translation: -(rotation * center) }
        })
        .collect();
    (poses, points)
}

/// A descriptor of its own for every point.
fn descriptor(point: usize) -> [f32; 128] {
    let mut noise = Noise(point as u64 * 7919 + 13);
    let d: [f32; 128] = std::array::from_fn(|_| noise.next() as f32);
    let norm = d.iter().map(|v| v * v).sum::<f32>().sqrt();
    d.map(|v| v / norm)
}

/// The cameras stand where they stood, up to the scale and place of the whole.
fn assert_same_walk(found: &[Pose], truth: &[Pose], far: f64, turned: f64) {
    let apart = |of: &[Pose], i: usize| (of[i].center() - of[0].center()).norm();
    let last = truth.len() - 1;
    let scale = apart(truth, last) / apart(found, last);
    for i in 1..truth.len() {
        let off = (scale * apart(found, i) - apart(truth, i)).abs();
        assert!(off < far, "camera {i} is off by {off}");
        let turn = |of: &[Pose]| of[i].rotation * of[0].rotation.inverse();
        let angle = turn(found).angle_to(&turn(truth));
        assert!(angle < turned, "camera {i} is turned by {angle}");
    }
}

#[test]
fn a_panorama_capture_becomes_views_for_training() {
    let (poses, points) = walk(POINTS);
    let camera = panorama(1600);
    let mut noise = Noise(7);
    let pictures: Vec<Vec<[f32; 2]>> = poses
        .iter()
        .map(|pose| {
            points
                .iter()
                .map(|p| {
                    let [u, v] = camera.project(pose.transform(*p)).unwrap();
                    [(u + 0.2 * noise.next()).rem_euclid(1600.) as f32, (v + 0.2 * noise.next()) as f32]
                })
                .collect()
        })
        .collect();
    let descriptors: Vec<f32> = (0..POINTS).flat_map(descriptor).collect();

    let mut session = Session::new(Options::panoramas()).unwrap();
    for (i, keypoints) in pictures.iter().enumerate() {
        let image = ImageInput {
            name: &format!("frame_{i:04}.jpg"),
            width: 1600,
            height: 800,
            focal_px: None,
            keypoints: keypoints.as_flattened(),
            scores: &[0.9; POINTS],
            descriptors: &descriptors,
            rgb: &[90; 3 * POINTS],
        };
        if i == 1 {
            let wrong = session.add_image(&ImageInput { width: 1601, ..image }).unwrap_err().to_string();
            assert!(wrong.contains("2:1 equirectangular"), "{wrong}");
            let other = session.add_image(&ImageInput { width: 3200, height: 1600, ..image }).unwrap_err().to_string();
            assert!(other.contains("one size"), "{other}");
        }
        session.add_image(&image).unwrap();
        // The second half of the points is left to completion.
        session.add_dense_keypoints(i, keypoints.as_flattened(), &[90; 3 * POINTS]).unwrap();
    }
    // Every photo sees every point; the mapper gets the first half of them.
    let half: Vec<u32> = (0..POINTS as u32 / 2).flat_map(|i| [i, i]).collect();
    let feed = |session: &mut Session, pairs: Vec<[usize; 2]>| {
        assert!(pairs.iter().all(|&[a, b]| session.add_matches(a, b, &half, &[0.15; POINTS / 2]).unwrap() > 100));
    };
    let pairs = session.plan_pairs().unwrap();
    feed(&mut session, pairs);
    session.reconstruct(|_| true).unwrap();
    let pairs = session.plan_fine_pairs().unwrap();
    feed(&mut session, pairs);
    session.refine(|_| true).unwrap();

    let rest: Vec<u32> = (POINTS as u32 / 2..POINTS as u32).flat_map(|i| [i, i]).collect();
    for [a, b] in session.plan_completion().unwrap() {
        assert!(session.completion_anchors(a, b).unwrap().is_empty());
        assert_eq!(session.completion_geometry(a, b).unwrap()[3], 0.);
        session.add_completion_matches(a, b, &rest, &[0.1; POINTS / 2], false).unwrap();
    }
    assert!(session.complete().unwrap().added > POINTS / 3);

    let stats = session.stats().unwrap();
    assert_eq!((stats.registered_images, stats.pass, stats.quality_passed), (CAMERAS, "fine", true));
    assert!(stats.mean_reproj_error_px < 0.3, "{}", stats.mean_reproj_error_px);
    assert!(stats.warnings.is_empty(), "{:?}", stats.warnings);
    assert!(session.export(Lens::Original).is_err(), "a panorama is no picture to train on");

    let found: Vec<Pose> = session.model().unwrap().0.poses.values().cloned().collect();
    assert_same_walk(&found, &poses, 0.01, 2e-3);

    for (layout, horizontal, count) in [("interior", 4, 6), ("exterior", 4, 5), ("triple-ring", 6, 18)] {
        let (model, scene) = session.in_views(&views(layout, horizontal)).unwrap();
        let cameras = colmap::cameras(&model, &scene, Lens::Original).unwrap();
        assert_eq!(cameras.len(), count * CAMERAS);
        assert_eq!((cameras[0].name.as_str(), cameras[count].name.as_str()), ("body_000001_face_1.jpg", "body_000002_face_1.jpg"));
        assert!(cameras[..count].iter().all(|c| (Vector3::from(c.center) - Vector3::from(cameras[0].center)).norm() < 1e-9));
        let files = colmap::export(&model, &scene, Lens::Original).unwrap();
        assert_eq!(u64::from_le_bytes(files.images[..8].try_into().unwrap()), (count * CAMERAS) as u64);
        assert!(colmap::mean_error_px(&model, &scene).unwrap() < 0.6);
    }
}

#[test]
fn two_fixed_lenses_are_placed_as_one_camera() {
    // Not quite the lens that the session starts from.
    let lens = vec![440., 440., 800., 800., 0.066, 0.0019, -0.0038, -0.0006];
    place_two_lenses([lens.clone(), lens], None);
}

#[test]
fn the_centre_of_each_lens_is_found() {
    // A lens seldom sits over the very middle of its sensor; the session starts from there.
    let lens = |cx: f64, cy: f64| vec![438., 438., cx, cy, 0.062, 0.0019, -0.0038, -0.0006];
    place_two_lenses([lens(809., 792.), lens(794., 806.5)], None);
}

#[test]
fn lenses_with_a_known_model_stay_close_to_it() {
    // About those of an Insta360 X5: unlike a DJI Osmo 360, and a little beside the middle.
    let lens = |focal: f64, cx: f64, cy: f64, k1: f64| vec![focal, focal, cx, cy, k1, 0.0243, -0.0091, 0.0005];
    let model = |cx: f64, cy: f64| LensModel { focal: 0.268, cx, cy, k: [0.0182, 0.0243, -0.0091, 0.0005] };
    place_two_lenses([lens(429.6, 800., 804.6, 0.0190), lens(430.1, 804.2, 801.4, 0.0175)], Some([model(0.5, 0.5029), model(0.5026, 0.5009)]));
}

/// Walks with two lenses that see like `lenses` (COLMAP OPENCV_FISHEYE), and has them placed.
fn place_two_lenses(lenses: [Vec<f64>; 2], lens_models: Option<[LensModel; 2]>) {
    const SIZE: u32 = 1600;
    let (poses, points) = walk(1600);
    let lenses = lenses.map(|params| Sensor {
        id: 1,
        model: "OPENCV_FISHEYE".into(),
        width: SIZE,
        height: SIZE,
        params,
        body_from_sensor_qwxyz: [1., 0., 0., 0.],
        body_from_sensor_xyz: [0.; 3], known: None,
    });
    // Not quite back to back.
    let back_from_front = UnitQuaternion::from_euler_angles(0.02, std::f64::consts::PI - 0.03, -0.01);
    let baseline = Vector3::new(0.002, -0.004, -0.03);
    let back = |front: &Pose| {
        let rotation = back_from_front * front.rotation;
        Pose { rotation, translation: -(rotation * (front.center() + front.rotation.inverse() * baseline)) }
    };
    let truth: Vec<Pose> = poses.iter().cloned().chain(poses.iter().map(back)).collect();

    let mut noise = Noise(11);
    let photos: Vec<Vec<(usize, [f32; 2])>> = truth
        .iter()
        .enumerate()
        .map(|(i, pose)| {
            let lens = &lenses[i / CAMERAS];
            let seen = points.iter().enumerate().filter_map(|(id, p)| {
                let ray = pose.transform(*p);
                // The lens sees 92 degrees to every side.
                (ray.angle(&Vector3::z()) < 92_f64.to_radians()).then(|| {
                    let [u, v] = lens.project(ray).unwrap();
                    (id, [(u + 0.2 * noise.next()) as f32, (v + 0.2 * noise.next()) as f32])
                })
            });
            seen.collect()
        })
        .collect();
    // The second half of the points is left to completion.
    let early = |photo: usize| photos[photo].iter().take_while(|(id, _)| *id < 800).count();

    let mut session = Session::new(Options { capture: Capture::DualFisheye, lens_models, ..Options::default() }).unwrap();
    for (i, photo) in photos.iter().enumerate() {
        let name = format!("{}_{:06}.jpg", ["front", "back"][i / CAMERAS], i % CAMERAS + 1);
        let keypoints: Vec<f32> = photo.iter().flat_map(|(_, p)| *p).collect();
        let descriptors: Vec<f32> = photo.iter().flat_map(|(id, _)| descriptor(*id)).collect();
        let n = early(i);
        let image = ImageInput {
            name: &name,
            width: SIZE,
            height: SIZE,
            focal_px: None,
            keypoints: &keypoints[..2 * n],
            scores: &vec![0.9; n],
            descriptors: &descriptors[..128 * n],
            rgb: &vec![90; 3 * n],
        };
        if i == 1 {
            let error = |image: ImageInput, session: &mut Session| session.add_image(&image).unwrap_err().to_string();
            assert!(error(ImageInput { height: 1200, ..image }, &mut session).contains("square"));
            assert!(error(ImageInput { width: 1920, height: 1920, ..image }, &mut session).contains("one size"));
            assert!(error(ImageInput { name: "left_000002.jpg", ..image }, &mut session).contains("front_000001.jpg"));
        }
        session.add_image(&image).unwrap();
        session.add_dense_keypoints(i, &keypoints, &vec![90; 3 * photo.len()]).unwrap();
    }

    let common = |a: usize, b: usize, early_only: bool| -> Vec<u32> {
        let mut pairs = vec![];
        for (i, (id, _)) in photos[a].iter().enumerate() {
            if let Ok(j) = photos[b].binary_search_by_key(id, |(id, _)| *id)
                && (!early_only || *id < 800)
            {
                pairs.extend([i as u32, j as u32]);
            }
        }
        pairs
    };
    let feed = |session: &mut Session, pairs: &[[usize; 2]]| {
        for &[a, b] in pairs {
            let matches = common(a, b, true);
            session.add_matches(a, b, &matches, &vec![0.5; matches.len() / 2]).unwrap();
        }
    };
    let maps = std::rc::Rc::new(std::cell::RefCell::new(vec![]));
    let sink = maps.clone();
    session.on_map(move |map| sink.borrow_mut().push(map.photos));
    let pairs = session.plan_pairs().unwrap();
    feed(&mut session, &pairs);
    session.reconstruct(|_| true).unwrap();
    let pairs = session.plan_fine_pairs().unwrap();
    feed(&mut session, &pairs);
    session.refine(|_| true).unwrap();
    assert!(maps.borrow().iter().all(|photos| photos.len() % 2 == 0), "both lenses of an instant are shown");
    assert_eq!(*maps.borrow().last().unwrap(), (0..2 * CAMERAS as u32).collect::<Vec<_>>());

    let before = session.stats().unwrap().num_points;
    for [a, b] in session.plan_completion().unwrap() {
        let anchors = session.completion_anchors(a, b).unwrap();
        assert!(anchors.iter().all(|v| v.abs() < 1.7), "angles from the axis");
        assert!(session.completion_geometry(a, b).unwrap()[3] > 0.1);
        let matches = common(a, b, false);
        session.add_completion_matches(a, b, &matches, &vec![0.1; matches.len() / 2], false).unwrap();
    }
    session.complete().unwrap();

    let stats = session.stats().unwrap();
    assert_eq!((stats.registered_images, stats.pass, stats.quality_passed), (2 * CAMERAS, "fine", true), "{:?}", stats.warnings);
    assert!(stats.num_points > before + 400, "{before} points, then {}", stats.num_points);
    assert!(stats.mean_reproj_error_px < 0.3, "{}", stats.mean_reproj_error_px);
    for (sensor, lens) in stats.sensors.iter().zip(&lenses) {
        let off = |i: usize| (sensor.params[i] - lens.params[i]).abs();
        assert!(off(0) < 1.5 && off(2) < 1.5 && off(3) < 1.5 && off(4) < 4e-3, "{:?}, not {:?}", sensor.params, lens.params);
    }

    let found: Vec<Pose> = session.model().unwrap().0.poses.values().cloned().collect();
    assert_same_walk(&found[..CAMERAS], &truth[..CAMERAS], 0.01, 2e-3);
    let held: Vec<_> = (0..CAMERAS).map(|i| found[CAMERAS + i].rotation * found[i].rotation.inverse()).collect();
    assert!(held.iter().all(|turn| turn.angle_to(&held[0]) < 1e-9 && turn.angle_to(&back_from_front) < 2e-3), "the lenses move as one");

    let files = session.export(Lens::Original).unwrap();
    // After the number of cameras and the camera's own: the model, 5 for OPENCV_FISHEYE.
    assert_eq!(files.cameras[12..16], 5i32.to_le_bytes());
    assert_eq!(session.cameras(Lens::Undistorted).unwrap().len(), 2 * CAMERAS);
}

#[test]
fn lens_frames_without_a_partner_are_refused() {
    let mut session = Session::new(Options { capture: Capture::DualFisheye, ..Options::default() }).unwrap();
    let image = |name| ImageInput { name, width: 100, height: 100, focal_px: None, keypoints: &[], scores: &[], descriptors: &[], rgb: &[] };
    for name in ["front_000001.jpg", "front_000002.jpg", "front_000003.jpg", "back_000001.jpg", "back_000002.jpg"] {
        session.add_image(&image(name)).unwrap();
    }
    assert!(session.add_image(&image("front_000004.jpg")).unwrap_err().to_string().contains("before the back lens"));
    assert!(session.plan_pairs().unwrap_err().to_string().contains("back frame of the same number"));
}
