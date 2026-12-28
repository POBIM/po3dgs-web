// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap tests/pinhole_calibration.rs (f4d9086); see NOTICE.
use nalgebra::{UnitQuaternion, Vector3};
use pomap_core::{
    ba::pinhole,
    geometry::Pose,
    model::{Model, Observation, Point},
    scene::{Frame, Scene, Sensor, View},
};
use std::collections::BTreeMap;

fn fixture() -> (Model, Scene) {
    let sensor = Sensor {
        id: 1,
        model: "PINHOLE".into(),
        width: 1920,
        height: 1080,
        params: vec![1000., 1000., 960., 540.],
        body_from_sensor_qwxyz: [1., 0., 0., 0.], body_from_sensor_xyz: [0.; 3], known: None,
    };
    let poses: BTreeMap<_, _> = (0..6)
        .map(|id| {
            (
                id + 1,
                Pose {
                    rotation: UnitQuaternion::from_euler_angles(
                        id as f64 * 0.03,
                        id as f64 * 0.12,
                        0.,
                    ),
                    translation: if id == 1 {
                        Vector3::new(-1., 0., 0.)
                    } else {
                        Vector3::new(-(id as f64) * 0.6, (id % 2) as f64 * 0.2, id as f64 * 0.05)
                    },
                },
            )
        })
        .collect();
    let points = (0..100)
        .map(|id| {
            let xyz = Vector3::new(
                (id % 10) as f64 * 0.3 - 1.2,
                (id / 10) as f64 * 0.15 - 0.7,
                4. + (id % 7) as f64 * 0.35,
            );
            let observations = poses
                .iter()
                .map(|(&body, pose)| {
                    let pixel = sensor.project(pose.transform(xyz)).unwrap();
                    Observation {
                        body,
                        sensor: 1,
                        feature: id,
                        ray: sensor.bearing(pixel[0], pixel[1]).unwrap(),
                        pixel,
                    }
                })
                .collect();
            Point {
                id: id as u64 + 1,
                xyz,
                rgb: [100; 3],
                observations,
            }
        })
        .collect();
    let scene = Scene {
        schema_version: 1,
        kind: "pinhole".into(),
        image_root: ".".into(),
        mask_root: None,
        sensors: vec![sensor],
        frames: (0..6)
            .map(|id| Frame {
                id: id + 1,
                order: id,
                views: vec![View {
                    sensor_id: 1,
                    name: format!("{id}.png"),
                    mask: None,
                }],
            })
            .collect(),
        ring_layout: None,
        ring_pitch_deg: None,
    };
    (
        Model {
            poses,
            points,
            first: 1,
            second: 2,
        },
        scene,
    )
}

#[test]
fn joint_focal_recovery_and_pixel_jacobian() {
    let (mut model, mut scene) = fixture();
    let s = &scene.sensors[0];
    let pose = &model.poses[&4];
    let p = &model.points[20];
    let pixel = p.observations[3].pixel;
    let (_, jc, jp, jf) = pinhole::jacobians_pixel(pose, p.xyz, s, pixel).unwrap();
    let eps: f64 = 1e-6;
    for i in 0..9 {
        let mut plus = pose.clone();
        let mut minus = pose.clone();
        let mut xp = p.xyz;
        let mut xm = p.xyz;
        if i < 3 {
            let mut delta = Vector3::zeros();
            delta[i] = eps;
            plus.rotation = UnitQuaternion::from_scaled_axis(delta) * pose.rotation;
            minus.rotation = UnitQuaternion::from_scaled_axis(-delta) * pose.rotation;
        } else if i < 6 {
            plus.translation[i - 3] += eps;
            minus.translation[i - 3] -= eps;
        } else {
            xp[i - 6] += eps;
            xm[i - 6] -= eps;
        }
        let numeric = (pinhole::jacobians_pixel(&plus, xp, s, pixel).unwrap().0
            - pinhole::jacobians_pixel(&minus, xm, s, pixel).unwrap().0)
            / (2. * eps);
        let analytic = if i < 6 {
            nalgebra::Vector2::new(jc[(0, i)], jc[(1, i)])
        } else {
            jp.column(i - 6).into_owned()
        };
        assert!((numeric - analytic).norm() / analytic.norm().max(1.) < 1e-6);
    }
    let mut plus = s.clone();
    let mut minus = s.clone();
    for i in 0..2 {
        plus.params[i] *= eps.exp();
        minus.params[i] *= (-eps).exp();
    }
    let numeric = (pinhole::jacobians_pixel(pose, p.xyz, &plus, pixel)
        .unwrap()
        .0
        - pinhole::jacobians_pixel(pose, p.xyz, &minus, pixel)
            .unwrap()
            .0)
        / (2. * eps);
    assert!((numeric - jf.column(0)).norm() < 1e-6);
    scene.sensors[0].params[0] = 1400.;
    scene.sensors[0].params[1] = 1400.;
    for p in &mut model.points {
        for o in &mut p.observations {
            o.ray = scene.sensors[0].bearing(o.pixel[0], o.pixel[1]).unwrap();
        }
    }
    let before = pinhole::objective(&model, &scene);
    let history = pinhole::optimize(&mut model, &mut scene, 100).unwrap();
    assert!(history.iter().any(|h| h.accepted));
    assert!(pinhole::objective(&model, &scene) < before * 1e-6);
    assert!(
        (scene.sensors[0].params[0] - 1000.).abs() < 1.,
        "{:?}",
        scene.sensors[0].params
    );
    assert_eq!(model.poses[&1].translation, Vector3::zeros());
    assert!((model.poses[&2].translation.norm() - 1.).abs() < 1e-12);
    assert_eq!(pinhole::quality(&model, &scene)["passed"], true);
    for p in &model.points {
        for o in &p.observations {
            assert!(
                (o.ray - scene.sensors[0].bearing(o.pixel[0], o.pixel[1]).unwrap()).norm() < 1e-12
            );
        }
    }
}

#[test]
fn calibration_filters_observations_without_dropping_supported_cameras() {
    let (mut model, mut scene) = fixture();
    // One inconsistent measurement; preserve the other five observations of its point.
    model.points[20].observations[3].pixel[0] += 40.;
    let o = &mut model.points[20].observations[3];
    o.ray = scene.sensors[0].bearing(o.pixel[0], o.pixel[1]).unwrap();
    let report = pinhole::refine(&mut model, &mut scene).unwrap();
    assert_eq!(report["filter_accepted"], true);
    assert_eq!(model.poses.len(), 6);
    assert_eq!(model.points.len(), 100);
    assert_eq!(model.points[20].observations.len(), 5);
    assert_eq!(report["after"]["passed"], true);
}

#[test]
fn simple_radial_recovers_focal_and_distortion() {
    let (mut model, mut scene) = fixture();
    scene.sensors[0].model = "SIMPLE_RADIAL".into();
    scene.sensors[0].params = vec![1000., 960., 540., -0.05];
    let truth = scene.sensors[0].clone();
    for p in &mut model.points {
        for o in &mut p.observations {
            o.pixel = truth
                .project(model.poses[&o.body].transform(p.xyz))
                .unwrap();
            o.ray = truth.bearing(o.pixel[0], o.pixel[1]).unwrap();
        }
    }
    let p = &model.points[30];
    let o = &p.observations[3];
    let pose = &model.poses[&o.body];
    let (_, _, _, j) = pinhole::jacobians_pixel(pose, p.xyz, &truth, o.pixel).unwrap();
    let mut plus = truth.clone();
    let mut minus = truth.clone();
    plus.params[3] += 1e-6;
    minus.params[3] -= 1e-6;
    let numeric = (pinhole::jacobians_pixel(pose, p.xyz, &plus, o.pixel)
        .unwrap()
        .0
        - pinhole::jacobians_pixel(pose, p.xyz, &minus, o.pixel)
            .unwrap()
            .0)
        / 2e-6;
    assert!((numeric - j.column(1)).norm() < 1e-6);
    scene.sensors[0].params[0] = 1400.;
    scene.sensors[0].params[3] = 0.;
    let history = pinhole::optimize(&mut model, &mut scene, 120).unwrap();
    assert!(history.iter().any(|h| h.accepted));
    assert!((scene.sensors[0].params[0] - 1000.).abs() < 1.);
    assert!((scene.sensors[0].params[3] + 0.05).abs() < 0.001);
    assert!(pinhole::quality(&model, &scene)["p95_px"].as_f64().unwrap() < 0.01);
}

#[test]
fn incremental_calibration_preserves_tracks_and_updates_bearings() {
    let (mut m,mut s)=fixture();
    for p in &mut s.sensors {p.params[0]*=1.4;p.params[1]*=1.4;}
    let count:usize=m.points.iter().map(|p|p.observations.len()).sum();
    let before=pinhole::quality(&m,&s)["median_px"].as_f64().unwrap();
    pinhole::incremental(&mut m,&mut s,60).unwrap();
    assert!(pinhole::quality(&m,&s)["median_px"].as_f64().unwrap()<before*0.1);
    assert_eq!(m.points.iter().map(|p|p.observations.len()).sum::<usize>(),count);
    for p in &m.points {for o in &p.observations {
        assert!((o.ray-s.sensor(o.sensor).unwrap().bearing(o.pixel[0],o.pixel[1]).unwrap()).norm()<1e-12);
    }}
    assert!(m.poses[&m.first].rotation.angle()<1e-12);
    assert!((m.poses[&m.second].translation.norm()-1.).abs()<1e-12);
}

#[test]
fn local_pixel_ba_preserves_boundary_intrinsics_and_unrelated_points() {
    use std::collections::BTreeSet;
    let (mut model, scene) = fixture();
    let mut unrelated = model.points[0].clone();
    unrelated.id = 10001;
    unrelated.observations.retain(|o| o.body <= 3);
    let untouched = unrelated.xyz;
    model.points.push(unrelated);
    model.poses.get_mut(&5).unwrap().translation += Vector3::new(0.08, -0.03, 0.02);
    let fixed: Vec<_> = (1..=3).map(|id| (id, model.poses[&id].clone())).collect();
    let before = pinhole::objective(&model, &scene);
    let observations: usize = model.points.iter().map(|p| p.observations.len()).sum();
    let sensors = serde_json::to_vec(&scene.sensors).unwrap();
    let history = pinhole::local(&mut model, &scene, &BTreeSet::from([4,5,6]), 20).unwrap();
    assert!(history.iter().any(|h| h.accepted));
    assert!(pinhole::objective(&model, &scene) < before * 0.01);
    assert_eq!(model.points.last().unwrap().xyz, untouched);
    assert_eq!(observations, model.points.iter().map(|p| p.observations.len()).sum::<usize>());
    assert_eq!(sensors, serde_json::to_vec(&scene.sensors).unwrap());
    for (id, pose) in fixed {
        assert_eq!(model.poses[&id].translation, pose.translation);
        assert_eq!(model.poses[&id].rotation, pose.rotation);
    }
    for p in &model.points { for o in &p.observations {
        assert!((o.ray - scene.sensor(o.sensor).unwrap().bearing(o.pixel[0],o.pixel[1]).unwrap()).norm() < 1e-12);
    }}
}

/// The geometry gate judges residuals in the pixels features were located in: a source larger
/// than the detector image gets proportionally larger source-pixel limits, never smaller ones.
#[test]
fn geometry_gate_scales_with_the_feature_resolution() {
    let (mut model, scene) = fixture();
    for p in &mut model.points {
        for o in &mut p.observations {
            o.pixel[0] += 3.;
        }
    }
    let source = pinhole::quality(&model, &scene);
    assert_eq!(source["passed"], false, "3 px exceeds the 2 px median in source pixels: {source}");
    // 1920-pixel source, features found at 800 px: 3 source px are 1.25 feature px.
    let measured = pinhole::quality_at(&model, &scene, Some(800));
    assert_eq!(measured["passed"], true, "{measured}");
    assert!((measured["median_px"].as_f64().unwrap() - 1.25).abs() < 0.01);
    assert_eq!(measured["units"], "feature_pixels");
    // A detector larger than the source never tightens the gate.
    assert_eq!(pinhole::quality_at(&model, &scene, Some(4000))["median_px"], source["median_px"]);
}

/// Photos of a room, by a lens that looks through `centre`, with places that are off by up to `noise` pixels.
fn room(photos: u32, centre: [f64; 2], noise: f64) -> (Model, Scene, BTreeMap<u32, Pose>) {
    let mut state = 4242u64;
    let mut random = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 52) as f64 - 1.
    };
    let sensor = Sensor {
        id: 1, model: "SIMPLE_RADIAL".into(), width: 1920, height: 1080, params: vec![1400., centre[0], centre[1], 0.01],
        body_from_sensor_qwxyz: [1., 0., 0., 0.], body_from_sensor_xyz: [0.; 3], known: None,
    };
    let poses: BTreeMap<u32, Pose> = (1..=photos)
        .map(|id| {
            let t = f64::from(id - 1);
            let rotation = UnitQuaternion::from_euler_angles(0.15 * (t * 1.3).sin(), 0.25 * (t * 0.8).sin(), 0.3 * (t * 0.6).cos());
            let centre = Vector3::new(1.6 * (t * 0.7).sin(), 0.5 * (t * 1.1).cos(), 0.3 * t.sin());
            (id, Pose { rotation, translation: -(rotation * centre) })
        })
        .collect();
    let points = (0..600)
        .filter_map(|id| {
            let xyz = Vector3::new(4. * random(), 2. * random(), 6. + 2. * random());
            let observations: Vec<_> = poses
                .iter()
                .filter_map(|(&body, pose)| {
                    let at = sensor.project(pose.transform(xyz)).ok()?;
                    let pixel = [at[0] + noise * random(), at[1] + noise * random()];
                    let inside = (0. ..1920.).contains(&pixel[0]) && (0. ..1080.).contains(&pixel[1]);
                    inside.then(|| Observation { body, sensor: 1, feature: id, ray: sensor.bearing(pixel[0], pixel[1]).unwrap(), pixel })
                })
                .collect();
            (observations.len() >= 3).then_some(Point { id: u64::from(id), xyz, rgb: [90; 3], observations })
        })
        .collect();
    // What is known of the lens beforehand: a focal length about right, and the middle of the photo.
    let believed = Sensor { params: vec![1350., 960., 540., 0.], ..sensor };
    let scene = Scene {
        sensors: vec![believed],
        frames: poses.keys().map(|&id| Frame { id, order: id, views: vec![View { sensor_id: 1, name: format!("{id}.jpg"), mask: None }] }).collect(),
        ..fixture().1
    };
    let mut model = Model { poses: poses.clone(), points, first: 1, second: 2 };
    gauge(&mut model);
    let truth = model.poses.clone();
    (model, scene, truth)
}

/// The first camera stands in the middle of the world and the second one unit from it, as the mapper has them.
fn gauge(model: &mut Model) {
    let first = model.poses[&1].clone();
    let unit = (model.poses[&2].center() - first.center()).norm();
    let place = |p: Vector3<f64>| first.rotation * (p - first.center()) / unit;
    for point in &mut model.points {
        point.xyz = place(point.xyz);
    }
    for pose in model.poses.values_mut() {
        let (rotation, centre) = (pose.rotation * first.rotation.inverse(), place(pose.center()));
        *pose = Pose { rotation, translation: -(rotation * centre) };
    }
}

fn farthest(model: &Model, truth: &BTreeMap<u32, Pose>) -> f64 {
    model.poses.iter().map(|(id, pose)| (pose.center() - truth[id].center()).norm()).fold(0., f64::max)
}

#[test]
fn the_centre_of_the_lens_is_found_when_the_photos_are_clear_about_it() {
    let (mut model, mut scene, truth) = room(14, [977., 526.], 0.5);
    let report = pinhole::refine(&mut model, &mut scene).unwrap();
    assert_eq!(report["centre"]["accepted"], true, "{}", report["centre"]);
    let found = &scene.sensors[0].params;
    assert!((found[0] - 1400.).abs() < 1.5 && (found[1] - 977.).abs() < 1.5 && (found[2] - 526.).abs() < 1.5, "{found:?}");
    assert!(farthest(&model, &truth) < 0.004, "{}", farthest(&model, &truth));
    // The directions of the matches go by the lens as it is now.
    let o = &model.points[5].observations[1];
    assert!(o.ray.angle(&scene.sensors[0].bearing(o.pixel[0], o.pixel[1]).unwrap()) < 1e-12);
}

#[test]
fn the_centre_stays_in_the_middle_without_good_reason() {
    // Right in the middle: noise alone does not move it.
    let (mut model, mut scene, _) = room(14, [960., 540.], 1.);
    let report = pinhole::refine(&mut model, &mut scene).unwrap();
    assert_eq!(report["centre"]["accepted"], false, "{}", report["centre"]);
    assert_eq!(scene.sensors[0].params[1..3], [960., 540.]);
    // Too few photos to tell.
    let (mut model, mut scene, _) = room(7, [977., 526.], 0.5);
    assert_eq!(pinhole::refine(&mut model, &mut scene).unwrap()["centre"]["accepted"], false);
    assert_eq!(scene.sensors[0].params[1..3], [960., 540.]);
}
