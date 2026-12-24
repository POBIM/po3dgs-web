// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap tests/mapper.rs (f4d9086); see NOTICE.
use nalgebra::{Matrix3, UnitQuaternion, Vector3};
use pomap_core::{
    features::Feature,
    geometry::*,
    mapper,
    matching::{Match, Pair},
    model,
    scene::*,
};
use std::collections::BTreeMap;
fn fixture(
    noise: f64,
) -> (
    Scene,
    BTreeMap<u32, Vec<Feature>>,
    Vec<Pair>,
    BTreeMap<u32, Pose>,
) {
    let sensor = Sensor {
        id: 1,
        model: "EQUIRECTANGULAR".into(),
        width: 512,
        height: 256,
        params: vec![],
        body_from_sensor_qwxyz: [1., 0., 0., 0.], body_from_sensor_xyz: [0.; 3], known: None,
    };
    let mut data = BTreeMap::new();
    let mut truth = BTreeMap::new();
    let mut frames = Vec::new();
    let points: Vec<_> = (0..80)
        .map(|i| {
            let lon = i as f64 * 2.399963229728653;
            let y = 1. - 2. * (i as f64 + 0.5) / 80.;
            Vector3::new(
                lon.sin() * (1. - y * y).sqrt(),
                y,
                lon.cos() * (1. - y * y).sqrt(),
            ) * (4. + (i % 7) as f64 / 3.)
        })
        .collect();
    for id in 1..=6 {
        let i = (id - 1) as f64;
        let r = UnitQuaternion::from_euler_angles(0.02 * i, -0.03 * i, 0.01 * i);
        let center = Vector3::new(0.4 * i, 0.1 * i.sin(), 0.1 * (i.cos() - 1.));
        let p = Pose {
            rotation: r,
            translation: r * -center,
        };
        let f: Vec<_> = points
            .iter()
            .enumerate()
            .map(|(j, x)| {
                let mut b = p.transform(*x).normalize();
                b = (b + Vector3::new((j as f64 + i).sin(), (j as f64 * 2. + i).cos(), 0.) * noise)
                    .normalize();
                let pixel = sensor.project(b).unwrap();
                let mut d = [0.; 128];
                d[j] = 1.;
                Feature {
                    loma: false,
                    sensor: 1,
                    id: j as u32,
                    u: pixel[0],
                    v: pixel[1],
                    scale: 1.,
                    angle: 0.,
                    response: 1.,
                    rgb: [100; 3],
                    descriptor: pomap_core::features::descriptor_from_f32(&d),
                }
            })
            .collect();
        data.insert(id, f);
        truth.insert(id, p);
        frames.push(Frame {
            id,
            order: id - 1,
            views: vec![View {
                sensor_id: 1,
                name: format!("{id}.png"),
                mask: None,
            }],
        });
    }
    let mut pairs = Vec::new();
    for a in 1..6 {
        for b in a + 1..=6 {
            let matches: Vec<_> = (0..80)
                .map(|i| Match {
                    a: i,
                    b: i,
                    distance: 0.,
                })
                .collect();
            let rays: Vec<_> = matches
                .iter()
                .map(|m| {
                    (
                        sensor.bearing(data[&a][m.a].u, data[&a][m.a].v).unwrap(),
                        sensor.bearing(data[&b][m.b].u, data[&b][m.b].v).unwrap(),
                    )
                })
                .collect();
            pairs.push(Pair {
                seed_matches: None,
                a,
                b,
                proposal: "synthetic_measurements".into(),
                matches,
                verification: verify(&rays, 42).unwrap(),
            });
        }
    }
    (
        Scene {
            schema_version: 1,
            kind: "equirectangular".into(),
            image_root: "images".into(),
            mask_root: None,
            sensors: vec![sensor],
            frames,
            ring_layout: None,
            ring_pitch_deg: None,
        },
        data,
        pairs,
        truth,
    )
}
#[test]
fn clean_and_noisy_incremental_mapper() {
    for noise in [0., 0.0001] {
        let (scene, data, pairs, truth) = fixture(noise);
        let (m, r) = mapper::reconstruct(&scene, &data, &pairs, None, |_| Ok(())).unwrap();
        assert_eq!(r.registered, 6, "{r:?}");
        let a: Vec<_> = m.poses.values().map(Pose::center).collect();
        let b: Vec<_> = truth.values().map(Pose::center).collect();
        let s = align(&a, &b).unwrap();
        let q = UnitQuaternion::from_matrix(&s.rotation);
        let diameter = (b.last().unwrap() - b[0]).norm();
        assert!(
            s.rmse / diameter < if noise == 0. { 0.001 } else { 0.005 },
            "rmse {}",
            s.rmse
        );
        for (&id, p) in &m.poses {
            assert!(
                (p.rotation * q.inverse())
                    .angle_to(&truth[&id].rotation)
                    .to_degrees()
                    < if noise == 0. { 0.1 } else { 0.2 }
            );
        }
        let (resumed, _) =
            mapper::reconstruct(&scene, &data, &pairs, Some(m.clone()), |_| Ok(())).unwrap();
        for (&id, p) in &m.poses {
            assert!(
                (resumed.poses[&id].center() - p.center()).norm()
                    < if noise == 0. { 1e-8 } else { 1e-4 }
            );
        }
    }
}
#[test]
fn absolute_with_outliers_and_back_hemisphere() {
    let p = Pose {
        rotation: UnitQuaternion::from_euler_angles(0.2, -0.3, 0.1),
        translation: Vector3::new(0.3, 0.4, -0.1),
    };
    let mut c: Vec<_> = (0..100)
        .map(|i| {
            let a = i as f64 * 2.39996;
            let x = Vector3::new(a.sin() * 4., (i % 13) as f64 / 3. - 2., a.cos() * 4.);
            (p.transform(x).normalize(), x)
        })
        .collect();
    for (i, v) in c.iter_mut().enumerate().take(30) {
        v.0 = Vector3::new((i as f64).cos(), (i as f64).sin(), 0.1).normalize();
    }
    let (found, inliers) = absolute(&c, 42).unwrap().unwrap();
    assert!(found.rotation.angle_to(&p.rotation) < 1e-6);
    assert!((found.translation - p.translation).norm() < 1e-5);
    assert!(inliers.len() >= 70);
}

#[test]
fn tracks_conflicts_and_partial_components() {
    let (scene, data, mut pairs, _) = fixture(0.);
    let mut conflict = pairs[0].clone();
    conflict.matches = vec![Match {
        a: 1,
        b: 0,
        distance: 0.01,
    }];
    conflict.verification.inliers = vec![0];
    pairs.push(conflict);
    let (t, c) = mapper::tracks(&pairs);
    assert!(c > 0);
    for track in t {
        let ids: std::collections::BTreeSet<_> = track.features.iter().map(|f| f.0).collect();
        assert_eq!(ids.len(), track.features.len());
    }
    let filtered: Vec<_> = pairs.into_iter().filter(|p| p.a <= 3 && p.b <= 3).collect();
    let (_, recovered) = mapper::reconstruct(&scene, &data, &filtered, None, |_| Ok(())).unwrap();
    assert_eq!(recovered.registered, 6, "native 2D/3D descriptor recovery");
    let mut disconnected = data.clone();
    for (&id, features) in &mut disconnected {
        if id > 3 {
            for f in features {
                f.descriptor = [half::f16::from_f32(1. / 256f32.sqrt()); 256];
            }
        }
    }
    let (_, r) = mapper::reconstruct(&scene, &disconnected, &filtered, None, |_| Ok(())).unwrap();
    assert_eq!(r.status, "partial");
    assert_eq!(r.registered, 3);
    assert_eq!(r.missing, vec![4, 5, 6]);
    let mut rotation = filtered;
    for pair in &mut rotation {
        pair.verification.label = "rotation_only".into();
    }
    assert!(mapper::reconstruct(&scene, &data, &rotation, None, |_| Ok(())).is_err());
}

#[test]
fn planar_p3p_and_collinear_rejection() {
    let p = Pose {
        rotation: UnitQuaternion::from_euler_angles(0.3, 2.8, -0.2),
        translation: Vector3::new(0.2, -0.4, 0.3),
    };
    let mut c: Vec<_> = (0..60)
        .map(|i| {
            let x = Vector3::new((i % 10) as f64 * 0.4 - 2., (i / 10) as f64 * 0.5 - 1., 4.);
            (p.transform(x).normalize(), x)
        })
        .collect();
    for (i, v) in c.iter_mut().enumerate().take(35) {
        v.0 = Vector3::new((i as f64).sin(), 1., (i as f64).cos()).normalize();
    }
    let (found, good) = absolute(&c, 89).unwrap().unwrap();
    assert!(
        good.len() >= 25
            && found.rotation.angle_to(&p.rotation) < 1e-6
            && (found.translation - p.translation).norm() < 1e-5
    );
    let line: Vec<_> = (0..20)
        .map(|i| {
            let x = Vector3::new(i as f64, 0., 4.);
            (p.transform(x).normalize(), x)
        })
        .collect();
    assert!(absolute(&line, 42).unwrap().is_none());
}

#[test]
fn point_ratio_uses_distinct_point_identities() {
    let (_, data, _, _) = fixture(0.);
    let features = &data[&1];
    let groups = vec![vec![&features[0], &features[0]], vec![&features[1]]];
    let result = pomap_core::matching::exact_points(&features[..2], &groups, 0.8).unwrap();
    assert_eq!(result.len(), 2);
    assert_eq!((result[0].a, result[0].b), (0, 0));
    assert!(
        pomap_core::matching::exact_points(
            &features[..1],
            &[vec![&features[0]], vec![&features[0]]],
            0.8
        )
        .unwrap()
        .is_empty()
    );
}

#[test]
fn fixed_pose_completion_recovers_new_tracks_without_moving_cameras() {
    let (scene, data, mut pairs, poses) = fixture(0.);
    for p in &mut pairs {
        p.verification.label = "rejected".into();
        p.verification.inliers.clear();
    }
    assert!(mapper::tracks(&pairs).0.is_empty());
    let mut model = model::Model {
        poses,
        points: vec![],
        first: 1,
        second: 2,
    };
    let before = serde_json::to_vec(&model.poses).unwrap();
    let result = mapper::complete_points(&mut model, &scene, &data, &pairs).unwrap();
    assert!(model.points.len() >= 60, "{result}");
    assert!(model.points.iter().all(|p| p.id >= (1u64 << 63)), "completion IDs must not alias pending track IDs");
    assert_eq!(before, serde_json::to_vec(&model.poses).unwrap());
    let mut ownership = std::collections::BTreeSet::new();
    for p in &model.points {
        assert!(mapper::triangulate_observations(&model.poses, &p.observations).is_some());
        for o in &p.observations {
            assert!(ownership.insert((o.body, o.sensor, o.feature)));
        }
    }
    let count = model.points.len();
    mapper::complete_points(&mut model, &scene, &data, &pairs).unwrap();
    assert_eq!(model.points.len(), count);
}

#[test]
fn seed_tracks_win_conflicts_and_guided_requires_cycle() {
    use pomap_core::matching::{Match, Pair};
    let m = |a, b, distance| Match { a, b, distance };
    let pair = |a, b, seeds: Vec<Match>, matches: Vec<Match>| Pair {
        a,
        b,
        proposal: "fixture".into(),
        seed_matches: Some(seeds),
        verification: Verification {
            label: "valid_translation".into(),
            reason: "fixture".into(),
            pose: None,
            inliers: (0..matches.len()).collect(),
            trials: 1,
            median_parallax_degrees: 2.,
        },
        matches,
    };
    // Seed identity (body1, feature0) must survive a lower-distance conflicting expansion.
    let pairs = vec![
        pair(1, 2, vec![m(0, 0, 0.4)], vec![m(1, 0, 0.01)]),
        pair(1, 3, vec![m(0, 0, 0.4)], vec![m(0, 0, 0.4)]),
        pair(2, 3, vec![], vec![m(0, 0, 0.01)]),
        // No third-image witness: this is only a candidate, never a new track.
        pair(3, 4, vec![], vec![m(3, 3, 0.01)]),
    ];
    let (tracks, _) = pomap_core::mapper::tracks(&pairs);
    assert_eq!(tracks.len(), 1);
    assert_eq!(tracks[0].features, vec![(1, 0), (2, 0), (3, 0)]);
    // A third-image cycle anchored by a seed edge admits consistent new observations.
    let pairs = vec![
        pair(1, 2, vec![m(0, 0, 0.4)], vec![m(0, 0, 0.4)]),
        pair(1, 3, vec![], vec![m(0, 0, 0.1)]),
        pair(2, 3, vec![], vec![m(0, 0, 0.1)]),
    ];
    let (tracks, _) = pomap_core::mapper::tracks(&pairs);
    assert_eq!(tracks.len(), 1);
    assert_eq!(tracks[0].features.len(), 3);
    assert_eq!(tracks[0].seed_features.len(), 2);
    let pairs = vec![
        pair(1, 2, vec![m(0, 0, 0.4)], vec![m(0, 0, 0.4)]),
        pair(3, 4, vec![m(0, 0, 0.4)], vec![m(0, 0, 0.4)]),
        pair(1, 3, vec![], vec![m(0, 0, 0.01)]),
        pair(2, 3, vec![], vec![m(0, 0, 0.01)]),
    ];
    let (tracks, _) = pomap_core::mapper::tracks(&pairs);
    assert_eq!(tracks.len(), 2); // Guided links must not join independently seeded components.
    assert!(tracks.iter().all(|t| t.features.len() == 2));
}

#[test]
fn completion_requires_third_body_for_new_points() {
    let (scene, data, pairs, poses) = fixture(0.);
    let mut model = model::Model {
        poses,
        points: Vec::new(),
        first: 1,
        second: 2,
    };
    let two: Vec<_> = pairs
        .iter()
        .filter(|p| p.a == 1 && p.b == 2)
        .cloned()
        .collect();
    assert!(!two.is_empty());
    let report = mapper::complete_points(&mut model, &scene, &data, &two).unwrap();
    assert!(report["created"].as_u64().unwrap() > 0);
    assert!(
        model.points.is_empty(),
        "two-view candidates must not become training seeds"
    );
    mapper::complete_points(&mut model, &scene, &data, &pairs).unwrap();
    assert!(model.points.len() >= 60);
    assert!(model.points.iter().all(|p| {
        p.observations
            .iter()
            .map(|o| o.body)
            .collect::<std::collections::BTreeSet<_>>()
            .len()
            >= 3
    }));
}

#[test]
fn completion_recovers_third_feature_without_a_selected_pair() {
    let (scene, mut data, pairs, mut poses) = fixture(0.);
    poses.retain(|id, _| *id <= 3);
    let third = data[&3].clone();
    for f in third {
        let mut distractor = f.clone();
        distractor.id += 1000;
        distractor.u = (distractor.u + 0.6) % 512.;
        distractor.descriptor[127] = half::f16::from_f32(0.3);
        data.get_mut(&3).unwrap().push(distractor);
    }
    let two: Vec<_> = pairs
        .iter()
        .filter(|p| p.a == 1 && p.b == 2)
        .cloned()
        .collect();
    let mut model = model::Model {
        poses,
        points: vec![],
        first: 1,
        second: 2,
    };
    let report = mapper::complete_points(&mut model, &scene, &data, &two).unwrap();
    assert!(model.points.len() >= 60, "{report}");
    assert!(report["confirmed_third_view"].as_u64().unwrap() >= 60);
    let mut ownership = std::collections::BTreeSet::new();
    for point in &model.points {
        assert_eq!(point.observations.len(), 3);
        assert!(
            point
                .observations
                .iter()
                .any(|o| o.body == 3 && o.feature < 1000)
        );
        for o in &point.observations {
            assert!(ownership.insert((o.body, o.sensor, o.feature)));
        }
    }
    // Wrong third-view bearings must not rescue the same two-view candidates.
    for f in data.get_mut(&3).unwrap() {
        f.u = (f.u + 20.) % 512.;
    }
    model.points.clear();
    mapper::complete_points(&mut model, &scene, &data, &two).unwrap();
    assert!(model.points.len() < 5);
}

#[test]
fn completed_track_refinement_recovers_perturbed_pose_and_preserves_gauge() {
    let (scene, data, pairs, _) = fixture(0.);
    let (mut model, _) = mapper::reconstruct(&scene, &data, &pairs, None, |_| Ok(())).unwrap();
    let expected = model.poses[&5].clone();
    let count = model.points.len();
    model.poses.get_mut(&5).unwrap().translation += Vector3::new(0.002, -0.003, 0.001);
    let before = pomap_core::ba::objective(&model);
    let (_, report) = mapper::refine_completed(&mut model).unwrap();
    assert_eq!(report["accepted"], true, "{report}");
    assert!(pomap_core::ba::objective(&model) < before * 0.01);
    assert!((model.poses[&5].center() - expected.center()).norm() < 1e-4);
    assert_eq!(model.points.len(), count);
    assert_eq!(model.poses.len(), 6);
    assert!(model.poses[&model.first].translation.norm() < 1e-9);
    assert!(model.poses[&model.first].rotation.angle() < 1e-9);
    assert!((model.poses[&model.second].translation.norm() - 1.).abs() < 1e-8);
    assert!(
        model
            .points
            .iter()
            .all(|p| mapper::triangulate_observations(&model.poses, &p.observations).is_some())
    );
}



#[test]
fn reference_recovery_uses_only_verified_accepted_observations() {
    let (_,data,mut pairs,poses)=fixture(0.);
    pairs.retain(|p| p.a==1 && p.b==3);
    let points=(0..16).map(|i|model::Point{id:i as u64,xyz:Vector3::z(),rgb:[0;3],observations:(1..=2).map(|body|model::Observation{
        body,sensor:1,feature:data[&body][i].id,ray:Vector3::z(),pixel:[0.,0.],
    }).collect()}).collect();
    let model=model::Model{poses:poses.into_iter().filter(|(b,_)|*b<=2).collect(),points,first:1,second:2};
    pairs[0].matches=(0..20).map(|i|Match{a:i,b:i,distance:0.}).collect();
    pairs[0].verification.inliers=(0..14).collect();
    let groups=mapper::reference_correspondences(3,&model,&pairs,&data);
    assert_eq!(groups,vec![(1,(0..14).map(|i|(i,i)).collect())]);
    pairs[0].verification.inliers=(0..20).collect();
    assert_eq!(mapper::reference_correspondences(3,&model,&pairs,&data)[0].1.len(),16);
    pairs[0].verification.label="insufficient essential support".into();
    assert!(mapper::reference_correspondences(3,&model,&pairs,&data).is_empty());
}

#[test]
fn parallel_candidate_preparation_preserves_registration() {
    let (scene,data,pairs,_)=fixture(0.);
    let run=|threads|rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
        mapper::reconstruct(&scene,&data,&pairs,None, |_|Ok(())).unwrap()
    });
    let (a,ra)=run(1);let (b,rb)=run(4);
    assert_eq!(ra.registered,rb.registered);assert_eq!(ra.missing,rb.missing);
    assert_eq!(a.points.len(),b.points.len());
    for (a,b) in a.points.iter().zip(&b.points) {assert_eq!(a.id,b.id);assert_eq!(a.xyz,b.xyz);}
    for (id,a) in a.poses {let b=&b.poses[&id];assert_eq!(a.rotation,b.rotation);assert_eq!(a.translation,b.translation);}
}

#[test]
fn parallel_p3p_preserves_serial_decisions() {
    let pose = Pose { rotation: UnitQuaternion::from_euler_angles(0.2,-0.3,0.1),
        translation: Vector3::new(0.3,0.4,-0.1) };
    for count in [15, 35, 70] {
        let c: Vec<_> = (0..100).map(|i| {
            let a=i as f64*2.39996;
            let x=Vector3::new(a.sin()*4.,(i%13) as f64/3.-2.,a.cos()*4.);
            let ray=if i<count { pose.transform(x).normalize() }
                else { Vector3::new(a.cos(),a.sin(),0.1).normalize() };
            (ray,x)
        }).collect();
        let run=|threads|rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap()
            .install(||absolute(&c,42).unwrap());
        let a=run(1);let b=run(8);
        assert_eq!(a.is_some(),b.is_some());
        if let (Some((a,ai)),Some((b,bi)))=(a,b) {
            assert_eq!(ai,bi);
            assert_eq!(a.rotation,b.rotation);
            assert_eq!(a.translation,b.translation);
        }
    }
}

#[test]
fn coarse_pose_transfer_rebuilds_feature_identity() {
 let (scene,data,pairs,_)=fixture(0.00001);
 let (mut coarse,_)=mapper::reconstruct(&scene,&data,&pairs,None,|_|Ok(())).unwrap();
 for p in &mut coarse.points {for o in &mut p.observations {o.feature=u32::MAX;}}
 let (fine,report)=mapper::refine_from_poses_calibrated(&mut scene.clone(),&data,&pairs,&coarse,|_,_|Ok(())).unwrap();
 assert_eq!(fine.poses.len(),scene.frames.len());assert!(fine.points.len()>=30);
 assert!(fine.points.iter().flat_map(|p|&p.observations).all(|o|o.feature<80));
 assert_eq!(report.registrations.last().unwrap()["coarse_observations_reused"],0);
}

#[test]
fn coarse_planner_uses_radius_and_rejects_incomplete_structure() {
 let (scene,data,pairs,_)=fixture(0.00001);
 let (mut coarse,_)=mapper::reconstruct(&scene,&data,&pairs,None,|_|Ok(())).unwrap();
 let plan=pomap_core::coarse_to_fine::plan(&scene,&coarse,&pairs,true,0).unwrap();
 assert_eq!(plan.policy,"sphere-radius4-mean-step-v1");
 for (&a,pa) in &coarse.poses {for (&b,pb) in &coarse.poses {if a<b {
     assert_eq!(plan.pairs.contains(&[a,b]),(pa.center()-pb.center()).norm()<=plan.radius);
 }}}
 let mut loop_pairs=pairs.clone();loop_pairs[0].proposal="loma-cross-pass".into();
 let loop_plan=pomap_core::coarse_to_fine::plan(&scene,&coarse,&loop_pairs,true,0).unwrap();
 assert_eq!(loop_plan.pairs,plan.pairs,"old proposal tags cannot change spatial selection");
 let mut frames=scene.frames.clone();frames.sort_by_key(|f|(f.order,f.id));
 assert_eq!(plan.pairs.iter().collect::<std::collections::BTreeSet<_>>().len(),plan.pairs.len());
 coarse.poses.remove(&frames[0].id);
 assert!(pomap_core::coarse_to_fine::plan(&scene,&coarse,&pairs,true,0).is_err());
}

fn assert_models_bit_identical(a: &model::Model, b: &model::Model) {
    assert_eq!((a.first, a.second), (b.first, b.second));
    assert_eq!(a.poses.len(), b.poses.len());
    for (&id, pa) in &a.poses {
        let pb = &b.poses[&id];
        let (qa, qb) = (pa.rotation.quaternion(), pb.rotation.quaternion());
        assert_eq!(
            [qa.w.to_bits(), qa.i.to_bits(), qa.j.to_bits(), qa.k.to_bits()],
            [qb.w.to_bits(), qb.i.to_bits(), qb.j.to_bits(), qb.k.to_bits()],
            "pose rotation mismatch for body {id}"
        );
        assert_eq!(
            [pa.translation.x.to_bits(), pa.translation.y.to_bits(), pa.translation.z.to_bits()],
            [pb.translation.x.to_bits(), pb.translation.y.to_bits(), pb.translation.z.to_bits()],
            "pose translation mismatch for body {id}"
        );
    }
    assert_eq!(a.points.len(), b.points.len());
    for (pa, pb) in a.points.iter().zip(&b.points) {
        assert_eq!(pa.id, pb.id);
        assert_eq!(pa.rgb, pb.rgb, "rgb mismatch for point {}", pa.id);
        assert_eq!(
            [pa.xyz.x.to_bits(), pa.xyz.y.to_bits(), pa.xyz.z.to_bits()],
            [pb.xyz.x.to_bits(), pb.xyz.y.to_bits(), pb.xyz.z.to_bits()],
            "xyz mismatch for point {}",
            pa.id
        );
        assert_eq!(pa.observations.len(), pb.observations.len());
        for (oa, ob) in pa.observations.iter().zip(&pb.observations) {
            assert_eq!((oa.body, oa.sensor, oa.feature), (ob.body, ob.sensor, ob.feature));
            assert_eq!(
                [oa.ray.x.to_bits(), oa.ray.y.to_bits(), oa.ray.z.to_bits()],
                [ob.ray.x.to_bits(), ob.ray.y.to_bits(), ob.ray.z.to_bits()]
            );
            assert_eq!(
                [oa.pixel[0].to_bits(), oa.pixel[1].to_bits()],
                [ob.pixel[0].to_bits(), ob.pixel[1].to_bits()]
            );
        }
    }
}

#[test]
fn compact_map_features_match_full_loma_observations_tracks_and_colors_bit_for_bit() {
    use pomap_core::features::MapFeature;
    let (scene, mut data, pairs, _) = fixture(0.00005);
    // Convert fixture into LoMa with varied RGBs (including high-MAD outliers) and non-contiguous
    // + unsorted feature IDs across bodies to exercise Direct, Sorted, and Map RGB lookup paths.
    for (&body, feats) in &mut data {
        for (idx, f) in feats.iter_mut().enumerate() {
            f.loma = true;
            f.id = match body % 3 {
                0 => idx as u32,                               // contiguous 0..n (Direct)
                1 => (idx as u32) * 5 + 3,                     // non-contiguous sorted (Sorted)
                _ => ((idx as u32) ^ 1) * 7 + 11,              // unsorted (Map)
            };
            // High color contrast on first 5 points to exercise median RGB + MAD pruning.
            f.rgb = if idx < 5 && body == 2 {
                [250, 10, 240]
            } else {
                [(30 + (idx * 3 + body as usize * 7) % 180) as u8, (60 + idx as u8) % 250, 90]
            };
        }
    }
    let compact: BTreeMap<u32, Vec<MapFeature>> = data
        .iter()
        .map(|(&b, fs)| (b, fs.iter().map(MapFeature::from).collect()))
        .collect();

    // 1. Incremental reconstruct
    let (full_m, full_r) = mapper::reconstruct(&scene, &data, &pairs, None, |_| Ok(())).unwrap();
    let (map_m, map_r) = mapper::reconstruct(&scene, &compact, &pairs, None, |_| Ok(())).unwrap();
    assert_eq!((full_r.registered, full_r.points, full_r.tracks), (map_r.registered, map_r.points, map_r.tracks));
    assert_models_bit_identical(&full_m, &map_m);

    // 2. Coarse pose transfer (`refine_from_poses_calibrated`)
    let (full_fine, full_fr) =
        mapper::refine_from_poses_calibrated(&mut scene.clone(), &data, &pairs, &full_m, |_, _| Ok(())).unwrap();
    let (map_fine, map_fr) =
        mapper::refine_from_poses_calibrated(&mut scene.clone(), &compact, &pairs, &map_m, |_, _| Ok(())).unwrap();
    assert_eq!(
        (full_fr.registered, full_fr.points, full_fr.tracks),
        (map_fr.registered, map_fr.points, map_fr.tracks)
    );
    assert_models_bit_identical(&full_fine, &map_fine);

    // 3. Consistency audit
    let full_audit = pomap_core::consistency::audit(&full_fine, &scene, &data, &pairs).unwrap();
    let map_audit = pomap_core::consistency::audit(&map_fine, &scene, &compact, &pairs).unwrap();
    assert_eq!(full_audit.len(), map_audit.len());
    for (a, b) in full_audit.iter().zip(&map_audit) {
        assert_eq!((a.a, a.b, a.inliers), (b.a, b.b, b.inliers));
        assert_eq!(a.fit.to_bits(), b.fit.to_bits());
        assert_eq!(a.rotation_deg.to_bits(), b.rotation_deg.to_bits());
        assert_eq!(a.direction_deg.to_bits(), b.direction_deg.to_bits());
    }

    // 4. Focal reverify
    let mut pairs_full = pairs.clone();
    let mut pairs_map = pairs.clone();
    pomap_core::focal::reverify(&scene, &data, &mut pairs_full, Some(&full_m.poses), |_| true).unwrap();
    pomap_core::focal::reverify(&scene, &compact, &mut pairs_map, Some(&map_m.poses), |_| true).unwrap();
    for (a, b) in pairs_full.iter().zip(&pairs_map) {
        assert_eq!(a.verification.label, b.verification.label);
        assert_eq!(a.verification.inliers, b.verification.inliers);
        assert_eq!(
            a.verification.median_parallax_degrees.to_bits(),
            b.verification.median_parallax_degrees.to_bits()
        );
    }

    // 5. Duplicate (sensor, id) within a body is still rejected for both Feature and MapFeature.
    let mut dup_full = data.clone();
    dup_full.get_mut(&1).unwrap()[1].id = dup_full[&1][0].id;
    assert!(
        mapper::reconstruct(&scene, &dup_full, &pairs, None, |_| Ok(()))
            .unwrap_err()
            .to_string()
            .contains("duplicate descriptor identity")
    );
    let mut dup_map = compact.clone();
    dup_map.get_mut(&1).unwrap()[1].id = dup_map[&1][0].id;
    assert!(
        mapper::reconstruct(&scene, &dup_map, &pairs, None, |_| Ok(()))
            .unwrap_err()
            .to_string()
            .contains("duplicate descriptor identity")
    );
}

#[test]
fn sift_lazy_descriptor_fallback_still_registers_camera_without_pairs() {
    let (scene, data, mut pairs, _) = fixture(0.);
    // Drop every pair touching body 6 so only the SIFT descriptor fallback (`fallback > 0`) can
    // recover body 6 via lazy `descriptor_index` + `matching::exact_points`.
    pairs.retain(|p| p.a != 6 && p.b != 6);
    let (m, r) = mapper::reconstruct(&scene, &data, &pairs, None, |_| Ok(())).unwrap();
    assert_eq!(r.registered, 6, "lazy descriptor fallback must recover body 6: {r:?}");
    assert!(m.poses.contains_key(&6));
    assert!(
        r.registrations
            .iter()
            .any(|ev| ev["body"] == 6 && ev["association_method"] == "point_observation_descriptor"),
        "expected point_observation_descriptor registration for body 6: {:?}",
        r.registrations
    );
}


/// Evaluator-only Sim(3) between solved and reference camera centres.
#[allow(dead_code)]
struct Similarity {
    scale: f64,
    rotation: Matrix3<f64>,
    translation: Vector3<f64>,
    rmse: f64,
}
fn align(source: &[Vector3<f64>], reference: &[Vector3<f64>]) -> anyhow::Result<Similarity> {
    anyhow::ensure!(
        source.len() == reference.len() && source.len() >= 3,
        "need matched centers"
    );
    anyhow::ensure!(
        source
            .iter()
            .chain(reference)
            .all(|v| v.iter().all(|x| x.is_finite())),
        "nonfinite centers"
    );
    let n = source.len() as f64;
    let a = source.iter().sum::<Vector3<f64>>() / n;
    let b = reference.iter().sum::<Vector3<f64>>() / n;
    let mut covariance = Matrix3::zeros();
    let mut variance = 0.;
    for (x, y) in source.iter().zip(reference) {
        covariance += (y - b) * (x - a).transpose() / n;
        variance += (x - a).norm_squared() / n;
    }
    let svd = covariance.svd(true, true);
    anyhow::ensure!(
        variance > 1e-15 && svd.singular_values[1] > svd.singular_values[0] * 1e-10,
        "degenerate alignment trajectory"
    );
    let u = svd.u.unwrap();
    let vt = svd.v_t.unwrap();
    let mut d = Matrix3::identity();
    d[(2, 2)] = (u * vt).determinant().signum();
    let rotation = u * d * vt;
    let scale = (svd.singular_values.component_mul(&d.diagonal())).sum() / variance;
    anyhow::ensure!(
        scale.is_finite() && scale > 0. && rotation.determinant() > 0.,
        "invalid similarity"
    );
    let translation = b - scale * rotation * a;
    let rmse = (source
        .iter()
        .zip(reference)
        .map(|(x, y)| (scale * rotation * x + translation - y).norm_squared())
        .sum::<f64>()
        / n)
        .sqrt();
    Ok(Similarity {
        scale,
        rotation,
        translation,
        rmse,
    })
}
