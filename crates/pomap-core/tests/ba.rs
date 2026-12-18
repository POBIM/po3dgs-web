// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap tests/ba.rs (f4d9086); see NOTICE.
use nalgebra::{DMatrix, DVector, Matrix3, UnitQuaternion, Vector3};
use pomap_core::{ba::*, geometry::Pose, model::*};
#[test]
fn analytic_jacobians() {
    let pose = Pose {
        rotation: UnitQuaternion::from_euler_angles(0.2, -0.3, 0.4),
        translation: Vector3::new(0.3, 0.2, -0.1),
    };
    let point = Vector3::new(-1., 0.3, -4.);
    let bearing = pose.transform(point).normalize();
    let (_, camera, jp) = jacobians(&pose, point, bearing).unwrap();
    let eps = 1e-6;
    for i in 0..9 {
        let mut plus = pose.clone();
        let mut minus = pose.clone();
        let mut xp = point;
        let mut xm = point;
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
        let rp = jacobians(&plus, xp, bearing).unwrap().0;
        let rm = jacobians(&minus, xm, bearing).unwrap().0;
        let numeric = (rp - rm) / (2. * eps);
        let analytic = if i < 6 {
            camera.column(i).into_owned()
        } else {
            DVector::from_column_slice(jp.column(i - 6).as_slice())
        };
        assert!((numeric - &analytic).norm() / analytic.norm().max(1e-12) < 1e-5);
    }
    assert!(jacobians(&Pose::identity(), -bearing, bearing).is_none());
}
#[test]
fn schur_matches_joint_oracle() {
    let j = DMatrix::from_fn(30, 11, |r, c| {
        ((r * 13 + c * 7 + 1) as f64).sin() + if r == c { 2. } else { 0. }
    });
    let joint = j.transpose() * j + DMatrix::identity(11, 11) * 0.2;
    let gradient = DVector::from_fn(11, |i, _| (i as f64).cos());
    let mut reduced = joint.view((0, 0), (5, 5)).into_owned();
    let mut rhs = -gradient.rows(0, 5).into_owned();
    let mut blocks = Vec::new();
    // Independent point blocks; joint oracle zeroes off-diagonal point coupling.
    let mut oracle = joint.clone();
    oracle.view_mut((5, 8), (3, 3)).fill(0.);
    oracle.view_mut((8, 5), (3, 3)).fill(0.);
    for offset in [5, 8] {
        let c = Matrix3::from_fn(|r, k| joint[(offset + r, offset + k)]);
        let b = joint.view((0, offset), (5, 3)).into_owned();
        let g = Vector3::new(gradient[offset], gradient[offset + 1], gradient[offset + 2]);
        let inv = c.try_inverse().unwrap();
        eliminate(&mut reduced, &mut rhs, inv, g, &[(0, b.clone())]);
        blocks.push((inv, b, g));
    }
    let camera = reduced.lu().solve(&rhs).unwrap();
    let expected = oracle.lu().solve(&-gradient).unwrap();
    assert!((&camera - expected.rows(0, 5)).norm() / expected.norm() < 1e-7);
    for (i, (inv, b, g)) in blocks.iter().enumerate() {
        let dx = -inv * (g + b.transpose() * &camera);
        assert!((dx - expected.rows(5 + i * 3, 3)).norm() / expected.norm() < 1e-7);
    }
}
pub fn fixture() -> Model {
    let poses = (0..4)
        .map(|i| {
            (
                i,
                Pose {
                    rotation: UnitQuaternion::from_euler_angles(0., i as f64 * 0.03, 0.),
                    translation: Vector3::new(-(i as f64), 0., 0.),
                },
            )
        })
        .collect::<std::collections::BTreeMap<_, _>>();
    let points = (0..40)
        .map(|i| {
            let xyz = Vector3::new(
                (i % 8) as f64 * 0.3 - 1.,
                (i / 8) as f64 * 0.4 - 0.8,
                4. + (i % 3) as f64,
            );
            let observations = poses
                .iter()
                .map(|(&body, pose)| Observation {
                    body,
                    sensor: 1,
                    feature: i,
                    ray: pose.transform(xyz).normalize(),
                    pixel: [0., 0.],
                })
                .collect();
            Point {
                id: i as u64,
                xyz: xyz + Vector3::new(0.03, -0.02, 0.04),
                rgb: [100; 3],
                observations,
            }
        })
        .collect();
    Model {
        poses,
        points,
        first: 0,
        second: 1,
    }
}
#[test]
fn monotone_gauged_ba() {
    let mut m = fixture();
    let active = m.poses.keys().copied().collect();
    m.poses.get_mut(&2).unwrap().translation += Vector3::new(0.03, 0.01, -0.02);
    let before = objective(&m);
    let history = optimize(&mut m, &active, 30).unwrap();
    assert!(!history.is_empty());
    assert!(
        objective(&m) < before * 1e-5,
        "{} to {}",
        before,
        objective(&m)
    );
    assert!((m.poses[&1].translation.norm() - 1.).abs() < 1e-12);
    assert!(m.poses[&0].translation.norm() < 1e-12);
    for h in history {
        if h.accepted {
            assert!(h.trial < h.before);
        }
    }
}

#[test]
fn singular_geometry_is_bounded_and_bad_tracks_rejected() {
    let mut m = fixture();
    for p in &mut m.points {
        p.xyz = Vector3::new(10., 0., 0.);
        for o in &mut p.observations {
            o.ray = m.poses[&o.body].transform(p.xyz).normalize();
        }
    }
    let active = m.poses.keys().copied().collect();
    let history = optimize(&mut m, &active, 4).unwrap();
    assert!(history.len() <= 4 && objective(&m).is_finite());
    assert!((m.poses[&1].translation.norm() - 1.).abs() < 1e-12);
    let duplicate = m.points[0].observations[0].clone();
    m.points[0].observations.push(duplicate);
    assert!(optimize(&mut m, &active, 4).is_err());
}

#[test]
fn ba_is_identical_with_one_or_four_workers() {
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let mut m = fixture();
                m.poses.get_mut(&2).unwrap().translation += Vector3::new(0.03, 0.01, -0.02);
                let active = m.poses.keys().copied().collect();
                let history = optimize(&mut m, &active, 10).unwrap();
                (m, serde_json::to_value(history).unwrap())
            })
    };
    let (serial, history) = run(1);
    let (parallel, other) = run(4);
    assert_eq!(history, other);
    for (a, b) in serial.points.iter().zip(&parallel.points) {
        assert_eq!(a.xyz, b.xyz);
    }
    for (id, a) in serial.poses {
        let b = &parallel.poses[&id];
        assert_eq!(a.rotation, b.rotation);
        assert_eq!(a.translation, b.translation);
    }
}

/// Serial Schur elimination of one point block: the oracle for the solver tests.
fn eliminate(
    a: &mut nalgebra::DMatrix<f64>,
    rhs: &mut nalgebra::DVector<f64>,
    inverse: nalgebra::Matrix3<f64>,
    gradient: nalgebra::Vector3<f64>,
    cross: &[(usize, nalgebra::DMatrix<f64>)],
) {
    for (offset, b) in cross {
        let correction = b * inverse * gradient;
        for i in 0..b.nrows() {
            rhs[offset + i] += correction[i];
        }
        for (other, c) in cross {
            let block = b * inverse * c.transpose();
            for i in 0..b.nrows() {
                for j in 0..c.nrows() {
                    a[(offset + i, other + j)] -= block[(i, j)];
                }
            }
        }
    }
}
