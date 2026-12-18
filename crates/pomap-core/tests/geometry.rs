// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap tests/geometry.rs (f4d9086); see NOTICE.
use nalgebra::{UnitQuaternion, Vector3};
use pomap_core::geometry::*;
fn fixture(pinhole: bool, planar: bool, pure: bool) -> (Vec<(Vector3<f64>, Vector3<f64>)>, Pose) {
    let pose = Pose {
        rotation: UnitQuaternion::from_euler_angles(0.03, 0.08, -0.02),
        translation: if pure {
            Vector3::zeros()
        } else {
            Vector3::new(-0.8, 0.1, 0.05)
        },
    };
    let rays = (0..160)
        .map(|i| {
            let angle = i as f64 * 2.399963229728653;
            let y = 1. - 2. * (i as f64 + 0.5) / 160.;
            let p = if planar {
                Vector3::new((i % 13) as f64 / 4. - 1.5, (i / 13) as f64 / 4. - 1.5, 5.)
            } else if pinhole {
                Vector3::new(angle.sin() * 2., y * 2., 4. + (i % 9) as f64 / 3.)
            } else {
                Vector3::new(
                    angle.sin() * (1. - y * y).sqrt(),
                    y,
                    angle.cos() * (1. - y * y).sqrt(),
                ) * (4. + (i % 9) as f64 / 3.)
            };
            (p.normalize(), pose.transform(p).normalize())
        })
        .collect();
    (rays, pose)
}
#[test]
fn robust_spherical_and_pinhole() {
    for pinhole in [false, true] {
        let (mut rays, truth) = fixture(pinhole, false, false);
        let original = rays.clone();
        for i in 0..48 {
            rays[i].1 = original[(i + 63) % 160].1;
        }
        let result = verify(&rays, 42).unwrap();
        assert_eq!(result.label, "valid_translation", "{result:?}");
        let p = result.pose.unwrap();
        assert!(p.rotation.angle_to(&truth.rotation).to_degrees() < 0.5);
        assert!(
            p.translation
                .normalize()
                .dot(&truth.translation.normalize())
                .clamp(-1., 1.)
                .acos()
                .to_degrees()
                < 3.
        );
        let true_inliers = result.inliers.iter().filter(|&&i| i >= 48).count();
        assert!(true_inliers as f64 / result.inliers.len() as f64 >= 0.99);
    }
}
#[test]
fn degenerate_cases() {
    for (planar, pure) in [(true, false), (false, true)] {
        let (rays, _) = fixture(false, planar, pure);
        let result = verify(&rays, 42).unwrap();
        assert_ne!(result.label, "valid_translation", "{result:?}");
    }
    let (rays, mut pose) = fixture(false, false, false);
    pose.translation *= 0.0001;
    let a = rays[0].0;
    assert!(triangulate(a, a, &Pose::identity(), 0.01).is_none());
    assert!(triangulate(a, -a, &pose, 0.01).is_none());
}

#[test]
fn five_point_recovers_spherical_essential_roots() {
    for pinhole in [false, true] {
        let (rays, truth) = fixture(pinhole, false, false);
        for seed in 0..12 {
            let sample: Vec<_> = (0..5)
                .map(|j| rays[(seed * 7 + j * 29) % rays.len()])
                .collect();
            let roots = pomap_core::five_point::solve(&sample);
            let t = truth.translation;
            let cross = nalgebra::Matrix3::new(0., -t.z, t.y, t.z, 0., -t.x, -t.y, t.x, 0.);
            let e = (cross * truth.rotation.to_rotation_matrix().matrix()).normalize();
            assert!(
                roots
                    .iter()
                    .any(|r| (r - e).norm().min((r + e).norm()) < 1e-5),
                "case {pinhole} {seed}, roots {}",
                roots.len()
            );
            for r in roots {
                assert!(sample.iter().all(|(a, b)| epipolar(&r, *a, *b) < 1e-5));
            }
        }
    }
    assert!(pomap_core::five_point::solve(&vec![(Vector3::z(), Vector3::z()); 5]).is_empty());
}

#[test]
fn five_point_robust_low_support_and_swap() {
    let (mut rays, truth) = fixture(false, false, false);
    let original = rays.clone();
    for i in 0..120 {
        rays[i].1 = original[(i + 63) % 160].1;
    }
    for swap in [false, true] {
        let data: Vec<_> = rays
            .iter()
            .map(|&(a, b)| if swap { (b, a) } else { (a, b) })
            .collect();
        let result = verify(&data, 42).unwrap();
        assert_eq!(result.label, "valid_translation", "{result:?}");
        assert!(result.inliers.iter().filter(|&&i| i >= 120).count() >= 38);
        assert!(result.inliers.iter().all(|&i| i >= 120));
        let expected = if swap {
            truth.rotation.inverse()
        } else {
            truth.rotation
        };
        assert!(result.pose.unwrap().rotation.angle_to(&expected) < 0.01);
    }
}





