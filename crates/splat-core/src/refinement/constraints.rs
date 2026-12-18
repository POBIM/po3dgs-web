// SPDX-License-Identifier: Apache-2.0
// Modified by POSplats; see NOTICE.
use crate::rendering::{Splats, bounding_box::BoundingBox};
use burn::tensor::Tensor;
pub(super) const MIN_OPACITY: f32 = 1.0 / 255.0;
pub(super) const MIN_SCALE_FREEZE_FRAC: f32 = 0.9;
pub(super) const BOUND_PERCENTILE: f32 = 0.8;
pub(super) fn inv_sigmoid(x: Tensor<1>) -> Tensor<1> {
    // Clamp strictly inside (0, 1) in f32: `1.0f32 - 1e-12` rounds to `1.0f32`,
    // making `(x / (1 - x)).log()` produce `+inf` on high-opacity splats.
    let x = x.clamp(1e-6, 1.0 - 1e-6);
    (x.clone() / (1.0f32 - x)).log()
}
pub(super) async fn get_splat_bounds(s: Splats, p: f32) -> BoundingBox {
    crate::model::initialize::bounds_from_pos(
        p,
        &s.means()
            .into_data_async()
            .await
            .expect("means")
            .try_into_vec::<f32>()
            .expect("f32"),
    )
}
/// Filter is a sampling footprint, not a learned scale. Only perspective views
/// whose expanded image contains the point contribute camera-space depth.
/// Invisible points retain the legacy radial fallback; no scene-unit near plane.
pub(super) fn compute_min_scale(
    means: &Tensor<2>,
    cams: &[(crate::dataset::camera::Camera, glam::UVec2)],
    factor: f32,
    depth_filter: bool,
) -> Option<Tensor<1>> {
    super::min_scale::floor(means, cams, factor, depth_filter)
}

/// The tensor-op form [`compute_min_scale`] replaced; tests check the kernel
/// against it.
#[cfg(test)]
fn compute_min_scale_reference(
    means: &Tensor<2>,
    cams: &[(crate::dataset::camera::Camera, glam::UVec2)],
    factor: f32,
    depth_filter: bool,
) -> Option<Tensor<1>> {
    let mut radial: Option<Tensor<1>> = None;
    let mut depth: Option<Tensor<1>> = None;
    for (camera, size) in cams {
        let c = camera.position;
        let f = camera.focal(*size);
        let d = means.clone()
            - Tensor::<1>::from_floats([c.x, c.y, c.z], &means.device()).reshape([1, 3]);
        let r = d.clone().mul(d.clone()).sum_dim(1).sqrt().squeeze_dim(1) / f.x.max(1e-6);
        radial = Some(match radial {
            Some(v) => v.min_pair(r),
            None => r,
        });
        if !depth_filter {
            continue;
        }
        if camera.camera_model != crate::rendering::kernels::camera_model::CameraModel::Pinhole {
            continue;
        }
        // d is a row vector: multiplying by the camera-to-world rotation
        // gives world-to-camera coordinates (the transpose of the column form).
        let rot = glam::Mat3::from_quat(camera.rotation);
        let columns = rot.to_cols_array();
        let rows = [
            [columns[0], columns[3], columns[6]],
            [columns[1], columns[4], columns[7]],
            [columns[2], columns[5], columns[8]],
        ];
        let local = d.matmul(Tensor::from_floats(rows, &means.device()));
        let n = means.dims()[0];
        let x = local.clone().slice([0..n, 0..1]).squeeze_dim(1);
        let y = local.clone().slice([0..n, 1..2]).squeeze_dim(1);
        let z = local.slice([0..n, 2..3]).squeeze_dim(1);
        let center = camera.center(*size);
        let u = x / z.clone().clamp_min(1e-12) * f.x + center.x;
        let v = y / z.clone().clamp_min(1e-12) * f.y + center.y;
        let visible = z
            .clone()
            .greater_elem(0.)
            .bool_and(u.clone().greater_elem(-0.15 * size.x as f32))
            .bool_and(u.lower_elem(1.15 * size.x as f32))
            .bool_and(v.clone().greater_elem(-0.15 * size.y as f32))
            .bool_and(v.lower_elem(1.15 * size.y as f32));
        let candidate = (z / f.max_element().max(1e-6)).mask_fill(visible.bool_not(), f32::MAX);
        depth = Some(match depth {
            Some(v) => v.min_pair(candidate),
            None => candidate,
        });
    }
    radial.map(|fallback| {
        let floor = if let Some(depth) = depth {
            let unseen = depth.clone().equal_elem(f32::MAX);
            depth.mask_where(unseen, fallback)
        } else {
            fallback
        };
        floor * factor.sqrt()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::camera::Camera;
    use burn::tensor::Device;
    #[tokio::test]
    async fn depth_filter_respects_frustum_rotation_and_unseen_fallback() {
        let device: Device = crate::gpu::test_helpers::test_device().await.into();
        let camera = Camera {
            rotation: glam::Quat::IDENTITY,
            fov_x: std::f64::consts::FRAC_PI_2,
            fov_y: std::f64::consts::FRAC_PI_2,
            center_uv: glam::vec2(0.5, 0.5),
            ..Default::default()
        };
        let means = Tensor::from_floats([[1., 0., 2.], [0., 0., -2.], [10., 0., 2.]], &device);
        let cams = [(camera, glam::uvec2(200, 200))];
        let read = |t: Tensor<1>| async {
            t.into_data_async()
                .await
                .unwrap()
                .try_into_vec::<f32>()
                .unwrap()
        };
        let floor = read(compute_min_scale(&means, &cams, 1., true).unwrap()).await;
        for (actual, expected) in floor.iter().zip([0.02, 0.02, 104_f32.sqrt() / 100.]) {
            assert!((actual - expected).abs() < 1e-6, "{floor:?}");
        }
        let legacy = read(compute_min_scale(&means, &cams, 1., false).unwrap()).await;
        assert!((legacy[0] - 5_f32.sqrt() / 100.).abs() < 1e-6);
        let rotated = Camera {
            position: glam::vec3(5., 3., 1.),
            rotation: glam::Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
            ..camera
        };
        let world = rotated
            .local_to_world()
            .transform_point3(glam::vec3(1., 0., 2.));
        let point = Tensor::from_floats([[world.x, world.y, world.z]], &device);
        let floor =
            read(compute_min_scale(&point, &[(rotated, cams[0].1)], 1., true).unwrap()).await;
        assert!((floor[0] - 0.02).abs() < 1e-6, "{floor:?}");
        // A nearby camera looking away must not suppress a valid visible footprint.
        let away = Camera {
            position: glam::vec3(1., 0., 2.1),
            ..camera
        };
        let floor =
            read(compute_min_scale(&means, &[(away, cams[0].1), cams[0]], 1., true).unwrap()).await;
        assert!((floor[0] - 0.02).abs() < 1e-6, "{floor:?}");
        assert!(compute_min_scale(&means, &[], 1., true).is_none());
    }

    #[tokio::test]
    async fn kernel_matches_tensor_reference() {
        use crate::rendering::kernels::camera_model::CameraModel;
        use rand::{RngExt, SeedableRng};
        let device: Device = crate::gpu::test_helpers::test_device().await.into();
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let means: Vec<f32> = (0..3000 * 3).map(|_| rng.random_range(-4.0..4.0)).collect();
        let means = Tensor::<1>::from_floats(means.as_slice(), &device).reshape([3000, 3]);
        let cams: Vec<_> = (0..40)
            .map(|i| {
                let camera = Camera {
                    position: glam::vec3(
                        rng.random_range(-3.0..3.0),
                        rng.random_range(-3.0..3.0),
                        rng.random_range(-3.0..3.0),
                    ),
                    rotation: glam::Quat::from_euler(
                        glam::EulerRot::YXZ,
                        rng.random_range(-3.0..3.0),
                        rng.random_range(-1.0..1.0),
                        rng.random_range(-0.3..0.3),
                    ),
                    fov_x: rng.random_range(0.8..1.6),
                    fov_y: rng.random_range(0.8..1.6),
                    center_uv: glam::vec2(rng.random_range(0.4..0.6), rng.random_range(0.4..0.6)),
                    camera_model: if i % 3 == 0 { CameraModel::KannalaBrandt4(Default::default()) } else { CameraModel::Pinhole },
                    ..Default::default()
                };
                (camera, glam::uvec2(640 + i * 7, 480 + i * 3))
            })
            .collect();
        let read = |t: Tensor<1>| async {
            t.into_data_async().await.unwrap().try_into_vec::<f32>().unwrap()
        };
        for depth_filter in [true, false] {
            let fast = read(compute_min_scale(&means, &cams, 0.3, depth_filter).unwrap()).await;
            let slow = read(compute_min_scale_reference(&means, &cams, 0.3, depth_filter).unwrap()).await;
            for (i, (a, b)) in fast.iter().zip(&slow).enumerate() {
                assert!((a - b).abs() <= 1e-6 + 1e-4 * b.abs(), "depth_filter {depth_filter} [{i}] {a} vs {b}");
            }
        }
    }

    #[tokio::test]
    async fn inv_sigmoid_stays_finite_at_f32_saturation() {
        let device: Device = crate::gpu::test_helpers::test_device().await.into();
        // Raw logits >= 16.64 saturate `sigmoid` to `1.0f32`; `inv_sigmoid` must stay finite.
        let saturated = burn::tensor::activation::sigmoid(
            Tensor::<1>::from_floats([-30.0, -20.0, 0.0, 17.0, 25.0], &device),
        );
        let logits = inv_sigmoid(saturated)
            .into_data_async()
            .await
            .unwrap()
            .try_into_vec::<f32>()
            .unwrap();
        assert!(logits.iter().all(|v| v.is_finite()), "non-finite logits: {logits:?}");
        let extremes = inv_sigmoid(Tensor::<1>::from_floats([0.0, 1e-12, 1.0 - 1e-12, 1.0], &device))
            .into_data_async()
            .await
            .unwrap()
            .try_into_vec::<f32>()
            .unwrap();
        assert!(extremes.iter().all(|v| v.is_finite()), "non-finite extremes: {extremes:?}");
    }
}
