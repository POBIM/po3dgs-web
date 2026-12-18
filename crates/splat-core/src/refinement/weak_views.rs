//! Conservative photometric evidence, not a depth/surface classifier.
use burn::tensor::{Bool, Tensor, s};

pub(crate) const OPACITY: f32 = 0.05;
#[cfg(test)]
const GRAD_EPS: f32 = 1e-10;
#[cfg(test)]
const COS_ANGLE: f32 = 0.9961947; // Five degrees between rays to the splat.

// Column 1 tracks uncapped voting-view count within the v8 [N, 8] checkpoint layout.
#[cfg(test)]
pub(crate) fn observe(
    state: Option<Tensor<2>>,
    means: Tensor<2>,
    camera: glam::Vec3,
    opacity: Tensor<1>,
    visible: Tensor<1>,
    gradient: Tensor<1>,
) -> Tensor<2> {
    let observed = visible.greater_elem(0.)
        .bool_and(gradient.clone().is_finite())
        .bool_and(opacity.clone().is_finite());
    let weak = observed.bool_and(opacity.lower_elem(OPACITY))
        .bool_and(gradient.greater_elem(GRAD_EPS));
    observe_votes(state, means, camera, weak)
}

/// Shared three-view geometry gate. Callers deduplicate image names per window.
#[cfg(test)]
pub(crate) fn observe_votes(
    state: Option<Tensor<2>>, means: Tensor<2>, camera: glam::Vec3,
    vote: Tensor<1, Bool>,
) -> Tensor<2> {
    let n = means.dims()[0];
    let device = means.device();
    let state = state.unwrap_or_else(|| Tensor::zeros([n, 8], &device));
    let count = state.clone().slice(s![.., 0..1]).squeeze_dim(1);
    let total = state.clone().slice(s![.., 1..2]).squeeze_dim(1);
    let first = state.clone().slice(s![.., 2..5]);
    let second = state.slice(s![.., 5..8]);
    let camera = Tensor::<1>::from_floats(camera.to_array().as_slice(), &device)
        .reshape([1, 3]).expand([n, 3]);
    let ray = means.clone() - camera.clone();
    let distance = ray.clone().powi_scalar(2).sum_dim(1).sqrt();
    let direction = ray / distance.clone().clamp_min(1e-6);
    let separated = |previous: Tensor<2>| {
        let ray = means.clone() - previous;
        let distance = ray.clone().powi_scalar(2).sum_dim(1).sqrt();
        let dot = (ray / distance.clone().clamp_min(1e-6) * direction.clone())
            .sum_dim(1).squeeze_dim(1);
        dot.lower_elem(COS_ANGLE).bool_and(distance.squeeze_dim(1).greater_elem(1e-6))
    };
    let valid = distance.squeeze_dim(1).greater_elem(1e-6);
    let voted = vote.bool_and(valid);
    let weak = voted.clone()
        .bool_and(count.clone().lower_elem(3.))
        .bool_and(count.clone().lower_elem(1.).bool_or(separated(first.clone())))
        .bool_and(count.clone().lower_elem(2.).bool_or(separated(second.clone())));
    let first_mask = weak.clone().bool_and(count.clone().equal_elem(0.))
        .unsqueeze_dim::<2>(1).expand([n, 3]);
    let second_mask = weak.clone().bool_and(count.clone().equal_elem(1.))
        .unsqueeze_dim::<2>(1).expand([n, 3]);
    Tensor::cat(vec![
        (count + weak.float()).unsqueeze_dim(1),
        (total + voted.float()).unsqueeze_dim(1),
        first.mask_where(first_mask, camera.clone()),
        second.mask_where(second_mask, camera),
    ], 1)
}

pub(crate) fn prune(state: &Tensor<2>, opacity: Tensor<1>) -> Tensor<1, Bool> {
    state.clone().slice(s![.., 0..1]).squeeze_dim(1).greater_equal_elem(3.)
        .bool_and(opacity.lower_elem(OPACITY))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Device;

    #[tokio::test]
    async fn renderer_gradient_distinguishes_harmful_and_supported_low_opacity() {
        use burn::module::Module;
        use crate::rendering::{Splats, gaussian_splats::SplatRenderMode};
        use crate::rendering::backward::burn_glue::{CompactParamGrads, render_splats};
        let inner: Device = crate::gpu::test_helpers::test_device().await.into();
        let d = inner.clone().autodiff();
        async fn save_image(path: std::path::PathBuf, image: Tensor<3>) {
            let data = image.into_data_async().await.unwrap().try_into_vec::<f32>().unwrap();
            let rgb: Vec<u8> = data.chunks_exact(4).flat_map(|p|
                p[..3].iter().map(|v| (v.clamp(0., 1.) * 255.).round() as u8)).collect();
            image::RgbImage::from_raw(96, 96, rgb).unwrap().save(path).unwrap();
        }
        for compact in [false, true] {
            for supported in [false, true] {
                let create = |weak: f32| Splats::from_raw(
                    vec![-0.4, 0., 3., 0.4, 0.2, 2.], [1., 0., 0., 0.].repeat(2),
                    vec![0.2_f32.ln(); 6], vec![0.; 96],
                    vec![(0.85_f32 / 0.15).ln(), (weak / (1. - weak)).ln()],
                    SplatRenderMode::Default, &d).train();
                let splats = create(0.04);
                let target = create(if supported { 0.08 } else { 1e-12 });
                let cameras: Vec<_> = [0., 0.5, -0.5].into_iter().map(|x|
                    crate::dataset::camera::Camera {
                        position: glam::vec3(x, 0., 0.), rotation: glam::Quat::IDENTITY,
                        fov_x: 1., fov_y: 1., center_uv: glam::vec2(0.5, 0.5),
                        ..Default::default()
                    }).collect();
                let mut state = None;
                for camera in &cameras {
                    let out = render_splats(splats.clone(), camera, glam::uvec2(96, 96), glam::Vec3::ZERO).await;
                    let gt = render_splats(target.clone(), camera, glam::uvec2(96, 96), glam::Vec3::ZERO).await.img.inner();
                    let loss = (out.img.clone().slice(s![.., .., 0..3])
                        - Tensor::from_inner(gt.slice(s![.., .., 0..3]))).powi_scalar(2).mean();
                    let guard = CompactParamGrads::enable(compact);
                    let grads = loss.backward();
                    drop(guard);
                    let grad = splats.raw_opacities.val().grad(&grads).unwrap().without_autodiff();
                    let grad = if compact { grad.select(0, out.compact_from_global) } else { grad };
                    let value = grad.clone().slice([1..2]).into_scalar_async::<f32>().await.unwrap();
                    assert!(if supported { value < -GRAD_EPS } else { value > GRAD_EPS });
                    state = Some(observe(state, splats.means().inner(), camera.position,
                        out.opacities, out.visible, grad));
                }
                let removed = prune(&state.unwrap(), splats.opacities().inner())
                    .int().into_data_async().await.unwrap().try_into_vec::<i32>().unwrap();
                assert_eq!(removed, if supported { vec![0, 0] } else { vec![0, 1] });
                if let Some(dir) = std::env::var_os("POSPLATS_TEST_ARTIFACTS").filter(|_| compact) {
                    let dir = std::path::PathBuf::from(dir);
                    std::fs::create_dir_all(&dir).unwrap();
                    let indices: Vec<i32> = removed.iter().enumerate().filter(|(_, v)| **v == 0).map(|(i, _)| i as i32).collect();
                    let indices = Tensor::<1, burn::tensor::Int>::from_ints(indices.as_slice(), &d);
                    let mut after = splats.clone();
                    after.transforms = after.transforms.map(|t| t.select(0, indices.clone()));
                    after.raw_opacities = after.raw_opacities.map(|t| t.select(0, indices.clone()));
                    after.sh_coeffs = after.sh_coeffs.map(|t| t.select(0, indices));
                    for (i, camera) in cameras.iter().enumerate() {
                        for (label, model) in [("before", &splats), ("after", &after), ("target", &target)] {
                            let out = render_splats(model.clone(), camera, glam::uvec2(96, 96), glam::Vec3::ZERO).await;
                            save_image(dir.join(format!("supported-{supported}-view-{i}-{label}.png")), out.img.inner()).await;
                        }
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn requires_three_separated_weak_views_and_respects_support_masks_and_threshold() {
        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        let means = Tensor::from_floats([[0., 0., 2.]; 6], &d);
        let alpha = Tensor::from_floats([0.04, 0.05, 0.04, 0.04, 0.04, 0.04].as_slice(), &d);
        let visible = Tensor::from_floats([1., 1., 0., 1., 1., 1.].as_slice(), &d);
        let grad = Tensor::from_floats([1e-5, 1e-5, 1e-5, 0., f32::NAN, 1e-5].as_slice(), &d);
        let mut state = None;
        for camera in [glam::Vec3::ZERO, glam::Vec3::ZERO, glam::vec3(0.01, 0., 0.), glam::vec3(0.5, 0., 0.)] {
            state = Some(observe(state, means.clone(), camera, alpha.clone(), visible.clone(), grad.clone()));
        }
        let counts = state.clone().unwrap().slice(s![.., 0..1]).into_data_async().await.unwrap().try_into_vec::<f32>().unwrap();
        assert_eq!(counts, [2., 0., 0., 0., 0., 2.]);
        let shifted = observe(state.clone(), Tensor::from_floats([[0.2, 0., 2.]; 6], &d),
            glam::Vec3::ZERO, alpha.clone(), visible.clone(), grad.clone());
        let counts = shifted.slice(s![.., 0..1]).into_data_async().await.unwrap().try_into_vec::<f32>().unwrap();
        assert_eq!(counts, [2., 0., 0., 0., 0., 2.]);
        // Support from another camera cannot override three separated weak views.
        state = Some(observe(state, means.clone(), glam::vec3(-0.5, 0., 0.), alpha.clone(), visible.clone(), grad));
        state = Some(observe(state, means, glam::vec3(0., 0.5, 0.), alpha.clone(), visible,
            Tensor::from_floats([0., 0., 0., 0., 0., -1e-5].as_slice(), &d)));
        let state = state.unwrap();
        {
            let mask = prune(&state, alpha.clone()).int().into_data_async().await.unwrap().try_into_vec::<i32>().unwrap();
            assert_eq!(mask, [1, 0, 0, 0, 0, 1]);
            let recovered = prune(&state, Tensor::ones([6], &d) * OPACITY)
                .int().into_data_async().await.unwrap().try_into_vec::<i32>().unwrap();
            assert_eq!(recovered, [0; 6]);
        }

    }
}
