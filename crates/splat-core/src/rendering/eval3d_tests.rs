//! Full render/backward finite differences, including off-axis KB4 rays.
use super::{
    Splats,
    camera::Camera,
    projection::{Projection, ProjectionOverride},
};
use crate::model::splats::{RasterPass, SplatRenderMode};
use crate::rendering::kernels::camera_model::{
    CameraModel, kannala_brandt_4::KannalaBrandt4Params,
};
use burn::{
    module::Module,
    tensor::{Device, Tensor, TensorData},
};

async fn read<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data_async()
        .await
        .unwrap()
        .try_into_vec::<f32>()
        .unwrap()
}

#[tokio::test]
async fn eval3d_render_gradient_matches_finite_differences() {
    let d: Device = crate::gpu::test_helpers::test_device().await.into();
    let d = d.autodiff();
    let _mode = ProjectionOverride::set(Some(Projection::UtEval3d));
    let camera = Camera::new(
        glam::vec3(0.1, -0.2, 0.05),
        glam::Quat::from_rotation_y(0.15),
        3.6,
        3.6,
        glam::vec2(0.5, 0.5),
        CameraModel::KannalaBrandt4(KannalaBrandt4Params {
            k1: 0.061,
            k2: 0.0019,
            k3: -0.0038,
            k4: -0.0006,
        }),
    );
    let make = |v: &[f32]| {
        Splats::from_raw(
            v[..3].to_vec(),
            v[3..7].to_vec(),
            v[7..10].to_vec(),
            vec![0.2, 0.5, -0.3],
            vec![v[10]],
            SplatRenderMode::Default,
            &d,
        )
        .train()
    };
    let weights: Vec<f32> = (0..32 * 32 * 4)
        .map(|i| {
            if i % 4 == 3 {
                0.17
            } else {
                ((i * 17 % 43) as f32 - 21.) / 43.
            }
        })
        .collect();
    let weights = Tensor::from_data(TensorData::new(weights, [32, 32, 4]), &d);
    let render = async |s: &Splats| {
        super::backward::render_splats_with_pass(
            s.clone(),
            &camera,
            glam::uvec2(32, 32),
            glam::vec3(0.1, 0.2, 0.3),
            RasterPass::BackwardSmoothCutoff,
        )
        .await
        .img
    };
    for mean in [[0.4, 0.1, 2.0], [2.0, 0.2, -0.1]] {
        let mut v = vec![
            mean[0], mean[1], mean[2], 0.9, 0.2, -0.1, 0.3, -1.4, -1.8, -2.1, 0.8,
        ];
        let s = make(&v);
        let pixels = render(&s).await;
        let loss = (pixels * weights.clone()).sum();
        let g = loss.backward();
        let mut analytic = read(s.transforms.grad(&g).unwrap()).await;
        analytic.extend(read(s.raw_opacities.grad(&g).unwrap()).await);
        assert!(analytic.iter().all(|x| x.is_finite()));
        assert!(analytic.iter().map(|x| x.abs()).sum::<f32>() > 0.01);
        for k in 0..11 {
            let original = v[k];
            let eps = 0.001;
            v[k] = original + eps;
            let plus = read((render(&make(&v)).await * weights.clone()).sum().inner()).await[0];
            v[k] = original - eps;
            let minus = read((render(&make(&v)).await * weights.clone()).sum().inner()).await[0];
            v[k] = original;
            let fd = (plus - minus) / (2. * eps);
            let tolerance = 0.008 + 0.03 * fd.abs().max(analytic[k].abs());
            assert!(
                (fd - analytic[k]).abs() < tolerance,
                "mean={mean:?} parameter={k}, analytic={} finite-difference={fd}",
                analytic[k]
            );
        }
    }
}
