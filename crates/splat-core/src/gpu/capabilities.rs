//! WebGPU forward + backward smoke test.

use anyhow::{Result, ensure};
use burn::module::Module;
use burn::tensor::Device;

/// Run a tiny 32x32 Gaussian splatting forward render and autodiff backward pass
/// to confirm that WebGPU compute shaders, sorting, scanning, and gradients work.
pub async fn smoke(device: &Device) -> Result<()> {
    use crate::rendering::{
        Splats,
        camera::Camera,
        gaussian_splats::{RasterPass, SplatRenderMode},
        kernels::camera_model::CameraModel,
    };

    let camera = Camera::new(
        glam::Vec3::ZERO,
        glam::Quat::IDENTITY,
        0.9,
        0.9,
        glam::vec2(0.5, 0.5),
        CameraModel::Pinhole,
    );
    let splats = Splats::from_raw(
        vec![0.1, 0.05, 3.],
        vec![1., 0., 0., 0.],
        vec![-1.4, -1.6, -1.9],
        vec![0.1, 0.2, 0.3],
        vec![0.],
        SplatRenderMode::Default,
        device,
    )
    .train();

    let out = crate::rendering::backward::render_splats_with_pass(
        splats.clone(),
        &camera,
        glam::uvec2(32, 32),
        glam::Vec3::ZERO,
        RasterPass::BackwardSmoothCutoff,
    )
    .await;

    let pixels = out
        .img
        .clone()
        .into_data_async()
        .await?
        .try_to_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    ensure!(
        pixels.iter().all(|v| v.is_finite()) && pixels.iter().any(|v| *v > 0.),
        "Invalid smoke render output"
    );

    let grads = out.img.powi_scalar(2).mean().backward();
    let values = splats
        .transforms
        .grad(&grads)
        .ok_or_else(|| anyhow::anyhow!("Missing transform gradient"))?
        .into_data_async()
        .await?
        .try_to_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    ensure!(
        values.iter().all(|v| v.is_finite()) && values.iter().any(|v| v.abs() > 0.),
        "Invalid smoke backward gradient"
    );
    Ok(())
}
