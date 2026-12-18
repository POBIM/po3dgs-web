//! The public trainer: a [`Session`] of the desktop engine plus previews and export.

use crate::dataset::{Dataset, View, pack_rgba8_to_i32};
use crate::model::splats::{SplatRenderMode, TextureMode, render_splats};
use crate::rendering::{
    Splats,
    camera::{Camera, focal_to_fov},
    kernels::camera_model::CameraModel,
};
use crate::training::{Options, Session, StepReport};
use anyhow::{Context, Result};
use burn::tensor::{Device, Tensor, activation::sigmoid};
use glam::{Mat3, Quat, UVec2, Vec2, Vec3};
use rand::{RngExt, SeedableRng};

/// Backdrop of previews.
const BACKDROP: Vec3 = Vec3::new(0.05, 0.06, 0.09);

pub struct WebTrainerCore {
    session: Session,
}

/// Build an orbiting camera looking at `target` in COLMAP convention (+X right, +Y down, +Z forward).
pub fn orbit_camera(
    target: Vec3,
    yaw: f32,
    pitch: f32,
    radius: f32,
    width: u32,
    height: u32,
    fov_x_deg: f64,
) -> Camera {
    let cp = pitch.cos();
    let pos = target
        + Vec3::new(
            radius * cp * yaw.sin(),
            radius * pitch.sin(),
            radius * cp * yaw.cos(),
        );
    let forward = (target - pos).normalize();
    let world_down = Vec3::new(0.0, -1.0, 0.0);
    let right = world_down.cross(forward).normalize_or(Vec3::X);
    let down = forward.cross(right).normalize();
    let rot = Quat::from_mat3(&Mat3::from_cols(right, down, forward)).normalize();

    let fov_x = fov_x_deg.to_radians();
    let fx = (width as f64) / (2.0 * (fov_x * 0.5).tan());
    let fov_y = focal_to_fov(fx, height, &CameraModel::Pinhole);

    Camera::new(
        pos,
        rot,
        fov_x,
        fov_y,
        Vec2::new(0.5, 0.5),
        CameraModel::Pinhole,
    )
}

impl WebTrainerCore {
    pub fn from_dataset(device: Device, dataset: Dataset, config: Options) -> Result<Self> {
        Ok(Self { session: Session::new(device, dataset, config)? })
    }

    /// Create an instant synthetic 3D scene directly on WebGPU so users can test training in 1 click.
    pub async fn create_synthetic(
        device: Device,
        num_views: u32,
        width: u32,
        height: u32,
        config: Options,
    ) -> Result<Self> {
        let mut rng = rand::rngs::StdRng::seed_from_u64(config.seed);

        // 1. Build a colorful 3D ground-truth sculpture (torus + inner core + orbital rings).
        let mut gt_xyz = Vec::new();
        let mut gt_rgb = Vec::new();
        let mut gt_scale = Vec::new();
        let mut gt_rot = Vec::new();
        let mut gt_op = Vec::new();

        // Main colorful torus
        for i in 0..72 {
            let u = (i as f32 / 72.0) * std::f32::consts::TAU;
            for j in 0..14 {
                let v = (j as f32 / 14.0) * std::f32::consts::TAU;
                let major = 0.85f32;
                let minor = 0.28f32;
                let x = (major + minor * v.cos()) * u.cos();
                let y = minor * v.sin();
                let z = (major + minor * v.cos()) * u.sin();
                gt_xyz.extend_from_slice(&[x, y, z]);
                let r = 0.5 + 0.45 * u.cos();
                let g = 0.5 + 0.45 * (u + 2.1).cos();
                let b = 0.5 + 0.45 * (v + 1.0).sin();
                gt_rgb.extend_from_slice(&[r.clamp(0.05, 0.98), g.clamp(0.05, 0.98), b.clamp(0.05, 0.98)]);
                gt_scale.extend_from_slice(&[0.055f32.ln(); 3]);
                gt_rot.extend_from_slice(&[1.0, 0.0, 0.0, 0.0]);
                gt_op.push(2.4f32);
            }
        }
        // Central bright golden sphere
        for _ in 0..220 {
            let theta = rng.random_range(0.0..std::f32::consts::TAU);
            let z: f32 = rng.random_range(-1.0..1.0);
            let r_xy = (1.0 - z * z).sqrt();
            let rad = 0.28f32;
            gt_xyz.extend_from_slice(&[rad * r_xy * theta.cos(), rad * z, rad * r_xy * theta.sin()]);
            gt_rgb.extend_from_slice(&[0.98, 0.78, 0.18]);
            gt_scale.extend_from_slice(&[0.05f32.ln(); 3]);
            gt_rot.extend_from_slice(&[1.0, 0.0, 0.0, 0.0]);
            gt_op.push(2.6f32);
        }

        let gt_n = gt_xyz.len() / 3;
        let mut gt_sh = vec![0.0f32; gt_n * 3];
        for i in 0..gt_n {
            for c in 0..3 {
                gt_sh[i * 3 + c] = (gt_rgb[i * 3 + c] - 0.5) / 0.2820948;
            }
        }
        let gt_splats = Splats::from_raw(
            gt_xyz.clone(),
            gt_rot,
            gt_scale,
            gt_sh,
            gt_op,
            SplatRenderMode::Default,
            &device,
        );

        // 2. Render orbiting ground-truth views on WebGPU.
        let bg = BACKDROP;
        let n_views = num_views.clamp(6, 48);
        let mut views = Vec::with_capacity(n_views as usize);
        for i in 0..n_views {
            let yaw = (i as f32 / n_views as f32) * std::f32::consts::TAU;
            let pitch = 0.32 * ((i as f32 * 2.0 / n_views as f32) * std::f32::consts::TAU).sin() - 0.22;
            let cam = orbit_camera(Vec3::ZERO, yaw, pitch, 2.7, width, height, 52.0);
            let (img, _aux) = crate::model::splats::render_splats(
                gt_splats.clone(),
                &cam,
                UVec2::new(width, height),
                bg,
                None,
                TextureMode::Float,
            )
            .await;
            let rgba_u8 = tensor_to_rgba8(img).await?;
            let packed_rgba = pack_rgba8_to_i32(&rgba_u8);
            views.push(View::new(format!("synthetic_{i:03}.png"), cam, width, height, packed_rgba, false)?);
        }

        // 3. Create a coarse, noisy initial seed cloud so training visibly converges!
        let mut seed_xyz = Vec::new();
        let mut seed_rgb = Vec::new();
        for _ in 0..1_200 {
            let x = rng.random_range(-1.2..1.2);
            let y = rng.random_range(-0.6..0.6);
            let z = rng.random_range(-1.2..1.2);
            seed_xyz.extend_from_slice(&[x, y, z]);
            seed_rgb.extend_from_slice(&[0.5, 0.5, 0.5]);
        }

        let dataset = Dataset { views, xyz: seed_xyz, rgb: seed_rgb, ..Default::default() };
        Self::from_dataset(device, dataset, config)
    }

    pub fn session(&self) -> &Session {
        &self.session
    }

    pub fn num_views(&self) -> usize {
        self.session.views.len()
    }

    pub fn num_splats(&self) -> u32 {
        self.session.splats().map_or(0, Splats::num_splats)
    }

    pub fn step_count(&self) -> u32 {
        self.session.step_count()
    }

    /// The step this run ends at; earlier than the target once growth saturates.
    pub fn total_steps(&self) -> u32 {
        self.session.run_end()
    }

    fn view(&self, index: usize) -> Result<&View> {
        self.session.views.get(index).with_context(|| format!("Invalid view index {index}"))
    }

    pub fn view_dimensions(&self, view_index: usize) -> Result<(u32, u32)> {
        self.view(view_index).map(|v| (v.width, v.height))
    }

    pub fn view_ground_truth_rgba(&self, view_index: usize) -> Result<Vec<u8>> {
        let packed = self.view(view_index)?.packed_data()?;
        let words = packed.as_slice::<i32>().map_err(|e| anyhow::anyhow!("{e:?}"))?;
        // The alpha byte holds the mask; a preview shows the whole photo.
        Ok(words.iter().flat_map(|&w| (w as u32 | 0xff00_0000).to_le_bytes()).collect())
    }

    /// One training step: forward, loss, backward, Adam, and refinement when it is due.
    pub async fn step(&mut self) -> Result<StepReport> {
        self.session.step().await
    }

    /// Scores of the views kept out by `holdout_every`.
    pub async fn evaluate(&self) -> Result<serde_json::Value> {
        self.session.evaluate().await
    }

    /// Render one training view, in its photo's exposure, as RGBA8 bytes (`width * height * 4`).
    pub async fn render_view_rgba(&self, view_index: usize) -> Result<Vec<u8>> {
        let view = self.view(view_index)?;
        let image = self.render(&view.camera, view.width, view.height).await?;
        tensor_to_rgba8(self.session.exposure_corrected(image, view)).await
    }

    /// Render from a free orbiting camera around the scene center.
    pub async fn render_orbit_rgba(
        &self,
        yaw: f32,
        pitch: f32,
        radius_scale: f32,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>> {
        let bounds = self.session.bounds();
        let center = (bounds.min() + bounds.max()) * 0.5;
        let radius = bounds.median_size().max(0.5) * 1.6 * radius_scale.clamp(0.2, 5.0);
        let cam = orbit_camera(center, yaw, pitch, radius, width, height, 52.0);
        self.render_camera_rgba(&cam, width, height).await
    }

    pub async fn render_camera_rgba(&self, camera: &Camera, width: u32, height: u32) -> Result<Vec<u8>> {
        tensor_to_rgba8(self.render(camera, width, height).await?).await
    }

    async fn render(&self, camera: &Camera, width: u32, height: u32) -> Result<Tensor<3>> {
        let _projection = self.session.projection();
        let splats = self.session.splats()?.clone();
        let (image, _) = render_splats(splats, camera, UVec2::new(width, height), BACKDROP, None, TextureMode::Float).await;
        Ok(image)
    }

    pub async fn export_ply(&self) -> Result<Vec<u8>> {
        let splats = self.session.splats()?.clone();
        crate::storage::ply::export_ply_bytes(splats, self.step_count(), self.session.options.total_steps).await
    }

    /// The splats packed for a viewer, see [`crate::storage::cloud`]. They are copied on the GPU
    /// before this returns, so training may go on while the future waits for the bytes.
    pub fn splat_cloud(&self) -> Result<impl Future<Output = Result<impl std::ops::Deref<Target = [u8]> + use<>>> + use<>> {
        Ok(crate::storage::cloud::read(self.session.splats()?))
    }

    /// Mean opacity summary (useful for UI diagnostics).
    pub async fn mean_opacity(&self) -> Result<f32> {
        let op = sigmoid(self.session.splats()?.raw_opacities.val())
            .mean()
            .into_data_async()
            .await?
            .try_to_vec::<f32>()
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        Ok(op.first().copied().unwrap_or(0.0))
    }
}

async fn tensor_to_rgba8(img: Tensor<3>) -> Result<Vec<u8>> {
    let [h, w, c] = img.dims();
    let data = img
        .into_data_async()
        .await?
        .try_into_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let mut out = Vec::with_capacity(h * w * 4);
    for px in data.chunks_exact(c) {
        let r = (px[0].clamp(0.0, 1.0) * 255.0).round() as u8;
        let g = (px[1].clamp(0.0, 1.0) * 255.0).round() as u8;
        let b = (px[2].clamp(0.0, 1.0) * 255.0).round() as u8;
        out.extend_from_slice(&[r, g, b, 255]);
    }
    Ok(out)
}
