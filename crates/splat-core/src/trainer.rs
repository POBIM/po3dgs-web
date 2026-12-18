//! Clean async WebGPU 3D Gaussian Splatting trainer built on `splat-core`.

use crate::dataset::{InMemoryDataset, InMemoryView, pack_rgba8_to_i32};
use crate::model::bounds::BoundingBox;
use crate::model::initialize::{bounds_from_pos, initialize_from_points};
use crate::model::splats::{RasterPass, SplatRenderMode, TextureMode};
use crate::objective::loss::{ImageLossConfig, image_loss};
use crate::optimization::SplatOptim;
use crate::optimization::adam::{AdamScaled, AdamState};
use crate::rendering::{
    Splats,
    backward::burn_glue::render_splats_with_tiles,
    camera::{Camera, focal_to_fov},
    kernels::camera_model::CameraModel,
};
use anyhow::{Result, ensure};
use burn::module::{Module, Param};
use burn::tensor::{Device, Gradients, Int, Tensor, TensorData, activation::sigmoid};
use glam::{Mat3, Quat, UVec2, Vec2, Vec3};
use rand::{RngExt, SeedableRng};
use serde::{Deserialize, Serialize};
use web_time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainConfig {
    pub total_steps: u32,
    pub max_splats: u32,
    pub sh_degree: u32,
    pub lr_mean: f64,
    pub lr_mean_end: f64,
    pub lr_rotation: f64,
    pub lr_scale: f64,
    pub lr_sh: f64,
    pub lr_opacity: f64,
    pub ssim_weight: f32,
    pub refine_every: u32,
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            total_steps: 2_000,
            max_splats: 200_000,
            sh_degree: 1,
            lr_mean: 1.6e-4,
            lr_mean_end: 1.6e-6,
            lr_rotation: 1e-3,
            lr_scale: 5e-3,
            lr_sh: 2.5e-3,
            lr_opacity: 5e-2,
            ssim_weight: 0.2,
            refine_every: 100,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct StepStats {
    pub step: u32,
    pub loss: f32,
    pub num_splats: u32,
    pub view_index: usize,
    pub step_ms: f64,
}

pub struct WebTrainerCore {
    device: Device,
    config: TrainConfig,
    dataset: InMemoryDataset,
    bounds: BoundingBox,
    splats: Splats,
    optim: SplatOptim,
    rng: rand::rngs::StdRng,
    step_count: u32,
    /// Per-splat accumulated screen-space refinement weight between refine steps.
    accum_grad: Vec<f32>,
    accum_count: Vec<u32>,
}

fn step_param<const D: usize>(
    adam: &AdamScaled,
    lr: f64,
    p: Param<Tensor<D>>,
    state: &mut AdamState<D>,
    grads: &mut Gradients,
) -> Param<Tensor<D>> {
    p.map(|t| {
        let grad = t
            .grad_remove(grads)
            .expect("Missing trainable parameter gradient");
        Tensor::from_inner(adam.step(lr, t.inner(), &grad, state)).require_grad()
    })
}

fn make_optim(device: &Device, lr_rotation: f32, lr_scale: f32, lr_mean: f32) -> SplatOptim {
    let inner = device.clone().inner();
    let scaling = Tensor::<1>::from_floats(
        [
            lr_mean,
            lr_mean,
            lr_mean,
            lr_rotation,
            lr_rotation,
            lr_rotation,
            lr_rotation,
            lr_scale,
            lr_scale,
            lr_scale,
        ],
        &inner,
    )
    .reshape([1, 10]);

    let mut adam = AdamScaled::new(1e-15);
    // Keep MVP 1 in full f32 Adam moments so WebGPU shaders stay maximally portable.
    adam.moments_16 = false;
    adam.host_moments = false;

    SplatOptim {
        adam,
        transforms: AdamState::new(Some(scaling), false),
        sh_coeffs: AdamState::new(None, false),
        opacities: AdamState::new(None, false),
    }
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
    pub fn from_dataset(
        device: Device,
        dataset: InMemoryDataset,
        config: TrainConfig,
    ) -> Result<Self> {
        ensure!(!dataset.views.is_empty(), "Dataset has no views");
        ensure!(dataset.xyz.len() >= 3, "Dataset has no seed points");

        let bounds = bounds_from_pos(0.9, &dataset.xyz);
        let splats = initialize_from_points(
            &dataset.xyz,
            &dataset.rgb,
            config.sh_degree.min(3),
            &device,
        );
        let n = splats.num_splats() as usize;
        let scene_scale = bounds.median_size().max(1e-3) as f32;
        let optim = make_optim(
            &device,
            config.lr_rotation as f32,
            config.lr_scale as f32,
            (config.lr_mean * scene_scale as f64) as f32,
        );
        let rng = rand::rngs::StdRng::seed_from_u64(config.seed);

        Ok(Self {
            device,
            config,
            dataset,
            bounds,
            splats,
            optim,
            rng,
            step_count: 0,
            accum_grad: vec![0.0; n],
            accum_count: vec![0; n],
        })
    }

    /// Create an instant synthetic 3D scene directly on WebGPU so users can test training in 1 click.
    pub async fn create_synthetic(
        device: Device,
        num_views: u32,
        width: u32,
        height: u32,
        config: TrainConfig,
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
        let bg = Vec3::new(0.05, 0.06, 0.09);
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
            views.push(InMemoryView {
                name: format!("synthetic_{i:03}.png"),
                camera: cam,
                width,
                height,
                packed_rgba,
            });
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

        let dataset = InMemoryDataset {
            views,
            xyz: seed_xyz,
            rgb: seed_rgb,
        };
        Self::from_dataset(device, dataset, config)
    }

    pub fn num_views(&self) -> usize {
        self.dataset.views.len()
    }

    pub fn num_splats(&self) -> u32 {
        self.splats.num_splats()
    }

    pub fn step_count(&self) -> u32 {
        self.step_count
    }

    pub fn view_dimensions(&self, view_index: usize) -> Result<(u32, u32)> {
        let v = self
            .dataset
            .views
            .get(view_index)
            .ok_or_else(|| anyhow::anyhow!("Invalid view index {view_index}"))?;
        Ok((v.width, v.height))
    }

    pub fn view_ground_truth_rgba(&self, view_index: usize) -> Result<Vec<u8>> {
        let v = self
            .dataset
            .views
            .get(view_index)
            .ok_or_else(|| anyhow::anyhow!("Invalid view index {view_index}"))?;
        let mut out = Vec::with_capacity(v.packed_rgba.len() * 4);
        for &w in &v.packed_rgba {
            out.extend_from_slice(&(w as u32).to_le_bytes());
        }
        Ok(out)
    }

    /// Execute one real async 3DGS training step on WebGPU (forward -> loss -> backward -> Adam -> refine).
    pub async fn step(&mut self) -> Result<StepStats> {
        let t0 = Instant::now();
        self.step_count += 1;

        let view_index = self.rng.random_range(0..self.dataset.views.len());
        let view = &self.dataset.views[view_index];
        let inner = self.device.clone().inner();

        let gt = Tensor::<2, Int>::from_data(
            TensorData::new(
                view.packed_rgba.clone(),
                [view.height as usize, view.width as usize],
            ),
            &inner,
        );

        let bg = Vec3::new(0.05, 0.06, 0.09);
        let splats_train = self.splats.clone().train();
        let out = render_splats_with_tiles(
            splats_train.clone(),
            &view.camera,
            UVec2::new(view.width, view.height),
            bg,
            RasterPass::Backward,
            None,
        )
        .await;

        let loss_cfg = ImageLossConfig {
            window_mask: false,
            l1_weight: 1.0 - self.config.ssim_weight,
            ssim_weight: self.config.ssim_weight,
            composite_bg: None,
            mask: false,
            alpha_weight: 0.0,
        };
        let loss_tensor = image_loss(out.img, gt, loss_cfg);
        let mut grads = loss_tensor.backward();

        // Capture per-splat refinement weight gradient before updating parameters.
        if let Some(ref_grad) = out.refine_weight_holder.grad(&grads)
            && let Ok(data) = ref_grad.into_data_async().await
            && let Ok(vals) = data.try_into_vec::<f32>()
        {
            if self.accum_grad.len() != vals.len() {
                self.accum_grad = vec![0.0; vals.len()];
                self.accum_count = vec![0; vals.len()];
            }
            for (i, &g) in vals.iter().enumerate() {
                if g.is_finite() && g > 0.0 {
                    self.accum_grad[i] += g;
                    self.accum_count[i] = self.accum_count[i].saturating_add(1);
                }
            }
        }

        // Update exponential mean learning-rate decay.
        let frac = ((self.step_count as f64) / (self.config.total_steps.max(1) as f64)).min(1.0);
        let lr_mean = self.config.lr_mean
            * (self.config.lr_mean_end / self.config.lr_mean.max(1e-12)).powf(frac)
            * (self.bounds.median_size().max(1e-3) as f64);
        let lr_rot = self.config.lr_rotation as f32;
        let lr_scale = self.config.lr_scale as f32;
        self.optim.transforms.scaling = Some(
            Tensor::<1>::from_floats(
                [
                    lr_mean as f32,
                    lr_mean as f32,
                    lr_mean as f32,
                    lr_rot,
                    lr_rot,
                    lr_rot,
                    lr_rot,
                    lr_scale,
                    lr_scale,
                    lr_scale,
                ],
                &inner,
            )
            .reshape([1, 10]),
        );

        let adam = &self.optim.adam;
        let updated = Splats {
            transforms: step_param(
                adam,
                1.0,
                splats_train.transforms,
                &mut self.optim.transforms,
                &mut grads,
            ),
            sh_coeffs: step_param(
                adam,
                self.config.lr_sh,
                splats_train.sh_coeffs,
                &mut self.optim.sh_coeffs,
                &mut grads,
            ),
            raw_opacities: step_param(
                adam,
                self.config.lr_opacity,
                splats_train.raw_opacities,
                &mut self.optim.opacities,
                &mut grads,
            ),
            min_scale: splats_train.min_scale,
            render_mip: splats_train.render_mip,
        };
        self.splats = updated.valid();

        // Read scalar loss asynchronously (required on WebGPU).
        let loss = loss_tensor
            .into_data_async()
            .await?
            .try_to_vec::<f32>()
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .first()
            .copied()
            .unwrap_or(0.0);

        // Periodic lightweight densification & opacity pruning.
        if self.config.refine_every > 0
            && self.step_count >= self.config.refine_every
            && self.step_count % self.config.refine_every == 0
            && self.step_count < (self.config.total_steps * 4 / 5)
        {
            self.refine_splats().await?;
        }

        Ok(StepStats {
            step: self.step_count,
            loss,
            num_splats: self.splats.num_splats(),
            view_index,
            step_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    async fn refine_splats(&mut self) -> Result<()> {
        let n = self.splats.num_splats() as usize;
        if n == 0 || self.accum_grad.len() != n {
            return Ok(());
        }

        let transforms = self
            .splats
            .transforms
            .val()
            .into_data_async()
            .await?
            .try_into_vec::<f32>()
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let sh = self
            .splats
            .sh_coeffs
            .val()
            .into_data_async()
            .await?
            .try_into_vec::<f32>()
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let raw_op = self
            .splats
            .raw_opacities
            .val()
            .into_data_async()
            .await?
            .try_into_vec::<f32>()
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let coeffs = self.splats.sh_coeffs.dims()[1];
        let scene_scale = self.bounds.median_size().max(1e-3);

        let mut keep_means = Vec::with_capacity(n * 3);
        let mut keep_rots = Vec::with_capacity(n * 4);
        let mut keep_scales = Vec::with_capacity(n * 3);
        let mut keep_sh = Vec::with_capacity(n * coeffs * 3);
        let mut keep_op = Vec::with_capacity(n);

        let mut split_candidates: Vec<(f32, usize)> = Vec::new();
        for i in 0..n {
            let op_prob = 1.0 / (1.0 + (-raw_op[i]).exp());
            let t = &transforms[i * 10..i * 10 + 10];
            if !t.iter().all(|v| v.is_finite()) || !op_prob.is_finite() || op_prob < 0.01 {
                continue;
            }
            let mean_grad = if self.accum_count[i] > 0 {
                self.accum_grad[i] / self.accum_count[i] as f32
            } else {
                0.0
            };
            if mean_grad > 2e-4 {
                split_candidates.push((mean_grad, i));
            }
            keep_means.extend_from_slice(&t[0..3]);
            keep_rots.extend_from_slice(&t[3..7]);
            keep_scales.extend_from_slice(&t[7..10]);
            keep_sh.extend_from_slice(&sh[i * coeffs * 3..(i + 1) * coeffs * 3]);
            keep_op.push(raw_op[i]);
        }

        // Guard against pruning everything.
        if keep_op.is_empty() {
            self.accum_grad.fill(0.0);
            self.accum_count.fill(0);
            return Ok(());
        }

        split_candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
        let budget = (self.config.max_splats as usize)
            .saturating_sub(keep_op.len())
            .min((keep_op.len() / 5).max(128));

        for &(_, src_i) in split_candidates.iter().take(budget) {
            let t = &transforms[src_i * 10..src_i * 10 + 10];
            let s0 = t[7].exp().min(scene_scale * 0.25);
            let s1 = t[8].exp().min(scene_scale * 0.25);
            let s2 = t[9].exp().min(scene_scale * 0.25);
            let jitter = Vec3::new(
                self.rng.random_range(-0.5..0.5) * s0,
                self.rng.random_range(-0.5..0.5) * s1,
                self.rng.random_range(-0.5..0.5) * s2,
            );
            let shrink = 1.6f32.ln();
            keep_means.extend_from_slice(&[t[0] + jitter.x, t[1] + jitter.y, t[2] + jitter.z]);
            keep_rots.extend_from_slice(&t[3..7]);
            keep_scales.extend_from_slice(&[t[7] - shrink, t[8] - shrink, t[9] - shrink]);
            keep_sh.extend_from_slice(&sh[src_i * coeffs * 3..(src_i + 1) * coeffs * 3]);
            keep_op.push(raw_op[src_i]);
        }

        let new_n = keep_op.len();
        self.splats = Splats::from_raw(
            keep_means,
            keep_rots,
            keep_scales,
            keep_sh,
            keep_op,
            SplatRenderMode::Default,
            &self.device,
        );
        // Reset Adam momentum cleanly for the new tensor shape.
        self.optim.transforms.momentum = None;
        self.optim.sh_coeffs.momentum = None;
        self.optim.opacities.momentum = None;
        self.accum_grad = vec![0.0; new_n];
        self.accum_count = vec![0; new_n];
        Ok(())
    }

    /// Render one training view and return RGBA8 bytes (`width * height * 4`).
    pub async fn render_view_rgba(&self, view_index: usize) -> Result<Vec<u8>> {
        let view = self
            .dataset
            .views
            .get(view_index)
            .ok_or_else(|| anyhow::anyhow!("Invalid view index {view_index}"))?;
        self.render_camera_rgba(&view.camera, view.width, view.height)
            .await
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
        let center = (self.bounds.min() + self.bounds.max()) * 0.5;
        let radius = self.bounds.median_size().max(0.5) * 1.6 * radius_scale.clamp(0.2, 5.0);
        let cam = orbit_camera(center, yaw, pitch, radius, width, height, 52.0);
        self.render_camera_rgba(&cam, width, height).await
    }

    pub async fn render_camera_rgba(
        &self,
        camera: &Camera,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>> {
        let bg = Vec3::new(0.05, 0.06, 0.09);
        let (img, _aux) = crate::model::splats::render_splats(
            self.splats.clone(),
            camera,
            UVec2::new(width, height),
            bg,
            None,
            TextureMode::Float,
        )
        .await;
        tensor_to_rgba8(img).await
    }

    pub async fn export_ply(&self) -> Result<Vec<u8>> {
        crate::storage::ply::export_ply_bytes(
            self.splats.clone(),
            self.step_count,
            self.config.total_steps,
        )
        .await
    }

    /// Mean opacity summary (useful for UI diagnostics).
    pub async fn mean_opacity(&self) -> Result<f32> {
        let op = sigmoid(self.splats.raw_opacities.val())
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
