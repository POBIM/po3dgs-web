use crate::model::bounds::BoundingBox;
use crate::{
    config::Config, dataset::View, optimization::SplatOptim, refinement::statistics::RefineRecord,
};
use burn::tensor::Tensor;
use rand::SeedableRng;

/// A photo that the next step trains, at `1/factor` resolution.
pub(crate) struct Upcoming {
    pub index: usize,
    pub factor: u32,
    /// Has to be made smaller by `shrink` to be at `1/factor` of the photo's size.
    pub view: View,
    pub shrink: u32,
}

/// An [`Upcoming`] photo at its resolution, and on the GPU.
pub(crate) struct ReadyPhoto {
    pub index: usize,
    pub factor: u32,
    pub view: View,
    pub photo: Tensor<2, burn::tensor::Int>,
}

impl Upcoming {
    /// `None` when it cannot be read: the step that needs the photo then tries again and reports why.
    pub fn load(self, device: &burn::tensor::Device) -> Option<ReadyPhoto> {
        let Self { index, factor, view, shrink } = self;
        let view = view.scaled(shrink).ok()?;
        let photo = Tensor::from_data(view.packed_data().ok()?, device);
        Some(ReadyPhoto { index, factor, view, photo })
    }
}

/// The camera pose gradient of a step, the last thing it computes, and what it is applied with.
/// The pose is not needed before its photo's next turn.
pub(crate) struct PendingPose {
    pub view: String,
    pub camera: crate::dataset::camera::Camera,
    pub lr_rot: f64,
    pub lr_trans: f64,
    pub grad: crate::gpu::later::Later<Option<[f32; 6]>>,
}

pub struct Trainer {
    // Derived per-view/per-resolution data, never serialized into checkpoints.
    pub(crate) tile_masks: std::collections::HashMap<(String, u32, u32), Option<Tensor<1, burn::tensor::Int>>>,
    pub(crate) masked_intersections: bool,
    /// Adam reads the rasterizer's compact gradients and updates in place.
    pub(crate) fused_adam: bool,
    pub(crate) color_reference: String,
    pub(crate) color_corrections: std::collections::BTreeMap<String, super::exposure::Correction>,
    pub(crate) exposure_v2: super::exposure::ExposureV2,
    pub metric_every: u32,
    pub metric_image: Option<Tensor<3>>,
    /// The ground truth of the step that produced `metric_image`, for on-device PSNR.
    pub(crate) metric_gt: Option<Tensor<2, burn::tensor::Int>>,
    pub config: Config,
    pub step_count: u32,
    pub seed: u64,
    pub(crate) lr_mean_decay: f64,
    // Derived constants; recreated on first step after restore, never checkpoint state.
    pub(crate) lr_constants: Option<(Tensor<2>, Tensor<2>)>,
    pub(crate) optim: Option<SplatOptim>,
    pub(crate) refine_record: Option<RefineRecord>,
    pub(crate) bounds: BoundingBox,
    pub(crate) rng: rand::rngs::StdRng,
    pub(crate) view_cams: Vec<(crate::dataset::camera::Camera, glam::UVec2)>,
    /// Growth saturation detector and polish span; checkpoint state.
    pub saturation: super::saturation::Saturation,
    /// Seed guard maps, built from the dataset; never checkpointed.
    pub(crate) seed_guard: Option<crate::refinement::seed_guard::SeedDepth>,
    pub(crate) near_cameras: Option<crate::refinement::near::NearCameras>,
    /// Continued-run LR warm-restart span `(start_step, target_step)`, never checkpointed.
    pub(crate) continue_lr_span: Option<(u32, u32)>,
    /// Running per-splat maximum pixel blend weight across all views seen so far
    /// (used for one-shot post-growth importance pruning and anti-churn protection,
    /// never checkpointed).
    pub(crate) global_peak_weight: Option<Tensor<1>>,
    /// One-window newborn grace mask: splats split at the previous refinement are
    /// protected from window-local `low_weight_mask` pruning until they have been
    /// observed for a full refinement window (never checkpointed).
    pub(crate) newborn_grace: Option<Tensor<1, burn::tensor::Bool>>,
    /// Selective (visible-only) Adam updates for large scenes.
    pub(crate) selective_adam: bool,
    /// Spatiotemporal pixel stride for rasterizer backward (`1` or `2`; polish always `1`).
    pub(crate) bwd_pixel_stride: u32,
    /// Reorder splats and optimizer moments by 3D Morton code after refinement.
    pub(crate) morton_reorder: bool,
    /// Counts growth refinements to pace periodic Morton reordering.
    pub(crate) morton_counter: u32,
    /// Counts active growth refinements to pace periodic in-loop coplanar merging.
    pub(crate) merge_counter: u32,
    /// Under way when the next refinement merges.
    pub(crate) merge_search: Option<crate::refinement::merge::MergeSearch>,
    /// Under way before every refinement with a seed guard.
    pub(crate) guard_search: Option<crate::refinement::seed_guard::GuardSearch>,
    /// What the last refinement left for the step after it.
    pub(crate) settling: Option<crate::refinement::settle::Settling>,
    /// Rig-aware SE(3) camera pose refiner (deltas persisted in checkpoint header).
    pub(crate) pose_refiner: super::pose::PoseRefiner,
    /// Camera pose refinement base learning rate in radians (`0.0` disables).
    pub(crate) pose_lr: f32,
    /// Step at which pose refinement begins (allows coarse geometry to form first).
    pub(crate) pose_start_step: u32,
    /// Of the step before.
    pub(crate) pending_pose: Option<PendingPose>,
    /// 16×16 adaptive spatial grid balancer for growth allocation and hard-view sampling.
    pub(crate) grid_balance: Option<super::grid_balance::GridBalance>,
    /// Pending `(view_idx, [cell_err(256), cell_valid(256)])` from the latest step for batched readback.
    pub(crate) last_grid_sample: Option<(usize, Tensor<1>)>,
    /// The photo to get ready while the GPU works on the step, and then that photo.
    pub(crate) upcoming: Option<Upcoming>,
    pub(crate) ready: Option<ReadyPhoto>,
}
impl Trainer {
    /// `image` (a render, `[H, W, 4]`) as training compares it with the photo: corrected by
    /// the view's learned exposure-v2 frame and vignette (restored with the checkpoint).
    /// Unchanged for runs without exposure v2. Evaluation needs this; without it a
    /// model that learned per-frame exposure scores against the wrong brightness.
    pub fn exposure_corrected(&self, image: Tensor<3>, view: &View) -> Tensor<3> {
        if !(self.config.exposure_compensation && self.config.exposure_version >= 2) {
            return image;
        }
        debug_assert!(view.patch.is_none(), "exposure_corrected takes whole frames");
        let device = image.device();
        let frame = self.exposure_v2.key(&view.name);
        let camera = super::exposure::camera_key(&view.name, view.lens_camera());
        // Read-only: a live frame or a held-out score must not add an untrained row
        // (a checkpoint could not restore it) or need autodiff on the render's device.
        let params = self.exposure_v2.applied(&frame, camera.as_deref(), &device);
        // From the image's own size, so a smaller live frame lines up too.
        let [height, width, _] = image.dims();
        let geometry = super::exposure::geometry(&view.camera, width as u32, height as u32);
        let params = match self.exposure_v2.applied_veil(&frame, &device) {
            Some(veil) => Tensor::cat(vec![params, veil], 1),
            None => params,
        };
        let corrected = super::exposure::apply_v2(image, params, geometry);
        match self.exposure_v2.applied_bilateral(&frame, &device) {
            Some(grid) => super::exposure::apply_bilateral(corrected, grid, [0, 0, width as u32, height as u32]),
            None => corrected,
        }
    }

    pub fn new(mut config: Config, seed: u64, bounds: BoundingBox, views: &[View]) -> Self {
        let decay = if config.total_train_iters > 1 {
            (config.lr_mean_end / config.lr_mean).powf(1. / config.total_train_iters as f64)
        } else {
            1.0
        };
        config.growth_stop_iter = config.growth_stop_iter.min(config.growth_target_iters.max(config.total_train_iters));
        Self {
            tile_masks: Default::default(),
            masked_intersections: true,
            fused_adam: true,
            color_reference: views.iter().map(|v| super::exposure::group(&v.name)).min().unwrap_or_default(),
            color_corrections: Default::default(),
            exposure_v2: super::exposure::ExposureV2::new(views, config.exposure_version),
            metric_every: 0,
            metric_image: None,
            metric_gt: None,
            config,
            step_count: 0,
            seed,
            lr_mean_decay: decay,
            lr_constants: None,
            optim: None,
            refine_record: None,
            bounds,
            rng: rand::rngs::StdRng::seed_from_u64(seed),
            view_cams: views
                .iter()
                .map(|v| (v.camera, glam::uvec2(v.width, v.height)))
                .collect(),
            saturation: Default::default(),
            seed_guard: None,
            near_cameras: None,
            continue_lr_span: None,
            global_peak_weight: None,
            newborn_grace: None,
            selective_adam: false,
            bwd_pixel_stride: 1,
            morton_reorder: false,
            morton_counter: 0,
            merge_counter: 0,
            merge_search: None,
            guard_search: None,
            settling: None,
            pose_refiner: super::pose::PoseRefiner::from_views(views, bounds.median_size().max(1e-6)),
            pose_lr: 0.0,
            pose_start_step: 500,
            pending_pose: None,
            grid_balance: None,
            last_grid_sample: None,
            upcoming: None,
            ready: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn extended_balanced_growth_survives_trainer_reconstruction() {
        let mut config=Config::test_config(1000);
        config.growth_target_iters=2000;config.growth_start_iter=1200;config.growth_stop_iter=1800;
        let trainer=Trainer::new(config.clone(),42,BoundingBox::from_min_max(glam::Vec3::ZERO,glam::Vec3::ONE),&[]);
        assert_eq!(trainer.config,config);
        assert!((trainer.lr_mean_decay.powf(1000.)-0.01).abs()<1e-10);
    }
    #[test]
    fn tiny_schedules_hold_lr_and_clamp_growth() {
        for steps in [0, 1, 5000] {
            let mut config = Config::test_config(steps);
            config.growth_start_iter = 10000;
            config.growth_stop_iter = 20000;
            let trainer = Trainer::new(
                config,
                42,
                BoundingBox::from_min_max(glam::Vec3::ZERO, glam::Vec3::ONE),
                &[],
            );
            assert!(trainer.lr_mean_decay.is_finite());
            if steps <= 1 {
                assert_eq!(trainer.lr_mean_decay, 1.0);
            } else {
                assert!((trainer.lr_mean_decay.powf(steps as f64) - 0.01).abs() < 1e-10);
            }
            assert_eq!(trainer.config.growth_stop_iter, steps);
            assert_eq!(trainer.config.growth_start_iter, 10000);
        }
    }
}

#[cfg(test)]
mod anneal_tests {
    use super::*;
    #[test]
    fn late_anneal_runs_from_growth_stop_to_the_end() {
        let mut config = Config::test_config(30000);
        config.growth_stop_iter = 15000;
        config.late_lr_anneal = 0.3;
        let mut t = Trainer::new(config, 42, BoundingBox::from_min_max(glam::Vec3::ZERO, glam::Vec3::ONE), &[]);
        let end = 0.3f32 as f64;
        for (step, want) in [(1, 1.0), (15000, 1.0), (22500, end.sqrt()), (30000, end)] {
            t.step_count = step;
            assert!((t.late_anneal() - want).abs() < 1e-12, "{step}");
        }
        t.config.late_lr_anneal = 0.;
        assert_eq!(t.late_anneal(), 1.0);
    }
}
