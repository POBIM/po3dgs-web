//! The desktop training loop (`POSplats/src/training/session.rs`) cut into single steps, so
//! a browser can draw a frame between them. Same order, policy calls and thresholds; no
//! files, checkpoints or prefetch threads.
use super::{
    grid_balance::{GridBalance, GridBalanceSummary},
    patch::PatchPlan,
    photos::{DiskCopies, GpuPhotos},
    sampler::{order, order_weighted},
    saturation, schedule,
    state::{Trainer, Upcoming},
};
pub use super::cloud_stats::CloudStats;
use crate::{
    config::Config,
    dataset::{Dataset, View},
    gpu::later::Later,
    model::{bounds::BoundingBox, initialize as init},
    refinement::{RefineStats, near::NearCameras, seed_guard::SeedDepth},
    rendering::{Splats, projection::ProjectionOverride},
};
use anyhow::{Context, Result, ensure};
use burn::tensor::{Device, Int, Tensor};
use serde::{Deserialize, Serialize};
use web_time::Instant;

/// `posplats train`'s options with its defaults. Unknown keys are ignored.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Options {
    pub total_steps: u32,
    pub max_splats: u32,
    pub seed: u64,
    /// Sparse points that may seed the splats; 0 keeps all, unfiltered.
    pub max_init_seeds: u32,
    /// Seeds start as spheres instead of discs lying in their surface.
    pub sphere_init: bool,
    /// Keep every Nth view out of training, for [`Session::evaluate`]; 0 disables.
    pub holdout_every: u32,
    /// Coarse-to-fine levels as `FACTOR:FRACTION` pairs, e.g. `4:0.15,2:0.4`.
    pub resolution_schedule: String,
    /// Coarsest level at which growth may run.
    pub resolution_growth_factor: u32,
    /// Pixels one step may train; larger views train native-resolution patches. 0: whole views.
    pub patch_pixels: u64,
    pub hard_view_fraction: f32,
    pub post_growth_keep: f32,
    /// Grow up to `max_splats`, then prune back to this many; 0 disables.
    pub target_splats: u32,
    pub selective_adam: bool,
    pub morton_reorder: bool,
    pub grid_balance: bool,
    pub bwd_pixel_stride: u32,
    pub pose_lr: f32,
    pub growth_start_iter: u32,
    pub min_scale_factor: f32,
    /// Steps between PSNR samples; 0 disables them.
    pub metric_every: u32,
    /// Steps between loss readbacks, each of which waits for the GPU.
    pub loss_every: u32,
    /// Photos kept on the GPU between visits, in MiB.
    pub gpu_cache_mib: u64,
    /// World down for the seed guard; estimated from the cameras when absent.
    pub down: Option<[f32; 3]>,
    /// Overrides of single policy fields ([`Config`]), e.g. `{"exposure_version": 4}`.
    pub policy: serde_json::Map<String, serde_json::Value>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            total_steps: 10_000,
            max_splats: 1_000_000,
            seed: 42,
            max_init_seeds: 1_500_000,
            sphere_init: false,
            holdout_every: 0,
            resolution_schedule: String::new(),
            resolution_growth_factor: 2,
            patch_pixels: 0,
            hard_view_fraction: 0.,
            post_growth_keep: 1.,
            target_splats: 0,
            selective_adam: true,
            morton_reorder: true,
            grid_balance: true,
            bwd_pixel_stride: 1,
            pose_lr: 0.,
            growth_start_iter: 0,
            min_scale_factor: 0.1,
            metric_every: 100,
            loss_every: 10,
            gpu_cache_mib: 512,
            down: None,
            policy: Default::default(),
        }
    }
}

impl Options {
    /// Seeds to load for this run: the desktop's limit, and for small caps (which the
    /// desktop refuses) at most three quarters of the cap so growth still has room.
    pub fn seed_limit(&self) -> usize {
        if self.max_init_seeds == 0 {
            return 0;
        }
        let cap = self.max_splats as usize;
        (self.max_init_seeds as usize).min((cap / 2).max(200_000)).min((cap / 4 * 3).max(3))
    }

    fn config(&self, views: usize) -> Result<Config> {
        ensure!(self.total_steps >= 1 && self.max_splats >= 3, "Training needs at least 1 step and 3 splats");
        ensure!((0. ..=1.).contains(&self.hard_view_fraction), "hard_view_fraction must be in 0..=1");
        ensure!((1..=2).contains(&self.bwd_pixel_stride), "bwd_pixel_stride must be 1 or 2");
        let mut config = Config::fresh(self.total_steps);
        config.max_splats = self.max_splats;
        config.growth_start_iter = self.growth_start_iter;
        if let Some(v) = self.policy.get("growth_warmup_epochs").and_then(|v| v.as_f64()) {
            config.growth_warmup_epochs = v as f32;
        }
        schedule::configure_balanced(&mut config, views);
        config.min_scale_factor = self.min_scale_factor;
        if let Some(down) = self.down.map(glam::Vec3::from_array).filter(|d| d.is_finite() && d.length_squared() > 1e-6) {
            config.seed_guard_down = Some(down.normalize().to_array());
        }
        if !self.policy.is_empty() {
            let mut json = serde_json::to_value(&config)?;
            let fields = json.as_object_mut().context("policy is a JSON object")?;
            for (key, value) in &self.policy {
                ensure!(fields.contains_key(key), "Unknown training policy field {key}");
                fields.insert(key.clone(), value.clone());
            }
            config = serde_json::from_value(json).context("Invalid training policy")?;
        }
        config.validate_training_policy()?;
        Ok(config)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    /// Before the first refinement.
    Warmup,
    Growth,
    /// Growth is over; the remaining schedule settles the splats.
    Settle,
    /// The short finish after growth saturated.
    Polish,
    Done,
}

#[derive(Debug, Serialize)]
pub struct StepReport {
    pub step: u32,
    /// Last step of this run; earlier than the target once growth saturates.
    pub total: u32,
    pub phase: Phase,
    pub num_splats: u32,
    pub view_index: usize,
    /// The photo was trained at `1/shrink` of its size.
    pub shrink: u32,
    /// The newest loss read back (see `Options::loss_every`), usually that of the step before.
    pub loss: f32,
    /// The newest PSNR sample of a training view.
    pub psnr: Option<f64>,
    pub step_ms: f64,
    pub refine: Option<RefineStats>,
    /// The newest measurement, one step after it was made.
    pub cloud: Option<CloudStats>,
    pub grid: Option<GridBalanceSummary>,
    pub saturation: Option<saturation::Event>,
}

pub struct Session {
    pub options: Options,
    pub config: Config,
    pub views: Vec<View>,
    pub held_out: Vec<View>,
    device: Device,
    trainer: Trainer,
    /// Empty only while a step owns the splats, or after one failed.
    splats: Option<Splats>,
    bounds: BoundingBox,
    levels: Vec<(u32, u32)>,
    patches: Option<PatchPlan>,
    photos: GpuPhotos,
    copies: DiskCopies,
    visits: Vec<u32>,
    epoch: u64,
    order: Vec<usize>,
    view_losses: Vec<f32>,
    samples: Samples,
    /// The loss of the step before one that reports it.
    next_loss: Option<Later<Result<f32>>>,
    next_cloud: Option<Later<Option<CloudStats>>>,
    cleaned: bool,
    post_pruned: bool,
    distill_stage: u8,
    distill_stage2_step: u32,
    loss: f32,
    psnr: Option<f64>,
}

/// Small per-step samples of the photos trained, read back together.
#[derive(Default)]
struct Samples {
    losses: Vec<(usize, Tensor<1>)>,
    cells: Vec<(usize, Tensor<1>)>,
    /// Of the last full batch: photos and values of `losses`, then of `cells`.
    coming: Option<Later<[Option<(Vec<usize>, Vec<f32>)>; 2]>>,
}

impl Samples {
    /// Small enough to concatenate within a browser's storage-buffer limit.
    const BATCH: usize = 8;

    fn full(&self) -> bool { self.losses.len().max(self.cells.len()) >= Self::BATCH }

    async fn send(&mut self) {
        let read = |batch: &mut Vec<(usize, Tensor<1>)>| {
            let (views, tensors): (Vec<usize>, Vec<Tensor<1>>) = batch.drain(..).unzip();
            let values = (!tensors.is_empty()).then(|| Tensor::cat(tensors, 0));
            async move { Some((views, values?.into_data_async().await.ok()?.try_into_vec::<f32>().ok()?)) }
        };
        let (losses, cells) = (read(&mut self.losses), read(&mut self.cells));
        self.coming = Some(Later::start(async move {
            let (losses, cells) = futures_lite::future::zip(losses, cells).await;
            [losses, cells]
        }).await);
    }
}

impl Session {
    pub fn new(device: Device, mut data: Dataset, options: Options) -> Result<Self> {
        ensure!(!data.views.is_empty(), "Dataset has no views");
        let seeds = data.xyz.len() / 3;
        ensure!(seeds >= 3, "Dataset has no seed points");
        ensure!(seeds <= options.max_splats as usize, "{seeds} seeds exceed the cap of {} splats", options.max_splats);
        let held_out = super::holdout::split(&mut data.views, options.holdout_every);
        ensure!(!data.views.is_empty(), "holdout_every {} leaves no training views", options.holdout_every);
        let config = options.config(data.views.len())?;
        device.seed(options.seed);

        let mut levels = Vec::new();
        for (factor, end) in crate::config::training::resolution_schedule(&options.resolution_schedule)? {
            levels.push((factor, (end * options.total_steps as f32) as u32));
        }

        let mut trainer = Trainer::new(config.clone(), options.seed, init::bounds_from_pos(0.8, &data.xyz), &data.views);
        // The guard reads the unedited cloud: an edit decides where training starts,
        // not where the scene may be.
        let unedited = data.unedited_xyz.as_deref().unwrap_or(&data.xyz);
        if config.seed_guard {
            let down = config.seed_guard_down.map(glam::Vec3::from_array);
            trainer.seed_guard = SeedDepth::build_with_down(unedited, &trainer.view_cams, down);
            if trainer.seed_guard.as_ref().is_none_or(|d| d.down.is_none()) {
                log::warn!("seed guard: world down is unknown; ground protection is inactive");
            }
        }
        if config.near_prune > 0. || config.max_angle > 0. || config.end_cleanup > 0. {
            trainer.near_cameras = NearCameras::build(unedited, &trainer.view_cams);
        }
        trainer.metric_every = options.metric_every;
        trainer.selective_adam = options.selective_adam;
        trainer.bwd_pixel_stride = options.bwd_pixel_stride;
        trainer.morton_reorder = options.morton_reorder;
        trainer.pose_lr = options.pose_lr;
        if config.exposure_compensation && config.exposure_version >= 3 {
            let estimate = super::exposure_init::estimate(&data.observations, &data.views)?;
            trainer.exposure_v2.seed(&data.views, &estimate.ev);
        }
        let splats = init::initialize(&data, &device, !options.sphere_init);

        let patches = PatchPlan::new(options.patch_pixels, options.seed)
            .filter(|p| data.views.iter().any(|v| p.size(v.width, v.height).is_some()));
        if options.grid_balance && patches.is_none() {
            let names: Vec<String> = data.views.iter().map(|v| v.name.clone()).collect();
            trainer.grid_balance = Some(GridBalance::new(&names));
        }
        let n = data.views.len();
        Ok(Self {
            copies: DiskCopies::new(n, data.views.iter().chain(&held_out)),
            bounds: init::bounds_from_pos(0.9, &data.xyz),
            photos: GpuPhotos::new(n, if patches.is_some() { 0 } else { options.gpu_cache_mib << 20 }),
            distill_stage: if options.target_splats == 0 { 2 } else { 0 },
            distill_stage2_step: u32::MAX,
            options,
            config,
            views: data.views,
            held_out,
            device,
            trainer,
            splats: Some(splats),
            levels,
            patches,
            visits: vec![0; n],
            epoch: u64::MAX,
            order: Vec::new(),
            view_losses: vec![f32::NAN; n],
            samples: Samples::default(),
            next_loss: None,
            next_cloud: None,
            cleaned: false,
            post_pruned: false,
            loss: f32::NAN,
            psnr: None,
        })
    }

    pub fn splats(&self) -> Result<&Splats> {
        self.splats.as_ref().context("Training stopped after an error")
    }

    pub fn bounds(&self) -> &BoundingBox {
        &self.bounds
    }

    pub fn step_count(&self) -> u32 {
        self.trainer.step_count
    }

    /// The step this run ends at: the target, or earlier once growth has saturated.
    pub fn run_end(&self) -> u32 {
        self.trainer.saturation.run_end(self.options.total_steps)
    }

    pub fn finished(&self) -> bool {
        self.step_count() >= self.run_end()
    }

    fn growth_over(&self) -> bool {
        self.trainer.saturation.saturated() || self.step_count() >= self.config.growth_stop_iter
    }

    pub fn phase(&self) -> Phase {
        let step = self.step_count();
        if self.finished() {
            Phase::Done
        } else if self.trainer.saturation.saturated() {
            Phase::Polish
        } else if step >= self.config.growth_stop_iter {
            Phase::Settle
        } else if step >= self.config.growth_start_iter {
            Phase::Growth
        } else {
            Phase::Warmup
        }
    }

    /// Renders made while this is alive project splats the way training does.
    pub(crate) fn projection(&self) -> ProjectionOverride {
        ProjectionOverride::set(Some(self.config.projection))
    }

    /// `image`, a whole-frame render of `view`, in the exposure learned for that photo.
    pub fn exposure_corrected(&self, image: Tensor<3>, view: &View) -> Tensor<3> {
        self.trainer.exposure_corrected(image, view)
    }

    /// The view this step trains, and its photo on the GPU.
    fn next_view(&mut self, i: usize, factor: u32) -> Result<(View, Tensor<2, Int>)> {
        let ready = self.trainer.ready.take().filter(|r| r.index == i && r.factor == factor);
        if let Some(kept) = self.photos.get(i, factor) {
            return Ok(kept.clone());
        }
        let (mut view, ready) = match ready {
            Some(r) => (r.view, Some(r.photo)),
            None => {
                let (view, shrink) = self.copies.source(&self.views, i, factor);
                (view.scaled(shrink)?, None)
            }
        };
        if let Some(plan) = &self.patches
            && let Some(patch) = plan.place(&view, i, self.visits[i])?
        {
            view = patch;
        }
        let photo = match ready {
            Some(photo) => photo,
            None => Tensor::<2, Int>::from_data(view.packed_data()?, &self.device),
        };
        if !self.photos.keep(i, factor, &view, &photo) {
            self.copies.keep(i, factor, &view);
        }
        Ok((view, photo))
    }

    /// The photo of the step after this one, unless it is on the GPU already or depends on what this
    /// step finds out: the order of the next epoch does. Patches are cut out when they are due.
    fn upcoming(&self) -> Option<Upcoming> {
        let next = self.trainer.step_count + 1;
        if self.patches.is_some() || next as usize % self.views.len() == 0 {
            return None;
        }
        let (index, factor) = (self.order[next as usize % self.views.len()], self.factor_at(next));
        self.photos.get(index, factor).is_none().then(|| {
            let (view, shrink) = self.copies.source(&self.views, index, factor);
            Upcoming { index, factor, view: view.clone(), shrink }
        })
    }

    /// Photos are trained at `1/factor` resolution at that step.
    fn factor_at(&self, step: u32) -> u32 {
        self.levels.iter().find(|(_, end)| step < *end).map_or(1, |(f, _)| *f)
    }

    fn view_order(&self, epoch: u64, n: usize) -> Vec<usize> {
        let (seed, hard) = (self.options.seed, self.options.hard_view_fraction);
        if hard <= 0. || epoch == 0 {
            return order(seed, epoch, n);
        }
        let grid = self.trainer.grid_balance.as_ref()
            .and_then(|g| g.view_sampling_scores(self.trainer.step_count, self.config.growth_stop_iter));
        order_weighted(seed, epoch, n, grid.as_deref().unwrap_or(&self.view_losses), &self.visits, hard)
    }

    async fn settle_samples(&mut self) {
        let Some(coming) = self.samples.coming.take() else { return };
        let [losses, cells] = coming.get().await;
        if let Some((views, values)) = losses {
            for (view, value) in views.into_iter().zip(values).filter(|(_, v)| v.is_finite()) {
                self.view_losses[view] = value;
            }
        }
        if let (Some((views, values)), Some(grid)) = (cells, self.trainer.grid_balance.as_mut()) {
            grid.observe_batch(&views, &values);
        }
    }

    /// One training step with everything the desktop loop does after it.
    pub async fn step(&mut self) -> Result<StepReport> {
        ensure!(!self.finished(), "Training is complete");
        let tick = Instant::now();
        let _projection = self.projection();
        let n = self.views.len();
        let epoch = self.trainer.step_count as u64 / n as u64;
        if epoch != self.epoch {
            self.order = self.view_order(epoch, n);
            self.epoch = epoch;
        }
        let offset = self.trainer.step_count as usize % n;
        let i = self.order[offset];
        let factor = self.factor_at(self.trainer.step_count);
        let coarse = factor > 1 && factor > self.options.resolution_growth_factor;
        let (view, photo) = self.next_view(i, factor)?;
        self.trainer.upcoming = self.upcoming();
        let splats = self.splats.take().context("Training stopped after an error")?;
        let (splats, loss) = self.trainer.step(&view, splats, Some(photo)).await?;
        let mut splats = self.trainer.settle(splats).await;
        self.visits[i] += 1;

        let step = self.trainer.step_count;
        let target = self.options.total_steps;
        self.settle_samples().await;
        if self.options.hard_view_fraction > 0. {
            self.samples.losses.push((i, loss.clone()));
        }
        self.samples.cells.extend(self.trainer.last_grid_sample.take());
        if self.samples.full() || offset + 1 == n {
            self.samples.send().await;
            // The next epoch's order and a refinement use them.
            if offset + 1 == n || schedule::refine_due(step, &self.config) {
                self.settle_samples().await;
            }
        }
        if step % self.config.refine_every.max(1) == 0 {
            self.trainer.exposure_v2.anchor_veils().await;
        }
        let mut measure_cloud = step == 1 || step % 500 == 0;
        let (mut refine, mut saturated) = (None, None);
        if schedule::refine_due(step, &self.config) && !coarse && !self.trainer.saturation.saturated()
            && (self.options.target_splats == 0 || self.distill_stage == 0)
        {
            measure_cloud = true;
            let (next, stats) = self.trainer.refine(step, splats).await;
            splats = next;
            if schedule::growth_due(step, &self.config) {
                let sample = saturation::Sample {
                    step, before: stats.before, after: stats.total_splats, split: stats.num_added, budget: stats.split_budget,
                };
                if self.factor_at(step) > 1 {
                    // Small photos have nothing left to grow by: go on with the full ones now.
                    if self.trainer.saturation.observe_small(&self.config, sample) {
                        self.levels.clear();
                    }
                } else {
                    let late = self.trainer.late_anneal();
                    saturated = self.trainer.saturation.observe_for_views(&self.config, sample, late, target, n);
                }
            }
            refine = Some(stats);
        }
        if self.factor_at(step) < factor {
            self.trainer.saturation.sharpen(step);
        }
        if self.config.end_cleanup > 0. && !self.cleaned && !coarse && self.growth_over() {
            self.cleaned = true;
            splats = self.trainer.cleanup(step, splats).await.0;
        }
        // Grow, then distill to `target_splats`: half way when growth ends, the rest a
        // quarter into the polish.
        if self.options.target_splats > 0 && !coarse && step as usize >= n {
            let (goal, count) = (self.options.target_splats, splats.num_splats());
            if self.distill_stage == 0 && self.growth_over() {
                self.distill_stage = 1;
                self.distill_stage2_step = step.saturating_add(self.run_end().saturating_sub(step) / 4);
                if count > goal {
                    splats = self.trainer.distill_to_target(step, splats, (count + goal).div_ceil(2)).await.0;
                    measure_cloud = true;
                }
            } else if self.distill_stage == 1 && step >= self.distill_stage2_step {
                self.distill_stage = 2;
                if count > goal {
                    splats = self.trainer.distill_to_target(step, splats, goal).await.0;
                    measure_cloud = true;
                }
            }
        }
        if self.options.target_splats == 0 && self.options.post_growth_keep < 1. && !self.post_pruned
            && !coarse && step as usize >= n && self.growth_over()
        {
            self.post_pruned = true;
            splats = self.trainer.post_growth_prune(step, splats, self.options.post_growth_keep).await.0;
            measure_cloud = true;
        }
        if let (Some(image), Some(photo)) = (self.trainer.metric_image.take(), self.trainer.metric_gt.take()) {
            self.psnr = Some(crate::objective::metrics::psnr_on_device(image, photo).await?);
        }

        let last = step == self.run_end();
        let every = self.options.loss_every.max(1);
        let earlier = self.next_loss.take();
        if step == 1 || last || step % every == 0 {
            self.loss = match earlier {
                Some(loss) if !last => loss.get().await?,
                _ => loss.clone().into_scalar_async::<f32>().await?,
            };
            ensure!(self.loss.is_finite(), "Non-finite training loss");
        }
        if (step + 1) % every == 0 && !last {
            self.next_loss = Some(Later::start(async move { Ok(loss.into_scalar_async::<f32>().await?) }).await);
        }
        let mut cloud = match self.next_cloud.take() {
            Some(cloud) => cloud.get().await,
            None => None,
        };
        if measure_cloud || last {
            let next = super::cloud_stats::sample(&splats, step).await;
            if last { cloud = next.get().await } else { self.next_cloud = Some(next) }
        }
        let grid = (measure_cloud || last).then_some(self.trainer.grid_balance.as_ref()).flatten()
            .and_then(|g| g.summary(step, self.config.growth_stop_iter));
        let num_splats = splats.num_splats();
        self.splats = Some(splats);
        Ok(StepReport {
            step,
            total: self.run_end(),
            phase: self.phase(),
            num_splats,
            view_index: i,
            shrink: factor,
            loss: self.loss,
            psnr: self.psnr,
            step_ms: tick.elapsed().as_secs_f64() * 1000.,
            refine,
            cloud,
            grid,
            saturation: saturated,
        })
    }

    /// Held-out scores and, for the gap between them, as many evenly spread training views.
    pub async fn evaluate(&self) -> Result<serde_json::Value> {
        ensure!(!self.held_out.is_empty(), "No views were held out (holdout_every)");
        let _projection = self.projection();
        let splats = self.splats()?;
        let held: Vec<&View> = self.held_out.iter().collect();
        let stride = (self.views.len() / held.len()).max(1);
        let seen: Vec<&View> = self.views.iter().step_by(stride).take(held.len()).collect();
        let corrected = |image, view: &View| self.trainer.exposure_corrected(image, view);
        let held = super::holdout::score(splats, &held, corrected).await?;
        let seen = super::holdout::score(splats, &seen, corrected).await?;
        let summary = |rows: &[serde_json::Value]| serde_json::json!({
            "views": rows.len(),
            "psnr": super::holdout::mean(rows, "psnr"),
            "psnr_aligned": super::holdout::mean(rows, "psnr_aligned"),
            "ssim_aligned": super::holdout::mean(rows, "ssim_aligned"),
        });
        Ok(serde_json::json!({
            "step": self.step_count(),
            "splats": splats.num_splats(),
            "held_out": summary(&held),
            "training": summary(&seen),
            "held_out_views": held,
            "training_views": seen,
        }))
    }
}
