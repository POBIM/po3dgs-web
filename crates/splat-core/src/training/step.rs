use crate::objective::loss::{ImageLossConfig, image_loss_partials, image_loss_partials_and_growth, kept_weights};
use crate::rendering::{Splats, backward::burn_glue::render_splats_with_tiles};
use crate::{
    dataset::View,
    optimization::adam::{AdamScaled, AdamState},
    refinement::statistics::RefineRecord,
};
use anyhow::Result;
use burn::{
    module::{Module, Param},
    tensor::{Gradients, Int, Tensor},
};
use rand::{RngExt, SeedableRng};

use crate::optimization::{SplatOptim, adam16::ColorGrad};
pub use crate::{config::Config, training::state::Trainer};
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
#[allow(clippy::too_many_arguments)]
fn step_param_compact<const D: usize>(
    adam: &AdamScaled,
    lr: f64,
    p: Param<Tensor<D>>,
    state: &mut AdamState<D>,
    grads: &mut Gradients,
    compact_from_global: &Tensor<1, Int>,
    visible: Option<&Tensor<1>>,
    color: Option<&ColorGrad>,
) -> Param<Tensor<D>> {
    p.map(|t| {
        let grad = t
            .grad_remove(grads)
            .expect("Missing trainable parameter gradient");
        let inv = compact_from_global.clone();
        Tensor::from_inner(adam.step_compact_color(lr, t.inner(), grad, inv, visible, color, state)).require_grad()
    })
}
const ENTROPY_RAMP_STEPS: u32 = 1000;
const ENTROPY_POLISH_SCALE: f32 = 0.40;

/// Effective ShorterSplatting ray alpha-blending entropy weight at `step`:
/// - `0.0` when disabled or during initial warmup (`step < config.growth_start_iter`)
///   so initial seed geometry forms freely without collapsing early seeds.
/// - Linear ramp from `0` to `config.entropy_weight` over 1,000 steps after warmup.
/// - Tapered to `0.25 * config.entropy_weight` during post-saturation `polishing`
///   to preserve surface crispness without over-hardening delicate edges.
pub(crate) fn effective_entropy_weight(step: u32, config: &Config, polishing: bool) -> f32 {
    let base = config.entropy_weight;
    if !(base.is_finite() && base > 0.0) || step < config.growth_start_iter {
        return 0.0;
    }
    let elapsed = step - config.growth_start_iter;
    let ramp = if elapsed >= ENTROPY_RAMP_STEPS {
        1.0
    } else {
        elapsed as f32 / ENTROPY_RAMP_STEPS as f32
    };
    let polish_scale = if polishing || step >= config.growth_stop_iter {
        ENTROPY_POLISH_SCALE
    } else {
        1.0
    };
    base * ramp * polish_scale
}

/// Effective per-step GPU thin-axis flattening rate:
/// - `0.0` when disabled or before `growth_start_iter`.
/// - Linear ramp over 1,000 steps after warmup.
/// - Tapered to `0.25×` during polish so final detail converges smoothly.
pub(crate) fn effective_flatness_rate(step: u32, config: &Config, polishing: bool) -> f32 {
    let base = config.flatness_rate;
    if !(base.is_finite() && base > 0.0) || step < config.growth_start_iter {
        return 0.0;
    }
    let elapsed = step - config.growth_start_iter;
    let ramp = if elapsed >= ENTROPY_RAMP_STEPS {
        1.0
    } else {
        elapsed as f32 / ENTROPY_RAMP_STEPS as f32
    };
    let polish_scale = if polishing || step >= config.growth_stop_iter {
        0.25
    } else {
        1.0
    };
    base * ramp * polish_scale
}

/// Effective MCMC position perturbation weight at `step`:
/// - `config.mean_noise_weight` during active growth so low-opacity splats can explore.
/// - `0.0` once growth stops (`step >= growth_stop_iter`) or saturation `polishing` begins,
///   stopping position jitter so converged surfaces settle cleanly.
pub(crate) fn effective_mean_noise_weight(step: u32, config: &Config, polishing: bool) -> f32 {
    let base = config.mean_noise_weight;
    if !(base.is_finite() && base > 0.0) || polishing || step >= config.growth_stop_iter {
        return 0.0;
    }
    base
}

/// Effective RGB edge/gradient loss weight at `step`:
/// - `base` (`0.05`) during active growth so edges sharpen without inducing floaters.
/// - Boosted `2×` (up to `0.25`) once growth ends (`step >= growth_stop_iter` or `polishing`)
///   so frozen surfaces extract maximum crispness on edges, text, and foliage.
pub(crate) fn effective_gradient_loss_weight(step: u32, config: &Config, polishing: bool) -> f32 {
    let base = config.gradient_loss_weight;
    if !(base.is_finite() && base > 0.0) {
        return 0.0;
    }
    if polishing || step >= config.growth_stop_iter {
        (base * 2.0).min(0.25).max(base)
    } else {
        base
    }
}

/// `POSPLATS_SH_COLOR_GRADS=0` stores the full SH coefficient gradient again.
fn sh_color_grads() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("POSPLATS_SH_COLOR_GRADS").as_deref() != Ok("0"))
}
enum StepOutcome {
    Done(Splats, Tensor<1>),
    /// The speculative counts were too small; nothing was updated.
    Overflow(Splats),
}
impl Trainer {
    /// Unscaled position learning rate for the current step. On a continued run
    /// past `total_train_iters` with `continue_lr_span`, warm-restarts from
    /// `0.25 * lr_mean` down to `lr_mean_end` across the new span so newly split
    /// splats can actually move onto surfaces instead of freezing at `lr_mean_end`.
    pub(crate) fn effective_lr_mean(&self) -> f64 {
        if let Some((start, target)) = self.continue_lr_span
            && self.step_count > start
        {
            let span = target.saturating_sub(start).max(1) as f64;
            let t = ((self.step_count - start) as f64 / span).clamp(0.0, 1.0);
            let restart = (self.config.lr_mean * 0.25).max(self.config.lr_mean_end);
            return restart * (self.config.lr_mean_end / restart).powf(t);
        }
        self.config.lr_mean
            * self
                .lr_mean_decay
                .powi(self.step_count.min(self.config.total_train_iters) as i32 - 1)
    }

    /// Learning-rate factor for opacity and color: 1 until `growth_stop_iter`
    /// (clamped to `[50%, 75%]` of `total_train_iters`), then geometric down to
    /// `late_lr_anneal` at the last step. Keeping full color/opacity LR through
    /// active growth lets newly split detail splats converge sharply before the
    /// final cleanup and polish phase. A polish after growth saturated reaches
    /// `late_lr_anneal` at its own end instead.
    pub(crate) fn late_anneal(&self) -> f64 {
        let end = self.config.late_lr_anneal;
        if let Some(factor) = self.saturation.late_lr(self.step_count, end as f64) {
            return factor;
        }
        if let Some((start, target)) = self.continue_lr_span
            && self.step_count > start
            && end > 0.
        {
            let start_late = 0.7_f64.max(end as f64);
            let span = target.saturating_sub(start).max(1);
            let mid = start + span / 2;
            if self.step_count <= mid {
                return start_late;
            }
            let t = ((self.step_count - mid) as f64 / target.saturating_sub(mid).max(1) as f64).min(1.0);
            return start_late * ((end as f64) / start_late).powf(t);
        }
        let total = self.config.total_train_iters;
        let stop = self
            .config
            .growth_stop_iter
            .clamp(total / 2, (total as u64 * 3 / 4) as u32);
        if end <= 0. || self.step_count <= stop || total <= stop {
            return 1.;
        }
        let t = ((self.step_count - stop) as f64 / (total - stop) as f64).min(1.);
        (end as f64).powf(t)
    }

    /// Learning-rate factor for scale and rotation during post-growth / polish:
    /// - If saturation triggered, uses the saturation polish decay (`1.0 -> POLISH_LR_END`).
    /// - Otherwise, when `late_lr_anneal > 0`, decays geometrically (`1.0 -> POLISH_LR_END`)
    ///   across the post-growth phase (`growth_stop_iter -> total_train_iters`, or the second
    ///   half of a continued run) so frozen splats settle instead of stretching into needles.
    pub(crate) fn geometry_fixed_anneal(&self) -> f64 {
        if let Some(g) = self.saturation.geometry_lr(self.step_count) {
            return g;
        }
        let end = super::saturation::POLISH_LR_END;
        if self.config.late_lr_anneal <= 0. {
            return 1.;
        }
        if let Some((start, target)) = self.continue_lr_span
            && self.step_count > start
        {
            let span = target.saturating_sub(start).max(1);
            let mid = start + span / 2;
            if self.step_count <= mid {
                return 1.;
            }
            let t = ((self.step_count - mid) as f64 / target.saturating_sub(mid).max(1) as f64).min(1.0);
            return end.powf(t);
        }
        let total = self.config.total_train_iters;
        let stop = self
            .config
            .growth_stop_iter
            .clamp(total / 2, (total as u64 * 3 / 4) as u32);
        if self.step_count <= stop || total <= stop {
            return 1.;
        }
        let t = ((self.step_count - stop) as f64 / (total - stop) as f64).min(1.);
        end.powf(t)
    }
    /// One training step. The render guesses its visible / intersection
    /// counts from earlier steps instead of waiting for them (see
    /// [`crate::rendering::speculative`]); when a guess turns out too small
    /// nothing has been updated yet, and the step is redone on exact sizes.
    pub async fn step(
        &mut self,
        view: &View,
        splats: Splats,
        cached_gt: Option<Tensor<2, Int>>,
    ) -> Result<(Splats, Tensor<1>)> {
        let splats = match self.step_once(view, splats, cached_gt.clone(), false).await? {
            StepOutcome::Done(splats, loss) => return Ok((splats, loss)),
            StepOutcome::Overflow(splats) => splats,
        };
        match self.step_once(view, splats, cached_gt, true).await? {
            StepOutcome::Done(splats, loss) => Ok((splats, loss)),
            StepOutcome::Overflow(_) => unreachable!("an exact render cannot overflow"),
        }
    }
    /// Applies the pose gradient that is still on its way, if any.
    pub(crate) async fn settle_pose(&mut self) {
        if let Some(p) = self.pending_pose.take()
            && let Some(grad) = p.grad.get().await
        {
            self.pose_refiner.update(&p.view, &p.camera, grad, p.lr_rot, p.lr_trans);
        }
    }
    async fn step_once(
        &mut self,
        view: &View,
        splats: Splats,
        cached_gt: Option<Tensor<2, Int>>,
        exact: bool,
    ) -> Result<StepOutcome> {
        let count_token = crate::rendering::speculative::Token::new(exact);
        self.step_count += 1;
        let mut splats = splats.train();
        let device = splats.device();
        let inner = device.clone().inner();
        let scene_scale = self.bounds.median_size().max(1e-6);
        let base_lr_mean = self.effective_lr_mean();
        let sat_polish = self.saturation.geometry_lr(self.step_count);
        let fixed_scale = self.geometry_fixed_anneal();
        // Upload constants before rendering, then compute the scheduled LR on device.
        let (fixed, means) = self.lr_constants.get_or_insert_with(|| {
            let r = self.config.lr_rotation as f32;
            let s = self.config.lr_scale as f32;
            (
                Tensor::<1>::from_floats([0., 0., 0., r, r, r, r, s, s, s], &inner)
                    .reshape([1, 10]),
                Tensor::<1>::from_floats([1., 1., 1., 0., 0., 0., 0., 0., 0., 0.], &inner)
                    .reshape([1, 10]),
            )
        });
        let lr_mean = base_lr_mean * scene_scale as f64;
        // Polish after saturation or growth_stop_iter: position, scale and rotation settle
        // instead of drifting or stretching into needles.
        let lr_mean = lr_mean * sat_polish.unwrap_or(1.);
        let fixed = if fixed_scale < 1.0 {
            fixed.clone() * fixed_scale as f32
        } else {
            fixed.clone()
        };
        let lr_scaling = fixed + means.clone() * lr_mean as f32;
        let late = self.late_anneal();
        // Random streams are keyed by step so checkpoint resume needs no hidden GPU RNG state.
        let step_seed = self.seed ^ (self.step_count as u64).wrapping_mul(0x9e3779b97f4a7c15);
        inner.seed(step_seed);
        let mut rng = rand::rngs::StdRng::seed_from_u64(step_seed);
        let bg = glam::Vec3::from_array(std::array::from_fn(|_| {
            rng.random_range(
                -self.config.background_noise_strength..=self.config.background_noise_strength,
            )
            .max(0.)
        }));
        let gt: Tensor<2, Int> = match cached_gt {
            Some(gt) => gt,
            None => Tensor::from_data(view.packed_data()?, &inner),
        };
        let active_tiles = if self.masked_intersections && view.masked {
            let tile_mask = |view: &View| -> Result<Option<Tensor<1, Int>>> {
                let packed = view.packed_data()?;
                let words = packed
                    .as_slice::<i32>()
                    .map_err(|e| anyhow::anyhow!("{e:?}"))?;
                let tiles = crate::dataset::mask::active_render_tiles(
                    words, view.width as usize, view.height as usize,
                )?;
                let active = tiles.iter().filter(|v| **v != 0).count();
                // Fully active images use the original specialization.
                let tile_count = tiles.len();
                Ok((active < tile_count).then(|| Tensor::<1, Int>::from_data(
                    burn::tensor::TensorData::new(tiles, [tile_count]), &inner,
                )))
            };
            if view.patch.is_some() {
                // Patches move between visits: count this one's tiles, never cache them.
                tile_mask(view)?
            } else {
                let key = (view.name.clone(), view.width, view.height);
                if !self.tile_masks.contains_key(&key) {
                    let tensor = tile_mask(view)?;
                    self.tile_masks.insert(key.clone(), tensor);
                }
                self.tile_masks[&key].clone()
            }
        } else {
            None
        };
        // Coarse SH first: band d joins at step d * interval.
        let sh_limit = (self.config.sh_degree_interval > 0)
            .then(|| (self.step_count - 1) / self.config.sh_degree_interval);
        let sh_guard = crate::rendering::sh::ShEvalLimit::set(sh_limit);
        let sh_eval_coeffs = crate::rendering::sh::sh_coeffs_for_degree(
            crate::rendering::sh::sh_eval_degree(splats.sh_degree()));
        let polishing = self.saturation.polishing(self.step_count);
        let eff_entropy_w = effective_entropy_weight(self.step_count, &self.config, polishing);
        let entropy_track_guard =
            crate::rendering::backward::burn_glue::RayEntropyTrack::enable(eff_entropy_w > 0.0);
        // The two lenses of a frame share a pose, and may follow each other.
        if self.pending_pose.as_ref().is_some_and(|p| super::exposure::frame_key(&p.view) == super::exposure::frame_key(&view.name)) {
            self.settle_pose().await;
        }
        let active_camera = self.pose_refiner.camera_for(&view.name, &view.camera);
        // A browser cannot block on the GPU: the first render at a size awaits its counts.
        let counts = count_token.enter();
        let out = render_splats_with_tiles(
            splats.clone(),
            &active_camera,
            glam::uvec2(view.width, view.height),
            bg,
            crate::model::splats::RasterPass::Backward,
            active_tiles,
        )
        .await;
        drop(counts);
        drop(entropy_track_guard);
        drop(sh_guard);
        let v2 = self.config.exposure_compensation && self.config.exposure_version >= 2;
        let color_key = super::exposure::group(&view.name);
        let correction = if self.config.exposure_compensation && !v2 && color_key != self.color_reference {
            Some(self.color_corrections.entry(color_key.clone()).or_insert_with(|| super::exposure::Correction::new(&device)).params.clone())
        } else { None };
        let mut prediction = correction.as_ref().map_or_else(|| out.img.clone(), |p| super::exposure::apply(out.img.clone(), p.clone()));
        // v2: render -> vignetting -> exposure/colour -> loss.
        let frame_key = self.exposure_v2.key(&view.name);
        // A training patch belongs to its whole frame's lens and colour grid.
        let camera_key = super::exposure::camera_key(&view.name, view.lens_camera());
        let mut v2_params = None;
        let mut veil = None;
        let mut bilateral = None;
        if v2 {
            let (params, reg, frame, vignette) =
                self.exposure_v2.params(&frame_key, camera_key.as_deref(), &device);
            let geometry = super::exposure::view_geometry(view);
            // Version 4: then the light the lens adds on its own (flare, veiling glare).
            let params = match self.exposure_v2.veil_params(&frame_key, &device) {
                Some((applied, raw, reg)) => {
                    veil = Some((raw, reg));
                    super::exposure::join_row(params, applied)
                }
                None => params,
            };
            prediction = super::exposure::apply_v2(out.img.clone(), params, geometry);
            // Version 5: spatially-varying 3D bilateral grid after global EV settles.
            if self.step_count >= super::exposure::BG_START_STEP
                && let Some((grid, bg_reg)) = self.exposure_v2.bilateral_params(&frame_key, &device)
            {
                prediction = super::exposure::apply_bilateral(prediction, grid.clone(), view.frame());
                bilateral = Some((grid, bg_reg));
            }
            v2_params = Some((reg, frame, vignette));
        }
        // A sky-only patch has no pixel to score.
        if self.metric_every > 0
            && (self.step_count == 1 || self.step_count % self.metric_every == 0)
            && view.l1_norm > 0.
        {
            // Score the exposure-corrected prediction (same image evaluated by the loss).
            self.metric_image = Some(prediction.clone().inner());
            self.metric_gt = Some(gt.clone());
        }
        let eff_grad_w = effective_gradient_loss_weight(self.step_count, &self.config, polishing);
        let loss_cfg = ImageLossConfig {
            detail_weight: eff_grad_w / (3. * view.pairs).max(1.),
            alpha_weight: if view.has_sky { self.config.sky_alpha_weight } else { 0.0 },
            l1_weight: (1. - self.config.ssim_weight) * view.l1_norm,
            ssim_weight: -self.config.ssim_weight * view.ssim_norm,
            composite_bg: None,
            mask: view.masked,
            window_mask: view.masked,
        };
        // Structural error of the exposure-corrected render, from the same pass as the loss; the
        // render backward weights each splat's blend weight by it.
        self.last_grid_sample = None;
        let mut tile_loss_weights: Option<Tensor<2>> = None;
        let (partials, error_map) = if crate::training::growth::error_signal_due(&self.config, self.step_count) && !polishing {
            let (partials, raw) =
                image_loss_partials_and_growth(prediction, gt.clone(), loss_cfg, self.config.growth_edge_weight);
            let raw = raw.without_autodiff();
            let map = if let Some(gb) = self.grid_balance.as_ref() {
                let res = gb.reweight_error_map(&view.name, raw, self.step_count, self.config.growth_stop_iter);
                self.last_grid_sample = res.sample;
                tile_loss_weights = res.tile_loss_weights;
                res.error_map
            } else {
                raw
            };
            (partials, Some(map))
        } else {
            (image_loss_partials(prediction, gt.clone(), loss_cfg), None)
        };
        // Ray alpha-blending entropy weights: 0 on ignore (0) and empty-sky (64)
        // pixels, eff_entropy_w / valid_l1 on kept scene pixels (packed alpha >= 128).
        let entropy_weights = (eff_entropy_w > 0.0).then(|| {
            let per_pixel = eff_entropy_w * view.l1_norm / ((view.width as f32) * (view.height as f32));
            kept_weights(gt, per_pixel)
        });
        let mut loss = if let Some(tw) = tile_loss_weights {
            let [planes, tiles] = partials.dims();
            let tw = if planes > 3 {
                // The sky alpha and the detail term stay unweighted at 1.0.
                let ones = Tensor::<2>::ones([planes - 3, tiles], &inner);
                Tensor::cat(vec![tw.clone(), tw.clone(), tw, ones], 0)
            } else {
                tw
            };
            (partials * Tensor::from_inner(tw)).sum()
        } else {
            partials.sum()
        };
        if let Some(p) = &correction {
            loss = loss + p.clone().powi_scalar(2).mean() * 0.0001;
        }
        if let Some((reg, _, _)) = &v2_params {
            loss = loss + reg.clone();
        }
        if let Some((_, reg)) = &veil {
            loss = loss + reg.clone();
        }
        if let Some((_, reg)) = &bilateral {
            loss = loss + reg.clone();
        }
        let loss_value = loss.clone().inner();
        let kt = crate::telemetry::timing::host::kernel_mark_device(&inner, "k.loss_fwd", web_time::Instant::now());
        let compact = crate::rendering::backward::burn_glue::CompactParamGrads::enable(self.fused_adam);
        // The SH gradient travels as `v_color`; Adam rebuilds it per element.
        let sh_color = self.fused_adam && sh_color_grads() && splats.sh_degree() == 3
            && self.optim.as_ref().map_or_else(|| AdamScaled::new(1e-15).moments_16, |o| o.adam.moments_16);
        let color_guard = crate::rendering::backward::burn_glue::ShColorGrads::enable(sh_color);
        let error_guard = crate::rendering::backward::burn_glue::GrowthErrorMap::set(error_map.clone());
        let entropy_guard = crate::rendering::backward::burn_glue::EntropyWeights::set(entropy_weights);
        let in_polish = polishing || self.step_count >= self.config.growth_stop_iter;
        let bwd_sub_guard = crate::rendering::backward::burn_glue::BwdPixelSubsample::set(
            if in_polish { 1 } else { self.bwd_pixel_stride },
            self.step_count,
        );
        let pose_active = self.pose_lr > 0.0 && !in_polish && self.step_count >= self.pose_start_step;
        let pose_grad_guard =
            crate::rendering::backward::burn_glue::CameraPoseGradCapture::enable(pose_active);
        let mut grads = loss.backward();
        drop(pose_grad_guard);
        drop(bwd_sub_guard);
        drop(entropy_guard);
        drop(error_guard);
        drop(color_guard);
        drop(compact);
        crate::telemetry::timing::host::kernel_mark_device(&inner, "k.backward_all", kt);
        // The render sized its buffers from a guess; confirm it before any
        // state (exposure, refine stats, optimizer) changes.
        // They are known early in the render, so the GPU is still busy with the rest of this step
        // when they arrive. This thread meanwhile gets the next photo ready instead of only waiting.
        let grad = crate::gpu::later::Later::start(crate::rendering::backward::burn_glue::CameraPoseGradCapture::take_vec()).await;
        let upcoming = self.upcoming.take();
        let (merge_search, guard_search) = (self.merge_search.take(), self.guard_search.take());
        let until_refinement = super::schedule::next_refinement(self.step_count - 1, &self.config) - self.step_count;
        let (counts_fit, (ready, merge_search, guard_search)) = futures_lite::future::zip(count_token.verify(), async {
            let ready = upcoming.and_then(|next| next.load(&inner));
            // One step early, so that what is left over is nothing.
            let search = match merge_search {
                Some(search) => Some(search.advance(until_refinement.saturating_sub(1)).await),
                None => None,
            };
            let judging = match (guard_search, &self.seed_guard) {
                (Some(search), Some(guard)) => Some(search.advance(guard, until_refinement.saturating_sub(1)).await),
                _ => None,
            };
            (ready, search, judging)
        })
        .await;
        (self.merge_search, self.guard_search) = (merge_search, guard_search);
        if ready.is_some() {
            self.ready = ready;
        }
        if !counts_fit? {
            crate::rendering::backward::burn_glue::CameraPoseGradCapture::clear();
            self.step_count -= 1;
            return Ok(StepOutcome::Overflow(splats.valid()));
        }
        let kt = web_time::Instant::now();
        // By now the gradient of the step before has arrived.
        self.settle_pose().await;
        if pose_active {
            let decay = (base_lr_mean / self.config.lr_mean.max(1e-12)).clamp(0.05, 1.0);
            let lr_rot = f64::from(self.pose_lr) * decay;
            let lr_trans = lr_rot * f64::from(scene_scale) * 0.1;
            self.pending_pose = Some(super::state::PendingPose { view: view.name.clone(), camera: view.camera, lr_rot, lr_trans, grad });
        }
        if let Some(p) = correction {
            self.color_corrections.get_mut(&color_key).unwrap().update(p.grad_remove(&mut grads).expect("Missing exposure gradient"));
        }
        if let Some((_, frame, vignette)) = v2_params {
            self.exposure_v2.update_frame(&frame_key, frame.grad_remove(&mut grads).expect("Missing exposure gradient"));
            if let (Some(v), Some(key)) = (vignette, &camera_key) {
                self.exposure_v2.update_camera(key, v.grad_remove(&mut grads).expect("Missing vignette gradient"));
            }
        }
        if let Some((v, _)) = veil {
            self.exposure_v2.update_veil(&frame_key, v.grad_remove(&mut grads).expect("Missing veil gradient"));
        }
        if let Some((g, _)) = bilateral {
            self.exposure_v2.update_bilateral(&frame_key, g.grad_remove(&mut grads).expect("Missing bilateral grid gradient"));
        }
        let weight = out
            .refine_weight_holder
            .grad_remove(&mut grads)
            .expect("Missing refinement gradient")
            .without_autodiff();
        // A polish never refines again: it gathers no growth or pruning evidence.
        if !polishing {
            let n = splats.num_splats() as usize;
            let mut record = self.refine_record
                .take()
                .unwrap_or_else(|| RefineRecord::new(splats.num_splats(), &inner));
            // Each patch of a view is its own observation: a second patch in the same
            // window sees other pixels and must add its evidence too.
            let scored = crate::refinement::statistics::scored_key(&view.name, view.patch.as_ref().map(|p| (p.x, p.y)));
            let new_view = record.scored_views.insert(scored);
            if new_view {
                record.window_views += 1;
                let transforms_inner = splats.transforms.val().inner();
                if self.step_count < self.config.growth_stop_iter {
                    record.growth_views = Some(crate::refinement::fused_stats::observe_growth_fused(
                        record.growth_views.take(),
                        transforms_inner.clone(),
                        active_camera.position,
                        weight.clone(),
                        out.visible.clone(),
                        out.opacities.clone(),
                        self.config.consistent_growth,
                    ));
                }
                if self.step_count < super::schedule::refine_stop(&self.config) {
                    let gradient = splats.raw_opacities.val().grad(&grads)
                        .expect("Missing opacity evidence gradient").without_autodiff();
                    let inv = self.fused_adam.then(|| out.compact_from_global.clone());
                    record.weak_views = Some(crate::refinement::fused_stats::observe_weak_fused(
                        record.weak_views.take(),
                        transforms_inner,
                        active_camera.position,
                        out.opacities.clone(),
                        out.visible.clone(),
                        gradient,
                        inv,
                    ));
                }
            }
            let visible_views = record.visible_views.take().unwrap_or_else(|| Tensor::zeros([n], &inner));
            let max_vis_weight = record.max_vis_weight.take().unwrap_or_else(|| Tensor::zeros([n], &inner));
            let global_peak = match self.global_peak_weight.take() {
                Some(prev) if prev.dims() == [n] => prev,
                _ => Tensor::zeros([n], &inner),
            };
            let (rwn, rws, vv, vw, mss, mvw, gpw) = crate::refinement::fused_stats::gather_stats_fused(
                record.refine_weight_norm,
                record.refine_weight_sum,
                visible_views,
                record.vis_weight,
                record.max_screen_size,
                max_vis_weight,
                global_peak,
                weight,
                out.visible.clone(),
                // Screen size is a share of the frame: a patch's render divides by the
                // patch's width, so scale it back to the whole frame's.
                match view.patch {
                    Some(p) => out.max_radius * (view.width as f32 / p.full_width as f32),
                    None => out.max_radius,
                },
                out.peak_weight,
                new_view,
            );
            record.refine_weight_norm = rwn;
            record.refine_weight_sum = rws;
            record.visible_views = Some(vv);
            record.vis_weight = vw;
            record.max_screen_size = mss;
            record.max_vis_weight = Some(mvw);
            self.global_peak_weight = Some(gpw);
            self.refine_record = Some(record);
        }
        let kt = crate::telemetry::timing::host::kernel_mark_device(&inner, "k.refine_stats", kt);
        let optimizer = self.optim.get_or_insert_with(|| {
            let mut scales = vec![1.; 16];
            scales[1..].fill(1. / self.config.lr_coeffs_sh_scale);
            SplatOptim {
                adam: AdamScaled::new(1e-15),
                transforms: AdamState::new(None, false),
                sh_coeffs: AdamState::new(
                    Some(Tensor::<1>::from_floats(scales.as_slice(), &inner).reshape([1, 16, 1])),
                    true,
                ),
                opacities: AdamState::new(None, false),
            }
        });
        optimizer.transforms.scaling = Some(lr_scaling);
        let fused = self.fused_adam.then_some(&out.compact_from_global);
        let selective_vis = (self.fused_adam && self.selective_adam).then_some(&out.visible);
        splats = {
                // SH first: a `v_color` gradient is rebuilt from the means
                // the render projected, before their update below.
                let color = sh_color.then(|| ColorGrad {
                    means: splats.transforms.val().inner(),
                    camera: active_camera.position.to_array(),
                    eval_coeffs: sh_eval_coeffs,
                });
                splats.sh_coeffs = match fused {
                    Some(inv) => step_param_compact(
                        &optimizer.adam,
                        self.config.lr_coeffs_dc * late,
                        splats.sh_coeffs,
                        &mut optimizer.sh_coeffs,
                        &mut grads,
                        inv,
                        selective_vis,
                        color.as_ref(),
                    ),
                    None => step_param(
                        &optimizer.adam,
                        self.config.lr_coeffs_dc * late,
                        splats.sh_coeffs,
                        &mut optimizer.sh_coeffs,
                        &mut grads,
                    ),
                };
                drop(color);
                let _ = crate::telemetry::timing::host::kernel_mark_device(&inner, "k.adam_sh", kt);
                splats.transforms = match fused {
                    Some(inv) => step_param_compact(
                        &optimizer.adam,
                        1.,
                        splats.transforms,
                        &mut optimizer.transforms,
                        &mut grads,
                        inv,
                        selective_vis,
                        None,
                    ),
                    None => step_param(
                        &optimizer.adam,
                        1.,
                        splats.transforms,
                        &mut optimizer.transforms,
                        &mut grads,
                    ),
                };
                splats.raw_opacities = match fused {
                    Some(inv) => step_param_compact(
                        &optimizer.adam,
                        self.config.lr_opac * late,
                        splats.raw_opacities,
                        &mut optimizer.opacities,
                        &mut grads,
                        inv,
                        selective_vis,
                        None,
                    ),
                    None => step_param(
                        &optimizer.adam,
                        self.config.lr_opac * late,
                        splats.raw_opacities,
                        &mut optimizer.opacities,
                        &mut grads,
                    ),
                };
                splats
        };
        let kt = crate::telemetry::timing::host::kernel_mark_device(&inner, "k.adam", kt);
        let eff_flat_rate = effective_flatness_rate(self.step_count, &self.config, polishing);
        if eff_flat_rate > 0.0 {
            splats = crate::optimization::perturbation::flatten(
                splats,
                out.visible.clone(),
                eff_flat_rate,
            );
            crate::telemetry::timing::host::kernel_mark_device(&inner, "k.flatten", kt);
        }
        let eff_noise_w = effective_mean_noise_weight(self.step_count, &self.config, polishing);
        if eff_noise_w > 0.0 {
            splats = crate::optimization::perturbation::apply(
                splats,
                out.visible,
                lr_mean,
                scene_scale,
                eff_noise_w,
                step_seed,
                &inner,
            );
            crate::telemetry::timing::host::kernel_mark_device(&inner, "k.perturb", kt);
        }
        let splats = splats.valid();
        // Two thirds of the steps between refinements leave time enough for the search. It replaces
        // one that was not used because its refinement was skipped.
        let refinement = super::schedule::next_refinement(self.step_count, &self.config);
        if refinement - self.step_count == (self.config.refine_every * 2 / 3).max(1) && self.merge_due(refinement) {
            self.merge_search = Some(crate::refinement::merge::MergeSearch::start(&splats, self.config.merge_closer_than).await);
        }
        const GUARD_STEPS: u32 = 20;
        if self.config.seed_guard && self.seed_guard.is_some()
            && refinement - self.step_count == GUARD_STEPS.min(self.config.refine_every / 2).max(1)
            && refinement < super::schedule::refine_stop(&self.config)
        {
            self.guard_search = Some(crate::refinement::seed_guard::GuardSearch::start(&splats).await);
        }
        Ok(StepOutcome::Done(splats, loss_value))
    }
}

#[cfg(test)]
mod entropy_schedule_tests {
    use super::*;

    #[test]
    fn entropy_weight_schedule_warms_up_ramps_and_tapers_in_polish() {
        let mut config = Config::fresh(30_000);
        config.growth_start_iter = 500;
        config.entropy_weight = 0.001;

        // 0 during initial warmup.
        assert_eq!(effective_entropy_weight(0, &config, false), 0.0);
        assert_eq!(effective_entropy_weight(1, &config, false), 0.0);
        assert_eq!(effective_entropy_weight(499, &config, false), 0.0);
        // Smooth linear ramp over 1,000 steps starting at growth_start_iter.
        assert_eq!(effective_entropy_weight(500, &config, false), 0.0);
        assert!((effective_entropy_weight(750, &config, false) - 0.00025).abs() < 1e-8);
        assert!((effective_entropy_weight(1000, &config, false) - 0.0005).abs() < 1e-8);
        assert!((effective_entropy_weight(1500, &config, false) - 0.001).abs() < 1e-8);
        // Full weight during active growth.
        assert!((effective_entropy_weight(5000, &config, false) - 0.001).abs() < 1e-8);
        // Tapered to 0.40x during post-saturation polishing.
        assert!((effective_entropy_weight(12000, &config, true) - 0.0004).abs() < 1e-8);
        // 0 everywhere when disabled.
        config.entropy_weight = 0.0;
        assert_eq!(effective_entropy_weight(5000, &config, false), 0.0);
        assert_eq!(effective_entropy_weight(12000, &config, true), 0.0);
    }

    #[test]
    fn gradient_loss_weight_boosts_during_post_growth_and_polish() {
        let mut config = Config::fresh(30_000);
        assert!((effective_gradient_loss_weight(1000, &config, false) - 0.05).abs() < 1e-8);
        assert!((effective_gradient_loss_weight(22_499, &config, false) - 0.05).abs() < 1e-8);
        assert!((effective_gradient_loss_weight(22_500, &config, false) - 0.10).abs() < 1e-8);
        assert!((effective_gradient_loss_weight(10_000, &config, true) - 0.10).abs() < 1e-8);
        config.gradient_loss_weight = 0.0;
        assert_eq!(effective_gradient_loss_weight(25_000, &config, true), 0.0);
    }

    #[test]
    fn continue_lr_warm_restart_lifts_and_decays_smoothly() {
        let config = Config::fresh(30_000);
        let bounds = crate::model::bounds::BoundingBox::from_min_max(glam::Vec3::ZERO, glam::Vec3::ONE);
        let mut trainer = Trainer::new(config.clone(), 42, bounds, &[]);
        trainer.step_count = 30_001;
        // Without continue warm-restart, lr_mean stays pinned at lr_mean_end.
        assert!((trainer.effective_lr_mean() - config.lr_mean_end).abs() < 1e-10);
        assert!((trainer.late_anneal() - 0.3).abs() < 1e-6);
        // With continue warm-restart (30_000 -> 50_000), lr_mean lifts to 0.25× and decays smoothly.
        trainer.continue_lr_span = Some((30_000, 50_000));
        let start_lr = trainer.effective_lr_mean();
        assert!((start_lr - config.lr_mean * 0.25).abs() < 1e-8);
        assert!((trainer.late_anneal() - 0.7).abs() < 1e-6);
        trainer.step_count = 40_000;
        let mid_lr = trainer.effective_lr_mean();
        assert!(mid_lr < start_lr && mid_lr > config.lr_mean_end);
        assert!((trainer.late_anneal() - 0.7).abs() < 1e-6);
        trainer.step_count = 50_000;
        assert!((trainer.effective_lr_mean() - config.lr_mean_end).abs() < 1e-10);
        assert!((trainer.late_anneal() - 0.3).abs() < 1e-6);
    }

    #[test]
    fn mcmc_noise_and_geometry_lr_settle_during_post_growth_and_polish() {
        let config = Config::fresh(30_000);
        // Active growth: full MCMC noise.
        assert_eq!(effective_mean_noise_weight(10_000, &config, false), config.mean_noise_weight);
        assert_eq!(effective_mean_noise_weight(22_499, &config, false), config.mean_noise_weight);
        // Post-growth and saturation polish: noise drops to 0.
        assert_eq!(effective_mean_noise_weight(22_500, &config, false), 0.0);
        assert_eq!(effective_mean_noise_weight(15_000, &config, true), 0.0);
        // Entropy also tapers during post-growth.
        assert!((effective_entropy_weight(22_500, &config, false) - config.entropy_weight * 0.40).abs() < 1e-8);

        // Scale/rotation LR stays 1.0 during growth and decays geometrically to 0.1 post-growth.
        let bounds = crate::model::bounds::BoundingBox::from_min_max(glam::Vec3::ZERO, glam::Vec3::ONE);
        let mut trainer = Trainer::new(config, 42, bounds, &[]);
        trainer.step_count = 22_500;
        assert!((trainer.geometry_fixed_anneal() - 1.0).abs() < 1e-12);
        trainer.step_count = 26_250;
        assert!((trainer.geometry_fixed_anneal() - crate::training::saturation::POLISH_LR_END.sqrt()).abs() < 1e-12);
        trainer.step_count = 30_000;
        assert!((trainer.geometry_fixed_anneal() - crate::training::saturation::POLISH_LR_END).abs() < 1e-12);
    }
}
