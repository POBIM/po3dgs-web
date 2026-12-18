//! The desktop trainer's policy (`posplats` v8), unchanged.
use serde::{Deserialize, Serialize};

/// Parsed `--resolution-schedule`: `(factor, end fraction)`, fractions rising.
pub fn resolution_schedule(spec: &str) -> anyhow::Result<Vec<(u32, f32)>> {
    let mut levels: Vec<(u32, f32)> = Vec::new();
    for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let (factor, end) = part
            .split_once(':')
            .ok_or_else(|| anyhow::anyhow!("resolution level {part:?} is not FACTOR:FRACTION"))?;
        let (factor, end): (u32, f32) = (factor.parse()?, end.parse()?);
        anyhow::ensure!(factor >= 2, "resolution factor must be at least 2: {part}");
        anyhow::ensure!(end > 0. && end < 1., "resolution fraction must be in (0, 1): {part}");
        anyhow::ensure!(
            levels.last().is_none_or(|&(f, e)| factor < f && end > e),
            "resolution levels must get finer and later: {spec}"
        );
        levels.push((factor, end));
    }
    Ok(levels)
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Config {
    #[serde(default)]
    pub projection: crate::rendering::projection::Projection,
    #[serde(default)]
    pub growth_edge_weight: f32,
    #[serde(default)]
    pub gradient_loss_weight: f32,
    /// Empty-space opacity penalty weight on sky-masked pixels (`mask == 64`); 0 disables.
    #[serde(default = "default_sky_alpha_weight")]
    pub sky_alpha_weight: f32,
    #[serde(default)]
    pub exposure_compensation: bool,
    /// 2: per-frame EV and colour gains re-centered to zero mean, plus
    /// per-camera radial vignetting. 3: the same with a row per fisheye lens,
    /// started from the photos (`exposure_init`). 0: per-group gain/bias (older runs).
    #[serde(default)]
    pub exposure_version: u32,
    /// Read-only compatibility guard: retired depth-B checkpoints require fresh training.
    #[serde(default, skip_serializing)]
    pub pointmap_depth_weight: f32,
    /// Checkpoint policy identity; retired policies remain renderable but cannot resume.
    #[serde(default)]
    pub balanced_growth_version: u32,
    /// Last target covered by the growth schedule; independent of learning-rate decay.
    #[serde(default)]
    pub growth_target_iters: u32,
    #[serde(default = "default_warmup_epochs")]
    pub growth_warmup_epochs: f32,
    /// Evaluate SH band d from step d * interval; 0 trains every band from
    /// step 1 (checkpoints before 2.8).
    #[serde(default)]
    pub sh_degree_interval: u32,
    /// Opacity and color learning-rate factor reached at the last step,
    /// decaying geometrically from the growth stop; 0 disables it.
    #[serde(default)]
    pub late_lr_anneal: f32,
    /// When positive, densify by SSIM-structure error coverage instead of the
    /// screen-space gradient, with this candidate threshold in pixels of the
    /// view's mean error. 0 keeps the gradient score (checkpoints before 2.8).
    #[serde(default)]
    pub growth_error_threshold: f32,
    /// Positive recurring-error threshold (see `Train::consistent_growth`).
    #[serde(default)]
    pub consistent_growth: f32,
    /// Minimum fraction of visible views that must vote for growth before splitting; 0 disables.
    #[serde(default)]
    pub min_growth_view_ratio: f32,
    /// Minimum peak per-pixel blend weight for splats seen in >= 3 views; 0 disables.
    #[serde(default)]
    pub min_peak_weight: f32,
    /// Scale shrink multiplier for oversized semi-transparent splats during growth; 1.0 disables.
    #[serde(default = "default_bloat_shrink_disabled")]
    pub bloat_shrink_factor: f32,
    /// Ray alpha-blending entropy regularization weight; 0 disables (checkpoints before 2B).
    #[serde(default)]
    pub entropy_weight: f32,
    /// Opacity fraction removed from small overlap groups per refinement; 0 disables.
    #[serde(default)]
    pub isolation_decay: f32,
    /// Share of off-plane distance and tilt removed per refinement; 0 disables.
    #[serde(default)]
    pub surface_relax: f32,
    /// In-loop coplanar merge distance in combined std-devs; 0 disables.
    #[serde(default)]
    pub merge_closer_than: f32,
    /// Run in-loop merge every Nth active growth refinement (default 3).
    #[serde(default = "default_merge_every")]
    pub merge_every: u32,
    /// Per-step GPU thin-axis flattening rate on visible opaque splats; 0 disables.
    #[serde(default)]
    pub flatness_rate: f32,
    /// Near-lens pruning in capture spacings; 0 disables.
    #[serde(default)]
    pub near_prune: f32,
    /// Largest splat axis in radians from the nearest camera; 0 disables.
    #[serde(default)]
    pub max_angle: f32,
    /// Opacity under which off-surface splats near cameras go when growth ends; 0 disables.
    #[serde(default)]
    pub end_cleanup: f32,
    /// Seed guard (`refinement::seed_guard`); false for checkpoints before 3.0.13.
    #[serde(default)]
    pub seed_guard: bool,
    /// Optional explicit/orientation world-down vector for `seed_guard`.
    #[serde(default)]
    pub seed_guard_down: Option<[f32; 3]>,
    /// Finish with a short polish once growth saturates (`training::saturation`);
    /// false for checkpoints before 3.0.11.
    #[serde(default)]
    pub saturation_stop: bool,
    /// MCMC-style dead-splat relocation, selective semi-transparent opacity decay,
    /// and opacity-preserving splits; false for checkpoints before 3.0.34.
    #[serde(default)]
    pub mcmc_relocate: bool,
    pub total_train_iters: u32,
    pub lr_mean: f64,
    pub lr_mean_end: f64,
    pub lr_coeffs_dc: f64,
    pub lr_coeffs_sh_scale: f32,
    pub lr_rotation: f64,
    pub lr_scale: f64,
    pub lr_opac: f64,
    #[serde(default)]
    pub growth_start_iter: u32,
    pub growth_stop_iter: u32,
    #[serde(default = "default_min_scale_factor")]
    pub min_scale_factor: f32,
    #[serde(default)]
    pub depth_filter: bool,
    pub split_at_screen_size: f32,
    pub max_splats: u32,
    pub refine_every: u32,
    pub opac_decay: f32,
    pub ssim_weight: f32,
    pub mean_noise_weight: f32,
    pub background_noise_strength: f32,
}
impl Config {
    /// The supported training policy: v8 visibility-aware admission and 3% growth ceiling.
    pub fn fresh(steps: u32) -> Self {
        Self {
            projection: crate::rendering::projection::Projection::UtEval3d,
            growth_edge_weight: 1.,
            gradient_loss_weight: 0.05,
            sky_alpha_weight: default_sky_alpha_weight(),
            exposure_compensation: true,
            exposure_version: 5,
            pointmap_depth_weight: 0.,
            balanced_growth_version: 8,
            growth_target_iters: 0,
            growth_warmup_epochs: default_warmup_epochs(),
            sh_degree_interval: 1000,
            late_lr_anneal: 0.3,
            growth_error_threshold: 1.,
            consistent_growth: 1.,
            min_growth_view_ratio: 0.15,
            min_peak_weight: 0.015,
            bloat_shrink_factor: 0.75,
            entropy_weight: 0.003,
            isolation_decay: 0.,
            surface_relax: 0.,
            merge_closer_than: 0.7,
            merge_every: default_merge_every(),
            flatness_rate: 0.03,
            near_prune: 0.,
            max_angle: 0.,
            end_cleanup: 0.,
            seed_guard: true,
            seed_guard_down: None,
            saturation_stop: true,
            mcmc_relocate: true,
            total_train_iters: steps,
            lr_mean: 2e-5,
            lr_mean_end: 1e-6,
            lr_coeffs_dc: 0.0025,
            lr_coeffs_sh_scale: 10.,
            lr_rotation: 0.002,
            lr_scale: 0.005,
            lr_opac: 0.025,
            growth_start_iter: 0,
            growth_stop_iter: (steps as u64 * 3 / 4) as u32,
            min_scale_factor: default_min_scale_factor(),
            depth_filter: false,
            split_at_screen_size: 0.5,
            max_splats: 1_000_000,
            refine_every: 200,
            opac_decay: 0.004,
            ssim_weight: 0.2,
            mean_noise_weight: 50.,
            background_noise_strength: 0.1,
        }
    }
    pub(crate) fn validate_training_policy(&self) -> anyhow::Result<()> {
        anyhow::ensure!(self.balanced_growth_version == 8,
            "Training policy v{} is retired; start a fresh Retrain with v8. Existing models can still be rendered.", self.balanced_growth_version);
        anyhow::ensure!(self.consistent_growth.is_finite() && self.consistent_growth > 0.,
            "V8 requires a positive recurring-error threshold; start a fresh Retrain");
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn test_config(steps: u32) -> Self {
        Self { projection: Default::default(), growth_edge_weight: 0., gradient_loss_weight: 0.,
            exposure_compensation: false, exposure_version: 0, sh_degree_interval: 0,
            late_lr_anneal: 0., saturation_stop: false, mcmc_relocate: false,
            merge_closer_than: 0., flatness_rate: 0.,
            lr_mean_end: 2e-7, lr_coeffs_dc: 0.002, ..Self::fresh(steps) }
    }

}

fn default_warmup_epochs() -> f32 { 2.0 }

fn default_sky_alpha_weight() -> f32 { 0.2 }

fn default_bloat_shrink_disabled() -> f32 { 1.0 }

fn default_merge_every() -> u32 { 3 }

fn default_min_scale_factor() -> f32 {
    0.1
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn v8_is_the_only_training_policy() {
        let mut c = Config::fresh(10_000);
        crate::training::schedule::configure_balanced(&mut c, 216);
        assert_eq!((c.balanced_growth_version, c.consistent_growth), (8, 1.));
        assert_eq!((c.growth_start_iter, c.refine_every, c.growth_stop_iter), (500,150,7500));
        assert_eq!(c.projection, crate::rendering::projection::Projection::UtEval3d);
        assert_eq!((c.exposure_compensation, c.exposure_version), (true,5));
        assert!(c.mcmc_relocate);
        assert_eq!((c.merge_closer_than, c.merge_every, c.flatness_rate), (0.7, 3, 0.03));
        let json = serde_json::to_value(&c).unwrap();
        assert_eq!(serde_json::from_value::<Config>(json).unwrap(), c);
        for version in 0..=9 {
            c.balanced_growth_version = version;
            assert_eq!(c.validate_training_policy().is_ok(), version == 8);
        }
    }
}
