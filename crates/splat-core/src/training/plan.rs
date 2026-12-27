//! The desktop app's training plan (`PO3DGS/src/engine/{job,posplats}.rs`): turns the few
//! settings a person picks into [`Options`], with the same numbers for fresh runs.
use super::Options;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

/// Baseline refinement interval (steps) used when proportionally scaling iterations.
const REFINE_BASELINE: u32 = 200;
/// SH3 coefficients of one splat, the largest buffer a splat needs.
const SH_BYTES_PER_SPLAT: u64 = 48 * 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Schedule {
    Off,
    /// The first half of the steps with photos of half the size, which take a quarter of the pixels.
    Coarse,
    /// The desktop's: starts at a quarter of the size, with half the pixels in the backward pass.
    Fast,
}

/// How splats are drawn through a fisheye (KB4) lens. Other lenses always train with EWA.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Renderer {
    /// Unscented-transform bounds and the 3D ray response (the trainer's default).
    Gut,
    /// The classic 2D splat: about a third faster.
    Ewa,
}

/// The desktop's training settings, with its defaults.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainSettings {
    pub iterations: u32,
    pub renderer: Renderer,
    pub max_splats: u32,
    pub warmup_epochs: f64,
    pub exposure_compensation: bool,
    pub schedule: Schedule,
    /// Finish with a short polish once splat growth saturates.
    pub saturation_stop: bool,
    /// Overshoot the budget 1.55x for fine splitting, then distill back to `max_splats`.
    pub compact_sharp: bool,
    /// Steps between refinements; 0 picks them from the number of views.
    pub refine_every: u32,
    /// With `refine_every` over 200, lengthen the run so it keeps its number of refinements.
    pub scale_steps_with_refine: bool,
    /// Single [`Options`] fields, applied last, e.g. `{"holdout_every": 8}`.
    pub advanced: Map<String, Value>,
}

impl Default for TrainSettings {
    fn default() -> Self {
        Self {
            iterations: 20_000,
            renderer: Renderer::Gut,
            max_splats: 6_000_000,
            warmup_epochs: 2.0,
            exposure_compensation: true,
            schedule: Schedule::Off,
            saturation_stop: true,
            compact_sharp: true,
            refine_every: 0,
            scale_steps_with_refine: true,
            advanced: Map::new(),
        }
    }
}

/// What a run will do, and why it differs from the settings.
#[derive(Clone, Debug, Serialize)]
pub struct Plan {
    pub options: Options,
    pub notes: Vec<String>,
}

/// Growth ceiling of Compact Sharp, from which the cloud is distilled back to `target`.
fn compact_overshoot_cap(target: u32) -> u32 {
    if target >= 16_000_000 {
        return target;
    }
    ((f64::from(target) * 1.55).round() as u32).min(16_000_000).max(target)
}

/// Steps balanced growth needs for its warm-up and refinements, and on large scenes for
/// enough passes per view to solidify the splats.
fn balanced_steps(total: u32, views: usize, epochs: f64, max_splats: u32, refine_every: Option<u32>) -> u32 {
    let views = views.max(1) as f64;
    let interval = refine_every.map_or_else(|| (views / 4.0).ceil().clamp(150.0, 500.0), f64::from);
    let coverage = (views * epochs).ceil();
    let required = (2.0 * coverage + 20.0 * interval).min(25.0 * interval).max(1000.0 + 20.0 * interval);
    let splat_bonus = ((f64::from(max_splats) - 8_000_000.0) / 8_000_000.0).clamp(0.0, 1.0) * 10.0;
    let epoch_floor = if views >= 500.0 { (views * (20.0 + splat_bonus)).min(75_000.0) } else { 0.0 };
    total.max(required.max(epoch_floor).ceil() as u32)
}

impl TrainSettings {
    /// The trainer options for `views` photos. `max_binding` is the adapter's largest storage
    /// buffer in bytes; the splats must fit it.
    pub fn plan(&self, views: usize, max_binding: u64) -> Result<Plan> {
        let mut notes = Vec::new();
        let fits = u32::try_from(max_binding / SH_BYTES_PER_SPLAT).unwrap_or(u32::MAX);
        let max_splats = self.max_splats.min(fits);
        if max_splats < self.max_splats {
            notes.push(format!("this GPU holds at most {fits} splats; using {max_splats} instead of {}", self.max_splats));
        }
        let train_max_splats = if self.compact_sharp { compact_overshoot_cap(max_splats).min(fits) } else { max_splats };
        let target_splats = if train_max_splats > max_splats { max_splats } else { 0 };

        let refine_every = (self.refine_every > 0).then(|| self.refine_every.clamp(50, 2000));
        let mut total = self.iterations.clamp(1, 1_000_000);
        if self.refine_every > REFINE_BASELINE && self.scale_steps_with_refine {
            let scaled = (f64::from(total) * f64::from(self.refine_every) / f64::from(REFINE_BASELINE)).round() as u32;
            total = scaled.clamp(total, 200_000.max(total));
            notes.push(format!("refining every {} steps: {} steps become {total}", self.refine_every, self.iterations));
        }
        let mut needed = balanced_steps(total, views, self.warmup_epochs, train_max_splats, refine_every);
        if self.compact_sharp && views >= 500 {
            needed = needed.max((views as f64 * 26.0).min(75_000.0).ceil() as u32);
        }
        if needed > total {
            notes.push(format!("{views} views need {needed} steps to grow; using them instead of {total}"));
            total = needed;
        }

        let fast = self.schedule == Schedule::Fast;
        let mut policy = Map::new();
        policy.insert("growth_warmup_epochs".into(), json!(self.warmup_epochs));
        policy.insert("exposure_compensation".into(), json!(self.exposure_compensation));
        policy.insert("saturation_stop".into(), json!(self.saturation_stop));
        if self.compact_sharp {
            policy.insert("growth_edge_weight".into(), json!(2.0));
        }
        if let Some(every) = refine_every {
            policy.insert("refine_every".into(), json!(every));
        }
        if self.renderer == Renderer::Ewa {
            policy.insert("projection".into(), json!("ewa"));
        }
        let options = Options {
            total_steps: total,
            max_splats: train_max_splats,
            target_splats,
            resolution_schedule: match self.schedule {
                Schedule::Off => "",
                Schedule::Coarse => "2:0.5",
                Schedule::Fast => "4:0.2,2:0.5",
            }
            .into(),
            bwd_pixel_stride: if fast { 2 } else { 1 },
            hard_view_fraction: if views >= 500 { 0.25 } else { 0.0 },
            pose_lr: 1e-4,
            post_growth_keep: if target_splats == 0 && train_max_splats >= 2_000_000 { 0.85 } else { 1.0 },
            policy,
            ..Options::default()
        };
        Ok(Plan { options: with_overrides(options, &self.advanced)?, notes })
    }

    /// Seeds to load for this run, before the number of views is known.
    pub fn seed_limit(&self, max_binding: u64) -> Result<usize> {
        Ok(self.plan(1, max_binding)?.options.seed_limit())
    }
}

/// `options` with single fields replaced; `policy` entries are merged, not replaced.
fn with_overrides(options: Options, overrides: &Map<String, Value>) -> Result<Options> {
    if overrides.is_empty() {
        return Ok(options);
    }
    let mut json = serde_json::to_value(&options)?;
    let fields = json.as_object_mut().context("training options are a JSON object")?;
    for (key, value) in overrides {
        let slot = fields.get_mut(key).with_context(|| format!("Unknown advanced training option {key}"))?;
        match (slot, value) {
            (Value::Object(old), Value::Object(new)) => old.extend(new.clone()),
            (slot, value) => *slot = value.clone(),
        }
    }
    let options: Options = serde_json::from_value(json).context("Invalid advanced training options")?;
    ensure!(options.target_splats <= options.max_splats, "target_splats exceeds max_splats");
    Ok(options)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB4: u64 = u32::MAX as u64;

    fn settings(json: Value) -> TrainSettings {
        serde_json::from_value(json).unwrap()
    }

    /// Worked out from `PO3DGS/src/engine/posplats.rs::plan`.
    #[test]
    fn defaults_match_the_desktop_plan() {
        let p = TrainSettings::default().plan(60, GIB4).unwrap().options;
        assert_eq!((p.total_steps, p.max_splats, p.target_splats), (20_000, 9_300_000, 6_000_000));
        assert_eq!((p.pose_lr, p.bwd_pixel_stride, p.hard_view_fraction, p.post_growth_keep), (1e-4, 1, 0., 1.));
        assert_eq!(p.policy["growth_edge_weight"], 2.0);
        assert!(p.resolution_schedule.is_empty());

        // 1,000 views: 26 epochs of Compact Sharp beat 20 + 1.625 epochs of the splat budget.
        let p = TrainSettings::default().plan(1000, GIB4).unwrap().options;
        assert_eq!((p.total_steps, p.hard_view_fraction), (26_000, 0.25));
        let p = settings(json!({"compact_sharp": false})).plan(1200, GIB4).unwrap().options;
        assert_eq!((p.total_steps, p.max_splats, p.target_splats, p.post_growth_keep), (24_000, 6_000_000, 0, 0.85));
    }

    #[test]
    fn short_runs_are_raised_to_what_growth_needs() {
        let plan = settings(json!({"iterations": 600, "max_splats": 100_000})).plan(20, GIB4).unwrap();
        // 150-step interval: 1,000 + 20 refinements.
        assert_eq!(plan.options.total_steps, 4000);
        assert_eq!(plan.notes.len(), 1);
        let p = settings(json!({"refine_every": 400})).plan(60, GIB4).unwrap().options;
        assert_eq!((p.total_steps, &p.policy["refine_every"]), (40_000, &json!(400)));
    }

    #[test]
    fn small_adapters_lower_the_cap_and_fast_starts_coarse() {
        let plan = TrainSettings::default().plan(60, 128 << 20).unwrap();
        assert_eq!((plan.options.max_splats, plan.options.target_splats), (699_050, 0));
        assert_eq!(plan.notes.len(), 1);
        let fast = settings(json!({"schedule": "fast", "renderer": "ewa"}));
        let p = fast.plan(60, GIB4).unwrap().options;
        assert_eq!((p.resolution_schedule.as_str(), p.bwd_pixel_stride, &p.policy["projection"]), ("4:0.2,2:0.5", 2, &json!("ewa")));
        let p = settings(json!({"schedule": "coarse"})).plan(60, GIB4).unwrap().options;
        assert_eq!((p.resolution_schedule.as_str(), p.bwd_pixel_stride), ("2:0.5", 1));
    }

    #[test]
    fn advanced_options_win_and_typos_are_refused() {
        let s = settings(json!({"advanced": {"total_steps": 300, "policy": {"exposure_version": 4}}}));
        let p = s.plan(60, GIB4).unwrap().options;
        assert_eq!((p.total_steps, &p.policy["exposure_version"], &p.policy["growth_edge_weight"]), (300, &json!(4), &json!(2.0)));
        assert!(settings(json!({"advanced": {"total_step": 300}})).plan(60, GIB4).is_err());
    }
}
