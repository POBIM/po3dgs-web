//! Finish a run once growth has saturated, with a short polish instead of a long drift.
//!
//! Error-driven growth stops on its own once almost no splat's recurring error stays
//! above the admission threshold. Until 3.0.11 training then ran on to the target with
//! a frozen splat count and full-strength scale and rotation learning rates: on the
//! 0064 room scene the splats stretched for 15,000 more steps (largest 1% grew from
//! 1.5 to 3.0 units, needles from 3% to 14%) while the training PSNR stood still.
//!
//! Saturation: over the last [`WINDOW`] growth refinements the cloud grew by less than
//! [`NET_GROWTH`] and the splits used less than [`BUDGET_FILL`] of their budget, so
//! the threshold, not the 3% ceiling or the cap, is what holds growth back. A run at
//! its splat cap also qualifies. Checked only after [`min_step`].
//!
//! Photos that are trained at a part of their size first have less to show, so growth
//! runs out of errors early there. That ends the small photos, not the run: it goes on
//! with the full ones ([`Saturation::sharpen`]), and only what growth does with those,
//! over [`MIN_GROWTH_STEPS`] at least, can end it.
//!
//! Polish: no more refinement, growth evidence or opacity decay; the position, scale
//! and rotation learning rates fall geometrically to [`POLISH_LR_END`] and the colour
//! and opacity rates to the run's `late_lr_anneal`, over [`polish_steps`]. Then the run
//! is complete.
use crate::config::Config;
use serde::{Deserialize, Serialize};

pub const WINDOW: usize = 5;
pub const NET_GROWTH: f64 = 0.01;
pub const BUDGET_FILL: f64 = 0.5;
/// Average per-refinement split/relocation fraction below which a capped MCMC run
/// is considered stalled rather than actively remodeling geometry (`0.3%` per refine).
pub const CAP_CHURN_RATE: f64 = 0.003;
pub const POLISH_LR_END: f64 = 0.1;
const POLISH_FRACTION: u32 = 5;
const POLISH_MIN: u32 = 1500;
const POLISH_MAX: u32 = 12000;
/// Growth must have run this long before saturation is believed.
const MIN_GROWTH_STEPS: u32 = 2000;

/// One growth refinement as the detector sees it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sample {
    pub step: u32,
    pub before: u32,
    pub after: u32,
    pub split: u32,
    pub budget: u32,
}

/// Detector window and, once saturated, the polish span. Saved in checkpoints.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Saturation {
    #[serde(default)]
    pub window: Vec<Sample>,
    /// Step at which growth saturated; polishing starts after it.
    #[serde(default)]
    pub step: Option<u32>,
    /// Last step of the polish: the run is complete here.
    #[serde(default)]
    pub end: Option<u32>,
    /// Learning-rate factor for colour and opacity when polishing started.
    #[serde(default)]
    pub late_start: Option<f64>,
    /// Step from which the photos have the size they are trained at now.
    #[serde(default)]
    pub sharp_from: u32,
}

/// Why the run saturated, for the log line and the report.
#[derive(Clone, Debug, Serialize)]
pub struct Event {
    pub step: u32,
    pub end: u32,
    pub target: u32,
    pub polish_steps: u32,
    pub net_growth: f64,
    pub budget_fill: f64,
    pub splats: u32,
    pub window: usize,
}

pub fn polish_steps(config: &Config) -> u32 {
    (config.total_train_iters / POLISH_FRACTION).clamp(POLISH_MIN, POLISH_MAX)
}

/// View-aware polish length: guarantees at least ~3 full passes over the views
/// on large multi-thousand-view scenes (capped at `POLISH_MAX`), while keeping
/// small-scene behavior compact.
pub fn polish_steps_for(config: &Config, views: usize) -> u32 {
    let base = polish_steps(config);
    let view_floor = (views as u32).saturating_mul(3);
    base.max(view_floor).clamp(POLISH_MIN, POLISH_MAX)
}

pub fn min_step(config: &Config) -> u32 {
    (config.growth_start_iter + MIN_GROWTH_STEPS).max(config.total_train_iters / 4)
}

impl Saturation {
    pub fn saturated(&self) -> bool {
        self.step.is_some()
    }

    /// True for steps after saturation: no refinement or growth evidence.
    pub fn polishing(&self, step: u32) -> bool {
        self.step.is_some_and(|s| step > s)
    }

    /// Where this run stops: the polish end, or the target.
    pub fn run_end(&self, target: u32) -> u32 {
        self.end.map_or(target, |e| e.min(target))
    }

    /// Polish progress in [0, 1] for `step`, None outside the polish.
    pub fn progress(&self, step: u32) -> Option<f64> {
        let (start, end) = (self.step?, self.end?);
        (step > start).then(|| ((step - start) as f64 / (end - start).max(1) as f64).min(1.))
    }

    /// Learning-rate factor for position, scale and rotation.
    pub fn geometry_lr(&self, step: u32) -> Option<f64> {
        self.progress(step).map(|t| POLISH_LR_END.powf(t))
    }

    /// Colour and opacity factor: from its value at saturation down to `end`.
    pub fn late_lr(&self, step: u32, end: f64) -> Option<f64> {
        let t = self.progress(step)?;
        let start = self.late_start.unwrap_or(1.);
        if end <= 0. || start <= 0. { return Some(start); }
        let end = end.min(start);
        Some(start * (end / start).powf(t))
    }

    /// The photos are larger after `step`: what growth did before says nothing about them.
    pub fn sharpen(&mut self, step: u32) {
        self.window.clear();
        self.sharp_from = step;
    }

    /// Whether the last refinements say that growth is over, and by how much the cloud
    /// grew in them and how much of their budget was used.
    fn stalled(&self, config: &Config) -> Option<(f64, f64)> {
        let sample = self.window.last()?;
        let earliest = if self.sharp_from == 0 { 0 } else { self.sharp_from + MIN_GROWTH_STEPS };
        if self.window.len() < WINDOW || sample.step < min_step(config).max(earliest) {
            return None;
        }
        let first = self.window[0].before.max(1) as f64;
        let net: i64 = self.window.iter().map(|s| s.after as i64 - s.before as i64).sum();
        let split: u64 = self.window.iter().map(|s| u64::from(s.split)).sum();
        let budget: u64 = self.window.iter().map(|s| u64::from(s.budget)).sum();
        let net_growth = net as f64 / first;
        let budget_fill = split as f64 / budget.max(1) as f64;
        let avg_split_ratio = (split as f64 / WINDOW as f64) / sample.after.max(1) as f64;
        // With MCMC relocation enabled, hitting `max_splats` early does not end topology
        // optimization while dead splats are still actively relocating onto high-error surfaces.
        // At the cap, however, `budget` equals `pruned`, so `budget_fill` stays 1.0 even when
        // turnover drops to <0.1% per refine. Treat a flat capped window with <0.3% average
        // per-refine turnover (after the midpoint) as stalled so training enters polish.
        let mcmc_stalled = budget_fill < BUDGET_FILL
            || (net_growth < NET_GROWTH && avg_split_ratio < CAP_CHURN_RATE);
        let capped = sample.after >= config.max_splats
            && (!config.mcmc_relocate
                || (sample.step >= config.total_train_iters / 2 && mcmc_stalled));
        (capped || (net_growth < NET_GROWTH && budget_fill < BUDGET_FILL)).then_some((net_growth, budget_fill))
    }

    /// Record a growth refinement with photos smaller than they will be; true when these have
    /// nothing left to grow by.
    pub fn observe_small(&mut self, config: &Config, sample: Sample) -> bool {
        config.saturation_stop && !self.saturated() && {
            self.record(sample);
            self.stalled(config).is_some()
        }
    }

    fn record(&mut self, sample: Sample) {
        self.window.push(sample);
        if self.window.len() > WINDOW {
            self.window.remove(0);
        }
    }

    /// Record a growth refinement; returns the event when this one saturates the run.
    /// `late` is the colour/opacity factor at this step, `target` the run's last step.
    pub fn observe(&mut self, config: &Config, sample: Sample, late: f64, target: u32) -> Option<Event> {
        self.observe_for_views(config, sample, late, target, 0)
    }

    /// View-aware variant used by the training session so large scenes receive
    /// enough polish passes and MCMC relocation can keep refining at the splat cap.
    pub fn observe_for_views(
        &mut self,
        config: &Config,
        sample: Sample,
        late: f64,
        target: u32,
        views: usize,
    ) -> Option<Event> {
        if !config.saturation_stop || self.saturated() {
            return None;
        }
        self.record(sample);
        let (net_growth, budget_fill) = self.stalled(config)?;
        let polish = if views > 0 { polish_steps_for(config, views) } else { polish_steps(config) };
        let end = (sample.step + polish).min(target);
        self.step = Some(sample.step);
        self.end = Some(end);
        self.late_start = Some(late);
        Some(Event {
            step: sample.step, end, target, polish_steps: end - sample.step,
            net_growth, budget_fill, splats: sample.after, window: WINDOW,
        })
    }

    /// A continued run with a later target grows again; the detector starts over.
    pub fn reopen(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(total: u32) -> Config {
        let mut c = Config::fresh(total);
        crate::training::schedule::configure_balanced(&mut c, 192);
        c.max_splats = 12_000_000;
        c
    }

    fn sample(step: u32, before: u32, after: u32, split: u32, budget: u32) -> Sample {
        Sample { step, before, after, split, budget }
    }

    #[test]
    fn growing_and_budget_limited_runs_do_not_saturate() {
        let c = config(25000);
        let mut s = Saturation::default();
        // Every split the budget allows: growth is held back by the ceiling.
        for i in 0..20 {
            let step = 6500 + i * 150;
            assert!(s.observe(&c, sample(step, 800_000, 800_100, 24_000, 24_000), 1., 25000).is_none());
        }
        // Still adding 2% per window.
        let mut s = Saturation::default();
        for i in 0..20 {
            let step = 6500 + i * 150;
            assert!(s.observe(&c, sample(step, 800_000, 803_300, 8_000, 24_000), 1., 25000).is_none());
        }
    }

    #[test]
    fn threshold_limited_flat_growth_saturates_with_a_bounded_polish() {
        let c = config(25000);
        assert_eq!((min_step(&c), polish_steps(&c)), (6250, 5000));
        let mut s = Saturation::default();
        // Before the minimum step nothing counts, however flat.
        for i in 0..5 {
            assert!(s.observe(&c, sample(5000 + i * 150, 850_000, 850_500, 7_000, 25_000), 1., 25000).is_none());
        }
        // The window holds the last five refinements, including those before the minimum.
        let event = s.observe(&c, sample(10_000, 850_000, 850_500, 7_000, 25_000), 1., 25000)
            .expect("saturated");
        assert_eq!((event.step, event.end, event.polish_steps), (10_000, 15_000, 5000));
        assert!(s.polishing(10_001) && !s.polishing(10_000));
        assert_eq!(s.run_end(25000), 15_000);
        assert_eq!(s.geometry_lr(10_000), None);
        assert!((s.geometry_lr(12_500).unwrap() - POLISH_LR_END.sqrt()).abs() < 1e-12);
        assert!((s.geometry_lr(15_000).unwrap() - POLISH_LR_END).abs() < 1e-12);
        assert!((s.late_lr(15_000, 0.3).unwrap() - 0.3).abs() < 1e-12);
        // Once saturated the detector stays quiet.
        assert!(s.observe(&c, sample(10_150, 850_000, 850_000, 0, 25_000), 1., 25000).is_none());
        // A continued run with a later target starts over.
        s.reopen();
        assert_eq!(s, Saturation::default());
    }

    #[test]
    fn cap_saturates_and_polish_never_passes_the_target() {
        let mut c = config(20000);
        c.max_splats = 1_000_000;
        c.mcmc_relocate = false;
        let mut s = Saturation::default();
        let mut event = None;
        for i in 0..5 {
            event = s.observe(&c, sample(17_000 + i * 150, 990_000, 1_000_000, 10_000, 10_000), 0.5, 18_000);
        }
        let event = event.expect("cap");
        assert_eq!(event.end, 18_000);
        assert_eq!(s.late_start, Some(0.5));
        assert!((s.late_lr(18_000, 0.3).unwrap() - 0.3).abs() < 1e-12);
    }

    #[test]
    fn small_photos_without_growth_give_way_to_the_full_ones() {
        // A room that starts from a million points: flat from the first refinement on.
        let c = config(20_000);
        let flat = |step| sample(step, 860_000, 859_000, 960, 25_000);
        let mut s = Saturation::default();
        let over: Vec<u32> = (0..30).map(|i| 3500 + i * 150).filter(|&step| s.observe_small(&c, flat(step))).collect();
        assert_eq!(over[0], 5000, "at the earliest step that counts");
        assert!(!s.saturated() && s.run_end(20_000) == 20_000 && s.geometry_lr(9_000).is_none());
        // With the full photos growth gets its time again, and only refinements of theirs count.
        s.sharpen(5000);
        let mut event = None;
        for step in (5150..).step_by(150) {
            event = s.observe(&c, flat(step), 1., 20_000);
            if event.is_some() { break; }
        }
        let event = event.unwrap();
        assert_eq!((event.step, event.end), (7100, 11_100));
        // Growth that the full photos set off again goes on.
        s.reopen();
        s.sharpen(5000);
        assert!((5150..14_000).step_by(150).all(|step| s.observe(&c, sample(step, 860_000, 875_000, 20_000, 25_000), 1., 20_000).is_none()));
    }

    #[test]
    fn disabled_or_old_checkpoints_never_saturate() {
        let mut c = config(25000);
        c.saturation_stop = false;
        let mut s = Saturation::default();
        for i in 0..10 {
            assert!(s.observe(&c, sample(10_000 + i * 150, 850_000, 850_000, 0, 25_000), 1., 25000).is_none());
        }
        assert!(s.window.is_empty());
        let old: Config = {
            let mut v = serde_json::to_value(Config::fresh(1000)).unwrap();
            v.as_object_mut().unwrap().remove("saturation_stop");
            serde_json::from_value(v).unwrap()
        };
        assert!(!old.saturation_stop);
    }

    #[test]
    fn mcmc_cap_stalled_low_churn_saturates_after_midpoint() {
        let mut c = config(30_000);
        c.max_splats = 4_650_000;
        c.mcmc_relocate = true;
        let mut s = Saturation::default();
        // Before midpoint (15,000), low-churn relocation at cap does not saturate yet.
        for i in 0..5 {
            let step = 13_000 + i * 300;
            assert!(s.observe(&c, sample(step, 4_650_000, 4_650_000, 3_500, 3_500), 1., 30_000).is_none());
        }
        // After midpoint (15,000), budget_fill == 1.0 but turnover is 0.075% (< 0.3%):
        // must saturate instead of stalling until growth_stop_iter.
        let ev = s
            .observe(&c, sample(15_100, 4_650_000, 4_650_000, 3_500, 3_500), 1., 30_000)
            .expect("stalled MCMC cap should saturate");
        assert_eq!(ev.step, 15_100);
        assert_eq!(ev.end, 21_100);
    }

    #[test]
    fn mcmc_cap_active_relocation_keeps_running() {
        let mut c = config(30_000);
        c.max_splats = 4_650_000;
        c.mcmc_relocate = true;
        let mut s = Saturation::default();
        // 1% per-refinement relocation turnover (>= 0.3%): active MCMC remodeling stays running.
        for i in 0..8 {
            let step = 15_000 + i * 300;
            assert!(
                s.observe(&c, sample(step, 4_650_000, 4_650_000, 46_500, 46_500), 1., 30_000)
                    .is_none()
            );
        }
    }
}
