//! V8 demand-driven growth with camera-synced split ceiling and bloat shrinkage.
use crate::config::Config;

pub const SPLIT_CAP_FRACTION: f64 = 0.03;
/// Upper bound on per-refinement split fraction when `refine_every` scales up for
/// large multi-thousand-view scenes (keeps single-step growth smooth and VRAM-safe).
pub const SPLIT_CAP_MAX: f64 = 0.06;
/// Baseline number of growth refinements in a standard 20k-step run (`(15000 - 1000) / 200`).
const BASE_GROWTH_REFINES: f64 = 70.0;

/// Scale factor for wide refinement intervals (`refine_every > 200`), bounded by the
/// actual refinement-count shortfall relative to a baseline run (`~70` growth refines).
///
/// This prevents double-scaling when `total_train_iters` (and thus `growth_stop_iter`)
/// was already scaled proportionally with a custom `refine_every` (e.g. `refine_every = 300`,
/// `steps = 30,000` still gets ~70 growth refinements, so the multiplier stays `1.0`).
fn effective_interval_scale(config: &Config) -> f64 {
    let raw = (config.refine_every as f64 / 200.0).max(1.0);
    if raw <= 1.0 || config.refine_every == 0 {
        return 1.0;
    }
    let growth_span = config.growth_stop_iter.saturating_sub(config.growth_start_iter);
    if growth_span == 0 {
        return 1.0;
    }
    let growth_refines = (growth_span as f64 / config.refine_every as f64).max(1.0);
    let shortfall = BASE_GROWTH_REFINES / growth_refines;
    raw.min(shortfall).max(1.0)
}

/// Effective split cap fraction for the current refinement:
/// - Baseline `3%` for small/medium scenes (`refine_every <= 200`) or runs whose step
///   count already scales with `refine_every` (`>= 70` growth refinements).
/// - Scales up to `6%` when wide camera-synced refinement windows (`views / 4`) leave
///   fewer than `70` growth refinements so large scenes can still reach `max_splats`.
/// - Gently tapers back down to `3%` across the final 20% of `max_splats` (`fill > 0.80`)
///   so the last 20% of splat budget is spent selectively on the highest-error regions.
pub fn split_cap_fraction(config: &Config, survivors: u32) -> f64 {
    let interval_scale = effective_interval_scale(config);
    let base = (SPLIT_CAP_FRACTION * interval_scale).clamp(SPLIT_CAP_FRACTION, SPLIT_CAP_MAX);
    if base <= SPLIT_CAP_FRACTION || config.max_splats == 0 {
        return base;
    }
    let fill = (survivors as f64 / config.max_splats as f64).clamp(0.0, 1.0);
    if fill <= 0.80 {
        base
    } else {
        let t = ((fill - 0.80) / 0.20).clamp(0.0, 1.0);
        base - (base - SPLIT_CAP_FRACTION) * t
    }
}

/// Effective anti-bloat scale shrink multiplier for the current refinement interval:
/// preserves per-run shrinkage when wide intervals reduce the refinement count (clamped at `0.60`),
/// without over-shrinking when `total_train_iters` was already scaled with `refine_every`.
pub fn effective_bloat_shrink_factor(config: &Config) -> f32 {
    let base = config.bloat_shrink_factor;
    if !(base.is_finite() && base > 0.0 && base < 1.0) {
        return base;
    }
    let exp = effective_interval_scale(config) as f32;
    let floor = base.min(0.60);
    base.powf(exp).max(floor).min(base)
}

pub fn split_budget_at(config: &Config, before: u32, survivors: u32, step: u32) -> u32 {
    if step >= config.growth_stop_iter { return 0; }
    let cap = split_cap_fraction(config, survivors);
    config.max_splats.saturating_sub(survivors)
        .min((before as f64 * cap).floor() as u32)
}

pub fn error_signal_due(config: &Config, step: u32) -> bool {
    config.growth_error_threshold > 0. && step < config.growth_stop_iter
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn constant_ceiling_freeze_and_cap_do_not_refill_pruning() {
        let mut c = Config::fresh(20000);
        crate::training::schedule::configure_balanced(&mut c,288);
        for step in [500,5000,12000,14999] {
            assert_eq!(split_budget_at(&c,1_000_000,900_000,step),30000);
        }
        assert_eq!(split_budget_at(&c,1_000_000,900_000,15000),0);
        c.max_splats=900003;
        assert_eq!(split_budget_at(&c,1_000_000,900000,500),3);
        assert_eq!(split_budget_at(&c,1_000_000,900003,500),0);
        assert!(error_signal_due(&c,499));
        assert!(!error_signal_due(&c,19000));
    }

    #[test]
    fn camera_synced_split_cap_and_bloat_shrink_scale_without_double_scaling() {
        // 1. Small scene (20k steps, 288 views -> refine_every = 150): baseline 3% and 0.75.
        let mut c = Config::fresh(20_000);
        c.max_splats = 10_000_000;
        crate::training::schedule::configure_balanced(&mut c, 288);
        assert!((split_cap_fraction(&c, 2_000_000) - 0.03).abs() < 1e-9);
        assert!((effective_bloat_shrink_factor(&c) - 0.75).abs() < 1e-6);

        // 2. Unscaled large walk (20k steps, 1,542 views -> refine_every = 386, only ~34 growth refines):
        // scales up to ~5.79% and tapers past 80% fill.
        let mut c = Config::fresh(20_000);
        c.max_splats = 10_000_000;
        crate::training::schedule::configure_balanced(&mut c, 1542);
        assert_eq!(c.refine_every, 386);
        let early = split_cap_fraction(&c, 3_000_000);
        let at_80 = split_cap_fraction(&c, 8_000_000);
        let at_90 = split_cap_fraction(&c, 9_000_000);
        let at_100 = split_cap_fraction(&c, 10_000_000);
        assert!((early - 0.0579).abs() < 1e-4, "early={early}");
        assert!((at_80 - early).abs() < 1e-9);
        assert!((at_90 - (early + 0.03) * 0.5).abs() < 1e-6, "at_90={at_90}");
        assert!((at_100 - 0.03).abs() < 1e-9, "at_100={at_100}");
        assert!((effective_bloat_shrink_factor(&c) - 0.60).abs() < 1e-6);

        // 3. Very large unscaled walk (20k steps, 3,000 views -> refine_every = 500): clamped at 6% and 0.60.
        let mut c = Config::fresh(20_000);
        c.max_splats = 10_000_000;
        crate::training::schedule::configure_balanced(&mut c, 3000);
        assert_eq!(c.refine_every, 500);
        assert!((split_cap_fraction(&c, 2_000_000) - 0.06).abs() < 1e-9);
        assert!((effective_bloat_shrink_factor(&c) - 0.60).abs() < 1e-6);

        // 4. Custom refine_every = 300 WITH proportional step scaling (30k steps, 684 views -> ~70 growth refines):
        // must NOT double-scale split_cap_fraction or over-shrink bloat.
        let mut c = Config::fresh(30_000);
        c.max_splats = 4_650_000;
        crate::training::schedule::configure_balanced(&mut c, 684);
        c.refine_every = 300;
        assert!((split_cap_fraction(&c, 1_000_000) - 0.03).abs() < 1e-9);
        assert!((effective_bloat_shrink_factor(&c) - 0.75).abs() < 1e-6);

        // 5. Disabled or stronger custom bloat shrink never panics.
        c.bloat_shrink_factor = 1.0;
        assert_eq!(effective_bloat_shrink_factor(&c), 1.0);
        c.bloat_shrink_factor = 0.50;
        assert!((effective_bloat_shrink_factor(&c) - 0.50).abs() < 1e-6);
    }
}
