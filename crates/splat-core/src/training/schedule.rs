use crate::config::Config;

pub(crate) fn configure_balanced(config: &mut Config, views: usize) {
    let views = u32::try_from(views).unwrap_or(u32::MAX).max(1);
    let total = config.total_train_iters;
    // Cover ~25% of views per refine window on large scenes (clamped 150..=500);
    // on long high-splat runs (>= 45k steps & >= 1,000 views), widen to 500 steps
    // (~32% of views) since 60+ growth refines remain available.
    let base_every = views.div_ceil(4).clamp(150, 500);
    config.refine_every = if total >= 45_000 && views >= 1_000 { 500 } else { base_every };
    let coverage = (views as f64 * config.growth_warmup_epochs as f64).ceil().min(u32::MAX as f64) as u32;
    config.growth_start_iter = config.growth_start_iter.max(500).max(coverage.min(total / 10));
    // Stop splitting at 75% so the final 25% of training (including a 75%-80% prune-only
    // cleanup window) can solidify opacity and polish fine surface detail across full epochs.
    config.growth_stop_iter = (total as u64 * 3 / 4) as u32;
    config.growth_target_iters = total;
}

pub(crate) fn refine_due(step: u32, config: &Config) -> bool {
    step >= config.growth_start_iter && step < refine_stop(config)
        && (step - config.growth_start_iter) % config.refine_every == 0
}
/// The first refinement after `step`.
pub(crate) fn next_refinement(step: u32, config: &Config) -> u32 {
    if step < config.growth_start_iter { return config.growth_start_iter; }
    step + config.refine_every - (step - config.growth_start_iter) % config.refine_every
}
pub(crate) fn refine_stop(config: &Config) -> u32 {
    let base = config.growth_target_iters.max(config.total_train_iters);
    let stop = (base as u64 * 4 / 5) as u32;
    stop.max(config.growth_stop_iter)
}
pub(crate) fn growth_due(step: u32, config: &Config) -> bool {
    step >= config.growth_start_iter && step < config.growth_stop_iter
}

/// Extend topology time without restarting the learning-rate or optimizer schedule.
pub(crate) fn resume_balanced(c: &mut Config, step: u32, target: u32, raised_cap: bool) {
    let previous_target = c.growth_target_iters.max(c.total_train_iters);
    if target > previous_target || (raised_cap && step >= c.growth_stop_iter) {
        c.growth_start_iter = c.growth_start_iter.max(step.saturating_add(c.refine_every.min((target.saturating_sub(step) / 4).max(1))));
        c.growth_stop_iter = (target as u64 * 3 / 4) as u32;
        c.growth_target_iters = target.max(previous_target);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn warmup_freeze_and_resume_keep_v8_boundaries() {
        let mut c=Config::fresh(20000);
        configure_balanced(&mut c,288);
        assert_eq!((c.growth_start_iter,c.refine_every,c.growth_stop_iter),(576,150,15000));
        for step in 0..=20000 {
            assert_eq!(refine_due(step,&c),step>=576 && step<16000 && (step-576)%150==0);
        }
        let saved=c.clone();resume_balanced(&mut c,11052,20000,false);assert_eq!(saved,c);
        resume_balanced(&mut c,20000,30000,false);
        assert_eq!((c.growth_start_iter,c.growth_stop_iter,c.total_train_iters),(20150,22500,20000));
        let saved=c.clone();resume_balanced(&mut c,22000,30000,false);assert_eq!(saved,c);
        assert!(growth_due(22000,&c));assert!(!growth_due(22500,&c));
    }
    #[test]
    fn dense_and_short_runs_preserve_coverage_limits() {
        let mut c=Config::fresh(20000);configure_balanced(&mut c,1542);
        assert_eq!(c.refine_every,386);
        let mut c=Config::fresh(46260);configure_balanced(&mut c,1542);
        assert_eq!(c.refine_every,500);
        let mut c=Config::fresh(20000);configure_balanced(&mut c,12000);
        assert_eq!((c.growth_start_iter,c.refine_every),(2000,500));
        let mut c=Config::fresh(100);configure_balanced(&mut c,288);
        assert!((0..=100).all(|s| !refine_due(s,&c)));
        let mut c=Config::fresh(20000);configure_balanced(&mut c,288);
        resume_balanced(&mut c,19000,20000,true);
        assert!(!growth_due(19500,&c));
    }
}
