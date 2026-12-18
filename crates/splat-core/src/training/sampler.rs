use rand::{RngExt, SeedableRng, seq::SliceRandom};
pub(crate) fn order(seed: u64, epoch: u64, n: usize) -> Vec<usize> {
    let mut v: Vec<_> = (0..n).collect();
    v.shuffle(&mut rand::rngs::StdRng::seed_from_u64(
        seed ^ epoch.wrapping_mul(0x9e3779b97f4a7c15),
    ));
    v
}

/// Loss-weighted epoch order: guarantees starvation-free coverage of least-visited views
/// for `(1 - hard_fraction)` of the epoch while oversampling high-loss views (capped at 4×
/// per epoch so an outlier frame cannot hijack training) for the remaining `hard_fraction`.
pub(crate) fn order_weighted(
    seed: u64,
    epoch: u64,
    n: usize,
    losses: &[f32],
    exposure: &[u32],
    hard_fraction: f32,
) -> Vec<usize> {
    if hard_fraction <= 0.0 || n < 4 || losses.len() != n || exposure.len() != n {
        return order(seed, epoch, n);
    }
    let mut finite: Vec<f32> = losses.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.len() < 4 {
        return order(seed, epoch, n);
    }
    finite.sort_unstable_by(f32::total_cmp);
    let q25 = finite[finite.len() / 4];
    let median = finite[finite.len() / 2];
    let max_l = *finite.last().unwrap();
    let span = (max_l - q25).max(1e-4);
    let weights: Vec<f64> = losses
        .iter()
        .map(|&l| {
            let v = if l.is_finite() { l } else { median };
            (((v - q25).max(0.0) / span) as f64).powf(1.5)
        })
        .collect();
    let total_w: f64 = weights.iter().sum();
    if !(total_w.is_finite() && total_w > 1e-12) {
        return order(seed, epoch, n);
    }
    let k_hard = ((n as f32 * hard_fraction).round() as usize).min(n / 2);
    let k_base = n - k_hard;
    // Starvation-free base slice: prioritize least-exposed views, breaking ties randomly.
    let mut base = order(seed ^ 0xa5a5_a5a5_a5a5_a5a5, epoch, n);
    base.sort_by_key(|&i| exposure[i]);
    base.truncate(k_base);
    let mut counts = vec![0u8; n];
    for &i in &base {
        counts[i] += 1;
    }
    // Cumulative distribution for fast O(log n) deterministic weighted draws.
    let mut cdf = Vec::with_capacity(n);
    let mut acc = 0.0;
    for &w in &weights {
        acc += w;
        cdf.push(acc);
    }
    let mut rng = rand::rngs::StdRng::seed_from_u64(
        seed ^ epoch.wrapping_mul(0x517cc1b727220a95),
    );
    let mut picks = base;
    picks.reserve(k_hard);
    let mut attempts = 0usize;
    while picks.len() < n && attempts < k_hard.saturating_mul(8).max(32) {
        attempts += 1;
        let u = rng.random_range(0.0..acc);
        let idx = cdf.partition_point(|&c| c < u).min(n - 1);
        if counts[idx] < 4 {
            counts[idx] += 1;
            picks.push(idx);
        }
    }
    if picks.len() < n {
        for i in order(seed ^ 0x3c6ef372fe94f82b, epoch, n) {
            if picks.len() == n {
                break;
            }
            if counts[i] < 4 {
                counts[i] += 1;
                picks.push(i);
            }
        }
    }
    picks.shuffle(&mut rand::rngs::StdRng::seed_from_u64(
        seed ^ epoch.wrapping_mul(0x9e3779b97f4a7c15),
    ));
    picks
}

/// Step -> view lookup over epoch boundaries, so a prefetcher can look ahead.
/// Step `s` (the step count before the step runs) trains `order(seed, s / n, n)[s % n]`.
pub(crate) struct Schedule {
    seed: u64,
    n: usize,
    epochs: Vec<(u64, Vec<usize>)>,
}
impl Schedule {
    pub fn new(seed: u64, n: usize) -> Self {
        assert!(n > 0, "Schedule needs at least one view");
        Self { seed, n, epochs: Vec::with_capacity(2) }
    }
    pub fn set_epoch_order(&mut self, epoch: u64, order: Vec<usize>) {
        assert_eq!(order.len(), self.n);
        if let Some((_, existing)) = self.epochs.iter_mut().find(|(e, _)| *e == epoch) {
            *existing = order;
            return;
        }
        if self.epochs.len() >= 2 {
            self.epochs.remove(0);
        }
        self.epochs.push((epoch, order));
    }
    pub fn view_at(&mut self, step: u32) -> usize {
        let (epoch, offset) = (step as u64 / self.n as u64, step as usize % self.n);
        if let Some((_, o)) = self.epochs.iter().find(|(e, _)| *e == epoch) {
            return o[offset];
        }
        // The current and the next epoch cover any lookahead shorter than an epoch.
        if self.epochs.len() >= 2 {
            self.epochs.remove(0);
        }
        self.epochs.push((epoch, order(self.seed, epoch, self.n)));
        self.epochs.last().unwrap().1[offset]
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_view_once_per_epoch() {
        let a = order(42, 0, 204);
        let b = order(42, 1, 204);
        let mut sorted = a.clone();
        sorted.sort();
        assert_eq!(sorted, (0..204).collect::<Vec<_>>());
        assert_ne!(a, b);
        assert_eq!(a, order(42, 0, 204));
    }
    #[test]
    fn schedule_matches_epoch_orders_from_any_step() {
        for n in [1, 7, 204] {
            let expected = |s: u32| order(42, s as u64 / n as u64, n)[s as usize % n];
            let mut plan = Schedule::new(42, n);
            for s in 0..(3 * n as u32 + 5) {
                assert_eq!(plan.view_at(s), expected(s));
                // Lookahead across an epoch boundary does not disturb the current lookup.
                assert_eq!(plan.view_at(s + 3), expected(s + 3));
                assert_eq!(plan.view_at(s), expected(s));
            }
            let mut resumed = Schedule::new(42, n);
            let start = 2 * n as u32 - 1;
            assert_eq!(resumed.view_at(start), expected(start));
        }
    }
    #[test]
    fn weighted_order_oversamples_hard_views_without_starving_or_exceeding_cap() {
        let n = 100usize;
        let losses: Vec<f32> = (0..n).map(|i| if i < 20 { 0.30 } else { 0.02 }).collect();
        let exposure = vec![1u32; n];
        assert_eq!(order_weighted(42, 1, n, &losses, &exposure, 0.0), order(42, 1, n));
        let picked = order_weighted(42, 1, n, &losses, &exposure, 0.25);
        assert_eq!(picked.len(), n);
        let mut counts = vec![0usize; n];
        for &i in &picked {
            counts[i] += 1;
        }
        assert!(counts.iter().all(|&c| c <= 4), "per-epoch cap respected");
        let hard_picks: usize = counts[..20].iter().sum();
        let easy_picks: usize = counts[20..].iter().sum();
        assert!(
            hard_picks as f64 / 20.0 > (easy_picks as f64 / 80.0) * 1.8,
            "hard views oversampled: hard={hard_picks} easy={easy_picks}"
        );
    }
}
