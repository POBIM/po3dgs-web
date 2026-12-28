//! Outlier removal and thinning of the sparse cloud before it seeds the splats.
#[derive(Clone, Copy)]
pub(super) struct SeedPoint {
    pub xyz: [f32; 3],
    pub rgb: [f32; 3],
    pub error: f32,
    pub track_len: u32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SeedFilterStats {
    pub raw_count: usize,
    pub after_quality: usize,
    pub sor_removed: usize,
    pub final_count: usize,
    /// Two-view seeds among the final ones.
    pub final_two_view: usize,
    /// Median error of tracks seen by three or more views (px).
    pub median_error: f32,
    /// Error limit for three-or-more-view tracks (px).
    pub error_cutoff: f32,
    /// Error limit for two-view tracks (px).
    pub two_view_cutoff: f32,
}

/// Two-tier scale-invariant 3D Statistical Outlier Removal:
/// - **Tier A (Local-Density LOF-lite, K=12)**: Compares each point's k=12 neighbor distance
///   against its neighbors' own k=12 median distance, sniping isolated mid-air floaters and
///   small clumps while preserving uniform distant surfaces.
/// - **Tier B (Angular-Normalized Density Guard)**: Normalizes each point's k=12 spacing by
///   distance to the nearest camera (`ang_d = mean_d / cam_dist`, i.e. angular spacing in
///   radians). A legitimate distant building/horizon 10x farther away has ~10x wider metric
///   spacing so its angular spacing stays normal (100% preserved), whereas a 20–50 point
///   mid-air ghost clump at mid-range has huge angular spacing and is cleanly eliminated.
fn remove_3d_outliers(seeds: Vec<SeedPoint>, cam_centers: &[[f32; 3]]) -> (Vec<SeedPoint>, usize) {
    use rayon::prelude::*;
    let n = seeds.len();
    if n < 500 {
        return (seeds, 0);
    }
    const K: usize = 12;
    let points: Vec<[f32; 3]> = seeds.iter().map(|s| s.xyz).collect();
    let knn: Vec<(f32, [usize; K])> = crate::refinement::neighbors::map_nearest(&points, |i, near: [(f32, u32); K]| {
        let mut sum = 0.0f32;
        let mut nb = [i as usize; K];
        let mut c = 0usize;
        for (d, j) in near.into_iter().filter(|(_, j)| *j != u32::MAX) {
            sum += d.sqrt();
            nb[c] = j as usize;
            c += 1;
        }
        let mean_d = if c > 0 { sum / c as f32 } else { 0.0 };
        (mean_d, nb)
    });

    let ratios: Vec<f32> = knn
        .par_iter()
        .map(|(mean_d, nb)| {
            let mut nd = [0.0f32; K];
            for (slot, &idx) in nd.iter_mut().zip(nb.iter()) {
                *slot = knn[idx].0;
            }
            nd.sort_unstable_by(f32::total_cmp);
            let local_med = (nd[K / 2 - 1] + nd[K / 2]) * 0.5;
            if local_med > 1e-6 {
                mean_d / local_med
            } else if *mean_d > 1e-4 {
                100.0
            } else {
                1.0
            }
        })
        .collect();

    // Tier B: Angular-normalized spacing (`mean_d / min_cam_dist`) catches larger mid-air
    // ghost clumps (> K points) without touching genuinely distant background geometry.
    let mut ang_drop = vec![false; n];
    let mut ang_severity = vec![0.0f32; n];
    if !cam_centers.is_empty() {
        let raw_cam_dists = camera_distances(&seeds, cam_centers);
        let mut sorted_cd = raw_cam_dists.clone();
        let med_cd = *sorted_cd.select_nth_unstable_by(n / 2, f32::total_cmp).1;
        let cd_floor = (med_cd * 0.15).max(1e-4);

        let ang_ds: Vec<f32> = knn
            .iter()
            .zip(&raw_cam_dists)
            .map(|((mean_d, _), &cd)| mean_d / cd.max(cd_floor))
            .collect();

        let mut sorted_ang = ang_ds.clone();
        sorted_ang.sort_unstable_by(f32::total_cmp);
        let ang_p25 = sorted_ang[n / 4];
        let ang_p50 = sorted_ang[n / 2];
        let ang_p75 = sorted_ang[n * 3 / 4];
        let ang_iqr = (ang_p75 - ang_p25).max(1e-6);

        let mut sorted_d: Vec<f32> = knn.iter().map(|(d, _)| *d).collect();
        let d_p50 = *sorted_d.select_nth_unstable_by(n / 2, f32::total_cmp).1;

        let thr_short = (ang_p50 + 4.5 * ang_iqr).max(ang_p50 * 5.0);
        let thr_long = (ang_p50 + 7.5 * ang_iqr).max(ang_p50 * 8.0);
        for i in 0..n {
            let short_track = seeds[i].track_len <= 3;
            let thr = if short_track { thr_short } else { thr_long };
            let d_mult = if short_track { 3.0 } else { 4.0 };
            if ang_ds[i] > thr && knn[i].0 > d_p50 * d_mult {
                ang_drop[i] = true;
                ang_severity[i] = ang_ds[i] / thr.max(1e-6);
            }
        }
    }

    let mut keep_mask: Vec<bool> = seeds
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let limit = if s.track_len <= 2 { 2.5 } else { 4.0 };
            ratios[i] <= limit && !ang_drop[i]
        })
        .collect();

    // Safety cap: never drop more than 20% of the cloud via SOR.
    let drop_count = keep_mask.iter().filter(|&&k| !k).count();
    let max_drop = n / 5;
    if drop_count > max_drop && max_drop > 0 {
        let severity: Vec<f32> = (0..n)
            .map(|i| {
                let limit = if seeds[i].track_len <= 2 { 2.5 } else { 4.0 };
                (ratios[i] / limit).max(ang_severity[i])
            })
            .collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.select_nth_unstable_by(max_drop, |&a, &b| severity[b].total_cmp(&severity[a]));
        keep_mask.fill(true);
        for &idx in &order[..max_drop] {
            keep_mask[idx] = false;
        }
    }

    let kept: Vec<SeedPoint> = seeds
        .into_iter()
        .zip(keep_mask)
        .filter_map(|(s, k)| k.then_some(s))
        .collect();
    let removed = n - kept.len();
    (kept, removed)
}

/// Nearest-camera distance of every seed, over an even subset of at most ~256 cameras.
fn camera_distances(seeds: &[SeedPoint], cam_centers: &[[f32; 3]]) -> Vec<f32> {
    use rayon::prelude::*;
    let step = (cam_centers.len() / 256).max(1);
    let cams: Vec<glam::Vec3A> = cam_centers.iter().step_by(step).map(|c| glam::Vec3A::from_array(*c)).collect();
    seeds
        .par_iter()
        .map(|s| {
            let p = glam::Vec3A::from_array(s.xyz);
            cams.iter().map(|&c| p.distance_squared(c)).fold(f32::INFINITY, f32::min).sqrt()
        })
        .collect()
}

/// At or below this a seed's reprojection error was not measured: POMap's guided MVS
/// writes each point's own projection as its observation (about 1e-12 px), and COLMAP
/// writes -1 for unknown.
const SYNTHETIC_ERROR_PX: f32 = 1e-6;
/// Errors needed before a kind of track sets its own scale.
const MIN_SCALE_SAMPLES: usize = 100;

fn synthetic(error: f32) -> bool {
    error <= SYNTHETIC_ERROR_PX
}

fn median(mut v: Vec<f32>) -> Option<f32> {
    if v.is_empty() {
        return None;
    }
    let mid = v.len() / 2;
    Some(*v.select_nth_unstable_by(mid, f32::total_cmp).1)
}

/// Reprojection-error limits, each set from its own kind of track.
///
/// A two-view track has one residual degree of freedom, so its error sits far lower
/// than a three-or-more-view track's (0104: 0.41 px against 1.1–1.5 px). Pooling them
/// let the two-view half pull one shared limit down into the multi-view errors, which
/// deleted 39% of the multi-view tracks while keeping 92% of the two-view ones.
struct ErrorGate {
    /// Median error of three-or-more-view tracks.
    median: f32,
    /// Median error of two-view tracks.
    two_median: f32,
    multi_view: f32,
    two_view: f32,
}

impl ErrorGate {
    fn new(seeds: &[SeedPoint]) -> Self {
        let errors = |keep: fn(u32) -> bool| -> Vec<f32> {
            seeds
                .iter()
                .filter(|s| keep(s.track_len) && s.error.is_finite() && !synthetic(s.error))
                .map(|s| s.error)
                .collect()
        };
        let all = median(errors(|t| t >= 2));
        let multi = errors(|t| t >= 3);
        let multi = if multi.len() >= MIN_SCALE_SAMPLES { median(multi) } else { all };
        let Some(med) = multi else {
            let open = f32::INFINITY;
            return Self { median: 0.0, two_median: 0.0, multi_view: open, two_view: open };
        };
        let multi_view = (med * 2.0).clamp(1.2, 2.5);
        let two = errors(|t| t == 2);
        // A one-degree-of-freedom residual has a heavier tail relative to its median:
        // 2.5 medians keeps ~91% of a clean half-normal (2 medians of the others, whose
        // errors average more residuals, keep 94% and up).
        let (two_median, two_view) = if two.len() >= MIN_SCALE_SAMPLES {
            let m = median(two).unwrap_or(med);
            (m, m * 2.5)
        } else {
            (med, all.unwrap_or(med) * 1.25)
        };
        Self { median: med, two_median, multi_view, two_view: two_view.clamp(0.5, multi_view) }
    }

    fn limit(&self, track_len: u32) -> f32 {
        if track_len <= 2 { self.two_view } else { self.multi_view }
    }

    fn passes(&self, s: &SeedPoint) -> bool {
        s.error.is_finite() && (synthetic(s.error) || s.error <= self.limit(s.track_len))
    }

    /// Thinning preference, lower first: every multi-view seed before any two-view one,
    /// then error against its own limit over the square root of the views that saw it.
    /// Unmeasured errors count as their kind's median, so synthetic seeds never jump
    /// the queue; non-finite ones go last.
    fn priority(&self, s: &SeedPoint) -> (bool, f32) {
        let two = s.track_len <= 2;
        let relative = if !s.error.is_finite() {
            f32::INFINITY
        } else {
            let error = match synthetic(s.error) {
                true if two => self.two_median,
                true => self.median,
                false => s.error,
            };
            let limit = self.limit(s.track_len);
            if limit.is_finite() && limit > 0.0 { error / limit } else { 0.5 }
        };
        (two, relative / (s.track_len.max(1) as f32).sqrt())
    }
}

fn by_priority(a: (bool, f32), b: (bool, f32)) -> std::cmp::Ordering {
    a.0.cmp(&b.0).then(a.1.total_cmp(&b.1))
}

/// Thins `seeds` to `budget` with equal-count Morton buckets, keeping each bucket's
/// best seed by [`ErrorGate::priority`]; returns them in Morton order.
///
/// Thinning by viewing angle instead (one seed per equal-angle cell) lifted 0104's
/// tile coverage from 59.9% to 62.7% and held-out PSNR by 0.02 dB, but cost 0.0015
/// SSIM on two random seeds: keeping every isolated seed kept the stray ones too.
fn thin_by_morton(seeds: Vec<SeedPoint>, budget: usize, gate: &ErrorGate) -> Vec<SeedPoint> {
    use rayon::prelude::*;
    let n = seeds.len();
    if n <= budget {
        return seeds;
    }
    let flat: Vec<f32> = seeds.iter().flat_map(|s| s.xyz).collect();
    let perm = crate::refinement::morton::morton_order(&flat);
    let priority: Vec<(bool, f32)> = seeds.par_iter().map(|s| gate.priority(s)).collect();
    (0..budget)
        .into_par_iter()
        .map(|b| {
            let (start, end) = (b * n / budget, (b + 1) * n / budget);
            let best = perm[start..end.max(start + 1)]
                .iter()
                .map(|&i| i as usize)
                // Ties go to the first in Morton order.
                .min_by(|&x, &y| by_priority(priority[x], priority[y]))
                .unwrap();
            seeds[best]
        })
        .collect()
}

/// Filter noisy outlier SfM seeds and thin a huge cloud:
/// 1. an error gate with separate limits for two-view and multi-view tracks
///    ([`ErrorGate`]); points without a track pass it;
/// 2. two-tier angular-normalized 3D SOR;
/// 3. equal-count Morton thinning to `max_seeds`, best tracks first
///    ([`thin_by_morton`]).
///
/// Leaves tiny test datasets (< 500 points) and `max_seeds == 0` completely untouched.
pub(super) fn filter_seeds(
    seeds: Vec<SeedPoint>,
    max_seeds: usize,
    cam_centers: &[[f32; 3]],
) -> (Vec<f32>, Vec<f32>, SeedFilterStats) {
    let raw_count = seeds.len();
    let unpack = |pts: &[SeedPoint]| -> (Vec<f32>, Vec<f32>) {
        let mut xyz = Vec::with_capacity(pts.len() * 3);
        let mut rgb = Vec::with_capacity(pts.len() * 3);
        for p in pts {
            xyz.extend_from_slice(&p.xyz);
            rgb.extend_from_slice(&p.rgb);
        }
        (xyz, rgb)
    };
    let two_view = |pts: &[SeedPoint]| pts.iter().filter(|s| s.track_len <= 2).count();
    if max_seeds == 0 || raw_count < 500 {
        let (xyz, rgb) = unpack(&seeds);
        return (
            xyz,
            rgb,
            SeedFilterStats {
                raw_count,
                after_quality: raw_count,
                sor_removed: 0,
                final_count: raw_count,
                final_two_view: two_view(&seeds),
                median_error: 0.0,
                error_cutoff: 0.0,
                two_view_cutoff: 0.0,
            },
        );
    }

    // 1. Quality gate. Two-view tracks are kept here and lose out in thinning instead,
    //    where they only fill cells no multi-view track reaches. Points without any track
    //    were not triangulated (a depth network or a scan placed them), so there is nothing
    //    to judge them by, and how many there are says nothing about the tracks.
    let gate = ErrorGate::new(&seeds);
    let (placed, tracked): (Vec<SeedPoint>, Vec<SeedPoint>) = seeds.into_iter().partition(|s| s.track_len == 0);
    let min_keep = (tracked.len() / 5).max(500).min(tracked.len());
    let filtered: Vec<SeedPoint> = tracked
        .iter()
        .filter(|s| s.track_len >= 2 && gate.passes(s))
        .copied()
        .collect();
    let mut kept = if filtered.len() >= min_keep { filtered } else { tracked };
    kept.extend(placed);
    let after_quality = kept.len();

    // 2. Two-tier angular-normalized 3D SOR: snipes isolated floaters AND larger
    //    mid-air ghost clumps while preserving genuine distant background geometry.
    let (kept, sor_removed) = remove_3d_outliers(kept, cam_centers);

    // 3. Spatial Morton-bucketed thinning, keeping the best track in every bucket.
    let kept = thin_by_morton(kept, max_seeds, &gate);

    let final_count = kept.len();
    let final_two_view = two_view(&kept);
    let (xyz, rgb) = unpack(&kept);
    let finite = |v: f32| if v.is_finite() { v } else { 0.0 };
    (
        xyz,
        rgb,
        SeedFilterStats {
            raw_count,
            after_quality,
            sor_removed,
            final_count,
            final_two_view,
            median_error: gate.median,
            error_cutoff: finite(gate.multi_view),
            two_view_cutoff: finite(gate.two_view),
        },
    )
}

#[cfg(test)]
mod sor_tests {
    use super::*;

    #[test]
    fn local_density_sor_removes_midair_floaters_and_preserves_far_buildings() {
        let mut seeds = Vec::new();
        // 1. Dense foreground wall (625 points on 25x25 grid, spacing 0.05m at z=2m)
        for ix in 0..25 {
            for iy in 0..25 {
                seeds.push(SeedPoint {
                    xyz: [ix as f32 * 0.05, iy as f32 * 0.05, 2.0],
                    rgb: [0.5, 0.5, 0.5],
                    error: 0.6,
                    track_len: 5,
                });
            }
        }
        // 2. Genuine distant building (100 points on 10x10 grid, 10x wider spacing 0.5m at z=60m)
        for ix in 0..10 {
            for iy in 0..10 {
                seeds.push(SeedPoint {
                    xyz: [ix as f32 * 0.5, iy as f32 * 0.5, 60.0],
                    rgb: [0.4, 0.4, 0.6],
                    error: 0.7,
                    track_len: 4,
                });
            }
        }
        // 3. 5 isolated mid-air floaters floating 1.2m in front of the foreground wall
        for k in 0..5 {
            seeds.push(SeedPoint {
                xyz: [0.2 + k as f32 * 0.25, 0.5, 0.8],
                rgb: [1.0, 0.0, 0.0],
                error: 0.5,
                track_len: 3,
            });
        }
        let cams = [[0.6f32, 0.6, 0.0], [0.2, 0.6, 0.0], [1.0, 0.6, 0.0]];
        let (xyz, _, stats) = filter_seeds(seeds, 10_000, &cams);
        assert_eq!(stats.sor_removed, 5, "all 5 mid-air floaters must be removed: {stats:?}");
        // Every distant building point (z == 60.0) must survive!
        let far_kept = xyz.chunks_exact(3).filter(|p| (p[2] - 60.0).abs() < 1e-3).count();
        assert_eq!(far_kept, 100, "far building must not be pruned by SOR");
        let floater_kept = xyz.chunks_exact(3).filter(|p| (p[2] - 0.8).abs() < 1e-3).count();
        assert_eq!(floater_kept, 0, "no mid-air floater may survive");
    }

    #[test]
    fn angular_normalized_sor_eliminates_large_midair_ghost_clump_while_keeping_far_wall() {
        let mut seeds = Vec::new();
        // 1. Dense foreground object (900 points on 30x30 grid, spacing 0.04m at z=3.0m)
        for ix in 0..30 {
            for iy in 0..30 {
                seeds.push(SeedPoint {
                    xyz: [(ix as f32 - 15.0) * 0.04, (iy as f32 - 15.0) * 0.04, 3.0],
                    rgb: [0.6, 0.2, 0.2],
                    error: 0.5,
                    track_len: 5,
                });
            }
        }
        // 2. Legitimate distant building (100 points on 10x10 grid, 12x wider spacing 0.48m at z=45.0m)
        for ix in 0..10 {
            for iy in 0..10 {
                seeds.push(SeedPoint {
                    xyz: [(ix as f32 - 5.0) * 0.48, (iy as f32 - 5.0) * 0.48, 45.0],
                    rgb: [0.4, 0.5, 0.6],
                    error: 0.6,
                    track_len: 4,
                });
            }
        }
        // 3. Large 25-point mid-air sparse ghost clump (> K=12!) at mid-range z=4.0m (spacing 0.50m)
        for ix in 0..5 {
            for iy in 0..5 {
                seeds.push(SeedPoint {
                    xyz: [3.0 + ix as f32 * 0.50, 2.0 + iy as f32 * 0.50, 4.0],
                    rgb: [0.12, 0.13, 0.14],
                    error: 0.5,
                    track_len: 3,
                });
            }
        }
        let cams = [[0.0f32, 0.0, 0.0], [0.5, 0.0, 0.0], [-0.5, 0.0, 0.0]];
        let (xyz, _, stats) = filter_seeds(seeds, 10_000, &cams);
        let ghost_kept = xyz.chunks_exact(3).filter(|p| (p[2] - 4.0).abs() < 1e-3).count();
        let far_kept = xyz.chunks_exact(3).filter(|p| (p[2] - 45.0).abs() < 1e-3).count();
        let fg_kept = xyz.chunks_exact(3).filter(|p| (p[2] - 3.0).abs() < 1e-3).count();
        assert_eq!(ghost_kept, 0, "large mid-air ghost clump must be eliminated: {stats:?}");
        assert_eq!(far_kept, 100, "legitimate far wall must be 100% preserved");
        assert_eq!(fg_kept, 900, "foreground surface must be 100% preserved");
    }
}

#[cfg(test)]
mod thinning_tests {
    use super::*;

    fn seed(xyz: [f32; 3], error: f32, track_len: u32) -> SeedPoint {
        SeedPoint { xyz, rgb: [0.5; 3], error, track_len }
    }

    #[test]
    fn two_view_errors_do_not_set_the_multi_view_limit() {
        // A 36×36 wall: two of every three seeds are two-view at 0.4 px, the rest
        // three-view at 1.5 px. One pooled median (0.4 px) would cap everyone at 1.2 px.
        let mut seeds = Vec::new();
        for i in 0..36 * 36 {
            let xyz = [(i % 36) as f32 * 0.05, (i / 36) as f32 * 0.05, 2.0];
            seeds.push(if i % 3 == 0 { seed(xyz, 1.5, 3) } else { seed(xyz, 0.4, 2) });
        }
        let cams = [[0.9f32, 0.9, 0.0], [0.5, 0.9, 0.0], [1.3, 0.9, 0.0]];
        let (xyz, _, stats) = filter_seeds(seeds, 10_000, &cams);
        assert_eq!(xyz.len() / 3, 36 * 36, "{stats:?}");
        assert!((stats.median_error - 1.5).abs() < 1e-6 && stats.error_cutoff == 2.5, "{stats:?}");
        assert!((stats.two_view_cutoff - 1.0).abs() < 1e-6, "{stats:?}");
    }

    #[test]
    fn synthetic_errors_pass_the_gate_and_rank_as_their_kinds_median() {
        // Multi-view errors 1.0..1.4 px (median 1.2), two-view 0.2..0.6 px (median 0.4).
        let mut seeds: Vec<SeedPoint> = (0..200).map(|i| seed([i as f32, 0., 0.], 1.0 + (i % 5) as f32 * 0.1, 3)).collect();
        seeds.extend((0..200).map(|i| seed([i as f32, 1., 0.], 0.2 + (i % 5) as f32 * 0.1, 2)));
        let gate = ErrorGate::new(&seeds);
        assert!((gate.median - 1.2).abs() < 1e-6 && (gate.two_median - 0.4).abs() < 1e-6);
        assert!((gate.two_view - 1.0).abs() < 1e-6 && gate.multi_view == 2.4);
        let p = |e: f32, t: u32| gate.priority(&seed([0.; 3], e, t));
        let pass = |e: f32, t: u32| gate.passes(&seed([0.; 3], e, t));
        assert!(pass(1e-12, 3) && pass(-1.0, 3) && pass(1e-12, 2) && pass(1.0, 2) && pass(2.4, 3));
        assert!(!pass(1.1, 2) && !pass(2.5, 3));
        for e in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(!pass(e, 3) && p(e, 3).1 == f32::INFINITY);
        }
        // Same track length: synthetic sits between measured errors below and above
        // its kind's median.
        for (t, below, above) in [(3, 1.1, 1.3), (2, 0.3, 0.5)] {
            assert!(by_priority(p(below, t), p(1e-12, t)).is_lt(), "track {t}");
            assert!(by_priority(p(1e-12, t), p(above, t)).is_lt(), "track {t}");
        }
        // Any multi-view track beats the cleanest two-view one.
        assert!(by_priority(p(gate.multi_view, 3), p(0.01, 2)).is_lt());
    }

    #[test]
    fn points_without_a_track_stay_whatever_their_share_is() {
        // A floor that photos measured, a tenth of it badly, and a wall that a network placed.
        let tracked: Vec<SeedPoint> = (0..1000).map(|i| seed([(i % 40) as f32 * 0.05, 0.0, 1.0 + (i / 40) as f32 * 0.05], if i % 10 == 0 { 9.0 } else { 1.0 }, 3)).collect();
        let cams = [[0.9f32, 0.9, 0.0], [0.5, 0.9, 0.0], [1.3, 0.9, 0.0]];
        for rows in [0, 10, 100, 250] {
            let mut seeds = tracked.clone();
            seeds.extend((0..rows * 40).map(|i| seed([(i % 40) as f32 * 0.05, 0.05 + (i / 40) as f32 * 0.05, 2.3], 0.0, 0)));
            let (_, _, stats) = filter_seeds(seeds, 100_000, &cams);
            assert_eq!(stats.after_quality, 900 + rows * 40, "{stats:?}");
            assert!(stats.final_count >= stats.after_quality * 98 / 100, "{stats:?}");
        }
        // They do not take the place of measured points that all fail either.
        let mut seeds: Vec<SeedPoint> = tracked.iter().map(|s| SeedPoint { track_len: 1, ..*s }).collect();
        seeds.extend((0..400).map(|i| seed([(i % 40) as f32 * 0.05, 0.05 + (i / 40) as f32 * 0.05, 2.3], 0.0, 0)));
        assert_eq!(filter_seeds(seeds, 100_000, &cams).2.after_quality, 1400);
    }

    #[test]
    fn thinning_keeps_the_budget_and_prefers_multi_view_tracks() {
        // 60×60 ground at 1 cm, alternating two-view (cleaner) and three-view seeds.
        let mut seeds = Vec::new();
        for ix in 0..60 {
            for iy in 0..60 {
                let two = (ix + iy) % 2 == 0;
                seeds.push(seed([ix as f32 * 0.01, iy as f32 * 0.01, 2.0], if two { 0.4 } else { 1.2 }, if two { 2 } else { 3 }));
            }
        }
        let cams = [[0.3f32, 0.3, 0.0], [0.0, 0.3, 0.0], [0.6, 0.3, 0.0]];
        let (xyz, _, stats) = filter_seeds(seeds, 1000, &cams);
        assert_eq!((stats.sor_removed, stats.final_count), (0, 1000), "{stats:?}");
        assert!(stats.final_two_view * 20 < 1000, "multi-view seeds go first: {stats:?}");
        let perm = crate::refinement::morton::morton_order(&xyz);
        assert!(perm.iter().enumerate().all(|(i, &p)| i == p as usize), "Morton order");
    }

    #[test]
    fn thinning_returns_exactly_the_budget_in_edge_cases() {
        let grid = |n: usize| -> Vec<SeedPoint> {
            (0..n).map(|i| seed([(i % 40) as f32 * 0.05, (i / 40) as f32 * 0.05, 3.0], 1.0, 3)).collect()
        };
        let gate = ErrorGate::new(&grid(1000));
        let same: Vec<SeedPoint> = (0..600).map(|_| seed([1.0, 2.0, 3.0], 1.0, 3)).collect();
        for (case, (seeds, budget)) in [(same, 100), (grid(1001), 1000), (grid(1000), 3), (grid(10), 50)].into_iter().enumerate() {
            let n = seeds.len();
            assert_eq!(thin_by_morton(seeds, budget, &gate).len(), budget.min(n), "case {case}");
        }
    }
}
