//! 16×16 adaptive spatial grid balancing for demand-driven splat growth and hard-view sampling.
//!
//! Solves two outdoor-360° failure modes:
//! 1. High-contrast intractable regions (e.g. backlit wind-blown foliage, lens flare, moving
//!    shadows) monopolizing the 3% per-refinement split budget and hard-view sampling queue.
//! 2. Sharp, already-converged regions continuing to draw growth capacity instead of
//!    redistributing budget to blurry buildings/surfaces and prioritizing the low-distortion
//!    image center during early growth.

use super::grid_gpu::{self, CellRules};
use burn::tensor::{Device, Tensor};
use serde::Serialize;
use std::collections::HashMap;

pub const GRID_N: usize = 16;
pub const GRID_CELLS: usize = GRID_N * GRID_N;

/// Minimum fraction of kept (unmasked) pixels for a 16×16 cell to count as valid.
const MIN_CELL_VALID_FRAC: f32 = 0.05;
/// Soft-cap knee relative to each frame's valid-cell mean error (`e_cap = mean * 1.35`).
const SOFT_CAP_RATIO: f32 = 1.35;
/// Adaptive solved-cell threshold relative to each frame's valid-cell mean error,
/// clamped to `[0.08, 0.32]` so it works both on clean synthetic scenes (`mean ~ 0.05`)
/// and high-detail outdoor scenes with `growth_edge_weight = 2.0` (`mean ~ 0.55`).
const SOLVED_MEAN_RATIO: f32 = 0.55;
const SOLVED_ERR_MIN: f32 = 0.08;
const SOLVED_ERR_MAX: f32 = 0.32;
/// Fixed reference threshold for `solved_pct` telemetry (`1 - cs` + edge term).
const SOLVED_TELEMETRY_THRESHOLD: f32 = 0.28;
/// Residual growth weight on solved cells (never zero so detail drift still gets corrected).
const SOLVED_MIN_WEIGHT: f32 = 0.20;
/// Minimum visits per view before stagnant-noise dampening activates.
const STAGNANT_MIN_VISITS: u32 = 4;
/// Minimum absolute cell EMA error to consider a cell stagnant (also requires `> 1.15 * view_median`).
const STAGNANT_ERR_FLOOR: f32 = 0.25;
/// Relative improvement ratio (`ema_drop / ema_err`) below which a high-error cell is stagnant.
const STAGNANT_REL_DROP: f32 = 0.020;
/// Relative improvement ratio above which a blurry cell gets a mild learnability boost.
const IMPROVING_REL_DROP: f32 = 0.025;
/// Minimum multiplier for persistently stagnant cells (foliage/glare).
const STAGNANT_MIN_WEIGHT: f32 = 0.25;
/// Maximum multiplier for actively improving blurry cells.
const IMPROVING_MAX_WEIGHT: f32 = 1.20;
/// Clamp bounds on normalized per-cell growth weights.
const MIN_CELL_WEIGHT: f32 = 0.15;
const MAX_CELL_WEIGHT: f32 = 2.20;
/// Phase 2: gentle photometric loss weighting bounds (mean-normalized to 1.0, fades to 1.0
/// before polish so final L1+SSIM is completely unweighted and seamless).
const LOSS_WEIGHT_STRENGTH: f32 = 0.30;
const LOSS_MIN_WEIGHT: f32 = 0.65;
const LOSS_MAX_WEIGHT: f32 = 1.15;
/// Tile size matching `crate::gpu::kernels::loss::BLOCK_X / BLOCK_Y`.
const LOSS_TILE_SIZE: usize = 16;
/// Fraction of highest-error cells trimmed out when scoring a view for hard-view sampling.
const VIEW_SCORE_TRIM_TOP: f32 = 0.15;
/// EMA smoothing factor for cell error and error-drop tracking.
const EMA_ALPHA: f32 = 0.30;

/// The constants above as the kernel that weighs the cells takes them.
const CELL_RULES: CellRules = CellRules {
    min_valid: MIN_CELL_VALID_FRAC,
    soft_cap: SOFT_CAP_RATIO,
    solved_ratio: SOLVED_MEAN_RATIO,
    solved_err: (SOLVED_ERR_MIN, SOLVED_ERR_MAX),
    solved_min_weight: SOLVED_MIN_WEIGHT,
    weight: (MIN_CELL_WEIGHT, MAX_CELL_WEIGHT),
    loss_weight: (LOSS_MIN_WEIGHT, LOSS_MAX_WEIGHT),
};

/// Per-view 16×16 cell history (lightweight CPU state: ~2 KB per view).
#[derive(Clone)]
struct ViewGrid {
    ema_err: [f32; GRID_CELLS],
    ema_drop: [f32; GRID_CELLS],
    stagnant_streak: [u8; GRID_CELLS],
    valid: [bool; GRID_CELLS],
    visits: u32,
}

impl Default for ViewGrid {
    fn default() -> Self {
        Self {
            ema_err: [0.0; GRID_CELLS],
            ema_drop: [0.0; GRID_CELLS],
            stagnant_streak: [0; GRID_CELLS],
            valid: [false; GRID_CELLS],
            visits: 0,
        }
    }
}

impl ViewGrid {
    fn observe(&mut self, cell_err: &[f32], cell_valid_frac: &[f32]) {
        if cell_err.len() != GRID_CELLS || cell_valid_frac.len() != GRID_CELLS {
            return;
        }
        let first = self.visits == 0;
        self.visits = self.visits.saturating_add(1);
        // Compute current-frame valid median so stagnation only flags cells genuinely above
        // the view's typical surface error (e.g. backlit foliage / flare), never normal walls.
        let mut valid_errs = Vec::with_capacity(GRID_CELLS);
        for k in 0..GRID_CELLS {
            if cell_valid_frac[k].is_finite()
                && cell_valid_frac[k] > MIN_CELL_VALID_FRAC
                && cell_err[k].is_finite()
            {
                valid_errs.push(cell_err[k].max(0.0));
            }
        }
        let view_median = if valid_errs.is_empty() {
            STAGNANT_ERR_FLOOR
        } else {
            valid_errs.sort_unstable_by(f32::total_cmp);
            valid_errs[valid_errs.len() / 2]
        };
        let stagnant_gate = (view_median * 1.15).max(STAGNANT_ERR_FLOOR);
        for k in 0..GRID_CELLS {
            let v = cell_valid_frac[k].is_finite() && cell_valid_frac[k] > MIN_CELL_VALID_FRAC;
            let e = if v && cell_err[k].is_finite() {
                cell_err[k].max(0.0)
            } else {
                0.0
            };
            self.valid[k] = v;
            if !v {
                self.ema_err[k] = 0.0;
                self.ema_drop[k] = 0.0;
                self.stagnant_streak[k] = 0;
                continue;
            }
            if first {
                self.ema_err[k] = e;
                self.ema_drop[k] = 0.0;
                self.stagnant_streak[k] = 0;
            } else {
                let drop = self.ema_err[k] - e;
                self.ema_drop[k] = (1.0 - EMA_ALPHA) * self.ema_drop[k] + EMA_ALPHA * drop;
                self.ema_err[k] = (1.0 - EMA_ALPHA) * self.ema_err[k] + EMA_ALPHA * e;
                if self.visits >= STAGNANT_MIN_VISITS
                    && self.ema_err[k] > stagnant_gate
                    && self.ema_drop[k] < STAGNANT_REL_DROP * self.ema_err[k]
                {
                    self.stagnant_streak[k] = self.stagnant_streak[k].saturating_add(1).min(12);
                } else {
                    self.stagnant_streak[k] = self.stagnant_streak[k].saturating_sub(2);
                }
            }
        }
    }

    /// Per-cell historical learnability weight: dampens persistently stagnant high-error cells
    /// (backlit swaying leaves / sun glare) while mildly boosting actively improving cells.
    fn stagnant_weight(&self, k: usize) -> f32 {
        if !self.valid[k] || self.visits < STAGNANT_MIN_VISITS {
            return 1.0;
        }
        let streak = self.stagnant_streak[k];
        if streak >= 2 {
            // Ramp smoothly from 1.0 down to STAGNANT_MIN_WEIGHT over streaks 2..=8.
            let t = ((streak - 1) as f32 / 7.0).clamp(0.0, 1.0);
            return 1.0 - t * (1.0 - STAGNANT_MIN_WEIGHT);
        }
        if self.ema_err[k] > SOLVED_ERR_MIN
            && self.ema_drop[k] > IMPROVING_REL_DROP * self.ema_err[k]
        {
            let rel = (self.ema_drop[k] / self.ema_err[k].max(1e-4)).min(0.15);
            let boost = ((rel - IMPROVING_REL_DROP) / 0.125).clamp(0.0, 1.0);
            return 1.0 + boost * (IMPROVING_MAX_WEIGHT - 1.0);
        }
        1.0
    }

    /// Trimmed-grid improvable score for view sampling: drops the top 15% highest-error cells
    /// (intractable foliage/glare outliers) and scores the remaining cells by their improvable
    /// need so hard-view sampling prioritizes blurry buildings/roads over hopeless tree canopies.
    fn trimmed_sampling_score(&self, radial: &[f32; GRID_CELLS]) -> Option<f32> {
        if self.visits == 0 {
            return None;
        }
        let mut valid_sum = 0.0f32;
        let mut valid_n = 0usize;
        for k in 0..GRID_CELLS {
            if self.valid[k] {
                valid_sum += self.ema_err[k];
                valid_n += 1;
            }
        }
        if valid_n < 8 {
            return None;
        }
        let e_good = ((valid_sum / valid_n as f32) * SOLVED_MEAN_RATIO)
            .clamp(SOLVED_ERR_MIN, SOLVED_ERR_MAX);
        let mut scores = Vec::with_capacity(valid_n);
        for k in 0..GRID_CELLS {
            if !self.valid[k] {
                continue;
            }
            let e = self.ema_err[k];
            let t = (e / e_good).clamp(0.0, 1.0);
            let w_solved = SOLVED_MIN_WEIGHT + (1.0 - SOLVED_MIN_WEIGHT) * t * t;
            let w_stag = self.stagnant_weight(k);
            scores.push(e * w_solved * w_stag * radial[k]);
        }
        scores.sort_unstable_by(f32::total_cmp);
        let trim = ((scores.len() as f32) * VIEW_SCORE_TRIM_TOP).floor() as usize;
        let keep = scores.len().saturating_sub(trim).max(1);
        let sum: f32 = scores[..keep].iter().sum();
        Some(sum / keep as f32)
    }
}

/// Output of 16×16 grid reweighting for one training step.
pub struct GridReweightOutput {
    /// Smoothly reweighted `[H, W]` growth error map (exact `-1.0` preserved on masked pixels).
    pub error_map: Tensor<2>,
    /// Optional `(view_idx, [cell_err(256), cell_valid_frac(256)])` for batched async host update.
    pub sample: Option<(usize, Tensor<1>)>,
    /// Optional `[1, tiles_h * tiles_w]` soft photometric loss weights (`[0.65, 1.15]`, mean ~1.0)
    /// aligned with `image_loss_partials`'s 16×16 tile grid; `None` once faded out for polish.
    pub tile_loss_weights: Option<Tensor<2>>,
}

/// Summary telemetry emitted periodically during training.
#[derive(Debug, Clone, Serialize)]
pub struct GridBalanceSummary {
    pub observed_views: usize,
    pub solved_pct: f32,
    pub stagnant_pct: f32,
    pub center_err: f32,
    pub edge_err: f32,
    pub progress: f32,
}

/// Manages 16×16 spatial grid balancing across all training views.
pub struct GridBalance {
    views: Vec<ViewGrid>,
    name_to_idx: HashMap<String, usize>,
    /// Precomputed normalized radius `r ∈ [0, ~1.414]` from image center for each of the 256 cells.
    cell_radius: [f32; GRID_CELLS],
}

impl GridBalance {
    pub fn new(view_names: &[String]) -> Self {
        let mut name_to_idx = HashMap::with_capacity(view_names.len());
        for (i, name) in view_names.iter().enumerate() {
            name_to_idx.insert(name.clone(), i);
        }
        let mut cell_radius = [0.0f32; GRID_CELLS];
        for r in 0..GRID_N {
            let cy = (r as f32 + 0.5) / GRID_N as f32 - 0.5;
            for c in 0..GRID_N {
                let cx = (c as f32 + 0.5) / GRID_N as f32 - 0.5;
                // Radius normalized so inscribed circle edge (|dx|=0.5 or |dy|=0.5) equals 1.0.
                cell_radius[r * GRID_N + c] = (cx * cx + cy * cy).sqrt() * 2.0;
            }
        }
        Self {
            views: vec![ViewGrid::default(); view_names.len()],
            name_to_idx,
            cell_radius,
        }
    }

    pub fn view_index(&self, name: &str) -> Option<usize> {
        self.name_to_idx.get(name).copied()
    }

    /// Compute the Center-First Radial Priority array for a given growth progress `∈ [0, 1]`.
    /// Early (`progress <= 0.35`): center (`r <= 0.55`) = `1.25×`, tapering to `0.55×` at `r >= 1.0`.
    /// Smoothly relaxes to uniform `1.0×` across `progress ∈ [0.35, 0.75]`.
    pub fn radial_weights(&self, progress: f32) -> [f32; GRID_CELLS] {
        let p = progress.clamp(0.0, 1.0);
        let relax = smoothstep(0.35, 0.75, p);
        let mut out = [1.0f32; GRID_CELLS];
        for k in 0..GRID_CELLS {
            let r = self.cell_radius[k];
            let edge_t = smoothstep(0.55, 1.0, r);
            let early = 1.25 - edge_t * (1.25 - 0.55);
            out[k] = early + relax * (1.0 - early);
        }
        out
    }

    /// CPU-side historical + radial prior weights `[GRID_CELLS]` for a view (uploaded as 1 KB).
    fn prior_weights(&self, view_idx: Option<usize>, progress: f32) -> [f32; GRID_CELLS] {
        let mut w = self.radial_weights(progress);
        if let Some(vg) = view_idx.and_then(|i| self.views.get(i)) {
            for k in 0..GRID_CELLS {
                w[k] *= vg.stagnant_weight(k);
            }
        }
        w
    }

    /// Reweight a `[H, W]` growth error map (`-1.0` on masked pixels, `>= 0.0` on kept pixels)
    /// using the 16×16 adaptive grid, returning the reweighted growth error map, optional
    /// host sample tensor, and gentle `[1, tiles]` soft photometric loss weights for `image_loss_partials`.
    pub fn reweight_error_map(
        &self,
        view_name: &str,
        error_map: Tensor<2>,
        step: u32,
        growth_stop_iter: u32,
    ) -> GridReweightOutput {
        let [h, w] = error_map.dims();
        if h < GRID_N || w < GRID_N {
            return GridReweightOutput {
                error_map,
                sample: None,
                tile_loss_weights: None,
            };
        }
        let device: Device = error_map.device();
        let view_idx = self.view_index(view_name);
        let progress = if growth_stop_iter > 0 {
            (step as f32 / growth_stop_iter as f32).clamp(0.0, 1.0)
        } else {
            1.0
        };

        // 1. Mean kept error and kept share of every cell.
        let cells = grid_gpu::cells(error_map.clone());

        // 2. Per cell: soft cap (no monopoly for foliage), less for solved cells, the host's
        //    prior (centre first, stagnant cells dampened), normalized to a mean of ~1 so freed
        //    budget moves to blurry cells while `growth_error_threshold` keeps its meaning.
        //    The gentler loss weights fade to 1 across the last 25% of growth, before polish.
        let prior = Tensor::<1>::from_floats(self.prior_weights(view_idx, progress).as_slice(), &device);
        let loss_strength = LOSS_WEIGHT_STRENGTH * (1.0 - smoothstep(0.75, 1.0, progress));
        let weights = grid_gpu::weights(cells, prior, loss_strength, CELL_RULES);

        // `[cell_err(256), cell_valid_frac(256)]` for the batched, non-blocking host update.
        let sample = view_idx.map(|idx| (idx, weights.clone().slice([0..2, 0..GRID_CELLS]).reshape([2 * GRID_CELLS])));
        let tile_loss_weights = (loss_strength > 1e-3).then(|| {
            grid_gpu::tiles(weights.clone(), h.div_ceil(LOSS_TILE_SIZE), w.div_ceil(LOSS_TILE_SIZE))
        });

        // 3. Weigh the kept pixels alone: the -1.0 of masked and sky pixels stays exact.
        GridReweightOutput {
            error_map: grid_gpu::apply(error_map, weights),
            sample,
            tile_loss_weights,
        }
    }

    /// Apply a completed batched host readback of `(view_idx, [cell_err(256), cell_valid_frac(256)])`.
    pub fn observe_batch(&mut self, view_indices: &[usize], flat_values: &[f32]) {
        let stride = GRID_CELLS * 2;
        if flat_values.len() != view_indices.len() * stride {
            return;
        }
        for (i, &view_idx) in view_indices.iter().enumerate() {
            if let Some(vg) = self.views.get_mut(view_idx) {
                let base = i * stride;
                let errs = &flat_values[base..base + GRID_CELLS];
                let valids = &flat_values[base + GRID_CELLS..base + stride];
                vg.observe(errs, valids);
            }
        }
    }

    /// Build per-view sampling scores for `order_weighted`: uses each view's trimmed 16×16
    /// improvable score when observed, falling back smoothly to the observed median for any
    /// view without grid stats yet. Returns `None` if fewer than 4 views have grid stats.
    pub fn view_sampling_scores(&self, step: u32, growth_stop_iter: u32) -> Option<Vec<f32>> {
        let progress = if growth_stop_iter > 0 {
            (step as f32 / growth_stop_iter as f32).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let radial = self.radial_weights(progress);
        let raw: Vec<Option<f32>> = self
            .views
            .iter()
            .map(|vg| vg.trimmed_sampling_score(&radial))
            .collect();
        let mut finite: Vec<f32> = raw
            .iter()
            .filter_map(|&v| v.filter(|x| x.is_finite()))
            .collect();
        if finite.len() < 4 {
            return None;
        }
        finite.sort_unstable_by(f32::total_cmp);
        let median = finite[finite.len() / 2];
        Some(
            raw.into_iter()
                .map(|v| v.filter(|x| x.is_finite()).unwrap_or(median))
                .collect(),
        )
    }

    /// Aggregate telemetry across all observed views for diagnostics and benchmarking.
    pub fn summary(&self, step: u32, growth_stop_iter: u32) -> Option<GridBalanceSummary> {
        let mut observed_views = 0usize;
        let mut total_valid = 0usize;
        let mut solved = 0usize;
        let mut stagnant = 0usize;
        let mut center_sum = 0.0f64;
        let mut center_n = 0usize;
        let mut edge_sum = 0.0f64;
        let mut edge_n = 0usize;
        for vg in &self.views {
            if vg.visits == 0 {
                continue;
            }
            observed_views += 1;
            for k in 0..GRID_CELLS {
                if !vg.valid[k] {
                    continue;
                }
                total_valid += 1;
                let e = vg.ema_err[k];
                if e < SOLVED_TELEMETRY_THRESHOLD {
                    solved += 1;
                }
                if vg.visits >= STAGNANT_MIN_VISITS && vg.stagnant_streak[k] >= 2 {
                    stagnant += 1;
                }
                if self.cell_radius[k] <= 0.55 {
                    center_sum += e as f64;
                    center_n += 1;
                } else {
                    edge_sum += e as f64;
                    edge_n += 1;
                }
            }
        }
        if observed_views == 0 || total_valid == 0 {
            return None;
        }
        let progress = if growth_stop_iter > 0 {
            (step as f32 / growth_stop_iter as f32).clamp(0.0, 1.0)
        } else {
            1.0
        };
        Some(GridBalanceSummary {
            observed_views,
            solved_pct: 100.0 * solved as f32 / total_valid as f32,
            stagnant_pct: 100.0 * stagnant as f32 / total_valid as f32,
            center_err: if center_n > 0 {
                (center_sum / center_n as f64) as f32
            } else {
                0.0
            },
            edge_err: if edge_n > 0 {
                (edge_sum / edge_n as f64) as f32
            } else {
                0.0
            },
            progress,
        })
    }
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if edge1 <= edge0 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;

    #[test]
    fn radial_weights_prioritize_center_early_and_relax_late() {
        let gb = GridBalance::new(&["v0".into()]);
        let early = gb.radial_weights(0.10);
        let mid = gb.radial_weights(0.55);
        let late = gb.radial_weights(0.85);
        // Center cell (8, 8) vs corner cell (0, 0)
        let center = 8 * GRID_N + 8;
        let corner = 0;
        assert!(early[center] > 1.20, "early center={}", early[center]);
        assert!(early[corner] < 0.60, "early corner={}", early[corner]);
        assert!(mid[center] > mid[corner] && mid[corner] > early[corner]);
        assert!((late[center] - 1.0).abs() < 1e-5);
        assert!((late[corner] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn stagnant_dampening_suppresses_stuck_foliage_but_boosts_improving_wall() {
        let mut vg = ViewGrid::default();
        let valid = [1.0f32; GRID_CELLS];
        // Cell 0 = stuck backlit foliage (0.50 every pass)
        // Cell 1 = improving building wall (0.35 -> 0.28 -> 0.22 -> 0.17 -> 0.13 -> 0.10)
        let wall_curve = [0.35f32, 0.28, 0.22, 0.17, 0.13, 0.10, 0.08];
        for &wall_e in &wall_curve {
            let mut errs = [0.02f32; GRID_CELLS];
            errs[0] = 0.50;
            errs[1] = wall_e;
            vg.observe(&errs, &valid);
        }
        let w_foliage = vg.stagnant_weight(0);
        let w_wall = vg.stagnant_weight(1);
        assert!(
            w_foliage < 0.70,
            "stagnant foliage cell should dampen, got {w_foliage}"
        );
        assert!(
            w_wall >= 1.0,
            "improving wall cell should stay >= 1.0, got {w_wall}"
        );
    }

    #[test]
    fn trimmed_view_score_prefers_blurry_building_over_sharp_scene_with_foliage_corner() {
        let mut gb = GridBalance::new(&[
            "foliage_view".into(),
            "blurry_building".into(),
            "sharp_view".into(),
            "mid_view".into(),
        ]);
        let valid = [1.0f32; GRID_CELLS];
        // Repeat 8 visits so stagnant detection kicks in on the foliage corner.
        for v in 0..8 {
            // View 0: 88% sharp (0.02), 12% stuck backlit foliage (1.20) -> high raw mean (~0.16),
            // but trimmed score should be LOW because building is already sharp!
            let mut e0 = [0.02f32; GRID_CELLS];
            for k in 0..30 {
                e0[k] = 1.20;
            }
            // View 1: uniform blurry building improving slowly (0.24 -> 0.14)
            let e1 = [0.24 - 0.014 * v as f32; GRID_CELLS];
            // View 2: already sharp everywhere
            let e2 = [0.015f32; GRID_CELLS];
            // View 3: moderate error
            let e3 = [0.09f32; GRID_CELLS];
            let mut flat = Vec::with_capacity(4 * GRID_CELLS * 2);
            for e in [&e0, &e1, &e2, &e3] {
                flat.extend_from_slice(e);
                flat.extend_from_slice(&valid);
            }
            gb.observe_batch(&[0, 1, 2, 3], &flat);
        }
        let scores = gb.view_sampling_scores(5000, 15000).unwrap();
        assert!(
            scores[1] > scores[0] * 3.0,
            "blurry building ({}) must outrank sharp-with-foliage-corner ({})",
            scores[1],
            scores[0]
        );
        assert!(
            scores[3] > scores[0],
            "moderate blurry view ({}) should outrank mostly-sharp foliage view ({})",
            scores[3],
            scores[0]
        );
    }

    #[tokio::test]
    async fn reweight_preserves_masked_sentinel_and_soft_caps_extreme_corner() {
        let device: Device = crate::gpu::test_helpers::test_device().await.into();
        let gb = GridBalance::new(&["v0".into()]);
        let h = 64usize;
        let w = 64usize;
        // Build [64, 64] map:
        // - top-left 16x16 quadrant (4x4 cells): extreme foliage error = 2.0
        // - center 16x16: blurry building = 0.25
        // - bottom-left 16x16: sharp solved wall = 0.01
        // - bottom-right 16x16: masked/sky sentinel = -1.0
        let mut raw = vec![0.10f32; h * w];
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if y < 16 && x < 16 {
                    raw[idx] = 2.0;
                } else if (24..40).contains(&y) && (24..40).contains(&x) {
                    raw[idx] = 0.25;
                } else if y >= 48 && x < 16 {
                    raw[idx] = 0.01;
                } else if y >= 48 && x >= 48 {
                    raw[idx] = -1.0;
                }
            }
        }
        let map = Tensor::<2>::from_data(TensorData::new(raw, [h, w]), &device);
        let res = gb.reweight_error_map("v0", map.clone(), 1500, 15000);
        assert!(res.sample.is_some());
        let tile_w = res
            .tile_loss_weights
            .expect("soft loss weights active during early growth");
        assert_eq!(tile_w.dims(), [1, (h / 16) * (w / 16)]);
        let tw_vals = tile_w
            .into_data_async()
            .await
            .unwrap()
            .try_into_vec::<f32>()
            .unwrap();
        for &tw in &tw_vals {
            assert!(
                (LOSS_MIN_WEIGHT - 1e-4..=LOSS_MAX_WEIGHT + 1e-4).contains(&tw),
                "soft loss weight out of gentle bounds: {tw}"
            );
        }
        // Soft loss weights must fade out completely by growth_stop_iter.
        let late = gb.reweight_error_map("v0", map, 15000, 15000);
        assert!(late.tile_loss_weights.is_none());

        let out = res
            .error_map
            .into_data_async()
            .await
            .unwrap()
            .try_into_vec::<f32>()
            .unwrap();
        // 1. Masked pixels must stay exact -1.0.
        for y in 48..64 {
            for x in 48..64 {
                assert_eq!(out[y * w + x], -1.0, "sentinel broken at ({x},{y})");
            }
        }
        // 2. Foliage corner ratio (out / raw) must be much lower than center building ratio.
        let foliage_ratio = out[4 * w + 4] / 2.0;
        let center_ratio = out[32 * w + 32] / 0.25;
        let solved_ratio = out[56 * w + 8] / 0.01;
        assert!(
            center_ratio > foliage_ratio * 2.0,
            "center ({center_ratio:.3}) should get >2x weight ratio of foliage ({foliage_ratio:.3})"
        );
        assert!(
            center_ratio > solved_ratio * 2.0,
            "center blurry ({center_ratio:.3}) should get >2x weight ratio of solved ({solved_ratio:.3})"
        );
    }

    /// The same reweighting from single tensor operations, as the reference of the kernels.
    fn reference(gb: &GridBalance, view_idx: Option<usize>, error_map: Tensor<2>, progress: f32) -> GridReweightOutput {
        use burn::tensor::{module::{adaptive_avg_pool2d, interpolate}, ops::{InterpolateMode, InterpolateOptions}};
        let [h, w] = error_map.dims();
        let device = error_map.device();
        // 1. Reduce kept pixel error and valid mask into [1, 2, 16, 16] on GPU.
        let valid_px = error_map.clone().greater_equal_elem(0.0).float();
        let pos_err = error_map.clone().clamp_min(0.0);
        let stacked = Tensor::stack::<3>(vec![pos_err, valid_px.clone()], 0).unsqueeze_dim::<4>(0);
        let pooled = adaptive_avg_pool2d(stacked, [GRID_N, GRID_N]);
        let cell_err_sum = pooled.clone().slice([0..1, 0..1, 0..GRID_N, 0..GRID_N]);
        let cell_valid_frac = pooled.slice([0..1, 1..2, 0..GRID_N, 0..GRID_N]);
        let cell_valid = cell_valid_frac
            .clone()
            .greater_elem(MIN_CELL_VALID_FRAC)
            .float();
        let cell_err = (cell_err_sum / cell_valid_frac.clone().clamp_min(1e-4)) * cell_valid.clone();

        // Pack [cell_err(256), cell_valid_frac(256)] for batched non-blocking host update.
        let sample = view_idx.map(|idx| {
            let stats = Tensor::cat(
                vec![
                    cell_err.clone().reshape([GRID_CELLS]),
                    cell_valid_frac.reshape([GRID_CELLS]),
                ],
                0,
            );
            (idx, stats)
        });

        // 2. Per-cell Soft Cap (anti-foliage monopoly) + Solved-Cell Attenuation on GPU.
        let valid_count = cell_valid.clone().sum().clamp_min(1.0);
        let mean_err = (cell_err.clone().sum() / valid_count.clone()).clamp_min(0.04);
        let e_cap = (mean_err.clone() * SOFT_CAP_RATIO).reshape([1, 1, 1, 1]);
        // capped / e = 1 / (1 + e / e_cap): smoothly bounds extreme cells without dividing by e.
        let w_cap = (cell_err.clone() / e_cap + 1.0).recip();

        let e_good = (mean_err * SOLVED_MEAN_RATIO)
            .clamp(SOLVED_ERR_MIN, SOLVED_ERR_MAX)
            .reshape([1, 1, 1, 1]);
        let t_solved = (cell_err / e_good).clamp(0.0, 1.0);
        let w_solved =
            t_solved.clone() * t_solved * (1.0 - SOLVED_MIN_WEIGHT) + SOLVED_MIN_WEIGHT;

        // 3. Upload 256-float CPU prior (Center-First Radial × Stagnant-Noise Dampening).
        let prior_host = gb.prior_weights(view_idx, progress);
        let w_prior = Tensor::<4>::from_data(
            TensorData::new(prior_host.to_vec(), [1, 1, GRID_N, GRID_N]),
            &device,
        );

        // 4. Normalize valid cell weights to mean ~1.0 so freed budget redistributes to blurry cells
        //    while preserving V8 `growth_error_threshold` calibration.
        let w_raw = w_cap * w_solved * w_prior;
        let mean_w = ((w_raw.clone() * cell_valid.clone()).sum() / valid_count.clone()).clamp_min(0.10);
        let w_cell = (w_raw / mean_w.reshape([1, 1, 1, 1])).clamp(MIN_CELL_WEIGHT, MAX_CELL_WEIGHT);

        // Phase 2: Gentle bilinear photometric loss tile weights [1, tiles_h * tiles_w],
        // smoothly fading to 1.0 across the final 25% of growth before polish begins.
        let loss_strength = LOSS_WEIGHT_STRENGTH * (1.0 - smoothstep(0.75, 1.0, progress));
        let tile_loss_weights = (loss_strength > 1e-3).then(|| {
            let tiles_h = h.div_ceil(LOSS_TILE_SIZE);
            let tiles_w = w.div_ceil(LOSS_TILE_SIZE);
            let w_soft_raw = ((w_cell.clone() - 1.0) * loss_strength + 1.0)
                .clamp(LOSS_MIN_WEIGHT, LOSS_MAX_WEIGHT);
            let soft_mean = ((w_soft_raw.clone() * cell_valid.clone()).sum() / valid_count)
                .clamp_min(0.50);
            let w_soft = (w_soft_raw / soft_mean.reshape([1, 1, 1, 1]))
                .clamp(LOSS_MIN_WEIGHT, LOSS_MAX_WEIGHT);
            let w_soft_grid = w_soft * cell_valid.clone() + (cell_valid.clone().neg() + 1.0);
            interpolate(
                w_soft_grid,
                [tiles_h, tiles_w],
                InterpolateOptions::new(InterpolateMode::Bilinear),
            )
            .reshape([1, tiles_h * tiles_w])
        });

        // Fill invalid border cells with 1.0 before bilinear upsample to prevent border bleed.
        let w_grid = w_cell * cell_valid.clone() + (cell_valid.neg() + 1.0);
        let w_px = interpolate(
            w_grid,
            [h, w],
            InterpolateOptions::new(InterpolateMode::Bilinear),
        )
        .reshape([h, w]);

        // Apply weights ONLY to valid pixels; preserve exact -1.0 sentinel on masked/sky pixels.
        let out = error_map.clone() * w_px * valid_px.clone()
            + error_map * (valid_px.neg() + 1.0);
        GridReweightOutput {
            error_map: out,
            sample,
            tile_loss_weights,
        }
    }

    #[tokio::test]
    async fn kernels_match_the_reference() {
        let device: Device = crate::gpu::test_helpers::test_device().await.into();
        let mut gb = GridBalance::new(&["v".into()]);
        for i in 0..6 {
            let errs: Vec<f32> = (0..GRID_CELLS).map(|k| 0.1 + (k % 7) as f32 * 0.09 - 0.01 * i as f32).collect();
            let flat: Vec<f32> = errs.into_iter().chain([1.; GRID_CELLS]).collect();
            gb.observe_batch(&[0], &flat);
        }
        // Sizes the grid divides, sizes it does not, and cells without a kept pixel.
        for (h, w) in [(64usize, 96usize), (135, 203), (17, 31)] {
            let raw: Vec<f32> = (0..h * w)
                .map(|i| {
                    let (y, x) = (i / w, i % w);
                    if y * 4 < h && x * 3 < w || (i * 7919) % 11 == 0 { -1. } else { ((i * 2654435761) % 1000) as f32 / 1000. * (x as f32 / w as f32) }
                })
                .collect();
            let map = Tensor::<2>::from_data(burn::tensor::TensorData::new(raw, [h, w]), &device);
            for step in [300u32, 9000, 15000] {
                let a = gb.reweight_error_map("v", map.clone(), step, 15000);
                let b = reference(&gb, Some(0), map.clone(), step as f32 / 15000.);
                assert_eq!(a.tile_loss_weights.is_some(), b.tile_loss_weights.is_some());
                let mut pairs = vec![(a.error_map.reshape([h * w]), b.error_map.reshape([h * w])), (a.sample.unwrap().1, b.sample.unwrap().1)];
                if let (Some(a), Some(b)) = (a.tile_loss_weights, b.tile_loss_weights) {
                    let n = a.dims()[1];
                    pairs.push((a.reshape([n]), b.reshape([n])));
                }
                for (k, (a, b)) in pairs.into_iter().enumerate() {
                    let a = a.into_data_async().await.unwrap().try_into_vec::<f32>().unwrap();
                    let b = b.into_data_async().await.unwrap().try_into_vec::<f32>().unwrap();
                    for (i, (a, b)) in a.iter().zip(&b).enumerate() {
                        assert!((a - b).abs() <= 2e-5 * b.abs().max(1.), "{h}x{w} step {step} output {k} at {i}: {a} != {b}");
                    }
                }
            }
        }
    }
}
