//! Splats near the cameras (experiment, off by default).
//!
//! Two artefacts on an outdoor 360 walk sit where few cameras can judge them:
//!
//! - **Near the lens**: faint discs a fraction of a capture spacing in front of one
//!   capture, far from any seed, that only that capture sees. They paint what one
//!   photo has and the others do not, and from that camera they lay a haze over the
//!   view (10% of the light through an opening on the 0055 walk).
//! - **Swollen**: splats whose longest axis spans a large angle from the nearest
//!   camera, half opaque, whose tails spill past the surface they belong to over
//!   whatever lies next to it (a curtain spilling over the opening beside it, 9%).
//!
//! `--near-prune F` removes splats closer to a camera than F capture spacings and
//! farther than [`SEED_SPACINGS`] seed spacings from every seed. `--max-angle A` caps
//! every axis at A radians seen from the nearest camera.
use rayon::prelude::*;

/// A splat this many seed spacings from every seed is not on a seeded surface.
pub(crate) const SEED_SPACINGS: f32 = 3.;
/// End-of-growth cleanup: within this many capture spacings of a camera...
pub(crate) const CLEANUP_CAPTURES: f32 = 3.;
/// ...and farther than this many seed spacings from every seed.
pub(crate) const CLEANUP_SPACINGS: f32 = 5.;

pub(crate) struct NearCameras {
    /// Capture centres (paired lenses merged).
    centres: Vec<glam::Vec3>,
    /// Median distance from a capture to the nearest other one.
    pub(crate) capture_spacing: f32,
    /// Median seed spacing.
    pub(crate) seed_spacing: f32,
    /// Seeds hashed by cells of `cell` scene units.
    cell: f32,
    grid: std::collections::HashMap<(i32, i32, i32), Vec<[f32; 3]>>,
}

impl NearCameras {
    pub(crate) fn build(seeds: &[f32], cams: &[(crate::dataset::camera::Camera, glam::UVec2)]) -> Option<Self> {
        // Lenses of one capture sit a few centimetres apart: merge centres closer than
        // a tenth of the typical step between them.
        let all: Vec<glam::Vec3> = cams.iter().map(|(c, _)| c.position).collect();
        if all.len() < 2 { return None; }
        let nearest = |p: glam::Vec3, set: &[glam::Vec3], skip: f32| set.iter()
            .map(|q| q.distance(p)).filter(|d| *d > skip).fold(f32::INFINITY, f32::min);
        let mut raw: Vec<f32> = all.iter().map(|&p| nearest(p, &all, 0.)).filter(|d| d.is_finite()).collect();
        if raw.is_empty() { return None; }
        let mid = raw.len() / 2;
        let lens_gap = *raw.select_nth_unstable_by(mid, f32::total_cmp).1;
        let mut centres: Vec<glam::Vec3> = Vec::new();
        for p in all {
            if centres.iter().all(|c| c.distance(p) > 3. * lens_gap) { centres.push(p); }
        }
        let mut gaps: Vec<f32> = centres.iter().map(|&p| nearest(p, &centres, 0.)).filter(|d| d.is_finite()).collect();
        if gaps.is_empty() { return None; }
        let mid = gaps.len() / 2;
        let capture_spacing = *gaps.select_nth_unstable_by(mid, f32::total_cmp).1;
        let near = super::neighbors::nearest(seeds);
        let point = |i: usize| glam::Vec3::from_slice(&seeds[i * 3..i * 3 + 3]);
        let step = (near.len() / 100_000).max(1);
        let mut spacings: Vec<f32> = (0..near.len()).step_by(step)
            .map(|i| point(i).distance(point(near[i][0] as usize))).filter(|d| d.is_finite() && *d > 0.).collect();
        if spacings.is_empty() { return None; }
        let mid = spacings.len() / 2;
        let seed_spacing = *spacings.select_nth_unstable_by(mid, f32::total_cmp).1;
        let cell = SEED_SPACINGS * seed_spacing;
        let mut grid: std::collections::HashMap<(i32, i32, i32), Vec<[f32; 3]>> = Default::default();
        for s in seeds.chunks_exact(3) {
            let key = ((s[0] / cell).floor() as i32, (s[1] / cell).floor() as i32, (s[2] / cell).floor() as i32);
            grid.entry(key).or_default().push([s[0], s[1], s[2]]);
        }
        Some(Self { centres, capture_spacing, seed_spacing, cell, grid })
    }

    /// Distance to the nearest capture centre.
    pub(crate) fn camera_distance(&self, p: [f32; 3]) -> f32 {
        let p = glam::Vec3::from(p);
        self.centres.iter().map(|c| c.distance_squared(p)).fold(f32::INFINITY, f32::min).sqrt()
    }

    /// Whether a seed lies within [`SEED_SPACINGS`] seed spacings.
    pub(crate) fn seeded(&self, p: [f32; 3]) -> bool {
        let r2 = self.cell * self.cell;
        let k = [0, 1, 2].map(|a| (p[a] / self.cell).floor() as i32);
        for dx in -1..=1 { for dy in -1..=1 { for dz in -1..=1 {
            if let Some(list) = self.grid.get(&(k[0] + dx, k[1] + dy, k[2] + dz))
                && list.iter().any(|s| (0..3).map(|a| (s[a] - p[a]).powi(2)).sum::<f32>() <= r2)
            {
                return true;
            }
        }}}
        false
    }

    /// Whether a seed lies within `radius` (any radius; cells are searched as needed).
    pub(crate) fn seeded_within(&self, p: [f32; 3], radius: f32) -> bool {
        let r2 = radius * radius;
        let reach = (radius / self.cell).ceil() as i32;
        let k = [0, 1, 2].map(|a| (p[a] / self.cell).floor() as i32);
        for dx in -reach..=reach { for dy in -reach..=reach { for dz in -reach..=reach {
            if let Some(list) = self.grid.get(&(k[0] + dx, k[1] + dy, k[2] + dz))
                && list.iter().any(|s| (0..3).map(|a| (s[a] - p[a]).powi(2)).sum::<f32>() <= r2)
            {
                return true;
            }
        }}}
        false
    }

    /// End-of-growth cleanup: faint splats near the cameras, off every seeded surface.
    pub(crate) fn faint_off_surface(&self, means: &[f32], opacity: &[f32], max_opacity: f32) -> Vec<bool> {
        let (near, off) = (CLEANUP_CAPTURES * self.capture_spacing, CLEANUP_SPACINGS * self.seed_spacing);
        means.par_chunks(3).zip(opacity.par_iter()).map(|(m, &o)| {
            let p = [m[0], m[1], m[2]];
            o < max_opacity && self.camera_distance(p) < near && !self.seeded_within(p, off)
        }).collect()
    }

    /// Per splat (`means` `[N * 3]`): the nearest capture distance, on every core.
    pub(crate) fn camera_distances(&self, means: &[f32]) -> Vec<f32> {
        means.par_chunks(3).map(|m| self.camera_distance([m[0], m[1], m[2]])).collect()
    }

    /// Splats closer than `factor` capture spacings to a camera and off every seeded surface.
    pub(crate) fn near_lens(&self, means: &[f32], distances: &[f32], factor: f32) -> Vec<bool> {
        let limit = factor * self.capture_spacing;
        means.par_chunks(3).zip(distances.par_iter())
            .map(|(m, &d)| d < limit && !self.seeded([m[0], m[1], m[2]])).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::camera::Camera;

    #[test]
    fn near_lens_splats_off_the_seeds_are_found_and_seeded_ones_kept() {
        // A floor of seeds at z = 0, captures every metre at 1.6 m, two lenses 2 cm apart.
        let seeds: Vec<f32> = (0..40_000).flat_map(|i| [(i % 200) as f32 * 0.05, (i / 200) as f32 * 0.05 - 5., 0.]).collect();
        let cams: Vec<_> = (0..10).flat_map(|i| [0., 0.02].map(|o| (Camera { position: glam::vec3(i as f32 + o, 0., 1.6), ..Default::default() }, glam::uvec2(8, 8)))).collect();
        let near = NearCameras::build(&seeds, &cams).unwrap();
        assert!((near.capture_spacing - 1.).abs() < 0.05, "{}", near.capture_spacing);
        assert!((near.seed_spacing - 0.05).abs() < 0.01, "{}", near.seed_spacing);
        let means = [3.3, 0., 1.6,   3.3, 0., 0.01,   5.5, 4.5, 1.6];
        let d = near.camera_distances(&means);
        assert!((d[0] - 0.3).abs() < 1e-4);
        // In front of a lens off the seeds; on the floor; far from every camera.
        assert_eq!(near.near_lens(&means, &d, 0.6), vec![true, false, false]);
        // End cleanup: faint and off the seeds near the path goes; opaque, seeded or far stays.
        let means = [3.3, 0., 1.6,   3.3, 0., 1.6,   3.3, 0., 0.01,   40., 0., 1.6];
        let opacity = [0.1, 0.6, 0.1, 0.1];
        assert_eq!(near.faint_off_surface(&means, &opacity, 0.2), vec![true, false, false, false]);
        assert!(near.seeded_within([3.3, 0., 0.2], 0.25) && !near.seeded_within([3.3, 0., 0.4], 0.25));
    }
}
