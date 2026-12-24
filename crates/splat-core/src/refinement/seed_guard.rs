//! Seed guard: keep the ground from growing downward where no seed is.
//!
//! The seeds only start training; nothing after the first step looked at them.
//! A surface the training renders slightly transparent (asphalt, a plain floor)
//! is made opaque as easily by dark splats behind it as by its own. Nothing
//! sees those splats directly, so nothing removes them; Adam gives their tiny
//! gradients full-size steps, position noise walks the faint ones, and growth
//! keeps splitting them: the floor grows downward into space without a single
//! seed. On a 0058 OSV street, 7% of 9.4 M splats lay more than a metre under
//! the ground's lowest seed; without them the road was only 0.90-0.97 opaque.
//!
//! Each guard camera (up to [`MAX_VIEWS`] training cameras) votes on a splat:
//!
//! - **support**: it lies on or in front of the nearest seeds in its direction;
//! - **behind**: it lies past the nearest *and* the farthest seeds in its
//!   direction, and the camera looks down at it more steeply than
//!   [`DOWN_DEGREES`];
//! - **free**: no seeds in its direction;
//! - nothing otherwise, and nothing from cameras that do not see it.
//!
//! A splat with [`MIN_BEHIND`] behind votes and no support is **hidden** and
//! pruned; with one behind vote and no support it is **buried** and may not
//! split. Both spare *open* splats, free to [`MIN_BEHIND`] cameras.
//!
//! Only the ground is trusted as a wall. Desktop 3.0.13/3.0.14 also counted a
//! splat past the nearest seeds in any direction, and kept every splat far
//! from the seeds from splitting. Through foliage, past an edge, out of a
//! window or beyond a cropped point cloud the scene goes on behind the nearest
//! seeds, so those rules pruned or starved the far background and the sky; the
//! training views then drew them on large hazy splats near the cameras, a fog
//! in every other view. Replayed on a 3.0.7 model of a campus walk the old
//! hidden rule took 767 k splats, 128 k of them clearly above the ground (2 dB
//! on the training views); this one takes 449 k, 94% of the layer under the
//! ground and 206 splats above it (`docs/training.md`).
//!
//! Each camera keeps a coarse map of the seeds in every direction (octahedral,
//! [`RES`]² cells over the sphere): the second nearest and the second farthest
//! seed distance of a cell, so one stray seed does not count. A cell with fewer
//! than two seeds takes its 4 x 4 block's; a block with fewer than two is free.
//! Down is where the cameras' image y axes agree; without agreement the guard
//! says nothing.
use crate::dataset::camera::Camera;
use crate::gpu::later::Later;
use crate::rendering::kernels::camera_model::CameraModel;
use rayon::prelude::*;

/// Map cells per side; a cell is about 1.6 degrees.
pub(crate) const RES: u32 = 128;
/// Fine cells per coarse cell side, for sparse directions.
const COARSE: usize = 4;
/// Cameras that must see a splat behind the seeds before it is pruned.
pub(crate) const MIN_BEHIND: u32 = 3;
/// Behind means beyond the seed distance by this share of it...
const RELATIVE: f32 = 0.15;
/// ...plus this many median seed spacings (seed noise and splat extent).
const SPACINGS: f32 = 3.5;
/// Cameras closer than this many spacings to a splat say nothing.
const NEAR_SPACINGS: f32 = 5.;
/// Only a camera looking down more steeply than this sees through the ground.
pub(crate) const DOWN_DEGREES: f32 = 20.;
/// The cameras agree on down when their image y axes average at least this long
/// (handles handheld 360° walks with ±35°–45° roll/pitch variation).
const DOWN_AGREEMENT: f32 = 0.60;
/// Minimum raw vector agreement before attempting a 45°-inlier trimmed mean.
const DOWN_TRIM_SEED: f32 = 0.40;
/// Floats per camera: position, unit optical axis, cos(half field of view), unused.
const LANES: usize = 8;
/// Cameras the guard walks at most (an even subset of the training views).
pub(crate) const MAX_VIEWS: usize = 160;

/// Per-camera seed distance maps; derived from the dataset, never checkpointed.
pub(crate) struct SeedDepth {
    table: Vec<f32>,
    /// `views * RES * RES * 2`: per direction the second nearest and the second farthest
    /// seed distance (of the coarse cell where the fine one has fewer than two seeds),
    /// or -1 when free.
    maps: Vec<f32>,
    /// World down, where the cameras' image y axes agree.
    pub(crate) down: Option<glam::Vec3>,
    pub(crate) views: u32,
    /// Absolute behind margin and near-camera cut-off, in scene units.
    pub(crate) margin: f32,
    pub(crate) near: f32,
}

/// What the guard cameras say about one splat.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Tally {
    /// Cameras looking down at it through the ground.
    pub behind: u32,
    /// Cameras that see it on or in front of the nearest seeds.
    pub support: u32,
    /// Cameras that see it in a direction without seeds.
    pub free: u32,
}

impl Tally {
    /// Seen in seedless directions by a few cameras: sky or background past the seeds.
    fn open(&self) -> bool { self.free >= MIN_BEHIND }
    pub(crate) fn hidden(&self) -> bool { self.behind >= MIN_BEHIND && self.support == 0 && !self.open() }
    pub(crate) fn buried(&self) -> bool { self.behind >= 1 && self.support == 0 && !self.open() }
}

/// Per-splat verdicts of [`SeedDepth::judge`].
pub(crate) struct Verdict {
    pub hidden: Vec<bool>,
    pub buried: Vec<bool>,
}

/// [`SeedDepth::judge`] a few splats at a time, on a copy of their places from some steps before
/// the refinement that uses the verdicts: next to the margins, a splat hardly moves in these steps.
pub(crate) struct GuardSearch {
    means: Later<Vec<f32>>,
    verdict: Verdict,
}

impl GuardSearch {
    pub async fn start(splats: &crate::rendering::Splats) -> Self {
        let means = splats.means();
        let read = async move { means.into_data_async().await.expect("splat means").try_into_vec::<f32>().expect("f32 means") };
        Self { means: Later::start(read).await, verdict: Verdict { hidden: vec![], buried: vec![] } }
    }

    /// Does `1/parts` of what is left, or looks whether the copy has arrived.
    pub async fn advance(mut self, guard: &SeedDepth, parts: u32) -> Self {
        match self.means {
            Later::Ready(means) => {
                let from = self.verdict.hidden.len();
                let count = (means.len() / 3 - from).div_ceil(parts.max(1) as usize);
                let part = guard.judge(&means[from * 3..(from + count) * 3]);
                self.verdict.hidden.extend(part.hidden);
                self.verdict.buried.extend(part.buried);
                self.means = Later::Ready(means);
            }
            coming => self.means = coming.poll().await,
        }
        self
    }

    pub async fn finish(mut self, guard: &SeedDepth) -> Verdict {
        self.means = Later::Ready(self.means.get().await);
        self.advance(guard, 1).await.verdict
    }
}

/// Octahedral cell of a direction (need not be unit length).
pub(crate) fn cell(d: [f32; 3]) -> usize {
    let l1 = d[0].abs() + d[1].abs() + d[2].abs();
    if !(l1 > 0.) { return 0; }
    let (mut x, mut y, z) = (d[0] / l1, d[1] / l1, d[2] / l1);
    if z < 0. {
        let sign = |v: f32| if v >= 0. { 1. } else { -1. };
        (x, y) = ((1. - y.abs()) * sign(x), (1. - x.abs()) * sign(y));
    }
    let index = |v: f32| (((v + 1.) * 0.5 * RES as f32).floor() as i64).clamp(0, RES as i64 - 1) as usize;
    index(x) * RES as usize + index(y)
}

/// Half field of view as a cone around the optical axis.
fn half_fov(camera: &Camera) -> f32 {
    let half = match camera.camera_model {
        CameraModel::Pinhole => ((camera.fov_x / 2.).tan().hypot((camera.fov_y / 2.).tan())).atan(),
        // A fisheye image is a circle inside the frame.
        _ => camera.fov_x.min(camera.fov_y) / 2.,
    };
    half.min(crate::dataset::camera::max_render_theta(&camera.camera_model)).min(std::f64::consts::PI) as f32
}

/// Keeps the two smallest values of a stream.
fn two_smallest(b: &mut [f32; 2], d: f32) {
    if d < b[0] { *b = [d, b[0]]; } else if d < b[1] { b[1] = d; }
}

/// Keeps the two largest values of a stream.
fn two_largest(b: &mut [f32; 2], d: f32) {
    if d > b[0] { *b = [d, b[0]]; } else if d > b[1] { b[1] = d; }
}

/// Robust camera-Y down estimate: accepts direct agreement >= `DOWN_AGREEMENT`,
/// or a trimmed inlier mean (within 45° of the coarse direction, >= 50% inliers).
fn estimate_camera_down(cams: &[&(Camera, glam::UVec2)]) -> Option<glam::Vec3> {
    if cams.is_empty() {
        return None;
    }
    let n = cams.len() as f32;
    let ys: Vec<glam::Vec3> = cams.iter().map(|(c, _)| c.rotation * glam::Vec3::Y).collect();
    let sum: glam::Vec3 = ys.iter().copied().sum();
    let len = sum.length();
    if len >= DOWN_AGREEMENT * n {
        return Some(sum / len);
    }
    if len >= DOWN_TRIM_SEED * n {
        let dir = sum / len;
        let cos45 = std::f32::consts::FRAC_1_SQRT_2;
        let mut trimmed = glam::Vec3::ZERO;
        let mut inliers = 0usize;
        for &y in &ys {
            if y.dot(dir) >= cos45 {
                trimmed += y;
                inliers += 1;
            }
        }
        if inliers * 2 >= cams.len() && trimmed.length() >= DOWN_AGREEMENT * inliers as f32 {
            return Some(trimmed.normalize());
        }
    }
    None
}

impl SeedDepth {
    /// `None` without enough seeds to measure their spacing.
    pub(crate) fn build(seeds: &[f32], cams: &[(Camera, glam::UVec2)]) -> Option<Self> {
        Self::build_with_down(seeds, cams, None)
    }

    /// Like [`SeedDepth::build`], using `down_override` (e.g. from POMap `orientation.json`)
    /// when supplied and valid, falling back to robust camera-Y agreement otherwise.
    pub(crate) fn build_with_down(
        seeds: &[f32],
        cams: &[(Camera, glam::UVec2)],
        down_override: Option<glam::Vec3>,
    ) -> Option<Self> {
        let near = super::neighbors::nearest(seeds);
        if near.is_empty() || cams.is_empty() { return None; }
        let point = |i: usize| glam::Vec3::from_slice(&seeds[i * 3..i * 3 + 3]);
        let step = (near.len() / 100_000).max(1);
        let mut gaps: Vec<f32> = (0..near.len()).step_by(step)
            .map(|i| point(i).distance(point(near[i][0] as usize))).filter(|d| d.is_finite() && *d > 0.).collect();
        if gaps.is_empty() { return None; }
        let middle = gaps.len() / 2;
        let spacing = *gaps.select_nth_unstable_by(middle, f32::total_cmp).1;
        let cells = (RES * RES) as usize;
        // Every camera is walked for every splat on the host: an even subset at most.
        let cams: Vec<_> = cams.iter().step_by(cams.len().div_ceil(MAX_VIEWS)).collect();
        let table: Vec<f32> = cams.iter().flat_map(|(camera, _)| {
            let p = camera.position;
            let axis = camera.rotation * glam::Vec3::Z;
            [p.x, p.y, p.z, axis.x, axis.y, axis.z, half_fov(camera).cos(), 0.]
        }).collect();
        debug_assert_eq!(table.len(), cams.len() * LANES);
        let maps: Vec<f32> = cams.par_iter().flat_map_iter(|(camera, _)| {
            let (p, axis, cos_half) = (camera.position, camera.rotation * glam::Vec3::Z, half_fov(camera).cos());
            let mut nearest = vec![[f32::INFINITY; 2]; cells];
            let mut farthest = vec![[f32::NEG_INFINITY; 2]; cells];
            for seed in seeds.chunks_exact(3) {
                let d = glam::Vec3::from_slice(seed) - p;
                let distance = d.length();
                if !(distance > 0.) || d.dot(axis) < cos_half * distance { continue; }
                let c = cell(d.to_array());
                two_smallest(&mut nearest[c], distance);
                two_largest(&mut farthest[c], distance);
            }
            // A cell too sparse for two seeds takes its 4 x 4 block's (6.4 degrees), so only
            // directions without seeds over the whole block are free: the ground straight
            // under a camera is sparse in fine cells, the sky is empty in coarse ones.
            let side = RES as usize / COARSE;
            let block = move |i: usize| (i / RES as usize / COARSE) * side + (i % RES as usize) / COARSE;
            let mut coarse_nearest = vec![[f32::INFINITY; 2]; side * side];
            let mut coarse_farthest = vec![[f32::NEG_INFINITY; 2]; side * side];
            for i in 0..cells {
                for d in nearest[i] { two_smallest(&mut coarse_nearest[block(i)], d); }
                for d in farthest[i] { two_largest(&mut coarse_farthest[block(i)], d); }
            }
            (0..cells).flat_map(move |i| {
                let (near, far) = if nearest[i][1].is_finite() { (nearest[i][1], farthest[i][1]) }
                    else { (coarse_nearest[block(i)][1], coarse_farthest[block(i)][1]) };
                if near.is_finite() { [near, far.max(near)] } else { [-1., -1.] }
            }).collect::<Vec<_>>()
        }).collect();
        // Down: explicit/orientation override when available, else robust camera-Y agreement.
        let down = down_override
            .filter(|d| d.is_finite() && d.length_squared() > 1e-6)
            .map(|d| d.normalize())
            .or_else(|| estimate_camera_down(&cams));
        Some(Self { table, maps, down, views: cams.len() as u32, margin: spacing * SPACINGS, near: spacing * NEAR_SPACINGS })
    }

    /// The two verdicts for `means` (`[N * 3]` on the host), on every core.
    ///
    /// Runs on the host on purpose. The first version was a GPU kernel, and the one
    /// 12 M-splat run made with it ended with 61 splats whose SH coefficients reached
    /// 1e13, each on an odd lane of the packed BF16 first moment, as if words had been
    /// overwritten with the kernel's 1.0 and 0.0 output. No earlier run had a
    /// coefficient above 9. The cause was not found; this pass touches no device memory.
    ///
    /// One supporting camera, or enough free ones, settle a splat, so its other cameras are
    /// not asked. Neighbours in the list are mostly neighbours in space: the camera that
    /// settled the last splat is asked first. In a browser this runs on a single core.
    pub(crate) fn judge(&self, means: &[f32]) -> Verdict {
        let (hidden, buried) = means.par_chunks(3 * 4096).flat_map_iter(|block| {
            let mut first = 0;
            block.chunks_exact(3).map(|m| {
                let t = self.settle([m[0], m[1], m[2]], &mut first);
                (t.hidden(), t.buried())
            }).collect::<Vec<_>>()
        }).unzip();
        Verdict { hidden, buried }
    }

    /// The votes on a splat at `m` up to where they decide it, `first`'s before the others'.
    fn settle(&self, m: [f32; 3], first: &mut usize) -> Tally {
        let mut t = Tally::default();
        let Some(down) = self.down else { return t };
        if !m.iter().all(|v| v.is_finite()) { return t; }
        let (views, steep) = (self.views as usize, DOWN_DEGREES.to_radians().sin());
        for k in 0..views {
            // `first`, and then the others in order.
            let v = match k { 0 => *first, k if k <= *first => k - 1, k => k };
            self.vote(v, m, down, steep, &mut t);
            if t.support > 0 { *first = v; }
            if t.support > 0 || t.open() { break; }
        }
        t
    }

    /// Adds how camera `v` sees a splat at `m`.
    #[inline(always)]
    fn vote(&self, v: usize, m: [f32; 3], down: glam::Vec3, steep: f32, t: &mut Tally) {
        let c: &[f32; LANES] = self.table[v * LANES..][..LANES].try_into().unwrap();
        let d = glam::vec3(m[0] - c[0], m[1] - c[1], m[2] - c[2]);
        let distance = d.length();
        if distance < self.near || d.dot(glam::vec3(c[3], c[4], c[5])) < c[6] * distance { return; }
        let at = (v * (RES * RES) as usize + cell(d.to_array())) * 2;
        let (near, far) = (self.maps[at], self.maps[at + 1]);
        if near <= 0. { t.free += 1; return; }
        let past = |seed: f32| distance > seed * (1. + RELATIVE) + self.margin;
        if !past(near) {
            t.support += 1;
        } else if past(far) && d.dot(down) > steep * distance {
            t.behind += 1;
        }
    }

    /// How all guard cameras see a splat at `m`; no votes when it is not finite.
    #[cfg(test)]
    fn tally(&self, m: [f32; 3]) -> Tally {
        let mut t = Tally::default();
        let Some(down) = self.down else { return t };
        if !m.iter().all(|v| v.is_finite()) { return t; }
        for v in 0..self.views as usize { self.vote(v, m, down, DOWN_DEGREES.to_radians().sin(), &mut t); }
        t
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use rand::{RngExt, SeedableRng};

    #[test]
    fn octahedral_cells_cover_the_sphere_and_separate_directions() {
        assert_ne!(cell([0., 0., 1.]), cell([0., 0., -1.]));
        assert_ne!(cell([1., 0., 0.]), cell([-1., 0., 0.]));
        assert_eq!(cell([0.3, -0.2, 0.9]), cell([0.6, -0.4, 1.8]));
        let mut rng = rand::rngs::StdRng::seed_from_u64(4);
        let mut used = std::collections::HashSet::new();
        for _ in 0..200_000 {
            let d = [0, 1, 2].map(|_| rng.random_range(-1.0..1.0f32));
            let c = cell(d);
            assert!(c < (RES * RES) as usize);
            used.insert(c);
        }
        assert!(used.len() as f32 > 0.95 * (RES * RES) as f32, "{}", used.len());
    }

    /// A seeded street (floor z = 0, a 2 m wall at y = 4) walked by a fisheye rig at 1.6 m.
    pub(crate) fn street() -> (Vec<f32>, Vec<(Camera, glam::UVec2)>) {
        let mut rng = rand::rngs::StdRng::seed_from_u64(8);
        let mut seeds: Vec<f32> = (0..300_000).flat_map(|_| [rng.random_range(-20.0..20.0f32),
            rng.random_range(-20.0..20.0f32), rng.random_range(-0.01..0.01f32)]).collect();
        seeds.extend((0..40_000).flat_map(|_| [rng.random_range(-20.0..20.0f32), 4., rng.random_range(0.0..2.0f32)]));
        let cams = (0..40).map(|i| {
            let back = i % 2 == 1;
            // Level, front along +x and back along -x: camera +z (forward) to world ±x, +y (down) to -z.
            let turn = if back { std::f32::consts::FRAC_PI_2 } else { -std::f32::consts::FRAC_PI_2 };
            let rotation = glam::Quat::from_rotation_z(turn) * glam::Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
            (Camera { position: glam::vec3(-8. + (i / 2) as f32 * 0.8, 0., 1.6), rotation,
                fov_x: 3.4, fov_y: 3.4, center_uv: glam::vec2(0.5, 0.5),
                camera_model: CameraModel::KannalaBrandt4(Default::default()), frame: None }, glam::uvec2(512, 512))
        }).collect();
        (seeds, cams)
    }

    #[test]
    fn street_verdicts_follow_the_rules() {
        let (seeds, cams) = street();
        let guard = SeedDepth::build(&seeds, &cams).unwrap();
        assert!(guard.down.is_some_and(|d| d.z < -0.99), "{:?}", guard.down);
        let means: Vec<f32> = vec![
            0., 1., 0.,      // on the floor
            0., 1., 0.05,    // just above it
            2., -1., -1.5,   // 1.5 m under it
            -3., 2., -6.,    // 6 m under it
            0., 1.5, 1.,     // a floater between floor and cameras: in front of the seeds
            0., 0., 40.,     // sky: no seeds in that direction
            0., -1., -0.02,  // within the floor's thickness
            1., 7., 1.,      // behind the wall, seen level: the scene may go on there
            1., 3.9, 1.2,    // on the wall
            1., 30., 8.,     // far past the wall's top, seen upward: background
            f32::NAN, 0., 0., // not finite: left to the non-finite pruning
        ];
        let want = vec![
            (false, false), (false, false), (true, true), (true, true), (false, false),
            (false, false), (false, false), (false, false), (false, false), (false, false), (false, false),
        ];
        let verdict = guard.judge(&means);
        let got: Vec<_> = verdict.hidden.into_iter().zip(verdict.buried).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn early_verdicts_are_those_of_all_cameras() {
        let (seeds, cams) = street();
        let guard = SeedDepth::build(&seeds, &cams).unwrap();
        let mut rng = rand::rngs::StdRng::seed_from_u64(9);
        let means: Vec<f32> = (0..20_000).flat_map(|_| [rng.random_range(-25.0..25.0f32),
            rng.random_range(-25.0..25.0f32), rng.random_range(-8.0..8.0f32)]).collect();
        let verdict = guard.judge(&means);
        let all: Vec<Tally> = means.chunks_exact(3).map(|m| guard.tally([m[0], m[1], m[2]])).collect();
        assert_eq!(verdict.hidden, all.iter().map(Tally::hidden).collect::<Vec<_>>());
        assert_eq!(verdict.buried, all.iter().map(Tally::buried).collect::<Vec<_>>());
        // Every way to be settled occurs.
        let count = |f: &dyn Fn(&Tally) -> bool| all.iter().filter(|t| f(t)).count();
        for n in [count(&|t| t.support > 0), count(&|t| t.open()), count(&|t| t.hidden()), count(&|t| t.buried() && !t.hidden())] {
            assert!(n > 20, "{n}");
        }
    }

    #[tokio::test]
    async fn a_search_in_parts_finds_what_judging_at_once_does() {
        let (seeds, cams) = street();
        let guard = SeedDepth::build(&seeds, &cams).unwrap();
        let mut rng = rand::rngs::StdRng::seed_from_u64(10);
        let means: Vec<f32> = (0..10_007).flat_map(|_| [rng.random_range(-25.0..25.0f32),
            rng.random_range(-25.0..25.0f32), rng.random_range(-8.0..8.0f32)]).collect();
        let want = guard.judge(&means);
        // Steps before the refinement in which it was advanced, of 7.
        for steps in [0, 3, 7, 9] {
            let mut search = GuardSearch { means: Later::Ready(means.clone()), verdict: Verdict { hidden: vec![], buried: vec![] } };
            for step in 0..steps { search = search.advance(&guard, 7u32.saturating_sub(step)).await; }
            assert!(steps < 7 || search.verdict.hidden.len() == means.len() / 3);
            let got = search.finish(&guard).await;
            assert_eq!((got.hidden, got.buried), (want.hidden.clone(), want.buried.clone()));
        }
    }

    #[test]
    fn cameras_without_a_common_down_say_nothing() {
        let (seeds, mut cams) = street();
        // Half the rig upside down: the image y axes cancel.
        for (i, (camera, _)) in cams.iter_mut().enumerate() {
            if i % 4 < 2 { camera.rotation = camera.rotation * glam::Quat::from_rotation_z(std::f32::consts::PI); }
        }
        let guard = SeedDepth::build(&seeds, &cams).unwrap();
        assert!(guard.down.is_none());
        let verdict = guard.judge(&[2., -1., -1.5, -3., 2., -6.]);
        assert_eq!((verdict.hidden, verdict.buried), (vec![false, false], vec![false, false]));
        // Explicit down override restores ground protection even when cameras roll freely.
        let guided = SeedDepth::build_with_down(&seeds, &cams, Some(glam::vec3(0., 0., -1.))).unwrap();
        assert!(guided.down.is_some());
        let verdict = guided.judge(&[2., -1., -1.5, 0., 1., 0.]);
        assert_eq!((verdict.hidden, verdict.buried), (vec![true, false], vec![true, false]));
    }

    #[test]
    fn tilted_handheld_rig_still_recovers_down() {
        let (seeds, mut cams) = street();
        // Simulate ±42° roll variation per station (raw agreement ~0.74, previously rejected by 0.80).
        for (i, (camera, _)) in cams.iter_mut().enumerate() {
            let roll = if (i / 2) % 2 == 0 { 42.0_f32 } else { -42.0_f32 };
            camera.rotation = camera.rotation * glam::Quat::from_rotation_z(roll.to_radians());
        }
        let guard = SeedDepth::build(&seeds, &cams).unwrap();
        let down = guard.down.expect("tilted rig should still agree on down");
        assert!(down.dot(glam::vec3(0., 0., -1.)) > 0.99, "down={down:?}");
    }

    #[test]
    fn many_cameras_are_walked_as_an_even_subset() {
        let (seeds, cams) = street();
        let many: Vec<_> = (0..12).flat_map(|_| cams.iter().cloned()).collect();
        let guard = SeedDepth::build(&seeds, &many).unwrap();
        assert_eq!((many.len(), guard.views), (480, 160));
        let verdict = guard.judge(&[2., -1., -1.5, 0., 1., 0.]);
        assert_eq!((verdict.hidden, verdict.buried), (vec![true, false], vec![true, false]));
    }
}
