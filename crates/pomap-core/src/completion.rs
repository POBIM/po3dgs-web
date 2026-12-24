// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap src/completion.rs (f4d9086); see NOTICE.
//! More points for a finished model: many more features per photo are matched with the help of the
//! known cameras, and the tracks that fit are triangulated. Cameras do not move.
//!
//! Two kinds of matches come in. *Near* matches lie on the epipolar line and within a radius of the
//! place that the pair's own matches predict; so little is left to confuse them with that two
//! photos make a point. They stand in for the desktop's dense pairs (POMap src/loma.rs,
//! `dense_tiled_pairs`), which run the LoMa matcher once per tile of a photo around the same
//! predictions: on a hotel lobby of 199 photos they give as many points with the same depth error
//! in 2% of the time. *Line* matches lie anywhere on the epipolar line and need three photos.
//!
//! The matching itself ([`crate::session::Session::completion_geometry`] says between what) runs
//! on the caller's GPU. This module turns matches into points with the desktop's gates.
use crate::{
    geometry::Pose,
    mapper,
    model::{Model, Observation, Point},
    scene::Scene,
};
use anyhow::{Context, Result};
use nalgebra::{Matrix3, Vector3};
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

/// Photos that have to see a point of line and of near matches.
const MINIMUM_BODIES: usize = 3;
const MINIMUM_NEAR_BODIES: usize = 2;
/// In degrees: the angle the rays have to meet at, by how much they may miss, and the angle within
/// which two points are one.
const MIN_ANGLE_DEG: f64 = 1.5;
const MAX_ERROR_DEG: f64 = 0.3;
const DEDUP_ANGLE_DEG: f64 = 0.1;

/// A feature that only completion uses. Its descriptor stays with the caller.
#[derive(Clone, Copy, Debug)]
pub struct Keypoint {
    pub u: f32,
    pub v: f32,
    pub rgb: [u8; 3],
}

/// Matches of one photo pair: feature of `a`, feature of `b`, squared descriptor distance.
pub type Edges = Vec<(u32, u32, f32)>;

/// What [`complete`] did, for logs.
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct Report {
    /// Points from near matches.
    pub near: usize,
    pub edges: usize,
    pub conflicts: usize,
    pub tracks: usize,
    pub triangulated: usize,
    pub passed: usize,
    pub added: usize,
}

fn root(parent: &mut [u32], mut i: usize) -> usize {
    while parent[i] as usize != i {
        parent[i] = parent[parent[i] as usize];
        i = parent[i] as usize;
    }
    i
}

/// Groups features into tracks, best matches first, with at most one feature per photo.
struct Tracks {
    parent: Vec<u32>,
    /// Photo of every feature.
    body: Vec<u32>,
    /// Sorted photos of every root; empty for a feature that is still alone.
    bodies: Vec<Vec<u32>>,
}

impl Tracks {
    fn new(body: Vec<u32>) -> Self {
        Self { parent: (0..body.len() as u32).collect(), bodies: vec![Vec::new(); body.len()], body }
    }

    fn members(&self, root: usize) -> &[u32] {
        if self.bodies[root].is_empty() { std::slice::from_ref(&self.body[root]) } else { &self.bodies[root] }
    }

    /// False when the two tracks hold different features of one photo.
    fn link(&mut self, a: usize, b: usize) -> bool {
        let (mut ra, mut rb) = (root(&mut self.parent, a), root(&mut self.parent, b));
        if ra == rb {
            return true;
        }
        let (sa, sb) = (self.members(ra), self.members(rb));
        if sb.iter().any(|body| sa.binary_search(body).is_ok()) {
            return false;
        }
        let mut merged = [sa, sb].concat();
        merged.sort_unstable();
        if sa.len() < sb.len() {
            std::mem::swap(&mut ra, &mut rb);
        }
        self.parent[rb] = ra as u32;
        self.bodies[rb] = Vec::new();
        self.bodies[ra] = merged;
        true
    }
}

/// Adds the points that the near matches support to `base`, then those of the line matches.
pub fn complete(
    base: &mut Model,
    scene: &Scene,
    keypoints: &BTreeMap<u32, Vec<Keypoint>>,
    near: &BTreeMap<[u32; 2], Edges>,
    line: &BTreeMap<[u32; 2], Edges>,
) -> Result<Report> {
    let first = if near.is_empty() { 0 } else { add(base, scene, keypoints, near, MINIMUM_NEAR_BODIES)?.added };
    Ok(Report { near: first, ..add(base, scene, keypoints, line, MINIMUM_BODIES)? })
}

fn add(
    base: &mut Model,
    scene: &Scene,
    keypoints: &BTreeMap<u32, Vec<Keypoint>>,
    edges: &BTreeMap<[u32; 2], Edges>,
    minimum: usize,
) -> Result<Report> {
    let mut offsets = BTreeMap::new();
    let mut body = Vec::new();
    for (&id, keys) in keypoints {
        offsets.insert(id, body.len());
        body.resize(body.len() + keys.len(), id);
    }
    // A feature that already shows a point cannot show another one.
    let place = |u: f32, v: f32| (u.to_bits(), v.to_bits());
    let mut taken = vec![false; body.len()];
    if minimum == MINIMUM_NEAR_BODIES {
        let mut used = BTreeMap::<u32, Vec<(u32, u32)>>::new();
        for o in base.points.iter().flat_map(|p| &p.observations) {
            used.entry(o.body).or_default().push(place(o.pixel[0] as f32, o.pixel[1] as f32));
        }
        used.par_iter_mut().for_each(|(_, places)| places.sort_unstable());
        for (id, places) in &used {
            let Some(keys) = keypoints.get(id) else { continue };
            taken[offsets[id]..][..keys.len()].par_iter_mut().zip(keys).for_each(|(taken, key)| *taken = places.binary_search(&place(key.u, key.v)).is_ok());
        }
    }
    let sensors: BTreeMap<u32, u32> = scene.frames.iter().map(|f| (f.id, f.views[0].sensor_id)).collect();

    let mut links: Vec<(f32, u32, u32)> = edges
        .iter()
        .flat_map(|(&[a, b], matches)| {
            let (a, b) = (offsets[&a] as u32, offsets[&b] as u32);
            matches.iter().map(move |&(i, j, distance)| (distance, a + i, b + j))
        })
        .filter(|&(_, a, b)| !taken[a as usize] && !taken[b as usize])
        .collect();
    links.par_sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let mut tracks = Tracks::new(body);
    let conflicts = links.iter().filter(|&&(_, a, b)| !tracks.link(a as usize, b as usize)).count();
    let mut report = Report { edges: links.len(), conflicts, ..Report::default() };
    drop(links);

    let mut groups = Vec::new();
    for node in 0..tracks.body.len() {
        let root = root(&mut tracks.parent, node);
        if tracks.members(root).len() >= minimum {
            groups.push((root, node));
        }
    }
    groups.par_sort_unstable();
    let groups: Vec<_> = groups.chunk_by(|a, b| a.0 == b.0).collect();
    let body = tracks.body;
    /// How far a track came.
    enum Found {
        Mixed,
        Apart,
        Unfit,
        Point(Point, (f64, f64)),
    }
    let found = groups.par_iter().map(|nodes| -> Result<Found> {
        let mut colors = [Vec::new(), Vec::new(), Vec::new()];
        let mut observations = Vec::with_capacity(nodes.len());
        for &(_, node) in *nodes {
            let id = body[node];
            let feature = node - offsets[&id];
            let key = keypoints[&id][feature];
            let sensor = sensors[&id];
            let (u, v) = (f64::from(key.u), f64::from(key.v));
            let ray = scene.sensor(sensor)?.bearing(u, v)?;
            observations.push(Observation { body: id, sensor, feature: feature as u32, ray, pixel: [u, v] });
            colors.iter_mut().zip(key.rgb).for_each(|(channel, value)| channel.push(value));
        }
        let (rgb, spread) = median_rgb_and_mad(&mut colors);
        // Two or three photos that disagree this much on the colour show different things.
        if observations.len() <= MINIMUM_BODIES && spread > 65 {
            return Ok(Found::Mixed);
        }
        let Some(xyz) = mapper::triangulate_observations_with(&base.poses, &observations, MIN_ANGLE_DEG, MAX_ERROR_DEG) else {
            return Ok(Found::Apart);
        };
        let point = Point { id: 0, xyz, rgb, observations };
        Ok(quality(&point, &base.poses, minimum).map_or(Found::Unfit, |score| Found::Point(point, score)))
    });
    let found: Vec<Found> = found.collect::<Result<_>>()?;
    report.tracks = found.iter().filter(|f| !matches!(f, Found::Mixed)).count();
    report.triangulated = found.iter().filter(|f| matches!(f, Found::Unfit | Found::Point(..))).count();
    let (points, scores): (Vec<_>, Vec<_>) = found.into_iter().filter_map(|f| if let Found::Point(point, score) = f { Some((point, score)) } else { None }).unzip();
    report.passed = points.len();

    let keep = deduplicate(&base.points, &points, &scores);
    let mut id = base.points.iter().map(|p| p.id).max().unwrap_or(0);
    let mut feature = base.points.iter().flat_map(|p| &p.observations).map(|o| o.feature).max().unwrap_or(0);
    for (mut point, _) in points.into_iter().zip(keep).filter(|(_, keep)| *keep) {
        id += 1;
        point.id = id;
        // These features are not those of the mapper, so they get numbers of their own.
        for observation in &mut point.observations {
            feature = feature.checked_add(1).context("too many features")?;
            observation.feature = feature;
        }
        base.points.push(point);
        report.added += 1;
    }
    Ok(report)
}

/// Median colour of a track and the largest median deviation of a channel from it, robust
/// against glare or shadow in one photo.
fn median_rgb_and_mad(channels: &mut [Vec<u8>; 3]) -> ([u8; 3], u8) {
    let mut rgb = [0; 3];
    let mut spread = 0;
    for (values, median) in channels.iter_mut().zip(&mut rgb) {
        values.sort_unstable();
        *median = values[values.len() / 2];
        let mut deviations: Vec<u8> = values.iter().map(|v| v.abs_diff(*median)).collect();
        deviations.sort_unstable();
        spread = spread.max(deviations[deviations.len() / 2]);
    }
    (rgb, spread)
}

fn median(xs: &mut [f64]) -> f64 {
    xs.sort_unstable_by(f64::total_cmp);
    (xs[(xs.len() - 1) / 2] + xs[xs.len() / 2]) * 0.5
}

fn angle(a: Vector3<f64>, b: Vector3<f64>) -> f64 {
    a.cross(&b).norm().atan2(a.dot(&b)).to_degrees()
}

/// Radius within which another point is the same one, and the mean ray error in degrees. `None`
/// when a ray misses the point, or when the point made without the middle photo misses that one.
/// That last check needs three photos and is for line matches only.
fn quality(p: &Point, poses: &BTreeMap<u32, Pose>, minimum: usize) -> Option<(f64, f64)> {
    let distinct = p.observations.iter().map(|o| o.body).collect::<BTreeSet<_>>().len();
    if distinct < minimum || distinct != p.observations.len() {
        return None;
    }
    let mut obs: Vec<_> = p.observations.iter().collect();
    obs.sort_by_key(|o| o.body);
    let rays: Vec<_> = obs.iter().map(|o| (poses[&o.body].rotation.inverse() * o.ray).normalize()).collect();
    let centers: Vec<_> = obs.iter().map(|o| poses[&o.body].center()).collect();
    let held = obs.len() / 2;
    let mut a = Matrix3::zeros();
    let mut b = Vector3::zeros();
    let mut depths = Vec::new();
    let mut error = 0.0;
    for i in 0..obs.len() {
        let delta = p.xyz - centers[i];
        let e = angle(delta.normalize(), rays[i]);
        if delta.dot(&rays[i]) <= 0.0 || !e.is_finite() || e > MAX_ERROR_DEG {
            return None;
        }
        depths.push(delta.norm());
        error += e;
        if i != held {
            let proj = Matrix3::identity() - rays[i] * rays[i].transpose();
            a += proj;
            b += proj * centers[i];
        }
    }
    if minimum >= MINIMUM_BODIES {
        let sv = a.singular_values();
        if sv.min() <= 0.0 || sv.max() / sv.min() >= 1e6 {
            return None;
        }
        let x = a.lu().solve(&b)?;
        let held_error = angle((x - centers[held]).normalize(), rays[held]);
        if !held_error.is_finite() || held_error > MAX_ERROR_DEG {
            return None;
        }
    }
    Some((median(&mut depths) * DEDUP_ANGLE_DEG.to_radians().tan(), error / obs.len() as f64))
}

/// Points by x, so that a search looks at a slab instead of at every point.
fn x_index(points: &[Point]) -> Vec<(f64, usize)> {
    let mut x: Vec<_> = points.iter().enumerate().map(|(i, p)| (p.xyz.x, i)).collect();
    x.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    x
}

fn nearby(index: &[(f64, usize)], x: f64, r: f64) -> &[(f64, usize)] {
    let a = index.partition_point(|p| p.0 < x - r);
    let b = index.partition_point(|p| p.0 <= x + r);
    &index[a..b]
}

/// Which of `points` to keep so that none lies on one of `base` or on a better new one.
fn deduplicate(base: &[Point], points: &[Point], scores: &[(f64, f64)]) -> Vec<bool> {
    let original = x_index(base);
    let index = x_index(points);
    let mut blocked: Vec<bool> = points
        .par_iter()
        .zip(scores)
        .map(|(p, &(radius, _))| {
            nearby(&original, p.xyz.x, radius).iter().any(|&(_, j)| (base[j].xyz - p.xyz).norm() <= radius)
        })
        .collect();
    let mut priority: Vec<_> = (0..points.len()).collect();
    priority.sort_by(|&i, &j| {
        let (a, b) = (points[i].observations.len(), points[j].observations.len());
        b.cmp(&a).then(scores[i].1.total_cmp(&scores[j].1)).then(i.cmp(&j))
    });
    let mut keep = vec![false; points.len()];
    for i in priority {
        if blocked[i] {
            continue;
        }
        keep[i] = true;
        for &(_, j) in nearby(&index, points[i].xyz.x, scores[i].0) {
            if (points[i].xyz - points[j].xyz).norm() <= scores[i].0.min(scores[j].0) {
                blocked[j] = true;
            }
        }
    }
    keep
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_colour_ignores_glare_and_flags_disagreement() {
        let (rgb, spread) = median_rgb_and_mad(&mut [vec![80, 82, 78, 255], vec![80, 81, 79, 255], vec![78, 80, 77, 255]]);
        assert!((i32::from(rgb[0]) - 80).abs() <= 2, "{rgb:?}");
        assert!(spread <= 5, "{spread}");
        let (_, spread) = median_rgb_and_mad(&mut [vec![20, 120, 240], vec![20, 120, 240], vec![20, 120, 240]]);
        assert!(spread > 65, "{spread}");
    }

    #[test]
    fn a_track_never_holds_two_features_of_one_photo() {
        // Features 0 and 3 are both of photo 1.
        let mut tracks = Tracks::new(vec![1, 2, 3, 1]);
        assert!(tracks.link(0, 1) && tracks.link(1, 2) && tracks.link(2, 0));
        assert!(!tracks.link(3, 2));
        let r = root(&mut tracks.parent, 2);
        assert_eq!(tracks.members(r), [1, 2, 3]);
        assert_eq!(tracks.members(3), [1]);
    }

    #[test]
    fn quality_and_dedup_match_the_desktop() {
        let xyz = Vector3::new(0.0, 0.0, 5.0);
        let mut poses = BTreeMap::new();
        let mut observations = Vec::new();
        for body in 1..=3 {
            let center = Vector3::new(f64::from(body) - 2.0, 0.0, 0.0);
            poses.insert(body, Pose { rotation: nalgebra::UnitQuaternion::identity(), translation: -center });
            observations.push(Observation { body, sensor: 1, feature: body, ray: (xyz - center).normalize(), pixel: [0.0; 2] });
        }
        let point = Point { id: 1, xyz, rgb: [0; 3], observations };
        let score = quality(&point, &poses, 3).unwrap();
        assert!(score.1 < 1e-10);
        assert_eq!(deduplicate(&[], &[point.clone(), point.clone()], &[score, score]), [true, false]);
        assert_eq!(deduplicate(&[point.clone()], &[point.clone()], &[score]), [false]);
        let mut two = point.clone();
        two.observations.remove(1);
        assert!(quality(&two, &poses, 3).is_none());
        assert!(quality(&two, &poses, 2).is_some(), "near matches need two photos");
        let mut bad = point;
        bad.observations[1].ray = Vector3::new(1.0, 0.0, 0.0);
        assert!(quality(&bad, &poses, 2).is_none());
    }
}
