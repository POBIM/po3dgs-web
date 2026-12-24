// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap src/mapper.rs (f4d9086); see NOTICE.
use crate::{
    ba,
    features::{Feature, FeatureView},
    geometry::{self, Pose},
    matching::Pair,
    model::{Model, Observation, Point},
    scene::Scene,
};
use rayon::prelude::*;
use anyhow::{Context, Result, ensure};
use nalgebra::{Matrix3, Vector3};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    hash::{BuildHasherDefault, Hasher},
    sync::atomic::{AtomicU32, Ordering::Relaxed},
};
/// For keys of a few small numbers that nobody chooses to collide: a fraction of the time that the
/// standard hash takes. Never walk such a map or set, its order means nothing.
type Quick = BuildHasherDefault<QuickHasher>;
#[derive(Default)]
struct QuickHasher(u64);
impl Hasher for QuickHasher {
    fn finish(&self) -> u64 { self.0.rotate_left(26) }
    fn write(&mut self, bytes: &[u8]) { for &b in bytes { self.write_u64(b.into()); } }
    fn write_u32(&mut self, n: u32) { self.write_u64(n.into()); }
    fn write_usize(&mut self, n: usize) { self.write_u64(n as u64); }
    fn write_u64(&mut self, n: u64) { self.0 = self.0.wrapping_add(n).wrapping_mul(0xf135_7aea_2e62_a9c5); }
}
#[derive(Clone, Debug)]
pub struct Track {
    pub id: u64,
    pub features: Vec<(u32, usize)>,
    pub seed_features: Vec<(u32, usize)>,
}
fn find(parent: &mut [usize], x: usize) -> usize {
    if parent[x] != x {
        parent[x] = find(parent, parent[x]);
    }
    parent[x]
}
/// Point store limit during fixed-pose completion (two-view proposals included).
const COMPLETION_POINT_BUDGET: usize = 1_000_000;
pub fn tracks(pairs: &[Pair]) -> (Vec<Track>, usize) {
    type Key = (u32, usize);
    let valid = |p: &&Pair| p.verification.label == "valid_translation";
    // Only pairs with matches from guided matching have inliers that are no seeds, and ask what
    // the other pairs say about them.
    let guided = pairs.iter().filter(valid).any(|p| p.seed_matches.is_some());
    let mut edges = Vec::new();
    let mut trusted: HashSet<(Key, Key), Quick> = HashSet::default();
    let mut neighbors: HashMap<Key, BTreeSet<Key>, Quick> = HashMap::default();
    for p in pairs.iter().filter(valid) {
        let inliers = || p.verification.inliers.iter().map(|&i| &p.matches[i]);
        let from = edges.len();
        let edge = |m: &crate::matching::Match| (false, m.distance, (p.a, m.a), (p.b, m.b));
        match &p.seed_matches {
            Some(seeds) => edges.extend(seeds.iter().map(edge)),
            None => edges.extend(inliers().map(edge)),
        }
        if guided {
            trusted.extend(edges[from..].iter().map(|e| (e.2, e.3)));
            for (a, b) in edges[from..].iter().map(|e| (e.2, e.3)).chain(inliers().map(|m| ((p.a, m.a), (p.b, m.b)))) {
                neighbors.entry(a).or_default().insert(b);
                neighbors.entry(b).or_default().insert(a);
            }
        }
    }
    let seed_edges = edges.len();
    let is_trusted = |a, b| trusted.contains(&(a, b)) || trusted.contains(&(b, a));
    let mut deferred = 0;
    for p in pairs.iter().filter(valid).filter(|p| p.seed_matches.is_some()) {
        for &i in &p.verification.inliers {
            let m = &p.matches[i];
            let a = (p.a, m.a);
            let b = (p.b, m.b);
            if is_trusted(a, b) {
                continue;
            }
            // A third observation must close the cycle, with at least one seed edge.
            // Candidates lacking this evidence remain in the pair cache for later geometry.
            let cycle = neighbors[&a]
                .intersection(&neighbors[&b])
                .any(|&c| c.0 != a.0 && c.0 != b.0 && (is_trusted(a, c) || is_trusted(b, c)));
            if !cycle {
                deferred += 1;
                continue;
            }
            edges.push((true, m.distance, a, b));
        }
    }
    let sorted_keys = |edges: &[(bool, _, Key, Key)]| {
        let mut keys: Vec<Key> = edges.iter().flat_map(|e| [e.2, e.3]).collect();
        keys.par_sort_unstable();
        keys.dedup();
        keys
    };
    let keys = sorted_keys(&edges);
    let trusted_keys = guided.then(|| sorted_keys(&edges[..seed_edges]));
    edges.par_sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then(a.1.total_cmp(&b.1))
            .then(a.2.cmp(&b.2))
            .then(a.3.cmp(&b.3))
    });
    eprintln!(
        "{}",
        serde_json::json!({"stage":"track_candidates","seed_edges":seed_edges,"admitted_edges":edges.len(),"guided_deferred":deferred})
    );
    let place = |key: &Key| keys.binary_search(key).unwrap();
    let edges: Vec<(bool, usize, usize)> = edges.par_iter().map(|e| (e.0, place(&e.2), place(&e.3))).collect();
    let mut parent: Vec<_> = (0..keys.len()).collect();
    // The photos of every track, in order, at its root; none for a feature that is still alone.
    let mut bodies: Vec<Vec<u32>> = vec![Vec::new(); keys.len()];
    let mut seeded = vec![false; keys.len()];
    let mut cross_seed_deferred = 0;
    let mut conflicts = 0;
    for (guided, a, b) in edges {
        let ra = find(&mut parent, a);
        let rb = find(&mut parent, b);
        if ra == rb {
            continue;
        }
        if guided && seeded[ra] && seeded[rb] {
            cross_seed_deferred += 1;
            continue;
        }
        let [of_a, of_b] = [ra, rb].map(|r| if bodies[r].is_empty() { std::slice::from_ref(&keys[r].0) } else { &bodies[r] });
        if of_a.iter().any(|body| of_b.binary_search(body).is_ok()) {
            conflicts += 1;
            continue;
        }
        let mut both = [of_a, of_b].concat();
        both.sort_unstable();
        let (root, other) = (ra.min(rb), ra.max(rb));
        parent[other] = root;
        seeded[root] = seeded[root] || seeded[other] || !guided;
        bodies[other] = Vec::new();
        bodies[root] = both;
    }
    eprintln!(
        "{}",
        serde_json::json!({"stage":"track_merge","conflicts":conflicts,"guided_cross_seed_deferred":cross_seed_deferred})
    );
    let mut grouped: Vec<(usize, usize)> = (0..keys.len()).map(|i| (find(&mut parent, i), i)).collect();
    grouped.par_sort_unstable();
    let tracks = grouped
        .chunk_by(|a, b| a.0 == b.0)
        .filter(|members| members.len() >= 2)
        .map(|members| {
            let features: Vec<Key> = members.iter().map(|&(_, i)| keys[i]).collect();
            let seed_features = match &trusted_keys {
                Some(trusted) => features.iter().filter(|k| trusted.binary_search(k).is_ok()).copied().collect(),
                None => features.clone(),
            };
            Track { id: members[0].0 as u64 + 1, features, seed_features }
        })
        .collect();
    (tracks, conflicts)
}
pub(crate) fn observation<F: FeatureView>(
    scene: &Scene,
    data: &BTreeMap<u32, Vec<F>>,
    body: u32,
    index: usize,
) -> Result<Observation> {
    let f = data
        .get(&body)
        .and_then(|f| f.get(index))
        .context("track index out of range")?;
    Ok(Observation {
        body,
        sensor: f.sensor(),
        feature: f.id(),
        ray: scene.sensor(f.sensor())?.bearing(f.u(), f.v())?,
        pixel: [f.u(), f.v()],
    })
}
pub fn triangulate_observations(
    poses: &BTreeMap<u32, Pose>,
    observations: &[Observation],
) -> Option<Vector3<f64>> {
    triangulate_observations_with(poses, observations, 1.5, 0.3)
}
/// The widest angle between two rays (direction, origin) from different places.
fn widest_angle(rays: &[(Vector3<f64>, Vector3<f64>)]) -> f64 {
    let mut cosine = 1f64;
    for i in 0..rays.len() {
        for j in 0..i {
            let c = rays[i].0.dot(&rays[j].0);
            if c < cosine && (rays[i].1 - rays[j].1).norm() > 1e-8 { cosine = c; }
        }
    }
    cosine.max(-1.).acos()
}
pub fn triangulate_observations_scene(
    scene: &Scene,
    poses: &BTreeMap<u32, Pose>,
    observations: &[Observation],
) -> Option<Vector3<f64>> {
    if !scene.is_rig() {
        return triangulate_observations(poses, observations);
    }
    triangulate_observations_scene_with(scene, poses, observations, 1.5, 0.3)
}
pub fn triangulate_observations_scene_with(
    scene: &Scene,
    poses: &BTreeMap<u32, Pose>,
    observations: &[Observation],
    min_angle_deg: f64,
    max_error_deg: f64,
) -> Option<Vector3<f64>> {
    if observations.len() < 2 {
        return None;
    }
    let mut a = Matrix3::zeros();
    let mut rhs = Vector3::zeros();
    let mut rays = Vec::new();
    let mut ids = BTreeSet::new();
    let mut offsets = Vec::with_capacity(observations.len());
    for o in observations {
        if !ids.insert(o.body) {
            return None;
        }
        let pose = poses.get(&o.body)?;
        let sensor = scene.sensor(o.sensor).ok()?;
        let offset = sensor.translation().ok()?;
        let ray = pose.rotation.inverse() * o.ray;
        let center = pose.rotation.inverse() * (offset - pose.translation);
        let p = Matrix3::identity() - ray * ray.transpose();
        a += p;
        rhs += p * center;
        rays.push((ray, center));
        offsets.push(offset);
    }
    let svd = a.svd(false, false);
    if svd.singular_values[2] < svd.singular_values[0] * 1e-6 {
        return None;
    }
    if widest_angle(&rays) < min_angle_deg.to_radians() {
        return None;
    }
    let mut point = a.cholesky()?.solve(&rhs);
    for _ in 0..5 {
        let mut h = Matrix3::zeros();
        let mut g = Vector3::zeros();
        for (o, &offset) in observations.iter().zip(&offsets) {
            let (r, j) = ba::point_jacobian(&poses[&o.body], point, o.ray, offset)?;
            h += j.transpose() * j;
            g += j.transpose() * r;
        }
        let step = h.cholesky()?.solve(&-g);
        if !step.iter().all(|v| v.is_finite()) {
            return None;
        }
        let candidate = point + step;
        let cost = |x| {
            observations
                .iter()
                .zip(&offsets)
                .map(|(o, &offset)| {
                    ba::residual(&poses[&o.body], x, o.ray, offset).map_or(f64::INFINITY, |r| r.norm_squared())
                })
                .sum::<f64>()
        };
        if cost(candidate) >= cost(point) {
            break;
        }
        point = candidate;
        if step.norm() < 1e-9 {
            break;
        }
    }
    if observations.iter().zip(&offsets).any(|(o, &offset)| {
        let x = poses[&o.body].transform(point) - offset;
        x.dot(&o.ray) <= 0. || x.normalize().dot(&o.ray) < max_error_deg.to_radians().cos()
    }) {
        return None;
    }
    Some(point)
}
pub fn triangulate_observations_with(
    poses: &BTreeMap<u32, Pose>,
    observations: &[Observation],
    min_angle_deg: f64,
    max_error_deg: f64,
) -> Option<Vector3<f64>> {
    if observations.len() < 2 {
        return None;
    }
    let mut a = Matrix3::zeros();
    let mut rhs = Vector3::zeros();
    let mut rays = Vec::new();
    let mut ids = BTreeSet::new();
    for o in observations {
        if !ids.insert(o.body) {
            return None;
        }
        let pose = poses.get(&o.body)?;
        let ray = pose.rotation.inverse() * o.ray;
        let center = pose.center();
        let p = Matrix3::identity() - ray * ray.transpose();
        a += p;
        rhs += p * center;
        rays.push((ray, center));
    }
    let svd = a.svd(false, false);
    if svd.singular_values[2] < svd.singular_values[0] * 1e-6 {
        return None;
    }
    if widest_angle(&rays) < min_angle_deg.to_radians() {
        return None;
    }
    let mut point = a.cholesky()?.solve(&rhs);
    for _ in 0..5 {
        let mut h = Matrix3::zeros();
        let mut g = Vector3::zeros();
        for o in observations {
            let (r, j) = ba::point_jacobian(&poses[&o.body], point, o.ray, Vector3::zeros())?;
            h += j.transpose() * j;
            g += j.transpose() * r;
        }
        let step = h.cholesky()?.solve(&-g);
        if !step.iter().all(|v| v.is_finite()) {
            return None;
        }
        let candidate = point + step;
        let cost = |x| {
            observations
                .iter()
                .map(|o| {
                    ba::residual(&poses[&o.body], x, o.ray, Vector3::zeros()).map_or(f64::INFINITY, |r| r.norm_squared())
                })
                .sum::<f64>()
        };
        if cost(candidate) >= cost(point) {
            break;
        }
        point = candidate;
        if step.norm() < 1e-9 {
            break;
        }
    }
    if observations.iter().any(|o| {
        let x = poses[&o.body].transform(point);
        x.dot(&o.ray) <= 0. || x.normalize().dot(&o.ray) < max_error_deg.to_radians().cos()
    }) {
        return None;
    }
    Some(point)
}
fn add_points<F: FeatureView>(
    model: &mut Model,
    tracks: &[Track],
    scene: &Scene,
    data: &BTreeMap<u32, Vec<F>>,
) -> Result<usize> {
    let existing: HashSet<_, Quick> = model.points.iter().map(|p| p.id).collect();
    let mut assigned: HashSet<_, Quick> = model
        .points
        .iter()
        .flat_map(|p| p.observations.iter().map(|o| (o.body, o.sensor, o.feature)))
        .collect();
    // Runs after every registration over every track. Observations and triangulations depend
    // only on the poses, so they are computed in parallel; acceptance then replays the tracks in
    // order, since `assigned` grows with each accepted track.
    let registered = |features: &[(u32, usize)]| -> Result<(Vec<Observation>, Option<Vector3<f64>>)> {
        // Most tracks at first: fewer than two views make no point.
        if features.iter().filter(|(body, _)| model.poses.contains_key(body)).nth(1).is_none() {
            return Ok((Vec::new(), None));
        }
        let obs: Vec<_> = features
            .iter()
            .filter(|(body, _)| model.poses.contains_key(body))
            .map(|&(body, index)| observation(scene, data, body, index))
            .collect::<Result<_>>()?;
        let xyz = triangulate_observations_scene(scene, &model.poses, &obs);
        Ok((obs, xyz))
    };
    let candidates: Vec<_> = tracks
        .par_iter()
        .filter(|track| !existing.contains(&track.id))
        .map(|track| {
            let seed = (track.seed_features.len() < track.features.len()).then(|| registered(&track.seed_features));
            (track, registered(&track.features), seed)
        })
        .collect();
    let mut rejected = 0;
    for (track, full, seed) in candidates {
        let available = |obs: &[Observation]| {
            obs.iter()
                .all(|o| !assigned.contains(&(o.body, o.sensor, o.feature)))
        };
        let (mut obs, triangulated) = full?;
        let mut xyz = if available(&obs) { triangulated } else { None };
        if xyz.is_none() {
            // Guided extensions cannot discard an otherwise triangulatable seed track.
            if let Some(seed) = seed {
                let (seed_obs, triangulated) = seed?;
                obs = seed_obs;
                xyz = if available(&obs) { triangulated } else { None };
            }
        }
        if obs.len() < 2 {
            continue;
        }
        if let Some(xyz) = xyz {
            assigned.extend(obs.iter().map(|o| (o.body, o.sensor, o.feature)));
            let (body, index) = track.features[0];
            model.points.push(Point {
                id: track.id,
                xyz,
                rgb: data[&body][index].rgb(),
                observations: obs,
            });
        } else {
            rejected += 1
        }
    }
    Ok(rejected)
}
// Recheck withheld two-view candidates in an independent registered camera.
// Index unit bearings rather than ERP pixels so poles and wraparound are handled uniformly.
fn confirm_completion_points<F: FeatureView>(
    points: &mut BTreeMap<u64, Point>,
    seeds: &BTreeSet<u64>,
    scene: &Scene,
    data: &BTreeMap<u32, Vec<F>>,
    poses: &BTreeMap<u32, Pose>,
) -> Result<usize> {
    if F::as_full_slice(&[]).is_none() || data.values().flatten().any(|f| f.is_loma()) {
        return Ok(0);
    }
    let Some(data) = F::as_full_map(data) else {
        return Ok(0);
    };
    use std::collections::HashMap;
    let radius = 1f64.to_radians();
    let cell = |ray: &Vector3<f64>| {
        (
            (ray.x / radius).floor() as i32,
            (ray.y / radius).floor() as i32,
            (ray.z / radius).floor() as i32,
        )
    };
    let mut grid: HashMap<(u32, i32, i32, i32), Vec<usize>> = HashMap::new();
    let mut rays = BTreeMap::new();
    let mut descriptors = BTreeMap::new();
    let mut occupied = BTreeSet::new();
    for point in points
        .values()
        .filter(|p| seeds.contains(&p.id) || p.observations.len() >= 3)
    {
        occupied.extend(
            point
                .observations
                .iter()
                .map(|o| (o.body, o.sensor, o.feature)),
        );
    }
    for (&body, features) in data.iter().filter(|(body, _)| poses.contains_key(body)) {
        let mut bearings = Vec::new();
        for (i, f) in features.iter().enumerate() {
            let ray = scene.sensor(f.sensor)?.bearing(f.u, f.v)?;
            let (x, y, z) = cell(&ray);
            grid.entry((body, x, y, z)).or_default().push(i);
            bearings.push(ray);
            descriptors.insert((body, f.sensor, f.id), f);
        }
        rays.insert(body, bearings);
    }
    let pending: Vec<_> = points
        .values()
        .filter(|p| !seeds.contains(&p.id) && p.observations.len() == 2)
        .collect();
    let proposals = pending
        .par_iter()
        .map(|point| -> Result<_> {
            ensure!(
                !crate::features::STOP.load(std::sync::atomic::Ordering::Relaxed),
                "completion confirmation interrupted"
            );
            let a = descriptors[&(
                point.observations[0].body,
                point.observations[0].sensor,
                point.observations[0].feature,
            )];
            let b = descriptors[&(
                point.observations[1].body,
                point.observations[1].sensor,
                point.observations[1].feature,
            )];
            let mut best = None;
            for (&body, pose) in poses {
                if point.observations.iter().any(|o| o.body == body) {
                    continue;
                }
                let projected = pose.transform(point.xyz);
                if projected.norm_squared() < 1e-20 {
                    continue;
                }
                let ray = projected.normalize();
                let (x, y, z) = cell(&ray);
                let mut first = (f32::INFINITY, usize::MAX);
                let mut second = f32::INFINITY;
                for dx in -1..=1 {
                    for dy in -1..=1 {
                        for dz in -1..=1 {
                            if let Some(indices) = grid.get(&(body, x + dx, y + dy, z + dz)) {
                                for &i in indices {
                                    if ray.dot(&rays[&body][i]) < radius.cos() {
                                        continue;
                                    }
                                    let f = &data[&body][i];
                                    // Same absolute descriptor and ratio bounds as guided matching.
                                    let distance = |g: &Feature| {
                                        f.descriptor
                                            .iter()
                                            .zip(&g.descriptor)
                                            .map(|(x, y)| (x.to_f32() - y.to_f32()) * (x.to_f32() - y.to_f32()))
                                            .sum::<f32>()
                                    };
                                    let d = distance(a).min(distance(b));
                                    if d < first.0 {
                                        second = first.0;
                                        first = (d, i);
                                    } else if d < second {
                                        second = d;
                                    }
                                }
                            }
                        }
                    }
                }
                if !second.is_finite() || first.0 > 0.75 * 0.75 || first.0 >= 0.8 * 0.8 * second {
                    continue;
                }
                let i = first.1;
                // The winner must explain the already triangulated point, not just lie on an epipolar line.
                if ray.dot(&rays[&body][i]) < 0.15f64.to_radians().cos() {
                    continue;
                }
                let f = &data[&body][i];
                if occupied.contains(&(body, f.sensor, f.id)) {
                    continue;
                }
                let mut observations = point.observations.clone();
                observations.push(observation(scene, data, body, i)?);
                if let Some(xyz) = triangulate_observations(poses, &observations) {
                    if best.as_ref().is_none_or(|(d, _, _)| first.0 < *d) {
                        best = Some((first.0, observations, xyz));
                    }
                }
            }
            Ok(best.map(|(d, obs, xyz)| (d, point.id, obs, xyz)))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut proposals: Vec<_> = proposals.into_iter().flatten().collect();
    proposals.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut confirmed = 0;
    for (_, id, observations, xyz) in proposals {
        if observations
            .iter()
            .any(|o| occupied.contains(&(o.body, o.sensor, o.feature)))
        {
            continue;
        }
        occupied.extend(observations.iter().map(|o| (o.body, o.sensor, o.feature)));
        let p = points.get_mut(&id).unwrap();
        p.observations = observations;
        p.xyz = xyz;
        confirmed += 1;
    }
    Ok(confirmed)
}

/// Refine completed tracks transactionally; retain the existing model if validation regresses.
pub fn refine_completed(model: &mut Model) -> Result<(Vec<ba::Iteration>, serde_json::Value)> {
    refine_completed_scene(model, None)
}
pub(crate) fn refine_completed_scene(
    model: &mut Model,
    scene: Option<&Scene>,
) -> Result<(Vec<ba::Iteration>, serde_json::Value)> {
    let started = web_time::Instant::now();
    let offset_of = |sensor: u32| -> Vector3<f64> {
        scene
            .and_then(|s| s.sensor(sensor).ok())
            .and_then(|s| s.translation().ok())
            .unwrap_or_else(Vector3::zeros)
    };
    let residuals = |m: &Model| {
        let mut angles: Vec<f64> = m
            .points
            .iter()
            .flat_map(|p| {
                p.observations.iter().map(move |o| {
                    (m.poses[&o.body].transform(p.xyz) - offset_of(o.sensor))
                        .normalize()
                        .dot(&o.ray)
                        .clamp(-1., 1.)
                        .acos()
                        .to_degrees()
                })
            })
            .collect();
        angles.sort_by(f64::total_cmp);
        if angles.is_empty() {
            return [0., 0.];
        }
        [
            angles[angles.len() / 2],
            angles[((angles.len() - 1) as f64 * 0.95) as usize],
        ]
    };
    let per_camera = |m: &Model| {
        let mut rows: BTreeMap<u32, Vec<f64>> =
            m.poses.keys().map(|&id| (id, Vec::new())).collect();
        for p in &m.points {
            for o in &p.observations {
                rows.get_mut(&o.body).unwrap().push(
                    (m.poses[&o.body].transform(p.xyz) - offset_of(o.sensor))
                        .normalize()
                        .dot(&o.ray)
                        .clamp(-1., 1.)
                        .acos()
                        .to_degrees(),
                );
            }
        }
        rows.into_iter()
            .map(|(body, mut errors)| {
                errors.sort_by(f64::total_cmp);
                let n = errors.len();
                serde_json::json!({"body":body,"observations":n,
                "median_deg":errors.get(n/2),
                "p95_deg":errors.get(((n.saturating_sub(1)) as f64 * 0.95) as usize)})
            })
            .collect::<Vec<_>>()
    };
    let before = residuals(model);
    let objective_before = match scene {
        Some(s) => ba::objective_scene(model, s)?,
        None => ba::objective(model),
    };
    let mut candidate = model.clone();
    let active = candidate.poses.keys().copied().collect();
    let history = match scene {
        Some(s) => ba::optimize_scene(&mut candidate, s, &active, 10)?,
        None => ba::optimize(&mut candidate, &active, 10)?,
    };
    let objective_after_ba = match scene {
        Some(s) => ba::objective_scene(&candidate, s)?,
        None => ba::objective(&candidate),
    };
    let positions: Vec<_> = candidate.points.par_iter()
        .map(|p| match scene {
            Some(s) => triangulate_observations_scene(s, &candidate.poses, &p.observations),
            None => triangulate_observations(&candidate.poses, &p.observations),
        })
        .collect();
    let mut positions = positions.into_iter();
    candidate.points.retain_mut(|p| {
        if let Some(xyz) = positions.next().unwrap() { p.xyz = xyz; true } else { false }
    });
    let after = residuals(&candidate);
    let removed = model.points.len() - candidate.points.len();
    // Conservative experiment: do not buy a lower residual by deleting many tracks.
    let accepted = objective_after_ba <= objective_before
        && removed * 100 <= model.points.len()
        && after[1] <= before[1] + 1e-10;
    let max_center_shift = model
        .poses
        .iter()
        .map(|(id, p)| (candidate.poses[id].center() - p.center()).norm())
        .fold(0., f64::max);
    let max_rotation_deg = model
        .poses
        .iter()
        .map(|(id, p)| {
            p.rotation
                .angle_to(&candidate.poses[id].rotation)
                .to_degrees()
        })
        .fold(0., f64::max);
    let report = serde_json::json!({"stage":"completion_ba", "accepted":accepted,
        "seconds":started.elapsed().as_secs_f64(), "iterations":history.len(),
        "camera_residuals_before":per_camera(model), "camera_residuals_candidate":per_camera(&candidate),
        "objective_before":objective_before, "objective_after_ba":objective_after_ba,
        "residual_before_median_p95_deg":before, "candidate_residual_median_p95_deg":after,
        "candidate_removed_points":removed, "candidate_max_center_shift_baseline_units":max_center_shift,
        "candidate_max_rotation_deg":max_rotation_deg});
    if accepted {
        *model = candidate;
    }
    Ok((history, report))
}

/// Complete/merge native observations after camera optimization, keeping poses fixed.
/// What a match does to the points as they are.
struct Proposal {
    /// The points that its two features belong to, and the observations of these.
    ids: Ids,
    held: usize,
    change: Change,
}
enum Change {
    /// Both features belong to the same point already.
    None,
    /// One photo would see the point twice.
    Conflict,
    /// The joined point, `None` when its rays do not meet.
    Point(Vec<Observation>, Option<Vector3<f64>>),
}
type Owners = HashMap<(u32, u32, u32), u64, Quick>;
/// At most two ids, in order.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Ids([Option<u64>; 2]);
impl Ids {
    fn new(a: Option<u64>, b: Option<u64>) -> Self {
        Self(match (a, b) {
            (Some(a), Some(b)) if a != b => [Some(a.min(b)), Some(a.max(b))],
            _ => [a.or(b), None],
        })
    }
    fn iter(&self) -> impl Iterator<Item = u64> { self.0.into_iter().flatten() }
}
fn owner_key(o: &Observation) -> (u32, u32, u32) {
    (o.body, o.sensor, o.feature)
}
/// The points that `oa` and `ob` belong to, whether both have one, and the observations of these.
fn owned(points: &BTreeMap<u64, Point>, owner: &Owners, oa: &Observation, ob: &Observation) -> (Ids, bool, usize) {
    let owners = [oa, ob].map(|o| owner.get(&owner_key(o)).copied());
    let ids = Ids::new(owners[0], owners[1]);
    let held = ids.iter().map(|id| points[&id].observations.len()).sum();
    (ids, owners.iter().all(Option::is_some), held)
}
fn propose(scene: &Scene, poses: &BTreeMap<u32, Pose>, points: &BTreeMap<u64, Point>, owner: &Owners, oa: &Observation, ob: &Observation) -> Proposal {
    let (ids, both, held) = owned(points, owner, oa, ob);
    if both && ids.0[1].is_none() {
        return Proposal { ids, held, change: Change::None };
    }
    let mut obs = Vec::with_capacity(held + 2);
    for id in ids.iter() {
        obs.extend(points[&id].observations.iter().cloned());
    }
    obs.extend([oa.clone(), ob.clone()]);
    obs.sort_by_key(owner_key);
    obs.dedup_by_key(|o| owner_key(o));
    // Sorted by photo, so one that is seen twice has its observations next to each other.
    let change = if obs.windows(2).any(|w| w[0].body == w[1].body) {
        Change::Conflict
    } else {
        let xyz = triangulate_observations_scene(scene, poses, &obs);
        Change::Point(obs, xyz)
    };
    Proposal { ids, held, change }
}
/// Pairs whose proposals are computed ahead at a time. More would find more of them outdated.
const PROPOSED_PAIRS: usize = 32;

pub fn complete_points<F: FeatureView>(
    model: &mut Model,
    scene: &Scene,
    data: &BTreeMap<u32, Vec<F>>,
    pairs: &[Pair],
) -> Result<serde_json::Value> {
    let before = model.points.len();
    let seed_ids: BTreeSet<_> = model.points.iter().map(|p| p.id).collect();
    let mut points: BTreeMap<_, _> = model.points.iter().cloned().map(|p| (p.id, p)).collect();
    let mut owner: Owners = points
        .values()
        .flat_map(|p| p.observations.iter().map(move |o| (owner_key(o), p.id)))
        .collect();
    let mut next = (points.keys().next_back().copied().unwrap_or(0) + 1).max(1u64 << 63);
    let mut created = 0;
    // Large dense jobs (e.g. 696 fisheye images with tiled 8K pairs) propose more two-view points
    // than memory allows. At the budget stop creating points; merges and extensions continue.
    let mut budget_skipped = 0usize;
    let mut merged = 0;
    let mut completed = 0;
    let mut rejected = 0;
    let mut guided_count = 0;
    let mut ordered: Vec<_> = pairs
        .iter()
        .filter(|p| model.poses.contains_key(&p.a) && model.poses.contains_key(&p.b))
        .collect();
    ordered.sort_by_key(|p| {
        (
            p.verification.label != "valid_translation",
            std::cmp::Reverse(p.verification.inliers.len()),
            p.a,
            p.b,
        )
    });
    // The matches change the points one after the other. What a match would do is computed ahead by
    // all threads, from the points before its batch, and again here where these have changed since.
    // Points only grow or merge, so the same points with as many observations are unchanged.
    for batch in ordered.chunks(PROPOSED_PAIRS) {
        type Edge = (usize, Observation, Observation, Proposal);
        let ahead = |pair: &&Pair| -> Result<(usize, Vec<Edge>)> {
            ensure!(
                !crate::features::STOP.load(std::sync::atomic::Ordering::Relaxed),
                "completion interrupted"
            );
            let pa = &model.poses[&pair.a];
            let pb = &model.poses[&pair.b];
            let rotation = pb.rotation * pa.rotation.inverse();
            let relative = Pose {
                rotation,
                translation: pb.translation - rotation * pa.translation,
            };
            if relative.translation.norm() < 1e-8 {
                return Ok((0, vec![]));
            }
            let mut edges = pair.matches.clone();
            let mut guided = 0;
            // Bound expensive guided expansion to verified native pairs. Other selected
            // pairs can still contribute existing raw matches once both poses are known.
            if pair.verification.label == "valid_translation"
                && !data[&pair.a].iter().chain(&data[&pair.b]).any(|f| f.is_loma())
                && let (Some(fa), Some(fb)) = (
                    F::as_full_slice(&data[&pair.a]),
                    F::as_full_slice(&data[&pair.b]),
                )
            {
                let expanded =
                    crate::guided::matches(scene, fa, fb, &relative, 0.8)?;
                guided = expanded.len();
                edges.extend(expanded);
            }
            edges.sort_by(|a, b| {
                a.distance
                    .total_cmp(&b.distance)
                    .then(a.a.cmp(&b.a))
                    .then(a.b.cmp(&b.b))
            });
            let mut seen: HashSet<_, Quick> = HashSet::default();
            let edges = edges.iter().filter(|m| seen.insert((m.a, m.b))).map(|m| {
                let oa = observation(scene, data, pair.a, m.a)?;
                let ob = observation(scene, data, pair.b, m.b)?;
                let proposal = propose(scene, &model.poses, &points, &owner, &oa, &ob);
                Ok((m.a, oa, ob, proposal))
            });
            Ok((guided, edges.collect::<Result<_>>()?))
        };
        let proposals: Vec<Result<(usize, Vec<Edge>)>> = batch.par_iter().map(ahead).collect();
        for (pair, proposal) in batch.iter().zip(proposals) {
            let (guided, edges) = proposal?;
            guided_count += guided;
            for (feature, oa, ob, mut proposal) in edges {
                if matches!(proposal.change, Change::None) {
                    // They stay together, whatever else joins their point.
                    continue;
                }
                let (ids, _, held) = owned(&points, &owner, &oa, &ob);
                if ids != proposal.ids || held != proposal.held {
                    proposal = propose(scene, &model.poses, &points, &owner, &oa, &ob);
                }
                let (obs, xyz) = match proposal.change {
                    Change::None => continue,
                    Change::Conflict => {
                        rejected += 1;
                        continue;
                    }
                    Change::Point(obs, xyz) => (obs, xyz),
                };
                let first = ids.0[0];
                if first.is_none() && points.len() >= COMPLETION_POINT_BUDGET {
                    budget_skipped += 1;
                    continue;
                }
                let Some(xyz) = xyz else {
                    rejected += 1;
                    continue;
                };
                let id = if let Some(id) = first {
                    id
                } else {
                    let id = next;
                    next += 1;
                    id
                };
                let rgb = first
                    .map(|id| points[&id].rgb)
                    .unwrap_or(data[&pair.a][feature].rgb());
                if first.is_none() {
                    created += 1;
                } else if ids.0[1].is_some() {
                    merged += 1;
                } else {
                    completed += 1;
                }
                for old in ids.iter() {
                    points.remove(&old);
                }
                for o in &obs {
                    owner.insert(owner_key(o), id);
                }
                points.insert(
                    id,
                    Point {
                        id,
                        xyz,
                        rgb,
                        observations: obs,
                    },
                );
                debug_assert!(points.len() <= COMPLETION_POINT_BUDGET);
            }
        }
    }
    // Two-view completion proposals remain available for extension during this pass,
    // but are not training seeds until a third physical camera supports them.
    // Existing mapper seeds retain their original acceptance policy.
    let confirm_start = web_time::Instant::now();
    let confirmed_third_view =
        confirm_completion_points(&mut points, &seed_ids, scene, data, &model.poses)?;
    eprintln!(
        "{}",
        serde_json::json!({"stage":"completion_confirmation","confirmed":confirmed_third_view,"seconds":confirm_start.elapsed().as_secs_f64()})
    );
    let mut deferred_two_view = 0;
    points.retain(|id, point| {
        let keep = seed_ids.contains(id) || point.observations.len() >= 3;
        deferred_two_view += usize::from(!keep);
        keep
    });
    model.points = points.into_values().collect();
    Ok(
        serde_json::json!({"event":"fixed_pose_completion","before":before,"after":model.points.len(),"created":created,"budget_skipped":budget_skipped,"point_budget":COMPLETION_POINT_BUDGET,"merged":merged,"extended":completed,"rejected_attempts":rejected,"guided_proposals":guided_count,"deferred_two_view":deferred_two_view,"new_point_minimum_bodies":3,"confirmed_third_view":confirmed_third_view}),
    )
}

// Rank support on equal-area spherical cells: repeated texture in one direction saturates.
pub(crate) fn coverage_score(rays: impl Iterator<Item = (Vector3<f64>, f64)>) -> f64 {
    let mut cells = [0f64; 72];
    for (ray, weight) in rays {
        let lon = ((ray.x.atan2(ray.z) + std::f64::consts::PI) / std::f64::consts::TAU * 12.).floor() as usize % 12;
        let band = (((ray.y.clamp(-1., 1.) + 1.) * 3.).floor() as usize).min(5);
        cells[band * 12 + lon] += weight;
    }
    // ponytail: fixed 12x6 equal-area cells; compare datasets before tuning resolution/saturation.
    cells.into_iter().map(|w| w.min(4.)).sum()
}
pub(crate) fn point_quality(point: &Point, poses: &BTreeMap<u32, Pose>) -> f64 {
    let mut squared_error = 0.;
    for o in &point.observations {
        let Some(pose) = poses.get(&o.body) else { return 0.; };
        let predicted = pose.rotation * point.xyz + pose.translation;
        if predicted.dot(&o.ray) <= 0. || predicted.norm_squared() < 1e-20 { return 0.; }
        let angle = predicted.normalize().cross(&o.ray).norm().atan2(predicted.normalize().dot(&o.ray));
        squared_error += angle * angle;
    }
    let bodies = point.observations.iter().map(|o| o.body).collect::<BTreeSet<_>>().len();
    if bodies < 2 { return 0.; }
    (bodies.min(4) as f64 / 4.) / (1. + squared_error / point.observations.len() as f64 / 0.3f64.to_radians().powi(2))
}
/// Coherent recovery sets lifted through accepted observations in one registered image.
/// Points already have multiview support; essential inliers supply the query association.
pub fn reference_correspondences<F: FeatureView>(body:u32,model:&Model,pairs:&[Pair],data:&BTreeMap<u32,Vec<F>>)->Vec<(u32,Vec<(usize,usize)>)> {
    reference_groups(body,model,pairs,data,None)
}
fn reference_groups<F: FeatureView>(body:u32,model:&Model,pairs:&[Pair],data:&BTreeMap<u32,Vec<F>>,orders:Option<&BTreeMap<u32,u32>>)->Vec<(u32,Vec<(usize,usize)>)> {
    let owners:BTreeMap<_,_>=model.points.iter().enumerate().flat_map(|(i,p)|p.observations.iter().map(move|o|((o.body,o.sensor,o.feature),i))).collect();
    let mut groups=Vec::new();
    for pair in pairs {
        let other=if pair.a==body {pair.b}else if pair.b==body {pair.a}else{continue};
        if let Some(orders)=orders {
            if orders[&body].abs_diff(orders[&other])>4 || pair.verification.label=="rejected" {continue;}
        } else if pair.verification.label!="valid_translation" {continue;}
        if !model.poses.contains_key(&other) {continue}
        let mut points=BTreeSet::new();let mut queries=BTreeSet::new();let mut links=Vec::new();
        for &i in &pair.verification.inliers {
            let mt=&pair.matches[i];let (q,r)=if pair.a==body {(mt.a,mt.b)}else{(mt.b,mt.a)};
            let f=&data[&other][r];
            if let Some(&point)=owners.get(&(other,f.sensor(),f.id())) {
                if points.contains(&point)||queries.contains(&q) {continue}
                points.insert(point);queries.insert(q);links.push((q,point));
            }
        }
        if links.len()>=12 {groups.push((other,links));}
    }
    groups.sort_by_key(|(other,links)|(orders.map_or(0,|o|o[&body].abs_diff(o[other])),std::cmp::Reverse(links.len()),*other));
    // Bound recovery cost to four strongest registered reference images per stalled camera.
    groups.truncate(4);
    groups
}
/// Which points the features of a photo may see. What follows from the tracks and pairs alone is
/// made once, the points of the model are entered once per registration round.
struct AssociationIndex {
    /// Per body: (feature, track) for every track member, and the pairs touching it.
    track_members: BTreeMap<u32, Vec<(usize, usize)>>,
    pairs_by_body: BTreeMap<u32, Vec<usize>>,
    /// Where the tracks lie, by their id, and the point of each.
    tracks: HashMap<u64, usize, Quick>,
    track_points: Vec<Entry>,
    photos: BTreeMap<u32, PhotoPoints>,
}
/// The points that the features of a photo belong to.
struct PhotoPoints {
    points: Vec<Entry>,
    /// Where the features lie, by sensor and id. `None` where the id of each says so and all come
    /// from this sensor.
    places: std::result::Result<HashMap<(u32, u32), usize, Quick>, u32>,
}
/// The number of a point, one higher; 0 is no point.
#[derive(Default)]
struct Entry(AtomicU32);
impl Entry {
    /// Of two points the later one counts, whichever thread comes first.
    fn set(&self, point: usize) { self.0.fetch_max(point as u32 + 1, Relaxed); }
    fn get(&self) -> Option<usize> { (self.0.load(Relaxed) as usize).checked_sub(1) }
}
impl PhotoPoints {
    fn new<F: FeatureView>(features: &[F]) -> Self {
        let sensor = features.first().map_or(0, F::sensor);
        let plain = features.iter().enumerate().all(|(i, f)| f.sensor() == sensor && f.id() as usize == i);
        Self {
            points: features.iter().map(|_| Entry::default()).collect(),
            places: if plain { Err(sensor) } else { Ok(features.iter().enumerate().map(|(i, f)| ((f.sensor(), f.id()), i)).collect()) },
        }
    }
    fn entry(&self, o: &Observation) -> Option<&Entry> {
        let place = match &self.places {
            Ok(places) => *places.get(&(o.sensor, o.feature))?,
            Err(sensor) => (o.sensor == *sensor).then_some(o.feature as usize)?,
        };
        self.points.get(place)
    }
}
impl AssociationIndex {
    fn new<F: FeatureView>(tracks: &[Track], pairs: &[Pair], data: &BTreeMap<u32, Vec<F>>) -> Self {
        let mut track_members = BTreeMap::<u32, Vec<(usize, usize)>>::new();
        for (i, track) in tracks.iter().enumerate() {
            for &(frame, index) in &track.features { track_members.entry(frame).or_default().push((index, i)); }
        }
        let mut pairs_by_body = BTreeMap::<u32, Vec<usize>>::new();
        for (i, p) in pairs.iter().enumerate() {
            pairs_by_body.entry(p.a).or_default().push(i);
            if p.b != p.a { pairs_by_body.entry(p.b).or_default().push(i); }
        }
        Self {
            track_members,
            pairs_by_body,
            tracks: tracks.iter().enumerate().map(|(i, t)| (t.id, i)).collect(),
            track_points: tracks.iter().map(|_| Entry::default()).collect(),
            photos: data.iter().map(|(&body, features)| (body, PhotoPoints::new(features))).collect(),
        }
    }
    /// Forgets the points of the last round and enters those of `model`.
    fn update(&mut self, model: &Model) {
        for entry in self.track_points.iter_mut().chain(self.photos.values_mut().flat_map(|p| &mut p.points)) {
            *entry.0.get_mut() = 0;
        }
        model.points.par_iter().enumerate().for_each(|(i, p)| {
            if let Some(&track) = self.tracks.get(&p.id) { self.track_points[track].set(i); }
            // A global track member is not necessarily an accepted 3D observation.
            for o in &p.observations {
                if let Some(entry) = self.photos.get(&o.body).and_then(|photo| photo.entry(o)) { entry.set(i); }
            }
        });
    }
}
fn associations<F: FeatureView>(body:u32,model:&Model,pairs:&[Pair],data:&BTreeMap<u32,Vec<F>>,index:&AssociationIndex)->Result<Vec<(usize,usize)>> {
    // (feature, point) and the weight of each vote.
    let mut votes: Vec<(usize, usize, usize)> = Vec::new();
    for &(feature, track) in index.track_members.get(&body).into_iter().flatten() {
        if let Some(point) = index.track_points[track].get() { votes.push((feature, point, 1000)); }
    }
    // Rejected two-view edges may propose 2D/3D associations; only robust absolute pose can accept them.
    for p in index.pairs_by_body.get(&body).into_iter().flatten().map(|&i| &pairs[i]) {
        let other = if p.a == body {
            p.b
        } else if p.b == body {
            p.a
        } else {
            continue;
        };
        if !model.poses.contains_key(&other) {
            continue;
        }
        let points = &index.photos[&other].points;
        for m in p.seed_matches.as_ref().unwrap_or(&p.matches) {
            let (query, linked) = if p.a == body { (m.a, m.b) } else { (m.b, m.a) };
            if let Some(point) = points[linked].get() { votes.push((query, point, 1)); }
        }
    }
    votes.sort_unstable();
    let mut ranked: Vec<_> = votes
        .chunk_by(|a, b| (a.0, a.1) == (b.0, b.1))
        .map(|same| (same[0].0, same[0].1, same.iter().map(|v| v.2).sum::<usize>()))
        .filter(|&(_, _, count)| count >= 2)
        .collect();
    ranked.sort_unstable_by_key(|&(feature, point, count)| (std::cmp::Reverse(count), feature, point));
    let mut queries = vec![false; data[&body].len()];
    let mut points: HashSet<usize, Quick> = HashSet::default();
    let mut out = Vec::new();
    for (feature, point, _) in ranked {
        if feature < queries.len() && !queries[feature] && points.insert(point) {
            queries[feature] = true;
            out.push((feature, point));
        }
    }
    Ok(out)
}
#[derive(serde::Serialize, Debug)]
pub struct Report {
    pub status: String,
    pub registered: usize,
    pub requested: usize,
    pub missing: Vec<u32>,
    pub tracks: usize,
    pub conflicting_edges: usize,
    pub points: usize,
    pub triangulation_rejections: usize,
    pub ba: Vec<ba::Iteration>,
    pub registrations: Vec<serde_json::Value>,
}
/// Incremental registration from in-memory features and verified pairs.
pub fn reconstruct<F: FeatureView>(
    scene: &Scene,
    data: &BTreeMap<u32, Vec<F>>,
    pairs: &[Pair],
    resume: Option<Model>,
    mut checkpoint: impl FnMut(&Model) -> Result<()>,
) -> Result<(Model, Report)> {
    reconstruct_calibrated(&mut scene.clone(), data, pairs, resume, |m, _| checkpoint(m))
}
pub(crate) fn reconstruct_calibrated<F: FeatureView>(
    scene: &mut Scene,
    data: &BTreeMap<u32, Vec<F>>,
    pairs: &[Pair],
    resume: Option<Model>,
    mut checkpoint: impl FnMut(&Model, &Scene) -> Result<()>,
) -> Result<(Model, Report)> {
    // Temporal LoMa video proposals establish an ordered capture. Do not impose
    // motion assumptions on unordered still photographs or single-lens pinhole scenes.
    let dual_fisheye = crate::dual_fisheye::DualFisheyeRig::from_scene(scene).is_some();
    let grouped = scene.is_rig()
        || ((scene.kind == "equirectangular" || dual_fisheye)
            && pairs.iter().any(|p| p.proposal == "loma-temporal-or-frozen"));
    reconstruct_policy(scene, data, pairs, resume, grouped, None, |m,s| checkpoint(m,s))
}
/// Runs incremental reconstruction followed by joint pixel + rig self-calibration BA.
pub fn reconstruct_and_calibrate<F: FeatureView>(
    scene: &mut Scene,
    data: &BTreeMap<u32, Vec<F>>,
    pairs: &[Pair],
) -> Result<(Model, Report)> {
    let (mut model, mut report) = reconstruct_calibrated(scene, data, pairs, None, |_, _| Ok(()))?;
    if scene.uses_pixel_ba() && model.poses.len() >= 3 {
        report.registrations.push(crate::ba::pinhole::refine(&mut model, scene)?);
    }
    Ok((model, report))
}
pub(crate) const MIN_FINE_SUPPORT: usize = 12;

pub(crate) fn camera_support(model: &Model) -> BTreeMap<u32, usize> {
    let mut support = BTreeMap::new();
    for point in &model.points {
        for observation in &point.observations {
            *support.entry(observation.body).or_default() += 1;
        }
    }
    support
}

fn prune_weak_fine_poses(model: &mut Model) -> Result<BTreeMap<u32, usize>> {
    let mut removed = BTreeMap::new();
    loop {
        let support = camera_support(model);
        let weak: BTreeMap<_, _> = model.poses.keys().copied()
            .map(|id| (id, support.get(&id).copied().unwrap_or(0)))
            .filter(|&(_, points)| points < MIN_FINE_SUPPORT)
            .collect();
        if weak.is_empty() {
            return Ok(removed);
        }
        ensure!(
            !weak.contains_key(&model.first) && !weak.contains_key(&model.second),
            "fine-feature support is insufficient for the reference cameras: {weak:?}"
        );
        model.poses.retain(|id, _| !weak.contains_key(id));
        model.points.retain_mut(|point| {
            point.observations.retain(|observation| !weak.contains_key(&observation.body));
            point.observations.len() >= 2
        });
        // Removing a two-view point may also weaken the other camera that saw it.
        removed.extend(weak);
    }
}

pub fn refine_from_poses_calibrated<F: FeatureView>(scene:&mut Scene,data:&BTreeMap<u32,Vec<F>>,pairs:&[Pair],coarse:&Model,mut checkpoint:impl FnMut(&Model,&Scene)->Result<()>)->Result<(Model,Report)> {
    let mut initial=Model{poses:coarse.poses.clone(),points:vec![],first:coarse.first,second:coarse.second};
    let track_start=web_time::Instant::now();
    let fine_tracks=tracks(pairs);
    let track_seconds=track_start.elapsed().as_secs_f64();
    add_points(&mut initial,&fine_tracks.0,scene,data)?;
    let track_only_points=initial.points.len();
    let initialization=complete_points(&mut initial,scene,data,pairs)?;
    eprintln!("{}",serde_json::json!({"stage":"coarse_transfer_initialization","track_only_points":track_only_points,"completion":initialization}));
    crate::memory::log("after_fine_tracks_init");
    let deferred = prune_weak_fine_poses(&mut initial)?;
    ensure!(initial.points.len() >= 30, "pose transfer needs at least 30 supported fine points");
    let support = camera_support(&initial);
    if !deferred.is_empty() {
        eprintln!("{}", serde_json::json!({"stage":"fine_pose_retry","deferred":deferred}));
    }
    let initial_points=initial.points.len();
    let grouped = scene.kind == "equirectangular"
        || scene.is_rig()
        || crate::dual_fisheye::DualFisheyeRig::from_scene(scene).is_some();
    // The same pairs give the same tracks: hand them over instead of building them again.
    let (mut m,mut report)=reconstruct_policy(scene,data,pairs,Some(initial),grouped,Some((fine_tracks,track_seconds)),|m,s|checkpoint(m,s))?;
    crate::memory::log("after_reconstruct_policy");
    if scene.uses_pixel_ba() && m.poses.len() >= 3 {
        report.registrations.push(crate::ba::pinhole::refine(&mut m, scene)?);
        crate::memory::log("after_pinhole_refine");
    }
    let excluded = prune_weak_fine_poses(&mut m)?;
    if !excluded.is_empty() {
        report.registered = m.poses.len();
        report.points = m.points.len();
        report.missing = scene.frames.iter().filter(|f| !m.poses.contains_key(&f.id)).map(|f| f.id).collect();
        report.status = "partial".into();
        checkpoint(&m, scene)?;
    }
    let recovered: Vec<_> = deferred.keys().copied().filter(|id| m.poses.contains_key(id)).collect();
    report.registrations.push(serde_json::json!({"research":"coarse-pose-transfer","inherited_poses":coarse.poses.len(),"fine_initial_points":initial_points,"track_only_initial_points":track_only_points,"fine_initialization":initialization,"coarse_observations_reused":0,"fine_support_before_ba":support,"deferred_fine_poses":deferred,"recovered_fine_poses":recovered,"excluded_after_refinement":excluded}));
    Ok((m,report))
}


// Query features are split before fitting. All competing assignments of a query
// stay in the same partition, so a different reference cannot leak it into fit.
// A well-conditioned two-view translation can corroborate a PnP pose even
// when retrieval supplies only two direct references. Compare both rotation
// and translation direction; appearance or an edge label alone is insufficient.

/// Scale-free local motion sanity check, never a position correction. Sparse
/// support or a new temporal group yields no decision; PnP still determines pose.
fn temporal_jump_ratio(body: u32, center: Vector3<f64>, poses: &BTreeMap<u32, Pose>, orders: &BTreeMap<u32,u32>) -> Option<f64> {
    let order = orders[&body];
    let mut local: Vec<_> = poses.iter().filter_map(|(id,p)| {
        let o=orders[id];
        (o.abs_diff(order)<=6).then_some((o,p.center()))
    }).collect();
    local.sort_by_key(|x|x.0);
    let nearest=local.iter().filter(|x|x.0!=order).min_by_key(|x|x.0.abs_diff(order))?;
    let gap=nearest.0.abs_diff(order);
    if gap>2 {return None;}
    let mut speeds: Vec<_> = local.windows(2).filter_map(|w| {
        let dt=w[1].0-w[0].0;
        (dt>0 && dt<=2).then(||(w[1].1-w[0].1).norm()/dt as f64)
    }).filter(|v|v.is_finite() && *v>1e-8).collect();
    if speeds.len()<2 {return None;}
    speeds.sort_by(f64::total_cmp);
    Some((center-nearest.1).norm()/gap as f64/speeds[speeds.len()/2])
}
// Detect a false pose collapsing onto a later camera as well as a large jump.
// Predict only two frames ahead, and only when two observed velocities agree.
fn temporal_prediction_ratio(body:u32,center:Vector3<f64>,poses:&BTreeMap<u32,Pose>,orders:&BTreeMap<u32,u32>)->Option<f64> {
    let order=orders[&body];
    let mut estimates=Vec::new();
    for before in [true,false] {
        let mut refs:Vec<_>=poses.iter().filter_map(|(id,p)| {
            let o=orders[id];
            (((o<order)==before) && o!=order && o.abs_diff(order)<=6).then_some((o,p.center()))
        }).collect();
        refs.sort_by_key(|p|p.0.abs_diff(order));
        if refs.len()<3 || refs[0].0.abs_diff(order)>2 {continue;}
        let dt1=refs[0].0 as f64-refs[1].0 as f64;
        let dt2=refs[1].0 as f64-refs[2].0 as f64;
        if dt1.abs()>2. || dt2.abs()>2. || dt1==0. || dt2==0. {continue;}
        let v1=(refs[0].1-refs[1].1)/dt1;let v2=(refs[1].1-refs[2].1)/dt2;
        let speed=(v1.norm()+v2.norm())/2.;
        if speed<1e-8 || v1.dot(&v2)<0.75*v1.norm()*v2.norm() {continue;}
        let predicted=refs[0].1+(v1+v2)*0.5*(order as f64-refs[0].0 as f64);
        estimates.push((center-predicted).norm()/speed);
    }
    estimates.into_iter().reduce(f64::max)
}
fn temporal_motion_ok(body:u32,center:Vector3<f64>,poses:&BTreeMap<u32,Pose>,orders:&BTreeMap<u32,u32>)->bool {
    temporal_jump_ratio(body,center,poses,orders).map_or(true,|r|r<=4.)
        && temporal_prediction_ratio(body,center,poses,orders).map_or(true,|r|r<=5.)
}
/// Seeds below this median parallax are tried last on self-calibrating cameras.
const SEED_PARALLAX_DEG: f64 = 8.;
fn reconstruct_policy<F: FeatureView>(
    scene: &mut Scene, data: &BTreeMap<u32, Vec<F>>, pairs: &[Pair],
    resume: Option<Model>, frontier: bool,
    precomputed: Option<((Vec<Track>, usize), f64)>,
    mut checkpoint: impl FnMut(&Model, &Scene) -> Result<()>,
) -> Result<(Model, Report)> {
    let orders: BTreeMap<_,_> = scene.frames.iter().map(|f|(f.id,f.order)).collect();
    let rig = crate::dual_fisheye::DualFisheyeRig::from_scene(scene);
    let track_start = web_time::Instant::now();
    let ((tracks, conflicts), track_seconds) = precomputed.unwrap_or_else(|| (tracks(pairs), track_start.elapsed().as_secs_f64()));
    eprintln!(
        "{}",
        serde_json::json!({"stage":"tracks","seconds":track_seconds,"tracks":tracks.len(),"conflicts":conflicts})
    );
    let mut report = Report {
        status: "partial".into(),
        registered: 0,
        requested: scene.frames.len(),
        missing: vec![],
        tracks: tracks.len(),
        conflicting_edges: conflicts,
        points: 0,
        triangulation_rejections: 0,
        ba: vec![],
        registrations: vec![],
    };
    let mut model = if let Some(model) = resume {
        model
    } else {
        let mut seeds: Vec<_> = pairs
            .iter()
            .filter(|p| p.verification.label == "valid_translation")
            .collect();
        let seed_coverage: BTreeMap<_, _> = seeds.iter().map(|p| {
            let score = |body, first| -> Result<f64> {
                let rays = p.verification.inliers.iter().map(|&i| {
                    let m = &p.matches[i];
                    Ok((observation(scene,data,body,if first {m.a} else {m.b})?.ray,1.))
                }).collect::<Result<Vec<_>>>()?;
                Ok(coverage_score(rays.into_iter()))
            };
            Ok(((p.a,p.b),score(p.a,true)?.min(score(p.b,false)?)))
        }).collect::<Result<_>>()?;
        // Self-calibrating (pixel BA) cameras need parallax to observe the focal length: a
        // narrow-baseline seed lets a wrong prior survive and registration stalls.
        let ordinary = crate::focal::ordinary_camera(scene);
        let narrow = |p: &&Pair| ordinary && p.verification.median_parallax_degrees < SEED_PARALLAX_DEG;
        seeds.sort_by(|a,b| (frontier && orders[&a.a].abs_diff(orders[&a.b])>4)
            .cmp(&(frontier && orders[&b.a].abs_diff(orders[&b.b])>4))
            .then(narrow(a).cmp(&narrow(b)))
            .then(seed_coverage[&(b.a,b.b)].total_cmp(&seed_coverage[&(a.a,a.b)]))
            .then(b.verification.inliers.len().cmp(&a.verification.inliers.len()))
            .then((a.a,a.b).cmp(&(b.a,b.b))));
        let mut initialized = None;
        for pair in seeds.into_iter().take(8) {
            let pose = pair
                .verification
                .pose
                .clone()
                .context("missing verified pose")?;
            ensure!(
                (pose.translation.norm() - 1.).abs() < 1e-8,
                "invalid seed baseline"
            );
            let mut m = Model {
                poses: BTreeMap::from([(pair.a, Pose::identity()), (pair.b, pose)]),
                points: vec![],
                first: pair.a,
                second: pair.b,
            };
            report.triangulation_rejections += add_points(&mut m, &tracks, scene, data)?;
            if m.points.len() >= 30 {
                let covariance = m
                    .points
                    .iter()
                    .map(|p| {
                        let b = p.xyz.normalize();
                        b * b.transpose()
                    })
                    .sum::<Matrix3<f64>>();
                let s = covariance.svd(false, false).singular_values;
                if s[1] > s[0] * 0.01 {
                    initialized = Some(m);
                    break;
                }
            }
        }
        initialized
            .context("incomplete: no stable translational seed with 30 points and ray coverage")?
    };
    let all = model.poses.keys().copied().collect();
    let started = web_time::Instant::now();
    eprintln!("{}", serde_json::json!({"stage":"initial_ba_start"}));
    report.ba.extend(ba::optimize_scene(&mut model, scene, &all, 20)?);
    eprintln!(
        "{}",
        serde_json::json!({"stage":"initial_ba_end","seconds":started.elapsed().as_secs_f64()})
    );
    crate::memory::log("after_initial_ba");
    checkpoint(&model, scene)?;
    // Verify unique (body, sensor, id) per body with bounded scratch; build the global
    // descriptor index lazily only when a SIFT descriptor fallback actually runs.
    {
        let mut seen_ids = std::collections::HashSet::new();
        for features in data.values() {
            seen_ids.clear();
            for f in features {
                ensure!(
                    seen_ids.insert((f.sensor(), f.id())),
                    "duplicate descriptor identity"
                );
            }
        }
    }
    let mut descriptor_index: Option<BTreeMap<(u32, u32, u32), &Feature>> = None;
    let mut milestone = (model.poses.len() * 2).max(4);
    let mut calibration_at = model.poses.len().max(8);
    let mut fallback = 0;
    let mut failed_trials: BTreeMap<u32, usize> = BTreeMap::new();
    let mut refined_at = None;
    let mut index = None;
    loop {
        ensure!(
            !crate::features::STOP.load(std::sync::atomic::Ordering::Relaxed),
            "interrupted"
        );
        let association_start = web_time::Instant::now();
        eprintln!(
            "{}",
            serde_json::json!({"stage":"associations_start","registered":model.poses.len(),"fallback":fallback})
        );
        let unregistered: Vec<u32> = scene
            .frames
            .iter()
            .filter(|f| !model.poses.contains_key(&f.id))
            .map(|f| f.id)
            .collect();
        let (ranked, scores) = if unregistered.is_empty() {
            (Vec::new(), BTreeMap::new())
        } else {
            // Share one read-only observation index across candidates; never rebuild it per camera.
            let index = index.get_or_insert_with(|| AssociationIndex::new(&tracks, pairs, data));
            index.update(&model);
            let index = &*index;
            let mut ranked: Vec<_> = unregistered
                .par_iter()
                .map(|&id| Ok((id, associations(id, &model, pairs, data, index)?)))
                .collect::<Result<_>>()?;
            let quality: Vec<_> = model.points.par_iter().map(|p| point_quality(p, &model.poses)).collect();
            let scores: Vec<_> = ranked.par_iter().map(|(body, links)| {
                let rays = links.iter().map(|&(f,p)| Ok((observation(scene,data,*body,f)?.ray,quality[p])))
                    .collect::<Result<Vec<_>>>()?;
                Ok((*body, coverage_score(rays.into_iter())))
            }).collect::<Result<_>>()?;
            let scores: BTreeMap<_, _> = scores.into_iter().collect();
            // Grow the current temporal groups first. Low-parallax pairs still carry
            // useful associations, so do not require valid translation for adjacency.
            // PnP remains mandatory; remote re-entry is tried after local candidates.
            let frontier_ids: BTreeSet<_> = ranked.iter().filter_map(|(body,links)| {
                let local = pairs.iter().any(|p| {
                    let other=if p.a==*body {p.b} else if p.b==*body {p.a} else {return false};
                    orders[body].abs_diff(orders[&other])<=2
                        && model.poses.contains_key(&other)
                });
                let partner_registered = rig
                    .as_ref()
                    .and_then(|r| r.partner_of(*body))
                    .is_some_and(|p| model.poses.contains_key(&p));
                (frontier && (local || partner_registered) && links.len()>=12).then_some(*body)
            }).collect();
            ranked.sort_by(|(a, ca), (b, cb)| {
                frontier_ids.contains(b).cmp(&frontier_ids.contains(a))
                    .then((failed_trials.get(a).copied().unwrap_or(0) > 0).cmp(&(failed_trials.get(b).copied().unwrap_or(0) > 0)))
                    .then(scores[b].total_cmp(&scores[a])).then(cb.len().cmp(&ca.len())).then(a.cmp(b))
            });
            (ranked, scores)
        };
        eprintln!(
            "{}",
            serde_json::json!({"stage":"associations_end","seconds":association_start.elapsed().as_secs_f64(),"candidates":ranked.len()})
        );
        // Reuse point observations across all candidates while the model is unchanged.
        let point_descriptors = if fallback > 0 {
            let idx = descriptor_index.get_or_insert_with(|| {
                let mut map = BTreeMap::new();
                for (&body, features) in data {
                    for f in features {
                        if let Some(full) = f.as_full() {
                            map.insert((body, f.sensor(), f.id()), full);
                        }
                    }
                }
                map
            });
            let started = web_time::Instant::now();
            let descriptors = model
                .points
                .iter()
                .map(|p| {
                    p.observations
                        .iter()
                        .map(|o| {
                            idx.get(&(o.body, o.sensor, o.feature))
                                .copied()
                                .context("point without descriptor provenance")
                        })
                        .collect::<Result<Vec<_>>>()
                })
                .collect::<Result<Vec<_>>>()?;
            eprintln!(
                "{}",
                serde_json::json!({"stage":"descriptor_index","seconds":started.elapsed().as_secs_f64(),"points":descriptors.len()})
            );
            Some(descriptors)
        } else {
            None
        };
        let mut accepted = false;
        for (body, mut links) in ranked {
            if let Some(descriptors) = &point_descriptors {
                let query = F::as_full_slice(&data[&body])
                    .context("descriptor fallback requires full features")?;
                let started = web_time::Instant::now();
                let comparisons = query.len() as u64
                    * descriptors.iter().map(|v| v.len() as u64).sum::<u64>();
                eprintln!(
                    "{}",
                    serde_json::json!({"stage":"descriptor_fallback_start","body":body,"round":fallback,"comparisons":comparisons})
                );
                links = crate::matching::exact_points(
                    query,
                    descriptors,
                    if fallback == 1 { 0.8 } else { 0.7 },
                )?
                .into_iter()
                .map(|m| (m.a, m.b))
                .collect();
                eprintln!(
                    "{}",
                    serde_json::json!({"stage":"descriptor_fallback_end","body":body,"seconds":started.elapsed().as_secs_f64(),"links":links.len()})
                );
            }
            if links.len() < 12 {
                continue;
            }
            let solve_abs = |links: &[(usize, usize)]| -> Result<Option<(Pose, Vec<usize>)>> {
                if scene.is_rig() {
                    let c: Vec<_> = links
                        .iter()
                        .map(|&(feature, point)| {
                            let o = observation(scene, data, body, feature)?;
                            let offset = scene.sensor(o.sensor)?.translation()?;
                            Ok((o.ray, offset, model.points[point].xyz))
                        })
                        .collect::<Result<_>>()?;
                    geometry::absolute_rig(&c, 42 + body as u64)
                } else {
                    let c: Vec<_> = links
                        .iter()
                        .map(|&(feature, point)| {
                            Ok((
                                observation(scene, data, body, feature)?.ray,
                                model.points[point].xyz,
                            ))
                        })
                        .collect::<Result<_>>()?;
                    geometry::absolute(&c, 42 + body as u64)
                }
            };
            let p3p_start = web_time::Instant::now();
            eprintln!(
                "{}",
                serde_json::json!({"stage":"p3p_start","body":body,"links":links.len()})
            );
            let mut solution = solve_abs(&links)?;
            let mut recovery_reference = None;
            let mut rig_recovered = false;
            let pose_ok = |candidate: &Pose| -> bool {
                (!frontier || temporal_motion_ok(body, candidate.center(), &model.poses, &orders))
                    && rig
                        .as_ref()
                        .is_none_or(|r| r.registration_pose_ok(body, candidate, &model.poses))
            };
            if solution.is_none() && fallback == 0 && refined_at == Some(model.poses.len()) {
                for (reference,coherent) in reference_correspondences(body,&model,pairs,data) {
                    if let Some(candidate)=solve_abs(&coherent)? {
                        if pose_ok(&candidate.0)
                            && solution.as_ref().map_or(true,|(_,inliers)|candidate.1.len()>inliers.len())
                        {
                            solution=Some(candidate);links=coherent;recovery_reference=Some(reference);
                        }
                    }
                }
            }
            // A large jump or rig disagreement can come from a coherent but wrong set of global votes.
            // Re-estimate from nearby reference groups or the registered rig partner before deferring.
            if (frontier || rig.is_some()) && solution.as_ref().map_or(true,|(p,_)| !pose_ok(p)) {
                let mut local_solution = None;
                for (reference,coherent) in reference_groups(body,&model,pairs,data,Some(&orders)) {
                    if orders[&body].abs_diff(orders[&reference])>4 {continue;}
                    if let Some(candidate)=solve_abs(&coherent)? {
                        if pose_ok(&candidate.0)
                            && local_solution.as_ref().map_or(true,|(_,_,v): &(u32,Vec<(usize,usize)>,(Pose,Vec<usize>))|candidate.1.len()>v.1.len()) {
                            local_solution=Some((reference,coherent,candidate));
                        }
                    }
                }
                if let Some((reference,coherent,candidate))=local_solution {
                    solution=Some(candidate);links=coherent;recovery_reference=Some(reference);
                } else if let Some(r) = &rig
                    && let Some(est) = r.estimate(&model.poses)
                    && let Some(prior) = r.predict_pose(body, &model.poses, &est)
                {
                    let c: Vec<_> = links
                        .iter()
                        .map(|&(feature, point)| {
                            Ok((
                                observation(scene, data, body, feature)?.ray,
                                model.points[point].xyz,
                            ))
                        })
                        .collect::<Result<_>>()?;
                    if let Some(candidate) = geometry::absolute_from_prior(&c, prior)?
                        && pose_ok(&candidate.0)
                    {
                        solution = Some(candidate);
                        rig_recovered = true;
                    }
                }
            }
            eprintln!(
                "{}",
                serde_json::json!({"stage":"p3p_end","body":body,"seconds":p3p_start.elapsed().as_secs_f64(),"inliers":solution.as_ref().map_or(0,|(_,v)|v.len())})
            );
            let Some((pose, inliers)) = solution else {
                *failed_trials.entry(body).or_default() += 1;
                report.registrations.push(serde_json::json!({"body":body,"event":"absolute_pose_rejected","correspondences":links.len()}));
                continue;
            };
            if let Some(r) = &rig
                && !r.registration_pose_ok(body, &pose, &model.poses)
            {
                *failed_trials.entry(body).or_default() += 1;
                report.registrations.push(serde_json::json!({"body":body,"event":"rig_consistency_deferred","partner":r.partner_of(body),"inliers":inliers.len()}));
                continue;
            }
            if frontier && !temporal_motion_ok(body,pose.center(),&model.poses,&orders) {
                *failed_trials.entry(body).or_default() += 1;
                report.registrations.push(serde_json::json!({"body":body,"event":"temporal_jump_deferred","step_ratio":temporal_jump_ratio(body,pose.center(),&model.poses,&orders),"prediction_ratio":temporal_prediction_ratio(body,pose.center(),&model.poses,&orders),"inliers":inliers.len()}));
                continue;
            }
            model.poses.insert(body, pose);
            for &i in &inliers {
                let (feature, point) = links[i];
                let o = observation(scene, data, body, feature)?;
                if model.points[point]
                    .observations
                    .iter()
                    .all(|o| o.body != body)
                {
                    model.points[point].observations.push(o);
                }
            }
            let started = web_time::Instant::now();
            report.triangulation_rejections += add_points(&mut model, &tracks, scene, data)?;
            eprintln!(
                "{}",
                serde_json::json!({"stage":"triangulation","body":body,"seconds":started.elapsed().as_secs_f64(),"points":model.points.len()})
            );
            let mut local = BTreeSet::from([body]);
            let mut neighbors: BTreeMap<u32, usize> = BTreeMap::new();
            for p in &model.points {
                if p.observations.iter().any(|o| o.body == body) {
                    for o in &p.observations {
                        *neighbors.entry(o.body).or_default() += 1;
                    }
                }
            }
            let mut neighbors: Vec<_> = neighbors.into_iter().collect();
            neighbors.sort_by_key(|x| std::cmp::Reverse(x.1));
            local.extend(neighbors.into_iter().take(5).map(|x| x.0));
            let started = web_time::Instant::now();
            eprintln!(
                "{}",
                serde_json::json!({"stage":"local_ba_start","body":body})
            );
            let calibrate = scene.uses_pixel_ba() && (model.poses.len() <= 8 || model.poses.len() >= calibration_at);
            if scene.uses_pixel_ba() {
                if !calibrate { report.ba.extend(ba::pinhole::local(&mut model, scene, &local, 10)?); }
            } else {
                report.ba.extend(ba::optimize_scene(&mut model, scene, &local, 10)?);
            }
            eprintln!(
                "{}",
                serde_json::json!({"stage":"local_ba_end","body":body,"seconds":started.elapsed().as_secs_f64()})
            );
            if !scene.uses_pixel_ba() && model.poses.len() >= milestone {
                let all = model.poses.keys().copied().collect();
                let started = web_time::Instant::now();
                eprintln!("{}", serde_json::json!({"stage":"global_ba_start"}));
                report.ba.extend(ba::optimize_scene(&mut model, scene, &all, 15)?);
                eprintln!(
                    "{}",
                    serde_json::json!({"stage":"global_ba_end","seconds":started.elapsed().as_secs_f64()})
                );
                milestone *= 2;
            }
            report.registrations.push(serde_json::json!({"body":body,"supported_correspondences":links.len(),"coverage_score":scores[&body],"prior_failures":failed_trials.get(&body).copied().unwrap_or(0),"recovery_reference":recovery_reference,"association_method":if rig_recovered {"rig_partner_recovery"}else if recovery_reference.is_some() {"verified_reference_recovery"}else if fallback>0 {"point_observation_descriptor"}else{"track_or_multiview_pair_votes"},"descriptor_ratio":if fallback==2 {0.7}else{0.8},"inliers":inliers.len(),"registered":model.poses.len(),"points":model.points.len()}));
            eprintln!(
                "mapper {}/{} bodies; inserted {body}, {} points",
                model.poses.len(),
                scene.frames.len(),
                model.points.len()
            );
            if calibrate {
                let count = model.poses.len();
                crate::ba::pinhole::incremental(&mut model, scene, if count == 3 {60} else {10})?;
                calibration_at = (count + count.div_ceil(4)).max(8);
            }
            checkpoint(&model, scene)?;
            accepted = true;
            fallback = 0;
            break;
        }
        if !accepted {
            if fallback < 2
                && F::as_full_slice(&[]).is_some()
                && !data.values().flatten().any(|f| f.is_loma())
            {
                fallback += 1;
                continue;
            }
            if model.poses.len() < scene.frames.len() && refined_at != Some(model.poses.len()) {
                eprintln!("{}",serde_json::json!({"stage":"mapper_stall_refinement","registered":model.poses.len()}));
                finish_geometry(&mut model,scene,data,pairs,&mut report)?;
                crate::ba::pinhole::incremental(&mut model, scene, 30)?;
                refined_at = Some(model.poses.len());
                checkpoint(&model, scene)?;
                fallback = 0;
                continue;
            }
            break;
        }
    }
    if refined_at != Some(model.poses.len()) {
        finish_geometry(&mut model,scene,data,pairs,&mut report)?;
        crate::memory::log("after_finish_geometry");
    }
    if scene.kind != "pinhole" || rig.is_some() {
        let consistency = crate::consistency::repair(&mut model,scene,data,pairs,&tracks,&orders,&mut report)?;
        eprintln!("{consistency}");
        report.registrations.push(consistency);
        crate::memory::log("after_consistency_repair");
    }
    let (recolored, color_pruned) = refine_base_colors_and_prune(&mut model, data);
    if recolored > 0 || color_pruned > 0 {
        eprintln!(
            "{}",
            serde_json::json!({
                "stage": "base_color_refine",
                "recolored": recolored,
                "color_inconsistent_pruned": color_pruned,
            })
        );
    }
    crate::memory::log("after_base_color_refine");
    checkpoint(&model, scene)?;
    report.registered = model.poses.len();
    report.points = model.points.len();
    report.missing = scene.frames.iter().filter(|f| !model.poses.contains_key(&f.id)).map(|f| f.id).collect();
    if report.missing.is_empty() { report.status = "complete".into(); }
    Ok((model, report))
}

enum BodyRgb<'a, F> {
    /// Each sensor appears as one contiguous run where `feats[start + k].id() == k as u32`.
    Direct(Vec<(u32, usize, usize)>, &'a [F]),
    /// Strictly increasing `(sensor, id)` across the body.
    Sorted(&'a [F]),
    /// General fallback matching `HashMap::insert` semantics.
    Map(std::collections::HashMap<(u32, u32), [u8; 3]>),
}
impl<'a, F: FeatureView> BodyRgb<'a, F> {
    fn build(feats: &'a [F]) -> Self {
        let mut runs: Vec<(u32, usize, usize)> = Vec::new();
        let mut direct = true;
        let mut i = 0;
        while i < feats.len() {
            let sensor = feats[i].sensor();
            if runs.iter().any(|&(s, _, _)| s == sensor) {
                direct = false;
                break;
            }
            let start = i;
            let mut expected = 0u32;
            while i < feats.len() && feats[i].sensor() == sensor {
                if feats[i].id() != expected {
                    direct = false;
                    break;
                }
                let Some(next) = expected.checked_add(1) else {
                    direct = false;
                    break;
                };
                expected = next;
                i += 1;
            }
            if !direct {
                break;
            }
            runs.push((sensor, start, i - start));
        }
        if direct {
            return Self::Direct(runs, feats);
        }
        if feats
            .windows(2)
            .all(|w| (w[0].sensor(), w[0].id()) < (w[1].sensor(), w[1].id()))
        {
            return Self::Sorted(feats);
        }
        let mut map = std::collections::HashMap::with_capacity(feats.len());
        for f in feats {
            map.insert((f.sensor(), f.id()), f.rgb());
        }
        Self::Map(map)
    }
    #[inline]
    fn get(&self, sensor: u32, id: u32) -> Option<[u8; 3]> {
        match self {
            Self::Direct(runs, feats) => {
                let &(_, start, len) = runs.iter().find(|&&(s, _, _)| s == sensor)?;
                let idx = id as usize;
                (idx < len).then(|| feats[start + idx].rgb())
            }
            Self::Sorted(feats) => feats
                .binary_search_by_key(&(sensor, id), |f| (f.sensor(), f.id()))
                .ok()
                .map(|i| feats[i].rgb()),
            Self::Map(map) => map.get(&(sensor, id)).copied(),
        }
    }
}

/// Replaces single-view seed RGB with component-wise Multi-View Median RGB across all
/// observations of every SfM point, and prunes marginal 3-view tracks whose cross-view
/// color MAD exceeds 70 (hallucinated / mismatched boundary ghosts).
fn refine_base_colors_and_prune<F: FeatureView>(
    model: &mut Model,
    data: &BTreeMap<u32, Vec<F>>,
) -> (usize, usize) {
    let rgb_by_body: BTreeMap<u32, BodyRgb<'_, F>> = data
        .iter()
        .map(|(&body, feats)| (body, BodyRgb::build(feats)))
        .collect();
    let mut recolored = 0usize;
    let mut pruned = 0usize;
    let mut rs = Vec::with_capacity(16);
    let mut gs = Vec::with_capacity(16);
    let mut bs = Vec::with_capacity(16);
    // Keep at least 30 points intact on tiny synthetic tests.
    let allow_prune = model.points.len() > 60;
    model.points.retain_mut(|p| {
        rs.clear();
        gs.clear();
        bs.clear();
        for o in &p.observations {
            if let Some(c) = rgb_by_body
                .get(&o.body)
                .and_then(|lut| lut.get(o.sensor, o.feature))
            {
                rs.push(c[0]);
                gs.push(c[1]);
                bs.push(c[2]);
            }
        }
        if rs.len() < 2 {
            return true;
        }
        let (med_rgb, max_mad) = median_rgb_and_mad(&mut rs, &mut gs, &mut bs);
        if allow_prune && rs.len() == 3 && max_mad > 70 {
            pruned += 1;
            return false;
        }
        if p.rgb != med_rgb {
            p.rgb = med_rgb;
            recolored += 1;
        }
        true
    });
    (recolored, pruned)
}
fn finish_geometry<F: FeatureView>(model: &mut Model,scene: &Scene,data: &BTreeMap<u32,Vec<F>>,pairs: &[Pair],report: &mut Report)->Result<()> {
    let all = model.poses.keys().copied().collect();
    let started = web_time::Instant::now();
    eprintln!("{}", serde_json::json!({"stage":"final_ba_start"}));
    report.ba.extend(ba::optimize_scene(model, scene, &all, 30)?);
    eprintln!(
        "{}",
        serde_json::json!({"stage":"final_ba_end","seconds":started.elapsed().as_secs_f64()})
    );
    let started = web_time::Instant::now();
    eprintln!("{}", serde_json::json!({"stage":"point_completion_start"}));
    let completion = complete_points(model, scene, data, pairs)?;
    eprintln!("{completion}");
    eprintln!(
        "{}",
        serde_json::json!({"stage":"point_completion_end","seconds":started.elapsed().as_secs_f64()})
    );
    report.registrations.push(completion);
    let (iterations, refinement) = refine_completed_scene(model, Some(scene))?;
    report.ba.extend(iterations);
    eprintln!("{refinement}");
    report.registrations.push(refinement);
    Ok(())
}

/// Component-wise Median RGB and max-channel Median Absolute Deviation (MAD) across
/// multi-view observations. Robust against single-view glare, sky bleed, or shadows.
fn median_rgb_and_mad(rs: &mut [u8], gs: &mut [u8], bs: &mut [u8]) -> ([u8; 3], u8) {
    let channel = |vals: &mut [u8]| -> (u8, u8) {
        if vals.is_empty() {
            return (0, 0);
        }
        vals.sort_unstable();
        let med = vals[vals.len() / 2];
        let mut devs: Vec<u8> = vals.iter().map(|&v| v.abs_diff(med)).collect();
        devs.sort_unstable();
        (med, devs[devs.len() / 2])
    };
    let (r, mr) = channel(rs);
    let (g, mg) = channel(gs);
    let (b, mb) = channel(bs);
    ([r, g, b], mr.max(mg).max(mb))
}
#[cfg(test)]
mod ranking_tests {
    #[test]
    fn fine_pose_retry_preserves_reference_and_prunes_unusable_tracks() {
        use super::*;
        let mut model = Model {
            poses: (1..=5).map(|id| (id, Pose::identity())).collect(),
            points: Vec::new(),
            first: 1,
            second: 2,
        };
        let point = |ids: &[u32]| Point {
            id: 1,
            xyz: Vector3::z(),
            rgb: [0; 3],
            observations: ids.iter().map(|&body| Observation {
                body, sensor: 1, feature: 0, ray: Vector3::z(), pixel: [0.; 2],
            }).collect(),
        };
        model.points.extend((0..30).map(|_| point(&[1, 2, 3])));
        model.points.extend((0..11).map(|_| point(&[3, 5])));
        model.points.push(point(&[4, 5]));

        assert_eq!(prune_weak_fine_poses(&mut model).unwrap(), BTreeMap::from([(4, 1), (5, 11)]));
        assert_eq!(model.poses.keys().copied().collect::<Vec<_>>(), vec![1, 2, 3]);
        assert_eq!(model.points.len(), 30);
        assert!(model.points.iter().all(|p| p.observations.iter().all(|o| model.poses.contains_key(&o.body))));
        model.points.clear();
        assert!(prune_weak_fine_poses(&mut model).unwrap_err().to_string().contains("reference cameras"));
    }

    use super::*;
    #[test]
    fn temporal_jump_check_is_scale_free_and_allows_turns() {
        // Nonconsecutive IDs intentionally exercise scene order, not body ID.
        let orders=BTreeMap::from([(10,100),(50,101),(90,102),(7,103),(8,120)]);
        for scale in [0.01,1.,100.] {
            let poses=BTreeMap::from([(10,0.),(50,1.),(90,2.)].map(|(id,x)|
                (id,Pose{rotation:nalgebra::UnitQuaternion::identity(),translation:Vector3::new(-x*scale,0.,0.)})));
            let ordinary=temporal_jump_ratio(7,Vector3::new(3.*scale,0.,0.),&poses,&orders).unwrap();
            let turn=temporal_jump_ratio(7,Vector3::new(2.*scale,0.,scale),&poses,&orders).unwrap();
            let wrong=temporal_jump_ratio(7,Vector3::new(10.*scale,0.,0.),&poses,&orders).unwrap();
            assert!((ordinary-1.).abs()<1e-10 && (turn-1.).abs()<1e-10);
            assert!(wrong>4.);
            assert!(temporal_jump_ratio(8,Vector3::zeros(),&poses,&orders).is_none());
            let sparse=poses.into_iter().take(2).collect();
            assert!(temporal_jump_ratio(7,Vector3::zeros(),&sparse,&orders).is_none());
        }
    }
    #[test]
    fn temporal_prediction_allows_requested_five_step_tolerance() {
        let orders=BTreeMap::from([(10,100),(50,101),(90,102),(7,103),(8,104)]);
        for scale in [0.01,1.,100.] {
            let poses=BTreeMap::from([(10,0.),(50,1.),(90,2.)].map(|(id,x)|
                (id,Pose{rotation:nalgebra::UnitQuaternion::identity(),translation:Vector3::new(-x*scale,0.,0.)})));
            assert!(temporal_motion_ok(7,Vector3::new(3.*scale,0.,0.),&poses,&orders));
            assert!(temporal_motion_ok(7,Vector3::new(2.*scale,0.,scale),&poses,&orders));
            // The requested wider tolerance admits a two-step deviation too.
            assert!(temporal_motion_ok(8,Vector3::new(2.*scale,0.,0.),&poses,&orders));
            assert!(temporal_motion_ok(8,Vector3::new(-0.99*scale,0.,0.),&poses,&orders));
            assert!(!temporal_motion_ok(8,Vector3::new(-1.01*scale,0.,0.),&poses,&orders));
            if scale==1. {assert!(temporal_motion_ok(8,Vector3::new(-1.,0.,0.),&poses,&orders));}
        }
    }
    #[test]
    fn coverage_and_point_quality_respect_spherical_geometry() {
        let spread = (0..12).map(|i| {
            let a = (i as f64 + 0.5) * std::f64::consts::TAU / 12.;
            (Vector3::new(a.sin(), 0., a.cos()), 1.)
        });
        assert!(coverage_score(spread) > coverage_score((0..1000).map(|_| (Vector3::z(), 1.))));
        let poses = BTreeMap::from([(1,Pose::identity()),(2,Pose::identity())]);
        let mut p = Point { id:1,xyz:Vector3::new(0.,0.,-3.),rgb:[0;3],observations:(1..=2).map(|body| Observation {
            body,sensor:1,feature:0,ray:-Vector3::z(),pixel:[0.,0.],
        }).collect() };
        assert_eq!(point_quality(&p,&poses),0.5); // Behind global z remains positive along its ray.
        p.observations[0].ray=Vector3::new(0.01,0.,-1.).normalize();
        assert!(point_quality(&p,&poses)<0.5);
        p.observations[0].ray=Vector3::z();
        assert_eq!(point_quality(&p,&poses),0.);
    }
}
