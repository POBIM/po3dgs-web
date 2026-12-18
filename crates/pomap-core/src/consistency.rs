// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap src/consistency.rs (f4d9086); see NOTICE.
//! Pose-consistency audit and repair for a registered model.
//!
//! Every verified pair is checked against the final poses. Where registration chains meet with
//! different drift (typically around a loop), the pairs across the junction stop fitting their own
//! verified geometry, and their matches were discarded at triangulation, so bundle adjustment never
//! sees the contradiction. The repair relaxes a pose graph over the verified pair rotations and
//! translation directions, re-triangulates points (dropping single bad observations instead of whole
//! tracks), bundle adjusts, and is kept only when the audit improves.
use crate::{
    ba,
    features::FeatureView,
    geometry::Pose,
    mapper::{self, Track},
    matching::Pair,
    model::{Model, Observation, Point},
    scene::Scene,
};
use anyhow::{Context, Result};
use nalgebra::{DMatrix, DVector, Matrix3, UnitQuaternion, Vector3};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

/// An inlier fits when its epipolar error is within the triangulation gate.
const FIT_DEG: f64 = 0.3;
/// A pair whose final poses explain less than this share of its verified inliers is broken,
/// provided the disagreement is visible in the images and the pair itself is trustworthy.
const BROKEN_FIT: f64 = 0.5;
const WEAK_FIT: f64 = 0.8;
const MIN_INLIERS: usize = 30;
/// Image-space size of a translation-direction disagreement: parallax x sin(direction difference).
/// Low-parallax pairs (distant scenes, clouds) cannot pin their direction, so a large angle there
/// is not evidence of a broken model; real junction breaks measured 1.2-11.5 deg, false alarms <= 0.8.
const MIN_DISAGREEMENT_DEG: f64 = 1.0;
/// A pair whose rotation contradicts the rotations composed through third cameras was verified
/// wrongly (symmetric rooms, repeated structure): typical cycle error 0.2-0.5 deg, wrong pairs 27-96.
const WRONG_PAIR_CYCLE_DEG: f64 = 5.0;
const MIN_CYCLES: usize = 3;
/// The repair may add harder cross-junction points, but must not buy agreement with a worse fit.
const MAX_RESIDUAL_RISE: f64 = 1.05;
/// Pose-graph residual scales and robust threshold (in scaled units).
const ROTATION_SIGMA_DEG: f64 = 0.1;
const DIRECTION_SIGMA_DEG: f64 = 1.0;
const DISTANCE_SIGMA: f64 = 0.05;
const RIG_ROTATION_SIGMA_DEG: f64 = 0.25;
const HUBER: f64 = 3.0;

#[derive(Clone, Debug, Serialize)]
pub struct PairFit {
    pub a: u32,
    pub b: u32,
    pub inliers: usize,
    pub fit: f64,
    pub rotation_deg: f64,
    pub direction_deg: f64,
    pub parallax_deg: f64,
    /// parallax x sin(direction difference), degrees.
    pub disagreement_deg: f64,
    pub cycle_deg: Option<f64>,
}

impl PairFit {
    fn wrong_pair(&self) -> bool {
        self.cycle_deg.is_some_and(|c| c > WRONG_PAIR_CYCLE_DEG)
    }
    fn contradicts(&self, below: f64) -> bool {
        self.fit < below && self.disagreement_deg > MIN_DISAGREEMENT_DEG && !self.wrong_pair()
    }
    pub fn broken(&self) -> bool {
        self.contradicts(BROKEN_FIT)
    }
    pub fn weak(&self) -> bool {
        self.contradicts(WEAK_FIT)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Summary {
    pub pairs: usize,
    pub broken: usize,
    pub weak: usize,
    pub wrong_pairs: usize,
    pub mean_fit: f64,
    pub worst: Vec<PairFit>,
}

fn usable(p: &Pair, model: &Model, rig: Option<&crate::dual_fisheye::DualFisheyeRig>) -> bool {
    p.verification.label == "valid_translation"
        && p.verification.pose.is_some()
        && p.verification.inliers.len() >= MIN_INLIERS
        && model.poses.contains_key(&p.a)
        && model.poses.contains_key(&p.b)
        // Same-timestamp dual-fisheye partners are only ~3 cm apart; their 5-point translation
        // direction is ill-conditioned and is governed by `Constraint::Rig` instead.
        && rig.is_none_or(|r| r.partner_of(p.a) != Some(p.b))
}

fn ray<F: FeatureView>(scene: &Scene, data: &BTreeMap<u32, Vec<F>>, body: u32, index: usize) -> Result<Vector3<f64>> {
    let f = data.get(&body).and_then(|f| f.get(index)).context("feature index")?;
    scene.sensor(f.sensor())?.bearing(f.u(), f.v())
}

/// Median rotation error of each verified pair against rotations composed through third cameras.
pub fn cycle_errors(pairs: &[Pair]) -> BTreeMap<(u32, u32), f64> {
    let mut rotation = BTreeMap::new();
    for p in pairs.iter().filter(|p| p.verification.label == "valid_translation") {
        if let Some(pose) = &p.verification.pose {
            rotation.insert((p.a, p.b), pose.rotation);
            rotation.insert((p.b, p.a), pose.rotation.inverse());
        }
    }
    let mut neighbors: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
    for &(a, b) in rotation.keys() {
        neighbors.entry(a).or_default().insert(b);
    }
    rotation
        .iter()
        .filter(|((a, b), _)| a < b)
        .filter_map(|(&(a, b), direct)| {
            let mut errors: Vec<f64> = neighbors[&a]
                .intersection(&neighbors[&b])
                .map(|c| (rotation[&(*c, b)] * rotation[&(a, *c)] * direct.inverse()).angle().to_degrees())
                .collect();
            if errors.len() < MIN_CYCLES {
                return None;
            }
            let mid = errors.len() / 2;
            Some(((a, b), *errors.select_nth_unstable_by(mid, f64::total_cmp).1))
        })
        .collect()
}

/// Share of each verified pair's inliers that the model's relative pose explains, and how far the
/// model's relative pose is from the pair's own.
pub fn audit<F: FeatureView>(model: &Model, scene: &Scene, data: &BTreeMap<u32, Vec<F>>, pairs: &[Pair]) -> Result<Vec<PairFit>> {
    let limit = FIT_DEG.to_radians().sin();
    let rig = crate::dual_fisheye::DualFisheyeRig::from_scene(scene);
    let cycles = cycle_errors(pairs);
    pairs
        .par_iter()
        .filter(|p| usable(p, model, rig.as_ref()))
        .map(|p| {
            let (pa, pb) = (&model.poses[&p.a], &model.poses[&p.b]);
            let rotation = pb.rotation * pa.rotation.inverse();
            let t = pb.translation - rotation * pa.translation;
            let mut fit = 0;
            if t.norm() > 1e-12 {
                let t = t.normalize();
                for &i in &p.verification.inliers {
                    let m = &p.matches[i];
                    let n = t.cross(&(rotation * ray(scene, data, p.a, m.a)?));
                    let norm = n.norm();
                    if norm > 1e-12 && (n.dot(&ray(scene, data, p.b, m.b)?) / norm).abs() <= limit {
                        fit += 1;
                    }
                }
            }
            let inliers = p.verification.inliers.len();
            let pose = p.verification.pose.as_ref().unwrap();
            let (pair_direction, model_direction) = (pose.translation.normalize(), t.normalize());
            let direction_deg = pair_direction.dot(&model_direction).clamp(-1., 1.).acos().to_degrees();
            let parallax_deg = p.verification.median_parallax_degrees;
            Ok(PairFit {
                a: p.a,
                b: p.b,
                inliers,
                fit: fit as f64 / inliers as f64,
                rotation_deg: (rotation * pose.rotation.inverse()).angle().to_degrees(),
                direction_deg,
                parallax_deg,
                disagreement_deg: parallax_deg * direction_deg.to_radians().sin(),
                cycle_deg: cycles.get(&(p.a.min(p.b), p.a.max(p.b))).copied(),
            })
        })
        .collect()
}

pub fn summarize(fits: &[PairFit]) -> Summary {
    let mut worst: Vec<_> = fits.iter().filter(|f| f.weak()).cloned().collect();
    worst.sort_by(|a, b| a.fit.total_cmp(&b.fit).then((a.a, a.b).cmp(&(b.a, b.b))));
    worst.truncate(12);
    Summary {
        pairs: fits.len(),
        broken: fits.iter().filter(|f| f.broken()).count(),
        weak: fits.iter().filter(|f| f.weak()).count(),
        wrong_pairs: fits.iter().filter(|f| f.wrong_pair()).count(),
        mean_fit: if fits.is_empty() { 1. } else { fits.iter().map(|f| f.fit).sum::<f64>() / fits.len() as f64 },
        worst,
    }
}

enum Constraint {
    Pair { rotation: UnitQuaternion<f64>, direction: Vector3<f64> },
    Distance { length: f64, sigma: f64 },
    Rig { rotation: UnitQuaternion<f64>, baseline: Vector3<f64>, pos_sigma: f64 },
}
struct Edge {
    i: usize,
    j: usize,
    constraint: Constraint,
}

fn edge_residual(c: &Constraint, ri: &UnitQuaternion<f64>, ci: &Vector3<f64>, rj: &UnitQuaternion<f64>, cj: &Vector3<f64>) -> DVector<f64> {
    match c {
        Constraint::Pair { rotation, direction } => {
            let r = (rj * ri.inverse() * rotation.inverse()).scaled_axis() / ROTATION_SIGMA_DEG.to_radians();
            let d = ri * (cj - ci);
            let d = if d.norm() > 1e-12 { d.normalize() } else { Vector3::zeros() };
            let e = d.cross(direction) / DIRECTION_SIGMA_DEG.to_radians();
            DVector::from_column_slice(&[r.x, r.y, r.z, e.x, e.y, e.z])
        }
        Constraint::Distance { length, sigma } => DVector::from_element(1, ((cj - ci).norm() - length) / sigma),
        Constraint::Rig { rotation, baseline, pos_sigma } => {
            let r = (rj * ri.inverse() * rotation.inverse()).scaled_axis() / RIG_ROTATION_SIGMA_DEG.to_radians();
            let p = (ri * (cj - ci) - baseline) / *pos_sigma;
            DVector::from_column_slice(&[r.x, r.y, r.z, p.x, p.y, p.z])
        }
    }
}

fn huber(s: f64) -> (f64, f64) {
    if s <= HUBER { (0.5 * s * s, 1.) } else { (HUBER * (s - 0.5 * HUBER), HUBER / s) }
}

/// Relax camera rotations and centres against verified pair rotations and translation directions,
/// with a weak prior on consecutive capture distances that fixes the per-chain scale.
fn pose_graph(
    model: &Model,
    pairs: &[Pair],
    orders: &BTreeMap<u32, u32>,
    wrong: &BTreeSet<(u32, u32)>,
    rig: Option<&crate::dual_fisheye::DualFisheyeRig>,
    rig_est: Option<&crate::dual_fisheye::RigEstimate>,
) -> Result<BTreeMap<u32, Pose>> {
    let ids: Vec<u32> = model.poses.keys().copied().collect();
    let index: BTreeMap<u32, usize> = ids.iter().enumerate().map(|(k, &id)| (id, k)).collect();
    let mut rotations: Vec<_> = ids.iter().map(|id| model.poses[id].rotation).collect();
    let mut centers: Vec<_> = ids.iter().map(|id| model.poses[id].center()).collect();
    let mut edges = Vec::new();
    for p in pairs.iter().filter(|p| usable(p, model, rig) && !wrong.contains(&(p.a.min(p.b), p.a.max(p.b)))) {
        let pose = p.verification.pose.as_ref().unwrap();
        let direction = -(pose.rotation.inverse() * pose.translation);
        if direction.norm() < 1e-12 {
            continue;
        }
        edges.push(Edge {
            i: index[&p.a],
            j: index[&p.b],
            constraint: Constraint::Pair { rotation: pose.rotation, direction: direction.normalize() },
        });
    }
    let mut sequence = ids.clone();
    sequence.sort_by_key(|id| (orders.get(id).copied().unwrap_or(u32::MAX), *id));
    let consecutive: Vec<_> = sequence
        .windows(2)
        .filter(|w| {
            // Do not tie the end of one lens stream (order N-1) to the start of the next (order 10000).
            let oa = orders.get(&w[0]).copied().unwrap_or(0);
            let ob = orders.get(&w[1]).copied().unwrap_or(0);
            ob.abs_diff(oa) <= 100
        })
        .map(|w| ([w[0], w[1]], (centers[index[&w[1]]] - centers[index[&w[0]]]).norm()))
        .collect();
    let mut sorted: Vec<f64> = consecutive.iter().map(|&(_, l)| l).collect();
    sorted.sort_by(f64::total_cmp);
    let step = sorted.get(sorted.len() / 2).copied().unwrap_or(1.);
    for ([a, b], length) in consecutive {
        edges.push(Edge {
            i: index[&a],
            j: index[&b],
            constraint: Constraint::Distance { length, sigma: DISTANCE_SIGMA * length.max(0.2 * step) },
        });
    }
    if let (Some(rig), Some(est)) = (rig, rig_est) {
        let pos_sigma = (0.02 * est.median_step.unwrap_or(step))
            .max(0.05 * est.baseline_in_front.norm())
            .max(1e-4);
        for &(f, b) in &rig.pairs {
            if let (Some(&i), Some(&j)) = (index.get(&f), index.get(&b)) {
                edges.push(Edge {
                    i,
                    j,
                    constraint: Constraint::Rig {
                        rotation: est.back_from_front,
                        baseline: est.baseline_in_front,
                        pos_sigma,
                    },
                });
            }
        }
    }
    let fixed = index[&model.first];
    let slot: Vec<Option<usize>> = (0..ids.len())
        .scan(0, |next, k| Some(if k == fixed { None } else { *next += 6; Some(*next - 6) }))
        .collect();
    let dimension = 6 * (ids.len() - 1);
    let cost = |r: &[UnitQuaternion<f64>], c: &[Vector3<f64>]| -> f64 {
        edges.iter().map(|e| huber(edge_residual(&e.constraint, &r[e.i], &c[e.i], &r[e.j], &c[e.j]).norm()).0).sum()
    };
    let perturb = |r: &UnitQuaternion<f64>, c: &Vector3<f64>, k: usize, h: f64| {
        let mut delta = Vector3::zeros();
        delta[k % 3] = h;
        if k < 3 { (UnitQuaternion::from_scaled_axis(delta) * r, *c) } else { (*r, c + delta) }
    };
    let mut current = cost(&rotations, &centers);
    let mut lambda = 1e-3;
    let max_iters = if ids.len() > 800 { 25 } else { 100 };
    let stop_rel = if ids.len() > 800 { 1e-6 } else { 1e-10 };
    for _ in 0..max_iters {
        anyhow::ensure!(!crate::features::STOP.load(std::sync::atomic::Ordering::Relaxed), "interrupted");
        let mut h = DMatrix::<f64>::zeros(dimension, dimension);
        let mut g = DVector::<f64>::zeros(dimension);
        let edge_terms: Vec<(f64, DVector<f64>, Vec<(usize, DVector<f64>)>)> = edges
            .par_iter()
            .map(|e| {
                let base = edge_residual(&e.constraint, &rotations[e.i], &centers[e.i], &rotations[e.j], &centers[e.j]);
                let weight = huber(base.norm()).1;
                let mut columns = Vec::with_capacity(12);
                for (side, camera) in [(0, e.i), (1, e.j)] {
                    let Some(offset) = slot[camera] else { continue };
                    for k in 0..6 {
                        let eps = 1e-6;
                        let eval = |step_h: f64| {
                            let (r, c) = perturb(&rotations[camera], &centers[camera], k, step_h);
                            if side == 0 {
                                edge_residual(&e.constraint, &r, &c, &rotations[e.j], &centers[e.j])
                            } else {
                                edge_residual(&e.constraint, &rotations[e.i], &centers[e.i], &r, &c)
                            }
                        };
                        columns.push((offset + k, (eval(eps) - eval(-eps)) / (2. * eps)));
                    }
                }
                (weight, base, columns)
            })
            .collect();
        for (weight, base, columns) in &edge_terms {
            for (a, ja) in columns {
                g[*a] += weight * ja.dot(base);
                for (b, jb) in columns {
                    h[(*a, *b)] += weight * ja.dot(jb);
                }
            }
        }
        for i in 0..dimension {
            h[(i, i)] += lambda * h[(i, i)].max(1e-9);
        }
        let Some(step) = crate::ba::spd_solve(h, &-g) else {
            lambda *= 10.;
            if lambda > 1e10 { break; }
            continue;
        };
        let mut r = rotations.clone();
        let mut c = centers.clone();
        for k in 0..ids.len() {
            if let Some(o) = slot[k] {
                r[k] = UnitQuaternion::from_scaled_axis(Vector3::new(step[o], step[o + 1], step[o + 2])) * r[k];
                c[k] += Vector3::new(step[o + 3], step[o + 4], step[o + 5]);
            }
        }
        let trial = cost(&r, &c);
        if trial.is_finite() && trial < current {
            let improvement = current - trial;
            rotations = r;
            centers = c;
            current = trial;
            lambda = (lambda / 3.).max(1e-9);
            if improvement < stop_rel * current.max(1e-30) { break; }
        } else {
            lambda *= 10.;
            if lambda > 1e10 { break; }
        }
    }
    Ok(ids
        .iter()
        .enumerate()
        .map(|(k, &id)| (id, Pose { rotation: rotations[k], translation: -(rotations[k] * centers[k]) }))
        .collect())
}

/// Least-squares intersection of the observation rays.
fn intersect(poses: &BTreeMap<u32, Pose>, obs: &[Observation]) -> Option<Vector3<f64>> {
    let mut a = Matrix3::zeros();
    let mut rhs = Vector3::zeros();
    for o in obs {
        let pose = poses.get(&o.body)?;
        let d = pose.rotation.inverse() * o.ray;
        let p = Matrix3::identity() - d * d.transpose();
        a += p;
        rhs += p * pose.center();
    }
    a.cholesky().map(|c| c.solve(&rhs))
}

/// Triangulate with the mapper gates, dropping the worst observation until the rest agree.
pub fn triangulate_robust(poses: &BTreeMap<u32, Pose>, obs: Vec<Observation>) -> Option<(Vector3<f64>, Vec<Observation>)> {
    triangulate_robust_scene(None, poses, obs)
}
fn triangulate_robust_scene(
    scene: Option<&Scene>,
    poses: &BTreeMap<u32, Pose>,
    mut obs: Vec<Observation>,
) -> Option<(Vector3<f64>, Vec<Observation>)> {
    loop {
        let tri = match scene {
            Some(s) => mapper::triangulate_observations_scene(s, poses, &obs),
            None => mapper::triangulate_observations(poses, &obs),
        };
        if let Some(xyz) = tri {
            return Some((xyz, obs));
        }
        if obs.len() <= 2 {
            return None;
        }
        let x = intersect(poses, &obs)?;
        let worst = obs
            .iter()
            .enumerate()
            .map(|(k, o)| {
                let offset = scene
                    .and_then(|s| s.sensor(o.sensor).ok())
                    .and_then(|s| s.translation().ok())
                    .unwrap_or_else(Vector3::zeros);
                let v = poses[&o.body].transform(x) - offset;
                let error = if v.norm() > 1e-12 { v.normalize().dot(&o.ray).clamp(-1., 1.).acos() } else { std::f64::consts::PI };
                (k, error)
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))?
            .0;
        obs.remove(worst);
    }
}

fn retriangulate(model: &mut Model, scene: &Scene) {
    let poses = &model.poses;
    let points: Vec<Point> = std::mem::take(&mut model.points)
        .into_par_iter()
        .filter_map(|p| {
            triangulate_robust_scene(Some(scene), poses, p.observations)
                .map(|(xyz, observations)| Point { id: p.id, xyz, rgb: p.rgb, observations })
        })
        .collect();
    model.points = points;
}

/// Add tracks the mapper rejected outright, now that the poses agree across junctions.
fn add_tracks<F: FeatureView>(model: &mut Model, tracks: &[Track], scene: &Scene, data: &BTreeMap<u32, Vec<F>>) -> Result<usize> {
    let existing: BTreeSet<_> = model.points.iter().map(|p| p.id).collect();
    let assigned: BTreeSet<_> = model.points.iter().flat_map(|p| p.observations.iter().map(|o| (o.body, o.sensor, o.feature))).collect();
    let candidates = tracks
        .iter()
        .filter(|t| !existing.contains(&t.id))
        .map(|t| {
            let obs = t
                .features
                .iter()
                .filter(|(body, _)| model.poses.contains_key(body))
                .map(|&(body, index)| mapper::observation(scene, data, body, index))
                .collect::<Result<Vec<_>>>()?;
            Ok((t, obs.into_iter().filter(|o| !assigned.contains(&(o.body, o.sensor, o.feature))).collect::<Vec<_>>()))
        })
        .collect::<Result<Vec<_>>>()?;
    let poses = &model.poses;
    let added: Vec<Point> = candidates
        .into_par_iter()
        .filter(|(_, obs)| obs.len() >= 2)
        .filter_map(|(t, obs)| {
            triangulate_robust_scene(Some(scene), poses, obs).map(|(xyz, observations)| {
                let (body, index) = t.features[0];
                Point { id: t.id, xyz, rgb: data[&body][index].rgb(), observations }
            })
        })
        .collect();
    let count = added.len();
    model.points.extend(added);
    Ok(count)
}

fn median_residual_deg(model: &Model) -> f64 {
    let mut e: Vec<f64> = model
        .points
        .par_iter()
        .flat_map_iter(|p| p.observations.iter().map(|o| model.poses[&o.body].transform(p.xyz).normalize().dot(&o.ray).clamp(-1., 1.).acos().to_degrees()))
        .collect();
    if e.is_empty() {
        return 0.;
    }
    let mid = e.len() / 2;
    *e.select_nth_unstable_by(mid, f64::total_cmp).1
}

/// Unit-baseline gauge: the first pose is untouched, so scaling centres about it keeps it identity.
fn normalize_gauge(model: &mut Model) {
    let scale = model.poses[&model.second].translation.norm();
    if scale > 1e-12 {
        for p in model.poses.values_mut() {
            p.translation /= scale;
        }
        for p in &mut model.points {
            p.xyz /= scale;
        }
    }
}

pub fn repair<F: FeatureView>(
    model: &mut Model,
    scene: &Scene,
    data: &BTreeMap<u32, Vec<F>>,
    pairs: &[Pair],
    tracks: &[Track],
    orders: &BTreeMap<u32, u32>,
    report: &mut mapper::Report,
) -> Result<serde_json::Value> {
    let started = web_time::Instant::now();
    let before = summarize(&audit(model, scene, data, pairs)?);
    let rig = crate::dual_fisheye::DualFisheyeRig::from_scene(scene);
    let rig_before = rig.as_ref().map(|r| r.audit(model));
    let rig_needs_repair = rig_before.as_ref().is_some_and(|a| a.broken_intervals > 0);
    // On large dual-fisheye captures without any sustained rig break, minor isolated drift (<2% pairs)
    // is handled directly by the rig-coupled pixel BA right after, avoiding an expensive dense pose graph.
    let skip_large_rig_graph = rig.is_some()
        && !rig_needs_repair
        && model.poses.len() > 800
        && before.broken * 100 < before.pairs.max(1) * 2;
    if (before.broken == 0 || skip_large_rig_graph) && !rig_needs_repair {
        return Ok(serde_json::json!({"stage":"pose_consistency","repair":"not_needed","before":before,"rig_before":rig_before,
            "seconds":started.elapsed().as_secs_f64()}));
    }
    eprintln!("{}", serde_json::json!({"stage":"pose_consistency_repair_start","broken":before.broken,"pairs":before.pairs,"rig_before":rig_before}));
    let residual_before = median_residual_deg(model);
    let mut candidate = model.clone();
    // Wrongly verified pairs would drag the whole graph; keep them out of the relaxation.
    let wrong: BTreeSet<_> = cycle_errors(pairs).into_iter().filter(|&(_, e)| e > WRONG_PAIR_CYCLE_DEG).map(|(k, _)| k).collect();
    let rig_est = rig.as_ref().and_then(|r| r.estimate(&model.poses));
    candidate.poses = pose_graph(model, pairs, orders, &wrong, rig.as_ref(), rig_est.as_ref())?;
    normalize_gauge(&mut candidate);
    let all: BTreeSet<u32> = candidate.poses.keys().copied().collect();
    let mut iterations = Vec::new();
    let mut added = 0;
    for round in 0..2 {
        retriangulate(&mut candidate, scene);
        if round == 0 {
            added = add_tracks(&mut candidate, tracks, scene, data)?;
        }
        iterations.extend(ba::optimize_scene(&mut candidate, scene, &all, 30)?);
    }
    retriangulate(&mut candidate, scene);
    let completion = mapper::complete_points(&mut candidate, scene, data, pairs)?;
    let (refine_iterations, refinement) = mapper::refine_completed_scene(&mut candidate, Some(scene))?;
    iterations.extend(refine_iterations);
    let after = summarize(&audit(&candidate, scene, data, pairs)?);
    let rig_after = rig.as_ref().map(|r| r.audit(&candidate));
    let residual_after = median_residual_deg(&candidate);
    let pair_improved = after.broken < before.broken
        && after.mean_fit >= before.mean_fit
        && residual_after <= residual_before * MAX_RESIDUAL_RISE
        && candidate.points.len() * 10 >= model.points.len() * 9;
    let rig_improved = match (&rig_before, &rig_after) {
        (Some(rb), Some(ra)) if rig_needs_repair => {
            (ra.broken_intervals < rb.broken_intervals
                || (ra.broken_intervals == rb.broken_intervals && ra.broken_pairs < rb.broken_pairs))
                && after.broken <= before.broken
                && residual_after <= residual_before * 1.25
                && candidate.points.len() * 10 >= model.points.len() * 8
        }
        _ => false,
    };
    let accepted = pair_improved || rig_improved;
    let max_center_shift = model.poses.iter().map(|(id, p)| (candidate.poses[id].center() - p.center()).norm()).fold(0., f64::max);
    let summary = serde_json::json!({"stage":"pose_consistency","repair":if accepted {"accepted"} else {"rejected"},
        "before":before,"after":after,"rig_before":rig_before,"rig_after":rig_after,"residual_median_deg":[residual_before,residual_after],
        "points":[model.points.len(),candidate.points.len()],"tracks_added":added,
        "max_center_shift_baseline_units":max_center_shift,"completion":completion,"refinement":refinement,
        "seconds":started.elapsed().as_secs_f64()});
    if accepted {
        report.ba.extend(iterations);
        *model = candidate;
    }
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Verification;
    use crate::matching::Match;

    fn obs(pose: &Pose, body: u32, feature: u32, x: Vector3<f64>) -> Observation {
        Observation { body, sensor: 1, feature, ray: pose.transform(x).normalize(), pixel: [0., 0.] }
    }

    fn fit(fit: f64, direction_deg: f64, parallax_deg: f64, cycle_deg: Option<f64>) -> PairFit {
        PairFit { a: 1, b: 2, inliers: 100, fit, rotation_deg: 0.3, direction_deg, parallax_deg,
                  disagreement_deg: parallax_deg * direction_deg.to_radians().sin(), cycle_deg }
    }

    #[test]
    fn only_visible_disagreement_between_trustworthy_pairs_counts_as_broken() {
        // 0930 junction: high parallax, direction off by tens of degrees.
        assert!(fit(0.10, 68., 12.4, Some(0.11)).broken());
        // Distant scene with 1.6 deg parallax: a 10 deg direction difference is below the noise.
        assert!(!fit(0.13, 10., 1.6, None).broken());
        // Loop pair whose own rotation is ambiguous: sub-degree disagreement.
        assert!(!fit(0.45, 0.5, 10.3, Some(0.62)).broken());
        // Verified wrongly: its rotation contradicts every third-camera composition.
        assert!(!fit(0.0, 136., 99., Some(96.)).broken());
        assert!(fit(0.7, 20., 12., Some(0.3)).weak() && !fit(0.7, 20., 12., Some(0.3)).broken());
    }

    fn pair(a: u32, b: u32, rotation: UnitQuaternion<f64>) -> Pair {
        Pair {
            a,
            b,
            proposal: "test".into(),
            seed_matches: None,
            matches: vec![],
            verification: Verification {
                label: "valid_translation".into(),
                reason: "test".into(),
                pose: Some(Pose { rotation, translation: Vector3::x() }),
                inliers: vec![],
                trials: 1,
                median_parallax_degrees: 5.,
            },
        }
    }

    #[test]
    fn cycle_errors_expose_a_wrongly_verified_rotation() {
        // Absolute yaw per camera; every pair is consistent except 0-1, which is off by 90 degrees.
        let yaw = |k: u32| UnitQuaternion::from_euler_angles(0., 0.1 * k as f64, 0.);
        let mut pairs = Vec::new();
        for a in 0..5u32 {
            for b in a + 1..5 {
                let mut r = yaw(b) * yaw(a).inverse();
                if (a, b) == (0, 1) {
                    r = UnitQuaternion::from_euler_angles(0., std::f64::consts::FRAC_PI_2, 0.) * r;
                }
                pairs.push(pair(a, b, r));
            }
        }
        let cycles = cycle_errors(&pairs);
        assert!(cycles[&(0, 1)] > 80.);
        assert!(cycles[&(2, 3)] < 1e-6);
    }

    #[test]
    fn robust_triangulation_drops_only_the_bad_observation() {
        let poses: BTreeMap<u32, Pose> = (0..4)
            .map(|k| (k, Pose { rotation: UnitQuaternion::identity(), translation: Vector3::new(-(k as f64), 0., 0.) }))
            .collect();
        let x = Vector3::new(1.5, 0.3, 6.);
        let mut o: Vec<_> = (0..4).map(|k| obs(&poses[&k], k, k, x)).collect();
        o[2].ray = (o[2].ray + Vector3::new(0.05, 0., 0.)).normalize();
        assert!(mapper::triangulate_observations(&poses, &o).is_none());
        let (xyz, kept) = triangulate_robust(&poses, o).unwrap();
        assert_eq!(kept.iter().map(|o| o.body).collect::<Vec<_>>(), vec![0, 1, 3]);
        assert!((xyz - x).norm() < 1e-6);
    }

    #[test]
    fn pose_graph_closes_a_broken_junction() {
        // Cameras on a line; the model misplaces camera 2 sideways, the verified pairs disagree.
        let truth: Vec<Pose> = (0..5)
            .map(|k| Pose { rotation: UnitQuaternion::identity(), translation: Vector3::new(-(k as f64), 0., 0.) })
            .collect();
        let mut poses: BTreeMap<u32, Pose> = truth.iter().enumerate().map(|(k, p)| (k as u32, p.clone())).collect();
        poses.get_mut(&2).unwrap().translation = Vector3::new(-2., -0.6, 0.);
        let model = Model { poses, points: vec![], first: 0, second: 1 };
        let mut pairs = Vec::new();
        for a in 0..5u32 {
            for b in a + 1..(a + 3).min(5) {
                let (pa, pb) = (&truth[a as usize], &truth[b as usize]);
                let rotation = pb.rotation * pa.rotation.inverse();
                let translation = (pb.translation - rotation * pa.translation).normalize();
                pairs.push(Pair {
                    a,
                    b,
                    proposal: "test".into(),
                    seed_matches: None,
                    matches: (0..40).map(|i| Match { a: i, b: i, distance: 0.1 }).collect(),
                    verification: Verification {
                        label: "valid_translation".into(),
                        reason: "test".into(),
                        pose: Some(Pose { rotation, translation }),
                        inliers: (0..40).collect(),
                        trials: 1,
                        median_parallax_degrees: 5.,
                    },
                });
            }
        }
        let orders = (0..5).map(|k| (k, k)).collect();
        let relaxed = pose_graph(&model, &pairs, &orders, &BTreeSet::new(), None, None).unwrap();
        // Directions fix the sideways error; along the line only the distance prior (built from the
        // misplaced model) decides, so camera 2 just has to sit back between its neighbours.
        let c = relaxed[&2].center();
        assert!(c.y.abs() < 0.01 && c.z.abs() < 0.01, "{c:?}");
        assert!(relaxed[&1].center().x < c.x && c.x < relaxed[&3].center().x, "{c:?}");
        assert!(relaxed[&0].translation.norm() < 1e-12);
    }
}
