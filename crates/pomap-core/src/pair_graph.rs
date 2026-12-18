// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap src/pair_graph.rs (f4d9086); see NOTICE.
//! Doppelganger pair filter: global rotation consensus over the verified pair graph.
//!
//! Repeated or symmetric structure (tiled floors, identical facades, rooms seen from opposite
//! sides) lets two images that show different places pass five-point verification with a wrong
//! relative pose. Such pairs poison everything downstream: their matches merge tracks and vote
//! 2D/3D associations, so whole groups of cameras register mirrored or rotated by 180 degrees.
//!
//! Each verified pair predicts the relative rotation of its two cameras. True pairs agree with
//! each other around every loop of the graph; wrong pairs do not, and they do not agree with each
//! other either. Global camera rotations are grown one camera at a time, each placed at the
//! candidate rotation that the most inlier-weighted pairs to already placed cameras agree on (a
//! single wrong pair never outvotes a consistent neighbourhood), then refined by chordal rotation
//! averaging over the agreeing pairs. Pairs that contradict the consensus are removed before
//! tracks and associations are built. Pairs that close no loop are never removed.
use crate::{geometry::Pose, matching::Pair};
use nalgebra::{Matrix3, Rotation3, UnitQuaternion};
use serde::Serialize;
use std::collections::{BTreeMap, BinaryHeap};

/// Minimum rejection angle. True pairs measured 0.1-2 deg (wide-angle, low parallax up to 4.4);
/// doppelganger pairs 10-180 deg.
const MIN_GATE_DEG: f64 = 5.0;
/// Ceiling for the adaptive gate (uncalibrated intrinsics inflate true residuals).
const MAX_GATE_DEG: f64 = 10.0;
/// Gate = this many times the median residual of agreeing pairs, clamped to the range above.
const GATE_SCALE: f64 = 8.0;
/// Candidate rotations per camera are drawn from its strongest placed pairs only.
const MAX_CANDIDATES: usize = 24;
const REFINE_ITERATIONS: usize = 4;
/// Never trust a consensus that throws away most of the verified evidence.
const MAX_REJECTED_WEIGHT: f64 = 0.5;

#[derive(Clone, Debug, Serialize)]
pub struct Rejected {
    pub a: u32,
    pub b: u32,
    pub inliers: usize,
    pub residual_deg: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Report {
    pub event: &'static str,
    pub state: &'static str,
    pub cameras: usize,
    pub pairs: usize,
    pub rejected: usize,
    pub rejected_weight_fraction: f64,
    pub gate_deg: f64,
    pub agreeing_median_deg: f64,
    pub worst: Vec<Rejected>,
}

struct Edge {
    a: u32,
    b: u32,
    /// Rotation of b relative to a: R_b = rotation * R_a.
    rotation: UnitQuaternion<f64>,
    weight: f64,
}

fn usable(p: &Pair) -> bool {
    p.verification.pose.is_some()
        && matches!(p.verification.label.as_str(), "valid_translation" | "degenerate")
        && p.a != p.b
}

fn residual(e: &Edge, global: &BTreeMap<u32, UnitQuaternion<f64>>) -> Option<f64> {
    let (ra, rb) = (global.get(&e.a)?, global.get(&e.b)?);
    Some((e.rotation.inverse() * rb * ra.inverse()).angle().to_degrees())
}

/// Rotation of `to` predicted by edge `e` from the placed rotation of `from`.
fn predict(e: &Edge, from: u32, placed: &UnitQuaternion<f64>) -> UnitQuaternion<f64> {
    if from == e.a { e.rotation * placed } else { e.rotation.inverse() * placed }
}

fn other(e: &Edge, n: u32) -> u32 {
    if e.a == n { e.b } else { e.a }
}

/// Best consensus rotation for `n` from its edges to placed cameras, with its agreeing weight.
fn consensus(
    n: u32,
    adjacency: &BTreeMap<u32, Vec<usize>>,
    edges: &[Edge],
    global: &BTreeMap<u32, UnitQuaternion<f64>>,
    gate: f64,
) -> Option<(f64, UnitQuaternion<f64>)> {
    let mut predictions: Vec<(UnitQuaternion<f64>, f64)> = adjacency[&n]
        .iter()
        .filter_map(|&i| {
            let e = &edges[i];
            let o = other(e, n);
            global.get(&o).map(|r| (predict(e, o, r), e.weight))
        })
        .collect();
    if predictions.is_empty() {
        return None;
    }
    predictions.sort_by(|x, y| y.1.total_cmp(&x.1));
    predictions
        .iter()
        .take(MAX_CANDIDATES)
        .map(|(candidate, _)| {
            let support: f64 = predictions
                .iter()
                .filter(|(p, _)| p.angle_to(candidate).to_degrees() < gate)
                .map(|(_, w)| w)
                .sum();
            (support, *candidate)
        })
        .max_by(|x, y| x.0.total_cmp(&y.0))
}

#[derive(PartialEq)]
struct Queued(f64, u32);
impl Eq for Queued {}
impl PartialOrd for Queued {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Queued {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0).then(other.1.cmp(&self.1))
    }
}

/// Global rotations by weighted consensus growth. `fixed` rotations (e.g. a trusted coarse
/// model) are kept and seed the growth; otherwise every component starts at its best-connected
/// camera.
fn estimate(
    edges: &[Edge],
    adjacency: &BTreeMap<u32, Vec<usize>>,
    fixed: &BTreeMap<u32, UnitQuaternion<f64>>,
    gate: f64,
) -> BTreeMap<u32, UnitQuaternion<f64>> {
    let mut global: BTreeMap<u32, UnitQuaternion<f64>> =
        fixed.iter().filter(|(n, _)| adjacency.contains_key(n)).map(|(n, r)| (*n, *r)).collect();
    let strength: BTreeMap<u32, f64> = adjacency
        .iter()
        .map(|(n, list)| (*n, list.iter().map(|&i| edges[i].weight).sum()))
        .collect();
    loop {
        let mut heap = BinaryHeap::new();
        for (&n, list) in adjacency {
            if global.contains_key(&n) {
                continue;
            }
            if list.iter().any(|&i| global.contains_key(&other(&edges[i], n))) {
                if let Some((s, _)) = consensus(n, adjacency, edges, &global, gate) {
                    heap.push(Queued(s, n));
                }
            }
        }
        if heap.is_empty() {
            // Start the next component at its best-connected camera.
            let Some((&start, _)) = strength
                .iter()
                .filter(|(n, _)| !global.contains_key(n))
                .max_by(|x, y| x.1.total_cmp(y.1).then(y.0.cmp(x.0)))
            else {
                break;
            };
            global.insert(start, UnitQuaternion::identity());
            continue;
        }
        while let Some(Queued(score, n)) = heap.pop() {
            if global.contains_key(&n) {
                continue;
            }
            let Some((current, rotation)) = consensus(n, adjacency, edges, &global, gate) else {
                continue;
            };
            if current > score + 1e-9 {
                heap.push(Queued(current, n));
                continue;
            }
            global.insert(n, rotation);
            for &i in &adjacency[&n] {
                let o = other(&edges[i], n);
                if !global.contains_key(&o)
                    && let Some((s, _)) = consensus(o, adjacency, edges, &global, gate)
                {
                    heap.push(Queued(s, o));
                }
            }
        }
    }
    // Chordal L2 rotation averaging over agreeing pairs, fixed cameras held.
    for _ in 0..REFINE_ITERATIONS {
        let nodes: Vec<u32> = global.keys().copied().filter(|n| !fixed.contains_key(n)).collect();
        for n in nodes {
            let mut sum = Matrix3::zeros();
            for &i in &adjacency[&n] {
                let e = &edges[i];
                let o = other(e, n);
                if residual(e, &global).is_some_and(|r| r < gate) {
                    sum += predict(e, o, &global[&o]).to_rotation_matrix().into_inner() * e.weight;
                }
            }
            if sum.norm() > 0.0 {
                let svd = sum.svd(true, true);
                let (u, v_t) = (svd.u.unwrap(), svd.v_t.unwrap());
                let mut d = Matrix3::identity();
                d[(2, 2)] = (u * v_t).determinant().signum();
                let r = Rotation3::from_matrix_unchecked(u * d * v_t);
                global.insert(n, UnitQuaternion::from_rotation_matrix(&r));
            }
        }
    }
    global
}

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mid = v.len() / 2;
    *v.select_nth_unstable_by(mid, f64::total_cmp).1
}

/// Removes verified pairs whose relative rotation contradicts the global rotation consensus.
/// `reference` poses (a trusted earlier model) anchor the consensus when given.
pub fn filter(pairs: &mut Vec<Pair>, reference: Option<&BTreeMap<u32, Pose>>) -> Report {
    let edges: Vec<Edge> = pairs
        .iter()
        .filter(|p| usable(p))
        .map(|p| Edge {
            a: p.a,
            b: p.b,
            rotation: p.verification.pose.as_ref().unwrap().rotation,
            weight: p.verification.inliers.len().max(1) as f64,
        })
        .collect();
    let mut adjacency: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (i, e) in edges.iter().enumerate() {
        adjacency.entry(e.a).or_default().push(i);
        adjacency.entry(e.b).or_default().push(i);
    }
    let mut report = Report {
        event: "pair_graph_filter",
        state: "kept_all",
        cameras: adjacency.len(),
        pairs: edges.len(),
        rejected: 0,
        rejected_weight_fraction: 0.0,
        gate_deg: MIN_GATE_DEG,
        agreeing_median_deg: 0.0,
        worst: vec![],
    };
    // A tree has no loops to check.
    if edges.len() < adjacency.len() + 2 {
        report.state = "no_redundancy";
        return report;
    }
    let fixed: BTreeMap<u32, UnitQuaternion<f64>> = reference
        .map(|r| r.iter().map(|(n, p)| (*n, p.rotation)).collect())
        .unwrap_or_default();
    let mut gate = MIN_GATE_DEG;
    let mut global = estimate(&edges, &adjacency, &fixed, gate);
    // Adapt the gate to the measured noise of agreeing pairs, then re-estimate once.
    let agreeing: Vec<f64> =
        edges.iter().filter_map(|e| residual(e, &global)).filter(|&r| r < gate).collect();
    let adapted = (median(agreeing) * GATE_SCALE).clamp(MIN_GATE_DEG, MAX_GATE_DEG);
    if adapted > gate + 1e-9 {
        gate = adapted;
        global = estimate(&edges, &adjacency, &fixed, gate);
    }
    report.gate_deg = gate;
    let residuals: Vec<Option<f64>> = edges.iter().map(|e| residual(e, &global)).collect();
    report.agreeing_median_deg =
        median(residuals.iter().flatten().copied().filter(|&r| r < gate).collect());
    let total: f64 = edges.iter().map(|e| e.weight).sum();
    let mut rejected: Vec<Rejected> = edges
        .iter()
        .zip(&residuals)
        .filter_map(|(e, r)| {
            r.filter(|&r| r >= gate).map(|r| Rejected { a: e.a, b: e.b, inliers: e.weight as usize, residual_deg: r })
        })
        .collect();
    let rejected_weight: f64 = rejected.iter().map(|r| r.inliers as f64).sum();
    report.rejected_weight_fraction = if total > 0.0 { rejected_weight / total } else { 0.0 };
    if rejected.is_empty() {
        return report;
    }
    if report.rejected_weight_fraction > MAX_REJECTED_WEIGHT {
        report.state = "ambiguous_kept_all";
        report.rejected = rejected.len();
        return report;
    }
    let drop: std::collections::BTreeSet<(u32, u32)> = rejected.iter().map(|r| (r.a, r.b)).collect();
    pairs.retain(|p| !(usable(p) && drop.contains(&(p.a, p.b))));
    report.state = "filtered";
    report.rejected = rejected.len();
    rejected.sort_by(|x, y| y.inliers.cmp(&x.inliers));
    rejected.truncate(20);
    report.worst = rejected;
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Verification;
    use nalgebra::{Vector3, Unit};

    fn pair(a: u32, b: u32, rotation: UnitQuaternion<f64>, inliers: usize) -> Pair {
        Pair {
            seed_matches: None,
            a,
            b,
            proposal: String::new(),
            matches: vec![],
            verification: Verification {
                label: "valid_translation".into(),
                reason: String::new(),
                pose: Some(Pose { rotation, translation: Vector3::x() }),
                inliers: (0..inliers).collect(),
                trials: 0,
                median_parallax_degrees: 1.0,
            },
        }
    }

    /// Ring of cameras looking inward; wrong pairs connect cameras on opposite sides as if they
    /// were neighbours (the 180-degree doppelganger of a symmetric scene).
    #[test]
    fn rejects_symmetric_doppelganger_pairs_and_keeps_true_loops() {
        let n = 24u32;
        let truth: BTreeMap<u32, UnitQuaternion<f64>> = (0..n)
            .map(|i| (i, UnitQuaternion::from_axis_angle(&Vector3::y_axis(), i as f64 * std::f64::consts::TAU / n as f64)))
            .collect();
        let noise = |k: u32| {
            let axis = Unit::new_normalize(Vector3::new(1.0, (k % 7) as f64, (k % 3) as f64 + 0.5));
            UnitQuaternion::from_axis_angle(&axis, 0.3f64.to_radians())
        };
        let mut pairs = vec![];
        for i in 0..n {
            for step in 1..=3 {
                let j = (i + step) % n;
                pairs.push(pair(i, j, noise(i * 31 + j) * truth[&j] * truth[&i].inverse(), 400));
            }
        }
        // Opposite cameras claimed as near neighbours: off by about 180 degrees.
        let mut wrong = vec![];
        for i in 0..n / 2 {
            let j = i + n / 2 + 1;
            let claimed = truth[&((i + 1) % n)] * truth[&i].inverse();
            pairs.push(pair(i, j % n, claimed, 150));
            wrong.push((i, j % n));
        }
        let report = filter(&mut pairs, None);
        assert_eq!(report.state, "filtered");
        for (a, b) in &wrong {
            assert!(!pairs.iter().any(|p| (p.a, p.b) == (*a, *b)), "kept wrong pair {a}-{b}");
        }
        assert_eq!(pairs.len(), (n * 3) as usize, "dropped a true pair");
    }

    #[test]
    fn consistent_graph_is_untouched_and_trees_are_skipped() {
        let r = |deg: f64| UnitQuaternion::from_axis_angle(&Vector3::y_axis(), deg.to_radians());
        let mut tree = vec![pair(1, 2, r(10.), 100), pair(2, 3, r(90.), 100)];
        assert_eq!(filter(&mut tree, None).state, "no_redundancy");
        assert_eq!(tree.len(), 2);
        let mut loops = vec![];
        for i in 0..8u32 {
            for j in i + 1..8 {
                loops.push(pair(i, j, r(15. * (j - i) as f64), 200));
            }
        }
        let before = loops.len();
        assert_eq!(filter(&mut loops, None).state, "kept_all");
        assert_eq!(loops.len(), before);
    }

    #[test]
    fn reference_poses_anchor_the_consensus() {
        let r = |deg: f64| UnitQuaternion::from_axis_angle(&Vector3::y_axis(), deg.to_radians());
        let reference: BTreeMap<u32, Pose> = (0..4u32)
            .map(|i| (i, Pose { rotation: r(20. * i as f64), translation: Vector3::zeros() }))
            .collect();
        let mut pairs = vec![
            pair(0, 1, r(20.), 300),
            pair(1, 2, r(20.), 300),
            pair(2, 3, r(20.), 300),
            pair(0, 2, r(40.), 300),
            pair(1, 3, r(40.), 300),
            pair(0, 3, r(240.), 100),
        ];
        let report = filter(&mut pairs, Some(&reference));
        assert_eq!(report.rejected, 1);
        assert!(!pairs.iter().any(|p| (p.a, p.b) == (0, 3)));
    }
}
