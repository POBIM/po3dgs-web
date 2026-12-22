//! Overlap graph between splats (prototype; training uses it only with `--isolation-decay`).
//!
//! Every other refinement rule judges a splat alone. Here two splats are linked when
//! their ellipsoids overlap, `Δᵀ(Σa + Σb)⁻¹Δ < reach²`, and a splat is described by the
//! size of the connected group it belongs to. Surfaces, wires and anything attached to
//! them form groups of thousands; a floater, or a small clump of them, forms a group of
//! a few. Relative to each splat's own shape, so there is no scene-unit threshold.
//!
//! Links are tested between each splat and its K nearest centers. That misses a small
//! splat lying on a large one whose center is far away (a light switch on a plain
//! wall), so splats still in a small group afterwards are also tested against every
//! splat whose ellipsoid reaches them.
use glam::{DMat3, DVec3};
use rayon::prelude::*;

pub(crate) const K: usize = 8;
/// Training's link distance, in combined standard deviations.
pub(crate) const REACH: f32 = 2.;
/// Training treats groups with fewer splats than this as suspects.
pub(crate) const SMALL: u32 = 32;
const LEAF: usize = 16;

struct Node {
    /// Leaf (`left == 0`): `order[lo..hi]`. Inner: children `left`, `left + 1`.
    lo: u32,
    hi: u32,
    left: u32,
    axis: u8,
    split: f32,
    /// Tight box of the centers below, and the largest reach radius among them.
    min: [f32; 3],
    max: [f32; 3],
    radius: f32,
}

impl Node {
    /// From `p` to the box, never more than the distance computed to a point inside it.
    fn distance_squared(&self, p: [f32; 3]) -> f32 {
        let d: [f32; 3] = std::array::from_fn(|a| (self.min[a] - p[a]).max(p[a] - self.max[a]).max(0.));
        d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
    }
}

struct Tree {
    /// The points in tree order, so that a leaf lies in one piece of memory: the browser
    /// runs this search on one core, and most of its time went to fetching points.
    points: Vec<[f32; 3]>,
    /// Index of each of them in the caller's list.
    order: Vec<u32>,
    nodes: Vec<Node>,
}

impl Tree {
    fn new(points: &[[f32; 3]], radius: &[f32]) -> Self {
        let node = |lo: usize, hi: usize| Node { lo: lo as u32, hi: hi as u32, left: 0, axis: 0, split: 0.,
            min: [f32::INFINITY; 3], max: [f32::NEG_INFINITY; 3], radius: 0. };
        // Point and index move together while the tree is built.
        let mut items: Vec<([f32; 3], u32)> = points.iter().copied().zip(0..).collect();
        let mut nodes = vec![node(0, points.len())];
        let mut work = vec![0usize];
        while let Some(index) = work.pop() {
            let (lo, hi) = (nodes[index].lo as usize, nodes[index].hi as usize);
            let (mut min, mut max, mut reach) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3], 0f32);
            for (p, i) in &items[lo..hi] {
                for a in 0..3 {
                    min[a] = min[a].min(p[a]);
                    max[a] = max[a].max(p[a]);
                }
                reach = reach.max(radius[*i as usize]);
            }
            nodes[index].min = min;
            nodes[index].max = max;
            nodes[index].radius = reach;
            if hi - lo <= LEAF { continue; }
            let axis = (0..3).max_by(|&a, &b| (max[a] - min[a]).total_cmp(&(max[b] - min[b]))).unwrap();
            let mid = (hi - lo) / 2;
            items[lo..hi].select_nth_unstable_by(mid, |a, b| a.0[axis].total_cmp(&b.0[axis]));
            let left = nodes.len();
            nodes[index].left = left as u32;
            nodes[index].axis = axis as u8;
            nodes[index].split = items[lo + mid].0[axis];
            nodes.push(node(lo, lo + mid));
            nodes.push(node(lo + mid, hi));
            work.extend([left, left + 1]);
        }
        let (points, order) = items.into_iter().unzip();
        Self { points, order, nodes }
    }

    /// The N nearest other points of the point at `place` in tree order, nearest first, as
    /// (squared distance, index). Only points nearer than `limit` (squared) are found;
    /// places left over hold `u32::MAX`.
    fn nearest<const N: usize>(&self, place: usize, limit: f32) -> [(f32, u32); N] {
        let p = self.points[place];
        let mut best = [(limit, u32::MAX); N];
        let mut stack = [(0f32, 0u32); 64];
        let mut depth = 1;
        while depth > 0 {
            depth -= 1;
            let (away, index) = stack[depth];
            // Checked here, not when it was pushed: the near side has been searched since.
            if away >= best[N - 1].0 { continue; }
            let node = &self.nodes[index as usize];
            if node.left == 0 {
                let (lo, hi) = (node.lo as usize, node.hi as usize);
                let mut distance = [0f32; LEAF];
                for (d, q) in distance.iter_mut().zip(&self.points[lo..hi]) { *d = distance_squared(p, *q); }
                for (at, &d) in (lo..hi).zip(&distance) {
                    if d < best[N - 1].0 && at != place {
                        let mut slot = N - 1;
                        while slot > 0 && best[slot - 1].0 > d {
                            best[slot] = best[slot - 1];
                            slot -= 1;
                        }
                        best[slot] = (d, self.order[at]);
                    }
                }
                continue;
            }
            let (near, far) = if p[node.axis as usize] < node.split { (node.left, node.left + 1) } else { (node.left + 1, node.left) };
            // The far side is pushed first so the near side is searched first.
            for side in [far, near] {
                let away = self.nodes[side as usize].distance_squared(p);
                if away < best[N - 1].0 {
                    stack[depth] = (away, side);
                    depth += 1;
                }
            }
        }
        best
    }

    /// `row` of every point's N nearest within `limit(point)`, in the caller's order.
    /// Searched in tree order: neighbours read the same memory one after the other.
    fn all_nearest<const N: usize, T: Copy + Default + Send>(&self, limit: impl Fn(u32) -> f32 + Sync,
        row: impl Fn(u32, [(f32, u32); N]) -> T + Sync) -> Vec<T> {
        let found: Vec<T> = (0..self.points.len()).into_par_iter().map(|place| {
            let i = self.order[place];
            row(i, self.nearest(place, limit(i)))
        }).collect();
        let mut result = vec![T::default(); found.len()];
        for (&i, value) in self.order.iter().zip(found) { result[i as usize] = value; }
        result
    }

    /// The first splat whose reach radius contains the center of `query` and that `accept`s.
    fn covering(&self, query: u32, p: [f32; 3], radius: &[f32], mut accept: impl FnMut(u32) -> bool) -> Option<u32> {
        let mut stack = vec![0u32];
        while let Some(index) = stack.pop() {
            let node = &self.nodes[index as usize];
            if node.distance_squared(p) >= node.radius * node.radius { continue; }
            if node.left != 0 {
                stack.extend([node.left, node.left + 1]);
                continue;
            }
            for at in node.lo as usize..node.hi as usize {
                let i = self.order[at];
                if i != query && distance_squared(p, self.points[at]) < radius[i as usize].powi(2) && accept(i) {
                    return Some(i);
                }
            }
        }
        None
    }
}

/// Indices of each point's K nearest other points, nearest first. Empty when there are
/// too few points or a position is not finite.
pub(crate) fn nearest(means: &[f32]) -> Vec<[u32; K]> {
    let points: &[[f32; 3]] = means.as_chunks::<3>().0;
    if points.len() <= K || points.iter().any(|p| p.iter().any(|v| !v.is_finite())) { return Vec::new(); }
    let tree = Tree::new(points, &vec![0.; points.len()]);
    tree.all_nearest(|_| f32::INFINITY, |_, near: [_; K]| near.map(|(_, j)| j))
}

/// `row` of every point's N nearest other points, as (squared distance, index), nearest
/// first. With too few points the last ones are (infinity, `u32::MAX`).
pub(crate) fn map_nearest<const N: usize, T: Copy + Default + Send>(points: &[[f32; 3]],
    row: impl Fn(u32, [(f32, u32); N]) -> T + Sync) -> Vec<T> {
    if points.is_empty() { return Vec::new(); }
    Tree::new(points, &vec![0.; points.len()]).all_nearest(|_| f32::INFINITY, row)
}

fn distance_squared(a: [f32; 3], b: [f32; 3]) -> f32 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
}

/// Upper triangle of `R diag(s²) Rᵀ` for a wxyz quaternion (normalized here).
fn covariance(q: &[f32], s: &[f32]) -> [f32; 6] {
    let q = glam::DQuat::from_xyzw(q[1] as f64, q[2] as f64, q[3] as f64, q[0] as f64);
    let q = if q.length_squared() > 0. { q.normalize() } else { glam::DQuat::IDENTITY };
    let r = DMat3::from_quat(q);
    let m = r * DMat3::from_diagonal(DVec3::new(s[0] as f64, s[1] as f64, s[2] as f64).powf(2.)) * r.transpose();
    [m.x_axis.x, m.x_axis.y, m.x_axis.z, m.y_axis.y, m.y_axis.z, m.z_axis.z].map(|v| v as f32)
}

/// Squared distance between two splats in their combined standard deviations.
fn overlap_distance(a: [f32; 3], b: [f32; 3], ca: &[f32; 6], cb: &[f32; 6]) -> f64 {
    let s: [f64; 6] = std::array::from_fn(|i| ca[i] as f64 + cb[i] as f64);
    let sum = DMat3::from_cols_array(&[s[0], s[1], s[2], s[1], s[3], s[4], s[2], s[4], s[5]]);
    let delta = DVec3::new((a[0] - b[0]) as f64, (a[1] - b[1]) as f64, (a[2] - b[2]) as f64);
    if sum.determinant() <= 0. { return if delta == DVec3::ZERO { 0. } else { f64::INFINITY }; }
    let m = delta.dot(sum.inverse() * delta);
    if m.is_finite() { m } else { f64::INFINITY }
}

fn overlap(a: [f32; 3], b: [f32; 3], ca: &[f32; 6], cb: &[f32; 6], reach: f32) -> bool {
    overlap_distance(a, b, ca, cb) < (reach as f64).powi(2)
}

/// Pairs `(distance, a, b)`, `a < b`, of splats where `b` is among the K nearest centers of
/// `a`, closer than `farthest` combined standard deviations and of like shape:
/// `‖Σa − Σb‖ / ‖Σa + Σb‖ < shape_limit`, a limit below 1. All inputs finite.
pub(crate) fn close_pairs(means: &[f32], rotations: &[f32], scales: &[f32], farthest: f32, shape_limit: f32) -> Vec<(f32, u32, u32)> {
    let points: &[[f32; 3]] = means.as_chunks::<3>().0;
    let n = points.len();
    if n <= K { return Vec::new(); }
    let shape: Vec<[f32; 6]> = (0..n).into_par_iter()
        .map(|i| covariance(&rotations[i * 4..i * 4 + 4], &scales[i * 3..i * 3 + 3])).collect();
    let tree = Tree::new(points, &vec![0.; n]);
    // Off-diagonal terms count twice in the Frobenius norm.
    let norm = |c: [f32; 6]| (c[0] * c[0] + c[3] * c[3] + c[5] * c[5] + 2. * (c[1] * c[1] + c[2] * c[2] + c[4] * c[4])).sqrt();
    // How far away such a `b` can be, from `a` alone. Like shapes have ‖Σb‖ < r ‖Σa‖ with
    // r = (1 + limit) / (1 − limit), and Δ² ≤ m² λmax(Σa + Σb) ≤ m² (‖Σa‖ + ‖Σb‖). Nearer
    // points are all still counted among the K, so the pairs are those of a full search.
    let furthest = farthest * farthest * (1. + (1. + shape_limit) / (1. - shape_limit)) * 1.001;
    let limit = |i: u32| furthest * norm(shape[i as usize]) + f32::MIN_POSITIVE;
    let rows = tree.all_nearest(limit, |i, near: [_; K]| near.map(|(_, j)| {
        if j == u32::MAX || j < i { return (f32::INFINITY, u32::MAX); }
        let (a, b) = (&shape[i as usize], &shape[j as usize]);
        let difference = norm(std::array::from_fn(|k| a[k] - b[k])) / norm(std::array::from_fn(|k| a[k] + b[k])).max(1e-30);
        if difference >= shape_limit { return (f32::INFINITY, u32::MAX); }
        (overlap_distance(points[i as usize], points[j as usize], a, b).sqrt() as f32, j)
    }));
    (0..).zip(rows).flat_map(|(i, row)| row.into_iter().filter(|(m, _)| *m < farthest).map(move |(m, j)| (m, i, j))).collect()
}

fn find(parent: &mut [u32], mut i: u32) -> u32 {
    while parent[i as usize] != i {
        parent[i as usize] = parent[parent[i as usize] as usize];
        i = parent[i as usize];
    }
    i
}

fn sizes(parent: &mut [u32]) -> Vec<u32> {
    let mut count = vec![0u32; parent.len()];
    for i in 0..parent.len() as u32 { count[find(parent, i) as usize] += 1; }
    (0..parent.len() as u32).map(|i| count[find(parent, i) as usize]).collect()
}

/// Size of the overlap group of every splat. `rotations` are wxyz, `scales` linear.
/// Groups below `small` get the far-center test of the module doc; a non-finite
/// splat is a group of its own.
pub(crate) fn group_sizes(means: &[f32], rotations: &[f32], scales: &[f32], reach: f32, small: u32) -> Vec<u32> {
    let all: &[[f32; 3]] = means.as_chunks::<3>().0;
    let n = all.len();
    assert!(rotations.len() == n * 4 && scales.len() == n * 3, "splat arrays disagree");
    let finite: Vec<u32> = (0..n).filter(|&i| means[i * 3..i * 3 + 3].iter()
        .chain(&rotations[i * 4..i * 4 + 4]).chain(&scales[i * 3..i * 3 + 3]).all(|v| v.is_finite()))
        .map(|i| i as u32).collect();
    let mut result = vec![1u32; n];
    if finite.len() <= K { return result; }
    let points: Vec<[f32; 3]> = finite.iter().map(|&i| all[i as usize]).collect();
    let shape: Vec<[f32; 6]> = finite.par_iter().map(|&i| {
        let i = i as usize;
        covariance(&rotations[i * 4..i * 4 + 4], &scales[i * 3..i * 3 + 3])
    }).collect();
    // A splat's ellipsoid can reach a center this far away, whatever the other's shape.
    let radius: Vec<f32> = finite.iter().map(|&i| {
        let i = i as usize;
        reach * scales[i * 3..i * 3 + 3].iter().fold(0f32, |a, &b| a.max(b))
    }).collect();
    let tree = Tree::new(&points, &radius);
    let links: Vec<[u32; K]> = tree.all_nearest(|_| f32::INFINITY, |i, near: [_; K]| {
        near.map(|(_, j)| if j != u32::MAX
            && overlap(points[i as usize], points[j as usize], &shape[i as usize], &shape[j as usize], reach) { j } else { i })
    });
    let mut parent: Vec<u32> = (0..points.len() as u32).collect();
    let join = |parent: &mut [u32], a: u32, b: u32| {
        let (a, b) = (find(parent, a), find(parent, b));
        if a != b { parent[a.max(b) as usize] = a.min(b); }
    };
    for (i, row) in links.iter().enumerate() {
        for &j in row { join(&mut parent, i as u32, j); }
    }
    let first = sizes(&mut parent);
    let attached: Vec<(u32, u32)> = (0..points.len() as u32).into_par_iter()
        .filter(|&i| first[i as usize] < small)
        .filter_map(|i| tree.covering(i, points[i as usize], &radius, |j| first[j as usize] >= small
            && overlap(points[i as usize], points[j as usize], &shape[i as usize], &shape[j as usize], reach))
            .map(|j| (i, j)))
        .collect();
    for (i, j) in attached { join(&mut parent, i, j); }
    for (&i, size) in finite.iter().zip(sizes(&mut parent)) { result[i as usize] = size; }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngExt, SeedableRng};

    #[test]
    fn tree_matches_brute_force_on_clustered_points() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        // Uneven density and exact duplicates, as a trained scene has.
        let mut points: Vec<[f32; 3]> = (0..3000).map(|i| {
            let s = if i % 3 == 0 { 0.01 } else { 10. };
            [0, 1, 2].map(|_| rng.random_range(-1.0..1.0f32) * s)
        }).collect();
        points.extend_from_within(..40);
        let radius: Vec<f32> = (0..points.len()).map(|i| if i % 50 == 0 { 4. } else { 0.02 }).collect();
        let tree = Tree::new(&points, &radius);
        for place in (0..points.len()).step_by(7) {
            let i = tree.order[place] as usize;
            assert_eq!(tree.points[place], points[i]);
            let mut all: Vec<(f32, usize)> = (0..points.len()).filter(|&j| j != i)
                .map(|j| (distance_squared(points[i], points[j]), j)).collect();
            all.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let got: [_; K] = tree.nearest(place, f32::INFINITY);
            assert_eq!(got.map(|(d, _)| d).to_vec(), all[..K].iter().map(|(d, _)| *d).collect::<Vec<_>>(), "point {i}");
            assert!(got.iter().all(|(_, j)| *j != i as u32));
            // A limit only hides what lies beyond it.
            let limit = got[4].0;
            let near: [_; K] = tree.nearest(place, limit);
            assert!(got.iter().zip(near).all(|(a, b)| if a.0 < limit { *a == b } else { b == (limit, u32::MAX) }), "point {i}");
            let mut found = Vec::new();
            tree.covering(i as u32, points[i], &radius, |j| { found.push(j as usize); false });
            found.sort_unstable();
            let want: Vec<usize> = all.iter().filter(|(d, j)| *d < radius[*j].powi(2)).map(|(_, j)| *j).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
            assert_eq!(found, want, "point {i}");
        }
    }

    /// A scene in the shapes that decide this rule: `(means, rotations, scales, labels)`.
    fn scene() -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<&'static str>) {
        let mut rng = rand::rngs::StdRng::seed_from_u64(3);
        let (mut means, mut rotations, mut scales, mut labels) = (vec![], vec![], vec![], vec![]);
        let mut add = |label, p: [f32; 3], q: [f32; 4], s: [f32; 3]| {
            means.extend(p); rotations.extend(q); scales.extend(s); labels.push(label);
        };
        let flat = [0.03, 0.03, 0.002];
        // A wall of discs facing the camera at z = 5.
        for _ in 0..4000 {
            add("wall", [rng.random_range(0.0..2.0), rng.random_range(0.0..2.0), 5.], [1., 0., 0., 0.], flat);
        }
        // A plain wall: one large disc with small ones around its center, and a small
        // detail far from that center. The disc's nearest centers are never the detail.
        add("plain", [4.5, 1., 5.], [1., 0., 0., 0.], [0.6, 0.6, 0.002]);
        for _ in 0..40 {
            add("plain", [4.5 + rng.random_range(-0.05..0.05), 1. + rng.random_range(-0.05..0.05), 5.], [1., 0., 0., 0.], [0.01, 0.01, 0.002]);
        }
        for i in 0..12 {
            add("detail", [5.4 + 0.004 * (i % 4) as f32, 1. + 0.004 * (i / 4) as f32, 5.], [1., 0., 0., 0.], [0.003, 0.003, 0.002]);
        }
        // A wire: needles end to end, rotated so their long axis follows x.
        for i in 0..400 {
            add("wire", [i as f32 * 0.005, 3., 4.], [1., 0., 0., 0.], [0.004, 0.0005, 0.0005]);
        }
        // A sparse far field of large blobs.
        for _ in 0..600 {
            add("far", [0, 1, 2].map(|_| rng.random_range(100.0..160.0)), [1., 0., 0., 0.], [6., 6., 6.]);
        }
        // Floaters between the camera and the wall: lone blobs, a clump, and a disc
        // hovering just in front of the wall, parallel to it.
        for i in 0..5 { add("floater", [0.3 * i as f32, 1., 2.5], [1., 0., 0., 0.], [0.02; 3]); }
        for i in 0..6 { add("floater", [1. + 0.02 * i as f32, 0.5, 3.], [1., 0., 0., 0.], [0.02; 3]); }
        add("floater", [1., 1., 4.9], [1., 0., 0., 0.], flat);
        (means, rotations, scales, labels)
    }

    #[test]
    fn close_pairs_are_those_of_a_full_search() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(11);
        let n = 1500;
        // Crowded enough that a splat often has more than K others within its limit.
        for side in [0.15, 0.5, 2.] {
            let means: Vec<f32> = (0..n * 3).map(|_| rng.random_range(0.0..side)).collect();
            let rotations: Vec<f32> = (0..n * 4).map(|_| rng.random_range(-1.0..1.0)).collect();
            let scales: Vec<f32> = (0..n * 3).map(|_| rng.random_range(-4.0..-2.0f32).exp()).collect();
            let shape: Vec<[f32; 6]> = (0..n).map(|i| covariance(&rotations[i * 4..i * 4 + 4], &scales[i * 3..i * 3 + 3])).collect();
            let norm = |c: [f32; 6]| (c[0] * c[0] + c[3] * c[3] + c[5] * c[5] + 2. * (c[1] * c[1] + c[2] * c[2] + c[4] * c[4])).sqrt();
            let point = |i: usize| [means[i * 3], means[i * 3 + 1], means[i * 3 + 2]];
            let mut want = Vec::new();
            for i in 0..n {
                let mut all: Vec<(f32, usize)> = (0..n).filter(|&j| j != i).map(|j| (distance_squared(point(i), point(j)), j)).collect();
                all.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                for &(_, j) in all[..K].iter().filter(|(_, j)| *j > i) {
                    let (a, b) = (&shape[i], &shape[j]);
                    let m = overlap_distance(point(i), point(j), a, b).sqrt() as f32;
                    let difference = norm(std::array::from_fn(|k| a[k] - b[k])) / norm(std::array::from_fn(|k| a[k] + b[k]));
                    if m < 0.7 && difference < 0.33 { want.push((m, i as u32, j as u32)); }
                }
            }
            assert!(want.len() > 5, "side {side}: {}", want.len());
            assert_eq!(close_pairs(&means, &rotations, &scales, 0.7, 0.33), want, "side {side}");
        }
    }

    #[test]
    fn floaters_form_small_groups_and_attached_structure_does_not() {
        let (means, rotations, scales, labels) = scene();
        let size = group_sizes(&means, &rotations, &scales, 2., 32);
        for label in ["wall", "plain", "detail", "wire", "far"] {
            let smallest = labels.iter().zip(&size).filter(|(l, _)| **l == label).map(|(_, s)| *s).min().unwrap();
            assert!(smallest >= 32, "{label}: {smallest}");
        }
        let largest = labels.iter().zip(&size).filter(|(l, _)| **l == "floater").map(|(_, s)| *s).max().unwrap();
        assert!(largest <= 6, "floater group of {largest}");
        // The detail joins the plain wall only through the far-center test.
        let detail = labels.iter().position(|l| *l == "detail").unwrap();
        assert_eq!(size[detail], 53);
        assert_eq!(group_sizes(&means, &rotations, &scales, 2., 0)[detail], 12);
    }

    #[test]
    fn rotation_decides_whether_stacked_discs_touch() {
        // Two discs 0.05 apart along z: apart when they face z, overlapping when turned
        // a quarter about x, so that the offset lies in their plane.
        let turned = [std::f32::consts::FRAC_1_SQRT_2, std::f32::consts::FRAC_1_SQRT_2, 0., 0.];
        for (q, touch) in [([1., 0., 0., 0.], false), (turned, true)] {
            let a = covariance(&q, &[0.03, 0.03, 0.002]);
            assert_eq!(overlap([0.; 3], [0., 0., 0.05], &a, &a, 2.), touch);
        }
    }

    #[test]
    fn few_or_non_finite_splats_are_their_own_group() {
        let n = 40;
        let mut means: Vec<f32> = (0..n * 3).map(|i| (i / 3) as f32 * 0.01).collect();
        let rotations = [1., 0., 0., 0.].repeat(n);
        let scales = vec![0.05; n * 3];
        assert_eq!(group_sizes(&means[..3 * K], &rotations[..4 * K], &scales[..3 * K], 2., 32), vec![1; K]);
        assert_eq!(group_sizes(&means, &rotations, &scales, 2., 32), vec![n as u32; n]);
        means[4] = f32::NAN;
        let size = group_sizes(&means, &rotations, &scales, 2., 32);
        assert_eq!(size[1], 1);
        assert!(size.iter().enumerate().all(|(i, s)| i == 1 || *s == n as u32 - 1));
    }
}
