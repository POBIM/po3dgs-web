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

struct Tree<'a> {
    points: &'a [[f32; 3]],
    order: Vec<u32>,
    nodes: Vec<Node>,
}

impl<'a> Tree<'a> {
    fn new(points: &'a [[f32; 3]], radius: &[f32]) -> Self {
        let node = |lo: usize, hi: usize| Node { lo: lo as u32, hi: hi as u32, left: 0, axis: 0, split: 0.,
            min: [f32::INFINITY; 3], max: [f32::NEG_INFINITY; 3], radius: 0. };
        let mut tree = Self { points, order: (0..points.len() as u32).collect(), nodes: vec![node(0, points.len())] };
        let mut work = vec![0usize];
        while let Some(index) = work.pop() {
            let (lo, hi) = (tree.nodes[index].lo as usize, tree.nodes[index].hi as usize);
            let (mut min, mut max, mut reach) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3], 0f32);
            for &i in &tree.order[lo..hi] {
                for a in 0..3 {
                    min[a] = min[a].min(points[i as usize][a]);
                    max[a] = max[a].max(points[i as usize][a]);
                }
                reach = reach.max(radius[i as usize]);
            }
            tree.nodes[index].min = min;
            tree.nodes[index].max = max;
            tree.nodes[index].radius = reach;
            if hi - lo <= LEAF { continue; }
            let axis = (0..3).max_by(|&a, &b| (max[a] - min[a]).total_cmp(&(max[b] - min[b]))).unwrap();
            let mid = (hi - lo) / 2;
            tree.order[lo..hi].select_nth_unstable_by(mid, |&a, &b|
                points[a as usize][axis].total_cmp(&points[b as usize][axis]));
            let left = tree.nodes.len();
            tree.nodes[index].left = left as u32;
            tree.nodes[index].axis = axis as u8;
            tree.nodes[index].split = points[tree.order[lo + mid] as usize][axis];
            tree.nodes.push(node(lo, lo + mid));
            tree.nodes.push(node(lo + mid, hi));
            work.extend([left, left + 1]);
        }
        tree
    }

    /// The K nearest other points of `query`, nearest first, as (squared distance, index).
    fn nearest(&self, query: u32) -> [(f32, u32); K] {
        let p = self.points[query as usize];
        let mut best = [(f32::INFINITY, u32::MAX); K];
        let mut stack = [0u32; 64];
        let mut depth = 1;
        while depth > 0 {
            depth -= 1;
            let node = &self.nodes[stack[depth] as usize];
            if node.left == 0 {
                for &i in &self.order[node.lo as usize..node.hi as usize] {
                    if i == query { continue; }
                    let d = distance_squared(p, self.points[i as usize]);
                    if d < best[K - 1].0 {
                        let mut slot = K - 1;
                        while slot > 0 && best[slot - 1].0 > d {
                            best[slot] = best[slot - 1];
                            slot -= 1;
                        }
                        best[slot] = (d, i);
                    }
                }
                continue;
            }
            let offset = p[node.axis as usize] - node.split;
            let (near, far) = if offset < 0. { (node.left, node.left + 1) } else { (node.left + 1, node.left) };
            // The far side is pushed first so the near side is searched first.
            if offset * offset < best[K - 1].0 {
                stack[depth] = far;
                depth += 1;
            }
            stack[depth] = near;
            depth += 1;
        }
        best
    }

    /// The first splat whose reach radius contains the center of `query` and that `accept`s.
    fn covering(&self, query: u32, radius: &[f32], mut accept: impl FnMut(u32) -> bool) -> Option<u32> {
        let p = self.points[query as usize];
        let mut stack = vec![0u32];
        while let Some(index) = stack.pop() {
            let node = &self.nodes[index as usize];
            let outside: f32 = (0..3).map(|a| (node.min[a] - p[a]).max(p[a] - node.max[a]).max(0.).powi(2)).sum();
            if outside >= node.radius * node.radius { continue; }
            if node.left != 0 {
                stack.extend([node.left, node.left + 1]);
                continue;
            }
            for &i in &self.order[node.lo as usize..node.hi as usize] {
                if i != query && distance_squared(p, self.points[i as usize]) < radius[i as usize].powi(2) && accept(i) {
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
    (0..points.len() as u32).into_par_iter().map(|i| tree.nearest(i).map(|(_, j)| j)).collect()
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

/// Analysis only: each splat's K nearest centers as (index, distance in combined
/// standard deviations, shape difference `‖Σa − Σb‖ / ‖Σa + Σb‖`). All inputs finite.
pub(crate) fn neighbor_overlaps(means: &[f32], rotations: &[f32], scales: &[f32]) -> Vec<[(u32, f32, f32); K]> {
    let points: &[[f32; 3]] = means.as_chunks::<3>().0;
    let n = points.len();
    if n <= K { return Vec::new(); }
    let shape: Vec<[f32; 6]> = (0..n).into_par_iter()
        .map(|i| covariance(&rotations[i * 4..i * 4 + 4], &scales[i * 3..i * 3 + 3])).collect();
    let tree = Tree::new(points, &vec![0.; n]);
    // Off-diagonal terms count twice in the Frobenius norm.
    let norm = |c: [f32; 6]| (c[0] * c[0] + c[3] * c[3] + c[5] * c[5] + 2. * (c[1] * c[1] + c[2] * c[2] + c[4] * c[4])).sqrt();
    (0..n as u32).into_par_iter().map(|i| tree.nearest(i).map(|(_, j)| {
        let (a, b) = (&shape[i as usize], &shape[j as usize]);
        let m = overlap_distance(points[i as usize], points[j as usize], a, b).sqrt() as f32;
        let difference = norm(std::array::from_fn(|k| a[k] - b[k])) / norm(std::array::from_fn(|k| a[k] + b[k])).max(1e-30);
        (j, m, difference)
    })).collect()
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
    let links: Vec<[u32; K]> = (0..points.len() as u32).into_par_iter().map(|i| {
        tree.nearest(i).map(|(_, j)| if j != u32::MAX
            && overlap(points[i as usize], points[j as usize], &shape[i as usize], &shape[j as usize], reach) { j } else { i })
    }).collect();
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
        .filter_map(|i| tree.covering(i, &radius, |j| first[j as usize] >= small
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
        for i in (0..points.len()).step_by(7) {
            let mut all: Vec<(f32, usize)> = (0..points.len()).filter(|&j| j != i)
                .map(|j| (distance_squared(points[i], points[j]), j)).collect();
            all.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let got = tree.nearest(i as u32);
            assert_eq!(got.map(|(d, _)| d).to_vec(), all[..K].iter().map(|(d, _)| *d).collect::<Vec<_>>(), "point {i}");
            assert!(got.iter().all(|(_, j)| *j != i as u32));
            let mut found = Vec::new();
            tree.covering(i as u32, &radius, |j| { found.push(j as usize); false });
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
