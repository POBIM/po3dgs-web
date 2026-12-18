// SPDX-License-Identifier: Apache-2.0
// Modified by POSplats; see NOTICE.
use crate::rendering::{Splats, bounding_box::BoundingBox, gaussian_splats::SplatRenderMode};
use ball_tree::BallTree;
use burn::tensor::Device;
use glam::Vec3;
use rayon::prelude::*;
use tracing::trace_span;
pub fn bounds_from_pos(percentile: f32, means: &[f32]) -> BoundingBox {
    let (mut x_vals, mut y_vals, mut z_vals): (Vec<f32>, Vec<f32>, Vec<f32>) = means
        .chunks_exact(3)
        .map(|chunk| (chunk[0], chunk[1], chunk[2]))
        .collect();
    x_vals.retain(|x| x.is_finite());
    y_vals.retain(|y| y.is_finite());
    z_vals.retain(|z| z.is_finite());

    // If any axis is entirely non-finite, fall back to a unit box rather
    // than panicking on the percentile index.
    if x_vals.is_empty() || y_vals.is_empty() || z_vals.is_empty() {
        return BoundingBox::from_min_max(Vec3::splat(-1.0), Vec3::splat(1.0));
    }

    // Two order statistics per axis; selection gives the sorted values
    // without sorting millions of means at every refine.
    let pick = |vals: &mut [f32]| -> (f32, f32) {
        let n = vals.len();
        let lo = ((1.0 - percentile) / 2.0 * n as f32) as usize;
        let hi = (n - 1).min(((1.0 + percentile) / 2.0 * n as f32) as usize);
        let hi_val = *vals.select_nth_unstable_by(hi, |a, b| a.total_cmp(b)).1;
        let lo_val = *vals[..=hi].select_nth_unstable_by(lo, |a, b| a.total_cmp(b)).1;
        (lo_val, hi_val)
    };

    let (xmin, xmax) = pick(&mut x_vals);
    let (ymin, ymax) = pick(&mut y_vals);
    let (zmin, zmax) = pick(&mut z_vals);
    BoundingBox::from_min_max(Vec3::new(xmin, ymin, zmin), Vec3::new(xmax, ymax, zmax))
}

#[derive(PartialEq, Clone, Copy, Debug)]
struct BallPoint(glam::Vec3A);

impl ball_tree::Point for BallPoint {
    fn distance(&self, other: &Self) -> f64 {
        self.0.distance(other.0) as f64
    }

    fn move_towards(&self, other: &Self, d: f64) -> Self {
        Self(self.0.lerp(other.0, d as f32 / self.0.distance(other.0)))
    }

    fn midpoint(a: &Self, b: &Self) -> Self {
        Self((a.0 + b.0) / 2.0)
    }
}

/// Compute scales using robust trimmed k-NN (`k = 4` median distance * 0.5) based on
/// local point density. Using the median of 4 nearest neighbors prevents coincident twin
/// seeds (`d1 ≈ 0`) from collapsing scales and prevents isolated outliers from bloating them.
fn compute_knn_scales(pos_data: &[f32]) -> Vec<f32> {
    let _ = trace_span!("compute_knn_scales").entered();

    let n_splats = pos_data.len() / 3;

    if n_splats < 3 {
        return vec![0.0; n_splats * 3];
    }

    let bounding_box = trace_span!("Bounds from pose").in_scope(|| bounds_from_pos(0.75, pos_data));
    let median_size = bounding_box.median_size().max(0.01);
    let k = (n_splats - 1).min(4);

    trace_span!("Splats KNN scale init").in_scope(|| {
        let tree_points: Vec<BallPoint> = pos_data
            .as_chunks::<3>()
            .0
            .iter()
            .map(|v| BallPoint(glam::Vec3A::new(v[0], v[1], v[2])))
            .collect();

        let empty = vec![(); tree_points.len()];
        let tree = BallTree::new(tree_points.clone(), empty);

        tree_points
            .par_iter()
            .map_with(tree.query(), |query, p| {
                let mut dists = [0.0f32; 4];
                let mut count = 0usize;
                for (_, d, _) in query.nn(p).skip(1).take(k) {
                    dists[count] = d as f32;
                    count += 1;
                }
                let dist = match count {
                    0 => 1e-3,
                    1 => dists[0] * 0.5,
                    2 => (dists[0] + dists[1]) * 0.25,
                    3 => dists[1] * 0.5,
                    _ => (dists[1] + dists[2]) * 0.25, // robust trimmed median of 4 NN * 0.5
                };
                dist.clamp(1e-3, median_size * 0.1).ln()
            })
            .flat_map(|p| [p, p, p])
            .collect()
    })
}

/// Seeds as discs lying in the surface their neighbours describe: `(rotations wxyz,
/// log scales)`. The thin axis follows the direction the 8 nearest seeds vary least
/// in, and is as thin as they are flat (their thinnest spread over their middle one,
/// between 0.2 and 1), so a wall or floor starts as tiles and foliage stays round.
/// Without neighbours the seeds stay spheres.
fn surfels(positions: &[f32], log_scale: &[f32]) -> (Vec<f32>, Vec<f32>) {
    use glam::{DMat3, DVec3};
    let near = crate::refinement::neighbors::nearest(positions);
    let point = |i: usize| DVec3::new(positions[i * 3] as f64, positions[i * 3 + 1] as f64, positions[i * 3 + 2] as f64);
    let frames: Vec<([f32; 4], f32)> = (0..positions.len() / 3).into_par_iter().map(|i| {
        let Some(around) = near.get(i) else { return ([1., 0., 0., 0.], 0.) };
        let members: Vec<DVec3> = around.iter().map(|&j| point(j as usize)).chain([point(i)]).collect();
        let centre = members.iter().copied().sum::<DVec3>() / members.len() as f64;
        let mut spread = DMat3::ZERO;
        for m in &members {
            let d = *m - centre;
            spread += DMat3::from_cols(d * d.x, d * d.y, d * d.z);
        }
        let (values, vectors) = crate::refinement::merge::eigen(spread);
        let mut order = [0usize, 1, 2];
        order.sort_unstable_by(|&a, &b| values[a].total_cmp(&values[b]));
        let (thin, middle, wide) = (order[0], order[1], order[2]);
        let normal = vectors.col(thin);
        let first = vectors.col(wide);
        let basis = DMat3::from_cols(first, normal.cross(first), normal);
        let q = glam::DQuat::from_mat3(&basis).normalize();
        if !(q.is_finite() && values[middle] > 0.) { return ([1., 0., 0., 0.], 0.); }
        let flat = (values[thin].max(0.) / values[middle]).sqrt().clamp(0.2, 1.);
        ([q.w as f32, q.x as f32, q.y as f32, q.z as f32], flat.ln() as f32)
    }).collect();
    let rotations = frames.iter().flat_map(|(q, _)| *q).collect();
    let scales = frames.iter().enumerate()
        .flat_map(|(i, (_, thin))| [log_scale[i * 3], log_scale[i * 3 + 1], log_scale[i * 3 + 2] + thin]).collect();
    (rotations, scales)
}

/// `discs` starts the seeds as oriented discs (see [`surfels`]); otherwise spheres.
pub fn initialize(data: &crate::dataset::Dataset, device: &Device, discs: bool) -> Splats {
    let n = data.xyz.len() / 3;
    let scale = compute_knn_scales(&data.xyz);
    let (rotation, scale) = if discs { surfels(&data.xyz, &scale) } else { ([1., 0., 0., 0.].repeat(n), scale) };
    let mut sh = vec![0.; n * 48];
    for i in 0..n {
        for c in 0..3 {
            sh[i * 48 + c] = (data.rgb[i * 3 + c] - 0.5) / 0.2820948;
        }
    }
    Splats::from_raw(
        data.xyz.clone(),
        rotation,
        scale,
        sh,
        vec![0.; n],
        SplatRenderMode::Default,
        device,
    )
}

#[cfg(test)]
mod surfel_tests {
    use rand::{RngExt, SeedableRng};

    #[test]
    fn seeds_on_a_plane_become_thin_discs_facing_it_and_a_cloud_stays_round() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(11);
        let normal = glam::Vec3::new(0.3, -0.9, 0.2).normalize();
        let (u, v) = (normal.any_orthonormal_vector(), normal.cross(normal.any_orthonormal_vector()));
        let mut positions = Vec::new();
        for _ in 0..500 {
            let p = u * rng.random_range(-1.0..1.0) + v * rng.random_range(-1.0..1.0) + normal * rng.random_range(-0.002..0.002);
            positions.extend(p.to_array());
        }
        for _ in 0..500 {
            positions.extend([0, 1, 2].map(|_| 50. + rng.random_range(-1.0..1.0f32)));
        }
        let log_scale = vec![0.05f32.ln(); positions.len()];
        let (rotations, scales) = super::surfels(&positions, &log_scale);
        let thin_axis = |i: usize| {
            let q = &rotations[i * 4..i * 4 + 4];
            glam::Quat::from_xyzw(q[1], q[2], q[3], q[0]) * glam::Vec3::Z
        };
        for i in 0..500 {
            assert!(thin_axis(i).dot(normal).abs() > 0.99, "seed {i}");
            assert_eq!(&scales[i * 3..i * 3 + 2], &log_scale[..2]);
            assert!((scales[i * 3 + 2] - (0.05f32 * 0.2).ln()).abs() < 1e-5);
        }
        let round = (500..1000).filter(|&i| scales[i * 3 + 2] > (0.05f32 * 0.4).ln()).count();
        assert!(round > 400, "{round}");
        assert!(rotations.chunks_exact(4).all(|q| (q.iter().map(|v| v * v).sum::<f32>() - 1.).abs() < 1e-4));
        // Too few seeds for neighbours: spheres.
        let (rotations, scales) = super::surfels(&positions[..9], &log_scale[..9]);
        assert_eq!((rotations, scales), ([1., 0., 0., 0.].repeat(3), log_scale[..9].to_vec()));
    }
}

#[cfg(test)]
mod bounds_tests {
    #[test]
    fn selection_matches_sorted_percentiles() {
        use rand::{RngExt, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(3);
        for n in [1usize, 2, 7, 1000, 10_001] {
            let means: Vec<f32> = (0..n * 3).map(|_| rng.random_range(-50.0..50.0)).collect();
            for p in [0.0f32, 0.5, 0.8, 1.0] {
                let b = super::bounds_from_pos(p, &means);
                let axis = |k: usize| {
                    let mut v: Vec<f32> = means.iter().skip(k).step_by(3).copied().collect();
                    v.sort_by(|a, b| a.total_cmp(b));
                    let lo = ((1.0 - p) / 2.0 * n as f32) as usize;
                    let hi = (n - 1).min(((1.0 + p) / 2.0 * n as f32) as usize);
                    (v[lo], v[hi])
                };
                let (x, y, z) = (axis(0), axis(1), axis(2));
                let want = super::BoundingBox::from_min_max(
                    glam::Vec3::new(x.0, y.0, z.0),
                    glam::Vec3::new(x.1, y.1, z.1),
                );
                assert_eq!((b.min(), b.max()), (want.min(), want.max()), "n {n} p {p}");
            }
        }
    }
}
