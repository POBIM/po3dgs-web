// SPDX-License-Identifier: Apache-2.0
// Modified by POSplats / po3dgs-web; see NOTICE.
use crate::rendering::{Splats, bounding_box::BoundingBox, gaussian_splats::SplatRenderMode};
use ball_tree::BallTree;
use burn::tensor::Device;
use glam::Vec3;
use tracing::trace_span;

pub fn bounds_from_pos(percentile: f32, means: &[f32]) -> BoundingBox {
    let (mut x_vals, mut y_vals, mut z_vals): (Vec<f32>, Vec<f32>, Vec<f32>) = means
        .chunks_exact(3)
        .map(|chunk| (chunk[0], chunk[1], chunk[2]))
        .collect();
    x_vals.retain(|x| x.is_finite());
    y_vals.retain(|y| y.is_finite());
    z_vals.retain(|z| z.is_finite());

    if x_vals.is_empty() || y_vals.is_empty() || z_vals.is_empty() {
        return BoundingBox::from_min_max(Vec3::splat(-1.0), Vec3::splat(1.0));
    }

    let pick = |vals: &mut [f32]| -> (f32, f32) {
        let n = vals.len();
        let lo = ((1.0 - percentile) / 2.0 * n as f32) as usize;
        let hi = (n - 1).min(((1.0 + percentile) / 2.0 * n as f32) as usize);
        let hi_val = *vals.select_nth_unstable_by(hi, |a, b| a.total_cmp(b)).1;
        let lo_val = *vals[..=hi]
            .select_nth_unstable_by(lo, |a, b| a.total_cmp(b))
            .1;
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

/// Compute log-scales using robust trimmed k-NN (`k = 4` median distance * 0.5).
pub fn compute_knn_scales(pos_data: &[f32]) -> Vec<f32> {
    let _ = trace_span!("compute_knn_scales").entered();
    let n_splats = pos_data.len() / 3;

    if n_splats < 3 {
        return vec![0.05f32.ln(); n_splats * 3];
    }

    let bounding_box = bounds_from_pos(0.75, pos_data);
    let median_size = bounding_box.median_size().max(0.01);
    let k = (n_splats - 1).min(4);

    let tree_points: Vec<BallPoint> = pos_data
        .chunks_exact(3)
        .map(|v| BallPoint(glam::Vec3A::new(v[0], v[1], v[2])))
        .collect();

    let empty = vec![(); tree_points.len()];
    let tree = BallTree::new(tree_points.clone(), empty);
    let mut query = tree.query();

    tree_points
        .iter()
        .flat_map(|p| {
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
                _ => (dists[1] + dists[2]) * 0.25,
            };
            let s = dist.clamp(1e-3, median_size * 0.1).ln();
            [s, s, s]
        })
        .collect()
}

/// Initialize spherical Gaussians from point-cloud positions (`[x,y,z,...]`) and RGB (`0..1`).
pub fn initialize_from_points(
    xyz: &[f32],
    rgb: &[f32],
    sh_degree: u32,
    device: &Device,
) -> Splats {
    let n = xyz.len() / 3;
    let coeffs = crate::rendering::sh::sh_coeffs_for_degree(sh_degree) as usize;
    let scale = compute_knn_scales(xyz);
    let rotation = [1.0f32, 0.0, 0.0, 0.0].repeat(n);
    let mut sh = vec![0.0f32; n * coeffs * 3];
    for i in 0..n {
        for c in 0..3 {
            sh[i * coeffs * 3 + c] = (rgb[i * 3 + c] - 0.5) / 0.2820948;
        }
    }
    Splats::from_raw(
        xyz.to_vec(),
        rotation,
        scale,
        sh,
        vec![0.0f32; n],
        SplatRenderMode::Default,
        device,
    )
}
