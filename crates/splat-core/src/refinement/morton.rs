//! 3D Morton (Z-order) spatial reordering for Gaussian splats.
//!
//! After refinement splits append new children to the end of the parameter
//! buffers, spatially adjacent splats become scattered across memory. Sorting
//! by 30-bit 3D Morton code (10 bits per axis) restores GPU L1/L2 cache
//! locality across projection, rasterization, and selective Adam updates.
use rayon::prelude::*;

#[inline]
fn expand_bits_10(v: u32) -> u32 {
    let mut x = v & 0x0000_03ff;
    x = (x | (x << 16)) & 0x0300_00ff;
    x = (x | (x << 8)) & 0x0300_f00f;
    x = (x | (x << 4)) & 0x030c_30c3;
    x = (x | (x << 2)) & 0x0924_9249;
    x
}

#[inline]
fn morton3d(x: u32, y: u32, z: u32) -> u32 {
    expand_bits_10(x) | (expand_bits_10(y) << 1) | (expand_bits_10(z) << 2)
}

/// Returns a permutation `perm` of `0..n` sorting splats by 30-bit 3D Morton
/// code over the finite bounding box of `means` (`[n * 3]`). Non-finite means
/// sort to the end.
pub(crate) fn morton_order(means: &[f32]) -> Vec<i32> {
    let n = means.len() / 3;
    if n <= 1 {
        return (0..n as i32).collect();
    }
    let (mut min_x, mut min_y, mut min_z) = (f32::INFINITY, f32::INFINITY, f32::INFINITY);
    let (mut max_x, mut max_y, mut max_z) = (f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for p in means.chunks_exact(3) {
        if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
            min_x = min_x.min(p[0]);
            min_y = min_y.min(p[1]);
            min_z = min_z.min(p[2]);
            max_x = max_x.max(p[0]);
            max_y = max_y.max(p[1]);
            max_z = max_z.max(p[2]);
        }
    }
    if !(min_x.is_finite() && max_x.is_finite()) {
        return (0..n as i32).collect();
    }
    let inv_x = 1023.0 / (max_x - min_x).max(1e-6);
    let inv_y = 1023.0 / (max_y - min_y).max(1e-6);
    let inv_z = 1023.0 / (max_z - min_z).max(1e-6);

    let mut pairs: Vec<(u32, i32)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let b = i * 3;
            let (x, y, z) = (means[b], means[b + 1], means[b + 2]);
            let code = if x.is_finite() && y.is_finite() && z.is_finite() {
                let qx = ((x - min_x) * inv_x).clamp(0.0, 1023.0) as u32;
                let qy = ((y - min_y) * inv_y).clamp(0.0, 1023.0) as u32;
                let qz = ((z - min_z) * inv_z).clamp(0.0, 1023.0) as u32;
                morton3d(qx, qy, qz)
            } else {
                u32::MAX
            };
            (code, i as i32)
        })
        .collect();
    pairs.par_sort_unstable_by_key(|&(code, idx)| (code, idx));
    pairs.into_iter().map(|(_, idx)| idx).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn morton_order_is_bijective_and_clusters_nearby_points() {
        let means = [
            10.0f32, 10.0, 10.0, // 0: far corner
            0.0, 0.0, 0.0, // 1: origin
            10.01, 10.01, 10.01, // 2: next to 0
            0.01, 0.01, 0.01, // 3: next to 1
            f32::NAN, 0.0, 0.0, // 4: non-finite -> last
        ];
        let perm = morton_order(&means);
        assert_eq!(perm.len(), 5);
        assert_eq!(perm[4], 4, "non-finite point sorts last");
        // Origin cluster (1, 3) comes before far corner cluster (0, 2).
        assert_eq!(&perm[0..2], &[1, 3]);
        assert_eq!(&perm[2..4], &[0, 2]);
        let mut sorted = perm.clone();
        sorted.sort();
        assert_eq!(sorted, vec![0, 1, 2, 3, 4]);
    }
}
