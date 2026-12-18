//! Surface relax (off unless `--surface-relax` is set): where a splat's neighbourhood
//! is clearly a plane, the splat is pulled toward that plane, turned so its thin axis
//! follows the plane's normal and, once it lies flat, kept thin.
//!
//! Seeds start on the surface, but training lets splats drift off it and stand on
//! edge: on a floor only a quarter end up lying flat. From the training cameras that
//! costs nothing; from a new, lower viewpoint the floor looks like scattered straw.
//! The neighbourhood is each splat's 8 nearest centers and theirs (about 70 points):
//! the 8 alone sit inside the thickness of a drifted layer and do not show its plane.
use glam::{DMat3, DQuat, DVec3};
use rayon::prelude::*;

/// A neighbourhood is a plane when its thinnest spread is under this share of its middle one.
const PLANAR: f64 = 0.3;
/// A splat within this angle of the normal counts as lying flat and is kept at most
/// `FLAT` times as thick as its middle axis.
const LYING: f64 = 20.;
const FLAT: f32 = 0.3;

pub(crate) struct Relaxed {
    pub means: Vec<f32>,
    /// wxyz, normalized where changed.
    pub rotations: Vec<f32>,
    pub log_scales: Vec<f32>,
    /// Splats in a planar neighbourhood, and their mean tilt (degrees) and mean
    /// distance from the plane (in units of their middle scale) before the change.
    pub planar: usize,
    pub tilt: f64,
    pub offset: f64,
}

/// `strength` in (0, 1]: the share of the distance and of the tilt removed.
pub(crate) fn relax(means: &[f32], rotations: &[f32], log_scales: &[f32], strength: f32) -> Relaxed {
    let n = means.len() / 3;
    let mut out = Relaxed { means: means.to_vec(), rotations: rotations.to_vec(), log_scales: log_scales.to_vec(),
        planar: 0, tilt: 0., offset: 0. };
    let near = super::neighbors::nearest(means);
    if near.is_empty() { return out; }
    let point = |i: usize| DVec3::new(means[i * 3] as f64, means[i * 3 + 1] as f64, means[i * 3 + 2] as f64);
    let strength = strength.clamp(0., 1.) as f64;
    let changes: Vec<Option<([f32; 3], [f32; 4], [f32; 3], f64, f64)>> = (0..n).into_par_iter().map(|i| {
        let (mut centre, mut count) = (point(i), 1.);
        for &j in &near[i] {
            centre += point(j as usize);
            for &k in &near[j as usize] { centre += point(k as usize); }
            count += 1. + super::neighbors::K as f64;
        }
        centre /= count;
        let mut spread = DMat3::ZERO;
        let mut add = |p: DVec3| { let d = p - centre; spread += DMat3::from_cols(d * d.x, d * d.y, d * d.z); };
        add(point(i));
        for &j in &near[i] {
            add(point(j as usize));
            for &k in &near[j as usize] { add(point(k as usize)); }
        }
        let (values, vectors) = super::merge::eigen(spread);
        let mut order = [0usize, 1, 2];
        order.sort_unstable_by(|&a, &b| values[a].total_cmp(&values[b]));
        let (thin, middle) = (values[order[0]].max(0.), values[order[1]]);
        if !(middle > 0. && (thin / middle).sqrt() < PLANAR) { return None; }
        let mut normal = vectors.col(order[0]);
        let scale = &log_scales[i * 3..i * 3 + 3];
        let mut axes = [0usize, 1, 2];
        axes.sort_unstable_by(|&a, &b| scale[a].total_cmp(&scale[b]));
        let q = &rotations[i * 4..i * 4 + 4];
        let q = DQuat::from_xyzw(q[1] as f64, q[2] as f64, q[3] as f64, q[0] as f64);
        if !(q.length_squared() > 0. && q.is_finite()) { return None; }
        let q = q.normalize();
        let thin_axis = q * DVec3::AXES[axes[0]];
        if thin_axis.dot(normal) < 0. { normal = -normal; }
        let tilt = thin_axis.dot(normal).clamp(-1., 1.).acos();
        let turn = DQuat::IDENTITY.slerp(DQuat::from_rotation_arc(thin_axis, normal), strength);
        let turned = (turn * q).normalize();
        let distance = (point(i) - centre).dot(normal);
        let moved = point(i) - normal * distance * strength;
        let mut new_scale = [scale[0], scale[1], scale[2]];
        if (tilt * (1. - strength)).to_degrees() < LYING {
            new_scale[axes[0]] = scale[axes[0]].min(scale[axes[1]] + FLAT.ln());
        }
        Some((moved.to_array().map(|v| v as f32), [turned.w, turned.x, turned.y, turned.z].map(|v| v as f32), new_scale,
            tilt.to_degrees(), distance.abs() / (scale[axes[1]] as f64).exp().max(1e-12)))
    }).collect();
    for (i, change) in changes.iter().enumerate() {
        let Some((mean, rotation, scale, tilt, offset)) = change else { continue };
        if !(mean.iter().chain(rotation).chain(scale).all(|v| v.is_finite())) { continue; }
        out.means[i * 3..i * 3 + 3].copy_from_slice(mean);
        out.rotations[i * 4..i * 4 + 4].copy_from_slice(rotation);
        out.log_scales[i * 3..i * 3 + 3].copy_from_slice(scale);
        out.planar += 1;
        out.tilt += tilt;
        out.offset += offset;
    }
    out.tilt /= out.planar.max(1) as f64;
    out.offset /= out.planar.max(1) as f64;
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngExt, SeedableRng};

    #[test]
    fn a_noisy_plane_is_flattened_and_a_cloud_is_left_alone() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(9);
        let normal = glam::Vec3::new(0.2, -0.9, 0.4).normalize();
        let u = normal.any_orthonormal_vector();
        let v = normal.cross(u);
        let (mut means, mut rotations, mut scales) = (vec![], vec![], vec![]);
        // A layer 0.02 thick over a 2 x 2 patch, splats turned every way; then a cloud.
        for i in 0..6000 {
            let p = if i < 4000 {
                u * rng.random_range(-1.0..1.0) + v * rng.random_range(-1.0..1.0) + normal * rng.random_range(-0.01..0.01)
            } else {
                glam::Vec3::splat(30.) + glam::Vec3::from([0, 1, 2].map(|_| rng.random_range(-1.0..1.0f32)))
            };
            means.extend(p.to_array());
            let q = glam::Quat::from_euler(glam::EulerRot::XYZ, rng.random_range(0.0..6.28), rng.random_range(0.0..6.28), rng.random_range(0.0..6.28));
            rotations.extend([q.w, q.x, q.y, q.z].map(|c| c * 3.));
            scales.extend([0.03f32.ln(), 0.02f32.ln(), 0.015f32.ln()]);
        }
        let distance = |m: &[f32], i: usize| glam::Vec3::from_slice(&m[i * 3..i * 3 + 3]).dot(normal).abs();
        let tilt = |r: &[f32], i: usize| {
            let q = glam::Quat::from_xyzw(r[i * 4 + 1], r[i * 4 + 2], r[i * 4 + 3], r[i * 4]).normalize();
            (q * glam::Vec3::Z).dot(normal).abs().min(1.).acos().to_degrees()
        };
        let mean = |f: &dyn Fn(usize) -> f32| (0..4000).map(f).sum::<f32>() / 4000.;
        let before = (mean(&|i| distance(&means, i)), mean(&|i| tilt(&rotations, i)));
        let half = relax(&means, &rotations, &scales, 0.5);
        let full = relax(&means, &rotations, &scales, 1.);
        assert!(full.planar > 3600 && half.planar == full.planar, "{}", full.planar);
        assert!(before.1 > 50. && (full.tilt - before.1 as f64).abs() < 3.);
        // Half strength removes about half of the offset and of the tilt; full, nearly all.
        let ratio = mean(&|i| distance(&half.means, i)) / before.0;
        assert!(ratio > 0.4 && ratio < 0.75, "{ratio}");
        assert!(mean(&|i| distance(&full.means, i)) < before.0 * 0.4);
        let half_tilt = mean(&|i| tilt(&half.rotations, i));
        assert!(half_tilt > before.1 * 0.4 && half_tilt < before.1 * 0.65, "{half_tilt}");
        assert!(mean(&|i| tilt(&full.rotations, i)) < 12.);
        // Lying flat, the thin axis is at most 0.3 of the middle one; other axes keep their size.
        let flat = (0..4000).filter(|&i| (full.log_scales[i * 3 + 2] - (0.02f32 * 0.3).ln()).abs() < 1e-5).count();
        assert!(flat > 3600, "{flat}");
        assert_eq!(&full.log_scales[..2], &scales[..2]);
        assert_eq!(half.log_scales.iter().zip(&scales).filter(|(a, b)| a > b).count(), 0);
        // The cloud has no plane: untouched, bit for bit.
        let unchanged = (4000..6000).filter(|&i| full.means[i * 3..i * 3 + 3] == means[i * 3..i * 3 + 3]
            && full.rotations[i * 4..i * 4 + 4] == rotations[i * 4..i * 4 + 4]).count();
        assert!(unchanged > 1900, "{unchanged}");
        assert_eq!(relax(&means[..9], &rotations[..12], &scales[..9], 1.).planar, 0);
    }
}
