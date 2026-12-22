//! Merge by distance (prototype): two splats lying almost on top of each other with the
//! same shape and colour are replaced by the one Gaussian with their combined moments.
//! Splitting leaves such pairs behind; they cost memory and render time for nothing.
use super::neighbors::{Alike, PairSearch, Row};
use crate::gpu::later::Later;
use glam::{DMat3, DVec3};

/// Which splats are merged; colours are the largest RGB difference.
pub(crate) const SHAPE_LIMIT: f32 = 0.33;
const COLOUR_LIMIT: f32 = 0.1;

/// Those of `pairs` that are [`Alike`] and of like base colour, as `(distance, a, b)`, nearest first.
pub(crate) fn candidates(pairs: &[(u32, u32)], rows: &[Row], sh: &[f32], alike: Alike) -> Vec<(f32, u32, u32)> {
    let coefficients = sh.len() / rows.len().max(1);
    let mut pairs: Vec<(f32, u32, u32)> = pairs.iter().filter(|&&(i, j)| (0..3)
        .map(|c| (sh[i as usize * coefficients + c] - sh[j as usize * coefficients + c]).abs() * 0.2820948)
        .fold(0f32, f32::max) < COLOUR_LIMIT)
        .filter_map(|&(i, j)| Some((alike.pair(&rows[i as usize], &rows[j as usize])?, i, j))).collect();
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    pairs
}

/// The search for merge candidates, on a copy of the splats from some steps before the merge. A
/// refinement checks what it found against the splats of that moment.
pub(crate) enum MergeSearch {
    /// The copy is on its way from the GPU.
    Reading(Later<Vec<f32>>, Alike),
    Searching(PairSearch),
}

impl MergeSearch {
    /// Splats move and change shape until they are merged: what is a little too far apart now counts.
    pub async fn start(splats: &crate::rendering::Splats, farthest: f32) -> Self {
        let transforms = splats.transforms.val();
        let read = Later::start(async move {
            transforms.into_data_async().await.expect("merge candidates").try_into_vec::<f32>().expect("f32 splats")
        });
        Self::Reading(read.await, Alike { farthest: farthest * 1.25, shape: SHAPE_LIMIT * 1.25 })
    }

    /// Does `1/parts` of what is left, or looks whether the copy has arrived.
    pub async fn advance(self, parts: u32) -> Self {
        match self {
            Self::Reading(read, alike) => match read.poll().await {
                Later::Ready(rows) => Self::Searching(PairSearch::new(rows, alike)),
                coming => Self::Reading(coming, alike),
            },
            Self::Searching(mut search) => {
                search.advance(parts);
                Self::Searching(search)
            }
        }
    }

    /// The pairs found among how many splats.
    pub async fn finish(self) -> (Vec<(u32, u32)>, usize) {
        let search = match self {
            Self::Reading(read, alike) => PairSearch::new(read.get().await, alike),
            Self::Searching(search) => search,
        };
        let n = search.splats();
        (search.finish(), n)
    }
}

/// Nearest-first matching: every splat joins at most one pair.
pub(crate) fn matching(pairs: &[(f32, u32, u32)], n: usize) -> Vec<(u32, u32)> {
    let mut used = vec![false; n];
    pairs.iter().filter_map(|p| {
        let free = !used[p.1 as usize] && !used[p.2 as usize];
        if free { used[p.1 as usize] = true; used[p.2 as usize] = true; }
        free.then_some((p.1, p.2))
    }).collect()
}

/// Eigenvalues and eigenvectors (columns, right-handed) of a symmetric matrix, by Jacobi rotations.
pub(crate) fn eigen(mut a: DMat3) -> (DVec3, DMat3) {
    let mut v = DMat3::IDENTITY;
    for _ in 0..24 {
        let off = a.x_axis.y.abs() + a.x_axis.z.abs() + a.y_axis.z.abs();
        if off < 1e-300 || off < 1e-15 * (a.x_axis.x.abs() + a.y_axis.y.abs() + a.z_axis.z.abs()) { break; }
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            let apq = a.col(q)[p];
            if apq == 0. { continue; }
            let theta = (a.col(q)[q] - a.col(p)[p]) / (2. * apq);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.).sqrt());
            let t = if theta == 0. { 1. } else { t };
            let c = 1. / (t * t + 1.).sqrt();
            let mut rotation = DMat3::IDENTITY;
            rotation.col_mut(p)[p] = c;
            rotation.col_mut(q)[q] = c;
            rotation.col_mut(q)[p] = t * c;
            rotation.col_mut(p)[q] = -t * c;
            a = rotation.transpose() * a * rotation;
            v *= rotation;
        }
    }
    if v.determinant() < 0. { v.z_axis = -v.z_axis; }
    (DVec3::new(a.x_axis.x, a.y_axis.y, a.z_axis.z), v)
}

fn covariance(q: &[f32], log_scale: &[f32]) -> DMat3 {
    let q = glam::DQuat::from_xyzw(q[1] as f64, q[2] as f64, q[3] as f64, q[0] as f64);
    let r = DMat3::from_quat(if q.length_squared() > 0. { q.normalize() } else { glam::DQuat::IDENTITY });
    let s = DVec3::new(log_scale[0] as f64, log_scale[1] as f64, log_scale[2] as f64).exp();
    r * DMat3::from_diagonal(s * s) * r.transpose()
}

/// One splat standing for two.
pub(crate) struct Fused {
    pub mean: [f32; 3],
    /// wxyz, normalized.
    pub rotation: [f32; 4],
    pub log_scale: [f32; 3],
    pub raw_opacity: f32,
    /// What each of the two contributes to anything averaged (colour).
    pub weights: [f32; 2],
}

/// The Gaussian with the combined moments of two. Weights are opacity times volume; the
/// merged opacity keeps that mass but never exceeds what the two composited over each
/// other would cover.
pub(crate) fn fuse(mean: [&[f32]; 2], rotation: [&[f32]; 2], log_scale: [&[f32]; 2], raw_opacity: [f32; 2]) -> Fused {
    let alpha = raw_opacity.map(|o| 1. / (1. + (-o as f64).exp()));
    let volume = log_scale.map(|s| s.iter().map(|v| *v as f64).sum::<f64>().exp());
    let mass = [alpha[0] * volume[0], alpha[1] * volume[1]];
    let total = mass[0] + mass[1];
    let w = if total > 0. && total.is_finite() { [mass[0] / total, mass[1] / total] } else { [0.5, 0.5] };
    let centre = mean.map(|m| DVec3::new(m[0] as f64, m[1] as f64, m[2] as f64));
    let middle = centre[0] * w[0] + centre[1] * w[1];
    let mut sum = DMat3::ZERO;
    for k in 0..2 {
        let d = centre[k] - middle;
        sum += (covariance(rotation[k], log_scale[k]) + DMat3::from_cols(d * d.x, d * d.y, d * d.z)) * w[k];
    }
    let (variance, axes) = eigen(sum);
    let scale = variance.max(DVec3::splat(1e-30)).powf(0.5);
    let q = glam::DQuat::from_mat3(&axes).normalize();
    let covered = 1. - (1. - alpha[0]) * (1. - alpha[1]);
    let merged = scale.x * scale.y * scale.z;
    let opacity = if total.is_finite() && merged > 0. { (total / merged).min(covered) } else { covered }.clamp(1e-6, 1. - 1e-6);
    Fused {
        mean: middle.to_array().map(|v| v as f32),
        rotation: [q.w, q.x, q.y, q.z].map(|v| v as f32),
        log_scale: scale.to_array().map(|v| v.ln() as f32),
        raw_opacity: (opacity / (1. - opacity)).ln() as f32,
        weights: w.map(|v| v as f32),
    }
}

pub(crate) struct Merged {
    pub means: Vec<f32>,
    /// wxyz.
    pub rotations: Vec<f32>,
    pub log_scales: Vec<f32>,
    pub sh: Vec<f32>,
    pub raw_opacities: Vec<f32>,
}

/// Replaces each pair by one splat (in the first one's place) and drops the second.
pub(crate) fn merge(means: &[f32], rotations: &[f32], log_scales: &[f32], sh: &[f32], raw_opacities: &[f32],
    pairs: &[(u32, u32)]) -> Merged {
    let n = raw_opacities.len();
    let coefficients = sh.len() / n.max(1);
    let mut out = Merged { means: means.to_vec(), rotations: rotations.to_vec(), log_scales: log_scales.to_vec(),
        sh: sh.to_vec(), raw_opacities: raw_opacities.to_vec() };
    let mut dropped = vec![false; n];
    for &(a, b) in pairs {
        let (a, b) = (a as usize, b as usize);
        let fused = fuse([&means[a * 3..a * 3 + 3], &means[b * 3..b * 3 + 3]],
            [&rotations[a * 4..a * 4 + 4], &rotations[b * 4..b * 4 + 4]],
            [&log_scales[a * 3..a * 3 + 3], &log_scales[b * 3..b * 3 + 3]], [raw_opacities[a], raw_opacities[b]]);
        out.means[a * 3..a * 3 + 3].copy_from_slice(&fused.mean);
        out.rotations[a * 4..a * 4 + 4].copy_from_slice(&fused.rotation);
        out.log_scales[a * 3..a * 3 + 3].copy_from_slice(&fused.log_scale);
        out.raw_opacities[a] = fused.raw_opacity;
        for c in 0..coefficients {
            out.sh[a * coefficients + c] = sh[a * coefficients + c] * fused.weights[0] + sh[b * coefficients + c] * fused.weights[1];
        }
        dropped[b] = true;
    }
    let keep = |data: &mut Vec<f32>, width: usize| {
        let mut at = 0;
        for i in 0..n {
            if dropped[i] { continue; }
            data.copy_within(i * width..(i + 1) * width, at * width);
            at += 1;
        }
        data.truncate(at * width);
    };
    keep(&mut out.means, 3);
    keep(&mut out.rotations, 4);
    keep(&mut out.log_scales, 3);
    keep(&mut out.sh, coefficients);
    keep(&mut out.raw_opacities, 1);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eigen_rebuilds_the_matrix_with_a_right_handed_basis() {
        let q = glam::DQuat::from_euler(glam::EulerRot::XYZ, 0.4, -1.1, 2.3);
        let r = DMat3::from_quat(q);
        for s in [DVec3::new(3., 0.02, 0.5), DVec3::new(1., 1., 1e-4), DVec3::splat(0.3)] {
            let m = r * DMat3::from_diagonal(s * s) * r.transpose();
            let (values, vectors) = eigen(m);
            let back = vectors * DMat3::from_diagonal(values) * vectors.transpose();
            assert!((back - m).to_cols_array().iter().all(|d| d.abs() < 1e-12), "{s:?}");
            assert!((vectors.determinant() - 1.).abs() < 1e-12);
            assert!((vectors.transpose() * vectors - DMat3::IDENTITY).to_cols_array().iter().all(|d| d.abs() < 1e-12));
        }
    }

    /// Ten filler splats far apart plus the splats under test, so every one has neighbours.
    fn scene(extra: &[([f32; 3], [f32; 3], f32, f32)]) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let (mut means, mut rotations, mut scales, mut sh, mut opacity) = (vec![], vec![], vec![], vec![], vec![]);
        let mut add = |p: [f32; 3], s: [f32; 3], dc: f32, a: f32| {
            means.extend(p); rotations.extend([1., 0., 0., 0.]); scales.extend(s.map(f32::ln));
            sh.extend((0..48).map(|c| if c < 3 { dc } else { dc * 0.1 * c as f32 }));
            opacity.push((a / (1. - a)).ln());
        };
        for i in 0..10 { add([10. * i as f32, 50., 0.], [0.1; 3], 0., 0.5); }
        for &(p, s, dc, a) in extra { add(p, s, dc, a); }
        (means, rotations, scales, sh, opacity)
    }

    fn run(scene: &(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)) -> (Merged, usize) {
        let (means, rotations, log_scales, sh, opacity) = scene;
        let rows: Vec<f32> = (0..opacity.len()).flat_map(|i| means[i * 3..i * 3 + 3].iter().chain(&rotations[i * 4..i * 4 + 4])
            .chain(&log_scales[i * 3..i * 3 + 3]).copied()).collect();
        let alike = Alike { farthest: 0.5, shape: SHAPE_LIMIT };
        let near = PairSearch::new(rows.clone(), alike).finish();
        let pairs = matching(&candidates(&near, rows.as_chunks().0, sh, alike), opacity.len());
        (merge(means, rotations, log_scales, sh, opacity, &pairs), pairs.len())
    }

    #[test]
    fn coincident_twins_become_one_splat_that_covers_the_same() {
        let disc = [0.3, 0.2, 0.01];
        let input = scene(&[([1., 2., 3.], disc, 0.7, 0.4), ([1., 2., 3.], disc, 0.7, 0.4)]);
        let (out, pairs) = run(&input);
        assert_eq!((pairs, out.raw_opacities.len()), (1, 11));
        assert_eq!(&out.means[30..33], &[1., 2., 3.]);
        let mut scale: Vec<f32> = out.log_scales[30..33].iter().map(|s| s.exp()).collect();
        scale.sort_unstable_by(f32::total_cmp);
        assert!(scale.iter().zip([0.01, 0.2, 0.3]).all(|(a, b)| (a - b).abs() < 1e-6), "{scale:?}");
        let alpha = 1. / (1. + (-out.raw_opacities[10]).exp());
        assert!((alpha - 0.64).abs() < 1e-6);
        assert_eq!(&out.sh[10 * 48..11 * 48], &input.3[10 * 48..11 * 48]);
        // The fillers are untouched and in place.
        assert_eq!(&out.means[..30], &input.0[..30]);
    }

    #[test]
    fn neighbours_side_by_side_merge_at_their_centre_of_mass_and_widen() {
        let (out, pairs) = run(&scene(&[([0., 0., 0.], [0.2; 3], 0.5, 0.3), ([0.1, 0., 0.], [0.2; 3], 0.5, 0.3)]));
        assert_eq!(pairs, 1);
        assert!((out.means[30] - 0.05).abs() < 1e-6);
        let mut scale: Vec<f32> = out.log_scales[30..33].iter().map(|s| s.exp()).collect();
        scale.sort_unstable_by(f32::total_cmp);
        assert!((scale[2] - (0.04f32 + 0.0025).sqrt()).abs() < 1e-6 && (scale[0] - 0.2).abs() < 1e-6);
        let alpha = 1. / (1. + (-out.raw_opacities[10]).exp());
        assert!(alpha > 0.3 && alpha <= 0.51 + 1e-6, "{alpha}");
    }

    #[test]
    fn different_colour_shape_or_distance_stay_apart_and_a_splat_pairs_once() {
        let base = ([0., 0., 0.], [0.2; 3], 0.5, 0.3);
        for other in [([0., 0., 0.], [0.2; 3], 1.5, 0.3), ([0., 0., 0.], [0.2, 0.2, 0.01], 0.5, 0.3),
            ([0.25, 0., 0.], [0.2; 3], 0.5, 0.3)] {
            assert_eq!(run(&scene(&[base, other])).1, 0);
        }
        let (out, pairs) = run(&scene(&[base, base, base]));
        assert_eq!((pairs, out.raw_opacities.len()), (1, 12));
    }
}
