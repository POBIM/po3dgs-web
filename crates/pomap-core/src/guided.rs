// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap src/guided.rs (f4d9086); see NOTICE.
//! Native bearing-guided matching; no reference poses or COLMAP calls.
use crate::{
    features::{Feature, STOP},
    geometry::Pose,
    matching::Match,
    scene::Scene,
};
use anyhow::{Result, ensure};
use rayon::prelude::*;
use std::sync::atomic::Ordering;
pub fn matches(
    scene: &Scene,
    a: &[Feature],
    b: &[Feature],
    pose: &Pose,
    ratio: f32,
) -> Result<Vec<Match>> {
    matches_impl(scene, a, b, pose, ratio, false, true, false)
}
/// Research-only completion: LoMa descriptors scaled to unit length, cosine >= 0.8,
/// mutual nearest neighbor and squared-distance ratio test inside the bearing gate.
pub fn matches_loma_depth_serial(scene:&Scene,a:&[Feature],b:&[Feature],pose:&Pose,ratio:f32)->Result<Vec<Match>> {
    matches_impl(scene,a,b,pose,ratio,true,false,true)
}
fn matches_impl(
    scene: &Scene,
    a: &[Feature],
    b: &[Feature],
    pose: &Pose,
    ratio: f32,
    depth: bool,
    parallel: bool,
    loma: bool,
) -> Result<Vec<Match>> {
    ensure!(
        a.iter().chain(b).all(|f| f.loma==loma),
        "guided descriptor family mismatch"
    );
    ensure!(
        ratio > 0. && ratio < 1. && pose.translation.norm() > 1e-8,
        "invalid guided geometry"
    );
    ensure!(
        a.len() <= 120_000
            && b.len() <= 120_000
            && a.iter()
                .chain(b)
                .all(|f| f.descriptor.iter().all(|v| v.is_finite())),
        "invalid guided descriptors"
    );
    if a.len() < 2 || b.len() < 2 {
        return Ok(vec![]);
    }
    // f32 copies for the inner loop: LoMa (completion) compares unit-length descriptors,
    // SIFT its stored ones. Scaling here is the same arithmetic completion did in place.
    let descriptors = |fs: &[Feature]| -> Result<Vec<[f32; crate::features::DESCRIPTOR]>> {
        fs.iter().map(|f| if loma { f.unit_descriptor() } else { Ok(f.descriptor_f32()) }).collect()
    };
    let (ad, bd) = (descriptors(a)?, descriptors(b)?);
    let ar: Vec<_> = a
        .iter()
        .map(|f| scene.sensor(f.sensor)?.bearing(f.u, f.v))
        .collect::<Result<_>>()?;
    let br: Vec<_> = b
        .iter()
        .map(|f| scene.sensor(f.sensor)?.bearing(f.u, f.v))
        .collect::<Result<_>>()?;
    let e =
        crate::ba::skew(pose.translation.normalize()) * pose.rotation.to_rotation_matrix().matrix();
    let ea: Vec<_> = ar.iter().map(|r| e * r).collect();
    let an: Vec<_> = ea.iter().map(|r| r.norm_squared()).collect();
    let bn: Vec<_> = br
        .iter()
        .map(|r| (e.transpose() * r).norm_squared())
        .collect();
    let threshold = 0.15f64.to_radians().sin().powi(2);
    let workers = if parallel {
        rayon::current_num_threads()
    } else {
        1
    };
    let chunk = a.len().div_ceil(workers).max(1);
    let run_chunk = |batch: usize, queries: &[Feature]| -> Result<_> {
        let mut rows = vec![(f32::INFINITY, usize::MAX, f32::INFINITY); queries.len()];
        let mut reverse = vec![(f32::INFINITY, usize::MAX, false); b.len()];
        for i in 0..queries.len() {
            ensure!(!STOP.load(Ordering::Relaxed), "guided matching interrupted");
            let index = batch * chunk + i;
            let f = &ad[index];
            for j in 0..b.len() {
                let g = &bd[j];
                let den = an[index].min(bn[j]);
                let residual = br[j].dot(&ea[index]);
                if den < 1e-24 || residual * residual > threshold * den {
                    continue;
                }
                if depth && !crate::geometry::ray_depth_valid(ar[index], br[j], pose) {
                    continue;
                }
                let d: f32 = f
                    .iter()
                    .zip(g)
                    .map(|(x, y)| (x - y) * (x - y))
                    .sum();
                if d < rows[i].0 {
                    rows[i] = (d, j, rows[i].0);
                } else if d < rows[i].2 {
                    rows[i].2 = d;
                }
                if d < reverse[j].0 {
                    reverse[j] = (d, index, false);
                } else if d == reverse[j].0 {
                    reverse[j].2 = true;
                }
            }
        }
        Ok((rows, reverse))
    };
    let blocks: Vec<_> = if parallel {
        a.par_chunks(chunk)
            .enumerate()
            .map(|(batch, queries)| run_chunk(batch, queries))
            .collect::<Result<_>>()?
    } else {
        a.chunks(chunk)
            .enumerate()
            .map(|(batch, queries)| run_chunk(batch, queries))
            .collect::<Result<_>>()?
    };
    let mut rows = Vec::with_capacity(a.len());
    let mut reverse = vec![(f32::INFINITY, usize::MAX, false); b.len()];
    for (r, cols) in blocks {
        rows.extend(r);
        for (best, new) in reverse.iter_mut().zip(cols) {
            if new.0 < best.0 {
                *best = new;
            } else if new.0 == best.0 {
                best.2 = true;
            }
        }
    }
    Ok(rows
        .iter()
        .enumerate()
        .filter_map(|(i, &(d, j, second))| {
            (j < b.len()
                && second.is_finite()
                && d <= if loma {0.4} else {0.75 * 0.75}
                && d < ratio * ratio * second
                && reverse[j].1 == i
                && !reverse[j].2)
                .then_some(Match {
                    a: i,
                    b: j,
                    distance: d,
                })
        })
        .collect())
}

