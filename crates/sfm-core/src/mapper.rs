// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap incremental SfM workflow; see NOTICE.
//! End-to-end pure-Rust incremental Structure-from-Motion pipeline:
//! Decode images -> SIFT-128 extraction (or external ONNX features) -> Pair matching ->
//! 5-point RANSAC verification -> Seed pair initialization -> Incremental P3P + Triangulation ->
//! Schur-complement Bundle Adjustment -> Scene normalization -> COLMAP binary export.

use crate::ba::{Observation, TrackPoint, run_bundle_adjustment};
use crate::colmap_export::{ColmapBinaryBundle, RegisteredCameraRecord, export_colmap_binary};
use crate::features::{FeatureMatch, ImageFeatures, Keypoint, extract_sift, match_descriptors};
use crate::geometry::{
    Intrinsics, Pose, VerifiedPair, estimate_pnp_ransac, triangulate_two_view,
    verify_pair_five_point,
};
use anyhow::{Context, Result, ensure};
use image::imageops::FilterType;
use nalgebra::Vector3;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use web_time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SfmConfig {
    /// Longest edge (px) used during feature extraction & SfM.
    pub max_image_dim: u32,
    /// Maximum SIFT keypoints kept per image.
    pub max_features: usize,
    /// Lowe's ratio threshold for descriptor matching.
    pub match_ratio: f32,
    /// Initial focal-length prior as a multiple of `max(width, height)` when unknown.
    pub focal_factor: f64,
    /// Reprojection error threshold (px) for PnP and triangulation filtering.
    pub reproj_thresh_px: f64,
    /// Minimum triangulation parallax angle (degrees).
    pub min_triangulation_angle_deg: f64,
    /// Maximum RANSAC trials per pair / camera.
    pub ransac_trials: usize,
    /// Maximum BA iterations at final global optimization.
    pub global_ba_iters: usize,
    /// Deterministic RNG seed.
    pub seed: u64,
}

impl Default for SfmConfig {
    fn default() -> Self {
        Self {
            max_image_dim: 800,
            max_features: 1800,
            match_ratio: 0.80,
            focal_factor: 1.2,
            reproj_thresh_px: 4.0,
            min_triangulation_angle_deg: 2.0,
            ransac_trials: 400,
            global_ba_iters: 25,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct CameraPoseExport {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub center: [f64; 3],
    pub qwxyz: [f64; 4],
    pub txyz: [f64; 3],
}

#[derive(Debug, Clone, Serialize)]
pub struct SfmStats {
    pub total_images: usize,
    pub registered_images: usize,
    pub num_points: usize,
    pub verified_pairs: usize,
    pub mean_reproj_error_px: f64,
    pub elapsed_ms: f64,
}

pub struct SfmResult {
    pub cameras: Vec<CameraPoseExport>,
    pub colmap: ColmapBinaryBundle,
    pub stats: SfmStats,
}

pub struct RawImageInput {
    pub name: String,
    pub bytes: Vec<u8>,
    /// Optional known focal length in original image pixels.
    pub focal_px: Option<f64>,
}

/// Optional external features/matches (e.g. from `onnxruntime-web` running LoMa / XFeat / LightGlue).
pub struct ExternalViewInput {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub focal_px: Option<f64>,
    pub keypoints: Vec<Keypoint>,
}

pub struct ExternalPairMatches {
    pub view_a: usize,
    pub view_b: usize,
    pub matches: Vec<FeatureMatch>,
}

struct VerifiedEdge {
    a: usize,
    b: usize,
    verified: VerifiedPair,
    matches: Vec<FeatureMatch>,
}

/// Reconstruct camera poses & sparse 3D points directly from raw encoded photo bytes (JPG/PNG/WebP).
pub fn reconstruct_from_images(
    inputs: &[RawImageInput],
    config: &SfmConfig,
    mut on_progress: impl FnMut(&str, f32),
) -> Result<SfmResult> {
    let t0 = Instant::now();
    ensure!(inputs.len() >= 2, "Need at least 2 images for SfM");

    let n = inputs.len();
    let mut features: Vec<ImageFeatures> = Vec::with_capacity(n);
    let mut names: Vec<String> = Vec::with_capacity(n);
    let mut intrinsics: HashMap<usize, Intrinsics> = HashMap::with_capacity(n);
    let mut orig_sizes: Vec<(u32, u32)> = Vec::with_capacity(n);

    on_progress("Extracting SIFT features…", 0.05);
    for (i, inp) in inputs.iter().enumerate() {
        let img = image::load_from_memory(&inp.bytes)
            .with_context(|| format!("Failed to decode image {}", inp.name))?;
        let orig_w = img.width();
        let orig_h = img.height();
        orig_sizes.push((orig_w, orig_h));

        let resized = if config.max_image_dim > 0
            && (orig_w > config.max_image_dim || orig_h > config.max_image_dim)
        {
            img.resize(
                config.max_image_dim,
                config.max_image_dim,
                FilterType::Triangle,
            )
        } else {
            img
        };
        let rgb = resized.to_rgb8();
        let (w, h) = rgb.dimensions();
        let scale = w as f64 / orig_w.max(1) as f64;
        let focal = inp
            .focal_px
            .map(|f| f * scale)
            .unwrap_or_else(|| config.focal_factor * (w.max(h) as f64));

        let feat = extract_sift(&rgb, config.max_features);
        features.push(feat);
        names.push(inp.name.clone());
        intrinsics.insert(i, Intrinsics::from_focal(w, h, focal));

        let p = 0.05 + 0.30 * ((i + 1) as f32 / n as f32);
        on_progress(
            &format!(
                "Extracted features {}/{n} ({} kpts)",
                i + 1,
                features[i].keypoints.len()
            ),
            p,
        );
    }

    // Build candidate image pairs: all pairs for <= 28 views; sliding window + stride for larger sets.
    let mut candidate_pairs = Vec::new();
    for a in 0..n {
        for b in (a + 1)..n {
            let gap = b - a;
            if n <= 28 || gap <= 6 || (gap % 4 == 0 && gap <= 24) || (a == 0 && b == n - 1) {
                candidate_pairs.push((a, b));
            }
        }
    }

    let mut pair_matches: Vec<ExternalPairMatches> = Vec::new();
    let total_pairs = candidate_pairs.len().max(1);
    for (pi, &(a, b)) in candidate_pairs.iter().enumerate() {
        let matches = match_descriptors(
            &features[a].descriptors,
            &features[b].descriptors,
            config.match_ratio,
        );
        if matches.len() >= 15 {
            pair_matches.push(ExternalPairMatches {
                view_a: a,
                view_b: b,
                matches,
            });
        }
        if (pi + 1) % 5 == 0 || pi + 1 == total_pairs {
            let p = 0.35 + 0.25 * ((pi + 1) as f32 / total_pairs as f32);
            on_progress(
                &format!("Matching pairs {}/{total_pairs}…", pi + 1),
                p,
            );
        }
    }

    let views: Vec<ExternalViewInput> = features
        .into_iter()
        .enumerate()
        .map(|(i, f)| ExternalViewInput {
            name: names[i].clone(),
            width: f.width,
            height: f.height,
            focal_px: Some(intrinsics[&i].fx),
            keypoints: f.keypoints,
        })
        .collect();

    reconstruct_from_features(&views, &pair_matches, Some(&orig_sizes), config, t0, on_progress)
}

/// Reconstruct camera poses & sparse 3D points from pre-extracted features and matches.
/// Allows external frontends (e.g. `onnxruntime-web` running LoMa / XFeat / LightGlue) to plug directly into SfM.
pub fn reconstruct_from_features(
    views: &[ExternalViewInput],
    raw_matches: &[ExternalPairMatches],
    orig_sizes: Option<&[(u32, u32)]>,
    config: &SfmConfig,
    start_time: Instant,
    mut on_progress: impl FnMut(&str, f32),
) -> Result<SfmResult> {
    let n = views.len();
    ensure!(n >= 2, "Need at least 2 views");

    let mut intrinsics: HashMap<usize, Intrinsics> = HashMap::with_capacity(n);
    for (i, v) in views.iter().enumerate() {
        let focal = v
            .focal_px
            .unwrap_or_else(|| config.focal_factor * (v.width.max(v.height) as f64));
        intrinsics.insert(i, Intrinsics::from_focal(v.width, v.height, focal));
    }

    // 1. Geometric verification via 5-point RANSAC on every matched pair.
    on_progress("Verifying epipolar geometry (5-point RANSAC)…", 0.62);
    let mut verified_edges: Vec<VerifiedEdge> = Vec::new();
    for (ei, pm) in raw_matches.iter().enumerate() {
        let (a, b) = (pm.view_a, pm.view_b);
        if a >= n || b >= n || a == b || pm.matches.len() < 12 {
            continue;
        }
        let ia = &intrinsics[&a];
        let ib = &intrinsics[&b];
        let rays: Vec<(Vector3<f64>, Vector3<f64>)> = pm
            .matches
            .iter()
            .map(|m| {
                let ka = &views[a].keypoints[m.idx_a];
                let kb = &views[b].keypoints[m.idx_b];
                (
                    ia.pixel_to_ray([ka.x as f64, ka.y as f64]),
                    ib.pixel_to_ray([kb.x as f64, kb.y as f64]),
                )
            })
            .collect();
        let ang_thresh = config.reproj_thresh_px / ia.fx.min(ib.fx).max(1.0);
        if let Some(vp) = verify_pair_five_point(
            &rays,
            ang_thresh,
            config.ransac_trials,
            config.seed ^ (ei as u64).wrapping_mul(0x9e3779b9),
        ) {
            verified_edges.push(VerifiedEdge {
                a,
                b,
                verified: vp,
                matches: pm.matches.clone(),
            });
        }
    }

    ensure!(
        !verified_edges.is_empty(),
        "Could not find any geometrically consistent image pairs. Try photos with more overlap and texture."
    );

    // Build fast lookup: (view_a, view_b) -> list of verified (feat_a, feat_b)
    let mut adj_matches: HashMap<(usize, usize), Vec<(usize, usize)>> = HashMap::new();
    for edge in &verified_edges {
        let mut ab = Vec::with_capacity(edge.verified.inliers.len());
        let mut ba = Vec::with_capacity(edge.verified.inliers.len());
        for &mi in &edge.verified.inliers {
            let m = edge.matches[mi];
            ab.push((m.idx_a, m.idx_b));
            ba.push((m.idx_b, m.idx_a));
        }
        adj_matches.insert((edge.a, edge.b), ab);
        adj_matches.insert((edge.b, edge.a), ba);
    }

    // 2. Pick best seed pair: strong parallax (>= 4 deg preferred) & high inlier count.
    let best_edge_idx = verified_edges
        .iter()
        .enumerate()
        .max_by(|(_, ea), (_, eb)| {
            let score = |e: &VerifiedEdge| -> f64 {
                let p = e.verified.median_parallax_deg.clamp(0.5, 35.0);
                let parallax_bonus = if p >= 5.0 { p.to_radians().sin() } else { 0.05 * p };
                (e.verified.inliers.len() as f64) * parallax_bonus
            };
            score(ea).total_cmp(&score(eb))
        })
        .map(|(i, _)| i)
        .unwrap();

    let seed = &verified_edges[best_edge_idx];
    let (v0, v1) = (seed.a, seed.b);

    let mut poses: HashMap<usize, Pose> = HashMap::new();
    poses.insert(v0, Pose::identity());
    poses.insert(v1, seed.verified.relative);

    let mut points: Vec<TrackPoint> = Vec::new();
    // Map (view_id, feature_idx) -> point_idx in `points`
    let mut obs_to_point: HashMap<(usize, usize), usize> = HashMap::new();

    // Triangulate initial seed pair.
    triangulate_pair(
        v0,
        v1,
        &poses,
        &intrinsics,
        views,
        &adj_matches,
        &mut points,
        &mut obs_to_point,
        config,
    );
    ensure!(
        points.len() >= 10,
        "Initial image pair produced too few 3D points ({}). Need stronger camera baseline/parallax.",
        points.len()
    );

    // Local BA on the seed pair.
    run_bundle_adjustment(&mut poses, &intrinsics, &mut points, v0, 15);
    filter_outlier_observations(&poses, &intrinsics, &mut points, &mut obs_to_point, config.reproj_thresh_px * 1.5);

    // 3. Incremental registration loop.
    let mut failed_views: HashSet<usize> = HashSet::new();
    loop {
        // Find unregistered view with the most 2D-3D correspondences to existing 3D points.
        let mut best_next: Option<(usize, Vec<([f64; 2], Vector3<f64>, usize, usize)>)> = None;

        for cand_v in 0..n {
            if poses.contains_key(&cand_v) || failed_views.contains(&cand_v) {
                continue;
            }
            let mut seen_feat: HashSet<usize> = HashSet::new();
            let mut corrs: Vec<([f64; 2], Vector3<f64>, usize, usize)> = Vec::new();

            for &reg_v in poses.keys() {
                let Some(pairs) = adj_matches.get(&(cand_v, reg_v)) else {
                    continue;
                };
                for &(f_cand, f_reg) in pairs {
                    if !seen_feat.insert(f_cand) {
                        continue;
                    }
                    if let Some(&pid) = obs_to_point.get(&(reg_v, f_reg))
                        && points[pid].observations.len() >= 2
                    {
                        let kp = &views[cand_v].keypoints[f_cand];
                        corrs.push(([kp.x as f64, kp.y as f64], points[pid].xyz, f_cand, pid));
                    }
                }
            }
            if corrs.len() >= 8 {
                let replace = best_next
                    .as_ref()
                    .is_none_or(|(_, prev)| corrs.len() > prev.len());
                if replace {
                    best_next = Some((cand_v, corrs));
                }
            }
        }

        let Some((next_v, corrs)) = best_next else {
            break;
        };

        let pnp_input: Vec<([f64; 2], Vector3<f64>)> =
            corrs.iter().map(|(px, pt, _, _)| (*px, *pt)).collect();

        let pnp = estimate_pnp_ransac(
            &intrinsics[&next_v],
            &pnp_input,
            config.reproj_thresh_px * 1.5,
            config.ransac_trials,
            config.seed ^ (next_v as u64).wrapping_mul(0x517cc1b7),
        );

        let Some((new_pose, inliers)) = pnp else {
            failed_views.insert(next_v);
            continue;
        };
        if inliers.len() < 8 {
            failed_views.insert(next_v);
            continue;
        }

        poses.insert(next_v, new_pose);
        // Attach inlier 2D observations to existing 3D tracks.
        for &idx in &inliers {
            let (px, _, f_cand, pid) = corrs[idx];
            if !obs_to_point.contains_key(&(next_v, f_cand)) {
                points[pid].observations.push(Observation {
                    view_id: next_v,
                    feature_idx: f_cand,
                    pixel: px,
                });
                obs_to_point.insert((next_v, f_cand), pid);
            }
        }

        // Triangulate new 3D points between `next_v` and all already-registered neighbors.
        let registered: Vec<usize> = poses.keys().copied().filter(|&v| v != next_v).collect();
        for reg_v in registered {
            triangulate_pair(
                next_v,
                reg_v,
                &poses,
                &intrinsics,
                views,
                &adj_matches,
                &mut points,
                &mut obs_to_point,
                config,
            );
        }

        // Periodic Bundle Adjustment to prevent drift.
        if poses.len() <= 8 || poses.len() % 3 == 0 {
            run_bundle_adjustment(&mut poses, &intrinsics, &mut points, v0, 12);
            filter_outlier_observations(
                &poses,
                &intrinsics,
                &mut points,
                &mut obs_to_point,
                config.reproj_thresh_px * 1.5,
            );
        }

        let frac = poses.len() as f32 / n as f32;
        on_progress(
            &format!(
                "Registered {}/{n} cameras ({} 3D points)…",
                poses.len(),
                points.iter().filter(|p| p.observations.len() >= 2).count()
            ),
            0.65 + 0.25 * frac,
        );
    }

    // 4. Final global Bundle Adjustment & strict outlier cleanup.
    on_progress("Running global Bundle Adjustment…", 0.92);
    run_bundle_adjustment(&mut poses, &intrinsics, &mut points, v0, config.global_ba_iters);
    filter_outlier_observations(
        &poses,
        &intrinsics,
        &mut points,
        &mut obs_to_point,
        config.reproj_thresh_px,
    );
    let ba_final = run_bundle_adjustment(&mut poses, &intrinsics, &mut points, v0, 10);

    // Keep only valid points with >= 2 observations and finite coordinates.
    let mut clean_points: Vec<TrackPoint> = points
        .into_iter()
        .filter(|p| p.observations.len() >= 2 && p.xyz.iter().all(|v| v.is_finite()))
        .collect();
    ensure!(
        !clean_points.is_empty(),
        "No valid 3D points survived Bundle Adjustment"
    );

    // 5. Normalize scene center & median scale around origin (keeps 3DGS training well-conditioned).
    normalize_scene(&mut poses, &mut clean_points);

    // 6. Export registered cameras (scaling intrinsics back to original image dimensions if resized).
    let mut reg_ids: Vec<usize> = poses.keys().copied().collect();
    reg_ids.sort_unstable();

    let mut records = Vec::with_capacity(reg_ids.len());
    let mut cam_exports = Vec::with_capacity(reg_ids.len());
    for &vid in &reg_ids {
        let pose = poses[&vid];
        let mut intr = intrinsics[&vid];
        if let Some(orig) = orig_sizes
            && let Some(&(ow, oh)) = orig.get(vid)
            && ow > 0
            && oh > 0
        {
            let sx = ow as f64 / intr.width.max(1) as f64;
            let sy = oh as f64 / intr.height.max(1) as f64;
            intr.width = ow;
            intr.height = oh;
            intr.fx *= sx;
            intr.fy *= sy;
            intr.cx *= sx;
            intr.cy *= sy;
        }
        let q = pose.rotation.into_inner();
        let center = pose.center();
        cam_exports.push(CameraPoseExport {
            name: views[vid].name.clone(),
            width: intr.width,
            height: intr.height,
            fx: intr.fx,
            fy: intr.fy,
            cx: intr.cx,
            cy: intr.cy,
            center: [center.x, center.y, center.z],
            qwxyz: [q.w, q.i, q.j, q.k],
            txyz: [pose.translation.x, pose.translation.y, pose.translation.z],
        });
        records.push(RegisteredCameraRecord {
            view_id: vid,
            name: views[vid].name.clone(),
            pose,
            intrinsics: intr,
        });
    }

    let colmap = export_colmap_binary(&records, &clean_points);
    let stats = SfmStats {
        total_images: n,
        registered_images: records.len(),
        num_points: clean_points.len(),
        verified_pairs: verified_edges.len(),
        mean_reproj_error_px: ba_final.final_rmse_px,
        elapsed_ms: start_time.elapsed().as_secs_f64() * 1000.0,
    };
    on_progress("SfM reconstruction complete!", 1.0);

    Ok(SfmResult {
        cameras: cam_exports,
        colmap,
        stats,
    })
}

#[allow(clippy::too_many_arguments)]
fn triangulate_pair(
    va: usize,
    vb: usize,
    poses: &HashMap<usize, Pose>,
    intrinsics: &HashMap<usize, Intrinsics>,
    views: &[ExternalViewInput],
    adj_matches: &HashMap<(usize, usize), Vec<(usize, usize)>>,
    points: &mut Vec<TrackPoint>,
    obs_to_point: &mut HashMap<(usize, usize), usize>,
    config: &SfmConfig,
) {
    let Some(pairs) = adj_matches.get(&(va, vb)) else {
        return;
    };
    let pa = &poses[&va];
    let pb = &poses[&vb];
    let ia = &intrinsics[&va];
    let ib = &intrinsics[&vb];

    for &(fa, fb) in pairs {
        let has_a = obs_to_point.get(&(va, fa)).copied();
        let has_b = obs_to_point.get(&(vb, fb)).copied();
        match (has_a, has_b) {
            (Some(_), Some(_)) => continue,
            (Some(pid), None) => {
                let kp = &views[vb].keypoints[fb];
                let px = [kp.x as f64, kp.y as f64];
                if let Some(err) = ib.reprojection_error_px(pb, &points[pid].xyz, px)
                    && err < config.reproj_thresh_px * 1.5
                {
                    points[pid].observations.push(Observation {
                        view_id: vb,
                        feature_idx: fb,
                        pixel: px,
                    });
                    obs_to_point.insert((vb, fb), pid);
                }
            }
            (None, Some(pid)) => {
                let kp = &views[va].keypoints[fa];
                let px = [kp.x as f64, kp.y as f64];
                if let Some(err) = ia.reprojection_error_px(pa, &points[pid].xyz, px)
                    && err < config.reproj_thresh_px * 1.5
                {
                    points[pid].observations.push(Observation {
                        view_id: va,
                        feature_idx: fa,
                        pixel: px,
                    });
                    obs_to_point.insert((va, fa), pid);
                }
            }
            (None, None) => {
                let ka = &views[va].keypoints[fa];
                let kb = &views[vb].keypoints[fb];
                let pxa = [ka.x as f64, ka.y as f64];
                let pxb = [kb.x as f64, kb.y as f64];
                let ra = ia.pixel_to_ray(pxa);
                let rb = ib.pixel_to_ray(pxb);
                if let Some((pt, angle)) = triangulate_two_view(pa, &ra, pb, &rb) {
                    if angle < config.min_triangulation_angle_deg {
                        continue;
                    }
                    let Some(ea) = ia.reprojection_error_px(pa, &pt, pxa) else {
                        continue;
                    };
                    let Some(eb) = ib.reprojection_error_px(pb, &pt, pxb) else {
                        continue;
                    };
                    if ea > config.reproj_thresh_px * 1.5 || eb > config.reproj_thresh_px * 1.5 {
                        continue;
                    }
                    let rgb = [
                        ((ka.rgb[0] as u16 + kb.rgb[0] as u16) / 2) as u8,
                        ((ka.rgb[1] as u16 + kb.rgb[1] as u16) / 2) as u8,
                        ((ka.rgb[2] as u16 + kb.rgb[2] as u16) / 2) as u8,
                    ];
                    let pid = points.len();
                    points.push(TrackPoint {
                        xyz: pt,
                        rgb,
                        observations: vec![
                            Observation {
                                view_id: va,
                                feature_idx: fa,
                                pixel: pxa,
                            },
                            Observation {
                                view_id: vb,
                                feature_idx: fb,
                                pixel: pxb,
                            },
                        ],
                    });
                    obs_to_point.insert((va, fa), pid);
                    obs_to_point.insert((vb, fb), pid);
                }
            }
        }
    }
}

fn filter_outlier_observations(
    poses: &HashMap<usize, Pose>,
    intrinsics: &HashMap<usize, Intrinsics>,
    points: &mut [TrackPoint],
    obs_to_point: &mut HashMap<(usize, usize), usize>,
    max_err_px: f64,
) {
    for pt in points.iter_mut() {
        pt.observations.retain(|obs| {
            let keep = poses
                .get(&obs.view_id)
                .and_then(|p| intrinsics.get(&obs.view_id)?.reprojection_error_px(p, &pt.xyz, obs.pixel))
                .is_some_and(|e| e <= max_err_px);
            if !keep {
                obs_to_point.remove(&(obs.view_id, obs.feature_idx));
            }
            keep
        });
        if pt.observations.len() < 2 {
            for obs in pt.observations.drain(..) {
                obs_to_point.remove(&(obs.view_id, obs.feature_idx));
            }
        }
    }
}

fn normalize_scene(poses: &mut HashMap<usize, Pose>, points: &mut [TrackPoint]) {
    if points.is_empty() {
        return;
    }
    let mut xs: Vec<f64> = points.iter().map(|p| p.xyz.x).collect();
    let mut ys: Vec<f64> = points.iter().map(|p| p.xyz.y).collect();
    let mut zs: Vec<f64> = points.iter().map(|p| p.xyz.z).collect();
    xs.sort_by(f64::total_cmp);
    ys.sort_by(f64::total_cmp);
    zs.sort_by(f64::total_cmp);
    let mid = points.len() / 2;
    let center = Vector3::new(xs[mid], ys[mid], zs[mid]);

    let mut dists: Vec<f64> = points.iter().map(|p| (p.xyz - center).norm()).collect();
    dists.sort_by(f64::total_cmp);
    let med_dist = dists[dists.len() / 2].max(1e-4);
    let scale = 1.0 / med_dist;

    for pt in points.iter_mut() {
        pt.xyz = (pt.xyz - center) * scale;
    }
    for pose in poses.values_mut() {
        // x_cam = R * X + t = R * (center + X'/scale) + t  =>  x_cam' = R * X' + (R * center + t) * scale
        pose.translation = (pose.rotation * center + pose.translation) * scale;
    }
}
