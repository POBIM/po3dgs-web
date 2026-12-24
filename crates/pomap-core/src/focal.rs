// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap src/focal.rs (f4d9086); see NOTICE.
//! Shared pinhole focal length from pairwise fundamental matrices, before mapping.
//!
//! Ordinary-camera jobs without EXIF start from a fallback field of view that can be 2-3x off
//! (110 degrees on a phone video whose true field is ~58 degrees). Pairwise verification and the
//! incremental mapper then work in a distorted ray space; when the first image pair has little
//! parallax the focal length stays unobservable and registration stalls (13/187 cameras).
//!
//! For a calibrated camera `E = K^T F K` has two equal singular values. Each pair with real
//! parallax yields a fundamental matrix in pixel space (8-point RANSAC, rejected when a
//! homography explains it as well: rotation-only or planar views). The focal length that
//! makes the most pairs essential (Mendonca-Cipolla) is the estimate.
use crate::{features::FeatureView, matching::Pair, scene::Sensor};
use nalgebra::{Matrix3, SMatrix, SymmetricEigen, Vector3};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::BTreeMap;

const MIN_MATCHES: usize = 60;
const MAX_PAIRS: usize = 400;
const ITERATIONS: usize = 300;
/// Inlier threshold in source pixels (LoMa keypoints carry ~1-2 px of jitter).
const THRESHOLD_PX: f64 = 2.0;
const MIN_INLIERS: usize = 40;
/// A pair whose homography explains this share of its F inliers carries no focal information.
const HOMOGRAPHY_SHARE: f64 = 0.8;
/// Focal search range, in multiples of half the long image side (FOV ~ 4.6..157 degrees).
const SEARCH: (f64, f64) = (0.2, 25.0);
const MIN_PAIRS: usize = 12;

#[derive(Clone, Debug, Serialize)]
pub struct Estimate {
    pub sensor: u32,
    pub prior: f64,
    pub focal: f64,
    pub pairs: usize,
    pub tested: usize,
    /// Median essential-ness cost at the estimate and at the prior (0 = exactly essential).
    pub cost: f64,
    pub prior_cost: f64,
    /// Median cost at focal x/÷ 1.5 over the cost at the estimate: how sharp the minimum is.
    pub sharpness: f64,
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn sample(&mut self, n: usize, k: usize) -> Vec<usize> {
        let mut out = Vec::with_capacity(k);
        while out.len() < k {
            let i = (self.next() % n as u64) as usize;
            if !out.contains(&i) { out.push(i); }
        }
        out
    }
}

/// Null vector of `a` (rows x 9) as a 3x3 matrix, row-major.
fn null3(rows: &[[f64; 9]]) -> Matrix3<f64> {
    let mut ata = SMatrix::<f64, 9, 9>::zeros();
    for r in rows {
        for i in 0..9 { for j in 0..9 { ata[(i, j)] += r[i] * r[j]; } }
    }
    let eig = SymmetricEigen::new(ata);
    let k = (0..9).min_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b])).unwrap();
    let v = eig.eigenvectors.column(k);
    Matrix3::new(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8])
}

fn fundamental(a: &[Vector3<f64>], b: &[Vector3<f64>], idx: &[usize]) -> Option<Matrix3<f64>> {
    let rows: Vec<[f64; 9]> = idx.iter().map(|&i| {
        let (x, y) = (a[i], b[i]);
        [y.x * x.x, y.x * x.y, y.x, y.y * x.x, y.y * x.y, y.y, x.x, x.y, 1.]
    }).collect();
    let f = null3(&rows);
    let mut svd = f.svd(true, true);
    svd.singular_values[2] = 0.;
    let f = svd.recompose().ok()?;
    let n = f.norm();
    (n.is_finite() && n > 1e-12).then(|| f / n)
}

fn sampson(f: &Matrix3<f64>, x: &Vector3<f64>, y: &Vector3<f64>) -> f64 {
    let fx = f * x;
    let fty = f.transpose() * y;
    let e = y.dot(&fx);
    e * e / (fx.x * fx.x + fx.y * fx.y + fty.x * fty.x + fty.y * fty.y).max(1e-300)
}

fn homography(a: &[Vector3<f64>], b: &[Vector3<f64>], idx: &[usize]) -> Option<Matrix3<f64>> {
    let mut rows = Vec::with_capacity(idx.len() * 2);
    for &i in idx {
        let (x, y) = (a[i], b[i]);
        rows.push([x.x, x.y, 1., 0., 0., 0., -y.x * x.x, -y.x * x.y, -y.x]);
        rows.push([0., 0., 0., x.x, x.y, 1., -y.y * x.x, -y.y * x.y, -y.y]);
    }
    let h = null3(&rows);
    h.iter().all(|v| v.is_finite()).then_some(h)
}

fn transfer(h: &Matrix3<f64>, x: &Vector3<f64>, y: &Vector3<f64>) -> f64 {
    let p = h * x;
    if p.z.abs() < 1e-12 { return f64::INFINITY; }
    (p.x / p.z - y.x).powi(2) + (p.y / p.z - y.y).powi(2)
}

/// Robust F of one pair in normalized pixel coordinates, or None without parallax information.
fn pair_fundamental(a: &[Vector3<f64>], b: &[Vector3<f64>], threshold2: f64, seed: u64) -> Option<(Matrix3<f64>, usize)> {
    let n = a.len();
    if n < MIN_MATCHES { return None; }
    let mut rng = Rng(seed);
    let count = |f: &Matrix3<f64>| (0..n).filter(|&i| sampson(f, &a[i], &b[i]) < threshold2).count();
    let mut best: Option<(Matrix3<f64>, usize)> = None;
    for _ in 0..ITERATIONS {
        let Some(f) = fundamental(a, b, &rng.sample(n, 8)) else { continue };
        let c = count(&f);
        if best.as_ref().is_none_or(|(_, b)| c > *b) { best = Some((f, c)); }
    }
    let (mut f, mut inliers) = best?;
    // Two least-squares refits on the consensus set.
    for _ in 0..2 {
        let idx: Vec<usize> = (0..n).filter(|&i| sampson(&f, &a[i], &b[i]) < threshold2).collect();
        if idx.len() < 8 { return None; }
        let Some(refit) = fundamental(a, b, &idx) else { break };
        let c = count(&refit);
        if c < inliers { break; }
        f = refit; inliers = c;
    }
    if inliers < MIN_INLIERS { return None; }
    let mut h_best = 0;
    for _ in 0..ITERATIONS {
        let Some(h) = homography(a, b, &rng.sample(n, 4)) else { continue };
        h_best = h_best.max((0..n).filter(|&i| transfer(&h, &a[i], &b[i]) < threshold2).count());
    }
    if h_best as f64 >= HOMOGRAPHY_SHARE * inliers as f64 { return None; }
    Some((f, inliers))
}

/// (s1 - s2) / (s1 + s2) of E = diag(g, g, 1) F diag(g, g, 1): 0 for an essential matrix.
fn cost(f: &Matrix3<f64>, g: f64) -> f64 {
    let k = Matrix3::new(g, 0., 0., 0., g, 0., 0., 0., 1.);
    let s = (k * f * k).singular_values();
    let mut s = [s[0], s[1], s[2]];
    s.sort_by(|a, b| b.total_cmp(a));
    if s[0] + s[1] <= 1e-300 { return 1.; }
    (s[0] - s[1]) / (s[0] + s[1])
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    if v.is_empty() { return f64::NAN; }
    v[v.len() / 2]
}

/// Estimate the focal length of `sensor` (SIMPLE_RADIAL / SIMPLE_PINHOLE / PINHOLE with
/// square pixels) from the matched pairs whose views all use it. None when too few pairs carry
/// parallax information.
pub fn estimate<F: FeatureView>(sensor: &Sensor, data: &BTreeMap<u32, Vec<F>>, pairs: &[Pair]) -> Option<Estimate> {
    if !matches!(sensor.model.as_str(), "SIMPLE_RADIAL" | "SIMPLE_PINHOLE") { return None; }
    let [fx, _, cx, cy] = sensor.intrinsics();
    let s = sensor.width.max(sensor.height) as f64 / 2.;
    let point = |f: &F| Vector3::new((f.u() - cx) / s, (f.v() - cy) / s, 1.);
    let mut usable: Vec<&Pair> = pairs.iter().filter(|p| p.matches.len() >= MIN_MATCHES
        && data.get(&p.a).zip(data.get(&p.b)).is_some_and(|(da, db)| p.matches.iter().all(|m|
            da.get(m.a).zip(db.get(m.b)).is_some_and(|(x, y)| x.sensor() == sensor.id && y.sensor() == sensor.id)))).collect();
    // Most matches first; ID breaks ties so the subset is reproducible.
    usable.sort_by(|x, y| y.matches.len().cmp(&x.matches.len()).then((x.a, x.b).cmp(&(y.a, y.b))));
    usable.truncate(MAX_PAIRS);
    let threshold2 = (THRESHOLD_PX / s).powi(2);
    let fs: Vec<Matrix3<f64>> = usable.par_iter().filter_map(|p| {
        let (a, b): (Vec<_>, Vec<_>) = p.matches.iter().map(|m| (point(&data[&p.a][m.a]), point(&data[&p.b][m.b]))).unzip();
        pair_fundamental(&a, &b, threshold2, (p.a as u64) << 32 | p.b as u64).map(|(f, _)| f)
    }).collect();
    if fs.len() < MIN_PAIRS { return None; }
    let curve = |g: f64| median(fs.iter().map(|f| cost(f, g)).collect());
    // Log grid, then golden-section refinement inside the best cell.
    let steps = 240;
    let grid: Vec<f64> = (0..=steps).map(|i| SEARCH.0 * (SEARCH.1 / SEARCH.0).powf(i as f64 / steps as f64)).collect();
    let values: Vec<f64> = grid.par_iter().map(|&g| curve(g)).collect();
    let k = (0..values.len()).min_by(|&i, &j| values[i].total_cmp(&values[j]))?;
    let (mut lo, mut hi) = (grid[k.saturating_sub(1)].ln(), grid[(k + 1).min(steps)].ln());
    let phi = (5f64.sqrt() - 1.) / 2.;
    for _ in 0..40 {
        let (x1, x2) = (hi - phi * (hi - lo), lo + phi * (hi - lo));
        if curve(x1.exp()) < curve(x2.exp()) { hi = x2; } else { lo = x1; }
    }
    let g = ((lo + hi) / 2.).exp();
    let at = curve(g);
    let sharp = curve(g * 1.5).min(curve(g / 1.5)) / at.max(1e-12);
    Some(Estimate { sensor: sensor.id, prior: fx, focal: g * s, pairs: fs.len(), tested: usable.len(),
        cost: at, prior_cost: curve(fx / s), sharpness: sharp })
}

/// A single-lens ordinary camera with a shared pinhole focal (no fisheye, no rig).
pub fn ordinary_camera(scene: &crate::scene::Scene) -> bool {
    scene.kind == "pinhole" && !scene.is_rig()
        && scene.sensors.iter().all(|s| matches!(s.model.as_str(), "SIMPLE_RADIAL" | "SIMPLE_PINHOLE"))
}

/// Re-runs two-view verification of the pairs touching `affected` bodies in `scene`'s ray space
/// (same seeds as matching), guided by relative poses from `poses` when given.
pub fn reverify<F: FeatureView>(scene: &crate::scene::Scene, data: &BTreeMap<u32, Vec<F>>, pairs: &mut [Pair],
    poses: Option<&BTreeMap<u32, crate::geometry::Pose>>, affected: impl Fn(u32) -> bool + Sync) -> anyhow::Result<usize> {
    pairs.par_iter_mut().filter(|p| affected(p.a) || affected(p.b)).map(|p| -> anyhow::Result<usize> {
        let rays = p.matches.iter().map(|m| {
            let (x, y) = (&data[&p.a][m.a], &data[&p.b][m.b]);
            Ok((scene.sensor(x.sensor())?.bearing(x.u(), x.v())?, scene.sensor(y.sensor())?.bearing(y.u(), y.v())?))
        }).collect::<anyhow::Result<Vec<_>>>()?;
        let prior = poses.and_then(|m| crate::geometry::relative_pose(m.get(&p.a)?, m.get(&p.b)?));
        p.verification = crate::geometry::verify_guided(&rays, None, (p.a as u64) << 32 | p.b as u64, prior.as_ref())?;
        Ok(1)
    }).sum()
}

/// Accept an estimate only with enough parallax pairs, a clear minimum, and a real
/// improvement over the prior; small corrections are left to bundle adjustment.
const MIN_SHARPNESS: f64 = 2.;
const MAX_COST_RATIO: f64 = 0.5;
const MIN_CORRECTION: f64 = 1.15;

/// Replaces each fallback focal length that the pairwise geometry contradicts, then re-verifies
/// the affected pairs in the corrected ray space. Returns the report event, or None when no
/// sensor was eligible.
pub fn initialize<F: FeatureView>(scene: &mut crate::scene::Scene, data: &BTreeMap<u32, Vec<F>>, pairs: &mut [Pair]) -> anyhow::Result<Option<serde_json::Value>> {
    if !ordinary_camera(scene) { return Ok(None); }
    let mut rows = Vec::new();
    let mut changed = Vec::new();
    for sensor in scene.sensors.iter_mut() {
        let Some(e) = estimate(sensor, data, pairs) else { continue };
        let ratio = e.focal / e.prior;
        let applied = e.sharpness >= MIN_SHARPNESS && e.cost <= MAX_COST_RATIO * e.prior_cost
            && (ratio >= MIN_CORRECTION || ratio <= 1. / MIN_CORRECTION);
        if applied {
            sensor.params[0] = e.focal;
            changed.push(sensor.id);
        }
        rows.push(serde_json::json!({"estimate":e,"applied":applied}));
    }
    if rows.is_empty() { return Ok(None); }
    let mut reverified = 0usize;
    if !changed.is_empty() {
        let uses = |body: u32| data.get(&body).is_some_and(|f| f.iter().any(|f| changed.contains(&f.sensor())));
        reverified = reverify(scene, data, pairs, None, uses)?;
    }
    let valid = pairs.iter().filter(|p| p.verification.label == "valid_translation").count();
    Ok(Some(serde_json::json!({"event":"focal_initialization","method":"pairwise-fundamental-equal-singular-values-v1",
        "sensors":rows,"reverified_pairs":reverified,"valid_pairs":valid})))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::{Feature, descriptor_from_f32};
    use nalgebra::{Rotation3, Vector3 as V};

    /// Synthetic scene: points in front of a forward-walking, slightly turning camera.
    fn synthetic(focal: f64, prior: f64) -> (Sensor, BTreeMap<u32, Vec<Feature>>, Vec<Pair>) {
        let (w, h) = (1080u32, 1920u32);
        let sensor = Sensor { id: 1, model: "SIMPLE_RADIAL".into(), width: w, height: h,
            params: vec![prior, w as f64 / 2., h as f64 / 2., 0.], body_from_sensor_qwxyz: [1., 0., 0., 0.], body_from_sensor_xyz: [0.; 3], known: None };
        let mut rng = Rng(5);
        let mut uniform = || (rng.next() >> 11) as f64 / (1u64 << 53) as f64;
        let points: Vec<V<f64>> = (0..3000).map(|_| V::new(uniform() * 16. - 8., uniform() * 10. - 5., 6. + uniform() * 20.)).collect();
        let frames = 12u32;
        let poses: Vec<(Rotation3<f64>, V<f64>)> = (0..frames).map(|i| {
            let t = i as f64;
            (Rotation3::from_euler_angles(0.02 * (t * 0.7).sin(), 0.05 * t, 0.01 * t.cos()), V::new(0.3 * t, 0.05 * (t * 0.5).sin(), 0.4 * t))
        }).collect();
        let mut data = BTreeMap::new();
        let mut visible = Vec::new();
        for (i, (r, c)) in poses.iter().enumerate() {
            let mut fs = Vec::new();
            let mut ids = BTreeMap::new();
            for (k, x) in points.iter().enumerate() {
                let p = r.inverse() * (x - c);
                if p.z < 0.5 { continue; }
                let (u, v) = (focal * p.x / p.z + w as f64 / 2. + (uniform() - 0.5), focal * p.y / p.z + h as f64 / 2. + (uniform() - 0.5));
                if u < 0. || v < 0. || u >= w as f64 || v >= h as f64 { continue; }
                ids.insert(k, fs.len());
                fs.push(Feature { loma: true, sensor: 1, id: fs.len() as u32, u, v, scale: 1., angle: 0., response: 1., rgb: [0; 3], descriptor: descriptor_from_f32(&[]) });
            }
            data.insert(i as u32 + 1, fs);
            visible.push(ids);
        }
        let mut pairs = Vec::new();
        for a in 0..frames as usize {
            for b in a + 1..(a + 4).min(frames as usize) {
                let mut matches: Vec<_> = visible[a].iter().filter_map(|(k, &ia)| visible[b].get(k).map(|&ib| crate::matching::Match { a: ia, b: ib, distance: 0. })).collect();
                // 15% outliers.
                let n = matches.len();
                for m in matches.iter_mut().take(n * 15 / 100) { m.b = (m.b * 7 + 13) % data[&(b as u32 + 1)].len(); }
                pairs.push(Pair { a: a as u32 + 1, b: b as u32 + 1, proposal: String::new(), matches, seed_matches: None,
                    verification: crate::geometry::Verification { label: "valid_translation".into(), reason: String::new(), pose: None, inliers: vec![], trials: 0, median_parallax_degrees: 0. } });
            }
        }
        (sensor, data, pairs)
    }

    #[test]
    fn initialize_corrects_a_fallback_focal_and_reverifies_pairs() {
        let (sensor, data, mut pairs) = synthetic(971., 378.);
        let mut scene = crate::scene::Scene { schema_version: 1, kind: "pinhole".into(), image_root: ".".into(), mask_root: None,
            sensors: vec![sensor], frames: (1..=12).map(|id| crate::scene::Frame { id, order: id - 1, views: vec![] }).collect(),
            ring_layout: None, ring_pitch_deg: None };
        let event = initialize(&mut scene, &data, &mut pairs).unwrap().expect("eligible");
        assert_eq!(event["sensors"][0]["applied"], true);
        assert!((scene.sensors[0].params[0] / 971. - 1.).abs() < 0.05);
        assert_eq!(event["reverified_pairs"], pairs.len());
        assert!(pairs.iter().all(|p| p.verification.trials > 0));
        // A good prior is left to bundle adjustment.
        let (sensor, data, mut pairs) = synthetic(971., 1000.);
        scene.sensors = vec![sensor];
        let event = initialize(&mut scene, &data, &mut pairs).unwrap().expect("eligible");
        assert_eq!(event["sensors"][0]["applied"], false);
        assert_eq!(scene.sensors[0].params[0], 1000.);
        assert_eq!(event["reverified_pairs"], 0);
        // Fisheye lenses are calibrated elsewhere.
        scene.sensors[0].model = "OPENCV_FISHEYE".into();
        assert!(!ordinary_camera(&scene));
        assert!(initialize(&mut scene, &data, &mut pairs).unwrap().is_none());
    }

    #[test]
    fn recovers_true_focal_from_a_wrong_fallback_prior() {
        for prior in [378., 960., 2400.] {
            let (sensor, data, pairs) = synthetic(971., prior);
            let e = estimate(&sensor, &data, &pairs).expect("estimate");
            assert!((e.focal / 971. - 1.).abs() < 0.05, "prior {prior}: {e:?}");
            assert!(e.cost < e.prior_cost || (prior / 971. - 1.).abs() < 0.05);
        }
    }
}
