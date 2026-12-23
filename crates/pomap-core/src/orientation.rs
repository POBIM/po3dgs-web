// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap src/orientation.rs (f4d9086); see NOTICE.
//! Level (vertical direction) estimate for a registered model.
//!
//! Registration fixes the world only up to a rotation, so a model can come out
//! tilted. Two kinds of evidence point to the vertical:
//!
//! Camera orientations
//! * **Forward PCA** — cameras mostly look horizontally while turning around,
//!   so their optical axes lie near one plane. The eigenvector of the forward
//!   second moment `Σ f fᵀ` that stands apart from the other two is its normal:
//!   the smallest one for level views, the largest when every camera pitches the
//!   same way by more than ~35° (the axes then form a cone around the vertical).
//! * **Up-vector** — handheld and 360 cameras are held roughly upright, so the
//!   mean of the image-up vectors points up.
//! * **Hybrid** — both, weighted by their bootstrap spread.
//!
//! Scene structure
//! * **Plane** — the largest planes in the sparse points (sequential RANSAC with
//!   a threshold of 1% of the scene size, refined by PCA). Only planes level with
//!   the camera estimate (within 20°) count, so walls are not taken for floors;
//!   without a camera estimate the camera trajectory must lie along the plane.
//! * **Fusion** — plane, up-vector and forward PCA averaged by inverse variance;
//!   a candidate beyond 3σ (and 3°) of the rest is dropped. When only two remain
//!   and disagree, strong camera cues (all-round headings, consistent up vectors)
//!   win over the plane (sloped ground, ramp), otherwise the plane wins.
//!
//! Conventions (COLMAP/OpenCV): a pose is world→camera, `x = R X + t`, centre
//! `−Rᵀt`; the camera looks along +Z and image +Y points down, so in the world
//! `forward = Rᵀ(0,0,1)` and `up = Rᵀ(0,−1,0)`. A rig counts once per frame through
//! its body frame: the front lens for dual fisheye, the panorama frame for 360
//! (whose top row is −Y as well).
//!
//! Limits: the up/down sign comes from the cameras being upright on average (no
//! gravity or IMU); a floor height is reported only when a level plane lies
//! below the cameras, in model units (COLMAP scale is arbitrary). Spreads are
//! precision from resampling, not accuracy against a true vertical.

use crate::{model::Model, scene::Scene};
use anyhow::Result;
use nalgebra::{Matrix3, SymmetricEigen, UnitQuaternion, Vector3};
use serde::Serialize;

/// One registered camera's axes in world coordinates.
#[derive(Clone, Copy, Debug)]
pub struct CameraAxes {
    pub forward: Vector3<f64>,
    pub up: Vector3<f64>,
    pub weight: f64,
}

/// World axes of every registered capture, one per frame. A single-view frame is
/// its camera; a rig is its body frame, which POMap keeps upright like a camera:
/// the panorama frame for 360 cube rigs (whose own views may all be pitched, or
/// point straight up and down) and the front lens for dual fisheye (the back lens
/// repeats the same up with the opposite forward, adding nothing).
pub fn camera_axes(model: &Model, scene: &Scene) -> Result<Vec<CameraAxes>> {
    let mut axes = Vec::new();
    for frame in &scene.frames {
        let Some(pose) = model.poses.get(&frame.id) else { continue };
        let body_from_camera = match frame.views.as_slice() {
            [view] => scene.sensor(view.sensor_id)?.rotation()?,
            _ => UnitQuaternion::identity(),
        };
        // Pose maps world→body, so Rᵀ (the inverse) maps camera axes into the world.
        let world_from_camera = pose.rotation.inverse() * body_from_camera;
        axes.push(CameraAxes { forward: world_from_camera * Vector3::z(), up: world_from_camera * -Vector3::y(), weight: 1.0 });
    }
    Ok(axes)
}

/// One method's answer. `up` is a unit vector in model (world) coordinates.
#[derive(Clone, Debug, Serialize)]
pub struct Estimate {
    pub valid: bool,
    pub up: Option<[f64; 3]>,
    /// RMS angle of the bootstrap estimates around this one (degrees).
    pub spread_deg: Option<f64>,
    /// Why the method is not usable, when it is not.
    pub reason: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct PcaDetails {
    /// Eigenvalues of the weighted forward second moment, ascending.
    pub eigenvalues: [f64; 3],
    /// (λ1 − λ0) / λ2: how clearly the smallest axis stands apart (level views).
    pub low_gap: f64,
    /// (λ2 − λ1) / λ2: how clearly the largest axis stands apart (steep pitch).
    pub high_gap: f64,
    /// `plane` (smallest eigenvector) or `cone` (largest, steep common pitch).
    pub mode: Option<&'static str>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Diagnostics {
    /// Mean resultant length of the camera up vectors (1 = all identical).
    pub up_concentration: f64,
    /// Directions the cameras face around the vertical: 360 − largest gap.
    pub azimuth_coverage_deg: f64,
    pub pitch_median_deg: f64,
    pub pitch_abs_p90_deg: f64,
    pub roll_rms_deg: f64,
    /// Angle between the forward-PCA and up-vector estimates.
    pub methods_angle_deg: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Orientation {
    pub version: u32,
    pub cameras: usize,
    pub forward_pca: Estimate,
    pub forward_pca_details: PcaDetails,
    pub up_vector: Estimate,
    pub hybrid: Estimate,
    pub plane: Estimate,
    pub plane_details: Option<PlaneDetails>,
    pub fusion: Estimate,
    pub fusion_weights: Vec<FusionWeight>,
    /// A level plane below the cameras, when one is visible.
    pub floor: Option<Floor>,
    /// The method to use, if any is trustworthy.
    pub recommended: Option<&'static str>,
    /// `high`, `medium`, `low` or `unreliable`.
    pub confidence: &'static str,
    /// Quaternion (w, x, y, z) taking the recommended up to +Y with the least
    /// rotation (apply to positions; COLMAP's own up is −Y).
    pub rotation_to_y_up: Option<[f64; 4]>,
    /// The chosen vertical (unit, model coordinates), signed to point up.
    pub up: Option<[f64; 3]>,
    /// Weighted share of cameras whose image-up points along `up`.
    pub sign_support: Option<f64>,
    /// `camera_up` (consistent image-up vectors) or `majority` (a guess).
    pub sign_source: Option<&'static str>,
    /// Angle of the recommended up from each common convention (degrees).
    pub tilt_from_neg_y_deg: Option<f64>,
    pub tilt_from_pos_y_deg: Option<f64>,
    pub tilt_from_pos_z_deg: Option<f64>,
    pub diagnostics: Diagnostics,
    pub warnings: Vec<String>,
    pub limitations: Vec<&'static str>,
}

#[derive(Clone, Debug, Serialize)]
pub struct PlaneFit {
    pub normal: [f64; 3],
    /// Points `x` on the plane satisfy `normal·x = offset`.
    pub offset: f64,
    pub inliers: usize,
    /// Share of the sampled points.
    pub fraction: f64,
    /// RMS distance of the inliers from the plane (model units).
    pub thickness: f64,
    /// RMS extent of the inliers along the plane's two axes (model units).
    pub extent: [f64; 2],
    /// Point density within the inlier slab over the density in the slabs
    /// beside it (out to 3× the threshold); about 1 for a slice of clutter.
    pub contrast: f64,
    /// Axis angle (0–90°) between the normal and the camera estimate.
    pub angle_to_cameras_deg: Option<f64>,
    /// Share of cameras whose image-up lies within 45° of the normal (either sign).
    pub up_vote: f64,
    /// Share of cameras looking within ±30° of level against this normal.
    pub level_vote: f64,
    pub selected: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct PlaneDetails {
    pub points_used: usize,
    /// RANSAC inlier distance: 1% of the robust scene diameter (model units).
    pub threshold: f64,
    pub planes: Vec<PlaneFit>,
    /// How the level planes were chosen: `cameras` (within 20° of a precise
    /// camera cue), `votes` (most cameras vote for its normal), `trajectory`
    /// (cameras move along it) or `largest` (no cameras).
    pub selection: Option<&'static str>,
    /// Camera-centre spread along the largest plane's normal over the spread across it.
    pub trajectory_ratio: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct FusionWeight {
    pub method: &'static str,
    /// Share of the fused direction (0 when dropped).
    pub weight: f64,
    pub residual_deg: f64,
    /// Spread used for the weight, with floors and the narrow-heading allowance.
    pub sigma_deg: f64,
    pub dropped: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct Floor {
    /// Points `x` on the floor satisfy `up·x = offset`.
    pub offset: f64,
    /// Median camera height above it (model units, not metres).
    pub camera_height_median: f64,
    pub inliers: usize,
}

const BOOTSTRAP: usize = 200;
/// An eigen-gap below this cannot single out an axis.
const MIN_GAP: f64 = 0.02;
/// Smallest cone opening, as λ0 + λ1 = sin² of the half-angle (≈ 13°).
const MIN_CONE: f64 = 0.05;
/// A cone's axis stands well apart: a common pitch of ≥ ~40° gives ≥ 0.5,
/// while scattered directions give ~0.1.
const MIN_CONE_GAP: f64 = 0.3;
/// Up vectors this scattered (≈ ±60°) do not define an up direction.
const MIN_UP_CONCENTRATION: f64 = 0.5;
/// Floor on a method's spread so a perfectly consistent rig cannot take all weight.
const SPREAD_FLOOR_DEG: f64 = 0.05;

pub fn estimate(model: &Model, scene: &Scene) -> Result<Orientation> {
    let axes = camera_axes(model, scene)?;
    let points: Vec<Vector3<f64>> = model.points.iter().map(|p| p.xyz).collect();
    let centers: Vec<Vector3<f64>> = model.poses.values().map(|p| p.center()).collect();
    Ok(with_structure(estimate_axes(&axes), &axes, &points, &centers))
}

/// Prints the estimate as `{"stage":"orientation","registered","detail"}` while
/// cameras are being placed, so the desktop can level its live view. At most
/// once per `LIVE_EVERY` and from 5 cameras on: an estimate costs well under a
/// second, mapping keeps going between them.
#[derive(Default)]
pub struct LiveReporter {
    last: Option<web_time::Instant>,
}

const LIVE_EVERY: std::time::Duration = std::time::Duration::from_secs(10);

impl LiveReporter {
    pub fn report(&mut self, model: &Model, scene: &Scene) {
        if model.poses.len() < 5 || self.last.is_some_and(|t| t.elapsed() < LIVE_EVERY) {
            return;
        }
        self.last = Some(web_time::Instant::now());
        if let Ok(o) = estimate(model, scene) {
            eprintln!("{}", serde_json::json!({"stage":"orientation","registered":model.poses.len(),"detail":o}));
        }
    }
}

/// The weighted forward second moment, eigenvalues ascending with vectors.
fn forward_moment(axes: &[CameraAxes], idx: &[usize]) -> ([f64; 3], [Vector3<f64>; 3]) {
    let mut m = Matrix3::zeros();
    let mut total = 0.0;
    for &i in idx {
        let a = &axes[i];
        m += a.forward * a.forward.transpose() * a.weight;
        total += a.weight;
    }
    let e = SymmetricEigen::new(m / total.max(1e-12));
    let mut order = [0usize, 1, 2];
    order.sort_by(|&x, &y| e.eigenvalues[x].total_cmp(&e.eigenvalues[y]));
    (order.map(|k| e.eigenvalues[k].max(0.0)), order.map(|k| e.eigenvectors.column(k).into_owned()))
}

/// Forward-PCA axis: the eigenvector that stands apart, nearest `hint` when both
/// ends do; sign follows `hint` (else unchanged).
fn pca_axis(values: &[f64; 3], vectors: &[Vector3<f64>; 3], hint: Option<&Vector3<f64>>) -> Option<(Vector3<f64>, &'static str)> {
    let top = values[2].max(1e-12);
    let low_gap = (values[1] - values[0]) / top;
    let high_gap = (values[2] - values[1]) / top;
    let mut candidates = Vec::new();
    // A plane needs flatness too: isotropic directions can still show a gap.
    if low_gap >= MIN_GAP && values[0] <= 0.5 * values[1] {
        candidates.push((vectors[0], "plane"));
    }
    // A cone needs a real opening and headings all round (the two small axes
    // alike); a bundle of similar directions has a large axis too, its mean.
    if high_gap >= MIN_CONE_GAP && values[0] + values[1] >= MIN_CONE && values[0] >= 0.3 * values[1] {
        candidates.push((vectors[2], "cone"));
    }
    let (mut axis, mode) = match hint {
        Some(h) => candidates.into_iter().max_by(|a, b| a.0.dot(h).abs().total_cmp(&b.0.dot(h).abs()))?,
        // Without an up cue, level views are by far the common case.
        None => candidates.into_iter().next()?,
    };
    if let Some(h) = hint
        && axis.dot(h) < 0.0
    {
        axis = -axis;
    }
    Some((axis, mode))
}

fn mean_up(axes: &[CameraAxes], idx: &[usize]) -> (Vector3<f64>, f64) {
    let (mut sum, mut total) = (Vector3::zeros(), 0.0);
    for &i in idx {
        sum += axes[i].up * axes[i].weight;
        total += axes[i].weight;
    }
    let concentration = sum.norm() / total.max(1e-12);
    (sum.normalize(), concentration)
}

fn combine(p: &Vector3<f64>, u: &Vector3<f64>, wp: f64, wu: f64) -> Vector3<f64> {
    let p = if p.dot(u) < 0.0 { -p } else { *p };
    (p * wp + u * wu).normalize()
}

fn angle_deg(a: &Vector3<f64>, b: &Vector3<f64>) -> f64 {
    a.dot(b).clamp(-1.0, 1.0).acos().to_degrees()
}

/// Deterministic xorshift for reproducible bootstrap samples.
struct Rng(u64);
impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

pub fn estimate_axes(axes: &[CameraAxes]) -> Orientation {
    let n = axes.len();
    let all: Vec<usize> = (0..n).collect();
    let limitations = vec![
        "up/down sign assumes the cameras are upright on average (no gravity or IMU)",
        "floor height only when a level plane is visible below the cameras, in model units",
        "a plane is assumed level; sloped ground or ramps tilt it",
        "spread_deg is precision from resampling, not accuracy against a true vertical",
    ];
    let invalid = |reason: &str| Estimate { valid: false, up: None, spread_deg: None, reason: Some(reason.into()) };
    if n < 3 {
        let details = PcaDetails { eigenvalues: [0.0; 3], low_gap: 0.0, high_gap: 0.0, mode: None };
        let diagnostics = Diagnostics { up_concentration: 0.0, azimuth_coverage_deg: 0.0, pitch_median_deg: 0.0, pitch_abs_p90_deg: 0.0, roll_rms_deg: 0.0, methods_angle_deg: None };
        return Orientation {
            version: 2,
            cameras: n,
            forward_pca: invalid("fewer than 3 registered cameras"),
            forward_pca_details: details,
            up_vector: invalid("fewer than 3 registered cameras"),
            hybrid: invalid("fewer than 3 registered cameras"),
            plane: invalid("not evaluated"),
            plane_details: None,
            fusion: invalid("not evaluated"),
            fusion_weights: Vec::new(),
            floor: None,
            recommended: None,
            confidence: "unreliable",
            rotation_to_y_up: None,
            up: None,
            sign_support: None,
            sign_source: None,
            tilt_from_neg_y_deg: None,
            tilt_from_pos_y_deg: None,
            tilt_from_pos_z_deg: None,
            diagnostics,
            warnings: vec!["too few cameras to estimate the level".into()],
            limitations,
        };
    }

    let (u, concentration) = mean_up(axes, &all);
    let up_ok = concentration >= MIN_UP_CONCENTRATION;
    let hint = up_ok.then_some(&u);
    let (values, vectors) = forward_moment(axes, &all);
    let pca = pca_axis(&values, &vectors, hint);
    let top = values[2].max(1e-12);
    let details = PcaDetails {
        eigenvalues: values,
        low_gap: (values[1] - values[0]) / top,
        high_gap: (values[2] - values[1]) / top,
        mode: pca.map(|p| p.1),
    };

    // Bootstrap: resample cameras, re-estimate, measure the spread around the full answer.
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ n as u64);
    let (mut sp, mut su, mut np, mut nu) = (0.0, 0.0, 0usize, 0usize);
    let mut samples = Vec::with_capacity(BOOTSTRAP);
    for _ in 0..BOOTSTRAP {
        let idx: Vec<usize> = (0..n).map(|_| rng.below(n)).collect();
        let (bu, _) = mean_up(axes, &idx);
        su += angle_deg(&bu, &u).powi(2);
        nu += 1;
        let (_, bvec) = forward_moment(axes, &idx);
        let bp = pca.map(|(p, mode)| {
            // Keep the full-data mode; a resample that would switch counts as a large error.
            let axis = if mode == "plane" { bvec[0] } else { bvec[2] };
            if axis.dot(&p) < 0.0 { -axis } else { axis }
        });
        if let (Some(bp), Some((p, _))) = (bp, pca) {
            sp += angle_deg(&bp, &p).powi(2);
            np += 1;
        }
        samples.push((bp, bu));
    }
    let spread_u = (su / nu.max(1) as f64).sqrt();
    let spread_p = (sp / np.max(1) as f64).sqrt();

    let mut warnings = Vec::new();
    let up_estimate = if up_ok {
        Estimate { valid: true, up: Some(u.into()), spread_deg: Some(spread_u), reason: None }
    } else {
        warnings.push(format!("camera up vectors disagree (concentration {concentration:.2}); cameras may be rolled or upside down"));
        invalid("camera up vectors are too scattered")
    };
    let pca_estimate = match pca {
        Some((p, _)) => Estimate { valid: true, up: Some(p.into()), spread_deg: Some(spread_p), reason: None },
        None => {
            warnings.push("camera headings do not single out a plane (eigen-gap too small): too few directions or too similar".into());
            invalid("eigen-gap too small to single out an axis")
        }
    };

    // Diagnostics around the best available vertical.
    let reference = match (pca, up_ok) {
        (Some((p, _)), true) => combine(&p, &u, 1.0, 1.0),
        (Some((p, _)), false) => p,
        (None, _) => u,
    };
    let diagnostics = diagnostics(axes, &reference, concentration, pca.map(|(p, _)| angle_deg(&p, &u)).filter(|_| up_ok));

    // Hybrid: inverse-variance weights from each method's bootstrap spread.
    let hybrid_axis = match (pca, up_ok) {
        (Some((p, _)), true) => {
            let wp = 1.0 / (spread_p.max(SPREAD_FLOOR_DEG)).powi(2);
            let wu = 1.0 / (spread_u.max(SPREAD_FLOOR_DEG)).powi(2);
            let h = combine(&p, &u, wp, wu);
            let mut s = 0.0;
            for (bp, bu) in &samples {
                let b = bp.map_or(*bu, |bp| combine(&bp, bu, wp, wu));
                s += angle_deg(&b, &h).powi(2);
            }
            Some((h, (s / samples.len() as f64).sqrt()))
        }
        _ => None,
    };
    let hybrid_estimate = match hybrid_axis {
        Some((h, s)) => Estimate { valid: true, up: Some(h.into()), spread_deg: Some(s), reason: None },
        None => invalid("needs both forward PCA and up-vector"),
    };

    // Disagreement beyond what resampling explains points at a bias (common pitch
    // with narrow headings biases the up mean; mixed scenes bias the PCA).
    let disagreement = diagnostics.methods_angle_deg.filter(|&a| a > 5f64.max(3.0 * spread_p.hypot(spread_u)));
    if let Some(a) = disagreement {
        warnings.push(format!("forward PCA and up-vector disagree by {a:.1}°; check pitch and heading coverage"));
    }
    if diagnostics.azimuth_coverage_deg < 90.0 {
        warnings.push(format!(
            "cameras face only {:.0}° of directions; the up-vector is biased by any common pitch and forward PCA is weak",
            diagnostics.azimuth_coverage_deg
        ));
    }
    if details.mode == Some("cone") {
        warnings.push("cameras share a steep pitch; forward PCA used the largest (cone) axis".into());
    }

    let (recommended, chosen, spread) = match (&hybrid_axis, pca, up_ok) {
        // Agreeing methods: the most precise of the three. With pitched cameras
        // the PCA and up errors are correlated, so the hybrid need not win.
        (Some((h, sh)), Some((p, _)), true) if disagreement.is_none() => {
            [(Some("hybrid"), Some(*h), *sh), (Some("forward_pca"), Some(p), spread_p), (Some("up_vector"), Some(u), spread_u)]
                .into_iter()
                .min_by(|a, b| a.2.total_cmp(&b.2))
                .unwrap()
        }
        // On disagreement trust PCA only with wide headings and the smaller spread, else the up mean.
        (_, Some((p, _)), true) if diagnostics.azimuth_coverage_deg >= 180.0 && spread_p < spread_u => (Some("forward_pca"), Some(p), spread_p),
        (_, _, true) => (Some("up_vector"), Some(u), spread_u),
        (_, Some((p, _)), false) => (Some("forward_pca"), Some(p), spread_p),
        _ => (None, None, f64::INFINITY),
    };
    // Sign: the share of cameras whose image-up leans the chosen way. Without a
    // consistent up vector, the majority picks the sign and it stays a guess.
    let mut chosen = chosen;
    let mut sign_support = chosen.map(|c| sign_support(axes, &c));
    if let (Some(c), Some(share)) = (chosen.as_mut(), sign_support.as_mut())
        && *share < 0.5
    {
        *c = -*c;
        *share = 1.0 - *share;
    }
    // Report every method with the chosen sign.
    let mut pca_estimate = pca_estimate;
    let mut hybrid_estimate = hybrid_estimate;
    if let Some(c) = chosen {
        for e in [&mut pca_estimate, &mut hybrid_estimate] {
            if let Some(v) = e.up.as_mut()
                && Vector3::from(*v).dot(&c) < 0.0
            {
                *v = v.map(|x| -x);
            }
        }
    }
    if chosen.is_some() && !up_ok {
        warnings.push(format!(
            "up/down sign is a guess: {:.0}% of cameras lean the chosen way; flip it if the model shows upside down",
            sign_support.unwrap_or(0.0) * 100.0
        ));
    }
    // Precision alone cannot reveal a common pitch on narrow headings (both cues
    // tilt together), so coverage caps the confidence.
    let coverage = diagnostics.azimuth_coverage_deg;
    let confidence = match chosen {
        None => "unreliable",
        Some(_) if disagreement.is_some() || !up_ok || coverage < 90.0 || spread > 4.0 => "low",
        Some(_) if spread <= 1.5 && coverage >= 180.0 => "high",
        Some(_) => "medium",
    };
    let rotation_to_y_up = chosen.map(|c| {
        let q = UnitQuaternion::rotation_between(&c, &Vector3::y()).unwrap_or_else(|| {
            // Exactly −Y: half turn about X.
            UnitQuaternion::from_axis_angle(&Vector3::x_axis(), std::f64::consts::PI)
        });
        [q.w, q.i, q.j, q.k]
    });
    Orientation {
        version: 2,
        cameras: n,
        forward_pca: pca_estimate,
        forward_pca_details: details,
        up_vector: up_estimate,
        hybrid: hybrid_estimate,
        plane: invalid("not evaluated"),
        plane_details: None,
        fusion: invalid("not evaluated"),
        fusion_weights: Vec::new(),
        floor: None,
        recommended,
        confidence,
        rotation_to_y_up,
        up: chosen.map(Into::into),
        sign_support,
        sign_source: chosen.map(|_| if up_ok { "camera_up" } else { "majority" }),
        tilt_from_neg_y_deg: chosen.map(|c| angle_deg(&c, &-Vector3::y())),
        tilt_from_pos_y_deg: chosen.map(|c| angle_deg(&c, &Vector3::y())),
        tilt_from_pos_z_deg: chosen.map(|c| angle_deg(&c, &Vector3::z())),
        diagnostics,
        warnings,
        limitations,
    }
}

fn sign_support(axes: &[CameraAxes], up: &Vector3<f64>) -> f64 {
    let total: f64 = axes.iter().map(|a| a.weight).sum();
    axes.iter().filter(|a| a.up.dot(up) > 0.0).map(|a| a.weight).sum::<f64>() / total.max(1e-12)
}

fn diagnostics(axes: &[CameraAxes], up: &Vector3<f64>, concentration: f64, methods_angle_deg: Option<f64>) -> Diagnostics {
    let mut pitches: Vec<f64> = axes.iter().map(|a| a.forward.dot(up).clamp(-1.0, 1.0).asin().to_degrees()).collect();
    pitches.sort_by(f64::total_cmp);
    let mut abs: Vec<f64> = pitches.iter().map(|p| p.abs()).collect();
    abs.sort_by(f64::total_cmp);
    let pick = |v: &[f64], q: f64| if v.is_empty() { 0.0 } else { v[((v.len() - 1) as f64 * q).round() as usize] };
    // Heading around the vertical, for cameras not looking straight up/down.
    let e1 = up.cross(&if up.x.abs() < 0.9 { Vector3::x() } else { Vector3::z() }).normalize();
    let e2 = up.cross(&e1);
    let mut azimuths: Vec<f64> = axes
        .iter()
        .filter_map(|a| {
            let h = a.forward - up * a.forward.dot(up);
            (h.norm() > 0.1).then(|| h.dot(&e2).atan2(h.dot(&e1)).to_degrees())
        })
        .collect();
    azimuths.sort_by(f64::total_cmp);
    let coverage = if azimuths.len() < 2 {
        0.0
    } else {
        let mut gap: f64 = 360.0 - (azimuths[azimuths.len() - 1] - azimuths[0]);
        for w in azimuths.windows(2) {
            gap = gap.max(w[1] - w[0]);
        }
        360.0 - gap
    };
    // Roll: angle between the image up and the vertical seen in the image plane.
    let rolls: Vec<f64> = axes
        .iter()
        .filter_map(|a| {
            let seen = up - a.forward * up.dot(&a.forward);
            (seen.norm() > 0.1).then(|| angle_deg(&a.up, &seen.normalize()))
        })
        .collect();
    let roll_rms = if rolls.is_empty() { 0.0 } else { (rolls.iter().map(|r| r * r).sum::<f64>() / rolls.len() as f64).sqrt() };
    Diagnostics {
        up_concentration: concentration,
        azimuth_coverage_deg: coverage,
        pitch_median_deg: pick(&pitches, 0.5),
        pitch_abs_p90_deg: pick(&abs, 0.9),
        roll_rms_deg: roll_rms,
        methods_angle_deg,
    }
}

/// Points sampled for plane fitting.
const PLANE_SAMPLE: usize = 40_000;
const PLANE_PROBE: usize = 4_000;
const RANSAC_ITERS: usize = 600;
const MAX_PLANES: usize = 4;
/// A plane needs this share of the sampled points (and at least 200).
const MIN_PLANE_FRACTION: f64 = 0.03;
/// Planes within this axis angle of a precise camera cue count as level.
const LEVEL_GATE_DEG: f64 = 20.0;
/// A camera cue this precise (bootstrap spread) may gate the planes.
const PRECISE_DEG: f64 = 3.0;
/// A plane counts as level when the up and level votes for its normal add up
/// to this, with some up vote: a corridor wall is level for every forward but
/// upright cameras never point their image-up at it.
const LEVEL_VOTE: f64 = 0.75;
const MIN_UP_VOTE: f64 = 0.2;
/// A real surface packs points this much denser than the space beside it.
const MIN_CONTRAST: f64 = 3.0;
/// Camera trajectory along a plane: spread across it below this ratio.
const TRAJECTORY_RATIO: f64 = 0.3;
/// Fewer cameras than this never make a confident level.
const MIN_CONFIDENT_CAMERAS: usize = 12;
/// Floors on spreads: real floors are rarely level to better than this.
const PLANE_FLOOR_DEG: f64 = 0.5;
const CAMERA_FLOOR_DEG: f64 = 0.3;

/// Centroid, eigenvalues (ascending) and eigenvectors of a point set.
fn point_pca<'a>(points: impl Iterator<Item = &'a Vector3<f64>>) -> (Vector3<f64>, [f64; 3], [Vector3<f64>; 3]) {
    let points: Vec<&Vector3<f64>> = points.collect();
    let n = points.len().max(1) as f64;
    let c = points.iter().fold(Vector3::zeros(), |a, p| a + *p) / n;
    let m = points.iter().fold(Matrix3::zeros(), |a, p| a + (*p - c) * (*p - c).transpose()) / n;
    let e = SymmetricEigen::new(m);
    let mut order = [0usize, 1, 2];
    order.sort_by(|&x, &y| e.eigenvalues[x].total_cmp(&e.eigenvalues[y]));
    (c, order.map(|k| e.eigenvalues[k].max(0.0)), order.map(|k| e.eigenvectors.column(k).into_owned()))
}

/// Up to `MAX_PLANES` planes by sequential RANSAC, each refined by PCA of its
/// inliers. Returns the inlier threshold and each plane with its inlier indices.
fn fit_planes(points: &[Vector3<f64>], rng: &mut Rng) -> (f64, Vec<(PlaneFit, Vec<usize>)>) {
    let n = points.len();
    let median = |k: usize| {
        let mut v: Vec<f64> = points.iter().map(|p| p[k]).collect();
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let center = Vector3::new(median(0), median(1), median(2));
    let mut dist: Vec<f64> = points.iter().map(|p| (p - center).norm()).collect();
    dist.sort_by(f64::total_cmp);
    let threshold = 0.01 * 2.0 * dist[((n - 1) as f64 * 0.9) as usize];
    let mut remaining: Vec<usize> = (0..n).collect();
    let mut planes = Vec::new();
    let min_inliers = 200usize.max((MIN_PLANE_FRACTION * n as f64) as usize);
    while planes.len() < MAX_PLANES && remaining.len() >= min_inliers && threshold > 0.0 {
        let probe: Vec<usize> = (0..PLANE_PROBE.min(remaining.len())).map(|_| remaining[rng.below(remaining.len())]).collect();
        let mut best: Option<(usize, Vector3<f64>, Vector3<f64>)> = None;
        for _ in 0..RANSAC_ITERS {
            let [a, b, c] = [0; 3].map(|_| points[remaining[rng.below(remaining.len())]]);
            let normal = (b - a).cross(&(c - a));
            if normal.norm() <= threshold * threshold * 1e-3 {
                continue;
            }
            let normal = normal.normalize();
            let count = probe.iter().filter(|&&i| (points[i] - a).dot(&normal).abs() < threshold).count();
            if best.as_ref().is_none_or(|b| count > b.0) {
                best = Some((count, normal, a));
            }
        }
        let Some((_, mut normal, mut origin)) = best else { break };
        let mut inliers = Vec::new();
        let mut shape = ([0.0; 3], [Vector3::zeros(); 3]);
        for _ in 0..2 {
            inliers = remaining.iter().copied().filter(|&i| (points[i] - origin).dot(&normal).abs() < threshold).collect();
            if inliers.len() < 3 {
                break;
            }
            let (c, values, vectors) = point_pca(inliers.iter().map(|&i| &points[i]));
            (origin, normal, shape) = (c, vectors[0], (values, vectors));
        }
        if inliers.len() < min_inliers {
            break;
        }
        let beside = remaining
            .iter()
            .filter(|&&i| {
                let d = (points[i] - origin).dot(&normal).abs();
                d >= threshold && d < 3.0 * threshold
            })
            .count();
        let fit = PlaneFit {
            normal: normal.into(),
            offset: normal.dot(&origin),
            inliers: inliers.len(),
            fraction: inliers.len() as f64 / n as f64,
            thickness: shape.0[0].sqrt(),
            extent: [shape.0[2].sqrt(), shape.0[1].sqrt()],
            // Slab widths 2t and 4t.
            contrast: 2.0 * inliers.len() as f64 / beside.max(1) as f64,
            angle_to_cameras_deg: None,
            up_vote: 0.0,
            level_vote: 0.0,
            selected: false,
        };
        let taken: std::collections::HashSet<usize> = inliers.iter().copied().collect();
        remaining.retain(|i| !taken.contains(i));
        planes.push((fit, inliers));
    }
    (threshold, planes)
}

/// Axis angle in degrees (0–90°): the angle between two lines.
fn axis_angle_deg(a: &Vector3<f64>, b: &Vector3<f64>) -> f64 {
    a.dot(b).abs().clamp(0.0, 1.0).acos().to_degrees()
}

fn signed_like(v: Vector3<f64>, reference: &Vector3<f64>) -> Vector3<f64> {
    if v.dot(reference) < 0.0 { -v } else { v }
}

/// Inlier-weighted mean of plane normals, signed like `reference`.
fn mean_normal(planes: &[(Vector3<f64>, f64)], reference: &Vector3<f64>) -> Vector3<f64> {
    planes.iter().fold(Vector3::zeros(), |a, (n, w)| a + signed_like(*n, reference) * *w).normalize()
}

/// Per-camera votes for `n` as the vertical: the share whose image-up lies
/// within 45° of ±n (the larger sign) and the share looking within ±30° of
/// level. Counted per camera, so a share of wild cameras cannot drag them.
fn camera_votes(axes: &[CameraAxes], n: &Vector3<f64>) -> (f64, f64) {
    let total: f64 = axes.iter().map(|a| a.weight).sum();
    if total <= 0.0 {
        return (0.0, 0.0);
    }
    let share = |f: &dyn Fn(&CameraAxes) -> bool| axes.iter().filter(|a| f(a)).map(|a| a.weight).sum::<f64>() / total;
    let cos45 = std::f64::consts::FRAC_1_SQRT_2;
    let up = share(&|a| a.up.dot(n) > cos45).max(share(&|a| a.up.dot(n) < -cos45));
    (up, share(&|a| a.forward.dot(n).abs() < 0.5))
}

/// Adds the plane and fusion estimates to a camera-only estimate and re-chooses
/// the recommendation.
pub fn with_structure(mut o: Orientation, axes: &[CameraAxes], points: &[Vector3<f64>], centers: &[Vector3<f64>]) -> Orientation {
    let invalid = |reason: &str| Estimate { valid: false, up: None, spread_deg: None, reason: Some(reason.into()) };
    let camera_up = o.up.map(Vector3::from);
    let mut rng = Rng(0xD1B5_4A32_D192_ED03 ^ points.len() as u64);
    let sample: Vec<Vector3<f64>> = if points.len() > PLANE_SAMPLE {
        (0..PLANE_SAMPLE).map(|_| points[rng.below(points.len())]).collect()
    } else {
        points.to_vec()
    };
    if sample.len() < 200 {
        o.plane = invalid("fewer than 200 sparse points");
        o.fusion = invalid("needs a plane");
        return o;
    }
    let (threshold, mut planes) = fit_planes(&sample, &mut rng);
    let clutter = planes.iter().filter(|p| p.0.contrast < MIN_CONTRAST).count();
    planes.retain(|p| p.0.contrast >= MIN_CONTRAST);
    for (fit, _) in &mut planes {
        let n = Vector3::from(fit.normal);
        fit.angle_to_cameras_deg = camera_up.map(|c| axis_angle_deg(&n, &c));
        (fit.up_vote, fit.level_vote) = camera_votes(axes, &n);
    }
    // Camera centres spread little along a floor's normal on walk-throughs.
    let trajectory_ratio = planes.first().filter(|_| centers.len() >= 3).map(|(fit, _)| {
        let n = Vector3::from(fit.normal);
        let (_, values, vectors) = point_pca(centers.iter());
        let along: f64 = (0..3).map(|k| values[k] * vectors[k].dot(&n).powi(2)).sum();
        let across = values[2].max(1e-12);
        (along / across).sqrt()
    });
    // Level planes. A precise, well-conditioned camera cue gates them (within
    // 20°): it keeps the fine heading information that per-camera votes round
    // off. Without one, the plane most cameras vote for (ties to more inliers);
    // else the largest when the cameras travel along it; else, with no cameras
    // at all, the largest unsupported (a wall cannot be ruled out).
    let coverage = o.diagnostics.azimuth_coverage_deg;
    let precise = |e: &Estimate, min_coverage: f64| e.valid && e.spread_deg.is_some_and(|s| s <= PRECISE_DEG) && coverage >= min_coverage;
    let gate = [(&o.hybrid, 90.0), (&o.forward_pca, 180.0), (&o.up_vector, 90.0)]
        .into_iter()
        .find(|(e, c)| precise(e, *c))
        .and_then(|(e, _)| e.up.map(Vector3::from));
    let score = |f: &PlaneFit| f.up_vote + f.level_vote + 0.1 * f.fraction;
    let (selection, chosen): (Option<&'static str>, Vec<usize>) = if let Some(g) = gate {
        let main = (0..planes.len())
            .filter(|&k| axis_angle_deg(&Vector3::from(planes[k].0.normal), &g) <= LEVEL_GATE_DEG)
            .max_by_key(|&k| planes[k].0.inliers);
        (main.map(|_| "cameras"), main.into_iter().collect())
    } else {
        // Both votes add up: walls along a corridor are level for the forwards
        // too, but upright cameras do not point their image-up at them.
        let voted = (0..planes.len())
            .filter(|&k| planes[k].0.up_vote >= MIN_UP_VOTE && planes[k].0.up_vote + planes[k].0.level_vote >= LEVEL_VOTE)
            .max_by(|&a, &b| score(&planes[a].0).total_cmp(&score(&planes[b].0)));
        match voted {
            Some(k) => (Some("votes"), vec![k]),
            None if planes.is_empty() => (None, vec![]),
            None if trajectory_ratio.is_some_and(|r| r < TRAJECTORY_RATIO) => (Some("trajectory"), vec![0]),
            None if axes.len() < 3 => (Some("largest"), vec![0]),
            None => (None, vec![]),
        }
    };
    // Add the planes parallel to it (floor, ceiling, table tops).
    let chosen: Vec<usize> = match chosen.first() {
        Some(&main) => {
            let m = Vector3::from(planes[main].0.normal);
            (0..planes.len()).filter(|&k| axis_angle_deg(&Vector3::from(planes[k].0.normal), &m) <= 10.0).collect()
        }
        None => chosen,
    };
    let reference = camera_up.unwrap_or_else(|| planes.first().map_or(Vector3::y(), |p| Vector3::from(p.0.normal)));
    for &k in &chosen {
        planes[k].0.selected = true;
    }
    let weighted: Vec<(Vector3<f64>, f64)> = chosen.iter().map(|&k| (Vector3::from(planes[k].0.normal), planes[k].0.inliers as f64)).collect();
    let plane_axis = (!weighted.is_empty()).then(|| mean_normal(&weighted, &reference));
    let plane_spread = plane_axis.map(|axis| {
        // Bootstrap the inliers of each chosen plane; parallel planes that differ
        // (sloped patches) widen it too.
        let mut s = 0.0;
        for _ in 0..60 {
            let normals: Vec<(Vector3<f64>, f64)> = chosen
                .iter()
                .map(|&k| {
                    let inl = &planes[k].1;
                    let pts: Vec<Vector3<f64>> = (0..inl.len().min(2000)).map(|_| sample[inl[rng.below(inl.len())]]).collect();
                    (point_pca(pts.iter()).2[0], planes[k].0.inliers as f64)
                })
                .collect();
            s += angle_deg(&mean_normal(&normals, &axis), &axis).powi(2);
        }
        let total: f64 = weighted.iter().map(|w| w.1).sum();
        let between = (weighted.iter().map(|(n, w)| w * axis_angle_deg(n, &axis).powi(2)).sum::<f64>() / total).sqrt();
        (s / 60.0).sqrt().max(between).max(PLANE_FLOOR_DEG)
    });
    o.plane = match (plane_axis, selection) {
        (Some(p), Some(_)) => Estimate { valid: true, up: Some(p.into()), spread_deg: plane_spread, reason: None },
        _ if planes.is_empty() && clutter > 0 => invalid("no plane stands out from the clutter of sparse points"),
        _ if planes.is_empty() => invalid("no plane holds 3% of the sparse points"),
        _ => invalid("no large plane is level for most cameras (no visible floor?)"),
    };
    if selection == Some("largest") {
        o.warnings.push("the level plane is only the largest plane: camera cues are unusable and the cameras do not move along it, so it may be a wall".into());
    }
    o.plane_details = Some(PlaneDetails {
        points_used: sample.len(),
        threshold,
        planes: planes.iter().map(|p| p.0.clone()).collect(),
        selection,
        trajectory_ratio,
    });
    fuse(&mut o, axes, plane_axis.zip(plane_spread).zip(selection));
    // Floor: the largest chosen plane below most cameras.
    if let Some(up) = o.up.map(Vector3::from) {
        o.floor = chosen
            .iter()
            .filter_map(|&k| {
                let fit = &planes[k].0;
                let point_on = Vector3::from(fit.normal) * fit.offset;
                let mut h: Vec<f64> = centers.iter().map(|c| (c - point_on).dot(&up)).collect();
                h.sort_by(f64::total_cmp);
                let median = *h.get(h.len() / 2)?;
                (median > 0.0 && axis_angle_deg(&Vector3::from(fit.normal), &up) <= 10.0)
                    .then(|| Floor { offset: up.dot(&point_on), camera_height_median: median, inliers: fit.inliers })
            })
            .max_by_key(|f| f.inliers);
    }
    o
}

/// Robust fusion of plane, up-vector and forward PCA; re-chooses the
/// recommendation, sign and confidence when a plane takes part.
fn fuse(o: &mut Orientation, axes: &[CameraAxes], plane: Option<((Vector3<f64>, f64), &'static str)>) {
    let coverage = o.diagnostics.azimuth_coverage_deg;
    // A common pitch on narrow headings tilts both camera cues alike; resampling
    // cannot see it, so their spread gets an allowance.
    let allowance = if coverage < 90.0 { 10.0 } else if coverage < 180.0 { 3.0 } else { 0.0 };
    let reference = o.up.map(Vector3::from).or(plane.map(|p| p.0.0));
    let (Some(reference), Some(_)) = (reference, plane) else {
        o.fusion = Estimate { valid: false, up: None, spread_deg: None, reason: Some("needs a level plane".into()) };
        return;
    };
    let mut cands: Vec<(&'static str, Vector3<f64>, f64)> = Vec::new();
    if let Some(((p, s), _)) = plane {
        cands.push(("plane", signed_like(p, &reference), s.max(PLANE_FLOOR_DEG)));
    }
    for (name, e) in [("up_vector", &o.up_vector), ("forward_pca", &o.forward_pca)] {
        if let (true, Some(v), Some(s)) = (e.valid, e.up, e.spread_deg) {
            cands.push((name, signed_like(Vector3::from(v), &reference), s.max(CAMERA_FLOOR_DEG) + allowance));
        }
    }
    // Cameras outvote a plane only when both cues agree closely, all round.
    let strong_cameras = o.up_vector.valid
        && o.forward_pca.valid
        && coverage >= 180.0
        && o.diagnostics.methods_angle_deg.is_some_and(|a| a <= 5.0)
        && o.hybrid.spread_deg.is_some_and(|s| s <= 2.0);
    let mean = |keep: &[bool]| -> Vector3<f64> {
        cands.iter().zip(keep).filter(|(_, k)| **k).fold(Vector3::zeros(), |a, ((_, v, s), _)| a + v / (s * s)).normalize()
    };
    let mut keep = vec![true; cands.len()];
    let mut conflict = None;
    loop {
        let alive = keep.iter().filter(|k| **k).count();
        if alive < 2 {
            break;
        }
        let v = mean(&keep);
        // The worst candidate by residual over its own allowance.
        let worst = (0..cands.len())
            .filter(|&i| keep[i])
            .map(|i| (i, angle_deg(&cands[i].1, &v), (3.0 * cands[i].2).max(3.0)))
            .filter(|(_, r, limit)| r > limit)
            .max_by(|a, b| (a.1 / a.2).total_cmp(&(b.1 / b.2)));
        let Some((i, _, _)) = worst else { break };
        if alive == 2 {
            // Two left and apart: strong cameras beat the plane, else the plane wins.
            let pair: Vec<usize> = (0..cands.len()).filter(|&k| keep[k]).collect();
            let angle = angle_deg(&cands[pair[0]].1, &cands[pair[1]].1);
            let drop = match pair.iter().position(|&k| cands[k].0 == "plane") {
                Some(pos) if strong_cameras => pair[pos],
                Some(pos) => pair[1 - pos],
                None => i,
            };
            conflict = Some((cands[pair[0]].0, cands[pair[1]].0, angle));
            keep[drop] = false;
            break;
        }
        keep[i] = false;
    }
    let fused = mean(&keep);
    let total: f64 = cands.iter().zip(&keep).filter(|(_, k)| **k).map(|((_, _, s), _)| 1.0 / (s * s)).sum();
    o.fusion_weights = cands
        .iter()
        .zip(&keep)
        .map(|((name, v, s), k)| FusionWeight {
            method: name,
            weight: if *k { 1.0 / (s * s) / total } else { 0.0 },
            residual_deg: angle_deg(v, &fused),
            sigma_deg: *s,
            dropped: !k,
        })
        .collect();
    let kept: Vec<&str> = o.fusion_weights.iter().filter(|w| !w.dropped).map(|w| w.method).collect();
    let fused_spread = (1.0 / total.sqrt()).max(
        o.fusion_weights.iter().filter(|w| !w.dropped).map(|w| w.weight * w.residual_deg.powi(2)).sum::<f64>().sqrt(),
    );
    if let Some((a, b, angle)) = conflict {
        o.warnings.push(format!("{a} and {b} disagree by {angle:.1}°: sloped ground, a ramp or a plane that is not the floor"));
    }
    o.fusion = Estimate { valid: true, up: Some(fused.into()), spread_deg: Some(fused_spread), reason: None };

    // Recommendation and confidence with the plane taking part.
    let with_plane = kept.contains(&"plane");
    // A camera cue widened for narrow headings is kept for its little weight but
    // cannot confirm the plane: a common pitch would agree just as well.
    let with_camera = allowance == 0.0 && kept.iter().any(|m| *m != "plane");
    let selection = plane.map(|p| p.1);
    o.recommended = Some("fusion");
    o.confidence = match () {
        _ if conflict.is_some() || o.cameras < MIN_CONFIDENT_CAMERAS => "low",
        _ if with_plane && with_camera && fused_spread <= 1.5 => "high",
        _ if with_plane && with_camera => "medium",
        // A level plane chosen with camera support, unconfirmed by the cues.
        _ if with_plane && selection != Some("largest") => "medium",
        _ if with_plane => "low",
        _ => o.confidence,
    };
    // Sign: the cameras' image-up when consistent, else the majority guess.
    let mut up = fused;
    let support = sign_support(axes, &up);
    if support < 0.5 {
        up = -up;
    }
    o.sign_support = Some(support.max(1.0 - support));
    o.sign_source = Some(if o.up_vector.valid { "camera_up" } else { "majority" });
    for e in [&mut o.forward_pca, &mut o.hybrid, &mut o.plane, &mut o.fusion] {
        if let Some(v) = e.up.as_mut()
            && Vector3::from(*v).dot(&up) < 0.0
        {
            *v = v.map(|x| -x);
        }
    }
    o.up = Some(up.into());
    o.rotation_to_y_up = Some({
        let q = UnitQuaternion::rotation_between(&up, &Vector3::y())
            .unwrap_or_else(|| UnitQuaternion::from_axis_angle(&Vector3::x_axis(), std::f64::consts::PI));
        [q.w, q.i, q.j, q.k]
    });
    o.tilt_from_neg_y_deg = Some(angle_deg(&up, &-Vector3::y()));
    o.tilt_from_pos_y_deg = Some(angle_deg(&up, &Vector3::y()));
    o.tilt_from_pos_z_deg = Some(angle_deg(&up, &Vector3::z()));
    let methods_angle = o.diagnostics.methods_angle_deg;
    o.diagnostics = diagnostics(axes, &up, o.diagnostics.up_concentration, methods_angle);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Pose;
    use crate::scene::{Frame, Sensor, View};
    use std::collections::BTreeMap;

    /// Deterministic normal samples.
    struct Normal(Rng);
    impl Normal {
        fn uniform(&mut self) -> f64 {
            (self.0.below(1 << 30) as f64 + 0.5) / (1u64 << 30) as f64
        }
        fn next(&mut self) -> f64 {
            (-2.0 * self.uniform().ln()).sqrt() * (2.0 * std::f64::consts::PI * self.uniform()).cos()
        }
    }

    struct Rig {
        span_deg: f64,
        pitch_deg: f64,
        pitch_sd: f64,
        roll_sd: f64,
        n: usize,
    }

    /// Cameras in a level world (Y up), then the whole world tilted by `tilt`.
    fn synthetic(rig: &Rig, tilt: &UnitQuaternion<f64>, seed: u64) -> (Vec<CameraAxes>, Vector3<f64>) {
        let mut g = Normal(Rng(seed | 1));
        let r = std::f64::consts::PI / 180.0;
        let axes = (0..rig.n)
            .map(|i| {
                let az = (i as f64 / (rig.n - 1).max(1) as f64 - 0.5) * rig.span_deg * r;
                let p = (rig.pitch_deg + rig.pitch_sd * g.next()) * r;
                let roll = rig.roll_sd * g.next() * r;
                let f = Vector3::new(p.cos() * az.sin(), p.sin(), p.cos() * az.cos());
                let right = Vector3::new(az.cos(), 0.0, -az.sin());
                let up = f.cross(&right).normalize();
                let up = (up * roll.cos() + right * roll.sin()).normalize();
                CameraAxes { forward: tilt * f, up: tilt * up, weight: 1.0 }
            })
            .collect();
        (axes, tilt * Vector3::y())
    }

    fn tilt() -> UnitQuaternion<f64> {
        UnitQuaternion::from_euler_angles(0.28, 0.4, 0.4)
    }

    fn err(e: &Estimate, truth: &Vector3<f64>) -> f64 {
        angle_deg(&Vector3::from(e.up.unwrap()), truth)
    }

    #[test]
    fn colmap_pose_gives_world_forward_up_and_centre() {
        // A camera at C looking along f with image-up u, written as COLMAP world→camera.
        let (c, f, u) = (Vector3::new(1.0, -2.0, 3.0), Vector3::new(1.0, 0.2, 0.3).normalize(), Vector3::new(0.0, 1.0, 0.0));
        let u = (u - f * u.dot(&f)).normalize();
        let down = -u;
        let right = down.cross(&f);
        let r = Matrix3::from_rows(&[right.transpose(), down.transpose(), f.transpose()]);
        let rotation = UnitQuaternion::from_matrix(&r);
        let pose = Pose { rotation, translation: -(rotation * c) };
        assert!((pose.center() - c).norm() < 1e-12);
        let sensor = Sensor { id: 1, model: "PINHOLE".into(), width: 100, height: 100, params: vec![50.0, 50.0, 50.0, 50.0], body_from_sensor_qwxyz: [1.0, 0.0, 0.0, 0.0], body_from_sensor_xyz: [0.; 3], known: None };
        let scene = Scene {
            schema_version: 1,
            kind: "pinhole".into(),
            image_root: ".".into(),
            mask_root: None,
            sensors: vec![sensor],
            frames: vec![Frame { id: 1, order: 0, views: vec![View { sensor_id: 1, name: "a.jpg".into(), mask: None }] }],
            ring_layout: None,
            ring_pitch_deg: None,
        };
        let model = Model { poses: BTreeMap::from([(1, pose)]), points: vec![], first: 1, second: 1 };
        let a = camera_axes(&model, &scene).unwrap();
        assert!((a[0].forward - f).norm() < 1e-12 && (a[0].up - u).norm() < 1e-12);
    }

    #[test]
    fn rigs_use_their_body_frame_once_per_frame() {
        // Dual fisheye (back lens turned 180° about Y) plus a cube-style polar view.
        let half_turn = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), std::f64::consts::PI);
        let down = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), std::f64::consts::FRAC_PI_2);
        let q = |r: UnitQuaternion<f64>| [r.w, r.i, r.j, r.k];
        let sensor = |id, r| Sensor { id, model: "OPENCV_FISHEYE".into(), width: 100, height: 100, params: vec![50.0, 50.0, 50.0, 50.0, 0.0, 0.0, 0.0, 0.0], body_from_sensor_qwxyz: q(r), body_from_sensor_xyz: [0.; 3], known: None };
        let view = |sensor_id| View { sensor_id, name: format!("{sensor_id}"), mask: None };
        let scene = Scene {
            schema_version: 1,
            kind: "pinhole".into(),
            image_root: ".".into(),
            mask_root: None,
            sensors: vec![sensor(1, down), sensor(2, half_turn), sensor(3, UnitQuaternion::identity())],
            frames: vec![Frame { id: 1, order: 0, views: vec![view(1), view(2), view(3)] }],
            ring_layout: None,
            ring_pitch_deg: None,
        };
        let body = UnitQuaternion::from_euler_angles(0.1, 0.7, -0.2);
        let model = Model { poses: BTreeMap::from([(1, Pose { rotation: body, translation: Vector3::zeros() })]), points: vec![], first: 1, second: 1 };
        let a = camera_axes(&model, &scene).unwrap();
        assert_eq!(a.len(), 1);
        assert!((a[0].forward - body.inverse() * Vector3::z()).norm() < 1e-12);
        assert!((a[0].up - body.inverse() * -Vector3::y()).norm() < 1e-12);
        // The back lens shares the up and opposes the forward, so it adds nothing.
        let back = body.inverse() * half_turn;
        assert!((back * -Vector3::y() - a[0].up).norm() < 1e-12 && (back * Vector3::z() + a[0].forward).norm() < 1e-12);
    }

    #[test]
    fn level_cameras_all_round_recover_the_tilted_vertical() {
        let (axes, truth) = synthetic(&Rig { span_deg: 360.0, pitch_deg: 0.0, pitch_sd: 7.0, roll_sd: 4.0, n: 80 }, &tilt(), 7);
        let o = estimate_axes(&axes);
        assert_eq!(o.forward_pca_details.mode, Some("plane"));
        assert!(err(&o.forward_pca, &truth) < 3.0 && err(&o.up_vector, &truth) < 3.0 && err(&o.hybrid, &truth) < 2.0, "{o:?}");
        assert!(o.recommended.is_some());
        assert!(o.confidence == "high" || o.confidence == "medium");
        assert!(o.diagnostics.azimuth_coverage_deg > 300.0);
        // Rotating by rotation_to_y_up maps the estimate onto +Y.
        let [w, x, y, z] = o.rotation_to_y_up.unwrap();
        let q = UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(w, x, y, z));
        assert!(angle_deg(&(q * Vector3::from(o.up.unwrap())), &Vector3::y()) < 1e-9);
        assert!(angle_deg(&Vector3::from(o.up.unwrap()), &truth) < 2.0);
        assert!(o.sign_support.unwrap() > 0.95);
    }

    #[test]
    fn steep_common_pitch_uses_the_cone_axis() {
        // Everyone looks 50° down: the vertical is the largest eigenvector.
        let (axes, truth) = synthetic(&Rig { span_deg: 360.0, pitch_deg: -50.0, pitch_sd: 3.0, roll_sd: 2.0, n: 60 }, &tilt(), 11);
        let o = estimate_axes(&axes);
        assert_eq!(o.forward_pca_details.mode, Some("cone"));
        assert!(err(&o.forward_pca, &truth) < 3.0, "{o:?}");
        assert!(o.warnings.iter().any(|w| w.contains("steep pitch")));
    }

    #[test]
    fn narrow_headings_with_pitch_are_flagged_not_trusted() {
        let (axes, truth) = synthetic(&Rig { span_deg: 30.0, pitch_deg: -20.0, pitch_sd: 5.0, roll_sd: 3.0, n: 40 }, &tilt(), 3);
        let o = estimate_axes(&axes);
        assert!(o.diagnostics.azimuth_coverage_deg < 90.0);
        assert!(o.warnings.iter().any(|w| w.contains("directions")));
        assert_eq!(o.confidence, "low");
        // The up mean carries the common pitch here; it is not claimed precise.
        assert!(err(&o.up_vector, &truth) > 10.0);
    }

    #[test]
    fn identical_headings_and_scattered_up_are_unreliable() {
        let same: Vec<_> = (0..20).map(|_| CameraAxes { forward: Vector3::z(), up: -Vector3::y(), weight: 1.0 }).collect();
        let o = estimate_axes(&same);
        assert!(!o.forward_pca.valid);
        // Upside-down mix: up vectors cancel.
        let mixed: Vec<_> = (0..20)
            .map(|i| CameraAxes { forward: Vector3::new((i as f64).sin(), 0.0, (i as f64).cos()), up: if i % 2 == 0 { Vector3::y() } else { -Vector3::y() }, weight: 1.0 })
            .collect();
        let o = estimate_axes(&mixed);
        assert!(!o.up_vector.valid && o.forward_pca.valid);
        assert_eq!(o.recommended, Some("forward_pca"));
        assert_eq!(o.confidence, "low");
        assert!(o.warnings.iter().any(|w| w.contains("sign")));
        assert!(o.sign_support.unwrap() >= 0.5);
        assert_eq!(o.forward_pca.up, o.up);
        assert_eq!(estimate_axes(&same[..2]).confidence, "unreliable");
    }

    #[test]
    fn rolled_cameras_still_level_through_forward_pca() {
        let (axes, truth) = synthetic(&Rig { span_deg: 360.0, pitch_deg: 0.0, pitch_sd: 4.0, roll_sd: 35.0, n: 80 }, &tilt(), 5);
        let o = estimate_axes(&axes);
        assert!(err(&o.forward_pca, &truth) < 3.0);
        assert!(o.diagnostics.roll_rms_deg > 20.0);
        assert!(err(&Estimate { valid: true, up: o.hybrid.up, spread_deg: None, reason: None }, &truth) < 4.0, "{o:?}");
    }

    /// Synthetic sweep (run with `--nocapture`): median error per method over
    /// seeds. These are errors against a simulated vertical, not real accuracy.
    #[test]
    fn synthetic_sweep() {
        let cases = [
            ("all round, level", Rig { span_deg: 360.0, pitch_deg: 0.0, pitch_sd: 8.0, roll_sd: 5.0, n: 60 }),
            ("walk ±20°, level", Rig { span_deg: 40.0, pitch_deg: 0.0, pitch_sd: 8.0, roll_sd: 5.0, n: 60 }),
            ("walk ±20°, pitch −20°", Rig { span_deg: 40.0, pitch_deg: -20.0, pitch_sd: 5.0, roll_sd: 5.0, n: 60 }),
            ("all round, pitch −20°", Rig { span_deg: 360.0, pitch_deg: -20.0, pitch_sd: 5.0, roll_sd: 5.0, n: 60 }),
            ("all round, pitch −50°", Rig { span_deg: 360.0, pitch_deg: -50.0, pitch_sd: 5.0, roll_sd: 5.0, n: 60 }),
            ("all round, roll 35°", Rig { span_deg: 360.0, pitch_deg: 0.0, pitch_sd: 5.0, roll_sd: 35.0, n: 60 }),
            ("half round, 8 cameras", Rig { span_deg: 180.0, pitch_deg: 0.0, pitch_sd: 8.0, roll_sd: 5.0, n: 8 }),
        ];
        println!("{:<24} {:>7} {:>7} {:>7} {:>7}  recommended / confidence", "case", "pca°", "up°", "hyb°", "pick°");
        for (name, rig) in cases {
            let mut rows = Vec::new();
            let mut picks = std::collections::BTreeMap::<String, usize>::new();
            for seed in 1..=25 {
                let (axes, truth) = synthetic(&rig, &tilt(), seed * 7919);
                let o = estimate_axes(&axes);
                let e = |x: &Estimate| x.up.map_or(f64::NAN, |u| angle_deg(&Vector3::from(u), &truth).min(180.0 - angle_deg(&Vector3::from(u), &truth)));
                let pick = o.up.map_or(f64::NAN, |u| angle_deg(&Vector3::from(u), &truth));
                rows.push([e(&o.forward_pca), e(&o.up_vector), e(&o.hybrid), pick]);
                if seed == 1 && std::env::var_os("ORIENT_DEBUG").is_some() {
                    println!("{name}: spreads {:?} {:?} {:?}, warnings {:?}", o.forward_pca.spread_deg, o.up_vector.spread_deg, o.hybrid.spread_deg, o.warnings);
                }
                *picks.entry(format!("{}/{}", o.recommended.unwrap_or("none"), o.confidence)).or_default() += 1;
            }
            let median = |k: usize| {
                let mut v: Vec<f64> = rows.iter().map(|r| r[k]).filter(|x| x.is_finite()).collect();
                v.sort_by(f64::total_cmp);
                v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
            };
            println!("{name:<24} {:>7.2} {:>7.2} {:>7.2} {:>7.2}  {picks:?}", median(0), median(1), median(2), median(3));
            // Whatever is picked must be either accurate or not called high confidence.
            if picks.keys().any(|k| k.ends_with("/high")) {
                assert!(median(3) < 3.0, "{name}: high confidence with {:.1}° error", median(3));
            }
        }
    }

    /// A tilted room: floor (y = 0) and ceiling (y = 2.6) slabs, two long walls
    /// with more points than the floor, scattered outliers; camera centres at
    /// about 1.5 above the floor. `slope` tilts only the floor about X.
    fn room(tilt: &UnitQuaternion<f64>, scale: f64, slope_deg: f64, seed: u64) -> (Vec<Vector3<f64>>, Vec<Vector3<f64>>) {
        let mut g = Normal(Rng(seed | 1));
        let u = |a: f64, b: f64, g: &mut Normal| a + (b - a) * g.uniform();
        let slope = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), slope_deg.to_radians());
        let mut pts = Vec::new();
        for _ in 0..3000 {
            pts.push(slope * Vector3::new(u(-4.0, 4.0, &mut g), 0.01 * g.next(), u(-3.0, 3.0, &mut g)));
        }
        for _ in 0..1500 {
            pts.push(Vector3::new(u(-4.0, 4.0, &mut g), 2.6 + 0.01 * g.next(), u(-3.0, 3.0, &mut g)));
        }
        for wall in [-4.0, 4.0] {
            for _ in 0..4000 {
                pts.push(Vector3::new(wall + 0.01 * g.next(), u(0.0, 2.6, &mut g), u(-3.0, 3.0, &mut g)));
            }
        }
        for _ in 0..2000 {
            pts.push(Vector3::new(u(-5.0, 5.0, &mut g), u(-1.0, 4.0, &mut g), u(-4.0, 4.0, &mut g)));
        }
        let centers = (0..60).map(|_| Vector3::new(u(-3.0, 3.0, &mut g), 1.5 + 0.1 * g.next(), u(-2.0, 2.0, &mut g))).collect::<Vec<_>>();
        let place = |v: Vector3<f64>| tilt * v * scale;
        (pts.into_iter().map(place).collect(), centers.into_iter().map(place).collect())
    }

    fn up_err(o: &Orientation, truth: &Vector3<f64>) -> f64 {
        angle_deg(&Vector3::from(o.up.unwrap()), truth)
    }

    #[test]
    fn floor_plane_beats_larger_walls_and_gives_floor_height() {
        let (axes, truth) = synthetic(&Rig { span_deg: 360.0, pitch_deg: 0.0, pitch_sd: 7.0, roll_sd: 4.0, n: 60 }, &tilt(), 21);
        let (pts, centers) = room(&tilt(), 1.0, 0.0, 4);
        let o = with_structure(estimate_axes(&axes), &axes, &pts, &centers);
        let d = o.plane_details.as_ref().unwrap();
        assert_eq!(d.selection, Some("cameras"));
        // The largest plane is a wall; the chosen ones are floor and ceiling.
        assert!(d.planes[0].angle_to_cameras_deg.unwrap() > 80.0, "{d:?}");
        assert!(err(&o.plane, &truth) < 0.5 && up_err(&o, &truth) < 1.0, "{o:?}");
        assert_eq!(o.recommended, Some("fusion"));
        assert_eq!(o.confidence, "high");
        let floor = o.floor.as_ref().unwrap();
        assert!((floor.camera_height_median - 1.5).abs() < 0.1, "{floor:?}");
    }

    #[test]
    fn plane_estimate_ignores_scale() {
        let (axes, _) = synthetic(&Rig { span_deg: 360.0, pitch_deg: 0.0, pitch_sd: 7.0, roll_sd: 4.0, n: 60 }, &tilt(), 21);
        let (a, ca) = room(&tilt(), 1.0, 0.0, 4);
        let (b, cb) = room(&tilt(), 1000.0, 0.0, 4);
        let oa = with_structure(estimate_axes(&axes), &axes, &a, &ca);
        let ob = with_structure(estimate_axes(&axes), &axes, &b, &cb);
        assert!(angle_deg(&Vector3::from(oa.up.unwrap()), &Vector3::from(ob.up.unwrap())) < 1e-6);
        let ratio = ob.floor.unwrap().camera_height_median / oa.floor.unwrap().camera_height_median;
        assert!((ratio - 1000.0).abs() < 1e-3);
    }

    #[test]
    fn plane_corrects_a_common_pitch_on_narrow_headings() {
        // Both camera cues tilt by the 20° pitch; the floor does not.
        let (axes, truth) = synthetic(&Rig { span_deg: 40.0, pitch_deg: -20.0, pitch_sd: 5.0, roll_sd: 3.0, n: 60 }, &tilt(), 8);
        let camera_only = estimate_axes(&axes);
        assert!(up_err(&camera_only, &truth) > 10.0);
        let (pts, centers) = room(&tilt(), 1.0, 0.0, 5);
        let o = with_structure(camera_only, &axes, &pts, &centers);
        assert!(up_err(&o, &truth) < 1.5, "{:?}", o.fusion_weights);
        let plane_weight = o.fusion_weights.iter().find(|w| w.method == "plane").unwrap().weight;
        assert!(plane_weight > 0.9);
    }

    #[test]
    fn sloped_floor_loses_to_strong_cameras() {
        let (axes, truth) = synthetic(&Rig { span_deg: 360.0, pitch_deg: 0.0, pitch_sd: 5.0, roll_sd: 3.0, n: 80 }, &tilt(), 9);
        // Ceiling-free sloped floor: only the floor is level-ish (8° off).
        let (pts, centers) = room(&tilt(), 1.0, 8.0, 6);
        let pts: Vec<_> = pts.into_iter().take(3000).collect();
        let o = with_structure(estimate_axes(&axes), &axes, &pts, &centers);
        assert!(o.fusion_weights.iter().any(|w| w.method == "plane" && w.dropped), "{:?}", o.fusion_weights);
        assert!(up_err(&o, &truth) < 2.0);
        assert_eq!(o.confidence, "low");
        assert!(o.warnings.iter().any(|w| w.contains("sloped")));
    }

    #[test]
    fn no_plane_keeps_the_camera_estimate() {
        let (axes, truth) = synthetic(&Rig { span_deg: 360.0, pitch_deg: 0.0, pitch_sd: 7.0, roll_sd: 4.0, n: 60 }, &tilt(), 21);
        let mut g = Normal(Rng(77));
        let pts: Vec<_> = (0..5000).map(|_| Vector3::new(g.next(), g.next(), g.next())).collect();
        let camera_only = estimate_axes(&axes);
        let o = with_structure(camera_only.clone(), &axes, &pts, &[]);
        assert!(!o.plane.valid && !o.fusion.valid);
        assert_eq!(o.recommended, camera_only.recommended);
        assert!(up_err(&o, &truth) < 2.0);
    }

    #[test]
    fn cameras_without_an_estimate_still_vote_for_the_floor() {
        // All face one way with up vectors cancelling: no camera estimate, but
        // every forward is level against the floor and none against the walls.
        let axes: Vec<_> = (0..20)
            .map(|i| CameraAxes { forward: Vector3::z(), up: if i % 2 == 0 { Vector3::y() } else { -Vector3::y() }, weight: 1.0 })
            .collect();
        let camera_only = estimate_axes(&axes);
        assert!(camera_only.up.is_none());
        let (pts, centers) = room(&UnitQuaternion::identity(), 1.0, 0.0, 7);
        let o = with_structure(camera_only, &axes, &pts, &centers);
        assert_eq!(o.plane_details.as_ref().unwrap().selection, Some("votes"));
        assert!(axis_angle_deg(&Vector3::from(o.up.unwrap()), &Vector3::y()) < 1.0);
        assert_eq!(o.sign_source, Some("majority"));
        assert_eq!(o.confidence, "medium");
    }

    #[test]
    fn without_cameras_the_trajectory_picks_the_floor() {
        let (pts, centers) = room(&UnitQuaternion::identity(), 1.0, 0.0, 7);
        // Floor and ceiling only: the walls would be as large.
        let pts: Vec<_> = pts.into_iter().take(4500).collect();
        let o = with_structure(estimate_axes(&[]), &[], &pts, &centers);
        assert_eq!(o.plane_details.as_ref().unwrap().selection, Some("trajectory"));
        assert!(axis_angle_deg(&Vector3::from(o.plane.up.unwrap()), &Vector3::y()) < 1.0);
    }

    /// COLMAP Gravity Alignment V2's synthetic scene: three floor levels with
    /// cameras above each, two walls, outlier points, per-camera pitch/roll up to
    /// `tilt_deg` and a share of random camera-up vectors, all in a randomly
    /// rotated world. Returns axes, points, centres and the true vertical.
    type Scene3 = (Vec<CameraAxes>, Vec<Vector3<f64>>, Vec<Vector3<f64>>, Vector3<f64>);

    fn v2_scene(pattern: &str, tilt_deg: f64, up_outliers: f64, point_noise: f64, seed: u64) -> Scene3 {
        let mut g = Normal(Rng(seed | 1));
        let u = |a: f64, b: f64, g: &mut Normal| a + (b - a) * g.uniform();
        let rand_unit = |g: &mut Normal| Vector3::new(g.next(), g.next(), g.next()).normalize();
        let world = UnitQuaternion::from_axis_angle(&nalgebra::Unit::new_normalize(rand_unit(&mut g)), u(0.3, 1.2, &mut g));
        let rot = |v: Vector3<f64>, axis: Vector3<f64>, t: f64| UnitQuaternion::from_axis_angle(&nalgebra::Unit::new_normalize(axis), t) * v;
        let (mut axes, mut centers, mut pts) = (Vec::new(), Vec::new(), Vec::new());
        for level in [-3.0, 0.0, 3.0] {
            for _ in 0..28 {
                let pos = Vector3::new(u(-5.8, 5.8, &mut g), level + u(0.7, 1.9, &mut g), u(-5.2, 5.2, &mut g));
                let target = match pattern {
                    "random" => pos + rand_unit(&mut g),
                    "sector" => pos + Vector3::new(3.0, u(-0.9, 0.9, &mut g), 0.2),
                    _ => Vector3::new(u(-2.0, 2.0, &mut g), level + u(-0.3, 1.5, &mut g), u(-2.0, 2.0, &mut g)),
                };
                let mut fw = (target - pos).normalize();
                let mut right = fw.cross(&Vector3::y());
                right = if right.norm() < 0.01 { Vector3::x() } else { right.normalize() };
                let mut up = right.cross(&fw).normalize();
                let (ti, ri) = (u(-tilt_deg, tilt_deg, &mut g).to_radians(), u(-tilt_deg, tilt_deg, &mut g).to_radians());
                fw = rot(fw, right, ti);
                up = rot(up, right, ti);
                up = rot(up, fw, ri);
                if g.uniform() < up_outliers {
                    up = rand_unit(&mut g);
                }
                axes.push(CameraAxes { forward: world * fw, up: world * up, weight: 1.0 });
                centers.push(world * pos);
            }
        }
        for level in [-3.0, 0.0, 3.0] {
            for _ in 0..280 {
                pts.push(world * Vector3::new(u(-6.4, 6.4, &mut g), level + 0.034 * g.next(), u(-6.2, 6.2, &mut g)));
            }
        }
        for _ in 0..210 {
            let x = if g.uniform() < 0.5 { 6.0 } else { -6.0 };
            pts.push(world * Vector3::new(x + 0.03 * g.next(), u(-3.0, 6.0, &mut g), u(-6.0, 6.0, &mut g)));
        }
        let extra = (pts.len() as f64 * point_noise / (1.0 - point_noise)).round() as usize;
        for _ in 0..extra {
            pts.push(world * Vector3::new(u(-7.0, 7.0, &mut g), u(-4.0, 8.0, &mut g), u(-7.0, 7.0, &mut g)));
        }
        (axes, pts, centers, world * Vector3::y())
    }

    /// V2's own fusion for comparison: the single best RANSAC plane (fixed
    /// 0.14 threshold), then 0.68 plane + 0.27 up mean + 0.05 forward PCA (the
    /// last only within 30° of the plane).
    fn v2_fusion(axes: &[CameraAxes], pts: &[Vector3<f64>], seed: u64) -> Vector3<f64> {
        let mut rng = Rng(seed | 1);
        let mut best: Option<(f64, Vector3<f64>)> = None;
        for _ in 0..520 {
            let [a, b, c] = [0; 3].map(|_| pts[rng.below(pts.len())]);
            let n = (b - a).cross(&(c - a));
            if n.norm() < 0.025 {
                continue;
            }
            let n = n.normalize();
            let score: f64 = pts.iter().map(|p| (p - a).dot(&n).abs()).filter(|d| *d < 0.14).map(|d| 1.0 - d / 0.14 * 0.35).sum();
            if best.is_none_or(|b| score > b.0) {
                best = Some((score, n));
            }
        }
        let pa = best.unwrap().1;
        let up = axes.iter().fold(Vector3::zeros(), |s, a| s + a.up).normalize();
        let f = forward_moment(axes, &(0..axes.len()).collect::<Vec<_>>()).1[0];
        let wf = if axis_angle_deg(&pa, &f) < 30.0 { 0.05 } else { 0.0 };
        (pa * 0.68 + signed_like(up, &pa) * 0.27 + signed_like(f, &pa) * wf).normalize()
    }

    /// V2 scenes (run with `--nocapture`): median axis error of each method and
    /// of V2's fixed-weight fusion. Synthetic errors, not real-data accuracy.
    #[test]
    fn v2_scene_sweep() {
        println!("{:<26} {:>6} {:>6} {:>6} {:>7} {:>7}  confidence", "pattern / tilt / up-out", "pca", "up", "plane", "fusion", "V2");
        for pattern in ["scene", "random", "sector"] {
            for (tilt, outliers) in [(10.0, 0.0), (45.0, 0.18), (45.0, 0.4)] {
                let mut rows = Vec::new();
                let mut conf = std::collections::BTreeMap::<&str, usize>::new();
                for seed in 1..=12u64 {
                    let (axes, pts, centers, truth) = v2_scene(pattern, tilt, outliers, 0.18, seed * 7907);
                    let o = with_structure(estimate_axes(&axes), &axes, &pts, &centers);
                    let e = |x: &Estimate| x.up.map_or(f64::NAN, |v| axis_angle_deg(&Vector3::from(v), &truth));
                    let fused = o.up.map_or(f64::NAN, |v| axis_angle_deg(&Vector3::from(v), &truth));
                    rows.push([e(&o.forward_pca), e(&o.up_vector), e(&o.plane), fused, axis_angle_deg(&v2_fusion(&axes, &pts, seed), &truth)]);
                    *conf.entry(o.confidence).or_default() += 1;
                }
                let median = |k: usize| {
                    let mut v: Vec<f64> = rows.iter().map(|r| r[k]).filter(|x| x.is_finite()).collect();
                    v.sort_by(f64::total_cmp);
                    v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
                };
                println!(
                    "{:<26} {:>6.2} {:>6.2} {:>6.2} {:>7.2} {:>7.2}  {conf:?}",
                    format!("{pattern} / ±{tilt}° / {:.0}%", outliers * 100.0),
                    median(0), median(1), median(2), median(3), median(4)
                );
                assert!(median(3) < 2.0, "{pattern} {tilt} {outliers}: fused median {:.2}°", median(3));
            }
        }
    }
}
