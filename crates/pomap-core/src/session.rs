// SPDX-License-Identifier: Apache-2.0
// Follows POMap src/pipeline.rs, src/loma.rs and src/coarse_to_fine.rs (f4d9086); see NOTICE.
//! One reconstruction, fed with features and matches as arrays.
//!
//! The calls follow the desktop's two passes:
//!
//! 1. [`Session::add_image`] for every photo, in capture order.
//! 2. [`Session::plan_pairs`], then [`Session::add_matches`] for each planned pair.
//! 3. [`Session::reconstruct`]: focal calibration, mapping and pixel bundle adjustment.
//! 4. [`Session::plan_fine_pairs`], then [`Session::add_matches`] for each of those pairs.
//! 5. [`Session::refine`]: mapping again with all pairs, from the coarse poses.
//! 6. Optional, for many more points: [`Session::add_dense_keypoints`] (at any time before),
//!    [`Session::plan_completion`], matching near the places that [`Session::completion_anchors`]
//!    predict and along the epipolar lines that [`Session::completion_geometry`] gives,
//!    [`Session::add_completion_matches`] for both and [`Session::complete`].
//! 7. [`Session::export`], [`Session::cameras`] and [`Session::stats`].
//!
//! For a live view there are [`Session::on_map`], [`Session::pair_counts`] and
//! [`Session::pair_sample`]. They only read; the result is the same without them.
//!
//! The desktop also matches dense pairs (12288 features for two pairs a camera) between
//! [`Session::plan_fine_pairs`] and [`Session::refine`], where they replace the fine pairs they
//! repeat, see `coarse_to_fine::refine`. Here the near matches of [`completion`] take their place,
//! after the cameras are final.
use crate::{
    ba, coarse_to_fine, colmap, events,
    coarse_to_fine::Planner,
    completion::{self, Edges, Keypoint},
    dual_fisheye::{self, DualFisheyeRig},
    features::{DESCRIPTOR, Feature, MapFeature, STOP, descriptor_from_f32},
    focal,
    geometry::{self, Pose, Verification},
    mapper,
    matching::{Match, Pair},
    model::Model,
    orientation, pair_graph,
    projection::{self, Views},
    retrieval,
    scene::{Frame, MAX_BODIES, Scene, Sensor, View},
    snapshot::{Live, Snapshot},
};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    rc::Rc,
    sync::{
        atomic::Ordering,
        mpsc::{Receiver, Sender, channel},
    },
};
use web_time::Instant;

/// Lengths of one feature descriptor that [`Session::add_image`] takes: LoMa-B and SIFT.
pub const DESCRIPTORS: [usize; 2] = [DESCRIPTOR, crate::sift::DESCRIPTOR];
/// Longest power-of-two frame gap that is proposed without looking at the photos.
const MAX_TEMPORAL_GAP: u32 = 64;
/// Fewest verified matches of a pair that predict where its other features went (desktop: twice
/// the six that each feature asks).
const MIN_ANCHORS: usize = 12;
/// How far from the predicted place a near match may lie, as a share of the photo's long side.
const NEAR_RADIUS: f64 = 80. / 1920.;
/// Most matches of a pair that are shown.
const SAMPLE: usize = 48;

/// First guess for a lens of the DJI Osmo 360 (COLMAP OPENCV_FISHEYE), from the desktop's
/// src/engine/media/osv.rs: focal length as a share of the frame, then k1 to k4.
const LENS_FOCAL: f64 = 523.16 / 1920.;
const LENS_K: [f64; 4] = [0.0604, 0.0019, -0.0038, -0.0006];
/// The frames of the back lens follow those of the front lens without sharing their gaps.
const BACK_ORDER: u32 = 10000;

/// How a fisheye lens sees (COLMAP OPENCV_FISHEYE), with lengths as shares of the edge of its square
/// frame.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LensModel {
    pub focal: f64,
    pub cx: f64,
    pub cy: f64,
    pub k: [f64; 4],
}

impl LensModel {
    const OSMO_360: Self = Self { focal: LENS_FOCAL, cx: 0.5, cy: 0.5, k: LENS_K };
}

/// What the photos are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Capture {
    /// Photos of an ordinary lens.
    #[default]
    Photos,
    /// Whole 360 degree panoramas (2:1, equirectangular), see [`Options::panoramas`].
    Panoramas,
    /// The round frames of both lenses of a 360 degree camera: `front_000001.jpg`, `front_000002.jpg`,
    /// and so on, then the same numbers as `back_000001.jpg`, .... Frames of one number were taken
    /// together, and the lenses are fixed to each other.
    DualFisheye,
}

/// Settings with the values the desktop app writes for an ordinary camera.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Options {
    /// Features used per photo; later ones are ignored.
    pub max_features: usize,
    /// Matches below this confidence are ignored.
    pub min_score: f32,
    /// Visually similar photos proposed per photo, next to the temporal ones.
    pub neighbors: usize,
    /// Of every this many consecutive frames, at most one becomes a visual neighbour.
    pub diversity_window: usize,
    /// Coarse points two photos must share to become a new fine pair.
    pub min_shared: usize,
    pub planner: Planner,
    /// Field of view across the long side, assumed for a photo without a known focal length.
    pub fallback_fov_deg: f64,
    /// Long side of the images the features were found on; scales the quality limits.
    pub feature_long_side: u32,
    pub capture: Capture,
    /// The front and the back lens of [`Capture::DualFisheye`] as their maker has measured them; the
    /// result stays close. Without it, those of a DJI Osmo 360 are where the search starts.
    pub lens_models: Option<[LensModel; 2]>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            max_features: 2048,
            min_score: 0.2,
            neighbors: 6,
            diversity_window: 5,
            min_shared: 15,
            planner: Planner::Radius4,
            fallback_fov_deg: 60.,
            feature_long_side: 1600,
            capture: Capture::Photos,
            lens_models: None,
        }
    }
}

impl Options {
    /// The values the desktop app writes for 360 degree panoramas.
    pub fn panoramas() -> Self {
        Self { capture: Capture::Panoramas, min_score: 0.1, neighbors: 8, min_shared: 0, ..Self::default() }
    }

    fn validate(&self) -> Result<()> {
        ensure!((1..=24576).contains(&self.max_features), "max_features must be 1..24576");
        ensure!((0.0..=1.).contains(&self.min_score), "min_score must be 0..1");
        ensure!((1..=32).contains(&self.neighbors), "neighbors must be 1..32");
        ensure!(self.min_shared <= 1000, "min_shared must be 0..1000");
        ensure!(self.fallback_fov_deg > 1. && self.fallback_fov_deg < 179., "fallback_fov_deg must be 1..179");
        ensure!(self.feature_long_side > 0, "feature_long_side must be positive");
        Ok(())
    }
}

/// A photo and its features, strongest first.
pub struct ImageInput<'a> {
    pub name: &'a str,
    pub width: u32,
    pub height: u32,
    /// Known focal length in pixels of this photo; `None` assumes [`Options::fallback_fov_deg`].
    /// The reconstruction refines it either way.
    pub focal_px: Option<f64>,
    /// `x0, y0, x1, y1, ...` in pixels of this photo. The centre of the top-left pixel is (0.5, 0.5).
    pub keypoints: &'a [f32],
    /// Detector confidence, 0..1.
    pub scores: &'a [f32],
    /// 256 (LoMa-B) or 128 (SIFT) values per feature.
    pub descriptors: &'a [f32],
    /// Three bytes per feature.
    pub rgb: &'a [u8],
}

/// Where a running [`Session::reconstruct`] or [`Session::refine`] is.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Progress {
    pub stage: &'static str,
    /// Share of this call that is done, 0..1. An estimate that never goes back.
    pub fraction: f64,
    pub registered: usize,
    pub total: usize,
    pub points: usize,
}

/// What came out of one pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PairCounts {
    /// Matches the pair was given, and those of them that fit its relative pose.
    pub matches: usize,
    pub inliers: usize,
    /// The pair can place cameras; in completion: it has matches at all.
    pub valid: bool,
}

/// Milliseconds of work in each step, without the matcher that runs outside.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct StageTimes {
    pub plan: f64,
    pub verify: f64,
    pub reconstruct: f64,
    pub plan_fine: f64,
    pub verify_fine: f64,
    pub refine: f64,
    pub complete: f64,
}

impl StageTimes {
    fn total(&self) -> f64 {
        self.plan + self.verify + self.reconstruct + self.plan_fine + self.verify_fine + self.refine + self.complete
    }
}

/// Result numbers.
#[derive(Clone, Debug, Serialize)]
pub struct Stats {
    pub total_images: usize,
    pub registered_images: usize,
    pub num_points: usize,
    /// Pairs with a verified translation, of `pairs`.
    pub verified_pairs: usize,
    /// Over all observations, in pixels of the photos the features belong to.
    pub mean_reproj_error_px: f64,
    pub elapsed_ms: f64,
    pub pairs: usize,
    pub observations: usize,
    /// `coarse` or `fine`: the pass this model comes from.
    pub pass: &'static str,
    /// The geometry passes the desktop's limits for training (2 px median, 6 px at 95%).
    pub quality_passed: bool,
    pub quality: serde_json::Value,
    pub sensors: Vec<Sensor>,
    /// Names of the photos without a camera.
    pub missing: Vec<String>,
    /// Estimated vertical; `up` and `rotation_to_y_up` level the scene.
    pub orientation: Option<orientation::Orientation>,
    /// What a user should know, for example that the second pass did not succeed.
    pub warnings: Vec<String>,
    pub stages_ms: StageTimes,
}

struct Solved {
    model: Model,
    scene: Scene,
}

impl Solved {
    /// The model with one body per photo of `photos`. The mapper makes one of both lenses of a
    /// [`Capture::DualFisheye`].
    fn per_photo(self, photos: &Scene) -> Result<Self> {
        if !self.scene.is_rig() {
            return Ok(self);
        }
        let (model, scene) = dual_fisheye::expand_rig_to_views(photos, &self.model, &self.scene)?;
        Ok(Self { model, scene })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Images,
    Pairs,
    Coarse,
    FinePairs,
    Fine,
    Completion,
}

pub struct Session {
    options: Options,
    scene: Scene,
    /// Dropped once the pairs are planned; the mapper needs positions and colours only.
    descriptors: BTreeMap<u32, Vec<Feature>>,
    features: BTreeMap<u32, Vec<MapFeature>>,
    /// Per photo, the kept index of every feature that came in; `None` when all were kept.
    kept: Vec<Option<Vec<Option<u32>>>>,
    step: Step,
    temporal: BTreeSet<[u32; 2]>,
    plan: BTreeSet<[u32; 2]>,
    pairs: BTreeMap<[u32; 2], Pair>,
    coarse: Option<Solved>,
    /// The first pass as the mapper made it, where that is not `coarse`: with both lenses in one.
    rig: Option<Solved>,
    fine_plan: BTreeSet<[u32; 2]>,
    priors: BTreeMap<[u32; 2], Pose>,
    fine_pairs: BTreeMap<[u32; 2], Pair>,
    fine: Option<Solved>,
    /// Features that only completion uses, per frame.
    dense: BTreeMap<u32, Vec<Keypoint>>,
    completion_plan: BTreeSet<[u32; 2]>,
    near_edges: BTreeMap<[u32; 2], Edges>,
    completion_edges: BTreeMap<[u32; 2], Edges>,
    /// Pairs that other threads check at the moment, and where the results come in.
    checking: BTreeSet<[u32; 2]>,
    checked: (Sender<Checked>, Receiver<Checked>),
    /// Checked since [`Session::verified`] was last asked.
    news: Vec<[usize; 2]>,
    plan_report: serde_json::Value,
    warnings: Vec<String>,
    times: StageTimes,
    live: Option<Rc<RefCell<Live>>>,
}

/// A pair whose matches [`Session::queue_matches`] took, once its geometry is known.
struct Checked {
    key: [u32; 2],
    matches: Vec<Match>,
    verification: Result<Verification>,
}

/// Frame ids are 1-based and follow the order of [`Session::add_image`].
fn body(image: usize) -> u32 {
    image as u32 + 1
}

fn elapsed_ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1e3
}

impl Session {
    pub fn new(options: Options) -> Result<Self> {
        options.validate()?;
        Ok(Self {
            scene: Scene {
                schema_version: 1,
                kind: if options.capture == Capture::Panoramas { "equirectangular" } else { "pinhole" }.into(),
                image_root: ".".into(),
                mask_root: None,
                sensors: vec![],
                frames: vec![],
                ring_layout: None,
                ring_pitch_deg: None,
            },
            options,
            descriptors: BTreeMap::new(),
            features: BTreeMap::new(),
            kept: vec![],
            step: Step::Images,
            temporal: BTreeSet::new(),
            plan: BTreeSet::new(),
            pairs: BTreeMap::new(),
            coarse: None,
            rig: None,
            fine_plan: BTreeSet::new(),
            priors: BTreeMap::new(),
            fine_pairs: BTreeMap::new(),
            fine: None,
            dense: BTreeMap::new(),
            completion_plan: BTreeSet::new(),
            near_edges: BTreeMap::new(),
            completion_edges: BTreeMap::new(),
            checking: BTreeSet::new(),
            checked: channel(),
            news: vec![],
            plan_report: serde_json::Value::Null,
            warnings: vec![],
            times: StageTimes::default(),
            live: None,
        })
    }

    /// Shows `listener` the cameras and points while [`Session::reconstruct`] and
    /// [`Session::refine`] run, about once a second, and at the end of those two and of
    /// [`Session::complete`].
    pub fn on_map(&mut self, listener: impl FnMut(Snapshot) + 'static) {
        self.live = Some(Rc::new(RefCell::new(Live::new(listener))));
    }

    fn watch(&self) -> Option<events::Watching> {
        let live = self.live.clone()?;
        if self.options.capture != Capture::DualFisheye {
            return Some(events::watch(move |model, scene| live.borrow_mut().offer(model, scene)));
        }
        let photos = self.scene.clone();
        Some(events::watch(move |model, scene| {
            if live.borrow().due()
                && let Ok((model, scene)) = dual_fisheye::expand_rig_to_views(&photos, model, scene)
            {
                live.borrow_mut().offer(&model, &scene);
            }
        }))
    }

    /// Shows the model that a pass ended with.
    fn show(&self) {
        if let (Some(live), Ok(Solved { model, scene })) = (&self.live, self.result()) {
            live.borrow_mut().show(model, scene);
        }
    }

    /// Adds the next photo in capture order and returns its index, which pairs refer to.
    ///
    /// Photos of one size and focal length share a camera. Features outside the photo and those
    /// beyond [`Options::max_features`] are dropped; matches keep using the indices given here.
    pub fn add_image(&mut self, image: &ImageInput) -> Result<usize> {
        ensure!(self.step == Step::Images, "photos must be added before the pairs are planned");
        let index = self.scene.frames.len();
        ensure!(index < MAX_BODIES, "at most {MAX_BODIES} photos");
        ensure!(!image.name.is_empty() && !image.name.contains('\0'), "invalid photo name");
        ensure!(self.scene.frames.iter().all(|f| f.views[0].name != image.name), "duplicate photo name {}", image.name);
        let n = image.scores.len();
        let length = DESCRIPTORS.into_iter().find(|d| image.descriptors.len() == d * n);
        ensure!(
            image.keypoints.len() == 2 * n && length.is_some() && image.rgb.len() == 3 * n,
            "{}: {n} scores need {} keypoint values, {} or {} descriptor values and {} colour bytes; got {}, {} and {}",
            image.name, 2 * n, DESCRIPTORS[0] * n, DESCRIPTORS[1] * n, 3 * n, image.keypoints.len(), image.descriptors.len(), image.rgb.len(),
        );
        ensure!(
            image.keypoints.iter().chain(image.scores).chain(image.descriptors).all(|v| v.is_finite()),
            "{}: features hold a value that is not finite", image.name,
        );
        let length = length.unwrap_or(DESCRIPTOR);
        let sensor = self.sensor_for(image)?;

        let lens = (self.options.capture == Capture::DualFisheye).then(|| self.scene.sensor(sensor)).transpose()?;
        let inside = |i: usize| {
            let (u, v) = (image.keypoints[2 * i], image.keypoints[2 * i + 1]);
            u >= 0. && v >= 0. && f64::from(u) < f64::from(image.width) && f64::from(v) < f64::from(image.height)
                // The corners of a round picture can lie past what the lens formula describes.
                && lens.is_none_or(|s| s.bearing(f64::from(u), f64::from(v)).is_ok())
        };
        let mut next = 0;
        let kept: Vec<Option<u32>> = (0..n)
            .map(|i| {
                (i < self.options.max_features && inside(i)).then(|| {
                    next += 1;
                    next - 1
                })
            })
            .collect();
        let features: Vec<Feature> = (0..n)
            .filter_map(|i| {
                let id = kept[i]?;
                Some(Feature {
                    loma: true,
                    sensor,
                    id,
                    u: f64::from(image.keypoints[2 * i]),
                    v: f64::from(image.keypoints[2 * i + 1]),
                    scale: 1.,
                    angle: 0.,
                    response: image.scores[i],
                    rgb: [image.rgb[3 * i], image.rgb[3 * i + 1], image.rgb[3 * i + 2]],
                    descriptor: descriptor_from_f32(&image.descriptors[i * length..][..length]),
                })
            })
            .collect();
        let frame = body(index);
        let order = match self.scene.frames.iter().position(|f| f.views[0].sensor_id == 2) {
            _ if self.options.capture != Capture::DualFisheye || sensor == 1 => index as u32,
            first_back => BACK_ORDER + (index - first_back.unwrap_or(index)) as u32,
        };
        self.kept.push((features.len() < n).then_some(kept));
        self.descriptors.insert(frame, features);
        self.scene.frames.push(Frame {
            id: frame,
            order,
            views: vec![View { sensor_id: sensor, name: image.name.into(), mask: None }],
        });
        Ok(index)
    }

    /// The camera of photos with this size and focal length, added on first use.
    fn sensor_for(&mut self, image: &ImageInput) -> Result<u32> {
        match self.options.capture {
            Capture::Photos => {}
            Capture::Panoramas => return self.panorama_sensor(image),
            Capture::DualFisheye => return self.lens_sensor(image),
        }
        let (w, h) = (f64::from(image.width), f64::from(image.height));
        let focal = match image.focal_px {
            Some(f) => {
                ensure!(f.is_finite() && f > 0., "{}: invalid focal length", image.name);
                f
            }
            None => w.max(h) / (2. * (self.options.fallback_fov_deg.to_radians() / 2.).tan()),
        };
        let same = |s: &&Sensor| {
            (s.width, s.height) == (image.width, image.height) && s.params[0].to_bits() == focal.to_bits()
        };
        if let Some(sensor) = self.scene.sensors.iter().find(same) {
            return Ok(sensor.id);
        }
        let sensor = Sensor {
            id: self.scene.sensors.len() as u32 + 1,
            model: "SIMPLE_RADIAL".into(),
            width: image.width,
            height: image.height,
            params: vec![focal, w / 2., h / 2., 0.],
            body_from_sensor_qwxyz: [1., 0., 0., 0.],
            body_from_sensor_xyz: [0.; 3], known: None,
        };
        sensor.validate().with_context(|| format!("camera of {}", image.name))?;
        self.scene.sensors.push(sensor);
        Ok(self.scene.sensors.len() as u32)
    }

    /// The one camera that all panoramas share.
    fn panorama_sensor(&mut self, image: &ImageInput) -> Result<u32> {
        let (w, h) = (image.width, image.height);
        ensure!(w == 2 * h, "{}: 360 images must be 2:1 equirectangular ({w}x{h} is not)", image.name);
        if let Some(s) = self.scene.sensors.first() {
            ensure!((s.width, s.height) == (w, h), "{}: all 360 images must have one size", image.name);
        } else {
            self.scene.sensors.push(Sensor {
                id: 1,
                model: "EQUIRECTANGULAR".into(),
                width: w,
                height: h,
                params: vec![],
                body_from_sensor_qwxyz: [1., 0., 0., 0.],
                body_from_sensor_xyz: [0.; 3], known: None,
            });
        }
        Ok(1)
    }

    /// Camera 1 is the front lens, camera 2 the back lens.
    fn lens_sensor(&mut self, image: &ImageInput) -> Result<u32> {
        let id = match image.name.split_once('_') {
            Some(("front", _)) => 1,
            Some(("back", _)) => 2,
            _ => bail!("{}: frames of two lenses are named front_000001.jpg and back_000001.jpg", image.name),
        };
        ensure!(image.width == image.height, "{}: a fisheye frame must be square", image.name);
        ensure!(id == 2 || self.scene.sensors.len() < 2, "{}: the front lens comes before the back lens", image.name);
        if let Some(s) = self.scene.sensors.first() {
            ensure!(s.width == image.width, "{}: all fisheye frames must have one size", image.name);
        }
        if self.scene.sensors.iter().all(|s| s.id != id) {
            let size = f64::from(image.width);
            let LensModel { focal, cx, cy, k: [k1, k2, k3, k4] } =
                self.options.lens_models.map_or(LensModel::OSMO_360, |lenses| lenses[id as usize - 1]);
            let focal = focal * size;
            let known = self.options.lens_models.map(|_| [focal, k1]);
            let sensor = Sensor {
                id,
                model: "OPENCV_FISHEYE".into(),
                width: image.width,
                height: image.height,
                params: vec![focal, focal, cx * size, cy * size, k1, k2, k3, k4],
                body_from_sensor_qwxyz: [1., 0., 0., 0.],
                body_from_sensor_xyz: [0.; 3],
                known,
            };
            sensor.validate().with_context(|| format!("lens of {}", image.name))?;
            self.scene.sensors.push(sensor);
        }
        Ok(id)
    }

    /// Photo pairs to match first, `[a, b]` with `a < b`. Frees the descriptors.
    pub fn plan_pairs(&mut self) -> Result<Vec<[usize; 2]>> {
        ensure!(self.step == Step::Images, "the pairs are already planned");
        ensure!(self.scene.frames.len() >= 2, "at least two photos are needed");
        if self.options.capture == Capture::DualFisheye {
            let paired = DualFisheyeRig::from_scene(&self.scene).map_or(0, |rig| 2 * rig.pairs.len());
            ensure!(paired == self.scene.frames.len(), "every front frame needs a back frame of the same number, at least three of each");
        }
        self.scene.validate()?;
        let started = Instant::now();
        // Power-of-two gaps within photos of one camera, as the desktop proposes for any capture.
        let mut temporal = BTreeSet::new();
        let frames = &self.scene.frames;
        for (i, a) in frames.iter().enumerate() {
            for b in frames[i + 1..].iter().take(MAX_TEMPORAL_GAP as usize) {
                if (b.order - a.order).is_power_of_two() && a.views[0].sensor_id == b.views[0].sensor_id {
                    temporal.insert([a.id, b.id]);
                }
            }
        }
        let base: Vec<_> = temporal.iter().copied().collect();
        let (pairs, report) = retrieval::plan(
            &self.scene, &self.descriptors, &base, self.options.neighbors, self.options.diversity_window, || Ok(()),
        )?;
        self.temporal = temporal;
        self.plan_report = report;
        self.plan = pairs.into_iter().collect();
        // One photo at a time, so the full set never exists twice.
        while let Some((id, features)) = self.descriptors.pop_first() {
            self.features.insert(id, features.iter().map(MapFeature::from).collect());
        }
        self.step = Step::Pairs;
        self.times.plan = elapsed_ms(started);
        Ok(image_pairs(&self.plan))
    }

    /// Verifies the matches of a planned pair and returns how many fit one rigid motion (0 when
    /// the pair is rejected).
    ///
    /// `matches` holds `a0, b0, a1, b1, ...`, feature indices of photo `a` and photo `b`, with one
    /// `confidence` (0..1) each. Every feature may appear once. The order does not matter.
    pub fn add_matches(&mut self, a: usize, b: usize, matches: &[u32], confidence: &[f32]) -> Result<usize> {
        self.queue_matches(a, b, matches, confidence)?;
        self.collect(true)?;
        let Verification { label, inliers, .. } = &self.matched([body(a), body(b)])?.verification;
        Ok(if label == "valid_translation" { inliers.len() } else { 0 })
    }

    /// [`Session::add_matches`], but where there are more threads the check runs on one of them and
    /// [`Session::verified`] tells when it is done. A pair without a common motion takes up to a
    /// hundred times as long as others, and the matcher need not wait for it.
    pub fn queue_matches(&mut self, a: usize, b: usize, matches: &[u32], confidence: &[f32]) -> Result<()> {
        let started = Instant::now();
        let key = [body(a), body(b)];
        let fine = match self.step {
            Step::Pairs => false,
            Step::FinePairs => true,
            _ => bail!("matches belong after plan_pairs or plan_fine_pairs"),
        };
        let (plan, done) = if fine { (&self.fine_plan, &self.fine_pairs) } else { (&self.plan, &self.pairs) };
        ensure!(plan.contains(&key), "pair {a}, {b} was not planned");
        ensure!(!done.contains_key(&key) && !self.checking.contains(&key), "pair {a}, {b} already has matches");
        let (matches, confidence) = self.accept(a, b, matches, confidence)?;

        let (fa, fb) = (&self.features[&key[0]], &self.features[&key[1]]);
        let bearing = |f: &MapFeature| self.scene.sensor(f.sensor)?.bearing(f.u, f.v);
        let rays = matches.iter().map(|m| Ok((bearing(&fa[m.a])?, bearing(&fb[m.b])?))).collect::<Result<Vec<_>>>()?;
        let seed = u64::from(key[0]) << 32 | u64::from(key[1]);
        let prior = self.priors.get(&key).cloned();
        let sender = self.checked.0.clone();
        let check = move || {
            let verification = geometry::verify_guided(&rays, Some(&confidence), seed, prior.as_ref());
            // Nobody listens any more when the session is gone.
            let _ = sender.send(Checked { key, matches, verification });
        };
        self.checking.insert(key);
        if rayon::current_num_threads() > 1 { rayon::spawn(check) } else { check() }
        *(if fine { &mut self.times.verify_fine } else { &mut self.times.verify }) += elapsed_ms(started);
        Ok(())
    }

    /// The pairs of [`Session::queue_matches`] whose check has ended since the last call. With `wait`
    /// it returns once all have.
    pub fn verified(&mut self, wait: bool) -> Result<Vec<[usize; 2]>> {
        self.collect(wait)?;
        Ok(std::mem::take(&mut self.news))
    }

    fn collect(&mut self, wait: bool) -> Result<()> {
        let started = Instant::now();
        let fine = self.step == Step::FinePairs;
        while !self.checking.is_empty() {
            let checked = if wait { self.checked.1.recv().ok() } else { self.checked.1.try_recv().ok() };
            let Some(Checked { key, matches, verification }) = checked else { break };
            self.checking.remove(&key);
            let proposal = if self.temporal.contains(&key) { "loma-temporal-or-frozen" } else { "loma-vocabulary" };
            let pair = Pair { seed_matches: None, a: key[0], b: key[1], proposal: proposal.into(), matches, verification: verification? };
            (if fine { &mut self.fine_pairs } else { &mut self.pairs }).insert(key, pair);
            self.news.push(key.map(|id| id as usize - 1));
        }
        *(if fine { &mut self.times.verify_fine } else { &mut self.times.verify }) += elapsed_ms(started);
        Ok(())
    }

    /// Numbers of a pair that [`Session::add_matches`] or [`Session::add_completion_matches`] took.
    pub fn pair_counts(&self, a: usize, b: usize) -> Result<PairCounts> {
        let key = [body(a), body(b)];
        if self.step == Step::Completion {
            // Both searches may find the same match. They only look where the cameras allow one.
            let mut partner = vec![u32::MAX; self.dense.get(&key[0]).map_or(0, Vec::len)];
            let [near, line] = self.completion_matches(key);
            near.iter().for_each(|&(i, j, _)| partner[i as usize] = j);
            let matches = near.len() + line.iter().filter(|&&(i, j, _)| partner[i as usize] != j).count();
            return Ok(PairCounts { matches, inliers: matches, valid: matches > 0 });
        }
        let pair = self.matched(key)?;
        let Verification { label, inliers, .. } = &pair.verification;
        Ok(PairCounts { matches: pair.matches.len(), inliers: inliers.len(), valid: label == "valid_translation" })
    }

    /// Up to 48 verified matches of such a pair, spread over photo `a`: `xa, ya, xb, yb` each, from
    /// 0 to 1 of the photo's width and height.
    pub fn pair_sample(&self, a: usize, b: usize) -> Result<Vec<f32>> {
        let key = [body(a), body(b)];
        let size = |image: usize| -> Result<[f64; 2]> {
            let sensor = self.scene.sensor(self.scene.frames.get(image).context("no such photo")?.views[0].sensor_id)?;
            Ok([f64::from(sensor.width), f64::from(sensor.height)])
        };
        let (wide, other) = (size(a)?, size(b)?);
        let share = |u: f64, v: f64, [w, h]: [f64; 2]| [(u / w) as f32, (v / h) as f32];
        let places: Vec<[[f32; 2]; 2]> = if self.step == Step::Completion {
            let at = |id: u32, i: u32, size| {
                let key = &self.dense[&id][i as usize];
                share(f64::from(key.u), f64::from(key.v), size)
            };
            let matches = self.completion_matches(key).into_iter().flatten();
            matches.map(|&(i, j, _)| [at(key[0], i, wide), at(key[1], j, other)]).collect()
        } else {
            let pair = self.matched(key)?;
            let at = |id: u32, i: usize, size| {
                let f = &self.features[&id][i];
                share(f.u, f.v, size)
            };
            let verified = pair.verification.inliers.iter().map(|&i| &pair.matches[i]);
            verified.map(|m| [at(key[0], m.a, wide), at(key[1], m.b, other)]).collect()
        };
        let grid = if wide[0] >= wide[1] { [8, 6] } else { [6, 8] };
        Ok(spread(&places, grid, SAMPLE).into_iter().flat_map(|i| places[i].into_iter().flatten()).collect())
    }

    /// The pair as the running pass has it.
    fn matched(&self, key: [u32; 2]) -> Result<&Pair> {
        self.fine_pairs.get(&key).or_else(|| self.pairs.get(&key)).context("the pair has no matches yet")
    }

    /// Near and line matches that completion has of a pair so far.
    fn completion_matches(&self, key: [u32; 2]) -> [&[(u32, u32, f32)]; 2] {
        [&self.near_edges, &self.completion_edges].map(|edges| edges.get(&key).map_or(&[][..], Vec::as_slice))
    }

    /// Checks the matcher's output and brings it into the desktop's form: above the score limit,
    /// kept features only, ordered by the feature of `a`.
    fn accept(&self, a: usize, b: usize, matches: &[u32], confidence: &[f32]) -> Result<(Vec<Match>, Vec<f32>)> {
        ensure!(matches.len() == 2 * confidence.len(), "pair {a}, {b}: {} indices for {} confidences", matches.len(), confidence.len());
        let kept = |image: usize, feature: u32| -> Result<Option<usize>> {
            match &self.kept[image] {
                Some(map) => Ok(map.get(feature as usize).context("match refers to a missing feature")?.map(|i| i as usize)),
                None => {
                    ensure!((feature as usize) < self.features[&body(image)].len(), "match refers to a missing feature");
                    Ok(Some(feature as usize))
                }
            }
        };
        let mut rows = Vec::with_capacity(confidence.len());
        for (pair, &score) in matches.chunks_exact(2).zip(confidence) {
            ensure!((-1e-3..=1.01).contains(&score), "pair {a}, {b}: confidence {score} is not within 0..1");
            let score = score.clamp(0., 1.);
            if let (Some(i), Some(j)) = (kept(a, pair[0])?, kept(b, pair[1])?)
                && score >= self.options.min_score
            {
                rows.push((i, j, score));
            }
        }
        rows.sort_unstable_by_key(|&(i, j, _)| (i, j));
        let mut seen = BTreeSet::new();
        ensure!(
            rows.windows(2).all(|w| w[0].0 != w[1].0) && rows.iter().all(|&(_, j, _)| seen.insert(j)),
            "pair {a}, {b}: a feature is matched twice; only mutual matches are accepted",
        );
        Ok(rows.into_iter().map(|(i, j, s)| (Match { a: i, b: j, distance: 1. - s }, s)).unzip())
    }

    /// First pass: calibrates the focal length from the pairs, registers the photos and adjusts
    /// poses, points and camera together. Planned pairs without matches count as rejected.
    ///
    /// `progress` runs on this thread; returning `false` stops the call with an error. The stop
    /// flag is the desktop's, one for the process: other sessions running then stop too.
    pub fn reconstruct(&mut self, progress: impl FnMut(Progress) -> bool + 'static) -> Result<()> {
        ensure!(self.step == Step::Pairs, "reconstruct belongs after plan_pairs and its matches");
        self.collect(true)?;
        let started = Instant::now();
        let _listening = track_progress(self.scene.frames.len(), COARSE_STAGES, progress);
        let _watching = self.watch();
        let mut pairs: Vec<Pair> = self.pairs.values().cloned().collect();
        ensure!(
            pairs.iter().any(|p| p.verification.label == "valid_translation"),
            "no photo pair shows enough overlap and movement",
        );
        if self.options.capture == Capture::DualFisheye {
            let (mut scene, features, pairs, stats) =
                dual_fisheye::collapse_to_fisheye_rig_into(&self.scene, self.features.clone(), pairs)?;
            eprintln!("{}", serde_json::json!({"stage":"fisheye_rig_collapse","stats":stats}));
            let (mut model, _) = mapper::reconstruct_calibrated(&mut scene, &features, &pairs, None, checkpoint)?;
            if model.poses.len() >= 3 {
                ba::pinhole::refine(&mut model, &mut scene)?;
            }
            let rig = Solved { model, scene };
            self.coarse = Some(Solved { model: rig.model.clone(), scene: rig.scene.clone() }.per_photo(&self.scene)?);
            self.rig = Some(rig);
        } else {
            let mut scene = self.scene.clone();
            // Without EXIF the focal length can be 2-3x off; correct it before any pose is chosen.
            if let Some(event) = focal::initialize(&mut scene, &self.features, &mut pairs)? {
                eprintln!("{}", serde_json::json!({"stage":"focal_initialization","detail":event}));
            }
            let report = pair_graph::filter(&mut pairs, None);
            eprintln!("{}", serde_json::json!({"stage":"pair_graph_filter","detail":report}));
            let (mut model, _) = mapper::reconstruct_calibrated(&mut scene, &self.features, &pairs, None, checkpoint)?;
            if model.poses.len() >= 3 {
                ba::pinhole::refine(&mut model, &mut scene)?;
            }
            self.coarse = Some(Solved { model, scene });
        }
        self.step = Step::Coarse;
        self.show();
        self.times.reconstruct = elapsed_ms(started);
        Ok(())
    }

    /// Pairs the second pass still needs matches for. Pairs of the first pass are reused, so they
    /// are not listed. Empty, with a warning in [`Session::stats`], when the first pass registered
    /// under 95% of the photos: its poses cannot guide a second pass and it stays the result.
    pub fn plan_fine_pairs(&mut self) -> Result<Vec<[usize; 2]>> {
        ensure!(self.step == Step::Coarse, "plan_fine_pairs belongs after reconstruct");
        let started = Instant::now();
        let coarse = self.coarse.as_ref().context("no first pass")?;
        let planned = if coarse_to_fine::coverage_accepted(&self.scene, &coarse.model) {
            let candidates: Vec<Pair> = self.pairs.values().cloned().collect();
            match self.options.planner {
                Planner::Radius4 => coarse_to_fine::plan(&self.scene, &coarse.model, &candidates, true, self.options.min_shared),
                Planner::Coverage => coarse_to_fine::plan_coverage(&self.scene, &coarse.model, &candidates),
            }
        } else {
            Err(anyhow::anyhow!("only {} of {} photos were registered", coarse.model.poses.len(), self.scene.frames.len()))
        };
        let mut missing = BTreeSet::new();
        match planned {
            Ok(plan) => {
                self.priors = coarse_to_fine::relative_pose_priors(&coarse.model, &plan.pairs)?;
                for key in plan.pairs {
                    self.fine_plan.insert(key);
                    match self.pairs.get(&key) {
                        Some(pair) => {
                            self.fine_pairs.insert(key, pair.clone());
                        }
                        None => {
                            missing.insert(key);
                        }
                    }
                }
            }
            Err(error) => self.warnings.push(format!("no second pass: {error:#}")),
        }
        self.step = Step::FinePairs;
        self.times.plan_fine = elapsed_ms(started);
        Ok(image_pairs(&missing))
    }

    /// Second pass: maps the fine pairs from the first pass's poses. When it fails, the first
    /// pass stays the result and [`Session::stats`] says why.
    ///
    /// `progress` runs on this thread; returning `false` stops the call with an error.
    pub fn refine(&mut self, progress: impl FnMut(Progress) -> bool + 'static) -> Result<()> {
        ensure!(self.step == Step::FinePairs, "refine belongs after plan_fine_pairs and its matches");
        self.collect(true)?;
        let started = Instant::now();
        if !self.fine_plan.is_empty() {
            let _listening = track_progress(self.scene.frames.len(), FINE_STAGES, progress);
            let _watching = self.watch();
            let coarse = self.rig.as_ref().or(self.coarse.as_ref()).context("no first pass")?;
            let fine = self.fine_pairs.values().cloned().collect();
            let retained = self.pairs.values().cloned().collect();
            let refined = coarse_to_fine::refine(
                &self.scene, &coarse.scene, &self.features, fine, retained, &coarse.model, self.options.planner, checkpoint,
            );
            let refined = refined.and_then(|(model, scene, report)| Ok((Solved { model, scene }.per_photo(&self.scene)?, report)));
            match refined {
                Ok((solved, report)) => {
                    log::debug!("fine pass: {} pairs, {} from the first pass", report.pairs, report.retained_coarse_pairs);
                    self.fine = Some(solved);
                }
                Err(error) if STOP.load(Ordering::Relaxed) => return Err(error),
                Err(error) => self.warnings.push(format!("the second pass failed: {error:#}")),
            }
            self.show();
        }
        self.step = Step::Fine;
        self.times.refine = elapsed_ms(started);
        Ok(())
    }

    /// Gives a photo the features that completion matches: many more than the mapper's, which may
    /// be among them. `keypoints` and `rgb` are as in [`ImageInput`]; the caller keeps the
    /// descriptors. Every feature has to lie inside the photo.
    pub fn add_dense_keypoints(&mut self, image: usize, keypoints: &[f32], rgb: &[u8]) -> Result<()> {
        ensure!(self.step != Step::Completion, "completion is already planned");
        let frame = self.scene.frames.get(image).context("no such photo")?;
        let sensor = self.scene.sensor(frame.views[0].sensor_id)?;
        let n = keypoints.len() / 2;
        ensure!(keypoints.len() == 2 * n && rgb.len() == 3 * n, "{n} keypoints need {} colour bytes, got {}", 3 * n, rgb.len());
        let (w, h) = (sensor.width as f32, sensor.height as f32);
        ensure!(
            keypoints.chunks_exact(2).all(|p| (0.0..w).contains(&p[0]) && (0.0..h).contains(&p[1])),
            "photo {image}: a keypoint lies outside the photo",
        );
        let keys = keypoints
            .chunks_exact(2)
            .zip(rgb.chunks_exact(3))
            .map(|(p, c)| Keypoint { u: p[0], v: p[1], rgb: [c[0], c[1], c[2]] })
            .collect();
        self.dense.insert(frame.id, keys);
        Ok(())
    }

    /// Pairs to match for completion: those of the last pass whose photos both have a place and
    /// dense features, and stand apart.
    pub fn plan_completion(&mut self) -> Result<Vec<[usize; 2]>> {
        ensure!(self.step == Step::Fine, "plan_completion belongs after refine");
        let poses = &self.result()?.model.poses;
        let pairs = if self.fine.is_some() { &self.fine_plan } else { &self.plan };
        let usable = |id: &u32| poses.contains_key(id) && self.dense.get(id).is_some_and(|keys| keys.len() >= 2);
        let apart = |[a, b]: &[u32; 2]| relative(&poses[a], &poses[b]).translation.norm() >= 1e-8;
        self.completion_plan = pairs.iter().copied().filter(|p| p.iter().all(usable) && apart(p)).collect();
        self.step = Step::Completion;
        Ok(image_pairs(&self.completion_plan))
    }

    /// Viewing directions of a photo's dense features through the calibrated lens, unit length:
    /// `x, y, z, 0` each.
    pub fn completion_rays(&self, image: usize) -> Result<Vec<f32>> {
        let frame = self.scene.frames.get(image).context("no such photo")?;
        let sensor = self.result()?.scene.sensor(frame.views[0].sensor_id)?;
        let keys = self.dense.get(&frame.id).context("the photo has no dense features")?;
        let mut rays = Vec::with_capacity(4 * keys.len());
        for key in keys {
            let ray = sensor.bearing(f64::from(key.u), f64::from(key.v))?;
            rays.extend([ray.x as f32, ray.y as f32, ray.z as f32, 0.]);
        }
        Ok(rays)
    }

    /// Where photo `b` stands relative to photo `a`, as eight rows of four numbers: the essential
    /// matrix, the rotation from `a` to `b`, the translation that goes with it, and the centre of
    /// `b` as `a` sees it. The fourth number of the first row is how far a near match may lie from
    /// its predicted place, in the units of [`Session::completion_anchors`]; that of the others is
    /// 0, and so is this one for panoramas, which have no near matches.
    pub fn completion_geometry(&self, a: usize, b: usize) -> Result<[f32; 32]> {
        ensure!(self.completion_plan.contains(&[body(a), body(b)]), "pair {a}, {b} was not planned");
        let poses = &self.result()?.model.poses;
        let pose = relative(&poses[&body(a)], &poses[&body(b)]);
        let rotation = *pose.rotation.to_rotation_matrix().matrix();
        let essential = ba::skew(pose.translation.normalize()) * rotation;
        let mut rows = [0.; 32];
        for r in 0..3 {
            for c in 0..3 {
                rows[4 * r + c] = essential[(r, c)] as f32;
                rows[12 + 4 * r + c] = rotation[(r, c)] as f32;
            }
            rows[24 + r] = pose.translation[r] as f32;
            rows[28 + r] = pose.center()[r] as f32;
        }
        let sensor = self.result()?.scene.sensor(self.scene.frames[b].views[0].sensor_id)?;
        if self.options.capture != Capture::Panoramas {
            rows[3] = (NEAR_RADIUS * f64::from(sensor.width.max(sensor.height)) / sensor.params[0]) as f32;
        }
        Ok(rows)
    }

    /// Where the verified matches of a planned pair lie, `xa, ya, xb, yb` each: the points where
    /// the viewing directions meet the plane at distance 1 in front of their photo. A fisheye lens
    /// sees more than such a plane holds; its points lie as far from the centre as their angle from
    /// the axis says. The nearest of them tell where another feature of `a` went in `b`. Empty when
    /// there are too few, and for panoramas: the desktop makes no dense pairs of them either.
    pub fn completion_anchors(&self, a: usize, b: usize) -> Result<Vec<f32>> {
        let key = [body(a), body(b)];
        ensure!(self.completion_plan.contains(&key), "pair {a}, {b} was not planned");
        if self.options.capture == Capture::Panoramas {
            return Ok(vec![]);
        }
        let fisheye = self.options.capture == Capture::DualFisheye;
        let pairs = if self.fine.is_some() { &self.fine_pairs } else { &self.pairs };
        let verified = |p: &&Pair| p.verification.label == "valid_translation" && p.verification.inliers.len() >= MIN_ANCHORS;
        let Some(pair) = pairs.get(&key).filter(verified) else {
            return Ok(vec![]);
        };
        let scene = &self.result()?.scene;
        let mut anchors = Vec::with_capacity(4 * pair.verification.inliers.len());
        for &i in &pair.verification.inliers {
            let m = &pair.matches[i];
            for (id, feature) in [(key[0], m.a), (key[1], m.b)] {
                let f = &self.features[&id][feature];
                let ray = scene.sensor(f.sensor)?.bearing(f.u, f.v)?;
                let place = if fisheye {
                    let side = ray.x.hypot(ray.y);
                    let scale = if side > 1e-12 { side.atan2(ray.z) / side } else { 1. };
                    [ray.x * scale, ray.y * scale]
                } else {
                    [ray.x / ray.z, ray.y / ray.z]
                };
                anchors.extend(place.map(|v| v as f32));
            }
        }
        Ok(anchors)
    }

    /// Matches of a planned pair: `a0, b0, a1, b1, ...`, indices of dense features, with the
    /// squared distance of the unit-length descriptors each. `near` matches were searched around
    /// the places that the anchors predict, the others along the whole epipolar line.
    pub fn add_completion_matches(&mut self, a: usize, b: usize, matches: &[u32], distances: &[f32], near: bool) -> Result<()> {
        let key = [body(a), body(b)];
        ensure!(self.completion_plan.contains(&key), "pair {a}, {b} was not planned");
        ensure!(matches.len() == 2 * distances.len(), "pair {a}, {b}: {} indices for {} distances", matches.len(), distances.len());
        let (na, nb) = (self.dense[&key[0]].len() as u32, self.dense[&key[1]].len() as u32);
        ensure!(
            matches.chunks_exact(2).all(|m| m[0] < na && m[1] < nb) && distances.iter().all(|d| d.is_finite()),
            "pair {a}, {b}: a match refers to a missing feature",
        );
        let edges = matches.chunks_exact(2).zip(distances).map(|(m, &d)| (m[0], m[1], d)).collect();
        if near { &mut self.near_edges } else { &mut self.completion_edges }.insert(key, edges);
        Ok(())
    }

    /// Adds the points that the completion matches support. The cameras stay as they are.
    pub fn complete(&mut self) -> Result<completion::Report> {
        ensure!(self.step == Step::Completion, "complete belongs after plan_completion and its matches");
        let started = Instant::now();
        let near = std::mem::take(&mut self.near_edges);
        let line = std::mem::take(&mut self.completion_edges);
        let dense = std::mem::take(&mut self.dense);
        let Solved { model, scene } = self.fine.as_mut().or(self.coarse.as_mut()).context("nothing is reconstructed yet")?;
        let report = completion::complete(model, scene, &dense, &near, &line)?;
        self.completion_plan.clear();
        self.times.complete = elapsed_ms(started);
        self.show();
        Ok(report)
    }

    fn result(&self) -> Result<&Solved> {
        self.fine.as_ref().or(self.coarse.as_ref()).context("nothing is reconstructed yet")
    }

    /// The best model so far with its calibrated cameras.
    pub fn model(&self) -> Result<(&Model, &Scene)> {
        self.result().map(|r| (&r.model, &r.scene))
    }

    pub fn export(&self, lens: colmap::Lens) -> Result<colmap::Binaries> {
        let result = self.result()?;
        colmap::export(&result.model, &result.scene, lens)
    }

    pub fn cameras(&self, lens: colmap::Lens) -> Result<Vec<colmap::CameraPose>> {
        let result = self.result()?;
        colmap::cameras(&result.model, &result.scene, lens)
    }

    /// The model with every panorama as the views it is cut into: what [`colmap::export`] and
    /// [`colmap::cameras`] take.
    pub fn in_views(&self, views: &Views) -> Result<(Model, Scene)> {
        let Solved { model, scene } = self.result()?;
        let scene = views.scene(scene)?;
        Ok((projection::view_observations(model, &scene)?, scene))
    }

    /// How the first pairs were chosen (the desktop's planner report).
    pub fn plan_report(&self) -> &serde_json::Value {
        &self.plan_report
    }

    /// The verified pairs of the first pass, then those of the second (which repeat some).
    pub fn pairs(&self) -> [&BTreeMap<[u32; 2], Pair>; 2] {
        [&self.pairs, &self.fine_pairs]
    }

    /// The pairs of the second pass, with those reused from the first.
    pub fn fine_plan(&self) -> Vec<[usize; 2]> {
        image_pairs(&self.fine_plan)
    }

    pub fn stats(&self) -> Result<Stats> {
        let Solved { model, scene } = self.result()?;
        // The desktop sets no limits for panoramas.
        let panoramas = self.options.capture == Capture::Panoramas;
        let quality = if panoramas {
            serde_json::Value::Null
        } else {
            ba::pinhole::quality_at(model, scene, Some(self.options.feature_long_side))
        };
        let quality_passed = panoramas || quality["passed"] == true;
        let mut warnings = self.warnings.clone();
        if !quality_passed {
            warnings.push("the geometry is too inaccurate; the desktop app would not train on it".into());
        }
        let unmatched = self.plan.len() - self.pairs.len();
        if unmatched > 0 {
            warnings.push(format!("{unmatched} planned pairs never received matches"));
        }
        Ok(Stats {
            total_images: scene.frames.len(),
            registered_images: model.poses.len(),
            num_points: model.points.len(),
            verified_pairs: self.pairs.values().filter(|p| p.verification.label == "valid_translation").count(),
            mean_reproj_error_px: colmap::mean_error_px(model, scene)?,
            elapsed_ms: self.times.total(),
            pairs: self.pairs.len(),
            observations: model.points.iter().map(|p| p.observations.len()).sum(),
            pass: if self.fine.is_some() { "fine" } else { "coarse" },
            quality_passed,
            quality,
            sensors: scene.sensors.clone(),
            missing: scene.frames.iter().filter(|f| !model.poses.contains_key(&f.id)).map(|f| f.views[0].name.clone()).collect(),
            orientation: orientation::estimate(model, scene).ok(),
            warnings,
            stages_ms: self.times,
        })
    }
}

/// Where the mapper offers its model.
fn checkpoint(model: &Model, scene: &Scene) -> Result<()> {
    events::show(model, scene);
    Ok(())
}

/// Picks up to `most` matches so that every part of the first photo has its share: the first of
/// each cell of a `grid` (columns, rows), then the second of each, and so on.
fn spread(places: &[[[f32; 2]; 2]], grid: [usize; 2], most: usize) -> Vec<usize> {
    let mut seen = vec![0; grid[0] * grid[1]];
    let cell = |share: f32, cells: usize| ((share * cells as f32) as usize).min(cells - 1);
    let mut order: Vec<(usize, usize)> = places
        .iter()
        .enumerate()
        .map(|(i, [[x, y], _])| {
            let seen = &mut seen[cell(*y, grid[1]) * grid[0] + cell(*x, grid[0])];
            *seen += 1;
            (*seen, i)
        })
        .collect();
    order.sort_unstable();
    order.truncate(most);
    order.into_iter().map(|(_, i)| i).collect()
}

/// Pose of `b` as seen from `a`.
fn relative(a: &Pose, b: &Pose) -> Pose {
    let rotation = b.rotation * a.rotation.inverse();
    Pose { rotation, translation: b.translation - rotation * a.translation }
}

fn image_pairs(pairs: &BTreeSet<[u32; 2]>) -> Vec<[usize; 2]> {
    pairs.iter().map(|&[a, b]| [a as usize - 1, b as usize - 1]).collect()
}

/// Progress lines of the mapper that start a stage: text, name for the caller, share done.
type Stages = &'static [(&'static str, &'static str, f64)];

const MAPPED: &str = "mapper ";
/// One iteration of a bundle adjustment.
const ITERATION: &str = "\"stage\":\"ba_iteration\"";
const COARSE_STAGES: Stages = &[
    ("\"stage\":\"focal_initialization\"", "calibrating", 0.05),
    (MAPPED, "registering", 0.1),
    ("\"stage\":\"final_ba_start\"", "adjusting", 0.75),
    ("\"stage\":\"calibration_refine\"", "adjusting", 0.8),
];
const FINE_STAGES: Stages = &[
    ("\"stage\":\"coarse_support_pairs\"", "checking pairs", 0.02),
    ("\"stage\":\"pair_graph_filter\"", "adding points", 0.15),
    ("\"stage\":\"initial_ba_start\"", "adjusting", 0.25),
    (MAPPED, "registering", 0.35),
    ("\"stage\":\"final_ba_start\"", "adjusting", 0.45),
    ("\"stage\":\"point_completion_start\"", "adding points", 0.55),
    ("\"stage\":\"calibration_refine\"", "adjusting", 0.65),
];

/// Listens to the mapper while it lives; a stop request does not outlive it.
struct Tracking(#[allow(dead_code)] events::Guard);

impl Drop for Tracking {
    fn drop(&mut self) {
        STOP.store(false, Ordering::Relaxed);
    }
}

/// Turns the mapper's progress lines into [`Progress`] until the result is dropped.
fn track_progress(total: usize, stages: Stages, mut progress: impl FnMut(Progress) -> bool + 'static) -> Tracking {
    let mut state = Progress { stage: "starting", fraction: 0., registered: 0, total, points: 0 };
    // The stage the mapper is in, whose share the solver's iterations fill up.
    let mut current: Option<usize> = None;
    if !progress(state) {
        STOP.store(true, Ordering::Relaxed);
    }
    Tracking(events::listen(move |line| {
        if line.contains(ITERATION) {
            if let Some(index) = current
                && let Some(done) = iterated(line)
            {
                let start = stages[index].2;
                let end = stages.get(index + 1).map_or(1., |next| next.2);
                state.fraction = state.fraction.max(start + (end - start) * done);
            }
            if !progress(state) {
                STOP.store(true, Ordering::Relaxed);
            }
            return;
        }
        let Some(index) = stages.iter().position(|(text, ..)| if *text == MAPPED { line.starts_with(MAPPED) } else { line.contains(text) }) else {
            return;
        };
        // Solves between two registrations are short; their count says nothing about the stage.
        current = (stages[index].0 != MAPPED).then_some(index);
        let (text, stage, mut fraction) = stages[index];
        if text == MAPPED
            && let Some((registered, points)) = mapped(line)
        {
            (state.registered, state.points) = (registered, points);
            let end = stages.get(index + 1).map_or(1., |next| next.2);
            fraction += (end - fraction) * registered as f64 / total.max(1) as f64;
        }
        (state.stage, state.fraction) = (stage, state.fraction.max(fraction));
        if !progress(state) {
            STOP.store(true, Ordering::Relaxed);
        }
    }))
}

/// Share of the allowed solver iterations that a line `{"iteration":3,"of":120,…}` reports.
fn iterated(line: &str) -> Option<f64> {
    let value: serde_json::Value = serde_json::from_str(line).ok()?;
    Some(value["iteration"].as_f64()? / value["of"].as_f64()?.max(1.))
}

/// Registered photos and points of a line `mapper 12/80 bodies; inserted 7, 3456 points`.
fn mapped(line: &str) -> Option<(usize, usize)> {
    let registered = line.strip_prefix(MAPPED)?.split('/').next()?.parse().ok()?;
    let points = line.rsplit(", ").next()?.split(' ').next()?.parse().ok()?;
    Some((registered, points))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sample_reaches_every_part_of_the_photo_before_it_repeats_one() {
        // 300 matches in the first corner come before one in each of the other cells.
        let mut places = vec![[[0.01, 0.01], [0.5, 0.5]]; 300];
        places.extend((1..48).map(|c| [[((c % 8) as f32 + 0.5) / 8., ((c / 8) as f32 + 0.5) / 6.], [0., 0.]]));
        let chosen = spread(&places, [8, 6], 48);
        assert_eq!(chosen.iter().copied().collect::<BTreeSet<_>>(), (300..347).chain([0]).collect());
        assert_eq!(spread(&places[..60], [8, 6], 48), (0..48).collect::<Vec<_>>(), "all in one cell");
        assert_eq!(spread(&[[[1., 1.], [0., 0.]]], [8, 6], 48), [0], "the far edge belongs to the last cell");
        assert!(spread(&[], [8, 6], 48).is_empty());
    }
}
