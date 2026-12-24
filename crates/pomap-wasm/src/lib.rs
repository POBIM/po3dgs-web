// SPDX-License-Identifier: Apache-2.0
//! JavaScript bindings of [`pomap_core::Session`]. Runs in one worker and touches no files.
//!
//! There are two builds of it. A page that is not cross-origin isolated has no memory that workers
//! could share, so its build has one thread. The other one lets workers of the caller compute along,
//! see [`threads`]. Both give the same bytes.
//!
//! The calls block until they are done. `onProgress(stage, fraction, detail)` runs meanwhile;
//! returning `false` from it stops the call.

use js_sys::{Array, Float32Array, Function, Object, Reflect, Uint8Array, Uint32Array};
use pomap_core::{
    ImageInput, Options, Session,
    colmap::{self, Lens},
    projection::Views,
    scene::Sensor,
    session::Progress,
    sift,
    snapshot::Snapshot,
};
use serde::Serialize;
use std::sync::Once;
use wasm_bindgen::prelude::*;

#[cfg(any(test, target_feature = "atomics"))]
mod heap;

#[cfg(target_feature = "atomics")]
#[global_allocator]
static HEAP: heap::Heap = heap::Heap::new();

static INIT_HOOKS: Once = Once::new();

fn install_hooks() {
    INIT_HOOKS.call_once(|| {
        console_error_panic_hook::set_once();
        wasm_logger::init(wasm_logger::Config::new(log::Level::Warn));
    });
}

fn to_js_err(err: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&format!("{err:#}"))
}

/// Plain objects and `null`, not `Map` and `undefined`, so the result survives `postMessage`
/// and `JSON.stringify` unchanged.
fn to_js(value: &impl Serialize) -> Result<JsValue, JsValue> {
    value.serialize(&serde_wasm_bindgen::Serializer::json_compatible()).map_err(to_js_err)
}

fn flat(pairs: &[[usize; 2]]) -> Vec<u32> {
    pairs.iter().flatten().map(|&i| i as u32).collect()
}

fn lens(undistorted: Option<bool>) -> Lens {
    if undistorted.unwrap_or(false) { Lens::Undistorted } else { Lens::Original }
}

#[derive(Serialize)]
struct Detail {
    registered: usize,
    total: usize,
    points: usize,
}

/// Calls `on_progress`; only an explicit `false` stops. An exception in it is ignored.
fn reporter(on_progress: Option<Function>) -> impl FnMut(Progress) -> bool + 'static {
    move |p: Progress| {
        let Some(callback) = &on_progress else { return true };
        let detail = to_js(&Detail { registered: p.registered, total: p.total, points: p.points }).unwrap_or(JsValue::NULL);
        callback
            .call3(&JsValue::NULL, &JsValue::from_str(p.stage), &JsValue::from_f64(p.fraction), &detail)
            .map_or(true, |answer| answer != JsValue::FALSE)
    }
}

/// The snapshot as a plain object whose arrays are JavaScript's own, so that they can be transferred.
fn map_object(map: &Snapshot) -> Object {
    let object = Object::new();
    let up = map.up.map_or(JsValue::NULL, |up| Array::from_iter(up.map(JsValue::from_f64)).into());
    for (name, value) in [
        ("photos", Uint32Array::from(map.photos.as_slice()).into()),
        ("poses", Float32Array::from(map.poses.as_slice()).into()),
        ("fov", Float32Array::from(map.fov.as_slice()).into()),
        ("k", Float32Array::from(map.k.as_slice()).into()),
        ("points", Float32Array::from(map.points.as_slice()).into()),
        ("colors", Uint8Array::from(map.colors.as_slice()).into()),
        ("up", up),
    ] {
        // A new plain object takes any property.
        let _ = Reflect::set(&object, &JsValue::from_str(name), &value);
    }
    object
}

/// One reconstruction. Call in this order: `addImage` for every photo, `planPairs`, `addMatches`
/// for every planned pair, `reconstruct`, `planFinePairs`, `addMatches` for those, `refine`,
/// `output`. Then `free()`. For many more points, `addDenseKeypoints` for every photo and, after
/// `refine`, `planCompletion`, `addCompletionMatches` and `complete`.
#[wasm_bindgen]
pub struct PomapSession {
    inner: Session,
}

#[wasm_bindgen]
impl PomapSession {
    /// `options` is JSON with any of the fields of `pomap_core::Options`; the rest keep the
    /// desktop app's values.
    #[wasm_bindgen(constructor)]
    pub fn new(options: Option<String>) -> Result<PomapSession, JsValue> {
        install_hooks();
        let options: Options = match options {
            Some(text) if !text.trim().is_empty() => serde_json::from_str(&text).map_err(to_js_err)?,
            _ => Options::default(),
        };
        Ok(Self { inner: Session::new(options).map_err(to_js_err)? })
    }

    /// Calls `listener` with `{photos, poses, fov, k, points, colors, up}` while `reconstruct` and
    /// `refine` run, about once a second, and at the end of those two and of `complete`. The arrays
    /// are described at `pomap_core::snapshot::Snapshot` and belong to the listener, which must not
    /// call this session. An exception in it is ignored.
    #[wasm_bindgen(js_name = onMap)]
    pub fn on_map(&mut self, listener: Function) {
        self.inner.on_map(move |map| {
            let _ = listener.call1(&JsValue::NULL, &map_object(&map));
        });
    }

    /// Adds the next photo in capture order and returns its index.
    ///
    /// `keypoints` holds x, y in pixels of the photo (the centre of the first pixel is 0.5, 0.5),
    /// `descriptors` 256 values (128 for SIFT) and `rgb` 3 bytes per feature, strongest feature first. Leave
    /// `focalPx` out when the focal length is unknown.
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name = addImage)]
    pub fn add_image(
        &mut self,
        name: &str,
        width: u32,
        height: u32,
        keypoints: &[f32],
        scores: &[f32],
        descriptors: &[f32],
        rgb: &[u8],
        #[wasm_bindgen(js_name = focalPx)] focal_px: Option<f64>,
    ) -> Result<u32, JsValue> {
        let image = ImageInput { name, width, height, focal_px, keypoints, scores, descriptors, rgb };
        self.inner.add_image(&image).map(|i| i as u32).map_err(to_js_err)
    }

    /// Photo pairs to match first: `[a0, b0, a1, b1, ...]`.
    #[wasm_bindgen(js_name = planPairs)]
    pub fn plan_pairs(&mut self) -> Result<Vec<u32>, JsValue> {
        self.inner.plan_pairs().map(|p| flat(&p)).map_err(to_js_err)
    }

    /// Verifies the matches of one planned pair: `[i0, j0, i1, j1, ...]`, feature indices of photo
    /// `a` and `b`, mutual, with one confidence (0..1) each. Returns the number that fit the
    /// relative pose, 0 when the pair is rejected. Call it for pairs without matches too.
    #[wasm_bindgen(js_name = addMatches)]
    pub fn add_matches(&mut self, a: u32, b: u32, matches: &[u32], confidence: &[f32]) -> Result<u32, JsValue> {
        self.inner.add_matches(a as usize, b as usize, matches, confidence).map(|n| n as u32).map_err(to_js_err)
    }

    /// `addMatches`, but where there are more threads the check goes on after the call returns.
    #[wasm_bindgen(js_name = queueMatches)]
    pub fn queue_matches(&mut self, a: u32, b: u32, matches: &[u32], confidence: &[f32]) -> Result<(), JsValue> {
        self.inner.queue_matches(a as usize, b as usize, matches, confidence).map_err(to_js_err)
    }

    /// Pairs of `queueMatches`, like `planPairs`, whose check has ended since the last call; with
    /// `wait` it returns once all have.
    pub fn verified(&mut self, wait: bool) -> Result<Vec<u32>, JsValue> {
        self.inner.verified(wait).map(|p| flat(&p)).map_err(to_js_err)
    }

    /// Matches, verified matches and 1 or 0 for a valid pair, of a pair that `addMatches` or
    /// `addCompletionMatches` took.
    #[wasm_bindgen(js_name = pairCounts)]
    pub fn pair_counts(&self, a: u32, b: u32) -> Result<Vec<u32>, JsValue> {
        let counts = self.inner.pair_counts(a as usize, b as usize).map_err(to_js_err)?;
        Ok(vec![counts.matches as u32, counts.inliers as u32, counts.valid.into()])
    }

    /// Up to 48 verified matches of such a pair, spread over the photo: xa, ya, xb, yb each, from 0
    /// to 1 of the photo.
    #[wasm_bindgen(js_name = pairSample)]
    pub fn pair_sample(&self, a: u32, b: u32) -> Result<Vec<f32>, JsValue> {
        self.inner.pair_sample(a as usize, b as usize).map_err(to_js_err)
    }

    /// First pass.
    pub fn reconstruct(&mut self, #[wasm_bindgen(js_name = onProgress)] on_progress: Option<Function>) -> Result<(), JsValue> {
        self.inner.reconstruct(reporter(on_progress)).map_err(to_js_err)
    }

    /// Pairs to match for the second pass, like `planPairs`; may be empty.
    #[wasm_bindgen(js_name = planFinePairs)]
    pub fn plan_fine_pairs(&mut self) -> Result<Vec<u32>, JsValue> {
        self.inner.plan_fine_pairs().map(|p| flat(&p)).map_err(to_js_err)
    }

    /// Second pass. When it cannot improve on the first, the first stays the result and
    /// `stats().warnings` says why.
    pub fn refine(&mut self, #[wasm_bindgen(js_name = onProgress)] on_progress: Option<Function>) -> Result<(), JsValue> {
        self.inner.refine(reporter(on_progress)).map_err(to_js_err)
    }

    /// Gives a photo the many features that only completion uses; `keypoints` and `rgb` as in
    /// `addImage`. Their descriptors stay with the caller.
    #[wasm_bindgen(js_name = addDenseKeypoints)]
    pub fn add_dense_keypoints(&mut self, image: u32, keypoints: &[f32], rgb: &[u8]) -> Result<(), JsValue> {
        self.inner.add_dense_keypoints(image as usize, keypoints, rgb).map_err(to_js_err)
    }

    /// After `refine`: pairs to match again now that the cameras are known, like `planPairs`.
    #[wasm_bindgen(js_name = planCompletion)]
    pub fn plan_completion(&mut self) -> Result<Vec<u32>, JsValue> {
        self.inner.plan_completion().map(|p| flat(&p)).map_err(to_js_err)
    }

    /// Viewing directions of a photo's dense features: x, y, z, 0 each.
    #[wasm_bindgen(js_name = completionRays)]
    pub fn completion_rays(&self, image: u32) -> Result<Vec<f32>, JsValue> {
        self.inner.completion_rays(image as usize).map_err(to_js_err)
    }

    /// 32 numbers, rows of four: essential matrix, rotation, translation, centre of `b` in `a`. The
    /// fourth number is how far a near match may lie from its predicted place.
    #[wasm_bindgen(js_name = completionGeometry)]
    pub fn completion_geometry(&self, a: u32, b: u32) -> Result<Vec<f32>, JsValue> {
        self.inner.completion_geometry(a as usize, b as usize).map(|rows| rows.to_vec()).map_err(to_js_err)
    }

    /// The pair's verified matches, xa, ya, xb, yb each, that predict where other features went.
    #[wasm_bindgen(js_name = completionAnchors)]
    pub fn completion_anchors(&self, a: u32, b: u32) -> Result<Vec<f32>, JsValue> {
        self.inner.completion_anchors(a as usize, b as usize).map_err(to_js_err)
    }

    /// Matches of a pair of `planCompletion`, with the squared distance of the descriptors each:
    /// those `near` the places that the anchors predict, or those along the whole epipolar line.
    #[wasm_bindgen(js_name = addCompletionMatches)]
    pub fn add_completion_matches(&mut self, a: u32, b: u32, matches: &[u32], distances: &[f32], near: bool) -> Result<(), JsValue> {
        self.inner.add_completion_matches(a as usize, b as usize, matches, distances, near).map_err(to_js_err)
    }

    /// Adds the points these matches support and returns the numbers.
    pub fn complete(&mut self) -> Result<JsValue, JsValue> {
        to_js(&self.inner.complete().map_err(to_js_err)?)
    }

    /// The model so far, valid after `reconstruct` and better after `refine`. By default its
    /// cameras are SIMPLE_RADIAL and describe the photos as they are. With `undistorted` they are
    /// SIMPLE_PINHOLE and describe photos passed through `undistort`.
    pub fn output(&self, undistorted: Option<bool>) -> Result<PomapOutput, JsValue> {
        let lens = lens(undistorted);
        let binaries = self.inner.export(lens).map_err(to_js_err)?;
        Ok(PomapOutput {
            binaries,
            stats: to_js(&self.inner.stats().map_err(to_js_err)?)?,
            cameras: to_js(&self.inner.cameras(lens).map_err(to_js_err)?)?,
        })
    }

    /// The same for a session with the option `panoramas`. Its cameras are PINHOLE and describe the
    /// flat views of every panorama; `views` is JSON as `pomap_core::projection::Views` has it, the
    /// same that the pictures were made with.
    #[wasm_bindgen(js_name = outputViews)]
    pub fn output_views(&self, views: &str) -> Result<PomapOutput, JsValue> {
        let views: Views = serde_json::from_str(views).map_err(to_js_err)?;
        let (model, scene) = self.inner.in_views(&views).map_err(to_js_err)?;
        Ok(PomapOutput {
            binaries: colmap::export(&model, &scene, Lens::Original).map_err(to_js_err)?,
            stats: to_js(&self.inner.stats().map_err(to_js_err)?)?,
            cameras: to_js(&colmap::cameras(&model, &scene, Lens::Original).map_err(to_js_err)?)?,
        })
    }
}

/// A model as COLMAP binaries, with its numbers.
#[wasm_bindgen]
pub struct PomapOutput {
    binaries: colmap::Binaries,
    stats: JsValue,
    cameras: JsValue,
}

#[wasm_bindgen]
impl PomapOutput {
    #[wasm_bindgen(js_name = camerasBin)]
    pub fn cameras_bin(&self) -> Uint8Array {
        Uint8Array::from(self.binaries.cameras.as_slice())
    }

    #[wasm_bindgen(js_name = imagesBin)]
    pub fn images_bin(&self) -> Uint8Array {
        Uint8Array::from(self.binaries.images.as_slice())
    }

    #[wasm_bindgen(js_name = points3dBin)]
    pub fn points3d_bin(&self) -> Uint8Array {
        Uint8Array::from(self.binaries.points3d.as_slice())
    }

    pub fn stats(&self) -> JsValue {
        self.stats.clone()
    }

    pub fn cameras(&self) -> JsValue {
        self.cameras.clone()
    }
}

/// `rgba` of a photo without the radial distortion `k` (from `cameras()[i]` of an output made
/// without `undistorted`). Pixels without a source are transparent.
#[wasm_bindgen]
pub fn undistort(rgba: &[u8], width: u32, height: u32, focal: f64, cx: f64, cy: f64, k: f64) -> Result<Vec<u8>, JsValue> {
    let sensor = Sensor {
        id: 1,
        model: "SIMPLE_RADIAL".into(),
        width,
        height,
        params: vec![focal, cx, cy, k],
        body_from_sensor_qwxyz: [1., 0., 0., 0.],
        body_from_sensor_xyz: [0.; 3], known: None,
    };
    pomap_core::undistort::rgba(&sensor, rgba).map_err(to_js_err)
}

/// Features of one image from [`extract_sift`], ready for `addImage`.
#[wasm_bindgen]
pub struct SiftFeatures {
    inner: sift::SiftFeatures,
}

#[wasm_bindgen]
impl SiftFeatures {
    pub fn keypoints(&self) -> Vec<f32> {
        self.inner.keypoints.clone()
    }

    pub fn scores(&self) -> Vec<f32> {
        self.inner.scores.clone()
    }

    pub fn descriptors(&self) -> Vec<f32> {
        self.inner.descriptors.clone()
    }

    pub fn rgb(&self) -> Vec<u8> {
        self.inner.rgb.clone()
    }
}

/// SIFT features of an RGBA image, for browsers that cannot run LoMa.
#[wasm_bindgen(js_name = extractSift)]
pub fn extract_sift(rgba: &[u8], width: u32, height: u32, max_features: u32) -> Result<SiftFeatures, JsValue> {
    install_hooks();
    Ok(SiftFeatures { inner: sift::extract(rgba, width, height, max_features as usize).map_err(to_js_err)? })
}

/// Matches of two images' SIFT descriptors as `addMatches` takes them.
#[wasm_bindgen(js_name = matchSift)]
pub fn match_sift(a: &[f32], b: &[f32], ratio: f32) -> Vec<u32> {
    sift::match_descriptors(a, b, ratio).into_flattened()
}

/// Threads of the build that has them. The caller starts the workers, as only it knows their script:
/// each one sets up this module with the `threadSetup` of the first, says that it is there and calls
/// `runThread`, which does not return. Then the first calls `startThreads`.
#[cfg(target_feature = "atomics")]
pub mod threads {
    use super::{install_hooks, to_js_err};
    use js_sys::Array;
    use rayon::{ThreadBuilder, ThreadPoolBuilder};
    use std::sync::{Condvar, Mutex, PoisonError};
    use wasm_bindgen::prelude::*;

    static WAITING: Mutex<Vec<ThreadBuilder>> = Mutex::new(vec![]);
    static ADDED: Condvar = Condvar::new();

    /// The module and the memory that a thread needs.
    #[wasm_bindgen(js_name = threadSetup)]
    pub fn setup() -> Array {
        Array::of2(&wasm_bindgen::module(), &wasm_bindgen::memory())
    }

    #[wasm_bindgen(js_name = runThread)]
    pub fn run() {
        install_hooks();
        let mut waiting = WAITING.lock().unwrap_or_else(PoisonError::into_inner);
        let thread = loop {
            if let Some(thread) = waiting.pop() {
                break thread;
            }
            waiting = ADDED.wait(waiting).unwrap_or_else(PoisonError::into_inner);
        };
        drop(waiting);
        thread.run();
    }

    /// Hands the `count` workers their part. Blocks until all have it.
    #[wasm_bindgen(js_name = startThreads)]
    pub fn start(count: usize) -> Result<(), JsValue> {
        let hand_out = |thread| {
            WAITING.lock().unwrap_or_else(PoisonError::into_inner).push(thread);
            ADDED.notify_one();
            Ok(())
        };
        ThreadPoolBuilder::new().num_threads(count).spawn_handler(hand_out).build_global().map_err(to_js_err)
    }
}

/// Bytes of WebAssembly memory in use or kept for reuse; it never shrinks, so this is the peak.
#[wasm_bindgen(js_name = memoryBytes)]
pub fn memory_bytes() -> f64 {
    #[cfg(target_arch = "wasm32")]
    {
        core::arch::wasm32::memory_size(0) as f64 * 65536.
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        0.
    }
}
