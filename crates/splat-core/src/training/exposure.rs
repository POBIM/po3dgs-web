//! Six learned values per capture: RGB log-gain and bias, shared by its virtual faces.
use burn::tensor::{Device, Tensor, s};
use crate::optimization::adam::{AdamScaled, AdamState};

pub(crate) fn group(name: &str) -> String {
    if let Some((body, face)) = name.rsplit_once("_face_") {
        let index = face.split('.').next().unwrap_or("");
        let base = body.rsplit('/').next().unwrap_or(body);
        if base.strip_prefix("body_").is_some_and(|n| !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit()))
            && !index.is_empty() && index.bytes().all(|c| c.is_ascii_digit()) {
            return body.into();
        }
    }
    name.into()
}

/// Joins two single-row tensors along columns without `Tensor::cat`, avoiding
/// a Metal CubeCL bug where `Tensor::cat` on tiny `[1, N]` rows can read stale
/// words from neighboring GPU buffers (see `anchor_veils`).
pub(crate) fn join_row(a: Tensor<2>, b: Tensor<2>) -> Tensor<2> {
    let na = a.dims()[1];
    let nb = b.dims()[1];
    let out = Tensor::zeros([1, na + nb], &a.device());
    out.slice_assign(s![0..1, 0..na], a)
        .slice_assign(s![0..1, na..na + nb], b)
}

/// Replaces NaN/Inf values in `t` with `0.0` on-device.
fn sanitize_zero(t: Tensor<2>) -> Tensor<2> {
    let bad = t.clone().is_nan().bool_or(t.clone().is_inf());
    t.mask_fill(bad, 0.0)
}

pub(crate) struct Correction {
    pub params: Tensor<2>,
    pub adam: AdamState<2>,
}
impl Correction {
    pub fn new(device: &Device) -> Self {
        Self { params: Tensor::zeros([2,3], device).require_grad(), adam: AdamState::new(None, false) }
    }
    pub fn update(&mut self, gradient: Tensor<2>) {
        let old = self.params.clone().inner();
        let gradient = sanitize_zero(gradient);
        let p = AdamScaled::new(1e-8).step(0.01, old.clone(), &gradient, &mut self.adam);
        let gain = p.clone().slice(s![0..1,..]).clamp(-1.3862944, 1.3862944);
        let bias = p.slice(s![1..2,..]).clamp(-0.25, 0.25);
        let next = Tensor::zeros([2, 3], &old.device())
            .slice_assign(s![0..1, ..], gain)
            .slice_assign(s![1..2, ..], bias);
        let bad = next.clone().is_nan().bool_or(next.clone().is_inf());
        let next = next.mask_where(bad, old);
        self.params = Tensor::from_inner(next).require_grad();
    }
}

pub(crate) fn apply(image: Tensor<3>, params: Tensor<2>) -> Tensor<3> {
    Tensor::from_dispatch(
        <burn::backend::Dispatch as super::exposure_gpu::ExposureOps>::exposure_forward(
            image.into_dispatch(),
            params.into_dispatch(),
        ),
    )
}

// ---- Exposure v2: per-frame EV + colour gains, per-camera radial vignetting ----

/// Vignetting factor bounds; the kernel clamps to the same range and passes
/// no gradient to the polynomial where it clamps.
#[cfg(test)]
pub(crate) const VIGNETTE_MIN: f32 = 0.05;
#[cfg(test)]
pub(crate) const VIGNETTE_MAX: f32 = 8.0;
/// Frame row: EV (applied as 2^EV) and RGB log-gains around 1.
pub(crate) const FRAME_WIDTH: usize = 4;
/// Camera row: a1, a2, a3 of v(r) = 1 + a1 r^2 + a2 r^4 + a3 r^6.
pub(crate) const VIGNETTE_WIDTH: usize = 3;
// Adam learning rates (per column) and value limits.
const FRAME_LR: [f32; FRAME_WIDTH] = [0.01, 0.005, 0.005, 0.005];
const FRAME_LIMIT: [f32; FRAME_WIDTH] = [3.0, 0.5, 0.5, 0.5];
const VIGNETTE_LR: [f32; VIGNETTE_WIDTH] = [0.002, 0.002, 0.002];
const VIGNETTE_LIMIT: [f32; VIGNETTE_WIDTH] = [2.0, 4.0, 4.0];
/// Regularization weights: EV is nearly free (zero-mean gauge holds it),
/// colour gains are held near 1 so a common shift lands in EV, and the
/// vignette is mildly pulled to flat.
pub(crate) const EV_REG: f32 = 1e-5;
/// Version 4: a frame row's veil, RGB light added after the exposure (flare and
/// veiling glare from facing the sun). Absolute, not re-centered: zero is no veil.
/// A row trains only when its image is drawn, a few dozen times in a run; at 0.01
/// it learned 30% of a synthetic veil, at 0.03 about half (the view-dependent colour
/// of the splats keeps the rest), 0.1 was no better.
pub(crate) const VEIL_WIDTH: usize = 3;
const VEIL_LR: [f32; VEIL_WIDTH] = [0.03; VEIL_WIDTH];
const VEIL_LIMIT: [f32; VEIL_WIDTH] = [0.3; VEIL_WIDTH];
/// The least veiled frames have none: rows are applied minus this low quantile of
/// all trained rows (per channel). A veil common to every frame is the scene's own
/// colour; without the anchor it drifted there (+0.06 on every frame of a clean
/// synthetic street, raw renders 5 dB off). A paired 360 rig always has a lens with
/// the sun behind it, so a quarter of the rows are clean; a lower quantile of noisy
/// rows sat below zero and darkened clean scenes (courtyard: 0.05 cost 0.7 dB, 0.25
/// cost 0.16 dB).
pub(crate) const VEIL_FLOOR_QUANTILE: f32 = 0.25;

/// Per-channel [`VEIL_FLOOR_QUANTILE`] of veil rows.
pub(crate) fn veil_floor(rows: &[[f32; VEIL_WIDTH]]) -> [f32; VEIL_WIDTH] {
    if rows.is_empty() { return [0.; VEIL_WIDTH]; }
    std::array::from_fn(|c| {
        let mut v: Vec<f32> = rows.iter().map(|r| r[c]).collect();
        let k = ((v.len() - 1) as f32 * VEIL_FLOOR_QUANTILE) as usize;
        *v.select_nth_unstable_by(k, f32::total_cmp).1
    })
}

/// Holds the veil near zero, so it takes only light the scene cannot explain.
pub(crate) const VEIL_REG: f32 = 1e-3;
pub(crate) const GAIN_REG: f32 = 1e-3;
pub(crate) const VIGNETTE_REG: f32 = 1e-3;

// ---- Exposure v5: per-frame 3D bilateral grid (8x8 spatial x 4 luminance x 12 affine) ----
pub(crate) const BG_X: usize = 8;
pub(crate) const BG_Y: usize = 8;
pub(crate) const BG_L: usize = 4;
pub(crate) const BG_CELLS: usize = BG_X * BG_Y * BG_L;
pub(crate) const BG_WIDTH: usize = 12;
pub(crate) const BG_START_STEP: u32 = 500;
const BG_LR: f32 = 0.005;
const BG_TV_REG: f32 = 5e-3;
const BG_ID_REG: f32 = 1e-3;
const BG_LIMIT: [f32; BG_WIDTH] = [
    0.35, 0.35, 0.35, 0.15,
    0.35, 0.35, 0.35, 0.15,
    0.35, 0.35, 0.35, 0.15,
];

/// `<sensor>_<digits>` (`front_000123.jpg`) or `<sensor>/<digits>` paired
/// fisheye names: (directory prefix, sensor, capture index).
fn paired(name: &str) -> Option<(String, String, &str)> {
    let (dir, file) = name.rsplit_once(['/', '\\']).map_or(("", name), |(d, f)| (d, f));
    let stem = file.split('.').next().unwrap_or("");
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit());
    let sensor = |s: &str| matches!(s.to_ascii_lowercase().as_str(), "front" | "back");
    let prefix = |d: &str| if d.is_empty() { String::new() } else { format!("{d}/") };
    if let Some((s, index)) = stem.split_once('_')
        && sensor(s) && digits(index)
    {
        return Some((prefix(dir), s.to_ascii_lowercase(), index));
    }
    if digits(stem) {
        let (parent, s) = dir.rsplit_once(['/', '\\']).map_or(("", dir), |(p, s)| (p, s));
        if sensor(s) {
            return Some((prefix(parent), s.to_ascii_lowercase(), stem));
        }
    }
    None
}

fn is_face(name: &str) -> bool {
    group(name) != name
}

/// Per-frame exposure group: panorama faces share their body, paired fisheye
/// images share their capture instant, everything else is its own frame.
/// Keys never carry a file extension, so they cannot collide with image names.
pub(crate) fn frame_key(name: &str) -> String {
    match paired(name) {
        Some((prefix, _, index)) => format!("{prefix}frame_{index}"),
        None => group(name),
    }
}

/// The frame row of an image under `version`: from 3 on, each lens of a paired
/// fisheye capture has its own row (the two sensors meter on their own: measured
/// up to 0.77 EV apart in one capture), otherwise [`frame_key`].
pub(crate) fn frame_key_for(name: &str, version: u32) -> String {
    match paired(name) {
        Some((prefix, sensor, index)) if version >= 3 => format!("{prefix}{sensor}_{index}"),
        _ => frame_key(name),
    }
}

/// Physical camera for vignetting: the fisheye sensor, else the shared
/// intrinsics. Panorama faces are reprojections with no lens of their own.
pub(crate) fn camera_key(name: &str, camera: &crate::dataset::camera::Camera) -> Option<String> {
    if let Some((prefix, sensor, _)) = paired(name) {
        return Some(format!("{prefix}{sensor}"));
    }
    if is_face(name) {
        return None;
    }
    Some(format!(
        "camera:{:?}:{:.6}:{:.6}:{:.6}:{:.6}",
        camera.camera_model, camera.fov_x, camera.fov_y, camera.center_uv.x, camera.center_uv.y
    ))
}

/// Vignetting geometry of a view: principal point in pixels and the inverse
/// normalization radius (half-diagonal; the inscribed image circle for fisheye).
pub(crate) fn geometry(camera: &crate::dataset::camera::Camera, width: u32, height: u32) -> [f32; 3] {
    use crate::rendering::kernels::camera_model::CameraModel::*;
    let center = camera.center(glam::uvec2(width, height));
    let (w, h) = (width as f32, height as f32);
    let radius = match camera.camera_model {
        KannalaBrandt4(_) | ThinPrismFisheye(_) => 0.5 * w.min(h),
        _ => 0.5 * (w * w + h * h).sqrt(),
    };
    [center.x, center.y, 1. / radius.max(1.)]
}

/// Vignetting geometry of what a view shows: its own, or for a training patch the whole
/// frame's, with the principal point moved into the patch.
pub(crate) fn view_geometry(view: &crate::dataset::View) -> [f32; 3] {
    match &view.patch {
        None => geometry(&view.camera, view.width, view.height),
        Some(p) => {
            let [cx, cy, inv_radius] = geometry(&p.full_camera, p.full_width, p.full_height);
            [cx - p.x as f32, cy - p.y as f32, inv_radius]
        }
    }
}

/// v(r) = 1 + a1 r^2 + a2 r^4 + a3 r^6, clamped positive. CPU mirror of the kernel.
#[cfg(test)]
pub(crate) fn vignette(r2: f32, a: [f32; 3]) -> f32 {
    (1. + r2 * (a[0] + r2 * (a[1] + r2 * a[2]))).clamp(VIGNETTE_MIN, VIGNETTE_MAX)
}

/// One learned row with its own Adam state; per-column learning rates live in
/// the Adam scaling so checkpoints carry them.
pub(crate) struct Learned {
    pub params: Tensor<2>,
    pub adam: AdamState<2>,
}
impl Learned {
    fn new(lr: &[f32], device: &Device) -> Self {
        Self::new_rows(1, lr, device)
    }
    fn new_rows(rows: usize, lr: &[f32], device: &Device) -> Self {
        let scale = Tensor::<1>::from_floats(lr, &device.clone().inner()).reshape([1, lr.len() as i32]);
        Self { params: Tensor::zeros([rows, lr.len()], device).require_grad(), adam: AdamState::new(Some(scale), false) }
    }
    fn update(&mut self, gradient: Tensor<2>, limit: &[f32]) {
        let old = self.params.clone().inner();
        let gradient = sanitize_zero(gradient);
        let p = AdamScaled::new(1e-8).step(1.0, old.clone(), &gradient, &mut self.adam);
        let lim = Tensor::<1>::from_floats(limit, &p.device()).reshape([1, limit.len() as i32]);
        let p = (p / lim.clone()).clamp(-1., 1.) * lim;
        let bad = p.clone().is_nan().bool_or(p.clone().is_inf());
        let p = p.mask_where(bad, old);
        self.params = Tensor::from_inner(p).require_grad();
    }
}

/// Exposure v2 training state. Frame parameters are stored raw; the applied
/// value is raw minus the mean over all `frame_count` frames (unsampled frames
/// count as zero). Adam steps do not depend on the parameter value, so this
/// equals re-centering every frame after each update, at O(1) cost per step.
pub(crate) struct ExposureV2 {
    pub frames: std::collections::BTreeMap<String, Learned>,
    pub cameras: std::collections::BTreeMap<String, Learned>,
    /// Sum of raw frame rows on the inner device, `[1, FRAME_WIDTH]`.
    pub frame_sum: Option<Tensor<2>>,
    pub frame_count: usize,
    /// Cameras shared by at least two views; others get no vignette.
    pub vignette_cameras: std::collections::BTreeSet<String>,
    /// `Config::exposure_version`: decides the frame rows, see [`frame_key_for`].
    pub version: u32,
    /// Version 4: per frame row, the veil added after the exposure.
    pub veils: std::collections::BTreeMap<String, Learned>,
    /// Version 5: per frame row, a `[BG_CELLS, BG_WIDTH]` delta-from-identity 3D bilateral grid.
    pub bilateral_grids: std::collections::BTreeMap<String, Learned>,
    /// [`veil_floor`] of the rows, refreshed by [`Self::anchor_veils`].
    pub veil_floor: [f32; VEIL_WIDTH],
    /// Version 3: the EV a frame row starts from (see `exposure_init`), zero mean
    /// over the frames. Rows are still created on first use; a frame not yet
    /// sampled counts with its seed in the mean.
    pub seeds: std::collections::BTreeMap<String, f32>,
}
impl ExposureV2 {
    pub fn key(&self, name: &str) -> String { frame_key_for(name, self.version) }

    /// Starts every frame row from the per-view EV estimates (`None`: unknown, zero).
    /// Call before the first step or a restore.
    pub fn seed(&mut self, views: &[crate::dataset::View], ev: &[Option<f32>]) {
        let mut rows = std::collections::BTreeMap::<String, (f32, u32)>::new();
        for (view, ev) in views.iter().zip(ev) {
            let row = rows.entry(self.key(&view.name)).or_default();
            if let Some(ev) = ev { row.0 += ev; row.1 += 1; }
        }
        let limit = FRAME_LIMIT[0];
        let mut seeds: Vec<(String, f32)> = rows.into_iter()
            .map(|(key, (sum, n))| (key, if n > 0 { (sum / n as f32).clamp(-limit, limit) } else { 0. })).collect();
        let mean = seeds.iter().map(|(_, v)| *v).sum::<f32>() / seeds.len().max(1) as f32;
        for (_, v) in &mut seeds { *v -= mean; }
        self.seeds = seeds.into_iter().collect();
    }

    pub fn new(views: &[crate::dataset::View], version: u32) -> Self {
        let frames: std::collections::BTreeSet<_> = views.iter().map(|v| frame_key_for(&v.name, version)).collect();
        let mut cameras = std::collections::BTreeMap::<String, usize>::new();
        for v in views {
            if let Some(k) = camera_key(&v.name, &v.camera) {
                *cameras.entry(k).or_default() += 1;
            }
        }
        Self {
            frames: Default::default(),
            cameras: Default::default(),
            frame_sum: None,
            frame_count: frames.len().max(1),
            vignette_cameras: cameras.into_iter().filter(|(_, n)| *n >= 2).map(|(k, _)| k).collect(),
            version,
            veils: Default::default(),
            bilateral_grids: Default::default(),
            veil_floor: [0.; VEIL_WIDTH],
            seeds: Default::default(),
        }
    }
    /// Whether rows carry a veil (version 4+).
    pub fn has_veil(&self) -> bool { self.version >= 4 }
    /// Whether rows carry a spatially-varying 3D bilateral grid (version 5+).
    pub fn has_bilateral(&self) -> bool { self.version >= 5 }
    /// Training-time bilateral grid `[BG_CELLS, BG_WIDTH]` and its smoothness + identity regularizer.
    pub fn bilateral_params(&mut self, frame: &str, device: &Device) -> Option<(Tensor<2>, Tensor<1>)> {
        if !self.has_bilateral() { return None; }
        let grid = self
            .bilateral_grids
            .entry(frame.into())
            .or_insert_with(|| Learned::new_rows(BG_CELLS, &[BG_LR; BG_WIDTH], device))
            .params
            .clone();
        // Smoothness (3D Total Variation) + gentle identity anchor so the grid
        // absorbs only spatially-varying lighting/flare/shadows and never drifts globally.
        let g4 = grid.clone().reshape([BG_Y, BG_X, BG_L, BG_WIDTH]);
        let dx = (g4.clone().slice(s![.., 1..BG_X, .., ..]) - g4.clone().slice(s![.., 0..(BG_X - 1), .., ..]))
            .powi_scalar(2)
            .mean();
        let dy = (g4.clone().slice(s![1..BG_Y, .., .., ..]) - g4.clone().slice(s![0..(BG_Y - 1), .., .., ..]))
            .powi_scalar(2)
            .mean();
        let dl = (g4.clone().slice(s![.., .., 1..BG_L, ..]) - g4.slice(s![.., .., 0..(BG_L - 1), ..]))
            .powi_scalar(2)
            .mean();
        let id = grid.clone().powi_scalar(2).mean();
        let reg = (dx + dy + dl * 0.5) * BG_TV_REG + id * BG_ID_REG;
        Some((grid, reg))
    }
    pub fn update_bilateral(&mut self, frame: &str, gradient: Tensor<2>) {
        self.bilateral_grids.get_mut(frame).expect("bilateral_grid").update(gradient, &BG_LIMIT);
    }
    /// Read-only bilateral grid for display or evaluation; `None` if unseen or version < 5.
    pub fn applied_bilateral(&self, frame: &str, device: &Device) -> Option<Tensor<2>> {
        if !self.has_bilateral() { return None; }
        let inner = device.clone().inner();
        self.bilateral_grids
            .get(frame)
            .map(|g| g.params.clone().inner().to_device(&inner))
    }
    /// Training-time veil of a frame row, `[1, VEIL_WIDTH]` as applied, the raw row
    /// that trains, and its regularizer.
    pub fn veil_params(&mut self, frame: &str, device: &Device) -> Option<(Tensor<2>, Tensor<2>, Tensor<1>)> {
        if !self.has_veil() { return None; }
        let floor = Tensor::<1>::from_floats(self.veil_floor.as_slice(), device).reshape([1, VEIL_WIDTH as i32]);
        let raw = self.veils.entry(frame.into()).or_insert_with(|| Learned::new(&VEIL_LR, device)).params.clone();
        let applied = raw.clone() - floor;
        let reg = applied.clone().powi_scalar(2).sum() * VEIL_REG;
        Some((applied, raw, reg))
    }
    pub fn update_veil(&mut self, frame: &str, gradient: Tensor<2>) {
        self.veils.get_mut(frame).expect("veil").update(gradient, &VEIL_LIMIT);
    }
    /// Recomputes the veil floor from every trained row (one read back).
    pub async fn anchor_veils(&mut self) {
        if !self.has_veil() || self.veils.is_empty() { return; }
        // Stacked with `slice_assign` and read once. `Tensor::cat` of all the [1, 3]
        // rows at once read back other buffers' words on Metal (Adam scalings,
        // 0.002/0.005/1.0); reading row by row was right but doubled a short run.
        let n = self.veils.len();
        let inner = self.veils.values().next().expect("a veil").params.clone().inner().device();
        let mut stacked = Tensor::<2>::zeros([n, VEIL_WIDTH], &inner);
        for (i, v) in self.veils.values().enumerate() {
            stacked = stacked.slice_assign(s![i..i + 1, ..], v.params.clone().inner());
        }
        let Ok(values) = stacked.into_data_async().await.map_err(|_| ()).and_then(|d| d.try_to_vec::<f32>().map_err(|_| ())) else { return };
        let rows: Vec<[f32; VEIL_WIDTH]> = values.chunks_exact(VEIL_WIDTH).map(|c| [c[0], c[1], c[2]]).collect();
        self.veil_floor = veil_floor(&rows);
    }
    /// The veil of a frame row for display or scoring; zero for a row never trained.
    pub fn applied_veil(&self, frame: &str, device: &Device) -> Option<Tensor<2>> {
        if !self.has_veil() { return None; }
        let inner = device.clone().inner();
        let floor = Tensor::<1>::from_floats(self.veil_floor.as_slice(), &inner).reshape([1, VEIL_WIDTH as i32]);
        Some(self.veils.get(frame).map_or_else(|| Tensor::zeros([1, VEIL_WIDTH], &inner), |v| v.params.clone().inner() - floor))
    }
    /// Mean raw frame row, `[1, FRAME_WIDTH]` on the inner device.
    pub fn mean(&self, inner: &Device) -> Tensor<2> {
        match &self.frame_sum {
            Some(s) => s.clone() / self.frame_count as f32,
            None => Tensor::zeros([1, FRAME_WIDTH], inner),
        }
    }
    pub fn frame(&mut self, key: &str, device: &Device) -> &mut Learned {
        let seed = self.seeds.get(key).copied().unwrap_or(0.);
        // A seeded row is already part of `frame_sum`: the seeds sum to zero.
        if seed != 0. && self.frame_sum.is_none() {
            self.frame_sum = Some(Tensor::zeros([1, FRAME_WIDTH], &device.clone().inner()));
        }
        self.frames.entry(key.into()).or_insert_with(|| {
            let mut row = Learned::new(&FRAME_LR, device);
            if seed != 0. {
                row.params = Tensor::<1>::from_floats([seed, 0., 0., 0.], device).reshape([1, FRAME_WIDTH as i32]).require_grad();
            }
            row
        })
    }
    pub fn camera(&mut self, key: &str, device: &Device) -> &mut Learned {
        self.cameras.entry(key.into()).or_insert_with(|| Learned::new(&VIGNETTE_LR, device))
    }
    pub fn update_frame(&mut self, key: &str, gradient: Tensor<2>) {
        let frame = self.frames.get_mut(key).expect("frame correction");
        let old = frame.params.clone().inner();
        frame.update(gradient, &FRAME_LIMIT);
        let delta = frame.params.clone().inner() - old.clone();
        self.frame_sum = Some(match self.frame_sum.take() {
            Some(s) => s + delta,
            None => old + delta,
        });
    }
    pub fn update_camera(&mut self, key: &str, gradient: Tensor<2>) {
        self.cameras.get_mut(key).expect("vignette").update(gradient, &VIGNETTE_LIMIT);
    }
    /// Exact sum after restore: the restored rows, and the seed of every frame that
    /// has no row yet.
    pub fn recompute_sum(&mut self) {
        self.frame_sum = self.frames.values().map(|f| f.params.clone().inner()).reduce(|a, b| a + b);
        let waiting: f32 = self.seeds.iter().filter(|(k, _)| !self.frames.contains_key(*k)).map(|(_, v)| *v).sum();
        if let Some(sum) = self.frame_sum.take() {
            let device = sum.device();
            self.frame_sum = Some(sum + Tensor::<1>::from_floats([waiting, 0., 0., 0.], &device).reshape([1, FRAME_WIDTH as i32]));
        }
    }
    /// The correction of a view for display or scoring, `[1, 7]` like [`Self::params`]
    /// but read-only and without autodiff: nothing is created or trained. A frame that
    /// has no row yet uses its start value; one the run never trains (a held-out view)
    /// takes the mean exposure.
    pub fn applied(&self, frame: &str, camera: Option<&str>, device: &Device) -> Tensor<2> {
        let inner = device.clone().inner();
        let seed = |value: f32| Tensor::<1>::from_floats([value, 0., 0., 0.], &inner).reshape([1, FRAME_WIDTH as i32]);
        let row = match (self.frames.get(frame), self.seeds.get(frame)) {
            (Some(learned), _) => learned.params.clone().inner() - self.mean(&inner),
            (None, Some(start)) => seed(*start) - self.mean(&inner),
            (None, None) => seed(0.),
        };
        let vignette = camera.and_then(|k| self.cameras.get(k))
            .map_or_else(|| Tensor::zeros([1, VIGNETTE_WIDTH], &inner), |learned| learned.params.clone().inner());
        join_row(row, vignette)
    }
    /// Training-time correction: effective frame row (raw minus the detached
    /// mean) concatenated with the camera's vignette (zeros when it has none),
    /// plus the regularizer. Returns (params `[1,7]`, regularizer, raw frame, raw vignette).
    pub fn params(&mut self, frame: &str, camera: Option<&str>, device: &Device)
        -> (Tensor<2>, Tensor<1>, Tensor<2>, Option<Tensor<2>>) {
        let inner = device.clone().inner();
        let mean = Tensor::<2>::from_inner(self.mean(&inner));
        let raw = self.frame(frame, device).params.clone();
        let vignette = camera.filter(|k| self.vignette_cameras.contains(*k))
            .map(|k| self.camera(k, device).params.clone());
        let effective = raw.clone() - mean;
        let weights = Tensor::<1>::from_floats([EV_REG, GAIN_REG, GAIN_REG, GAIN_REG], device).reshape([1, 4]);
        let mut reg = (effective.clone().powi_scalar(2) * weights).sum();
        if let Some(v) = &vignette {
            reg = reg + v.clone().powi_scalar(2).sum() * VIGNETTE_REG;
        }
        let v = vignette.clone().unwrap_or_else(|| Tensor::zeros([1, VIGNETTE_WIDTH], device));
        (join_row(effective, v), reg, raw, vignette)
    }
}

/// render -> vignetting -> exposure/colour (-> veil): `params` is `[1, 7]` =
/// (EV, log-gain r, g, b, a1, a2, a3), or `[1, 10]` with the RGB veil (version 4);
/// `geometry` from [`geometry`].
pub(crate) fn apply_v2(image: Tensor<3>, params: Tensor<2>, geometry: [f32; 3]) -> Tensor<3> {
    let width = image.dims()[1] as u32;
    Tensor::from_dispatch(
        <burn::backend::Dispatch as super::exposure_gpu::ExposureOps>::exposure_v2_forward(
            image.into_dispatch(),
            params.into_dispatch(),
            width,
            geometry[0],
            geometry[1],
            geometry[2],
            1,
        ),
    )
}

/// Spatially-varying 3D bilateral grid color transform (`[BG_CELLS, BG_WIDTH]` delta from identity).
/// Applies a frame's colour grid to `image`, the rectangle `frame = [x, y, full width,
/// full height]` of that frame (`View::frame`: the whole frame, or a training patch).
pub(crate) fn apply_bilateral(image: Tensor<3>, grid: Tensor<2>, frame: [u32; 4]) -> Tensor<3> {
    let [height, width, _] = image.dims();
    let [ox, oy, full_width, full_height] = frame;
    Tensor::from_dispatch(
        <burn::backend::Dispatch as super::exposure_gpu::ExposureOps>::bilateral_grid_forward(
            image.into_dispatch(),
            grid.into_dispatch(),
            width as u32,
            height as u32,
            ox,
            oy,
            full_width,
            full_height,
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_veil_floor_is_a_low_quantile_per_channel() {
        assert_eq!(veil_floor(&[]), [0.; VEIL_WIDTH]);
        // Half the lenses clean (with noise), half under a veil.
        let mut rows: Vec<[f32; VEIL_WIDTH]> = (0..50).map(|i| [0.01 * (i % 3) as f32 - 0.01, 0.002, 0.]).collect();
        rows.extend((0..50).map(|_| [0.3, 0.28, 0.25]));
        let floor = veil_floor(&rows);
        assert!(floor[0].abs() <= 0.01 && floor[1] == 0.002 && floor[2] == 0., "{floor:?}");
        // A veil every frame shares is no veil.
        let common: Vec<[f32; VEIL_WIDTH]> = rows.iter().map(|r| [r[0] + 0.06, r[1] + 0.06, r[2] + 0.06]).collect();
        let shifted = veil_floor(&common);
        assert!((0..VEIL_WIDTH).all(|c| (shifted[c] - floor[c] - 0.06).abs() < 1e-6));
    }
    #[tokio::test]
    async fn exposure_matches_spatial_forward_and_both_gradients() {
        use burn::tensor::TensorData;
        let d = Device::from(crate::gpu::test_helpers::test_device().await).autodiff();
        for (h, w) in [(1, 17), (37, 53), (257, 259)] {
            let image = Tensor::<3>::from_data(
                TensorData::new(
                    (0..h * w * 4)
                        .map(|i| ((i * 13) % 251) as f32 / 255.)
                        .collect::<Vec<_>>(),
                    [h, w, 4],
                ),
                &d,
            )
            .require_grad();
            let params = Tensor::<2>::from_floats([[0.2, -0.15, 0.1], [0.04, -0.03, 0.02]], &d)
                .require_grad();
            let weights = Tensor::<3>::from_data(
                TensorData::new(
                    (0..h * w * 4)
                        .map(|i| {
                            if i % 7 == 0 {
                                0.
                            } else {
                                (i % 11) as f32 / 11. - 0.4
                            }
                        })
                        .collect::<Vec<_>>(),
                    [h, w, 4],
                ),
                &d,
            );
            let actual = apply(image.clone(), params.clone());
            let reference = Tensor::cat(
                vec![
                    image.clone().slice(s![.., .., 0..3])
                        * params.clone().slice(s![0..1, ..]).exp().reshape([1, 1, 3])
                        + params.clone().slice(s![1..2, ..]).reshape([1, 1, 3]),
                    image.clone().slice(s![.., .., 3..4]),
                ],
                2,
            );
            let error = (actual.clone() - reference.clone())
                .abs()
                .max()
                .inner()
                .into_scalar_async::<f32>()
                .await
                .unwrap();
            assert!(error < 3e-7, "{h}x{w} forward error {error}");
            let a = (actual * weights.clone()).mean().backward();
            let b = (reference * weights).mean().backward();
            for (left, right) in [
                (
                    image.grad(&a).unwrap().reshape([-1]) * (h * w * 4) as f32,
                    image.grad(&b).unwrap().reshape([-1]) * (h * w * 4) as f32,
                ),
                (
                    params.grad(&a).unwrap().reshape([-1]),
                    params.grad(&b).unwrap().reshape([-1]),
                ),
            ] {
                let error = (left - right)
                    .abs()
                    .max()
                    .into_scalar_async::<f32>()
                    .await
                    .unwrap();
                // The desktop holds 1e-6; this build sums without autotune, in another order.
                assert!(error < 2e-6, "{h}x{w} gradient error {error}");
            }
        }
    }


    #[test]
    fn exposure_groups_faces_without_merging_other_images() {
        assert_eq!(group("body_000220_face_1.png"), group("body_000220_face_18.png"));
        assert_ne!(group("body_000220_face_1.png"), group("body_000221_face_1.png"));
        assert_ne!(group("room_face_1.png"), group("room_face_2.png"));
        assert_ne!(group("a/body_000001_face_1.png"), group("b/body_000001_face_1.png"));
    }
    #[tokio::test]
    async fn exposure_fits_colour_preserves_alpha_and_image_gradient() {
        let device = Device::from(crate::gpu::test_helpers::test_device().await).autodiff();
        let image = Tensor::<1>::from_floats([0.1,0.2,0.3,0.4, 0.3,0.4,0.5,0.8, 0.6,0.5,0.4,1.0], &device).reshape([1,3,4]);
        let truth = Tensor::<2>::from_floats([[0.2,-0.15,0.1],[0.04,-0.03,0.02]], &device);
        let target = apply(image.clone(), truth).detach();
        let mut c = Correction::new(&device);
        let identity = apply(image.clone(),c.params.clone());
        let diff = (identity-image.clone()).abs().max().inner().into_scalar_async::<f32>().await.unwrap();
        assert_eq!(diff,0.);
        for _ in 0..200 {
            let prediction=apply(image.clone(),c.params.clone());
            let loss=(prediction-target.clone()).powi_scalar(2).mean();
            let mut grads=loss.backward();
            c.update(c.params.grad_remove(&mut grads).unwrap());
        }
        let prediction=apply(image.clone().require_grad(),c.params.clone());
        let error=(prediction.clone()-target).powi_scalar(2).mean().inner().into_scalar_async::<f32>().await.unwrap();
        assert!(error<1e-5,"colour fit {error}");
        let alpha=(prediction.slice(s![..,..,3..4])-image.clone().slice(s![..,..,3..4])).abs().max().inner().into_scalar_async::<f32>().await.unwrap();
        assert_eq!(alpha,0.);
        let x=image.require_grad();let mut grads=apply(x.clone(),c.params.clone()).sum().backward();
        let gradient=x.grad_remove(&mut grads).unwrap().into_data_async().await.unwrap().try_into_vec::<f32>().unwrap();
        assert!(gradient.iter().all(|v|v.is_finite() && *v>0.));
    }

    fn camera(model: crate::rendering::kernels::camera_model::CameraModel) -> crate::dataset::camera::Camera {
        crate::dataset::camera::Camera::new(glam::Vec3::ZERO, glam::Quat::IDENTITY, 1.0, 0.8, glam::vec2(0.5, 0.5), model)
    }
    #[test]
    fn v2_pairs_fisheye_frames_and_splits_sensors() {
        let cam = camera(Default::default());
        assert_eq!(frame_key("front_000123.jpg"), frame_key("back_000123.jpg"));
        assert_ne!(frame_key("front_000123.jpg"), frame_key("front_000124.jpg"));
        assert_eq!(frame_key("a/front/000007.png"), frame_key("a/back/000007.png"));
        assert_ne!(frame_key("a/front_000007.png"), frame_key("b/front_000007.png"));
        assert_ne!(frame_key("front_000123.jpg"), "front_000123.jpg");
        assert_eq!(camera_key("front_000123.jpg", &cam), camera_key("front_000999.jpg", &cam));
        assert_ne!(camera_key("front_000123.jpg", &cam), camera_key("back_000123.jpg", &cam));
        assert_eq!(camera_key("a/front/000007.png", &cam).as_deref(), Some("a/front"));
        // Panorama faces keep the body grouping and have no lens of their own.
        assert_eq!(frame_key("body_000220_face_1.png"), group("body_000220_face_1.png"));
        assert_eq!(frame_key("body_000220_face_1.png"), frame_key("body_000220_face_18.png"));
        assert_eq!(camera_key("body_000220_face_1.png", &cam), None);
        // Other images: own frame, camera by shared intrinsics.
        assert_eq!(frame_key("IMG_0001.jpg"), "IMG_0001.jpg");
        assert_ne!(frame_key("frontal_000123.jpg"), frame_key("back_000123.jpg"));
        assert_eq!(camera_key("IMG_0001.jpg", &cam), camera_key("IMG_0002.jpg", &cam));
        let mut other = cam;
        other.fov_x = 1.1;
        assert_ne!(camera_key("IMG_0001.jpg", &cam), camera_key("IMG_0002.jpg", &other));
    }
    #[test]
    fn v2_vignette_polynomial_geometry_and_clamp() {
        assert_eq!(vignette(0.7, [0.; 3]), 1.);
        assert_eq!(vignette(0., [-0.5, 0.3, 0.1]), 1.);
        let v = vignette(0.5, [-0.4, 0.2, -0.1]);
        assert!((v - (1. - 0.4 * 0.5 + 0.2 * 0.25 - 0.1 * 0.125)).abs() < 1e-6);
        assert_eq!(vignette(1., [-3., 0., 0.]), VIGNETTE_MIN);
        assert_eq!(vignette(1., [4., 4., 4.]), VIGNETTE_MAX);
        // Pinhole: the corner is r = 1; fisheye: the inscribed circle edge is r = 1.
        let [cx, cy, inv] = geometry(&camera(Default::default()), 400, 300);
        assert_eq!((cx, cy), (200., 150.));
        assert!(((200f32.hypot(150.)) * inv - 1.).abs() < 1e-6);
        let fisheye = crate::rendering::kernels::camera_model::CameraModel::KannalaBrandt4(Default::default());
        let [_, _, inv_fisheye] = geometry(&camera(fisheye), 400, 300);
        assert!((150. * inv_fisheye - 1.).abs() < 1e-6);
        // Normalized radius is resolution independent (coarse-to-fine levels).
        let [cx2, cy2, inv2] = geometry(&camera(Default::default()), 200, 150);
        assert_eq!((cx2 * 2., cy2 * 2., inv2), (cx, cy, inv * 2.));
    }
    #[test]
    fn v2_lazy_recentering_equals_recentering_every_update() {
        // Value-independent steps (as Adam's are) on random frames: keeping a
        // running sum and subtracting the mean when applied must equal
        // re-centering every frame after each update.
        let (frames, steps) = (7usize, 200usize);
        let mut eager = vec![0f64; frames];
        let mut raw = vec![0f64; frames];
        let mut sum = 0f64;
        for t in 0..steps {
            let f = (t * 5 + t / 3) % frames;
            let step = ((t as f64) * 0.37).sin() * 0.1;
            eager[f] += step;
            let mean = eager.iter().sum::<f64>() / frames as f64;
            eager.iter_mut().for_each(|v| *v -= mean);
            raw[f] += step;
            sum += step;
            for i in 0..frames {
                assert!((raw[i] - sum / frames as f64 - eager[i]).abs() < 1e-12);
            }
        }
        assert!(eager.iter().sum::<f64>().abs() < 1e-12);
    }
    #[tokio::test]
    async fn v2_matches_reference_forward_and_gradients() {
        use burn::tensor::TensorData;
        let d = Device::from(crate::gpu::test_helpers::test_device().await).autodiff();
        for ((h, w), veil) in [(1, 17), (37, 53), (131, 259)].into_iter().flat_map(|size| [(size, false), (size, true)]) {
            let image = Tensor::<3>::from_data(
                TensorData::new((0..h * w * 4).map(|i| ((i * 13) % 251) as f32 / 255.).collect::<Vec<_>>(), [h, w, 4]),
                &d,
            ).require_grad();
            let values: &[f32] = if veil { &[0.3, 0.05, -0.04, 0.02, -0.3, 0.12, -0.05, 0.11, 0.07, -0.02] }
                else { &[0.3, 0.05, -0.04, 0.02, -0.3, 0.12, -0.05] };
            let params = Tensor::<1>::from_floats(values, &d).reshape([1, values.len() as i32]).require_grad();
            let weights = Tensor::<3>::from_data(
                TensorData::new((0..h * w * 4).map(|i| if i % 7 == 0 { 0. } else { (i % 11) as f32 / 11. - 0.4 }).collect::<Vec<_>>(), [h, w, 4]),
                &d,
            );
            let geo = [w as f32 * 0.45, h as f32 * 0.55, 1. / (0.5 * ((w * w + h * h) as f32).sqrt())];
            let r2 = Tensor::<3>::from_data(
                TensorData::new((0..h * w).map(|p| {
                    let x = ((p % w) as f32 + 0.5 - geo[0]) * geo[2];
                    let y = ((p / w) as f32 + 0.5 - geo[1]) * geo[2];
                    x * x + y * y
                }).collect::<Vec<_>>(), [h, w, 1]),
                &d,
            );
            let a = |j: usize| params.clone().slice(s![.., j..j + 1]).reshape([1, 1, 1]);
            let v = (r2.clone() * (a(4) + r2.clone() * (a(5) + r2.clone() * a(6)))) + 1.;
            let gain = (a(0) * std::f32::consts::LN_2 + params.clone().slice(s![.., 1..4]).reshape([1, 1, 3])).exp();
            let mut rgb = image.clone().slice(s![.., .., 0..3]) * v * gain;
            if veil {
                rgb = rgb + params.clone().slice(s![.., 7..10]).reshape([1, 1, 3]);
            }
            let reference = Tensor::cat(vec![rgb, image.clone().slice(s![.., .., 3..4])], 2);
            let actual = apply_v2(image.clone(), params.clone(), geo);
            let error = (actual.clone() - reference.clone()).abs().max().inner().into_scalar_async::<f32>().await.unwrap();
            assert!(error < 1e-6, "{h}x{w} veil {veil} forward error {error}");
            let ga = (actual * weights.clone()).mean().backward();
            let gb = (reference * weights).mean().backward();
            let scale = (h * w * 4) as f32;
            for (left, right, tol) in [
                (image.grad(&ga).unwrap().reshape([-1]) * scale, image.grad(&gb).unwrap().reshape([-1]) * scale, 1e-5),
                (params.grad(&ga).unwrap().reshape([-1]), params.grad(&gb).unwrap().reshape([-1]), 1e-5),
            ] {
                let error = (left - right).abs().max().into_scalar_async::<f32>().await.unwrap();
                assert!(error < tol, "{h}x{w} veil {veil} gradient error {error}");
            }
        }
    }
    #[test]
    fn version_3_gives_each_lens_its_own_row_and_leaves_other_names_alone() {
        for name in ["front_000123.jpg", "a/back/000007.png", "body_000220_face_1.png", "IMG_0001.jpg"] {
            assert_eq!(frame_key_for(name, 2), frame_key(name));
        }
        assert_eq!(frame_key_for("front_000123.jpg", 3), "front_000123");
        assert_eq!(frame_key_for("a/back/000007.png", 3), "a/back_000007");
        assert_ne!(frame_key_for("front_000123.jpg", 3), frame_key_for("back_000123.jpg", 3));
        for name in ["body_000220_face_1.png", "IMG_0001.jpg"] {
            assert_eq!(frame_key_for(name, 3), frame_key(name));
        }
    }

    fn named(name: &str) -> crate::dataset::View {
        crate::dataset::View { name: name.into(), camera: Default::default(), width: 1, height: 1,
            packed: burn::tensor::TensorData::new(vec![0i32], [1, 1]), disk: None, masked: false, has_sky: false, l1_norm: 0., ssim_norm: 0., pairs: 0., patch: None }
    }

    #[test]
    fn seeds_follow_the_rows_of_the_version_and_sum_to_zero() {
        let views: Vec<_> = ["front_000001.jpg", "back_000001.jpg", "front_000002.jpg", "back_000002.jpg"].map(named).into();
        let ev = [Some(0.9), Some(0.5), None, Some(-9.)];
        let mut lens = ExposureV2::new(&views, 3);
        lens.seed(&views, &ev);
        // Unknown counts as zero, the estimate is held to the EV limit, then re-centered.
        let want = [("back_000001", 0.5), ("back_000002", -3.), ("front_000001", 0.9), ("front_000002", 0.)];
        assert_eq!(lens.frame_count, 4);
        for (key, value) in want {
            assert!((lens.seeds[key] - (value + 0.4)).abs() < 1e-6, "{key} {}", lens.seeds[key]);
        }
        let mut frame = ExposureV2::new(&views, 2);
        frame.seed(&views, &ev);
        assert_eq!(frame.frame_count, 2);
        assert!((frame.seeds["frame_000001"] - 1.85).abs() < 1e-6 && (frame.seeds["frame_000002"] + 1.85).abs() < 1e-6);
    }

    #[tokio::test]
    async fn seeded_rows_start_at_their_estimate_with_a_zero_mean() {
        let d = Device::from(crate::gpu::test_helpers::test_device().await).autodiff();
        let views: Vec<_> = ["front_000001.jpg", "back_000001.jpg", "front_000002.jpg", "back_000002.jpg"].map(named).into();
        let mut state = ExposureV2::new(&views, 3);
        state.seed(&views, &[Some(0.6), Some(-0.2), Some(0.1), Some(-0.5)]);
        let row = |t: Tensor<2>| async move { t.into_data_async().await.unwrap().try_into_vec::<f32>().unwrap() };
        // The first row used is applied at its seed: the others count through theirs.
        let (params, _, frame, _) = state.params("front_000001", None, &d);
        assert!((row(params.clone().inner()).await[0] - 0.6).abs() < 1e-6);
        let loss = params.sum();
        let mut grads = loss.backward();
        state.update_frame("front_000001", frame.grad_remove(&mut grads).unwrap());
        // One Adam step moved it by its learning rate; the mean moved by a quarter of that.
        let moved = row(state.frames["front_000001"].params.clone().inner()).await[0];
        assert!((moved - (0.6 - FRAME_LR[0])).abs() < 1e-5, "{moved}");
        let mean = row(state.mean(&d.clone().inner())).await[0];
        assert!((mean + FRAME_LR[0] / 4.).abs() < 1e-6, "{mean}");
        let (other, ..) = state.params("back_000002", None, &d);
        assert!((row(other.inner()).await[0] - (-0.5 - mean)).abs() < 1e-6);
        // A restore keeps unsampled frames in the mean through their seeds.
        state.recompute_sum();
        assert!((row(state.mean(&d.clone().inner())).await[0] - mean).abs() < 1e-6);
        // Display and scoring read without creating rows, on a device without autodiff:
        // a trained row, a frame still waiting at its seed, and a view the run never trains.
        let inner = d.clone().inner();
        let rows = state.frames.len();
        for (key, want) in [("front_000001", moved - mean), ("back_000001", -0.2 - mean), ("held_out_000009", 0.)] {
            let applied = row(state.applied(key, Some("front"), &inner)).await;
            assert_eq!(applied.len(), FRAME_WIDTH + VIGNETTE_WIDTH);
            // The trained row also moved its colour gains; the vignette has no row at all.
            assert!((applied[0] - want).abs() < 1e-6 && applied[FRAME_WIDTH..].iter().all(|v| *v == 0.), "{key} {applied:?}");
            assert!(key == "front_000001" || applied[1..FRAME_WIDTH].iter().all(|v| v.abs() <= FRAME_LR[1] / 4. + 1e-6), "{key} {applied:?}");
        }
        assert_eq!(state.frames.len(), rows);
        assert!(state.cameras.is_empty());
    }

    #[tokio::test]
    async fn v2_state_recenters_frames_and_keeps_cameras() {
        let d = Device::from(crate::gpu::test_helpers::test_device().await).autodiff();
        let inner = d.clone().inner();
        let mut state = ExposureV2 {
            frames: Default::default(),
            cameras: Default::default(),
            frame_sum: None,
            frame_count: 4,
            vignette_cameras: ["front".to_string()].into(),
            version: 2,
            veils: Default::default(),
            bilateral_grids: Default::default(),
            veil_floor: [0.; VEIL_WIDTH],
            seeds: Default::default(),
        };
        for (t, key) in ["a", "b", "a", "c", "a"].iter().enumerate() {
            let (params, _, frame, vignette) = state.params(key, Some("front"), &d);
            assert_eq!(params.dims(), [1, 7]);
            let loss = (params * Tensor::<2>::from_floats([[1., -1., 0.5, 2., 0.3, -0.2, 0.1]], &d)).sum() * (t as f32 + 1.);
            let mut grads = loss.backward();
            state.update_frame(key, frame.grad_remove(&mut grads).unwrap());
            state.update_camera("front", vignette.unwrap().grad_remove(&mut grads).unwrap());
        }
        let (rest, _, _, none) = state.params("d", Some("back"), &d);
        assert!(none.is_none());
        let applied: Vec<Tensor<2>> = ["a", "b", "c"].iter().map(|k| state.frames[*k].params.clone().inner() - state.mean(&inner)).collect();
        let total = applied.into_iter().fold(rest.slice(s![.., 0..4]).inner(), |a, b| a + b);
        let total = total.abs().max().into_scalar_async::<f32>().await.unwrap();
        assert!(total < 1e-6, "frames are not zero-mean: {total}");
        let before = state.mean(&inner);
        state.recompute_sum();
        let drift = (state.mean(&inner) - before).abs().max().into_scalar_async::<f32>().await.unwrap();
        assert!(drift < 1e-7);
        assert_eq!(state.cameras.len(), 1);
    }
    #[tokio::test]
    async fn v2_fits_exposure_colour_and_vignette() {
        use burn::tensor::TensorData;
        let d = Device::from(crate::gpu::test_helpers::test_device().await).autodiff();
        let (h, w) = (48, 64);
        let image = Tensor::<3>::from_data(
            TensorData::new((0..h * w * 4).map(|i| if i % 4 == 3 { 1. } else { 0.2 + ((i * 7) % 97) as f32 / 200. }).collect::<Vec<_>>(), [h, w, 4]),
            &d,
        );
        let geo = [w as f32 * 0.5, h as f32 * 0.5, 1. / (0.5 * ((w * w + h * h) as f32).sqrt())];
        let truth = Tensor::<2>::from_floats([[0.4, 0.06, -0.03, 0.0, -0.35, 0.1, 0.0]], &d);
        let target = apply_v2(image.clone(), truth, geo).detach();
        let identity = apply_v2(image.clone(), Tensor::zeros([1, 7], &d), geo);
        let diff = (identity - image.clone()).abs().max().inner().into_scalar_async::<f32>().await.unwrap();
        assert_eq!(diff, 0.);
        // One frame of one: its applied value is raw minus its own mean, so fit
        // with two frames where the second is never seen (applied = raw / 2).
        let mut state = ExposureV2 { frames: Default::default(), cameras: Default::default(), frame_sum: None,
            frame_count: 2, vignette_cameras: ["cam".to_string()].into(), version: 2, seeds: Default::default(),
            veils: Default::default(), bilateral_grids: Default::default(), veil_floor: [0.; VEIL_WIDTH] };
        for _ in 0..2000 {
            let (params, _, frame, vignette) = state.params("f", Some("cam"), &d);
            let loss = (apply_v2(image.clone(), params, geo) - target.clone()).powi_scalar(2).mean();
            let mut grads = loss.backward();
            state.update_frame("f", frame.grad_remove(&mut grads).unwrap());
            state.update_camera("cam", vignette.unwrap().grad_remove(&mut grads).unwrap());
        }
        let (params, _, _, _) = state.params("f", Some("cam"), &d);
        let error = (apply_v2(image, params, geo) - target).powi_scalar(2).mean().inner().into_scalar_async::<f32>().await.unwrap();
        assert!(error < 1e-5, "fit {error}");
    }

    #[tokio::test]
    async fn bilateral_grid_identity_and_exact_gradients() {
        use burn::tensor::TensorData;
        let d = Device::from(crate::gpu::test_helpers::test_device().await).autodiff();
        let (h, w) = (17usize, 23usize);
        let full = [0, 0, w as u32, h as u32];
        let img_vals: Vec<f32> = (0..h * w * 4)
            .map(|i| if i % 4 == 3 { 0.75 } else { 0.15 + ((i * 37) % 101) as f32 / 140.0 })
            .collect();
        let image = Tensor::<3>::from_data(TensorData::new(img_vals.clone(), [h, w, 4]), &d);

        // Zero grid is an exact pass-through.
        let zero_grid = Tensor::<2>::zeros([BG_CELLS, BG_WIDTH], &d);
        let id_out = apply_bilateral(image.clone(), zero_grid, full);
        let id_err = (id_out - image.clone()).abs().max().inner().into_scalar_async::<f32>().await.unwrap();
        assert!(id_err < 1e-6, "zero bilateral grid not identity: {id_err}");

        // Non-zero smooth grid: verify image and grid gradients against central finite differences.
        let grid_vals: Vec<f32> = (0..BG_CELLS * BG_WIDTH)
            .map(|i| (((i * 29 + 7) % 97) as f32 / 97.0 - 0.5) * 0.12)
            .collect();
        let weights_vals: Vec<f32> = (0..h * w * 4)
            .map(|i| ((i * 19 + 3) % 83) as f32 / 83.0 - 0.5)
            .collect();
        let weights = Tensor::<3>::from_data(TensorData::new(weights_vals.clone(), [h, w, 4]), &d);

        let img_var = image.clone().require_grad();
        let grid_var = Tensor::<2>::from_data(TensorData::new(grid_vals.clone(), [BG_CELLS, BG_WIDTH]), &d).require_grad();
        let out = apply_bilateral(img_var.clone(), grid_var.clone(), full);
        // Alpha is preserved unchanged.
        let alpha_err = (out.clone().slice(s![.., .., 3..4]) - image.clone().slice(s![.., .., 3..4]))
            .abs().max().inner().into_scalar_async::<f32>().await.unwrap();
        assert!(alpha_err < 1e-7, "alpha changed: {alpha_err}");

        let grads = (out * weights.clone()).sum().backward();
        let g_img = img_var.grad(&grads).unwrap().into_data_async().await.unwrap().try_into_vec::<f32>().unwrap();
        let g_grid = grid_var.grad(&grads).unwrap().into_data_async().await.unwrap().try_into_vec::<f32>().unwrap();

        let eps = 1e-3f32;
        let eval_loss = |iv: Vec<f32>, gv: Vec<f32>| {
            let d = d.clone();
            let weights = weights.clone();
            async move {
                let im = Tensor::<3>::from_data(TensorData::new(iv, [h, w, 4]), &d);
                let gr = Tensor::<2>::from_data(TensorData::new(gv, [BG_CELLS, BG_WIDTH]), &d);
                (apply_bilateral(im, gr, full) * weights).sum().inner().into_scalar_async::<f32>().await.unwrap()
            }
        };
        // Spot-check image gradients across several pixels and channels.
        for &idx in &[0usize, 1, 2, 3, (5 * w + 7) * 4, (5 * w + 7) * 4 + 1, (12 * w + 15) * 4 + 2] {
            let mut plus = img_vals.clone(); plus[idx] += eps;
            let mut minus = img_vals.clone(); minus[idx] -= eps;
            let fd = (eval_loss(plus, grid_vals.clone()).await - eval_loss(minus, grid_vals.clone()).await) / (2.0 * eps);
            assert!((g_img[idx] - fd).abs() < 5e-3, "img grad[{idx}]: analytical={} fd={fd}", g_img[idx]);
        }
        // Spot-check grid parameter gradients across several cells and affine entries.
        for &idx in &[0usize, 3, 5, 11, 42 * 12 + 1, 137 * 12 + 7, 255 * 12 + 10] {
            let mut plus = grid_vals.clone(); plus[idx] += eps;
            let mut minus = grid_vals.clone(); minus[idx] -= eps;
            let fd = (eval_loss(img_vals.clone(), plus).await - eval_loss(img_vals.clone(), minus).await) / (2.0 * eps);
            assert!((g_grid[idx] - fd).abs() < 5e-3, "grid grad[{idx}]: analytical={} fd={fd}", g_grid[idx]);
        }
    }

    /// A training patch sees the frame's grid where it sits: its output and image gradient
    /// are that rectangle of the full frame's, and patches tiling the frame sum to the
    /// frame's grid gradient.
    #[tokio::test]
    async fn bilateral_grid_on_patches_matches_the_full_frame() {
        use burn::tensor::TensorData;
        let d = Device::from(crate::gpu::test_helpers::test_device().await).autodiff();
        let (h, w) = (41usize, 57usize);
        let img_vals: Vec<f32> = (0..h * w * 4)
            .map(|i| if i % 4 == 3 { 1.0 } else { 0.05 + ((i * 53) % 113) as f32 / 125.0 })
            .collect();
        let weight_vals: Vec<f32> = (0..h * w * 4).map(|i| ((i * 31 + 5) % 89) as f32 / 89.0 - 0.5).collect();
        let grid_vals: Vec<f32> = (0..BG_CELLS * BG_WIDTH)
            .map(|i| (((i * 41 + 3) % 103) as f32 / 103.0 - 0.5) * 0.2)
            .collect();
        let image = Tensor::<3>::from_data(TensorData::new(img_vals, [h, w, 4]), &d);
        let weights = Tensor::<3>::from_data(TensorData::new(weight_vals, [h, w, 4]), &d);
        let grid = || Tensor::<2>::from_data(TensorData::new(grid_vals.clone(), [BG_CELLS, BG_WIDTH]), &d).require_grad();
        let values = |t: Tensor<3>| async move { t.into_data_async().await.unwrap().try_into_vec::<f32>().unwrap() };

        let (img, gr) = (image.clone().require_grad(), grid());
        let out = apply_bilateral(img.clone(), gr.clone(), [0, 0, w as u32, h as u32]);
        let grads = (out.clone() * weights.clone()).sum().backward();
        let full_out = out.inner();
        let full_img_grad = img.grad(&grads).unwrap();
        let full_grid_grad = gr.grad(&grads).unwrap().into_data_async().await.unwrap().try_into_vec::<f32>().unwrap();

        // Overlap-free tiling with uneven sizes so cell supports straddle patch edges.
        let mut grid_sum = vec![0f32; BG_CELLS * BG_WIDTH];
        for (y0, y1) in [(0usize, 13usize), (13, 41)] {
            for (x0, x1) in [(0usize, 20usize), (20, 38), (38, 57)] {
                let frame = [x0 as u32, y0 as u32, w as u32, h as u32];
                let patch = image.clone().slice(s![y0..y1, x0..x1, ..]).inner();
                let (img, gr) = (Tensor::<3>::from_inner(patch).require_grad(), grid());
                let out = apply_bilateral(img.clone(), gr.clone(), frame);
                let grads = (out.clone() * weights.clone().slice(s![y0..y1, x0..x1, ..])).sum().backward();
                let expect = values(Tensor::from_inner(full_out.clone().slice(s![y0..y1, x0..x1, ..]))).await;
                let got = values(out).await;
                let err = expect.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(err < 1e-6, "patch ({x0},{y0}) output differs by {err}");
                let expect = values(Tensor::from_inner(full_img_grad.clone().slice(s![y0..y1, x0..x1, ..]))).await;
                let got = values(Tensor::from_inner(img.grad(&grads).unwrap())).await;
                let err = expect.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(err < 1e-6, "patch ({x0},{y0}) image gradient differs by {err}");
                let g = gr.grad(&grads).unwrap().into_data_async().await.unwrap().try_into_vec::<f32>().unwrap();
                for (s, v) in grid_sum.iter_mut().zip(g) {
                    *s += v;
                }
            }
        }
        let scale = full_grid_grad.iter().fold(0f32, |m, v| m.max(v.abs()));
        let err = full_grid_grad.iter().zip(&grid_sum).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(scale > 1e-3 && err < 1e-4 * scale, "patch grid gradients sum to {err} off (scale {scale})");
    }
}
