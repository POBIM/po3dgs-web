//! WebAssembly / TypeScript bindings for `splat-core` on browser WebGPU.

use js_sys::{Array, Function, Int32Array, Uint8Array};
use splat_core::dataset::{ColmapBytes, ColmapModel, DecodedPhoto, ImageFiles, PhotoStore, decode_photo, parse_colmap_memory};
use splat_core::WebTrainerCore;
use splat_core::training::{Plan, TrainSettings};
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::{Arc, Once};
use wasm_bindgen::{JsCast, prelude::*};
use wasm_bindgen_futures::JsFuture;

#[cfg(target_family = "wasm")]
unsafe extern "C" {
    fn __wasm_call_ctors();
}

/// Run the module's static constructors exactly once, when it loads.
///
/// CubeCL's compiler registers its passes through `inventory` constructors. Unless the
/// module calls `__wasm_call_ctors` itself, wasm-ld wraps every export, including the
/// wasm-bindgen externref helpers used by each WebGPU call, to run all of them again.
/// That took more than half of every training step.
#[cfg(target_family = "wasm")]
#[wasm_bindgen(start)]
pub fn start() {
    // SAFETY: provided by wasm-ld; nothing else calls it, and this runs before any export.
    unsafe { __wasm_call_ctors() }
}

// WGSL that uses subgroup operations must say so, and CubeCL's does not (2a3c997), so
// browsers refuse those kernels. Remove this once CubeCL writes the directive itself.
// Its uniformity check is off because CubeCL's control flow is uniform only in ways the
// browser cannot prove.
#[cfg(target_family = "wasm")]
#[wasm_bindgen(inline_js = r#"
export function enable_subgroups_in_shaders() {
  const proto = globalThis.GPUDevice?.prototype;
  if (!proto || proto.createShaderModule.po3dgs) return;
  const create = proto.createShaderModule;
  proto.createShaderModule = function (d) {
    const add = /\bsubgroup/.test(d.code) && !/^\s*enable\s[^;]*\bsubgroups\b/m.test(d.code);
    return create.call(this, add ? { ...d, code: "enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n" + d.code } : d);
  };
  proto.createShaderModule.po3dgs = true;
}
"#)]
extern "C" {
    fn enable_subgroups_in_shaders();
}

mod file;
use file::SyncAccessHandle;

static INIT_HOOKS: Once = Once::new();

fn install_hooks() {
    INIT_HOOKS.call_once(|| {
        console_error_panic_hook::set_once();
        wasm_logger::init(wasm_logger::Config::new(log::Level::Warn));
        #[cfg(target_family = "wasm")]
        enable_subgroups_in_shaders();
    });
}

fn to_js_err(err: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&format!("{err:#}"))
}

fn parse_settings(config_json: Option<String>) -> Result<TrainSettings, JsValue> {
    match config_json {
        Some(s) if !s.trim().is_empty() => serde_json::from_str(&s).map_err(to_js_err),
        _ => Ok(TrainSettings::default()),
    }
}

/// Files by name that stay outside this module's memory until they are read.
struct NamedFiles(HashMap<String, Uint8Array>);

impl NamedFiles {
    fn new(names: &Array, blobs: &Array) -> Result<Self, JsValue> {
        let count = names.length().min(blobs.length());
        (0..count)
            .map(|i| {
                let name = names.get(i).as_string().ok_or_else(|| JsValue::from_str("File names must be strings"))?;
                Ok((name, Uint8Array::new(&blobs.get(i))))
            })
            .collect::<Result<_, _>>()
            .map(Self)
    }
}

impl ImageFiles for NamedFiles {
    fn read(&self, name: &str) -> Option<Cow<'_, [u8]>> {
        self.0.get(name).map(|bytes| bytes.to_vec().into())
    }
}

/// Plain JS objects, also for JSON maps.
fn to_js(value: &impl serde::Serialize) -> Result<JsValue, JsValue> {
    value.serialize(&serde_wasm_bindgen::Serializer::json_compatible()).map_err(to_js_err)
}

/// Give free GPU memory back once more than `mib` MiB are held. Only counts before the GPU is first used.
#[wasm_bindgen(js_name = reclaimGpuMemoryAt)]
pub fn reclaim_gpu_memory_at(mib: u32) {
    splat_core::reclaim_gpu_memory_at(mib);
}

/// Initialize the browser WebGPU adapter and return adapter metadata as a JS object.
#[wasm_bindgen(js_name = initWebGpu)]
pub async fn init_webgpu() -> Result<JsValue, JsValue> {
    install_hooks();
    let ctx = splat_core::initialize().await.map_err(to_js_err)?;
    serde_wasm_bindgen::to_value(&ctx.adapter).map_err(to_js_err)
}

/// Run a tiny 32x32 Gaussian Splatting forward + backward autodiff smoke test on WebGPU.
#[wasm_bindgen(js_name = runSmokeTest)]
pub async fn run_smoke_test() -> Result<(), JsValue> {
    install_hooks();
    let ctx = splat_core::initialize().await.map_err(to_js_err)?;
    splat_core::smoke(&ctx.device).await.map_err(to_js_err)
}

/// A photo that another thread has decoded with [`decode_photo_for_training`].
#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(typescript_type = "TrainingPhoto")]
    pub type TrainingPhoto;
    #[wasm_bindgen(method, getter)]
    fn width(this: &TrainingPhoto) -> u32;
    #[wasm_bindgen(method, getter)]
    fn height(this: &TrainingPhoto) -> u32;
    #[wasm_bindgen(method, getter)]
    fn masked(this: &TrainingPhoto) -> bool;
    #[wasm_bindgen(method, getter)]
    fn pixels(this: &TrainingPhoto) -> Int32Array;
}

#[wasm_bindgen(typescript_custom_section)]
const TRAINING_PHOTO: &str = r#"
/** A photo as it is trained on, with its mask in the alpha bytes. */
export interface TrainingPhoto {
  width: number;
  height: number;
  masked: boolean;
  pixels: Int32Array<ArrayBuffer>;
}
"#;

/// Decodes a photo and its mask the way the trainer does. It needs no GPU, so that other threads can
/// do it for `createFromColmap`.
#[wasm_bindgen(js_name = decodePhoto)]
pub fn decode_photo_for_training(name: &str, photo: &[u8], mask: Option<Vec<u8>>, max_dim: u32) -> Result<TrainingPhoto, JsValue> {
    let DecodedPhoto { width, height, pixels, masked } = decode_photo(name, photo, mask.as_deref(), max_dim).map_err(to_js_err)?;
    let photo = js_sys::Object::new();
    for (key, value) in [("width", width.into()), ("height", height.into()), ("masked", masked.into()), ("pixels", Int32Array::from(&pixels[..]).into())] {
        js_sys::Reflect::set(&photo, &key.into(), &value)?;
    }
    Ok(photo.unchecked_into())
}

#[wasm_bindgen]
pub struct WebTrainer {
    inner: WebTrainerCore,
    plan: Plan,
}

#[wasm_bindgen]
impl WebTrainer {
    /// Create a ready-to-train synthetic 3D scene directly on WebGPU (zero external files needed).
    #[wasm_bindgen(js_name = createSynthetic)]
    pub async fn create_synthetic(
        num_views: u32,
        width: u32,
        height: u32,
        config_json: Option<String>,
    ) -> Result<WebTrainer, JsValue> {
        install_hooks();
        let ctx = splat_core::initialize().await.map_err(to_js_err)?;
        let plan = parse_settings(config_json)?
            .plan(num_views as usize, ctx.adapter.max_storage_buffer_binding_size)
            .map_err(to_js_err)?;
        let inner = WebTrainerCore::create_synthetic(ctx.device, num_views, width, height, plan.options.clone())
            .await
            .map_err(to_js_err)?;
        Ok(Self { inner, plan })
    }

    /// Create a trainer from in-memory COLMAP files (`cameras`, `images`, `points3D`) and raw image
    /// bytes. Masks share their image's name: 255 trains, 64 is sky, anything else is ignored.
    /// Decoded photos beyond `photo_memory` bytes go to `photo_file`, an empty file of this trainer alone;
    /// without it all of them stay in memory.
    /// `decoder` may decode the photos elsewhere: it is called with their names in the order they are
    /// needed, and returns a function that gives the promise of the next one's `TrainingPhoto`, or of
    /// `undefined` when there is none by that name. The photos and masks here are then not looked at.
    #[wasm_bindgen(js_name = createFromColmap)]
    #[allow(clippy::too_many_arguments)]
    pub async fn create_from_colmap(
        cameras: &[u8],
        cameras_is_text: bool,
        images: &[u8],
        images_is_text: bool,
        points3d: &[u8],
        points3d_is_text: bool,
        image_names: Array,
        image_blobs: Array,
        max_dim: u32,
        config_json: Option<String>,
        mask_names: Option<Array>,
        mask_blobs: Option<Array>,
        photo_file: Option<SyncAccessHandle>,
        photo_memory: f64,
        decoder: Option<Function>,
    ) -> Result<WebTrainer, JsValue> {
        install_hooks();
        let ctx = splat_core::initialize().await.map_err(to_js_err)?;
        let settings = parse_settings(config_json)?;
        let max_binding = ctx.adapter.max_storage_buffer_binding_size;
        let image_files = NamedFiles::new(&image_names, &image_blobs)?;
        let mask_files = NamedFiles::new(&mask_names.unwrap_or_default(), &mask_blobs.unwrap_or_default())?;
        let store = photo_file.map_or_else(PhotoStore::default, |file| PhotoStore::new(Arc::new(file::BrowserFile::new(file)), photo_memory as u64));
        let mut input = ColmapBytes {
                cameras,
                cameras_is_text,
                images,
                images_is_text,
                points3d,
                points3d_is_text,
                image_files: &image_files,
                mask_files: &mask_files,
                max_dim,
                store,
            };
        let seeds = settings.seed_limit(max_binding).map_err(to_js_err)?;
        let dataset = match decoder {
            Some(decoder) => {
                let mut model = ColmapModel::parse(&mut input).map_err(to_js_err)?;
                let names: Array = model.names().map(JsValue::from).collect();
                let count = names.length();
                let next: Function = decoder.call1(&JsValue::NULL, &names)?.dyn_into()?;
                for _ in 0..count {
                    let photo = JsFuture::from(js_sys::Promise::resolve(&next.call0(&JsValue::NULL)?)).await?;
                    let photo = (!photo.is_undefined()).then(|| {
                        let photo: TrainingPhoto = photo.unchecked_into();
                        DecodedPhoto { width: photo.width(), height: photo.height(), masked: photo.masked(), pixels: photo.pixels().to_vec() }
                    });
                    model.add(photo).map_err(to_js_err)?;
                }
                model.finish(seeds)
            }
            None => parse_colmap_memory(input, seeds),
        }
        .map_err(to_js_err)?;

        let plan = settings.plan(dataset.views.len(), max_binding).map_err(to_js_err)?;
        let inner = WebTrainerCore::from_dataset(ctx.device, dataset, plan.options.clone()).map_err(to_js_err)?;
        Ok(Self { inner, plan })
    }

    /// The options this run trains with, and notes on where they differ from the settings.
    pub fn plan(&self) -> Result<JsValue, JsValue> {
        to_js(&self.plan)
    }

    #[wasm_bindgen(js_name = numViews)]
    pub fn num_views(&self) -> usize {
        self.inner.num_views()
    }

    #[wasm_bindgen(js_name = numSplats)]
    pub fn num_splats(&self) -> u32 {
        self.inner.num_splats()
    }

    #[wasm_bindgen(js_name = stepCount)]
    pub fn step_count(&self) -> u32 {
        self.inner.step_count()
    }

    /// The step this run ends at; earlier than the target once growth has saturated.
    #[wasm_bindgen(js_name = totalSteps)]
    pub fn total_steps(&self) -> u32 {
        self.inner.total_steps()
    }

    #[wasm_bindgen(js_name = viewWidth)]
    pub fn view_width(&self, view_index: usize) -> Result<u32, JsValue> {
        self.inner
            .view_dimensions(view_index)
            .map(|(w, _)| w)
            .map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = viewHeight)]
    pub fn view_height(&self, view_index: usize) -> Result<u32, JsValue> {
        self.inner
            .view_dimensions(view_index)
            .map(|(_, h)| h)
            .map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = viewGroundTruthRgba)]
    pub fn view_ground_truth_rgba(&self, view_index: usize) -> Result<Uint8Array, JsValue> {
        let bytes = self
            .inner
            .view_ground_truth_rgba(view_index)
            .map_err(to_js_err)?;
        Ok(Uint8Array::from(bytes.as_slice()))
    }

    /// Run one async training step on WebGPU and return its `StepStats`.
    pub async fn step(&mut self) -> Result<JsValue, JsValue> {
        to_js(&self.inner.step().await.map_err(to_js_err)?)
    }

    /// PSNR and SSIM of the views kept out of training by `holdout_every`.
    pub async fn evaluate(&self) -> Result<JsValue, JsValue> {
        to_js(&self.inner.evaluate().await.map_err(to_js_err)?)
    }

    /// Render a dataset view as RGBA8 bytes (`width * height * 4`).
    #[wasm_bindgen(js_name = renderViewRgba)]
    pub async fn render_view_rgba(&self, view_index: usize) -> Result<Uint8Array, JsValue> {
        let bytes = self
            .inner
            .render_view_rgba(view_index)
            .await
            .map_err(to_js_err)?;
        Ok(Uint8Array::from(bytes.as_slice()))
    }

    /// Render an orbiting preview camera around the scene center as RGBA8 bytes.
    #[wasm_bindgen(js_name = renderOrbitRgba)]
    pub async fn render_orbit_rgba(
        &self,
        yaw: f32,
        pitch: f32,
        radius_scale: f32,
        width: u32,
        height: u32,
    ) -> Result<Uint8Array, JsValue> {
        let bytes = self
            .inner
            .render_orbit_rgba(yaw, pitch, radius_scale, width, height)
            .await
            .map_err(to_js_err)?;
        Ok(Uint8Array::from(bytes.as_slice()))
    }

    /// The splats as they are now, 32 bytes each, in a buffer of its own: position (3 x f32),
    /// scale (3 x f32), colour and opacity (4 x u8), rotation w, x, y, z (4 x u8). They are copied
    /// on the GPU before this returns, so the next `step` need not wait for the promise.
    #[wasm_bindgen(js_name = splatCloud, unchecked_return_type = "Promise<Uint8Array>")]
    pub fn splat_cloud(&self) -> Result<js_sys::Promise, JsValue> {
        let bytes = self.inner.splat_cloud().map_err(to_js_err)?;
        Ok(wasm_bindgen_futures::future_to_promise(async move {
            Ok(Uint8Array::from(&*bytes.await.map_err(to_js_err)?).into())
        }))
    }

    /// Export current Gaussian splats as a standard binary `.ply` byte array.
    #[wasm_bindgen(js_name = exportPly)]
    pub async fn export_ply(&self) -> Result<Uint8Array, JsValue> {
        let bytes = self.inner.export_ply().await.map_err(to_js_err)?;
        Ok(Uint8Array::from(bytes.as_slice()))
    }
}
