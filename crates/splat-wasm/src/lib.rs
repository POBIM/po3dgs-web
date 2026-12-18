//! WebAssembly / TypeScript bindings for `splat-core` on browser WebGPU.

use js_sys::{Array, Uint8Array};
use splat_core::dataset::{ColmapBytes, parse_colmap_memory};
use splat_core::{TrainConfig, WebTrainerCore};
use std::collections::HashMap;
use std::sync::Once;
use wasm_bindgen::prelude::*;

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

fn parse_config(config_json: Option<String>) -> Result<TrainConfig, JsValue> {
    match config_json {
        Some(s) if !s.trim().is_empty() => serde_json::from_str(&s).map_err(to_js_err),
        _ => Ok(TrainConfig::default()),
    }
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

#[wasm_bindgen]
pub struct WebTrainer {
    inner: WebTrainerCore,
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
        let cfg = parse_config(config_json)?;
        let inner = WebTrainerCore::create_synthetic(ctx.device, num_views, width, height, cfg)
            .await
            .map_err(to_js_err)?;
        Ok(Self { inner })
    }

    /// Create a trainer from in-memory COLMAP files (`cameras`, `images`, `points3D`) and raw image bytes.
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
    ) -> Result<WebTrainer, JsValue> {
        install_hooks();
        let ctx = splat_core::initialize().await.map_err(to_js_err)?;
        let cfg = parse_config(config_json)?;

        let count = image_names.length().min(image_blobs.length());
        let mut image_files = HashMap::with_capacity(count as usize);
        for i in 0..count {
            let name = image_names
                .get(i)
                .as_string()
                .ok_or_else(|| JsValue::from_str("image_names must contain strings"))?;
            let bytes = Uint8Array::new(&image_blobs.get(i)).to_vec();
            image_files.insert(name, bytes);
        }

        let max_points = (cfg.max_splats as usize / 2).max(50_000);
        let dataset = parse_colmap_memory(
            ColmapBytes {
                cameras,
                cameras_is_text,
                images,
                images_is_text,
                points3d,
                points3d_is_text,
                image_files: &image_files,
                max_dim,
            },
            max_points,
        )
        .map_err(to_js_err)?;

        let inner = WebTrainerCore::from_dataset(ctx.device, dataset, cfg).map_err(to_js_err)?;
        Ok(Self { inner })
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

    /// Run one async training step on WebGPU and return `{ step, loss, num_splats, view_index, step_ms }`.
    pub async fn step(&mut self) -> Result<JsValue, JsValue> {
        let stats = self.inner.step().await.map_err(to_js_err)?;
        serde_wasm_bindgen::to_value(&stats).map_err(to_js_err)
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

    /// Export current Gaussian splats as a standard binary `.ply` byte array.
    #[wasm_bindgen(js_name = exportPly)]
    pub async fn export_ply(&self) -> Result<Uint8Array, JsValue> {
        let bytes = self.inner.export_ply().await.map_err(to_js_err)?;
        Ok(Uint8Array::from(bytes.as_slice()))
    }
}
