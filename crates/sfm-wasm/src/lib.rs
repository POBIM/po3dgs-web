// SPDX-License-Identifier: MIT
//! WebAssembly bindings for in-browser Structure-from-Motion (`sfm-core`).

use js_sys::{Array, Function, Uint8Array};
use serde::Deserialize;
use sfm_core::{
    ExternalPairMatches, ExternalViewInput, FeatureMatch, Keypoint, RawImageInput, SfmConfig,
    SfmResult, reconstruct_from_features, reconstruct_from_images,
};
use std::sync::Once;
use wasm_bindgen::prelude::*;
use web_time::Instant;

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

fn parse_config(config_json: Option<String>) -> Result<SfmConfig, JsValue> {
    match config_json {
        Some(s) if !s.trim().is_empty() => serde_json::from_str(&s).map_err(to_js_err),
        _ => Ok(SfmConfig::default()),
    }
}

#[wasm_bindgen]
pub struct SfmOutput {
    inner: SfmResult,
}

#[wasm_bindgen]
impl SfmOutput {
    #[wasm_bindgen(js_name = camerasBin)]
    pub fn cameras_bin(&self) -> Uint8Array {
        Uint8Array::from(self.inner.colmap.cameras_bin.as_slice())
    }

    #[wasm_bindgen(js_name = imagesBin)]
    pub fn images_bin(&self) -> Uint8Array {
        Uint8Array::from(self.inner.colmap.images_bin.as_slice())
    }

    #[wasm_bindgen(js_name = points3dBin)]
    pub fn points3d_bin(&self) -> Uint8Array {
        Uint8Array::from(self.inner.colmap.points3d_bin.as_slice())
    }

    pub fn stats(&self) -> Result<JsValue, JsValue> {
        serde_wasm_bindgen::to_value(&self.inner.stats).map_err(to_js_err)
    }

    pub fn cameras(&self) -> Result<JsValue, JsValue> {
        serde_wasm_bindgen::to_value(&self.inner.cameras).map_err(to_js_err)
    }
}

/// Reconstruct camera poses & sparse 3D point cloud directly from raw image bytes (JPG/PNG/WebP).
#[wasm_bindgen(js_name = reconstructFromImages)]
pub fn wasm_reconstruct_from_images(
    image_names: Array,
    image_blobs: Array,
    config_json: Option<String>,
    on_progress: Option<Function>,
) -> Result<SfmOutput, JsValue> {
    install_hooks();
    let cfg = parse_config(config_json)?;

    let count = image_names.length().min(image_blobs.length());
    let mut inputs = Vec::with_capacity(count as usize);
    for i in 0..count {
        let name = image_names
            .get(i)
            .as_string()
            .ok_or_else(|| JsValue::from_str("image_names must contain strings"))?;
        let bytes = Uint8Array::new(&image_blobs.get(i)).to_vec();
        inputs.push(RawImageInput {
            name,
            bytes,
            focal_px: None,
        });
    }

    let result = reconstruct_from_images(&inputs, &cfg, |stage, progress| {
        if let Some(cb) = &on_progress {
            let _ = cb.call2(
                &JsValue::NULL,
                &JsValue::from_str(stage),
                &JsValue::from_f64(progress as f64),
            );
        }
    })
    .map_err(to_js_err)?;

    Ok(SfmOutput { inner: result })
}

#[derive(Deserialize)]
struct ExternalFeaturesPayload {
    views: Vec<ExternalViewPayload>,
    matches: Vec<ExternalPairPayload>,
}

#[derive(Deserialize)]
struct ExternalViewPayload {
    name: String,
    width: u32,
    height: u32,
    focal_px: Option<f64>,
    keypoints: Vec<Keypoint>,
}

#[derive(Deserialize)]
struct ExternalPairPayload {
    view_a: usize,
    view_b: usize,
    matches: Vec<FeatureMatch>,
}

/// Reconstruct camera poses & sparse 3D points from external features/matches
/// (for plugging in `onnxruntime-web` models such as LoMa, XFeat, or SuperPoint+LightGlue).
#[wasm_bindgen(js_name = reconstructFromExternalFeatures)]
pub fn wasm_reconstruct_from_external_features(
    payload_json: &str,
    config_json: Option<String>,
    on_progress: Option<Function>,
) -> Result<SfmOutput, JsValue> {
    install_hooks();
    let t0 = Instant::now();
    let cfg = parse_config(config_json)?;
    let payload: ExternalFeaturesPayload = serde_json::from_str(payload_json).map_err(to_js_err)?;

    let views: Vec<ExternalViewInput> = payload
        .views
        .into_iter()
        .map(|v| ExternalViewInput {
            name: v.name,
            width: v.width,
            height: v.height,
            focal_px: v.focal_px,
            keypoints: v.keypoints,
        })
        .collect();
    let pairs: Vec<ExternalPairMatches> = payload
        .matches
        .into_iter()
        .map(|p| ExternalPairMatches {
            view_a: p.view_a,
            view_b: p.view_b,
            matches: p.matches,
        })
        .collect();

    let result = reconstruct_from_features(&views, &pairs, None, &cfg, t0, |stage, progress| {
        if let Some(cb) = &on_progress {
            let _ = cb.call2(
                &JsValue::NULL,
                &JsValue::from_str(stage),
                &JsValue::from_f64(progress as f64),
            );
        }
    })
    .map_err(to_js_err)?;

    Ok(SfmOutput { inner: result })
}
