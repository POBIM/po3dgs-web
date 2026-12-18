# po3dgs-web

[![CI](https://github.com/POBIM/po3dgs-web/actions/workflows/ci.yml/badge.svg)](https://github.com/POBIM/po3dgs-web/actions/workflows/ci.yml)
[![Deploy GitHub Pages](https://github.com/POBIM/po3dgs-web/actions/workflows/pages.yml/badge.svg)](https://pobim.github.io/po3dgs-web/)

Open-source **Photo/Video-to-3D Gaussian Splatting** full pipeline in **Rust → WebAssembly + WebGPU**, callable from **TypeScript** so **both Structure-from-Motion (SfM) and 3DGS training** run directly in the browser on any machine with WebGPU (macOS, Windows, Linux — zero CUDA, Metal, Python, or COLMAP install required).

- **Live WebGPU Studio**: https://pobim.github.io/po3dgs-web/
- **Repository**: https://github.com/POBIM/po3dgs-web

> **Status: Phase 3 (Full Browser Studio)** — Upload a **video (MP4/MOV/WebM)** or **overlapping photos (JPG/PNG/WebP)** directly in the browser → sharpness-aware frame sampling → non-blocking **Dedicated SfM Web Worker** (`sfm-wasm`: multi-scale SIFT-128 + 5-point RANSAC + Lambda-Twist P3P + Schur LM BA) → automatic **OPFS session cache/resume** → auto GPU presets (`Lite` / `Balanced` / `High`) → live WebGPU 3DGS training (`splat-wasm`) → interactive 3D orbit preview & binary `.ply` / COLMAP `.bin` export.

## Architecture

```text
po3dgs-web/
├── crates/
│   ├── sfm-core/       # Pure-Rust SfM (SIFT-128, POMap 5-point solver, Lambda-Twist P3P, Schur BA)
│   ├── sfm-wasm/       # wasm-bindgen bindings (~460 KB gzipped) for in-browser SfM
│   ├── splat-core/     # Cross-platform Burn + CubeCL + wgpu 3DGS trainer (native & wasm32)
│   └── splat-wasm/     # wasm-bindgen bindings exposing async WebGPU trainer API
├── packages/
│   └── sdk/            # TypeScript SDK (@po3dgs/web-sdk) combining sfm-wasm + splat-wasm
├── apps/
│   └── web-demo/       # Interactive WebGPU Studio (Upload Photos -> SfM -> Train -> Orbit -> .ply)
└── docs/
    ├── LICENSING.md    # File-level MIT / Apache-2.0 scope
    ├── ORIGINS.json    # Upstream POSplats / Brush provenance
    └── LICENSE-lambda-twist.txt
```

### Roadmap
- [x] **MVP 1**: `splat-core` + `splat-wasm` (WebGPU 3DGS training, COLMAP `.bin`/`.txt` loader, synthetic 3D scene, orbit preview, `.ply` export)
- [x] **Phase 2**: `sfm-core` + `sfm-wasm` (in-browser SIFT-128 + 5-point + P3P + Schur BA from raw photos → COLMAP `.bin` → WebGPU 3DGS training, plus pluggable `reconstructFromExternalFeatures` API for `onnxruntime-web` LoMa/XFeat/LightGlue)
- [x] **Phase 3**: Dedicated SfM Web Worker + cancellation, sharpness-aware video frame extraction (MP4/MOV/WebM), OPFS session cache/resume, auto WebGPU device profiles (`Lite`/`Balanced`/`High`), and pluggable `FeatureMatcherFrontend` / `MaskFrontend` interfaces for `onnxruntime-web`

## Prerequisites

- Rust toolchain with `wasm32-unknown-unknown` target:
  ```bash
  rustup target add wasm32-unknown-unknown
  ```
- [`wasm-pack`](https://rustwasm.github.io/wasm-pack/)
- Node.js 18+ and npm
- A WebGPU-enabled browser (Chrome 113+, Edge 113+, Safari 18+, Firefox Nightly)

## Quick Start

```bash
# 1. Install JS/TS workspace dependencies
npm install

# 2. Build both Rust -> WASM packages (splat-wasm + sfm-wasm)
npm run build:wasm

# 3. Start the interactive WebGPU studio
npm run dev
```

Open the local Vite URL in a WebGPU browser:
1. **Real Photos (Full Pipeline)**: Click **Upload Real Photos (Full Pipeline)…** and pick 5–40 overlapping JPG/PNG/WebP photos of an object or scene → watch in-browser SfM register cameras & triangulate 3D points → click **Start Training** → inspect in **Free Orbit Preview** → **Download `.ply`** (or **Export COLMAP `.bin`**).
2. **Existing COLMAP Folder**: Click **Load COLMAP Folder…** to skip SfM and train directly.
3. **Instant Demo**: Click **Synthetic Demo** → **Start Training** to verify WebGPU training with zero files.

## TypeScript SDK Usage

```ts
import { initWebGpu, GaussianTrainer, downloadBytes } from "@po3dgs/web-sdk";

await initWebGpu();

// Full pipeline: Raw Photos -> In-Browser SfM -> WebGPU 3DGS Trainer
const { trainer, sfm } = await GaussianTrainer.createFromPhotos(photoFiles, {
  maxDim: 512,
  sfmConfig: { max_image_dim: 800, max_features: 1800 },
  trainConfig: { total_steps: 1000, max_splats: 150_000 },
  onProgress: (stage, pct) => console.log(`${Math.round(pct * 100)}% ${stage}`),
});

console.log(
  `SfM registered ${sfm.stats.registered_images}/${sfm.stats.total_images} cameras,`,
  `${sfm.stats.num_points} points, RMSE ${sfm.stats.mean_reproj_error_px.toFixed(2)} px`
);

for (let i = 0; i < 1000; i++) {
  await trainer.step();
}

downloadBytes(await trainer.exportPly(), "reconstructed.ply");
trainer.dispose();
```

## Licensing & Attribution

This repository is licensed under **`MIT AND Apache-2.0`** to faithfully preserve all upstream licenses:
- Original `po3dgs-web` code (`crates/sfm-core/src/{features,colmap_export,lib}.rs`, `crates/sfm-wasm`, `crates/splat-wasm`, `packages/sdk`, `apps/web-demo`, and original POSplats modules): **MIT** ([LICENSE](LICENSE))
- SfM geometry, 5-point solver, incremental mapper, and Schur BA adapted from `POMap`: **Apache-2.0** ([LICENSE-APACHE](LICENSE-APACHE))
- GPU kernels, rendering, loss, optimizer, and model modules adapted from POSplats / [Brush](https://github.com/ArthurBrussee/brush): **Apache-2.0** ([LICENSE-APACHE](LICENSE-APACHE))
- P3P solver via `lambda-twist`: **MIT** ([docs/LICENSE-lambda-twist.txt](docs/LICENSE-lambda-twist.txt))

See [NOTICE](NOTICE) and [docs/LICENSING.md](docs/LICENSING.md) for complete attribution and file-level scope.
