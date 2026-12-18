# po3dgs-web

Open-source **3D Gaussian Splatting** engine in **Rust → WebAssembly + WebGPU**, callable from **TypeScript** so training runs directly in the browser on any machine with WebGPU (macOS, Windows, Linux, no CUDA/Metal/Python install required).

> **Status: MVP 1** — Real WebGPU 3DGS training (`splat-core` + `splat-wasm`), TypeScript SDK (`@po3dgs/web-sdk`), and an interactive Vite demo (`apps/web-demo`) supporting both instant 1-click synthetic 3D scenes and local COLMAP folders, with live preview and binary `.ply` export.

## Architecture

```text
po3dgs-web/
├── crates/
│   ├── splat-core/     # Cross-platform Burn + CubeCL + wgpu 3DGS trainer (native & wasm32)
│   └── splat-wasm/     # wasm-bindgen bindings exposing async JS/TS API
├── packages/
│   └── sdk/            # TypeScript SDK (@po3dgs/web-sdk) + generated WASM pkg
├── apps/
│   └── web-demo/       # Interactive WebGPU training & orbit preview web studio
└── docs/
    ├── LICENSING.md    # File-level MIT / Apache-2.0 scope
    └── ORIGINS.json    # Upstream provenance record
```

### Planned Full-Pipeline Roadmap
- [x] **MVP 1**: `splat-core` + `splat-wasm` (WebGPU 3DGS training, COLMAP `.bin`/`.txt` in-memory loader, synthetic 3D scene, orbit preview, `.ply` export)
- [ ] **Phase 2**: `sfm-core` + `sfm-wasm` + `onnxruntime-web` (WebGPU EP) for in-browser feature extraction, matching, SfM, and Bundle Adjustment
- [ ] **Phase 3**: WebCodecs video frame extraction, optional MIT sky masking, OPFS disk-backed cache/resume, and Web Worker execution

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

# 2. Compile Rust -> WASM package into packages/sdk/pkg
npm run build:wasm

# 3. Start the interactive WebGPU demo
npm run dev
```

Then open the local Vite URL in a WebGPU browser:
1. Click **Run Smoke Test** to verify WebGPU forward + autodiff backward kernels on your GPU.
2. Click **Load Synthetic 3D Scene** → **Start Training** to watch 3D Gaussians converge live on WebGPU, switch to **Free Orbit Preview** to rotate in 3D, or click **Download `.ply`**.
3. Or click **Load COLMAP Folder…** and select a directory containing `cameras.(bin|txt)`, `images.(bin|txt)`, `points3D.(bin|txt)`, and images.

## TypeScript SDK Usage

```ts
import { initWebGpu, GaussianTrainer, downloadBytes } from "@po3dgs/web-sdk";

const adapter = await initWebGpu();
console.log("Running on:", adapter.name, adapter.backend);

const trainer = await GaussianTrainer.createSynthetic({
  numViews: 16,
  width: 256,
  height: 256,
  config: { total_steps: 600, max_splats: 100_000 },
});

for (let i = 0; i < 600; i++) {
  const stats = await trainer.step();
  console.log(stats.step, stats.loss, stats.num_splats);
}

const ply = await trainer.exportPly();
downloadBytes(ply, "scene.ply");
trainer.dispose();
```

## Licensing & Attribution

This repository is licensed under **`MIT AND Apache-2.0`** to faithfully preserve all upstream licenses:
- Original `po3dgs-web` code (`crates/splat-wasm`, `packages/sdk`, `apps/web-demo`, and original POSplats modules): **MIT** ([LICENSE](LICENSE))
- GPU kernels, rendering, loss, optimizer, and model modules adapted from POSplats / [Brush](https://github.com/ArthurBrussee/brush): **Apache-2.0** ([LICENSE-APACHE](LICENSE-APACHE))

See [NOTICE](NOTICE) and [docs/LICENSING.md](docs/LICENSING.md) for complete attribution (including POSplats, Brush, gsplat, and Raph Levien) and file-level scope.
