# po3dgs-web

[![CI](https://github.com/POBIM/po3dgs-web/actions/workflows/ci.yml/badge.svg)](https://github.com/POBIM/po3dgs-web/actions/workflows/ci.yml)
[![Deploy GitHub Pages](https://github.com/POBIM/po3dgs-web/actions/workflows/pages.yml/badge.svg)](https://pobim.github.io/po3dgs-web/)

Open-source **Photo/Video-to-3D Gaussian Splatting** full pipeline in **Rust → WebAssembly + WebGPU**, callable from **TypeScript** so **both Structure-from-Motion (SfM) and 3DGS training** run directly in the browser on any machine with WebGPU (macOS, Windows, Linux — zero CUDA, Metal, Python, or COLMAP install required).

- **Live WebGPU Studio**: https://pobim.github.io/po3dgs-web/
- **Repository**: https://github.com/POBIM/po3dgs-web

Give it a **video** or **overlapping photos** and it does what the PO3DGS desktop app does, in the browser:

1. **Frames**: reads the video with WebCodecs, on the graphics chip where possible, and takes three photos a second. The settings change how many, and can have the sharpest frame of each moment picked instead, which takes longer.
2. **Cameras**: finds and matches features with the LoMa networks on WebGPU, then places the cameras with POMap compiled to WebAssembly. Focal length, lens distortion and, with 8 photos or more, where the middle of the lens is are worked out from the photos. Browsers that cannot run LoMa use SIFT, which finds fewer matches. If you choose so in the settings, people, vehicles, animals and the sky are found first (EoMT on WebGPU) and left out of the cameras and the model. Another choice there, still experimental, lets a network (Depth Anything 3 on WebGPU) look at the photos once the cameras are placed, and add points on plain walls and other surfaces where nothing could be matched. It works for photos, video and 360 degree cameras.
3. **Training**: trains the splats on WebGPU, in a worker of its own, so the page stays smooth.
4. **Result**: look around in 3D and export `.ply`, `.sog`, `.spz` or COLMAP `.bin`.

Every step can be watched: the matches of each photo pair, the cameras and points as they are placed, the model as it grows, and how much CPU, GPU and memory the app uses. Each job is kept as a project in the browser's own storage, with its photos, cameras, model and report.

## Architecture

```text
po3dgs-web/
├── crates/
│   ├── pomap-core/     # POMap's camera placement without files, GPU or threads; SIFT fallback
│   ├── pomap-wasm/     # wasm-bindgen bindings of pomap-core
│   ├── splat-core/     # Cross-platform Burn + CubeCL + wgpu 3DGS trainer (native & wasm32)
│   └── splat-wasm/     # wasm-bindgen bindings exposing async WebGPU trainer API
├── packages/
│   └── sdk/            # TypeScript SDK (@po3dgs/web-sdk): video frames, LoMa, cameras, training,
│                       #   3D viewer, file formats, projects
├── apps/
│   └── web-demo/       # The studio: a Next.js app exported as static files, with no server
├── blood/              # Experiment: the SIFT fallback in the Blood language, off by default
├── scripts/            # Build steps: WASM packages, AI models and licence texts
├── tools/              # Benchmarks and the converters of the AI models
└── docs/
    ├── LICENSING.md    # File-level MIT / Apache-2.0 scope
    ├── ORIGINS.json    # Upstream POSplats / Brush / POMap provenance
    ├── LICENSE-da3.txt
    ├── LICENSE-eomt.txt
    ├── LICENSE-loma.txt
    ├── LICENSE-lambda-twist.txt
    └── licenses/       # Licence texts that no package brings along: ONNX Runtime, Sarabun
```

### Training engine

`splat-core` runs the trainer of the PO3DGS desktop app (POSplats, policy v8): the same growth and refinement, learned exposure, camera pose refinement, fisheye ray response, saturation stop and Compact Sharp. `TrainConfig` takes the desktop's settings and plans a run the same way.

Training needs 10 storage buffers per shader, which Chrome and Edge offer on desktop GPUs; `initWebGpu()` explains it when a browser has fewer. Subgroups are used when the browser has them and make training faster. As on the desktop, decoded photos beyond 2 GB (0.8 GB on small devices) wait in a temporary file, here in the browser's own storage, so memory does not limit their number; the file is deleted after the job. Not in the browser version yet: checkpoints.

`node tools/browser-bench/run.mjs --scene <COLMAP folder>` trains a scene in headless Chrome and prints speed, splat count and held-out scores; `cargo run --release --example bench_train` does the same natively.

### Camera placement

`pomap-core` is the mapper of the desktop app with the same settings: pair planning, geometric verification, focal length search, a coarse pass over all photos and a second pass with the pairs found around the placed cameras. With the cameras final, up to 16,384 features per photo are matched again on the GPU and become extra points: first within a radius of the place that the verified matches around a feature predict, then along the whole epipolar line. The first step stands in for the desktop's dense pairs, which run LoMa on tiles around the same predictions. The mapper runs on up to eight threads, with the same result as on one. The memory that they share needs two headers which static hosts such as GitHub Pages cannot send, so a small service worker (`apps/web-demo/public/isolation.js`) adds them. In Safari, whose workers do not start under it, and in `npm run dev`, which leaves it out, the mapper uses one thread. The descriptors of the photos wait in the browser's own storage and not in memory. Stitched 360° photos and videos (2:1) and the `.osv` files of the DJI Osmo 360, with both of its fisheye lenses, are placed as on the desktop. The `.insv` files of Insta360 cameras are used the same way, starting from the lens calibration that the camera writes into them; from an X3 at 5.7K choose both files of a recording. How they are read follows the notes of [raw360-formats](https://github.com/freeKC/raw360-formats). Not in the browser version yet: the desktop's dense point step (MVS), and leaving people out of stitched 360° pictures.

### Points on plain surfaces

Matching finds nothing on a white wall. When the switch in the settings is on, `packages/sdk/src/depth` adds points there after the cameras are placed, and leaves the cameras and the matched points as they are:

1. Depth Anything 3 (Base, 80 MB with 4-bit weights) looks at up to 32 overlapping pictures at a time, on the WebGPU code of LoMa, and tells the depth of every pixel. Views of stitched panoramas are flat already; the round pictures of a two-lens 360 degree camera are cut into four flat ones each, without their rim.
2. The depths are bent until they agree with the matched points that each picture shows.
3. Only what other pictures, taken from elsewhere, confirm within 1.5% becomes a point. The trainer takes these points for unmeasured, and drops them first where there are too many.
4. Where a surface has a pattern, small patches of the photos themselves, up to 1600 pixels wide, tell more exactly where a point belongs: it slides along its ray to where the photos look the same. Points beside it on the same surface go the same way.

While the graphics card looks at one group, several threads read the pictures of the next and bend the depths of the one before.

It needs a GPU with 16-bit shaders (`shader-f16`), like LoMa. Without one, or when anything else fails, the model is built as before and the report says why.

## Prerequisites

- Rust toolchain with `wasm32-unknown-unknown` target:
  ```bash
  rustup target add wasm32-unknown-unknown
  rustup component add rust-src   # the mapper with threads compiles the standard library too
  ```
- [`wasm-pack`](https://rustwasm.github.io/wasm-pack/)
- Node.js 20.9+ and npm
- Python 3.9+, to convert the LoMa models (a 784 MB download, once); without it the app falls back to SIFT
- Python 3.12+ or [uv](https://docs.astral.sh/uv/), to convert the EoMT model (about 1 GB of packages); without it the app cannot leave out people and sky
- Python 3.10+, to convert the Depth Anything 3 model (a 542 MB download, once); without it the app cannot add points on plain surfaces
- A WebGPU-enabled browser (Chrome 113+, Edge 113+, Safari 18+, Firefox Nightly). On Windows laptops with two graphics chips, Chrome and Edge use the slower one until `chrome://flags/#force-high-performance-gpu` is enabled; no page can do that itself, so the studio notices and shows how

## Quick Start

```bash
# 1. Install JS/TS workspace dependencies
npm install

# 2. Start the studio. The first run compiles the Rust packages to WASM and downloads the AI
#    models; later runs only do so again after a change to their sources.
npm run dev
```

Open http://localhost:3000 in a WebGPU browser:
1. **Photos or video (full pipeline)**: choose overlapping JPG/PNG/WebP photos or a video, then **Build the model**. The browser places the cameras (SfM) and trains the splats; look around and export them on the **Result** page.
2. **Existing COLMAP folder**: **Load COLMAP…** skips SfM and trains directly.
3. **Saved work**: the **Projects** page opens earlier jobs and trains them again without placing the cameras anew. **Open PLY / SOG / SPZ…** on the **Result** page shows a model file.
4. **Instant demo**: **Synthetic Demo** trains a small scene with zero files.

`npm run build` writes the static site to `apps/web-demo/out`. Set `BASE_PATH=/folder` when it is not served from the root of its domain.

[`blood/`](blood/README.md) holds an experiment: the SIFT fallback written in [Blood](https://github.com/anomalyco/blood), a new language, as a separate build of the app. The normal build neither needs nor contains it.

## TypeScript SDK Usage

```ts
import { initWebGpu, GaussianTrainer, DEVICE_PROFILES, convertSplats, downloadBytes } from "@po3dgs/web-sdk";

await initWebGpu();

// Full pipeline: Raw Photos -> In-Browser SfM -> WebGPU 3DGS Trainer
const { trainer, sfm } = await GaussianTrainer.createFromPhotos(photoFiles, {
  maxDim: 1280,
  // The folder `npm run build:models` writes. Without it, SIFT is used.
  sfm: {
    lomaModelUrl: "/models/loma/",
    // Optional: what to leave out of the cameras and the model.
    masks: { modelUrl: "/models/eomt/", targets: { people: true, sky: true } },
    // Optional: points on plain surfaces, with settings for how much the device can take.
    depth: { modelUrl: "/models/da3/", settings: DEVICE_PROFILES.balanced.depth },
  },
  trainConfig: { iterations: 10_000, max_splats: 500_000 },
  onProgress: (stage, pct) => console.log(`${Math.round(pct * 100)}% ${stage}`),
  // Optional: every step, photo pair, camera and point as it is found.
  onEvents: (events) => console.log(events),
});

console.log(
  `SfM registered ${sfm.stats.registered_images}/${sfm.stats.total_images} cameras,`,
  `${sfm.stats.num_points} points, RMSE ${sfm.stats.mean_reproj_error_px.toFixed(2)} px`
);

// Short settings are raised to what growth needs, and runs stop early once growth saturates.
// `signal` pauses the training; the next `train()` goes on from there.
await trainer.train({
  onSteps: (steps) => console.log(steps.at(-1)),
});

const { bytes } = await convertSplats(await trainer.exportPly(), "spz");
downloadBytes(bytes, "reconstructed.spz");
trainer.dispose();
```

The SDK also has the parts the studio is made of: `createSceneViewer` (3D view of cameras, points and splats), `createProjectStore` (projects in the browser's storage), `readSplats` / `convertSplats` (PLY, SOG and SPZ files) and `resourceMonitor` (what the app uses of CPU, GPU and memory).

## Licensing & Attribution

This repository is licensed under **`MIT AND Apache-2.0`** to faithfully preserve all upstream licenses:
- Original `po3dgs-web` code (`crates/splat-wasm`, most of `packages/sdk`, `apps/web-demo`, and original POSplats modules): **MIT** ([LICENSE](LICENSE))
- Camera placement (`crates/pomap-core`, `crates/pomap-wasm`) and the LoMa frontend (`packages/sdk/src/loma`) adapted from `POMap`: **Apache-2.0** ([LICENSE-APACHE](LICENSE-APACHE))
- GPU kernels, rendering, loss, optimizer, and model modules adapted from POSplats / [Brush](https://github.com/ArthurBrussee/brush): **Apache-2.0** ([LICENSE-APACHE](LICENSE-APACHE))
- LoMa models, which the build downloads and converts: **MIT**, with a matcher that builds on LightGlue and a descriptor that contains DINOv2 (both **Apache-2.0**) ([docs/LICENSE-loma.txt](docs/LICENSE-loma.txt))
- EoMT model, which the build downloads and converts: **MIT**, building on DINOv2 (**Apache-2.0**) ([docs/LICENSE-eomt.txt](docs/LICENSE-eomt.txt)); the mask code (`packages/sdk/src/masks`) is adapted from the PO3DGS desktop app and `POMap`: **Apache-2.0**
- Depth Anything 3 model (Base), which the build downloads and converts: **Apache-2.0**, building on DINOv2 (**Apache-2.0**) ([docs/LICENSE-da3.txt](docs/LICENSE-da3.txt)); the code that runs it (`packages/sdk/src/depth`): **Apache-2.0**
- P3P solver via `lambda-twist`, used unchanged: **MPL-2.0** ([docs/LICENSE-lambda-twist.txt](docs/LICENSE-lambda-twist.txt))
- Everything else that ships in the app: `npm run build:licenses` collects the licence texts into `licenses/third-party.txt` beside the app, and stops the build when a dependency has a licence that is not on its list of free ones

See [NOTICE](NOTICE) and [docs/LICENSING.md](docs/LICENSING.md) for complete attribution and file-level scope.
