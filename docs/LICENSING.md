# Licensing and Attribution (`po3dgs-web`)

`po3dgs-web` uses the SPDX expression **`MIT AND Apache-2.0`** to accurately preserve the
licenses of all upstream source components brought into this repository. Both sets of
obligations apply to the combined workspace; this is not a grant to relicense Apache-2.0
upstream code under MIT alone.

## File-level scope

| Path | License | Provenance |
| --- | --- | --- |
| `crates/pomap-core/` (except `src/sift.rs`), `crates/pomap-wasm/` | Apache-2.0 | Adapted from `POMap` (Apache-2.0) at `f4d9086`, or written for it here |
| `crates/pomap-core/src/sift.rs` | MIT | Original `po3dgs-web` code |
| `blood/` | MIT | Original `po3dgs-web` code, the algorithm of `crates/pomap-core/src/sift.rs` |
| `packages/sdk/src/loma/`, `packages/sdk/src/sfm/guided.ts`, `tools/loma-bench/` | Apache-2.0 | Adapted from `POMap` (Apache-2.0) |
| `packages/sdk/src/masks/` | Apache-2.0 | Adapted from the PO3DGS desktop app and `POMap` (Apache-2.0), or written for it here |
| `packages/sdk/src/depth/`, `tools/depth/`, `tools/weights.py` | Apache-2.0 | Written for it here, on the WebGPU code of `packages/sdk/src/loma/`; the network follows Depth Anything 3 (Apache-2.0) |
| `packages/sdk/src/cameras/{container,detect,layout,lenses,projector}.ts` | Apache-2.0 | Adapted from the PO3DGS desktop app and `POMap` (Apache-2.0) at `f4d9086` |
| `packages/sdk/src/viewer/{camera,cloud,scene-viewer,shaders,sort}.ts`, `packages/sdk/test/viewer.test.ts` | Apache-2.0 | Adapted from the viewer of the PO3DGS desktop app (Apache-2.0) at `f4d9086` |
| `crates/splat-core/src/gpu/` (except `context.rs`, `capabilities.rs`), `rendering/`, `objective/loss/`, `model/{splats,bounds,quaternion,initialize}.rs`, `dataset/camera.rs`, `optimization/adam.rs`, `refinement/{statistics,policy,constraints,apply}.rs` | Apache-2.0 | Adapted from POSplats / Brush (`a6abbf42`, `5ee20534`) |
| `crates/splat-core/src/training/plan.rs` | Apache-2.0 | Adapted from the PO3DGS desktop app (Apache-2.0) |
| `crates/splat-core/src/gpu/{context,capabilities}.rs`, `config/`, `training/` (except `plan.rs`), the other `refinement/` files, `objective/{mod,metrics}.rs`, `optimization/{adam16,fused_adam,perturbation}.rs`, `storage/ply.rs`, `dataset/{colmap_mem,manifest,mask,packed_store,pyramid,seeds}.rs`, `telemetry.rs`, `trainer.rs`, `examples/` | MIT | Original POSplats / `po3dgs-web` code |
| `crates/splat-wasm/`, the rest of `packages/sdk/`, `apps/web-demo/` and `tools/`, documentation & scripts | MIT | Original `po3dgs-web` code |
| SOG and SPZ files (`packages/sdk/src/formats/`) | MIT | Written from the published format descriptions of PlayCanvas and Niantic; no code of theirs is included |
| `lambda-twist`, `colored` and `buildid`, Rust dependencies used unchanged | MPL-2.0 | Source code on [crates.io](https://crates.io); license in [docs/LICENSE-lambda-twist.txt](LICENSE-lambda-twist.txt) |
| Other Rust & npm dependencies (`nalgebra`, `burn`, `wgpu`, `next`, etc.) | Their own licenses: MIT, Apache-2.0, BSD, ISC, Zlib and similar | Recorded in `Cargo.lock` and `package-lock.json` |
| ONNX Runtime Web and the libraries inside it, Sarabun font; not in this repository, but in the built app | MIT and others; OFL-1.1 | [docs/licenses/](licenses/) |
| Runtime and standard library of [Blood](https://github.com/anomalyco/blood), not in this repository; parts of them are in `blood/sift.wasm` of an app built with `npm run build:blood` | MIT | [docs/LICENSE-blood.txt](LICENSE-blood.txt) |
| LoMa model weights, not in this repository; the build puts converted copies into the web app | MIT; the matcher builds on LightGlue and the descriptor contains DINOv2 (both Apache-2.0) | [docs/LICENSE-loma.txt](LICENSE-loma.txt) |
| EoMT model weights, not in this repository; the build puts a converted copy into the web app | MIT; builds on DINOv2 (Apache-2.0) | [docs/LICENSE-eomt.txt](LICENSE-eomt.txt) |
| Weights of Depth Anything 3 (Base), not in this repository; the build puts a converted copy into the web app | Apache-2.0; builds on DINOv2 (Apache-2.0). Some larger versions of it are non-commercial; they are not used | [docs/LICENSE-da3.txt](LICENSE-da3.txt) |

## Redistribution requirements

When redistributing source or compiled WASM/JS bundles from this repository, retain:
- [LICENSE](../LICENSE) (MIT)
- [LICENSE-APACHE](../LICENSE-APACHE) (Apache-2.0)
- [NOTICE](../NOTICE) (upstream POMap, POSplats, Brush, gsplat, Raph Levien, SuperSplat, and lambda-twist attribution)
- [docs/ORIGINS.json](ORIGINS.json) and [docs/LICENSE-lambda-twist.txt](LICENSE-lambda-twist.txt)
- `licenses/third-party.txt` of the built app: `scripts/build-licenses.mjs` writes the license texts of all
  its dependencies there, and fails on a license that does not allow free use
- [docs/LICENSE-loma.txt](LICENSE-loma.txt), where the built app includes the LoMa models (the build copies it beside them),
  [docs/LICENSE-eomt.txt](LICENSE-eomt.txt), where it includes the EoMT model, and
  [docs/LICENSE-da3.txt](LICENSE-da3.txt), where it includes Depth Anything 3
- [docs/LICENSE-blood.txt](LICENSE-blood.txt), where the built app includes `blood/sift.wasm` (the build copies it beside it)

## Model weights policy

No neural model weights (`.onnx`, etc.) or AGPL-licensed assets are committed to this
repository. `scripts/build-models.mjs` downloads the LoMa, EoMT and Depth Anything 3 models from their authors,
checks them against fixed SHA-256 sums, converts them for WebGPU and adds their licenses. The
app works without them: it then uses the built-in SIFT, leaves nothing out of the photos and adds no points on plain surfaces.
