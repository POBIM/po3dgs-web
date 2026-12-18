# Licensing and Attribution (`po3dgs-web`)

`po3dgs-web` uses the SPDX expression **`MIT AND Apache-2.0`** to accurately preserve the
licenses of all upstream source components brought into this repository. Both sets of
obligations apply to the combined workspace; this is not a grant to relicense Apache-2.0
upstream code under MIT alone.

## File-level scope

| Path | License | Provenance |
| --- | --- | --- |
| `crates/sfm-core/src/{five_point,geometry,ba,mapper}.rs` | Apache-2.0 | Adapted from `POMap` (Apache-2.0) |
| `crates/sfm-core/src/{features,colmap_export,lib}.rs`, `crates/sfm-wasm/` | MIT | Original `po3dgs-web` code |
| `crates/splat-core/src/gpu/` (except `context.rs`, `capabilities.rs`), `rendering/`, `objective/loss/`, `model/{splats,bounds,quaternion,initialize}.rs`, `dataset/camera.rs`, `optimization/adam.rs` | Apache-2.0 | Adapted from POSplats / Brush (`a6abbf42`, `5ee20534`) |
| `crates/splat-core/src/gpu/{context,capabilities}.rs`, `optimization/{adam16,fused_adam,perturbation}.rs`, `storage/ply.rs`, `dataset/colmap_mem.rs`, `trainer.rs` | MIT | Original POSplats / `po3dgs-web` code |
| `crates/splat-wasm/`, `packages/sdk/`, `apps/web-demo/`, documentation & scripts | MIT | Original `po3dgs-web` code |
| Third-party Rust & npm dependencies (`lambda-twist`, `nalgebra`, `burn`, `wgpu`, etc.) | Their own licenses | Recorded in `Cargo.lock`, `package-lock.json`, and `docs/LICENSE-lambda-twist.txt` |

## Redistribution requirements

When redistributing source or compiled WASM/JS bundles from this repository, retain:
- [LICENSE](../LICENSE) (MIT)
- [LICENSE-APACHE](../LICENSE-APACHE) (Apache-2.0)
- [NOTICE](../NOTICE) (upstream POMap, POSplats, Brush, gsplat, Raph Levien, and lambda-twist attribution)
- [docs/ORIGINS.json](ORIGINS.json) and [docs/LICENSE-lambda-twist.txt](LICENSE-lambda-twist.txt)

## Model weights policy

No neural model weights (`.onnx`, etc.) or AGPL-licensed assets are committed to this
repository. The built-in SIFT-128 SfM frontend requires zero external weights; optional
external ONNX frontends (`onnxruntime-web` with LoMa / XFeat / LightGlue) load weights from
user-specified URLs with independent model-license terms.
