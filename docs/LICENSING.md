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
| `packages/sdk/src/loma/`, `packages/sdk/src/sfm/guided.ts`, `tools/loma-bench/` | Apache-2.0 | Adapted from `POMap` (Apache-2.0) |
| `crates/splat-core/src/gpu/` (except `context.rs`, `capabilities.rs`), `rendering/`, `objective/loss/`, `model/{splats,bounds,quaternion,initialize}.rs`, `dataset/camera.rs`, `optimization/adam.rs`, `refinement/{statistics,policy,constraints,apply}.rs` | Apache-2.0 | Adapted from POSplats / Brush (`a6abbf42`, `5ee20534`) |
| `crates/splat-core/src/training/plan.rs` | Apache-2.0 | Adapted from the PO3DGS desktop app (Apache-2.0) |
| `crates/splat-core/src/gpu/{context,capabilities}.rs`, `config/`, `training/` (except `plan.rs`), the other `refinement/` files, `objective/{mod,metrics}.rs`, `optimization/{adam16,fused_adam,perturbation}.rs`, `storage/ply.rs`, `dataset/{colmap_mem,manifest,mask,pyramid,seeds}.rs`, `telemetry.rs`, `trainer.rs`, `examples/` | MIT | Original POSplats / `po3dgs-web` code |
| `crates/splat-wasm/`, the rest of `packages/sdk/`, `apps/web-demo/` and `tools/`, documentation & scripts | MIT | Original `po3dgs-web` code |
| Third-party Rust & npm dependencies (`lambda-twist`, `nalgebra`, `burn`, `wgpu`, etc.) | Their own licenses | Recorded in `Cargo.lock`, `package-lock.json`, and `docs/LICENSE-lambda-twist.txt` |
| LoMa model weights, not in this repository; the build puts converted copies into the web app | MIT; the matcher builds on LightGlue (Apache-2.0) | [docs/LICENSE-loma.txt](LICENSE-loma.txt) |

## Redistribution requirements

When redistributing source or compiled WASM/JS bundles from this repository, retain:
- [LICENSE](../LICENSE) (MIT)
- [LICENSE-APACHE](../LICENSE-APACHE) (Apache-2.0)
- [NOTICE](../NOTICE) (upstream POMap, POSplats, Brush, gsplat, Raph Levien, and lambda-twist attribution)
- [docs/ORIGINS.json](ORIGINS.json) and [docs/LICENSE-lambda-twist.txt](LICENSE-lambda-twist.txt)
- [docs/LICENSE-loma.txt](LICENSE-loma.txt), where the built app includes the LoMa models (the build copies it beside them)

## Model weights policy

No neural model weights (`.onnx`, etc.) or AGPL-licensed assets are committed to this
repository. `scripts/build-models.mjs` downloads the LoMa models from their authors' release,
checks them against fixed SHA-256 sums, converts them for WebGPU and adds their licenses. The
app works without them: it then uses the built-in SIFT.
