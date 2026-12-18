# Licensing and Attribution (`po3dgs-web`)

`po3dgs-web` uses the SPDX expression **`MIT AND Apache-2.0`** to accurately preserve the
licenses of all upstream source components brought into this repository. Both sets of
obligations apply to the combined workspace; this is not a grant to relicense Apache-2.0
upstream code under MIT alone.

## File-level scope

| Path | License | Provenance |
| --- | --- | --- |
| `crates/splat-core/src/gpu/` (except `context.rs`, `capabilities.rs`), `rendering/`, `objective/loss/`, `model/{splats,bounds,quaternion,initialize}.rs`, `dataset/camera.rs`, `optimization/adam.rs` | Apache-2.0 | Adapted from POSplats / Brush (`a6abbf42`, `5ee20534`) |
| Original POSplats-derived modules (`splat-core/src/gpu/{context,capabilities}.rs`, `optimization/{adam16,fused_adam,perturbation}.rs`, `storage/ply.rs`, `dataset/colmap_mem.rs`, `trainer.rs`) | MIT | Original POSplats / `po3dgs-web` code |
| `crates/splat-wasm/`, `packages/sdk/`, `apps/web-demo/`, documentation & scripts | MIT | Original `po3dgs-web` code |
| Planned Phase 2 SfM modules (when extracted from `POMap`) | Apache-2.0 | Adapted from `POMap` (Apache-2.0) |
| Third-party Rust & npm dependencies | Their own licenses | Recorded in `Cargo.lock` / `package-lock.json` |

## Redistribution requirements

When redistributing source or compiled WASM/JS bundles from this repository, retain:
- [LICENSE](../LICENSE) (MIT)
- [LICENSE-APACHE](../LICENSE-APACHE) (Apache-2.0)
- [NOTICE](../NOTICE) (upstream POSplats, Brush, gsplat, and Raph Levien attribution)
- [docs/ORIGINS.json](ORIGINS.json) (upstream file provenance record)

## Model weights policy

No neural model weights (`.onnx`, etc.) or AGPL-licensed assets are committed to this
repository. Future SfM / masking integrations download weights at runtime from explicitly
documented external URLs with SHA-256 verification and independent model-license notices.
