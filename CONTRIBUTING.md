# Contributing to `po3dgs-web`

Thank you for your interest in contributing to `po3dgs-web`!

## Licensing rules

This repository is dual-notice (`MIT AND Apache-2.0`); see [docs/LICENSING.md](docs/LICENSING.md)
and [NOTICE](NOTICE) for file-level scope:

- Contributions to **MIT** files (`crates/splat-wasm`, `crates/sfm-wasm`, `packages/sdk`,
  `apps/web-demo`, `crates/sfm-core/src/{features,colmap_export,lib}.rs`, etc.) are accepted
  under the **MIT License**.
- Contributions to **Apache-2.0** files (modules adapted from `POMap`, `POSplats`, and `Brush`)
  remain under the **Apache License 2.0**.
- **No neural model weights or AGPL assets** may be committed to Git. External ONNX models must
  be loaded at runtime from user-configured URLs with clear upstream license notices.

## Local verification before opening a PR

```bash
npm install
npm run build:wasm
npm run build:web
cargo test -p splat-core
```
