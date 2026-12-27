# SIFT in Blood

An experiment: one step of the app, written in [Blood](https://github.com/anomalyco/blood) instead of Rust, to see whether the language is of use here. It is off by default, and the normal build neither needs nor contains it.

Blood is an early pre-alpha language (0.0.23 here) that promises no compatibility between versions before 1.0. So this is a second way to run the app and not a replacement.

## What it covers

`sift/` finds the features of a photo and matches those of two photos: what `crates/pomap-core/src/sift.rs` does where a browser cannot run the LoMa networks, with the same algorithm. It becomes a WebAssembly module of its own, 72 kB (31 kB with gzip), that asks nothing of its host.

The rest of the app stays as it is:

- Training, the LoMa networks and the masks are GPU programs (WGSL). The language around them hardly changes their speed, and Blood has no counterpart of Burn and CubeCL.
- The mapper runs on several threads. Blood's WebAssembly has one.

## Results

**With the same algorithm, Blood is about as fast as Rust here.** The first version of this module was about five times as fast at finding features and nearly three times at matching as the Rust one of that time. That came from its algorithm, so the algorithm moved into `sift.rs`, and since then there is little between them.

Measured on 2026-12-27 on a cloud machine with 4 virtual cores (Xeon, 2.3 GHz). Both find the same features (at least 99.9 % of them at the same place with the same descriptor) and give identical matches for the same descriptors.

One thread, Node 22, a pair of 1280 × 960 pictures made of photos, 3000 features each:

| | features of a photo | matching a pair | memory |
| --- | --- | --- | --- |
| Rust before | 406 ms | 107 ms | 90 MiB |
| Rust now | 72 ms | 38 ms | 40 MiB |
| Blood | 71 ms | 40 ms | 40 MiB |

Placing the cameras of 16 photos (1600 × 1200, a rendered room whose cameras are known) in Chromium 159 with one thread, from the choice of the photos to the finished cameras:

| | features | matching | all | placed | error of the rotation between two cameras, median |
| --- | --- | --- | --- | --- | --- |
| Rust before | 7.1 s | 9.0 s | 22.1 s | 16 of 16 | 0.01° |
| Rust now | 2.5 s | 4.6 s | 12.0 s | 16 of 16 | 0.01° |
| Blood | 2.3 s | 4.0 s | 11.2 s | 16 of 16 | 0.01° |

The second table is from a script that is not in this repository, with one or two runs each. Not measured: other browsers, phones, and the training that follows, for which that machine has no GPU.

What the algorithm does differently: it blurs row by row instead of picture by picture, keeps three layers instead of all, works out gradients only around features, compares descriptors as 16-bit whole numbers first, and uses SIMD throughout.

## Build and use

Install the version of Blood that `sift/package.blood` names; it needs clang 16 or newer and `wasm-ld`:

```bash
curl -fsSLO https://github.com/anomalyco/blood/raw/HEAD/tools/install/install.sh
sh install.sh --version 0.0.23
```

Then, from the root of the repository:

```bash
npm run build:blood                     # writes apps/web-demo/public/blood/sift.wasm
NEXT_PUBLIC_SIFT=blood npm run build    # the app that uses it, in apps/web-demo/out
```

That app uses SIFT for every job, **also where LoMa would run**. SIFT finds fewer matches than LoMa, so photos with little overlap or little texture may lose cameras that the normal app places. In exchange the browser does not download the LoMa models.

With the SDK, pass `sfm: { bloodSiftUrl: "/blood/sift.wasm" }` without a `lomaModelUrl`, or with one to use Blood only where LoMa cannot run. When the module does not load, or stops in the middle, the mapper's SIFT does the work and `stats.warnings` says so.

## Check

```bash
(cd blood/sift && blood test && blood lint)
npm --workspace packages/sdk test       # includes the module once it is built

npm run build:wasm && npm run build:blood
node blood/bench/bench.mjs              # or with two photos of the same thing as .ppm files
```
