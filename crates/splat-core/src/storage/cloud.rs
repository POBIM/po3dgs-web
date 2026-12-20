// SPDX-License-Identifier: MIT
//! The splats as a viewer wants them, 32 bytes each, packed on the GPU so that only one small
//! buffer is read back: position (3 x f32), scale (3 x f32, not the logarithm), colour without
//! view dependence and opacity (4 x u8), rotation w, x, y, z (4 x u8, `(q + 1) * 127.5`).

use crate::gpu::kernels::render::{helpers::apply_scale_floor, sh::SH_C0};
use crate::gpu::{Vec3A, create_tensor, is_finite_f32, sigmoid};
use crate::rendering::{Splats, burn_glue::resolve_to_cube_float};
use anyhow::Result;
use burn::cubecl;
use burn::cubecl::{calculate_cube_count_elemwise, cube, prelude::*};
use burn::tensor::DType;
use burn_cubecl::kernel::into_contiguous;
use futures_lite::future::{block_on, poll_once};
use std::ops::Deref;

pub const BYTES_PER_SPLAT: usize = 32;

#[cube]
fn unorm8(x: f32) -> u32 {
    (clamp(x, 0.0f32, 1.0f32) * 255.0f32 + 0.5f32) as u32
}

#[cube(launch, launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn pack_splats(
    transforms: &Tensor<f32>,
    sh: &Tensor<f32>,
    raw_opacity: &Tensor<f32>,
    min_scale: &Tensor<f32>,
    out: &mut Tensor<u32>,
    splats: u32,
    sh_stride: u32,
    #[comptime] has_min_scale: bool,
) {
    let gid = ABSOLUTE_POS as u32;
    if gid >= splats {
        terminate!();
    }
    let t = (gid * 10u32) as usize;
    let c = (gid * sh_stride) as usize;
    let o = (gid * 8u32) as usize;

    let scale = Vec3A::new(f32::exp(transforms[t + 7]), f32::exp(transforms[t + 8]), f32::exp(transforms[t + 9]));
    // The scale and opacity that the trainer renders with.
    let floored = apply_scale_floor(scale, sigmoid(raw_opacity[gid as usize]), min_scale, gid, has_min_scale);
    let (w, x, y, z) = (transforms[t + 3], transforms[t + 4], transforms[t + 5], transforms[t + 6]);
    let norm_sq = w * w + x * x + y * y + z * z;
    let color_sum = sh[c] + sh[c + 1] + sh[c + 2];
    let finite = is_finite_f32(transforms[t] + transforms[t + 1] + transforms[t + 2])
        && floored.scale.is_finite()
        && is_finite_f32(norm_sq + color_sum + floored.opac)
        && norm_sq > 1e-20f32;
    // A broken splat becomes an invisible one at the origin.
    let keep = select(finite, 1.0f32, 0.0f32);
    for k in 0u32..3u32 {
        let k = k as usize;
        out[o + k] = select(finite, u32::reinterpret(transforms[t + k]), 0u32);
    }
    out[o + 3] = select(finite, u32::reinterpret(floored.scale.x()), 0u32);
    out[o + 4] = select(finite, u32::reinterpret(floored.scale.y()), 0u32);
    out[o + 5] = select(finite, u32::reinterpret(floored.scale.z()), 0u32);
    out[o + 6] = unorm8((0.5f32 + SH_C0 * sh[c]) * keep)
        | (unorm8((0.5f32 + SH_C0 * sh[c + 1]) * keep) << 8u32)
        | (unorm8((0.5f32 + SH_C0 * sh[c + 2]) * keep) << 16u32)
        | (unorm8(floored.opac * keep) << 24u32);
    let half = 0.5f32 / f32::sqrt(max(norm_sq, 1e-20f32));
    out[o + 7] = unorm8(w * half + 0.5f32)
        | (unorm8(x * half + 0.5f32) << 8u32)
        | (unorm8(y * half + 0.5f32) << 16u32)
        | (unorm8(z * half + 0.5f32) << 24u32);
}

/// Pack `splats` and start reading the bytes back. Both are queued on the GPU before this returns,
/// so training may go on while the future waits.
pub fn read(splats: &Splats) -> impl Future<Output = Result<impl Deref<Target = [u8]> + use<>>> + use<> {
    let count = splats.num_splats() as usize;
    let sh_stride = splats.sh_coeffs.dims()[1] * 3;
    let transforms = into_contiguous(resolve_to_cube_float(splats.transforms.val()));
    let sh = into_contiguous(resolve_to_cube_float(splats.sh_coeffs.val()));
    let opacity = into_contiguous(resolve_to_cube_float(splats.raw_opacities.val()));
    let (client, device) = (transforms.client.clone(), transforms.device.clone());
    let min_scale = splats.min_scale.clone().map(|t| into_contiguous(resolve_to_cube_float(t)));
    let has_min_scale = min_scale.is_some();
    let min_scale = min_scale.unwrap_or_else(|| create_tensor([1], &device, DType::F32));
    let out = create_tensor([count, BYTES_PER_SPLAT / 4], &device, DType::U32);
    let cube_dim = CubeDim::new_1d(256);
    crate::gpu::launch_kernel!(pack_splats, [],
        &client,
        calculate_cube_count_elemwise(&client, count, cube_dim),
        cube_dim,
        transforms.into_tensor_arg(),
        sh.into_tensor_arg(),
        opacity.into_tensor_arg(),
        min_scale.into_tensor_arg(),
        out.clone().into_tensor_arg(),
        count as u32,
        sh_stride as u32,
        has_min_scale,
    );
    // The buffer may be larger than the splats need, see `create_tensor`.
    let bytes = count * BYTES_PER_SPLAT;
    let slack = out.handle.size_in_used() - bytes as u64;
    let handle = out.handle.offset_end(slack);
    let mut bytes = Box::pin(async move {
        let mut buffers = client.read_async(vec![handle]).await.map_err(|e| anyhow::anyhow!("{e:?}"))?;
        Ok(buffers.remove(0))
    });
    // The first poll queues the copy; the bytes are collected later.
    let done = block_on(poll_once(&mut bytes));
    async move {
        match done {
            Some(done) => done,
            None => bytes.await,
        }
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use crate::model::splats::SplatRenderMode;
    use burn::tensor::{Device, Tensor, TensorData};
    use rand::{RngExt, SeedableRng};

    /// The same 32 bytes from plain Rust.
    fn expected(t: &[f32], dc: &[f32], raw_opacity: f32, floor: f32) -> [u8; BYTES_PER_SPLAT] {
        let scale = [7, 8, 9].map(|k| (t[k].exp().powi(2) + floor * floor).sqrt());
        let shrink: f32 = (0..3).map(|k| t[7 + k].exp() / scale[k]).product();
        let norm = t[3..7].iter().map(|v| v * v).sum::<f32>().sqrt();
        let byte = |v: f32| (v.clamp(0., 1.) * 255. + 0.5) as u8;
        let mut out = [0; BYTES_PER_SPLAT];
        for (k, v) in t[..3].iter().chain(&scale).enumerate() {
            out[k * 4..k * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        for k in 0..3 {
            out[24 + k] = byte(0.5 + SH_C0 * dc[k]);
        }
        out[27] = byte(sigmoid_f32(raw_opacity) * shrink);
        for k in 0..4 {
            out[28 + k] = byte((t[3 + k] / norm + 1.) / 2.);
        }
        out
    }

    fn sigmoid_f32(x: f32) -> f32 {
        1. / (1. + (-x).exp())
    }

    #[tokio::test]
    async fn packs_what_the_trainer_renders() {
        let device: Device = crate::gpu::test_helpers::test_device().await.into();
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        // More than one workgroup, and a buffer large enough to be rounded up.
        for (count, coeffs, floored) in [(1usize, 1usize, false), (1000, 16, true), (300_001, 4, true)] {
            let mut random = |n: usize, lo: f32, hi: f32| (0..n).map(|_| rng.random_range(lo..hi)).collect::<Vec<f32>>();
            let (xyz, rot, scale) = (random(count * 3, -50., 50.), random(count * 4, -2., 2.), random(count * 3, -9., 1.));
            let (sh, opacity) = (random(count * coeffs * 3, -2.5, 2.5), random(count, -6., 6.));
            let floor = random(count, 0., 0.05);
            let mut splats = Splats::from_raw(
                xyz.clone(), rot.clone(), scale.clone(), sh.clone(), opacity.clone(), SplatRenderMode::Default, &device,
            );
            if floored {
                splats.min_scale = Some(Tensor::from_data(TensorData::new(floor.clone(), [count]), &device));
            }
            let bytes = read(&splats).await.unwrap();
            assert_eq!(bytes.len(), count * BYTES_PER_SPLAT);
            for i in 0..count {
                let t: Vec<f32> = [&xyz[i * 3..i * 3 + 3], &rot[i * 4..i * 4 + 4], &scale[i * 3..i * 3 + 3]].concat();
                let want = expected(&t, &sh[i * coeffs * 3..], opacity[i], if floored { floor[i] } else { 0. });
                let got = &bytes[i * BYTES_PER_SPLAT..(i + 1) * BYTES_PER_SPLAT];
                assert_eq!(got[..12], want[..12], "position of splat {i}");
                for k in 3..6 {
                    let value = |b: &[u8]| f32::from_le_bytes(b[k * 4..k * 4 + 4].try_into().unwrap());
                    let (g, w) = (value(got), value(&want));
                    assert!((g - w).abs() <= 1e-4 * w, "scale of splat {i}: {g} instead of {w}");
                }
                for k in 24..32 {
                    assert!(got[k].abs_diff(want[k]) <= 1, "byte {k} of splat {i}: {} instead of {}", got[k], want[k]);
                }
            }
        }
    }

    #[tokio::test]
    async fn a_broken_splat_is_invisible() {
        let device: Device = crate::gpu::test_helpers::test_device().await.into();
        let splats = Splats::from_raw(
            vec![1., 2., 3., f32::NAN, 0., 0.],
            vec![1., 0., 0., 0., 1., 0., 0., 0.],
            vec![0.; 6],
            vec![0.; 6],
            vec![9., 9.],
            SplatRenderMode::Default,
            &device,
        );
        let bytes = read(&splats).await.unwrap();
        assert_eq!(bytes[27], 255);
        assert_eq!(bytes[32..59], [0; 27]);
        assert_eq!(bytes[59], 0);
    }
}
