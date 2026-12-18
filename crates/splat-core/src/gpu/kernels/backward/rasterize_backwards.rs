// SPDX-License-Identifier: Apache-2.0
// Modified by POSplats; see NOTICE.
//! Per-splat backward rasterizer.
//!
//! One workgroup per tile, each thread owns one splat from the current
//! batch. Pixel state lives in shared memory and is walked in
//! forward-replay order via diagonal scheduling: at iteration `i`, thread
//! `T` is responsible for `(splat=T, pixel=i-T)`. Each thread accumulates
//! the full gradient for its splat in registers and emits a single atomic
//! add per gradient component per batch.
//!
//! The `refine` slot carries the densification score: the screen-space
//! gradient norm by default, or, with `error_growth`, the blend weight
//! `alpha * T` times the growth error map summed over the splat's pixels.
//!
//! The atomic accumulation is parametrised by the [`AtomicAddF32`] trait:
//! `HfAtomicAdd` (native `Atomic<f32>::fetch_add`) when the device
//! supports it, `CasAtomicAdd` (`Atomic<u32>` + CAS over the bit pattern)
//! otherwise. The host picks the impl based on `AtomicUsage::Add`.

use burn::cubecl;
use burn::cubecl::cube;
use burn::cubecl::prelude::*;

use crate::rendering::kernels::helpers::{
    ALPHA_CUTOFF_BAND, ALPHA_CUTOFF_MID, TILE_WIDTH, alpha_cutoff_weight,
    alpha_cutoff_weight_deriv,
    read_projected_splat,
};
use crate::rendering::kernels::types::{RasterizeUniforms, Splat, Sym2, Vec3A};
use crate::rendering::kernels::eval3d::{RaySplat, read_ray_splat, kb4_ray};

// SPLAT_BATCH = 32 = one Apple-Silicon SIMD group, so the per-iter
// sync_cube collapses to a SIMD-lockstep no-op on hardware.
pub const SPLAT_BATCH: u32 = 32;

/// Skip pixels outside each splat's reachable box (see
/// `accumulate_grads_for_batch`). Only tests turn it off, to compare.
pub static EXTENT_SKIP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Per-splat gradient accumulator for the rasterize backward.
#[derive(CubeType, Copy, Clone)]
pub struct SplatGrad {
    pub xy_x: f32,
    pub xy_y: f32,
    pub conic_x: f32,
    pub conic_y: f32,
    pub conic_z: f32,
    pub rgb_r: f32,
    pub rgb_g: f32,
    pub rgb_b: f32,
    pub alpha: f32,
    pub refine: f32,
    pub rm_x: f32,
    pub rm_y: f32,
    pub rm_z: f32,
    pub rp00: f32,
    pub rp01: f32,
    pub rp02: f32,
    pub rp11: f32,
    pub rp12: f32,
    pub rp22: f32,

}

#[cube]
fn zero_grad() -> SplatGrad {
    SplatGrad {
        xy_x: 0.0f32,
        xy_y: 0.0f32,
        conic_x: 0.0f32,
        conic_y: 0.0f32,
        conic_z: 0.0f32,
        rgb_r: 0.0f32,
        rgb_g: 0.0f32,
        rgb_b: 0.0f32,
        alpha: 0.0f32,
        refine: 0.0f32,
        rm_x: 0.0f32,
        rm_y: 0.0f32,
        rm_z: 0.0f32,
        rp00: 0.0f32,
        rp01: 0.0f32,
        rp02: 0.0f32,
        rp11: 0.0f32,
        rp12: 0.0f32,
        rp22: 0.0f32,

    }
}

/// f32-atomic-add abstraction so a single kernel covers both the native
/// `Atomic<f32>::fetch_add` path and the `Atomic<u32>` CAS fallback.
#[cube]
pub trait AtomicAddF32: Send + Sync + 'static {
    type Storage: Numeric;
    fn add(target: &Atomic<Self::Storage>, val: f32);
}

#[derive(CubeType)]
pub struct HfAtomicAdd;

#[derive(CubeType)]
pub struct CasAtomicAdd;

#[cube]
impl AtomicAddF32 for HfAtomicAdd {
    type Storage = f32;
    fn add(target: &Atomic<f32>, val: f32) {
        Atomic::fetch_add(target, val);
    }
}

#[cube]
impl AtomicAddF32 for CasAtomicAdd {
    type Storage = u32;
    fn add(target: &Atomic<u32>, val: f32) {
        let mut old_value = Atomic::load(target);
        let mut done = false;
        while !done {
            let new_bits = u32::reinterpret(f32::reinterpret(old_value) + val);
            let actual = Atomic::compare_exchange_weak(target, old_value, new_bits);
            if actual == old_value {
                done = true;
            } else {
                old_value = actual;
            }
        }
    }
}

#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn rasterize_backwards_kernel<A: AtomicAddF32>(
    compact_gid_from_isect: &Tensor<u32>,
    tile_offsets: &Tensor<u32>,
    projected: &Tensor<f32>,
    output: &Tensor<f32>,
    v_output: &Tensor<f32>,
    error_map: &Tensor<f32>,
    ray_entropy: &Tensor<f32>,
    entropy_weights: &Tensor<f32>,
    v_splats: &mut Tensor<Atomic<A::Storage>>,
    u: RasterizeUniforms,
    sub_phase: u32,
    #[comptime] smooth_cutoff: bool,
    #[comptime] extent_skip: bool,
    #[comptime] error_growth: bool,
    #[comptime] entropy_reg: bool,
    #[comptime] eval3d: bool,
    #[comptime] lens: [u32; 9],
    #[comptime] sub_stride: u32,
) {
    let (tile_id, tile_origin_x, tile_origin_y) = tile_origin(u.tile_bw);
    let tile_x = tile_id % u.tile_bw;
    let tile_y = tile_id / u.tile_bw;
    let mut sub_ox = 0u32;
    let mut sub_oy = 0u32;
    if comptime![sub_stride > 1u32] {
        let p_idx = (sub_phase + tile_x * 3u32 + tile_y * 7u32 + (tile_x ^ tile_y)) & 3u32;
        sub_ox = p_idx & 1u32;
        sub_oy = (p_idx >> 1u32) & 1u32;
    }
    let active_w = comptime![TILE_WIDTH / sub_stride];
    let active_pixels = comptime![active_w * active_w];
    let mut rays = Shared::new_slice(comptime![if eval3d { active_pixels as usize * 3 } else { 1 }]);
    if comptime![eval3d] {
        for p in 0u32..(active_pixels / SPLAT_BATCH) {
            let rank = UNIT_POS + p * SPLAT_BATCH;
            let px = tile_origin_x + (rank % active_w) * sub_stride + sub_ox;
            let py = tile_origin_y + (rank / active_w) * sub_stride + sub_oy;
            let ray = kb4_ray(px as f32 + 0.5f32 + u.ray_x, py as f32 + 0.5f32 + u.ray_y, lens);
            let b = (rank * 3u32) as usize;
            rays[b] = ray.x(); rays[b+1] = ray.y(); rays[b+2] = ray.z();
        }
    }
    sync_cube();
    // Only `pix_state` (and `pix_rem_h` when `entropy_reg=true`) live in
    // shared memory — they get read-modify-written each iteration (alpha
    // decay / remaining entropy suffix) so threads need to see each other's
    // writes. The other per-pixel inputs (`v_output`, `entropy_weights`, the
    // alpha pre-roll) are read-only post-init and L1-cached, so we re-derive
    // them inline in the inner loop. Smaller shared footprint → more
    // workgroup occupancy on Apple.
    let mut pix_state = Shared::new_slice(comptime![(active_pixels * 4u32) as usize]);
    let mut pix_rem_h =
        Shared::new_slice(comptime![if entropy_reg { active_pixels as usize } else { 1usize }]);
    load_pixel_state(
        output,
        ray_entropy,
        u,
        tile_origin_x,
        tile_origin_y,
        sub_ox,
        sub_oy,
        &mut pix_state,
        &mut pix_rem_h,
        entropy_reg,
        sub_stride,
    );
    let (range_lo, range_hi) = load_range(tile_offsets, tile_id);
    let num_splats_in_tile = range_hi - range_lo;
    let rounds = (num_splats_in_tile + SPLAT_BATCH - 1u32) / SPLAT_BATCH;

    let mut batch_idx = 0u32;
    while batch_idx < rounds {
        let (compact_gid, splat, splat_active) = load_splat_for_batch(
            compact_gid_from_isect,
            projected,
            range_lo,
            num_splats_in_tile,
            batch_idx,
        );
        let ray_splat = if comptime![eval3d] { read_ray_splat(projected, compact_gid) } else { RaySplat::zero() };
        let grad = accumulate_grads_for_batch(
            splat,
            splat_active,
            tile_origin_x,
            tile_origin_y,
            sub_ox,
            sub_oy,
            num_splats_in_tile,
            batch_idx,
            &mut pix_state,
            &mut pix_rem_h,
            output,
            v_output,
            error_map,
            entropy_weights,
            u,
            smooth_cutoff,
            extent_skip,
            error_growth,
            entropy_reg,
            eval3d,
            sub_stride,
            ray_splat,
            &rays,
        );
        if splat_active {
            let gscale = comptime![(sub_stride * sub_stride) as f32];
            let base = compact_gid as usize * comptime![if eval3d {19usize} else {10usize}];
            A::add(&v_splats[base], grad.xy_x * gscale);
            A::add(&v_splats[base + 1], grad.xy_y * gscale);
            A::add(&v_splats[base + 2], grad.conic_x * gscale);
            A::add(&v_splats[base + 3], grad.conic_y * gscale);
            A::add(&v_splats[base + 4], grad.conic_z * gscale);
            A::add(&v_splats[base + 5], grad.rgb_r * gscale);
            A::add(&v_splats[base + 6], grad.rgb_g * gscale);
            A::add(&v_splats[base + 7], grad.rgb_b * gscale);
            A::add(&v_splats[base + 8], grad.alpha * gscale);
            A::add(&v_splats[base + 9], grad.refine * gscale);
            if comptime![eval3d] {
                A::add(&v_splats[base + 10], grad.rm_x * gscale);
                A::add(&v_splats[base + 11], grad.rm_y * gscale);
                A::add(&v_splats[base + 12], grad.rm_z * gscale);
                A::add(&v_splats[base + 13], grad.rp00 * gscale);
                A::add(&v_splats[base + 14], grad.rp01 * gscale);
                A::add(&v_splats[base + 15], grad.rp02 * gscale);
                A::add(&v_splats[base + 16], grad.rp11 * gscale);
                A::add(&v_splats[base + 17], grad.rp12 * gscale);
                A::add(&v_splats[base + 18], grad.rp22 * gscale);
            }
        }
        batch_idx += 1u32;
    }
}

/// WebGPU-portable backward rasterizer using 6 tensor bindings (+1 info = 7 storage buffers).
/// Omits unused `error_map`, `ray_entropy`, and `entropy_weights` buffers.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn rasterize_backwards_web_kernel<A: AtomicAddF32>(
    compact_gid_from_isect: &Tensor<u32>,
    tile_offsets: &Tensor<u32>,
    projected: &Tensor<f32>,
    output: &Tensor<f32>,
    v_output: &Tensor<f32>,
    v_splats: &mut Tensor<Atomic<A::Storage>>,
    u: RasterizeUniforms,
    sub_phase: u32,
    #[comptime] smooth_cutoff: bool,
    #[comptime] extent_skip: bool,
    #[comptime] eval3d: bool,
    #[comptime] lens: [u32; 9],
    #[comptime] sub_stride: u32,
) {
    let (tile_id, tile_origin_x, tile_origin_y) = tile_origin(u.tile_bw);
    let tile_x = tile_id % u.tile_bw;
    let tile_y = tile_id / u.tile_bw;
    let mut sub_ox = 0u32;
    let mut sub_oy = 0u32;
    if comptime![sub_stride > 1u32] {
        let p_idx = (sub_phase + tile_x * 3u32 + tile_y * 7u32 + (tile_x ^ tile_y)) & 3u32;
        sub_ox = p_idx & 1u32;
        sub_oy = (p_idx >> 1u32) & 1u32;
    }
    let active_w = comptime![TILE_WIDTH / sub_stride];
    let active_pixels = comptime![active_w * active_w];
    let mut rays =
        Shared::new_slice(comptime![if eval3d { active_pixels as usize * 3 } else { 1 }]);
    if comptime![eval3d] {
        for p in 0u32..(active_pixels / SPLAT_BATCH) {
            let rank = UNIT_POS + p * SPLAT_BATCH;
            let px = tile_origin_x + (rank % active_w) * sub_stride + sub_ox;
            let py = tile_origin_y + (rank / active_w) * sub_stride + sub_oy;
            let ray = kb4_ray(px as f32 + 0.5f32 + u.ray_x, py as f32 + 0.5f32 + u.ray_y, lens);
            let b = (rank * 3u32) as usize;
            rays[b] = ray.x();
            rays[b + 1] = ray.y();
            rays[b + 2] = ray.z();
        }
    }
    sync_cube();
    let mut pix_state = Shared::new_slice(comptime![(active_pixels * 4u32) as usize]);
    let mut pix_rem_h = Shared::new_slice(1usize);
    load_pixel_state(
        output,
        output,
        u,
        tile_origin_x,
        tile_origin_y,
        sub_ox,
        sub_oy,
        &mut pix_state,
        &mut pix_rem_h,
        false,
        sub_stride,
    );
    let (range_lo, range_hi) = load_range(tile_offsets, tile_id);
    let num_splats_in_tile = range_hi - range_lo;
    let rounds = (num_splats_in_tile + SPLAT_BATCH - 1u32) / SPLAT_BATCH;

    let mut batch_idx = 0u32;
    while batch_idx < rounds {
        let (compact_gid, splat, splat_active) = load_splat_for_batch(
            compact_gid_from_isect,
            projected,
            range_lo,
            num_splats_in_tile,
            batch_idx,
        );
        let ray_splat = if comptime![eval3d] {
            read_ray_splat(projected, compact_gid)
        } else {
            RaySplat::zero()
        };
        let grad = accumulate_grads_for_batch(
            splat,
            splat_active,
            tile_origin_x,
            tile_origin_y,
            sub_ox,
            sub_oy,
            num_splats_in_tile,
            batch_idx,
            &mut pix_state,
            &mut pix_rem_h,
            output,
            v_output,
            output,
            output,
            u,
            smooth_cutoff,
            extent_skip,
            false,
            false,
            eval3d,
            sub_stride,
            ray_splat,
            &rays,
        );
        if splat_active {
            let gscale = comptime![(sub_stride * sub_stride) as f32];
            let base = compact_gid as usize * comptime![if eval3d { 19usize } else { 10usize }];
            A::add(&v_splats[base], grad.xy_x * gscale);
            A::add(&v_splats[base + 1], grad.xy_y * gscale);
            A::add(&v_splats[base + 2], grad.conic_x * gscale);
            A::add(&v_splats[base + 3], grad.conic_y * gscale);
            A::add(&v_splats[base + 4], grad.conic_z * gscale);
            A::add(&v_splats[base + 5], grad.rgb_r * gscale);
            A::add(&v_splats[base + 6], grad.rgb_g * gscale);
            A::add(&v_splats[base + 7], grad.rgb_b * gscale);
            A::add(&v_splats[base + 8], grad.alpha * gscale);
            A::add(&v_splats[base + 9], grad.refine * gscale);
            if comptime![eval3d] {
                A::add(&v_splats[base + 10], grad.rm_x * gscale);
                A::add(&v_splats[base + 11], grad.rm_y * gscale);
                A::add(&v_splats[base + 12], grad.rm_z * gscale);
                A::add(&v_splats[base + 13], grad.rp00 * gscale);
                A::add(&v_splats[base + 14], grad.rp01 * gscale);
                A::add(&v_splats[base + 15], grad.rp02 * gscale);
                A::add(&v_splats[base + 16], grad.rp11 * gscale);
                A::add(&v_splats[base + 17], grad.rp12 * gscale);
                A::add(&v_splats[base + 18], grad.rp22 * gscale);
            }
        }
        batch_idx += 1u32;
    }
}

#[cube]
fn tile_origin(tile_bw: u32) -> (u32, u32, u32) {
    let tile_id = CUBE_POS as u32;
    let tile_origin_x = (tile_id % tile_bw) * TILE_WIDTH;
    let tile_origin_y = (tile_id / tile_bw) * TILE_WIDTH;
    (tile_id, tile_origin_x, tile_origin_y)
}

#[cube]
fn load_range(tile_offsets: &Tensor<u32>, tile_id: u32) -> (u32, u32) {
    let mut range_buf = Shared::new_slice(2usize);
    if UNIT_POS == 0u32 {
        range_buf[0] = tile_offsets[(tile_id * 2u32) as usize];
        range_buf[1] = tile_offsets[(tile_id * 2u32 + 1u32) as usize];
    }
    // Uniform-marked loads so loop bounds derived from these don't trip
    // WebGPU's "barrier in non-uniform control flow" check.
    (
        workgroup_uniform_load(&range_buf[0]),
        workgroup_uniform_load(&range_buf[1]),
    )
}

/// Seed `pix_state` with the post-rasterise RGB minus the bg pre-roll
/// (so subtracting visited splats walks back to zero) and `T=1`. Pixels
/// outside the image area get all-zero state — the inner loop's
/// `state_w > 1.0e-4` guard then skips them.
#[allow(clippy::too_many_arguments)]
#[cube]
fn load_pixel_state(
    output: &Tensor<f32>,
    ray_entropy: &Tensor<f32>,
    u: RasterizeUniforms,
    tile_origin_x: u32,
    tile_origin_y: u32,
    sub_ox: u32,
    sub_oy: u32,
    pix_state: &mut Shared<[f32]>,
    pix_rem_h: &mut Shared<[f32]>,
    #[comptime] entropy_reg: bool,
    #[comptime] sub_stride: u32,
) {
    let active_w = comptime![TILE_WIDTH / sub_stride];
    let active_pixels = comptime![active_w * active_w];
    let pixels_per_load = comptime![(active_pixels + SPLAT_BATCH - 1u32) / SPLAT_BATCH];
    let mut p = 0u32;
    while p < pixels_per_load {
        let pix_rank = UNIT_POS + p * SPLAT_BATCH;
        if pix_rank < active_pixels {
            let pix_x = tile_origin_x + (pix_rank % active_w) * sub_stride + sub_ox;
            let pix_y = tile_origin_y + (pix_rank / active_w) * sub_stride + sub_oy;
            let inside = pix_x < u.img_w && pix_y < u.img_h;
            let s = (pix_rank * 4u32) as usize;
            if inside {
                let pix_id = pix_x + pix_y * u.img_w;
                let base = (pix_id * 4u32) as usize;
                let final_r = output[base];
                let final_g = output[base + 1];
                let final_b = output[base + 2];
                let final_a = output[base + 3];
                let t_final = 1.0f32 - final_a;
                pix_state[s] = final_r - t_final * u.bg_r;
                pix_state[s + 1] = final_g - t_final * u.bg_g;
                pix_state[s + 2] = final_b - t_final * u.bg_b;
                pix_state[s + 3] = 1.0f32;
                if comptime![entropy_reg] {
                    pix_rem_h[pix_rank as usize] = ray_entropy[pix_id as usize] - 1.0f32;
                }
            } else {
                pix_state[s] = 0.0f32;
                pix_state[s + 1] = 0.0f32;
                pix_state[s + 2] = 0.0f32;
                pix_state[s + 3] = 0.0f32;
                if comptime![entropy_reg] {
                    pix_rem_h[pix_rank as usize] = 0.0f32;
                }
            }
        }
        p += 1u32;
    }
}

#[cube]
fn load_splat_for_batch(
    compact_gid_from_isect: &Tensor<u32>,
    projected: &Tensor<f32>,
    range_lo: u32,
    num_splats_in_tile: u32,
    batch_idx: u32,
) -> (u32, Splat, bool) {
    let splat_offset = batch_idx * SPLAT_BATCH + UNIT_POS;
    let mut compact_gid = 0u32;
    let mut splat = Splat::zero();
    let mut splat_active = false;
    if splat_offset < num_splats_in_tile {
        compact_gid = compact_gid_from_isect[(range_lo + splat_offset) as usize];
        splat = read_projected_splat(projected, compact_gid);
        splat_active = true;
    }
    (compact_gid, splat, splat_active)
}

#[allow(clippy::too_many_arguments)]
#[cube]
fn accumulate_grads_for_batch(
    splat: Splat,
    splat_active: bool,
    tile_origin_x: u32,
    tile_origin_y: u32,
    sub_ox: u32,
    sub_oy: u32,
    num_splats_in_tile: u32,
    batch_idx: u32,
    pix_state: &mut Shared<[f32]>,
    pix_rem_h: &mut Shared<[f32]>,
    output: &Tensor<f32>,
    v_output: &Tensor<f32>,
    error_map: &Tensor<f32>,
    entropy_weights: &Tensor<f32>,
    u: RasterizeUniforms,
    #[comptime] smooth_cutoff: bool,
    #[comptime] extent_skip: bool,
    #[comptime] error_growth: bool,
    #[comptime] entropy_reg: bool,
    #[comptime] eval3d: bool,
    #[comptime] sub_stride: u32,
    ray_splat: RaySplat,
    rays: &Shared<[f32]>,
) -> SplatGrad {
    let conic = Sym2 {
        c00: splat.conic_x,
        c01: splat.conic_y,
        c11: splat.conic_z,
    };
    let clamped_r = max(splat.color_r, 0.0f32);
    let clamped_g = max(splat.color_g, 0.0f32);
    let clamped_b = max(splat.color_b, 0.0f32);

    // Pixels where this splat's alpha can reach the cutoff lie inside the
    // axis-aligned extent of the ellipse sigma <= ln(color_a / alpha_min).
    // Testing that box first skips the shared-state reads and the exp for
    // the (mostly) uncovered pixels of the tile; any skipped pixel would have
    // had a zero cutoff weight, so the gradients are unchanged.
    let alpha_min = if comptime![smooth_cutoff] {
        ALPHA_CUTOFF_MID - 0.5f32 * ALPHA_CUTOFF_BAND
    } else {
        ALPHA_CUTOFF_MID
    };
    let det = conic.c00 * conic.c11 - conic.c01 * conic.c01;
    let power = f32::ln(max(splat.color_a, 1.0e-30f32) / alpha_min);
    let bounded = det > 0.0f32;
    let reach = max(power, 0.0f32) * 2.0f32 / select(bounded, det, 1.0f32);
    let mut extent_x = f32::sqrt(reach * max(conic.c11, 0.0f32)) * 1.001f32 + 0.01f32;
    let mut extent_y = f32::sqrt(reach * max(conic.c00, 0.0f32)) * 1.001f32 + 0.01f32;
    if power <= 0.0f32 {
        extent_x = -1.0f32;
        extent_y = -1.0f32;
    }
    if !bounded || !comptime![extent_skip] || comptime![eval3d] {
        extent_x = 3.0e38f32;
        extent_y = 3.0e38f32;
    }

    let active_w = comptime![TILE_WIDTH / sub_stride];
    let active_pixels = comptime![active_w * active_w];
    let num_splats_this_batch = min(SPLAT_BATCH, num_splats_in_tile - batch_idx * SPLAT_BATCH);
    let total_iters = num_splats_this_batch + active_pixels - 1u32;

    let mut grad = zero_grad();

    let mut i = 0u32;
    while i < total_iters {
        let mut active_iter = splat_active && i >= UNIT_POS && (i - UNIT_POS) < active_pixels;
        if active_iter {
            let pixel_rank = i - UNIT_POS;
            let px = tile_origin_x + (pixel_rank % active_w) * sub_stride + sub_ox;
            let py = tile_origin_y + (pixel_rank / active_w) * sub_stride + sub_oy;
            let near_x = f32::abs(splat.xy_x - (px as f32 + 0.5f32));
            let near_y = f32::abs(splat.xy_y - (py as f32 + 0.5f32));
            active_iter = near_x <= extent_x && near_y <= extent_y;
        }

        if active_iter {
            let pixel_rank = i - UNIT_POS;
            let s = (pixel_rank * 4u32) as usize;
            let state_x = pix_state[s];
            let state_y = pix_state[s + 1];
            let state_z = pix_state[s + 2];
            let state_w = pix_state[s + 3];

            if state_w > 1.0e-4f32 {
                let pix_x = tile_origin_x + (pixel_rank % active_w) * sub_stride + sub_ox;
                let pix_y = tile_origin_y + (pixel_rank / active_w) * sub_stride + sub_oy;
                let pixel_coord_x = pix_x as f32 + 0.5f32;
                let pixel_coord_y = pix_y as f32 + 0.5f32;
                let dx = splat.xy_x - pixel_coord_x;
                let dy = splat.xy_y - pixel_coord_y;
                let mut residual = Vec3A::new(0.0f32,0.0f32,0.0f32);
                let sigma = if comptime![eval3d] {
                    let b = (pixel_rank * 3u32) as usize;
                    residual = ray_splat.residual(Vec3A::new(rays[b],rays[b+1],rays[b+2]));
                    ray_splat.sigma(residual)
                } else { 0.5f32 * (conic.c00 * dx * dx + conic.c11 * dy * dy) + conic.c01 * dx * dy };
                let gaussian = f32::exp(-sigma);
                let alpha = min(0.999f32, splat.color_a * gaussian);

                let w_cut = if comptime![smooth_cutoff] {
                    alpha_cutoff_weight(alpha)
                } else {
                    select(alpha >= ALPHA_CUTOFF_MID, 1.0f32, 0.0f32)
                };
                if sigma >= 0.0f32 && w_cut > 0.0f32 {
                    let alpha_eff = alpha * w_cut;
                    let next_t = state_w * (1.0f32 - alpha_eff);
                    if next_t <= 1.0e-4f32 {
                        pix_state[s + 3] = 0.0f32;
                    } else {
                        let vis = alpha_eff * state_w;
                        // Re-derive v_out and inv_final_a from `v_output` /
                        // `output` directly. These reads hit the global
                        // tensor each iter rather than shared memory, but
                        // they're L1-cached and only touched on the
                        // not-fully-transparent path. Trades a few global
                        // loads for ~5 KiB of shared memory back, which
                        // recovers an Apple-GPU occupancy slot.
                        let pix_id = pix_x + pix_y * u.img_w;
                        let pix_base = (pix_id * 4u32) as usize;
                        let v_o_x = v_output[pix_base];
                        let v_o_y = v_output[pix_base + 1];
                        let v_o_z = v_output[pix_base + 2];
                        let v_a = v_output[pix_base + 3];
                        let final_a = output[pix_base + 3];
                        let t_final = 1.0f32 - final_a;
                        let v_o_w =
                            (v_a - (u.bg_r * v_o_x + u.bg_g * v_o_y + u.bg_b * v_o_z)) * t_final;
                        // Gate the rgb VJP on the original (pre-clamp) sign:
                        // negative raw values clamp to zero and contribute
                        // no gradient.
                        grad.rgb_r += select(splat.color_r >= 0.0f32, vis * v_o_x, 0.0f32);
                        grad.rgb_g += select(splat.color_g >= 0.0f32, vis * v_o_y, 0.0f32);
                        grad.rgb_b += select(splat.color_b >= 0.0f32, vis * v_o_z, 0.0f32);
                        if comptime![error_growth] {
                            // Blend weight times pixel error; ignored
                            // pixels hold -1.
                            grad.refine += vis * max(error_map[pix_id as usize], 0.0f32);
                        }

                        let ra = 1.0f32 / (1.0f32 - alpha_eff);
                        let dot_rgb = ((state_w * clamped_r - state_x) * v_o_x
                            + (state_w * clamped_g - state_y) * v_o_y
                            + (state_w * clamped_b - state_z) * v_o_z)
                            * ra;
                        let new_remain_x = state_x - vis * clamped_r;
                        let new_remain_y = state_y - vis * clamped_g;
                        let new_remain_z = state_z - vis * clamped_b;
                        // Chain through the cutoff. Hard step (production):
                        // w' = 0 and w == 1 in-branch, so the factor is 1.
                        let mut v_alpha_eff = dot_rgb + v_o_w * ra;
                        if comptime![entropy_reg] {
                            let ent_w = entropy_weights[pix_id as usize];
                            if ent_w != 0.0f32 {
                                let mut d_wi = 0.0f32;
                                if vis > 1.0e-7f32 {
                                    d_wi = -f32::ln(vis) - 1.0f32;
                                }
                                let new_rem_h = pix_rem_h[pixel_rank as usize] - vis * d_wi;
                                pix_rem_h[pixel_rank as usize] = new_rem_h;
                                v_alpha_eff += ent_w * (state_w * d_wi - new_rem_h * ra);
                            }
                        }
                        let dw_dalpha = if comptime![smooth_cutoff] {
                            alpha_cutoff_weight_deriv(alpha)
                        } else {
                            0.0f32 * alpha
                        };
                        let v_alpha = v_alpha_eff * (w_cut + alpha * dw_dalpha);
                        let v_sigma = -alpha * v_alpha;
                        let vxy_x = v_sigma * (conic.c00 * dx + conic.c01 * dy);
                        let vxy_y = v_sigma * (conic.c01 * dx + conic.c11 * dy);

                        // Suppress the alpha-saturated gradient term — at the
                        // cap the alpha derivative discontinuously flattens.
                        if splat.color_a * gaussian <= 0.999f32 {
                            if comptime![eval3d] {
                                let gm = ray_splat.precision.mul_vec3(residual).scale(v_sigma);
                                grad.rm_x += gm.x(); grad.rm_y += gm.y(); grad.rm_z += gm.z();
                                grad.rp00 += 0.5f32*v_sigma*residual.x()*residual.x();
                                grad.rp01 += v_sigma*residual.x()*residual.y();
                                grad.rp02 += v_sigma*residual.x()*residual.z();
                                grad.rp11 += 0.5f32*v_sigma*residual.y()*residual.y();
                                grad.rp12 += v_sigma*residual.y()*residual.z();
                                grad.rp22 += 0.5f32*v_sigma*residual.z()*residual.z();
                            } else {
                            grad.conic_x += 0.5f32 * v_sigma * dx * dx;
                            grad.conic_y += v_sigma * dx * dy;
                            grad.conic_z += 0.5f32 * v_sigma * dy * dy;
                            grad.xy_x += vxy_x;
                            grad.xy_y += vxy_y;
                            }
                            grad.alpha += v_alpha * gaussian;
                            if !comptime![error_growth] {
                                let img_size_x = u.img_w as f32;
                                let img_size_y = u.img_h as f32;
                                let len = f32::sqrt(
                                    vxy_x * img_size_x * vxy_x * img_size_x
                                        + vxy_y * img_size_y * vxy_y * img_size_y,
                                );
                                let measure = if comptime![eval3d] {ray_splat.precision.mul_vec3(residual).length() * f32::abs(v_sigma)} else {len};
                                grad.refine += measure / max(final_a, 1.0e-5f32);
                            }
                        }

                        pix_state[s] = new_remain_x;
                        pix_state[s + 1] = new_remain_y;
                        pix_state[s + 2] = new_remain_z;
                        pix_state[s + 3] = next_t;
                    }
                }
            }
        }

        sync_cube();
        i += 1u32;
    }
    grad
}
