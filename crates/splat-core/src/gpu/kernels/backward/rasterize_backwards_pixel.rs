// SPDX-License-Identifier: Apache-2.0
//! Per-pixel backward rasterizer.
//!
//! One workgroup per tile; each thread replays `ppt` pixels front to back with
//! their remaining colour and transmittance in registers, so no thread waits on
//! another's pixel state: the per-splat kernel (`rasterize_backwards`) needs a
//! workgroup barrier for every pixel step of every 32-splat batch, which
//! dominated training time (about 8x the forward pass on an RTX 4060,
//! 2026-10-16). Here a barrier guards only each 256-splat shared batch.
//!
//! A splat's gradient is the sum of its pixels' terms: a thread adds its own
//! pixels, each plane (subgroup) sums its threads, and the sums are added
//! atomically. A plane only walks the splats that reach its block, as the forward
//! pass noted in the tile's list. The atomics weigh on the kernel, so several pixels
//! per thread (a plane then covers a larger block of the tile) cut them, and the
//! blocks of a tile first add up what they have in workgroup memory. On 32-wide
//! planes a halving reduce-scatter sums the components with 16 shuffles and leaves
//! each total on its own lane; other widths reduce each component, and the first
//! lane adds them all to the buffer itself.
//! The per-pixel terms are the per-splat kernel's, unchanged; only the summation
//! order differs.

use burn::cubecl;
use burn::cubecl::cube;
use burn::cubecl::prelude::*;

use super::rasterize_backwards::AtomicAddF32;
use crate::rendering::kernels::batch;
use crate::rendering::kernels::eval3d::kb4_ray;
use crate::rendering::kernels::helpers::{
    ALPHA_CUTOFF_MID, TILE_WIDTH, alpha_cutoff_weight, alpha_cutoff_weight_deriv,
};
use crate::rendering::kernels::types::{RasterizeUniforms, Vec3A};

/// Pixels across a block of 32 threads, in the pixels that a subsampled pass looks at.
const fn block_width(ppt: u32, sub_stride: u32) -> u32 {
    if sub_stride > 1 || ppt <= 2 { 8 } else { 16 }
}

/// The forward pass's blocks that lie in block `block` of 32 threads.
const fn cover(block: u32, ppt: u32, sub_stride: u32) -> u32 {
    let w = block_width(ppt, sub_stride);
    let h = 32 * ppt / w;
    let across = TILE_WIDTH / sub_stride / w;
    batch::blocks_in(block % across * w * sub_stride, block / across * h * sub_stride, w * sub_stride, h * sub_stride)
}

/// Splats per batch: as many as leave room, in a browser's 16 KiB of workgroup memory, for the
/// sums of each block, and no more than there are threads to look after them.
const fn batch_size(eval3d: bool, threads: u32) -> u32 {
    if eval3d || threads < 64 { 32 } else { 64 }
}

/// Numbers that a splat gets gradients for.
const fn parts(eval3d: bool) -> u32 {
    if eval3d { 14 } else { 10 }
}

/// Threads per tile for `ppt` pixels per thread and pixel subsample stride.
pub fn threads(ppt: u32, sub_stride: u32) -> u32 {
    let active_w = TILE_WIDTH / sub_stride;
    (active_w * active_w) / ppt
}

#[cube(launch, launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn rasterize_backwards_pixel_kernel<A: AtomicAddF32>(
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
    #[comptime] error_growth: bool,
    #[comptime] entropy_reg: bool,
    #[comptime] eval3d: bool,
    #[comptime] lens: [u32; 9],
    #[comptime] ppt: u32,
    #[comptime] sub_stride: u32,
    #[comptime] tagged: bool,
) {
    let quads = comptime![batch::quads(eval3d)];
    let stride = comptime![if eval3d { 19usize } else { 10usize }];
    let active_w = comptime![TILE_WIDTH / sub_stride];
    let active_pixels = comptime![active_w * active_w];
    let threads = comptime![active_pixels / ppt];
    let tile_id = CUBE_POS as u32;
    let tile_x = tile_id % u.tile_bw;
    let tile_y = tile_id / u.tile_bw;
    let mut sub_ox = 0u32;
    let mut sub_oy = 0u32;
    if comptime![sub_stride > 1u32] {
        let p_idx = (sub_phase + tile_x * 3u32 + tile_y * 7u32 + (tile_x ^ tile_y)) & 3u32;
        sub_ox = p_idx & 1u32;
        sub_oy = (p_idx >> 1u32) & 1u32;
    }
    let rank = UNIT_POS;
    // A run of 32 threads (a plane on 32-wide hardware) covers a compact block of
    // 32 * ppt pixels: 8x4, 8x8 or 16x8. Compact splats then meet few planes, and
    // each plane met costs its own atomics. Any bijection is correct.
    let block_w = comptime![block_width(ppt, sub_stride)];
    let block_h = comptime![32u32 * ppt / block_width(ppt, sub_stride)];
    let row_step = comptime![32u32 / block_width(ppt, sub_stride)];
    let blocks_x = comptime![active_w / block_width(ppt, sub_stride)];
    let blocks = comptime![threads / 32u32];
    let size = comptime![batch_size(eval3d, threads)];
    let words = comptime![batch_size(eval3d, threads) / 32u32];
    let count = comptime![parts(eval3d)];
    let block = rank / 32u32;
    let lane = rank % 32u32;
    let base_x = tile_x * TILE_WIDTH + ((block % blocks_x) * block_w + lane % block_w) * sub_stride + sub_ox;
    let base_y = tile_y * TILE_WIDTH + ((block / blocks_x) * block_h + lane / block_w) * sub_stride + sub_oy;

    // Per-pixel constants and replay state: the colour still to be explained
    // (final minus background pre-roll) and the transmittance so far.
    let mut px = Array::<f32>::new(comptime![ppt as usize]);
    let mut py = Array::<f32>::new(comptime![ppt as usize]);
    let mut ray_x = Array::<f32>::new(comptime![ppt as usize]);
    let mut ray_y = Array::<f32>::new(comptime![ppt as usize]);
    let mut ray_z = Array::<f32>::new(comptime![ppt as usize]);
    let mut v_x = Array::<f32>::new(comptime![ppt as usize]);
    let mut v_y = Array::<f32>::new(comptime![ppt as usize]);
    let mut v_z = Array::<f32>::new(comptime![ppt as usize]);
    let mut v_w = Array::<f32>::new(comptime![ppt as usize]);
    let mut fin_a = Array::<f32>::new(comptime![ppt as usize]);
    let mut err = Array::<f32>::new(comptime![ppt as usize]);
    let mut rem_x = Array::<f32>::new(comptime![ppt as usize]);
    let mut rem_y = Array::<f32>::new(comptime![ppt as usize]);
    let mut rem_z = Array::<f32>::new(comptime![ppt as usize]);
    let mut rem_h = Array::<f32>::new(comptime![if entropy_reg { ppt as usize } else { 1usize }]);
    let mut ent_w = Array::<f32>::new(comptime![if entropy_reg { ppt as usize } else { 1usize }]);
    let mut t_w = Array::<f32>::new(comptime![ppt as usize]);
    let mut live = Array::<u32>::new(comptime![ppt as usize]);
    let mut pending = 0u32;
    #[unroll]
    for k in 0..ppt {
        let kk = k as usize;
        let pix_x = base_x;
        let pix_y = base_y + k * row_step * sub_stride;
        let inside = pix_x < u.img_w && pix_y < u.img_h;
        px[kk] = pix_x as f32 + 0.5f32;
        py[kk] = pix_y as f32 + 0.5f32;
        ray_x[kk] = 0.0f32;
        ray_y[kk] = 0.0f32;
        ray_z[kk] = 1.0f32;
        if comptime![eval3d] {
            let r = kb4_ray(px[kk] + u.ray_x, py[kk] + u.ray_y, lens);
            ray_x[kk] = r.x();
            ray_y[kk] = r.y();
            ray_z[kk] = r.z();
        }
        v_x[kk] = 0.0f32;
        v_y[kk] = 0.0f32;
        v_z[kk] = 0.0f32;
        v_w[kk] = 0.0f32;
        fin_a[kk] = 0.0f32;
        err[kk] = 0.0f32;
        rem_x[kk] = 0.0f32;
        rem_y[kk] = 0.0f32;
        rem_z[kk] = 0.0f32;
        if comptime![entropy_reg] {
            rem_h[kk] = 0.0f32;
            ent_w[kk] = 0.0f32;
        }
        t_w[kk] = 0.0f32;
        live[kk] = 0u32;
        if inside {
            let pix_id = (pix_x + pix_y * u.img_w) as usize;
            let pix_base = pix_id * 4usize;
            v_x[kk] = v_output[pix_base];
            v_y[kk] = v_output[pix_base + 1];
            v_z[kk] = v_output[pix_base + 2];
            fin_a[kk] = output[pix_base + 3];
            let t_final = 1.0f32 - fin_a[kk];
            v_w[kk] = (v_output[pix_base + 3] - (u.bg_r * v_x[kk] + u.bg_g * v_y[kk] + u.bg_b * v_z[kk])) * t_final;
            rem_x[kk] = output[pix_base] - t_final * u.bg_r;
            rem_y[kk] = output[pix_base + 1] - t_final * u.bg_g;
            rem_z[kk] = output[pix_base + 2] - t_final * u.bg_b;
            t_w[kk] = 1.0f32;
            if comptime![error_growth] {
                // Ignored pixels hold -1.
                err[kk] = max(error_map[pix_id], 0.0f32);
            }
            if comptime![entropy_reg] {
                rem_h[kk] = ray_entropy[pix_id] - 1.0f32;
                ent_w[kk] = entropy_weights[pix_id];
            }
            live[kk] = 1u32;
            pending += 1u32;
        }
    }

    let mut splats = Shared::<[batch::Quad]>::new_slice(comptime![(size * quads) as usize]);
    let mut batch_gid = Shared::new_slice(comptime![size as usize]);
    // What each block gives each splat of the batch.
    let mut sums = Shared::<[f32]>::new_slice(comptime![(blocks * size * count) as usize]);
    let scattered = Shared::<[Atomic<u32>]>::new_slice(1usize);
    // The splats that each block walks, a bit each. Two sets: while one is in use the other is
    // cleared, which so needs no barrier of its own.
    let walks = Shared::<[Atomic<u32>]>::new_slice(comptime![(2 * blocks * words) as usize]);
    let num_done = Shared::<[Atomic<u32>]>::new_slice(1usize);
    let mut range = Shared::new_slice(2usize);
    if rank == 0u32 {
        range[0] = tile_offsets[(tile_id * 2u32) as usize];
        range[1] = tile_offsets[(tile_id * 2u32 + 1u32) as usize];
        Atomic::store(&num_done[0], 0u32);
        Atomic::store(&scattered[0], 0u32);
    }
    if rank < comptime![2 * blocks * words] {
        Atomic::store(&walks[rank as usize], 0u32);
    }
    let mut set = 0u32;
    // The lanes of a plane must walk the same splats, or their sums would mix. Where planes are
    // not made of one block's threads, they walk all.
    let own_walk = plane_min(block) == plane_max(block);
    let range_lo = workgroup_uniform_load(&range[0]);
    let range_hi = workgroup_uniform_load(&range[1]);
    sync_cube();
    let mut done = pending == 0u32;
    if done {
        Atomic::fetch_add(&num_done[0], 1u32);
    }
    // Every plane a block of 32 threads: then the blocks of the tile add up what they have for a
    // splat in workgroup memory first. Else each plane adds its own to the buffer.
    if !own_walk || PLANE_DIM != 32u32 {
        Atomic::store(&scattered[0], 1u32);
    }
    sync_cube();
    let gathers = workgroup_uniform_load_atomic(&scattered[0]) == 0u32;

    let first_part = comptime![if eval3d { 5u32 } else { 0u32 }];
    let mut batch_start = range_lo;
    while batch_start < range_hi {
        // Also the barrier between the previous batch's reads and this load.
        if workgroup_uniform_load_atomic(&num_done[0]) >= threads {
            break;
        }
        let remaining = min(size, range_hi - batch_start);
        #[unroll]
        for k in 0..comptime![size.div_ceil(threads)] {
            let slot = rank + k * threads;
            if slot < remaining {
                let entry = compact_gid_from_isect[(batch_start + slot) as usize];
                let gid = batch::entry_id(entry, tagged);
                let wanted = batch::entry_blocks(entry, tagged);
                batch_gid[slot as usize] = gid;
                batch::load(&mut splats, projected, slot, gid, eval3d);
                #[unroll]
                for b in 0..blocks {
                    if (wanted & comptime![cover(b, ppt, sub_stride)]) != 0u32 {
                        let word = (set * blocks + b) * words + slot / 32u32;
                        Atomic::fetch_or(&walks[word as usize], 1u32 << (slot % 32u32));
                    }
                }
            }
        }
        if rank < comptime![blocks * words] {
            Atomic::store(&walks[((1u32 - set) * comptime![blocks * words] + rank) as usize], 0u32);
        }
        sync_cube();

        let was_done = done;
        for w in 0u32..words {
            let mut bits = Atomic::load(&walks[((set * blocks + block) * words + w) as usize]);
            if !own_walk {
                let left = remaining - min(remaining, w * 32u32);
                bits = select(left >= 32u32, 0xffffffffu32, (1u32 << (left % 32u32)) - 1u32);
            }
            let walked = bits.count_ones();
            for _turn in 0u32..walked {
                let t = w * 32u32 + bits.trailing_zeros();
                bits &= bits - 1u32;
                let at = (t * quads) as usize;
                let first = splats[at];
                let second = splats[at + 1];
                let color = splats[at + comptime![batch::quads(eval3d) as usize - 1]];
                // The image-space centre and shape; with rays only `rs` is used.
                let xy_x = first.extract(0usize);
                let xy_y = first.extract(1usize);
                let c00 = first.extract(2usize);
                let c01 = first.extract(3usize);
                let c11 = second.extract(0usize);
                let color_a = if comptime![eval3d] { first.extract(3usize) } else { second.extract(1usize) };
                let color_r = color.extract(0usize);
                let color_g = color.extract(1usize);
                let color_b = color.extract(2usize);
                let clamped_r = max(color_r, 0.0f32);
                let clamped_g = max(color_g, 0.0f32);
                let clamped_b = max(color_b, 0.0f32);
                let rs = batch::ray_splat(first, second, splats[at + comptime![if eval3d { 2usize } else { 1usize }]]);

                let mut g_rgb_r = 0.0f32;
                let mut g_rgb_g = 0.0f32;
                let mut g_rgb_b = 0.0f32;
                let mut g_alpha = 0.0f32;
                let mut g_refine = 0.0f32;
                let mut g_xy_x = 0.0f32;
                let mut g_xy_y = 0.0f32;
                let mut g_c0 = 0.0f32;
                let mut g_c1 = 0.0f32;
                let mut g_c2 = 0.0f32;
                let mut g_rm_x = 0.0f32;
                let mut g_rm_y = 0.0f32;
                let mut g_rm_z = 0.0f32;
                let mut g_rp00 = 0.0f32;
                let mut g_rp01 = 0.0f32;
                let mut g_rp02 = 0.0f32;
                let mut g_rp11 = 0.0f32;
                let mut g_rp12 = 0.0f32;
                let mut g_rp22 = 0.0f32;
                let mut hit = 0u32;

                #[unroll]
                for k in 0..ppt {
                    let kk = k as usize;
                    if live[kk] == 1u32 {
                        let dx = xy_x - px[kk];
                        let dy = xy_y - py[kk];
                        let mut residual = Vec3A::new(0.0f32, 0.0f32, 0.0f32);
                        let sigma = if comptime![eval3d] {
                            residual = rs.residual(Vec3A::new(ray_x[kk], ray_y[kk], ray_z[kk]));
                            rs.sigma(residual)
                        } else {
                            0.5f32 * (c00 * dx * dx + c11 * dy * dy) + c01 * dx * dy
                        };
                        let gaussian = f32::exp(-sigma);
                        let alpha = min(0.999f32, color_a * gaussian);
                        let w_cut = if comptime![smooth_cutoff] {
                            alpha_cutoff_weight(alpha)
                        } else {
                            select(alpha >= ALPHA_CUTOFF_MID, 1.0f32, 0.0f32)
                        };
                        if sigma >= 0.0f32 && w_cut > 0.0f32 {
                            let alpha_eff = alpha * w_cut;
                            let tw = t_w[kk];
                            let next_t = tw * (1.0f32 - alpha_eff);
                            if next_t <= 1.0e-4f32 {
                                live[kk] = 0u32;
                                pending -= 1u32;
                            } else {
                                hit = 1u32;
                                let vis = alpha_eff * tw;
                                let vox = v_x[kk];
                                let voy = v_y[kk];
                                let voz = v_z[kk];
                                g_rgb_r += select(color_r >= 0.0f32, vis * vox, 0.0f32);
                                g_rgb_g += select(color_g >= 0.0f32, vis * voy, 0.0f32);
                                g_rgb_b += select(color_b >= 0.0f32, vis * voz, 0.0f32);
                                if comptime![error_growth] {
                                    g_refine += vis * err[kk];
                                }
                                let ra = 1.0f32 / (1.0f32 - alpha_eff);
                                let dot_rgb = ((tw * clamped_r - rem_x[kk]) * vox
                                    + (tw * clamped_g - rem_y[kk]) * voy
                                    + (tw * clamped_b - rem_z[kk]) * voz)
                                    * ra;
                                let mut v_alpha_eff = dot_rgb + v_w[kk] * ra;
                                if comptime![entropy_reg] {
                                    let ew = ent_w[kk];
                                    if ew != 0.0f32 {
                                        let mut d_wi = 0.0f32;
                                        if vis > 1.0e-7f32 {
                                            d_wi = -f32::ln(vis) - 1.0f32;
                                        }
                                        let new_rem_h = rem_h[kk] - vis * d_wi;
                                        rem_h[kk] = new_rem_h;
                                        v_alpha_eff += ew * (tw * d_wi - new_rem_h * ra);
                                    }
                                }
                                let dw_dalpha = if comptime![smooth_cutoff] {
                                    alpha_cutoff_weight_deriv(alpha)
                                } else {
                                    0.0f32 * alpha
                                };
                                let v_alpha = v_alpha_eff * (w_cut + alpha * dw_dalpha);
                                let v_sigma = -alpha * v_alpha;
                                let vxy_x = v_sigma * (c00 * dx + c01 * dy);
                                let vxy_y = v_sigma * (c01 * dx + c11 * dy);
                                if color_a * gaussian <= 0.999f32 {
                                    if comptime![eval3d] {
                                        let gm = rs.precision.mul_vec3(residual).scale(v_sigma);
                                        g_rm_x += gm.x();
                                        g_rm_y += gm.y();
                                        g_rm_z += gm.z();
                                        g_rp00 += 0.5f32 * v_sigma * residual.x() * residual.x();
                                        g_rp01 += v_sigma * residual.x() * residual.y();
                                        g_rp02 += v_sigma * residual.x() * residual.z();
                                        g_rp11 += 0.5f32 * v_sigma * residual.y() * residual.y();
                                        g_rp12 += v_sigma * residual.y() * residual.z();
                                        g_rp22 += 0.5f32 * v_sigma * residual.z() * residual.z();
                                    } else {
                                        g_c0 += 0.5f32 * v_sigma * dx * dx;
                                        g_c1 += v_sigma * dx * dy;
                                        g_c2 += 0.5f32 * v_sigma * dy * dy;
                                        g_xy_x += vxy_x;
                                        g_xy_y += vxy_y;
                                    }
                                    g_alpha += v_alpha * gaussian;
                                    if !comptime![error_growth] {
                                        let measure = if comptime![eval3d] {
                                            rs.precision.mul_vec3(residual).length() * f32::abs(v_sigma)
                                        } else {
                                            let sx = vxy_x * u.img_w as f32;
                                            let sy = vxy_y * u.img_h as f32;
                                            f32::sqrt(sx * sx + sy * sy)
                                        };
                                        g_refine += measure / max(fin_a[kk], 1.0e-5f32);
                                    }
                                }
                                rem_x[kk] -= vis * clamped_r;
                                rem_y[kk] -= vis * clamped_g;
                                rem_z[kk] -= vis * clamped_b;
                                t_w[kk] = next_t;
                            }
                        }
                    }
                }
                done = pending == 0u32;

                if gathers || plane_max(hit) > 0u32 {
                    let gscale = comptime![(sub_stride * sub_stride) as f32];
                    let base = batch_gid[t as usize] as usize * stride;
                    if PLANE_DIM == 32u32 {
                        // Halving reduce-scatter: 16 shuffles leave the plane total of
                        // component `c` on lane 2c, so distinct lanes add their own
                        // components at once instead of the first lane adding them all.
                        let mut v = Array::<f32>::new(16usize);
                        if comptime![eval3d] {
                            v[0] = g_rgb_r;
                            v[1] = g_rgb_g;
                            v[2] = g_rgb_b;
                            v[3] = g_alpha;
                            v[4] = g_refine;
                            v[5] = g_rm_x;
                            v[6] = g_rm_y;
                            v[7] = g_rm_z;
                            v[8] = g_rp00;
                            v[9] = g_rp01;
                            v[10] = g_rp02;
                            v[11] = g_rp11;
                            v[12] = g_rp12;
                            v[13] = g_rp22;
                            v[14] = 0.0f32;
                            v[15] = 0.0f32;
                        } else {
                            v[0] = g_xy_x;
                            v[1] = g_xy_y;
                            v[2] = g_c0;
                            v[3] = g_c1;
                            v[4] = g_c2;
                            v[5] = g_rgb_r;
                            v[6] = g_rgb_g;
                            v[7] = g_rgb_b;
                            v[8] = g_alpha;
                            v[9] = g_refine;
                            #[unroll]
                            for i in 10..16u32 {
                                v[i as usize] = 0.0f32;
                            }
                        }
                        let lane = UNIT_POS_PLANE;
                        halve(&mut v, 8u32, 16u32, lane);
                        halve(&mut v, 4u32, 8u32, lane);
                        halve(&mut v, 2u32, 4u32, lane);
                        halve(&mut v, 1u32, 2u32, lane);
                        let total = (v[0] + plane_shuffle_xor(v[0], 1u32)) * gscale;
                        // 2D: offsets 0..10 in order; eval3d: colour, alpha and refine at
                        // 5..10, the ray-space mean and precision at 10..19.
                        let c = lane >> 1u32;
                        if (lane & 1u32) == 0u32 && c < count {
                            if gathers {
                                sums[((block * size + t) * count + c) as usize] = total;
                            } else if total != 0.0f32 {
                                A::add(&v_splats[base + (first_part + c) as usize], total);
                            }
                        }
                    } else {
                        let s_r = plane_sum(g_rgb_r) * gscale;
                        let s_g = plane_sum(g_rgb_g) * gscale;
                        let s_b = plane_sum(g_rgb_b) * gscale;
                        let s_alpha = plane_sum(g_alpha) * gscale;
                        let s_refine = plane_sum(g_refine) * gscale;
                        if comptime![eval3d] {
                            let s_rm_x = plane_sum(g_rm_x) * gscale;
                            let s_rm_y = plane_sum(g_rm_y) * gscale;
                            let s_rm_z = plane_sum(g_rm_z) * gscale;
                            let s_rp00 = plane_sum(g_rp00) * gscale;
                            let s_rp01 = plane_sum(g_rp01) * gscale;
                            let s_rp02 = plane_sum(g_rp02) * gscale;
                            let s_rp11 = plane_sum(g_rp11) * gscale;
                            let s_rp12 = plane_sum(g_rp12) * gscale;
                            let s_rp22 = plane_sum(g_rp22) * gscale;
                            if UNIT_POS_PLANE == 0u32 {
                                A::add(&v_splats[base + 10], s_rm_x);
                                A::add(&v_splats[base + 11], s_rm_y);
                                A::add(&v_splats[base + 12], s_rm_z);
                                A::add(&v_splats[base + 13], s_rp00);
                                A::add(&v_splats[base + 14], s_rp01);
                                A::add(&v_splats[base + 15], s_rp02);
                                A::add(&v_splats[base + 16], s_rp11);
                                A::add(&v_splats[base + 17], s_rp12);
                                A::add(&v_splats[base + 18], s_rp22);
                            }
                        } else {
                            let s_xy_x = plane_sum(g_xy_x) * gscale;
                            let s_xy_y = plane_sum(g_xy_y) * gscale;
                            let s_c0 = plane_sum(g_c0) * gscale;
                            let s_c1 = plane_sum(g_c1) * gscale;
                            let s_c2 = plane_sum(g_c2) * gscale;
                            if UNIT_POS_PLANE == 0u32 {
                                A::add(&v_splats[base], s_xy_x);
                                A::add(&v_splats[base + 1], s_xy_y);
                                A::add(&v_splats[base + 2], s_c0);
                                A::add(&v_splats[base + 3], s_c1);
                                A::add(&v_splats[base + 4], s_c2);
                            }
                        }
                        if UNIT_POS_PLANE == 0u32 {
                            A::add(&v_splats[base + 5], s_r);
                            A::add(&v_splats[base + 6], s_g);
                            A::add(&v_splats[base + 7], s_b);
                            A::add(&v_splats[base + 8], s_alpha);
                            A::add(&v_splats[base + 9], s_refine);
                        }
                    }
                }
            }
        }
        if gathers {
            // Each thread looks after some numbers of one splat.
            sync_cube();
            let t = rank % size;
            if t < remaining {
                let mut met = 0u32;
                #[unroll]
                for b in 0..blocks {
                    let word = (set * blocks + b) * words + t / 32u32;
                    met |= ((Atomic::load(&walks[word as usize]) >> (t % 32u32)) & 1u32) << b;
                }
                let base = batch_gid[t as usize] as usize * stride;
                #[unroll]
                for k in 0..comptime![(count * size).div_ceil(threads)] {
                    let c = rank / size + k * comptime![(threads / size).max(1)];
                    if c < count {
                        let mut total = 0.0f32;
                        #[unroll]
                        for b in 0..blocks {
                            if (met & comptime![1u32 << b]) != 0u32 {
                                total += sums[((b * size + t) * count + c) as usize];
                            }
                        }
                        if total != 0.0f32 {
                            A::add(&v_splats[base + (first_part + c) as usize], total);
                        }
                    }
                }
            }
        }
        set = 1u32 - set;
        if !was_done && done {
            Atomic::fetch_add(&num_done[0], 1u32);
        }
        batch_start += size;
    }
}

/// One halving step at XOR distance `offset`: lanes with the `offset` bit clear keep
/// the low `half` values, the others the high ones, each adding its partner's copy.
#[cube]
fn halve(v: &mut Array<f32>, #[comptime] half: u32, #[comptime] offset: u32, lane: u32) {
    let upper = (lane & offset) != 0u32;
    #[unroll]
    for i in 0..half {
        let low = v[i as usize];
        let high = v[(i + half) as usize];
        let send = select(upper, low, high);
        let keep = select(upper, high, low);
        v[i as usize] = keep + plane_shuffle_xor(send, offset);
    }
}
