// SPDX-License-Identifier: Apache-2.0
// Modified by POSplats; see NOTICE.
//! Tile-based gaussian rasterizer.
//!
//! One workgroup of `TILE_SIZE` threads per tile, each thread processes a
//! single pixel. Threads cooperate to load splats into a workgroup-shared
//! `local_batch` then iterate splats across all pixels.
//!
//! `bwd_info` enables: (a) writing `out_img` as 4 f32s (rgba) so the
//! backward kernel can recover the final color/alpha; (b) marking
//! `visible` splats; (c) closing up each tile's list of splats to those that
//! some pixel took colour from or ended at, in the same order, with its new
//! end in `tile_offsets[tile*2+1]` and in each entry the blocks that the splat
//! reaches ([`batch::ID_BITS`]): the backward kernel then walks no splat where
//! it has no gradient to give. When `bwd_info=false` the kernel writes a
//! packed u8x4 to `out_img` and skips the backward bookkeeping.

use burn::cubecl;
use burn::cubecl::cube;
use burn::cubecl::prelude::*;
use burn::cubecl::std::FastDivmod;

use super::helpers::{
    ALPHA_CUTOFF_MID, TILE_SIZE, TILE_WIDTH,
    alpha_cutoff_weight, calc_sigma, map_1d_to_2d, read_main_splat,
};
use super::types::{RasterizeUniforms, Sym2, Vec3A};
use super::batch;
use super::eval3d::kb4_ray;

/// Let each block of pixels skip the splats that do not reach it. Only tests turn it off, to compare.
pub static BLOCK_SKIP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

#[cube(launch, launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn rasterize_kernel(
    compact_gid_from_isect: &mut Tensor<u32>,
    tile_offsets: &mut Tensor<u32>,
    projected: &Tensor<f32>,
    out_img_packed: &mut Tensor<u32>,
    out_img_f32: &mut Tensor<f32>,
    global_from_compact_gid: &Tensor<u32>,
    visible: &mut Tensor<f32>,
    peak_weight_q: &mut Tensor<Atomic<u32>>,
    out_entropy: &mut Tensor<f32>,
    u: RasterizeUniforms,
    tile_bw_div: FastDivmod<u32>,
    #[comptime] bwd_info: bool,
    #[comptime] track_entropy: bool,
    #[comptime] smooth_cutoff: bool,
    #[comptime] normalized: bool,
    #[comptime] eval3d: bool,
    #[comptime] lens: [u32; 9],
    #[comptime] block_skip: bool,
    #[comptime] planes: bool,
    #[comptime] tagged: bool,
) {
    let quads = comptime![batch::quads(eval3d)];
    let global_id = ABSOLUTE_POS as u32;
    let (pix_x, pix_y) = map_1d_to_2d(global_id, tile_bw_div);
    let pix_id = pix_x + pix_y * u.img_w;
    let pixel_coord_x = pix_x as f32 + 0.5f32;
    let pixel_coord_y = pix_y as f32 + 0.5f32;
    let mut ray = Vec3A::new(0.0f32,0.0f32,1.0f32);
    if comptime![eval3d] { ray = kb4_ray(pixel_coord_x + u.ray_x, pixel_coord_y + u.ray_y, lens); }
    let tile_loc_x = pix_x / TILE_WIDTH;
    let tile_loc_y = pix_y / TILE_WIDTH;
    let tile_id = tile_loc_x + tile_loc_y * u.tile_bw;
    let inside = pix_x < u.img_w && pix_y < u.img_h;

    // Workgroup-shared splat batch + bookkeeping. `peak` is the largest weight
    // that any pixel of the tile gives each splat of the batch, in 1/65535 and
    // plus two; 1 where a pixel only ended at the splat, 0 for none. The buffers
    // hear of it once per tile and splat: with a write per pixel this kernel took
    // three times as long on an RTX 4060. `used` has a bit for each splat of the
    // batch that is not 0. The two get a comptime-tiny size when `bwd_info=false`.
    let mut local_batch = Shared::<[batch::Quad]>::new_slice(comptime![(TILE_SIZE * batch::quads(eval3d)) as usize]);
    let peak = Shared::<[Atomic<u32>]>::new_slice(comptime![if bwd_info { TILE_SIZE } else { 1u32 }] as usize);
    // The splats that each block walks, a bit each. Two sets: while one is in use the other
    // is cleared, which so needs no barrier of its own.
    let walks = Shared::<[Atomic<u32>]>::new_slice(comptime![2 * batch::BLOCKS * batch::WORDS] as usize);
    let used = Shared::<[Atomic<u32>]>::new_slice(comptime![if bwd_info { TILE_SIZE / 32 } else { 1u32 }] as usize);
    let num_done_atomic = Shared::<[Atomic<u32>]>::new_slice(1usize);
    let mut range = Shared::new_slice(2usize);

    let local_idx = UNIT_POS;
    if local_idx == 0u32 {
        range[0] = tile_offsets[(tile_id * 2u32) as usize];
        range[1] = tile_offsets[(tile_id * 2u32 + 1u32) as usize];
        Atomic::store(&num_done_atomic[0], 0u32);
    }

    // Uniform-marked loads so the loop bounds + early-exit don't trip
    // WebGPU's "workgroupBarrier in non-uniform control flow" check.
    let range_lo = workgroup_uniform_load(&range[0]);
    let range_hi = workgroup_uniform_load(&range[1]);

    if comptime![bwd_info] {
        Atomic::store(&peak[local_idx as usize], 0u32);
    }
    if local_idx < comptime![2 * batch::BLOCKS * batch::WORDS] {
        Atomic::store(&walks[local_idx as usize], 0u32);
    }
    let block = local_idx / 32u32;
    // Where a plane is one block, its lanes walk the same splats in step and agree on the peak
    // among themselves. A counter that every pixel reads took a quarter of the kernel on an M5 Pro.
    let mut in_step = 0u32;
    if comptime![bwd_info && planes] {
        in_step = select(plane_min(block) == plane_max(block), 1u32, 0u32);
    }
    let mut set = 0u32;

    let mut t_acc = 1.0f32;
    let mut pix_r = 0.0f32;
    let mut pix_g = 0.0f32;
    let mut pix_b = 0.0f32;
    let mut h_acc = 0.0f32;
    let mut done = !inside;
    let mut kept = range_lo;

    if done {
        Atomic::fetch_add(&num_done_atomic[0], 1u32);
    }
    sync_cube();

    let mut batch_start = range_lo;
    while batch_start < range_hi {
        // Doubles as the sync between previous iter's local_batch reads
        // and this iter's overwrites.
        if workgroup_uniform_load_atomic(&num_done_atomic[0]) >= TILE_SIZE {
            break;
        }
        let remaining = min(TILE_SIZE, range_hi - batch_start);
        let load_isect_id = batch_start + local_idx;
        let mut compact_gid = 0u32;
        let mut reached = 0u32;
        if local_idx < remaining {
            compact_gid = compact_gid_from_isect[load_isect_id as usize];
        }
        if local_idx < remaining {
            batch::load(&mut local_batch, projected, local_idx, compact_gid, eval3d);
            if comptime![block_skip] {
                let main = if comptime![eval3d] {
                    read_main_splat(projected, compact_gid)
                } else {
                    let first = local_batch[(local_idx * quads) as usize];
                    let second = local_batch[(local_idx * quads + 1u32) as usize];
                    let conic = Sym2 { c00: first.extract(2usize), c01: first.extract(3usize), c11: second.extract(0usize) };
                    (first.extract(0usize), first.extract(1usize), conic, second.extract(1usize))
                };
                reached = batch::reach(
                    main.0,
                    main.1,
                    main.2,
                    main.3,
                    (tile_loc_x * TILE_WIDTH) as f32,
                    (tile_loc_y * TILE_WIDTH) as f32,
                    smooth_cutoff,
                    normalized,
                    eval3d,
                );
            } else {
                reached = comptime![(1u32 << batch::BLOCKS) - 1];
            }
            #[unroll]
            for b in 0..batch::BLOCKS {
                if (reached & comptime![1u32 << b]) != 0u32 {
                    let word = (set * batch::BLOCKS + b) * batch::WORDS + local_idx / 32u32;
                    Atomic::fetch_or(&walks[word as usize], 1u32 << (local_idx % 32u32));
                }
            }
        }
        if local_idx < comptime![batch::BLOCKS * batch::WORDS] {
            Atomic::store(&walks[((1u32 - set) * comptime![batch::BLOCKS * batch::WORDS] + local_idx) as usize], 0u32);
        }
        if comptime![bwd_info] {
            if local_idx < comptime![TILE_SIZE / 32] {
                Atomic::store(&used[local_idx as usize], 0u32);
            }
        }
        sync_cube();

        let was_done = done;
        // The walk is written out twice, in step and not: asking on every turn costs a quarter.
        #[unroll]
        for kind in 0u32..comptime![if bwd_info && planes { 2u32 } else { 1u32 }] {
            let step = comptime![kind == 1u32];
            if in_step == kind {
                for w in 0u32..batch::WORDS {
                    if comptime![!step] {
                        if done {
                            break;
                        }
                    }
                    let mut bits = Atomic::load(&walks[((set * batch::BLOCKS + block) * batch::WORDS + w) as usize]);
                    let count = bits.count_ones();
                    // A counted loop: browsers guard every other kind against running forever, on each turn.
                    for _turn in 0u32..count {
                        if comptime![!step] {
                            if done {
                                break;
                            }
                        }
                        let mut w_q = 0u32;
                        let t = w * 32u32 + bits.trailing_zeros();
                        bits &= bits - 1u32;
                        // The spatial vectors first; the colour waits for the contributing branch so
                        // non-contributing splats don't pay for it.
                        let at = (t * quads) as usize;
                        let first = local_batch[at];
                        let second = local_batch[at + 1];
                        let color_a = if comptime![eval3d] { first.extract(3usize) } else { second.extract(1usize) };
                        let sigma = if comptime![eval3d] {
                            let rs = batch::ray_splat(first, second, local_batch[at + 2]);
                            rs.sigma(rs.residual(ray))
                        } else {
                            let conic = Sym2 { c00: first.extract(2usize), c01: first.extract(3usize), c11: second.extract(0usize) };
                            calc_sigma(pixel_coord_x, pixel_coord_y, conic, first.extract(0usize), first.extract(1usize))
                        };
                        let alpha = if comptime![normalized] {
                            // Display only: match SplatsRender's zero-valued Gaussian edge.
                            let edge = 0.018315639f32; // exp(-4)
                            max(0.0f32, (f32::exp(-sigma) - edge) / (1.0f32 - edge)) * clamp(color_a, 0.0f32, 1.0f32)
                        } else {
                            min(0.999f32, color_a * f32::exp(-sigma))
                        };

                        let w_cut = if comptime![normalized] {
                            select(alpha > 0.0f32, 1.0f32, 0.0f32)
                        } else if comptime![smooth_cutoff] {
                            alpha_cutoff_weight(alpha)
                        } else {
                            select(alpha >= ALPHA_CUTOFF_MID, 1.0f32, 0.0f32)
                        };
                        if !done && sigma >= 0.0f32 && w_cut > 0.0f32 {
                            let alpha_eff = alpha * w_cut;
                            let next_t = t_acc * (1.0f32 - alpha_eff);
                            if next_t <= 1.0e-4f32 && comptime![!normalized] {
                                done = true;
                                if comptime![bwd_info] {
                                    w_q = 1u32;
                                }
                            } else {
                                let vis = alpha_eff * t_acc;
                                if comptime![bwd_info] {
                                    w_q = (clamp(vis, 0.0f32, 1.0f32) * 65535.0f32 + 0.5f32) as u32 + 2u32;
                                    if comptime![track_entropy] {
                                        if vis > 1.0e-7f32 {
                                            h_acc -= vis * f32::ln(vis);
                                        }
                                    }
                                }
                                let color = local_batch[at + comptime![batch::quads(eval3d) as usize - 1]];
                                pix_r += max(color.extract(0usize), 0.0f32) * vis;
                                pix_g += max(color.extract(1usize), 0.0f32) * vis;
                                pix_b += max(color.extract(2usize), 0.0f32) * vis;
                                t_acc = next_t;
                                if comptime![normalized] {
                                    // Include the opaque foreground before terminating.
                                    if next_t <= 1.0e-4f32 {
                                        done = true;
                                    }
                                }
                            }
                        }
                        if comptime![bwd_info] {
                            if comptime![step] {
                                let top = plane_max(w_q);
                                if UNIT_POS_PLANE == 0u32 && top > 0u32 {
                                    Atomic::fetch_max(&peak[t as usize], top);
                                }
                            } else if w_q > 0u32 {
                                if w_q > Atomic::load(&peak[t as usize]) {
                                    Atomic::fetch_max(&peak[t as usize], w_q);
                                }
                            }
                        }
                    }
                }
            }
        }
        set = 1u32 - set;
        if !was_done && done {
            Atomic::fetch_add(&num_done_atomic[0], 1u32);
        }
        if comptime![bwd_info] {
            // Every thread looks after the splat that it loaded.
            sync_cube();
            let w_q = Atomic::load(&peak[local_idx as usize]);
            let word = local_idx / 32u32;
            let bit = 1u32 << (local_idx % 32u32);
            if w_q > 0u32 {
                Atomic::fetch_or(&used[word as usize], bit);
                Atomic::store(&peak[local_idx as usize], 0u32);
            }
            if w_q > 1u32 {
                let gid = global_from_compact_gid[compact_gid as usize] as usize;
                visible[gid] = 1.0f32;
                Atomic::fetch_max(&peak_weight_q[gid], w_q - 2u32);
            }
            sync_cube();
            // Behind the kept splats of lower threads. That is never past the thread's own
            // entry, and all threads have read theirs of this batch.
            let mut before = 0u32;
            let mut total = 0u32;
            #[unroll]
            for i in 0..comptime![TILE_SIZE / 32] {
                let bits = Atomic::load(&used[i as usize]);
                let count = bits.count_ones();
                total += count;
                before += select(i < word, count, select(i == word, (bits & (bit - 1u32)).count_ones(), 0u32));
            }
            if w_q > 0u32 {
                if comptime![tagged] {
                    compact_gid |= reached << batch::ID_BITS;
                }
                compact_gid_from_isect[(kept + before) as usize] = compact_gid;
            }
            kept += total;
        }
        batch_start += TILE_SIZE;
    }

    if inside {
        let final_r = pix_r + t_acc * u.bg_r;
        let final_g = pix_g + t_acc * u.bg_g;
        let final_b = pix_b + t_acc * u.bg_b;
        let final_a = 1.0f32 - t_acc;
        if comptime![bwd_info] {
            let base = (pix_id * 4u32) as usize;
            out_img_f32[base] = final_r;
            out_img_f32[base + 1] = final_g;
            out_img_f32[base + 2] = final_b;
            out_img_f32[base + 3] = final_a;
            if comptime![track_entropy] {
                if t_acc > 1.0e-7f32 {
                    h_acc -= t_acc * f32::ln(t_acc);
                }
                out_entropy[pix_id as usize] = h_acc;
            }
        } else {
            let r = clamp(final_r * 255.0f32, 0.0f32, 255.0f32) as u32;
            let g = clamp(final_g * 255.0f32, 0.0f32, 255.0f32) as u32;
            let b = clamp(final_b * 255.0f32, 0.0f32, 255.0f32) as u32;
            let a = clamp(final_a * 255.0f32, 0.0f32, 255.0f32) as u32;
            let packed = r | (g << 8u32) | (b << 16u32) | (a << 24u32);
            out_img_packed[pix_id as usize] = packed;
        }
    }

    if comptime![bwd_info] {
        if local_idx == 0u32 {
            tile_offsets[(tile_id * 2u32 + 1u32) as usize] = kept;
        }
    }
}
