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
//! `visible` splats; (c) shrinking `tile_offsets[tile*2+1]` to "one past
//! the last splat any pixel actually consumed" so the backward kernel's
//! outer loop ends early. When `bwd_info=false` the kernel writes a
//! packed u8x4 to `out_img` and skips the backward bookkeeping.

use burn::cubecl;
use burn::cubecl::cube;
use burn::cubecl::prelude::*;
use burn::cubecl::std::FastDivmod;

use super::helpers::{
    ALPHA_CUTOFF_MID, TILE_SIZE, TILE_WIDTH,
    alpha_cutoff_weight, calc_sigma, map_1d_to_2d,
};
use super::types::{RasterizeUniforms, Sym2, Vec3A};
use super::batch;
use super::eval3d::kb4_ray;

#[cube(launch, launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn rasterize_kernel(
    compact_gid_from_isect: &Tensor<u32>,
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
    // plus one, 0 for none. The buffers hear of it once per tile and splat:
    // with a write per pixel this kernel took three times as long on an RTX
    // 4060. The bwd-only `peak` gets a comptime-tiny size when `bwd_info=false`.
    let mut local_batch = Shared::<[batch::Quad]>::new_slice(comptime![(TILE_SIZE * batch::quads(eval3d)) as usize]);
    let peak = Shared::<[Atomic<u32>]>::new_slice(comptime![if bwd_info { TILE_SIZE } else { 1u32 }] as usize);
    let num_done_atomic = Shared::<[Atomic<u32>]>::new_slice(1usize);
    let max_useful_isect = Shared::<[Atomic<u32>]>::new_slice(1usize);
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
        if local_idx == 0u32 {
            Atomic::store(&max_useful_isect[0], range_lo);
        }
        Atomic::store(&peak[local_idx as usize], 0u32);
    }

    let mut t_acc = 1.0f32;
    let mut pix_r = 0.0f32;
    let mut pix_g = 0.0f32;
    let mut pix_b = 0.0f32;
    let mut h_acc = 0.0f32;
    let mut done = !inside;
    let mut last_useful_isect = range_lo;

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
        if local_idx < remaining {
            compact_gid = compact_gid_from_isect[load_isect_id as usize];
        }
        if local_idx < remaining {
            batch::load(&mut local_batch, projected, local_idx, compact_gid, eval3d);
        }
        sync_cube();

        let was_done = done;
        // A counted loop: browsers guard every other kind against running forever, on each turn.
        for t in 0u32..remaining {
            if done {
                break;
            }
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
            if sigma >= 0.0f32 && w_cut > 0.0f32 {
                let alpha_eff = alpha * w_cut;
                let next_t = t_acc * (1.0f32 - alpha_eff);
                if next_t <= 1.0e-4f32 && comptime![!normalized] {
                    done = true;
                } else {
                    let vis = alpha_eff * t_acc;
                    if comptime![bwd_info] {
                        let w_q = (clamp(vis, 0.0f32, 1.0f32) * 65535.0f32 + 0.5f32) as u32 + 1u32;
                        if w_q > Atomic::load(&peak[t as usize]) {
                            Atomic::fetch_max(&peak[t as usize], w_q);
                        }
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
                    last_useful_isect = batch_start + t + 1u32;
                    if comptime![normalized] {
                        // Include the opaque foreground before terminating.
                        if next_t <= 1.0e-4f32 {
                            done = true;
                        }
                    }
                }
            }
        }
        if !was_done && done {
            Atomic::fetch_add(&num_done_atomic[0], 1u32);
        }
        if comptime![bwd_info] {
            // Every thread looks after the splat that it loaded.
            sync_cube();
            let w_q = Atomic::load(&peak[local_idx as usize]);
            if w_q > 0u32 {
                let gid = global_from_compact_gid[compact_gid as usize] as usize;
                visible[gid] = 1.0f32;
                Atomic::fetch_max(&peak_weight_q[gid], w_q - 1u32);
                Atomic::store(&peak[local_idx as usize], 0u32);
            }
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
        Atomic::fetch_max(&max_useful_isect[0], last_useful_isect);
        sync_cube();
        if local_idx == 0u32 {
            tile_offsets[(tile_id * 2u32 + 1u32) as usize] = Atomic::load(&max_useful_isect[0]);
        }
    }
}
