// SPDX-License-Identifier: Apache-2.0
// Modified by POSplats; see NOTICE.
//! Map per-splat tile counts to per-intersection (tile_id, compact_gid)
//! pairs.

use burn::cubecl;
use burn::cubecl::cube;
use burn::cubecl::prelude::*;

use super::helpers::{
    compute_bbox_extent, get_tile_bbox, read_main_splat, tile_is_active, tile_rect,
    will_primitive_contribute,
};

pub const WG_SIZE: u32 = 256;

#[cube(launch, launch_unchecked)]
pub fn map_gaussians_to_intersect_kernel(
    active_tiles: &Tensor<u32>,
    projected: &Tensor<f32>,
    splat_cum_hit_counts: &Tensor<u32>,
    tile_id_from_isect: &mut Tensor<u32>,
    compact_gid_from_isect: &mut Tensor<u32>,
    tile_bw: u32,
    tile_bh: u32,
    counts: &Tensor<u32>,
    isect_capacity: u32,
    #[comptime] tile_mask: bool,
    #[comptime] normalized: bool,
) {
    let compact_gid = ABSOLUTE_POS as u32;
    if compact_gid >= counts[0usize] {
        terminate!();
    }

    let (xy_x, xy_y, conic, opac) = read_main_splat(projected, compact_gid);

    let power_threshold = if comptime![normalized] { f32::cast_from(4.0f32) } else { f32::ln(opac * 255.0f32) };
    let (ex, ey) = compute_bbox_extent(conic, power_threshold);
    let bb = get_tile_bbox(xy_x, xy_y, ex, ey, tile_bw, tile_bh);

    // Inclusive prefix sum: use cum[compact_gid - 1] as base (or 0 for first).
    // Index with `max(compact_gid, 1) - 1` so the read is always in-bounds.
    let prev_idx = max(compact_gid, 1u32) - 1u32;
    let base_isect_id = select(
        compact_gid == 0u32,
        0u32,
        splat_cum_hit_counts[prev_idx as usize],
    );
    // Slot budget reserved for this splat in PF. PF ran the same
    // `will_primitive_contribute` walk, so the emission loop below should
    // count the same tiles — but the two dispatches go through separate
    // shader optimisation passes, so cap emission at `pf_count` and pad any
    // leftover budget (belt and suspenders).
    let pf_count = splat_cum_hit_counts[compact_gid as usize] - base_isect_id;

    // Tile id past the valid range — radix-sorts after every real tile
    // and lives outside `tile_offsets`, so the rasterize pass never
    // visits these padded slots.
    let sentinel_tile_id = tile_bw * tile_bh;

    let bb_w = bb.max_x - bb.min_x;
    let num_tiles_bbox = (bb.max_y - bb.min_y) * bb_w;
    let mut num_tiles_hit = 0u32;
    for tile_idx in 0u32..num_tiles_bbox {
        let tx = (tile_idx % bb_w) + bb.min_x;
        let ty = (tile_idx / bb_w) + bb.min_y;
        let rect = tile_rect(tx, ty);
        if tile_is_active(active_tiles, tx + ty * tile_bw, tile_mask)
            && will_primitive_contribute(rect, xy_x, xy_y, conic, power_threshold)
            && num_tiles_hit < pf_count
        {
            let tile_id = tx + ty * tile_bw;
            let isect_id = base_isect_id + num_tiles_hit;
            // Past the capacity only when the speculative buffers are too
            // small; the host then discards the render.
            if isect_id < isect_capacity {
                tile_id_from_isect[isect_id as usize] = tile_id;
                compact_gid_from_isect[isect_id as usize] = compact_gid;
            }
            num_tiles_hit += 1u32;
        }
    }

    // Pad the leftover budget with sentinel rows so no slot in
    // `[base_isect_id, base_isect_id + pf_count)` is left uninitialised.
    for pad_idx in num_tiles_hit..pf_count {
        let isect_id = base_isect_id + pad_idx;
        if isect_id < isect_capacity {
            tile_id_from_isect[isect_id as usize] = sentinel_tile_id;
            compact_gid_from_isect[isect_id as usize] = compact_gid;
        }
    }
}
