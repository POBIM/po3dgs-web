// SPDX-License-Identifier: Apache-2.0
// Modified by POSplats; see NOTICE.
//! Device-side count plumbing for the speculative-count render path: the
//! visible / intersection totals stay on the GPU and every downstream kernel
//! reads them from a small `counts` buffer instead of a host value.
//!
//! `counts` layout: `[visible, intersections, raw visible, raw intersections]`
//! where the first two are clamped to the buffers' capacities.

use burn::cubecl;
use burn::cubecl::cube;
use burn::cubecl::prelude::*;

pub const WG_SIZE: u32 = 256;

/// Clamp the atomic totals to the capacities the downstream buffers were
/// sized for, and keep the raw totals beside them for the host check.
#[cube(launch)]
pub fn clamp_counts_kernel(
    raw_visible: &Tensor<u32>,
    raw_intersections: &Tensor<u32>,
    counts: &mut Tensor<u32>,
    visible_n: &mut Tensor<u32>,
    intersections_n: &mut Tensor<u32>,
    cap_visible: u32,
    cap_intersections: u32,
) {
    if ABSOLUTE_POS == 0usize {
        let v = raw_visible[0usize];
        let i = raw_intersections[0usize];
        let cv = min(v, cap_visible);
        let ci = min(i, cap_intersections);
        counts[0usize] = cv;
        counts[1usize] = ci;
        // One-element copies for the radix sorts, which read their key count
        // from element 0.
        visible_n[0usize] = cv;
        intersections_n[0usize] = ci;
        counts[2usize] = v;
        counts[3usize] = i;
    }
}

/// Packed variant reading `[raw_visible, raw_intersections]` from one 2-element buffer.
#[cube(launch)]
pub fn clamp_counts_packed_kernel(
    raw_counts: &Tensor<u32>,
    counts: &mut Tensor<u32>,
    visible_n: &mut Tensor<u32>,
    intersections_n: &mut Tensor<u32>,
    cap_visible: u32,
    cap_intersections: u32,
) {
    if ABSOLUTE_POS == 0usize {
        let v = raw_counts[0usize];
        let i = raw_counts[1usize];
        let cv = min(v, cap_visible);
        let ci = min(i, cap_intersections);
        counts[0usize] = cv;
        counts[1usize] = ci;
        visible_n[0usize] = cv;
        intersections_n[0usize] = ci;
        counts[2usize] = v;
        counts[3usize] = i;
    }
}

/// Over the (capacity-sized) depth-sorted visible list: slot `i < visible`
/// gets its splat's intersection count; every slot past the real count is
/// reset to splat 0 with a zero count, so the prefix sum stays flat and later
/// kernels never chase an unwritten id.
#[cube(launch)]
pub fn finalize_visible_kernel(
    counts: &Tensor<u32>,
    global_from_compact_gid: &mut Tensor<u32>,
    intersect_counts: &Tensor<u32>,
    compact_counts: &mut Tensor<u32>,
    capacity: u32,
) {
    let i = ABSOLUTE_POS as u32;
    if i >= capacity {
        terminate!();
    }
    if i < counts[0usize] {
        let gid = global_from_compact_gid[i as usize];
        compact_counts[i as usize] = intersect_counts[gid as usize];
    } else {
        global_from_compact_gid[i as usize] = 0u32;
        compact_counts[i as usize] = 0u32;
    }
}
