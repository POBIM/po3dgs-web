// SPDX-License-Identifier: Apache-2.0
// Modified by POSplats / po3dgs-web (WGSL-uniform barriers, subgroup-free); see NOTICE.
use burn::cubecl;
use burn::cubecl::cube;
use burn::cubecl::frontend::CompilationArg;
use burn::cubecl::frontend::IndexMutExpand;
use burn::cubecl::prelude::*;

pub use crate::gpu::kernels::scan::{BLOCK_SIZE, ELEMENTS_PER_THREAD, WG};
use crate::gpu::kernels::scan::{block_scan, cube_exclusive_sum, cube_sum, lds_index};

pub const WG_USIZE: usize = WG as usize;
pub const BITS_PER_PASS: u32 = 4;
pub const BIN_COUNT: u32 = 1 << BITS_PER_PASS;
pub const BIN_COUNT_USIZE: usize = BIN_COUNT as usize;

#[cube]
#[allow(clippy::manual_div_ceil)]
fn div_ceil(a: u32, b: u32) -> u32 {
    if a == 0u32 {
        0u32
    } else {
        (a + b - 1u32) / b
    }
}

#[cube(launch, launch_unchecked)]
pub fn sort_count_kernel(
    num_keys_arr: &Tensor<u32>,
    src: &Tensor<u32>,
    counts: &mut Tensor<u32>,
    shift: u32,
) {
    let num_keys = num_keys_arr[0];
    let num_wgs = div_ceil(num_keys, BLOCK_SIZE);
    let group_id = CUBE_POS as u32;
    let active = group_id < num_wgs;

    let histogram = Shared::<[Atomic<u32>]>::new_slice(BIN_COUNT_USIZE);
    if UNIT_POS < BIN_COUNT {
        Atomic::store(&histogram[UNIT_POS as usize], 0u32);
    }
    sync_cube();

    if active {
        let wg_block_start = BLOCK_SIZE * group_id;
        let mut data_index = wg_block_start + UNIT_POS;

        for _ in 0u32..ELEMENTS_PER_THREAD {
            if data_index < num_keys {
                let local_key = (src[data_index as usize] >> shift) & 0xfu32;
                Atomic::fetch_add(&histogram[local_key as usize], 1u32);
            }
            data_index += WG;
        }
    }
    sync_cube();

    if active && UNIT_POS < BIN_COUNT {
        counts[(UNIT_POS * num_wgs + group_id) as usize] =
            Atomic::load(&histogram[UNIT_POS as usize]);
    }
}

#[cube(launch, launch_unchecked)]
pub fn sort_reduce_kernel(
    num_keys_arr: &Tensor<u32>,
    counts: &Tensor<u32>,
    reduced: &mut Tensor<u32>,
) {
    let num_keys = num_keys_arr[0];
    let num_wgs = div_ceil(num_keys, BLOCK_SIZE);
    let num_reduce_wgs = BIN_COUNT * div_ceil(num_wgs, BLOCK_SIZE);

    let group_id = CUBE_POS as u32;
    let active = group_id < num_reduce_wgs;

    let mut sum = 0u32;
    if active {
        let num_reduce_wg_per_bin = max(num_reduce_wgs / BIN_COUNT, 1u32);
        let bin_id = group_id / num_reduce_wg_per_bin;
        let bin_offset = bin_id * num_wgs;
        let base_index = (group_id % num_reduce_wg_per_bin) * BLOCK_SIZE;

        for i in 0u32..ELEMENTS_PER_THREAD {
            let data_index = base_index + i * WG + UNIT_POS;
            if data_index < num_wgs {
                sum += counts[(bin_offset + data_index) as usize];
            }
        }
    }

    let total = cube_sum(sum);
    if active && UNIT_POS == 0u32 {
        reduced[group_id as usize] = total;
    }
}

#[cube(launch, launch_unchecked)]
pub fn sort_scan_kernel(
    num_keys_arr: &Tensor<u32>,
    reduced: &mut Tensor<u32>,
    max_chunks: u32,
) {
    let num_keys = num_keys_arr[0];
    let num_wgs = div_ceil(num_keys, BLOCK_SIZE);
    let num_reduce_wgs = BIN_COUNT * div_ceil(num_wgs, BLOCK_SIZE);

    let mut lds = Shared::new_slice((WG * ELEMENTS_PER_THREAD) as usize);

    let mut carry = 0u32;
    for chunk_idx in 0u32..max_chunks {
        let chunk_start = chunk_idx * BLOCK_SIZE;
        for i in 0u32..ELEMENTS_PER_THREAD {
            let lin = i * WG + UNIT_POS;
            let data_index = chunk_start + lin;
            let mut v = 0u32;
            if data_index < num_reduce_wgs {
                v = reduced[data_index as usize];
            }
            lds[lds_index(lin) as usize] = v;
        }
        sync_cube();

        let chunk_total = block_scan(&mut lds, carry, false);
        sync_cube();

        for i in 0u32..ELEMENTS_PER_THREAD {
            let lin = i * WG + UNIT_POS;
            let data_index = chunk_start + lin;
            if data_index < num_reduce_wgs {
                reduced[data_index as usize] = lds[lds_index(lin) as usize];
            }
        }
        sync_cube();

        carry += chunk_total;
    }
}

#[cube(launch, launch_unchecked)]
pub fn sort_scan_add_kernel(
    num_keys_arr: &Tensor<u32>,
    reduced: &Tensor<u32>,
    counts: &mut Tensor<u32>,
) {
    let num_keys = num_keys_arr[0];
    let num_wgs = div_ceil(num_keys, BLOCK_SIZE);
    let num_reduce_wgs = BIN_COUNT * div_ceil(num_wgs, BLOCK_SIZE);

    let group_id = CUBE_POS as u32;
    let active = group_id < num_reduce_wgs;

    let num_reduce_wg_per_bin = max(num_reduce_wgs / BIN_COUNT, 1u32);
    let bin_id = group_id / num_reduce_wg_per_bin;
    let bin_offset = bin_id * num_wgs;
    let base_index = (group_id % num_reduce_wg_per_bin) * ELEMENTS_PER_THREAD * WG;

    let mut lds = Shared::new_slice((WG * ELEMENTS_PER_THREAD) as usize);

    for i in 0u32..ELEMENTS_PER_THREAD {
        let lin = i * WG + UNIT_POS;
        let data_index = base_index + lin;
        let mut v = 0u32;
        if active && data_index < num_wgs {
            v = counts[(bin_offset + data_index) as usize];
        }
        lds[lds_index(lin) as usize] = v;
    }
    sync_cube();

    let base_val = if active {
        reduced[group_id as usize]
    } else {
        0u32
    };
    block_scan(&mut lds, base_val, false);
    sync_cube();

    if active {
        for i in 0u32..ELEMENTS_PER_THREAD {
            let lin = i * WG + UNIT_POS;
            let data_index = base_index + lin;
            if data_index < num_wgs {
                counts[(bin_offset + data_index) as usize] = lds[lds_index(lin) as usize];
            }
        }
    }
}

#[cube(launch, launch_unchecked)]
pub fn sort_scatter_kernel(
    num_keys_arr: &Tensor<u32>,
    src: &Tensor<u32>,
    values: &Tensor<u32>,
    counts: &Tensor<u32>,
    out: &mut Tensor<u32>,
    out_values: &mut Tensor<u32>,
    shift: u32,
) {
    let num_keys = num_keys_arr[0];
    let num_wgs = div_ceil(num_keys, BLOCK_SIZE);

    let group_id = CUBE_POS as u32;
    let active = group_id < num_wgs;

    let mut lds_keys = Shared::new_slice(WG_USIZE);
    let mut lds_values = Shared::new_slice(WG_USIZE);
    let mut lds_scratch = Shared::new_slice(WG_USIZE);
    let mut bin_offset_cache = Shared::new_slice(WG_USIZE);
    let local_histogram = Shared::<[Atomic<u32>]>::new_slice(BIN_COUNT_USIZE);

    if UNIT_POS < BIN_COUNT {
        bin_offset_cache[UNIT_POS as usize] = if active {
            counts[(UNIT_POS * num_wgs + group_id) as usize]
        } else {
            0u32
        };
    }
    sync_cube();

    let wg_block_start = BLOCK_SIZE * group_id;
    let block_index = wg_block_start + UNIT_POS;
    let mut data_index = block_index;

    for _ in 0u32..ELEMENTS_PER_THREAD {
        if UNIT_POS < BIN_COUNT {
            Atomic::store(&local_histogram[UNIT_POS as usize], 0u32);
        }

        let mut local_key = 0xFFFFFFFFu32;
        let mut local_value = 0u32;

        if active && data_index < num_keys {
            local_key = src[data_index as usize];
            local_value = values[data_index as usize];
        }

        let mut bit_shift = 0u32;
        while bit_shift < BITS_PER_PASS {
            let key_index = (local_key >> shift) & 0xfu32;
            let bit_key = (key_index >> bit_shift) & 3u32;
            let packed_input = 1u32 << (bit_key * 8u32);

            let (exclusive_at_thread, total) = cube_exclusive_sum(packed_input);
            let bin_offsets = (total << 8u32) + (total << 16u32) + (total << 24u32);
            let local_sum = bin_offsets + exclusive_at_thread;
            let key_offset = (local_sum >> (bit_key * 8u32)) & 0xffu32;

            lds_keys[key_offset as usize] = local_key;
            lds_values[key_offset as usize] = local_value;
            sync_cube();
            local_key = lds_keys[UNIT_POS as usize];
            local_value = lds_values[UNIT_POS as usize];
            sync_cube();

            bit_shift += 2u32;
        }

        let key_index = (local_key >> shift) & 0xfu32;
        Atomic::fetch_add(&local_histogram[key_index as usize], 1u32);
        sync_cube();

        // 16-bin prefix sum on thread 0 (subgroup-free, 100% WGSL uniform).
        if UNIT_POS == 0u32 {
            let mut acc = 0u32;
            for b in 0u32..BIN_COUNT {
                acc += Atomic::load(&local_histogram[b as usize]);
                lds_scratch[b as usize] = acc;
            }
        }
        sync_cube();

        let global_offset = bin_offset_cache[key_index as usize];
        sync_cube();

        if active {
            let mut local_offset = UNIT_POS;
            if key_index > 0u32 {
                local_offset -= lds_scratch[(key_index - 1u32) as usize];
            }
            let total_offset = global_offset + local_offset;
            if total_offset < num_keys {
                out[total_offset as usize] = local_key;
                out_values[total_offset as usize] = local_value;
            }
        }
        if UNIT_POS < BIN_COUNT {
            bin_offset_cache[UNIT_POS as usize] +=
                Atomic::load(&local_histogram[UNIT_POS as usize]);
        }
        sync_cube();
        data_index += WG;
    }
}
