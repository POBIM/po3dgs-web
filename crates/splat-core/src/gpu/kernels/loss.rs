// SPDX-License-Identifier: Apache-2.0
// Modified by POSplats; see NOTICE.
use burn::cubecl;
use burn::cubecl::cube;
use burn::cubecl::frontend::CompilationArg;
use burn::cubecl::frontend::IndexMutExpand;
use burn::cubecl::prelude::*;

// The loss kernels keep what belongs together side by side in workgroup memory: a graphics
// card takes as long to read one number there as two or four.
type Pair<F> = Vector<F, Const<2>>;
type Quad<F> = Vector<F, Const<4>>;

#[cube]
fn pair<F: Float>(a: F, b: F) -> Pair<F> {
    let mut v = Pair::<F>::empty();
    v.insert(0usize, a);
    v.insert(1usize, b);
    v
}

#[cube]
fn quad<F: Float>(a: F, b: F, c: F, d: F) -> Quad<F> {
    let mut v = Quad::<F>::empty();
    v.insert(0usize, a);
    v.insert(1usize, b);
    v.insert(2usize, c);
    v.insert(3usize, d);
    v
}

/// 11-tap Gaussian weights at sigma = 1.5, normalised to sum to 1.
/// Called from `comptime!` so it runs once per kernel build, baking each
/// weight as an f32 literal into the generated kernel.
fn gauss_taps() -> [f32; 11] {
    let sigma = 1.5_f32;
    let mut w = [0.0_f32; 11];
    let mut sum = 0.0;
    for (i, w) in w.iter_mut().enumerate() {
        let x = i as f32 - 5.0;
        *w = (-x * x / (2.0 * sigma * sigma)).exp();
        sum += *w;
    }
    for w in &mut w {
        *w /= sum;
    }
    w
}

pub const BLOCK_X: u32 = 16;
pub const BLOCK_Y: u32 = 16;
pub(crate) const HALO: u32 = 5;
const SHARED_X: u32 = BLOCK_X + 2 * HALO; // 26
const SHARED_Y: u32 = BLOCK_Y + 2 * HALO; // 26
// The 16x16 backward tile needs 29,088 bytes of workgroup storage: below Apple's 32 KiB and
// NVIDIA's 48 KiB. CubeCL now counts WGSL shared storage once (it used to double it), so
// native targets use 16x16; the browser keeps 8x8 for WebGPU's 16 KiB default limit.
pub const BLOCK_X_BWD: u32 = if cfg!(target_family = "wasm") { 8 } else { 16 };
pub const BLOCK_Y_BWD: u32 = BLOCK_X_BWD;
const SHARED_X_BWD: u32 = BLOCK_X_BWD + 2 * HALO;
const SHARED_Y_BWD: u32 = BLOCK_Y_BWD + 2 * HALO;
const EXT_X_BWD: u32 = BLOCK_X_BWD + 4 * HALO;
const EXT_Y_BWD: u32 = BLOCK_Y_BWD + 4 * HALO;
// Loop trip counts for cooperative loads/stores. Each phase needs at
// least `ceil(footprint / threads)` iterations.
const THREADS_BWD: u32 = BLOCK_X_BWD * BLOCK_Y_BWD;
const LOAD_ITERS_BWD: u32 = (EXT_Y_BWD * EXT_X_BWD).div_ceil(THREADS_BWD);
const HBLUR_ITERS_BWD: u32 = (EXT_Y_BWD * SHARED_X_BWD).div_ceil(THREADS_BWD);
const PARTIAL_ITERS_BWD: u32 = (SHARED_Y_BWD * SHARED_X_BWD).div_ceil(THREADS_BWD);
const INNER_H_PASSES_BWD: u32 = SHARED_Y_BWD.div_ceil(BLOCK_Y_BWD);

const C1: f32 = 0.01 * 0.01;
const C2: f32 = 0.03 * 0.03;
const INV_255: f32 = 1.0 / 255.0;

/// Read `pred[y, x, c]` (`[H, W, C]` layout, `cn` channels) returning
/// zero for out-of-bounds. The
/// `if/else` form generated a non-uniform branch that Naga's MSL
/// backend tracked into the post-load `workgroupBarrier()`; we use
/// `select` to keep control flow uniform. The read always executes —
/// for OOB threads `(y, x) = (0, 0)` (see `coords`), so the index
/// `c` is always in-bounds.
#[cube]
fn read_pred<F: Float>(pred: &Tensor<F>, c: u32, y: u32, x: u32, oob: bool, cn: u32, w: u32) -> F {
    let v = pred[((y * w + x) * cn + c) as usize];
    select(oob, F::cast_from(0.0_f32), v)
}

/// Turns the four numbers of each thread, at `buf[rank]`, into their sums over the 16x16
/// forward tile, at `buf[0]` for thread 0. In shared memory rather than with plane ops: WGSL
/// only allows subgroup builtins in one-dimensional workgroups, and this kernel's is 2D. First
/// each row, then the rows: every further step would be one more wait for the slowest thread.
#[cube]
fn tile_sums<F: Float>(buf: &mut Shared<[Quad<F>]>) {
    sync_cube();
    if UNIT_POS_X == 0u32 {
        let row = UNIT_POS_Y * BLOCK_X;
        let mut sum = buf[row as usize];
        #[unroll]
        for i in 1..BLOCK_X {
            sum += buf[(row + i) as usize];
        }
        buf[row as usize] = sum;
    }
    sync_cube();
    if UNIT_POS == 0u32 {
        let mut sum = buf[0];
        #[unroll]
        for i in 1..BLOCK_Y {
            sum += buf[(i * BLOCK_X) as usize];
        }
        buf[0] = sum;
    }
}

/// Number of forward tiles across the image; partial sums are laid out
/// `[4, tiles_y * tiles_x]` in forward-tile order.
#[cube]
#[allow(clippy::manual_div_ceil)]
fn tiles_x(w: u32) -> u32 {
    (w + BLOCK_X - 1u32) / BLOCK_X
}

#[cube]
#[allow(clippy::manual_div_ceil)]
fn num_tiles(h: u32, w: u32) -> u32 {
    tiles_x(w) * ((h + BLOCK_Y - 1u32) / BLOCK_Y)
}

/// Upstream gradient for channel `c` at pixel `(y, x)`: the gradient of
/// the loss w.r.t. that pixel's forward-tile partial sum, times the
/// channel weight the forward folded into that sum.
#[cube]
#[allow(clippy::too_many_arguments)]
fn chain_at<F: Float>(
    dl_dpartials: &Tensor<F>,
    c: u32,
    y: u32,
    x: u32,
    h: u32,
    w: u32,
    weight: F,
) -> F {
    let tile = (y / BLOCK_Y) * tiles_x(w) + x / BLOCK_X;
    dl_dpartials[(c * num_tiles(h, w) + tile) as usize] * weight
}

/// Read one `[r8 g8 b8 a8]`-packed pixel from `gt_packed`. Returns the
/// requested colour byte and the alpha byte, both in `[0, 1]`. The alpha
/// is always returned so it's available for compositing or masking when
/// those flags are on. As with `read_pred`, the body runs unconditionally
/// and `oob` is folded in via `select` so we don't emit a non-uniform
/// branch before a workgroup barrier.
#[cube]
fn read_gt<F: Float>(gt_packed: &Tensor<u32>, c: u32, y: u32, x: u32, oob: bool, w: u32) -> (F, F) {
    let val = gt_packed[(y * w + x) as usize];
    let byte_c = f32::cast_from((val >> (c * 8u32)) & 0xffu32);
    let byte_a = f32::cast_from((val >> 24u32) & 0xffu32);
    let zero = F::cast_from(0.0_f32);
    let gt_c = F::cast_from(byte_c * INV_255);
    let gt_a = F::cast_from(byte_a * INV_255);
    (select(oob, zero, gt_c), select(oob, zero, gt_a))
}

/// Map a tile-local position offset by `halo` to global image coords. Outside the image on any
/// side they are `(0, 0)`: a read there must stay within its buffer, since what lies behind the
/// end may be NaN, which a weight of 0 does not remove.
#[cube]
fn coords(
    tile_y0: u32,
    tile_x0: u32,
    local_y: u32,
    local_x: u32,
    #[comptime] halo: u32,
    h: u32,
    w: u32,
) -> (u32, u32, bool) {
    let total_y = tile_y0 + local_y;
    let total_x = tile_x0 + local_x;
    let oob = total_y < halo || total_x < halo || total_y >= h + halo || total_x >= w + halo;
    let zero = u32::cast_from(0u32);
    (select(oob, zero, total_y - halo), select(oob, zero, total_x - halo), oob)
}

#[cube]
fn gw<F: Float>(#[comptime] i: u32) -> F {
    F::new(comptime![gauss_taps()[i as usize]])
}

/// Whether the neighbours `a` and `b` (packed pixels) form a pair of the detail term:
/// always without a mask, else only between two pixels kept with their whole window.
#[cube]
fn detail_pair(a: u32, b: u32, #[comptime] mask: bool) -> bool {
    if mask {
        (a >> 24u32) == 255u32 && (b >> 24u32) == 255u32
    } else {
        true.runtime()
    }
}

/// Colour error of channel `c` at pixel index `p`, whose packed target is `val`.
#[cube]
fn detail_error<F: Float>(pred: &Tensor<F>, val: u32, c: u32, p: u32, cn: u32) -> F {
    let byte = f32::cast_from((val >> (c * 8u32)) & 0xffu32);
    pred[(p * cn + c) as usize] - F::cast_from(byte * INV_255)
}

/// The detail term of one pixel: how far its colour error differs from that of its right
/// and lower neighbours, summed over RGB. Each pair belongs to its upper left pixel.
#[cube]
#[allow(clippy::too_many_arguments)]
fn detail_loss_at<F: Float>(
    pred: &Tensor<F>,
    gt_packed: &Tensor<u32>,
    y: u32,
    x: u32,
    h: u32,
    w: u32,
    cn: u32,
    #[comptime] mask: bool,
) -> F {
    let p = y * w + x;
    let own = gt_packed[p as usize];
    let mut sum = F::cast_from(0.0_f32);
    if x + 1u32 < w {
        let q = p + 1u32;
        let other = gt_packed[q as usize];
        if detail_pair(own, other, mask) {
            #[unroll]
            for c in 0u32..3u32 {
                sum += F::abs(detail_error::<F>(pred, other, c, q, cn) - detail_error::<F>(pred, own, c, p, cn));
            }
        }
    }
    if y + 1u32 < h {
        let q = p + w;
        let other = gt_packed[q as usize];
        if detail_pair(own, other, mask) {
            #[unroll]
            for c in 0u32..3u32 {
                sum += F::abs(detail_error::<F>(pred, other, c, q, cn) - detail_error::<F>(pred, own, c, p, cn));
            }
        }
    }
    sum
}

/// Gradient of the detail term w.r.t. channel `c` of pixel `(y, x)`: the sign of each of its
/// four pairs times the upstream gradient of the tile that counted the pair.
#[cube]
#[allow(clippy::too_many_arguments)]
fn detail_gradient_at<F: Float>(
    pred: &Tensor<F>,
    gt_packed: &Tensor<u32>,
    dl_dpartials: &Tensor<F>,
    c: u32,
    y: u32,
    x: u32,
    h: u32,
    w: u32,
    cn: u32,
    weight: F,
    #[comptime] row: u32,
    #[comptime] mask: bool,
) -> F {
    let p = y * w + x;
    let own = gt_packed[p as usize];
    let e = detail_error::<F>(pred, own, c, p, cn);
    let chain = chain_at::<F>(dl_dpartials, row, y, x, h, w, weight);
    let mut g = F::cast_from(0.0_f32);
    if x + 1u32 < w {
        let other = gt_packed[(p + 1u32) as usize];
        if detail_pair(own, other, mask) {
            g += sign::<F>(e - detail_error::<F>(pred, other, c, p + 1u32, cn)) * chain;
        }
    }
    if y + 1u32 < h {
        let other = gt_packed[(p + w) as usize];
        if detail_pair(own, other, mask) {
            g += sign::<F>(e - detail_error::<F>(pred, other, c, p + w, cn)) * chain;
        }
    }
    if x > 0u32 {
        let other = gt_packed[(p - 1u32) as usize];
        if detail_pair(own, other, mask) {
            g += sign::<F>(e - detail_error::<F>(pred, other, c, p - 1u32, cn))
                * chain_at::<F>(dl_dpartials, row, y, x - 1u32, h, w, weight);
        }
    }
    if y > 0u32 {
        let other = gt_packed[(p - w) as usize];
        if detail_pair(own, other, mask) {
            g += sign::<F>(e - detail_error::<F>(pred, other, c, p - w, cn))
                * chain_at::<F>(dl_dpartials, row, y - 1u32, x, h, w, weight);
        }
    }
    g
}

/// -1, 0 or 1.
#[cube]
fn sign<F: Float>(v: F) -> F {
    let zero = F::cast_from(0.0_f32);
    let below: F = select(v < zero, F::cast_from(-1.0_f32), zero);
    select(v > zero, F::cast_from(1.0_f32), below)
}

/// Forward: produce the L1 + SSIM loss map. One cube per 16x16 tile walks the
/// three colours in turn. Further depths of the same launch produce the alpha
/// match (`|pred.a - gt.a|`, into the alpha channel of the loss map) and the
/// detail term.
///
/// Comptime flags:
/// - `growth`: also write the growth error map ([`growth_error_map_kernel`]),
///   which needs the same blurred statistics.
/// - `composite`: apply `gt + (1 - gt.a) * bg` to the gt sample. Set when
///   the source has real alpha and `bg != 0`; opaque/synthesised alpha or
///   zero bg make the math a no-op so callers gate it off to skip the work.
/// - `mask`: multiply the loss-map output by `gt.a` per pixel.
#[allow(clippy::assign_op_pattern, clippy::fn_params_excessive_bools)]
#[cube(launch, launch_unchecked)]
pub fn image_loss_forward_kernel<F: Float>(
    pred: &Tensor<F>,
    gt_packed: &Tensor<u32>,
    loss_map: &mut Tensor<F>,
    partials: &mut Tensor<F>,
    error_map: &mut Tensor<F>,
    h: u32,
    w: u32,
    cn: u32,
    l1_weight: f32,
    ssim_weight: f32,
    rgb_weight: f32,
    alpha_weight: f32,
    bg_r: f32,
    bg_g: f32,
    bg_b: f32,
    #[comptime] composite: bool,
    #[comptime] mask: bool,
    #[comptime] window_mask: bool,
    #[comptime] reduce: bool,
    #[comptime] write_stash: bool,
    stash_offset: u32,
    detail_weight: f32,
    #[comptime] detail_row: u32,
    edge_weight: f32,
    #[comptime] growth: bool,
) {
    // Depth 0 walks the three colours; every further depth is one more row of partial sums.
    let extra_row = CUBE_POS_Z + 2u32;
    let tile_y0 = CUBE_POS_Y * BLOCK_Y;
    let tile_x0 = CUBE_POS_X * BLOCK_X;
    let pix_y = tile_y0 + UNIT_POS_Y;
    let pix_x = tile_x0 + UNIT_POS_X;
    let in_bounds = pix_x < w && pix_y < h;
    let tile_id = CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X;

    let thread_rank = UNIT_POS_Y * BLOCK_X + UNIT_POS_X;

    // The blurred rows of a colour: x, x^2, y and y^2 here, xy in a buffer of its own. The sums
    // of the tile are added up here as well, since a browser may offer no more than 16 KiB of
    // workgroup memory.
    let mut x_conv = Shared::<[Quad<F>]>::new_slice((SHARED_Y * BLOCK_X) as usize);

    // Detail row, only launched by a reduced forward with a detail weight.
    if detail_row > 0u32 {
        if extra_row == detail_row {
            let mut v = F::cast_from(0.0_f32);
            if in_bounds {
                v = detail_loss_at::<F>(pred, gt_packed, pix_y, pix_x, h, w, cn, mask);
            }
            x_conv[thread_rank as usize] = Quad::<F>::new(v);
            tile_sums::<F>(&mut x_conv);
            if UNIT_POS == 0u32 {
                partials[(detail_row * num_tiles(h, w) + tile_id) as usize] =
                    x_conv[0].extract(0usize) * F::cast_from(detail_weight);
            }
            terminate!();
        }
    }

    // Alpha-match channel, only launched when matching: per-pixel
    // `|pred - gt.a|` (or `|pred.a|` on sky-masked pixels under `window_mask`), no blur.
    if extra_row == 3u32 {
        let mut v = F::cast_from(0.0_f32);
        if in_bounds {
            let idx = ((pix_y * w + pix_x) * cn + 3u32) as usize;
            let (_, gt_a) = read_gt::<F>(gt_packed, 0u32, pix_y, pix_x, false, w);
            if window_mask {
                // Packed alpha: 0=ignore, 64 (~0.251)=sky/empty-space, 128=keep L1, 255=keep full.
                let is_sky = gt_a > F::cast_from(0.1_f32) && gt_a < F::cast_from(0.4_f32);
                v = select(is_sky, F::abs(pred[idx]), F::cast_from(0.0_f32));
            } else {
                v = F::abs(pred[idx] - gt_a);
                if mask {
                    v = v * gt_a;
                }
            }
        }
        if reduce {
            x_conv[thread_rank as usize] = Quad::<F>::new(v);
            tile_sums::<F>(&mut x_conv);
            if UNIT_POS == 0u32 {
                partials[(3u32 * num_tiles(h, w) + tile_id) as usize] =
                    x_conv[0].extract(0usize) * F::cast_from(alpha_weight);
            }
        } else if in_bounds {
            loss_map[((pix_y * w + pix_x) * cn + 3u32) as usize] = v;
        }
        terminate!();
    }

    // Tile + halo of (pred, gt_eff_c).
    let mut s_tile = Shared::<[Pair<F>]>::new_slice((SHARED_Y * SHARED_X) as usize);
    let mut xy_conv = Shared::<[F]>::new_slice((SHARED_Y * BLOCK_X) as usize);

    let threads = BLOCK_X * BLOCK_Y;
    let tile_size = SHARED_Y * SHARED_X;
    let mut err = F::cast_from(0.0_f32);
    let mut losses = Quad::<F>::new(F::cast_from(0.0_f32));
    // No barrier is needed between two colours: s_tile is last read before the second barrier,
    // and x_conv only written after the next load's one.
    for c in 0u32..3u32 {
        let bg_c = if composite {
            if c == 0u32 {
                F::cast_from(bg_r)
            } else if c == 1u32 {
                F::cast_from(bg_g)
            } else {
                F::cast_from(bg_b)
            }
        } else {
            F::cast_from(0.0_f32)
        };

        #[unroll]
        for s in 0u32..3u32 {
            let tid = s * threads + thread_rank;
            if tid < tile_size {
                let local_y = tid / SHARED_X;
                let local_x = tid % SHARED_X;
                let (gy, gx, oob) = coords(tile_y0, tile_x0, local_y, local_x, HALO, h, w);
                let pv = read_pred::<F>(pred, c, gy, gx, oob, cn, w);
                let (gt_c, gt_a) = read_gt::<F>(gt_packed, c, gy, gx, oob, w);
                let gt_eff = if composite {
                    gt_c + (F::cast_from(1.0_f32) - gt_a) * bg_c
                } else {
                    gt_c
                };
                s_tile[tid as usize] = pair::<F>(pv, gt_eff);
            }
        }
        sync_cube();

        let centre = ((UNIT_POS_Y + HALO) * SHARED_X + (UNIT_POS_X + HALO)) as usize;
        let own = s_tile[centre];
        let p1 = own.extract(0usize);
        let p2 = own.extract(1usize);

        // Horizontal 11-tap blur over (pred, gt_eff_c) -> 5 sums per pixel.
        let lx = UNIT_POS_X + HALO;
        #[unroll]
        for pass in 0u32..2u32 {
            let ly = UNIT_POS_Y + pass * BLOCK_Y;
            if ly < SHARED_Y {
                let row = ly * SHARED_X + lx;
                // x, y and x^2, y^2 and xy.
                let own = s_tile[row as usize];
                let wc = Pair::<F>::new(gw::<F>(5u32));
                let mut sums = own * wc;
                let mut squares = own * own * wc;
                let mut products = own.extract(0usize) * own.extract(1usize) * gw::<F>(5u32);
                #[unroll]
                for d in 1u32..6u32 {
                    let w_d = Pair::<F>::new(gw::<F>(comptime![5u32 - d]));
                    let left = s_tile[(row - d) as usize];
                    let right = s_tile[(row + d) as usize];
                    sums += (left + right) * w_d;
                    squares += (left * left + right * right) * w_d;
                    products += (left.extract(0usize) * left.extract(1usize)
                        + right.extract(0usize) * right.extract(1usize))
                        * gw::<F>(comptime![5u32 - d]);
                }
                let at = (ly * BLOCK_X + UNIT_POS_X) as usize;
                x_conv[at] = quad::<F>(
                    sums.extract(0usize),
                    squares.extract(0usize),
                    sums.extract(1usize),
                    squares.extract(1usize),
                );
                xy_conv[at] = products;
            }
        }
        sync_cube();

        // Vertical 11-tap blur, then derive SSIM and emit L1 + SSIM loss.
        let at = (UNIT_POS_Y + HALO) * BLOCK_X + UNIT_POS_X;
        let mut out = x_conv[at as usize] * Quad::<F>::new(gw::<F>(5u32));
        let mut out4 = xy_conv[at as usize] * gw::<F>(5u32);
        #[unroll]
        for d in 1u32..6u32 {
            let w_d = gw::<F>(comptime![5u32 - d]);
            let above = (at - d * BLOCK_X) as usize;
            let below = (at + d * BLOCK_X) as usize;
            out += (x_conv[above] + x_conv[below]) * Quad::<F>::new(w_d);
            out4 += (xy_conv[above] + xy_conv[below]) * w_d;
        }
        let out0 = out.extract(0usize);
        let out1 = out.extract(1usize);
        let out2 = out.extract(2usize);
        let out3 = out.extract(3usize);

        let mut loss_out = F::cast_from(0.0_f32);
        if in_bounds {
            let zero = F::cast_from(0.0_f32);
            let two = F::cast_from(2.0_f32);
            let mu1 = out0;
            let mu2 = out2;
            let mu1_sq = mu1 * mu1;
            let mu2_sq = mu2 * mu2;
            let sigma1_sq = F::max(zero, out1 - mu1_sq);
            let sigma2_sq = F::max(zero, out3 - mu2_sq);
            let sigma12 = out4 - mu1 * mu2;
            let a = mu1_sq + mu2_sq + F::new(C1);
            let b = sigma1_sq + sigma2_sq + F::new(C2);
            let c_top = two * mu1 * mu2 + F::new(C1);
            let d_top = two * sigma12 + F::new(C2);
            let raw = (c_top * d_top) / (a * b);
            let val = clamp(raw, F::cast_from(-1.0_f32), F::cast_from(1.0_f32));
            if growth {
                err += F::max(zero, F::cast_from(1.0_f32) - d_top / b);
            }
            if write_stash {
                // SSIM partials w.r.t. (mu1, sigma1^2, sigma12) for the fused
                // backward, in exactly the backward kernel's arithmetic order.
                // The SSIM-window mask is folded in here; the backward applies
                // only the per-tile chain.
                let inv_ab = F::cast_from(1.0_f32) / (a * b);
                let cd = c_top * d_top * inv_ab;
                let clamped = cd < F::cast_from(-1.0_f32) || cd > F::cast_from(1.0_f32);
                let mut dmu1 = if clamped {
                    zero
                } else {
                    two * mu2 * inv_ab * (d_top - c_top)
                        - two * mu1 * cd * (F::cast_from(1.0_f32) / a - F::cast_from(1.0_f32) / b)
                };
                let mut dsigma1 = if clamped { zero } else { -cd / b };
                let mut dsigma12 = if clamped { zero } else { two * c_top * inv_ab };
                if mask {
                    let (_, gt_a) = read_gt::<F>(gt_packed, c, pix_y, pix_x, false, w);
                    let m = if window_mask {
                        select(gt_a > F::cast_from(0.99_f32), F::cast_from(1.0_f32), zero)
                    } else {
                        gt_a
                    };
                    dmu1 = dmu1 * m;
                    dsigma1 = dsigma1 * m;
                    dsigma12 = dsigma12 * m;
                }
                let plane = h * w;
                let p = pix_y * w + pix_x;
                partials[(stash_offset + (c * 3u32) * plane + p) as usize] = dmu1;
                partials[(stash_offset + (c * 3u32 + 1u32) * plane + p) as usize] = dsigma1;
                partials[(stash_offset + (c * 3u32 + 2u32) * plane + p) as usize] = dsigma12;
            }

            let l1 = F::abs(p1 - p2);
            let mut loss_v = F::cast_from(l1_weight) * l1 + F::cast_from(ssim_weight) * val;
            if mask {
                let (_, gt_a) = read_gt::<F>(gt_packed, c, pix_y, pix_x, false, w);
                if window_mask {
                    // Keep pixels are 128 (~0.502) or 255 (1.0); both 0 (ignore) and 64 (~0.251, sky)
                    // receive zero RGB loss.
                    let keep = select(
                        gt_a > F::cast_from(0.4_f32),
                        F::cast_from(1.0_f32),
                        F::cast_from(0.0_f32),
                    );
                    let valid = select(
                        gt_a > F::cast_from(0.99_f32),
                        F::cast_from(1.0_f32),
                        F::cast_from(0.0_f32),
                    );
                    loss_v =
                        F::cast_from(l1_weight) * l1 * keep + F::cast_from(ssim_weight) * val * valid;
                } else {
                    loss_v = loss_v * gt_a;
                }
            }
            loss_out = loss_v;
        }
        if reduce {
            losses = quad::<F>(losses.extract(1usize), losses.extract(2usize), loss_out, losses.extract(3usize));
        } else if in_bounds {
            loss_map[((pix_y * w + pix_x) * cn + c) as usize] = loss_out;
        }
    }
    if reduce {
        // Weighted per-tile sums; the host adds up the tiles. Keeps the
        // per-pixel map off memory entirely.
        // The last colour's rows are read until here.
        sync_cube();
        x_conv[thread_rank as usize] = losses;
        tile_sums::<F>(&mut x_conv);
        if UNIT_POS == 0u32 {
            let sums = x_conv[0] * Quad::<F>::new(F::cast_from(rgb_weight));
            partials[tile_id as usize] = sums.extract(0usize);
            partials[(num_tiles(h, w) + tile_id) as usize] = sums.extract(1usize);
            partials[(2u32 * num_tiles(h, w) + tile_id) as usize] = sums.extract(2usize);
        }
    }
    if growth {
        if in_bounds {
            error_map[(pix_y * w + pix_x) as usize] =
                growth_error::<F>(gt_packed, err, pix_y, pix_x, h, w, edge_weight, mask, window_mask);
        }
    }
}

/// The growth error of a pixel from the sum of `max(0, 1 - cs)` over its colours: their mean,
/// raised by the target's edges, or -1 where the SSIM term has no valid window.
#[cube]
#[allow(clippy::too_many_arguments)]
fn growth_error<F: Float>(
    gt_packed: &Tensor<u32>,
    err: F,
    pix_y: u32,
    pix_x: u32,
    h: u32,
    w: u32,
    edge_weight: f32,
    #[comptime] mask: bool,
    #[comptime] window_mask: bool,
) -> F {
    let zero = F::cast_from(0.0_f32);
    let mut v = err * F::cast_from(1.0_f32 / 3.0_f32);
    if edge_weight > 0.0f32 {
        let mut gx = 0.0f32;
        let mut gy = 0.0f32;
        let mut all_valid = true;
        for ky in 0u32..3u32 {
            for kx in 0u32..3u32 {
                let y = clamp(pix_y as i32 + ky as i32 - 1i32, 0i32, h as i32 - 1i32) as u32;
                let x = clamp(pix_x as i32 + kx as i32 - 1i32, 0i32, w as i32 - 1i32) as u32;
                let p = gt_packed[(y*w+x) as usize];
                let luminance = (0.2126f32*(p&255u32) as f32 + 0.7152f32*((p>>8u32)&255u32) as f32
                    + 0.0722f32*((p>>16u32)&255u32) as f32) / 255.0f32;
                let wx = select(ky == 1u32, 2.0f32, 1.0f32) * (kx as f32 - 1.0f32);
                let wy = select(kx == 1u32, 2.0f32, 1.0f32) * (ky as f32 - 1.0f32);
                gx += wx*luminance; gy += wy*luminance;
                if mask { all_valid = all_valid && (p >> 24u32) == 255u32; }
            }
        }
        let edge = select(all_valid, min(f32::sqrt(gx*gx+gy*gy)*0.25f32, 1.0f32), 0.0f32);
        v *= F::cast_from(1.0f32 + edge_weight*edge);
    }
    if mask {
        let (_, gt_a) = read_gt::<F>(gt_packed, 0u32, pix_y, pix_x, false, w);
        let ignored = F::cast_from(-1.0_f32);
        if window_mask {
            v = select(gt_a > F::cast_from(0.99_f32), v, ignored);
        } else {
            v = select(gt_a > zero, v * gt_a, ignored);
        }
    }
    v
}

/// Growth error map `[H, W]`: per pixel, the RGB mean of `max(0, 1 - cs)`,
/// where `cs = (2 sigma12 + C2) / (sigma1^2 + sigma2^2 + C2)` is SSIM's
/// contrast-structure term over the loss's 11-tap window. Luminance is left
/// out: exposure compensation already owns brightness. Pixels the SSIM term
/// ignores (`gt.a == 0`, or no valid window under `window_mask`) are written
/// as -1 so the caller can count the valid ones; readers clamp at zero.
///
/// One cube per 16x16 tile walks the three channels in turn, reusing the
/// forward kernel's shared layout, so the map is the only output.
#[allow(clippy::assign_op_pattern, clippy::fn_params_excessive_bools)]
#[cube(launch, launch_unchecked)]
pub fn growth_error_map_kernel<F: Float>(
    pred: &Tensor<F>,
    gt_packed: &Tensor<u32>,
    error_map: &mut Tensor<F>,
    h: u32,
    w: u32,
    cn: u32,
    bg_r: f32,
    bg_g: f32,
    bg_b: f32,
    edge_weight: f32,
    #[comptime] composite: bool,
    #[comptime] mask: bool,
    #[comptime] window_mask: bool,
) {
    let tile_y0 = CUBE_POS_Y * BLOCK_Y;
    let tile_x0 = CUBE_POS_X * BLOCK_X;
    let pix_y = tile_y0 + UNIT_POS_Y;
    let pix_x = tile_x0 + UNIT_POS_X;
    let in_bounds = pix_x < w && pix_y < h;

    let mut s_tile = Shared::new_slice((SHARED_Y * SHARED_X * 2) as usize);
    let mut x_conv = Shared::new_slice((SHARED_Y * BLOCK_X * 5) as usize);
    let thread_rank = UNIT_POS_Y * BLOCK_X + UNIT_POS_X;
    let threads = BLOCK_X * BLOCK_Y;
    let tile_size = SHARED_Y * SHARED_X;
    let zero = F::cast_from(0.0_f32);
    let mut err = zero;

    // Each channel needs two barriers: s_tile is not read after the
    // horizontal pass and x_conv is only rewritten after the next load's
    // barrier, by which point every thread has finished its vertical pass.
    #[unroll]
    for c in 0u32..3u32 {
        let bg_c = if composite {
            if c == 0u32 {
                F::cast_from(bg_r)
            } else if c == 1u32 {
                F::cast_from(bg_g)
            } else {
                F::cast_from(bg_b)
            }
        } else {
            zero
        };
        #[unroll]
        for s in 0u32..3u32 {
            let tid = s * threads + thread_rank;
            if tid < tile_size {
                let local_y = tid / SHARED_X;
                let local_x = tid % SHARED_X;
                let (gy, gx, oob) = coords(tile_y0, tile_x0, local_y, local_x, HALO, h, w);
                let pv = read_pred::<F>(pred, c, gy, gx, oob, cn, w);
                let (gt_c, gt_a) = read_gt::<F>(gt_packed, c, gy, gx, oob, w);
                let gt_eff = if composite {
                    gt_c + (F::cast_from(1.0_f32) - gt_a) * bg_c
                } else {
                    gt_c
                };
                let base = ((local_y * SHARED_X + local_x) * 2u32) as usize;
                s_tile[base] = pv;
                s_tile[base + 1] = gt_eff;
            }
        }
        sync_cube();

        let lx = UNIT_POS_X + HALO;
        #[unroll]
        for pass in 0u32..2u32 {
            let ly = UNIT_POS_Y + pass * BLOCK_Y;
            if ly < SHARED_Y {
                let mut sum_x = zero;
                let mut sum_x2 = zero;
                let mut sum_y = zero;
                let mut sum_y2 = zero;
                let mut sum_xy = zero;
                #[unroll]
                for d in 1u32..6u32 {
                    let w_d = gw::<F>(comptime![5u32 - d]);
                    let il = (ly * SHARED_X + (lx - d)) as usize;
                    let ir = (ly * SHARED_X + (lx + d)) as usize;
                    let xl = s_tile[il * 2];
                    let yl = s_tile[il * 2 + 1];
                    let xr = s_tile[ir * 2];
                    let yr = s_tile[ir * 2 + 1];
                    sum_x += (xl + xr) * w_d;
                    sum_x2 += (xl * xl + xr * xr) * w_d;
                    sum_y += (yl + yr) * w_d;
                    sum_y2 += (yl * yl + yr * yr) * w_d;
                    sum_xy += (xl * yl + xr * yr) * w_d;
                }
                let ic = (ly * SHARED_X + lx) as usize;
                let xc = s_tile[ic * 2];
                let yc = s_tile[ic * 2 + 1];
                let wc = gw::<F>(5u32);
                sum_x += xc * wc;
                sum_x2 += xc * xc * wc;
                sum_y += yc * wc;
                sum_y2 += yc * yc * wc;
                sum_xy += xc * yc * wc;
                let base = ((ly * BLOCK_X + UNIT_POS_X) * 5) as usize;
                x_conv[base] = sum_x;
                x_conv[base + 1] = sum_x2;
                x_conv[base + 2] = sum_y;
                x_conv[base + 3] = sum_y2;
                x_conv[base + 4] = sum_xy;
            }
        }
        sync_cube();

        let ly = UNIT_POS_Y + HALO;
        let mut out0 = zero;
        let mut out1 = zero;
        let mut out2 = zero;
        let mut out3 = zero;
        let mut out4 = zero;
        #[unroll]
        for d in 1u32..6u32 {
            let w_d = gw::<F>(comptime![5u32 - d]);
            let bt = (((ly - d) * BLOCK_X + UNIT_POS_X) * 5) as usize;
            let bb = (((ly + d) * BLOCK_X + UNIT_POS_X) * 5) as usize;
            out0 += (x_conv[bt] + x_conv[bb]) * w_d;
            out1 += (x_conv[bt + 1] + x_conv[bb + 1]) * w_d;
            out2 += (x_conv[bt + 2] + x_conv[bb + 2]) * w_d;
            out3 += (x_conv[bt + 3] + x_conv[bb + 3]) * w_d;
            out4 += (x_conv[bt + 4] + x_conv[bb + 4]) * w_d;
        }
        let bc = ((ly * BLOCK_X + UNIT_POS_X) * 5) as usize;
        let wc = gw::<F>(5u32);
        out0 += x_conv[bc] * wc;
        out1 += x_conv[bc + 1] * wc;
        out2 += x_conv[bc + 2] * wc;
        out3 += x_conv[bc + 3] * wc;
        out4 += x_conv[bc + 4] * wc;

        let sigma1_sq = F::max(zero, out1 - out0 * out0);
        let sigma2_sq = F::max(zero, out3 - out2 * out2);
        let sigma12 = out4 - out0 * out2;
        let cs = (F::cast_from(2.0_f32) * sigma12 + F::new(C2)) / (sigma1_sq + sigma2_sq + F::new(C2));
        err += F::max(zero, F::cast_from(1.0_f32) - cs);
    }

    if in_bounds {
        error_map[(pix_y * w + pix_x) as usize] =
            growth_error::<F>(gt_packed, err, pix_y, pix_x, h, w, edge_weight, mask, window_mask);
    }
}

/// Backward: recompute SSIM partials inline, scatter `dL/dpred` per pixel.
///
/// Each `sync_cube` boundary frees a scratch role, so the four logical
/// arrays alias into two physical buffers. Tile is 8x8 (rather than 16x16
/// like the forward) because cubecl-wgpu's shared-memory limit check
/// reports double the bytes actually declared in WGSL, and the 16x16
/// layout's ~28 KiB would trip Apple's 32 KiB threadgroup limit under
/// that doubled accounting.
#[allow(clippy::assign_op_pattern, clippy::fn_params_excessive_bools)]
#[cube(launch, launch_unchecked)]
pub fn image_loss_backward_kernel<F: Float>(
    pred: &Tensor<F>,
    gt_packed: &Tensor<u32>,
    dl_dpartials: &Tensor<F>,
    dl_dpred: &mut Tensor<F>,
    h: u32,
    w: u32,
    cn: u32,
    l1_weight: f32,
    ssim_weight: f32,
    rgb_weight: f32,
    alpha_weight: f32,
    bg_r: f32,
    bg_g: f32,
    bg_b: f32,
    #[comptime] composite: bool,
    #[comptime] mask: bool,
    #[comptime] window_mask: bool,
    #[comptime] alpha_match: bool,
    detail_weight: f32,
    #[comptime] detail_row: u32,
) {
    let c = CUBE_POS_Z;
    let tile_y0 = CUBE_POS_Y * BLOCK_Y_BWD;
    let tile_x0 = CUBE_POS_X * BLOCK_X_BWD;
    let pix_y = tile_y0 + UNIT_POS_Y;
    let pix_x = tile_x0 + UNIT_POS_X;

    // Alpha channel: sign-of-diff when matching alpha (or sign(pred.a) on sky
    // pixels under `window_mask`), else a zero gradient (the output is
    // uninitialised, so it must be written).
    if c == 3u32 {
        if pix_x < w && pix_y < h {
            let idx = ((pix_y * w + pix_x) * cn + 3u32) as usize;
            let mut g = F::cast_from(0.0_f32);
            if alpha_match {
                let (_, gt_a) = read_gt::<F>(gt_packed, 0u32, pix_y, pix_x, false, w);
                let zero = F::cast_from(0.0_f32);
                let chain = chain_at::<F>(
                    dl_dpartials,
                    3u32,
                    pix_y,
                    pix_x,
                    h,
                    w,
                    F::cast_from(alpha_weight),
                );
                if window_mask {
                    let is_sky = gt_a > F::cast_from(0.1_f32) && gt_a < F::cast_from(0.4_f32);
                    let p = pred[idx];
                    let sign = if p > zero {
                        F::cast_from(1.0_f32)
                    } else if p < zero {
                        F::cast_from(-1.0_f32)
                    } else {
                        zero
                    };
                    g = select(is_sky, sign * chain, zero);
                } else {
                    let diff = pred[idx] - gt_a;
                    let sign = if diff > zero {
                        F::cast_from(1.0_f32)
                    } else if diff < zero {
                        F::cast_from(-1.0_f32)
                    } else {
                        zero
                    };
                    let masked_chain = if mask { chain * gt_a } else { chain };
                    g = sign * masked_chain;
                }
            }
            dl_dpred[idx] = g;
        }
        terminate!();
    }

    // buf_a holds the image tile, then chain*partials after the v-blur.
    // buf_b holds the 1st h-blur sums, then the 2nd h-blur sums.
    let mut buf_a = Shared::new_slice((EXT_Y_BWD * EXT_X_BWD * 2) as usize);
    let mut buf_b = Shared::new_slice((EXT_Y_BWD * SHARED_X_BWD * 5) as usize);

    // A pixel's SSIM gradient receives contributions from loss centres within
    // HALO, including centres outside this output tile. Only skip when that
    // whole neighborhood has zero RGB mask weight (0 or 64 sky under window_mask).
    // Reuse buf_a before image loads.
    if mask && comptime![crate::gpu::MASKED_LOSS_SHORTCUT] {
        // One active centre proves the neighborhood is nonempty. Most tiles
        // take this uniform fast rejection without any reduction or barrier.
        let witness_x = u32::min(tile_x0 + BLOCK_X_BWD / 2, w - 1);
        let witness_y = u32::min(tile_y0 + BLOCK_Y_BWD / 2, h - 1);
        let witness_a = gt_packed[(witness_y * w + witness_x) as usize] >> 24u32;
        let witness_inactive = if window_mask {
            witness_a < 128u32
        } else {
            witness_a == 0u32
        };
        if witness_inactive {
            let rank = UNIT_POS_Y * BLOCK_X_BWD + UNIT_POS_X;
            let mut active = F::cast_from(0.0_f32);
            #[unroll]
            for pass in 0u32..PARTIAL_ITERS_BWD {
                let tid = pass * THREADS_BWD + rank;
                if tid < SHARED_Y_BWD * SHARED_X_BWD {
                    let (y, x, oob) = coords(
                        tile_y0,
                        tile_x0,
                        tid / SHARED_X_BWD,
                        tid % SHARED_X_BWD,
                        HALO,
                        h,
                        w,
                    );
                    let (_, alpha) = read_gt::<F>(gt_packed, c, y, x, oob, w);
                    active = F::max(active, alpha);
                }
            }
            let mut tile_active = F::cast_from(0.0_f32);
            // Native Metal supports SIMD reductions in this 2D workgroup.
            // One value per SIMD group needs only one threadgroup barrier.
            let group_active = plane_max(active);
            if UNIT_POS_PLANE == 0 {
                buf_a[PLANE_POS as usize] = group_active;
            }
            sync_cube();
            for group in 0u32..THREADS_BWD / PLANE_DIM {
                tile_active = F::max(tile_active, buf_a[group as usize]);
            }
            let active_thresh = if window_mask {
                F::cast_from(0.4_f32)
            } else {
                F::cast_from(0.0_f32)
            };
            if tile_active <= active_thresh {
                if pix_x < w && pix_y < h {
                    dl_dpred[((pix_y * w + pix_x) * cn + c) as usize] = F::cast_from(0.0_f32);
                }
                terminate!();
            }
            // Every lane must finish reading the decision before image loads
            // overwrite the same shared buffer.
            sync_cube();
        }
    }

    let bg_c = if composite {
        if c == 0u32 {
            F::cast_from(bg_r)
        } else if c == 1u32 {
            F::cast_from(bg_g)
        } else {
            F::cast_from(bg_b)
        }
    } else {
        F::cast_from(0.0_f32)
    };

    let thread_rank = UNIT_POS_Y * BLOCK_X_BWD + UNIT_POS_X;

    // Load pred and effective-gt with halo of 2*HALO into buf_a.
    let ext_size = EXT_Y_BWD * EXT_X_BWD;
    #[unroll]
    for s in 0u32..LOAD_ITERS_BWD {
        let tid = s * THREADS_BWD + thread_rank;
        if tid < ext_size {
            let local_y = tid / EXT_X_BWD;
            let local_x = tid % EXT_X_BWD;
            let (gy, gx, oob) = coords(tile_y0, tile_x0, local_y, local_x, 2u32 * HALO, h, w);
            let pv = read_pred::<F>(pred, c, gy, gx, oob, cn, w);
            let (gt_c, gt_a) = read_gt::<F>(gt_packed, c, gy, gx, oob, w);
            let gt_eff = if composite {
                gt_c + (F::cast_from(1.0_f32) - gt_a) * bg_c
            } else {
                gt_c
            };
            let base = ((local_y * EXT_X_BWD + local_x) * 2u32) as usize;
            buf_a[base] = pv;
            buf_a[base + 1] = gt_eff;
        }
    }
    sync_cube();

    // Horizontal blur over the extended tile.
    let horiz_size = EXT_Y_BWD * SHARED_X_BWD;
    #[unroll]
    for s in 0u32..HBLUR_ITERS_BWD {
        let tid = s * THREADS_BWD + thread_rank;
        if tid < horiz_size {
            let row_y = tid / SHARED_X_BWD;
            let col_x = tid % SHARED_X_BWD;
            let center = col_x + HALO;
            let mut sum_x = F::cast_from(0.0_f32);
            let mut sum_x2 = F::cast_from(0.0_f32);
            let mut sum_y = F::cast_from(0.0_f32);
            let mut sum_y2 = F::cast_from(0.0_f32);
            let mut sum_xy = F::cast_from(0.0_f32);
            #[unroll]
            for d in 1u32..6u32 {
                let w_d = gw::<F>(comptime![5u32 - d]);
                let il = ((row_y * EXT_X_BWD + (center - d)) * 2u32) as usize;
                let ir = ((row_y * EXT_X_BWD + (center + d)) * 2u32) as usize;
                let xl = buf_a[il];
                let yl = buf_a[il + 1];
                let xr = buf_a[ir];
                let yr = buf_a[ir + 1];
                sum_x += (xl + xr) * w_d;
                sum_x2 += (xl * xl + xr * xr) * w_d;
                sum_y += (yl + yr) * w_d;
                sum_y2 += (yl * yl + yr * yr) * w_d;
                sum_xy += (xl * yl + xr * yr) * w_d;
            }
            let ic = ((row_y * EXT_X_BWD + center) * 2u32) as usize;
            let xc = buf_a[ic];
            let yc = buf_a[ic + 1];
            let wc = gw::<F>(5u32);
            sum_x += xc * wc;
            sum_x2 += xc * xc * wc;
            sum_y += yc * wc;
            sum_y2 += yc * yc * wc;
            sum_xy += xc * yc * wc;
            let base = ((row_y * SHARED_X_BWD + col_x) * 5u32) as usize;
            buf_b[base] = sum_x;
            buf_b[base + 1] = sum_x2;
            buf_b[base + 2] = sum_y;
            buf_b[base + 3] = sum_y2;
            buf_b[base + 4] = sum_xy;
        }
    }
    sync_cube();

    // Vertical blur, derive SSIM partials, multiply by chain * (mask if any).
    // Reuses buf_a (image tile is dead) for chain*partials.
    let partial_size = SHARED_Y_BWD * SHARED_X_BWD;
    #[unroll]
    for s in 0u32..PARTIAL_ITERS_BWD {
        let tid = s * THREADS_BWD + thread_rank;
        if tid < partial_size {
            let part_y = tid / SHARED_X_BWD;
            let part_x = tid % SHARED_X_BWD;
            let center = part_y + HALO;

            let mut out0 = F::cast_from(0.0_f32);
            let mut out1 = F::cast_from(0.0_f32);
            let mut out2 = F::cast_from(0.0_f32);
            let mut out3 = F::cast_from(0.0_f32);
            let mut out4 = F::cast_from(0.0_f32);
            #[unroll]
            for d in 1u32..6u32 {
                let w_d = gw::<F>(comptime![5u32 - d]);
                let bt = (((center - d) * SHARED_X_BWD + part_x) * 5u32) as usize;
                let bb = (((center + d) * SHARED_X_BWD + part_x) * 5u32) as usize;
                out0 += (buf_b[bt] + buf_b[bb]) * w_d;
                out1 += (buf_b[bt + 1] + buf_b[bb + 1]) * w_d;
                out2 += (buf_b[bt + 2] + buf_b[bb + 2]) * w_d;
                out3 += (buf_b[bt + 3] + buf_b[bb + 3]) * w_d;
                out4 += (buf_b[bt + 4] + buf_b[bb + 4]) * w_d;
            }
            let bc = ((center * SHARED_X_BWD + part_x) * 5u32) as usize;
            let wc = gw::<F>(5u32);
            out0 += buf_b[bc] * wc;
            out1 += buf_b[bc + 1] * wc;
            out2 += buf_b[bc + 2] * wc;
            out3 += buf_b[bc + 3] * wc;
            out4 += buf_b[bc + 4] * wc;

            let zero = F::cast_from(0.0_f32);
            let two = F::cast_from(2.0_f32);
            let mu1 = out0;
            let mu2 = out2;
            let mu1_sq = mu1 * mu1;
            let mu2_sq = mu2 * mu2;
            let sigma1_sq = F::max(zero, out1 - mu1_sq);
            let sigma2_sq = F::max(zero, out3 - mu2_sq);
            let sigma12 = out4 - mu1 * mu2;
            let a = mu1_sq + mu2_sq + F::new(C1);
            let b = sigma1_sq + sigma2_sq + F::new(C2);
            let c_top = two * mu1 * mu2 + F::new(C1);
            let d_top = two * sigma12 + F::new(C2);
            let inv_ab = F::cast_from(1.0_f32) / (a * b);
            let cd = c_top * d_top * inv_ab;
            let raw = cd;
            let clamped = raw < F::cast_from(-1.0_f32) || raw > F::cast_from(1.0_f32);

            let dmu1 = if clamped {
                zero
            } else {
                two * mu2 * inv_ab * (d_top - c_top)
                    - two * mu1 * cd * (F::cast_from(1.0_f32) / a - F::cast_from(1.0_f32) / b)
            };
            let dsigma1 = if clamped { zero } else { -cd / b };
            let dsigma12 = if clamped { zero } else { two * c_top * inv_ab };

            let (gy, gx, oob) = coords(tile_y0, tile_x0, part_y, part_x, HALO, h, w);
            let mut chain = select(
                oob,
                F::cast_from(0.0_f32),
                chain_at::<F>(dl_dpartials, c, gy, gx, h, w, F::cast_from(rgb_weight)),
            );
            if mask {
                let (_unused, gt_a) = read_gt::<F>(gt_packed, c, gy, gx, oob, w);
                if window_mask {
                    chain = chain
                        * select(
                            gt_a > F::cast_from(0.99_f32),
                            F::cast_from(1.0_f32),
                            F::cast_from(0.0_f32),
                        );
                } else {
                    chain = chain * gt_a;
                }
            }

            let base = ((part_y * SHARED_X_BWD + part_x) * 3u32) as usize;
            buf_a[base] = dmu1 * chain;
            buf_a[base + 1] = dsigma1 * chain;
            buf_a[base + 2] = dsigma12 * chain;
        }
    }
    sync_cube();

    // Second horizontal blur over chain * partials.
    // Reuses buf_b (1st-blur sums are dead) for the inner-blur output.
    let lx_b = UNIT_POS_X + HALO;
    #[unroll]
    for pass in 0u32..INNER_H_PASSES_BWD {
        let ly_b = UNIT_POS_Y + pass * BLOCK_Y_BWD;
        if ly_b < SHARED_Y_BWD {
            let mut a0 = F::cast_from(0.0_f32);
            let mut a1 = F::cast_from(0.0_f32);
            let mut a2 = F::cast_from(0.0_f32);
            #[unroll]
            for d in 1u32..6u32 {
                let w_d = gw::<F>(comptime![5u32 - d]);
                let il = ((ly_b * SHARED_X_BWD + (lx_b - d)) * 3u32) as usize;
                let ir = ((ly_b * SHARED_X_BWD + (lx_b + d)) * 3u32) as usize;
                a0 += (buf_a[il] + buf_a[ir]) * w_d;
                a1 += (buf_a[il + 1] + buf_a[ir + 1]) * w_d;
                a2 += (buf_a[il + 2] + buf_a[ir + 2]) * w_d;
            }
            let ic = ((ly_b * SHARED_X_BWD + lx_b) * 3u32) as usize;
            let wc = gw::<F>(5u32);
            a0 += buf_a[ic] * wc;
            a1 += buf_a[ic + 1] * wc;
            a2 += buf_a[ic + 2] * wc;
            let base = ((ly_b * BLOCK_X_BWD + UNIT_POS_X) * 3u32) as usize;
            buf_b[base] = a0;
            buf_b[base + 1] = a1;
            buf_b[base + 2] = a2;
        }
    }
    sync_cube();

    // Second vertical blur + L1 sign + write.
    if pix_x < w && pix_y < h {
        let ly = UNIT_POS_Y + HALO;
        let lx = UNIT_POS_X;
        let mut s0 = F::cast_from(0.0_f32);
        let mut s1 = F::cast_from(0.0_f32);
        let mut s2 = F::cast_from(0.0_f32);
        #[unroll]
        for d in 1u32..6u32 {
            let w_d = gw::<F>(comptime![5u32 - d]);
            let bt = (((ly - d) * BLOCK_X_BWD + lx) * 3u32) as usize;
            let bb = (((ly + d) * BLOCK_X_BWD + lx) * 3u32) as usize;
            s0 += (buf_b[bt] + buf_b[bb]) * w_d;
            s1 += (buf_b[bt + 1] + buf_b[bb + 1]) * w_d;
            s2 += (buf_b[bt + 2] + buf_b[bb + 2]) * w_d;
        }
        let bc = ((ly * BLOCK_X_BWD + lx) * 3u32) as usize;
        let wc = gw::<F>(5u32);
        s0 += buf_b[bc] * wc;
        s1 += buf_b[bc + 1] * wc;
        s2 += buf_b[bc + 2] * wc;

        let pix_idx = ((pix_y * w + pix_x) * cn + c) as usize;
        let p1 = pred[pix_idx];
        let (gt_c, gt_a) = read_gt::<F>(gt_packed, c, pix_y, pix_x, false, w);
        let gt_eff = if composite {
            gt_c + (F::cast_from(1.0_f32) - gt_a) * bg_c
        } else {
            gt_c
        };
        let ssim_grad = s0 + (F::cast_from(2.0_f32) * p1) * s1 + gt_eff * s2;
        let diff = p1 - gt_eff;
        let zero = F::cast_from(0.0_f32);
        let l1_sign = if diff > zero {
            F::cast_from(1.0_f32)
        } else if diff < zero {
            F::cast_from(-1.0_f32)
        } else {
            zero
        };
        let mut chain_centre = chain_at::<F>(
            dl_dpartials,
            c,
            pix_y,
            pix_x,
            h,
            w,
            F::cast_from(rgb_weight),
        );
        if mask {
            if window_mask {
                chain_centre = chain_centre
                    * select(
                        gt_a > F::cast_from(0.4_f32),
                        F::cast_from(1.0_f32),
                        F::cast_from(0.0_f32),
                    );
            } else {
                chain_centre = chain_centre * gt_a;
            }
        }
        let mut g = F::cast_from(ssim_weight) * ssim_grad
            + F::cast_from(l1_weight) * l1_sign * chain_centre;
        if detail_row > 0u32 {
            g += detail_gradient_at::<F>(
                pred,
                gt_packed,
                dl_dpartials,
                c,
                pix_y,
                pix_x,
                h,
                w,
                cn,
                F::cast_from(detail_weight),
                detail_row,
                mask,
            );
        }
        dl_dpred[pix_idx] = g;
    }
}

/// Fused-SSIM backward: the forward stashed the SSIM partials (already
/// masked by the SSIM window), so only the second blur of
/// `chain * partials` remains. Same arithmetic order as
/// `image_loss_backward_kernel`'s second stage.
#[allow(clippy::assign_op_pattern, clippy::fn_params_excessive_bools)]
#[cube(launch, launch_unchecked)]
pub fn image_loss_backward_stash_kernel<F: Float>(
    pred: &Tensor<F>,
    gt_packed: &Tensor<u32>,
    stash: &Tensor<F>,
    dl_dpartials: &Tensor<F>,
    dl_dpred: &mut Tensor<F>,
    h: u32,
    w: u32,
    cn: u32,
    l1_weight: f32,
    ssim_weight: f32,
    rgb_weight: f32,
    alpha_weight: f32,
    bg_r: f32,
    bg_g: f32,
    bg_b: f32,
    #[comptime] composite: bool,
    #[comptime] mask: bool,
    #[comptime] window_mask: bool,
    #[comptime] alpha_match: bool,
    stash_offset: u32,
    detail_weight: f32,
    #[comptime] detail_row: u32,
) {
    let c = CUBE_POS_Z;
    let tile_y0 = CUBE_POS_Y * BLOCK_Y;
    let tile_x0 = CUBE_POS_X * BLOCK_X;
    let pix_y = tile_y0 + UNIT_POS_Y;
    let pix_x = tile_x0 + UNIT_POS_X;

    if c == 3u32 {
        if pix_x < w && pix_y < h {
            let idx = ((pix_y * w + pix_x) * cn + 3u32) as usize;
            let mut g = F::cast_from(0.0_f32);
            if alpha_match {
                let (_, gt_a) = read_gt::<F>(gt_packed, 0u32, pix_y, pix_x, false, w);
                let zero = F::cast_from(0.0_f32);
                let chain = chain_at::<F>(
                    dl_dpartials,
                    3u32,
                    pix_y,
                    pix_x,
                    h,
                    w,
                    F::cast_from(alpha_weight),
                );
                if window_mask {
                    let is_sky = gt_a > F::cast_from(0.1_f32) && gt_a < F::cast_from(0.4_f32);
                    let p = pred[idx];
                    let sign = if p > zero {
                        F::cast_from(1.0_f32)
                    } else if p < zero {
                        F::cast_from(-1.0_f32)
                    } else {
                        zero
                    };
                    g = select(is_sky, sign * chain, zero);
                } else {
                    let diff = pred[idx] - gt_a;
                    let sign = if diff > zero {
                        F::cast_from(1.0_f32)
                    } else if diff < zero {
                        F::cast_from(-1.0_f32)
                    } else {
                        zero
                    };
                    let masked_chain = if mask { chain * gt_a } else { chain };
                    g = sign * masked_chain;
                }
            }
            dl_dpred[idx] = g;
        }
        terminate!();
    }

    // Fours for both would need 17 KiB, and a browser may offer 16.
    let mut s_part = Shared::<[Quad<F>]>::new_slice((SHARED_Y * SHARED_X) as usize);
    let mut x_conv = Shared::<[Pair<F>]>::new_slice((SHARED_Y * BLOCK_X) as usize);
    let mut x_conv2 = Shared::<[F]>::new_slice((SHARED_Y * BLOCK_X) as usize);
    let thread_rank = UNIT_POS_Y * BLOCK_X + UNIT_POS_X;
    let threads = BLOCK_X * BLOCK_Y;
    let tile_size = SHARED_Y * SHARED_X;

    // Same uniform skip as the recomputing backward: a neighborhood with no
    // RGB mask weight has a zero RGB gradient, so it never needs the stash.
    if mask && comptime![cfg!(target_os = "macos")] {
        let witness_x = u32::min(tile_x0 + BLOCK_X / 2, w - 1);
        let witness_y = u32::min(tile_y0 + BLOCK_Y / 2, h - 1);
        let witness_a = gt_packed[(witness_y * w + witness_x) as usize] >> 24u32;
        let witness_inactive = if window_mask {
            witness_a < 128u32
        } else {
            witness_a == 0u32
        };
        if witness_inactive {
            let mut active = F::cast_from(0.0_f32);
            #[unroll]
            for pass in 0u32..3u32 {
                let tid = pass * threads + thread_rank;
                if tid < tile_size {
                    let (y, x, oob) =
                        coords(tile_y0, tile_x0, tid / SHARED_X, tid % SHARED_X, HALO, h, w);
                    let (_, alpha) = read_gt::<F>(gt_packed, c, y, x, oob, w);
                    active = F::max(active, alpha);
                }
            }
            let mut tile_active = F::cast_from(0.0_f32);
            let group_active = plane_max(active);
            if UNIT_POS_PLANE == 0 {
                s_part[PLANE_POS as usize] = Quad::<F>::new(group_active);
            }
            sync_cube();
            for group in 0u32..threads / PLANE_DIM {
                tile_active = F::max(tile_active, s_part[group as usize].extract(0usize));
            }
            let active_thresh = if window_mask {
                F::cast_from(0.4_f32)
            } else {
                F::cast_from(0.0_f32)
            };
            if tile_active <= active_thresh {
                if pix_x < w && pix_y < h {
                    dl_dpred[((pix_y * w + pix_x) * cn + c) as usize] = F::cast_from(0.0_f32);
                }
                terminate!();
            }
            sync_cube();
        }
    }
    let plane = h * w;
    #[unroll]
    for s in 0u32..3u32 {
        let tid = s * threads + thread_rank;
        if tid < tile_size {
            let local_y = tid / SHARED_X;
            let local_x = tid % SHARED_X;
            let (gy, gx, oob) = coords(tile_y0, tile_x0, local_y, local_x, HALO, h, w);
            let p = gy * w + gx;
            let chain = select(
                oob,
                F::cast_from(0.0_f32),
                chain_at::<F>(dl_dpartials, c, gy, gx, h, w, F::cast_from(rgb_weight)),
            );
            let at = stash_offset + c * 3u32 * plane + p;
            s_part[tid as usize] = quad::<F>(
                stash[at as usize] * chain,
                stash[(at + plane) as usize] * chain,
                stash[(at + 2u32 * plane) as usize] * chain,
                F::cast_from(0.0_f32),
            );
        }
    }
    sync_cube();

    #[unroll]
    for pass in 0u32..2u32 {
        let ly_b = UNIT_POS_Y + pass * BLOCK_Y;
        if ly_b < SHARED_Y {
            let row = ly_b * SHARED_X + UNIT_POS_X + HALO;
            let mut sums = s_part[row as usize] * Quad::<F>::new(gw::<F>(5u32));
            #[unroll]
            for d in 1u32..6u32 {
                sums += (s_part[(row - d) as usize] + s_part[(row + d) as usize])
                    * Quad::<F>::new(gw::<F>(comptime![5u32 - d]));
            }
            let at = (ly_b * BLOCK_X + UNIT_POS_X) as usize;
            x_conv[at] = pair::<F>(sums.extract(0usize), sums.extract(1usize));
            x_conv2[at] = sums.extract(2usize);
        }
    }
    sync_cube();

    if pix_x < w && pix_y < h {
        let at = (UNIT_POS_Y + HALO) * BLOCK_X + UNIT_POS_X;
        let mut sums = x_conv[at as usize] * Pair::<F>::new(gw::<F>(5u32));
        let mut s2 = x_conv2[at as usize] * gw::<F>(5u32);
        #[unroll]
        for d in 1u32..6u32 {
            let w_d = gw::<F>(comptime![5u32 - d]);
            let above = (at - d * BLOCK_X) as usize;
            let below = (at + d * BLOCK_X) as usize;
            sums += (x_conv[above] + x_conv[below]) * Pair::<F>::new(w_d);
            s2 += (x_conv2[above] + x_conv2[below]) * w_d;
        }
        let s0 = sums.extract(0usize);
        let s1 = sums.extract(1usize);

        let bg_c = if composite {
            if c == 0u32 {
                F::cast_from(bg_r)
            } else if c == 1u32 {
                F::cast_from(bg_g)
            } else {
                F::cast_from(bg_b)
            }
        } else {
            F::cast_from(0.0_f32)
        };
        let pix_idx = ((pix_y * w + pix_x) * cn + c) as usize;
        let p1 = pred[pix_idx];
        let (gt_c, gt_a) = read_gt::<F>(gt_packed, c, pix_y, pix_x, false, w);
        let gt_eff = if composite {
            gt_c + (F::cast_from(1.0_f32) - gt_a) * bg_c
        } else {
            gt_c
        };
        let ssim_grad = s0 + (F::cast_from(2.0_f32) * p1) * s1 + gt_eff * s2;
        let diff = p1 - gt_eff;
        let zero = F::cast_from(0.0_f32);
        let l1_sign = if diff > zero {
            F::cast_from(1.0_f32)
        } else if diff < zero {
            F::cast_from(-1.0_f32)
        } else {
            zero
        };
        let mut chain_centre = chain_at::<F>(
            dl_dpartials,
            c,
            pix_y,
            pix_x,
            h,
            w,
            F::cast_from(rgb_weight),
        );
        if mask {
            if window_mask {
                chain_centre = chain_centre
                    * select(
                        gt_a > F::cast_from(0.4_f32),
                        F::cast_from(1.0_f32),
                        F::cast_from(0.0_f32),
                    );
            } else {
                chain_centre = chain_centre * gt_a;
            }
        }
        let mut g = F::cast_from(ssim_weight) * ssim_grad
            + F::cast_from(l1_weight) * l1_sign * chain_centre;
        if detail_row > 0u32 {
            g += detail_gradient_at::<F>(
                pred,
                gt_packed,
                dl_dpartials,
                c,
                pix_y,
                pix_x,
                h,
                w,
                cn,
                F::cast_from(detail_weight),
                detail_row,
                mask,
            );
        }
        dl_dpred[pix_idx] = g;
    }
}

/// Decode `gt_packed` to `[H, W, 3]` f32 RGB. Comptime `composite` gates
/// the `gt + (1 - gt.a) * bg` math; callers pass false when the source
/// has no real alpha or when `bg == 0`. Used by the LPIPS path.
#[cube(launch, launch_unchecked)]
pub fn unpack_gt_rgb_kernel<F: Float>(
    gt_packed: &Tensor<u32>,
    out: &mut Tensor<F>,
    h: u32,
    w: u32,
    bg_r: f32,
    bg_g: f32,
    bg_b: f32,
    #[comptime] composite: bool,
) {
    let pix_y = CUBE_POS_Y * BLOCK_Y + UNIT_POS_Y;
    let pix_x = CUBE_POS_X * BLOCK_X + UNIT_POS_X;
    if pix_x >= w || pix_y >= h {
        terminate!();
    }
    let val = gt_packed[(pix_y * w + pix_x) as usize];
    let mut r = f32::cast_from(val & 0xffu32) * INV_255;
    let mut g = f32::cast_from((val >> 8u32) & 0xffu32) * INV_255;
    let mut b = f32::cast_from((val >> 16u32) & 0xffu32) * INV_255;
    if composite {
        let inv_a = 1.0_f32 - f32::cast_from(val >> 24u32) * INV_255;
        r += inv_a * bg_r;
        g += inv_a * bg_g;
        b += inv_a * bg_b;
    }
    let base = ((pix_y * w + pix_x) * 3u32) as usize;
    out[base] = F::cast_from(r);
    out[base + 1] = F::cast_from(g);
    out[base + 2] = F::cast_from(b);
}

/// `[H, W]`: `weight` on kept pixels (packed alpha 128 or more), 0 on ignored and sky pixels.
#[cube(launch, launch_unchecked)]
pub fn kept_weights_kernel<F: Float>(gt_packed: &Tensor<u32>, out: &mut Tensor<F>, pixels: u32, weight: f32) {
    let i = ABSOLUTE_POS as u32;
    if i >= pixels {
        terminate!();
    }
    let kept = (gt_packed[i as usize] >> 31u32) == 1u32;
    out[i as usize] = F::cast_from(select(kept, weight, 0.0f32));
}
