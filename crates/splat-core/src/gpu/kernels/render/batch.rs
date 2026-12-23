//! Projected splats in workgroup memory, as the rasterizers read them.
//!
//! Every pixel of a tile tests every splat of a batch, so a splat's numbers are packed into
//! vectors: one read fetches four of them, and a browser checks one index instead of four.
//! What the test needs comes first, the colour sits alone in the last vector.
//!
//! Most splats cover a small part of a tile. So a tile's pixels are taken in blocks of 8x4, one
//! for every 32 threads, and each block only walks the splats that reach it ([`reach`]).
use crate::gpu::{PixelRect, Sym2, Sym3, Vec3A};
use crate::rendering::kernels::eval3d::RaySplat;
use crate::rendering::kernels::helpers::{
    ALPHA_CUTOFF_BAND, ALPHA_CUTOFF_MID, TILE_SIZE, will_primitive_contribute,
};
use burn::cubecl;
use burn::cubecl::prelude::*;

pub type Quad = Vector<f32, Const<4>>;

/// Vectors per splat: `[x, y, c00, c01] [c11, a] [r, g, b]`, or with rays
/// `[mean, a] [p00, p01, p02, p11] [p12, p22] [r, g, b]`.
pub const fn quads(eval3d: bool) -> u32 {
    if eval3d { 4 } else { 3 }
}

/// Blocks of 8x4 pixels in a tile, in Morton order as [`super::helpers::map_1d_to_2d`] has the
/// pixels: bit 0 of a block's number is bit 2 of y, bit 1 is bit 3 of x, bit 2 is bit 3 of y.
pub const BLOCKS: u32 = TILE_SIZE / 32;
/// Words of 32 splats in a batch.
pub const WORDS: u32 = TILE_SIZE / 32;
/// A list entry is the splat's compact id with, above it, a bit for each block that needs it.
pub const ID_BITS: u32 = 24;

/// Whether the entries have room for the blocks beside the ids of so many splats. Else they are
/// the ids alone, and the backward pass walks every splat of the list in every block.
pub const fn tags_blocks(splats: usize) -> bool {
    splats <= 1 << ID_BITS
}

/// The compact id in a list entry.
#[cube]
pub fn entry_id(entry: u32, #[comptime] tagged: bool) -> u32 {
    if tagged { entry & comptime![(1u32 << ID_BITS) - 1] } else { entry }
}

/// The blocks in a list entry.
#[cube]
pub fn entry_blocks(entry: u32, #[comptime] tagged: bool) -> u32 {
    if tagged { entry >> ID_BITS } else { u32::cast_from(comptime![(1u32 << BLOCKS) - 1]) }
}

/// The blocks that lie in the rectangle `x..x + w, y..y + h` of a tile.
pub const fn blocks_in(x: u32, y: u32, w: u32, h: u32) -> u32 {
    let (mut found, mut b) = (0, 0);
    while b < BLOCKS {
        let (bx, by) = (((b >> 1) & 1) * 8, (b & 1) * 4 + ((b >> 2) & 1) * 8);
        if bx < x + w && x < bx + 8 && by < y + h && y < by + 4 {
            found |= 1 << b;
        }
        b += 1;
    }
    found
}

/// A bit for each block of the tile at pixel `(x0, y0)` in which a splat may reach the alpha
/// cutoff. It may name a block too many, never one too few.
#[cube]
#[allow(clippy::too_many_arguments)]
pub fn reach(
    x: f32,
    y: f32,
    conic: Sym2,
    alpha: f32,
    x0: f32,
    y0: f32,
    #[comptime] smooth_cutoff: bool,
    #[comptime] normalized: bool,
    #[comptime] eval3d: bool,
) -> u32 {
    let lowest = comptime![if smooth_cutoff { ALPHA_CUTOFF_MID - 0.5 * ALPHA_CUTOFF_BAND } else { ALPHA_CUTOFF_MID }];
    let limit = if comptime![normalized] { f32::cast_from(4.0f32) } else { f32::ln(alpha / lowest) };
    // Between pixel centres; with rays the ellipse is only a bound, so the block's whole area.
    let inset = comptime![if eval3d { 0.0f32 } else { 0.5f32 }];
    let mut found = 0u32;
    #[unroll]
    for b in 0..BLOCKS {
        let min_x = x0 + comptime![(((b >> 1) & 1) * 8) as f32];
        let min_y = y0 + comptime![((b & 1) * 4 + ((b >> 2) & 1) * 8) as f32];
        let rect = PixelRect {
            min_x: min_x + inset,
            min_y: min_y + inset,
            max_x: min_x + (8.0f32 - inset),
            max_y: min_y + (4.0f32 - inset),
        };
        // The margin is for rounding.
        if will_primitive_contribute(rect, x, y, conic, limit * 1.001f32 + 0.01f32) {
            found |= comptime![1u32 << b];
        }
    }
    found
}

#[cube]
fn quad(a: f32, b: f32, c: f32, d: f32) -> Quad {
    let mut v = Quad::empty();
    v.insert(0usize, a);
    v.insert(1usize, b);
    v.insert(2usize, c);
    v.insert(3usize, d);
    v
}

/// Copies projected splat `gid` to `slot` of the batch.
#[cube]
pub fn load(batch: &mut Shared<[Quad]>, projected: &Tensor<f32>, slot: u32, gid: u32, #[comptime] eval3d: bool) {
    let dst = (slot * comptime![quads(eval3d)]) as usize;
    let src = (gid * comptime![if eval3d { 18u32 } else { 9u32 }]) as usize;
    let alpha = projected[src + 5];
    let colour = quad(projected[src + 6], projected[src + 7], projected[src + 8], 0.0f32);
    if comptime![eval3d] {
        batch[dst] = quad(projected[src + 9], projected[src + 10], projected[src + 11], alpha);
        batch[dst + 1] = quad(projected[src + 12], projected[src + 13], projected[src + 14], projected[src + 15]);
        batch[dst + 2] = quad(projected[src + 16], projected[src + 17], 0.0f32, 0.0f32);
        batch[dst + 3] = colour;
    } else {
        batch[dst] = quad(projected[src], projected[src + 1], projected[src + 2], projected[src + 3]);
        batch[dst + 1] = quad(projected[src + 4], alpha, 0.0f32, 0.0f32);
        batch[dst + 2] = colour;
    }
}

/// The ray form of a splat from its first three vectors (its mean holds no alpha).
#[cube]
pub fn ray_splat(a: Quad, b: Quad, c: Quad) -> RaySplat {
    RaySplat {
        mean: Vec3A::new(a.extract(0usize), a.extract(1usize), a.extract(2usize)),
        precision: Sym3 {
            c00: b.extract(0usize),
            c01: b.extract(1usize),
            c02: b.extract(2usize),
            c11: b.extract(3usize),
            c12: c.extract(0usize),
            c22: c.extract(1usize),
        },
    }
}
