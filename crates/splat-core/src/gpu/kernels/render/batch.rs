//! Projected splats in workgroup memory, as the rasterizers read them.
//!
//! Every pixel of a tile tests every splat of a batch, so a splat's numbers are packed into
//! vectors: one read fetches four of them, and a browser checks one index instead of four.
//! What the test needs comes first, the colour sits alone in the last vector.
use crate::gpu::{Sym3, Vec3A};
use crate::rendering::kernels::eval3d::RaySplat;
use burn::cubecl;
use burn::cubecl::prelude::*;

pub type Quad = Vector<f32, Const<4>>;

/// Vectors per splat: `[x, y, c00, c01] [c11, a] [r, g, b]`, or with rays
/// `[mean, a] [p00, p01, p02, p11] [p12, p22] [r, g, b]`.
pub const fn quads(eval3d: bool) -> u32 {
    if eval3d { 4 } else { 3 }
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
