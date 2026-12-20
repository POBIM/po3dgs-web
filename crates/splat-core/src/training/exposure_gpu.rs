//! Fused exposure transform and tiled parameter-gradient reduction.
use crate::gpu::create_tensor;
use burn::backend::{
    Autodiff, AutodiffBackend, Backend,
    autodiff::{
        checkpoint::{
            base::Checkpointer,
            strategy::{CheckpointStrategy, NoCheckpointing},
        },
        grads::Gradients,
        ops::{Backward, Ops, OpsKind},
    },
    tensor::FloatTensor,
};
use burn::backend::{TensorMetadata, ops::FloatTensorOps};
use burn::tensor::{DType, Shape};
use burn_cubecl::{CubeBackend, kernel::into_contiguous};

#[burn::backend::backend_extension(Cube, Autodiff, Fusion)]
pub trait ExposureOps: Backend {
    #[fusion(dtype = image, shape = image)]
    fn exposure_forward(image: FloatTensor<Self>, params: FloatTensor<Self>) -> FloatTensor<Self>;
    #[fusion(dtype = gradient, shape = gradient)]
    fn exposure_image_gradient(
        gradient: FloatTensor<Self>,
        params: FloatTensor<Self>,
    ) -> FloatTensor<Self>;
    #[fusion(dtype = params, shape = params)]
    fn exposure_params_gradient(
        image: FloatTensor<Self>,
        params: FloatTensor<Self>,
        gradient: FloatTensor<Self>,
    ) -> FloatTensor<Self>;
    /// v2: `image * v(r) * 2^EV * exp(k_c)` on RGB; `params` is `[1, 7]`, or `[1, 10]`
    /// with an RGB veil added after (version 4) when `veil` is 1. The image gradient
    /// is the same transform without the veil (`veil` 0).
    #[fusion(dtype = image, shape = image)]
    fn exposure_v2_forward(
        image: FloatTensor<Self>,
        params: FloatTensor<Self>,
        width: u32,
        cx: f32,
        cy: f32,
        inv_radius: f32,
        veil: u32,
    ) -> FloatTensor<Self>;
    #[fusion(dtype = params, shape = params)]
    fn exposure_v2_params_gradient(
        image: FloatTensor<Self>,
        params: FloatTensor<Self>,
        gradient: FloatTensor<Self>,
        width: u32,
        cx: f32,
        cy: f32,
        inv_radius: f32,
    ) -> FloatTensor<Self>;
    /// v5: spatially-varying 3D bilateral grid `[256, 12]` (8x8 spatial x 4 luma,
    /// delta-from-identity 3x4 affine RGB transform per cell).
    #[fusion(dtype = image, shape = image)]
    /// The grid spans the whole frame: the image is the `width` x `height` rectangle at
    /// (`ox`, `oy`) of a `full_width` x `full_height` frame (a training patch), or the
    /// frame itself.
    fn bilateral_grid_forward(
        image: FloatTensor<Self>,
        grid: FloatTensor<Self>,
        width: u32,
        height: u32,
        ox: u32,
        oy: u32,
        full_width: u32,
        full_height: u32,
    ) -> FloatTensor<Self>;
    #[fusion(dtype = gradient, shape = gradient)]
    fn bilateral_grid_image_gradient(
        image: FloatTensor<Self>,
        grid: FloatTensor<Self>,
        gradient: FloatTensor<Self>,
        width: u32,
        height: u32,
        ox: u32,
        oy: u32,
        full_width: u32,
        full_height: u32,
    ) -> FloatTensor<Self>;
    #[fusion(dtype = grid, shape = grid)]
    fn bilateral_grid_params_gradient(
        image: FloatTensor<Self>,
        grid: FloatTensor<Self>,
        gradient: FloatTensor<Self>,
        width: u32,
        height: u32,
        ox: u32,
        oy: u32,
        full_width: u32,
        full_height: u32,
    ) -> FloatTensor<Self>;
}

mod kernels {
    use crate::gpu::is_finite_f32;
    use burn::cubecl;
    use burn::cubecl::{cube, prelude::*};

    #[cube]
    fn finite_or_zero(x: f32) -> f32 {
        select(is_finite_f32(x), x, 0.0f32)
    }

    #[cube(launch, launch_unchecked)]
    pub fn transform(
        input: &Tensor<f32>,
        params: &Tensor<f32>,
        output: &mut Tensor<f32>,
        #[comptime] backward: bool,
    ) {
        let i = ABSOLUTE_POS as usize;
        if i < output.len() {
            let c = i % 4;
            let mut value = finite_or_zero(input[i]);
            if c < 3 {
                let gain = clamp(finite_or_zero(params[c]), -2.0f32, 2.0f32);
                value *= f32::exp(gain);
                if !backward {
                    value += clamp(finite_or_zero(params[c + 3]), -0.5f32, 0.5f32);
                }
            }
            output[i] = value;
        }
    }
    // Each group reduces 256 pixels, so all six gradients have thousands of
    // independent groups instead of a full-image broadcast reduction.
    #[cube(launch, launch_unchecked)]
    pub fn partials(
        image: &Tensor<f32>,
        params: &Tensor<f32>,
        gradient: &Tensor<f32>,
        output: &mut Tensor<f32>,
        pixels: u32,
        tiles: u32,
    ) {
        let group = CUBE_POS as u32;
        if group >= tiles * 6 {
            terminate!();
        }
        let component = group / tiles;
        let pixel = (group % tiles) * 256 + UNIT_POS;
        let channel = component % 3;
        let mut value = 0.0f32;
        if pixel < pixels {
            let i = (pixel * 4 + channel) as usize;
            value = gradient[i];
            if component < 3 {
                value *= image[i] * f32::exp(params[channel as usize]);
            }
        }
        let mut shared = Shared::<[f32]>::new_slice(256usize);
        shared[UNIT_POS as usize] = value;
        sync_cube();
        let mut stride = 128u32;
        while stride > 0 {
            if UNIT_POS < stride {
                shared[UNIT_POS as usize] += shared[(UNIT_POS + stride) as usize];
            }
            sync_cube();
            stride /= 2;
        }
        if UNIT_POS == 0 {
            output[group as usize] = shared[0];
        }
    }

    /// Squared radius of a pixel centre from the principal point, normalized.
    #[cube]
    fn radius2(pixel: u32, width: u32, cx: f32, cy: f32, inv_radius: f32) -> f32 {
        let x = ((pixel % width) as f32 + 0.5 - cx) * inv_radius;
        let y = ((pixel / width) as f32 + 0.5 - cy) * inv_radius;
        x * x + y * y
    }
    #[cube]
    fn polynomial(params: &Tensor<f32>, r2: f32) -> f32 {
        let a1 = clamp(finite_or_zero(params[4]), -4.0f32, 4.0f32);
        let a2 = clamp(finite_or_zero(params[5]), -8.0f32, 8.0f32);
        let a3 = clamp(finite_or_zero(params[6]), -8.0f32, 8.0f32);
        1.0f32 + r2 * (a1 + r2 * (a2 + r2 * a3))
    }
    /// Forward and image gradient alike: RGB scaled by v(r) 2^EV exp(k_c). One invocation
    /// per pixel, so the gains are worked out once for its three colours.
    #[cube(launch, launch_unchecked)]
    pub fn transform_v2(
        input: &Tensor<f32>,
        params: &Tensor<f32>,
        output: &mut Tensor<f32>,
        pixels: u32,
        width: u32,
        cx: f32,
        cy: f32,
        inv_radius: f32,
        veil: u32,
    ) {
        let pixel = ABSOLUTE_POS as u32;
        if pixel >= pixels {
            terminate!();
        }
        let base = (pixel * 4) as usize;
        let r2 = radius2(pixel, width, cx, cy, inv_radius);
        let v = clamp(polynomial(params, r2), 0.05f32, 8.0f32);
        let ev = clamp(finite_or_zero(params[0]), -4.0f32, 4.0f32);
        #[unroll]
        for c in 0..3usize {
            let gain = clamp(finite_or_zero(params[1 + c]), -1.5f32, 1.5f32);
            let mut value = finite_or_zero(input[base + c]) * (v * f32::exp(ev * 0.6931472f32 + gain));
            if veil == 1 {
                value += clamp(finite_or_zero(params[7 + c]), -0.5f32, 0.5f32);
            }
            output[base + c] = value;
        }
        output[base + 3] = finite_or_zero(input[base + 3]);
    }
    /// One group per 256 pixels sums all `components` of their parameter gradient: seven (EV,
    /// three gains, three vignette terms) or ten (and the RGB veil). `output` is
    /// `[components, tiles]`.
    #[cube(launch, launch_unchecked)]
    pub fn partials_v2(
        image: &Tensor<f32>,
        params: &Tensor<f32>,
        gradient: &Tensor<f32>,
        output: &mut Tensor<f32>,
        pixels: u32,
        tiles: u32,
        width: u32,
        cx: f32,
        cy: f32,
        inv_radius: f32,
        #[comptime] components: usize,
    ) {
        let tile = CUBE_POS as u32;
        if tile >= tiles {
            terminate!();
        }
        let pixel = tile * 256 + UNIT_POS;
        let at = UNIT_POS as usize;
        // Row `c` of the shared sums holds component `c` of the group's 256 pixels.
        let mut shared = Shared::<[f32]>::new_slice(comptime![components * 256]);
        let mut log_sum = 0.0f32;
        let mut v_sum = 0.0f32;
        let mut r2 = 0.0f32;
        if pixel < pixels {
            r2 = radius2(pixel, width, cx, cy, inv_radius);
            let raw = polynomial(params, r2);
            let v = clamp(raw, 0.05f32, 8.0f32);
            let ev = clamp(finite_or_zero(params[0]), -4.0f32, 4.0f32) * 0.6931472f32;
            let base = (pixel * 4) as usize;
            #[unroll]
            for c in 0usize..3usize {
                // d out_c / d(log gain) and d out_c / d v, each times the upstream gradient.
                let g = finite_or_zero(gradient[base + c]);
                let gain = clamp(finite_or_zero(params[1 + c]), -1.5f32, 1.5f32);
                let unscaled = g * finite_or_zero(image[base + c]) * f32::exp(ev + gain);
                log_sum += unscaled * v;
                v_sum += unscaled;
                shared[(1usize + c) * 256usize + at] = finite_or_zero(unscaled * v);
                if comptime![components > 7] {
                    shared[(7usize + c) * 256usize + at] = g;
                }
            }
            // A clamped vignette does not move with its polynomial.
            if raw <= 0.05f32 || raw >= 8.0f32 {
                v_sum = 0.0f32;
            }
        } else {
            #[unroll]
            for c in 0usize..3usize {
                shared[(1usize + c) * 256usize + at] = 0.0f32;
                if comptime![components > 7] {
                    shared[(7usize + c) * 256usize + at] = 0.0f32;
                }
            }
        }
        shared[at] = finite_or_zero(log_sum * 0.6931472f32);
        shared[1024usize + at] = finite_or_zero(v_sum * r2);
        shared[1280usize + at] = finite_or_zero(v_sum * (r2 * r2));
        shared[1536usize + at] = finite_or_zero(v_sum * (r2 * r2 * r2));
        sync_cube();
        #[unroll]
        for level in 0..8u32 {
            let stride = 128u32 >> level;
            if UNIT_POS < stride {
                #[unroll]
                for c in 0usize..components {
                    let row = c * 256usize + at;
                    let other = shared[row + stride as usize];
                    shared[row] += other;
                }
            }
            sync_cube();
        }
        if UNIT_POS == 0 {
            #[unroll]
            for c in 0usize..components {
                output[c * tiles as usize + tile as usize] = shared[c * 256usize];
            }
        }
    }

    // ---- Exposure v5: 8x8x4 (256 cells x 12 params) 3D bilateral grid ----
    // Grid layout: cell = ((cy * 8 + cx) * 4 + cl), element = cell * 12 + j.
    // Stored as delta from identity so zero grid is an exact pass-through.

    #[cube]
    fn bg_cell_base(cx: u32, cy: u32, cl: u32) -> u32 {
        (((cy * 8u32 + cx) * 4u32) + cl) * 12u32
    }

    #[cube]
    fn bg_trilerp(
        grid: &Tensor<f32>,
        x0: u32,
        y0: u32,
        l0: u32,
        fx: f32,
        fy: f32,
        fl: f32,
        j: u32,
    ) -> f32 {
        let wx0 = 1.0f32 - fx;
        let wy0 = 1.0f32 - fy;
        let wl0 = 1.0f32 - fl;
        let c000 = grid[(bg_cell_base(x0, y0, l0) + j) as usize];
        let c100 = grid[(bg_cell_base(x0 + 1u32, y0, l0) + j) as usize];
        let c010 = grid[(bg_cell_base(x0, y0 + 1u32, l0) + j) as usize];
        let c110 = grid[(bg_cell_base(x0 + 1u32, y0 + 1u32, l0) + j) as usize];
        let c001 = grid[(bg_cell_base(x0, y0, l0 + 1u32) + j) as usize];
        let c101 = grid[(bg_cell_base(x0 + 1u32, y0, l0 + 1u32) + j) as usize];
        let c011 = grid[(bg_cell_base(x0, y0 + 1u32, l0 + 1u32) + j) as usize];
        let c111 = grid[(bg_cell_base(x0 + 1u32, y0 + 1u32, l0 + 1u32) + j) as usize];
        let v0 = wy0 * (wx0 * c000 + fx * c100) + fy * (wx0 * c010 + fx * c110);
        let v1 = wy0 * (wx0 * c001 + fx * c101) + fy * (wx0 * c011 + fx * c111);
        wl0 * v0 + fl * v1
    }

    #[cube]
    fn bg_trilerp_dl(
        grid: &Tensor<f32>,
        x0: u32,
        y0: u32,
        l0: u32,
        fx: f32,
        fy: f32,
        j: u32,
    ) -> f32 {
        let wx0 = 1.0f32 - fx;
        let wy0 = 1.0f32 - fy;
        let c000 = grid[(bg_cell_base(x0, y0, l0) + j) as usize];
        let c100 = grid[(bg_cell_base(x0 + 1u32, y0, l0) + j) as usize];
        let c010 = grid[(bg_cell_base(x0, y0 + 1u32, l0) + j) as usize];
        let c110 = grid[(bg_cell_base(x0 + 1u32, y0 + 1u32, l0) + j) as usize];
        let c001 = grid[(bg_cell_base(x0, y0, l0 + 1u32) + j) as usize];
        let c101 = grid[(bg_cell_base(x0 + 1u32, y0, l0 + 1u32) + j) as usize];
        let c011 = grid[(bg_cell_base(x0, y0 + 1u32, l0 + 1u32) + j) as usize];
        let c111 = grid[(bg_cell_base(x0 + 1u32, y0 + 1u32, l0 + 1u32) + j) as usize];
        let v0 = wy0 * (wx0 * c000 + fx * c100) + fy * (wx0 * c010 + fx * c110);
        let v1 = wy0 * (wx0 * c001 + fx * c101) + fy * (wx0 * c011 + fx * c111);
        (v1 - v0) * 3.0f32
    }

    #[cube(launch, launch_unchecked)]
    pub fn bgrid_forward(
        image: &Tensor<f32>,
        grid: &Tensor<f32>,
        output: &mut Tensor<f32>,
        width: u32,
        height: u32,
        ox: u32,
        oy: u32,
        full_width: u32,
        full_height: u32,
    ) {
        let pixel = ABSOLUTE_POS as u32;
        let pixels = width * height;
        if pixel >= pixels {
            terminate!();
        }
        let base = (pixel * 4u32) as usize;
        let r = image[base];
        let g = image[base + 1];
        let b = image[base + 2];
        let a = image[base + 3];

        let px = pixel % width + ox;
        let py = pixel / width + oy;
        let inv_w = 1.0f32 / max(full_width - 1u32, 1u32) as f32;
        let inv_h = 1.0f32 / max(full_height - 1u32, 1u32) as f32;
        let gx = clamp(px as f32 * inv_w * 7.0f32, 0.0f32, 7.0f32);
        let gy = clamp(py as f32 * inv_h * 7.0f32, 0.0f32, 7.0f32);
        let lum = clamp(0.299f32 * r + 0.587f32 * g + 0.114f32 * b, 0.0f32, 1.0f32);
        let gl = lum * 3.0f32;

        let x0 = min(f32::floor(gx) as u32, 6u32);
        let y0 = min(f32::floor(gy) as u32, 6u32);
        let l0 = min(f32::floor(gl) as u32, 2u32);
        let fx = gx - x0 as f32;
        let fy = gy - y0 as f32;
        let fl = gl - l0 as f32;

        let d0 = bg_trilerp(grid, x0, y0, l0, fx, fy, fl, 0u32);
        let d1 = bg_trilerp(grid, x0, y0, l0, fx, fy, fl, 1u32);
        let d2 = bg_trilerp(grid, x0, y0, l0, fx, fy, fl, 2u32);
        let d3 = bg_trilerp(grid, x0, y0, l0, fx, fy, fl, 3u32);
        let d4 = bg_trilerp(grid, x0, y0, l0, fx, fy, fl, 4u32);
        let d5 = bg_trilerp(grid, x0, y0, l0, fx, fy, fl, 5u32);
        let d6 = bg_trilerp(grid, x0, y0, l0, fx, fy, fl, 6u32);
        let d7 = bg_trilerp(grid, x0, y0, l0, fx, fy, fl, 7u32);
        let d8 = bg_trilerp(grid, x0, y0, l0, fx, fy, fl, 8u32);
        let d9 = bg_trilerp(grid, x0, y0, l0, fx, fy, fl, 9u32);
        let d10 = bg_trilerp(grid, x0, y0, l0, fx, fy, fl, 10u32);
        let d11 = bg_trilerp(grid, x0, y0, l0, fx, fy, fl, 11u32);

        output[base] = r + d0 * r + d1 * g + d2 * b + d3;
        output[base + 1] = g + d4 * r + d5 * g + d6 * b + d7;
        output[base + 2] = b + d8 * r + d9 * g + d10 * b + d11;
        output[base + 3] = a;
    }

    #[cube(launch, launch_unchecked)]
    pub fn bgrid_image_grad(
        image: &Tensor<f32>,
        grid: &Tensor<f32>,
        gradient: &Tensor<f32>,
        output: &mut Tensor<f32>,
        width: u32,
        height: u32,
        ox: u32,
        oy: u32,
        full_width: u32,
        full_height: u32,
    ) {
        let pixel = ABSOLUTE_POS as u32;
        let pixels = width * height;
        if pixel >= pixels {
            terminate!();
        }
        let base = (pixel * 4u32) as usize;
        let r = image[base];
        let g = image[base + 1];
        let b = image[base + 2];
        let gr = gradient[base];
        let gg = gradient[base + 1];
        let gb = gradient[base + 2];
        let ga = gradient[base + 3];

        let px = pixel % width + ox;
        let py = pixel / width + oy;
        let inv_w = 1.0f32 / max(full_width - 1u32, 1u32) as f32;
        let inv_h = 1.0f32 / max(full_height - 1u32, 1u32) as f32;
        let gx = clamp(px as f32 * inv_w * 7.0f32, 0.0f32, 7.0f32);
        let gy = clamp(py as f32 * inv_h * 7.0f32, 0.0f32, 7.0f32);
        let lum_raw = 0.299f32 * r + 0.587f32 * g + 0.114f32 * b;
        let lum = clamp(lum_raw, 0.0f32, 1.0f32);
        let gl = lum * 3.0f32;

        let x0 = min(f32::floor(gx) as u32, 6u32);
        let y0 = min(f32::floor(gy) as u32, 6u32);
        let l0 = min(f32::floor(gl) as u32, 2u32);
        let fx = gx - x0 as f32;
        let fy = gy - y0 as f32;
        let fl = gl - l0 as f32;

        let d0 = bg_trilerp(grid, x0, y0, l0, fx, fy, fl, 0u32);
        let d1 = bg_trilerp(grid, x0, y0, l0, fx, fy, fl, 1u32);
        let d2 = bg_trilerp(grid, x0, y0, l0, fx, fy, fl, 2u32);
        let d4 = bg_trilerp(grid, x0, y0, l0, fx, fy, fl, 4u32);
        let d5 = bg_trilerp(grid, x0, y0, l0, fx, fy, fl, 5u32);
        let d6 = bg_trilerp(grid, x0, y0, l0, fx, fy, fl, 6u32);
        let d8 = bg_trilerp(grid, x0, y0, l0, fx, fy, fl, 8u32);
        let d9 = bg_trilerp(grid, x0, y0, l0, fx, fy, fl, 9u32);
        let d10 = bg_trilerp(grid, x0, y0, l0, fx, fy, fl, 10u32);

        let mut dr = gr * (1.0f32 + d0) + gg * d4 + gb * d8;
        let mut dg = gr * d1 + gg * (1.0f32 + d5) + gb * d9;
        let mut db = gr * d2 + gg * d6 + gb * (1.0f32 + d10);

        if lum_raw > 0.0f32 && lum_raw < 1.0f32 {
            let dl0 = bg_trilerp_dl(grid, x0, y0, l0, fx, fy, 0u32);
            let dl1 = bg_trilerp_dl(grid, x0, y0, l0, fx, fy, 1u32);
            let dl2 = bg_trilerp_dl(grid, x0, y0, l0, fx, fy, 2u32);
            let dl3 = bg_trilerp_dl(grid, x0, y0, l0, fx, fy, 3u32);
            let dl4 = bg_trilerp_dl(grid, x0, y0, l0, fx, fy, 4u32);
            let dl5 = bg_trilerp_dl(grid, x0, y0, l0, fx, fy, 5u32);
            let dl6 = bg_trilerp_dl(grid, x0, y0, l0, fx, fy, 6u32);
            let dl7 = bg_trilerp_dl(grid, x0, y0, l0, fx, fy, 7u32);
            let dl8 = bg_trilerp_dl(grid, x0, y0, l0, fx, fy, 8u32);
            let dl9 = bg_trilerp_dl(grid, x0, y0, l0, fx, fy, 9u32);
            let dl10 = bg_trilerp_dl(grid, x0, y0, l0, fx, fy, 10u32);
            let dl11 = bg_trilerp_dl(grid, x0, y0, l0, fx, fy, 11u32);
            let d_lum = gr * (dl0 * r + dl1 * g + dl2 * b + dl3)
                + gg * (dl4 * r + dl5 * g + dl6 * b + dl7)
                + gb * (dl8 * r + dl9 * g + dl10 * b + dl11);
            dr += d_lum * 0.299f32;
            dg += d_lum * 0.587f32;
            db += d_lum * 0.114f32;
        }

        output[base] = dr;
        output[base + 1] = dg;
        output[base + 2] = db;
        output[base + 3] = ga;
    }

    // Zero-atomic exact parameter gradient: 1 workgroup (256 threads) per grid cell
    // (256 workgroups total). Each cell iterates only over its compact spatial support
    // window, accumulates all 12 components in registers, and reduces in shared memory.
    #[cube(launch, launch_unchecked)]
    pub fn bgrid_params_grad(
        image: &Tensor<f32>,
        gradient: &Tensor<f32>,
        output: &mut Tensor<f32>,
        width: u32,
        height: u32,
        ox: u32,
        oy: u32,
        full_width: u32,
        full_height: u32,
    ) {
        let cell = CUBE_POS as u32;
        if cell >= 256u32 {
            terminate!();
        }
        let cl = cell % 4u32;
        let sp = cell / 4u32;
        let cx = sp % 8u32;
        let cy = sp / 8u32;

        let wm1 = max(full_width - 1u32, 1u32) as f32;
        let hm1 = max(full_height - 1u32, 1u32) as f32;
        let inv_w = 1.0f32 / wm1;
        let inv_h = 1.0f32 / hm1;

        let x_start = if cx == 0u32 {
            0u32
        } else {
            f32::floor(((cx - 1u32) as f32) * wm1 / 7.0f32) as u32
        };
        let x_end = if cx >= 7u32 {
            full_width - 1u32
        } else {
            min(f32::ceil(((cx + 1u32) as f32) * wm1 / 7.0f32) as u32, full_width - 1u32)
        };
        let y_start = if cy == 0u32 {
            0u32
        } else {
            f32::floor(((cy - 1u32) as f32) * hm1 / 7.0f32) as u32
        };
        let y_end = if cy >= 7u32 {
            full_height - 1u32
        } else {
            min(f32::ceil(((cy + 1u32) as f32) * hm1 / 7.0f32) as u32, full_height - 1u32)
        };
        // The cell's support in frame pixels, clipped to this image's rectangle.
        let x_lo = max(x_start, ox);
        let x_hi = min(x_end, ox + width - 1u32);
        let y_lo = max(y_start, oy);
        let y_hi = min(y_end, oy + height - 1u32);
        let bw = if x_hi >= x_lo { x_hi - x_lo + 1u32 } else { 0u32 };
        let bh = if y_hi >= y_lo { y_hi - y_lo + 1u32 } else { 0u32 };
        let total = bw * bh;

        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        let mut a4 = 0.0f32;
        let mut a5 = 0.0f32;
        let mut a6 = 0.0f32;
        let mut a7 = 0.0f32;
        let mut a8 = 0.0f32;
        let mut a9 = 0.0f32;
        let mut a10 = 0.0f32;
        let mut a11 = 0.0f32;

        let cxf = cx as f32;
        let cyf = cy as f32;
        let clf = cl as f32;

        let mut idx = UNIT_POS;
        while idx < total {
            let px = x_lo + (idx % bw);
            let py = y_lo + (idx / bw);
            let gx = clamp(px as f32 * inv_w * 7.0f32, 0.0f32, 7.0f32);
            let gy = clamp(py as f32 * inv_h * 7.0f32, 0.0f32, 7.0f32);
            let wx = max(0.0f32, 1.0f32 - f32::abs(gx - cxf));
            let wy = max(0.0f32, 1.0f32 - f32::abs(gy - cyf));
            let wxy = wx * wy;
            if wxy > 0.0f32 {
                let base = (((py - oy) * width + (px - ox)) * 4u32) as usize;
                let r = finite_or_zero(image[base]);
                let g = finite_or_zero(image[base + 1]);
                let b = finite_or_zero(image[base + 2]);
                let lum = clamp(0.299f32 * r + 0.587f32 * g + 0.114f32 * b, 0.0f32, 1.0f32);
                let wl = max(0.0f32, 1.0f32 - f32::abs(lum * 3.0f32 - clf));
                let w = wxy * wl;
                if w > 0.0f32 {
                    let gr = finite_or_zero(gradient[base]) * w;
                    let gg = finite_or_zero(gradient[base + 1]) * w;
                    let gb = finite_or_zero(gradient[base + 2]) * w;
                    a0 += gr * r;
                    a1 += gr * g;
                    a2 += gr * b;
                    a3 += gr;
                    a4 += gg * r;
                    a5 += gg * g;
                    a6 += gg * b;
                    a7 += gg;
                    a8 += gb * r;
                    a9 += gb * g;
                    a10 += gb * b;
                    a11 += gb;
                }
            }
            idx += 256u32;
        }

        let mut shared = Shared::<[f32]>::new_slice(256usize);
        let out_base = (cell * 12u32) as usize;
        // Reduce each of the 12 affine components across the 256 threads in shared memory.
        for comp in 0u32..12u32 {
            let val = if comp == 0u32 {
                a0
            } else if comp == 1u32 {
                a1
            } else if comp == 2u32 {
                a2
            } else if comp == 3u32 {
                a3
            } else if comp == 4u32 {
                a4
            } else if comp == 5u32 {
                a5
            } else if comp == 6u32 {
                a6
            } else if comp == 7u32 {
                a7
            } else if comp == 8u32 {
                a8
            } else if comp == 9u32 {
                a9
            } else if comp == 10u32 {
                a10
            } else {
                a11
            };
            shared[UNIT_POS as usize] = val;
            sync_cube();
            let mut stride = 128u32;
            while stride > 0u32 {
                if UNIT_POS < stride {
                    shared[UNIT_POS as usize] += shared[(UNIT_POS + stride) as usize];
                }
                sync_cube();
                stride /= 2u32;
            }
            if UNIT_POS == 0u32 {
                output[out_base + comp as usize] = shared[0];
            }
            sync_cube();
        }
    }
}

impl ExposureOps for CubeBackend {
    fn exposure_forward(image: FloatTensor<Self>, params: FloatTensor<Self>) -> FloatTensor<Self> {
        transform(image, params, false)
    }
    fn exposure_image_gradient(
        gradient: FloatTensor<Self>,
        params: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        transform(gradient, params, true)
    }
    fn exposure_params_gradient(
        image: FloatTensor<Self>,
        params: FloatTensor<Self>,
        gradient: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        use burn::cubecl::{calculate_cube_count_elemwise, prelude::CubeDim};
        let image = into_contiguous(image);
        let params = into_contiguous(params);
        let gradient = into_contiguous(gradient);
        let pixels = (image.shape().num_elements() / 4) as u32;
        let tiles = pixels.div_ceil(256);
        let partials = create_tensor([6, tiles as usize], &image.device, DType::F32);
        crate::gpu::launch_kernel!(kernels::partials, [],
            &image.client,
            calculate_cube_count_elemwise(
                &image.client,
                tiles as usize * 6 * 256,
                CubeDim::new_1d(256),
            ),
            CubeDim::new_1d(256),
            image.clone().into_tensor_arg(),
            params.into_tensor_arg(),
            gradient.into_tensor_arg(),
            partials.clone().into_tensor_arg(),
            pixels,
            tiles,
        );
        Self::float_reshape(Self::float_sum_dim(partials, 1), Shape::new([2, 3]))
    }
    fn exposure_v2_forward(
        image: FloatTensor<Self>,
        params: FloatTensor<Self>,
        width: u32,
        cx: f32,
        cy: f32,
        inv_radius: f32,
        veil: u32,
    ) -> FloatTensor<Self> {
        use burn::cubecl::{calculate_cube_count_elemwise, prelude::CubeDim};
        let input = into_contiguous(image);
        let params = into_contiguous(params);
        let shape = input.shape();
        assert_eq!(shape.as_slice().len(), 3);
        assert_eq!(shape.as_slice()[2], 4);
        assert_eq!(shape.as_slice()[1] as u32, width);
        assert!(params.shape().as_slice() == [1, 7] || params.shape().as_slice() == [1, 10]);
        let veil = u32::from(veil == 1 && params.shape().as_slice()[1] == 10);
        let out = create_tensor(
            [shape.as_slice()[0], shape.as_slice()[1], 4],
            &input.device,
            DType::F32,
        );
        crate::gpu::launch_kernel!(kernels::transform_v2, [],
            &input.client,
            calculate_cube_count_elemwise(&input.client, shape.num_elements() / 4, CubeDim::new_1d(256)),
            CubeDim::new_1d(256),
            input.clone().into_tensor_arg(),
            params.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            (shape.num_elements() / 4) as u32,
            width,
            cx,
            cy,
            inv_radius,
            veil,
        );
        out
    }
    fn exposure_v2_params_gradient(
        image: FloatTensor<Self>,
        params: FloatTensor<Self>,
        gradient: FloatTensor<Self>,
        width: u32,
        cx: f32,
        cy: f32,
        inv_radius: f32,
    ) -> FloatTensor<Self> {
        use burn::cubecl::{calculate_cube_count_elemwise, prelude::CubeDim};
        let image = into_contiguous(image);
        let params = into_contiguous(params);
        let gradient = into_contiguous(gradient);
        let pixels = (image.shape().num_elements() / 4) as u32;
        let tiles = pixels.div_ceil(256);
        let components = params.shape().as_slice()[1];
        let partials = create_tensor([components, tiles as usize], &image.device, DType::F32);
        crate::gpu::launch_kernel!(kernels::partials_v2, [],
            &image.client,
            calculate_cube_count_elemwise(
                &image.client,
                tiles as usize * 256,
                CubeDim::new_1d(256),
            ),
            CubeDim::new_1d(256),
            image.clone().into_tensor_arg(),
            params.into_tensor_arg(),
            gradient.into_tensor_arg(),
            partials.clone().into_tensor_arg(),
            pixels,
            tiles,
            width,
            cx,
            cy,
            inv_radius,
            components,
        );
        Self::float_reshape(Self::float_sum_dim(partials, 1), Shape::new([1, components]))
    }
    fn bilateral_grid_forward(
        image: FloatTensor<Self>,
        grid: FloatTensor<Self>,
        width: u32,
        height: u32,
        ox: u32,
        oy: u32,
        full_width: u32,
        full_height: u32,
    ) -> FloatTensor<Self> {
        use burn::cubecl::{calculate_cube_count_elemwise, prelude::CubeDim};
        let image = into_contiguous(image);
        let grid = into_contiguous(grid);
        assert_eq!(image.shape().as_slice(), &[height as usize, width as usize, 4]);
        assert!(ox + width <= full_width && oy + height <= full_height, "image outside its frame");
        assert_eq!(grid.shape().as_slice(), &[256, 12]);
        let out = create_tensor([height as usize, width as usize, 4], &image.device, DType::F32);
        let pixels = (width as usize) * (height as usize);
        crate::gpu::launch_kernel!(kernels::bgrid_forward, [],
            &image.client,
            calculate_cube_count_elemwise(&image.client, pixels, CubeDim::new_1d(256)),
            CubeDim::new_1d(256),
            image.clone().into_tensor_arg(),
            grid.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            width,
            height,
            ox,
            oy,
            full_width,
            full_height,
        );
        out
    }
    fn bilateral_grid_image_gradient(
        image: FloatTensor<Self>,
        grid: FloatTensor<Self>,
        gradient: FloatTensor<Self>,
        width: u32,
        height: u32,
        ox: u32,
        oy: u32,
        full_width: u32,
        full_height: u32,
    ) -> FloatTensor<Self> {
        use burn::cubecl::{calculate_cube_count_elemwise, prelude::CubeDim};
        let image = into_contiguous(image);
        let grid = into_contiguous(grid);
        let gradient = into_contiguous(gradient);
        let out = create_tensor([height as usize, width as usize, 4], &image.device, DType::F32);
        let pixels = (width as usize) * (height as usize);
        crate::gpu::launch_kernel!(kernels::bgrid_image_grad, [],
            &image.client,
            calculate_cube_count_elemwise(&image.client, pixels, CubeDim::new_1d(256)),
            CubeDim::new_1d(256),
            image.clone().into_tensor_arg(),
            grid.into_tensor_arg(),
            gradient.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            width,
            height,
            ox,
            oy,
            full_width,
            full_height,
        );
        out
    }
    fn bilateral_grid_params_gradient(
        image: FloatTensor<Self>,
        _grid: FloatTensor<Self>,
        gradient: FloatTensor<Self>,
        width: u32,
        height: u32,
        ox: u32,
        oy: u32,
        full_width: u32,
        full_height: u32,
    ) -> FloatTensor<Self> {
        use burn::cubecl::{CubeCount, prelude::CubeDim};
        let image = into_contiguous(image);
        let gradient = into_contiguous(gradient);
        let out = create_tensor([256, 12], &image.device, DType::F32);
        crate::gpu::launch_kernel!(kernels::bgrid_params_grad, [],
            &image.client,
            CubeCount::Static(256, 1, 1),
            CubeDim::new_1d(256),
            image.clone().into_tensor_arg(),
            gradient.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            width,
            height,
            ox,
            oy,
            full_width,
            full_height,
        );
        out
    }
}
fn transform(
    input: burn_cubecl::tensor::CubeTensor,
    params: burn_cubecl::tensor::CubeTensor,
    backward: bool,
) -> burn_cubecl::tensor::CubeTensor {
    use burn::cubecl::{calculate_cube_count_elemwise, prelude::CubeDim};
    let input = into_contiguous(input);
    let params = into_contiguous(params);
    let shape = input.shape();
    assert_eq!(shape.as_slice().len(), 3);
    assert_eq!(shape.as_slice()[2], 4);
    assert_eq!(params.shape().as_slice(), [2, 3]);
    let out = create_tensor(
        [shape.as_slice()[0], shape.as_slice()[1], 4],
        &input.device,
        DType::F32,
    );
    crate::gpu::launch_kernel!(kernels::transform, [],
        &input.client,
        calculate_cube_count_elemwise(&input.client, shape.num_elements(), CubeDim::new_1d(256)),
        CubeDim::new_1d(256),
        input.clone().into_tensor_arg(),
        params.into_tensor_arg(),
        out.clone().into_tensor_arg(),
        backward,
    );
    out
}

#[derive(Debug)]
struct ExposureBackward;
#[derive(Debug, Clone)]
struct State<B: Backend> {
    image: FloatTensor<B>,
    params: FloatTensor<B>,
}
impl<B: ExposureOps> Backward<B, 2> for ExposureBackward {
    type State = State<B>;
    fn backward(self, ops: Ops<Self::State, 2>, grads: &mut Gradients, _: &mut Checkpointer) {
        let gradient = grads.consume::<B>(&ops.node);
        let [image, params] = ops.parents;
        if let Some(node) = params {
            grads.register::<B>(
                node.id,
                B::exposure_params_gradient(
                    ops.state.image,
                    ops.state.params.clone(),
                    gradient.clone(),
                ),
            );
        }
        if let Some(node) = image {
            grads.register::<B>(
                node.id,
                B::exposure_image_gradient(gradient, ops.state.params),
            );
        }
    }
}
#[derive(Debug)]
struct ExposureV2Backward;
#[derive(Debug, Clone)]
struct StateV2<B: Backend> {
    image: FloatTensor<B>,
    params: FloatTensor<B>,
    geometry: (u32, f32, f32, f32),
}
impl<B: ExposureOps> Backward<B, 2> for ExposureV2Backward {
    type State = StateV2<B>;
    fn backward(self, ops: Ops<Self::State, 2>, grads: &mut Gradients, _: &mut Checkpointer) {
        let gradient = grads.consume::<B>(&ops.node);
        let [image, params] = ops.parents;
        let (width, cx, cy, inv_radius) = ops.state.geometry;
        if let Some(node) = params {
            grads.register::<B>(
                node.id,
                B::exposure_v2_params_gradient(
                    ops.state.image,
                    ops.state.params.clone(),
                    gradient.clone(),
                    width,
                    cx,
                    cy,
                    inv_radius,
                ),
            );
        }
        if let Some(node) = image {
            // The transform is a per-pixel scale, so its image gradient is the
            // same transform applied to the upstream gradient.
            grads.register::<B>(
                node.id,
                B::exposure_v2_forward(gradient, ops.state.params, width, cx, cy, inv_radius, 0),
            );
        }
    }
}
#[derive(Debug)]
struct BilateralGridBackward;
#[derive(Debug, Clone)]
struct StateBGrid<B: Backend> {
    image: FloatTensor<B>,
    grid: FloatTensor<B>,
    size: (u32, u32),
    frame: [u32; 4],
}
impl<B: ExposureOps> Backward<B, 2> for BilateralGridBackward {
    type State = StateBGrid<B>;
    fn backward(self, ops: Ops<Self::State, 2>, grads: &mut Gradients, _: &mut Checkpointer) {
        let gradient = grads.consume::<B>(&ops.node);
        let [image, grid] = ops.parents;
        let (width, height) = ops.state.size;
        let [ox, oy, full_width, full_height] = ops.state.frame;
        if let Some(node) = grid {
            grads.register::<B>(
                node.id,
                B::bilateral_grid_params_gradient(
                    ops.state.image.clone(),
                    ops.state.grid.clone(),
                    gradient.clone(),
                    width,
                    height,
                    ox,
                    oy,
                    full_width,
                    full_height,
                ),
            );
        }
        if let Some(node) = image {
            grads.register::<B>(
                node.id,
                B::bilateral_grid_image_gradient(
                    ops.state.image,
                    ops.state.grid,
                    gradient,
                    width,
                    height,
                    ox,
                    oy,
                    full_width,
                    full_height,
                ),
            );
        }
    }
}
impl<B: ExposureOps, C: CheckpointStrategy> ExposureOps for Autodiff<B, C> {
    fn bilateral_grid_forward(
        image: FloatTensor<Self>,
        grid: FloatTensor<Self>,
        width: u32,
        height: u32,
        ox: u32,
        oy: u32,
        full_width: u32,
        full_height: u32,
    ) -> FloatTensor<Self> {
        let prep = BilateralGridBackward
            .prepare::<NoCheckpointing>([image.node(), grid.node()])
            .compute_bound()
            .stateful();
        let image = image.into_primitive();
        let grid = grid.into_primitive();
        let output = B::bilateral_grid_forward(
            image.clone(), grid.clone(), width, height, ox, oy, full_width, full_height,
        );
        match prep {
            OpsKind::Tracked(prep) => prep.finish(
                StateBGrid { image, grid, size: (width, height), frame: [ox, oy, full_width, full_height] },
                output,
            ),
            OpsKind::UnTracked(prep) => prep.finish(output),
        }
    }
    fn bilateral_grid_image_gradient(
        image: FloatTensor<Self>,
        grid: FloatTensor<Self>,
        gradient: FloatTensor<Self>,
        width: u32,
        height: u32,
        ox: u32,
        oy: u32,
        full_width: u32,
        full_height: u32,
    ) -> FloatTensor<Self> {
        Self::from_inner(B::bilateral_grid_image_gradient(
            image.into_primitive(),
            grid.into_primitive(),
            gradient.into_primitive(),
            width,
            height,
            ox,
            oy,
            full_width,
            full_height,
        ))
    }
    fn bilateral_grid_params_gradient(
        image: FloatTensor<Self>,
        grid: FloatTensor<Self>,
        gradient: FloatTensor<Self>,
        width: u32,
        height: u32,
        ox: u32,
        oy: u32,
        full_width: u32,
        full_height: u32,
    ) -> FloatTensor<Self> {
        Self::from_inner(B::bilateral_grid_params_gradient(
            image.into_primitive(),
            grid.into_primitive(),
            gradient.into_primitive(),
            width,
            height,
            ox,
            oy,
            full_width,
            full_height,
        ))
    }
    fn exposure_v2_forward(
        image: FloatTensor<Self>,
        params: FloatTensor<Self>,
        width: u32,
        cx: f32,
        cy: f32,
        inv_radius: f32,
        veil: u32,
    ) -> FloatTensor<Self> {
        let prep = ExposureV2Backward
            .prepare::<NoCheckpointing>([image.node(), params.node()])
            .compute_bound()
            .stateful();
        let image = image.into_primitive();
        let params = params.into_primitive();
        let output = B::exposure_v2_forward(image.clone(), params.clone(), width, cx, cy, inv_radius, veil);
        match prep {
            OpsKind::Tracked(prep) => prep.finish(
                StateV2 { image, params, geometry: (width, cx, cy, inv_radius) },
                output,
            ),
            OpsKind::UnTracked(prep) => prep.finish(output),
        }
    }
    fn exposure_v2_params_gradient(
        image: FloatTensor<Self>,
        params: FloatTensor<Self>,
        gradient: FloatTensor<Self>,
        width: u32,
        cx: f32,
        cy: f32,
        inv_radius: f32,
    ) -> FloatTensor<Self> {
        Self::from_inner(B::exposure_v2_params_gradient(
            image.into_primitive(),
            params.into_primitive(),
            gradient.into_primitive(),
            width,
            cx,
            cy,
            inv_radius,
        ))
    }
    fn exposure_forward(image: FloatTensor<Self>, params: FloatTensor<Self>) -> FloatTensor<Self> {
        let prep = ExposureBackward
            .prepare::<NoCheckpointing>([image.node(), params.node()])
            .compute_bound()
            .stateful();
        let image = image.into_primitive();
        let params = params.into_primitive();
        let output = B::exposure_forward(image.clone(), params.clone());
        match prep {
            OpsKind::Tracked(prep) => prep.finish(State { image, params }, output),
            OpsKind::UnTracked(prep) => prep.finish(output),
        }
    }
    fn exposure_image_gradient(
        gradient: FloatTensor<Self>,
        params: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        Self::from_inner(B::exposure_image_gradient(
            gradient.into_primitive(),
            params.into_primitive(),
        ))
    }
    fn exposure_params_gradient(
        image: FloatTensor<Self>,
        params: FloatTensor<Self>,
        gradient: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        Self::from_inner(B::exposure_params_gradient(
            image.into_primitive(),
            params.into_primitive(),
            gradient.into_primitive(),
        ))
    }
}
