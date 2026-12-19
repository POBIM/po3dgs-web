//! Fused kernels of the 16x16 grid balance: every step reduces the error map to its cells,
//! weighs the cells and scales the map again, in one pass over the pixels each way.
use super::grid_balance::{GRID_CELLS, GRID_N};
use burn::backend::{Backend, TensorMetadata, tensor::FloatTensor};
use burn::tensor::{DType, Shape, Tensor};
use burn_cubecl::{CubeBackend, kernel::into_contiguous};

/// The constants of the cell weights; see `grid_balance.rs`.
#[derive(Debug, Clone, Copy)]
pub struct CellRules {
    pub min_valid: f32,
    pub soft_cap: f32,
    pub solved_ratio: f32,
    pub solved_err: (f32, f32),
    pub solved_min_weight: f32,
    pub weight: (f32, f32),
    pub loss_weight: (f32, f32),
}

#[burn::backend::backend_extension(Cube, Fusion)]
pub trait GridOps: Backend {
    /// `[2, 256]`: per cell the sum of the errors `>= 0` and the number of such pixels, each
    /// over the cell's area. A cell covers the pixels of an adaptive average pool.
    #[fusion(dtype = error_map, shape = Shape::new([2, GRID_CELLS]))]
    fn grid_cells(error_map: FloatTensor<Self>) -> FloatTensor<Self>;

    /// `[4, 256]` from [`GridOps::grid_cells`] and the `[256]` prior: the mean error of the
    /// valid cells, the valid share, the growth weight and the loss weight (1 in both for an
    /// invalid cell, so nothing bleeds over a border).
    #[fusion(dtype = cells, shape = Shape::new([4, GRID_CELLS]))]
    fn grid_weights(
        cells: FloatTensor<Self>,
        prior: FloatTensor<Self>,
        loss_strength: f32,
        rules: CellRules,
    ) -> FloatTensor<Self>;

    /// The map times the bilinear growth weight of each pixel; errors below 0 stay as they are.
    #[fusion(dtype = error_map, shape = error_map)]
    fn grid_apply(error_map: FloatTensor<Self>, weights: FloatTensor<Self>) -> FloatTensor<Self>;

    /// The bilinear loss weight of each loss tile, `[1, tiles_h * tiles_w]`.
    #[fusion(dtype = weights, shape = Shape::new([1, *tiles_h as usize * *tiles_w as usize]))]
    fn grid_tiles(weights: FloatTensor<Self>, tiles_h: u32, tiles_w: u32) -> FloatTensor<Self>;
}

mod kernels {
    use burn::cubecl;
    use burn::cubecl::{cube, prelude::*};

    const N: u32 = super::GRID_N as u32;
    const CELLS: u32 = super::GRID_CELLS as u32;

    /// Sum of the group's 256 values.
    #[cube]
    fn group_sum(shared: &mut Shared<[f32]>, value: f32) -> f32 {
        let at = UNIT_POS as usize;
        shared[at] = value;
        sync_cube();
        #[unroll]
        for level in 0..8u32 {
            let stride = 128u32 >> level;
            if UNIT_POS < stride {
                shared[at] += shared[at + stride as usize];
            }
            sync_cube();
        }
        let sum = shared[0];
        sync_cube();
        sum
    }

    #[cube(launch, launch_unchecked)]
    pub fn cells(error_map: &Tensor<f32>, output: &mut Tensor<f32>, h: u32, w: u32) {
        let cell = CUBE_POS as u32;
        if cell >= CELLS {
            terminate!();
        }
        let (cy, cx) = (cell / N, cell % N);
        let (y0, x0) = (cy * h / N, cx * w / N);
        let bh = ((cy + 1) * h + (N - 1)) / N - y0;
        let bw = ((cx + 1) * w + (N - 1)) / N - x0;
        let area = bh * bw;
        let mut sum = 0.0f32;
        let mut count = 0.0f32;
        let rounds = (area + 255) / 256;
        for round in 0..rounds {
            let i = round * 256 + UNIT_POS;
            if i < area {
                let e = error_map[((y0 + i / bw) * w + x0 + i % bw) as usize];
                if e >= 0.0f32 {
                    sum += e;
                    count += 1.0f32;
                }
            }
        }
        let mut shared = Shared::<[f32]>::new_slice(256usize);
        let sum = group_sum(&mut shared, sum);
        let count = group_sum(&mut shared, count);
        if UNIT_POS == 0 {
            output[cell as usize] = sum / area as f32;
            output[(CELLS + cell) as usize] = count / area as f32;
        }
    }

    /// One group, one invocation per cell.
    #[cube(launch, launch_unchecked)]
    pub fn weights(
        cells: &Tensor<f32>,
        prior: &Tensor<f32>,
        output: &mut Tensor<f32>,
        loss_strength: f32,
        min_valid: f32,
        soft_cap: f32,
        solved_ratio: f32,
        solved_err_min: f32,
        solved_err_max: f32,
        solved_min_weight: f32,
        weight_min: f32,
        weight_max: f32,
        loss_min: f32,
        loss_max: f32,
    ) {
        let cell = UNIT_POS as usize;
        let cells_n = CELLS as usize;
        let share = cells[cells_n + cell];
        let valid = select(share > min_valid, 1.0f32, 0.0f32);
        let err = cells[cell] / max(share, 1e-4f32) * valid;
        let mut shared = Shared::<[f32]>::new_slice(256usize);
        let valid_count = max(group_sum(&mut shared, valid), 1.0f32);
        let mean_err = max(group_sum(&mut shared, err) / valid_count, 0.04f32);
        // A soft cap bounds extreme cells; cells already solved ask for less.
        let w_cap = 1.0f32 / (err / (mean_err * soft_cap) + 1.0f32);
        let solved = clamp(err / clamp(mean_err * solved_ratio, solved_err_min, solved_err_max), 0.0f32, 1.0f32);
        let w_solved = solved * solved * (1.0f32 - solved_min_weight) + solved_min_weight;
        let raw = w_cap * w_solved * prior[cell];
        let mean_w = max(group_sum(&mut shared, raw * valid) / valid_count, 0.10f32);
        let w_cell = clamp(raw / mean_w, weight_min, weight_max);
        let soft_raw = clamp((w_cell - 1.0f32) * loss_strength + 1.0f32, loss_min, loss_max);
        let soft_mean = max(group_sum(&mut shared, soft_raw * valid) / valid_count, 0.50f32);
        let soft = clamp(soft_raw / soft_mean, loss_min, loss_max);
        output[cell] = err;
        output[cells_n + cell] = share;
        output[2 * cells_n + cell] = w_cell * valid + (1.0f32 - valid);
        output[3 * cells_n + cell] = soft * valid + (1.0f32 - valid);
    }

    /// Row `row` of the cell weights at `(y, x)` of an `h` x `w` image whose corner pixels lie
    /// on the centres of the corner cells.
    #[cube]
    fn bilinear(weights: &Tensor<f32>, #[comptime] row: u32, y: u32, x: u32, h: u32, w: u32) -> f32 {
        let (dy, dx) = (max(h - 1, 1u32), max(w - 1, 1u32));
        let (ny, nx) = (y * (N - 1), x * (N - 1));
        let (y0, x0) = (ny / dy, nx / dx);
        let fy = (ny % dy) as f32 / dy as f32;
        let fx = (nx % dx) as f32 / dx as f32;
        let (y1, x1) = (min(y0 + 1, N - 1), min(x0 + 1, N - 1));
        let base = row * CELLS;
        let top = weights[(base + y0 * N + x0) as usize] * (1.0f32 - fx) + weights[(base + y0 * N + x1) as usize] * fx;
        let bottom = weights[(base + y1 * N + x0) as usize] * (1.0f32 - fx) + weights[(base + y1 * N + x1) as usize] * fx;
        top * (1.0f32 - fy) + bottom * fy
    }

    #[cube(launch, launch_unchecked)]
    pub fn apply(error_map: &Tensor<f32>, weights: &Tensor<f32>, output: &mut Tensor<f32>, h: u32, w: u32) {
        let i = ABSOLUTE_POS as u32;
        if i >= h * w {
            terminate!();
        }
        let e = error_map[i as usize];
        output[i as usize] = select(e >= 0.0f32, e * bilinear(weights, 2u32, i / w, i % w, h, w), e);
    }

    #[cube(launch, launch_unchecked)]
    pub fn tiles(weights: &Tensor<f32>, output: &mut Tensor<f32>, h: u32, w: u32) {
        let i = ABSOLUTE_POS as u32;
        if i >= h * w {
            terminate!();
        }
        output[i as usize] = bilinear(weights, 3u32, i / w, i % w, h, w);
    }
}

impl GridOps for CubeBackend {
    fn grid_cells(error_map: FloatTensor<Self>) -> FloatTensor<Self> {
        use burn::cubecl::prelude::{CubeCount, CubeDim};
        let error_map = into_contiguous(error_map);
        let [h, w] = error_map.shape().dims();
        let out = crate::gpu::create_tensor([2, GRID_CELLS], &error_map.device, DType::F32);
        let client = error_map.client.clone();
        crate::gpu::launch_kernel!(kernels::cells, [],
            &client,
            CubeCount::Static(GRID_CELLS as u32, 1, 1),
            CubeDim::new_1d(256),
            error_map.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            h as u32,
            w as u32,
        );
        out
    }

    fn grid_weights(
        cells: FloatTensor<Self>,
        prior: FloatTensor<Self>,
        loss_strength: f32,
        rules: CellRules,
    ) -> FloatTensor<Self> {
        use burn::cubecl::prelude::{CubeCount, CubeDim};
        let (cells, prior) = (into_contiguous(cells), into_contiguous(prior));
        let out = crate::gpu::create_tensor([4, GRID_CELLS], &cells.device, DType::F32);
        let client = cells.client.clone();
        crate::gpu::launch_kernel!(kernels::weights, [],
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(256),
            cells.into_tensor_arg(),
            prior.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            loss_strength,
            rules.min_valid,
            rules.soft_cap,
            rules.solved_ratio,
            rules.solved_err.0,
            rules.solved_err.1,
            rules.solved_min_weight,
            rules.weight.0,
            rules.weight.1,
            rules.loss_weight.0,
            rules.loss_weight.1,
        );
        out
    }

    fn grid_apply(error_map: FloatTensor<Self>, weights: FloatTensor<Self>) -> FloatTensor<Self> {
        use burn::cubecl::{calculate_cube_count_elemwise, prelude::CubeDim};
        let (error_map, weights) = (into_contiguous(error_map), into_contiguous(weights));
        let [h, w] = error_map.shape().dims();
        let out = crate::gpu::create_tensor([h, w], &error_map.device, DType::F32);
        let client = error_map.client.clone();
        crate::gpu::launch_kernel!(kernels::apply, [],
            &client,
            calculate_cube_count_elemwise(&client, h * w, CubeDim::new_1d(256)),
            CubeDim::new_1d(256),
            error_map.into_tensor_arg(),
            weights.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            h as u32,
            w as u32,
        );
        out
    }

    fn grid_tiles(weights: FloatTensor<Self>, tiles_h: u32, tiles_w: u32) -> FloatTensor<Self> {
        use burn::cubecl::{calculate_cube_count_elemwise, prelude::CubeDim};
        let weights = into_contiguous(weights);
        let tiles = (tiles_h * tiles_w) as usize;
        let out = crate::gpu::create_tensor([1, tiles], &weights.device, DType::F32);
        let client = weights.client.clone();
        crate::gpu::launch_kernel!(kernels::tiles, [],
            &client,
            calculate_cube_count_elemwise(&client, tiles, CubeDim::new_1d(256)),
            CubeDim::new_1d(256),
            weights.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            tiles_h,
            tiles_w,
        );
        out
    }
}

pub fn cells(error_map: Tensor<2>) -> Tensor<2> {
    Tensor::from_dispatch(<burn::backend::Dispatch as GridOps>::grid_cells(error_map.into_dispatch()))
}

pub fn weights(cells: Tensor<2>, prior: Tensor<1>, loss_strength: f32, rules: CellRules) -> Tensor<2> {
    Tensor::from_dispatch(<burn::backend::Dispatch as GridOps>::grid_weights(
        cells.into_dispatch(),
        prior.into_dispatch(),
        loss_strength,
        rules,
    ))
}

pub fn apply(error_map: Tensor<2>, weights: Tensor<2>) -> Tensor<2> {
    Tensor::from_dispatch(<burn::backend::Dispatch as GridOps>::grid_apply(
        error_map.into_dispatch(),
        weights.into_dispatch(),
    ))
}

pub fn tiles(weights: Tensor<2>, tiles_h: usize, tiles_w: usize) -> Tensor<2> {
    Tensor::from_dispatch(<burn::backend::Dispatch as GridOps>::grid_tiles(
        weights.into_dispatch(),
        tiles_h as u32,
        tiles_w as u32,
    ))
}
