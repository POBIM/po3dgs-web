//! Adam step that reads the rasterizer's compact gradients directly.
//!
//! The backward pass writes gradients for visible splats only, with a zero row
//! in front (`compact_from_global` points culled splats at it). Expanding them
//! to `[N, ...]` and running Adam as tensor ops costs a dense gradient plus new
//! moment and parameter buffers every step. This kernel does the gather and
//! the whole update per splat row and writes parameters and moments in place,
//! so the step needs no N-sized scratch. Culled rows see a zero gradient, the
//! same as the dense path, so momentum keeps moving them.
use burn::backend::{
    Backend, TensorMetadata,
    fusion::custom::TensorSpec,
    tensor::{FloatTensor, IntTensor},
};
use burn::tensor::{Int, Tensor};
use burn_cubecl::{CubeBackend, kernel::into_contiguous, tensor::CubeTensor};
use std::sync::atomic::{AtomicUsize, Ordering};

#[burn::backend::backend_extension(Cube, Fusion)]
pub trait FusedAdamOps: Backend {
    /// Returns the updated `(param, moment_1, moment_2)`. `grad` is compact
    /// `[visible + 1, ...]`; `moment_2` is either the param's shape or one
    /// value per row. `scale` multiplies the LR per row component, indexed by
    /// `component / scale_div`.
    #[allow(clippy::too_many_arguments)]
    #[fusion(meta = adam_meta)]
    fn fused_adam(
        param: FloatTensor<Self>,
        moment_1: FloatTensor<Self>,
        moment_2: FloatTensor<Self>,
        grad: FloatTensor<Self>,
        compact_from_global: IntTensor<Self>,
        scale: FloatTensor<Self>,
        lr: f32,
        beta_1: f32,
        beta_2: f32,
        epsilon: f32,
        time: u32,
        scale_div: u32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);
}

#[allow(clippy::too_many_arguments)]
fn adam_meta(
    param: &TensorSpec,
    moment_1: &TensorSpec,
    moment_2: &TensorSpec,
    _grad: &TensorSpec,
    _compact_from_global: &TensorSpec,
    _scale: &TensorSpec,
    _lr: &f32,
    _beta_1: &f32,
    _beta_2: &f32,
    _epsilon: &f32,
    _time: &u32,
    _scale_div: &u32,
) -> (TensorSpec, TensorSpec, TensorSpec) {
    (param.clone(), moment_1.clone(), moment_2.clone())
}

mod kernels {
    use crate::gpu::is_finite_f32;
    use burn::cubecl;
    use burn::cubecl::{cube, prelude::*};

    /// Row-reduced second moment: one thread per row averages the squared
    /// gradient over the row. Only used when `moment_2` has one value per row.
    #[cube(launch, launch_unchecked)]
    pub fn row_moment(
        moment_2: &mut Tensor<f32>,
        grad: &Tensor<f32>,
        compact_from_global: &Tensor<u32>,
        rows: u32,
        beta_2: f32,
        #[comptime] width: u32,
    ) {
        let row = ABSOLUTE_POS as u32;
        if row >= rows {
            terminate!();
        }
        let src = (compact_from_global[row as usize] * width) as usize;
        let mut sq = 0.0f32;
        #[unroll]
        for j in 0..width {
            let g = grad[src + j as usize];
            if is_finite_f32(g) {
                sq += g * g;
            }
        }
        let prev = moment_2[row as usize];
        let safe_prev = if is_finite_f32(prev) && prev >= 0.0f32 { prev } else { 0.0f32 };
        let next = if is_finite_f32(sq) {
            safe_prev * beta_2 + (1.0 - beta_2) * (sq / (width as f32))
        } else {
            safe_prev
        };
        moment_2[row as usize] = next;
    }

    /// One thread per parameter element, so neighbouring threads touch
    /// neighbouring memory.
    #[cube(launch, launch_unchecked)]
    #[allow(clippy::too_many_arguments)]
    pub fn fused_adam(
        param: &mut Tensor<f32>,
        moment_1: &mut Tensor<f32>,
        moment_2: &mut Tensor<f32>,
        grad: &Tensor<f32>,
        compact_from_global: &Tensor<u32>,
        scale: &Tensor<f32>,
        elements: u32,
        lr: f32,
        beta_1: f32,
        beta_2: f32,
        epsilon: f32,
        inv_bias_1: f32,
        inv_bias_2: f32,
        #[comptime] width: u32,
        #[comptime] reduce: bool,
        #[comptime] scale_div: u32,
    ) {
        let i = ABSOLUTE_POS as u32;
        if i >= elements {
            terminate!();
        }
        let row = i / width;
        let j = i % width;
        let raw_g = grad[(compact_from_global[row as usize] * width + j) as usize];
        let g = if is_finite_f32(raw_g) { raw_g } else { 0.0f32 };
        let prev_m = moment_1[i as usize];
        let safe_m = if is_finite_f32(prev_m) { prev_m } else { 0.0f32 };
        let m = safe_m * beta_1 + (1.0 - beta_1) * g;
        moment_1[i as usize] = m;
        let v = if reduce {
            let rv = moment_2[row as usize];
            if is_finite_f32(rv) && rv >= 0.0f32 { rv } else { 0.0f32 }
        } else {
            let prev_v = moment_2[i as usize];
            let safe_v = if is_finite_f32(prev_v) && prev_v >= 0.0f32 { prev_v } else { 0.0f32 };
            let g2 = g * g;
            let v = if is_finite_f32(g2) {
                safe_v * beta_2 + (1.0 - beta_2) * g2
            } else {
                safe_v
            };
            moment_2[i as usize] = v;
            v
        };
        let delta = lr * scale[(j / scale_div) as usize] * (m * inv_bias_1)
            / (f32::sqrt(v * inv_bias_2) + epsilon);
        if is_finite_f32(delta) {
            param[i as usize] -= delta;
        }
    }
}

/// Buffers the kernel had to copy because another handle still shared them.
/// Training expects zero; tests and the probe read it.
pub static COPIED_BUFFERS: AtomicUsize = AtomicUsize::new(0);

pub(super) fn writable(t: CubeTensor) -> CubeTensor {
    let t = into_contiguous(t);
    if t.can_mut() {
        t
    } else {
        COPIED_BUFFERS.fetch_add(1, Ordering::Relaxed);
        t.copy()
    }
}

impl FusedAdamOps for CubeBackend {
    #[allow(clippy::too_many_arguments)]
    fn fused_adam(
        param: FloatTensor<Self>,
        moment_1: FloatTensor<Self>,
        moment_2: FloatTensor<Self>,
        grad: FloatTensor<Self>,
        compact_from_global: IntTensor<Self>,
        scale: FloatTensor<Self>,
        lr: f32,
        beta_1: f32,
        beta_2: f32,
        epsilon: f32,
        time: u32,
        scale_div: u32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        use burn::cubecl::{calculate_cube_count_elemwise, prelude::CubeDim};
        let shape = param.shape();
        let rows = shape.as_slice()[0];
        let width = shape.num_elements() / rows.max(1);
        let reduce = moment_2.shape().num_elements() == rows && width > 1;
        assert_eq!(moment_1.shape().num_elements(), shape.num_elements());
        assert!(reduce || moment_2.shape().num_elements() == shape.num_elements());
        assert_eq!(compact_from_global.shape().num_elements(), rows);
        assert_eq!(grad.shape().num_elements() % width, 0);
        assert_eq!(scale.shape().num_elements() * scale_div as usize, width);

        let param = writable(param);
        let moment_1 = writable(moment_1);
        let moment_2 = writable(moment_2);
        let grad = into_contiguous(grad);
        let compact_from_global = into_contiguous(compact_from_global);
        let scale = into_contiguous(scale);
        let client = param.client.clone();
        let cube_dim = CubeDim::new_1d(256);
        let t = time as i32;
        if reduce {
            crate::gpu::launch_kernel!(kernels::row_moment, [],
                &client,
                calculate_cube_count_elemwise(&client, rows, cube_dim),
                cube_dim,
                moment_2.clone().into_tensor_arg(),
                grad.clone().into_tensor_arg(),
                compact_from_global.clone().into_tensor_arg(),
                rows as u32,
                beta_2,
                width as u32,
            );
        }
        let elements = rows * width;
        crate::gpu::launch_kernel!(kernels::fused_adam, [],
            &client,
            calculate_cube_count_elemwise(&client, elements, cube_dim),
            cube_dim,
            param.clone().into_tensor_arg(),
            moment_1.clone().into_tensor_arg(),
            moment_2.clone().into_tensor_arg(),
            grad.into_tensor_arg(),
            compact_from_global.into_tensor_arg(),
            scale.into_tensor_arg(),
            elements as u32,
            lr,
            beta_1,
            beta_2,
            epsilon,
            1.0 / (1.0 - beta_1.powi(t)),
            1.0 / (1.0 - beta_2.powi(t)),
            width as u32,
            reduce,
            scale_div,
        );
        (param, moment_1, moment_2)
    }
}

/// One fused Adam step on the inner backend. `scale` is flat, one value per
/// `scale_div` row components.
#[allow(clippy::too_many_arguments)]
pub(crate) fn step<const D: usize, const M: usize>(
    param: Tensor<D>,
    moment_1: Tensor<D>,
    moment_2: Tensor<M>,
    grad: Tensor<D>,
    compact_from_global: Tensor<1, Int>,
    scale: Tensor<1>,
    lr: f32,
    (beta_1, beta_2, epsilon): (f32, f32, f32),
    time: u32,
    scale_div: u32,
) -> (Tensor<D>, Tensor<D>, Tensor<M>) {
    let (p, m1, m2) = <burn::backend::Dispatch as FusedAdamOps>::fused_adam(
        param.into_dispatch(),
        moment_1.into_dispatch(),
        moment_2.into_dispatch(),
        grad.into_dispatch(),
        compact_from_global.into_dispatch(),
        scale.into_dispatch(),
        lr,
        beta_1,
        beta_2,
        epsilon,
        time,
        scale_div,
    );
    (
        Tensor::from_dispatch(p),
        Tensor::from_dispatch(m1),
        Tensor::from_dispatch(m2),
    )
}

#[cfg(test)]
mod tests {
    use crate::optimization::adam::{AdamScaled, AdamState};
    use burn::tensor::{Device, Int, Tensor, TensorData};
    use rand::{RngExt, SeedableRng};

    async fn device() -> Device {
        crate::gpu::test_helpers::test_device().await.into()
    }

    async fn host<const D: usize>(t: Tensor<D>) -> Vec<f32> {
        t.into_data_async().await.unwrap().try_to_vec::<f32>().unwrap()
    }

    fn assert_close(name: &str, a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len(), "{name}");
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!(
                (x - y).abs() <= 1e-6 + 1e-5 * y.abs(),
                "{name}[{i}]: fused {x} vs dense {y}"
            );
        }
    }

    /// Three steps with a different visible subset each time, compared
    /// against the dense gather + tensor-op Adam the trainer used before.
    async fn matches_dense<const D: usize>(dims: [usize; D], scaling: Option<Vec<f32>>, reduce: bool) {
        let d = device().await;
        let mut rng = rand::rngs::StdRng::seed_from_u64(dims.iter().product::<usize>() as u64);
        let n = dims[0];
        let width: usize = dims[1..].iter().product();
        let start: Vec<f32> = (0..n * width).map(|_| rng.random_range(-1.0..1.0)).collect();
        let scale_tensor = |v: &Vec<f32>| {
            let mut shape = [1usize; D];
            shape[1] = v.len();
            if D == 3 {
                shape[2] = 1;
            }
            Tensor::<1>::from_floats(v.as_slice(), &d).reshape(shape)
        };
        let mut adam = AdamScaled::new(1e-15);
        adam.moments_16 = false;
        let mut dense_state = AdamState::<D>::new(scaling.as_ref().map(scale_tensor), reduce);
        let mut fused_state = AdamState::<D>::new(scaling.as_ref().map(scale_tensor), reduce);
        let mut dense = Tensor::<D>::from_data(TensorData::new(start.clone(), dims), &d);
        let mut fused = Tensor::<D>::from_data(TensorData::new(start, dims), &d);
        for step in 0..3 {
            let mut inv = vec![0u32; n];
            let mut visible = 0u32;
            for (i, slot) in inv.iter_mut().enumerate() {
                if (i + step) % 3 != 0 {
                    visible += 1;
                    *slot = visible;
                }
            }
            let mut compact: Vec<f32> = (0..(visible as usize + 1) * width)
                .map(|_| rng.random_range(-0.5..0.5))
                .collect();
            compact[..width].fill(0.0);
            let mut cdims = dims;
            cdims[0] = visible as usize + 1;
            let grad = Tensor::<D>::from_data(TensorData::new(compact, cdims), &d);
            let inv = Tensor::<1, Int>::from_data(TensorData::new(inv, [n]), &d);
            let dense_grad = grad.clone().select(0, inv.clone());
            dense = adam.step(0.01, dense, &dense_grad, &mut dense_state);
            fused = adam.step_compact(0.01, fused, grad, inv, &mut fused_state);
        }
        assert_close("param", &host(fused).await, &host(dense).await);
        let (f, g) = (fused_state.momentum.unwrap(), dense_state.momentum.unwrap());
        assert_eq!(f.time, g.time);
        assert_close("moment_1", &host(f.moment_1.unpack()).await, &host(g.moment_1.unpack()).await);
        assert_close("moment_2", &host(f.moment_2.unpack()).await, &host(g.moment_2.unpack()).await);
    }

    #[tokio::test]
    async fn fused_adam_matches_dense_adam() {
        matches_dense([37, 10], Some((1..=10).map(|i| i as f32 * 0.1).collect()), false).await;
        let sh: Vec<f32> = (0..16).map(|i| if i == 0 { 1.0 } else { 0.05 }).collect();
        matches_dense([29, 16, 3], Some(sh), true).await;
        matches_dense([41], None, false).await;
    }
}
