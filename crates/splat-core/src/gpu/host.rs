// SPDX-License-Identifier: Apache-2.0
// Modified by POSplats; see NOTICE.
use burn::tensor::{DType, Scalar, Shape};
use bytemuck::Pod;

pub use burn::cubecl::prelude::KernelId;
pub use burn::cubecl::{CubeCount, CubeDim, client::Client};
pub use burn_cubecl::{CubeDevice, tensor::CubeTensor};

// Re-export bytemuck for use by generated code
pub use bytemuck;

static ROUND_LARGE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Round buffers over 8 MiB up to 8 steps per power of two (at most 12.5%
/// slack). Per-step buffers sized by the visible splat or intersection count
/// then land on a few sizes, which an exact-fit pool can reuse across steps.
pub(crate) fn round_large_allocations(on: bool) {
    ROUND_LARGE.store(on, std::sync::atomic::Ordering::Relaxed);
}

fn reserved_size(bytes: usize) -> usize {
    if bytes <= 8 << 20 || !ROUND_LARGE.load(std::sync::atomic::Ordering::Relaxed) {
        return bytes;
    }
    let step = 1usize << (usize::BITS - 1 - bytes.leading_zeros() - 3);
    bytes.next_multiple_of(step)
}

// Reserve a buffer from the client for the given shape.
pub fn create_tensor<const D: usize>(
    shape: [usize; D],
    device: &CubeDevice,
    dtype: DType,
) -> CubeTensor {
    let client = device.client();

    let shape = Shape::from(shape.to_vec());
    let bufsize = shape.num_elements() * dtype.size();
    let mut buffer = client.empty(reserved_size(bufsize));

    if cfg!(test) {
        use burn::backend::ops::FloatTensorOps;
        // for tests - make doubly sure we're not accidentally relying on values
        // being initialized to zero by adding in some random noise.
        let f = CubeTensor::new_contiguous(
            client.clone(),
            device.clone(),
            shape.clone(),
            buffer,
            DType::F32,
        );
        let noised = burn_cubecl::CubeBackend::float_add_scalar(f, Scalar::Float(-12345.0));
        buffer = noised.handle;
    }
    CubeTensor::new_contiguous(client, device.clone(), shape, buffer, dtype)
}

mod fill {
    use burn::cubecl;
    use burn::cubecl::{cube, prelude::*};

    #[cube(launch, launch_unchecked)]
    pub fn zero(out: &mut Tensor<f32>) {
        let i = ABSOLUTE_POS as usize;
        if i < out.len() {
            out[i] = 0.0;
        }
    }
}

/// [`create_tensor`] filled with zeros, so it shares the rounded sizes.
pub fn create_zeros_f32<const D: usize>(shape: [usize; D], device: &CubeDevice) -> CubeTensor {
    let tensor = create_tensor(shape, device, DType::F32);
    let count = tensor.meta.num_elements();
    let cube_dim = CubeDim::new_1d(256);
    crate::gpu::launch_kernel!(fill::zero, [],
        &tensor.client,
        burn::cubecl::calculate_cube_count_elemwise(&tensor.client, count, cube_dim),
        cube_dim,
        tensor.clone().into_tensor_arg(),
    );
    tensor
}

/// Upload a slice of POD data to the GPU as a 1D `CubeTensor`.
pub fn create_tensor_from_slice<T: Pod>(
    data: &[T],
    device: &CubeDevice,
    dtype: DType,
) -> CubeTensor {
    let client = device.client();
    let handle = client.create_from_slice(bytemuck::cast_slice(data));
    CubeTensor::new_contiguous(
        client,
        device.clone(),
        Shape::new([data.len()]),
        handle,
        dtype,
    )
}
