//! Host-moment spilling is disabled on WebGPU/WASM (browser forbids blocking buffer polling).

use burn_cubecl::tensor::CubeTensor;
use std::ops::Range;

#[derive(Debug)]
pub(crate) struct HostChunks;

impl HostChunks {
    pub fn new(
        _words: &[u32],
        _ranges: impl Iterator<Item = Range<usize>>,
        _device: &burn::tensor::Device,
    ) -> Self {
        unreachable!("host_moments is disabled in splat-core")
    }

    pub fn words(&self) -> Vec<u32> {
        unreachable!("host_moments is disabled in splat-core")
    }

    pub fn len(&self) -> usize {
        unreachable!("host_moments is disabled in splat-core")
    }

    pub fn device(&self) -> burn::tensor::Device {
        unreachable!("host_moments is disabled in splat-core")
    }
}

pub(crate) fn stream(
    _m: &HostChunks,
    _v: &HostChunks,
    _device: &burn_cubecl::CubeDevice,
    _step: impl FnMut(usize, CubeTensor, CubeTensor),
) {
    unreachable!("host_moments is disabled in splat-core")
}
