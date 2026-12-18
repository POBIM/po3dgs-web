//! Opt-in packed BF16 moments. Arithmetic and parameters remain FP32.
//! Stochastic rounding prevents beta2's small decay from rounding away.
//! `POSPLATS_HOST_MOMENTS=1` keeps them in host RAM and streams them through
//! the GPU in chunks each step, trading PCIe traffic for VRAM.
use burn::backend::{
    Backend, TensorMetadata,
    fusion::custom::TensorSpec,
    tensor::{FloatTensor, IntTensor},
};
use burn::tensor::{DType, IndexingUpdateOp, Int, Tensor};
use burn_cubecl::{CubeBackend, kernel::into_contiguous, tensor::CubeTensor};

/// The row edits refinement makes to optimizer moments.
pub(crate) enum RowOp {
    /// Keep these rows, in order.
    Select(Tensor<1, Int>),
    /// Zero these rows, then append `append` zero rows.
    ZeroAppend { zero: Tensor<1, Int>, append: usize },
}

#[derive(Clone)]
pub(crate) enum Moment<const D: usize> {
    Full(Tensor<D>),
    Packed {
        words: Tensor<1, Int>,
        dims: [usize; D],
    },
    /// Packed words in host RAM, `chunk_rows` rows per chunk (even, so every
    /// chunk starts on a word). Steps update the chunks in place.
    Host {
        chunks: std::sync::Arc<super::host_moments::HostChunks>,
        chunk_rows: usize,
        dims: [usize; D],
    },
}

/// Where restored moments go.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum MomentLayout {
    Full,
    Packed,
    Host,
}

/// Host chunk size: about this many bytes of words per chunk.
const HOST_CHUNK_BYTES: usize = 32 << 20;

pub(crate) fn host_chunk_rows(width: usize) -> usize {
    (HOST_CHUNK_BYTES / (width * 2)).max(2) & !1
}

impl<const D: usize> Moment<D> {
    pub fn dims(&self) -> [usize; D] {
        match self {
            Self::Full(t) => t.dims(),
            Self::Packed { dims, .. } | Self::Host { dims, .. } => *dims,
        }
    }

    /// Zeroed host moments for a parameter on `device`.
    pub fn host_zeros(dims: [usize; D], chunk_rows: usize, device: &burn::tensor::Device) -> Self {
        Self::host_from_words(&vec![0; dims.iter().product::<usize>().div_ceil(2)], dims, chunk_rows, device)
    }

    /// Splits packed words into host chunks. A parameter's two moments share
    /// `chunk_rows` even when the second is reduced to one value per row.
    pub fn host_from_words(words: &[u32], dims: [usize; D], chunk_rows: usize, device: &burn::tensor::Device) -> Self {
        assert!(chunk_rows >= 2 && chunk_rows % 2 == 0);
        let width: usize = dims[1..].iter().product();
        let ranges = (0..dims[0]).step_by(chunk_rows).map(|r0| {
            let r1 = (r0 + chunk_rows).min(dims[0]);
            r0 * width / 2..(r1 * width).div_ceil(2)
        });
        let chunks = std::sync::Arc::new(super::host_moments::HostChunks::new(words, ranges, device));
        Self::Host { chunks, chunk_rows, dims }
    }

    /// Moves the moments to host RAM.
    pub fn into_host(self, chunk_rows: usize, device: &burn::tensor::Device) -> Self {
        match self.pack() {
            Self::Packed { words, dims } => {
                let words = words.into_data().try_into_vec::<u32>().expect("packed moment words");
                Self::host_from_words(&words, dims, chunk_rows, device)
            }
            host => host,
        }
    }

    /// The packed words, read from the device or from host RAM once the
    /// queued steps have run.
    pub async fn words(&self) -> anyhow::Result<Vec<u32>> {
        Ok(match self {
            Self::Host { chunks, .. } => chunks.words(),
            other => {
                let Self::Packed { words, .. } = other.clone().pack() else { unreachable!() };
                words.into_data_async().await?.try_into_vec::<u32>().map_err(|e| anyhow::anyhow!("{e:?}"))?
            }
        })
    }

    pub fn unpack(self) -> Tensor<D> {
        match self {
            Self::Full(t) => t,
            Self::Host { .. } => unreachable!("host moments are only read by the host step"),
            Self::Packed { words, dims } => {
                let n = dims.iter().product::<usize>();
                Tensor::<1>::from_dispatch(<burn::backend::Dispatch as Adam16Ops>::unpack_moment(
                    words.into_dispatch(),
                    n,
                ))
                .reshape(dims)
            }
        }
    }

    pub fn pack(self) -> Self {
        match self {
            Self::Packed { .. } | Self::Host { .. } => self,
            Self::Full(t) => {
                let dims = t.dims();
                let words = Tensor::from_dispatch(
                    <burn::backend::Dispatch as Adam16Ops>::pack_moment(t.into_dispatch()),
                );
                Self::Packed { words, dims }
            }
        }
    }

    /// Applies a row edit. Packed moments whose rows fill whole words are edited
    /// as words, so refinement never holds an FP32 copy; others go through `f`,
    /// which must perform the same edit.
    pub fn rows(self, op: &RowOp, f: &impl Fn(Tensor<D>) -> Tensor<D>) -> Self {
        if let Self::Host { dims, chunk_rows, chunks } = &self {
            let (words, dims) = host::rows(&chunks.words(), *dims, op);
            return Self::host_from_words(&words, dims, *chunk_rows, &chunks.device());
        }
        if let Self::Packed { words, dims } = &self {
            let width: usize = dims[1..].iter().product();
            if width % 2 == 0 {
                let (n, w) = (dims[0], width / 2);
                let device = words.device();
                let zeros = |rows: usize| Tensor::<2, Int>::zeros([rows, w], (&device, DType::U32));
                let grid = words.clone().reshape([n, w]);
                let (grid, rows) = match op {
                    RowOp::Select(keep) => (grid.select(0, keep.clone()), keep.dims()[0]),
                    RowOp::ZeroAppend { zero, append } => {
                        let grid = grid.select_assign(0, zero.clone(), zeros(zero.dims()[0]), IndexingUpdateOp::Assign);
                        (Tensor::cat(vec![grid, zeros(*append)], 0), n + append)
                    }
                };
                let mut dims = *dims;
                dims[0] = rows;
                return Self::Packed { words: grid.reshape([rows * w]), dims };
            }
        }
        self.map(f)
    }

    pub fn map(self, f: &impl Fn(Tensor<D>) -> Tensor<D>) -> Self {
        let packed = matches!(self, Self::Packed { .. });
        let mapped = Self::Full(f(self.unpack()));
        if packed { mapped.pack() } else { mapped }
    }
}

#[burn::backend::backend_extension(Cube, Fusion)]
pub trait Adam16Ops: Backend {
    #[fusion(meta = pack_meta)]
    fn pack_moment(input: FloatTensor<Self>) -> IntTensor<Self>;
    #[fusion(meta = unpack_meta)]
    fn unpack_moment(input: IntTensor<Self>, elements: usize) -> FloatTensor<Self>;
    #[allow(clippy::too_many_arguments)]
    #[fusion(meta = step_meta)]
    fn adam16(
        param: FloatTensor<Self>,
        m: IntTensor<Self>,
        v: IntTensor<Self>,
        grad: FloatTensor<Self>,
        inv: IntTensor<Self>,
        visible: FloatTensor<Self>,
        scale: FloatTensor<Self>,
        means: FloatTensor<Self>,
        camera: [f32; 3],
        eval: u32,
        lr: f32,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
        time: u32,
        scale_div: u32,
        reduced: bool,
        selective: bool,
        row0: u32,
        rows: u32,
    ) -> (FloatTensor<Self>, IntTensor<Self>, IntTensor<Self>);
    /// [`Self::adam16`] over every chunk of host moments, updated in place.
    #[allow(clippy::too_many_arguments)]
    #[fusion(meta = host_step_meta)]
    fn adam16_host(
        param: FloatTensor<Self>,
        grad: FloatTensor<Self>,
        inv: IntTensor<Self>,
        visible: FloatTensor<Self>,
        scale: FloatTensor<Self>,
        means: FloatTensor<Self>,
        moments: HostPair,
        camera: [f32; 3],
        eval: u32,
        lr: f32,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
        time: u32,
        scale_div: u32,
        reduced: bool,
        selective: bool,
    ) -> FloatTensor<Self>;
}

/// A parameter's two host moments, as one op argument.
#[derive(Clone, Debug)]
pub(crate) struct HostPair {
    m: std::sync::Arc<super::host_moments::HostChunks>,
    v: std::sync::Arc<super::host_moments::HostChunks>,
    chunk_rows: usize,
}

#[allow(clippy::too_many_arguments)]
fn host_step_meta(
    p: &TensorSpec,
    _g: &TensorSpec,
    _i: &TensorSpec,
    _vis: &TensorSpec,
    _s: &TensorSpec,
    _means: &TensorSpec,
    _moments: &HostPair,
    _camera: &[f32; 3],
    _eval: &u32,
    _lr: &f32,
    _b1: &f32,
    _b2: &f32,
    _eps: &f32,
    _t: &u32,
    _sd: &u32,
    _r: &bool,
    _sel: &bool,
) -> TensorSpec {
    p.clone()
}

fn pack_meta(input: &TensorSpec) -> TensorSpec {
    let mut out = input.clone();
    out.shape = [input.shape.num_elements().div_ceil(2)].into();
    out.dtype = DType::U32;
    out
}
fn unpack_meta(input: &TensorSpec, elements: &usize) -> TensorSpec {
    let mut out = input.clone();
    out.shape = [*elements].into();
    out.dtype = DType::F32;
    out
}
#[allow(clippy::too_many_arguments)]
fn step_meta(
    p: &TensorSpec,
    m: &TensorSpec,
    v: &TensorSpec,
    _g: &TensorSpec,
    _i: &TensorSpec,
    _vis: &TensorSpec,
    _s: &TensorSpec,
    _means: &TensorSpec,
    _camera: &[f32; 3],
    _eval: &u32,
    _lr: &f32,
    _b1: &f32,
    _b2: &f32,
    _eps: &f32,
    _t: &u32,
    _sd: &u32,
    _r: &bool,
    _sel: &bool,
    _row0: &u32,
    _rows: &u32,
) -> (TensorSpec, TensorSpec, TensorSpec) {
    (p.clone(), m.clone(), v.clone())
}

mod kernels {
    use crate::gpu::is_finite_f32;
    use crate::rendering::kernels::{sh::sh_basis, types::Vec3A};
    use burn::cubecl;
    use burn::cubecl::{cube, prelude::*};

    /// Element `j` of the gradient row `c`. With `color`, `grad` holds
    /// `v_color` rows and the SH coefficient gradient is rebuilt from the
    /// splat's view direction, as the projection backward would write it.
    #[cube]
    #[allow(clippy::too_many_arguments)]
    fn gradient(
        grad: &Tensor<f32>,
        means: &Tensor<f32>,
        c: u32,
        global_row: u32,
        j: u32,
        camera: Vec3A,
        eval: u32,
        #[comptime] width: u32,
        #[comptime] color: bool,
    ) -> f32 {
        let mut g = 0.0f32;
        if color {
            let vc = grad[(c * 3u32 + j % 3u32) as usize];
            let k = j / 3u32;
            if is_finite_f32(vc) && vc != 0.0f32 && k < eval {
                let t = (global_row * 10u32) as usize;
                let u = Vec3A::new(means[t], means[t + 1], means[t + 2]).sub(camera);
                let len = u.length();
                if is_finite_f32(len) && len > 1.0e-6f32 {
                    let v = u.scale(1.0f32 / len);
                    g = vc * sh_basis(v, k);
                }
            }
        } else {
            let raw = grad[(c * width + j) as usize];
            if is_finite_f32(raw) {
                g = raw;
            }
        }
        g
    }

    #[cube]
    fn hash(v: u32) -> u32 {
        let state = v * 747796405u32 + 2891336453u32;
        let word = ((state >> ((state >> 28u32) + 4u32)) ^ state) * 277803737u32;
        (word >> 22u32) ^ word
    }
    #[cube]
    fn decode(word: u32, lane: u32) -> f32 {
        f32::reinterpret(((word >> (lane * 16u32)) & 65535u32) << 16u32)
    }
    #[cube]
    fn encode(value: f32, random: u32) -> u32 {
        let bits = u32::reinterpret(value);
        let magnitude = bits & 0x7fffffffu32;
        // Keep finite extrema finite; preserve NaN/Inf for existing validation.
        let rounded = min((magnitude + (random & 65535u32)) >> 16u32, 0x7f7fu32);
        if magnitude >= 0x7f800000u32 {
            bits >> 16u32
        } else {
            rounded | ((bits >> 16u32) & 0x8000u32)
        }
    }
    #[cube(launch)]
    pub fn pack(input: &Tensor<f32>, output: &mut Tensor<u32>, elements: u32) {
        let pair = ABSOLUTE_POS as u32;
        if pair * 2u32 >= elements {
            terminate!();
        }
        let mut word = 0u32;
        #[unroll]
        for lane in 0..2u32 {
            let i = pair * 2u32 + lane;
            if i < elements {
                word |= encode(input[i as usize], hash(i)) << (lane * 16u32);
            }
        }
        output[pair as usize] = word;
    }
    #[cube(launch)]
    pub fn unpack(input: &Tensor<u32>, output: &mut Tensor<f32>, elements: u32) {
        let i = ABSOLUTE_POS as u32;
        if i < elements {
            output[i as usize] = decode(input[(i / 2u32) as usize], i % 2u32);
        }
    }
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn row_moment(
        v: &mut Tensor<u32>,
        grad: &Tensor<f32>,
        inv: &Tensor<u32>,
        visible: &Tensor<f32>,
        means: &Tensor<f32>,
        camera_x: f32,
        camera_y: f32,
        camera_z: f32,
        eval: u32,
        row0: u32,
        rows: u32,
        beta2: f32,
        time: u32,
        #[comptime] width: u32,
        #[comptime] color: bool,
        #[comptime] selective: bool,
    ) {
        let camera = Vec3A::new(camera_x, camera_y, camera_z);
        let pair = ABSOLUTE_POS as u32;
        if pair * 2u32 >= rows {
            terminate!();
        }
        if comptime![selective] {
            let r0 = pair * 2u32;
            let r1 = r0 + 1u32;
            let a0 = inv[(row0 + r0) as usize] != 0u32 && visible[(row0 + r0) as usize] > 0.0f32;
            let a1 = r1 < rows
                && inv[(row0 + r1) as usize] != 0u32
                && visible[(row0 + r1) as usize] > 0.0f32;
            if !a0 && !a1 {
                terminate!();
            }
        }
        let old = v[pair as usize];
        let mut word = 0u32;
        #[unroll]
        for lane in 0..2u32 {
            let row = pair * 2u32 + lane;
            if row < rows {
                let c = inv[(row0 + row) as usize];
                let mut active = true;
                if comptime![selective] {
                    active = c != 0u32 && visible[(row0 + row) as usize] > 0.0f32;
                }
                if active {
                    let sq = if comptime![color] {
                        // Exact SH Addition Theorem: sum_{k=0..eval-1} B_k(v)^2 == eval / (4*pi)
                        // for any unit direction v and full bands eval in {1, 4, 9, 16}.
                        let vc0 = grad[(c * 3u32) as usize];
                        let vc1 = grad[(c * 3u32 + 1u32) as usize];
                        let vc2 = grad[(c * 3u32 + 2u32) as usize];
                        if is_finite_f32(vc0) && is_finite_f32(vc1) && is_finite_f32(vc2) {
                            (vc0 * vc0 + vc1 * vc1 + vc2 * vc2) * (eval as f32) * 0.079_577_47f32
                        } else {
                            0.0f32
                        }
                    } else {
                        let mut acc = 0.0f32;
                        #[unroll]
                        for j in 0..width {
                            let g = gradient(grad, means, c, row0 + row, j, camera, eval, width, false);
                            acc += g * g;
                        }
                        acc
                    };
                    let old_v = decode(old, lane);
                    let safe_v = if is_finite_f32(old_v) && old_v >= 0.0f32 { old_v } else { 0.0f32 };
                    let value = if is_finite_f32(sq) {
                        safe_v * beta2 + (1.0f32 - beta2) * sq / (width as f32)
                    } else {
                        safe_v
                    };
                    word |= encode(value, hash((row0 + row) ^ hash(time ^ 0x51ed270bu32))) << (lane * 16u32);
                } else {
                    word |= ((old >> (lane * 16u32)) & 65535u32) << (lane * 16u32);
                }
            }
        }
        v[pair as usize] = word;
    }

    /// Selective 1-thread-per-splat SH Adam kernel: skips invisible splats before
    /// touching `param`, `m`, or `means`, and evaluates each SH basis once for all
    /// 3 RGB channels with a single normalized view direction per visible splat.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn sh_step_selective(
        param: &mut Tensor<f32>,
        m: &mut Tensor<u32>,
        v: &Tensor<u32>,
        grad: &Tensor<f32>,
        inv: &Tensor<u32>,
        visible: &Tensor<f32>,
        scale: &Tensor<f32>,
        means: &Tensor<f32>,
        camera_x: f32,
        camera_y: f32,
        camera_z: f32,
        eval: u32,
        row0: u32,
        rows: u32,
        lr: f32,
        beta1: f32,
        epsilon: f32,
        bias1: f32,
        bias2: f32,
        time: u32,
    ) {
        let row = ABSOLUTE_POS as u32;
        if row >= rows {
            terminate!();
        }
        let global_row = row0 + row;
        let c = inv[global_row as usize];
        if c == 0u32 || visible[global_row as usize] <= 0.0f32 {
            terminate!();
        }
        let vc0 = grad[(c * 3u32) as usize];
        let vc1 = grad[(c * 3u32 + 1u32) as usize];
        let vc2 = grad[(c * 3u32 + 2u32) as usize];
        if !(is_finite_f32(vc0) && is_finite_f32(vc1) && is_finite_f32(vc2)) {
            terminate!();
        }
        let t = (global_row * 10u32) as usize;
        let u = Vec3A::new(means[t], means[t + 1], means[t + 2])
            .sub(Vec3A::new(camera_x, camera_y, camera_z));
        let len = u.length();
        if !(is_finite_f32(len) && len > 1.0e-6f32) {
            terminate!();
        }
        let dir = u.scale(1.0f32 / len);
        let vi = decode(v[(row / 2u32) as usize], row % 2u32);
        if !(is_finite_f32(vi) && vi >= 0.0f32) {
            terminate!();
        }
        let inv_denom = 1.0f32 / (f32::sqrt(vi * bias2) + epsilon);
        if !is_finite_f32(inv_denom) {
            terminate!();
        }
        let step_ratio_scale = bias1 * inv_denom;
        let one_minus_b1 = 1.0f32 - beta1;
        let th = hash(time);
        let row_elem_base = global_row * 48u32;
        let m_word_base = row * 24u32;

        // Process 2 SH coefficients (6 floats = 3 packed u32 words of `m`) per iter.
        for kp in 0u32..8u32 {
            let k0 = kp * 2u32;
            let k1 = k0 + 1u32;
            let b0 = if k0 < eval { sh_basis(dir, k0) } else { 0.0f32 };
            let b1 = if k1 < eval { sh_basis(dir, k1) } else { 0.0f32 };
            let lr0 = lr * scale[k0 as usize];
            let lr1 = lr * scale[k1 as usize];

            let g0 = vc0 * b0;
            let g1 = vc1 * b0;
            let g2 = vc2 * b0;
            let g3 = vc0 * b1;
            let g4 = vc1 * b1;
            let g5 = vc2 * b1;

            let w0 = (m_word_base + kp * 3u32) as usize;
            let gi0 = row_elem_base + kp * 6u32;

            // Word 0: (g0, g1)
            let om0 = m[w0];
            let pm0 = decode(om0, 0u32);
            let pm1 = decode(om0, 1u32);
            let m0 = (if is_finite_f32(pm0) { pm0 } else { 0.0f32 }) * beta1 + one_minus_b1 * g0;
            let m1 = (if is_finite_f32(pm1) { pm1 } else { 0.0f32 }) * beta1 + one_minus_b1 * g1;
            m[w0] = encode(m0, hash(gi0 ^ th)) | (encode(m1, hash((gi0 + 1u32) ^ th)) << 16u32);
            // Bound the bias-corrected Adam ratio to [-100, 100]: exact Adam stays O(1)
            // (<= ~22 even on 48-channel reduced SH), so only BF16 `v` underflow with
            // `epsilon = 1e-15` can exceed this and spike SH past f16 range.
            let d0 = lr0 * clamp(m0 * step_ratio_scale, -100.0f32, 100.0f32);
            let d1 = lr0 * clamp(m1 * step_ratio_scale, -100.0f32, 100.0f32);
            if is_finite_f32(d0) { param[gi0 as usize] -= d0; }
            if is_finite_f32(d1) { param[(gi0 + 1u32) as usize] -= d1; }

            // Word 1: (g2, g3)
            let om1 = m[w0 + 1];
            let pm2 = decode(om1, 0u32);
            let pm3 = decode(om1, 1u32);
            let m2 = (if is_finite_f32(pm2) { pm2 } else { 0.0f32 }) * beta1 + one_minus_b1 * g2;
            let m3 = (if is_finite_f32(pm3) { pm3 } else { 0.0f32 }) * beta1 + one_minus_b1 * g3;
            m[w0 + 1] = encode(m2, hash((gi0 + 2u32) ^ th)) | (encode(m3, hash((gi0 + 3u32) ^ th)) << 16u32);
            let d2 = lr0 * clamp(m2 * step_ratio_scale, -100.0f32, 100.0f32);
            let d3 = lr1 * clamp(m3 * step_ratio_scale, -100.0f32, 100.0f32);
            if is_finite_f32(d2) { param[(gi0 + 2u32) as usize] -= d2; }
            if is_finite_f32(d3) { param[(gi0 + 3u32) as usize] -= d3; }

            // Word 2: (g4, g5)
            let om2 = m[w0 + 2];
            let pm4 = decode(om2, 0u32);
            let pm5 = decode(om2, 1u32);
            let m4 = (if is_finite_f32(pm4) { pm4 } else { 0.0f32 }) * beta1 + one_minus_b1 * g4;
            let m5 = (if is_finite_f32(pm5) { pm5 } else { 0.0f32 }) * beta1 + one_minus_b1 * g5;
            m[w0 + 2] = encode(m4, hash((gi0 + 4u32) ^ th)) | (encode(m5, hash((gi0 + 5u32) ^ th)) << 16u32);
            let d4 = lr1 * clamp(m4 * step_ratio_scale, -100.0f32, 100.0f32);
            let d5 = lr1 * clamp(m5 * step_ratio_scale, -100.0f32, 100.0f32);
            if is_finite_f32(d4) { param[(gi0 + 4u32) as usize] -= d4; }
            if is_finite_f32(d5) { param[(gi0 + 5u32) as usize] -= d5; }
        }
    }

    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        param: &mut Tensor<f32>,
        m: &mut Tensor<u32>,
        v: &mut Tensor<u32>,
        grad: &Tensor<f32>,
        inv: &Tensor<u32>,
        visible: &Tensor<f32>,
        scale: &Tensor<f32>,
        means: &Tensor<f32>,
        camera_x: f32,
        camera_y: f32,
        camera_z: f32,
        eval: u32,
        row0: u32,
        elements: u32,
        lr: f32,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
        bias1: f32,
        bias2: f32,
        time: u32,
        #[comptime] width: u32,
        #[comptime] reduced: bool,
        #[comptime] scale_div: u32,
        #[comptime] color: bool,
        #[comptime] selective: bool,
    ) {
        let camera = Vec3A::new(camera_x, camera_y, camera_z);
        let pair = ABSOLUTE_POS as u32;
        if pair * 2u32 >= elements {
            terminate!();
        }
        if comptime![selective] {
            let i0 = pair * 2u32;
            let i1 = i0 + 1u32;
            let r0 = i0 / width;
            let r1 = i1 / width;
            let a0 = inv[(row0 + r0) as usize] != 0u32 && visible[(row0 + r0) as usize] > 0.0f32;
            let a1 = i1 < elements
                && inv[(row0 + r1) as usize] != 0u32
                && visible[(row0 + r1) as usize] > 0.0f32;
            if !a0 && !a1 {
                terminate!();
            }
        }
        let old_m = m[pair as usize];
        let mut old_v = 0u32;
        if !reduced {
            old_v = v[pair as usize];
        }
        let mut new_m = 0u32;
        let mut new_v = 0u32;
        #[unroll]
        for lane in 0..2u32 {
            let i = pair * 2u32 + lane;
            if i < elements {
                let row = i / width;
                let j = i % width;
                // Chunks start on a row; the parameter, inverse map and
                // rounding stream stay indexed by the global element.
                let gi = row0 * width + i;
                let c = inv[(row0 + row) as usize];
                let mut active = true;
                if comptime![selective] {
                    active = c != 0u32 && visible[(row0 + row) as usize] > 0.0f32;
                }
                if active {
                    let g = gradient(grad, means, c, row0 + row, j, camera, eval, width, color);
                    let prev_m = decode(old_m, lane);
                    let safe_m = if is_finite_f32(prev_m) { prev_m } else { 0.0f32 };
                    let mi = safe_m * beta1 + (1.0f32 - beta1) * g;
                    let vi = if reduced {
                        let rv = decode(v[(row / 2u32) as usize], row % 2u32);
                        if is_finite_f32(rv) && rv >= 0.0f32 { rv } else { 0.0f32 }
                    } else {
                        let prev_v = decode(old_v, lane);
                        let safe_v = if is_finite_f32(prev_v) && prev_v >= 0.0f32 { prev_v } else { 0.0f32 };
                        safe_v * beta2 + (1.0f32 - beta2) * g * g
                    };
                    new_m |= encode(mi, hash(gi ^ hash(time))) << (lane * 16u32);
                    if !reduced {
                        new_v |= encode(vi, hash(gi ^ hash(time ^ 0x51ed270bu32))) << (lane * 16u32);
                    }
                    let ratio = clamp((mi * bias1) / (f32::sqrt(vi * bias2) + epsilon), -100.0f32, 100.0f32);
                    let delta = lr * scale[(j / scale_div) as usize] * ratio;
                    if is_finite_f32(delta) {
                        param[gi as usize] -= delta;
                    }
                } else {
                    new_m |= ((old_m >> (lane * 16u32)) & 65535u32) << (lane * 16u32);
                    if !reduced {
                        new_v |= ((old_v >> (lane * 16u32)) & 65535u32) << (lane * 16u32);
                    }
                }
            }
        }
        m[pair as usize] = new_m;
        if !reduced {
            v[pair as usize] = new_v;
        }
    }
}

impl Adam16Ops for CubeBackend {
    fn pack_moment(input: FloatTensor<Self>) -> IntTensor<Self> {
        use burn::cubecl::{CubeDim, calculate_cube_count_elemwise};
        let input = into_contiguous(input);
        let n = input.shape().num_elements();
        let out = crate::gpu::create_tensor([n.div_ceil(2)], &input.device, DType::U32);
        let dim = CubeDim::new_1d(256);
        kernels::pack::launch(
            &input.client,
            calculate_cube_count_elemwise(&input.client, n.div_ceil(2), dim),
            dim,
            input.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            n as u32,
        );
        out
    }
    fn unpack_moment(input: IntTensor<Self>, elements: usize) -> FloatTensor<Self> {
        use burn::cubecl::{CubeDim, calculate_cube_count_elemwise};
        assert_eq!(input.shape().num_elements(), elements.div_ceil(2));
        let input = into_contiguous(input);
        let out = crate::gpu::create_tensor([elements], &input.device, DType::F32);
        let dim = CubeDim::new_1d(256);
        kernels::unpack::launch(
            &input.client,
            calculate_cube_count_elemwise(&input.client, elements, dim),
            dim,
            input.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            elements as u32,
        );
        out
    }
    fn adam16(
        param: FloatTensor<Self>,
        m: IntTensor<Self>,
        v: IntTensor<Self>,
        grad: FloatTensor<Self>,
        inv: IntTensor<Self>,
        visible: FloatTensor<Self>,
        scale: FloatTensor<Self>,
        means: FloatTensor<Self>,
        camera: [f32; 3],
        eval: u32,
        lr: f32,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
        time: u32,
        scale_div: u32,
        reduced: bool,
        selective: bool,
        row0: u32,
        rows: u32,
    ) -> (FloatTensor<Self>, IntTensor<Self>, IntTensor<Self>) {
        let shape = param.shape();
        let width = shape.as_slice()[1..].iter().product::<usize>();
        let (row0, rows) = (row0 as usize, rows as usize);
        let n = rows * width;
        assert!(row0 % 2 == 0 && row0 + rows <= shape[0]);
        assert_eq!(m.shape().num_elements(), n.div_ceil(2));
        assert_eq!(
            v.shape().num_elements(),
            (if reduced { rows } else { n }).div_ceil(2)
        );
        assert_eq!(inv.shape().num_elements(), shape[0]);
        assert!(!selective || visible.shape().num_elements() == shape[0]);
        // `eval > 0` marks `v_color` gradients for SH rows (see `gradient`).
        let color = eval > 0;
        assert_eq!(grad.shape().num_elements() % if color { 3 } else { width }, 0);
        assert!(!color || (width == 48 && means.shape().num_elements() == shape[0] * 10));
        assert_eq!(scale.shape().num_elements() * scale_div as usize, width);
        let param = super::fused_adam::writable(param);
        let m = super::fused_adam::writable(m);
        let v = super::fused_adam::writable(v);
        launch(&param, &m, &v, grad, inv, visible, scale, means, camera, eval, (lr, beta1, beta2, epsilon), time, scale_div, reduced, selective, row0, rows);
        (param, m, v)
    }

    fn adam16_host(
        param: FloatTensor<Self>,
        grad: FloatTensor<Self>,
        inv: IntTensor<Self>,
        visible: FloatTensor<Self>,
        scale: FloatTensor<Self>,
        means: FloatTensor<Self>,
        moments: HostPair,
        camera: [f32; 3],
        eval: u32,
        lr: f32,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
        time: u32,
        scale_div: u32,
        reduced: bool,
        selective: bool,
    ) -> FloatTensor<Self> {
        let param = super::fused_adam::writable(param);
        let rows = param.shape()[0];
        let device = param.device.clone();
        super::host_moments::stream(&moments.m, &moments.v, &device, |k, m, v| {
            let row0 = k * moments.chunk_rows;
            let chunk = moments.chunk_rows.min(rows - row0);
            // The chunk tensors are fresh and written in place: no `writable`.
            launch(
                &param, &m, &v, grad.clone(), inv.clone(), visible.clone(), scale.clone(), means.clone(), camera, eval,
                (lr, beta1, beta2, epsilon), time, scale_div, reduced, selective, row0, chunk,
            );
        });
        param
    }
}

/// Launches the step on `rows` rows from `row0`, updating `param`, `m` and
/// `v` in place.
#[allow(clippy::too_many_arguments)]
fn launch(
    param: &CubeTensor,
    m: &CubeTensor,
    v: &CubeTensor,
    grad: CubeTensor,
    inv: CubeTensor,
    visible: CubeTensor,
    scale: CubeTensor,
    means: CubeTensor,
    camera: [f32; 3],
    eval: u32,
    (lr, beta1, beta2, epsilon): (f32, f32, f32, f32),
    time: u32,
    scale_div: u32,
    reduced: bool,
    selective: bool,
    row0: usize,
    rows: usize,
) {
    use burn::cubecl::{CubeDim, calculate_cube_count_elemwise};
    let width = param.shape().as_slice()[1..].iter().product::<usize>();
    let n = rows * width;
    let color = eval > 0;
    let grad = into_contiguous(grad);
    let inv = into_contiguous(inv);
    let visible = into_contiguous(visible);
    let scale = into_contiguous(scale);
    let means = into_contiguous(means);
    let client = &param.client;
    let dim = CubeDim::new_1d(256);
    if reduced {
        kernels::row_moment::launch(
            client,
            calculate_cube_count_elemwise(client, rows.div_ceil(2), dim),
            dim,
            v.clone().into_tensor_arg(),
            grad.clone().into_tensor_arg(),
            inv.clone().into_tensor_arg(),
            visible.clone().into_tensor_arg(),
            means.clone().into_tensor_arg(),
            camera[0],
            camera[1],
            camera[2],
            eval,
            row0 as u32,
            rows as u32,
            beta2,
            time,
            width as u32,
            color,
            selective,
        );
    }
    let bias1 = 1. / (1. - beta1.powi(time as i32));
    let bias2 = 1. / (1. - beta2.powi(time as i32));
    if selective && color && reduced && width == 48 && scale_div == 3 {
        kernels::sh_step_selective::launch(
            client,
            calculate_cube_count_elemwise(client, rows, dim),
            dim,
            param.clone().into_tensor_arg(),
            m.clone().into_tensor_arg(),
            v.clone().into_tensor_arg(),
            grad.into_tensor_arg(),
            inv.into_tensor_arg(),
            visible.into_tensor_arg(),
            scale.into_tensor_arg(),
            means.into_tensor_arg(),
            camera[0],
            camera[1],
            camera[2],
            eval,
            row0 as u32,
            rows as u32,
            lr,
            beta1,
            epsilon,
            bias1,
            bias2,
            time,
        );
        return;
    }
    kernels::step::launch(
        client,
        calculate_cube_count_elemwise(client, n.div_ceil(2), dim),
        dim,
        param.clone().into_tensor_arg(),
        m.clone().into_tensor_arg(),
        v.clone().into_tensor_arg(),
        grad.into_tensor_arg(),
        inv.into_tensor_arg(),
        visible.into_tensor_arg(),
        scale.into_tensor_arg(),
        means.into_tensor_arg(),
        camera[0],
        camera[1],
        camera[2],
        eval,
        row0 as u32,
        n as u32,
        lr,
        beta1,
        beta2,
        epsilon,
        bias1,
        bias2,
        time,
        width as u32,
        reduced,
        scale_div,
        color,
        selective,
    );
}

/// An SH gradient given as compact `v_color` rows (see
/// [`crate::rendering::backward::burn_glue::ShColorGrads`]) and what
/// rebuilding the coefficient gradient needs.
#[derive(Clone)]
pub(crate) struct ColorGrad {
    /// The transforms the render projected, before this step updates them.
    pub means: Tensor<2>,
    pub camera: [f32; 3],
    /// Coefficients per channel the render evaluated.
    pub eval_coeffs: u32,
}

/// The kernels' `means`, `camera` and `eval` arguments; `eval == 0` reads
/// `grad` directly, and `means` is then an unread placeholder.
fn color_args(color: Option<&ColorGrad>, placeholder: &Tensor<1>) -> (Tensor<1>, [f32; 3], u32) {
    match color {
        Some(c) => {
            assert!(c.eval_coeffs > 0);
            let n = c.means.shape().num_elements();
            (c.means.clone().reshape([n]), c.camera, c.eval_coeffs)
        }
        None => (placeholder.clone(), [0.; 3], 0),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn step<const D: usize>(
    param: Tensor<D>,
    m: Moment<D>,
    v: Moment<D>,
    grad: Tensor<D>,
    inv: Tensor<1, Int>,
    visible: Option<&Tensor<1>>,
    scale: Tensor<1>,
    color: Option<&ColorGrad>,
    lr: f32,
    (beta1, beta2, epsilon): (f32, f32, f32),
    time: u32,
    scale_div: u32,
) -> (Tensor<D>, Moment<D>, Moment<D>) {
    if let (Moment::Host { .. }, Moment::Host { .. }) = (&m, &v) {
        return step_host(param, m, v, grad, inv, visible, scale, color, lr, (beta1, beta2, epsilon), time, scale_div);
    }
    let (means, camera, eval) = color_args(color, &scale);
    let selective = visible.is_some();
    let vis_t = visible.cloned().unwrap_or_else(|| scale.clone());
    let rows = param.dims()[0] as u32;
    let Moment::Packed { words: m, dims: md } = m.pack() else {
        unreachable!()
    };
    let Moment::Packed { words: v, dims: vd } = v.pack() else {
        unreachable!()
    };
    let reduced = vd != md;
    let (p, m, v) = <burn::backend::Dispatch as Adam16Ops>::adam16(
        param.into_dispatch(),
        m.into_dispatch(),
        v.into_dispatch(),
        grad.into_dispatch(),
        inv.into_dispatch(),
        vis_t.into_dispatch(),
        scale.into_dispatch(),
        means.into_dispatch(),
        camera,
        eval,
        lr,
        beta1,
        beta2,
        epsilon,
        time,
        scale_div,
        reduced,
        selective,
        0,
        rows,
    );
    (
        Tensor::from_dispatch(p),
        Moment::Packed {
            words: Tensor::from_dispatch(m),
            dims: md,
        },
        Moment::Packed {
            words: Tensor::from_dispatch(v),
            dims: vd,
        },
    )
}

/// [`step`] for host moments, streamed through the GPU a chunk at a time by
/// [`super::host_moments::stream`]; the device holds at most two chunks.
#[allow(clippy::too_many_arguments)]
fn step_host<const D: usize>(
    param: Tensor<D>,
    m: Moment<D>,
    v: Moment<D>,
    grad: Tensor<D>,
    inv: Tensor<1, Int>,
    visible: Option<&Tensor<1>>,
    scale: Tensor<1>,
    color: Option<&ColorGrad>,
    lr: f32,
    (beta1, beta2, epsilon): (f32, f32, f32),
    time: u32,
    scale_div: u32,
) -> (Tensor<D>, Moment<D>, Moment<D>) {
    let (means, camera, eval) = color_args(color, &scale);
    let selective = visible.is_some();
    let vis_t = visible.cloned().unwrap_or_else(|| scale.clone());
    let (
        Moment::Host { chunks: mc, chunk_rows, dims: md },
        Moment::Host { chunks: vc, chunk_rows: v_rows, dims: vd },
    ) = (m, v)
    else {
        unreachable!()
    };
    assert_eq!((chunk_rows, mc.len()), (v_rows, vc.len()));
    let pair = HostPair { m: mc.clone(), v: vc.clone(), chunk_rows };
    let param = Tensor::from_dispatch(<burn::backend::Dispatch as Adam16Ops>::adam16_host(
        param.into_dispatch(),
        grad.into_dispatch(),
        inv.into_dispatch(),
        vis_t.into_dispatch(),
        scale.into_dispatch(),
        means.into_dispatch(),
        pair,
        camera,
        eval,
        lr,
        beta1,
        beta2,
        epsilon,
        time,
        scale_div,
        vd != md,
        selective,
    ));
    (
        param,
        Moment::Host { chunks: mc, chunk_rows, dims: md },
        Moment::Host { chunks: vc, chunk_rows, dims: vd },
    )
}

/// CPU mirror of the packing kernels, for host moments and checkpoints.
pub(crate) mod host {
    use super::RowOp;

    fn hash(v: u32) -> u32 {
        let state = v.wrapping_mul(747796405).wrapping_add(2891336453);
        let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277803737);
        (word >> 22) ^ word
    }
    fn encode(value: f32, random: u32) -> u32 {
        let bits = value.to_bits();
        let magnitude = bits & 0x7fffffff;
        if magnitude >= 0x7f800000 {
            bits >> 16
        } else {
            ((magnitude + (random & 65535)) >> 16).min(0x7f7f) | ((bits >> 16) & 0x8000)
        }
    }

    /// Same words as the `pack` kernel.
    pub fn pack(values: &[f32]) -> Vec<u32> {
        values
            .chunks(2)
            .enumerate()
            .map(|(pair, v)| {
                v.iter()
                    .enumerate()
                    .map(|(lane, x)| encode(*x, hash((pair * 2 + lane) as u32)) << (lane * 16))
                    .fold(0, |a, b| a | b)
            })
            .collect()
    }

    pub fn unpack(words: &[u32], elements: usize) -> Vec<f32> {
        (0..elements)
            .map(|i| f32::from_bits(((words[i / 2] >> (i % 2 * 16)) & 65535) << 16))
            .collect()
    }

    fn lane(words: &[u32], i: usize) -> u32 {
        (words[i / 2] >> (i % 2 * 16)) & 65535
    }

    /// [`RowOp`] on packed words.
    pub fn rows<const D: usize>(words: &[u32], mut dims: [usize; D], op: &RowOp) -> (Vec<u32>, [usize; D]) {
        let width: usize = dims[1..].iter().product();
        let read = |t: &burn::tensor::Tensor<1, burn::tensor::Int>| -> Vec<usize> {
            futures_lite::future::block_on(t.clone().into_data_async())
                .expect("row indices")
                .iter::<i64>()
                .map(|i| i as usize)
                .collect()
        };
        let lanes: Vec<u32> = match op {
            RowOp::Select(keep) => read(keep)
                .into_iter()
                .flat_map(|row| (row * width..(row + 1) * width).map(|i| lane(words, i)))
                .collect(),
            RowOp::ZeroAppend { zero, append } => {
                let mut lanes: Vec<u32> = (0..dims[0] * width).map(|i| lane(words, i)).collect();
                for row in read(zero) {
                    lanes[row * width..(row + 1) * width].fill(0);
                }
                lanes.resize((dims[0] + append) * width, 0);
                lanes
            }
        };
        dims[0] = lanes.len() / width;
        let words = lanes.chunks(2).map(|p| p[0] | p.get(1).map_or(0, |h| h << 16)).collect();
        (words, dims)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optimization::adam::{AdamScaled, AdamState};
    use burn::tensor::{Device, TensorData};

    async fn host<const D: usize>(t: Tensor<D>) -> Vec<f32> {
        t.into_data_async()
            .await
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap()
    }
    async fn device() -> Device {
        crate::gpu::test_helpers::test_device().await.into()
    }
    /// Host moments copy with the queue the training context registers.
    async fn host_device() -> Device {
        crate::gpu::context::initialize().await.unwrap().device
    }

    #[tokio::test]
    async fn packed_moments_preserve_range_odd_tail_and_refine() {
        let d = device().await;
        let values = [0., 1e-30, -1e-20, 1e-12, -0.125, 1., 1e20];
        let packed = Moment::Full(Tensor::<1>::from_floats(values.as_slice(), &d)).pack();
        let Moment::Packed { words, .. } = &packed else {
            unreachable!()
        };
        assert_eq!(words.dims(), [4]);
        let decoded = host(packed.clone().unpack()).await;
        for (a, b) in decoded.iter().zip(values) {
            assert!((a - b).abs() <= b.abs() * 0.008, "{a} vs {b}");
        }
        let indices = Tensor::<1, Int>::from_data(TensorData::new(vec![6u32, 1, 4], [3]), &d);
        let mapped = packed.map(&|t| {
            Tensor::cat(
                vec![t.select(0, indices.clone()), Tensor::zeros([2], &d)],
                0,
            )
        });
        assert!(matches!(mapped, Moment::Packed { .. }));
        assert_eq!(
            host(mapped.unpack()).await,
            vec![decoded[6], decoded[1], decoded[4], 0., 0.]
        );
    }

    #[tokio::test]
    async fn packed_row_ops_match_fp32_edits() {
        let d = device().await;
        let ints = |v: Vec<u32>| Tensor::<1, Int>::from_data(TensorData::new(v.clone(), [v.len()]), &d);
        // Width 4 edits words; width 3 falls back to the FP32 closure.
        for width in [4usize, 3] {
            let n = 5;
            let values: Vec<f32> = (0..n * width).map(|i| (i as f32 - 7.) * 0.37).collect();
            let full = Tensor::<2>::from_data(TensorData::new(values, [n, width]), &d);
            let packed = Moment::Full(full).pack();
            let ops = [
                (RowOp::Select(ints(vec![4, 0, 2])), 3),
                (RowOp::ZeroAppend { zero: ints(vec![1, 3]), append: 2 }, n + 2),
            ];
            for (op, rows) in ops {
                let edit = |t: Tensor<2>| match &op {
                    RowOp::Select(i) => t.select(0, i.clone()),
                    RowOp::ZeroAppend { zero, append } => {
                        let t = t.select_assign(0, zero.clone(), Tensor::zeros([zero.dims()[0], width], &d), IndexingUpdateOp::Assign);
                        Tensor::cat(vec![t, Tensor::zeros([*append, width], &d)], 0)
                    }
                };
                let expected = host(edit(packed.clone().unpack())).await;
                let edited = packed.clone().rows(&op, &edit);
                assert!(matches!(edited, Moment::Packed { .. }));
                assert_eq!(edited.dims(), [rows, width]);
                assert_eq!(host(edited.unpack()).await, expected, "width {width}");
            }
        }
    }

    async fn compare<const D: usize>(dims: [usize; D], reduced: bool) {
        let d = device().await;
        let n = dims[0];
        let width: usize = dims[1..].iter().product();
        let mut full = Tensor::<D>::zeros(dims, &d);
        let mut half = Tensor::<D>::zeros(dims, &d);
        let mut a = AdamScaled::new(1e-15);
        a.moments_16 = false;
        let mut b = a.clone();
        b.moments_16 = true;
        let scaling = if D > 1 {
            let mut shape = [1; D];
            shape[1] = dims[1];
            let values: Vec<f32> = (0..dims[1]).map(|i| 1. / (i + 1) as f32).collect();
            Some(Tensor::<D>::from_data(TensorData::new(values, shape), &d))
        } else {
            None
        };
        let mut sa = AdamState::new(scaling.clone(), reduced);
        let mut sb = AdamState::new(scaling, reduced);
        for step in 0..120 {
            let inv: Vec<u32> = (0..n)
                .map(|i| if (i + step) % 3 == 0 { 0 } else { i as u32 + 1 })
                .collect();
            let inv = Tensor::<1, Int>::from_data(TensorData::new(inv, [n]), &d);
            let mut gdims = dims;
            gdims[0] += 1;
            let values: Vec<f32> = (0..(n + 1) * width)
                .map(|i| {
                    if i < width || step > 60 {
                        0.
                    } else {
                        let magnitude = [1e-12, 1e-7, 0.01][i % 3];
                        ((i * 13 + step * 7) as f32).sin() * magnitude
                    }
                })
                .collect();
            let grad = Tensor::<D>::from_data(TensorData::new(values, gdims), &d);
            full = a.step_compact(0.001, full, grad.clone(), inv.clone(), &mut sa);
            half = b.step_compact(0.001, half, grad, inv, &mut sb);
        }
        let full = host(full).await;
        let half = host(half).await;
        let rms = (full
            .iter()
            .zip(&half)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            / full.len() as f32)
            .sqrt();
        assert!(half.iter().all(|x| x.is_finite()));
        assert!(rms < 0.00015, "dims={dims:?} parameter RMS {rms}");
        let ma = host(sa.momentum.unwrap().moment_2.unpack()).await;
        let mb = host(sb.momentum.unwrap().moment_2.unpack()).await;
        for (a, b) in ma.iter().zip(mb) {
            assert!(b > 0. && (b - a).abs() < a.abs() * 0.15, "v {a} vs {b}");
        }
    }

    #[tokio::test]
    async fn host_codec_matches_kernels() {
        let d = device().await;
        let values: Vec<f32> = (0..1001).map(|i| ((i * 37) as f32).sin() * 10f32.powi(i % 40 - 20)).collect();
        let gpu = Moment::Full(Tensor::<1>::from_floats(values.as_slice(), &d)).pack();
        let words = gpu.words().await.unwrap();
        assert_eq!(words, super::host::pack(&values));
        assert_eq!(super::host::unpack(&words, values.len()), host(gpu.unpack()).await);
    }

    /// Host moments in small chunks step bit for bit like device moments,
    /// including odd row counts, a reduced second moment and refine edits.
    async fn host_matches_device<const D: usize>(dims: [usize; D], reduced: bool) {
        use crate::optimization::adam::MomentumState;
        let d = host_device().await;
        let n = dims[0];
        let width: usize = dims[1..].iter().product();
        let mut adam = AdamScaled::new(1e-15);
        adam.moments_16 = true;
        let mut a = Tensor::<D>::zeros(dims, &d);
        let mut b = a.clone();
        let mut sa = AdamState::new(None, reduced);
        let mut sb = AdamState::new(None, reduced);
        let mut vdims = dims;
        if reduced {
            vdims[1..].fill(1);
        }
        sb.momentum = Some(MomentumState {
            moment_1: Moment::host_zeros(dims, 4, &d),
            moment_2: Moment::host_zeros(vdims, 4, &d),
            time: 0,
        });
        let ints = |v: Vec<u32>| Tensor::<1, Int>::from_data(TensorData::new(v.clone(), [v.len()]), &d);
        let mut rows = n;
        for step in 0..30 {
            if step == 12 {
                let keep: Vec<u32> = (0..rows as u32).filter(|i| i % 4 != 1).collect();
                rows = keep.len();
                let op = RowOp::Select(ints(keep));
                for s in [&mut sa, &mut sb] {
                    s.map_momentum(&op, |t| match &op {
                        RowOp::Select(i) => t.select(0, i.clone()),
                        _ => unreachable!(),
                    });
                }
                a = a.select(0, match &op { RowOp::Select(i) => i.clone(), _ => unreachable!() });
                b = b.select(0, match &op { RowOp::Select(i) => i.clone(), _ => unreachable!() });
            }
            let inv: Vec<u32> = (0..rows).map(|i| if (i + step) % 3 == 0 { 0 } else { i as u32 + 1 }).collect();
            let mut gdims = dims;
            gdims[0] = rows + 1;
            let values: Vec<f32> = (0..(rows + 1) * width).map(|i| ((i * 13 + step * 7) as f32).sin() * 0.01).collect();
            let grad = Tensor::<D>::from_data(TensorData::new(values, gdims), &d);
            a = adam.step_compact(0.001, a, grad.clone(), ints(inv.clone()), &mut sa);
            b = adam.step_compact(0.001, b, grad, ints(inv), &mut sb);
        }
        assert_eq!(host(a).await, host(b).await, "dims={dims:?}");
        let (ma, mb) = (sa.momentum.unwrap(), sb.momentum.unwrap());
        assert!(matches!(mb.moment_1, Moment::Host { .. }));
        assert_eq!(ma.moment_1.words().await.unwrap(), mb.moment_1.words().await.unwrap());
        assert_eq!(ma.moment_2.words().await.unwrap(), mb.moment_2.words().await.unwrap());
    }

    #[tokio::test]
    async fn host_moments_match_device_moments() {
        host_matches_device([37, 10], false).await;
        host_matches_device([29, 16, 3], true).await;
        host_matches_device([41], false).await;
    }

    #[tokio::test]
    async fn host_zero_append_matches_packed() {
        let d = host_device().await;
        let ints = |v: Vec<u32>| Tensor::<1, Int>::from_data(TensorData::new(v.clone(), [v.len()]), &d);
        for width in [1usize, 3, 4] {
            let values: Vec<f32> = (0..7 * width).map(|i| i as f32 * 0.25 + 1.).collect();
            let packed = Moment::Full(Tensor::<2>::from_data(TensorData::new(values, [7, width]), &d)).pack();
            let host_moment = Moment::host_from_words(&packed.words().await.unwrap(), [7, width], 2, &d);
            let op = RowOp::ZeroAppend { zero: ints(vec![0, 5]), append: 3 };
            let edit = |t: Tensor<2>| {
                let t = t.select_assign(0, ints(vec![0, 5]), Tensor::zeros([2, width], &d), IndexingUpdateOp::Assign);
                Tensor::cat(vec![t, Tensor::zeros([3, width], &d)], 0)
            };
            let a = packed.rows(&op, &edit);
            let b = host_moment.rows(&op, &edit);
            assert_eq!(b.dims(), [10, width]);
            assert_eq!(a.words().await.unwrap(), b.words().await.unwrap(), "width {width}");
        }
    }

    #[tokio::test]
    async fn adam16_tracks_fp32_for_tiny_gradients_and_hidden_rows() {
        compare([37, 10], false).await;
        compare([29, 16, 3], true).await;
        compare([41], false).await;
    }

    #[tokio::test]
    async fn adam16_stochastic_rounding_keeps_second_moment_decay() {
        use crate::optimization::adam::MomentumState;
        let d = device().await;
        let n = 4097;
        let mut adam = AdamScaled::new(1e-15);
        adam.moments_16 = true;
        let mut state = AdamState::<1>::new(None, false);
        state.momentum = Some(MomentumState {
            moment_1: Moment::Full(Tensor::zeros([n], &d)).pack(),
            moment_2: Moment::Full(Tensor::ones([n], &d)).pack(),
            time: 1,
        });
        let mut p = Tensor::zeros([n], &d);
        for _ in 0..1000 {
            p = adam.step_compact(
                0.,
                p,
                Tensor::zeros([1], &d),
                Tensor::<1, Int>::zeros([n], &d),
                &mut state,
            );
        }
        let values = host(state.momentum.unwrap().moment_2.unpack()).await;
        let mean = values.iter().sum::<f32>() / n as f32;
        assert!(
            (mean - 0.999f32.powi(1000)).abs() < 0.005,
            "decay mean {mean}"
        );
        assert!(values.iter().all(|v| *v > 0. && *v < 0.6));
    }

    #[tokio::test]
    #[ignore = "host transfer timing probe; run alone on an idle GPU"]
    async fn host_transfer_probe() {
        let d = device().await;
        for mib in [8usize, 32, 128] {
            let n = mib << 18;
            let words = vec![7u32; n];
            let reps = 1024 / mib;
            let t = std::time::Instant::now();
            for _ in 0..reps {
                std::hint::black_box(words.clone());
            }
            let clone = t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            let mut last = None;
            for _ in 0..reps {
                last = Some(Tensor::<1, Int>::from_data(TensorData::new(words.clone(), [n]), (&d, DType::U32)));
                d.sync().unwrap();
            }
            let up = t.elapsed().as_secs_f64() - clone;
            let src = last.unwrap();
            let t = std::time::Instant::now();
            for _ in 0..reps {
                std::hint::black_box(src.clone().into_data().try_into_vec::<u32>().unwrap());
            }
            let down = t.elapsed().as_secs_f64();
            let gb = (reps * n * 4) as f64 / 1e9;
            eprintln!("HOST_PROBE chunk_mib={mib} clone_gbps={:.1} upload_gbps={:.2} readback_gbps={:.2}", gb / clone, gb / up, gb / down);
        }
    }

    #[tokio::test]
    #[ignore = "host moment step timing probe; run alone on an idle GPU"]
    async fn host_step_probe() {
        use crate::optimization::adam::MomentumState;
        let d = host_device().await;
        let n = 4_500_000;
        let mut adam = AdamScaled::new(1e-15);
        adam.moments_16 = true;
        let mut state = AdamState::new(None, true);
        let rows = super::host_chunk_rows(48);
        state.momentum = Some(MomentumState {
            moment_1: Moment::host_zeros([n, 16, 3], rows, &d),
            moment_2: Moment::host_zeros([n, 1, 1], rows, &d),
            time: 0,
        });
        let mut p = Tensor::<3>::zeros([n, 16, 3], &d);
        let g = Tensor::<3>::ones([n + 1, 16, 3], &d) * 1e-5;
        let inv = Tensor::<1, Int>::arange(1..n as i64 + 1, &d);
        for i in 0..8 {
            d.sync().unwrap();
            let t = std::time::Instant::now();
            p = adam.step_compact(0.001, p, g.clone(), inv.clone(), &mut state);
            d.sync().unwrap();
            eprintln!("HOST_STEP_PROBE step {i}: {:.1} ms", t.elapsed().as_secs_f64() * 1000.);
        }
    }

    #[tokio::test]
    #[ignore = "raw wgpu transfer timing probe; run alone on an idle GPU"]
    async fn raw_transfer_probe() {
        let ctx = crate::gpu::context::initialize().await.unwrap();
        let (dev, queue) = (&ctx.raw_device, &ctx.queue);
        let wait = || dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        for mib in [32u64, 128] {
            let size = mib << 20;
            let reps = 2048 / mib as usize;
            let host: Vec<u8> = vec![3; size as usize];
            let mut sink: Vec<u8> = vec![0; size as usize];
            let buf = |usage, label| dev.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
            let device_buf = buf(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC, "device");
            let up = buf(wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC, "up");
            let down = buf(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, "down");
            let gbps = |t: std::time::Instant| (reps as u64 * size) as f64 / 1e9 / t.elapsed().as_secs_f64();
            // a) queue.write_buffer
            let t = std::time::Instant::now();
            for _ in 0..reps {
                queue.write_buffer(&device_buf, 0, &host);
                queue.submit([]);
                wait();
            }
            let write_buffer = gbps(t);
            // b) persistent MAP_WRITE staging, memcpy then DMA
            let t = std::time::Instant::now();
            let mut memcpy_up = 0.0;
            for _ in 0..reps {
                up.slice(..).map_async(wgpu::MapMode::Write, |r| r.unwrap());
                wait();
                let c = std::time::Instant::now();
                up.slice(..).get_mapped_range_mut().unwrap().copy_from_slice(&host);
                memcpy_up += c.elapsed().as_secs_f64();
                up.unmap();
                let mut e = dev.create_command_encoder(&Default::default());
                e.copy_buffer_to_buffer(&up, 0, &device_buf, 0, size);
                queue.submit([e.finish()]);
                wait();
            }
            let staged_up = gbps(t);
            // c) DMA to persistent MAP_READ buffer, then memcpy out
            let t = std::time::Instant::now();
            let mut memcpy_down = 0.0;
            for _ in 0..reps {
                let mut e = dev.create_command_encoder(&Default::default());
                e.copy_buffer_to_buffer(&device_buf, 0, &down, 0, size);
                queue.submit([e.finish()]);
                down.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
                wait();
                let c = std::time::Instant::now();
                sink.copy_from_slice(&down.slice(..).get_mapped_range().unwrap());
                memcpy_down += c.elapsed().as_secs_f64();
                down.unmap();
            }
            let staged_down = gbps(t);
            let gb = (reps as u64 * size) as f64 / 1e9;
            eprintln!(
                "RAW_PROBE chunk_mib={mib} write_buffer={write_buffer:.2} staged_up={staged_up:.2} (memcpy {:.1}) staged_down={staged_down:.2} (memcpy {:.1}) GB/s",
                gb / memcpy_up, gb / memcpy_down
            );
            std::hint::black_box(&sink);
        }
    }

    #[tokio::test]
    #[ignore = "2M splat timing probe; run alone on an idle GPU"]
    async fn adam16_bandwidth_probe() {
        let d = device().await;
        let n = 2_000_000;
        for enabled in [false, true, true, false] {
            let mut adam = AdamScaled::new(1e-15);
            adam.moments_16 = enabled;
            let mut state = AdamState::new(None, true);
            let mut p = Tensor::<3>::zeros([n, 16, 3], &d);
            let g = Tensor::<3>::ones([n + 1, 16, 3], &d) * 1e-5;
            let inv = Tensor::<1, Int>::arange(1..n as i64 + 1, &d);
            for _ in 0..10 {
                p = adam.step_compact(0.001, p, g.clone(), inv.clone(), &mut state);
            }
            d.sync().unwrap();
            let start = std::time::Instant::now();
            for _ in 0..100 {
                p = adam.step_compact(0.001, p, g.clone(), inv.clone(), &mut state);
            }
            d.sync().unwrap();
            eprintln!(
                "ADAM16_PROBE enabled={enabled} sh_ms={:.3}",
                start.elapsed().as_secs_f64() * 10.
            );
            let actual = host(p.slice(burn::tensor::s![0..1, .., ..])).await;
            assert!(actual.iter().all(|v| v.is_finite()));
        }
    }

    #[tokio::test]
    async fn selective_adam16_updates_visible_and_preserves_invisible() {
        let d = device().await;
        let n = 17usize;
        let mut adam = AdamScaled::new(1e-15);
        adam.moments_16 = true;

        // 1) Transforms [n, 10] with reduced=false
        let mut p_dense = Tensor::<2>::zeros([n, 10], &d);
        let mut p_sel = Tensor::<2>::zeros([n, 10], &d);
        let mut s_dense = AdamState::<2>::new(None, false);
        let mut s_sel = AdamState::<2>::new(None, false);
        let inv_all = Tensor::<1, Int>::from_data(
            TensorData::new((1..=n as u32).collect::<Vec<_>>(), [n]),
            &d,
        );
        let vis_all = Tensor::<1>::ones([n], &d);
        let g1_vals: Vec<f32> = (0..(n + 1) * 10)
            .map(|i| if i < 10 { 0. } else { ((i * 19) as f32).sin() * 0.02 })
            .collect();
        let g1 = Tensor::<2>::from_data(TensorData::new(g1_vals, [n + 1, 10]), &d);

        // Step 1: all rows visible to populate nonzero moments everywhere.
        p_dense = adam.step_compact_color(0.01, p_dense, g1.clone(), inv_all.clone(), None, None, &mut s_dense);
        p_sel = adam.step_compact_color(0.01, p_sel, g1.clone(), inv_all.clone(), Some(&vis_all), None, &mut s_sel);
        let p_before = host(p_sel.clone()).await;
        let m1_before = host(s_sel.momentum.as_ref().unwrap().moment_1.clone().unpack()).await;
        let m2_before = host(s_sel.momentum.as_ref().unwrap().moment_2.clone().unpack()).await;

        // Step 2: only even rows visible; odd rows have inv > 0 (or inv == 0) but visible == 0.
        let vis_half_vec: Vec<f32> = (0..n).map(|r| if r % 2 == 0 { 1.0 } else { 0.0 }).collect();
        let vis_half = Tensor::<1>::from_floats(vis_half_vec.as_slice(), &d);
        let g2_vals: Vec<f32> = (0..(n + 1) * 10)
            .map(|i| if i < 10 { 0. } else { ((i * 23 + 5) as f32).cos() * 0.03 })
            .collect();
        let g2 = Tensor::<2>::from_data(TensorData::new(g2_vals, [n + 1, 10]), &d);
        p_dense = adam.step_compact_color(0.01, p_dense, g2.clone(), inv_all.clone(), None, None, &mut s_dense);
        p_sel = adam.step_compact_color(0.01, p_sel, g2, inv_all.clone(), Some(&vis_half), None, &mut s_sel);

        let p_dense_v = host(p_dense).await;
        let p_sel_v = host(p_sel).await;
        let m1_after = host(s_sel.momentum.as_ref().unwrap().moment_1.clone().unpack()).await;
        let m2_after = host(s_sel.momentum.as_ref().unwrap().moment_2.clone().unpack()).await;
        for r in 0..n {
            for c in 0..10 {
                let idx = r * 10 + c;
                if r % 2 == 0 {
                    assert!(
                        (p_sel_v[idx] - p_dense_v[idx]).abs() < 1e-6,
                        "visible transform row {r} col {c}: {} vs {}",
                        p_sel_v[idx],
                        p_dense_v[idx]
                    );
                } else {
                    assert_eq!(p_sel_v[idx], p_before[idx], "invisible param row {r} changed");
                    assert_eq!(m1_after[idx], m1_before[idx], "invisible m1 row {r} changed");
                    assert_eq!(m2_after[idx], m2_before[idx], "invisible m2 row {r} changed");
                }
            }
        }

        // 2) SH [n, 16, 3] with reduced=true, color=Some(...), scale_div=3 (exercises sh_step_selective)
        let scaling_vec: Vec<f32> = (0..16).map(|k| if k == 0 { 1.0 } else { 0.05 }).collect();
        let scaling = Tensor::<1>::from_floats(scaling_vec.as_slice(), &d).reshape([1, 16, 1]);
        let means_vals: Vec<f32> = (0..n * 10)
            .map(|i| ((i * 11 + 3) as f32).sin() * 2.0 + 0.5)
            .collect();
        let means = Tensor::<2>::from_data(TensorData::new(means_vals, [n, 10]), &d);
        let color = ColorGrad {
            means,
            camera: [0.25, -0.5, 3.0],
            eval_coeffs: 16,
        };
        let mut sh_dense = Tensor::<3>::zeros([n, 16, 3], &d);
        let mut sh_sel = Tensor::<3>::zeros([n, 16, 3], &d);
        let mut sh_sd = AdamState::<3>::new(Some(scaling.clone()), true);
        let mut sh_ss = AdamState::<3>::new(Some(scaling), true);
        let cg1_vals: Vec<f32> = (0..(n + 1) * 3)
            .map(|i| if i < 3 { 0. } else { ((i * 31) as f32).sin() * 0.05 })
            .collect();
        let cg1 = Tensor::<3>::from_data(TensorData::new(cg1_vals, [n + 1, 1, 3]), &d);
        sh_dense = adam.step_compact_color(0.01, sh_dense, cg1.clone(), inv_all.clone(), None, Some(&color), &mut sh_sd);
        sh_sel = adam.step_compact_color(0.01, sh_sel, cg1, inv_all.clone(), Some(&vis_all), Some(&color), &mut sh_ss);
        let sh_before = host(sh_sel.clone()).await;
        let shm1_before = host(sh_ss.momentum.as_ref().unwrap().moment_1.clone().unpack()).await;
        let shm2_before = host(sh_ss.momentum.as_ref().unwrap().moment_2.clone().unpack()).await;

        let cg2_vals: Vec<f32> = (0..(n + 1) * 3)
            .map(|i| if i < 3 { 0. } else { ((i * 17 + 9) as f32).cos() * 0.04 })
            .collect();
        let cg2 = Tensor::<3>::from_data(TensorData::new(cg2_vals, [n + 1, 1, 3]), &d);
        sh_dense = adam.step_compact_color(0.01, sh_dense, cg2.clone(), inv_all.clone(), None, Some(&color), &mut sh_sd);
        sh_sel = adam.step_compact_color(0.01, sh_sel, cg2, inv_all, Some(&vis_half), Some(&color), &mut sh_ss);

        let sh_dense_v = host(sh_dense).await;
        let sh_sel_v = host(sh_sel).await;
        let shm1_after = host(sh_ss.momentum.as_ref().unwrap().moment_1.clone().unpack()).await;
        let shm2_after = host(sh_ss.momentum.as_ref().unwrap().moment_2.clone().unpack()).await;
        for r in 0..n {
            if r % 2 == 0 {
                for c in 0..48 {
                    let idx = r * 48 + c;
                    assert!(
                        (sh_sel_v[idx] - sh_dense_v[idx]).abs() < 1e-4,
                        "visible SH row {r} col {c}: {} vs {}",
                        sh_sel_v[idx],
                        sh_dense_v[idx]
                    );
                }
            } else {
                for c in 0..48 {
                    let idx = r * 48 + c;
                    assert_eq!(sh_sel_v[idx], sh_before[idx], "invisible SH param row {r} changed");
                    assert_eq!(shm1_after[idx], shm1_before[idx], "invisible SH m1 row {r} changed");
                }
                assert_eq!(shm2_after[r], shm2_before[r], "invisible SH m2 row {r} changed");
            }
        }
    }

    #[tokio::test]
    async fn adam16_bounds_step_when_second_moment_underflows() {
        use crate::optimization::adam::MomentumState;
        let d = device().await;
        let n = 4usize;
        let mut adam = AdamScaled::new(1e-15);
        adam.moments_16 = true;
        let mut sh = Tensor::<3>::zeros([n, 16, 3], &d);
        let mut state = AdamState::<3>::new(None, true);
        // Simulate nonzero first moment while reduced second moment `v` underflowed to 0.
        state.momentum = Some(MomentumState {
            moment_1: Moment::Full(Tensor::<3>::ones([n, 16, 3], &d) * 1e-4).pack(),
            moment_2: Moment::Full(Tensor::<3>::zeros([n, 1, 1], &d)).pack(),
            time: 1000,
        });
        let inv = Tensor::<1, Int>::from_data(TensorData::new(vec![1u32, 2, 3, 4], [n]), &d);
        let vis = Tensor::<1>::ones([n], &d);
        let means = Tensor::<2>::from_data(
            TensorData::new((0..n * 10).map(|i| if i % 10 < 3 { 1.0f32 } else { 0.0 }).collect::<Vec<_>>(), [n, 10]),
            &d,
        );
        let color = ColorGrad { means, camera: [0.0, 0.0, 0.0], eval_coeffs: 16 };
        // Tiny gradient whose square underflows `v` to 0 while `m` stays nonzero.
        let grad = Tensor::<3>::ones([n + 1, 1, 3], &d) * 1e-22;
        sh = adam.step_compact_color(0.0025, sh, grad, inv, Some(&vis), Some(&color), &mut state);
        let vals = host(sh).await;
        assert!(vals.iter().all(|v| v.is_finite() && v.abs() <= 1.0), "unbounded SH update: max={}", vals.iter().fold(0.0f32, |a, b| a.max(b.abs())));
    }
}
