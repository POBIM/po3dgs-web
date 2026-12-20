//! Position noise for nearly transparent visible splats, applied after Adam.
//!
//! One in-place kernel: it reads each splat's position, scales, opacity and
//! floor once and draws its own normals from a counter hash, instead of
//! building a full `[N, 10]` folded copy, a noise tensor and a new
//! transforms buffer every step.
use crate::rendering::Splats;
use burn::backend::{Backend, TensorMetadata, tensor::FloatTensor};
use burn::tensor::{Device, Tensor};
use burn_cubecl::{CubeBackend, kernel::into_contiguous};

#[burn::backend::backend_extension(Cube, Fusion)]
pub trait PerturbOps: Backend {
    /// Returns the updated `[N, 10]` transforms (in place when unshared).
    #[allow(clippy::too_many_arguments)]
    #[fusion(dtype = transforms, shape = transforms)]
    fn perturb_means(
        transforms: FloatTensor<Self>,
        raw_opacities: FloatTensor<Self>,
        min_scale: FloatTensor<Self>,
        visible: FloatTensor<Self>,
        has_min_scale: bool,
        step_scale: f32,
        clamp: f32,
        seed: u32,
        unit_noise: bool,
    ) -> FloatTensor<Self>;

    /// Flattens the smallest scale axis of visible opaque splats toward `s_min / s_mid <= target`.
    #[allow(clippy::too_many_arguments)]
    #[fusion(dtype = transforms, shape = transforms)]
    fn flatten_thin_axis(
        transforms: FloatTensor<Self>,
        raw_opacities: FloatTensor<Self>,
        min_scale: FloatTensor<Self>,
        visible: FloatTensor<Self>,
        has_min_scale: bool,
        rate: f32,
        target_log_ratio: f32,
        min_opacity: f32,
    ) -> FloatTensor<Self>;
}

mod kernels {
    use burn::cubecl;
    use burn::cubecl::{cube, prelude::*};

    /// PCG output hash of a 32-bit counter.
    #[cube]
    fn hash(v: u32) -> u32 {
        let state = v * 747796405u32 + 2891336453u32;
        let word = ((state >> ((state >> 28u32) + 4u32)) ^ state) * 277803737u32;
        (word >> 22u32) ^ word
    }

    /// Uniform in (0, 1].
    #[cube]
    fn uniform(v: u32) -> f32 {
        ((hash(v) >> 8u32) + 1u32) as f32 * (1.0f32 / 16777216.0f32)
    }

    #[cube(launch, launch_unchecked)]
    #[allow(clippy::too_many_arguments)]
    pub fn perturb_means(
        transforms: &mut Tensor<f32>,
        raw_opacities: &Tensor<f32>,
        min_scale: &Tensor<f32>,
        visible: &Tensor<f32>,
        rows: u32,
        step_scale: f32,
        clamp_to: f32,
        seed: u32,
        #[comptime] has_min_scale: bool,
        #[comptime] unit_noise: bool,
    ) {
        let row = ABSOLUTE_POS as u32;
        if row >= rows {
            terminate!();
        }
        if visible[row as usize] == 0.0f32 {
            terminate!();
        }
        let base = (row * 10u32) as usize;
        let mut opacity = 1.0f32 / (1.0f32 + f32::exp(-raw_opacities[row as usize]));
        if has_min_scale {
            // Energy compensation of the 3D filter, as in `fold_min_scale`.
            let f = min_scale[row as usize];
            let f2 = f * f;
            let mut log_ratio = 0.0f32;
            #[unroll]
            for k in 0..3u32 {
                let ls = transforms[base + 7 + k as usize];
                log_ratio += ls - f32::ln(f32::exp(ls * 2.0f32) + f2) * 0.5f32;
            }
            opacity = clamp(opacity * f32::exp(log_ratio), 1e-6f32, 1.0f32 - 1e-6f32);
        }
        let inv_opac = clamp(1.0f32 - opacity, 1e-6f32, 1.0f32);
        let weight = clamp(f32::powf(inv_opac, 150.0f32), 0.0f32, 1.0f32)
            * visible[row as usize];
        let scale = weight * step_scale;
        // Box–Muller: two pairs of uniforms give three normals.
        let key = hash(seed ^ hash(row));
        let mut n0 = 1.0f32;
        let mut n1 = 1.0f32;
        let mut n2 = 1.0f32;
        if !unit_noise {
            let r0 = f32::sqrt(-2.0f32 * f32::ln(uniform(key)));
            let a0 = 6.2831855f32 * uniform(key + 1u32);
            let r1 = f32::sqrt(-2.0f32 * f32::ln(uniform(key + 2u32)));
            let a1 = 6.2831855f32 * uniform(key + 3u32);
            n0 = r0 * f32::cos(a0);
            n1 = r0 * f32::sin(a0);
            n2 = r1 * f32::cos(a1);
        }
        transforms[base] += clamp(n0 * scale, -clamp_to, clamp_to);
        transforms[base + 1] += clamp(n1 * scale, -clamp_to, clamp_to);
        transforms[base + 2] += clamp(n2 * scale, -clamp_to, clamp_to);
    }

    #[cube(launch, launch_unchecked)]
    #[allow(clippy::too_many_arguments)]
    pub fn flatten_thin_axis(
        transforms: &mut Tensor<f32>,
        raw_opacities: &Tensor<f32>,
        min_scale: &Tensor<f32>,
        visible: &Tensor<f32>,
        rows: u32,
        rate: f32,
        target_log_ratio: f32,
        min_opacity: f32,
        #[comptime] has_min_scale: bool,
    ) {
        let row = ABSOLUTE_POS as u32;
        if row >= rows {
            terminate!();
        }
        if visible[row as usize] == 0.0f32 {
            terminate!();
        }
        let opacity = 1.0f32 / (1.0f32 + f32::exp(-raw_opacities[row as usize]));
        if opacity < min_opacity {
            terminate!();
        }
        let base = (row * 10u32) as usize;
        let l0 = transforms[base + 7];
        let l1 = transforms[base + 8];
        let l2 = transforms[base + 9];
        let mut min_k = 0u32;
        let mut l_min = l0;
        if l1 < l_min {
            l_min = l1;
            min_k = 1u32;
        }
        if l2 < l_min {
            l_min = l2;
            min_k = 2u32;
        }
        let mut l_max = l0;
        if l1 > l_max {
            l_max = l1;
        }
        if l2 > l_max {
            l_max = l2;
        }
        let l_mid = (l0 + l1 + l2) - l_min - l_max;
        // Skip already-elongated needles (s_max / s_mid > 4.0) so we only flatten surface discs
        // instead of crushing streaks into razor blades.
        if l_max - l_mid > 1.3862944f32 {
            terminate!();
        }
        let target = l_mid + target_log_ratio;
        if l_min > target {
            let mut next = l_min - rate * (l_min - target);
            if has_min_scale {
                let f = min_scale[row as usize];
                if f > 1e-7f32 {
                    let floor = f32::ln(f);
                    if next < floor {
                        next = if l_min < floor { l_min } else { floor };
                    }
                }
            }
            transforms[base + 7 + min_k as usize] = next;
        }
    }
}

impl PerturbOps for CubeBackend {
    #[allow(clippy::too_many_arguments)]
    fn perturb_means(
        transforms: FloatTensor<Self>,
        raw_opacities: FloatTensor<Self>,
        min_scale: FloatTensor<Self>,
        visible: FloatTensor<Self>,
        has_min_scale: bool,
        step_scale: f32,
        clamp: f32,
        seed: u32,
        unit_noise: bool,
    ) -> FloatTensor<Self> {
        use burn::cubecl::{calculate_cube_count_elemwise, prelude::CubeDim};
        let mut transforms = into_contiguous(transforms);
        if !transforms.can_mut() {
            transforms = transforms.copy();
        }
        let raw_opacities = into_contiguous(raw_opacities);
        let min_scale = into_contiguous(min_scale);
        let visible = into_contiguous(visible);
        let rows = transforms.shape().as_slice()[0];
        let cube_dim = CubeDim::new_1d(256);
        crate::gpu::launch_kernel!(kernels::perturb_means, [],
            &transforms.client,
            calculate_cube_count_elemwise(&transforms.client, rows, cube_dim),
            cube_dim,
            transforms.clone().into_tensor_arg(),
            raw_opacities.into_tensor_arg(),
            min_scale.into_tensor_arg(),
            visible.into_tensor_arg(),
            rows as u32,
            step_scale,
            clamp,
            seed,
            has_min_scale,
            unit_noise,
        );
        transforms
    }

    #[allow(clippy::too_many_arguments)]
    fn flatten_thin_axis(
        transforms: FloatTensor<Self>,
        raw_opacities: FloatTensor<Self>,
        min_scale: FloatTensor<Self>,
        visible: FloatTensor<Self>,
        has_min_scale: bool,
        rate: f32,
        target_log_ratio: f32,
        min_opacity: f32,
    ) -> FloatTensor<Self> {
        use burn::cubecl::{calculate_cube_count_elemwise, prelude::CubeDim};
        let mut transforms = into_contiguous(transforms);
        if !transforms.can_mut() {
            transforms = transforms.copy();
        }
        let raw_opacities = into_contiguous(raw_opacities);
        let min_scale = into_contiguous(min_scale);
        let visible = into_contiguous(visible);
        let rows = transforms.shape().as_slice()[0];
        let cube_dim = CubeDim::new_1d(256);
        crate::gpu::launch_kernel!(kernels::flatten_thin_axis, [],
            &transforms.client,
            calculate_cube_count_elemwise(&transforms.client, rows, cube_dim),
            cube_dim,
            transforms.clone().into_tensor_arg(),
            raw_opacities.into_tensor_arg(),
            min_scale.into_tensor_arg(),
            visible.into_tensor_arg(),
            rows as u32,
            rate,
            target_log_ratio,
            min_opacity,
            has_min_scale,
        );
        transforms
    }
}

fn perturb(mut splats: Splats, visible: Tensor<1>, step_scale: f32, clamp: f32, seed: u32, unit_noise: bool) -> Splats {
    let (min_scale, has_min_scale) = splats.min_scale_arg();
    let raw_opacities = splats.raw_opacities.val().inner();
    splats.transforms = splats.transforms.map(|t| {
        let out = <burn::backend::Dispatch as PerturbOps>::perturb_means(
            t.inner().into_dispatch(),
            raw_opacities.into_dispatch(),
            min_scale.inner().into_dispatch(),
            visible.into_dispatch(),
            has_min_scale,
            step_scale,
            clamp,
            seed,
            unit_noise,
        );
        Tensor::from_inner(Tensor::from_dispatch(out)).require_grad()
    });
    splats
}

pub(crate) fn apply(
    splats: Splats,
    visible: Tensor<1>,
    lr_mean: f64,
    scene_scale: f32,
    mean_noise_weight: f32,
    seed: u64,
    _inner: &Device,
) -> Splats {
    let seed = (seed ^ (seed >> 32)) as u32;
    perturb(splats, visible, lr_mean as f32 * mean_noise_weight, scene_scale, seed, false)
}

/// Target thin-axis ratio `s_min / s_mid <= 0.25` (disc surfel regime).
const FLATNESS_TARGET_RATIO: f32 = 0.25;
/// Skip low-opacity exploring splats so newborn geometry can still form freely.
const FLATNESS_MIN_OPACITY: f32 = 0.1;

/// Gently flattens the thinnest scale axis of visible opaque splats in place on GPU.
pub(crate) fn flatten(mut splats: Splats, visible: Tensor<1>, rate: f32) -> Splats {
    let (min_scale, has_min_scale) = splats.min_scale_arg();
    let raw_opacities = splats.raw_opacities.val().inner();
    let target_log_ratio = FLATNESS_TARGET_RATIO.ln();
    splats.transforms = splats.transforms.map(|t| {
        let out = <burn::backend::Dispatch as PerturbOps>::flatten_thin_axis(
            t.inner().into_dispatch(),
            raw_opacities.into_dispatch(),
            min_scale.inner().into_dispatch(),
            visible.into_dispatch(),
            has_min_scale,
            rate.clamp(0.0, 1.0),
            target_log_ratio,
            FLATNESS_MIN_OPACITY,
        );
        Tensor::from_inner(Tensor::from_dispatch(out)).require_grad()
    });
    splats
}

#[cfg(test)]
mod tests {
    use crate::rendering::Splats;
    use burn::module::Module;
    use burn::tensor::{Device, Tensor, s};
    use rand::{RngExt, SeedableRng};

    /// The tensor form this kernel replaced, with the noise passed in.
    fn reference(mut splats: Splats, visible: Tensor<1>, step: f32, clamp: f32, noise: Tensor<2>) -> Splats {
        let weight: Tensor<1> = 1.0f32 - splats.valid().opacities();
        let weight = weight.powi_scalar(150.).clamp(0., 1.) * visible;
        let delta = (noise * weight.unsqueeze_dim(1) * step).clamp(-clamp, clamp);
        splats.transforms = splats.transforms.map(|t| {
            let raw = t.inner();
            let pos = raw.clone().slice(s![.., 0..3]) + delta;
            Tensor::from_inner(raw.slice_assign(s![.., 0..3], pos)).require_grad()
        });
        splats
    }

    async fn host<const D: usize>(t: Tensor<D>) -> Vec<f32> {
        t.into_data_async().await.unwrap().try_into_vec::<f32>().unwrap()
    }

    fn splats(d: &Device, n: usize, floor: bool, rng: &mut rand::rngs::StdRng) -> Splats {
        let means: Vec<f32> = (0..n * 3).map(|_| rng.random_range(-1.0..1.0)).collect();
        let rot: Vec<f32> = (0..n).flat_map(|_| [1.0f32, 0., 0., 0.]).collect();
        let scales: Vec<f32> = (0..n * 3).map(|_| rng.random_range(-6.0..-1.0)).collect();
        let opac: Vec<f32> = (0..n).map(|_| rng.random_range(-12.0..4.0)).collect();
        let s = Splats::from_raw(means, rot, scales, vec![0.0; n * 48], opac, crate::model::splats::SplatRenderMode::Default, d);
        if floor {
            let f: Vec<f32> = (0..n).map(|_| rng.random_range(0.0..0.05)).collect();
            s.with_min_scale(Tensor::<1>::from_floats(f.as_slice(), &d.clone().inner()))
        } else {
            s
        }
    }

    #[tokio::test]
    async fn kernel_matches_tensor_reference_with_unit_noise() {
        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        let mut rng = rand::rngs::StdRng::seed_from_u64(11);
        for floor in [false, true] {
            let n = 2000;
            let base = splats(&d, n, floor, &mut rng);
            let vis: Vec<f32> = (0..n).map(|i| if i % 4 == 0 { 0.0 } else { 1.0 }).collect();
            let vis = Tensor::<1>::from_floats(vis.as_slice(), &d.clone().inner());
            let fast = super::perturb(base.clone(), vis.clone(), 0.02, 0.01, 5, true);
            let slow = reference(base, vis, 0.02, 0.01, Tensor::ones([n, 3], &d.clone().inner()));
            let (a, b) = (host(fast.transforms.val().inner()).await, host(slow.transforms.val().inner()).await);
            for (i, (x, y)) in a.iter().zip(&b).enumerate() {
                assert!((x - y).abs() <= 1e-6, "floor {floor} [{i}] {x} vs {y}");
            }
        }
    }

    #[tokio::test]
    async fn hashed_noise_is_standard_normal_and_keyed_by_seed() {
        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        let n = 200_000;
        let zeros = vec![0.0f32; n * 3];
        let rot: Vec<f32> = (0..n).flat_map(|_| [1.0f32, 0., 0., 0.]).collect();
        // Fully transparent splats get weight 1, so the delta is the raw normal.
        let base = Splats::from_raw(zeros.clone(), rot, vec![-3.0; n * 3], vec![0.0; n * 48], vec![-40.0; n], crate::model::splats::SplatRenderMode::Default, &d);
        let vis = Tensor::<1>::ones([n], &d.clone().inner());
        let draw = |seed| super::perturb(base.clone(), vis.clone(), 1.0, 100.0, seed, false);
        let a = host(draw(1).transforms.val().inner().slice(s![.., 0..3])).await;
        let b = host(draw(2).transforms.val().inner().slice(s![.., 0..3])).await;
        let mean = a.iter().map(|v| *v as f64).sum::<f64>() / a.len() as f64;
        let var = a.iter().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>() / a.len() as f64;
        assert!(mean.abs() < 0.01, "mean {mean}");
        assert!((var - 1.0).abs() < 0.02, "var {var}");
        let tail = a.iter().filter(|v| v.abs() > 3.0).count() as f64 / a.len() as f64;
        assert!((tail - 0.0027).abs() < 0.001, "3-sigma tail {tail}");
        assert!(a.iter().zip(&b).filter(|(x, y)| x == y).count() < 10, "seeds must differ");
    }

    #[tokio::test]
    async fn flatten_thin_axis_shrinks_only_thick_visible_opaque_splats_respecting_floor() {
        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        let means = vec![0.0f32; 5 * 3];
        let rot: Vec<f32> = (0..5).flat_map(|_| [1.0f32, 0., 0., 0.]).collect();
        // 0: thick visible opaque disc-like (0.5, 0.4, 0.3) -> l_min=ln(0.3) shrinks toward ln(0.4*0.25)=ln(0.1), clamped by floor 0.2
        // 1: already flat visible opaque (0.5, 0.4, 0.05) -> untouched
        // 2: thick invisible opaque -> untouched
        // 3: thick visible faint (opac < 0.1) -> untouched
        // 4: elongated needle (s_max/s_mid = 1.2/0.2 = 6 > 4) -> untouched
        let scales = vec![
            0.5f32.ln(), 0.4f32.ln(), 0.3f32.ln(),
            0.5f32.ln(), 0.4f32.ln(), 0.05f32.ln(),
            0.5f32.ln(), 0.4f32.ln(), 0.3f32.ln(),
            0.5f32.ln(), 0.4f32.ln(), 0.3f32.ln(),
            1.2f32.ln(), 0.2f32.ln(), 0.15f32.ln(),
        ];
        let opac = vec![2.0f32, 2.0, 2.0, -4.0, 2.0];
        let base = Splats::from_raw(
            means,
            rot,
            scales.clone(),
            vec![0.0; 5 * 48],
            opac,
            crate::model::splats::SplatRenderMode::Default,
            &d,
        )
        .with_min_scale(Tensor::<1>::from_floats([0.2f32, 0.01, 0.01, 0.01, 0.01], &d.clone().inner()));
        let vis = Tensor::<1>::from_floats([1.0f32, 1.0, 0.0, 1.0, 1.0], &d.clone().inner());
        let out = super::flatten(base, vis, 0.5);
        let t = host(out.transforms.val().inner()).await;
        // Row 0: half-way from ln(0.3) to ln(0.1) is ln(sqrt(0.03))≈-1.753, clamped by floor ln(0.2)≈-1.609
        assert!((t[7] - 0.5f32.ln()).abs() < 1e-6);
        assert!((t[8] - 0.4f32.ln()).abs() < 1e-6);
        assert!((t[9] - 0.2f32.ln()).abs() < 1e-5, "got {}", t[9]);
        // Rows 1, 2, 3, 4 untouched
        for r in 1..5 {
            for k in 0..3 {
                assert!((t[r * 10 + 7 + k] - scales[r * 3 + k]).abs() < 1e-6, "row {r} axis {k}");
            }
        }
    }
}
