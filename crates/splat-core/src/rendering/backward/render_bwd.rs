// SPDX-License-Identifier: Apache-2.0
// Modified by POSplats; see NOTICE.
use crate::gpu::create_tensor;
use crate::model::splats::SplatRenderMode;
use crate::rendering::kernels::types::RasterizeUniformsLaunch;
use crate::rendering::kernels::unscented::Projection;
use crate::rendering::sh::sh_coeffs_for_degree;
use burn::backend::TensorMetadata;
use burn::backend::ops::FloatTensorOps;
use burn::backend::tensor::{FloatTensor, IntTensor};
use burn::cubecl::CubeCount;
use burn::cubecl::CubeDim;
use burn::cubecl::calculate_cube_count_elemwise;
use burn::cubecl::features::AtomicUsage;
use burn::cubecl::ir::{ElemType, FloatKind, Type};
use burn::tensor::DType;
use burn_cubecl::CubeBackend;
use burn_cubecl::{cubecl::zspace::metadata::Metadata, kernel::into_contiguous, tensor::CubeTensor};
use glam::{Vec3, uvec2};

use crate::rendering::backward::burn_glue::{SplatBwdOps, SplatGrads};
use crate::rendering::backward::kernels;
use crate::rendering::shaders::helpers::ProjectUniforms;

impl SplatBwdOps for CubeBackend {
    fn rasterize_bwd(
        out_img: FloatTensor<Self>,
        projected_splats: FloatTensor<Self>,
        compact_gid_from_isect: IntTensor<Self>,
        tile_offsets: IntTensor<Self>,
        background: Vec3,
        img_size: glam::UVec2,
        v_output: FloatTensor<Self>,
        error_map: FloatTensor<Self>,
        ray_entropy: FloatTensor<Self>,
        entropy_weights: FloatTensor<Self>,
        smooth_cutoff: bool,
        error_growth: bool,
        entropy_reg: bool,
        sub_stride: u32,
        sub_phase: u32,
        project_uniforms: ProjectUniforms,
    ) -> FloatTensor<Self> {
        let _span = tracing::trace_span!("rasterize_bwd").entered();

        let v_output = into_contiguous(v_output);
        let error_map = into_contiguous(error_map);
        let ray_entropy = into_contiguous(ray_entropy);
        let entropy_weights = into_contiguous(entropy_weights);
        let device = out_img.device.clone();
        let num_visible = projected_splats.shape()[0];
        let client = projected_splats.client.clone();

        // Sparse [num_visible, 10] indexed by compact_gid.
        let v_combined = crate::gpu::create_zeros_f32([num_visible, Projection::gradient_lanes(project_uniforms.projection.projected_lanes())], &device);

        let tile_bounds = uvec2(
            img_size
                .x
                .div_ceil(crate::rendering::shaders::helpers::TILE_WIDTH),
            img_size
                .y
                .div_ceil(crate::rendering::shaders::helpers::TILE_WIDTH),
        );

        let hard_floats = client
            .properties()
            .atomic_type_usage(Type::atomic(Type::new(ElemType::Float(FloatKind::F32))))
            .contains(AtomicUsage::Add);
        static LOGGED: std::sync::Once = std::sync::Once::new();
        LOGGED.call_once(|| {
            eprintln!(
                "POSPLATS_RASTER_BWD_ATOMICS {}",
                if hard_floats { "native_f32" } else { "cas_u32" }
            )
        });

        let cube_count = CubeCount::Static(tile_bounds.x, tile_bounds.y, 1);
        let cube_dim = CubeDim::new_1d(kernels::rasterize_backwards::SPLAT_BATCH);
        let uniforms = RasterizeUniformsLaunch::new(
            tile_bounds.x,
            img_size.x,
            img_size.y,
            background.x,
            background.y,
            background.z,
            project_uniforms.frame_offset[0] as f32,
            project_uniforms.frame_offset[1] as f32,
        );

        static ENV_OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let env_off = *ENV_OFF.get_or_init(|| std::env::var("POSPLATS_EXTENT_SKIP").as_deref() == Ok("0"));
        let extent_skip = !env_off && kernels::rasterize_backwards::EXTENT_SKIP.load(std::sync::atomic::Ordering::Relaxed);
        let pixel_bwd = pixel_backward();
        let tagged = crate::rendering::kernels::batch::tags_blocks(num_visible);
        let stride = if sub_stride >= 2 { 2u32 } else { 1u32 };
        let ppt = if stride >= 2 { pixels_per_thread().min(2) } else { pixels_per_thread() };
        let cube_dim = if pixel_bwd {
            CubeDim::new_1d(kernels::rasterize_backwards_pixel::threads(ppt, stride))
        } else {
            cube_dim
        };
        tracing::trace_span!("RasterizeBackwards").in_scope(|| {
            use kernels::rasterize_backwards_pixel::rasterize_backwards_pixel_kernel;
            use kernels::rasterize_backwards::{CasAtomicAdd as Cas, HfAtomicAdd as Hf};
            if pixel_bwd {
                macro_rules! launch_pixel { ($a:ty, $s:expr) => {
                    crate::gpu::launch_kernel!(rasterize_backwards_pixel_kernel, [$a],
                        &client, cube_count, cube_dim,
                        compact_gid_from_isect.into_tensor_arg(),
                        tile_offsets.into_tensor_arg(),
                        projected_splats.into_tensor_arg(),
                        out_img.into_tensor_arg(),
                        v_output.into_tensor_arg(),
                        error_map.into_tensor_arg(),
                        ray_entropy.into_tensor_arg(),
                        entropy_weights.into_tensor_arg(),
                        v_combined.clone().into_tensor_arg(),
                        uniforms,
                        sub_phase,
                        smooth_cutoff,
                        error_growth,
                        entropy_reg,
                        project_uniforms.projection.eval3d(),
                        crate::rendering::kernels::eval3d::lens(&project_uniforms),
                        ppt,
                        $s,
                        tagged,
                    )
                } }
                match (hard_floats, stride) {
                    (true, 2) => launch_pixel!(Hf, 2u32),
                    (true, _) => launch_pixel!(Hf, 1u32),
                    (false, 2) => launch_pixel!(Cas, 2u32),
                    (false, _) => launch_pixel!(Cas, 1u32),
                }
                return;
            }
            use kernels::rasterize_backwards::{
                CasAtomicAdd, HfAtomicAdd, rasterize_backwards_kernel,
            };
            macro_rules! launch_bwd {
                ($a:ty, $s:expr) => {
                    crate::gpu::launch_kernel!(rasterize_backwards_kernel, [$a],
                        &client,
                        cube_count,
                        cube_dim,
                        compact_gid_from_isect.into_tensor_arg(),
                        tile_offsets.into_tensor_arg(),
                        projected_splats.into_tensor_arg(),
                        out_img.into_tensor_arg(),
                        v_output.into_tensor_arg(),
                        error_map.into_tensor_arg(),
                        ray_entropy.into_tensor_arg(),
                        entropy_weights.into_tensor_arg(),
                        v_combined.clone().into_tensor_arg(),
                        uniforms,
                        sub_phase,
                        smooth_cutoff,
                        extent_skip,
                        error_growth,
                        entropy_reg,
                        project_uniforms.projection.eval3d(),
                        crate::rendering::kernels::eval3d::lens(&project_uniforms),
                        $s,
                        tagged,
                    )
                };
            }
            match (hard_floats, stride) {
                (true, 2) => launch_bwd!(HfAtomicAdd, 2u32),
                (true, _) => launch_bwd!(HfAtomicAdd, 1u32),
                (false, 2) => launch_bwd!(CasAtomicAdd, 2u32),
                (false, _) => launch_bwd!(CasAtomicAdd, 1u32),
            }
        });

        v_combined
    }

    #[allow(clippy::too_many_arguments)]
    fn project_bwd(
        transforms: FloatTensor<Self>,
        sh_coeffs: FloatTensor<Self>,
        raw_opac: FloatTensor<Self>,
        min_scale: FloatTensor<Self>,
        has_min_scale: bool,
        global_from_compact_gid: IntTensor<Self>,
        project_uniforms: ProjectUniforms,
        render_mode: SplatRenderMode,
        v_combined: FloatTensor<Self>,
        color_grads: bool,
        track_pose: bool,
    ) -> SplatGrads<Self> {
        let _span = tracing::trace_span!("project_bwd").entered();

        // The screen-area regulariser only acts in this backward kernel, so we
        // stamp the weight onto the uniforms here rather than in the forward.
        let transforms = into_contiguous(transforms);
        let sh_coeffs = into_contiguous(sh_coeffs);
        let raw_opac = into_contiguous(raw_opac);
        let min_scale = into_contiguous(min_scale);

        let device = transforms.device.clone();
        let client = transforms.client.clone();

        let mip_splat = matches!(render_mode, SplatRenderMode::Mip);

        // Compact outputs with the zero row in front (see the kernel); the
        // kernel writes every row, so no fill.
        let rows = project_uniforms.num_visible as usize + 1;
        let coeffs = if color_grads { 1 } else { sh_coeffs_for_degree(project_uniforms.sh_degree) as usize };
        let v_rows = create_tensor([rows, kernels::project_backwards::ROW as usize], &device, DType::F32);
        let v_coeffs = create_tensor([rows, coeffs, 3], &device, DType::F32);
        let num_blocks = if track_pose {
            rows.div_ceil(kernels::project_backwards::WG_SIZE as usize).max(1)
        } else {
            1
        };
        let v_pose = create_tensor([num_blocks, 6], &device, DType::F32);

        let uniforms = project_uniforms.to_launch_object();
        let cube_dim = CubeDim::new_1d(kernels::project_backwards::WG_SIZE);
        let planes = crate::gpu::context::subgroups() && !POSE_WITHOUT_PLANES.load(std::sync::atomic::Ordering::Relaxed);

        tracing::trace_span!("ProjectBackwards").in_scope(|| {
            crate::gpu::launch_kernel!(kernels::project_backwards::project_backwards_kernel, [],
                &client,
                calculate_cube_count_elemwise(&client, rows, cube_dim),
                cube_dim,
                crate::rendering::kernels::sh::coeff_width(project_uniforms.sh_degree),
                transforms.into_tensor_arg(),
                sh_coeffs.into_tensor_arg(),
                raw_opac.into_tensor_arg(),
                min_scale.into_tensor_arg(),
                global_from_compact_gid.into_tensor_arg(),
                v_combined.into_tensor_arg(),
                v_rows.clone().into_tensor_arg(),
                v_coeffs.clone().into_tensor_arg(),
                v_pose.clone().into_tensor_arg(),
                uniforms,
                num_blocks as u32,
                mip_splat,
                has_min_scale,
                project_uniforms.sh_degree,
                project_uniforms.sh_eval_degree,
                project_uniforms.camera_model,
                project_uniforms.projection,
                color_grads,
                track_pose,
                planes,
            );
        });

        let columns = |from: usize, to: usize| {
            into_contiguous(Self::float_slice(v_rows.clone(), &[(0..rows).into(), (from..to).into()]))
        };
        let column = |at: usize| Self::float_reshape(columns(at, at + 1), [rows].into());
        // The first ten columns stay where they are: copying them took longer than the step that
        // reads them.
        let v_transforms = CubeTensor {
            meta: Box::new(Metadata::new([rows, 10], [kernels::project_backwards::ROW as usize, 1])),
            ..v_rows.clone()
        };
        let (v_raw_opac, v_refine_weight) = (column(10), column(11));
        SplatGrads {
            v_transforms,
            v_coeffs,
            v_raw_opac,
            v_refine_weight,
            v_pose,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::gpu::kernels::backward::rasterize_backwards::EXTENT_SKIP;
    use crate::model::splats::{RasterPass, SplatRenderMode};
    use crate::rendering::{Splats, camera::Camera, kernels::camera_model::CameraModel};
    use burn::module::Module;
    use burn::tensor::{Device, Tensor, TensorData};
    use rand::{RngExt, SeedableRng};
    use std::sync::atomic::Ordering;

    async fn grads(splats: &Splats, weights: &Tensor<3>, pass: RasterPass, skip: bool) -> Vec<Vec<f32>> {
        EXTENT_SKIP.store(skip, Ordering::Relaxed);
        let camera = Camera::new(glam::Vec3::ZERO, glam::Quat::IDENTITY, 1.0, 0.8, glam::vec2(0.5, 0.5), CameraModel::Pinhole);
        let out = crate::rendering::backward::render_splats_with_pass(
            splats.clone(),
            &camera,
            glam::uvec2(160, 112),
            glam::Vec3::new(0.1, 0.2, 0.3),
            pass,
        )
        .await;
        let g = (out.img * weights.clone()).sum().backward();
        EXTENT_SKIP.store(true, Ordering::Relaxed);
        let read = |t: Tensor<1>| async { t.into_data_async().await.unwrap().try_into_vec::<f32>().unwrap() };
        vec![
            read(splats.transforms.grad(&g).unwrap().flatten(0, 1)).await,
            read(splats.sh_coeffs.grad(&g).unwrap().flatten(0, 2)).await,
            read(splats.raw_opacities.grad(&g).unwrap()).await,
        ]
    }

    #[tokio::test]
    async fn sh_eval_limit_matches_zeroed_bands_and_freezes_them() {
        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        let d = d.autodiff();
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let n = 2000;
        let means: Vec<f32> = (0..n)
            .flat_map(|_| {
                let z = rng.random_range(2.0..8.0f32);
                [rng.random_range(-0.6..0.6) * z, rng.random_range(-0.5..0.5) * z, z]
            })
            .collect();
        let rot: Vec<f32> = (0..n).flat_map(|_| [1.0, 0.0, 0.0, 0.0]).collect();
        let scales: Vec<f32> = (0..n * 3).map(|_| rng.random_range(-4.0..-1.5)).collect();
        let sh: Vec<f32> = (0..n * 48).map(|_| rng.random_range(-0.5..0.5)).collect();
        let opac: Vec<f32> = (0..n).map(|_| rng.random_range(-2.0..4.0)).collect();
        // Degree 1 keeps coefficients 0..4 of 16, i.e. the first 12 floats per splat.
        let zeroed: Vec<f32> = sh.chunks(48).flat_map(|c| c[..12].iter().copied().chain([0.0; 36])).collect();
        let full = Splats::from_raw(means.clone(), rot.clone(), scales.clone(), sh, opac.clone(), SplatRenderMode::Default, &d).train();
        let low = Splats::from_raw(means, rot, scales, zeroed, opac, SplatRenderMode::Default, &d).train();
        let w: Vec<f32> = (0..112 * 160 * 4).map(|_| rng.random_range(-1.0..1.0)).collect();
        let weights = Tensor::<3>::from_data(TensorData::new(w, [112, 160, 4]), &d);
        let limited = {
            let _limit = crate::rendering::sh::ShEvalLimit::set(Some(1));
            grads(&full, &weights, RasterPass::Backward, true).await
        };
        let reference = grads(&low, &weights, RasterPass::Backward, true).await;
        let repeat = grads(&low, &weights, RasterPass::Backward, true).await;
        // Different kernel variants round differently, so compare against
        // each parameter's gradient scale rather than per element.
        let spread = |a: &[f32], b: &[f32]| {
            let scale = b.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-12);
            a.iter().zip(b).map(|(p, q)| (p - q).abs()).fold(0.0f32, f32::max) / scale
        };
        let noise = (0..3).map(|i| spread(&repeat[i], &reference[i])).fold(0.0f32, f32::max);
        eprintln!("sh limit: run-to-run {noise:e}, transforms {:e}, opacity {:e}", spread(&limited[0], &reference[0]), spread(&limited[2], &reference[2]));
        for i in [0, 2] {
            let change = spread(&limited[i], &reference[i]);
            assert!(change <= noise * 4.0 + 1e-6, "param {i}: limited vs zeroed {change} exceeds run-to-run {noise}");
        }
        let sh_limited: Vec<_> = limited[1].chunks(48).collect();
        for a in &sh_limited {
            assert!(a[12..].iter().all(|v| *v == 0.0), "unevaluated bands must get zero gradient");
        }
        let low_bands = |g: &[f32]| g.chunks(48).flat_map(|c| c[..12].to_vec()).collect::<Vec<_>>();
        assert!(spread(&low_bands(&limited[1]), &low_bands(&reference[1])) <= noise * 4.0 + 1e-6);
        assert!(limited[1].iter().any(|v| *v != 0.0), "test must exercise SH gradients");
    }

    /// With a growth error map, the per-splat score is the blend weight
    /// times the map summed over pixels: a map of ones adds up to the
    /// rendered alpha, and ignored (-1) pixels contribute nothing.
    #[tokio::test]
    async fn error_growth_weight_sums_blend_weights() {
        use crate::rendering::backward::burn_glue::GrowthErrorMap;
        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        let inner = d.clone();
        let d = d.autodiff();
        let mut rng = rand::rngs::StdRng::seed_from_u64(5);
        let n = 2000;
        let means: Vec<f32> = (0..n)
            .flat_map(|_| {
                let z = rng.random_range(2.0..8.0f32);
                [rng.random_range(-0.6..0.6) * z, rng.random_range(-0.5..0.5) * z, z]
            })
            .collect();
        let rot: Vec<f32> = (0..n).flat_map(|_| [1.0, 0.0, 0.0, 0.0]).collect();
        let scales: Vec<f32> = (0..n * 3).map(|_| rng.random_range(-4.0..-1.5)).collect();
        let sh: Vec<f32> = (0..n * 48).map(|_| rng.random_range(-0.5..0.5)).collect();
        let opac: Vec<f32> = (0..n).map(|_| rng.random_range(-2.0..4.0)).collect();
        let splats = Splats::from_raw(means, rot, scales, sh, opac, SplatRenderMode::Default, &d).train();
        let camera = Camera::new(glam::Vec3::ZERO, glam::Quat::IDENTITY, 1.0, 0.8, glam::vec2(0.5, 0.5), CameraModel::Pinhole);
        let (h, w) = (112, 160);
        let score = async |map: Tensor<2>| {
            let out = crate::rendering::backward::render_splats(splats.clone(), &camera, glam::uvec2(w as u32, h as u32), glam::Vec3::ZERO).await;
            let alpha = out.img.clone().inner().slice([0..h, 0..w, 3..4]).reshape([h, w]);
            let guard = GrowthErrorMap::set(Some(map.clone()));
            let mut g = out.img.sum().backward();
            drop(guard);
            let weight = out.refine_weight_holder.grad_remove(&mut g).unwrap();
            let covered = (alpha * map.clamp_min(0.0)).sum().into_scalar_async::<f32>().await.unwrap();
            (weight.sum().into_scalar_async::<f32>().await.unwrap(), covered)
        };
        let ones = Tensor::<2>::ones([h, w], &inner);
        let (total, alpha) = score(ones).await;
        assert!(alpha > 100.0, "test must cover pixels: {alpha}");
        assert!((total - alpha).abs() <= 1e-3 * alpha, "sum of blend weights {total} vs rendered alpha {alpha}");
        // Left half ignored: only the right half's coverage counts.
        let half: Vec<f32> = (0..h * w).map(|i| if i % w < w / 2 { -1.0 } else { 1.0 }).collect();
        let half = Tensor::<2>::from_data(TensorData::new(half, [h, w]), &inner);
        let (total, alpha) = score(half).await;
        assert!((total - alpha).abs() <= 1e-3 * alpha.max(1.0), "masked: {total} vs {alpha}");
    }

    /// Serialize tests that toggle the process-wide `PIXEL_BACKWARD` selector.
    static PIXEL_BWD_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    /// The per-pixel backward sums the same per-pixel terms as the per-splat one, in another
    /// order: gradients agree to rounding, for pinhole EWA and KB4 ray-response (eval3d).
    #[tokio::test]
    async fn pixel_backward_matches_splat_backward() {
        use super::PIXEL_BACKWARD;
        use crate::rendering::kernels::camera_model::kannala_brandt_4::KannalaBrandt4Params;
        use crate::rendering::projection::{Projection, ProjectionOverride};
        let _lock = PIXEL_BWD_LOCK.lock().await;
        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        let d = d.autodiff();
        let mut rng = rand::rngs::StdRng::seed_from_u64(33);
        let n = 3000;
        let means: Vec<f32> = (0..n)
            .flat_map(|_| {
                let z = rng.random_range(2.0..8.0f32);
                [rng.random_range(-0.6..0.6) * z, rng.random_range(-0.5..0.5) * z, z]
            })
            .collect();
        let rot: Vec<f32> = (0..n)
            .flat_map(|_| {
                let q = glam::Quat::from_euler(glam::EulerRot::XYZ, rng.random_range(-3.0..3.0), rng.random_range(-3.0..3.0), rng.random_range(-3.0..3.0));
                [q.w, q.x, q.y, q.z]
            })
            .collect();
        let scales: Vec<f32> = (0..n * 3).map(|_| rng.random_range(-5.0..-1.0)).collect();
        let sh: Vec<f32> = (0..n * 48).map(|_| rng.random_range(-0.5..0.5)).collect();
        let opac: Vec<f32> = (0..n).map(|_| rng.random_range(-6.0..5.0)).collect();
        let splats = Splats::from_raw(means, rot, scales, sh, opac, SplatRenderMode::Default, &d).train();
        let (h, w) = (112usize, 160usize);
        let wts: Vec<f32> = (0..h * w * 4).map(|_| rng.random_range(-1.0..1.0)).collect();
        let weights = Tensor::<3>::from_data(TensorData::new(wts, [h, w, 4]), &d);
        let kb4 = CameraModel::KannalaBrandt4(KannalaBrandt4Params { k1: 0.061, k2: 0.0019, k3: -0.0038, k4: -0.0006 });
        let cases = [
            (Projection::Ewa, Camera::new(glam::Vec3::ZERO, glam::Quat::IDENTITY, 1.0, 0.8, glam::vec2(0.5, 0.5), CameraModel::Pinhole)),
            (Projection::UtEval3d, Camera::new(glam::Vec3::ZERO, glam::Quat::IDENTITY, 2.4, 2.0, glam::vec2(0.5, 0.5), kb4)),
        ];
        let read = |t: Tensor<1>| async { t.into_data_async().await.unwrap().try_into_vec::<f32>().unwrap() };
        for (projection, camera) in cases {
            let _mode = ProjectionOverride::set(Some(projection));
            for pass in [RasterPass::Backward, RasterPass::BackwardSmoothCutoff] {
                let mut runs = Vec::new();
                for kernel in [1u8, 2, 1] {
                    PIXEL_BACKWARD.store(kernel, Ordering::Relaxed);
                    let out = crate::rendering::backward::render_splats_with_pass(
                        splats.clone(), &camera, glam::uvec2(w as u32, h as u32), glam::Vec3::new(0.1, 0.2, 0.3), pass).await;
                    let mut g = (out.img * weights.clone()).sum().backward();
                    let refine = out.refine_weight_holder.grad_remove(&mut g).unwrap();
                    runs.push(vec![
                        read(splats.transforms.grad(&g).unwrap().flatten(0, 1)).await,
                        read(splats.sh_coeffs.grad(&g).unwrap().flatten(0, 2)).await,
                        read(splats.raw_opacities.grad(&g).unwrap()).await,
                        read(refine.inner()).await,
                    ]);
                }
                PIXEL_BACKWARD.store(0, Ordering::Relaxed);
                let spread = |a: &[f32], b: &[f32]| {
                    let scale = b.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-12);
                    a.iter().zip(b).map(|(p, q)| (p - q).abs()).fold(0.0f32, f32::max) / scale
                };
                for i in 0..4 {
                    let noise = spread(&runs[2][i], &runs[0][i]);
                    let diff = spread(&runs[1][i], &runs[0][i]);
                    eprintln!("{projection:?} {pass:?} param {i}: pixel vs splat {diff:e}, splat run-to-run {noise:e}");
                    assert!(runs[0][i].iter().any(|v| *v != 0.0), "test must exercise param {i}");
                    // The refine weights of KB4 ray responses differ by 0.17%, in the desktop too.
                    let allowed = if i == 3 && projection.eval3d() { 2e-3 } else { 1e-4 };
                    assert!(diff <= allowed + noise * 4.0, "{projection:?} {pass:?} param {i}: {diff} vs noise {noise}");
                }
            }
        }
    }

    /// The blocks of a tile skip only what gives them nothing: with and without skipping the
    /// image, the peaks and the visible splats are the same to the bit, and the gradients to
    /// rounding (their atomic sums have no fixed order).
    #[tokio::test]
    async fn block_skip_keeps_image_and_gradients() {
        use crate::rendering::gaussian_splats::render_splats;
        use crate::rendering::TextureMode;
        use crate::rendering::kernels::camera_model::kannala_brandt_4::KannalaBrandt4Params;
        use crate::rendering::kernels::rasterize::BLOCK_SKIP;
        use crate::rendering::projection::{Projection, ProjectionOverride};
        let _lock = PIXEL_BWD_LOCK.lock().await;
        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        let mut rng = rand::rngs::StdRng::seed_from_u64(77);
        let n = 6000;
        let means: Vec<f32> = (0..n)
            .flat_map(|_| {
                let z = rng.random_range(2.0..8.0f32);
                [rng.random_range(-0.6..0.6) * z, rng.random_range(-0.5..0.5) * z, z]
            })
            .collect();
        let rot: Vec<f32> = (0..n)
            .flat_map(|_| {
                let q = glam::Quat::from_euler(glam::EulerRot::XYZ, rng.random_range(-3.0..3.0), rng.random_range(-3.0..3.0), rng.random_range(-3.0..3.0));
                [q.w, q.x, q.y, q.z]
            })
            .collect();
        // From far below a pixel to needles across several tiles.
        let scales: Vec<f32> = (0..n * 3).map(|_| rng.random_range(-8.0..-1.5)).collect();
        let sh: Vec<f32> = (0..n * 48).map(|_| rng.random_range(-0.5..0.5)).collect();
        let opac: Vec<f32> = (0..n).map(|_| rng.random_range(-6.0..8.0)).collect();
        let plain = |d: &Device| Splats::from_raw(means.clone(), rot.clone(), scales.clone(), sh.clone(), opac.clone(), SplatRenderMode::Default, d);
        let size = glam::uvec2(243, 171);
        let kb4 = CameraModel::KannalaBrandt4(KannalaBrandt4Params { k1: 0.061, k2: 0.0019, k3: -0.0038, k4: -0.0006 });
        let pinhole = Camera::new(glam::Vec3::ZERO, glam::Quat::IDENTITY, 1.0, 0.8, glam::vec2(0.5, 0.5), CameraModel::Pinhole);
        let fisheye = Camera::new(glam::Vec3::ZERO, glam::Quat::IDENTITY, 2.4, 2.0, glam::vec2(0.5, 0.5), kb4);

        let shown = |skip: bool| {
            BLOCK_SKIP.store(skip, Ordering::Relaxed);
            render_splats(plain(&d), &pinhole, size, glam::Vec3::ZERO, None, TextureMode::PackedNormalized)
        };
        let (all, _) = shown(false).await;
        let all = all.into_data_async().await.unwrap();
        let (skipped, _) = shown(true).await;
        assert!(all.as_bytes() == skipped.into_data_async().await.unwrap().as_bytes(), "the display changed");

        let d = d.autodiff();
        let splats = plain(&d).train();
        let read = |t: Tensor<1>| async { t.into_data_async().await.unwrap().try_into_vec::<f32>().unwrap() };
        for (projection, camera) in [(Projection::Ewa, pinhole), (Projection::UtEval3d, fisheye)] {
            let _mode = ProjectionOverride::set(Some(projection));
            for pass in [RasterPass::Backward, RasterPass::BackwardSmoothCutoff] {
                let mut runs = Vec::new();
                for skip in [false, true] {
                    BLOCK_SKIP.store(skip, Ordering::Relaxed);
                    let out = crate::rendering::backward::render_splats_with_pass(
                        splats.clone(), &camera, size, glam::Vec3::new(0.1, 0.2, 0.3), pass).await;
                    let image = read(out.img.clone().inner().flatten(0, 2)).await;
                    let mut g = (out.img.clone() * out.img).sum().backward();
                    let refine = out.refine_weight_holder.grad_remove(&mut g).unwrap();
                    runs.push([
                        image,
                        read(out.visible).await,
                        read(out.peak_weight).await,
                        read(splats.transforms.grad(&g).unwrap().flatten(0, 1)).await,
                        read(splats.sh_coeffs.grad(&g).unwrap().flatten(0, 2)).await,
                        read(splats.raw_opacities.grad(&g).unwrap()).await,
                        read(refine.inner()).await,
                    ]);
                }
                assert!(runs[0][1].iter().filter(|v| **v > 0.0).count() > n / 4, "too few splats in view");
                for i in 0..3 {
                    let differ = runs[0][i].iter().zip(&runs[1][i]).filter(|(a, b)| a != b).count();
                    assert_eq!(differ, 0, "{projection:?} {pass:?}: output {i} differs");
                }
                // Splat by splat: a pixel left out would show in the colours, whose terms all have
                // one sign here. The transforms of thin splats are small differences of large sums,
                // which make more of a last bit.
                for (i, own, of_largest) in [(3, f32::MAX, 1e-3f32), (4, 5e-6, 1e-6), (5, f32::MAX, 1e-6), (6, 5e-6, 1e-6)] {
                    let largest = |v: &[f32]| v.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                    let all = largest(&runs[0][i]);
                    let width = runs[0][i].len() / n;
                    for (k, (a, b)) in runs[0][i].chunks(width).zip(runs[1][i].chunks(width)).enumerate() {
                        let diff = a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                        assert!(
                            diff <= of_largest * all && diff <= (own * largest(a)).max(1e-9 * all),
                            "{projection:?} {pass:?}: gradient {i} of splat {k} differs by {diff:e}: {a:?} {b:?}"
                        );
                    }
                }
            }
        }
        BLOCK_SKIP.store(true, Ordering::Relaxed);
    }

    #[tokio::test]
    async fn extent_skip_keeps_gradients() {
        use super::PIXEL_BACKWARD;
        let _lock = PIXEL_BWD_LOCK.lock().await;
        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        let d = d.autodiff();
        let mut rng = rand::rngs::StdRng::seed_from_u64(21);
        let n = 3000;
        let means: Vec<f32> = (0..n)
            .flat_map(|_| {
                let z = rng.random_range(2.0..8.0f32);
                [rng.random_range(-0.6..0.6) * z, rng.random_range(-0.5..0.5) * z, z]
            })
            .collect();
        let rot: Vec<f32> = (0..n)
            .flat_map(|_| {
                let q = glam::Quat::from_euler(glam::EulerRot::XYZ, rng.random_range(-3.0..3.0), rng.random_range(-3.0..3.0), rng.random_range(-3.0..3.0));
                [q.w, q.x, q.y, q.z]
            })
            .collect();
        let scales: Vec<f32> = (0..n * 3).map(|_| rng.random_range(-5.0..-1.0)).collect();
        let sh: Vec<f32> = (0..n * 48).map(|_| rng.random_range(-0.5..0.5)).collect();
        let opac: Vec<f32> = (0..n).map(|_| rng.random_range(-6.0..5.0)).collect();
        let splats = Splats::from_raw(means, rot, scales, sh, opac, SplatRenderMode::Default, &d).train();
        let w: Vec<f32> = (0..112 * 160 * 4).map(|_| rng.random_range(-1.0..1.0)).collect();
        let weights = Tensor::<3>::from_data(TensorData::new(w, [112, 160, 4]), &d);
        // The only backward that knows the switch.
        PIXEL_BACKWARD.store(1, Ordering::Relaxed);
        for pass in [RasterPass::Backward, RasterPass::BackwardSmoothCutoff] {
            let on = grads(&splats, &weights, pass, true).await;
            let off = grads(&splats, &weights, pass, false).await;
            let off2 = grads(&splats, &weights, pass, false).await;
            // Atomic adds land in a different order every run, so compare
            // against the run-to-run spread of the full kernel itself.
            let spread = |a: &Vec<Vec<f32>>, b: &Vec<Vec<f32>>| {
                a.iter().zip(b).flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).abs() / (q.abs() + 1e-3))).fold(0.0f32, f32::max)
            };
            let noise = spread(&off2, &off);
            let change = spread(&on, &off);
            eprintln!("{pass:?}: skip vs full {change:e}, full vs full {noise:e}");
            // One pair of runs may lie close by chance: over 80 pairs the spread went up to 1.9e-3.
            assert!(change <= noise.max(5e-4) * 4.0, "{pass:?}: skip vs full {change} exceeds run-to-run {noise}");
            let nonzero: usize = off.iter().map(|v| v.iter().filter(|x| **x != 0.0).count()).sum();
            assert!(nonzero > 1000, "test must exercise gradients: {nonzero}");
        }
        PIXEL_BACKWARD.store(0, Ordering::Relaxed);
    }

    /// A `v_color` SH gradient rebuilt inside Adam steps the coefficients and
    /// their moments like the stored 48-float gradient, with all and with
    /// limited bands.
    #[tokio::test]
    async fn sh_color_grads_rebuild_the_coefficient_step() {
        use crate::optimization::adam::{AdamScaled, AdamState};
        use crate::optimization::adam16::ColorGrad;
        use crate::rendering::backward::burn_glue::{CompactParamGrads, ShColorGrads};
        // Another test may not switch the backward between the two runs.
        let _lock = PIXEL_BWD_LOCK.lock().await;
        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        let inner = d.clone();
        let d = d.autodiff();
        let mut rng = rand::rngs::StdRng::seed_from_u64(11);
        let n = 3000;
        let means: Vec<f32> = (0..n)
            .flat_map(|_| {
                let z = rng.random_range(2.0..8.0f32);
                [rng.random_range(-0.6..0.6) * z, rng.random_range(-0.5..0.5) * z, z]
            })
            .collect();
        let rot: Vec<f32> = (0..n).flat_map(|_| [1.0, 0.0, 0.0, 0.0]).collect();
        let scales: Vec<f32> = (0..n * 3).map(|_| rng.random_range(-4.0..-1.5)).collect();
        let sh: Vec<f32> = (0..n * 48).map(|_| rng.random_range(-0.5..0.5)).collect();
        let opac: Vec<f32> = (0..n).map(|_| rng.random_range(-2.0..4.0)).collect();
        let splats = Splats::from_raw(means, rot, scales, sh, opac, SplatRenderMode::Default, &d).train();
        let position = glam::vec3(0.3, -0.2, 0.1);
        let camera = Camera::new(position, glam::Quat::IDENTITY, 1.0, 0.8, glam::vec2(0.5, 0.5), CameraModel::Pinhole);
        let w: Vec<f32> = (0..112 * 160 * 4).map(|_| rng.random_range(-1.0..1.0)).collect();
        let weights = Tensor::<3>::from_data(TensorData::new(w, [112, 160, 4]), &d);
        let read = |t: Tensor<1>| async { t.into_data_async().await.unwrap().try_into_vec::<f32>().unwrap() };
        for limit in [None, Some(1)] {
            let mut results = vec![];
            for color in [false, true] {
                let _limit = crate::rendering::sh::ShEvalLimit::set(limit);
                let eval = crate::rendering::sh::sh_coeffs_for_degree(crate::rendering::sh::sh_eval_degree(3));
                let out = crate::rendering::backward::render_splats_with_pass(
                    splats.clone(), &camera, glam::uvec2(160, 112), glam::Vec3::ZERO, RasterPass::Backward,
                ).await;
                let mut g = {
                    let _compact = CompactParamGrads::enable(true);
                    let _color = ShColorGrads::enable(color);
                    (out.img * weights.clone()).sum().backward()
                };
                let grad = splats.sh_coeffs.val().grad_remove(&mut g).unwrap();
                assert_eq!(grad.dims()[1], if color { 1 } else { 16 });
                let mut adam = AdamScaled::new(1e-15);
                adam.moments_16 = true;
                let scaling: Vec<f32> = (0..16).map(|i| if i == 0 { 1. } else { 0.1 }).collect();
                let scaling = Tensor::<1>::from_floats(scaling.as_slice(), &inner).reshape([1, 16, 1]);
                let mut state = AdamState::new(Some(scaling), true);
                let rebuild = color.then(|| ColorGrad {
                    means: splats.transforms.val().inner(),
                    camera: position.to_array(),
                    eval_coeffs: eval,
                });
                let start = splats.sh_coeffs.val().inner();
                let mut p = start.clone() * 1.0;
                for _ in 0..3 {
                    p = adam.step_compact_color(0.01, p, grad.clone(), out.compact_from_global.clone(), None, rebuild.as_ref(), &mut state);
                }
                let m = state.momentum.unwrap();
                let decode = |w: Vec<u32>, len| crate::optimization::adam16::host::unpack(&w, len);
                results.push((
                    read((p - start).flatten(0, 2)).await,
                    decode(m.moment_1.words().await.unwrap(), n * 48),
                    decode(m.moment_2.words().await.unwrap(), n),
                ));
            }
            let (a, b) = (&results[0], &results[1]);
            let close = |x: &[f32], y: &[f32], what: &str| {
                let scale = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                assert!(scale > 0.0, "{what}: test must move the coefficients");
                let worst = x.iter().zip(y).map(|(p, q)| (p - q).abs()).fold(0.0f32, f32::max);
                assert!(worst <= scale * 1e-2, "{what} limit {limit:?}: {worst} vs scale {scale}");
                let same = x.iter().zip(y).filter(|(p, q)| p == q).count();
                eprintln!("sh colour {what} limit {limit:?}: {same}/{} identical, worst {worst:e} of {scale:e}", x.len());
                assert!(same * 100 >= x.len() * 99, "{what} limit {limit:?}: only {same} of {} identical", x.len());
            };
            close(&a.0, &b.0, "step");
            close(&a.1, &b.1, "first moment");
            close(&a.2, &b.2, "second moment");
        }
    }

    /// Ray alpha-blending entropy backward:
    /// 1. Per-splat (`rasterize_backwards`) and per-pixel (`rasterize_backwards_pixel`)
    ///    produce identical entropy gradients (both Pinhole EWA and KB4 UtEval3d).
    /// 2. Analytic entropy gradients w.r.t. opacities and positions match central finite
    ///    differences of `sum(ent_w * H_pixel)` (`< 1e-3` rel opacity, `< 5e-3` rel position).
    /// 3. Masked pixels (`ent_w == 0.0`) contribute exact `0.0` entropy gradient, and
    ///    SH color gradients from pure entropy are exact `0.0`.
    #[tokio::test]
    async fn ray_entropy_backward_matches_finite_diff_and_pixel_vs_splat() {
        use super::PIXEL_BACKWARD;
        use crate::rendering::backward::burn_glue::{EntropyWeights, RayEntropyTrack};
        use crate::rendering::kernels::camera_model::kannala_brandt_4::KannalaBrandt4Params;
        use crate::rendering::projection::{Projection, ProjectionOverride};

        let _lock = PIXEL_BWD_LOCK.lock().await;
        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        let inner = d.clone();
        let d = d.autodiff();
        let (h, w) = (32usize, 32usize);
        let size = glam::uvec2(w as u32, h as u32);
        let logit = |p: f32| (p / (1.0 - p)).ln();

        // Four overlapping splats on the right half (unmasked) + one isolated splat
        // strictly inside the left half (masked, ent_w == 0.0).
        let base_means: Vec<f32> = vec![
            0.35, 0.02, 2.5,
            0.38, -0.04, 3.0,
            0.32, 0.05, 3.5,
            0.40, 0.00, 4.0,
            -1.00, 0.00, 2.5,
        ];
        let base_rot: Vec<f32> = [1.0f32, 0.0, 0.0, 0.0].repeat(5);
        let base_scales: Vec<f32> = vec![
            -1.6, -1.5, -1.7,
            -1.5, -1.6, -1.7,
            -1.7, -1.4, -1.6,
            -1.4, -1.5, -1.6,
            -2.8, -2.8, -2.8,
        ];
        let base_sh: Vec<f32> = vec![
            0.2, -0.1, 0.3,
            -0.2, 0.4, 0.1,
            0.3, 0.2, -0.3,
            0.1, -0.2, 0.2,
            0.5, 0.5, 0.5,
        ];
        let base_opac: Vec<f32> = vec![
            logit(0.25),
            logit(0.75),
            logit(0.30),
            logit(0.70),
            logit(0.50),
        ];

        let make_splats = |means: &[f32], opac: &[f32]| {
            Splats::from_raw(
                means.to_vec(),
                base_rot.clone(),
                base_scales.clone(),
                base_sh.clone(),
                opac.to_vec(),
                SplatRenderMode::Default,
                &d,
            )
            .train()
        };

        // Non-uniform weights on the right half (x >= w/2); exact 0.0 on the left half.
        let ent_w_vec: Vec<f32> = (0..h * w)
            .map(|i| {
                let (y, x) = (i / w, i % w);
                if x < w / 2 {
                    0.0
                } else {
                    ((y * 3 + x) % 7 + 1) as f32 / (h * w) as f32
                }
            })
            .collect();
        let ent_weights = Tensor::<2>::from_data(TensorData::new(ent_w_vec, [h, w]), &inner);
        let zero_weights = Tensor::<2>::zeros([h, w], &inner);

        let read = |t: Tensor<1>| async {
            t.into_data_async()
                .await
                .unwrap()
                .try_into_vec::<f32>()
                .unwrap()
        };

        let kb4 = CameraModel::KannalaBrandt4(KannalaBrandt4Params {
            k1: 0.061,
            k2: 0.0019,
            k3: -0.0038,
            k4: -0.0006,
        });
        let cases = [
            (
                Projection::Ewa,
                Camera::new(
                    glam::Vec3::ZERO,
                    glam::Quat::IDENTITY,
                    1.0,
                    1.0,
                    glam::vec2(0.5, 0.5),
                    CameraModel::Pinhole,
                ),
            ),
            (
                Projection::UtEval3d,
                Camera::new(
                    glam::Vec3::ZERO,
                    glam::Quat::IDENTITY,
                    2.0,
                    2.0,
                    glam::vec2(0.5, 0.5),
                    kb4,
                ),
            ),
        ];

        for (projection, camera) in cases {
            let _proj = ProjectionOverride::set(Some(projection));
            let splats = make_splats(&base_means, &base_opac);

            // 1) Compare per-splat (kernel=1) vs per-pixel (kernel=2) pure entropy gradients.
            let mut kernel_grads = Vec::new();
            let mut masked_half_entropy = 0.0f32;
            let mut masked_splat_visible = 0.0f32;
            for kernel in [1u8, 2u8] {
                PIXEL_BACKWARD.store(kernel, Ordering::Relaxed);
                let out = {
                    let _track = RayEntropyTrack::enable(true);
                    crate::rendering::backward::render_splats_with_pass(
                        splats.clone(),
                        &camera,
                        size,
                        glam::Vec3::ZERO,
                        RasterPass::BackwardSmoothCutoff,
                    )
                    .await
                };
                assert_eq!(out.ray_entropy.dims(), [h, w]);
                if kernel == 1 {
                    masked_half_entropy = out
                        .ray_entropy
                        .clone()
                        .slice([0..h, 0..w / 2])
                        .sum()
                        .into_scalar_async::<f32>()
                        .await
                        .unwrap();
                    masked_splat_visible = read(out.visible.clone()).await[4];
                }
                let g = {
                    let _ew = EntropyWeights::set(Some(ent_weights.clone()));
                    out.img.mul_scalar(0.0).sum().backward()
                };
                kernel_grads.push((
                    read(splats.transforms.grad(&g).unwrap().flatten(0, 1)).await,
                    read(splats.sh_coeffs.grad(&g).unwrap().flatten(0, 2)).await,
                    read(splats.raw_opacities.grad(&g).unwrap()).await,
                ));
            }
            PIXEL_BACKWARD.store(0, Ordering::Relaxed);

            // Confirm the masked-region splat actually rendered nonzero ray entropy
            // on the masked half, so the zero-gradient checks below are non-vacuous.
            assert_eq!(
                masked_splat_visible, 1.0,
                "{projection:?}: masked-region splat must be visible"
            );
            assert!(
                masked_half_entropy > 1e-2,
                "{projection:?}: masked half must have nonzero ray entropy ({masked_half_entropy})"
            );

            let (splat_tr, splat_sh, splat_op) = &kernel_grads[0];
            let (pix_tr, pix_sh, pix_op) = &kernel_grads[1];

            // Pure entropy must never touch SH color gradients.
            assert!(
                splat_sh.iter().all(|v| *v == 0.0),
                "{projection:?}: splat SH grad nonzero"
            );
            assert!(
                pix_sh.iter().all(|v| *v == 0.0),
                "{projection:?}: pixel SH grad nonzero"
            );

            // Masked-region-only splat (index 4) must receive exact 0.0 gradient.
            assert_eq!(
                splat_op[4], 0.0,
                "{projection:?}: masked splat opacity grad nonzero"
            );
            assert_eq!(
                pix_op[4], 0.0,
                "{projection:?}: masked splat pixel opacity grad nonzero"
            );
            assert!(
                splat_tr[40..50].iter().all(|v| *v == 0.0)
                    && pix_tr[40..50].iter().all(|v| *v == 0.0),
                "{projection:?}: masked splat transform grad nonzero"
            );

            // Per-splat and per-pixel kernels must agree tightly.
            let mut max_op_kern_abs = 0.0f32;
            let mut max_op_kern_rel = 0.0f32;
            for (i, (a, b)) in splat_op.iter().zip(pix_op).enumerate() {
                let diff = (a - b).abs();
                max_op_kern_abs = max_op_kern_abs.max(diff);
                if a.abs() > 1e-6 {
                    max_op_kern_rel = max_op_kern_rel.max(diff / a.abs());
                }
                assert!(
                    a.is_finite() && b.is_finite() && diff <= 1e-5 + a.abs() * 1e-4,
                    "{projection:?}: opacity[{i}] splat={a} vs pixel={b}"
                );
            }
            let mut max_tr_kern_abs = 0.0f32;
            let mut max_tr_kern_rel = 0.0f32;
            for (i, (a, b)) in splat_tr.iter().zip(pix_tr).enumerate() {
                let diff = (a - b).abs();
                max_tr_kern_abs = max_tr_kern_abs.max(diff);
                if a.abs() > 1e-6 {
                    max_tr_kern_rel = max_tr_kern_rel.max(diff / a.abs());
                }
                assert!(
                    a.is_finite() && b.is_finite() && diff <= 1e-5 + a.abs() * 1e-4,
                    "{projection:?}: transforms[{i}] splat={a} vs pixel={b}"
                );
            }

            // 2) Zero entropy weights everywhere must produce exact zero gradients.
            {
                let out = {
                    let _track = RayEntropyTrack::enable(true);
                    crate::rendering::backward::render_splats_with_pass(
                        splats.clone(),
                        &camera,
                        size,
                        glam::Vec3::ZERO,
                        RasterPass::BackwardSmoothCutoff,
                    )
                    .await
                };
                let g = {
                    let _ew = EntropyWeights::set(Some(zero_weights.clone()));
                    out.img.mul_scalar(0.0).sum().backward()
                };
                let z_tr = read(splats.transforms.grad(&g).unwrap().flatten(0, 1)).await;
                let z_op = read(splats.raw_opacities.grad(&g).unwrap()).await;
                assert!(
                    z_tr.iter().all(|v| *v == 0.0),
                    "{projection:?}: zero-weight transforms nonzero"
                );
                assert!(
                    z_op.iter().all(|v| *v == 0.0),
                    "{projection:?}: zero-weight opacity nonzero"
                );
            }

            // 3) Central finite differences of `sum(ent_w * H_pixel)` vs analytic gradients.
            let eval_entropy = |means: &[f32], opac: &[f32]| {
                let s = make_splats(means, opac);
                let ew = ent_weights.clone();
                async move {
                    let out = {
                        let _track = RayEntropyTrack::enable(true);
                        crate::rendering::backward::render_splats_with_pass(
                            s,
                            &camera,
                            size,
                            glam::Vec3::ZERO,
                            RasterPass::BackwardSmoothCutoff,
                        )
                        .await
                    };
                    (out.ray_entropy * ew)
                        .sum()
                        .into_scalar_async::<f32>()
                        .await
                        .unwrap()
                }
            };

            // Use a smaller step for 3D positions than logit opacities so splat tails
            // don't cross the 1e-3-wide C^1 smoothstep cutoff band within ±eps.
            let eps_opac = 2e-3f32;
            let mut max_op_fd = 0.0f32;
            let mut max_op_fd_abs = 0.0f32;
            let mut max_op_fd_rel = 0.0f32;
            for i in 0..4 {
                let mut plus = base_opac.clone();
                let mut minus = base_opac.clone();
                plus[i] += eps_opac;
                minus[i] -= eps_opac;
                let fd = (eval_entropy(&base_means, &plus).await
                    - eval_entropy(&base_means, &minus).await)
                    / (2.0 * eps_opac);
                max_op_fd = max_op_fd.max(fd.abs());
                let analytic = pix_op[i];
                let abs_err = (fd - analytic).abs();
                max_op_fd_abs = max_op_fd_abs.max(abs_err);
                if fd.abs() > 1e-3 {
                    max_op_fd_rel = max_op_fd_rel.max(abs_err / fd.abs());
                }
                assert!(
                    abs_err <= fd.abs() * 1e-3 + 5e-5,
                    "{projection:?}: opacity[{i}] fd={fd} analytic={analytic}"
                );
            }
            assert!(
                max_op_fd > 1e-3,
                "{projection:?}: opacity entropy gradients too small ({max_op_fd})"
            );

            let eps_pos = 5e-4f32;
            let mut max_pos_fd = 0.0f32;
            let mut max_pos_fd_abs = 0.0f32;
            let mut max_pos_fd_rel = 0.0f32;
            for (splat_i, axis) in [(0usize, 0usize), (0, 1), (1, 0), (1, 1)] {
                let mut plus = base_means.clone();
                let mut minus = base_means.clone();
                plus[splat_i * 3 + axis] += eps_pos;
                minus[splat_i * 3 + axis] -= eps_pos;
                let fd = (eval_entropy(&plus, &base_opac).await
                    - eval_entropy(&minus, &base_opac).await)
                    / (2.0 * eps_pos);
                max_pos_fd = max_pos_fd.max(fd.abs());
                let analytic = pix_tr[splat_i * 10 + axis];
                let abs_err = (fd - analytic).abs();
                max_pos_fd_abs = max_pos_fd_abs.max(abs_err);
                if fd.abs() > 1e-3 {
                    max_pos_fd_rel = max_pos_fd_rel.max(abs_err / fd.abs());
                }
                assert!(
                    abs_err <= fd.abs() * 5e-3 + 5e-5,
                    "{projection:?}: mean[{splat_i}][{axis}] fd={fd} analytic={analytic}"
                );
            }
            assert!(
                max_pos_fd > 1e-3,
                "{projection:?}: position entropy gradients too small ({max_pos_fd})"
            );
            eprintln!(
                "ray_entropy {projection:?}: masked_half_H={masked_half_entropy:.4}, \
                 pixel_vs_splat(op abs={max_op_kern_abs:e} rel={max_op_kern_rel:e}, \
                 tr abs={max_tr_kern_abs:e} rel={max_tr_kern_rel:e}), \
                 fd(op abs={max_op_fd_abs:e} rel={max_op_fd_rel:e}, \
                 pos abs={max_pos_fd_abs:e} rel={max_pos_fd_rel:e})"
            );
        }
    }

    #[tokio::test]
    async fn subsampled_backward_averages_to_full_gradients() {
        use super::PIXEL_BACKWARD;
        use crate::rendering::backward::burn_glue::BwdPixelSubsample;
        let _lock = PIXEL_BWD_LOCK.lock().await;
        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        let d = d.autodiff();
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let n = 800;
        let means: Vec<f32> = (0..n)
            .flat_map(|_| {
                let z = rng.random_range(2.0..6.0f32);
                [rng.random_range(-0.5..0.5) * z, rng.random_range(-0.4..0.4) * z, z]
            })
            .collect();
        let rot: Vec<f32> = (0..n).flat_map(|_| [1.0, 0.0, 0.0, 0.0]).collect();
        let scales: Vec<f32> = (0..n * 3).map(|_| rng.random_range(-4.0..-1.5)).collect();
        let sh: Vec<f32> = (0..n * 48).map(|_| rng.random_range(-0.5..0.5)).collect();
        let opac: Vec<f32> = (0..n).map(|_| rng.random_range(-2.0..3.0)).collect();
        let splats = Splats::from_raw(means, rot, scales, sh, opac, SplatRenderMode::Default, &d).train();
        let camera = Camera::new(glam::Vec3::ZERO, glam::Quat::IDENTITY, 1.0, 0.8, glam::vec2(0.5, 0.5), CameraModel::Pinhole);
        let (h, w) = (64usize, 96usize);
        let wts: Vec<f32> = (0..h * w * 4).map(|_| rng.random_range(-1.0..1.0)).collect();
        let weights = Tensor::<3>::from_data(TensorData::new(wts, [h, w, 4]), &d);
        let read = |t: Tensor<1>| async { t.into_data_async().await.unwrap().try_into_vec::<f32>().unwrap() };

        for kernel in [2u8, 1u8] {
            PIXEL_BACKWARD.store(kernel, Ordering::Relaxed);
            let out_full = crate::rendering::backward::render_splats_with_pass(
                splats.clone(), &camera, glam::uvec2(w as u32, h as u32), glam::Vec3::ZERO, RasterPass::Backward,
            ).await;
            let g_full = (out_full.img * weights.clone()).sum().backward();
            let full_tr = read(splats.transforms.grad(&g_full).unwrap().flatten(0, 1)).await;
            let full_op = read(splats.raw_opacities.grad(&g_full).unwrap()).await;

            let mut avg_tr = vec![0.0f32; full_tr.len()];
            let mut avg_op = vec![0.0f32; full_op.len()];
            for phase in 0..4u32 {
                let _sub = BwdPixelSubsample::set(2, phase);
                let out_sub = crate::rendering::backward::render_splats_with_pass(
                    splats.clone(), &camera, glam::uvec2(w as u32, h as u32), glam::Vec3::ZERO, RasterPass::Backward,
                ).await;
                let g_sub = (out_sub.img * weights.clone()).sum().backward();
                let sub_tr = read(splats.transforms.grad(&g_sub).unwrap().flatten(0, 1)).await;
                let sub_op = read(splats.raw_opacities.grad(&g_sub).unwrap()).await;
                for (a, v) in avg_tr.iter_mut().zip(sub_tr) { *a += 0.25 * v; }
                for (a, v) in avg_op.iter_mut().zip(sub_op) { *a += 0.25 * v; }
            }
            let max_tr = full_tr.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-12);
            let err_tr = full_tr.iter().zip(&avg_tr).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max) / max_tr;
            let max_op = full_op.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-12);
            let err_op = full_op.iter().zip(&avg_op).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max) / max_op;
            assert!(err_tr < 1e-4, "kernel {kernel} transforms avg err {err_tr}");
            assert!(err_op < 1e-4, "kernel {kernel} opacity avg err {err_op}");
        }
        PIXEL_BACKWARD.store(0, Ordering::Relaxed);
    }

    #[tokio::test]
    async fn camera_pose_gradient_matches_finite_differences() {
        use crate::rendering::backward::burn_glue::CameraPoseGradCapture;
        use crate::rendering::kernels::camera_model::kannala_brandt_4::KannalaBrandt4Params;
        use crate::rendering::projection::{Projection, ProjectionOverride};
        let _lock = PIXEL_BWD_LOCK.lock().await;
        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        let d = d.autodiff();
        let mut rng = rand::rngs::StdRng::seed_from_u64(77);
        let n = 120;
        let means: Vec<f32> = (0..n)
            .flat_map(|_| {
                let z = rng.random_range(2.5..6.0f32);
                [rng.random_range(-0.4..0.4) * z, rng.random_range(-0.35..0.35) * z, z]
            })
            .collect();
        let rot: Vec<f32> = (0..n)
            .flat_map(|_| {
                let q = glam::Quat::from_euler(
                    glam::EulerRot::XYZ,
                    rng.random_range(-2.0..2.0),
                    rng.random_range(-2.0..2.0),
                    rng.random_range(-2.0..2.0),
                );
                [q.w, q.x, q.y, q.z]
            })
            .collect();
        let scales: Vec<f32> = (0..n * 3).map(|_| rng.random_range(-2.8..-1.6)).collect();
        let sh: Vec<f32> = (0..n * 48).map(|_| rng.random_range(-0.3..0.3)).collect();
        let opac: Vec<f32> = (0..n).map(|_| rng.random_range(-1.5..1.5)).collect();
        let splats = Splats::from_raw(means, rot, scales, sh, opac, SplatRenderMode::Default, &d).train();
        let (h, w) = (64usize, 80usize);
        let wts: Vec<f32> = (0..h * w * 4).map(|_| rng.random_range(-1.0..1.0)).collect();
        let weights = Tensor::<3>::from_data(TensorData::new(wts, [h, w, 4]), &d);

        let base_pos = glam::vec3(0.25, -0.15, 0.1);
        let base_rot = glam::Quat::from_euler(glam::EulerRot::XYZ, 0.12, -0.18, 0.08).normalize();
        let kb4 = CameraModel::KannalaBrandt4(KannalaBrandt4Params {
            k1: 0.061, k2: 0.0019, k3: -0.0038, k4: -0.0006,
        });
        let cases = [
            (Projection::Ewa, Camera::new(base_pos, base_rot, 1.0, 0.8, glam::vec2(0.5, 0.5), CameraModel::Pinhole)),
            (Projection::UtEval3d, Camera::new(base_pos, base_rot, 2.0, 1.8, glam::vec2(0.5, 0.5), kb4)),
        ];

        for (projection, cam) in cases {
            let _mode = ProjectionOverride::set(Some(projection));
            let eval_loss = |c: Camera| {
                let s = splats.clone();
                let w_t = weights.clone();
                async move {
                    let out = crate::rendering::backward::render_splats_with_pass(
                        s, &c, glam::uvec2(w as u32, h as u32), glam::Vec3::new(0.1, 0.2, 0.3),
                        RasterPass::BackwardSmoothCutoff,
                    ).await;
                    (out.img * w_t).sum().inner().into_scalar_async::<f32>().await.unwrap()
                }
            };

            let mut sums = Vec::new();
            for without_planes in [false, true] {
                super::POSE_WITHOUT_PLANES.store(without_planes, Ordering::Relaxed);
                let out = crate::rendering::backward::render_splats_with_pass(
                    splats.clone(), &cam, glam::uvec2(w as u32, h as u32), glam::Vec3::new(0.1, 0.2, 0.3),
                    RasterPass::BackwardSmoothCutoff,
                ).await;
                let _pose = CameraPoseGradCapture::enable(true);
                let _g = (out.img * weights.clone()).sum().backward();
                drop(_pose);
                sums.push(CameraPoseGradCapture::take_vec().await.expect("camera pose gradient captured"));
            }
            super::POSE_WITHOUT_PLANES.store(false, Ordering::Relaxed);
            let analytic = sums[0].clone();
            let scale = analytic.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
            for (a, b) in analytic.iter().zip(&sums[1]) {
                assert!((a - b).abs() <= 1e-4 * scale, "{projection:?}: {analytic:?} with subgroups, {:?} without", sums[1]);
            }

            let eps = 2e-4f32;
            let axes = [glam::Vec3::X, glam::Vec3::Y, glam::Vec3::Z];
            let mut fd = [0.0f32; 6];
            for i in 0..3 {
                let mut c_plus = cam;
                c_plus.position += axes[i] * eps;
                let mut c_minus = cam;
                c_minus.position -= axes[i] * eps;
                fd[i] = (eval_loss(c_plus).await - eval_loss(c_minus).await) / (2.0 * eps);

                let mut r_plus = cam;
                r_plus.rotation = (glam::Quat::from_scaled_axis(axes[i] * eps) * cam.rotation).normalize();
                let mut r_minus = cam;
                r_minus.rotation = (glam::Quat::from_scaled_axis(-axes[i] * eps) * cam.rotation).normalize();
                fd[3 + i] = (eval_loss(r_plus).await - eval_loss(r_minus).await) / (2.0 * eps);
            }
            let scale_p = fd[0..3].iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
            let scale_w = fd[3..6].iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
            eprintln!("pose_grad {projection:?}: analytic={analytic:?} fd={fd:?}");
            for i in 0..3 {
                let rel_p = (analytic[i] - fd[i]).abs() / scale_p;
                let rel_w = (analytic[3 + i] - fd[3 + i]).abs() / scale_w;
                assert!(rel_p < 0.02, "{projection:?} pos axis {i}: analytic={} fd={} rel={rel_p}", analytic[i], fd[i]);
                assert!(rel_w < 0.02, "{projection:?} rot axis {i}: analytic={} fd={} rel={rel_w}", analytic[3 + i], fd[3 + i]);
            }
        }
    }
}

/// Which rasterize backward runs: 0 = from `POSPLATS_RASTER_BWD` (per-pixel unless it is
/// `splat`), 1 = per-splat, 2 = per-pixel (`rasterize_backwards_pixel`). Tests set it directly.
/// Per-pixel trained the OSV subset 26% faster (212 vs 287 s) at the same quality
/// (PSNR 17.07 / 17.21 vs 17.18 / 17.15, 2026-10-16).
pub static PIXEL_BACKWARD: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Sum pose gradients the way browsers without subgroups do. For tests.
pub static POSE_WITHOUT_PLANES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn pixel_backward() -> bool {
    if !crate::gpu::context::subgroups() {
        return false;
    }
    use std::sync::atomic::Ordering;
    let mut v = PIXEL_BACKWARD.load(Ordering::Relaxed);
    if v == 0 {
        v = if std::env::var("POSPLATS_RASTER_BWD").as_deref() == Ok("splat") { 1 } else { 2 };
        PIXEL_BACKWARD.store(v, Ordering::Relaxed);
    }
    v == 2
}

/// Pixels per thread of the per-pixel backward: 1, 2 or 4 (`POSPLATS_BWD_PPT`). Two was
/// fastest at 2M splats on an RTX 4060 (rasterize_bwd 76 / 61 / 81 ms for 1 / 2 / 4).
pub(crate) fn pixels_per_thread() -> u32 {
    static PPT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *PPT.get_or_init(|| match std::env::var("POSPLATS_BWD_PPT").ok().and_then(|v| v.parse().ok()) {
        Some(v @ (1 | 2 | 4)) => v,
        _ => 2,
    })
}
