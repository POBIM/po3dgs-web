// SPDX-License-Identifier: Apache-2.0
// Modified by POSplats; see NOTICE.
use crate::gpu::create_tensor;
use crate::gpu::kernels::scan::prefix_sum;
use crate::gpu::kernels::sort::radix_argsort_counted;
use crate::rendering::camera::{calculate_jacobian_clamp_limits, max_render_theta};
use crate::rendering::{
    RenderAuxInner, SplatOps,
    camera::Camera,
    dim_check::DimCheck,
    gaussian_splats::{RasterPass, SplatRenderMode},
    get_tile_offset::{CHECKS_PER_ITER, get_tile_offsets},
    kernels, projection,
    render_aux::RenderOutput,
    sh::{sh_degree_from_coeffs, sh_eval_degree},
    shaders, speculative,
};
use burn::backend::TensorMetadata;
use burn::backend::ops::TransactionPrimitive;
use burn::backend::ops::{FloatTensorOps, IntTensorOps, TransactionOps};
use burn::backend::tensor::{FloatTensor, IntTensor};
use burn::cubecl::CubeDim;
use crate::gpu::CubeCount;
use burn::cubecl::calculate_cube_count_elemwise;
use burn::tensor::{DType, FloatDType, IntDType};
use burn_cubecl::CubeBackend;
use burn_cubecl::kernel::into_contiguous;
use glam::{Vec3, uvec2};
use kernels::types::RasterizeUniformsLaunch;
use std::f32::consts::PI;

#[doc(hidden)]
pub fn calc_tile_bounds(img_size: glam::UVec2) -> glam::UVec2 {
    uvec2(
        img_size.x.div_ceil(shaders::helpers::TILE_WIDTH),
        img_size.y.div_ceil(shaders::helpers::TILE_WIDTH),
    )
}

impl SplatOps for CubeBackend {
    #[allow(clippy::too_many_arguments)]
    async fn render(
        camera: &Camera,
        img_size: glam::UVec2,
        transforms: FloatTensor<Self>,
        sh_coeffs: FloatTensor<Self>,
        raw_opacities: FloatTensor<Self>,
        min_scale: FloatTensor<Self>,
        has_min_scale: bool,
        active_tiles: IntTensor<Self>,
        tile_mask: bool,
        _refine_weight: FloatTensor<Self>,
        render_mode: SplatRenderMode,
        background: Vec3,
        pass: RasterPass,
        track_entropy: bool,
    ) -> RenderOutput<Self> {
        assert!(
            img_size[0] > 0 && img_size[1] > 0,
            "Can't render images with 0 size."
        );
        let bwd_info = pass.bwd_info();
        let smooth_cutoff = pass.smooth_cutoff();

        let transforms = into_contiguous(transforms);
        let sh_coeffs = into_contiguous(sh_coeffs);
        let raw_opacities = into_contiguous(raw_opacities);
        let min_scale = into_contiguous(min_scale);

        DimCheck::new()
            .check_dims("transforms", &transforms, &["D".into(), 10.into()])
            .check_dims("sh_coeffs", &sh_coeffs, &["D".into(), "C".into(), 3.into()])
            .check_dims("raw_opacities", &raw_opacities, &["D".into()]);

        let total_splats = transforms.shape()[0] as u32;
        let sh_degree = sh_degree_from_coeffs(sh_coeffs.shape()[1] as u32);
        let sh_eval_degree = sh_eval_degree(sh_degree);
        let mip_splat = matches!(render_mode, SplatRenderMode::Mip);

        // Cull splats beyond the lens' diagonal fov with some margin, but never
        // past the angle where the distortion polynomial folds back on itself:
        // those would project mirrored into the image with huge radii. A training
        // patch culls (and clamps Jacobians below) as its whole frame does, so it
        // renders exactly its rectangle of the frame; its own fov is symmetric
        // about a principal point that may sit at its edge.
        let (frame_camera, frame_size) = camera.whole_frame(img_size);
        let half_max_render_fov = (((frame_camera.fov_x as f32).hypot(frame_camera.fov_y as f32) * 1.05)
            .min(2.0 * PI - 1e-6)
            * 0.5)
            .min(max_render_theta(&camera.camera_model) as f32);
        let pinhole_params = camera.build_pinhole_params(img_size);

        let mut project_uniforms = shaders::helpers::ProjectUniforms {
            viewmat: glam::Mat4::from(camera.world_to_local()).to_cols_array_2d(),
            camera_model: camera.camera_model,
            half_max_render_fov,
            pinhole_params,
            camera_position: [camera.position.x, camera.position.y, camera.position.z, 0.0],
            img_size: img_size.into(),
            frame_pinhole: frame_camera.build_pinhole_params(frame_size),
            frame_offset: camera.frame_offset().into(),
            tile_bounds: calc_tile_bounds(img_size).into(),
            sh_degree,
            sh_eval_degree,
            projection: projection::for_camera(&camera.camera_model),
            total_splats,
            num_visible: 0, // num_visible — not yet known.
            // Bounds on normalized coordinates, so the frame's apply to its patches.
            jacobian_clamp_limits: calculate_jacobian_clamp_limits(
                frame_size,
                frame_camera.build_pinhole_params(frame_size),
                camera.camera_model,
            ),
        };

        let device = transforms.device.clone();
        let client = transforms.client.clone();
        let kt_project = web_time::Instant::now();

        let use_web_pf = !tile_mask && !has_min_scale;
        let (
            global_from_presort_gid,
            compact_from_global,
            opacities,
            depths,
            intersect_counts,
            max_radius,
            num_visible_buf,
            num_intersections_buf,
            raw_counts_packed,
        ) = {
            let project_uniforms: &shaders::helpers::ProjectUniforms = &project_uniforms;
            let _span = tracing::trace_span!("ProjectSplats").entered();

            let total_splats = project_uniforms.total_splats as usize;
            let num_visible_buf = Self::int_zeros([1].into(), &device, IntDType::U32);
            let num_intersections_buf = Self::int_zeros([1].into(), &device, IntDType::U32);
            let raw_counts_packed = Self::int_zeros([2].into(), &device, IntDType::U32);
            let intersect_counts = Self::int_zeros([total_splats].into(), &device, IntDType::U32);
            let max_radius = Self::float_zeros([total_splats].into(), &device, FloatDType::F32);

            let global_from_presort_gid = create_tensor([total_splats], &device, DType::U32);
            let compact_from_global = create_tensor([total_splats], &device, DType::U32);
            let opacities = Self::float_zeros([total_splats].into(), &device, FloatDType::F32);
            let depths = create_tensor([total_splats], &device, DType::F32);

            let uniforms = project_uniforms.to_launch_object();
            let cube_dim = CubeDim::new_1d(kernels::project_forward::WG_SIZE);

            if total_splats > 0 {
                if use_web_pf {
                    kernels::project_forward::project_forward_web_kernel::launch(
                        &client,
                        calculate_cube_count_elemwise(&client, total_splats, cube_dim),
                        cube_dim,
                        transforms.clone().into_tensor_arg(),
                        raw_opacities.clone().into_tensor_arg(),
                        global_from_presort_gid.clone().into_tensor_arg(),
                        compact_from_global.clone().into_tensor_arg(),
                        depths.clone().into_tensor_arg(),
                        intersect_counts.clone().into_tensor_arg(),
                        raw_counts_packed.clone().into_tensor_arg(),
                        uniforms,
                        mip_splat,
                        camera.camera_model,
                        crate::rendering::depth_key::distance_depth(&camera.camera_model),
                        project_uniforms.projection,
                        matches!(pass, RasterPass::ForwardNormalized),
                    );
                } else {
                    kernels::project_forward::project_forward_kernel::launch(
                        &client,
                        calculate_cube_count_elemwise(&client, total_splats, cube_dim),
                        cube_dim,
                        active_tiles.clone().into_tensor_arg(),
                        transforms.clone().into_tensor_arg(),
                        raw_opacities.clone().into_tensor_arg(),
                        min_scale.clone().into_tensor_arg(),
                        global_from_presort_gid.clone().into_tensor_arg(),
                        compact_from_global.clone().into_tensor_arg(),
                        opacities.clone().into_tensor_arg(),
                        depths.clone().into_tensor_arg(),
                        num_visible_buf.clone().into_tensor_arg(),
                        intersect_counts.clone().into_tensor_arg(),
                        num_intersections_buf.clone().into_tensor_arg(),
                        max_radius.clone().into_tensor_arg(),
                        uniforms,
                        tile_mask,
                        mip_splat,
                        has_min_scale,
                        camera.camera_model,
                        crate::rendering::depth_key::distance_depth(&camera.camera_model),
                        project_uniforms.projection,
                        matches!(pass, RasterPass::ForwardNormalized),
                    );
                }
            }
            (
                global_from_presort_gid,
                compact_from_global,
                opacities,
                depths,
                intersect_counts,
                max_radius,
                num_visible_buf,
                num_intersections_buf,
                raw_counts_packed,
            )
        };

        let img_size: glam::UVec2 = project_uniforms.img_size.into();
        let tile_bounds: glam::UVec2 = project_uniforms.tile_bounds.into();
        let num_tiles = tile_bounds.x * tile_bounds.y;

        // Capacities for the per-visible / per-intersection buffers. With a
        // speculative plan they come from earlier steps and the real counts
        // are checked later (see `speculative`); otherwise they are read back
        // now, as the exact sizes.
        let spec = speculative::plan(img_size, total_splats, num_tiles);
        let (cap_visible, cap_intersections, exact) = match spec {
            Some((v, i)) => (v, i, None),
            None if total_splats == 0 => (1, 1, Some((0u32, 0u32))),
            None => {
                let (num_visible, num_intersections) = if use_web_pf {
                    let tp = TransactionPrimitive::<Self>::new(
                        vec![],
                        vec![],
                        vec![raw_counts_packed.clone()],
                        vec![],
                    );
                    let wait = web_time::Instant::now();
                    let data = <Self as TransactionOps<Self>>::tr_execute(tp)
                        .await
                        .expect("Failed to read packed counts");
                    crate::telemetry::timing::host::add("count_readback", wait);
                    let raw = data.read_ints[0]
                        .clone()
                        .try_into_vec::<u32>()
                        .expect("raw_counts");
                    (raw[0], raw[1])
                } else {
                    let tp = TransactionPrimitive::<Self>::new(
                        vec![],
                        vec![],
                        vec![num_visible_buf.clone(), num_intersections_buf.clone()],
                        vec![],
                    );
                    let wait = web_time::Instant::now();
                    let data = <Self as TransactionOps<Self>>::tr_execute(tp)
                        .await
                        .expect("Failed to read counts");
                    crate::telemetry::timing::host::add("count_readback", wait);
                    let num_visible = data.read_ints[0]
                        .clone()
                        .try_into_vec::<u32>()
                        .expect("num_visible")[0];
                    let num_intersections = data.read_ints[1]
                        .clone()
                        .try_into_vec::<u32>()
                        .expect("num_intersections")[0];
                    (num_visible, num_intersections)
                };
                if speculative::tracking() {
                    speculative::record(
                        (img_size.x, img_size.y),
                        total_splats,
                        num_visible,
                        num_intersections,
                    );
                }
                (num_visible.max(1), num_intersections.max(1), Some((num_visible, num_intersections)))
            }
        };
        // Host-side view of the counts: exact, or the capacities standing in.
        let (num_visible, num_intersections) =
            exact.unwrap_or((cap_visible, cap_intersections));

        // The counts every later kernel reads on the device, clamped to the
        // capacities so even an overflowing guess stays in bounds.
        let (counts, visible_n, intersections_n) = if total_splats == 0 {
            (
                Self::int_zeros([4].into(), &device, IntDType::U32),
                Self::int_zeros([1].into(), &device, IntDType::U32),
                Self::int_zeros([1].into(), &device, IntDType::U32),
            )
        } else {
            let counts = create_tensor([4], &device, DType::U32);
            let visible_n = create_tensor([1], &device, DType::U32);
            let intersections_n = create_tensor([1], &device, DType::U32);
            if use_web_pf {
                kernels::count_guards::clamp_counts_packed_kernel::launch(
                    &client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(1),
                    raw_counts_packed.clone().into_tensor_arg(),
                    counts.clone().into_tensor_arg(),
                    visible_n.clone().into_tensor_arg(),
                    intersections_n.clone().into_tensor_arg(),
                    cap_visible,
                    cap_intersections,
                );
            } else {
                kernels::count_guards::clamp_counts_kernel::launch(
                    &client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(1),
                    num_visible_buf.clone().into_tensor_arg(),
                    num_intersections_buf.clone().into_tensor_arg(),
                    counts.clone().into_tensor_arg(),
                    visible_n.clone().into_tensor_arg(),
                    intersections_n.clone().into_tensor_arg(),
                    cap_visible,
                    cap_intersections,
                );
            }
            (counts, visible_n, intersections_n)
        };
        if spec.is_some() {
            // Start the real counts' readback now, without waiting for it: the
            // copy queues behind the projection, and the trainer checks it
            // before the step changes any state.
            let (reader, handle) = (client.clone(), counts.handle.clone());
            let mut fut: speculative::CountFuture = Box::pin(async move {
                let bytes = reader
                    .read_async(vec![handle])
                    .await
                    .map_err(|e| format!("{e:?}"))?;
                let raw: &[u8] = bytes.first().ok_or("empty count readback")?.as_ref();
                let word = |k: usize| u32::from_ne_bytes(raw[k * 4..k * 4 + 4].try_into().unwrap());
                Ok([word(0), word(1), word(2), word(3)])
            });
            // One poll enqueues the copy now; the result is collected later.
            if let Some(done) = futures_lite::future::block_on(futures_lite::future::poll_once(&mut fut)) {
                fut = Box::pin(std::future::ready(done));
            }
            speculative::submit(
                fut,
                (img_size.x, img_size.y),
                total_splats,
                cap_visible,
                cap_intersections,
            );
        }

        project_uniforms.num_visible = num_visible;
        // Without the blocking count readback the projection is still in
        // flight here; with kernel timing on, attribute it to itself rather
        // than to the depth sort that follows.
        let kt = crate::telemetry::timing::host::kernel_mark::<Self>(&device, "k.project_forward", kt_project);

        let mip_splat = matches!(render_mode, SplatRenderMode::Mip);
        let num_visible_sz = cap_visible as usize;

        let global_from_compact_gid = {
            let depths = Self::float_slice(depths, &[(0..num_visible_sz).into()]);
            let global_from_presort_gid =
                Self::int_slice(global_from_presort_gid, &[(0..num_visible_sz).into()]);
            let (_, global_from_compact_gid) = tracing::trace_span!("DepthSort").in_scope(|| {
                radix_argsort_counted(depths, global_from_presort_gid, 32, Some(visible_n))
            });
            global_from_compact_gid
        };
        let kt = crate::telemetry::timing::host::kernel_mark::<Self>(&device, "k.depth_sort", kt);
        // Intersection count per sorted visible splat; slots past the real
        // visible count are reset to a harmless splat 0 / count 0.
        let compact_counts = create_tensor([num_visible_sz], &device, DType::U32);
        {
            let cube_dim = CubeDim::new_1d(kernels::count_guards::WG_SIZE);
            kernels::count_guards::finalize_visible_kernel::launch(
                &client,
                calculate_cube_count_elemwise(&client, num_visible_sz, cube_dim),
                cube_dim,
                counts.clone().into_tensor_arg(),
                global_from_compact_gid.clone().into_tensor_arg(),
                intersect_counts.into_tensor_arg(),
                compact_counts.clone().into_tensor_arg(),
                cap_visible,
            );
        }
        let cum_tiles_hit =
            tracing::trace_span!("PrefixSumGaussHits").in_scope(|| prefix_sum(compact_counts));
        let kt = crate::telemetry::timing::host::kernel_mark::<Self>(&device, "k.prefix_sum", kt);
        let projected_splats = create_tensor(
            [num_visible_sz, project_uniforms.projection.projected_lanes()],
            &device,
            DType::F32,
        );
        tracing::trace_span!("ProjectVisible").in_scope(|| {
            // Dispatched for the capacity (never empty); the kernel reads the
            // real count on the device.
            let uniforms = project_uniforms.to_launch_object();
            let cube_dim = CubeDim::new_1d(kernels::project_visible::WG_SIZE);
            if !has_min_scale {
                kernels::project_visible::project_visible_web_kernel::launch(
                    &client,
                    calculate_cube_count_elemwise(&client, num_visible_sz, cube_dim),
                    cube_dim,
                    transforms.into_tensor_arg(),
                    sh_coeffs.into_tensor_arg(),
                    raw_opacities.into_tensor_arg(),
                    counts.clone().into_tensor_arg(),
                    global_from_compact_gid.clone().into_tensor_arg(),
                    compact_from_global.clone().into_tensor_arg(),
                    projected_splats.clone().into_tensor_arg(),
                    uniforms,
                    mip_splat,
                    sh_degree,
                    sh_eval_degree,
                    camera.camera_model,
                    project_uniforms.projection,
                );
            } else {
                kernels::project_visible::project_visible_kernel::launch(
                    &client,
                    calculate_cube_count_elemwise(&client, num_visible_sz, cube_dim),
                    cube_dim,
                    transforms.into_tensor_arg(),
                    sh_coeffs.into_tensor_arg(),
                    raw_opacities.into_tensor_arg(),
                    min_scale.into_tensor_arg(),
                    counts.clone().into_tensor_arg(),
                    global_from_compact_gid.clone().into_tensor_arg(),
                    compact_from_global.clone().into_tensor_arg(),
                    projected_splats.clone().into_tensor_arg(),
                    uniforms,
                    mip_splat,
                    has_min_scale,
                    sh_degree,
                    sh_eval_degree,
                    camera.camera_model,
                    project_uniforms.projection,
                );
            }
        });
        let kt = crate::telemetry::timing::host::kernel_mark::<Self>(&device, "k.project_visible", kt);
        let buffer_size = cap_intersections as usize;
        let tile_id_from_isect = create_tensor([buffer_size], &device, DType::U32);
        let compact_gid_from_isect = create_tensor([buffer_size], &device, DType::U32);
        tracing::trace_span!("MapGaussiansToIntersect").in_scope(|| {
            let cube_dim = CubeDim::new_1d(kernels::map_gaussians::WG_SIZE);
            kernels::map_gaussians::map_gaussians_to_intersect_kernel::launch(
                &client,
                calculate_cube_count_elemwise(&client, num_visible_sz, cube_dim),
                cube_dim,
                active_tiles.clone().into_tensor_arg(),
                projected_splats.clone().into_tensor_arg(),
                cum_tiles_hit.clone().into_tensor_arg(),
                tile_id_from_isect.clone().into_tensor_arg(),
                compact_gid_from_isect.clone().into_tensor_arg(),
                project_uniforms.tile_bounds[0],
                project_uniforms.tile_bounds[1],
                counts.clone().into_tensor_arg(),
                cap_intersections,
                tile_mask,
                matches!(pass, RasterPass::ForwardNormalized),
            );
        });
        let kt = crate::telemetry::timing::host::kernel_mark::<Self>(&device, "k.map_intersections", kt);
        let bits = u32::BITS - num_tiles.leading_zeros();
        let (tile_id_from_isect, compact_gid_from_isect) = tracing::trace_span!("Tile sort")
            .in_scope(|| radix_argsort_counted(tile_id_from_isect, compact_gid_from_isect, bits, Some(intersections_n)));
        let kt = crate::telemetry::timing::host::kernel_mark::<Self>(&device, "k.tile_sort", kt);
        let cube_dim = CubeDim::new_1d(256);
        let tile_offsets = Self::int_zeros(
            [tile_bounds.y as usize, tile_bounds.x as usize, 2].into(),
            &device,
            IntDType::U32,
        );
        tracing::trace_span!("GetTileOffsets").in_scope(|| {
            get_tile_offsets::launch(
                &client,
                calculate_cube_count_elemwise(
                    &client,
                    buffer_size,
                    CubeDim::new_1d(cube_dim.x * CHECKS_PER_ITER),
                ),
                cube_dim,
                counts.clone().into_tensor_arg(),
                num_tiles,
                tile_id_from_isect.into_tensor_arg(),
                tile_offsets.clone().into_tensor_arg(),
            );
        });
        let kt = crate::telemetry::timing::host::kernel_mark::<Self>(&device, "k.tile_offsets", kt);
        let out_dim = if bwd_info { 4 } else { 1 };
        let out_img = create_tensor(
            [img_size.y as usize, img_size.x as usize, out_dim],
            &device,
            DType::F32,
        );
        let (out_packed_arg, out_f32_arg) = if bwd_info {
            (create_tensor([1], &device, DType::U32), out_img.clone())
        } else {
            (out_img.clone(), create_tensor([1], &device, DType::F32))
        };
        let total_splats = project_uniforms.total_splats as usize;
        let visible = if bwd_info {
            Self::float_zeros([total_splats].into(), &device, FloatDType::F32)
        } else {
            // Zero-init the dummy — `create_tensor` doesn't initialise, and
            // validate() may read this tensor to check its invariants.
            // Using `float_zeros` makes that read a well-defined no-op.
            Self::float_zeros([1].into(), &device, FloatDType::F32)
        };
        let peak_weight_q = if bwd_info && total_splats > 0 {
            Self::int_zeros([total_splats].into(), &device, IntDType::U32)
        } else {
            Self::int_zeros([1].into(), &device, IntDType::U32)
        };
        let track_entropy = bwd_info && track_entropy;
        let ray_entropy = if track_entropy {
            create_tensor(
                [img_size.y as usize, img_size.x as usize],
                &device,
                DType::F32,
            )
        } else {
            Self::float_zeros([1, 1].into(), &device, FloatDType::F32)
        };
        tracing::trace_span!("Rasterize").in_scope(|| {
            let uniforms = RasterizeUniformsLaunch::new(
                project_uniforms.tile_bounds[0],
                project_uniforms.img_size[0],
                project_uniforms.img_size[1],
                background.x,
                background.y,
                background.z,
                project_uniforms.frame_offset[0] as f32,
                project_uniforms.frame_offset[1] as f32,
            );
            // One cube per tile, one thread per pixel in it.
            let cube_dim = CubeDim::new_1d(shaders::helpers::TILE_SIZE);
            if bwd_info && !track_entropy && !matches!(pass, RasterPass::ForwardNormalized) {
                kernels::rasterize::rasterize_web_kernel::launch(
                    &client,
                    calculate_cube_count_elemwise(
                        &client,
                        (num_tiles * shaders::helpers::TILE_SIZE) as usize,
                        cube_dim,
                    ),
                    cube_dim,
                    compact_gid_from_isect.clone().into_tensor_arg(),
                    tile_offsets.clone().into_tensor_arg(),
                    projected_splats.clone().into_tensor_arg(),
                    out_f32_arg.into_tensor_arg(),
                    uniforms,
                    project_uniforms.tile_bounds[0],
                    smooth_cutoff,
                    project_uniforms.projection.eval3d(),
                    kernels::eval3d::lens(&project_uniforms),
                );
            } else {
                kernels::rasterize::rasterize_kernel::launch(
                    &client,
                    calculate_cube_count_elemwise(
                        &client,
                        (num_tiles * shaders::helpers::TILE_SIZE) as usize,
                        cube_dim,
                    ),
                    cube_dim,
                    compact_gid_from_isect.clone().into_tensor_arg(),
                    tile_offsets.clone().into_tensor_arg(),
                    projected_splats.clone().into_tensor_arg(),
                    out_packed_arg.into_tensor_arg(),
                    out_f32_arg.into_tensor_arg(),
                    global_from_compact_gid.clone().into_tensor_arg(),
                    visible.clone().into_tensor_arg(),
                    peak_weight_q.clone().into_tensor_arg(),
                    ray_entropy.clone().into_tensor_arg(),
                    uniforms,
                    project_uniforms.tile_bounds[0],
                    bwd_info,
                    track_entropy,
                    smooth_cutoff,
                    matches!(pass, RasterPass::ForwardNormalized),
                    project_uniforms.projection.eval3d(),
                    kernels::eval3d::lens(&project_uniforms),
                );
            }
        });
        let peak_weight = if bwd_info {
            if total_splats == 0 {
                Self::float_zeros([0].into(), &device, FloatDType::F32)
            } else {
                Self::float_mul_scalar(
                    Self::int_into_float(peak_weight_q, FloatDType::F32),
                    (1.0f32 / 65535.0f32).into(),
                )
            }
        } else {
            Self::float_zeros([1].into(), &device, FloatDType::F32)
        };
        crate::telemetry::timing::host::kernel_mark::<Self>(&device, "k.rasterize", kt);
        RenderOutput {
            out_img,
            aux: RenderAuxInner {
                num_visible,
                num_intersections,
                visible,
                peak_weight,
                max_radius,
                opacities,
                tile_offsets,
                img_size,
            },
            projected_splats,
            compact_gid_from_isect,
            project_uniforms,
            global_from_compact_gid,
            compact_from_global,
            ray_entropy,
        }
    }
}
