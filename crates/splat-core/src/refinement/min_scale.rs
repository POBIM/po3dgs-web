//! Per-splat filter floor over every training camera in one kernel.
//!
//! The tensor version reads the means once per camera (hundreds of views),
//! so at millions of splats it moved tens of GB per refine. Here each thread
//! owns one splat, keeps it in registers and walks the camera table.
use burn::backend::{Backend, TensorMetadata, tensor::FloatTensor};
use burn::tensor::{DType, Shape, Tensor};
use burn_cubecl::{CubeBackend, kernel::into_contiguous};

/// Floats per camera in the packed table, see [`pack`].
const CAMERA_LANES: usize = 20;

#[burn::backend::backend_extension(Cube, Fusion)]
pub trait MinScaleOps: Backend {
    /// `means` `[N, 3]`, `cameras` `[views * CAMERA_LANES]`; returns `[N]`.
    #[fusion(dtype = means, shape = Shape::new([means[0]]))]
    fn min_scale_floor(
        means: FloatTensor<Self>,
        cameras: FloatTensor<Self>,
        views: u32,
        use_depth: bool,
        scale: f32,
    ) -> FloatTensor<Self>;
}

mod kernels {
    use burn::cubecl;
    use burn::cubecl::{cube, prelude::*};

    #[cube(launch, launch_unchecked)]
    pub fn min_scale_floor(
        means: &Tensor<f32>,
        cameras: &Tensor<f32>,
        out: &mut Tensor<f32>,
        rows: u32,
        views: u32,
        scale: f32,
        #[comptime] use_depth: bool,
    ) {
        let row = ABSOLUTE_POS as u32;
        if row >= rows {
            terminate!();
        }
        let px = means[(row * 3) as usize];
        let py = means[(row * 3 + 1) as usize];
        let pz = means[(row * 3 + 2) as usize];
        let mut radial = 3.0e38f32;
        let mut depth = 3.0e38f32;
        for v in 0..views {
            let c = (v * 20u32) as usize;
            let dx = px - cameras[c];
            let dy = py - cameras[c + 1];
            let dz = pz - cameras[c + 2];
            let fx = cameras[c + 3];
            radial = f32::min(radial, f32::sqrt(dx * dx + dy * dy + dz * dz) / f32::max(fx, 1e-6f32));
            if use_depth && cameras[c + 9] > 0.5f32 {
                let x = dx * cameras[c + 11] + dy * cameras[c + 12] + dz * cameras[c + 13];
                let y = dx * cameras[c + 14] + dy * cameras[c + 15] + dz * cameras[c + 16];
                let z = dx * cameras[c + 17] + dy * cameras[c + 18] + dz * cameras[c + 19];
                let zc = f32::max(z, 1e-12f32);
                let u = x / zc * fx + cameras[c + 5];
                let vv = y / zc * cameras[c + 4] + cameras[c + 6];
                let w = cameras[c + 7];
                let h = cameras[c + 8];
                let visible = z > 0.0f32
                    && u > w * -0.15f32
                    && u < w * 1.15f32
                    && vv > h * -0.15f32
                    && vv < h * 1.15f32;
                if visible {
                    depth = f32::min(depth, z / cameras[c + 10]);
                }
            }
        }
        let mut floor = radial;
        if use_depth && depth < 3.0e38f32 {
            floor = depth;
        }
        out[row as usize] = floor * scale;
    }
}

impl MinScaleOps for CubeBackend {
    fn min_scale_floor(
        means: FloatTensor<Self>,
        cameras: FloatTensor<Self>,
        views: u32,
        use_depth: bool,
        scale: f32,
    ) -> FloatTensor<Self> {
        use burn::cubecl::{calculate_cube_count_elemwise, prelude::CubeDim};
        let means = into_contiguous(means);
        let cameras = into_contiguous(cameras);
        let rows = means.shape().as_slice()[0];
        let out = crate::gpu::create_tensor([rows], &means.device, DType::F32);
        let cube_dim = CubeDim::new_1d(256);
        crate::gpu::launch_kernel!(kernels::min_scale_floor, [],
            &means.client,
            calculate_cube_count_elemwise(&means.client, rows, cube_dim),
            cube_dim,
            means.clone().into_tensor_arg(),
            cameras.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            rows as u32,
            views,
            scale,
            use_depth,
        );
        out
    }
}

/// Camera table: position, fx, fy, cx, cy, width, height, pinhole flag,
/// max(focal) floored, then the world-to-camera rows.
fn pack(cams: &[(crate::dataset::camera::Camera, glam::UVec2)]) -> Vec<f32> {
    use crate::rendering::kernels::camera_model::CameraModel;
    let mut table = Vec::with_capacity(cams.len() * CAMERA_LANES);
    for (camera, size) in cams {
        let p = camera.position;
        let f = camera.focal(*size);
        let center = camera.center(*size);
        let pinhole = camera.camera_model == CameraModel::Pinhole;
        let cols = glam::Mat3::from_quat(camera.rotation).to_cols_array();
        table.extend_from_slice(&[
            p.x,
            p.y,
            p.z,
            f.x,
            f.y,
            center.x,
            center.y,
            size.x as f32,
            size.y as f32,
            if pinhole { 1.0 } else { 0.0 },
            f.max_element().max(1e-6),
        ]);
        table.extend_from_slice(&cols);
    }
    table
}

/// Same contract as the tensor version in `constraints`: the smallest
/// camera-space depth over the pinhole views that see the splat, falling back
/// to the radial distance when none does, times `sqrt(factor)`.
pub(super) fn floor(
    means: &Tensor<2>,
    cams: &[(crate::dataset::camera::Camera, glam::UVec2)],
    factor: f32,
    depth_filter: bool,
) -> Option<Tensor<1>> {
    if cams.is_empty() {
        return None;
    }
    use crate::rendering::kernels::camera_model::CameraModel;
    let use_depth = depth_filter && cams.iter().any(|(c, _)| c.camera_model == CameraModel::Pinhole);
    let means = means.clone().inner();
    let table = Tensor::<1>::from_floats(pack(cams).as_slice(), &means.device());
    let out = <burn::backend::Dispatch as MinScaleOps>::min_scale_floor(
        means.into_dispatch(),
        table.into_dispatch(),
        cams.len() as u32,
        use_depth,
        factor.sqrt(),
    );
    Some(Tensor::from_dispatch(out))
}
