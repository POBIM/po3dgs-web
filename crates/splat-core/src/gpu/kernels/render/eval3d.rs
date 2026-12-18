//! Maximum Gaussian response along an inverse-KB4 camera ray (3DGUT).
//! UT supplies the tile bounds; the ray response supplies alpha and its VJP.
use crate::gpu::{Sym3, Vec3A};
use burn::cubecl;
use burn::cubecl::prelude::*;

#[derive(CubeType, Copy, Clone)]
#[expand(derive(Clone, Copy))]
pub struct RaySplat {
    pub mean: Vec3A,
    pub precision: Sym3,
}

#[cube]
impl RaySplat {
    pub fn zero() -> RaySplat {
        RaySplat {
            mean: Vec3A::new(0.0, 0.0, 0.0),
            precision: Sym3 {
                c00: 0.0,
                c01: 0.0,
                c02: 0.0,
                c11: 0.0,
                c12: 0.0,
                c22: 0.0,
            },
        }
    }
    pub fn residual(self, ray: Vec3A) -> Vec3A {
        let pr = self.precision.mul_vec3(ray);
        let t = max(ray.dot(pr), 1.0e-20f32);
        let depth = max(self.mean.dot(pr) / t, 0.0f32);
        self.mean.sub(ray.scale(depth))
    }
    pub fn sigma(self, residual: Vec3A) -> f32 {
        max(
            0.5f32 * residual.dot(self.precision.mul_vec3(residual)),
            0.0f32,
        )
    }
}

/// Lens parameters are compile-time, so variants are cached per lens/size,
/// never per camera pose. Bits give floats a stable Hash for CubeCL.
#[cube]
pub fn kb4_ray(x: f32, y: f32, #[comptime] lens: [u32; 9]) -> Vec3A {
    let px = (x - comptime![f32::from_bits(lens[2])]) / comptime![f32::from_bits(lens[0])];
    let py = (y - comptime![f32::from_bits(lens[3])]) / comptime![f32::from_bits(lens[1])];
    let radius = f32::sqrt(px * px + py * py);
    let k1 = comptime![f32::from_bits(lens[4])];
    let k2 = comptime![f32::from_bits(lens[5])];
    let k3 = comptime![f32::from_bits(lens[6])];
    let k4 = comptime![f32::from_bits(lens[7])];
    let limit = comptime![f32::from_bits(lens[8])];
    let mut theta = min(radius, limit);
    let mut lo = 0.0f32;
    let mut hi = radius * 0.0f32 + limit;
    // Safeguarded Newton also handles the image corners outside the lens.
    for _ in 0..12 {
        let t2 = theta * theta;
        let polynomial = 1.0f32 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)));
        let error = theta * polynomial - radius;
        lo = select(error < 0.0f32, theta, lo);
        hi = select(error > 0.0f32, theta, hi);
        let derivative = 1.0f32
            + t2 * (3.0f32 * k1 + t2 * (5.0f32 * k2 + t2 * (7.0f32 * k3 + t2 * 9.0f32 * k4)));
        let next = theta - error / max(derivative, 1.0e-8f32);
        theta = select(next >= lo && next <= hi, next, 0.5f32 * (lo + hi));
    }
    let scale = f32::sin(theta) / max(radius, 1.0e-12f32);
    Vec3A::new(px * scale, py * scale, f32::cos(theta))
}

pub fn lens(u: &crate::rendering::shaders::helpers::ProjectUniforms) -> [u32; 9] {
    use super::camera_model::CameraModel;
    if !u.projection.eval3d() {
        return [0; 9];
    }
    let CameraModel::KannalaBrandt4(k) = u.camera_model else {
        unreachable!("eval3d is currently supported for KB4 cameras only")
    };
    // The whole frame's lens: identical for every patch of it (rays offset at runtime).
    let p = u.frame_pinhole;
    [
        p.fx,
        p.fy,
        p.cx,
        p.cy,
        k.k1,
        k.k2,
        k.k3,
        k.k4,
        u.half_max_render_fov,
    ]
    .map(f32::to_bits)
}

#[cube]
pub fn read_ray_splat(projected: &Tensor<f32>, idx: u32) -> RaySplat {
    let b = idx as usize * projected.shape(1) + 9usize;
    RaySplat {
        mean: Vec3A::new(projected[b], projected[b + 1], projected[b + 2]),
        precision: Sym3 {
            c00: projected[b + 3],
            c01: projected[b + 4],
            c02: projected[b + 5],
            c11: projected[b + 6],
            c12: projected[b + 7],
            c22: projected[b + 8],
        },
    }
}
