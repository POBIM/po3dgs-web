//! Unscented-transform (UT) projection (Wu et al., arXiv 2412.12507).
//! Supplies 2D moments for conic rendering or bounds for the 3D ray response.
//!
//! EWA linearises the camera at the splat mean: `cov2d = J Σ Jᵀ`. Far off
//! axis in a fisheye (and for splats near or behind the camera plane) that
//! tangent is a poor stand-in for the lens. The UT instead pushes `2n + 1 = 7`
//! sigma points of the camera-space Gaussian through the real `project()` and
//! takes the 2D moments of the images.
//!
//! Sigma points: `X0 = μ`, `X±i = μ ± γ sᵢ rᵢ`, with `rᵢ` the camera-space
//! rotation columns and `sᵢ` the floored scales. Parameters (Julier/Uhlmann
//! scaled UT, n = 3): α = 1, β = 2, κ = 0, so λ = α²(n + κ) − n = 0,
//! γ = √(n + λ) = √3, `w0_mean = λ/(n+λ) = 0`, `w0_cov = w0_mean + 1 − α² + β
//! = 2`, `wi = 1/(2(n+λ)) = 1/6`. All weights are non-negative, so the 2D
//! covariance is PSD by construction, and for a linear camera it equals EWA's
//! `J Σ Jᵀ` exactly.
//!
//! Two centres (see `Projection`): `Ut` keeps the splat at `project(μ)` and
//! takes the second moment about it (the centre term then vanishes, so β plays
//! no part); `UtMean` moves the splat to the weighted UT mean and takes the
//! covariance about that.

use burn::cubecl;
use burn::cubecl::cube;
use burn::cubecl::prelude::*;

use super::helpers::{calc_cov2d, clamp_cov2d};
use super::types::{Mat3, ProjectUniforms, Quat, Sym2, Vec3A};
use crate::gpu::Vec2;
use crate::rendering::kernels::camera_model::{CameraModel, calculate_project_jacobian, project};

/// How splats are projected to 2D Gaussians. Kernel-compile-time.
#[derive(Copy, Clone, PartialEq, Eq, Debug, Hash, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Projection {
    /// `J Σ Jᵀ` with the camera Jacobian at the mean.
    #[default]
    Ewa,
    /// UT second moment about `project(μ)`; the splat centre stays put.
    Ut,
    /// UT mean and covariance; the splat centre moves to the UT mean.
    UtMean,
    /// UT bounds and maximum 3D Gaussian response along a KB4 ray.
    UtEval3d,
}

impl Projection {
    pub fn name(self) -> &'static str {
        match self {
            Self::Ewa => "ewa",
            Self::Ut => "ut",
            Self::UtMean => "ut-mean",
            Self::UtEval3d => "ut-eval3d",
        }
    }

    /// The UT only pays off for the fisheye models. Pinhole is close to
    /// linear inside its frustum, and RT8's polynomial is only calibrated
    /// inside the image (its EWA Jacobian is clamped there), so both keep EWA.
    pub fn for_model(self, model: &CameraModel) -> Self {
        if self.eval3d() && !matches!(model, CameraModel::KannalaBrandt4(_)) { return Self::Ewa; }
        match model {
            CameraModel::KannalaBrandt4(_) | CameraModel::ThinPrismFisheye(_) => self,
            CameraModel::Pinhole | CameraModel::RadialTangential8(_) => Self::Ewa,
        }
    }

    pub fn sigma_points(self) -> bool {
        self != Self::Ewa
    }

    pub fn eval3d(self) -> bool { self == Self::UtEval3d }

    pub fn projected_lanes(self) -> usize { if self.eval3d() { 18 } else { 9 } }

    pub fn moves_centre(self) -> bool {
        self == Self::UtMean
    }
}

/// UT spread and weights; see the module docs. `UT_ALPHA`, `UT_BETA` and
/// `UT_KAPPA` document the choice, the f32 values below are derived from them
/// (checked by a unit test).
pub const UT_ALPHA: f64 = 1.0;
pub const UT_BETA: f64 = 2.0;
pub const UT_KAPPA: f64 = 0.0;
/// `γ = √(n + λ)`.
pub const UT_GAMMA: f32 = 1.732_050_8;
/// `λ / (n + λ)`.
pub const UT_W0_MEAN: f32 = 0.0;
/// `λ / (n + λ) + 1 − α² + β`.
pub const UT_W0_COV: f32 = 2.0;
/// `1 / (2 (n + λ))`, for each of the six off-centre points.
pub const UT_WI: f32 = 1.0 / 6.0;

/// A splat's raw (pre-blur) 2D covariance and centre, and whether every point
/// the projection used lies where the camera model is valid.
#[derive(CubeType, Copy, Clone)]
#[expand(derive(Clone, Copy))]
pub struct ProjectedGaussian {
    pub cov: Sym2,
    pub xy: Vec2,
    pub valid: bool,
}

/// Raw 2D covariance and centre for the selected projection. Shared by the
/// project, visible and backward passes so they agree bit for bit.
#[cube]
pub fn project_gaussian(
    scale: Vec3A,
    quat: Quat,
    mean_c: Vec3A,
    u: ProjectUniforms,
    #[comptime] camera_model: CameraModel,
    #[comptime] projection: Projection,
) -> ProjectedGaussian {
    if comptime![projection.sigma_points()] {
        ut_cov2d(
            scale,
            quat,
            mean_c,
            u,
            camera_model,
            comptime![projection.moves_centre()],
        )
    } else {
        let cov = calc_cov2d(scale, quat, mean_c, u, camera_model);
        let (x, y) = project(mean_c, u.pinhole_params, camera_model);
        ProjectedGaussian {
            cov,
            xy: Vec2::new(x, y),
            valid: true,
        }
    }
}

/// Whether `p` passes the same angular / depth cull the project pass applies
/// to the splat mean. NaN fails.
#[cube]
pub fn in_model_range(p: Vec3A, u: ProjectUniforms, #[comptime] camera_model: CameraModel) -> bool {
    let r = f32::sqrt(p.x() * p.x() + p.y() * p.y());
    let theta = r.atan2(p.z());
    let in_range = match camera_model {
        CameraModel::Pinhole => p.z() >= 0.01f32,
        CameraModel::KannalaBrandt4(_)
        | CameraModel::RadialTangential8(_)
        | CameraModel::ThinPrismFisheye(_) => theta <= u.half_max_render_fov,
    };
    p.is_finite() && in_range
}

/// The six off-centre sigma point offsets as columns: `γ sᵢ rᵢ` in camera
/// space.
#[cube]
fn sigma_offsets(scale: Vec3A, quat: Quat, u: ProjectUniforms) -> Mat3 {
    u.view_rotation()
        .mul_mat3(quat.to_mat3())
        .mul_diag(scale.scale(UT_GAMMA))
}

/// Images of the seven sigma points.
#[derive(CubeType, Copy, Clone)]
#[expand(derive(Clone, Copy))]
struct SigmaImages {
    y0: Vec2,
    yp0: Vec2,
    ym0: Vec2,
    yp1: Vec2,
    ym1: Vec2,
    yp2: Vec2,
    ym2: Vec2,
}

#[cube]
fn project_xy(p: Vec3A, u: ProjectUniforms, #[comptime] camera_model: CameraModel) -> Vec2 {
    let (x, y) = project(p, u.pinhole_params, camera_model);
    Vec2::new(x, y)
}

#[cube]
fn sigma_images(
    mean_c: Vec3A,
    offsets: Mat3,
    u: ProjectUniforms,
    #[comptime] camera_model: CameraModel,
) -> SigmaImages {
    SigmaImages {
        y0: project_xy(mean_c, u, camera_model),
        yp0: project_xy(mean_c.add(offsets.col0()), u, camera_model),
        ym0: project_xy(mean_c.sub(offsets.col0()), u, camera_model),
        yp1: project_xy(mean_c.add(offsets.col1()), u, camera_model),
        ym1: project_xy(mean_c.sub(offsets.col1()), u, camera_model),
        yp2: project_xy(mean_c.add(offsets.col2()), u, camera_model),
        ym2: project_xy(mean_c.sub(offsets.col2()), u, camera_model),
    }
}

/// Splat centre: `project(μ)`, or the weighted mean of the images.
#[cube]
fn sigma_centre(s: SigmaImages, #[comptime] moves_centre: bool) -> Vec2 {
    if comptime![moves_centre] {
        s.yp0
            .add(s.ym0)
            .add(s.yp1)
            .add(s.ym1)
            .add(s.yp2)
            .add(s.ym2)
            .scale(UT_WI)
            .add(s.y0.scale(UT_W0_MEAN))
    } else {
        s.y0
    }
}

/// `c + w (a − b)(a − b)ᵀ`.
#[cube]
fn add_weighted_outer(c: Sym2, a: Vec2, b: Vec2, w: f32) -> Sym2 {
    let ex = a.x() - b.x();
    let ey = a.y() - b.y();
    Sym2 {
        c00: c.c00 + w * ex * ex,
        c01: c.c01 + w * ex * ey,
        c11: c.c11 + w * ey * ey,
    }
}

#[cube]
fn ut_cov2d(
    scale: Vec3A,
    quat: Quat,
    mean_c: Vec3A,
    u: ProjectUniforms,
    #[comptime] camera_model: CameraModel,
    #[comptime] moves_centre: bool,
) -> ProjectedGaussian {
    let offsets = sigma_offsets(scale, quat, u);
    let s = sigma_images(mean_c, offsets, u, camera_model);
    let valid = in_model_range(mean_c, u, camera_model)
        && in_model_range(mean_c.add(offsets.col0()), u, camera_model)
        && in_model_range(mean_c.sub(offsets.col0()), u, camera_model)
        && in_model_range(mean_c.add(offsets.col1()), u, camera_model)
        && in_model_range(mean_c.sub(offsets.col1()), u, camera_model)
        && in_model_range(mean_c.add(offsets.col2()), u, camera_model)
        && in_model_range(mean_c.sub(offsets.col2()), u, camera_model);

    let centre = sigma_centre(s, moves_centre);
    let zero = Sym2 {
        c00: 0.0f32,
        c01: 0.0f32,
        c11: 0.0f32,
    };
    let raw = add_weighted_outer(zero, s.yp0, centre, UT_WI);
    let raw = add_weighted_outer(raw, s.ym0, centre, UT_WI);
    let raw = add_weighted_outer(raw, s.yp1, centre, UT_WI);
    let raw = add_weighted_outer(raw, s.ym1, centre, UT_WI);
    let raw = add_weighted_outer(raw, s.yp2, centre, UT_WI);
    let raw = add_weighted_outer(raw, s.ym2, centre, UT_WI);
    // The centre term is zero when the centre is `y0`.
    let raw = if comptime![moves_centre] {
        add_weighted_outer(raw, s.y0, centre, UT_W0_COV)
    } else {
        raw
    };

    ProjectedGaussian {
        cov: clamp_cov2d(raw),
        xy: centre,
        valid,
    }
}

/// Gradients of the UT projection: w.r.t. the camera-space mean, and w.r.t.
/// the camera-space scaled axes `sᵢ rᵢ` as columns (without the γ).
#[derive(CubeType, Copy, Clone)]
#[expand(derive(Clone, Copy))]
pub struct UtGrads {
    pub v_mean_c: Vec3A,
    pub v_axes: Mat3,
}

/// `2 w v_cov (a − b)`: the pull of `w (a − b)(a − b)ᵀ` on `a`, for a
/// symmetric `v_cov` in full-matrix convention (as `inverse2x2_vjp` returns).
#[cube]
fn outer_pull(v_cov: Sym2, a: Vec2, b: Vec2, w: f32) -> Vec2 {
    let e = Vec2::new(a.x() - b.x(), a.y() - b.y());
    v_cov.mul_vec2(e).scale(2.0f32 * w)
}

/// `J(p)ᵀ v`: VJP of `project()` w.r.t. the 3D point. The KB4 / TPF Jacobians
/// are exact (no clamping), which is what the UT path runs on.
#[cube]
fn project_vjp(
    p: Vec3A,
    v: Vec2,
    u: ProjectUniforms,
    #[comptime] camera_model: CameraModel,
) -> Vec3A {
    let j = calculate_project_jacobian(p, u.jacobian_clamp_limits, u.pinhole_params, camera_model);
    Vec3A::new(j.c0.dot(v), j.c1.dot(v), j.c2.dot(v))
}

/// Exact VJP of `ut_cov2d` (before the overflow clamp, which the EWA
/// backward does not differentiate either). `v_cov2d` is the gradient w.r.t.
/// the raw covariance, `v_xy` w.r.t. the splat centre.
#[allow(clippy::too_many_arguments)]
#[cube]
pub fn ut_cov2d_vjp(
    scale: Vec3A,
    quat: Quat,
    mean_c: Vec3A,
    u: ProjectUniforms,
    v_cov2d: Sym2,
    v_xy: Vec2,
    #[comptime] camera_model: CameraModel,
    #[comptime] moves_centre: bool,
) -> UtGrads {
    let offsets = sigma_offsets(scale, quat, u);
    let s = sigma_images(mean_c, offsets, u, camera_model);
    let centre = sigma_centre(s, moves_centre);

    // Covariance pull on each image (the centre's share comes next).
    let gp0 = outer_pull(v_cov2d, s.yp0, centre, UT_WI);
    let gm0 = outer_pull(v_cov2d, s.ym0, centre, UT_WI);
    let gp1 = outer_pull(v_cov2d, s.yp1, centre, UT_WI);
    let gm1 = outer_pull(v_cov2d, s.ym1, centre, UT_WI);
    let gp2 = outer_pull(v_cov2d, s.yp2, centre, UT_WI);
    let gm2 = outer_pull(v_cov2d, s.ym2, centre, UT_WI);
    let mut g0 = Vec2::new(0.0f32, 0.0f32);
    if comptime![moves_centre] {
        g0 = outer_pull(v_cov2d, s.y0, centre, UT_W0_COV);
    }
    // The centre enters every term with the opposite sign.
    let pulled = g0.add(gp0).add(gm0).add(gp1).add(gm1).add(gp2).add(gm2);
    let v_centre = Vec2::new(v_xy.x() - pulled.x(), v_xy.y() - pulled.y());

    let mut vy0 = g0.add(v_centre);
    let mut vyp0 = gp0;
    let mut vym0 = gm0;
    let mut vyp1 = gp1;
    let mut vym1 = gm1;
    let mut vyp2 = gp2;
    let mut vym2 = gm2;
    if comptime![moves_centre] {
        let vw = v_centre.scale(UT_WI);
        vy0 = g0.add(v_centre.scale(UT_W0_MEAN));
        vyp0 = gp0.add(vw);
        vym0 = gm0.add(vw);
        vyp1 = gp1.add(vw);
        vym1 = gm1.add(vw);
        vyp2 = gp2.add(vw);
        vym2 = gm2.add(vw);
    }

    let vx0 = project_vjp(mean_c, vy0, u, camera_model);
    let vxp0 = project_vjp(mean_c.add(offsets.col0()), vyp0, u, camera_model);
    let vxm0 = project_vjp(mean_c.sub(offsets.col0()), vym0, u, camera_model);
    let vxp1 = project_vjp(mean_c.add(offsets.col1()), vyp1, u, camera_model);
    let vxm1 = project_vjp(mean_c.sub(offsets.col1()), vym1, u, camera_model);
    let vxp2 = project_vjp(mean_c.add(offsets.col2()), vyp2, u, camera_model);
    let vxm2 = project_vjp(mean_c.sub(offsets.col2()), vym2, u, camera_model);

    UtGrads {
        v_mean_c: vx0
            .add(vxp0)
            .add(vxm0)
            .add(vxp1)
            .add(vxm1)
            .add(vxp2)
            .add(vxm2),
        // X±i = μ ± γ (sᵢ rᵢ).
        v_axes: Mat3::from_cols(
            vxp0.sub(vxm0).scale(UT_GAMMA),
            vxp1.sub(vxm1).scale(UT_GAMMA),
            vxp2.sub(vxm2).scale(UT_GAMMA),
        ),
    }
}
