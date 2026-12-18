pub mod adam;
pub(crate) mod adam16;
pub(crate) mod fused_adam;
pub(crate) mod host_moments;
use adam::{AdamScaled, AdamState};
pub(crate) struct SplatOptim {
    pub(crate) adam: AdamScaled,
    pub(crate) transforms: AdamState<2>,
    pub(crate) sh_coeffs: AdamState<3>,
    pub(crate) opacities: AdamState<1>,
}
pub(crate) mod perturbation;
