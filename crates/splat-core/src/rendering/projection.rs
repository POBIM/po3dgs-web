//! Training persists its projection in the checkpoint; render/resume restore it.
//! Unconfigured library renders use EWA. UT eval3d supports KB4 cameras only.

use crate::rendering::kernels::camera_model::CameraModel;
pub use crate::rendering::kernels::unscented::Projection;

thread_local! {
    static OVERRIDE: std::cell::Cell<Option<Projection>> = const { std::cell::Cell::new(None) };
}

/// While alive, renders on this thread use the selected checkpoint/CLI projection.
pub(crate) struct ProjectionOverride(Option<Projection>);

impl ProjectionOverride {
    pub(crate) fn set(projection: Option<Projection>) -> Self {
        Self(OVERRIDE.with(|c| c.replace(projection)))
    }
}

impl Drop for ProjectionOverride {
    fn drop(&mut self) {
        OVERRIDE.with(|c| c.set(self.0));
    }
}

/// The projection a render through `model` uses.
pub fn for_camera(model: &CameraModel) -> Projection {
    OVERRIDE
        .with(std::cell::Cell::get)
        .unwrap_or_default()
        .for_model(model)
}
