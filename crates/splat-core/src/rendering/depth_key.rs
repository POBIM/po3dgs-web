//! Which camera-space quantity orders splats front to back.
//!
//! Camera z stops being a depth past 90 degrees off-axis: it turns negative,
//! and the raw-bit radix sort then puts those splats behind everything in
//! front of the camera plane. Fisheye lenses see that far, so they sort by
//! distance from the camera; narrow lenses keep z.
use crate::rendering::kernels::camera_model::CameraModel;
use std::sync::OnceLock;

thread_local! {
    static OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// While alive, renders on this thread sort by distance (`true`) or z (`false`).
#[cfg(test)]
pub(crate) struct DistanceDepthOverride(Option<bool>);

#[cfg(test)]
impl DistanceDepthOverride {
    pub(crate) fn set(distance: bool) -> Self {
        Self(OVERRIDE.with(|c| c.replace(Some(distance))))
    }
}

#[cfg(test)]
impl Drop for DistanceDepthOverride {
    fn drop(&mut self) {
        OVERRIDE.with(|c| c.set(self.0));
    }
}

/// `POSPLATS_DEPTH=z` or `=distance` forces one key for every camera model.
fn forced() -> Option<bool> {
    static V: OnceLock<Option<bool>> = OnceLock::new();
    *V.get_or_init(|| match std::env::var("POSPLATS_DEPTH").as_deref() {
        Ok("z") => Some(false),
        Ok("distance") => Some(true),
        _ => None,
    })
}

/// Whether `model` sorts splats by distance instead of camera z.
pub fn distance_depth(model: &CameraModel) -> bool {
    OVERRIDE
        .with(std::cell::Cell::get)
        .or_else(forced)
        .unwrap_or_else(|| default_for(model))
}

fn default_for(model: &CameraModel) -> bool {
    matches!(model, CameraModel::KannalaBrandt4(_) | CameraModel::ThinPrismFisheye(_))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rendering::kernels::camera_model::kannala_brandt_4::KannalaBrandt4Params;

    #[test]
    fn fisheye_models_sort_by_distance_and_narrow_lenses_by_z() {
        let kb4 = CameraModel::KannalaBrandt4(KannalaBrandt4Params { k1: 0., k2: 0., k3: 0., k4: 0. });
        assert!(default_for(&kb4));
        assert!(!default_for(&CameraModel::Pinhole));
        let _z = DistanceDepthOverride::set(false);
        assert!(!distance_depth(&kb4));
    }
}
