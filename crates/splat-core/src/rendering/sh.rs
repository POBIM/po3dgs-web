// SPDX-License-Identifier: Apache-2.0
// Modified by POSplats; see NOTICE.
use crate::rendering::shaders;

use glam::Vec3;
const SH_C0: f32 = shaders::SH_C0;

pub const fn sh_coeffs_for_degree(degree: u32) -> u32 {
    (degree + 1).pow(2)
}

pub fn sh_degree_from_coeffs(coeffs_per_channel: u32) -> u32 {
    match coeffs_per_channel {
        1 => 0,
        4 => 1,
        9 => 2,
        16 => 3,
        25 => 4,
        _ => panic!("Invalid nr. of sh bases {coeffs_per_channel}"),
    }
}

thread_local! {
    static SH_EVAL_LIMIT: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// While alive, renders on this thread evaluate at most `degree` SH bands.
/// Higher stored bands get zero gradients, so their parameters stay put.
pub(crate) struct ShEvalLimit(Option<u32>);

impl ShEvalLimit {
    pub(crate) fn set(degree: Option<u32>) -> Self {
        Self(SH_EVAL_LIMIT.with(|c| c.replace(degree)))
    }
}

impl Drop for ShEvalLimit {
    fn drop(&mut self) {
        SH_EVAL_LIMIT.with(|c| c.set(self.0));
    }
}

/// Bands to evaluate for a model storing `stored` bands.
pub fn sh_eval_degree(stored: u32) -> u32 {
    SH_EVAL_LIMIT.with(std::cell::Cell::get).map_or(stored, |d| d.min(stored))
}

pub fn channel_to_sh(rgb: f32) -> f32 {
    (rgb - 0.5) / SH_C0
}

pub fn rgb_to_sh(rgb: Vec3) -> Vec3 {
    glam::vec3(
        channel_to_sh(rgb.x),
        channel_to_sh(rgb.y),
        channel_to_sh(rgb.z),
    )
}
