// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap src/features.rs (f4d9086); see NOTICE.
//! Feature records and the read-only view the mapper works on.
use anyhow::{Result, ensure};
use std::collections::BTreeMap;
#[derive(Clone, Debug)]
pub struct Feature {
    pub loma: bool,
    pub sensor: u32,
    pub id: u32,
    pub u: f64,
    pub v: f64,
    pub scale: f32,
    pub angle: f32,
    pub response: f32,
    pub rgb: [u8; 3],
    /// Stored as f16, exactly as in `POMFEA02` files: widening to f32 in RAM doubled a feature
    /// (1072 -> 560 bytes) without adding a bit, and held large dense/mapping sets out of budget.
    pub descriptor: Descriptor,
}
/// Values of one descriptor (LoMa-B). SIFT has 128; the rest of its descriptor stays zero, which
/// changes no distance and no angle.
pub const DESCRIPTOR: usize = 256;
pub type Descriptor = [half::f16; DESCRIPTOR];
impl Feature {
    /// The descriptor in f32 (exact: every value is an f16).
    pub fn descriptor_f32(&self) -> [f32; DESCRIPTOR] {
        std::array::from_fn(|i| self.descriptor[i].to_f32())
    }
    /// The descriptor scaled to unit length in f32, as completion and guided matching compare it.
    pub fn unit_descriptor(&self) -> Result<[f32; DESCRIPTOR]> {
        let mut d = self.descriptor_f32();
        let norm = d.iter().map(|v| v * v).sum::<f32>().sqrt();
        ensure!(norm.is_finite() && norm > 1e-8, "invalid LoMa descriptor norm");
        for v in &mut d { *v /= norm; }
        Ok(d)
    }
}
/// Geometry and colour of a feature for LoMa mapping (32 bytes, omitting the 512-byte descriptor
/// and unused detector metadata).
#[derive(Clone, Copy, Debug)]
pub struct MapFeature {
    pub u: f64,
    pub v: f64,
    pub sensor: u32,
    pub id: u32,
    pub rgb: [u8; 3],
}
impl From<&Feature> for MapFeature {
    #[inline]
    fn from(f: &Feature) -> Self {
        Self {
            u: f.u,
            v: f.v,
            sensor: f.sensor,
            id: f.id,
            rgb: f.rgb,
        }
    }
}
/// Read-only view of the feature fields needed by mapping, rig collapse, focal verification and
/// pair validation. Implemented for full `Feature` (preserving SIFT descriptor fallbacks) and
/// compact `MapFeature` (LoMa geometry + colour only, 32 bytes).
pub trait FeatureView: Sync {
    fn sensor(&self) -> u32;
    fn id(&self) -> u32;
    fn u(&self) -> f64;
    fn v(&self) -> f64;
    fn rgb(&self) -> [u8; 3];
    fn is_loma(&self) -> bool;
    fn as_full(&self) -> Option<&Feature>;
    fn as_full_slice(slice: &[Self]) -> Option<&[Feature]>
    where
        Self: Sized;
    fn as_full_map(map: &BTreeMap<u32, Vec<Self>>) -> Option<&BTreeMap<u32, Vec<Feature>>>
    where
        Self: Sized;
}
impl FeatureView for Feature {
    #[inline]
    fn sensor(&self) -> u32 { self.sensor }
    #[inline]
    fn id(&self) -> u32 { self.id }
    #[inline]
    fn u(&self) -> f64 { self.u }
    #[inline]
    fn v(&self) -> f64 { self.v }
    #[inline]
    fn rgb(&self) -> [u8; 3] { self.rgb }
    #[inline]
    fn is_loma(&self) -> bool { self.loma }
    #[inline]
    fn as_full(&self) -> Option<&Feature> { Some(self) }
    #[inline]
    fn as_full_slice(slice: &[Self]) -> Option<&[Feature]> { Some(slice) }
    #[inline]
    fn as_full_map(map: &BTreeMap<u32, Vec<Self>>) -> Option<&BTreeMap<u32, Vec<Feature>>> { Some(map) }
}
impl FeatureView for MapFeature {
    #[inline]
    fn sensor(&self) -> u32 { self.sensor }
    #[inline]
    fn id(&self) -> u32 { self.id }
    #[inline]
    fn u(&self) -> f64 { self.u }
    #[inline]
    fn v(&self) -> f64 { self.v }
    #[inline]
    fn rgb(&self) -> [u8; 3] { self.rgb }
    #[inline]
    fn is_loma(&self) -> bool { true }
    #[inline]
    fn as_full(&self) -> Option<&Feature> { None }
    #[inline]
    fn as_full_slice(_slice: &[Self]) -> Option<&[Feature]> { None }
    #[inline]
    fn as_full_map(_map: &BTreeMap<u32, Vec<Self>>) -> Option<&BTreeMap<u32, Vec<Feature>>> { None }
}
/// An f32 descriptor rounded to the stored f16; a shorter one is filled up with zeros.
pub fn descriptor_from_f32(d: &[f32]) -> Descriptor {
    std::array::from_fn(|i| half::f16::from_f32(d.get(i).copied().unwrap_or(0.)))
}
/// Set to stop a running reconstruction at its next check.
pub static STOP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
