//! Native-resolution training patches for views larger than a per-step pixel budget.
//!
//! Render, loss and backward memory and time grow with the pixels a step trains (about
//! 290 bytes of unified memory per pixel on an M5 Pro, 2026-12-16). A view over the
//! budget therefore trains one patch per visit instead of the whole frame: a rectangle
//! of about the budget's area with the view's aspect, in multiples of 16 px, at full
//! resolution. The patches of a view come from a fixed layout of evenly spaced,
//! overlapping tiles that covers the frame edge to edge; each round of visits walks all
//! tiles in a fresh seeded order, so every part of the frame trains about equally often.
//! A visit whose tile has nothing to train (outside a fisheye circle, masked out) trains
//! a tile drawn at random from the rest instead.
//! Everything follows from (seed, view, visit), so a resumed run trains the same patches.
use crate::dataset::View;
use anyhow::Result;
use rand::{SeedableRng, seq::SliceRandom};

const ALIGN: u32 = 16;

pub(crate) struct PatchPlan {
    pixels: u64,
    seed: u64,
}

impl PatchPlan {
    /// `None` for a zero budget (whole frames).
    pub fn new(pixels: u64, seed: u64) -> Option<Self> {
        (pixels > 0).then_some(Self { pixels: pixels.max(u64::from(ALIGN * ALIGN)), seed })
    }

    /// Patch size for a `width` x `height` view, `None` when the whole frame fits.
    pub fn size(&self, width: u32, height: u32) -> Option<(u32, u32)> {
        let area = u64::from(width) * u64::from(height);
        if area <= self.pixels {
            return None;
        }
        let scale = (self.pixels as f64 / area as f64).sqrt();
        let side = |n: u32| ((f64::from(n) * scale) as u32 / ALIGN * ALIGN).clamp(ALIGN.min(n), n);
        let (w, h) = (side(width), side(height));
        (w < width || h < height).then_some((w, h))
    }

    /// Patch origins of a view: evenly spaced, the first at 0 and the last at the far edge.
    fn origins(full: u32, size: u32) -> Vec<u32> {
        let count = full.div_ceil(size);
        if count <= 1 {
            return vec![0];
        }
        let span = u64::from(full - size);
        (0..u64::from(count)).map(|i| ((span * i + u64::from(count - 1) / 2) / u64::from(count - 1)) as u32).collect()
    }

    /// The tiles of a `width` x `height` view, row by row.
    pub fn tiles(&self, width: u32, height: u32) -> Vec<(u32, u32, u32, u32)> {
        let Some((w, h)) = self.size(width, height) else {
            return vec![(0, 0, width, height)];
        };
        let xs = Self::origins(width, w);
        Self::origins(height, h).into_iter().flat_map(|y| xs.iter().map(move |&x| (x, y, w, h))).collect()
    }

    /// The tiles of view `index` in round `round`'s order: visit `k` trains slot
    /// `k % tiles` of round `k / tiles`.
    fn order(&self, index: usize, tiles: usize, round: u32) -> Vec<usize> {
        self.shuffled(index, tiles, u64::from(round))
    }

    fn shuffled(&self, index: usize, tiles: usize, stream: u64) -> Vec<usize> {
        let key = self.seed
            ^ (index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ stream.wrapping_mul(0xc2b2_ae3d_27d4_eb4f)
            ^ 0x7061_7463_6865_7321;
        let mut order: Vec<usize> = (0..tiles).collect();
        order.shuffle(&mut rand::rngs::StdRng::seed_from_u64(key));
        order
    }

    /// What view `index` trains on its `visit`-th visit: `None` when the whole frame
    /// fits the budget (or, rarely, no tile keeps a pixel), else that visit's patch.
    /// `view` must be resident.
    pub fn place(&self, view: &View, index: usize, visit: u32) -> Result<Option<View>> {
        if self.size(view.width, view.height).is_none() {
            return Ok(None);
        }
        let tiles = self.tiles(view.width, view.height);
        let count = tiles.len() as u32;
        let slot = self.order(index, tiles.len(), visit / count)[(visit % count) as usize];
        // An empty slot draws its stand-in at random (streams above any round's): taking
        // the next slot instead would train the tiles after empty ones twice as often.
        let stand_ins = self.shuffled(index, tiles.len(), (1 << 32) | u64::from(visit));
        for t in std::iter::once(slot).chain(stand_ins) {
            let (x, y, w, h) = tiles[t];
            if let Some(patch) = view.patch(x, y, w, h)? {
                return Ok(Some(patch));
            }
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;

    fn view(width: u32, height: u32, keep: impl Fn(u32, u32) -> bool) -> View {
        let pixels = (0..height)
            .flat_map(|y| (0..width).map(move |x| (x, y)))
            .map(|(x, y)| i32::from_le_bytes([(x % 251) as u8, (y % 241) as u8, 7, if keep(x, y) { 255 } else { 0 }]))
            .collect();
        View {
            name: "front_000001.jpg".into(),
            camera: crate::dataset::camera::Camera::new(
                glam::Vec3::ZERO,
                glam::Quat::IDENTITY,
                1.2,
                1.0,
                glam::vec2(0.5, 0.5),
                crate::rendering::kernels::camera_model::CameraModel::Pinhole,
            ),
            width,
            height,
            packed: TensorData::new(pixels, [height as usize, width as usize]),
            disk: None,
            masked: true,
            has_sky: false,
            l1_norm: 1.,
            ssim_norm: 1.,
            pairs: 0.,
            patch: None,
        }
    }

    #[test]
    fn sizes_fit_the_budget_keep_the_aspect_and_skip_small_views() {
        let plan = PatchPlan::new(1_638_400, 1).unwrap();
        assert_eq!(plan.size(1280, 1280), None);
        assert_eq!(plan.size(1000, 1000), None);
        assert_eq!(plan.size(2560, 2560), Some((1280, 1280)));
        let (w, h) = plan.size(6000, 4000).unwrap();
        assert!(u64::from(w) * u64::from(h) <= 1_638_400 && w % 16 == 0 && h % 16 == 0, "{w}x{h}");
        assert!((f64::from(w) / f64::from(h) - 1.5).abs() < 0.02);
        assert!(PatchPlan::new(0, 1).is_none());
    }

    #[test]
    fn tiles_cover_the_frame_edge_to_edge() {
        let plan = PatchPlan::new(2_000_000, 3).unwrap();
        for (width, height) in [(2560u32, 2560u32), (3000, 3000), (6000, 4000), (4032, 3024), (5792, 5792)] {
            let tiles = plan.tiles(width, height);
            let mut hits = vec![0u8; (width * height) as usize];
            for &(x, y, w, h) in &tiles {
                assert!(x + w <= width && y + h <= height);
                for row in y..y + h {
                    for col in x..x + w {
                        hits[(row * width + col) as usize] = hits[(row * width + col) as usize].saturating_add(1);
                    }
                }
            }
            assert!(hits.iter().all(|&n| n >= 1), "{width}x{height}: a pixel no tile covers");
            // Even spacing keeps overlap modest: no pixel in more than 4 tiles (2 per axis).
            assert!(hits.iter().all(|&n| n <= 4), "{width}x{height}: over-covered");
        }
    }

    #[test]
    fn a_round_of_visits_trains_every_tile_once_and_resume_repeats_it() {
        let plan = PatchPlan::new(1_638_400, 42).unwrap();
        let full = view(2560, 2560, |_, _| true);
        let tiles = plan.tiles(2560, 2560);
        assert_eq!(tiles.len(), 4);
        for round in 0..3u32 {
            let mut seen: Vec<(u32, u32)> = (0..4)
                .map(|k| plan.place(&full, 5, round * 4 + k).unwrap().unwrap().frame())
                .map(|[x, y, _, _]| (x, y))
                .collect();
            seen.sort_unstable();
            assert_eq!(seen, vec![(0, 0), (0, 1280), (1280, 0), (1280, 1280)], "round {round}");
        }
        let again = PatchPlan::new(1_638_400, 42).unwrap();
        for k in 0..12 {
            assert_eq!(plan.place(&full, 5, k).unwrap().unwrap().frame(), again.place(&full, 5, k).unwrap().unwrap().frame());
        }
        // Another view walks its own order.
        let orders: Vec<_> = (0..8).map(|i| plan.order(i, 4, 0)).collect();
        assert!(orders.iter().any(|o| *o != orders[0]));
    }

    #[test]
    fn patches_carry_native_pixels_recounted_masks_and_their_frame() {
        let plan = PatchPlan::new(1_638_400, 7).unwrap();
        // Keep only the left half: right-side tiles are masked out entirely.
        let full = view(2560, 2560, |x, _| x < 1280);
        for k in 0..8 {
            let p = plan.place(&full, 0, k).unwrap().unwrap();
            let [x, y, fw, fh] = p.frame();
            assert_eq!((x, fw, fh, p.width, p.height), (0, 2560, 2560, 1280, 1280), "visit {k} trained a masked tile");
            let words = p.packed.as_slice::<i32>().unwrap();
            let source = full.packed.as_slice::<i32>().unwrap();
            assert_eq!(words[0], source[(y * 2560) as usize]);
            assert_eq!(words[1280 * 1280 - 1], source[((y + 1279) * 2560 + 1279) as usize]);
            assert!(!p.masked && p.l1_norm == 1. && p.ssim_norm == 1.);
            assert_eq!(p.lens_camera(), &full.camera);
            assert!((p.camera.center(glam::uvec2(1280, 1280)) - (full.camera.center(glam::uvec2(2560, 2560)) - glam::vec2(0., y as f32))).length() < 1e-3);
        }
        // A tile half kept renormalizes the loss to its kept pixels.
        let half = view(2560, 2560, |x, _| x < 640);
        let p = plan.place(&half, 0, 0).unwrap().unwrap();
        assert!(p.masked && (p.l1_norm - 2.).abs() < 1e-6);
        // Kept pixels off the SSIM window (alpha 128..254) keep a patch masked even with
        // every ignored pixel outside it; a sky-only patch trains the sky alpha alone.
        let mut border = view(2560, 2560, |x, _| x < 1280);
        border.packed = TensorData::new(
            border.packed.as_slice::<i32>().unwrap().iter().map(|&w| if w as u32 >> 24 == 255 { (w as u32 & 0x80ff_ffff) as i32 } else { w }).collect(),
            [2560, 2560],
        );
        let p = border.patch(0, 0, 1280, 1280).unwrap().unwrap();
        assert!(p.masked && p.l1_norm == 1. && p.ssim_norm == 0.);
        let mut sky = view(2560, 2560, |x, _| x < 1280);
        sky.packed = TensorData::new(
            sky.packed.as_slice::<i32>().unwrap().iter().map(|&w| if w as u32 >> 24 == 0 { (w & 0x00ff_ffff) | (i32::from(crate::dataset::mask::MASK_SKY) << 24) } else { w }).collect(),
            [2560, 2560],
        );
        sky.has_sky = true;
        let p = sky.patch(1280, 0, 1280, 1280).unwrap().unwrap();
        assert!(p.masked && p.has_sky && p.l1_norm == 0. && p.ssim_norm == 0.);
        // Empty slots train stand-ins drawn evenly from the kept tiles.
        let left = (0..400).filter_map(|k| plan.place(&full, 3, k).unwrap()).map(|p| p.frame()[1]).collect::<Vec<_>>();
        assert_eq!(left.len(), 400);
        let top = left.iter().filter(|&&y| y == 0).count();
        assert!((150..=250).contains(&top), "{top} of 400 visits trained the top tile");
        // Nothing kept anywhere: train the whole frame rather than fail.
        assert!(plan.place(&view(2560, 2560, |_, _| false), 0, 0).unwrap().is_none());
        // Whole frames that fit are left alone.
        assert!(plan.place(&view(1024, 1024, |_, _| true), 0, 0).unwrap().is_none());
    }

    /// A patch's camera renders exactly that rectangle of the full render, for a pinhole
    /// and a fisheye lens, under both projections.
    #[tokio::test]
    async fn a_patch_camera_renders_its_rectangle_of_the_frame() {
        use crate::model::splats::{SplatRenderMode, TextureMode, render_splats};
        use crate::rendering::kernels::camera_model::{CameraModel, kannala_brandt_4::KannalaBrandt4Params};
        use crate::rendering::projection::{Projection, ProjectionOverride};
        use rand::{RngExt, SeedableRng};
        let d: burn::tensor::Device = crate::gpu::test_helpers::test_device().await.into();
        let mut rng = rand::rngs::StdRng::seed_from_u64(9);
        let n = 600;
        let mut means = vec![];
        for _ in 0..n {
            means.extend([rng.random_range(-2.0..2.0f32), rng.random_range(-1.5..1.5f32), rng.random_range(1.0..5.0f32)]);
        }
        let splats = crate::rendering::Splats::from_raw(
            means,
            (0..n).flat_map(|_| [1., 0., 0., 0.]).collect(),
            (0..n * 3).map(|_| rng.random_range(0.02..0.25f32).ln()).collect(),
            (0..n * 48).map(|i| if i % 48 < 3 { rng.random_range(-0.5..0.5f32) } else { 0.0 }).collect(),
            (0..n).map(|_| rng.random_range(-1.0..2.0f32)).collect(),
            SplatRenderMode::Default,
            &d,
        );
        let full = glam::uvec2(256, 192);
        let lenses = [
            CameraModel::Pinhole,
            CameraModel::KannalaBrandt4(KannalaBrandt4Params { k1: 0.061, k2: 0.0019, k3: -0.0038, k4: -0.0006 }),
        ];
        for projection in [Projection::Ewa, Projection::UtEval3d] {
            let _mode = ProjectionOverride::set(Some(projection));
            for model in lenses {
                let fov = if model == CameraModel::Pinhole { 1.3 } else { 2.6 };
                let camera = crate::dataset::camera::Camera::new(
                    glam::vec3(0.1, -0.1, -0.5),
                    glam::Quat::from_rotation_y(0.1),
                    fov,
                    fov * 0.8,
                    glam::vec2(0.51, 0.48),
                    model,
                );
                let render = async |camera: crate::dataset::camera::Camera, size| {
                    let (img, _) = render_splats(splats.clone(), &camera, size, glam::Vec3::ZERO, None, TextureMode::Float).await;
                    img.into_data_async().await.unwrap().try_into_vec::<f32>().unwrap()
                };
                let whole = render(camera, full).await;
                for (offset, size) in [(glam::uvec2(0, 0), glam::uvec2(128, 96)), (glam::uvec2(128, 96), glam::uvec2(128, 96)), (glam::uvec2(48, 32), glam::uvec2(160, 112))] {
                    let part = render(camera.patch(full, offset, size), size).await;
                    let (mut worst, mut covered) = (0f32, 0);
                    for y in 0..size.y {
                        for x in 0..size.x {
                            for c in 0..4 {
                                let a = whole[(((y + offset.y) * full.x + x + offset.x) * 4 + c) as usize];
                                let b = part[((y * size.x + x) * 4 + c) as usize];
                                worst = worst.max((a - b).abs());
                                covered += usize::from(c == 3 && a > 0.2);
                            }
                        }
                    }
                    assert!(covered > (size.x * size.y / 4) as usize, "{projection:?} {model:?} patch at {offset} is mostly empty");
                    assert!(worst < 1e-3, "{projection:?} {model:?} patch at {offset} differs by {worst}");
                }
            }
        }
    }
}
