use crate::dataset::camera::Camera;
use burn::tensor::TensorData;

/// Where a training patch of a large view sits in that view (see [`View::patch`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PatchOrigin {
    pub x: u32,
    pub y: u32,
    pub full_width: u32,
    pub full_height: u32,
    /// The full view's camera: it names the lens (vignette row) and sets the vignette
    /// and colour-grid geometry, which belong to the whole frame.
    pub full_camera: Camera,
}

#[derive(Clone)]
pub struct View {
    pub name: String,
    pub camera: Camera,
    pub width: u32,
    pub height: u32,
    /// Empty for a photo on the disk: [`View::packed_data`] has the pixels of both.
    pub packed: TensorData,
    pub(crate) disk: Option<super::packed_store::DiskImage>,
    pub masked: bool,
    pub has_sky: bool,
    pub l1_norm: f32,
    pub ssim_norm: f32,
    /// Neighbouring pixels (right and below) that are both kept with their whole window:
    /// the pairs the detail loss compares. Every pair of the image when it is not masked.
    pub pairs: f32,
    /// Set on a training patch: its place in the full view.
    pub patch: Option<PatchOrigin>,
}
/// 2D observations of the sparse points per image name: `(x, y, point id)`.
pub type Observations = std::collections::BTreeMap<String, Vec<(f32, f32, u64)>>;

#[derive(Clone, Default)]
pub struct Dataset {
    pub views: Vec<View>,
    /// Seed positions `[x, y, z, ...]` and colours in `0..=1`.
    pub xyz: Vec<f32>,
    pub rgb: Vec<f32>,
    /// The sparse cloud before a point edit, when the seeds were edited: what the
    /// reconstruction saw, for the seed guard.
    pub unedited_xyz: Option<Vec<f32>>,
    /// What each image saw, for the exposure estimate; empty when unknown.
    pub observations: Observations,
}

/// Neighbouring pixels of a packed `width`-wide image (right and below) whose alphas are both
/// 255; see [`View::pairs`].
pub(crate) fn kept_pairs(pixels: &[i32], width: usize) -> f32 {
    let kept = |p: i32| (p as u32) >> 24 == 255;
    let mut pairs = 0u64;
    for (y, row) in pixels.chunks_exact(width).enumerate() {
        pairs += row.windows(2).filter(|p| kept(p[0]) && kept(p[1])).count() as u64;
        if let Some(below) = pixels.get((y + 1) * width..(y + 2) * width) {
            pairs += row.iter().zip(below).filter(|(a, b)| kept(**a) && kept(**b)).count() as u64;
        }
    }
    pairs as f32
}

impl View {
    /// A resident view from packed RGBA pixels whose alpha is a [`super::mask::window_mask`]
    /// (255 everywhere without a mask).
    pub fn new(name: String, camera: Camera, width: u32, height: u32, pixels: Vec<i32>, masked: bool) -> anyhow::Result<Self> {
        let area = width as usize * height as usize;
        anyhow::ensure!(area > 0 && pixels.len() == area, "{name}: {} pixels for {width}x{height}", pixels.len());
        let (mut valid_l1, mut valid_ssim, mut has_sky) = (0u64, 0u64, false);
        for &p in &pixels {
            let a = (p as u32 >> 24) as u8;
            valid_l1 += u64::from(a >= 128);
            valid_ssim += u64::from(a == 255);
            has_sky |= a == super::mask::MASK_SKY;
        }
        anyhow::ensure!(valid_l1 > 0, "{name} has no kept pixels");
        let pairs = kept_pairs(&pixels, width as usize);
        let data = TensorData::new(pixels, [height as usize, width as usize]);
        Ok(Self {
            name,
            camera,
            width,
            height,
            // Shared bytes: cloning a view or uploading it copies no pixels on the host.
            packed: TensorData::from_bytes(data.bytes.shared(), data.shape, data.dtype),
            disk: None,
            masked: masked && valid_l1 < area as u64,
            has_sky: masked && has_sky,
            l1_norm: area as f32 / valid_l1 as f32,
            ssim_norm: if valid_ssim == 0 { 0. } else { area as f32 / valid_ssim as f32 },
            pairs,
            patch: None,
        })
    }

    /// The view at `1/factor` resolution.
    pub fn scaled(&self, factor: u32) -> anyhow::Result<Self> {
        if factor == 1 { Ok(self.clone()) } else { super::pyramid::downscale(self, factor) }
    }

    /// The camera of the whole frame: this view's own, or the full view's for a patch.
    pub fn lens_camera(&self) -> &Camera {
        self.patch.as_ref().map_or(&self.camera, |p| &p.full_camera)
    }

    /// `(x, y, full width, full height)`: this view's place in its whole frame.
    pub fn frame(&self) -> [u32; 4] {
        self.patch.map_or([0, 0, self.width, self.height], |p| [p.x, p.y, p.full_width, p.full_height])
    }

    /// The `width` x `height` rectangle at (`x`, `y`) as a view of its own: native-resolution
    /// pixels, the camera of that rectangle and mask statistics recounted over it. `None`
    /// when the rectangle has nothing to train: no kept pixel and no sky (a sky-only patch
    /// trains the sky alpha alone).
    pub fn patch(&self, x: u32, y: u32, width: u32, height: u32) -> anyhow::Result<Option<Self>> {
        anyhow::ensure!(self.patch.is_none(), "{} is already a patch", self.name);
        anyhow::ensure!(
            width > 0 && height > 0 && x + width <= self.width && y + height <= self.height,
            "patch {width}x{height} at ({x}, {y}) is outside {}x{}", self.width, self.height
        );
        let packed = self.packed_data()?;
        let words = packed.as_slice::<i32>().map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let (full_w, (x, y, w, h)) = (self.width as usize, (x as usize, y as usize, width as usize, height as usize));
        let mut pixels = Vec::with_capacity(w * h);
        let (mut valid_l1, mut valid_ssim, mut has_sky) = (0u64, 0u64, false);
        for row in y..y + h {
            let line = &words[row * full_w + x..row * full_w + x + w];
            for &word in line {
                let a = (word as u32 >> 24) as u8;
                valid_l1 += u64::from(a >= 128);
                valid_ssim += u64::from(a == 255);
                has_sky |= a == super::mask::MASK_SKY;
            }
            pixels.extend_from_slice(line);
        }
        let has_sky = self.masked && has_sky;
        if valid_l1 == 0 && !has_sky {
            return Ok(None);
        }
        let area = (w * h) as f32;
        let full = glam::uvec2(self.width, self.height);
        let (offset, size) = (glam::uvec2(x as u32, y as u32), glam::uvec2(width, height));
        Ok(Some(Self {
            name: self.name.clone(),
            camera: self.camera.patch(full, offset, size),
            width,
            height,
            pairs: kept_pairs(&pixels, w),
            packed: TensorData::new(pixels, [h, w]),
            disk: None,
            // SSIM-border pixels (kept, alpha 128..254) can lie in a patch whose ignored
            // pixels lie just outside it: still masked.
            masked: self.masked && valid_ssim < (w * h) as u64,
            has_sky,
            l1_norm: if valid_l1 == 0 { 0. } else { area / valid_l1 as f32 },
            ssim_norm: if valid_ssim == 0 { 0. } else { area / valid_ssim as f32 },
            patch: Some(PatchOrigin {
                x: offset.x,
                y: offset.y,
                full_width: self.width,
                full_height: self.height,
                full_camera: self.camera,
            }),
        }))
    }

    pub fn packed_data(&self) -> anyhow::Result<TensorData> {
        match &self.disk {
            Some(photo) => photo.read(self.width, self.height),
            None => Ok(self.packed.clone()),
        }
    }
}
