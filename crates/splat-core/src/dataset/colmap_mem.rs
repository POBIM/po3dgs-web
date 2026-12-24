//! In-memory COLMAP (.bin / .txt) parser and image decoder for browser WASM & native use.

use super::{
    manifest::{Dataset, Observations, View},
    mask::window_mask,
    packed_store::PhotoStore,
    seeds::{SeedPoint, filter_seeds},
};
use crate::rendering::{
    camera::{Camera, focal_to_fov},
    kernels::camera_model::{
        CameraModel, kannala_brandt_4::KannalaBrandt4Params, radial_tangential_8::RadialTangential8Params,
    },
};
use anyhow::{Context, Result, bail, ensure};
use glam::{Quat, Vec2, Vec3};
use image::imageops::FilterType;
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::io::{Cursor, Read};
use std::rc::Rc;

pub struct ColmapBytes<'a> {
    pub cameras: &'a [u8],
    pub cameras_is_text: bool,
    pub images: &'a [u8],
    pub images_is_text: bool,
    pub points3d: &'a [u8],
    pub points3d_is_text: bool,
    /// Map of image filename (or basename) -> raw encoded image bytes (JPEG/PNG/WebP).
    pub image_files: &'a dyn ImageFiles,
    /// Optional masks by the same names: 255 trains, 64 is sky, anything else is ignored.
    pub mask_files: &'a dyn ImageFiles,
    /// Downscale longest edge to at most `max_dim` (0 keeps original size).
    pub max_dim: u32,
    /// What becomes of the decoded photos.
    pub store: PhotoStore,
}

/// Encoded photos or masks by name. They are asked for one at a time, so that not all of them have
/// to be in the trainer's memory at once.
pub trait ImageFiles {
    fn read(&self, name: &str) -> Option<Cow<'_, [u8]>>;
}

impl ImageFiles for HashMap<String, Vec<u8>> {
    fn read(&self, name: &str) -> Option<Cow<'_, [u8]>> {
        self.get(name).map(|bytes| bytes.as_slice().into())
    }
}

pub fn pack_rgba8_to_i32(rgba: &[u8]) -> Vec<i32> {
    rgba.chunks_exact(4)
        .map(|px| u32::from_le_bytes([px[0], px[1], px[2], px[3]]) as i32)
        .collect()
}

/// COLMAP's SIMPLE_RADIAL, RADIAL and OPENCV polynomials.
fn radial_tangential(k1: f64, k2: f64, p1: f64, p2: f64) -> CameraModel {
    if [k1, k2, p1, p2] == [0.; 4] {
        return CameraModel::Pinhole;
    }
    CameraModel::RadialTangential8(RadialTangential8Params {
        k1: k1 as f32, k2: k2 as f32, p1: p1 as f32, p2: p2 as f32, k3: 0., k4: 0., k5: 0., k6: 0.,
    })
}

struct CameraData {
    width: u32,
    height: u32,
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    model: CameraModel,
}

struct BinReader<'a> {
    cursor: Cursor<&'a [u8]>,
    len: u64,
}

impl<'a> BinReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            len: data.len() as u64,
            cursor: Cursor::new(data),
        }
    }

    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut b = [0u8; N];
        self.cursor.read_exact(&mut b)?;
        Ok(b)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.bytes::<1>()?[0])
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }

    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.bytes()?))
    }

    fn f64(&mut self) -> Result<f64> {
        let x = f64::from_le_bytes(self.bytes()?);
        ensure!(x.is_finite(), "Non-finite COLMAP float");
        Ok(x)
    }

    fn count(&mut self, min_bytes: u64) -> Result<usize> {
        let n = self.u64()?;
        let rem = self.len.saturating_sub(self.cursor.position());
        ensure!(n <= rem / min_bytes.max(1), "Invalid COLMAP record count");
        Ok(usize::try_from(n)?)
    }

    fn skip(&mut self, n: u64) -> Result<()> {
        let next = self.cursor.position().saturating_add(n);
        ensure!(next <= self.len, "Truncated COLMAP binary file");
        self.cursor.set_position(next);
        Ok(())
    }

    fn cstring(&mut self) -> Result<String> {
        let mut b = Vec::new();
        loop {
            let c = self.u8()?;
            if c == 0 {
                break;
            }
            ensure!(b.len() < 4096, "Image name too long");
            b.push(c);
        }
        Ok(String::from_utf8(b)?)
    }
}

fn parse_cameras_bin(data: &[u8]) -> Result<BTreeMap<i32, CameraData>> {
    let mut r = BinReader::new(data);
    let count = r.count(24)?;
    let mut cams = BTreeMap::new();
    for _ in 0..count {
        let id = r.i32()?;
        let model_id = r.i32()?;
        let w = r.u64()? as u32;
        let h = r.u64()? as u32;
        let (fx, fy, cx, cy, model) = match model_id {
            0 => {
                // SIMPLE_PINHOLE: f, cx, cy
                let f = r.f64()?;
                (f, f, r.f64()?, r.f64()?, CameraModel::Pinhole)
            }
            1 => {
                // PINHOLE: fx, fy, cx, cy
                (r.f64()?, r.f64()?, r.f64()?, r.f64()?, CameraModel::Pinhole)
            }
            2 => {
                // SIMPLE_RADIAL: f, cx, cy, k
                let f = r.f64()?;
                let cx = r.f64()?;
                let cy = r.f64()?;
                (f, f, cx, cy, radial_tangential(r.f64()?, 0., 0., 0.))
            }
            3 => {
                // RADIAL: f, cx, cy, k1, k2
                let f = r.f64()?;
                let cx = r.f64()?;
                let cy = r.f64()?;
                (f, f, cx, cy, radial_tangential(r.f64()?, r.f64()?, 0., 0.))
            }
            4 => {
                // OPENCV: fx, fy, cx, cy, k1, k2, p1, p2
                let (fx, fy, cx, cy) = (r.f64()?, r.f64()?, r.f64()?, r.f64()?);
                (fx, fy, cx, cy, radial_tangential(r.f64()?, r.f64()?, r.f64()?, r.f64()?))
            }
            5 => {
                // OPENCV_FISHEYE: fx, fy, cx, cy, k1, k2, k3, k4
                let (fx, fy, cx, cy) = (r.f64()?, r.f64()?, r.f64()?, r.f64()?);
                let kb4 = KannalaBrandt4Params {
                    k1: r.f64()? as f32,
                    k2: r.f64()? as f32,
                    k3: r.f64()? as f32,
                    k4: r.f64()? as f32,
                };
                (fx, fy, cx, cy, CameraModel::KannalaBrandt4(kb4))
            }
            other => bail!("Unsupported COLMAP camera model id {other}"),
        };
        cams.insert(
            id,
            CameraData {
                width: w,
                height: h,
                fx,
                fy,
                cx,
                cy,
                model,
            },
        );
    }
    Ok(cams)
}

fn parse_cameras_txt(data: &[u8]) -> Result<BTreeMap<i32, CameraData>> {
    let text = std::str::from_utf8(data).context("cameras.txt must be UTF-8")?;
    let mut cams = BTreeMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        ensure!(parts.len() >= 7, "Invalid cameras.txt line: {line}");
        let id: i32 = parts[0].parse()?;
        let model_name = parts[1];
        let w: u32 = parts[2].parse()?;
        let h: u32 = parts[3].parse()?;
        let p = |idx: usize| -> Result<f64> { Ok(parts[idx].parse()?) };
        let (fx, fy, cx, cy, model) = match model_name {
            "SIMPLE_PINHOLE" => {
                let f = p(4)?;
                (f, f, p(5)?, p(6)?, CameraModel::Pinhole)
            }
            "SIMPLE_RADIAL" | "RADIAL" => {
                ensure!(parts.len() >= if model_name == "RADIAL" { 9 } else { 8 }, "Invalid {model_name} line");
                let f = p(4)?;
                let k2 = if model_name == "RADIAL" { p(8)? } else { 0. };
                (f, f, p(5)?, p(6)?, radial_tangential(p(7)?, k2, 0., 0.))
            }
            "PINHOLE" => (p(4)?, p(5)?, p(6)?, p(7)?, CameraModel::Pinhole),
            "OPENCV" => {
                ensure!(parts.len() >= 12, "Invalid OPENCV line");
                (p(4)?, p(5)?, p(6)?, p(7)?, radial_tangential(p(8)?, p(9)?, p(10)?, p(11)?))
            }
            "OPENCV_FISHEYE" => {
                ensure!(parts.len() >= 12, "Invalid OPENCV_FISHEYE line");
                let kb4 = KannalaBrandt4Params {
                    k1: p(8)? as f32,
                    k2: p(9)? as f32,
                    k3: p(10)? as f32,
                    k4: p(11)? as f32,
                };
                (p(4)?, p(5)?, p(6)?, p(7)?, CameraModel::KannalaBrandt4(kb4))
            }
            other => bail!("Unsupported COLMAP camera model {other}"),
        };
        cams.insert(
            id,
            CameraData {
                width: w,
                height: h,
                fx,
                fy,
                cx,
                cy,
                model,
            },
        );
    }
    Ok(cams)
}

struct Record {
    name: String,
    camera: Camera,
    width: u32,
    /// Triangulated points seen: `(x, y, point id)` in the camera's pixels.
    seen: Vec<(f32, f32, u64)>,
}

fn parse_images_bin(
    data: &[u8],
    cams: &BTreeMap<i32, CameraData>,
) -> Result<Vec<Record>> {
    let mut r = BinReader::new(data);
    let count = r.count(64)?;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let _id = r.i32()?;
        let q = [r.f64()?, r.f64()?, r.f64()?, r.f64()?];
        let t = Vec3::new(r.f64()? as f32, r.f64()? as f32, r.f64()? as f32);
        let cam_id = r.i32()?;
        let name = r.cstring()?;
        let mut seen = Vec::new();
        for _ in 0..r.count(24)? {
            let (x, y, id) = (r.f64()? as f32, r.f64()? as f32, r.u64()?);
            // An untriangulated keypoint carries id -1.
            if id != u64::MAX {
                seen.push((x, y, id));
            }
        }
        let c = cams
            .get(&cam_id)
            .with_context(|| format!("Unknown camera_id {cam_id} for {name}"))?;
        let camera = make_camera(c, q, t)?;
        out.push(Record { name, camera, width: c.width, seen });
    }
    Ok(out)
}

fn parse_images_txt(
    data: &[u8],
    cams: &BTreeMap<i32, CameraData>,
) -> Result<Vec<Record>> {
    let text = std::str::from_utf8(data).context("images.txt must be UTF-8")?;
    let mut out = Vec::new();
    // A view without points has an empty second line, so only comments are dropped here.
    let mut lines = text.lines().map(str::trim).filter(|l| !l.starts_with('#'));
    while let Some(header) = lines.next() {
        if header.is_empty() {
            continue;
        }
        let points: Vec<&str> = lines.next().unwrap_or_default().split_whitespace().collect();
        let seen = points
            .chunks_exact(3)
            .filter(|p| p[2] != "-1")
            .map(|p| Ok((p[0].parse()?, p[1].parse()?, p[2].parse()?)))
            .collect::<Result<Vec<_>>>()?;
        let parts: Vec<&str> = header.split_whitespace().collect();
        ensure!(parts.len() >= 10, "Invalid images.txt line: {header}");
        let q = [
            parts[1].parse()?,
            parts[2].parse()?,
            parts[3].parse()?,
            parts[4].parse()?,
        ];
        let t = Vec3::new(
            parts[5].parse::<f64>()? as f32,
            parts[6].parse::<f64>()? as f32,
            parts[7].parse::<f64>()? as f32,
        );
        let cam_id: i32 = parts[8].parse()?;
        let name = parts[9..].join(" ");
        let c = cams
            .get(&cam_id)
            .with_context(|| format!("Unknown camera_id {cam_id} for {name}"))?;
        let camera = make_camera(c, q, t)?;
        out.push(Record { name, camera, width: c.width, seen });
    }
    Ok(out)
}

fn make_camera(c: &CameraData, q: [f64; 4], t: Vec3) -> Result<Camera> {
    let rotation = Quat::from_xyzw(q[1] as f32, q[2] as f32, q[3] as f32, q[0] as f32);
    ensure!(rotation.length_squared() > 1e-6, "Degenerate camera quat");
    let inv = rotation.normalize().conjugate();
    let cam = Camera::new(
        inv * -t,
        inv,
        focal_to_fov(c.fx, c.width, &c.model),
        focal_to_fov(c.fy, c.height, &c.model),
        Vec2::new(
            (c.cx / c.width as f64) as f32,
            (c.cy / c.height as f64) as f32,
        ),
        c.model,
    );
    ensure!(cam.is_valid(), "Invalid camera parameters");
    Ok(cam)
}

fn parse_points3d_bin(data: &[u8]) -> Result<Vec<SeedPoint>> {
    let mut r = BinReader::new(data);
    let count = r.count(43)?;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let _id = r.u64()?;
        let xyz = [r.f64()? as f32, r.f64()? as f32, r.f64()? as f32];
        let rgb = r.bytes::<3>()?.map(|c| c as f32 / 255.0);
        let error = r.f64()? as f32;
        let track_len = r.count(8)?;
        r.skip(track_len as u64 * 8)?;
        if xyz.iter().all(|v| v.is_finite()) {
            out.push(SeedPoint { xyz, rgb, error, track_len: track_len as u32 });
        }
    }
    Ok(out)
}

fn parse_points3d_txt(data: &[u8]) -> Result<Vec<SeedPoint>> {
    let text = std::str::from_utf8(data).context("points3D.txt must be UTF-8")?;
    let mut out = Vec::new();
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let parts: Vec<&str> = line.split_whitespace().collect();
        ensure!(parts.len() >= 8, "Invalid points3D.txt line: {line}");
        let xyz: [f32; 3] = [parts[1].parse()?, parts[2].parse()?, parts[3].parse()?];
        let rgb = [parts[4].parse::<u8>()?, parts[5].parse()?, parts[6].parse()?].map(|c| c as f32 / 255.0);
        if xyz.iter().all(|v| v.is_finite()) {
            out.push(SeedPoint { xyz, rgb, error: parts[7].parse()?, track_len: ((parts.len() - 8) / 2) as u32 });
        }
    }
    Ok(out)
}

/// `name`, or the same file without its folders.
fn find<'a>(files: &'a dyn ImageFiles, name: &str) -> Option<Cow<'a, [u8]>> {
    files.read(name).or_else(|| files.read(name.rsplit('/').next()?))
}

/// A photo as it is trained on: at its training size, with its mask in the alpha bytes.
pub struct DecodedPhoto {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<i32>,
    pub masked: bool,
}

/// A mask as [`window_mask`] gives it, for a photo of `w` x `h`.
fn decode_mask(name: &str, bytes: &[u8], w: u32, h: u32) -> Result<Rc<[u8]>> {
    type Mask = (Vec<u8>, [u32; 2], Rc<[u8]>);
    thread_local! {
        // Photos of one lens have the same mask, and it takes as long as the photo.
        static LAST: RefCell<Option<Mask>> = const { RefCell::new(None) };
    }
    let known = LAST.with_borrow(|last| last.as_ref().filter(|(of, size, _)| *size == [w, h] && of == bytes).map(|(_, _, mask)| mask.clone()));
    if let Some(mask) = known {
        return Ok(mask);
    }
    let mask = image::load_from_memory(bytes).with_context(|| format!("Failed to decode the mask of {name}"))?.to_luma8();
    // Nearest keeps the mask's codes; blending would invent new ones.
    let mask = if mask.dimensions() == (w, h) { mask } else { image::imageops::resize(&mask, w, h, FilterType::Nearest) };
    let mask: Rc<[u8]> = window_mask(mask.as_raw(), w as usize, h as usize)?.into();
    LAST.set(Some((bytes.to_vec(), [w, h], mask.clone())));
    Ok(mask)
}

/// Decodes a photo and its mask, with the longest edge at most `max_dim` (0 keeps the size).
pub fn decode_photo(name: &str, photo: &[u8], mask: Option<&[u8]>, max_dim: u32) -> Result<DecodedPhoto> {
    let img = image::load_from_memory(photo).with_context(|| format!("Failed to decode image {name}"))?;
    let resized = if max_dim > 0 && (img.width() > max_dim || img.height() > max_dim) {
        img.resize(max_dim, max_dim, FilterType::Triangle)
    } else {
        img
    };
    let mut rgba = resized.to_rgba8();
    let (w, h) = rgba.dimensions();
    let mask = mask.map(|bytes| decode_mask(name, bytes, w, h)).transpose()?;
    for (i, px) in rgba.pixels_mut().enumerate() {
        px.0[3] = mask.as_ref().map_or(255, |m| m[i]);
    }
    Ok(DecodedPhoto { width: w, height: h, pixels: pack_rgba8_to_i32(rgba.as_raw()), masked: mask.is_some() })
}

/// An in-memory COLMAP model that gets its photos one by one, in the order of [`Self::names`].
pub struct ColmapModel {
    records: std::vec::IntoIter<Record>,
    seeds: Vec<SeedPoint>,
    views: Vec<View>,
    observations: Observations,
    store: PhotoStore,
}

impl ColmapModel {
    /// Reads the model; the photos and masks of `input` are left alone.
    pub fn parse(input: &mut ColmapBytes<'_>) -> Result<Self> {
        let cams = if input.cameras_is_text {
            parse_cameras_txt(input.cameras)?
        } else {
            parse_cameras_bin(input.cameras)?
        };
        let mut records = if input.images_is_text {
            parse_images_txt(input.images, &cams)?
        } else {
            parse_images_bin(input.images, &cams)?
        };
        records.sort_by(|a, b| a.name.cmp(&b.name));

        let seeds = if input.points3d_is_text {
            parse_points3d_txt(input.points3d)?
        } else {
            parse_points3d_bin(input.points3d)?
        };
        ensure!(!seeds.is_empty(), "COLMAP points3D contains no valid points");
        Ok(Self {
            records: records.into_iter(),
            seeds,
            views: Vec::new(),
            observations: Observations::new(),
            store: std::mem::take(&mut input.store),
        })
    }

    /// The photos that are still to come.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.records.as_slice().iter().map(|r| r.name.as_str())
    }

    /// The next photo, or `None` when there is no file for it: then the model does without.
    pub fn add(&mut self, photo: Option<DecodedPhoto>) -> Result<()> {
        let Record { name, camera, width: full_width, seen } = self.records.next().context("The model has no more photos")?;
        let Some(DecodedPhoto { width, height, pixels, masked }) = photo else { return Ok(()) };
        let scale = width as f32 / full_width.max(1) as f32;
        self.observations.insert(name.clone(), seen.into_iter().map(|(x, y, id)| (x * scale, y * scale, id)).collect());
        self.views.push(self.store.keep(View::new(name, camera, width, height, pixels, masked)?)?);
        Ok(())
    }

    /// Views, filtered seeds and observations. `max_seeds` thins the sparse cloud the way the
    /// desktop does; 0 keeps every point.
    pub fn finish(self, max_seeds: usize) -> Result<Dataset> {
        let Self { seeds, views, observations, .. } = self;
        ensure!(
            !views.is_empty(),
            "No COLMAP images matched the uploaded image files"
        );
        let centers: Vec<[f32; 3]> = views.iter().map(|v| v.camera.position.to_array()).collect();
        let (xyz, rgb, stats) = filter_seeds(seeds, max_seeds, &centers);
        log::info!("seeds: {stats:?}");
        Ok(Dataset { views, xyz, rgb, unedited_xyz: None, observations })
    }
}

/// The dataset of a model whose photos are all at hand; see [`ColmapModel`].
pub fn parse_colmap_memory(mut input: ColmapBytes<'_>, max_seeds: usize) -> Result<Dataset> {
    let mut model = ColmapModel::parse(&mut input)?;
    let names: Vec<String> = model.names().map(str::to_owned).collect();
    for name in names {
        let photo = find(input.image_files, &name)
            .map(|photo| decode_photo(&name, &photo, find(input.mask_files, &name).as_deref(), input.max_dim))
            .transpose()?;
        model.add(photo)?;
    }
    model.finish(max_seeds)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{DynamicImage, GrayImage, ImageFormat, Luma, RgbImage};

    fn png(image: impl Into<DynamicImage>) -> Vec<u8> {
        let mut file = Cursor::new(Vec::new());
        image.into().write_to(&mut file, ImageFormat::Png).unwrap();
        file.into_inner()
    }

    /// The mask of the photo before is only used for the same mask at the same size.
    #[test]
    fn every_photo_gets_its_own_mask() {
        let photo = png(RgbImage::new(64, 32));
        let [left, right] = [0..32, 32..64].map(|kept| png(GrayImage::from_fn(64, 32, |x, _| Luma([if kept.contains(&x) { 255 } else { 0 }]))));
        let alphas = |mask: Option<&[u8]>, max_dim| {
            let decoded = decode_photo("a.png", &photo, mask, max_dim).unwrap();
            assert_eq!(decoded.masked, mask.is_some());
            let row = decoded.width as usize;
            decoded.pixels[..row].iter().map(|p| (*p as u32 >> 24) as u8).collect::<Vec<_>>()
        };
        for _ in 0..2 {
            let (a, b) = (alphas(Some(&left), 0), alphas(Some(&right), 0));
            assert_eq!((a.len(), a[0], a[63], b[0], b[63]), (64, 255, 0, 0, 255));
            assert_eq!(alphas(Some(&right), 0), b);
            let small = alphas(Some(&right), 32);
            assert_eq!((small.len(), small[0], small[31]), (32, 0, 255));
            assert_eq!(alphas(None, 0), [255; 64]);
        }
    }
}
