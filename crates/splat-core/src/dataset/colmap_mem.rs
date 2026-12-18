//! In-memory COLMAP (.bin / .txt) parser and image decoder for browser WASM & native use.

use crate::rendering::{
    camera::{Camera, focal_to_fov},
    kernels::camera_model::{CameraModel, kannala_brandt_4::KannalaBrandt4Params},
};
use anyhow::{Context, Result, bail, ensure};
use glam::{Quat, Vec2, Vec3};
use image::imageops::FilterType;
use std::collections::{BTreeMap, HashMap};
use std::io::{Cursor, Read};

#[derive(Clone)]
pub struct InMemoryView {
    pub name: String,
    pub camera: Camera,
    pub width: u32,
    pub height: u32,
    /// Packed RGBA8 pixels as `i32` (`u32::from_le_bytes([r, g, b, 255]) as i32`) of length `width * height`.
    pub packed_rgba: Vec<i32>,
}

#[derive(Clone)]
pub struct InMemoryDataset {
    pub views: Vec<InMemoryView>,
    /// Flat `[x0, y0, z0, x1, y1, z1, ...]`
    pub xyz: Vec<f32>,
    /// Flat `[r0, g0, b0, ...]` in `0.0..=1.0`
    pub rgb: Vec<f32>,
}

pub struct ColmapBytes<'a> {
    pub cameras: &'a [u8],
    pub cameras_is_text: bool,
    pub images: &'a [u8],
    pub images_is_text: bool,
    pub points3d: &'a [u8],
    pub points3d_is_text: bool,
    /// Map of image filename (or basename) -> raw encoded image bytes (JPEG/PNG/WebP).
    pub image_files: &'a HashMap<String, Vec<u8>>,
    /// Downscale longest edge to at most `max_dim` (0 keeps original size).
    pub max_dim: u32,
}

pub fn pack_rgba8_to_i32(rgba: &[u8]) -> Vec<i32> {
    rgba.chunks_exact(4)
        .map(|px| u32::from_le_bytes([px[0], px[1], px[2], px[3]]) as i32)
        .collect()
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
                // SIMPLE_RADIAL: f, cx, cy, k (treat as pinhole approximation for MVP)
                let f = r.f64()?;
                let cx = r.f64()?;
                let cy = r.f64()?;
                let _k = r.f64()?;
                (f, f, cx, cy, CameraModel::Pinhole)
            }
            3 => {
                // RADIAL: f, cx, cy, k1, k2
                let f = r.f64()?;
                let cx = r.f64()?;
                let cy = r.f64()?;
                let _k1 = r.f64()?;
                let _k2 = r.f64()?;
                (f, f, cx, cy, CameraModel::Pinhole)
            }
            4 => {
                // OPENCV: fx, fy, cx, cy, k1, k2, p1, p2
                let (fx, fy, cx, cy) = (r.f64()?, r.f64()?, r.f64()?, r.f64()?);
                r.skip(4 * 8)?;
                (fx, fy, cx, cy, CameraModel::Pinhole)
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
            "SIMPLE_PINHOLE" | "SIMPLE_RADIAL" | "RADIAL" => {
                let f = p(4)?;
                (f, f, p(5)?, p(6)?, CameraModel::Pinhole)
            }
            "PINHOLE" | "OPENCV" => (p(4)?, p(5)?, p(6)?, p(7)?, CameraModel::Pinhole),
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

fn parse_images_bin(
    data: &[u8],
    cams: &BTreeMap<i32, CameraData>,
) -> Result<Vec<(String, Camera, u32, u32)>> {
    let mut r = BinReader::new(data);
    let count = r.count(64)?;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let _id = r.i32()?;
        let q = [r.f64()?, r.f64()?, r.f64()?, r.f64()?];
        let t = Vec3::new(r.f64()? as f32, r.f64()? as f32, r.f64()? as f32);
        let cam_id = r.i32()?;
        let name = r.cstring()?;
        let n_pts2d = r.count(24)?;
        r.skip(n_pts2d as u64 * 24)?;
        let c = cams
            .get(&cam_id)
            .with_context(|| format!("Unknown camera_id {cam_id} for {name}"))?;
        let cam = make_camera(c, q, t)?;
        out.push((name, cam, c.width, c.height));
    }
    Ok(out)
}

fn parse_images_txt(
    data: &[u8],
    cams: &BTreeMap<i32, CameraData>,
) -> Result<Vec<(String, Camera, u32, u32)>> {
    let text = std::str::from_utf8(data).context("images.txt must be UTF-8")?;
    let mut out = Vec::new();
    let mut lines = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'));
    while let Some(header) = lines.next() {
        let _pts2d_line = lines.next();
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
        let cam = make_camera(c, q, t)?;
        out.push((name, cam, c.width, c.height));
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

fn parse_points3d_bin(data: &[u8], max_points: usize) -> Result<(Vec<f32>, Vec<f32>)> {
    let mut r = BinReader::new(data);
    let count = r.count(43)?;
    let stride = if max_points > 0 && count > max_points {
        count.div_ceil(max_points)
    } else {
        1
    };
    let mut xyz = Vec::with_capacity((count / stride).min(count) * 3);
    let mut rgb = Vec::with_capacity((count / stride).min(count) * 3);
    for idx in 0..count {
        let _id = r.u64()?;
        let x = r.f64()? as f32;
        let y = r.f64()? as f32;
        let z = r.f64()? as f32;
        let red = r.u8()? as f32 / 255.0;
        let green = r.u8()? as f32 / 255.0;
        let blue = r.u8()? as f32 / 255.0;
        let _err = r.f64()?;
        let track_len = r.count(8)?;
        r.skip(track_len as u64 * 8)?;
        if idx % stride == 0 && x.is_finite() && y.is_finite() && z.is_finite() {
            xyz.extend_from_slice(&[x, y, z]);
            rgb.extend_from_slice(&[red, green, blue]);
        }
    }
    Ok((xyz, rgb))
}

fn parse_points3d_txt(data: &[u8], max_points: usize) -> Result<(Vec<f32>, Vec<f32>)> {
    let text = std::str::from_utf8(data).context("points3D.txt must be UTF-8")?;
    let mut xyz = Vec::new();
    let mut rgb = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < 7 {
            continue;
        }
        let x: f32 = parts[1].parse()?;
        let y: f32 = parts[2].parse()?;
        let z: f32 = parts[3].parse()?;
        let r: f32 = parts[4].parse::<u8>()? as f32 / 255.0;
        let g: f32 = parts[5].parse::<u8>()? as f32 / 255.0;
        let b: f32 = parts[6].parse::<u8>()? as f32 / 255.0;
        if x.is_finite() && y.is_finite() && z.is_finite() {
            xyz.extend_from_slice(&[x, y, z]);
            rgb.extend_from_slice(&[r, g, b]);
        }
        if max_points > 0 && xyz.len() / 3 >= max_points {
            break;
        }
    }
    Ok((xyz, rgb))
}

pub fn parse_colmap_memory(input: ColmapBytes<'_>, max_points: usize) -> Result<InMemoryDataset> {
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
    records.sort_by(|a, b| a.0.cmp(&b.0));

    let (xyz, rgb) = if input.points3d_is_text {
        parse_points3d_txt(input.points3d, max_points)?
    } else {
        parse_points3d_bin(input.points3d, max_points)?
    };
    ensure!(!xyz.is_empty(), "COLMAP points3D contains no valid points");

    let mut views = Vec::new();
    for (name, camera, _orig_w, _orig_h) in records {
        let base = name.rsplit('/').next().unwrap_or(&name);
        let Some(bytes) = input
            .image_files
            .get(&name)
            .or_else(|| input.image_files.get(base))
        else {
            continue;
        };
        let img = image::load_from_memory(bytes)
            .with_context(|| format!("Failed to decode image {name}"))?;
        let resized = if input.max_dim > 0 && (img.width() > input.max_dim || img.height() > input.max_dim)
        {
            img.resize(input.max_dim, input.max_dim, FilterType::Triangle)
        } else {
            img
        };
        let rgba = resized.to_rgba8();
        let (w, h) = rgba.dimensions();
        let packed_rgba = pack_rgba8_to_i32(rgba.as_raw());
        views.push(InMemoryView {
            name,
            camera,
            width: w,
            height: h,
            packed_rgba,
        });
    }
    ensure!(
        !views.is_empty(),
        "No COLMAP images matched the uploaded image files"
    );
    Ok(InMemoryDataset { views, xyz, rgb })
}
