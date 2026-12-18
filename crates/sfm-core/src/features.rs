// SPDX-License-Identifier: MIT
//! Pure-Rust multi-scale SIFT-128 (DoG + sub-pixel refinement + RootSIFT) extractor
//! and mutual-NN + Lowe's ratio matcher. Zero external weights; compiles cleanly to WASM.

use image::RgbImage;
use serde::{Deserialize, Serialize};
use std::f32::consts::PI;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Keypoint {
    pub x: f32,
    pub y: f32,
    pub scale: f32,
    pub orientation: f32,
    pub response: f32,
    pub rgb: [u8; 3],
}

#[derive(Debug, Clone)]
pub struct ImageFeatures {
    pub width: u32,
    pub height: u32,
    pub keypoints: Vec<Keypoint>,
    /// Flat L2-normalized RootSIFT descriptors (`keypoints.len() * 128`).
    pub descriptors: Vec<f32>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct FeatureMatch {
    pub idx_a: usize,
    pub idx_b: usize,
    pub score: f32,
}

struct GrayImage {
    w: usize,
    h: usize,
    data: Vec<f32>,
}

impl GrayImage {
    fn from_rgb(img: &RgbImage) -> Self {
        let w = img.width() as usize;
        let h = img.height() as usize;
        let mut data = Vec::with_capacity(w * h);
        for px in img.pixels() {
            let r = px[0] as f32;
            let g = px[1] as f32;
            let b = px[2] as f32;
            data.push((0.299 * r + 0.587 * g + 0.114 * b) / 255.0);
        }
        Self { w, h, data }
    }

    fn downsample_2x(&self) -> Self {
        let nw = (self.w / 2).max(1);
        let nh = (self.h / 2).max(1);
        let mut data = Vec::with_capacity(nw * nh);
        for y in 0..nh {
            let sy = (y * 2).min(self.h - 1);
            for x in 0..nw {
                let sx = (x * 2).min(self.w - 1);
                data.push(self.data[sy * self.w + sx]);
            }
        }
        Self {
            w: nw,
            h: nh,
            data,
        }
    }
}

fn gaussian_kernel_1d(sigma: f32) -> Vec<f32> {
    let radius = (sigma * 3.0).ceil().max(1.0) as isize;
    let mut k = Vec::with_capacity((2 * radius + 1) as usize);
    let inv2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut sum = 0.0f32;
    for i in -radius..=radius {
        let v = (-(i * i) as f32 * inv2s2).exp();
        k.push(v);
        sum += v;
    }
    for v in &mut k {
        *v /= sum;
    }
    k
}

fn gaussian_blur(src: &GrayImage, sigma: f32) -> GrayImage {
    if sigma < 0.05 {
        return GrayImage {
            w: src.w,
            h: src.h,
            data: src.data.clone(),
        };
    }
    let kernel = gaussian_kernel_1d(sigma);
    let r = (kernel.len() / 2) as isize;
    let mut tmp = vec![0.0f32; src.w * src.h];

    // Horizontal pass
    for y in 0..src.h {
        let row = y * src.w;
        for x in 0..src.w {
            let mut acc = 0.0f32;
            for (ki, &kv) in kernel.iter().enumerate() {
                let sx = (x as isize + ki as isize - r).clamp(0, src.w as isize - 1) as usize;
                acc += src.data[row + sx] * kv;
            }
            tmp[row + x] = acc;
        }
    }

    // Vertical pass
    let mut out = vec![0.0f32; src.w * src.h];
    for y in 0..src.h {
        for x in 0..src.w {
            let mut acc = 0.0f32;
            for (ki, &kv) in kernel.iter().enumerate() {
                let sy = (y as isize + ki as isize - r).clamp(0, src.h as isize - 1) as usize;
                acc += tmp[sy * src.w + x] * kv;
            }
            out[y * src.w + x] = acc;
        }
    }
    GrayImage {
        w: src.w,
        h: src.h,
        data: out,
    }
}

/// Extract multi-scale SIFT-128 (RootSIFT) features from an RGB image.
pub fn extract_sift(img: &RgbImage, max_features: usize) -> ImageFeatures {
    let width = img.width();
    let height = img.height();
    let gray = GrayImage::from_rgb(img);

    const S: usize = 3; // intervals per octave
    const SIGMA0: f32 = 1.2;
    const INIT_SIGMA: f32 = 0.5;
    const CONTRAST_THRESH: f32 = 0.0035;
    const EDGE_RATIO: f32 = 12.0;
    const EDGE_LIMIT: f32 = (EDGE_RATIO + 1.0) * (EDGE_RATIO + 1.0) / EDGE_RATIO;

    let k_step = 2.0f32.powf(1.0 / S as f32);
    let mut delta_sigmas = Vec::with_capacity(S + 3);
    delta_sigmas.push((SIGMA0 * SIGMA0 - INIT_SIGMA * INIT_SIGMA).max(0.01).sqrt());
    for i in 1..(S + 3) {
        let prev = SIGMA0 * k_step.powi((i - 1) as i32);
        let curr = prev * k_step;
        delta_sigmas.push((curr * curr - prev * prev).sqrt());
    }

    let min_dim = width.min(height);
    let num_octaves = ((min_dim as f32 / 32.0).log2().floor() as usize)
        .clamp(1, 4);

    let mut octaves: Vec<Vec<GrayImage>> = Vec::with_capacity(num_octaves);
    let mut base = gaussian_blur(&gray, delta_sigmas[0]);

    for _oct in 0..num_octaves {
        let mut layers = Vec::with_capacity(S + 3);
        layers.push(base);
        for i in 1..(S + 3) {
            let next = gaussian_blur(layers.last().unwrap(), delta_sigmas[i]);
            layers.push(next);
        }
        base = layers[S].downsample_2x();
        octaves.push(layers);
    }

    let mut candidates: Vec<CandidateImpl> = Vec::new();
    for (oct_idx, layers) in octaves.iter().enumerate() {
        let w = layers[0].w;
        let h = layers[0].h;
        if w < 12 || h < 12 {
            continue;
        }
        // Build DoG layers for this octave.
        let dogs: Vec<Vec<f32>> = (0..(S + 2))
            .map(|i| {
                layers[i + 1]
                    .data
                    .iter()
                    .zip(layers[i].data.iter())
                    .map(|(a, b)| a - b)
                    .collect()
            })
            .collect();

        for s in 1..=S {
            let prev = &dogs[s - 1];
            let curr = &dogs[s];
            let next = &dogs[s + 1];

            for y in 4..(h - 4) {
                for x in 4..(w - 4) {
                    let idx = y * w + x;
                    let val = curr[idx];
                    if val.abs() < CONTRAST_THRESH * 0.6 {
                        continue;
                    }
                    let is_max = val > 0.0;
                    let mut is_ext = true;
                    'check: for dy in -1isize..=1 {
                        let row = (y as isize + dy) as usize * w;
                        for dx in -1isize..=1 {
                            let nidx = row + (x as isize + dx) as usize;
                            let p_v = prev[nidx];
                            let n_v = next[nidx];
                            if is_max {
                                if val < p_v || val < n_v {
                                    is_ext = false;
                                    break 'check;
                                }
                                if !(dx == 0 && dy == 0) && val <= curr[nidx] {
                                    is_ext = false;
                                    break 'check;
                                }
                            } else {
                                if val > p_v || val > n_v {
                                    is_ext = false;
                                    break 'check;
                                }
                                if !(dx == 0 && dy == 0) && val >= curr[nidx] {
                                    is_ext = false;
                                    break 'check;
                                }
                            }
                        }
                    }
                    if !is_ext {
                        continue;
                    }

                    // 2D edge response check (Hessian in spatial domain)
                    let dxx = curr[idx + 1] + curr[idx - 1] - 2.0 * val;
                    let dyy = curr[idx + w] + curr[idx - w] - 2.0 * val;
                    let dxy = 0.25
                        * (curr[idx + w + 1] - curr[idx + w - 1] - curr[idx - w + 1]
                            + curr[idx - w - 1]);
                    let tr = dxx + dyy;
                    let det = dxx * dyy - dxy * dxy;
                    if det <= 1e-10 || (tr * tr) / det >= EDGE_LIMIT {
                        continue;
                    }

                    // Sub-pixel 2D quadratic refinement
                    let dx_g = 0.5 * (curr[idx + 1] - curr[idx - 1]);
                    let dy_g = 0.5 * (curr[idx + w] - curr[idx - w]);
                    let ox = -(dyy * dx_g - dxy * dy_g) / det;
                    let oy = -(-dxy * dx_g + dxx * dy_g) / det;
                    let (rx, ry) = if ox.abs() < 0.75 && oy.abs() < 0.75 {
                        (x as f32 + ox, y as f32 + oy)
                    } else {
                        (x as f32, y as f32)
                    };
                    let interp_val = val + 0.5 * (dx_g * (rx - x as f32) + dy_g * (ry - y as f32));
                    if interp_val.abs() < CONTRAST_THRESH {
                        continue;
                    }

                    let sigma_oct = SIGMA0 * k_step.powi(s as i32);
                    candidates.push(CandidateImpl {
                        octave: oct_idx,
                        scale_idx: s,
                        x: rx,
                        y: ry,
                        sigma_oct,
                        response: interp_val.abs(),
                    });
                }
            }
        }
    }

    // Spatial-grid balanced top-K selection so features cover the full image evenly.
    candidates.sort_by(|a, b| b.response.total_cmp(&a.response));
    let selected = select_spatially_balanced(candidates, width, height, max_features);

    // Precompute gradients per octave & scale layer only when needed.
    let mut grad_mag: Vec<Vec<Option<(Vec<f32>, Vec<f32>)>>> = octaves
        .iter()
        .map(|layers| vec![None; layers.len()])
        .collect();

    let mut keypoints = Vec::with_capacity(selected.len());
    let mut descriptors = Vec::with_capacity(selected.len() * 128);

    for cand in selected {
        let layer = &octaves[cand.octave][cand.scale_idx];
        let w = layer.w;
        let h = layer.h;
        let (mags, angs) = grad_mag[cand.octave][cand.scale_idx].get_or_insert_with(|| {
            let mut m = vec![0.0f32; w * h];
            let mut a = vec![0.0f32; w * h];
            for y in 1..(h - 1) {
                for x in 1..(w - 1) {
                    let i = y * w + x;
                    let gx = layer.data[i + 1] - layer.data[i - 1];
                    let gy = layer.data[i + w] - layer.data[i - w];
                    m[i] = (gx * gx + gy * gy).sqrt();
                    a[i] = gy.atan2(gx);
                }
            }
            (m, a)
        });

        // 1. Dominant orientation (36 bins)
        let ori_sigma = 1.5 * cand.sigma_oct;
        let ori_rad = (3.0 * ori_sigma).ceil() as isize;
        let mut hist = [0.0f32; 36];
        let inv2s2 = 1.0 / (2.0 * ori_sigma * ori_sigma);
        let cx = cand.x.round() as isize;
        let cy = cand.y.round() as isize;

        for dy in -ori_rad..=ori_rad {
            let py = cy + dy;
            if py < 1 || py >= h as isize - 1 {
                continue;
            }
            for dx in -ori_rad..=ori_rad {
                let px = cx + dx;
                if px < 1 || px >= w as isize - 1 {
                    continue;
                }
                let r2 = (dx * dx + dy * dy) as f32;
                let weight = (-r2 * inv2s2).exp();
                let idx = py as usize * w + px as usize;
                let mut angle = angs[idx];
                if angle < 0.0 {
                    angle += 2.0 * PI;
                }
                let bin = ((angle / (2.0 * PI)) * 36.0).floor() as usize % 36;
                hist[bin] += weight * mags[idx];
            }
        }
        // Smooth histogram once
        let mut smooth = [0.0f32; 36];
        for i in 0..36 {
            smooth[i] = 0.25 * hist[(i + 35) % 36] + 0.5 * hist[i] + 0.25 * hist[(i + 1) % 36];
        }
        let mut best_bin = 0usize;
        let mut best_val = -1.0f32;
        for (i, &v) in smooth.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_bin = i;
            }
        }
        // Parabolic peak interpolation for orientation
        let l = smooth[(best_bin + 35) % 36];
        let c = smooth[best_bin];
        let r = smooth[(best_bin + 1) % 36];
        let offset = 0.5 * (l - r) / (l - 2.0 * c + r).abs().max(1e-6)
            * if l - 2.0 * c + r < 0.0 { 1.0 } else { 0.0 };
        let orientation = ((best_bin as f32 + 0.5 + offset.clamp(-0.5, 0.5)) / 36.0) * 2.0 * PI;

        // 2. Compute 4x4x8 SIFT descriptor
        let cos_t = orientation.cos();
        let sin_t = orientation.sin();
        let bin_width = 3.0 * cand.sigma_oct;
        let half_rad = ((bin_width * 2.0 * std::f32::consts::SQRT_2).ceil() as isize).clamp(4, 24);
        let exp_scale = -1.0 / (2.0 * 2.0 * 2.0); // sigma = 2 bins (half of 4x4)
        let mut desc = [0.0f32; 128];

        for dy in -half_rad..=half_rad {
            let py = cy + dy;
            if py < 1 || py >= h as isize - 1 {
                continue;
            }
            for dx in -half_rad..=half_rad {
                let px = cx + dx;
                if px < 1 || px >= w as isize - 1 {
                    continue;
                }
                let rx = (cos_t * dx as f32 + sin_t * dy as f32) / bin_width;
                let ry = (-sin_t * dx as f32 + cos_t * dy as f32) / bin_width;
                let bx = rx + 1.5;
                let by = ry + 1.5;
                if bx <= -1.0 || bx >= 4.0 || by <= -1.0 || by >= 4.0 {
                    continue;
                }
                let idx = py as usize * w + px as usize;
                let w_gauss = ((rx * rx + ry * ry) * exp_scale).exp();
                let mag = mags[idx] * w_gauss;
                let mut rel_ang = angs[idx] - orientation;
                while rel_ang < 0.0 {
                    rel_ang += 2.0 * PI;
                }
                while rel_ang >= 2.0 * PI {
                    rel_ang -= 2.0 * PI;
                }
                let bo = (rel_ang / (2.0 * PI)) * 8.0;

                let ix = bx.floor() as isize;
                let iy = by.floor() as isize;
                let io = bo.floor() as isize;
                let fx = bx - ix as f32;
                let fy = by - iy as f32;
                let fo = bo - io as f32;

                for dyi in 0..=1isize {
                    let ybin = iy + dyi;
                    if !(0..4).contains(&ybin) {
                        continue;
                    }
                    let wy = if dyi == 0 { 1.0 - fy } else { fy };
                    for dxi in 0..=1isize {
                        let xbin = ix + dxi;
                        if !(0..4).contains(&xbin) {
                            continue;
                        }
                        let wx = if dxi == 0 { 1.0 - fx } else { fx };
                        let base_bin = (ybin as usize * 4 + xbin as usize) * 8;
                        let o0 = (io.rem_euclid(8)) as usize;
                        let o1 = (o0 + 1) % 8;
                        let m = mag * wx * wy;
                        desc[base_bin + o0] += m * (1.0 - fo);
                        desc[base_bin + o1] += m * fo;
                    }
                }
            }
        }

        // Standard SIFT L2 normalize -> clip 0.2 -> RootSIFT (L1 -> sqrt -> L2)
        let norm2: f32 = desc.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm2 < 1e-6 {
            continue;
        }
        for v in &mut desc {
            *v = (*v / norm2).min(0.2);
        }
        let l1: f32 = desc.iter().map(|v| v.abs()).sum::<f32>().max(1e-6);
        let mut root_norm2 = 0.0f32;
        for v in &mut desc {
            *v = (*v / l1).max(0.0).sqrt();
            root_norm2 += *v * *v;
        }
        let inv_rn = 1.0 / root_norm2.sqrt().max(1e-6);
        for v in &mut desc {
            *v *= inv_rn;
        }

        let oct_scale = (1u32 << cand.octave) as f32;
        let full_x = (cand.x * oct_scale).clamp(0.0, (width - 1) as f32);
        let full_y = (cand.y * oct_scale).clamp(0.0, (height - 1) as f32);
        let px_rgb = img.get_pixel(full_x.round() as u32, full_y.round() as u32);

        keypoints.push(Keypoint {
            x: full_x,
            y: full_y,
            scale: cand.sigma_oct * oct_scale,
            orientation,
            response: cand.response,
            rgb: [px_rgb[0], px_rgb[1], px_rgb[2]],
        });
        descriptors.extend_from_slice(&desc);
    }

    ImageFeatures {
        width,
        height,
        keypoints,
        descriptors,
    }
}

fn select_spatially_balanced<T>(
    sorted: Vec<T>,
    width: u32,
    height: u32,
    max_features: usize,
) -> Vec<T>
where
    T: HasPos,
{
    if sorted.len() <= max_features {
        return sorted;
    }
    const GRID: usize = 8;
    let per_cell = (max_features / (GRID * GRID)).max(4);
    let mut cell_counts = [0usize; GRID * GRID];
    let mut chosen = Vec::with_capacity(max_features);
    let mut overflow = Vec::new();

    for item in sorted {
        let (x, y) = item.full_xy();
        let gx = ((x / width.max(1) as f32) * GRID as f32)
            .floor()
            .clamp(0.0, (GRID - 1) as f32) as usize;
        let gy = ((y / height.max(1) as f32) * GRID as f32)
            .floor()
            .clamp(0.0, (GRID - 1) as f32) as usize;
        let cell = gy * GRID + gx;
        if cell_counts[cell] < per_cell {
            cell_counts[cell] += 1;
            chosen.push(item);
            if chosen.len() >= max_features {
                return chosen;
            }
        } else {
            overflow.push(item);
        }
    }
    for item in overflow {
        if chosen.len() >= max_features {
            break;
        }
        chosen.push(item);
    }
    chosen
}

trait HasPos {
    fn full_xy(&self) -> (f32, f32);
}

// Implement HasPos on our local candidate via a module-level wrapper isn't needed if RawCandidate is module-scoped.
// Wait: RawCandidate was inside extract_sift! Let's make RawCandidate module-private below.
struct CandidateImpl {
    octave: usize,
    scale_idx: usize,
    x: f32,
    y: f32,
    sigma_oct: f32,
    response: f32,
}

impl HasPos for CandidateImpl {
    fn full_xy(&self) -> (f32, f32) {
        let s = (1u32 << self.octave) as f32;
        (self.x * s, self.y * s)
    }
}

#[inline]
fn dot128(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0;
    while i < 128 {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    (s0 + s1) + (s2 + s3)
}

/// Mutual nearest-neighbor matcher with Lowe's ratio test on L2-normalized 128-D descriptors.
pub fn match_descriptors(
    desc_a: &[f32],
    desc_b: &[f32],
    ratio_thresh: f32,
) -> Vec<FeatureMatch> {
    let na = desc_a.len() / 128;
    let nb = desc_b.len() / 128;
    if na < 4 || nb < 4 {
        return Vec::new();
    }

    // Forward pass: A -> B with ratio test
    let mut best_b_for_a: Vec<Option<(usize, f32)>> = vec![None; na];
    for ia in 0..na {
        let da = &desc_a[ia * 128..(ia + 1) * 128];
        let mut top1_dot = -2.0f32;
        let mut top2_dot = -2.0f32;
        let mut top1_idx = 0usize;
        for ib in 0..nb {
            let db = &desc_b[ib * 128..(ib + 1) * 128];
            let dot = dot128(da, db);
            if dot > top1_dot {
                top2_dot = top1_dot;
                top1_dot = dot;
                top1_idx = ib;
            } else if dot > top2_dot {
                top2_dot = dot;
            }
        }
        let d1 = (2.0 - 2.0 * top1_dot).max(0.0).sqrt();
        let d2 = (2.0 - 2.0 * top2_dot).max(1e-6).sqrt();
        if d1 < ratio_thresh * d2 {
            best_b_for_a[ia] = Some((top1_idx, top1_dot));
        }
    }

    // Reverse mutual check only for matched B indices
    let mut best_a_for_b: Vec<Option<(usize, f32)>> = vec![None; nb];
    for (ia, cand) in best_b_for_a.iter().enumerate() {
        let Some((ib, _)) = *cand else { continue };
        if best_a_for_b[ib].is_none() {
            let db = &desc_b[ib * 128..(ib + 1) * 128];
            let mut best_dot = -2.0f32;
            let mut best_ia = 0usize;
            for ja in 0..na {
                let da = &desc_a[ja * 128..(ja + 1) * 128];
                let dot = dot128(da, db);
                if dot > best_dot {
                    best_dot = dot;
                    best_ia = ja;
                }
            }
            best_a_for_b[ib] = Some((best_ia, best_dot));
        }
        let _ = ia;
    }

    let mut matches = Vec::new();
    for (ia, cand) in best_b_for_a.iter().enumerate() {
        let Some((ib, score)) = *cand else { continue };
        if let Some((rev_ia, _)) = best_a_for_b[ib]
            && rev_ia == ia
        {
            matches.push(FeatureMatch {
                idx_a: ia,
                idx_b: ib,
                score,
            });
        }
    }
    matches
}
