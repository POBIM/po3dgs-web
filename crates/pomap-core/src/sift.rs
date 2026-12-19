// SPDX-License-Identifier: MIT
//! Multi-scale SIFT-128 (DoG, sub-pixel refinement, RootSIFT) and a mutual nearest-neighbour
//! matcher with Lowe's ratio test: the stand-in for LoMa in browsers that cannot run it.

/// Values of one SIFT descriptor.
pub const DESCRIPTOR: usize = 128;
use anyhow::{Result, ensure};
use std::f32::consts::PI;

/// Features of one image in the form [`crate::ImageInput`] takes, strongest first per region.
#[derive(Clone, Debug, Default)]
pub struct SiftFeatures {
    /// `x0, y0, x1, y1, ...`; the centre of the top-left pixel is (0.5, 0.5).
    pub keypoints: Vec<f32>,
    pub scores: Vec<f32>,
    /// [`DESCRIPTOR`] values per feature, unit length.
    pub descriptors: Vec<f32>,
    pub rgb: Vec<u8>,
}

struct GrayImage {
    w: usize,
    h: usize,
    data: Vec<f32>,
}

impl GrayImage {
    fn from_rgba(rgba: &[u8], w: usize, h: usize) -> Self {
        let luma = |px: &[u8]| (0.299 * px[0] as f32 + 0.587 * px[1] as f32 + 0.114 * px[2] as f32) / 255.0;
        Self { w, h, data: rgba.chunks_exact(4).map(luma).collect() }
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

/// Features of an RGBA image, at most `max_features`, spread over the image.
pub fn extract(rgba: &[u8], width: u32, height: u32, max_features: usize) -> Result<SiftFeatures> {
    ensure!(width > 0 && height > 0, "empty image");
    ensure!(rgba.len() == width as usize * height as usize * 4, "image has {} bytes, not {width}x{height}x4", rgba.len());
    let gray = GrayImage::from_rgba(rgba, width as usize, height as usize);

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

    let mut candidates: Vec<Candidate> = Vec::new();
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
                    candidates.push(Candidate {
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

    let mut found = SiftFeatures::default();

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
        let pixel = (full_y.round() as usize * width as usize + full_x.round() as usize) * 4;
        found.keypoints.extend([full_x + 0.5, full_y + 0.5]);
        found.scores.push(cand.response);
        found.descriptors.extend_from_slice(&desc);
        found.rgb.extend_from_slice(&rgba[pixel..pixel + 3]);
    }
    Ok(found)
}

fn select_spatially_balanced(sorted: Vec<Candidate>, width: u32, height: u32, max_features: usize) -> Vec<Candidate> {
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

struct Candidate {
    octave: usize,
    scale_idx: usize,
    x: f32,
    y: f32,
    sigma_oct: f32,
    response: f32,
}

impl Candidate {
    fn full_xy(&self) -> (f32, f32) {
        let s = (1u32 << self.octave) as f32;
        (self.x * s, self.y * s)
    }
}

/// Summed in lanes, so that the compiler can use vector instructions.
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0f32; 16];
    for (a, b) in a.chunks_exact(16).zip(b.chunks_exact(16)) {
        for i in 0..16 {
            lanes[i] += a[i] * b[i];
        }
    }
    lanes.iter().sum()
}

/// Feature indices `[a, b]` of the descriptors that are each other's nearest neighbour and where
/// the second nearest is further away by `1 / ratio`.
pub fn match_descriptors(a: &[f32], b: &[f32], ratio: f32) -> Vec<[u32; 2]> {
    let (na, nb) = (a.len() / DESCRIPTOR, b.len() / DESCRIPTOR);
    if na < 4 || nb < 4 {
        return Vec::new();
    }
    let distance = |dot: f32| (2. - 2. * dot).max(0.).sqrt();
    let mut nearest_a = vec![(f32::NEG_INFINITY, 0u32); nb];
    let mut matches = Vec::new();
    for (ia, da) in a.chunks_exact(DESCRIPTOR).enumerate() {
        let (mut first, mut second, mut ib) = (f32::NEG_INFINITY, f32::NEG_INFINITY, 0);
        for (j, (db, nearest)) in b.chunks_exact(DESCRIPTOR).zip(&mut nearest_a).enumerate() {
            let score = dot(da, db);
            if score > nearest.0 {
                *nearest = (score, ia as u32);
            }
            if score > first {
                (second, first, ib) = (first, score, j as u32);
            } else if score > second {
                second = score;
            }
        }
        if distance(first) < ratio * distance(second) {
            matches.push([ia as u32, ib]);
        }
    }
    matches.retain(|&[ia, ib]| nearest_a[ib as usize].1 == ia);
    matches
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Blobs of random size, place and brightness, moved by `(dx, dy)`.
    fn picture(w: usize, h: usize, dx: f32, dy: f32) -> Vec<u8> {
        let mut seed = 7u32;
        let mut random = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32
        };
        let mut gray = vec![0.5f32; w * h];
        for _ in 0..300 {
            let (x, y) = (random() * w as f32 + dx, random() * h as f32 + dy);
            let (size, light) = (1.5 + 4. * random(), random() - 0.5);
            for py in 0..h {
                for px in 0..w {
                    let (ex, ey) = (px as f32 - x, (py as f32 - y) * (0.6 + size / 8.));
                    gray[py * w + px] += light * (-(ex * ex + ey * ey) / (2. * size * size)).exp();
                }
            }
        }
        gray.iter().flat_map(|v| { let v = (v.clamp(0., 1.) * 255.) as u8; [v, v / 2, 255 - v, 255] }).collect()
    }

    #[test]
    fn a_moved_picture_matches_with_the_same_move() {
        let (w, h) = (240, 180);
        let a = extract(&picture(w, h, 0., 0.), w as u32, h as u32, 400).unwrap();
        let b = extract(&picture(w, h, 6., -4.), w as u32, h as u32, 400).unwrap();
        assert_eq!(a.keypoints.len(), a.scores.len() * 2);
        assert_eq!(a.descriptors.len(), a.scores.len() * DESCRIPTOR);
        assert_eq!(a.rgb.len(), a.scores.len() * 3);
        let matches = match_descriptors(&a.descriptors, &b.descriptors, 0.8);
        assert!(matches.len() > 60, "{} matches", matches.len());
        let good = matches.iter().filter(|[i, j]| {
            let (i, j) = (*i as usize * 2, *j as usize * 2);
            let (dx, dy) = (b.keypoints[j] - a.keypoints[i], b.keypoints[j + 1] - a.keypoints[i + 1]);
            (dx - 6.).abs() < 1. && (dy + 4.).abs() < 1.
        });
        let good = good.count();
        assert!(good * 10 >= matches.len() * 9, "{good} of {}", matches.len());
    }

    #[test]
    fn a_blob_is_found_at_its_centre_and_colour() {
        let (w, h) = (96usize, 96usize);
        let mut rgba = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                // Centre of pixel (40, 30), which is (40.5, 30.5).
                let d = ((x as f32 - 40.).powi(2) + (y as f32 - 30.).powi(2)) / 18.;
                let v = (200. * (-d).exp()) as u8;
                rgba[(y * w + x) * 4..][..4].copy_from_slice(&[v, v / 2, 10, 255]);
            }
        }
        let found = extract(&rgba, w as u32, h as u32, 50).unwrap();
        let near = (0..found.scores.len()).find(|&i| {
            (found.keypoints[i * 2] - 40.5).abs() < 0.6 && (found.keypoints[i * 2 + 1] - 30.5).abs() < 0.6
        });
        let i = near.expect("no feature on the blob");
        assert_eq!(&found.rgb[i * 3..i * 3 + 3], &[200, 100, 10]);
    }

    #[test]
    fn each_feature_is_matched_once() {
        let unit = |i: usize| (0..DESCRIPTOR).map(move |d| if d == i { 1. } else { 0. });
        let a: Vec<f32> = (0..6).flat_map(unit).collect();
        let b: Vec<f32> = [3, 3, 1, 0, 9, 10].into_iter().flat_map(unit).collect();
        // Feature 3 has two equal partners, so the ratio test drops it; 2, 4 and 5 have none.
        assert_eq!(match_descriptors(&a, &b, 0.8), [[0, 3], [1, 2]]);
    }

    #[test]
    fn wrong_sizes_are_errors() {
        assert!(extract(&[0; 12], 2, 2, 10).is_err());
        assert!(extract(&[], 0, 0, 10).is_err());
    }
}
