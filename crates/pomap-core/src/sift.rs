// SPDX-License-Identifier: MIT
//! Multi-scale SIFT-128 (DoG, sub-pixel refinement, RootSIFT) and a mutual nearest-neighbour
//! matcher with Lowe's ratio test: the stand-in for LoMa in browsers that cannot run it.
//!
//! Written for one thread with vectors of 128 bits, which is what a browser offers: pictures are
//! blurred row by row, only what a later step reads is kept, and gradients are worked out around
//! the features only.

/// Values of one SIFT descriptor.
pub const DESCRIPTOR: usize = 128;
use anyhow::{Result, ensure};
use std::f32::consts::{SQRT_2, TAU};
use wide::{f32x4, f32x8, i16x8, i32x4};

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

/// Scales of an octave at which features are looked for.
const SCALES: usize = 3;
/// Blur of the first picture of an octave, in its own pixels.
const SIGMA: f32 = 1.2;
/// Blur that a photo is taken to have from the camera.
const CAMERA_SIGMA: f32 = 0.5;
const MAX_OCTAVES: usize = 4;
/// Octaves with a shorter side than this have no features.
const MIN_SIDE: usize = 12;
const CONTRAST: f32 = 0.0035;
const EDGE_RATIO: f32 = 12.0;
const EDGE_LIMIT: f32 = (EDGE_RATIO + 1.0) * (EDGE_RATIO + 1.0) / EDGE_RATIO;

#[inline(always)]
fn load(from: &[f32], at: usize) -> f32x8 {
    f32x8::from_array(from[at..at + 8].try_into().unwrap())
}

#[inline(always)]
fn store(v: f32x8, to: &mut [f32], at: usize) {
    to[at..at + 8].copy_from_slice(v.as_array());
}

fn row_of(picture: &[f32], w: usize, y: usize) -> &[f32] {
    &picture[y * w..(y + 1) * w]
}

fn luma(rgba: &[u8]) -> Vec<f32> {
    rgba.chunks_exact(4).map(|px| (0.299 * px[0] as f32 + 0.587 * px[1] as f32 + 0.114 * px[2] as f32) / 255.0).collect()
}

/// The middle of a Gaussian and one side of it.
fn half_kernel(sigma: f32) -> Vec<f32> {
    let radius = (sigma * 3.0).ceil().max(1.0) as usize;
    let falloff = 1.0 / (2.0 * sigma * sigma);
    let mut kernel: Vec<f32> = (0..=radius).map(|i| (-((i * i) as f32) * falloff).exp()).collect();
    let sum = kernel[0] + 2.0 * kernel[1..].iter().sum::<f32>();
    kernel.iter_mut().for_each(|v| *v /= sum);
    kernel
}

/// Blurs `src` into `blurred` and writes to `change` by how much it changed; either can be left out.
/// Beyond its edges the picture goes on as it ends.
fn blur(src: &[f32], w: usize, kernel: &[f32], mut blurred: Option<&mut [f32]>, mut change: Option<&mut [f32]>) {
    let r = kernel.len() - 1;
    // One row that is blurred along the columns, which the next step reads right away.
    let mut line = vec![0f32; w + 2 * r];
    for (y, row) in src.chunks_exact(w).enumerate() {
        blur_down(src, w, y, kernel, &mut line[r..r + w]);
        let (first, last) = (line[r], line[r + w - 1]);
        line[..r].fill(first);
        line[r + w..].fill(last);
        let span = y * w..(y + 1) * w;
        if let Some(blurred) = &mut blurred {
            blur_across(&line, kernel, &mut blurred[span.clone()]);
        }
        let Some(change) = &mut change else { continue };
        let change = &mut change[span.clone()];
        if let Some(blurred) = &blurred {
            change.iter_mut().zip(blurred[span].iter().zip(row)).for_each(|(c, (new, old))| *c = new - old);
        } else {
            blur_across(&line, kernel, change);
            change.iter_mut().zip(row).for_each(|(c, old)| *c -= old);
        }
    }
}

/// Row `y` of `src` blurred along the columns.
fn blur_down(src: &[f32], w: usize, y: usize, kernel: &[f32], out: &mut [f32]) {
    let last = src.len() / w - 1;
    // Where the rows on both sides start.
    let sides = |i: usize| (y.saturating_sub(i) * w, (y + i).min(last) * w);
    let centre = row_of(src, w, y);
    let whole = w / 8 * 8;
    for x in (0..whole).step_by(8) {
        let mut sum = load(centre, x) * f32x8::splat(kernel[0]);
        for (i, &k) in kernel.iter().enumerate().skip(1) {
            let (up, down) = sides(i);
            sum += (load(src, up + x) + load(src, down + x)) * f32x8::splat(k);
        }
        store(sum, out, x);
    }
    for x in whole..w {
        out[x] = centre[x] * kernel[0];
        for (i, &k) in kernel.iter().enumerate().skip(1) {
            let (up, down) = sides(i);
            out[x] += (src[up + x] + src[down + x]) * k;
        }
    }
}

/// `line` blurred along itself. It reaches the kernel's radius further than `out` on both sides.
fn blur_across(line: &[f32], kernel: &[f32], out: &mut [f32]) {
    let r = kernel.len() - 1;
    let whole = out.len() / 8 * 8;
    for x in (0..whole).step_by(8) {
        let mut sum = load(line, x + r) * f32x8::splat(kernel[0]);
        for (i, &k) in kernel.iter().enumerate().skip(1) {
            sum += (load(line, x + r - i) + load(line, x + r + i)) * f32x8::splat(k);
        }
        store(sum, out, x);
    }
    for x in whole..out.len() {
        out[x] = line[x + r] * kernel[0];
        for (i, &k) in kernel.iter().enumerate().skip(1) {
            out[x] += (line[x + r - i] + line[x + r + i]) * k;
        }
    }
}

/// Every other pixel of every other row.
fn half_size(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let (half_w, half_h) = ((w / 2).max(1), (h / 2).max(1));
    let mut half = Vec::with_capacity(half_w * half_h);
    for y in 0..half_h {
        half.extend(row_of(src, w, y * 2).iter().step_by(2).take(half_w));
    }
    half
}

#[derive(Clone, Copy)]
struct Candidate {
    octave: usize,
    /// Below [`SCALES`].
    scale: usize,
    /// In pixels of the octave.
    x: f32,
    y: f32,
    response: f32,
}

impl Candidate {
    fn full_xy(&self) -> (f32, f32) {
        let s = (1u32 << self.octave) as f32;
        (self.x * s, self.y * s)
    }
}

/// The pixels of `curr`, the difference between two blurs, that stand out from all around them.
/// `prev` and `next` are its neighbours in scale.
fn find_extrema(prev: &[f32], curr: &[f32], next: &[f32], w: usize, mut found: impl FnMut(usize)) {
    let (least, most) = (f32x8::splat(CONTRAST * 0.6), f32x8::splat(CONTRAST * -0.6));
    for y in 4..curr.len() / w - 4 {
        let (above, row, below) = (row_of(curr, w, y - 1), row_of(curr, w, y), row_of(curr, w, y + 1));
        let (before, after) = (row_of(prev, w, y), row_of(next, w, y));
        for x in (4..w - 4).step_by(8) {
            // The last block of a row is moved back, but not over the edge of a narrow picture. What
            // was looked at already, or lies too far right, is masked out.
            let at = if x + 12 <= w { x } else { (w - 12).max(1) };
            let v = load(row, at);
            let (high, low) = (v.simd_ge(least), v.simd_le(most));
            if (high | low).none() {
                continue;
            }
            // These six of the 26 around them rule out nearly all that are left.
            let (left, right, up, down) = (load(row, at - 1), load(row, at + 1), load(above, at), load(below, at));
            let (p, n) = (load(before, at), load(after, at));
            let top = high & v.simd_gt(left) & v.simd_gt(right) & v.simd_gt(up) & v.simd_gt(down) & v.simd_ge(p) & v.simd_ge(n);
            let bottom = low & v.simd_lt(left) & v.simd_lt(right) & v.simd_lt(up) & v.simd_lt(down) & v.simd_le(p) & v.simd_le(n);
            let mut bits = ((top | bottom).to_bitmask() >> (x - at)) << (x - at);
            if at + 12 > w {
                bits &= 0xff >> (at + 12 - w);
            }
            while bits != 0 {
                let i = y * w + at + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if is_extremum(prev, curr, next, w, i) {
                    found(i);
                }
            }
        }
    }
}

fn is_extremum(prev: &[f32], curr: &[f32], next: &[f32], w: usize, i: usize) -> bool {
    let sign = if curr[i] > 0.0 { 1.0 } else { -1.0 };
    let size = curr[i] * sign;
    (0..9).all(|k| {
        let j = i + k / 3 * w + k % 3 - w - 1;
        size >= prev[j] * sign && size >= next[j] * sign && (j == i || size > curr[j] * sign)
    })
}

/// Place between the pixels and strength of the extremum at `i`, unless it is an edge or too weak.
fn refine(curr: &[f32], w: usize, i: usize) -> Option<(f32, f32, f32)> {
    let v = curr[i];
    let dxx = curr[i + 1] + curr[i - 1] - 2.0 * v;
    let dyy = curr[i + w] + curr[i - w] - 2.0 * v;
    let dxy = 0.25 * (curr[i + w + 1] - curr[i + w - 1] - curr[i - w + 1] + curr[i - w - 1]);
    let (trace, det) = (dxx + dyy, dxx * dyy - dxy * dxy);
    if det <= 1e-10 || trace * trace / det >= EDGE_LIMIT {
        return None;
    }
    let (gx, gy) = (0.5 * (curr[i + 1] - curr[i - 1]), 0.5 * (curr[i + w] - curr[i - w]));
    let (ox, oy) = (-(dyy * gx - dxy * gy) / det, -(dxx * gy - dxy * gx) / det);
    let (px, py) = ((i % w) as f32, (i / w) as f32);
    let (x, y) = if ox.abs() < 0.75 && oy.abs() < 0.75 { (px + ox, py + oy) } else { (px, py) };
    let response = (v + 0.5 * (gx * (x - px) + gy * (y - py))).abs();
    (response >= CONTRAST).then_some((x, y, response))
}

struct Octave {
    w: usize,
    h: usize,
    /// The blurred pictures that features can lie in.
    layers: Vec<Vec<f32>>,
}

/// Blur of layer `scale` of an octave.
fn sigma_of(scale: usize) -> f32 {
    SIGMA * 2f32.powf((scale + 1) as f32 / SCALES as f32)
}

/// Blurs the photo step by step and finds the places that stand out in the differences.
fn scale_space(rgba: &[u8], width: usize, height: usize) -> (Vec<Octave>, Vec<Candidate>) {
    let between = |from: f32, to: f32| half_kernel((to * to - from * from).sqrt());
    let sigmas: Vec<f32> = std::iter::once(SIGMA).chain((0..SCALES + 2).map(sigma_of)).collect();
    let kernels: Vec<Vec<f32>> = sigmas.windows(2).map(|s| between(s[0], s[1])).collect();
    let count = ((width.min(height) as f32 / 32.0).log2().floor() as usize).clamp(1, MAX_OCTAVES);

    let mut base = vec![0f32; width * height];
    blur(&luma(rgba), width, &between(CAMERA_SIGMA, SIGMA), Some(&mut base), None);
    let (mut octaves, mut found) = (Vec::with_capacity(count), Vec::new());
    let (mut w, mut h) = (width, height);
    for octave in 0..count {
        // An extremum is looked for in three differences at a time.
        let mut changes: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0f32; w * h]);
        let mut layers: Vec<Vec<f32>> = Vec::with_capacity(SCALES);
        for (i, kernel) in kernels.iter().enumerate() {
            let change = Some(&mut changes[i % 3][..]);
            if i < SCALES {
                let mut layer = vec![0f32; w * h];
                blur(layers.last().unwrap_or(&base), w, kernel, Some(&mut layer), change);
                layers.push(layer);
            } else if i == SCALES {
                // The base has served its purpose, and nobody asks for this one after the next blur.
                blur(&layers[SCALES - 1], w, kernel, Some(&mut base), change);
            } else {
                blur(&base, w, kernel, None, change);
            }
            if i >= 2 && w.min(h) >= MIN_SIDE {
                let [prev, curr, next] = [i + 1, i + 2, i].map(|k| &changes[k % 3][..]);
                find_extrema(prev, curr, next, w, |at| {
                    if let Some((x, y, response)) = refine(curr, w, at) {
                        found.push(Candidate { octave, scale: i - 2, x, y, response });
                    }
                });
            }
        }
        if octave + 1 < count {
            base = half_size(&layers[SCALES - 1], w, h);
        }
        octaves.push(Octave { w, h, layers });
        (w, h) = ((w / 2).max(1), (h / 2).max(1));
    }
    (octaves, found)
}

/// Features of an RGBA image, at most `max_features`, spread over the image.
pub fn extract(rgba: &[u8], width: u32, height: u32, max_features: usize) -> Result<SiftFeatures> {
    ensure!(width > 0 && height > 0, "empty image");
    let (w, h) = (width as usize, height as usize);
    ensure!(rgba.len() == w * h * 4, "image has {} bytes, not {width}x{height}x4", rgba.len());

    let (octaves, mut candidates) = scale_space(rgba, w, h);
    // Spatial-grid balanced top-K selection so features cover the full image evenly.
    candidates.sort_by(|a, b| b.response.total_cmp(&a.response));
    let selected = select_spatially_balanced(candidates, width, height, max_features);

    let views: Vec<View> = (0..SCALES).map(|scale| View::new(sigma_of(scale))).collect();
    let mut patch = Patch::new();
    let mut found = SiftFeatures::default();
    for feature in selected {
        let (octave, view) = (&octaves[feature.octave], &views[feature.scale]);
        patch.look(&octave.layers[feature.scale], octave.w, octave.h, feature.x.round() as usize, feature.y.round() as usize, view.far);
        let Some(descriptor) = patch.describe(view, patch.direction(view)) else { continue };

        let (x, y) = feature.full_xy();
        let (x, y) = (x.clamp(0.0, (width - 1) as f32), y.clamp(0.0, (height - 1) as f32));
        let pixel = (y.round() as usize * w + x.round() as usize) * 4;
        found.keypoints.extend([x + 0.5, y + 0.5]);
        found.scores.push(feature.response);
        found.descriptors.extend_from_slice(&descriptor);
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

    let along = |at: f32, size: u32| (at / size as f32 * GRID as f32).floor().clamp(0.0, (GRID - 1) as f32) as usize;
    for item in sorted {
        if chosen.len() >= max_features {
            return chosen;
        }
        let (x, y) = item.full_xy();
        let count = &mut cell_counts[along(y, height) * GRID + along(x, width)];
        if *count < per_cell {
            *count += 1;
            chosen.push(item);
        } else {
            overflow.push(item);
        }
    }
    let room = max_features - chosen.len();
    chosen.extend(overflow.into_iter().take(room));
    chosen
}

/// The square around a feature that is looked at reaches this far at most.
const MAX_REACH: usize = 24;
/// Pixels from one row of a patch to the next: whole vectors.
const STRIDE: usize = 56;
/// Directions of the histogram that finds the main one.
const BINS: usize = 36;
/// A pixel lies between the centres of 2 x 2 of the 4 x 4 cells and between 2 of the 8 directions, and
/// is shared out among these 8. Pixels between the same ones are added up first, 8 sums for each such
/// place: 5 x 5 between and around the centres, times 8 directions and one for what rounding takes
/// once around.
const GAPS: usize = 5;
const TURNS: usize = 9;

/// What is the same for all features of one scale.
struct View {
    /// How far the main direction and the descriptor look.
    near: usize,
    far: usize,
    /// Width of a cell of the descriptor, in pixels.
    cell: f32,
    /// Weights by the distance along one axis, from `-near` and from `-far` on; zeros follow.
    near_weights: [f32; STRIDE],
    far_weights: [f32; STRIDE],
}

impl View {
    fn new(sigma: f32) -> Self {
        let (spread, cell) = (1.5 * sigma, 3.0 * sigma);
        let near = (3.0 * spread).ceil() as usize;
        let far = ((cell * 2.0 * SQRT_2).ceil() as usize).clamp(4, MAX_REACH);
        // exp(-(x² + y²) s) is exp(-x² s) times exp(-y² s), so one row of weights does for both axes.
        let weights = |reach: usize, falloff: f32| {
            let mut out = [0f32; STRIDE];
            for (i, v) in out[..=2 * reach].iter_mut().enumerate() {
                let d = i as f32 - reach as f32;
                *v = (-d * d * falloff).exp();
            }
            out
        };
        let (near_weights, far_weights) = (weights(near, 1.0 / (2.0 * spread * spread)), weights(far, 1.0 / (8.0 * cell * cell)));
        Self { near, far, cell, near_weights, far_weights }
    }
}

/// `atan2(y, x)` as a share of a full turn, from 0 to 1, right to about 1e-7.
#[inline(always)]
fn turns(y: f32x8, x: f32x8) -> f32x8 {
    let (zero, one, s) = (f32x8::ZERO, f32x8::ONE, f32x8::splat);
    let (ax, ay) = (x.fast_max(zero - x), y.fast_max(zero - y));
    let steep = ay.simd_gt(ax);
    let (small, large) = (steep.select(ax, ay), steep.select(ay, ax));
    // Above tan(1/16 turn), go on from there: atan(a) = 1/8 turn + atan((a - 1) / (a + 1)).
    let upper = small.simd_gt(large * s(0.414_213_57));
    let over = upper.select(small - large, small);
    let under = upper.select(small + large, large);
    let a = over / under.fast_max(s(1e-30));
    let z = a * a;
    let p = s(8.053_744_5e-2) * z - s(1.387_768_6e-1);
    let p = p * z + s(1.997_771_1e-1);
    let p = p * z - s(3.333_295e-1);
    let angle = (p * z * a + a) * s(1.0 / TAU) + upper.select(s(0.125), zero);
    let angle = steep.select(s(0.25) - angle, angle);
    let angle = x.simd_lt(zero).select(s(0.5) - angle, angle);
    y.simd_lt(zero).select(one - angle, angle)
}

/// The surroundings of one feature after the other.
struct Patch {
    /// How much, and in which direction (from 0 to 1, once around), the picture changes at each pixel.
    strength: Vec<f32>,
    turn: Vec<f32>,
}

impl Patch {
    fn new() -> Self {
        let size = STRIDE * (2 * MAX_REACH + 1);
        Self { strength: vec![0.0; size], turn: vec![0.0; size] }
    }

    /// Looks `reach` pixels around (`cx`, `cy`). Beyond the picture and at its edge nothing changes.
    fn look(&mut self, picture: &[f32], w: usize, h: usize, cx: usize, cy: usize, reach: usize) {
        let side = 2 * reach + 1;
        // The columns and rows of the patch that lie inside.
        let inside = |centre: usize, size: usize| ((reach + 1).saturating_sub(centre), side.min(size - 1 + reach - centre));
        let ((left, right), (top, bottom)) = (inside(cx, w), inside(cy, h));
        if left > 0 || right < side || top > 0 || bottom < side {
            self.strength[..side * STRIDE].fill(0.0);
        }
        let wide = right - left;
        for y in top..bottom {
            let from = (cy + y - reach) * w + cx + left - reach;
            let (above, below) = (&picture[from - w..][..wide], &picture[from + w..][..wide]);
            let row = &picture[from - 1..from + wide + 1];
            let out = y * STRIDE + left;
            for x in (0..wide).step_by(8) {
                // The last block of a row is moved back, as the picture may end behind it.
                let at = x.min(wide - 8);
                let (gx, gy) = (load(row, at + 2) - load(row, at), load(below, at) - load(above, at));
                store((gx * gx + gy * gy).sqrt(), &mut self.strength, out + at);
                store(turns(gy, gx), &mut self.turn, out + at);
            }
        }
    }

    /// The main direction, as a share of a turn.
    fn direction(&self, view: &View) -> f32 {
        // One more, as a share can be rounded to 1.
        let mut hist = [0f32; BINS + 1];
        let (inset, side) = (view.far - view.near, 2 * view.near + 1);
        for (y, wy) in view.near_weights[..side].iter().enumerate() {
            let at = (y + inset) * STRIDE + inset;
            for ((strength, turn), wx) in self.strength[at..at + side].iter().zip(&self.turn[at..at + side]).zip(&view.near_weights) {
                hist[(turn * BINS as f32) as usize] += strength * (wy * wx);
            }
        }
        hist[0] += hist[BINS];
        let around = |values: &[f32], i: usize| (values[(i + BINS - 1) % BINS], values[i], values[(i + 1) % BINS]);
        let smooth: [f32; BINS] = std::array::from_fn(|i| {
            let (l, c, r) = around(&hist, i);
            0.25 * l + 0.5 * c + 0.25 * r
        });
        let best = (1..BINS).fold(0, |best, i| if smooth[i] > smooth[best] { i } else { best });
        // The top of the parabola through the best and its neighbours.
        let (l, c, r) = around(&smooth, best);
        let bend = l - 2.0 * c + r;
        let offset = if bend < 0.0 { 0.5 * (l - r) / (-bend).max(1e-6) } else { 0.0 };
        (best as f32 + 0.5 + offset.clamp(-0.5, 0.5)) / BINS as f32
    }

    /// The 4 x 4 x 8 values of the surroundings, turned by `direction`, unless there is nothing to see.
    fn describe(&self, view: &View, direction: f32) -> Option<[f32; DESCRIPTOR]> {
        let (sin, cos) = (direction * TAU).sin_cos();
        let (sin, cos) = (sin / view.cell, cos / view.cell);
        let far = view.far as f32;
        // For the four cells: what goes to the lower direction, and to the upper one.
        let mut sums = [[f32x4::ZERO; 2]; GAPS * GAPS * TURNS];

        let s = f32x8::splat;
        let count = f32x8::from_array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        // Shares of the upper and lower, and of the left and right cells: a + b f.
        let (ay, by) = (f32x4::from_array([1.0, 1.0, 0.0, 0.0]), f32x4::from_array([-1.0, -1.0, 1.0, 1.0]));
        let (ax, bx) = (f32x4::from_array([1.0, 0.0, 1.0, 0.0]), f32x4::from_array([-1.0, 1.0, -1.0, 1.0]));
        for y in 0..=2 * view.far {
            let dy = y as f32 - far;
            // Where the first pixel of the row lies; 1 is the centre of the first cell.
            let (start_x, start_y) = (s(sin * dy - cos * far + 2.5), s(cos * dy + sin * far + 2.5));
            let wy = s(view.far_weights[y]);
            let (strength, turn) = (row_of(&self.strength, STRIDE, y), row_of(&self.turn, STRIDE, y));
            for x in (0..=2 * view.far).step_by(8) {
                let dx = s(x as f32) + count;
                let (px, py) = (start_x + s(cos) * dx, start_y - s(sin) * dx);
                let inside = px.simd_gt(f32x8::ZERO) & px.simd_lt(s(GAPS as f32)) & py.simd_gt(f32x8::ZERO) & py.simd_lt(s(GAPS as f32));
                let mut bits = inside.to_bitmask();
                if bits == 0 {
                    continue;
                }
                let m = load(strength, x) * load(&view.far_weights, x) * wy;
                let turn = load(turn, x) - s(direction);
                let po = turn.simd_lt(f32x8::ZERO).select(turn + f32x8::ONE, turn) * s(8.0);
                let (ix, iy, io) = (px.floor(), py.floor(), po.floor());
                let place = ((iy * s(GAPS as f32) + ix) * s(TURNS as f32) + io).to_array();
                let (fx, fy, fo, m) = ((px - ix).to_array(), (py - iy).to_array(), (po - io).to_array(), m.to_array());
                while bits != 0 {
                    let k = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let cells = (ay + by * f32x4::splat(fy[k])) * (ax + bx * f32x4::splat(fx[k])) * f32x4::splat(m[k]);
                    let upper = cells * f32x4::splat(fo[k]);
                    let sum = &mut sums[place[k] as usize];
                    sum[0] += cells - upper;
                    sum[1] += upper;
                }
            }
        }

        let mut out = [0f32; DESCRIPTOR];
        for (cell, to) in out.chunks_exact_mut(8).enumerate() {
            let (y, x) = (cell / 4, cell % 4);
            // The cell is the lower right one of the first gap, and so on.
            for (corner, (gy, gx)) in [(y + 1, x + 1), (y + 1, x), (y, x + 1), (y, x)].into_iter().enumerate() {
                for (o, sum) in sums[(gy * GAPS + gx) * TURNS..][..TURNS].iter().enumerate() {
                    to[o % 8] += sum[0].as_array()[corner];
                    to[(o + 1) % 8] += sum[1].as_array()[corner];
                }
            }
        }
        normalize(&mut out).then_some(out)
    }
}

/// Standard SIFT L2 normalize -> clip 0.2 -> RootSIFT (L1 -> sqrt -> L2). False when all is zero.
fn normalize(v: &mut [f32; DESCRIPTOR]) -> bool {
    fn sum(v: &[f32; DESCRIPTOR], of: impl Fn(f32x8) -> f32x8) -> f32 {
        (0..DESCRIPTOR).step_by(8).fold(f32x8::ZERO, |sum, i| sum + of(load(v, i))).reduce_add()
    }
    fn each(v: &mut [f32; DESCRIPTOR], to: impl Fn(f32x8) -> f32x8) {
        (0..DESCRIPTOR).step_by(8).for_each(|i| store(to(load(v, i)), v, i));
    }
    let length = sum(v, |x| x * x).sqrt();
    if length < 1e-6 {
        return false;
    }
    each(v, |x| (x / f32x8::splat(length)).fast_min(f32x8::splat(0.2)));
    let total = sum(v, |x| x).max(1e-6);
    each(v, |x| (x / f32x8::splat(total)).sqrt());
    let length = sum(v, |x| x * x).sqrt().max(1e-6);
    each(v, |x| x / f32x8::splat(length));
    true
}

/// Descriptors of `a` that go through `b` together, so that each value of `b` is read once for all.
const ROWS: usize = 4;
/// Descriptor values as whole numbers: 1.0 becomes this.
const UNIT: f32 = 16384.0;

/// The same descriptors in half the memory. A processor multiplies and adds eight pairs of these at once.
struct Rounded {
    values: Vec<i16>,
    /// The most that the values of one add up to. The larger it is, the more rounding can matter.
    weight: i64,
}

impl Rounded {
    /// `None` when one is clearly longer than a unit vector, so that a product could overflow.
    fn of(descriptors: &[f32]) -> Option<Self> {
        let mut rounded = Self { values: Vec::with_capacity(descriptors.len()), weight: 0 };
        for d in descriptors.chunks_exact(DESCRIPTOR) {
            let square: f32 = d.iter().map(|x| x * x).sum();
            if square.is_nan() || square >= 2.0 {
                return None;
            }
            let start = rounded.values.len();
            rounded.values.extend(d.iter().map(|x| (x * UNIT + 0.5f32.copysign(*x)) as i16));
            rounded.weight = rounded.weight.max(rounded.values[start..].iter().map(|v| i64::from(v.unsigned_abs())).sum());
        }
        Some(rounded)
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

/// A pair can only be nearer than one with the product `dot` when its product in whole numbers is at
/// least this. `slack` is the most that rounding can hide.
fn bar(dot: f32, slack: i64) -> i32 {
    let whole = (f64::from(dot) * f64::from(UNIT) * f64::from(UNIT)).floor() as i64;
    whole.saturating_sub(slack).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

/// What is known so far about each descriptor of `b`.
struct Nearest {
    score: Vec<f32>,
    partner: Vec<u32>,
    bar: Vec<i32>,
}

/// The two nearest descriptors of `b` so far for one of `a`.
#[derive(Clone, Copy)]
struct Best {
    first: f32,
    second: f32,
    partner: u32,
    bar: i32,
}

#[inline(always)]
fn load_whole(from: &[i16], at: usize) -> i16x8 {
    i16x8::from_array(from[at..at + 8].try_into().unwrap())
}

/// A quarter of the values of [`ROWS`] descriptors: the first eight of each, the next eight, ...
type Quarter = [[i16x8; ROWS]; DESCRIPTOR / 32];

/// Adds the products of one quarter. The caller writes out all four, because the compiler unrolls a
/// loop of this size but leaves one of 16 rounds a loop, which is slower.
#[inline(always)]
fn add_products(sums: &mut [i32x4; ROWS], rows: &Quarter, column: &[i16], quarter: usize) {
    for (k, rows) in rows.iter().enumerate() {
        let v = load_whole(column, quarter * 32 + k * 8);
        for (sum, row) in sums.iter_mut().zip(rows) {
            *sum += row.dot(v);
        }
    }
}

/// Compares the descriptors `start + skip..start + ROWS` of `a` with all of `b`.
///
/// Each result only depends on what came before in its own row and its own column, so going through
/// four rows at once decides the same as one after the other.
fn compare_rows((a, whole_a): (&[f32], &[i16]), (b, whole_b): (&[f32], &[i16]), start: usize, skip: usize, slack: i64, nearest: &mut Nearest) -> [Best; ROWS] {
    let rows: [Quarter; 4] =
        std::array::from_fn(|i| std::array::from_fn(|k| std::array::from_fn(|r| load_whole(whole_a, (start + r) * DESCRIPTOR + i * 32 + k * 8))));
    let mut best = [Best { first: f32::NEG_INFINITY, second: f32::NEG_INFINITY, partner: 0, bar: i32::MIN }; ROWS];
    // Those that are left out open no pair.
    best[..skip].iter_mut().for_each(|b| b.bar = i32::MAX);
    let mut bars = i32x4::from_array(best.map(|b| b.bar));
    for (j, column) in whole_b.chunks_exact(DESCRIPTOR).enumerate() {
        let mut sums = [i32x4::ZERO; ROWS];
        add_products(&mut sums, &rows[0], column, 0);
        add_products(&mut sums, &rows[1], column, 1);
        add_products(&mut sums, &rows[2], column, 2);
        add_products(&mut sums, &rows[3], column, 3);
        let [s0, s1, s2, s3] = sums;
        // The four values of each sum added up, without leaving the vectors.
        let halves = |a: i32x4, b: i32x4| a.interleave_low(b) + a.interleave_high(b);
        let products = halves(halves(s0, s2), halves(s1, s3));
        let open = (products.simd_ge(bars) | products.simd_ge(i32x4::splat(nearest.bar[j]))).to_bitmask();
        if open == 0 {
            continue;
        }
        for (r, best) in best.iter_mut().enumerate().skip(skip) {
            if (open >> r) & 1 == 0 {
                continue;
            }
            let i = start + r;
            let score = dot(&a[i * DESCRIPTOR..(i + 1) * DESCRIPTOR], &b[j * DESCRIPTOR..(j + 1) * DESCRIPTOR]);
            if score > nearest.score[j] {
                (nearest.score[j], nearest.partner[j], nearest.bar[j]) = (score, i as u32, bar(score, slack));
            }
            if score > best.first {
                *best = Best { first: score, second: best.first, partner: j as u32, bar: bar(best.first, slack) };
            } else if score > best.second {
                (best.second, best.bar) = (score, bar(score, slack));
            }
        }
        bars = i32x4::from_array(best.map(|b| b.bar));
    }
    best
}

/// Feature indices `[a, b]` of the descriptors that are each other's nearest neighbour and where
/// the second nearest is further away by `1 / ratio`.
///
/// The products of all pairs are first taken in whole numbers, which is quick and right to within a
/// known error. Only pairs that this error leaves open are looked at exactly, so the result is that
/// of comparing all of them exactly.
pub fn match_descriptors(a: &[f32], b: &[f32], ratio: f32) -> Vec<[u32; 2]> {
    let (na, nb) = (a.len() / DESCRIPTOR, b.len() / DESCRIPTOR);
    if na < 4 || nb < 4 {
        return Vec::new();
    }
    let (whole_a, whole_b, slack) = match (Rounded::of(a), Rounded::of(b)) {
        // Half a unit for each value of either side, and what adding up floats can lose.
        (Some(a), Some(b)) => (a.values, b.values, (a.weight + b.weight) / 2 + 128 + 16384),
        // These are no unit vectors, so all pairs stay open.
        _ => (vec![0; na * DESCRIPTOR], vec![0; nb * DESCRIPTOR], i64::MAX),
    };
    let distance = |dot: f32| (2. - 2. * dot).max(0.).sqrt();
    let mut nearest = Nearest { score: vec![f32::NEG_INFINITY; nb], partner: vec![0; nb], bar: vec![i32::MIN; nb] };
    let mut matches = Vec::new();
    for from in (0..na).step_by(ROWS) {
        // The last block is moved back when it is not full; its first rows are done already.
        let start = from.min(na - ROWS);
        let best = compare_rows((a, &whole_a), (b, &whole_b), start, from - start, slack, &mut nearest);
        for (i, best) in best.iter().enumerate().skip(from - start) {
            if distance(best.first) < ratio * distance(best.second) {
                matches.push([(start + i) as u32, best.partner]);
            }
        }
    }
    matches.retain(|&[ia, ib]| nearest.partner[ib as usize] == ia);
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

    /// Numbers from 0 to 1 that look random.
    fn noise(mut seed: u32) -> impl FnMut() -> f32 {
        move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32
        }
    }

    #[test]
    fn small_and_narrow_pictures_are_fine() {
        let mut total = 0;
        for (w, h) in (1..24).flat_map(|n| [(n, n), (n, 70), (70, n)]) {
            let found = extract(&picture(w, h, 0., 0.), w as u32, h as u32, 100).unwrap();
            assert!(found.scores.is_empty() || w.min(h) >= MIN_SIDE, "{} features in {w} x {h}", found.scores.len());
            total += found.scores.len();
            assert!(found.descriptors.iter().all(|v| (0. ..=1.).contains(v)));
        }
        assert!(total > 50, "{total}");
        assert!(extract(&[128; 64 * 64 * 4], 64, 64, 100).unwrap().scores.is_empty());
        assert!(extract(&picture(64, 64, 0., 0.), 64, 64, 0).unwrap().scores.is_empty());
    }

    #[test]
    fn a_blur_is_the_weighted_mean_of_all_around() {
        let mut random = noise(5);
        let kernel = half_kernel(1.6);
        let r = kernel.len() as isize - 1;
        assert!((kernel[0] + 2. * kernel[1..].iter().sum::<f32>() - 1.).abs() < 1e-6);
        for (w, h) in [(1, 1), (3, 20), (8, 9), (29, 13)] {
            let src: Vec<f32> = (0..w * h).map(|_| random()).collect();
            let (mut blurred, mut change, mut change_only) = (vec![0.; w * h], vec![0.; w * h], vec![0.; w * h]);
            blur(&src, w, &kernel, Some(&mut blurred), Some(&mut change));
            blur(&src, w, &kernel, None, Some(&mut change_only));
            for i in 0..w * h {
                let inside = |at: usize, by: isize, size: usize| (at as isize + by).clamp(0, size as isize - 1) as usize;
                let mut mean = 0.;
                for dy in -r..=r {
                    for dx in -r..=r {
                        let weight = kernel[dy.unsigned_abs()] * kernel[dx.unsigned_abs()];
                        mean += weight * src[inside(i / w, dy, h) * w + inside(i % w, dx, w)];
                    }
                }
                assert!((blurred[i] - mean).abs() < 1e-5, "{} instead of {mean}", blurred[i]);
                assert!((change[i] - (mean - src[i])).abs() < 1e-5);
                assert_eq!(change[i], change_only[i]);
            }
        }
    }

    #[test]
    fn every_extremum_is_found_once() {
        let mut random = noise(9);
        for w in 12..46 {
            let h = 21;
            // Few different values, so that many neighbours are equal.
            let [prev, curr, next]: [Vec<f32>; 3] = std::array::from_fn(|k| {
                (0..w * h).map(|_| ((random() * 9.).floor() - 4.) * if k == 1 { 0.004 } else { 0.002 }).collect()
            });
            let mut found = Vec::new();
            find_extrema(&prev, &curr, &next, w, |i| found.push(i));
            let expected: Vec<usize> = (0..w * h)
                .filter(|i| (4..w - 4).contains(&(i % w)) && (4..h - 4).contains(&(i / w)))
                .filter(|&i| curr[i].abs() >= CONTRAST * 0.6 && is_extremum(&prev, &curr, &next, w, i))
                .collect();
            assert!(!expected.is_empty());
            assert_eq!(found, expected, "width {w}");
        }
    }

    #[test]
    fn directions_are_those_of_atan2() {
        let mut random = noise(11);
        let mut pairs: Vec<(f32, f32)> = (0..4000).map(|_| (random() - 0.5, random() - 0.5)).collect();
        pairs.extend([(0., 1.), (1., 0.), (0., -1.), (-1., 0.), (1., 1.), (-1., 1.), (1., -1.), (-1., -1.)]);
        for pairs in pairs.chunks_exact(8) {
            let y = std::array::from_fn(|i| pairs[i].0);
            let x = std::array::from_fn(|i| pairs[i].1);
            let found = turns(f32x8::from_array(y), f32x8::from_array(x)).to_array();
            for i in 0..8 {
                let off = found[i] - y[i].atan2(x[i]) / TAU;
                assert!((0. ..=1.).contains(&found[i]) && (off - off.round()).abs() < 3e-7, "{} for {:?}", found[i], pairs[i]);
            }
        }
        assert_eq!(turns(f32x8::ZERO, f32x8::ZERO), f32x8::ZERO);
    }

    /// All pairs one after the other, without rounding.
    fn match_slowly(a: &[f32], b: &[f32], ratio: f32) -> Vec<[u32; 2]> {
        let scores = |i: usize, turned: bool| -> Vec<f32> {
            let (one, all) = if turned { (b, a) } else { (a, b) };
            all.chunks_exact(DESCRIPTOR).map(|d| dot(&one[i * DESCRIPTOR..(i + 1) * DESCRIPTOR], d)).collect()
        };
        let first = |scores: &[f32]| (0..scores.len()).fold(0, |best, i| if scores[i] > scores[best] { i } else { best });
        let distance = |dot: f32| (2. - 2. * dot).max(0.).sqrt();
        (0..a.len() / DESCRIPTOR)
            .filter_map(|i| {
                let mut row = scores(i, false);
                let j = first(&row);
                let nearest = std::mem::replace(&mut row[j], f32::NEG_INFINITY);
                let second = row[first(&row)];
                (distance(nearest) < ratio * distance(second) && first(&scores(j, true)) == i).then_some([i as u32, j as u32])
            })
            .collect()
    }

    #[test]
    fn rounding_does_not_change_the_matches() {
        let mut random = noise(13);
        // Unit vectors like those of photos, and vectors so long that whole numbers do not hold their products.
        for (length, na, nb) in [(1., 4, 4), (1., 61, 50), (1., 130, 47), (30., 23, 31)] {
            let mut make = |n: usize, like: &[f32]| -> Vec<f32> {
                let mut out = Vec::with_capacity(n * DESCRIPTOR);
                for i in 0..n {
                    // Half of them are close to one of the others, some so close that only the last bits differ.
                    let from = like.chunks_exact(DESCRIPTOR).nth(i * 2);
                    let off = [0.3, 0.02, 1e-4, 1e-6][i % 4];
                    let d: Vec<f32> = (0..DESCRIPTOR)
                        .map(|k| match from {
                            Some(d) => (d[k] / length + off * (random() - 0.5)).max(0.),
                            None => random().powi(3),
                        })
                        .collect();
                    let norm = d.iter().map(|v| v * v).sum::<f32>().sqrt();
                    out.extend(d.iter().map(|v| v / norm * length));
                }
                out
            };
            let a = make(na, &[]);
            let mut b = make(nb, &a);
            // Two that are equal.
            b.copy_within(0..DESCRIPTOR, 2 * DESCRIPTOR);
            for ratio in [0.6, 0.8, 1.] {
                assert_eq!(match_descriptors(&a, &b, ratio), match_slowly(&a, &b, ratio));
                assert_eq!(match_descriptors(&b, &a, ratio), match_slowly(&b, &a, ratio));
            }
            assert!(length != 1. || match_descriptors(&a, &b, 0.8).len() * 5 > nb, "{na} x {nb}");
        }
    }
}
