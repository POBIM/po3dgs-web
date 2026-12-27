// SPDX-License-Identifier: MIT
//! The algorithm of `blood/sift` in Rust, step for step, with the same exports.
#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]

use core::arch::wasm32::*;
use std::alloc::{Layout, alloc, dealloc};
use std::ops::{Add, Div, Mul, Sub};

const DESCRIPTOR: usize = 128;
const MAX_RADIUS: usize = 15;
const SCALES: usize = 3;
const SIGMA: f32 = 1.2;
const CAMERA_SIGMA: f32 = 0.5;
const MAX_OCTAVES: usize = 4;
const CONTRAST: f32 = 0.0035;
const EDGE_LIMIT: f32 = 13.0 * 13.0 / 12.0;
const GRID: usize = 8;
const MAX_REACH: usize = 24;
const STRIDE: usize = 56;
const BINS: usize = 36;
const GAPS: usize = 5;
const DIRECTIONS: usize = 9;
const SUMS: usize = 1800;

/// Eight numbers, like Blood's `simd<f32, 8>`.
#[derive(Clone, Copy)]
struct F8(v128, v128);

impl F8 {
    #[inline(always)]
    fn splat(x: f32) -> Self {
        Self(f32x4_splat(x), f32x4_splat(x))
    }
    #[inline(always)]
    fn load(xs: &[f32], at: usize) -> Self {
        let xs: &[f32; 8] = xs[at..at + 8].try_into().unwrap();
        unsafe { Self(v128_load(xs.as_ptr().cast()), v128_load(xs.as_ptr().add(4).cast())) }
    }
    #[inline(always)]
    fn store(self, xs: &mut [f32], at: usize) {
        let xs: &mut [f32; 8] = (&mut xs[at..at + 8]).try_into().unwrap();
        unsafe {
            v128_store(xs.as_mut_ptr().cast(), self.0);
            v128_store(xs.as_mut_ptr().add(4).cast(), self.1);
        }
    }
    #[inline(always)]
    fn each(self, b: Self, f: impl Fn(v128, v128) -> v128) -> Self {
        Self(f(self.0, b.0), f(self.1, b.1))
    }
    #[inline(always)]
    fn select(mask: Self, a: Self, b: Self) -> Self {
        Self(v128_bitselect(a.0, b.0, mask.0), v128_bitselect(a.1, b.1, mask.1))
    }
    #[inline(always)]
    fn gt(self, b: Self) -> Self { self.each(b, |a, b| f32x4_gt(a, b)) }
    #[inline(always)]
    fn lt(self, b: Self) -> Self { self.each(b, |a, b| f32x4_lt(a, b)) }
    #[inline(always)]
    fn ge(self, b: Self) -> Self { self.each(b, |a, b| f32x4_ge(a, b)) }
    #[inline(always)]
    fn le(self, b: Self) -> Self { self.each(b, |a, b| f32x4_le(a, b)) }
    #[inline(always)]
    fn and(self, b: Self) -> Self { self.each(b, |a, b| v128_and(a, b)) }
    #[inline(always)]
    fn or(self, b: Self) -> Self { self.each(b, |a, b| v128_or(a, b)) }
    #[inline(always)]
    fn max(self, b: Self) -> Self { self.each(b, |a, b| f32x4_pmax(a, b)) }
    #[inline(always)]
    fn min(self, b: Self) -> Self { self.each(b, |a, b| f32x4_pmin(a, b)) }
    #[inline(always)]
    fn sqrt(self) -> Self { Self(f32x4_sqrt(self.0), f32x4_sqrt(self.1)) }
    #[inline(always)]
    fn floor(self) -> Self { Self(f32x4_floor(self.0), f32x4_floor(self.1)) }
    #[inline(always)]
    fn bits(self) -> u32 { i32x4_bitmask(self.0) as u32 | (i32x4_bitmask(self.1) as u32) << 4 }
    #[inline(always)]
    fn array(self) -> [f32; 8] {
        let mut out = [0f32; 8];
        self.store(&mut out, 0);
        out
    }
    #[inline(always)]
    fn sum(self) -> f32 { self.array().iter().sum() }
}
impl Add for F8 {
    type Output = Self;
    #[inline(always)]
    fn add(self, b: Self) -> Self { self.each(b, |a, b| f32x4_add(a, b)) }
}
impl Sub for F8 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, b: Self) -> Self { self.each(b, |a, b| f32x4_sub(a, b)) }
}
impl Mul for F8 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, b: Self) -> Self { self.each(b, |a, b| f32x4_mul(a, b)) }
}
impl Div for F8 {
    type Output = Self;
    #[inline(always)]
    fn div(self, b: Self) -> Self { self.each(b, |a, b| f32x4_div(a, b)) }
}

// ---- blur.blood ----

fn luma(rgba: &[u8]) -> Vec<f32> {
    rgba.chunks_exact(4).map(|px| (0.299 * px[0] as f32 + 0.587 * px[1] as f32 + 0.114 * px[2] as f32) / 255.0).collect()
}

fn half_kernel(sigma: f32) -> Vec<f32> {
    let radius = ((sigma * 3.0).ceil() as usize).max(1);
    let falloff = 1.0 / (2.0 * sigma * sigma);
    let mut kernel: Vec<f32> = (0..=radius).map(|i| (-((i * i) as f32) * falloff).exp()).collect();
    let sum = kernel[0] + 2.0 * kernel[1..].iter().sum::<f32>();
    kernel.iter_mut().for_each(|v| *v /= sum);
    kernel
}

fn blur(src: &[f32], w: usize, h: usize, kernel: &[f32], line: &mut [f32], dst: &mut [f32], diff: &mut [f32]) {
    let r = kernel.len() - 1;
    for y in 0..h {
        blur_down(src, w, h, y, kernel, &mut line[r..r + w]);
        let (first, last) = (line[r], line[r + w - 1]);
        line[..r].fill(first);
        line[r + w..2 * r + w].fill(last);
        let span = y * w..y * w + w;
        let row = &src[span.clone()];
        if diff.is_empty() {
            blur_across(&line[..w + 2 * r], kernel, &mut dst[span]);
        } else if dst.is_empty() {
            let out = &mut diff[span];
            blur_across(&line[..w + 2 * r], kernel, out);
            out.iter_mut().zip(row).for_each(|(a, b)| *a -= b);
        } else {
            let out = &mut dst[span.clone()];
            blur_across(&line[..w + 2 * r], kernel, out);
            diff[span].iter_mut().zip(out.iter().zip(row)).for_each(|(d, (a, b))| *d = a - b);
        }
    }
}

fn blur_down(src: &[f32], w: usize, h: usize, y: usize, kernel: &[f32], out: &mut [f32]) {
    let r = kernel.len() - 1;
    let centre = &src[y * w..y * w + w];
    let mut x = 0;
    while x + 8 <= w {
        let mut acc = F8::load(centre, x) * F8::splat(kernel[0]);
        for i in 1..=r {
            let (up, down) = (y.saturating_sub(i) * w + x, (y + i).min(h - 1) * w + x);
            acc = acc + (F8::load(src, up) + F8::load(src, down)) * F8::splat(kernel[i]);
        }
        acc.store(out, x);
        x += 8;
    }
    while x < w {
        let mut acc = centre[x] * kernel[0];
        for i in 1..=r {
            acc += (src[y.saturating_sub(i) * w + x] + src[(y + i).min(h - 1) * w + x]) * kernel[i];
        }
        out[x] = acc;
        x += 1;
    }
}

fn blur_across(line: &[f32], kernel: &[f32], out: &mut [f32]) {
    let (r, w) = (kernel.len() - 1, out.len());
    let mut x = 0;
    while x + 8 <= w {
        let at = x + r;
        let mut acc = F8::load(line, at) * F8::splat(kernel[0]);
        for i in 1..=r {
            acc = acc + (F8::load(line, at - i) + F8::load(line, at + i)) * F8::splat(kernel[i]);
        }
        acc.store(out, x);
        x += 8;
    }
    while x < w {
        let at = x + r;
        out[x] = (1..=r).fold(line[at] * kernel[0], |acc, i| acc + (line[at - i] + line[at + i]) * kernel[i]);
        x += 1;
    }
}

fn half_size(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
    let mut out = vec![0f32; nw * nh];
    for y in 0..nh {
        for x in 0..nw {
            out[y * nw + x] = src[y * 2 * w + x * 2];
        }
    }
    out
}

// ---- extrema.blood ----

#[derive(Clone, Copy)]
struct Candidate {
    octave: u32,
    scale: u32,
    x: f32,
    y: f32,
    response: f32,
}

fn find_extrema(prev: &[f32], curr: &[f32], next: &[f32], w: usize, h: usize, octave: u32, scale: u32, found: &mut Vec<Candidate>) {
    let (least, most) = (F8::splat(CONTRAST * 0.6), F8::splat(CONTRAST * -0.6));
    for y in 4..h - 4 {
        let (above, below) = (&curr[(y - 1) * w..y * w], &curr[(y + 1) * w..(y + 2) * w]);
        let (row, p, n) = (&curr[y * w..(y + 1) * w], &prev[y * w..(y + 1) * w], &next[y * w..(y + 1) * w]);
        let mut x = 4;
        while x < w - 4 {
            let at = if x + 8 <= w - 4 { x } else { (w - 12).max(1) };
            let v = F8::load(row, at);
            let (high, low) = (v.ge(least), v.le(most));
            if high.or(low).bits() != 0 {
                let (l, r) = (F8::load(row, at - 1), F8::load(row, at + 1));
                let (u, d) = (F8::load(above, at), F8::load(below, at));
                let (a, b) = (F8::load(p, at), F8::load(n, at));
                let top = high.and(v.gt(l)).and(v.gt(r)).and(v.gt(u)).and(v.gt(d)).and(v.ge(a)).and(v.ge(b));
                let bottom = low.and(v.lt(l)).and(v.lt(r)).and(v.lt(u)).and(v.lt(d)).and(v.le(a)).and(v.le(b));
                let mut bits = (top.or(bottom).bits() >> (x - at)) << (x - at);
                if at + 12 > w {
                    bits &= 0xff >> (at + 12 - w);
                }
                while bits != 0 {
                    let i = y * w + at + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    if is_extremum(prev, curr, next, w, i) {
                        found.extend(refine(curr, w, i, octave, scale));
                    }
                }
            }
            x = at + 8;
        }
    }
}

fn is_extremum(prev: &[f32], curr: &[f32], next: &[f32], w: usize, i: usize) -> bool {
    let sign = if curr[i] > 0.0 { 1.0 } else { -1.0 };
    let size = curr[i] * sign;
    for dy in 0..3 {
        for dx in 0..3 {
            let j = i + dy * w + dx - w - 1;
            if size < prev[j] * sign || size < next[j] * sign || (j != i && size <= curr[j] * sign) {
                return false;
            }
        }
    }
    true
}

fn refine(curr: &[f32], w: usize, i: usize, octave: u32, scale: u32) -> Option<Candidate> {
    let v = curr[i];
    let dxx = curr[i + 1] + curr[i - 1] - 2.0 * v;
    let dyy = curr[i + w] + curr[i - w] - 2.0 * v;
    let dxy = 0.25 * (curr[i + w + 1] - curr[i + w - 1] - curr[i - w + 1] + curr[i - w - 1]);
    let (trace, det) = (dxx + dyy, dxx * dyy - dxy * dxy);
    if det <= 1e-10 || trace * trace / det >= EDGE_LIMIT {
        return None;
    }
    let (gx, gy) = (0.5 * (curr[i + 1] - curr[i - 1]), 0.5 * (curr[i + w] - curr[i - w]));
    let (ox, oy) = (-(dyy * gx - dxy * gy) / det, -(-dxy * gx + dxx * gy) / det);
    let (px, py) = ((i % w) as f32, (i / w) as f32);
    let (x, y) = if ox.abs() < 0.75 && oy.abs() < 0.75 { (px + ox, py + oy) } else { (px, py) };
    let response = (v + 0.5 * (gx * (x - px) + gy * (y - py))).abs();
    (response >= CONTRAST).then_some(Candidate { octave, scale, x, y, response })
}

fn choose(mut found: Vec<Candidate>, width: usize, height: usize, limit: usize) -> Vec<Candidate> {
    found.sort_by_key(|c| !c.response.to_bits());
    if found.len() <= limit {
        return found;
    }
    let per_cell = (limit / (GRID * GRID)).max(4);
    let mut counts = [0usize; GRID * GRID];
    let (mut chosen, mut rest) = (Vec::with_capacity(limit), vec![]);
    let cell = |at: f32, size: usize| (at / size as f32 * GRID as f32).floor().clamp(0.0, (GRID - 1) as f32) as usize;
    for c in found {
        let s = (1u32 << c.octave) as f32;
        let count = &mut counts[cell(c.y * s, height) * GRID + cell(c.x * s, width)];
        if *count < per_cell {
            *count += 1;
            chosen.push(c);
            if chosen.len() >= limit {
                return chosen;
            }
        } else {
            rest.push(c);
        }
    }
    let room = limit - chosen.len();
    chosen.extend(rest.into_iter().take(room));
    chosen
}

// ---- describe.blood ----

struct Scale {
    near: usize,
    far: usize,
    cell: f32,
    near_weights: Vec<f32>,
    far_weights: Vec<f32>,
}

impl Scale {
    fn new(sigma: f32) -> Self {
        let spread = 1.5 * sigma;
        let near = (3.0 * spread).ceil() as usize;
        let cell = 3.0 * sigma;
        let far = ((cell * 2.0 * std::f32::consts::SQRT_2).ceil() as usize).clamp(4, MAX_REACH);
        let weights = |reach: usize, falloff: f32| {
            let mut out = vec![0f32; STRIDE];
            for (i, v) in out[..=2 * reach].iter_mut().enumerate() {
                let d = i as f32 - reach as f32;
                *v = (-(d * d) * falloff).exp();
            }
            out
        };
        Self { near, far, cell, near_weights: weights(near, 1.0 / (2.0 * spread * spread)), far_weights: weights(far, 1.0 / (8.0 * cell * cell)) }
    }
}

struct Scratch {
    strength: Vec<f32>,
    turn: Vec<f32>,
    count: Vec<f32>,
}

#[inline(always)]
fn turns(y: F8, x: F8) -> F8 {
    let (zero, one, s) = (F8::splat(0.0), F8::splat(1.0), F8::splat);
    let (ax, ay) = (x.max(zero - x), y.max(zero - y));
    let steep = ay.gt(ax);
    let (small, large) = (F8::select(steep, ax, ay), F8::select(steep, ay, ax));
    let upper = small.gt(large * s(0.414_213_57));
    let over = F8::select(upper, small - large, small);
    let under = F8::select(upper, small + large, large);
    let a = over / under.max(s(1e-30));
    let z = a * a;
    let p = s(8.053_744_5e-2) * z - s(1.387_768_6e-1);
    let p = p * z + s(1.997_771_1e-1);
    let p = p * z - s(3.333_294_9e-1);
    let angle = (p * z * a + a) * s(0.159_154_94);
    let angle = angle + F8::select(upper, s(0.125), zero);
    let angle = F8::select(steep, s(0.25) - angle, angle);
    let angle = F8::select(x.lt(zero), s(0.5) - angle, angle);
    F8::select(y.lt(zero), one - angle, angle)
}

impl Scratch {
    fn new() -> Self {
        let size = STRIDE * (2 * MAX_REACH + 1);
        Self { strength: vec![0.0; size], turn: vec![0.0; size], count: (0..STRIDE).map(|i| i as f32).collect() }
    }

    fn look(&mut self, img: &[f32], w: usize, h: usize, cx: usize, cy: usize, reach: usize) {
        let side = 2 * reach + 1;
        let left = if cx > reach { 0 } else { reach + 1 - cx };
        let right = side.min(w - 1 + reach - cx);
        let top = if cy > reach { 0 } else { reach + 1 - cy };
        let bottom = side.min(h - 1 + reach - cy);
        if left > 0 || right < side || top > 0 || bottom < side {
            self.strength[..side * STRIDE].fill(0.0);
        }
        let wide = right - left;
        for row in top..bottom {
            let from = (cy + row - reach) * w + cx + left - reach;
            let line = &img[from - 1..from + wide + 1];
            let above = &img[from - w..from - w + wide];
            let below = &img[from + w..from + w + wide];
            let out = row * STRIDE + left;
            let mut i = 0;
            while i < wide {
                let at = if i + 8 <= wide { i } else { wide - 8 };
                let gx = F8::load(line, at + 2) - F8::load(line, at);
                let gy = F8::load(below, at) - F8::load(above, at);
                (gx * gx + gy * gy).sqrt().store(&mut self.strength, out + at);
                turns(gy, gx).store(&mut self.turn, out + at);
                i = at + 8;
            }
        }
    }

    fn direction(&self, scale: &Scale) -> f32 {
        let mut hist = [0f32; 40];
        let inset = scale.far - scale.near;
        let wide = 2 * scale.near + 1;
        for row in 0..wide {
            let base = (row + inset) * STRIDE + inset;
            let wy = scale.near_weights[row];
            for ((s, t), wx) in self.strength[base..base + wide].iter().zip(&self.turn[base..base + wide]).zip(&scale.near_weights) {
                hist[(t * BINS as f32) as usize] += s * (wy * wx);
            }
        }
        hist[0] += hist[BINS];
        let mut best = 0;
        let mut smooth = [0f32; BINS];
        for i in 0..BINS {
            smooth[i] = 0.25 * hist[(i + BINS - 1) % BINS] + 0.5 * hist[i] + 0.25 * hist[(i + 1) % BINS];
            if smooth[i] > smooth[best] {
                best = i;
            }
        }
        let (l, c, r) = (smooth[(best + BINS - 1) % BINS], smooth[best], smooth[(best + 1) % BINS]);
        let bend = l - 2.0 * c + r;
        let offset = if bend < 0.0 { 0.5 * (l - r) / (-bend).max(1e-6) } else { 0.0 };
        (best as f32 + 0.5 + offset.clamp(-0.5, 0.5)) / BINS as f32
    }

    fn describe(&self, scale: &Scale, direction: f32, out: &mut [f32]) -> bool {
        let (sin, cos) = (direction * std::f32::consts::TAU).sin_cos();
        let (sin, cos) = (sin / scale.cell, cos / scale.cell);
        let far = scale.far as f32;
        let mut sums = [0f32; SUMS];
        let (zero, one, five, eight) = (F8::splat(0.0), F8::splat(1.0), F8::splat(5.0), F8::splat(8.0));
        let (across, deep) = (F8::splat(GAPS as f32), F8::splat(DIRECTIONS as f32));
        let (step_x, step_y, ahead) = (F8::splat(cos), F8::splat(-sin), F8::splat(direction));
        let (ay, by) = (f32x4(1.0, 1.0, 0.0, 0.0), f32x4(-1.0, -1.0, 1.0, 1.0));
        let (ax, bx) = (f32x4(1.0, 0.0, 1.0, 0.0), f32x4(-1.0, 1.0, -1.0, 1.0));
        for row in 0..=2 * scale.far {
            let dy = row as f32 - far;
            let start_x = F8::splat(sin * dy - cos * far + 2.5);
            let start_y = F8::splat(cos * dy + sin * far + 2.5);
            let wy = F8::splat(scale.far_weights[row]);
            let strength = &self.strength[row * STRIDE..(row + 1) * STRIDE];
            let turn = &self.turn[row * STRIDE..(row + 1) * STRIDE];
            let mut i = 0;
            while i <= 2 * scale.far {
                let dx = F8::load(&self.count, i);
                let (px, py) = (start_x + step_x * dx, start_y + step_y * dx);
                let mut bits = px.gt(zero).and(px.lt(five)).and(py.gt(zero)).and(py.lt(five)).bits();
                if bits != 0 {
                    let m = F8::load(strength, i) * F8::load(&scale.far_weights, i) * wy;
                    let rel = F8::load(turn, i) - ahead;
                    let po = F8::select(rel.lt(zero), rel + one, rel) * eight;
                    let (ix, iy, io) = (px.floor(), py.floor(), po.floor());
                    let place = (((iy * across + ix) * deep + io) * eight).array();
                    let (fx, fy, fo, m) = ((px - ix).array(), (py - iy).array(), (po - io).array(), m.array());
                    while bits != 0 {
                        let k = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let cells = f32x4_mul(
                            f32x4_mul(f32x4_add(ay, f32x4_mul(by, f32x4_splat(fy[k]))), f32x4_add(ax, f32x4_mul(bx, f32x4_splat(fx[k])))),
                            f32x4_splat(m[k]),
                        );
                        let after = f32x4_mul(cells, f32x4_splat(fo[k]));
                        let at = (place[k] as u32 as usize).min(SUMS - 8);
                        F8(f32x4_sub(cells, after), after).add(F8::load(&sums, at)).store(&mut sums, at);
                    }
                }
                i += 8;
            }
        }
        let gap = |y: usize, x: usize| (y * GAPS + x) * DIRECTIONS * 8;
        for y in 0..4 {
            for x in 0..4 {
                let to = &mut out[(y * 4 + x) * 8..][..8];
                to.fill(0.0);
                for g in [gap(y + 1, x + 1), gap(y + 1, x) + 1, gap(y, x + 1) + 2, gap(y, x) + 3] {
                    for o in 0..DIRECTIONS {
                        to[o % 8] += sums[g + o * 8];
                        to[(o + 1) % 8] += sums[g + o * 8 + 4];
                    }
                }
            }
        }
        normalize(out)
    }
}

fn normalize(v: &mut [f32]) -> bool {
    let sum = |v: &[f32], squares: bool| {
        (0..v.len() / 8).fold(F8::splat(0.0), |acc, i| { let x = F8::load(v, i * 8); acc + if squares { x * x } else { x } }).sum()
    };
    let length = sum(v, true).sqrt();
    if length < 1e-6 {
        return false;
    }
    let (cap, by) = (F8::splat(0.2), F8::splat(length));
    for i in 0..DESCRIPTOR / 8 {
        (F8::load(v, i * 8) / by).min(cap).store(v, i * 8);
    }
    let by = F8::splat(sum(v, false).max(1e-6));
    for i in 0..DESCRIPTOR / 8 {
        (F8::load(v, i * 8) / by).sqrt().store(v, i * 8);
    }
    let by = F8::splat(1.0 / sum(v, true).sqrt().max(1e-6));
    for i in 0..DESCRIPTOR / 8 {
        (F8::load(v, i * 8) * by).store(v, i * 8);
    }
    true
}

// ---- extract.blood ----

struct Octave {
    w: usize,
    h: usize,
    layers: Vec<Vec<f32>>,
}

fn sigma_of(i: usize) -> f32 { SIGMA * 2f32.powf(i as f32 / SCALES as f32) }

fn scale_space(rgba: &[u8], width: usize, height: usize, found: &mut Vec<Candidate>) -> Vec<Octave> {
    let between = |from: f32, to: f32| half_kernel((to * to - from * from).sqrt());
    let kernels: Vec<_> = (1..SCALES + 3).map(|i| between(sigma_of(i - 1), sigma_of(i))).collect();
    let mut line = vec![0f32; width + 2 * MAX_RADIUS + 8];
    let mut base = vec![0f32; width * height];
    blur(&luma(rgba), width, height, &between(CAMERA_SIGMA, SIGMA), &mut line, &mut base, &mut []);
    let count = ((width.min(height) / 64).checked_ilog2().map_or(0, |n| n as usize + 1)).clamp(1, MAX_OCTAVES);
    let mut octaves = vec![];
    let (mut w, mut h) = (width, height);
    for octave in 0..count {
        let n = w * h;
        let mut diffs: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0f32; n]);
        let mut layers: Vec<Vec<f32>> = vec![];
        for i in 1..SCALES + 3 {
            let d = (i - 1) % 3;
            if i <= SCALES {
                let mut next = vec![0f32; n];
                blur(if i == 1 { &base } else { &layers[i - 2] }, w, h, &kernels[i - 1], &mut line, &mut next, &mut diffs[d]);
                layers.push(next);
            } else if i == SCALES + 1 {
                blur(&layers[SCALES - 1], w, h, &kernels[i - 1], &mut line, &mut base, &mut diffs[d]);
            } else {
                blur(&base, w, h, &kernels[i - 1], &mut line, &mut [], &mut diffs[d]);
            }
            if i >= 3 && w >= 12 && h >= 12 {
                find_extrema(&diffs[(d + 1) % 3], &diffs[(d + 2) % 3], &diffs[d], w, h, octave as u32, i as u32 - 2, found);
            }
        }
        if octave + 1 < count {
            base = half_size(&layers[SCALES - 1], w, h);
        }
        octaves.push(Octave { w, h, layers });
        (w, h) = ((w / 2).max(1), (h / 2).max(1));
    }
    octaves
}

fn extract(rgba: &[u8], width: usize, height: usize, keypoints: &mut [f32], scores: &mut [f32], descriptors: &mut [f32], rgb: &mut [u8]) -> usize {
    if scores.is_empty() {
        return 0;
    }
    let mut found = vec![];
    let octaves = scale_space(rgba, width, height, &mut found);
    let chosen = choose(found, width, height, scores.len());
    let scales: Vec<_> = (1..=SCALES).map(|i| Scale::new(sigma_of(i))).collect();
    let mut scratch = Scratch::new();
    let mut n = 0;
    for c in chosen {
        let (octave, layer) = (&octaves[c.octave as usize], c.scale as usize - 1);
        let scale = &scales[layer];
        scratch.look(&octave.layers[layer], octave.w, octave.h, c.x.round() as usize, c.y.round() as usize, scale.far);
        let direction = scratch.direction(scale);
        if !scratch.describe(scale, direction, &mut descriptors[n * DESCRIPTOR..(n + 1) * DESCRIPTOR]) {
            continue;
        }
        let s = (1u32 << c.octave) as f32;
        let (x, y) = ((c.x * s).clamp(0.0, (width - 1) as f32), (c.y * s).clamp(0.0, (height - 1) as f32));
        keypoints[n * 2] = x + 0.5;
        keypoints[n * 2 + 1] = y + 0.5;
        scores[n] = c.response;
        let pixel = (y.round() as usize * width + x.round() as usize) * 4;
        rgb[n * 3..n * 3 + 3].copy_from_slice(&rgba[pixel..pixel + 3]);
        n += 1;
    }
    n
}

// ---- match.blood ----

const UNIT: f32 = 16384.0;
const ROWS: usize = 4;

fn rounded(v: &[f32]) -> Option<(Vec<i16>, i64)> {
    let mut values = vec![0i16; v.len()];
    let mut weight = 0;
    for (from, to) in v.chunks_exact(DESCRIPTOR).zip(values.chunks_exact_mut(DESCRIPTOR)) {
        let mut sum = 0;
        for (x, q) in from.iter().zip(to) {
            let x = x * UNIT;
            if !(x.abs() < 23000.0) {
                return None;
            }
            let r = (if x < 0.0 { x - 0.5 } else { x + 0.5 }) as i32;
            *q = r as i16;
            sum += r.abs() as i64;
        }
        weight = weight.max(sum);
    }
    Some((values, weight))
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let (mut lo, mut hi) = (F8::splat(0.0), F8::splat(0.0));
    for i in 0..DESCRIPTOR / 16 {
        lo = lo + F8::load(a, i * 16) * F8::load(b, i * 16);
        hi = hi + F8::load(a, i * 16 + 8) * F8::load(b, i * 16 + 8);
    }
    hi.array().iter().fold(lo.sum(), |sum, x| sum + x)
}

fn bar(dot: f32, slack: i64) -> i32 {
    if dot < -3.0 { i32::MIN } else { ((dot as f64 * UNIT as f64 * UNIT as f64).floor() as i64 - slack) as i32 }
}

struct Nearest {
    score: Vec<f32>,
    partner: Vec<u32>,
    bar: Vec<i32>,
}

#[derive(Clone, Copy)]
struct Best {
    first: f32,
    second: f32,
    partner: u32,
    bar: i32,
}

#[inline(always)]
fn load_i16(xs: &[i16], at: usize) -> v128 {
    let xs: &[i16; 8] = xs[at..at + 8].try_into().unwrap();
    unsafe { v128_load(xs.as_ptr().cast()) }
}

fn compare_rows(a: &[f32], b: &[f32], qa: &[i16], qb: &[i16], start: usize, skip: usize, slack: i64, near: &mut Nearest, best: &mut [Best; ROWS]) {
    let mut rows = [0i16; 512];
    for k in 0..DESCRIPTOR / 8 {
        for r in 0..ROWS {
            rows[(k * ROWS + r) * 8..][..8].copy_from_slice(&qa[r * DESCRIPTOR + k * 8..][..8]);
        }
    }
    best[..skip].iter_mut().for_each(|b| b.bar = i32::MAX);
    let bars_of = |best: &[Best; ROWS]| i32x4(best[0].bar, best[1].bar, best[2].bar, best[3].bar);
    let mut bars = bars_of(best);
    for (j, column) in qb.chunks_exact(DESCRIPTOR).enumerate() {
        let mut s = [i32x4_splat(0); ROWS];
        macro_rules! add { ($($k:literal)*) => { $(
            let v = load_i16(column, $k * 8);
            s[0] = i32x4_add(s[0], i32x4_dot_i16x8(load_i16(&rows, $k * 32), v));
            s[1] = i32x4_add(s[1], i32x4_dot_i16x8(load_i16(&rows, $k * 32 + 8), v));
            s[2] = i32x4_add(s[2], i32x4_dot_i16x8(load_i16(&rows, $k * 32 + 16), v));
            s[3] = i32x4_add(s[3], i32x4_dot_i16x8(load_i16(&rows, $k * 32 + 24), v));
        )* } }
        add!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
        let (lo01, hi01) = (i32x4_shuffle::<0, 4, 1, 5>(s[0], s[1]), i32x4_shuffle::<2, 6, 3, 7>(s[0], s[1]));
        let (lo23, hi23) = (i32x4_shuffle::<0, 4, 1, 5>(s[2], s[3]), i32x4_shuffle::<2, 6, 3, 7>(s[2], s[3]));
        let (x, y) = (i32x4_add(lo01, hi01), i32x4_add(lo23, hi23));
        let products = i32x4_add(i64x2_shuffle::<0, 2>(x, y), i64x2_shuffle::<1, 3>(x, y));
        let open = i32x4_bitmask(v128_or(i32x4_ge(products, bars), i32x4_ge(products, i32x4_splat(near.bar[j]))));
        if open == 0 {
            continue;
        }
        for r in skip..ROWS {
            if (open >> r) & 1 == 1 {
                let i = start + r;
                let score = dot(&a[i * DESCRIPTOR..(i + 1) * DESCRIPTOR], &b[j * DESCRIPTOR..(j + 1) * DESCRIPTOR]);
                if score > near.score[j] {
                    (near.score[j], near.partner[j], near.bar[j]) = (score, i as u32, bar(score, slack));
                }
                let b = &mut best[r];
                if score > b.first {
                    *b = Best { first: score, second: b.first, partner: j as u32, bar: bar(b.first, slack) };
                } else if score > b.second {
                    (b.second, b.bar) = (score, bar(score, slack));
                }
            }
        }
        bars = bars_of(best);
    }
}

fn match_descriptors(a: &[f32], b: &[f32], ratio: f32, out: &mut [u32]) -> Option<usize> {
    let (na, nb) = (a.len() / DESCRIPTOR, b.len() / DESCRIPTOR);
    if na < 4 || nb < 4 {
        return Some(0);
    }
    let ((qa, wa), (qb, wb)) = (rounded(a)?, rounded(b)?);
    let slack = (wa + wb) / 2 + 64 + 16384;
    let distance = |dot: f32| (2.0 - 2.0 * dot).max(0.0).sqrt();
    let mut near = Nearest { score: vec![f32::NEG_INFINITY; nb], partner: vec![0; nb], bar: vec![i32::MIN; nb] };
    let (mut n, mut from) = (0, 0);
    while from < na {
        let start = from.min(na - ROWS);
        let mut best = [Best { first: f32::NEG_INFINITY, second: f32::NEG_INFINITY, partner: 0, bar: i32::MIN }; ROWS];
        compare_rows(a, b, &qa[start * DESCRIPTOR..(start + ROWS) * DESCRIPTOR], &qb, start, from - start, slack, &mut near, &mut best);
        for (r, best) in best.iter().enumerate().skip(from - start) {
            if distance(best.first) < ratio * distance(best.second) {
                (out[n * 2], out[n * 2 + 1]) = ((start + r) as u32, best.partner);
                n += 1;
            }
        }
        from = start + ROWS;
    }
    let mut kept = 0;
    for i in 0..n {
        let (x, y) = (out[i * 2], out[i * 2 + 1]);
        if near.partner[y as usize] == x {
            (out[kept * 2], out[kept * 2 + 1]) = (x, y);
            kept += 1;
        }
    }
    Some(kept)
}

// ---- exports.blood ----

#[unsafe(no_mangle)]
pub unsafe extern "C" fn blood_alloc(size: usize, align: usize) -> *mut u8 {
    unsafe { alloc(Layout::from_size_align_unchecked(size, align)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn blood_free(ptr: *mut u8, size: usize) {
    unsafe { dealloc(ptr, Layout::from_size_align_unchecked(size, 16)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sift_extract(
    rgba: *const u8, rgba_len: usize, width: u32, height: u32,
    keypoints: *mut f32, keypoints_len: usize, scores: *mut f32, limit: usize,
    descriptors: *mut f32, descriptors_len: usize, rgb: *mut u8, rgb_len: usize,
) -> i32 {
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 || rgba_len != w * h * 4 || keypoints_len < limit * 2 || descriptors_len < limit * DESCRIPTOR || rgb_len < limit * 3 {
        return -1;
    }
    use std::slice::{from_raw_parts, from_raw_parts_mut};
    unsafe {
        extract(from_raw_parts(rgba, rgba_len), w, h, from_raw_parts_mut(keypoints, keypoints_len), from_raw_parts_mut(scores, limit),
            from_raw_parts_mut(descriptors, descriptors_len), from_raw_parts_mut(rgb, rgb_len)) as i32
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sift_match(a: *const f32, a_len: usize, b: *const f32, b_len: usize, ratio: f32, out: *mut u32, out_len: usize) -> i32 {
    if out_len < a_len / DESCRIPTOR * 2 {
        return -1;
    }
    use std::slice::{from_raw_parts, from_raw_parts_mut};
    let (a, b, out) = unsafe { (from_raw_parts(a, a_len), from_raw_parts(b, b_len), from_raw_parts_mut(out, out_len)) };
    match_descriptors(a, b, ratio, out).map_or(-1, |n| n as i32)
}
