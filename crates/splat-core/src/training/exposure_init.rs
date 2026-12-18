//! Exposure before training (exposure version 3): how bright each photo is relative to
//! the others, read off the photos themselves.
//!
//! A sparse point is the same piece of surface in every image that saw it. With
//! `log2(luma)` of point `j` in image `i` modelled as `ev_i + albedo_j`, the `ev_i`
//! are the per-image exposure rows the trainer would otherwise have to learn from
//! zero, in the same space it applies them (a gain on the encoded image). Learning
//! them late lets the splats absorb the difference first, as view-dependent colour
//! and extra geometry wherever one surface is seen under two exposures.
use crate::dataset::View;
use anyhow::Result;
use rayon::prelude::*;

/// Side of the averaging window around an observation, in pixels.
const WINDOW: i64 = 7;
/// Encoded luma below this is noise-dominated; a channel at or above `CLIPPED` has lost its value.
const DARK: f32 = 0.02;
const CLIPPED: u32 = 250;
/// An image needs this many usable observations, a point this many images.
const MIN_OBSERVATIONS: usize = 50;
const MIN_VIEWS: usize = 3;

pub(crate) struct Estimate {
    /// Per view, zero mean over the estimated views; `None` where the image had too
    /// few usable observations.
    pub ev: Vec<Option<f32>>,
    pub observations: usize,
    pub points: usize,
}

/// `log2` of the mean encoded luma around each observation, as `(point id, value)`.
/// Observations whose window leaves the image, touches an ignored pixel or holds a
/// clipped or dark value are dropped.
fn sample(packed: &[i32], width: usize, height: usize, seen: &[(f32, f32, u64)]) -> Vec<(u64, f32)> {
    let half = WINDOW / 2;
    seen.iter().filter_map(|&(x, y, id)| {
        let (cx, cy) = (x.floor() as i64, y.floor() as i64);
        if cx < half || cy < half || cx + half >= width as i64 || cy + half >= height as i64 { return None; }
        let mut sum = 0f32;
        for row in cy - half..=cy + half {
            for p in &packed[row as usize * width + (cx - half) as usize..=row as usize * width + (cx + half) as usize] {
                let p = *p as u32;
                let (r, g, b) = (p & 255, (p >> 8) & 255, (p >> 16) & 255);
                if p >> 24 != 255 || r.max(g).max(b) >= CLIPPED { return None; }
                sum += 0.2126 * r as f32 + 0.7152 * g as f32 + 0.0722 * b as f32;
            }
        }
        let luma = sum / (255. * (WINDOW * WINDOW) as f32);
        (luma >= DARK).then(|| (id, luma.log2()))
    }).collect()
}

/// Alternates the point albedos (means) and the image exposures (medians, so glossy
/// or moved points do not pull an image).
fn solve(samples: &[Vec<(u64, f32)>]) -> Estimate {
    let mut count = std::collections::HashMap::<u64, u32>::new();
    for view in samples {
        for (id, _) in view { *count.entry(*id).or_default() += 1; }
    }
    let mut index = std::collections::HashMap::<u64, u32>::new();
    for (id, n) in count {
        if n as usize >= MIN_VIEWS { let next = index.len() as u32; index.insert(id, next); }
    }
    let used: Vec<Vec<(u32, f32)>> = samples.iter()
        .map(|view| view.iter().filter_map(|(id, v)| index.get(id).map(|j| (*j, *v))).collect::<Vec<_>>())
        .map(|view| if view.len() >= MIN_OBSERVATIONS { view } else { Vec::new() })
        .collect();
    let mut ev = vec![0f32; samples.len()];
    let mut albedo = vec![0f32; index.len()];
    for _ in 0..30 {
        let (mut sum, mut n) = (vec![0f64; index.len()], vec![0u32; index.len()]);
        for (i, view) in used.iter().enumerate() {
            for &(j, v) in view { sum[j as usize] += (v - ev[i]) as f64; n[j as usize] += 1; }
        }
        for j in 0..albedo.len() { albedo[j] = if n[j] > 0 { (sum[j] / n[j] as f64) as f32 } else { 0. }; }
        ev = used.par_iter().map(|view| {
            if view.is_empty() { return 0.; }
            let mut residual: Vec<f32> = view.iter().map(|&(j, v)| v - albedo[j as usize]).collect();
            let middle = residual.len() / 2;
            *residual.select_nth_unstable_by(middle, f32::total_cmp).1
        }).collect();
        let estimated = used.iter().filter(|v| !v.is_empty()).count().max(1);
        let mean = ev.iter().sum::<f32>() / estimated as f32;
        for (e, view) in ev.iter_mut().zip(&used) { if !view.is_empty() { *e -= mean; } }
    }
    Estimate {
        ev: ev.iter().zip(&used).map(|(e, view)| (!view.is_empty()).then_some(*e)).collect(),
        observations: used.iter().map(Vec::len).sum(),
        points: index.len(),
    }
}

/// Exposure of every view, from the sparse observations of each image.
pub(crate) fn estimate(seen: &crate::dataset::Observations, views: &[View]) -> Result<Estimate> {
    let samples = views.par_iter().map(|view| {
        let Some(seen) = seen.get(&view.name) else { return Ok(Vec::new()) };
        let packed = view.packed_data()?;
        let pixels = packed.as_slice::<i32>().map_err(|e| anyhow::anyhow!("{e:?}"))?;
        Ok(sample(pixels, view.width as usize, view.height as usize, seen))
    }).collect::<Result<Vec<_>>>()?;
    Ok(solve(&samples))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngExt, SeedableRng};

    #[test]
    fn solve_recovers_exposures_despite_outliers_and_skips_thin_images() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(5);
        let truth = [0.9f32, -0.4, 0.1, -0.7, 0.3, -0.2];
        let albedo: Vec<f32> = (0..600).map(|_| rng.random_range(-4.0..-0.5)).collect();
        let mut samples: Vec<Vec<(u64, f32)>> = Vec::new();
        for ev in truth {
            let mut view = Vec::new();
            for (j, a) in albedo.iter().enumerate() {
                if !rng.random_bool(0.7) { continue; }
                // One observation in five is a highlight or a moved object.
                let stray = if rng.random_bool(0.2) { rng.random_range(0.5..2.0) } else { rng.random_range(-0.02..0.02) };
                view.push((1000 + j as u64, a + ev + stray));
            }
            samples.push(view);
        }
        // Too few observations, and observations of points nobody else saw.
        samples.push(vec![(1000, 0.), (1001, 0.)]);
        samples.push((0..200).map(|j| (9000 + j, 1.)).collect());
        let estimate = solve(&samples);
        let mean = truth.iter().sum::<f32>() / truth.len() as f32;
        for (got, want) in estimate.ev.iter().zip(truth) {
            assert!((got.unwrap() - (want - mean)).abs() < 0.03, "{got:?} vs {}", want - mean);
        }
        assert_eq!(&estimate.ev[6..], &[None, None]);
        assert!(estimate.points <= 600 && estimate.observations > 2000);
    }

    #[test]
    fn sample_averages_the_window_and_rejects_masked_clipped_dark_and_border() {
        let (w, h) = (40usize, 30usize);
        let pixel = |v: u8, a: u8| i32::from_le_bytes([v, v, v, a]);
        let mut packed = vec![pixel(128, 255); w * h];
        packed[10 * w + 30] = pixel(128, 254);  // beside a mask edge
        packed[20 * w + 10] = pixel(252, 255);  // clipped
        for y in 22..29 { for x in 22..29 { packed[y * w + x] = pixel(2, 255); } }  // dark
        let seen = [(20.4, 15.6, 1), (30.5, 10.5, 2), (11.0, 21.0, 3), (25.5, 25.5, 4), (2.0, 15.0, 5), (20.0, 28.0, 6)];
        let got = sample(&packed, w, h, &seen);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].0, 1);
        assert!((got[0].1 - (128f32 / 255.).log2()).abs() < 1e-5);
    }
}
