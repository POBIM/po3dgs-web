//! Held-out evaluation (`--holdout-every`): views the trainer never samples, scored
//! after the last step. Training views fit themselves, floaters included; only views
//! kept out say whether a refinement rule helps a new viewpoint.
use crate::{dataset::View, rendering::{Splats, TextureMode, render_splats}};
use anyhow::Result;
use serde_json::json;

/// Moves every `every`th view (from the middle of each block) out of `views`.
pub(crate) fn split(views: &mut Vec<View>, every: u32) -> Vec<View> {
    if every < 2 { return Vec::new(); }
    let every = every as usize;
    let (held, kept): (Vec<_>, Vec<_>) = std::mem::take(views).into_iter().enumerate()
        .partition(|(i, _)| i % every == every / 2);
    *views = kept.into_iter().map(|(_, v)| v).collect();
    held.into_iter().map(|(_, v)| v).collect()
}

/// The render's RGB mapped per channel by the least-squares gain and offset onto the
/// photo, over kept pixels: a held-out frame has no learned exposure of its own.
fn aligned(rgb: &[f32], truth: &[i32]) -> Vec<f32> {
    let mut out = rgb.to_vec();
    for c in 0..3 {
        let (mut n, mut sx, mut sy, mut sxx, mut sxy) = (0f64, 0f64, 0f64, 0f64, 0f64);
        for (p, &packed) in rgb.chunks_exact(3).zip(truth) {
            let packed = packed as u32;
            if (packed >> 24) < 128 { continue; }
            let (x, y) = (p[c] as f64, ((packed >> (c * 8)) & 255) as f64 / 255.);
            n += 1.; sx += x; sy += y; sxx += x * x; sxy += x * y;
        }
        let spread = n * sxx - sx * sx;
        let (gain, offset) = if n > 1. && spread > 1e-9 {
            let gain = (n * sxy - sx * sy) / spread;
            (gain, (sy - gain * sx) / n)
        } else { (1., 0.) };
        for p in out.chunks_exact_mut(3) { p[c] = (p[c] as f64 * gain + offset) as f32; }
    }
    out
}

fn psnr(rgb: &[f32], truth: &[i32]) -> Option<f64> {
    let (mut error, mut count) = (0f64, 0u64);
    for (p, &packed) in rgb.chunks_exact(3).zip(truth) {
        let packed = packed as u32;
        if (packed >> 24) < 128 {
            continue;
        }
        for c in 0..3 {
            error += (p[c] as f64 - ((packed >> (c * 8)) & 255) as f64 / 255.).powi(2);
            count += 1;
        }
    }
    (count > 0).then(|| -10. * (error / count as f64).max(1e-12).log10())
}

/// Mean SSIM of luma over 8x8 windows every 4 pixels; windows touching an ignored
/// pixel are skipped.
fn ssim(rgb: &[f32], truth: &[i32], width: usize, height: usize) -> Option<f64> {
    use rayon::prelude::*;
    let luma = |r: f32, g: f32, b: f32| 0.299 * r + 0.587 * g + 0.114 * b;
    let a: Vec<f32> = rgb.chunks_exact(3).map(|p| luma(p[0], p[1], p[2]).clamp(0., 1.)).collect();
    let b: Vec<f32> = truth.iter().map(|&p| {
        let p = p as u32;
        if (p >> 24) < 128 { f32::NAN } else { luma((p & 255) as f32, ((p >> 8) & 255) as f32, ((p >> 16) & 255) as f32) / 255. }
    }).collect();
    if width < 8 || height < 8 { return None; }
    let (sum, count) = (0..=height - 8).step_by(4).collect::<Vec<_>>().par_iter().map(|&y| {
        let (mut sum, mut count) = (0f64, 0u64);
        for x in (0..=width - 8).step_by(4) {
            let (mut ma, mut mb, mut aa, mut bb, mut ab) = (0f64, 0f64, 0f64, 0f64, 0f64);
            for row in y..y + 8 {
                for i in row * width + x..row * width + x + 8 {
                    let (p, q) = (a[i] as f64, b[i] as f64);
                    ma += p; mb += q; aa += p * p; bb += q * q; ab += p * q;
                }
            }
            if mb.is_nan() { continue; }
            let (ma, mb) = (ma / 64., mb / 64.);
            let (va, vb, cov) = (aa / 64. - ma * ma, bb / 64. - mb * mb, ab / 64. - ma * mb);
            sum += (2. * ma * mb + 1e-4) * (2. * cov + 9e-4) / ((ma * ma + mb * mb + 1e-4) * (va + vb + 9e-4));
            count += 1;
        }
        (sum, count)
    }).reduce(|| (0., 0), |a, b| (a.0 + b.0, a.1 + b.1));
    (count > 0).then(|| sum / count as f64)
}

/// Scores `views` and returns one JSON row each. `corrected` applies what the trainer
/// knows for an unseen frame (the camera's vignette).
pub(crate) async fn score(
    splats: &Splats, views: &[&View],
    mut corrected: impl FnMut(burn::tensor::Tensor<3>, &View) -> burn::tensor::Tensor<3>,
) -> Result<Vec<serde_json::Value>> {
    let mut rows = Vec::new();
    for view in views {
        let (img, _) = render_splats(splats.clone(), &view.camera, glam::uvec2(view.width, view.height),
            glam::Vec3::ZERO, None, TextureMode::Float).await;
        let pixels = corrected(img, view).into_data_async().await?.try_into_vec::<f32>().map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let rgb: Vec<f32> = pixels.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
        let packed = view.packed_data()?;
        let truth = packed.as_slice::<i32>().map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let fitted = aligned(&rgb, truth);
        rows.push(json!({"view":view.name,"psnr":psnr(&rgb, truth),
            "psnr_aligned":psnr(&fitted, truth),
            "ssim_aligned":ssim(&fitted, truth, view.width as usize, view.height as usize)}));
    }
    Ok(rows)
}

/// Scores finished `splats` on `views`, for models trained elsewhere or at another photo size.
pub async fn score_views(splats: &Splats, views: &[View]) -> Result<serde_json::Value> {
    let rows = score(splats, &views.iter().collect::<Vec<_>>(), |image, _| image).await?;
    Ok(json!({"views": rows.len(), "psnr": mean(&rows, "psnr"), "psnr_aligned": mean(&rows, "psnr_aligned"),
        "ssim_aligned": mean(&rows, "ssim_aligned"), "rows": rows}))
}

pub(crate) fn mean(rows: &[serde_json::Value], key: &str) -> Option<f64> {
    let values: Vec<f64> = rows.iter().filter_map(|r| r[key].as_f64()).collect();
    (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn alignment_undoes_gain_and_offset_and_ssim_sees_structure() {
        let (w, h) = (32usize, 24usize);
        let value = |i: usize, c: usize| (((i * 37 + c * 11) % 200) as f32 + 20.) / 255.;
        let mut truth: Vec<i32> = (0..w * h).map(|i|
            i32::from_le_bytes([0, 1, 2].map(|c| (value(i, c) * 255.).round() as u8).iter().copied().chain([255]).collect::<Vec<_>>().try_into().unwrap())).collect();
        let exact: Vec<f32> = (0..w * h).flat_map(|i| [0, 1, 2].map(|c| value(i, c))).collect();
        let shifted: Vec<f32> = exact.iter().enumerate().map(|(i, v)| v * [0.5, 0.8, 1.2][i % 3] + [0.1, 0., -0.05][i % 3]).collect();
        let psnr = |rgb: &[f32], truth: &[i32]| psnr(rgb, truth).unwrap();
        assert!(psnr(&shifted, &truth) < 25. && psnr(&aligned(&shifted, &truth), &truth) > 80.);
        assert!(ssim(&exact, &truth, w, h).unwrap() > 0.9999);
        let flat = vec![0.5; w * h * 3];
        assert!(ssim(&flat, &truth, w, h).unwrap() < 0.1);
        // Ignored pixels leave both the fit and the windows that touch them.
        truth[5] = 0;
        let mut spoiled = shifted.clone();
        spoiled[15..18].fill(9.);
        assert!(psnr(&aligned(&spoiled, &truth), &truth) > 80.);
        let masked = ssim(&exact, &truth, w, h).unwrap();
        assert!(masked > 0.9999);
    }

    #[test]
    fn split_takes_the_middle_of_each_block() {
        let view = |i: usize| View { name: i.to_string(), camera: Default::default(), width: 1, height: 1,
            packed: burn::tensor::TensorData::new(vec![0i32], [1, 1]), disk: None, masked: false, has_sky: false, l1_norm: 0., ssim_norm: 0., pairs: 0., patch: None };
        let mut views: Vec<View> = (0..20).map(view).collect();
        let held = split(&mut views, 8);
        assert_eq!(held.iter().map(|v| v.name.as_str()).collect::<Vec<_>>(), ["4", "12"]);
        assert_eq!(views.len(), 18);
        assert!(split(&mut views, 0).is_empty() && split(&mut views, 1).is_empty());
        assert_eq!(views.len(), 18);
    }
}
