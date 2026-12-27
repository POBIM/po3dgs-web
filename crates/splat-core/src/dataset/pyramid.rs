//! Downscaled copies of the training views for a coarse-to-fine resolution
//! schedule. The camera is shared because intrinsics are stored as field of
//! view and a normalised principal point.
use super::{
    manifest::View,
    mask::{MASK_SKY, window_mask},
};
use anyhow::{Result, ensure};
use burn::tensor::TensorData;

/// What part of `from` source pixels each of `to` pixels covers: the first source pixel, and the share
/// of every one from there. All shares are 1 when `to` divides `from`.
fn spans(from: usize, to: usize) -> Vec<(usize, Vec<f32>)> {
    (0..to)
        .map(|i| {
            // In parts of a source pixel, `to` to each, so that the edges are exact.
            let (start, end) = (i * from, (i + 1) * from);
            let first = start / to;
            let shares = (first..end.div_ceil(to)).map(|s| (((s + 1) * to).min(end) - (s * to).max(start)) as f32 / to as f32);
            (first, shares.collect())
        })
        .collect()
}

/// Copy of `view` at `1/factor` of its size, each side rounded to whole pixels. RGB is the mean of
/// the area a pixel covers, so it lines up with the source to the edges. A pixel is kept only when
/// every source pixel it touches is kept (`>= 128`), sky when every one is sky (`64`), and ignored
/// (`0`) otherwise; the SSIM window rule is re-derived at the new size so mask semantics match full
/// resolution.
pub fn downscale(view: &View, factor: u32) -> Result<View> {
    ensure!(factor >= 1, "downscale factor must be positive");
    let (w, h) = (view.width as usize, view.height as usize);
    let size = |side: usize| ((side + factor as usize / 2) / factor as usize).max(1);
    let (nw, nh) = (size(w), size(h));
    let packed = view.packed_data()?;
    let src = packed.as_slice::<i32>().map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let columns = spans(w, nw);
    let share = (nw * nh) as f32 / (w * h) as f32;
    let mut rgb = Vec::with_capacity(nw * nh);
    let mut keep = Vec::with_capacity(nw * nh);
    // Of one row: the sums, whether all is kept, and whether all is sky.
    let mut row = vec![([0f32; 3], true, true); nw];
    for (first, shares) in spans(h, nh) {
        row.fill(([0.; 3], true, true));
        for (sy, down) in (first..).zip(shares) {
            let line = &src[sy * w..(sy + 1) * w];
            for ((sum, all_keep, all_sky), (first, shares)) in row.iter_mut().zip(&columns) {
                for (&p, across) in line[*first..].iter().zip(shares) {
                    let [r, g, b, a] = p.to_le_bytes();
                    let part = down * across;
                    sum[0] += f32::from(r) * part;
                    sum[1] += f32::from(g) * part;
                    sum[2] += f32::from(b) * part;
                    *all_keep &= a >= 128;
                    *all_sky &= a == MASK_SKY;
                }
            }
        }
        for (sum, all_keep, all_sky) in &row {
            rgb.push(sum.map(|s| (s * share + 0.5) as u8));
            keep.push(if *all_keep {
                255u8
            } else if *all_sky {
                MASK_SKY
            } else {
                0
            });
        }
    }
    let alpha = if view.masked { window_mask(&keep, nw, nh)? } else { vec![255; nw * nh] };
    let (mut valid_l1, mut valid_ssim) = (0u64, 0u64);
    let mut has_sky = false;
    let pixels: Vec<i32> = rgb
        .iter()
        .zip(&alpha)
        .map(|(p, &a)| {
            valid_l1 += u64::from(a >= 128);
            valid_ssim += u64::from(a == 255);
            has_sky |= a == MASK_SKY;
            i32::from_le_bytes([p[0], p[1], p[2], a])
        })
        .collect();
    ensure!(valid_l1 > 0, "{} has no kept pixels at 1/{factor}", view.name);
    let area = (nw * nh) as f32;
    Ok(View {
        name: view.name.clone(),
        camera: view.camera,
        width: nw as u32,
        height: nh as u32,
        pairs: super::manifest::kept_pairs(&pixels, nw),
        packed: TensorData::new(pixels, [nh, nw]),
        disk: None,
        masked: view.masked && valid_l1 < (nw * nh) as u64,
        has_sky: view.masked && has_sky,
        l1_norm: area / valid_l1 as f32,
        ssim_norm: if valid_ssim == 0 { 0. } else { area / valid_ssim as f32 },
        patch: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_average_colour_and_drop_partially_ignored_blocks() {
        let mut px = vec![i32::from_le_bytes([10, 20, 30, 255]); 64];
        px[0] = i32::from_le_bytes([30, 40, 50, 0]);
        let view = View {
            name: "v".into(),
            camera: Default::default(),
            width: 8,
            height: 8,
            packed: TensorData::new(px, [8, 8]),
            disk: None,
            masked: true,
            has_sky: false,
            l1_norm: 1.,
            ssim_norm: 1.,
            pairs: 0.,
            patch: None,
        };
        let half = downscale(&view, 2).unwrap();
        assert_eq!((half.width, half.height), (4, 4));
        let out = half.packed.as_slice::<i32>().unwrap();
        let first = (out[0] as u32).to_le_bytes();
        assert_eq!(&first[..3], &[15, 25, 35]);
        assert_eq!(first[3], 0, "a block with an ignored pixel is ignored");
        assert_eq!((out[15] as u32) >> 24, 128, "SSIM window still touches the ignored block");
        assert!(half.masked);
        assert!(!half.has_sky);
    }

    /// A ramp stays the same ramp, seen from the middle of each larger pixel: nothing moves.
    #[test]
    fn sides_that_do_not_divide_keep_the_picture_in_place() {
        for (w, h, factor) in [(67usize, 45usize, 4u32), (66, 47, 4), (65, 43, 2), (64, 48, 4), (5, 3, 4)] {
            // Whole numbers in the middle of the source's pixels.
            let ramp = |x: f32, y: f32| [(x - 0.5) * 3., (y - 0.5) * 5., 201. - x - y];
            let pixels = (0..w * h).map(|i| {
                let [r, g, b] = ramp((i % w) as f32 + 0.5, (i / w) as f32 + 0.5).map(|v| v as u8);
                i32::from_le_bytes([r, g, b, 255])
            });
            let view = View::new("v".into(), Default::default(), w as u32, h as u32, pixels.collect(), false).unwrap();
            let small = downscale(&view, factor).unwrap();
            let (nw, nh) = (small.width as usize, small.height as usize);
            assert!((nw as f32 - w as f32 / factor as f32).abs() <= 0.5 && (nh as f32 - h as f32 / factor as f32).abs() <= 0.5);
            assert_eq!((small.camera, small.masked, small.l1_norm), (view.camera, false, 1.));
            for (i, p) in small.packed.as_slice::<i32>().unwrap().iter().enumerate() {
                let want = ramp(((i % nw) as f32 + 0.5) * w as f32 / nw as f32, ((i / nw) as f32 + 0.5) * h as f32 / nh as f32);
                for (got, want) in p.to_le_bytes().into_iter().zip(want) {
                    // Rounding, and a little because a pixel of the source has one colour, not a ramp's.
                    assert!((f32::from(got) - want).abs() <= 0.6, "{w}x{h}/{factor} at {i}: {got} for {want}");
                }
            }
        }
    }

    #[test]
    fn downscale_preserves_pure_sky_blocks_and_ignores_sky_keep_boundary() {
        let mut px = vec![i32::from_le_bytes([10, 20, 30, 255]); 64];
        // Rows 0..2 are pure sky (64); row 2 has sky only on x=0..2 so block (0,1) mixes sky+keep.
        for y in 0..2 {
            for x in 0..8 {
                px[y * 8 + x] = i32::from_le_bytes([100, 150, 250, MASK_SKY]);
            }
        }
        px[2 * 8] = i32::from_le_bytes([100, 150, 250, MASK_SKY]);
        let view = View {
            name: "sky".into(),
            camera: Default::default(),
            width: 8,
            height: 8,
            packed: TensorData::new(px, [8, 8]),
            disk: None,
            masked: true,
            has_sky: true,
            l1_norm: 1.,
            ssim_norm: 1.,
            pairs: 0.,
            patch: None,
        };
        let half = downscale(&view, 2).unwrap();
        let out = half.packed.as_slice::<i32>().unwrap();
        assert!(half.has_sky);
        assert_eq!((out[0] as u32) >> 24, MASK_SKY as u32, "pure sky block stays sky");
        assert_eq!((out[4] as u32) >> 24, 0, "mixed sky+keep block becomes ignore");
        assert_eq!((out[15] as u32) >> 24, 128, "keep block near sky is L1-only");
    }
}
