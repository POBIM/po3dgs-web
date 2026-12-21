//! Downscaled copies of the training views for a coarse-to-fine resolution
//! schedule. Built once at load; the camera is shared because intrinsics are
//! stored as field of view and a normalised principal point.
use super::{
    manifest::View,
    mask::{MASK_SKY, window_mask},
};
use anyhow::{Result, ensure};
use burn::tensor::TensorData;

/// `factor`× box-downscaled copy of `view`. RGB is the block mean. A block is
/// kept only when every source pixel is kept (`>= 128`), sky when every source
/// pixel is sky (`64`), and ignored (`0`) otherwise; the SSIM window rule is
/// re-derived at the new size so mask semantics match full resolution.
pub fn downscale(view: &View, factor: u32) -> Result<View> {
    ensure!(factor >= 1, "downscale factor must be positive");
    let (w, h) = (view.width as usize, view.height as usize);
    let k = factor as usize;
    ensure!(w % k == 0 && h % k == 0, "{} is {w}x{h}, not divisible by {k}", view.name);
    let packed = view.packed_data()?;
    let src = packed.as_slice::<i32>().map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let (nw, nh) = (w / k, h / k);
    let mut rgb = Vec::with_capacity(nw * nh);
    let mut keep = Vec::with_capacity(nw * nh);
    for y in 0..nh {
        for x in 0..nw {
            let mut sum = [0u32; 3];
            let mut all_keep = true;
            let mut all_sky = true;
            for sy in y * k..(y + 1) * k {
                for &p in &src[sy * w + x * k..sy * w + (x + 1) * k] {
                    let p = p as u32;
                    let a = (p >> 24) as u8;
                    for (c, s) in sum.iter_mut().enumerate() {
                        *s += (p >> (8 * c)) & 255;
                    }
                    all_keep &= a >= 128;
                    all_sky &= a == MASK_SKY;
                }
            }
            let n = (k * k) as u32;
            rgb.push(sum.map(|s| ((s + n / 2) / n) as u8));
            keep.push(if all_keep {
                255u8
            } else if all_sky {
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
        assert!(downscale(&view, 3).is_err());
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
