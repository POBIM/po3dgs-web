use anyhow::{Result, ensure};

/// Mask value marking sky / empty space in both input mask PNGs and packed RGBA pixels:
/// zero RGB loss, excluded from SSIM/PSNR/growth, and supervised toward transparent (`pred.a -> 0`).
pub const MASK_SKY: u8 = 64;

// Summed-area table: each pixel is visited O(1), irrespective of SSIM radius.
// Input mask convention: >= 254 keep, 64 sky (empty space), other < 254 ignore (objects / lens rim).
// Output packed alpha convention: 0 ignore, 64 sky, 128 keep (L1-only border), 255 keep (L1 + SSIM).
pub fn window_mask(m: &[u8], w: usize, h: usize) -> Result<Vec<u8>> {
    ensure!(m.len() == w * h, "Mask length mismatch");
    let stride = w + 1;
    let mut sums = vec![0u32; stride * (h + 1)];
    for y in 0..h {
        let mut row = 0;
        for x in 0..w {
            row += u32::from(m[y * w + x] < 254);
            sums[(y + 1) * stride + x + 1] = sums[y * stride + x + 1] + row;
        }
    }
    Ok((0..w * h)
        .map(|i| {
            if m[i] == MASK_SKY {
                return MASK_SKY;
            }
            if m[i] < 254 {
                return 0;
            }
            let x = i % w;
            let y = i / w;
            let x0 = x.saturating_sub(5);
            let y0 = y.saturating_sub(5);
            let x1 = (x + 6).min(w);
            let y1 = (y + 6).min(h);
            let ignored = sums[y1 * stride + x1] + sums[y0 * stride + x0]
                - sums[y0 * stride + x1]
                - sums[y1 * stride + x0];
            if ignored == 0 { 255 } else { 128 }
        })
        .collect())
}

/// Conservative raster support of the masked image loss. Uses packed loss masks,
/// so SSIM (255), L1-only border (128), and empty-sky (64) pixels keep their tiles alive,
/// while all-ignore (0) tiles (e.g. outside a fisheye lens disc) are skipped.
pub fn active_render_tiles(packed: &[i32], w: usize, h: usize) -> Result<Vec<i32>> {
    ensure!(
        w > 0 && h > 0 && w.checked_mul(h) == Some(packed.len()),
        "Invalid mask dimensions"
    );
    let tile = crate::rendering::shaders::helpers::TILE_WIDTH as usize;
    let halo = crate::gpu::kernels::loss::HALO as usize;
    let tw = w.div_ceil(tile);
    let th = h.div_ceil(tile);
    Ok((0..tw * th)
        .map(|i| {
            let (tx, ty) = (i % tw, i / tw);
            let x0 = (tx * tile).saturating_sub(halo);
            let y0 = (ty * tile).saturating_sub(halo);
            let x1 = ((tx + 1) * tile + halo).min(w);
            let y1 = ((ty + 1) * tile + halo).min(h);
            i32::from((y0..y1).any(|y| {
                packed[y * w + x0..y * w + x1]
                    .iter()
                    .any(|p| (*p as u32 >> 24) != 0)
            }))
        })
        .collect())
}

#[cfg(test)]
mod tile_tests {
    use super::*;
    #[test]
    fn render_tiles_keep_halo_l1_borders_and_reject_bad_shapes() {
        let (w, h) = (67, 49);
        let mut p = vec![0; w * h];
        assert!(
            active_render_tiles(&p, w, h)
                .unwrap()
                .iter()
                .all(|v| *v == 0)
        );
        p[20 * w + 17] = i32::from_le_bytes([0, 0, 0, 255]);
        let t = active_render_tiles(&p, w, h).unwrap();
        assert_eq!(t[5], 1); // left tile receives a neighboring SSIM window
        assert_eq!(t[6], 1);
        assert_eq!(t[9], 0);
        p[(h - 1) * w + w - 1] = i32::from_le_bytes([0, 0, 0, 128]);
        assert_eq!(*active_render_tiles(&p, w, h).unwrap().last().unwrap(), 1);
        p.fill(-1);
        assert!(
            active_render_tiles(&p, w, h)
                .unwrap()
                .iter()
                .all(|v| *v == 1)
        );
        assert!(active_render_tiles(&[], 0, 0).is_err());
        assert!(active_render_tiles(&p, w + 1, h).is_err());
    }

    #[test]
    fn window_mask_preserves_sky_blocks_ssim_halo_and_activates_sky_tiles() {
        let (w, h) = (32, 32);
        let mut raw = vec![255u8; w * h];
        // Top band: sky (64); bottom-right corner: ignore (0).
        for y in 0..8 {
            raw[y * w..y * w + w].fill(MASK_SKY);
        }
        raw[(h - 1) * w + (w - 1)] = 0;
        let win = window_mask(&raw, w, h).unwrap();
        assert_eq!(win[0], MASK_SKY, "sky pixel keeps MASK_SKY");
        assert_eq!(win[8 * w + 10], 128, "keep pixel within 5px of sky is L1-only");
        assert_eq!(win[12 * w + 10], 128, "keep pixel 5px below sky is L1-only");
        assert_eq!(win[13 * w + 10], 255, "keep pixel >=6px from sky/ignore gets SSIM");
        assert_eq!(win[(h - 1) * w + (w - 1)], 0, "ignore stays 0");
        // A tile with only sky pixels is active so empty-sky opacity loss can clear floaters.
        let mut sky_only = vec![0i32; w * h];
        sky_only[2 * w + 2] = i32::from_le_bytes([0, 0, 0, MASK_SKY]);
        let tiles = active_render_tiles(&sky_only, w, h).unwrap();
        assert_eq!(tiles[0], 1);
        assert_eq!(tiles[3], 0);
    }
}
