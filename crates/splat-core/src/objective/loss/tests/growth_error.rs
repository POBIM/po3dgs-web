// SPDX-License-Identifier: Apache-2.0
//! Growth error map: a CPU reference of the kernel plus the normalisation.
//! The CPU tests pin the definition; the GPU test checks the kernel against it.

use crate::objective::loss::{ImageLossConfig, growth_error_map};
use burn::tensor::{Device, Int, Tensor, TensorData};

const C2: f32 = 0.03 * 0.03;

fn taps() -> [f32; 11] {
    let mut w: [f32; 11] = std::array::from_fn(|i| (-((i as f32 - 5.0).powi(2)) / (2.0 * 1.5 * 1.5)).exp());
    let sum: f32 = w.iter().sum();
    w.iter_mut().for_each(|v| *v /= sum);
    w
}

/// Reference map. `pred` is `[H, W, 3]`, `gt` `[H, W, 4]`, both in [0, 1];
/// the window is zero-padded like the kernel's halo.
fn reference(pred: &[f32], gt: &[f32], h: usize, w: usize, window_mask: bool) -> Vec<f32> {
    let g = taps();
    let mut out = vec![0.0; h * w];
    for y in 0..h {
        for x in 0..w {
            let mut err = 0.0;
            for c in 0..3 {
                let [mut m1, mut m2, mut s11, mut s22, mut s12] = [0.0f32; 5];
                for dy in 0..11 {
                    for dx in 0..11 {
                        let (sy, sx) = (y as i64 + dy as i64 - 5, x as i64 + dx as i64 - 5);
                        if sy < 0 || sx < 0 || sy >= h as i64 || sx >= w as i64 {
                            continue;
                        }
                        let i = sy as usize * w + sx as usize;
                        let (a, b, k) = (pred[i * 3 + c], gt[i * 4 + c], g[dy] * g[dx]);
                        m1 += a * k;
                        m2 += b * k;
                        s11 += a * a * k;
                        s22 += b * b * k;
                        s12 += a * b * k;
                    }
                }
                let v1 = (s11 - m1 * m1).max(0.0);
                let v2 = (s22 - m2 * m2).max(0.0);
                let cs = (2.0 * (s12 - m1 * m2) + C2) / (v1 + v2 + C2);
                err += (1.0 - cs).max(0.0);
            }
            let alpha = gt[(y * w + x) * 4 + 3];
            out[y * w + x] = if window_mask && alpha <= 0.99 { -1.0 } else { err / 3.0 };
        }
    }
    out
}

fn pattern(h: usize, w: usize, scale: u32, offset: u32) -> Vec<u8> {
    (0..h * w * 4).map(|i| ((i as u32 * scale + offset) % 251) as u8).collect()
}

fn unit(bytes: &[u8]) -> Vec<f32> {
    bytes.iter().map(|b| *b as f32 / 255.0).collect()
}

fn rgb(rgba: &[f32]) -> Vec<f32> {
    rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect()
}

#[test]
fn identical_and_brightness_shifted_images_have_no_error() {
    let (h, w) = (12, 14);
    let gt = unit(&pattern(h, w, 11, 13)).iter().map(|v| v * 0.5 + 0.2).collect::<Vec<_>>();
    let same = reference(&rgb(&gt), &gt, h, w, false);
    assert!(same.iter().all(|v| v.abs() < 1e-4), "identical images must score zero");
    // A constant offset moves only the luminance term, which the map leaves out.
    let shifted: Vec<f32> = rgb(&gt).iter().map(|v| v + 0.1).collect();
    let shifted = reference(&shifted, &gt, h, w, false);
    let interior = (5..h - 5).flat_map(|y| (5..w - 5).map(move |x| y * w + x));
    assert!(interior.map(|i| shifted[i]).all(|v| v.abs() < 1e-3), "a brightness offset is not structural error");
    let other = reference(&rgb(&unit(&pattern(h, w, 7, 19))), &gt, h, w, false);
    assert!(other.iter().all(|v| (0.0..=2.0).contains(v)));
    assert!(other.iter().sum::<f32>() > 0.1 * (h * w) as f32);
}

#[test]
fn ignored_pixels_are_marked() {
    let (h, w) = (8, 8);
    let mut gt = unit(&pattern(h, w, 5, 1));
    for (i, p) in gt.chunks_exact_mut(4).enumerate() {
        p[3] = if i % 3 == 0 { 0.0 } else if i % 3 == 1 { 128.0 / 255.0 } else { 1.0 };
    }
    let map = reference(&rgb(&unit(&pattern(h, w, 3, 9))), &gt, h, w, true);
    for (i, v) in map.iter().enumerate() {
        assert_eq!(*v < 0.0, i % 3 != 2, "pixel {i}: only full-weight pixels carry SSIM error");
    }

}

#[tokio::test]
async fn kernel_matches_reference() {
    let device = Device::from(crate::gpu::test_helpers::test_device().await);
    let (h, w) = (37, 53); // not a multiple of the 16x16 tile
    let mut gt_bytes = pattern(h, w, 3, 9);
    for (i, p) in gt_bytes.chunks_exact_mut(4).enumerate() {
        p[3] = if i % 17 == 0 { 0 } else { 255 };
    }
    let pred = rgb(&unit(&pattern(h, w, 17, 5)));
    let packed: Vec<i32> = gt_bytes
        .chunks_exact(4)
        .map(|p| (u32::from(p[0]) | u32::from(p[1]) << 8 | u32::from(p[2]) << 16 | u32::from(p[3]) << 24) as i32)
        .collect();
    let gt = Tensor::<2, Int>::from_data(TensorData::new(packed, [h, w]), &device);
    let pred_t = Tensor::<1>::from_floats(pred.as_slice(), &device).reshape([h, w, 3]);
    let cfg = ImageLossConfig {
        detail_weight: 0.0,
        window_mask: true,
        l1_weight: 0.8,
        ssim_weight: -0.2,
        composite_bg: None,
        mask: true,
        alpha_weight: 0.0,
    };
    let map = growth_error_map(pred_t, gt, cfg);
    let got: Vec<f32> = map.into_data_async().await.unwrap().try_to_vec().unwrap();
    let want = reference(&pred, &unit(&gt_bytes), h, w, true);
    for (i, (a, b)) in got.iter().zip(&want).enumerate() {
        assert!((a - b).abs() < 2e-3, "pixel {i}: kernel {a} vs reference {b}");
    }
}

#[tokio::test]
async fn edge_weight_emphasizes_gt_edges_without_mask_borders() {
    use crate::objective::loss::growth_error_map_with_edges;
    let d: Device = crate::gpu::test_helpers::test_device().await.into();
    let (h,w) = (16,16);
    let mut packed: Vec<i32> = (0..h*w).map(|i| if i%w<8 {0xff000000u32 as i32} else {-1}).collect();
    let prediction = Tensor::ones([h,w,3], &d) * 0.25;
    let cfg = ImageLossConfig {detail_weight:0.,alpha_weight:0.,l1_weight:0.8,ssim_weight:-0.2,composite_bg:None,mask:true,window_mask:true};
    let maps = async |values: Vec<i32>| {
        let gt = Tensor::from_data(TensorData::new(values,[h,w]), &d);
        let read = async |t: Tensor<2>| t.into_data_async().await.unwrap().try_into_vec::<f32>().unwrap();
        (read(growth_error_map(prediction.clone(),gt.clone(),cfg)).await,
         read(growth_error_map_with_edges(prediction.clone(),gt,cfg,1.)).await)
    };
    let (base,edge) = maps(packed.clone()).await;
    assert!((edge[8*w+7]/base[8*w+7]-2.).abs() < 1e-5);
    assert_eq!(edge[8*w+3],base[8*w+3]);
    for y in 0..h { packed[y*w+8] = 0; }
    let (base,edge) = maps(packed).await;
    assert_eq!(edge[8*w+7],base[8*w+7]);
    assert_eq!(edge[8*w+8],-1.);
}
