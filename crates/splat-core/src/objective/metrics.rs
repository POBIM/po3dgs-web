use crate::dataset::View;
use anyhow::{Result, ensure};
use burn::tensor::{Int, Tensor, TensorData};
use std::{future::Future, pin::Pin};

/// A PSNR readback in flight; poll it between steps, await it when the value is due.
pub(crate) type PendingPsnr = Pin<Box<dyn Future<Output = Result<f64>> + Send>>;

/// Masked RGB PSNR computed on the device: `img` is the H×W×4 render, `gt` the packed
/// RGBA ground truth already uploaded for the step. Only two floats are read back, and
/// the readback is not awaited here.
pub(crate) fn psnr_on_device(img: Tensor<3>, gt: Tensor<2, Int>) -> PendingPsnr {
    let [h, w, _] = img.dims();
    let channel = |c: i32| {
        gt.clone()
            .bitwise_right_shift_scalar(8 * c)
            .bitwise_and_scalar(255)
            .float()
            .div_scalar(255.)
    };
    let truth = Tensor::stack::<3>(vec![channel(0), channel(1), channel(2)], 2);
    // Packed alpha: 0=ignore, 64=sky, 128=keep L1 border, 255=keep full.
    // Bit 7 (128) is set iff the alpha byte is >= 128 (kept pixels only).
    let keep = gt
        .bitwise_right_shift_scalar(24)
        .bitwise_and_scalar(128)
        .not_equal_elem(0)
        .float()
        .reshape([h, w, 1]);
    let diff = img.slice([0..h, 0..w, 0..3]) - truth;
    let error = (diff.powi_scalar(2) * keep.clone()).sum();
    let count = keep.sum() * 3.;
    let both = Tensor::cat(vec![error, count], 0);
    Box::pin(async move {
        let data = both.into_data_async().await.map_err(|e| anyhow::anyhow!("{e:?}"))?;
        from_sums(data)
    })
}

fn from_sums(data: TensorData) -> Result<f64> {
    let v = data.convert::<f32>().try_into_vec::<f32>().map_err(|e| anyhow::anyhow!("{e:?}"))?;
    ensure!(v.len() == 2, "Invalid PSNR readback");
    let (error, count) = (v[0] as f64, v[1] as f64);
    ensure!(count > 0. && error.is_finite(), "Invalid PSNR sample");
    Ok(-10. * (error / count).max(1e-12).log10())
}

/// Host reference: reads the full render back. `POSPLATS_GPU_PSNR=0` selects it.
pub(crate) async fn psnr(img: Tensor<3>, view: &View) -> Result<f64> {
    let pixels = img
        .into_data_async()
        .await?
        .try_into_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let packed_data = view.packed_data()?;
    let truth = packed_data
        .as_slice::<i32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    psnr_host(&pixels, truth)
}

fn psnr_host(pixels: &[f32], truth: &[i32]) -> Result<f64> {
    let mut error = 0f64;
    let mut count = 0u64;
    for (rgb, packed) in pixels.chunks_exact(4).zip(truth) {
        let p = *packed as u32;
        if (p >> 24) < 128 {
            continue;
        }
        for c in 0..3 {
            error += (rgb[c] as f64 - ((p >> (c * 8)) & 255) as f64 / 255.).powi(2);
            count += 1;
        }
    }
    ensure!(count > 0 && error.is_finite(), "Invalid PSNR sample");
    Ok(-10. * (error / count as f64).max(1e-12).log10())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sums_give_the_host_psnr() {
        // Two kept pixels (255, 128), one sky pixel (64) and one ignored pixel (0) with large errors.
        let truth = [
            i32::from_le_bytes([255, 0, 0, 255]),
            i32::from_le_bytes([0, 51, 0, 128]),
            i32::from_le_bytes([0, 0, 0, 64]),
            i32::from_le_bytes([0, 0, 0, 0]),
        ];
        let pixels = [0.9, 0., 0., 1., 0., 0.3, 0., 1., 1., 1., 1., 1., 1., 1., 1., 1.];
        let host = psnr_host(&pixels, &truth).unwrap();
        let error = 0.1f64.powi(2) + 0.1f64.powi(2);
        let device = from_sums(TensorData::new(vec![error as f32, 6.], [2])).unwrap();
        assert!((host - device).abs() < 1e-4, "{host} vs {device}");
        assert!(from_sums(TensorData::new(vec![0f32, 0.], [2])).is_err());
    }
    #[tokio::test]
    async fn device_psnr_matches_host() {
        let d = burn::tensor::Device::from(crate::gpu::test_helpers::test_device().await);
        let (h, w) = (37usize, 53usize);
        let truth: Vec<i32> = (0..h * w)
            .map(|i| {
                let a = [0u8, 64, 128, 254, 255][i % 5];
                i32::from_le_bytes([(i * 7 % 256) as u8, (i * 13 % 256) as u8, (i * 29 % 256) as u8, a])
            })
            .collect();
        let pixels: Vec<f32> = (0..h * w * 4).map(|i| ((i * 31) % 255) as f32 / 254.).collect();
        let host = psnr_host(&pixels, &truth).unwrap();
        let img = Tensor::<3>::from_data(TensorData::new(pixels, [h, w, 4]), &d);
        let gt = Tensor::<2, Int>::from_data(TensorData::new(truth, [h, w]), &d);
        let device = psnr_on_device(img, gt).await.unwrap();
        assert!((host - device).abs() < 1e-3, "{host} vs {device}");
    }
}
