use crate::rendering::Splats;
use crate::gpu::later::Later;
use burn::tensor::{Int, Tensor, TensorData};
use serde::Serialize;

/// Shape and opacity of a sample of the splats: how sharp, solid and needle-like they are.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct CloudStats {
    pub step: u32,
    pub splats: u32,
    pub scale_p50: f32,
    pub scale_p90: f32,
    pub scale_p99: f32,
    pub solid_pct: f64,
    pub opac_p50: f64,
    pub needle_pct: f64,
}

/// Strided subsample of at most 32,768 splats (about 512 KB read back), as they are now.
pub(super) async fn sample(splats: &Splats, step: u32) -> Later<Option<CloudStats>> {
    let n = splats.num_splats() as usize;
    if n == 0 {
        return Later::Ready(None);
    }
    const MAX_SAMPLE: usize = 32_768;
    let k = n.min(MAX_SAMPLE);
    let idx: Vec<i32> = (0..k).map(|i| ((i as u64 * n as u64) / k as u64) as i32).collect();
    let idx = Tensor::<1, Int>::from_data(TensorData::new(idx, [k]), &splats.device());
    let host = |t: Tensor<1>| async move { t.into_data_async().await.ok()?.try_into_vec::<f32>().ok() };
    let read = futures_lite::future::zip(
        host(splats.scales().select(0, idx.clone()).flatten(0, 1)),
        host(splats.opacities().select(0, idx)),
    );
    Later::start(async move {
        let (scales, opacities) = read.await;
        summary(&scales?, &opacities?, n as u32, step)
    })
    .await
}

fn summary(scales: &[f32], opacities: &[f32], splats: u32, step: u32) -> Option<CloudStats> {
    let k = opacities.len();
    let (mut largest, mut opacity) = (Vec::with_capacity(k), Vec::with_capacity(k));
    let (mut solid, mut needles) = (0usize, 0usize);
    for (s, &op) in scales.chunks_exact(3).zip(opacities) {
        if !(s.iter().all(|v| v.is_finite()) && op.is_finite()) {
            continue;
        }
        let max = s[0].max(s[1]).max(s[2]);
        let min = s[0].min(s[1]).min(s[2]);
        let middle = (s[0] + s[1] + s[2]) - max - min;
        // In-plane needle ratio; a flat disc's thickness does not count.
        needles += usize::from(max / middle.max(1e-9) > 5.0);
        solid += usize::from(op >= 0.8);
        largest.push(max);
        opacity.push(op);
    }
    let m = largest.len();
    if m == 0 {
        return None;
    }
    largest.sort_unstable_by(f32::total_cmp);
    opacity.sort_unstable_by(f32::total_cmp);
    let q = |v: &[f32], p: f64| v[((v.len() - 1) as f64 * p).round() as usize];
    Some(CloudStats {
        step,
        splats,
        scale_p50: q(&largest, 0.50),
        scale_p90: q(&largest, 0.90),
        scale_p99: q(&largest, 0.99),
        solid_pct: solid as f64 * 100.0 / m as f64,
        opac_p50: q(&opacity, 0.50) as f64 * 100.0,
        needle_pct: needles as f64 * 100.0 / m as f64,
    })
}
