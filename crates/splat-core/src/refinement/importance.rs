//! Global splat importance (LightGaussian's global significance): each
//! splat's total blend weight `Σ α·T` over every pixel of a set of views,
//! times `volume^β`.
//!
//! The blend-weight sum comes from the training backward itself: with an
//! all-ones growth error map its refine weight is exactly `Σ α·T`, so no extra
//! kernel is needed. Used only by the offline `posplats compact` command.
use crate::{
    dataset::View,
    model::splats::RasterPass,
    rendering::{
        Splats,
        backward::burn_glue::{GrowthErrorMap, render_splats_with_tiles},
    },
};
use anyhow::{Context, Result};
use burn::{
    module::Module,
    tensor::Tensor,
};
use serde_json::json;

pub(crate) async fn host(t: Tensor<1>) -> Result<Vec<f32>> {
    t.into_data_async().await?.try_into_vec::<f32>().map_err(|e| anyhow::anyhow!("{e:?}"))
}

/// Per-splat `Σ α·T` over `views`. `progress` prints every 100 views.
pub(crate) async fn blend_weights(splats: &Splats, views: &[View], progress: bool) -> Result<Vec<f32>> {
    let inner = splats.device().inner();
    let mut total = Tensor::<1>::zeros([splats.num_splats() as usize], &inner);
    let started = web_time::Instant::now();
    for (i, view) in views.iter().enumerate() {
        if progress && i % 100 == 0 {
            println!("POSPLATS_COMPACT_PROGRESS {}", json!({"phase":"score","view":i,"views":views.len(),
                "seconds":started.elapsed().as_secs_f64()}));
        }
        let out = render_splats_with_tiles(
            splats.clone().train(),
            &view.camera,
            glam::uvec2(view.width, view.height),
            glam::Vec3::ZERO,
            RasterPass::Backward,
            None,
        )
        .await;
        let ones = Tensor::<2>::ones([view.height as usize, view.width as usize], &inner);
        let guard = GrowthErrorMap::set(Some(ones));
        let mut grads = out.img.sum().backward();
        drop(guard);
        let weight = out
            .refine_weight_holder
            .grad_remove(&mut grads)
            .context("missing blend weight")?
            .without_autodiff();
        total = total + weight;
    }
    host(total).await
}

/// `Σ α·T · volume^β` from a blend-weight sum and `[N,3]` log scales.
pub(crate) fn importance(blend: &[f32], log_scales: &[f32], volume_power: f32) -> Vec<f32> {
    blend
        .iter()
        .zip(log_scales.chunks_exact(3))
        .map(|(w, s)| w * (volume_power * (s[0] + s[1] + s[2])).exp())
        .collect()
}

/// Indices of the `k` highest scores, in ascending index order so the kept
/// splats stay in their original (spatially coherent) order.
pub(crate) fn top_k(score: &[f32], k: usize) -> Vec<i32> {
    let mut order: Vec<u32> = (0..score.len() as u32).collect();
    let k = k.min(order.len());
    if k < order.len() {
        // Descending; NaN scores (never expected) sort last.
        order.select_nth_unstable_by(k, |&a, &b| {
            score[b as usize].partial_cmp(&score[a as usize]).unwrap_or(std::cmp::Ordering::Less)
        });
        order.truncate(k);
    }
    order.sort_unstable();
    order.into_iter().map(|i| i as i32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_k_keeps_highest_in_index_order() {
        let score = [0.5, 3., 0., 2., 1.];
        assert_eq!(top_k(&score, 2), vec![1, 3]);
        assert_eq!(top_k(&score, 9), vec![0, 1, 2, 3, 4]);
        assert_eq!(top_k(&score, 0), Vec::<i32>::new());
    }

    #[test]
    fn importance_weights_blend_by_volume() {
        // Same blend weight: the larger splat wins; β = 0 ignores volume.
        let blend = [1., 1.];
        let logs = [0., 0., 0., 1., 1., 1.];
        let s = importance(&blend, &logs, 0.1);
        assert!(s[1] > s[0]);
        assert!((s[1] / s[0] - (0.3f32).exp()).abs() < 1e-5);
        assert_eq!(importance(&blend, &logs, 0.), vec![1., 1.]);
    }

}
