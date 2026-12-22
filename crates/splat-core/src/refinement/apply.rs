// SPDX-License-Identifier: Apache-2.0
// Modified by POSplats; see NOTICE.
use super::constraints::{MIN_OPACITY, inv_sigmoid};
use crate::model::quaternion::quaternion_vec_multiply;
use crate::optimization::adam16::RowOp;
use crate::rendering::Splats;
use crate::{
    optimization::SplatOptim, refinement::statistics::RefineRecord, training::state::Trainer,
};
use burn::tensor::{
    Device, IndexingUpdateOp::Assign, Tensor, TensorData, activation::sigmoid, s,
};
use std::{collections::BTreeSet, f32::consts::FRAC_1_SQRT_2};
impl Trainer {
    pub(crate) fn refine_splats(
        &mut self,
        device: &Device,
        mut optim: SplatOptim,
        mut splats: Splats,
        split_inds: BTreeSet<i32>,
        screen_sizes: Tensor<1>,
        iter: u32,
    ) -> Splats {
        let refine_count = split_inds.len();

        if refine_count > 0 {
            let refine_inds = Tensor::from_data(
                TensorData::new(split_inds.into_iter().collect::<Vec<_>>(), [refine_count]),
                device,
            );

            let cur_transforms = splats.transforms.val().select(0, refine_inds.clone());
            let cur_means = cur_transforms.clone().slice(s![.., 0..3]);
            let cur_rots_raw = cur_transforms.clone().slice(s![.., 3..7]);
            let magnitudes = Tensor::clamp_min(
                Tensor::sum_dim(cur_rots_raw.clone().powi_scalar(2), 1).sqrt(),
                1e-32,
            );
            let cur_rots = cur_rots_raw.clone() / magnitudes;
            let cur_log_scale = cur_transforms.slice(s![.., 7..10]);
            let cur_sh_coeffs = splats.sh_coeffs.val().select(0, refine_inds.clone());
            let cur_raw_opac = splats.raw_opacities.val().select(0, refine_inds.clone());

            let cur_scales = cur_log_scale.clone().exp();

            let cur_opac = sigmoid(cur_raw_opac);
            let inv_opac: Tensor<1> = (-cur_opac.clone() + 1.0f32).clamp_min(1e-6);
            let base_opac: Tensor<1> = 1.0 - inv_opac.powf_scalar(FRAC_1_SQRT_2);
            let new_opac: Tensor<1> = if self.config.mcmc_relocate {
                (cur_opac * 0.90).max_pair(base_opac)
            } else {
                base_opac
            };
            let new_raw_opac = inv_sigmoid(new_opac.clamp(MIN_OPACITY, 1.0 - MIN_OPACITY));

            let cur_scales_sq = cur_scales.clone().powi_scalar(2);
            let max_scale_sq = cur_scales_sq.clone().max_dim(1).clamp_min(1e-30);
            let ratio = cur_scales_sq / max_scale_sq;
            let k_per_axis: Tensor<2> = if self.config.split_at_screen_size > 0.0 {
                let k_max = screen_sizes
                    .select(0, refine_inds.clone())
                    .unsqueeze_dim(1)
                    .clamp_min(1e-6)
                    .recip()
                    .mul_scalar(self.config.split_at_screen_size)
                    .clamp_max(FRAC_1_SQRT_2);
                -(ratio * (-k_max + 1.0)) + 1.0
            } else {
                -(ratio * (1.0_f32 - FRAC_1_SQRT_2)) + 1.0
            };
            let offset_factor = (-k_per_axis.clone().powi_scalar(2) + 1.0)
                .clamp_min(0.0)
                .sqrt();
            let offset_local = offset_factor * cur_scales;
            let samples = quaternion_vec_multiply(cur_rots.clone(), offset_local);
            let new_log_scales = cur_log_scale + k_per_axis.clamp_min(1e-4).log();
            let child_rots = cur_rots;

            let parent_transforms = Tensor::cat(
                vec![
                    cur_means.clone() - samples.clone(),
                    cur_rots_raw,
                    new_log_scales.clone(),
                ],
                1,
            );
            splats.transforms = splats
                .transforms
                .map(|t| t.select_assign(0, refine_inds.clone(), parent_transforms, Assign));
            splats.raw_opacities = splats
                .raw_opacities
                .map(|m| m.select_assign(0, refine_inds.clone(), new_raw_opac.clone(), Assign));

            let new_transforms =
                Tensor::cat(vec![cur_means + samples, child_rots, new_log_scales], 1);

            let opt_device = device.clone().inner();
            // Children inherit their parent's filter until the next recompute.
            // This also preserves the frozen filter near the end of training.
            splats.min_scale = splats.min_scale.take().map(|floor| {
                let children = floor
                    .clone()
                    .select(0, refine_inds.clone().to_device(&floor.device()));
                Tensor::cat(vec![floor, children], 0)
            });
            let pre_split = splats.num_splats() as usize;
            self.global_peak_weight = self.global_peak_weight.take().map(|peak| {
                if peak.dims()[0] == pre_split {
                    let children = peak
                        .clone()
                        .select(0, refine_inds.clone().to_device(&peak.device()));
                    Tensor::cat(vec![peak, children], 0)
                } else {
                    peak
                }
            });
            let opt_inds = refine_inds.to_device(&opt_device);

            splats = map_splats_and_opt(
                splats,
                &mut optim,
                |x| Tensor::cat(vec![x, new_transforms], 0),
                |x| Tensor::cat(vec![x, cur_sh_coeffs], 0),
                |x| Tensor::cat(vec![x, new_raw_opac], 0),
                |x: Tensor<2>| {
                    let d1 = x.dims()[1];
                    let zeros = Tensor::zeros([refine_count, d1], &opt_device);
                    let x = x.select_assign(0, opt_inds.clone(), zeros.clone(), Assign);
                    Tensor::cat(vec![x, zeros], 0)
                },
                |x: Tensor<3>| {
                    let [_, d1, d2] = x.dims();
                    let zeros = Tensor::zeros([refine_count, d1, d2], &opt_device);
                    let x = x.select_assign(0, opt_inds.clone(), zeros.clone(), Assign);
                    Tensor::cat(vec![x, zeros], 0)
                },
                |x: Tensor<1>| {
                    let zeros = Tensor::zeros([refine_count], &opt_device);
                    let x = x.select_assign(0, opt_inds.clone(), zeros.clone(), Assign);
                    Tensor::cat(vec![x, zeros], 0)
                },
                RowOp::ZeroAppend { zero: opt_inds.clone(), append: refine_count },
            );
        }

        let train_t = (iter as f32 / self.config.total_train_iters.max(1) as f32).clamp(0.0, 1.0);
        let t_shrink_strength = 1.0 - train_t;
        let minus_opac = self.config.opac_decay * t_shrink_strength;
        let mcmc_selective = self.config.mcmc_relocate;

        splats.raw_opacities = splats.raw_opacities.map(|f| {
            let opac = sigmoid(f);
            let new_opac = if mcmc_selective {
                // Selective decay: erode only semi-transparent fog (opacity < 0.5) so
                // solid converged surfaces stay opaque across large multi-thousand-view walks.
                let fog_weight = (1.0f32 - opac.clone() * 2.0f32).clamp(0.0, 1.0);
                opac - fog_weight * minus_opac
            } else {
                opac - minus_opac
            };
            inv_sigmoid(new_opac.clamp(1e-6, 1.0 - 1e-6))
        });

        self.optim = Some(optim);
        splats
    }
}

/// Flush queued GPU work and release freed buffers back to the allocator.
/// Used between large tensor reallocations (`>= 4M` splats) so Metal/wgpu never
/// holds old and new copies of `transforms`, `sh_coeffs`, and Adam moments live
/// simultaneously inside a single command buffer.
fn flush_and_reclaim(device: &Device) {
    let inner = device.clone().inner();
    if !cfg!(target_family = "wasm") {
        let _ = inner.sync();
    }
    if let burn::backend::DispatchDevice::Cube(d) = inner.as_dispatch() {
        d.client().memory_cleanup();
    }
}

pub(super) fn map_splats_and_opt(
    mut splats: Splats,
    optim: &mut SplatOptim,
    map_transforms: impl FnOnce(Tensor<2>) -> Tensor<2>,
    map_sh_coeffs: impl FnOnce(Tensor<3>) -> Tensor<3>,
    map_opac: impl FnOnce(Tensor<1>) -> Tensor<1>,

    map_opt_transforms: impl Fn(Tensor<2>) -> Tensor<2>,
    map_opt_sh_coeffs: impl Fn(Tensor<3>) -> Tensor<3>,
    map_opt_opac: impl Fn(Tensor<1>) -> Tensor<1>,
    opt_rows: RowOp,
) -> Splats {
    const STAGGER_MIN_SPLATS: u32 = 4_000_000;
    let stagger = splats.num_splats() >= STAGGER_MIN_SPLATS;
    let device = splats.device();

    splats.transforms = splats.transforms.map(map_transforms);
    if stagger { flush_and_reclaim(&device); }
    optim.transforms.map_momentum(&opt_rows, map_opt_transforms);
    if stagger { flush_and_reclaim(&device); }
    splats.sh_coeffs = splats.sh_coeffs.map(map_sh_coeffs);
    if stagger { flush_and_reclaim(&device); }
    optim.sh_coeffs.map_momentum(&opt_rows, map_opt_sh_coeffs);
    if stagger { flush_and_reclaim(&device); }
    splats.raw_opacities = splats.raw_opacities.map(map_opac);
    optim.opacities.map_momentum(&opt_rows, map_opt_opac);
    if stagger { flush_and_reclaim(&device); }
    splats
}

#[cfg(test)]
pub(super) async fn prune_points(
    splats: Splats,
    optim: &mut SplatOptim,
    refiner: RefineRecord,
    prune: Tensor<1, burn::tensor::Bool>,
) -> (Splats, RefineRecord, u32) {
    let prune: Vec<bool> = prune.int().into_data_async().await.unwrap().convert::<i32>()
        .try_into_vec::<i32>().unwrap().into_iter().map(|p| p != 0).collect();
    let (splats, refiner, pruned, _) = prune_points_with_inds(splats, optim, refiner, &prune);
    (splats, refiner, pruned)
}

/// Drops the splats marked in `prune`, which every caller has on the host: nothing waits for the GPU.
pub(super) fn prune_points_with_inds(
    mut splats: Splats,
    optim: &mut SplatOptim,
    mut refiner: RefineRecord,
    prune: &[bool],
) -> (Splats, RefineRecord, u32, Option<Tensor<1, burn::tensor::Int>>) {
    assert_eq!(
        prune.len() as u32,
        splats.num_splats(),
        "Prune mask must have same number of elements as splats"
    );

    if prune.is_empty() {
        return (splats, refiner, 0, None);
    }

    let kept: Vec<i32> = (0..).zip(prune).filter(|(_, p)| !**p).map(|(i, _)| i).collect();

    if kept.is_empty() {
        log::warn!("Trying to create empty splat!");
        return (splats, refiner, 0, None);
    }

    let start_splats = splats.num_splats();
    let new_points = kept.len() as u32;
    let mut kept_inner = None;
    if new_points < start_splats {
        let count = kept.len();
        let valid_inds = Tensor::<1, burn::tensor::Int>::from_data(TensorData::new(kept, [count]), &splats.device());
        let inner_valid_inds = valid_inds.clone().without_autodiff();
        splats.min_scale = splats.min_scale.take().map(|floor| {
            let indices = inner_valid_inds.clone().to_device(&floor.device());
            floor.select(0, indices)
        });
        splats = map_splats_and_opt(
            splats,
            optim,
            |x| x.select(0, valid_inds.clone()),
            |x| x.select(0, valid_inds.clone()),
            |x| x.select(0, valid_inds.clone()),
            |x| x.select(0, valid_inds.clone()),
            |x| x.select(0, valid_inds.clone()),
            |x| x.select(0, valid_inds.clone()),
            RowOp::Select(valid_inds.clone()),
        );
        refiner = refiner.keep(inner_valid_inds.clone());
        kept_inner = Some(inner_valid_inds);
    }
    (splats, refiner, start_splats - new_points, kept_inner)
}
