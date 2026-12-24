//! What follows a refinement and can wait a step: the bounds of the splats and their order in
//! memory. Both need the new positions on the host. Asked for at the refinement and used a step
//! later, they are there without a wait, and the GPU works meanwhile.
use super::{apply::map_splats_and_opt, constraints::BOUND_PERCENTILE};
use crate::{gpu::later::Later, optimization::adam16::RowOp, rendering::Splats, training::state::Trainer};
use burn::tensor::{Int, Tensor, TensorData};

pub(crate) struct Settling {
    means: Later<Vec<f32>>,
    /// Whether to put neighbours in space next to each other in memory.
    reorder: bool,
}

async fn host(means: Tensor<2>) -> Vec<f32> {
    means.into_data_async().await.expect("splat means").try_into_vec().expect("f32 means")
}

impl Settling {
    pub async fn start(splats: &Splats, reorder: bool) -> Self {
        Self { means: Later::start(host(splats.means())).await, reorder }
    }
}

impl Trainer {
    /// Finishes the last refinement, if that is still to be done.
    pub(crate) async fn settle(&mut self, mut splats: Splats) -> Splats {
        let Some(Settling { means, reorder }) = self.settling.take() else { return splats };
        let mut means = means.get().await;
        let n = splats.num_splats() as usize;
        if means.len() != n * 3 {
            // Splats were removed after the refinement.
            means = host(splats.means()).await;
        }
        self.bounds = crate::model::initialize::bounds_from_pos(BOUND_PERCENTILE, &means);
        if !reorder {
            return splats;
        }
        // These name the splats by their places.
        (self.merge_search, self.guard_search) = (None, None);
        let order = Tensor::<1, Int>::from_data(TensorData::new(super::morton::morton_order(&means), [n]), &splats.device());
        let inner = order.clone().without_autodiff();
        let sorted = |t: Tensor<1>| t.clone().select(0, inner.clone().to_device(&t.device()));
        splats.min_scale = splats.min_scale.take().map(sorted);
        self.global_peak_weight = self.global_peak_weight.take().map(|peak| if peak.dims()[0] == n { sorted(peak) } else { peak });
        self.newborn_grace = self.newborn_grace.take()
            .map(|g| if g.dims()[0] == n { g.clone().select(0, inner.clone().to_device(&g.device())) } else { g });
        self.refine_record = self.refine_record.take().map(|record| {
            let device = record.vis_weight.device();
            record.keep(inner.clone().to_device(&device))
        });
        let mut optim = self.optim.take().expect("optimizer after a refinement");
        splats = map_splats_and_opt(
            splats,
            &mut optim,
            |x| x.select(0, order.clone()),
            |x| x.select(0, order.clone()),
            |x| x.select(0, order.clone()),
            |x| x.select(0, order.clone()),
            |x| x.select(0, order.clone()),
            |x| x.select(0, order.clone()),
            RowOp::Select(order.clone()),
        );
        self.optim = Some(optim);
        if let burn::backend::DispatchDevice::Cube(device) = splats.device().as_dispatch() {
            device.client().memory_cleanup();
        }
        splats
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        config::Config,
        model::{bounds::BoundingBox, initialize::bounds_from_pos},
        optimization::{SplatOptim, adam::{AdamScaled, AdamState}},
        refinement::statistics::RefineRecord,
        rendering::gaussian_splats::SplatRenderMode,
    };
    use burn::tensor::Device;
    use rand::{RngExt, SeedableRng};

    async fn read<const D: usize>(t: Tensor<D>) -> Vec<f32> {
        t.into_data_async().await.unwrap().try_into_vec().unwrap()
    }

    /// Everything that belongs to a splat moves with it.
    #[tokio::test]
    async fn settling_reorders_all_that_belongs_to_a_splat() {
        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        let n = 3000;
        let mut rng = rand::rngs::StdRng::seed_from_u64(5);
        let means: Vec<f32> = (0..n * 3).map(|_| rng.random_range(-4.0..4.0)).collect();
        let number: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let order = crate::refinement::morton::morton_order(&means);
        // Asked for before some splats were removed, the positions are read again.
        for asked in [means.clone(), vec![0.; 6]] {
            for reorder in [false, true] {
                let unit = BoundingBox::from_min_max(glam::Vec3::ZERO, glam::Vec3::ONE);
                let mut trainer = Trainer::new(Config::test_config(30000), 42, unit, &[]);
                trainer.optim = Some(SplatOptim {
                    adam: AdamScaled::new(1e-15),
                    transforms: AdamState::new(None, false),
                    sh_coeffs: AdamState::new(None, true),
                    opacities: AdamState::new(None, false),
                });
                let numbers = || Tensor::<1>::from_floats(number.as_slice(), &d);
                let mut record = RefineRecord::new(n as u32, &d);
                record.vis_weight = numbers();
                trainer.refine_record = Some(record);
                trainer.global_peak_weight = Some(numbers());
                trainer.newborn_grace = Some(numbers().greater_elem(1000.));
                trainer.settling = Some(Settling { means: Later::Ready(asked.clone()), reorder });
                let sh: Vec<f32> = number.iter().flat_map(|i| [*i; 48]).collect();
                let splats = Splats::from_raw(means.clone(), [1., 0., 0., 0.].repeat(n), vec![-2.; n * 3], sh, number.clone(), SplatRenderMode::Default, &d)
                    .with_min_scale(numbers());
                let splats = trainer.settle(splats).await;

                assert_eq!(trainer.bounds.extent, bounds_from_pos(BOUND_PERCENTILE, &means).extent);
                assert!(trainer.settling.is_none());
                let want: Vec<f32> = if reorder { order.iter().map(|i| *i as f32).collect() } else { number.clone() };
                assert_eq!(read(splats.raw_opacities.val()).await, want);
                assert_eq!(read(splats.means()).await, want.iter().flat_map(|i| means[*i as usize * 3..][..3].to_vec()).collect::<Vec<_>>());
                assert_eq!(read(splats.sh_coeffs.val().slice(burn::tensor::s![.., 15..16, 2..3])).await, want);
                assert_eq!(read(splats.min_scale.unwrap()).await, want);
                assert_eq!(read(trainer.refine_record.unwrap().vis_weight).await, want);
                assert_eq!(read(trainer.global_peak_weight.unwrap()).await, want);
                assert_eq!(read(trainer.newborn_grace.unwrap().float()).await, want.iter().map(|i| f32::from(*i > 1000.)).collect::<Vec<_>>());
            }
        }
    }
}
