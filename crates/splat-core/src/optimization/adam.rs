// SPDX-License-Identifier: Apache-2.0
// Modified by POSplats; see NOTICE.
use super::adam16::Moment;
use burn::tensor::{ElementConversion, Int, Tensor};

/// Adam with per-parameter second-moment reduction (via [`AdamState::reduce_moment_2`])
/// and per-component learning-rate scaling (via [`AdamState::scaling`]).
///
/// Hand-rolled rather than built on burn's `Adam`, which has neither the
/// per-component LR scaling nor the second-moment reduction below. The
/// trainer also edits momentum tensors in place during refine (split/prune)
/// and swaps the transforms LR scaling every step; burn's low-level
/// `Optimizer` trait does now hand back live `Tensor` state rather than only
/// serialized records, so that part is no longer a blocker — the two missing
/// behaviours are what keep this separate.
#[derive(Clone)]
pub(crate) struct AdamScaled {
    beta_1: f32,
    beta_2: f32,
    epsilon: f32,
    pub(crate) moments_16: bool,
    /// Packed moments live in host RAM between steps (implies `moments_16`).
    pub(crate) host_moments: bool,
}

/// Per-parameter momentum state. When `reduce_moment_2` is set on the owning
/// [`AdamState`], `moment_2` has size 1 in trailing dims; [`AdamState::map_momentum`]
/// callers must stay shape-agnostic along those.
#[derive(Clone)]
pub(crate) struct MomentumState<const D: usize> {
    pub moment_1: Moment<D>,
    pub moment_2: Moment<D>,
    pub time: usize,
}

/// Per-parameter optimizer state.
#[derive(Clone)]
pub(crate) struct AdamState<const D: usize> {
    pub momentum: Option<MomentumState<D>>,
    /// Per-component learning rate scaling (e.g. different LR for means vs
    /// rotations vs scales within the transforms tensor).
    pub scaling: Option<Tensor<D>>,
    /// When true, the second moment is reduced to a scalar per row. Set by the
    /// caller when initializing state for parameters where per-element variance
    /// is not needed.
    pub reduce_moment_2: bool,
}

impl<const D: usize> AdamState<D> {
    pub fn new(scaling: Option<Tensor<D>>, reduce_moment_2: bool) -> Self {
        Self {
            momentum: None,
            scaling,
            reduce_moment_2,
        }
    }

    /// Apply `map_fn` to both momentum tensors (no-op before the first step).
    /// `map_fn` must be shape-agnostic along trailing dims since `moment_2`
    /// may have size-1 trailing dims under `reduce_moment_2`.
    pub fn map_momentum(&mut self, op: &super::adam16::RowOp, map_fn: impl Fn(Tensor<D>) -> Tensor<D>) {
        self.momentum = self.momentum.take().map(|mut moment| {
            moment.moment_1 = moment.moment_1.rows(op, &map_fn);
            moment.moment_2 = moment.moment_2.rows(op, &map_fn);
            moment
        });
    }
}

impl AdamScaled {
    pub fn new(epsilon: f32) -> Self {
        Self {
            beta_1: 0.9,
            beta_2: 0.999,
            epsilon,
            moments_16: std::env::var("POSPLATS_ADAM16").as_deref() != Ok("0"),
            host_moments: host_moments(),
        }
    }

    /// Where this optimizer keeps compact-step moments.
    pub fn layout(&self) -> super::adam16::MomentLayout {
        use super::adam16::MomentLayout;
        match (self.moments_16, self.host_moments) {
            (false, _) => MomentLayout::Full,
            (true, false) => MomentLayout::Packed,
            (true, true) => MomentLayout::Host,
        }
    }

    /// One Adam step for a single parameter. `tensor` and `grad` live on the
    /// inner (non-autodiff) backend; `state` is updated in place.
    pub fn step<const D: usize>(
        &self,
        lr: f64,
        tensor: Tensor<D>,
        grad: &Tensor<D>,
        state: &mut AdamState<D>,
    ) -> Tensor<D> {
        let (grad, momentum) = self.transform(grad, state.momentum.take(), state.reduce_moment_2);
        state.momentum = Some(momentum);

        let delta = if let Some(scale) = &state.scaling {
            grad * (scale.clone() * lr).unsqueeze()
        } else {
            grad * lr
        };
        tensor - delta
    }

    /// [`Self::step`] for a gradient still in the rasterizer's compact
    /// layout (see [`super::fused_adam`]). Updates in place when `tensor` and
    /// the moments are not shared.
    #[cfg(test)]
    pub fn step_compact<const D: usize>(
        &self,
        lr: f64,
        tensor: Tensor<D>,
        grad: Tensor<D>,
        compact_from_global: Tensor<1, Int>,
        state: &mut AdamState<D>,
    ) -> Tensor<D> {
        self.step_compact_color(lr, tensor, grad, compact_from_global, None, None, state)
    }

    /// [`Self::step_compact`] whose SH gradient may arrive as `v_color` rows
    /// (16-bit moments only). When `visible` is `Some`, runs selective Adam
    /// (updating only rows with `compact_from_global > 0 && visible > 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn step_compact_color<const D: usize>(
        &self,
        lr: f64,
        tensor: Tensor<D>,
        grad: Tensor<D>,
        compact_from_global: Tensor<1, Int>,
        visible: Option<&Tensor<1>>,
        color: Option<&super::adam16::ColorGrad>,
        state: &mut AdamState<D>,
    ) -> Tensor<D> {
        assert!(color.is_none() || self.moments_16, "colour gradients need 16-bit moments");
        let dims = tensor.dims();
        let device = tensor.device();
        let width: usize = dims[1..].iter().product();
        let host = self.host_moments && self.moments_16;
        let chunk_rows = super::adam16::host_chunk_rows(width);
        let mut momentum = state.momentum.take().unwrap_or_else(|| {
            let mut reduced = dims;
            if state.reduce_moment_2 {
                reduced[1..].fill(1);
            }
            if host {
                return MomentumState {
                    moment_1: Moment::host_zeros(dims, chunk_rows, &device),
                    moment_2: Moment::host_zeros(reduced, chunk_rows, &device),
                    time: 0,
                };
            }
            MomentumState {
                moment_1: Moment::Full(Tensor::zeros(dims, &device)),
                moment_2: Moment::Full(Tensor::zeros(reduced, &device)),
                time: 0,
            }
        });
        if host && !matches!(momentum.moment_1, Moment::Host { .. }) {
            momentum.moment_1 = momentum.moment_1.into_host(chunk_rows, &device);
            momentum.moment_2 = momentum.moment_2.into_host(chunk_rows, &device);
        }
        momentum.time += 1;
        let (scale, scale_div) = match &state.scaling {
            Some(s) => {
                let n = s.shape().num_elements();
                (s.clone().reshape([n]), width / n)
            }
            None => (Tensor::ones([1], &device), width),
        };
        let (tensor, moment_1, moment_2) = if self.moments_16 {
            super::adam16::step(
                tensor,
                momentum.moment_1,
                momentum.moment_2,
                grad,
                compact_from_global,
                visible,
                scale,
                color,
                lr as f32,
                (self.beta_1, self.beta_2, self.epsilon),
                momentum.time as u32,
                scale_div as u32,
            )
        } else {
            let (p, m, v) = super::fused_adam::step(
                tensor,
                momentum.moment_1.unpack(),
                momentum.moment_2.unpack(),
                grad,
                compact_from_global,
                scale,
                lr as f32,
                (self.beta_1, self.beta_2, self.epsilon),
                momentum.time as u32,
                scale_div as u32,
            );
            (p, Moment::Full(m), Moment::Full(v))
        };
        state.momentum = Some(MomentumState {
            moment_1,
            moment_2,
            time: momentum.time,
        });
        tensor
    }

    fn transform<const D: usize>(
        &self,
        grad: &Tensor<D>,
        momentum_state: Option<MomentumState<D>>,
        reduce_moment_2: bool,
    ) -> (Tensor<D>, MomentumState<D>) {
        let grad_sq = grad.clone().powi_scalar(2);
        let grad_sq_for_moment = if reduce_moment_2 && D > 1 {
            mean_trailing_dims(grad_sq)
        } else {
            grad_sq
        };

        let state = if let Some(mut state) = momentum_state {
            let factor = 1.0 - self.beta_1;
            state.moment_1 = Moment::Full(
                state
                    .moment_1
                    .unpack()
                    .mul_scalar(self.beta_1)
                    .add(grad.clone().mul_scalar(factor)),
            );

            let factor = 1.0 - self.beta_2;
            state.moment_2 = Moment::Full(
                state
                    .moment_2
                    .unpack()
                    .mul_scalar(self.beta_2)
                    .add(grad_sq_for_moment.mul_scalar(factor)),
            );

            state.time += 1;
            state
        } else {
            let factor = 1.0 - self.beta_1;
            let moment_1 = grad.clone().mul_scalar(factor);

            let factor = 1.0 - self.beta_2;
            let moment_2 = grad_sq_for_moment.mul_scalar(factor);

            MomentumState {
                moment_1: Moment::Full(moment_1),
                moment_2: Moment::Full(moment_2),
                time: 1,
            }
        };

        let time = (state.time as i32).elem();
        let moment_1_corrected = state
            .moment_1
            .clone()
            .unpack()
            .div_scalar(1f32 - self.beta_1.powi(time));
        let moment_2_corrected = state
            .moment_2
            .clone()
            .unpack()
            .div_scalar(1f32 - self.beta_2.powi(time));
        // moment_2_corrected broadcasts when it has reduced trailing dims
        let grad = moment_1_corrected.div(moment_2_corrected.sqrt().add_scalar(self.epsilon));
        (grad, state)
    }
}

static HOST_MOMENTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `--host-moments`; call before the optimizer is created.
pub(crate) fn force_host_moments() {
    HOST_MOMENTS.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// `--host-moments` or `POSPLATS_HOST_MOMENTS=1`: keep Adam moments in host RAM.
pub(crate) fn host_moments() -> bool {
    false
}

/// Reduce to a single mean per row by averaging across all trailing dims (1..D).
/// Result has size 1 in each trailing dim so it broadcasts back to the full shape.
fn mean_trailing_dims<const D: usize>(t: Tensor<D>) -> Tensor<D> {
    debug_assert!(D > 1, "mean_trailing_dims requires D > 1");
    let shape = t.dims();
    let n = shape[0];
    let trailing_count: usize = shape[1..].iter().product();

    // Single flatten + sum avoids one kernel launch per trailing dim.
    let flat: Tensor<2> = t.flatten(1, D - 1);
    let reduced: Tensor<2> = flat.sum_dim(1) / trailing_count as f32;

    let mut target = [1usize; D];
    target[0] = n;
    reduced.reshape(target)
}
