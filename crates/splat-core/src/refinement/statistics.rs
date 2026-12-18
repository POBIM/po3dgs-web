// SPDX-License-Identifier: Apache-2.0
// Modified by POSplats; see NOTICE.
use burn::{
    prelude::Int,
    tensor::{Bool, Device, Tensor},
};
#[cfg(test)]
use tracing::trace_span;

/// The key a scoring view counts under in a refine window: its name, or for a training
/// patch its name and offset, so every patch of a view adds its own evidence.
pub(crate) fn scored_key(name: &str, patch_offset: Option<(u32, u32)>) -> String {
    match patch_offset {
        Some((x, y)) => format!("{name}#{x},{y}"),
        None => name.to_owned(),
    }
}

/// The view a [`scored_key`] belongs to.
pub(crate) fn scored_view(key: &str) -> &str {
    match key.rsplit_once('#') {
        Some((name, xy)) if xy.split_once(',').is_some_and(|(x, y)| x.parse::<u32>().is_ok() && y.parse::<u32>().is_ok()) => name,
        _ => key,
    }
}

pub(crate) struct RefineRecord {
    // Helper tensors for accumulating the viewspace_xy gradients and the number
    // of observations per gaussian. Used in pruning and densification.
    pub refine_weight_norm: Tensor<1>,
    pub vis_weight: Tensor<1>,
    pub max_screen_size: Tensor<1>,
    /// Consistent growth: per-view scores summed over the window, and the window's views.
    pub refine_weight_sum: Tensor<1>,
    pub window_views: u32,
    pub scored_views: std::collections::BTreeSet<String>,
    pub weak_views: Option<Tensor<2>>,
    pub growth_views: Option<Tensor<2>>,
    /// V8: unique rendered views per splat, including views with zero error.
    pub visible_views: Option<Tensor<1>>,
    /// FastGS VCP: peak per-pixel blend weight `max(alpha_eff * t_acc)` across the refine window.
    pub max_vis_weight: Option<Tensor<1>>,
}

impl RefineRecord {
    pub(crate) fn new(num_points: u32, device: &Device) -> Self {
        Self {
            refine_weight_norm: Tensor::<1>::zeros([num_points as usize], device),
            vis_weight: Tensor::<1>::zeros([num_points as usize], device),
            max_screen_size: Tensor::<1>::zeros([num_points as usize], device),
            refine_weight_sum: Tensor::<1>::zeros([num_points as usize], device),
            window_views: 0,
            scored_views: Default::default(),
            weak_views: None,
            growth_views: None,
            visible_views: None,
            max_vis_weight: None,
        }
    }

    /// Leave the strongest view out so one erroneous frame cannot trigger growth.
    pub(crate) fn recurring_score(&self) -> Tensor<1> {
        let sum = (self.refine_weight_sum.clone() - self.refine_weight_norm.clone()).clamp_min(0.);
        match &self.visible_views {
            Some(views) => sum / (views.clone() - 1.).clamp_min(1.),
            None => Tensor::zeros(sum.dims(), &sum.device()),
        }
    }

    #[cfg(test)]
    pub(crate) fn observe_growth(
        &mut self, means: Tensor<2>, camera: glam::Vec3, score: Tensor<1>,
        visible: Tensor<1>, opacity: Tensor<1>, threshold: f32,
    ) {
        let vote = score.clone().is_finite().bool_and(score.greater_elem(threshold))
            .bool_and(visible.greater_elem(0.))
            .bool_and(opacity.clone().is_finite())
            .bool_and(opacity.greater_equal_elem(super::weak_views::OPACITY));
        self.growth_views = Some(super::weak_views::observe_votes(
            self.growth_views.take(), means, camera, vote,
        ));
    }

    #[cfg(test)]
    pub(crate) fn observe_peak_weight(&mut self, peak_weight: Tensor<1>) {
        let clean = peak_weight
            .clone()
            .mask_fill(peak_weight.is_finite().bool_not(), 0.0)
            .clamp(0.0, 1.0);
        self.max_vis_weight = Some(match self.max_vis_weight.take() {
            Some(prev) => clean.max_pair(prev),
            None => clean,
        });
    }

    pub(crate) fn growth_supported(&self) -> Tensor<1, Bool> {
        self.growth_views.as_ref().map_or_else(
            || false_mask(&self.vis_weight),
            |state| state.clone().slice(burn::tensor::s![.., 0..1])
                .squeeze_dim(1).greater_equal_elem(3.),
        )
    }

    /// FastGS VCD: require voting views to be at least `min_ratio` of visible views.
    pub(crate) fn growth_ratio_supported(&self, min_ratio: f32) -> Tensor<1, Bool> {
        if min_ratio <= 0.0 {
            return true_mask(&self.vis_weight);
        }
        match (&self.growth_views, &self.visible_views) {
            (Some(state), Some(views)) => {
                let separated = state.clone().slice(burn::tensor::s![.., 0..1]).squeeze_dim(1);
                let total = state.clone().slice(burn::tensor::s![.., 1..2]).squeeze_dim(1);
                let votes = total.max_pair(separated);
                votes.greater_equal(views.clone() * min_ratio - 1e-5)
            }
            _ => true_mask(&self.vis_weight),
        }
    }

    #[cfg(test)]
    pub(crate) fn gather_stats(
        &mut self,
        refine_weight: Tensor<1>,
        visible: Tensor<1>,
        screen_radius: Tensor<1>,
        scoring_view: &str,
    ) {
        let _span = trace_span!("Gather stats").entered();
        if self.scored_views.insert(scoring_view.to_owned()) {
            let refine_weight = {
                let seen = visible.clone().is_finite().bool_and(visible.clone().greater_elem(0.))
                    .bool_and(refine_weight.clone().is_finite())
                    .bool_and(refine_weight.clone().greater_equal_elem(0.));
                let counts = self.visible_views.take()
                    .unwrap_or_else(|| Tensor::zeros(visible.dims(), &visible.device()));
                self.visible_views = Some(counts + seen.clone().float());
                refine_weight.mask_fill(seen.bool_not(), 0.)
            };
            self.refine_weight_sum = self.refine_weight_sum.clone() + refine_weight.clone();
            self.window_views += 1;
            self.refine_weight_norm = refine_weight.max_pair(self.refine_weight_norm.clone());
        }
        self.vis_weight = self.vis_weight.clone() + visible;
        self.max_screen_size = screen_radius.max_pair(self.max_screen_size.clone());
    }

    pub(crate) fn vis_mask(&self) -> Tensor<1, Bool> {
        self.vis_weight.clone().greater_elem(0.0)
    }

    pub(crate) fn keep(self, indices: Tensor<1, Int>) -> Self {
        Self {
            refine_weight_norm: self.refine_weight_norm.select(0, indices.clone()),
            vis_weight: self.vis_weight.clone().select(0, indices.clone()),
            max_screen_size: self.max_screen_size.select(0, indices.clone()),
            refine_weight_sum: self.refine_weight_sum.select(0, indices.clone()),
            weak_views: self.weak_views.map(|s| s.select(0, indices.clone())),
            growth_views: self.growth_views.map(|s| s.select(0, indices.clone())),
            visible_views: self.visible_views.map(|s| s.select(0, indices.clone())),
            max_vis_weight: self.max_vis_weight.map(|s| s.select(0, indices)),
            window_views: self.window_views,
            scored_views: self.scored_views,
        }
    }
}

fn false_mask(t: &Tensor<1>) -> Tensor<1, Bool> {
    Tensor::<1>::zeros(t.dims(), &t.device()).greater_elem(0.)
}

fn true_mask(t: &Tensor<1>) -> Tensor<1, Bool> {
    Tensor::<1>::zeros(t.dims(), &t.device()).equal_elem(0.)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patch_keys_count_apart_and_name_their_view() {
        let (a, b) = (scored_key("front_000001.jpg", Some((0, 1280))), scored_key("front_000001.jpg", Some((1280, 0))));
        assert_ne!(a, b);
        assert_eq!((scored_view(&a), scored_view(&b)), ("front_000001.jpg", "front_000001.jpg"));
        assert_eq!(scored_key("a#b.jpg", None), "a#b.jpg");
        assert_eq!(scored_view("a#b.jpg"), "a#b.jpg");
        assert_eq!(scored_view(&scored_key("a#1,2", Some((3, 4)))), "a#1,2");
    }
    #[tokio::test]
    async fn visible_average_counts_zero_error_but_not_duplicates_or_unseen_views() {
        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        let mut r = RefineRecord::new(6, &d);
        for (name, scores, seen) in [
            ("a", [100., 4., 9., f32::NAN, 5., 7.], [1., 1., 1., 1., 0., f32::INFINITY]),
            ("b", [0., 2., 0., f32::INFINITY, 9., 7.], [0., 1., 1., 1., 0., f32::NAN]),
            ("c", [0., 0., 0., 2., 1., 7.], [0., 1., 1., 1., 0., -1.]),
        ] {
            r.gather_stats(Tensor::from_floats(scores.as_slice(), &d),
                Tensor::from_floats(seen.as_slice(), &d), Tensor::zeros([6], &d), name);
        }
        for i in 0..97 {
            r.gather_stats(Tensor::ones([6], &d) * 10000., Tensor::zeros([6], &d),
                Tensor::zeros([6], &d), &format!("unseen-{i}"));
        }
        r.gather_stats(Tensor::ones([6], &d) * 10000., Tensor::ones([6], &d),
            Tensor::zeros([6], &d), "b");
        assert_eq!(r.window_views, 100);
        let counts = r.visible_views.clone().unwrap().into_data_async().await.unwrap().try_into_vec::<f32>().unwrap();
        assert_eq!(counts, vec![1., 3., 3., 1., 0., 0.]);
        let scores = r.recurring_score().into_data_async().await.unwrap().try_into_vec::<f32>().unwrap();
        assert_eq!(scores, vec![0., 1., 0., 0., 0., 0.]);
        let r = r.keep(Tensor::from_ints([1, 3, 0].as_slice(), &d));
        let counts = r.visible_views.clone().unwrap().into_data_async().await.unwrap().try_into_vec::<f32>().unwrap();
        assert_eq!(counts, vec![3., 1., 1.]);
        let scores = r.recurring_score().into_data_async().await.unwrap().try_into_vec::<f32>().unwrap();
        assert_eq!(scores, vec![1., 0., 0.]);
    }

    #[tokio::test]
    async fn admission_requires_three_angles_and_rejects_weak_masked_or_nonfinite_scores() {
        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        let mut r = RefineRecord::new(6, &d);
        let means = Tensor::from_floats([[0., 0., 2.]; 6], &d);
        let score = Tensor::from_floats([2., 2., 2., 1., f32::NAN, 2.].as_slice(), &d);
        let alpha = Tensor::from_floats([0.1, 0.04, 0.1, 0.1, 0.1, 0.05].as_slice(), &d);
        let visible = Tensor::from_floats([1., 1., 0., 1., 1., 1.].as_slice(), &d);
        for camera in [glam::Vec3::ZERO, glam::Vec3::ZERO,
            glam::vec3(0.01, 0., 0.), glam::vec3(0.5, 0., 0.)] {
            r.observe_growth(means.clone(), camera, score.clone(), visible.clone(), alpha.clone(), 1.);
        }
        let mask = r.growth_supported().int().into_data_async().await.unwrap().try_into_vec::<i32>().unwrap();
        assert_eq!(mask, vec![0; 6]);
        r.observe_growth(means, glam::vec3(-0.5, 0., 0.), score, visible, alpha, 1.);
        let mask = r.growth_supported().int().into_data_async().await.unwrap().try_into_vec::<i32>().unwrap();
        assert_eq!(mask, vec![1, 0, 0, 0, 0, 1]);
        let r = r.keep(Tensor::from_ints([5, 1].as_slice(), &d));
        let mask = r.growth_supported().int().into_data_async().await.unwrap().try_into_vec::<i32>().unwrap();
        assert_eq!(mask, vec![1, 0]);
        assert!(RefineRecord::new(2, &d).growth_views.is_none());
    }
}
