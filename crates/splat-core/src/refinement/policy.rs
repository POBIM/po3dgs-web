// SPDX-License-Identifier: Apache-2.0
// Modified by POSplats; see NOTICE.
#[cfg(test)]
use super::apply::prune_points;
use super::{apply::{map_splats_and_opt, prune_points_with_inds}, constraints::*};
use crate::rendering::Splats;
use crate::{refinement::RefineStats, training::state::Trainer};
use burn::tensor::{Bool, Tensor};
use rand::SeedableRng;
use std::collections::BTreeSet;

fn strongest_candidates(weights: &[f32], n: u32) -> Vec<i32> {
    let mut indices: Vec<usize> = (0..weights.len())
        .filter(|&i| weights[i].is_finite() && weights[i] > 0.).collect();
    let count = (n as usize).min(indices.len());
    if count == 0 { return vec![]; }
    let order = |a: &usize, b: &usize| weights[*b].total_cmp(&weights[*a]).then(a.cmp(b));
    if count < indices.len() { indices.select_nth_unstable_by(count, order); }
    indices.truncate(count);
    indices.sort_unstable_by(order);
    indices.into_iter().map(|i| i as i32).collect()
}

#[cfg(test)]
mod filter_regression_tests {
    use super::*;
    use crate::{
        config::Config,
        model::bounds::BoundingBox,
        optimization::{
            SplatOptim,
            adam::{AdamScaled, AdamState},
        },
        refinement::statistics::RefineRecord,
        rendering::gaussian_splats::SplatRenderMode,
    };
    use burn::tensor::{Device, TensorData};

    fn optimizer() -> SplatOptim {
        SplatOptim {
            adam: AdamScaled::new(1e-15),
            transforms: AdamState::new(None, false),
            sh_coeffs: AdamState::new(None, true),
            opacities: AdamState::new(None, false),
        }
    }
    #[test]
    fn admission_ranks_finite_positive_scores_without_filling_invalid_slots() {
        let scores = [3., f32::NAN, 10., 10., 0., -1., f32::INFINITY, 2.];
        assert_eq!(strongest_candidates(&scores, 2), vec![2, 3]);
        assert_eq!(strongest_candidates(&scores, 99), vec![2, 3, 0, 7]);
        assert!(strongest_candidates(&scores, 0).is_empty());
    }

    #[tokio::test]
    async fn v8_extended_growth_keeps_color_opacity_annealing_from_growth_stop() {
        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        let (mut trainer, _) = fixture(&d);
        trainer.config = Config::fresh(20000);
        crate::training::schedule::configure_balanced(&mut trainer.config, 288);
        trainer.step_count = 10000;
        assert_eq!(trainer.late_anneal(), 1.);
        trainer.step_count = 14999;
        assert!(crate::training::schedule::growth_due(trainer.step_count, &trainer.config));
        assert_eq!(trainer.late_anneal(), 1.);
        trainer.step_count = 15000;
        assert_eq!(trainer.late_anneal(), 1.);
        assert!(!crate::training::schedule::growth_due(trainer.step_count, &trainer.config));
        trainer.step_count = 17500;
        assert!((trainer.late_anneal() - 0.3_f64.sqrt()).abs() < 1e-6);
        trainer.step_count = 20000;
        assert!((trainer.late_anneal() - 0.3).abs() < 1e-6);
    }

    #[tokio::test]
    async fn visible_admission_keeps_three_angle_gate_and_checkpoint_evidence() {
        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        {
            for views in [2, 3] {
                let (mut trainer, _) = fixture(&d);
                trainer.config = Config::fresh(20000);

                trainer.config.min_scale_factor = 0.;
                trainer.config.split_at_screen_size = 0.001;
                trainer.config.opac_decay = 0.;
                trainer.step_count = views + 97;
                let splats = Splats::from_raw(
                    (0..100).flat_map(|i| [i as f32 * 0.001, 0., 2.]).collect(),
                    [1., 0., 0., 0.].repeat(100), vec![0.1_f32.ln(); 300],
                    vec![0.; 4800], vec![2.; 100], SplatRenderMode::Default, &d,
                );
                let mut r = RefineRecord::new(100, &d);
                for (i, x) in [0., 0.5, -0.5].into_iter().take(views as usize).enumerate() {
                    // Two qualified parents: do not fill the unused third slot.
                    let mut scores = vec![0.; 100]; scores[..2].fill(2.);
                    let score = Tensor::from_data(TensorData::new(scores, [100]), &d);
                    r.observe_growth(splats.means(), glam::vec3(x, 0., 0.), score.clone(),
                        Tensor::ones([100], &d), splats.opacities(), 1.);
                    r.weak_views = Some(super::super::weak_views::observe(r.weak_views.take(),
                        splats.means(), glam::vec3(x, 0., 0.), splats.opacities(),
                        Tensor::ones([100], &d), Tensor::zeros([100], &d)));
                    r.gather_stats(score, Tensor::ones([100], &d), Tensor::ones([100], &d),
                        &i.to_string());
                }
                for i in views..views + 97 {
                    r.gather_stats(Tensor::zeros([100], &d), Tensor::zeros([100], &d),
                        Tensor::zeros([100], &d), &i.to_string());
                }
                trainer.refine_record = Some(r);
                let (mut restored, model) = (trainer, splats);
                let r = restored.refine_record.as_ref().unwrap();
                assert_eq!(values(r.visible_views.clone().unwrap()).await, vec![views as f32; 100]);
                assert_eq!(&values(r.recurring_score()).await[..2], &[2., 2.]);
                let (_, stats) = restored.refine(1000, model).await;
                assert_eq!(stats.num_added, if views == 3 { 2 } else { 0 });
                assert!(restored.refine_record.as_ref().unwrap().growth_views.is_none());
                assert!(restored.refine_record.as_ref().unwrap().visible_views.is_none());
            }
        }
    }
    /// Mock street: the seed guard prunes a splat under the seeded floor and lets the
    /// floor, a floater in front of it, the wall and the sky grow, all through one real
    /// refinement.
    #[tokio::test]
    async fn seed_guard_mock_street_refinement() {
        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        let (seeds, cams) = crate::refinement::seed_guard::tests::street();
        for enabled in [false, true] {
            let (mut trainer, _) = fixture(&d);
            trainer.config = Config::fresh(20000);
            crate::training::schedule::configure_balanced(&mut trainer.config, 288);
            trainer.config.min_scale_factor = 0.;
            trainer.config.split_at_screen_size = 0.001;
            trainer.config.opac_decay = 0.;
            trainer.config.seed_guard = enabled;
            trainer.view_cams = cams.clone();
            trainer.seed_guard = crate::refinement::seed_guard::SeedDepth::build(&seeds, &cams);
            trainer.step_count = 1000;
            // floor, 1.5 m under it, floater 1 m over it, sky, wall
            let mut means = vec![0., 1., 0., 2., -1., -1.5, 0., 1.5, 1., 0., 0., 40., 1., 3.9, 1.2];
            // 200 quiet floor splats give the 3% split budget room for five.
            means.extend((0..200).flat_map(|i| [-5. + (i % 20) as f32 * 0.5, 0.5 + (i / 20) as f32 * 0.2, 0.]));
            let n = means.len() / 3;
            let splats = Splats::from_raw(means, [1., 0., 0., 0.].repeat(n), vec![0.1_f32.ln(); n * 3],
                vec![0.; n * 48], vec![2.; n], SplatRenderMode::Default, &d);
            let mut r = RefineRecord::new(n as u32, &d);
            for (i, x) in [-10., 0., 10.].into_iter().enumerate() {
                let mut scores = vec![0.; n]; scores[..5].fill(2.);
                let score = Tensor::<1>::from_floats(scores.as_slice(), &d);
                r.observe_growth(splats.means(), glam::vec3(x, 0., 1.6), score.clone(),
                    Tensor::ones([n], &d), splats.opacities(), 1.);
                r.gather_stats(score, Tensor::ones([n], &d), Tensor::ones([n], &d), &i.to_string());
            }
            trainer.refine_record = Some(r);
            let (after, stats) = trainer.refine(1000, splats).await;
            if !enabled {
                assert_eq!((stats.num_pruned, stats.num_added, stats.num_pruned_hidden, stats.num_buried), (0, 5, 0, 0));
                continue;
            }
            // The splat under the floor goes; the four others split.
            assert_eq!((stats.num_pruned, stats.num_pruned_hidden), (1, 1));
            assert_eq!((stats.num_added, stats.num_buried), (4, 0));
            assert_eq!(after.num_splats(), n as u32 - 1 + 4);
            let z: Vec<f32> = values(after.means()).await.chunks(3).map(|m| m[2]).collect();
            assert!(z.iter().all(|z| *z > -0.5), "{z:?}");
        }
    }

    fn fixture(d: &Device) -> (Trainer, Splats) {
        let mut config = Config::test_config(30000);
        config.split_at_screen_size = 0.;
        config.opac_decay = 0.;
        let mut trainer = Trainer::new(
            config,
            42,
            BoundingBox::from_min_max(glam::vec3(-1., -1., 0.), glam::vec3(1., 1., 4.)),
            &[],
        );
        trainer.view_cams = vec![(
            crate::dataset::camera::Camera {
                fov_x: std::f64::consts::FRAC_PI_2,
                fov_y: std::f64::consts::FRAC_PI_2,
                center_uv: glam::vec2(0.5, 0.5),
                rotation: glam::Quat::IDENTITY,
                ..Default::default()
            },
            glam::uvec2(200, 200),
        )];
        trainer.optim = Some(optimizer());
        let splats = Splats::from_raw(
            vec![-0.2, 0., 2., 0., 0.2, 2., 0.2, 0., 2.],
            vec![1., 0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 0.],
            vec![0.1_f32.ln(); 9],
            vec![0.; 144],
            vec![2.; 3],
            SplatRenderMode::Default,
            d,
        );
        (trainer, splats)
    }




    async fn values<const D: usize>(t: Tensor<D>) -> Vec<f32> {
        t.into_data_async()
            .await
            .unwrap()
            .try_into_vec::<f32>()
            .unwrap()
    }











    #[tokio::test]
    async fn weak_view_pruning_accumulates_evidence_and_preserves_policy() {
        use crate::refinement::weak_views;
        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        {
            let (mut trainer, _) = fixture(&d);


            trainer.config.consistent_growth = 1.;
            trainer.config.growth_stop_iter = 500;
            trainer.config.min_scale_factor = 0.;
            trainer.step_count = 2;
            let alpha = [0.04_f32, 0.04, 0.1];
            let splats = Splats::from_raw(
                vec![0., 0., 2., 0.01, 0., 2., 0.02, 0., 2.],
                [1., 0., 0., 0.].repeat(3), vec![0.1_f32.ln(); 9],
                vec![0.; 144], alpha.map(|a| (a / (1. - a)).ln()).to_vec(),
                SplatRenderMode::Default, &d,
            );
            let mut record = RefineRecord::new(3, &d);
            for (name, camera) in [("a", glam::Vec3::ZERO), ("b", glam::vec3(0.5, 0., 0.))] {
                record.weak_views = Some(weak_views::observe(record.weak_views.take(),
                    splats.means(), camera, splats.opacities(), Tensor::ones([3], &d),
                    Tensor::ones([3], &d) * 1e-5));
                record.gather_stats(Tensor::zeros([3], &d), Tensor::ones([3], &d),
                    Tensor::zeros([3], &d), name);
            }
            record.growth_views = Some(Tensor::zeros([3,8], &d));
            trainer.refine_record = Some(record);
            let (mut restored, restored_splats) = (trainer, splats);
            let record = restored.refine_record.as_mut().unwrap();
            record.weak_views = Some(weak_views::observe(record.weak_views.take(),
                restored_splats.means(), glam::vec3(-0.5, 0., 0.), restored_splats.opacities(),
                Tensor::ones([3], &d), Tensor::ones([3], &d) * 1e-5));
            record.weak_views = Some(weak_views::observe(record.weak_views.take(),
                restored_splats.means(), glam::vec3(0., 0.5, 0.), restored_splats.opacities(),
                Tensor::ones([3], &d), Tensor::from_floats([0., -1e-5, 0.].as_slice(), &d)));
            let (_, stats) = restored.refine(500, restored_splats).await;
            assert_eq!(stats.num_pruned_weak_views, 2);
            assert_eq!(stats.num_pruned, stats.num_pruned_weak_views);
            assert_eq!(stats.num_added, 0);
            assert_eq!(stats.total_splats, 3 - stats.num_pruned);
            assert!(restored.refine_record.as_ref().unwrap().weak_views.is_none());
        }
    }

    #[tokio::test]
    async fn isolation_decay_dims_small_groups_only_when_enabled() {
        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        // A connected row of 40 splats and three alone, each far beyond the others' reach.
        let mut means: Vec<f32> = (0..40).flat_map(|i| [i as f32 * 0.02 - 0.4, 0., 2.]).collect();
        means.extend([-0.8, 0.8, 2., 0.8, 0.8, 2., 0., -0.9, 2.]);
        for (decay, lone) in [(0., 0.5), (0.5, 0.25)] {
            let (mut trainer, _) = fixture(&d);
            trainer.config.isolation_decay = decay;
            trainer.config.min_scale_factor = 0.;
            let splats = Splats::from_raw(means.clone(), [1., 0., 0., 0.].repeat(43), vec![0.05_f32.ln(); 129],
                vec![0.; 43 * 48], vec![0.; 43], SplatRenderMode::Default, &d);
            trainer.refine_record = Some(RefineRecord::new(43, &d));
            let (splats, stats) = trainer.refine(600, splats).await;
            assert_eq!((stats.num_pruned, stats.num_added), (0, 0));
            let opacity = values(splats.opacities()).await;
            assert!(opacity[..40].iter().all(|o| (o - 0.5).abs() < 1e-5), "{opacity:?}");
            assert!(opacity[40..].iter().all(|o| (o - lone).abs() < 1e-5), "{opacity:?}");
        }
    }

    #[tokio::test]
    async fn in_loop_merge_fuses_coincident_twins_and_preserves_state() {
        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        // 12 well-separated filler splats + 1 coincident twin pair of discs.
        let mut means: Vec<f32> = (0..12).flat_map(|i| [i as f32 * 5.0, 20., 2.]).collect();
        means.extend([0.0, 0.0, 2.0, 0.0, 0.0, 2.0]);
        let mut scales: Vec<f32> = (0..12).flat_map(|_| [0.1_f32.ln(); 3]).collect();
        scales.extend([0.3_f32.ln(), 0.2_f32.ln(), 0.01_f32.ln(), 0.3_f32.ln(), 0.2_f32.ln(), 0.01_f32.ln()]);
        let raw_opac = (0.4_f32 / 0.6_f32).ln();
        let (mut trainer, _) = fixture(&d);
        trainer.config.merge_closer_than = 0.5;
        trainer.config.merge_every = 1;
        trainer.config.min_scale_factor = 0.;
        trainer.merge_counter = 1; // Next active refinement triggers merge.
        let splats = Splats::from_raw(
            means,
            [1., 0., 0., 0.].repeat(14),
            scales,
            vec![0.7; 14 * 48],
            vec![raw_opac; 14],
            SplatRenderMode::Default,
            &d,
        );
        trainer.refine_record = Some(RefineRecord::new(14, &d));
        let (splats, stats) = trainer.refine(600, splats).await;
        assert_eq!(stats.num_merged, 1);
        assert_eq!(splats.num_splats(), 13);
        let opac = values(splats.opacities()).await;
        // Two 0.4-opacity coincident twins fuse to 1 - 0.6*0.6 = 0.64.
        assert!((opac[12] - 0.64).abs() < 1e-4, "got {}", opac[12]);
    }

    #[tokio::test]
    async fn repeated_refinement_does_not_bake_filter() {
        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        let (mut trainer, mut splats) = fixture(&d);
        let original = values(splats.log_scales()).await;
        let mut first = None;
        for step in (200..=7200).step_by(200) {
            trainer.refine_record = Some(RefineRecord::new(3, &d));
            (splats, _) = trainer.refine(step, splats).await;
            assert_eq!(values(splats.log_scales()).await, original);
            let filtered = values(splats.scales()).await;
            if let Some(expected) = &first {
                assert_eq!(&filtered, expected);
            } else {
                first = Some(filtered);
            }
        }
        // Crossing the freeze boundary must preserve, not bake or drop, the floor.
        let floor = values(splats.min_scale.clone().unwrap()).await;
        trainer.refine_record = Some(RefineRecord::new(3, &d));
        (splats, _) = trainer.refine(27000, splats).await;
        assert_eq!(values(splats.log_scales()).await, original);
        assert_eq!(values(splats.min_scale.clone().unwrap()).await, floor);
    }

    #[tokio::test]
    async fn prune_and_split_remap_filter_with_gaussian() {
        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        let (mut trainer, splats) = fixture(&d);
        let splats = splats.with_min_scale(Tensor::from_floats([0.01, 0.02, 0.03], &d));
        let mut opt = trainer.optim.take().unwrap();
        let mask = Tensor::<1, Bool>::from_data(TensorData::new(vec![false, true, false], [3]), &d);
        let (splats, _, pruned) =
            prune_points(splats, &mut opt, RefineRecord::new(3, &d), mask).await;
        assert_eq!(pruned, 1);
        assert_eq!(
            values(splats.min_scale.clone().unwrap()).await,
            vec![0.01, 0.03]
        );
        let splats = trainer.refine_splats(
            &d,
            opt,
            splats,
            BTreeSet::from([1]),
            Tensor::zeros([2], &d),
            28000,
        );
        assert_eq!(splats.num_splats(), 3);
        assert_eq!(
            values(splats.min_scale.clone().unwrap()).await,
            vec![0.01, 0.03, 0.03]
        );
        assert!(values(splats.scales()).await.iter().all(|x| x.is_finite()));
    }

    #[tokio::test]
    async fn vcd_view_ratio_gate_blocks_transient_and_admits_consistent_growth() {
        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        // 100 splats gives a 3% split budget of 3.
        // Splat 0: transient error — 3 separated votes out of 40 visible views (ratio 0.075 < 0.15).
        // Splat 1: consistent error — 6 votes (>= 3 separated) out of 20 visible views (ratio 0.30 >= 0.15).
        let n = 100usize;
        for (min_ratio, expected_added) in [(0.15_f32, 1u32), (0.0_f32, 2u32)] {
            let (mut trainer, _) = fixture(&d);
            trainer.config = Config::fresh(20000);
            trainer.config.min_scale_factor = 0.;
            trainer.config.split_at_screen_size = 0.001;
            trainer.config.opac_decay = 0.;
            trainer.config.min_growth_view_ratio = min_ratio;
            trainer.config.min_peak_weight = 0.;
            trainer.config.bloat_shrink_factor = 1.0;
            trainer.step_count = 1000;
            let splats = Splats::from_raw(
                (0..n).flat_map(|i| [i as f32 * 0.001, 0., 2.]).collect(),
                [1., 0., 0., 0.].repeat(n),
                vec![0.1_f32.ln(); n * 3],
                vec![0.; n * 48],
                vec![2.; n],
                SplatRenderMode::Default,
                &d,
            );
            let mut r = RefineRecord::new(n as u32, &d);
            // 40 distinct camera positions on a ring.
            for v in 0..40usize {
                let angle = (v as f32) * 0.25;
                let cam = glam::vec3(angle.cos(), angle.sin(), 0.);
                let mut scores = vec![0.0_f32; n];
                let mut vis = vec![0.0_f32; n];
                // Splat 0 is visible in all 40 views, but only has high error in 3 separated views.
                vis[0] = 1.0;
                if v == 0 || v == 5 || v == 10 {
                    // Score chosen so recurring_score = (sum - max) / (40 - 1) > 1.0 (consistent_growth)
                    scores[0] = 30.0;
                }
                // Splat 1 is visible in the first 20 views, and has high error in 6 of them.
                if v < 20 {
                    vis[1] = 1.0;
                    if v < 6 {
                        scores[1] = 10.0;
                    }
                }
                let score_t = Tensor::<1>::from_floats(scores.as_slice(), &d);
                let vis_t = Tensor::<1>::from_floats(vis.as_slice(), &d);
                r.observe_growth(
                    splats.means(),
                    cam,
                    score_t.clone(),
                    vis_t.clone(),
                    splats.opacities(),
                    1.0,
                );
                r.gather_stats(score_t, vis_t, Tensor::zeros([n], &d), &format!("v{v}"));
            }
            trainer.refine_record = Some(r);
            let (_, stats) = trainer.refine(1000, splats).await;
            assert_eq!(
                stats.num_added, expected_added,
                "min_ratio={min_ratio}: expected {expected_added} splits, got {}",
                stats.num_added
            );
        }
    }

    #[tokio::test]
    async fn vcp_peak_weight_prunes_faint_multi_view_and_survives_checkpoint() {
        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        // 4 splats:
        // 0: visible in 3 views, max_vis_weight = 0.005 (< 0.015) -> PRUNED
        // 1: visible in 2 views, max_vis_weight = 0.005 (< 0.015, but views < 3) -> KEPT
        // 2: visible in 4 views, max_vis_weight = 0.050 (>= 0.015) -> KEPT
        // 3: visible in 4 views, max_vis_weight = 0.015 (== 0.015) -> KEPT
        let make_splats = || {
            Splats::from_raw(
                vec![0., 0., 2., 0.1, 0., 2., 0.2, 0., 2., 0.3, 0., 2.],
                [1., 0., 0., 0.].repeat(4),
                vec![0.1_f32.ln(); 12],
                vec![0.; 4 * 48],
                vec![2.; 4],
                SplatRenderMode::Default,
                &d,
            )
        };
        let build_record = || {
            let mut r = RefineRecord::new(4, &d);
            let view_vis = [
                [1., 1., 1., 1.],
                [1., 1., 1., 1.],
                [1., 0., 1., 1.],
                [0., 0., 1., 1.],
            ];
            let view_peaks = [
                [0.002, 0.005, 0.010, 0.010],
                [0.005, 0.003, 0.050, 0.015],
                [0.004, 0.000, 0.020, 0.012],
                [0.000, 0.000, 0.005, 0.005],
            ];
            for i in 0..4 {
                r.gather_stats(
                    Tensor::zeros([4], &d),
                    Tensor::from_floats(view_vis[i].as_slice(), &d),
                    Tensor::zeros([4], &d),
                    &format!("v{i}"),
                );
                r.observe_peak_weight(Tensor::from_floats(view_peaks[i].as_slice(), &d));
            }
            r.growth_views = Some(Tensor::zeros([4, 8], &d));
            r.weak_views = Some(Tensor::zeros([4, 8], &d));
            r
        };

        // 1) A low peak weight prunes splat 0 only.
        {
            let (mut trainer, _) = fixture(&d);
            trainer.config = Config::fresh(20000);
            trainer.config.min_scale_factor = 0.;
            trainer.config.opac_decay = 0.;
            trainer.config.bloat_shrink_factor = 1.0;
            trainer.step_count = 4;
            let splats = make_splats();
            trainer.refine_record = Some(build_record());
            let (mut restored, model) = (trainer, splats);
            let peak = values(restored.refine_record.as_ref().unwrap().max_vis_weight.clone().unwrap()).await;
            assert!((peak[0] - 0.005).abs() < 1e-6 && (peak[2] - 0.050).abs() < 1e-6, "{peak:?}");
            let (after, stats) = restored.refine(1000, model).await;
            assert_eq!(stats.num_pruned_low_weight, 1);
            assert_eq!(stats.num_pruned, 1);
            assert_eq!(after.num_splats(), 3);
            assert!(restored.refine_record.as_ref().unwrap().max_vis_weight.is_none());
            // Kept splats are x = 0.1, 0.2, 0.3 (splat 0 at x = 0.0 was pruned).
            let xs: Vec<f32> = values(after.means()).await.chunks(3).map(|m| m[0]).collect();
            assert_eq!(xs, vec![0.1, 0.2, 0.3]);
        }

        // 2) Disabling via min_peak_weight = 0.0 keeps all splats.
        {
            let (mut trainer, _) = fixture(&d);
            trainer.config = Config::fresh(20000);
            trainer.config.min_scale_factor = 0.;
            trainer.config.opac_decay = 0.;
            trainer.config.min_peak_weight = 0.;
            trainer.config.bloat_shrink_factor = 1.0;
            trainer.refine_record = Some(build_record());
            let (after, stats) = trainer.refine(1000, make_splats()).await;
            assert_eq!(stats.num_pruned_low_weight, 0);
            assert_eq!(after.num_splats(), 4);
        }
    }

    #[tokio::test]
    async fn bloat_shrink_targets_large_semitransparent_splats_and_respects_floor_and_polish() {
        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        let logit = |p: f32| (p / (1.0 - p)).ln();
        // 4 splats:
        // 0: large (screen=0.12), semi-transparent (opac=0.25), scale=0.20, floor=0.05 -> SHRUNK to 0.15
        // 1: large (screen=0.12), semi-transparent (opac=0.25), scale=0.06, floor=0.05 -> SHRUNK & CLAMPED to 0.05
        // 2: large (screen=0.12), opaque surface (opac=0.85),   scale=0.20, floor=0.05 -> UNTOUCHED
        // 3: small (screen=0.02), semi-transparent (opac=0.25), scale=0.20, floor=0.05 -> UNTOUCHED
        let make_splats = || {
            Splats::from_raw(
                vec![0., 0., 2., 0.1, 0., 2., 0.2, 0., 2., 0.3, 0., 2.],
                [1., 0., 0., 0.].repeat(4),
                vec![
                    0.20_f32.ln(), 0.20_f32.ln(), 0.20_f32.ln(),
                    0.06_f32.ln(), 0.06_f32.ln(), 0.06_f32.ln(),
                    0.20_f32.ln(), 0.20_f32.ln(), 0.20_f32.ln(),
                    0.20_f32.ln(), 0.20_f32.ln(), 0.20_f32.ln(),
                ],
                vec![0.; 4 * 48],
                vec![logit(0.25), logit(0.25), logit(0.85), logit(0.25)],
                SplatRenderMode::Default,
                &d,
            )
            .with_min_scale(Tensor::from_floats([0.05, 0.05, 0.05, 0.05], &d))
        };
        let build_record = || {
            let mut r = RefineRecord::new(4, &d);
            r.max_screen_size = Tensor::from_floats([0.12, 0.12, 0.12, 0.02], &d);
            r
        };

        // Active growth with bloat_shrink_factor = 0.75
        {
            let (mut trainer, _) = fixture(&d);
            trainer.config = Config::fresh(20000);
            trainer.config.min_scale_factor = 0.;
            trainer.config.opac_decay = 0.;
            trainer.config.min_peak_weight = 0.;
            trainer.config.bloat_shrink_factor = 0.75;
            trainer.refine_record = Some(build_record());
            let (after, stats) = trainer.refine(1000, make_splats()).await;
            assert_eq!(stats.num_shrunk_bloat, 2);
            let s: Vec<f32> = values(after.log_scales().exp()).await;
            assert!((s[0] - 0.15).abs() < 1e-4, "splat 0 shrunk to 0.15: {s:?}");
            assert!((s[3] - 0.05).abs() < 1e-4, "splat 1 clamped to floor 0.05: {s:?}");
            assert!((s[6] - 0.20).abs() < 1e-4, "opaque splat 2 untouched: {s:?}");
            assert!((s[9] - 0.20).abs() < 1e-4, "small splat 3 untouched: {s:?}");
        }

        // Disabled via bloat_shrink_factor = 1.0
        {
            let (mut trainer, _) = fixture(&d);
            trainer.config = Config::fresh(20000);
            trainer.config.min_scale_factor = 0.;
            trainer.config.opac_decay = 0.;
            trainer.config.min_peak_weight = 0.;
            trainer.config.bloat_shrink_factor = 1.0;
            trainer.refine_record = Some(build_record());
            let (after, stats) = trainer.refine(1000, make_splats()).await;
            assert_eq!(stats.num_shrunk_bloat, 0);
            let s: Vec<f32> = values(after.log_scales().exp()).await;
            assert!((s[0] - 0.20).abs() < 1e-4 && (s[3] - 0.06).abs() < 1e-4, "{s:?}");
        }

        // Polish freeze (saturation polishing active) skips bloat shrink
        {
            let (mut trainer, _) = fixture(&d);
            trainer.config = Config::fresh(20000);
            trainer.config.min_scale_factor = 0.;
            trainer.config.opac_decay = 0.;
            trainer.config.min_peak_weight = 0.;
            trainer.config.bloat_shrink_factor = 0.75;
            trainer.saturation.step = Some(900);
            trainer.saturation.end = Some(2000);
            trainer.refine_record = Some(build_record());
            let (after, stats) = trainer.refine(1000, make_splats()).await;
            assert_eq!(stats.num_shrunk_bloat, 0);
            let s: Vec<f32> = values(after.log_scales().exp()).await;
            assert!((s[0] - 0.20).abs() < 1e-4, "polish must freeze bloat shrink: {s:?}");
        }
    }

    #[tokio::test]
    async fn post_growth_prune_drops_lowest_importance_and_protects_strong_splats() {
        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        let (mut trainer, _) = fixture(&d);
        let n = 8usize;
        let splats = Splats::from_raw(
            (0..n).flat_map(|i| [i as f32 * 0.1, 0., 2.]).collect(),
            [1., 0., 0., 0.].repeat(n),
            vec![0.1_f32.ln(); n * 3],
            vec![0.; n * 48],
            vec![2.; n],
            SplatRenderMode::Default,
            &d,
        );
        // 8 splats: indices 0..2 have tiny peak weight, 2..6 moderate, 6..8 strong (>= 0.25).
        trainer.global_peak_weight = Some(Tensor::from_floats(
            [0.001, 0.005, 0.05, 0.08, 0.10, 0.15, 0.30, 0.80].as_slice(),
            &d,
        ));
        let (after, pruned) = trainer.post_growth_prune(1000, splats, 0.75).await;
        assert_eq!(pruned, 2);
        assert_eq!(after.num_splats(), 6);
        let xs: Vec<f32> = values(after.means()).await.chunks(3).map(|m| m[0]).collect();
        assert!((xs[0] - 0.2).abs() < 1e-5 && (xs[5] - 0.7).abs() < 1e-5, "{xs:?}");
        assert_eq!(trainer.global_peak_weight.as_ref().unwrap().dims(), [6]);
    }

    #[tokio::test]
    async fn anti_churn_protects_newborn_proven_and_post_growth_splats() {
        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        // 4 splats, all seen in 4 views with low window peak (0.005 < 0.015):
        // 0: newborn grace = true,  global_peak = 0.005 -> KEPT (newborn grace)
        // 1: newborn grace = false, global_peak = 0.080 -> KEPT (proven strong surface >= 0.05)
        // 2: newborn grace = false, global_peak = 0.005 -> PRUNED (unproven faint fog)
        // 3: newborn grace = false, global_peak = 0.049 -> PRUNED (< 0.05 threshold)
        let make_splats = || {
            Splats::from_raw(
                vec![0., 0., 2., 0.1, 0., 2., 0.2, 0., 2., 0.3, 0., 2.],
                [1., 0., 0., 0.].repeat(4),
                vec![0.1_f32.ln(); 12],
                vec![0.; 4 * 48],
                vec![2.; 4],
                SplatRenderMode::Default,
                &d,
            )
        };
        let build_record = || {
            let mut r = RefineRecord::new(4, &d);
            for i in 0..4 {
                r.gather_stats(
                    Tensor::zeros([4], &d),
                    Tensor::ones([4], &d),
                    Tensor::zeros([4], &d),
                    &format!("v{i}"),
                );
                r.observe_peak_weight(Tensor::from_floats([0.005, 0.005, 0.005, 0.005], &d));
            }
            r
        };

        // Active growth: splat 0 (grace) & splat 1 (proven) survive; splats 2 & 3 are pruned.
        {
            let (mut trainer, _) = fixture(&d);
            trainer.config = Config::fresh(20000);
            trainer.config.min_scale_factor = 0.;
            trainer.config.opac_decay = 0.;
            trainer.config.bloat_shrink_factor = 1.0;
            trainer.newborn_grace = Some(Tensor::from_data(
                burn::tensor::TensorData::new(vec![true, false, false, false], [4]),
                &d.clone().inner(),
            ));
            trainer.global_peak_weight = Some(Tensor::from_floats(
                [0.005, 0.080, 0.005, 0.049].as_slice(),
                &d.clone().inner(),
            ));
            trainer.refine_record = Some(build_record());
            let (after, stats) = trainer.refine(1000, make_splats()).await;
            assert_eq!(stats.num_pruned_low_weight, 2);
            assert_eq!(after.num_splats(), 2);
            let xs: Vec<f32> = values(after.means()).await.chunks(3).map(|m| m[0]).collect();
            assert_eq!(xs, vec![0.0, 0.1]);
            // Grace is consumed after one refinement window (no splits happened -> None).
            assert!(trainer.newborn_grace.is_none());
        }

        // Post-growth (iter >= growth_stop_iter = 15000): low_weight_mask is disabled.
        {
            let (mut trainer, _) = fixture(&d);
            trainer.config = Config::fresh(20000);
            trainer.config.min_scale_factor = 0.;
            trainer.config.opac_decay = 0.;
            trainer.config.bloat_shrink_factor = 1.0;
            trainer.refine_record = Some(build_record());
            let (after, stats) = trainer.refine(15500, make_splats()).await;
            assert_eq!(stats.num_pruned_low_weight, 0);
            assert_eq!(after.num_splats(), 4);
        }
    }

    #[tokio::test]
    async fn distill_to_target_prunes_faint_duplicates_and_keeps_solid_surfaces() {
        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        let (mut trainer, _) = fixture(&d);
        let logit = |p: f32| (p / (1.0 - p)).ln();
        // 6 splats with equal peak=0.5, varying opacity:
        // 0: op=0.10, 1: op=0.25, 2: op=0.45, 3: op=0.75, 4: op=0.90, 5: op=0.95
        let splats = Splats::from_raw(
            (0..6).flat_map(|i| [i as f32 * 0.1, 0., 2.]).collect(),
            [1., 0., 0., 0.].repeat(6),
            vec![0.1_f32.ln(); 18],
            vec![0.; 6 * 48],
            vec![logit(0.10), logit(0.25), logit(0.45), logit(0.75), logit(0.90), logit(0.95)],
            SplatRenderMode::Default,
            &d,
        );
        trainer.global_peak_weight = Some(Tensor::from_floats([0.5; 6], &d));
        // Stage 1: distill 6 -> 4 (drops 0.10 and 0.25).
        let (mid, pruned1) = trainer.distill_to_target(15000, splats, 4).await;
        assert_eq!((pruned1, mid.num_splats()), (2, 4));
        // Stage 2: distill 4 -> 3 (drops 0.45, keeps 0.75, 0.90, 0.95).
        let (after, pruned2) = trainer.distill_to_target(16500, mid, 3).await;
        assert_eq!((pruned2, after.num_splats()), (1, 3));
        let xs: Vec<f32> = values(after.means()).await.chunks(3).map(|m| m[0]).collect();
        assert!((xs[0] - 0.3).abs() < 1e-5 && (xs[2] - 0.5).abs() < 1e-5, "{xs:?}");
        assert_eq!(trainer.global_peak_weight.as_ref().unwrap().dims(), [3]);
    }
}
impl Trainer {
    /// Experiment (`--end-cleanup`): once growth has ended, remove splats fainter than
    /// `end_cleanup` near the cameras and off every seeded surface. Growth keeps making
    /// such splats until its last refinement, and nothing prunes after it: on the 0055
    /// walk 55% of the splats floating in front of a lens were born in the last 2%.
    pub async fn cleanup(&mut self, iter: u32, splats: Splats) -> (Splats, u32) {
        let Some(near) = self.near_cameras.take() else { return (splats, 0) };
        let device = splats.device();
        let means = splats.means().into_data_async().await.expect("splat means").try_into_vec::<f32>().expect("f32 means");
        let opacity = splats.opacities().into_data_async().await.expect("opacities").try_into_vec::<f32>().expect("f32 opacities");
        let mask = near.faint_off_surface(&means, &opacity, self.config.end_cleanup);
        self.near_cameras = Some(near);
        let count = mask.iter().filter(|m| **m).count();
        if count == 0 { return (splats, 0); }
        let n = mask.len();
        let mask = Tensor::<1, Bool>::from_data(burn::tensor::TensorData::new(mask, [n]), &device);
        let mut optim = self.optim.take().expect("Can only clean up after the optimizer is initialized");
        let refiner = self.refine_record.take()
            .unwrap_or_else(|| super::statistics::RefineRecord::new(splats.num_splats(), &device.clone().inner()));
        let (splats, refiner, pruned, kept_inds) =
            prune_points_with_inds(splats, &mut optim, refiner, mask).await;
        if let Some(inds) = kept_inds {
            self.global_peak_weight = self.global_peak_weight.take().map(|peak| {
                if peak.dims()[0] == n {
                    let idx = inds.clone().to_device(&peak.device());
                    peak.select(0, idx)
                } else {
                    peak
                }
            });
        }
        self.optim = Some(optim);
        self.refine_record = Some(refiner);
        let _ = iter;
        (splats, pruned)
    }

    /// One-shot post-growth importance pruning (`--post-growth-keep`): drops the lowest-
    /// importance splats (scored by running global peak pixel blend weight × opacity)
    /// right before the polish phase, while protecting high-contribution foreground
    /// splats (`global_peak_weight >= 0.25`).
    pub async fn post_growth_prune(
        &mut self,
        iter: u32,
        splats: Splats,
        keep_fraction: f32,
    ) -> (Splats, u32) {
        if !(keep_fraction.is_finite() && keep_fraction < 1.0 && keep_fraction >= 0.25) {
            return (splats, 0);
        }
        let n = splats.num_splats() as usize;
        if n <= 3 {
            return (splats, 0);
        }
        let Some(peak_t) = self.global_peak_weight.as_ref().filter(|p| p.dims()[0] == n) else {
            return (splats, 0);
        };
        let peak = peak_t
            .clone()
            .into_data_async()
            .await
            .expect("global peak weights")
            .try_into_vec::<f32>()
            .expect("f32 global peak weights");
        let opacity = splats
            .opacities()
            .into_data_async()
            .await
            .expect("opacities")
            .try_into_vec::<f32>()
            .expect("f32 opacities");
        let scores: Vec<f32> = peak
            .iter()
            .zip(&opacity)
            .map(|(&p, &o)| {
                let s = p * o;
                if s.is_finite() { s } else { 0.0 }
            })
            .collect();
        let keep_target = ((n as f32 * keep_fraction).round() as usize).clamp(3, n);
        if keep_target >= n {
            return (splats, 0);
        }
        let mut prune_vec = vec![true; n];
        for idx in super::importance::top_k(&scores, keep_target) {
            prune_vec[idx as usize] = false;
        }
        // Safety floor: never drop a solid foreground surface that strongly dominated any pixel.
        // Faint transparent haze (opacity < 0.20) remains eligible for post-growth cleanup even
        // if it briefly had high blend weight early in training before being superseded.
        const PROTECT_PEAK: f32 = 0.25;
        const PROTECT_MIN_OPACITY: f32 = 0.20;
        for ((p, &pk), &op) in prune_vec.iter_mut().zip(&peak).zip(&opacity) {
            if pk >= PROTECT_PEAK && op >= PROTECT_MIN_OPACITY {
                *p = false;
            }
        }
        let to_prune = prune_vec.iter().filter(|&&p| p).count();
        if to_prune == 0 || to_prune >= n {
            return (splats, 0);
        }
        let device = splats.device();
        let mask = Tensor::<1, Bool>::from_data(burn::tensor::TensorData::new(prune_vec, [n]), &device);
        let mut optim = self.optim.take().expect("Can only prune after optimizer is initialized");
        let refiner = self
            .refine_record
            .take()
            .unwrap_or_else(|| super::statistics::RefineRecord::new(splats.num_splats(), &device.clone().inner()));
        let (splats, refiner, pruned, kept_inds) =
            prune_points_with_inds(splats, &mut optim, refiner, mask).await;
        if let Some(inds) = kept_inds {
            self.global_peak_weight = self.global_peak_weight.take().map(|p| {
                if p.dims()[0] == n {
                    let idx = inds.clone().to_device(&p.device());
                    p.select(0, idx)
                } else {
                    p
                }
            });
        }
        self.optim = Some(optim);
        self.refine_record = Some(refiner);
        println!(
            "POSPLATS_POST_GROWTH_PRUNE {}",
            serde_json::json!({
                "step": iter,
                "before": n,
                "after": splats.num_splats(),
                "pruned": pruned,
                "keep_fraction": keep_fraction
            })
        );
        (splats, pruned)
    }

    /// Progressive Grow-then-Distill importance pruning (`--target-splats`):
    /// strictly trims the cloud down to `target_splats` ranked by
    /// `global_peak_weight * opacity^1.5`, favoring crisp opaque surfaces (`>= 0.8`)
    /// over stacked semi-transparent duplicates and faint haze.
    pub async fn distill_to_target(
        &mut self,
        iter: u32,
        splats: Splats,
        target_splats: u32,
    ) -> (Splats, u32) {
        let n = splats.num_splats() as usize;
        let keep_target = (target_splats as usize).clamp(3, n);
        if keep_target >= n || n <= 3 {
            return (splats, 0);
        }
        let opacity = splats
            .opacities()
            .into_data_async()
            .await
            .expect("opacities")
            .try_into_vec::<f32>()
            .expect("f32 opacities");
        let peak = match self.global_peak_weight.as_ref().filter(|p| p.dims()[0] == n) {
            Some(peak_t) => Some(
                peak_t
                    .clone()
                    .into_data_async()
                    .await
                    .expect("global peak weights")
                    .try_into_vec::<f32>()
                    .expect("f32 global peak weights"),
            ),
            None => None,
        };
        let scores: Vec<f32> = (0..n)
            .map(|i| {
                let op = opacity[i].clamp(0.0, 1.0);
                let pk = peak.as_ref().map_or(1.0, |p| p[i].max(0.0));
                let s = pk * op * op.sqrt();
                if s.is_finite() { s } else { 0.0 }
            })
            .collect();
        let mut prune_vec = vec![true; n];
        for idx in super::importance::top_k(&scores, keep_target) {
            prune_vec[idx as usize] = false;
        }
        let to_prune = prune_vec.iter().filter(|&&p| p).count();
        if to_prune == 0 || to_prune >= n {
            return (splats, 0);
        }
        let device = splats.device();
        let mask = Tensor::<1, Bool>::from_data(burn::tensor::TensorData::new(prune_vec, [n]), &device);
        let mut optim = self.optim.take().expect("Can only distill after optimizer is initialized");
        let refiner = self
            .refine_record
            .take()
            .unwrap_or_else(|| super::statistics::RefineRecord::new(splats.num_splats(), &device.clone().inner()));
        let (splats, refiner, pruned, kept_inds) =
            prune_points_with_inds(splats, &mut optim, refiner, mask).await;
        if let Some(inds) = kept_inds {
            self.global_peak_weight = self.global_peak_weight.take().map(|p| {
                if p.dims()[0] == n {
                    let idx = inds.clone().to_device(&p.device());
                    p.select(0, idx)
                } else {
                    p
                }
            });
        }
        self.optim = Some(optim);
        self.refine_record = Some(refiner);
        println!(
            "POSPLATS_DISTILL {}",
            serde_json::json!({
                "step": iter,
                "before": n,
                "after": splats.num_splats(),
                "pruned": pruned,
                "target": keep_target
            })
        );
        (splats, pruned)
    }

    pub async fn refine(&mut self, iter: u32, splats: Splats) -> (Splats, RefineStats) {
        let before = splats.num_splats();
        self.rng = rand::rngs::StdRng::seed_from_u64(
            self.seed ^ (iter as u64).wrapping_mul(0x9e3779b97f4a7c15),
        );
        let progress = iter as f32 / self.config.total_train_iters.max(1) as f32;
        // Keep the learnable (unfiltered) parameters. Baking here and attaching
        // another floor below adds filter variance at every refinement.
        // Prune/split carry the floor with its Gaussian; only export may bake it.
        let device = splats.device();
        let client = match device.as_dispatch() {
            burn::backend::DispatchDevice::Cube(d) => Some(d.client()),
            burn::backend::DispatchDevice::Autodiff(_) => None,
        };

        let refiner = self
            .refine_record
            .take()
            .expect("Can only refine if refine stats are initialized");

        let max_allowed_bounds = self.bounds.extent.max_element() * 100.0;
        use crate::telemetry::timing::host::mark;
        let t = mark(&device, "refine.start", web_time::Instant::now());

        let mut optim = self
            .optim
            .take()
            .expect("Can only refine after optimizer is initialized");
        // Use effective opacity, identical to exported PLY after the scale filter.
        // This runs before splitting: no child is removed immediately on birth.
        let alpha_mask = splats.opacities().lower_elem(MIN_OPACITY);
        let scales = splats.scales();

        let scale_big = scales
            .clone()
            .greater_elem(max_allowed_bounds)
            .any_dim(1)
            .squeeze_dim(1);

        let center = self.bounds.center;
        let bound_center =
            Tensor::<1>::from_floats([center.x, center.y, center.z], &device).reshape([1, 3]);
        let splat_dists = (splats.means() - bound_center).abs();
        let bound_mask = splat_dists
            .greater_elem(max_allowed_bounds)
            .any_dim(1)
            .squeeze_dim(1);

        fn row_non_finite(t: &Tensor<2>) -> Tensor<1, Bool> {
            t.clone().is_finite().bool_not().any_dim(1).squeeze_dim(1)
        }
        let transforms_bad = row_non_finite(&splats.transforms.val());
        let sh_bad = row_non_finite(&splats.sh_coeffs.val().flatten(1, 2));
        let opac_bad = row_non_finite(&splats.raw_opacities.val().unsqueeze_dim(1));
        let non_finite_mask = transforms_bad.bool_or(sh_bad).bool_or(opac_bad);
        let num_pruned_non_finite = non_finite_mask
            .clone()
            .int()
            .sum()
            .into_scalar_async::<i32>()
            .await
            .expect("Failed to count non-finite splats") as u32;
        if num_pruned_non_finite > before / 4 && before >= 1000 {
            eprintln!(
                "POSPLATS_WARNING step {iter}: {num_pruned_non_finite}/{before} non-finite splats detected during refinement"
            );
        }

        let weak_mask = refiner.weak_views.as_ref().map(|s| super::weak_views::prune(s, splats.opacities()));
        let num_pruned_weak_views = if let Some(mask) = &weak_mask {
            mask.clone().int().sum().into_scalar_async::<i32>().await
                .expect("Failed to count weak-view splats") as u32
        } else { 0 };
        let newborn_grace = self.newborn_grace.take();
        let active_growth = crate::training::schedule::growth_due(iter, &self.config);
        let low_weight_mask = (self.config.min_peak_weight > 0.0
            && !self.saturation.polishing(iter)
            && active_growth)
            .then(|| refiner.max_vis_weight.as_ref().zip(refiner.visible_views.as_ref()))
            .flatten()
            .map(|(peak, views)| {
                let mut lw = views
                    .clone()
                    .greater_equal_elem(3.0)
                    .bool_and(peak.clone().lower_elem(self.config.min_peak_weight));
                // One-window grace period: do not kill newborn split families before
                // they have had a full refinement window to converge.
                if let Some(grace) = newborn_grace.as_ref().filter(|g| g.dims()[0] == before as usize) {
                    let g = grace.clone().to_device(&peak.device());
                    lw = lw.bool_and(g.bool_not());
                }
                // Protect surfaces that already proved strong contribution (>= 5% peak
                // blend weight) in another part of the walk so partial-window grazing
                // views do not trigger an add/prune churn loop on valid geometry.
                if let Some(gpeak) = self
                    .global_peak_weight
                    .as_ref()
                    .filter(|p| p.dims()[0] == before as usize)
                {
                    let proven_thresh = (self.config.min_peak_weight * 3.0).max(0.05);
                    let gpeak_dev = gpeak.clone().to_device(&peak.device());
                    lw = lw.bool_and(gpeak_dev.lower_elem(proven_thresh));
                }
                lw
            });
        let num_pruned_low_weight = if let Some(mask) = &low_weight_mask {
            mask.clone().int().sum().into_scalar_async::<i32>().await
                .expect("Failed to count low-weight splats") as u32
        } else { 0 };
        let mask = alpha_mask.bool_or(scale_big).bool_or(bound_mask).bool_or(non_finite_mask);
        let prune_mask = weak_mask.map_or_else(|| mask.clone(), |weak| mask.clone().bool_or(weak));
        let prune_mask = match low_weight_mask {
            Some(lw) => prune_mask.bool_or(lw),
            None => prune_mask,
        };
        // Seed guard maps, taken so splitting can borrow the trainer; restored below.
        let guard_maps = self.seed_guard.take();
        let guard = guard_maps.as_ref().filter(|_| self.config.seed_guard);
        // Seed guard, judged on the host before anything moves: splats seen only through
        // the ground go; `buried` is kept for the survivors' growth below.
        let near_cameras = self.near_cameras.take();
        let near = near_cameras.as_ref().filter(|_| self.config.near_prune > 0.);
        let means = if guard.is_some() || near.is_some() {
            Some(splats.means().into_data_async().await.expect("splat means").try_into_vec::<f32>().expect("f32 means"))
        } else { None };
        let verdict = guard.zip(means.as_ref()).map(|(g, means)| g.judge(means));
        let num_pruned_hidden = verdict.as_ref().map_or(0, |v| v.hidden.iter().filter(|h| **h).count() as u32);
        let prune_mask = match &verdict {
            Some(v) => {
                let n = v.hidden.len();
                let hidden = Tensor::<1, Bool>::from_data(burn::tensor::TensorData::new(v.hidden.clone(), [n]), &device);
                prune_mask.bool_or(hidden)
            }
            None => prune_mask,
        };
        // Experiment: splats in front of a lens, off every seeded surface.
        let near_lens = near.zip(means.as_ref()).map(|(n, means)| n.near_lens(means, &n.camera_distances(means), self.config.near_prune));
        let num_pruned_near = near_lens.as_ref().map_or(0, |v| v.iter().filter(|h| **h).count() as u32);
        let prune_mask = match near_lens {
            Some(v) => {
                let n = v.len();
                prune_mask.bool_or(Tensor::<1, Bool>::from_data(burn::tensor::TensorData::new(v, [n]), &device))
            }
            None => prune_mask,
        };
        // Survivors' buried verdicts, in survivor order, read from the final prune mask.
        let mut buried = if let Some(v) = verdict {
            let pruned = prune_mask.clone().int().into_data_async().await.expect("prune mask")
                .convert::<i32>().try_into_vec::<i32>().expect("i32 prune mask");
            Some(v.buried.into_iter().zip(pruned).filter(|(_, p)| *p == 0).map(|(b, _)| b).collect::<Vec<bool>>())
        } else { None };

        let t = mark(&device, "refine.prune_mask", t);
        let pre_prune_n = splats.num_splats() as usize;
        let (mut splats, mut refiner, pruned_count, kept_inds) =
            prune_points_with_inds(splats, &mut optim, refiner, prune_mask).await;
        if let Some(inds) = kept_inds {
            self.global_peak_weight = self.global_peak_weight.take().map(|peak| {
                if peak.dims()[0] == pre_prune_n {
                    let idx = inds.clone().to_device(&peak.device());
                    peak.select(0, idx)
                } else {
                    peak
                }
            });
        }
        let t = mark(&device, "refine.prune", t);
        // Reclaim freed pre-prune parameter and optimizer buffers before subsequent
        // refinement allocations (prevents multi-GB peak memory pressure on Metal).
        if let Some(c) = &client {
            c.memory_cleanup();
        }
        // Experiment: no axis wider than `max_angle` seen from the nearest camera.
        let mut num_capped = 0u32;
        if let Some(n) = near_cameras.as_ref().filter(|_| self.config.max_angle > 0.) {
            let rows = splats.transforms.val().into_data_async().await.expect("splat transforms")
                .try_into_vec::<f32>().expect("f32 transforms");
            let count = rows.len() / 10;
            let means: Vec<f32> = rows.chunks_exact(10).flat_map(|r| [r[0], r[1], r[2]]).collect();
            let distances = n.camera_distances(&means);
            let mut capped = rows.clone();
            for (row, d) in capped.chunks_exact_mut(10).zip(&distances) {
                let limit = (self.config.max_angle * d.max(1e-6)).ln();
                for v in &mut row[7..10] {
                    if *v > limit { *v = limit; num_capped += 1; }
                }
            }
            if num_capped > 0 {
                let rows = Tensor::<2>::from_data(burn::tensor::TensorData::new(capped, [count, 10]), &device);
                splats.transforms = splats.transforms.map(|_| rows);
            }
        }
        self.near_cameras = near_cameras;
        if self.config.isolation_decay > 0. && splats.num_splats() as usize > super::neighbors::K {
            let started = web_time::Instant::now();
            let host = |t: Tensor<2>| async move {
                t.into_data_async().await.expect("splat geometry").try_into_vec::<f32>().expect("f32")
            };
            let (means, rotations, scales) = (host(splats.means()).await, host(splats.rotations()).await, host(splats.scales()).await);
            let size = super::neighbors::group_sizes(&means, &rotations, &scales, super::neighbors::REACH, super::neighbors::SMALL);
            let keep: Vec<f32> = size.iter().map(|&s| if s < super::neighbors::SMALL { 1. - self.config.isolation_decay } else { 1. }).collect();
            let suspects = keep.iter().filter(|k| **k < 1.).count();
            let keep = Tensor::<1>::from_floats(keep.as_slice(), &device);
            // Before growth is selected: a splat pushed under the growth opacity does not split.
            splats.raw_opacities = splats.raw_opacities.map(|raw| super::constraints::inv_sigmoid(
                (burn::tensor::activation::sigmoid(raw) * keep).clamp(1e-6, 1.0 - 1e-6)));
            println!("POSPLATS_ISOLATION {}", serde_json::json!({"step":iter,"splats":size.len(),"suspects":suspects,
                "decay":self.config.isolation_decay,"reach":super::neighbors::REACH,"small_group":super::neighbors::SMALL,
                "seconds":started.elapsed().as_secs_f64()}));
        }
        if self.config.surface_relax > 0. && splats.num_splats() as usize > super::neighbors::K {
            let started = web_time::Instant::now();
            let host = |t: Tensor<2>| async move {
                t.into_data_async().await.expect("splat geometry").try_into_vec::<f32>().expect("f32")
            };
            let (means, rotations, scales) = (host(splats.means()).await, host(splats.rotations()).await, host(splats.log_scales()).await);
            let relaxed = super::surface::relax(&means, &rotations, &scales, self.config.surface_relax);
            let n = relaxed.means.len() / 3;
            let rows: Vec<f32> = (0..n).flat_map(|i| relaxed.means[i * 3..i * 3 + 3].iter()
                .chain(&relaxed.rotations[i * 4..i * 4 + 4]).chain(&relaxed.log_scales[i * 3..i * 3 + 3]).copied()).collect();
            let rows = Tensor::<2>::from_data(burn::tensor::TensorData::new(rows, [n, 10]), &device);
            splats.transforms = splats.transforms.map(|_| rows);
            println!("POSPLATS_SURFACE {}", serde_json::json!({"step":iter,"splats":n,"planar":relaxed.planar,
                "mean_tilt_degrees":relaxed.tilt,"mean_offset_in_middle_scales":relaxed.offset,
                "strength":self.config.surface_relax,"seconds":started.elapsed().as_secs_f64()}));
        }
        let mut num_merged = 0u32;
        if self.config.merge_closer_than > 0.
            && active_growth
            && !self.saturation.polishing(iter)
            && splats.num_splats() as usize > super::neighbors::K
        {
            self.merge_counter = self.merge_counter.wrapping_add(1);
            let every = self.config.merge_every.max(1);
            let final_growth =
                iter.saturating_add(self.config.refine_every) >= self.config.growth_stop_iter;
            if self.merge_counter >= 2 && (self.merge_counter % every == 0 || final_growth) {
                let started = web_time::Instant::now();
                let n = splats.num_splats() as usize;
                let transforms_host = splats
                    .transforms
                    .val()
                    .into_data_async()
                    .await
                    .expect("merge transforms")
                    .try_into_vec::<f32>()
                    .expect("f32 transforms");
                let raw_opac_host = splats
                    .raw_opacities
                    .val()
                    .into_data_async()
                    .await
                    .expect("merge opacities")
                    .try_into_vec::<f32>()
                    .expect("f32 opacities");
                // Only DC colour (3 floats/splat) is needed to screen merge candidates.
                let dc_host = splats
                    .sh_coeffs
                    .val()
                    .slice(burn::tensor::s![.., 0..1, 0..3])
                    .into_data_async()
                    .await
                    .expect("merge dc sh")
                    .try_into_vec::<f32>()
                    .expect("f32 dc sh");
                let mut means = Vec::with_capacity(n * 3);
                let mut rotations = Vec::with_capacity(n * 4);
                let mut log_scales = Vec::with_capacity(n * 3);
                let mut scales = Vec::with_capacity(n * 3);
                for row in transforms_host.chunks_exact(10) {
                    means.extend_from_slice(&row[0..3]);
                    rotations.extend_from_slice(&row[3..7]);
                    log_scales.extend_from_slice(&row[7..10]);
                    scales.extend([row[7].exp(), row[8].exp(), row[9].exp()]);
                }
                const SHAPE_LIMIT: f32 = 0.33;
                const COLOUR_LIMIT: f32 = 0.1;
                let pairs = super::merge::candidates(
                    &means,
                    &rotations,
                    &scales,
                    &dc_host,
                    self.config.merge_closer_than,
                    SHAPE_LIMIT,
                    COLOUR_LIMIT,
                );
                let matched = super::merge::matching(&pairs, n, self.config.merge_closer_than, true);
                if !matched.is_empty() {
                    use rayon::prelude::*;
                    let fused_pairs: Vec<(u32, u32, super::merge::Fused)> = matched
                        .par_iter()
                        .filter_map(|&(a, b)| {
                            let (ai, bi) = (a as usize, b as usize);
                            let f = super::merge::fuse(
                                [&means[ai * 3..ai * 3 + 3], &means[bi * 3..bi * 3 + 3]],
                                [&rotations[ai * 4..ai * 4 + 4], &rotations[bi * 4..bi * 4 + 4]],
                                [
                                    &log_scales[ai * 3..ai * 3 + 3],
                                    &log_scales[bi * 3..bi * 3 + 3],
                                ],
                                [raw_opac_host[ai], raw_opac_host[bi]],
                            );
                            let finite = f.mean.iter().all(|v| v.is_finite())
                                && f.rotation.iter().all(|v| v.is_finite())
                                && f.log_scale.iter().all(|v| v.is_finite())
                                && f.raw_opacity.is_finite()
                                && f.weights.iter().all(|v| v.is_finite());
                            if !finite {
                                return None;
                            }
                            // Reject merges that would stretch into an elongated needle (s_max / s_mid > 5).
                            let mut ls = f.log_scale;
                            ls.sort_unstable_by(f32::total_cmp);
                            const MAX_MERGE_LOG_ELONG: f32 = 1.609_438; // ln(5.0)
                            ((ls[2] - ls[1]) <= MAX_MERGE_LOG_ELONG).then_some((a, b, f))
                        })
                        .collect();
                    let k = fused_pairs.len();
                    if k > 0 {
                        let mut keep_inds = Vec::with_capacity(k);
                        let mut drop_inds = Vec::with_capacity(k);
                        let mut fused_transforms = Vec::with_capacity(k * 10);
                        let mut fused_opac = Vec::with_capacity(k);
                        let mut w0 = Vec::with_capacity(k);
                        let mut w1 = Vec::with_capacity(k);
                        let mut drop_mask = vec![false; n];
                        for (a, b, f) in fused_pairs {
                            keep_inds.push(a as i32);
                            drop_inds.push(b as i32);
                            fused_transforms.extend_from_slice(&f.mean);
                            fused_transforms.extend_from_slice(&f.rotation);
                            fused_transforms.extend_from_slice(&f.log_scale);
                            fused_opac.push(f.raw_opacity);
                            w0.push(f.weights[0]);
                            w1.push(f.weights[1]);
                            drop_mask[b as usize] = true;
                        }
                        let keep_t = Tensor::<1, burn::tensor::Int>::from_data(
                            burn::tensor::TensorData::new(keep_inds, [k]),
                            &device,
                        );
                        let drop_t = Tensor::<1, burn::tensor::Int>::from_data(
                            burn::tensor::TensorData::new(drop_inds, [k]),
                            &device,
                        );
                        let ft_t = Tensor::<2>::from_data(
                            burn::tensor::TensorData::new(fused_transforms, [k, 10]),
                            &device,
                        );
                        let fo_t = Tensor::<1>::from_data(
                            burn::tensor::TensorData::new(fused_opac, [k]),
                            &device,
                        );
                        let w0_t = Tensor::<1>::from_data(
                            burn::tensor::TensorData::new(w0, [k]),
                            &device,
                        )
                        .reshape([k, 1, 1]);
                        let w1_t = Tensor::<1>::from_data(
                            burn::tensor::TensorData::new(w1, [k]),
                            &device,
                        )
                        .reshape([k, 1, 1]);
                        splats.transforms = splats.transforms.map(|t| {
                            t.select_assign(
                                0,
                                keep_t.clone(),
                                ft_t,
                                burn::tensor::IndexingUpdateOp::Assign,
                            )
                        });
                        splats.raw_opacities = splats.raw_opacities.map(|o| {
                            o.select_assign(
                                0,
                                keep_t.clone(),
                                fo_t,
                                burn::tensor::IndexingUpdateOp::Assign,
                            )
                        });
                        splats.sh_coeffs = splats.sh_coeffs.map(|sh| {
                            let blended = sh.clone().select(0, keep_t.clone()) * w0_t
                                + sh.clone().select(0, drop_t.clone()) * w1_t;
                            sh.select_assign(
                                0,
                                keep_t.clone(),
                                blended,
                                burn::tensor::IndexingUpdateOp::Assign,
                            )
                        });
                        let drop_mask_t = Tensor::<1, Bool>::from_data(
                            burn::tensor::TensorData::new(drop_mask.clone(), [n]),
                            &device,
                        );
                        let (next_splats, next_refiner, dropped_count, merge_kept) =
                            prune_points_with_inds(splats, &mut optim, refiner, drop_mask_t).await;
                        splats = next_splats;
                        refiner = next_refiner;
                        num_merged = dropped_count;
                        if let Some(inds) = merge_kept {
                            self.global_peak_weight =
                                self.global_peak_weight.take().map(|peak| {
                                    if peak.dims()[0] == n {
                                        let idx = inds.clone().to_device(&peak.device());
                                        peak.select(0, idx)
                                    } else {
                                        peak
                                    }
                                });
                        }
                        if let Some(b_vec) = buried.take() {
                            buried = Some(
                                b_vec
                                    .into_iter()
                                    .zip(drop_mask)
                                    .filter(|(_, d)| !*d)
                                    .map(|(b, _)| b)
                                    .collect(),
                            );
                        }
                    }
                }
                println!(
                    "POSPLATS_MERGE {}",
                    serde_json::json!({
                        "step": iter,
                        "before": n,
                        "merged": num_merged,
                        "closer_than": self.config.merge_closer_than,
                        "seconds": started.elapsed().as_secs_f64()
                    })
                );
            }
        }
        let t = mark(&device, "refine.isolation", t);
        // ShorterSplatting-inspired anti-bloat shrink: gently shrink oversized
        // semi-transparent overlapping splats during active growth (not polish),
        // leaving crisp opaque surfaces and small splats untouched.
        let bloat_screen_size: f32 = if self.config.mcmc_relocate { 0.035 } else { 0.05 };
        const BLOAT_MAX_OPACITY: f32 = 0.5;
        let mut num_shrunk_bloat = 0u32;
        if self.config.bloat_shrink_factor < 1.0
            && !self.saturation.polishing(iter)
            && crate::training::schedule::growth_due(iter, &self.config)
        {
            let bloat_mask = refiner
                .max_screen_size
                .clone()
                .greater_elem(bloat_screen_size)
                .bool_and(splats.opacities().lower_elem(BLOAT_MAX_OPACITY));
            let shrunk = bloat_mask
                .clone()
                .int()
                .sum()
                .into_scalar_async::<i32>()
                .await
                .expect("Failed to count bloated splats") as u32;
            num_shrunk_bloat = shrunk.min(splats.num_splats());
            if num_shrunk_bloat > 0 {
                let delta = crate::training::growth::effective_bloat_shrink_factor(&self.config).ln();
                let transforms = splats.transforms.val();
                let log_scales = transforms.clone().slice(burn::tensor::s![.., 7..10]);
                let candidate = log_scales.clone() + delta;
                let clamped = match &splats.min_scale {
                    Some(floor) => {
                        let log_floor = crate::rendering::burn_glue::match_backend(
                            floor.clone().clamp_min(1e-7).log(),
                            &log_scales,
                        )
                        .unsqueeze_dim::<2>(1)
                        .expand(log_scales.dims());
                        candidate.max_pair(log_floor).min_pair(log_scales.clone())
                    }
                    None => candidate.clamp_min(-10.0).min_pair(log_scales.clone()),
                };
                let mask_3 = bloat_mask
                    .unsqueeze_dim::<2>(1)
                    .expand(log_scales.dims());
                let new_log_scales = log_scales.mask_where(mask_3, clamped);
                let updated = Tensor::cat(
                    vec![transforms.slice(burn::tensor::s![.., 0..7]), new_log_scales],
                    1,
                );
                splats.transforms = splats.transforms.map(|_| updated);
            }
        }
        let effective_split_cap = crate::training::growth::split_cap_fraction(&self.config, splats.num_splats());
        let mut split_budget = crate::training::growth::split_budget_at(&self.config, before, splats.num_splats(), iter);
        if self.config.mcmc_relocate
            && active_growth
            && pruned_count > 0
        {
            // MCMC-style dead-splat relocation: slots freed by pruning weak/low-weight
            // fog can immediately recycle onto the highest-error multi-view parents.
            // Taper the relocation cap from 4% in the first half of growth down to 1%
            // near growth_stop_iter so late growth stabilizes fine details instead of
            // churning large chunks of the cloud every refinement.
            let g_span = self
                .config
                .growth_stop_iter
                .saturating_sub(self.config.growth_start_iter)
                .max(1) as f64;
            let g_progress =
                (iter.saturating_sub(self.config.growth_start_iter) as f64 / g_span).clamp(0.0, 1.0);
            let relocate_frac = if g_progress <= 0.5 {
                0.04
            } else {
                0.04 - 0.03 * ((g_progress - 0.5) * 2.0)
            };
            let room = self.config.max_splats.saturating_sub(splats.num_splats());
            let relocate_cap = ((before as f64 * relocate_frac).floor() as u32).min(pruned_count);
            split_budget = split_budget.max(relocate_cap).min(room);
        }
        let growth_score = refiner.recurring_score();
        let eligible = growth_score.clone().greater_elem(self.config.consistent_growth)
            .bool_and(refiner.vis_mask())
            .bool_and(refiner.vis_weight.clone().greater_equal_elem(2.))
            .bool_and(refiner.growth_supported())
            .bool_and(refiner.growth_ratio_supported(self.config.min_growth_view_ratio))
            .bool_and(splats.opacities().greater_equal_elem(super::weak_views::OPACITY));
        // Seed guard: no split for a splat seen through the ground and in front of it nowhere.
        let buried = buried.filter(|b| b.len() == splats.num_splats() as usize)
            .map(|b| Tensor::<1, Bool>::from_data(burn::tensor::TensorData::new(b, [splats.num_splats() as usize]), &device));
        let num_buried = if let Some(b) = &buried {
            b.clone().bool_and(eligible.clone()).int().sum().into_scalar_async::<i32>().await
                .expect("Failed to count buried splats") as u32
        } else { 0 };
        let eligible = buried.map_or(eligible.clone(), |b| eligible.bool_and(b.bool_not()));
        let mut split_inds = BTreeSet::new();
        let mut eligible_gradient_count = 0;
        if split_budget > 0 && crate::training::schedule::growth_due(iter, &self.config) {
            eligible_gradient_count = eligible.clone().int().sum().into_scalar_async::<i32>().await
                .expect("Failed to count growth candidates") as u32;
            let count = eligible_gradient_count.min(split_budget);
            if count > 0 {
                let weights = (eligible.float() * growth_score).into_data_async().await
                    .expect("Failed to get growth scores").try_into_vec::<f32>()
                    .expect("Failed to read growth scores");
                split_inds.extend(strongest_candidates(&weights, count));
            }
        }
        let window_score = if crate::training::schedule::growth_due(iter, &self.config) {
            window_percentiles(&refiner).await
        } else { serde_json::Value::Null };
        let refine_count = split_inds.len();
        // Unchanged survivors retain visibility; split families start with no evidence
        // and receive a one-window grace period from `low_weight_mask` pruning.
        let mut visible = refiner.vis_weight.clone().clamp_max(2.0);
        let mut next_grace: Option<Tensor<1, Bool>> = None;
        if refine_count > 0 {
            let visibility_device = visible.device();
            let indices = burn::tensor::TensorData::new(split_inds.iter().copied().collect::<Vec<_>>(), [refine_count]);
            let idx_t = Tensor::<1, burn::tensor::Int>::from_data(indices, &visibility_device);
            visible = visible.select_assign(0, idx_t.clone(), Tensor::zeros([refine_count], &visibility_device), burn::tensor::IndexingUpdateOp::Assign);
            visible = Tensor::cat(vec![visible, Tensor::zeros([refine_count], &visibility_device)], 0);

            let pre_split_n = splats.num_splats() as usize;
            let grace_f = Tensor::<1>::zeros([pre_split_n], &visibility_device).select_assign(
                0,
                idx_t,
                Tensor::ones([refine_count], &visibility_device),
                burn::tensor::IndexingUpdateOp::Assign,
            );
            let grace_f = Tensor::cat(vec![grace_f, Tensor::ones([refine_count], &visibility_device)], 0);
            next_grace = Some(grace_f.greater_elem(0.5));
        }
        let refiner_views = refiner.window_views;
        let screen_sizes = refiner.max_screen_size.clone();
        let t = mark(&device, "refine.select", t);
        splats = self.refine_splats(&device, optim, splats, split_inds, screen_sizes, iter);
        let t = mark(&device, "refine.split", t);
        if let Some(c) = &client {
            c.memory_cleanup();
        }

        if refine_count > 0 {
            self.morton_counter = self.morton_counter.wrapping_add(1);
        }
        // Reorder periodically after growth splits, capped at 12M splats so a full
        // SH3+Adam16 permutation copy never spikes past unified-memory working sets.
        const MORTON_MAX_SPLATS: u32 = 12_000_000;
        let run_morton = self.morton_reorder
            && refine_count > 0
            && splats.num_splats() >= 1024
            && splats.num_splats() <= MORTON_MAX_SPLATS
            && (self.morton_counter % 4 == 1
                || iter.saturating_add(self.config.refine_every) >= self.config.growth_stop_iter);
        if run_morton {
            let means = splats
                .means()
                .into_data_async()
                .await
                .expect("morton means")
                .try_into_vec::<f32>()
                .expect("f32 means");
            let perm = super::morton::morton_order(&means);
            let n_m = perm.len();
            let perm_t = Tensor::<1, burn::tensor::Int>::from_data(
                burn::tensor::TensorData::new(perm, [n_m]),
                &device,
            );
            let perm_inner = perm_t.clone().without_autodiff();
            splats.min_scale = splats.min_scale.take().map(|floor| {
                let idx = perm_inner.clone().to_device(&floor.device());
                floor.select(0, idx)
            });
            self.global_peak_weight = self.global_peak_weight.take().map(|peak| {
                if peak.dims()[0] == n_m {
                    let idx = perm_inner.clone().to_device(&peak.device());
                    peak.select(0, idx)
                } else {
                    peak
                }
            });
            let vis_idx = perm_inner.clone().to_device(&visible.device());
            visible = visible.select(0, vis_idx.clone());
            next_grace = next_grace.map(|g| g.select(0, vis_idx));
            let mut opt = self.optim.take().expect("optimizer after refine_splats");
            splats = map_splats_and_opt(
                splats,
                &mut opt,
                |x| x.select(0, perm_t.clone()),
                |x| x.select(0, perm_t.clone()),
                |x| x.select(0, perm_t.clone()),
                |x| x.select(0, perm_t.clone()),
                |x| x.select(0, perm_t.clone()),
                |x| x.select(0, perm_t.clone()),
                crate::optimization::adam16::RowOp::Select(perm_t.clone()),
            );
            self.optim = Some(opt);
        }
        let t = mark(&device, "refine.morton", t);

        {
            let mut next = super::statistics::RefineRecord::new(splats.num_splats(), &visible.device());
            next.vis_weight = visible;
            self.refine_record = Some(next);
            self.newborn_grace = next_grace;
        }
        self.bounds = get_splat_bounds(splats.clone(), BOUND_PERCENTILE).await;
        let t = mark(&device, "refine.bounds", t);
        if let Some(client) = &client {
            client.memory_cleanup();
        }

        if progress < MIN_SCALE_FREEZE_FRAC && self.config.min_scale_factor > 0.0 {
            let means = splats.means();
            if let Some(f) = compute_min_scale(
                &means,
                &self.view_cams,
                self.config.min_scale_factor,
                self.config.depth_filter,
            ) {
                splats = splats.with_min_scale(f);
            }
        }
        mark(&device, "refine.min_scale", t);

        self.seed_guard = guard_maps;
        let splat_count = splats.num_splats();
        println!(
            "POSPLATS_GROWTH {}",
            serde_json::json!({"mode":"balanced","policy_version":8,
            "before":before,"after":splat_count,"split_budget":split_budget,"pruned":pruned_count,"step":iter,
            "split_cap_fraction":effective_split_cap,
            "admission":"three_separated_views_absolute_error_ranked","score_views":"unique_visible_per_splat",
            "pruned_weak_views":num_pruned_weak_views,"pruned_low_weight":num_pruned_low_weight,"pruned_hidden":num_pruned_hidden,"growth_buried":num_buried,"pruned_near":num_pruned_near,"capped_axes":num_capped,"shrunk_bloat":num_shrunk_bloat,"merged":num_merged,"eligible_gradient":eligible_gradient_count,
            "split_count":refine_count,"net_change":splat_count as i64-before as i64,
            "cap_reached":splat_count>=self.config.max_splats,
            "consistent_growth":self.config.consistent_growth,"window_views":refiner_views,"window_score":window_score,
            "growth_signal":"error"})
        );

        (
            splats,
            RefineStats {
                num_added: refine_count as u32,
                num_split_high_grad: refine_count as u32,
                num_pruned: pruned_count,
                num_pruned_non_finite,
                num_pruned_weak_views,
                num_pruned_low_weight,
                num_pruned_hidden,
                num_buried,
                num_pruned_near,
                num_capped,
                num_shrunk_bloat,
                num_merged,
                total_splats: splat_count,
                before,
                split_budget,
            },
        )
    }
}


/// Active score percentiles over visible splats, to calibrate `--consistent-growth`.
async fn window_percentiles(refiner: &super::statistics::RefineRecord) -> serde_json::Value {
    let score = refiner.recurring_score();
    let mean = score.into_data_async().await.ok().and_then(|d| d.try_into_vec::<f32>().ok());
    let seen = refiner.vis_weight.clone().into_data_async().await.ok().and_then(|d| d.try_into_vec::<f32>().ok());
    let (Some(mean), Some(seen)) = (mean, seen) else { return serde_json::Value::Null };
    let mut v: Vec<f32> = mean.into_iter().zip(seen).filter(|(_, s)| *s > 0.).map(|(m, _)| m).collect();
    if v.is_empty() { return serde_json::Value::Null; }
    v.sort_unstable_by(f32::total_cmp);
    let q = |p: f64| v[((v.len() - 1) as f64 * p).round() as usize];
    serde_json::json!({"visible":v.len(),"p50":q(0.5),"p90":q(0.9),"p99":q(0.99),"max":v[v.len()-1]})
}
