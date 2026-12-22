// SPDX-License-Identifier: Apache-2.0
// Modified by POSplats; see NOTICE.
//! The speculative-count path must train exactly like the blocking one,
//! including when a guess is too small and the step is redone.
use crate::config::Config;
use crate::dataset::{View, camera::Camera};
use crate::model::bounds::BoundingBox;
use crate::rendering::kernels::camera_model::CameraModel;
use crate::rendering::speculative::{CapOverride, ForceExact, stats};
use crate::rendering::{Splats, gaussian_splats::SplatRenderMode};
use crate::training::Trainer;
use burn::tensor::{Device, TensorData};
use rand::{RngExt, SeedableRng};

fn view(w: u32, h: u32, yaw: f32, seed: u64) -> View {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let px: Vec<i32> = (0..w * h)
        .map(|_| i32::from_le_bytes([rng.random(), rng.random(), rng.random(), 255]))
        .collect();
    View {
        name: format!("v{w}x{h}_{seed}"),
        camera: Camera::new(
            glam::vec3(0.0, 0.0, 0.0),
            glam::Quat::from_rotation_y(yaw),
            0.9,
            0.9,
            glam::vec2(0.5, 0.5),
            CameraModel::Pinhole,
        ),
        width: w,
        height: h,
        packed: TensorData::new(px, [h as usize, w as usize]),
        disk: None,
        masked: false,
        has_sky: false,
        l1_norm: 1.,
        ssim_norm: 1.,
        pairs: (2 * w * h - w - h) as f32,
        patch: None,
    }
}

fn scene(n: usize, seed: u64, d: &Device) -> Splats {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut means = vec![];
    for _ in 0..n {
        means.extend([
            rng.random_range(-1.5..1.5f32),
            rng.random_range(-1.5..1.5f32),
            rng.random_range(1.0..4.0f32),
        ]);
    }
    Splats::from_raw(
        means,
        [1., 0., 0., 0.].repeat(n),
        (0..n * 3).map(|_| rng.random_range(0.03..0.2f32).ln()).collect(),
        (0..n * 48).map(|i| if i % 48 < 3 { rng.random_range(-0.5..0.5f32) } else { 0.0 }).collect(),
        (0..n).map(|_| rng.random_range(-1.0..2.0f32)).collect(),
        SplatRenderMode::Default,
        d,
    )
}

/// Overflow plan for a step: `None` keeps the natural guess.
struct Run {
    losses: Vec<f32>,
    means: Vec<f32>,
}

async fn train(
    d: &Device,
    n: usize,
    scene_seed: u64,
    views: &[View],
    steps: usize,
    tiny_cap_at: Option<usize>,
) -> Run {
    let mut config = Config::test_config(30000);
    config.exposure_compensation = false;
    let mut trainer = Trainer::new(
        config,
        7,
        BoundingBox::from_min_max(glam::vec3(-2., -2., 0.), glam::vec3(2., 2., 4.)),
        &[],
    );
    let mut splats = scene(n, scene_seed, d);
    let mut losses = vec![];
    for step in 0..steps {
        let _cap = (tiny_cap_at == Some(step)).then(|| CapOverride::set((3, 5)));
        let v = &views[step % views.len()];
        let (next, loss) = trainer.step(v, splats, None).await.unwrap();
        splats = next;
        let loss = loss.into_data_async().await.unwrap().try_into_vec::<f32>().unwrap();
        losses.push(loss[0]);
    }
    let means = splats
        .transforms
        .val()
        .into_data_async()
        .await
        .unwrap()
        .try_into_vec::<f32>()
        .unwrap();
    Run { losses, means }
}

fn assert_same(a: &Run, b: &Run) {
    assert_eq!(a.losses.len(), b.losses.len());
    for (i, (x, y)) in a.losses.iter().zip(&b.losses).enumerate() {
        assert!((x - y).abs() <= 2e-3 * x.abs().max(1e-3), "loss {i}: {x} vs {y}");
    }
    // Adam takes a whole step on a gradient that is nothing but the GPU's rounding, so a parameter
    // or two end up elsewhere even between two runs with exact counts. A step that was lost, done
    // twice or done on wrong counts moves those of every splat in view.
    let apart: Vec<f32> = a.means.iter().zip(&b.means).map(|(x, y)| (x - y).abs()).collect();
    let (drifted, worst) = (apart.iter().filter(|d| **d >= 2e-3).count(), apart.iter().copied().fold(0f32, f32::max));
    assert!(drifted <= 3 && worst < 0.02, "{drifted} of {} parameters drifted, by up to {worst}", apart.len());
}

/// Exact path vs speculative path on one scene; returns the speculative
/// path's (speculative renders, overflows).
async fn compare(
    n: usize,
    seed: u64,
    views: &[View],
    steps: usize,
    tiny_cap_at: Option<usize>,
) -> (u32, u32) {
    let d: Device = crate::gpu::test_helpers::test_device().await.into();
    let exact = {
        let _off = ForceExact::new();
        train(&d, n, seed, views, steps, None).await
    };
    let before = stats();
    let spec = train(&d, n, seed, views, steps, tiny_cap_at).await;
    let after = stats();
    assert_same(&exact, &spec);
    (after.0 - before.0, after.1 - before.1)
}

#[tokio::test]
async fn speculative_counts_train_like_the_blocking_path() {
    let views = [view(64, 48, 0.0, 1)];
    let (speculated, overflows) = compare(1500, 11, &views, 6, None).await;
    // Step 1 measures; the later ones run on the guess.
    assert!(speculated >= 4, "speculation never engaged ({speculated})");
    assert_eq!(overflows, 0);
}

#[tokio::test]
async fn several_scenes_match() {
    for (n, seed, yaw) in [(300, 3, 0.0), (2500, 5, 0.4), (800, 9, -0.7)] {
        let views = [view(48, 48, yaw, seed)];
        compare(n, seed, &views, 4, None).await;
    }
}

#[tokio::test]
async fn too_small_guess_is_redone_without_changing_the_result() {
    let views = [view(64, 64, 0.0, 2)];
    let (speculated, overflows) = compare(1200, 21, &views, 5, Some(2)).await;
    assert!(speculated >= 3);
    assert_eq!(overflows, 1, "the forced tiny capacity must overflow exactly once");
}

#[tokio::test]
async fn resolution_changes_between_steps() {
    // Sizes no other test uses: the learned capacities are process-wide per
    // size and tests run in parallel.
    let views = [view(72, 48, 0.0, 4), view(40, 40, 0.3, 5), view(96, 64, -0.2, 6)];
    let (speculated, _) = compare(1000, 31, &views, 9, None).await;
    assert!(speculated >= 3);
}

/// After a refinement the guess comes from the splats before it. It is checked like any other, so
/// training must go on as it does with exact counts, whether there are more splats now or fewer.
#[tokio::test]
async fn splat_count_change_keeps_the_guess_and_the_result() {
    // A size no other test uses, see above.
    let views = [view(56, 56, 0.1, 8)];
    let (first, _) = compare(600, 41, &views, 3, None).await;
    assert_eq!(first, 2, "the first step at a size must be exact");
    for (n, seed) in [(900, 42), (500, 43), (2400, 44)] {
        let (speculated, overflows) = compare(n, seed, &views, 3, None).await;
        // A step that was redone is exact and leaves the others on the guess.
        assert_eq!(speculated, 3, "{n} splats: the first step waited for its counts");
        assert!(overflows <= 1, "{n} splats: {overflows} steps were redone");
    }
}
