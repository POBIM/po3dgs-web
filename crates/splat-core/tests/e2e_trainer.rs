/// The GPU, which a process can only set up once.
#[cfg(not(target_family = "wasm"))]
fn gpu() -> burn::tensor::Device {
    static GPU: std::sync::OnceLock<burn::tensor::Device> = std::sync::OnceLock::new();
    GPU.get_or_init(|| futures_lite::future::block_on(splat_core::initialize()).expect("GPU init").device).clone()
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn end_to_end_smoke_synthetic_train_and_ply_export() {
    futures_lite::future::block_on(async {
        let device = gpu();
        splat_core::smoke(&device)
            .await
            .expect("Forward+backward smoke test failed");

        let cfg = splat_core::TrainConfig {
            total_steps: 20,
            max_splats: 5_000,
            loss_every: 1,
            ..Default::default()
        };
        let mut trainer = splat_core::WebTrainerCore::create_synthetic(
            device,
            6,
            64,
            64,
            cfg,
        )
        .await
        .expect("Synthetic scene creation failed");

        assert_eq!(trainer.num_views(), 6);
        let first = trainer.step().await.expect("step 1");
        assert!(first.loss.is_finite() && first.loss > 0.0);

        let mut last = first;
        for _ in 0..7 {
            last = trainer.step().await.expect("train step");
            assert!(last.loss.is_finite());
        }
        assert_eq!(last.step, 8);

        let rgba = trainer
            .render_view_rgba(0)
            .await
            .expect("render preview");
        assert_eq!(rgba.len(), 64 * 64 * 4);

        let orbit = trainer
            .render_orbit_rgba(0.3, -0.2, 1.0, 64, 64)
            .await
            .expect("render orbit");
        assert_eq!(orbit.len(), 64 * 64 * 4);

        let ply = trainer.export_ply().await.expect("export ply");
        assert!(ply.starts_with(b"ply\nformat binary_little_endian 1.0\n"));
        assert!(ply.len() > 1000);
    });
}

/// Photos whose sides do not divide by the factors start coarse as well.
#[cfg(not(target_family = "wasm"))]
#[test]
fn coarse_to_fine_takes_photos_of_any_size() {
    futures_lite::future::block_on(async {
        let cfg = splat_core::TrainConfig {
            total_steps: 20,
            max_splats: 5_000,
            loss_every: 1,
            resolution_schedule: "4:0.3,2:0.6".into(),
            ..Default::default()
        };
        let mut trainer = splat_core::WebTrainerCore::create_synthetic(gpu(), 4, 67, 50, cfg)
            .await
            .expect("Synthetic scene creation failed");
        for step in 1..=20 {
            let stats = trainer.step().await.expect("train step");
            assert_eq!(stats.step, step);
            assert!(stats.loss.is_finite() && stats.loss > 0.0, "step {step}: {}", stats.loss);
        }
        assert_eq!(trainer.render_view_rgba(0).await.expect("render").len(), 67 * 50 * 4);
    });
}
