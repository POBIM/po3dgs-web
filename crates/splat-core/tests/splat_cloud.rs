//! Copying the splats out for a viewer must leave the trainer as it was, and a copy must hold the
//! splats of its own step even when training goes on before it has arrived. Two whole runs cannot
//! be compared: the GPU adds gradients in any order, so even equal runs differ from step 1.
#![cfg(not(target_family = "wasm"))]

use splat_core::{TrainConfig, WebTrainerCore};

#[test]
fn a_copy_holds_its_own_step_and_leaves_the_trainer_alone() {
    futures_lite::future::block_on(async {
        let ctx = splat_core::initialize().await.expect("GPU init");
        let cfg = TrainConfig { total_steps: 400, max_splats: 20_000, loss_every: 5, ..Default::default() };
        let mut trainer = WebTrainerCore::create_synthetic(ctx.device, 8, 96, 96, cfg).await.expect("synthetic scene");
        let mut last = Vec::new();
        for step in 0..60 {
            if step % 10 == 0 {
                let before = trainer.export_ply().await.expect("ply");
                let splats = trainer.num_splats() as usize;
                let copy = trainer.splat_cloud().expect("cloud").await.expect("bytes").to_vec();
                // As the app does: ask for the splats, take the next steps, then collect the bytes.
                let late = trainer.splat_cloud().expect("cloud");
                assert!(trainer.export_ply().await.expect("ply") == before, "the copy of step {step} changed the model");
                for _ in 0..3 {
                    trainer.step().await.expect("step");
                }
                assert_eq!(copy.len(), splats * 32);
                assert!(late.await.expect("bytes")[..] == copy[..], "the copy of step {step} changed while training went on");
                assert!(copy != last, "training has not moved the splats");
                last = copy;
            }
            trainer.step().await.expect("step");
        }
    });
}
