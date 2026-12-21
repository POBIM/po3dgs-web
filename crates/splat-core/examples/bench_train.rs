//! Trains a COLMAP folder through the public trainer and scores held-out views, so the web
//! and desktop engines can be compared on one scene. Every 8th view is held out, as with
//! `posplats train --holdout-every 8`.
//!
//! bench_train <dataset> <steps> [max_splats] [max_dim]
//!
//! POLICY='{"exposure_version":4}' changes single trainer options. SETTINGS='{}' trains by the
//! app's plan instead of the plain options. PLY=<file> saves the model, for `score_ply`.
use splat_core::dataset::{ColmapBytes, parse_colmap_memory};
use splat_core::training::TrainSettings;
use splat_core::{TrainConfig, WebTrainerCore};
use std::{collections::HashMap, path::Path, time::Instant};

fn files(dir: &Path) -> HashMap<String, Vec<u8>> {
    let Ok(entries) = std::fs::read_dir(dir) else { return HashMap::new() };
    entries.map(|e| e.unwrap()).map(|e| (e.file_name().into_string().unwrap(), std::fs::read(e.path()).unwrap())).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let root = Path::new(&a[1]);
    let mut cfg = TrainConfig {
        total_steps: a[2].parse().unwrap(),
        max_splats: a.get(3).map_or(1_000_000, |v| v.parse().unwrap()),
        holdout_every: 8,
        policy: std::env::var("POLICY").map_or_else(|_| Default::default(), |v| serde_json::from_str(&v).unwrap()),
        ..Default::default()
    };
    let settings: Option<TrainSettings> = std::env::var("SETTINGS").ok().map(|v| {
        let mut s: TrainSettings = serde_json::from_str(&v).unwrap();
        (s.iterations, s.max_splats) = (cfg.total_steps, cfg.max_splats);
        s.advanced.insert("holdout_every".into(), 8.into());
        s
    });
    let max_dim: u32 = a.get(4).map_or(0, |v| v.parse().unwrap());
    let read = |n: &str| std::fs::read(root.join("sparse/0").join(n)).unwrap();
    let (cameras, images, points3d) = (read("cameras.bin"), read("images.bin"), read("points3D.bin"));
    let start = Instant::now();
    let data = parse_colmap_memory(ColmapBytes {
        cameras: &cameras, cameras_is_text: false, images: &images, images_is_text: false,
        points3d: &points3d, points3d_is_text: false,
        image_files: &files(&root.join("images")), mask_files: &files(&root.join("masks")), max_dim, store: Default::default(),
    }, cfg.seed_limit()).unwrap();
    if let Some(s) = settings {
        let divisible = data.views.iter().all(|v| v.width % 4 == 0 && v.height % 4 == 0);
        cfg = s.plan(data.views.len(), divisible, u32::MAX as u64).unwrap().options;
    }
    println!("views {} seeds {} size {}x{} loaded in {:.1}s", data.views.len(), data.xyz.len() / 3,
        data.views[0].width, data.views[0].height, start.elapsed().as_secs_f64());
    futures_lite::future::block_on(async {
        let ctx = splat_core::initialize().await.unwrap();
        println!("adapter {} {}", ctx.adapter.name, ctx.adapter.backend);
        let start = Instant::now();
        let mut t = WebTrainerCore::from_dataset(ctx.device, data, cfg).unwrap();
        println!("initialized in {:.1}s", start.elapsed().as_secs_f64());
        // Shader compilation belongs to start-up, not to the step time.
        for _ in 0..20 { t.step().await.unwrap(); }
        let (start, mut window, mut refine_ms) = (Instant::now(), Instant::now(), 0.);
        loop {
            let s = t.step().await.unwrap();
            if s.refine.is_some() { refine_ms += s.step_ms; }
            if let Some(e) = &s.saturation { println!("saturated {}", serde_json::to_string(e).unwrap()); }
            if s.step % 500 == 0 || s.step == s.total {
                println!("step {}/{} {:?} loss {:.4} psnr {:.2} splats {} {:.1} ms/step", s.step, s.total, s.phase, s.loss,
                    s.psnr.unwrap_or(0.), s.num_splats, window.elapsed().as_secs_f64() * 1000. / 500.);
                window = Instant::now();
            }
            if s.step == s.total { break; }
        }
        let seconds = start.elapsed().as_secs_f64();
        if let Ok(path) = std::env::var("PLY") { std::fs::write(path, t.export_ply().await.unwrap()).unwrap(); }
        let score = t.evaluate().await.unwrap();
        println!("RESULT steps {} splats {} train {seconds:.1}s {:.1} ms/step refine {:.1}s held_out {} training {}", t.step_count(),
            t.num_splats(), seconds * 1000. / (t.step_count() - 20) as f64, refine_ms / 1000., score["held_out"], score["training"]);
    });
}
